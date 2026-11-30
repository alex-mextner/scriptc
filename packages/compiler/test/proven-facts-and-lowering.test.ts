import { execFileSync, spawnSync } from "node:child_process";
import { mkdir, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { blake3Hex } from "../src/blake3.js";
import { compile, compileLibrary } from "../src/index.js";
import { type LiteralAccess, type LiteralSpan, literalFacts, spanOf } from "./literal-facts.js";
import type { FunctionFacts, ProvenFacts } from "../src/contracts/facts.js";

const repoRoot = join(import.meta.dirname, "../../..");

async function linkScriptcTypes(dir: string): Promise<void> {
  const scopeDir = join(dir, "node_modules", "@scriptc");
  await (await import("node:fs/promises")).mkdir(scopeDir, { recursive: true });
  await symlink(join(repoRoot, "packages", "types"), join(scopeDir, "types"), "dir");
}

function extractFn(ll: string, name: string): string {
  const re = new RegExp(
    `^define [^\\n]*@(?:sc_b?f_)?${name}(?:\\.i32)?\\([^\\n]*\\)[^\\n]*\\{[\\s\\S]*?^\\}`,
    "m",
  );
  const m = re.exec(ll);
  if (!m) throw new Error(`missing LLVM function ${name}`);
  return m[0];
}

//#region proven-facts
test("a checked class caller can run span-attested DataView reads and writes without recursion", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-dataview-caller-"));
  try {
    await linkScriptcTypes(dir);
    const read = "view.getInt32(0, true)";
    const write = "view.setInt32(0, value, true)";
    const reader = `function readWord(view: DataView): NoThrow<number> { if (view.byteLength < 4) return 0; return ${read}; }`;
    const writer = `function writeWord(view: DataView, value: number): NoThrow<void> { if (view.byteLength >= 4) ${write}; }`;
    const method =
      "run(view: DataView, value: number): number { writeWord(view, value); return readWord(view); }";
    const source = `import type { NoThrow } from "@scriptc/types";
/** @checkfree */
${reader}
/** @checkfree */
${writer}
class Words {
/** @checkfree */
${method}
}
const words = new Words();
console.log(words.run(new DataView(new ArrayBuffer(4)), -1929), words.run(new DataView(new ArrayBuffer(3)), 42));`;
    const entry = join(dir, "main.ts");
    const outPath = join(dir, "out");
    const access = (expr: string, kind: "dataViewGet" | "dataViewSet"): LiteralAccess => ({
      span: spanOf(source, expr),
      kind,
      width: 4,
      receiver: "view",
    });
    const facts = (writeAccesses: readonly LiteralAccess[]) =>
      literalFacts([
        {
          path: entry,
          text: source,
          functions: [
            {
              name: "readWord",
              span: spanOf(source, reader),
              checkFree: true,
              accesses: [access(read, "dataViewGet")],
            },
            {
              name: "writeWord",
              span: spanOf(source, writer),
              checkFree: true,
              accesses: writeAccesses,
            },
            {
              name: "Words.run",
              span: spanOf(source, method),
              checkFree: true,
            },
          ],
        },
      ]);
    await writeFile(entry, source);
    const result = await compile(entry, {
      outDir: dir,
      outPath,
      facts: facts([access(write, "dataViewSet")]),
      requireProofs: true,
    });
    expect(result).toMatchObject({ ok: true });
    expect(execFileSync(outPath)).toEqual(execFileSync(process.execPath, [entry]));

    // Keep the exact module, declarations and read proof, but withhold the store's access proof.
    const partial = await compile(entry, {
      outDir: dir,
      outPath: join(dir, "partial.ll"),
      outputKind: "llvm",
      facts: facts([]),
      requireProofs: true,
    });
    expect(partial).toMatchObject({
      ok: false,
      diagnostics: [
        { code: "SC7001", message: expect.stringMatching(/writeWord.*bytesIntrinsic dvSetInt32/) },
      ],
    });
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("a class caller of typed BigInt operations is not a reentry cycle", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-bigint-reentry-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const outPath = join(dir, "main.ll");
    const source = `import type { CheckFree, NoThrow, UInt64 } from "@scriptc/types";
function update(view: DataView, word: UInt64): CheckFree<NoThrow<UInt64>> {
  const shifted = (word ^ 1n) & 0xffffffffffffffffn;
  view.setBigUint64(0, shifted, true);
  return view.getBigUint64(0, true);
}
class Words {
  read(view: DataView, word: UInt64): UInt64 { return update(view, word); }
}
export function run(view: DataView, word: UInt64): UInt64 { return new Words().read(view, word); }
`;
    await writeFile(entry, source);
    const opts = { outDir: dir, outPath, outputKind: "llvm", keepExports: true } as const;
    const built = await compile(entry, opts);
    if (!built.ok) throw new Error(built.diagnostics.map((d) => d.message).join("\n"));
    // A callback in the offset still executes, and can recurse into its caller.
    await writeFile(
      entry,
      `import type { NoThrow } from "@scriptc/types";
class Words {
  read(view: DataView, offset: () => number): NoThrow<bigint> {
    try { return view.getBigUint64(offset(), true); } catch { return 0n; }
  }
}
const view = new DataView(new ArrayBuffer(8));
const words = new Words();
function again(): number { return Number(words.read(view, again)); }
console.log(again());`,
    );
    const refused = await compile(entry, opts);
    if (refused.ok) throw new Error("accepted reentrant BigInt operand");
    expect(refused.diagnostics).toContainEqual(
      expect.objectContaining({
        code: "SC7001",
        message: expect.stringMatching(/read.*stack guard may throw RangeError/),
      }),
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
test("a class caller of hardware bit intrinsics is not a reentry cycle", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-bit-reentry-"));
  try {
    await linkScriptcTypes(dir);
    await symlink(
      join(repoRoot, "packages", "experimental"),
      join(dir, "node_modules", "@scriptc", "experimental"),
      "dir",
    );
    const entry = join(dir, "main.ts");
    const outPath = join(dir, "main.ll");
    await writeFile(
      entry,
      `import type { NoThrow } from "@scriptc/types";
import { ctz32, ctz64, popcnt32, popcnt64 } from "@scriptc/experimental";
function bits(word: number, wide: bigint): NoThrow<number> {
  return popcnt32(word) + ctz32(word) + popcnt64(wide) + ctz64(wide);
}
class Bits {
  count(word: number, wide: bigint): number { return bits(word, wide); }
}
export function run(word: number, wide: bigint): number { return new Bits().count(word, wide); }
`,
    );
    const opts = {
      outDir: dir,
      outPath,
      outputKind: "llvm",
      keepExports: true,
    } as const;
    const built = await compile(entry, opts);
    if (!built.ok) throw new Error(built.diagnostics.map((d) => d.message).join("\n"));
    // A callback in the operand still executes, and can recurse into its caller.
    await writeFile(
      entry,
      `import type { NoThrow } from "@scriptc/types";
import { popcnt32 } from "@scriptc/experimental";
class Bits {
  count(word: () => number): NoThrow<number> {
    try { return popcnt32(word()); } catch { return 0; }
  }
}
const bits = new Bits();
function again(): number { return bits.count(again); }
console.log(again());`,
    );
    const refused = await compile(entry, opts);
    if (refused.ok) throw new Error("accepted a reentrant bit-intrinsic operand");
    expect(refused.diagnostics).toContainEqual(
      expect.objectContaining({
        code: "SC7001",
        message: expect.stringMatching(/count.*stack guard may throw RangeError/),
      }),
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
test("NoThrow rejects both an unproved DataView offset and recursion through an offset callback", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-dataview-throws-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    await writeFile(
      entry,
      `import type { NoThrow } from "@scriptc/types";
function unproved(view: DataView, offset: number): NoThrow<number> { return view.getInt32(offset); }
class Words {
  read(view: DataView, offset: () => number): NoThrow<number> {
    try { return view.getInt32(offset()); } catch { return 0; }
  }
}
const words = new Words();
const view = new DataView(new ArrayBuffer(4));
function again(): number { return words.read(view, again); }
console.log(unproved(view, 1), again());`,
    );
    const result = await compile(entry, {
      outDir: dir,
      outPath: join(dir, "out"),
      requireProofs: true,
    });
    if (result.ok) throw new Error("compiler accepted a throwing NoThrow function");
    const reasons = result.diagnostics.filter((d) => d.code === "SC7001").map((d) => d.message);
    expect(reasons).toEqual(
      expect.arrayContaining([
        expect.stringMatching(/unproved.*bytesIntrinsic dvGetInt32/),
        expect.stringMatching(/read.*stack guard may throw RangeError/),
      ]),
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
test("an access fact at another width than the compiled operation keeps its bounds check", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-facts-width-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const source = `import type { Int32, UInt64 } from "@scriptc/types";

/** @checkfree */
export function readTwo(buf: Uint32Array, i: Int32, j: Int32): number {
  const a = buf[i]!;
  const b = buf[j]!;
  return (a + b) | 0;
}

/** @checkfree */
export function readWord(view: DataView): number {
  return view.getUint32(0, true);
}

/** @checkfree */
export function readBig(view: DataView): UInt64 {
  return view.getBigUint64(0, true);
}
`;
    await writeFile(entry, source);
    const access = (
      needle: string,
      kind: LiteralAccess["kind"],
      receiver: string,
      width: number,
    ): LiteralAccess => ({ span: spanOf(source, needle), kind, receiver, width });
    const fn = (name: string, accesses: readonly LiteralAccess[]) => ({
      name,
      span: spanOf(source, `export function ${name}`),
      checkFree: true,
      accesses,
    });
    const build = async (name: string, jWidth: number, wordWidth: number, bigWidth: number) => {
      const facts = literalFacts([
        {
          path: entry,
          text: source,
          functions: [
            fn("readTwo", [
              access("buf[i]", "typedArrayGet", "buf", 4),
              access("buf[j]", "typedArrayGet", "buf", jWidth),
            ]),
            fn("readWord", [access("view.getUint32(0, true)", "dataViewGet", "view", wordWidth)]),
            fn("readBig", [access("view.getBigUint64(0, true)", "dataViewGet", "view", bigWidth)]),
          ],
        },
      ]);
      const llPath = join(dir, `${name}.ll`);
      const res = await compile(entry, {
        outDir: dir,
        outPath: llPath,
        outputKind: "llvm",
        keepExports: true,
        facts,
      });
      if (!res.ok) {
        throw new Error(res.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
      }
      return readFile(llPath, "utf8");
    };

    // Control: every fact at its compiled operation's own width elides its check.
    const exact = await build("exact", 4, 4, 8);
    expect(extractFn(exact, "readTwo")).not.toContain("bytes.index.invalid");
    expect(extractFn(exact, "readWord")).not.toContain("bytes.number.slow");
    expect(extractFn(exact, "readBig")).not.toContain("u64.read.slow");

    // The same facts at another width cover nothing: the check stays.
    const narrow = await build("narrow", 1, 2, 4);
    expect(
      extractFn(narrow, "readTwo").match(
        /br i1 %\w+, label %bytes\.index\.valid\d*, label %bytes\.index\.invalid/g,
      ),
    ).toHaveLength(1);
    expect(extractFn(narrow, "readWord")).toContain("bytes.number.slow");
    expect(extractFn(narrow, "readBig")).toContain("u64.read.slow");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("a Buffer number fact at another width than the compiled read keeps its bounds check", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-facts-buffer-width-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const source = `/** @checkfree */
export function readWord(buf: Buffer): number {
  return buf.readUInt32LE(0);
}
`;
    await writeFile(entry, source);
    const build = async (name: string, width: number) => {
      const facts = literalFacts([
        {
          path: entry,
          text: source,
          functions: [
            {
              name: "readWord",
              span: spanOf(source, "export function readWord"),
              checkFree: true,
              accesses: [
                {
                  span: spanOf(source, "buf.readUInt32LE(0)"),
                  kind: "bufferRead",
                  receiver: "buf",
                  width,
                },
              ],
            },
          ],
        },
      ]);
      const llPath = join(dir, `${name}.ll`);
      const res = await compile(entry, {
        outDir: dir,
        outPath: llPath,
        outputKind: "llvm",
        keepExports: true,
        facts,
      });
      if (!res.ok) {
        throw new Error(res.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
      }
      return extractFn(await readFile(llPath, "utf8"), "readWord");
    };
    expect(await build("exact", 4)).not.toContain("bytes.number.slow");
    expect(await build("narrow", 2)).toContain("bytes.number.slow");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("open entry requirements grant nothing: the body compiles as with no facts, every bounds check stays", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-facts-open-requirements-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    // The function is not declared CheckFree, so an open body compiles checked; a declared
    // CheckFree on an open body is refused (the next test).
    const source = `import type { Int32 } from "@scriptc/types";
export function copyChecked(src: Uint32Array, dst: Uint32Array, n: Int32): Int32 {
  let acc: Int32 = 0;
  for (let i: Int32 = 0; i < n; i = (i + 1) | 0) {
    const v: Int32 = src[i]! | 0;
    dst[i] = v >>> 0;
    acc = (acc + v) | 0;
  }
  return acc;
}
`;
    await writeFile(entry, source);
    const build = async (name: string, established: boolean | null) => {
      const facts = literalFacts([
        {
          path: entry,
          text: source,
          functions:
            established === null
              ? []
              : [
                  {
                    name: "copyChecked",
                    span: spanOf(source, "export function copyChecked"),
                    checkFree: true,
                    requirements: {
                      established,
                      facts: [
                        { kind: "nonNeg", paramIndex: 2 },
                        {
                          kind: "leBytesLength",
                          paramIndex: 2,
                          offset: 0,
                          shift: 0,
                          bytesParamIndex: 0,
                          byteLength: false,
                        },
                        {
                          kind: "leBytesLength",
                          paramIndex: 2,
                          offset: 0,
                          shift: 0,
                          bytesParamIndex: 1,
                          byteLength: false,
                        },
                      ],
                    },
                    disjointParams: [[0, 1]],
                    accesses: [
                      {
                        span: spanOf(source, "src[i]"),
                        kind: "typedArrayGet",
                        receiver: "src",
                        width: 4,
                      },
                      {
                        span: spanOf(source, "dst[i] = v >>> 0"),
                        kind: "typedArraySet",
                        receiver: "dst",
                        width: 4,
                      },
                    ],
                  },
                ],
        },
      ]);
      const llPath = join(dir, `${name}.ll`);
      const res = await compile(entry, {
        outDir: dir,
        outPath: llPath,
        outputKind: "llvm",
        keepExports: true,
        facts,
      });
      if (!res.ok) {
        throw new Error(res.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
      }
      return extractFn(await readFile(llPath, "utf8"), "copyChecked");
    };

    // Control: the obligations hold at every call, so the facts are spent.
    const closed = await build("established", true);
    expect(closed).toContain("call void @llvm.assume(i1");
    expect(closed).toContain("!alias.scope");
    expect(closed).not.toContain("bytes.index.invalid");

    // An obligation some caller does not establish leaves the body open.
    const open = await build("open", false);
    const none = await build("none", null);
    expect(open).toBe(none);
    expect(open).not.toContain("call void @llvm.assume(i1");
    expect(open).toContain("bytes.index.invalid");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("CheckFree<NoThrow<..>> fails closed under --require-proofs unless the facts say CheckFree with every entry obligation established", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-facts-conditional-checkfree-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const source = `import type { CheckFree, Int32, NoThrow } from "@scriptc/types";

export function loadOne(buf: Uint32Array, i: Int32): CheckFree<NoThrow<Int32>> {
  return buf[i]! | 0;
}
`;
    await writeFile(entry, source);
    const build = (name: string, checkFree: boolean, established: boolean) =>
      compile(entry, {
        outDir: dir,
        outPath: join(dir, `${name}.ll`),
        outputKind: "llvm",
        keepExports: true,
        facts: literalFacts([
          {
            path: entry,
            text: source,
            functions: [
              {
                name: "loadOne",
                span: spanOf(source, "export function loadOne"),
                checkFree,
                requirements: { established, facts: [] },
                accesses: [
                  {
                    span: spanOf(source, "buf[i]"),
                    kind: "typedArrayGet",
                    receiver: "buf",
                    width: 4,
                  },
                ],
              },
            ],
          },
        ]),
        requireProofs: true,
      });
    const refusals = async (name: string, checkFree: boolean, established: boolean) => {
      const res = await build(name, checkFree, established);
      if (res.ok) throw new Error(`${name}: the compiler accepted CheckFree without its facts`);
      return res.diagnostics.filter((d) => d.code === "SC7005").map((d) => d.message);
    };

    // Control: CheckFree with every entry obligation established is accepted.
    const accepted = await build("accepted", true, true);
    if (!accepted.ok) throw new Error(accepted.diagnostics.map((d) => d.message).join("\n"));

    // CheckFree whose entry obligations some caller does not establish is not proven.
    expect(await refusals("open", true, false)).toEqual(
      expect.arrayContaining([
        expect.stringMatching(/entry obligations its callers do not all establish/),
      ]),
    );

    // A provider outside the type system that omits or misstates the obligations proves nothing.
    const withRequirements = (requirements: unknown): ProvenFacts => {
      const base = literalFacts([
        {
          path: entry,
          text: source,
          functions: [
            {
              name: "loadOne",
              span: spanOf(source, "export function loadOne"),
              checkFree: true,
              accesses: [
                {
                  span: spanOf(source, "buf[i]"),
                  kind: "typedArrayGet",
                  receiver: "buf",
                  width: 4,
                },
              ],
            },
          ],
        },
      ]);
      return {
        identity: new TextEncoder().encode(JSON.stringify({ requirements })),
        module(file, text) {
          const mod = base.module(file, text);
          if (mod === undefined || "refused" in mod) return mod;
          return {
            function(site) {
              const fn = mod.function(site);
              return fn && ({ ...fn, requirements } as unknown as FunctionFacts);
            },
          };
        },
      };
    };
    for (const requirements of [undefined, {}, { established: "yes", facts: [] }]) {
      const res = await compile(entry, {
        outDir: dir,
        outPath: join(dir, "malformed.ll"),
        outputKind: "llvm",
        keepExports: true,
        facts: withRequirements(requirements),
        requireProofs: true,
      });
      expect(res.ok, JSON.stringify(requirements)).toBe(false);
      if (!res.ok)
        expect(res.diagnostics.map((d) => d.message)).toEqual(
          expect.arrayContaining([
            expect.stringMatching(/entry obligations its callers do not all establish/),
          ]),
        );
    }
    // Facts that do not say CheckFree prove nothing, whatever their obligations.
    expect(await refusals("unproven", false, true)).toEqual(
      expect.arrayContaining([expect.stringMatching(/requires a proven CheckFree fact/)]),
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
test("an access fact at another width than the compiled write keeps its bounds check", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-facts-write-width-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const source = `export function store(buf: Uint32Array, i: number, v: number): void {
  buf[i] = v >>> 0;
}

export function storeWord(view: DataView, v: number): void {
  view.setUint32(0, v, true);
}
`;
    await writeFile(entry, source);
    const build = async (name: string, elementWidth: number, wordWidth: number) => {
      const facts = literalFacts([
        {
          path: entry,
          text: source,
          functions: [
            {
              name: "store",
              span: spanOf(source, "export function store("),
              checkFree: true,
              accesses: [
                {
                  span: spanOf(source, "buf[i] = v >>> 0"),
                  kind: "typedArraySet",
                  receiver: "buf",
                  width: elementWidth,
                },
              ],
            },
            {
              name: "storeWord",
              span: spanOf(source, "export function storeWord"),
              checkFree: true,
              accesses: [
                {
                  span: spanOf(source, "view.setUint32(0, v, true)"),
                  kind: "dataViewSet",
                  receiver: "view",
                  width: wordWidth,
                },
              ],
            },
          ],
        },
      ]);
      const llPath = join(dir, `${name}.ll`);
      const res = await compile(entry, {
        outDir: dir,
        outPath: llPath,
        outputKind: "llvm",
        keepExports: true,
        facts,
      });
      if (!res.ok) {
        throw new Error(res.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
      }
      return readFile(llPath, "utf8");
    };

    // Control: facts at the compiled writes' own widths elide their checks.
    const exact = await build("exact", 4, 4);
    expect(extractFn(exact, "store")).not.toContain("bytes.index.invalid");
    expect(extractFn(exact, "storeWord")).not.toContain("bytes.number.slow");

    // The same facts at another width cover nothing: the checks stay.
    const narrow = await build("narrow", 1, 2);
    expect(extractFn(narrow, "store")).toContain("bytes.index.invalid");
    expect(extractFn(narrow, "storeWord")).toContain("bytes.number.slow");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

// `counts[i] ?? d` calls the %bytes.idxOr helper whatever the facts say, so the
// fact is only visible where the read is consumed in place: `BigInt(counts[i])`.
test("an element fact at another width keeps the checked %bytes.idxOr read behind BigInt(counts[i])", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-facts-idxor-width-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const source = `import type { UInt64 } from "@scriptc/types";

export function widen(counts: Uint32Array, i: number): UInt64 {
  return BigInt(counts[i]);
}
`;
    await writeFile(entry, source);
    const build = async (name: string, width: number) => {
      const facts = literalFacts([
        {
          path: entry,
          text: source,
          functions: [
            {
              name: "widen",
              span: spanOf(source, "export function widen"),
              checkFree: true,
              accesses: [
                {
                  span: spanOf(source, "counts[i]"),
                  kind: "typedArrayGet",
                  receiver: "counts",
                  width,
                },
              ],
            },
          ],
        },
      ]);
      const llPath = join(dir, `${name}.ll`);
      const res = await compile(entry, {
        outDir: dir,
        outPath: llPath,
        outputKind: "llvm",
        keepExports: true,
        facts,
      });
      if (!res.ok) {
        throw new Error(res.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
      }
      return extractFn(await readFile(llPath, "utf8"), "widen");
    };

    // Control: at the element's own width the read is a plain load.
    const exact = await build("exact", 4);
    expect(exact).not.toMatch(/_bytes_idxOr_/);
    expect(exact).not.toContain("bigint_scalar");

    // At another width the checked read through the helper stays.
    const narrow = await build("narrow", 1);
    expect(narrow).toMatch(/_bytes_idxOr_/);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("a bulk copy takes no element fact: dst.set(src, off) keeps its checked fallback", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-facts-set-from-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const source = `import type { Int32 } from "@scriptc/types";

export function copyWithSet(dst: Uint32Array, src: Uint32Array, off: Int32): Int32 {
  dst.set(src, off);
  return dst[off]! | 0;
}
`;
    await writeFile(entry, source);
    const build = async (name: string, stated: boolean) => {
      const facts = literalFacts([
        {
          path: entry,
          text: source,
          functions: [
            {
              name: "copyWithSet",
              span: spanOf(source, "export function copyWithSet"),
              checkFree: true,
              accesses: stated
                ? [
                    {
                      span: spanOf(source, "dst.set(src, off)"),
                      kind: "typedArraySet",
                      receiver: "dst",
                      width: 4,
                    },
                  ]
                : [],
            },
          ],
        },
      ]);
      const llPath = join(dir, `${name}.ll`);
      const res = await compile(entry, {
        outDir: dir,
        outPath: llPath,
        outputKind: "llvm",
        keepExports: true,
        facts,
      });
      if (!res.ok) {
        throw new Error(res.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
      }
      return extractFn(await readFile(llPath, "utf8"), "copyWithSet");
    };

    // An element's fact on the copy's exact span, at the element's width, grants nothing.
    const stated = await build("stated", true);
    expect(stated).toContain("bytes.set.fast");
    expect(stated).toContain("@scr_bytes_set_from");
    expect(stated).toBe(await build("unstated", false));
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("a nonZero fact on a literal zero divisor is contradicted: the division keeps its guard", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-facts-zero-divisor-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const source = `import type { UInt64 } from "@scriptc/types";

export function div(a: UInt64): UInt64 {
  return a / 0n;
}
`;
    await writeFile(entry, source);
    const facts = literalFacts([
      {
        path: entry,
        text: source,
        functions: [
          {
            name: "div",
            span: spanOf(source, "export function div"),
            checkFree: true,
            nonZeroDivisors: [spanOf(source, "a / 0n")],
          },
        ],
      },
    ]);
    const llPath = join(dir, "main.ll");
    const res = await compile(entry, {
      outDir: dir,
      outPath: llPath,
      outputKind: "llvm",
      keepExports: true,
      facts,
    });
    if (!res.ok) throw new Error(res.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    expect(extractFn(await readFile(llPath, "utf8"), "div")).toContain("u64.divzero");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
test("a DataView offset proven in bounds reads where ToIndex reads", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-facts-dataview-toindex-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const source = `/** @checkfree */
export function at(v: DataView, o: number): number {
  return v.getUint8(o);
}
const view = new DataView(new ArrayBuffer(8));
for (let i = 0; i < 8; i++) view.setUint8(i, 10 + i);
console.log(at(view, NaN), at(view, 4.5), at(view, -0));
`;
    await writeFile(entry, source);
    const facts = literalFacts([
      {
        path: entry,
        text: source,
        functions: [
          {
            name: "at",
            span: spanOf(source, "export function at"),
            checkFree: true,
            accesses: [
              {
                span: spanOf(source, "v.getUint8(o)"),
                kind: "dataViewGet",
                receiver: "v",
                width: 1,
              },
            ],
          },
        ],
      },
    ]);

    // NaN reads offset 0, 4.5 reads offset 4, -0 reads offset 0: ToIndex, as in Node.
    const outPath = join(dir, "out");
    const built = await compile(entry, { outDir: dir, outPath, facts, requireProofs: true });
    if (!built.ok) {
      throw new Error(built.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    }
    const expected = execFileSync(process.execPath, [entry], { encoding: "utf8" });
    expect(expected).toBe("10 14 10\n");
    expect(execFileSync(outPath, { encoding: "utf8" })).toBe(expected);

    // The proven access drops its bounds check and keeps the NaN normalisation.
    const llPath = join(dir, "main.ll");
    const res = await compile(entry, {
      outDir: dir,
      outPath: llPath,
      outputKind: "llvm",
      keepExports: true,
      facts,
    });
    if (!res.ok) throw new Error(res.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    const body = extractFn(await readFile(llPath, "utf8"), "at");
    expect(body).not.toContain("bytes.number.slow");
    expect(body).toContain("fcmp uno");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
//#endregion proven-facts
test("checked instance methods with the same name need their own qualified declaration spans", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-method-proofs-"));
  try {
    const a = "read(n: number): number { return n + 1; }";
    const b = "read(n: number): number { return n - 1; }";
    const source = `// λ precedes the declarations\nclass Add {\n/** @checkfree */\n${a}\n}\nclass Sub {\n/** @checkfree */\n${b}\n}\nexport function run(n: number) { return new Add().read(n) + new Sub().read(n); }`;
    const entry = join(dir, "main.ts");
    await writeFile(entry, source);
    const left = { name: "Add.read", span: spanOf(source, a), checkFree: true };
    const right = {
      name: "Sub.read",
      span: spanOf(source, b),
      checkFree: true,
    };
    for (const [name, proofs, ok] of [
      ["exact", [left, right], true],
      ["neighbor", [left, { ...right, span: left.span }], false],
      [
        "wrong end same line and col",
        [left, { ...right, span: { ...right.span, endByte: right.span.endByte - 1 } }],
        false,
      ],
    ] as const) {
      const facts = literalFacts([{ path: entry, text: source, functions: [...proofs] }]);
      const result = await compile(entry, {
        outDir: dir,
        outPath: join(dir, "out.ll"),
        outputKind: "llvm",
        keepExports: true,
        facts,
        requireProofs: true,
      });
      expect(result.ok, name).toBe(ok);
      if (!result.ok)
        expect(
          result.diagnostics.some((d) => d.code === "SC7005"),
          name,
        ).toBe(true);
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("proven facts elide ONLY span-attested bounds checks and keep unattested bounds checks", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-facts-span-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const source = `import type { Int32 } from "@scriptc/types";

/** @checkfree */
export function readTwo(buf: Uint32Array, i: Int32, j: Int32): number {
  const a = buf[i]!;
  const b = buf[j]!;
  return (a + b) | 0;
}
`;
    await writeFile(entry, source);

    // Attest ONLY `buf[i]` — leave `buf[j]` unattested, and also include a wrong-receiver entry for `buf[j]`
    // to prove strict matching rejects receiver/kind mismatches!
    const readTwo = (accesses: readonly LiteralAccess[]) =>
      literalFacts([
        {
          path: entry,
          text: source,
          functions: [
            {
              name: "readTwo",
              span: spanOf(source, "export function readTwo"),
              checkFree: true,
              accesses,
            },
          ],
        },
      ]);
    const attestedI: LiteralAccess = {
      span: spanOf(source, "buf[i]"),
      kind: "typedArrayGet",
      width: 4,
      receiver: "buf",
    };
    const mismatchedReceiver: LiteralAccess = {
      span: spanOf(source, "buf[j]"),
      kind: "typedArrayGet",
      width: 4,
      receiver: "wrongBuf",
    };

    const llPartialPath = join(dir, "partial.ll");
    const partialRes = await compile(entry, {
      outDir: dir,
      outPath: llPartialPath,
      outputKind: "llvm",
      keepExports: true,
      facts: readTwo([attestedI, mismatchedReceiver]),
    });
    expect(partialRes.ok).toBe(true);
    const partialLl = await readFile(llPartialPath, "utf8");
    const partialBody = extractFn(partialLl, "readTwo");
    // Exactly 1 bounds check remains (for unattested `buf[j]`), NOT 2 and NOT 0!
    const partialInvalidBlocks = partialBody.match(/bytes\.index\.invalid/g) ?? [];
    expect(partialInvalidBlocks.length).toBeGreaterThan(0);
    // And there are 2 element loads, only 1 guarded by a branch to bytes.index.invalid.
    expect(
      partialBody.match(/br i1 %\w+, label %bytes\.index\.valid\d*, label %bytes\.index\.invalid/g),
    ).toHaveLength(1);

    // Now attest BOTH `buf[i]` and `buf[j]` -> zero bounds checks!
    const attestedJ: LiteralAccess = {
      span: spanOf(source, "buf[j]"),
      kind: "typedArrayGet",
      width: 4,
      receiver: "buf",
    };
    const llFullPath = join(dir, "full.ll");
    const fullRes = await compile(entry, {
      outDir: dir,
      outPath: llFullPath,
      outputKind: "llvm",
      keepExports: true,
      facts: readTwo([attestedI, mismatchedReceiver, attestedJ]),
    });
    expect(fullRes.ok).toBe(true);
    const fullBody = extractFn(await readFile(llFullPath, "utf8"), "readTwo");
    expect(fullBody).not.toContain("bytes.index.invalid");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("facts proven on other text (1-byte edit) and missing facts under --require-proofs fail closed with SC7005", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-facts-failclosed-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const source = `import type { Int32 } from "@scriptc/types";

/** @checkfree */
export function loadOne(buf: Uint32Array, i: Int32): number {
  return buf[i]!;
}
`;
    await writeFile(entry, source);

    // 1. Missing facts under --require-proofs -> SC7005
    const missingRes = await compile(entry, {
      outDir: dir,
      outPath: join(dir, "missing.ll"),
      outputKind: "llvm",
      keepExports: true,
      requireProofs: true,
    });
    expect(missingRes.ok).toBe(false);
    if (!missingRes.ok) {
      expect(missingRes.diagnostics.some((d) => d.code === "SC7005")).toBe(true);
      expect(missingRes.diagnostics[0]!.message).toMatch(/^CheckFree on 'loadOne' requires /);
    }

    // 2. Ordinary (non-@checkfree) function under --require-proofs compiles cleanly
    //    WITHOUT SC7005 and retains its bounds checks.
    const ordinaryEntry = join(dir, "ordinary.ts");
    const ordinaryLlPath = join(dir, "ordinary.ll");
    await writeFile(
      ordinaryEntry,
      `import type { Int32 } from "@scriptc/types";
export function plainRead(buf: Uint32Array, i: Int32): number {
  return buf[i]!;
}
`,
    );
    const ordinaryRes = await compile(ordinaryEntry, {
      outDir: dir,
      outPath: ordinaryLlPath,
      outputKind: "llvm",
      keepExports: true,
      requireProofs: true,
    });
    expect(ordinaryRes.ok).toBe(true);
    const ordinaryBody = extractFn(await readFile(ordinaryLlPath, "utf8"), "plainRead");
    expect(ordinaryBody).toContain("bytes.index.invalid");

    // 3. Facts proven on the exact text, then a 1-byte edit -> SC7005, they were proven on other text
    const facts = literalFacts([
      {
        path: entry,
        text: source,
        functions: [
          {
            name: "loadOne",
            span: spanOf(source, "export function loadOne"),
            checkFree: true,
            accesses: [
              {
                span: spanOf(source, "buf[i]"),
                kind: "typedArrayGet",
                width: 4,
                receiver: "buf",
              },
            ],
          },
        ],
      },
    ]);
    // 1-byte edit (trailing space)
    await writeFile(entry, `${source} `);

    const staleRes = await compile(entry, {
      outDir: dir,
      outPath: join(dir, "stale.ll"),
      outputKind: "llvm",
      keepExports: true,
      facts,
    });
    expect(staleRes.ok).toBe(false);
    if (!staleRes.ok) {
      expect(staleRes.diagnostics.some((d) => d.code === "SC7005")).toBe(true);
      expect(staleRes.diagnostics[0]!.message).toMatch(/proven on other text/);
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("static libraries consume facts proven on the exact source and do not replay output built from other facts", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-proof-library-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "lib.ts");
    const profilePath = join(dir, "profile.json");
    const source = `import type { Int32 } from "@scriptc/types";
/** @checkfree */
function loadOne(buf: Uint32Array, i: Int32): number { return buf[i]!; }
export function read(i: number): number { return loadOne(new Uint32Array(1), i | 0); }
`;
    await writeFile(entry, source);
    await writeFile(
      profilePath,
      JSON.stringify({
        profile_format: 1,
        name: "proof-library",
        entry: "lib.ts",
        emission: "llvm",
        abi: {
          prefix: "proof_",
          init_symbol: "proof_init",
          sink_register_symbol: "proof_set_panic_sink",
          collect_symbol: null,
          result_reset_symbol: null,
        },
        exports: [{ export: "read", symbol: "proof_read", params: ["f64"], returns: "f64" }],
      }),
    );
    const opts = { profilePath, outDir: dir };
    const missing = await compileLibrary({ ...opts, requireProofs: true });
    if (missing.ok) throw new Error("library accepted unattested CheckFree");
    expect(
      missing.diagnostics.map((d) => d.code),
      JSON.stringify(missing.diagnostics),
    ).toContain("SC7005");

    const facts = literalFacts([
      {
        path: entry,
        text: source,
        functions: [
          {
            name: "loadOne",
            span: spanOf(source, "function loadOne"),
            checkFree: true,
            accesses: [
              {
                span: spanOf(source, "buf[i]"),
                kind: "typedArrayGet",
                width: 4,
                receiver: "buf",
              },
            ],
          },
        ],
      },
    ]);
    const built = await compileLibrary({ ...opts, facts });
    if (!built.ok) throw new Error(JSON.stringify(built.diagnostics));
    const llvm = await readFile(built.llvmPath, "utf8");
    expect(llvm).toMatch(/define [^\n]*@proof_init\(/);
    expect(extractFn(llvm, "loadOne")).not.toContain("bytes.index.invalid");
    const other = await compileLibrary({
      ...opts,
      facts: literalFacts([]),
      requireProofs: true,
    });
    if (other.ok) throw new Error("library reused output built from other facts");
    expect(other.diagnostics.map((d) => d.code)).toContain("SC7005");

    await writeFile(entry, `${source} `);
    const stale = await compileLibrary({ ...opts, facts });
    if (stale.ok) throw new Error("library reused output built from stale facts");
    expect(
      stale.diagnostics.some((d) => d.code === "SC7005" && /proven on other text/.test(d.message)),
    ).toBe(true);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("textual LLVM preserves each same-name declaration's exact origin without facts", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-function-origins-"));
  try {
    const entry = join(dir, "main.ts");
    const left = "// 😀\nexport function same(n: number): number { return n + 1; }\n";
    const right = "export function same(n: number): number { return n + 2; }\n";
    await writeFile(join(dir, "left.ts"), left);
    await writeFile(join(dir, "right.ts"), right);
    await writeFile(
      entry,
      `import { same as a } from './left.ts';
import { same as b } from './right.ts';
export function callBoth(n: number): number { return a(n) + b(n); }
`,
    );
    const output = join(dir, "out.ll");
    const result = await compile(entry, {
      outDir: dir,
      outPath: output,
      outputKind: "llvm",
      keepExports: true,
      artifactOrigins: true,
    });
    if (!result.ok) throw new Error(JSON.stringify(result.diagnostics));
    const llvm = await readFile(output, "utf8");
    expect(llvm).not.toContain(`directory: "${dir}"`);
    const optimized = execFileSync(
      "clang",
      ["-O3", "-Wno-override-module", "-S", "-emit-llvm", output, "-o", "-"],
      { encoding: "utf8" },
    );
    expect(optimized).toMatch(/^define (?!internal)[^\n]*@callBoth\([^\n]*!dbg !\d+/m);
    expect(optimized).toMatch(/!DILocation\([^\n]*inlinedAt: !\d+/);
    for (const [name, source] of [
      ["left.ts", left],
      ["right.ts", right],
    ] as const) {
      const encoded = Buffer.from(name).toString("base64url");
      const start = source.indexOf("export");
      expect(llvm).toContain(
        `; scriptc.origin.v1 ${encoded} ${blake3Hex(source)} ${start} ${source.length - 1}\ndefine `,
      );
      expect(optimized).toContain(
        `!"${encoded} ${blake3Hex(source)} ${start} ${source.length - 1}"`,
      );
    }
    const groups = [
      ...llvm.matchAll(/^; scriptc\.origin\.v1[^\n]*\n([\s\S]*?)^; scriptc\.origin\.end$/gm),
    ];
    expect(groups.some((g) => g[1]!.match(/^define /gm)?.length === 2)).toBe(true);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("origins and proven facts name the text as written where the declaration boundary rewrote it", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-written-origins-"));
  try {
    await linkScriptcTypes(dir);
    // A package whose declarations type a guard its JavaScript does not: the
    // lowering compiles rows.ts with a boundary cast inserted at the push.
    const pkg = join(dir, "node_modules", "guard");
    await mkdir(pkg, { recursive: true });
    await writeFile(
      join(pkg, "package.json"),
      JSON.stringify({
        name: "guard",
        version: "1.0.0",
        type: "module",
        main: "index.js",
        types: "index.d.ts",
      }),
    );
    await writeFile(
      join(pkg, "index.js"),
      "export function isRecord(value) {\n  return typeof value === 'object' && value !== null && !Array.isArray(value);\n}\n",
    );
    await writeFile(
      join(pkg, "index.d.ts"),
      "export declare function isRecord(value: unknown): value is Record<string, unknown>;\n",
    );
    const read = "view.getInt32(0, true)";
    const reader = `export function readWord(view: DataView): NoThrow<number> { if (view.byteLength < 4) return 0; return ${read}; }`;
    const keep = `export function keep(text: string): number {
  const rows: Record<string, unknown>[] = [];
  const r = parse(text);
  if (!r.ok || !isRecord(r.value)) return 0;
  rows.push(r.value);
  return rows.length;
}`;
    const parse = `function parse(text: string): { readonly ok: true; readonly value: unknown } | { readonly ok: false } {
  return text.length > 0 ? { ok: true, value: JSON.parse(text) } : { ok: false };
}`;
    const after = "export function after(n: number): number { return n + 1; }";
    const rows = `import type { NoThrow } from "@scriptc/types";
import { isRecord } from "guard";
${parse}
${keep}
${after}
/** @checkfree */
${reader}
`;
    await writeFile(join(dir, "rows.ts"), rows);
    const entry = join(dir, "main.ts");
    await writeFile(
      entry,
      `import { after, keep, readWord } from "./rows.ts";
export function run(text: string): number {
  return keep(text) + after(1) + readWord(new DataView(new ArrayBuffer(4)));
}
`,
    );
    const facts = (span: LiteralSpan) =>
      literalFacts([
        {
          path: join(dir, "rows.ts"),
          text: rows,
          functions: [
            {
              name: "readWord",
              span,
              checkFree: true,
              accesses: [
                {
                  span: spanOf(rows, read),
                  kind: "dataViewGet",
                  width: 4,
                  receiver: "view",
                },
              ],
            },
          ],
        },
      ]);
    const output = join(dir, "out.ll");
    const build = (span: LiteralSpan) =>
      compile(entry, {
        outDir: dir,
        outPath: output,
        outputKind: "llvm",
        keepExports: true,
        artifactOrigins: true,
        facts: facts(span),
        requireProofs: true,
      });
    const result = await build(spanOf(rows, reader));
    if (!result.ok) throw new Error(JSON.stringify(result.diagnostics));
    expect((result.warnings ?? []).map((w) => w.code)).not.toContain("SC6102");
    const llvm = await readFile(output, "utf8");
    const encoded = Buffer.from("rows.ts").toString("base64url");
    const origin = (text: string) => {
      const start = rows.indexOf(text);
      return `; scriptc.origin.v1 ${encoded} ${blake3Hex(rows)} ${start} ${start + text.length}\ndefine `;
    };
    // Each span is its declaration in rows.ts as written: one holding the
    // cast and two after it.
    expect(llvm).toContain(origin(keep));
    expect(llvm).toContain(origin(after));
    expect(llvm).toContain(origin(reader));

    // A span that is not the declaration as written still refuses.
    const moved = spanOf(rows, reader);
    expect(
      await build({
        ...moved,
        startByte: moved.startByte + 1,
        col: moved.col + 1,
      }),
    ).toMatchObject({
      ok: false,
      diagnostics: expect.arrayContaining([
        expect.objectContaining({
          code: "SC7005",
          message: expect.stringMatching(/^CheckFree on 'readWord' requires /),
        }),
      ]),
    });
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("a lone array call's loop names its inlined callback's declaration as its origin", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-loop-origin-"));
  try {
    const callback = "(x) => x * 2";
    const call = `xs.map(${callback})`;
    const source = `export function run(xs: number[]): number[] {\n  return ${call};\n}\n`;
    const entry = join(dir, "main.ts");
    await writeFile(entry, source);
    const output = join(dir, "out.ll");
    const result = await compile(entry, {
      outDir: dir,
      outPath: output,
      outputKind: "llvm",
      keepExports: true,
      artifactOrigins: true,
    });
    if (!result.ok) throw new Error(JSON.stringify(result.diagnostics));
    const llvm = await readFile(output, "utf8");
    const prefix = `; scriptc.origin.v1 ${Buffer.from("main.ts").toString("base64url")} ${blake3Hex(source)}`;
    const span = (text: string) => `${source.indexOf(text)} ${source.indexOf(text) + text.length}`;
    // The loop runs the callback's code: its origin is the callback's
    // declaration, never the call expression, which declares nothing.
    expect(llvm).toMatch(
      new RegExp(`^${prefix} ${span(callback)}\\ndefine [^\\n]*@sc_b?f__x25_arr_loop_`, "m"),
    );
    expect(llvm).not.toContain(`${prefix} ${span(call)}\n`);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
test("UInt64 ternary arms release their own boxed inputs before the scalar join", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-u64-ternary-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    await writeFile(
      join(dir, "tag.ts"),
      // A narrowed binding holds a UInt64 but has no literal word, so each
      // arm still reads its BigInt and releases it.
      'import type { UInt64 } from "@scriptc/types"; export const tag: UInt64 = BigInt.asUintN(64, 0x7ff1000000000000n);',
    );
    await writeFile(
      entry,
      `import type { UInt64 } from "@scriptc/types";
import { tag } from "./tag.js";
export function pack(a: boolean): UInt64 { return a ? tag | 1n : tag; }
export function nested(a: boolean, b: boolean): UInt64 { return a ? (b ? tag | 1n : tag) : tag | 2n; }
export function keep(x: UInt64): UInt64 { return x ^ 3n; }
export function argument(a: boolean): UInt64 { return keep(a ? tag | 1n : tag); }`,
    );
    const opts = { outDir: dir, keepExports: true };
    const native = await compile(entry, {
      ...opts,
      outputKind: "obj",
      outPath: join(dir, "main.o"),
    });
    if (!native.ok) throw new Error(native.diagnostics.map((d) => d.message).join("\n"));
    const outPath = join(dir, "main.ll");
    const ir = await compile(entry, { ...opts, outputKind: "llvm", outPath });
    if (!ir.ok) throw new Error(ir.diagnostics.map((d) => d.message).join("\n"));
    const ll = await readFile(outPath, "utf8");
    for (const name of ["pack", "nested", "argument"]) {
      const fn = extractFn(ll, name);
      expect(fn).toContain("phi i64");
      expect(fn).not.toContain("call ptr @scr_bigint_from_mag64");
      const retains = [...fn.matchAll(/(%\w+) = call ptr @scr_bigint_retain_v/g)];
      expect(retains.length).toBeGreaterThan(0);
      for (const [_, value] of retains)
        expect(fn.split(`call void @scr_bigint_release(ptr ${value})`)).toHaveLength(2);
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("a module binding declared UInt64 divides in 64 bits only when its one store is a UInt64", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-u64-global-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    await writeFile(
      join(dir, "tag.ts"),
      `import type { UInt64 } from "@scriptc/types";
export const tag: UInt64 = 0x7ff1000000000000n;
export const bad: UInt64 = -1n;
export let moving: UInt64 = 1n;
export function lower(): void { moving = moving - 2n; }`,
    );
    await writeFile(
      entry,
      `import type { UInt64 } from "@scriptc/types";
import { bad, lower, moving, tag } from "./tag.js";
export function half(): UInt64 { return tag / 2n; }
export function halfBad(): UInt64 { return bad / 2n; }
export function halfMoving(): UInt64 { return moving / 2n; }
export function drop(): void { lower(); }`,
    );
    const outPath = join(dir, "main.ll");
    const ir = await compile(entry, {
      outDir: dir,
      keepExports: true,
      outputKind: "llvm",
      outPath,
    });
    if (!ir.ok) throw new Error(ir.diagnostics.map((d) => d.message).join("\n"));
    const ll = await readFile(outPath, "utf8");
    // The constant holds a UInt64: its low 64 bits are its value.
    expect(extractFn(ll, "half")).toContain("udiv i64");
    // A constant whose one store is no UInt64, and a binding that is
    // assigned again, may hold -1n, whose half is 0n and not half of
    // 2^64 - 1: the division stays a BigInt's.
    expect(extractFn(ll, "halfBad")).not.toContain("udiv i64");
    expect(extractFn(ll, "halfMoving")).not.toContain("udiv i64");
    // And the program computes what Node does.
    const program = join(dir, "run.ts");
    await writeFile(
      program,
      `import { drop, half, halfBad, halfMoving } from "./main.js";
console.log(String(half()), String(halfBad()));
drop();
console.log(String(halfMoving()));`,
    );
    const binary = join(dir, "run");
    const linked = await compile(program, { outDir: dir, outPath: binary });
    if (!linked.ok) throw new Error(linked.diagnostics.map((d) => d.message).join("\n"));
    const ran = spawnSync(binary, [], { encoding: "utf8" });
    expect(ran.status).toBe(0);
    expect(ran.stdout).toBe(`${0x7ff1000000000000n / 2n} 0\n0\n`);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("a UInt64 module constant stored once from a literal is its word where a word is wanted", async () => {
  // The program is the corpus differential (tests/corpus/uint64-literal-module-constants),
  // which pins that it prints what Node prints; this pins its word reads.
  const dir = await mkdtemp(join(tmpdir(), "scriptc-u64-literal-word-"));
  try {
    const entry = join(repoRoot, "tests", "corpus", "uint64-literal-module-constants", "main.ts");
    const outPath = join(dir, "main.ll");
    const ir = await compile(entry, { outDir: dir, outputKind: "llvm", outPath });
    if (!ir.ok) throw new Error(ir.diagnostics.map((d) => d.message).join("\n"));
    const ll = await readFile(outPath, "utf8");
    // Zero and 2^64 - 1 are their words: the word entries load no binding
    // and retain, unbox and release nothing. The tree over them stays in
    // 64 bits.
    const digits = extractFn(ll, "digits\\.i32");
    const wrap = extractFn(ll, "wrap\\.i32");
    expect(digits).toContain("mul i64");
    expect(wrap).toContain("shl i64");
    for (const fn of [digits, wrap]) {
      expect(fn).not.toMatch(/@sc_g_\w*U64_(?:ZERO|MASK)\b/);
      expect(fn).not.toContain("@scr_bigint_retain_v");
      expect(fn).not.toContain("@scr_bigint_to_u64");
      expect(fn).not.toContain("@scr_bigint_release");
    }
    // A negative or wider literal, a narrowing and a binding assigned again
    // have no word: each read unboxes the BigInt its binding holds.
    for (const name of ["halfNeg", "halfWide", "halfNarrow", "halfMoving"])
      expect(extractFn(ll, `${name}\\.i32`)).toContain("@scr_bigint_to_u64");
    // The narrowing still holds a UInt64, so its division stays in 64 bits.
    expect(extractFn(ll, "halfNarrow\\.i32")).toContain("udiv i64");
    // A read that wants the BigInt loads the one the initializer stored:
    // the binding keeps its boxed form.
    const mask = extractFn(ll, "mask");
    expect(mask).toMatch(/load ptr, ptr @sc_g_\w*U64_MASK\b/);
    expect(mask).not.toContain("@scr_bigint_from_mag64");
    expect(ll).toMatch(/store ptr [^,\n]+, ptr @sc_g_\w*U64_MASK\b/);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
test("BigInt(Int32) + u64 / 1_000_000n pass NoThrow; bounded Number(u64) folds to trunc i64->i32 while unbounded preserves IEEE-754 rounding (2^53+1)", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-u64-lowering-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const llPath = join(dir, "main.ll");
    const source = `import type { Int32, NoThrow, UInt64 } from "@scriptc/types";

export function scaleAndMask(x: Int32, y: UInt64): NoThrow<Int32> {
  const wide: UInt64 = BigInt(x) + y;
  const q: UInt64 = wide / 1_000_000n;
  return (Number(q) & 0xff) | 0;
}

export function low32Masked(y: UInt64): NoThrow<Int32> {
  return Number(y & 0xffffffffn) | 0;
}

export function low32Shifted(y: UInt64): NoThrow<Int32> {
  return Number(y >> 11n) | 0;
}

export function unboundedLow32(y: UInt64): NoThrow<Int32> {
  return Number(y) | 0;
}

export function dynamicShiftLow32(y: UInt64, s: UInt64): Int32 {
  return Number(y >> s) | 0;
}

export function shift64Zero(y: UInt64): UInt64 {
  return y >> 64n;
}
`;
    await writeFile(entry, source);
    const res = await compile(entry, {
      outDir: dir,
      outPath: llPath,
      outputKind: "llvm",
      keepExports: true,
    });
    if (!res.ok) {
      throw new Error(res.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    }
    const ll = await readFile(llPath, "utf8");
    const scaleFn = extractFn(ll, "scaleAndMask");
    expect(scaleFn).toContain("udiv i64");
    expect(scaleFn).toContain("trunc i64");
    expect(scaleFn).toContain("to i32");
    expect(scaleFn).toContain("and i32");
    expect(scaleFn).not.toContain("uitofp");
    expect(scaleFn).not.toContain("u64.divzero");
    expect(scaleFn).not.toContain("@scr_exc_active");

    const maskedFn = extractFn(ll, "low32Masked");
    expect(maskedFn).toContain("trunc i64");
    expect(maskedFn).toContain("to i32");
    expect(maskedFn).not.toContain("uitofp");

    const shiftedFn = extractFn(ll, "low32Shifted");
    expect(shiftedFn).toContain("trunc i64");
    expect(shiftedFn).toContain("to i32");
    expect(shiftedFn).not.toContain("uitofp");

    // Unbounded UInt64 and dynamic-shift UInt64 MUST NOT unconditionally truncate —
    // they must preserve binary64 rounding and guard dynamic shifts against >= 64 poison!
    const unboundedFn = extractFn(ll, "unboundedLow32");
    expect(unboundedFn).toContain("uitofp i64");

    const dynShiftFn = extractFn(ll, "dynamicShiftLow32");
    expect(dynShiftFn).toContain("uitofp i64");
    expect(dynShiftFn).toContain("icmp ult i64");
    expect(dynShiftFn).toContain("select i1");

    const shift64Fn = extractFn(ll, "shift64Zero");
    expect(shift64Fn).not.toContain("lshr i64");
    expect(shift64Fn).toContain("ret i64 0");

    // End-to-end native execution check of the 2^53 + 1 IEEE-754 counterexample:
    // Number(9007199254740993n) | 0 === 0, while Number(9007199254740993n & 0xffffffffn) | 0 === 1.
    const exeEntry = join(dir, "exec.ts");
    const exeOut = join(dir, "exec-bin");
    await writeFile(
      exeEntry,
      `import type { Int32, NoThrow, UInt64 } from "@scriptc/types";
function unbounded(y: UInt64): NoThrow<Int32> {
  return Number(y) | 0;
}
function masked(y: UInt64): NoThrow<Int32> {
  return Number(y & 0xffffffffn) | 0;
}
const edge: UInt64 = 9007199254740993n;
console.log(unbounded(edge), masked(edge));
`,
    );
    const exeRes = await compile(exeEntry, { outDir: dir, outPath: exeOut, outputKind: "exe" });
    if (!exeRes.ok) {
      throw new Error(exeRes.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    }
    const run = spawnSync(exeOut, [], { encoding: "utf8" });
    expect(run.status).toBe(0);
    expect(run.stdout.trim()).toBe("0 1");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("bytes.length comparison stays integer (no fptosi) and readonly class-field TypedArray headers hoist with !invariant.load", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-bytes-len-hoist-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const llPath = join(dir, "main.ll");
    const source = `import type { Int32 } from "@scriptc/types";

export function inRange(buf: Uint32Array, i: Int32): number {
  return i < buf.length ? 1 : 0;
}

class Table {
  readonly buckets: Uint32Array;
  constructor(n: Int32) {
    this.buckets = new Uint32Array(n);
  }
  sumAll(n: Int32): Int32 {
    let s: Int32 = 0;
    for (let i = 0; i < n; i++) {
      s = (s + (this.buckets[i]! | 0)) | 0;
    }
    return s;
  }
}

export function runTable(n: Int32): Int32 {
  const t = new Table(n);
  return t.sumAll(n);
}
`;
    await writeFile(entry, source);
    const res = await compile(entry, {
      outDir: dir,
      outPath: llPath,
      outputKind: "llvm",
      keepExports: true,
    });
    if (!res.ok) {
      throw new Error(res.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    }
    const ll = await readFile(llPath, "utf8");
    const inRangeFn = extractFn(ll, "inRange");
    expect(inRangeFn).toContain("icmp slt i64");
    expect(inRangeFn).not.toContain("fptosi");
    expect(inRangeFn).toContain("!invariant.load !{}");

    // Table.sumAll should hoist `this.buckets` header loads ahead of the loop body.
    const sumMatch =
      /define internal [^\n]*@sc_b?f_(?:_x25_)?Table_sumAll(?:\.i32)?\([^\n]*\)[^\n]*\{[\s\S]*?^\}/m.exec(
        ll,
      );
    expect(sumMatch).not.toBeNull();
    const sumIr = sumMatch![0];
    // Fast loop body should contain ZERO %ScrBytes header loads (hoisted ahead of loop).
    const fastLoopMatch = /bytes\.version\.fast\d*:[\s\S]*?loop\.b\d+:([\s\S]*?)loop\.u\d+:/m.exec(
      sumIr,
    );
    expect(fastLoopMatch).not.toBeNull();
    expect(fastLoopMatch![1]).not.toContain("getelementptr inbounds %ScrBytes");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("CheckFree byte fields reload across transitive replacement and hoist only for the proven extent", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-byte-field-"));
  try {
    const entry = join(dir, "main.ts");
    const outPath = join(dir, "main.ll");
    await writeFile(
      entry,
      `class Pool {
  view: Uint8Array;
  fixed: Uint8Array;
  constructor(view: Uint8Array) { this.view = view; this.fixed = view; }
}
export function replace(p: Pool, next: Uint8Array): void { p.view = next; }
export function grow(p: Pool, next: Uint8Array): void { replace(p, next); }
/** @checkfree */
export function across(p: Pool, next: Uint8Array, n: number): number {
  let sum = 0;
  for (let i = 0; i < n; ++i) {
    sum += p.view[0]!;
    grow(p, next);
    sum += p.view[0]!;
  }
  return sum;
}
/** @checkfree */
export function read(p: Pool): number { return p.view[0]!; }
class Reassigned {
  view: Uint8Array;
  seen: number;
  constructor(a: Uint8Array, b: Uint8Array) {
    this.view = a;
    this.seen = this.view[0]!;
    this.view = b;
  }
}
class EarlyRead {
  view!: Uint8Array;
  seen: boolean;
  constructor(a: Uint8Array) { this.seen = this.view === a; this.view = a; }
}
/** @checkfree */
export function afterReassign(p: Reassigned): number { return p.view[0]!; }
/** @checkfree */
export function afterEarly(p: EarlyRead): number { return p.view[0]!; }
export function observed(a: Uint8Array, b: Uint8Array): number {
  const r = new Reassigned(a, b);
  const early = new EarlyRead(b);
  return r.seen + afterReassign(r) + Number(early.seen) + afterEarly(early);
}
type RecordPool = { view: Uint8Array };
export function changeRecord(p: RecordPool, next: Uint8Array): void { p.view = next; }
/** @checkfree */
export function readRecord(p: RecordPool): number { return p.view[0]!; }
type FixedRecord = { fixed: Uint8Array };
/** @checkfree */
export function readFixed(p: FixedRecord): number { return p.fixed[0]!; }
export function buildFixed(view: Uint8Array): number { return readFixed({ fixed: view }); }
/** @checkfree */
export function throughCallback(p: Pool, f: () => void): number {
  const before = p.view[0]!;
  f();
  return before + p.view[0]!;
}
/** @checkfree */
export function control(p: Pool, n: number): number {
  let sum = 0;
  for (let i = 0; i < n; ++i) sum += p.fixed[i & 1]!;
  return sum;
}
export function run(a: Uint8Array, b: Uint8Array, n: number): number {
  const p = new Pool(a);
  const first = read(p);
  grow(p, b);
  return first + read(p) + across(p, a, n) + control(p, n);
}`,
    );
    const res = await compile(entry, {
      outDir: dir,
      outPath,
      outputKind: "llvm",
      keepExports: true,
    });
    if (!res.ok) throw new Error(res.diagnostics.map((d) => d.message).join("\n"));
    const ll = await readFile(outPath, "utf8");
    const slots = (body: string) => [
      ...body.matchAll(
        /(%\w+) = getelementptr inbounds %(?:sc_o_(?:Pool|Reassigned|EarlyRead)|sc_rs_\w+), [^\n]+\n\s*(%\w+) = load ptr, ptr \1\b([^\n]*)/g,
      ),
    ];
    // Class and record slots start as NULL, even when initialized exactly once.
    for (const fn of [
      "control",
      "readFixed",
      "read",
      "readRecord",
      "afterReassign",
      "afterEarly",
    ]) {
      const observed = slots(extractFn(ll, fn));
      expect(observed.length).toBeGreaterThan(0);
      expect
        .soft(
          observed.every((s) => !s[3]!.includes("!invariant.load")),
          fn,
        )
        .toBe(true);
    }
    const callback = extractFn(ll, "throughCallback");
    const indirect = /call void %\w+\(/.exec(callback);
    expect(indirect).not.toBeNull();
    const resumed = callback.slice(indirect!.index + indirect![0].length);
    expect(
      slots(resumed).some((s) =>
        resumed.includes(`getelementptr inbounds %ScrBytes, ptr ${s[2]},`),
      ),
    ).toBe(true);
    const across = extractFn(ll, "across");
    const call = /call void @sc_b?f_grow\(/.exec(across);
    expect(call).not.toBeNull();
    const after = across.slice(call!.index + call![0].length);
    const reads = slots(after);
    expect(
      reads.some((s) => after.includes(`getelementptr inbounds %ScrBytes, ptr ${s[2]},`)),
    ).toBe(true);
    expect(slots(across).every((s) => !s[3]!.includes("!invariant.load"))).toBe(true);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("--keep-exports emits no-builtin-memset/bzero/memcpy/memmove and produces 0 _bzero/_memset relocs on 64-byte zero-fill", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-keep-exports-nobuiltin-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const llPath = join(dir, "main.ll");
    const objPath = join(dir, "main.o");
    const source = `import type { Int32 } from "@scriptc/types";

/** @checkfree */
export function zero64(dst: Uint8Array, off: Int32): void {
  for (let i = 0; i < 64; i++) {
    dst[off + i] = 0;
  }
}
`;
    await writeFile(entry, source);
    const llRes = await compile(entry, {
      outDir: dir,
      outPath: llPath,
      outputKind: "llvm",
      keepExports: true,
    });
    if (!llRes.ok) {
      throw new Error(llRes.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    }
    const ll = await readFile(llPath, "utf8");
    expect(ll).toMatch(
      /attributes #0 = \{[^}]*"no-builtin-memset" "no-builtin-bzero" "no-builtin-memcpy" "no-builtin-memmove"/,
    );

    // Compile to native object file and verify 0 external _bzero / _memset symbols if helper is present.
    const objRes = await compile(entry, {
      outDir: dir,
      outPath: objPath,
      outputKind: "obj",
      keepExports: true,
    });
    if (objRes.ok) {
      const nm = spawnSync("nm", ["-u", objPath], { encoding: "utf8" });
      if (nm.status === 0) {
        expect(nm.stdout).not.toMatch(/\b_?(?:bzero|memset|memcpy|memmove)\b/);
      }
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("--lto-exports inlines a proven export into a foreign caller that --keep-exports refuses, with the same IR but the no-builtin attributes", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-lto-exports-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const llPath = join(dir, "main.ll");
    const source = `import type { Int32 } from "@scriptc/types";

/** @checkfree */
export function readOne(buf: Uint32Array, i: Int32): Int32 {
  return buf[i]! | 0;
}
`;
    await writeFile(entry, source);
    const facts = literalFacts([
      {
        path: entry,
        text: source,
        functions: [
          {
            name: "readOne",
            span: spanOf(source, "export function readOne"),
            checkFree: true,
            accesses: [
              {
                span: spanOf(source, "buf[i]"),
                kind: "typedArrayGet",
                width: 4,
                receiver: "buf",
              },
            ],
          },
        ],
      },
    ]);
    // A caller as another language's compiler emits it: no no-builtin
    // attribute, and the module's own target.
    const caller = join(dir, "caller.ll");
    await writeFile(
      caller,
      `declare i32 @readOne(ptr, i32)
define i32 @caller(ptr %buf) {
  %r = call i32 @readOne(ptr %buf, i32 3)
  ret i32 %r
}
`,
    );

    // The caller and the export in one module, as an LTO link has them,
    // optimized by clang's pipeline.
    const linked = async (ltoExports: boolean): Promise<{ ll: string; caller: string }> => {
      const res = await compile(entry, {
        outDir: dir,
        outPath: llPath,
        outputKind: "llvm",
        keepExports: true,
        facts,
        ltoExports,
      });
      if (!res.ok) {
        throw new Error(res.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
      }
      const bc = join(dir, "main.bc");
      const out = join(dir, "linked.ll");
      execFileSync("clang", ["-Wno-override-module", "-c", "-emit-llvm", llPath, "-o", bc]);
      execFileSync("clang", [
        "-Wno-override-module",
        "-O2",
        "-S",
        "-emit-llvm",
        "-Xclang",
        "-mlink-bitcode-file",
        "-Xclang",
        bc,
        caller,
        "-o",
        out,
      ]);
      const optimized = await readFile(out, "utf8");
      const body = /^define [^\n]*@caller\([\s\S]*?^\}/m.exec(optimized);
      if (body === null) throw new Error(`no @caller in\n${optimized}`);
      return { ll: await readFile(llPath, "utf8"), caller: body[0] };
    };

    const noBuiltins =
      ' "no-builtin-memset" "no-builtin-bzero" "no-builtin-memcpy" "no-builtin-memmove"';
    const stencil = await linked(false);
    expect(stencil.ll).toContain(noBuiltins);
    expect(stencil.caller).toMatch(/call [^\n]*@readOne\(/);

    const lto = await linked(true);
    expect(lto.caller).not.toMatch(/\bcall\b/);
    expect(lto.caller).toMatch(/load i32/);
    // Same symbol, ABI, proof elision and origins: the attributes are the
    // only difference.
    expect(lto.ll).toBe(stencil.ll.replaceAll(noBuiltins, ""));
    expect(lto.ll).toMatch(/^define i32 @readOne\(ptr %a0, i32 %a1\)/m);
    expect(lto.ll).toContain("; scriptc.origin.v1 ");
    expect(extractFn(lto.ll, "readOne")).not.toContain("bytes.index.invalid");

    // An LTO export is LLVM IR: no object scriptc assembles can drop the
    // stencil attributes, and the flag keeps no exports by itself.
    for (const refused of [
      { outputKind: "obj", keepExports: true, outPath: join(dir, "main.o") },
      { outputKind: "llvm", outPath: llPath },
    ] as const) {
      const res = await compile(entry, { outDir: dir, ltoExports: true, ...refused });
      const messages = res.ok ? "" : res.diagnostics.map((d) => d.message).join("\n");
      expect(messages).toContain("--lto-exports");
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("facts disjointParams emit LLVM !alias.scope / !noalias metadata", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-proof-disjoint-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const source = `export function addBuffers(dst: Uint32Array, src: Uint32Array, idx: number): void {
  const a = dst[idx]!;
  const b = src[idx]!;
  dst[idx] = (a + b) | 0;
}
`;
    await writeFile(entry, source);

    const facts = literalFacts([
      {
        path: entry,
        text: source,
        functions: [
          {
            name: "addBuffers",
            span: spanOf(source, "export function addBuffers"),
            checkFree: true,
            disjointParams: [[0, 1]],
            accesses: [
              {
                span: spanOf(source, "dst[idx] = (a + b) | 0"),
                kind: "typedArraySet",
                width: 4,
                receiver: "dst",
              },
              {
                span: spanOf(source, "dst[idx]"),
                kind: "typedArrayGet",
                width: 4,
                receiver: "dst",
              },
              {
                span: spanOf(source, "src[idx]"),
                kind: "typedArrayGet",
                width: 4,
                receiver: "src",
              },
            ],
          },
        ],
      },
    ]);

    const llPath = join(dir, "main.ll");
    const res = await compile(entry, {
      outDir: dir,
      outPath: llPath,
      outputKind: "llvm",
      keepExports: true,
      facts,
    });
    if (!res.ok) {
      throw new Error(res.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    }
    const ll = await readFile(llPath, "utf8");
    const body = extractFn(ll, "addBuffers");
    expect(body).toContain("call void @llvm.experimental.noalias.scope.decl");
    expect(body).toMatch(/load i32, ptr %\w+, align 1[^\n]*!alias\.scope[^\n]*!noalias/);
    expect(body).toMatch(/store i32 %\w+, ptr %\w+, align 1[^\n]*!alias\.scope[^\n]*!noalias/);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("facts nonZeroDivisors discharge NoThrow and elide div-by-zero check on dynamic UInt64 division", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-proof-div-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const source = `import type { NoThrow, UInt64 } from "@scriptc/types";

export function divDynamic(a: UInt64, d: UInt64): NoThrow<UInt64> {
  return a / d;
}
`;
    await writeFile(entry, source);
    const facts = literalFacts([
      {
        path: entry,
        text: source,
        functions: [
          {
            name: "divDynamic",
            span: spanOf(source, "export function divDynamic"),
            nonZeroDivisors: [spanOf(source, "a / d")],
          },
        ],
      },
    ]);
    const llPath = join(dir, "main.ll");
    const res = await compile(entry, {
      outDir: dir,
      outPath: llPath,
      outputKind: "llvm",
      keepExports: true,
      facts,
    });
    if (!res.ok) {
      throw new Error(res.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    }
    const ll = await readFile(llPath, "utf8");
    const body = extractFn(ll, "divDynamic");
    expect(body).toContain("udiv i64");
    expect(body).not.toContain("u64.divzero");
    expect(body).not.toContain("@scr_exc_active");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("Phantom aspect brands (MinByteLength<DataView, 8>, NonEmpty<Uint8Array>, Pow2Length<Int32Array>) unwrap to unboxed native views with zero scr_dyn_call", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-aspect-brand-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const source = `import type { CheckFree, Int32, NoThrow } from "@scriptc/types";

export type WithAspect<T, A extends string> = T & { readonly __aspects: Record<A, true> };
export type MinByteLength<T, N extends number> = WithAspect<T, \`MinByteLength(\${N})\`>;
export type NonEmpty<T> = WithAspect<T, "NonEmpty">;
export type Pow2Length<T> = WithAspect<T, "Pow2Length">;

export function copyTwoWords(
  src: MinByteLength<DataView, 8>,
  dst: MinByteLength<DataView, 8>,
): CheckFree<NoThrow<Int32>> {
  const w0 = src.getUint32(0, true);
  const w1 = src.getUint32(4, true);
  dst.setUint32(0, w0, true);
  dst.setUint32(4, w1, true);
  return (w0 + w1) | 0;
}

export function sumBrandedArrays(
  a: MinByteLength<NonEmpty<Uint8Array>, 4>,
  b: Pow2Length<Int32Array>,
  i: Int32,
): Int32 {
  const x = a[i]! | 0;
  const y = b[i & (b.length - 1)]! | 0;
  return (x + y) | 0;
}

export function keepRealDataIntersection(v: { x: number } & { extra: number }): number {
  return v.x + v.extra;
}
`;
    await writeFile(entry, source);

    const all4Accesses: readonly LiteralAccess[] = [
      {
        span: spanOf(source, "src.getUint32(0, true)"),
        kind: "dataViewGet",
        width: 4,
        receiver: "src",
      },
      {
        span: spanOf(source, "src.getUint32(4, true)"),
        kind: "dataViewGet",
        width: 4,
        receiver: "src",
      },
      {
        span: spanOf(source, "dst.setUint32(0, w0, true)"),
        kind: "dataViewSet",
        width: 4,
        receiver: "dst",
      },
      {
        span: spanOf(source, "dst.setUint32(4, w1, true)"),
        kind: "dataViewSet",
        width: 4,
        receiver: "dst",
      },
    ];

    const copyTwoWords = (accesses: readonly LiteralAccess[]) =>
      literalFacts([
        {
          path: entry,
          text: source,
          functions: [
            {
              name: "copyTwoWords",
              span: spanOf(source, "export function copyTwoWords"),
              checkFree: true,
              disjointParams: [[0, 1]],
              accesses,
            },
          ],
        },
      ]);

    const llFullPath = join(dir, "full.ll");
    const fullRes = await compile(entry, {
      outDir: dir,
      outPath: llFullPath,
      outputKind: "llvm",
      keepExports: true,
      facts: copyTwoWords(all4Accesses),
      requireProofs: true,
    });
    if (!fullRes.ok) {
      throw new Error(fullRes.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    }
    const fullLl = await readFile(llFullPath, "utf8");
    const copyFull = extractFn(fullLl, "copyTwoWords");
    expect(copyFull).not.toContain("@scr_dyn_call");
    expect(copyFull).not.toContain("bytes.number.slow");
    expect(copyFull).not.toContain("@scr_exc_active");
    expect(copyFull).toContain("call void @llvm.experimental.noalias.scope.decl");
    expect(copyFull).toMatch(/load i32, ptr %\w+, align 1[^\n]*!alias\.scope[^\n]*!noalias/);
    expect(copyFull).toMatch(/store i32 %\w+, ptr %\w+, align 1[^\n]*!alias\.scope[^\n]*!noalias/);

    const sumBranded = extractFn(fullLl, "sumBrandedArrays");
    expect(sumBranded).not.toContain("@scr_dyn_call");
    expect(sumBranded).toContain("load i8, ptr");
    expect(sumBranded).toContain("load i32, ptr");

    const realDataIntersection = extractFn(fullLl, "keepRealDataIntersection");
    expect(realDataIntersection).toContain("fadd double");

    // Prune the 4th access (`dst.setUint32(4, w1, true)`) from the facts:
    // under NoThrow, the unattested DataView write must be refused (SC7001);
    // without NoThrow, compilation succeeds and EXACTLY 1 bounds check
    // (`bytes.number.slow`) must remain!
    const llPrunedNoThrowPath = join(dir, "pruned-nothrow.ll");
    const prunedNoThrowRes = await compile(entry, {
      outDir: dir,
      outPath: llPrunedNoThrowPath,
      outputKind: "llvm",
      keepExports: true,
      facts: copyTwoWords(all4Accesses.slice(0, 3)),
      requireProofs: true,
    });
    expect(prunedNoThrowRes.ok).toBe(false);
    expect(prunedNoThrowRes.diagnostics.some((d) => d.code === "SC7001")).toBe(true);

    const checkFreeOnlySource = source.replace("CheckFree<NoThrow<Int32>>", "CheckFree<Int32>");
    const checkFreeEntry = join(dir, "checkfree-only.ts");
    await writeFile(checkFreeEntry, checkFreeOnlySource);
    const llPrunedPath = join(dir, "pruned.ll");
    const prunedRes = await compile(checkFreeEntry, {
      outDir: dir,
      outPath: llPrunedPath,
      outputKind: "llvm",
      keepExports: true,
      facts: literalFacts([
        {
          path: checkFreeEntry,
          text: checkFreeOnlySource,
          functions: [
            {
              name: "copyTwoWords",
              span: spanOf(checkFreeOnlySource, "export function copyTwoWords"),
              checkFree: true,
              disjointParams: [[0, 1]],
              accesses: [
                {
                  span: spanOf(checkFreeOnlySource, "src.getUint32(0, true)"),
                  kind: "dataViewGet",
                  width: 4,
                  receiver: "src",
                },
                {
                  span: spanOf(checkFreeOnlySource, "src.getUint32(4, true)"),
                  kind: "dataViewGet",
                  width: 4,
                  receiver: "src",
                },
                {
                  span: spanOf(checkFreeOnlySource, "dst.setUint32(0, w0, true)"),
                  kind: "dataViewSet",
                  width: 4,
                  receiver: "dst",
                },
              ],
            },
          ],
        },
      ]),
      requireProofs: true,
    });
    if (!prunedRes.ok) {
      throw new Error(prunedRes.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    }
    const copyPruned = extractFn(await readFile(llPrunedPath, "utf8"), "copyTwoWords");
    expect(copyPruned).not.toContain("@scr_dyn_call");
    expect(copyPruned.match(/bytes\.number\.slow\d*:/g)).toHaveLength(1);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("--cpu native and SCRIPTC_CPU=native emit host target-cpu while default stays deterministic", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-cpu-native-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const source = `import type { Int32 } from "@scriptc/types";
export function sumU32(xs: Uint32Array): Int32 {
  let acc: Int32 = 0;
  for (let i: Int32 = 0; i < (xs.length | 0); i = (i + 1) | 0) {
    acc = (acc + (xs[i]! | 0)) | 0;
  }
  return acc;
}
const a = new Uint32Array(4);
a[0] = 10; a[1] = 20; a[2] = 30; a[3] = 40;
console.log(sumU32(a));
`;
    await writeFile(entry, source);

    const cli = join(repoRoot, "packages/cli/dist/main.js");
    const defaultLl = join(dir, "default.ll");
    const nativeLl = join(dir, "native.ll");
    const envNativeLl = join(dir, "env-native.ll");
    const nativeBin = join(dir, "native-bin");

    const envClean = { ...process.env };
    delete envClean["SCRIPTC_CPU"];

    // 1. Default build (no --cpu, no SCRIPTC_CPU) keeps deterministic baseline IR (no target-cpu attr).
    const rDefault = spawnSync(
      process.execPath,
      [cli, "build", entry, "--emit=llvm", "-o", defaultLl],
      { encoding: "utf8", env: envClean },
    );
    expect(rDefault.status, rDefault.stderr).toBe(0);
    const defaultIr = await readFile(defaultLl, "utf8");
    expect(defaultIr).not.toContain('"target-cpu"=');

    // 2. `--cpu native` emits the host target-cpu attribute (when host is non-baseline).
    const rNative = spawnSync(
      process.execPath,
      [cli, "build", entry, "--emit=llvm", "--cpu", "native", "-o", nativeLl],
      { encoding: "utf8", env: envClean },
    );
    expect(rNative.status, rNative.stderr).toBe(0);
    const nativeIr = await readFile(nativeLl, "utf8");

    // 3. `SCRIPTC_CPU=native` produces identical LLVM IR to `--cpu native`.
    const rEnv = spawnSync(
      process.execPath,
      [cli, "build", entry, "--emit=llvm", "-o", envNativeLl],
      { encoding: "utf8", env: { ...envClean, SCRIPTC_CPU: "native" } },
    );
    expect(rEnv.status, rEnv.stderr).toBe(0);
    const envIr = await readFile(envNativeLl, "utf8");
    expect(envIr).toBe(nativeIr);

    if (process.platform === "darwin" && process.arch === "arm64") {
      expect(nativeIr).toMatch(/"target-cpu"="apple-m\d+"/);
    }

    // 4. Native binary compiled with `--cpu native --optimization speed` runs and matches expected output.
    const rBin = spawnSync(
      process.execPath,
      [cli, "build", entry, "--optimization", "speed", "--cpu", "native", "-o", nativeBin],
      { encoding: "utf8", env: envClean },
    );
    expect(rBin.status, rBin.stderr).toBe(0);
    const run = spawnSync(nativeBin, { encoding: "utf8" });
    expect(run.status, run.stderr).toBe(0);
    expect(run.stdout.trim()).toBe("100");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("TypedArray header !range, zero-fptosi .length|0, verified @requires llvm.assume (with negative unproved control), and inline .set() memmove", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-typedarray-proof-opt-"));
  try {
    await linkScriptcTypes(dir);
    const entry = join(dir, "main.ts");
    const source = `import type { CheckFree, Int32, NoThrow } from "@scriptc/types";

/**
 * @checkfree
 * @requires 0 <= n
 * @requires n <= src.length
 * @requires n <= dst.length
 * @disjoint(src, dst)
 */
export function provedCopyChecked(src: Uint32Array, dst: Uint32Array, n: Int32): CheckFree<NoThrow<Int32>> {
  let acc: Int32 = 0;
  for (let i: Int32 = 0; i < n; i = (i + 1) | 0) {
    const v: Int32 = src[i]! | 0;
    dst[i] = v >>> 0;
    acc = (acc + v) | 0;
  }
  return (acc + (src.length | 0)) | 0;
}

/**
 * Negative control: NOT in the proven facts and not marked checkfree.
 * Must NEVER emit @llvm.assume from @requires and MUST keep bounds checks.
 *
 * @requires 0 <= n
 * @requires n <= src.length
 * @requires n <= dst.length
 */
export function unprovedCopyControl(src: Uint32Array, dst: Uint32Array, n: Int32): Int32 {
  let acc: Int32 = 0;
  for (let i: Int32 = 0; i < n; i = (i + 1) | 0) {
    const v: Int32 = src[i]! | 0;
    dst[i] = v >>> 0;
    acc = (acc + v) | 0;
  }
  return (acc + (src.length | 0)) | 0;
}

export function copyWithSet(dst: Uint32Array, src: Uint32Array, off: Int32): Int32 {
  dst.set(src, off);
  return dst[off]! | 0;
}

const a = new Uint32Array(4);
a[0] = 3; a[1] = 5; a[2] = 7; a[3] = 11;
const b = new Uint32Array(6);
const r1 = provedCopyChecked(a, b, 4);
const r2 = copyWithSet(b, a, 2);
// Overlapping subarray copy (must behave like memmove, not clobber)
const ov = new Uint32Array(6);
ov[0] = 1; ov[1] = 2; ov[2] = 3; ov[3] = 4;
ov.set(ov.subarray(0, 4), 1);
let oobThrew = 0;
try {
  b.set(a, 5);
} catch {
  oobThrew = 1;
}
console.log(\`\${r1},\${r2},\${b[2]},\${b[5]},\${ov[1]},\${ov[4]},\${oobThrew}\`);
`;
    await writeFile(entry, source);

    const facts = literalFacts([
      {
        path: entry,
        text: source,
        functions: [
          {
            name: "provedCopyChecked",
            span: spanOf(source, "export function provedCopyChecked"),
            checkFree: true,
            disjointParams: [[0, 1]],
            requirements: {
              established: true,
              facts: [
                { kind: "nonNeg", paramIndex: 2 },
                {
                  kind: "leBytesLength",
                  paramIndex: 2,
                  offset: 0,
                  shift: 0,
                  bytesParamIndex: 0,
                  byteLength: false,
                },
                {
                  kind: "leBytesLength",
                  paramIndex: 2,
                  offset: 0,
                  shift: 0,
                  bytesParamIndex: 1,
                  byteLength: false,
                },
              ],
            },
            accesses: [
              {
                span: spanOf(source, "src[i]"),
                kind: "typedArrayGet",
                width: 4,
                receiver: "src",
              },
              {
                span: spanOf(source, "dst[i] = v >>> 0"),
                kind: "typedArraySet",
                width: 4,
                receiver: "dst",
              },
            ],
          },
        ],
      },
    ]);

    const llPath = join(dir, "out.ll");
    const res = await compile(entry, {
      outDir: dir,
      outPath: llPath,
      outputKind: "llvm",
      keepExports: true,
      facts,
      requireProofs: true,
    });
    if (!res.ok) {
      throw new Error(res.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    }
    const ll = await readFile(llPath, "utf8");

    // 1. Proved function: !range on ScrBytes.len, @llvm.assume from @requires, !noalias, zero bounds checks, zero fptosi on .length | 0.
    const provedFn = extractFn(ll, "provedCopyChecked");
    expect(provedFn).toContain("!range !{i64 0, i64 9007199254740992}");
    expect(provedFn).toContain("call void @llvm.assume(i1");
    expect(provedFn).toContain("!alias.scope");
    expect(provedFn).toContain("!noalias");
    expect(provedFn).not.toContain("bytes.index.invalid");
    expect(provedFn).not.toContain("fptosi double");

    // 2. Negative control: unproved function has NO @llvm.assume and NO proven-fact !noalias, and retains bounds checks.
    const unprovedFn = extractFn(ll, "unprovedCopyControl");
    expect(unprovedFn).not.toContain("@llvm.assume");
    expect(unprovedFn).not.toContain("cert.");
    expect(unprovedFn).toContain("bytes.index.invalid");
    expect(unprovedFn).not.toContain("fptosi double");

    // 3. Inline same-type TypedArray.set() lowers to llvm.memmove with checked fallback.
    const setFn = extractFn(ll, "copyWithSet");
    expect(setFn).toContain("@llvm.memmove.p0.p0.i64");
    expect(setFn).toContain("bytes.set.fast");
    expect(setFn).toContain("@scr_bytes_set_from");

    // 4. Native execution verifies exact runtime semantics including overlapping subarray memmove and OOB RangeError.
    const binPath = join(dir, "out-bin");
    const binRes = await compile(entry, {
      outDir: dir,
      outPath: binPath,
      outputKind: "exe",
      optimization: "speed",
      facts,
      requireProofs: true,
    });
    if (!binRes.ok) {
      throw new Error(binRes.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    }
    const run = spawnSync(binPath, { encoding: "utf8" });
    expect(run.status, run.stderr).toBe(0);
    expect(run.stdout.trim()).toBe("30,3,3,11,1,4,1");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("CheckFree grants only what facts cover: mutable headers reload, unproved Buffer BigInt writes keep range check, and unattested BigInt/Buffer ops keep checks and throws", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-checkfree-facts-only-"));
  try {
    await linkScriptcTypes(dir);

    // 1. Resizable ArrayBuffer: CheckFree must neither hoist headers across calls nor attach !invariant.load.
    const resizeEntry = join(dir, "resize.ts");
    const resizeSource = `import type { CheckFree } from "@scriptc/types";
const ab = new ArrayBuffer(4, { maxByteLength: 16 });
const view = new Uint8Array(ab);
view[0] = 10;
view[3] = 20;
function grow(): void {
  ab.resize(8);
  view[7] = 77;
}
export function readAfterGrow(buf: Uint8Array): CheckFree<number> {
  const before = buf.length;
  grow();
  const after = buf.length;
  return before * 100 + after + buf[7]!;
}
console.log(readAfterGrow(view));
`;
    await writeFile(resizeEntry, resizeSource);
    const resizeFacts = literalFacts([
      {
        file: resizeEntry,
        text: resizeSource,
        functions: [
          {
            name: "readAfterGrow",
            span: spanOf(resizeSource, "export function readAfterGrow"),
            checkFree: true,
            requirements: null,
            accesses: [
              {
                span: spanOf(resizeSource, "buf[7]"),
                kind: "typedArrayGet",
                width: 1,
                receiver: "buf",
              },
            ],
          },
        ],
      },
    ]);
    const resizeLlPath = join(dir, "resize.ll");
    const resizeLlRes = await compile(resizeEntry, {
      outDir: dir,
      outPath: resizeLlPath,
      outputKind: "llvm",
      keepExports: true,
      facts: resizeFacts,
      requireProofs: true,
    });
    if (!resizeLlRes.ok) {
      throw new Error(resizeLlRes.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    }
    const resizeFnLl = extractFn(await readFile(resizeLlPath, "utf8"), "readAfterGrow");
    expect(resizeFnLl).not.toContain("!invariant.load");

    const resizeBin = join(dir, "resize-bin");
    const resizeBinRes = await compile(resizeEntry, {
      outDir: dir,
      outPath: resizeBin,
      outputKind: "exe",
      optimization: "release",
      facts: resizeFacts,
      requireProofs: true,
    });
    if (!resizeBinRes.ok) {
      throw new Error(resizeBinRes.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    }
    const resizeRun = spawnSync(resizeBin, { encoding: "utf8" });
    expect(resizeRun.status, resizeRun.stderr).toBe(0);
    expect(resizeRun.stdout.trim()).toBe("485");

    // 2. Unproved Buffer BigInt write + unattested BigInt DataView + unattested Buffer number ops:
    //    each keeps its runtime check and its throw (refuses NoThrow and propagates to caller).
    const checksEntry = join(dir, "checks.ts");
    const checksSource = `import type { CheckFree } from "@scriptc/types";
export function writeUnprovedBig(buf: Buffer, val: bigint): CheckFree<number> {
  return buf.writeBigUInt64LE(val, 0);
}
export function readUnattestedDvBig(view: DataView, off: number): CheckFree<bigint> {
  return view.getBigUint64(off, true);
}
export function readUnattestedBufNum(buf: Buffer, off: number): CheckFree<number> {
  return buf.readUInt32LE(off);
}
const b = Buffer.alloc(8);
const dv = new DataView(new ArrayBuffer(8));
let c1 = "ok";
try { writeUnprovedBig(b, -1n); } catch { c1 = "threw"; }
let c2 = "ok";
try { readUnattestedDvBig(dv, 4); } catch { c2 = "threw"; }
let c3 = "ok";
try { readUnattestedBufNum(b, 6); } catch { c3 = "threw"; }
console.log(c1, c2, c3);
`;
    await writeFile(checksEntry, checksSource);
    const checksFacts = literalFacts([
      {
        file: checksEntry,
        text: checksSource,
        functions: [
          {
            name: "writeUnprovedBig",
            span: spanOf(checksSource, "export function writeUnprovedBig"),
            checkFree: true,
            requirements: null,
            // Even with the offset access attested, `val` is an arbitrary bigint, not UInt64.
            accesses: [
              {
                span: spanOf(checksSource, "buf.writeBigUInt64LE(val, 0)"),
                kind: "bufferWrite",
                width: 8,
                receiver: "buf",
              },
            ],
          },
          {
            name: "readUnattestedDvBig",
            span: spanOf(checksSource, "export function readUnattestedDvBig"),
            checkFree: true,
            requirements: null,
            accesses: [],
          },
          {
            name: "readUnattestedBufNum",
            span: spanOf(checksSource, "export function readUnattestedBufNum"),
            checkFree: true,
            requirements: null,
            accesses: [],
          },
        ],
      },
    ]);
    const checksLlPath = join(dir, "checks.ll");
    const checksLlRes = await compile(checksEntry, {
      outDir: dir,
      outPath: checksLlPath,
      outputKind: "llvm",
      keepExports: true,
      facts: checksFacts,
      requireProofs: true,
    });
    if (!checksLlRes.ok) {
      throw new Error(checksLlRes.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    }
    const checksLl = await readFile(checksLlPath, "utf8");
    expect(extractFn(checksLl, "writeUnprovedBig")).toContain("@scr_bigint_buffer_write");
    expect(extractFn(checksLl, "readUnattestedDvBig")).toContain("@scr_bigint_dataview_get");
    expect(extractFn(checksLl, "readUnattestedBufNum")).toContain("bytes.number.slow");

    // Execute natively to prove every throw propagates into the caller's catch handlers.
    const checksBin = join(dir, "checks-bin");
    const checksBinRes = await compile(checksEntry, {
      outDir: dir,
      outPath: checksBin,
      outputKind: "exe",
      optimization: "release",
      facts: checksFacts,
      requireProofs: true,
    });
    if (!checksBinRes.ok) {
      throw new Error(checksBinRes.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    }
    const checksRun = spawnSync(checksBin, { encoding: "utf8" });
    expect(checksRun.status, checksRun.stderr).toBe(0);
    expect(checksRun.stdout.trim()).toBe("threw threw threw");

    // 3. NoThrow refuses all three under --facts --require-proofs.
    const noThrowEntry = join(dir, "nothrow.ts");
    const noThrowSource = `import type { CheckFree, NoThrow } from "@scriptc/types";
export function writeUnprovedBig(buf: Buffer, val: bigint): CheckFree<NoThrow<number>> {
  return buf.writeBigUInt64LE(val, 0);
}
export function readUnattestedDvBig(view: DataView, off: number): CheckFree<NoThrow<bigint>> {
  return view.getBigUint64(off, true);
}
export function readUnattestedBufNum(buf: Buffer, off: number): CheckFree<NoThrow<number>> {
  return buf.readUInt32LE(off);
}
`;
    await writeFile(noThrowEntry, noThrowSource);
    const noThrowFacts = literalFacts([
      {
        file: noThrowEntry,
        text: noThrowSource,
        functions: [
          {
            name: "writeUnprovedBig",
            span: spanOf(noThrowSource, "export function writeUnprovedBig"),
            checkFree: true,
            requirements: null,
            accesses: [
              {
                span: spanOf(noThrowSource, "buf.writeBigUInt64LE(val, 0)"),
                kind: "bufferWrite",
                width: 8,
                receiver: "buf",
              },
            ],
          },
          {
            name: "readUnattestedDvBig",
            span: spanOf(noThrowSource, "export function readUnattestedDvBig"),
            checkFree: true,
            requirements: null,
            accesses: [],
          },
          {
            name: "readUnattestedBufNum",
            span: spanOf(noThrowSource, "export function readUnattestedBufNum"),
            checkFree: true,
            requirements: null,
            accesses: [],
          },
        ],
      },
    ]);
    const noThrowRes = await compile(noThrowEntry, {
      outDir: dir,
      outPath: join(dir, "nothrow.ll"),
      outputKind: "llvm",
      keepExports: true,
      facts: noThrowFacts,
      requireProofs: true,
    });
    expect(noThrowRes.ok).toBe(false);
    if (!noThrowRes.ok) {
      const msgs = noThrowRes.diagnostics.filter((d) => d.code === "SC7001").map((d) => d.message);
      expect(msgs.some((m) => m.includes("writeUnprovedBig"))).toBe(true);
      expect(msgs.some((m) => m.includes("readUnattestedDvBig"))).toBe(true);
      expect(msgs.some((m) => m.includes("readUnattestedBufNum"))).toBe(true);
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
