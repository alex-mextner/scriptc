import { spawnSync } from "node:child_process";
import { mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { compile, deserializeModule } from "../src/index.js";
import { emitLlvmModule } from "../src/backend/llvm/emitter.js";

const repoRoot = join(import.meta.dirname, "../../..");

/** A table of (key, value) pairs of 64-bit words. `lookup` returns its hit
 * as a record union; `total` only reads the hit, and `keep` stores it. */
const program = `
import type { UInt64 } from "@scriptc/types";

type Hit = { readonly found: true; readonly value: UInt64 } | { readonly found: false };

function lookup(view: DataView, rows: number, want: UInt64): Hit {
  for (let i = 0; i < rows; i++) {
    const key: UInt64 = view.getBigUint64(i * 16, true);
    if (key === want) {
      const value: UInt64 = view.getBigUint64(i * 16 + 8, true);
      return { found: true, value };
    }
  }
  return { found: false };
}

function total(view: DataView, rows: number): UInt64 {
  let sum: UInt64 = 0n;
  for (let k = 0; k <= rows; k++) {
    const want: UInt64 = BigInt(k + 1);
    const hit = lookup(view, rows, want);
    if (hit.found) sum = sum ^ hit.value;
  }
  return sum;
}

const kept: Hit[] = [];
function keep(view: DataView, rows: number, want: UInt64): void {
  kept.push(lookup(view, rows, want));
}

// The operands are plain bigints past 64 bits: only the quotient is a UInt64.
function ratio(x: bigint, y: bigint): Hit {
  return { found: true, value: BigInt.asUintN(64, x / y) };
}
function quotient(x: bigint, y: bigint): string {
  const hit = ratio(x, y);
  return hit.found ? hit.value.toString() : "miss";
}

const values = [0n, 9007199254740993n, 9223372036854775808n, 18446744073709551615n];
const view = new DataView(new ArrayBuffer(16 * values.length));
for (let i = 0; i < values.length; i++) {
  view.setBigUint64(i * 16, BigInt(i + 1), true);
  view.setBigUint64(i * 16 + 8, values[i]!, true);
}
console.log(total(view, values.length).toString());
for (let k = 0; k <= values.length; k++) keep(view, values.length, BigInt(k + 1));
for (const hit of kept) console.log(hit.found ? hit.value.toString() : "miss");
console.log(
  quotient(18446744073709551616n, 18446744073709551616n),
  quotient(55340232221128654848n, 18446744073709551616n),
);
`;

const expected = [
  (0n ^ 9007199254740993n ^ 9223372036854775808n ^ 18446744073709551615n).toString(),
  "0",
  "9007199254740993",
  "9223372036854775808",
  "18446744073709551615",
  "miss",
  "1 3",
  "",
].join("\n");

const fnBody = (ll: string, name: string): string => {
  const match = ll.match(
    new RegExp(
      `define internal [^\\n]+ @sc_(?:b)?f_${name}(?:\\.i32)?\\([^\\n]*\\)[^\\n]*\\{ ;[^\\n]*\\n([\\s\\S]*?)\\n\\}`,
    ),
  );
  if (!match) throw new Error(`missing LLVM function ${name}`);
  return match[1]!;
};

async function build(source: string, run: boolean): Promise<{ ll: string; stdout: string }> {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-u64-fields-"));
  try {
    await symlink(join(repoRoot, "node_modules"), join(dir, "node_modules"));
    const entry = join(dir, "main.ts");
    await writeFile(entry, source);
    const llPath = join(dir, "main.ll");
    const lowered = await compile(entry, { outDir: dir, outPath: llPath, outputKind: "llvm" });
    if (!lowered.ok)
      throw new Error(lowered.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    const ll = await readFile(llPath, "utf8");
    if (!run) return { ll, stdout: "" };
    const binary = join(dir, "program");
    const linked = await compile(entry, { outDir: dir, outPath: binary, optimization: "speed" });
    if (!linked.ok)
      throw new Error(linked.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    const ran = spawnSync(binary, [], { encoding: "utf8" });
    expect(ran.status).toBe(0);
    return { ll, stdout: ran.stdout };
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

test.skipIf(process.platform === "win32")(
  "a UInt64 member of a result read in place is never a BigInt, and one that is stored is boxed once",
  async () => {
    const { ll, stdout } = await build(program, true);
    // The producer returns its tag, its boolean and the 64 bits: no pointer.
    expect(ll).toMatch(/define internal \{ i32, i32, i64 \} @sc_(?:b)?f_lookup\.i32\(/);
    const producer = fnBody(ll, "lookup");
    expect(producer).not.toContain("@scr_bigint_from_mag64");
    const reader = fnBody(ll, "total");
    expect(reader).not.toContain("@scr_bigint_from_mag64");
    expect(reader).not.toContain("@scr_bigint_to_u64");
    expect(reader).not.toContain("@scr_bigint_release");
    // A stored hit is a heap record, whose field is a BigInt.
    expect(fnBody(ll, "keep")).toContain("@scr_bigint_from_mag64");
    expect(stdout).toBe(expected);
  },
);

test("a WebAssembly target holds the UInt64 member in the same 64-bit lane", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-u64-fields-wasm-"));
  try {
    await symlink(join(repoRoot, "node_modules"), join(dir, "node_modules"));
    const entry = join(dir, "main.ts");
    const irPath = join(dir, "main.ir.json");
    await writeFile(entry, program);
    const lowered = await compile(entry, { outDir: dir, outPath: irPath, outputKind: "ir" });
    if (!lowered.ok)
      throw new Error(lowered.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    const ll = emitLlvmModule(deserializeModule(await readFile(irPath, "utf8")), {
      targetTriple: "wasm32-wasi",
      wasi: true,
      pointerBits: 32,
    });
    expect(ll).toMatch(/define internal \{ i32, i32, i64 \} @sc_(?:b)?f_lookup\.i32\(/);
    const reader = fnBody(ll, "total");
    expect(reader).not.toContain("@scr_bigint_from_mag64");
    expect(reader).not.toContain("@scr_bigint_to_u64");
    expect(fnBody(ll, "keep")).toContain("@scr_bigint_from_mag64");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("a UInt64 member that some object gives a plain bigint is refused", async () => {
  const source = `
import type { UInt64 } from "@scriptc/types";
type Hit = { readonly found: true; readonly value: UInt64 } | { readonly found: false };
function wide(x: bigint): Hit {
  return { found: true, value: x * x };
}
const hit = wide(BigInt(process.argv.length));
console.log(hit.found ? hit.value.toString() : "miss");
`;
  await expect(build(source, false)).rejects.toThrow(
    /SC7003: the UInt64 contract on 'value' cannot be checked: this object gives it a value that is not a UInt64/,
  );
});

test("an optional UInt64 member is refused", async () => {
  const source = `
import type { UInt64 } from "@scriptc/types";
type Row = { readonly key: number; readonly value?: UInt64 };
function row(key: number): Row {
  return { key };
}
console.log(row(1).key);
`;
  await expect(build(source, false)).rejects.toThrow(
    /SC7003: the UInt64 contract on 'value' cannot be checked: the member is not a required plain bigint of a record type/,
  );
});
