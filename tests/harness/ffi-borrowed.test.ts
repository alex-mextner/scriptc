/* FFI format 8 borrowed-bytes views (ffi-manifest.ts). A borrowed view
 * aliases native memory until its owner's release: the program reads and
 * writes through it, its subarrays and the closures that capture it, passes
 * it down and returns it, and the native result matches Node's, where the
 * oracle's release detaches the buffer (ArrayBuffer.prototype.transfer) as
 * the runtime detaches every view of the released owner. Each way a view
 * can outlive its owner is refused at compile time by its own code. */
import { execFileSync, spawnSync } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, test } from "vitest";
import { compile, compileLibrary } from "@scriptc/compiler";

const root = join(import.meta.dirname, "../..");
const fixture = join(root, "tests/ffi");
const sanitize = process.env["SCRIPTC_SAN"] === "1";
const cacheRoot = join(
  root,
  "node_modules/.cache/scriptc-tests/ffi-borrowed",
  sanitize ? "san" : "plain",
);

const functions = [
  { name: "bvOpen", symbol: "bv_open", params: ["u8"], returns: "i32" },
  {
    name: "bvView",
    symbol: "bv_view",
    params: ["i32"],
    returns: { "borrowed-bytes": { owner: 0, released_by: "bvFree" } },
  },
  { name: "bvFree", symbol: "bv_free", params: ["i32"], returns: "void" },
  { name: "bvSum", symbol: "bv_sum", params: ["bytes"], returns: "f64" },
  { name: "bvFill", symbol: "bv_fill", params: ["mutable-bytes", "u8"], returns: "void" },
];

// A native function that takes a span and a callback: script can run while
// it holds the span.
const visit = {
  name: "bvVisit",
  symbol: "bv_visit",
  params: ["bytes", { callback: { id: "visit", params: [], returns: "void", lifetime: "call" } }],
  returns: "void",
};

// A second borrowing family, for releases that end only their own views.
const extras = [
  visit,
  {
    name: "otherView",
    symbol: "other_view",
    params: ["i32"],
    returns: { "borrowed-bytes": { owner: 0, released_by: "otherFree" } },
  },
  { name: "otherFree", symbol: "other_free", params: ["i32"], returns: "void" },
];

const declarations = [
  "declare function bvOpen(fill: number): number;",
  "declare function bvView(handle: number): Uint8Array | null;",
  "declare function bvFree(handle: number): void;",
  "declare function bvSum(bytes: Uint8Array): number;",
  "declare function bvFill(bytes: Uint8Array, value: number): void;",
  "declare function bvVisit(bytes: Uint8Array, visit: () => void): void;",
  "declare function otherView(handle: number): Uint8Array | null;",
  "declare function otherFree(handle: number): void;",
].join("\n");

function profile(dir: string, libraries: string[], withVisit: boolean): string {
  const path = join(dir, "ffi.json");
  writeFileSync(
    path,
    JSON.stringify({
      ffi_format: 8,
      libraries,
      functions: withVisit ? [...functions, ...extras] : functions,
    }),
  );
  return path;
}

/** The native leaf, compiled into `dir`. */
function nativeObject(dir: string): string {
  const object = join(dir, "borrowed.o");
  execFileSync("clang", [
    "-std=c11",
    "-O2",
    ...(sanitize ? ["-fsanitize=address"] : []),
    "-c",
    join(fixture, "borrowed.native.c"),
    "-o",
    object,
  ]);
  return object;
}

describe("FFI borrowed-bytes views", () => {
  test("a library imports a borrowed span through its final native link", async () => {
    const outDir = join(cacheRoot, "library");
    mkdirSync(outDir, { recursive: true });
    const entry = join(outDir, "entry.ts");
    writeFileSync(
      entry,
      declarations +
        "\nexport function read(): number {\n" +
        "  const owner = bvOpen(42);\n" +
        "  const view = bvView(owner);\n" +
        "  const answer = view === null ? -1 : view[0]!;\n" +
        "  bvFree(owner);\n" +
        "  return answer;\n}\n",
    );
    const profilePath = join(outDir, "library.json");
    writeFileSync(
      profilePath,
      JSON.stringify({
        profile_format: 1,
        name: "borrowed-native-import",
        entry: "entry.ts",
        emission: "llvm",
        abi: {
          prefix: "bi_",
          init_symbol: "bi_init",
          sink_register_symbol: "bi_sink",
          collect_symbol: null,
          result_reset_symbol: null,
        },
        exports: [{ export: "read", symbol: "bi_read", params: [], returns: "f64" }],
      }),
    );
    const ffiProfilePath = profile(outDir, [], false);
    const opts = { profilePath, ffiProfilePath, outDir, sanitize };
    const main = join(outDir, "main.c");
    writeFileSync(
      main,
      "#include <stdint.h>\nextern int32_t bv_open(uint8_t);\n" +
        "int32_t bv_open_alt(uint8_t fill) { return bv_open(fill + 1); }\n" +
        "extern void bi_init(void); extern double bi_read(void);\n" +
        "int main(int argc, char **argv) { (void)argv; bi_init(); return bi_read() == (argc == 1 ? 42 : 43) ? 0 : 1; }\n",
    );
    const buildAndRead = async (expected: string[]) => {
      const result = await compileLibrary(opts);
      if (!result.ok) throw new Error(result.diagnostics.map((diag) => diag.message).join("; "));
      const executable = join(outDir, "library-probe");
      execFileSync("clang", [
        ...(sanitize ? ["-fsanitize=address"] : []),
        main,
        join(fixture, "borrowed.native.c"),
        result.archivePath,
        "-o",
        executable,
      ]);
      const run = spawnSync(executable, expected, { encoding: "utf8", timeout: 10_000 });
      expect(run.error).toBeUndefined();
      expect(run.status, run.stderr).toBe(0);
    };
    await buildAndRead([]);
    // Changing only the ABI manifest changes the generated native call.
    writeFileSync(
      ffiProfilePath,
      JSON.stringify({
        ffi_format: 8,
        functions: [{ ...functions[0], symbol: "bv_open_alt" }, ...functions.slice(1)],
      }),
    );
    await buildAndRead(["changed"]);
  });

  test.each([
    { mode: "callbacks", diagnostic: "direct static functions" },
    { mode: "sidecar", diagnostic: "sidecar identity does not cover static imports" },
  ])("a native library refuses static imports with $mode", async ({ mode, diagnostic }) => {
    const outDir = join(cacheRoot, `library-refuse-${mode}`);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(
      join(outDir, "entry.ts"),
      declarations +
        "\nexport type Model = { value: number };\n" +
        "export type Msg = { kind: 'read' } | { kind: 'write'; value: number };\n" +
        "export function read(): number { return 0; }\n",
    );
    const profilePath = join(outDir, "library.json");
    writeFileSync(
      profilePath,
      JSON.stringify({
        profile_format: 1,
        name: "static-import-refusal",
        entry: "entry.ts",
        emission: "llvm",
        abi: {
          prefix: "br_",
          init_symbol: "br_init",
          sink_register_symbol: "br_sink",
          collect_symbol: null,
          result_reset_symbol: null,
        },
        exports: [{ export: "read", symbol: "br_read", params: [], returns: "f64" }],
        ...(mode === "sidecar"
          ? {
              sidecar: {
                wire_version: 1,
                abi_version: 1,
                snapshot_format: 1,
                build_id_symbol: "br_build_id",
                abi_version_symbol: "br_abi_version",
                model: "Model",
                msg: "Msg",
              },
            }
          : {}),
      }),
    );
    const result = await compileLibrary({
      profilePath,
      ffiProfilePath: profile(outDir, [], mode === "callbacks"),
      outDir,
      sanitize,
    });
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.diagnostics[0]?.message).toContain(diagnostic);
  });
  test("read, write, subarray, pass down, return and capture a view; a release detaches it", async () => {
    const outDir = join(cacheRoot, "run");
    mkdirSync(outDir, { recursive: true });
    const entry = join(fixture, "borrowed.ts");
    const result = await compile(entry, {
      sanitize,
      outDir,
      outPath: join(outDir, "program"),
      ffiProfilePath: profile(outDir, [nativeObject(outDir)], false),
    });
    if (!result.ok)
      throw new Error(
        result.diagnostics
          .map((diagnostic) => `${diagnostic.code}: ${diagnostic.message}`)
          .join("\n"),
      );
    const oracle = spawnSync(
      process.execPath,
      ["--import", join(fixture, "borrowed.oracle.mjs"), entry],
      { encoding: "utf8" },
    );
    expect(oracle.status).toBe(0);
    const native = spawnSync(result.binaryPath, [], { encoding: "utf8", timeout: 10_000 });
    expect(native.error).toBeUndefined();
    expect(native.stderr).toBe(oracle.stderr);
    expect(native.stdout).toBe(oracle.stdout);
    expect(native.status).toBe(oracle.status);
  });

  const refusals: [string, string, string][] = [
    [
      "stored in a field",
      "SC5005",
      [
        "class Box { data: Uint8Array | null = null; }",
        "const box = new Box();",
        "function keep(handle: number): void { box.data = bvView(handle); }",
        "keep(bvOpen(1));",
      ].join("\n"),
    ],
    [
      "stored in a collection",
      "SC5006",
      [
        "const views: Uint8Array[] = [];",
        "function keep(handle: number): void {",
        "  const view = bvView(handle);",
        "  if (view !== null) views.push(view);",
        "}",
        "keep(bvOpen(1));",
      ].join("\n"),
    ],
    [
      "stored in a module binding",
      "SC5007",
      [
        "let saved: Uint8Array | null = null;",
        "function keep(handle: number): void { saved = bvView(handle); }",
        "keep(bvOpen(1));",
        "console.log(saved === null);",
      ].join("\n"),
    ],
    [
      "live across an await",
      "SC5008",
      [
        "async function read(handle: number): Promise<number> {",
        "  const view = bvView(handle);",
        "  if (view === null) return 0;",
        "  await Promise.resolve();",
        "  return view[0]!;",
        "}",
        "read(bvOpen(1)).then((value) => console.log(value));",
      ].join("\n"),
    ],
    [
      "live across a yield",
      "SC5009",
      [
        "function* bytes(handle: number): Generator<number> {",
        "  const view = bvView(handle);",
        "  if (view === null) return;",
        "  for (let i = 0; i < view.length; i++) yield view[i]!;",
        "}",
        "for (const byte of bytes(bvOpen(1))) console.log(byte);",
      ].join("\n"),
    ],
    [
      "captured by a stored closure",
      "SC5010",
      [
        "let reader: (() => number) | null = null;",
        "function keep(handle: number): void {",
        "  const view = bvView(handle);",
        "  if (view === null) return;",
        "  reader = () => view[0]!;",
        "}",
        "keep(bvOpen(1));",
      ].join("\n"),
    ],
    [
      "used after its owner's release",
      "SC5011",
      [
        "function read(handle: number): number {",
        "  const view = bvView(handle);",
        "  if (view === null) return 0;",
        "  bvFree(handle);",
        "  return view[0]!;",
        "}",
        "console.log(read(bvOpen(1)));",
      ].join("\n"),
    ],
    [
      "passed to a function value that may keep it",
      "SC5012",
      [
        "function each(handle: number, visit: (bytes: Uint8Array) => void): void {",
        "  const view = bvView(handle);",
        "  if (view !== null) visit(view);",
        "}",
        "each(bvOpen(1), (bytes) => console.log(bytes.length));",
      ].join("\n"),
    ],
    [
      "subarray stored in a collection through a helper that keeps its parameter",
      "SC5006",
      [
        "const kept: Uint8Array[] = [];",
        "function keep(bytes: Uint8Array): void { kept.push(bytes); }",
        "function run(handle: number): void {",
        "  const view = bvView(handle);",
        "  if (view !== null) keep(view.subarray(2));",
        "}",
        "run(bvOpen(1));",
      ].join("\n"),
    ],
    [
      "used in a catch after a release and a throw in its try",
      "SC5011",
      [
        "function read(handle: number): number {",
        "  const view = bvView(handle);",
        "  if (view === null) return 0;",
        "  try {",
        "    bvFree(handle);",
        "    throw new Error('stop');",
        "  } catch {",
        "    return view.length;",
        "  }",
        "}",
        "console.log(read(bvOpen(1)));",
      ].join("\n"),
    ],
    [
      "used after a labeled break leaves through a finally that releases it",
      "SC5011",
      [
        "function read(handle: number, stop: boolean): number {",
        "  const view = bvView(handle);",
        "  if (view === null) return 0;",
        "  outer: {",
        "    try {",
        "      if (stop) break outer;",
        "    } finally {",
        "      bvFree(handle);",
        "    }",
        "    return 0;",
        "  }",
        "  return view.length;",
        "}",
        "console.log(read(bvOpen(1), true));",
      ].join("\n"),
    ],
    [
      "used on the next loop trip after a continue leaves through a finally that releases it",
      "SC5011",
      [
        "function read(handle: number): number {",
        "  const view = bvView(handle);",
        "  if (view === null) return 0;",
        "  let total = 0;",
        "  for (let i = 0; i < 2; i++) {",
        "    total += view.length;",
        "    try {",
        "      continue;",
        "    } finally {",
        "      bvFree(handle);",
        "    }",
        "  }",
        "  return total;",
        "}",
        "console.log(read(bvOpen(1)));",
      ].join("\n"),
    ],
    [
      "read in a finally after its catch released it and returned",
      "SC5011",
      [
        "function read(handle: number): number {",
        "  const view = bvView(handle);",
        "  if (view === null) return 0;",
        "  try {",
        "    throw new Error('stop');",
        "  } catch {",
        "    bvFree(handle);",
        "    return 0;",
        "  } finally {",
        "    console.log(view.length);",
        "  }",
        "}",
        "console.log(read(bvOpen(1)));",
      ].join("\n"),
    ],
    [
      "used after its own release that follows another family's release",
      "SC5011",
      [
        "function read(p: Uint8Array, h: number, a: number, pick: boolean): number {",
        "  let v: Uint8Array | null = p;",
        "  if (pick) v = bvView(h);",
        "  if (v === null) return 0;",
        "  otherFree(a);",
        "  bvFree(h);",
        "  return v.length;",
        "}",
        "console.log(read(new Uint8Array(0), bvOpen(1), 0, true));",
      ].join("\n"),
    ],
    [
      "returned from a try whose finally releases it",
      "SC5011",
      [
        "function open(handle: number): Uint8Array | null {",
        "  try {",
        "    return bvView(handle);",
        "  } finally {",
        "    bvFree(handle);",
        "  }",
        "}",
        "console.log(open(bvOpen(1))?.length);",
      ].join("\n"),
    ],
    [
      "used after a release of another handle that may name its owner",
      "SC5011",
      [
        "function read(handle: number, other: number): number {",
        "  const view = bvView(handle);",
        "  if (view === null) return 0;",
        "  bvFree(other);",
        "  return view.length;",
        "}",
        "const h = bvOpen(1);",
        "console.log(read(h, h));",
      ].join("\n"),
    ],
    [
      "returned from a function called as a value",
      "SC5012",
      [
        "let saved: Uint8Array | null = null;",
        "function keep(open: (handle: number) => Uint8Array | null, handle: number): void {",
        "  saved = open(handle);",
        "}",
        "keep((handle) => bvView(handle), bvOpen(1));",
      ].join("\n"),
    ],
    [
      "in flight across an await in a later operand",
      "SC5008",
      [
        "function consume(bytes: Uint8Array, extra: number): number { return bytes.length + extra; }",
        "async function value(): Promise<number> { return 1; }",
        "async function read(handle: number): Promise<number> {",
        "  const view = bvView(handle);",
        "  if (view === null) return 0;",
        "  return consume(view, await value());",
        "}",
        "read(bvOpen(1)).then((n) => console.log(n));",
      ].join("\n"),
    ],
    [
      "passed to a native function that can call back into script",
      "SC5012",
      [
        "function run(handle: number): void {",
        "  const view = bvView(handle);",
        "  if (view !== null) bvVisit(view, () => bvFree(handle));",
        "}",
        "run(bvOpen(1));",
      ].join("\n"),
    ],
    [
      "returned from an async function",
      "SC5012",
      [
        "async function open(handle: number): Promise<Uint8Array | null> {",
        "  return bvView(handle);",
        "}",
        "open(bvOpen(1)).then((view) => console.log(view === null));",
      ].join("\n"),
    ],
  ];

  test.each(refusals)("a view %s is refused with %s", async (name, code, body) => {
    const outDir = join(cacheRoot, "refused", name.replaceAll(" ", "-"));
    mkdirSync(outDir, { recursive: true });
    const entry = join(outDir, "main.ts");
    writeFileSync(entry, `${declarations}\n${body}\n`);
    const result = await compile(entry, {
      outDir,
      outPath: join(outDir, "program"),
      ffiProfilePath: profile(outDir, [], true),
    });
    expect(result.ok, name).toBe(false);
    if (result.ok) return;
    expect(
      result.diagnostics.map((diagnostic) => diagnostic.code),
      result.diagnostics.map((diagnostic) => diagnostic.message).join("\n"),
    ).toEqual([code]);
    expect(result.diagnostics[0]!.message).toContain(
      "the view borrowed from 'bvView(…)' at main.ts:",
    );
  });

  test("a view passed to native code in a program with a retained callback is refused with SC5012", async () => {
    const outDir = join(cacheRoot, "reentrant");
    mkdirSync(outDir, { recursive: true });
    const entry = join(outDir, "main.ts");
    writeFileSync(
      entry,
      [
        declarations,
        "declare function bvOnTick(tick: () => void): void;",
        "function run(handle: number): number {",
        "  bvOnTick(() => bvFree(handle));",
        "  const view = bvView(handle);",
        "  return view === null ? 0 : bvSum(view);",
        "}",
        "console.log(run(bvOpen(1)));",
        "",
      ].join("\n"),
    );
    const path = join(outDir, "ffi.json");
    writeFileSync(
      path,
      JSON.stringify({
        ffi_format: 8,
        functions: [
          ...functions,
          ...extras,
          {
            name: "bvOnTick",
            symbol: "bv_on_tick",
            params: [
              { callback: { id: "tick", params: [], returns: "void", lifetime: "retained" } },
            ],
            returns: "void",
          },
        ],
      }),
    );
    const result = await compile(entry, {
      outDir,
      outPath: join(outDir, "program"),
      ffiProfilePath: path,
    });
    expect(result.ok).toBe(false);
    if (result.ok) return;
    expect(result.diagnostics.map((diagnostic) => diagnostic.code)).toEqual(["SC5012"]);
    expect(result.diagnostics[0]!.message).toContain("can run a retained callback into script");
  });

  test("a borrowed-bytes binding declared without null is refused with SC5003", async () => {
    const outDir = join(cacheRoot, "declaration");
    mkdirSync(outDir, { recursive: true });
    const entry = join(outDir, "main.ts");
    writeFileSync(
      entry,
      `${declarations.replace("Uint8Array | null", "Uint8Array")}\nconsole.log(bvView(0).length);\n`,
    );
    const result = await compile(entry, {
      outDir,
      outPath: join(outDir, "program"),
      ffiProfilePath: profile(outDir, [], true),
    });
    expect(result.ok).toBe(false);
    if (result.ok) return;
    expect(result.diagnostics[0]?.code).toBe("SC5003");
    expect(result.diagnostics[0]?.message).toContain("declare it as 'Uint8Array | null'");
  });

  // A lending method behind an abstract class: one module declares the
  // boundary, another the subclass that lends a view, a third one that
  // copies. Both are constructed, so the call through the boundary stays a
  // virtual call with two dispatch targets.
  function writeLeaves(dir: string): void {
    writeFileSync(
      join(dir, "leaf.ts"),
      [
        "export abstract class Leaf {",
        "  abstract view(handle: number): Uint8Array | null;",
        "}",
        "",
      ].join("\n"),
    );
    writeFileSync(
      join(dir, "native-leaf.ts"),
      [
        'import { Leaf } from "./leaf.js";',
        "declare function bvView(handle: number): Uint8Array | null;",
        "export class NativeLeaf extends Leaf {",
        "  view(handle: number): Uint8Array | null {",
        "    return bvView(handle);",
        "  }",
        "}",
        "",
      ].join("\n"),
    );
    writeFileSync(
      join(dir, "copy-leaf.ts"),
      [
        'import { Leaf } from "./leaf.js";',
        "export class CopyLeaf extends Leaf {",
        "  view(handle: number): Uint8Array | null {",
        "    return new Uint8Array([handle + 7]);",
        "  }",
        "}",
        "",
      ].join("\n"),
    );
  }

  const leafImports = [
    'import { Leaf } from "./leaf.js";',
    'import { NativeLeaf } from "./native-leaf.js";',
    'import { CopyLeaf } from "./copy-leaf.js";',
    "declare function bvOpen(fill: number): number;",
    "declare function bvFree(handle: number): void;",
    "declare function bvSum(bytes: Uint8Array): number;",
    "declare function bvFill(bytes: Uint8Array, value: number): void;",
  ].join("\n");

  test("a view a method lends through a virtual call is read and released", async () => {
    const outDir = join(cacheRoot, "virtual");
    mkdirSync(outDir, { recursive: true });
    writeLeaves(outDir);
    const entry = join(outDir, "main.ts");
    writeFileSync(
      entry,
      [
        leafImports,
        "function first(leaf: Leaf, handle: number): number {",
        "  const view = leaf.view(handle);",
        "  const value = view === null ? -1 : view[0]!;",
        "  bvFree(handle);",
        "  return value;",
        "}",
        "console.log(first(new NativeLeaf(), bvOpen(5)));",
        "console.log(first(new CopyLeaf(), 0));",
        "",
      ].join("\n"),
    );
    const result = await compile(entry, {
      sanitize,
      outDir,
      outPath: join(outDir, "program"),
      ffiProfilePath: profile(outDir, [nativeObject(outDir)], false),
    });
    if (!result.ok)
      throw new Error(
        result.diagnostics
          .map((diagnostic) => `${diagnostic.code}: ${diagnostic.message}`)
          .join("\n"),
      );
    const native = spawnSync(result.binaryPath, [], { encoding: "utf8", timeout: 10_000 });
    expect(native.error).toBeUndefined();
    expect(native.stderr).toBe("");
    expect(native.stdout).toBe("5\n7\n");
    expect(native.status).toBe(0);
  });

  // Each refusal through the boundary type, and its twin through the
  // subclass type, where the call is direct: the same code at the same line.
  // `body` names the parameter type `T`; `virtualOnly` follows it and
  // constructs the copying subclass only where the boundary type admits it.
  const virtualRefusals: [string, string, string, string][] = [
    [
      "kept in a field",
      "SC5005",
      [
        "class Box { data: Uint8Array | null = null; }",
        "const box = new Box();",
        "function keep(leaf: T, handle: number): void { box.data = leaf.view(handle); }",
        "keep(new NativeLeaf(), bvOpen(1));",
      ].join("\n"),
      "keep(new CopyLeaf(), 0);",
    ],
    [
      "read after its owner's release",
      "SC5011",
      [
        "function read(leaf: T, handle: number): number {",
        "  const view = leaf.view(handle);",
        "  if (view === null) return 0;",
        "  bvFree(handle);",
        "  return view[0]!;",
        "}",
        "console.log(read(new NativeLeaf(), bvOpen(1)));",
      ].join("\n"),
      "console.log(read(new CopyLeaf(), 0));",
    ],
  ];

  test.each(virtualRefusals)(
    "a view a method lends through a virtual call and %s is refused with %s, as through a direct call",
    async (name, code, body, virtualOnly) => {
      const refusal = async (type: string, tail: string): Promise<number> => {
        const outDir = join(cacheRoot, "virtual-refused", type, name.replaceAll(" ", "-"));
        mkdirSync(outDir, { recursive: true });
        writeLeaves(outDir);
        const entry = join(outDir, "main.ts");
        const source = `${leafImports}\n${body.replaceAll(": T,", `: ${type},`)}\n${tail}\n`;
        writeFileSync(entry, source);
        const result = await compile(entry, {
          outDir,
          outPath: join(outDir, "program"),
          ffiProfilePath: profile(outDir, [], false),
        });
        expect(result.ok, `${name} through ${type}`).toBe(false);
        if (result.ok) return -1;
        expect(
          result.diagnostics.map((diagnostic) => diagnostic.code),
          result.diagnostics.map((diagnostic) => diagnostic.message).join("\n"),
        ).toEqual([code]);
        const diagnostic = result.diagnostics[0]!;
        expect(diagnostic.message).toContain(
          "the view borrowed from 'bvView(…)' at native-leaf.ts:5",
        );
        expect(diagnostic.loc.file).toBe(entry);
        return source.slice(0, diagnostic.loc.start).split("\n").length;
      };
      const direct = await refusal("NativeLeaf", "");
      expect(await refusal("Leaf", virtualOnly)).toBe(direct);
    },
  );
});
