import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { compile, deserializeModule } from "../../index.js";
import { validateModule } from "../../ir/validate.js";
import { emitLlvmModule, type LlvmTargetOptions } from "./emitter.js";

async function llvmFor(source: string, options?: LlvmTargetOptions): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-record-union-abi-"));
  try {
    const entry = join(dir, "main.ts");
    const output = join(dir, "main.ir.json");
    await writeFile(entry, source);
    const result = await compile(entry, {
      outDir: dir,
      outPath: output,
      outputKind: "ir",
      ...(options?.keepExports ? { keepExports: true } : {}),
    });
    if (!result.ok) {
      throw new Error(result.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    }
    const mod = deserializeModule(await readFile(output, "utf8"));
    expect(validateModule(mod)).toEqual([]);
    return emitLlvmModule(mod, options);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

function findFn(llvm: string, pattern: RegExp): string {
  const m = pattern.exec(llvm);
  if (!m) throw new Error(`missing LLVM function matching ${pattern}`);
  return m[0];
}

test("parseDecimal discriminated union returns flat register struct with zero heap/arena allocs", async () => {
  const src = `
type ParseOk = { readonly ok: true; readonly value: number; readonly next: number };
type ParseErr = { readonly ok: false; readonly code: number; readonly offset: number };
type ParseResult = ParseOk | ParseErr;

function parseDecimal(buf: Uint8Array, start: number, end: number): ParseResult {
  if (start >= end) return { ok: false, code: 1, offset: start };
  let value = 0;
  for (let i = start; i < end; i++) {
    const b = buf[i]!;
    if (b < 48 || b > 57) return { ok: false, code: 2, offset: i };
    value = value * 10 + (b - 48);
    if (value > 9007199254740991) return { ok: false, code: 3, offset: i };
  }
  return { ok: true, value, next: end };
}

export function run(buf: Uint8Array, iters: number): number {
  let sum = 0;
  for (let k = 0; k < iters; k++) {
    const r = parseDecimal(buf, 0, buf.length);
    if (r.ok) sum += r.value + r.next;
    else sum -= r.code + r.offset;
  }
  return sum;
}

console.log(run(new Uint8Array([49, 50, 51]), 10));
`;
  const llvm = await llvmFor(src);
  const pd = findFn(
    llvm,
    /^define internal \{ i32, i32, i64, i64 \} @sc_bf_parseDecimal\.i32\([^\n]*\{[^]*?^}/m,
  );
  const run = findFn(llvm, /^define internal double @sc_bf_run\.i32\([^\n]*\{[^]*?^}/m);
  const wrapper = findFn(llvm, /^define internal ptr @sc_bf_parseDecimal\([^\n]*\{[^]*?^}/m);

  expect(pd).not.toMatch(/@sc_rnew_/);
  expect(pd).not.toMatch(/@scr_alloc/);
  expect(run).toContain("call { i32, i32, i64, i64 } @sc_bf_parseDecimal.i32(");
  expect(run).not.toMatch(/@sc_rnew_/);
  expect(run).not.toMatch(/@scr_alloc/);
  expect(run).not.toMatch(/@scr_arena_/);
  expect(run).not.toMatch(/@sc_stag\./);
  expect(run).not.toMatch(/@sc_srelease\./);
  // Boxed wrapper still exists and materializes heap records for ordinary ABI callers.
  expect(wrapper).toContain("call { i32, i32, i64, i64 } @sc_bf_parseDecimal.i32(");
  expect(wrapper).toMatch(/@sc_rnew_/);

  // Toggling unboxRecordUnions: false restores boxed record allocation.
  const boxed = await llvmFor(src, { unboxRecordUnions: false });
  expect(boxed).not.toContain("define internal { i32, i32, i64, i64 } @sc_bf_parseDecimal.i32");
  expect(boxed).toMatch(/@sc_rnew_/);
});

test("forwarded unboxed producer chain eliminates allocations across multiple helpers", async () => {
  const llvm = await llvmFor(`
type Res = { ok: true; value: number; next: number } | { ok: false; code: number; offset: number };

function inner(x: number): Res {
  if (x < 0) return { ok: false, code: 1, offset: x };
  return { ok: true, value: x * 10, next: x + 1 };
}

function outer(x: number): Res {
  const r = inner(x);
  if (!r.ok) return r;
  return { ok: true, value: r.value + 1, next: r.next };
}

export function sumAll(n: number): number {
  let acc = 0;
  for (let i = -2; i < n; i++) {
    const r = outer(i);
    if (r.ok) acc += r.value + r.next;
    else acc -= r.code + r.offset;
  }
  return acc;
}
console.log(sumAll(5));
`);
  const inner = findFn(
    llvm,
    /^define internal \{ i32, i32, i64, i64 \} @sc_f_inner\.i32\([^\n]*\{[^]*?^}/m,
  );
  const outer = findFn(
    llvm,
    /^define internal \{ i32, i32, i64, i64 \} @sc_f_outer\.i32\([^\n]*\{[^]*?^}/m,
  );
  const sumAll = findFn(llvm, /^define internal double @sc_f_sumAll\.i32\([^\n]*\{[^]*?^}/m);
  expect(inner).not.toMatch(/@sc_rnew_|@scr_alloc/);
  expect(outer).not.toMatch(/@sc_rnew_|@scr_alloc/);
  expect(sumAll).not.toMatch(/@sc_rnew_|@scr_alloc|@scr_arena_|@sc_stag\.|@sc_srelease\./);
});

test("escaping call site boxes while non-escaping call site stays unboxed, and non-fresh passthrough stays boxed", async () => {
  const llvm = await llvmFor(`
type Res = { ok: true; value: number } | { ok: false; code: number };

function make(x: number): Res {
  if (x < 0) return { ok: false, code: -x };
  return { ok: true, value: x };
}

function identity(r: Res): Res {
  return r;
}

const kept: Res[] = [];
export function fast(n: number): number {
  let s = 0;
  for (let i = 0; i < n; i++) {
    const r = make(i);
    s += r.ok ? r.value : r.code;
  }
  return s;
}

export function escaping(x: number): boolean {
  const r = make(x);
  kept.push(r);
  const same = identity(r);
  return same === kept[kept.length - 1];
}

console.log(fast(5), escaping(7));
`);
  const fast = findFn(llvm, /^define internal double @sc_f_fast\.i32\([^\n]*\{[^]*?^}/m);
  const escaping = findFn(llvm, /^define internal i1 @sc_f_escaping\.i32\([^\n]*\{[^]*?^}/m);
  // Fast loop: zero record allocation.
  expect(fast).not.toMatch(/@sc_rnew_|@scr_alloc|@scr_arena_/);
  // Escaping site: boxes the result into a fresh heap record.
  expect(escaping).toMatch(/@sc_rnew_/);
  // Non-fresh passthrough `identity` must NOT unbox its return (preserves object identity).
  expect(llvm).not.toMatch(/^define internal \{[^}]+\} @sc_b?f_identity\.i32\(/m);
});

test("keepExports preserves boxed ptr ABI on exported boundary while internal callers unbox", async () => {
  const llvm = await llvmFor(
    `
type Res = { ok: true; value: number; next: number } | { ok: false; code: number };

export function parseOne(x: number): Res {
  if (x < 0) return { ok: false, code: 1 };
  return { ok: true, value: x, next: x + 1 };
}

export function driver(n: number): number {
  let s = 0;
  for (let i = 0; i < n; i++) {
    const r = parseOne(i);
    if (r.ok) s += r.value + r.next;
    else s -= r.code;
  }
  return s;
}
console.log(driver(4));
`,
    { keepExports: true },
  );
  // Exported C/external symbol returns boxed `ptr`, forwarding to the boxing wrapper.
  const ext = findFn(llvm, /^define ptr @parseOne\([^\n]*\{[^]*?^}/m);
  expect(ext).toContain("call ptr @sc_f_parseOne(");
  // Internal caller calls `.i32` unboxed struct entry with zero allocation.
  const driver = findFn(llvm, /^define internal double @sc_f_driver(?:\.i32)?\([^\n]*\{[^]*?^}/m);
  expect(driver).toContain("call { i32, i32, i64, i64 } @sc_f_parseOne.i32(");
  expect(driver).not.toMatch(/@sc_rnew_|@scr_alloc/);
});

test("debug builds keep boxed records for debugger inspection", async () => {
  const src = `
type Res = { ok: true; value: number } | { ok: false; code: number };
function make(x: number): Res { return x > 0 ? { ok: true, value: x } : { ok: false, code: 1 }; }
const r = make(3);
console.log(r.ok ? r.value : r.code);
`;
  const llvm = await llvmFor(src, { debugSources: new Map([["main.ts", src]]) });
  expect(llvm).not.toContain("@sc_f_make.i32");
});
