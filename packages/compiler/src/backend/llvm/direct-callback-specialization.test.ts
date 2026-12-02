import { execFileSync } from "node:child_process";
import { mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { expect, test } from "vitest";
import { compile } from "../../index.js";

function extractLlvmFunction(ll: string, pattern: RegExp): string | undefined {
  return pattern.exec(ll)?.[0];
}

test("monomorphizes direct function refs, static methods, and non-capturing arrows with zero closure allocs and NoThrow propagation", async () => {
  const source = `
import type { Int32, NoThrow } from "@scriptc/types";

function add(acc: number, x: number): number {
  return (acc + x) | 0;
}

function mul(acc: number, x: number): number {
  return Math.imul(acc, x);
}

class Ops {
  static sub(acc: number, x: number): number {
    return (acc - x) | 0;
  }

  static fold(xs: Int32Array, init: number, f: (acc: number, x: number) => number): number {
    let acc = init | 0;
    for (let i = 0; i < xs.length; i++) {
      acc = f(acc, xs[i]!) | 0;
    }
    return acc;
  }
}

function fold(xs: Int32Array, init: number, f: (acc: number, x: number) => number): Int32 {
  let acc = init | 0;
  for (let i = 0; i < xs.length; i++) {
    acc = f(acc, xs[i]!) | 0;
  }
  return acc;
}

function foldTwice(xs: Int32Array, init: number, f: (acc: number, x: number) => number): number {
  return fold(xs, fold(xs, init, f), f);
}

function mapInto(src: Int32Array, dst: Int32Array, f: (x: number, i: number) => number): void {
  const n = src.length < dst.length ? src.length : dst.length;
  for (let i = 0; i < n; i++) {
    dst[i] = f(src[i]!, i) | 0;
  }
}

function doubleOne(x: number): number {
  return (x * 2) | 0;
}

let visitSum = 0;
function accumulate(v: number): void {
  visitSum = (visitSum + v) | 0;
}

function forEach(xs: Int32Array, visit: (x: number, i: number) => void): void {
  for (let i = 0; i < xs.length; i++) {
    visit(xs[i]!, i);
  }
}

class TreeNode {
  val: number;
  left: TreeNode | null;
  right: TreeNode | null;
  constructor(val: number, left: TreeNode | null, right: TreeNode | null) {
    this.val = val;
    this.left = left;
    this.right = right;
  }
}

function visitTree(node: TreeNode | null, visit: (v: number) => void): void {
  if (node === null) return;
  visit(node.val);
  visitTree(node.left, visit);
  visitTree(node.right, visit);
}

// Unrelated throwing closure in the same module: proves indirect calls would
// otherwise poison computeMayThrow / NoThrow unless specialized to direct calls.
function throwingLeaf(x: number): number {
  if (x < 0) throw new RangeError("negative");
  return x;
}

export function otherDynamic(x: number): number {
  const fn = throwingLeaf;
  return fn(x);
}

export function sumDirect(xs: Int32Array): NoThrow<Int32> {
  const a = fold(xs, 0, add);
  const b = fold(xs, 0, add);
  return (a + b) | 0;
}

export function prodAndSub(xs: Int32Array): NoThrow<Int32> {
  const p = fold(xs, 1, mul);
  const s = fold(xs, 100, Ops.sub);
  return (p + s) | 0;
}

export function sumArrow(xs: Int32Array): NoThrow<Int32> {
  const localStep = (acc: number, x: number): number => (acc + x * 3) | 0;
  const a = fold(xs, 0, (acc, x) => (acc + x) | 0);
  const b = fold(xs, 0, localStep);
  const c = Ops.fold(xs, 0, add);
  const d = foldTwice(xs, 0, add);
  return (a + b + c + d) | 0;
}

export function mapAndVisit(src: Int32Array, dst: Int32Array): NoThrow<Int32> {
  mapInto(src, dst, doubleOne);
  visitSum = 0;
  forEach(dst, accumulate);
  return visitSum | 0;
}

// Escaping / capturing / identity-preserving fallback cases.
const savedCallbacks: ((acc: number, x: number) => number)[] = [];
function foldAndSave(
  xs: Int32Array,
  init: number,
  f: (acc: number, x: number) => number,
): number {
  savedCallbacks.push(f);
  let acc = init | 0;
  for (let i = 0; i < xs.length; i++) acc = f(acc, xs[i]!) | 0;
  return acc;
}

function makeNonCapturingArrow(): (x: number) => number {
  return (x: number) => x + 1;
}

export function fallbackChecks(xs: Int32Array, factor: number): number {
  const cap = fold(xs, 0, (acc, x) => (acc + Math.imul(x, factor)) | 0);
  const esc = foldAndSave(xs, 0, add);
  const a1 = makeNonCapturingArrow();
  const a2 = makeNonCapturingArrow();
  const distinctIdentity = a1 === a2 ? 1000 : 0;
  return (cap + esc + distinctIdentity + savedCallbacks.length) | 0;
}

const xs = new Int32Array([1, 2, 3, 4]);
const dst = new Int32Array(4);
const tree = new TreeNode(
  10,
  new TreeNode(20, null, null),
  new TreeNode(30, new TreeNode(40, null, null), null),
);
visitSum = 0;
visitTree(tree, accumulate);
const treeTotal = visitSum;

let caught = "";
try {
  otherDynamic(-1);
} catch (e) {
  caught = (e as Error).name + ":" + (e as Error).message;
}

console.log(
  sumDirect(xs),
  prodAndSub(xs),
  sumArrow(xs),
  mapAndVisit(xs, dst),
  treeTotal,
  fallbackChecks(xs, 5),
  otherDynamic(7),
  caught,
);
`;

  const dir = await mkdtemp(join(tmpdir(), "scriptc-direct-cb-"));
  try {
    await symlink(resolve(process.cwd(), "node_modules"), join(dir, "node_modules"));
    const entry = join(dir, "main.ts");
    const llPath = join(dir, "main.ll");
    const binPath = join(dir, "main");
    await writeFile(entry, source);

    const llRes = await compile(entry, {
      outDir: dir,
      outPath: llPath,
      outputKind: "llvm",
      keepExports: true,
    });
    expect(llRes.ok, llRes.ok ? "" : llRes.diagnostics.map((d) => d.message).join("\n")).toBe(true);
    const ll = await readFile(llPath, "utf8");

    // 1. Specialized NoThrow callers: zero closure allocation/RC, zero @scr_exc_active.
    for (const name of ["sumDirect", "prodAndSub", "sumArrow", "mapAndVisit"]) {
      const fnDef = extractLlvmFunction(
        ll,
        new RegExp(`^define internal [^\\n]*@sc_b?f_${name}(?:\\.i32)?\\([^]*?^}`, "m"),
      );
      expect(fnDef, `missing LLVM def for ${name}`).toBeDefined();
      expect(fnDef).not.toContain("scr_closure");
      expect(fnDef).not.toContain("@scr_exc_active");
      expect(fnDef).not.toContain("%ScrClosure");
    }

    // 2. Deduplication: sumDirect calls fold(xs, 0, add) twice -> same specialized symbol twice.
    const sumDirectDef = extractLlvmFunction(
      ll,
      /^define internal [^\n]*@sc_b?f_sumDirect(?:\.i32)?\([^]*?^}/m,
    )!;
    const foldCallsInSumDirect = [...sumDirectDef.matchAll(/@sc_b?f_fold_fn\d+(?:\.i32)?/g)].map(
      (m) => m[0],
    );
    expect(foldCallsInSumDirect).toHaveLength(2);
    expect(foldCallsInSumDirect[0]).toBe(foldCallsInSumDirect[1]);

    // 3. Specialized fold / Ops.fold / forEach / mapInto clones:
    // zero indirect calls, zero closure refs, zero @scr_exc_active!
    const specFoldDefs = [
      ...ll.matchAll(/^define internal [^\n]*@sc_bf_fold_fn\d+\.i32\([^]*?^}/gm),
    ].map((m) => m[0]);
    expect(specFoldDefs.length).toBeGreaterThanOrEqual(4); // add, mul, Ops.sub, arrow, localStep
    for (const def of specFoldDefs) {
      expect(def).not.toContain("scr_closure");
      expect(def).not.toContain("@scr_exc_active");
      expect(def).not.toContain("callback.indirect");
      // Direct call to target (never `call ... %tN(` indirect pointer call)
      expect(def).not.toMatch(/call [^\n]* %t\d+\(/);
      expect(def).toMatch(/call (?:i32|double) @sc_f_/);
    }

    const specVisitTree = extractLlvmFunction(
      ll,
      /^define internal [^\n]*@sc_b?f_visitTree_fn\d+\([^]*?^}/m,
    );
    expect(specVisitTree).toBeDefined();
    expect(specVisitTree).not.toContain("scr_closure");
    expect(specVisitTree).not.toContain("callback.indirect");
    expect(specVisitTree).toContain("@sc_f_accumulate");

    // 4. Compile native binary and run under RC audit (and sanitizers when SCRIPTC_SAN=1).
    const binRes = await compile(entry, {
      outDir: dir,
      outPath: binPath,
      sanitize: process.env["SCRIPTC_SAN"] === "1",
    });
    expect(binRes.ok, binRes.ok ? "" : binRes.diagnostics.map((d) => d.message).join("\n")).toBe(
      true,
    );
    const stdout = execFileSync(binPath, [], {
      encoding: "utf8",
      timeout: 15000,
      env: { ...process.env, SCR_RC_AUDIT: "1" },
    }).trim();

    // Expected:
    // xs = [1, 2, 3, 4], sum = 10, prod = 24
    // sumDirect: 10 + 10 = 20
    // prodAndSub: 24 + (100 - 10) = 114
    // sumArrow: 10 + 30 + 10 + 20 = 70
    // mapAndVisit: sum([2, 4, 6, 8]) = 20
    // treeTotal: 10 + 20 + 30 + 40 = 100
    // fallbackChecks(xs, 5): cap=50 + esc=10 + distinctIdentity=0 + savedCallbacks.length=1 = 61
    // otherDynamic(7) = 7
    expect(stdout).toBe("20 114 70 20 100 61 7 RangeError:negative");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}, 45000);

test("NoThrow still rejects a specialized higher-order call when the concrete callback may throw", async () => {
  const source = `
import type { NoThrow } from "@scriptc/types";

function mayFail(acc: number, x: number): number {
  if (x < 0) throw new RangeError("neg");
  return acc + x;
}

function fold(xs: Int32Array, init: number, f: (acc: number, x: number) => number): number {
  let acc = init;
  for (let i = 0; i < xs.length; i++) acc = f(acc, xs[i]!);
  return acc;
}

export function badCaller(xs: Int32Array): NoThrow<number> {
  return fold(xs, 0, mayFail);
}

console.log(badCaller(new Int32Array([1, 2])));
`;
  const dir = await mkdtemp(join(tmpdir(), "scriptc-direct-cb-reject-"));
  try {
    await symlink(resolve(process.cwd(), "node_modules"), join(dir, "node_modules"));
    const entry = join(dir, "main.ts");
    await writeFile(entry, source);
    const res = await compile(entry, {
      outDir: dir,
      outPath: join(dir, "main.ll"),
      outputKind: "llvm",
      keepExports: true,
    });
    expect(res.ok).toBe(false);
    if (!res.ok) {
      expect(res.diagnostics.some((d) => d.code === "SC7001")).toBe(true);
      expect(res.diagnostics[0]!.message).toContain("mayFail");
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}, 30000);

test("freestanding wasm32 monomorphizes direct function refs and non-capturing arrows with zero closure allocations", async () => {
  const source = `
import type { Int32, NoThrow } from "@scriptc/types";

const DATA = new Int32Array([3, 5, 7, 11]);

function add(acc: number, x: number): number {
  return (acc + x) | 0;
}

function fold(xs: Int32Array, init: number, f: (acc: number, x: number) => number): Int32 {
  let acc = init | 0;
  for (let i = 0; i < xs.length; i++) {
    acc = f(acc, xs[i]!) | 0;
  }
  return acc;
}

export function sumDirect(): NoThrow<Int32> {
  return fold(DATA, 0, add);
}

export function sumWeighted(): NoThrow<Int32> {
  return fold(DATA, 0, (acc, x) => (acc + x * 2) | 0);
}
`;
  const dir = await mkdtemp(join(tmpdir(), "scriptc-direct-cb-wasm32-"));
  try {
    await symlink(resolve(process.cwd(), "node_modules"), join(dir, "node_modules"));
    const entry = join(dir, "main.ts");
    const outWasm = join(dir, "main.wasm");
    const outLl = join(dir, "main.ll");
    await writeFile(entry, source);

    const llRes = await compile(entry, {
      target: "wasm32",
      outputKind: "llvm",
      outDir: dir,
      outPath: outLl,
      keepExports: true,
    });
    expect(llRes.ok, llRes.ok ? "" : llRes.diagnostics.map((d) => d.message).join("\n")).toBe(true);
    const ll = await readFile(outLl, "utf8");
    expect(ll).not.toContain("scr_closure_new");
    for (const name of ["sumDirect", "sumWeighted"]) {
      const fnDef = extractLlvmFunction(
        ll,
        new RegExp(`^define [^\\n]*@(?:sc_b?f_)?${name}(?:\\.i32)?\\([^]*?^}`, "m"),
      );
      expect(fnDef).toBeDefined();
      expect(fnDef).not.toContain("scr_closure");
      expect(fnDef).not.toContain("@scr_exc_active");
    }
    const specFoldWasm = [
      ...ll.matchAll(/^define [^\n]*@sc_b?f_fold_fn\d+(?:\.i32)?\([^]*?^}/gm),
    ].map((m) => m[0]);
    expect(specFoldWasm.length).toBeGreaterThanOrEqual(2);
    for (const def of specFoldWasm) {
      expect(def).not.toContain("scr_closure");
      expect(def).not.toContain("@scr_exc_active");
      expect(def).not.toContain("callback.indirect");
    }

    const wasmRes = await compile(entry, {
      target: "wasm32",
      outputKind: "wasm",
      outDir: dir,
      outPath: outWasm,
    });
    expect(wasmRes.ok, wasmRes.ok ? "" : wasmRes.diagnostics.map((d) => d.message).join("\n")).toBe(
      true,
    );
    const bytes = new Uint8Array(await readFile(outWasm));
    expect(bytes.length).toBeGreaterThan(8);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}, 45000);

test("monomorphizes capturing closures (read-only, mutable stack cells, RC-managed, nested, forwarded, exception-safe, and shared escaping) with zero closure/box allocs", async () => {
  const source = `
import type { Int32, NoThrow, UInt64 } from "@scriptc/types";

class Scope {
  readonly id: Int32;
  constructor(id: Int32) {
    this.id = id;
  }
}

class Context {
  nextId: Int32 = 1;
  depth: Int32 = 0;
  readonly scopes: Scope[] = [new Scope(1), new Scope(2), new Scope(3), new Scope(4)];

  enter(_name: string): NoThrow<Scope> {
    const idx: Int32 = this.depth & 3;
    this.depth = (this.depth + 1) | 0;
    this.nextId = (this.nextId + 1) | 0;
    return this.scopes[idx]!;
  }

  exit(_s: Scope): NoThrow<void> {
    this.depth = (this.depth - 1) | 0;
  }
}

class Metric {
  readonly weight: Int32;
  constructor(weight: Int32) {
    this.weight = weight;
  }
}

type TagRec = { readonly scale: number; readonly label: string };

function withScope<T>(ctx: Context, name: string, fn: (s: Scope) => T): T {
  const s = ctx.enter(name);
  const res = fn(s);
  ctx.exit(s);
  return res;
}

function withOuterScope<T>(ctx: Context, name: string, fn: (s: Scope) => T): T {
  return withScope(ctx, name, fn);
}

function repeatRec(n: Int32, fn: (i: Int32) => void): void {
  if (n <= 0) return;
  fn(n);
  repeatRec((n - 1) | 0, fn);
}

// Unrelated throwing closure in the same module to prove NoThrow requires direct calls.
function unrelatedThrowing(x: number): number {
  if (x < 0) throw new RangeError("neg");
  return x;
}
export function keepThrowingClosure(x: number): number {
  const f = unrelatedThrowing;
  return f(x);
}

// 1. Read-only captures across primitives, typed arrays, DataView, strings, classes, records.
export function workReadOnly(
  ctx: Context,
  a: Int32,
  u: UInt64,
  f: number,
  flag: boolean,
  buf: Uint8Array,
  view: DataView,
  label: string,
  metric: Metric,
  rec: TagRec,
): NoThrow<Int32> {
  return (
    withScope(ctx, "ro", (s) => {
      const b0 = buf.length > 0 ? buf[0]! : 0;
      let v0 = 0;
      if (view.byteLength >= 4) v0 = view.getInt32(0, true);
      const uLo = Number(u & 0xffn) | 0;
      const bonus = flag ? (f | 0) : 0;
      return (
        (a + uLo + bonus + b0 + v0 + label.length + metric.weight + rec.scale + rec.label.length + s.id) |
        0
      );
    }) | 0
  );
}

// 2. Mutable primitive capture + omitted-parameter signature adapter + NoThrow.
export function workMutablePrimitive(ctx: Context, a: Int32, buf: Uint8Array): NoThrow<Int32> {
  let acc: Int32 = 0;
  let toggled = false;
  const r = withScope(ctx, "mut", (s) => {
    const b0 = buf.length > 0 ? buf[0]! : 0;
    acc = (acc + a + b0 + s.id) | 0;
    toggled = !toggled;
    return acc;
  });
  withScope(ctx, "omit", () => {
    acc = (acc + (toggled ? 10 : 0)) | 0;
  });
  return (r + acc) | 0;
}

// 3. Nested scopes + forwarding wrapper sharing mutable + read-only captures, NoThrow.
export function workNested(ctx: Context, base: Int32): NoThrow<Int32> {
  let acc: Int32 = base;
  return (
    withOuterScope(ctx, "outer", (s1) =>
      withScope(ctx, "inner", (s2) => {
        acc = (acc + s1.id * 10 + s2.id) | 0;
        return acc;
      }),
    ) | 0
  );
}

// 4. Mutable RC-managed captures (string, Uint8Array, record, class | null) + throw/catch safety.
export function workMutableRc(ctx: Context, seed: string, shouldThrow: boolean): string {
  let text = seed;
  let arr = new Uint8Array([1, 2]);
  let rec: TagRec = { scale: 1, label: "init" };
  let holder: Metric | null = seed.length > 999 ? new Metric(0) : null;
  let count: Int32 = 0;
  try {
    withScope(ctx, "rc", (s) => {
      text = text + ":" + s.id;
      arr = new Uint8Array([arr[0]! + s.id, 9]);
      rec = { scale: (rec.scale + s.id) | 0, label: text };
      holder = new Metric((s.id + 5) | 0);
      count = (count + 1) | 0;
      if (shouldThrow) {
        text = text + "!boom";
        throw new Error("mid-scope");
      }
      text = text + ":ok";
    });
  } catch (e) {
    ctx.depth = 0;
    text = text + "|caught:" + (e as Error).message;
  }
  const h: Metric | null = holder;
  const hw = h !== null ? h.weight : 0;
  return text + "|" + arr[0]! + "|" + rec.scale + "|" + hw + "|" + count;
}

// 5. Generic return types (void, UInt64, Float64, boolean, string, record, class, union).
export function workGenericReturns(ctx: Context, seed: UInt64): string {
  const u: UInt64 = withScope(ctx, "u64", (s) => (seed + BigInt(s.id)) & 0xffffffffffffffffn);
  const f: number = withScope(ctx, "f64", (s) => s.id + 0.5);
  const b: boolean = withScope(ctx, "bool", (s) => s.id > 0);
  const str: string = withScope(ctx, "str", (s) => "s" + s.id);
  const rec: TagRec = withScope(ctx, "rec", (s) => ({ scale: s.id, label: str }));
  const cls: Metric = withScope(ctx, "cls", (s) => new Metric((s.id + 2) | 0));
  const uni: string | number = withScope(ctx, "uni", (s) => (b ? str : s.id));
  let sumRec: Int32 = 0;
  repeatRec(4, (i) => {
    sumRec = (sumRec + i) | 0;
  });
  return u.toString() + "|" + f + "|" + b + "|" + rec.label + "|" + cls.weight + "|" + uni + "|" + sumRec;
}

// 6. Mutable capture ALSO captured by an escaping closure (in caller AND returned past frame exit).
export function makeSharedEscapingReader(ctx: Context): () => number {
  let shared: Int32 = 10;
  const externalReader = (): Int32 => shared;
  withScope(ctx, "shared1", (s) => {
    shared = (shared + s.id) | 0;
  });
  const after1 = externalReader();
  const innerReader = withScope(ctx, "shared2", (s) => {
    shared = (shared + s.id * 2) | 0;
    return (): number => shared + after1;
  });
  shared = (shared + 100) | 0;
  return innerReader;
}

// 7. Escaping callback parameter MUST NOT be specialized.
const saved: ((s: Scope) => number)[] = [];
function withEscapingCallback(ctx: Context, fn: (s: Scope) => number): Int32 {
  saved.push(fn);
  const s = ctx.enter("esc");
  const r = fn(s) | 0;
  ctx.exit(s);
  return r;
}

export function workEscapingNegative(ctx: Context, k: Int32): Int32 {
  let n: Int32 = k;
  const r1 = withEscapingCallback(ctx, (s) => {
    n = (n + s.id) | 0;
    return n;
  });
  const r2 = saved[saved.length - 1]!(new Scope(5));
  return (r1 + r2) | 0;
}

const ctx = new Context();
const buf = new Uint8Array([7, 8, 9, 10]);
const dv = new DataView(new ArrayBuffer(4));
dv.setInt32(0, 12, true);
const metric = new Metric(3);
const rec: TagRec = { scale: 4, label: "hi" };

const escapedReader = makeSharedEscapingReader(ctx);

console.log(
  workReadOnly(ctx, 5, 0x100000002n, 6.7, true, buf, dv, "abc", metric, rec),
  workMutablePrimitive(ctx, 5, buf),
  workNested(ctx, 100),
  workMutableRc(ctx, "a", false),
  workMutableRc(ctx, "b", true),
  workGenericReturns(ctx, 100n),
  escapedReader(),
  workEscapingNegative(ctx, 20),
  keepThrowingClosure(9),
);
`;

  const dir = await mkdtemp(join(tmpdir(), "scriptc-capturing-cb-"));
  try {
    await symlink(resolve(process.cwd(), "node_modules"), join(dir, "node_modules"));
    const entry = join(dir, "main.ts");
    const llPath = join(dir, "main.ll");
    const binPath = join(dir, "main");
    await writeFile(entry, source);

    const llRes = await compile(entry, {
      outDir: dir,
      outPath: llPath,
      outputKind: "llvm",
      keepExports: true,
    });
    expect(llRes.ok, llRes.ok ? "" : llRes.diagnostics.map((d) => d.message).join("\n")).toBe(true);
    const ll = await readFile(llPath, "utf8");

    // 1. NoThrow callers with read-only, mutable primitive, and nested capturing callbacks:
    // ZERO scr_closure*, ZERO scr_box_*, ZERO indirect calls, ZERO @scr_exc_active!
    for (const name of ["workReadOnly", "workMutablePrimitive", "workNested"]) {
      const fnDef = extractLlvmFunction(
        ll,
        new RegExp(`^define internal [^\\n]*@sc_b?f_${name}(?:\\.i32)?\\([^]*?^}`, "m"),
      );
      expect(fnDef, `missing LLVM def for ${name}`).toBeDefined();
      expect(fnDef).not.toContain("scr_closure");
      expect(fnDef).not.toContain("scr_box_");
      expect(fnDef).not.toContain("%ScrClosure");
      expect(fnDef).not.toContain("%ScrBox");
      expect(fnDef).not.toContain("@scr_exc_active");
      expect(fnDef).not.toMatch(/call [^\n]* %t\d+\(/);
    }

    // 2. workMutableRc: mutable RC-managed captures use stack cells (0 scr_closure, 0 scr_box_).
    const rcDef = extractLlvmFunction(
      ll,
      /^define internal [^\n]*@sc_b?f_workMutableRc(?:\.i32)?\([^]*?^}/m,
    );
    expect(rcDef).toBeDefined();
    expect(rcDef).not.toContain("scr_closure");
    expect(rcDef).not.toContain("scr_box_");
    expect(rcDef).not.toContain("%ScrClosure");
    expect(rcDef).not.toContain("%ScrBox");

    // 3. Specialized withScope clones: 0 scr_closure, 0 indirect calls.
    const specWithScopeDefs = [
      ...ll.matchAll(/^define internal [^\n]*@sc_b?f_withScope[^\n]*_fn\d+(?:\.i32)?\([^]*?^}/gm),
    ].map((m) => m[0]);
    expect(specWithScopeDefs.length).toBeGreaterThanOrEqual(4);
    for (const def of specWithScopeDefs) {
      expect(def).not.toContain("scr_closure");
      expect(def).not.toContain("callback.indirect");
      expect(def).not.toMatch(/call [^\n]* %t\d+\(/);
    }

    // 4. Escaping negative test: withEscapingCallback MUST NOT have a specialized clone.
    expect(ll).not.toMatch(/@sc_b?f_withEscapingCallback[^\n]*_fn\d+/);

    // 5. Compile native binary and run under SCR_RC_AUDIT=1 (and ASan/UBSan when SCRIPTC_SAN=1).
    const binRes = await compile(entry, {
      outDir: dir,
      outPath: binPath,
      sanitize: process.env["SCRIPTC_SAN"] === "1",
    });
    expect(binRes.ok, binRes.ok ? "" : binRes.diagnostics.map((d) => d.message).join("\n")).toBe(
      true,
    );
    const stdout = execFileSync(binPath, [], {
      encoding: "utf8",
      timeout: 15000,
      env: { ...process.env, SCR_RC_AUDIT: "1" },
    }).trim();

    // Expected:
    // workReadOnly: 5 + 2 + 6 + 7 + 12 + 3 + 3 + 4 + 2 + 1 = 45
    // workMutablePrimitive: acc = 0+5+7+1=13, r=13, omit adds 10 -> acc=23, r+acc = 36
    // workNested: outer s1.id=1, inner s2.id=2 -> 100 + 10 + 2 = 112
    // workMutableRc(ctx, "a", false): "a:1:ok|2|2|6|1"
    // workMutableRc(ctx, "b", true): "b:1!boom|caught:mid-scope|2|2|6|1"
    // workGenericReturns: "101|1.5|true|s1|3|s1|10"
    // makeSharedEscapingReader: shared=10 -> +1=11 (after1=11) -> +2=13 -> +100=113, innerReader()=113+11=124 (called after frame returns!)
    // workEscapingNegative(ctx, 20): r1=21, r2=26 -> 47
    // keepThrowingClosure(9): 9
    expect(stdout).toBe(
      "45 36 112 a:1:ok|2|2|6|1 b:1!boom|caught:mid-scope|2|2|6|1 101|1.5|true|s1|3|s1|10 124 47 9",
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}, 45000);

test("freestanding wasm32 monomorphizes capturing closures (read-only, mutable stack cells, nested) with zero closure/box allocs", async () => {
  const source = `
import type { Int32, NoThrow } from "@scriptc/types";

const DATA = new Uint8Array([3, 5, 7, 11]);

class Scope {
  readonly id: Int32;
  constructor(id: Int32) {
    this.id = id;
  }
}

class Context {
  depth: Int32 = 0;
  readonly scopes: Scope[] = [new Scope(1), new Scope(2)];
  enter(): NoThrow<Scope> {
    const idx: Int32 = this.depth & 1;
    this.depth = (this.depth + 1) | 0;
    return this.scopes[idx]!;
  }
  exit(_s: Scope): NoThrow<void> {
    this.depth = (this.depth - 1) | 0;
  }
}

const CTX = new Context();

function withScope<T>(ctx: Context, fn: (s: Scope) => T): T {
  const s = ctx.enter();
  const res = fn(s);
  ctx.exit(s);
  return res;
}

export function runCapturingWasm(a: Int32): NoThrow<Int32> {
  let acc: Int32 = a;
  return (
    withScope(CTX, (s1) =>
      withScope(CTX, (s2) => {
        acc = (acc + DATA[0]! + s1.id + s2.id) | 0;
        return acc;
      }),
    ) | 0
  );
}
`;
  const dir = await mkdtemp(join(tmpdir(), "scriptc-capturing-cb-wasm32-"));
  try {
    await symlink(resolve(process.cwd(), "node_modules"), join(dir, "node_modules"));
    const entry = join(dir, "main.ts");
    const outWasm = join(dir, "main.wasm");
    const outLl = join(dir, "main.ll");
    await writeFile(entry, source);

    const llRes = await compile(entry, {
      target: "wasm32",
      outputKind: "llvm",
      outDir: dir,
      outPath: outLl,
      keepExports: true,
    });
    expect(llRes.ok, llRes.ok ? "" : llRes.diagnostics.map((d) => d.message).join("\n")).toBe(true);
    const ll = await readFile(outLl, "utf8");
    expect(ll).not.toContain("scr_closure_new");
    expect(ll).not.toContain("scr_box_new");

    const fnDef = extractLlvmFunction(
      ll,
      /^define [^\n]*@(?:sc_b?f_)?runCapturingWasm(?:\.i32)?\([^]*?^}/m,
    );
    expect(fnDef).toBeDefined();
    expect(fnDef).not.toContain("scr_closure");
    expect(fnDef).not.toContain("scr_box_");
    expect(fnDef).not.toContain("@scr_exc_active");

    const specClones = [
      ...ll.matchAll(/^define [^\n]*@sc_b?f_withScope[^\n]*_fn\d+(?:\.i32)?\([^]*?^}/gm),
    ].map((m) => m[0]);
    expect(specClones.length).toBeGreaterThanOrEqual(2);
    for (const def of specClones) {
      expect(def).not.toContain("scr_closure");
      expect(def).not.toContain("scr_box_");
      expect(def).not.toContain("@scr_exc_active");
      expect(def).not.toContain("callback.indirect");
    }

    const wasmRes = await compile(entry, {
      target: "wasm32",
      outputKind: "wasm",
      outDir: dir,
      outPath: outWasm,
    });
    expect(wasmRes.ok, wasmRes.ok ? "" : wasmRes.diagnostics.map((d) => d.message).join("\n")).toBe(
      true,
    );
    const bytes = new Uint8Array(await readFile(outWasm));
    expect(bytes.length).toBeGreaterThan(8);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}, 45000);
