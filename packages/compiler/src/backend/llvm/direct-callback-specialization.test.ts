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
