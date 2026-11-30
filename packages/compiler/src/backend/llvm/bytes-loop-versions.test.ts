import { execFileSync } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { compile } from "../../index.js";
import {
  BIGINT_T,
  BOOL,
  BYTES_U8,
  F64,
  VOID,
  type IrExpr,
  type IrFunction,
  type IrLocal,
  type IrModule,
  type IrStmt,
  type IrType,
} from "../../ir/ir.js";
import { analyzeIntegerRanges } from "../../ir/integer-ranges.js";
import { matchIntegerCountedForLoop, matchIntegerPairedForLoop } from "../../ir/integer-loops.js";
import { findInitializedByteLoopBindings } from "./byte-windows.js";
import { matchBytesLoopVersion, type BytesLoopVersion } from "./bytes-loop-versions.js";
import { emitLlvmModule } from "./emitter.js";

const loc = { file: "versions.ts", start: 0, end: 0 };
const f64s: IrType = { kind: "bytes", elem: "f64" };
const i32s: IrType = { kind: "bytes", elem: "i32" };
const num = (value: number): IrExpr => ({ kind: "numLit", value, type: F64, loc });
const ref = (localId: string, type: IrType = F64): IrExpr => ({
  kind: "varRef",
  localId,
  type,
  loc,
});
const bin = (op: string, left: IrExpr, right: IrExpr): IrExpr =>
  ({ kind: "bin", op, left, right, type: F64, loc }) as IrExpr;
const get = (receiver: IrExpr, index: IrExpr): IrExpr => ({
  kind: "bytesIntrinsic",
  method: "get",
  receiver,
  args: [index],
  invalidNaN: true,
  type: F64,
  loc,
});
const set = (arr: IrExpr, index: IrExpr, value: IrExpr): IrStmt => ({
  kind: "bytesSet",
  arr,
  index,
  value,
  loc,
});
const counted = (
  body: IrStmt[],
  limit: IrExpr = ref("n"),
  counter = "i",
): IrStmt & { kind: "for" } => ({
  kind: "for",
  init: { kind: "varDecl", localId: counter, init: num(0), loc },
  cond: { kind: "bin", op: "<", left: ref(counter), right: limit, type: BOOL, loc },
  update: { kind: "assign", localId: counter, value: bin("+", ref(counter), num(1)), loc },
  body,
  loc,
});
const local = (
  id: string,
  type: IrType,
  mutable = false,
  extra: Partial<IrLocal> = {},
): IrLocal => ({
  id,
  name: id,
  type,
  mutable,
  ...extra,
});

function fn(body: IrStmt[], extra: IrLocal[] = []): IrFunction {
  return {
    name: "kernel",
    params: [
      { localId: "out", name: "out", type: f64s },
      { localId: "src", name: "src", type: f64s },
      { localId: "table", name: "table", type: i32s },
      { localId: "n", name: "n", type: F64 },
      { localId: "k", name: "k", type: F64 },
    ],
    returnType: VOID,
    locals: [
      local("out", f64s),
      local("src", f64s),
      local("table", i32s),
      local("n", F64),
      local("k", F64),
      local("i", F64, true),
      local("j", F64, true),
      ...extra,
    ],
    body,
    loc,
  };
}

function match(
  f: IrFunction,
  loop: IrStmt & { kind: "for" },
  captured: string[] = [],
  scalarStrings: string[] = [],
): BytesLoopVersion | null {
  const ranges = analyzeIntegerRanges(f);
  const locals = new Map(f.locals.map((l) => [l.id, l]));
  return matchBytesLoopVersion(loop, matchIntegerCountedForLoop(loop, locals, ranges), {
    locals,
    invariantGlobals: new Set(),
    captured: new Set(captured),
    ranges,
    initialized: findInitializedByteLoopBindings(f).get(loop) ?? new Set(),
    proven: new Set(),
    workers: false,
    owned: new Set(),
    scalarStrings: new Set(scalarStrings),
  });
}

test("a counted loop's affine accesses get one guard and exact operand ranges", () => {
  const shifted = bin("+", ref("i"), num(1));
  const loop = counted([set(ref("out", f64s), ref("i"), get(ref("src", f64s), shifted))]);
  const version = match(fn([loop]), loop)!;
  expect(version).not.toBeNull();
  expect(version.bounds.size).toBe(2);
  expect(version.receivers.map((r) => r.ref.kind === "varRef" && r.ref.localId)).toEqual([
    "out",
    "src",
  ]);
  expect(version.affine.map((c) => [c.scale, c.minOffset, c.maxEnd])).toEqual([
    [1, 0, 0],
    [1, 1, 1],
  ]);
  // `n` is unproven: the guard bounds the counter so `i + 1` stays exact.
  expect(version.counted?.limitGuarded).toBe(true);
  expect(version.counterBound).toBe(Number.MAX_SAFE_INTEGER - 1);
  expect(version.ranges.get(shifted)).toEqual({ min: 1, max: Number.MAX_SAFE_INTEGER });
});

test("invariant terms without a range are tested by the guard", () => {
  // for (let i = 0; i < n; i++) out[i] = src[k + i], with `k` a parameter
  const shifted = bin("+", ref("k"), ref("i"));
  const loop = counted([set(ref("out", f64s), ref("i"), get(ref("src", f64s), shifted))]);
  const kernel = fn([loop]);
  const version = match(kernel, loop)!;
  expect([...version.guarded]).toEqual(["v1:k"]);
  expect(version.affine.map((c) => c.terms.map((t) => t.key))).toEqual([[], ["v1:k"]]);
  // In the fast copy the term has the range the guard tests.
  expect(version.ranges.get(shifted.kind === "bin" ? shifted.left : shifted)).toEqual({
    min: -(2 ** 32),
    max: 2 ** 32,
  });
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "__main",
    functions: [
      { name: "__main", params: [], returnType: VOID, locals: [], body: [], loc },
      kernel,
    ],
  };
  const body = /^define internal [^\n]*@sc_bf_kernel[^]*?^}/m.exec(emitLlvmModule(mod))![0];
  const guard = body.slice(0, body.search(/^bytes\.version\.(fast|slow)\d+:$/m));
  // -2^32 <= k <= 2^32, and k is the double of its frozen integer.
  expect(guard).toMatch(/fcmp oge double %\S+, 0xC1F0000000000000/);
  expect(guard).toMatch(/fcmp ole double %\S+, 0x41F0000000000000/);
  expect(guard).toMatch(/freeze i64/);
  const fast = /^bytes\.version\.fast\d+:$[^]*?^bytes\.version\.done\d+:$/m.exec(body)![0];
  expect(fast).not.toContain("bytes.index");
  expect(body.slice(0, body.indexOf(fast))).toContain("bytes.index.invalid");
});

test("statically ranged indices compare one constant with the length", () => {
  const masked = bin("&", bin("^", ref("i"), ref("k")), num(255));
  const loop = counted([set(ref("out", f64s), num(0), get(ref("table", i32s), masked))]);
  const version = match(fn([loop]), loop)!;
  expect(version.fixed.map((c) => [version.receivers[c.receiver]!.ref, c.end])).toEqual([
    [ref("out", f64s), 0],
    [ref("table", i32s), 255],
  ]);
  expect(version.affine).toEqual([]);
  expect(version.counted).toBeNull();
  // A uint32 index (an array counter's range) gets no guard: no typed array
  // in practice has 2^31 elements.
  const wide = bin(">>>", bin("^", ref("i"), ref("k")), num(0));
  const unbounded = counted([set(ref("out", f64s), num(0), get(ref("table", i32s), wide))]);
  expect(match(fn([unbounded]), unbounded)!.fixed).toEqual([{ receiver: 0, end: 0 }]);
});

test("scaled counters and body temps resolve to their receiver and index", () => {
  const temps = [local("view", f64s), local("at", F64)];
  const at = bin("+", bin("*", ref("i"), num(4)), num(3));
  const loop = counted([
    { kind: "varDecl", localId: "view", init: ref("src", f64s), loc },
    { kind: "varDecl", localId: "at", init: at, loc },
    set(ref("view", f64s), ref("at"), num(1)),
    // (The integer counted loop needs one direct counter index.)
    set(ref("out", f64s), ref("i"), num(0)),
  ]);
  const version = match(fn([loop], temps), loop)!;
  expect(version.receivers.map((r) => r.ref)).toEqual([ref("src", f64s), ref("out", f64s)]);
  expect(version.affine.map((c) => [c.scale, c.minOffset, c.maxEnd])).toEqual([
    [4, 3, 3],
    [1, 0, 0],
  ]);
  expect(version.ranges.has(at)).toBe(true);
});

test("negative factors, rebinding, captures and outer loops are not versioned", () => {
  // `i * -1` is -0 at zero, so it is not treated as an affine operand.
  const negative = counted([set(ref("out", f64s), bin("*", ref("i"), num(-1)), num(1))]);
  expect(match(fn([negative]), negative)).toBeNull();
  const rebound = counted([
    set(ref("out", f64s), ref("i"), num(1)),
    { kind: "assign", localId: "out", value: ref("src", f64s), loc },
  ]);
  expect(match(fn([rebound]), rebound)).toBeNull();
  const plain = counted([set(ref("out", f64s), ref("i"), num(1))]);
  expect(match(fn([plain]), plain, ["out"])).toBeNull();
  const inner = counted([set(ref("out", f64s), ref("j"), num(1))], ref("n"), "j");
  const outer = counted([inner]);
  expect(match(fn([outer]), outer)).toBeNull();
  expect(match(fn([outer]), inner)).not.toBeNull();
});

test("loops with nested loops version only for accesses inside them", () => {
  // for (let i = 0; i < 64; i++) {
  //   let t = 0;
  //   for (let j = 0; j < n; j++) t = t + src[j];
  //   out[i] = t;
  // }
  const sum = (): IrStmt[] => [
    { kind: "varDecl", localId: "t", init: num(0), loc },
    counted(
      [
        {
          kind: "assign",
          localId: "t",
          value: bin("+", ref("t"), get(ref("src", f64s), ref("j"))),
          loc,
        },
      ],
      ref("n"),
      "j",
    ),
  ];
  const extra = [local("t", F64, true)];
  // The guard would prove only `out[i]`, which runs once per row.
  const rows = counted([...sum(), set(ref("out", f64s), ref("i"), ref("t"))], num(64));
  expect(match(fn([rows], extra), rows)).toBeNull();
  expect(match(fn([rows], extra), rows.body[1] as IrStmt & { kind: "for" })).not.toBeNull();
  // The guard proves `out[i]` inside a nested loop too.
  const inside = counted(
    [...sum(), counted([set(ref("out", f64s), ref("i"), ref("t"))], num(2), "j")],
    num(64),
  );
  expect(match(fn([inside], extra), inside)?.bounds.size).toBe(1);
  // A loop whose nested loops access no typed array versions for its own
  // accesses.
  const scalar = counted(
    [
      { kind: "varDecl", localId: "t", init: num(0), loc },
      counted(
        [{ kind: "assign", localId: "t", value: bin("+", ref("t"), ref("j")), loc }],
        ref("n"),
        "j",
      ),
      set(ref("out", f64s), ref("i"), ref("t")),
    ],
    num(64),
  );
  expect(match(fn([scalar], extra), scalar)?.bounds.size).toBe(1);
});

test("emitted loops version the body and tag typed-array memory", () => {
  const loop = counted([
    set(ref("out", f64s), ref("i"), bin("*", get(ref("src", f64s), ref("i")), num(2))),
  ]);
  const kernel = fn([loop]);
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "__main",
    functions: [
      { name: "__main", params: [], returnType: VOID, locals: [], body: [], loc },
      kernel,
    ],
  };
  const llvm = emitLlvmModule(mod);
  const body = /^define internal [^\n]*@sc_bf_kernel[^]*?^}/m.exec(llvm)![0];
  expect(body).toContain("bytes.version.fast");
  expect(body).toContain("bytes.version.slow");
  // The checked copy keeps its per-element tests; the guard reads lengths.
  expect(body).toContain("bytes.index.invalid");
  expect(body).toMatch(/store double [^\n]*, align 1, !tbaa !\d+/);
  expect(body).toMatch(/load double, ptr [^\n]*, align 1, !tbaa !\d+/);
  expect(body).toMatch(/load i64, ptr [^\n]*, !tbaa !\d+/);
  expect(body).toMatch(/load ptr, ptr [^\n]*, !tbaa !\d+/);
  const elements = /store double [^\n]*!tbaa !(\d+)/.exec(body)![1];
  const header = /load ptr, ptr [^\n]*!tbaa !(\d+)/.exec(body)![1];
  expect(elements).not.toBe(header);
  // Header loads are invariant for the view's lifetime; element accesses
  // are not.
  expect(body).toMatch(/load ptr, ptr [^\n]*, !tbaa !\d+, !invariant\.load !\{\}$/m);
  expect(body).toMatch(
    /load i64, ptr [^\n]*, !tbaa !\d+, !invariant\.load !\{\}, !range !\{i64 0, i64 9007199254740992\}$/m,
  );
  expect(body).not.toMatch(/(load double|store double)[^\n]*invariant\.load/);
});

test("a mutable-buffers program keeps one checked loop and reloads headers", () => {
  // for (let i = 0; i < n; i++) out[i] = src[i] * 2 (t262-dc): a call in the
  // body may resize or detach either buffer, so no length the loop read
  // before its body bounds the body, and no header stays invariant.
  const loop = counted([
    set(ref("out", f64s), ref("i"), bin("*", get(ref("src", f64s), ref("i")), num(2))),
  ]);
  const kernel = fn([loop]);
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "__main",
    bytesHeadersMutable: true,
    functions: [
      { name: "__main", params: [], returnType: VOID, locals: [], body: [], loc },
      kernel,
    ],
  };
  const body = /^define internal [^\n]*@sc_bf_kernel[^]*?^}/m.exec(emitLlvmModule(mod))![0];
  expect(body).not.toContain("bytes.version");
  expect(body).not.toContain("!invariant.load");
  expect(body).toContain("bytes.index.invalid");
  // Each element access reloads its own header inside the body.
  expect(body).toMatch(/load ptr, ptr [^\n]*!tbaa !\d+$/m);
});

test("loops to a typed array's length version the other typed arrays they index", () => {
  const length = (receiver: IrExpr): IrExpr => ({
    kind: "bytesIntrinsic",
    method: "length",
    receiver,
    args: [],
    type: F64,
    loc,
  });
  const emit = (body: IrStmt[]): string => {
    const mod: IrModule = {
      irVersion: 17,
      sourceFile: loc.file,
      entry: "__main",
      functions: [
        { name: "__main", params: [], returnType: VOID, locals: [], body: [], loc },
        fn(body),
      ],
    };
    return /^define internal [^\n]*@sc_bf_kernel[^]*?^}/m.exec(emitLlvmModule(mod))![0];
  };
  // for (let i = 0; i < out.length; i++) out[i] = src[i] * 2
  const scaled = set(ref("out", f64s), ref("i"), bin("*", get(ref("src", f64s), ref("i")), num(2)));
  const body = emit([counted([scaled], length(ref("out", f64s)))]);
  const fast = /^bytes\.version\.fast\d+:$[^]*?^bytes\.version\.done\d+:$/m.exec(body)![0];
  // The loop keeps its integer induction, and the fast copy reads `src`
  // unchecked.
  expect(body).toContain("integer induction i");
  expect(fast).not.toContain("bytes.index");
  expect(body.slice(0, body.indexOf(fast))).toContain("bytes.index.invalid");
  // A body that rebinds `src` keeps one checked loop.
  const rebound = emit([
    counted(
      [scaled, { kind: "assign", localId: "src", value: ref("out", f64s), loc }],
      length(ref("out", f64s)),
    ),
  ]);
  expect(rebound).not.toContain("bytes.version.fast");
  expect(rebound).toContain("bytes.index.invalid");
});

test("worker programs test each receiver's shared storage once in the guard", () => {
  // for (let i = 0; i < n; i++) out[i] = src[i] * 2, where either view may
  // be shared.
  const loop = counted([
    set(ref("out", f64s), ref("i"), bin("*", get(ref("src", f64s), ref("i")), num(2))),
  ]);
  const kernel = fn([loop]);
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "__main",
    workers: true,
    functions: [
      { name: "__main", params: [], returnType: VOID, locals: [], body: [], loc },
      kernel,
    ],
  };
  const body = /^define internal [^\n]*@sc_bf_kernel[^]*?^}/m.exec(emitLlvmModule(mod))![0];
  const guard = body.slice(0, body.search(/^bytes\.version\.(fast|slow)\d+:$/m));
  expect(guard.match(/icmp eq ptr %\S+, null/g)).toHaveLength(2);
  const fast = /^bytes\.version\.fast\d+:$[^]*?^bytes\.version\.fast\.shared\d+:$/m.exec(body)![0];
  expect(fast).not.toContain("bytes.shared");
  expect(fast).not.toMatch(/(load|store) atomic double/);
  // The checked copy keeps the shared-memory path for each access. The copy
  // for shared views whose bounds hold is a counted loop that polls between
  // blocks, so its accesses at the counter are plain.
  const slow = body.slice(body.search(/^bytes\.version\.slow\d+:$/m), body.indexOf(fast));
  expect(slow).toContain("load atomic double");
  expect(slow).toContain("store atomic double");
  const shared = /^bytes\.version\.fast\.shared\d+:$[^]*?^bytes\.version\.done\d+:$/m.exec(
    body,
  )![0];
  expect(shared).toMatch(/^loop\.poll\d+:$/m);
  expect(shared).not.toMatch(/(load|store) atomic double/);
});

test("a counter scaled by a positive integer bounds the loop's accesses", () => {
  // while (2 * i < n) { out[i] = src[n - i]; i = i + 1 }
  const step: IrStmt = { kind: "assign", localId: "i", value: bin("+", ref("i"), num(1)), loc };
  const loop: IrStmt & { kind: "while" } = {
    kind: "while",
    cond: {
      kind: "bin",
      op: "<",
      left: bin("*", num(2), ref("i")),
      right: ref("n"),
      type: BOOL,
      loc,
    },
    body: [
      set(ref("out", f64s), ref("i"), get(ref("src", f64s), bin("-", ref("n"), ref("i")))),
      step,
    ],
    loc,
  };
  const f = fn([{ kind: "varDecl", localId: "i", init: num(0), loc }, loop]);
  const ranges = analyzeIntegerRanges(f);
  const version = matchBytesLoopVersion(loop, null, {
    locals: new Map(f.locals.map((l) => [l.id, l])),
    invariantGlobals: new Set(),
    captured: new Set(),
    ranges,
    initialized: findInitializedByteLoopBindings(f).get(loop) ?? new Set(),
    proven: new Set(),
    scalarStrings: new Set(),
    workers: false,
    owned: new Set(),
  })!;
  // The guard bounds the counter at `n` through `2 * i < n`, so both the
  // ascending and the descending access are in bounds once the guard tests
  // `n` against the lengths and the counter's entry against 0.
  expect(version.bounds.size).toBe(2);
  expect(version.bounded.map((c) => [version.receivers[c.receiver]!.ref, c.slack])).toEqual([
    [ref("out", f64s), 0],
    [ref("src", f64s), 1],
  ]);
  expect(version.counters.map((c) => [c.ref.kind === "varRef" && c.ref.localId, c.min])).toEqual([
    ["i", 0],
  ]);
});

test("a scaled counter starts at zero even when an access is offset", () => {
  // while (2 * i < n) { out[i] = src[i + 1]; i = i + 1 }
  // `src[i + 1]` alone would let the counter start at -1; the scaled bound
  // needs the counter non-negative, so the guard tests that.
  const step: IrStmt = { kind: "assign", localId: "i", value: bin("+", ref("i"), num(1)), loc };
  const loop: IrStmt & { kind: "while" } = {
    kind: "while",
    cond: {
      kind: "bin",
      op: "<",
      left: bin("*", num(2), ref("i")),
      right: ref("n"),
      type: BOOL,
      loc,
    },
    body: [
      set(ref("out", f64s), ref("i"), get(ref("src", f64s), bin("+", ref("i"), num(1)))),
      step,
    ],
    loc,
  };
  const f = fn([{ kind: "varDecl", localId: "i", init: num(0), loc }, loop]);
  const ranges = analyzeIntegerRanges(f);
  const version = matchBytesLoopVersion(loop, null, {
    locals: new Map(f.locals.map((l) => [l.id, l])),
    invariantGlobals: new Set(),
    captured: new Set(),
    ranges,
    initialized: findInitializedByteLoopBindings(f).get(loop) ?? new Set(),
    proven: new Set(),
    scalarStrings: new Set(),
    workers: false,
    owned: new Set(),
  })!;
  expect(version.counters.map((c) => [c.ref.kind === "varRef" && c.ref.localId, c.min])).toEqual([
    ["i", 0],
  ]);
});

test("index temps of a version's counter are integers in the fast copy", () => {
  // for (let i = 0; i < out.length; i++) { const j = i * 4; out[i] = src[j] + src[j + 1] }
  const length: IrExpr = {
    kind: "bytesIntrinsic",
    method: "length",
    receiver: ref("out", f64s),
    args: [],
    type: F64,
    loc,
  };
  const loop = counted(
    [
      { kind: "varDecl", localId: "at", init: bin("*", ref("i"), num(4)), loc },
      set(
        ref("out", f64s),
        ref("i"),
        bin(
          "+",
          get(ref("src", f64s), ref("at")),
          get(ref("src", f64s), bin("+", ref("at"), num(1))),
        ),
      ),
    ],
    length,
  );
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "__main",
    functions: [
      { name: "__main", params: [], returnType: VOID, locals: [], body: [], loc },
      fn([loop], [local("at", F64)]),
    ],
  };
  const body = /^define internal [^\n]*@sc_bf_kernel[^]*?^}/m.exec(emitLlvmModule(mod))![0];
  const fast = /^bytes\.version\.fast\d+:$[^]*?^bytes\.version\.done\d+:$/m.exec(body)![0];
  expect(body).toContain("alloca i64 ; integer at");
  expect(fast).toMatch(/mul nsw i64 %\S+, 4/);
  expect(fast).toMatch(/add nsw i64 %\S+, 1/);
  expect(fast).not.toContain("fmul");
  expect(fast).not.toContain("fptosi");
  expect(fast).not.toContain("bytes.index");
});

test("while loop counters below a bound version their accesses", () => {
  // while (i < n) { out[i] = src[i + 1]; i = i + 1 }
  const step: IrStmt = { kind: "assign", localId: "i", value: bin("+", ref("i"), num(1)), loc };
  const whileLoop = (body: IrStmt[]): IrStmt & { kind: "while" } => ({
    kind: "while",
    cond: { kind: "bin", op: "<", left: ref("i"), right: ref("n"), type: BOOL, loc },
    body,
    loc,
  });
  const copy = whileLoop([
    set(ref("out", f64s), ref("i"), get(ref("src", f64s), bin("+", ref("i"), num(1)))),
    step,
  ]);
  const declared = (loop: IrStmt): IrFunction =>
    fn([{ kind: "varDecl", localId: "i", init: ref("k"), loc }, loop]);
  const versionOf = (
    loop: IrStmt & { kind: "while" },
    workers = false,
  ): BytesLoopVersion | null => {
    const f = declared(loop);
    const ranges = analyzeIntegerRanges(f);
    return matchBytesLoopVersion(loop, null, {
      locals: new Map(f.locals.map((l) => [l.id, l])),
      invariantGlobals: new Set(),
      captured: new Set(),
      ranges,
      initialized: findInitializedByteLoopBindings(f).get(loop) ?? new Set(),
      proven: new Set(),
      scalarStrings: new Set(),
      workers,
      owned: new Set(),
    });
  };
  const version = versionOf(copy)!;
  expect(version.bounds.size).toBe(2);
  expect(version.bounded.map((c) => [version.receivers[c.receiver]!.ref, c.slack])).toEqual([
    [ref("out", f64s), 0],
    [ref("src", f64s), 1],
  ]);
  // `out[i]` needs `i` to start at 0 or above (`src[i + 1]` only at -1).
  expect(version.counters.map((c) => [c.ref.kind === "varRef" && c.ref.localId, c.min])).toEqual([
    ["i", 0],
  ]);
  // An access after the counter advances in the same pass stays checked.
  const advanced = whileLoop([step, set(ref("out", f64s), ref("i"), num(0))]);
  expect(versionOf(advanced)).toBeNull();
  // In a worker program, a while loop versions for its counter's accesses,
  // and not for thread-owned receivers alone.
  expect(versionOf(copy, true)!.ownedReceivers).toHaveLength(2);
  const job = whileLoop([set(ref("out", f64s), ref("k"), get(ref("src", f64s), ref("k"))), step]);
  expect(versionOf(job, true)).toBeNull();
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "__main",
    functions: [
      { name: "__main", params: [], returnType: VOID, locals: [], body: [], loc },
      declared(copy),
    ],
  };
  const body = /^define internal [^\n]*@sc_bf_kernel[^]*?^}/m.exec(emitLlvmModule(mod))![0];
  const fast = /^bytes\.version\.fast\d+:$[^]*?^bytes\.version\.done\d+:$/m.exec(body)![0];
  expect(fast).not.toContain("bytes.index");
  expect(body.slice(0, body.indexOf(fast))).toContain("bytes.index.invalid");
});

test("while loop counters below a bound version descending accesses", () => {
  // while (i < n) { out[i] = src[len - i]; i = i + 1 }
  const step: IrStmt = { kind: "assign", localId: "i", value: bin("+", ref("i"), num(1)), loc };
  const whileLoop = (body: IrStmt[], cond?: IrExpr): IrStmt & { kind: "while" } => ({
    kind: "while",
    cond: cond ?? { kind: "bin", op: "<", left: ref("i"), right: ref("n"), type: BOOL, loc },
    body,
    loc,
  });
  const descending = (base: IrExpr): IrExpr => bin("-", bin("-", base, num(1)), ref("i"));
  const loop = whileLoop([
    set(ref("out", f64s), ref("i"), get(ref("src", f64s), bin("-", ref("len"), ref("i")))),
    step,
  ]);
  const declared = (l: IrStmt & { kind: "while" }): IrFunction =>
    fn(
      [
        { kind: "varDecl", localId: "i", init: num(0), loc },
        { kind: "varDecl", localId: "len", init: ref("n"), loc },
        l,
      ],
      [local("len", F64)],
    );
  const versionOf = (l: IrStmt & { kind: "while" }): BytesLoopVersion | null => {
    const f = declared(l);
    const ranges = analyzeIntegerRanges(f);
    return matchBytesLoopVersion(l, null, {
      locals: new Map(f.locals.map((x) => [x.id, x])),
      invariantGlobals: new Set(),
      captured: new Set(),
      ranges,
      initialized: findInitializedByteLoopBindings(f).get(l) ?? new Set(),
      proven: new Set(),
      scalarStrings: new Set(),
      workers: false,
      owned: new Set(),
    });
  };
  const version = versionOf(loop)!;
  expect(version.bounds.size).toBe(2);
  // The largest index is `len` (at counter 0) and the smallest `len - n`
  // (at the last counter), so the guard relates the base and the bound to
  // the length.
  expect(version.bounded).toHaveLength(2);
  const descendingCheck = version.bounded[1]!;
  expect(descendingCheck.slack).toBe(1);
  expect(descendingCheck.descending).toEqual({ base: ref("len"), key: "v3:len", lower: 1 });
  expect(version.counters.map((c) => [c.ref.kind === "varRef" && c.ref.localId, c.min])).toEqual([
    ["i", 0],
  ]);
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "__main",
    functions: [
      { name: "__main", params: [], returnType: VOID, locals: [], body: [], loc },
      declared(loop),
    ],
  };
  const body = /^define internal [^\n]*@sc_bf_kernel[^]*?^}/m.exec(emitLlvmModule(mod))![0];
  const fast = /^bytes\.version\.fast\d+:$[^]*?^bytes\.version\.done\d+:$/m.exec(body)![0];
  expect(fast).not.toContain("bytes.index");
  expect(body.slice(0, body.indexOf(fast))).toContain("bytes.index.invalid");
  // A base the loop writes stays checked; the copy at `out[i]` versions.
  const writtenStep: IrStmt = {
    kind: "assign",
    localId: "k",
    value: bin("-", ref("k"), num(1)),
    loc,
  };
  const written = whileLoop([
    set(ref("out", f64s), ref("i"), get(ref("src", f64s), descending(ref("k")))),
    writtenStep,
    step,
  ]);
  expect(versionOf(written)!.bounds.size).toBe(1);
  const offset = whileLoop([
    set(
      ref("out", f64s),
      ref("i"),
      get(ref("src", f64s), bin("-", bin("-", ref("len"), ref("i")), num(2))),
    ),
    step,
  ]);
  const offsetVersion = versionOf(offset)!;
  expect(offsetVersion.bounded[1]!.slack).toBe(-1);
  expect(offsetVersion.bounded[1]!.descending).toEqual({
    base: ref("len"),
    key: "v3:len",
    lower: -1,
  });
  // A minuend with a literal of its own is one invariant term.
  const nested = whileLoop([
    set(ref("out", f64s), ref("i"), get(ref("src", f64s), descending(ref("len")))),
    step,
  ]);
  const nestedCheck = versionOf(nested)!.bounded[1]!;
  expect(nestedCheck.slack).toBe(1);
  expect(nestedCheck.descending).toEqual({
    base: bin("-", ref("len"), num(1)),
    key: "(- v3:len n1)",
    lower: 1,
  });
});

test("Float16Array accesses version in elements and share the element tag", () => {
  const f16s: IrType = { kind: "bytes", elem: "f16" };
  const withHalves = (body: IrStmt[]): IrFunction => {
    const f = fn(body, [local("half", f16s)]);
    return { ...f, params: [...f.params, { localId: "half", name: "half", type: f16s }] };
  };
  // half[i] = src[i + 1]; out[i] = half[i] * 2
  const loop = counted([
    set(ref("half", f16s), ref("i"), get(ref("src", f64s), bin("+", ref("i"), num(1)))),
    set(ref("out", f64s), ref("i"), bin("*", get(ref("half", f16s), ref("i")), num(2))),
  ]);
  const kernel = withHalves([loop]);
  const version = match(kernel, loop)!;
  expect(version.bounds.size).toBe(4);
  expect(version.receivers.map((r) => r.ref)).toEqual([
    ref("half", f16s),
    ref("src", f64s),
    ref("out", f64s),
  ]);
  // Element offsets against the element count, whatever the element size.
  expect(version.affine.map((c) => [c.scale, c.minOffset, c.maxEnd])).toEqual([
    [1, 0, 0],
    [1, 1, 1],
    [1, 0, 0],
  ]);

  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "__main",
    functions: [
      { name: "__main", params: [], returnType: VOID, locals: [], body: [], loc },
      kernel,
    ],
  };
  const body = /^define internal [^\n]*@sc_bf_kernel[^]*?^}/m.exec(emitLlvmModule(mod))![0];
  const fast = /^bytes\.version\.fast\d+:$[^]*?^bytes\.version\.done\d+:$/m.exec(body)![0];
  expect(fast).toContain("call double @scr_f16_to_f64");
  expect(fast).toContain("call zeroext i16 @scr_f16_from_f64");
  expect(fast).not.toContain("bytes.index");
  const halfStore = /store i16 [^\n]*, align 1, !tbaa !(\d+)/.exec(fast)![1];
  const halfLoad = /load i16, ptr [^\n]*, align 1, !tbaa !(\d+)/.exec(fast)![1];
  const doubleStore = /store double [^\n]*, align 1, !tbaa !(\d+)/.exec(fast)![1];
  // Views of any element type may share a buffer: one element category.
  expect(halfStore).toBe(doubleStore);
  expect(halfLoad).toBe(doubleStore);
  // The checked copy keeps its per-element tests.
  expect(body.slice(0, body.indexOf(fast))).toContain("bytes.index.invalid");
});

test("bodies compiled without optimization keep one checked loop", () => {
  const loop = counted([set(ref("out", f64s), ref("i"), get(ref("src", f64s), ref("i")))]);
  const boxes = Array.from({ length: 512 }, (_, k) => local(`box${k}`, F64, true, { boxed: true }));
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "__main",
    functions: [
      { name: "__main", params: [], returnType: VOID, locals: [], body: [], loc },
      fn([loop], boxes),
    ],
  };
  const body = /^define internal [^\n]*@sc_bf_kernel[^]*?^}/m.exec(emitLlvmModule(mod))![0];
  expect(body.split("\n", 1)[0]).toContain("optnone");
  expect(body).not.toContain("bytes.version");
  expect(body).toContain("bytes.index.invalid");
});

const STR: IrType = { kind: "string" };
const charCode = (receiver: IrExpr, index: IrExpr): IrExpr => ({
  kind: "strIntrinsic",
  method: "charCodeAt",
  receiver,
  args: [index],
  type: F64,
  loc,
});

/** The kernel with a string parameter `text`. */
function textKernel(body: IrStmt[], mutable = false): IrFunction {
  const kernel = fn(body, [local("text", STR, mutable)]);
  kernel.params.push({ localId: "text", name: "text", type: STR });
  return kernel;
}

test("charCodeAt reads of a string binding version with the typed-array reads", () => {
  const read = charCode(ref("text", STR), bin("+", ref("i"), num(1)));
  const loop = counted([set(ref("out", f64s), ref("i"), read)]);
  const version = match(textKernel([loop]), loop)!;
  expect(version.bounds.has(read)).toBe(true);
  expect(
    version.receivers.map((r) => [r.ref.kind === "varRef" && r.ref.localId, r.string]),
  ).toEqual([
    ["out", false],
    ["text", true],
  ]);
  expect(version.affine.map((c) => [c.receiver, c.minOffset, c.maxEnd])).toEqual([
    [0, 0, 0],
    [1, 1, 1],
  ]);
  // A string the loop rebinds keeps its checked reads.
  const rebinding = counted([
    set(ref("out", f64s), ref("i"), charCode(ref("text", STR), ref("i"))),
    { kind: "assign", localId: "text", value: ref("text", STR), loc },
  ]);
  const rebound = match(textKernel([rebinding], true), rebinding)!;
  expect(rebound.receivers.map((r) => r.string)).toEqual([false]);
  // A string held as a slice of another string has no header to test.
  const sliced = match(textKernel([loop]), loop, [], ["text"])!;
  expect(sliced.receivers.map((r) => r.string)).toEqual([false]);
  expect(sliced.bounds.has(read)).toBe(false);
});

test("charAt reads of a string binding version as one-unit reads", () => {
  const read: IrExpr = {
    kind: "strIntrinsic",
    method: "charAt",
    receiver: ref("text", STR),
    args: [bin("-", ref("i"), num(1))],
    type: STR,
    loc,
  };
  const loop = counted([{ kind: "exprStmt", expr: read, loc }]);
  const version = match(textKernel([loop]), loop)!;
  expect(version.bounds.has(read)).toBe(true);
  expect(version.receivers.map((r) => r.string)).toEqual([true]);
  expect(version.affine.map((c) => [c.receiver, c.minOffset, c.maxEnd])).toEqual([[0, -1, -1]]);
});

test("the guard tests a string's ASCII bit and the fast copy reads bytes", () => {
  const loop = counted([set(ref("out", f64s), ref("i"), charCode(ref("text", STR), ref("i")))]);
  const kernel = textKernel([loop]);
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "__main",
    functions: [
      { name: "__main", params: [], returnType: VOID, locals: [], body: [], loc },
      kernel,
    ],
  };
  const body = /^define internal [^\n]*@sc_bf_kernel[^]*?^}/m.exec(emitLlvmModule(mod))![0];
  const guard = body.slice(0, body.search(/^bytes\.version\.slow\d*:/m));
  expect(guard).toMatch(/load i32, ptr %\S+\n\s+%\S+ = icmp slt i32 %\S+, 0/);
  // The byte copy, up to the units copy that follows it.
  const units = body.search(/^bytes\.version\.fast\.units\d+:/m);
  const fast = body.slice(body.search(/^bytes\.version\.fast\d+:/m), units < 0 ? undefined : units);
  expect(fast).toMatch(/load i8, ptr %\S+\n\s+%\S+ = uitofp i8/);
  expect(fast).not.toContain("@sc_str_char_code_at_int");
  // The checked copy keeps the inline helper and its fallback.
  expect(body).toContain("@sc_str_char_code_at_int");
});

test("while loop counters below a string's length version its reads", () => {
  // while (i < text.length && text.charCodeAt(i) === 32) i = i + 1
  const text = ref("text", STR);
  const read = charCode(text, ref("i"));
  const length: IrExpr = {
    kind: "strIntrinsic",
    method: "length",
    receiver: text,
    args: [],
    type: F64,
    loc,
  };
  const loop: IrStmt & { kind: "while" } = {
    kind: "while",
    cond: {
      kind: "logical",
      op: "&&",
      left: { kind: "bin", op: "<", left: ref("i"), right: length, type: BOOL, loc },
      right: { kind: "bin", op: "===", left: read, right: num(32), type: BOOL, loc },
      type: BOOL,
      loc,
    },
    body: [{ kind: "assign", localId: "i", value: bin("+", ref("i"), num(1)), loc }],
    loc,
  };
  const f = textKernel([{ kind: "varDecl", localId: "i", init: ref("k"), loc }, loop]);
  const version = matchBytesLoopVersion(loop, null, {
    locals: new Map(f.locals.map((l) => [l.id, l])),
    invariantGlobals: new Set(),
    captured: new Set(),
    ranges: analyzeIntegerRanges(f),
    initialized: findInitializedByteLoopBindings(f).get(loop) ?? new Set(),
    proven: new Set(),
    scalarStrings: new Set(),
    workers: false,
    owned: new Set(),
  })!;
  // The read is bounded by the counter's test against the length, not by
  // a static range the guard could not meet.
  expect(version.bounds.has(read)).toBe(true);
  expect(version.receivers.map((r) => r.string)).toEqual([true]);
  expect(version.bounded.map((c) => c.slack)).toEqual([0]);
  expect(version.fixed).toEqual([]);
});

test("a for loop over a counter declared before it versions its string reads", () => {
  // let i = k; for (; i < text.length; i = i + 1) { if (text.charCodeAt(i) === 32) continue; }
  const text = ref("text", STR);
  const read = charCode(text, ref("i"));
  const length: IrExpr = {
    kind: "strIntrinsic",
    method: "length",
    receiver: text,
    args: [],
    type: F64,
    loc,
  };
  const step: IrStmt = { kind: "assign", localId: "i", value: bin("+", ref("i"), num(1)), loc };
  const loopOf = (init: IrStmt | null, update: IrStmt | null): IrStmt & { kind: "for" } => ({
    kind: "for",
    init,
    cond: { kind: "bin", op: "<", left: ref("i"), right: length, type: BOOL, loc },
    update,
    body: [
      {
        kind: "if",
        cond: { kind: "bin", op: "===", left: read, right: num(32), type: BOOL, loc },
        then: [{ kind: "continue", loc }],
        else_: null,
        loc,
      } as IrStmt,
    ],
    loc,
  });
  const versionOf = (
    loop: IrStmt & { kind: "for" | "while" },
    units = true,
  ): BytesLoopVersion | null => {
    const f = textKernel([{ kind: "varDecl", localId: "i", init: ref("k"), loc }, loop]);
    return matchBytesLoopVersion(loop, null, {
      locals: new Map(f.locals.map((l) => [l.id, l])),
      invariantGlobals: new Set(),
      captured: new Set(),
      ranges: analyzeIntegerRanges(f),
      initialized: findInitializedByteLoopBindings(f).get(loop) ?? new Set(),
      proven: new Set(),
      scalarStrings: new Set(),
      workers: false,
      owned: new Set(),
      unitSafeFunctions: units ? new Map() : null,
    });
  };
  // The update runs after every pass, after the `continue` too, so the read
  // is bounded by the counter's test against the length, as in a while loop.
  const version = versionOf(loopOf(null, step))!;
  expect(version.bounds.has(read)).toBe(true);
  expect(version.receivers.map((r) => r.string)).toEqual([true]);
  expect(version.bounded.map((c) => c.slack)).toEqual([0]);
  expect(version.counters.map((c) => c.min)).toEqual([0]);
  // It has a copy over the string's units, behind a guard that decides the
  // representation first. The same loop written as a while loop takes both
  // representations through one sequence of tests.
  expect(version.unitsReceiver).toBe(0);
  expect(version.unitsFirst).toBe(true);
  const { cond, body } = loopOf(null, null);
  const written = versionOf({ kind: "while", cond: cond!, body: [...body, step], loc })!;
  expect(written.unitsReceiver).toBe(0);
  expect(written.unitsFirst).toBe(false);
  // Without a units copy its guard would fail for every string that is not
  // ASCII: the loop is not read as a while loop, and has no other check.
  expect(versionOf(loopOf(null, step), false)).toBeNull();
  expect(
    versionOf({ kind: "while", cond: cond!, body: [...body, step], loc }, false),
  ).not.toBeNull();
  // An initializer that assigns the counter runs after the guard: the
  // guard would test the old value, so the loop keeps its checked reads.
  expect(versionOf(loopOf({ kind: "assign", localId: "i", value: num(0), loc }, step))).toBeNull();
  // A body that assigns the string binding has no invariant receiver.
  const reassigned = loopOf(null, step);
  reassigned.body.push({ kind: "assign", localId: "text", value: ref("other", STR), loc });
  expect(versionOf(reassigned)).toBeNull();
});

test("a two-counter loop versions the typed arrays it indexes at either counter", () => {
  // for (let i = 0, j = k; i < j; i++, j--) { const t = out[i]; out[i] = out[j]; out[j] = t; }
  const loop: IrStmt & { kind: "for" } = {
    kind: "for",
    init: {
      kind: "block",
      body: [
        { kind: "varDecl", localId: "i", init: num(0), loc },
        { kind: "varDecl", localId: "j", init: ref("k"), loc },
      ],
      loc,
    },
    cond: { kind: "bin", op: "<", left: ref("i"), right: ref("j"), type: BOOL, loc },
    update: {
      kind: "block",
      body: [
        { kind: "assign", localId: "i", value: bin("+", ref("i"), num(1)), loc },
        { kind: "assign", localId: "j", value: bin("-", ref("j"), num(1)), loc },
      ],
      loc,
    },
    body: [
      { kind: "varDecl", localId: "t", init: get(ref("out", f64s), ref("i")), loc },
      set(ref("out", f64s), ref("i"), get(ref("out", f64s), ref("j"))),
      set(ref("out", f64s), ref("j"), ref("t")),
      // Another index stays checked.
      set(ref("src", f64s), bin("+", ref("i"), num(1)), num(0)),
    ],
    loc,
  };
  const kernel = fn([loop], [local("t", F64)]);
  const ranges = analyzeIntegerRanges(kernel);
  const locals = new Map(kernel.locals.map((l) => [l.id, l]));
  const paired = matchIntegerPairedForLoop(loop, locals, ranges)!;
  expect(paired).not.toBeNull();
  const version = matchBytesLoopVersion(
    loop,
    null,
    {
      locals,
      invariantGlobals: new Set(),
      captured: new Set(),
      ranges,
      initialized: findInitializedByteLoopBindings(kernel).get(loop) ?? new Set(),
      proven: new Set(),
      workers: false,
      owned: new Set(),
      scalarStrings: new Set(),
    },
    paired,
  )!;
  expect(version.paired?.loop).toBe(paired);
  expect(version.paired?.receivers.map((r) => version.receivers[r]!.ref)).toEqual([
    ref("out", f64s),
  ]);
  expect(version.bounds.size).toBe(4);
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "__main",
    functions: [
      { name: "__main", params: [], returnType: VOID, locals: [], body: [], loc },
      kernel,
    ],
  };
  const body = /^define internal [^\n]*@sc_bf_kernel[^]*?^}/m.exec(emitLlvmModule(mod))![0];
  const guard = body.slice(0, body.search(/^bytes\.version\.(fast|slow)\d+:$/m));
  // `i` starts at the literal 0, so its test compares the integer itself.
  expect(guard).toMatch(/icmp sge i64 0, 0/);
  expect(guard).toMatch(/icmp slt i64 %\S+, %\S+/);
  const fast = /^bytes\.version\.fast\d+:$[^]*?^bytes\.version\.done\d+:$/m.exec(body)![0];
  // The fast copy keeps only the `src[i + 1]` check, and no second guard.
  expect(fast.match(/bytes\.index\.invalid\d+:/g)).toHaveLength(1);
  expect(fast).not.toContain("counted.fast");
});

/** `counted(body, limit)` stepped by `i = (i + 1) | 0`. */
const wrapCounted = (body: IrStmt[], limit: IrExpr = ref("n")): IrStmt & { kind: "for" } => ({
  ...counted(body, limit),
  update: {
    kind: "assign",
    localId: "i",
    value: bin("|", bin("+", ref("i"), num(1)), num(0)),
    loc,
  },
});

function kernelBody(kernel: IrFunction, workers = false): string {
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "__main",
    ...(workers ? { workers: true } : {}),
    functions: [
      { name: "__main", params: [], returnType: VOID, locals: [], body: [], loc },
      kernel,
    ],
  };
  return /^define internal [^\n]*@sc_bf_kernel[^]*?^}/m.exec(emitLlvmModule(mod))![0];
}

test("a whole index cast to int32 versions under a signed test of its own", () => {
  // for (let i = 0; i < n; i = (i + 1) | 0) out[(k + i) | 0] = 0
  const index = bin("|", bin("+", ref("k"), ref("i")), num(0));
  const loop = wrapCounted([set(ref("out", f64s), index, num(0))]);
  const kernel = fn([loop]);
  const version = match(kernel, loop)!;
  expect(version.counted).toMatchObject({ step: 1, guardLimit: 2 ** 31 - 1 });
  expect(version.affine.map((c) => [c.scale, c.minOffset, c.maxEnd, c.wrapped])).toEqual([
    [1, 0, 0, { minOffset: 0, maxOffset: 0 }],
  ]);
  // In the fast copy the cast is its operand: both are int32s.
  const int32 = { min: -(2 ** 31), max: 2 ** 31 - 1 };
  expect(version.ranges.get(index)).toEqual(int32);
  expect(version.ranges.get(index.kind === "bin" ? index.left : index)).toEqual(int32);
  const body = kernelBody(kernel);
  const guard = body.slice(0, body.search(/^bytes\.version\.(fast|slow)\d+:$/m));
  // n - 1 + 1 <= 2^31 - 1, the receiver's bounds, and the cast's own range.
  expect(guard).toMatch(/fcmp ole double %\S+, 0x41DFFFFFFFC00000/);
  expect(guard).toMatch(/icmp slt i64 %\S+, %\S+/);
  expect(guard).toMatch(/icmp sge i64 %\S+, -2147483648/);
  expect(guard).toMatch(/icmp sle i64 %\S+, 2147483647/);
  const fast = /^bytes\.version\.fast\d+:$[^]*?^bytes\.version\.done\d+:$/m.exec(body)![0];
  expect(fast).not.toContain("bytes.index");
  expect(fast).not.toMatch(/or i32 %\S+, 0/);
  // The checked copy keeps the wrap and the ignored out-of-bounds store.
  const slow = body.slice(body.search(/^bytes\.version\.slow\d+:$/m), body.indexOf(fast));
  expect(slow).toContain("bytes.index.invalid");
});

test("a descending cast index tests the cast at both ends of the counter", () => {
  // for (let i = 0; i < n; i = (i + 1) | 0) out[(k - i) | 0] = 0
  const index = bin("|", bin("-", ref("k"), ref("i")), num(0));
  const loop = wrapCounted([set(ref("out", f64s), index, num(0))]);
  const version = match(fn([loop]), loop)!;
  expect(version.affine.map((c) => [c.scale, c.wrapped])).toEqual([
    [-1, { minOffset: 0, maxOffset: 0 }],
  ]);
  const guard = kernelBody(fn([loop])).split(/^bytes\.version\.(?:fast|slow)\d+:$/m)[0]!;
  expect(guard).toMatch(/icmp sge i64 %\S+, -2147483648/);
  expect(guard).toMatch(/icmp sle i64 %\S+, 2147483647/);
});

test("an inner cast or a -0 offset keeps its access checked", () => {
  // for (let i = 0; i < n; i = (i + 1) | 0) out[((k + i) | 0) + 1] = 0
  const index = bin("+", bin("|", bin("+", ref("k"), ref("i")), num(0)), num(1));
  const loop = wrapCounted([set(ref("out", f64s), index, num(0))]);
  expect(match(fn([loop]), loop)).toBeNull();
  // `-0 - i` is -0 at i = 0, a value no int32 range covers, so neither the
  // cast nor its operand gets one: out[(-0 - i) | 0] = 0
  const negativeZero = bin("|", bin("-", num(-0), ref("i")), num(0));
  const signed = wrapCounted([set(ref("out", f64s), negativeZero, num(0))]);
  expect(match(fn([signed]), signed)).toBeNull();
});

test("a cast index of a worker program tests shared storage beside its signed range", () => {
  const index = bin("|", bin("+", ref("k"), ref("i")), num(0));
  const loop = wrapCounted([set(ref("out", f64s), index, get(ref("src", f64s), ref("i")))]);
  const body = kernelBody(fn([loop]), true);
  const guard = body.slice(0, body.search(/^bytes\.version\.(fast|slow)\d+:$/m));
  expect(guard.match(/icmp eq ptr %\S+, null/g)).toHaveLength(2);
  expect(guard).toMatch(/icmp sle i64 %\S+, 2147483647/);
  const fast = /^bytes\.version\.fast\d+:$[^]*?^bytes\.version\.fast\.shared\d+:$/m.exec(body)![0];
  expect(fast).not.toContain("bytes.index");
  expect(fast).not.toContain("bytes.shared");
});

test("linear counted-loop DataView 64-bit reads and writes version without slow or exception checks", () => {
  const dvGet = (view: IrExpr, off: IrExpr, signed: boolean): IrExpr => ({
    kind: "libCall",
    fn: "bigint.dataViewGet",
    args: [
      view,
      off,
      { kind: "boolLit", value: signed, type: BOOL, loc },
      { kind: "boolLit", value: true, type: BOOL, loc },
    ],
    type: BIGINT_T,
    loc,
  });
  const dvSet = (view: IrExpr, off: IrExpr, value: IrExpr): IrStmt => ({
    kind: "exprStmt",
    expr: {
      kind: "libCall",
      fn: "bigint.dataViewSet",
      args: [view, off, value, { kind: "boolLit", value: true, type: BOOL, loc }],
      type: VOID,
      loc,
    },
    loc,
  });
  const off = bin("+", ref("k"), bin("*", ref("i"), num(8)));
  const loop = wrapCounted([
    dvSet(ref("dst", BYTES_U8), off, dvGet(ref("src", BYTES_U8), off, false)),
  ]);
  const kernel: IrFunction = {
    name: "kernel",
    params: [
      { localId: "src", name: "src", type: BYTES_U8 },
      { localId: "dst", name: "dst", type: BYTES_U8 },
      { localId: "k", name: "k", type: F64 },
      { localId: "n", name: "n", type: F64 },
    ],
    returnType: VOID,
    locals: [
      local("src", BYTES_U8),
      local("dst", BYTES_U8),
      local("k", F64),
      local("n", F64),
      local("i", F64, true),
    ],
    body: [loop],
    loc,
  };
  const version = match(kernel, loop)!;
  expect(version).not.toBeNull();
  expect(version.affine.map((c) => [c.scale, c.minOffset, c.maxEnd])).toEqual([
    [8, 0, 7],
    [8, 0, 7],
  ]);
  expect(version.scopes).not.toBeNull();
  expect(version.scopes!.receivers).toEqual([0, 1]);
  const body = kernelBody(kernel);
  const fast = /^bytes\.version\.fast\d+:$[^]*?^bytes\.version\.done\d+:$/m.exec(body)![0];
  expect(fast).not.toContain("u64.read.slow");
  expect(fast).not.toContain("u64.write.slow");
  expect(fast).not.toContain("@scr_bigint_dataview_");
  expect(fast).not.toContain("scr_exc_active");
  expect(fast).toContain("load i64, ptr");
  expect(fast).toContain("store i64 ");
  expect(fast).toContain("!alias.scope");
  const slow = body.slice(body.search(/^bytes\.version\.slow\d+:$/m), body.indexOf(fast));
  expect(slow).toContain("@scr_bigint_dataview_get");
});

test("counted-loop DataView bounds elision handles 64-bit and 32-bit accesses and preserves RangeError on OOB", async () => {
  const source = `
export function scanU64(view: DataView, base: number, cap: number): number {
  let count = 0;
  for (let pos = 0; pos < cap; pos = (pos + 1) | 0) {
    if (view.getBigUint64(base + pos * 8, true) > 100n) count = (count + 1) | 0;
  }
  return count;
}

export function scanI64(view: DataView, base: number, cap: number): number {
  let count = 0;
  for (let pos = 0; pos < cap; pos = (pos + 1) | 0) {
    if (view.getBigInt64(base + pos * 8, true) < 0n) count = (count + 1) | 0;
  }
  return count;
}

export function copyU64(src: DataView, srcBase: number, dst: DataView, dstBase: number, cap: number): void {
  for (let pos = 0; pos < cap; pos = (pos + 1) | 0) {
    dst.setBigUint64(dstBase + pos * 8, src.getBigUint64(srcBase + pos * 8, true), true);
  }
}

export function copyU32(src: DataView, srcBase: number, dst: DataView, dstBase: number, cap: number): number {
  let sum = 0;
  for (let pos = 0; pos < cap; pos = (pos + 1) | 0) {
    const v = src.getUint32(srcBase + pos * 4, true);
    dst.setUint32(dstBase + pos * 4, v, true);
    sum = (sum + src.getInt32(srcBase + pos * 4, true)) | 0;
  }
  return sum;
}

const raw = new Uint8Array(256);
const outRaw = new Uint8Array(256);
const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
const out = new DataView(outRaw.buffer, outRaw.byteOffset, outRaw.byteLength);
for (let i = 0; i < 32; i++) {
  view.setBigInt64(i * 8, i < 5 ? -BigInt(i + 1) : BigInt(i * 20), true);
}
copyU64(view, 0, out, 0, 32);
const u64Count = scanU64(out, 0, 32);
const i64Count = scanI64(out, 0, 32);
// Overlapping same-buffer copy must fall back to the slow loop cleanly.
const overlapRaw = new Uint8Array(64);
const ovA = new DataView(overlapRaw.buffer, 0, 48);
const ovB = new DataView(overlapRaw.buffer, 8, 48);
for (let i = 0; i < 6; i++) ovA.setBigUint64(i * 8, BigInt(i + 1), true);
copyU64(ovA, 0, ovB, 0, 5);
const overlapLast = ovB.getBigUint64(32, true);
const u32Raw = new Uint8Array(32);
const u32Out = new Uint8Array(32);
const u32View = new DataView(u32Raw.buffer);
const u32Dst = new DataView(u32Out.buffer);
for (let i = 0; i < 8; i++) u32View.setInt32(i * 4, i - 2, true);
const u32Sum = copyU32(u32View, 0, u32Dst, 0, 8);
let oobName = "none";
try {
  scanU64(out, 0, 33);
} catch (e) {
  oobName = (e as Error).name;
}
let negName = "none";
try {
  scanU64(out, -8, 4);
} catch (e) {
  negName = (e as Error).name;
}
console.log(u64Count, i64Count, overlapLast.toString(), u32Sum, oobName, negName);
`;
  const dir = await mkdtemp(join(tmpdir(), "scriptc-dv-linear-"));
  try {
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
    expect(llRes.ok).toBe(true);
    const ll = await readFile(llPath, "utf8");
    for (const name of ["scanU64", "scanI64", "copyU64", "copyU32"]) {
      const fnBody = new RegExp(`^define [^\\n]*@sc_b?f_[^\\n(]*${name}[^]*?^}`, "m").exec(ll)![0];
      const fast = /^bytes\.version\.fast\d+:$[^]*?^bytes\.version\.done\d+:$/m.exec(fnBody)![0];
      expect(fast).not.toContain("u64.read.slow");
      expect(fast).not.toContain("u64.write.slow");
      expect(fast).not.toContain("bytes.number.slow");
      expect(fast).not.toContain("@scr_bigint_dataview_");
      expect(fast).not.toContain("scr_exc_active");
    }
    const binRes = await compile(entry, { outDir: dir, outPath: binPath });
    expect(binRes.ok).toBe(true);
    const stdout = execFileSync(binPath, [], { encoding: "utf8", timeout: 10000 }).trim();
    // u64Count: i=0..4 are negative (unsigned > 2^63 > 100n -> 5), i=6..31 have i*20 >= 120 > 100n (26) => 31
    // i64Count: i=0..4 are negative => 5
    // overlapLast: ovB[i] = ovA[i] propagates 1n across all 5 slots => 1
    // u32Sum: (-2 + -1 + 0 + 1 + 2 + 3 + 4 + 5) = 12
    expect(stdout).toBe("31 5 1 12 RangeError RangeError");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("strided for-loop shifts off + (q << k) version with signed int32 shift guard", () => {
  // for (let q = 0; q < n; q = (q + 1) | 0) out[q] = src[k + (q << 2)]
  const shifted = bin("<<", ref("i"), num(2));
  const idx = bin("+", ref("k"), shifted);
  const loop = wrapCounted([set(ref("out", f64s), ref("i"), get(ref("src", f64s), idx))]);
  const kernel = fn([loop]);
  const version = match(kernel, loop)!;
  expect(version).not.toBeNull();
  expect(version.affine.map((c) => [c.scale, c.minOffset, c.maxEnd, c.subWraps])).toEqual([
    [1, 0, 0, []],
    [4, 0, 0, [{ scale: 4, offset: 0 }]],
  ]);
  expect(version.ranges.get(shifted)).toEqual({ min: 0, max: 2 ** 31 - 1 });
  const body = kernelBody(kernel);
  const guard = body.slice(0, body.search(/^bytes\.version\.(fast|slow)\d+:$/m));
  expect(guard).toMatch(/icmp sge i64 %\S+, -2147483648/);
  expect(guard).toMatch(/icmp sle i64 %\S+, 2147483647/);
  const fast = /^bytes\.version\.fast\d+:$[^]*?^bytes\.version\.done\d+:$/m.exec(body)![0];
  expect(fast).not.toContain("bytes.index");
});

test("canonical while loops with invariant offsets, strides, and i + k <= limit version cleanly", () => {
  // while (i < n && src[k + (i << 2)] === table[k + i]) i = (i + 1) | 0
  const loop: IrStmt & { kind: "while" } = {
    kind: "while",
    cond: {
      kind: "logical",
      op: "&&",
      left: { kind: "bin", op: "<", left: ref("i"), right: ref("n"), type: BOOL, loc },
      right: {
        kind: "bin",
        op: "===",
        left: get(ref("src", f64s), bin("+", ref("k"), bin("<<", ref("i"), num(2)))),
        right: get(ref("table", i32s), bin("+", ref("k"), ref("i"))),
        type: BOOL,
        loc,
      },
      type: BOOL,
      loc,
    },
    body: [
      {
        kind: "assign",
        localId: "i",
        value: bin("|", bin("+", ref("i"), num(1)), num(0)),
        loc,
      },
    ],
    loc,
  };
  const kernel = fn([{ kind: "assign", localId: "i", value: num(0), loc }, loop]);
  const ranges = analyzeIntegerRanges(kernel);
  const locals = new Map(kernel.locals.map((l) => [l.id, l]));
  const version = matchBytesLoopVersion(loop, null, {
    locals,
    invariantGlobals: new Set(),
    captured: new Set(),
    ranges,
    initialized: findInitializedByteLoopBindings(kernel).get(loop) ?? new Set(),
    proven: new Set(),
    workers: false,
    owned: new Set(),
    scalarStrings: new Set(),
  })!;
  expect(version).not.toBeNull();
  expect(version.bounds.size).toBe(2);
  expect(version.bounded.map((b) => [b.strided?.scale, b.strided?.subWraps])).toEqual([
    [4, [{ scale: 4, offset: 0 }]],
    [1, []],
  ]);
  const body = kernelBody(kernel);
  const fast = /^bytes\.version\.fast\d+:$[^]*?^bytes\.version\.done\d+:$/m.exec(body)![0];
  expect(fast).not.toContain("bytes.index");
});

test("cold-exit stores are excluded from alias checks and read-read pairs are pruned", () => {
  const extra = [local("r1", i32s), local("r2", i32s), local("r3", i32s), local("r4", i32s)];
  const makeFn = (body: IrStmt[]): IrFunction => ({
    name: "kernel",
    params: [
      { localId: "out", name: "out", type: f64s },
      { localId: "r1", name: "r1", type: i32s },
      { localId: "r2", name: "r2", type: i32s },
      { localId: "r3", name: "r3", type: i32s },
      { localId: "r4", name: "r4", type: i32s },
      { localId: "n", name: "n", type: F64 },
      { localId: "k", name: "k", type: F64 },
    ],
    returnType: VOID,
    locals: [local("out", f64s), ...extra, local("n", F64), local("k", F64), local("i", F64, true)],
    body,
    loc,
  });
  // Case 1: Store to `out` is ONLY on a cold break path -> zero alias checks!
  const coldBreakLoop = counted([
    {
      kind: "if",
      cond: {
        kind: "bin",
        op: "===",
        left: bin(
          "+",
          bin("+", get(ref("r1", i32s), ref("i")), get(ref("r2", i32s), ref("i"))),
          bin("+", get(ref("r3", i32s), ref("i")), get(ref("r4", i32s), ref("i"))),
        ),
        right: ref("k"),
        type: BOOL,
        loc,
      },
      then: [set(ref("out", f64s), num(0), ref("i")), { kind: "break", loc }],
      else_: null,
      loc,
    },
  ]);
  const coldKernel = makeFn([coldBreakLoop]);
  const coldVersion = match(coldKernel, coldBreakLoop)!;
  expect(coldVersion).not.toBeNull();
  expect(coldVersion.scopes).toBeNull();
  const coldBody = kernelBody(coldKernel);
  const coldGuard = coldBody.slice(0, coldBody.search(/^bytes\.version\.(fast|slow)\d+:$/m));
  expect(coldGuard).not.toContain("ptrtoint");

  // Case 2: Store to `out` on iterating path with 4 read-only views ->
  // only 4 (out, r_i) pair checks instead of C(5, 2) = 10!
  const hotWriteLoop = counted([
    set(
      ref("out", f64s),
      ref("i"),
      bin(
        "+",
        bin("+", get(ref("r1", i32s), ref("i")), get(ref("r2", i32s), ref("i"))),
        bin("+", get(ref("r3", i32s), ref("i")), get(ref("r4", i32s), ref("i"))),
      ),
    ),
  ]);
  const hotKernel = makeFn([hotWriteLoop]);
  const hotVersion = match(hotKernel, hotWriteLoop)!;
  expect(hotVersion).not.toBeNull();
  expect(hotVersion.scopes).not.toBeNull();
  expect(hotVersion.scopes!.receivers).toHaveLength(5);
  expect(hotVersion.scopes!.checkPairs).toHaveLength(4);
  const hotBody = kernelBody(hotKernel);
  const hotGuard = hotBody.slice(0, hotBody.search(/^bytes\.version\.(fast|slow)\d+:$/m));
  expect(hotGuard.match(/icmp ule i64 /g)).toHaveLength(8); // 4 pairs * 2 compares
});

test("distinct fresh construction-only fields prune alias checks while true aliasing falls back safely", async () => {
  const source = `
class FreshPair {
  readonly keys: Uint8Array;
  readonly vals: Uint32Array;
  constructor(n: number) {
    this.keys = new Uint8Array(n);
    this.vals = new Uint32Array(n);
  }
  accumulate(n: number): void {
    const keys = this.keys;
    const vals = this.vals;
    for (let i = 0; i < n; i = (i + 1) | 0) {
      vals[i] = (vals[i]! + keys[i]!) | 0;
    }
  }
}

class SharedPair {
  readonly a: Uint32Array;
  readonly b: Uint32Array;
  constructor(buf: ArrayBuffer) {
    this.a = new Uint32Array(buf, 0, 8);
    this.b = new Uint32Array(buf, 4, 8);
  }
  propagate(n: number): void {
    const a = this.a;
    const b = this.b;
    for (let i = 0; i < n; i = (i + 1) | 0) {
      b[i] = a[i]!;
    }
  }
}

export function lcpWhile(a: Uint8Array, offA: number, b: Uint8Array, offB: number, limit: number): number {
  let i = 0;
  while (i < limit && a[offA + i] === b[offB + i]) {
    i = (i + 1) | 0;
  }
  return i;
}

export function stridedWhile(arr: Uint32Array, off: number, count: number): number {
  let q = 0;
  let sum = 0;
  while (q < count) {
    sum = (sum + arr[off + (q << 2)]!) | 0;
    q = (q + 1) | 0;
  }
  return sum;
}

const fp = new FreshPair(8);
for (let i = 0; i < 8; i++) fp.keys[i] = i + 1;
fp.accumulate(8);
const sharedBuf = new ArrayBuffer(36);
const sp = new SharedPair(sharedBuf);
sp.a[0] = 7;
sp.propagate(7);
const u1 = new Uint8Array([1, 2, 3, 4, 9]);
const u2 = new Uint8Array([0, 1, 2, 3, 8]);
const lcp = lcpWhile(u1, 0, u2, 1, 5);
const grid = new Uint32Array(20);
for (let i = 0; i < 20; i++) grid[i] = i + 1;
const stridedOk = stridedWhile(grid, 1, 4);
const stridedOob = stridedWhile(grid, 1, 5);
console.log(fp.vals[7], sp.b[6], lcp, stridedOk, stridedOob);
`;
  const dir = await mkdtemp(join(tmpdir(), "scriptc-loop-ver-2-"));
  try {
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
    expect(llRes.ok).toBe(true);
    const ll = await readFile(llPath, "utf8");
    // FreshPair.accumulate: distinct fresh construction-only fields -> 0 ptrtoint alias checks!
    const accFn = /^define [^\n]*FreshPair[^\n]*accumulate[^]*?^}/m.exec(ll)![0];
    const accGuard = accFn.slice(0, accFn.search(/^bytes\.version\.(fast|slow)\d+:$/m));
    expect(accGuard).not.toContain("ptrtoint");
    const accFast = /^bytes\.version\.fast\d+:$[^]*?^bytes\.version\.done\d+:$/m.exec(accFn)![0];
    expect(accFast).toContain("!alias.scope");
    // SharedPair.propagate: views share a buffer -> MUST keep ptrtoint runtime alias check!
    const propFn = /^define [^\n]*SharedPair[^\n]*propagate[^]*?^}/m.exec(ll)![0];
    const propGuard = propFn.slice(0, propFn.search(/^bytes\.version\.(fast|slow)\d+:$/m));
    expect(propGuard).toContain("ptrtoint");
    // lcpWhile and stridedWhile: both versioned with zero bounds checks in fast copy!
    for (const name of ["lcpWhile", "stridedWhile"]) {
      const fnBody = new RegExp(`^define [^\\n]*@sc_b?f_[^\\n(]*${name}[^]*?^}`, "m").exec(ll)![0];
      const fast = /^bytes\.version\.fast\d+:$[^]*?^bytes\.version\.done\d+:$/m.exec(fnBody)![0];
      expect(fast).not.toContain("bytes.index");
    }
    const binRes = await compile(entry, { outDir: dir, outPath: binPath });
    expect(binRes.ok).toBe(true);
    const stdout = execFileSync(binPath, [], { encoding: "utf8", timeout: 10000 }).trim();
    // fp.vals[7] = 8
    // sp.b[6] = 7 (true overlap: b[i] = a[i] propagates 7 along overlapping slices!)
    // lcp = 3 (1,2,3 match; 4 !== 8)
    // stridedOk: grid[1]+grid[5]+grid[9]+grid[13] = 2+6+10+14 = 32
    // stridedOob: grid[1]+grid[5]+grid[9]+grid[13]+grid[17] = 2+6+10+14+18 = 50
    expect(stdout).toBe("8 7 3 32 50");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
