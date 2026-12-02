import { expect, test } from "vitest";
import { specializeDirectCallbacks } from "./direct-callback-specialization.js";
import {
  BOOL,
  DYN,
  F64,
  VOID,
  funcOf,
  type IrExpr,
  type IrFunction,
  type IrModule,
  type IrType,
} from "./ir.js";

const BIGINT: IrType = { kind: "bigint" };
import { everyStmtList } from "./traverse.js";
import { validateModule } from "./validate.js";

const loc = { file: "direct-callbacks.ts", start: 0, end: 0 };
const cb1 = funcOf([F64], F64);
const cb2 = funcOf([F64, F64], F64);
const ref = (localId: string, type = cb1): IrExpr => ({ kind: "varRef", localId, type, loc });
const closure = (fnName: string, captures: string[] = [], type = cb1, adapts?: true): IrExpr => ({
  kind: "closure",
  fnName,
  captures,
  ...(adapts ? { adapts: true as const } : {}),
  type,
  loc,
});
const call = (callee: string, args: IrExpr[], type = F64): IrExpr => ({
  kind: "call",
  callee,
  args,
  type,
  loc,
});
const num = (value: number): IrExpr => ({ kind: "numLit", value, type: F64, loc });

function plainTarget(name: string, addend: number): IrFunction {
  return {
    name,
    sourceName: name,
    ownsPrototype: true,
    params: [{ localId: "x", name: "x", type: F64 }],
    locals: [{ id: "x", name: "x", type: F64, mutable: true }],
    returnType: F64,
    body: [
      {
        kind: "return",
        value: { kind: "bin", op: "+", left: ref("x", F64), right: num(addend), type: F64, loc },
        loc,
      },
    ],
    loc,
  };
}

function nonCapturingLambda(name: string, factor: number): IrFunction {
  return {
    name,
    sourceName: "<anonymous>",
    params: [{ localId: "x", name: "x", type: F64 }],
    locals: [{ id: "x", name: "x", type: F64, mutable: true }],
    captures: [],
    returnType: F64,
    body: [
      {
        kind: "return",
        value: { kind: "bin", op: "*", left: ref("x", F64), right: num(factor), type: F64, loc },
        loc,
      },
    ],
    loc,
  };
}

function makeApply(name = "apply"): IrFunction {
  return {
    name,
    sourceName: name,
    ownsPrototype: true,
    params: [
      { localId: "x", name: "x", type: F64 },
      { localId: "f", name: "f", type: cb1 },
    ],
    locals: [
      { id: "x", name: "x", type: F64, mutable: true },
      { id: "f", name: "f", type: cb1, mutable: true },
    ],
    returnType: F64,
    body: [
      {
        kind: "return",
        value: { kind: "callValue", callee: ref("f"), args: [ref("x", F64)], type: F64, loc },
        loc,
      },
    ],
    loc,
  };
}

function moduleOf(functions: IrFunction[], extras: Partial<IrModule> = {}): IrModule {
  return {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "main",
    functions,
    ...extras,
  };
}

function opsIn(fn: IrFunction | undefined): string[] {
  const out: string[] = [];
  everyStmtList(fn?.body ?? [], {
    stmt: () => true,
    expr: (e) => {
      if (e.kind === "call") out.push(`call:${e.callee}(${e.args.length})`);
      else if (e.kind === "callValue") out.push("callValue");
      else if (e.kind === "closure") out.push(`closure:${e.fnName}`);
      return true;
    },
  });
  return out;
}

const named = (mod: IrModule, name: string) => mod.functions.find((fn) => fn.name === name);

test("monomorphizes direct function refs and non-capturing lambdas, removes params, and deduplicates", () => {
  const main: IrFunction = {
    name: "main",
    params: [],
    locals: [],
    returnType: VOID,
    body: [
      { kind: "exprStmt", expr: call("apply", [num(1), closure("inc")]), loc },
      { kind: "exprStmt", expr: call("apply", [num(2), closure("%lam1")]), loc },
      { kind: "exprStmt", expr: call("apply", [num(3), closure("inc")]), loc },
      { kind: "exprStmt", expr: call("apply", [num(4), closure("%lam1")]), loc },
    ],
    loc,
  };
  const mod = moduleOf([plainTarget("inc", 1), nonCapturingLambda("%lam1", 3), makeApply(), main]);
  const out = specializeDirectCallbacks(mod);
  expect(validateModule(out)).toEqual([]);

  // Original `apply` and lifted `%lam1` are unreachable and pruned.
  expect(named(out, "apply")).toBeUndefined();
  expect(named(out, "%lam1")).toBeUndefined();

  // `main` has zero closures and reuses specialized clones for repeated targets.
  expect(opsIn(named(out, "main"))).toEqual([
    "call:apply.fn0(1)",
    "call:apply.fn1(1)",
    "call:apply.fn0(1)",
    "call:apply.fn1(1)",
  ]);

  const specInc = named(out, "apply.fn0")!;
  expect(specInc.params.map((p) => p.localId)).toEqual(["x"]);
  expect(specInc.locals.map((l) => l.id)).toEqual(["x"]);
  expect(opsIn(specInc)).toEqual(["call:inc(1)"]);

  const specLam = named(out, "apply.fn1")!;
  expect(specLam.params.map((p) => p.localId)).toEqual(["x"]);
  expect(opsIn(specLam)).toEqual(["call:%lam1.fn0(1)"]);
  expect(named(out, "%lam1.fn0")?.captures).toBeUndefined();
});

test("specializes even a single call site (no multi-target requirement)", () => {
  const main: IrFunction = {
    name: "main",
    params: [],
    locals: [],
    returnType: VOID,
    body: [{ kind: "exprStmt", expr: call("apply", [num(10), closure("inc")]), loc }],
    loc,
  };
  const out = specializeDirectCallbacks(moduleOf([plainTarget("inc", 1), makeApply(), main]));
  expect(validateModule(out)).toEqual([]);
  expect(named(out, "apply")).toBeUndefined();
  expect(opsIn(named(out, "main"))).toEqual(["call:apply.fn0(1)"]);
  expect(opsIn(named(out, "apply.fn0"))).toEqual(["call:inc(1)"]);
});

test("propagates through forwarding chains and self-recursion", () => {
  const rec: IrFunction = {
    name: "rec",
    sourceName: "rec",
    ownsPrototype: true,
    params: [
      { localId: "n", name: "n", type: F64 },
      { localId: "f", name: "f", type: cb1 },
    ],
    locals: [
      { id: "n", name: "n", type: F64, mutable: true },
      { id: "f", name: "f", type: cb1, mutable: true },
    ],
    returnType: F64,
    body: [
      {
        kind: "if",
        cond: { kind: "bin", op: "<=", left: ref("n", F64), right: num(0), type: BOOL, loc },
        then: [
          {
            kind: "return",
            value: { kind: "callValue", callee: ref("f"), args: [ref("n", F64)], type: F64, loc },
            loc,
          },
        ],
        else_: null,
        loc,
      },
      {
        kind: "return",
        value: call("rec", [
          { kind: "bin", op: "-", left: ref("n", F64), right: num(1), type: F64, loc },
          ref("f"),
        ]),
        loc,
      },
    ],
    loc,
  };
  const wrap: IrFunction = {
    name: "wrap",
    sourceName: "wrap",
    ownsPrototype: true,
    params: [
      { localId: "n", name: "n", type: F64 },
      { localId: "g", name: "g", type: cb1 },
    ],
    locals: [
      { id: "n", name: "n", type: F64, mutable: true },
      { id: "g", name: "g", type: cb1, mutable: true },
    ],
    returnType: F64,
    body: [{ kind: "return", value: call("rec", [ref("n", F64), ref("g")]), loc }],
    loc,
  };
  const main: IrFunction = {
    name: "main",
    params: [],
    locals: [],
    returnType: VOID,
    body: [{ kind: "exprStmt", expr: call("wrap", [num(5), closure("inc")]), loc }],
    loc,
  };
  const out = specializeDirectCallbacks(moduleOf([plainTarget("inc", 1), rec, wrap, main]));
  expect(validateModule(out)).toEqual([]);
  expect(opsIn(named(out, "main"))).toEqual(["call:wrap.fn0(1)"]);
  expect(opsIn(named(out, "wrap.fn0"))).toEqual(["call:rec.fn0(1)"]);
  expect(opsIn(named(out, "rec.fn0"))).toEqual(["call:inc(1)", "call:rec.fn0(1)"]);
  expect(named(out, "wrap")).toBeUndefined();
  expect(named(out, "rec")).toBeUndefined();
});

test("devirtualizes single-def local closures and prunes dead local declarations", () => {
  const main: IrFunction = {
    name: "main",
    params: [],
    locals: [{ id: "step", name: "step", type: cb1, mutable: false }],
    returnType: VOID,
    body: [
      { kind: "varDecl", localId: "step", init: closure("%lam1"), loc },
      { kind: "exprStmt", expr: call("apply", [num(7), ref("step")]), loc },
      {
        kind: "exprStmt",
        expr: { kind: "callValue", callee: ref("step"), args: [num(8)], type: F64, loc },
        loc,
      },
    ],
    loc,
  };
  const out = specializeDirectCallbacks(
    moduleOf([nonCapturingLambda("%lam1", 2), makeApply(), main]),
  );
  expect(validateModule(out)).toEqual([]);
  const outMain = named(out, "main")!;
  expect(outMain.locals).toEqual([]);
  expect(outMain.body.some((s) => s.kind === "varDecl")).toBe(false);
  expect(opsIn(outMain)).toEqual(["call:apply.fn0(1)", "call:%lam1.fn0(1)"]);
  expect(named(out, "%lam1")).toBeUndefined();
});

test("unwraps pure signature adapters into capture-free direct wrappers", () => {
  const adaptFactory: IrFunction = {
    name: "%fn.adapt.0",
    params: [{ localId: "f.0", name: "f", type: cb1 }],
    locals: [{ id: "f.0", name: "f", type: cb1, mutable: false, boxed: true }],
    returnType: cb2,
    body: [
      {
        kind: "return",
        value: closure("%fn.adapt.0.impl", ["f.0"], cb2, true),
        loc,
      },
    ],
    loc,
  };
  const adaptImpl: IrFunction = {
    name: "%fn.adapt.0.impl",
    captures: [{ localId: "f.0", name: "f", type: cb1 }],
    params: [
      { localId: "a.0", name: "a0", type: F64 },
      { localId: "a.1", name: "a1", type: F64 },
    ],
    locals: [
      { id: "a.0", name: "a0", type: F64, mutable: true },
      { id: "a.1", name: "a1", type: F64, mutable: true },
      { id: "f.0", name: "f", type: cb1, mutable: false, boxed: true },
    ],
    returnType: F64,
    body: [
      {
        kind: "return",
        value: {
          kind: "callValue",
          callee: ref("f.0", cb1),
          receiver: { kind: "libCall", fn: "dyn.this", args: [], type: DYN, loc },
          args: [ref("a.0", F64)],
          type: F64,
          loc,
        },
        loc,
      },
    ],
    loc,
  };
  const apply2: IrFunction = {
    name: "apply2",
    sourceName: "apply2",
    ownsPrototype: true,
    params: [
      { localId: "x", name: "x", type: F64 },
      { localId: "y", name: "y", type: F64 },
      { localId: "f", name: "f", type: cb2 },
    ],
    locals: [
      { id: "x", name: "x", type: F64, mutable: true },
      { id: "y", name: "y", type: F64, mutable: true },
      { id: "f", name: "f", type: cb2, mutable: true },
    ],
    returnType: F64,
    body: [
      {
        kind: "return",
        value: {
          kind: "callValue",
          callee: ref("f", cb2),
          args: [ref("x", F64), ref("y", F64)],
          type: F64,
          loc,
        },
        loc,
      },
    ],
    loc,
  };
  const main: IrFunction = {
    name: "main",
    params: [],
    locals: [],
    returnType: VOID,
    body: [
      {
        kind: "exprStmt",
        expr: call("apply2", [num(1), num(2), call("%fn.adapt.0", [closure("inc")], cb2)]),
        loc,
      },
    ],
    loc,
  };
  const out = specializeDirectCallbacks(
    moduleOf([plainTarget("inc", 1), adaptFactory, adaptImpl, apply2, main]),
  );
  expect(validateModule(out)).toEqual([]);
  expect(named(out, "%fn.adapt.0")).toBeUndefined();
  expect(named(out, "%fn.adapt.0.impl")).toBeUndefined();
  expect(named(out, "apply2")).toBeUndefined();
  expect(opsIn(named(out, "main"))).toEqual(["call:apply2.fn0(2)"]);
  expect(opsIn(named(out, "apply2.fn0"))).toEqual(["call:%fn.adapt.0.impl.fn0(2)"]);
  expect(opsIn(named(out, "%fn.adapt.0.impl.fn0"))).toEqual(["call:inc(1)"]);
});

test("fails closed for escaping, TDZ-capture, rebound, this-reading, selfRef, and TDZ callbacks", () => {
  // 1. Escaping callback (returned by HOF)
  const returning: IrFunction = {
    name: "retCb",
    ownsPrototype: true,
    params: [{ localId: "f", name: "f", type: cb1 }],
    locals: [{ id: "f", name: "f", type: cb1, mutable: true }],
    returnType: cb1,
    body: [
      {
        kind: "exprStmt",
        expr: { kind: "callValue", callee: ref("f"), args: [num(1)], type: F64, loc },
        loc,
      },
      { kind: "return", value: ref("f"), loc },
    ],
    loc,
  };
  const mEscape = moduleOf([
    plainTarget("inc", 1),
    returning,
    {
      name: "main",
      params: [],
      locals: [],
      returnType: VOID,
      body: [{ kind: "exprStmt", expr: call("retCb", [closure("inc")], cb1), loc }],
      loc,
    },
  ]);
  expect(specializeDirectCallbacks(mEscape)).toBe(mEscape);

  // 2. Capturing a TDZ binding
  const capFn: IrFunction = {
    name: "%capTdz",
    captures: [{ localId: "k", name: "k", type: F64 }],
    params: [{ localId: "x", name: "x", type: F64 }],
    locals: [
      { id: "x", name: "x", type: F64, mutable: true },
      { id: "k", name: "k", type: F64, mutable: false, boxed: true, tdz: true },
    ],
    returnType: F64,
    body: [
      {
        kind: "return",
        value: { kind: "bin", op: "+", left: ref("x", F64), right: ref("k", F64), type: F64, loc },
        loc,
      },
    ],
    loc,
  };
  const mCap = moduleOf([
    capFn,
    makeApply(),
    {
      name: "main",
      params: [],
      locals: [{ id: "k", name: "k", type: F64, mutable: false, boxed: true, tdz: true }],
      returnType: VOID,
      body: [
        { kind: "varDecl", localId: "k", init: null, loc },
        { kind: "exprStmt", expr: call("apply", [num(1), closure("%capTdz", ["k"])]), loc },
        { kind: "assign", localId: "k", value: num(5), initializes: true, loc },
      ],
      loc,
    },
  ]);
  expect(specializeDirectCallbacks(mCap)).toBe(mCap);

  // 3. Rebound parameter inside HOF
  const reboundApply = makeApply();
  reboundApply.body.unshift({ kind: "assign", localId: "f", value: closure("inc"), loc });
  const mRebound = moduleOf([
    plainTarget("inc", 1),
    reboundApply,
    {
      name: "main",
      params: [],
      locals: [],
      returnType: VOID,
      body: [{ kind: "exprStmt", expr: call("apply", [num(1), closure("inc")]), loc }],
      loc,
    },
  ]);
  expect(specializeDirectCallbacks(mRebound)).toBe(mRebound);

  // 4. Target reads ambient `this`
  const readsThis: IrFunction = {
    name: "readsThis",
    ownsPrototype: true,
    params: [{ localId: "x", name: "x", type: F64 }],
    locals: [{ id: "x", name: "x", type: F64, mutable: true }],
    returnType: F64,
    body: [
      {
        kind: "exprStmt",
        expr: { kind: "libCall", fn: "dyn.this", args: [], type: DYN, loc },
        loc,
      },
      { kind: "return", value: ref("x", F64), loc },
    ],
    loc,
  };
  const mThis = moduleOf([
    readsThis,
    makeApply(),
    {
      name: "main",
      params: [],
      locals: [],
      returnType: VOID,
      body: [{ kind: "exprStmt", expr: call("apply", [num(1), closure("readsThis")]), loc }],
      loc,
    },
  ]);
  expect(specializeDirectCallbacks(mThis)).toBe(mThis);

  // 5. Non-capturing lambda using selfRef
  const selfLam: IrFunction = {
    name: "%selfLam",
    captures: [],
    params: [{ localId: "x", name: "x", type: F64 }],
    locals: [{ id: "x", name: "x", type: F64, mutable: true }],
    returnType: F64,
    body: [
      {
        kind: "return",
        value: {
          kind: "callValue",
          callee: { kind: "selfRef", type: cb1, loc },
          args: [ref("x", F64)],
          type: F64,
          loc,
        },
        loc,
      },
    ],
    loc,
  };
  const mSelf = moduleOf([
    selfLam,
    makeApply(),
    {
      name: "main",
      params: [],
      locals: [],
      returnType: VOID,
      body: [{ kind: "exprStmt", expr: call("apply", [num(1), closure("%selfLam")]), loc }],
      loc,
    },
  ]);
  expect(specializeDirectCallbacks(mSelf)).toBe(mSelf);

  // 6. TDZ local binding
  const mTdz = moduleOf([
    plainTarget("inc", 1),
    makeApply(),
    {
      name: "main",
      params: [],
      locals: [{ id: "f", name: "f", type: cb1, mutable: false, tdz: true }],
      returnType: VOID,
      body: [
        { kind: "exprStmt", expr: call("apply", [num(1), ref("f")]), loc },
        { kind: "varDecl", localId: "f", init: closure("inc"), loc },
      ],
      loc,
    },
  ]);
  expect(specializeDirectCallbacks(mTdz)).toBe(mTdz);
});

test("enforces per-function copy budget and extends contracts to clones", () => {
  const targets = Array.from({ length: 12 }, (_, i) => plainTarget(`t${i}`, i));
  const main: IrFunction = {
    name: "main",
    params: [],
    locals: [],
    returnType: VOID,
    body: targets.map((t) => ({
      kind: "exprStmt" as const,
      expr: call("apply", [num(1), closure(t.name)]),
      loc,
    })),
    loc,
  };
  const mod = moduleOf([...targets, makeApply(), main], {
    contracts: {
      noThrow: ["apply"],
      int32Params: ["apply\0x"],
      int32Returns: ["apply"],
      int32Elements: ["l:apply\0x", "r:apply"],
    },
  });
  const out = specializeDirectCallbacks(mod);
  expect(validateModule(out)).toEqual([]);

  const ops = opsIn(named(out, "main"));
  const specializedCalls = ops.filter((o) => o.startsWith("call:apply.fn"));
  const fallbackCalls = ops.filter((o) => o === "call:apply(2)");
  expect(specializedCalls).toHaveLength(8);
  expect(fallbackCalls).toHaveLength(4);
  expect(named(out, "apply")).toBeDefined();

  // Contracts propagated to specialized clones.
  expect(out.contracts?.noThrow).toContain("apply.fn0");
  expect(out.contracts?.int32Params).toContain("apply.fn0\0x");
  expect(out.contracts?.int32Returns).toContain("apply.fn0");
  expect(out.contracts?.int32Elements).toContain("l:apply.fn0\0x");
  expect(out.contracts?.int32Elements).toContain("r:apply.fn0");
});

test("specializes read-only capturing closures as plain value params and unboxes caller bindings", () => {
  const capFn: IrFunction = {
    name: "%capRo",
    captures: [
      { localId: "k", name: "k", type: F64 },
      { localId: "u", name: "u", type: BIGINT },
    ],
    params: [{ localId: "x", name: "x", type: F64 }],
    locals: [
      { id: "x", name: "x", type: F64, mutable: true },
      { id: "k", name: "k", type: F64, mutable: false, boxed: true },
      { id: "u", name: "u", type: BIGINT, mutable: false, boxed: true },
    ],
    returnType: F64,
    body: [
      {
        kind: "return",
        value: { kind: "bin", op: "+", left: ref("x", F64), right: ref("k", F64), type: F64, loc },
        loc,
      },
    ],
    loc,
  };
  const main: IrFunction = {
    name: "main",
    params: [{ localId: "u", name: "u", type: BIGINT }],
    locals: [
      { id: "u", name: "u", type: BIGINT, mutable: false, boxed: true },
      { id: "k", name: "k", type: F64, mutable: false, boxed: true },
    ],
    returnType: VOID,
    body: [
      { kind: "varDecl", localId: "k", init: num(5), loc },
      { kind: "exprStmt", expr: call("apply", [num(1), closure("%capRo", ["k", "u"])]), loc },
    ],
    loc,
  };
  const mod = moduleOf([capFn, makeApply(), main], {
    contracts: { uint64Params: ["main\0u"] },
  });
  const out = specializeDirectCallbacks(mod);
  expect(validateModule(out)).toEqual([]);

  const mainOut = named(out, "main")!;
  expect(opsIn(mainOut)).toEqual(["call:apply.fn0(3)"]);
  // Caller bindings unboxed because no surviving closure captures them.
  expect(mainOut.locals.every((l) => l.boxed !== true)).toBe(true);

  const specApply = named(out, "apply.fn0")!;
  expect(specApply.params).toHaveLength(3);
  expect(specApply.params.every((p) => p.byRef === undefined)).toBe(true);
  expect(opsIn(specApply)).toEqual(["call:%capRo.fn0(3)"]);

  const twin = named(out, "%capRo.fn0")!;
  expect(twin.captures).toBeUndefined();
  expect(twin.params).toHaveLength(3);
  expect(twin.locals.every((l) => l.boxed !== true)).toBe(true);

  // Read-only UInt64 capture propagated to uint64Params on both clone and twin.
  expect(out.contracts?.uint64Params).toContain("apply.fn0\0%cbcap.1.1");
  expect(out.contracts?.uint64Params).toContain("%capRo.fn0\0u");
  expect(named(out, "%capRo")).toBeUndefined();
  expect(named(out, "apply")).toBeUndefined();
});

test("promotes non-escaping mutable captures to stackCell + byRef('slot') and keeps shared escaping captures as byRef('box')", () => {
  const mutFn = (name: string): IrFunction => ({
    name,
    captures: [{ localId: "acc", name: "acc", type: F64 }],
    params: [{ localId: "x", name: "x", type: F64 }],
    locals: [
      { id: "x", name: "x", type: F64, mutable: true },
      { id: "acc", name: "acc", type: F64, mutable: true, boxed: true },
    ],
    returnType: F64,
    body: [
      {
        kind: "assign",
        localId: "acc",
        value: {
          kind: "bin",
          op: "+",
          left: ref("acc", F64),
          right: ref("x", F64),
          type: F64,
          loc,
        },
        loc,
      },
      { kind: "return", value: ref("acc", F64), loc },
    ],
    loc,
  });

  // Case A: Non-escaping mutable capture -> stackCell + byRef: "slot"
  const mainStack: IrFunction = {
    name: "main",
    params: [],
    locals: [{ id: "acc", name: "acc", type: F64, mutable: true, boxed: true }],
    returnType: VOID,
    body: [
      { kind: "varDecl", localId: "acc", init: num(0), loc },
      { kind: "exprStmt", expr: call("apply", [num(7), closure("%mutA", ["acc"])]), loc },
    ],
    loc,
  };
  const outStack = specializeDirectCallbacks(moduleOf([mutFn("%mutA"), makeApply(), mainStack]));
  expect(validateModule(outStack)).toEqual([]);

  const mainStackOut = named(outStack, "main")!;
  expect(opsIn(mainStackOut)).toEqual(["call:apply.fn0(2)"]);
  const accLocal = mainStackOut.locals.find((l) => l.id === "acc")!;
  expect(accLocal.boxed).toBe(true);
  expect(accLocal.stackCell).toBe(true);

  const specApply = named(outStack, "apply.fn0")!;
  expect(specApply.params[1]!.byRef).toBe("slot");
  expect(specApply.locals.find((l) => l.id === specApply.params[1]!.localId)!.stackCell).toBe(true);

  const twin = named(outStack, "%mutA.fn0")!;
  expect(twin.captures).toBeUndefined();
  expect(twin.params[1]!.byRef).toBe("slot");
  expect(twin.locals.find((l) => l.id === "acc")!.stackCell).toBe(true);

  // Case B: Mutable capture also captured by an escaping closure -> byRef: "box"
  const escReader: IrFunction = {
    name: "%escReader",
    captures: [{ localId: "acc", name: "acc", type: F64 }],
    params: [{ localId: "x", name: "x", type: F64 }],
    locals: [
      { id: "x", name: "x", type: F64, mutable: true },
      { id: "acc", name: "acc", type: F64, mutable: true, boxed: true },
    ],
    returnType: F64,
    body: [{ kind: "return", value: ref("acc", F64), loc }],
    loc,
  };
  const sink: IrFunction = {
    name: "sink",
    params: [{ localId: "f", name: "f", type: cb1 }],
    locals: [{ id: "f", name: "f", type: cb1, mutable: true }],
    returnType: cb1,
    body: [{ kind: "return", value: ref("f"), loc }],
    loc,
  };
  const mainEsc: IrFunction = {
    name: "main",
    params: [],
    locals: [{ id: "acc", name: "acc", type: F64, mutable: true, boxed: true }],
    returnType: VOID,
    body: [
      { kind: "varDecl", localId: "acc", init: num(0), loc },
      { kind: "exprStmt", expr: call("apply", [num(7), closure("%mutB", ["acc"])]), loc },
      { kind: "exprStmt", expr: call("sink", [closure("%escReader", ["acc"])], cb1), loc },
    ],
    loc,
  };
  const outEsc = specializeDirectCallbacks(
    moduleOf([mutFn("%mutB"), escReader, sink, makeApply(), mainEsc]),
  );
  expect(validateModule(outEsc)).toEqual([]);

  const mainEscOut = named(outEsc, "main")!;
  expect(opsIn(mainEscOut)).toContain("call:apply.fn0(2)");
  const escAcc = mainEscOut.locals.find((l) => l.id === "acc")!;
  expect(escAcc.boxed).toBe(true);
  expect(escAcc.stackCell).toBeUndefined();
  expect(named(outEsc, "apply.fn0")!.params[1]!.byRef).toBe("box");
  expect(named(outEsc, "%mutB.fn0")!.params[1]!.byRef).toBe("box");
});

test("specializes nested capturing callbacks and forwarding chains with stackCell promotion", () => {
  const innerLam: IrFunction = {
    name: "%inner",
    captures: [
      { localId: "acc", name: "acc", type: F64 },
      { localId: "s1", name: "s1", type: F64 },
    ],
    params: [{ localId: "s2", name: "s2", type: F64 }],
    locals: [
      { id: "s2", name: "s2", type: F64, mutable: true },
      { id: "acc", name: "acc", type: F64, mutable: true, boxed: true },
      { id: "s1", name: "s1", type: F64, mutable: false, boxed: true },
    ],
    returnType: F64,
    body: [
      {
        kind: "assign",
        localId: "acc",
        value: {
          kind: "bin",
          op: "+",
          left: {
            kind: "bin",
            op: "+",
            left: ref("acc", F64),
            right: ref("s1", F64),
            type: F64,
            loc,
          },
          right: ref("s2", F64),
          type: F64,
          loc,
        },
        loc,
      },
      { kind: "return", value: ref("acc", F64), loc },
    ],
    loc,
  };

  const outerLam: IrFunction = {
    name: "%outer",
    captures: [{ localId: "acc", name: "acc", type: F64 }],
    params: [{ localId: "s1", name: "s1", type: F64 }],
    locals: [
      { id: "s1", name: "s1", type: F64, mutable: false, boxed: true },
      { id: "acc", name: "acc", type: F64, mutable: true, boxed: true },
    ],
    returnType: F64,
    body: [
      {
        kind: "return",
        value: call("apply", [num(20), closure("%inner", ["acc", "s1"])]),
        loc,
      },
    ],
    loc,
  };

  const forwarder: IrFunction = {
    name: "wrapApply",
    params: [
      { localId: "x", name: "x", type: F64 },
      { localId: "f", name: "f", type: cb1 },
    ],
    locals: [
      { id: "x", name: "x", type: F64, mutable: true },
      { id: "f", name: "f", type: cb1, mutable: true },
    ],
    returnType: F64,
    body: [{ kind: "return", value: call("apply", [ref("x", F64), ref("f")]), loc }],
    loc,
  };

  const main: IrFunction = {
    name: "main",
    params: [],
    locals: [{ id: "acc", name: "acc", type: F64, mutable: true, boxed: true }],
    returnType: VOID,
    body: [
      { kind: "varDecl", localId: "acc", init: num(1), loc },
      { kind: "exprStmt", expr: call("wrapApply", [num(10), closure("%outer", ["acc"])]), loc },
    ],
    loc,
  };

  const out = specializeDirectCallbacks(
    moduleOf([innerLam, outerLam, forwarder, makeApply(), main]),
  );
  expect(validateModule(out)).toEqual([]);

  // Zero closures or callValues left anywhere in the module.
  for (const fn of out.functions) {
    const ops = opsIn(fn);
    expect(ops.filter((o) => o.startsWith("closure:") || o === "callValue")).toEqual([]);
  }
  // Outer `s1` unboxed in %outer.fn0, `acc` promoted to stackCell + byRef("slot") everywhere.
  const outerTwin = named(out, "%outer.fn0")!;
  expect(outerTwin.locals.find((l) => l.id === "s1")!.boxed).toBeUndefined();
  expect(outerTwin.params.find((p) => p.localId === "acc")!.byRef).toBe("slot");
  const innerTwin = named(out, "%inner.fn0")!;
  expect(innerTwin.params.find((p) => p.localId === "acc")!.byRef).toBe("slot");
  expect(innerTwin.params.find((p) => p.localId === "s1")!.byRef).toBeUndefined();
  expect(named(out, "main")!.locals.find((l) => l.id === "acc")!.stackCell).toBe(true);
});

test("keeps owner-mutated captures byRef box when a specialized callback returns an escaping closure", () => {
  const getterTy: IrType = { kind: "func", params: [], ret: F64 };
  const makeCbTy: IrType = { kind: "func", params: [], ret: getterTy };

  const innerEscape: IrFunction = {
    name: "%innerEscape",
    captures: [{ localId: "v", name: "v", type: F64 }],
    params: [],
    locals: [{ id: "v", name: "v", type: F64, mutable: false, boxed: true }],
    returnType: F64,
    body: [{ kind: "return", value: ref("v", F64), loc }],
    loc,
  };

  const outerMake: IrFunction = {
    name: "%outerMake",
    captures: [{ localId: "v", name: "v", type: F64 }],
    params: [],
    locals: [{ id: "v", name: "v", type: F64, mutable: false, boxed: true }],
    returnType: getterTy,
    body: [{ kind: "return", value: closure("%innerEscape", ["v"], getterTy), loc }],
    loc,
  };

  const invokeMaker: IrFunction = {
    name: "invokeMaker",
    params: [{ localId: "f", name: "f", type: makeCbTy }],
    locals: [{ id: "f", name: "f", type: makeCbTy, mutable: true }],
    returnType: getterTy,
    body: [
      {
        kind: "return",
        value: { kind: "callValue", callee: ref("f", makeCbTy), args: [], type: getterTy, loc },
        loc,
      },
    ],
    loc,
  };

  const main: IrFunction = {
    name: "main",
    params: [],
    locals: [
      { id: "v", name: "v", type: F64, mutable: true, boxed: true },
      { id: "g", name: "g", type: getterTy, mutable: false },
    ],
    returnType: getterTy,
    body: [
      { kind: "varDecl", localId: "v", init: num(1), loc },
      {
        kind: "varDecl",
        localId: "g",
        init: call("invokeMaker", [closure("%outerMake", ["v"], makeCbTy)], getterTy),
        loc,
      },
      { kind: "assign", localId: "v", value: num(2), loc },
      { kind: "return", value: ref("g", getterTy), loc },
    ],
    loc,
  };

  const out = specializeDirectCallbacks(moduleOf([innerEscape, outerMake, invokeMaker, main]));
  expect(validateModule(out)).toEqual([]);

  // `invokeMaker` specializes without allocating `%outerMake`'s closure, while
  // `v` stays `byRef: "box"` so the escaped `%innerEscape` observes `v = 2`.
  const spec = named(out, "invokeMaker.fn0")!;
  expect(spec).toBeDefined();
  expect(spec.params).toHaveLength(1);
  expect(spec.params[0]!.byRef).toBe("box");
  const twin = named(out, "%outerMake.fn0")!;
  expect(twin.params[0]!.byRef).toBe("box");
  const mainV = named(out, "main")!.locals.find((l) => l.id === "v")!;
  expect(mainV.boxed).toBe(true);
  expect(mainV.stackCell).toBeUndefined();
});
