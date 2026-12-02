import { expect, test } from "vitest";
import { specializeDirectCallbacks } from "./direct-callback-specialization.js";
import { BOOL, DYN, F64, VOID, funcOf, type IrExpr, type IrFunction, type IrModule } from "./ir.js";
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

test("fails closed for escaping, capturing, rebound, this-reading, selfRef, and TDZ callbacks", () => {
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

  // 2. Capturing closure passed to HOF
  const capFn: IrFunction = {
    name: "%cap",
    captures: [{ localId: "k", name: "k", type: F64 }],
    params: [{ localId: "x", name: "x", type: F64 }],
    locals: [
      { id: "x", name: "x", type: F64, mutable: true },
      { id: "k", name: "k", type: F64, mutable: false, boxed: true },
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
      locals: [{ id: "k", name: "k", type: F64, mutable: false, boxed: true }],
      returnType: VOID,
      body: [
        { kind: "varDecl", localId: "k", init: num(5), loc },
        { kind: "exprStmt", expr: call("apply", [num(1), closure("%cap", ["k"])]), loc },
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
