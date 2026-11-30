import { expect, test } from "vitest";
import { boolLit, countedFor, numLit } from "../../ir/build.js";
import {
  BOOL,
  F64,
  VOID,
  arrayOf,
  type IrExpr,
  type IrLocal,
  type IrModule,
  type IrStmt,
} from "../../ir/ir.js";
import { emitLlvmModule } from "./emitter.js";
import { appendingLoopLength, findAppendedArrayLiterals } from "./appended-array-literals.js";

const loc = { file: "appended-array-literals.ts", start: 0, end: 0 };
const nums = arrayOf(F64);
const empty = (): IrExpr => ({ kind: "arrayLit", elems: [], type: nums, loc });
const ref = (localId: string): IrExpr => ({ kind: "varRef", localId, type: nums, loc });
const push = (receiver: IrExpr, value = 1): IrStmt => ({
  kind: "exprStmt",
  expr: {
    kind: "arrIntrinsic",
    method: "push",
    receiver,
    args: [{ kind: "numLit", value, type: F64, loc }],
    type: F64,
    loc,
  },
  loc,
});

function module(body: IrStmt[], locals: string[]): IrModule {
  return {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "__main",
    functions: [
      { name: "__main", params: [], returnType: VOID, locals: [], body: [], loc },
      {
        name: "fill",
        params: [],
        returnType: VOID,
        locals: locals.map((id) => ({ id, name: id, type: nums, mutable: true })),
        body,
        loc,
      },
    ],
  };
}

test("only empty literals stored where the module appends construct small", () => {
  const pushed = empty(),
    reassigned = empty(),
    idle = empty(),
    returned = empty();
  const body: IrStmt[] = [
    { kind: "varDecl", localId: "xs", init: pushed, loc },
    { kind: "varDecl", localId: "ys", init: idle, loc },
    push(ref("xs")),
    { kind: "assign", localId: "xs", value: reassigned, loc },
    { kind: "exprStmt", expr: returned, loc },
  ];
  const found = findAppendedArrayLiterals(module(body, ["xs", "ys"]));
  expect(found.has(pushed)).toBe(true);
  expect(found.has(reassigned)).toBe(true);
  expect(found.has(idle)).toBe(false);
  expect(found.has(returned)).toBe(false);

  // Only `fill` builds arrays. They may hold int32 slots (element kind 7),
  // which does not change the choice of constructor.
  const llvm = emitLlvmModule(module(body, ["xs", "ys"]));
  expect(llvm.match(/call ptr @scr_arr_new_small\(i32 [07]\)/g)).toHaveLength(2);
  expect(llvm.match(/call ptr @scr_arr_new\(i32 [07], i64 0\)/g)).toHaveLength(2);
});

test("a binding with the same id in another function does not count", () => {
  const literal = empty();
  const mod = module([{ kind: "varDecl", localId: "xs", init: literal, loc }], ["xs"]);
  mod.functions.push({
    name: "other",
    params: [],
    returnType: VOID,
    locals: [{ id: "xs", name: "xs", type: nums, mutable: true }],
    body: [{ kind: "varDecl", localId: "xs", init: empty(), loc }, push(ref("xs"))],
    loc,
  });
  expect(findAppendedArrayLiterals(mod).has(literal)).toBe(false);
});

test("a field appended through a binding read from it counts", () => {
  const cls = { kind: "class", className: "Heap" } as unknown as IrExpr["type"];
  const self: IrExpr = { kind: "varRef", localId: "this", type: cls, loc };
  const init = empty();
  const read: IrExpr = {
    kind: "fieldGet",
    obj: self,
    className: "Heap",
    field: "d",
    type: nums,
    loc,
  };
  const mod = module(
    [
      { kind: "fieldSet", obj: self, className: "Heap", field: "d", value: init, loc },
      { kind: "varDecl", localId: "d", init: read, loc },
      push(ref("d")),
    ],
    ["this", "d"],
  );
  expect(findAppendedArrayLiterals(mod).has(init)).toBe(true);
});

const counter: IrLocal = { id: "i.0", name: "i", type: F64, mutable: true };
const loopLocals = new Map<string, IrLocal>([["i.0", counter]]);
const arrayLength = (receiver: IrExpr): IrExpr => ({
  kind: "arrIntrinsic",
  method: "length",
  receiver,
  args: [],
  type: F64,
  loc,
});
/** `const xs = []` then `for (let i = 0; i < bound; i++) { ...body }`. */
const filled = (body: IrStmt[], bound: IrExpr = arrayLength(ref("src"))): IrStmt[] => [
  { kind: "varDecl", localId: "xs", init: empty(), loc },
  countedFor(loc, bound, () => body),
];
const loopOf = (stmts: IrStmt[]): IrStmt & { kind: "for" } => stmts[1] as IrStmt & { kind: "for" };

test("a counted loop that appends once per iteration sizes its empty literal", () => {
  const plain = filled([push(ref("xs"))]);
  const found = appendingLoopLength(plain, 0, loopLocals);
  expect(found?.literal).toBe((plain[0] as IrStmt & { kind: "varDecl" }).init);
  expect(found?.length).toBe((loopOf(plain).cond as IrExpr & { kind: "bin" }).right);
  expect(found?.hint).toBeNull();

  // `i = (i + 1) | 0` counts as `i++` does.
  const wrapping = filled([push(ref("xs"))]);
  const index: IrExpr = { kind: "varRef", localId: "i.0", type: F64, loc };
  const sum: IrExpr = { kind: "bin", op: "+", left: index, right: numLit(1, loc), type: F64, loc };
  loopOf(wrapping).update = {
    kind: "assign",
    localId: "i.0",
    value: { kind: "bin", op: "|", left: sum, right: numLit(0, loc), type: F64, loc },
    loc,
  };
  // A break that a nested loop owns leaves the outer iteration whole, and a
  // return leaves the function.
  const nested = filled([
    { kind: "while", cond: boolLit(true, loc), body: [{ kind: "break", loc }], loc },
    {
      kind: "if",
      cond: boolLit(false, loc),
      then: [{ kind: "return", value: null, loc }],
      else_: null,
      loc,
    },
    push(ref("xs")),
  ]);
  // A length held in a local folds into the construction.
  const local = filled([push(ref("xs"))], { kind: "varRef", localId: "n", type: F64, loc });
  for (const stmts of [wrapping, nested, local])
    expect(appendingLoopLength(stmts, 0, loopLocals)).not.toBeNull();
});

test("loops that may skip, repeat or observe the append keep ordinary growth", () => {
  const xsLength = (): IrStmt => ({ kind: "exprStmt", expr: arrayLength(ref("xs")), loc });
  const fromOne = filled([push(ref("xs"))]);
  loopOf(fromOne).init = { kind: "varDecl", localId: "i.0", init: numLit(1, loc), loc };
  const inclusive = filled([push(ref("xs"))]);
  const cond = loopOf(inclusive).cond as IrExpr & { kind: "bin" };
  loopOf(inclusive).cond = { ...cond, op: "<=", type: BOOL };
  const [decl, loop] = filled([push(ref("xs"))]);
  const cases: IrStmt[][] = [
    filled([{ kind: "if", cond: boolLit(true, loc), then: [push(ref("xs"))], else_: null, loc }]),
    filled([
      { kind: "if", cond: boolLit(true, loc), then: [{ kind: "continue", loc }], else_: null, loc },
      push(ref("xs")),
    ]),
    filled([push(ref("xs")), { kind: "break", loc }]),
    filled([
      push(ref("xs")),
      {
        kind: "while",
        cond: boolLit(true, loc),
        body: [{ kind: "break", label: "outer", loc }],
        loc,
      },
    ]),
    filled([push(ref("xs")), push(ref("xs"))]),
    filled([push(ref("xs")), xsLength()]),
    filled([push(ref("xs"))], arrayLength(ref("xs"))),
    filled([push(ref("xs"))], { kind: "varRef", localId: "i.0", type: F64, loc }),
    fromOne,
    inclusive,
    [decl!, xsLength(), loop!],
  ];
  for (const stmts of cases) expect(appendingLoopLength(stmts, 0, loopLocals)).toBeNull();
});

test("the sized construction is emitted only for the matched loop", () => {
  // Fractions keep the array off the int32 constructor, which takes no
  // capacity.
  const sized = module(filled([push(ref("xs"), 0.5)]), ["xs", "src"]);
  sized.functions[1]!.locals.push(counter);
  expect(emitLlvmModule(sized)).toContain("arr.cap.sized");
  const skipped = module(
    filled([
      { kind: "if", cond: boolLit(true, loc), then: [push(ref("xs"), 0.5)], else_: null, loc },
    ]),
    ["xs", "src"],
  );
  skipped.functions[1]!.locals.push(counter);
  expect(emitLlvmModule(skipped)).not.toContain("arr.cap.sized");
});