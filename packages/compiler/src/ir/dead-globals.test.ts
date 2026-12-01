import { expect, test } from "vitest";
import { BYTES_U8, F64, VOID, arrayOf, type IrModule } from "./ir.js";
import { pruneUnreadPureGlobals } from "./dead-globals.js";

const LOC = { file: "test.ts", start: 0, end: 0 };
const SRC = { loc: LOC, scope: LOC };

function baseModule(readBig: boolean): IrModule {
  return {
    irVersion: 17,
    sourceFile: "test.ts",
    entry: "%main",
    globals: [
      { id: "%g.loaded", name: "loaded", type: { kind: "bool" }, mutable: true },
      {
        id: "%g.BIG",
        name: "BIG",
        type: BYTES_U8,
        mutable: false,
        source: SRC,
      },
      {
        id: "%g.LIVE",
        name: "LIVE",
        type: F64,
        mutable: false,
        source: SRC,
      },
    ],
    functions: [
      {
        name: "%init_test",
        params: [],
        locals: [],
        returnType: VOID,
        body: [
          {
            kind: "if",
            cond: { kind: "varRef", localId: "%g.loaded", type: { kind: "bool" }, loc: LOC },
            then: [{ kind: "return", value: null, loc: LOC }],
            else_: null,
            loc: LOC,
          },
          {
            kind: "assign",
            localId: "%g.loaded",
            value: { kind: "boolLit", value: true, type: { kind: "bool" }, loc: LOC },
            loc: LOC,
          },
          {
            kind: "assign",
            localId: "%g.BIG",
            value: {
              kind: "bytesNew",
              source: {
                kind: "arrayLit",
                elems: [
                  { kind: "numLit", value: 1, type: F64, loc: LOC },
                  { kind: "numLit", value: 2, type: F64, loc: LOC },
                ],
                type: arrayOf(F64),
                loc: LOC,
              },
              type: BYTES_U8,
              loc: LOC,
            },
            loc: LOC,
          },
          {
            kind: "assign",
            localId: "%g.LIVE",
            value: { kind: "numLit", value: 42, type: F64, loc: LOC },
            loc: LOC,
          },
        ],
        loc: LOC,
      },
      {
        name: "%main",
        params: [],
        locals: [],
        returnType: F64,
        body: [
          {
            kind: "exprStmt",
            expr: { kind: "call", callee: "%init_test", args: [], type: VOID, loc: LOC },
            loc: LOC,
          },
          {
            kind: "return",
            value: readBig
              ? {
                  kind: "bin",
                  op: "+",
                  left: {
                    kind: "bytesIntrinsic",
                    method: "length",
                    receiver: { kind: "varRef", localId: "%g.BIG", type: BYTES_U8, loc: LOC },
                    args: [],
                    type: F64,
                    loc: LOC,
                  },
                  right: { kind: "varRef", localId: "%g.LIVE", type: F64, loc: LOC },
                  type: F64,
                  loc: LOC,
                }
              : { kind: "varRef", localId: "%g.LIVE", type: F64, loc: LOC },
            loc: LOC,
          },
        ],
        loc: LOC,
      },
    ],
  };
}

test("pruneUnreadPureGlobals drops unread pure typed-array globals and their init assigns", () => {
  const pruned = pruneUnreadPureGlobals(baseModule(false));
  expect(pruned.globals?.map((g) => g.id)).toEqual(["%g.loaded", "%g.LIVE"]);
  const init = pruned.functions.find((f) => f.name === "%init_test")!;
  expect(JSON.stringify(init.body)).not.toContain("%g.BIG");
  expect(JSON.stringify(init.body)).toContain("%g.LIVE");
});

test("pruneUnreadPureGlobals keeps globals that are read or in library builds", () => {
  const readMod = baseModule(true);
  expect(pruneUnreadPureGlobals(readMod)).toBe(readMod);

  const libMod: IrModule = {
    ...baseModule(false),
    lib: {} as NonNullable<IrModule["lib"]>,
  };
  expect(pruneUnreadPureGlobals(libMod)).toBe(libMod);
});
