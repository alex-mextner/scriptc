import { describe, expect, test } from "vitest";
import { emitLlvmModule } from "../backend/llvm/emitter.js";
import { findBytesHeaderMutators, hasExternalBytesViewMutation } from "./bytes-header-mutators.js";
import {
  F64,
  VOID,
  type IrExpr,
  type IrFunction,
  type IrModule,
  type IrStmt,
  type IrType,
  type SrcLoc,
} from "./ir.js";

const loc: SrcLoc = { file: "test.ts", start: 0, end: 0 };
const u8s: IrType = { kind: "bytes", elem: "u8" };
const ref = (localId: string, type: IrType): IrExpr => ({ kind: "varRef", localId, type, loc });
const num = (value: number): IrExpr => ({ kind: "numLit", value, type: F64, loc });

function emptyFn(name: string, body: IrStmt[], extra?: Partial<IrFunction>): IrFunction {
  return {
    name,
    params: [],
    returnType: VOID,
    locals: [],
    body,
    loc,
    ...extra,
  };
}

describe("findBytesHeaderMutators", () => {
  test("returns empty set when module has no external view mutation and bytesHeadersMutable is unset", () => {
    const mod: IrModule = {
      irVersion: 17,
      sourceFile: loc.file,
      entry: "__main",
      functions: [
        emptyFn("__main", []),
        emptyFn("pureLoop", [{ kind: "return", value: num(1), loc }], { returnType: F64 }),
      ],
    };
    expect(hasExternalBytesViewMutation(mod)).toBe(false);
    expect([...findBytesHeaderMutators(mod)]).toEqual([]);
  });

  test("marks every function mutable when module sets bytesHeadersMutable = true", () => {
    const mod: IrModule = {
      irVersion: 17,
      sourceFile: loc.file,
      entry: "__main",
      bytesHeadersMutable: true,
      functions: [emptyFn("__main", []), emptyFn("pureLoop", [])],
    };
    expect([...findBytesHeaderMutators(mod)].sort()).toEqual(["__main", "pureLoop"]);
  });

  test("propagates updateExternalBytesView along direct, transitive, and opaque call edges only", () => {
    const updateCall: IrStmt = {
      kind: "exprStmt",
      expr: {
        kind: "intrinsic",
        name: "experimental.updateExternalBytesView",
        args: [ref("v", u8s), num(0), num(65536)],
        type: VOID,
        loc,
      },
      loc,
    };
    const mod: IrModule = {
      irVersion: 17,
      sourceFile: loc.file,
      entry: "__main",
      functions: [
        emptyFn("__main", []),
        emptyFn("directMutator", [updateCall], {
          params: [{ localId: "v", name: "v", type: u8s }],
          locals: [{ id: "v", name: "v", type: u8s, mutable: false }],
        }),
        emptyFn("transitiveMutator", [
          {
            kind: "exprStmt",
            expr: {
              kind: "call",
              callee: "directMutator",
              args: [ref("v", u8s)],
              type: VOID,
              loc,
            },
            loc,
          },
        ]),
        emptyFn("indirectCaller", [
          {
            kind: "exprStmt",
            expr: {
              kind: "callValue",
              callee: ref("cb", { kind: "func", params: [], ret: VOID }),
              args: [],
              type: VOID,
              loc,
            },
            loc,
          },
        ]),
        emptyFn("pureHelper", [{ kind: "return", value: num(42), loc }], { returnType: F64 }),
        emptyFn(
          "pureCaller",
          [
            {
              kind: "return",
              value: { kind: "call", callee: "pureHelper", args: [], type: F64, loc },
              loc,
            },
          ],
          { returnType: F64 },
        ),
      ],
    };
    expect(hasExternalBytesViewMutation(mod)).toBe(true);
    const mutators = findBytesHeaderMutators(mod);
    expect(mutators.has("directMutator")).toBe(true);
    expect(mutators.has("transitiveMutator")).toBe(true);
    expect(mutators.has("indirectCaller")).toBe(true);
    expect(mutators.has("pureHelper")).toBe(false);
    expect(mutators.has("pureCaller")).toBe(false);
    expect(mutators.has("__main")).toBe(false);
  });

  test("emits !invariant.load in pure DataView reader while suppressing it and inlining in mutator", () => {
    const dvRead = (off: IrExpr): IrExpr => ({
      kind: "bytesIntrinsic",
      method: "dvGetUint32",
      receiver: ref("dv", u8s),
      args: [off, { kind: "boolLit", value: true, type: { kind: "bool" }, loc }],
      type: F64,
      loc,
    });
    const mod: IrModule = {
      irVersion: 17,
      sourceFile: loc.file,
      entry: "__main",
      functions: [
        emptyFn("__main", []),
        emptyFn(
          "pureReader",
          [
            {
              kind: "if",
              cond: {
                kind: "bin",
                op: "<=",
                left: num(4),
                right: {
                  kind: "bytesIntrinsic",
                  method: "byteLength",
                  receiver: ref("dv", u8s),
                  args: [],
                  type: F64,
                  loc,
                },
                type: { kind: "bool" },
                loc,
              },
              then: [{ kind: "return", value: dvRead(num(0)), loc }],
              else_: null,
              loc,
            },
            { kind: "return", value: num(-1), loc },
          ],
          {
            params: [{ localId: "dv", name: "dv", type: u8s }],
            locals: [{ id: "dv", name: "dv", type: u8s, mutable: false }],
            returnType: F64,
          },
        ),
        emptyFn(
          "mutator",
          [
            {
              kind: "varDecl",
              localId: "a",
              init: { kind: "call", callee: "pureReader", args: [ref("dv", u8s)], type: F64, loc },
              loc,
            },
            {
              kind: "exprStmt",
              expr: {
                kind: "intrinsic",
                name: "experimental.updateExternalBytesView",
                args: [ref("dv", u8s), num(16), num(64)],
                type: VOID,
                loc,
              },
              loc,
            },
            {
              kind: "varDecl",
              localId: "b",
              init: { kind: "call", callee: "pureReader", args: [ref("dv", u8s)], type: F64, loc },
              loc,
            },
            {
              kind: "return",
              value: {
                kind: "bin",
                op: "+",
                left: ref("a", F64),
                right: ref("b", F64),
                type: F64,
                loc,
              },
              loc,
            },
          ],
          {
            params: [{ localId: "dv", name: "dv", type: u8s }],
            locals: [
              { id: "dv", name: "dv", type: u8s, mutable: false },
              { id: "a", name: "a", type: F64, mutable: false },
              { id: "b", name: "b", type: F64, mutable: false },
            ],
            returnType: F64,
          },
        ),
      ],
    };

    const ir = emitLlvmModule(mod, { pointerBits: 32 });
    const pureBody = /^define internal [^\n]*@sc_bf_pureReader\([^\n]*\n[\s\S]*?^\}/m.exec(ir)?.[0];
    const mutatorBody = /^define internal [^\n]*@sc_bf_mutator\([^\n]*\n[\s\S]*?^\}/m.exec(ir)?.[0];
    expect(pureBody).toBeDefined();
    expect(mutatorBody).toBeDefined();
    // Pure reader keeps !invariant.load and eliminates the bounds-check slow path.
    expect(pureBody).toContain("!invariant.load");
    expect(pureBody).not.toContain("bytes.number.slow");
    // Mutator drops !invariant.load and marks calls to pureReader noinline.
    expect(mutatorBody).not.toContain("!invariant.load");
    expect(mutatorBody).toMatch(/call double @sc_bf_pureReader\([^)]*\) noinline/);
  });
});
