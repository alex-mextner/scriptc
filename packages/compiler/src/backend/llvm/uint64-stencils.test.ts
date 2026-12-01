import { execFileSync } from "node:child_process";
import { mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { expect, test } from "vitest";
import { compile } from "../../index.js";
import { inferExactUInt64Locals } from "../../ir/uint64-trees.js";
import {
  BIGINT_T,
  BOOL,
  F64,
  STRING,
  VOID,
  bytesOf,
  type IrExpr,
  type IrFunction,
  type IrModule,
  type IrStmt,
} from "../../ir/ir.js";
import { analyzeIntegerRanges } from "../../ir/integer-ranges.js";
import { validateModule } from "../../ir/validate.js";
import { findBytesBounds } from "./bytes-bounds.js";
import { emitLlvmModule } from "./emitter.js";
import { boundedNode, computeMayThrow } from "../may-throw.js";

const loc = { file: "uint64-stencils.ts", start: 0, end: 0 };
const num = (value: number): IrExpr => ({ kind: "numLit", value, type: F64, loc });
const bool = (value: boolean): IrExpr => ({ kind: "boolLit", value, type: BOOL, loc });
const str = (value: string): IrExpr => ({ kind: "strLit", value, type: STRING, loc });
const ref = (localId: string, type: IrExpr["type"] = F64): IrExpr => ({
  kind: "varRef",
  localId,
  type,
  loc,
});
const bigLit = (value: string): IrExpr => ({
  kind: "libCall",
  fn: "bigint.parse",
  args: [str(value)],
  type: BIGINT_T,
  loc,
});
const bin = (
  op: Extract<IrExpr, { kind: "bin" }>["op"],
  left: IrExpr,
  right: IrExpr,
  type: IrExpr["type"] = F64,
): IrExpr => ({
  kind: "bin",
  op,
  left,
  right,
  type,
  loc,
});

test("UInt64 locals, params, returns, arithmetic and Number() lower to unboxed i64", () => {
  const sumKernel: IrFunction = {
    name: "u64Kernel",
    params: [
      { localId: "init", name: "init", type: BIGINT_T },
      { localId: "x", name: "x", type: F64 },
    ],
    locals: [
      { id: "init", name: "init", type: BIGINT_T, mutable: false },
      { id: "x", name: "x", type: F64, mutable: false },
      { id: "acc", name: "acc", type: BIGINT_T, mutable: true },
    ],
    returnType: BIGINT_T,
    body: [
      {
        kind: "varDecl",
        localId: "acc",
        init: {
          kind: "libCall",
          fn: "bigint.add",
          args: [
            ref("init", BIGINT_T),
            {
              kind: "libCall",
              fn: "bigint.mul",
              args: [
                {
                  kind: "libCall",
                  fn: "bigint.fromF64",
                  args: [bin(">>>", ref("x"), num(0))],
                  type: BIGINT_T,
                  loc,
                },
                bigLit("3"),
              ],
              type: BIGINT_T,
              loc,
            },
          ],
          type: BIGINT_T,
          loc,
        },
        loc,
      },
      { kind: "return", value: ref("acc", BIGINT_T), loc },
    ],
    loc,
  };
  const caller: IrFunction = {
    name: "main",
    params: [],
    locals: [
      { id: "r", name: "r", type: BIGINT_T, mutable: false },
      { id: "boxed", name: "boxed", type: BIGINT_T, mutable: false },
      { id: "d", name: "d", type: F64, mutable: false },
      { id: "isNeg", name: "isNeg", type: BOOL, mutable: false },
    ],
    returnType: VOID,
    body: [
      {
        kind: "varDecl",
        localId: "r",
        init: {
          kind: "call",
          callee: "u64Kernel",
          args: [bigLit("7"), num(5)],
          type: BIGINT_T,
          loc,
        },
        loc,
      },
      {
        kind: "varDecl",
        localId: "d",
        init: {
          kind: "libCall",
          fn: "bigint.toF64",
          args: [ref("r", BIGINT_T)],
          type: F64,
          loc,
        },
        loc,
      },
      {
        kind: "varDecl",
        localId: "isNeg",
        init: {
          kind: "libCall",
          fn: "bigint.eq",
          args: [
            ref("r", BIGINT_T),
            {
              kind: "libCall",
              fn: "bigint.neg",
              args: [bigLit("1")],
              type: BIGINT_T,
              loc,
            },
          ],
          type: BOOL,
          loc,
        },
        loc,
      },
      // Crossing into plain boxed `bigint` local boxes once via @scr_bigint_from_mag64.
      { kind: "varDecl", localId: "boxed", init: ref("r", BIGINT_T), loc },
      { kind: "return", value: null, loc },
    ],
    loc,
  };
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "main",
    functions: [caller, sumKernel],
    contracts: {
      uint64Params: ["u64Kernel\0init"],
      uint64Returns: ["u64Kernel"],
      uint64Locals: ["u64Kernel\0acc", "main\0r"],
    },
  };
  expect(validateModule(mod)).toEqual([]);
  const ll = emitLlvmModule(mod);
  expect(ll).toMatch(/define internal i64 @sc_b?f_u64Kernel\.i32\(i64 %/);
  const kernelStart = ll.search(/define internal i64 @sc_b?f_u64Kernel\.i32/);
  const kernelIr = ll.slice(kernelStart, ll.indexOf("\n}\n", kernelStart));
  expect(kernelIr).toContain("zext i32 ");
  expect(kernelIr).toContain("mul i64 ");
  expect(kernelIr).toContain("add i64 ");
  expect(kernelIr).not.toContain("@scr_bigint_");
  expect(ll).toContain("uitofp i64 ");
  expect(ll).toContain("call ptr @scr_bigint_from_mag64(i64 ");
  expect(ll).not.toContain("@scr_bigint_eq");
});

test("UInt64 DataView getBigUint64 lowers to direct load i64 (+ bswap for big-endian)", () => {
  const fn: IrFunction = {
    name: "read64",
    params: [{ localId: "dv", name: "dv", type: bytesOf("u8") }],
    locals: [
      { id: "dv", name: "dv", type: bytesOf("u8"), mutable: false },
      { id: "le", name: "le", type: BIGINT_T, mutable: false },
      { id: "be", name: "be", type: BIGINT_T, mutable: false },
    ],
    returnType: BIGINT_T,
    body: [
      {
        kind: "varDecl",
        localId: "le",
        init: {
          kind: "libCall",
          fn: "bigint.dataViewGet",
          args: [ref("dv", bytesOf("u8")), num(0), bool(false), bool(true)],
          type: BIGINT_T,
          loc,
        },
        loc,
      },
      {
        kind: "varDecl",
        localId: "be",
        init: {
          kind: "libCall",
          fn: "bigint.dataViewGet",
          args: [ref("dv", bytesOf("u8")), num(8), bool(false), bool(false)],
          type: BIGINT_T,
          loc,
        },
        loc,
      },
      {
        kind: "return",
        value: {
          kind: "libCall",
          fn: "bigint.xor",
          args: [ref("le", BIGINT_T), ref("be", BIGINT_T)],
          type: BIGINT_T,
          loc,
        },
        loc,
      },
    ],
    loc,
  };
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "read64",
    functions: [fn],
    contracts: {
      uint64Returns: ["read64"],
      uint64Locals: ["read64\0le", "read64\0be"],
    },
  };
  expect(validateModule(mod)).toEqual([]);
  const ll = emitLlvmModule(mod);
  expect(ll).toContain("load i64, ptr ");
  expect(ll).toContain("call i64 @llvm.bswap.i64(i64 ");
  expect(ll).toContain("xor i64 ");
});

test("binary search while (lo < hi) keeps lo, hi, mid in exact int32 ranges and LLVM i32 slots", () => {
  const midExpr = bin(
    "|",
    bin("+", ref("lo"), bin(">>>", bin("-", ref("hi"), ref("lo")), num(1))),
    num(0),
  );
  const midUse = ref("mid");
  const loUse = ref("lo");
  const hiUse = ref("hi");
  const fn: IrFunction = {
    name: "lowerBound",
    params: [{ localId: "n", name: "n", type: F64 }],
    locals: [
      { id: "n", name: "n", type: F64, mutable: false },
      { id: "lo", name: "lo", type: F64, mutable: true },
      { id: "hi", name: "hi", type: F64, mutable: true },
      { id: "mid", name: "mid", type: F64, mutable: true },
    ],
    returnType: F64,
    body: [
      { kind: "varDecl", localId: "lo", init: num(0), loc },
      { kind: "varDecl", localId: "hi", init: bin("|", ref("n"), num(0)), loc },
      {
        kind: "while",
        cond: bin("<", loUse, hiUse, BOOL),
        body: [
          { kind: "varDecl", localId: "mid", init: midExpr, loc },
          {
            kind: "if",
            cond: bin("<", midUse, num(100), BOOL),
            then: [{ kind: "assign", localId: "lo", value: bin("+", ref("mid"), num(1)), loc }],
            else_: [{ kind: "assign", localId: "hi", value: ref("mid"), loc }],
            loc,
          },
        ],
        loc,
      },
      { kind: "return", value: ref("lo"), loc },
    ],
    loc,
  };
  const ranges = analyzeIntegerRanges(fn);
  expect(ranges.get(loUse)).toEqual({ min: 0, max: 2147483647 });
  expect(ranges.get(hiUse)).toEqual({ min: -2147483648, max: 2147483647 });
  expect(ranges.get(midUse)).toEqual({ min: -2147483648, max: 2147483647 });
  const ll = emitLlvmModule({
    irVersion: 17,
    sourceFile: loc.file,
    entry: "lowerBound",
    functions: [fn],
  });
  expect(ll).toContain("%sc_l_lo = alloca i32");
  expect(ll).toContain("%sc_l_hi = alloca i32");
  expect(ll).toContain("%sc_l_mid = alloca i32");
  const loopIr = ll.slice(ll.indexOf("loop.c4:"));
  expect(loopIr).not.toContain("uint32.coerce");
  expect(loopIr).not.toContain("fptosi");
  expect(loopIr).not.toContain("fadd double");
  expect(loopIr).not.toContain("fsub double");
});

test("comptimeHoleU32 emits ARM64 movz/movk inline asm and --keep-exports emits global symbol without main", () => {
  const stencilFn: IrFunction = {
    name: "stencilAdd",
    params: [{ localId: "x", name: "x", type: F64 }],
    locals: [
      { id: "x", name: "x", type: F64, mutable: false },
      { id: "hole", name: "hole", type: F64, mutable: false },
    ],
    returnType: F64,
    body: [
      {
        kind: "varDecl",
        localId: "hole",
        init: {
          kind: "intrinsic",
          name: "experimental.comptimeHoleU32",
          args: [num(0xbeef), num(0xcafe)],
          type: F64,
          loc,
        },
        loc,
      },
      { kind: "return", value: bin("|", bin("+", ref("x"), ref("hole")), num(0)), loc },
    ],
    loc,
  };
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "stencilAdd",
    functions: [stencilFn],
    exportedFunctions: ["stencilAdd"],
    contracts: {
      int32Params: ["stencilAdd\0x"],
      int32Returns: ["stencilAdd"],
    },
  };
  expect(validateModule(mod)).toEqual([]);
  const arm64Ll = emitLlvmModule(mod, {
    targetTriple: "arm64-apple-darwin",
    keepExports: true,
    omitMain: true,
  });
  expect(arm64Ll).toContain(
    'call i32 asm "movz ${0:w}, #0xBEEF\\0A\\09movk ${0:w}, #0xCAFE, lsl #16", "=r"()',
  );
  expect(arm64Ll).toMatch(/define i32 @stencilAdd\(i32 %a0\)/);
  expect(arm64Ll).not.toMatch(/define i32 @main\(/);

  const x64Ll = emitLlvmModule(mod, {
    targetTriple: "x86_64-unknown-linux-gnu",
    keepExports: true,
    omitMain: true,
  });
  expect(x64Ll).not.toContain('asm "movz');
  // 0xCAFEBEEF stored into i32 slot as signed i32 (-889274641)
  expect(x64Ll).toContain("store i32 -889274641, ptr %sc_l_hole");
});

test("findBytesBounds elides bounds checks on arr[idx & mask] when mask === arr.length - 1 and arr is non-empty", () => {
  const u32 = bytesOf("u32");
  const lenExpr: IrExpr = {
    kind: "bytesIntrinsic",
    method: "length",
    receiver: ref("slots", u32),
    args: [],
    type: F64,
    loc,
  };
  const readExpr: IrExpr = {
    kind: "bytesIntrinsic",
    method: "get",
    receiver: ref("slots", u32),
    args: [bin("&", ref("idx"), ref("mask"))],
    type: F64,
    loc,
  };
  const fn: IrFunction = {
    name: "probe",
    params: [
      { localId: "slots", name: "slots", type: u32 },
      { localId: "idx", name: "idx", type: F64 },
    ],
    locals: [
      { id: "slots", name: "slots", type: u32, mutable: false },
      { id: "idx", name: "idx", type: F64, mutable: false },
      { id: "mask", name: "mask", type: F64, mutable: false },
    ],
    returnType: F64,
    body: [
      {
        kind: "if",
        cond: bin("===", lenExpr, num(0), BOOL),
        then: [{ kind: "return", value: num(-1), loc }],
        else_: [],
        loc,
      },
      {
        kind: "varDecl",
        localId: "mask",
        init: bin("|", bin("-", lenExpr, num(1)), num(0)),
        loc,
      },
      { kind: "return", value: readExpr, loc },
    ] as IrStmt[],
    loc,
  };
  const ranges = analyzeIntegerRanges(fn);
  const proved = findBytesBounds(fn, ranges);
  expect(proved.has(readExpr)).toBe(true);
});

test("CheckFree elides random-index TypedArray/DataView bounds checks and hoists ScrBytes data_ptr", () => {
  const u32 = bytesOf("u32");
  const u8 = bytesOf("u8");
  const fn: IrFunction = {
    name: "randomLookup",
    params: [
      { localId: "table", name: "table", type: u32 },
      { localId: "dv", name: "dv", type: u8 },
      { localId: "idx", name: "idx", type: F64 },
    ],
    locals: [
      { id: "table", name: "table", type: u32, mutable: false },
      { id: "dv", name: "dv", type: u8, mutable: false },
      { id: "idx", name: "idx", type: F64, mutable: false },
      { id: "v", name: "v", type: BIGINT_T, mutable: false },
    ],
    returnType: BIGINT_T,
    body: [
      {
        kind: "varDecl",
        localId: "v",
        init: {
          kind: "libCall",
          fn: "bigint.dataViewGet",
          args: [ref("dv", u8), ref("idx"), bool(false), bool(true)],
          type: BIGINT_T,
          loc,
        },
        loc,
      },
      {
        kind: "exprStmt",
        expr: {
          kind: "libCall",
          fn: "bigint.dataViewSet",
          args: [ref("dv", u8), ref("idx"), ref("v", BIGINT_T), bool(true)],
          type: VOID,
          loc,
        },
        loc,
      },
      {
        kind: "return",
        value: {
          kind: "libCall",
          fn: "bigint.add",
          args: [
            ref("v", BIGINT_T),
            {
              kind: "libCall",
              fn: "bigint.fromF64",
              args: [
                {
                  kind: "bytesIntrinsic",
                  method: "get",
                  receiver: ref("table", u32),
                  args: [ref("idx")],
                  type: F64,
                  invalidNaN: true,
                  loc,
                },
              ],
              type: BIGINT_T,
              loc,
            },
          ],
          type: BIGINT_T,
          loc,
        },
        loc,
      },
    ],
    loc,
  };
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "randomLookup",
    functions: [fn],
    contracts: {
      checkFree: ["randomLookup"],
      int32Params: ["randomLookup\0idx"],
      uint64Returns: ["randomLookup"],
      uint64Locals: ["randomLookup\0v"],
    },
  };
  expect(validateModule(mod)).toEqual([]);
  const ll = emitLlvmModule(mod);
  expect(ll).toContain("load i64, ptr ");
  expect(ll).toContain("store i64 ");
  expect(ll).toContain("load i32, ptr ");
  expect(ll).not.toContain("bytes.index.invalid");
  expect(ll).not.toContain("bytes.read.invalid");
  expect(ll).not.toContain("u64.read.slow");
  expect(ll).not.toContain("u64.write.slow");
  expect(ll).not.toContain("@scr_bigint_dataview_");
  // CheckFree + NoThrow composition: DataView/TypedArray bounds throws are elided,
  // so computeMayThrow proves the function non-throwing and emits no @scr_exc_active.
  const mt = computeMayThrow(mod);
  expect(mt.fns.has("randomLookup")).toBe(false);
  expect(ll).not.toContain("@scr_exc_active");
});

test("hardware bit intrinsics popcnt32, ctz32, popcnt64, ctz64 lower to LLVM ctpop/cttz", () => {
  const fn: IrFunction = {
    name: "bitOps",
    params: [
      { localId: "a", name: "a", type: F64 },
      { localId: "b", name: "b", type: BIGINT_T },
    ],
    locals: [
      { id: "a", name: "a", type: F64, mutable: false },
      { id: "b", name: "b", type: BIGINT_T, mutable: false },
    ],
    returnType: F64,
    body: [
      {
        kind: "return",
        value: bin(
          "+",
          bin(
            "+",
            { kind: "intrinsic", name: "experimental.popcnt32", args: [ref("a")], type: F64, loc },
            { kind: "intrinsic", name: "experimental.ctz32", args: [ref("a")], type: F64, loc },
          ),
          bin(
            "+",
            {
              kind: "intrinsic",
              name: "experimental.popcnt64",
              args: [ref("b", BIGINT_T)],
              type: F64,
              loc,
            },
            {
              kind: "intrinsic",
              name: "experimental.ctz64",
              args: [ref("b", BIGINT_T)],
              type: F64,
              loc,
            },
          ),
        ),
        loc,
      },
    ],
    loc,
  };
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "bitOps",
    functions: [fn],
    contracts: {
      int32Params: ["bitOps\0a"],
      uint64Params: ["bitOps\0b"],
    },
  };
  expect(validateModule(mod)).toEqual([]);
  const ll = emitLlvmModule(mod);
  const bodyStart = ll.search(/define internal i32 @sc_b?f_bitOps\.i32/);
  const bodyIr = ll.slice(bodyStart, ll.indexOf("\n}\n", bodyStart));
  expect(bodyIr).toContain("call i32 @llvm.ctpop.i32(i32 ");
  expect(bodyIr).toContain("call i32 @llvm.cttz.i32(i32 ");
  expect(bodyIr).toContain("call i64 @llvm.ctpop.i64(i64 ");
  expect(bodyIr).toContain("call i64 @llvm.cttz.i64(i64 ");
  expect(bodyIr).not.toContain("@scr_bigint_");
});

test("CheckFree + NoThrow UInt64 with DataView get/setBigUint64, bigint literals, and shl/shr is non-throwing with zero _scr_exc_active", () => {
  const u8 = bytesOf("u8");
  const fn: IrFunction = {
    name: "u64ShiftRw",
    params: [
      { localId: "dv", name: "dv", type: u8 },
      { localId: "off", name: "off", type: F64 },
    ],
    locals: [
      { id: "dv", name: "dv", type: u8, mutable: false },
      { id: "off", name: "off", type: F64, mutable: false },
      { id: "w", name: "w", type: BIGINT_T, mutable: false },
      { id: "shifted", name: "shifted", type: BIGINT_T, mutable: false },
    ],
    returnType: BIGINT_T,
    body: [
      {
        kind: "varDecl",
        localId: "w",
        init: {
          kind: "libCall",
          fn: "bigint.dataViewGet",
          args: [ref("dv", u8), ref("off"), bool(false), bool(true)],
          type: BIGINT_T,
          loc,
        },
        loc,
      },
      {
        kind: "varDecl",
        localId: "shifted",
        init: {
          kind: "libCall",
          fn: "bigint.or",
          args: [
            {
              kind: "libCall",
              fn: "bigint.shl",
              args: [ref("w", BIGINT_T), bigLit("32")],
              type: BIGINT_T,
              loc,
            },
            {
              kind: "libCall",
              fn: "bigint.shr",
              args: [ref("w", BIGINT_T), bigLit("32")],
              type: BIGINT_T,
              loc,
            },
          ],
          type: BIGINT_T,
          loc,
        },
        loc,
      },
      {
        kind: "exprStmt",
        expr: {
          kind: "libCall",
          fn: "bigint.dataViewSet",
          args: [ref("dv", u8), ref("off"), ref("shifted", BIGINT_T), bool(true)],
          type: VOID,
          loc,
        },
        loc,
      },
      { kind: "return", value: ref("shifted", BIGINT_T), loc },
    ],
    loc,
  };
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "u64ShiftRw",
    functions: [fn],
    exportedFunctions: ["u64ShiftRw"],
    contracts: {
      checkFree: ["u64ShiftRw"],
      noThrow: ["u64ShiftRw"],
      int32Params: ["u64ShiftRw\0off"],
      uint64Returns: ["u64ShiftRw"],
      uint64Locals: ["u64ShiftRw\0w", "u64ShiftRw\0shifted"],
    },
  };
  expect(validateModule(mod)).toEqual([]);
  const mt = computeMayThrow(mod);
  expect(mt.fns.has("u64ShiftRw")).toBe(false);
  const ll = emitLlvmModule(mod, { keepExports: true, omitMain: true });
  const bodyStart = ll.search(/define internal i64 @sc_b?f_u64ShiftRw\.i32/);
  const bodyIr = ll.slice(bodyStart, ll.indexOf("\n}\n", bodyStart));
  expect(bodyIr).toContain("load i64, ptr ");
  expect(bodyIr).toContain("shl i64 ");
  expect(bodyIr).toContain("lshr i64 ");
  expect(bodyIr).toContain("store i64 ");
  expect(bodyIr).not.toContain("@scr_bigint_");
  expect(ll).not.toContain("@scr_exc_active");
  expect(ll).toMatch(/define i64 @u64ShiftRw\(ptr %a0, i32 %a1\)/);
});

test("USDT probeEnabled & probeFire emit Mach-O __dtrace_*, Linux .note.stapsdt, and WASM32 zero-cost no-op inside CheckFree+NoThrow", () => {
  const fn: IrFunction = {
    name: "settleOp",
    params: [
      { localId: "id", name: "id", type: F64 },
      { localId: "val", name: "val", type: BIGINT_T },
    ],
    locals: [
      { id: "id", name: "id", type: F64, mutable: false },
      { id: "val", name: "val", type: BIGINT_T, mutable: false },
    ],
    returnType: BIGINT_T,
    body: [
      {
        kind: "if",
        cond: bin(
          "!==",
          {
            kind: "intrinsic",
            name: "experimental.probeEnabled",
            args: [str("app"), str("op_settle")],
            type: F64,
            loc,
          },
          num(0),
          BOOL,
        ),
        then: [
          {
            kind: "exprStmt",
            expr: {
              kind: "intrinsic",
              name: "experimental.probeFire",
              args: [str("app"), str("op_settle"), ref("id"), ref("val", BIGINT_T)],
              type: VOID,
              loc,
            },
            loc,
          },
        ],
        else_: [],
        loc,
      },
      { kind: "return", value: ref("val", BIGINT_T), loc },
    ],
    loc,
  };
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "settleOp",
    functions: [fn],
    exportedFunctions: ["settleOp"],
    contracts: {
      checkFree: ["settleOp"],
      noThrow: ["settleOp"],
      int32Params: ["settleOp\0id"],
      uint64Params: ["settleOp\0val"],
      uint64Returns: ["settleOp"],
    },
  };
  expect(validateModule(mod)).toEqual([]);
  expect(computeMayThrow(mod).fns.has("settleOp")).toBe(false);
  // A probe site runs no script code, so it puts no reentry edge on its
  // function: a NoThrow site called from a class method keeps no stack check.
  for (const name of ["experimental.probeEnabled", "experimental.probeFire"] as const) {
    expect(
      boundedNode({
        kind: "intrinsic",
        name,
        args: [str("app"), str("op_settle")],
        type: name === "experimental.probeFire" ? VOID : F64,
        loc,
      }),
    ).toBe(true);
  }

  const darwinLl = emitLlvmModule(mod, {
    targetTriple: "arm64-apple-darwin",
    keepExports: true,
    omitMain: true,
  });
  expect(darwinLl).toContain('call i32 @"__dtrace_isenabled$app$op_settle$v1"()');
  expect(darwinLl).toContain(
    'call void @"__dtrace_probe$app$op_settle$v1$696e74$75696e7436345f74"(i32 ',
  );
  expect(darwinLl).toContain(".reference ___dtrace_typedefs$$app$$v2");
  expect(darwinLl).toContain(
    ".reference ___dtrace_stability$$app$$v1$$1_1_0_1_1_0_1_1_0_1_1_0_1_1_0",
  );
  expect(darwinLl).not.toContain("@scr_exc_active");

  const linuxLl = emitLlvmModule(mod, {
    targetTriple: "x86_64-unknown-linux-gnu",
    keepExports: true,
    omitMain: true,
  });
  expect(linuxLl).toContain(
    '@__usdt_sema_app_op_settle = internal global i16 0, section ".probes"',
  );
  expect(linuxLl).toContain(".pushsection .note.stapsdt");
  expect(linuxLl).not.toContain("__dtrace_");

  const wasmLl = emitLlvmModule(mod, {
    targetTriple: "wasm32-unknown-wasi",
    wasi: true,
    keepExports: true,
    omitMain: true,
  });
  expect(wasmLl).not.toContain("__dtrace_");
  expect(wasmLl).not.toContain(".note.stapsdt");
  expect(wasmLl).not.toContain("__usdt_sema_");
});

test("a probeFire D prototype carries exact uint8_t/uint32_t/uint64_t/char* wire types to Mach-O symbols and SystemTap notes", () => {
  const fire = (name: string, args: IrExpr[]): IrStmt => ({
    kind: "exprStmt",
    expr: {
      kind: "intrinsic",
      name: "experimental.probeFire",
      args: [str("app"), str(name), ...args],
      type: VOID,
      loc,
    },
    loc,
  });
  const fn: IrFunction = {
    name: "fireTyped",
    params: [
      { localId: "id", name: "id", type: F64 },
      { localId: "val", name: "val", type: BIGINT_T },
      { localId: "text", name: "text", type: bytesOf("u8") },
    ],
    locals: [
      { id: "id", name: "id", type: F64, mutable: false },
      { id: "val", name: "val", type: BIGINT_T, mutable: false },
      { id: "text", name: "text", type: bytesOf("u8"), mutable: false },
    ],
    returnType: VOID,
    body: [
      fire("egress__stream__terminal(uint32_t, uint8_t)", [ref("id"), ref("id")]),
      fire("ingress__pending__full(uint32_t, uint64_t, uint64_t)", [
        ref("id"),
        ref("id"),
        ref("val", BIGINT_T),
      ]),
      fire("recover__realm__cross(char*)", [str("decide")]),
      fire("js__profile(uint64_t, uint64_t, char*, uint64_t)", [
        ref("id"),
        ref("id"),
        ref("text", bytesOf("u8")),
        ref("val", BIGINT_T),
      ]),
      { kind: "return", value: null, loc },
    ],
    loc,
  };
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "fireTyped",
    functions: [fn],
    exportedFunctions: ["fireTyped"],
    contracts: { int32Params: ["fireTyped\0id"], uint64Params: ["fireTyped\0val"] },
  };
  expect(validateModule(mod)).toEqual([]);

  const hex = (text: string): string => Buffer.from(text, "utf8").toString("hex");
  const darwinLl = emitLlvmModule(mod, {
    targetTriple: "arm64-apple-darwin",
    keepExports: true,
    omitMain: true,
  });
  expect(darwinLl).toContain(
    `@"__dtrace_probe$app$egress__stream__terminal$v1$${hex("uint32_t")}$${hex("uint8_t")}"(i64 `,
  );
  expect(darwinLl).toContain(
    `@"__dtrace_probe$app$ingress__pending__full$v1$${hex("uint32_t")}$${hex("uint64_t")}$${hex("uint64_t")}"(i64 `,
  );
  expect(darwinLl).toContain(
    `@"__dtrace_probe$app$recover__realm__cross$v1$${hex("char *")}"(ptr @`,
  );
  expect(darwinLl).toContain(
    `@"__dtrace_probe$app$js__profile$v1$${hex("uint64_t")}$${hex("uint64_t")}$${hex("char *")}$${hex("uint64_t")}"(i64 `,
  );

  const linuxLl = emitLlvmModule(mod, {
    targetTriple: "x86_64-unknown-linux-gnu",
    keepExports: true,
    omitMain: true,
  });
  expect(linuxLl).toContain(".asciz \\22egress-stream-terminal\\22");
  expect(linuxLl).toContain(".asciz \\224@$0 1@$1\\22");
  expect(linuxLl).toContain(".asciz \\224@$0 8@$1 8@$2\\22");
  expect(linuxLl).toContain(".asciz \\228@$0 8@$1 8@$2 8@$3\\22");
  expect(linuxLl).not.toContain("__dtrace_");

  const wrongArity: IrModule = {
    ...mod,
    functions: [{ ...fn, body: [fire("ingress__ring__full(uint32_t)", []), fn.body.at(-1)!] }],
  };
  expect(JSON.stringify(validateModule(wrongArity))).toContain("prototype arity differs");
  const wrongType: IrModule = {
    ...mod,
    functions: [
      {
        ...fn,
        body: [fire("ingress__ring__full(uint32_t)", [ref("val", BIGINT_T)]), fn.body.at(-1)!],
      },
    ],
  };
  expect(JSON.stringify(validateModule(wrongType))).toContain("uint32_t payload must be f64");
  const unknownType: IrModule = {
    ...mod,
    functions: [{ ...fn, body: [fire("ingress__ring__full(int)", [ref("id")]), fn.body.at(-1)!] }],
  };
  expect(JSON.stringify(validateModule(unknownType))).toContain('wire type \\"int\\"');
});

test("a UInt64 module binding is its literal's word only where its one store is an in-range literal", () => {
  const neg = (value: IrExpr): IrExpr => ({
    kind: "libCall",
    fn: "bigint.neg",
    args: [value],
    type: BIGINT_T,
    loc,
  });
  const store = (id: string, value: IrExpr): IrStmt => ({
    kind: "assign",
    localId: `%g.${id}`,
    value,
    loc,
  });
  const call = (callee: string): IrStmt => ({
    kind: "exprStmt",
    expr: { kind: "call", callee, args: [], type: BIGINT_T, loc },
    loc,
  });
  const reader = (name: string, id: string): IrFunction => ({
    name,
    params: [],
    locals: [],
    returnType: BIGINT_T,
    body: [{ kind: "return", value: ref(`%g.${id}`, BIGINT_T), loc }],
    loc,
  });
  const global = (id: string, extra: object = {}) => ({
    id: `%g.${id}`,
    name: id,
    type: BIGINT_T,
    mutable: false,
    ...extra,
  });
  const ids = ["ZERO", "MAX", "NEG", "WIDE", "NARROW", "TWICE", "MUT", "LATE", "PLAIN"];
  const main: IrFunction = {
    name: "main",
    params: [],
    locals: [],
    returnType: VOID,
    body: [
      store("ZERO", bigLit("0")),
      store("MAX", bigLit("18446744073709551615")),
      store("NEG", neg(bigLit("1"))),
      store("WIDE", bigLit("18446744073709551616")),
      store("NARROW", {
        kind: "libCall",
        fn: "bigint.asUintN",
        args: [num(64), neg(bigLit("1"))],
        type: BIGINT_T,
        loc,
      }),
      store("TWICE", bigLit("1")),
      store("TWICE", bigLit("2")),
      store("MUT", bigLit("3")),
      { kind: "assign", localId: "%g.LATE", value: bigLit("4"), initializes: true, loc },
      { kind: "assign", localId: "%g.LATE_SET", value: bool(true), loc },
      store("PLAIN", bigLit("5")),
      ...ids.map((id) => call(`word${id}`)),
      call("show"),
      { kind: "return", value: null, loc },
    ],
    loc,
  };
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: loc.file,
    entry: "main",
    functions: [main, reader("show", "MAX"), ...ids.map((id) => reader(`word${id}`, id))],
    globals: [
      ...["ZERO", "MAX", "NEG", "WIDE", "NARROW", "TWICE", "PLAIN"].map((id) => global(id)),
      global("MUT", { mutable: true }),
      global("LATE", { initFlag: "%g.LATE_SET" }),
      { id: "%g.LATE_SET", name: "LATE_SET", type: BOOL, mutable: true },
    ],
    contracts: {
      uint64Returns: ids.map((id) => `word${id}`),
      // PLAIN is a bigint the contract does not declare UInt64.
      uint64Locals: ids.filter((id) => id !== "PLAIN").map((id) => `\0%g.${id}`),
    },
  };
  expect(validateModule(mod)).toEqual([]);
  const ll = emitLlvmModule(mod);
  const wordEntry = (id: string): string => {
    const start = ll.search(new RegExp(`define internal i64 @sc_b?f_word${id}\\.i32\\(`));
    expect(start).toBeGreaterThanOrEqual(0);
    return ll.slice(start, ll.indexOf("\n}\n", start));
  };
  // Zero and 2^64 - 1, each stored once into an immutable binding: the word
  // entry loads no binding and calls no BigInt runtime.
  for (const id of ["ZERO", "MAX"]) {
    expect(wordEntry(id)).not.toContain(`@sc_g_${id}`);
    expect(wordEntry(id)).not.toContain("@scr_bigint_");
  }
  // A negative or wider literal, a narrowing, a second store, a mutable
  // binding, one whose reads may run before its store, and an undeclared
  // bigint have no word: each read unboxes the BigInt.
  for (const id of ["NEG", "WIDE", "NARROW", "TWICE", "MUT", "LATE", "PLAIN"])
    expect(wordEntry(id)).toContain("@scr_bigint_to_u64");
  // A read that wants the BigInt loads the one the initializer stored.
  expect(ll).toMatch(/define internal ptr @sc_b?f_show\([^\n]*\{[\s\S]*?load ptr, ptr @sc_g_MAX\b/);
  expect(ll).toMatch(/store ptr [^,\n]+, ptr @sc_g_MAX\b/);
});

test("inferExactUInt64Locals infers exact const/let chains and rejects wrapping or escaping writes", () => {
  const fn: IrFunction = {
    name: "probe",
    params: [{ localId: "p", name: "p", type: BIGINT_T }],
    locals: [
      { id: "p", name: "p", type: BIGINT_T, mutable: false },
      { id: "c1", name: "c1", type: BIGINT_T, mutable: false },
      { id: "c2", name: "c2", type: BIGINT_T, mutable: false },
      { id: "wrap", name: "wrap", type: BIGINT_T, mutable: false },
      { id: "loop", name: "loop", type: BIGINT_T, mutable: true },
      { id: "mutWrap", name: "mutWrap", type: BIGINT_T, mutable: true },
      { id: "narrow", name: "narrow", type: BIGINT_T, mutable: false },
    ],
    returnType: VOID,
    body: [
      {
        kind: "varDecl",
        localId: "c1",
        init: { kind: "call", callee: "getU64", args: [], type: BIGINT_T, loc },
        loc,
      },
      {
        kind: "varDecl",
        localId: "c2",
        init: {
          kind: "libCall",
          fn: "bigint.shr",
          args: [ref("c1", BIGINT_T), bigLit("8")],
          type: BIGINT_T,
          loc,
        },
        loc,
      },
      {
        kind: "varDecl",
        localId: "wrap",
        init: {
          kind: "libCall",
          fn: "bigint.add",
          args: [ref("c1", BIGINT_T), bigLit("1")],
          type: BIGINT_T,
          loc,
        },
        loc,
      },
      { kind: "varDecl", localId: "loop", init: ref("c1", BIGINT_T), loc },
      {
        kind: "assign",
        localId: "loop",
        value: {
          kind: "libCall",
          fn: "bigint.shr",
          args: [ref("loop", BIGINT_T), bigLit("1")],
          type: BIGINT_T,
          loc,
        },
        loc,
      },
      { kind: "varDecl", localId: "mutWrap", init: ref("c1", BIGINT_T), loc },
      {
        kind: "assign",
        localId: "mutWrap",
        value: {
          kind: "libCall",
          fn: "bigint.add",
          args: [ref("mutWrap", BIGINT_T), bigLit("1")],
          type: BIGINT_T,
          loc,
        },
        loc,
      },
      {
        kind: "varDecl",
        localId: "narrow",
        init: {
          kind: "libCall",
          fn: "bigint.asUintN",
          args: [num(64), ref("p", BIGINT_T)],
          type: BIGINT_T,
          loc,
        },
        loc,
      },
      { kind: "return", value: null, loc },
    ],
    loc,
  };
  const { inferred } = inferExactUInt64Locals(fn, new Set(), (e) =>
    e.kind === "call" && e.callee === "getU64" ? "exact" : null,
  );
  expect([...inferred].sort()).toEqual(["c1", "c2", "loop", "narrow"]);
});

test("unannotated UInt64 const/let bindings stay unboxed i64 and keep exact arbitrary-precision BigInt semantics", async () => {
  const source = `
import type { CheckFree, UInt64 } from "@scriptc/types";

class WordReader {
  dv: DataView;
  constructor(dv: DataView) {
    this.dv = dv;
  }
  getU64(off: number): CheckFree<UInt64> {
    return this.dv.getBigUint64(off, true);
  }
}

function getU64(dv: DataView, off: number): CheckFree<UInt64> {
  return dv.getBigUint64(off, true);
}

function useU64(x: UInt64, y: UInt64): CheckFree<UInt64> {
  return BigInt.asUintN(64, (x ^ y) + 1n);
}

export function foldUnannotated(dv: DataView, reader: WordReader, n: number): UInt64 {
  let acc: UInt64 = 0n;
  for (let i = 0; i < n; i++) {
    const v = getU64(dv, i * 8);
    const m = reader.getU64(i * 8);
    const hi = v >> 32n;
    const masked = hi & 0xffffn;
    acc = useU64(acc, v ^ m ^ masked);
  }
  return acc;
}

export function scanUnannotated(dv: DataView, n: number, target: UInt64): CheckFree<number> {
  for (let i = 0; i < n; i++) {
    const val = dv.getBigUint64(i * 8, true);
    if (val === target) return i;
  }
  return -1;
}

export function shiftCountLoop(dv: DataView): CheckFree<number> {
  let cur = getU64(dv, 0);
  let steps = 0;
  while (cur > 0n) {
    cur = cur >> 1n;
    steps++;
  }
  return steps;
}

export function narrowAndUse(x: bigint): UInt64 {
  const v = BigInt.asUintN(64, x);
  return useU64(v, 7n);
}

export function mixedBigInt(dv: DataView): string {
  const v = getU64(dv, 0);
  const plus1 = v + 1n;
  const wide = v + (1n << 100n);
  let mut = getU64(dv, 0);
  mut = mut + 1n;
  const captured = getU64(dv, 8);
  const readCaptured = (): bigint => captured + 1n;
  return plus1.toString() + "|" + wide.toString() + "|" + mut.toString() + "|" + readCaptured().toString();
}

export function boxedLiteralLoop(seed: bigint, n: number): bigint {
  const one = 1n;
  let sum = seed;
  for (let i = 0; i < n; i++) {
    sum = sum + one;
  }
  return sum;
}

const buf = new ArrayBuffer(32);
const dv = new DataView(buf);
const U64_MAX = 18446744073709551615n;
dv.setBigUint64(0, U64_MAX, true);
dv.setBigUint64(8, 0x123456789abcdef0n, true);
dv.setBigUint64(16, 42n, true);
dv.setBigUint64(24, 99n, true);
const reader = new WordReader(dv);
console.log(
  foldUnannotated(dv, reader, 4).toString(),
  scanUnannotated(dv, 4, 42n),
  shiftCountLoop(dv),
  narrowAndUse(-1n).toString(),
  mixedBigInt(dv),
  boxedLiteralLoop(1n << 100n, 3).toString(),
);
`;
  const dir = await mkdtemp(join(tmpdir(), "scriptc-u64-infer-"));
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
    expect(llRes.ok).toBe(true);
    const ll = await readFile(llPath, "utf8");
    for (const name of ["foldUnannotated", "scanUnannotated", "shiftCountLoop"]) {
      const fnDef = new RegExp(
        `^define internal [^\\n]*@sc_b?f_${name}(?:\\.i32)?\\([^]*?^}`,
        "m",
      ).exec(ll)?.[0];
      expect(fnDef).toBeDefined();
      expect(fnDef).not.toContain("@scr_bigint_from_mag64");
      expect(fnDef).not.toContain("@scr_bigint_from_u64");
      expect(fnDef).not.toContain("@scr_bigint_to_u64");
      expect(fnDef).not.toContain("@scr_bigint_retain");
      expect(fnDef).not.toContain("@scr_bigint_release");
    }
    const narrowDef = /^define internal [^\n]*@sc_b?f_narrowAndUse\.i32\([^]*?^}/m.exec(ll)?.[0];
    expect(narrowDef).toBeDefined();
    expect(narrowDef).not.toContain("@scr_bigint_as_uint_n");
    expect(narrowDef).not.toContain("@scr_bigint_from_mag64");

    // A boxed literal used in a plain BigInt loop must stay boxed (no per-iteration boxing).
    const litLoopDef = /^define internal [^\n]*@sc_b?f_boxedLiteralLoop\([^]*?^}/m.exec(ll)?.[0];
    expect(litLoopDef).toBeDefined();
    expect(litLoopDef).not.toContain("@scr_bigint_from_mag64");

    const binRes = await compile(entry, {
      outDir: dir,
      outPath: binPath,
      sanitize: process.env["SCRIPTC_SAN"] === "1",
    });
    expect(binRes.ok).toBe(true);
    const stdout = execFileSync(binPath, [], { encoding: "utf8", timeout: 10000 }).trim();
    const u64Max = (1n << 64n) - 1n;
    const expectedFold = (() => {
      const words = [u64Max, 0x123456789abcdef0n, 42n, 99n];
      let acc = 0n;
      for (const w of words) {
        const masked = (w >> 32n) & 0xffffn;
        acc = BigInt.asUintN(64, (acc ^ (w ^ w ^ masked)) + 1n);
      }
      return acc;
    })();
    const expectedNarrow = BigInt.asUintN(64, (u64Max ^ 7n) + 1n);
    const expectedMixed = [
      (u64Max + 1n).toString(),
      (u64Max + (1n << 100n)).toString(),
      (u64Max + 1n).toString(),
      (0x123456789abcdef0n + 1n).toString(),
    ].join("|");
    const expectedBoxed = ((1n << 100n) + 3n).toString();
    expect(stdout).toBe(`${expectedFold} 2 64 ${expectedNarrow} ${expectedMixed} ${expectedBoxed}`);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}, 30000);
