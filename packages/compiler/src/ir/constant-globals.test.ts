import { execFileSync } from "node:child_process";
import { mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { expect, test } from "vitest";
import { compile } from "../index.js";
import { foldConstantGlobals } from "./constant-globals.js";
import { F64, VOID, type IrExpr, type IrFunction, type IrModule, type IrStmt } from "./ir.js";

const loc = { file: "constant-globals.ts", start: 0, end: 0 };
const num = (value: number): IrExpr => ({ loc, kind: "numLit", value, type: F64 });
const ref = (localId: string): IrExpr => ({ loc, kind: "varRef", localId, type: F64 });
const assign = (localId: string, value: IrExpr): IrStmt => ({
  loc,
  kind: "assign",
  localId,
  value,
});
const ret = (value: IrExpr): IrStmt => ({ loc, kind: "return", value });
const fn = (name: string, body: IrStmt[]): IrFunction => ({
  loc,
  name,
  params: [],
  locals: [],
  returnType: name === "%init" ? VOID : F64,
  body,
});
const global = (id: string, extra: object = {}) => ({
  id,
  name: id,
  type: F64,
  mutable: false,
  ...extra,
});

test("immutable globals stored once with a literal read as that literal", () => {
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: "constant-globals.ts",
    entry: "%init",
    functions: [
      fn("%init", [
        assign("%g.DOT", num(46)),
        assign("%g.LATE", num(7)),
        assign("%g.TWICE", num(1)),
        assign("%g.TWICE", num(2)),
        assign("%g.MUT", num(3)),
      ]),
      fn("read", [
        ret({
          loc,
          kind: "bin",
          op: "+",
          left: ref("%g.DOT"),
          right: {
            loc,
            kind: "bin",
            op: "+",
            left: ref("%g.LATE"),
            right: {
              loc,
              kind: "bin",
              op: "+",
              left: ref("%g.TWICE"),
              right: ref("%g.MUT"),
              type: F64,
            },
            type: F64,
          },
          type: F64,
        }),
      ]),
    ],
    classes: [],
    records: [],
    unions: [],
    globals: [
      global("%g.DOT"),
      global("%g.LATE", { initFlag: "%g.LATE.initialized" }),
      global("%g.TWICE"),
      global("%g.MUT", { mutable: true }),
    ],
  };
  const folded = foldConstantGlobals(mod);
  const reads: string[] = [];
  const walk = (e: IrExpr): void => {
    if (e.kind === "varRef") reads.push(e.localId);
    else if (e.kind === "numLit") reads.push(String(e.value));
    else if (e.kind === "bin") {
      walk(e.left);
      walk(e.right);
    }
  };
  const body = folded.functions.find((f) => f.name === "read")!.body[0]!;
  if (body.kind === "return" && body.value) walk(body.value);
  expect(reads).toEqual(["46", "%g.LATE", "%g.TWICE", "%g.MUT"]);
  // The initializer keeps its store; the input module is not modified.
  expect(folded.functions[0]).toBe(mod.functions[0]);
  expect(mod.functions[1]!.body[0]).not.toBe(body);
});

test("folds pure Int32 constant expressions and leaves out-of-range or negative-zero expressions untouched", () => {
  const bin = (
    op: "+" | "-" | "*" | "<<" | ">>" | ">>>" | "|" | "&" | "^",
    left: IrExpr,
    right: IrExpr,
  ): IrExpr => ({ loc, kind: "bin", op, left, right, type: F64 });
  const un = (op: "-" | "~", operand: IrExpr): IrExpr => ({
    loc,
    kind: "unary",
    op,
    operand,
    type: F64,
  });

  const ids = [
    "%g.KIB",
    "%g.MAX_BYTES",
    "%g.CHAIN",
    "%g.BITS",
    "%g.USHR_FIT",
    "%g.INT32_MIN",
    "%g.OVER_ADD",
    "%g.OVER_MUL",
    "%g.OVER_NEG",
    "%g.OVER_USHR",
    "%g.NEG_ZERO",
    "%g.CYCLE_A",
    "%g.CYCLE_B",
  ];
  const mod: IrModule = {
    irVersion: 17,
    sourceFile: "constant-globals.ts",
    entry: "%init",
    functions: [
      fn("%init", [
        assign("%g.KIB", num(1024)),
        assign("%g.MAX_BYTES", bin("*", bin("*", num(64), num(1024)), num(1024))),
        assign(
          "%g.CHAIN",
          bin("-", bin("*", bin("*", num(64), ref("%g.KIB")), ref("%g.KIB")), num(1)),
        ),
        assign(
          "%g.BITS",
          bin(
            "^",
            bin("|", bin("<<", num(1), num(20)), bin("&", num(0xff), un("~", num(0x0f)))),
            bin(">>", num(256), num(2)),
          ),
        ),
        assign("%g.USHR_FIT", bin(">>>", un("-", num(1)), num(1))),
        assign(
          "%g.INT32_MIN",
          bin("-", un("-", bin("<<", num(1), num(30))), bin("<<", num(1), num(30))),
        ),
        assign("%g.OVER_ADD", bin("+", num(2000000000), num(2000000000))),
        assign("%g.OVER_MUL", bin("*", num(65536), num(65536))),
        assign("%g.OVER_NEG", un("-", un("-", num(2147483648)))),
        assign("%g.OVER_USHR", bin(">>>", un("-", num(1)), num(0))),
        assign("%g.NEG_ZERO", bin("*", un("-", num(1)), num(0))),
        assign("%g.CYCLE_A", bin("+", ref("%g.CYCLE_B"), num(1))),
        assign("%g.CYCLE_B", bin("+", ref("%g.CYCLE_A"), num(1))),
      ]),
      ...ids.map((id) => fn(`read_${id.slice(3)}`, [ret(ref(id))])),
    ],
    classes: [],
    records: [],
    unions: [],
    globals: ids.map((id) => global(id)),
  };

  const folded = foldConstantGlobals(mod);
  const readResult = (name: string): IrExpr => {
    const body = folded.functions.find((f) => f.name === `read_${name}`)!.body[0]!;
    if (body.kind !== "return" || !body.value) throw new Error(`missing return for ${name}`);
    return body.value;
  };

  expect(readResult("KIB")).toMatchObject({ kind: "numLit", value: 1024 });
  expect(readResult("MAX_BYTES")).toMatchObject({ kind: "numLit", value: 67108864 });
  expect(readResult("CHAIN")).toMatchObject({ kind: "numLit", value: 67108863 });
  expect(readResult("BITS")).toMatchObject({
    kind: "numLit",
    value: ((1 << 20) | (0xff & ~0x0f)) ^ (256 >> 2),
  });
  expect(readResult("USHR_FIT")).toMatchObject({ kind: "numLit", value: 2147483647 });
  expect(readResult("INT32_MIN")).toMatchObject({ kind: "numLit", value: -2147483648 });

  // Values outside signed Int32, negative zero, and cyclic globals stay varRefs.
  for (const name of [
    "OVER_ADD",
    "OVER_MUL",
    "OVER_NEG",
    "OVER_USHR",
    "NEG_ZERO",
    "CYCLE_A",
    "CYCLE_B",
  ]) {
    expect(readResult(name)).toMatchObject({ kind: "varRef", localId: `%g.${name}` });
  }
});

test("module Int32 and UInt64 constant expressions emit immediate LLVM constants without global load or fptosi", async () => {
  const constsSource = `
import type { Int32, UInt64 } from "@scriptc/types";

export const KIB: Int32 = 1024;
export const LIMIT: Int32 = 64 * 1024 * 1024;
export const CHAIN: Int32 = 64 * KIB * KIB - 1;
export const MASK: Int32 = ((1 << 20) | (0xff & ~0x0f)) ^ (256 >> 2);
export const HALF_U32: Int32 = (-1 >>> 1);
export const MIN_I32: Int32 = -(1 << 30) - (1 << 30);

export const OVER_ADD = 2000000000 + 2000000000;
export const OVER_MUL = 65536 * 65536;
export const OVER_USHR = -1 >>> 0;

export const U64_EXPR: UInt64 = (1n << 32n) | 0xffn;
export const U64_MASK: UInt64 = (1n << 64n) - 1n;
export const U64_REF: UInt64 = U64_EXPR + 1n;
export const U64_OVERFLOW: UInt64 = (1n << 63n) + (1n << 63n);
`;
  const mainSource = `
import type { Int32, UInt64 } from "@scriptc/types";
import {
  CHAIN,
  HALF_U32,
  LIMIT,
  MASK,
  MIN_I32,
  OVER_ADD,
  OVER_MUL,
  OVER_USHR,
  U64_EXPR,
  U64_MASK,
  U64_OVERFLOW,
  U64_REF,
} from "./consts.ts";

export function checkLimit(n: Int32): boolean {
  return n <= LIMIT;
}

export function checkChain(n: Int32): boolean {
  return n === CHAIN || n === MASK || n === HALF_U32 || n === MIN_I32;
}

export function checkU64(x: UInt64): boolean {
  return x <= U64_EXPR && (x & U64_MASK) === x && x < U64_REF;
}

export function readOverflows(): string {
  return [OVER_ADD, OVER_MUL, OVER_USHR, U64_OVERFLOW.toString()].join(",");
}

console.log(
  checkLimit(67108864),
  checkLimit(67108865),
  checkChain(67108863),
  checkChain(-2147483648),
  checkU64(4294967551n),
  checkU64(4294967552n),
  readOverflows(),
);
`;
  const dir = await mkdtemp(join(tmpdir(), "scriptc-const-fold-"));
  try {
    await symlink(resolve(process.cwd(), "node_modules"), join(dir, "node_modules"));
    const constsPath = join(dir, "consts.ts");
    const entry = join(dir, "main.ts");
    const llPath = join(dir, "main.ll");
    const binPath = join(dir, "main");
    await writeFile(constsPath, constsSource);
    await writeFile(entry, mainSource);

    const llRes = await compile(entry, {
      outDir: dir,
      outPath: llPath,
      outputKind: "llvm",
      keepExports: true,
    });
    expect(llRes.ok).toBe(true);
    const ll = await readFile(llPath, "utf8");

    const checkLimitFn = /^define [^\n]*@sc_b?f_[^\n(]*checkLimit[^]*?^}/m.exec(ll)?.[0];
    expect(checkLimitFn).toBeDefined();
    expect(checkLimitFn).toContain("67108864");
    expect(checkLimitFn).not.toContain("@sc_g_");
    expect(checkLimitFn).not.toContain("fptosi");

    const checkChainFn = /^define [^\n]*@sc_b?f_[^\n(]*checkChain[^]*?^}/m.exec(ll)?.[0];
    expect(checkChainFn).toBeDefined();
    expect(checkChainFn).toContain("67108863");
    expect(checkChainFn).toContain("2147483647");
    expect(checkChainFn).toContain("-2147483648");
    expect(checkChainFn).not.toContain("@sc_g_");
    expect(checkChainFn).not.toContain("fptosi");

    const checkU64Fn = /^define [^\n]*@sc_b?f_[^\n(]*checkU64[^]*?^}/m.exec(ll)?.[0];
    expect(checkU64Fn).toBeDefined();
    expect(checkU64Fn).toContain("4294967551");
    expect(checkU64Fn).toContain("4294967552");
    expect(checkU64Fn).not.toContain("@sc_g_");
    expect(checkU64Fn).not.toContain("@scr_bigint_");

    const binRes = await compile(entry, {
      outDir: dir,
      outPath: binPath,
      keepExports: true,
      sanitize: process.env["SCRIPTC_SAN"] === "1",
    });
    expect(binRes.ok).toBe(true);
    const out = execFileSync(binPath, { encoding: "utf8", timeout: 10000 }).trim();
    expect(out).toBe(
      "true false true true true false 4000000000,4294967296,4294967295,18446744073709551616",
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}, 30000);
