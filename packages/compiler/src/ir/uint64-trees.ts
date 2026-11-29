/* Which bigint expressions can be evaluated in 64 bits.
 *
 * A UInt64 (@scriptc/types) is a bigint in [0, 2^64). The backend keeps one
 * in an `i64` and would like to evaluate arithmetic on it there. Reduction
 * mod 2^64 is a ring homomorphism, so it commutes with `+ - * & | ^ ~` and
 * with a left shift: the low 64 bits of such a result depend only on the
 * low 64 bits of its operands, and an `i64` instruction computes them. It
 * does not commute with `/ % >>`, with a comparison or with a conversion to
 * a number: `(u + 1n) / 2n` for `u = 2n ** 64n - 1n` is `2n ** 63n`, and an
 * `i64` add wraps to zero first. Each operand of one of those must be the
 * exact value.
 *
 * So an expression has one of two modes, or none:
 * - exact: its value is a UInt64, and 64-bit evaluation yields it;
 * - wrap: 64-bit evaluation yields its value mod 2^64, which is its value
 *   only where something else says the value is a UInt64 (a narrowing
 *   `BigInt.asUintN`, or the declared UInt64 it is stored into);
 * - none: it is evaluated as a BigInt, and narrowed afterwards where a
 *   UInt64 is wanted.
 *
 * The contract checker (contracts/check.ts) and the LLVM backend
 * (backend/llvm/uint64-values.ts) both classify with uint64Mode. They
 * differ only in which leaves they know to be UInt64s. */
import type { IrExpr } from "./ir.js";

export type UInt64Mode = "exact" | "wrap";

/** Whether a variable read, a call or a member read is a UInt64. */
export type UInt64Leaf = (e: IrExpr) => boolean;

const U64_MAX = (1n << 64n) - 1n;

/** Parse a `bigint.parse("...")` literal (including unary negation `-1n`),
 * or null if not a constant literal. */
export function bigintLiteralValue(e: IrExpr): bigint | null {
  if (e.kind === "libCall" && e.fn === "bigint.neg" && e.args.length === 1) {
    const inner = bigintLiteralValue(e.args[0]!);
    return inner !== null ? -inner : null;
  }
  if (e.kind !== "libCall" || e.fn !== "bigint.parse") return null;
  const text = e.args[0];
  if (text?.kind !== "strLit") return null;
  try {
    return BigInt(text.value);
  } catch {
    return null;
  }
}

/** The width `BigInt.asUintN(bits, x)` narrows to, when it is a constant of
 * at most 64 bits. */
function narrowedBits(e: IrExpr): number | null {
  if (e.kind !== "libCall" || e.fn !== "bigint.asUintN" || e.args.length !== 2) return null;
  const bits = e.args[0]!.kind === "numLit" ? e.args[0]!.value : null;
  return bits !== null && Number.isInteger(bits) && bits >= 1 && bits <= 64 ? bits : null;
}

/** Whether the value of `e` is a UInt64: an exact expression, or any value
 * narrowed to at most 64 bits (whose operand may need a BigInt). */
export function isUInt64Value(e: IrExpr, leaf: UInt64Leaf): boolean {
  return narrowedBits(e) !== null || uint64Mode(e, leaf) === "exact";
}

/** How `e` evaluates in 64 bits (see the head of this file), or null. */
export function uint64Mode(e: IrExpr, leaf: UInt64Leaf): UInt64Mode | null {
  const literal = bigintLiteralValue(e);
  if (literal !== null) return literal >= 0n && literal <= U64_MAX ? "exact" : null;
  switch (e.kind) {
    case "varRef":
    case "assignExpr":
    case "recordGet":
      return leaf(e) ? "exact" : null;
    case "call":
      if (leaf(e)) return "exact";
      // BigInt(number): a negative or a wide number is no UInt64.
      return e.callee.startsWith("%bigint.scalar.") && e.args.length === 1 ? "wrap" : null;
    case "ternary": {
      if (e.type.kind !== "bigint") return null;
      return both(uint64Mode(e.then, leaf), uint64Mode(e.else_, leaf), true);
    }
    case "libCall":
      break;
    default:
      return null;
  }
  const [first, second] = e.args;
  switch (e.fn) {
    // An unsigned 64-bit read of bytes.
    case "bigint.dataViewGet":
    case "bigint.bufferRead":
      return e.args.length === 4 && e.args[2]!.kind === "boolLit" && !e.args[2]!.value
        ? "exact"
        : null;
    case "bigint.fromF64":
      return e.args.length === 1 ? "wrap" : null;
    case "bigint.asUintN":
      return narrowedBits(e) !== null && uint64Mode(second!, leaf) !== null ? "exact" : null;
    case "bigint.add":
    case "bigint.sub":
    case "bigint.mul":
      if (e.args.length !== 2) return null;
      return both(uint64Mode(first!, leaf), uint64Mode(second!, leaf), false);
    case "bigint.or":
    case "bigint.xor":
      if (e.args.length !== 2) return null;
      return both(uint64Mode(first!, leaf), uint64Mode(second!, leaf), true);
    case "bigint.and": {
      if (e.args.length !== 2) return null;
      const left = uint64Mode(first!, leaf);
      const right = uint64Mode(second!, leaf);
      if (left === null || right === null) return null;
      // The bits of a UInt64 select a UInt64 out of any integer.
      return left === "exact" || right === "exact" ? "exact" : "wrap";
    }
    case "bigint.not":
      return e.args.length === 1 && uint64Mode(first!, leaf) !== null ? "wrap" : null;
    case "bigint.div":
    case "bigint.mod":
      if (e.args.length !== 2) return null;
      return uint64Mode(first!, leaf) === "exact" && uint64Mode(second!, leaf) === "exact"
        ? "exact"
        : null;
    case "bigint.shl":
    case "bigint.shr": {
      if (e.args.length !== 2) return null;
      const value = uint64Mode(first!, leaf);
      if (value === null) return null;
      // A negative count shifts the other way.
      const count = bigintLiteralValue(second!);
      if (count === null && uint64Mode(second!, leaf) !== "exact") return null;
      const left = (e.fn === "bigint.shl") === (count === null || count >= 0n);
      if (left) return "wrap";
      return value === "exact" ? "exact" : null;
    }
    default:
      return null;
  }
}

/** The mode of an operator whose operands have modes `left` and `right`:
 * none unless both evaluate in 64 bits, and exact only when the operator
 * keeps two UInt64s a UInt64 (`keeps`). */
function both(
  left: UInt64Mode | null,
  right: UInt64Mode | null,
  keeps: boolean,
): UInt64Mode | null {
  if (left === null || right === null) return null;
  return keeps && left === "exact" && right === "exact" ? "exact" : "wrap";
}
