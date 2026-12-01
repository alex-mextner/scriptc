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
 * A right shift only loses bits, so it is exact by any constant and by a
 * UInt64 count. A left shift has a mode only by fewer than 64 bits: a
 * constant count, or a count its caller proves in [0, 63] (a number masked
 * to six bits). A wider one is a RangeError once the result passes the size
 * a BigInt can have, and any other count is not known to be smaller.
 * A conversion `BigInt(number)` has one only where its caller proves the
 * number a non-negative integer: a fraction throws, and a negative or a
 * wide number is no UInt64.
 *
 * The contract checker (contracts/check.ts) and the LLVM backend
 * (backend/llvm/uint64-values.ts) both classify with uint64Mode. They
 * differ only in which leaves they know to be UInt64s. */
import type { IrExpr, IrFunction, IrStmt } from "./ir.js";
import { everyStmtList } from "./traverse.js";

export type UInt64Mode = "exact" | "wrap";

/** The mode of a leaf: a variable read, a member read, a call, or a
 * conversion `BigInt(number)`. A conversion of a proven integer that may be
 * negative is a wrap leaf. */
export type UInt64Leaf = (e: IrExpr) => UInt64Mode | null;

/** Whether a shift count that is a value is proven an integer in [0, 63]. */
export type UInt64ShiftCount = (count: IrExpr) => boolean;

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
export function narrowedBits(e: IrExpr): number | null {
  if (e.kind !== "libCall" || e.fn !== "bigint.asUintN" || e.args.length !== 2) return null;
  const bits = e.args[0]!.kind === "numLit" ? e.args[0]!.value : null;
  return bits !== null && Number.isInteger(bits) && bits >= 1 && bits <= 64 ? bits : null;
}

/** Whether the value of `e` is a UInt64: an exact expression, or any value
 * narrowed to at most 64 bits (whose operand may need a BigInt). */
export function isUInt64Value(e: IrExpr, leaf: UInt64Leaf, below64?: UInt64ShiftCount): boolean {
  return narrowedBits(e) !== null || uint64Mode(e, leaf, below64) === "exact";
}

/** Unannotated non-parameter, non-captured, non-boxed `bigint` locals of `fn`
 * whose every write in `fn.body` is statically proven to produce an exact
 * UInt64 value in `[0, 2^64 - 1]`.
 *
 * Uses an optimistic fixpoint seeded by `declared` (contract-pinned UInt64
 * locals/params) and `externalLeaf` (calls returning UInt64, unboxed record
 * lanes, UInt64 globals, proven non-negative integer conversions, etc.).
 * Operations that may wrap past 64 bits (`+`, `-`, `*`, `<<`, `~`) return
 * `"wrap"` rather than `"exact"`, so an unannotated local holding `u + 1n`
 * is never narrowed unless explicitly wrapped with `BigInt.asUintN(64, ...)`. */
export function inferExactUInt64Locals(
  fn: IrFunction,
  declared: ReadonlySet<string>,
  externalLeaf: UInt64Leaf,
  below64?: UInt64ShiftCount,
  excluded?: ReadonlySet<string>,
): { inferred: Set<string>; writes: Map<string, IrExpr[]> } {
  const inferred = new Set<string>();
  const writes = new Map<string, IrExpr[]>();
  if (fn.async || fn.generator) return { inferred, writes };
  const captured = new Set(
    [...(fn.captures ?? []), ...(fn.classCaptures ?? [])].map((c) => c.localId),
  );
  const paramIds = new Set(fn.params.map((p) => p.localId));
  for (const local of fn.locals) {
    if (local.type.kind !== "bigint" || local.boxed || local.tdz) continue;
    if (
      declared.has(local.id) ||
      captured.has(local.id) ||
      paramIds.has(local.id) ||
      excluded?.has(local.id) === true
    )
      continue;
    writes.set(local.id, []);
  }
  if (writes.size === 0) return { inferred, writes };
  const disqualified = new Set<string>();
  everyStmtList(fn.body, {
    stmt: (s) => {
      if (s.kind === "varDecl") {
        if (s.init !== null) writes.get(s.localId)?.push(s.init);
      } else if (s.kind === "assign") {
        writes.get(s.localId)?.push(s.value);
      } else if (s.kind === "forOf") {
        disqualified.add(s.localId);
      } else if (s.kind === "tryCatch") {
        if (s.catchLocalId !== null) disqualified.add(s.catchLocalId);
      } else if ("localId" in s && typeof s.localId === "string") {
        disqualified.add(s.localId);
      }
      return true;
    },
    expr: (e) => {
      if (e.kind === "assignExpr") {
        writes.get(e.localId)?.push(e.value);
      } else if (e.kind !== "varRef" && "localId" in e && typeof e.localId === "string") {
        disqualified.add(e.localId);
      }
      return true;
    },
  });
  for (const [id, list] of writes) {
    if (!disqualified.has(id) && list.length > 0) inferred.add(id);
  }
  if (inferred.size === 0) return { inferred, writes };
  const leaf: UInt64Leaf = (e) => {
    if (
      (e.kind === "varRef" || e.kind === "assignExpr") &&
      (declared.has(e.localId) || inferred.has(e.localId))
    )
      return "exact";
    return externalLeaf(e);
  };
  let changed = true;
  while (changed) {
    changed = false;
    for (const id of inferred) {
      const list = writes.get(id)!;
      if (!list.every((rhs) => isUInt64Value(rhs, leaf, below64))) {
        inferred.delete(id);
        changed = true;
      }
    }
  }
  return { inferred, writes };
}

/** How `e` evaluates in 64 bits (see the head of this file), or null.
 * Without `below64`, no count that is a value is proven. */
export function uint64Mode(
  e: IrExpr,
  leaf: UInt64Leaf,
  below64: UInt64ShiftCount = () => false,
): UInt64Mode | null {
  return modeOf(e, leaf, below64);
}

function modeOf(e: IrExpr, leaf: UInt64Leaf, below64: UInt64ShiftCount): UInt64Mode | null {
  const uint64Mode = (operand: IrExpr): UInt64Mode | null => modeOf(operand, leaf, below64);
  const literal = bigintLiteralValue(e);
  if (literal !== null) return literal >= 0n && literal <= U64_MAX ? "exact" : null;
  switch (e.kind) {
    case "varRef":
    case "assignExpr":
    case "recordGet":
    case "call":
      return leaf(e);
    case "ternary": {
      if (e.type.kind !== "bigint") return null;
      return both(uint64Mode(e.then), uint64Mode(e.else_), true);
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
      return leaf(e);
    case "bigint.asUintN":
      return narrowedBits(e) !== null && uint64Mode(second!) !== null ? "exact" : null;
    case "bigint.add":
    case "bigint.sub":
    case "bigint.mul":
      if (e.args.length !== 2) return null;
      return both(uint64Mode(first!), uint64Mode(second!), false);
    case "bigint.or":
    case "bigint.xor":
      if (e.args.length !== 2) return null;
      return both(uint64Mode(first!), uint64Mode(second!), true);
    case "bigint.and": {
      if (e.args.length !== 2) return null;
      const left = uint64Mode(first!);
      const right = uint64Mode(second!);
      if (left === null || right === null) return null;
      // The bits of a UInt64 select a UInt64 out of any integer.
      return left === "exact" || right === "exact" ? "exact" : "wrap";
    }
    case "bigint.not":
      return e.args.length === 1 && uint64Mode(first!) !== null ? "wrap" : null;
    case "bigint.div":
    case "bigint.mod":
      if (e.args.length !== 2) return null;
      return uint64Mode(first!) === "exact" && uint64Mode(second!) === "exact" ? "exact" : null;
    case "bigint.shl":
    case "bigint.shr": {
      if (e.args.length !== 2) return null;
      const value = uint64Mode(first!);
      if (value === null) return null;
      // A negative constant shifts the other way.
      const count = bigintLiteralValue(second!);
      const right =
        count === null ? e.fn === "bigint.shr" : (e.fn === "bigint.shr") === count >= 0n;
      if (right) {
        if (count === null && uint64Mode(second!) !== "exact") return null;
        return value === "exact" ? "exact" : null;
      }
      if (count !== null) return count > -64n && count < 64n ? "wrap" : null;
      // The count is evaluated in 64 bits too, so it must be exact.
      return uint64Mode(second!) === "exact" && below64(second!) ? "wrap" : null;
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

/** The value a local is only ever given: its declaration's initializer, when
 * no other node of `body` writes it. */
function onlyWrite(body: readonly IrStmt[], localId: string): IrExpr | null {
  let init: IrExpr | null = null;
  let writes = 0;
  everyStmtList(body as IrStmt[], {
    stmt: (s) => {
      if (s.kind === "varDecl" && s.localId === localId) {
        writes++;
        init = s.init;
      } else if ("localId" in s && s.localId === localId) writes++;
      else if (s.kind === "tryCatch" && s.catchLocalId === localId) writes++;
      return writes <= 1;
    },
    expr: (e) => {
      if (e.kind !== "varRef" && "localId" in e && e.localId === localId) writes++;
      return writes <= 1;
    },
  });
  return writes === 1 ? init : null;
}

/** Whether a bigint divisor excludes zero by its own form: a non-zero
 * literal, an `x | C` with C a non-zero literal (C's set bit stays set in
 * the result), or an unboxed local of `body` written once, at its
 * declaration, from such a form. A literal or `|` the division reads directly
 * is exact (a UInt64 division of a value past 64 bits takes the full bigint
 * path), so its full value proves it. A local may be a UInt64 slot, which
 * stores only the low 64 bits: its initializer must keep those non-zero, so
 * `2n ** 64n` proves nothing through one. A division by such a divisor needs
 * no zero check and cannot throw. */
export function provenNonZeroBigInt(
  e: IrExpr,
  body: readonly IrStmt[],
  boxed: (localId: string) => boolean,
  depth = 0,
): boolean {
  const nonZero = (arg: IrExpr): boolean => {
    const value = bigintLiteralValue(arg);
    return value !== null && (depth === 0 ? value !== 0n : BigInt.asUintN(64, value) !== 0n);
  };
  if (e.kind === "libCall" && e.fn === "bigint.parse") return nonZero(e);
  if (e.kind === "libCall" && e.fn === "bigint.neg" && e.args.length === 1) return nonZero(e);
  if (e.kind === "libCall" && e.fn === "bigint.or" && e.args.length === 2)
    return e.args.some(nonZero);
  if (e.kind !== "varRef" || depth > 8 || boxed(e.localId)) return false;
  const init = onlyWrite(body, e.localId);
  return init !== null && provenNonZeroBigInt(init, body, boxed, depth + 1);
}
