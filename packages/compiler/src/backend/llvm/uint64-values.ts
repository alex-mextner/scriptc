/* Unboxed UInt64 (@scriptc/types) support in the LLVM backend.
 *
 * UInt64 locals, parameters and function results hold unsigned 64-bit integers
 * directly in LLVM `i64` registers and stack slots with zero heap allocation
 * and zero reference counting. Operations on UInt64 values lower directly to
 * LLVM `i64` instructions (`add`, `sub`, `mul`, `udiv`, `urem`, `and`, `or`,
 * `xor`, `shl`, `lshr`, `icmp`, `zext`, `uitofp`). Crossing into a plain
 * `bigint` boundary boxes once via `@scr_bigint_from_mag64`. */
import {
  F64,
  isIntegerBytesElem,
  type IrExpr,
  type IrFunction,
  type IrModule,
  type IrStmt,
  type IrType,
} from "../../ir/ir.js";
import {
  bigintLiteralValue,
  inferExactUInt64Locals,
  isUInt64Value,
  narrowedBits,
  provenNonZeroBigInt,
  uint64Mode,
  type UInt64Mode,
} from "../../ir/uint64-trees.js";
import { everyExprChild, everyStmtChild } from "../../ir/traverse.js";
import { eachNodeOfKinds, type IrNodeIndex, LOCAL_BINDING_KINDS } from "../../ir/node-index.js";
import { emitCallExpr } from "./expr-calls.js";
import { noteBytesReceiver } from "./expr-bytes.js";
import { bytesElementAlias, bytesHeaderAlias } from "./bytes-alias.js";
import type { LibCallExpr, LlValue, LlvmEmitterContext } from "./expr-context.js";
import { alwaysExactInteger, exactInteger, widenInteger } from "./integer-values.js";
import { f64Lit } from "./common.js";
import { provenOffsetIndex } from "./byte-numbers.js";
import { emitUnboxedUInt64Get, isUnboxedUInt64Get } from "./record-union-abi.js";
import { mangleLocal } from "../mangle.js";

const U64_MAX = (1n << 64n) - 1n;
const I64_MIN = -(1n << 63n);
const I64_MAX = (1n << 63n) - 1n;
/** Largest unsigned integer exact in IEEE-754 binary64: every integer in
 * `[0, 2^53]` converts via `Number(u64)` with zero rounding, so `ToInt32(Number(u64))`
 * equals `trunc i64 %v to i32` bit-for-bit. Above `2^53` (e.g. `2^53 + 1`),
 * binary64 rounds to even and `trunc i64 to i32` would miscompile. */
const U64_F64_EXACT_MAX = 1n << 53n;

/** Whether `e` is a UInt64 expression statically proven to lie in `[0, 2^53]`
 * so `Number(e)` is exact in binary64 (no rounding) and `ToInt32(Number(e))`
 * can soundly lower to `trunc i64 to i32`. */
export function isUInt64ExactInF64(
  host: LlvmEmitterContext,
  e: IrExpr,
  visitedLocals?: Set<string>,
): boolean {
  if (!isUInt64Expr(host, e) && bigintLiteralValue(e) === null) return false;
  switch (e.kind) {
    case "varRef": {
      if (!host.uint64Locals.has(e.localId)) return false;
      const local = host.currentLocals.get(e.localId);
      if (local === undefined || local.mutable) return false;
      const seen = visitedLocals ?? new Set<string>();
      if (seen.has(e.localId)) return false;
      seen.add(e.localId);
      const init = findSingleConstLocalInit(host, e.localId);
      return init !== null && isUInt64ExactInF64(host, init, seen);
    }
    case "ternary":
      return (
        isUInt64ExactInF64(host, e.then, visitedLocals) &&
        isUInt64ExactInF64(host, e.else_, visitedLocals)
      );
    case "call": {
      if (
        e.callee.startsWith("%bigint.scalar.") &&
        e.args.length === 1 &&
        e.args[0]!.kind === "call" &&
        e.args[0]!.callee.startsWith("%bytes.idxOr.") &&
        e.args[0]!.args[0]?.type.kind === "bytes"
      ) {
        const elem = e.args[0]!.args[0]!.type.elem;
        return elem === "u8" || elem === "u8c" || elem === "u16" || elem === "u32";
      }
      return false;
    }
    case "libCall": {
      const lit = bigintLiteralValue(e);
      if (lit !== null) return lit >= 0n && lit <= U64_F64_EXACT_MAX;
      if (e.fn === "bigint.asUintN" && e.args.length === 2) {
        const bits = e.args[0]?.kind === "numLit" ? e.args[0].value : null;
        return bits !== null && Number.isInteger(bits) && bits >= 1 && bits <= 53;
      }
      if (e.fn === "bigint.and" && e.args.length === 2) {
        const lLit = bigintLiteralValue(e.args[0]!);
        const rLit = bigintLiteralValue(e.args[1]!);
        if (lLit !== null && lLit >= 0n && lLit <= U64_F64_EXACT_MAX) return true;
        if (rLit !== null && rLit >= 0n && rLit <= U64_F64_EXACT_MAX) return true;
        return (
          isUInt64ExactInF64(host, e.args[0]!, visitedLocals) ||
          isUInt64ExactInF64(host, e.args[1]!, visitedLocals)
        );
      }
      if (e.fn === "bigint.shr" && e.args.length === 2) {
        const shift = bigintLiteralValue(e.args[1]!);
        // Only a proven non-negative constant shift is non-increasing
        // (negative BigInt shifts shift left; dynamic shifts cannot be assumed >= 11).
        if (shift === null || shift < 0n) return false;
        // `(2^64 - 1) >>> 11 == 2^53 - 1 <= 2^53`; shifts >= 64 yield 0n.
        if (shift >= 11n) return true;
        return isUInt64ExactInF64(host, e.args[0]!, visitedLocals);
      }
      if (e.fn === "bigint.div" && e.args.length === 2) {
        const div = bigintLiteralValue(e.args[1]!);
        // `(2^64 - 1) / 2048 == 2^53 - 1 <= 2^53`.
        if (div !== null && div >= 2048n) return true;
        return isUInt64ExactInF64(host, e.args[0]!, visitedLocals);
      }
      if (e.fn === "bigint.mod" && e.args.length === 2) {
        const mod = bigintLiteralValue(e.args[1]!);
        if (mod !== null && mod >= 1n && mod <= U64_F64_EXACT_MAX + 1n) return true;
        return isUInt64ExactInF64(host, e.args[0]!, visitedLocals);
      }
      if (e.fn === "bigint.fromF64" && e.args.length === 1) {
        const arg = e.args[0]!;
        const r = host.integerRanges.get(arg);
        if (r !== null && r !== undefined && r.min >= 0 && r.max <= Number.MAX_SAFE_INTEGER) {
          return true;
        }
        if (arg.kind === "bin" && arg.op === ">>>") return true;
        if (
          arg.kind === "bytesIntrinsic" &&
          arg.method === "get" &&
          arg.receiver.type.kind === "bytes"
        ) {
          const elem = arg.receiver.type.elem;
          return elem === "u8" || elem === "u8c" || elem === "u16" || elem === "u32";
        }
        return false;
      }
      return false;
    }
    default:
      return false;
  }
}

function findSingleConstLocalInit(host: LlvmEmitterContext, localId: string): IrExpr | null {
  for (const stmt of host.currentFunctionBody) {
    if (stmt.kind === "varDecl" && stmt.localId === localId && stmt.init !== null) {
      return stmt.init;
    }
  }
  return null;
}

/** Signed LLVM i64 literal spelling of an unsigned 64-bit value. */
export function u64Const(value: bigint): string {
  return BigInt.asIntN(64, value).toString();
}

const BIGINT_FOLD_LIMIT = 1n << 128n;

function withinBigIntFoldLimit(v: bigint): boolean {
  return v >= -BIGINT_FOLD_LIMIT && v <= BIGINT_FOLD_LIMIT;
}

/** Evaluate a pure compile-time BigInt arithmetic/bitwise expression (literals,
 * unary `-`/`~`, binary `+`/`-`/`*`/`&`/`|`/`^`/`<<`/`>>`, and references to
 * earlier single-write constant BigInt globals). Returns `null` for non-constant
 * expressions, narrowing calls, or huge shifts/magnitudes. */
function evalConstantBigIntExpr(
  expr: IrExpr,
  resolveGlobal: (id: string) => bigint | null,
): bigint | null {
  const lit = bigintLiteralValue(expr);
  if (lit !== null) return withinBigIntFoldLimit(lit) ? lit : null;
  if (expr.kind === "varRef") {
    return expr.type.kind === "bigint" ? resolveGlobal(expr.localId) : null;
  }
  if (expr.kind !== "libCall") return null;
  if (expr.args.length === 1) {
    const a = evalConstantBigIntExpr(expr.args[0]!, resolveGlobal);
    if (a === null) return null;
    if (expr.fn === "bigint.neg") {
      const r = -a;
      return withinBigIntFoldLimit(r) ? r : null;
    }
    if (expr.fn === "bigint.not") {
      const r = ~a;
      return withinBigIntFoldLimit(r) ? r : null;
    }
    return null;
  }
  if (expr.args.length === 2) {
    const a = evalConstantBigIntExpr(expr.args[0]!, resolveGlobal);
    if (a === null) return null;
    const b = evalConstantBigIntExpr(expr.args[1]!, resolveGlobal);
    if (b === null) return null;
    let r: bigint;
    switch (expr.fn) {
      case "bigint.add":
        r = a + b;
        break;
      case "bigint.sub":
        r = a - b;
        break;
      case "bigint.mul":
        r = a * b;
        break;
      case "bigint.and":
        r = a & b;
        break;
      case "bigint.or":
        r = a | b;
        break;
      case "bigint.xor":
        r = a ^ b;
        break;
      case "bigint.shl":
        if (b < 0n || b > 64n) return null;
        r = a << b;
        break;
      case "bigint.shr":
        if (b < 0n || b > 128n) return null;
        r = a >> b;
        break;
      default:
        return null;
    }
    return withinBigIntFoldLimit(r) ? r : null;
  }
  return null;
}

/** Module bindings declared UInt64 that hold a UInt64 whenever they hold a
 * value. Such a binding is stored as a BigInt and no store into it narrows,
 * so the declaration alone proves nothing: it must be immutable, and its one
 * write in the program must store a UInt64 (a literal or pure constant
 * expression in range, or a narrowing). Reads that can run before that write
 * carry the frontend's initialization flag or TDZ sentinel, and those bindings
 * are left out.
 *
 * Each binding maps to its word when that one write stores a literal or pure
 * constant expression in `[0, 2^64 - 1]`: every read sees that word, so
 * emitUInt64 uses the word where a word is wanted instead of loading and
 * unboxing the BigInt. The initializer still stores the BigInt, and every
 * other read loads it. A narrowing maps to null. */
export function findUInt64Globals(mod: IrModule, nodes: IrNodeIndex): Map<string, bigint | null> {
  const declared = new Set<string>();
  // The contract records a module binding as `\0<global id>`.
  for (const key of mod.contracts?.uint64Locals ?? [])
    if (key.startsWith("\0")) declared.add(key.slice(1));
  const immutableBigInts = new Set<string>();
  let hasDeclaredCandidate = false;
  for (const g of mod.globals ?? []) {
    if (!g.mutable && g.tdz !== true && g.initFlag === undefined && g.type.kind === "bigint") {
      immutableBigInts.add(g.id);
      if (declared.has(g.id)) hasDeclaredCandidate = true;
    }
  }
  if (!hasDeclaredCandidate) return new Map();
  const writes = new Map<string, number>();
  const inits = new Map<string, IrExpr | null>();
  const write = (id: string, value: IrExpr | null): void => {
    if (!immutableBigInts.has(id)) return;
    writes.set(id, (writes.get(id) ?? 0) + 1);
    inits.set(id, value);
  };
  const scan = nodes.scan(LOCAL_BINDING_KINDS);
  for (const fn of mod.functions) {
    // Every node other than a read that names the binding is a write.
    eachNodeOfKinds(fn, scan, (node) => {
      if (node.kind === "assign") write(node.localId, node.value);
      else if (node.kind === "varDecl") write(node.localId, node.init);
      else if (node.kind !== "varRef" && "localId" in node && typeof node.localId === "string")
        write(node.localId, null);
    });
  }
  const evalCache = new Map<string, bigint | null>();
  const resolving = new Set<string>();
  const resolveGlobal = (id: string): bigint | null => {
    const cached = evalCache.get(id);
    if (cached !== undefined) return cached;
    if (resolving.has(id) || writes.get(id) !== 1) return null;
    const init = inits.get(id);
    if (init === undefined || init === null) return null;
    resolving.add(id);
    const value = evalConstantBigIntExpr(init, resolveGlobal);
    resolving.delete(id);
    evalCache.set(id, value);
    return value;
  };
  const held = new Map<string, bigint | null>();
  for (const id of immutableBigInts) {
    if (!declared.has(id) || writes.get(id) !== 1) continue;
    const value = inits.get(id);
    if (value === undefined || value === null) continue;
    const word = resolveGlobal(id);
    if (word !== null ? word >= 0n && word <= U64_MAX : isUInt64Value(value, () => null))
      held.set(id, word);
  }
  return held;
}

/** Local bindings of `fn` stored as unboxed `i64` slots: explicit UInt64
 * contract locals/params plus unannotated locals whose every write is
 * statically proven an exact UInt64 and whose reads do not regress boxing. */
export function findUInt64Locals(
  fn: IrFunction,
  mod: IrModule,
  host?: LlvmEmitterContext,
  excluded?: ReadonlySet<string>,
): Set<string> {
  const declared = new Set<string>();
  if (fn.async || fn.generator) return declared;
  const list = mod.contracts?.uint64Locals;
  const params = mod.contracts?.uint64Params;
  const allowed = new Set<string>([...(list ?? []), ...(params ?? [])]);
  const captured = new Set(
    [...(fn.captures ?? []), ...(fn.classCaptures ?? [])].map((c) => c.localId),
  );
  for (const local of fn.locals) {
    if (local.type.kind !== "bigint" || local.boxed || local.tdz) continue;
    if (captured.has(local.id)) continue;
    if (allowed.has(`${fn.name}\0${local.id}`)) declared.add(local.id);
  }
  if (host === undefined) return declared;

  const below64 = (count: IrExpr): boolean => shiftCountBelow64(host, count);
  const externalLeaf = (e: IrExpr): UInt64Mode | null =>
    e.kind === "varRef" && host.uint64Globals.has(e.localId)
      ? "exact"
      : uint64ExternalLeaf(host, e);
  const { inferred, writes } = inferExactUInt64Locals(
    fn,
    declared,
    externalLeaf,
    below64,
    excluded,
  );
  if (inferred.size === 0) return declared;

  // Record minimum write loop depth and whether every write is a constant
  // literal (immortal static when boxed, so boxing at reads would allocate
  // where keeping the binding boxed allocates nothing).
  const minWriteDepth = new Map<string, number>();
  const noteWriteDepth = (id: string, depth: number): void => {
    if (!inferred.has(id)) return;
    const prev = minWriteDepth.get(id);
    if (prev === undefined || depth < prev) minWriteDepth.set(id, depth);
  };
  const walkWriteDepthStmt = (s: IrStmt, depth: number): void => {
    if (s.kind === "varDecl") {
      if (s.init !== null) {
        noteWriteDepth(s.localId, depth);
        walkWriteDepthExpr(s.init, depth);
      }
      return;
    }
    if (s.kind === "assign") {
      noteWriteDepth(s.localId, depth);
      walkWriteDepthExpr(s.value, depth);
      return;
    }
    if (s.kind === "for") {
      if (s.init) walkWriteDepthStmt(s.init, depth);
      if (s.cond) walkWriteDepthExpr(s.cond, depth + 1);
      if (s.update) walkWriteDepthStmt(s.update, depth + 1);
      for (const child of s.body) walkWriteDepthStmt(child, depth + 1);
      return;
    }
    if (s.kind === "while" || s.kind === "doWhile") {
      walkWriteDepthExpr(s.cond, depth + 1);
      for (const child of s.body) walkWriteDepthStmt(child, depth + 1);
      return;
    }
    if (s.kind === "forOf") {
      walkWriteDepthExpr(s.iterable, depth);
      for (const child of s.body) walkWriteDepthStmt(child, depth + 1);
      return;
    }
    everyStmtChild(
      s,
      (e) => {
        walkWriteDepthExpr(e, depth);
        return true;
      },
      (st) => {
        walkWriteDepthStmt(st, depth);
        return true;
      },
    );
  };
  const walkWriteDepthExpr = (e: IrExpr, depth: number): void => {
    if (e.kind === "assignExpr") noteWriteDepth(e.localId, depth);
    everyExprChild(
      e,
      (child) => {
        walkWriteDepthExpr(child, depth);
        return true;
      },
      (st) => {
        walkWriteDepthStmt(st, depth);
        return true;
      },
    );
  };
  for (const s of fn.body) walkWriteDepthStmt(s, 0);

  const allLiteralWrites = new Map<string, boolean>();
  for (const id of inferred) {
    const list = writes.get(id)!;
    allLiteralWrites.set(
      id,
      list.every((rhs) => bigintLiteralValue(rhs) !== null),
    );
  }

  // Profitability fixpoint: keep an inferred local unboxed when all of its
  // reads stay in unboxed UInt64 contexts, or when it comes from a non-literal
  // unboxed producer and has at most one boxed read outside deeper loops.
  let changed = true;
  while (changed && inferred.size > 0) {
    changed = false;
    const isActive = (id: string): boolean => declared.has(id) || inferred.has(id);
    const exprLeaf = (e: IrExpr): UInt64Mode | null =>
      (e.kind === "varRef" || e.kind === "assignExpr") && isActive(e.localId)
        ? "exact"
        : uint64ExternalLeaf(host, e);
    const emitLeaf = (e: IrExpr): UInt64Mode | null =>
      e.kind === "varRef" && host.uint64Globals.has(e.localId) ? "exact" : exprLeaf(e);
    const isU64Expr = (e: IrExpr): boolean => uint64Mode(e, exprLeaf, below64) === "exact";
    const canCompare = (e: IrExpr): boolean => isU64Expr(e) || bigintLiteralValue(e) !== null;
    const emitMode = (e: IrExpr): UInt64Mode | null => uint64Mode(e, emitLeaf, below64);

    const boxedReads = new Map<string, number>();
    const boxedInDeeperLoop = new Set<string>();
    const noteRead = (id: string, depth: number, inU64: boolean): void => {
      if (inU64 || !inferred.has(id)) return;
      boxedReads.set(id, (boxedReads.get(id) ?? 0) + 1);
      if (depth > (minWriteDepth.get(id) ?? 0)) boxedInDeeperLoop.add(id);
    };

    const walkStmt = (s: IrStmt, depth: number): void => {
      switch (s.kind) {
        case "varDecl":
          if (s.init !== null) walkExpr(s.init, depth, isActive(s.localId));
          return;
        case "assign":
          walkExpr(s.value, depth, isActive(s.localId));
          return;
        case "return":
          if (s.value !== null) walkExpr(s.value, depth, host.currentUInt64Result);
          return;
        case "for":
          if (s.init) walkStmt(s.init, depth);
          if (s.cond) walkExpr(s.cond, depth + 1, false);
          if (s.update) walkStmt(s.update, depth + 1);
          for (const child of s.body) walkStmt(child, depth + 1);
          return;
        case "while":
        case "doWhile":
          walkExpr(s.cond, depth + 1, false);
          for (const child of s.body) walkStmt(child, depth + 1);
          return;
        case "forOf":
          walkExpr(s.iterable, depth, false);
          for (const child of s.body) walkStmt(child, depth + 1);
          return;
        default:
          everyStmtChild(
            s,
            (e) => {
              walkExpr(e, depth, false);
              return true;
            },
            (st) => {
              walkStmt(st, depth);
              return true;
            },
          );
      }
    };

    const walkExpr = (e: IrExpr, depth: number, inU64: boolean): void => {
      switch (e.kind) {
        case "varRef":
          noteRead(e.localId, depth, inU64);
          return;
        case "assignExpr":
          walkExpr(e.value, depth, isActive(e.localId));
          return;
        case "ternary": {
          walkExpr(e.cond, depth, false);
          const armsInU64 = inU64 && emitMode(e) !== null;
          walkExpr(e.then, depth, armsInU64);
          walkExpr(e.else_, depth, armsInU64);
          return;
        }
        case "call": {
          const abi = host.int32Abis.get(e.callee);
          for (let i = 0; i < e.args.length; i++) {
            walkExpr(e.args[i]!, depth, abi?.uint64Params?.[i] === true);
          }
          return;
        }
        case "new": {
          const abi = host.int32Abis.get(`%${e.className}.constructor`);
          for (let i = 0; i < e.args.length; i++) {
            walkExpr(e.args[i]!, depth, abi?.uint64Params?.[i + 1] === true);
          }
          return;
        }
        case "intrinsic": {
          if (e.name === "experimental.popcnt64" || e.name === "experimental.ctz64") {
            for (let i = 0; i < e.args.length; i++) walkExpr(e.args[i]!, depth, i === 0);
            return;
          }
          break;
        }
        case "libCall": {
          if (inU64) {
            if (e.fn === "bigint.asUintN" && narrowedBits(e) !== null) {
              walkExpr(e.args[0]!, depth, false);
              walkExpr(e.args[1]!, depth, true);
              return;
            }
            if (emitMode(e) !== null) {
              if (
                e.fn === "bigint.add" ||
                e.fn === "bigint.sub" ||
                e.fn === "bigint.mul" ||
                e.fn === "bigint.and" ||
                e.fn === "bigint.or" ||
                e.fn === "bigint.xor" ||
                e.fn === "bigint.div" ||
                e.fn === "bigint.mod"
              ) {
                for (const arg of e.args) walkExpr(arg, depth, true);
                return;
              }
              if (e.fn === "bigint.shl" || e.fn === "bigint.shr") {
                walkExpr(e.args[0]!, depth, true);
                walkExpr(e.args[1]!, depth, bigintLiteralValue(e.args[1]!) === null);
                return;
              }
              if (e.fn === "bigint.not") {
                walkExpr(e.args[0]!, depth, true);
                return;
              }
              for (const arg of e.args) walkExpr(arg, depth, false);
              return;
            }
          }
          // Boxed-position libCalls that emitUInt64LibCall intercepts without boxing.
          if (
            (e.fn === "bigint.toF64" || e.fn === "bigint.truthy") &&
            e.args.length === 1 &&
            isU64Expr(e.args[0]!)
          ) {
            walkExpr(e.args[0]!, depth, true);
            return;
          }
          if (
            (e.fn === "bigint.eq" || e.fn === "bigint.cmp") &&
            e.args.length === 2 &&
            (isU64Expr(e.args[0]!) || isU64Expr(e.args[1]!)) &&
            canCompare(e.args[0]!) &&
            canCompare(e.args[1]!)
          ) {
            walkExpr(e.args[0]!, depth, true);
            walkExpr(e.args[1]!, depth, true);
            return;
          }
          if (
            !host.mod.workers &&
            e.fn === "bigint.dataViewSet" &&
            e.args.length === 4 &&
            (isU64Expr(e.args[2]!) ||
              bigintLiteralValue(e.args[2]!) !== null ||
              host.currentCheckFree)
          ) {
            for (let i = 0; i < e.args.length; i++) walkExpr(e.args[i]!, depth, i === 2);
            return;
          }
          if (
            !host.mod.workers &&
            e.fn === "bigint.bufferWrite" &&
            e.args.length === 5 &&
            e.args[3]?.kind === "boolLit" &&
            e.args[3].value === false &&
            (isU64Expr(e.args[1]!) ||
              (() => {
                const lit = bigintLiteralValue(e.args[1]!);
                return lit !== null && lit >= 0n && lit <= U64_MAX;
              })())
          ) {
            for (let i = 0; i < e.args.length; i++) walkExpr(e.args[i]!, depth, i === 1);
            return;
          }
          for (const arg of e.args) walkExpr(arg, depth, false);
          return;
        }
        default:
          break;
      }
      everyExprChild(
        e,
        (child) => {
          walkExpr(child, depth, false);
          return true;
        },
        (st) => {
          walkStmt(st, depth);
          return true;
        },
      );
    };

    for (const s of fn.body) walkStmt(s, 0);
    for (const id of inferred) {
      const boxed = boxedReads.get(id) ?? 0;
      if (
        boxed > 0 &&
        (allLiteralWrites.get(id) === true || boxedInDeeperLoop.has(id) || boxed > 1)
      ) {
        inferred.delete(id);
        changed = true;
      }
    }
  }

  for (const id of inferred) declared.add(id);
  return declared;
}

/** The mode of `BigInt(number)`: exact when `number` is proven a
 * non-negative integer, wrap when it is proven an integer that may be
 * negative (its `i64` is the value mod 2^64), and none otherwise: a fraction
 * throws, and the runtime converts a wide number. Proven means a constant,
 * an expression with an integer range, or an element of integer bytes read
 * in bounds. */
function conversionMode(host: LlvmEmitterContext, number: IrExpr): UInt64Mode | null {
  if (number.kind === "numLit") {
    if (!Number.isSafeInteger(number.value)) return null;
    return number.value >= 0 ? "exact" : "wrap";
  }
  if (
    number.kind === "bytesIntrinsic" &&
    number.method === "get" &&
    number.receiver.type.kind === "bytes"
  ) {
    const elem = number.receiver.type.elem;
    if (!isIntegerBytesElem(elem) || !host.bytesBounds.has(number)) return null;
    return elem === "i8" || elem === "i16" || elem === "i32" ? "wrap" : "exact";
  }
  const range = host.integerRanges.get(number);
  if (range == null || !Number.isSafeInteger(range.min) || !Number.isSafeInteger(range.max))
    return null;
  return range.min >= 0 ? "exact" : "wrap";
}

/** Whether a shift count `BigInt(number)` is proven an integer in [0, 63]:
 * a left shift by it stays in 64 bits. */
function shiftCountBelow64(host: LlvmEmitterContext, count: IrExpr): boolean {
  const number =
    count.kind === "libCall" && count.fn === "bigint.fromF64" && count.args.length === 1
      ? count.args[0]!
      : count.kind === "call" &&
          count.callee.startsWith("%bigint.scalar.") &&
          count.args.length === 1
        ? matchNanCodedNumberArg(count.args[0]!)
        : null;
  if (number === null) return false;
  if (number.kind === "numLit")
    return Number.isInteger(number.value) && number.value >= 0 && number.value <= 63;
  const range = host.integerRanges.get(number);
  return range != null && range.min >= 0 && range.max <= 63;
}

/** The mode of a non-local leaf of the trees ir/uint64-trees.ts classifies:
 * a member read, a call, or a conversion `BigInt(number)`. */
function uint64ExternalLeaf(host: LlvmEmitterContext, e: IrExpr): UInt64Mode | null {
  switch (e.kind) {
    case "recordGet":
      return isUnboxedUInt64Get(host, e) ? "exact" : null;
    case "call": {
      if (host.int32Abis.get(e.callee)?.uint64Result === true) return "exact";
      // `BigInt(expr)`, lowered through `%bigint.scalar.*(union)`.
      const arg = e.args[0];
      if (!e.callee.startsWith("%bigint.scalar.") || e.args.length !== 1 || arg === undefined)
        return null;
      // An element of unsigned bytes, read in bounds.
      if (arg.kind === "call" && arg.callee.startsWith("%bytes.idxOr.")) {
        const bytes = arg.args[0]?.type;
        return bytes?.kind === "bytes" &&
          (bytes.elem === "u8" ||
            bytes.elem === "u8c" ||
            bytes.elem === "u16" ||
            bytes.elem === "u32") &&
          host.bytesBounds.has(arg)
          ? "exact"
          : null;
      }
      const number = matchNanCodedNumberArg(arg);
      return number === null ? null : conversionMode(host, number);
    }
    case "libCall":
      return e.fn === "bigint.fromF64" && e.args.length === 1
        ? conversionMode(host, e.args[0]!)
        : null;
    default:
      return null;
  }
}

/** The mode of a leaf of the trees ir/uint64-trees.ts classifies: a
 * variable read, a member read, a call, or a conversion `BigInt(number)`. */
function uint64Leaf(host: LlvmEmitterContext, e: IrExpr): UInt64Mode | null {
  if (e.kind === "varRef") {
    if (host.uint64Locals.has(e.localId)) return "exact";
    if (typeof host.uint64Globals.get(e.localId) === "bigint") return "exact";
    return null;
  }
  if (e.kind === "assignExpr") {
    return host.uint64Locals.has(e.localId) ? "exact" : null;
  }
  return uint64ExternalLeaf(host, e);
}

/** Whether `e` is evaluated in an `i64` and the result is its value: a
 * UInt64 local, member or result, or an operator tree over them that
 * cannot leave 64 bits (ir/uint64-trees.ts, the exact mode). A tree that
 * may wrap (`u + 1n`) is not one: it is evaluated in 64 bits only where
 * emitUInt64 stores it into a declared UInt64 or narrows it. */
export function isUInt64Expr(host: LlvmEmitterContext, e: IrExpr): boolean {
  return (
    uint64Mode(
      e,
      (leaf) => uint64Leaf(host, leaf),
      (count) => shiftCountBelow64(host, count),
    ) === "exact"
  );
}

/** Box an unboxed unsigned `i64` into a frame-owned `%ScrBigInt*`. */
export function boxUInt64(host: LlvmEmitterContext, i64Val: string, type: IrType): LlValue {
  host.declare(`declare ptr @scr_bigint_from_mag64(i64, i1 zeroext)`);
  const boxed = host.B.tmp();
  host.B.line(`${boxed} = call ptr @scr_bigint_from_mag64(i64 ${i64Val}, i1 zeroext false)`);
  return host.own({ name: boxed, type });
}

/** Unbox a `%ScrBigInt*` into its low 64-bit unsigned `i64`. */
export function unboxUInt64(host: LlvmEmitterContext, ptrVal: string): string {
  host.declare(`declare i64 @scr_bigint_to_u64(ptr)`);
  const out = host.B.tmp();
  host.B.line(`${out} = call i64 @scr_bigint_to_u64(ptr ${ptrVal})`);
  return out;
}

/** The runtime's error kinds (scr_error.h ScrErrorKind) a UInt64 operation throws. */
const ERROR_KIND = { TypeError: 1, RangeError: 2 } as const;

/** Throw a TypeError or RangeError and unwind the current frame. The message
 * is C text with its byte length (scr_throw_error_msg). */
function emitNamedThrow(
  host: LlvmEmitterContext,
  kind: keyof typeof ERROR_KIND,
  message: string,
): void {
  host.declare(`declare void @scr_throw_error_msg(i32, ptr, ${host.sizeType})`);
  host.B.line(
    `call void @scr_throw_error_msg(i32 ${ERROR_KIND[kind]}, ptr ${host.cstr(message)}, ${host.sizeType} ${Buffer.byteLength(message, "utf8")})`,
  );
  host.emitUnwind();
}

/** Convert an emitted numeric `LlValue` to an unboxed `i64` without boxing. */
function numberToUInt64(host: LlvmEmitterContext, val: LlValue, expr: IrExpr): string {
  const B = host.B;
  const int = exactInteger(host, val, expr);
  if (int !== null) {
    if (int.type === "i64") return int.name;
    const wide = B.tmp();
    const ext = !int.signed || int.range.min >= 0 ? "zext" : "sext";
    B.line(`${wide} = ${ext} i32 ${int.name} to i64`);
    return wide;
  }
  if (val.nanInteger !== undefined && val.ordered === "true") return val.nanInteger;
  if (val.uint32 !== undefined) {
    // Unsigned bitwise (`>>>`) or integer typed-array element read already holds the exact u32 bits.
    if (
      (expr.kind === "bin" && expr.op === ">>>") ||
      (expr.kind === "bytesIntrinsic" &&
        expr.method === "get" &&
        expr.receiver.type.kind === "bytes" &&
        isIntegerBytesElem(expr.receiver.type.elem))
    ) {
      const signed =
        expr.kind === "bytesIntrinsic" &&
        expr.receiver.type.kind === "bytes" &&
        (expr.receiver.type.elem === "i8" ||
          expr.receiver.type.elem === "i16" ||
          expr.receiver.type.elem === "i32");
      const wide = B.tmp();
      B.line(`${wide} = ${signed ? "sext" : "zext"} i32 ${val.uint32} to i64`);
      return wide;
    }
    if (
      expr.kind === "bin" &&
      (expr.op === "|" ||
        expr.op === "&" ||
        expr.op === "^" ||
        expr.op === "<<" ||
        expr.op === ">>")
    ) {
      const wide = B.tmp();
      B.line(`${wide} = sext i32 ${val.uint32} to i64`);
      return wide;
    }
  }
  if (val.nanInteger !== undefined && val.ordered !== undefined) return val.nanInteger;
  // The number is a proven integer (conversionMode), possibly negative: its
  // signed conversion is the value mod 2^64, and never poison.
  const out = B.tmp();
  B.line(`${out} = fptosi double ${val.name} to i64`);
  return out;
}

/** Match the frontend's NaN-coded `BigInt(local)` wrapper:
 * `ternary(libCall("num.isNaN", [inner]), unionWrap(unitLit("undefined")), unionWrap(inner))`
 * (or with branches swapped). */
function matchNanCodedNumberArg(e: IrExpr): IrExpr | null {
  if (e.kind !== "ternary") return null;
  if (e.cond.kind !== "libCall" || e.cond.fn !== "num.isNaN" || e.cond.args.length !== 1)
    return null;
  const inner = e.cond.args[0]!;
  if (
    e.then.kind === "unionWrap" &&
    e.then.value.kind === "unitLit" &&
    e.then.value.unit === "undefined" &&
    e.else_.kind === "unionWrap" &&
    e.else_.value.type.kind === "f64"
  ) {
    return e.else_.value;
  }
  void inner;
  return null;
}

/** Emit `BigInt(counts[i])` where `arg` is `%bytes.idxOr.*(bytes, idx)`. */
function emitBytesIdxOrToUInt64(
  host: LlvmEmitterContext,
  idxOrCall: Extract<IrExpr, { kind: "call" }>,
): string | null {
  if (idxOrCall.args.length !== 2) return null;
  const bytesExpr = idxOrCall.args[0]!;
  const idxExpr = idxOrCall.args[1]!;
  if (bytesExpr.type.kind !== "bytes") return null;
  const elem = bytesExpr.type.elem;
  const B = host.B;
  const recv = host.canBorrowCallArgument(bytesExpr)
    ? host.emitReadReceiver(bytesExpr)
    : host.emitExpr(bytesExpr);
  noteBytesReceiver(host, bytesExpr, recv.name);
  const idx = host.emitExpr(idxExpr);
  const inBounds = host.bytesBounds.has(idxOrCall);
  const owned = host.bytesOwned.has(idxOrCall);
  const scope = host.bytesAliasScopes.get(idxOrCall) ?? "";
  if (
    inBounds &&
    (alwaysExactInteger(host, idx, exactInteger(host, idx, idxExpr)) !== null ||
      host.currentCheckFree)
  ) {
    const loaded = host.emitBytesGet(elem, recv.name, idx, idxExpr, true, false, owned, scope);
    if (loaded.uint32 !== undefined) {
      const signed = elem === "i8" || elem === "i16" || elem === "i32";
      const wide = B.tmp();
      B.line(`${wide} = ${signed ? "sext" : "zext"} i32 ${loaded.uint32} to i64`);
      return wide;
    }
    const out = B.tmp();
    B.line(`${out} = fptoui double ${loaded.name} to i64`);
    return out;
  }
  // Not proven in-bounds: check bounds inline, throw Node's TypeError on OOB.
  const loaded = host.emitBytesGet(elem, recv.name, idx, idxExpr, inBounds, true, owned, scope);
  const ordered =
    loaded.ordered ??
    (() => {
      const t = B.tmp();
      B.line(`${t} = fcmp ord double ${loaded.name}, 0.0`);
      return t;
    })();
  if (ordered !== "true") {
    host.declare(`declare i1 @llvm.expect.i1(i1, i1)`);
    const exp = B.tmp();
    B.line(`${exp} = call i1 @llvm.expect.i1(i1 ${ordered}, i1 true)`);
    const ok = B.newLabel("u64.bytes.ok");
    const oob = B.newLabel("u64.bytes.oob");
    B.condBr(exp, ok, oob);
    B.startBlock(oob);
    emitNamedThrow(host, "TypeError", "Cannot convert undefined to a BigInt");
    B.startBlock(ok);
  }
  if (loaded.nanInteger !== undefined) return loaded.nanInteger;
  if (loaded.uint32 !== undefined) {
    const signed = elem === "i8" || elem === "i16" || elem === "i32";
    const wide = B.tmp();
    B.line(`${wide} = ${signed ? "sext" : "zext"} i32 ${loaded.uint32} to i64`);
    return wide;
  }
  const out = B.tmp();
  B.line(`${out} = fptoui double ${loaded.name} to i64`);
  return out;
}

/** Whether `e` is a signed 64-bit DataView or Buffer read (`getBigInt64`,
 * `readBigInt64LE`, `readBigInt64BE`) eligible for direct `load i64`. */
function isSignedInt64BytesRead(host: LlvmEmitterContext, e: IrExpr): e is LibCallExpr {
  return (
    !host.mod.workers &&
    e.kind === "libCall" &&
    (e.fn === "bigint.dataViewGet" || e.fn === "bigint.bufferRead") &&
    e.args.length === 4 &&
    e.args[2]?.kind === "boolLit" &&
    e.args[2].value === true
  );
}

/** Emit an unboxed 64-bit little/big-endian read from a DataView or Buffer
 * (`bigint.dataViewGet` / `bigint.bufferRead`) as a direct `load i64`
 * (+ `llvm.bswap.i64` for big-endian), falling back to the runtime call
 * only on out-of-bounds offsets. */
function emitBytesRead64(host: LlvmEmitterContext, e: LibCallExpr, signed: boolean): string | null {
  if (host.mod.workers) return null;
  if ((e.fn !== "bigint.dataViewGet" && e.fn !== "bigint.bufferRead") || e.args.length !== 4)
    return null;
  if (e.args[2]?.kind !== "boolLit" || e.args[2].value !== signed) return null;
  const B = host.B;
  const size = host.sizeType;
  const recvExpr = e.args[0]!;
  const offExpr = e.args[1]!;
  const leExpr = e.args[3]!;
  const recv = host.canBorrowCallArgument(recvExpr)
    ? host.emitReadReceiver(recvExpr)
    : host.emitExpr(recvExpr);
  noteBytesReceiver(host, recvExpr, recv.name);
  const off = host.emitExpr(offExpr);
  const leConst =
    leExpr.kind === "boolLit" ? (leExpr.value ? "true" : "false") : host.emitExpr(leExpr).name;
  const signConst = signed ? "true" : "false";
  const integer = exactInteger(host, off, offExpr);
  const emitLoad64 = (idxSize: string): string => {
    const outerScope = host.bytesAccessScope;
    host.bytesAccessScope = host.bytesAliasScopes.get(e) ?? outerScope;
    try {
      const data = host.emitBytesData(recv.name);
      const addr = B.tmp();
      const raw = B.tmp();
      B.line(`${addr} = getelementptr inbounds i8, ptr ${data}, ${size} ${idxSize}`);
      B.line(`${raw} = load i64, ptr ${addr}, align 1${bytesElementAlias(host)}`);
      if (leConst === "true") return raw;
      host.declare(`declare i64 @llvm.bswap.i64(i64)`);
      const swapped = B.tmp();
      B.line(`${swapped} = call i64 @llvm.bswap.i64(i64 ${raw})`);
      if (leConst === "false") return swapped;
      const sel = B.tmp();
      B.line(`${sel} = select i1 ${leConst}, i64 ${raw}, i64 ${swapped}`);
      return sel;
    } finally {
      host.bytesAccessScope = outerScope;
    }
  };
  if ((integer !== null || host.currentCheckFree) && host.bytesBounds.has(e)) {
    const wide = integer ? widenInteger(host, integer) : provenOffsetIndex(host, off);
    const idx = size === "i64" ? wide : B.tmp();
    if (size !== "i64") B.line(`${idx} = trunc i64 ${wide} to ${size}`);
    return emitLoad64(idx);
  }
  if (integer === null) {
    // Non-integer offset: preserve full runtime ToIndex / RangeError semantics.
    const sym =
      e.fn === "bigint.dataViewGet" ? "scr_bigint_dataview_get" : "scr_bigint_buffer_read";
    host.declare(`declare ptr @${sym}(ptr, double, i1 zeroext, i1 zeroext)`);
    const boxed = B.tmp();
    B.line(
      `${boxed} = call ptr @${sym}(ptr ${recv.name}, double ${off.name}, i1 zeroext ${signConst}, i1 zeroext ${leConst})`,
    );
    host.emitPendingCheck();
    const val = unboxUInt64(host, boxed);
    host.declare(`declare void @scr_bigint_release(ptr)`);
    B.line(`call void @scr_bigint_release(ptr ${boxed})`);
    return val;
  }
  const lenPtr = B.tmp();
  const len = B.tmp();
  const room = B.tmp();
  const cap = B.tmp();
  B.line(`${lenPtr} = getelementptr inbounds %ScrBytes, ptr ${recv.name}, i64 0, i32 1`);
  B.line(`${len} = load ${size}, ptr ${lenPtr}${bytesHeaderAlias(host)}`);
  B.line(`${room} = icmp uge ${size} ${len}, 8`);
  B.line(`${cap} = sub ${size} ${len}, 8`);
  const wide = widenInteger(host, integer);
  const wideCap = size === "i64" ? cap : B.tmp();
  if (size !== "i64") B.line(`${wideCap} = zext ${size} ${cap} to i64`);
  const fits = B.tmp();
  let ok = B.tmp();
  B.line(`${fits} = icmp ule i64 ${wide}, ${wideCap}`);
  B.line(`${ok} = and i1 ${room}, ${fits}`);
  if (e.fn === "bigint.dataViewGet" && integer.range.max > Number.MAX_SAFE_INTEGER) {
    const safe = B.tmp();
    const both = B.tmp();
    B.line(`${safe} = icmp ule i64 ${wide}, ${Number.MAX_SAFE_INTEGER}`);
    B.line(`${both} = and i1 ${ok}, ${safe}`);
    ok = both;
  }
  host.declare(`declare i1 @llvm.expect.i1(i1, i1)`);
  const exp = B.tmp();
  B.line(`${exp} = call i1 @llvm.expect.i1(i1 ${ok}, i1 true)`);
  const fastLbl = B.newLabel("u64.read.fast");
  const slowLbl = B.newLabel("u64.read.slow");
  const doneLbl = B.newLabel("u64.read.done");
  B.condBr(exp, fastLbl, slowLbl);
  B.startBlock(fastLbl);
  const idx = size === "i64" ? wide : B.tmp();
  if (size !== "i64") B.line(`${idx} = trunc i64 ${wide} to ${size}`);
  const fastVal = emitLoad64(idx);
  const fastEnd = B.currentLabel();
  B.br(doneLbl);
  B.startBlock(slowLbl);
  const sym = e.fn === "bigint.dataViewGet" ? "scr_bigint_dataview_get" : "scr_bigint_buffer_read";
  host.declare(`declare ptr @${sym}(ptr, double, i1 zeroext, i1 zeroext)`);
  const boxed = B.tmp();
  B.line(
    `${boxed} = call ptr @${sym}(ptr ${recv.name}, double ${off.name}, i1 zeroext ${signConst}, i1 zeroext ${leConst})`,
  );
  host.emitPendingCheck();
  const slowVal = unboxUInt64(host, boxed);
  host.declare(`declare void @scr_bigint_release(ptr)`);
  B.line(`call void @scr_bigint_release(ptr ${boxed})`);
  const slowEnd = B.currentLabel();
  B.br(doneLbl);
  B.startBlock(doneLbl);
  const out = B.tmp();
  B.line(`${out} = phi i64 [ ${fastVal}, %${fastEnd} ], [ ${slowVal}, %${slowEnd} ]`);
  return out;
}

/** Emit an unboxed 64-bit little/big-endian unsigned read from a DataView or
 * Buffer (`bigint.dataViewGet` / `bigint.bufferRead`, `sign === false`). */
function emitBytesReadU64(host: LlvmEmitterContext, e: LibCallExpr): string | null {
  return emitBytesRead64(host, e, false);
}

/** Only the unboxed scalar leaves a conditional arm. Release anything the
 * conversion owned before the branch to the phi's block. */
function emitUInt64Arm(host: LlvmEmitterContext, expr: IrExpr): string {
  host.frames.push([]);
  const value = emitUInt64(host, expr);
  host.releaseTemps(host.frames.pop()!);
  return value;
}
/** The low 64 bits of a bigint expression, for a place that holds a UInt64
 * (a declared UInt64 it is stored into, or a narrowing). A tree the
 * classifier gives a mode (ir/uint64-trees.ts) is evaluated in an `i64`:
 * exactly, or mod 2^64, which the place makes the value. Any other is
 * evaluated as a BigInt and narrowed: `(u + 1n) / 2n` divides the exact
 * sum, and `x / y` of plain bigints divides them whole.
 *
 * A module binding that always holds a UInt64 (findUInt64Globals) is a leaf
 * here too. It is stored as a BigInt, so it is no UInt64 expression
 * elsewhere (isUInt64Expr), but its low 64 bits are its value: a tree over
 * it is evaluated in 64 bits and allocates nothing. One whose one store is a
 * literal is that literal's word, and its read loads nothing. */
export function emitUInt64(host: LlvmEmitterContext, e: IrExpr): string {
  const B = host.B;
  // `BigInt.asUintN(bits, x)` with `bits in 1..64` always yields the low
  // `bits` bits of `x` (two's complement for negative `x`), which matches
  // `emitUInt64(host, x)` masked to `bits` even when `x` itself evaluates
  // through the boxed BigInt path (via `scr_bigint_to_u64`).
  const asUintBits = narrowedBits(e);
  if (asUintBits !== null && e.kind === "libCall") {
    const v = emitUInt64(host, e.args[1]!);
    if (asUintBits === 64) return v;
    const masked = B.tmp();
    B.line(`${masked} = and i64 ${v}, ${u64Const((1n << BigInt(asUintBits)) - 1n)}`);
    return masked;
  }
  const leaf = (node: IrExpr): UInt64Mode | null =>
    node.kind === "varRef" && host.uint64Globals.has(node.localId)
      ? "exact"
      : uint64Leaf(host, node);
  if (uint64Mode(e, leaf, (count) => shiftCountBelow64(host, count)) === null)
    return unboxUInt64(host, host.emitExpr(e).name);
  switch (e.kind) {
    case "recordGet": {
      if (isUnboxedUInt64Get(host, e)) return emitUnboxedUInt64Get(host, e);
      break;
    }
    case "varRef": {
      if (host.uint64Locals.has(e.localId)) {
        const val = B.tmp();
        B.line(`${val} = load i64, ptr %${mangleLocal(e.localId)}`);
        return val;
      }
      // A module constant stored from a literal (findUInt64Globals).
      const word = host.uint64Globals.get(e.localId);
      if (typeof word === "bigint") return u64Const(word);
      break;
    }
    case "assignExpr": {
      if (host.uint64Locals.has(e.localId)) {
        const val = emitUInt64(host, e.value);
        B.line(`store i64 ${val}, ptr %${mangleLocal(e.localId)}`);
        return val;
      }
      break;
    }
    case "ternary": {
      const cond = host.emitExpr(e.cond);
      const thenLbl = B.newLabel("u64.then");
      const elseLbl = B.newLabel("u64.else");
      const doneLbl = B.newLabel("u64.done");
      B.condBr(cond.name, thenLbl, elseLbl);
      B.startBlock(thenLbl);
      const tv = emitUInt64Arm(host, e.then);
      const thenEnd = B.currentLabel();
      B.br(doneLbl);
      B.startBlock(elseLbl);
      const ev = emitUInt64Arm(host, e.else_);
      const elseEnd = B.currentLabel();
      B.br(doneLbl);
      B.startBlock(doneLbl);
      const res = B.tmp();
      B.line(`${res} = phi i64 [ ${tv}, %${thenEnd} ], [ ${ev}, %${elseEnd} ]`);
      return res;
    }
    case "call": {
      if (host.int32Abis.get(e.callee)?.uint64Result === true) {
        return emitCallExpr(host, e, false, false, undefined, false, true).name;
      }
      // `BigInt(expr)` lowered through `%bigint.scalar.*(union)`.
      if (e.callee.startsWith("%bigint.scalar.") && e.args.length === 1) {
        const arg = e.args[0]!;
        if (arg.kind === "call" && arg.callee.startsWith("%bytes.idxOr.")) {
          const direct = emitBytesIdxOrToUInt64(host, arg);
          if (direct !== null) return direct;
        }
        const nanArg = matchNanCodedNumberArg(arg);
        if (nanArg !== null) {
          const v = host.emitExpr(nanArg);
          const int = exactInteger(host, v, nanArg);
          if (int !== null) return numberToUInt64(host, v, nanArg);
          if (v.ordered !== "true") {
            const ord =
              v.ordered ??
              (() => {
                const t = B.tmp();
                B.line(`${t} = fcmp ord double ${v.name}, 0.0`);
                return t;
              })();
            host.declare(`declare i1 @llvm.expect.i1(i1, i1)`);
            const exp = B.tmp();
            B.line(`${exp} = call i1 @llvm.expect.i1(i1 ${ord}, i1 true)`);
            const ok = B.newLabel("u64.num.ok");
            const oob = B.newLabel("u64.num.oob");
            B.condBr(exp, ok, oob);
            B.startBlock(oob);
            emitNamedThrow(host, "TypeError", "Cannot convert undefined to a BigInt");
            B.startBlock(ok);
          }
          if (v.nanInteger !== undefined) return v.nanInteger;
          return numberToUInt64(host, v, nanArg);
        }
      }
      break;
    }
    case "libCall": {
      const lit = bigintLiteralValue(e);
      if (lit !== null && lit >= 0n && lit <= U64_MAX) return u64Const(lit);
      if (e.fn === "bigint.dataViewGet" || e.fn === "bigint.bufferRead") {
        const direct = emitBytesReadU64(host, e);
        if (direct !== null) return direct;
      }
      if (e.fn === "bigint.fromF64" && e.args.length === 1) {
        const arg = e.args[0]!;
        const v = host.emitExpr(arg);
        return numberToUInt64(host, v, arg);
      }
      if (e.fn === "bigint.asUintN" && e.args.length === 2) {
        const bits = e.args[0]?.kind === "numLit" ? e.args[0].value : null;
        if (bits !== null && Number.isInteger(bits) && bits >= 1 && bits <= 64) {
          const v = emitUInt64(host, e.args[1]!);
          if (bits === 64) return v;
          const masked = B.tmp();
          B.line(`${masked} = and i64 ${v}, ${u64Const((1n << BigInt(bits)) - 1n)}`);
          return masked;
        }
      }
      if ((e.fn === "bigint.shl" || e.fn === "bigint.shr") && e.args.length === 2) {
        const l = emitUInt64(host, e.args[0]!);
        const count = bigintLiteralValue(e.args[1]!);
        if (count !== null) {
          // A negative constant shifts the other way. The classifier admits
          // a left shift of fewer than 64 bits and any right shift.
          const bits = count < 0n ? -count : count;
          if (bits >= 64n) return "0";
          const left = (e.fn === "bigint.shl") === count >= 0n;
          const res = B.tmp();
          B.line(`${res} = ${left ? "shl" : "lshr"} i64 ${l}, ${bits}`);
          return res;
        }
        const r = emitUInt64(host, e.args[1]!);
        if (e.fn === "bigint.shl") {
          // The classifier admits a left shift by a value only when the
          // count is proven below 64, so `shl` is defined.
          const res = B.tmp();
          B.line(`${res} = shl i64 ${l}, ${r}`);
          return res;
        }
        // A right shift by a UInt64 count: `lshr` by 64 or more is poison,
        // and the value is zero.
        const masked = B.tmp();
        const shifted = B.tmp();
        const inRange = B.tmp();
        const res = B.tmp();
        B.line(`${masked} = and i64 ${r}, 63`);
        B.line(`${shifted} = lshr i64 ${l}, ${masked}`);
        B.line(`${inRange} = icmp ult i64 ${r}, 64`);
        B.line(`${res} = select i1 ${inRange}, i64 ${shifted}, i64 0`);
        return res;
      }
      const binOps: Partial<Record<string, string>> = {
        "bigint.add": "add",
        "bigint.sub": "sub",
        "bigint.mul": "mul",
        "bigint.and": "and",
        "bigint.or": "or",
        "bigint.xor": "xor",
      };
      const op = binOps[e.fn];
      if (op !== undefined && e.args.length === 2) {
        const l = emitUInt64(host, e.args[0]!);
        const r = emitUInt64(host, e.args[1]!);
        const res = B.tmp();
        B.line(`${res} = ${op} i64 ${l}, ${r}`);
        return res;
      }
      if ((e.fn === "bigint.div" || e.fn === "bigint.mod") && e.args.length === 2) {
        const l = emitUInt64(host, e.args[0]!);
        const r = emitUInt64(host, e.args[1]!);
        const nonZero = provenNonZeroBigInt(
          e.args[1]!,
          host.currentFunctionBody,
          (id) => host.currentLocals.get(id)?.boxed === true,
        );
        if (!nonZero && !host.attestedNonZeroDivisors.has(e)) {
          const isZero = B.tmp();
          B.line(`${isZero} = icmp eq i64 ${r}, 0`);
          host.declare(`declare i1 @llvm.expect.i1(i1, i1)`);
          const exp = B.tmp();
          B.line(`${exp} = call i1 @llvm.expect.i1(i1 ${isZero}, i1 false)`);
          const zeroLbl = B.newLabel("u64.divzero");
          const okLbl = B.newLabel("u64.divok");
          B.condBr(exp, zeroLbl, okLbl);
          B.startBlock(zeroLbl);
          emitNamedThrow(host, "RangeError", "Division by zero");
          B.startBlock(okLbl);
        }
        const res = B.tmp();
        B.line(`${res} = ${e.fn === "bigint.div" ? "udiv" : "urem"} i64 ${l}, ${r}`);
        return res;
      }
      if (e.fn === "bigint.not" && e.args.length === 1) {
        const v = emitUInt64(host, e.args[0]!);
        const res = B.tmp();
        B.line(`${res} = xor i64 ${v}, -1`);
        return res;
      }
      break;
    }
    default:
      break;
  }
  // Fallback: evaluate boxed bigint expression and extract low 64 bits.
  const boxed = host.emitExpr(e);
  return unboxUInt64(host, boxed.name);
}

/** Whether a bigint operand can be compared as UInt64: either a UInt64
 * expression or a constant bigint literal (even out-of-range, handled by
 * `compareUInt64`). */
function canCompareWithUInt64(host: LlvmEmitterContext, e: IrExpr): boolean {
  return isUInt64Expr(host, e) || bigintLiteralValue(e) !== null;
}

/** Emit an unboxed `bigint.cmp(l, r) <op> 0` relational comparison when at
 * least one side is a UInt64 expression (or signed 64-bit bytes read) and
 * the other is matching or a constant literal. */
export function emitUInt64Compare(
  host: LlvmEmitterContext,
  op: "<" | "<=" | ">" | ">=" | "===" | "!==",
  leftExpr: IrExpr,
  rightExpr: IrExpr,
): string | null {
  const B = host.B;
  const lI64 = isSignedInt64BytesRead(host, leftExpr);
  const rI64 = isSignedInt64BytesRead(host, rightExpr);
  if (lI64 || rI64) {
    const lLit = !lI64 ? bigintLiteralValue(leftExpr) : null;
    const rLit = !rI64 ? bigintLiteralValue(rightExpr) : null;
    if ((lI64 || lLit !== null) && (rI64 || rLit !== null)) {
      if (rLit !== null && (rLit < I64_MIN || rLit > I64_MAX)) {
        emitBytesRead64(host, leftExpr as LibCallExpr, true);
        const res =
          rLit < I64_MIN
            ? op === ">" || op === ">=" || op === "!=="
            : op === "<" || op === "<=" || op === "!==";
        return res ? "true" : "false";
      }
      if (lLit !== null && (lLit < I64_MIN || lLit > I64_MAX)) {
        emitBytesRead64(host, rightExpr as LibCallExpr, true);
        const res =
          lLit < I64_MIN
            ? op === "<" || op === "<=" || op === "!=="
            : op === ">" || op === ">=" || op === "!==";
        return res ? "true" : "false";
      }
      const l = lI64 ? emitBytesRead64(host, leftExpr, true)! : lLit!.toString();
      const r = rI64 ? emitBytesRead64(host, rightExpr, true)! : rLit!.toString();
      const preds: Record<typeof op, string> = {
        "<": "slt",
        "<=": "sle",
        ">": "sgt",
        ">=": "sge",
        "===": "eq",
        "!==": "ne",
      };
      const cmp = B.tmp();
      B.line(`${cmp} = icmp ${preds[op]} i64 ${l}, ${r}`);
      return cmp;
    }
  }
  const lU64 = isUInt64Expr(host, leftExpr);
  const rU64 = isUInt64Expr(host, rightExpr);
  if (!lU64 && !rU64) return null;
  if (!canCompareWithUInt64(host, leftExpr) || !canCompareWithUInt64(host, rightExpr)) return null;
  const lLit = !lU64 ? bigintLiteralValue(leftExpr) : null;
  const rLit = !rU64 ? bigintLiteralValue(rightExpr) : null;
  // Handle literals outside [0, 2^64 - 1] exactly (e.g. `r === -1n`).
  if (rLit !== null && (rLit < 0n || rLit > U64_MAX)) {
    emitUInt64(host, leftExpr); // preserve evaluation / side effects
    const res =
      rLit < 0n
        ? op === ">" || op === ">=" || op === "!=="
        : op === "<" || op === "<=" || op === "!==";
    return res ? "true" : "false";
  }
  if (lLit !== null && (lLit < 0n || lLit > U64_MAX)) {
    emitUInt64(host, rightExpr);
    const res =
      lLit < 0n
        ? op === "<" || op === "<=" || op === "!=="
        : op === ">" || op === ">=" || op === "!==";
    return res ? "true" : "false";
  }
  const l = emitUInt64(host, leftExpr);
  const r = emitUInt64(host, rightExpr);
  const preds: Record<typeof op, string> = {
    "<": "ult",
    "<=": "ule",
    ">": "ugt",
    ">=": "uge",
    "===": "eq",
    "!==": "ne",
  };
  const cmp = B.tmp();
  B.line(`${cmp} = icmp ${preds[op]} i64 ${l}, ${r}`);
  return cmp;
}

/** Emit an unboxed 64-bit little/big-endian write to a DataView or Buffer
 * (`bigint.dataViewSet` / `bigint.bufferWrite` unsigned) as a direct
 * `store i64, ptr ..., align 1` (+ `@llvm.bswap.i64` for big-endian). */
function emitBytesWriteU64(host: LlvmEmitterContext, e: LibCallExpr): LlValue | null {
  if (host.mod.workers) return null;
  const isDv = e.fn === "bigint.dataViewSet" && e.args.length === 4;
  const isBuf =
    e.fn === "bigint.bufferWrite" &&
    e.args.length === 5 &&
    e.args[3]?.kind === "boolLit" &&
    e.args[3].value === false;
  if (!isDv && !isBuf) return null;
  const recvExpr = e.args[0]!;
  const offExpr = isDv ? e.args[1]! : e.args[2]!;
  const valExpr = isDv ? e.args[2]! : e.args[1]!;
  const leExpr = isDv ? e.args[3]! : e.args[4]!;
  const valLit = bigintLiteralValue(valExpr);
  if (isBuf) {
    // Buffer.writeBigUInt64* range-checks its value to [0, 2^64 - 1]
    // (scr_bigint_buffer_write -> bi_buffer_value -> ERR_OUT_OF_RANGE).
    // CheckFree proves bounds, not BigInt value range, so an unproved value
    // must keep the runtime range check.
    if (!isUInt64Expr(host, valExpr) && (valLit === null || valLit < 0n || valLit > U64_MAX))
      return null;
  } else if (
    !isUInt64Expr(host, valExpr) &&
    !isSignedInt64BytesRead(host, valExpr) &&
    valLit === null &&
    !host.currentCheckFree
  ) {
    return null;
  }
  const B = host.B;
  const size = host.sizeType;
  const recv = host.canBorrowCallArgument(recvExpr)
    ? host.emitReadReceiver(recvExpr)
    : host.emitExpr(recvExpr);
  noteBytesReceiver(host, recvExpr, recv.name);
  const off = host.emitExpr(offExpr);
  const val64 = isSignedInt64BytesRead(host, valExpr)
    ? emitBytesRead64(host, valExpr, true)!
    : emitUInt64(host, valExpr);
  const leConst =
    leExpr.kind === "boolLit" ? (leExpr.value ? "true" : "false") : host.emitExpr(leExpr).name;
  const integer = exactInteger(host, off, offExpr);
  const emitStore64 = (idxSize: string): void => {
    const outerScope = host.bytesAccessScope;
    host.bytesAccessScope = host.bytesAliasScopes.get(e) ?? outerScope;
    try {
      let toStore = val64;
      if (leConst !== "true") {
        host.declare(`declare i64 @llvm.bswap.i64(i64)`);
        const swapped = B.tmp();
        B.line(`${swapped} = call i64 @llvm.bswap.i64(i64 ${val64})`);
        if (leConst === "false") {
          toStore = swapped;
        } else {
          const sel = B.tmp();
          B.line(`${sel} = select i1 ${leConst}, i64 ${val64}, i64 ${swapped}`);
          toStore = sel;
        }
      }
      const data = host.emitBytesData(recv.name);
      const addr = B.tmp();
      B.line(`${addr} = getelementptr inbounds i8, ptr ${data}, ${size} ${idxSize}`);
      B.line(`store i64 ${toStore}, ptr ${addr}, align 1${bytesElementAlias(host)}`);
    } finally {
      host.bytesAccessScope = outerScope;
    }
  };
  if ((integer !== null || host.currentCheckFree) && host.bytesBounds.has(e)) {
    const wide = integer ? widenInteger(host, integer) : provenOffsetIndex(host, off);
    const idx = size === "i64" ? wide : B.tmp();
    if (size !== "i64") B.line(`${idx} = trunc i64 ${wide} to ${size}`);
    emitStore64(idx);
    if (isDv) return { name: "", type: e.type };
    const nextOff = B.tmp();
    const nextD = B.tmp();
    B.line(`${nextOff} = add i64 ${wide}, 8`);
    B.line(`${nextD} = sitofp i64 ${nextOff} to double`);
    return { name: nextD, type: F64 };
  }
  if (integer === null) {
    const boxed = boxUInt64(host, val64, valExpr.type);
    if (isDv) {
      host.declare(`declare void @scr_bigint_dataview_set(ptr, double, ptr, i1 zeroext)`);
      B.line(
        `call void @scr_bigint_dataview_set(ptr ${recv.name}, double ${off.name}, ptr ${boxed.name}, i1 zeroext ${leConst})`,
      );
      host.emitPendingCheck();
      return { name: "", type: e.type };
    }
    host.declare(
      `declare double @scr_bigint_buffer_write(ptr, ptr, double, i1 zeroext, i1 zeroext)`,
    );
    const res = B.tmp();
    B.line(
      `${res} = call double @scr_bigint_buffer_write(ptr ${recv.name}, ptr ${boxed.name}, double ${off.name}, i1 zeroext false, i1 zeroext ${leConst})`,
    );
    host.emitPendingCheck();
    return { name: res, type: F64 };
  }
  const lenPtr = B.tmp();
  const len = B.tmp();
  const room = B.tmp();
  const cap = B.tmp();
  B.line(`${lenPtr} = getelementptr inbounds %ScrBytes, ptr ${recv.name}, i64 0, i32 1`);
  B.line(`${len} = load ${size}, ptr ${lenPtr}${bytesHeaderAlias(host)}`);
  B.line(`${room} = icmp uge ${size} ${len}, 8`);
  B.line(`${cap} = sub ${size} ${len}, 8`);
  const wide = widenInteger(host, integer);
  const wideCap = size === "i64" ? cap : B.tmp();
  if (size !== "i64") B.line(`${wideCap} = zext ${size} ${cap} to i64`);
  const fits = B.tmp();
  let ok = B.tmp();
  B.line(`${fits} = icmp ule i64 ${wide}, ${wideCap}`);
  B.line(`${ok} = and i1 ${room}, ${fits}`);
  if (isDv && integer.range.max > Number.MAX_SAFE_INTEGER) {
    const safe = B.tmp();
    const both = B.tmp();
    B.line(`${safe} = icmp ule i64 ${wide}, ${Number.MAX_SAFE_INTEGER}`);
    B.line(`${both} = and i1 ${ok}, ${safe}`);
    ok = both;
  }
  host.declare(`declare i1 @llvm.expect.i1(i1, i1)`);
  const exp = B.tmp();
  B.line(`${exp} = call i1 @llvm.expect.i1(i1 ${ok}, i1 true)`);
  const fastLbl = B.newLabel("u64.write.fast");
  const slowLbl = B.newLabel("u64.write.slow");
  const doneLbl = B.newLabel("u64.write.done");
  B.condBr(exp, fastLbl, slowLbl);
  B.startBlock(fastLbl);
  const idx = size === "i64" ? wide : B.tmp();
  if (size !== "i64") B.line(`${idx} = trunc i64 ${wide} to ${size}`);
  emitStore64(idx);
  let fastRes = "";
  if (!isDv) {
    const nextOff = B.tmp();
    fastRes = B.tmp();
    B.line(`${nextOff} = add i64 ${wide}, 8`);
    B.line(`${fastRes} = sitofp i64 ${nextOff} to double`);
  }
  const fastEnd = B.currentLabel();
  B.br(doneLbl);
  B.startBlock(slowLbl);
  host.declare(`declare ptr @scr_bigint_from_mag64(i64, i1 zeroext)`);
  host.declare(`declare void @scr_bigint_release(ptr)`);
  const boxed = B.tmp();
  B.line(`${boxed} = call ptr @scr_bigint_from_mag64(i64 ${val64}, i1 zeroext false)`);
  let slowRes = "";
  if (isDv) {
    host.declare(`declare void @scr_bigint_dataview_set(ptr, double, ptr, i1 zeroext)`);
    B.line(
      `call void @scr_bigint_dataview_set(ptr ${recv.name}, double ${off.name}, ptr ${boxed}, i1 zeroext ${leConst})`,
    );
    B.line(`call void @scr_bigint_release(ptr ${boxed})`);
    host.emitPendingCheck();
  } else {
    host.declare(
      `declare double @scr_bigint_buffer_write(ptr, ptr, double, i1 zeroext, i1 zeroext)`,
    );
    slowRes = B.tmp();
    B.line(
      `${slowRes} = call double @scr_bigint_buffer_write(ptr ${recv.name}, ptr ${boxed}, double ${off.name}, i1 zeroext false, i1 zeroext ${leConst})`,
    );
    B.line(`call void @scr_bigint_release(ptr ${boxed})`);
    host.emitPendingCheck();
  }
  const slowEnd = B.currentLabel();
  B.br(doneLbl);
  B.startBlock(doneLbl);
  if (isDv) return { name: "", type: e.type };
  const out = B.tmp();
  B.line(`${out} = phi double [ ${fastRes}, %${fastEnd} ], [ ${slowRes}, %${slowEnd} ]`);
  return { name: out, type: F64 };
}

/** Whether `e` is `Number(u64)` (`bigint.toF64`) over an unboxed UInt64
 * expression statically proven `<= 2^53` (exact in IEEE-754 binary64). */
export function isUInt64ToF64(host: LlvmEmitterContext, e: IrExpr): e is LibCallExpr {
  return (
    e.kind === "libCall" &&
    e.fn === "bigint.toF64" &&
    e.args.length === 1 &&
    isUInt64ExactInF64(host, e.args[0]!)
  );
}

/** Lower `ToInt32(Number(u64))` directly to `trunc i64 %v to i32` when `u64` is
 * statically proven exact in binary64 (`<= 2^53`), avoiding `uitofp` -> `fptosi`. */
export function emitUInt64ToUint32(host: LlvmEmitterContext, e: IrExpr): string | null {
  if (!isUInt64ToF64(host, e)) return null;
  const v = emitUInt64(host, e.args[0]!);
  const low = host.B.tmp();
  host.B.line(`${low} = trunc i64 ${v} to i32`);
  return low;
}

/** Intercept `bigint.*` library calls when operating on UInt64 values so they
 * stay in unboxed `i64` registers and avoid heap allocation. */
export function emitUInt64LibCall(host: LlvmEmitterContext, e: LibCallExpr): LlValue | null {
  const B = host.B;
  if (
    !host.mod.workers &&
    (e.fn === "bigint.dataViewGet" || e.fn === "bigint.bufferRead") &&
    e.args.length === 4 &&
    e.args[2]?.kind === "boolLit" &&
    host.bytesBounds.has(e)
  ) {
    const signed = e.args[2].value;
    const raw = emitBytesRead64(host, e, signed);
    if (raw !== null) {
      const ctor = signed ? "scr_bigint_from_i64" : "scr_bigint_from_u64";
      host.declare(`declare ptr @${ctor}(i64)`);
      const boxed = B.tmp();
      B.line(`${boxed} = call ptr @${ctor}(i64 ${raw})`);
      return host.own({ name: boxed, type: e.type });
    }
  }
  if (e.fn === "bigint.dataViewSet" || e.fn === "bigint.bufferWrite") {
    return emitBytesWriteU64(host, e);
  }
  if (e.fn === "bigint.toF64" && e.args.length === 1 && isUInt64Expr(host, e.args[0]!)) {
    const v = emitUInt64(host, e.args[0]!);
    const out = B.tmp();
    B.line(`${out} = uitofp i64 ${v} to double`);
    if (isUInt64ExactInF64(host, e.args[0]!)) {
      const low = B.tmp();
      B.line(`${low} = trunc i64 ${v} to i32`);
      return { name: out, type: F64, uint32: low };
    }
    return { name: out, type: F64 };
  }
  if (e.fn === "bigint.truthy" && e.args.length === 1 && isUInt64Expr(host, e.args[0]!)) {
    const v = emitUInt64(host, e.args[0]!);
    const out = B.tmp();
    B.line(`${out} = icmp ne i64 ${v}, 0`);
    return { name: out, type: e.type };
  }
  if (e.fn === "bigint.eq" && e.args.length === 2) {
    const cmp = emitUInt64Compare(host, "===", e.args[0]!, e.args[1]!);
    if (cmp !== null) return { name: cmp, type: e.type };
  }
  if (e.fn === "bigint.cmp" && e.args.length === 2) {
    const lU64 = isUInt64Expr(host, e.args[0]!);
    const rU64 = isUInt64Expr(host, e.args[1]!);
    if (
      (lU64 || rU64) &&
      canCompareWithUInt64(host, e.args[0]!) &&
      canCompareWithUInt64(host, e.args[1]!)
    ) {
      const lLit = !lU64 ? bigintLiteralValue(e.args[0]!) : null;
      const rLit = !rU64 ? bigintLiteralValue(e.args[1]!) : null;
      if (rLit !== null && rLit < 0n) {
        emitUInt64(host, e.args[0]!);
        return { name: f64Lit(1), type: F64 };
      }
      if (rLit !== null && rLit > U64_MAX) {
        emitUInt64(host, e.args[0]!);
        return { name: f64Lit(-1), type: F64 };
      }
      if (lLit !== null && lLit < 0n) {
        emitUInt64(host, e.args[1]!);
        return { name: f64Lit(-1), type: F64 };
      }
      if (lLit !== null && lLit > U64_MAX) {
        emitUInt64(host, e.args[1]!);
        return { name: f64Lit(1), type: F64 };
      }
      const l = emitUInt64(host, e.args[0]!);
      const r = emitUInt64(host, e.args[1]!);
      const isLt = B.tmp();
      const isGt = B.tmp();
      const gtOrZero = B.tmp();
      const out = B.tmp();
      B.line(`${isLt} = icmp ult i64 ${l}, ${r}`);
      B.line(`${isGt} = icmp ugt i64 ${l}, ${r}`);
      B.line(`${gtOrZero} = select i1 ${isGt}, double ${f64Lit(1)}, double ${f64Lit(0)}`);
      B.line(`${out} = select i1 ${isLt}, double ${f64Lit(-1)}, double ${gtOrZero}`);
      return { name: out, type: F64 };
    }
  }
  return null;
}
