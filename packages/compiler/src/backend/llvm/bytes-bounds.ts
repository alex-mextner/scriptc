import type { IrExpr, IrFunction, IrStmt } from "../../ir/ir.js";
import type { IntegerRanges } from "../../ir/integer-ranges.js";
import { integerArithmeticRange, type IntegerRange, withinInt32 } from "../../ir/integer-ranges.js";
import { everyExprChild, everyStmtChild, everyStmtList } from "../../ir/traverse.js";
import { isStableReceiverOperand } from "../../ir/analysis.js";
import { byteNumberAccess } from "../../ir/byte-numbers.js";

/** A linear integer expression `constant + sum(coeff * atom)` over local IDs
 * (`id`) and fixed typed-array lengths (`\0len:${receiverId}`), representing
 * the inequality `expr <= 0` when stored as a path fact. */
interface LinExpr {
  readonly constant: number;
  readonly terms: ReadonlyMap<string, number>;
}

const LEN_PREFIX = "\0len:";

function linConst(value: number): LinExpr {
  return { constant: value, terms: new Map() };
}

function linAtom(key: string): LinExpr {
  return { constant: 0, terms: new Map([[key, 1]]) };
}

function linAdd(a: LinExpr, b: LinExpr, sign: 1 | -1): LinExpr | null {
  const constant = a.constant + sign * b.constant;
  if (!Number.isSafeInteger(constant)) return null;
  const terms = new Map<string, number>(a.terms);
  for (const [key, coeff] of b.terms) {
    const next = (terms.get(key) ?? 0) + sign * coeff;
    if (!Number.isSafeInteger(next)) return null;
    if (next === 0) terms.delete(key);
    else terms.set(key, next);
  }
  return { constant, terms };
}

function linNeg(a: LinExpr): LinExpr | null {
  const constant = -a.constant;
  if (!Number.isSafeInteger(constant)) return null;
  const terms = new Map<string, number>();
  for (const [key, coeff] of a.terms) {
    const neg = -coeff;
    if (!Number.isSafeInteger(neg)) return null;
    terms.set(key, neg);
  }
  return { constant, terms };
}

function linSameTerms(a: LinExpr, b: LinExpr): boolean {
  if (a.terms.size !== b.terms.size) return false;
  for (const [key, coeff] of a.terms) {
    if (b.terms.get(key) !== coeff) return false;
  }
  return true;
}

function linTouchesAny(lin: LinExpr, ids: ReadonlySet<string>): boolean {
  if (ids.size === 0) return false;
  for (const key of lin.terms.keys()) {
    const localId = key.startsWith(LEN_PREFIX) ? key.slice(LEN_PREFIX.length) : key;
    if (ids.has(localId)) return true;
  }
  return false;
}

function linShiftConst(lin: LinExpr, delta: number): LinExpr | null {
  const constant = lin.constant + delta;
  return Number.isSafeInteger(constant) ? { constant, terms: lin.terms } : null;
}

interface Extent {
  receiver: string;
  offset: number;
}
interface Bound extends Extent {
  counter: string;
  minimum: number;
}
type Node = IrExpr | IrStmt;
const FLIPPED: Readonly<Record<string, string>> = {
  "<": ">",
  "<=": ">=",
  ">": "<",
  ">=": "<=",
  "===": "===",
  "==": "==",
  "!==": "!==",
  "!=": "!=",
};

/** In proof mode only a local bounds proof (stable headers) or the exact attested access counts. */
export function verifiedBytesBounds(
  fn: IrFunction,
  ranges: IntegerRanges,
  headersMutable: boolean,
  attested?: ReadonlySet<Node>,
): ReadonlySet<Node> {
  if (headersMutable) return attested ?? new Set();
  const local = findBytesBounds(fn, ranges);
  if (!attested?.size) return local;
  if (local.size === 0) return attested;
  return new Set([...local, ...attested]);
}

/** Relational proofs for fixed typed-array lengths. Cached lengths retain
 * their receiver identity only when that binding is never reassigned.
 * Loops may use offsets in either direction, but both index integrality
 * and receiver stability are established separately from the relation.
 * For loops hold one bound over the body. While loops start from the
 * condition's bound and follow the body in order: increments raise it and
 * comparisons with the length in if conditions narrow it. Indexes are
 * `counter + c` or `L + d - counter`, where L is the receiver's length. */
export function findBytesBounds(fn: IrFunction, ranges: IntegerRanges): ReadonlySet<Node> {
  const proved = new Map<Node, boolean>();
  if (fn.async || fn.generator || !fn.locals.some((local) => local.type.kind === "bytes"))
    return new Set();
  const locals = new Map(fn.locals.map((l) => [l.id, l]));
  const captured = new Set(
    [...(fn.captures ?? []), ...(fn.classCaptures ?? [])].map((c) => c.localId),
  );
  const changed = new Set<string>();
  const initializers = new Map<string, IrExpr>();
  everyStmtList(fn.body, {
    expr: (e) => {
      if (e.kind === "assignExpr" || e.kind === "incDec") changed.add(e.localId);
      return true;
    },
    stmt: (s) => {
      if (s.kind === "assign" || s.kind === "forOf") changed.add(s.localId);
      if (s.kind === "varDecl" && s.init) initializers.set(s.localId, s.init);
      return true;
    },
  });
  const eligible = (id: string): boolean => {
    const local = locals.get(id);
    return local !== undefined && !local.boxed && !local.tdz && !captured.has(id);
  };
  const cached = new Map<string, Extent | null>();
  const resolving = new Set<string>();
  function extent(e: IrExpr, cache: boolean): Extent | null {
    if (
      e.kind === "bytesIntrinsic" &&
      (e.method === "length" ||
        (e.method === "byteLength" &&
          e.receiver.type.kind === "bytes" &&
          (e.receiver.type.elem === "u8" || e.receiver.type.elem === "u8c"))) &&
      e.receiver.kind === "varRef" &&
      eligible(e.receiver.localId) &&
      (!cache || !changed.has(e.receiver.localId))
    )
      return { receiver: e.receiver.localId, offset: 0 };
    if (e.kind === "varRef" && eligible(e.localId) && !changed.has(e.localId)) {
      const previous = cached.get(e.localId);
      if (previous !== undefined) return previous;
      const init = initializers.get(e.localId);
      if (!init || resolving.has(e.localId)) return null;
      resolving.add(e.localId);
      const result = extent(init, true);
      resolving.delete(e.localId);
      cached.set(e.localId, result);
      return result;
    }
    if (
      e.kind === "bin" &&
      (e.op === "+" || e.op === "-") &&
      e.right.kind === "numLit" &&
      Number.isSafeInteger(e.right.value) &&
      ranges.get(e)
    ) {
      const left = extent(e.left, cache);
      const offset = left ? left.offset + (e.op === "+" ? e.right.value : -e.right.value) : NaN;
      if (left && Number.isSafeInteger(offset)) return { receiver: left.receiver, offset };
    }
    if (e.kind === "bin" && e.op === "|" && e.right.kind === "numLit" && e.right.value === 0) {
      const left = extent(e.left, cache);
      if (left && left.offset <= 0) return left;
    }
    return null;
  }
  function affine(e: IrExpr, counter: string): number | null {
    if (e.kind === "varRef" && e.localId === counter) return 0;
    if (
      e.kind !== "bin" ||
      (e.op !== "+" && e.op !== "-") ||
      e.right.kind !== "numLit" ||
      !Number.isSafeInteger(e.right.value)
    )
      return null;
    const left = affine(e.left, counter);
    if (left === null) return null;
    const result = left + (e.op === "+" ? e.right.value : -e.right.value);
    return Number.isSafeInteger(result) ? result : null;
  }
  /** For an index of the form `L + d - counter` (`len - 1 - i`, `right - i`
   * with `right = len - 1`), where L is the receiver's length: d. */
  function reversed(e: IrExpr, bound: Bound): number | null {
    if (e.kind !== "bin" || (e.op !== "+" && e.op !== "-")) return null;
    if (e.op === "-" && e.right.kind === "varRef" && e.right.localId === bound.counter) {
      const length = extent(e.left, false);
      return length && length.receiver === bound.receiver ? length.offset : null;
    }
    if (e.right.kind !== "numLit" || !Number.isSafeInteger(e.right.value)) return null;
    const left = reversed(e.left, bound);
    if (left === null) return null;
    const result = left + (e.op === "+" ? e.right.value : -e.right.value);
    return Number.isSafeInteger(result) ? result : null;
  }
  function affineRange(e: IrExpr, bound: Bound): IntegerRange | null {
    if (e.kind === "varRef" && e.localId === bound.counter) {
      const max = Number.MAX_SAFE_INTEGER + bound.offset - 1;
      return Number.isSafeInteger(max) && bound.minimum <= max ? { min: bound.minimum, max } : null;
    }
    if (
      e.kind !== "bin" ||
      (e.op !== "+" && e.op !== "-") ||
      e.right.kind !== "numLit" ||
      !Number.isSafeInteger(e.right.value)
    )
      return null;
    const left = affineRange(e.left, bound);
    return left
      ? integerArithmeticRange(e.op, left, { min: e.right.value, max: e.right.value })
      : null;
  }
  function stable(body: IrStmt[], receiver: string, counter: string): boolean {
    return everyStmtList(body, {
      expr: (e) => {
        if (
          (e.kind === "assignExpr" || e.kind === "incDec") &&
          (e.localId === receiver || e.localId === counter)
        )
          return false;
        return isStableReceiverOperand(e, receiver);
      },
      stmt: (s) => {
        if (s.kind === "assign" && (s.localId === receiver || s.localId === counter)) return false;
        switch (s.kind) {
          case "varDecl":
          case "assign":
          case "exprStmt":
          case "bytesSet":
          case "if":
          case "block":
          case "for":
          case "while":
          case "doWhile":
          case "break":
          case "continue":
          case "return":
            return true;
          default:
            return false;
        }
      },
    });
  }
  function loopBound(s: IrStmt & { kind: "for" }): Bound | null {
    if (
      s.init?.kind !== "varDecl" ||
      !s.init.init ||
      !eligible(s.init.localId) ||
      s.cond?.kind !== "bin"
    )
      return null;
    const counter = s.init.localId;
    let left: IrExpr = s.cond.left;
    let right: IrExpr = s.cond.right;
    let op: string = s.cond.op;
    let delta = affine(left, counter);
    if (delta === null) {
      delta = affine(right, counter);
      if (delta === null) return null;
      left = s.cond.right;
      right = s.cond.left;
      op = FLIPPED[op] ?? "";
    }
    const update = s.update;
    let step = 0;
    if (
      update?.kind === "assign" &&
      update.localId === counter &&
      update.value.kind === "bin" &&
      update.value.left.kind === "varRef" &&
      update.value.left.localId === counter &&
      update.value.right.kind === "numLit"
    ) {
      step =
        update.value.op === "+"
          ? update.value.right.value
          : update.value.op === "-"
            ? -update.value.right.value
            : 0;
    } else if (
      update?.kind === "exprStmt" &&
      update.expr.kind === "incDec" &&
      update.expr.localId === counter
    )
      step = update.expr.op === "+" ? 1 : -1;
    if (!Number.isSafeInteger(step) || step === 0) return null;
    let result: Bound | null = null;
    if (step > 0 && (op === "<" || op === "<=")) {
      const length = extent(right, false),
        start = ranges.get(s.init.init);
      const deltaOk =
        delta === 0 ||
        ranges.get(left) != null ||
        (delta > 0 &&
          delta <= 0x40000000 &&
          start != null &&
          start.min >= 0 &&
          length !== null &&
          length.offset <= 0);
      if (length && start && deltaOk) {
        const offset = length.offset - delta + (op === "<=" ? 1 : 0);
        if (Number.isSafeInteger(offset))
          result = {
            ...length,
            counter,
            offset,
            minimum: start.min,
          };
      }
    } else if (
      step < 0 &&
      (op === ">" || op === ">=") &&
      right.kind === "numLit" &&
      Number.isFinite(right.value) &&
      (delta === 0 || ranges.get(left) != null)
    ) {
      const start = extent(s.init.init, false);
      if (start) {
        const minimum = (op === ">" ? Math.floor(right.value) + 1 : Math.ceil(right.value)) - delta;
        if (Number.isSafeInteger(minimum))
          result = {
            ...start,
            counter,
            offset: start.offset + 1,
            minimum,
          };
      }
    }
    return result && stable(s.body, result.receiver, counter) ? result : null;
  }
  /** A comparison of the counter with the receiver's length: the operator
   * with the counter on the left, and the length's offset. */
  function lengthComparison(e: IrExpr, bound: Bound): { op: string; offset: number } | null {
    if (e.kind !== "bin") return null;
    let other = e.right,
      op: string = e.op;
    if (e.left.kind !== "varRef" || e.left.localId !== bound.counter) {
      if (other.kind !== "varRef" || other.localId !== bound.counter) return null;
      other = e.left;
      op = FLIPPED[op] ?? op;
    }
    const length = extent(other, false);
    return length && length.receiver === bound.receiver ? { op, offset: length.offset } : null;
  }
  /** The step of `counter = counter + c` with a positive literal c, or null. */
  function increment(s: IrStmt, counter: string): number | null {
    return s.kind === "assign" &&
      s.localId === counter &&
      s.value.kind === "bin" &&
      s.value.op === "+" &&
      s.value.left.kind === "varRef" &&
      s.value.left.localId === counter &&
      s.value.right.kind === "numLit" &&
      Number.isSafeInteger(s.value.right.value) &&
      s.value.right.value > 0
      ? s.value.right.value
      : null;
  }
  function writes(s: IrStmt, id: string): boolean {
    return !everyStmtList([s], {
      expr: (e) => (e.kind !== "assignExpr" && e.kind !== "incDec") || e.localId !== id,
      stmt: (child) =>
        !(
          ((child.kind === "assign" || child.kind === "forOf" || child.kind === "varDecl") &&
            child.localId === id) ||
          (child.kind === "tryCatch" && child.catchLocalId === id)
        ),
    });
  }
  /** A while loop whose condition bounds an integer counter by a typed
   * array's length. The body may write the counter only by statements
   * that add a positive literal, and may not write the receiver. Calls
   * cannot write either binding (both are uncaptured locals), and a typed
   * array's length is fixed at construction, so the body may hold calls. */
  function whileBound(s: IrStmt & { kind: "while" }): Bound | null {
    const cond = s.cond;
    if (cond.kind !== "bin") return null;
    const counterRef = [cond.left, cond.right].find(
      (side, i) =>
        side.kind === "varRef" &&
        eligible(side.localId) &&
        extent(i === 0 ? cond.right : cond.left, false) !== null,
    );
    const minimum = counterRef ? ranges.get(counterRef)?.min : undefined;
    if (counterRef?.kind !== "varRef" || minimum === undefined) return null;
    const counter = counterRef.localId;
    const length = extent(counterRef === cond.left ? cond.right : cond.left, false)!;
    const receiver = length.receiver;
    const comparison = lengthComparison(cond, { receiver, counter, offset: 0, minimum });
    if (comparison?.op !== "<" && comparison?.op !== "<=") return null;
    // An increment is a statement of the body: one inside an expression
    // (a comma expression's statements) would run where flow does not
    // follow it.
    const writesOk = everyStmtList(s.body, {
      expr: (e) =>
        ((e.kind !== "assignExpr" && e.kind !== "incDec") ||
          (e.localId !== counter && e.localId !== receiver)) &&
        everyExprChild(
          e,
          () => true,
          (child) => !writes(child, counter),
        ),
      stmt: (child) => {
        if (child.kind === "assign" && child.localId === counter)
          return increment(child, counter) !== null;
        if (child.kind === "assign" || child.kind === "forOf" || child.kind === "varDecl")
          return child.localId !== counter && child.localId !== receiver;
        return (
          child.kind !== "tryCatch" ||
          (child.catchLocalId !== counter && child.catchLocalId !== receiver)
        );
      },
    });
    return writesOk
      ? {
          receiver,
          counter,
          offset: comparison.offset + (comparison.op === "<=" ? 1 : 0),
          minimum,
        }
      : null;
  }
  /** Receivers proven to have length >= 1 along the current path. */
  const nonEmptyStack: Set<string>[] = [];
  const isNonEmpty = (receiver: string): boolean => nonEmptyStack.some((s) => s.has(receiver));
  function nonEmptyFromCond(cond: IrExpr): { thenReceivers: string[]; elseReceivers: string[] } {
    const thenReceivers: string[] = [];
    const elseReceivers: string[] = [];
    if (cond.kind !== "bin") return { thenReceivers, elseReceivers };
    const check = (lhs: IrExpr, op: string, rhs: IrExpr) => {
      if (rhs.kind !== "numLit" || !Number.isFinite(rhs.value)) return;
      const ext = extent(lhs, false);
      if (!ext) return;
      // L + offset >= 1 - offset means L >= 1.
      // e.g. L > 0, L >= 1, L !== 0, L - 1 >= 0, L - 1 > -1 -> then non-empty
      // e.g. L === 0, L <= 0, L < 1, L - 1 < 0 -> else non-empty
      const thresh = rhs.value - ext.offset; // comparison is `L <op> thresh`
      if (
        (op === ">" && thresh >= 0) ||
        (op === ">=" && thresh >= 1) ||
        ((op === "!==" || op === "!=") && thresh === 0)
      ) {
        thenReceivers.push(ext.receiver);
      } else if (
        ((op === "===" || op === "==") && thresh === 0) ||
        (op === "<=" && thresh === 0) ||
        (op === "<" && thresh === 1)
      ) {
        elseReceivers.push(ext.receiver);
      }
    };
    check(cond.left, cond.op, cond.right);
    const flipped = FLIPPED[cond.op];
    if (flipped) check(cond.right, flipped, cond.left);
    return { thenReceivers, elseReceivers };
  }
  function maskedIndexSafe(receiver: string, index: IrExpr): boolean {
    const inner =
      index.kind === "bin" &&
      index.op === ">>>" &&
      index.right.kind === "numLit" &&
      index.right.value === 0
        ? index.left
        : index;
    if (inner.kind !== "bin" || inner.op !== "&") return false;
    for (const side of [inner.left, inner.right]) {
      const ext = extent(side, false);
      if (!ext || ext.receiver !== receiver || ext.offset > -1) continue;
      const r = ranges.get(side);
      // If `mask = (L - k)` (k >= 1) is proven in [0, 0x7fffffff], then
      // ToInt32(x) & ToInt32(mask) has sign bit 0 and is <= mask <= L - 1.
      if (r && r.max <= 2147483647 && (r.min >= 0 || (ext.offset === -1 && isNonEmpty(receiver)))) {
        return true;
      }
    }
    return false;
  }
  function access(node: Node, array: IrExpr, index: IrExpr, active: Bound[], width: number): void {
    const integer = ranges.get(index);
    let safe = false;
    if (array.kind === "varRef" && eligible(array.localId)) {
      if (width === 1 && maskedIndexSafe(array.localId, index)) {
        safe = true;
      }
      if (!safe)
        for (const bound of active) {
          if (array.localId !== bound.receiver) continue;
          if (!integer && !affineRange(index, bound)) continue;
          const offset = affine(index, bound.counter);
          if (
            offset !== null &&
            bound.minimum + offset >= 0 &&
            bound.offset + offset + width - 1 <= 0
          ) {
            safe = true;
            break;
          }
          // counter < L + bound.offset and counter >= bound.minimum put
          // L + d - counter in [0, L - width].
          const d = integer ? reversed(index, bound) : null;
          if (d !== null && bound.offset <= d + 1 && bound.minimum >= d + width) {
            safe = true;
            break;
          }
        }
      if (!safe && integer != null) {
        // Path-sensitive linear-inequality proof: prove 0 <= index and
        // index + width <= len(array) from dominating branch / loop facts.
        const idxLin = linFromExpr(index);
        if (idxLin !== null) {
          const writtenInIdx = collectWrittenLocals([], index);
          if (!writtenInIdx.has(array.localId) && !linTouchesAny(idxLin, writtenInIdx)) {
            const facts = collectActiveLinFacts(active);
            const lenAtom = linAtom(`${LEN_PREFIX}${array.localId}`);
            const end = linShiftConst(idxLin, width);
            const fits = end ? linAdd(end, lenAtom, -1) : null;
            if (fits && proveNonNegative(index, idxLin, facts) && proveNonPositive(fits, facts)) {
              safe = true;
            }
          }
        }
      }
    }
    proved.set(node, (proved.get(node) ?? true) && safe);
  }
  /** Active linear inequalities `expr <= 0` and local definitions along the
   * current path, invalidated whenever a statement mutates a referenced local. */
  const linFactStack: LinExpr[][] = [];
  const linDefStack: Map<string, LinExpr>[] = [];

  function lookupDef(id: string): LinExpr | undefined {
    for (let i = linDefStack.length - 1; i >= 0; i--) {
      const hit = linDefStack[i]!.get(id);
      if (hit !== undefined) return hit;
    }
    return undefined;
  }

  function linFromExpr(e: IrExpr): LinExpr | null {
    if (e.kind === "numLit") {
      return Number.isSafeInteger(e.value) && !Object.is(e.value, -0) ? linConst(e.value) : null;
    }
    if (
      e.kind === "bytesIntrinsic" &&
      (e.method === "length" ||
        (e.method === "byteLength" &&
          e.receiver.type.kind === "bytes" &&
          (e.receiver.type.elem === "u8" || e.receiver.type.elem === "u8c"))) &&
      e.receiver.kind === "varRef" &&
      eligible(e.receiver.localId)
    ) {
      return linAtom(`${LEN_PREFIX}${e.receiver.localId}`);
    }
    if (e.kind === "varRef" && eligible(e.localId) && ranges.get(e) != null) {
      return lookupDef(e.localId) ?? linAtom(e.localId);
    }
    if (e.kind === "unary" && e.op === "-" && ranges.get(e) != null) {
      const inner = linFromExpr(e.operand);
      return inner ? linNeg(inner) : null;
    }
    if (e.kind === "bin" && (e.op === "+" || e.op === "-") && ranges.get(e) != null) {
      const left = linFromExpr(e.left);
      if (!left) return null;
      const right = linFromExpr(e.right);
      return right ? linAdd(left, right, e.op === "+" ? 1 : -1) : null;
    }
    if (e.kind === "bin" && e.op === "|") {
      if (e.right.kind === "numLit" && e.right.value === 0 && withinInt32(ranges.get(e.left))) {
        return linFromExpr(e.left);
      }
      if (e.left.kind === "numLit" && e.left.value === 0 && withinInt32(ranges.get(e.right))) {
        return linFromExpr(e.right);
      }
    }
    return null;
  }

  function linFactsFromCond(cond: IrExpr): { thenFacts: LinExpr[]; elseFacts: LinExpr[] } {
    if (cond.kind === "logical" && cond.op === "&&") {
      const l = linFactsFromCond(cond.left);
      const r = linFactsFromCond(cond.right);
      return { thenFacts: [...l.thenFacts, ...r.thenFacts], elseFacts: [] };
    }
    if (cond.kind === "logical" && cond.op === "||") {
      const l = linFactsFromCond(cond.left);
      const r = linFactsFromCond(cond.right);
      return { thenFacts: [], elseFacts: [...l.elseFacts, ...r.elseFacts] };
    }
    if (cond.kind === "unary" && cond.op === "!") {
      const inner = linFactsFromCond(cond.operand);
      return { thenFacts: inner.elseFacts, elseFacts: inner.thenFacts };
    }
    if (cond.kind !== "bin") return { thenFacts: [], elseFacts: [] };
    const ll = linFromExpr(cond.left);
    const lr = ll ? linFromExpr(cond.right) : null;
    if (!ll || !lr) return { thenFacts: [], elseFacts: [] };
    const lMinusR = linAdd(ll, lr, -1);
    const rMinusL = linAdd(lr, ll, -1);
    if (!lMinusR || !rMinusL) return { thenFacts: [], elseFacts: [] };
    const lLtR = linShiftConst(lMinusR, 1);
    const rLtL = linShiftConst(rMinusL, 1);
    switch (cond.op) {
      case "<":
        return { thenFacts: lLtR ? [lLtR] : [], elseFacts: [rMinusL] };
      case "<=":
        return { thenFacts: [lMinusR], elseFacts: rLtL ? [rLtL] : [] };
      case ">":
        return { thenFacts: rLtL ? [rLtL] : [], elseFacts: [lMinusR] };
      case ">=":
        return { thenFacts: [rMinusL], elseFacts: lLtR ? [lLtR] : [] };
      case "===":
        return { thenFacts: [lMinusR, rMinusL], elseFacts: [] };
      case "!==":
        return { thenFacts: [], elseFacts: [lMinusR, rMinusL] };
      default:
        return { thenFacts: [], elseFacts: [] };
    }
  }

  function collectWrittenLocals(stmts: IrStmt[], exprNode?: IrExpr): Set<string> {
    const written = new Set<string>();
    const onExpr = (e: IrExpr): boolean => {
      if (e.kind === "assignExpr" || e.kind === "incDec") written.add(e.localId);
      return true;
    };
    const onStmt = (s: IrStmt): boolean => {
      if (s.kind === "assign" || s.kind === "forOf" || s.kind === "varDecl") written.add(s.localId);
      else if (s.kind === "tryCatch" && s.catchLocalId) written.add(s.catchLocalId);
      return true;
    };
    if (exprNode !== undefined) {
      everyExprChild(
        exprNode,
        (child) => {
          onExpr(child);
          return everyExprChild(child, onExpr, (st) =>
            everyStmtList([st], { expr: onExpr, stmt: onStmt }),
          );
        },
        (st) => everyStmtList([st], { expr: onExpr, stmt: onStmt }),
      );
      onExpr(exprNode);
    }
    if (stmts.length > 0) everyStmtList(stmts, { expr: onExpr, stmt: onStmt });
    return written;
  }

  function invalidateLin(written: ReadonlySet<string>): void {
    if (written.size === 0) return;
    for (let i = 0; i < linFactStack.length; i++) {
      const list = linFactStack[i]!;
      let write = 0;
      for (let j = 0; j < list.length; j++) {
        if (!linTouchesAny(list[j]!, written)) list[write++] = list[j]!;
      }
      list.length = write;
    }
    for (let i = 0; i < linDefStack.length; i++) {
      const map = linDefStack[i]!;
      for (const [id, def] of map) {
        if (written.has(id) || linTouchesAny(def, written)) map.delete(id);
      }
    }
  }

  function collectActiveLinFacts(active: Bound[]): LinExpr[] {
    const facts: LinExpr[] = [];
    for (const frame of linFactStack) {
      for (const f of frame) facts.push(f);
    }
    for (const bound of active) {
      // counter >= bound.minimum => -counter + minimum <= 0
      const lower = linShiftConst(
        { constant: 0, terms: new Map([[bound.counter, -1]]) },
        bound.minimum,
      );
      if (lower) facts.push(lower);
      // counter < len(receiver) + bound.offset => counter - len(receiver) + (1 - bound.offset) <= 0
      const upper = linShiftConst(
        {
          constant: 0,
          terms: new Map([
            [bound.counter, 1],
            [`${LEN_PREFIX}${bound.receiver}`, -1],
          ]),
        },
        1 - bound.offset,
      );
      if (upper) facts.push(upper);
    }
    return facts;
  }

  function proveNonPositive(target: LinExpr, facts: readonly LinExpr[]): boolean {
    if (target.terms.size === 0) return target.constant <= 0;
    // Any typed-array length is non-negative: -len(r) + c <= 0 for c <= 0.
    if (target.terms.size === 1) {
      for (const [key, coeff] of target.terms) {
        if (key.startsWith(LEN_PREFIX) && coeff < 0 && target.constant <= 0) return true;
      }
    }
    for (let i = 0; i < facts.length; i++) {
      const f = facts[i]!;
      if (linSameTerms(f, target) && target.constant <= f.constant) return true;
    }
    // Single-step linear combination of two active facts (transitivity / cancellation).
    for (let i = 0; i < facts.length; i++) {
      const f1 = facts[i]!;
      for (let j = i + 1; j < facts.length; j++) {
        const sum = linAdd(f1, facts[j]!, 1);
        if (sum && linSameTerms(sum, target) && target.constant <= sum.constant) return true;
      }
      // Also allow combining one fact with implicit `-len(r) <= 0`.
      for (const [key, coeff] of f1.terms) {
        if (!key.startsWith(LEN_PREFIX) || coeff <= 0) continue;
        const reduced = linAdd(f1, { constant: 0, terms: new Map([[key, -1]]) }, 1);
        if (reduced && linSameTerms(reduced, target) && target.constant <= reduced.constant)
          return true;
      }
    }
    return false;
  }

  function proveNonNegative(
    exprNode: IrExpr | undefined,
    lin: LinExpr,
    facts: readonly LinExpr[],
  ): boolean {
    if (exprNode !== undefined) {
      const r = ranges.get(exprNode);
      if (r != null && r.min >= 0) return true;
    }
    const neg = linNeg(lin);
    return neg !== null && proveNonPositive(neg, facts);
  }

  function checkSetFrom(e: IrExpr & { kind: "bytesIntrinsic" }, active: Bound[]): void {
    let safe = false;
    if (
      e.receiver.type.kind === "bytes" &&
      e.receiver.kind === "varRef" &&
      eligible(e.receiver.localId) &&
      e.args[0]?.type.kind === "bytes" &&
      e.receiver.type.elem === e.args[0].type.elem
    ) {
      const dstId = e.receiver.localId;
      const dstLen = linAtom(`${LEN_PREFIX}${dstId}`);
      const dstOffExpr = e.args[1];
      const dstOffLin = dstOffExpr === undefined ? linConst(0) : linFromExpr(dstOffExpr);
      if (dstOffLin !== null) {
        const writtenInCall = collectWrittenLocals([], e);
        const facts = collectActiveLinFacts(active);
        const offOk =
          !writtenInCall.has(dstId) &&
          !linTouchesAny(dstOffLin, writtenInCall) &&
          proveNonNegative(dstOffExpr, dstOffLin, facts);
        if (offOk) {
          const srcArg = e.args[0]!;
          if (
            srcArg.kind === "varRef" &&
            eligible(srcArg.localId) &&
            !writtenInCall.has(srcArg.localId)
          ) {
            const srcLen = linAtom(`${LEN_PREFIX}${srcArg.localId}`);
            const need = linAdd(linAdd(dstOffLin, srcLen, 1) ?? linConst(1), dstLen, -1);
            // Only accept if linAdd(dstOffLin, srcLen, 1) succeeded.
            const sum = linAdd(dstOffLin, srcLen, 1);
            if (sum && need && proveNonPositive(need, facts)) safe = true;
          } else if (
            srcArg.kind === "bytesIntrinsic" &&
            srcArg.method === "subarray" &&
            srcArg.receiver.type.kind === "bytes" &&
            srcArg.receiver.kind === "varRef" &&
            eligible(srcArg.receiver.localId) &&
            !writtenInCall.has(srcArg.receiver.localId)
          ) {
            const srcId = srcArg.receiver.localId;
            const srcLen = linAtom(`${LEN_PREFIX}${srcId}`);
            // Whole-source bound: `dstOff + src.length <= dst.length` holds for
            // every possible subarray regardless of slice indices.
            const wholeSum = linAdd(dstOffLin, srcLen, 1);
            const wholeDiff = wholeSum ? linAdd(wholeSum, dstLen, -1) : null;
            if (wholeDiff && proveNonPositive(wholeDiff, facts)) {
              safe = true;
            } else {
              const aExpr = srcArg.args[0];
              const bExpr = srcArg.args[1];
              const aLin = aExpr === undefined ? linConst(0) : linFromExpr(aExpr);
              const bLin =
                bExpr === undefined || (bExpr.kind === "numLit" && bExpr.value === Infinity)
                  ? srcLen
                  : linFromExpr(bExpr);
              if (
                aLin !== null &&
                bLin !== null &&
                !linTouchesAny(aLin, writtenInCall) &&
                !linTouchesAny(bLin, writtenInCall)
              ) {
                const aLeB = linAdd(aLin, bLin, -1);
                const bLeSrc = linAdd(bLin, srcLen, -1);
                const sliceLen = linAdd(bLin, aLin, -1);
                const dstEnd = sliceLen ? linAdd(dstOffLin, sliceLen, 1) : null;
                const dstFits = dstEnd ? linAdd(dstEnd, dstLen, -1) : null;
                if (
                  aLeB &&
                  bLeSrc &&
                  dstFits &&
                  proveNonNegative(aExpr, aLin, facts) &&
                  proveNonPositive(aLeB, facts) &&
                  proveNonPositive(bLeSrc, facts) &&
                  proveNonPositive(dstFits, facts)
                ) {
                  safe = true;
                }
              }
            }
          }
        }
      }
    }
    proved.set(e, (proved.get(e) ?? true) && safe);
  }

  function expr(e: IrExpr, active: Bound[]): boolean {
    if (e.kind === "bytesIntrinsic" && e.method === "get" && e.args[0])
      access(e, e.receiver, e.args[0], active, 1);
    if (e.kind === "bytesIntrinsic" && e.method === "setFrom") checkSetFrom(e, active);
    const numeric = byteNumberAccess(e);
    if (numeric && e.kind === "bytesIntrinsic")
      access(e, e.receiver, e.args[numeric.offsetArg]!, active, numeric.width);
    if (
      e.kind === "libCall" &&
      (e.fn === "bigint.dataViewGet" || e.fn === "bigint.bufferRead") &&
      e.args.length === 4
    )
      access(e, e.args[0]!, e.args[1]!, active, 8);
    if (e.kind === "libCall" && e.fn === "bigint.dataViewSet" && e.args.length === 4)
      access(e, e.args[0]!, e.args[1]!, active, 8);
    if (e.kind === "libCall" && e.fn === "bigint.bufferWrite" && e.args.length === 5)
      access(e, e.args[0]!, e.args[2]!, active, 8);
    return everyExprChild(
      e,
      (child) => expr(child, active),
      (child) => stmt(child, active),
    );
  }
  /** The bounds where `cond` is true and where it is false, from the
   * bound before it. */
  function narrow(cond: IrExpr, bound: Bound): [Bound, Bound] {
    const comparison = lengthComparison(cond, bound);
    if (!comparison) return [bound, bound];
    const j = comparison.offset,
      offset = bound.offset;
    // counter < L + j, counter <= L + j, and counter !== L + j.
    const below = { ...bound, offset: Math.min(offset, j) },
      atMost = { ...bound, offset: Math.min(offset, j + 1) },
      unequal = offset === j + 1 ? { ...bound, offset: j } : bound;
    switch (comparison.op) {
      case "<":
        return [below, bound];
      case "<=":
        return [atMost, bound];
      case ">":
        return [bound, atMost];
      case ">=":
        return [bound, below];
      case "===":
      case "==":
        return [atMost, unequal];
      case "!==":
      case "!=":
        return [unequal, atMost];
      default:
        return [bound, bound];
    }
  }
  /** Visits a while body in order, from the bound that holds on entry.
   * Returns the bound at the end of the list. Its offset is -Infinity (and
   * its minimum Infinity) when the end is unreachable, and Infinity when
   * nothing bounds the counter there. Every write of the counter adds a
   * positive literal (whileBound), so the minimum survives any write. */
  function flow(list: IrStmt[], active: Bound[], bound: Bound): Bound {
    const linScope: LinExpr[] = [];
    const defScope = new Map<string, LinExpr>();
    linFactStack.push(linScope);
    linDefStack.push(defScope);
    try {
      for (const s of list) {
        const current = Number.isFinite(bound.offset) ? [...active, bound] : active;
        const step = increment(s, bound.counter);
        if (step !== null) {
          invalidateLin(new Set([bound.counter]));
          bound = { ...bound, offset: bound.offset + step, minimum: bound.minimum + step };
        } else if (s.kind === "if") {
          expr(s.cond, current);
          const [then, else_] = narrow(s.cond, bound);
          const { thenFacts, elseFacts } = linFactsFromCond(s.cond);
          linFactStack.push([...thenFacts]);
          const left = flow(s.then, active, then);
          linFactStack.pop();
          linFactStack.push([...elseFacts]);
          const right = s.else_ ? flow(s.else_, active, else_) : else_;
          linFactStack.pop();
          const branchWrites = collectWrittenLocals(s.else_ ? [...s.then, ...s.else_] : s.then);
          invalidateLin(branchWrites);
          if (exitsList(s.then) && (!s.else_ || !exitsList(s.else_))) {
            for (const f of elseFacts) if (!linTouchesAny(f, branchWrites)) linScope.push(f);
          } else if (s.else_ && exitsList(s.else_) && !exitsList(s.then)) {
            for (const f of thenFacts) if (!linTouchesAny(f, branchWrites)) linScope.push(f);
          }
          bound = {
            ...bound,
            offset: Math.max(left.offset, right.offset),
            minimum: Math.min(left.minimum, right.minimum),
          };
        } else if (s.kind === "block" && !s.labels?.length) {
          bound = flow(s.body, active, bound);
        } else if (s.kind === "varDecl" && s.init !== null) {
          expr(s.init, current);
          const initLin = eligible(s.localId) ? linFromExpr(s.init) : null;
          invalidateLin(collectWrittenLocals([s]));
          if (initLin !== null && !linTouchesAny(initLin, new Set([s.localId]))) {
            defScope.set(s.localId, initLin);
          }
        } else if (writes(s, bound.counter)) {
          stmt(s, active);
          invalidateLin(collectWrittenLocals([s]));
          bound = { ...bound, offset: Infinity };
        } else {
          stmt(s, current);
          invalidateLin(collectWrittenLocals([s]));
          if (
            s.kind === "break" ||
            s.kind === "continue" ||
            s.kind === "return" ||
            s.kind === "throw"
          )
            bound = { ...bound, offset: -Infinity, minimum: Infinity };
        }
      }
      return bound;
    } finally {
      linDefStack.pop();
      linFactStack.pop();
    }
  }
  function exitsList(list: IrStmt[]): boolean {
    if (list.length === 0) return false;
    const last = list[list.length - 1]!;
    return (
      last.kind === "return" ||
      last.kind === "throw" ||
      last.kind === "break" ||
      last.kind === "continue"
    );
  }
  function stmtList(list: IrStmt[], active: Bound[]): boolean {
    const scope = new Set<string>();
    const linScope: LinExpr[] = [];
    const defScope = new Map<string, LinExpr>();
    nonEmptyStack.push(scope);
    linFactStack.push(linScope);
    linDefStack.push(defScope);
    try {
      for (const s of list) {
        if (s.kind === "if") {
          expr(s.cond, active);
          const { thenReceivers, elseReceivers } = nonEmptyFromCond(s.cond);
          const { thenFacts, elseFacts } = linFactsFromCond(s.cond);
          if (thenReceivers.length > 0) nonEmptyStack.push(new Set(thenReceivers));
          linFactStack.push([...thenFacts]);
          stmtList(s.then, active);
          linFactStack.pop();
          if (thenReceivers.length > 0) nonEmptyStack.pop();
          if (s.else_) {
            if (elseReceivers.length > 0) nonEmptyStack.push(new Set(elseReceivers));
            linFactStack.push([...elseFacts]);
            stmtList(s.else_, active);
            linFactStack.pop();
            if (elseReceivers.length > 0) nonEmptyStack.pop();
          }
          const branchWrites = collectWrittenLocals(s.else_ ? [...s.then, ...s.else_] : s.then);
          invalidateLin(branchWrites);
          if (exitsList(s.then) && (!s.else_ || !exitsList(s.else_))) {
            for (const r of elseReceivers) scope.add(r);
            for (const f of elseFacts) if (!linTouchesAny(f, branchWrites)) linScope.push(f);
          } else if (s.else_ && exitsList(s.else_) && !exitsList(s.then)) {
            for (const r of thenReceivers) scope.add(r);
            for (const f of thenFacts) if (!linTouchesAny(f, branchWrites)) linScope.push(f);
          }
          continue;
        }
        if (s.kind === "varDecl" && s.init !== null) {
          expr(s.init, active);
          const initLin = eligible(s.localId) ? linFromExpr(s.init) : null;
          invalidateLin(collectWrittenLocals([s]));
          if (initLin !== null && !linTouchesAny(initLin, new Set([s.localId]))) {
            defScope.set(s.localId, initLin);
          }
          continue;
        }
        stmt(s, active);
        invalidateLin(collectWrittenLocals([s]));
      }
      return true;
    } finally {
      linDefStack.pop();
      linFactStack.pop();
      nonEmptyStack.pop();
    }
  }
  function stmt(s: IrStmt, active: Bound[]): boolean {
    if (s.kind === "bytesSet") access(s, s.arr, s.index, active, 1);
    if (s.kind === "while") {
      const loopWrites = collectWrittenLocals(s.body, s.cond);
      invalidateLin(loopWrites);
      expr(s.cond, active);
      const { thenFacts } = linFactsFromCond(s.cond);
      const bound = whileBound(s);
      linFactStack.push([...thenFacts]);
      try {
        if (!bound) return stmtList(s.body, active);
        flow(s.body, active, bound);
        return true;
      } finally {
        linFactStack.pop();
      }
    }
    if (s.kind === "for") {
      if (s.init) stmt(s.init, active);
      const loopWrites = collectWrittenLocals(
        s.update ? [...s.body, s.update] : s.body,
        s.cond ?? undefined,
      );
      invalidateLin(loopWrites);
      if (s.cond) expr(s.cond, active);
      if (s.update) stmt(s.update, active);
      const thenFacts: LinExpr[] = s.cond ? linFactsFromCond(s.cond).thenFacts : [];
      const bound = loopBound(s);
      const body = bound ? [...active, bound] : active;
      linFactStack.push([...thenFacts]);
      try {
        return stmtList(s.body, body);
      } finally {
        linFactStack.pop();
      }
    }
    if (s.kind === "block") {
      return stmtList(s.body, active);
    }
    return everyStmtChild(
      s,
      (child) => expr(child, active),
      (child) => stmt(child, active),
    );
  }
  stmtList(fn.body, []);
  return new Set([...proved].filter(([, safe]) => safe).map(([node]) => node));
}

/** Collect every TypedArray / DataView / Buffer element access in `fn` so a
 * `CheckFree` / `@checkfree` function elides per-access bounds checks. */
export function findAllBytesAccesses(fn: IrFunction): ReadonlySet<Node> {
  const all = new Set<Node>();
  if (fn.async || fn.generator) return all;
  everyStmtList(fn.body, {
    expr: (e) => {
      if (
        e.kind === "bytesIntrinsic" &&
        (e.method === "get" ||
          byteNumberAccess(e) !== null ||
          (e.method === "setFrom" &&
            e.receiver.type.kind === "bytes" &&
            e.args[0]?.type.kind === "bytes" &&
            e.receiver.type.elem === e.args[0].type.elem))
      ) {
        all.add(e);
      } else if (e.kind === "call" && e.callee.startsWith("%bytes.idxOr.")) {
        all.add(e);
      } else if (
        e.kind === "libCall" &&
        (e.fn === "bigint.dataViewGet" ||
          e.fn === "bigint.bufferRead" ||
          e.fn === "bigint.dataViewSet" ||
          e.fn === "bigint.bufferWrite")
      ) {
        all.add(e);
      }
      return true;
    },
    stmt: (s) => {
      if (s.kind === "bytesSet") all.add(s);
      return true;
    },
  });
  return all;
}
