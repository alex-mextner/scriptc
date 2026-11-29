import type { IrExpr, IrFunction, IrStmt } from "./ir.js";
import type { IntegerRange } from "./integer-ranges.js";
import { everyExprChild, everyStmtChild } from "./traverse.js";

/** Every UTF-16 code unit. */
const CODE_UNIT: IntegerRange = { min: 0, max: 65535 };
/** The base of a literal index. */
const ZERO = "#0";

/** What holds at one program point, about the locals the analysis follows:
 * - `nonneg`: the local holds a number that is at least 0 (so it is not NaN either);
 * - `lt`: `base\0string` maps to the largest `c` for which `base + c < string.length` holds, or `base` is NaN.
 *   Using a fact therefore needs `nonneg(base)`. */
interface State {
  nonneg: Set<string>;
  /** Locals holding an integer: no NaN and no fraction, so arithmetic on them is exact below 2^53. */
  int: Set<string>;
  lt: Map<string, number>;
}

const EMPTY: State = { nonneg: new Set(), int: new Set(), lt: new Map() };

const copy = (state: State): State => ({
  nonneg: new Set(state.nonneg),
  int: new Set(state.int),
  lt: new Map(state.lt),
});
const ltKey = (base: string, string: string): string => `${base}\0${string}`;
const baseOf = (key: string): string => key.slice(0, key.indexOf("\0"));

function intersect(a: State, b: State): State {
  const out: State = { nonneg: new Set(), int: new Set(), lt: new Map() };
  for (const id of a.nonneg) if (b.nonneg.has(id)) out.nonneg.add(id);
  for (const id of a.int) if (b.int.has(id)) out.int.add(id);
  for (const [key, c] of a.lt) {
    const other = b.lt.get(key);
    if (other !== undefined) out.lt.set(key, Math.min(c, other));
  }
  return out;
}

/** The facts of two paths that meet; a path that does not complete contributes nothing. */
const join = (a: State | null, b: State | null): State | null =>
  a === null ? b : b === null ? a : intersect(a, b);

/** The state without everything about the locals in `ids`. */
function kill(state: State, ids: ReadonlySet<string>): State {
  if (ids.size === 0) return state;
  const out = copy(state);
  for (const id of ids) {
    out.nonneg.delete(id);
    out.int.delete(id);
  }
  for (const key of state.lt.keys()) if (ids.has(baseOf(key))) out.lt.delete(key);
  return out;
}

const integer = (e: IrExpr): number | null =>
  e.kind === "numLit" && Number.isSafeInteger(e.value) && !Object.is(e.value, -0) ? e.value : null;

/** The locals an expression or statement writes: declarations, assignments, increments, loop and catch bindings. */
function writesIn(node: IrExpr | IrStmt): Set<string> {
  const out = new Set<string>();
  const expr = (e: IrExpr): boolean => {
    if (e.kind === "assignExpr" || e.kind === "incDec") out.add(e.localId);
    return everyExprChild(e, expr, stmt);
  };
  const stmt = (s: IrStmt): boolean => {
    if (s.kind === "assign" || s.kind === "varDecl" || s.kind === "forOf") out.add(s.localId);
    else if (s.kind === "tryCatch" && s.catchLocalId !== null) out.add(s.catchLocalId);
    return everyStmtChild(s, expr, stmt);
  };
  if ("type" in node) expr(node);
  else stmt(node);
  return out;
}

/** The `s.charCodeAt(i)` reads of a function that provably read a code unit: `0 <= i < s.length` holds on every path
 * to the read, so the result is an integer in 0..65535 and never NaN. They are keyed by the read node.
 *
 * `s` is a string local or parameter the function never writes (a string is immutable, so its length is fixed) and
 * the index is the literal `k`, or a number local `i` the function can follow, alone or plus or minus a literal. The
 * facts come from the path:
 * - a condition that compares the index below `s.length`, below a local written once from `s.length`, or below
 *   `s.length - m`, in an `if`, `&&`, `||`, `!`, `?:` or loop condition, where the comparison holds;
 * - a local that is at least 0: a non-negative literal, a length, `x >>> 0`, a sum of such values, a condition
 *   `i >= 0`, or a step up by a literal for as long as `i + c < s.length` rules out a wrap.
 * A loop keeps a local's fact only when every write of the local in the loop keeps it: by induction, the fact holds
 * at each iteration's head. What the analysis does not model it treats as knowing nothing: a switch, try, do-while,
 * for-of or labeled statement, and a write inside a larger expression. */
export function provenCharCodeReads(fn: IrFunction): Map<IrExpr, IntegerRange> {
  const proven = new Map<IrExpr, IntegerRange>();
  if (fn.async || fn.generator) return proven;

  const captured = new Set(
    [...(fn.captures ?? []), ...(fn.classCaptures ?? [])].map((c) => c.localId),
  );
  const own = new Map(
    fn.locals
      .filter((l) => l.boxed !== true && l.tdz !== true && !captured.has(l.id))
      .map((l) => [l.id, l.type.kind]),
  );
  const params = new Set(fn.params.map((p) => p.localId));

  // How often each local is written: a declaration counts once, a parameter's incoming value not at all.
  const writeCount = new Map<string, number>();
  const writes = (id: string): number => writeCount.get(id) ?? 0;
  const counting = {
    expr: (e: IrExpr): boolean => {
      if (e.kind === "assignExpr" || e.kind === "incDec")
        writeCount.set(e.localId, writes(e.localId) + 1);
      return everyExprChild(e, counting.expr, counting.stmt);
    },
    stmt: (s: IrStmt): boolean => {
      if (s.kind === "assign" || s.kind === "forOf" || s.kind === "varDecl")
        writeCount.set(s.localId, writes(s.localId) + 1);
      else if (s.kind === "tryCatch" && s.catchLocalId !== null)
        writeCount.set(s.catchLocalId, writes(s.catchLocalId) + 1);
      return everyStmtChild(s, counting.expr, counting.stmt);
    },
  };
  for (const s of fn.body) counting.stmt(s);

  const stableString = (id: string): boolean =>
    own.get(id) === "string" && writes(id) === (params.has(id) ? 0 : 1);
  const isNumber = (id: string): boolean => own.get(id) === "f64";

  /** The local or parameter that a string expression reads, when the function never rewrites it: the local itself, or
   * its narrowed value for a parameter that arrives as `string | undefined` (each use narrows it, and throws when
   * it is undefined). */
  const stringOf = (e: IrExpr): string | null => {
    if (e.type.kind !== "string") return null;
    if (e.kind === "varRef") return stableString(e.localId) ? e.localId : null;
    const narrowed =
      e.kind === "ternary" && e.then.kind === "libCall" && /^error\.\w*Throw$/.test(e.then.fn)
        ? e.else_
        : e;
    if (narrowed.kind !== "unionNarrow" || narrowed.value.kind !== "varRef") return null;
    const id = narrowed.value.localId;
    return params.has(id) && own.get(id) === "union" && writes(id) === 0 ? id : null;
  };

  // A number local written once, by `const n = s.length`, holds the length of `s` wherever it is read.
  const alias = new Map<string, string>();
  const findAliases = (s: IrStmt): boolean => {
    if (
      s.kind === "varDecl" &&
      s.init?.kind === "strIntrinsic" &&
      s.init.method === "length" &&
      isNumber(s.localId) &&
      writes(s.localId) === 1
    ) {
      const string = stringOf(s.init.receiver);
      if (string !== null) alias.set(s.localId, string);
    }
    return everyStmtChild(s, () => true, findAliases);
  };
  for (const s of fn.body) findAliases(s);

  /** `string.length - m`. */
  const lengthForm = (e: IrExpr): { string: string; m: number } | null => {
    if (e.type.kind !== "f64") return null;
    if (e.kind === "strIntrinsic" && e.method === "length") {
      const string = stringOf(e.receiver);
      return string === null ? null : { string, m: 0 };
    }
    if (e.kind === "varRef") {
      const string = alias.get(e.localId);
      return string === undefined ? null : { string, m: 0 };
    }
    if (e.kind === "bin" && e.op === "-") {
      const left = lengthForm(e.left);
      const m = integer(e.right);
      return left !== null && m !== null && m >= 0 ? { string: left.string, m: left.m + m } : null;
    }
    return null;
  };

  /** `base + k`: a literal, a number local, or a number local plus or minus a literal. */
  const offsetForm = (e: IrExpr): { base: string; k: number } | null => {
    if (e.type.kind !== "f64") return null;
    const literal = integer(e);
    if (literal !== null) return { base: ZERO, k: literal };
    if (e.kind === "varRef") return isNumber(e.localId) ? { base: e.localId, k: 0 } : null;
    if (e.kind !== "bin" || (e.op !== "+" && e.op !== "-")) return null;
    const right = integer(e.right);
    if (e.left.kind === "varRef" && right !== null && isNumber(e.left.localId))
      return { base: e.left.localId, k: e.op === "+" ? right : -right };
    const left = integer(e.left);
    if (e.op === "+" && e.right.kind === "varRef" && left !== null && isNumber(e.right.localId))
      return { base: e.right.localId, k: left };
    return null;
  };

  /** Whether the expression is at least 0 and never NaN. */
  const nonnegValue = (state: State, e: IrExpr): boolean => {
    if (e.type.kind !== "f64") return false;
    switch (e.kind) {
      case "numLit":
        return Number.isFinite(e.value) && e.value >= 0 && !Object.is(e.value, -0);
      case "strIntrinsic":
        return e.method === "length" || e.method === "byteLength";
      case "varRef":
        return state.nonneg.has(e.localId) || alias.has(e.localId);
      case "bin": {
        if (e.op === ">>>") return true;
        if (e.op === "+") return nonnegValue(state, e.left) && nonnegValue(state, e.right);
        const left = integer(e.left);
        const right = integer(e.right);
        return e.op === "&" && ((left !== null && left >= 0) || (right !== null && right >= 0));
      }
      default:
        return false;
    }
  };

  /** Whether the expression is a number with no fraction (and not NaN): a literal, a bitwise result, a length, a local
   * known to be one, or a sum or difference of such values. */
  const intValue = (state: State, e: IrExpr): boolean => {
    if (e.type.kind !== "f64") return false;
    switch (e.kind) {
      case "numLit":
        return Number.isInteger(e.value);
      case "strIntrinsic":
        return e.method === "length" || e.method === "byteLength";
      case "varRef":
        return state.int.has(e.localId) || alias.has(e.localId);
      case "bin":
        return (
          ["|", "&", "^", "<<", ">>", ">>>"].includes(e.op) ||
          ((e.op === "+" || e.op === "-") && intValue(state, e.left) && intValue(state, e.right))
        );
      default:
        return false;
    }
  };

  /** Whether `i + k | 0` cannot wrap for a step up `k >= 0`: `i + c < length` with `k <= c + 1`, and a length is at
   * most 2^31 - 1. */
  const noWrap = (state: State, id: string, k: number): boolean => {
    for (const [key, c] of state.lt) if (baseOf(key) === id && k <= c + 1) return true;
    return false;
  };

  // Loops being analyzed: the locals each assumed non-negative at its head that a write failed to keep, and the
  // states at its `continue`s.
  const failed: Set<string>[] = [];
  const continues: State[][] = [];
  let dry = 0;

  /** The state after `id` takes a step of `k` (`i += k`, `i = (i + k) | 0`, `i++`), `wrapped` for the `| 0` forms.
   * A step carries the bound `i + c < length` to `i + (c - k) < length` only when the JavaScript arithmetic is exact:
   * `i` is an integer, at least 0, below `length - c` (so below 2^32 for a small `c`), and `|k|` is at most 2^31, which
   * keeps every sum far inside 2^53. Any other step drops the bound: a fraction can round up to the next whole
   * number, and a huge step rounds so that `i + K - K` is not `i`. */
  const step = (state: State, id: string, k: number, wrapped: boolean): State => {
    const out = copy(state);
    const nonneg = state.nonneg.has(id);
    const whole = state.int.has(id);
    let bounded = false;
    for (const [key, c] of state.lt)
      if (baseOf(key) === id && Math.abs(c) <= 2 ** 40) bounded = true;
    // `| 0` turns NaN into 0 and wraps past int32, so a wrapped step also needs the bound that rules a wrap out.
    const exact =
      whole &&
      nonneg &&
      bounded &&
      Math.abs(k) <= 2 ** 31 &&
      (!wrapped || k < 0 || noWrap(state, id, k));
    out.nonneg.delete(id);
    out.int.delete(id);
    for (const key of state.lt.keys()) if (baseOf(key) === id) out.lt.delete(key);
    if (wrapped || whole) out.int.add(id);
    if (exact) {
      for (const [key, c] of state.lt) if (baseOf(key) === id) out.lt.set(key, c - k);
      if (k >= 0) out.nonneg.add(id);
    } else if (!wrapped && nonneg && k >= 0) {
      // Rounding is monotone, so a sum of non-negative numbers stays non-negative; nothing else survives.
      out.nonneg.add(id);
    }
    if ((nonneg && !out.nonneg.has(id)) || (whole && !out.int.has(id)))
      for (const v of failed) v.add(id);
    return out;
  };

  /** The state after `id = value`. */
  const assign = (state: State, id: string, value: IrExpr): State => {
    let inner = value;
    let wrapped = false;
    if (value.kind === "bin" && value.op === "|" && integer(value.right) === 0) {
      wrapped = true;
      inner = value.left;
    }
    const offset = offsetForm(inner);
    if (offset !== null && offset.base === id) return step(state, id, offset.k, wrapped);
    const out = kill(state, new Set([id]));
    if (nonnegValue(state, value)) out.nonneg.add(id);
    if (intValue(state, value)) out.int.add(id);
    if ((state.nonneg.has(id) && !out.nonneg.has(id)) || (state.int.has(id) && !out.int.has(id)))
      for (const v of failed) v.add(id);
    return out;
  };

  /** What the comparison `cond` adds to the facts on its `outcome` path. `written` holds the locals its operands wrote:
   * the comparison read their values before the writes, so it says nothing about them afterwards. */
  const compareFacts = (
    state: State,
    cond: IrExpr & { kind: "bin" },
    outcome: boolean,
    written: ReadonlySet<string>,
  ): State => {
    const { op, left, right } = cond;
    if (op !== "<" && op !== "<=" && op !== ">" && op !== ">=") return state;
    let out = state;
    // The comparison that holds, as `p < q` or `p <= q`. When it is the false edge of an ordered comparison a NaN
    // operand also takes it, which `lt` allows for.
    const holds = outcome ? op : op === "<" ? ">=" : op === "<=" ? ">" : op === ">" ? "<=" : "<";
    const ascending = holds === "<" || holds === "<=";
    const p = offsetForm(ascending ? left : right);
    const q = lengthForm(ascending ? right : left);
    // The bound moves the literals across the comparison (`i - 2 < n - 4` is `i + 2 < n`), which is only the same
    // statement over integers: a number with a fraction rounds its sums differently. The facts are kept for small
    // literals, and a read of one needs its base to be an integer (inBounds).
    if (
      p !== null &&
      q !== null &&
      !written.has(p.base) &&
      Math.abs(p.k) <= 2 ** 31 &&
      q.m <= 2 ** 31
    ) {
      const c = p.k + q.m + (holds === "<" || holds === ">" ? 0 : -1);
      const key = ltKey(p.base, q.string);
      if ((out.lt.get(key) ?? -Infinity) < c) {
        out = copy(out);
        out.lt.set(key, c);
      }
    }
    // `x >= 0` and `x > 0` hold only for a number that is at least 0.
    if (outcome) {
      const x =
        (op === ">=" || op === ">") && integer(right) === 0
          ? offsetForm(left)
          : (op === "<=" || op === "<") && integer(left) === 0
            ? offsetForm(right)
            : null;
      if (x !== null && x.k === 0 && x.base !== ZERO && !written.has(x.base)) {
        out = copy(out);
        out.nonneg.add(x.base);
      }
    }
    return out;
  };

  /** The states after `cond` on the path where it was true and on the path where it was false, in evaluation order:
   * an operand evaluated later cannot restore a fact that an earlier write killed. */
  const condStates = (cond: IrExpr, state: State): { yes: State; no: State } => {
    if (cond.kind === "unary" && cond.op === "!") {
      const inner = condStates(cond.operand, state);
      return { yes: inner.no, no: inner.yes };
    }
    if (cond.kind === "logical") {
      const left = condStates(cond.left, state);
      if (cond.op === "&&") {
        const right = condStates(cond.right, left.yes);
        return { yes: right.yes, no: intersect(left.no, right.no) };
      }
      const right = condStates(cond.right, left.no);
      return { yes: intersect(left.yes, right.yes), no: right.no };
    }
    if (cond.kind === "bin" && ["<", "<=", ">", ">="].includes(cond.op)) {
      const after = walkExpr(cond.right, walkExpr(cond.left, state));
      const written = new Set([...writesIn(cond.left), ...writesIn(cond.right)]);
      return {
        yes: compareFacts(after, cond, true, written),
        no: compareFacts(after, cond, false, written),
      };
    }
    const after = walkExpr(cond, state);
    return { yes: after, no: after };
  };

  /** Whether the read is of a code unit in this state: its index is a literal, or an integer local that is at least 0,
   * and below the length. Without the integer fact nothing is proven, because the bound was derived by moving
   * literals across a comparison, and over numbers with a fraction that rearrangement is not exact. */
  const inBounds = (state: State, read: IrExpr & { kind: "strIntrinsic" }): boolean => {
    const index = read.args[0];
    const string = stringOf(read.receiver);
    if (string === null || index === undefined) return false;
    const at = offsetForm(index);
    if (at === null || at.k < 0 || at.k > 2 ** 31) return false;
    if (at.base !== ZERO && !(state.nonneg.has(at.base) && state.int.has(at.base))) return false;
    const c = state.lt.get(ltKey(at.base, string));
    return c !== undefined && c >= at.k;
  };

  // Every visit of a read, outside the trial passes that find a loop's facts: it is proven when all visits prove it.
  const visits = new Map<IrExpr, boolean>();

  /** Walks an expression in evaluation order; returns the state after it. */
  const walkExpr = (e: IrExpr, state: State): State => {
    switch (e.kind) {
      case "varRef":
      case "numLit":
        return state;
      case "logical": {
        const { yes, no } = condStates(e, state);
        return intersect(yes, no);
      }
      case "ternary": {
        const cond = condStates(e.cond, state);
        return intersect(walkExpr(e.then, cond.yes), walkExpr(e.else_, cond.no));
      }
      case "strIntrinsic": {
        let after = walkExpr(e.receiver, state);
        for (const arg of e.args) after = walkExpr(arg, after);
        if (e.method === "charCodeAt" && dry === 0)
          visits.set(e, (visits.get(e) ?? true) && inBounds(after, e));
        return after;
      }
      default: {
        // A write inside a larger expression is not followed: nothing about the local survives it.
        const written = writesIn(e);
        for (const id of written) for (const v of failed) v.add(id);
        const before = kill(state, written);
        everyExprChild(
          e,
          (child) => {
            walkExpr(child, before);
            return true;
          },
          (child) => {
            walkStmt(child, EMPTY);
            return true;
          },
        );
        return before;
      }
    }
  };

  /** A statement that is not followed: its parts see no facts, and nothing it writes survives it. */
  const unfollowed = (s: IrStmt, state: State): State => {
    everyStmtChild(
      s,
      (e) => {
        walkExpr(e, EMPTY);
        return true;
      },
      (child) => {
        walkStmt(child, EMPTY);
        return true;
      },
    );
    const written = writesIn(s);
    for (const id of written) for (const v of failed) v.add(id);
    return kill(state, written);
  };

  const walkList = (list: readonly IrStmt[], state: State): State | null => {
    let current: State | null = state;
    for (const s of list) {
      if (current === null) return null;
      current = walkStmt(s, current);
    }
    return current;
  };

  /** One walk of a loop from the state at its head. */
  const pass = (s: IrStmt & { kind: "while" | "for" }, head: State): void => {
    const inside = s.cond === null ? head : condStates(s.cond, head).yes;
    const body = walkList(s.body, inside);
    if (s.kind === "for" && s.update !== null) {
      const next = continues[continues.length - 1]!.reduce(join, body);
      if (next !== null) walkStmt(s.update, next);
    }
  };

  /** The state after a loop. A local that is at least 0 on entry stays so at every head when each write of it in the
   * loop keeps it; the trial passes drop the locals whose writes do not, until the set is stable. */
  const loop = (s: IrStmt & { kind: "while" | "for" }, state: State): State | null => {
    if (s.labels !== undefined && s.labels.length > 0) return unfollowed(s, state);
    let entry = state;
    if (s.kind === "for" && s.init !== null) {
      const after = walkStmt(s.init, state);
      if (after === null) return null;
      entry = after;
    }
    const written = writesIn(s.kind === "for" ? { ...s, init: null } : s);
    let candidates = new Set([...entry.nonneg, ...entry.int].filter((id) => written.has(id)));
    for (;;) {
      const head: State = { nonneg: new Set(), int: new Set(), lt: new Map() };
      for (const id of entry.nonneg)
        if (!written.has(id) || candidates.has(id)) head.nonneg.add(id);
      for (const id of entry.int) if (!written.has(id) || candidates.has(id)) head.int.add(id);
      for (const [key, c] of entry.lt) if (!written.has(baseOf(key))) head.lt.set(key, c);
      const lost = new Set<string>();
      failed.push(lost);
      continues.push([]);
      dry++;
      try {
        pass(s, head);
      } finally {
        dry--;
        continues.pop();
        failed.pop();
      }
      const kept = new Set([...candidates].filter((id) => !lost.has(id)));
      if (kept.size === candidates.size) {
        failed.push(new Set());
        continues.push([]);
        try {
          pass(s, head);
        } finally {
          continues.pop();
          failed.pop();
        }
        return head;
      }
      candidates = kept;
    }
  };

  const walkStmt = (s: IrStmt, state: State): State | null => {
    switch (s.kind) {
      case "varDecl": {
        const after = s.init === null ? state : walkExpr(s.init, state);
        return s.init !== null && isNumber(s.localId)
          ? assign(after, s.localId, s.init)
          : kill(after, new Set([s.localId]));
      }
      case "assign": {
        const after = walkExpr(s.value, state);
        return isNumber(s.localId)
          ? assign(after, s.localId, s.value)
          : kill(after, new Set([s.localId]));
      }
      case "exprStmt":
        return s.expr.kind === "incDec" && isNumber(s.expr.localId)
          ? step(state, s.expr.localId, s.expr.op === "+" ? 1 : -1, false)
          : walkExpr(s.expr, state);
      case "if": {
        const cond = condStates(s.cond, state);
        const taken = walkList(s.then, cond.yes);
        const skipped = cond.no;
        return join(taken, s.else_ === null ? skipped : walkList(s.else_, skipped));
      }
      case "return":
      case "throw":
        if (s.value !== null) walkExpr(s.value, state);
        return null;
      case "break":
      case "rethrow":
      case "runtimeFence":
        return null;
      case "continue":
        continues[continues.length - 1]?.push(state);
        return null;
      case "block":
        return s.labels !== undefined && s.labels.length > 0
          ? unfollowed(s, state)
          : walkList(s.body, state);
      case "while":
      case "for":
        return loop(s, state);
      case "doWhile":
      case "switch":
      case "forOf":
      case "tryCatch":
        return unfollowed(s, state);
      default: {
        // The rest are made of expressions only (stores into arrays and fields), evaluated in order.
        let after = state;
        everyStmtChild(
          s,
          (e) => {
            after = walkExpr(e, after);
            return true;
          },
          (child) => {
            walkStmt(child, EMPTY);
            return true;
          },
        );
        return kill(after, writesIn(s));
      }
    }
  };

  walkList(fn.body, EMPTY);
  for (const [read, ok] of visits) if (ok) proven.set(read, CODE_UNIT);
  return proven;
}
