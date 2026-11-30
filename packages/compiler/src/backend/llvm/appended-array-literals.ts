/* Empty array literals that are about to receive elements.
 *
 * These construct through scr_arr_new_small / scr_arr_new_ops_small, which
 * keep the first slots in the array's own block. Reserving slots for every
 * empty literal would grow the arrays that stay empty (`cond ? xs : []`,
 * `?? []`, an empty flatMap result), so reserve only where the literal
 * initializes storage that the module appends to: a local or global binding that is a push/unshift/splice
 * receiver or an indexed-write target, or a class or record field that is
 * one directly or through a binding read from it. The choice never changes
 * behavior. */

import { unitLoopCounter } from "../../ir/integer-loops.js";
import type { IrExpr, IrLocal, IrModule, IrStmt } from "../../ir/ir.js";
import { eachNodeOfKinds, type IrNodeIndex, type IrNodeKind } from "../../ir/node-index.js";
import { everyExprChild, everyStmtChild } from "../../ir/traverse.js";

const APPENDING_METHODS: ReadonlySet<string> = new Set([
  "push",
  "pushSpread",
  "unshift",
  "unshiftSpread",
  "splice",
  "spliceInsert",
]);

function isEmptyLiteral(e: IrExpr): boolean {
  return (
    e.kind === "arrayLit" &&
    e.elems.length === 0 &&
    e.capacity === undefined &&
    e.type.kind === "array"
  );
}

/** The nodes that name an appended binding or field, and the stores that
 * initialize one. */
const TARGET_KINDS: readonly IrNodeKind[] = [
  "arrIntrinsic",
  "assignExpr",
  "arraySet",
  "varDecl",
  "assign",
];
const STORE_KINDS: readonly IrNodeKind[] = [
  "assignExpr",
  "varDecl",
  "assign",
  "fieldSet",
  "recordSet",
];

export function findAppendedArrayLiterals(
  module: IrModule,
  index?: IrNodeIndex,
): ReadonlySet<IrExpr> {
  // Bindings are function-scoped by id; module globals are shared.
  const localsOf = new Map<string, ReadonlySet<string>>();
  for (const fn of module.functions) {
    localsOf.set(
      fn.name,
      new Set([...fn.locals.map((local) => local.id), ...fn.params.map((p) => p.localId)]),
    );
  }
  const bindingKey = (fn: string, localId: string): string =>
    localsOf.get(fn)?.has(localId) ? `${fn}\0${localId}` : localId;
  const fieldKey = (owner: string, field: string): string => `${owner}.${field}`;

  const fieldOf = (e: IrExpr | null): string | null =>
    e?.kind === "fieldGet"
      ? fieldKey(e.className, e.field)
      : e?.kind === "recordGet"
        ? fieldKey(e.shapeId, e.field)
        : null;
  const appendedBindings = new Set<string>();
  const appendedFields = new Set<string>();
  // Bindings that hold a field's array (`const d = this.d; d.push(x)`, and
  // the receiver temporaries the frontend introduces) append to the field.
  const fieldAliases = new Map<string, string[]>();
  const noteAlias = (fn: string, localId: string, value: IrExpr | null): void => {
    const field = fieldOf(value);
    if (field === null) return;
    const key = bindingKey(fn, localId);
    fieldAliases.set(key, [...(fieldAliases.get(key) ?? []), field]);
  };
  const noteTarget = (fn: string, target: IrExpr): void => {
    if (target.kind === "varRef") appendedBindings.add(bindingKey(fn, target.localId));
    const field = fieldOf(target);
    if (field !== null) appendedFields.add(field);
  };
  const targets = index?.scan(TARGET_KINDS);
  for (const fn of module.functions) {
    eachNodeOfKinds(fn, targets, (node) => {
      if (node.kind === "arrIntrinsic" && APPENDING_METHODS.has(node.method))
        noteTarget(fn.name, node.receiver);
      else if (node.kind === "assignExpr") noteAlias(fn.name, node.localId, node.value);
      else if (node.kind === "arraySet") noteTarget(fn.name, node.arr);
      else if (node.kind === "varDecl") noteAlias(fn.name, node.localId, node.init);
      else if (node.kind === "assign") noteAlias(fn.name, node.localId, node.value);
    });
  }
  for (const binding of appendedBindings)
    for (const field of fieldAliases.get(binding) ?? []) appendedFields.add(field);

  const result = new Set<IrExpr>();
  if (appendedBindings.size === 0 && appendedFields.size === 0) return result;
  const consider = (value: IrExpr | null, appended: boolean): void => {
    if (value && appended && isEmptyLiteral(value)) result.add(value);
  };
  const stores = index?.scan(STORE_KINDS);
  for (const fn of module.functions) {
    const binding = (localId: string): boolean =>
      appendedBindings.has(bindingKey(fn.name, localId));
    eachNodeOfKinds(fn, stores, (node) => {
      if (node.kind === "assignExpr") consider(node.value, binding(node.localId));
      else if (node.kind === "varDecl") consider(node.init, binding(node.localId));
      else if (node.kind === "assign") consider(node.value, binding(node.localId));
      else if (node.kind === "fieldSet")
        consider(node.value, appendedFields.has(fieldKey(node.className, node.field)));
      else if (node.kind === "recordSet")
        consider(node.value, appendedFields.has(fieldKey(node.shapeId, node.field)));
    });
  }
  return result;
}

/** The capacity an empty literal is constructed with: `length`, evaluated
 * just before the construction, and the capacity hint the construction
 * consumes when one gave it. */
export interface ReservedLength {
  literal: IrExpr;
  length: IrExpr;
  hint: (IrStmt & { kind: "arraySetLength" }) | null;
}

/** `const xs = []` directly followed by a capacity hint for `xs` (an
 * `arraySetLength` with `reserve`) whose length reads only literals and
 * other locals: the literal can be constructed with that capacity, and the
 * hint then has nothing left to do. */
export function reservedArrayLength(stmts: readonly IrStmt[], i: number): ReservedLength | null {
  const decl = stmts[i];
  const next = stmts[i + 1];
  if (decl?.kind !== "varDecl" || decl.init === null || !isEmptyLiteral(decl.init)) return null;
  if (next?.kind !== "arraySetLength" || next.reserve !== true) return null;
  if (next.arr.kind !== "varRef" || next.arr.localId !== decl.localId) return null;
  return plainLength(next.length, decl.localId)
    ? { literal: decl.init, length: next.length, hint: next }
    : null;
}

function plainLength(e: IrExpr, array: string): boolean {
  switch (e.kind) {
    case "numLit":
      return true;
    case "varRef":
      return e.localId !== array;
    case "bin":
      return plainLength(e.left, array) && plainLength(e.right, array);
    case "ternary":
      return (
        plainLength(e.cond, array) && plainLength(e.then, array) && plainLength(e.else_, array)
      );
    default:
      return false;
  }
}

/** `const xs = []` directly followed by a loop that counts `i` from 0 by 1
 * while `i < n` and appends to `xs` once per iteration: one `xs.push(v)`
 * among the statements of its body, no other mention of `xs` in the loop,
 * and no `break` or `continue` that ends the loop or skips the rest of an
 * iteration. Unless the function returns or throws first, `xs` holds `n`
 * elements after the loop, so the literal can be constructed with capacity
 * for them instead of growing at each power of two.
 *
 * `n` is a plain length (plainLength) or the `length` of an array or byte
 * view that a local holds or that field reads reach from one, and names
 * neither `xs` nor `i`. Reading it once more before the construction has no
 * effect, and the counter's declaration between the two changes nothing it
 * reads. The capacity never changes behavior. */
export function appendingLoopLength(
  stmts: readonly IrStmt[],
  i: number,
  locals: ReadonlyMap<string, IrLocal>,
): ReservedLength | null {
  const decl = stmts[i];
  const loop = stmts[i + 1];
  if (decl?.kind !== "varDecl" || decl.init === null || !isEmptyLiteral(decl.init)) return null;
  if (loop?.kind !== "for") return null;
  const counted = unitLoopCounter(loop, locals);
  if (counted === null) return null;
  const xs = decl.localId;
  const length = counted.limit;
  const viewLength =
    (length.kind === "arrIntrinsic" || length.kind === "bytesIntrinsic") &&
    length.method === "length" &&
    length.args.length === 0 &&
    fieldPath(length.receiver);
  if (!(viewLength || plainLength(length, xs))) return null;
  if (mentions(length, new Set([xs, counted.localId]), null)) return null;
  let receiver: IrExpr | null = null;
  for (const s of loop.body) {
    if (s.kind !== "exprStmt" || s.expr.kind !== "arrIntrinsic" || s.expr.method !== "push")
      continue;
    if (s.expr.receiver.kind !== "varRef" || s.expr.receiver.localId !== xs) continue;
    if (receiver !== null || s.expr.args.length !== 1) return null;
    receiver = s.expr.receiver;
  }
  if (receiver === null || stmtMentions(loop, new Set([xs]), receiver)) return null;
  if (loop.body.some((s) => leavesIteration(s, false, false))) return null;
  return { literal: decl.init, length, hint: null };
}

/** A local, or a field read from one. */
function fieldPath(e: IrExpr): boolean {
  return (
    e.kind === "varRef" || ((e.kind === "fieldGet" || e.kind === "recordGet") && fieldPath(e.obj))
  );
}

/** Whether `e` reads, captures or assigns one of `ids` anywhere but at
 * `skip`. */
function mentions(e: IrExpr, ids: ReadonlySet<string>, skip: IrExpr | null): boolean {
  if (e === skip) return false;
  if ((e.kind === "varRef" || e.kind === "incDec" || e.kind === "assignExpr") && ids.has(e.localId))
    return true;
  if (e.kind === "closure" && e.captures.some((id) => ids.has(id))) return true;
  return !everyExprChild(
    e,
    (x) => !mentions(x, ids, skip),
    (s) => !stmtMentions(s, ids, skip),
  );
}

function stmtMentions(s: IrStmt, ids: ReadonlySet<string>, skip: IrExpr | null): boolean {
  if ((s.kind === "varDecl" || s.kind === "assign" || s.kind === "forOf") && ids.has(s.localId))
    return true;
  return !everyStmtChild(
    s,
    (x) => !mentions(x, ids, skip),
    (t) => !stmtMentions(t, ids, skip),
  );
}

/** Whether a `break` or `continue` in `s` ends the loop whose body holds it
 * or skips the rest of its iteration: a labeled one anywhere, an unlabeled
 * `continue` outside nested loops, an unlabeled `break` outside nested
 * loops and switches. */
function leavesIteration(s: IrStmt, nestedLoop: boolean, nestedSwitch: boolean): boolean {
  if (s.kind === "break") return s.label !== undefined || !(nestedLoop || nestedSwitch);
  if (s.kind === "continue") return s.label !== undefined || !nestedLoop;
  const loop =
    nestedLoop ||
    s.kind === "for" ||
    s.kind === "forOf" ||
    s.kind === "while" ||
    s.kind === "doWhile";
  const inSwitch = nestedSwitch || s.kind === "switch";
  return !everyStmtChild(
    s,
    () => true,
    (t) => !leavesIteration(t, loop, inSwitch),
  );
}
