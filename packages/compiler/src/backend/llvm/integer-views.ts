import type { IrExpr, IrFunction, IrStmt } from "../../ir/ir.js";
import { everyExprChild, everyStmtChild } from "../../ir/traverse.js";
import { byteNumberAccess } from "../../ir/byte-numbers.js";
import { eachNodeOfKinds, type IrNodeIndex, type IrNodeKind } from "../../ir/node-index.js";

const LOOP_KINDS: readonly IrNodeKind[] = ["for", "forOf", "while", "doWhile"];

/** Keep a computed ToUint32 view beside an ordinary number when integer
 * consumers in loops can reuse it. The number remains authoritative for floating
 * arithmetic, signed zero, returns and zero-iteration loops. Only explicit
 * local stores maintain these views; captures and implicit binders stay on
 * the ordinary path. No range or integer assumption is made about inputs.
 *
 * A declared local that only ever holds bitwise results (`c = units[i] | 0`)
 * also gets a view when a loop compares it: its stores already have the
 * integer, and compares of the view stay integer compares. Without it each
 * compare converts the stored number back, and LLVM moves that number's
 * conversion into the join of a NaN-coded typed-array read (`phi [sitofp x,
 * 0.0]`), where nothing folds it back to the integer. */
export function findIntegerViews(
  fn: IrFunction,
  nodes?: IrNodeIndex,
  finiteU32Inputs?: ReadonlySet<IrExpr>,
  compareMayUseWord?: (read: IrExpr) => boolean,
  mayAddRanges?: (node: IrExpr | IrStmt) => boolean,
): Set<string> {
  const wanted = new Set<string>();
  if (fn.async || fn.generator) return wanted;
  // Every view is wanted inside a loop: a body without one wants none.
  let loops = false;
  eachNodeOfKinds(fn, nodes?.scan(LOOP_KINDS), (node, statement) => {
    if (statement && LOOP_KINDS.includes(node.kind)) loops = true;
    return !loops;
  });
  if (!loops) return wanted;
  const initialized = new Set(fn.params.map((p) => p.localId));
  const excluded = new Set(
    [...(fn.captures ?? []), ...(fn.classCaptures ?? [])].map((c) => c.localId),
  );
  // Start with the original demand. A guard can remove it only if every
  // other read in the function is a plain numeric comparison. Unknown consumers keep
  // the view; this proof does not need a list of lowering intrinsics.
  let guardedOnly: Set<string> | undefined;
  if (finiteU32Inputs?.size) {
    guardedOnly = new Set();
    for (const use of finiteU32Inputs) if (use.kind === "varRef") guardedOnly.add(use.localId);
  }
  let loopDepth = 0;
  const operand = (expr: IrExpr): void => {
    if (loopDepth > 0 && expr.kind === "varRef" && expr.type.kind === "f64")
      wanted.add(expr.localId);
  };
  const declared = new Set<string>();
  const compared = new Set<string>();
  const nonBitwise = new Set<string>(fn.params.map((p) => p.localId));
  const stored = (localId: string, value: IrExpr | null | undefined): void => {
    if (!value || !bitwiseValue(value)) nonBitwise.add(localId);
  };
  const expr = (node: IrExpr): boolean => {
    if (guardedOnly?.size && loopDepth && mayAddRanges?.(node)) guardedOnly.clear();
    if (guardedOnly?.size && node.kind === "varRef" && !finiteU32Inputs?.has(node))
      guardedOnly.delete(node.localId);
    if (node.kind === "assignExpr") stored(node.localId, node.value);
    else if (node.kind === "incDec") nonBitwise.add(node.localId);
    else if (node.kind === "bin" && COMPARES.has(node.op)) {
      for (const side of [node.left, node.right]) {
        if (side.kind !== "varRef" || side.type.kind !== "f64") continue;
        if (loopDepth > 0) compared.add(side.localId);
        // A direct comparison can spend the eager word too, for example a
        // charCodeAt local compared to a literal. Ask its existing range
        // owner; if demand is unknown, keep the view.
        if (guardedOnly?.has(side.localId) && compareMayUseWord?.(side) !== false)
          guardedOnly.delete(side.localId);
      }
      if (guardedOnly?.size && node.left.type.kind === "f64" && node.right.type.kind === "f64") {
        if (node.left.kind !== "varRef") expr(node.left);
        if (node.right.kind !== "varRef") expr(node.right);
        return true;
      }
    }
    if (
      node.kind === "bin" &&
      (node.op === "&" ||
        node.op === "|" ||
        node.op === "^" ||
        node.op === "<<" ||
        node.op === ">>" ||
        node.op === ">>>")
    ) {
      operand(node.left);
      operand(node.right);
    } else if (node.kind === "unary" && node.op === "~") operand(node.operand);
    else if (node.kind === "libCall" && (node.fn === "math.imul" || node.fn === "math.clz32")) {
      for (const arg of node.args) operand(arg);
    } else if (node.kind === "bytesIntrinsic") {
      const numeric = byteNumberAccess(node);
      if (numeric?.write && !numeric.floating && numeric.width <= 4)
        operand(node.args[numeric.valueArg]!);
    }
    return everyExprChild(node, expr, stmt);
  };
  const stmt = (node: IrStmt): boolean => {
    const loop =
      node.kind === "for" ||
      node.kind === "forOf" ||
      node.kind === "while" ||
      node.kind === "doWhile";
    if (loop) loopDepth++;
    if (guardedOnly?.size && loopDepth && mayAddRanges?.(node)) guardedOnly.clear();
    if (node.kind === "varDecl") {
      initialized.add(node.localId);
      declared.add(node.localId);
      stored(node.localId, node.init);
    } else if (node.kind === "assign") stored(node.localId, node.value);
    if (node.kind === "forOf") excluded.add(node.localId);
    // Canonical induction is maintained separately by the loop emitter.
    if (node.kind === "for" && node.init?.kind === "varDecl") excluded.add(node.init.localId);
    if (
      node.kind === "bytesSet" &&
      node.arr.type.kind === "bytes" &&
      node.arr.type.elem !== "f32" &&
      node.arr.type.elem !== "f64" &&
      node.arr.type.elem !== "u8c"
    )
      operand(node.value);
    const result = everyStmtChild(node, expr, stmt);
    if (loop) loopDepth--;
    return result;
  };
  // A conversion observed only after a floating loop must not add work to
  // each iteration. Expression results still carry their existing views.
  fn.body.every(stmt);
  if (guardedOnly) for (const id of guardedOnly) wanted.delete(id);
  for (const id of compared) if (declared.has(id) && !nonBitwise.has(id)) wanted.add(id);
  const eligible = new Set(
    fn.locals
      .filter(
        (local) =>
          local.type.kind === "f64" &&
          !local.boxed &&
          !local.tdz &&
          initialized.has(local.id) &&
          !excluded.has(local.id),
      )
      .map((local) => local.id),
  );
  for (const id of wanted) if (!eligible.has(id)) wanted.delete(id);
  return wanted;
}

const COMPARES = new Set(["===", "!==", "<", "<=", ">", ">="]);

/** Whether a value is always a bitwise result, whose ToUint32 view is free. */
function bitwiseValue(value: IrExpr): boolean {
  if (value.kind === "bin")
    return (
      value.op === "&" ||
      value.op === "|" ||
      value.op === "^" ||
      value.op === "<<" ||
      value.op === ">>" ||
      value.op === ">>>"
    );
  if (value.kind === "unary") return value.op === "~";
  return value.kind === "libCall" && (value.fn === "math.imul" || value.fn === "math.clz32");
}
