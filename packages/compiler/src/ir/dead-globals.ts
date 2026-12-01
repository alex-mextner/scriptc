import type { IrExpr, IrFunction, IrGlobal, IrModule, IrStmt } from "./ir.js";
import {
  eachNodeOfKinds,
  type IrNodeIndex,
  type IrNodeKind,
  LOCAL_BINDING_KINDS,
} from "./node-index.js";

const GLOBAL_USE_KINDS: readonly IrNodeKind[] = [
  ...LOCAL_BINDING_KINDS,
  "varRef",
  "tryCatch",
  "closure",
];

/** Maximum element length of `new TypedArray(len)` considered guaranteed
 * non-throwing (well below JS RangeError limits and safe to elide when unread). */
const MAX_PURE_TYPED_ARRAY_LEN = 0x1000_0000;

function isPureNumericLiteral(expr: IrExpr): boolean {
  if (expr.kind === "numLit") return Number.isFinite(expr.value);
  if (expr.kind === "unary" && (expr.op === "-" || expr.op === "~")) {
    return isPureNumericLiteral(expr.operand);
  }
  return false;
}

/** True when `expr` is provably pure and non-throwing, so evaluating and
 * discarding it is observationally identical to not evaluating it at all. */
function isPureConstantInitializer(expr: IrExpr): boolean {
  switch (expr.kind) {
    case "numLit":
      return Number.isFinite(expr.value);
    case "strLit":
    case "boolLit":
    case "unitLit":
      return true;
    case "unary":
      return (
        (expr.op === "-" || expr.op === "~" || expr.op === "!") &&
        isPureConstantInitializer(expr.operand)
      );
    case "bin":
      return (
        (expr.op === "+" ||
          expr.op === "-" ||
          expr.op === "*" ||
          expr.op === "&" ||
          expr.op === "|" ||
          expr.op === "^" ||
          expr.op === "<<" ||
          expr.op === ">>" ||
          expr.op === ">>>" ||
          expr.op === "===" ||
          expr.op === "!==" ||
          expr.op === "<" ||
          expr.op === "<=" ||
          expr.op === ">" ||
          expr.op === ">=") &&
        isPureConstantInitializer(expr.left) &&
        isPureConstantInitializer(expr.right)
      );
    case "unionWrap":
    case "dynFrom":
      return isPureConstantInitializer(expr.value);
    case "arrayLit":
      return (
        (expr.spreads === undefined || expr.spreads.length === 0) &&
        expr.elems.every(isPureConstantInitializer)
      );
    case "recordLit":
      return expr.fields.every((f) => isPureConstantInitializer(f.value));
    case "bytesNew": {
      if (expr.from === true) return false;
      if (expr.source === null) return true;
      if (expr.source.kind === "numLit") {
        return (
          Number.isInteger(expr.source.value) &&
          expr.source.value >= 0 &&
          expr.source.value <= MAX_PURE_TYPED_ARRAY_LEN
        );
      }
      if (expr.source.kind === "arrayLit") {
        return (
          (expr.source.spreads === undefined || expr.source.spreads.length === 0) &&
          expr.source.elems.every(isPureNumericLiteral)
        );
      }
      return false;
    }
    case "constCell":
      return isPureConstantInitializer(expr.index);
    default:
      return false;
  }
}

/** True when `fn` is a synchronous module initializer (`%init...`). */
function isSyncModuleInit(fn: IrFunction): boolean {
  return (
    fn.name.startsWith("%init") &&
    !fn.async &&
    !fn.generator &&
    (fn.captures === undefined || fn.captures.length === 0)
  );
}

/** Remove top-level (or unlabeled-block) `assign` statements targeting any
 * global id in `dropped`. */
function stripDroppedAssigns(
  stmts: readonly IrStmt[],
  dropped: ReadonlySet<string>,
): { body: IrStmt[]; changed: boolean } {
  let changed = false;
  const out: IrStmt[] = [];
  for (const s of stmts) {
    if (s.kind === "assign" && dropped.has(s.localId)) {
      changed = true;
      continue;
    }
    if (s.kind === "block" && (!s.labels || s.labels.length === 0)) {
      const inner = stripDroppedAssigns(s.body, dropped);
      if (inner.changed) {
        changed = true;
        if (inner.body.length > 0) out.push({ ...s, body: inner.body });
        continue;
      }
    }
    out.push(s);
  }
  return { body: changed ? out : (stmts as IrStmt[]), changed };
}

/** Drop unread module globals whose sole write is a pure, non-throwing
 * initializer in a synchronous module initializer (such as a large constant
 * lookup table whose only readers were eliminated by dead-branch pruning).
 *
 * Library builds keep all globals because an embedder can inspect module state
 * across entries. Compiler-internal globals (no `source`) are untouched. */
export function pruneUnreadPureGlobals(mod: IrModule, nodes?: IrNodeIndex): IrModule {
  if (mod.lib || !mod.globals?.length) return mod;

  const globalById = new Map<string, IrGlobal>();
  const referencedInitFlags = new Set<string>();
  for (const g of mod.globals) {
    globalById.set(g.id, g);
    if (g.initFlag !== undefined) referencedInitFlags.add(g.initFlag);
  }

  const read = new Set<string>();
  const captured = new Set<string>();
  const writeCounts = new Map<string, number>();

  for (const cls of mod.classes ?? []) {
    for (const c of cls.localCaptures ?? []) captured.add(c.localId);
  }

  const scan = nodes?.scan(GLOBAL_USE_KINDS);
  for (const fn of mod.functions) {
    for (const c of fn.captures ?? []) captured.add(c.localId);
    for (const c of fn.classCaptures ?? []) captured.add(c.localId);
    eachNodeOfKinds(fn, scan, (node) => {
      if (node.kind === "varRef") {
        if (globalById.has(node.localId)) read.add(node.localId);
      } else if (node.kind === "closure") {
        for (const id of node.captures) {
          if (globalById.has(id)) captured.add(id);
        }
      } else if (node.kind === "tryCatch") {
        if (node.catchLocalId && globalById.has(node.catchLocalId)) {
          writeCounts.set(node.catchLocalId, (writeCounts.get(node.catchLocalId) ?? 0) + 1);
        }
      } else if ("localId" in node && typeof node.localId === "string") {
        if (globalById.has(node.localId)) {
          writeCounts.set(node.localId, (writeCounts.get(node.localId) ?? 0) + 1);
        }
      }
    });
  }

  // Locate pure single-write assignments inside synchronous module initializers.
  const pureInitCandidates = new Set<string>();
  const scanTopStmts = (stmts: readonly IrStmt[]): void => {
    for (const s of stmts) {
      if (s.kind === "block" && (!s.labels || s.labels.length === 0)) {
        scanTopStmts(s.body);
        continue;
      }
      if (s.kind === "assign") {
        const g = globalById.get(s.localId);
        if (
          g !== undefined &&
          g.source !== undefined &&
          !read.has(g.id) &&
          !captured.has(g.id) &&
          !referencedInitFlags.has(g.id) &&
          writeCounts.get(g.id) === 1 &&
          isPureConstantInitializer(s.value)
        ) {
          pureInitCandidates.add(g.id);
        }
      }
    }
  };
  for (const fn of mod.functions) {
    if (isSyncModuleInit(fn)) scanTopStmts(fn.body);
  }
  if (pureInitCandidates.size === 0) return mod;

  // Also drop any unread initFlag whose owner global(s) were all pruned.
  const dropped = new Set<string>(pureInitCandidates);
  const keptInitFlags = new Set<string>();
  for (const g of mod.globals) {
    if (!dropped.has(g.id) && g.initFlag !== undefined) keptInitFlags.add(g.initFlag);
  }
  for (const id of pureInitCandidates) {
    const flag = globalById.get(id)?.initFlag;
    if (
      flag !== undefined &&
      !keptInitFlags.has(flag) &&
      !read.has(flag) &&
      !captured.has(flag) &&
      writeCounts.get(flag) === 1
    ) {
      dropped.add(flag);
    }
  }

  let anyFnChanged = false;
  const functions = mod.functions.map((fn) => {
    if (!isSyncModuleInit(fn)) return fn;
    const stripped = stripDroppedAssigns(fn.body, dropped);
    if (!stripped.changed) return fn;
    anyFnChanged = true;
    return { ...fn, body: stripped.body };
  });
  if (!anyFnChanged) return mod;

  return {
    ...mod,
    functions,
    globals: mod.globals.filter((g) => !dropped.has(g.id)),
  };
}
