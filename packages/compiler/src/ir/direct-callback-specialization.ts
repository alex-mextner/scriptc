import { writtenLocals } from "./callback-specialization.js";
import { extendContractsForClones } from "./clone-contracts.js";
import {
  CLASS_NORMALIZER,
  ERROR_READER_PROPERTIES,
  errorReaderName,
  withoutUnreachedFunctions,
} from "./function-references.js";
import {
  callSiteReturnType,
  funcHiddenParamCount,
  typeEquals,
  type IrExpr,
  type IrFunction,
  type IrModule,
  type IrStmt,
  type IrType,
} from "./ir.js";
import { eachNodeOfKinds, type IrNodeIndex, type IrNodeKind } from "./node-index.js";
import { AmbientReceiverReaders } from "./receiver-readers.js";
import { reparseExpr, reparseStmt } from "./serialize.js";
import { everyStmtList, mapExprChildren, mapStmtChildren } from "./traverse.js";

/** Largest body (IR nodes) copied for direct callback monomorphization. */
const MAX_FUNCTION_NODES = 400;
/** Distinct specialized copies allowed per higher-order function. */
const MAX_COPIES_PER_FUNCTION = 8;
/** Maximum specialization chain depth across distinct higher-order functions. */
const MAX_SPEC_DEPTH = 4;
/** Module-wide copied node budget: at least this many, or a share of module size. */
const MIN_COPIED_NODES = 8000;
const COPIED_NODE_FRACTION = 0.25;

type FuncType = Extract<IrType, { kind: "func" }>;
type CallExpr = Extract<IrExpr, { kind: "call" }>;
type CallValueExpr = Extract<IrExpr, { kind: "callValue" }>;

interface PureAdapter {
  factory: IrFunction;
  impl: IrFunction;
  callVal: CallValueExpr;
  capId: string;
  paramType: FuncType;
}

interface Candidate {
  fn: IrFunction;
  /** Parameter indexes that are strictly direct-call or forwarding only. */
  slots: number[];
  nodes: number;
}

interface ResolvedTarget {
  /** Stable deduplication key for this concrete callback target. */
  key: string;
  /** Capture-free function name (`captures === undefined`) or non-capturing lifted function. */
  kind: "direct" | "adapter";
  fnName: string;
  adapterName?: string;
}

const SCAN_KINDS: readonly IrNodeKind[] = ["varDecl", "call", "callValue", "selfRef"];

function isPureLiteral(expr: IrExpr): boolean {
  return (
    expr.kind === "unitLit" ||
    expr.kind === "numLit" ||
    expr.kind === "boolLit" ||
    expr.kind === "strLit"
  );
}

function isAmbientThisRead(expr: IrExpr | undefined): boolean {
  return (
    expr !== undefined &&
    expr.kind === "libCall" &&
    expr.fn === "dyn.this" &&
    expr.args.length === 0
  );
}

function countNodes(fn: IrFunction, index?: IrNodeIndex): number {
  const recorded = index?.nodeCount(fn);
  if (recorded !== undefined) return Math.min(recorded, MAX_FUNCTION_NODES + 1);
  let count = 0;
  everyStmtList(fn.body, {
    stmt: () => ++count <= MAX_FUNCTION_NODES,
    expr: () => ++count <= MAX_FUNCTION_NODES,
  });
  return count;
}

/** Recognizes a compiler-generated pure signature adapter factory
 * (`(f) => closure(impl, [f], adapts: true)` where `impl` only invokes `f`
 * with its parameters / literals and returns the result or void). */
function recognizePureAdapter(
  factory: IrFunction,
  functions: ReadonlyMap<string, IrFunction>,
): PureAdapter | null {
  if (
    factory.captures !== undefined ||
    factory.classCaptures?.length ||
    factory.async ||
    factory.generator !== undefined ||
    factory.params.length !== 1
  )
    return null;
  const factoryParam = factory.params[0]!;
  if (factoryParam.type.kind !== "func" || funcHiddenParamCount(factoryParam.type) !== 0)
    return null;
  if (factory.body.length !== 1) return null;
  const only = factory.body[0]!;
  if (only.kind !== "return" || only.value?.kind !== "closure") return null;
  const clos = only.value;
  if (
    clos.adapts !== true ||
    clos.captures.length !== 1 ||
    clos.captures[0] !== factoryParam.localId
  )
    return null;
  const impl = functions.get(clos.fnName);
  if (
    !impl ||
    impl.async ||
    impl.generator !== undefined ||
    impl.classCaptures?.length ||
    impl.captures?.length !== 1
  )
    return null;
  const capId = impl.captures[0]!.localId;
  const implLocals = new Map(impl.locals.map((l) => [l.id, l]));
  const paramIds = new Set<string>();
  for (const p of impl.params) {
    const local = implLocals.get(p.localId);
    if (!local || local.boxed || local.tdz) return null;
    paramIds.add(p.localId);
  }
  let callVal: CallValueExpr | null = null;
  if (impl.body.length === 1) {
    const s = impl.body[0]!;
    if (s.kind === "return" && s.value?.kind === "callValue") callVal = s.value;
    else if (
      s.kind === "exprStmt" &&
      s.expr.kind === "callValue" &&
      impl.returnType.kind === "void"
    )
      callVal = s.expr;
  } else if (impl.body.length === 2 && impl.returnType.kind === "void") {
    const s0 = impl.body[0]!;
    const s1 = impl.body[1]!;
    if (
      s0.kind === "exprStmt" &&
      s0.expr.kind === "callValue" &&
      s1.kind === "return" &&
      s1.value === null
    )
      callVal = s0.expr;
  }
  if (!callVal) return null;
  if (callVal.callee.kind !== "varRef" || callVal.callee.localId !== capId) return null;
  if (callVal.callee.type.kind !== "func" || funcHiddenParamCount(callVal.callee.type) !== 0)
    return null;
  if (callVal.receiver !== undefined && !isAmbientThisRead(callVal.receiver)) return null;
  for (const arg of callVal.args) {
    if (arg.kind === "varRef") {
      if (!paramIds.has(arg.localId)) return null;
    } else if (!isPureLiteral(arg)) {
      return null;
    }
  }
  return { factory, impl, callVal, capId, paramType: factoryParam.type };
}

/** Walks `fn.body` calling `visit(node, parent)` for every expression. */
function walkBodyWithParent(
  body: readonly IrStmt[],
  visit: (node: IrExpr, parent: IrExpr | IrStmt | null) => void,
): void {
  const walkExpr = (node: IrExpr, parent: IrExpr | IrStmt | null): void => {
    visit(node, parent);
    mapExprChildren(
      node,
      (child) => {
        walkExpr(child, node);
        return child;
      },
      (stmt) => {
        walkStmt(stmt);
        return stmt;
      },
    );
  };
  const walkStmt = (stmt: IrStmt): void => {
    mapStmtChildren(
      stmt,
      (child) => {
        walkExpr(child, stmt);
        return child;
      },
      (child) => {
        walkStmt(child);
        return child;
      },
    );
  };
  for (const stmt of body) walkStmt(stmt);
}

/** Monomorphize direct calls to higher-order functions whose callback
 * arguments resolve to statically known capture-free functions (top-level
 * declarations, static methods, non-capturing arrow/function expressions, or
 * pure signature adapters over them).
 *
 * When a callback parameter is only invoked directly (`callValue` with no
 * explicit receiver) or forwarded to another qualifying higher-order parameter
 * — never stored, returned, compared, captured, or reassigned — each call site
 * is routed to a specialized clone of the callee with the callback parameter
 * removed and every invocation rewritten into a direct IR `call` to the
 * concrete target function.
 *
 * This eliminates closure allocations, retain/release traffic, indirect calls,
 * and receiver/exception guards; enables LLVM inlining and auto-vectorization
 * across the callback boundary; and allows whole-module `computeMayThrow` and
 * `NoThrow` verification to prove specialized loops non-throwing even when
 * unrelated closures elsewhere in the module may throw. */
export function specializeDirectCallbacks(
  mod: IrModule,
  symbolName: (name: string) => string = (name) => name,
  index?: IrNodeIndex,
): IrModule {
  const functions = new Map<string, IrFunction>();
  for (const fn of mod.functions) functions.set(fn.name, fn);

  const adapters = new Map<string, PureAdapter>();
  for (const fn of mod.functions) {
    const adapter = recognizePureAdapter(fn, functions);
    if (adapter) adapters.set(fn.name, adapter);
  }

  const receiverReaders = new AmbientReceiverReaders(functions, index);
  const written = writtenLocals(mod, index);
  const tdzGlobals = new Set<string>();
  for (const g of mod.globals ?? []) if (g.tdz === true) tdzGlobals.add(g.id);

  const hasSelfRef = new Set<string>();
  const nodesOf = new Map<string, number>();
  // Single-definition non-TDZ non-boxed local bindings initialized to a pure
  // capture-free closure or adapter expression.
  const localDefs = new Map<string, Map<string, IrExpr>>();
  const hasCalls = new Set<string>();
  const hasCallValues = new Set<string>();
  let totalNodes = 0;

  const scan = index?.scan(SCAN_KINDS);
  for (const fn of mod.functions) {
    const nodes = countNodes(fn, index);
    nodesOf.set(fn.name, nodes);
    totalNodes += nodes;

    const paramIds = new Set(fn.params.map((p) => p.localId));
    const fnLocals = new Map(fn.locals.map((l) => [l.id, l]));
    const rebound = written.get(fn.name);
    const declCount = new Map<string, number>();
    const declInit = new Map<string, IrExpr>();
    let fnHasCall = false;
    let fnHasCallValue = false;

    eachNodeOfKinds(fn, scan, (node, statement) => {
      if (statement) {
        const stmt = node as IrStmt;
        if (stmt.kind === "varDecl") {
          const count = (declCount.get(stmt.localId) ?? 0) + 1;
          declCount.set(stmt.localId, count);
          if (count === 1 && stmt.init !== null) declInit.set(stmt.localId, stmt.init);
          else declInit.delete(stmt.localId);
        }
        return;
      }
      const expr = node as IrExpr;
      if (expr.kind === "selfRef") hasSelfRef.add(fn.name);
      else if (expr.kind === "call") fnHasCall = true;
      else if (expr.kind === "callValue") fnHasCallValue = true;
    });

    if (fnHasCall) hasCalls.add(fn.name);
    if (fnHasCallValue) hasCallValues.add(fn.name);

    const single = new Map<string, IrExpr>();
    for (const [id, init] of declInit) {
      if (paramIds.has(id)) continue;
      if (declCount.get(id) !== 1) continue;
      if (rebound?.has(id)) continue;
      const local = fnLocals.get(id);
      if (!local || local.type.kind !== "func" || local.boxed || local.tdz) continue;
      if (
        (init.kind === "closure" && !init.adapts && init.captures.length === 0) ||
        (init.kind === "call" && adapters.has(init.callee) && init.args.length === 1)
      ) {
        single.set(id, init);
      }
    }
    if (single.size > 0) localDefs.set(fn.name, single);
  }

  // Step 1: Identify candidate HOFs and collect per-slot usage facts.
  const excludedNames = new Set<string>([mod.entry, CLASS_NORMALIZER]);
  for (const prop of ERROR_READER_PROPERTIES) excludedNames.add(errorReaderName(prop));
  for (const link of mod.recordLinks ?? []) excludedNames.add(link.compose);

  const rawCandidates = new Map<string, IrFunction>();
  for (const fn of mod.functions) {
    if (
      excludedNames.has(fn.name) ||
      fn.async ||
      fn.generator !== undefined ||
      fn.captures !== undefined ||
      fn.classCaptures?.length ||
      fn.fastRead !== undefined ||
      fn.speculativeDispatch ||
      fn.jsEntry !== undefined ||
      fn.boxesSource === true ||
      fn.name.endsWith(".constructor") ||
      fn.name.startsWith("%dyn.class.") ||
      adapters.has(fn.name) ||
      nodesOf.get(fn.name)! > MAX_FUNCTION_NODES ||
      !fn.params.some((p) => p.type.kind === "func" && funcHiddenParamCount(p.type) === 0)
    )
      continue;
    rawCandidates.set(fn.name, fn);
  }

  // Per candidate: eligible slot set, direct callValue counts, and forwarding edges.
  const eligibleSlots = new Map<string, Set<number>>();
  const slotDirectCalls = new Map<string, number>();
  const forwardEdges = new Map<string, { callee: string; slot: number }[]>();
  const reverseEdges = new Map<string, string[]>();
  const slotKey = (fnName: string, slot: number): string => `${fnName}\0${slot}`;

  for (const fn of rawCandidates.values()) {
    const rebound = written.get(fn.name);
    const fnLocals = new Map(fn.locals.map((l) => [l.id, l]));
    const paramSlotById = new Map<string, number>();
    const okSlots = new Set<number>();
    fn.params.forEach((param, index) => {
      if (param.type.kind !== "func" || funcHiddenParamCount(param.type) !== 0) return;
      const local = fnLocals.get(param.localId);
      if (!local || local.boxed || local.tdz || rebound?.has(param.localId)) return;
      paramSlotById.set(param.localId, index);
      okSlots.add(index);
    });
    if (okSlots.size === 0) continue;

    walkBodyWithParent(fn.body, (node, parent) => {
      if (node.kind === "closure") {
        for (const id of node.captures) {
          const slot = paramSlotById.get(id);
          if (slot !== undefined) okSlots.delete(slot);
        }
        return;
      }
      if (node.kind === "classRef" && node.captures !== undefined) {
        for (const id of node.captures) {
          const slot = paramSlotById.get(id);
          if (slot !== undefined) okSlots.delete(slot);
        }
        return;
      }
      if (node.kind !== "varRef") return;
      const slot = paramSlotById.get(node.localId);
      if (slot === undefined || !okSlots.has(slot)) return;

      if (
        parent !== null &&
        parent.kind === "callValue" &&
        parent.callee === node &&
        parent.receiver === undefined &&
        parent.callee.type.kind === "func" &&
        funcHiddenParamCount(parent.callee.type) === 0
      ) {
        const key = slotKey(fn.name, slot);
        slotDirectCalls.set(key, (slotDirectCalls.get(key) ?? 0) + 1);
        return;
      }

      if (parent !== null && parent.kind === "call" && rawCandidates.has(parent.callee)) {
        let matched = false;
        const key = slotKey(fn.name, slot);
        for (let k = 0; k < parent.args.length; k++) {
          if (parent.args[k] === node) {
            matched = true;
            const list = forwardEdges.get(key) ?? [];
            list.push({ callee: parent.callee, slot: k });
            forwardEdges.set(key, list);
          }
        }
        if (matched) return;
      }

      okSlots.delete(slot);
    });

    if (okSlots.size > 0) eligibleSlots.set(fn.name, okSlots);
  }

  // Fixpoint: disqualify any slot that forwards into a non-eligible slot.
  for (let changed = true; changed;) {
    changed = false;
    for (const [fnName, slots] of eligibleSlots) {
      for (const slot of [...slots]) {
        const edges = forwardEdges.get(slotKey(fnName, slot));
        if (!edges) continue;
        for (const edge of edges) {
          if (!eligibleSlots.get(edge.callee)?.has(edge.slot)) {
            slots.delete(slot);
            changed = true;
            break;
          }
        }
      }
      if (slots.size === 0) eligibleSlots.delete(fnName);
    }
  }

  // Only keep slots that directly invoke their callback or transitively
  // forward to a slot that does.
  for (const [fnName, slots] of eligibleSlots) {
    for (const slot of slots) {
      const fromKey = slotKey(fnName, slot);
      for (const edge of forwardEdges.get(fromKey) ?? []) {
        const toKey = slotKey(edge.callee, edge.slot);
        const list = reverseEdges.get(toKey) ?? [];
        list.push(fromKey);
        reverseEdges.set(toKey, list);
      }
    }
  }
  const reachesCallValue = new Set<string>();
  const reachWork: string[] = [];
  for (const [fnName, slots] of eligibleSlots) {
    for (const slot of slots) {
      const key = slotKey(fnName, slot);
      if ((slotDirectCalls.get(key) ?? 0) > 0) {
        reachesCallValue.add(key);
        reachWork.push(key);
      }
    }
  }
  while (reachWork.length > 0) {
    const key = reachWork.pop()!;
    for (const pred of reverseEdges.get(key) ?? []) {
      if (!reachesCallValue.has(pred)) {
        reachesCallValue.add(pred);
        reachWork.push(pred);
      }
    }
  }

  const candidates = new Map<string, Candidate>();
  for (const [fnName, slots] of eligibleSlots) {
    const active = [...slots]
      .filter((slot) => reachesCallValue.has(slotKey(fnName, slot)))
      .sort((a, b) => a - b);
    if (active.length === 0) continue;
    const fn = rawCandidates.get(fnName)!;
    candidates.set(fnName, { fn, slots: active, nodes: nodesOf.get(fnName)! });
  }

  // Step 2: Check whether a function can serve as a direct call target for `expected`.
  function canDirectTarget(fnName: string, expected: FuncType): boolean {
    if (funcHiddenParamCount(expected) !== 0) return false;
    const target = functions.get(fnName);
    if (!target) return false;
    if (target.async || target.generator !== undefined) return false;
    if (target.classCaptures?.length) return false;
    if (target.captures !== undefined) {
      if (target.captures.length !== 0) return false;
      if (hasSelfRef.has(fnName)) return false;
    }
    if (!receiverReaders.ignores(target)) return false;
    if (target.params.length !== expected.params.length) return false;
    for (let i = 0; i < expected.params.length; i++) {
      if (!typeEquals(target.params[i]!.type, expected.params[i]!)) return false;
    }
    if (!typeEquals(callSiteReturnType(target), expected.ret)) return false;
    return true;
  }

  /** Resolve an expression in `(owner, context)` to a capture-free direct
   * callback target whose evaluation is completely effect-free (so dropping it
   * at a specialized call site preserves evaluation order and exceptions). */
  function resolveExpr(
    owner: IrFunction,
    context: ReadonlyMap<string, ResolvedTarget>,
    expr: IrExpr,
    expected: FuncType,
    depth = 0,
  ): ResolvedTarget | null {
    if (depth > 8) return null;
    if (expr.kind === "closure") {
      if (expr.adapts === true || expr.captures.length !== 0) return null;
      if (!canDirectTarget(expr.fnName, expected)) return null;
      return { key: `d:${expr.fnName}`, kind: "direct", fnName: expr.fnName };
    }
    if (expr.kind === "varRef") {
      const bound = context.get(expr.localId);
      if (bound !== undefined) return bound;
      if (tdzGlobals.has(expr.localId)) return null;
      const def = localDefs.get(owner.name)?.get(expr.localId);
      if (!def) return null;
      return resolveExpr(owner, context, def, expected, depth + 1);
    }
    if (expr.kind === "call" && expr.args.length === 1) {
      const adapter = adapters.get(expr.callee);
      if (!adapter) return null;
      // Verify adapter impl signature matches `expected`.
      if (adapter.impl.params.length !== expected.params.length) return null;
      for (let i = 0; i < expected.params.length; i++) {
        if (!typeEquals(adapter.impl.params[i]!.type, expected.params[i]!)) return null;
      }
      if (!typeEquals(callSiteReturnType(adapter.impl), expected.ret)) return null;
      const inner = resolveExpr(owner, context, expr.args[0]!, adapter.paramType, depth + 1);
      if (!inner || inner.kind !== "direct") return null;
      return {
        key: `a:${adapter.factory.name}:${inner.fnName}`,
        kind: "adapter",
        fnName: inner.fnName,
        adapterName: adapter.factory.name,
      };
    }
    return null;
  }

  // Step 3: Clone state with transactional rollback for fail-closed specialization.
  const usedSymbols = new Set<string>(mod.functions.map((fn) => symbolName(fn.name)));
  const budget = Math.max(MIN_COPIED_NODES, Math.floor(totalNodes * COPIED_NODE_FRACTION));
  let copiedNodes = 0;
  const perOrigin = new Map<string, number>();
  const memo = new Map<string, string>();
  const failedMemo = new Set<string>();
  const sourceOf = new Map<string, string>();
  const clones = new Map<string, IrFunction>();
  const cloneOrder: string[] = [];
  const directTwins = new Map<string, string>();
  const directAdapters = new Map<string, string>();
  const removable = new Set<string>();
  const directPending: { twin: IrFunction; source: IrFunction }[] = [];

  interface Transaction {
    savedCopiedNodes: number;
    savedCloneCount: number;
    savedDirectPendingCount: number;
    addedSymbols: string[];
    addedMemo: string[];
    addedSourceOf: string[];
    addedDirectTwins: string[];
    addedDirectAdapters: string[];
    addedRemovable: string[];
    prevPerOrigin: Map<string, number | undefined>;
  }

  const txStack: Transaction[] = [];

  function beginTx(): Transaction {
    const tx: Transaction = {
      savedCopiedNodes: copiedNodes,
      savedCloneCount: cloneOrder.length,
      savedDirectPendingCount: directPending.length,
      addedSymbols: [],
      addedMemo: [],
      addedSourceOf: [],
      addedDirectTwins: [],
      addedDirectAdapters: [],
      addedRemovable: [],
      prevPerOrigin: new Map(),
    };
    txStack.push(tx);
    return tx;
  }

  function commitTx(tx: Transaction): void {
    txStack.pop();
    const parent = txStack[txStack.length - 1];
    if (!parent) return;
    for (const s of tx.addedSymbols) parent.addedSymbols.push(s);
    for (const m of tx.addedMemo) parent.addedMemo.push(m);
    for (const s of tx.addedSourceOf) parent.addedSourceOf.push(s);
    for (const d of tx.addedDirectTwins) parent.addedDirectTwins.push(d);
    for (const a of tx.addedDirectAdapters) parent.addedDirectAdapters.push(a);
    for (const r of tx.addedRemovable) parent.addedRemovable.push(r);
    for (const [k, v] of tx.prevPerOrigin) {
      if (!parent.prevPerOrigin.has(k)) parent.prevPerOrigin.set(k, v);
    }
  }

  function rollbackTx(tx: Transaction): void {
    txStack.pop();
    copiedNodes = tx.savedCopiedNodes;
    while (cloneOrder.length > tx.savedCloneCount) {
      const name = cloneOrder.pop()!;
      clones.delete(name);
    }
    directPending.length = tx.savedDirectPendingCount;
    for (const s of tx.addedSymbols) usedSymbols.delete(s);
    for (const m of tx.addedMemo) memo.delete(m);
    for (const s of tx.addedSourceOf) sourceOf.delete(s);
    for (const d of tx.addedDirectTwins) directTwins.delete(d);
    for (const a of tx.addedDirectAdapters) directAdapters.delete(a);
    for (const r of tx.addedRemovable) removable.delete(r);
    for (const [k, v] of tx.prevPerOrigin) {
      if (v === undefined) perOrigin.delete(k);
      else perOrigin.set(k, v);
    }
  }

  function currentTx(): Transaction | undefined {
    return txStack[txStack.length - 1];
  }

  function allocateName(base: string, count: number): string {
    let name = `${base}.fn${count}`;
    while (usedSymbols.has(symbolName(name))) name += "_";
    const sym = symbolName(name);
    usedSymbols.add(sym);
    currentTx()?.addedSymbols.push(sym);
    return name;
  }

  function recordPerOrigin(origin: string, nextCount: number): void {
    const tx = currentTx();
    if (tx && !tx.prevPerOrigin.has(origin)) {
      tx.prevPerOrigin.set(origin, perOrigin.get(origin));
    }
    perOrigin.set(origin, nextCount);
  }

  function recordSourceOf(cloneName: string, originName: string): void {
    sourceOf.set(cloneName, originName);
    currentTx()?.addedSourceOf.push(cloneName);
  }

  function markRemovable(name: string): void {
    if (removable.has(name)) return;
    removable.add(name);
    currentTx()?.addedRemovable.push(name);
  }

  /** Returns a capture-free (`captures === undefined`) callable function name
   * for `target`, creating a memoized direct twin or direct adapter if needed. */
  function materializeTarget(target: ResolvedTarget): string | null {
    if (target.kind === "direct") {
      const fn = functions.get(target.fnName);
      if (!fn) return null;
      if (fn.captures === undefined) return fn.name;
      const existing = directTwins.get(fn.name);
      if (existing !== undefined) return existing;
      const nodes = nodesOf.get(fn.name) ?? countNodes(fn);
      if (copiedNodes + nodes > budget) return null;
      copiedNodes += nodes;
      const count = perOrigin.get(fn.name) ?? 0;
      recordPerOrigin(fn.name, count + 1);
      const name = allocateName(fn.name, count);
      const {
        captures: _captures,
        ownsPrototype: _ownsPrototype,
        jsEntry: _jsEntry,
        boxesSource: _boxesSource,
        displayName: _displayName,
        sourceText: _sourceText,
        ...rest
      } = fn;
      const twin: IrFunction = {
        ...rest,
        name,
        params: fn.params.map((p) => ({ ...p })),
        locals: fn.locals.map((l) => ({ ...l })),
        body: fn.body.map((s) => reparseStmt(s)),
      };
      directTwins.set(fn.name, name);
      currentTx()?.addedDirectTwins.push(fn.name);
      clones.set(name, twin);
      cloneOrder.push(name);
      recordSourceOf(name, fn.name);
      markRemovable(fn.name);
      directPending.push({ twin, source: fn });
      return name;
    }

    // Pure signature adapter: create a capture-free direct wrapper calling the
    // concrete inner target directly.
    const adapter = adapters.get(target.adapterName!);
    if (!adapter) return null;
    const innerDirect = materializeTarget({
      key: `d:${target.fnName}`,
      kind: "direct",
      fnName: target.fnName,
    });
    if (innerDirect === null) return null;
    const adapterKey = `${adapter.factory.name}\0${innerDirect}`;
    const existing = directAdapters.get(adapterKey);
    if (existing !== undefined) return existing;
    const nodes = nodesOf.get(adapter.impl.name) ?? countNodes(adapter.impl);
    if (copiedNodes + nodes > budget) return null;
    copiedNodes += nodes;
    const count = perOrigin.get(adapter.impl.name) ?? 0;
    recordPerOrigin(adapter.impl.name, count + 1);
    const name = allocateName(adapter.impl.name, count);
    const directCall: CallExpr = {
      kind: "call",
      callee: innerDirect,
      args: adapter.callVal.args.map((a) => reparseExpr(a)),
      type: adapter.callVal.type,
      loc: adapter.callVal.loc,
    };
    const body: IrStmt[] =
      adapter.impl.returnType.kind === "void"
        ? [
            { kind: "exprStmt", expr: directCall, loc: adapter.callVal.loc },
            { kind: "return", value: null, loc: adapter.impl.loc },
          ]
        : [{ kind: "return", value: directCall, loc: adapter.impl.loc }];
    const {
      captures: _captures,
      ownsPrototype: _ownsPrototype,
      jsEntry: _jsEntry,
      boxesSource: _boxesSource,
      displayName: _displayName,
      sourceText: _sourceText,
      ...rest
    } = adapter.impl;
    const wrapper: IrFunction = {
      ...rest,
      name,
      params: adapter.impl.params.map((p) => ({ ...p })),
      locals: adapter.impl.locals.filter((l) => l.id !== adapter.capId).map((l) => ({ ...l })),
      body,
    };
    directAdapters.set(adapterKey, name);
    currentTx()?.addedDirectAdapters.push(adapterKey);
    clones.set(name, wrapper);
    cloneOrder.push(name);
    recordSourceOf(name, adapter.impl.name);
    markRemovable(adapter.factory.name);
    markRemovable(adapter.impl.name);
    return name;
  }

  /** Specialize `candidate` for `boundSlots` (`slotIndex -> ResolvedTarget`).
   * Returns the specialized clone name, or null if budgets/depth/forwarding
   * prevent specialization (rolling back any speculative clones on failure). */
  function specializeCandidate(
    candidate: Candidate,
    boundSlots: ReadonlyMap<number, ResolvedTarget>,
    lineage: ReadonlySet<string>,
  ): string | null {
    const entries = [...boundSlots.entries()].sort((a, b) => a[0] - b[0]);
    const key = entries.map(([slot, target]) => `${slot}=${target.key}`).join("\0");
    const memoKey = `${candidate.fn.name}\0${key}`;
    const existing = memo.get(memoKey);
    if (existing !== undefined) return existing;
    if (failedMemo.has(memoKey)) return null;
    if (lineage.has(candidate.fn.name) || lineage.size >= MAX_SPEC_DEPTH) return null;

    const count = perOrigin.get(candidate.fn.name) ?? 0;
    if (count >= MAX_COPIES_PER_FUNCTION || copiedNodes + candidate.nodes > budget) return null;

    const tx = beginTx();
    const resolvedDirect = new Map<string, ResolvedTarget>();
    const directCalleeByParam = new Map<string, string>();
    const removedParamIds = new Set<string>();
    const removedSlotSet = new Set<number>();

    for (const [slot, target] of entries) {
      const directFnName = materializeTarget(target);
      if (directFnName === null) {
        rollbackTx(tx);
        return null;
      }
      const param = candidate.fn.params[slot]!;
      removedSlotSet.add(slot);
      removedParamIds.add(param.localId);
      resolvedDirect.set(param.localId, target);
      directCalleeByParam.set(param.localId, directFnName);
    }

    copiedNodes += candidate.nodes;
    recordPerOrigin(candidate.fn.name, count + 1);
    const name = allocateName(candidate.fn.name, count);
    memo.set(memoKey, name);
    tx.addedMemo.push(memoKey);
    recordSourceOf(name, candidate.fn.name);
    markRemovable(candidate.fn.name);

    const {
      ownsPrototype: _ownsPrototype,
      jsEntry: _jsEntry,
      boxesSource: _boxesSource,
      displayName: _displayName,
      sourceText: _sourceText,
      ...rest
    } = candidate.fn;
    const clone: IrFunction = {
      ...rest,
      name,
      params: candidate.fn.params
        .filter((_, idx) => !removedSlotSet.has(idx))
        .map((p) => ({ ...p })),
      locals: candidate.fn.locals.filter((l) => !removedParamIds.has(l.id)).map((l) => ({ ...l })),
      body: [],
    };
    clones.set(name, clone);
    cloneOrder.push(name);

    const nextLineage = new Set(lineage);
    nextLineage.add(candidate.fn.name);
    const rewritten = rewriteBody(
      candidate.fn,
      resolvedDirect,
      directCalleeByParam,
      nextLineage,
      true,
    );
    if (rewritten === null) {
      rollbackTx(tx);
      if (lineage.size === 0) failedMemo.add(memoKey);
      return null;
    }
    const pruned = pruneDeadClosureLocals(clone, rewritten.body, localDefs.get(candidate.fn.name));
    clone.locals = pruned.locals;
    clone.body = pruned.body;
    commitTx(tx);
    return name;
  }

  /** Rewrite `owner`'s body. Returns null only when `fresh === true` (inside a
   * specialized clone) and a forwarded call referencing a removed parameter
   * could not be specialized. */
  function rewriteBody(
    owner: IrFunction,
    context: ReadonlyMap<string, ResolvedTarget>,
    directCalleeByParam: ReadonlyMap<string, string>,
    lineage: ReadonlySet<string>,
    fresh: boolean,
  ): { body: IrStmt[]; changed: boolean } | null {
    let aborted = false;
    let changed = false;

    const expr = (node: IrExpr): IrExpr => {
      if (aborted) return node;

      // Direct callValue on a bound parameter, closure literal, or single-def local.
      if (
        node.kind === "callValue" &&
        node.receiver === undefined &&
        node.callee.type.kind === "func" &&
        funcHiddenParamCount(node.callee.type) === 0
      ) {
        let directFnName: string | null = null;
        if (node.callee.kind === "varRef" && directCalleeByParam.has(node.callee.localId)) {
          directFnName = directCalleeByParam.get(node.callee.localId)!;
        } else {
          const target = resolveExpr(owner, context, node.callee, node.callee.type);
          if (target !== null) directFnName = materializeTarget(target);
        }
        if (directFnName !== null) {
          const args = node.args.map((a) => expr(a));
          if (aborted) return node;
          changed = true;
          return {
            kind: "call",
            callee: directFnName,
            args,
            type: node.type,
            loc: node.loc,
          };
        }
      }

      // Direct call to a candidate HOF with one or more resolvable callback args.
      if (node.kind === "call") {
        const candidate = candidates.get(node.callee);
        let usesRemovedParam = false;
        if (context.size > 0) {
          for (const a of node.args) {
            if (a.kind === "varRef" && context.has(a.localId)) {
              usesRemovedParam = true;
              break;
            }
          }
        }
        if (candidate !== undefined) {
          const boundSlots = new Map<number, ResolvedTarget>();
          for (const slot of candidate.slots) {
            const arg = node.args[slot];
            if (!arg) continue;
            const paramType = candidate.fn.params[slot]!.type;
            if (paramType.kind !== "func") continue;
            const resolved = resolveExpr(owner, context, arg, paramType);
            if (resolved !== null) boundSlots.set(slot, resolved);
          }
          const coversRemoved =
            !usesRemovedParam ||
            node.args.every(
              (a, idx) => !(a.kind === "varRef" && context.has(a.localId)) || boundSlots.has(idx),
            );
          if (boundSlots.size > 0 && coversRemoved) {
            const specName = specializeCandidate(candidate, boundSlots, lineage);
            if (specName !== null) {
              const keptArgs: IrExpr[] = [];
              for (let i = 0; i < node.args.length; i++) {
                if (boundSlots.has(i)) continue;
                keptArgs.push(expr(node.args[i]!));
                if (aborted) return node;
              }
              changed = true;
              return {
                ...node,
                callee: specName,
                args: keptArgs,
              };
            }
          }
        }
        if (usesRemovedParam) {
          aborted = true;
          return node;
        }
      }

      // Guard: a removed parameter must never survive anywhere in a clone.
      if (node.kind === "varRef" && context.has(node.localId)) {
        aborted = true;
        return node;
      }

      let next = mapExprChildren(node, expr, stmt);
      if (aborted) return node;
      if (fresh && next === node) next = reparseExpr(node);
      return next;
    };

    const stmt = (node: IrStmt): IrStmt => {
      if (aborted) return node;
      const next = mapStmtChildren(node, expr, stmt);
      if (aborted) return node;
      return fresh && next === node ? reparseStmt(node) : next;
    };

    const body = owner.body.map(stmt);
    if (aborted) return null;
    return { body, changed };
  }

  /** Remove pure single-def local closure `varDecl`s whose reads were all
   * eliminated by specialization/devirtualization. */
  function pruneDeadClosureLocals(
    fn: IrFunction,
    body: IrStmt[],
    defs: ReadonlyMap<string, IrExpr> | undefined,
  ): { body: IrStmt[]; locals: IrFunction["locals"]; pruned: boolean } {
    if (!defs || defs.size === 0) return { body, locals: fn.locals, pruned: false };
    const referenced = new Set<string>();
    const tempFn: IrFunction = { ...fn, body };
    eachNodeOfKinds(tempFn, undefined, (node, statement) => {
      if (statement) {
        const s = node as IrStmt;
        if (s.kind === "assign" || s.kind === "forOf" || s.kind === "rethrow")
          referenced.add(s.localId);
        else if (s.kind === "tryCatch" && s.catchLocalId !== null) referenced.add(s.catchLocalId);
        return;
      }
      const e = node as IrExpr;
      if (e.kind === "varRef" || e.kind === "assignExpr" || e.kind === "incDec")
        referenced.add(e.localId);
      else if (e.kind === "closure") for (const id of e.captures) referenced.add(id);
      else if (e.kind === "classRef" && e.captures !== undefined)
        for (const id of e.captures) referenced.add(id);
    });
    const dead = new Set<string>();
    for (const id of defs.keys()) {
      if (!referenced.has(id)) dead.add(id);
    }
    if (dead.size === 0) return { body, locals: fn.locals, pruned: false };

    const filterStmts = (stmts: readonly IrStmt[]): IrStmt[] => {
      const out: IrStmt[] = [];
      for (const s of stmts) {
        if (s.kind === "varDecl" && dead.has(s.localId)) continue;
        out.push(rewriteStmt(s));
      }
      return out;
    };
    const rewriteExpr = (e: IrExpr): IrExpr => {
      if (e.kind === "seqExpr") {
        return {
          ...e,
          stmts: filterStmts(e.stmts),
          result: rewriteExpr(e.result),
        };
      }
      return mapExprChildren(e, rewriteExpr, rewriteStmt);
    };
    const rewriteStmt = (s: IrStmt): IrStmt => {
      switch (s.kind) {
        case "block":
          return { ...s, body: filterStmts(s.body) };
        case "if":
          return {
            ...s,
            cond: rewriteExpr(s.cond),
            then: filterStmts(s.then),
            else_: s.else_ === null ? null : filterStmts(s.else_),
          };
        case "while":
          return { ...s, cond: rewriteExpr(s.cond), body: filterStmts(s.body) };
        case "doWhile":
          return { ...s, body: filterStmts(s.body), cond: rewriteExpr(s.cond) };
        case "for":
          return {
            ...s,
            init:
              s.init === null
                ? null
                : s.init.kind === "varDecl" && dead.has(s.init.localId)
                  ? null
                  : rewriteStmt(s.init),
            cond: s.cond === null ? null : rewriteExpr(s.cond),
            update: s.update === null ? null : rewriteStmt(s.update),
            body: filterStmts(s.body),
          };
        case "forOf":
          return { ...s, iterable: rewriteExpr(s.iterable), body: filterStmts(s.body) };
        case "switch":
          return {
            ...s,
            disc: rewriteExpr(s.disc),
            cases: s.cases.map((c) => ({
              ...c,
              test: c.test === null ? null : rewriteExpr(c.test),
              body: filterStmts(c.body),
            })),
          };
        case "tryCatch":
          return {
            ...s,
            tryBody: filterStmts(s.tryBody),
            catchBody: s.catchBody === null ? null : filterStmts(s.catchBody),
            finallyBody: s.finallyBody === null ? null : filterStmts(s.finallyBody),
          };
        default:
          return mapStmtChildren(s, rewriteExpr, rewriteStmt);
      }
    };

    const nextBody = filterStmts(body);
    const nextLocals = fn.locals.filter((l) => !dead.has(l.id));
    return { body: nextBody, locals: nextLocals, pruned: true };
  }

  // Step 4: Rewrite every original function body (leaving untouched bodies by
  // identity) and any newly created direct twins of non-capturing lambdas.
  const emptyContext = new Map<string, ResolvedTarget>();
  const emptyDirect = new Map<string, string>();
  const emptyLineage = new Set<string>();
  let anyChanged = false;

  const functionsOut: IrFunction[] = mod.functions.map((fn) => {
    if (!hasCalls.has(fn.name) && !hasCallValues.has(fn.name)) return fn;
    const rewritten = rewriteBody(fn, emptyContext, emptyDirect, emptyLineage, false);
    if (!rewritten || !rewritten.changed) return fn;
    anyChanged = true;
    const pruned = pruneDeadClosureLocals(fn, rewritten.body, localDefs.get(fn.name));
    return {
      ...fn,
      locals: pruned.locals,
      body: pruned.body,
    };
  });

  // Also specialize calls inside direct twins of non-capturing lambdas.
  for (let i = 0; i < directPending.length; i++) {
    const { twin, source } = directPending[i]!;
    if (!hasCalls.has(source.name) && !hasCallValues.has(source.name)) continue;
    const rewritten = rewriteBody(source, emptyContext, emptyDirect, new Set([source.name]), true);
    if (rewritten !== null && rewritten.changed) {
      const pruned = pruneDeadClosureLocals(twin, rewritten.body, localDefs.get(source.name));
      twin.locals = pruned.locals;
      twin.body = pruned.body;
    }
  }

  if (!anyChanged && cloneOrder.length === 0) return mod;

  for (const name of cloneOrder) functionsOut.push(clones.get(name)!);

  let out: IrModule = { ...mod, functions: functionsOut };
  if (removable.size > 0) out = withoutUnreachedFunctions(out, removable);
  if (mod.contracts && sourceOf.size > 0) {
    out = { ...out, contracts: extendContractsForClones(mod.contracts, sourceOf) };
  }
  return out;
}
