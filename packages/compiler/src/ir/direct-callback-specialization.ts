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
  isUnitType,
  typeEquals,
  type IrContracts,
  type IrExpr,
  type IrFunction,
  type IrLocal,
  type IrModule,
  type IrParam,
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
/** Maximum captured bindings threaded into a specialized direct callback. */
const MAX_CAPTURES = 16;
/** Module-wide copied node budget: at least this many, or a share of module size. */
const MIN_COPIED_NODES = 8000;
const COPIED_NODE_FRACTION = 0.25;

type FuncType = Extract<IrType, { kind: "func" }>;
type CallExpr = Extract<IrExpr, { kind: "call" }>;
type CallValueExpr = Extract<IrExpr, { kind: "callValue" }>;
type CaptureMode = "value" | "byRef";

interface CaptureSpec {
  mode: CaptureMode;
  type: IrType;
  /** True when the capture is a read-only UInt64 binding (passed as unboxed `i64`). */
  uint64?: true;
}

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
  /** Stable deduplication key for this concrete callback target and capture modes. */
  key: string;
  /** Direct function/lambda target, or pure signature adapter over one. */
  kind: "direct" | "adapter";
  fnName: string;
  adapterName?: string;
  /** Per-capture mode/type in `target.captures` order (empty for capture-free targets). */
  captures: readonly CaptureSpec[];
  /** Caller's localId for each capture at this call site (same length as `captures`). */
  sourceIds: readonly string[];
}

interface DirectCalleeBinding {
  fnName: string;
  capIds: readonly string[];
  capTypes: readonly IrType[];
}

const SCAN_KINDS: readonly IrNodeKind[] = [
  "varDecl",
  "rethrow",
  "call",
  "callValue",
  "selfRef",
  "closure",
  "classRef",
  "for",
  "forOf",
];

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

function captureSignatureKey(captures: readonly CaptureSpec[]): string {
  if (captures.length === 0) return "";
  return captures.map((c) => (c.mode === "byRef" ? "r" : c.uint64 === true ? "vu" : "v")).join(",");
}

function freshLocalId(used: Set<string>, base: string): string {
  let id = base;
  while (used.has(id)) id += "_";
  used.add(id);
  return id;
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
 * arguments resolve to statically known functions (top-level declarations,
 * static methods, non-capturing OR capturing arrow/function expressions, and
 * pure signature adapters over them).
 *
 * When a callback parameter is only invoked directly (`callValue` with no
 * explicit receiver) or forwarded to another qualifying higher-order parameter
 * — never stored, returned, compared, captured, or reassigned — each call site
 * is routed to a specialized clone of the callee with the callback parameter
 * removed and every invocation rewritten into a direct IR `call` to the
 * concrete target function.
 *
 * For capturing closures:
 * - Read-only captures (never written by any closure or captured by a local
 *   class) are threaded directly as plain SSA value parameters into the
 *   specialized higher-order clone and direct callback twin; if no surviving
 *   closure captures the original binding, it is unboxed in the caller.
 * - Mutable captures are threaded as `byRef` pointer parameters. After all
 *   specializations finish, any `byRef` component whose address never escapes
 *   into a surviving `closure` or `classRef` is promoted to a raw caller stack
 *   slot (`stackCell` + `byRef: "slot"`), eliminating `%ScrBox` allocation and
 *   runtime box accessors; components shared with an escaping closure keep
 *   their existing `%ScrBox` (`byRef: "box"`) while still eliminating the
 *   callback closure allocation and indirect call. */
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

  const uint64Bindings = new Set<string>([
    ...(mod.contracts?.uint64Params ?? []),
    ...(mod.contracts?.uint64Locals ?? []),
  ]);

  const hasSelfRef = new Set<string>();
  const nodesOf = new Map<string, number>();
  // Single-definition non-TDZ non-boxed local bindings initialized to a
  // closure or pure signature adapter expression.
  const localDefs = new Map<string, Map<string, IrExpr>>();
  const loopFreshened = new Map<string, Set<string>>();
  const ownerMutable = new Map<string, Set<string>>();
  const classCaptured = new Map<string, Set<string>>();
  const closureSites: { owner: string; fnName: string; captures: string[] }[] = [];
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
    const fnOwnerMutable = new Set<string>(rebound);
    const declCount = new Map<string, number>();
    const declInit = new Map<string, IrExpr>();
    const fnLoopFreshened = new Set<string>();
    const fnClassCaptured = new Set<string>();
    let fnHasCall = false;
    let fnHasCallValue = false;

    eachNodeOfKinds(fn, scan, (node, statement) => {
      if (statement) {
        const stmt = node as IrStmt;
        if (stmt.kind === "varDecl") {
          const count = (declCount.get(stmt.localId) ?? 0) + 1;
          declCount.set(stmt.localId, count);
          if (count === 1 && stmt.init !== null) declInit.set(stmt.localId, stmt.init);
          else {
            declInit.delete(stmt.localId);
            fnOwnerMutable.add(stmt.localId);
          }
          if (paramIds.has(stmt.localId)) fnOwnerMutable.add(stmt.localId);
        } else if (stmt.kind === "rethrow") {
          fnOwnerMutable.add(stmt.localId);
        } else if (stmt.kind === "for" && stmt.init !== null) {
          const inits = stmt.init.kind === "block" ? stmt.init.body : [stmt.init];
          for (const init of inits) {
            if (init.kind === "varDecl") {
              fnLoopFreshened.add(init.localId);
              fnOwnerMutable.add(init.localId);
            }
          }
        } else if (stmt.kind === "forOf") {
          fnLoopFreshened.add(stmt.localId);
          fnOwnerMutable.add(stmt.localId);
        }
        return;
      }
      const expr = node as IrExpr;
      if (expr.kind === "selfRef") hasSelfRef.add(fn.name);
      else if (expr.kind === "call") fnHasCall = true;
      else if (expr.kind === "callValue") fnHasCallValue = true;
      else if (expr.kind === "closure" && expr.captures.length > 0) {
        closureSites.push({ owner: fn.name, fnName: expr.fnName, captures: expr.captures });
      } else if (expr.kind === "classRef" && expr.captures !== undefined) {
        for (const id of expr.captures) fnClassCaptured.add(id);
      }
    });

    if (fnHasCall) hasCalls.add(fn.name);
    if (fnHasCallValue) hasCallValues.add(fn.name);
    if (fnLoopFreshened.size > 0) loopFreshened.set(fn.name, fnLoopFreshened);
    if (fnOwnerMutable.size > 0) ownerMutable.set(fn.name, fnOwnerMutable);
    if (fnClassCaptured.size > 0) classCaptured.set(fn.name, fnClassCaptured);

    const single = new Map<string, IrExpr>();
    for (const [id, init] of declInit) {
      if (paramIds.has(id)) continue;
      if (declCount.get(id) !== 1) continue;
      if (rebound?.has(id)) continue;
      const local = fnLocals.get(id);
      if (!local || local.type.kind !== "func" || local.boxed || local.tdz) continue;
      if (
        (init.kind === "closure" && !init.adapts) ||
        (init.kind === "call" && adapters.has(init.callee) && init.args.length === 1)
      ) {
        single.set(id, init);
      }
    }
    if (single.size > 0) localDefs.set(fn.name, single);
  }

  // Compute every binding of each function that ANY closure it creates
  // (directly or transitively) writes or captures in a local class.
  const writtenOrClass = new Map<string, Set<string>>();
  for (const fn of mod.functions) {
    const s = new Set<string>(written.get(fn.name));
    const cc = classCaptured.get(fn.name);
    if (cc) for (const id of cc) s.add(id);
    writtenOrClass.set(fn.name, s);
  }
  const closureMutated = new Map<string, Set<string>>();
  for (let changed = true; changed;) {
    changed = false;
    for (const site of closureSites) {
      const lifted = functions.get(site.fnName)?.captures;
      const inner = writtenOrClass.get(site.fnName);
      const outerWritten = writtenOrClass.get(site.owner);
      if (!outerWritten) continue;
      for (let i = 0; i < site.captures.length; i++) {
        const sourceId = site.captures[i]!;
        const capId = lifted?.[i]?.localId;
        if (capId === undefined || inner?.has(capId)) {
          let mut = closureMutated.get(site.owner);
          if (!mut) {
            mut = new Set<string>();
            closureMutated.set(site.owner, mut);
          }
          if (!mut.has(sourceId)) {
            mut.add(sourceId);
            changed = true;
          }
          if (!outerWritten.has(sourceId)) {
            outerWritten.add(sourceId);
            changed = true;
          }
        }
      }
    }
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
  function canDirectTarget(fnName: string, expected: FuncType, allowCaptures: boolean): boolean {
    if (funcHiddenParamCount(expected) !== 0) return false;
    const target = functions.get(fnName);
    if (!target) return false;
    if (target.async || target.generator !== undefined) return false;
    if (target.classCaptures?.length) return false;
    if (target.captures !== undefined) {
      if (target.captures.length > 0 && !allowCaptures) return false;
      if (target.captures.length > MAX_CAPTURES) return false;
      if (hasSelfRef.has(fnName)) return false;
      if (target.captures.length > 0) {
        const targetLocals = new Map(target.locals.map((l) => [l.id, l]));
        const seenCaps = new Set<string>();
        for (const cap of target.captures) {
          if (seenCaps.has(cap.localId)) return false;
          seenCaps.add(cap.localId);
          const local = targetLocals.get(cap.localId);
          if (
            !local ||
            local.tdz === true ||
            local.type.kind === "caught" ||
            isUnitType(local.type) ||
            !typeEquals(local.type, cap.type)
          )
            return false;
        }
      }
    }
    if (!receiverReaders.ignores(target)) return false;
    if (target.params.length !== expected.params.length) return false;
    for (let i = 0; i < expected.params.length; i++) {
      if (!typeEquals(target.params[i]!.type, expected.params[i]!)) return false;
    }
    if (!typeEquals(callSiteReturnType(target), expected.ret)) return false;
    return true;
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
  const addedUint64Params: string[] = [];

  interface Transaction {
    savedCopiedNodes: number;
    savedCloneCount: number;
    savedDirectPendingCount: number;
    savedUint64Count: number;
    addedSymbols: string[];
    addedMemo: string[];
    addedSourceOf: string[];
    addedDirectTwins: string[];
    addedDirectAdapters: string[];
    addedRemovable: string[];
    addedUint64Bindings: string[];
    prevPerOrigin: Map<string, number | undefined>;
  }

  const txStack: Transaction[] = [];

  function beginTx(): Transaction {
    const tx: Transaction = {
      savedCopiedNodes: copiedNodes,
      savedCloneCount: cloneOrder.length,
      savedDirectPendingCount: directPending.length,
      savedUint64Count: addedUint64Params.length,
      addedSymbols: [],
      addedMemo: [],
      addedSourceOf: [],
      addedDirectTwins: [],
      addedDirectAdapters: [],
      addedRemovable: [],
      addedUint64Bindings: [],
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
    for (const u of tx.addedUint64Bindings) parent.addedUint64Bindings.push(u);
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
    addedUint64Params.length = tx.savedUint64Count;
    for (const s of tx.addedSymbols) usedSymbols.delete(s);
    for (const m of tx.addedMemo) memo.delete(m);
    for (const s of tx.addedSourceOf) sourceOf.delete(s);
    for (const d of tx.addedDirectTwins) directTwins.delete(d);
    for (const a of tx.addedDirectAdapters) directAdapters.delete(a);
    for (const r of tx.addedRemovable) removable.delete(r);
    for (const u of tx.addedUint64Bindings) uint64Bindings.delete(u);
    for (const [k, v] of tx.prevPerOrigin) {
      if (v === undefined) perOrigin.delete(k);
      else perOrigin.set(k, v);
    }
  }

  function currentTx(): Transaction | undefined {
    return txStack[txStack.length - 1];
  }

  function recordUint64Param(fnName: string, localId: string): void {
    const key = `${fnName}\0${localId}`;
    if (uint64Bindings.has(key)) return;
    uint64Bindings.add(key);
    addedUint64Params.push(key);
    currentTx()?.addedUint64Bindings.push(key);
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

  /** Resolve an expression in `(owner, context)` to a direct callback target
   * (capture-free or capturing) whose evaluation is completely effect-free
   * (so replacing it with its capture varRefs at a specialized call site
   * preserves evaluation order and exceptions). */
  function resolveExpr(
    owner: IrFunction,
    context: ReadonlyMap<string, ResolvedTarget>,
    expr: IrExpr,
    expected: FuncType,
    depth = 0,
    viaLocalDef = false,
  ): ResolvedTarget | null {
    if (depth > 8) return null;
    if (expr.kind === "closure") {
      if (expr.adapts === true) return null;
      if (!canDirectTarget(expr.fnName, expected, true)) return null;
      if (expr.captures.length === 0) {
        return {
          key: `d:${expr.fnName}`,
          kind: "direct",
          fnName: expr.fnName,
          captures: [],
          sourceIds: [],
        };
      }
      const target = functions.get(expr.fnName)!;
      if (!target.captures || target.captures.length !== expr.captures.length) return null;
      if (new Set(expr.captures).size !== expr.captures.length) return null;
      const ownerLocals = new Map(owner.locals.map((l) => [l.id, l]));
      const ownerByRefIds = new Set(
        owner.params.filter((p) => p.byRef !== undefined).map((p) => p.localId),
      );
      const ownerCaptureIds = new Set(
        [...(owner.captures ?? []), ...(owner.classCaptures ?? [])].map((c) => c.localId),
      );
      const origOwner = sourceOf.get(owner.name) ?? owner.name;
      const ownerMutatedByClosure = closureMutated.get(origOwner);
      const ownerMutableIds = ownerMutable.get(origOwner);
      const ownerClassCaptured = classCaptured.get(origOwner);
      const ownerLoopFreshened = viaLocalDef ? loopFreshened.get(origOwner) : undefined;
      const captures: CaptureSpec[] = [];
      for (let i = 0; i < expr.captures.length; i++) {
        const sourceId = expr.captures[i]!;
        const cap = target.captures[i]!;
        const srcLocal = ownerLocals.get(sourceId);
        if (
          !srcLocal ||
          srcLocal.tdz === true ||
          srcLocal.type.kind === "caught" ||
          isUnitType(srcLocal.type) ||
          !typeEquals(srcLocal.type, cap.type)
        )
          return null;
        if (ownerLoopFreshened?.has(sourceId)) return null;
        const isReadOnly =
          !ownerByRefIds.has(sourceId) &&
          !ownerCaptureIds.has(sourceId) &&
          !ownerMutatedByClosure?.has(sourceId) &&
          !ownerMutableIds?.has(sourceId) &&
          !ownerClassCaptured?.has(sourceId);
        const mode: CaptureMode = isReadOnly ? "value" : "byRef";
        if (mode === "byRef" && srcLocal.boxed !== true) return null;
        const isU64 =
          mode === "value" &&
          srcLocal.type.kind === "bigint" &&
          (uint64Bindings.has(`${owner.name}\0${sourceId}`) ||
            uint64Bindings.has(`${origOwner}\0${sourceId}`));
        captures.push(isU64 ? { mode, type: cap.type, uint64: true } : { mode, type: cap.type });
      }
      const sig = captureSignatureKey(captures);
      return {
        key: `d:${expr.fnName}[${sig}]`,
        kind: "direct",
        fnName: expr.fnName,
        captures,
        sourceIds: [...expr.captures],
      };
    }
    if (expr.kind === "varRef") {
      const bound = context.get(expr.localId);
      if (bound !== undefined) return bound;
      if (tdzGlobals.has(expr.localId)) return null;
      const origOwner = sourceOf.get(owner.name) ?? owner.name;
      const def = localDefs.get(origOwner)?.get(expr.localId);
      if (!def) return null;
      return resolveExpr(owner, context, def, expected, depth + 1, true);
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
      const inner = resolveExpr(
        owner,
        context,
        expr.args[0]!,
        adapter.paramType,
        depth + 1,
        viaLocalDef,
      );
      if (!inner || inner.kind !== "direct") return null;
      return {
        key: `a:${adapter.factory.name}:${inner.key}`,
        kind: "adapter",
        fnName: inner.fnName,
        adapterName: adapter.factory.name,
        captures: inner.captures,
        sourceIds: inner.sourceIds,
      };
    }
    return null;
  }

  /** Returns a capture-free (`captures === undefined`) callable function name
   * for `target`, creating a memoized direct twin or direct adapter (taking
   * `target.captures` as trailing params) if needed. */
  function materializeTarget(target: ResolvedTarget): string | null {
    if (target.kind === "direct") {
      const fn = functions.get(target.fnName);
      if (!fn) return null;
      if (fn.captures === undefined && target.captures.length === 0) return fn.name;
      const sig = captureSignatureKey(target.captures);
      const twinKey = `${fn.name}\0${sig}`;
      const existing = directTwins.get(twinKey);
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
      const fnCaptures = fn.captures ?? [];
      const capIndexById = new Map<string, number>();
      const extraParams: IrParam[] = fnCaptures.map((cap, idx): IrParam => {
        capIndexById.set(cap.localId, idx);
        const spec = target.captures[idx]!;
        if (spec.uint64 === true) recordUint64Param(name, cap.localId);
        return spec.mode === "byRef"
          ? { localId: cap.localId, name: cap.name, type: cap.type, byRef: "box" }
          : { localId: cap.localId, name: cap.name, type: cap.type };
      });
      const twinLocals: IrLocal[] = fn.locals.map((l): IrLocal => {
        const capIdx = capIndexById.get(l.id);
        if (capIdx !== undefined) {
          const spec = target.captures[capIdx]!;
          if (spec.mode === "value") {
            // Keep `boxed: true` until `finalizeSpecializedCaptures` confirms
            // no surviving nested closure/classRef in `twin` still captures it.
            const { stackCell: _stackCell, ...restLocal } = l;
            return { ...restLocal, mutable: false, boxed: true };
          }
          return { ...l, boxed: true };
        }
        return { ...l };
      });
      const twin: IrFunction = {
        ...rest,
        name,
        params: [...fn.params.map((p) => ({ ...p })), ...extraParams],
        locals: twinLocals,
        body: fn.body.map((s) => reparseStmt(s)),
      };
      directTwins.set(twinKey, name);
      currentTx()?.addedDirectTwins.push(twinKey);
      clones.set(name, twin);
      cloneOrder.push(name);
      recordSourceOf(name, fn.name);
      markRemovable(fn.name);
      directPending.push({ twin, source: fn });
      return name;
    }

    // Pure signature adapter: create a capture-free direct wrapper calling the
    // concrete inner target directly, forwarding any capture params.
    const adapter = adapters.get(target.adapterName!);
    if (!adapter) return null;
    const innerSig = captureSignatureKey(target.captures);
    const innerDirect = materializeTarget({
      key: innerSig ? `d:${target.fnName}[${innerSig}]` : `d:${target.fnName}`,
      kind: "direct",
      fnName: target.fnName,
      captures: target.captures,
      sourceIds: target.sourceIds,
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

    const baseLocals = adapter.impl.locals
      .filter((l) => l.id !== adapter.capId)
      .map((l) => ({ ...l }));
    const usedIds = new Set(baseLocals.map((l) => l.id));
    const capParams: IrParam[] = [];
    const capLocals: IrLocal[] = [];
    const capArgs: IrExpr[] = [];
    target.captures.forEach((spec, idx) => {
      const capId = freshLocalId(usedIds, `%cbcap.a.${idx}`);
      const capName = `$cap_${idx}`;
      if (spec.uint64 === true) recordUint64Param(name, capId);
      capParams.push(
        spec.mode === "byRef"
          ? { localId: capId, name: capName, type: spec.type, byRef: "box" }
          : { localId: capId, name: capName, type: spec.type },
      );
      capLocals.push(
        spec.mode === "byRef"
          ? { id: capId, name: capName, type: spec.type, mutable: true, boxed: true }
          : { id: capId, name: capName, type: spec.type, mutable: false },
      );
      capArgs.push({ kind: "varRef", localId: capId, type: spec.type, loc: adapter.callVal.loc });
    });

    const directCall: CallExpr = {
      kind: "call",
      callee: innerDirect,
      args: [...adapter.callVal.args.map((a) => reparseExpr(a)), ...capArgs],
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
      params: [...adapter.impl.params.map((p) => ({ ...p })), ...capParams],
      locals: [...baseLocals, ...capLocals],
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
    const directCalleeByParam = new Map<string, DirectCalleeBinding>();
    const removedParamIds = new Set<string>();
    const removedSlotSet = new Set<number>();
    const extraParams: IrParam[] = [];
    const extraLocals: IrLocal[] = [];

    const usedIds = new Set(candidate.fn.locals.map((l) => l.id));
    const cloneCount = count;
    const name = allocateName(candidate.fn.name, cloneCount);

    for (const [slot, target] of entries) {
      const directFnName = materializeTarget(target);
      if (directFnName === null) {
        rollbackTx(tx);
        return null;
      }
      const param = candidate.fn.params[slot]!;
      removedSlotSet.add(slot);
      removedParamIds.add(param.localId);

      const forwardedCapIds: string[] = [];
      const forwardedCapTypes: IrType[] = [];
      target.captures.forEach((spec, idx) => {
        const capId = freshLocalId(usedIds, `%cbcap.${slot}.${idx}`);
        const capName = `$cap_${slot}_${idx}`;
        if (spec.uint64 === true) recordUint64Param(name, capId);
        extraParams.push(
          spec.mode === "byRef"
            ? { localId: capId, name: capName, type: spec.type, byRef: "box" }
            : { localId: capId, name: capName, type: spec.type },
        );
        extraLocals.push(
          spec.mode === "byRef"
            ? { id: capId, name: capName, type: spec.type, mutable: true, boxed: true }
            : { id: capId, name: capName, type: spec.type, mutable: false },
        );
        forwardedCapIds.push(capId);
        forwardedCapTypes.push(spec.type);
      });

      resolvedDirect.set(param.localId, {
        ...target,
        sourceIds: forwardedCapIds,
      });
      directCalleeByParam.set(param.localId, {
        fnName: directFnName,
        capIds: forwardedCapIds,
        capTypes: forwardedCapTypes,
      });
    }

    copiedNodes += candidate.nodes;
    recordPerOrigin(candidate.fn.name, cloneCount + 1);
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
      params: [
        ...candidate.fn.params.filter((_, idx) => !removedSlotSet.has(idx)).map((p) => ({ ...p })),
        ...extraParams,
      ],
      locals: [
        ...candidate.fn.locals.filter((l) => !removedParamIds.has(l.id)).map((l) => ({ ...l })),
        ...extraLocals,
      ],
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
    directCalleeByParam: ReadonlyMap<string, DirectCalleeBinding>,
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
        let directBinding: DirectCalleeBinding | null = null;
        if (node.callee.kind === "varRef" && directCalleeByParam.has(node.callee.localId)) {
          directBinding = directCalleeByParam.get(node.callee.localId)!;
        } else {
          const target = resolveExpr(owner, context, node.callee, node.callee.type);
          if (target !== null) {
            const fnName = materializeTarget(target);
            if (fnName !== null) {
              directBinding = {
                fnName,
                capIds: target.sourceIds,
                capTypes: target.captures.map((c) => c.type),
              };
            }
          }
        }
        if (directBinding !== null) {
          const args = node.args.map((a) => expr(a));
          if (aborted) return node;
          for (let i = 0; i < directBinding.capIds.length; i++) {
            args.push({
              kind: "varRef",
              localId: directBinding.capIds[i]!,
              type: directBinding.capTypes[i]!,
              loc: node.loc,
            });
          }
          changed = true;
          return {
            kind: "call",
            callee: directBinding.fnName,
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
              const sortedSlots = [...boundSlots.entries()].sort((a, b) => a[0] - b[0]);
              for (const [, resolved] of sortedSlots) {
                for (let i = 0; i < resolved.sourceIds.length; i++) {
                  keptArgs.push({
                    kind: "varRef",
                    localId: resolved.sourceIds[i]!,
                    type: resolved.captures[i]!.type,
                    loc: node.loc,
                  });
                }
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
  // identity) and any newly created direct twins of lifted lambdas.
  const emptyContext = new Map<string, ResolvedTarget>();
  const emptyDirect = new Map<string, DirectCalleeBinding>();
  const emptyLineage = new Set<string>();
  const modifiedFns = new Set<string>();
  let anyChanged = false;

  const functionsOut: IrFunction[] = mod.functions.map((fn) => {
    if (!hasCalls.has(fn.name) && !hasCallValues.has(fn.name)) return fn;
    const rewritten = rewriteBody(fn, emptyContext, emptyDirect, emptyLineage, false);
    if (!rewritten || !rewritten.changed) return fn;
    anyChanged = true;
    modifiedFns.add(fn.name);
    const pruned = pruneDeadClosureLocals(fn, rewritten.body, localDefs.get(fn.name));
    return {
      ...fn,
      locals: pruned.locals,
      body: pruned.body,
    };
  });

  // Also specialize calls inside direct twins of lifted lambdas (including
  // nested callbacks discovered while rewriting an outer twin).
  for (let i = 0; i < directPending.length; i++) {
    const { twin, source } = directPending[i]!;
    if (!hasCalls.has(source.name) && !hasCallValues.has(source.name)) continue;
    const rewritten = rewriteBody(twin, emptyContext, emptyDirect, new Set([source.name]), true);
    if (rewritten !== null && rewritten.changed) {
      const pruned = pruneDeadClosureLocals(twin, rewritten.body, localDefs.get(source.name));
      twin.locals = pruned.locals;
      twin.body = pruned.body;
    }
  }

  if (!anyChanged && cloneOrder.length === 0) return mod;

  for (const name of cloneOrder) {
    functionsOut.push(clones.get(name)!);
    modifiedFns.add(name);
  }

  let out: IrModule = { ...mod, functions: functionsOut };
  if (removable.size > 0) out = withoutUnreachedFunctions(out, removable);

  // Step 5: Promote non-escaping `byRef` components to raw caller stack cells
  // (`stackCell: true` + `byRef: "slot"`) and unbox bindings in modified
  // functions that no surviving closure, classRef, or `byRef` edge captures.
  out = finalizeSpecializedCaptures(out, modifiedFns);

  if (mod.contracts || addedUint64Params.length > 0) {
    let contracts: IrContracts =
      mod.contracts && sourceOf.size > 0
        ? extendContractsForClones(mod.contracts, sourceOf)
        : mod.contracts
          ? { ...mod.contracts }
          : {};
    if (addedUint64Params.length > 0) {
      const survivingByName = new Map(out.functions.map((f) => [f.name, f]));
      const existing = new Set(contracts.uint64Params ?? []);
      const next = [...(contracts.uint64Params ?? [])];
      for (const entry of addedUint64Params) {
        const split = entry.indexOf("\0");
        if (split < 0 || existing.has(entry)) continue;
        const fnName = entry.slice(0, split);
        const localId = entry.slice(split + 1);
        const targetFn = survivingByName.get(fnName);
        if (!targetFn) continue;
        const local = targetFn.locals.find((l) => l.id === localId);
        if (!local || local.boxed === true) continue;
        existing.add(entry);
        next.push(entry);
      }
      if (next.length > 0) contracts = { ...contracts, uint64Params: next };
    }
    out = { ...out, contracts };
  }
  return out;
}

/** Finalizes `byRef` parameter storage (`"slot"` vs `"box"`) and unboxes
 * read-only bindings in modified functions whose captures were all eliminated.
 *
 * A connected component of `(caller local <-> byRef params)` qualifies for
 * unboxed stack-cell storage (`stackCell: true`, `byRef: "slot"`) when:
 * - No member is captured by any surviving `closure` or `classRef`.
 * - No member belongs to an async/generator function or closure environment.
 * - The declaring local is not TDZ or `caught`-typed, and is either a function
 *   parameter or has exactly one ordinary `varDecl` (not a `for`-head,
 *   `forOf`, `tryCatch` catch binding, or `switch` case declaration). */
function finalizeSpecializedCaptures(mod: IrModule, modifiedFns: ReadonlySet<string>): IrModule {
  const fnByName = new Map<string, IrFunction>();
  for (const fn of mod.functions) fnByName.set(fn.name, fn);

  const keyOf = (fnName: string, localId: string): string => `${fnName}\0${localId}`;
  const survivingCaps = new Set<string>();
  const passedByRef = new Set<string>();
  const byRefParamKeys = new Set<string>();
  const adj = new Map<string, string[]>();
  const disqualified = new Set<string>();

  const addEdge = (a: string, b: string): void => {
    const la = adj.get(a);
    if (la) la.push(b);
    else adj.set(a, [b]);
    const lb = adj.get(b);
    if (lb) lb.push(a);
    else adj.set(b, [a]);
  };

  for (const fn of mod.functions) {
    const paramIds = new Set(fn.params.map((p) => p.localId));
    const isAsyncOrGen = fn.async === true || fn.generator !== undefined;
    for (const p of fn.params) {
      if (p.byRef !== undefined) byRefParamKeys.add(keyOf(fn.name, p.localId));
    }
    for (const c of [...(fn.captures ?? []), ...(fn.classCaptures ?? [])]) {
      disqualified.add(keyOf(fn.name, c.localId));
    }
    for (const l of fn.locals) {
      if (isAsyncOrGen || l.tdz === true || l.type.kind === "caught") {
        disqualified.add(keyOf(fn.name, l.id));
      }
    }

    const declCounts = new Map<string, number>();
    const hasBoxedOrByRef =
      fn.locals.some((l) => l.boxed === true) ||
      fn.params.some((p) => p.byRef !== undefined) ||
      modifiedFns.has(fn.name);
    if (!hasBoxedOrByRef) continue;

    eachNodeOfKinds(fn, undefined, (node, statement) => {
      if (statement) {
        const s = node as IrStmt;
        if (s.kind === "varDecl") {
          declCounts.set(s.localId, (declCounts.get(s.localId) ?? 0) + 1);
        } else if (s.kind === "forOf") {
          disqualified.add(keyOf(fn.name, s.localId));
        } else if (s.kind === "tryCatch" && s.catchLocalId !== null) {
          disqualified.add(keyOf(fn.name, s.catchLocalId));
        } else if (s.kind === "switch") {
          for (const branch of s.cases) {
            for (const child of branch.body) {
              if (child.kind === "varDecl") disqualified.add(keyOf(fn.name, child.localId));
            }
          }
        } else if (s.kind === "for" && s.init !== null) {
          const inits = s.init.kind === "block" ? s.init.body : [s.init];
          for (const init of inits) {
            if (init.kind === "varDecl") disqualified.add(keyOf(fn.name, init.localId));
          }
        }
        return;
      }
      const e = node as IrExpr;
      if (e.kind === "closure") {
        for (const id of e.captures) {
          const k = keyOf(fn.name, id);
          survivingCaps.add(k);
          disqualified.add(k);
        }
      } else if (e.kind === "classRef" && e.captures !== undefined) {
        for (const id of e.captures) {
          const k = keyOf(fn.name, id);
          survivingCaps.add(k);
          disqualified.add(k);
        }
      } else if (e.kind === "call") {
        const callee = fnByName.get(e.callee);
        if (!callee) return;
        for (let i = 0; i < e.args.length && i < callee.params.length; i++) {
          const p = callee.params[i]!;
          if (p.byRef === undefined) continue;
          const a = e.args[i]!;
          if (a.kind === "varRef") {
            const fromKey = keyOf(fn.name, a.localId);
            const toKey = keyOf(callee.name, p.localId);
            passedByRef.add(fromKey);
            addEdge(fromKey, toKey);
          } else {
            disqualified.add(keyOf(callee.name, p.localId));
          }
        }
      }
    });

    for (const l of fn.locals) {
      if (!l.boxed) continue;
      if (paramIds.has(l.id)) continue;
      if ((declCounts.get(l.id) ?? 0) !== 1) disqualified.add(keyOf(fn.name, l.id));
    }
  }

  // Undirected BFS: any component touching a disqualified node stays `"box"`.
  const queue = [...disqualified];
  for (let i = 0; i < queue.length; i++) {
    const cur = queue[i]!;
    const neighbors = adj.get(cur);
    if (!neighbors) continue;
    for (const next of neighbors) {
      if (!disqualified.has(next)) {
        disqualified.add(next);
        queue.push(next);
      }
    }
  }

  let anyUpdated = false;
  const nextFunctions = mod.functions.map((fn) => {
    const isModified = modifiedFns.has(fn.name);
    const envIds = new Set(
      [...(fn.captures ?? []), ...(fn.classCaptures ?? [])].map((c) => c.localId),
    );
    let fnChanged = false;
    const nextParams = fn.params.map((p): IrParam => {
      if (p.byRef === undefined) return p;
      const desired: "slot" | "box" = disqualified.has(keyOf(fn.name, p.localId)) ? "box" : "slot";
      if (p.byRef === desired) return p;
      fnChanged = true;
      return { ...p, byRef: desired };
    });
    const nextLocals = fn.locals.map((l): IrLocal => {
      if (l.boxed !== true) return l;
      const k = keyOf(fn.name, l.id);
      if (byRefParamKeys.has(k) || passedByRef.has(k)) {
        const wantStackCell = !disqualified.has(k);
        if (wantStackCell && l.stackCell !== true) {
          fnChanged = true;
          return { ...l, stackCell: true };
        }
        if (!wantStackCell && l.stackCell === true) {
          fnChanged = true;
          const { stackCell: _sc, ...rest } = l;
          return rest;
        }
        return l;
      }
      if (isModified && l.tdz !== true && !survivingCaps.has(k) && !envIds.has(l.id)) {
        fnChanged = true;
        const { boxed: _boxed, stackCell: _sc, ...plain } = l;
        return plain;
      }
      return l;
    });
    if (!fnChanged) return fn;
    anyUpdated = true;
    return { ...fn, params: nextParams, locals: nextLocals };
  });

  return anyUpdated ? { ...mod, functions: nextFunctions } : mod;
}
