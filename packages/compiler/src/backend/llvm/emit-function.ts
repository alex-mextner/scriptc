/* LlEmitter's function emission: function bodies, generator and async scaffolding, async awaits, WASI fulfillment and trampolines. */
import {
  type LlArgPackAndTrampolinePrologue,
  type LlEmitter,
  type LlScopeEntry,
  UNOPTIMIZED_BOX_SLOTS,
  boxSlotCount,
  mentionsSuspension,
} from "./emitter.js";
import {
  BYTES_ELEMENT_SIZE,
  type IrExpr,
  type IrFunction,
  type IrModule,
  type IrStmt,
  type IrType,
  isRefCounted,
  typeKey,
} from "../../ir/ir.js";
import { byteNumberAccess } from "../../ir/byte-numbers.js";
import { spendable } from "../../contracts/facts-index.js";
import { stripCloneSuffix } from "../../ir/clone-contracts.js";
import { INT32_FALLBACK_SUFFIX } from "../../ir/parameter-versions.js";
import { planJsGroups } from "../../ir/js-groups.js";
import { COLUMN_LOAN_SUFFIX } from "./region-groups.js";
import { jsImmediates } from "./jsval.js";
import { BlockBuilder } from "./blocks.js";
import { findPrivateSplitLocals } from "./split-loops.js";
import {
  conditionalLoopWrites,
  initializerLocalCandidates,
  withInitializerBindings,
  withInitializerLocals,
} from "../../ir/initializer-bindings.js";
import { constructorClass } from "../../ir/final-fields.js";
import { findLoopArrayBorrows } from "./loop-array-borrows.js";
import { findCallArrayReads, findLocalArrayReads } from "./local-array-reads.js";
import { findScalarStringSlices, findScratchStringSlices } from "./string-slices.js";
import { findStringCursorLoops } from "./string-cursor-loops.js";
import {
  findMapReadBorrows,
  findMapReadLifetimes,
  findReadNumberMapWrites,
} from "./map-read-lifetimes.js";
import { borrowableMapGet } from "./expr-containers.js";
import { findMapEntryFusions } from "./map-entry-fusion.js";
import { findRecordEntryFusions } from "./record-entry-fusion.js";
import { findLocalStackUnions } from "./stack-unions.js";
import { findLocalStackObjects, findReassignedStackObjects } from "./stack-objects.js";
import { findLocalUnionStorage } from "./local-union-storage.js";
import { INT32_RANGE, analyzeIntegerRangeFacts } from "../../ir/integer-ranges.js";
import { beginLoopEntryVersions, hasLoopEntryVersions } from "./loop-entry-versions.js";
import { isByteWindowLimit } from "./byte-windows.js";
import { visitByteLoopAccess } from "./bytes-loop-versions.js";
import { findAllBytesAccesses, findBytesBounds, verifiedBytesBounds } from "./bytes-bounds.js";
import { emitFunctionBytesHeaders } from "./bytes-headers.js";
import { emitBytesHeaderLength } from "./expr-bytes.js";
import { everyStmtList } from "../../ir/traverse.js";
import { findInt32Locals } from "./int32-locals.js";
import { findUInt64Locals, unboxUInt64 } from "./uint64-values.js";
import { findIntegerViews } from "./integer-views.js";
import {
  mangleArgPack,
  mangleAsyncAdoptCall,
  mangleAsyncAwaitCall,
  mangleAsyncDirectSpawn,
  mangleAsyncSpawn,
  mangleBorrowedFunction,
  mangleClassStruct,
  mangleFunction,
  mangleGenDrop,
  mangleGenSourceClose,
  mangleGenSpawn,
  mangleGlobal,
  mangleLocal,
  mangleRecordStruct,
  mangleTrampoline,
} from "../mangle.js";
import { InternalCompilerError } from "../../errors.js";
import { classEnvironmentIndex } from "./classes.js";
import { FN_ATTRS, boxNewCall, releaseSym, retainSym, traceArg, vAdapters } from "./shapes.js";
import type { LlValue } from "./expr-context.js";
import { INT32_ABI_SUFFIX, SCALAR_UNION_RESULT } from "./int32-abi.js";
import { findUnboxedRecordUnionLocals, type RecordUnionLayout } from "./record-union-abi.js";
import { f64Lit } from "./common.js";
import { EXPORT_INTO_SUFFIX, RESULT_ENTRY_PREFIX, resultEntryName } from "./record-results.js";
import { SHAPE_WORD_INDEX } from "./nullable-unions.js";
import { emitIntegerClone, emitIntegerDispatcher } from "./integer-clones.js";
import { beginFunctionLoops, LOOPS } from "./loop-state.js";
import { beginFunctionLanes } from "./lanes.js";
import { runningExtremumUpdates } from "./running-extrema.js";
import { findIntegerOrNaNLocals, integerOrNaNRange } from "./wrapping-sums.js";
import { UNWIND_PERSONALITY, UNWIND_RESUME_DECLARATION, UNWIND_SLOT } from "./unwind-abi.js";
import { frameText } from "./frame-positions.js";
import { isLazyGroupRun } from "../lazy-initializers.js";

/** The function attribute of a fallback body that the LLVM helper's
 * partitioner places by its own name (isPlacedByName, partition.cpp): it
 * is called from the code it stands in for, usually the largest function
 * of its partition, and following that caller would put both bodies on the
 * same partition. */
const FALLBACK_PLACEMENT_ATTR = '"scriptc-fallback"';

/** The functions whose body `versionLoopBoundParameters` split into a copy
 * and a fallback: each of them now holds the parameter test and two calls. */
function versionedNames(mod: IrModule): Set<string> {
  const names = new Set<string>();
  for (const fn of mod.functions) {
    const at = fn.name.indexOf(INT32_FALLBACK_SUFFIX);
    if (at > 0) names.add(fn.name.slice(0, at));
  }
  return names;
}

/** The names the module's versions split, computed once. */
function versionedFunctions(emitter: LlEmitter): Set<string> {
  let names = emitter.int32Versioned;
  if (names === null) {
    names = versionedNames(emitter.mod);
    emitter.int32Versioned = names;
  }
  return names;
}

export function emitFunction(emitter: LlEmitter, fn: IrFunction): string {
  const B = new BlockBuilder();
  emitter.B = B;
  emitter.currentFunctionName = fn.name;
  emitter.currentUnwindAbi = emitter.unwindAbi.has(fn.name);
  emitter.usesLandingPads = false;
  emitter.aliasScopedVersions = 0;
  emitter.findInt32Allocations(fn);
  emitter.speculativeLeaves = 0;
  emitter.currentTier = fn.tier;
  // Guard groups (js-groups.ts): dynamic-tier reads of one subject inside
  // one statement share one layout probe.
  emitter.groupRuns.clear();
  emitter.jsGroupPlan =
    fn.tier === "dynamic" && jsImmediates(emitter)
      ? planJsGroups(fn, emitter.jsIcSites, emitter.int32Abis)
      : null;
  // Fiber switches restore the active exception cell before control
  // returns to a synchronous frame (emitPendingCheck).
  B.excCellInvariant = fn.async !== true && fn.generator === undefined;
  emitter.debugScope = emitter.locations?.function(fn) ?? null;
  B.debugLocation =
    emitter.locations?.location(emitter.debug === null ? null : fn.loc, emitter.debugScope) ?? null;
  emitter.frames = [];
  emitter.scopes = [];
  emitter.unwindCleanups.clear();
  emitter.fnCleanups.clear();
  emitter.entryNullSlots.clear();
  emitter.unwindReleases.length = 0;
  emitter.unwindReleaseLabels.clear();
  emitter.jumpTargets = [];
  emitter.currentLocals = new Map(fn.locals.map((l) => [l.id, l]));
  emitter.currentParameters = new Set(fn.params.map((p) => p.localId));
  emitter.byRefSlotParams.clear();
  emitter.byRefBoxParams.clear();
  for (const p of fn.params) {
    if (p.byRef === "slot") emitter.byRefSlotParams.add(p.localId);
    else if (p.byRef === "box") emitter.byRefBoxParams.add(p.localId);
  }
  emitter.lazyCaptureBoxes.clear();
  emitter.lazyStackBoxes.clear();
  // An unchanged captured parameter keeps its value in a plain slot; the
  // binding is boxed only for closures (captureBox).
  // A stable binding whose every capture copies its value has no box, and
  // neither has a capture this body receives by value (value-captures.ts):
  // both are plain locals here. A capture received by value that a
  // box-holding environment captures in turn gets its box like an unchanged
  // parameter does.
  const environment = emitter.valueCaptures.layout(fn.name);
  const plainBindings = emitter.valueCaptures.plain(fn);
  const valueBindings = new Set(plainBindings);
  if (environment !== null)
    fn.captures!.forEach((capture, index) => {
      if (environment.slots[index]!.kind !== "box") valueBindings.add(capture.localId);
    });
  emitter.valueBindings = valueBindings;
  for (const id of valueBindings) {
    const { boxed: _boxed, ...plain } = emitter.currentLocals.get(id)!;
    emitter.currentLocals.set(id, plain);
  }
  const lazyParameters = new Set<string>();
  for (const id of emitter.lazyCaptures.parameters(fn)) {
    if (plainBindings.has(id)) continue;
    lazyParameters.add(id);
    const { boxed: _boxed, ...plain } = emitter.currentLocals.get(id)!;
    emitter.currentLocals.set(id, plain);
    emitter.lazyCaptureBoxes.set(id, "");
  }
  for (const id of emitter.valueCaptures.boxedOnDemand(fn)) emitter.lazyCaptureBoxes.set(id, "");
  emitter.runningExtrema = emitter.debug === null ? runningExtremumUpdates(fn) : new Set();
  emitter.currentConstantCallbacks =
    emitter.debug === null ? (emitter.constantCallbacks.get(fn.name) ?? new Map()) : new Map();
  emitter.knownCallbacks.clear();
  emitter.callbackVersionsEnabled = emitter.debug === null && !fn.async && !fn.generator;
  // Preserve concrete source bindings for debugger inspection. Suspended
  // functions keep the established array lifetime across continuations.
  emitter.streamingSplitsEnabled = emitter.debug === null && !fn.async && !fn.generator;
  emitter.stackCallbacks.reset(emitter.streamingSplitsEnabled);
  emitter.stackCaptures.reset(
    fn,
    emitter.streamingSplitsEnabled,
    lazyParameters,
    plainBindings,
    emitter.valueCaptures,
  );
  emitter.privateSplitLocals = emitter.streamingSplitsEnabled
    ? findPrivateSplitLocals(fn)
    : new Map();
  emitter.storedSplits.clear();
  emitter.splitSpans.clear();
  emitter.stringSlices.clear();
  const initializerBindings = emitter.initializerBindings.get(fn.name) ?? [];
  const numericFn = withInitializerBindings(fn, initializerBindings);
  emitter.numericLocals = new Map(numericFn.locals.map((l) => [l.id, l]));
  emitter.constLengthParams.clear();
  for (const param of numericFn.params)
    if (param.constLength !== undefined)
      emitter.constLengthParams.set(param.localId, param.constLength);
  emitter.borrowedParameters.clear();
  emitter.referenceWrites?.enter(fn);
  emitter.reboundOwnerSlots.clear();
  emitter.projectedParameters.clear();
  const projectedParameterIndexes = emitter.callLifetimes.parameters.get(fn.name);
  if (projectedParameterIndexes)
    for (const index of projectedParameterIndexes)
      emitter.projectedParameters.add(fn.params[index]!.localId);
  emitter.stableCallBindings = emitter.callLifetimes.bindings.get(fn.name) ?? new Set();
  const borrowedParameterIndexes = emitter.callLifetimes.borrowed.get(fn.name);
  if (borrowedParameterIndexes) {
    // Rebound walk parameters borrow too, but only unchanged ones may
    // serve as stable owners for call arguments and aliases.
    for (const index of borrowedParameterIndexes)
      if (
        !emitter.walkBorrowsByFunction.get(fn.name)?.has(fn.params[index]!.localId) &&
        !emitter.reboundByFunction.get(fn.name)?.has(fn.params[index]!.localId)
      )
        emitter.borrowedParameters.add(fn.params[index]!.localId);
  }
  // A generator frame owns its unchanged parameters across suspensions.
  const generatorParameters = emitter.callLifetimes.generatorParameters.get(fn.name);
  if (generatorParameters !== undefined)
    for (const id of generatorParameters) emitter.borrowedParameters.add(id);
  emitter.captureIds = new Set(
    [...(fn.captures ?? []), ...(fn.classCaptures ?? [])].map((c) => c.localId),
  );
  emitter.stableCaptureIds =
    fn.captures !== undefined ? emitter.lazyCaptures.stableCaptures(fn.name) : new Set();
  emitter.integerLoopBindings.clear();
  emitter.integerTemps.clear();
  emitter.integerTempsEnabled = emitter.debug === null && !fn.async && !fn.generator;
  emitter.currentBytesHeadersMutable =
    emitter.mod.bytesHeadersMutable === true || emitter.bytesHeaderMutators.has(fn.name);
  beginFunctionLoops(emitter, fn, numericFn);
  beginFunctionLanes(emitter, numericFn);
  emitter.speculativeLoopsEnabled = LOOPS.of(emitter).countedLoopsEnabled;
  emitter.loopCopiesEnabled = fn.plainLoops !== true;
  emitter.speculativeFunction = fn.name;
  emitter.speculation = null;
  emitter.speculationResume = null;
  emitter.int32Kinds = null;
  emitter.int32KindResume = null;
  emitter.finalFieldBorrows =
    !fn.async &&
    !fn.generator &&
    constructorClass(fn.name) === null &&
    emitter.finalFields.size > 0;
  emitter.integerViews.clear();
  emitter.orderedViews.clear();
  emitter.fieldPointerTags.clear();
  emitter.compressedFieldPtrs.clear();
  emitter.integerArrayBindings.clear();
  emitter.loopArrayBorrows =
    emitter.debug === null
      ? findLoopArrayBorrows(
          fn,
          emitter.callLifetimes,
          emitter.referenceEffects,
          emitter.optionalArrayReads,
          emitter.referenceWrites,
          emitter.fnByName,
          emitter.nodeIndex,
        )
      : new Set();
  emitter.localArrayReads = findLocalArrayReads(
    fn,
    emitter.fnByName,
    emitter.unionsById,
    emitter.referenceEffects.functions,
    emitter.callLifetimes,
    emitter.optionalArrayReads,
    emitter.loopArrayBorrows,
    emitter.debug === null ? emitter.referenceEffects : undefined,
  );
  emitter.callArrayReads = findCallArrayReads(
    fn,
    emitter.optionalArrayReads,
    emitter.referenceEffects.functions,
    emitter.callLifetimes,
    emitter.debug === null ? emitter.referenceEffects : undefined,
  );
  emitter.scalarStringSlices =
    emitter.debug === null ? findScalarStringSlices(fn, emitter.callLifetimes) : new Map();
  emitter.scratchStringSlices =
    emitter.debug === null
      ? findScratchStringSlices(
          fn,
          emitter.callLifetimes,
          emitter.scalarStringSlices,
          emitter.lendingFacts,
        )
      : new Set();
  emitter.mapReadLifetimes = findMapReadLifetimes(
    fn,
    emitter.boxedUnionsById,
    emitter.callLifetimes,
    emitter.referenceEffects,
  );
  const stable = emitter.callLifetimes.bindings.get(fn.name);
  emitter.borrowedMapGets = findMapReadBorrows(
    fn,
    emitter.referenceEffects,
    (decl) =>
      decl.init !== null &&
      stable?.has(decl.localId) === true &&
      !emitter.mapReadLifetimes.locals.has(decl.localId) &&
      borrowableMapGet(emitter, decl.init),
  );
  emitter.readNumberMapWrites = findReadNumberMapWrites(fn);
  emitter.numberMapKeyIntegers = new Map();
  emitter.mapEntryFusion = emitter.debug === null ? findMapEntryFusions(fn) : null;
  emitter.recordEntryFusion = emitter.debug === null ? findRecordEntryFusions(emitter, fn) : null;
  emitter.localStackUnions = findLocalStackUnions(
    fn,
    emitter.callLifetimes,
    emitter.boxedUnionsById,
  );
  emitter.localStackObjects = emitter.stackObjects
    ? findLocalStackObjects(emitter, fn, emitter.callLifetimes)
    : new Map();
  emitter.reassignedStackObjects = emitter.stackObjects
    ? findReassignedStackObjects(emitter, fn, emitter.callLifetimes)
    : new Set();
  emitter.stackObjectSlots = new Map();
  emitter.stackObjectFieldPtrs = new Map();
  emitter.localUnionStorageProofs = findLocalUnionStorage(
    fn,
    emitter.callLifetimes,
    emitter.unionSources,
  );
  emitter.localUnionStorage = new Map();
  emitter.walkBorrows = emitter.walkBorrowsByFunction.get(fn.name) ?? new Set();
  const reboundParameters = emitter.reboundByFunction.get(fn.name);
  emitter.stringCursorLoops =
    emitter.debug === null
      ? findStringCursorLoops(fn, {
          plain: (id) =>
            !emitter.valueBindings.has(id) &&
            !emitter.walkBorrows.has(id) &&
            !emitter.lazyCaptureBoxes.has(id) &&
            !emitter.privateSplitLocals.has(id) &&
            reboundParameters?.has(id) !== true,
          captured: emitter.captureIds,
          parameters: new Set(fn.params.map((param) => param.localId)),
        })
      : new Map();
  const slotFacts = emitter.int32Slots.facts(fn.name);
  const fnFacts = emitter.factsIndex?.functionFor(fn) ?? null;
  const attested =
    fnFacts !== null && emitter.factsIndex !== null
      ? emitter.factsIndex.attestedAccesses(numericFn, fnFacts)
      : null;
  emitter.lentSites = emitter.lentSitesOf(numericFn);
  emitter.attestedNonZeroDivisors =
    fnFacts !== null && emitter.factsIndex !== null
      ? emitter.factsIndex.attestedNonZeroDivisors(numericFn, fnFacts)
      : new Set();
  const rangeFacts = analyzeIntegerRangeFacts(numericFn, slotFacts);
  emitter.integerRanges = rangeFacts.ranges;
  emitter.finiteU32Inputs = rangeFacts.finiteU32Inputs;
  emitter.integerLoopRanges = rangeFacts.loopRanges;
  beginLoopEntryVersions(emitter, numericFn, slotFacts, rangeFacts);
  emitter.int32Elements = slotFacts.elements ?? null;
  emitter.integerOrNaNLocals = findIntegerOrNaNLocals(emitter, numericFn);
  const checkFreeBase = (name: string): boolean => {
    if (emitter.checkFreeFunctions.has(name)) return true;
    const stripped = stripCloneSuffix(name);
    return stripped !== name && emitter.checkFreeFunctions.has(stripped);
  };
  emitter.currentCheckFree =
    emitter.debug === null &&
    !fn.async &&
    !fn.generator &&
    (fnFacts === null || spendable(fnFacts)) &&
    checkFreeBase(fn.name);
  const pointerBits = emitter.sizeType === "i32" ? 32 : 64;
  if (emitter.requireProofs) {
    emitter.bytesBounds = verifiedBytesBounds(
      numericFn,
      emitter.integerRanges,
      emitter.currentBytesHeadersMutable,
      attested ?? undefined,
      pointerBits,
    );
  } else {
    emitter.bytesBounds = emitter.currentCheckFree
      ? findAllBytesAccesses(numericFn)
      : emitter.currentBytesHeadersMutable
        ? new Set()
        : findBytesBounds(numericFn, emitter.integerRanges, pointerBits);
  }
  emitter.bytesOwned = new Set();
  // Debug builds keep every number local a double for the debugger's
  // variable view. Lazily boxed captured parameters keep their double,
  // which the box is created from, and so do plain copies of a capture or
  // such a parameter (copyStableCaptures): the source already holds the
  // double, which an i32 copy would convert and widen again on every call.
  // Initializer bindings proven int32 move into an i32 local of their
  // initializer: no other code observes the global, so the loop-carried
  // value never round-trips through the double slot.
  const initializerLocals = initializerLocalCandidates(initializerBindings);
  const int32Locals =
    emitter.debug === null
      ? findInt32Locals(
          withInitializerLocals(fn, initializerLocals),
          emitter.integerRanges,
          emitter.int32Slots.facts(fn.name),
          new Set([...emitter.lazyCaptureBoxes.keys(), ...emitter.doubleCopies(fn)]),
        )
      : null;
  emitter.int32Locals = int32Locals?.locals ?? new Map();
  emitter.int32LocalWrites = int32Locals?.values ?? new Set();
  const localizedGlobals = new Set<string>();
  for (const global of initializerLocals) {
    if (!emitter.int32Locals.has(global.id)) continue;
    localizedGlobals.add(global.id);
    emitter.currentLocals.set(global.id, {
      id: global.id,
      name: global.name,
      type: global.type,
      mutable: global.mutable,
    });
  }
  emitter.chainSlots.clear();
  emitter.finallyStack = [];
  emitter.tryStack = [];
  emitter.loopDepth = 0;
  emitter.currentReturnType = fn.returnType;
  const int32Abi = emitter.int32Abis.get(fn.name);
  emitter.currentInt32Result = int32Abi?.result === true;
  emitter.currentUInt64Result = int32Abi?.uint64Result === true;
  emitter.currentRecordUnionLayout = int32Abi?.recordUnion ?? null;
  emitter.currentUnionResult = int32Abi?.union === true;
  const unboxedRecordUnions =
    emitter.debug === null && emitter.recordUnionLayouts.size > 0
      ? findUnboxedRecordUnionLocals(
          fn,
          emitter.recordUnionLayouts,
          emitter.recordsById,
          emitter.recordUnionProducers,
          emitter.currentRecordUnionLayout,
        )
      : { locals: new Map<string, RecordUnionLayout>(), written: new Set<string>() };
  emitter.unboxedRecordUnionLocals = unboxedRecordUnions.locals;
  emitter.unboxedRecordUnionWritten = unboxedRecordUnions.written;
  emitter.uint64Locals =
    emitter.debug === null
      ? findUInt64Locals(
          fn,
          emitter.mod,
          emitter,
          new Set([...emitter.valueBindings, ...emitter.lazyCaptureBoxes.keys()]),
        )
      : new Set();
  for (const id of emitter.unboxedRecordUnionLocals.keys()) {
    emitter.localStackUnions.delete(id);
    emitter.localUnionStorageProofs.delete(id);
    emitter.localArrayReads.delete(id);
    emitter.mapReadLifetimes.locals.delete(id);
  }
  for (const id of emitter.uint64Locals) {
    emitter.localArrayReads.delete(id);
    emitter.mapReadLifetimes.locals.delete(id);
  }
  if (
    emitter.walkBorrows.size > 0 &&
    (emitter.unboxedRecordUnionLocals.size > 0 || emitter.uint64Locals.size > 0)
  ) {
    emitter.walkBorrows = new Set(
      [...emitter.walkBorrows].filter(
        (id) => !emitter.unboxedRecordUnionLocals.has(id) && !emitter.uint64Locals.has(id),
      ),
    );
  }
  emitter.currentGenerator = fn.generator ?? null;
  emitter.currentAsyncGenerator = fn.async === true && fn.generator !== undefined;
  emitter.currentBorrowedReturn = emitter.borrowedReturns.has(fn.name);
  emitter.lastUseMoves.clear();
  emitter.varRefCounts = null;
  emitter.currentFunctionBody = fn.body;
  emitter.inConstructor = emitter.constructorFunctions.has(fn.name);
  emitter.currentCoro = null;
  emitter.logArgSlots = 0;

  if (emitter.coroLowered(fn)) {
    emitter.usesCoroutines = true;
    emitter.declare(`declare token @llvm.coro.id(i32, ptr, ptr, ptr)`);
    emitter.declare(`declare ${emitter.sizeType} @llvm.coro.size.${emitter.sizeType}()`);
    emitter.declare(`declare ptr @llvm.coro.begin(token, ptr)`);
    emitter.declare(`declare token @llvm.coro.save(ptr)`);
    emitter.declare(`declare i8 @llvm.coro.suspend(token, i1)`);
    emitter.declare(`declare ptr @llvm.coro.free(token, ptr)`);
    emitter.declare(`declare void @llvm.coro.end(ptr, i1, token)`);
    // Native frames come from the runtime's small-block allocator.
    const frameAlloc = emitter.wasi ? "malloc" : "scr_rt_calloc";
    emitter.declare(`declare ptr @${frameAlloc}(${emitter.sizeType})`);
    emitter.declare(`declare void @${emitter.wasi ? "free" : "scr_rt_free"}(ptr)`);
    const started = emitter.wasi ? "scr_wasi_coro_started" : "scr_coro_started";
    emitter.declare(`declare void @${started}(ptr)`);
    emitter.declare(`declare ptr @scr_fiber_self()`);
    const id = B.tmp();
    const size = B.tmp();
    const mem = B.tmp();
    const handle = B.tmp();
    const self = B.tmp();
    B.line(`${id} = call token @llvm.coro.id(i32 0, ptr null, ptr null, ptr null)`);
    B.line(`${size} = call ${emitter.sizeType} @llvm.coro.size.${emitter.sizeType}()`);
    B.line(`${mem} = call ptr @${frameAlloc}(${emitter.sizeType} ${size})`);
    B.line(`${handle} = call ptr @llvm.coro.begin(token ${id}, ptr ${mem})`);
    B.line(`call void @${started}(ptr ${handle})`);
    B.line(`${self} = call ptr @scr_fiber_self()`);
    // A native synchronous body owns its generator for the whole run (the
    // ScrGen owns the frame), so its OUT slot address is fixed.
    let out: string | null = null;
    const yieldKind = fn.generator?.yieldT.kind;
    if (!emitter.wasi && fn.async !== true && (yieldKind === "f64" || yieldKind === "bool")) {
      emitter.declare(`declare ptr @scr_gen_of_fiber(ptr)`);
      const gen = B.tmp();
      B.line(`${gen} = call ptr @scr_gen_of_fiber(ptr ${self})`);
      out = emitter.genOutSlot(gen);
    }
    emitter.currentCoro = {
      kind: fn.generator !== undefined ? "generator" : "async",
      awaits: fn.async === true,
      id,
      handle,
      self,
      finalLabel: B.newLabel("coro.final"),
      cleanupLabel: B.newLabel("coro.cleanup"),
      suspendLabel: B.newLabel("coro.suspend"),
      out,
    };
  }

  const paramIds = new Set(fn.params.map((p) => p.localId));
  if (emitter.debug === null) {
    // An eager slot is shared by *all* loop copies. Only discount it when
    // the baseline comparison facts apply to every copy. For byte versions
    // an unproved access suffices to keep the original policy; do not plan
    // (or emit) all their guards a second time to save a single slot.
    const discounts =
      rangeFacts.finiteU32Inputs?.size && !hasLoopEntryVersions(emitter)
        ? rangeFacts.finiteU32Inputs
        : undefined;
    for (const id of findIntegerViews(
      numericFn,
      emitter.nodeIndex,
      discounts,
      discounts ? (read) => integerOrNaNRange(emitter, read) !== null : undefined,
      discounts
        ? (node) => {
            if (
              node.kind === "for" &&
              LOOPS.of(emitter).byteWindowsEnabled &&
              node.cond?.kind === "bin" &&
              (isByteWindowLimit(node.cond.left) || isByteWindowLimit(node.cond.right))
            )
              return true;
            return (
              LOOPS.of(emitter).bytesLoopVersionsEnabled &&
              !emitter.bytesBounds.has(node) &&
              visitByteLoopAccess(node)
            );
          }
        : undefined,
    )) {
      // An i32 slot is its own view.
      if (emitter.int32Locals.has(id)) continue;
      const slot = B.slot();
      B.entryAllocas.push(
        `${slot} = alloca i32 ; integer view ${emitter.numericLocals.get(id)!.name}`,
      );
      emitter.integerViews.set(id, slot);
      // A local of exact integers or NaN also keeps whether it is NaN, so
      // its integer is usable without converting the double.
      if (emitter.integerOrNaNLocals.has(id)) {
        const ordered = B.slot();
        B.entryAllocas.push(
          `${ordered} = alloca i1 ; ordered view ${emitter.numericLocals.get(id)!.name}`,
        );
        emitter.orderedViews.set(id, ordered);
      }
    }
  }
  for (const global of initializerBindings) {
    if (!emitter.integerViews.has(global.id)) continue;
    const value = B.tmp();
    B.line(`${value} = load double, ptr @${mangleGlobal(global.id)}`);
    emitter.storeIntegerView(global.id, { name: value, type: global.type });
  }
  // A number global only its guarded, synchronous initializer reads or
  // writes (findInitializerBindings) is invisible to every other function,
  // and reentry returns before reaching it, so a local slot can stand in
  // for it: LLVM keeps it in a register across calls and loops that would
  // otherwise force a store and reload per iteration. The global's
  // storage is never read again, so nothing writes the slot back. Bindings
  // proven int32 already live in an i32 local (localizedGlobals above);
  // this covers the remaining doubles.
  emitter.privateGlobalSlots.clear();
  if (emitter.debug === null && emitter.currentCoro === null && !fn.async && !fn.generator) {
    const conditional = initializerLocals.length ? conditionalLoopWrites(fn.body) : null;
    for (const global of initializerLocals) {
      if (localizedGlobals.has(global.id)) continue;
      // A conditional update in a loop stays a memory update (see
      // conditionalLoopWrites).
      if (conditional?.has(global.id)) continue;
      const slot = B.slot();
      const value = B.tmp();
      B.entryAllocas.push(`${slot} = alloca double ; module binding ${global.name}`);
      B.line(`${value} = load double, ptr @${mangleGlobal(global.id)}`);
      B.line(`store double ${value}, ptr ${slot}`);
      emitter.privateGlobalSlots.set(global.id, slot);
    }
  }
  for (const local of emitter.currentLocals.values()) {
    // A `byRef: "slot"` parameter already arrives as a pointer to the caller's
    // typed stack cell (`%p_<id>`), so it needs no local alloca.
    if (emitter.byRefSlotParams.has(local.id)) continue;
    // Boxed locals' slots hold their capture BOX (a ptr); stackCell locals
    // hold their payload directly (`llType(local.type)`) on the declaring
    // frame's stack; captured (env-borrowed) locals bind the incoming box
    // below. A caught-typed local is a catch binding: its slot holds the
    // ScrCaught snapshot box the catch prologue takes (scr_exc_take).
    const unboxedRecordUnion = emitter.unboxedRecordUnionLocals.get(local.id);
    const isBoxPtr =
      (local.boxed && !local.stackCell) ||
      (emitter.captureIds.has(local.id) && !valueBindings.has(local.id)) ||
      local.type.kind === "caught";
    const slotTy = isBoxPtr
      ? "ptr"
      : emitter.int32Locals.has(local.id)
        ? "i32"
        : emitter.uint64Locals.has(local.id)
          ? "i64"
          : unboxedRecordUnion !== undefined
            ? unboxedRecordUnion.llType
            : emitter.llType(local.type);
    B.entryAllocas.push(`%${mangleLocal(local.id)} = alloca ${slotTy} ; ${local.name}`);
    emitter.emitDebugLocal(
      local,
      `%${mangleLocal(local.id)}`,
      fn.params.findIndex((p) => p.localId === local.id) + 1,
      emitter.captureIds.has(local.id) && !valueBindings.has(local.id),
    );
    // A localized initializer binding starts at its global's zero value.
    if (localizedGlobals.has(local.id)) B.line(`store i32 0, ptr %${mangleLocal(local.id)}`);
    // Refcounted/boxed locals start NULL (the C prologue's `= NULL`):
    // scope-exit releases run whether or not an assign ever did.
    if (paramIds.has(local.id) || emitter.captureIds.has(local.id)) continue;
    if (emitter.uint64Locals.has(local.id)) continue;
    if (unboxedRecordUnion !== undefined) {
      if (unboxedRecordUnion.hasPtrs) {
        B.line(`store ${unboxedRecordUnion.dummy}, ptr %${mangleLocal(local.id)}`);
      }
      continue;
    }
    if ((local.boxed && !local.stackCell) || isRefCounted(local.type)) {
      const slot = `%${mangleLocal(local.id)}`;
      B.line(`store ptr null, ptr ${slot}`);
      emitter.entryNullSlots.add(slot);
    }
  }
  // A body holding thousands of capture boxes compiles unoptimized, its
  // box pointers kept in their slots (see boxSlotCount).
  const unoptimized = emitter.currentCoro === null && boxSlotCount(fn) >= UNOPTIMIZED_BOX_SLOTS;
  if (unoptimized) {
    const slots = new Set<string>();
    for (const local of emitter.currentLocals.values())
      if (local.boxed || emitter.captureIds.has(local.id) || valueBindings.has(local.id))
        slots.add(`%${mangleLocal(local.id)}`);
    B.volatileSlots = slots;
    // Without optimization a versioned copy only adds code.
    LOOPS.of(emitter).bytesLoopVersionsEnabled = false;
  }
  // Captured bindings come in through the environment — borrowed for the
  // whole call (the closure owns them): bound here, never released here.
  // A capture received by value is the environment's own reference, lent
  // for the call in the same way.
  (fn.captures ?? []).forEach((c, i) => {
    const slot = environment?.slots[i];
    if (slot !== undefined && slot.kind !== "box") {
      const from = emitter.environmentValue(environment!, "%sc_env", i);
      const stored = B.tmp();
      B.line(`${stored} = load ${from.type}, ptr ${from.ptr}`);
      let value = stored;
      if (from.type === "i8") {
        value = B.tmp();
        B.line(`${value} = icmp ne i8 ${stored}, 0`);
      }
      B.line(
        `store ${emitter.llType(c.type)} ${value}, ptr %${mangleLocal(c.localId)} ; captured value ${c.name}`,
      );
      return;
    }
    const index = slot?.index ?? i;
    const caps = B.tmp();
    const p = B.tmp();
    const box = B.tmp();
    B.line(`${caps} = getelementptr inbounds %ScrClosure, ptr %sc_env, i64 1 ; caps`);
    B.line(
      `${p} = getelementptr inbounds ptr, ptr ${caps}, ${emitter.sizeType} ${index} ; caps[${index}]`,
    );
    B.line(`${box} = load ptr, ptr ${p}`);
    B.line(`store ptr ${box}, ptr %${mangleLocal(c.localId)} ; captured ${c.name}`);
  });
  (fn.classCaptures ?? []).forEach((c) => {
    const self = fn.params[0]!;
    if (self.type.kind !== "object")
      throw new InternalCompilerError("class captures require an instance receiver");
    const classSlot = B.tmp();
    const classValue = B.tmp();
    const caps = B.tmp();
    const slot = B.tmp();
    const box = B.tmp();
    B.line(
      `${classSlot} = getelementptr inbounds %${mangleClassStruct(self.type.className)}, ptr %p_${mangleLocal(self.localId)}, i64 0, i32 ${classEnvironmentIndex(emitter.classMeta.get(self.type.className)!)}`,
    );
    B.line(`${classValue} = load ptr, ptr ${classSlot}`);
    B.line(`${caps} = getelementptr inbounds %ScrClassObj, ptr ${classValue}, i64 1`);
    B.line(`${slot} = getelementptr inbounds ptr, ptr ${caps}, ${emitter.sizeType} ${c.slot}`);
    B.line(`${box} = load ptr, ptr ${slot}`);
    B.line(`store ptr ${box}, ptr %${mangleLocal(c.localId)} ; class capture ${c.name}`);
  });
  // Params spill into their slots; the function scope owns refcounted
  // params (callees own their params — callers passed +1). Boxed params
  // allocate the shared binding and move the raw value in.
  const fnScope: LlScopeEntry[] = [];
  for (const id of emitter.lazyCaptureBoxes.keys()) {
    const cache = B.slot();
    B.entryAllocas.push(`${cache} = alloca ptr ; lazy box ${emitter.currentLocals.get(id)!.name}`);
    B.line(`store ptr null, ptr ${cache}`);
    fnScope.push({
      slot: cache,
      type: emitter.currentLocals.get(id)!.type,
      boxed: true,
      lazy: true,
    });
    emitter.lazyCaptureBoxes.set(id, cache);
    // Environments that finish during the call can share an immortal
    // frame box. Its payload owner is released with the function scope.
    const stack = emitter.stackCaptures.emit(emitter, id, emitter.currentLocals.get(id)!.type);
    if (stack) {
      emitter.lazyStackBoxes.set(id, stack.box);
      if (stack.owner) fnScope.push(stack.owner);
    }
  }
  const borrowed = emitter.callLifetimes.borrowed.get(fn.name);
  for (const [index, p] of fn.params.entries()) {
    const local = emitter.currentLocals.get(p.localId)!;
    if (p.byRef === "slot") continue;
    const slot = `%${mangleLocal(p.localId)}`;
    if (p.byRef === "box") {
      B.line(`store ptr %p_${mangleLocal(p.localId)}, ptr ${slot} ; ${p.name} (byRef box)`);
      continue;
    }
    if (local.stackCell) {
      B.line(
        `store ${emitter.llType(p.type)} %p_${mangleLocal(p.localId)}, ptr ${slot} ; ${p.name} (stack cell param)`,
      );
      if (isRefCounted(p.type) && !borrowed?.has(index)) {
        fnScope.push({ slot, type: p.type });
        emitter.entryNullSlots.add(slot);
      }
      continue;
    }
    if (local.boxed) {
      const box = B.tmp();
      B.line(`${box} = ${boxNewCall(emitter.shapeHost, p.type)} ; ${p.name} (boxed param)`);
      emitter.boxSet(box, p.type, `%p_${mangleLocal(p.localId)}`);
      B.line(`store ptr ${box}, ptr ${slot}`);
      fnScope.push({ slot, type: p.type, boxed: true });
      continue;
    }
    if (emitter.uint64Locals.has(p.localId)) {
      if (int32Abi?.uint64Params?.[index]) {
        B.line(`store i64 %p_${mangleLocal(p.localId)}.u64, ptr ${slot}`);
      } else {
        const unboxed = unboxUInt64(emitter, `%p_${mangleLocal(p.localId)}`);
        B.line(`store i64 ${unboxed}, ptr ${slot}`);
        if (isRefCounted(p.type) && !borrowed?.has(index)) {
          emitter.releaseFrame(`%p_${mangleLocal(p.localId)}`, p.type);
        }
      }
      continue;
    }
    const incoming: LlValue = { name: `%p_${mangleLocal(p.localId)}`, type: p.type };
    if (int32Abi?.params[index]) {
      const bits = `%p_${mangleLocal(p.localId)}${INT32_ABI_SUFFIX}`;
      incoming.uint32 = bits;
      incoming.integer = { name: bits, type: "i32", signed: true, range: INT32_RANGE };
    }
    if (emitter.storeInt32Local(p.localId, incoming)) continue;
    B.line(`store ${emitter.llType(p.type)} %p_${mangleLocal(p.localId)}, ptr ${slot}`);
    emitter.storeIntegerView(p.localId, incoming);
    if (isRefCounted(p.type) && !borrowed?.has(index)) {
      fnScope.push({ slot, type: p.type });
      emitter.entryNullSlots.add(slot);
      emitter.noteParameterMove(fn, p.localId, slot);
    }
    if (emitter.reboundByFunction.get(fn.name)?.has(p.localId) && borrowed?.has(index)) {
      // The caller's borrow stays in the parameter slot; values the body
      // assigns are owned here until rebinding or exit releases them.
      const owner = `${slot}.owner`;
      B.entryAllocas.push(`${owner} = alloca ptr`);
      B.line(`store ptr null, ptr ${owner}`);
      fnScope.push({ slot: owner, type: p.type });
      emitter.entryNullSlots.add(owner);
      emitter.reboundOwnerSlots.set(p.localId, owner);
    }
  }
  emitter.scopes.push(fnScope);
  emitter.beginArenaFunction(fn);
  // Stackful native fibers and native coroutine frames retain these frames
  // while suspended. The active exception context owns the chain, so
  // concurrent fibers isolate it.
  emitter.framePositions = null;
  emitter.frameActive = false;
  emitter.currentFrameName =
    emitter.conversionTrace || emitter.stackPositions ? emitter.frameNameOf(fn) : undefined;
  const positions = emitter.framePositionsOf(fn);
  // A module's top-level code (its `%init.<n>`) keeps a frame when its
  // positions are recorded: Node prints that frame for a stack captured at
  // module scope.
  const initFrame = emitter.stackPositions && fn.name.startsWith("%init.");
  if (
    emitter.stackTraces &&
    !emitter.wasi &&
    (fn.sourceName !== undefined ||
      positions !== null ||
      initFrame ||
      (emitter.stackPositions &&
        emitter.currentFrameName !== undefined &&
        !emitter.constructorCapturesOntoSelf(fn.name))) &&
    !emitter.unframedFunctions.has(fn.name)
  ) {
    B.entryAllocas.push(`%source_frame = alloca { ptr, ptr, ptr, ptr, i32, i32 }`);
    // Until its first statement runs, a positioned frame names the function
    // itself (the stack guard's RangeError is raised there).
    const frame = emitter.cstr(
      positions?.textAt(fn.loc) ??
        (fn.sourceName === undefined
          ? `    at ${fn.loc.file}`
          : frameText(fn.sourceName, fn.loc.file)),
    );
    if (
      B.excCellInvariant &&
      emitter.mod.lib === undefined &&
      emitter.mod.workers !== true &&
      emitter.mod.threadInstances !== true &&
      emitter.sizeType === "i64" &&
      // Unoptimized code would keep the inline push's values in stack
      // slots of their own; the calls add the frame's 40 bytes and no more.
      !emitter.positionedFrames
    ) {
      // Executables link the active-cell pointer as a plain global, and a
      // synchronous body sees one cell from entry to every return: push
      // and pop the frame inline (ScrExcCell.stack is at byte 56 on
      // 64-bit targets) instead of calling the runtime twice per call.
      emitter.declare(`@scr_exc_active = external global ptr`);
      B.line(`%source_frame.cell = load ptr, ptr @scr_exc_active`);
      B.line(`%source_frame.chain = getelementptr inbounds i8, ptr %source_frame.cell, i64 56`);
      B.line(`%source_frame.previous = load ptr, ptr %source_frame.chain`);
      B.line(`store ptr %source_frame.previous, ptr %source_frame`);
      B.line(`%source_frame.text = getelementptr inbounds i8, ptr %source_frame, i64 8`);
      B.line(`store ptr ${frame}, ptr %source_frame.text`);
      // No call/throw site runs yet: the frame holds its constant line.
      B.line(`%source_frame.fn = getelementptr inbounds i8, ptr %source_frame, i64 16`);
      B.line(`store ptr null, ptr %source_frame.fn`);
      B.line(`%source_frame.script = getelementptr inbounds i8, ptr %source_frame, i64 24`);
      B.line(`store ptr null, ptr %source_frame.script`);
      B.line(`%source_frame.line = getelementptr inbounds i8, ptr %source_frame, i64 32`);
      B.line(`store i32 0, ptr %source_frame.line`);
      B.line(`%source_frame.column = getelementptr inbounds i8, ptr %source_frame, i64 36`);
      B.line(`store i32 0, ptr %source_frame.column`);
      B.line(`store ptr %source_frame, ptr %source_frame.chain`);
      B.returnEpilogue = `store ptr %source_frame.previous, ptr %source_frame.chain`;
    } else {
      emitter.declare(`declare void @scr_stack_enter(ptr, ptr)`);
      emitter.declare(`declare void @scr_stack_leave(ptr)`);
      B.line(`call void @scr_stack_enter(ptr %source_frame, ptr ${frame})`);
      B.returnEpilogue = `call void @scr_stack_leave(ptr %source_frame)`;
    }
    emitter.framePositions = positions;
    emitter.frameActive = true;
  }
  if (emitter.stackChecks?.has(fn.name)) emitter.emitStackCheck();
  if (emitter.workerEntryPolls?.has(fn.name)) emitter.emitPendingCheck(undefined, true);
  const prevBytesHeaders = emitter.bytesHeaders;
  const prevBytesAliasScopes = emitter.bytesAliasScopes;
  if (emitter.currentCheckFree || emitter.debug === null) {
    emitter.bytesHeaders = emitFunctionBytesHeaders(emitter, fn) ?? prevBytesHeaders;
  }
  if (
    emitter.debug === null &&
    fnFacts !== null &&
    emitter.factsIndex !== null &&
    !emitter.currentBytesHeadersMutable
  ) {
    const reqs = emitter.factsIndex.verifiedRequires(numericFn, fnFacts);
    if (reqs.length > 0) {
      const sizeTy = emitter.sizeType;
      const paramI64 = new Map<number, string>();
      const loadParamI64 = (idx: number): string | null => {
        const cached = paramI64.get(idx);
        if (cached !== undefined) return cached;
        const p = fn.params[idx];
        if (p === undefined) return null;
        const i32Local = emitter.int32Locals.get(p.localId);
        if (i32Local === undefined) return null;
        const v32 = B.tmp();
        B.line(`${v32} = load i32, ptr ${emitter.binding(p.localId).slot}`);
        const v64 = B.tmp();
        B.line(`${v64} = ${i32Local.signed ? "sext" : "zext"} i32 ${v32} to i64`);
        paramI64.set(idx, v64);
        return v64;
      };
      const bytesLenI64 = new Map<string, string>();
      const loadBytesLenI64 = (idx: number, byteLength: boolean): string | null => {
        const key = `${idx}:${byteLength ? 1 : 0}`;
        const cached = bytesLenI64.get(key);
        if (cached !== undefined) return cached;
        const p = fn.params[idx];
        if (p === undefined || p.type.kind !== "bytes") return null;
        const local = emitter.currentLocals.get(p.localId);
        if (local === undefined || local.boxed === true) return null;
        const header =
          emitter.bytesHeaders !== null && emitter.bytesHeaders.fn === emitter.currentFunctionName
            ? emitter.bytesHeaders.locals.get(p.localId)
            : undefined;
        let lenSz: string;
        if (header !== undefined) {
          lenSz = header.length;
        } else {
          const view = B.tmp();
          B.line(
            `${view} = load ptr, ptr ${emitter.binding(p.localId).slot}${emitter.slotAlias(p.localId)}`,
          );
          lenSz = emitBytesHeaderLength(emitter, view);
        }
        const elemSize = BYTES_ELEMENT_SIZE[p.type.elem];
        let countSz = lenSz;
        if (byteLength && elemSize !== 1) {
          countSz = B.tmp();
          B.line(`${countSz} = shl ${sizeTy} ${lenSz}, ${Math.log2(elemSize)}`);
        }
        let len64 = countSz;
        if (sizeTy !== "i64") {
          len64 = B.tmp();
          B.line(`${len64} = zext ${sizeTy} ${countSz} to i64`);
        }
        bytesLenI64.set(key, len64);
        return len64;
      };
      for (const req of reqs) {
        if (req.kind === "nonNeg") {
          const val = loadParamI64(req.paramIndex);
          if (val === null) continue;
          emitter.declare("declare void @llvm.assume(i1)");
          const cmp = B.tmp();
          B.line(`${cmp} = icmp sge i64 ${val}, 0`);
          B.line(`call void @llvm.assume(i1 ${cmp})`);
        } else {
          const val = loadParamI64(req.paramIndex);
          const len = loadBytesLenI64(req.bytesParamIndex, req.byteLength);
          if (val === null || len === null) continue;
          let lhs = val;
          if (req.shift > 0) {
            const shifted = B.tmp();
            B.line(`${shifted} = shl nsw i64 ${lhs}, ${req.shift}`);
            lhs = shifted;
          }
          if (req.offset > 0) {
            const added = B.tmp();
            B.line(`${added} = add nsw i64 ${lhs}, ${req.offset}`);
            lhs = added;
          }
          emitter.declare("declare void @llvm.assume(i1)");
          const cmp = B.tmp();
          B.line(`${cmp} = icmp sle i64 ${lhs}, ${len}`);
          B.line(`call void @llvm.assume(i1 ${cmp})`);
        }
      }
    }
  }
  if (
    emitter.debug === null &&
    fnFacts !== null &&
    spendable(fnFacts) &&
    fnFacts.disjointParams.length > 0
  ) {
    const rebound = new Set<string>();
    everyStmtList(fn.body, {
      expr: (e) => {
        if (e.kind === "assignExpr" || e.kind === "incDec") rebound.add(e.localId);
        return true;
      },
      stmt: (s) => {
        if (s.kind === "assign" || s.kind === "forOf" || s.kind === "varDecl")
          rebound.add(s.localId);
        else if (s.kind === "tryCatch" && s.catchLocalId !== null) rebound.add(s.catchLocalId);
        return true;
      },
    });
    const disjointWith = new Map<number, Set<number>>();
    const paramIndexByLocal = new Map<string, number>();
    for (const [a, b] of fnFacts.disjointParams) {
      if (!Number.isInteger(a) || !Number.isInteger(b)) continue;
      if (a < 0 || b < 0 || a >= fn.params.length || b >= fn.params.length || a === b) continue;
      const pa = fn.params[a]!;
      const pb = fn.params[b]!;
      if (pa.type.kind !== "bytes" || pb.type.kind !== "bytes") continue;
      if (rebound.has(pa.localId) || rebound.has(pb.localId)) continue;
      paramIndexByLocal.set(pa.localId, a);
      paramIndexByLocal.set(pb.localId, b);
      let sa = disjointWith.get(a);
      if (!sa) disjointWith.set(a, (sa = new Set()));
      sa.add(b);
      let sb = disjointWith.get(b);
      if (!sb) disjointWith.set(b, (sb = new Set()));
      sb.add(a);
    }
    if (disjointWith.size > 0) {
      const version = emitter.aliasScopedVersions++;
      const cleanName = emitter.currentFunctionName.replace(/[^A-Za-z0-9_.$%]/g, "_");
      const domain = '!{!"scriptc typed-array views"}';
      const scope = (idx: number): string => `!{!"${cleanName}.cert.${version}.${idx}", ${domain}}`;
      const perParamAttachment = new Map<number, string>();
      const declaredScopes: string[] = [];
      for (const idx of [...disjointWith.keys()].sort((x, y) => x - y)) {
        declaredScopes.push(scope(idx));
        const others = [...disjointWith.get(idx)!].sort((x, y) => x - y).map(scope);
        perParamAttachment.set(
          idx,
          `, !alias.scope !{${scope(idx)}}, !noalias !{${others.join(", ")}}`,
        );
      }
      const attachments = new Map<IrExpr | IrStmt, string>();
      const attachIfParam = (node: IrExpr | IrStmt, recv: IrExpr | undefined): void => {
        if (recv?.kind !== "varRef") return;
        const pIdx = paramIndexByLocal.get(recv.localId);
        if (pIdx === undefined) return;
        attachments.set(node, perParamAttachment.get(pIdx)!);
      };
      everyStmtList(fn.body, {
        expr: (e) => {
          if (e.kind === "bytesIntrinsic" && (e.method === "get" || byteNumberAccess(e) !== null)) {
            attachIfParam(e, e.receiver);
          } else if (e.kind === "call" && e.callee.startsWith("%bytes.idxOr.")) {
            attachIfParam(e, e.args[0]);
          } else if (
            e.kind === "libCall" &&
            (e.fn === "bigint.dataViewGet" ||
              e.fn === "bigint.bufferRead" ||
              e.fn === "bigint.dataViewSet" ||
              e.fn === "bigint.bufferWrite")
          ) {
            attachIfParam(e, e.args[0]);
          }
          return true;
        },
        stmt: (s) => {
          if (s.kind === "bytesSet") attachIfParam(s, s.arr);
          return true;
        },
      });
      if (attachments.size > 0) {
        emitter.declare("declare void @llvm.experimental.noalias.scope.decl(metadata)");
        for (const s of declaredScopes) {
          B.line(`call void @llvm.experimental.noalias.scope.decl(metadata !{${s}})`);
        }
        emitter.bytesAliasScopes = new Map([...prevBytesAliasScopes, ...attachments]);
      }
    }
  }
  emitter.emitStmts(fn.body, true);
  emitter.bytesAliasScopes = prevBytesAliasScopes;
  emitter.bytesHeaders = prevBytesHeaders;
  emitter.frameActive = false;
  emitter.framePositions = null;
  // Implicit exit of a void function: release the function scope unless
  // the body already terminated its final block (return, or a throw
  // whose unwind released everything down to depth 0).
  if (fn.returnType.kind === "void" && !B.isTerminated()) {
    emitter.releaseScope(emitter.scopes[0]!);
    // Completing by falling off the end has nothing to await.
    if (emitter.currentAsyncGenerator) emitter.emitAsyncGenSettled();
    if (emitter.currentCoro !== null) {
      emitter.emitWasiFulfill(null);
      B.terminate(`br label %${emitter.currentCoro.finalLabel}`);
    } else {
      B.terminate("ret void");
    }
  }
  emitter.scopes.pop();

  const coro = emitter.currentCoro;
  if (coro !== null) {
    B.startBlock(coro.finalLabel);
    // Every exit of a coroutine body joins here: its source frame (part
    // of the coroutine frame) leaves the generator's own chain.
    const epilogue = B.returnEpilogue;
    B.returnEpilogue = null;
    if (epilogue !== null) B.line(epilogue);
    if (fn.captures !== undefined) {
      emitter.declare(`declare void @scr_closure_release(ptr)`);
      B.line(`call void @scr_closure_release(ptr %sc_env)`);
    }
    if (coro.kind === "generator") {
      const finish = emitter.wasi ? "scr_wasi_gen_finish" : "scr_gen_coro_finish";
      emitter.declare(`declare void @${finish}(ptr)`);
      B.line(`call void @${finish}(ptr ${coro.self})`);
    } else {
      const finish = emitter.wasi ? "scr_wasi_async_finish" : "scr_coro_async_finish";
      emitter.declare(`declare void @${finish}(ptr)`);
      B.line(`call void @${finish}(ptr ${coro.self})`);
    }
    const finalState = B.tmp();
    B.line(`${finalState} = call i8 @llvm.coro.suspend(token none, i1 true)`);
    B.terminate(
      `switch i8 ${finalState}, label %${coro.suspendLabel} [ i8 1, label %${coro.cleanupLabel} ]`,
    );
    B.startBlock(coro.cleanupLabel);
    const frame = B.tmp();
    B.line(`${frame} = call ptr @llvm.coro.free(token ${coro.id}, ptr ${coro.handle})`);
    B.line(`call void @${emitter.wasi ? "free" : "scr_rt_free"}(ptr ${frame})`);
    B.br(coro.suspendLabel);
    B.startBlock(coro.suspendLabel);
    B.line(`call void @llvm.coro.end(ptr ${coro.handle}, i1 false, token none)`);
    const ret = emitter.llType(fn.returnType);
    if (ret === "void") B.terminate(`ret void`);
    else if (ret === "double") B.terminate(`ret double ${f64Lit(0)}`);
    else if (ret === "i1") B.terminate(`ret i1 false`);
    else B.terminate(`ret ptr null`);
  }

  // Shared blocks have multiple source locations. Keep the location on
  // each incoming exception check instead of assigning one to the cleanup.
  B.debugLocation = null;
  // A throw site's shared release blocks (emitUnwind) release its values
  // newest first; the statement's ordinary end releases them oldest first,
  // and a function that ends there reaches the same return. LLVM would sink
  // the two paths' release calls into shared blocks one call at a time,
  // choosing each operand with a phi per value still to release: n values
  // become n²/2 phi nodes, which cost it minutes at a few hundred values.
  // Calls marked `nomerge` stay in their blocks.
  B.unmergedCalls = true;
  for (const release of emitter.unwindReleases) {
    B.startBlock(release.label);
    emitter.releaseTemps([release.value]);
    B.br(release.next);
  }
  B.unmergedCalls = false;
  if (emitter.unwindCleanups.size > 0) {
    // Fuse linear chains of single-predecessor cleanup blocks so entries
    // pushed together without an intermediate unwind target share one block.
    const byLabel = new Map<
      string,
      {
        label: string;
        entries: typeof fnScope;
        next: string | null;
        terminator: string | null;
        directUses: number;
      }
    >();
    const chainPreds = new Map<string, number>();
    for (const cleanup of emitter.unwindCleanups.values()) {
      byLabel.set(cleanup.label, cleanup);
      if (cleanup.next !== null) {
        chainPreds.set(cleanup.next, (chainPreds.get(cleanup.next) ?? 0) + 1);
      }
    }
    // Also count references from unwindReleaseChain tails.
    for (const rel of emitter.unwindReleases) {
      const target = byLabel.get(rel.next);
      if (target !== undefined) target.directUses++;
    }
    const canFuse = (label: string): boolean => {
      const target = byLabel.get(label);
      return target !== undefined && target.directUses === 0 && (chainPreds.get(label) ?? 0) === 1;
    };
    for (const cleanup of emitter.unwindCleanups.values()) {
      if (canFuse(cleanup.label)) continue;
      const entries = [...cleanup.entries];
      let next = cleanup.next;
      let terminator = cleanup.terminator;
      while (next !== null && canFuse(next)) {
        const succ = byLabel.get(next)!;
        entries.push(...succ.entries);
        next = succ.next;
        terminator = succ.terminator;
      }
      B.startBlock(cleanup.label);
      if (entries.length > 0) emitter.releaseScope(entries);
      if (next !== null) B.br(next);
      else B.terminate(terminator!);
    }
  }
  if (emitter.fnCleanups.size > 0) {
    // Release all entry-null-initialized plain top-level scope slots in LIFO
    // order (deduplicated by slot); slots not reached yet hold NULL.
    const seen = new Set<string>();
    const plainTopEntries: typeof fnScope = [];
    for (let i = fnScope.length - 1; i >= 0; i--) {
      const entry = fnScope[i]!;
      if (!emitter.isEntryNullPlainEntry(entry) || seen.has(entry.slot)) continue;
      seen.add(entry.slot);
      plainTopEntries.push(entry);
    }
    for (const cleanup of emitter.fnCleanups.values()) {
      B.startBlock(cleanup.label);
      if (plainTopEntries.length > 0) emitter.releaseScope(plainTopEntries);
      B.terminate(cleanup.terminator);
    }
  }

  if (emitter.usesLandingPads && emitter.currentUnwindAbi)
    B.entryAllocas.push(`${UNWIND_SLOT} = alloca { ptr, i32 }`);
  if (emitter.logArgSlots > 0) {
    B.entryAllocas.push(`%logargs = alloca [${emitter.logArgSlots} x %ScrLogArg]`);
  }
  const params = fn.params.map((p, index) =>
    p.byRef !== undefined
      ? `ptr %p_${mangleLocal(p.localId)}`
      : int32Abi?.params[index]
        ? `i32 %p_${mangleLocal(p.localId)}${INT32_ABI_SUFFIX}`
        : int32Abi?.uint64Params?.[index]
          ? `i64 %p_${mangleLocal(p.localId)}.u64`
          : `${emitter.llType(p.type)} %p_${mangleLocal(p.localId)}`,
  );
  // The i32 entry widens its i32 parameters once; the proof makes the
  // double exact, so readers of the incoming number see the same value.
  if (int32Abi)
    fn.params.forEach((p, index) => {
      if (!int32Abi.params[index]) return;
      const name = `%p_${mangleLocal(p.localId)}`;
      B.entryAllocas.push(`${name} = sitofp i32 ${name}${INT32_ABI_SUFFIX} to double`);
    });
  // Lifted functions receive their closure first (the callValue ABI).
  if (fn.captures !== undefined) params.unshift("ptr %sc_env");
  const ret = int32Abi?.result
    ? "i32"
    : int32Abi?.uint64Result
      ? "i64"
      : int32Abi?.recordUnion !== undefined
        ? int32Abi.recordUnion.llType
        : int32Abi?.union
          ? SCALAR_UNION_RESULT
          : emitter.llType(fn.returnType);
  let attrs = coro !== null ? "#1" : FN_ATTRS;
  // The shared indexed-read helper (lowerSafeIndexRead) is a dense bounds
  // test, a state test and a load behind cold runtime fallbacks, called
  // from every `a[i]` of one element type. Without the hint LLVM keeps the
  // hot instances out of line once they have many callers: every read pays
  // a call, and an integer index converts to a double and back across it.
  if (fn.name.startsWith("%arr.idxOr.")) attrs = `inlinehint ${attrs}`;
  // Interface dispatch is a few key tests and direct calls ahead of the
  // checked dynamic call. Keeping that fallback out of line leaves the
  // tests small enough to inline at each call site.
  if (fn.name.startsWith("%dyn.class.protocol.fallback.")) attrs = `noinline ${attrs}`;
  // A keyed record read's inherited-method miss path (record-inherited.ts)
  // stays out of line, so the hit path keeps its own small frame.
  else if (fn.name.startsWith("%rec.inherited.")) attrs = `noinline cold ${attrs}`;
  // A deferred group's run (lazy-initializers.ts) is called once, from
  // whichever guard fires first, and holds the loops that walk the group's
  // list. Inlined into a guard it would put those loops inside every loop
  // around a guarded read; out of line, a guard is a flag test and a call.
  else if (isLazyGroupRun(fn.name)) attrs = `noinline cold ${attrs}`;
  // The original body of a function versioned for int32 loop bounds runs
  // only for a bound that is not an int32 (parameter-versions.ts). It stays
  // out of line, and FALLBACK_PLACEMENT_ATTR lets the helper's partitioner
  // place it by its own name instead of beside the code it stands in for.
  else if (fn.name.includes(INT32_FALLBACK_SUFFIX))
    attrs = `noinline ${unoptimized ? "optnone " : ""}cold ${FALLBACK_PLACEMENT_ATTR} ${attrs}`;
  else if (fn.name.startsWith("%dyn.class.protocol.")) attrs = `inlinehint ${attrs}`;
  // A function versioned for its loop-bound parameters now holds only the
  // int32 test and the two calls (parameter-versions.ts). Left inlineable it
  // is inlined into its callers and takes its copy along, which compiles the
  // loops in frames they were not compiled in before. Kept out of line, the
  // copy inlines here instead, and the loops keep the frame and registers
  // the function had before the version existed.
  else if (versionedFunctions(emitter).has(fn.name)) attrs = `noinline ${attrs}`;
  if (fn.name.startsWith(RESULT_ENTRY_PREFIX)) attrs = `inlinehint ${attrs}`;
  if (unoptimized && attrs === FN_ATTRS) attrs = `noinline optnone ${attrs}`;
  const debug = emitter.debugScope === null ? "" : ` !dbg ${emitter.debugScope}`;
  const symbol = borrowed ? mangleBorrowedFunction(fn.name) : mangleFunction(fn.name);
  emitter.privateGlobalSlots.clear();
  // Landing pads (emitDirectCall) need the personality.
  const personality = emitter.usesLandingPads ? ` ${UNWIND_PERSONALITY}` : "";
  if (emitter.usesLandingPads) {
    emitter.declare(`declare i32 @__gcc_personality_v0(...)`);
    emitter.declare(UNWIND_RESUME_DECLARATION);
  }
  let body = `define internal ${ret} @${symbol}${int32Abi ? INT32_ABI_SUFFIX : ""}(${params.join(", ")}) ${attrs}${personality}${debug} { ; ${fn.name}\n${B.render()}\n}`;
  if (int32Abi) body += "\n" + emitter.emitInt32AbiWrapper(fn, symbol, int32Abi);
  if (emitter.keepExports && emitter.exportedFunctions.has(fn.name)) {
    let entry: (sym: string) => string;
    const extSym = /^[A-Za-z_][A-Za-z0-9_]*$/.test(fn.name) ? fn.name : `"${fn.name}"`;
    // A kept export lends its pointer arguments: its caller keeps its own
    // reference. A body that consumes a parameter (not in its borrowed set
    // in call-lifetimes.ts) releases it, so each wrapper first takes a
    // reference for exactly those; a borrowed parameter passes as it is.
    // `scalar` names the parameters a wrapper passes as machine integers.
    const lend = (scalar: (index: number) => boolean): { lines: string[]; block: string } => {
      const lines: string[] = [];
      if (emitter.wasmFreestanding) {
        lines.push(`  call void @__scriptc_wasm_ensure_init()`);
      }
      let block = "entry";
      fn.params.forEach((p, index) => {
        if (
          p.byRef !== undefined ||
          !isRefCounted(p.type) ||
          borrowed?.has(index) === true ||
          scalar(index)
        )
          return;
        if (emitter.llType(p.type) !== "ptr") return;
        lines.push(
          `  %a${index}.some = icmp ne ptr %a${index}, null`,
          `  br i1 %a${index}.some, label %a${index}.own, label %a${index}.lent`,
          `a${index}.own:`,
          `  call ptr ${retainSym(emitter.shapeHost, p.type)}(ptr %a${index})`,
          `  br label %a${index}.lent`,
          `a${index}.lent:`,
        );
        block = `a${index}.lent`;
      });
      return { lines, block };
    };
    const wasmExportAttr = (exportName: string): string =>
      emitter.wasmFreestanding ? ` "wasm-export-name"="${exportName.replaceAll('"', '\\"')}"` : "";
    // A freestanding wasm32 export has no host exception channel: an uncaught
    // exception escaping a top-level export must clear the pending exception
    // (so it never leaks or poisons subsequent calls into the instance) and
    // trap cleanly rather than silently returning 0/null/void.
    const wasmUncaughtCheck = emitter.wasmFreestanding && emitter.mayThrow.has(fn.name);
    if (wasmUncaughtCheck) emitter.declare(`declare void @scr_exc_clear()`);
    const wasmUncaughtTrap = (okLabel: string): string[] => [
      ...emitter.pendingTestLines("%exc.pend"),
      `  br i1 %exc.pend, label %exc.uncaught, label %${okLabel}`,
      `exc.uncaught:`,
      `  call void @scr_exc_clear() cold`,
      `  unreachable`,
      `${okLabel}:`,
    ];
    if (int32Abi?.recordUnion !== undefined) {
      // Exported boundaries keep the boxed `ptr` ABI by forwarding through the
      // boxed wrapper rather than exposing the internal register struct.
      const extRet = emitter.llType(fn.returnType);
      const extParams = fn.params.map(
        (p, index) => `${p.byRef !== undefined ? "ptr" : emitter.llType(p.type)} %a${index}`,
      );
      const extArgs = fn.params.map(
        (p, index) => `${p.byRef !== undefined ? "ptr" : emitter.llType(p.type)} %a${index}`,
      );
      const { lines } = lend(() => false);
      if (wasmUncaughtCheck) {
        lines.push(
          `  %r = call ${extRet} @${symbol}(${extArgs.join(", ")})`,
          ...wasmUncaughtTrap("exc.ok"),
          `  ret ${extRet} %r`,
        );
      } else {
        lines.push(
          `  %r = tail call ${extRet} @${symbol}(${extArgs.join(", ")})`,
          `  ret ${extRet} %r`,
        );
      }
      entry = (sym) =>
        `\ndefine ${extRet} @${sym}(${extParams.join(", ")}) ${FN_ATTRS}${wasmExportAttr(fn.name)} {\nentry:\n${lines.join("\n")}\n}`;
    } else {
      const extParams = fn.params.map((p, index) =>
        p.byRef !== undefined
          ? `ptr %a${index}`
          : int32Abi?.params[index]
            ? `i32 %a${index}`
            : int32Abi?.uint64Params?.[index]
              ? `i64 %a${index}`
              : `${emitter.llType(p.type)} %a${index}`,
      );
      const extArgs = fn.params.map((p, index) =>
        p.byRef !== undefined
          ? `ptr %a${index}`
          : int32Abi?.params[index]
            ? `i32 %a${index}`
            : int32Abi?.uint64Params?.[index]
              ? `i64 %a${index}`
              : `${emitter.llType(p.type)} %a${index}`,
      );
      const targetSym = `${symbol}${int32Abi ? INT32_ABI_SUFFIX : ""}`;
      const { lines, block } = lend(
        (index) => int32Abi?.params[index] === true || int32Abi?.uint64Params?.[index] === true,
      );
      // A kept export hands its caller an owned result. A body whose result
      // is borrowed from an argument (receivers.ts borrowedReturns) returns
      // +0, so the wrapper takes the caller's reference, as the owning
      // adapter does for program callers.
      if (ret === "void") {
        if (wasmUncaughtCheck) {
          lines.push(
            `  call void @${targetSym}(${extArgs.join(", ")})`,
            ...wasmUncaughtTrap("exc.ok"),
            `  ret void`,
          );
        } else {
          lines.push(`  tail call void @${targetSym}(${extArgs.join(", ")})`, `  ret void`);
        }
      } else if (emitter.borrowedReturns.has(fn.name) && isRefCounted(fn.returnType)) {
        const nullPred = wasmUncaughtCheck ? "exc.ok" : block;
        lines.push(
          `  %r = call ptr @${targetSym}(${extArgs.join(", ")})`,
          ...(wasmUncaughtCheck ? wasmUncaughtTrap("exc.ok") : []),
          `  %some = icmp ne ptr %r, null`,
          `  br i1 %some, label %own, label %done`,
          `own:`,
          `  %owned = call ptr ${retainSym(emitter.shapeHost, fn.returnType)}(ptr %r)`,
          `  br label %done`,
          `done:`,
          `  %v = phi ptr [ %owned, %own ], [ null, %${nullPred} ]`,
          `  ret ptr %v`,
        );
      } else if (wasmUncaughtCheck) {
        lines.push(
          `  %r = call ${ret} @${targetSym}(${extArgs.join(", ")})`,
          ...wasmUncaughtTrap("exc.ok"),
          `  ret ${ret} %r`,
        );
      } else {
        lines.push(
          `  %r = tail call ${ret} @${targetSym}(${extArgs.join(", ")})`,
          `  ret ${ret} %r`,
        );
      }
      entry = (sym) =>
        `\ndefine ${ret} @${sym}(${extParams.join(", ")}) ${FN_ATTRS}${wasmExportAttr(fn.name)} {\nentry:\n${lines.join("\n")}\n}`;
    }
    body += entry(extSym);
    // The loan name exists only on an object whose own lowering proved that
    // this function keeps and writes none of its column lists, so a binding
    // that lends them links against nothing else.
    if (emitter.columnLoans.has(fn.name)) body += entry(`"${fn.name}${COLUMN_LOAN_SUFFIX}"`);
    if (emitter.exportIntoFunctions.has(fn.name) && fn.returnType.kind === "record") {
      const shapeId = fn.returnType.shapeId;
      const shape = emitter.recordShape(shapeId);
      const struct = mangleRecordStruct(shapeId);
      const intoName = resultEntryName(fn.name);
      const intoBorrowed = emitter.callLifetimes.borrowed.get(intoName);
      const intoInt32Abi = emitter.int32Abis.get(intoName);
      const intoSymbol = intoBorrowed ? mangleBorrowedFunction(intoName) : mangleFunction(intoName);
      // Match the ordinary export's parameter ABI (`0..n-1`) and append the
      // caller's destination slot pointer last (`ptr %dst`). Call the i32
      // entry of `%into.<name>` when its parameter widths are compatible.
      const useIntoI32 =
        intoInt32Abi !== undefined &&
        fn.params.every(
          (_p, i) =>
            (!intoInt32Abi.params[i] || int32Abi?.params[i] === true) &&
            (intoInt32Abi.uint64Params?.[i] === true) === (int32Abi?.uint64Params?.[i] === true),
        );
      const intoTargetSym = `${intoSymbol}${useIntoI32 ? INT32_ABI_SUFFIX : ""}`;
      const intoExtParams = [
        ...fn.params.map((p, index) =>
          int32Abi?.params[index]
            ? `i32 %a${index}`
            : int32Abi?.uint64Params?.[index]
              ? `i64 %a${index}`
              : `${emitter.llType(p.type)} %a${index}`,
        ),
        "ptr %dst",
      ];
      const intoLines: string[] = [
        // Initialize the record header to immortal (-1) and its shape number
        // when tagged, matching the boxed record's layout.
        `  store ${emitter.sizeType} -1, ptr %dst`,
      ];
      const shapeNumber = emitter.nullableUnions.shapeNumber(shapeId);
      if (shapeNumber !== 0) {
        intoLines.push(
          `  %dst.shp = getelementptr inbounds %${struct}, ptr %dst, i64 0, i32 ${SHAPE_WORD_INDEX}`,
          `  store i32 ${shapeNumber}, ptr %dst.shp`,
        );
      }
      const fieldBase = emitter.nullableUnions.fieldBase(shapeId);
      const refFields: { index: number; type: IrType }[] = [];
      shape.fields.forEach((field, index) => {
        if (!isRefCounted(field.type) || emitter.inlineUnions.record(field.type)) return;
        refFields.push({ index: index + fieldBase, type: field.type });
      });
      const unwindRefs = refFields.length > 0 && emitter.mayThrow.has(intoName);
      if (unwindRefs) {
        for (const [i, f] of refFields.entries()) {
          intoLines.push(
            `  %dst.f${i} = getelementptr inbounds %${struct}, ptr %dst, i64 0, i32 ${f.index}`,
            `  store ptr null, ptr %dst.f${i}`,
          );
        }
      }
      const intoArgs: string[] = [];
      fn.params.forEach((p, index) => {
        const isI32 = int32Abi?.params[index] === true;
        const isU64 = int32Abi?.uint64Params?.[index] === true;
        if (!isI32 && !isU64 && isRefCounted(p.type) && intoBorrowed?.has(index) !== true) {
          if (emitter.llType(p.type) === "ptr") {
            intoLines.push(
              `  %a${index}.some = icmp ne ptr %a${index}, null`,
              `  br i1 %a${index}.some, label %a${index}.own, label %a${index}.lent`,
              `a${index}.own:`,
              `  call ptr ${retainSym(emitter.shapeHost, p.type)}(ptr %a${index})`,
              `  br label %a${index}.lent`,
              `a${index}.lent:`,
            );
          }
        }
        if (isI32) {
          if (useIntoI32 && intoInt32Abi?.params[index]) {
            intoArgs.push(`i32 %a${index}`);
          } else {
            intoLines.push(`  %a${index}.f = sitofp i32 %a${index} to double`);
            intoArgs.push(`double %a${index}.f`);
          }
        } else if (isU64) {
          intoArgs.push(`i64 %a${index}`);
        } else {
          intoArgs.push(`${emitter.llType(p.type)} %a${index}`);
        }
      });
      intoArgs.push("ptr %dst");
      if (!unwindRefs) {
        intoLines.push(`  tail call void @${intoTargetSym}(${intoArgs.join(", ")})`, `  ret void`);
      } else {
        intoLines.push(
          `  call void @${intoTargetSym}(${intoArgs.join(", ")})`,
          ...emitter.pendingTestLines("%pend"),
          `  br i1 %pend, label %unwind, label %ok`,
          `ok:`,
          `  ret void`,
          `unwind:`,
        );
        for (const [i, f] of refFields.entries()) {
          intoLines.push(
            `  %u${i} = load ptr, ptr %dst.f${i}`,
            `  call void ${releaseSym(emitter.shapeHost, f.type)}(ptr %u${i})`,
            `  store ptr null, ptr %dst.f${i}`,
          );
        }
        intoLines.push(`  ret void`);
      }
      body += `\ndefine void @"${fn.name}${EXPORT_INTO_SUFFIX}"(${intoExtParams.join(", ")}) ${FN_ATTRS} {\nentry:\n${intoLines.join("\n")}\n}`;
    }
    // An export that returns a program class hands its caller the instance
    // with its own reference; later exports borrow it (their wrappers call
    // the borrowed body). `<export>.retire` releases that one reference, so
    // the caller ends the instance it holds.
    const returned =
      fn.returnType.kind === "object" ? emitter.classMeta.get(fn.returnType.className) : undefined;
    if (returned !== undefined && returned.def.runtime !== true)
      body += `\ndefine void @"${fn.name}.retire"(ptr %instance) ${FN_ATTRS} {\nentry:\n  call void ${releaseSym(emitter.shapeHost, fn.returnType)}(ptr %instance)\n  ret void\n}`;
  }
  if (emitter.integerClones.members.has(fn.name)) {
    const cloneHost = emitter.integerCloneHost();
    body += "\n" + emitIntegerClone(fn, cloneHost, emitter.stackChecks?.has(fn.name) === true);
    if (emitter.integerClones.dispatched.has(fn.name))
      body +=
        "\n" +
        emitIntegerDispatcher(
          fn,
          cloneHost,
          `${symbol}${int32Abi ? INT32_ABI_SUFFIX : ""}`,
          int32Abi?.params ?? [],
          int32Abi?.result === true,
        );
  }
  if (!borrowed) return body;
  const slot = emitter.implSlotBorrowed(fn.name);
  const virtual =
    slot.size > 0 && slot.size !== borrowed.size
      ? "\n" + emitter.emitOwnedCallAdapter(fn, borrowed, slot)
      : "";
  return body + "\n" + emitter.emitOwnedCallAdapter(fn, borrowed) + virtual;
}

/** Per-generator-function machinery — the async scaffolding's lazy
 * sibling (async.ts's emitGenScaffolding): the same argument pack,
 * a fiber trampoline whose epilogue stores the COMPLETION value (or
 * consumes the GENRET sentinel, promoting the parked .return value), a
 * spawn wrapper that only ALLOCATES the suspended fiber, and the
 * never-started teardown that drops the packed (+1) arguments. */
export function emitGenScaffolding(emitter: LlEmitter): string[] {
  const out: string[] = [];
  for (const fn of emitter.mod.functions) {
    if (fn.generator === undefined) continue;
    const { definitions, pack, lifted, fieldTys, ret, tr, spawnParams, argPackLines } =
      emitter.emitArgPackAndTrampolinePrologue(fn);
    for (const line of definitions) out.push(line);
    emitter.declare(`declare zeroext i1 @scr_exc_genret_pending()`);
    emitter.declare(`declare void @scr_exc_clear()`);
    emitter.declare(`declare ptr @scr_gen_of_fiber(ptr)`);
    emitter.declare(`declare void @scr_gen_ret_to_out(ptr)`);
    emitter.declare(`declare ptr @scr_gen_new(ptr, ptr, ptr)`);
    emitter.needOom();
    const coroBody = emitter.coroLowered(fn);
    if (lifted && !coroBody) {
      emitter.declare(`declare void @scr_closure_release(ptr)`);
    }
    // Normal completion stores the (typed) return value; void completes
    // with the NONE slot — JS's undefined done-value. A GENRET unwind
    // consumes the sentinel and promotes the parked .return value; a
    // real exception stays pending (the consumer-side resume moves it).
    if (coroBody) {
      tr.push(`  ret void`, `}`, ``);
    } else {
      tr.push(
        `  %g = call ptr @scr_gen_of_fiber(ptr %self)`,
        ...emitter.pendingTestLines("%pend"),
        `  br i1 %pend, label %thrown, label %clean`,
        `clean:`,
      );
      switch (ret.kind) {
        case "void":
          tr.push(`  br label %done ; void body: the done value is undefined (NONE)`);
          break;
        case "f64":
          emitter.declare(`declare void @scr_gen_out_f64(ptr, double)`);
          tr.push(`  call void @scr_gen_out_f64(ptr %g, double %r)`, `  br label %done`);
          break;
        case "bool":
          emitter.declare(`declare void @scr_gen_out_bool(ptr, i1 zeroext)`);
          tr.push(`  call void @scr_gen_out_bool(ptr %g, i1 %r)`, `  br label %done`);
          break;
        default: {
          const v = vAdapters(emitter.shapeHost, ret);
          emitter.declare(`declare void @scr_gen_out_ref(ptr, ptr, ptr)`);
          tr.push(
            `  call void @scr_gen_out_ref(ptr %g, ptr %r, ptr ${v.release})`,
            `  br label %done`,
          );
        }
      }
      tr.push(
        `thrown:`,
        `  %genret = call zeroext i1 @scr_exc_genret_pending()`,
        `  br i1 %genret, label %promote, label %dropdummy`,
        `promote:`,
        `  call void @scr_exc_clear()`,
        `  call void @scr_gen_ret_to_out(ptr %g)`,
        `  br label %dropdummy`,
        `dropdummy:`,
      );
      if (ret.kind !== "void" && isRefCounted(ret)) {
        tr.push(
          `  call void ${releaseSym(emitter.shapeHost, ret)}(ptr %r) ; unwound: the never-read dummy`,
        );
      }
      tr.push(`  br label %done`, `done:`, `  ret void`, `}`, ``);
    }
    for (const line of tr) out.push(line);

    let settleAsync: string | null = null;
    if (fn.async) {
      emitter.declare(`declare ptr @scr_async_gen_new(ptr, ptr, ptr, ptr)`);
      const genT: IrType & { kind: "generator" } = {
        kind: "generator",
        async: true,
        yieldT: fn.generator.yieldT,
        retT: ret,
        nextT: fn.generator.nextT,
      };
      const resultT = fn.generator.resultType;
      const build = emitter.genResultThunkFor(genT, resultT);
      settleAsync = `${build}_async`;
      const settleKey = `ags:${typeKey(genT)}`;
      if (!emitter.resolveThunks.has(settleKey)) {
        emitter.resolveThunks.set(settleKey, settleAsync);
        const adapters = vAdapters(emitter.shapeHost, resultT);
        emitter.resolveThunkDefs.push(
          `define internal void @${settleAsync}(ptr %g, ptr %p) ${FN_ATTRS} {`,
          `entry:`,
          `  %r = call ptr @${build}(ptr %g)`,
          `  call void @scr_promise_fulfill_ref(ptr %p, ptr %r, ptr ${adapters.retain}, ptr ${adapters.release}, ptr ${traceArg(emitter.shapeHost, resultT)})`,
          `  ret void`,
          `}`,
          ``,
        );
      }
      emitter.declare(`declare void @scr_promise_fulfill_ref(ptr, ptr, ptr, ptr, ptr)`);
    }

    // The never-started teardown: drop the packed (+1) arguments.
    const dr: string[] = [
      `define internal void @${mangleGenDrop(fn.name)}(ptr %ap) ${FN_ATTRS} {`,
      `entry:`,
    ];
    fieldTys.forEach((ty, i) => {
      const pType = lifted && i === 0 ? null : fn.params[lifted ? i - 1 : i]!.type;
      const refcounted = pType === null || isRefCounted(pType);
      if (!refcounted) return;
      dr.push(
        `  %dp${i} = getelementptr inbounds %${pack}, ptr %ap, i64 0, i32 ${i}`,
        `  %dv${i} = load ptr, ptr %dp${i}`,
      );
      if (pType === null) {
        emitter.declare(`declare void @scr_closure_release(ptr)`);
        dr.push(`  call void @scr_closure_release(ptr %dv${i})`);
      } else {
        dr.push(`  call void ${releaseSym(emitter.shapeHost, pType)}(ptr %dv${i})`);
      }
    });
    dr.push(`  call void @free(ptr %ap)`, `  ret void`, `}`, ``);
    for (const line of dr) out.push(line);

    // An iterator helper's return() before its first next() closes the
    // source generator in its first argument slot.
    const closesSource = fn.generator.closesSource === true;
    if (fn.generator.tag !== undefined) emitter.declare(`declare void @scr_gen_set_tag(ptr, ptr)`);
    if (fn.generator.inheritsTag === true)
      emitter.declare(`declare void @scr_gen_copy_tag(ptr, ptr)`);
    if (closesSource) {
      const field = lifted ? 1 : 0;
      emitter.declare(`declare void @scr_gen_close(ptr)`);
      emitter.declare(`declare void @scr_gen_set_unstarted_return(ptr, ptr)`);
      out.push(
        `define internal void @${mangleGenSourceClose(fn.name)}(ptr %ap) ${FN_ATTRS} {`,
        `entry:`,
        `  %sp = getelementptr inbounds %${pack}, ptr %ap, i64 0, i32 ${field}`,
        `  %sv = load ptr, ptr %sp`,
        `  call void @scr_gen_close(ptr %sv)`,
        `  ret void`,
        `}`,
        ``,
      );
    }

    // Spawn wrapper: pack the args (+1 moves in), allocate the
    // SUSPENDED fiber — nothing runs until the first .next().
    if (lifted) {
      emitter.declare(`declare ptr @scr_closure_retain_v(ptr)`);
    }
    const sp: string[] = [
      `define internal ptr @${mangleGenSpawn(fn.name)}(${spawnParams.join(", ")}) ${FN_ATTRS} { ; gen spawn ${fn.name}`,
      `entry:`,
      ...argPackLines,
    ];
    if (fn.generator.bindAtCall === true) emitter.declare(`declare void @scr_gen_bind(ptr)`);
    // A generator body that reads `this` runs after the call returned: the
    // spawn records the call's receiver for it (RuntimeFeatures.genReceiver).
    const capturesReceiver = emitter.runtimeFeatures.genReceiver;
    if (capturesReceiver) emitter.declare(`declare void @scr_gen_capture_receiver(ptr)`);
    const genNew = coroBody && !emitter.wasi ? "scr_gen_new_stackless" : "scr_gen_new";
    if (genNew !== "scr_gen_new") emitter.declare(`declare ptr @${genNew}(ptr, ptr, ptr)`);
    const asyncGenNew =
      coroBody && !emitter.wasi ? "scr_async_gen_new_stackless" : "scr_async_gen_new";
    if (settleAsync !== null && asyncGenNew !== "scr_async_gen_new")
      emitter.declare(`declare ptr @${asyncGenNew}(ptr, ptr, ptr, ptr)`);
    sp.push(
      settleAsync === null
        ? `  %gg = call ptr @${genNew}(ptr @${mangleTrampoline(fn.name)}, ptr %ap, ptr @${mangleGenDrop(fn.name)})`
        : `  %gg = call ptr @${asyncGenNew}(ptr @${mangleTrampoline(fn.name)}, ptr %ap, ptr @${mangleGenDrop(fn.name)}, ptr @${settleAsync})`,
      ...(capturesReceiver ? [`  call void @scr_gen_capture_receiver(ptr %gg)`] : []),
      ...(fn.generator.tag !== undefined
        ? [`  call void @scr_gen_set_tag(ptr %gg, ptr ${emitter.cstr(fn.generator.tag)})`]
        : []),
      ...(fn.generator.inheritsTag === true
        ? [`  call void @scr_gen_copy_tag(ptr %gg, ptr %a${lifted ? 1 : 0})`]
        : []),
      ...(closesSource
        ? [
            `  call void @scr_gen_set_unstarted_return(ptr %gg, ptr @${mangleGenSourceClose(fn.name)})`,
          ]
        : []),
      // fn.generator.bindAtCall: run the parameter prologue (destructuring,
      // defaults, their throws) inside the call, as
      // FunctionDeclarationInstantiation does, and stop at the barrier. A
      // bind failure stays pending, so the caller's check unwinds and
      // releases the generator just allocated.
      ...(fn.generator.bindAtCall === true ? [`  call void @scr_gen_bind(ptr %gg)`] : []),
      `  ret ptr %gg`,
      `}`,
      ``,
    );
    for (const line of sp) out.push(line);
  }
  return out;
}

/** Per-async-function machinery — async.ts's scaffolding, .ll
 * flavored: an argument-pack struct type, a fiber trampoline (unpacks,
 * frees the pack, runs the ordinary compiled body, settles the
 * promise — fulfilling on clean return, leaving a pending exception
 * for the runtime to reject with), and a spawn wrapper call sites and
 * closures enter through (packs the args +1, scr_async_spawn runs the
 * fiber eagerly to its first suspension and returns the promise). */
export function emitAsyncScaffolding(emitter: LlEmitter): string[] {
  const out: string[] = [];
  const fiberless = emitter.fiberlessAsyncFunctions();
  for (const fn of emitter.mod.functions) {
    if (fn.async !== true || fn.generator !== undefined) continue;
    if (fiberless.has(fn.name) && emitter.awaitCallees.has(fn.name)) {
      for (const line of emitter.emitAsyncAwaitCall(fn, null)) out.push(line);
    }
    if (fiberless.has(fn.name) && emitter.adoptCallees.has(fn.name)) {
      for (const line of emitter.emitAsyncAwaitCall(fn, null, true)) out.push(line);
    }
    if (emitter.inlineAwaitCallees.has(fn.name)) {
      for (const line of emitter.emitAsyncInlineAwaitCall(fn)) out.push(line);
    }
    if (fiberless.has(fn.name)) {
      const fieldTys = [
        ...(fn.captures !== undefined ? ["ptr"] : []),
        ...fn.params.map((p) => emitter.llType(p.type)),
      ];
      const params = fieldTys.map((ty, i) => `${ty} %a${i}`);
      for (const line of emitter.emitFiberlessAsyncSpawn(fn, params)) out.push(line);
      continue;
    }
    const { definitions, ret, tr, spawnParams, argPackLines } =
      emitter.emitArgPackAndTrampolinePrologue(fn);
    for (const line of definitions) out.push(line);
    if (emitter.awaitCallees.has(fn.name)) {
      for (const line of emitter.emitAsyncAwaitCall(fn, argPackLines)) out.push(line);
    }
    if (emitter.adoptCallees.has(fn.name)) {
      for (const line of emitter.emitAsyncAwaitCall(fn, argPackLines, true)) out.push(line);
    }
    const stackless = emitter.stacklessAsync.has(fn.name);
    if (stackless && emitter.directAwaitCallees.has(fn.name)) {
      // A coroutine's direct await: the same prefix, with the promise kept
      // inside the returned fiber record.
      emitter.declare(`declare ptr @scr_async_spawn_direct(ptr, ptr)`);
      out.push(
        `define internal ptr @${mangleAsyncDirectSpawn(fn.name)}(${spawnParams.join(", ")}) ${FN_ATTRS} { ; direct spawn ${fn.name}`,
        `entry:`,
        ...argPackLines,
        `  %f = call ptr @scr_async_spawn_direct(ptr @${mangleTrampoline(fn.name)}, ptr %ap)`,
        `  ret ptr %f`,
        `}`,
        ``,
      );
    }
    const spawn = stackless ? "scr_async_spawn_stackless" : "scr_async_spawn";
    emitter.declare(`declare ptr @scr_fiber_promise(ptr)`);
    emitter.declare(`declare ptr @${spawn}(ptr, ptr)`);
    emitter.needOom();
    if (emitter.wasi || stackless) {
      // The coroutine body settles its own promise and owns the retained
      // lifted environment until final suspension. Its initial call
      // returns here at the first suspend (or final suspend).
      tr.push(`  ret void`, `}`, ``);
    } else {
      if (fn.captures !== undefined) {
        emitter.declare(`declare void @scr_closure_release(ptr)`);
      }
      tr.push(
        ...emitter.pendingTestLines("%pend"),
        `  br i1 %pend, label %thrown, label %clean`,
        `clean:`,
        `  %pr = call ptr @scr_fiber_promise(ptr %self)`,
      );
      for (const line of emitter.asyncFulfillLines(ret, "%pr")) tr.push(line);
      tr.push(`  ret void`, `thrown:`);
      if (ret.kind !== "void" && isRefCounted(ret)) {
        // An escaping throw means %r is the never-read dummy (NULL).
        tr.push(`  call void ${releaseSym(emitter.shapeHost, ret)}(ptr %r)`);
      }
      tr.push(`  ret void`, `}`, ``);
    }
    for (const line of tr) out.push(line);

    // Spawn wrapper: pack the args (+1 moves in), spawn the fiber.
    const cache = fn.asyncCacheGlobal !== undefined ? mangleGlobal(fn.asyncCacheGlobal) : null;
    const cycleCache =
      fn.asyncCycleCacheGlobal !== undefined ? mangleGlobal(fn.asyncCycleCacheGlobal) : null;
    if (cache !== null || cycleCache !== null) {
      emitter.declare(`declare ptr @scr_promise_retain_v(ptr)`);
      emitter.declare(`declare void @scr_promise_release(ptr)`);
    }
    if (cache !== null) {
      emitter.declare(`declare void @scr_promise_mark_handled(ptr)`);
    }
    if (fn.captures !== undefined) {
      emitter.declare(`declare ptr @scr_closure_retain_v(ptr)`);
    }
    const sp: string[] = [
      `define internal ptr @${mangleAsyncSpawn(fn.name)}(${spawnParams.join(", ")}) ${FN_ATTRS} { ; spawn ${fn.name}`,
      `entry:`,
      ...(cache !== null
        ? [
            `  %cached = load ptr, ptr @${cache}`,
            `  %cache_hit = icmp ne ptr %cached, null`,
            `  br i1 %cache_hit, label %cached_return, label %cache_miss`,
            `cached_return:`,
            `  %cached_owned = call ptr @scr_promise_retain_v(ptr %cached)`,
            `  ret ptr %cached_owned`,
            `cache_miss:`,
          ]
        : []),
      ...argPackLines,
    ];
    sp.push(
      `  %p = call ptr @${spawn}(ptr @${mangleTrampoline(fn.name)}, ptr %ap)`,
      ...(cache !== null
        ? [
            // The module loader owns this evaluation promise
            // immediately. A later sibling can throw before the
            // aggregate dependency wait is built, but this rejection
            // must never become an unrelated unhandled rejection.
            `  call void @scr_promise_mark_handled(ptr %p)`,
          ]
        : []),
      ...(cache !== null
        ? [
            `  %cache_owned = call ptr @scr_promise_retain_v(ptr %p)`,
            // The eager spawn may have re-entered this guarded module
            // through an admitted async cycle and installed a temporary
            // cache entry. Drop that owned slot before replacing it
            // with the outer evaluation promise.
            `  %replaced_cache = load ptr, ptr @${cache}`,
            `  call void @scr_promise_release(ptr %replaced_cache)`,
            `  store ptr %cache_owned, ptr @${cache}`,
          ]
        : []),
      ...(cycleCache !== null
        ? [
            // Eager recursive spawns publish from the inside out. The
            // runtime-requested outermost member writes last and is the
            // SCC's actual evaluation root.
            `  %cycle_cache_owned = call ptr @scr_promise_retain_v(ptr %p)`,
            `  %replaced_cycle_cache = load ptr, ptr @${cycleCache}`,
            `  call void @scr_promise_release(ptr %replaced_cycle_cache)`,
            `  store ptr %cycle_cache_owned, ptr @${cycleCache}`,
          ]
        : []),
      `  ret ptr %p`,
      `}`,
      ``,
    );
    for (const line of sp) out.push(line);
  }
  for (const line of emitter.emitGenScaffolding()) out.push(line);
  return out;
}

/** The await-call entry of an async function (`sc_aw_*`): one direct
 * `await f(...)` as a call returning the awaited value, so the call site
 * needs no promise of its own. A fiberless body runs on the caller's
 * stack as in its spawn wrapper; a clean result then takes the await's
 * one microtask turn (scr_await_hop) and is returned without ever
 * materializing the promise, which nothing else could observe. A throw
 * builds the rejected promise exactly as the spawn wrapper would and
 * awaits it, so the rejection reaches the awaiter on the same turn. Other
 * bodies pack their arguments as the spawn wrapper does and enter
 * scr_async_spawn_await_*, which parks the caller on the promise as soon
 * as the body first suspends. The adopting entry (`sc_ad_*`, for
 * `return f(...)` in an async function) adds the turn of the then job
 * that adopts the returned promise, before the await proper. */
export function emitAsyncAwaitCall(
  emitter: LlEmitter,
  fn: IrFunction,
  argPackLines: string[] | null,
  adopt: boolean,
): string[] {
  const ret = fn.returnType;
  const retTy = emitter.llType(ret);
  const params = fn.params.map((p, i) => `${emitter.llType(p.type)} %a${i}`);
  const awaitLine = (dest: string, promise: string): string => {
    switch (ret.kind) {
      case "void":
        emitter.declare(`declare void @scr_await_void(ptr)`);
        return `  call void @scr_await_void(ptr ${promise})`;
      case "f64":
        emitter.declare(`declare double @scr_await_f64(ptr)`);
        return `  ${dest} = call double @scr_await_f64(ptr ${promise})`;
      case "bool":
        emitter.declare(`declare zeroext i1 @scr_await_bool(ptr)`);
        return `  ${dest} = call zeroext i1 @scr_await_bool(ptr ${promise})`;
      case "string":
        emitter.declare(`declare ptr @scr_await_str(ptr)`);
        return `  ${dest} = call ptr @scr_await_str(ptr ${promise})`;
      default:
        emitter.declare(`declare ptr @scr_await_ref(ptr)`);
        return `  ${dest} = call ptr @scr_await_ref(ptr ${promise})`;
    }
  };
  const retLine = (v: string): string => (retTy === "void" ? `  ret void` : `  ret ${retTy} ${v}`);
  const head = adopt
    ? `define internal ${retTy} @${mangleAsyncAdoptCall(fn.name)}(${params.join(", ")}) ${FN_ATTRS} { ; adopt ${fn.name}`
    : `define internal ${retTy} @${mangleAsyncAwaitCall(fn.name)}(${params.join(", ")}) ${FN_ATTRS} { ; await ${fn.name}`;
  const args = params.join(", ");
  if (adopt && argPackLines !== null) {
    // A body that may suspend settles later than the adoption's then job
    // runs: materialize its promise, take that turn, then await it.
    emitter.declare(`declare void @scr_await_hop()`);
    emitter.declare(`declare void @scr_promise_release(ptr)`);
    return [
      head,
      `entry:`,
      `  %p = call ptr @${mangleAsyncSpawn(fn.name)}(${args})`,
      `  call void @scr_await_hop()`,
      awaitLine("%v", "%p"),
      `  call void @scr_promise_release(ptr %p)`,
      retLine("%v"),
      `}`,
      ``,
    ];
  }
  if (argPackLines !== null && emitter.stacklessAsync.has(fn.name)) {
    // A stackless body's eager prefix already runs on the awaiter's
    // stack, which then awaits the promise like the two separate steps.
    emitter.declare(`declare void @scr_promise_release(ptr)`);
    return [
      head,
      `entry:`,
      `  %p = call ptr @${mangleAsyncSpawn(fn.name)}(${args})`,
      awaitLine("%v", "%p"),
      `  call void @scr_promise_release(ptr %p)`,
      retLine("%v"),
      `}`,
      ``,
    ];
  }
  if (argPackLines !== null) {
    const kind =
      ret.kind === "void"
        ? "void"
        : ret.kind === "f64"
          ? "f64"
          : ret.kind === "bool"
            ? "bool"
            : ret.kind === "string"
              ? "str"
              : "ref";
    const cret = kind === "bool" ? "zeroext i1" : retTy;
    emitter.declare(`declare ${cret} @scr_async_spawn_await_${kind}(ptr, ptr)`);
    emitter.needOom();
    const call = `call ${cret} @scr_async_spawn_await_${kind}(ptr @${mangleTrampoline(fn.name)}, ptr %ap)`;
    return [
      head,
      `entry:`,
      ...argPackLines,
      kind === "void" ? `  ${call}` : `  %v = ${call}`,
      retLine("%v"),
      `}`,
      ``,
    ];
  }
  const framed = emitter.fiberlessFrames;
  if (framed) {
    emitter.declare(`declare void @scr_async_inline_enter(ptr)`);
    emitter.declare(`declare void @scr_async_inline_exit(ptr)`);
  }
  emitter.declare(`declare void @scr_await_hop()`);
  emitter.declare(`declare ptr @scr_promise_new()`);
  emitter.declare(`declare void @scr_promise_reject_pending(ptr)`);
  emitter.declare(`declare void @scr_promise_release(ptr)`);
  const bodyCall = `call ${retTy} @${mangleFunction(fn.name)}(${args})`;
  const out = [
    head,
    `entry:`,
    ...(framed
      ? [`  %frame = alloca { ptr, ptr }`, `  call void @scr_async_inline_enter(ptr %frame)`]
      : []),
    retTy === "void" ? `  ${bodyCall}` : `  %r = ${bodyCall}`,
    ...emitter.pendingTestLines("%pend"),
    ...(framed ? [`  call void @scr_async_inline_exit(ptr %frame)`] : []),
    // Adopting: the then job's turn comes before the settled promise's
    // own reaction, whichever way the body completed.
    ...(adopt ? [`  call void @scr_await_hop()`] : []),
    `  br i1 %pend, label %thrown, label %clean`,
    `clean:`,
    `  call void @scr_await_hop()`,
    retLine("%r"),
    `thrown:`,
  ];
  if (ret.kind !== "void" && isRefCounted(ret)) {
    // An escaping throw means %r is the never-read dummy (NULL).
    out.push(`  call void ${releaseSym(emitter.shapeHost, ret)}(ptr %r)`);
  }
  out.push(
    `  %p = call ptr @scr_promise_new()`,
    `  call void @scr_promise_reject_pending(ptr %p)`,
    awaitLine("%v", "%p"),
    `  call void @scr_promise_release(ptr %p)`,
    retLine("%v"),
    `}`,
    ``,
  );
  return out;
}

/** Move a clean async return value into the current fiber's promise. */
export function emitWasiFulfill(emitter: LlEmitter, v: LlValue | null): void {
  const coro = emitter.currentCoro;
  if (coro === null)
    throw new InternalCompilerError("llvm emitter bug: wasm fulfillment outside async body");
  const ret = emitter.currentReturnType;
  if (coro.kind === "generator") {
    emitter.declare(`declare ptr @scr_gen_of_fiber(ptr)`);
    const gen = emitter.B.tmp();
    emitter.B.line(`${gen} = call ptr @scr_gen_of_fiber(ptr ${coro.self})`);
    switch (ret.kind) {
      case "void":
        return;
      case "f64":
        emitter.declare(`declare void @scr_gen_out_f64(ptr, double)`);
        emitter.B.line(`call void @scr_gen_out_f64(ptr ${gen}, double ${v!.name})`);
        return;
      case "bool":
        emitter.declare(`declare void @scr_gen_out_bool(ptr, i1 zeroext)`);
        emitter.B.line(`call void @scr_gen_out_bool(ptr ${gen}, i1 ${v!.name})`);
        return;
      default:
        emitter.declare(`declare void @scr_gen_out_ref(ptr, ptr, ptr)`);
        emitter.B.line(
          `call void @scr_gen_out_ref(ptr ${gen}, ptr ${v!.name}, ptr ${vAdapters(emitter.shapeHost, ret).release})`,
        );
        return;
    }
  }
  emitter.declare(`declare ptr @scr_fiber_promise(ptr)`);
  const pr = emitter.B.tmp();
  emitter.B.line(`${pr} = call ptr @scr_fiber_promise(ptr ${coro.self})`);
  switch (ret.kind) {
    case "void":
      emitter.declare(`declare void @scr_promise_fulfill_void(ptr)`);
      emitter.B.line(`call void @scr_promise_fulfill_void(ptr ${pr})`);
      break;
    case "f64":
      emitter.declare(`declare void @scr_promise_fulfill_f64(ptr, double)`);
      emitter.B.line(`call void @scr_promise_fulfill_f64(ptr ${pr}, double ${v!.name})`);
      break;
    case "bool":
      emitter.declare(`declare void @scr_promise_fulfill_bool(ptr, i1 zeroext)`);
      emitter.B.line(`call void @scr_promise_fulfill_bool(ptr ${pr}, i1 ${v!.name})`);
      break;
    case "string":
      emitter.declare(`declare void @scr_promise_fulfill_str(ptr, ptr)`);
      emitter.B.line(`call void @scr_promise_fulfill_str(ptr ${pr}, ptr ${v!.name}) ; moves in`);
      break;
    case "dyn":
      emitter.declare(`declare void @scr_promise_resolve_dyn(ptr, ptr)`);
      emitter.B.line(`call void @scr_promise_resolve_dyn(ptr ${pr}, ptr ${v!.name}) ; moves in`);
      break;
    default: {
      const rc = vAdapters(emitter.shapeHost, ret);
      emitter.declare(`declare void @scr_promise_fulfill_ref(ptr, ptr, ptr, ptr, ptr)`);
      emitter.B.line(
        `call void @scr_promise_fulfill_ref(ptr ${pr}, ptr ${v!.name}, ptr ${rc.retain}, ptr ${rc.release}, ptr ${traceArg(emitter.shapeHost, ret)})`,
      );
    }
  }
}

/** The argument-pack ABI and trampoline prefix shared by async functions
 * and generators. Their promise/generator completion and spawn tails stay
 * with the callers below. */
export function emitArgPackAndTrampolinePrologue(
  emitter: LlEmitter,
  fn: IrFunction,
): LlArgPackAndTrampolinePrologue {
  const pack = mangleArgPack(fn.name);
  const lifted = fn.captures !== undefined;
  const fieldTys = [...(lifted ? ["ptr"] : []), ...fn.params.map((p) => emitter.llType(p.type))];
  const definitions = [`%${pack} = type { ${fieldTys.join(", ") || "i8"} } ; ${fn.name} args`];
  const sizeOf = `ptrtoint (ptr getelementptr (%${pack}, ptr null, i32 1) to ${emitter.sizeType})`;

  // Async argument packs live from the spawn to the trampoline's first
  // instructions, so they take the runtime's small-block allocator.
  // Generator packs keep malloc: the runtime frees never-started ones.
  const smallPack = fn.generator === undefined;
  const packAlloc = smallPack ? "scr_rt_calloc" : "malloc";
  const packFree = smallPack ? "scr_rt_free" : "free";
  emitter.declare(`declare void @${packFree}(ptr)`);
  emitter.declare(`declare ptr @${packAlloc}(${emitter.sizeType})`);

  const tr: string[] = [
    `define internal void @${mangleTrampoline(fn.name)}(ptr %self, ptr %ap) ${FN_ATTRS} {`,
    `entry:`,
  ];
  const loads: string[] = [];
  fieldTys.forEach((ty, i) => {
    tr.push(
      `  %fp${i} = getelementptr inbounds %${pack}, ptr %ap, i64 0, i32 ${i}`,
      `  %a${i} = load ${ty}, ptr %fp${i}`,
    );
    loads.push(`${ty} %a${i}`);
  });
  tr.push(`  call void @${packFree}(ptr %ap)`);
  const ret = fn.returnType;
  const retTy = emitter.llType(ret);
  const bodyCall = `call ${retTy} @${mangleFunction(fn.name)}(${loads.join(", ")})`;
  tr.push(retTy === "void" ? `  ${bodyCall}` : `  %r = ${bodyCall}`);
  if (lifted && !emitter.coroLowered(fn)) {
    tr.push(`  call void @scr_closure_release(ptr %a0)`);
  }

  const spawnParams = fieldTys.map((ty, i) => `${ty} %a${i}`);
  const argPackLines = [
    `  %ap = call ptr @${packAlloc}(${emitter.sizeType} ${sizeOf})`,
    `  %isnull = icmp eq ptr %ap, null`,
    `  br i1 %isnull, label %oom, label %ok`,
    `oom:`,
    `  call void @sc_oom()`,
    `  unreachable`,
    `ok:`,
  ];
  if (lifted) {
    // scr_closure_retain is a header static inline — the `_v` twin is
    // the exported symbol.
    argPackLines.push(`  %env = call ptr @scr_closure_retain_v(ptr %a0)`);
  }
  fieldTys.forEach((ty, i) => {
    const src = lifted && i === 0 ? "%env" : `%a${i}`;
    argPackLines.push(
      `  %sp${i} = getelementptr inbounds %${pack}, ptr %ap, i64 0, i32 ${i}`,
      `  store ${ty} ${src}, ptr %sp${i}`,
    );
  });
  return { definitions, pack, lifted, fieldTys, ret, tr, spawnParams, argPackLines };
}

/** The module functions whose bodies may park their execution context:
 * their emitted text mentions a suspension entry point (SUSPENDS), or
 * they mention such a function (transitively). Null where async bodies
 * must keep fibers regardless: wasm32 (its coroutine lowering owns async
 * bodies), worker programs, and programs that use node:test subtests,
 * whose `t.test()` awaits on the CURRENT fiber even from synchronous
 * code. */
export function parkingFunctions(emitter: LlEmitter): Set<string> | null {
  if (emitter.wasi || emitter.mod.workers === true) return null;
  const testSub = (text: string): boolean =>
    text.includes("@scr_test_sub") && /@scr_test_sub\b/.test(text);
  for (const decl of emitter.decls) if (testSub(decl)) return null;
  for (const text of emitter.fnDefText.values()) if (testSub(text)) return null;
  // Reverse mention edges, then propagate "may park" to every mentioner.
  const mentionedBy = new Map<string, Set<string>>();
  const parks = new Set<string>();
  const work: string[] = [];

  let caller = "";
  const collectMention = (callee: string): boolean => {
    if (callee === caller) return false;
    let callers = mentionedBy.get(callee);
    if (callers === undefined) mentionedBy.set(callee, (callers = new Set()));
    callers.add(caller);
    return false;
  };
  for (const [name, text] of emitter.fnDefText) {
    if (mentionsSuspension(text)) {
      parks.add(name);
      work.push(name);
    }
    caller = name;
    emitter.someMentionedFunction(text, collectMention);
  }
  while (work.length > 0) {
    const callers = mentionedBy.get(work.pop()!);
    if (callers === undefined) continue;
    for (const caller of callers) {
      if (parks.has(caller)) continue;
      parks.add(caller);
      work.push(caller);
    }
  }
  return parks;
}

/** Async functions whose calls can skip the fiber (scr_async_inline_*).
 * A body qualifies only when nothing it runs can park its execution
 * context: its emitted text, and the text of every module function it
 * mentions (transitively), contains no suspension entry point. Such a
 * body always completes before the call returns, which is exactly the
 * behavior of a fiber that never suspends. Excluded conservatively:
 * wasm32 (its coroutine lowering owns async bodies), module-evaluation
 * bodies (their promise caches), and every program that uses node:test
 * subtests — `t.test()` runs a subtest inline and awaits it on the CURRENT
 * fiber even from synchronous code. A `dyn` result qualifies: its
 * resolution settles the promise or leaves it to a reaction on the promise
 * the result holds, and parks nothing (scr_promise_resolve_dyn). Worker
 * programs keep fibers too: their fiber epilogue owns context
 * termination (a stopping worker rejects and observes the promise), which
 * the fiberless wrapper does not reproduce. A missed suspension still
 * cannot reorder execution undetected: the runtime traps when a context parks while a
 * fiberless body is on its stack. */
export function fiberlessAsyncFunctions(emitter: LlEmitter): Set<string> {
  const parks = emitter.parkingFunctions();
  const eligible = parks === null ? new Set<string>() : emitter.neverParkingAsync(parks);
  for (const name of emitter.inlineAwaitCallees)
    if (!eligible.has(name))
      throw new InternalCompilerError(`llvm emitter bug: inline await of suspending ${name}`);
  return eligible;
}
