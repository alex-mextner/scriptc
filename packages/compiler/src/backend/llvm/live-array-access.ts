/* Direct single-element and length access on `dynCheck(d, array<T>)` receivers.
 *
 * When a dynamic or interface-typed value holds a native array capsule (or a
 * plain dynamic array for `dyn` elements), indexing `iface.items[i]` or
 * reading `iface.items.length` does not need to materialize and copy every
 * element of the array just to inspect one slot. Exact-type capsules unbox
 * directly to their native `%ScrArr*`; covariant live array capsules consult
 * `scr_dyn_live_array_get` / `scr_dyn_live_array_len` for the single requested
 * index and run `dynCheck` on that element alone; everything else falls back
 * to the full `dynCheck` helper so type errors and edge cases stay identical. */
import { InternalCompilerError } from "../../errors.js";
import {
  isRefCounted,
  isUnitType,
  typeEquals,
  typeKey,
  type IrExpr,
  type IrType,
} from "../../ir/ir.js";
import type { ExprOf, LlValue, LlvmEmitterContext } from "./expr-context.js";
import { loadArrCount, sizeToDouble } from "./common.js";
import { elemAccess } from "./shapes.js";
import { emitDenseArrayRead, runtimeAccess } from "./dense-array-access.js";
import type { LocalArrayRead } from "./local-array-reads.js";

/** Emit a `%ScrDynPath` for element index `idxDouble` on the current stack frame. */
function emitElementPath(host: LlvmEmitterContext, idxDouble: string): string {
  const B = host.B;
  const pathSlot = B.slot();
  B.entryAllocas.push(`${pathSlot} = alloca %ScrDynPath`);
  const pp = B.tmp();
  const kp = B.tmp();
  const ip = B.tmp();
  const idxInt = B.tmp();
  B.line(`${pp} = getelementptr inbounds %ScrDynPath, ptr ${pathSlot}, i32 0, i32 0`);
  B.line(`store ptr null, ptr ${pp}`);
  B.line(`${kp} = getelementptr inbounds %ScrDynPath, ptr ${pathSlot}, i32 0, i32 1`);
  B.line(`store ptr null, ptr ${kp}`);
  B.line(`${ip} = getelementptr inbounds %ScrDynPath, ptr ${pathSlot}, i32 0, i32 2`);
  B.line(`${idxInt} = fptosi double ${idxDouble} to ${host.sizeType}`);
  B.line(`store ${host.sizeType} ${idxInt}, ptr ${ip}`);
  return pathSlot;
}

/** Check a single `+1` `ScrDyn*` element against `elem`, releasing `elemDyn`
 * regardless of whether the conversion succeeds or throws. */
function checkSingleElement(
  host: LlvmEmitterContext,
  elemDyn: string,
  elem: IrType,
  idxDouble: string,
): string {
  const B = host.B;
  if (elem.kind === "dyn") return elemDyn;
  const pathSlot = emitElementPath(host, idxDouble);
  const checkFn = host.dyn.dynCheckHelper(elem);
  const ty = host.llType(elem);
  const checked = B.tmp();
  B.line(
    `${checked} = call ${elem.kind === "bool" ? "zeroext " : ""}${ty} @${checkFn}(ptr ${elemDyn}, ptr ${pathSlot})`,
  );
  host.declare(`declare void @scr_dyn_release(ptr)`);
  B.line(`call void @scr_dyn_release(ptr ${elemDyn})`);
  host.emitPendingCheck(undefined, false, undefined, () => {
    for (const line of host.pendingBailReleaseLines(elem, checked)) B.line(line.trimStart());
  });
  return checked;
}

interface PreparedDynArray {
  d: LlValue;
  arrSlot: string;
  modeSlot: string;
  allowDynArr: boolean;
}

/** Inspect `dynCheck.value` before evaluating `indexExpr` so non-arrays fail
 * `dynCheck` before the index runs, while exact capsules unbox in O(1) and
 * covariant live array capsules defer to single-element lookup. */
function prepareDynArray(
  host: LlvmEmitterContext,
  dynCheck: ExprOf<"dynCheck">,
  arrType: IrType & { kind: "array" },
  allowDynArr: boolean,
): PreparedDynArray {
  const B = host.B;
  const d = host.emitExpr(dynCheck.value);
  const arrSlot = B.slot();
  const modeSlot = B.slot();
  B.entryAllocas.push(`${arrSlot} = alloca ptr`);
  B.entryAllocas.push(`${modeSlot} = alloca i8`);
  B.line(`store ptr null, ptr ${arrSlot}`);
  host.ownSlot(arrSlot, arrType);

  const key = typeKey(arrType);
  const keyPtr = host.cstr(key);
  const keyLen = Buffer.byteLength(key, "utf8");
  host.declare(`declare zeroext i1 @scr_dyn_typed_ref_is(ptr, ptr, ${host.sizeType})`);
  host.declare(`declare ptr @scr_dyn_typed_ref_unbox(ptr)`);
  host.declare(`declare zeroext i1 @scr_dyn_is_live_array(ptr, i1 zeroext)`);

  const isExact = B.tmp();
  B.line(
    `${isExact} = call zeroext i1 @scr_dyn_typed_ref_is(ptr ${d.name}, ptr ${keyPtr}, ${host.sizeType} ${keyLen})`,
  );
  const lExact = B.newLabel("dla.exact");
  const lCheckLive = B.newLabel("dla.chk");
  const lLive = B.newLabel("dla.live");
  const lSlow = B.newLabel("dla.slow");
  const lReady = B.newLabel("dla.ready");
  B.condBr(isExact, lExact, lCheckLive);

  B.startBlock(lExact);
  const unboxed = B.tmp();
  B.line(`${unboxed} = call ptr @scr_dyn_typed_ref_unbox(ptr ${d.name})`);
  B.line(`store ptr ${unboxed}, ptr ${arrSlot}`);
  B.line(`store i8 1, ptr ${modeSlot}`);
  B.br(lReady);

  B.startBlock(lCheckLive);
  const isLive = B.tmp();
  B.line(
    `${isLive} = call zeroext i1 @scr_dyn_is_live_array(ptr ${d.name}, i1 zeroext ${allowDynArr ? "true" : "false"})`,
  );
  B.condBr(isLive, lLive, lSlow);

  B.startBlock(lLive);
  B.line(`store i8 2, ptr ${modeSlot}`);
  B.br(lReady);

  B.startBlock(lSlow);
  const checkFn = host.dyn.dynCheckHelper(arrType);
  const checked = B.tmp();
  B.line(`${checked} = call ptr @${checkFn}(ptr ${d.name}, ptr null)`);
  host.emitPendingCheck(undefined, false, undefined, () => {
    for (const line of host.pendingBailReleaseLines(arrType, checked)) B.line(line.trimStart());
  });
  B.line(`store ptr ${checked}, ptr ${arrSlot}`);
  B.line(`store i8 1, ptr ${modeSlot}`);
  B.br(lReady);

  B.startBlock(lReady);
  return { d, arrSlot, modeSlot, allowDynArr };
}

/** `dynCheck(d, array<T>).length` without materializing live array capsules. */
export function emitDynCheckedArrayLength(
  host: LlvmEmitterContext,
  dynCheck: ExprOf<"dynCheck">,
  resultType: IrType,
): LlValue | null {
  if (dynCheck.exact || dynCheck.type.kind !== "array") return null;
  const B = host.B;
  const allowDynArr = dynCheck.type.elem.kind === "dyn";
  const d = host.emitExpr(dynCheck.value);
  host.declare(`declare double @scr_dyn_live_array_len(ptr, i1 zeroext)`);
  const len = B.tmp();
  const ok = B.tmp();
  B.line(
    `${len} = call double @scr_dyn_live_array_len(ptr ${d.name}, i1 zeroext ${allowDynArr ? "true" : "false"})`,
  );
  B.line(`${ok} = fcmp oge double ${len}, 0.0`);
  const slot = B.slot();
  B.entryAllocas.push(`${slot} = alloca double`);
  const lFast = B.newLabel("dlalen.fast");
  const lSlow = B.newLabel("dlalen.slow");
  const lJoin = B.newLabel("dlalen.join");
  B.condBr(ok, lFast, lSlow);

  B.startBlock(lFast);
  B.line(`store double ${len}, ptr ${slot}`);
  B.br(lJoin);

  B.startBlock(lSlow);
  const checkFn = host.dyn.dynCheckHelper(dynCheck.type);
  const checked = B.tmp();
  B.line(`${checked} = call ptr @${checkFn}(ptr ${d.name}, ptr null)`);
  host.emitPendingCheck(undefined, false, undefined, () => {
    for (const line of host.pendingBailReleaseLines(dynCheck.type, checked))
      B.line(line.trimStart());
  });
  const p = B.tmp();
  const rawLen = B.tmp();
  const asDouble = B.tmp();
  B.line(`${p} = getelementptr inbounds %ScrArr, ptr ${checked}, i32 0, i32 1`);
  loadArrCount(host, rawLen, p, "");
  B.line(`${asDouble} = ${sizeToDouble(host.sizeType)} ${host.sizeType} ${rawLen} to double`);
  host.declare(`declare void @scr_arr_release(ptr)`);
  B.line(`call void @scr_arr_release(ptr ${checked})`);
  B.line(`store double ${asDouble}, ptr ${slot}`);
  B.br(lJoin);

  B.startBlock(lJoin);
  const out = B.tmp();
  B.line(`${out} = load double, ptr ${slot}`);
  return { name: out, type: resultType };
}

/** `arrayGet(dynCheck(d, array<T>), idx)` (`iface.items[i]!`) without
 * materializing the entire array on live array capsules. */
export function emitDynCheckedArrayGet(
  host: LlvmEmitterContext,
  dynCheck: ExprOf<"dynCheck">,
  indexExpr: IrExpr,
  resultType: IrType,
): LlValue | null {
  if (dynCheck.exact || dynCheck.type.kind !== "array" || dynCheck.type.optionalElements === true)
    return null;
  const arrType = dynCheck.type;
  const elem = arrType.elem;
  if (host.checkedInt32Array(dynCheck) || host.arrayAccess(dynCheck, elem) === "i32") return null;

  const B = host.B;
  const allowDynArr = elem.kind === "dyn";
  const prepared = prepareDynArray(host, dynCheck, arrType, allowDynArr);
  const idx = host.emitExpr(indexExpr);

  const ty = host.llType(resultType);
  const resSlot = B.slot();
  const stateSlot = B.slot();
  B.entryAllocas.push(`${resSlot} = alloca ${ty}`);
  B.entryAllocas.push(`${stateSlot} = alloca i32`);

  const mode = B.tmp();
  const isLive = B.tmp();
  B.line(`${mode} = load i8, ptr ${prepared.modeSlot}`);
  B.line(`${isLive} = icmp eq i8 ${mode}, 2`);
  const lLive = B.newLabel("dlag.live");
  const lNative = B.newLabel("dlag.native");
  const lJoin = B.newLabel("dlag.join");
  B.condBr(isLive, lLive, lNative);

  B.startBlock(lLive);
  host.declare(`declare ptr @scr_dyn_live_array_get(ptr, double, i1 zeroext, ptr)`);
  const elemDyn = B.tmp();
  const state = B.tmp();
  const present = B.tmp();
  B.line(
    `${elemDyn} = call ptr @scr_dyn_live_array_get(ptr ${prepared.d.name}, double ${idx.name}, i1 zeroext ${allowDynArr ? "true" : "false"}, ptr ${stateSlot})`,
  );
  B.line(`${state} = load i32, ptr ${stateSlot}`);
  B.line(`${present} = icmp eq i32 ${state}, 1`);
  const lPresent = B.newLabel("dlag.hit");
  const lMiss = B.newLabel("dlag.miss");
  B.condBr(present, lPresent, lMiss);

  B.startBlock(lPresent);
  const checkedElem = checkSingleElement(host, elemDyn, elem, idx.name);
  B.line(`store ${ty} ${checkedElem}, ptr ${resSlot}`);
  B.br(lJoin);

  B.startBlock(lMiss);
  if (elem.kind === "dyn") {
    const isUndef = B.tmp();
    const lUndef = B.newLabel("dlag.undef");
    const lTrap = B.newLabel("dlag.trap");
    B.line(`${isUndef} = icmp eq i32 ${state}, 2`);
    B.condBr(isUndef, lUndef, lTrap);
    B.startBlock(lUndef);
    host.declare(`declare ptr @scr_dyn_undefined()`);
    host.declare(`declare ptr @scr_dyn_retain_v(ptr)`);
    const u = B.tmp();
    const ur = B.tmp();
    B.line(`${u} = call ptr @scr_dyn_undefined()`);
    B.line(`${ur} = call ptr @scr_dyn_retain_v(ptr ${u})`);
    B.line(`store ptr ${ur}, ptr ${resSlot}`);
    B.br(lJoin);
    B.startBlock(lTrap);
  }
  // Cold fallback (OOB/hole on non-null-asserted index): check the full array
  // and run the ordinary array getter so the trap/RangeError matches verbatim.
  const fallbackFn = host.dyn.dynCheckHelper(arrType);
  const fallbackArr = B.tmp();
  B.line(`${fallbackArr} = call ptr @${fallbackFn}(ptr ${prepared.d.name}, ptr null)`);
  host.emitPendingCheck(undefined, false, undefined, () => {
    for (const line of host.pendingBailReleaseLines(arrType, fallbackArr)) B.line(line.trimStart());
  });
  B.line(`store ptr ${fallbackArr}, ptr ${prepared.arrSlot}`);
  B.br(lNative);

  B.startBlock(lNative);
  const nativeArr = B.tmp();
  B.line(`${nativeArr} = load ptr, ptr ${prepared.arrSlot}`);
  const acc = host.arrayAccess(dynCheck, elem);
  const read = emitDenseArrayRead(
    host,
    nativeArr,
    idx,
    indexExpr,
    acc,
    elem,
    `scr_arr_get_${runtimeAccess(acc)}`,
    true,
    false,
  );
  B.line(`store ${ty} ${read.value}, ptr ${resSlot}`);
  B.br(lJoin);

  B.startBlock(lJoin);
  const out = B.tmp();
  B.line(`${out} = load ${ty}, ptr ${resSlot}`);
  return isRefCounted(resultType)
    ? host.own({ name: out, type: resultType })
    : { name: out, type: resultType };
}

/** Wrap a checked element value into a heap union (or nullable pointer union)
 * for `%arr.idxOr.*` calls that return a union directly. */
function wrapHeapUnionElement(
  host: LlvmEmitterContext,
  elem: IrType,
  value: string,
  unionType: IrType & { kind: "union" },
): string {
  if (typeEquals(elem, unionType)) return value;
  const def = host.unionsById.get(unionType.unionId);
  if (!def) throw new InternalCompilerError(`llvm emitter bug: unknown union ${unionType.unionId}`);
  const tag = def.arms.findIndex((arm) => typeEquals(arm, elem));
  if (tag < 0)
    throw new InternalCompilerError(`llvm emitter bug: missing arm in ${unionType.unionId}`);
  return host.unionNewOwned(unionType.unionId, tag, { name: value, type: elem });
}

/** Missing `undefined` arm for a heap union or nullable pointer union. */
function emitHeapUnionUndefined(
  host: LlvmEmitterContext,
  unionType: IrType & { kind: "union" },
): string {
  const def = host.unionsById.get(unionType.unionId);
  if (!def) throw new InternalCompilerError(`llvm emitter bug: unknown union ${unionType.unionId}`);
  const tag = def.arms.findIndex((arm) => isUnitType(arm) && arm.kind === "undefinedT");
  if (tag < 0)
    throw new InternalCompilerError(
      `llvm emitter bug: missing undefined arm in ${unionType.unionId}`,
    );
  return host.unitInstanceRef(unionType.unionId, tag);
}

/** Direct `%arr.idxOr.*(dynCheck(d, array<T>), idx)` call without materializing
 * live array capsules (handles both `dyn` results and `T | undefined` unions). */
export function emitDynCheckedSafeArrayCall(
  host: LlvmEmitterContext,
  calleeName: string,
  dynCheck: ExprOf<"dynCheck">,
  indexExpr: IrExpr,
  resultType: IrType,
): LlValue | null {
  if (dynCheck.exact || dynCheck.type.kind !== "array") return null;
  if (resultType.kind !== "dyn" && resultType.kind !== "union") return null;
  const arrType = dynCheck.type;
  const elem = arrType.elem;
  if (host.checkedInt32Array(dynCheck) || host.arrayAccess(dynCheck, elem) === "i32") return null;
  // An optional-element array whose element type is already a union keeps the
  // ordinary helper when resultType doesn't match elem | undefined.
  if (resultType.kind === "union" && !typeEquals(elem, resultType)) {
    const def = host.unionsById.get(resultType.unionId);
    if (!def) return null;
    if (
      def.arms.findIndex((a) => typeEquals(a, elem)) < 0 ||
      def.arms.findIndex((a) => a.kind === "undefinedT") < 0
    )
      return null;
  }

  const B = host.B;
  const allowDynArr = elem.kind === "dyn";
  const prepared = prepareDynArray(host, dynCheck, arrType, allowDynArr);
  const idx = host.emitExpr(indexExpr);

  const resSlot = B.slot();
  const stateSlot = B.slot();
  B.entryAllocas.push(`${resSlot} = alloca ptr`);
  B.entryAllocas.push(`${stateSlot} = alloca i32`);

  const mode = B.tmp();
  const isLive = B.tmp();
  B.line(`${mode} = load i8, ptr ${prepared.modeSlot}`);
  B.line(`${isLive} = icmp eq i8 ${mode}, 2`);
  const lLive = B.newLabel("dlas.live");
  const lNative = B.newLabel("dlas.native");
  const lJoin = B.newLabel("dlas.join");
  B.condBr(isLive, lLive, lNative);

  B.startBlock(lLive);
  host.declare(`declare ptr @scr_dyn_live_array_get(ptr, double, i1 zeroext, ptr)`);
  const elemDyn = B.tmp();
  const state = B.tmp();
  const present = B.tmp();
  B.line(
    `${elemDyn} = call ptr @scr_dyn_live_array_get(ptr ${prepared.d.name}, double ${idx.name}, i1 zeroext ${allowDynArr ? "true" : "false"}, ptr ${stateSlot})`,
  );
  B.line(`${state} = load i32, ptr ${stateSlot}`);
  B.line(`${present} = icmp eq i32 ${state}, 1`);
  const lPresent = B.newLabel("dlas.hit");
  const lMiss = B.newLabel("dlas.miss");
  B.condBr(present, lPresent, lMiss);

  B.startBlock(lPresent);
  if (resultType.kind === "dyn") {
    B.line(`store ptr ${elemDyn}, ptr ${resSlot}`);
  } else {
    const checkedElem = checkSingleElement(host, elemDyn, elem, idx.name);
    const wrapped = wrapHeapUnionElement(host, elem, checkedElem, resultType);
    B.line(`store ptr ${wrapped}, ptr ${resSlot}`);
  }
  B.br(lJoin);

  B.startBlock(lMiss);
  if (resultType.kind === "dyn") {
    host.declare(`declare ptr @scr_dyn_undefined()`);
    host.declare(`declare ptr @scr_dyn_retain_v(ptr)`);
    const u = B.tmp();
    const ur = B.tmp();
    B.line(`${u} = call ptr @scr_dyn_undefined()`);
    B.line(`${ur} = call ptr @scr_dyn_retain_v(ptr ${u})`);
    B.line(`store ptr ${ur}, ptr ${resSlot}`);
  } else {
    const undef = emitHeapUnionUndefined(host, resultType);
    B.line(`store ptr ${undef}, ptr ${resSlot}`);
  }
  B.br(lJoin);

  B.startBlock(lNative);
  const nativeArr = B.tmp();
  B.line(`${nativeArr} = load ptr, ptr ${prepared.arrSlot}`);
  const acc = elemAccess(elem);
  const st = B.tmp();
  const hasVal = B.tmp();
  host.declare(`declare double @scr_arr_state(ptr, double)`);
  B.line(`${st} = call double @scr_arr_state(ptr ${nativeArr}, double ${idx.name})`);
  B.line(`${hasVal} = fcmp oeq double ${st}, 1.0`);
  const lNatHit = B.newLabel("dlas.nhit");
  const lNatMiss = B.newLabel("dlas.nmiss");
  B.condBr(hasVal, lNatHit, lNatMiss);

  B.startBlock(lNatHit);
  const accTy = acc === "f64" ? "double" : acc === "bool" ? "i1" : "ptr";
  host.declare(`declare ${acc === "bool" ? "zeroext i1" : accTy} @scr_arr_get_${acc}(ptr, double)`);
  const rawVal = B.tmp();
  B.line(`${rawVal} = call ${accTy} @scr_arr_get_${acc}(ptr ${nativeArr}, double ${idx.name})`);
  if (resultType.kind === "dyn") {
    B.line(`store ptr ${rawVal}, ptr ${resSlot}`);
  } else {
    const wrapped = wrapHeapUnionElement(host, elem, rawVal, resultType);
    B.line(`store ptr ${wrapped}, ptr ${resSlot}`);
  }
  B.br(lJoin);

  B.startBlock(lNatMiss);
  if (resultType.kind === "dyn") {
    host.declare(`declare ptr @scr_dyn_undefined()`);
    host.declare(`declare ptr @scr_dyn_retain_v(ptr)`);
    const u = B.tmp();
    const ur = B.tmp();
    B.line(`${u} = call ptr @scr_dyn_undefined()`);
    B.line(`${ur} = call ptr @scr_dyn_retain_v(ptr ${u})`);
    B.line(`store ptr ${ur}, ptr ${resSlot}`);
  } else {
    const undef = emitHeapUnionUndefined(host, resultType);
    B.line(`store ptr ${undef}, ptr ${resSlot}`);
  }
  B.br(lJoin);

  B.startBlock(lJoin);
  const out = B.tmp();
  B.line(`${out} = load ptr, ptr ${resSlot}`);
  void calleeName;
  return host.own({ name: out, type: resultType });
}

/** Stack-projected / local-array-read path (`emitLocalArrayRead`) when
 * `read.array` is `dynCheck(d, array<T>)`: populates `localSlot` directly
 * without materializing live array capsules. */
export function emitDynCheckedLocalArrayRead(
  host: LlvmEmitterContext,
  read: LocalArrayRead,
  localSlot: string,
): { slot: string; type: IrType } | null | undefined {
  const dynCheck = read.array;
  if (
    dynCheck.kind !== "dynCheck" ||
    dynCheck.exact ||
    dynCheck.type.kind !== "array" ||
    read.borrow ||
    read.retype ||
    read.nullableElement
  )
    return undefined;

  const arrType = dynCheck.type;
  const elem = arrType.elem;
  if (host.checkedInt32Array(dynCheck) || host.arrayAccess(dynCheck, elem) === "i32")
    return undefined;

  const B = host.B;
  const allowDynArr = elem.kind === "dyn";
  const prepared = prepareDynArray(host, dynCheck, arrType, allowDynArr);
  const idx = host.emitExpr(read.index);

  const nullable = read.type.kind === "union" ? host.nullableUnions.get(read.type.unionId) : null;
  const scalar = read.element.kind === "f64" || read.element.kind === "bool";
  const stateSlot = B.slot();
  B.entryAllocas.push(`${stateSlot} = alloca i32`);

  let box = "";
  let payload = "";
  let tag = "";
  if (!nullable) {
    box = B.slot();
    payload = B.slot();
    tag = B.slot();
    B.entryAllocas.push(`${box} = alloca %ScrUnion`);
    B.entryAllocas.push(`${payload} = getelementptr inbounds %ScrUnion, ptr ${box}, i32 0, i32 5`);
    B.entryAllocas.push(`${tag} = getelementptr inbounds %ScrUnion, ptr ${box}, i32 0, i32 1`);
  }

  const storePresent = (value: string): void => {
    if (nullable) {
      B.line(`store ptr ${value}, ptr ${localSlot}`);
      return;
    }
    if (read.element.kind === "f64") {
      const bits = B.tmp();
      B.line(`${bits} = bitcast double ${value} to i64`);
      B.line(`store i64 ${bits}, ptr ${payload}`);
    } else if (read.element.kind === "bool") {
      const bits = B.tmp();
      B.line(`${bits} = zext i1 ${value} to i64`);
      B.line(`store i64 ${bits}, ptr ${payload}`);
    } else {
      B.line(`store ptr ${value}, ptr ${payload}`);
    }
    B.line(`store i32 ${read.presentTag}, ptr ${tag}`);
  };

  const storeMissing = (): void => {
    if (nullable) {
      B.line(
        `store ptr ${host.unitInstanceRef(nullable.unionId, read.missingTag)}, ptr ${localSlot}`,
      );
      return;
    }
    B.line(`store i64 0, ptr ${payload}`);
    B.line(`store i32 ${read.missingTag}, ptr ${tag}`);
  };

  const mode = B.tmp();
  const isLive = B.tmp();
  B.line(`${mode} = load i8, ptr ${prepared.modeSlot}`);
  B.line(`${isLive} = icmp eq i8 ${mode}, 2`);
  const lLive = B.newLabel("dlal.live");
  const lNative = B.newLabel("dlal.native");
  const lJoin = B.newLabel("dlal.join");
  B.condBr(isLive, lLive, lNative);

  B.startBlock(lLive);
  host.declare(`declare ptr @scr_dyn_live_array_get(ptr, double, i1 zeroext, ptr)`);
  const elemDyn = B.tmp();
  const state = B.tmp();
  const present = B.tmp();
  B.line(
    `${elemDyn} = call ptr @scr_dyn_live_array_get(ptr ${prepared.d.name}, double ${idx.name}, i1 zeroext ${allowDynArr ? "true" : "false"}, ptr ${stateSlot})`,
  );
  B.line(`${state} = load i32, ptr ${stateSlot}`);
  B.line(`${present} = icmp eq i32 ${state}, 1`);
  const lPresent = B.newLabel("dlal.hit");
  const lMiss = B.newLabel("dlal.miss");
  B.condBr(present, lPresent, lMiss);

  B.startBlock(lPresent);
  const checkedElem = checkSingleElement(host, elemDyn, read.element, idx.name);
  storePresent(checkedElem);
  B.br(lJoin);

  B.startBlock(lMiss);
  storeMissing();
  B.br(lJoin);

  B.startBlock(lNative);
  const nativeArr = B.tmp();
  B.line(`${nativeArr} = load ptr, ptr ${prepared.arrSlot}`);
  const st = B.tmp();
  const hasVal = B.tmp();
  host.declare(`declare double @scr_arr_state(ptr, double)`);
  B.line(`${st} = call double @scr_arr_state(ptr ${nativeArr}, double ${idx.name})`);
  B.line(`${hasVal} = fcmp oeq double ${st}, 1.0`);
  const lNatHit = B.newLabel("dlal.nhit");
  const lNatMiss = B.newLabel("dlal.nmiss");
  B.condBr(hasVal, lNatHit, lNatMiss);

  B.startBlock(lNatHit);
  const acc = elemAccess(read.element);
  const accTy = acc === "f64" ? "double" : acc === "bool" ? "i1" : "ptr";
  host.declare(`declare ${acc === "bool" ? "zeroext i1" : accTy} @scr_arr_get_${acc}(ptr, double)`);
  const rawVal = B.tmp();
  B.line(`${rawVal} = call ${accTy} @scr_arr_get_${acc}(ptr ${nativeArr}, double ${idx.name})`);
  storePresent(rawVal);
  B.br(lJoin);

  B.startBlock(lNatMiss);
  storeMissing();
  B.br(lJoin);

  B.startBlock(lJoin);
  if (nullable) return { slot: localSlot, type: read.element };
  B.line(`store ptr ${box}, ptr ${localSlot}`);
  return scalar ? null : { slot: payload, type: read.element };
}
