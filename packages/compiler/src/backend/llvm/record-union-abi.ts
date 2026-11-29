/* Unboxed discriminated-record union return ABI and scalar replacement.
 *
 * A function whose return type is a small flat discriminated union of closed
 * record shapes (and optional unit arms), such as
 * `{ ok: true; value: number; next: number } | { ok: false; code: number; offset: number }`
 * or `{ ok: true; value: bigint } | { ok: false; code: number; msg: string }`,
 * and whose every return constructs a fresh value (record literal, unit,
 * ternary, forwarded fresh producer call, or unboxed local), returns its
 * value in a flat LLVM register struct `{ i32, [i32,] i64..., ptr... }`
 * on its internal `.i32` entry instead of heap-allocating each arm record.
 *
 * Disjoint payload arms overlay the same scalar/pointer lanes (`lane0`,
 * `lane1`, ...), with an explicit `i32` tag at index 0 (`-1` for the pending
 * exception dummy) and an optional `i32` boolean bitmask. Every returned
 * aggregate is built from `zeroinitializer`, so inactive lanes never carry
 * stale bits or dangling pointers, and storing a returned aggregate into a
 * caller slot atomically overwrites every field (no stale field bleed across
 * loop iterations).
 *
 * Soundness guardrails (fail closed):
 * - Exported, indirect, closure, virtual-dispatch, and library boundaries
 *   keep the ordinary boxed `ptr` ABI (`emitInt32AbiWrapper` boxes on demand).
 * - Call sites where the returned union escapes (stored to an array/field/
 *   global, passed to a call, compared by identity `===`, mutated, inspected
 *   with `typeof` / `Object.keys`, etc.) stay boxed via `boxRecordUnion`,
 *   minting a fresh heap record with exact JS identity and semantics.
 * - Only non-escaping locals whose every initialization/assignment is a fresh
 *   unboxed source and whose every use is a pure projection (`unionDisc`,
 *   `unionIsTag`, `recordGet(unionNarrow(...))`, `toBool`, unboxed copy, or
 *   same-layout `return`) live in an unboxed stack struct slot (promoted by
 *   LLVM SROA into SSA registers). */
import { InternalCompilerError } from "../../errors.js";
import {
  isRefCounted,
  isUnitType,
  type IrExpr,
  type IrFunction,
  type IrModule,
  type IrRecordShape,
  type IrStmt,
  type IrType,
  type IrUnionDef,
} from "../../ir/ir.js";
import type { Int32Slots } from "../../ir/int32-slots.js";
import { everyExprChild, everyStmtChild, everyStmtList } from "../../ir/traverse.js";
import { mangleLocal, mangleRecordNew } from "../mangle.js";
import type { PublishedTypes } from "../publication.js";
import { emitCallExpr } from "./expr-calls.js";
import type { ExprOf, LlValue, LlvmEmitterContext } from "./expr-context.js";
import type { InlineUnionFields } from "./inline-unions.js";
import type { Int32Abi } from "./int32-abi.js";
import { emitNarrowGuard } from "./narrow-guards.js";
import { completeRecordLiteral } from "./record-results.js";
import { boxUInt64, emitUInt64, readsOnlyUInt64, unboxUInt64 } from "./uint64-values.js";

const MAX_ARMS = 16;
const MAX_SCALAR64_LANES = 6;
const MAX_BOOL_BITS = 32;
const MAX_PTR_LANES = 4;
const MAX_TOTAL_SLOTS = 8;

export interface RecordUnionFieldLoc {
  readonly name: string;
  readonly type: IrType;
  /** `u64`: a bigint field that is a UInt64 (IrContracts.uint64Fields), held
   * as its 64 bits. */
  readonly kind: "f64" | "u64" | "bool" | "ptr";
  /** Struct element index in the LLVM aggregate (for `f64`/`u64`/`ptr`), or bit
   * index (0..31) inside the packed `i32` boolean word (for `bool`). */
  readonly slot: number;
}

export interface RecordUnionArmLayout {
  readonly tag: number;
  readonly shapeId: string | null;
  readonly unit: "undefined" | "null" | null;
  readonly fields: readonly RecordUnionFieldLoc[];
  readonly fieldByName: ReadonlyMap<string, RecordUnionFieldLoc>;
  readonly ptrFields: readonly RecordUnionFieldLoc[];
}

export interface RecordUnionLayout {
  readonly unionId: string;
  /** LLVM aggregate type, e.g. `{ i32, i32, i64, i64 }` or `{ i32, i64, ptr }`. */
  readonly llType: string;
  /** Exception-unwind dummy constant (tag `-1`, all payload lanes zero/null). */
  readonly dummy: string;
  readonly hasBools: boolean;
  readonly boolsIndex: number;
  readonly scalar64Base: number;
  readonly scalar64Count: number;
  readonly ptrBase: number;
  readonly ptrCount: number;
  readonly hasPtrs: boolean;
  readonly hasUnitArm: boolean;
  readonly arms: readonly RecordUnionArmLayout[];
}

/** Unboxed discriminated-record union return ABI is enabled unless
 * `SCRIPTC_UNBOX_RESULT=0` (used for same-binary A/B benchmarks). */
export function recordUnionUnboxRequested(): boolean {
  return process.env["SCRIPTC_UNBOX_RESULT"] !== "0";
}

function distinctNames(names: readonly string[]): boolean {
  return new Set(names).size === names.length;
}

/** Build the flat overlaid register layout for `def`, or `null` if any arm or
 * field fails the soundness or size guardrails. */
export function buildRecordUnionLayout(
  def: IrUnionDef,
  recordsById: ReadonlyMap<string, IrRecordShape>,
  inlineUnions: InlineUnionFields,
  publishedTypes: PublishedTypes | null,
  isTreeType: (type: IrType) => boolean,
  recordLinkShapes: ReadonlySet<string>,
  /** `${shapeId}\0${field}` of the bigint fields proven UInt64
   * (IrContracts.uint64Fields): each takes an `i64` lane and no count. */
  uint64Fields: ReadonlySet<string>,
): RecordUnionLayout | null {
  if (def.arms.length < 2 || def.arms.length > MAX_ARMS) return null;
  let recordArmCount = 0;
  let hasUnitArm = false;
  let maxBools = 0;
  let maxScalar64 = 0;
  let maxPtrs = 0;

  // Place the union's discriminant field first within its lane kind in every arm
  // so `unionDisc` reads a single fixed slot with no tag switch when all arms
  // are records.
  const discField = def.discriminant?.field;

  interface ArmSpec {
    tag: number;
    shapeId: string | null;
    unit: "undefined" | "null" | null;
    orderedFields: readonly { name: string; type: IrType; kind: RecordUnionFieldLoc["kind"] }[];
  }
  const specs: ArmSpec[] = [];

  for (let tag = 0; tag < def.arms.length; tag++) {
    const arm = def.arms[tag]!;
    if (isUnitType(arm)) {
      hasUnitArm = true;
      specs.push({
        tag,
        shapeId: null,
        unit: arm.kind === "undefinedT" ? "undefined" : "null",
        orderedFields: [],
      });
      continue;
    }
    if (arm.kind !== "record") return null;
    const shape = recordsById.get(arm.shapeId);
    if (
      !shape ||
      shape.indexValue !== undefined ||
      shape.tuple === true ||
      shape.freezable === true ||
      publishedTypes?.recordGuarded(arm.shapeId) === true ||
      recordLinkShapes.has(arm.shapeId)
    ) {
      return null;
    }
    recordArmCount++;

    const ordered: { name: string; type: IrType; kind: RecordUnionFieldLoc["kind"] }[] = [];
    let bools = 0;
    let scalar64 = 0;
    let ptrs = 0;

    // Sort so discriminant field comes first (deterministic order for the rest).
    const sortedFields = [...shape.fields].sort((a, b) => {
      if (discField !== undefined) {
        if (a.name === discField && b.name !== discField) return -1;
        if (b.name === discField && a.name !== discField) return 1;
      }
      return a.name < b.name ? -1 : a.name > b.name ? 1 : 0;
    });

    for (const field of sortedFields) {
      if (field.optional === true) return null;
      if (field.type.kind === "f64") {
        scalar64++;
        ordered.push({ name: field.name, type: field.type, kind: "f64" });
      } else if (field.type.kind === "bool") {
        bools++;
        ordered.push({ name: field.name, type: field.type, kind: "bool" });
      } else if (
        field.type.kind === "bigint" &&
        uint64Fields.has(`${arm.shapeId}\0${field.name}`)
      ) {
        scalar64++;
        ordered.push({ name: field.name, type: field.type, kind: "u64" });
      } else if (
        isRefCounted(field.type) &&
        !inlineUnions.record(field.type) &&
        !isTreeType(field.type)
      ) {
        ptrs++;
        ordered.push({ name: field.name, type: field.type, kind: "ptr" });
      } else {
        return null;
      }
    }

    if (bools > MAX_BOOL_BITS || scalar64 > MAX_SCALAR64_LANES || ptrs > MAX_PTR_LANES) {
      return null;
    }
    if (bools > maxBools) maxBools = bools;
    if (scalar64 > maxScalar64) maxScalar64 = scalar64;
    if (ptrs > maxPtrs) maxPtrs = ptrs;
    specs.push({ tag, shapeId: arm.shapeId, unit: null, orderedFields: ordered });
  }

  if (recordArmCount === 0) return null;

  const hasBools = maxBools > 0;
  const boolsIndex = hasBools ? 1 : -1;
  const scalar64Base = 1 + (hasBools ? 1 : 0);
  const ptrBase = scalar64Base + maxScalar64;
  const totalSlots = ptrBase + maxPtrs;
  if (totalSlots > MAX_TOTAL_SLOTS) return null;

  const elemTypes: string[] = ["i32"];
  const dummyVals: string[] = ["i32 -1"];
  if (hasBools) {
    elemTypes.push("i32");
    dummyVals.push("i32 0");
  }
  for (let i = 0; i < maxScalar64; i++) {
    elemTypes.push("i64");
    dummyVals.push("i64 0");
  }
  for (let i = 0; i < maxPtrs; i++) {
    elemTypes.push("ptr");
    dummyVals.push("ptr null");
  }
  const llType = `{ ${elemTypes.join(", ")} }`;
  const dummy = `${llType} { ${dummyVals.join(", ")} }`;

  const arms: RecordUnionArmLayout[] = specs.map((spec) => {
    let nextBool = 0;
    let nextScalar64 = 0;
    let nextPtr = 0;
    const fields: RecordUnionFieldLoc[] = [];
    const fieldByName = new Map<string, RecordUnionFieldLoc>();
    const ptrFields: RecordUnionFieldLoc[] = [];
    for (const f of spec.orderedFields) {
      const slot =
        f.kind === "bool"
          ? nextBool++
          : f.kind === "f64" || f.kind === "u64"
            ? scalar64Base + nextScalar64++
            : ptrBase + nextPtr++;
      const loc: RecordUnionFieldLoc = { name: f.name, type: f.type, kind: f.kind, slot };
      fields.push(loc);
      fieldByName.set(f.name, loc);
      if (f.kind === "ptr") ptrFields.push(loc);
    }
    return {
      tag: spec.tag,
      shapeId: spec.shapeId,
      unit: spec.unit,
      fields,
      fieldByName,
      ptrFields,
    };
  });

  return {
    unionId: def.id,
    llType,
    dummy,
    hasBools,
    boolsIndex,
    scalar64Base,
    scalar64Count: maxScalar64,
    ptrBase,
    ptrCount: maxPtrs,
    hasPtrs: maxPtrs > 0,
    hasUnitArm,
    arms,
  };
}

/** Whether `expr` constructs a fresh unboxed value of `layout` (zero prior
 * aliases anywhere in the program). */
function isFreshRecordUnionExpr(
  expr: IrExpr,
  layout: RecordUnionLayout,
  recordsById: ReadonlyMap<string, IrRecordShape>,
  producers: ReadonlyMap<string, RecordUnionLayout>,
  unboxedLocals: ReadonlyMap<string, RecordUnionLayout>,
): boolean {
  if (expr.type.kind !== "union" || expr.type.unionId !== layout.unionId) return false;
  switch (expr.kind) {
    case "unionWrap": {
      if (expr.unionId !== layout.unionId) return false;
      const arm = layout.arms[expr.tag];
      if (!arm) return false;
      if (arm.unit !== null) {
        return expr.value.kind === "unitLit" || expr.value.type.kind === "void";
      }
      if (
        arm.shapeId === null ||
        expr.value.kind !== "recordLit" ||
        expr.value.type.kind !== "record" ||
        expr.value.type.shapeId !== arm.shapeId
      ) {
        return false;
      }
      const shape = recordsById.get(arm.shapeId);
      return (
        completeRecordLiteral(expr.value, shape) &&
        distinctNames(expr.value.fields.map((f) => f.name))
      );
    }
    case "ternary":
      return (
        isFreshRecordUnionExpr(expr.then, layout, recordsById, producers, unboxedLocals) &&
        isFreshRecordUnionExpr(expr.else_, layout, recordsById, producers, unboxedLocals)
      );
    case "call":
      return producers.get(expr.callee)?.unionId === layout.unionId;
    case "varRef":
      return unboxedLocals.get(expr.localId)?.unionId === layout.unionId;
    default:
      return false;
  }
}

/** Locals declared directly inside a switch case body (cases share one scope). */
function switchCaseLocals(fn: IrFunction): Set<string> {
  const ids = new Set<string>();
  everyStmtList(fn.body, {
    expr: () => true,
    stmt: (stmt) => {
      if (stmt.kind === "switch") {
        for (const c of stmt.cases) {
          for (const s of c.body) {
            if (s.kind === "varDecl") ids.add(s.localId);
          }
        }
      }
      return true;
    },
  });
  return ids;
}

/** Match `unionNarrow(varRef(id), unionId, tag)` or a checked narrowing ternary
 * `unionIsTag(varRef(id)) ? <throwLibCall> : unionNarrow(varRef(id))`. */
export interface NarrowedLocalRef {
  readonly localId: string;
  readonly unionId: string;
  readonly tag: number;
  readonly checkedThrow?: {
    readonly cond: ExprOf<"unionIsTag">;
    readonly throwExpr: IrExpr;
    readonly throwOnTrue: boolean;
  };
}

export function matchNarrowedLocalRef(obj: IrExpr): NarrowedLocalRef | null {
  if (obj.kind === "unionNarrow" && obj.value.kind === "varRef") {
    return { localId: obj.value.localId, unionId: obj.unionId, tag: obj.tag };
  }
  if (
    obj.kind === "ternary" &&
    obj.cond.kind === "unionIsTag" &&
    obj.cond.value.kind === "varRef"
  ) {
    const id = obj.cond.value.localId;
    if (
      obj.else_.kind === "libCall" &&
      obj.then.kind === "unionNarrow" &&
      obj.then.value.kind === "varRef" &&
      obj.then.value.localId === id &&
      obj.then.unionId === obj.cond.unionId
    ) {
      return {
        localId: id,
        unionId: obj.then.unionId,
        tag: obj.then.tag,
        checkedThrow: { cond: obj.cond, throwExpr: obj.else_, throwOnTrue: false },
      };
    }
    if (
      obj.then.kind === "libCall" &&
      obj.else_.kind === "unionNarrow" &&
      obj.else_.value.kind === "varRef" &&
      obj.else_.value.localId === id &&
      obj.else_.unionId === obj.cond.unionId
    ) {
      return {
        localId: id,
        unionId: obj.else_.unionId,
        tag: obj.else_.tag,
        checkedThrow: { cond: obj.cond, throwExpr: obj.then, throwOnTrue: true },
      };
    }
  }
  return null;
}

export interface UnboxedRecordUnionLocalAnalysis {
  readonly locals: Map<string, RecordUnionLayout>;
  readonly written: Set<string>;
}

/** Strict fail-closed analysis of which locals in `fn` can live in an unboxed
 * `RecordUnionLayout` stack slot (promoted to registers by LLVM SROA).
 *
 * Every initialization/assignment must come from a fresh unboxed source of the
 * same layout, and EVERY use of the local must be one of the pure projections
 * (`unionDisc`, `unionIsTag`, `recordGet(unionNarrow(r))`, `toBool`,
 * same-layout copy, or same-layout `return`). Any other use (identity `===`,
 * storage, call argument, mutation, reflection, closure capture, bare
 * `unionNarrow` escaping the record pointer) rejects the local. */
export function findUnboxedRecordUnionLocals(
  fn: IrFunction,
  layouts: ReadonlyMap<string, RecordUnionLayout>,
  recordsById: ReadonlyMap<string, IrRecordShape>,
  producers: ReadonlyMap<string, RecordUnionLayout>,
  currentReturnLayout: RecordUnionLayout | null,
): UnboxedRecordUnionLocalAnalysis {
  const locals = new Map<string, RecordUnionLayout>();
  const written = new Set<string>();
  if (fn.async || fn.generator || layouts.size === 0) return { locals, written };

  const params = new Set(fn.params.map((p) => p.localId));
  const captured = new Set([
    ...(fn.captures ?? []).map((c) => c.localId),
    ...(fn.classCaptures ?? []).map((c) => c.localId),
  ]);
  const caseScoped = switchCaseLocals(fn);

  for (const local of fn.locals) {
    if (
      local.boxed ||
      local.tdz ||
      params.has(local.id) ||
      captured.has(local.id) ||
      local.type.kind !== "union"
    ) {
      continue;
    }
    const layout = layouts.get(local.type.unionId);
    if (!layout) continue;
    if (layout.hasPtrs && caseScoped.has(local.id)) continue;
    locals.set(local.id, layout);
  }
  if (locals.size === 0) return { locals, written };

  const declarations = new Map<string, number>();
  const sources = new Map<string, IrExpr[]>();
  const copyTargets = new Map<string, string[]>();
  const invalid = new Set<string>();

  const reject = (id: string): void => {
    invalid.add(id);
  };

  const recordSource = (id: string, value: IrExpr): void => {
    let list = sources.get(id);
    if (!list) sources.set(id, (list = []));
    list.push(value);
  };

  const recordCopy = (fromId: string, toId: string): void => {
    let list = copyTargets.get(fromId);
    if (!list) copyTargets.set(fromId, (list = []));
    list.push(toId);
  };

  function visitExpr(node: IrExpr): boolean {
    switch (node.kind) {
      case "unionDisc":
        if (node.value.kind === "varRef") {
          const layout = locals.get(node.value.localId);
          if (layout && layout.unionId === node.unionId) return true;
        }
        break;
      case "unionIsTag":
        if (node.value.kind === "varRef") {
          const layout = locals.get(node.value.localId);
          if (layout && layout.unionId === node.unionId) return true;
        }
        break;
      case "toBool":
        if (node.operand.kind === "varRef" && locals.has(node.operand.localId)) return true;
        break;
      case "recordGet": {
        const narrowed = matchNarrowedLocalRef(node.obj);
        if (narrowed !== null) {
          const layout = locals.get(narrowed.localId);
          const arm = layout?.arms[narrowed.tag];
          if (
            layout &&
            layout.unionId === narrowed.unionId &&
            arm?.shapeId === node.shapeId &&
            arm.fieldByName.has(node.field)
          ) {
            if (narrowed.checkedThrow !== undefined) {
              visitExpr(narrowed.checkedThrow.throwExpr);
            }
            return true;
          }
        }
        break;
      }
      case "varRef":
        if (locals.has(node.localId)) reject(node.localId);
        return true;
      case "assignExpr":
      case "incDec":
        if (locals.has(node.localId)) reject(node.localId);
        break;
      case "closure":
      case "classRef":
        for (const id of node.captures ?? []) {
          if (locals.has(id)) reject(id);
        }
        break;
    }
    return everyExprChild(node, visitExpr, (s) => visitStmt(s, true));
  }

  function visitStmt(node: IrStmt, inExpression: boolean): boolean {
    switch (node.kind) {
      case "varDecl": {
        if (locals.has(node.localId)) {
          declarations.set(node.localId, (declarations.get(node.localId) ?? 0) + 1);
          if (inExpression || node.init === null) {
            reject(node.localId);
          } else {
            recordSource(node.localId, node.init);
            if (
              node.init.kind === "varRef" &&
              locals.get(node.init.localId)?.unionId === locals.get(node.localId)!.unionId
            ) {
              recordCopy(node.init.localId, node.localId);
              return true;
            }
          }
        }
        if (node.init !== null) visitExpr(node.init);
        return true;
      }
      case "assign": {
        if (locals.has(node.localId)) {
          written.add(node.localId);
          if (inExpression) {
            reject(node.localId);
          } else {
            recordSource(node.localId, node.value);
            if (
              node.value.kind === "varRef" &&
              locals.get(node.value.localId)?.unionId === locals.get(node.localId)!.unionId
            ) {
              recordCopy(node.value.localId, node.localId);
              return true;
            }
          }
        }
        visitExpr(node.value);
        return true;
      }
      case "return": {
        if (
          currentReturnLayout !== null &&
          node.value?.kind === "varRef" &&
          locals.get(node.value.localId)?.unionId === currentReturnLayout.unionId
        ) {
          return true;
        }
        if (node.value !== null) visitExpr(node.value);
        return true;
      }
      case "forOf":
      case "rethrow":
        if (locals.has(node.localId)) reject(node.localId);
        break;
      case "tryCatch":
        if (node.catchLocalId !== null && locals.has(node.catchLocalId)) {
          reject(node.catchLocalId);
        }
        break;
    }
    return everyStmtChild(node, visitExpr, (s) => visitStmt(s, inExpression));
  }

  for (const s of fn.body) visitStmt(s, false);

  for (const id of [...locals.keys()]) {
    if (invalid.has(id) || declarations.get(id) !== 1 || !sources.has(id)) {
      locals.delete(id);
    }
  }

  // Greatest fixpoint: a local's sources must all be fresh unboxed sources,
  // and if local A is copied into local B, B must also remain unboxed.
  for (let changed = true; changed;) {
    changed = false;
    for (const [id, layout] of [...locals]) {
      const exprs = sources.get(id) ?? [];
      const targets = copyTargets.get(id);
      if (
        !exprs.every((e) => isFreshRecordUnionExpr(e, layout, recordsById, producers, locals)) ||
        (targets !== undefined && !targets.every((t) => locals.has(t)))
      ) {
        locals.delete(id);
        changed = true;
      }
    }
  }

  for (const id of [...written]) {
    if (!locals.has(id)) written.delete(id);
  }
  return { locals, written };
}

function hasFinally(fn: IrFunction): boolean {
  let found = false;
  everyStmtList(fn.body, {
    expr: () => true,
    stmt: (s) => {
      if (s.kind === "tryCatch" && s.finallyBody !== null) {
        found = true;
        return false;
      }
      return true;
    },
  });
  return found;
}

/** Discover functions eligible for the unboxed discriminated-record union
 * return ABI, attach `abi.recordUnion` to `int32Abis`, and return the table
 * of all qualifying `RecordUnionLayout`s in the module. */
export function attachRecordUnionAbis(
  mod: IrModule,
  int32Abis: Map<string, Int32Abi>,
  int32Slots: Int32Slots,
  recordsById: ReadonlyMap<string, IrRecordShape>,
  unionsById: ReadonlyMap<string, IrUnionDef>,
  inlineUnions: InlineUnionFields,
  publishedTypes: PublishedTypes | null,
  isTreeType: (type: IrType) => boolean,
  borrowedReturns: ReadonlySet<string>,
): Map<string, RecordUnionLayout> {
  const layouts = new Map<string, RecordUnionLayout>();
  const recordLinkShapes = new Set<string>();
  for (const l of mod.recordLinks ?? []) {
    recordLinkShapes.add(l.from);
    recordLinkShapes.add(l.to);
  }
  const uint64Fields = new Set(mod.contracts?.uint64Fields ?? []);
  for (const def of unionsById.values()) {
    const layout = buildRecordUnionLayout(
      def,
      recordsById,
      inlineUnions,
      publishedTypes,
      isTreeType,
      recordLinkShapes,
      uint64Fields,
    );
    if (layout !== null) layouts.set(def.id, layout);
  }
  if (layouts.size === 0) return layouts;

  const candidates: { fn: IrFunction; layout: RecordUnionLayout }[] = [];
  const producers = new Map<string, RecordUnionLayout>();

  for (const fn of mod.functions) {
    if (
      fn.async ||
      fn.generator ||
      fn.captures !== undefined ||
      fn.classCaptures !== undefined ||
      borrowedReturns.has(fn.name)
    ) {
      continue;
    }
    // Only unbox when there is at least one direct call in the module.
    if (!int32Slots.called.has(fn.name)) continue;
    if (fn.returnType.kind !== "union") continue;
    const existing = int32Abis.get(fn.name);
    if (existing?.union || existing?.result || existing?.uint64Result) continue;
    const layout = layouts.get(fn.returnType.unionId);
    if (!layout) continue;
    if (layout.hasPtrs && hasFinally(fn)) continue;
    candidates.push({ fn, layout });
    producers.set(fn.name, layout);
  }

  // Greatest fixpoint: every return in an eligible producer must build a fresh
  // value (literal, unit, ternary, forwarded producer call, or unboxed local).
  for (let changed = true; changed;) {
    changed = false;
    for (const { fn, layout } of candidates) {
      if (!producers.has(fn.name)) continue;
      const { locals: freshLocals } = findUnboxedRecordUnionLocals(
        fn,
        layouts,
        recordsById,
        producers,
        layout,
      );
      let returns = 0;
      const allFresh = everyStmtList(fn.body, {
        expr: () => true,
        stmt: (s) => {
          if (s.kind !== "return") return true;
          returns++;
          return (
            s.value !== null &&
            isFreshRecordUnionExpr(s.value, layout, recordsById, producers, freshLocals)
          );
        },
      });
      if (!allFresh || returns === 0) {
        producers.delete(fn.name);
        changed = true;
      }
    }
  }

  for (const [fnName, layout] of producers) {
    const existing = int32Abis.get(fnName);
    if (existing !== undefined) {
      existing.recordUnion = layout;
    } else {
      const fn = mod.functions.find((f) => f.name === fnName)!;
      int32Abis.set(fnName, {
        params: fn.params.map(() => false),
        result: false,
        union: false,
        recordUnion: layout,
      });
    }
  }

  return layouts;
}

// ── LLVM IR emission helpers ──────────────────────────────────────────────────

/** Emit a fresh unboxed `RecordUnionLayout` aggregate SSA value (owned +1 for
 * every active `ptr` lane; zero-initialized inactive lanes). */
export function emitUnboxedRecordUnionValue(
  host: LlvmEmitterContext,
  expr: IrExpr,
  layout: RecordUnionLayout,
): string {
  const B = host.B;
  switch (expr.kind) {
    case "unionWrap": {
      const arm = layout.arms[expr.tag];
      if (!arm) {
        throw new InternalCompilerError(
          `llvm emitter bug: invalid tag ${expr.tag} for unboxed union ${layout.unionId}`,
        );
      }
      if (arm.unit !== null) {
        if (expr.value.type.kind === "void") host.emitExpr(expr.value);
        const agg = B.tmp();
        B.line(`${agg} = insertvalue ${layout.llType} zeroinitializer, i32 ${expr.tag}, 0`);
        return agg;
      }
      if (expr.value.kind !== "recordLit") {
        throw new InternalCompilerError(
          `llvm emitter bug: expected recordLit in unboxed unionWrap for ${layout.unionId}`,
        );
      }
      // Evaluate every field in JS source order FIRST so a throwing later
      // field releases earlier refcounted fields through the statement frame.
      const evaluated = new Map<string, LlValue>();
      const words = new Map<string, string>();
      for (const field of expr.value.fields) {
        if (arm.fieldByName.get(field.name)?.kind !== "u64") {
          evaluated.set(field.name, host.emitExpr(field.value));
          continue;
        }
        // The value is a UInt64; its operands need not be (`BigInt.asUintN(64,
        // x / y)`). Only a tree of UInt64s is evaluated in 64 bits: any other
        // is a BigInt the frame releases, narrowed here.
        words.set(
          field.name,
          readsOnlyUInt64(host, field.value)
            ? emitUInt64(host, field.value)
            : unboxUInt64(host, host.emitExpr(field.value).name),
        );
      }
      // All fields succeeded: transfer ownership of refcounted fields into the
      // returned register struct.
      for (const f of arm.ptrFields) {
        const val = evaluated.get(f.name)!;
        host.toFrame(val);
      }

      let agg = B.tmp();
      B.line(`${agg} = insertvalue ${layout.llType} zeroinitializer, i32 ${expr.tag}, 0`);

      if (layout.hasBools) {
        let maskVal: string | null = null;
        for (const f of arm.fields) {
          if (f.kind !== "bool") continue;
          const v = evaluated.get(f.name)!;
          const z = B.tmp();
          B.line(`${z} = zext i1 ${v.name} to i32`);
          let shifted = z;
          if (f.slot > 0) {
            shifted = B.tmp();
            B.line(`${shifted} = shl i32 ${z}, ${f.slot}`);
          }
          if (maskVal === null) {
            maskVal = shifted;
          } else {
            const combined = B.tmp();
            B.line(`${combined} = or i32 ${maskVal}, ${shifted}`);
            maskVal = combined;
          }
        }
        if (maskVal !== null) {
          const next = B.tmp();
          B.line(
            `${next} = insertvalue ${layout.llType} ${agg}, i32 ${maskVal}, ${layout.boolsIndex}`,
          );
          agg = next;
        }
      }

      for (const f of arm.fields) {
        if (f.kind === "f64") {
          const v = evaluated.get(f.name)!;
          const bits = B.tmp();
          B.line(`${bits} = bitcast double ${v.name} to i64`);
          const next = B.tmp();
          B.line(`${next} = insertvalue ${layout.llType} ${agg}, i64 ${bits}, ${f.slot}`);
          agg = next;
        } else if (f.kind === "u64") {
          const next = B.tmp();
          B.line(
            `${next} = insertvalue ${layout.llType} ${agg}, i64 ${words.get(f.name)!}, ${f.slot}`,
          );
          agg = next;
        } else if (f.kind === "ptr") {
          const v = evaluated.get(f.name)!;
          const next = B.tmp();
          B.line(`${next} = insertvalue ${layout.llType} ${agg}, ptr ${v.name}, ${f.slot}`);
          agg = next;
        }
      }
      return agg;
    }
    case "call": {
      if (host.opensArena(expr)) {
        const slot = host.arenaSlot(expr);
        const local = host.arenas!.groups.drops.get(expr) ?? null;
        host.statementFrame().push({
          name: slot,
          type: expr.type,
          slot: true,
          arena: local === null ? "drop" : "close",
        });
        const arena = B.tmp();
        B.line(`${arena} = call ptr @scr_arena_open(ptr ${slot}, i32 ${host.arenaClosed(expr)})`);
        const res = emitCallExpr(host, expr, false, false, undefined, false, false, true);
        B.line(`call void @scr_arena_close(ptr ${arena})`);
        return res.name;
      }
      return emitCallExpr(host, expr, false, false, undefined, false, false, true).name;
    }
    case "ternary": {
      const cond = host.emitExpr(expr.cond);
      const slot = B.slot();
      B.entryAllocas.push(`${slot} = alloca ${layout.llType}`);
      const lt = B.newLabel("uru.t");
      const lf = B.newLabel("uru.f");
      const lj = B.newLabel("uru.j");
      B.condBr(cond.name, lt, lf);
      for (const [label, branch] of [
        [lt, expr.then],
        [lf, expr.else_],
      ] as const) {
        B.startBlock(label);
        host.frames.push([]);
        const v = emitUnboxedRecordUnionValue(host, branch, layout);
        B.line(`store ${layout.llType} ${v}, ptr ${slot}`);
        host.releaseTemps(host.frames.pop()!);
        B.br(lj);
      }
      B.startBlock(lj);
      const out = B.tmp();
      B.line(`${out} = load ${layout.llType}, ptr ${slot}`);
      return out;
    }
    case "varRef": {
      const slot = `%${mangleLocal(expr.localId)}`;
      const loaded = B.tmp();
      B.line(`${loaded} = load ${layout.llType}, ptr ${slot}`);
      if (!layout.hasPtrs) return loaded;
      return retainUnboxedRecordUnion(host, loaded, layout);
    }
    default:
      throw new InternalCompilerError(
        `llvm emitter bug: unsupported unboxed record-union source ${expr.kind}`,
      );
  }
}

/** Retain every active `ptr` lane of an unboxed `RecordUnionLayout` value so a
 * copy or forwarded return has its own +1 ownership. */
function retainUnboxedRecordUnion(
  host: LlvmEmitterContext,
  structVal: string,
  layout: RecordUnionLayout,
): string {
  if (!layout.hasPtrs) return structVal;
  const B = host.B;
  const tag = B.tmp();
  B.line(`${tag} = extractvalue ${layout.llType} ${structVal}, 0`);
  const join = B.newLabel("uru.ret.j");
  const armsWithPtrs = layout.arms.filter((a) => a.ptrFields.length > 0);
  if (armsWithPtrs.length === 0) return structVal;
  const labels = armsWithPtrs.map(() => B.newLabel("uru.ret.a"));
  B.terminate(
    `switch i32 ${tag}, label %${join} [ ${armsWithPtrs
      .map((a, i) => `i32 ${a.tag}, label %${labels[i]}`)
      .join(" ")} ]`,
  );
  for (let i = 0; i < armsWithPtrs.length; i++) {
    const arm = armsWithPtrs[i]!;
    B.startBlock(labels[i]!);
    for (const f of arm.ptrFields) {
      const p = B.tmp();
      B.line(`${p} = extractvalue ${layout.llType} ${structVal}, ${f.slot}`);
      host.retainFrame(p, f.type);
    }
    B.br(join);
  }
  B.startBlock(join);
  return structVal;
}

/** Release every active `ptr` lane of an unboxed `RecordUnionLayout` value.
 * Safe on `dummy` (`tag == -1`) and on unit / scalar arms (no-op). */
export function emitReleaseUnboxedRecordUnion(
  host: LlvmEmitterContext,
  structVal: string,
  layout: RecordUnionLayout,
): void {
  if (!layout.hasPtrs) return;
  const armsWithPtrs = layout.arms.filter((a) => a.ptrFields.length > 0);
  if (armsWithPtrs.length === 0) return;
  const B = host.B;
  const tag = B.tmp();
  B.line(`${tag} = extractvalue ${layout.llType} ${structVal}, 0`);
  const join = B.newLabel("uru.rel.j");
  const labels = armsWithPtrs.map(() => B.newLabel("uru.rel.a"));
  B.terminate(
    `switch i32 ${tag}, label %${join} [ ${armsWithPtrs
      .map((a, i) => `i32 ${a.tag}, label %${labels[i]}`)
      .join(" ")} ]`,
  );
  for (let i = 0; i < armsWithPtrs.length; i++) {
    const arm = armsWithPtrs[i]!;
    B.startBlock(labels[i]!);
    for (const f of arm.ptrFields) {
      const p = B.tmp();
      B.line(`${p} = extractvalue ${layout.llType} ${structVal}, ${f.slot}`);
      host.releaseFrame(p, f.type);
    }
    B.br(join);
  }
  B.startBlock(join);
}

/** Materialize an unboxed `RecordUnionLayout` aggregate into a fresh heap-boxed
 * union `ptr` (+1). Moves active `ptr` lane ownership into the newly allocated
 * record with zero extra retains. The exception dummy (`tag == -1`) yields
 * `null`. */
export function boxRecordUnion(
  host: LlvmEmitterContext,
  structVal: string,
  layout: RecordUnionLayout,
): string {
  const B = host.B;
  const tag = B.tmp();
  B.line(`${tag} = extractvalue ${layout.llType} ${structVal}, 0`);
  const join = B.newLabel("uru.box.j");
  const none = B.newLabel("uru.box.none");
  const labels = layout.arms.map(() => B.newLabel("uru.box.a"));
  B.terminate(
    `switch i32 ${tag}, label %${none} [ ${layout.arms
      .map((arm, i) => `i32 ${arm.tag}, label %${labels[i]}`)
      .join(" ")} ]`,
  );
  const incoming: string[] = [];
  for (let i = 0; i < layout.arms.length; i++) {
    const arm = layout.arms[i]!;
    B.startBlock(labels[i]!);
    let boxed: string;
    if (arm.unit !== null) {
      boxed = host.unitInstanceRef(layout.unionId, arm.tag);
    } else {
      const shapeId = arm.shapeId!;
      const rec = B.tmp();
      B.line(`${rec} = call ptr @${mangleRecordNew(shapeId)}()`);
      let boolsWord: string | null = null;
      if (layout.hasBools && arm.fields.some((f) => f.kind === "bool")) {
        boolsWord = B.tmp();
        B.line(`${boolsWord} = extractvalue ${layout.llType} ${structVal}, ${layout.boolsIndex}`);
      }
      for (const f of arm.fields) {
        const { ptr, type, inline } = host.recordFieldPtr(rec, shapeId, f.name);
        if (f.kind === "f64") {
          const bits = B.tmp();
          const d = B.tmp();
          B.line(`${bits} = extractvalue ${layout.llType} ${structVal}, ${f.slot}`);
          B.line(`${d} = bitcast i64 ${bits} to double`);
          host.storeField(ptr, type, d, inline);
        } else if (f.kind === "bool") {
          let shifted = boolsWord!;
          if (f.slot > 0) {
            shifted = B.tmp();
            B.line(`${shifted} = lshr i32 ${boolsWord!}, ${f.slot}`);
          }
          const b = B.tmp();
          B.line(`${b} = trunc i32 ${shifted} to i1`);
          host.storeField(ptr, type, b, inline);
        } else if (f.kind === "u64") {
          // The heap record holds a BigInt: box the lane once, and the store
          // takes the new object's count.
          const word = B.tmp();
          const big = B.tmp();
          host.declare(`declare ptr @scr_bigint_from_mag64(i64, i1 zeroext)`);
          B.line(`${word} = extractvalue ${layout.llType} ${structVal}, ${f.slot}`);
          B.line(`${big} = call ptr @scr_bigint_from_mag64(i64 ${word}, i1 zeroext false)`);
          host.storeField(ptr, type, big, inline);
        } else {
          const p = B.tmp();
          B.line(`${p} = extractvalue ${layout.llType} ${structVal}, ${f.slot}`);
          host.storeField(ptr, type, p, inline);
        }
      }
      boxed = host.unionNewOwned(layout.unionId, arm.tag, {
        name: rec,
        type: { kind: "record", shapeId },
      });
    }
    incoming.push(`[ ${boxed}, %${B.currentLabel()} ]`);
    B.br(join);
  }
  B.startBlock(none);
  incoming.push(`[ null, %${none} ]`);
  B.br(join);
  B.startBlock(join);
  const out = B.tmp();
  B.line(`${out} = phi ptr ${incoming.join(", ")}`);
  return out;
}

/** Extract a single field from an unboxed local slot (`ptr` to `alloca layout.llType`). */
function loadFieldFromSlot(
  host: LlvmEmitterContext,
  slot: string,
  layout: RecordUnionLayout,
  loc: RecordUnionFieldLoc,
  borrow: boolean,
): LlValue {
  const B = host.B;
  if (loc.kind === "f64") {
    const p = B.tmp();
    const bits = B.tmp();
    const d = B.tmp();
    B.line(`${p} = getelementptr inbounds ${layout.llType}, ptr ${slot}, i32 0, i32 ${loc.slot}`);
    B.line(`${bits} = load i64, ptr ${p}`);
    B.line(`${d} = bitcast i64 ${bits} to double`);
    return { name: d, type: loc.type };
  }
  if (loc.kind === "bool") {
    const p = B.tmp();
    const word = B.tmp();
    B.line(
      `${p} = getelementptr inbounds ${layout.llType}, ptr ${slot}, i32 0, i32 ${layout.boolsIndex}`,
    );
    B.line(`${word} = load i32, ptr ${p}`);
    let shifted = word;
    if (loc.slot > 0) {
      shifted = B.tmp();
      B.line(`${shifted} = lshr i32 ${word}, ${loc.slot}`);
    }
    const b = B.tmp();
    B.line(`${b} = trunc i32 ${shifted} to i1`);
    return { name: b, type: loc.type };
  }
  if (loc.kind === "u64")
    return boxUInt64(host, loadWordFromSlot(host, slot, layout, loc), loc.type);
  const p = B.tmp();
  const ptrVal = B.tmp();
  B.line(`${p} = getelementptr inbounds ${layout.llType}, ptr ${slot}, i32 0, i32 ${loc.slot}`);
  B.line(`${ptrVal} = load ptr, ptr ${p}`);
  if (borrow) return { name: ptrVal, type: loc.type };
  return host.own({ name: host.retainFrame(ptrVal, loc.type), type: loc.type });
}

/** Extract a single field from an SSA aggregate value `structVal`. */
function extractFieldFromValue(
  host: LlvmEmitterContext,
  structVal: string,
  layout: RecordUnionLayout,
  loc: RecordUnionFieldLoc,
): LlValue {
  const B = host.B;
  if (loc.kind === "f64") {
    const bits = B.tmp();
    const d = B.tmp();
    B.line(`${bits} = extractvalue ${layout.llType} ${structVal}, ${loc.slot}`);
    B.line(`${d} = bitcast i64 ${bits} to double`);
    return { name: d, type: loc.type };
  }
  if (loc.kind === "bool") {
    const word = B.tmp();
    B.line(`${word} = extractvalue ${layout.llType} ${structVal}, ${layout.boolsIndex}`);
    let shifted = word;
    if (loc.slot > 0) {
      shifted = B.tmp();
      B.line(`${shifted} = lshr i32 ${word}, ${loc.slot}`);
    }
    const b = B.tmp();
    B.line(`${b} = trunc i32 ${shifted} to i1`);
    return { name: b, type: loc.type };
  }
  if (loc.kind === "u64") {
    const word = B.tmp();
    B.line(`${word} = extractvalue ${layout.llType} ${structVal}, ${loc.slot}`);
    return boxUInt64(host, word, loc.type);
  }
  const ptrVal = B.tmp();
  B.line(`${ptrVal} = extractvalue ${layout.llType} ${structVal}, ${loc.slot}`);
  return host.own({ name: host.retainFrame(ptrVal, loc.type), type: loc.type });
}

/** Emit `unionDisc` (`r.ok`, `r.kind`) directly against an unboxed local or
 * direct `recordUnion` producer call. Returns `null` if not unboxed. */
export function emitUnboxedUnionDisc(
  host: LlvmEmitterContext,
  e: ExprOf<"unionDisc">,
): LlValue | null {
  const B = host.B;

  const uniformFieldLoc = (layout: RecordUnionLayout): RecordUnionFieldLoc | null => {
    if (layout.hasUnitArm) return null;
    let shared: RecordUnionFieldLoc | null = null;
    for (const arm of layout.arms) {
      const f = arm.fieldByName.get(e.field);
      if (!f) return null;
      if (shared === null) shared = f;
      else if (shared.kind !== f.kind || shared.slot !== f.slot) return null;
    }
    return shared;
  };

  if (e.value.kind === "varRef") {
    const layout = host.unboxedRecordUnionLocals.get(e.value.localId);
    if (!layout || layout.unionId !== e.unionId) return null;
    const slot = `%${mangleLocal(e.value.localId)}`;
    const shared = uniformFieldLoc(layout);
    if (shared !== null) {
      return loadFieldFromSlot(host, slot, layout, shared, false);
    }
    const tagPtr = B.tmp();
    const tag = B.tmp();
    B.line(`${tagPtr} = getelementptr inbounds ${layout.llType}, ptr ${slot}, i32 0, i32 0`);
    B.line(`${tag} = load i32, ptr ${tagPtr}`);
    const ty = host.llType(e.type);
    const outSlot = B.slot();
    B.entryAllocas.push(`${outSlot} = alloca ${ty}`);
    const join = B.newLabel("ud.uru.j");
    const bad = B.newLabel("ud.uru.bad");
    const recArms = layout.arms.filter((a) => a.shapeId !== null && a.fieldByName.has(e.field));
    const labels = recArms.map(() => B.newLabel("ud.uru.a"));
    B.terminate(
      `switch i32 ${tag}, label %${bad} [ ${recArms
        .map((a, i) => `i32 ${a.tag}, label %${labels[i]}`)
        .join(" ")} ]`,
    );
    for (let i = 0; i < recArms.length; i++) {
      const arm = recArms[i]!;
      B.startBlock(labels[i]!);
      const val = loadFieldFromSlot(host, slot, layout, arm.fieldByName.get(e.field)!, false);
      if (isRefCounted(e.type)) host.toFrame(val);
      B.line(`store ${ty} ${val.name}, ptr ${outSlot}`);
      B.br(join);
    }
    B.startBlock(bad);
    host.needBadTag();
    B.line(`call void @sc_bad_tag()`);
    B.terminate("unreachable");
    B.startBlock(join);
    const loaded = B.tmp();
    B.line(`${loaded} = load ${ty}, ptr ${outSlot}`);
    return host.own({ name: loaded, type: e.type });
  }

  if (e.value.kind === "call") {
    const layout = host.int32Abis.get(e.value.callee)?.recordUnion;
    if (!layout || layout.unionId !== e.unionId) return null;
    const structVal = emitUnboxedRecordUnionValue(host, e.value, layout);
    const shared = uniformFieldLoc(layout);
    if (shared !== null) {
      const val = extractFieldFromValue(host, structVal, layout, shared);
      emitReleaseUnboxedRecordUnion(host, structVal, layout);
      return val;
    }
    const tag = B.tmp();
    B.line(`${tag} = extractvalue ${layout.llType} ${structVal}, 0`);
    const ty = host.llType(e.type);
    const outSlot = B.slot();
    B.entryAllocas.push(`${outSlot} = alloca ${ty}`);
    const join = B.newLabel("ud.uruc.j");
    const bad = B.newLabel("ud.uruc.bad");
    const recArms = layout.arms.filter((a) => a.shapeId !== null && a.fieldByName.has(e.field));
    const labels = recArms.map(() => B.newLabel("ud.uruc.a"));
    B.terminate(
      `switch i32 ${tag}, label %${bad} [ ${recArms
        .map((a, i) => `i32 ${a.tag}, label %${labels[i]}`)
        .join(" ")} ]`,
    );
    for (let i = 0; i < recArms.length; i++) {
      const arm = recArms[i]!;
      B.startBlock(labels[i]!);
      const val = extractFieldFromValue(host, structVal, layout, arm.fieldByName.get(e.field)!);
      if (isRefCounted(e.type)) host.toFrame(val);
      B.line(`store ${ty} ${val.name}, ptr ${outSlot}`);
      B.br(join);
    }
    B.startBlock(bad);
    emitReleaseUnboxedRecordUnion(host, structVal, layout);
    host.needBadTag();
    B.line(`call void @sc_bad_tag()`);
    B.terminate("unreachable");
    B.startBlock(join);
    emitReleaseUnboxedRecordUnion(host, structVal, layout);
    const loaded = B.tmp();
    B.line(`${loaded} = load ${ty}, ptr ${outSlot}`);
    return host.own({ name: loaded, type: e.type });
  }

  return null;
}

/** Emit `unionIsTag` directly against an unboxed local or direct `recordUnion` call. */
export function emitUnboxedUnionIsTag(
  host: LlvmEmitterContext,
  e: ExprOf<"unionIsTag">,
): LlValue | null {
  const B = host.B;
  if (e.value.kind === "varRef") {
    const layout = host.unboxedRecordUnionLocals.get(e.value.localId);
    if (!layout || layout.unionId !== e.unionId) return null;
    const slot = `%${mangleLocal(e.value.localId)}`;
    const tagPtr = B.tmp();
    const tag = B.tmp();
    const cmp = B.tmp();
    B.line(`${tagPtr} = getelementptr inbounds ${layout.llType}, ptr ${slot}, i32 0, i32 0`);
    B.line(`${tag} = load i32, ptr ${tagPtr}`);
    B.line(`${cmp} = icmp ${e.negated ? "ne" : "eq"} i32 ${tag}, ${e.tag}`);
    return { name: cmp, type: e.type };
  }
  if (e.value.kind === "call") {
    const layout = host.int32Abis.get(e.value.callee)?.recordUnion;
    if (!layout || layout.unionId !== e.unionId) return null;
    const structVal = emitUnboxedRecordUnionValue(host, e.value, layout);
    const tag = B.tmp();
    const cmp = B.tmp();
    B.line(`${tag} = extractvalue ${layout.llType} ${structVal}, 0`);
    emitReleaseUnboxedRecordUnion(host, structVal, layout);
    B.line(`${cmp} = icmp ${e.negated ? "ne" : "eq"} i32 ${tag}, ${e.tag}`);
    return { name: cmp, type: e.type };
  }
  return null;
}

/** Emit `unionTagSet` (`isTag(r, a) || isTag(r, b) ...`) directly against an
 * unboxed local. Returns `null` if `localId` is not unboxed. */
export function emitUnboxedUnionTagSet(
  host: LlvmEmitterContext,
  unionId: string,
  localId: string,
  tags: ReadonlySet<number>,
): string | null {
  const layout = host.unboxedRecordUnionLocals.get(localId);
  if (!layout || layout.unionId !== unionId) return null;
  const B = host.B;
  const slot = `%${mangleLocal(localId)}`;
  const tagPtr = B.tmp();
  const tag = B.tmp();
  B.line(`${tagPtr} = getelementptr inbounds ${layout.llType}, ptr ${slot}, i32 0, i32 0`);
  B.line(`${tag} = load i32, ptr ${tagPtr}`);
  const yes = B.newLabel("utags.y");
  const no = B.newLabel("utags.n");
  const join = B.newLabel("utags.j");
  const cases = [...tags].map((t) => `i32 ${t}, label %${yes}`);
  B.terminate(`switch i32 ${tag}, label %${no} [ ${cases.join(" ")} ]`);
  B.startBlock(yes);
  B.br(join);
  B.startBlock(no);
  B.br(join);
  B.startBlock(join);
  const out = B.tmp();
  B.line(`${out} = phi i1 [ true, %${yes} ], [ false, %${no} ]`);
  return out;
}

interface UnboxedField {
  narrowed: NarrowedLocalRef;
  layout: RecordUnionLayout;
  loc: RecordUnionFieldLoc;
}

/** The lane `e` reads when its object is an unboxed local narrowed to one
 * arm, or null. Emits nothing. */
function matchUnboxedField(host: LlvmEmitterContext, e: ExprOf<"recordGet">): UnboxedField | null {
  const narrowed = matchNarrowedLocalRef(e.obj);
  if (narrowed === null) return null;
  const layout = host.unboxedRecordUnionLocals.get(narrowed.localId);
  if (!layout || layout.unionId !== narrowed.unionId) return null;
  const arm = layout.arms[narrowed.tag];
  if (!arm || arm.shapeId !== e.shapeId) return null;
  const loc = arm.fieldByName.get(e.field);
  return loc ? { narrowed, layout, loc } : null;
}

/** Whether `e` reads a UInt64 lane of an unboxed local: its value is an
 * `i64` that emitUnboxedUInt64Get yields without boxing. */
export function isUnboxedUInt64Get(host: LlvmEmitterContext, e: ExprOf<"recordGet">): boolean {
  return matchUnboxedField(host, e)?.loc.kind === "u64";
}

/** The `i64` of a UInt64 lane (isUnboxedUInt64Get holds for `e`). */
export function emitUnboxedUInt64Get(host: LlvmEmitterContext, e: ExprOf<"recordGet">): string {
  const { narrowed, layout, loc } = matchUnboxedField(host, e)!;
  return loadWordFromSlot(host, emitUnboxedFieldGuards(host, narrowed, layout), layout, loc);
}

function loadWordFromSlot(
  host: LlvmEmitterContext,
  slot: string,
  layout: RecordUnionLayout,
  loc: RecordUnionFieldLoc,
): string {
  const B = host.B;
  const p = B.tmp();
  const word = B.tmp();
  B.line(`${p} = getelementptr inbounds ${layout.llType}, ptr ${slot}, i32 0, i32 ${loc.slot}`);
  B.line(`${word} = load i64, ptr ${p}`);
  return word;
}

/** Emit `recordGet(unionNarrow(varRef(L), unionId, tag), shapeId, field)` (and
 * checked narrow ternaries) directly from an unboxed local's stack slot.
 * When `borrow` is `true`, refcounted fields are borrowed without retaining
 * (sound only when `L` is never reassigned). */
export function emitUnboxedRecordGet(
  host: LlvmEmitterContext,
  e: ExprOf<"recordGet">,
  borrow: boolean,
): LlValue | null {
  const field = matchUnboxedField(host, e);
  if (field === null) return null;
  const { narrowed, layout, loc } = field;
  if (borrow && loc.kind === "ptr" && host.unboxedRecordUnionWritten.has(narrowed.localId)) {
    return null;
  }
  return loadFieldFromSlot(
    host,
    emitUnboxedFieldGuards(host, narrowed, layout),
    layout,
    loc,
    borrow,
  );
}

/** Emits the checks a read of an arm's field makes against the local's
 * tag, and returns the local's slot. */
function emitUnboxedFieldGuards(
  host: LlvmEmitterContext,
  narrowed: NarrowedLocalRef,
  layout: RecordUnionLayout,
): string {
  const B = host.B;
  const slot = `%${mangleLocal(narrowed.localId)}`;
  const tagPtr = B.tmp();
  const actualTag = B.tmp();
  B.line(`${tagPtr} = getelementptr inbounds ${layout.llType}, ptr ${slot}, i32 0, i32 0`);
  B.line(`${actualTag} = load i32, ptr ${tagPtr}`);

  if (narrowed.checkedThrow !== undefined) {
    const cond = narrowed.checkedThrow.cond;
    const isMatch = B.tmp();
    B.line(`${isMatch} = icmp ${cond.negated ? "ne" : "eq"} i32 ${actualTag}, ${cond.tag}`);
    const fail = B.newLabel("uru.chk.bad");
    const ok = B.newLabel("uru.chk.ok");
    if (narrowed.checkedThrow.throwOnTrue) B.condBr(isMatch, fail, ok);
    else B.condBr(isMatch, ok, fail);
    B.startBlock(fail);
    host.emitExpr(narrowed.checkedThrow.throwExpr);
    if (!B.isTerminated()) B.br(ok);
    B.startBlock(ok);
  }

  // Emit the standard union narrow guard against the register tag (folds away
  // at -O3 when dominated by the discriminant check).
  const guardOk = B.tmp();
  if (layout.arms.length === 2) {
    B.line(`${guardOk} = icmp ne i32 ${actualTag}, ${1 - narrowed.tag}`);
  } else {
    B.line(`${guardOk} = icmp eq i32 ${actualTag}, ${narrowed.tag}`);
  }
  emitNarrowGuard(host, guardOk, "union");

  return slot;
}

/** Emit `toBool` against an unboxed local or direct `recordUnion` call.
 * Every record arm is truthy; unit arms (`undefined`/`null`) are falsy. */
export function emitUnboxedToBool(host: LlvmEmitterContext, e: ExprOf<"toBool">): LlValue | null {
  const B = host.B;
  const tagIsTruthy = (tag: string, layout: RecordUnionLayout): string => {
    if (!layout.hasUnitArm) return "true";
    let res: string | null = null;
    for (const arm of layout.arms) {
      if (arm.unit === null) continue;
      const ne = B.tmp();
      B.line(`${ne} = icmp ne i32 ${tag}, ${arm.tag}`);
      if (res === null) res = ne;
      else {
        const both = B.tmp();
        B.line(`${both} = and i1 ${res}, ${ne}`);
        res = both;
      }
    }
    return res ?? "true";
  };

  if (e.operand.kind === "varRef") {
    const layout = host.unboxedRecordUnionLocals.get(e.operand.localId);
    if (!layout) return null;
    if (!layout.hasUnitArm) return { name: "true", type: e.type };
    const slot = `%${mangleLocal(e.operand.localId)}`;
    const tagPtr = B.tmp();
    const tag = B.tmp();
    B.line(`${tagPtr} = getelementptr inbounds ${layout.llType}, ptr ${slot}, i32 0, i32 0`);
    B.line(`${tag} = load i32, ptr ${tagPtr}`);
    return { name: tagIsTruthy(tag, layout), type: e.type };
  }

  if (e.operand.kind === "call") {
    const layout = host.int32Abis.get(e.operand.callee)?.recordUnion;
    if (!layout) return null;
    const structVal = emitUnboxedRecordUnionValue(host, e.operand, layout);
    const tag = B.tmp();
    B.line(`${tag} = extractvalue ${layout.llType} ${structVal}, 0`);
    emitReleaseUnboxedRecordUnion(host, structVal, layout);
    return { name: tagIsTruthy(tag, layout), type: e.type };
  }

  return null;
}
