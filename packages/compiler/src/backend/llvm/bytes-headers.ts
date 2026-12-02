/* Typed-array header fields read once at a speculative loop's entry.
 *
 * A view's length, data pointer and shared storage are set at construction
 * and never change, and a view held by a const local or a parameter that
 * the loop does not rebind is the same view in every iteration. The entry
 * reads those fields once, and every element access in the loop's copies
 * (the ordinary copy, the fast copy and the copy a failed check resumes in)
 * uses the values. No header read is then left inside the copies for LLVM's
 * load PRE to move ahead of the fast copy's exits: such a move keeps the
 * fast loop's first iteration in the loop, with the checks that one
 * iteration of it makes redundant. */
import type { IrExpr, IrFunction, IrStmt } from "../../ir/ir.js";
import { everyStmt, everyStmtList } from "../../ir/traverse.js";
import { emitBytesData, emitBytesHeaderLength, emitBytesSharedStorage } from "./expr-bytes.js";
import type { LlEmitter } from "./emitter.js";

export interface BytesHeader {
  length: string;
  data: string;
  /** The view's shared storage (worker programs only). */
  shared: string | null;
}

export interface BytesHeaderScope {
  /** The function the scope's values belong to. */
  fn: string;
  locals: ReadonlyMap<string, BytesHeader>;
  /** Hoisted headers for readonly TypedArray/DataView fields on unrebound
   * object parameters/const locals, keyed by `${objLocalId}\0${className}\0${field}`. */
  fields: ReadonlyMap<string, BytesHeader>;
  /** The header of each receiver value read from one of `locals` or `fields`. */
  values: Map<string, BytesHeader>;
}

type FieldReceiverRef = Extract<IrExpr, { kind: "fieldGet" }>;

function hoistFieldHeaders(
  emitter: LlEmitter,
  fieldRefs: ReadonlyMap<string, FieldReceiverRef>,
  rebound: ReadonlySet<string>,
  scope: string | IrStmt,
  parameters: ReadonlySet<string>,
): Map<string, BytesHeader> {
  const fields = new Map<string, BytesHeader>();
  const rw = emitter.referenceWrites;
  if (fieldRefs.size === 0 || rw === null || emitter.inConstructor) return fields;
  const writes = typeof scope === "string" ? rw.summary(scope) : rw.stmt(scope);
  const loopScope = typeof scope !== "string";
  for (const [key, ref] of fieldRefs) {
    if (ref.obj.kind !== "varRef") continue;
    const id = ref.obj.localId;
    if (rebound.has(id)) continue;
    if (!loopScope && !emitter.currentCheckFree && !emitter.constructionOnlyField(ref)) continue;
    if (rw.conflicts([rw.fieldKey(ref.className, ref.field)], writes)) continue;
    const objLocal = emitter.currentLocals.get(id);
    if (objLocal === undefined || objLocal.boxed === true || objLocal.type.kind !== "object") {
      continue;
    }
    if (objLocal.mutable && !parameters.has(id) && !emitter.isInitializedRefLocal(id)) continue;
    const B = emitter.B;
    const obj = B.tmp();
    B.line(`${obj} = load ptr, ptr ${emitter.binding(id).slot}${emitter.slotAlias(id)}`);
    const { ptr, type, inline } = emitter.classFieldPtr(
      obj,
      ref.className,
      ref.field,
      "compressed",
    );
    if (inline || type.kind !== "bytes") continue;
    const view = emitter.loadField(ptr, type, false);
    fields.set(key, {
      length: emitBytesHeaderLength(emitter, view),
      data: emitBytesData(emitter, view),
      shared: emitter.mod.workers ? emitBytesSharedStorage(emitter, view) : null,
    });
  }
  return fields;
}

/** Reads the header fields of the views `loop` accesses through a const
 * local or a parameter it does not rebind (or a readonly class field on one),
 * at the current block, which must dominate every copy of the loop. Null when
 * there are none. */
export function emitLoopBytesHeaders(
  emitter: LlEmitter,
  loop: IrStmt,
  parameters: ReadonlySet<string>,
  outer: BytesHeaderScope | null = null,
): BytesHeaderScope | null {
  // A program whose JavaScript resizes, grows or detaches a buffer, or a
  // function that can reach `experimental.updateExternalBytesView`: the
  // entry's header reads would outlive a call inside the loop that changed
  // them, so every element access reloads its own header.
  if (emitter.currentBytesHeadersMutable) return null;
  const activeOuter = outer !== null && outer.fn === emitter.currentFunctionName ? outer : null;
  const receivers = new Set<string>();
  const fieldReceivers = new Map<string, FieldReceiverRef>();
  const rebound = new Set<string>();
  const receiver = (e: IrExpr): void => {
    if (e.kind === "varRef") {
      receivers.add(e.localId);
    } else if (e.kind === "fieldGet" && e.type.kind === "bytes" && e.obj.kind === "varRef") {
      const key = `${e.obj.localId}\0${e.className}\0${e.field}`;
      if (!activeOuter?.fields.has(key)) fieldReceivers.set(key, e);
    }
  };
  everyStmt(loop, {
    expr: (e) => {
      if (e.kind === "bytesIntrinsic") receiver(e.receiver);
      else if (
        e.kind === "libCall" &&
        (e.fn === "bigint.dataViewGet" ||
          e.fn === "bigint.dataViewSet" ||
          e.fn === "bigint.bufferRead" ||
          e.fn === "bigint.bufferWrite") &&
        e.args[0] !== undefined
      ) {
        receiver(e.args[0]);
      } else if (e.kind === "assignExpr" || e.kind === "incDec") rebound.add(e.localId);
      return true;
    },
    stmt: (s) => {
      if (s.kind === "bytesSet") receiver(s.arr);
      else if (s.kind === "assign" || s.kind === "forOf" || s.kind === "varDecl")
        rebound.add(s.localId);
      else if (s.kind === "tryCatch" && s.catchLocalId !== null) rebound.add(s.catchLocalId);
      return true;
    },
  });
  const locals = new Map<string, BytesHeader>();
  const rw = emitter.referenceWrites;
  let loopWrites: ReturnType<NonNullable<typeof rw>["stmt"]> | undefined;
  for (const id of receivers) {
    if (rebound.has(id) || activeOuter?.locals.has(id)) continue;
    const local = emitter.currentLocals.get(id);
    if (local !== undefined) {
      if (local.boxed === true || local.tdz === true || local.type.kind !== "bytes") continue;
      if (local.mutable && !parameters.has(id) && !emitter.isInitializedRefLocal(id)) continue;
      if (emitter.integerLoopBindings.has(id) || emitter.int32Locals.has(id)) continue;
    } else {
      const global = emitter.mod.globals?.find((g) => g.id === id);
      if (
        global === undefined ||
        global.tdz === true ||
        global.initFlag !== undefined ||
        global.type.kind !== "bytes" ||
        emitter.currentFunctionName === emitter.mod.entry ||
        emitter.currentFunctionName.startsWith("%init.") ||
        rw === null
      )
        continue;
      loopWrites ??= rw.stmt(loop);
      if (rw.conflicts([`g:${id}`], loopWrites)) continue;
    }
    const B = emitter.B;
    const view = B.tmp();
    B.line(`${view} = load ptr, ptr ${emitter.binding(id).slot}${emitter.slotAlias(id)}`);
    locals.set(id, {
      length: emitBytesHeaderLength(emitter, view),
      data: emitBytesData(emitter, view),
      shared: emitter.mod.workers ? emitBytesSharedStorage(emitter, view) : null,
    });
  }
  const fields = hoistFieldHeaders(emitter, fieldReceivers, rebound, loop, parameters);
  if (locals.size === 0 && fields.size === 0) return activeOuter;
  if (activeOuter === null) {
    return { fn: emitter.currentFunctionName, locals, fields, values: new Map() };
  }
  return {
    fn: emitter.currentFunctionName,
    locals: new Map([...activeOuter.locals, ...locals]),
    fields: new Map([...activeOuter.fields, ...fields]),
    values: new Map(activeOuter.values),
  };
}

/** Hoists `%ScrBytes` header loads (length + data pointer) at function entry
 * for every unreassigned `bytes` parameter and readonly class-field TypedArray
 * on an unreassigned object parameter (e.g. `this.buckets`) so inner loops
 * never reload header fields. */
export function emitFunctionBytesHeaders(
  emitter: LlEmitter,
  fn: IrFunction,
): BytesHeaderScope | null {
  // An in-bounds proof proves no header stability: when buffers in this
  // function can resize, grow, detach, or update externally, never hoist
  // header loads across calls.
  if (emitter.currentBytesHeadersMutable) return null;
  const paramIds = new Set(fn.params.map((p) => p.localId));
  const bytesParamSet = new Set(
    fn.params.filter((p) => p.type.kind === "bytes").map((p) => p.localId),
  );
  const accessedBytesParams = new Set<string>(emitter.currentCheckFree ? bytesParamSet : []);
  const fieldReceivers = new Map<string, FieldReceiverRef>();
  const rebound = new Set<string>();
  const recordReceiver = (e: IrExpr): void => {
    if (e.kind === "varRef" && bytesParamSet.has(e.localId)) {
      accessedBytesParams.add(e.localId);
    } else if (
      e.kind === "fieldGet" &&
      e.type.kind === "bytes" &&
      e.obj.kind === "varRef" &&
      paramIds.has(e.obj.localId)
    ) {
      const key = `${e.obj.localId}\0${e.className}\0${e.field}`;
      fieldReceivers.set(key, e);
    }
  };
  everyStmtList(fn.body, {
    expr: (e) => {
      if (e.kind === "bytesIntrinsic") {
        recordReceiver(e.receiver);
        if (e.method === "setFrom" && e.args[0] !== undefined) recordReceiver(e.args[0]);
      } else if (
        e.kind === "libCall" &&
        (e.fn === "bigint.dataViewGet" ||
          e.fn === "bigint.dataViewSet" ||
          e.fn === "bigint.bufferRead" ||
          e.fn === "bigint.bufferWrite") &&
        e.args[0] !== undefined
      ) {
        recordReceiver(e.args[0]);
      } else if (e.kind === "assignExpr" || e.kind === "incDec") rebound.add(e.localId);
      return true;
    },
    stmt: (s) => {
      if (s.kind === "bytesSet") recordReceiver(s.arr);
      else if (s.kind === "assign" || s.kind === "forOf" || s.kind === "varDecl")
        rebound.add(s.localId);
      else if (s.kind === "tryCatch" && s.catchLocalId !== null) rebound.add(s.catchLocalId);
      return true;
    },
  });
  const locals = new Map<string, BytesHeader>();
  for (const id of accessedBytesParams) {
    if (rebound.has(id)) continue;
    const local = emitter.currentLocals.get(id);
    if (local === undefined || local.boxed === true || local.type.kind !== "bytes") continue;
    const B = emitter.B;
    const view = B.tmp();
    B.line(`${view} = load ptr, ptr ${emitter.binding(id).slot}${emitter.slotAlias(id)}`);
    locals.set(id, {
      length: emitBytesHeaderLength(emitter, view),
      data: emitBytesData(emitter, view),
      shared: emitter.mod.workers ? emitBytesSharedStorage(emitter, view) : null,
    });
  }
  const fields = hoistFieldHeaders(emitter, fieldReceivers, rebound, fn.name, paramIds);
  if (locals.size === 0 && fields.size === 0) return null;
  return { fn: emitter.currentFunctionName, locals, fields, values: new Map() };
}
