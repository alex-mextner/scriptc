/* Exact DataView windows.
 *
 * `new DataView(x.buffer, x.byteOffset, x.byteLength)` over a Uint8Array
 * binding x (bytesIntrinsic dataViewNew of x with x's own byteOffset and
 * byteLength) views exactly x's bytes: the runtime gives it x's data
 * pointer, length and shared storage (scr_dataview_new). Every DataView
 * operation in DATA_VIEW_READS reads only those three fields of its
 * receiver (scr_dataview_get/set, the 64-bit accessors, byteOffset as
 * data - backing->data, buffer as the backing's handle), so on x itself it
 * answers, writes and throws exactly as on the view. A binding of such a
 * window is therefore initialized with x: the view is never built, and its
 * reads and writes go through x's header.
 *
 * That holds only while nothing can tell the binding's value from a view of
 * its own. Every use of the binding is a DataView operation, or an argument
 * of a direct call of a synchronous program function whose parameter is used
 * the same way. Parameter facts are solved over the call graph
 * optimistically: a parameter qualifies until one of its uses, or a callee
 * it is passed to, does not. Anything else keeps the view: an identity
 * comparison, a return, a store, a capture, a conversion to a
 * checked-dynamic value, an indirect, virtual or runtime callee.
 *
 * A program whose buffers can be resized or detached
 * (IrModule.bytesHeadersMutable) keeps every view: there a DataView's bounds
 * and liveness are its own, not x's. */
import {
  type IrBytesIntrinsicMethod,
  type IrExpr,
  type IrFunction,
  type IrModule,
  type IrStmt,
} from "./ir.js";
import { hasExternalBytesViewMutation } from "./bytes-header-mutators.js";
import { writtenLocals } from "./callback-specialization.js";
import { type IrNodeIndex, type IrNodeKind, lacksNode } from "./node-index.js";
import { everyExprChild, everyStmtChild, transformStmtList } from "./traverse.js";

/** DataView operations whose receiver they read only for its data, length
 * and shared storage. */
const DATA_VIEW_READS: ReadonlySet<IrBytesIntrinsicMethod> = new Set<IrBytesIntrinsicMethod>([
  "byteLength",
  "byteOffset",
  "buffer",
  "dvGetUint8",
  "dvGetInt8",
  "dvGetUint16",
  "dvGetInt16",
  "dvGetUint32",
  "dvGetInt32",
  "dvGetFloat16",
  "dvGetFloat32",
  "dvGetFloat64",
  "dvGetBigUint64Number",
  "dvGetBigInt64Number",
  "dvSetUint8",
  "dvSetInt8",
  "dvSetUint16",
  "dvSetInt16",
  "dvSetUint32",
  "dvSetInt32",
  "dvSetFloat16",
  "dvSetFloat32",
  "dvSetFloat64",
]);

/** The 64-bit DataView accessors, whose receiver is their first argument. */
const DATA_VIEW_WIDE_ACCESSES: ReadonlySet<string> = new Set([
  "bigint.dataViewGet",
  "bigint.dataViewSet",
]);

const WINDOW_KINDS: readonly IrNodeKind[] = ["bytesIntrinsic"];

type Node = IrExpr | IrStmt;
type SourceRef = IrExpr & { kind: "varRef" };

/** The Uint8Array binding an exact window views, or null. */
function windowSource(e: IrExpr): SourceRef | null {
  if (e.kind !== "bytesIntrinsic" || e.method !== "dataViewNew" || e.args.length !== 2) return null;
  const source = e.receiver;
  if (source.kind !== "varRef" || source.type.kind !== "bytes" || source.type.elem !== "u8")
    return null;
  const own = (arg: IrExpr, method: IrBytesIntrinsicMethod): boolean =>
    arg.kind === "bytesIntrinsic" &&
    arg.method === method &&
    arg.receiver.kind === "varRef" &&
    arg.receiver.localId === source.localId;
  return own(e.args[0]!, "byteOffset") && own(e.args[1]!, "byteLength") ? source : null;
}

/** A parameter, by its function and position. */
interface Parameter {
  fn: string;
  index: number;
}

const key = (p: Parameter): string => `${p.fn}#${p.index}`;

/** How `fn` uses binding `id`: null when some use could tell its value from
 * a view of its own, otherwise the parameters it is passed to. */
function usesOf(fn: IrFunction, id: string, written: ReadonlySet<string>): Parameter[] | null {
  const local = fn.locals.find((l) => l.id === id);
  if (local === undefined || local.boxed === true || written.has(id)) return null;
  const passed: Parameter[] = [];
  let declarations = 0;
  let ok = true;
  const use = (node: IrExpr, parent: Node | undefined): boolean => {
    if (parent?.kind === "bytesIntrinsic")
      return parent.receiver === node && DATA_VIEW_READS.has(parent.method);
    if (parent?.kind === "libCall")
      return parent.args[0] === node && DATA_VIEW_WIDE_ACCESSES.has(parent.fn);
    if (parent?.kind === "call") {
      passed.push({ fn: parent.callee, index: parent.args.indexOf(node) });
      return true;
    }
    return false;
  };
  const visit = (node: Node, parent: Node | undefined, statement: boolean): boolean => {
    if (statement) {
      const stmt = node as IrStmt;
      if (stmt.kind === "varDecl" && stmt.localId === id) declarations++;
    } else {
      const expr = node as IrExpr;
      if (expr.kind === "varRef" && expr.localId === id) return (ok = use(expr, parent));
      if ((expr.kind === "closure" || expr.kind === "classRef") && expr.captures?.includes(id))
        return (ok = false);
    }
    const expr = (child: IrExpr): boolean => visit(child, node, false);
    const stmt = (child: IrStmt): boolean => visit(child, node, true);
    return statement
      ? everyStmtChild(node as IrStmt, expr, stmt)
      : everyExprChild(node as IrExpr, expr, stmt);
  };
  for (const stmt of fn.body) if (!visit(stmt, undefined, true)) break;
  return ok && declarations <= 1 ? passed : null;
}

/** Rewrites each exact window binding that only DataView operations read
 * and write to hold the array it views. `nodes`, an index of `mod`, lets
 * the pass skip functions that hold no window. */
export function shareDataViewWindows(mod: IrModule, nodes?: IrNodeIndex): IrModule {
  if (mod.bytesHeadersMutable === true || hasExternalBytesViewMutation(mod)) return mod;
  const scan = nodes?.scan(WINDOW_KINDS);
  const isWindow = (node: Node, statement: boolean): boolean =>
    !statement && windowSource(node as IrExpr) !== null;
  const candidates = mod.functions.filter(
    (fn) => !fn.async && fn.generator === undefined && !lacksNode(fn, scan, isWindow),
  );
  if (candidates.length === 0) return mod;
  const byName = new Map(mod.functions.map((fn) => [fn.name, fn]));
  const written = writtenLocals(mod, nodes);
  const none: ReadonlySet<string> = new Set();
  const usesIn = (fn: IrFunction, id: string): Parameter[] | null =>
    usesOf(fn, id, written.get(fn.name) ?? none);

  /** Parameters known to qualify (true) or not (false). */
  const solved = new Map<string, boolean>();
  /** Whether every parameter in `roots` qualifies. The parameters they reach
   * are explored once; a parameter that does not qualify then disqualifies
   * every parameter that passes its value on to it. */
  const qualify = (roots: readonly Parameter[]): boolean => {
    const pending = new Map<string, { ok: boolean; passes: string[] }>();
    const stack = [...roots];
    while (stack.length > 0) {
      const p = stack.pop()!;
      const k = key(p);
      if (solved.has(k) || pending.has(k)) continue;
      const fn = byName.get(p.fn);
      const param = fn?.params[p.index];
      const passed =
        fn === undefined ||
        fn.async ||
        fn.generator !== undefined ||
        param === undefined ||
        param.type.kind !== "bytes" ||
        param.type.elem !== "u8"
          ? null
          : usesIn(fn, param.localId);
      pending.set(k, { ok: passed !== null, passes: (passed ?? []).map(key) });
      if (passed !== null) stack.push(...passed);
    }
    const passedBy = new Map<string, string[]>();
    const failed: string[] = [];
    for (const [k, fact] of pending) {
      if (fact.passes.some((n) => solved.get(n) === false)) fact.ok = false;
      if (!fact.ok) failed.push(k);
      for (const n of fact.passes) {
        const by = passedBy.get(n);
        if (by === undefined) passedBy.set(n, [k]);
        else by.push(k);
      }
    }
    while (failed.length > 0) {
      for (const by of passedBy.get(failed.pop()!) ?? []) {
        const fact = pending.get(by)!;
        if (!fact.ok) continue;
        fact.ok = false;
        failed.push(by);
      }
    }
    for (const [k, fact] of pending) solved.set(k, fact.ok);
    return roots.every((p) => solved.get(key(p)) === true);
  };

  const rewritten = new Map<string, IrFunction>();
  for (const fn of candidates) {
    const sources = new Map<string, SourceRef>();
    const visit = (stmt: IrStmt): void => {
      if (stmt.kind === "varDecl" && stmt.init !== null) {
        const source = windowSource(stmt.init);
        const local = fn.locals.find((l) => l.id === stmt.localId);
        const passed =
          source !== null && local?.type.kind === "bytes" && local.type.elem === "u8"
            ? usesIn(fn, stmt.localId)
            : null;
        if (source !== null && passed !== null && qualify(passed))
          sources.set(stmt.localId, source);
      }
      everyStmtChild(
        stmt,
        () => true,
        (child) => (visit(child), true),
      );
    };
    fn.body.forEach(visit);
    if (sources.size === 0) continue;
    const body = transformStmtList(fn.body, {
      expr: (e) => e,
      stmt: (s) => {
        if (s.kind !== "varDecl" || s.init === null) return s;
        const source = sources.get(s.localId);
        if (source === undefined) return s;
        return {
          ...s,
          init: { kind: "varRef", localId: source.localId, type: source.type, loc: s.init.loc },
        };
      },
    });
    rewritten.set(fn.name, { ...fn, body });
  }
  if (rewritten.size === 0) return mod;
  return { ...mod, functions: mod.functions.map((fn) => rewritten.get(fn.name) ?? fn) };
}
