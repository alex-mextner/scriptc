/* Second-class borrowed views (ffi-manifest.ts format 8).
 *
 * A call of an FFI binding whose return is `borrowed-bytes` answers a
 * Uint8Array over native memory its owner argument names. The memory is
 * the leaf's: it is valid until the call of the binding's `released_by`
 * with the same owner value. Such a view, a view derived from it
 * (`subarray`, `buffer`, a DataView) and a closure that captures it are
 * second-class: they may be read, written through, passed down and
 * returned to the caller, which the owner outlives. They are never
 *
 * - stored in a field (SC5005), a collection (SC5006) or a module binding
 *   (SC5007);
 * - live across an await (SC5008) or a yield (SC5009): a resumable frame
 *   would keep a position in memory the leaf has released;
 * - captured by a closure that is stored or retained (SC5010);
 * - used after the release of their owner in the same function (SC5011);
 * - passed where the compiler cannot show the value is not kept (SC5012):
 *   a library function, a function value, a method that may be
 *   overridden, a conversion to a checked-dynamic value, a thrown
 *   exception, or the result of an async function or generator.
 *
 * What a scriptc function does with a parameter, and a closure body with a
 * binding it captures, is a fact solved over the whole program,
 * optimistically, as backend/llvm/frame-escapes.ts solves its parameter
 * facts: every parameter keeps nothing until a use shows otherwise. A call
 * passes a view on to a parameter's fact; a function that returns a view
 * (its own borrow or a parameter) makes its call a source of that view.
 *
 * Liveness across an await, a yield and a release is the order of the
 * function's statements, walked once with the locals a view reached: an
 * event marks those locals dead, a later read of one is the finding, and a
 * new definition makes the local live again. A release kills the views of
 * its family whose owner argument is the same never-reassigned local or
 * the same literal, and every view whose owner either side cannot name: a
 * release under another owner the check cannot tell apart refuses the use,
 * and the runtime's detach (scr_ffi_borrow_detach) is the backstop for
 * what no single body shows.
 *
 * The check runs only in a program whose manifest has a borrowed-bytes
 * binding; every other program is untouched. */
import { basename } from "node:path";
import * as ts from "../ts7/adapter.js";
import {
  isFfiBorrowedReturn,
  isFfiCallbackParam,
  isFfiContextParam,
  type IrExpr,
  type IrFfiImport,
  type IrFunction,
  type IrStmt,
  type IrType,
  type SrcLoc,
} from "../../ir/ir.js";
import { indexOfNode, same, transparent } from "../../ir/analysis.js";
import { everyExprChild, everyStmtChild } from "../../ir/traverse.js";
import {
  borrowedViewDiag,
  type BorrowedViewEscape,
  type ScrDiagnostic,
} from "../../diagnostics/diagnostic.js";
import type { Lowerer } from "./lowerer.js";

/** One borrowing call: the binding, its release, and its owner argument as
 * a key (`l:<local>` for a never-reassigned local, `n:<value>` for a
 * literal), or null when the check cannot name it. */
interface Borrow {
  binding: string;
  releasedBy: string;
  owner: string | null;
  /** The binding's call, which may be inside a function that returns it. */
  loc: SrcLoc;
  /** The call in this body that made the view. */
  site: SrcLoc;
}

/** Where a value a local holds came from: a borrow of this body, or the
 * parameter or captured binding of this function whose fact it decides. */
type Source =
  | { kind: "borrow"; borrow: Borrow }
  | { kind: "param"; index: number }
  | { kind: "capture"; id: string };

/** How a value escapes. `what` completes "the view … is <what>". */
interface Finding {
  escape: BorrowedViewEscape;
  what: string;
}

/** A borrow a function returns, re-made at each call: its owner is the
 * call's argument `ownerParam` when the borrow's owner was that parameter. */
interface ReturnedBorrow {
  binding: string;
  releasedBy: string;
  ownerParam: number | null;
  loc: SrcLoc;
}

interface Facts {
  params: Map<string, Map<number, Finding>>;
  captures: Map<string, Map<string, Finding>>;
  returnsParams: Map<string, Set<number>>;
  returnsBorrows: Map<string, ReturnedBorrow[]>;
}

interface Context {
  lowerer: Lowerer;
  imports: ReadonlyMap<string, IrFfiImport>;
  /** Release bindings, by name. */
  releases: ReadonlySet<string>;
  fns: ReadonlyMap<string, IrFunction>;
  facts: Facts;
  /** The diagnostics of the reporting walk, by escape site and borrow. */
  report: Map<string, ScrDiagnostic> | null;
  /** Whether a walk changed a fact; the solve repeats until none does. */
  changed: boolean;
  /** Whether the program calls a release binding. */
  releaseCalled: boolean;
}

/** A local a release, an await or a yield made dead, and the sources of the
 * views it held that the event ended. */
interface Dead {
  finding: Finding;
  sources: readonly Source[];
}
type State = Map<string, Dead> | null;

interface Target {
  labels: readonly string[] | undefined;
  kind: "loop" | "switch" | "block";
  breaks: State[];
  continues: State[];
}

interface Parent {
  node: IrExpr | IrStmt;
  stmt: boolean;
}

const NONE: readonly Source[] = [];

/** Types that hold no reference: a view read into one is a copy. */
const SCALAR_KINDS: ReadonlySet<IrType["kind"]> = new Set([
  "f64",
  "bool",
  "string",
  "bigint",
  "void",
  "undefinedT",
  "nullT",
]);

/** Bytes methods whose result is a new copy rather than the receiver's
 * storage. */
const BYTES_COPY_METHODS: ReadonlySet<string> = new Set(["slice", "toReversed", "with", "toArray"]);

/** Array methods that only compare their arguments. */
const ARRAY_READ_METHODS: ReadonlySet<string> = new Set([
  "includes",
  "indexOf",
  "lastIndexOf",
  "indexEq",
]);

function carries(type: IrType): boolean {
  return !SCALAR_KINDS.has(type.kind);
}

/** The view a node makes a view of (`subarray`, `.buffer`, a DataView or a
 * typed array over a buffer), which it aliases; null for every other node. */
function derivedView(e: IrExpr | IrStmt): IrExpr | null {
  if (e.kind === "bytesIntrinsic")
    return carries(e.type) && !BYTES_COPY_METHODS.has(e.method) ? e.receiver : null;
  if (e.kind === "libCall" && e.fn.startsWith("arrayBuffer.view")) return e.args[0] ?? null;
  return null;
}

/** Refuses each escape of a borrowed view, and answers whether the program
 * calls a release binding: its view headers then change under a call
 * (IrModule.bytesHeadersMutable). */
export function refuseBorrowedViewEscapes(
  lowerer: Lowerer,
  functions: readonly IrFunction[],
): boolean {
  const releases = new Set<string>();
  for (const entry of lowerer.ffiImports) {
    if (isFfiBorrowedReturn(entry.returns)) releases.add(entry.returns.borrowedBytes.releasedBy);
  }
  if (releases.size === 0) return false;
  const context: Context = {
    lowerer,
    imports: new Map(lowerer.ffiImports.map((entry) => [entry.name, entry])),
    releases,
    fns: new Map(functions.map((fn) => [fn.name, fn])),
    facts: {
      params: new Map(),
      captures: new Map(),
      returnsParams: new Map(),
      returnsBorrows: new Map(),
    },
    report: null,
    changed: true,
    releaseCalled: false,
  };
  while (context.changed) {
    context.changed = false;
    for (const fn of functions) new FunctionCheck(context, fn).run();
  }
  context.report = new Map();
  for (const fn of functions) new FunctionCheck(context, fn).run();
  for (const diagnostic of context.report.values()) lowerer.pushDiag(diagnostic);
  return context.releaseCalled;
}

class FunctionCheck {
  private readonly localSources = new Map<string, Source[]>();
  private readonly borrows = new Map<IrExpr, Source[]>();
  /** Locals and parameters that are bound once and never reassigned. */
  private readonly stable = new Set<string>();
  private readonly captured: ReadonlySet<string>;
  private readonly targets: Target[] = [];
  private readonly name: string;

  constructor(
    private readonly context: Context,
    private readonly fn: IrFunction,
  ) {
    this.captured = new Set((fn.captures ?? []).map((capture) => capture.localId));
    this.name = fn.sourceName ?? fn.displayName ?? fn.name;
  }

  run(): void {
    this.bindSources();
    if (this.localSources.size === 0 && !this.mayBorrow()) return;
    this.walkEscapes();
    const entry: State = new Map();
    // A generator's body runs only when it is first resumed: everything
    // its parameters and captures hold is kept across that suspension.
    if (this.fn.generator !== undefined) {
      const finding: Finding = {
        escape: "yield",
        what: `kept by generator '${this.name}' until it is resumed`,
      };
      for (const [id, sources] of this.localSources) {
        if (sources.some((source) => source.kind !== "borrow")) entry.set(id, { finding, sources });
      }
    }
    this.runList(this.fn.body, entry);
  }

  /** Whether the body can produce a view without one reaching a local:
   * `sink(lockedView(h))` is still a use to check. A body that cannot
   * still notes its release calls, which the liveness walk notes otherwise. */
  private mayBorrow(): boolean {
    let found = false;
    const visitExpr = (e: IrExpr): boolean => {
      if (e.kind === "ffiCall" && this.context.releases.has(e.import))
        this.context.releaseCalled = true;
      if (this.sourcesOf(e).length > 0) found = true;
      return !found && everyExprChild(e, visitExpr, visitStmt);
    };
    const visitStmt = (s: IrStmt): boolean => !found && everyStmtChild(s, visitExpr, visitStmt);
    for (const stmt of this.fn.body) if (!visitStmt(stmt)) break;
    return found;
  }

  /* ── sources ─────────────────────────────────────────────────────────── */

  private bindSources(): void {
    const defs: { id: string; value: IrExpr }[] = [];
    const declared = new Map<string, number>();
    const assigned = new Set<string>();
    const visitExpr = (e: IrExpr): boolean => {
      if (e.kind === "assignExpr") {
        assigned.add(e.localId);
        defs.push({ id: e.localId, value: e.value });
      } else if (e.kind === "incDec") assigned.add(e.localId);
      return everyExprChild(e, visitExpr, visitStmt);
    };
    const visitStmt = (s: IrStmt): boolean => {
      if (s.kind === "varDecl") {
        declared.set(s.localId, (declared.get(s.localId) ?? 0) + 1);
        if (s.init !== null) defs.push({ id: s.localId, value: s.init });
      } else if (s.kind === "assign") {
        if (s.initializes !== true) assigned.add(s.localId);
        defs.push({ id: s.localId, value: s.value });
      }
      return everyStmtChild(s, visitExpr, visitStmt);
    };
    for (const stmt of this.fn.body) visitStmt(stmt);
    for (const local of this.fn.locals) {
      if (local.boxed !== true && !assigned.has(local.id) && (declared.get(local.id) ?? 0) <= 1)
        this.stable.add(local.id);
    }
    for (const param of this.fn.params) {
      if (!assigned.has(param.localId)) this.stable.add(param.localId);
    }

    this.fn.params.forEach((param, index) => {
      if (carries(param.type)) this.localSources.set(param.localId, [{ kind: "param", index }]);
    });
    for (const capture of this.fn.captures ?? []) {
      if (carries(capture.type))
        this.localSources.set(capture.localId, [{ kind: "capture", id: capture.localId }]);
    }
    for (let changed = true; changed;) {
      changed = false;
      for (const def of defs) {
        if (def.id.startsWith("%g.")) continue;
        const sources = this.sourcesOf(def.value);
        if (sources.length === 0) continue;
        let list = this.localSources.get(def.id);
        if (list === undefined) this.localSources.set(def.id, (list = []));
        for (const source of sources) {
          if (!list.includes(source)) {
            list.push(source);
            changed = true;
          }
        }
      }
    }
  }

  /** The views the value of `e` can be. */
  private sourcesOf(e: IrExpr): readonly Source[] {
    switch (e.kind) {
      case "varRef":
        return this.localSources.get(e.localId) ?? NONE;
      case "ffiCall":
      case "call": {
        const borrows = this.borrowsOf(e);
        const passed =
          e.kind === "call" ? this.context.facts.returnsParams.get(e.callee) : undefined;
        if (passed === undefined || passed.size === 0) return borrows;
        const out: Source[] = [...borrows];
        for (const index of passed) {
          const arg = e.args[index];
          if (arg !== undefined) out.push(...this.sourcesOf(arg));
        }
        return out;
      }
      case "closure": {
        const out: Source[] = [];
        for (const id of e.captures) out.push(...(this.localSources.get(id) ?? NONE));
        return out;
      }
      case "assignExpr":
        return this.sourcesOf(e.value);
      case "bytesIntrinsic":
      case "libCall": {
        const of = derivedView(e);
        return of === null ? NONE : this.sourcesOf(of);
      }
      default: {
        let out: Source[] | null = null;
        everyExprChild(
          e,
          (child) => {
            if (transparent(child, e)) {
              const sources = this.sourcesOf(child);
              if (sources.length > 0) (out ??= []).push(...sources);
            }
            return true;
          },
          () => true,
        );
        return out ?? NONE;
      }
    }
  }

  /** The borrows a call makes: a borrowed-bytes FFI call's own, or those a
   * called function returns, owned by this call's arguments. Made once per
   * node, so a borrow is one identity throughout this walk. */
  private borrowsOf(e: IrExpr & { kind: "ffiCall" | "call" }): Source[] {
    const cached = this.borrows.get(e);
    if (cached !== undefined) return cached;
    const made: Source[] = [];
    const borrow = (binding: string, releasedBy: string, arg: IrExpr | undefined, loc: SrcLoc) =>
      made.push({
        kind: "borrow",
        borrow: {
          binding,
          releasedBy,
          owner: arg === undefined ? null : this.ownerKey(arg),
          loc,
          site: e.loc,
        },
      });
    if (e.kind === "ffiCall") {
      const entry = this.context.imports.get(e.import);
      if (entry !== undefined && isFfiBorrowedReturn(entry.returns)) {
        const { owner, releasedBy } = entry.returns.borrowedBytes;
        borrow(entry.name, releasedBy, e.args[sourceIndex(entry, owner)], e.loc);
      }
    } else {
      for (const returned of this.context.facts.returnsBorrows.get(e.callee) ?? []) {
        const arg = returned.ownerParam === null ? undefined : e.args[returned.ownerParam];
        borrow(returned.binding, returned.releasedBy, arg, returned.loc);
      }
    }
    this.borrows.set(e, made);
    return made;
  }

  private ownerKey(e: IrExpr): string | null {
    if (e.kind === "numLit") return `n:${e.value}`;
    if (e.kind === "varRef" && this.stable.has(e.localId)) return `l:${e.localId}`;
    return null;
  }

  /* ── escapes ─────────────────────────────────────────────────────────── */

  private walkEscapes(): void {
    const visitExpr = (e: IrExpr, parent: Parent | undefined): void => {
      this.useSite(e, parent);
      const here: Parent = { node: e, stmt: false };
      everyExprChild(
        e,
        (child) => {
          visitExpr(child, here);
          return true;
        },
        (child) => {
          visitStmt(child);
          return true;
        },
      );
    };
    const visitStmt = (s: IrStmt): void => {
      const here: Parent = { node: s, stmt: true };
      everyStmtChild(
        s,
        (child) => {
          visitExpr(child, here);
          return true;
        },
        (child) => {
          visitStmt(child);
          return true;
        },
      );
    };
    for (const stmt of this.fn.body) visitStmt(stmt);
  }

  private useSite(e: IrExpr, parent: Parent | undefined): void {
    if (e.kind === "closure") {
      // What the closure's body does with each binding it captures.
      const facts = this.context.facts.captures.get(e.fnName);
      for (const id of e.captures) {
        const finding = facts?.get(id);
        const sources = this.localSources.get(id);
        if (finding === undefined || sources === undefined) continue;
        this.apply(
          { escape: finding.escape, what: `captured by a closure in which it is ${finding.what}` },
          sources,
          e.loc,
        );
      }
    }
    if (parent !== undefined && !parent.stmt && this.passesOn(parent.node, e)) return;
    const sources = this.sourcesOf(e);
    if (sources.length === 0) return;
    const finding = this.classify(parent, e, sources);
    if (finding === null) return;
    const loc = parent !== undefined && "loc" in parent.node ? parent.node.loc : e.loc;
    // A closure that captures a view is second-class with it (02 §4.2).
    const closure =
      this.closureValue(e) && !["await", "yield", "released"].includes(finding.escape);
    this.apply(
      closure
        ? { escape: "closure", what: `captured by a closure that is ${finding.what}` }
        : finding,
      sources,
      loc,
    );
  }

  /** Whether `e`'s value is a function: its type is one, a union of
   * functions and units, or a wrap that passes one on. */
  private closureValue(e: IrExpr): boolean {
    if (e.type.kind === "func") return true;
    if (e.type.kind === "union") {
      const arms = this.context.lowerer.unions.get(e.type.unionId)?.arms ?? [];
      if (
        arms.some((arm) => arm.kind === "func") &&
        arms.every((arm) => arm.kind === "func" || !carries(arm))
      )
        return true;
    }
    let found = false;
    everyExprChild(
      e,
      (child) => {
        if (transparent(child, e) && this.closureValue(child)) found = true;
        return !found;
      },
      () => true,
    );
    return found;
  }

  /** Whether `parent`'s own value is `child`'s view, so its use decides. */
  private passesOn(parent: IrExpr | IrStmt, child: IrExpr): boolean {
    return transparent(child, parent) || derivedView(parent) === child;
  }

  /** How the use of `child` by `parent` keeps the view, or null when it
   * does not. */
  private classify(
    at: Parent | undefined,
    child: IrExpr,
    sources: readonly Source[],
  ): Finding | null {
    if (at === undefined) return null;
    const parent = at.node;
    switch (parent.kind) {
      case "assign":
      case "assignExpr":
        if (!same(parent.value, child)) return null;
        if (parent.localId.startsWith("%g."))
          return {
            escape: "module",
            what: `stored in module binding '${parent.localId.slice(parent.localId.lastIndexOf(".") + 1)}'`,
          };
        if (this.captured.has(parent.localId))
          return { escape: "closure", what: "stored by a closure in a binding it captures" };
        return null;
      case "fieldSet":
      case "recordSet":
        return same(parent.value, child)
          ? { escape: "field", what: `stored in field '${parent.field}'` }
          : null;
      case "recordKeySet":
        return same(parent.value, child) ? { escape: "field", what: "stored in a field" } : null;
      case "recordLit": {
        const field = parent.fields.find((entry) => same(entry.value, child));
        return {
          escape: "field",
          what: `stored in field '${field?.name ?? "?"}' of an object literal`,
        };
      }
      case "arrayLit":
        return { escape: "collection", what: "stored in an array" };
      case "arraySet":
        return same(parent.value, child)
          ? { escape: "collection", what: "stored in an array" }
          : null;
      case "arrIntrinsic":
        return same(parent.receiver, child) || ARRAY_READ_METHODS.has(parent.method)
          ? null
          : { escape: "collection", what: `stored in an array by '${parent.method}'` };
      case "mapIntrinsic":
        return same(parent.receiver, child) || ["get", "has", "delete"].includes(parent.method)
          ? null
          : { escape: "collection", what: "stored in a Map" };
      case "setIntrinsic":
        return same(parent.receiver, child) || ["has", "delete"].includes(parent.method)
          ? null
          : { escape: "collection", what: "stored in a Set" };
      case "mapNew":
        return { escape: "collection", what: "stored in a Map" };
      case "setNew":
        return { escape: "collection", what: "stored in a Set" };
      case "return":
        return this.returned(sources);
      case "throw":
        return { escape: "retained", what: "thrown, and an exception may be kept anywhere" };
      case "awaitExpr":
      case "awaitUnionExpr":
        return { escape: "await", what: `awaited at ${this.position(parent.loc)}` };
      case "yieldExpr":
        return { escape: "yield", what: `yielded at ${this.position(parent.loc)}` };
      case "call":
        return this.passed(parent.callee, indexOfNode(parent.args, child), parent.callee);
      case "new":
        return this.passed(
          `%${parent.className}.constructor`,
          indexOfNode(parent.args, child) + 1,
          `new ${parent.className}`,
        );
      case "ffiCall":
        return this.passedToNative(parent, child);
      case "callValue":
        return same(parent.callee, child)
          ? null
          : { escape: "retained", what: "passed to a function value, which may keep it" };
      case "virtualCall":
        return {
          escape: "retained",
          what: `passed to method '${parent.method}', which an override may keep`,
        };
      case "libCall":
        return {
          escape: "retained",
          what: `passed to the library function '${parent.fn}', which may keep it`,
        };
      case "intrinsic":
        return parent.name.startsWith("console.")
          ? null
          : { escape: "retained", what: `passed to '${parent.name}', which may keep it` };
      case "dynFrom":
      case "dynObjLit":
      case "dynArrLit":
      case "dynCall":
      case "dynInvoke":
        return {
          escape: "retained",
          what: "converted to a checked-dynamic value, which may be kept anywhere",
        };
      case "bytesIntrinsic":
      case "bytesSet":
      case "forOf":
      case "exprStmt":
      case "varDecl":
        return null;
      default:
        if (at.stmt || !("type" in parent) || !carries(parent.type)) return null;
        return {
          escape: "retained",
          what: `used by '${parent.kind}', which the compiler cannot show does not keep it`,
        };
    }
  }

  /** A `return` of a view: the caller's own when this is a plain function
   * (the owner outlives the call); kept by the promise or the generator
   * otherwise. */
  private returned(sources: readonly Source[]): Finding | null {
    if (this.fn.async === true)
      return {
        escape: "retained",
        what: `returned from async function '${this.name}', whose promise keeps it`,
      };
    if (this.fn.generator !== undefined)
      return {
        escape: "retained",
        what: `returned from generator '${this.name}', whose result keeps it`,
      };
    const facts = this.context.facts;
    for (const source of sources) {
      if (source.kind === "param") {
        let set = facts.returnsParams.get(this.fn.name);
        if (set === undefined) facts.returnsParams.set(this.fn.name, (set = new Set()));
        if (!set.has(source.index)) {
          set.add(source.index);
          this.context.changed = true;
        }
      } else if (source.kind === "borrow") {
        const { borrow } = source;
        const ownerParam =
          borrow.owner === null
            ? null
            : this.fn.params.findIndex((param) => `l:${param.localId}` === borrow.owner);
        const returned: ReturnedBorrow = {
          binding: borrow.binding,
          releasedBy: borrow.releasedBy,
          ownerParam: ownerParam === null || ownerParam < 0 ? null : ownerParam,
          loc: borrow.loc,
        };
        let list = facts.returnsBorrows.get(this.fn.name);
        if (list === undefined) facts.returnsBorrows.set(this.fn.name, (list = []));
        if (
          !list.some(
            (entry) =>
              entry.loc === returned.loc &&
              entry.ownerParam === returned.ownerParam &&
              entry.binding === returned.binding,
          )
        ) {
          list.push(returned);
          this.context.changed = true;
        }
      }
    }
    return null;
  }

  /** Argument `index` of a call of scriptc function `callee`: what the
   * callee's body does with that parameter. */
  private passed(callee: string, index: number, display: string): Finding | null {
    const target = this.context.fns.get(callee);
    if (target === undefined)
      return { escape: "retained", what: `passed to '${display}', which may keep it` };
    const finding = this.context.facts.params.get(callee)?.get(index);
    if (finding === undefined) return null;
    const name = target.sourceName ?? target.displayName ?? display;
    return { escape: finding.escape, what: `passed to '${name}', where it is ${finding.what}` };
  }

  /** An FFI argument: a bytes span is borrowed only for the call, and so is
   * a callback of lifetime `call`; a retained callback is kept. */
  private passedToNative(parent: IrExpr & { kind: "ffiCall" }, child: IrExpr): Finding | null {
    const entry = this.context.imports.get(parent.import);
    if (entry === undefined)
      return { escape: "retained", what: `passed to the host callback '${parent.import}'` };
    const params = entry.params.filter((param) => !isFfiContextParam(param));
    const param = params[indexOfNode(parent.args, child)];
    if (param !== undefined && isFfiCallbackParam(param) && param.callback.lifetime === "retained")
      return { escape: "retained", what: `kept by the native function '${entry.name}'` };
    return null;
  }

  private apply(finding: Finding, sources: readonly Source[], loc: SrcLoc): void {
    const facts = this.context.facts;
    for (const source of sources) {
      switch (source.kind) {
        case "borrow": {
          const report = this.context.report;
          if (report === null) break;
          const { borrow } = source;
          // One finding per borrowing call and escape: a view read twice
          // after one await is one defect.
          const key = `${borrow.site.file}\0${borrow.site.start}\0${finding.escape}`;
          if (!report.has(key))
            report.set(
              key,
              borrowedViewDiag(
                finding.escape,
                `'${borrow.binding}(…)' at ${this.position(borrow.loc)}`,
                `is ${finding.what}`,
                loc,
              ),
            );
          break;
        }
        case "param": {
          let map = facts.params.get(this.fn.name);
          if (map === undefined) facts.params.set(this.fn.name, (map = new Map()));
          if (!map.has(source.index)) {
            map.set(source.index, finding);
            this.context.changed = true;
          }
          break;
        }
        case "capture": {
          let map = facts.captures.get(this.fn.name);
          if (map === undefined) facts.captures.set(this.fn.name, (map = new Map()));
          if (!map.has(source.id)) {
            map.set(source.id, finding);
            this.context.changed = true;
          }
          break;
        }
      }
    }
  }

  private position(loc: SrcLoc): string {
    const file = this.context.lowerer.program.getSourceFile(loc.file);
    if (file === undefined) return basename(loc.file);
    return `${basename(loc.file)}:${ts.getLineAndCharacterOfPosition(file, loc.start).line + 1}`;
  }

  /* ── liveness: await, yield, release ─────────────────────────────────── */

  private runList(stmts: readonly IrStmt[], state: State): State {
    let s = state;
    for (const stmt of stmts) {
      if (s === null) return null;
      s = this.runStmt(stmt, s);
    }
    return s;
  }

  private runStmt(stmt: IrStmt, state: State): State {
    if (state === null) return null;
    let s: State = state;
    switch (stmt.kind) {
      case "varDecl":
        if (stmt.init !== null) s = this.evalExpr(stmt.init, s);
        s?.delete(stmt.localId);
        return s;
      case "assign":
        s = this.evalExpr(stmt.value, s);
        s?.delete(stmt.localId);
        return s;
      case "if": {
        s = this.evalExpr(stmt.cond, s);
        if (s === null) return null;
        const then = this.runList(stmt.then, new Map(s));
        const otherwise = stmt.else_ === null ? s : this.runList(stmt.else_, new Map(s));
        return join(then, otherwise);
      }
      case "while":
        return this.runLoop(
          stmt.labels,
          s,
          (x) => this.evalExpr(stmt.cond, x),
          stmt.body,
          null,
          false,
        );
      case "doWhile":
        return this.runLoop(
          stmt.labels,
          s,
          (x) => this.evalExpr(stmt.cond, x),
          stmt.body,
          null,
          true,
        );
      case "for": {
        if (stmt.init !== null) s = this.runStmt(stmt.init, s);
        const cond = stmt.cond;
        return this.runLoop(
          stmt.labels,
          s,
          cond === null ? null : (x) => this.evalExpr(cond, x),
          stmt.body,
          stmt.update,
          false,
        );
      }
      case "forOf": {
        s = this.evalExpr(stmt.iterable, s);
        const local = stmt.localId;
        return this.runLoop(
          stmt.labels,
          s,
          (x) => {
            x?.delete(local);
            return x;
          },
          stmt.body,
          null,
          false,
        );
      }
      case "block": {
        const target: Target = { labels: stmt.labels, kind: "block", breaks: [], continues: [] };
        this.targets.push(target);
        const end = this.runList(stmt.body, s);
        this.targets.pop();
        return joinAll(end, target.breaks);
      }
      case "switch": {
        s = this.evalExpr(stmt.disc, s);
        for (const entry of stmt.cases) if (entry.test !== null) s = this.evalExpr(entry.test, s);
        if (s === null) return null;
        const target: Target = { labels: stmt.labels, kind: "switch", breaks: [], continues: [] };
        this.targets.push(target);
        let fall: State = null;
        for (const entry of stmt.cases) fall = this.runList(entry.body, join(new Map(s), fall));
        this.targets.pop();
        const exit = stmt.cases.some((entry) => entry.test === null) ? fall : join(fall, s);
        return joinAll(exit, target.breaks);
      }
      case "return":
        if (stmt.value !== null) this.evalExpr(stmt.value, s);
        return null;
      case "throw":
        this.evalExpr(stmt.value, s);
        return null;
      case "break": {
        const target = this.target(stmt.label, false);
        target?.breaks.push(s);
        return null;
      }
      case "continue": {
        const target = this.target(stmt.label, true);
        target?.continues.push(s);
        return null;
      }
      case "tryCatch": {
        const before = new Map(s);
        const tried = this.runList(stmt.tryBody, s);
        // A throw can leave the body anywhere: the handler starts from what
        // held before it or at its end.
        const thrown = join(before, tried === null ? null : new Map(tried));
        const caught =
          stmt.catchBody === null
            ? null
            : this.runList(stmt.catchBody, thrown === null ? null : new Map(thrown));
        const after = stmt.catchBody === null ? tried : join(tried, caught);
        if (stmt.finallyBody === null) return after;
        const finished = this.runList(
          stmt.finallyBody,
          join(after === null ? null : new Map(after), thrown),
        );
        return after === null ? null : finished;
      }
      case "genBindBarrier":
        return this.event(
          s,
          { escape: "yield", what: `live across the start of generator '${this.name}'` },
          null,
        );
      default:
        everyStmtChild(
          stmt,
          (child) => {
            s = this.evalExpr(child, s);
            return true;
          },
          (child) => {
            s = this.runStmt(child, s);
            return true;
          },
        );
        return s;
    }
  }

  /** A break's target: the labeled statement, or the innermost loop or
   * switch; a continue's: the labeled or innermost loop. */
  private target(label: string | undefined, continues: boolean): Target | undefined {
    for (let i = this.targets.length - 1; i >= 0; i--) {
      const target = this.targets[i]!;
      if (continues && target.kind !== "loop") continue;
      if (label !== undefined ? target.labels?.includes(label) === true : target.kind !== "block")
        return target;
    }
    return undefined;
  }

  /** A loop's states to a fixpoint: an event late in the body reaches a use
   * early in the next iteration. */
  private runLoop(
    labels: readonly string[] | undefined,
    state: State,
    head: ((s: State) => State) | null,
    body: readonly IrStmt[],
    update: IrStmt | null,
    bodyFirst: boolean,
  ): State {
    if (state === null) return null;
    let entry: Map<string, Dead> = state;
    let exit: State = null;
    for (;;) {
      const target: Target = { labels, kind: "loop", breaks: [], continues: [] };
      this.targets.push(target);
      let x: State = new Map(entry);
      if (!bodyFirst && head !== null) {
        x = head(x);
        exit = join(exit, x === null ? null : new Map(x));
      }
      x = this.runList(body, x);
      this.targets.pop();
      let back = joinAll(x, target.continues);
      if (update !== null) back = this.runStmt(update, back);
      if (bodyFirst && head !== null) {
        back = head(back);
        exit = join(exit, back === null ? null : new Map(back));
      }
      exit = joinAll(exit, target.breaks);
      const next = join(new Map(entry), back)!;
      if (next.size === entry.size) return exit;
      entry = next;
    }
  }

  private evalExpr(e: IrExpr, state: State): State {
    if (state === null) return null;
    let s: State = state;
    switch (e.kind) {
      case "varRef":
        this.read(e.localId, e.loc, s);
        return s;
      case "closure":
        for (const id of e.captures) this.read(id, e.loc, s);
        return s;
      case "ternary": {
        s = this.evalExpr(e.cond, s);
        if (s === null) return null;
        return join(this.evalExpr(e.then, new Map(s)), this.evalExpr(e.else_, new Map(s)));
      }
      case "logical":
      case "nullish": {
        s = this.evalExpr(e.left, s);
        if (s === null) return null;
        return join(new Map(s), this.evalExpr(e.right, s));
      }
      case "assignExpr":
        s = this.evalExpr(e.value, s);
        s?.delete(e.localId);
        return s;
      case "awaitExpr":
      case "awaitUnionExpr":
        s = this.evalExpr(e.value, s);
        return this.event(
          s,
          { escape: "await", what: `live across the await at ${this.position(e.loc)}` },
          null,
        );
      case "yieldExpr":
        if (e.value !== null) s = this.evalExpr(e.value, s);
        return this.event(
          s,
          { escape: "yield", what: `live across the yield at ${this.position(e.loc)}` },
          null,
        );
      case "ffiCall": {
        for (const arg of e.args) s = this.evalExpr(arg, s);
        if (!this.context.releases.has(e.import)) return s;
        this.context.releaseCalled = true;
        const owner = e.args[0];
        return this.event(
          s,
          {
            escape: "released",
            what: `used after '${e.import}(…)' at ${this.position(e.loc)} released its owner`,
          },
          { release: e.import, owner: owner === undefined ? null : this.ownerKey(owner) },
        );
      }
      default:
        everyExprChild(
          e,
          (child) => {
            s = this.evalExpr(child, s);
            return true;
          },
          (child) => {
            s = this.runStmt(child, s);
            return true;
          },
        );
        return s;
    }
  }

  /** Marks dead every local holding a view the event ends: all of them at
   * an await or a yield; at a release, the borrows of that release whose
   * owner it cannot tell apart from the released one. */
  private event(
    state: State,
    finding: Finding,
    release: { release: string; owner: string | null } | null,
  ): State {
    if (state === null) return null;
    for (const [id, sources] of this.localSources) {
      if (state.has(id)) continue;
      const ended =
        release === null
          ? sources
          : sources.filter(
              (source) =>
                source.kind === "borrow" &&
                source.borrow.releasedBy === release.release &&
                (source.borrow.owner === null ||
                  release.owner === null ||
                  source.borrow.owner === release.owner),
            );
      if (ended.length > 0) state.set(id, { finding, sources: ended });
    }
    return state;
  }

  private read(id: string, loc: SrcLoc, state: Map<string, Dead>): void {
    const dead = state.get(id);
    if (dead !== undefined) this.apply(dead.finding, dead.sources, loc);
  }
}

/** The source index of manifest parameter `abiIndex`: context entries take
 * no argument. */
function sourceIndex(entry: IrFfiImport, abiIndex: number): number {
  let index = 0;
  for (let i = 0; i < abiIndex; i++) if (!isFfiContextParam(entry.params[i]!)) index++;
  return index;
}

function join(a: State, b: State): State {
  if (a === null) return b;
  if (b === null) return a;
  for (const [id, dead] of b) if (!a.has(id)) a.set(id, dead);
  return a;
}

function joinAll(base: State, others: readonly State[]): State {
  let out = base;
  for (const other of others) out = join(out, other === null ? null : new Map(other));
  return out;
}
