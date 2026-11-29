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
 * - used after a release that may be of their owner (SC5011);
 * - passed where the compiler cannot show the value is not kept (SC5012):
 *   a library function, a function value, a method a virtual call
 *   dispatches to where the compiler cannot see every override, a native
 *   function that can call back into script, a conversion to a
 *   checked-dynamic value, a thrown exception, or the result of an async
 *   function, a generator or a function called as a value.
 *
 * What a scriptc function does with a parameter, and a closure body with a
 * binding it captures, is a fact solved over the whole program,
 * optimistically, as backend/llvm/frame-escapes.ts solves its parameter
 * facts: every parameter keeps nothing until a use shows otherwise. A call
 * passes a view on to a parameter's fact; a function that returns a view
 * (its own borrow or a parameter) makes its direct call a source of that
 * view. A virtual call whose dispatch targets are all scriptc functions
 * (VirtualTargets, as lowering fills the vtable) is a call of each of them:
 * it passes a view on to every target's parameter fact and is a source of
 * every view one of them returns.
 *
 * Liveness across an await, a yield and a release follows the function's
 * control flow, exceptional and abrupt edges included: an event marks the
 * locals holding a view it ends as dead, a later read of one is the
 * finding, and a new definition makes the local live again. A value
 * evaluated before a later operand's event and consumed after it (`use(v,
 * await x)`) is in flight across that event, and so is a value a `return`
 * hands back before a `finally` runs. A release ends every view of its
 * family and every view a parameter or capture may hold: the check does
 * not prove two owner values distinct, and the runtime's detach
 * (scr_ffi_borrow_detach) is the backstop for what no single body shows.
 *
 * The runtime registry that detaches views is per thread, so a borrowing
 * binding is refused in a program with worker threads (SC5003).
 *
 * The check runs only in a program whose manifest has a borrowed-bytes
 * binding; every other program is untouched. */
import { basename } from "node:path";
import * as ts from "../ts7/adapter.js";
import {
  isFfiBorrowedReturn,
  isFfiCallbackParam,
  type IrExpr,
  type IrFfiImport,
  type IrFunction,
  type IrStmt,
  type IrType,
  type SrcLoc,
} from "../../ir/ir.js";
import { indexOfNode, same, transparent } from "../../ir/analysis.js";
import { everyExprChild, everyStmtChild } from "../../ir/traverse.js";
import { VirtualTargets } from "../../ir/virtual-targets.js";
import {
  borrowedViewDiag,
  ffiSignatureDiag,
  type BorrowedViewEscape,
  type ScrDiagnostic,
} from "../../diagnostics/diagnostic.js";
import type { Lowerer } from "./lowerer.js";

type VirtualCall = IrExpr & { kind: "virtualCall" };

/** One borrowing call: the binding and its release. */
interface Borrow {
  binding: string;
  releasedBy: string;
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

/** A borrow a function returns, re-made at each direct call. */
interface ReturnedBorrow {
  binding: string;
  releasedBy: string;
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
  /** The scriptc functions a virtual call can run, or null when a runtime
   * class keeps its dispatch out of view. */
  dispatch: (e: VirtualCall) => readonly string[] | null;
  /** Functions called other than directly: closures, function values and
   * methods a virtual call with unseen dispatch may run. Their callers are
   * not seen. */
  valueFns: ReadonlySet<string>;
  /** The manifest registers a retained script-thread callback: any native
   * call may run it, and script there may release an owner. */
  reentrant: boolean;
  facts: Facts;
  /** The diagnostics of the reporting walk, by escape site and borrow. */
  report: Map<string, ScrDiagnostic> | null;
  /** Whether a walk changed a fact; the solve repeats until none does. */
  changed: boolean;
}

/** Per local an event made dead, each source of a view it held that an
 * event ended, with the finding of the first event that ended it. A later
 * event adds the sources it ends; a merge takes the union. The inner maps
 * are never changed once in a state, so states share them when copied. */
type Dead = ReadonlyMap<Source, Finding>;
type State = Map<string, Dead> | null;

/** An await, a yield or a release, in walk order: what it ends and the
 * finding of a use after it. A release (`release` set) ends the views of
 * its family and every parameter and capture; the others end every view. */
interface Event {
  finding: Finding;
  release: string | null;
}

interface Target {
  labels: readonly string[] | undefined;
  kind: "loop" | "switch" | "block";
  breaks: State[];
  continues: State[];
}

/** A `finally` the walk is inside: the views `return`s hand back before it
 * runs. */
interface FinallyFrame {
  /** Each `return` of a view inside the try or the catch, with the state it
   * leaves with. */
  returns: { sources: readonly Source[]; loc: SrcLoc; state: Map<string, Dead> }[];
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

/** The sources of `sources` an event ends. */
function endedBy(sources: readonly Source[], release: string | null): readonly Source[] {
  if (release === null) return sources;
  return sources.filter(
    (source) => source.kind !== "borrow" || source.borrow.releasedBy === release,
  );
}

/** Refuses each escape of a borrowed view, and answers whether the program
 * calls a release binding: its view headers then change under a call
 * (IrModule.bytesHeadersMutable). */
export function refuseBorrowedViewEscapes(
  lowerer: Lowerer,
  functions: readonly IrFunction[],
): boolean {
  const releases = new Set<string>();
  const borrowing = new Set<string>();
  for (const entry of lowerer.ffiImports) {
    if (!isFfiBorrowedReturn(entry.returns)) continue;
    borrowing.add(entry.name);
    releases.add(entry.returns.borrowedBytes.releasedBy);
  }
  if (releases.size === 0) return false;

  // A virtual call runs the implementations its static class admits, as
  // lowering fills the vtable; one whose body was not lowered has no slot
  // (moduleArtifacts), so it cannot run.
  const fns = new Map(functions.map((fn) => [fn.name, fn]));
  const virtualTargets = new VirtualTargets([...lowerer.classes.values()].map((info) => info.def));
  const dispatched = new Map<string, readonly string[] | null>();
  const dispatch = (e: VirtualCall): readonly string[] | null => {
    const key = `${e.className}\0${e.method}`;
    let targets = dispatched.get(key);
    if (targets === undefined) {
      targets =
        virtualTargets.targets(e.className, e.method)?.filter((name) => fns.has(name)) ?? null;
      dispatched.set(key, targets);
    }
    return targets;
  };

  // One walk of the program: the functions called other than directly,
  // whether a release is called, and a borrowing call in a program with
  // worker threads. A virtual call whose dispatch is out of view may run
  // any method of its name.
  const valueFns = new Set<string>();
  const virtualMethods = new Set<string>();
  let releaseCalled = false;
  let threadRefused = false;
  const visitExpr = (e: IrExpr): boolean => {
    if (e.kind === "closure") valueFns.add(e.fnName);
    else if (e.kind === "virtualCall") {
      if (dispatch(e) === null) virtualMethods.add(e.method);
    } else if (e.kind === "ffiCall") {
      if (releases.has(e.import)) releaseCalled = true;
      if (borrowing.has(e.import) && lowerer.usesWorkers && !threadRefused) {
        threadRefused = true;
        lowerer.pushDiag(
          ffiSignatureDiag(
            e.import,
            "a borrowed-bytes binding cannot be used in a program with worker threads: " +
              "a release detaches only the views of the thread that calls it",
            e.loc,
          ),
        );
      }
    }
    return everyExprChild(e, visitExpr, visitStmt);
  };
  const visitStmt = (s: IrStmt): boolean => everyStmtChild(s, visitExpr, visitStmt);
  for (const fn of functions) for (const stmt of fn.body) visitStmt(stmt);
  for (const fn of functions) {
    if (!fn.name.startsWith("%")) continue;
    const method = fn.name.slice(fn.name.lastIndexOf(".") + 1);
    if (virtualMethods.has(method)) valueFns.add(fn.name);
  }

  const context: Context = {
    lowerer,
    imports: new Map(lowerer.ffiImports.map((entry) => [entry.name, entry])),
    releases,
    fns,
    dispatch,
    valueFns,
    reentrant: lowerer.ffiImports.some((entry) =>
      entry.params.some(
        (param) =>
          isFfiCallbackParam(param) &&
          param.callback.lifetime === "retained" &&
          param.callback.invoke === "script-thread",
      ),
    ),
    facts: {
      params: new Map(),
      captures: new Map(),
      returnsParams: new Map(),
      returnsBorrows: new Map(),
    },
    report: null,
    changed: true,
  };
  while (context.changed) {
    context.changed = false;
    for (const fn of functions) new FunctionCheck(context, fn).run();
  }
  context.report = new Map();
  for (const fn of functions) new FunctionCheck(context, fn).run();
  for (const diagnostic of context.report.values()) lowerer.pushDiag(diagnostic);
  return releaseCalled;
}

class FunctionCheck {
  private readonly localSources = new Map<string, Source[]>();
  private readonly borrows = new Map<IrExpr, Source[]>();
  private readonly captured: ReadonlySet<string>;
  private readonly name: string;
  private readonly targets: Target[] = [];
  /** The events of the walk so far, in order. */
  private readonly events: Event[] = [];
  /** Per enclosing `try`, the states a throw can leave its body with. */
  private readonly handlers: State[][] = [];
  private readonly finallies: FinallyFrame[] = [];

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
        if (sources.some((source) => source.kind !== "borrow"))
          entry.set(id, new Map(sources.map((source) => [source, finding])));
      }
    }
    this.runList(this.fn.body, entry);
  }

  /** Whether the body can produce a view without one reaching a local:
   * `sink(lockedView(h))` is still a use to check. */
  private mayBorrow(): boolean {
    let found = false;
    const visitExpr = (e: IrExpr): boolean => {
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
    const visitExpr = (e: IrExpr): boolean => {
      if (e.kind === "assignExpr") defs.push({ id: e.localId, value: e.value });
      // An optional chain binds its receiver for the chainRecv reads in its body.
      else if (e.kind === "optChain") defs.push({ id: `%chain.${e.id}`, value: e.receiver });
      return everyExprChild(e, visitExpr, visitStmt);
    };
    const visitStmt = (s: IrStmt): boolean => {
      if (s.kind === "varDecl" && s.init !== null) defs.push({ id: s.localId, value: s.init });
      else if (s.kind === "assign") defs.push({ id: s.localId, value: s.value });
      return everyStmtChild(s, visitExpr, visitStmt);
    };
    for (const stmt of this.fn.body) visitStmt(stmt);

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
      case "chainRecv":
        return this.localSources.get(`%chain.${e.id}`) ?? NONE;
      case "optChain":
        return this.sourcesOf(e.body);
      case "ffiCall":
      case "call":
      case "virtualCall": {
        const borrows = this.borrowsOf(e);
        if (e.kind === "ffiCall") return borrows;
        let out: Source[] | null = null;
        for (const callee of this.callees(e)) {
          for (const index of this.context.facts.returnsParams.get(callee) ?? []) {
            const arg = e.args[index];
            if (arg !== undefined) (out ??= [...borrows]).push(...this.sourcesOf(arg));
          }
        }
        return out ?? borrows;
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

  /** The borrows a call makes: a borrowed-bytes FFI call's own, or those
   * the functions it calls return. Made once per node, so a borrow is one
   * identity throughout this walk. */
  private borrowsOf(e: IrExpr & { kind: "ffiCall" | "call" | "virtualCall" }): Source[] {
    const cached = this.borrows.get(e);
    if (cached !== undefined) return cached;
    const made: Source[] = [];
    if (e.kind === "ffiCall") {
      const entry = this.context.imports.get(e.import);
      if (entry !== undefined && isFfiBorrowedReturn(entry.returns)) {
        const { releasedBy } = entry.returns.borrowedBytes;
        made.push({
          kind: "borrow",
          borrow: { binding: entry.name, releasedBy, loc: e.loc, site: e.loc },
        });
      }
    } else {
      for (const callee of this.callees(e)) {
        for (const returned of this.context.facts.returnsBorrows.get(callee) ?? []) {
          made.push({ kind: "borrow", borrow: { ...returned, site: e.loc } });
        }
      }
    }
    this.borrows.set(e, made);
    return made;
  }

  /** The scriptc functions a call runs: a direct call's callee, a virtual
   * call's dispatch targets. A virtual call whose dispatch is out of view
   * runs none this check follows: its targets are value functions, whose
   * returns and parameters keep every view. */
  private callees(e: IrExpr & { kind: "call" | "virtualCall" }): readonly string[] {
    return e.kind === "call" ? [e.callee] : (this.context.dispatch(e) ?? []);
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
    return (
      transparent(child, parent) ||
      derivedView(parent) === child ||
      (parent.kind === "optChain" && same(parent.body, child))
    );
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
        return this.passedToNative(parent);
      case "callValue":
        return same(parent.callee, child)
          ? null
          : { escape: "retained", what: "passed to a function value, which may keep it" };
      case "virtualCall": {
        const targets = this.context.dispatch(parent);
        if (targets === null)
          return {
            escape: "retained",
            what: `passed to method '${parent.method}', which an override may keep`,
          };
        // What each method the call can run does with that parameter.
        const index = indexOfNode(parent.args, child);
        for (const target of targets) {
          const finding = this.passed(target, index, parent.method);
          if (finding !== null) return finding;
        }
        return null;
      }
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
      // The receiver is bound for the body's chainRecv reads, which decide.
      case "optChain":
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
   * called directly (the owner outlives the call); kept by the promise or
   * the generator, or out of sight of a caller that calls it as a value,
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
    if (this.context.valueFns.has(this.fn.name))
      return {
        escape: "retained",
        what: `returned from '${this.name}', which is called as a value where the compiler cannot follow the view`,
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
        const { binding, releasedBy, loc } = source.borrow;
        let list = facts.returnsBorrows.get(this.fn.name);
        if (list === undefined) facts.returnsBorrows.set(this.fn.name, (list = []));
        if (!list.some((entry) => entry.loc === loc && entry.binding === binding)) {
          list.push({ binding, releasedBy, loc });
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

  /** An FFI argument: a bytes span is borrowed only for the call. A native
   * function that takes a callback, or any native function in a program
   * that registers a retained script-thread callback, can call into script
   * while it holds the span, and script can release the owner there: the
   * detach then cannot revoke the raw pointer native code holds. */
  private passedToNative(parent: IrExpr & { kind: "ffiCall" }): Finding | null {
    const entry = this.context.imports.get(parent.import);
    if (entry === undefined)
      return { escape: "retained", what: `passed to the host callback '${parent.import}'` };
    if (entry.params.some((param) => isFfiCallbackParam(param)))
      return {
        escape: "retained",
        what: `passed to the native function '${entry.name}', which can call back into script while it holds the bytes`,
      };
    if (this.context.reentrant)
      return {
        escape: "retained",
        what: `passed to the native function '${entry.name}', which can run a retained callback into script while it holds the bytes`,
      };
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
      case "return": {
        if (stmt.value !== null) s = this.evalExpr(stmt.value, s);
        // Every enclosing `finally` runs on this state before the value is
        // handed back.
        const sources = stmt.value === null ? NONE : this.sourcesOf(stmt.value);
        if (s !== null)
          this.finallies.at(-1)?.returns.push({ sources, loc: stmt.loc, state: new Map(s) });
        return null;
      }
      case "throw":
        s = this.evalExpr(stmt.value, s);
        this.raise(s);
        return null;
      case "break": {
        this.target(stmt.label, false)?.breaks.push(s);
        return null;
      }
      case "continue": {
        this.target(stmt.label, true)?.continues.push(s);
        return null;
      }
      case "tryCatch":
        return this.runTry(stmt, s);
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

  /** A throw may leave the current state to every enclosing handler. */
  private raise(state: State): void {
    if (state === null) return;
    for (const handler of this.handlers) handler.push(new Map(state));
  }

  /** `try`/`catch`/`finally` with its exceptional and abrupt edges. The
   * handler starts from every state a throw can leave the body with. The
   * finally runs once on each completion that reaches it: the normal exit,
   * each exceptional one, and each `break`, `continue` and `return` taken
   * inside, which go on to their target only when the finally completes
   * normally (its own abrupt completion overrides theirs). */
  private runTry(stmt: IrStmt & { kind: "tryCatch" }, state: Map<string, Dead>): State {
    const finallyBody = stmt.finallyBody;
    const frame: FinallyFrame = { returns: [] };
    if (finallyBody !== null) this.finallies.push(frame);
    const marks = this.targets.map((target): [number, number] => [
      target.breaks.length,
      target.continues.length,
    ]);
    const tryThrows: State[] = [];
    this.handlers.push(tryThrows);
    const tried = this.runList(stmt.tryBody, new Map(state));
    this.handlers.pop();
    // The body can throw from its entry or after any event in it.
    const thrown = joinAll(new Map(state), tryThrows);
    let after = tried;
    let escaping: State = thrown;
    if (stmt.catchBody !== null) {
      const catchThrows: State[] = [];
      this.handlers.push(catchThrows);
      after = join(after, this.runList(stmt.catchBody, thrown === null ? null : new Map(thrown)));
      this.handlers.pop();
      escaping = joinAll(null, catchThrows);
    }
    if (finallyBody === null) return after;
    this.finallies.pop();
    // Take the abrupt exits out of their targets: each goes on only once
    // the finally ran on it.
    const exits = this.targets.map((target, i) => {
      const [breaks, continues] = marks[i]!;
      return {
        target,
        breaks: target.breaks.splice(breaks),
        continues: target.continues.splice(continues),
      };
    });
    const runFinally = (entry: State): State =>
      entry === null ? null : this.runList(finallyBody, new Map(entry));
    for (const exit of exits) {
      for (const taken of exit.breaks) {
        const out = runFinally(taken);
        if (out !== null) exit.target.breaks.push(out);
      }
      for (const taken of exit.continues) {
        const out = runFinally(taken);
        if (out !== null) exit.target.continues.push(out);
      }
    }
    // An exception leaves through the finally to the enclosing handlers.
    this.raise(runFinally(escaping));
    // A return hands its value back only once the finally ran.
    const outer = this.finallies.at(-1);
    for (const returned of frame.returns) {
      const mark = this.events.length;
      const out = runFinally(returned.state);
      // A finally that completes abruptly overrides the return: no view
      // reaches the caller.
      if (out === null) continue;
      for (let i = mark; i < this.events.length; i++) {
        const event = this.events[i]!;
        const ended = endedBy(returned.sources, event.release);
        if (ended.length > 0)
          this.apply(
            {
              escape: event.finding.escape,
              what: `returned before a finally in which it is ${event.finding.what}`,
            },
            ended,
            returned.loc,
          );
      }
      outer?.returns.push({ ...returned, state: out });
    }
    return runFinally(after);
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
      if (deadCount(next) === deadCount(entry)) return exit;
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
      case "ffiCall":
        s = this.evalOperands(e, s);
        if (!this.context.releases.has(e.import)) return s;
        return this.event(
          s,
          {
            escape: "released",
            what: `used after '${e.import}(…)' at ${this.position(e.loc)}, which may release its owner`,
          },
          e.import,
        );
      default:
        return this.evalOperands(e, s);
    }
  }

  /** The operands of `e`, in order. An operand's value waits for the later
   * operands before `e` consumes it, so an event a later operand runs ends
   * the views it holds. */
  private evalOperands(e: IrExpr, state: State): State {
    let s = state;
    const inFlight: (readonly Source[])[] = [];
    everyExprChild(
      e,
      (child) => {
        const mark = this.events.length;
        s = this.evalExpr(child, s);
        for (let i = mark; i < this.events.length; i++) {
          const event = this.events[i]!;
          for (const sources of inFlight) {
            const ended = endedBy(sources, event.release);
            if (ended.length > 0) this.apply(event.finding, ended, child.loc);
          }
        }
        const sources = this.sourcesOf(child);
        if (sources.length > 0) inFlight.push(sources);
        return true;
      },
      (child) => {
        s = this.runStmt(child, s);
        return true;
      },
    );
    return s;
  }

  /** Marks dead every local holding a view the event ends, and lets an
   * enclosing handler start from the state after it. */
  private event(state: State, finding: Finding, release: string | null): State {
    if (state === null) return null;
    this.events.push({ finding, release });
    for (const [id, sources] of this.localSources) {
      const ended = endedBy(sources, release);
      const dead = state.get(id);
      const fresh = ended.filter((source) => !(dead?.has(source) ?? false));
      if (fresh.length === 0) continue;
      const next = new Map(dead);
      for (const source of fresh) next.set(source, finding);
      state.set(id, next);
    }
    this.raise(state);
    return state;
  }

  private read(id: string, loc: SrcLoc, state: Map<string, Dead>): void {
    const dead = state.get(id);
    if (dead === undefined) return;
    for (const [source, finding] of dead) this.apply(finding, [source], loc);
  }
}

function join(a: State, b: State): State {
  if (a === null) return b;
  if (b === null) return a;
  for (const [id, dead] of b) {
    const mine = a.get(id);
    if (mine === undefined) a.set(id, dead);
    else if ([...dead.keys()].some((source) => !mine.has(source)))
      a.set(id, new Map([...dead, ...mine]));
  }
  return a;
}

/** The (local, source) pairs a state holds dead: it only grows along a
 * loop's iterations, so equal counts mean the loop's entry is stable. */
function deadCount(state: Map<string, Dead>): number {
  let count = 0;
  for (const dead of state.values()) count += dead.size;
  return count;
}

function joinAll(base: State, others: readonly State[]): State {
  let out = base;
  for (const other of others) out = join(out, other === null ? null : new Map(other));
  return out;
}
