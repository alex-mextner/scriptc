/** Per-function reachability of external byte-view header mutations
 * (`experimental.updateExternalBytesView`).
 *
 * When a module sets `IrModule.bytesHeadersMutable = true` (JS resizable /
 * transferable buffers or FFI borrowed-view releases), every function treats
 * bytes headers as mutable. Otherwise, only functions that can transitively
 * reach `experimental.updateExternalBytesView` — directly, via known call /
 * constructor / virtual-dispatch edges, or via any opaque indirect, dynamic,
 * external-FFI, callback, or suspending operation — treat bytes headers as
 * mutable. Pure hot loops in the same module keep `!invariant.load`, header
 * hoisting, loop versioning, and bounds proofs intact. */
import type { IrExpr, IrModule, IrStmt } from "./ir.js";
import { everyStmtList } from "./traverse.js";
import { VirtualTargets } from "./virtual-targets.js";

const LEAF_LIB_CALL_PREFIXES: readonly string[] = [
  "math.",
  "bigint.",
  "num.",
  "number.",
  "str.",
  "string.",
  "strdec.",
  "bytes.",
  "buffer.",
  "arrayBuffer.",
  "sharedArrayBuffer.",
  "atomics.",
  "date.",
  "error.",
  "crypto.",
  "path.",
  "url.",
  "utf8.",
  "te.",
  "text.",
  "intl.",
  "icu.",
  "regex.",
  "regexp.",
  "perf.",
  "punycode.",
  "qs.",
  "mime.",
  "zlib.",
];

const CALLBACK_ARR_METHODS: ReadonlySet<string> = new Set([
  "sort",
  "toSorted",
  "map",
  "filter",
  "reduce",
  "reduceRight",
  "forEach",
  "some",
  "every",
  "find",
  "findIndex",
  "findLast",
  "findLastIndex",
  "flatMap",
]);

function isLeafLibCall(fn: string, args: readonly IrExpr[]): boolean {
  for (const arg of args) {
    if (arg.type.kind === "func" || arg.type.kind === "dyn") return false;
  }
  for (const prefix of LEAF_LIB_CALL_PREFIXES) {
    if (fn.startsWith(prefix)) return true;
  }
  return false;
}

function hasCallbackOrDynArg(args: readonly IrExpr[]): boolean {
  for (const arg of args) {
    if (arg.type.kind === "func" || arg.type.kind === "dyn") return true;
  }
  return false;
}

/** Fast check for whether any function in `mod` directly invokes
 * `experimental.updateExternalBytesView`. */
export function hasExternalBytesViewMutation(mod: IrModule): boolean {
  let found = false;
  for (const fn of mod.functions) {
    everyStmtList(fn.body, {
      expr: (e) => {
        if (e.kind === "intrinsic" && e.name === "experimental.updateExternalBytesView") {
          found = true;
          return false;
        }
        return !found;
      },
      stmt: () => !found,
    });
    if (found) return true;
  }
  return false;
}

/** Computes the set of function names in `mod` that may observe or cause a
 * `ScrBytes` header (`data` pointer or `len`) mutation during their execution. */
export function findBytesHeaderMutators(mod: IrModule): ReadonlySet<string> {
  if (mod.bytesHeadersMutable === true) {
    return new Set(mod.functions.map((fn) => fn.name));
  }
  if (!hasExternalBytesViewMutation(mod)) {
    return new Set();
  }

  const fnNames = new Set(mod.functions.map((fn) => fn.name));
  const dispatch = new VirtualTargets(mod.classes ?? []);
  const mutators = new Set<string>();
  const reverseEdges = new Map<string, string[]>();

  const addEdge = (caller: string, callee: string): void => {
    let callers = reverseEdges.get(callee);
    if (callers === undefined) {
      callers = [];
      reverseEdges.set(callee, callers);
    }
    callers.push(caller);
  };

  for (const fn of mod.functions) {
    if (fn.async === true || fn.generator !== undefined) {
      mutators.add(fn.name);
      continue;
    }
    let seeded = false;
    const seed = (): void => {
      seeded = true;
      mutators.add(fn.name);
    };
    everyStmtList(fn.body, {
      expr: (e: IrExpr): boolean => {
        if (seeded) return false;
        switch (e.kind) {
          case "intrinsic":
            if (e.name === "experimental.updateExternalBytesView") seed();
            break;
          case "call":
            if (fnNames.has(e.callee)) addEdge(fn.name, e.callee);
            else seed();
            break;
          case "new": {
            const ctor = `%${e.className}.constructor`;
            if (fnNames.has(ctor)) addEdge(fn.name, ctor);
            break;
          }
          case "virtualCall": {
            const targets = dispatch.targets(e.className, e.method);
            if (targets === null) {
              seed();
            } else {
              for (const t of targets) {
                if (fnNames.has(t)) addEdge(fn.name, t);
                else seed();
              }
            }
            break;
          }
          case "callValue":
          case "newValue":
          case "ffiCall":
          case "dynCall":
          case "dynInvoke":
          case "dynKeyGet":
          case "dynFrom":
          case "newPromise":
          case "awaitExpr":
          case "awaitUnionExpr":
          case "yieldExpr":
            seed();
            break;
          case "bytesIntrinsic":
            if (e.method === "sortCompare" || hasCallbackOrDynArg(e.args)) seed();
            break;
          case "arrIntrinsic":
            if (
              CALLBACK_ARR_METHODS.has(e.method) ||
              hasCallbackOrDynArg(e.args) ||
              (e.receiver.type.kind === "array" && e.receiver.type.elem.kind === "dyn")
            ) {
              seed();
            }
            break;
          case "mapIntrinsic":
          case "setIntrinsic":
          case "strIntrinsic":
          case "regexIntrinsic":
            if (hasCallbackOrDynArg(e.args)) seed();
            break;
          case "libCall":
            if (!isLeafLibCall(e.fn, e.args)) seed();
            break;
          default:
            break;
        }
        return !seeded;
      },
      stmt: (s: IrStmt): boolean => {
        if (seeded) return false;
        if (s.kind === "forOf") {
          const k = s.iterable.type.kind;
          if (k !== "array" && k !== "bytes" && k !== "string" && k !== "map" && k !== "set") {
            seed();
            return false;
          }
        }
        return true;
      },
    });
  }

  // Reverse call-graph fixpoint: any caller of a mutator is also a mutator.
  const queue = [...mutators];
  for (let i = 0; i < queue.length; i++) {
    const callee = queue[i]!;
    const callers = reverseEdges.get(callee);
    if (callers === undefined) continue;
    for (const caller of callers) {
      if (!mutators.has(caller)) {
        mutators.add(caller);
        queue.push(caller);
      }
    }
  }
  return mutators;
}
