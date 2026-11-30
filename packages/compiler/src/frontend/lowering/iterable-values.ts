/* `Iterable<T>` values. The type maps to the iterable union
 * (type-mapper.ts iterableUnionType): an array, Set, Map or string keeps
 * its own arm, so the value stays the same multi-pass object (identity,
 * inspection and typeof are the source's own), and every iterator — a
 * generator, an array, Map or Set iterator, a checked-dynamic iterator —
 * enters the generator arm, single-pass as in JavaScript.
 *
 * A plain synchronous for-of walks concrete arms directly, retaining live
 * length/order; only the protocol path opens an iterator over the arm.
 * The generator arm is already its own iterator. */
import * as ts from "../ts7/adapter.js";
import { locOf } from "../program.js";
import { varRef, numLit } from "../../ir/build.js";
import {
  BOOL,
  F64,
  UNDEFINED_T,
  VOID,
  iterableArmsElem,
  typeEquals,
  type IrExpr,
  type IrStmt,
  type IrType,
  type SrcLoc,
} from "../../ir/ir.js";
import { genResultRecord, iterableUnionType, typeKey } from "../type-mapper.js";
import { keyedHelperName } from "./stable-names.js";
import { PoisonError, type Lowerer } from "./lowerer.js";
import { noLoweringDiag, unsupportedDiag } from "../../diagnostics/diagnostic.js";
import { generatorLoopBinding, lowerForOfGenerator, type GenType } from "./lower-generators.js";
import {
  iteratorSlotAdapter,
  lowerArrayIteratorValue,
  lowerCollectionIteratorValue,
  lowerStringIteratorValue,
  walkCollectionCursor,
} from "./iterator-adapters.js";
import { arrayValueRead, arrayValueType } from "./array-values.js";

import { lowerForOfMap, lowerForOfSet } from "./containers/for-of.js";

/** An iterable union and the tags of its arms. */
export interface IterableUnion {
  unionId: string;
  type: IrType & { kind: "union" };
  elem: IrType;
  arms: readonly IrType[];
  /** Libraries admit no generator in a native collection Iterable slot. */
  gen: GenType | null;
}

/** The iterable union `t` names, or null. */
export function iterableUnionOf(lowerer: Lowerer, t: IrType): IterableUnion | null {
  const info = iterableSlotUnionOf(lowerer, t);
  // An optional Iterable (`Iterable<T> | undefined`) is consumed only once
  // narrowed to the iterable union itself.
  if (info === null || info.arms.some((arm) => arm.kind === "undefinedT" || arm.kind === "nullT"))
    return null;
  return info;
}

/** The iterable union `t` names, also an optional or nullable one
 * (`Iterable<T> | undefined`, whose unit arms sit beside the iterable
 * arms), or null. */
function iterableSlotUnionOf(lowerer: Lowerer, t: IrType): IterableUnion | null {
  if (t.kind !== "union") return null;
  const arms = lowerer.unions.get(t.unionId)?.arms;
  if (!arms) return null;
  let elem = iterableArmsElem(arms);
  const gen = arms.find((arm) => arm.kind === "generator") ?? null;
  if (elem === null && gen === null && lowerer.typeCtx.libraryCollections === true) {
    const array = arms.find((arm) => arm.kind === "array");
    if (array !== undefined) {
      const native = iterableUnionType(array.elem, lowerer.shapes, lowerer.unions, true);
      const nativeArms = native?.kind === "union" ? lowerer.unions.get(native.unionId)?.arms : null;
      let ordinary = 0;
      for (const arm of arms) if (arm.kind !== "undefinedT" && arm.kind !== "nullT") ordinary++;
      if (
        nativeArms &&
        nativeArms.length === ordinary &&
        nativeArms.every((arm) => arms.some((candidate) => typeEquals(arm, candidate)))
      )
        elem = array.elem;
    }
  }
  if (elem === null) return null;
  return { unionId: t.unionId, type: t, elem, arms, gen };
}

/** The generator arm of an iterable union (what a generator function
 * declared to return Iterable<T> returns), or `t` itself. */
export function iterableGeneratorArm(lowerer: Lowerer, t: IrType, source: ts.Type): IrType {
  const info = iterableUnionOf(lowerer, t);
  if (info?.gen) return info.gen;
  if (lowerer.typeCtx.libraryCollections !== true || !source.isTypeReference()) return t;
  const symbol = source.getTarget()?.getSymbol();
  if (!symbol || ts.symbolName(symbol) !== "Iterable" || !lowerer.isStdlibSymbol(symbol)) return t;
  const elem = t.kind === "array" ? t.elem : info?.elem;
  return elem && genResultRecord(elem, VOID, lowerer.shapes, lowerer.unions)
    ? { kind: "generator", yieldT: elem, retT: VOID, nextT: UNDEFINED_T }
    : t;
}

/** A value flowing into an iterable-typed slot, optional or nullable
 * ones included: a source arm wraps as itself; a generator over other
 * channel types or a checked-dynamic iterator (a Map or Set iterator)
 * adapts into the generator arm. Null when neither applies, leaving the
 * ordinary conversion fences to refuse other sources (class iterables,
 * typed arrays, other element types). */
export function iterableSlotValue(lowerer: Lowerer, expr: IrExpr, expected: IrType): IrExpr | null {
  const info = iterableSlotUnionOf(lowerer, expected);
  if (info === null || expr.type.kind === "union") return null;
  const wrap = (value: IrExpr): IrExpr => ({
    kind: "unionWrap",
    unionId: info.unionId,
    tag: lowerer.armTag(info.unionId, value.type),
    value,
    type: info.type,
    loc: expr.loc,
  });
  if (lowerer.armTag(info.unionId, expr.type) >= 0) return wrap(expr);
  if (info.gen !== null && (expr.type.kind === "generator" || expr.type.kind === "dyn")) {
    const adapted = iteratorSlotAdapter(lowerer, expr, info.gen);
    if (adapted && typeEquals(adapted.type, info.gen)) return wrap(adapted);
  }
  // Class instances (their own [Symbol.iterator]) and typed arrays have no
  // arm: refuse them here, by name.
  if (expr.type.kind === "object" || expr.type.kind === "bytes") {
    lowerer.pushDiag(
      unsupportedDiag(
        "SC1090",
        expr.loc,
        `an Iterable<${lowerer.fmt(info.elem)}> holding a '${lowerer.fmt(expr.type)}' (an Iterable value holds an array, Set, Map, string, or iterator)`,
      ),
    );
    throw new PoisonError();
  }
  return null;
}

/** GetIterator on an iterable union value: an interned helper answering a
 * generator over the current arm — a fresh live walk of an array, Set, Map
 * or string, or the generator arm itself. */
export function iterableGenerator(lowerer: Lowerer, value: IrExpr, info: IterableUnion): IrExpr {
  const loc = value.loc;

  const gen = info.gen;
  if (gen === null) {
    lowerer.pushDiag(noLoweringDiag("opening an iterator over this library Iterable", loc));
    throw new PoisonError();
  }
  const key = `iterableOf:${typeKey(info.type)}`;
  let name = lowerer.valueHelpers.get(key);
  if (!name) {
    const u = varRef("u.0", info.type, loc);
    const body: IrStmt[] = [];
    let genTag = -1;
    info.arms.forEach((arm, tag) => {
      if (arm.kind === "generator") {
        genTag = tag;
        return;
      }
      const narrowed: IrExpr = {
        kind: "unionNarrow",
        unionId: info.unionId,
        tag,
        value: u,
        type: arm,
        loc,
      };
      const walk =
        arm.kind === "array"
          ? lowerArrayIteratorValue(lowerer, narrowed, "values", gen, loc)
          : arm.kind === "set"
            ? lowerCollectionIteratorValue(lowerer, narrowed, "values", gen, loc)
            : arm.kind === "map"
              ? lowerCollectionIteratorValue(lowerer, narrowed, "entries", gen, loc)
              : arm.kind === "string"
                ? lowerStringIteratorValue(lowerer, narrowed, gen, loc)
                : null;
      if (walk === null || !typeEquals(walk.type, gen)) {
        lowerer.pushDiag(
          noLoweringDiag(
            `iterating an Iterable<${lowerer.fmt(info.elem)}> that holds a ${arm.kind}`,
            loc,
          ),
        );
        throw new PoisonError();
      }
      body.push({
        kind: "if",
        cond: {
          kind: "unionIsTag",
          unionId: info.unionId,
          tag,
          negated: false,
          value: u,
          type: BOOL,
          loc,
        },
        then: [{ kind: "return", value: walk, loc }],
        else_: null,
        loc,
      });
    });
    body.push({
      kind: "return",
      value: {
        kind: "unionNarrow",
        unionId: info.unionId,
        tag: genTag,
        value: u,
        type: gen,
        loc,
      },
      loc,
    });
    name = keyedHelperName(lowerer, "%iterable.of", key);
    lowerer.valueHelpers.set(key, name);
    lowerer.liftedFns.push({
      name,
      params: [{ localId: "u.0", name: "u", type: info.type }],
      returnType: gen,
      locals: [{ id: "u.0", name: "u", type: info.type, mutable: false }],
      body,
      loc,
    });
  }
  return { kind: "call", callee: name, args: [value], type: gen, loc };
}

/** Whether a loop body declares a class (a class has one lowering per
 * declaration, so its body cannot lower twice). */
function declaresClass(body: ts.Statement): boolean {
  let found = false;
  ts.walkPreorder(body, (node) => {
    if (ts.isClassDeclaration(node) || ts.isClassExpression(node)) {
      found = true;
      return "stop";
    }
    return undefined;
  });
  return found;
}

export function lowerForOfCollectionCursor(
  lowerer: Lowerer,
  stmt: ts.ForOfStatement,
  source: IrExpr,
  labels?: string[],
): IrStmt | null {
  if (source.type.kind !== "collectionIterator") return null;
  const loc = locOf(stmt);
  lowerer.scopes.push(new Map());
  try {
    const walk = walkCollectionCursor(
      lowerer,
      source,
      loc,
      (item) => [
        ...generatorLoopBinding(lowerer, stmt, item, item.type),
        ...lowerer.inCtl("loop", () => lowerer.lowerScopedBlock(stmt.statement), labels),
      ],
      labels,
    );
    return walk === null ? null : { kind: "block", body: walk, loc };
  } finally {
    lowerer.scopes.pop();
  }
}

function narrowForOfArm<T extends IrType>(
  unionId: string,
  tag: number,
  type: T,
  value: IrExpr,
  loc: SrcLoc,
): IrExpr & { type: T } {
  return { kind: "unionNarrow", unionId, tag, value, type, loc };
}

/** Evaluate the iterable once, then walk its concrete arm directly. Keep the
 * general protocol for loops that suspend, declare a class, or name a label
 * (the concrete Map/Set loops do not yet support labeled jumps). */
export function lowerForOfIterable(
  lowerer: Lowerer,
  stmt: ts.ForOfStatement,
  iterable: IrExpr,
  info: IterableUnion,
  stringLoop: (source: IrExpr) => IrStmt,
  labels?: string[],
): IrStmt {
  const loc = locOf(stmt);
  const generatorLoop = (source: IrExpr): IrStmt =>
    lowerForOfGenerator(
      lowerer,
      stmt,
      iterableGenerator(lowerer, source, info) as IrExpr & { type: GenType },
      labels,
    );
  const arrayTag = info.arms.findIndex((arm) => arm.kind === "array");
  if (stmt.awaitModifier || labels !== undefined || declaresClass(stmt.statement) || arrayTag < 0)
    return generatorLoop(iterable);
  const arrT = info.arms[arrayTag]!;
  lowerer.scopes.push(new Map());
  try {
    const src = lowerer.declareHiddenLocal("%iterableSource", info.type);
    const srcRef = (): IrExpr => varRef(src.id, info.type, loc);
    const arr = lowerer.declareHiddenLocal("%arrayIterator", arrT);
    const cursor = lowerer.declareHiddenLocal("%arrayCursor", F64);
    cursor.mutable = true;
    const arrRef = varRef(arr.id, arrT, loc);
    const curRef = varRef(cursor.id, F64, loc);
    // The element: a hole reads undefined, which an undefined-armed T
    // holds; for other element types the read traps, as typed reads do.
    const element: IrExpr = typeEquals(arrayValueType(lowerer, info.elem), info.elem)
      ? arrayValueRead(lowerer, arrRef, curRef, info.elem, loc)
      : { kind: "arrayGet", arr: arrRef, index: curRef, type: info.elem, loc };
    const arrayLoop = ((): IrStmt => {
      lowerer.scopes.push(new Map());
      try {
        const binding = generatorLoopBinding(lowerer, stmt, element, info.elem);
        const body = lowerer.inCtl("loop", () => lowerer.lowerScopedBlock(stmt.statement), labels);
        return {
          kind: "for",
          init: { kind: "varDecl", localId: cursor.id, init: numLit(0, loc), loc },
          cond: {
            kind: "bin",
            op: "<",
            left: curRef,
            right: {
              kind: "arrIntrinsic",
              method: "length",
              receiver: arrRef,
              args: [],
              type: F64,
              loc,
            },
            type: BOOL,
            loc,
          },
          update: {
            kind: "assign",
            localId: cursor.id,
            value: { kind: "bin", op: "+", left: curRef, right: numLit(1, loc), type: F64, loc },
            loc,
          },
          body: [...binding, ...body],
          loc,
        };
      } finally {
        lowerer.scopes.pop();
      }
    })();
    const gen = info.gen;
    let nonArray: IrStmt[] | null =
      gen === null
        ? null
        : [
            lowerForOfGenerator(
              lowerer,
              stmt,
              narrowForOfArm(info.unionId, lowerer.armTag(info.unionId, gen), gen, srcRef(), loc),
            ),
          ];
    for (let tag = info.arms.length - 1; tag >= 0; tag--) {
      const arm = info.arms[tag]!;
      let direct: IrStmt;
      switch (arm.kind) {
        case "map":
          direct = lowerForOfMap(
            lowerer,
            stmt,
            narrowForOfArm(info.unionId, tag, arm, srcRef(), loc),
            arm,
          );
          break;
        case "set":
          direct = lowerForOfSet(
            lowerer,
            stmt,
            narrowForOfArm(info.unionId, tag, arm, srcRef(), loc),
            arm,
          );
          break;
        case "collectionIterator": {
          const loop = lowerForOfCollectionCursor(
            lowerer,
            stmt,
            narrowForOfArm(info.unionId, tag, arm, srcRef(), loc),
          );
          if (loop === null) throw new PoisonError();
          direct = loop;
          break;
        }
        case "string":
          direct = stringLoop(narrowForOfArm(info.unionId, tag, arm, srcRef(), loc));
          break;
        default:
          continue;
      }
      nonArray = [
        {
          kind: "if",
          cond: {
            kind: "unionIsTag",
            unionId: info.unionId,
            tag,
            negated: false,
            value: srcRef(),
            type: BOOL,
            loc,
          },
          then: [direct],
          else_: nonArray,
          loc,
        },
      ];
    }
    return {
      kind: "block",
      body: [
        { kind: "varDecl", localId: src.id, init: iterable, loc },
        {
          kind: "if",
          cond: {
            kind: "unionIsTag",
            unionId: info.unionId,
            tag: arrayTag,
            negated: false,
            value: srcRef(),
            type: BOOL,
            loc,
          },
          then: [
            {
              kind: "varDecl",
              localId: arr.id,
              init: {
                kind: "unionNarrow",
                unionId: info.unionId,
                tag: arrayTag,
                value: srcRef(),
                type: arrT,
                loc,
              },
              loc,
            },
            arrayLoop,
          ],
          else_: nonArray,
          loc,
        },
      ],
      loc,
    };
  } finally {
    lowerer.scopes.pop();
  }
}
