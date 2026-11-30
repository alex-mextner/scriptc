/* The caller's proven facts (facts.ts) bound to this build's IR. */

import type { SourceLocations } from "../backend/source-locations.js";
import { byteNumberAccess } from "../ir/byte-numbers.js";
import type { IntegerRange } from "../ir/integer-ranges.js";
import { BYTES_ELEMENT_SIZE } from "../ir/ir.js";
import type { IrClassDef, IrExpr, IrFunction, IrStmt, SrcLoc } from "../ir/ir.js";
import { everyStmtList } from "../ir/traverse.js";
import type {
  AccessKind,
  EntryFact,
  FactsRefusal,
  FunctionFacts,
  ModuleFacts,
  ProvenFacts,
  SourceBytes,
} from "./facts.js";

/** Convert a UTF-16 code-unit offset inside `sourceText` to its UTF-8 byte offset. */
function utf16ToUtf8Offset(sourceText: string, utf16Offset: number): number {
  if (utf16Offset <= 0) return 0;
  const clamped = Math.min(utf16Offset, sourceText.length);
  return Buffer.byteLength(sourceText.slice(0, clamped), "utf8");
}

function byteSpanOf(
  loc: SrcLoc,
  sourceText: string | undefined,
): { startByte: number; endByte: number } {
  if (sourceText === undefined) return { startByte: loc.start, endByte: loc.end };
  return {
    startByte: utf16ToUtf8Offset(sourceText, loc.start),
    endByte: utf16ToUtf8Offset(sourceText, loc.end),
  };
}

/** Whether `facts` may be spent: the function's entry obligations, if it
 * has any, are established at every call. An open body keeps checked
 * lowering: none of its other facts grant anything. */
export function spendable(facts: FunctionFacts): boolean {
  return facts.requirements?.established !== false;
}

/** An entry fact the code generator can state: integer parameter indices,
 * and the bound's offset and shift in the ranges the IR's arithmetic holds. */
function wellFormed(fact: EntryFact): boolean {
  if (!Number.isInteger(fact.paramIndex) || fact.paramIndex < 0) return false;
  if (fact.kind === "nonNeg") return true;
  return (
    Number.isInteger(fact.bytesParamIndex) &&
    fact.bytesParamIndex >= 0 &&
    Number.isInteger(fact.offset) &&
    fact.offset >= 0 &&
    fact.offset <= 0x7fffffff &&
    Number.isInteger(fact.shift) &&
    fact.shift >= 0 &&
    fact.shift <= 30
  );
}

/** The bytes one access of `recv`'s element reads or writes; 0 for a
 * receiver that is no TypedArray, which no fact covers. */
function elementWidth(recv: IrExpr | undefined): number {
  return recv?.type.kind === "bytes" ? BYTES_ELEMENT_SIZE[recv.type.elem] : 0;
}

/** A file the provider refused, with its reason. */
export interface FactsFileRefusal {
  readonly file: string;
  readonly reason: string;
}

/** The caller's facts bound against exact source texts: the files as
 * written, each location read through `positions` (SourceLocations), so a
 * fact proven on a file binds where the build compiled the file in a
 * rewritten form. The provider is asked once per file. */
export class FactsIndex {
  private readonly modules = new Map<string, ModuleFacts | FactsRefusal | undefined>();
  private readonly methodNames = new Map<string, string>();

  constructor(
    readonly facts: ProvenFacts,
    private readonly positions: SourceLocations,
    classes?: readonly IrClassDef[],
  ) {
    for (const cls of classes ?? []) {
      if (!cls.jsName) continue;
      for (const own of cls.methods ?? []) {
        if (!cls.abstractMethods?.includes(own)) {
          this.methodNames.set(`%${cls.name}.${own}`, `${cls.jsName}.${own}`);
        }
      }
    }
  }

  private moduleOf(file: string): ModuleFacts | FactsRefusal | undefined {
    if (this.modules.has(file)) return this.modules.get(file);
    const text = this.positions.text(file);
    const answer = text === undefined ? undefined : this.facts.module(file, text);
    this.modules.set(file, answer);
    return answer;
  }

  /** The files of `files` the provider refuses, in order. */
  refusals(files: readonly string[]): FactsFileRefusal[] {
    const out: FactsFileRefusal[] = [];
    const seen = new Set<string>();
    for (const file of files) {
      if (seen.has(file)) continue;
      seen.add(file);
      const answer = this.moduleOf(file);
      if (answer !== undefined && "refused" in answer) out.push({ file, reason: answer.refused });
    }
    return out;
  }

  private bytesOf(loc: SrcLoc): SourceBytes {
    return byteSpanOf(this.positions.span(loc), this.positions.text(loc.file));
  }

  /** The provider's facts for `fn`, or null when it holds none. */
  functionFor(fn: IrFunction): FunctionFacts | null {
    const mod = this.moduleOf(fn.loc.file);
    if (mod === undefined || "refused" in mod) return null;
    const { startByte, endByte } = this.bytesOf(fn.loc);
    const pos = this.positions.position(fn.loc);
    const at = {
      startByte,
      endByte,
      line: pos?.line ?? 0,
      col: pos?.column ?? 0,
    };
    // The class declaration owns its instance method's IR binding.
    const method = this.methodNames.get(fn.name);
    if (method !== undefined) return mod.function({ ...at, names: [method], method: true }) ?? null;
    const baseName = fn.name.replace(/\.(?:nativeNumber_*|int32Fallback|cb\d+)$/, "");
    const names = new Set<string>([fn.name, baseName]);
    if (fn.sourceName) names.add(fn.sourceName);
    return mod.function({ ...at, names: [...names], method: false }) ?? null;
  }

  /** Every TypedArray / DataView / Buffer access node in `fn` the facts
   * prove in bounds, with the proven range of each index expression. */
  attestedAccesses(
    fn: IrFunction,
    facts: FunctionFacts,
  ): { nodes: Set<IrExpr | IrStmt>; indexRanges: Map<IrExpr, IntegerRange> } {
    const nodes = new Set<IrExpr | IrStmt>();
    const indexRanges = new Map<IrExpr, IntegerRange>();
    if (fn.async || fn.generator || !spendable(facts)) return { nodes, indexRanges };

    const localNames = new Map<string, string>();
    for (const l of fn.locals) localNames.set(l.id, l.name);
    for (const p of fn.params) localNames.set(p.localId, p.name);

    const receiverNames = (recv: IrExpr | undefined): readonly string[] => {
      if (recv?.kind === "varRef") {
        const name = localNames.get(recv.localId);
        return name === undefined ? [] : [name, recv.localId];
      }
      if (recv?.kind === "fieldGet") {
        const objName = recv.obj.kind === "varRef" ? localNames.get(recv.obj.localId) : undefined;
        return objName === undefined ? [recv.field] : [recv.field, `${objName}.${recv.field}`];
      }
      return [];
    };

    const prove = (
      node: IrExpr | IrStmt,
      loc: SrcLoc,
      recv: IrExpr | undefined,
      kind: AccessKind,
      width: number,
      indexExpr: IrExpr | undefined,
      statement = false,
    ): void => {
      const receiver = receiverNames(recv);
      if (receiver.length === 0) return;
      const fact = facts.inBounds({
        ...this.bytesOf(loc),
        kind,
        width,
        receiver,
        statement,
      });
      if (fact === undefined) return;
      // A range that is not an integer interval proves nothing: the check stays.
      const range = fact.index;
      if (
        range !== undefined &&
        (!Number.isSafeInteger(range.min) ||
          !Number.isSafeInteger(range.max) ||
          range.min > range.max)
      )
        return;
      nodes.add(node);
      if (indexExpr === undefined || fact.index === undefined) return;
      const prev = indexRanges.get(indexExpr);
      const next = fact.index;
      if (prev === undefined) {
        indexRanges.set(indexExpr, { min: next.min, max: next.max });
      } else {
        const min = Math.max(prev.min, next.min);
        const max = Math.min(prev.max, next.max);
        if (min <= max) indexRanges.set(indexExpr, { min, max });
      }
    };

    everyStmtList(fn.body, {
      expr: (e) => {
        if (e.kind === "bytesIntrinsic") {
          const bn = byteNumberAccess(e);
          // A bulk copy (setFrom) takes no fact: an element's proof does not cover it.
          if (e.method === "get") {
            prove(e, e.loc, e.receiver, "typedArrayGet", elementWidth(e.receiver), e.args[0]);
          } else if (bn !== null) {
            const kind: AccessKind = bn.write
              ? bn.dataView
                ? "dataViewSet"
                : "bufferWrite"
              : bn.dataView
                ? "dataViewGet"
                : "bufferRead";
            prove(e, e.loc, e.receiver, kind, bn.width, e.args[bn.offsetArg]);
          }
        } else if (e.kind === "call" && e.callee.startsWith("%bytes.idxOr.")) {
          prove(e, e.loc, e.args[0], "typedArrayGet", elementWidth(e.args[0]), e.args[1]);
        } else if (e.kind === "libCall") {
          if (e.fn === "bigint.dataViewGet")
            prove(e, e.loc, e.args[0], "dataViewGet", 8, e.args[1]);
          else if (e.fn === "bigint.bufferRead")
            prove(e, e.loc, e.args[0], "bufferRead", 8, e.args[1]);
          else if (e.fn === "bigint.dataViewSet")
            prove(e, e.loc, e.args[0], "dataViewSet", 8, e.args[1]);
          else if (e.fn === "bigint.bufferWrite")
            prove(e, e.loc, e.args[0], "bufferWrite", 8, e.args[2]);
        }
        return true;
      },
      stmt: (s) => {
        if (s.kind === "bytesSet")
          prove(s, s.loc, s.arr, "typedArraySet", elementWidth(s.arr), s.index, true);
        return true;
      },
    });

    return { nodes, indexRanges };
  }

  /** Every `bigint.div` / `bigint.mod` node of `fn` whose divisor the facts
   * prove non-zero, named by the operation's span or the divisor's. */
  attestedNonZeroDivisors(fn: IrFunction, facts: FunctionFacts): Set<IrExpr> {
    const out = new Set<IrExpr>();
    if (!spendable(facts)) return out;
    everyStmtList(fn.body, {
      expr: (e) => {
        if (
          e.kind === "libCall" &&
          (e.fn === "bigint.div" || e.fn === "bigint.mod") &&
          e.args.length === 2 &&
          (facts.nonZero(this.bytesOf(e.loc)) || facts.nonZero(this.bytesOf(e.args[1]!.loc)))
        )
          out.add(e);
        return true;
      },
      stmt: () => true,
    });
    return out;
  }

  /** The allocations of `fn` the facts prove step-local: an object literal
   * or a `new` whose source span is exactly a proven one. Generators and
   * async functions get none: their frames outlive a step. */
  attestedStepLocal(fn: IrFunction, facts: FunctionFacts): Set<IrExpr> {
    const out = new Set<IrExpr>();
    if (fn.async || fn.generator) return out;
    everyStmtList(fn.body, {
      expr: (e) => {
        if ((e.kind === "recordLit" || e.kind === "new") && facts.stepLocal(this.bytesOf(e.loc)))
          out.add(e);
        return true;
      },
      stmt: () => true,
    });
    return out;
  }

  /** The entry obligations of `fn` the code generator may assume at entry:
   * those its facts state, once they are established at every call. */
  verifiedRequires(fn: IrFunction, facts: FunctionFacts): readonly EntryFact[] {
    if (facts.requirements?.established !== true || fn.async || fn.generator) return [];
    return facts.requirements.facts.filter(wellFormed);
  }
}
