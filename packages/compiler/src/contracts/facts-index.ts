/* The caller's proven facts (facts.ts) bound to this build's IR. */

import type { SourceLocations } from "../backend/source-locations.js";
import { RESULT_ENTRY_PREFIX } from "../backend/result-slots.js";
import { stripCloneSuffix } from "../ir/clone-contracts.js";
import { byteNumberAccess } from "../ir/byte-numbers.js";
import { BYTES_ELEMENT_SIZE } from "../ir/ir.js";
import type { IrClassDef, IrExpr, IrFunction, IrLocal, IrStmt, SrcLoc } from "../ir/ir.js";
import type { ByteSearchLoop } from "../ir/byte-search-loops.js";
import { everyStmtList } from "../ir/traverse.js";
import type {
  AccessKind,
  ByteSearchFact,
  EntryFact,
  EntryRequirements,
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
  // A provider outside the type system may omit the field or misspell it:
  // only an explicit null (no obligations) or established obligations grant.
  const requirements: EntryRequirements | null | undefined = facts.requirements;
  return requirements === null || requirements?.established === true;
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

/** Whether `e` is a BigInt literal zero (`0n`, `-0n`): a divisor the IR
 * knows is zero contradicts any fact that it is not. */
function zeroBigIntLiteral(e: IrExpr | undefined): boolean {
  if (e?.kind === "libCall" && e.fn === "bigint.neg" && e.args.length === 1)
    return zeroBigIntLiteral(e.args[0]);
  if (e?.kind !== "libCall" || e.fn !== "bigint.parse" || e.args[0]?.kind !== "strLit")
    return false;
  try {
    return BigInt(e.args[0].value) === 0n;
  } catch {
    return false;
  }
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
    const rawName = fn.name.startsWith(RESULT_ENTRY_PREFIX)
      ? fn.name.slice(RESULT_ENTRY_PREFIX.length)
      : fn.name;
    const baseName = stripCloneSuffix(rawName);
    const names = new Set<string>([fn.name, rawName, baseName]);
    if (fn.sourceName) names.add(fn.sourceName);
    return mod.function({ ...at, names: [...names], method: false }) ?? null;
  }

  /** Every TypedArray / DataView / Buffer access node in `fn` the facts
   * prove in bounds. */
  attestedAccesses(fn: IrFunction, facts: FunctionFacts): Set<IrExpr | IrStmt> {
    const nodes = new Set<IrExpr | IrStmt>();
    if (fn.async || fn.generator || !spendable(facts)) return nodes;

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
      statement = false,
    ): void => {
      const receiver = receiverNames(recv);
      if (receiver.length === 0) return;
      if (facts.inBounds({ ...this.bytesOf(loc), kind, width, receiver, statement }))
        nodes.add(node);
    };

    everyStmtList(fn.body, {
      expr: (e) => {
        if (e.kind === "bytesIntrinsic") {
          const bn = byteNumberAccess(e);
          // A bulk copy (setFrom) takes no fact: an element's proof does not cover it.
          if (e.method === "get") {
            prove(e, e.loc, e.receiver, "typedArrayGet", elementWidth(e.receiver));
          } else if (bn !== null) {
            const kind: AccessKind = bn.write
              ? bn.dataView
                ? "dataViewSet"
                : "bufferWrite"
              : bn.dataView
                ? "dataViewGet"
                : "bufferRead";
            prove(e, e.loc, e.receiver, kind, bn.width);
          }
        } else if (e.kind === "call" && e.callee.startsWith("%bytes.idxOr.")) {
          prove(e, e.loc, e.args[0], "typedArrayGet", elementWidth(e.args[0]));
        } else if (e.kind === "libCall") {
          if (e.fn === "bigint.dataViewGet") prove(e, e.loc, e.args[0], "dataViewGet", 8);
          else if (e.fn === "bigint.bufferRead") prove(e, e.loc, e.args[0], "bufferRead", 8);
          else if (e.fn === "bigint.dataViewSet") prove(e, e.loc, e.args[0], "dataViewSet", 8);
          else if (e.fn === "bigint.bufferWrite") prove(e, e.loc, e.args[0], "bufferWrite", 8);
        }
        return true;
      },
      stmt: (s) => {
        if (s.kind === "bytesSet")
          prove(s, s.loc, s.arr, "typedArraySet", elementWidth(s.arr), true);
        return true;
      },
    });

    return nodes;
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
          !zeroBigIntLiteral(e.args[1]) &&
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

  /** The byte search `facts` prove at the canonical loop `s` of `fn`
   * (ir/byte-search-loops.ts), or undefined. Its operands are named by their
   * source names, and each is a parameter or a local of `fn` itself. */
  byteSearch(
    fn: IrFunction,
    facts: FunctionFacts,
    s: IrStmt,
    loop: ByteSearchLoop,
  ): ByteSearchFact | undefined {
    if (fn.async || fn.generator || !spendable(facts)) return undefined;
    const captured = new Set(
      [...(fn.captures ?? []), ...(fn.classCaptures ?? [])].map((capture) => capture.localId),
    );
    const own = new Map<string, Pick<IrLocal, "name">>();
    for (const l of fn.locals) own.set(l.id, l);
    for (const p of fn.params) own.set(p.localId, p);
    const name = (id: string): string | undefined =>
      captured.has(id) ? undefined : own.get(id)?.name;
    const receiver = name(loop.receiver.localId);
    const base = name(loop.base.localId);
    const end = name(loop.end.localId);
    const needle = name(loop.needle.localId);
    if (receiver === undefined || base === undefined || end === undefined || needle === undefined)
      return undefined;
    const fact = facts.byteSearch({
      ...this.bytesOf(s.loc),
      kind: loop.kind,
      receiver,
      base,
      end,
      needle,
    });
    // A provider outside the type system may answer any width or tail.
    const width: number | undefined = fact?.width;
    const tail: string | undefined = fact?.tail;
    return (width === 4 || width === 16) && (tail === "proven" || tail === "selector")
      ? fact
      : undefined;
  }

  /** The entry obligations of `fn` the code generator may assume at entry:
   * those its facts state, once they are established at every call. */
  verifiedRequires(fn: IrFunction, facts: FunctionFacts): readonly EntryFact[] {
    // Direct-callback specialization clones remove callback parameters, which
    // can shift parameter indices relative to the source signature.
    if (
      facts.requirements?.established !== true ||
      fn.async ||
      fn.generator ||
      /\.fn\d+_*$/.test(fn.name)
    )
      return [];
    return facts.requirements.facts.filter(wellFormed);
  }
}
