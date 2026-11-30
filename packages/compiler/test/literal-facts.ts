/* A test-only ProvenFacts provider: literal facts keyed by the exact text
 * they were proven on, bound by exact byte spans. A file named by a module
 * whose text differs is refused, as a provider refuses facts proven on
 * other text. */
import type {
  AccessFact,
  AccessKind,
  EntryRequirements,
  FunctionFacts,
  ModuleFacts,
  ProvenFacts,
  SourceBytes,
} from "../src/contracts/facts.js";

export interface LiteralSpan {
  readonly startByte: number;
  readonly endByte: number;
  readonly line: number;
  readonly col: number;
}

export interface LiteralAccess {
  readonly span: LiteralSpan;
  readonly kind: AccessKind;
  readonly receiver: string;
  readonly width: number;
  readonly indexRange?: { readonly min: number; readonly max: number };
}

export interface LiteralFunction {
  readonly name: string;
  readonly span: LiteralSpan;
  readonly checkFree?: boolean;
  /** Default null: the body assumes nothing of its callers. */
  readonly requirements?: EntryRequirements | null;
  readonly disjointParams?: readonly (readonly [number, number])[];
  readonly accesses?: readonly LiteralAccess[];
  readonly nonZeroDivisors?: readonly LiteralSpan[];
  readonly stepLocal?: readonly LiteralSpan[];
}

export interface LiteralModule {
  readonly path: string;
  readonly text: string;
  readonly functions: readonly LiteralFunction[];
}

/** The span of the first occurrence of `needle` in `source`. */
export function spanOf(source: string, needle: string): LiteralSpan {
  const idx = source.indexOf(needle);
  if (idx < 0) throw new Error(`needle not found: ${needle}`);
  const prefix = source.slice(0, idx);
  const lines = prefix.split("\n");
  return {
    startByte: Buffer.byteLength(prefix, "utf8"),
    endByte: Buffer.byteLength(source.slice(0, idx + needle.length), "utf8"),
    line: lines.length,
    col: lines[lines.length - 1]!.length + 1,
  };
}

const same = (span: LiteralSpan, site: SourceBytes): boolean =>
  span.startByte === site.startByte && span.endByte === site.endByte;

function functionFacts(fn: LiteralFunction): FunctionFacts {
  const accesses = fn.accesses ?? [];
  return {
    checkFree: fn.checkFree === true,
    requirements: fn.requirements ?? null,
    disjointParams: fn.disjointParams ?? [],
    inBounds(site): AccessFact | undefined {
      let matched: LiteralAccess | undefined;
      for (const a of accesses) {
        if (a.kind !== site.kind || a.width !== site.width) continue;
        if (!site.receiver.includes(a.receiver)) continue;
        const covers =
          same(a.span, site) ||
          (site.statement && a.span.startByte === site.startByte && a.span.endByte <= site.endByte);
        if (!covers) continue;
        if (matched !== undefined) return undefined;
        matched = a;
      }
      if (matched === undefined) return undefined;
      return matched.indexRange === undefined ? {} : { index: matched.indexRange };
    },
    nonZero: (site) => (fn.nonZeroDivisors ?? []).some((span) => same(span, site)),
    stepLocal: (site) => (fn.stepLocal ?? []).some((span) => same(span, site)),
  };
}

export function literalFacts(modules: readonly LiteralModule[]): ProvenFacts {
  return {
    identity: new TextEncoder().encode(JSON.stringify(modules)),
    module(file, text): ModuleFacts | { refused: string } | undefined {
      const mod = modules.find((m) => m.text === text);
      if (mod === undefined) {
        return modules.some((m) => m.path === file)
          ? { refused: `the facts for '${file}' were proven on other text` }
          : undefined;
      }
      return {
        function(site) {
          const named = mod.functions.filter((f) => site.names.includes(f.name));
          const exact = named.find((f) => same(f.span, site));
          if (exact !== undefined || site.method) return exact && functionFacts(exact);
          const atStart = named.find((f) => f.span.line === site.line && f.span.col === site.col);
          return atStart && functionFacts(atStart);
        },
      };
    },
  };
}
