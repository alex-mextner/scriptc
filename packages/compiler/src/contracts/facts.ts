/* Proven facts: what an external verifier proved about the program being
 * compiled, handed to the code generator by the caller.
 *
 * A check is dropped only for a fact the provider states about the exact
 * source it proved and the generator's own IR does not contradict. Without a
 * provider every check stays. The provider owns its facts and how they bind
 * to source; the compiler only describes each site it would like to drop a
 * check at, in the coordinates of the file as written: UTF-8 byte offsets and
 * the 1-based line and column of the start. */

/** A source range of a file as written, in UTF-8 bytes. */
export interface SourceBytes {
  readonly startByte: number;
  readonly endByte: number;
}

/** A function declaration the compiler lowers. */
export interface FunctionSite extends SourceBytes {
  /** 1-based line and column of the declaration's start. */
  readonly line: number;
  readonly col: number;
  /** The names the declaration is known by in source. A provider binds a
   * function by its exact bytes (or, failing those, its exact start), and
   * uses the names only to tell apart declarations there: a nested callback
   * is known by its parent's name too, but has its own span, parameters and
   * facts. A class's own method is known only by `Class.method` and binds
   * only by its exact bytes: a generated helper or an inherited slot never
   * takes the declaring method's facts. */
  readonly names: readonly string[];
  readonly method: boolean;
}

/** The memory accesses a bounds fact can cover. */
export type AccessKind =
  | "typedArrayGet"
  | "typedArraySet"
  | "dataViewGet"
  | "dataViewSet"
  | "bufferRead"
  | "bufferWrite";

/** A TypedArray, DataView or Buffer access the compiler would bounds-check. */
export interface AccessSite extends SourceBytes {
  readonly kind: AccessKind;
  /** The bytes the compiled operation reads or writes: a TypedArray
   * element's size, a DataView or Buffer number's width, 8 for a BigInt. A
   * fact covers the site only at this width. */
  readonly width: number;
  /** The names the receiver is known by in source: a local's name, a field's
   * name, `object.field`. Empty when the receiver has no source name, which
   * no fact can cover. */
  readonly receiver: readonly string[];
  /** The site is a whole assignment statement (`a[i] = v`): a fact on its
   * target, which starts at `startByte` and ends within it, covers it. */
  readonly statement: boolean;
}

/** A `for` statement the compiler would lower as a first-match byte search,
 * `for (let i = base; i < end; i = (i + 1) | 0) if (receiver.getUint8(i) ===
 * needle) return (i - base) | 0;` (or `receiver[i]` of a Uint8Array): its
 * exact bytes and its operands' identifiers as written. */
export interface LoopSite extends SourceBytes {
  readonly kind: "dataViewGet" | "typedArrayGet";
  readonly receiver: string;
  readonly base: string;
  readonly end: string;
  readonly needle: string;
}

/** `0 <= base <= end <= base + width` for integers `base` and `end` at loop entry. `tail`: whether
 * `base + width <=` the receiver's length is proven at loop entry, or left to
 * the placement test the generated code makes (a test that chooses the scalar
 * loop, never one that fails). */
export interface ByteSearchFact {
  readonly width: 4 | 16;
  readonly tail: "proven" | "selector";
}

/** A caller obligation a function's body assumes at entry. `nonNeg`: the
 * parameter is non-negative. `leBytesLength`: `(param << shift) + offset` is
 * at most parameter `bytesParamIndex`'s byte length (`byteLength`) or
 * element count. Indices are zero-based. */
export type EntryFact =
  | { readonly kind: "nonNeg"; readonly paramIndex: number }
  | {
      readonly kind: "leBytesLength";
      readonly paramIndex: number;
      readonly offset: number;
      readonly shift: number;
      readonly bytesParamIndex: number;
      readonly byteLength: boolean;
    };

/** The obligations a function's body assumes of its callers. */
export interface EntryRequirements {
  /** Every obligation holds at every call, those that print as no fact
   * included. */
  readonly established: boolean;
  /** The obligations that print as facts: the code generator assumes them
   * at entry once they are established. */
  readonly facts: readonly EntryFact[];
}

/** The facts proven about one function. */
export interface FunctionFacts {
  /** Every bounds check of the body is proven unreachable (`CheckFree`). */
  readonly checkFree: boolean;
  /** What the body assumes of its callers; null when it assumes nothing. A
   * body whose obligations are not established is open: none of its facts
   * grant anything and every check stays, except `stepLocal`, which says how
   * a value escapes and never rests on what a caller establishes. */
  readonly requirements: EntryRequirements | null;
  /** Pairs of parameter indices proven not to overlap in memory. */
  readonly disjointParams: readonly (readonly [number, number])[];
  /** The access at `site` is proven in bounds; false when no fact covers it
   * or more than one could be meant. The proof bounds the access, not its
   * operand: an offset proven in bounds after ToIndex may be 4.5 or -0. */
  inBounds(site: AccessSite): boolean;
  /** The divisor at `site` is proven non-zero. */
  nonZero(site: SourceBytes): boolean;
  /** The allocation at `site` (an object literal, a `new`) is proven
   * step-local: read and passed down, never returned past the step, stored,
   * or live across a `yield` or an `await`. */
  stepLocal(site: SourceBytes): boolean;
  /** The loop at `site` is a byte search `fact` describes; undefined when
   * no fact covers it or more than one could be meant. */
  byteSearch(site: LoopSite): ByteSearchFact | undefined;
  /** Whether a kept export returning a closed record opts into an
   * external-linkage destination-slot C-ABI entry (`<name>$scr_into`),
   * writing the returned record directly into caller-provided record
   * storage (matching the boxed record layout) as its final `ptr`
   * parameter. Ineligible shapes or bodies fail closed and emit no entry. */
  readonly exportInto?: boolean;
}

/** The facts of one source file. */
export interface ModuleFacts {
  function(site: FunctionSite): FunctionFacts | undefined;
}

/** The provider refuses a file it holds facts about, because the text the
 * compiler read is not the text it proved. The build fails with `reason`. */
export interface FactsRefusal {
  readonly refused: string;
}

/** The caller's facts about the program. */
export interface ProvenFacts {
  /** Bytes that identify the facts: equal identities mean equal facts. The
   * compiler hashes them into every cache key the facts can change. */
  readonly identity: Uint8Array;
  /** The facts of `file`, whose text as the compiler read it is `text`;
   * undefined when the provider holds none. */
  module(file: string, text: string): ModuleFacts | FactsRefusal | undefined;
}

/** What a `--facts <module>` module exports as its default: the provider for
 * the bytes of `--facts-input <file>`. */
export type ProvenFactsModule = (input: Uint8Array) => ProvenFacts;
