/* Proven first-equal byte searches, run as one word or vector compare.
 *
 * A canonical loop (ir/byte-search-loops.ts) whose facts prove a byte search
 * (contracts/facts.ts ByteSearchFact) becomes
 *
 *   const r = bytes.firstEqual(receiver, base, end, needle, width, tail);
 *   if (r >= 0) return r;
 *   else if (r === -2) <the loop, unchanged>
 *
 * `r` is the loop's own answer: the first `i` whose byte equals the needle
 * returns `(i - base) | 0`, which is `r`, and with no such byte the loop runs
 * to `end` and falls through (its counter is scoped to it) as `r === -1`
 * does. -2 keeps the loop: a receiver over shared storage, whose bytes
 * another thread may write while they are read, or, when the facts leave
 * the tail to a placement test, a window past the receiver's end. The facts
 * prove `0 <= base <= end <= base + width` for integers `base` and `end`.
 *
 * The compare reads the `width` bytes from `base` at once, masks the lanes
 * at or past `end - base`, and selects the lowest active match. Each form is
 * one the byte search laws prove equal to the loop's first match: a 16-byte
 * window is one vector compare where the target has one, NEON narrowing the
 * four bits a lane (`shrn`, vec_nibble_first_match) and x86-64 and
 * WebAssembly SIMD128 taking a bit a lane (`pmovmskb`, `i8x16.bitmask`,
 * vec_bitmask_first_match). Elsewhere a 16-byte window is two 64-bit word
 * compares (swar2_first_match) and a 4-byte window is one 32-bit word compare
 * everywhere (swar32_first_match): the zero bytes of `word ^ repeated
 * needle`, where a borrow can mark a byte above the first zero, never one
 * below, so the lowest marked byte is the first equal one. A needle that is
 * no byte is never repeated into a word; it equals no lane. Every target the
 * compiler emits is little-endian (targets.ts), so byte `k` of a word is
 * lane `k`. */

import type { FactsIndex } from "../../contracts/facts-index.js";
import { InternalCompilerError } from "../../errors.js";
import { matchByteSearchLoop, type ByteSearchLoop } from "../../ir/byte-search-loops.js";
import type { ByteSearchFact } from "../../contracts/facts.js";
import {
  BOOL,
  F64,
  type IrExpr,
  type IrFunction,
  type IrLocal,
  type IrModule,
  type IrStmt,
} from "../../ir/ir.js";
import { lacksKinds, type IrNodeIndex, type IrNodeKind } from "../../ir/node-index.js";
import { transformStmtList } from "../../ir/traverse.js";
import { f64Lit } from "./common.js";
import { emitBytesData, emitBytesHeaderLength, emitBytesSharedStorage } from "./expr-bytes.js";
import type { ExprOf, LlValue } from "./expr-context.js";
import type { LlEmitter } from "./emitter.js";
import { exactInteger, widenInteger } from "./integer-values.js";

const FOR_KINDS: readonly IrNodeKind[] = ["for"];

/** The statement a proven search runs in place of its loop `s`. */
function searchFirst(
  s: IrStmt,
  loop: ByteSearchLoop,
  fact: ByteSearchFact,
  result: string,
): IrStmt {
  const loc = s.loc;
  const num = (value: number): IrExpr => ({ kind: "numLit", value, type: F64, loc });
  const r = (): IrExpr => ({ kind: "varRef", localId: result, type: F64, loc });
  const search: IrExpr = {
    kind: "intrinsic",
    name: "bytes.firstEqual",
    args: [
      { ...loop.receiver },
      { ...loop.base },
      { ...loop.end },
      { ...loop.needle },
      num(fact.width),
      num(fact.tail === "proven" ? 1 : 0),
    ],
    type: F64,
    loc,
  };
  const scalar: IrStmt = {
    kind: "if",
    cond: { kind: "bin", op: "===", left: r(), right: num(-2), type: BOOL, loc },
    then: [s],
    else_: null,
    loc,
  };
  return {
    kind: "block",
    body: [
      { kind: "varDecl", localId: result, init: search, loc },
      {
        kind: "if",
        cond: { kind: "bin", op: ">=", left: r(), right: num(0), type: BOOL, loc },
        then: [{ kind: "return", value: r(), loc }],
        else_: [scalar],
        loc,
      },
    ],
    loc,
  };
}

/** Every canonical loop of `mod` whose facts prove a byte search, run as
 * one. A module without facts, an async or generator function, and every
 * loop the facts do not cover keep their loops. */
export function lowerByteSearches(
  mod: IrModule,
  facts: FactsIndex | null,
  nodes?: IrNodeIndex,
): IrModule {
  if (facts === null) return mod;
  const loops = nodes?.scan(FOR_KINDS);
  let changed = false;
  const functions = mod.functions.map((fn): IrFunction => {
    if (fn.async || fn.generator || lacksKinds(fn, loops)) return fn;
    const fnFacts = facts.functionFor(fn);
    if (fnFacts === null) return fn;
    const locals = new Map(fn.locals.map((local) => [local.id, local]));
    const searched = new Set<IrStmt>();
    const added: IrLocal[] = [];
    const body = transformStmtList(fn.body, {
      expr: (e) => e,
      stmt: (s) => {
        // The rewrite keeps its loop as the scalar arm, which the walk
        // visits again.
        if (s.kind !== "for" || searched.has(s)) return s;
        const loop = matchByteSearchLoop(s, locals);
        const fact = loop === null ? undefined : facts.byteSearch(fn, fnFacts, s, loop);
        if (loop === null || fact === undefined) return s;
        searched.add(s);
        // Compiler temporaries start with `%`, and only this pass names
        // `%bsearch.` ones.
        const id = `%bsearch.${added.length}`;
        added.push({ id, name: "%bsearch", type: F64, mutable: false });
        return searchFirst(s, loop, fact, id);
      },
    });
    if (added.length === 0) return fn;
    changed = true;
    return { ...fn, locals: [...fn.locals, ...added], body };
  });
  return changed ? { ...mod, functions } : mod;
}

/** How a 16-byte window compares on the build's target. */
type WideCompare = "nibbles" | "bitmask" | "words";

function wideCompare(host: LlEmitter): WideCompare {
  if (host.wasi) return host.targetCpu === "simd128" ? "bitmask" : "words";
  const target = host.targetTriple || `${process.arch}-${process.platform}`;
  if (/^(arm64|aarch64)/i.test(target)) return "nibbles";
  if (/^(x86_64|amd64|x64)/i.test(target)) return "bitmask";
  return "words";
}

/** An i64 of an operand the facts prove an integer. */
function integerOperand(host: LlEmitter, e: IrExpr): string {
  const value = host.emitExpr(e);
  const integer = exactInteger(host, value, e);
  if (integer) return widenInteger(host, integer);
  const wide = host.B.tmp();
  host.B.line(`${wide} = fptosi double ${value.name} to i64`);
  return wide;
}

/** The needle as a byte, and whether it is one: an integer in 0..255 (-0
 * included, which equals the byte 0). Any other number equals no byte. */
function needleByte(host: LlEmitter, e: IrExpr): { byte: string; valid: string } {
  const B = host.B;
  const value = host.emitExpr(e);
  const integer = exactInteger(host, value, e);
  const byte = B.tmp(),
    valid = B.tmp();
  if (integer) {
    const wide = widenInteger(host, integer);
    B.line(`${valid} = icmp ult i64 ${wide}, 256`);
    B.line(`${byte} = trunc i64 ${wide} to i8`);
    return { byte, valid };
  }
  const low = B.tmp(),
    high = B.tmp(),
    within = B.tmp(),
    safe = B.tmp(),
    back = B.tmp(),
    exact = B.tmp();
  B.line(`${low} = fcmp oge double ${value.name}, ${f64Lit(0)}`);
  B.line(`${high} = fcmp ole double ${value.name}, ${f64Lit(255)}`);
  B.line(`${within} = and i1 ${low}, ${high}`);
  B.line(`${safe} = select i1 ${within}, double ${value.name}, double ${f64Lit(0)}`);
  B.line(`${byte} = fptoui double ${safe} to i8`);
  B.line(`${back} = uitofp i8 ${byte} to double`);
  B.line(`${exact} = fcmp oeq double ${back}, ${value.name}`);
  B.line(`${valid} = and i1 ${within}, ${exact}`);
  return { byte, valid };
}

/** The low `k` bits of a `bits`-bit word set, for `k` in 0..bits, with no shift
 * by the width. */
function lowBits(host: LlEmitter, bits: 32 | 64, k: string): string {
  const B = host.B;
  const ty = `i${bits}`;
  const amount = B.tmp(),
    one = B.tmp(),
    below = B.tmp(),
    all = B.tmp(),
    mask = B.tmp();
  B.line(`${amount} = and ${ty} ${k}, ${bits - 1}`);
  B.line(`${one} = shl ${ty} 1, ${amount}`);
  B.line(`${below} = sub ${ty} ${one}, 1`);
  B.line(`${all} = icmp uge ${ty} ${k}, ${bits}`);
  B.line(`${mask} = select i1 ${all}, ${ty} -1, ${ty} ${below}`);
  return mask;
}

/** The lane of the lowest set bit of a lane mask with `shift` bits a lane,
 * as i32, or -1 when no bit is set. */
function lowestLane(host: LlEmitter, bits: 32 | 64, mask: string, shift: number): string {
  const B = host.B;
  const ty = `i${bits}`;
  const none = B.tmp(),
    zeros = B.tmp(),
    lane = B.tmp();
  host.declare(`declare ${ty} @llvm.cttz.${ty}(${ty}, i1 immarg)`);
  B.line(`${none} = icmp eq ${ty} ${mask}, 0`);
  B.line(`${zeros} = call ${ty} @llvm.cttz.${ty}(${ty} ${mask}, i1 false)`);
  B.line(`${lane} = lshr ${ty} ${zeros}, ${shift}`);
  let narrow = lane;
  if (bits === 64) {
    narrow = B.tmp();
    B.line(`${narrow} = trunc i64 ${lane} to i32`);
  }
  const answer = B.tmp();
  B.line(`${answer} = select i1 ${none}, i32 -1, i32 ${narrow}`);
  return answer;
}

/** The high bit of every zero byte of `word ^ repeated byte`, of the first
 * `active` bytes (a count in the word's type). */
function wordMarks(
  host: LlEmitter,
  bits: 32 | 64,
  word: string,
  byte: string,
  active: string,
): string {
  const B = host.B;
  const ty = `i${bits}`;
  const ones = bits === 64 ? "72340172838076673" : "16843009";
  const highs = bits === 64 ? "-9187201950435737472" : "-2139062144";
  const wide = B.tmp(),
    repeated = B.tmp(),
    x = B.tmp(),
    less = B.tmp(),
    clear = B.tmp(),
    both = B.tmp(),
    marks = B.tmp(),
    activeBits = B.tmp(),
    masked = B.tmp();
  B.line(`${wide} = zext i8 ${byte} to ${ty}`);
  B.line(`${repeated} = mul ${ty} ${wide}, ${ones}`);
  B.line(`${x} = xor ${ty} ${word}, ${repeated}`);
  B.line(`${less} = sub ${ty} ${x}, ${ones}`);
  B.line(`${clear} = xor ${ty} ${x}, -1`);
  B.line(`${both} = and ${ty} ${less}, ${clear}`);
  B.line(`${marks} = and ${ty} ${both}, ${highs}`);
  B.line(`${activeBits} = shl ${ty} ${active}, 3`);
  B.line(`${masked} = and ${ty} ${marks}, ${lowBits(host, bits, activeBits)}`);
  return masked;
}

/** The first active equal lane of the 4 bytes at `at` (swar32_first_match),
 * as i32, or -1. */
function narrowSearch(host: LlEmitter, at: string, byte: string, count: string): string {
  const B = host.B;
  const word = B.tmp(),
    active = B.tmp();
  B.line(`${word} = load i32, ptr ${at}, align 1`);
  B.line(`${active} = trunc i64 ${count} to i32`);
  return lowestLane(host, 32, wordMarks(host, 32, word, byte, active), 3);
}

/** The first active equal lane of the 16 bytes at `at`, as i32, or -1. */
function wideSearch(
  host: LlEmitter,
  form: WideCompare,
  at: string,
  byte: string,
  count: string,
): string {
  const B = host.B;
  if (form === "words") {
    // swar2_first_match: the low word's lanes below `count`, then the high
    // word's below `count - 8`, each word borrowing on its own.
    const second = B.tmp(),
      low = B.tmp(),
      high = B.tmp(),
      lowFits = B.tmp(),
      lowActive = B.tmp(),
      highUsed = B.tmp(),
      past = B.tmp(),
      highActive = B.tmp();
    B.line(`${low} = load i64, ptr ${at}, align 1`);
    B.line(`${second} = getelementptr inbounds i8, ptr ${at}, i64 8`);
    B.line(`${high} = load i64, ptr ${second}, align 1`);
    B.line(`${lowFits} = icmp ult i64 ${count}, 8`);
    B.line(`${lowActive} = select i1 ${lowFits}, i64 ${count}, i64 8`);
    B.line(`${highUsed} = sub i64 ${count}, 8`);
    B.line(`${past} = icmp ugt i64 ${count}, 8`);
    B.line(`${highActive} = select i1 ${past}, i64 ${highUsed}, i64 0`);
    const first = lowestLane(host, 64, wordMarks(host, 64, low, byte, lowActive), 3);
    const next = lowestLane(host, 64, wordMarks(host, 64, high, byte, highActive), 3);
    const missed = B.tmp(),
      nextMissed = B.tmp(),
      above = B.tmp(),
      later = B.tmp(),
      answer = B.tmp();
    B.line(`${missed} = icmp slt i32 ${first}, 0`);
    B.line(`${nextMissed} = icmp slt i32 ${next}, 0`);
    B.line(`${above} = add nuw nsw i32 ${next}, 8`);
    B.line(`${later} = select i1 ${nextMissed}, i32 -1, i32 ${above}`);
    B.line(`${answer} = select i1 ${missed}, i32 ${later}, i32 ${first}`);
    return answer;
  }
  const v = B.tmp(),
    inserted = B.tmp(),
    repeated = B.tmp(),
    equal = B.tmp();
  B.line(`${v} = load <16 x i8>, ptr ${at}, align 1`);
  B.line(`${inserted} = insertelement <16 x i8> poison, i8 ${byte}, i64 0`);
  B.line(
    `${repeated} = shufflevector <16 x i8> ${inserted}, <16 x i8> poison, <16 x i32> zeroinitializer`,
  );
  B.line(`${equal} = icmp eq <16 x i8> ${v}, ${repeated}`);
  if (form === "bitmask") {
    // vec_bitmask_first_match: a bit a lane, the low `count` active.
    const bits = B.tmp(),
      word = B.tmp(),
      active = B.tmp(),
      masked = B.tmp();
    B.line(`${bits} = bitcast <16 x i1> ${equal} to i16`);
    B.line(`${word} = zext i16 ${bits} to i32`);
    B.line(`${active} = trunc i64 ${count} to i32`);
    B.line(`${masked} = and i32 ${word}, ${lowBits(host, 32, active)}`);
    return lowestLane(host, 32, masked, 0);
  }
  // vec_nibble_first_match: each 16-bit pair of lane masks shifted right by
  // four and narrowed to its low byte holds lane 2k in bits 0-3 and lane
  // 2k + 1 in bits 4-7 (AArch64 `shrn`), the low `4 * count` bits active.
  const mask = B.tmp(),
    pairs = B.tmp(),
    shifted = B.tmp(),
    narrow = B.tmp(),
    word = B.tmp(),
    activeBits = B.tmp(),
    masked = B.tmp();
  B.line(`${mask} = sext <16 x i1> ${equal} to <16 x i8>`);
  B.line(`${pairs} = bitcast <16 x i8> ${mask} to <8 x i16>`);
  B.line(
    `${shifted} = lshr <8 x i16> ${pairs}, <i16 4, i16 4, i16 4, i16 4, i16 4, i16 4, i16 4, i16 4>`,
  );
  B.line(`${narrow} = trunc <8 x i16> ${shifted} to <8 x i8>`);
  B.line(`${word} = bitcast <8 x i8> ${narrow} to i64`);
  B.line(`${activeBits} = shl i64 ${count}, 2`);
  B.line(`${masked} = and i64 ${word}, ${lowBits(host, 64, activeBits)}`);
  return lowestLane(host, 64, masked, 2);
}

/** `bytes.firstEqual` (ir.ts): the search's answer as an exact integer in
 * -2..width-1. */
export function emitByteSearch(host: LlEmitter, e: ExprOf<"intrinsic">): LlValue {
  const B = host.B;
  const [receiverExpr, baseExpr, endExpr, needleExpr, widthExpr, tailExpr] = e.args;
  if (
    receiverExpr === undefined ||
    baseExpr === undefined ||
    endExpr === undefined ||
    needleExpr === undefined ||
    widthExpr?.kind !== "numLit" ||
    tailExpr?.kind !== "numLit"
  )
    throw new InternalCompilerError("bytes.firstEqual without its operands");
  const width = widthExpr.value === 4 ? 4 : 16;
  const receiver = host.emitReadReceiver(receiverExpr).name;
  const base = integerOperand(host, baseExpr);
  const end = integerOperand(host, endExpr);
  const needle = needleByte(host, needleExpr);
  const count = B.tmp(),
    owned = B.tmp();
  B.line(`${count} = sub i64 ${end}, ${base}`);
  B.line(`${owned} = icmp eq ptr ${emitBytesSharedStorage(host, receiver)}, null`);
  let runs = owned;
  if (tailExpr.value !== 1) {
    // The placement test: the window lies within the receiver.
    const length = emitBytesHeaderLength(host, receiver);
    const limit = B.tmp(),
      fits = B.tmp();
    let wideLength = length;
    if (host.sizeType === "i32") {
      wideLength = B.tmp();
      B.line(`${wideLength} = zext i32 ${length} to i64`);
    }
    B.line(`${limit} = add nuw nsw i64 ${base}, ${width}`);
    B.line(`${fits} = icmp ule i64 ${limit}, ${wideLength}`);
    runs = B.tmp();
    B.line(`${runs} = and i1 ${owned}, ${fits}`);
  }
  const from = B.currentLabel();
  const search = B.newLabel("bsearch.wide"),
    join = B.newLabel("bsearch.join");
  B.condBr(runs, search, join);
  B.startBlock(search);
  const at = B.tmp();
  B.line(`${at} = getelementptr inbounds i8, ptr ${emitBytesData(host, receiver)}, i64 ${base}`);
  const first =
    width === 4
      ? narrowSearch(host, at, needle.byte, count)
      : wideSearch(host, wideCompare(host), at, needle.byte, count);
  const found = B.tmp();
  B.line(`${found} = select i1 ${needle.valid}, i32 ${first}, i32 -1`);
  const searched = B.currentLabel();
  B.br(join);
  B.startBlock(join);
  const answer = B.tmp(),
    num = B.tmp();
  B.line(`${answer} = phi i32 [ -2, %${from} ], [ ${found}, %${searched} ]`);
  B.line(`${num} = sitofp i32 ${answer} to double`);
  return {
    name: num,
    type: F64,
    integer: { name: answer, type: "i32", signed: true, range: { min: -2, max: width - 1 } },
  };
}
