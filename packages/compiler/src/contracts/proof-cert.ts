/* Verified proof certificate consumer (`scriptc-proof-cert/v1`).
 *
 * Consumes a prover's proof certificates, verifies source integrity via
 * exact BLAKE3-256 hashes over raw UTF-8 source bytes, and indexes verified
 * functions, span-attested buffer accesses, non-zero divisor attestations,
 * disjoint parameter pairs, and proven index ranges. */
import { readFileSync } from "node:fs";
import { basename, isAbsolute, resolve } from "node:path";
import type { IrClassDef, IrExpr, IrFunction, IrStmt, SrcLoc } from "../ir/ir.js";
import type { IntegerRange } from "../ir/integer-ranges.js";
import { byteNumberAccess } from "../ir/byte-numbers.js";
import { everyStmtList } from "../ir/traverse.js";
import type { SourceLocations } from "../backend/source-locations.js";

export const PROOF_CERT_SCHEMA = "scriptc-proof-cert/v1" as const;

export interface ProofSpan {
  startByte: number;
  endByte: number;
  line: number;
  col: number;
}

export interface ProofParam {
  index: number;
  name: string;
  aspects: string[];
}

export interface ProofAccess {
  span: ProofSpan;
  kind: string;
  receiver: string;
  width?: number;
  rule?: string;
  indexRange?: { min: number; max: number };
}

export interface ProofNonZeroDivisor {
  span: ProofSpan;
}

export interface ProofFunction {
  name: string;
  span: ProofSpan;
  claims: string[];
  params?: ProofParam[];
  disjointPairs?: [number, number][];
  accesses?: ProofAccess[];
  nonZeroDivisors?: ProofNonZeroDivisor[];
  /** Allocation sites (an object literal, a `new`) whose value the prover proved
   * step-local: it is read and passed down, never
   * returned past the step, stored in state, or live across a `yield` or an
   * `await`. Each is the exact span of the allocating expression. */
  stepLocal?: ProofSpan[];
}

export interface ProofModule {
  path: string;
  blake3: string;
  functions: ProofFunction[];
}

export interface ProofCert {
  schema: typeof PROOF_CERT_SCHEMA;
  prover: { tool: string; version: string };
  modules: ProofModule[];
}

export interface LoadedProofCert {
  cert: ProofCert;
  /** BLAKE3-256 hex digest of the raw certificate bytes (used for build/object cache keys). */
  certHash: string;
  /** Optional path the certificate was loaded from. */
  path?: string;
  /** Modules indexed by their 64-char lowercase hex BLAKE3 digest. */
  modulesByBlake3: ReadonlyMap<string, ProofModule>;
}

export type ParseProofCertResult =
  | { ok: true; loaded: LoadedProofCert }
  | { ok: false; error: string };

/* ─────────────────────────── Pure-TS BLAKE3-256 ────────────────────────── */

const BLAKE3_IV = new Uint32Array([
  0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
]);

const MSG_PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8] as const;

const CHUNK_START = 1;
const CHUNK_END = 2;
const PARENT = 4;
const ROOT = 8;
const BLOCK_LEN = 64;
const CHUNK_LEN = 1024;

function rotr32(x: number, n: number): number {
  return (x >>> n) | (x << (32 - n));
}

function g(
  s: Uint32Array,
  a: number,
  b: number,
  c: number,
  d: number,
  mx: number,
  my: number,
): void {
  s[a] = (s[a]! + s[b]! + mx) | 0;
  s[d] = rotr32(s[d]! ^ s[a]!, 16);
  s[c] = (s[c]! + s[d]!) | 0;
  s[b] = rotr32(s[b]! ^ s[c]!, 12);
  s[a] = (s[a]! + s[b]! + my) | 0;
  s[d] = rotr32(s[d]! ^ s[a]!, 8);
  s[c] = (s[c]! + s[d]!) | 0;
  s[b] = rotr32(s[b]! ^ s[c]!, 7);
}

function round(s: Uint32Array, m: Uint32Array): void {
  g(s, 0, 4, 8, 12, m[0]!, m[1]!);
  g(s, 1, 5, 9, 13, m[2]!, m[3]!);
  g(s, 2, 6, 10, 14, m[4]!, m[5]!);
  g(s, 3, 7, 11, 15, m[6]!, m[7]!);
  g(s, 0, 5, 10, 15, m[8]!, m[9]!);
  g(s, 1, 6, 11, 12, m[10]!, m[11]!);
  g(s, 2, 7, 8, 13, m[12]!, m[13]!);
  g(s, 3, 4, 9, 14, m[14]!, m[15]!);
}

function compress(
  cv: Uint32Array,
  blockWords: Uint32Array,
  counter: number,
  blockLen: number,
  flags: number,
): Uint32Array {
  const s = new Uint32Array(16);
  s.set(cv, 0);
  s[8] = BLAKE3_IV[0]!;
  s[9] = BLAKE3_IV[1]!;
  s[10] = BLAKE3_IV[2]!;
  s[11] = BLAKE3_IV[3]!;
  s[12] = counter >>> 0;
  s[13] = Math.floor(counter / 0x100000000) >>> 0;
  s[14] = blockLen >>> 0;
  s[15] = flags >>> 0;

  const m = new Uint32Array(blockWords);
  const nextM = new Uint32Array(16);
  for (let r = 0; r < 7; r++) {
    round(s, m);
    if (r < 6) {
      for (let i = 0; i < 16; i++) nextM[i] = m[MSG_PERM[i]!]!;
      m.set(nextM);
    }
  }
  for (let i = 0; i < 8; i++) {
    s[i] = (s[i]! ^ s[i + 8]!) >>> 0;
    s[i + 8] = (s[i + 8]! ^ cv[i]!) >>> 0;
  }
  return s;
}

function readBlockWords(input: Uint8Array, offset: number, len: number): Uint32Array {
  const block = new Uint8Array(BLOCK_LEN);
  if (len > 0) block.set(input.subarray(offset, offset + len), 0);
  const words = new Uint32Array(16);
  for (let i = 0; i < 16; i++) {
    const j = i * 4;
    words[i] =
      (block[j]! | (block[j + 1]! << 8) | (block[j + 2]! << 16) | (block[j + 3]! << 24)) >>> 0;
  }
  return words;
}

function parentCv(left: Uint32Array, right: Uint32Array, flags: number): Uint32Array {
  const words = new Uint32Array(16);
  words.set(left, 0);
  words.set(right, 8);
  return compress(BLAKE3_IV, words, 0, BLOCK_LEN, PARENT | flags).subarray(0, 8);
}

/** Compute the exact 64-lowercase-hex BLAKE3-256 digest of `input`. */
export function blake3Hex(input: Uint8Array | string): string {
  const bytes = typeof input === "string" ? Buffer.from(input, "utf8") : input;
  const totalLen = bytes.length;
  const totalChunks = totalLen === 0 ? 1 : Math.ceil(totalLen / CHUNK_LEN);
  const stack: Uint32Array[] = [];

  let finalOutputWords: Uint32Array | null = null;

  for (let chunkIndex = 0; chunkIndex < totalChunks; chunkIndex++) {
    const chunkStart = chunkIndex * CHUNK_LEN;
    const chunkLen = Math.min(CHUNK_LEN, totalLen - chunkStart);
    const isLastChunk = chunkIndex === totalChunks - 1;
    const singleChunk = totalChunks === 1;

    let cv: Uint32Array = new Uint32Array(BLAKE3_IV);
    const blockCount = chunkLen === 0 ? 1 : Math.ceil(chunkLen / BLOCK_LEN);
    for (let blockIdx = 0; blockIdx < blockCount; blockIdx++) {
      const bStart = chunkStart + blockIdx * BLOCK_LEN;
      const bLen = Math.min(BLOCK_LEN, chunkStart + chunkLen - bStart);
      let flags = 0;
      if (blockIdx === 0) flags |= CHUNK_START;
      if (blockIdx === blockCount - 1) flags |= CHUNK_END;
      if (singleChunk && blockIdx === blockCount - 1) flags |= ROOT;
      const words = readBlockWords(bytes, bStart, bLen);
      const out = compress(cv, words, chunkIndex, bLen, flags);
      if (singleChunk && blockIdx === blockCount - 1) {
        finalOutputWords = out.subarray(0, 8);
      } else {
        cv = out.subarray(0, 8);
      }
    }

    if (singleChunk) break;

    if (!isLastChunk) {
      let newCv: Uint32Array = cv;
      let completed = chunkIndex + 1;
      while ((completed & 1) === 0) {
        const left = stack.pop()!;
        newCv = parentCv(left, newCv, 0);
        completed >>>= 1;
      }
      stack.push(newCv);
    } else {
      let right: Uint32Array = cv;
      while (stack.length > 0) {
        const left = stack.pop()!;
        const isRoot = stack.length === 0;
        right = parentCv(left, right, isRoot ? ROOT : 0);
      }
      finalOutputWords = right;
    }
  }

  let hex = "";
  for (let i = 0; i < 8; i++) {
    const w = finalOutputWords![i]!;
    hex += (w & 0xff).toString(16).padStart(2, "0");
    hex += ((w >>> 8) & 0xff).toString(16).padStart(2, "0");
    hex += ((w >>> 16) & 0xff).toString(16).padStart(2, "0");
    hex += ((w >>> 24) & 0xff).toString(16).padStart(2, "0");
  }
  return hex;
}

/* ─────────────────────────── Schema Validation ─────────────────────────── */

const BLAKE3_HEX_RE = /^[0-9a-f]{64}$/;

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function isNonNegInt(v: unknown): v is number {
  return typeof v === "number" && Number.isInteger(v) && v >= 0;
}

function parseSpan(v: unknown, where: string): ProofSpan | string {
  if (!isRecord(v)) return `${where}: expected span object`;
  const { startByte, endByte, line, col } = v;
  if (!isNonNegInt(startByte) || !isNonNegInt(endByte) || endByte < startByte) {
    return `${where}: invalid byte span (${String(startByte)}..${String(endByte)})`;
  }
  if (!isNonNegInt(line) || line < 1 || !isNonNegInt(col) || col < 1) {
    return `${where}: invalid line/col (${String(line)}:${String(col)})`;
  }
  return { startByte, endByte, line, col };
}

function parseFunction(v: unknown, where: string): ProofFunction | string {
  if (!isRecord(v)) return `${where}: expected function object`;
  if (typeof v["name"] !== "string" || v["name"].length === 0) {
    return `${where}: missing non-empty function name`;
  }
  const span = parseSpan(v["span"], `${where}.span`);
  if (typeof span === "string") return span;
  if (!Array.isArray(v["claims"]) || !v["claims"].every((c) => typeof c === "string")) {
    return `${where}.claims: expected string[]`;
  }

  const out: ProofFunction = {
    name: v["name"],
    span,
    claims: [...(v["claims"] as string[])],
  };

  if (v["params"] !== undefined) {
    if (!Array.isArray(v["params"])) return `${where}.params: expected array`;
    const params: ProofParam[] = [];
    for (let i = 0; i < v["params"].length; i++) {
      const p = v["params"][i];
      if (
        !isRecord(p) ||
        !isNonNegInt(p["index"]) ||
        typeof p["name"] !== "string" ||
        !Array.isArray(p["aspects"]) ||
        !p["aspects"].every((a) => typeof a === "string")
      ) {
        return `${where}.params[${i}]: malformed parameter entry`;
      }
      params.push({
        index: p["index"],
        name: p["name"],
        aspects: [...(p["aspects"] as string[])],
      });
    }
    out.params = params;
  }

  if (v["disjointPairs"] !== undefined) {
    if (!Array.isArray(v["disjointPairs"])) return `${where}.disjointPairs: expected array`;
    const pairs: [number, number][] = [];
    for (let i = 0; i < v["disjointPairs"].length; i++) {
      const pair = v["disjointPairs"][i];
      if (
        !Array.isArray(pair) ||
        pair.length !== 2 ||
        !isNonNegInt(pair[0]) ||
        !isNonNegInt(pair[1]) ||
        pair[0] === pair[1]
      ) {
        return `${where}.disjointPairs[${i}]: expected distinct non-negative [i, j] pair`;
      }
      pairs.push([pair[0], pair[1]]);
    }
    out.disjointPairs = pairs;
  }

  if (v["accesses"] !== undefined) {
    if (!Array.isArray(v["accesses"])) return `${where}.accesses: expected array`;
    const accesses: ProofAccess[] = [];
    for (let i = 0; i < v["accesses"].length; i++) {
      const a = v["accesses"][i];
      if (!isRecord(a)) return `${where}.accesses[${i}]: expected object`;
      const aSpan = parseSpan(a["span"], `${where}.accesses[${i}].span`);
      if (typeof aSpan === "string") return aSpan;
      if (typeof a["kind"] !== "string" || typeof a["receiver"] !== "string") {
        return `${where}.accesses[${i}]: missing kind or receiver`;
      }
      const entry: ProofAccess = {
        span: aSpan,
        kind: a["kind"],
        receiver: a["receiver"],
      };
      if (a["width"] !== undefined) {
        if (!isNonNegInt(a["width"]) || a["width"] === 0) {
          return `${where}.accesses[${i}].width: expected positive integer`;
        }
        entry.width = a["width"];
      }
      if (a["rule"] !== undefined) {
        if (typeof a["rule"] !== "string") {
          return `${where}.accesses[${i}].rule: expected string`;
        }
        entry.rule = a["rule"];
      }
      if (a["indexRange"] !== undefined) {
        const ir = a["indexRange"];
        if (
          !isRecord(ir) ||
          typeof ir["min"] !== "number" ||
          typeof ir["max"] !== "number" ||
          !Number.isSafeInteger(ir["min"]) ||
          !Number.isSafeInteger(ir["max"]) ||
          ir["min"] > ir["max"]
        ) {
          return `${where}.accesses[${i}].indexRange: expected safe integer { min, max } with min <= max`;
        }
        entry.indexRange = { min: ir["min"], max: ir["max"] };
      }
      accesses.push(entry);
    }
    out.accesses = accesses;
  }

  if (v["nonZeroDivisors"] !== undefined) {
    if (!Array.isArray(v["nonZeroDivisors"])) return `${where}.nonZeroDivisors: expected array`;
    const divs: ProofNonZeroDivisor[] = [];
    for (let i = 0; i < v["nonZeroDivisors"].length; i++) {
      const d = v["nonZeroDivisors"][i];
      if (!isRecord(d)) return `${where}.nonZeroDivisors[${i}]: expected object`;
      const dSpan = parseSpan(d["span"], `${where}.nonZeroDivisors[${i}].span`);
      if (typeof dSpan === "string") return dSpan;
      divs.push({ span: dSpan });
    }
    out.nonZeroDivisors = divs;
  }

  if (v["stepLocal"] !== undefined) {
    if (!Array.isArray(v["stepLocal"])) return `${where}.stepLocal: expected array`;
    const sites: ProofSpan[] = [];
    for (let i = 0; i < v["stepLocal"].length; i++) {
      const span = parseSpan(v["stepLocal"][i], `${where}.stepLocal[${i}]`);
      if (typeof span === "string") return span;
      sites.push(span);
    }
    out.stepLocal = sites;
  }

  return out;
}

/** Parse and validate an `scriptc-proof-cert/v1` JSON payload. Fails closed on
 * any schema violation, malformed BLAKE3 hex, or invalid spans/ranges. */
export function parseProofCert(raw: Uint8Array | string, path?: string): ParseProofCertResult {
  const bytes = typeof raw === "string" ? Buffer.from(raw, "utf8") : raw;
  const certHash = blake3Hex(bytes);
  let parsed: unknown;
  try {
    parsed = JSON.parse(Buffer.from(bytes).toString("utf8"));
  } catch (err) {
    return {
      ok: false,
      error: `invalid proof certificate JSON: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
  return validateProofCertObject(parsed, certHash, path);
}

/** Validate a pre-parsed `ProofCert` object (for programmatic API callers). */
export function loadProofCertObject(cert: unknown, path?: string): ParseProofCertResult {
  let serialized: string;
  try {
    serialized = JSON.stringify(cert);
  } catch (err) {
    return {
      ok: false,
      error: `unserializable proof certificate: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
  return validateProofCertObject(cert, blake3Hex(serialized), path);
}

function validateProofCertObject(
  parsed: unknown,
  certHash: string,
  path?: string,
): ParseProofCertResult {
  if (!isRecord(parsed))
    return { ok: false, error: "proof certificate root must be a JSON object" };
  if (parsed["schema"] !== PROOF_CERT_SCHEMA) {
    return {
      ok: false,
      error: `unsupported proof certificate schema ${JSON.stringify(parsed["schema"])} (expected ${JSON.stringify(PROOF_CERT_SCHEMA)})`,
    };
  }
  const prover = parsed["prover"];
  if (
    !isRecord(prover) ||
    typeof prover["tool"] !== "string" ||
    prover["tool"].length === 0 ||
    typeof prover["version"] !== "string" ||
    prover["version"].length === 0
  ) {
    return { ok: false, error: "proof certificate missing valid prover.{tool, version}" };
  }
  if (!Array.isArray(parsed["modules"])) {
    return { ok: false, error: "proof certificate missing modules array" };
  }
  const modules: ProofModule[] = [];
  const modulesByBlake3 = new Map<string, ProofModule>();
  for (let i = 0; i < parsed["modules"].length; i++) {
    const m = parsed["modules"][i];
    const where = `modules[${i}]`;
    if (!isRecord(m)) return { ok: false, error: `${where}: expected object` };
    if (typeof m["path"] !== "string" || m["path"].length === 0) {
      return { ok: false, error: `${where}.path: expected non-empty string` };
    }
    if (typeof m["blake3"] !== "string" || !BLAKE3_HEX_RE.test(m["blake3"])) {
      return {
        ok: false,
        error: `${where}.blake3: expected 64-character lowercase hex BLAKE3 digest`,
      };
    }
    if (!Array.isArray(m["functions"])) {
      return { ok: false, error: `${where}.functions: expected array` };
    }
    const functions: ProofFunction[] = [];
    for (let j = 0; j < m["functions"].length; j++) {
      const fn = parseFunction(m["functions"][j], `${where}.functions[${j}]`);
      if (typeof fn === "string") return { ok: false, error: fn };
      functions.push(fn);
    }
    const modEntry: ProofModule = {
      path: m["path"],
      blake3: m["blake3"],
      functions,
    };
    modules.push(modEntry);
    modulesByBlake3.set(modEntry.blake3, modEntry);
  }

  return {
    ok: true,
    loaded: {
      cert: {
        schema: PROOF_CERT_SCHEMA,
        prover: { tool: prover["tool"], version: prover["version"] },
        modules,
      },
      certHash,
      ...(path === undefined ? {} : { path }),
      modulesByBlake3,
    },
  };
}

/** Read and validate a proof certificate file from disk. */
export function loadProofCertFile(filePath: string): ParseProofCertResult {
  const abs = resolve(filePath);
  let bytes: Uint8Array;
  try {
    bytes = readFileSync(abs);
  } catch (err) {
    return {
      ok: false,
      error: `could not read proof certificate '${abs}': ${err instanceof Error ? err.message : String(err)}`,
    };
  }
  return parseProofCert(bytes, abs);
}

/* ────────────────────── Span & Source Indexing Helpers ─────────────────── */

function normalizeSlashes(p: string): string {
  return p.replace(/\\/g, "/");
}

/** Whether a certificate module path refers to the compiled source file `sourceFile`. */
export function certPathMatchesSource(certModPath: string, sourceFile: string): boolean {
  if (certModPath === sourceFile) return true;
  const normCert = normalizeSlashes(certModPath);
  const normSrc = normalizeSlashes(sourceFile);
  if (normCert === normSrc) return true;
  if (isAbsolute(certModPath) && isAbsolute(sourceFile)) {
    return resolve(certModPath) === resolve(sourceFile);
  }
  const cleanRel = normCert.replace(/^\.\//, "");
  if (normSrc === cleanRel || normSrc.endsWith(`/${cleanRel}`)) return true;
  if (basename(normCert) === basename(normSrc) && !normCert.includes("/")) return true;
  return false;
}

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

export interface StaleProofMismatch {
  file: string;
  certPath: string;
  expectedBlake3: string;
  actualBlake3: string;
}

/** A simple linear relational precondition extracted from a BLAKE3-verified
 * `@checkfree` function's leading JSDoc `@requires` clause. Lowered to
 * `@llvm.assume` at function entry so LLVM can discharge explicit in-loop
 * length guards without runtime overhead. */
export type VerifiedRequire =
  | { kind: "nonNeg"; paramIndex: number }
  | {
      kind: "leBytesLength";
      paramIndex: number;
      offset: number;
      shift: number;
      bytesParamIndex: number;
      byteLength: boolean;
    };

/** Extract the JSDoc block immediately preceding `fnStartUtf16` in `source`,
 * returning null if any non-whitespace/non-export/non-decorator token intervenes. */
function leadingJsDocBlock(source: string, fnStartUtf16: number): string | null {
  const cursor = Math.min(Math.max(0, fnStartUtf16), source.length);
  // Skip whitespace and optional `export`/`default`/`declare` prefix between JSDoc and `function`.
  const prefixSlice = source.slice(0, cursor);
  const trimmedEnd = prefixSlice.replace(/(?:\b(?:export|default|async|declare)\b|\s)+$/, "");
  if (!trimmedEnd.endsWith("*/")) return null;
  const open = trimmedEnd.lastIndexOf("/**");
  if (open < 0) return null;
  // Ensure there is no earlier closing `*/` inside the matched span.
  const inner = trimmedEnd.slice(open + 3, -2);
  if (inner.includes("*/")) return null;
  return inner;
}

function parseSingleRequireClause(
  rawClause: string,
  paramIndexByName: ReadonlyMap<string, number>,
  bytesParamIndices: ReadonlySet<number>,
): VerifiedRequire[] {
  const clause = rawClause.trim();
  if (clause.length === 0) return [];
  // `ValidSlice(arr, 0, len)` -> `0 <= len` and `len <= arr.byteLength`
  const vs = /^ValidSlice\(\s*([A-Za-z_$][\w$]*)\s*,\s*0\s*,\s*([A-Za-z_$][\w$]*)\s*\)$/.exec(
    clause,
  );
  if (vs) {
    const arrIdx = paramIndexByName.get(vs[1]!);
    const lenIdx = paramIndexByName.get(vs[2]!);
    if (arrIdx !== undefined && lenIdx !== undefined && bytesParamIndices.has(arrIdx)) {
      return [
        { kind: "nonNeg", paramIndex: lenIdx },
        {
          kind: "leBytesLength",
          paramIndex: lenIdx,
          offset: 0,
          shift: 0,
          bytesParamIndex: arrIdx,
          byteLength: true,
        },
      ];
    }
    return [];
  }
  // `0 <= p` or `p >= 0`
  const nonNeg1 = /^0\s*<=\s*([A-Za-z_$][\w$]*)$/.exec(clause);
  const nonNeg2 = /^([A-Za-z_$][\w$]*)\s*>=\s*0$/.exec(clause);
  const nnName = nonNeg1?.[1] ?? nonNeg2?.[1];
  if (nnName !== undefined) {
    const pIdx = paramIndexByName.get(nnName);
    if (pIdx !== undefined && !bytesParamIndices.has(pIdx)) {
      return [{ kind: "nonNeg", paramIndex: pIdx }];
    }
    return [];
  }
  // `p <= arr.length` / `p + K <= arr.length` / `(p + K) <= arr.length`
  // `(p << S) <= arr.byteLength` / `p << S <= arr.byteLength`
  const leLen =
    /^\(?\s*([A-Za-z_$][\w$]*)(?:\s*\+\s*(\d+)|\s*<<\s*(\d+))?\s*\)?\s*<=\s*([A-Za-z_$][\w$]*)\.(length|byteLength)$/.exec(
      clause,
    );
  if (leLen) {
    const pIdx = paramIndexByName.get(leLen[1]!);
    const offset = leLen[2] !== undefined ? Number(leLen[2]) : 0;
    const shift = leLen[3] !== undefined ? Number(leLen[3]) : 0;
    const arrIdx = paramIndexByName.get(leLen[4]!);
    const byteLength = leLen[5] === "byteLength";
    if (
      pIdx !== undefined &&
      arrIdx !== undefined &&
      !bytesParamIndices.has(pIdx) &&
      bytesParamIndices.has(arrIdx) &&
      Number.isSafeInteger(offset) &&
      offset >= 0 &&
      offset <= 1024 &&
      Number.isInteger(shift) &&
      shift >= 0 &&
      shift <= 8
    ) {
      return [
        {
          kind: "leBytesLength",
          paramIndex: pIdx,
          offset,
          shift,
          bytesParamIndex: arrIdx,
          byteLength,
        },
      ];
    }
  }
  return [];
}

/** Indexed proof certificate bound against exact source texts: the files
 * as written, each location read through `positions` (SourceLocations), so a
 * certificate the prover made from the file binds where the build compiled the
 * file in a rewritten form. */
export class ProofCertIndex {
  private readonly fileHashes = new Map<string, string>();
  private readonly matchedModules = new Map<string, ProofModule>();
  private readonly methodNames = new Map<string, string>();
  readonly staleMismatches: readonly StaleProofMismatch[];

  constructor(
    readonly loaded: LoadedProofCert,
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
    const mismatches: StaleProofMismatch[] = [];
    for (const [file, text] of positions.files()) {
      const actual = blake3Hex(text);
      this.fileHashes.set(file, actual);
      const exactByHash = loaded.modulesByBlake3.get(actual);
      if (exactByHash !== undefined) {
        this.matchedModules.set(file, exactByHash);
        continue;
      }
      // Hash did not match any certified module; check if a cert module names this file
      // (indicating the source was modified after proof generation -> stale certificate).
      for (const mod of loaded.cert.modules) {
        if (certPathMatchesSource(mod.path, file)) {
          mismatches.push({
            file,
            certPath: mod.path,
            expectedBlake3: mod.blake3,
            actualBlake3: actual,
          });
          break;
        }
      }
    }
    this.staleMismatches = mismatches;
  }

  /** BLAKE3-256 hash of a compiled source file (if present in `sources`). */
  hashOf(file: string): string | undefined {
    return this.fileHashes.get(file);
  }

  /** The BLAKE3-verified certificate module for `file`, or null if absent/stale. */
  moduleForFile(file: string): ProofModule | null {
    return this.matchedModules.get(file) ?? null;
  }

  /** Find the BLAKE3-verified certificate function matching `fn`.
   * Strict matching only: exact `(startByte, endByte)` or exact `(line, col)`
   * within the BLAKE3-verified module (never fuzzy/nearest-site overlap). */
  functionFor(fn: IrFunction): ProofFunction | null {
    const mod = this.matchedModules.get(fn.loc.file);
    if (mod === null || mod === undefined) return null;
    const { startByte, endByte } = byteSpanOf(
      this.positions.span(fn.loc),
      this.positions.text(fn.loc.file),
    );
    // The class declaration owns its instance method's IR binding. Generated
    // helpers and inherited slots do not acquire the declaring method's grant.
    const method = this.methodNames.get(fn.name);
    if (method !== undefined) {
      return (
        mod.functions.find(
          (proof) =>
            proof.name === method &&
            proof.span.startByte === startByte &&
            proof.span.endByte === endByte,
        ) ?? null
      );
    }
    const pos = this.positions.position(fn.loc);
    const baseName = fn.name.replace(/\.(?:nativeNumber_*|int32Fallback|cb\d+)$/, "");
    const candidateNames = new Set<string>([fn.name, baseName]);
    if (fn.sourceName) candidateNames.add(fn.sourceName);

    // 1. Exact byte span match (with matching name)
    for (const cf of mod.functions) {
      if (!candidateNames.has(cf.name)) continue;
      if (
        (cf.span.startByte !== 0 || cf.span.endByte !== 0) &&
        cf.span.startByte === startByte &&
        cf.span.endByte === endByte
      ) {
        return cf;
      }
    }
    // 2. Exact (line, col) match (with matching name)
    if (pos !== null) {
      for (const cf of mod.functions) {
        if (!candidateNames.has(cf.name)) continue;
        if (cf.span.line === pos.line && cf.span.col === pos.column) return cf;
      }
    }
    return null;
  }

  /** Whether a node's source location matches an attested certificate span.
   * Strict exact match only: exact `(startByte, endByte)` when byte offsets
   * are provided, or exact `(line, col)` when byte offsets are omitted (`0..0`).
   * For `bytesSet` statements (`a[i] = v`), IR `loc` covers the assignment
   * statement while a prover may emit the exact LHS `a[i]` span starting at the
   * same `startByte` (with `endByte <= stmtEndByte`). */
  matchesSpan(loc: SrcLoc, span: ProofSpan, allowPrefixInStmt = false): boolean {
    const { startByte, endByte } = byteSpanOf(
      this.positions.span(loc),
      this.positions.text(loc.file),
    );
    const hasBytes = span.startByte !== 0 || span.endByte !== 0;
    if (hasBytes) {
      if (span.startByte === startByte && span.endByte === endByte) return true;
      if (allowPrefixInStmt && span.startByte === startByte && span.endByte <= endByte) {
        return true;
      }
      return false;
    }
    const pos = this.positions.position(loc);
    return pos !== null && span.line === pos.line && span.col === pos.column;
  }

  /** Collect every TypedArray / DataView / Buffer access node in `fn` whose
   * source span, receiver name, and access kind are unambiguously attested by
   * `certFn.accesses`, along with any attested `indexRange` per index expression. */
  attestedAccesses(
    fn: IrFunction,
    certFn: ProofFunction,
  ): { nodes: Set<IrExpr | IrStmt>; indexRanges: Map<IrExpr, IntegerRange> } {
    const nodes = new Set<IrExpr | IrStmt>();
    const indexRanges = new Map<IrExpr, IntegerRange>();
    const accesses = certFn.accesses;
    if (!accesses || accesses.length === 0 || fn.async || fn.generator) {
      return { nodes, indexRanges };
    }

    const localNames = new Map<string, string>();
    for (const l of fn.locals) localNames.set(l.id, l.name);
    for (const p of fn.params) localNames.set(p.localId, p.name);

    const receiverMatches = (recv: IrExpr | undefined, attestedRecv: string): boolean => {
      if (recv === undefined) return false;
      if (recv.kind === "varRef") {
        const name = localNames.get(recv.localId);
        return name !== undefined && (attestedRecv === name || attestedRecv === recv.localId);
      }
      if (recv.kind === "fieldGet") {
        if (attestedRecv === recv.field) return true;
        if (recv.obj.kind === "varRef") {
          const objName = localNames.get(recv.obj.localId);
          if (objName !== undefined && attestedRecv === `${objName}.${recv.field}`) return true;
        }
        return false;
      }
      return false;
    };

    const findMatch = (
      loc: SrcLoc,
      recv: IrExpr | undefined,
      allowedKinds: readonly string[],
      allowPrefixInStmt: boolean,
    ): ProofAccess | null => {
      let matched: ProofAccess | null = null;
      for (const a of accesses) {
        if (!allowedKinds.includes(a.kind)) continue;
        if (!this.matchesSpan(loc, a.span, allowPrefixInStmt)) continue;
        if (!receiverMatches(recv, a.receiver)) continue;
        // Ambiguous duplicate attestation -> fail closed.
        if (matched !== null) return null;
        matched = a;
      }
      return matched;
    };

    const recordIndexRange = (indexExpr: IrExpr | undefined, access: ProofAccess): void => {
      if (indexExpr === undefined || access.indexRange === undefined) return;
      const prev = indexRanges.get(indexExpr);
      const next = access.indexRange;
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
          if (e.method === "get") {
            const match = findMatch(e.loc, e.receiver, ["typedArrayGet"], false);
            if (match !== null) {
              nodes.add(e);
              recordIndexRange(e.args[0], match);
            }
          } else if (e.method === "setFrom") {
            const match = findMatch(e.loc, e.receiver, ["typedArraySet"], true);
            if (match !== null) {
              nodes.add(e);
              recordIndexRange(e.args[1], match);
            }
          } else if (bn !== null) {
            const kinds = bn.write
              ? bn.dataView
                ? ["dataViewSet"]
                : ["bufferWrite"]
              : bn.dataView
                ? ["dataViewGet"]
                : ["bufferRead"];
            const match = findMatch(e.loc, e.receiver, kinds, false);
            if (match !== null) {
              nodes.add(e);
              recordIndexRange(e.args[bn.offsetArg], match);
            }
          }
        } else if (e.kind === "call" && e.callee.startsWith("%bytes.idxOr.")) {
          const match = findMatch(e.loc, e.args[0], ["typedArrayGet"], false);
          if (match !== null) {
            nodes.add(e);
            recordIndexRange(e.args[1], match);
          }
        } else if (
          e.kind === "libCall" &&
          (e.fn === "bigint.dataViewGet" ||
            e.fn === "bigint.bufferRead" ||
            e.fn === "bigint.dataViewSet" ||
            e.fn === "bigint.bufferWrite")
        ) {
          const kindMap: Record<string, readonly string[]> = {
            "bigint.dataViewGet": ["dataViewGet"],
            "bigint.bufferRead": ["bufferRead"],
            "bigint.dataViewSet": ["dataViewSet"],
            "bigint.bufferWrite": ["bufferWrite"],
          };
          const match = findMatch(e.loc, e.args[0], kindMap[e.fn]!, false);
          if (match !== null) {
            nodes.add(e);
            const idxExpr = e.fn === "bigint.bufferWrite" ? e.args[2] : e.args[1];
            recordIndexRange(idxExpr, match);
          }
        }
        return true;
      },
      stmt: (s) => {
        if (s.kind === "bytesSet") {
          const match = findMatch(s.loc, s.arr, ["typedArraySet"], true);
          if (match !== null) {
            nodes.add(s);
            recordIndexRange(s.index, match);
          }
        }
        return true;
      },
    });

    return { nodes, indexRanges };
  }

  /** Collect every `bigint.div` / `bigint.mod` IR node attested in `certFn.nonZeroDivisors`. */
  attestedNonZeroDivisors(fn: IrFunction, certFn: ProofFunction): Set<IrExpr> {
    const out = new Set<IrExpr>();
    const divs = certFn.nonZeroDivisors;
    if (!divs || divs.length === 0) return out;
    everyStmtList(fn.body, {
      expr: (e) => {
        if (
          e.kind === "libCall" &&
          (e.fn === "bigint.div" || e.fn === "bigint.mod") &&
          e.args.length === 2
        ) {
          for (const d of divs) {
            if (this.matchesSpan(e.loc, d.span) || this.matchesSpan(e.args[1]!.loc, d.span)) {
              out.add(e);
              break;
            }
          }
        }
        return true;
      },
      stmt: () => true,
    });
    return out;
  }

  /** The allocations of `fn` attested step-local by `certFn.stepLocal`: an
   * object literal or a `new` whose source span is exactly an attested one.
   * Generators and async functions get none: their frames outlive a step. */
  attestedStepLocal(fn: IrFunction, certFn: ProofFunction): Set<IrExpr> {
    const out = new Set<IrExpr>();
    const sites = certFn.stepLocal;
    if (!sites || sites.length === 0 || fn.async || fn.generator) return out;
    everyStmtList(fn.body, {
      expr: (e) => {
        if (
          (e.kind === "recordLit" || e.kind === "new") &&
          sites.some((span) => this.matchesSpan(e.loc, span))
        )
          out.add(e);
        return true;
      },
      stmt: () => true,
    });
    return out;
  }

  /** Extract verified `@requires` relational preconditions from the leading
   * JSDoc of a BLAKE3-verified `@checkfree` function. Never extracts anything
   * for uncertified functions or functions without the `"checkfree"` claim. */
  verifiedRequires(fn: IrFunction, certFn: ProofFunction): VerifiedRequire[] {
    if (!certFn.claims.includes("checkfree") || fn.async || fn.generator) return [];
    const source = this.positions.text(fn.loc.file);
    if (source === undefined) return [];
    const jsdoc = leadingJsDocBlock(source, this.positions.span(fn.loc).start);
    if (jsdoc === null || !jsdoc.includes("@requires")) return [];
    const paramIndexByName = new Map<string, number>();
    const bytesParamIndices = new Set<number>();
    for (let i = 0; i < fn.params.length; i++) {
      const p = fn.params[i]!;
      paramIndexByName.set(p.name, i);
      if (p.type.kind === "bytes") bytesParamIndices.add(i);
    }
    const out: VerifiedRequire[] = [];
    for (const rawLine of jsdoc.split(/\r?\n/)) {
      const cleaned = rawLine.replace(/^\s*\*?\s*/, "");
      const m = /^@requires\s+(.+)$/.exec(cleaned);
      if (!m) continue;
      for (const req of parseSingleRequireClause(m[1]!, paramIndexByName, bytesParamIndices)) {
        out.push(req);
      }
    }
    return out;
  }
}
