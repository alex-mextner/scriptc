/* Pure-TS BLAKE3-256: the digest of a source file named in artifact origins. */

const BLAKE3_IV = new Uint32Array([
  0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
]);

const MSG_PERM = new Uint8Array([2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]);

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

/** Compute the exact 32-byte BLAKE3-256 digest of `input`. */
export function blake3(input: Uint8Array | string): Uint8Array {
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

  const out = new Uint8Array(32);
  for (let i = 0; i < 8; i++) {
    const w = finalOutputWords![i]!;
    out[i * 4] = w & 0xff;
    out[i * 4 + 1] = (w >>> 8) & 0xff;
    out[i * 4 + 2] = (w >>> 16) & 0xff;
    out[i * 4 + 3] = (w >>> 24) & 0xff;
  }
  return out;
}

/** Compute the exact 64-lowercase-hex BLAKE3-256 digest of `input`. */
export function blake3Hex(input: Uint8Array | string): string {
  const digest = blake3(input);
  let hex = "";
  for (let i = 0; i < digest.length; i++) {
    hex += digest[i]!.toString(16).padStart(2, "0");
  }
  return hex;
}
