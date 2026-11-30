/* Three proven first-equal byte searches (backend/llvm/byte-searches.ts) and
 * a driver over every window, needle and placement of a 64-byte buffer, for
 * the lowering's tests to compare against Node. */
import { mkdir, mkdtemp, symlink } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { EntryRequirements } from "../src/contracts/facts.js";
import {
  type LiteralByteSearch,
  type LiteralFunction,
  literalFacts,
  spanOf,
} from "./literal-facts.js";
const repoRoot = join(import.meta.dirname, "../../..");

export async function scratch(prefix: string): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), prefix));
  const scope = join(dir, "node_modules", "@scriptc");
  await mkdir(scope, { recursive: true });
  await symlink(join(repoRoot, "packages", "types"), join(scope, "types"), "dir");
  return dir;
}

/** The searches, each its own loop text so a span names one of them. */
const searchDv = `function searchDv(view: DataView, from: Int32, to: Int32, byte: Int32): Int32 {
  if (from < 0 || to < from || to > view.byteLength) return -2;
  for (let i: Int32 = from; i < to; i = (i + 1) | 0) {
    if (view.getUint8(i) === byte) return (i - from) | 0;
  }
  return -1;
}`;
const searchDvLoop = `for (let i: Int32 = from; i < to; i = (i + 1) | 0) {
    if (view.getUint8(i) === byte) return (i - from) | 0;
  }`;
const searchU8 = `function searchU8(bytes: Uint8Array, lo: Int32, hi: Int32, key: Int32): Int32 {
  if (lo < 0 || hi < lo || hi > bytes.length) return -2;
  for (let j: Int32 = lo; j < hi; j = (j + 1) | 0) {
    if (key === bytes[j]) return (j - lo) | 0;
  }
  return -1;
}`;
const searchU8Loop = `for (let j: Int32 = lo; j < hi; j = (j + 1) | 0) {
    if (key === bytes[j]) return (j - lo) | 0;
  }`;
const search4 = `function search4(cell: DataView, at: Int32, stop: Int32, edge: Int32): Int32 {
  if (at < 0 || stop < at || stop > cell.byteLength) return -2;
  for (let k: Int32 = at; k < stop; k = (k + 1) | 0) {
    if (cell.getUint8(k) === edge) return (k - at) | 0;
  }
  return -1;
}`;
const search4Loop = `for (let k: Int32 = at; k < stop; k = (k + 1) | 0) {
    if (cell.getUint8(k) === edge) return (k - at) | 0;
  }`;

/** Every (from, count, needle) over a 64-byte buffer with runs of equal
 * bytes, so windows hold duplicates and unsorted bytes; needles past a byte
 * (-1, 256) equal none. A window reaching past byte 48 has no 16-byte tail
 * and takes the placement test's scalar arm. */
const driver = `
const buf = new Uint8Array(64);
for (let i: Int32 = 0; i < 64; i = (i + 1) | 0) buf[i] = (Math.imul(i, 37) >> 3) & 15;
const view = new DataView(buf.buffer);
const needles: Int32[] = [-1, 0, 3, 7, 15, 255, 256];
let hash: Int32 = 0;
let hits: Int32 = 0;
for (let from: Int32 = 0; from < 64; from = (from + 1) | 0) {
  for (let count: Int32 = 0; count <= 16 && from + count <= 64; count = (count + 1) | 0) {
    for (const needle of needles) {
      const to: Int32 = (from + count) | 0;
      const a = searchDv(view, from, to, needle);
      const b = from + 16 <= 64 ? searchU8(buf, from, to, needle) : a;
      const c = count <= 4 && from + 4 <= 64 ? search4(view, from, to, needle) : a;
      if (a >= 0) hits = (hits + 1) | 0;
      hash = (Math.imul(hash, 31) + a * 7 + b * 5 + c * 3 + 11) | 0;
    }
  }
}
console.log(hash, hits);
`;

export const source = `import type { Int32 } from "@scriptc/types";
${searchDv}
${searchU8}
${search4}
${driver}`;

function search(
  text: string,
  loop: string,
  fact: Omit<LiteralByteSearch, "span">,
  requirements: EntryRequirements | null = null,
): LiteralFunction {
  const name = /^function (\w+)/.exec(text)![1]!;
  return {
    name,
    span: spanOf(source, text),
    requirements,
    byteSearches: [{ span: spanOf(source, loop), ...fact }],
  };
}

export const proven = (entry: string, functions: readonly LiteralFunction[]) =>
  literalFacts([{ path: entry, text: source, functions }]);

export const granted = [
  search(searchDv, searchDvLoop, {
    kind: "dataViewGet",
    receiver: "view",
    base: "from",
    end: "to",
    needle: "byte",
    width: 16,
    tail: "selector",
  }),
  search(searchU8, searchU8Loop, {
    kind: "typedArrayGet",
    receiver: "bytes",
    base: "lo",
    end: "hi",
    needle: "key",
    width: 16,
    tail: "proven",
  }),
  search(search4, search4Loop, {
    kind: "dataViewGet",
    receiver: "cell",
    base: "at",
    end: "stop",
    needle: "edge",
    width: 4,
    tail: "selector",
  }),
];

export function fnBody(ll: string, name: string): string {
  const m = new RegExp(
    `^define [^\\n]*@sc_b?f_${name}(?:\\.i32)?\\([^\\n]*\\)[^\\n]*\\{[\\s\\S]*?^\\}`,
    "m",
  ).exec(ll);
  if (!m) throw new Error(`missing LLVM function ${name}`);
  return m[0];
}
