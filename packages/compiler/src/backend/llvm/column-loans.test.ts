import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { compile } from "../../index.js";
import { COLUMN_LOAN_SUFFIX } from "./region-groups.js";

/** The functions `source`'s kept-export LLVM IR defines under a loan name. */
async function loanEntries(source: string): Promise<string[]> {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-column-loans-"));
  try {
    const entry = join(dir, "main.ts"),
      output = join(dir, "main.ll");
    await writeFile(entry, source);
    const result = await compile(entry, {
      outDir: dir,
      outPath: output,
      outputKind: "llvm",
      keepExports: true,
    });
    if (!result.ok)
      throw new Error(result.diagnostics.map((item) => `${item.code}: ${item.message}`).join("\n"));
    const text = await readFile(output, "utf8");
    const names: string[] = [];
    for (const m of text.matchAll(/^define [^@]*@"([^"]+)"\(/gm))
      if (m[1]!.endsWith(COLUMN_LOAN_SUFFIX))
        names.push(m[1]!.slice(0, -COLUMN_LOAN_SUFFIX.length));
    return names.sort();
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

test("a kept export is callable as a loan only when it keeps and writes none of its column lists", async () => {
  const entries = await loanEntries(`
const stash: Uint8Array[] = [];
export function sums(cols: readonly Uint8Array[], rows: number): number {
  let s = 0;
  for (const col of cols) {
    const view = new DataView(col.buffer, col.byteOffset, col.byteLength);
    for (let r = 0; r < rows && r < col.byteLength; r++) s += view.getUint8(r);
  }
  return s;
}
export function sumsTwo(a: readonly Uint8Array[], b: readonly Uint8Array[]): number {
  return sums(a, 1) + sums(b, 1);
}
export function keepsOne(cols: readonly Uint8Array[], rows: number): number {
  stash.push(cols[0]!);
  return rows;
}
export function writesOne(cols: readonly Uint8Array[], rows: number): number {
  cols[0]![0] = rows;
  return rows;
}
export function keepsTheSecond(a: readonly Uint8Array[], b: readonly Uint8Array[]): number {
  stash.push(b[0]!);
  return sums(a, 1);
}
`);
  // The same signatures, but a kept element, a write or one kept list of
  // two: no loan name, so no binding that lends them links.
  expect(entries).toEqual(["sums", "sumsTwo"]);
});

test("a kept export stays callable as a loan across pure selector helpers, and refuses escaping or mutating uses", async () => {
  const positive = await loanEntries(`
function readByte(col: Uint8Array, i: number): number {
  return i < col.byteLength ? col[i]! : 0;
}

function pick(which: number, a: Uint8Array, b: Uint8Array): Uint8Array {
  return which === 0 ? a : b;
}

function pickOuter(which: number, a: Uint8Array, b: Uint8Array, c: Uint8Array): Uint8Array {
  if (which === 2) return c;
  return pick(which, a, b);
}

function pickSubarray(which: number, a: Uint8Array, b: Uint8Array): Uint8Array {
  return pick(which, a, b).subarray(0, 4);
}

function evalSelected(which: number, a: Uint8Array, b: Uint8Array, idx: number): number {
  return readByte(pick(which, a, b), idx);
}

export function selectRead(cols: readonly Uint8Array[], which: number): number {
  const a = cols[0]!;
  const b = cols.length > 1 ? cols[1]! : a;
  return readByte(pick(which, a, b), 0);
}

export function selectTwoHopRead(cols: readonly Uint8Array[], which: number): number {
  const a = cols[0]!;
  const b = cols.length > 1 ? cols[1]! : a;
  const c = cols.length > 2 ? cols[2]! : a;
  return readByte(pickOuter(which, a, b, c), 0);
}

export function selectBoundRead(cols: readonly Uint8Array[], which: number): number {
  const a = cols[0]!;
  const b = cols.length > 1 ? cols[1]! : a;
  const chosen = pick(which, a, b);
  return readByte(chosen, 0);
}

export function selectSubarrayRead(cols: readonly Uint8Array[], which: number): number {
  const a = cols[0]!;
  const b = cols.length > 1 ? cols[1]! : a;
  return readByte(pickSubarray(which, a, b), 0);
}

export function selectThroughHelper(cols: readonly Uint8Array[], which: number): number {
  const a = cols[0]!;
  const b = cols.length > 1 ? cols[1]! : a;
  return evalSelected(which, a, b, 0);
}
`);
  expect(positive).toEqual([
    "selectBoundRead",
    "selectRead",
    "selectSubarrayRead",
    "selectThroughHelper",
    "selectTwoHopRead",
  ]);

  const negative = await loanEntries(`
const stash: Uint8Array[] = [];
const savedFns: (() => number)[] = [];

function readByte(col: Uint8Array, i: number): number {
  return i < col.byteLength ? col[i]! : 0;
}

function pick1(which: number, a: Uint8Array, b: Uint8Array): Uint8Array {
  return which === 0 ? a : b;
}

function pick2(which: number, a: Uint8Array, b: Uint8Array): Uint8Array {
  return which === 0 ? a : b;
}

function pick3(which: number, a: Uint8Array, b: Uint8Array): Uint8Array {
  return which === 0 ? a : b;
}

function pick4(which: number, a: Uint8Array, b: Uint8Array): Uint8Array {
  return which === 0 ? a : b;
}

function pick5(which: number, a: Uint8Array, b: Uint8Array): Uint8Array {
  return which === 0 ? a : b;
}

function pick6Inner(which: number, a: Uint8Array, b: Uint8Array): Uint8Array {
  return which === 0 ? a : b;
}

function pick6Outer(which: number, a: Uint8Array, b: Uint8Array, c: Uint8Array): Uint8Array {
  if (which === 2) return c;
  return pick6Inner(which, a, b);
}

function pick7(which: number, a: Uint8Array, b: Uint8Array): Uint8Array {
  return which === 0 ? a : b;
}

function stashAndReturn(a: Uint8Array, b: Uint8Array): Uint8Array {
  stash.push(a);
  return b;
}

function stashSelfAndReturn(a: Uint8Array): Uint8Array {
  stash.push(a);
  return a;
}

function mutateAndReturn(a: Uint8Array): Uint8Array {
  if (a.byteLength > 0) a[0] = 1;
  return a;
}

export function storesSelected(cols: readonly Uint8Array[], which: number): number {
  const a = cols[0]!;
  const b = cols.length > 1 ? cols[1]! : a;
  stash.push(pick1(which, a, b));
  return 0;
}

export function storesSelectedLocal(cols: readonly Uint8Array[], which: number): number {
  const a = cols[0]!;
  const b = cols.length > 1 ? cols[1]! : a;
  const chosen = pick2(which, a, b);
  stash.push(chosen);
  return 0;
}

export function capturesSelected(cols: readonly Uint8Array[], which: number): number {
  const a = cols[0]!;
  const b = cols.length > 1 ? cols[1]! : a;
  const chosen = pick3(which, a, b);
  savedFns.push(() => readByte(chosen, 0));
  return 0;
}

export function returnsSelected(cols: readonly Uint8Array[], which: number): Uint8Array {
  const a = cols[0]!;
  const b = cols.length > 1 ? cols[1]! : a;
  return pick4(which, a, b);
}

export function returnsSelectedLocal(cols: readonly Uint8Array[], which: number): Uint8Array {
  const a = cols[0]!;
  const b = cols.length > 1 ? cols[1]! : a;
  const chosen = pick5(which, a, b);
  return chosen;
}

export function storesTwoHopSelected(cols: readonly Uint8Array[], which: number): number {
  const a = cols[0]!;
  const b = cols.length > 1 ? cols[1]! : a;
  const c = cols.length > 2 ? cols[2]! : a;
  stash.push(pick6Outer(which, a, b, c));
  return 0;
}

export function helperStoresArg(cols: readonly Uint8Array[]): number {
  const a = cols[0]!;
  const b = cols.length > 1 ? cols[1]! : a;
  return readByte(stashAndReturn(a, b), 0);
}

export function helperStoresSelf(cols: readonly Uint8Array[]): number {
  return readByte(stashSelfAndReturn(cols[0]!), 0);
}

export function helperMutatesSelf(cols: readonly Uint8Array[]): number {
  return readByte(mutateAndReturn(cols[0]!), 0);
}

export function callerWritesSelected(cols: readonly Uint8Array[], which: number): number {
  const a = cols[0]!;
  const b = cols.length > 1 ? cols[1]! : a;
  pick7(which, a, b)[0] = 1;
  return 0;
}
`);
  expect(negative).toEqual([]);
});
