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
