import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { compile, deserializeModule } from "../index.js";

/** The `immutableParams` contract of `source` compiled as kept exports. */
async function immutableParams(source: string): Promise<readonly string[]> {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-immutable-params-"));
  try {
    const entry = join(dir, "main.ts"),
      output = join(dir, "main.ir.json");
    await writeFile(entry, source);
    const result = await compile(entry, {
      outDir: dir,
      outPath: output,
      outputKind: "ir",
      keepExports: true,
    });
    if (!result.ok)
      throw new Error(result.diagnostics.map((item) => `${item.code}: ${item.message}`).join("\n"));
    const mod = deserializeModule(await readFile(output, "utf8"));
    return mod.contracts?.immutableParams ?? [];
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

const COLUMNS = `
const sinks: ((col: Uint8Array) => number)[] = [(col) => col.length];
function peek(col: Uint8Array): number {
  return col[0]! + col.byteLength;
}
function poke(col: Uint8Array): number {
  col[0] = 2;
  return 0;
}
export function reads(cols: readonly Uint8Array[]): number {
  let s = 0;
  for (const col of cols) {
    const view = new DataView(col.buffer, col.byteOffset, col.byteLength);
    s += view.getUint8(0) + col.subarray(1).length;
  }
  return s;
}
export function readsInCallee(cols: readonly Uint8Array[]): number {
  return peek(cols[0]!);
}
export function copiesOut(cols: readonly Uint8Array[]): number {
  const out = new Uint8Array(4);
  out.set(cols[0]!);
  out[1] = 9;
  return out[0]!;
}
export function writesElement(cols: readonly Uint8Array[]): number {
  cols[0]![0] = 1;
  return 0;
}
export function writesView(cols: readonly Uint8Array[]): number {
  const col = cols[0]!;
  new DataView(col.buffer, col.byteOffset, col.byteLength).setUint8(0, 1);
  return 0;
}
export function fillsSubarray(cols: readonly Uint8Array[]): number {
  cols[0]!.subarray(1).fill(7);
  return 0;
}
export function writesInCallee(cols: readonly Uint8Array[]): number {
  return poke(cols[0]!);
}
export function handsToFunctionValue(cols: readonly Uint8Array[]): number {
  return sinks[0]!(cols[0]!);
}
`;

test("a column list is immutable only where no write reaches an element, a buffer or a view of it", async () => {
  // A host never hands a shared slice to code that writes it. A
  // same-signature body that writes, or hands an element to code no pass
  // reads, proves nothing.
  expect(await immutableParams(COLUMNS)).toEqual(
    ["copiesOut\u00000", "reads\u00000", "readsInCallee\u00000"].sort(),
  );
});
