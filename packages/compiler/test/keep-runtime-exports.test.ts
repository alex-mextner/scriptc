import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { compile } from "../src/index.js";

test("--keep-exports preserves direct, named, and star re-exported runtime functions while ignoring type-only exports", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-keep-runtime-exports-"));
  try {
    await writeFile(
      join(dir, "types.ts"),
      `export interface Shape { value: number; }
export type Alias = number;
`,
    );
    await writeFile(
      join(dir, "leaf.ts"),
      `export function fromStar(x: number): number { return (x + 1) | 0; }
export function fromNamed(x: number): number { return (x + 2) | 0; }
function privateHelper(x: number): number { return (x + 99) | 0; }
`,
    );
    await writeFile(
      join(dir, "middle.ts"),
      `export * from "./leaf.js";
export function fromMiddle(x: number): number { return (x + 3) | 0; }
`,
    );
    const entry = join(dir, "entry.ts");
    await writeFile(
      entry,
      `export type * from "./types.js";
export type { Shape } from "./types.js";
export * from "./middle.js";
export { fromNamed as renamedExport } from "./leaf.js";
export function ownExport(x: number): number { return (x + 4) | 0; }
`,
    );
    const outPath = join(dir, "entry.ll");
    const result = await compile(entry, {
      outDir: dir,
      outPath,
      outputKind: "llvm",
      keepExports: true,
    });
    if (!result.ok) {
      throw new Error(result.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    }
    const ll = await readFile(outPath, "utf8");
    // Every runtime-exported function (direct, named re-export, transitive star re-export) is defined with external linkage (not internal).
    expect(ll).toMatch(/define\s+(?!internal\b)[^\n]*@"?[^"\s]*ownExport"?\(/);
    expect(ll).toMatch(/define\s+(?!internal\b)[^\n]*@"?[^"\s]*fromMiddle"?\(/);
    expect(ll).toMatch(/define\s+(?!internal\b)[^\n]*@"?[^"\s]*fromStar"?\(/);
    expect(ll).toMatch(/define\s+(?!internal\b)[^\n]*@"?[^"\s]*fromNamed"?\(/);
    // Unexported unreachable functions remain omitted.
    expect(ll).not.toContain("privateHelper");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
