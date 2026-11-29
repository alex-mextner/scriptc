import { spawnSync } from "node:child_process";
import { mkdir, mkdtemp, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { compile } from "../src/index.js";

const repoRoot = join(import.meta.dirname, "../../..");

/** Write one module into a scratch directory that resolves `@scriptc/types`, run `use` on it, and clean up. */
async function inModule<T>(
  source: string,
  use: (entry: string, dir: string) => Promise<T>,
): Promise<T> {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-nothrow-"));
  try {
    const scopeDir = join(dir, "node_modules", "@scriptc");
    await mkdir(scopeDir, { recursive: true });
    await symlink(join(repoRoot, "packages", "types"), join(scopeDir, "types"), "dir");
    const entry = join(dir, "main.ts");
    await writeFile(entry, source);
    return await use(entry, dir);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

/** Compile one module to LLVM text and answer the compile result. */
export function check(source: string) {
  return inModule(source, (entry, dir) =>
    compile(entry, { outDir: dir, outPath: join(dir, "out.ll"), outputKind: "llvm" }),
  );
}

/** The diagnostics of a compile result as code and message; empty when it compiled. */
export function messages(result: Awaited<ReturnType<typeof check>>): string[] {
  return result.ok ? [] : result.diagnostics.map((d) => `${d.code}: ${d.message}`);
}

/** How a process ended: its exit status, the signal that stopped it, and what it printed. */
export interface Outcome {
  status: number | null;
  signal: string | null;
  stdout: string;
}

/** Compile one module to an executable, then run it and Node on the same module. */
export function runBoth(source: string): Promise<{ compiled: Outcome; node: Outcome }> {
  return inModule(source, async (entry, dir) => {
    const out = join(dir, "out");
    const result = await compile(entry, { outDir: dir, outPath: out });
    if (!result.ok) throw new Error(`compile refused: ${messages(result).join("; ")}`);
    const outcome = (run: ReturnType<typeof spawnSync>): Outcome => ({
      status: run.status,
      signal: run.signal,
      stdout: String(run.stdout),
    });
    return {
      compiled: outcome(spawnSync(out, { encoding: "utf8" })),
      node: outcome(spawnSync(process.execPath, [entry], { encoding: "utf8" })),
    };
  });
}
