// A caller-lent step region: allocations a verified
// certificate attests step-local take a bump region the host binds for the
// step, and resets when the step ends or yields.
import { execFile } from "node:child_process";
import { mkdtemp, readFile, rm, symlink, writeFile, mkdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { expect, test } from "vitest";
import {
  blake3Hex,
  compile,
  compileC,
  PROOF_CERT_SCHEMA,
  type ProofCert,
  type ProofSpan,
} from "../src/index.js";

const execFileAsync = promisify(execFile);
const repoRoot = join(import.meta.dirname, "../../..");

async function linkScriptcTypes(dir: string): Promise<void> {
  const scopeDir = join(dir, "node_modules", "@scriptc");
  await mkdir(scopeDir, { recursive: true });
  await symlink(join(repoRoot, "packages", "types"), join(scopeDir, "types"), "dir");
}

function spanOf(source: string, needle: string): ProofSpan {
  const idx = source.indexOf(needle);
  if (idx < 0) throw new Error(`needle not found: ${needle}`);
  const prefix = source.slice(0, idx);
  const lines = prefix.split("\n");
  return {
    startByte: Buffer.byteLength(prefix, "utf8"),
    endByte: Buffer.byteLength(source.slice(0, idx + needle.length), "utf8"),
    line: lines.length,
    col: lines[lines.length - 1]!.length + 1,
  };
}

/** A certificate for `entry` whose function `fn` attests `stepLocal` sites. */
function certFor(
  entry: string,
  source: string,
  fn: { name: string; decl: string; stepLocal: string[] }[],
): ProofCert {
  return {
    schema: PROOF_CERT_SCHEMA,
    prover: { tool: "prover", version: "0.1.0" },
    modules: [
      {
        path: entry,
        blake3: blake3Hex(source),
        functions: fn.map((f) => ({
          name: f.name,
          span: spanOf(source, f.decl),
          claims: [],
          stepLocal: f.stepLocal.map((needle) => spanOf(source, needle)),
        })),
      },
    ],
  };
}

// A step that builds a batch of scalar records it only reads: every record
// dies with the step.
const STEP = `interface Point {
  x: number;
  y: number;
}
function point(i: number): Point {
  return { x: i, y: i * 2 };
}
export function step(n: number): number {
  const points: Point[] = [];
  for (let i = 0; i < n; i++) points.push(point(i));
  let sum = 0;
  for (const p of points) sum += p.x + p.y;
  return sum;
}
`;
const STEP_SITE = "{ x: i, y: i * 2 }";

async function inDir<T>(prefix: string, run: (dir: string) => Promise<T>): Promise<T> {
  const dir = await mkdtemp(join(tmpdir(), prefix));
  try {
    await linkScriptcTypes(dir);
    return await run(dir);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

test("an unattested build takes no step region", async () => {
  await inDir("scriptc-lent-none-", async (dir) => {
    const entry = join(dir, "main.ts");
    await writeFile(entry, STEP);
    const outPath = join(dir, "main.ll");
    const built = await compile(entry, {
      outDir: dir,
      outPath,
      outputKind: "llvm",
      keepExports: true,
    });
    if (!built.ok) throw new Error(built.diagnostics.map((d) => d.message).join("\n"));
    expect(await readFile(outPath, "utf8")).not.toContain("scr_lent_region");
  });
});

test("an attested step-local allocation bumps the bound step region", async () => {
  await inDir("scriptc-lent-ir-", async (dir) => {
    const entry = join(dir, "main.ts");
    await writeFile(entry, STEP);
    const outPath = join(dir, "main.ll");
    const built = await compile(entry, {
      outDir: dir,
      outPath,
      outputKind: "llvm",
      keepExports: true,
      proofsCert: certFor(entry, STEP, [
        { name: "point", decl: "function point", stepLocal: [STEP_SITE] },
      ]),
    });
    if (!built.ok) throw new Error(built.diagnostics.map((d) => d.message).join("\n"));
    const ll = await readFile(outPath, "utf8");
    expect(ll).toMatch(/@scr_lent_region_cur = weak_odr thread_local global ptr null/);
    expect(ll).toMatch(/define weak_odr i32 @scr_lent_region_bind\(ptr/);
    expect(ll).toMatch(/define weak_odr i64 @scr_lent_region_reset\(ptr/);
  });
});

test("an attestation that a value stored in a module binding is step-local is refused", async () => {
  await inDir("scriptc-lent-forged-", async (dir) => {
    const source = `interface Point {
  x: number;
  y: number;
}
let last: Point | null = null;
export function step(n: number): number {
  const p: Point = { x: n, y: n };
  last = p;
  return p.x;
}
`;
    const entry = join(dir, "main.ts");
    await writeFile(entry, source);
    const built = await compile(entry, {
      outDir: dir,
      outPath: join(dir, "main.ll"),
      outputKind: "llvm",
      keepExports: true,
      proofsCert: certFor(entry, source, [
        { name: "step", decl: "export function step", stepLocal: ["{ x: n, y: n }"] },
      ]),
    });
    expect(built.ok).toBe(false);
    if (built.ok) return;
    expect(built.diagnostics).toContainEqual(
      expect.objectContaining({
        code: "SC7005",
        message: expect.stringMatching(/step-local.*module binding/),
      }),
    );
  });
});

const HARNESS = String.raw`#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "scr_lent_region.h"

extern double step(double n);
extern _Bool scr_exc_pending(void);
extern void scr_exc_clear(void);

static uint8_t span[1 << 16];

int main(void) {
  ScrLentRegion r = { span, 0, sizeof span, 0, 0 };
  /* Unbound: the heap path, the same answer. */
  double unbound = step(100);
  if (scr_lent_region_bind(&r) != 0) return 10;
  ScrLentRegion inner = { span, 0, sizeof span, 0, 0 };
  /* One writer per thread: a nested bind is refused and the outer one stays. */
  if (scr_lent_region_bind(&inner) != 1) return 11;
  double bound = step(100);
  if (bound != unbound) return 12;
  if (r.top == 0) return 13;
  uint64_t big = scr_lent_region_reset(&r);
  if (r.top != 0 || r.peak != 0 || r.hwm != big || big == 0) return 14;
  /* Alternating steps report their own peaks; the mark keeps the largest. */
  if (scr_lent_region_bind(&r) != 0) return 15;
  if (step(10) != 135) return 16;
  uint64_t small = scr_lent_region_reset(&r);
  if (!(small > 0 && small < big) || r.hwm != big) return 17;
  if (scr_lent_region_bind(&r) != 0) return 18;
  (void)step(100);
  if (scr_lent_region_reset(&r) != big) return 19;
  /* A step that outgrows the region ends with a typed RangeError at the
   * export boundary; the host clears it, resets, and binds the next step. */
  ScrLentRegion tiny = { span, 0, 64, 0, 0 };
  if (scr_lent_region_bind(&tiny) != 0) return 20;
  (void)step(100);
  if (!scr_exc_pending()) return 21;
  scr_exc_clear();
  (void)scr_lent_region_reset(&tiny);
  if (scr_lent_region_bind(&r) != 0) return 22;
  if (step(100) != unbound) return 23;
  (void)scr_lent_region_reset(&r);
  printf("ok %.0f %llu %llu\n", unbound, (unsigned long long)big, (unsigned long long)small);
  return 0;
}
`;

test("a host binds the region per step: same answers, reset peaks, typed exhaustion, one writer per thread", async () => {
  await inDir("scriptc-lent-native-", async (dir) => {
    const entry = join(dir, "main.ts");
    await writeFile(entry, STEP);
    const object = join(dir, "main.o");
    const built = await compile(entry, {
      outDir: dir,
      outPath: object,
      outputKind: "obj",
      keepExports: true,
      proofsCert: certFor(entry, STEP, [
        { name: "point", decl: "function point", stepLocal: [STEP_SITE] },
      ]),
    });
    if (!built.ok) throw new Error(built.diagnostics.map((d) => d.message).join("\n"));
    const harness = join(dir, "harness.c");
    await writeFile(
      harness,
      `#include "${join(repoRoot, "packages/runtime/src/scr_lent_region.h")}"\n${HARNESS.replace('#include "scr_lent_region.h"\n', "")}`,
    );
    const exe = join(dir, "harness");
    await compileC({ cPath: harness, outPath: exe, linkInputs: [object] });
    const { stdout } = await execFileAsync(exe);
    expect(stdout).toMatch(/^ok 14850 \d+ \d+\n$/);
  });
});
