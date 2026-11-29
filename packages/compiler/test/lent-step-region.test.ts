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
    expect(ll).toMatch(/define weak_odr i32 @scr_lent_region_reset\(ptr %r, ptr/);
  });
});

test("an attested object that holds a counted reference keeps the heap", async () => {
  await inDir("scriptc-lent-counted-", async (dir) => {
    const source = `import type { NoThrow } from "@scriptc/types";
interface Named {
  name: string;
  size: number;
}
export function step(n: number): number {
  const items: Named[] = [{ name: "n" + n, size: n }];
  return items[0]!.name.length + items[0]!.size;
}
export function caught(): NoThrow<number> {
  try {
    throw 1;
  } catch {
    return 2;
  }
}
`;
    const entry = join(dir, "main.ts");
    await writeFile(entry, source);
    const outPath = join(dir, "main.ll");
    const built = await compile(entry, {
      outDir: dir,
      outPath,
      outputKind: "llvm",
      keepExports: true,
      proofsCert: certFor(entry, source, [
        { name: "step", decl: "export function step", stepLocal: ['{ name: "n" + n, size: n }'] },
      ]),
    });
    if (!built.ok) throw new Error(built.diagnostics.map((d) => d.message).join("\n"));
    // A region never releases a field, so the string would leak at reset:
    // the backend keeps the heap, and the certificate is not wrong.
    expect(await readFile(outPath, "utf8")).not.toContain("scr_lent_region");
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

static uint64_t reset(ScrLentRegion *r) {
  uint64_t peak = 0;
  if (scr_lent_region_reset(r, &peak) != 0) exit(90);
  return peak;
}

int main(void) {
  ScrLentRegion r = { span, 0, sizeof span, 0, 0, 0 };
  /* Unbound: the heap path, the same answer. */
  double unbound = step(100);
  if (scr_lent_region_bind(&r) != 0) return 10;
  ScrLentRegion inner = { span, 0, sizeof span, 0, 0, 0 };
  /* One writer per thread: a nested bind is refused and the outer one stays,
   * and only the bound region can be reset. */
  if (scr_lent_region_bind(&inner) != 1) return 11;
  uint64_t none = 7;
  if (scr_lent_region_reset(&inner, &none) != 1 || none != 7) return 11;
  double bound = step(100);
  if (bound != unbound) return 12;
  if (r.top == 0) return 13;
  uint64_t big = reset(&r);
  if (r.top != 0 || r.peak != 0 || r.hwm != big || big == 0) return 14;
  if (scr_lent_region_reset(&r, &none) != 1) return 14;
  /* Alternating steps report their own peaks; the mark keeps the largest. */
  if (scr_lent_region_bind(&r) != 0) return 15;
  if (step(10) != 135) return 16;
  uint64_t small = reset(&r);
  if (!(small > 0 && small < big) || r.hwm != big) return 17;
  if (scr_lent_region_bind(&r) != 0) return 18;
  (void)step(100);
  if (reset(&r) != big) return 19;
  /* A step that outgrows the region ends at the export boundary with the
   * noncatchable termination and the request in exhausted; the host clears
   * it, resets, and binds the next step. */
  ScrLentRegion tiny = { span, 0, 64, 0, 0, 0 };
  if (scr_lent_region_bind(&tiny) != 0) return 20;
  (void)step(100);
  if (!scr_exc_pending() || tiny.exhausted <= tiny.end) return 21;
  scr_exc_clear();
  (void)reset(&tiny);
  if (tiny.exhausted != 0) return 21;
  if (scr_lent_region_bind(&r) != 0) return 22;
  if (step(100) != unbound) return 23;
  (void)reset(&r);
  printf("ok %.0f %llu %llu\n", unbound, (unsigned long long)big, (unsigned long long)small);
  return 0;
}
`;

/** Builds `source` with `stepLocal` attested in `fn` as an object, links
 * the C `host` against it, and runs it. */
async function hostRun(
  dir: string,
  source: string,
  fn: { name: string; decl: string; stepLocal: string[] }[],
  host: string,
): Promise<string> {
  const entry = join(dir, "main.ts");
  await writeFile(entry, source);
  const object = join(dir, "main.o");
  const built = await compile(entry, {
    outDir: dir,
    outPath: object,
    outputKind: "obj",
    keepExports: true,
    proofsCert: certFor(entry, source, fn),
  });
  if (!built.ok) throw new Error(built.diagnostics.map((d) => d.message).join("\n"));
  const harness = join(dir, "harness.c");
  await writeFile(
    harness,
    `#include "${join(repoRoot, "packages/runtime/src/scr_lent_region.h")}"\n${host.replace('#include "scr_lent_region.h"\n', "")}`,
  );
  const exe = join(dir, "harness");
  await compileC({ cPath: harness, outPath: exe, linkInputs: [object] });
  return (await execFileAsync(exe)).stdout;
}

test("a host binds the region per step: same answers, reset peaks, exhaustion, one writer per thread", async () => {
  await inDir("scriptc-lent-native-", async (dir) => {
    const stdout = await hostRun(
      dir,
      STEP,
      [{ name: "point", decl: "function point", stepLocal: [STEP_SITE] }],
      HARNESS,
    );
    expect(stdout).toMatch(/^ok 14850 \d+ \d+\n$/);
  });
});

test("a step that runs out of region ends past the program's catch and finally handlers", async () => {
  await inDir("scriptc-lent-catch-", async (dir) => {
    const source = `interface Cell {
  x: number;
}
let committed = 0;
let cleaned = 0;
export function step(n: number): number {
  try {
    const cells: Cell[] = [{ x: n }];
    committed++;
    return cells[0]!.x;
  } catch {
    return -42;
  } finally {
    cleaned++;
  }
}
export function effects(): number {
  return committed * 1000 + cleaned;
}
`;
    const host = String.raw`#include <stdint.h>
#include <stdio.h>
#include "scr_lent_region.h"
extern double step(double n);
extern double effects(void);
extern _Bool scr_exc_pending(void);
extern void scr_exc_clear(void);
static uint8_t span[64];
int main(void) {
  ScrLentRegion r = { span, 0, 8, 0, 0, 0 };
  if (scr_lent_region_bind(&r) != 0) return 10;
  double got = step(5);
  int pending = scr_exc_pending();
  scr_exc_clear();
  uint64_t peak = 0;
  if (scr_lent_region_reset(&r, &peak) != 0) return 11;
  printf("%d %.0f %.0f\n", pending, got == -42 ? -42.0 : 0.0, effects());
  return 0;
}
`;
    const stdout = await hostRun(
      dir,
      source,
      [{ name: "step", decl: "export function step", stepLocal: ["{ x: n }"] }],
      host,
    );
    // Pending at the boundary, the catch did not answer -42, and neither the
    // statement after the site nor the finally ran.
    expect(stdout).toBe("1 0 0\n");
  });
});
test("a step that runs out of region inside a callee's handlers runs nothing more in its callers", async () => {
  await inDir("scriptc-lent-transitive-", async (dir) => {
    const source = `import type { NoThrow } from "@scriptc/types";
interface Cell {
  x: number;
}
let committed = 0;
let cleaned = 0;
// Ending a step is no throw: a caught throw still keeps NoThrow.
export function caught(): NoThrow<number> {
  try {
    throw 1;
  } catch {
    return 2;
  }
}
function inner(n: number): number {
  try {
    const cells: Cell[] = [{ x: n }];
    return cells[0]!.x;
  } catch {
    return -42;
  } finally {
    cleaned++;
  }
}
export function step(n: number): number {
  const out = inner(n);
  committed++;
  return out + 1;
}
export function effects(): number {
  return committed * 1000 + cleaned;
}
`;
    const host = String.raw`#include <stdint.h>
#include <stdio.h>
#include "scr_lent_region.h"
extern double step(double n);
extern double effects(void);
extern _Bool scr_exc_pending(void);
extern void scr_exc_clear(void);
static uint8_t span[64];
int main(void) {
  ScrLentRegion r = { span, 0, 8, 0, 0, 0 };
  if (scr_lent_region_bind(&r) != 0) return 10;
  double got = step(5);
  int pending = scr_exc_pending();
  int exhausted = r.exhausted > r.end;
  scr_exc_clear();
  uint64_t peak = 0;
  if (scr_lent_region_reset(&r, &peak) != 0) return 11;
  printf("%d %d %.0f %.0f\n", pending, exhausted, got == -41 ? -41.0 : 0.0, effects());
  return 0;
}
`;
    const stdout = await hostRun(
      dir,
      source,
      [{ name: "inner", decl: "function inner", stepLocal: ["{ x: n }"] }],
      host,
    );
    // Pending with its reason at the boundary; neither the callee's handlers
    // nor the caller's statements after the call ran.
    expect(stdout).toBe("1 1 0 0\n");
  });
});
test("a step that runs out of region behind a function value runs nothing more in its callers", async () => {
  await inDir("scriptc-lent-indirect-", async (dir) => {
    const source = `interface Cell {
  x: number;
}
let committed = 0;
function inner(n: number): number {
  try {
    const cells: Cell[] = [{ x: n }];
    return cells[0]!.x;
  } catch {
    return -42;
  }
}
// The handler discharges an ordinary throw from the call, never a step's end.
function run(f: (n: number) => number, n: number): number {
  try {
    return f(n);
  } catch {
    return -7;
  }
}
export function step(n: number): number {
  const choices: ((k: number) => number)[] = [(k: number) => inner(k), (k: number) => k * 2];
  const out = run(choices[n > 100 ? 1 : 0]!, n);
  committed++;
  return out + 1;
}
export function effects(): number {
  return committed;
}
`;
    const host = String.raw`#include <stdint.h>
#include <stdio.h>
#include "scr_lent_region.h"
extern double step(double n);
extern double effects(void);
extern _Bool scr_exc_pending(void);
extern void scr_exc_clear(void);
static uint8_t span[64];
int main(void) {
  ScrLentRegion r = { span, 0, 8, 0, 0, 0 };
  if (scr_lent_region_bind(&r) != 0) return 10;
  (void)step(5);
  int pending = scr_exc_pending();
  int exhausted = r.exhausted > r.end;
  scr_exc_clear();
  uint64_t peak = 0;
  if (scr_lent_region_reset(&r, &peak) != 0) return 11;
  printf("%d %d %.0f\n", pending, exhausted, effects());
  return 0;
}
`;
    const stdout = await hostRun(
      dir,
      source,
      [{ name: "inner", decl: "function inner", stepLocal: ["{ x: n }"] }],
      host,
    );
    expect(stdout).toBe("1 1 0\n");
  });
});
