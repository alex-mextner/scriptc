// A caller-lent step region: allocations the proven facts state step-local take
// a bump region the host binds for the step, and resets when the step ends or
// yields.
import { execFile } from "node:child_process";
import { mkdtemp, readFile, rm, symlink, writeFile, mkdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { expect, test } from "vitest";
import { compile, compileC } from "../src/index.js";
import { literalFacts, spanOf } from "./literal-facts.js";

const execFileAsync = promisify(execFile);
const repoRoot = join(import.meta.dirname, "../../..");

async function linkScriptcTypes(dir: string): Promise<void> {
  const scopeDir = join(dir, "node_modules", "@scriptc");
  await mkdir(scopeDir, { recursive: true });
  await symlink(join(repoRoot, "packages", "types"), join(scopeDir, "types"), "dir");
}

/** The facts of `entry`: its function `fn` states `stepLocal` sites. */
function factsFor(
  entry: string,
  source: string,
  fn: { name: string; decl: string; stepLocal: string[] }[],
) {
  return literalFacts([
    {
      path: entry,
      text: source,
      functions: fn.map((f) => ({
        name: f.name,
        span: spanOf(source, f.decl),
        stepLocal: f.stepLocal.map((needle) => spanOf(source, needle)),
      })),
    },
  ]);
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

//#region step-region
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
      facts: factsFor(entry, STEP, [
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

test("an attested object that holds untraced counted references uses the step region with disposal", async () => {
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
      facts: factsFor(entry, source, [
        { name: "step", decl: "export function step", stepLocal: ['{ name: "n" + n, size: n }'] },
      ]),
    });
    if (!built.ok) throw new Error(built.diagnostics.map((d) => d.message).join("\n"));
    const ll = await readFile(outPath, "utf8");
    expect(ll).toContain("@scr_lent_region_disposals = weak_odr thread_local global ptr null");
    expect(ll).toMatch(
      /define internal void @sc_rnew_\w+\.s\.dispose\(ptr %o\) (?:align \d+ )?nounwind/,
    );
    expect(ll).toMatch(/call void @(?:sc_rc_release_str|scr_str_release)\(ptr %v0\)/);
  });
});

test("an attested object with a cycle-traced field keeps the heap", async () => {
  await inDir("scriptc-lent-traced-", async (dir) => {
    const source = `interface WithFn {
  fn: () => number;
  size: number;
}
export function step(n: number): number {
  const items: WithFn[] = [{ fn: () => n, size: n }];
  return items[0]!.fn() + items[0]!.size;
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
      facts: factsFor(entry, source, [
        { name: "step", decl: "export function step", stepLocal: ["{ fn: () => n, size: n }"] },
      ]),
    });
    if (!built.ok) throw new Error(built.diagnostics.map((d) => d.message).join("\n"));
    // Traced layouts keep the heap, and the facts are not wrong.
    expect(await readFile(outPath, "utf8")).not.toContain("scr_lent_region");
  });
});

test("negative escape cases for non-scalar class allocations are refused with SC7005", async () => {
  const cases: { name: string; body: string; needle: string; pattern: RegExp }[] = [
    {
      name: "module binding",
      body: `class Box { readonly tag: string; constructor(tag: string) { this.tag = tag; } }
let saved: Box | null = null;
export function step(n: number): number {
  const b = new Box("x" + n);
  saved = b;
  return b.tag.length;
}`,
      needle: 'new Box("x" + n)',
      pattern: /step-local.*module binding/,
    },
    {
      name: "closure capture",
      body: `class Box { readonly tag: string; constructor(tag: string) { this.tag = tag; } }
const fns: (() => number)[] = [];
export function step(n: number): number {
  const b = new Box("x" + n);
  fns.push(() => b.tag.length);
  return b.tag.length;
}`,
      needle: 'new Box("x" + n)',
      pattern: /step-local.*closure captures/,
    },
    {
      name: "thrown",
      body: `class Box { readonly tag: string; constructor(tag: string) { this.tag = tag; } }
export function step(n: number): number {
  const b = new Box("x" + n);
  throw b;
}`,
      needle: 'new Box("x" + n)',
      pattern: /step-local.*thrown/,
    },
  ];
  for (const c of cases) {
    await inDir("scriptc-lent-neg-", async (dir) => {
      const entry = join(dir, "main.ts");
      await writeFile(entry, c.body);
      const built = await compile(entry, {
        outDir: dir,
        outPath: join(dir, "main.ll"),
        outputKind: "llvm",
        keepExports: true,
        facts: factsFor(entry, c.body, [
          { name: "step", decl: "export function step", stepLocal: [c.needle] },
        ]),
      });
      expect(built.ok, c.name).toBe(false);
      if (built.ok) return;
      expect(built.diagnostics, c.name).toContainEqual(
        expect.objectContaining({
          code: "SC7005",
          message: expect.stringMatching(c.pattern),
        }),
      );
    });
  }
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
      facts: factsFor(entry, source, [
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
    facts: factsFor(entry, source, fn),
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

const NON_SCALAR_STEP = `interface SliceMeta {
  tag: string;
  buf: Uint8Array;
  view: DataView;
}

class Cursor {
  buf: Uint8Array;
  view: DataView;
  label: string;
  note: string | null = null;
  detail: string | number | undefined = undefined;
  meta: SliceMeta;
  pos = 0;

  constructor(buf: Uint8Array, label: string, meta: SliceMeta, fail: boolean) {
    this.buf = buf;
    this.view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    this.label = label;
    this.meta = meta;
    if (fail) throw new Error("ctor fail");
    this.note = label + ":init";
    this.detail = label + ":d";
  }

  advance(step: number, i: number): number {
    this.label = "step:" + i;
    this.note = i % 2 === 0 ? "even:" + i : null;
    this.detail = i % 2 === 0 ? "str:" + i : i;
    const sub = this.buf.subarray(this.pos, Math.min(this.pos + step, this.buf.byteLength));
    this.view = new DataView(sub.buffer, sub.byteOffset, sub.byteLength);
    const first = sub.byteLength > 0 ? this.view.getUint8(0) : 0;
    this.pos += step;
    return first + this.label.length + this.meta.tag.length;
  }
}

function makeMeta(buf: Uint8Array, i: number): SliceMeta {
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  return { tag: "m:" + i, buf, view };
}

function makeCursor(buf: Uint8Array, i: number, fail: boolean): Cursor {
  const meta = makeMeta(buf, i);
  return new Cursor(buf, "c:" + i, meta, fail);
}

export function makeBuffer(n: number): Uint8Array {
  const b = new Uint8Array(n);
  for (let i = 0; i < n; i++) b[i] = (i * 7 + 3) & 0xff;
  return b;
}

export function runNonScalar(buf: Uint8Array, count: number, earlyAt: number): number {
  const cursors: Cursor[] = [];
  for (let i = 0; i < count; i++) cursors.push(makeCursor(buf, i, false));
  let total = 0;
  for (let i = 0; i < cursors.length; i++) {
    const c = cursors[i]!;
    total += c.advance(1, i);
    total += c.advance(1, i + 100);
    if (earlyAt >= 0 && i === earlyAt) return total;
  }
  return total;
}

export function runThrowInCtor(buf: Uint8Array, count: number): number {
  const cursors: Cursor[] = [];
  for (let i = 0; i < count; i++) {
    cursors.push(makeCursor(buf, i, i === count - 1));
  }
  return cursors.length;
}

export function runCaughtThrow(buf: Uint8Array): number {
  try {
    const c = makeCursor(buf, 1, true);
    return c.pos;
  } catch {
    const ok = makeCursor(buf, 2, false);
    return ok.advance(1, 3);
  }
}
`;

const NON_SCALAR_HARNESS = String.raw`#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "scr_lent_region.h"

extern void *makeBuffer(double n);
extern double runNonScalar(void *buf, double count, double earlyAt);
extern double runThrowInCtor(void *buf, double count);
extern double runCaughtThrow(void *buf);
extern void scr_bytes_release(void *b);
extern bool scr_exc_pending(void);
extern void scr_exc_clear(void);
#ifdef SCR_RC_AUDIT
extern long scr_obj_live_count(void);
extern long scr_str_live_count(void);
extern long scr_arr_live_count(void);
extern long scr_bytes_live_count(void);
extern long scr_union_live_count(void);
#endif

static uint8_t span[1 << 16];

static uint64_t reset(ScrLentRegion *r) {
  uint64_t peak = 0;
  if (scr_lent_region_reset(r, &peak) != 0) exit(90);
  return peak;
}

static int check_counts(long o, long s, long a, long b, long u) {
#ifdef SCR_RC_AUDIT
  if (scr_obj_live_count() != o || scr_str_live_count() != s ||
      scr_arr_live_count() != a || scr_bytes_live_count() != b ||
      scr_union_live_count() != u) {
    fprintf(stderr, "rc mismatch: obj=%ld(%ld) str=%ld(%ld) arr=%ld(%ld) bytes=%ld(%ld) union=%ld(%ld)\n",
            scr_obj_live_count(), o, scr_str_live_count(), s,
            scr_arr_live_count(), a, scr_bytes_live_count(), b,
            scr_union_live_count(), u);
    return 0;
  }
#else
  (void)o; (void)s; (void)a; (void)b; (void)u;
#endif
  return 1;
}

int main(void) {
  void *buf = makeBuffer(32.0);
#ifdef SCR_RC_AUDIT
  long o0 = scr_obj_live_count();
  long s0 = scr_str_live_count();
  long a0 = scr_arr_live_count();
  long b0 = scr_bytes_live_count();
  long u0 = scr_union_live_count();
#else
  long o0 = 0, s0 = 0, a0 = 0, b0 = 0, u0 = 0;
#endif

  /* 1. Unbound baseline vs bound step region: identical results, zero leaks. */
  double unboundFull = runNonScalar(buf, 12.0, -1.0);
  double unboundEarly = runNonScalar(buf, 12.0, 4.0);
  double unboundCaught = runCaughtThrow(buf);
  if (!check_counts(o0, s0, a0, b0, u0)) return 10;

  ScrLentRegion r = { span, 0, sizeof span, 0, 0, 0 };
  if (scr_lent_region_bind(&r) != 0) return 11;
  double boundFull = runNonScalar(buf, 12.0, -1.0);
  if (boundFull != unboundFull) return 12;
  if (r.top == 0) return 13;
  /* None of the 12 Cursors or 12 SliceMetas hit the heap object counter. */
#ifdef SCR_RC_AUDIT
  if (scr_obj_live_count() != o0) return 14;
#endif
  uint64_t peakFull = reset(&r);
  if (peakFull == 0 || r.top != 0) return 15;
  if (!check_counts(o0, s0, a0, b0, u0)) return 16;

  /* 2. Early return inside loop: all step-local objects and their ref fields
   * are disposed on reset with zero leaks. */
  if (scr_lent_region_bind(&r) != 0) return 20;
  double boundEarly = runNonScalar(buf, 12.0, 4.0);
  if (boundEarly != unboundEarly) return 21;
  (void)reset(&r);
  if (!check_counts(o0, s0, a0, b0, u0)) return 22;

  /* 3. Caught throw mid-constructor (partially initialized fields) + follow-up
   * allocation in the same step: zero leaks after reset. */
  if (scr_lent_region_bind(&r) != 0) return 30;
  double boundCaught = runCaughtThrow(buf);
  if (boundCaught != unboundCaught) return 31;
  (void)reset(&r);
  if (!check_counts(o0, s0, a0, b0, u0)) return 32;

  /* 4. Uncaught throw mid-constructor after earlier allocations in the same step:
   * both earlier objects and the partially-initialized throwing object are
   * disposed cleanly on reset. */
  if (scr_lent_region_bind(&r) != 0) return 40;
  (void)runThrowInCtor(buf, 6.0);
  if (!scr_exc_pending()) return 41;
  scr_exc_clear();
  (void)reset(&r);
  if (!check_counts(o0, s0, a0, b0, u0)) return 42;

  /* 5. Region exhaustion after several non-scalar allocations: earlier
   * region-placed objects are disposed on reset and the heap fallback unwinds
   * cleanly with zero leaks. */
  ScrLentRegion tiny = { span, 0, 512, 0, 0, 0 };
  if (scr_lent_region_bind(&tiny) != 0) return 50;
  (void)runNonScalar(buf, 20.0, -1.0);
  if (!scr_exc_pending() || tiny.exhausted <= tiny.end) return 51;
  scr_exc_clear();
  (void)reset(&tiny);
  if (!check_counts(o0, s0, a0, b0, u0)) return 52;

  scr_bytes_release(buf);
#ifdef SCR_RC_AUDIT
  if (!check_counts(o0, s0, a0, b0 - 1, u0)) return 60;
#endif
  printf("ok %.0f %.0f %.0f\n", boundFull, boundEarly, boundCaught);
  return 0;
}
`;

async function runNonScalarNative(dir: string, sanitize: boolean): Promise<string> {
  const entry = join(dir, "main.ts");
  await writeFile(entry, NON_SCALAR_STEP);
  const compiledPath = join(dir, sanitize ? "main.ll" : "main.o");
  const built = await compile(entry, {
    outDir: dir,
    outPath: compiledPath,
    outputKind: sanitize ? "llvm" : "obj",
    keepExports: true,
    ...(sanitize ? { sanitize: true } : {}),
    facts: factsFor(entry, NON_SCALAR_STEP, [
      { name: "makeMeta", decl: "function makeMeta", stepLocal: ['{ tag: "m:" + i, buf, view }'] },
      {
        name: "makeCursor",
        decl: "function makeCursor",
        stepLocal: ['new Cursor(buf, "c:" + i, meta, fail)'],
      },
    ]),
  });
  if (!built.ok) throw new Error(built.diagnostics.map((d) => d.message).join("\n"));
  const harness = join(dir, "harness.c");
  await writeFile(
    harness,
    `#include "${join(repoRoot, "packages/runtime/src/scr_lent_region.h")}"\n${NON_SCALAR_HARNESS.replace('#include "scr_lent_region.h"\n', "")}`,
  );
  const exe = join(dir, "harness");
  await compileC({
    cPath: harness,
    outPath: exe,
    linkInputs: [compiledPath],
    ...(sanitize ? { sanitize: true } : {}),
  });
  const run = await execFileAsync(exe).catch((err: unknown) => {
    const e = err as { code?: number; stdout?: string; stderr?: string };
    throw new Error(`harness exited ${e.code}: stdout=${e.stdout ?? ""} stderr=${e.stderr ?? ""}`);
  });
  return run.stdout;
}

test("non-scalar records and classes in the step region run cleanly as an optimized native object", async () => {
  await inDir("scriptc-lent-nonscalar-obj-", async (dir) => {
    expect(await runNonScalarNative(dir, false)).toMatch(/^ok \d+ \d+ \d+\n$/);
  });
});

test("non-scalar records and classes in the step region have zero leaks under ASan + SCR_RC_AUDIT across mutation, early return, throws, and exhaustion", async () => {
  await inDir("scriptc-lent-nonscalar-san-", async (dir) => {
    expect(await runNonScalarNative(dir, true)).toMatch(/^ok \d+ \d+ \d+\n$/);
  });
});
//#endregion step-region
