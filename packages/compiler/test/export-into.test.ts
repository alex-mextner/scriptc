// External-linkage destination-slot ABI (`<name>$scr_into`) for kept exports
// whose proven facts opt in via `exportInto: true`: writes the returned record
// directly into caller-provided record storage with zero heap allocation for
// the result record.
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { expect, test } from "vitest";
import { compile, compileC } from "../src/index.js";
import { EXPORT_INTO_SUFFIX } from "../src/backend/llvm/record-results.js";
import { literalFacts, spanOf } from "./literal-facts.js";

const execFileAsync = promisify(execFile);
const repoRoot = join(import.meta.dirname, "../../..");

async function inDir<T>(prefix: string, run: (dir: string) => Promise<T>): Promise<T> {
  const dir = await mkdtemp(join(tmpdir(), prefix));
  try {
    const scopeDir = join(dir, "node_modules", "@scriptc");
    await mkdir(scopeDir, { recursive: true });
    await symlink(join(repoRoot, "packages", "types"), join(scopeDir, "types"), "dir");
    return await run(dir);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

function intoFacts(
  entry: string,
  source: string,
  fns: { name: string; decl: string; exportInto: boolean }[],
) {
  return literalFacts([
    {
      path: entry,
      text: source,
      functions: fns.map((f) => ({
        name: f.name,
        span: spanOf(source, f.decl),
        exportInto: f.exportInto,
      })),
    },
  ]);
}

/** Names of external `<name>$scr_into` symbols defined in LLVM IR `text`. */
function intoSymbols(text: string): string[] {
  const names: string[] = [];
  for (const m of text.matchAll(/^define void @"([^"]+)"\(/gm))
    if (m[1]!.endsWith(EXPORT_INTO_SUFFIX)) names.push(m[1]!.slice(0, -EXPORT_INTO_SUFFIX.length));
  return names.sort();
}

const SCALAR_SOURCE = `import type { Int32, UInt64 } from "@scriptc/types";

export interface Pair {
  ok: boolean;
  value: number;
  next: number;
}

function inner(a: number, b: number): Pair {
  return { ok: a >= 0, value: a + b, next: b + 1 };
}

export function opted(a: number, b: number): Pair {
  return inner(a, b);
}

export function notOpted(a: number, b: number): Pair {
  return inner(a, b);
}

export function typedParams(i: Int32, u: UInt64): Pair {
  return { ok: i > 0, value: Number(u) + i, next: i + 1 };
}
`;

test("emits external <name>$scr_into only for opted-in exports and leaves non-opted functions untouched", async () => {
  await inDir("scriptc-export-into-ir-", async (dir) => {
    const entry = join(dir, "main.ts");
    await writeFile(entry, SCALAR_SOURCE);

    // Without facts: no $scr_into symbol emitted at all.
    const plainLl = join(dir, "plain.ll");
    const plain = await compile(entry, {
      outDir: dir,
      outPath: plainLl,
      outputKind: "llvm",
      keepExports: true,
    });
    if (!plain.ok) throw new Error(plain.diagnostics.map((d) => d.message).join("\n"));
    expect(intoSymbols(await readFile(plainLl, "utf8"))).toEqual([]);

    // With exportInto on opted + typedParams (not on notOpted):
    const optedLl = join(dir, "opted.ll");
    const opted = await compile(entry, {
      outDir: dir,
      outPath: optedLl,
      outputKind: "llvm",
      keepExports: true,
      facts: intoFacts(entry, SCALAR_SOURCE, [
        { name: "opted", decl: "export function opted", exportInto: true },
        { name: "notOpted", decl: "export function notOpted", exportInto: false },
        { name: "typedParams", decl: "export function typedParams", exportInto: true },
      ]),
    });
    if (!opted.ok) throw new Error(opted.diagnostics.map((d) => d.message).join("\n"));
    const ll = await readFile(optedLl, "utf8");
    expect(intoSymbols(ll)).toEqual(["opted", "typedParams"]);

    // Ordinary exports remain intact alongside the $scr_into entries.
    expect(ll).toMatch(/^define ptr @opted\(double %a0, double %a1\)/m);
    expect(ll).toMatch(/^define ptr @notOpted\(double %a0, double %a1\)/m);
    expect(ll).toMatch(/^define ptr @typedParams\(i32 %a0, i64 %a1\)/m);

    // Destination-slot entries match the exact parameter ABI + trailing `ptr %dst`
    // and perform zero heap allocations on the steady call path.
    const optedInto =
      /^define void @"opted\$scr_into"\(double %a0, double %a1, ptr %dst\)[\s\S]*?^\}/m.exec(ll);
    expect(optedInto).not.toBeNull();
    expect(optedInto![0]).toContain("store i64 -1, ptr %dst");
    expect(optedInto![0]).toMatch(
      /tail call void @sc_\w*into_opted\(double %a0, double %a1, ptr %dst\)/,
    );
    expect(optedInto![0]).not.toMatch(/@sc_rnew_|@scr_rt_(c|m)alloc/);

    const typedInto =
      /^define void @"typedParams\$scr_into"\(i32 %a0, i64 %a1, ptr %dst\)[\s\S]*?^\}/m.exec(ll);
    expect(typedInto).not.toBeNull();
    expect(typedInto![0]).toMatch(
      /tail call void @sc_\w*into_typedParams\.i32\(i32 %a0, i64 %a1, ptr %dst\)/,
    );
  });
});

test("ineligible return shapes and bodies fail closed without emitting $scr_into", async () => {
  await inDir("scriptc-export-into-closed-", async (dir) => {
    const source = `interface Frozen {
  x: number;
}
interface WithCallback {
  fn: () => number;
  x: number;
}
export function returnsNumber(x: number): number {
  return x + 1;
}
export function hasTryCatch(x: number): { a: number } {
  try {
    return { a: x };
  } catch {
    return { a: 0 };
  }
}
export function returnsIndexMap(x: number): Record<string, number> {
  return { a: x };
}
export function returnsFrozen(x: number): Frozen {
  return Object.freeze({ x });
}
export function returnsTraced(x: number): WithCallback {
  return { fn: () => x, x };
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
      facts: intoFacts(entry, source, [
        { name: "returnsNumber", decl: "export function returnsNumber", exportInto: true },
        { name: "hasTryCatch", decl: "export function hasTryCatch", exportInto: true },
        { name: "returnsIndexMap", decl: "export function returnsIndexMap", exportInto: true },
        { name: "returnsFrozen", decl: "export function returnsFrozen", exportInto: true },
        { name: "returnsTraced", decl: "export function returnsTraced", exportInto: true },
      ]),
    });
    if (!built.ok) throw new Error(built.diagnostics.map((d) => d.message).join("\n"));
    expect(intoSymbols(await readFile(outPath, "utf8"))).toEqual([]);
  });
});

const RUNTIME_SOURCE = `import type { Int32 } from "@scriptc/types";

export interface ScalarOut {
  ok: boolean;
  value: number;
  next: number;
}

export interface OwnedOut {
  tag: string;
  copied: string;
  view: DataView;
  len: number;
}

export interface ThrowOut {
  first: string;
  second: string;
}

function makeScalar(k: number): ScalarOut {
  return k >= 0 ? { ok: true, value: k * 3, next: k + 1 } : { ok: false, value: 0, next: 0 };
}

export function scalarInto(k: Int32): ScalarOut {
  return makeScalar(k);
}

export function scalarSpread(src: ScalarOut, delta: number): ScalarOut {
  return { ...src, value: src.value + delta };
}

export function ownedInto(label: string, buf: Uint8Array, offset: number): OwnedOut {
  const view = new DataView(buf.buffer, buf.byteOffset + offset, buf.byteLength - offset);
  return {
    tag: label + ":" + offset,
    copied: label,
    view,
    len: view.byteLength,
  };
}

function checkPositive(n: number): string {
  if (n < 0) throw new Error("negative");
  return "ok:" + n;
}

export function maybeThrowInto(n: number): ThrowOut {
  return {
    first: "head:" + n,
    second: checkPositive(n),
  };
}

export function makeBytes(n: number): Uint8Array {
  const b = new Uint8Array(n);
  for (let i = 0; i < n; i++) b[i] = i + 10;
  return b;
}

export function readOwnedViewByte(o: OwnedOut, idx: number): Int32 {
  return o.view.getUint8(idx);
}
`;

const RUNTIME_HARNESS = String.raw`#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define LABEL2(prefix, name) #prefix name
#define LABEL(prefix, name) LABEL2(prefix, name)

typedef struct {
  int64_t rc;
  double next;
  uint8_t ok;
  double value;
} ScalarOut;

typedef struct {
  int64_t rc;
  void *copied;
  double len;
  void *tag;
  void *view;
} OwnedOut;

typedef struct {
  int64_t rc;
  void *first;
  void *second;
} ThrowOut;

typedef struct {
  size_t rc;
  size_t len;
  size_t cap_word;
  char data[];
} TestStr;

extern int main_init(void);
extern ScalarOut *scalarInto(int32_t k);
extern void scalarInto_into(int32_t k, ScalarOut *dst)
    __asm__(LABEL(__USER_LABEL_PREFIX__, "scalarInto$scr_into"));
extern void scalarSpread_into(ScalarOut *src, double delta, ScalarOut *dst)
    __asm__(LABEL(__USER_LABEL_PREFIX__, "scalarSpread$scr_into"));
extern void ownedInto_into(void *label, void *buf, double offset, OwnedOut *dst)
    __asm__(LABEL(__USER_LABEL_PREFIX__, "ownedInto$scr_into"));
extern void maybeThrowInto_into(double n, ThrowOut *dst)
    __asm__(LABEL(__USER_LABEL_PREFIX__, "maybeThrowInto$scr_into"));
extern void *makeBytes(double n);
extern int32_t readOwnedViewByte(OwnedOut *o, double idx);

extern TestStr *scr_str_new(const char *bytes, size_t len);
extern void scr_str_release(void *s);
extern void scr_bytes_release(void *b);
extern bool scr_exc_pending(void);
extern void scr_exc_clear(void);
#ifdef SCR_RC_AUDIT
extern long scr_obj_live_count(void);
extern long scr_str_live_count(void);
extern long scr_bytes_live_count(void);
#endif

static int str_eq(const void *p, const char *lit) {
  const TestStr *s = (const TestStr *)p;
  size_t n = strlen(lit);
  return s != NULL && s->len == n && memcmp(s->data, lit, n) == 0;
}

int main(void) {
  if (main_init() != 0) return 1;

#ifdef SCR_RC_AUDIT
  long objs0 = scr_obj_live_count();
  long strs0 = scr_str_live_count();
  long bytes0 = scr_bytes_live_count();
#endif

  /* 1. Scalar record: pre-filled garbage must not affect output; zero heap
   * allocations across repeated calls; matches boxed return layout exactly. */
  ScalarOut slot;
  memset(&slot, 0xAA, sizeof slot);
  scalarInto_into(7, &slot);
  if (slot.rc != -1 || slot.ok != 1 || slot.value != 21.0 || slot.next != 8.0) return 10;

  for (int i = -10; i < 90; i++) {
    memset(&slot, 0x55, sizeof slot);
    scalarInto_into(i, &slot);
    if (i >= 0) {
      if (slot.rc != -1 || slot.ok != 1 || slot.value != (double)(i * 3) || slot.next != (double)(i + 1))
        return 11;
    } else {
      if (slot.rc != -1 || slot.ok != 0 || slot.value != 0.0 || slot.next != 0.0) return 12;
    }
  }
#ifdef SCR_RC_AUDIT
  if (scr_obj_live_count() != objs0) return 13;
#endif

  /* Spread clone into caller slot, reading from an immortal slot. */
  ScalarOut spread;
  memset(&spread, 0xCC, sizeof spread);
  scalarInto_into(5, &slot);
  scalarSpread_into(&slot, 100.0, &spread);
  if (spread.rc != -1 || spread.ok != 1 || spread.value != 115.0 || spread.next != 6.0) return 14;
#ifdef SCR_RC_AUDIT
  if (scr_obj_live_count() != objs0) return 15;
#endif

  /* Compare layout field-by-field against boxed return. */
  ScalarOut *boxed = scalarInto(5);
  if (boxed == NULL || boxed->ok != slot.ok || boxed->value != slot.value || boxed->next != slot.next)
    return 16;

  /* 2. Record with ref-counted fields (string + DataView + borrowed param). */
  TestStr *label = scr_str_new("hdr", 3);
  void *buf = makeBytes(8.0);
  OwnedOut owned;
  memset(&owned, 0xDD, sizeof owned);
  ownedInto_into(label, buf, 2.0, &owned);
  if (owned.rc != -1 || owned.len != 6.0) return 20;
  if (owned.tag == NULL || owned.copied == NULL || owned.view == NULL) return 21;
  if (!str_eq(owned.tag, "hdr:2")) return 22;
  if (!str_eq(owned.copied, "hdr")) return 23;
  if (readOwnedViewByte(&owned, 0.0) != 12 || readOwnedViewByte(&owned, 5.0) != 17) return 24;

  /* Release the slot's owned fields; caller's borrowed inputs remain live. */
  scr_str_release(owned.tag);
  scr_str_release(owned.copied);
  scr_bytes_release(owned.view);
  if (!str_eq(label, "hdr")) return 25;
  scr_str_release(label);
  scr_bytes_release(buf);
#ifdef SCR_RC_AUDIT
  if (scr_str_live_count() != strs0 || scr_bytes_live_count() != bytes0) return 26;
#endif

  /* 3. Mid-construction throw releases partial ref-counted fields and zeroes slots. */
  ThrowOut th;
  memset(&th, 0xEE, sizeof th);
  maybeThrowInto_into(-3.0, &th);
  if (!scr_exc_pending()) return 30;
  scr_exc_clear();
  if (th.first != NULL || th.second != NULL) return 31;
#ifdef SCR_RC_AUDIT
  if (scr_str_live_count() != strs0) return 32;
#endif

  /* Subsequent non-throwing call into the same slot succeeds cleanly. */
  maybeThrowInto_into(9.0, &th);
  if (scr_exc_pending() || th.first == NULL || th.second == NULL) return 33;
  if (!str_eq(th.first, "head:9")) return 34;
  if (!str_eq(th.second, "ok:9")) return 35;
  scr_str_release(th.first);
  scr_str_release(th.second);
#ifdef SCR_RC_AUDIT
  if (scr_str_live_count() != strs0 || scr_bytes_live_count() != bytes0) return 36;

  /* Only the one boxed comparison call allocated a record object. */
  if (scr_obj_live_count() != objs0 + 1) return 37;
#endif

  printf("ok\n");
  return 0;
}
`;

async function runNativeExportInto(dir: string, sanitize: boolean): Promise<string> {
  const entry = join(dir, "main.ts");
  await writeFile(entry, RUNTIME_SOURCE);
  const compiledPath = join(dir, sanitize ? "main.ll" : "main.o");
  const built = await compile(entry, {
    outDir: dir,
    outPath: compiledPath,
    outputKind: sanitize ? "llvm" : "obj",
    keepExports: true,
    exportInit: "main_init",
    ...(sanitize ? { sanitize: true } : {}),
    facts: intoFacts(entry, RUNTIME_SOURCE, [
      { name: "scalarInto", decl: "export function scalarInto", exportInto: true },
      { name: "scalarSpread", decl: "export function scalarSpread", exportInto: true },
      { name: "ownedInto", decl: "export function ownedInto", exportInto: true },
      { name: "maybeThrowInto", decl: "export function maybeThrowInto", exportInto: true },
    ]),
  });
  if (!built.ok) throw new Error(built.diagnostics.map((d) => d.message).join("\n"));
  const harness = join(dir, "harness.c");
  await writeFile(harness, RUNTIME_HARNESS);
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

test("compiled <name>$scr_into runs cleanly as an optimized native object", async () => {
  await inDir("scriptc-export-into-obj-", async (dir) => {
    expect(await runNativeExportInto(dir, false)).toBe("ok\n");
  });
});

test("compiled <name>$scr_into writes exact record layout with zero heap allocs and sound RC/unwind under ASan + SCR_RC_AUDIT", async () => {
  await inDir("scriptc-export-into-san-", async (dir) => {
    expect(await runNativeExportInto(dir, true)).toBe("ok\n");
  });
});
