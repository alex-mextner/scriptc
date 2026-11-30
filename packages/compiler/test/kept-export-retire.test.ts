// A kept export that returns a program class hands its caller the instance
// (+1): the caller lends it to later exports, which borrow it, and retires
// it once through `<export>.retire`, which releases that reference.
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { expect, test } from "vitest";
import { compile, compileC } from "../src/index.js";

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

const SCRATCH = `export class Scratch {
  count: number = 0;
  readonly lanes: Uint32Array;
  constructor(cap: number) {
    this.lanes = new Uint32Array(cap);
  }
}
export function open(cap: number): Scratch {
  return new Scratch(cap);
}
export function step(s: Scratch, add: number): number {
  s.count = s.count + add;
  s.lanes[0] = (s.lanes[0] + add * 2) >>> 0;
  return s.count * 1000 + s.lanes[0];
}
`;

/** The kept-exports object of SCRATCH. `audited` counts its objects and
 * sanitizes its memory (the runtime's SCR_RC_AUDIT lane), so a host can see
 * a retire free the instance once and a use after it fault. */
async function build(dir: string, outputKind: "llvm" | "obj", audited = false): Promise<string> {
  const entry = join(dir, "main.ts");
  await writeFile(entry, SCRATCH);
  const outPath = join(dir, outputKind === "llvm" ? "main.ll" : "main.o");
  const built = await compile(entry, {
    outDir: dir,
    outPath,
    outputKind,
    keepExports: true,
    exportInit: "main_init",
    ...(audited ? { sanitize: true } : {}),
  });
  if (!built.ok) throw new Error(built.diagnostics.map((d) => d.message).join("\n"));
  return outPath;
}

test("an export that returns a class instance has a retire export that releases it", async () => {
  await inDir("scriptc-retire-ir-", async (dir) => {
    const ll = await readFile(await build(dir, "llvm"), "utf8");
    expect(ll).toMatch(/^define ptr @open\(double %\w+\)/m);
    // The step borrows its instance: it never consumes the caller's reference.
    expect(ll).toMatch(
      /^define double @step\(ptr %\w+, double %\w+\)[^\n]*\{\nentry:\n {2}%r = tail call double @sc_bf_step\(/m,
    );
    // A warm step takes no reference and allocates nothing: its body reads
    // and writes the instance it was lent.
    const body = /^define internal double @sc_bf_step\([\s\S]*?^\}/m.exec(ll);
    expect(body).not.toBeNull();
    expect(body![0]).not.toMatch(
      /@sc_(retain|release|new)_Scratch|@scr_bytes_new|@scr_rt_(c|m)alloc/,
    );
    const retire = /^define void @"open\.retire"\(ptr %(\w+)\)[^\n]*\{[\s\S]*?^\}/m.exec(ll);
    expect(retire).not.toBeNull();
    expect(retire![0]).toMatch(/call void @sc_release_Scratch\(ptr %/);
  });
});

const HARNESS = String.raw`#include <stdbool.h>
#include <stdio.h>

#define LABEL2(prefix, name) #prefix name
#define LABEL(prefix, name) LABEL2(prefix, name)

extern int main_init(void);
extern void *open(double cap);
extern double step(void *s, double add);
extern void open_retire(void *s) __asm__(LABEL(__USER_LABEL_PREFIX__, "open.retire"));
extern bool scr_exc_pending(void);
extern void scr_exc_clear(void);
extern long scr_obj_live_count(void);

int main(void) {
  if (main_init() != 0) return 9;
  long before = scr_obj_live_count();
  /* Two instances, stepped interleaved on one thread: each keeps its own. */
  void *a = open(16), *b = open(8);
  if (a == NULL || b == NULL || a == b) return 10;
  double ra = 0, rb = 0;
  for (int i = 1; i <= 3; i++) {
    ra = step(a, i);
    rb = step(b, 10 * i);
  }
  if (ra != 6012 || rb != 60120) return 11;
  /* A step borrows: the caller still holds each instance. */
  if (scr_obj_live_count() <= before) return 12;
  /* An opener that throws hands back nothing and keeps nothing. */
  long held = scr_obj_live_count();
  void *refused = open(-1);
  if (refused != NULL || !scr_exc_pending()) return 13;
  scr_exc_clear();
  if (scr_obj_live_count() != held) return 14;
  /* Each retire releases the caller's one reference. */
  open_retire(a);
  if (step(b, 40) != 100200) return 15;
  open_retire(b);
  if (scr_obj_live_count() != before) return 16;
  printf("ok\n");
  return 0;
}
`;

test("a caller opens two instances, steps them interleaved, and retires each once", async () => {
  await inDir("scriptc-retire-native-", async (dir) => {
    // The audited lane builds from the module's IR: clang compiles it on the
    // harness's command line, instrumented like the runtime.
    const module = await build(dir, "llvm", true);
    const harness = join(dir, "harness.c");
    await writeFile(harness, HARNESS);
    const exe = join(dir, "harness");
    await compileC({ cPath: harness, outPath: exe, linkInputs: [module], sanitize: true });
    expect((await execFileAsync(exe)).stdout).toBe("ok\n");
  });
});
