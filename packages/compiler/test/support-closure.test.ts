// A kept-export object that carries its support closure: the runtime bodies
// its exports and initializer reach are linked into its one module, internal
// to it, so a host links the object with no scriptc runtime and the module
// holds every body the object runs.
import { execFile, execFileSync } from "node:child_process";
import { mkdir, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { expect, test, vi } from "vitest";
import { linkNativeSupport } from "../src/backend/native-codegen.js";
import { resolveCc } from "../src/backend/native/driver.js";
import { compile } from "../src/index.js";

const execFileAsync = promisify(execFile);
const repoRoot = join(import.meta.dirname, "../../..");
const INIT = "support_test_init";

function zigOnPath(): boolean {
  try {
    execFileSync("zig", ["version"], { stdio: "ignore" });
    return true;
  } catch {
    return false;
  }
}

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

/** Builds `source` as a kept-export artifact with its support closure. */
async function buildClosure(
  dir: string,
  source: string,
  outputKind: "llvm" | "obj",
  options: { threadInstances?: true } = {},
): Promise<{ ok: true; path: string } | { ok: false; codes: string[]; messages: string[] }> {
  const entry = join(dir, "main.ts");
  await writeFile(entry, source);
  const outPath = join(dir, outputKind === "obj" ? "main.o" : "main.ll");
  const built = await compile(entry, {
    outDir: dir,
    outPath,
    outputKind,
    keepExports: true,
    exportInit: INIT,
    supportClosure: true,
    ...options,
  });
  if (!built.ok)
    return {
      ok: false,
      codes: built.diagnostics.map((d) => d.code),
      messages: built.diagnostics.map((d) => d.message),
    };
  return { ok: true, path: outPath };
}

/** The global names an LLVM module declares without defining. */
function declared(ir: string): string[] {
  return [...ir.matchAll(/^declare [^@]*@"?([^"(]+)"?\(/gm)]
    .map((m) => m[1]!)
    .filter((name) => !name.startsWith("llvm."));
}

// Typed arrays over a buffer that never exists as a value, a DataView, an
// array of records and a caught RangeError: the runtime bodies of each join
// the object, and its answers are Node's.
const TYPED = `interface Cell {
  key: number;
  weight: number;
}
const CELLS: Cell[] = [];
for (let i = 0; i < 8; i++) CELLS.push({ key: i * 3, weight: 1 / (i + 1) });
export function score(n: number): number {
  const view = new DataView(new ArrayBuffer(16));
  view.setFloat64(0, n, true);
  const words = new Uint32Array(view.buffer, 0, 2);
  let sum = words[0]! ^ words[1]!;
  for (const cell of CELLS) sum += cell.key * cell.weight;
  return sum;
}
export function refused(offset: number): number {
  try {
    return new Uint16Array(new ArrayBuffer(8), offset).length;
  } catch (e) {
    return e instanceof RangeError ? -e.message.length : -1;
  }
}
`;

const HOST = `#include <stdio.h>
#include <stdint.h>
int32_t ${INIT}(void);
double score(double);
double refused(double);
int main(void) {
  if (${INIT}() != 0) return 2;
  printf("%.17g %.17g %.17g %.17g\\n", score(1.5), score(-7), refused(2), refused(3));
  return 0;
}
`;

test("a kept-export object with its support closure links into a host with no scriptc runtime and answers as Node does", async () => {
  await inDir("scriptc-support-host-", async (dir) => {
    const built = await buildClosure(dir, TYPED, "obj");
    if (!built.ok) throw new Error(built.messages.join("\n"));
    const { stdout: undefinedSymbols } = await execFileAsync("nm", ["-u", built.path]);
    expect(undefinedSymbols).not.toMatch(/\b_?(scr|sc)_\w+/);
    await writeFile(join(dir, "host.c"), HOST);
    const exe = join(dir, "host");
    await execFileAsync("cc", [join(dir, "host.c"), built.path, "-o", exe]);
    const { stdout: native } = await execFileAsync(exe);
    const driver = join(dir, "node-driver.mjs");
    await writeFile(
      driver,
      `import { score, refused } from "./main.ts";
const g = (x) => Number(x.toPrecision(17));
console.log([score(1.5), score(-7), refused(2), refused(3)].map(g).join(" "));
`,
    );
    const { stdout: node } = await execFileAsync(process.execPath, [driver], { cwd: dir });
    expect(native.trim().split(" ").map(Number)).toEqual(node.trim().split(" ").map(Number));
  });
});

test("a closure call in an artifact that links no receiver reader takes no receiver bracket", async () => {
  await inDir("scriptc-support-receiver-", async (dir) => {
    const built = await buildClosure(
      dir,
      `type Step = (x: number) => number;
const STEPS: Step[] = [(x) => x + 1, (x) => x * 2];
export function run(x: number, i: number): number {
  const step = STEPS[i % STEPS.length]!;
  return step(x);
}
`,
      "llvm",
    );
    if (!built.ok) throw new Error(built.messages.join("\n"));
    const ir = await readFile(built.path, "utf8");
    expect(ir).not.toMatch(/@scr_dyn_this_(push|pop)/);
    expect(declared(ir).filter((name) => /^(scr|sc)_/.test(name))).toEqual([]);
    expect(ir).not.toMatch(/define [^@]*@(scr_dyn_|scr_union|scr_value_)/);
  });
});

test("a receiver bracket a program passes as a value stays, with the call that takes it", async () => {
  await inDir("scriptc-support-bracket-use-", async (dir) => {
    // A runtime unit that defines neither bracket nor a receiver reader.
    const source = join(dir, "unit.c");
    const unit = join(dir, "unit.bc");
    await writeFile(source, "void scr_unrelated(void) {}\n");
    const cc = resolveCc();
    await execFileAsync(cc.argv[0]!, [...cc.argv.slice(1), "-c", "-emit-llvm", source, "-o", unit]);
    const ir = await linkNativeSupport(
      `declare void @scr_dyn_this_push(ptr)
declare void @scr_dyn_this_pop()
declare void @observe(ptr)

define void @run() {
  call void @scr_dyn_this_push(ptr null)
  call void @observe(ptr @scr_dyn_this_push)
  call void @scr_dyn_this_pop()
  ret void
}
`,
      [unit],
      dir,
    );
    expect(ir).toMatch(/call void @observe\(ptr @scr_dyn_this_push\)/);
    expect(ir).not.toMatch(/call void @scr_dyn_this_(push|pop)\(/);
    expect(declared(ir)).toContain("scr_dyn_this_push");
    expect(declared(ir)).not.toContain("scr_dyn_this_pop");
  });
});

// The closure carries every body the artifact reaches, the checked-dynamic
// tier's too: nothing it runs is left to a runtime outside it, so the audit
// that reads the module sees, and can refuse, each dynamic-tier body.
test("a support closure over a checked-dynamic value holds the dynamic tier's bodies it reaches", async () => {
  await inDir("scriptc-support-dynamic-", async (dir) => {
    const built = await buildClosure(
      dir,
      `export function field(n: number): number {
  const value: any = JSON.parse('{"a": ' + n + "}");
  return Number(value.a) + 1;
}
`,
      "llvm",
    );
    if (!built.ok) throw new Error(built.messages.join("\n"));
    const ir = await readFile(built.path, "utf8");
    expect(declared(ir).filter((name) => /^(scr|sc)_/.test(name))).toEqual([]);
    expect(ir).toMatch(/^define internal [^@]*@scr_dyn_\w+\(/m);
  });
});

// A driver that emits debug info by default (zig cc) leaves none in the
// closure's runtime bodies: no build path reaches the artifact, and no
// runtime compiler's debug-info form reaches the helper's verifier.
test.skipIf(!zigOnPath())(
  "a cross-target support closure carries no debug info of the runtime it links",
  async () => {
    vi.stubEnv("SCRIPTC_CC", "zigcc");
    vi.stubEnv("SCRIPTC_TARGET", "wasm32-wasi");
    try {
      await inDir("scriptc-support-wasm-", async (dir) => {
        const built = await buildClosure(
          dir,
          `export function digits(n: number): number {
  return String(n).length;
}
`,
          "llvm",
        );
        if (!built.ok) throw new Error(built.messages.join("\n"));
        const ir = await readFile(built.path, "utf8");
        expect(ir).toMatch(/^define internal [^@]*@scr_str_\w+\(/m);
        expect(ir).not.toMatch(/runtime\/src\/scr_\w+\.c/);
      });
    } finally {
      vi.unstubAllEnvs();
    }
  },
);

test.skipIf(!zigOnPath())(
  "a cross-target support closure accepts a Zig glibc-versioned Linux triple",
  async () => {
    vi.stubEnv("SCRIPTC_CC", "zigcc");
    vi.stubEnv("SCRIPTC_TARGET", "aarch64-linux-gnu.2.28");
    try {
      await inDir("scriptc-support-linux-glibc-", async (dir) => {
        const built = await buildClosure(
          dir,
          `export function digits(n: number): number {
  return String(n).length;
}
`,
          "llvm",
        );
        if (!built.ok) throw new Error(built.messages.join("\n"));
        const ir = await readFile(built.path, "utf8");
        expect(ir).toMatch(/^define internal [^@]*@scr_str_\w+\(/m);
      });
    } finally {
      vi.unstubAllEnvs();
    }
  },
);
test("a support closure needs an async_free graph and an exported initializer", async () => {
  await inDir("scriptc-support-refusals-", async (dir) => {
    const asyncGraph = await buildClosure(
      dir,
      `export function later(x: number): number {
  void Promise.resolve(x);
  return x;
}
`,
      "llvm",
    );
    expect(asyncGraph.ok ? [] : asyncGraph.codes).toContain("SC4005");
    const entry = join(dir, "plain.ts");
    await writeFile(entry, "export function id(x: number): number { return x; }\n");
    const noInit = await compile(entry, {
      outDir: dir,
      outPath: join(dir, "plain.ll"),
      outputKind: "llvm",
      keepExports: true,
      supportClosure: true,
    });
    expect(noInit.ok ? [] : noInit.diagnostics.map((d) => d.code)).toContain("SC3002");
  });
});

// One runtime instance per thread: each thread runs the initializer for its
// own instance, opens its own retained state and steps it, interleaved with
// the other thread; a module value and a pending throw are the thread's own.
const TALLY = `export class Tally {
  total: number = 0;
  constructor(readonly base: number) {}
}
let opened = 0;
export function openTally(base: number): Tally {
  if (base < 0) throw new RangeError("negative base");
  opened = opened + 1;
  return new Tally(base);
}
export function addTally(t: Tally, n: number): number {
  t.total = t.total + n;
  return t.base + t.total + opened * 1000;
}
`;

// The accessors' names carry a dot, so the host binds them by their symbol
// names, under the target's own label prefix.
const THREAD_HOST = `#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#define STR2(x) #x
#define STR(x) STR2(x)
#define SYM(name) STR(__USER_LABEL_PREFIX__) "${INIT}." name
int32_t init_per_thread(void) __asm__(SYM("per_thread"));
bool exc_pending(void) __asm__(SYM("exc_pending"));
void exc_clear(void) __asm__(SYM("exc_clear"));
void *openTally(double);
double addTally(void *, double);

// The two threads take turns: thread k acts at the steps whose parity is k.
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t moved = PTHREAD_COND_INITIALIZER;
static int step = 0;
static void turn(int k) {
  pthread_mutex_lock(&lock);
  while (step % 2 != k) pthread_cond_wait(&moved, &lock);
  pthread_mutex_unlock(&lock);
}
static void pass(void) {
  pthread_mutex_lock(&lock);
  step++;
  pthread_cond_broadcast(&moved);
  pthread_mutex_unlock(&lock);
}

static double sums[2][3];
static int inits[2];
static bool threw, other_pending, pending_after_clear;
static void *run(void *arg) {
  int k = (int)(intptr_t)arg;
  turn(k);
  inits[k] = init_per_thread();
  void *tally = openTally(10.0 * (k + 1));
  pass();
  for (int i = 0; i < 3; i++) {
    turn(k);
    sums[k][i] = addTally(tally, i + 1);
    pass();
  }
  // Thread 0 throws and leaves its exception pending across thread 1's turn.
  turn(k);
  if (k == 0) {
    (void)openTally(-1.0);
    threw = exc_pending();
  } else {
    other_pending = exc_pending();
  }
  pass();
  turn(k);
  if (k == 0) {
    exc_clear();
    pending_after_clear = exc_pending();
  }
  pass();
  return NULL;
}

int main(void) {
  pthread_t threads[2];
  for (intptr_t k = 0; k < 2; k++) pthread_create(&threads[k], NULL, run, (void *)k);
  for (int k = 0; k < 2; k++) pthread_join(threads[k], NULL);
  for (int k = 0; k < 2; k++)
    printf("init=%d sums=%g,%g,%g\\n", inits[k], sums[k][0], sums[k][1], sums[k][2]);
  printf("threw=%d other_pending=%d pending_after_clear=%d\\n", threw, other_pending,
         pending_after_clear);
  return 0;
}
`;

test("a thread-instanced kept-export object holds one runtime instance per thread", async () => {
  await inDir("scriptc-support-threads-", async (dir) => {
    const built = await buildClosure(dir, TALLY, "obj", { threadInstances: true });
    if (!built.ok) throw new Error(built.messages.join("\n"));
    await writeFile(join(dir, "host.c"), THREAD_HOST);
    const exe = join(dir, "host");
    await execFileAsync("cc", [join(dir, "host.c"), built.path, "-pthread", "-o", exe]);
    const { stdout } = await execFileAsync(exe);
    // Each thread's module value counts its own opens (1000 each), and its
    // retained Tally only its own steps.
    expect(stdout.trim().split("\n")).toEqual([
      "init=0 sums=1011,1013,1016",
      "init=0 sums=1021,1023,1026",
      "threw=1 other_pending=0 pending_after_clear=0",
    ]);
  });
});

test("only a thread-instanced object defines the per-thread initializer, and only it", async () => {
  await inDir("scriptc-support-thread-symbol-", async (dir) => {
    const processWide = await buildClosure(dir, TALLY, "llvm");
    if (!processWide.ok) throw new Error(processWide.messages.join("\n"));
    const ir = await readFile(processWide.path, "utf8");
    expect(ir).not.toContain(`${INIT}.per_thread`);
    expect(ir).not.toMatch(/thread_local/);
    const threaded = await buildClosure(dir, TALLY, "llvm", {
      threadInstances: true,
    });
    if (!threaded.ok) throw new Error(threaded.messages.join("\n"));
    const threadedIr = await readFile(threaded.path, "utf8");
    expect(threadedIr).toMatch(new RegExp(`^define i32 @"?${INIT}\\.per_thread"?\\(`, "m"));
    expect(threadedIr).not.toMatch(new RegExp(`^define i32 @"?${INIT}"?\\(`, "m"));
    expect(threadedIr).not.toMatch(new RegExp(`^@"?${INIT}"? = alias`, "m"));
    const entry = join(dir, "plain.ts");
    await writeFile(entry, TALLY);
    const bare = await compile(entry, {
      outDir: dir,
      outPath: join(dir, "plain.ll"),
      outputKind: "llvm",
      keepExports: true,
      exportInit: INIT,
      threadInstances: true,
    });
    expect(bare.ok ? [] : bare.diagnostics.map((d) => d.code)).toContain("SC3002");
  });
});

// A host that initializes the process once binds the plain initializer: it
// links against a process-wide object and runs, and against a
// thread-instanced one it does not link, so no thread of it can enter
// thread-local state that host never initialized.
const PROCESS_HOST = `#include <stdint.h>
int32_t ${INIT}(void);
void *openTally(double);
int main(void) { return ${INIT}() == 0 && openTally(1.0) != 0 ? 0 : 1; }
`;

test("a host that initializes the process once does not link a thread-instanced object", async () => {
  await inDir("scriptc-support-thread-link-", async (dir) => {
    await writeFile(join(dir, "host.c"), PROCESS_HOST);
    const exe = join(dir, "host");
    const processWide = await buildClosure(dir, TALLY, "obj");
    if (!processWide.ok) throw new Error(processWide.messages.join("\n"));
    await execFileAsync("cc", [join(dir, "host.c"), processWide.path, "-o", exe]);
    await execFileAsync(exe);
    const threaded = await buildClosure(dir, TALLY, "obj", {
      threadInstances: true,
    });
    if (!threaded.ok) throw new Error(threaded.messages.join("\n"));
    const linked = await execFileAsync("cc", [join(dir, "host.c"), threaded.path, "-o", exe]).then(
      () => "",
      (err: { stderr?: string }) => err.stderr ?? "refused",
    );
    expect(linked).toContain(INIT);
  });
});

// wasm32 without atomics lowers thread-local storage to ordinary globals: an
// object for it would hold one process instance under the per-thread name.
test("a wasm target refuses --thread-instances", async () => {
  vi.stubEnv("SCRIPTC_TARGET", "wasm32-wasi");
  try {
    await inDir("scriptc-support-thread-wasm-", async (dir) => {
      const built = await buildClosure(dir, TALLY, "llvm", {
        threadInstances: true,
      });
      expect(built.ok ? [] : built.codes).toContain("SC3002");
    });
  } finally {
    vi.unstubAllEnvs();
  }
});

// A module whose initializer and kept exports cannot throw owns no pending
// exception state: its support closure omits the exception accessors so no
// exception or allocator runtime unit joins an otherwise self-contained object.
test("a non-throwing support closure omits exception accessors and pulls no exception or allocator runtime", async () => {
  const pure = `export function add(a: number, b: number): number {
  return a + b;
}
`;
  await inDir("scriptc-support-nothrow-", async (dir) => {
    for (const options of [{}, { threadInstances: true as const }]) {
      const ll = await buildClosure(dir, pure, "llvm", options);
      if (!ll.ok) throw new Error(ll.messages.join("\n"));
      const ir = await readFile(ll.path, "utf8");
      expect(ir).not.toContain(`${INIT}.exc_pending`);
      expect(ir).not.toContain(`${INIT}.exc_clear`);
      expect(ir).not.toMatch(/@scr_exc_(pending|clear)\b/);

      const obj = await buildClosure(dir, pure, "obj", options);
      if (!obj.ok) throw new Error(obj.messages.join("\n"));
      const { stdout: symbols } = await execFileAsync("nm", [obj.path]);
      expect(symbols).not.toContain(`${INIT}.exc_pending`);
      expect(symbols).not.toContain(`${INIT}.exc_clear`);
      expect(symbols).not.toMatch(/\b_?scr_\w+/);
      expect(symbols).not.toMatch(/\b_?(free|malloc|calloc|realloc)\b/);
    }
  });
});

// When either the initializer or a kept export may throw, the closure defines
// both exception accessors so the host can observe and clear pending throws.
test("a throwing support closure exports exception accessors for a throwing entry or kept export", async () => {
  const throwingEntry = `if (Date.now() < 0) throw new RangeError("clock");
export function one(): number {
  return 1;
}
`;
  const throwingExport = `export function fail(n: number): number {
  if (n < 0) throw new RangeError("neg");
  return n + 1;
}
`;
  await inDir("scriptc-support-throwing-accessors-", async (dir) => {
    for (const source of [throwingEntry, throwingExport]) {
      const ll = await buildClosure(dir, source, "llvm");
      if (!ll.ok) throw new Error(ll.messages.join("\n"));
      const ir = await readFile(ll.path, "utf8");
      expect(ir).toMatch(new RegExp(`^define zeroext i1 @"?${INIT}\\.exc_pending"?\\(`, "m"));
      expect(ir).toMatch(new RegExp(`^define void @"?${INIT}\\.exc_clear"?\\(`, "m"));
    }
  });
});

// Thread-instanced support closures compile scr_exception.c with
// -DSCR_THREAD_INSTANCES, where scr_exc_active starts NULL per thread and is
// resolved lazily inside scr_exc_pending(). Callers of throwing helpers must
// route pending checks and frame links through the runtime rather than loading
// @scr_exc_active directly, and per-thread initializers must install each
// thread's stack guard so deep recursion throws a catchable RangeError.
test("a thread-instanced throwing support closure runs nested throws and stack-overflow catches across threads", async () => {
  const throwingNested = `function mayFail(n: number): number {
  if (n < 0) throw new RangeError("neg:" + String(n));
  return n * 3;
}
function dive(n: number): number {
  if (n <= 0) return 0;
  const boxed = [n];
  return boxed[0]! + dive(n - 1);
}
export function checkedCall(n: number): number {
  return mayFail(n) + 1;
}
export function caughtCall(n: number): number {
  try {
    return mayFail(n);
  } catch (e) {
    return e instanceof RangeError ? -e.message.length : -1;
  }
}
export function safeDive(n: number): number {
  try {
    return dive(n);
  } catch (e) {
    return e instanceof RangeError ? -42 : -1;
  }
}
`;
  const multiHost = `#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#define STR2(x) #x
#define STR(x) STR2(x)
#define SYM(name) STR(__USER_LABEL_PREFIX__) "${INIT}." name
int32_t init_per_thread(void) __asm__(SYM("per_thread"));
bool exc_pending(void) __asm__(SYM("exc_pending"));
void exc_clear(void) __asm__(SYM("exc_clear"));
double checkedCall(double);
double caughtCall(double);
double safeDive(double);

static int inits[3];
static double ok_vals[3], caught_vals[3], dive_ok[3], dive_ovf[3];
static int pending_after_throw[3], pending_after_clear[3];

static void *worker(void *arg) {
  int k = (int)(intptr_t)arg;
  inits[k] = init_per_thread();
  ok_vals[k] = checkedCall((double)(k + 1));
  caught_vals[k] = caughtCall((double)(-k - 1));
  dive_ok[k] = safeDive(5.0);
  dive_ovf[k] = safeDive(1000000.0);
  (void)checkedCall(-1.0);
  pending_after_throw[k] = exc_pending() ? 1 : 0;
  exc_clear();
  pending_after_clear[k] = exc_pending() ? 1 : 0;
  return NULL;
}

int main(void) {
  pthread_t threads[3];
  for (intptr_t k = 0; k < 3; k++) pthread_create(&threads[k], NULL, worker, (void *)k);
  for (int k = 0; k < 3; k++) pthread_join(threads[k], NULL);
  for (int k = 0; k < 3; k++) {
    printf("t%d:%d,%g,%g,%g,%g,%d,%d\\n", k, inits[k], ok_vals[k], caught_vals[k], dive_ok[k],
           dive_ovf[k], pending_after_throw[k], pending_after_clear[k]);
  }
  return 0;
}
`;
  await inDir("scriptc-support-thread-throws-", async (dir) => {
    const llRes = await buildClosure(dir, throwingNested, "llvm", { threadInstances: true });
    if (!llRes.ok) throw new Error(llRes.messages.join("\n"));
    const ir = await readFile(llRes.path, "utf8");
    expect(ir).not.toMatch(/load ptr, ptr @scr_exc_active/);
    expect(ir).toMatch(/@scr_stack_guard = internal thread_local global/);

    const objRes = await buildClosure(dir, throwingNested, "obj", { threadInstances: true });
    if (!objRes.ok) throw new Error(objRes.messages.join("\n"));
    await writeFile(join(dir, "host.c"), multiHost);
    const exe = join(dir, "host");
    await execFileAsync("cc", [join(dir, "host.c"), objRes.path, "-pthread", "-o", exe]);
    const { stdout } = await execFileAsync(exe);
    expect(stdout.trim().split("\n")).toEqual([
      "t0:0,4,-6,15,-42,1,0",
      "t1:0,7,-6,15,-42,1,0",
      "t2:0,10,-6,15,-42,1,0",
    ]);
  });
}, 30000);
