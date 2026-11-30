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
