import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { lstat, mkdir, mkdtemp, readFile, readdir, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { compile, deserializeModule } from "../src/index.js";
import { emitLlvmModule } from "../src/backend/llvm/emitter.js";

test("--export-init gives a kept-exports module the initializer its exports' module values need", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-export-init-"));
  try {
    const entry = join(dir, "main.ts");
    const llPath = join(dir, "main.ll");
    await writeFile(
      entry,
      `const TABLE = new Int32Array(4);
export function tableLength(): number {
  return TABLE.length + _x25_init_user();
}
// A name that mangles like a module initializer's is still a function.
function _x25_init_user(): number {
  return 0;
}
`,
    );
    const build = async (exportInit?: string): Promise<string> => {
      const res = await compile(entry, {
        outDir: dir,
        outPath: llPath,
        outputKind: "llvm",
        keepExports: true,
        ...(exportInit === undefined ? {} : { exportInit, initBodiesPath: join(dir, "bodies.json") }),
      });
      if (!res.ok) {
        throw new Error(res.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
      }
      return readFile(llPath, "utf8");
    };

    // The export reads the module value the entry's initializer stores, and
    // nothing global reaches that initializer without the entry.
    const bare = await build();
    expect(bare).toMatch(/^define double @tableLength\(\)/m);
    expect(bare).toMatch(/load ptr, ptr @sc_g_e_TABLE/);
    expect(bare).toMatch(/^define internal void @sc_f__x25_main\(\)/m);
    expect(bare).not.toContain("call void @sc_f__x25_main()");

    const withInit = await build("main_init");
    const init = /^define i32 @main_init\(\)[^\n]*\{[\s\S]*?^\}/m.exec(withInit);
    expect(init).not.toBeNull();
    // The artifact lists the bodies its initializer runs: the initializer, the
    // entry function and the module's initializer. A function that only
    // mangles like one is not among them.
    const listed = /^!scriptc\.init_bodies = !\{!(\d+)\}$/m.exec(withInit);
    expect(listed).not.toBeNull();
    const node = new RegExp(`^!${listed![1]} = !\\{(.*)\\}$`, "m").exec(withInit);
    expect(node![1]!.split(", ").sort()).toEqual([
      "ptr @main_init",
      "ptr @sc_f__x25_init_0",
      "ptr @sc_f__x25_main",
    ]);
    expect(withInit).toMatch(/^define internal [^\n]*@sc_f__x25_init_user\(/m);
    // The same list is the build's own answer, beside the artifact: an audit
    // takes the bodies from it, never from the artifact's text.
    expect(JSON.parse(await readFile(join(dir, "bodies.json"), "utf8"))).toEqual(
      node![1]!.split(", ").map((operand) => operand.slice("ptr @".length)),
    );
    // It is the list of an artifact that holds an initializer, written beside
    // it and only once it is: every other request is refused, and writes none.
    const refused = join(dir, "refused.json");
    const kept = { keepExports: true, exportInit: "main_init", initBodiesPath: refused } as const;
    for (const options of [
      { outPath: llPath, outputKind: "llvm", keepExports: true, initBodiesPath: refused },
      { outPath: join(dir, "main.ir.json"), outputKind: "ir", ...kept },
      { outPath: join(dir, "main"), outputKind: "exe", ...kept },
      { outPath: join(dir, "main"), ...kept },
    ] as const) {
      const res = await compile(entry, { outDir: dir, ...options });
      expect(res.ok).toBe(false);
      if (!res.ok) expect(res.diagnostics.map((d) => d.code)).toEqual(["SC3002"]);
      expect(existsSync(refused)).toBe(false);
    }
    // The list never takes the artifact's file, by whatever names the two
    // reach it: the artifact stays as written and no list is published.
    const links = join(dir, "links");
    await mkdir(links);
    const shared = join(links, "bodies.json");
    await symlink(links, join(dir, "alias"));
    await symlink("bodies.json", join(links, "linked.ll"));
    await symlink(shared, join(links, "linked.o"));
    await symlink(join("..", "alias", "linked.ll"), join(links, "twice.ll"));
    // The kernel follows `bridge` before it applies `..`.
    await mkdir(join(links, "other", "sub"), { recursive: true });
    await symlink(join("other", "sub"), join(links, "bridge"));
    await symlink("bridge/../bodies.json", join(links, "bridged.ll"));
    for (const [outPath, outputKind, list] of [
      [shared, "llvm", shared],
      [join(dir, "alias", "bodies.json"), "llvm", shared],
      [join(links, "linked.ll"), "llvm", shared],
      [join(links, "twice.ll"), "llvm", shared],
      [join(links, "bridged.ll"), "llvm", join(links, "other", "bodies.json")],
    ] as const) {
      await rm(shared, { force: true });
      await rm(join(links, "other", "bodies.json"), { force: true });
      const res = await compile(entry, {
        outDir: dir,
        outPath,
        outputKind,
        keepExports: true,
        exportInit: "main_init",
        initBodiesPath: list,
      });
      expect([outPath, res.ok]).toEqual([outPath, false]);
      if (!res.ok) expect(res.diagnostics.map((d) => d.code)).toEqual(["SC3002"]);
      // What the path holds is the artifact, never the list.
      expect((await readFile(list)).subarray(0, 2).toString()).not.toBe('["');
    }
    // The object writer replaces a link at -o instead of writing through it,
    // so there the two stay apart and both are published.
    await rm(shared, { force: true });
    const apart = await compile(entry, {
      outDir: dir,
      outPath: join(links, "linked.o"),
      outputKind: "obj",
      keepExports: true,
      exportInit: "main_init",
      initBodiesPath: shared,
    });
    expect(apart.ok).toBe(true);
    expect(JSON.parse(await readFile(shared, "utf8"))).toContain("main_init");
    expect((await lstat(join(links, "linked.o"))).isSymbolicLink()).toBe(false);
    // A build the backend refuses publishes no list either.
    const awaiting = join(dir, "awaiting.ts");
    await writeFile(awaiting, `await null;\nexport function one(): number {\n  return 1;\n}\n`);
    const late = await compile(awaiting, {
      outDir: dir,
      outPath: join(dir, "awaiting.ll"),
      outputKind: "llvm",
      ...kept,
    });
    expect(late.ok).toBe(false);
    if (!late.ok) expect(late.diagnostics.map((d) => d.code)).toEqual(["SC3002"]);
    expect(existsSync(refused)).toBe(false);
    // The list's scratch file is no path the build could have been given:
    // only the artifact and the list are left in a directory of their own.
    const own = join(dir, "own");
    const ownList = join(own, "bodies.json");
    const published = await compile(entry, {
      outDir: dir,
      outPath: join(own, "main.ll"),
      outputKind: "llvm",
      keepExports: true,
      exportInit: "main_init",
      initBodiesPath: ownList,
    });
    expect(published.ok).toBe(true);
    expect((await readdir(own)).sort()).toEqual(["bodies.json", "main.ll"]);
    expect(bare).not.toContain("scriptc.init_bodies");
    // The entry evaluates the module and names nothing else: an object whose
    // module values need no runtime links without one.
    // Its result is whether that evaluation threw; this module's cannot.
    expect(init![0].split("\n").slice(2, -1)).toEqual([
      "  call void @sc_f__x25_main() noinline",
      "  ret i32 0",
    ]);
    // The entry is the only difference.
    expect(
      withInit
        .replace(`${init![0]}\n\n`, "")
        .replace(`${listed![0]}\n${node![0]}\n`, ""),
    ).toBe(bare);

    // A top level that may throw answers through the pending exception.
    const throwing = join(dir, "throwing.ts");
    await writeFile(
      throwing,
      `if (Date.now() < 0) throw new RangeError("clock");
export function one(): number {
  return 1;
}
`,
    );
    const thrown = await compile(throwing, {
      outDir: dir,
      outPath: join(dir, "throwing.ll"),
      outputKind: "llvm",
      keepExports: true,
      exportInit: "throwing_init",
    });
    if (!thrown.ok) throw new Error(thrown.diagnostics.map((d) => d.message).join("\n"));
    const throwingInit = /^define i32 @throwing_init\(\)[^\n]*\{[\s\S]*?^\}/m.exec(
      await readFile(join(dir, "throwing.ll"), "utf8"),
    );
    expect(throwingInit![0].split("\n").slice(2, -1)).toEqual([
      "  call void @sc_f__x25_main() noinline",
      "  %exc = call zeroext i1 @scr_exc_pending()",
      "  %threw = zext i1 %exc to i32",
      "  ret i32 %threw",
    ]);

    // A host that calls the initializer first links against the artifact.
    const host = join(dir, "host.ll");
    await writeFile(
      host,
      `declare i32 @main_init()
declare double @tableLength()
define double @host() {
  %threw = call i32 @main_init()
  %n = call double @tableLength()
  ret double %n
}
`,
    );
    const bitcode = join(dir, "main.bc");
    execFileSync("clang", ["-Wno-override-module", "-c", "-emit-llvm", llPath, "-o", bitcode]);
    execFileSync("clang", [
      "-Wno-override-module",
      "-O2",
      "-S",
      "-emit-llvm",
      "-Xclang",
      "-mlink-bitcode-file",
      "-Xclang",
      bitcode,
      host,
      "-o",
      join(dir, "linked.ll"),
    ]);
    expect(await readFile(join(dir, "linked.ll"), "utf8")).toMatch(/^define [^\n]*@host\(/m);

    for (const refused of [
      { exportInit: "main_init" },
      { exportInit: "not a symbol", keepExports: true },
    ] as const) {
      const res = await compile(entry, {
        outDir: dir,
        outPath: llPath,
        outputKind: "llvm",
        ...refused,
      });
      const messages = res.ok ? "" : res.diagnostics.map((d) => d.message).join("\n");
      expect(messages).toContain("--export-init");
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

const runtimePack = join(import.meta.dirname, "../../runtime-darwin-arm64");

/** The release runtime's objects, as an archive a host links what it needs from. */
async function runtimeArchive(dir: string): Promise<string> {
  const pack = JSON.parse(await readFile(join(runtimePack, "runtime-pack.json"), "utf8")) as {
    flavors: Record<
      string,
      { runtime_units: { variants: { when?: Record<string, boolean>; path: string }[] }[] }
    >;
  };
  const objects = pack.flavors["release"]!.runtime_units.flatMap((unit) =>
    unit.variants
      .filter((v) => v.when !== undefined && Object.keys(v.when).length === 1 && v.when["workers"] === false)
      .map((v) => join(runtimePack, v.path)),
  );
  const archive = join(dir, "libruntime.a");
  execFileSync("ar", ["rcs", archive, ...objects]);
  return archive;
}

test.skipIf(process.platform !== "darwin" || process.arch !== "arm64" || !existsSync(join(runtimePack, "artifacts")))(
  "a linked host reads 0 from an initializer that succeeds, and 1 with a pending exception from one that throws",
  async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-export-init-host-"));
    try {
      const modules = {
        fine: `const TABLE = new Int32Array([3, 5, 8]);
let runs = 0;
runs++;
export function total(): number {
  return TABLE[0]! + TABLE[1]! + TABLE[2]! + runs * 100;
}
export function bump(): void {
  TABLE[0] = TABLE[0]! + 10;
}
`,
        failing: `if (Date.now() > 0) throw new RangeError("no clock");
export function unused(): number {
  return 1;
}
`,
      };
      const objects: string[] = [];
      for (const [name, source] of Object.entries(modules)) {
        const entry = join(dir, `${name}.ts`);
        await writeFile(entry, source);
        const res = await compile(entry, {
          outDir: dir,
          outPath: join(dir, `${name}.o`),
          outputKind: "obj",
          keepExports: true,
          exportInit: `${name}_init`,
        });
        if (!res.ok) throw new Error(res.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
        objects.push(join(dir, `${name}.o`));
      }
      const host = join(dir, "host.c");
      await writeFile(
        host,
        `#include <stdbool.h>
#include <stdio.h>
int fine_init(void);
int failing_init(void);
double total(void);
void bump(void);
bool scr_exc_pending(void);
int main(void) {
  int fine = fine_init();
  bool after_fine = scr_exc_pending();
  double sum = total();
  bump();
  int again = fine_init();
  double sum_again = total();
  int failing = failing_init();
  printf("%d %d %g %d %g %d %d\\n", fine, after_fine, sum, again, sum_again, failing, scr_exc_pending());
  return 0;
}
`,
      );
      const binary = join(dir, "host");
      execFileSync("clang", [host, ...objects, await runtimeArchive(dir), "-o", binary]);
      // fine: 0, nothing pending, the table is made and the top level ran
      // once. The host then changes the table through an export; a second
      // call answers 0 and the change is still there, so nothing ran again.
      // failing: 1, and the exception is the host's to read.
      expect(execFileSync(binary, { encoding: "utf8" })).toBe("0 0 116 0 126 1 1\n");

      // The optimizer keeps the list of the initializer's bodies.
      const ll = join(dir, "fine.ll");
      const res = await compile(join(dir, "fine.ts"), {
        outDir: dir,
        outPath: ll,
        outputKind: "llvm",
        keepExports: true,
        exportInit: "fine_init",
      });
      if (!res.ok) throw new Error(res.diagnostics.map((d) => d.message).join("\n"));
      const optimized = execFileSync("clang", ["-O3", "-S", "-emit-llvm", "-Wno-override-module", ll, "-o", "-"], {
        encoding: "utf8",
        stdio: ["ignore", "pipe", "ignore"],
      });
      const list = /^!scriptc\.init_bodies = !\{!(\d+)\}$/m.exec(optimized);
      const node = new RegExp(`^!${list![1]} = !\\{(.*)\\}$`, "m").exec(optimized);
      expect(node![1]!.split(", ").sort()).toEqual([
        "ptr @fine_init",
        "ptr @sc_f__x25_init_0",
        "ptr @sc_f__x25_main",
      ]);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  },
);

test("an x86-64-v3 artifact keeps each listed body as the one definition of its name", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-export-init-v3-"));
  try {
    const entry = join(dir, "main.ts");
    const irPath = join(dir, "main.ir.json");
    await writeFile(
      entry,
      `const TABLE = new Int32Array(64);
for (let i = 0; i < TABLE.length; i++) TABLE[i] = i * 3;
export function at(i: number): number {
  let sum = 0;
  for (let k = 0; k <= i && k < TABLE.length; k++) sum += TABLE[k]!;
  return sum;
}
`,
    );
    const res = await compile(entry, { outDir: dir, outPath: irPath, outputKind: "ir", keepExports: true });
    if (!res.ok) throw new Error(res.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    const ll = emitLlvmModule(deserializeModule(await readFile(irPath, "utf8")), {
      targetTriple: "x86_64-unknown-linux-gnu",
      unwindAbi: true,
      targetCpu: "x86-64-v3",
      keepExports: true,
      omitMain: true,
      exportInit: "main_init",
    });
    const list = /^!scriptc\.init_bodies = !\{!(\d+)\}$/m.exec(ll);
    const node = new RegExp(`^!${list![1]} = !\\{(.*)\\}$`, "m").exec(ll);
    const bodies = node![1]!.split(", ").map((operand) => operand.slice("ptr @".length));
    expect(bodies.sort()).toEqual(["main_init", "sc_f__x25_init_0", "sc_f__x25_main"]);
    // The pass that copies a function for the baseline and the x86-64-v3
    // level leaves a dispatcher under its name. A listed body is not copied:
    // its name is its code.
    expect(ll).toMatch(/^define [^\n]*@at\.v3\(/m);
    for (const body of bodies) {
      expect(ll).toMatch(new RegExp(`^define [^\\n]*@${body}\\(`, "m"));
      expect(ll).not.toMatch(new RegExp(`@${body}\\.(base|v3)\\(`));
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("--export-init installs the stack guard whenever the module emits stack checks", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-export-init-stack-"));
  try {
    const entry = join(dir, "main.ts");
    const llPath = join(dir, "main.ll");
    await writeFile(
      entry,
      `function recurse(n: number): number {
  if (n <= 0) return 0;
  const arr = [n];
  return arr[0]! + recurse(n - 1);
}
export function run(n: number): number {
  return recurse(n);
}
`,
    );
    const res = await compile(entry, {
      outDir: dir,
      outPath: llPath,
      outputKind: "llvm",
      keepExports: true,
      exportInit: "main_init",
    });
    if (!res.ok) throw new Error(res.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    const ll = await readFile(llPath, "utf8");
    const init = /^define i32 @main_init\(\)[^\n]*\{[\s\S]*?^\}/m.exec(ll);
    expect(init).not.toBeNull();
    expect(init![0]).toContain("call void @scr_stack_guard_init()");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
