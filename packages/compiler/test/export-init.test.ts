import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { compile } from "../src/index.js";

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
        ...(exportInit === undefined ? {} : { exportInit }),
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
    expect(bare).not.toContain("scriptc.init_bodies");
    // The entry evaluates the module and names nothing else: an object whose
    // module values need no runtime links without one.
    expect(init![0].split("\n").slice(2, -1)).toEqual([
      "  call void @sc_f__x25_main() noinline",
      "  %exc = call zeroext i1 @scr_exc_pending()",
      "  %threw = zext i1 %exc to i32",
      "  ret i32 %threw",
    ]);
    // The entry is the only difference.
    expect(
      withInit
        .replace(`${init![0]}\n\n`, "")
        .replace(`${listed![0]}\n${node![0]}\n`, ""),
    ).toBe(bare);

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
export function total(): number {
  return TABLE[0]! + TABLE[1]! + TABLE[2]!;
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
bool scr_exc_pending(void);
int main(void) {
  int fine = fine_init();
  bool after_fine = scr_exc_pending();
  double sum = total();
  int again = fine_init();
  int failing = failing_init();
  printf("%d %d %g %d %d %d\\n", fine, after_fine, sum, again, failing, scr_exc_pending());
  return 0;
}
`,
      );
      const binary = join(dir, "host");
      execFileSync("clang", [host, ...objects, await runtimeArchive(dir), "-o", binary]);
      // fine: 0, nothing pending, the table is made, a second call is a no-op.
      // failing: 1, and the exception is the host's to read.
      expect(execFileSync(binary, { encoding: "utf8" })).toBe("0 0 16 0 1 1\n");
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  },
);
