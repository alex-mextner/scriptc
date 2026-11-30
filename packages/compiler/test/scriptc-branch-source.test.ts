/* A workspace package whose scriptc branch names its TypeScript source, with
 * `types` naming emitted declarations: scriptc compiles the source the branch
 * names, typed by that source, instead of refusing the package as having no
 * implementation in the module graph (SC2013). */

import { spawnSync } from "node:child_process";
import { mkdir, mkdtemp, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { compile } from "../src/index.js";

test("a scriptc branch naming TypeScript source compiles that source", async () => {
  const root = await mkdtemp(join(tmpdir(), "scriptc-branch-source-"));
  try {
    const lib = join(root, "pkgs", "lib");
    await mkdir(join(lib, "src"), { recursive: true });
    await mkdir(join(lib, "dist"), { recursive: true });
    await writeFile(
      join(lib, "package.json"),
      JSON.stringify({
        name: "@demo/lib",
        version: "1.0.0",
        type: "module",
        exports: {
          ".": {
            scriptc: "./src/index.ts",
            types: "./dist/index.d.ts",
            import: "./dist/index.js",
            default: "./dist/index.js",
          },
        },
      }),
    );
    await writeFile(
      join(lib, "src", "index.ts"),
      "export function twice(n: number): number { return n * 2; }\n",
    );
    await writeFile(
      join(lib, "dist", "index.d.ts"),
      "export declare function twice(n: number): number;\n",
    );
    await writeFile(join(lib, "dist", "index.js"), "export function twice(n) { return n * 2; }\n");
    const app = join(root, "app");
    await mkdir(join(app, "node_modules", "@demo"), { recursive: true });
    await symlink(lib, join(app, "node_modules", "@demo", "lib"), "dir");
    await writeFile(
      join(app, "package.json"),
      JSON.stringify({ name: "app", type: "module", private: true }),
    );
    const entry = join(app, "main.ts");
    await writeFile(entry, 'import { twice } from "@demo/lib";\nconsole.log(twice(21));\n');
    const out = join(root, "main");
    const result = await compile(entry, { outDir: root, outPath: out });
    expect(result.ok ? [] : result.diagnostics.map((d) => `${d.code} ${d.message}`)).toEqual([]);
    const run = spawnSync(out, { encoding: "utf8" });
    expect(run.stdout).toBe("42\n");
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});
