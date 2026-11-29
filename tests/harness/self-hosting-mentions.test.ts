import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { compile } from "@scriptc/compiler";
import { expect, test } from "vitest";
import { LlEmitter } from "../../packages/compiler/src/backend/llvm/emitter.js";
import {
  mangleBorrowedFunction,
  mangleFunction,
} from "../../packages/compiler/src/backend/mangle.js";
import { deserializeModule } from "../../packages/compiler/src/ir/serialize.js";

/** Independent match over the original symbol grammar, including borrowed bodies. */
class ReferenceEmitter extends LlEmitter {
  override someMentionedFunction(text: string, visit: (callee: string) => boolean): boolean {
    const names = new Map<string, string>();
    for (const fn of this.mod.functions) {
      names.set(mangleFunction(fn.name), fn.name);
      names.set(mangleBorrowedFunction(fn.name), fn.name);
    }
    for (const match of text.matchAll(/@(sc_b?f_[A-Za-z0-9_]+)/g)) {
      const callee = names.get(match[1]!);
      if (callee !== undefined && visit(callee)) return true;
    }
    return false;
  }
}

test("ordinary and borrowed mentions preserve parking and stackless decisions on real corpus IR", async () => {
  const root = fileURLToPath(new URL("../..", import.meta.url));
  const outDir = mkdtempSync(join(tmpdir(), "scriptc-mentions-"));
  let parking = 0;
  let stackless = 0;
  try {
    for (const fixture of ["1029-async-eager-chains.ts", "5024-lifetime-region-await-forms.ts"]) {
      const outPath = join(outDir, `${fixture}.ir`);
      const built = await compile(join(root, "tests/corpus", fixture), {
        outDir,
        outPath,
        outputKind: "ir",
      });
      if (!built.ok) throw new Error(built.diagnostics.map((d) => d.message).join("\n"));
      const document = readFileSync(outPath, "utf8");
      const emitter = new LlEmitter(deserializeModule(document), {});
      const reference = new ReferenceEmitter(deserializeModule(document), {});
      expect(emitter.emitModuleParts()).toEqual(reference.emitModuleParts());
      const parks = emitter.parkingFunctions();
      expect(parks).toEqual(reference.parkingFunctions());
      expect(emitter.stacklessAsync).toEqual(reference.stacklessAsync);
      parking += parks?.size ?? 0;
      stackless += emitter.stacklessAsync.size;

      const name = emitter.mod.functions[0]?.name;
      if (name === undefined) throw new Error("empty corpus module");
      const text = "@sc_bf_ @" + mangleBorrowedFunction(name) + " @" + mangleFunction(name);
      const visited: string[] = [];
      expect(
        emitter.someMentionedFunction(text, (callee) => {
          visited.push(callee);
          return true;
        }),
      ).toBe(true);
      expect(visited).toEqual([name]);
    }
    expect(parking).toBeGreaterThan(0);
    expect(stackless).toBeGreaterThan(0);
  } finally {
    rmSync(outDir, { force: true, recursive: true });
  }
});
