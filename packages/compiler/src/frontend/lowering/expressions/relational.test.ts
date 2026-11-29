import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { compile, deserializeModule } from "../../../index.js";
import type { IrFunction } from "../../../ir/ir.js";

async function functionsOf(source: string): Promise<IrFunction[]> {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-relational-"));
  try {
    const entry = join(dir, "main.ts"),
      output = join(dir, "main.ir.json");
    await writeFile(entry, source);
    const result = await compile(entry, { outDir: dir, outPath: output, outputKind: "ir" });
    if (!result.ok)
      throw new Error(result.diagnostics.map((item) => `${item.code}: ${item.message}`).join("\n"));
    return deserializeModule(await readFile(output, "utf8")).functions;
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

function bodyOf(functions: IrFunction[], name: string): string {
  const fn = functions.find((candidate) => candidate.name === name);
  expect(fn, name).toBeDefined();
  return JSON.stringify(fn!.body);
}

const probe = (key: string): string => `
const KEY: unique symbol = ${key};
function has(raw: Uint8Array | readonly number[] | { readonly n: number }): boolean {
  return KEY in raw;
}
console.log(has(new Uint8Array(1)), has([1]), has({ n: 1 }));
`;

test("a program symbol's in over object arms answers by tag, without a checked-dynamic receiver", async () => {
  const body = bodyOf(await functionsOf(probe(`Symbol.for("relational.test.key")`)), "has");
  expect(body).not.toContain('"kind":"dynFrom"');
  expect(body).toContain('"kind":"boolLit","value":false');
});

test("a registry key Node's own prototypes carry keeps the checked-dynamic answer", async () => {
  // Buffer.prototype holds Symbol.for("nodejs.util.inspect.custom"): a byte
  // arm's tag cannot answer for it.
  const body = bodyOf(await functionsOf(probe(`Symbol.for("nodejs.util.inspect.custom")`)), "has");
  expect(body).toContain('"kind":"dynFrom"');
});
