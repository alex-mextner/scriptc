import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { emitLlvmModule } from "../src/backend/llvm/emitter.js";
import { compile, deserializeModule } from "../src/index.js";

async function emitted(program: string): Promise<(name: string) => string> {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-data-view-window-"));
  try {
    const entry = join(import.meta.dirname, "../../../tests/corpus", program);
    const outPath = join(dir, "windows.ir.json");
    const result = await compile(entry, {
      outDir: dir,
      outPath,
      outputKind: "ir",
    });
    if (!result.ok)
      throw new Error(result.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    const ll = emitLlvmModule(deserializeModule(await readFile(outPath, "utf8")), {
      pointerBits: 64,
    });
    return (name) =>
      ll.match(
        new RegExp(
          `define internal [^\\n]+ @sc_(?:b)?f_${name}(?:\\.i32)?\\([^\\n]*\\) align 64 #0 \\{([\\s\\S]*?)\\n\\}`,
        ),
      )![1]!;
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

// The checked construction, which boxes the buffer and the numbers. A
// `.buffer` read (scr_array_buffer_from_bytes) is not a construction.
const BOXED_CONSTRUCTION = /@scr_array_buffer_view_dv\(/;
const VIEW_CONSTRUCTION = /@scr_dataview_new\(/;

test("an exact window that is only read, written or passed to a reading function builds no view", async () => {
  const body = await emitted("data-view-windows.ts");
  for (const name of ["probeOf", "wideOf", "stamp", "placeOf", "rebound", "outOfRange"]) {
    expect(body(name)).not.toMatch(BOXED_CONSTRUCTION);
    expect(body(name)).not.toMatch(VIEW_CONSTRUCTION);
  }
});

test("a window whose identity is observed, kept or not exact builds a view of its own", async () => {
  const body = await emitted("data-view-windows.ts");
  for (const name of [
    "sameAs",
    "kept",
    "stored",
    "captured",
    "shown",
    "shifted",
    "words",
    "whole",
  ]) {
    expect(body(name)).not.toMatch(BOXED_CONSTRUCTION);
    expect(body(name)).toMatch(VIEW_CONSTRUCTION);
  }
});

test("a program whose buffers resize or detach builds every window as a view", async () => {
  const body = await emitted("data-view-windows-resizable.ts");
  expect(body("probeOf")).not.toMatch(BOXED_CONSTRUCTION);
  expect(body("probeOf")).toMatch(VIEW_CONSTRUCTION);
});
