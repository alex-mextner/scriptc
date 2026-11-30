import { execFileSync } from "node:child_process";
import { readFile, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { expect, test } from "vitest";
import { compile, deserializeModule } from "../src/index.js";
import { emitLlvmModule } from "../src/backend/llvm/emitter.js";
import { type LiteralFunction, literalFacts, spanOf } from "./literal-facts.js";
import { fnBody, granted, proven, scratch, source } from "./byte-search-fixture.js";

//#region byte-searches
test("a proven byte search answers what the loop answers under Node", async () => {
  const dir = await scratch("scriptc-byte-search-run-");
  try {
    const entry = join(dir, "main.ts");
    await writeFile(entry, source);
    const floor = execFileSync(process.execPath, [entry], { encoding: "utf8" });
    const outPath = join(dir, "main");
    const built = await compile(entry, {
      outDir: dir,
      outPath,
      outputKind: "exe",
      facts: proven(entry, granted),
    });
    if (!built.ok) throw new Error(built.diagnostics.map((d) => d.message).join("\n"));
    expect(execFileSync(outPath, { encoding: "utf8" })).toBe(floor);
    const ll = await compile(entry, {
      outDir: dir,
      outPath: join(dir, "main.ll"),
      outputKind: "llvm",
      facts: proven(entry, granted),
    });
    if (!ll.ok) throw new Error(ll.diagnostics.map((d) => d.message).join("\n"));
    const text = await readFile(join(dir, "main.ll"), "utf8");
    for (const name of ["searchDv", "searchU8", "search4"])
      expect(fnBody(text, name)).toContain("bsearch.wide");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("each target takes its proven compare form, and an open or unmatched grant keeps the loop", async () => {
  const dir = await scratch("scriptc-byte-search-ir-");
  try {
    const entry = join(dir, "main.ts");
    await writeFile(entry, source);
    const irPath = join(dir, "main.ir.json");
    const lowered = await compile(entry, { outDir: dir, outPath: irPath, outputKind: "ir" });
    if (!lowered.ok) throw new Error(lowered.diagnostics.map((d) => d.message).join("\n"));
    const mod = deserializeModule(await readFile(irPath, "utf8"));
    const positionSources = new Map([[entry, source]]);
    const emit = (functions: readonly LiteralFunction[], target: object = {}) =>
      emitLlvmModule(mod, { facts: proven(entry, functions), positionSources, ...target });

    const arm = emit(granted, { targetTriple: "arm64-apple-macosx14.0.0" });
    const nibble = fnBody(arm, "searchDv");
    expect(nibble).toContain("load <16 x i8>");
    expect(nibble).toMatch(/lshr <8 x i16> %\w+, <i16 4,/);
    expect(nibble).toMatch(/call i64 @llvm\.cttz\.i64/);
    // The placement test, and the shared-storage test, before the load.
    expect(nibble).toMatch(/icmp ule i64 %\w+, %\w+/);
    // The scalar loop stays as the placement test's other arm.
    expect(nibble).toMatch(/load i8, ptr %\w+, align 1/);
    const proved = fnBody(arm, "searchU8");
    expect(proved).toContain("load <16 x i8>");
    expect(proved).not.toMatch(/icmp ule i64 %\w+, %\w+/);
    expect(fnBody(arm, "search4")).toMatch(/load i32, ptr %\w+, align 1/);

    const x86 = fnBody(emit(granted, { targetTriple: "x86_64-unknown-linux-gnu" }), "searchDv");
    expect(x86).toMatch(/bitcast <16 x i1> %\w+ to i16/);

    const wasm = emit(granted, {
      pointerBits: 32,
      wasi: true,
      targetTriple: "wasm32-unknown-wasi",
    });
    expect(fnBody(wasm, "searchDv")).not.toContain("<16 x i8>");
    expect(fnBody(wasm, "searchDv").match(/load i64, ptr %\w+, align 1/g)).toHaveLength(2);
    const simd = emit(granted, {
      pointerBits: 32,
      wasi: true,
      targetTriple: "wasm32-unknown-wasi",
      targetCpu: "simd128",
    });
    expect(fnBody(simd, "searchDv")).toMatch(/bitcast <16 x i1> %\w+ to i16/);
    expect(simd).toContain('"target-features"="+simd128"');

    const scalar = (functions: readonly LiteralFunction[]) =>
      fnBody(emit(functions, { targetTriple: "arm64-apple-macosx14.0.0" }), "searchDv");
    const dv = granted[0]!;
    const fact = dv.byteSearches![0]!;
    const keeps: [string, LiteralFunction][] = [
      ["no fact", { ...dv, byteSearches: [] }],
      ["open entry requirements", { ...dv, requirements: { established: false, facts: [] } }],
      [
        "a span one byte short",
        {
          ...dv,
          byteSearches: [{ ...fact, span: { ...fact.span, endByte: fact.span.endByte - 1 } }],
        },
      ],
      ["another receiver", { ...dv, byteSearches: [{ ...fact, receiver: "bytes" }] }],
      ["another needle", { ...dv, byteSearches: [{ ...fact, needle: "from" }] }],
      ["another access", { ...dv, byteSearches: [{ ...fact, kind: "typedArrayGet" }] }],
      ["two facts for one loop", { ...dv, byteSearches: [fact, fact] }],
      // A provider outside the type system.
      ["a width of 8", { ...dv, byteSearches: [{ ...fact, width: 8 as 16 }] }],
    ];
    for (const [why, fn] of keeps) expect(scalar([fn]), why).not.toContain("bsearch.wide");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("a loop that is not the canonical first-equal search keeps its scalar form", async () => {
  const dir = await scratch("scriptc-byte-search-shape-");
  try {
    const shapes: [string, string][] = [
      ["an ordered compare", "if (view.getUint8(i) < byte) return (i - from) | 0;"],
      ["another answer", "if (view.getUint8(i) === byte) return i;"],
      [
        "a second statement",
        "if (view.getUint8(i) === byte) return (i - from) | 0;\n    byte = 1;",
      ],
      ["an else arm", "if (view.getUint8(i) === byte) return (i - from) | 0;\n    else continue;"],
    ];
    for (const [why, body] of shapes) {
      const text = `function searchDv(view: DataView, from: Int32, to: Int32, byte: Int32): Int32 {
  for (let i: Int32 = from; i < to; i = (i + 1) | 0) {
    ${body}
  }
  return -1;
}`;
      const shapeSource = `import type { Int32 } from "@scriptc/types";
${text}
console.log(searchDv(new DataView(new ArrayBuffer(16)), 0, 4, 0));
`;
      const entry = join(dir, "main.ts");
      await writeFile(entry, shapeSource);
      const loop = text.slice(text.indexOf("for ("), text.lastIndexOf("  return -1;") - 1);
      const facts = literalFacts([
        {
          path: entry,
          text: shapeSource,
          functions: [
            {
              name: "searchDv",
              span: spanOf(shapeSource, text),
              byteSearches: [
                {
                  span: spanOf(shapeSource, loop),
                  kind: "dataViewGet",
                  receiver: "view",
                  base: "from",
                  end: "to",
                  needle: "byte",
                  width: 16,
                  tail: "selector",
                },
              ],
            },
          ],
        },
      ]);
      const outPath = join(dir, "main.ll");
      const built = await compile(entry, { outDir: dir, outPath, outputKind: "llvm", facts });
      if (!built.ok)
        throw new Error(`${why}: ${built.diagnostics.map((d) => d.message).join("\n")}`);
      expect(fnBody(await readFile(outPath, "utf8"), "searchDv"), why).not.toContain(
        "bsearch.wide",
      );
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
//#endregion byte-searches
