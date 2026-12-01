import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { promisify } from "node:util";
import { describe, expect, test } from "vitest";
import { compile, deserializeModule } from "../src/index.js";
import { runCli } from "../src/cli/command.js";
import type { CliHost } from "../src/cli/host.js";
import {
  analyzeCached,
  compileLibrary,
  mergeProfiles,
  resolveProvenanceSources,
  sourceTargetPlatform,
  typePatches,
  warmNativeCaches,
} from "../src/index.js";

const execFileAsync = promisify(execFile);
const EXPERIMENTAL_PKG = resolve(import.meta.dirname, "../../experimental");

async function linkExperimental(dir: string): Promise<void> {
  const scopeDir = join(dir, "node_modules", "@scriptc");
  await mkdir(scopeDir, { recursive: true });
  await symlink(EXPERIMENTAL_PKG, join(scopeDir, "experimental"), "dir");
}

/** Generate a 64 KiB byte-array literal `[0, 1, ..., 255, 0, ...]`. */
function make64KiBArrayLiteral(): string {
  const parts: string[] = new Array<string>(65536);
  for (let i = 0; i < 65536; i++) {
    parts[i] = String((i * 37 + 13) & 0xff);
  }
  return `[${parts.join(",")}]`;
}

const CLI_HOST: CliHost = {
  version: () => "test",
  compile,
  compileLibrary,
  analyze: analyzeCached,
  mergeProfiles,
  warmNativeCaches,
  typePatches,
  resolveProvenanceSources,
  sourceTargetPlatform,
  loadFacts: async () => ({ identity: new Uint8Array(), module: () => undefined }),
};

/** Total payload bytes in all WebAssembly Data sections (section id 11). */
function wasmDataSectionBytes(bytes: Uint8Array): number {
  let pos = 8; // skip \0asm + version
  const readU32 = (): number => {
    let result = 0;
    let shift = 0;
    for (;;) {
      const b = bytes[pos++]!;
      result |= (b & 0x7f) << shift;
      if ((b & 0x80) === 0) return result >>> 0;
      shift += 7;
    }
  };
  let total = 0;
  while (pos < bytes.length) {
    const id = bytes[pos++]!;
    const size = readU32();
    if (id === 11) total += size;
    pos += size;
  }
  return total;
}

describe("compile-time constant folding, --define, and dead-branch/dead-import pruning", () => {
  test("64 KiB constant tables in dead branches emit 0 bytes into freestanding wasm32", async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-dce-64k-wasm-"));
    try {
      await linkExperimental(dir);
      const big64k = make64KiBArrayLiteral();
      const entry = join(dir, "main.ts");
      const outWasm = join(dir, "main.wasm");

      await writeFile(
        entry,
        `import { pointerSize } from "@scriptc/experimental";

export function lookup(i: number): number {
  return ((i | 0) + pointerSize()) | 0;
}

export function tag(): number {
  return 100;
}
`,
      );
      const baseRes = await compile(entry, {
        outDir: dir,
        outPath: outWasm,
        outputKind: "wasm",
        target: "wasm32",
        keepExports: true,
        strip: true,
      });
      expect(baseRes.ok, baseRes.ok ? "" : JSON.stringify(baseRes.diagnostics)).toBe(true);
      const baseBytes = await readFile(outWasm);

      await writeFile(
        entry,
        `import { pointerSize } from "@scriptc/experimental";

const TOP_LEVEL_DEAD_64K = new Uint8Array(${big64k});

const TERNARY_TABLE =
  process.arch === "wasm32" ? new Uint8Array([1, 2, 3, 4]) : new Uint8Array(${big64k});

export function lookup(i: number): number {
  if (process.arch === "wasm32") {
    return ((i | 0) + pointerSize()) | 0;
  } else {
    const inlineDead64k = new Uint8Array(${big64k});
    return (inlineDead64k[i & 0xffff]! + TOP_LEVEL_DEAD_64K[i & 0xffff]!) | 0;
  }
}

export function tag(): number {
  const deadAnd = process.arch !== "wasm32" && new Uint8Array(${big64k})[0]! > 0;
  const deadOr = pointerSize() === 4 || new Uint8Array(${big64k})[1]! > 0;
  if (deadAnd || !deadOr) {
    return TERNARY_TABLE[0]!;
  }
  return 100;
}
`,
      );
      const deadRes = await compile(entry, {
        outDir: dir,
        outPath: outWasm,
        outputKind: "wasm",
        target: "wasm32",
        keepExports: true,
        strip: true,
      });
      expect(deadRes.ok, deadRes.ok ? "" : JSON.stringify(deadRes.diagnostics)).toBe(true);
      const deadBytes = await readFile(outWasm);

      // The 4x 64 KiB (256 KiB total) dead tables must contribute 0 bytes to the .wasm
      // and 0 bytes to its WebAssembly Data section!
      expect(wasmDataSectionBytes(deadBytes)).toBe(wasmDataSectionBytes(baseBytes));
      expect(deadBytes.byteLength).toBe(baseBytes.byteLength);

      const mod = await WebAssembly.compile(deadBytes);
      expect(WebAssembly.Module.imports(mod)).toEqual([]);
      const instance = await WebAssembly.instantiate(mod, {});
      const exports = instance.exports as {
        lookup: (i: number) => number;
        tag: () => number;
      };
      expect(exports.lookup(10)).toBe(14);
      expect(exports.tag()).toBe(100);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }, 120_000);

  test("target-specific --ffi and Node imports in dead branches are eliminated on the other target", async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-dce-ffi-"));
    try {
      const entry = join(dir, "dual-target.ts");
      await writeFile(
        entry,
        `import { readFileSync } from "node:fs";

declare function wasmHostDouble(x: number): number;
declare function nativeOnlySym(x: number): number;

export function compute(x: number): number {
  if (process.arch === "wasm32") {
    return wasmHostDouble(x);
  } else {
    if (process.platform === "impossible-os") {
      return readFileSync("/nonexistent", "utf8").length + nativeOnlySym(x);
    }
    return ((x | 0) * 3) | 0;
  }
}

if (process.arch !== "wasm32") {
  console.log(compute(7));
}
`,
      );

      // 1. Shared FFI manifest declaring BOTH wasmHostDouble and nativeOnlySym.
      const sharedFfi = join(dir, "shared-ffi.json");
      await writeFile(
        sharedFfi,
        JSON.stringify({
          ffi_format: 8,
          functions: [
            {
              name: "wasmHostDouble",
              symbol: "wasm_host_double",
              wasm_module: "host",
              params: ["i32"],
              returns: "i32",
            },
            {
              name: "nativeOnlySym",
              symbol: "native_only_sym",
              wasm_module: "host",
              params: ["i32"],
              returns: "i32",
            },
          ],
        }),
      );

      // Build freestanding wasm32 with the shared manifest: nativeOnlySym and node:fs
      // sit in dead branches and MUST NOT appear in the wasm imports!
      const outWasm = join(dir, "dual.wasm");
      const wasmRes = await compile(entry, {
        outDir: dir,
        outPath: outWasm,
        outputKind: "wasm",
        target: "wasm32",
        keepExports: true,
        ffiProfilePath: sharedFfi,
      });
      expect(wasmRes.ok, wasmRes.ok ? "" : JSON.stringify(wasmRes.diagnostics)).toBe(true);

      const wasmBytes = await readFile(outWasm);
      const wasmMod = await WebAssembly.compile(wasmBytes);
      const imports = WebAssembly.Module.imports(wasmMod);
      expect(imports).toEqual([{ module: "host", name: "wasm_host_double", kind: "function" }]);

      const wasmInst = await WebAssembly.instantiate(wasmMod, {
        host: { wasm_host_double: (v: number) => (v * 2) | 0 },
      });
      const wasmExports = wasmInst.exports as { compute: (x: number) => number };
      expect(wasmExports.compute(21)).toBe(42);

      // 1b. WASM-only FFI manifest (declares ONLY wasmHostDouble; nativeOnlySym is NOT listed).
      const wasmOnlyFfi = join(dir, "wasm-only-ffi.json");
      await writeFile(
        wasmOnlyFfi,
        JSON.stringify({
          ffi_format: 8,
          functions: [
            {
              name: "wasmHostDouble",
              symbol: "wasm_host_double",
              wasm_module: "host",
              params: ["i32"],
              returns: "i32",
            },
          ],
        }),
      );
      const outWasmOnly = join(dir, "dual-wasm-only.wasm");
      const wasmOnlyRes = await compile(entry, {
        outDir: dir,
        outPath: outWasmOnly,
        outputKind: "wasm",
        target: "wasm32",
        keepExports: true,
        ffiProfilePath: wasmOnlyFfi,
      });
      expect(wasmOnlyRes.ok, wasmOnlyRes.ok ? "" : JSON.stringify(wasmOnlyRes.diagnostics)).toBe(
        true,
      );
      const wasmOnlyMod = await WebAssembly.compile(await readFile(outWasmOnly));
      expect(WebAssembly.Module.imports(wasmOnlyMod)).toEqual([
        { module: "host", name: "wasm_host_double", kind: "function" },
      ]);

      // 2. Build the EXACT SAME source on native with NO --ffi manifest at all!
      // wasmHostDouble and nativeOnlySym are both in dead branches on native.
      const outExe = join(dir, "dual-native");
      const nativeRes = await compile(entry, {
        outDir: dir,
        outPath: outExe,
        outputKind: "exe",
      });
      expect(nativeRes.ok, nativeRes.ok ? "" : JSON.stringify(nativeRes.diagnostics)).toBe(true);
      const { stdout } = await execFileAsync(outExe, []);
      expect(stdout.trim()).toBe("21");
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }, 120_000);

  test("process.arch, process.platform, pointerSize(), and defines fold to IR literals", async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-dce-ir-"));
    try {
      await linkExperimental(dir);
      const entry = join(dir, "fold.ts");
      await writeFile(
        entry,
        `import { pointerSize } from "@scriptc/experimental";

declare const FEATURE: boolean;
declare const LIMIT: number;
declare const MODE: string;

const IS_WASM = process.arch === "wasm32";
const IS_PTR4 = pointerSize() === 4;

export function pick(): number {
  if (IS_WASM && IS_PTR4) {
    return FEATURE && MODE === "fast" ? LIMIT + 1 : 0;
  }
  return FEATURE && LIMIT >= 10 && MODE === "fast" ? LIMIT * 2 : -1;
}

export function shadowed(FEATURE: boolean): number {
  return FEATURE ? 11 : 22;
}

export function typeCheck(): boolean {
  return typeof FEATURE === "boolean" && typeof LIMIT === "number" && typeof MODE === "string";
}
`,
      );

      // IR check for wasm32 target with CompileOptions.defines
      const wasmIrPath = join(dir, "fold-wasm.ir.json");
      const wasmIrRes = await compile(entry, {
        outDir: dir,
        outPath: wasmIrPath,
        outputKind: "ir",
        target: "wasm32",
        keepExports: true,
        defines: { FEATURE: true, LIMIT: 41, MODE: "fast" },
      });
      expect(wasmIrRes.ok, wasmIrRes.ok ? "" : JSON.stringify(wasmIrRes.diagnostics)).toBe(true);
      const wasmIr = deserializeModule(await readFile(wasmIrPath, "utf8"));
      const wasmText = JSON.stringify(wasmIr.functions);
      expect(wasmText).not.toContain(`"fn":"process.arch"`);
      expect(wasmText).not.toContain(`"fn":"process.platform"`);
      expect(wasmText).not.toContain(`"experimental.pointerSize"`);

      const pickFn = wasmIr.functions.find((f) => f.name === "pick" || f.name.endsWith(".pick"));
      expect(pickFn).toBeDefined();
      // On wasm32 with FEATURE=true, MODE="fast", LIMIT=41: only `LIMIT + 1` branch survives!
      const pickJson = JSON.stringify(pickFn!.body);
      expect(pickJson).toContain(`"value":41`);
      expect(pickJson).not.toContain(`"value":-1`);
      expect(pickJson).not.toContain(`"op":"*"`);

      // Shadowed parameter must NOT be overwritten by `--define FEATURE=true`
      const shadowedFn = wasmIr.functions.find(
        (f) => f.name === "shadowed" || f.name.endsWith(".shadowed"),
      );
      expect(shadowedFn).toBeDefined();
      const shadowedJson = JSON.stringify(shadowedFn!.body);
      expect(shadowedJson).toContain(`"value":11`);
      expect(shadowedJson).toContain(`"value":22`);

      // Incompatible define type is cleanly refused with SC1090
      const badRes = await compile(entry, {
        outDir: dir,
        outPath: join(dir, "bad.ir.json"),
        outputKind: "ir",
        target: "wasm32",
        keepExports: true,
        defines: { FEATURE: true, LIMIT: "not-a-number", MODE: "fast" },
      });
      expect(badRes.ok).toBe(false);
      if (!badRes.ok) {
        expect(badRes.diagnostics.some((d) => d.code === "SC1090")).toBe(true);
      }
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }, 120_000);

  test("--define FEATURE=true/false specializes freestanding wasm32 and native ASan/UBSan + RC audit builds", async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-dce-define-run-"));
    try {
      await linkExperimental(dir);
      const entry = join(dir, "feature.ts");
      await writeFile(
        entry,
        `import { pointerSize } from "@scriptc/experimental";

declare const FEATURE: boolean;
declare const SCALE: number;
declare const LABEL: string;

export function run(x: number): number {
  if (FEATURE) {
    return ((x | 0) * SCALE + pointerSize() + LABEL.length) | 0;
  } else {
    return ((x | 0) + pointerSize()) | 0;
  }
}

if (process.arch !== "wasm32") {
  console.log(
    JSON.stringify({
      arch: process.arch,
      platform: process.platform,
      ptr: pointerSize(),
      val: run(5),
      feature: FEATURE,
      label: LABEL,
    }),
  );
}
`,
      );

      // 1. CLI --define on freestanding wasm32: FEATURE=true vs FEATURE=false
      const wasmTrue = join(dir, "feat-true.wasm");
      const codeTrue = await runCli(
        [
          "build",
          entry,
          "--target=wasm32",
          "--emit=wasm",
          "-o",
          wasmTrue,
          "--define",
          "FEATURE=true",
          "--define",
          "SCALE=10",
          "--define",
          'LABEL="abc"',
        ],
        CLI_HOST,
      );
      expect(codeTrue).toBe(0);

      const wasmFalse = join(dir, "feat-false.wasm");
      const codeFalse = await runCli(
        [
          "build",
          entry,
          "--target=wasm32",
          "--emit=wasm",
          "-o",
          wasmFalse,
          "--define",
          "FEATURE=false",
          "--define",
          "SCALE=10",
          "--define",
          'LABEL="abc"',
        ],
        CLI_HOST,
      );
      expect(codeFalse).toBe(0);

      const instTrue = await WebAssembly.instantiate(await readFile(wasmTrue), {});
      const instFalse = await WebAssembly.instantiate(await readFile(wasmFalse), {});
      // FEATURE=true: 5 * 10 + 4 + 3 = 57
      expect((instTrue.instance.exports as { run: (x: number) => number }).run(5)).toBe(57);
      // FEATURE=false: 5 + 4 = 9
      expect((instFalse.instance.exports as { run: (x: number) => number }).run(5)).toBe(9);

      // 2. Native sanitized build (ASan/UBSan) + SCR_RC_AUDIT=1
      const nativeBin = join(dir, "feature-san");
      const sanRes = await compile(entry, {
        outDir: dir,
        outPath: nativeBin,
        outputKind: "exe",
        sanitize: true,
        defines: { FEATURE: true, SCALE: 10, LABEL: "abc" },
      });
      expect(sanRes.ok, sanRes.ok ? "" : JSON.stringify(sanRes.diagnostics)).toBe(true);

      const { stdout, stderr } = await execFileAsync(nativeBin, [], {
        env: { ...process.env, SCR_RC_AUDIT: "1" },
      });
      expect(stderr).toBe("");
      expect(JSON.parse(stdout)).toEqual({
        arch: process.arch,
        platform: process.platform,
        ptr: 8,
        val: 5 * 10 + 8 + 3,
        feature: true,
        label: "abc",
      });
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }, 180_000);
});
