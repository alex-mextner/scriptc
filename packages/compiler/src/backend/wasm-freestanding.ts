/** Freestanding WebAssembly (wasm32-unknown-unknown) runtime archive builder
 * and wasm-ld linker.
 *
 * Compiles the freestanding runtime C units into a cached static archive
 * (`libscriptc_wasm32.a`) using `zig cc -target wasm32-freestanding` + `zig ar`,
 * and links program objects with `wasm-ld --no-entry --gc-sections` so unused
 * runtime functions and tables are stripped and ZERO WASI imports are emitted.
 */
import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { access, mkdir, mkdtemp, rename, rm } from "node:fs/promises";
import { availableParallelism, tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { promisify } from "node:util";
import { buildCacheRoot, prepareBuildCacheRoot, privateSiblingPath } from "./build-cache.js";
import { NativeCodegenError } from "./native-codegen-core.js";
import { subprocessFailureDetail } from "./native/process.js";
import { runtimeFingerprint, runtimeSrcDir } from "./native/runtime-inputs.js";
import type { NativeOptimization } from "./optimization.js";
import type { TargetCpu } from "./target-cpu.js";

const execFileAsync = promisify(execFile);

/** The freestanding wasm32 runtime units archived into `libscriptc_wasm32.a`.
 * Every unit compiles under `-target wasm32-freestanding` with zero WASI
 * dependencies. Archiving lets `wasm-ld --gc-sections` pull only the members
 * that satisfy symbols actually reached by the program object. */
export const FREESTANDING_WASM_RUNTIME_SOURCES = [
  "scr_wasm_freestanding.c",
  "scr_context.c",
  "scr_shared.c",
  "scr_number.c",
  "scr_bigint.c",
  "scr_string.c",
  "scr_grapheme.c",
  "scr_array.c",
  "scr_bytes.c",
  "scr_map.c",
  "scr_closure.c",
  "scr_ffi.c",
  "scr_object.c",
  "scr_union.c",
  "scr_exception.c",
  "scr_unwind.c",
  "scr_error.c",
  "scr_hash.c",
  "scr_path.c",
  "scr_url.c",
  "scr_url_params.c",
  "scr_json.c",
  "scr_cycle.c",
  "scr_publish.c",
  "scr_region.c",
  "scr_arena.c",
  "scr_itable.c",
  "scr_slots.c",
  "scr_parallel.c",
  "scr_alloc.c",
  "scr_cipher_info.c",
  "scr_ieee754.c",
  "scr_library.c",
  "scr_assert.c",
  "scr_symbol.c",
  "scr_bigint_assert.c",
  "scr_dyn_invoke.c",
  "scr_bytes_dyn.c",
  "scr_js_value.c",
  "scr_js_object.c",
  "scr_js_buffers.c",
  "scr_copying.c",
  "scr_decl_adopt.c",
  "scr_dyn_class_test.c",
  "scr_record_source_get.c",
  "scr_arr_join_str.c",
  "scr_events_emitter.c",
  "scr_dyn_handle.c",
] as const;

let zigVersionMemo: Promise<string> | undefined;

async function zigVersion(): Promise<string> {
  zigVersionMemo ??= execFileAsync("zig", ["version"], { encoding: "utf8" }).then(
    ({ stdout }) => stdout.trim(),
    (err: unknown) => {
      zigVersionMemo = undefined;
      throw new NativeCodegenError(
        "SC3003",
        `freestanding wasm32 builds require zig (for wasm32-freestanding C compilation and wasm-ld): ${subprocessFailureDetail(err)}`,
        "missing_zig",
      );
    },
  );
  return zigVersionMemo;
}

export interface FreestandingWasmArchiveOptions {
  optimization: NativeOptimization;
  targetCpu?: TargetCpu;
  jsObjectModel?: boolean;
}

/** Builds (or reuses from the persistent build cache) the freestanding wasm32
 * runtime support archive `libscriptc_wasm32.a`. */
export async function ensureFreestandingWasmArchive(
  options: FreestandingWasmArchiveOptions,
): Promise<{ archivePath: string; cleanupDir: string | null }> {
  const rtDir = runtimeSrcDir();
  const [rtHash, zver, cacheRoot] = await Promise.all([
    runtimeFingerprint(rtDir),
    zigVersion(),
    prepareBuildCacheRoot(buildCacheRoot()),
  ]);
  const optFlag = options.optimization === "dev" ? "-O0" : "-O2";
  const simd = options.targetCpu === "simd128";
  const jsObj = options.jsObjectModel === true;
  const key = createHash("sha256")
    .update("wasm32-freestanding-archive-v1\0")
    .update(rtHash)
    .update("\0")
    .update(zver)
    .update("\0")
    .update(optFlag)
    .update("\0")
    .update(simd ? "simd128" : "baseline")
    .update("\0")
    .update(jsObj ? "jsobj" : "plain")
    .digest("hex");

  const cachedPath =
    cacheRoot !== null ? join(cacheRoot, "wasm32-freestanding-v1", `${key}.a`) : null;
  if (cachedPath !== null) {
    try {
      await access(cachedPath);
      return { archivePath: cachedPath, cleanupDir: null };
    } catch {
      // Cache miss: build below.
    }
  }

  const scratch = await mkdtemp(join(tmpdir(), "scriptc-wasm32-rt-"));
  const freestandingInc = join(rtDir, "freestanding");
  const cflags = [
    "-std=c11",
    "-target",
    "wasm32-freestanding",
    optFlag,
    "-ffunction-sections",
    "-fdata-sections",
    "-fno-math-errno",
    "-fno-strict-aliasing",
    "-Wno-deprecated-declarations",
    "-DSCR_LIB",
    "-DSCR_FREESTANDING",
    ...(simd ? ["-msimd128"] : []),
    ...(jsObj ? ["-DSCR_JS_OBJECT_MODEL"] : []),
    "-I",
    rtDir,
    "-isystem",
    freestandingInc,
  ];

  try {
    const compileOne = async (name: string): Promise<string> => {
      const src = join(rtDir, name);
      const out = join(scratch, `${basename(name, ".c")}.o`);
      try {
        await execFileAsync("zig", ["cc", ...cflags, "-c", src, "-o", out], {
          maxBuffer: 16 * 1024 * 1024,
        });
      } catch (err) {
        throw new NativeCodegenError(
          "SC3004",
          `zig cc failed compiling freestanding wasm32 runtime unit ${name}:\n${subprocessFailureDetail(err)}`,
          "runtime_compile_failed",
        );
      }
      return out;
    };

    const objects: string[] = [];
    const width = Math.min(8, availableParallelism());
    for (let i = 0; i < FREESTANDING_WASM_RUNTIME_SOURCES.length; i += width) {
      const batch = FREESTANDING_WASM_RUNTIME_SOURCES.slice(i, i + width);
      objects.push(...(await Promise.all(batch.map(compileOne))));
    }

    const localArchive = join(scratch, "libscriptc_wasm32.a");
    try {
      await execFileAsync("zig", ["ar", "rcs", localArchive, ...objects], {
        env: { ...process.env, ZERO_AR_DATE: "1" },
        maxBuffer: 16 * 1024 * 1024,
      });
    } catch (err) {
      throw new NativeCodegenError(
        "SC3004",
        `zig ar failed creating freestanding wasm32 runtime archive:\n${subprocessFailureDetail(err)}`,
        "runtime_archive_failed",
      );
    }

    if (cachedPath !== null) {
      await mkdir(dirname(cachedPath), { recursive: true });
      const stage = privateSiblingPath(cachedPath, "stage");
      await rename(localArchive, stage).catch(async () => {
        const { copyFile } = await import("node:fs/promises");
        await copyFile(localArchive, stage);
      });
      await rename(stage, cachedPath);
      await rm(scratch, { recursive: true, force: true });
      return { archivePath: cachedPath, cleanupDir: null };
    }
    return { archivePath: localArchive, cleanupDir: scratch };
  } catch (err) {
    await rm(scratch, { recursive: true, force: true });
    throw err;
  }
}

export interface LinkFreestandingWasmOptions {
  programObject: string;
  outPath: string;
  exports: readonly string[];
  exportInit?: string;
  importMemory?: boolean;
  maxMemory?: number;
  optimization: NativeOptimization;
  strip?: boolean;
  extraLibraries?: readonly string[];
  targetCpu?: TargetCpu;
  jsObjectModel?: boolean;
}

/** Links a freestanding wasm32 program object with the cached freestanding
 * runtime archive via `wasm-ld`. Emits a standalone `.wasm` binary with
 * zero WASI imports. */
export async function linkFreestandingWasm(options: LinkFreestandingWasmOptions): Promise<void> {
  const { archivePath, cleanupDir } = await ensureFreestandingWasmArchive({
    optimization: options.optimization,
    ...(options.targetCpu !== undefined ? { targetCpu: options.targetCpu } : {}),
    ...(options.jsObjectModel === true ? { jsObjectModel: true } : {}),
  });

  const exportNames = new Set<string>(options.exports);
  if (options.exportInit !== undefined) exportNames.add(options.exportInit);

  const customLinker = process.env["SCRIPTC_WASM_LD"];
  const linkerCmd = customLinker ? [customLinker] : ["zig", "wasm-ld"];

  await mkdir(dirname(options.outPath), { recursive: true });
  const stagePath = privateSiblingPath(options.outPath, "wasm-link");
  const args = [
    ...linkerCmd.slice(1),
    "--no-entry",
    "--gc-sections",
    "--stack-first",
    ...(options.optimization !== "dev" ? ["--strip-debug"] : []),
    ...(options.strip === true ? ["--strip-all"] : []),
    ...(options.importMemory === true ? ["--import-memory"] : []),
    ...(options.maxMemory !== undefined ? [`--max-memory=${options.maxMemory}`] : []),
    ...[...exportNames].sort().map((name) => `--export=${name}`),
    options.programObject,
    archivePath,
    ...(options.extraLibraries ?? []),
    "-o",
    stagePath,
  ];

  try {
    await execFileAsync(linkerCmd[0]!, args, { maxBuffer: 32 * 1024 * 1024 });
    await rename(stagePath, options.outPath);
  } catch (err) {
    await rm(stagePath, { force: true }).catch(() => undefined);
    throw new NativeCodegenError(
      "SC3004",
      `wasm-ld failed linking freestanding wasm32 module:\n${subprocessFailureDetail(err)}`,
      "wasm_link_failed",
    );
  } finally {
    if (cleanupDir !== null) await rm(cleanupDir, { recursive: true, force: true });
  }
}
