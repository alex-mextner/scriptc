import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";

/** x86-64 microarchitecture levels (`--target-cpu` / `--cpu`). */
export type X86TargetCpu = "x86-64-v2" | "x86-64-v3" | "x86-64-v4";

/** Supported ARM64 CPU names (`--cpu` / `--target-cpu`). */
export type Arm64TargetCpu =
  | "apple-m1"
  | "apple-m2"
  | "apple-m3"
  | "apple-m4"
  | "apple-m5"
  | "apple-a14"
  | "apple-a15"
  | "apple-a16"
  | "apple-a17"
  | "apple-a18"
  | "neoverse-n1"
  | "neoverse-n2"
  | "neoverse-v1"
  | "neoverse-v2"
  | "cortex-a76"
  | "cortex-a78"
  | "cortex-x1"
  | "cortex-x2"
  | "cortex-x3"
  | "cortex-x4";

/** The WebAssembly instruction sets a wasm32-wasi build may require: `simd128`
 * is the fixed-width 128-bit SIMD proposal, which every current engine
 * implements. */
export type WasmTargetCpu = "simd128";

/** The target CPU microarchitecture an executable may require (`--target-cpu`
 * or `--cpu`). `baseline` is the portable default every release build targets;
 * x86-64 builds accept `x86-64-v2`..`x86-64-v4`, ARM64 builds accept
 * concrete LLVM ARM64 CPU names such as `apple-m1`..`apple-m5` or
 * `neoverse-v2`, and wasm32-wasi builds accept `simd128`. */
export type TargetCpu = "baseline" | X86TargetCpu | Arm64TargetCpu | WasmTargetCpu;

const WASM_TARGET_CPUS: readonly WasmTargetCpu[] = ["simd128"];

const X86_TARGET_CPUS: readonly X86TargetCpu[] = ["x86-64-v2", "x86-64-v3", "x86-64-v4"];

const ARM64_TARGET_CPUS: readonly Arm64TargetCpu[] = [
  "apple-m1",
  "apple-m2",
  "apple-m3",
  "apple-m4",
  "apple-m5",
  "apple-a14",
  "apple-a15",
  "apple-a16",
  "apple-a17",
  "apple-a18",
  "neoverse-n1",
  "neoverse-n2",
  "neoverse-v1",
  "neoverse-v2",
  "cortex-a76",
  "cortex-a78",
  "cortex-x1",
  "cortex-x2",
  "cortex-x3",
  "cortex-x4",
];

/** The values `--target-cpu` / `--cpu` accept: `baseline`, an x86-64 level, an
 * ARM64 CPU name, a WebAssembly instruction set, or `native` for the build
 * host's CPU. */
export const TARGET_CPU_OPTIONS: readonly string[] = [
  "baseline",
  ...X86_TARGET_CPUS,
  ...ARM64_TARGET_CPUS,
  ...WASM_TARGET_CPUS,
  "native",
];

export function isX86TargetCpu(value: string): value is X86TargetCpu {
  return (X86_TARGET_CPUS as readonly string[]).includes(value);
}

export function isArm64TargetCpu(value: string): value is Arm64TargetCpu {
  return (ARM64_TARGET_CPUS as readonly string[]).includes(value);
}

export function isWasmTargetCpu(value: string): value is WasmTargetCpu {
  return (WASM_TARGET_CPUS as readonly string[]).includes(value);
}

export function isTargetCpuOption(value: unknown): value is TargetCpu | "native" {
  return typeof value === "string" && TARGET_CPU_OPTIONS.includes(value);
}

/** The CPU features each level adds to the one below it, as Linux names
 * them in /proc/cpuinfo (`pni` is SSE3, `abm` includes LZCNT). */
const LEVEL_FLAGS: readonly [X86TargetCpu, readonly string[]][] = [
  ["x86-64-v2", ["cx16", "lahf_lm", "popcnt", "pni", "sse4_1", "sse4_2", "ssse3"]],
  ["x86-64-v3", ["avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "abm", "movbe", "xsave"]],
  ["x86-64-v4", ["avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"]],
];

/** The macOS `machdep.cpu` spellings of the same features. */
const DARWIN_FLAGS: Readonly<Record<string, string>> = {
  cx16: "CX16",
  lahf_lm: "LAHF",
  popcnt: "POPCNT",
  pni: "SSE3",
  sse4_1: "SSE4.1",
  sse4_2: "SSE4.2",
  ssse3: "SSSE3",
  avx: "AVX1.0",
  avx2: "AVX2",
  bmi1: "BMI1",
  bmi2: "BMI2",
  f16c: "F16C",
  fma: "FMA",
  abm: "LZCNT",
  movbe: "MOVBE",
  xsave: "XSAVE",
  avx512f: "AVX512F",
  avx512bw: "AVX512BW",
  avx512cd: "AVX512CD",
  avx512dq: "AVX512DQ",
  avx512vl: "AVX512VL",
};

/** Linux ARM64 MIDR part numbers mapped to LLVM CPU names. */
const LINUX_ARM64_PARTS: Readonly<Record<string, Arm64TargetCpu>> = {
  "0xd0b": "cortex-a76",
  "0xd0c": "neoverse-n1",
  "0xd40": "neoverse-v1",
  "0xd41": "cortex-a78",
  "0xd44": "cortex-x1",
  "0xd48": "cortex-x2",
  "0xd49": "neoverse-n2",
  "0xd4e": "cortex-x3",
  "0xd4f": "neoverse-v2",
  "0xd82": "cortex-x4",
};

/** Maps a macOS `machdep.cpu.brand_string` (e.g. `"Apple M5 Max"`) to the
 * matching LLVM ARM64 target CPU, or null when unrecognized. */
export function darwinArm64Cpu(brandString: string): Arm64TargetCpu | null {
  const m = /\bApple\s+M(\d+)\b/i.exec(brandString);
  if (m) {
    const gen = Number(m[1]);
    if (gen >= 5) return "apple-m5";
    if (gen === 4) return "apple-m4";
    if (gen === 3) return "apple-m3";
    if (gen === 2) return "apple-m2";
    if (gen === 1) return "apple-m1";
  }
  const a = /\bApple\s+A(\d+)\b/i.exec(brandString);
  if (a) {
    const gen = Number(a[1]);
    if (gen >= 18) return "apple-a18";
    if (gen === 17) return "apple-a17";
    if (gen === 16) return "apple-a16";
    if (gen === 15) return "apple-a15";
    if (gen === 14) return "apple-a14";
  }
  return null;
}

/** Maps Linux `/proc/cpuinfo` `CPU part` to an LLVM ARM64 target CPU, or null. */
export function linuxArm64Cpu(cpuinfo: string): Arm64TargetCpu | null {
  const match = /^CPU part\s*:\s*(0x[0-9a-f]+)/im.exec(cpuinfo);
  if (!match) return null;
  return LINUX_ARM64_PARTS[match[1]!.toLowerCase()] ?? null;
}

/** The highest level whose features (and every lower level's) are all in
 * `has`. */
export function x86Level(has: (flag: string) => boolean): "baseline" | X86TargetCpu {
  let level: "baseline" | X86TargetCpu = "baseline";
  for (const [next, flags] of LEVEL_FLAGS) {
    if (!flags.every(has)) break;
    level = next;
  }
  return level;
}

/** The concrete target CPU the build host supports, or null when the host
 * platform/architecture cannot be detected. */
export function hostTargetCpu(
  platform: string = process.platform,
  arch: string = process.arch,
): TargetCpu | null {
  try {
    if (arch === "x64") {
      if (platform === "linux") {
        const info = readFileSync("/proc/cpuinfo", "utf8");
        const line = /^flags\s*:(.*)$/m.exec(info);
        if (!line) return null;
        const flags = new Set(line[1]!.trim().split(/\s+/));
        return x86Level((flag) => flags.has(flag));
      }
      if (platform === "darwin") {
        const text = execFileSync(
          "sysctl",
          ["-n", "machdep.cpu.features", "machdep.cpu.leaf7_features", "machdep.cpu.extfeatures"],
          { encoding: "utf8" },
        );
        const flags = new Set(text.trim().split(/\s+/));
        return x86Level((flag) => flags.has(DARWIN_FLAGS[flag]!));
      }
      return null;
    }
    if (arch === "arm64") {
      if (platform === "darwin") {
        const brand = execFileSync("sysctl", ["-n", "machdep.cpu.brand_string"], {
          encoding: "utf8",
        });
        return darwinArm64Cpu(brand.trim()) ?? "baseline";
      }
      if (platform === "linux") {
        const info = readFileSync("/proc/cpuinfo", "utf8");
        return linuxArm64Cpu(info) ?? "baseline";
      }
      return null;
    }
  } catch {
    return null;
  }
  return null;
}

/** Cache-key parts for a target CPU; empty for the baseline so existing
 * keys are unchanged. */
export function targetCpuKeyParts(cpu: TargetCpu | undefined): string[] {
  return cpu === undefined || cpu === "baseline" ? [] : [`target-cpu-${cpu}`];
}

/** The function attribute that makes LLVM generate code for the CPU, or
 * "" for the baseline. A WebAssembly instruction set is a feature of the
 * generic CPU: LLVM unites the features of a module's functions and records
 * them in the object's target features section, which the linker reads. */
export function targetCpuAttribute(cpu: TargetCpu | undefined): string {
  if (cpu === undefined || cpu === "baseline") return "";
  return isWasmTargetCpu(cpu) ? ` "target-features"="+${cpu}"` : ` "target-cpu"="${cpu}"`;
}

/** The options field for a CPU: omitted for the baseline. */
export function targetCpuField(cpu: TargetCpu | undefined): { targetCpu?: TargetCpu } {
  return cpu === undefined || cpu === "baseline" ? {} : { targetCpu: cpu };
}

/** Cache-key parts for a dispatching build: the tiers it carries. */
export function cpuDispatchKeyParts(cpuDispatch: boolean | undefined): string[] {
  return cpuDispatch === true ? ["cpu-dispatch-x86-64-v3"] : [];
}

/** The error for a target CPU incompatible with the build target, or null. */
export function targetCpuTargetRefusal(
  cpu: TargetCpu | undefined,
  platform: string,
  architecture: string,
): string | null {
  if (cpu === undefined || cpu === "baseline") return null;
  if (isX86TargetCpu(cpu)) {
    if (architecture !== "x64" || platform === "wasi" || platform === "wasm32")
      return `--target-cpu=${cpu} requires an x86-64 target`;
    return null;
  }
  if (isArm64TargetCpu(cpu)) {
    if (architecture !== "arm64" || platform === "wasi" || platform === "wasm32")
      return `--target-cpu=${cpu} requires an arm64 target`;
    return null;
  }
  if (isWasmTargetCpu(cpu)) {
    if (platform !== "wasi" && platform !== "wasm32")
      return `--target-cpu=${cpu} requires a wasm32-wasi target`;
    return null;
  }
  return `unknown target CPU "${cpu}"`;
}
