import { expect, test } from "vitest";
import {
  darwinArm64Cpu,
  hostTargetCpu,
  isTargetCpuOption,
  linuxArm64Cpu,
  targetCpuAttribute,
  targetCpuField,
  targetCpuKeyParts,
  targetCpuTargetRefusal,
  x86Level,
} from "./target-cpu.js";

const V2 = ["cx16", "lahf_lm", "popcnt", "pni", "sse4_1", "sse4_2", "ssse3"];
const V3 = ["avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "abm", "movbe", "xsave"];
const V4 = ["avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"];
const level = (flags: string[]) => x86Level((flag) => flags.includes(flag));

test("a host's level is the highest one whose features and lower levels' features it has", () => {
  expect(level([])).toBe("baseline");
  expect(level(V2)).toBe("x86-64-v2");
  expect(level([...V2, ...V3])).toBe("x86-64-v3");
  expect(level([...V2, ...V3, ...V4])).toBe("x86-64-v4");
  // AVX-512 without BMI2 is still v2.
  expect(level([...V2, ...V3.filter((f) => f !== "bmi2"), ...V4])).toBe("x86-64-v2");
  expect(level([...V3, ...V4])).toBe("baseline");
});

test("the baseline adds no key part, attribute or option field", () => {
  for (const cpu of [undefined, "baseline"] as const) {
    expect(targetCpuKeyParts(cpu)).toEqual([]);
    expect(targetCpuAttribute(cpu)).toBe("");
    expect(targetCpuField(cpu)).toEqual({});
    expect(targetCpuTargetRefusal(cpu, "linux", "arm64")).toBeNull();
  }
  expect(targetCpuKeyParts("x86-64-v3")).toEqual(["target-cpu-x86-64-v3"]);
  expect(targetCpuAttribute("x86-64-v4")).toBe(' "target-cpu"="x86-64-v4"');
  expect(targetCpuField("x86-64-v2")).toEqual({ targetCpu: "x86-64-v2" });
});

test("a level is refused for targets that are not x86-64", () => {
  expect(targetCpuTargetRefusal("x86-64-v3", "linux", "x64")).toBeNull();
  expect(targetCpuTargetRefusal("x86-64-v3", "darwin", "arm64")).toBe(
    "--target-cpu=x86-64-v3 requires an x86-64 target",
  );
  expect(targetCpuTargetRefusal("x86-64-v3", "wasi", "x64")).not.toBeNull();
});

test("the option accepts x86-64 levels, ARM64 CPUs, and native", () => {
  for (const value of [
    "baseline",
    "x86-64-v2",
    "x86-64-v3",
    "x86-64-v4",
    "apple-m1",
    "apple-m4",
    "apple-m5",
    "neoverse-v2",
    "native",
  ])
    expect(isTargetCpuOption(value)).toBe(true);
  for (const value of ["x86-64", "haswell", "", undefined])
    expect(isTargetCpuOption(value)).toBe(false);
});

test("ARM64 CPU names validate target architecture and host brand detection", () => {
  expect(darwinArm64Cpu("Apple M1")).toBe("apple-m1");
  expect(darwinArm64Cpu("Apple M2 Pro")).toBe("apple-m2");
  expect(darwinArm64Cpu("Apple M3 Max")).toBe("apple-m3");
  expect(darwinArm64Cpu("Apple M4 Ultra")).toBe("apple-m4");
  expect(darwinArm64Cpu("Apple M5 Max")).toBe("apple-m5");
  expect(darwinArm64Cpu("Intel Core i9")).toBeNull();

  expect(linuxArm64Cpu("CPU implementer : 0x41\nCPU part : 0xd4f\n")).toBe("neoverse-v2");
  expect(linuxArm64Cpu("CPU part : 0xd0c\n")).toBe("neoverse-n1");
  expect(linuxArm64Cpu("model name : unknown\n")).toBeNull();

  expect(targetCpuAttribute("apple-m5")).toBe(' "target-cpu"="apple-m5"');
  expect(targetCpuKeyParts("apple-m5")).toEqual(["target-cpu-apple-m5"]);
  expect(targetCpuTargetRefusal("apple-m5", "darwin", "arm64")).toBeNull();
  expect(targetCpuTargetRefusal("apple-m5", "linux", "x64")).toBe(
    "--target-cpu=apple-m5 requires an arm64 target",
  );
  expect(targetCpuTargetRefusal("apple-m5", "wasi", "arm64")).not.toBeNull();

  if (process.platform === "darwin" && process.arch === "arm64") {
    const detected = hostTargetCpu();
    expect(detected).not.toBeNull();
    expect(detected).toMatch(/^apple-m\d+$|^baseline$/);
  }
});

test("a wasm32-wasi build may require SIMD128, as a target feature of the generic CPU", () => {
  expect(isTargetCpuOption("simd128")).toBe(true);
  expect(targetCpuAttribute("simd128")).toBe(' "target-features"="+simd128"');
  expect(targetCpuKeyParts("simd128")).toEqual(["target-cpu-simd128"]);
  expect(targetCpuTargetRefusal("simd128", "wasi", "wasm32")).toBeNull();
  expect(targetCpuTargetRefusal("simd128", "darwin", "arm64")).toBe(
    "--target-cpu=simd128 requires a wasm32-wasi target",
  );
  expect(targetCpuTargetRefusal("x86-64-v3", "wasi", "wasm32")).not.toBeNull();
});
