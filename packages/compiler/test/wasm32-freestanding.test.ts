import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { promisify } from "node:util";
import { describe, expect, test } from "vitest";
import { emitLlvmModule } from "../src/backend/llvm/emitter.js";
import { runCli } from "../src/cli/command.js";
import type { CliHost } from "../src/cli/host.js";
import {
  analyzeCached,
  compile,
  compileLibrary,
  deserializeModule,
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

/** Parse the minimum and optional maximum linear memory page counts declared by
 * a .wasm binary's Memory section (id 5) or imported memory entry in the Import
 * section (id 2). */
function wasmMemoryLimits(bytes: Uint8Array): { min: number; max: number | null } | null {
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
  while (pos < bytes.length) {
    const id = bytes[pos++]!;
    const size = readU32();
    const end = pos + size;
    if (id === 2) {
      // Import section
      const count = readU32();
      for (let i = 0; i < count; i++) {
        const modLen = readU32();
        pos += modLen;
        const nameLen = readU32();
        pos += nameLen;
        const kind = bytes[pos++]!;
        if (kind === 0) {
          readU32(); // typeidx
        } else if (kind === 1) {
          pos++; // reftype
          const flags = bytes[pos++]!;
          readU32();
          if (flags & 1) readU32();
        } else if (kind === 2) {
          const flags = bytes[pos++]!;
          const min = readU32();
          const max = flags & 1 ? readU32() : null;
          return { min, max };
        } else if (kind === 3) {
          pos += 2; // valtype + mut
        }
      }
    } else if (id === 5) {
      // Memory section
      const count = readU32();
      if (count > 0) {
        const flags = bytes[pos++]!;
        const min = readU32();
        const max = flags & 1 ? readU32() : null;
        return { min, max };
      }
    }
    pos = end;
  }
  return null;
}

function wasmMemoryMinPages(bytes: Uint8Array): number | null {
  return wasmMemoryLimits(bytes)?.min ?? null;
}

describe("freestanding wasm32 compilation (--target=wasm32 --emit=wasm)", () => {
  test("emits standalone .wasm with 0 WASI imports, lazy auto-init, explicit --export-init, and compact static RSS", async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-wasm32-basic-"));
    try {
      const entry = join(dir, "basic.ts");
      const outWasm = join(dir, "basic.wasm");
      await writeFile(
        entry,
        `
const TABLE = new Uint32Array([10, 20, 30, 40]);
let counter = 100;

export function getTable(i: number): number {
  return TABLE[i | 0]!;
}

export function bump(delta: number): number {
  counter = (counter + delta) | 0;
  return counter;
}

export function add(a: number, b: number): number {
  return a + b;
}
`,
      );

      const res = await compile(entry, {
        target: "wasm32",
        outputKind: "wasm",
        outDir: dir,
        outPath: outWasm,
        exportInit: "init_module",
      });
      expect(res.ok, res.ok ? "" : res.diagnostics.map((d) => d.message).join("\n")).toBe(true);

      const wasmBytes = new Uint8Array(await readFile(outWasm));
      const mod = new WebAssembly.Module(wasmBytes);

      // Zero WASI or unexpected imports.
      const imports = WebAssembly.Module.imports(mod);
      expect(imports).toEqual([]);

      // Verify compact static data: scr_cyc_types 512 KiB bloat is gone!
      // With 64 KiB stack + tiny static data, minPages must be <= 2 (<= 128 KiB).
      const minPages = wasmMemoryMinPages(wasmBytes);
      expect(minPages).not.toBeNull();
      expect(minPages!).toBeLessThanOrEqual(2);

      // Instance 1: call exports immediately WITHOUT calling init_module (lazy once-guard).
      const inst1 = new WebAssembly.Instance(mod);
      const exp1 = inst1.exports as {
        getTable: (i: number) => number;
        bump: (d: number) => number;
        add: (a: number, b: number) => number;
        init_module: () => number;
      };
      expect(exp1.getTable(0)).toBe(10);
      expect(exp1.getTable(3)).toBe(40);
      expect(exp1.bump(5)).toBe(105);
      expect(exp1.bump(7)).toBe(112);
      expect(exp1.add(1.5, 2.25)).toBe(3.75);
      // Repeat init call is idempotent and does not reset state.
      expect(exp1.init_module()).toBe(0);
      expect(exp1.bump(1)).toBe(113);

      // Instance 2: call explicit init_module first, then exports.
      const inst2 = new WebAssembly.Instance(mod);
      const exp2 = inst2.exports as typeof exp1;
      expect(exp2.init_module()).toBe(0);
      expect(exp2.getTable(2)).toBe(30);
      expect(exp2.bump(10)).toBe(110);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }, 60_000);

  test("supports --wasm-import-memory (env.memory) and --ffi WASM host imports", async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-wasm32-ffi-"));
    try {
      const entry = join(dir, "host_ffi.ts");
      const ffiPath = join(dir, "ffi.json");
      const outWasm = join(dir, "host_ffi.wasm");

      await writeFile(
        ffiPath,
        JSON.stringify({
          ffi_format: 7,
          functions: [
            { name: "hostAdd", symbol: "host_add", params: ["i32", "i32"], returns: "i32" },
            {
              name: "hostScale",
              symbol: "host_scale",
              wasm_module: "custom",
              params: ["f64", "f64"],
              returns: "f64",
            },
            { name: "hostSumBytes", symbol: "host_sum_bytes", params: ["bytes"], returns: "i32" },
            {
              name: "hostStrLen",
              symbol: "host_str_len",
              params: ["string"],
              returns: "i32",
            },
          ],
          libraries: [],
          system_libraries: [],
        }),
      );

      await writeFile(
        entry,
        `
declare function hostAdd(a: number, b: number): number;
declare function hostScale(x: number, k: number): number;
declare function hostSumBytes(buf: Uint8Array): number;
declare function hostStrLen(s: string): number;

export function runHostCalls(x: number, y: number): number {
  const a = hostAdd(x, y);
  const b = hostScale(a, 2.5);
  const bytes = new Uint8Array([1, 2, 3, 4, 5]);
  const s = hostSumBytes(bytes);
  const n = hostStrLen("hello wasm");
  return b + s + n;
}
`,
      );

      const res = await compile(entry, {
        target: "wasm32",
        outputKind: "wasm",
        wasmImportMemory: true,
        ffiProfilePath: ffiPath,
        outDir: dir,
        outPath: outWasm,
      });
      expect(res.ok, res.ok ? "" : res.diagnostics.map((d) => d.message).join("\n")).toBe(true);

      const wasmBytes = new Uint8Array(await readFile(outWasm));
      const mod = new WebAssembly.Module(wasmBytes);
      const imports = WebAssembly.Module.imports(mod);

      // Zero WASI imports!
      expect(imports.filter((imp) => imp.module.includes("wasi"))).toEqual([]);
      expect(imports).toContainEqual({ module: "env", name: "memory", kind: "memory" });
      expect(imports).toContainEqual({ module: "env", name: "host_add", kind: "function" });
      expect(imports).toContainEqual({ module: "custom", name: "host_scale", kind: "function" });
      expect(imports).toContainEqual({
        module: "env",
        name: "host_sum_bytes",
        kind: "function",
      });
      expect(imports).toContainEqual({ module: "env", name: "host_str_len", kind: "function" });

      const memory = new WebAssembly.Memory({ initial: 16 });
      const inst = new WebAssembly.Instance(mod, {
        env: {
          memory,
          host_add: (a: number, b: number) => (a + b) | 0,
          host_sum_bytes: (ptr: number, len: number) => {
            const view = new Uint8Array(memory.buffer, ptr, len);
            let total = 0;
            for (let i = 0; i < len; i++) total += view[i]!;
            return total | 0;
          },
          host_str_len: (ptr: number, len: number) => {
            const text = new TextDecoder().decode(new Uint8Array(memory.buffer, ptr, len));
            return text === "hello wasm" ? len : -1;
          },
        },
        custom: {
          host_scale: (x: number, k: number) => x * k,
        },
      });

      const { runHostCalls } = inst.exports as { runHostCalls: (x: number, y: number) => number };
      // hostAdd(10, 4) = 14 -> hostScale(14, 2.5) = 35 -> + sum([1..5]=15) + len("hello wasm"=10) = 60
      expect(runHostCalls(10, 4)).toBe(60);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }, 60_000);

  test("zero-copy linear-memory and external-bytes views coexist with host-placed env.memory regions and memory.grow", async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-wasm32-mem-"));
    try {
      const entry = join(dir, "memview.ts");
      const outWasm = join(dir, "memview.wasm");
      await linkExperimental(dir);

      await writeFile(
        entry,
        `
import {
  pointerSize,
  wasmMemorySize,
  wasmMemoryGrow,
  wasmLinearMemoryView,
  externalBytesView,
  updateExternalBytesView,
} from "@scriptc/experimental";

export function getPtrSize(): number {
  return pointerSize();
}

export function getPages(): number {
  return wasmMemorySize();
}

export function mutateRegionViaLinearView(offset: number, len: number): number {
  const mem = wasmLinearMemoryView();
  const dv = new DataView(mem.buffer, offset, len);
  const before = dv.getUint32(0, true);
  // Write directly into host-visible linear memory (zero copy).
  dv.setUint32(4, before ^ 0x12345678, true);
  mem[offset + 8] = 0xab;
  mem[offset + 9] = 0xcd;
  return before;
}

export function mutateRegionViaExternalPtr(ptr: number, len: number): number {
  const view = externalBytesView(ptr, len);
  let sum = 0;
  for (let i = 0; i < len; i++) {
    sum += view[i]!;
    view[i] = (view[i]! + 1) & 0xff;
  }
  return sum;
}

export function growAndTouchNewPage(): number {
  const view = wasmLinearMemoryView();
  const prevPages = wasmMemoryGrow(2);
  if (prevPages < 0) return -1;
  const newPages = wasmMemorySize();
  updateExternalBytesView(view, 0, newPages * 65536);
  const newOffset = prevPages * 65536 + 16;
  view[newOffset] = 0x5a;
  view[newOffset + 1] = 0xa5;
  return newOffset;
}

export function allocateWhileHostRegionIntact(): number {
  // Allocate ~256 KiB of temporary buffers to force memory.grow inside malloc.
  let acc = 0;
  for (let i = 0; i < 64; i++) {
    const tmp = new Uint8Array(4096);
    tmp[0] = i & 0xff;
    tmp[4095] = (i * 3) & 0xff;
    acc += tmp[0]! + tmp[4095]!;
  }
  return acc;
}
`,
      );

      const res = await compile(entry, {
        target: "wasm32",
        outputKind: "wasm",
        wasmImportMemory: true,
        outDir: dir,
        outPath: outWasm,
      });
      expect(res.ok, res.ok ? "" : res.diagnostics.map((d) => d.message).join("\n")).toBe(true);

      const wasmBytes = new Uint8Array(await readFile(outWasm));
      const mod = new WebAssembly.Module(wasmBytes);
      expect(WebAssembly.Module.imports(mod)).toEqual([
        { module: "env", name: "memory", kind: "memory" },
      ]);

      // Host allocates 32 pages (2 MiB) and places a host-owned buffer at 1 MiB.
      const memory = new WebAssembly.Memory({ initial: 32 });
      const hostOffset = 1024 * 1024;
      const hostDv = new DataView(memory.buffer, hostOffset, 64);
      hostDv.setUint32(0, 0xdeadbeef, true);
      // Also place a sentinel pattern at hostOffset + 32 to verify allocator never collides.
      const sentinel = new Uint8Array(memory.buffer, hostOffset + 32, 16);
      for (let i = 0; i < 16; i++) sentinel[i] = 0xe0 + i;

      const inst = new WebAssembly.Instance(mod, { env: { memory } });
      const exp = inst.exports as {
        getPtrSize: () => number;
        getPages: () => number;
        mutateRegionViaLinearView: (off: number, len: number) => number;
        mutateRegionViaExternalPtr: (ptr: number, len: number) => number;
        growAndTouchNewPage: () => number;
        allocateWhileHostRegionIntact: () => number;
      };

      expect(exp.getPtrSize()).toBe(4);
      expect(exp.getPages()).toBe(32);

      // Zero-copy read + write via wasmLinearMemoryView() + DataView.
      const before = exp.mutateRegionViaLinearView(hostOffset, 16);
      expect(before >>> 0).toBe(0xdeadbeef);
      const dvAfter = new DataView(memory.buffer, hostOffset, 16);
      expect(dvAfter.getUint32(4, true) >>> 0).toBe((0xdeadbeef ^ 0x12345678) >>> 0);
      const u8After = new Uint8Array(memory.buffer, hostOffset, 16);
      expect(u8After[8]).toBe(0xab);
      expect(u8After[9]).toBe(0xcd);

      // Zero-copy read + write via externalBytesView(ptr, len).
      const ptrOffset = hostOffset + 16;
      const ptrRegion = new Uint8Array(memory.buffer, ptrOffset, 4);
      ptrRegion.set([10, 20, 30, 40]);
      expect(exp.mutateRegionViaExternalPtr(ptrOffset, 4)).toBe(100);
      expect([...new Uint8Array(memory.buffer, ptrOffset, 4)]).toEqual([11, 21, 31, 41]);

      // Allocator churn must NOT overwrite host-placed region at 1 MiB.
      expect(exp.allocateWhileHostRegionIntact()).toBeGreaterThan(0);
      const sentinelAfter = new Uint8Array(memory.buffer, hostOffset + 32, 16);
      for (let i = 0; i < 16; i++) expect(sentinelAfter[i]).toBe(0xe0 + i);

      // memory.grow + updateExternalBytesView refreshes view over newly grown pages.
      const newOffset = exp.growAndTouchNewPage();
      expect(newOffset).toBeGreaterThanOrEqual(32 * 65536);
      const grownView = new Uint8Array(memory.buffer);
      expect(grownView[newOffset]).toBe(0x5a);
      expect(grownView[newOffset + 1]).toBe(0xa5);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }, 60_000);

  test("freestanding runtime handles real malloc/realloc/free churn, qsort, strtod, fmod, math, and 128-bit BigInt ops", async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-wasm32-runtime-"));
    try {
      const entry = join(dir, "runtime_stress.ts");
      const outWasm = join(dir, "runtime_stress.wasm");
      await linkExperimental(dir);

      await writeFile(
        entry,
        `
import { wasmMemorySize } from "@scriptc/experimental";

export function allocatorChurn(iters: number): number {
  let acc = 0;
  for (let i = 0; i < iters; i++) {
    const n = 32 + ((i * 37) % 1024);
    const buf = new Uint8Array(n);
    buf[0] = i & 0xff;
    buf[n - 1] = (i * 7) & 0xff;
    acc = (acc + buf[0]! + buf[n - 1]!) | 0;
  }
  return acc;
}

export function pagesNow(): number {
  return wasmMemorySize();
}

export function testSortAndParse(): number {
  const arr = [42, 7, 19, -3, 100, 0, 5, 19, -50, 88, 12, 3, 99, 1, 2, 64, 33, 22, 11];
  arr.sort((a, b) => a - b);
  if (arr[0] !== -50 || arr[arr.length - 1] !== 100) return -1;
  const parsed = Number("3.5e1") + Number("-2.25");
  if (parsed !== 32.75) return -2;
  const rem = 10.5 % 3.0;
  if (rem !== 1.5) return -3;
  const p = Math.pow(2, 10);
  if (p !== 1024) return -4;
  return 1;
}

export function testBigInt128(): number {
  const a = 0x123456789abcdef0n;
  const b = 0xfedcba9876543210n;
  const prod = a * b;
  const q = prod / b;
  const r = prod % b;
  if (q !== a || r !== 0n) return -1;
  const shifted = (prod >> 37n) & 0xffffn;
  return Number(shifted);
}

class CycleNode {
  next: CycleNode | null = null;
  value: number;
  constructor(v: number) {
    this.value = v;
  }
}

export function testCycleAndMath(): number {
  const a = new CycleNode(10);
  const b = new CycleNode(32);
  a.next = b;
  b.next = a;
  const sum = a.value + a.next.value;
  a.next = null;
  b.next = null;
  const m =
    Math.min(5, 3) +
    Math.max(-2, 4) +
    Math.round(2.6) +
    Math.floor(3.9) +
    Math.ceil(1.1) +
    Math.trunc(-4.8) +
    Math.sqrt(16) +
    Math.log2(8);
  // 3 + 4 + 3 + 3 + 2 - 4 + 4 + 3 = 18
  const fmt = (3.14159).toFixed(2);
  if (fmt !== "3.14") return -1;
  return sum + m;
}
`,
      );

      const res = await compile(entry, {
        target: "wasm32",
        outputKind: "wasm",
        outDir: dir,
        outPath: outWasm,
      });
      expect(res.ok, res.ok ? "" : res.diagnostics.map((d) => d.message).join("\n")).toBe(true);

      const wasmBytes = new Uint8Array(await readFile(outWasm));
      const mod = new WebAssembly.Module(wasmBytes);
      expect(WebAssembly.Module.imports(mod)).toEqual([]);
      // Even with a cycle-collected class + BigInt + Ryū number formatting in the module,
      // lazy scr_cyc_type_slabs eliminates the 512 KiB (8-page) static BSS table,
      // keeping initial linear memory at <= 3 pages (<= 192 KiB including 64 KiB stack).
      expect(wasmMemoryMinPages(wasmBytes)).toBeLessThanOrEqual(3);

      const inst = new WebAssembly.Instance(mod);
      const exp = inst.exports as {
        allocatorChurn: (iters: number) => number;
        pagesNow: () => number;
        testSortAndParse: () => number;
        testBigInt128: () => number;
        testCycleAndMath: () => number;
      };

      // 4000 allocations averaging ~544 bytes (~2.1 MiB total churn) must reuse freed blocks!
      const beforePages = exp.pagesNow();
      const acc = exp.allocatorChurn(4000);
      expect(acc).not.toBe(0);
      const afterPages = exp.pagesNow();
      // A bump-only leaker would grow by >= 32 pages; a coalescing free-list stays <= +2 pages!
      expect(afterPages - beforePages).toBeLessThanOrEqual(2);

      expect(exp.testSortAndParse()).toBe(1);

      const expectedBig = Number(((0x123456789abcdef0n * 0xfedcba9876543210n) >> 37n) & 0xffffn);
      expect(exp.testBigInt128()).toBe(expectedBig);
      expect(exp.testCycleAndMath()).toBe(60);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }, 60_000);

  test("CLI --target=wasm32 --emit=wasm --wasm-import-memory builds a module runnable in Bun and Node", async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-wasm32-cli-"));
    try {
      const entry = join(dir, "cli_mod.ts");
      const outWasm = join(dir, "cli_mod.wasm");
      await writeFile(
        entry,
        `
export function mulAdd(a: number, b: number, c: number): number {
  return (a * b + c) | 0;
}
`,
      );

      const cliHost: CliHost = {
        version: () => "0.0.0-test",
        analyze: analyzeCached,
        compile,
        compileLibrary,
        resolveProvenanceSources,
        sourceTargetPlatform,
        warmNativeCaches,
        mergeProfiles,
        typePatches,
        run: async () => 0,
        reinvoke: () => ({ file: process.execPath, args: [] }),
      };
      const code = await runCli(
        [
          "build",
          "--target=wasm32",
          "--emit=wasm",
          "--wasm-import-memory",
          "--wasm-max-memory=2147483648",
          "-o",
          outWasm,
          entry,
        ],
        cliHost,
      );
      expect(code).toBe(0);

      const wasmBytes = new Uint8Array(await readFile(outWasm));
      const mod = new WebAssembly.Module(wasmBytes);
      expect(WebAssembly.Module.imports(mod)).toEqual([
        { module: "env", name: "memory", kind: "memory" },
      ]);
      // --wasm-max-memory=2147483648 (2 GiB) -> 32768 pages declared on the imported memory.
      const limits = wasmMemoryLimits(wasmBytes);
      expect(limits).not.toBeNull();
      expect(limits!.max).toBe(32768);

      const mem = new WebAssembly.Memory({ initial: 4, maximum: 32768 });
      const inst = new WebAssembly.Instance(mod, { env: { memory: mem } });
      const { mulAdd } = inst.exports as { mulAdd: (a: number, b: number, c: number) => number };
      expect(mulAdd(6, 7, 1)).toBe(43);

      // Also instantiate and execute directly inside Bun when available.
      const bunCheck = await execFileAsync("bun", ["--version"]).catch(() => null);
      if (bunCheck !== null) {
        const { stdout } = await execFileAsync("bun", [
          "-e",
          `
const bytes = await Bun.file(process.argv[1]).bytes();
const mod = new WebAssembly.Module(bytes);
const imports = WebAssembly.Module.imports(mod);
const mem = new WebAssembly.Memory({ initial: 4, maximum: 32768 });
const inst = new WebAssembly.Instance(mod, { env: { memory: mem } });
console.log(JSON.stringify({ imports, result: inst.exports.mulAdd(6, 7, 1) }));
`,
          outWasm,
        ]);
        const parsed = JSON.parse(stdout.trim()) as {
          imports: WebAssembly.ModuleImportDescriptor[];
          result: number;
        };
        expect(parsed.imports).toEqual([{ module: "env", name: "memory", kind: "memory" }]);
        expect(parsed.result).toBe(43);
      }

      // Invalid --wasm-max-memory values are refused cleanly.
      for (const bad of ["0", "1000", "4295032832", "abc"]) {
        const badCode = await runCli(
          [
            "build",
            "--target=wasm32",
            "--emit=wasm",
            `--wasm-max-memory=${bad}`,
            "-o",
            outWasm,
            entry,
          ],
          cliHost,
        );
        expect(badCode, bad).not.toBe(0);
      }
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }, 60_000);

  test("freestanding runtime links String.fromCharCode, JSON.stringify/parse, and en-US number formatting", async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-wasm32-str-json-"));
    try {
      const entry = join(dir, "str_json.ts");
      const outWasm = join(dir, "str_json.wasm");
      await writeFile(
        entry,
        `
export function testFromCharCodeAndJson(): number {
  const s = String.fromCharCode(65, 66, 67, 0x20ac);
  if (s !== "ABC€") return -1;
  const arr = [72, 105];
  const spread = String.fromCharCode(...arr);
  if (spread !== "Hi") return -2;
  const payload = JSON.stringify({ label: s, count: 42, ok: true });
  if (payload !== '{"label":"ABC€","count":42,"ok":true}') return -3;
  const parsed = JSON.parse(payload) as { label: string; count: number; ok: boolean };
  if (parsed.label !== "ABC€" || parsed.count !== 42 || !parsed.ok) return -4;
  const formatted = (1234567.5).toLocaleString("en-US");
  if (formatted !== "1,234,567.5") return -5;
  return 1;
}
`,
      );

      const res = await compile(entry, {
        target: "wasm32",
        outputKind: "wasm",
        outDir: dir,
        outPath: outWasm,
      });
      expect(res.ok, res.ok ? "" : res.diagnostics.map((d) => d.message).join("\n")).toBe(true);

      const wasmBytes = new Uint8Array(await readFile(outWasm));
      const mod = new WebAssembly.Module(wasmBytes);
      expect(WebAssembly.Module.imports(mod)).toEqual([]);

      const inst = new WebAssembly.Instance(mod);
      const { testFromCharCodeAndJson } = inst.exports as {
        testFromCharCodeAndJson: () => number;
      };
      expect(testFromCharCodeAndJson()).toBe(1);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }, 60_000);

  test("freestanding wasm32 init grows 0 pages on rich runtime state with --wasm-import-memory", async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-wasm32-init-rss-"));
    try {
      const entry = join(dir, "init_rss.ts");
      const outWasm = join(dir, "init_rss.wasm");
      await writeFile(
        entry,
        `
class Node {
  next: Node | null = null;
  val: number = 0;
}
const gMap = new Map<string, number>([["a", 1], ["b", 2], ["c", 3]]);
const gSet = new Set<number>([10, 20, 30]);
const gU8 = new Uint8Array(64);
const gDv = new DataView(gU8.buffer);
const gArr = [1, 2, 3, 4];
const gNode = new Node();
const gFn = (x: number) => x + gArr.length;
const gBuf = Buffer.from("hello");
const gJson = JSON.stringify({ k: 42, s: "ok" });

export function version(): number {
  return (gMap.size + gSet.size + gDv.byteLength + gNode.val + gFn(1) + gBuf.length + gJson.length) | 0;
}
`,
      );

      const res = await compile(entry, {
        target: "wasm32",
        outputKind: "wasm",
        outDir: dir,
        outPath: outWasm,
        wasmImportMemory: true,
      });
      expect(res.ok, res.ok ? "" : res.diagnostics.map((d) => d.message).join("\n")).toBe(true);

      const wasmBytes = new Uint8Array(await readFile(outWasm));
      const minPages = wasmMemoryMinPages(wasmBytes);
      expect(minPages).not.toBeNull();
      expect(minPages!).toBeLessThanOrEqual(4);

      const mod = new WebAssembly.Module(wasmBytes);
      const memory = new WebAssembly.Memory({ initial: 20, maximum: 1024 });
      const inst = new WebAssembly.Instance(mod, { env: { memory } });
      const { version } = inst.exports as { version: () => number };

      const beforePages = memory.buffer.byteLength / 65536;
      expect(version()).toBe(97);
      const afterPages = memory.buffer.byteLength / 65536;

      // All initial runtime structures fit inside the __heap_base page tail with 0 page growth.
      expect(afterPages - beforePages).toBe(0);

      // Host-owned pages at >= minPages * 65536 remain completely untouched (all zero).
      const hostBytes = new Uint8Array(memory.buffer, minPages! * 65536);
      let hostNonZero = 0;
      for (let i = 0; i < hostBytes.length; i++) {
        if (hostBytes[i] !== 0) hostNonZero++;
      }
      expect(hostNonZero).toBe(0);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }, 60_000);

  test("updateExternalBytesView scopes !invariant.load per function, hoists DataView headers, and stays sound in mutators", async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-wasm32-inv-scope-"));
    try {
      const entry = join(dir, "inv_scope.ts");
      const outLl = join(dir, "inv_scope.ll");
      const outWasm = join(dir, "inv_scope.wasm");
      await linkExperimental(dir);

      await writeFile(
        entry,
        `
import {
  wasmLinearMemoryView,
  wasmMemorySize,
  wasmMemoryGrow,
  externalBytesView,
  updateExternalBytesView,
} from "@scriptc/experimental";

const mem = wasmLinearMemoryView();
let memDv = new DataView(mem.buffer);

function readLen(v: Uint8Array): number {
  return v.length;
}

function readByte(v: Uint8Array, off: number): number {
  return v[off | 0]!;
}

export function mutateAndVerify(): number {
  const len1 = readLen(mem);
  const direct1 = mem.length;
  const prev = wasmMemoryGrow(2);
  if (prev < 0) return -1;
  const newPages = wasmMemorySize();
  updateExternalBytesView(mem, 0, newPages * 65536);
  memDv = new DataView(mem.buffer);
  const len2 = readLen(mem);
  const direct2 = mem.length;
  const off = prev * 65536 + 128;
  mem[off] = 0x5a;
  const b1 = readByte(mem, off);
  // Retarget a second external view between two reads of the same view.
  const win = externalBytesView(off, 4);
  win[0] = 0x11;
  win[1] = 0x22;
  const before = readByte(win, 0);
  updateExternalBytesView(win, off + 1, 3);
  const after = readByte(win, 0);
  const directAfter = win[0]!;
  if (len1 !== direct1 || len2 !== direct2) return -2;
  if (b1 !== 0x5a || before !== 0x11 || after !== 0x22 || directAfter !== 0x22) return -3;
  return (len2 - len1) | 0;
}

export function hashProbe(tableBase: number, mask: number, key: number): number {
  let slot = (key & mask) | 0;
  const base = tableBase | 0;
  const m = mask | 0;
  let steps = 0;
  while (steps <= m) {
    const off = (base + (slot << 2)) | 0;
    const v = memDv.getUint32(off, true);
    if (v === key) return slot;
    if (v === 0) return -1;
    slot = ((slot + 1) & m) | 0;
    steps = (steps + 1) | 0;
  }
  return -1;
}

export function provenPairSum(rawOff: number): number {
  const dv = memDv;
  const off = rawOff | 0;
  if (off >= 0 && off + 8 <= dv.byteLength) {
    return (dv.getUint32(off, true) + dv.getUint32(off + 4, true)) | 0;
  }
  return -1;
}
`,
      );

      // 1. Inspect emitted wasm32 LLVM IR for per-function !invariant.load,
      //    loop-hoisted DataView headers, and linear bounds elimination.
      const llRes = await compile(entry, {
        target: "wasm32",
        outputKind: "llvm",
        outDir: dir,
        outPath: outLl,
        wasmImportMemory: true,
        keepExports: true,
      });
      expect(llRes.ok, llRes.ok ? "" : llRes.diagnostics.map((d) => d.message).join("\n")).toBe(
        true,
      );
      const ir = await readFile(outLl, "utf8");

      const bodyOf = (pattern: RegExp): string => {
        const m = pattern.exec(ir);
        expect(m, `missing LLVM function matching ${pattern}`).not.toBeNull();
        return m![0];
      };
      const mutatorIr = bodyOf(
        /^define internal [^\n]*@sc_f_mutateAndVerify\.i32[^\n]*\n[\s\S]*?^\}/m,
      );
      const probeIr = bodyOf(/^define internal [^\n]*@sc_f_hashProbe\.i32[^\n]*\n[\s\S]*?^\}/m);
      const pairIr = bodyOf(/^define internal [^\n]*@sc_f_provenPairSum\.i32[^\n]*\n[\s\S]*?^\}/m);

      // Mutator suppresses !invariant.load and keeps calls to pure helpers noinline.
      expect(mutatorIr).not.toContain("!invariant.load");
      expect(mutatorIr).toMatch(/call [^\n]*@sc_bf_readLen\([^)]*\) noinline/);
      expect(mutatorIr).toMatch(/call [^\n]*@sc_bf_readByte(?:\.i32)?\([^)]*\) noinline/);

      // Pure hashProbe loop keeps !invariant.load and hoists DataView header loads before loop.c.
      expect(probeIr).toContain("!invariant.load");
      const loopHeaderIdx = probeIr.indexOf("loop.c");
      expect(loopHeaderIdx).toBeGreaterThan(0);
      const beforeLoop = probeIr.slice(0, loopHeaderIdx);
      const insideLoop = probeIr.slice(loopHeaderIdx);
      expect(beforeLoop).toContain("getelementptr inbounds %ScrBytes");
      expect(beforeLoop).toContain("!invariant.load");
      expect(insideLoop).not.toContain("getelementptr inbounds %ScrBytes");

      // Guarded provenPairSum eliminates DataView bounds checks completely.
      expect(pairIr).toContain("!invariant.load");
      expect(pairIr).not.toContain("bytes.number.slow");

      // 2. Compile to freestanding .wasm and verify exact runtime behavior.
      const wasmRes = await compile(entry, {
        target: "wasm32",
        outputKind: "wasm",
        outDir: dir,
        outPath: outWasm,
        wasmImportMemory: true,
      });
      expect(
        wasmRes.ok,
        wasmRes.ok ? "" : wasmRes.diagnostics.map((d) => d.message).join("\n"),
      ).toBe(true);

      const mod = new WebAssembly.Module(new Uint8Array(await readFile(outWasm)));
      const memory = new WebAssembly.Memory({ initial: 20, maximum: 1024 });
      const inst = new WebAssembly.Instance(mod, { env: { memory } });
      const { mutateAndVerify, hashProbe, provenPairSum } = inst.exports as {
        mutateAndVerify: () => number;
        hashProbe: (tableBase: number, mask: number, key: number) => number;
        provenPairSum: (rawOff: number) => number;
      };

      expect(mutateAndVerify()).toBe(2 * 65536);

      // Populate an 8-slot hash table in host-owned linear memory at page 10.
      const tableBase = 10 * 65536;
      const hostDv = new DataView(memory.buffer);
      hostDv.setUint32(tableBase + 5 * 4, 333, true); // 333 & 7 === 5
      hostDv.setUint32(tableBase + 6 * 4, 341, true); // collides at 5, lands at 6
      expect(hashProbe(tableBase, 7, 333)).toBe(5);
      expect(hashProbe(tableBase, 7, 341)).toBe(6);
      expect(hashProbe(tableBase, 7, 999)).toBe(-1);

      expect(provenPairSum(tableBase + 5 * 4)).toBe(333 + 341);
      expect(provenPairSum(-4)).toBe(-1);
      expect(provenPairSum(memory.buffer.byteLength - 4)).toBe(-1);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }, 60_000);

  test("native sanitized build exercises lazy scr_cyc_type_slabs and memory intrinsics cleanly under ASan/UBSan + RC audit", async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-native-mem-san-"));
    try {
      const entry = join(dir, "native_mem.ts");
      const outBin = join(dir, "native_mem");
      await linkExperimental(dir);

      await writeFile(
        entry,
        `
import {
  pointerSize,
  wasmMemorySize,
  wasmMemoryGrow,
  externalBytesView,
  updateExternalBytesView,
} from "@scriptc/experimental";

class Node {
  next: Node | null = null;
  v: number;
  constructor(v: number) {
    this.v = v;
  }
}

function readLen(v: Uint8Array): number {
  return v.length;
}

function sumGuarded(dv: DataView, rawOff: number): number {
  const off = rawOff | 0;
  if (off >= 0 && off + 8 <= dv.byteLength) {
    return (dv.getUint32(off, true) + dv.getUint32(off + 4, true)) | 0;
  }
  return -1;
}

const a = new Node(20);
const b = new Node(22);
a.next = b;
b.next = a;
const empty = externalBytesView(0, 0);
const beforeLen = readLen(empty);
updateExternalBytesView(empty, 0, 0);
const afterLen = readLen(empty);
const buf = new Uint8Array(16);
const dv = new DataView(buf.buffer);
dv.setUint32(4, 100, true);
dv.setUint32(8, 234, true);
console.log(
  JSON.stringify({
    ptrSize: pointerSize(),
    wasmPages: wasmMemorySize(),
    wasmGrow: wasmMemoryGrow(1),
    emptyLen: beforeLen + afterLen + empty.byteLength,
    sum: a.v + a.next.v,
    pair: sumGuarded(dv, 4),
    oob: sumGuarded(dv, 12),
  }),
);
a.next = null;
b.next = null;
`,
      );

      const res = await compile(entry, {
        outDir: dir,
        outPath: outBin,
        sanitize: true,
      });
      expect(res.ok, res.ok ? "" : res.diagnostics.map((d) => d.message).join("\n")).toBe(true);

      const { stdout } = await execFileAsync(outBin, [], {
        env: { ...process.env, UBSAN_OPTIONS: "halt_on_error=1" },
      });
      expect(JSON.parse(stdout.trim())).toEqual({
        ptrSize: 8,
        wasmPages: 0,
        wasmGrow: -1,
        emptyLen: 0,
        sum: 42,
        pair: 334,
        oob: -1,
      });
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }, 120_000);

  test("catches out-of-memory as RangeError under a tight WebAssembly.Memory ceiling without trapping and preserves instance health", async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-wasm32-oom-"));
    try {
      const entry = join(dir, "oom.ts");
      const outWasm = join(dir, "oom.wasm");
      const outLl = join(dir, "oom.ll");

      await writeFile(
        entry,
        `
class PlainBox {
  v: number;
  constructor(v: number) {
    this.v = v;
  }
}

class CycleNode {
  next: CycleNode | null = null;
  v: number;
  constructor(v: number) {
    this.v = v;
  }
}

const persistent = new Uint32Array([11, 22, 33, 44]);
const persistentDv = new DataView(persistent.buffer);
let oomCount = 0;

function verifyOomRangeError(e: RangeError): number {
  if (!(e instanceof Error)) return -11;
  if (e.name !== "RangeError") return -12;
  if (e.message !== "out of memory") return -13;
  if (String(e) !== "RangeError: out of memory") return -14;
  oomCount = (oomCount + 1) | 0;
  return 1;
}

function allocBigBytes(n: number): Uint8Array {
  return new Uint8Array(n);
}

export function testBytesOom(): number {
  try {
    const buf = allocBigBytes(4 * 1024 * 1024);
    return buf.length;
  } catch (e) {
    if (!(e instanceof RangeError)) return -10;
    return verifyOomRangeError(e);
  }
}

export function testArrayGrowOom(): number {
  const arr: number[] = [];
  let caught = 0;
  try {
    for (let i = 0; i < 1000000; i++) {
      arr.push(i * 2 + 1);
    }
  } catch (e) {
    if (!(e instanceof RangeError)) return -10;
    caught = verifyOomRangeError(e);
  }
  if (caught !== 1) return caught - 100;
  if (arr.length <= 0) return -201;
  if (arr[0] !== 1) return -202;
  const last = arr.length - 1;
  if (arr[last] !== last * 2 + 1) return -203;
  return 1;
}

export function testMapGrowOom(): number {
  const map = new Map<number, number>();
  let caught = 0;
  try {
    for (let i = 0; i < 200000; i++) {
      map.set(i, i * 3 + 7);
    }
  } catch (e) {
    if (!(e instanceof RangeError)) return -10;
    caught = verifyOomRangeError(e);
  }
  if (caught !== 1) return caught - 300;
  if (map.size <= 0) return -301;
  if (map.get(0) !== 7) return -302;
  const last = map.size - 1;
  if (map.get(last) !== last * 3 + 7) return -303;
  return 1;
}

export function testSetGrowOom(): number {
  const set = new Set<number>();
  let caught = 0;
  try {
    for (let i = 0; i < 200000; i++) {
      set.add(i);
    }
  } catch (e) {
    if (!(e instanceof RangeError)) return -10;
    caught = verifyOomRangeError(e);
  }
  if (caught !== 1) return caught - 350;
  if (set.size <= 0) return -351;
  if (!set.has(0)) return -352;
  if (!set.has(set.size - 1)) return -353;
  return 1;
}

export function testClassOom(): number {
  const kept: PlainBox[] = [];
  let caught = 0;
  try {
    for (let i = 0; i < 500000; i++) {
      kept.push(new PlainBox(i + 5));
    }
  } catch (e) {
    if (!(e instanceof RangeError)) return -10;
    caught = verifyOomRangeError(e);
  }
  if (caught !== 1) return caught - 400;
  if (kept.length <= 0) return -401;
  if (kept[0]!.v !== 5) return -402;
  const last = kept.length - 1;
  if (kept[last]!.v !== last + 5) return -403;
  return 1;
}

export function testCycleClassOom(): number {
  const kept: CycleNode[] = [];
  let caught = 0;
  try {
    for (let i = 0; i < 500000; i++) {
      const node = new CycleNode(i + 10);
      kept.push(node);
    }
  } catch (e) {
    if (!(e instanceof RangeError)) return -10;
    caught = verifyOomRangeError(e);
  }
  if (caught !== 1) return caught - 450;
  if (kept.length <= 0) return -451;
  if (kept[0]!.v !== 10) return -452;
  return 1;
}

export function testStringGrowOom(): number {
  let s = "abcdefgh";
  let caught = 0;
  try {
    for (let i = 0; i < 30; i++) {
      s = s + s;
    }
  } catch (e) {
    if (!(e instanceof RangeError)) return -10;
    caught = verifyOomRangeError(e);
  }
  if (caught !== 1) return caught - 500;
  if (s.length < 8 || s.charCodeAt(0) !== 97) return -501;
  return 1;
}

export function testStringJoinOom(): number {
  // Exercise scr_arr_join_str on an array whose joined length exceeds the 40-page memory ceiling,
  // with live reference-counted tuple arrays in scope so unwinding exercises ScrArrOps release.
  const guards: Array<[number, string]> = [
    [1, "alpha"],
    [2, "beta"],
  ];
  const chunk = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
  const parts: string[] = [];
  for (let i = 0; i < 40000; i++) parts.push(chunk);
  let caught = 0;
  try {
    const joined = parts.join("");
    if (joined.length > 0) return -602;
  } catch (e) {
    if (!(e instanceof RangeError)) return -10;
    caught = verifyOomRangeError(e);
  }
  if (caught !== 1) return caught - 600;
  if (guards.length !== 2 || guards[0]![0] !== 1 || guards[1]![1] !== "beta") return -601;
  return 1;
}

export function testRecoverAfterOom(): number {
  // Reclaimed memory from earlier caught OOMs must support ordinary allocations again.
  const b = new Uint8Array(256);
  for (let i = 0; i < 256; i++) b[i] = i & 0xff;
  const m = new Map<string, number>();
  m.set("ok", 123);
  const box = new PlainBox(b[10]! + b[20]! + (m.get("ok") ?? 0));
  return box.v + persistent[2]! + oomCount;
}

export function pureNoAllocHotLoop(n: number): number {
  let acc = 0;
  const limit = n | 0;
  for (let i = 0; i < limit; i++) {
    acc = (acc + persistent[i & 3]!) | 0;
  }
  return acc;
}

export function pureGuardedDvRead(rawOff: number): number {
  const dv = persistentDv;
  const off = rawOff | 0;
  if (off >= 0 && off + 4 <= dv.byteLength) {
    return dv.getUint32(off, true) | 0;
  }
  return -1;
}
`,
      );

      // Verify non-allocating hot loop keeps zero exception checks in emitted IR.
      const llRes = await compile(entry, {
        target: "wasm32",
        outputKind: "llvm",
        outDir: dir,
        outPath: outLl,
        wasmImportMemory: true,
        wasmMaxMemory: 40 * 65536,
        keepExports: true,
      });
      expect(llRes.ok, llRes.ok ? "" : llRes.diagnostics.map((d) => d.message).join("\n")).toBe(
        true,
      );
      const ir = await readFile(outLl, "utf8");
      const hotMatch =
        /^define internal [^\n]*@sc_f_pureNoAllocHotLoop\.i32[^\n]*\n[\s\S]*?^\}/m.exec(ir);
      expect(hotMatch).not.toBeNull();
      expect(hotMatch![0]).not.toContain("@scr_exc_active");
      const dvMatch =
        /^define internal [^\n]*@sc_f_pureGuardedDvRead\.i32[^\n]*\n[\s\S]*?^\}/m.exec(ir);
      expect(dvMatch).not.toBeNull();
      expect(dvMatch![0]).not.toContain("@scr_exc_active");

      const res = await compile(entry, {
        target: "wasm32",
        outputKind: "wasm",
        outDir: dir,
        outPath: outWasm,
        wasmImportMemory: true,
        wasmMaxMemory: 40 * 65536,
      });
      expect(res.ok, res.ok ? "" : res.diagnostics.map((d) => d.message).join("\n")).toBe(true);

      const mod = new WebAssembly.Module(new Uint8Array(await readFile(outWasm)));
      const memory = new WebAssembly.Memory({ initial: 16, maximum: 40 });
      const inst = new WebAssembly.Instance(mod, { env: { memory } });
      const exp = inst.exports as {
        testBytesOom: () => number;
        testArrayGrowOom: () => number;
        testMapGrowOom: () => number;
        testSetGrowOom: () => number;
        testClassOom: () => number;
        testCycleClassOom: () => number;
        testStringGrowOom: () => number;
        testStringJoinOom: () => number;
        testRecoverAfterOom: () => number;
        pureNoAllocHotLoop: (n: number) => number;
      };

      expect(exp.testBytesOom()).toBe(1);
      expect(exp.testArrayGrowOom()).toBe(1);
      expect(exp.testMapGrowOom()).toBe(1);
      expect(exp.testSetGrowOom()).toBe(1);
      expect(exp.testClassOom()).toBe(1);
      expect(exp.testCycleClassOom()).toBe(1);
      expect(exp.testStringGrowOom()).toBe(1);
      expect(exp.testStringJoinOom()).toBe(1);
      // Repeat OOM check to verify the immortal OOM singleton is reusable.
      expect(exp.testBytesOom()).toBe(1);
      // Verify full recovery and intact persistent state: 10 + 20 + 123 + 33 + 9 = 195.
      expect(exp.testRecoverAfterOom()).toBe(195);
      // Verify hot loop works cleanly alongside intact memory.
      expect(exp.pureNoAllocHotLoop(8)).toBe((11 + 22 + 33 + 44) * 2);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }, 60_000);

  test("parses subnormal and boundary IEEE-754 f64 values bit-exact in freestanding strtod", async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-wasm32-strtod-"));
    try {
      const entry = join(dir, "strtod_exact.ts");
      const outWasm = join(dir, "strtod_exact.wasm");
      const cases = [
        "4.685834425666153e-309",
        "-4.685834425666153e-309",
        "5e-324",
        "-5e-324",
        "2.4703282292062327e-324",
        "2.4703282292062328e-324",
        "9.881312916824931e-324",
        "1e-323",
        "1e-322",
        "1e-315",
        "1e-310",
        "2.2250738585072009e-308",
        "2.225073858507201e-308",
        "2.2250738585072011e-308",
        "2.2250738585072012e-308",
        "2.2250738585072014e-308",
        "1.7976931348623157e+308",
        "1.7976931348623158e+308",
        "1.7976931348623159e+308",
        "0.1",
        "0.3",
        "9007199254740993",
        "18014398509481984.5",
        "1.00000000000000011102230246251565404236316680908203125",
        "1.000000000000000111022302462515654042363166809082031251",
        "1.00000000000000033306690738754696212708950042724609375",
        "-0",
        "0e-400",
        "1e-400",
        "1e400",
      ];

      await writeFile(
        entry,
        `
const CASES: string[] = ${JSON.stringify(cases)};

export function parseViaParseFloat(i: number): number {
  return parseFloat(CASES[i | 0]!);
}

export function parseViaNumber(i: number): number {
  return Number(CASES[i | 0]!);
}
`,
      );

      const res = await compile(entry, {
        target: "wasm32",
        outputKind: "wasm",
        outDir: dir,
        outPath: outWasm,
      });
      expect(res.ok, res.ok ? "" : res.diagnostics.map((d) => d.message).join("\n")).toBe(true);

      const mod = new WebAssembly.Module(new Uint8Array(await readFile(outWasm)));
      const inst = new WebAssembly.Instance(mod);
      const { parseViaParseFloat, parseViaNumber } = inst.exports as {
        parseViaParseFloat: (i: number) => number;
        parseViaNumber: (i: number) => number;
      };

      const f64 = new Float64Array(1);
      const u64 = new BigUint64Array(f64.buffer);
      const bitsOf = (x: number): string => {
        f64[0] = x;
        return `0x${u64[0]!.toString(16).padStart(16, "0")}`;
      };

      for (let i = 0; i < cases.length; i++) {
        const s = cases[i]!;
        const expectedPf = parseFloat(s);
        const expectedNum = Number(s);
        expect(bitsOf(parseViaParseFloat(i)), `parseFloat("${s}")`).toBe(bitsOf(expectedPf));
        expect(bitsOf(parseViaNumber(i)), `Number("${s}")`).toBe(bitsOf(expectedNum));
      }
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }, 60_000);

  test("monomorphizes direct function references and non-capturing arrows with NoThrow and zero closure allocs", async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-wasm32-direct-cb-"));
    try {
      await symlink(resolve(process.cwd(), "node_modules"), join(dir, "node_modules"));
      const entry = join(dir, "direct-cb.ts");
      const outWasm = join(dir, "direct-cb.wasm");
      await writeFile(
        entry,
        `
import type { Int32, NoThrow } from "@scriptc/types";

const DATA = new Int32Array([3, 5, 7, 11]);

function add(acc: number, x: number): number {
  return (acc + x) | 0;
}

function fold(xs: Int32Array, init: number, f: (acc: number, x: number) => number): Int32 {
  let acc = init | 0;
  for (let i = 0; i < xs.length; i++) {
    acc = f(acc, xs[i]!) | 0;
  }
  return acc;
}

export function sumDirect(): NoThrow<Int32> {
  return fold(DATA, 0, add);
}

export function sumWeighted(): NoThrow<Int32> {
  return fold(DATA, 0, (acc, x) => (acc + x * 2) | 0);
}
`,
      );
      const res = await compile(entry, {
        target: "wasm32",
        outputKind: "wasm",
        outDir: dir,
        outPath: outWasm,
      });
      expect(res.ok, res.ok ? "" : res.diagnostics.map((d) => d.message).join("\n")).toBe(true);
      const mod = new WebAssembly.Module(new Uint8Array(await readFile(outWasm)));
      expect(WebAssembly.Module.imports(mod)).toEqual([]);
      const inst = new WebAssembly.Instance(mod);
      const { sumDirect, sumWeighted } = inst.exports as {
        sumDirect: () => number;
        sumWeighted: () => number;
      };
      expect(sumDirect()).toBe(26);
      expect(sumWeighted()).toBe(52);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }, 60_000);

  test("freestanding fallible OOM coalesces top-level cleanups, uses direct null checks, and releases prior locals cleanly on OOM", async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-wasm32-oom-ir-"));
    try {
      const entry = join(dir, "oom_cleanup.ts");
      const outIr = join(dir, "oom_cleanup.ir.json");
      const outWasm = join(dir, "oom_cleanup.wasm");
      await writeFile(
        entry,
        `
class Box {
  a: string;
  b: string[];
  constructor(a: string, b: string[]) {
    this.a = a;
    this.b = b;
  }
}

function allocateChain(n: number, huge: number): number {
  const s1 = "prefix_" + String(n);
  const s2 = "suffix_" + String(n + 1);
  const s3 = "extra_" + String(n + 2);
  const tags = [s1, s2, s3, "fixed"];
  const box = new Box(s1, tags);
  if (huge > 0) {
    const nested = "nested_" + String(n + 3);
    const big = new Uint8Array(huge);
    return big.length + nested.length + box.a.length + box.b.length;
  }
  return box.a.length + box.b.length;
}

export function runOomRound(n: number, huge: number): number {
  try {
    return allocateChain(n, huge);
  } catch (e) {
    if (e instanceof RangeError) return -7;
    return -99;
  }
}
`,
      );

      const irRes = await compile(entry, {
        target: "wasm32",
        outputKind: "ir",
        outDir: dir,
        outPath: outIr,
        keepExports: true,
      });
      expect(irRes.ok, irRes.ok ? "" : irRes.diagnostics.map((d) => d.message).join("\n")).toBe(
        true,
      );
      const irMod = deserializeModule(await readFile(outIr, "utf8"));
      const ll = emitLlvmModule(irMod, {
        targetTriple: "wasm32-unknown-unknown",
        pointerBits: 32,
        wasi: true,
        objectAudit: false,
        wasmFreestanding: true,
      });
      const fnMatch = ll.match(/define [^\n]*@sc_f_allocateChain\([^\n]*\n[\s\S]*?\n\}/);
      expect(fnMatch).not.toBeNull();
      const body = fnMatch![0];
      // Direct pointer null-checks branch straight to shared cleanup without @scr_exc_active loads
      // or per-site exc.u trampolines for top-level allocations.
      expect(body).toContain("icmp eq ptr");
      expect(body).not.toContain("@scr_exc_active");
      expect(body).not.toContain("exc.u");
      // One shared function-level cleanup block covers all entry-null-initialized top-level locals
      // (s1, s2, s3, tags), plus at most one for stack-allocated `box` and one for `nested`.
      const cleanupLabels = body.match(/^exc\.cleanup\d*:/gm) ?? [];
      expect(cleanupLabels.length).toBeLessThanOrEqual(3);

      // Compile with imported memory and execute under a tight 8-page ceiling.
      const wasmRes = await compile(entry, {
        target: "wasm32",
        outputKind: "wasm",
        outDir: dir,
        outPath: outWasm,
        wasmImportMemory: true,
        wasmMaxMemoryBytes: 8 * 65536,
      });
      expect(
        wasmRes.ok,
        wasmRes.ok ? "" : wasmRes.diagnostics.map((d) => d.message).join("\n"),
      ).toBe(true);

      const mod = new WebAssembly.Module(new Uint8Array(await readFile(outWasm)));
      const mem = new WebAssembly.Memory({ initial: 4, maximum: 8 });
      const inst = new WebAssembly.Instance(mod, { env: { memory: mem } });
      const { runOomRound } = inst.exports as {
        runOomRound: (n: number, huge: number) => number;
      };

      // Warm up once, then hit OOM 25 times in a row: prior locals (s1, s2, s3, tags, box, nested)
      // must be released on every unwind so memory does not leak past the 8-page ceiling.
      expect(runOomRound(1, 0)).toBe("prefix_1".length + 4);
      const pagesBefore = mem.buffer.byteLength / 65536;
      for (let i = 0; i < 25; i++) {
        expect(runOomRound(i, 2 * 1024 * 1024)).toBe(-7);
      }
      const pagesAfter = mem.buffer.byteLength / 65536;
      expect(pagesAfter - pagesBefore).toBeLessThanOrEqual(1);
      // Normal allocation still succeeds cleanly after repeated OOMs.
      expect(runOomRound(42, 64)).toBe(64 + "nested_45".length + "prefix_42".length + 4);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }, 60_000);

  test("freestanding wasm32 UTF-16 length cache stays within its 128-slot table alongside live heap graphs", async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-wasm32-u16len-"));
    try {
      const entry = join(dir, "u16len_heap.ts");
      const outWasm = join(dir, "u16len_heap.wasm");
      await writeFile(
        entry,
        `
class Holder {
  peer: Holder | null = null;
  items: Uint8Array[] = [];
  tag: string = "";
}

function buildLongUtf8(seed: number): string {
  // > 64 bytes and non-ASCII so scr_str_utf16_len populates scr_u16len_tab
  // and scr_str_release calls scr_u16len_forget across distinct heap addresses.
  const base = "long-prefix-for-utf16-length-cache-regression-test-with-accented-char-\\u00e9-";
  return base + String(seed) + "-" + String(seed * 7) + "-\\u00e9-tail";
}

export function runStress(rounds: number): number {
  let checksum = 0;
  for (let r = 0; r < rounds; r = (r + 1) | 0) {
    const keep: Holder[] = [];
    const bufs: Uint8Array[] = [];
    const strs: string[] = [];
    for (let i = 0; i < 16; i = (i + 1) | 0) {
      const s = buildLongUtf8(r * 31 + i);
      const len = s.length;
      if (len < 70 || len > 120) return -1;
      checksum = (checksum + len) | 0;
      strs.push(s);

      const h = new Holder();
      h.tag = s;
      const b = new Uint8Array(64);
      b[0] = (r + i) & 0xff;
      b[63] = (r ^ i) & 0xff;
      h.items.push(b);
      if (keep.length > 0) {
        const prev = keep[keep.length - 1]!;
        h.peer = prev;
        prev.peer = h;
      }
      keep.push(h);
      bufs.push(b);
    }
    // Verify none of the live holders, arrays, or buffers were overwritten.
    for (let i = 0; i < keep.length; i = (i + 1) | 0) {
      const h = keep[i]!;
      const b = bufs[i]!;
      if (h.items.length !== 1) return -2;
      if (h.items[0]!.length !== 64) return -3;
      if (b[0] !== ((r + i) & 0xff) || b[63] !== ((r ^ i) & 0xff)) return -4;
      if (h.tag.length !== strs[i]!.length) return -5;
    }
    // Break cycles on half the rounds and let the cycle collector reclaim the rest.
    if ((r & 1) === 0) {
      for (let i = 0; i < keep.length; i = (i + 1) | 0) {
        keep[i]!.peer = null;
      }
    }
  }
  return checksum;
}
`,
      );

      const res = await compile(entry, {
        target: "wasm32",
        outputKind: "wasm",
        outDir: dir,
        outPath: outWasm,
        wasmImportMemory: true,
      });
      expect(res.ok, res.ok ? "" : res.diagnostics.map((d) => d.message).join("\n")).toBe(true);

      const mod = new WebAssembly.Module(new Uint8Array(await readFile(outWasm)));
      const mem = new WebAssembly.Memory({ initial: 16, maximum: 512 });
      const inst = new WebAssembly.Instance(mod, { env: { memory: mem } });
      const { runStress } = inst.exports as { runStress: (rounds: number) => number };

      // Compute the exact expected checksum in JS.
      let expected = 0;
      for (let r = 0; r < 60; r++) {
        for (let i = 0; i < 16; i++) {
          const seed = r * 31 + i;
          const s = `long-prefix-for-utf16-length-cache-regression-test-with-accented-char-\u00e9-${seed}-${seed * 7}-\u00e9-tail`;
          expected = (expected + s.length) | 0;
        }
      }
      expect(runStress(60)).toBe(expected);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }, 60_000);

  test("uncaught exception escaping a freestanding wasm32 export traps cleanly and clears scr_exc_active", async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-wasm32-uncaught-"));
    try {
      const entry = join(dir, "uncaught.ts");
      const outWasm = join(dir, "uncaught.wasm");
      await writeFile(
        entry,
        `
function maybeFail(flag: number): number {
  if (flag !== 0) {
    throw new RangeError("bad flag " + String(flag));
  }
  return 42;
}

export function runThrowing(flag: number): number {
  return maybeFail(flag);
}

export function runVoidThrowing(flag: number): void {
  maybeFail(flag);
}

export function runCaught(flag: number): number {
  try {
    return maybeFail(flag);
  } catch (e) {
    if (e instanceof RangeError) return -7;
    return -99;
  }
}

export function runHealthy(x: number): number {
  const s = "val:" + String(x);
  return (s.length + maybeFail(0)) | 0;
}
`,
      );

      const res = await compile(entry, {
        target: "wasm32",
        outputKind: "wasm",
        outDir: dir,
        outPath: outWasm,
        wasmImportMemory: true,
      });
      expect(res.ok, res.ok ? "" : res.diagnostics.map((d) => d.message).join("\n")).toBe(true);

      const mod = new WebAssembly.Module(new Uint8Array(await readFile(outWasm)));
      const mem = new WebAssembly.Memory({ initial: 8, maximum: 64 });
      const inst = new WebAssembly.Instance(mod, { env: { memory: mem } });
      const { runThrowing, runVoidThrowing, runCaught, runHealthy } = inst.exports as {
        runThrowing: (flag: number) => number;
        runVoidThrowing: (flag: number) => void;
        runCaught: (flag: number) => number;
        runHealthy: (x: number) => number;
      };

      expect(runThrowing(0)).toBe(42);
      expect(runCaught(1)).toBe(-7);

      // Uncaught exception escaping a value-returning export traps instead of returning 0.
      expect(() => runThrowing(1)).toThrow(WebAssembly.RuntimeError);
      // scr_exc_active was cleared before trapping, so subsequent calls stay healthy!
      expect(runHealthy(123)).toBe("val:123".length + 42);
      expect(runThrowing(0)).toBe(42);
      expect(runCaught(2)).toBe(-7);

      // Uncaught exception escaping a void-returning export also traps and clears state.
      expect(() => runVoidThrowing(3)).toThrow(WebAssembly.RuntimeError);
      expect(runHealthy(9999)).toBe("val:9999".length + 42);
      expect(runThrowing(0)).toBe(42);

      // Repeated uncaught throws do not poison the instance or leak unboundedly.
      for (let i = 1; i <= 20; i++) {
        expect(() => runThrowing(i)).toThrow(WebAssembly.RuntimeError);
        expect(runHealthy(i)).toBe(`val:${i}`.length + 42);
      }
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }, 60_000);
});
