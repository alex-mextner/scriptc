import { execFile } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { expect, test } from "vitest";
import { compile } from "../src/index.js";

const execFileAsync = promisify(execFile);

async function emitLlvm(source: string, target?: "wasm32"): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-arena-dv-bounds-"));
  try {
    const entry = join(dir, "main.ts");
    const outPath = join(dir, "main.ll");
    await writeFile(entry, source);
    const result = await compile(entry, {
      ...(target === undefined ? {} : { target }),
      outDir: dir,
      outPath,
      outputKind: "llvm",
      keepExports: true,
    });
    expect(result.ok, JSON.stringify(result.diagnostics)).toBe(true);
    return await readFile(outPath, "utf8");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

function fnBody(ll: string, name: string): string {
  const match =
    ll.match(new RegExp(`define [^\\n]*@sc_bf_${name}\\.i32\\([^\\n]*\\n[\\s\\S]*?\\n\\}`)) ??
    ll.match(new RegExp(`define [^\\n]*@sc_f_${name}\\.i32\\([^\\n]*\\n[\\s\\S]*?\\n\\}`)) ??
    ll.match(new RegExp(`define [^\\n]*@sc_bf_${name}\\([^\\n]*\\n[\\s\\S]*?\\n\\}`)) ??
    ll.match(new RegExp(`define [^\\n]*@sc_f_${name}\\([^\\n]*\\n[\\s\\S]*?\\n\\}`)) ??
    ll.match(new RegExp(`define [^\\n]*@${name}\\([^\\n]*\\n[\\s\\S]*?\\n\\}`));
  expect(match, `function ${name} not found in IR`).not.toBeNull();
  return match![0];
}

function countHeaderGepsInLoops(body: string): number {
  let inLoop = false;
  let count = 0;
  for (const line of body.split("\n")) {
    const label = /^([A-Za-z0-9_$.-]+):/.exec(line);
    if (label !== null) {
      inLoop = /^(?:while|for)\.(?:cond|body|inc|step|pre|tail)/.test(label[1]!);
    } else if (inLoop && line.includes("getelementptr inbounds %ScrBytes")) {
      count++;
    }
  }
  return count;
}

const DATAVIEW_SOURCE = `
export function sum4While(dv: DataView, rawEnd: number): number {
  const end = Math.min(rawEnd | 0, dv.byteLength);
  let off = 0;
  let acc = 0;
  while (off + 32 <= end) {
    acc +=
      dv.getFloat64(off, true) +
      dv.getFloat64(off + 8, true) +
      dv.getFloat64(off + 16, true) +
      dv.getFloat64(off + 24, true);
    off += 32;
  }
  return acc;
}

export function sum4ForWithTail(dv: DataView, rawCount: number): number {
  const count = Math.min(rawCount | 0, dv.byteLength >> 3);
  let i = 0;
  let acc = 0;
  for (; i + 4 <= count; i += 4) {
    const off = i * 8;
    acc +=
      dv.getFloat64(off, true) +
      dv.getFloat64(off + 8, true) +
      dv.getFloat64(off + 16, true) +
      dv.getFloat64(off + 24, true);
  }
  for (; i < count; i++) {
    acc += dv.getFloat64(i * 8, true);
  }
  return acc;
}

export function sum4ForDecl(dv: DataView, rawEnd: number): number {
  const end = Math.min(rawEnd | 0, dv.byteLength);
  let acc = 0;
  for (let off = 0; off + 32 <= end; off += 32) {
    acc +=
      dv.getFloat64(off, true) +
      dv.getFloat64(off + 8, true) +
      dv.getFloat64(off + 16, true) +
      dv.getFloat64(off + 24, true);
  }
  return acc;
}
`;

test("guarded 4-lane DataView loops elide slow paths, exception reloads, and in-loop header loads", async () => {
  for (const target of [undefined, "wasm32"] as const) {
    const ll = await emitLlvm(DATAVIEW_SOURCE, target);
    for (const name of ["sum4While", "sum4ForWithTail", "sum4ForDecl"]) {
      const body = fnBody(ll, name);
      expect(body, `${target ?? "native"}:${name} slow path`).not.toContain("bytes.number.slow");
      expect(body, `${target ?? "native"}:${name} dataview fallback`).not.toContain(
        "@scr_dataview_get",
      );
      expect(body, `${target ?? "native"}:${name} exception reload`).not.toContain(
        "@scr_exc_active",
      );
      expect(countHeaderGepsInLoops(body), `${target ?? "native"}:${name} header GEP in loop`).toBe(
        0,
      );
    }
  }
});

const ARENA_SOURCE = `
export function arenaHopWhile(pool: Int32Array, startIdx: number, slot: number): number {
  const cap = pool.length >> 6;
  const s = slot & 63;
  let idx = startIdx | 0;
  let acc = 0;
  while (idx >= 0 && idx < cap) {
    const base = idx << 6;
    acc = (acc + pool[base]! + pool[base + 1]! + pool[base + 2]!) | 0;
    idx = pool[base + s]!;
  }
  return acc;
}

export function arenaU32Guard(pool: Int32Array, raw: number): number {
  const idx = raw | 0;
  if ((idx >>> 0) + 4 <= pool.length) {
    return (pool[idx]! + pool[idx + 1]! + pool[idx + 2]! + pool[idx + 3]!) | 0;
  }
  return 0;
}

export function arenaU32LocalGuard(pool: Int32Array, raw: number): number {
  const u = raw >>> 0;
  if (u + 4 <= pool.length) {
    return (pool[u]! + pool[u + 1]! + pool[u + 2]! + pool[u + 3]!) | 0;
  }
  return 0;
}

export function arenaStrideGuard(pool: Int32Array, raw: number): number {
  const idx = raw & 0xffff;
  if ((idx + 1) << 3 <= pool.length) {
    const base = idx << 3;
    return (pool[base]! + pool[base + 1]! + pool[base + 2]! + pool[base + 7]!) | 0;
  }
  return 0;
}

export function arenaMulGuard(pool: Int32Array, raw: number): number {
  const idx = raw | 0;
  if (idx >= 0 && idx * 8 + 7 < pool.length) {
    const base = idx * 8;
    return (pool[base]! + pool[base + 3]! + pool[base + 7]!) | 0;
  }
  return 0;
}

export function arenaUnsafeShiftMustKeepCheck(pool: Int32Array, raw: number): number {
  const idx = raw | 0;
  if (idx >= 0 && (idx + 1) << 3 <= pool.length) {
    return pool[idx << 3]!;
  }
  return 0;
}

class PoolWalker {
  pool: Int32Array;
  constructor(pool: Int32Array) {
    this.pool = pool;
  }
  walk(start: number): number {
    const cap = this.pool.length >> 2;
    let idx = start | 0;
    let acc = 0;
    while (idx >= 0 && idx < cap) {
      const base = idx << 2;
      acc = (acc + this.pool[base]! + this.pool[base + 1]!) | 0;
      idx = this.pool[base + 2]!;
    }
    return acc;
  }
}

class MutablePoolWalker {
  pool: Int32Array;
  constructor(pool: Int32Array) {
    this.pool = pool;
  }
  replace(next: Int32Array): void {
    this.pool = next;
  }
  walk(start: number): number {
    const cap = this.pool.length >> 2;
    let idx = start | 0;
    let acc = 0;
    while (idx >= 0 && idx < cap) {
      const base = idx << 2;
      acc = (acc + this.pool[base]! + this.pool[base + 1]!) | 0;
      idx = this.pool[base + 2]!;
    }
    return acc;
  }
}

let globalPool = new Int32Array(16);

export function walkGlobal(start: number): number {
  const cap = globalPool.length >> 2;
  let idx = start | 0;
  let acc = 0;
  while (idx >= 0 && idx < cap) {
    const base = idx << 2;
    acc = (acc + globalPool[base]! + globalPool[base + 1]!) | 0;
    idx = globalPool[base + 2]!;
  }
  return acc;
}

export function walkLocalLet(buf: Int32Array, start: number): number {
  let pool = buf;
  const cap = pool.length >> 2;
  let idx = start | 0;
  let acc = 0;
  while (idx >= 0 && idx < cap) {
    const base = idx << 2;
    acc = (acc + pool[base]!) | 0;
    idx = pool[base + 1]!;
  }
  return acc;
}

export function runClassWalk(pool: Int32Array, start: number): number {
  const w = new PoolWalker(pool);
  const mw = new MutablePoolWalker(new Int32Array(4));
  mw.replace(pool);
  return (w.walk(start) + mw.walk(start)) | 0;
}
`;

test("flat-pool traversals elide sibling bounds checks, hoist invariant headers, and keep wrapping shifts checked", async () => {
  for (const target of [undefined, "wasm32"] as const) {
    const ll = await emitLlvm(ARENA_SOURCE, target);
    const indexChecks = (name: string): number =>
      fnBody(ll, name).split("label %bytes.index.valid").length - 1;

    expect(indexChecks("arenaHopWhile"), `${target ?? "native"}:arenaHopWhile`).toBe(0);
    expect(countHeaderGepsInLoops(fnBody(ll, "arenaHopWhile"))).toBe(0);

    expect(indexChecks("arenaU32LocalGuard"), `${target ?? "native"}:arenaU32LocalGuard`).toBe(0);
    expect(indexChecks("arenaStrideGuard"), `${target ?? "native"}:arenaStrideGuard`).toBe(0);
    expect(indexChecks("arenaMulGuard"), `${target ?? "native"}:arenaMulGuard`).toBe(0);

    // On 32-bit targets, Int32Array length is <= 2^29 < 2^31, so `(idx >>> 0) + 4 <= pool.length`
    // implies `idx >= 0`; on 64-bit targets, `pool.length` can exceed 2^31 so signed `idx` stays checked.
    if (target === "wasm32") {
      expect(indexChecks("arenaU32Guard"), "wasm32:arenaU32Guard").toBe(0);
    } else {
      expect(indexChecks("arenaU32Guard"), "native:arenaU32Guard").toBeGreaterThan(0);
    }

    // Wrapping 32-bit shift `(0x1fffffff + 1) << 3 === 0 <= pool.length` MUST keep its bounds check.
    expect(
      indexChecks("arenaUnsafeShiftMustKeepCheck"),
      `${target ?? "native"}:arenaUnsafeShiftMustKeepCheck`,
    ).toBeGreaterThan(0);

    // Construction-only and mutable class fields, module global, and mutable `let` local all hoist their header out of loops.
    for (const cls of ["PoolWalker", "MutablePoolWalker"]) {
      const walkMatch =
        ll.match(
          new RegExp(`define [^\\n]*@sc_bf__x25_${cls}_walk\\.i32\\([^\\n]*\\n[\\s\\S]*?\\n\\}`),
        ) ??
        ll.match(
          new RegExp(`define [^\\n]*@sc_f__x25_${cls}_walk\\.i32\\([^\\n]*\\n[\\s\\S]*?\\n\\}`),
        );
      expect(walkMatch, `${target ?? "native"}:${cls}.walk`).not.toBeNull();
      expect(
        walkMatch![0].split("label %bytes.index.valid").length - 1,
        `${target ?? "native"}:${cls}.walk checks`,
      ).toBe(0);
      expect(countHeaderGepsInLoops(walkMatch![0]), `${target ?? "native"}:${cls}.walk hdr`).toBe(
        0,
      );
    }

    expect(indexChecks("walkGlobal")).toBe(0);
    expect(countHeaderGepsInLoops(fnBody(ll, "walkGlobal"))).toBe(0);

    expect(indexChecks("walkLocalLet")).toBe(0);
    expect(countHeaderGepsInLoops(fnBody(ll, "walkLocalLet"))).toBe(0);
  }
});

test("bounds-elided DataView and pool traversals produce exact results on native sanitized and freestanding wasm32", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-arena-dv-run-"));
  try {
    const sharedBody = `
${DATAVIEW_SOURCE}
${ARENA_SOURCE}

export function runSuite(): number {
  const bytes = new Uint8Array(9 * 8);
  const dv = new DataView(bytes.buffer);
  for (let i = 0; i < 9; i++) {
    dv.setFloat64(i * 8, (i + 1) * 1.5, true);
  }
  // 8 elements (first 2 lanes of 4): 1.5 * (1+2+3+4+5+6+7+8) = 54
  const w = sum4While(dv, 72);
  // All 9 elements (2 lanes + 1 scalar tail): 54 + 13.5 = 67.5
  const f = sum4ForWithTail(dv, 9);
  const d = sum4ForDecl(dv, 72);
  if (w !== 54 || f !== 67.5 || d !== 54) return -1;

  // 3 nodes of stride 64: node 0 -> node 2 -> node 1 -> -1
  const pool64 = new Int32Array(3 * 64);
  pool64[0] = 10;
  pool64[1] = 20;
  pool64[2] = 30;
  pool64[63] = 2;
  pool64[2 * 64] = 4;
  pool64[2 * 64 + 1] = 5;
  pool64[2 * 64 + 2] = 6;
  pool64[2 * 64 + 63] = 1;
  pool64[64] = 7;
  pool64[64 + 1] = 8;
  pool64[64 + 2] = 9;
  pool64[64 + 63] = -1;
  const hop = arenaHopWhile(pool64, 0, 63);
  if (hop !== 99) return -2;

  const small = new Int32Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
  if (arenaU32Guard(small, 2) !== 3 + 4 + 5 + 6) return -3;
  if (arenaU32Guard(small, -1) !== 0) return -4;
  if (arenaU32LocalGuard(small, 12) !== 13 + 14 + 15 + 16) return -5;
  if (arenaU32LocalGuard(small, 13) !== 0) return -6;
  if (arenaStrideGuard(small, 1) !== 9 + 10 + 11 + 16) return -7;
  if (arenaStrideGuard(small, 2) !== 0) return -8;
  if (arenaMulGuard(small, 1) !== 9 + 12 + 16) return -9;
  if (arenaMulGuard(small, -1) !== 0) return -10;

  // Wrapping shift: (0x1fffffff + 1) << 3 === 0 <= small.length, but (0x1fffffff << 3) === -8 (OOB).
  // Must stay bounds-checked and return 0 / undefined-coerced safely without OOB read!
  const wrapped = arenaUnsafeShiftMustKeepCheck(small, 0x1fffffff);
  if (wrapped !== 0 && !Number.isNaN(wrapped)) return -11;

  // Stride-4 pool for class field, global, and mutable local walkers: node 0 -> node 1 -> -1
  const p4 = new Int32Array([10, 20, 1, 0, 30, 40, -1, 0]);
  if (runClassWalk(p4, 0) !== 200) return -12;

  for (let i = 0; i < p4.length; i++) globalPool[i] = p4[i]!;
  if (walkGlobal(0) !== 100) return -13;

  const p2 = new Int32Array([5, 1, 0, 0, 7, -1, 0, 0]);
  if (walkLocalLet(p2, 0) !== 12) return -14;

  return 1000 + hop;
}
`;

    // 1) Native sanitized build (ASan + UBSan + RC audit).
    const nativeEntry = join(dir, "native_suite.ts");
    const nativeBin = join(dir, "native_suite");
    await writeFile(nativeEntry, `${sharedBody}\nconsole.log(runSuite());\n`);
    const nativeRes = await compile(nativeEntry, {
      outDir: dir,
      outPath: nativeBin,
      sanitize: true,
    });
    expect(nativeRes.ok, JSON.stringify(nativeRes.diagnostics)).toBe(true);
    const { stdout } = await execFileAsync(nativeBin, [], {
      env: { ...process.env, SCR_RC_AUDIT: "1", UBSAN_OPTIONS: "halt_on_error=1" },
    });
    expect(stdout.trim()).toBe("1099");

    // 2) Freestanding wasm32 build and execution.
    const wasmEntry = join(dir, "wasm_suite.ts");
    const wasmOut = join(dir, "wasm_suite.wasm");
    await writeFile(wasmEntry, sharedBody);
    const wasmRes = await compile(wasmEntry, {
      target: "wasm32",
      outputKind: "wasm",
      outDir: dir,
      outPath: wasmOut,
    });
    expect(wasmRes.ok, JSON.stringify(wasmRes.diagnostics)).toBe(true);
    const mod = new WebAssembly.Module(new Uint8Array(await readFile(wasmOut)));
    expect(WebAssembly.Module.imports(mod)).toEqual([]);
    const inst = new WebAssembly.Instance(mod);
    const { runSuite } = inst.exports as { runSuite: () => number };
    expect(runSuite()).toBe(1099);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}, 120_000);
