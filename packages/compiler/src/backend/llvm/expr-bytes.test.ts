import { execFileSync } from "node:child_process";
import { mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { expect, test } from "vitest";
import { compile } from "../../index.js";

test("statement-position TypedArray.fill emits @llvm.memset / inline loop with zero RC retain/release and exact JS semantics", async () => {
  const source = `
import { Buffer } from "node:buffer";
import type { Int32, NoThrow } from "@scriptc/types";

export function zeroPrefixU8(dst: Uint8Array, n: Int32): NoThrow<void> {
  if (n >= 0 && n <= dst.length) {
    dst.fill(0, 0, n);
  }
}

export function fillWholeU8(dst: Uint8Array): NoThrow<void> {
  dst.fill(0);
}

export function fillRangeU8(dst: Uint8Array, v: Int32, s: Int32, e: Int32): NoThrow<void> {
  dst.fill(v, s, e);
}

export function fillDoubleBoundsU8(dst: Uint8Array, v: number, s: number, e: number): NoThrow<void> {
  dst.fill(v, s, e);
}

export function fillClampedU8c(dst: Uint8ClampedArray, v: number, s: Int32, e: Int32): NoThrow<void> {
  dst.fill(v, s, e);
}

export function zeroI32(dst: Int32Array, n: Int32): NoThrow<void> {
  if (n >= 0 && n <= dst.length) {
    dst.fill(0, 0, n);
  }
}

export function fillValI32(dst: Int32Array, v: Int32, s: Int32, e: Int32): NoThrow<void> {
  dst.fill(v, s, e);
}

export function fillF64(dst: Float64Array, v: number, s: Int32, e: Int32): NoThrow<void> {
  dst.fill(v, s, e);
}

export function fillRetU8(dst: Uint8Array, v: Int32, n: Int32): NoThrow<Uint8Array> {
  return dst.fill(v, 0, n);
}

export function fillBufZero(buf: Buffer): void {
  buf.fill(0);
}

export function fillBufRange(buf: Buffer, v: Int32, s: Int32, e: Int32): void {
  buf.fill(v, s, e);
}

const u8 = new Uint8Array([1, 2, 3, 4, 5, 6]);
zeroPrefixU8(u8, 3);
const r1 = Array.from(u8).join(",");

fillRangeU8(u8, 0x1ab, -3, -1);
const r2 = Array.from(u8).join(",");

fillRangeU8(u8, 9, 4, 2);
fillRangeU8(u8, 9, -99, -50);
fillRangeU8(u8, 9, 50, 99);
const r3 = Array.from(u8).join(",");

fillDoubleBoundsU8(u8, 7, NaN, 2.9);
fillDoubleBoundsU8(u8, 8, -2.9, Infinity);
const r4 = Array.from(u8).join(",");

fillWholeU8(u8);
const r5 = Array.from(u8).join(",");

const empty = new Uint8Array(0);
zeroPrefixU8(empty, 0);
fillWholeU8(empty);
new Uint8Array(4).fill(5);

const ret = fillRetU8(u8, 42, 2);
const r6 = (ret === u8) + ":" + Array.from(u8).join(",");

const clamped = new Uint8ClampedArray([10, 20, 30, 40]);
fillClampedU8c(clamped, 300, 0, 2);
fillClampedU8c(clamped, -5, 2, 3);
fillClampedU8c(clamped, 2.5, 3, 4);
const r7 = Array.from(clamped).join(",");

const i32 = new Int32Array([11, 22, 33, 44]);
zeroI32(i32, 2);
fillValI32(i32, -7, 2, 4);
const r8 = Array.from(i32).join(",");

const f64 = new Float64Array([1, 2, 3]);
fillF64(f64, 0, 0, 1);
fillF64(f64, -0, 1, 2);
fillF64(f64, 3.5, 2, 3);
const r9 = Object.is(f64[0], 0) + ":" + Object.is(f64[1], -0) + ":" + f64[2];

const buf = Buffer.from([1, 2, 3, 4]);
fillBufRange(buf, 9, 1, 3);
const r10 = Array.from(buf).join(",");
fillBufZero(buf);
const r11 = Array.from(buf).join(",");

let bufOob = "none";
try {
  fillBufRange(buf, 1, 0, 99);
} catch (err) {
  bufOob = err instanceof RangeError ? "RangeError" : "other";
}

console.log([r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, bufOob].join("|"));
`;
  const dir = await mkdtemp(join(tmpdir(), "scriptc-bytes-fill-"));
  try {
    await symlink(resolve(process.cwd(), "node_modules"), join(dir, "node_modules"));
    const entry = join(dir, "main.ts");
    const llPath = join(dir, "main.ll");
    const binPath = join(dir, "main");
    await writeFile(entry, source);

    const llRes = await compile(entry, {
      outDir: dir,
      outPath: llPath,
      outputKind: "llvm",
      keepExports: true,
    });
    expect(llRes.ok).toBe(true);
    const ll = await readFile(llPath, "utf8");

    const fnIr = (name: string): string => {
      const m = new RegExp(`^define [^\\n]*@sc_b?f_${name}(?:\\.i32)?\\([^]*?^}`, "m").exec(ll);
      expect(m, `missing LLVM IR for ${name}`).toBeTruthy();
      return m![0];
    };

    for (const name of [
      "zeroPrefixU8",
      "fillWholeU8",
      "fillRangeU8",
      "fillDoubleBoundsU8",
      "fillClampedU8c",
      "zeroI32",
      "fillBufZero",
    ]) {
      const ir = fnIr(name);
      expect(ir).toContain("@llvm.memset");
      expect(ir).not.toContain("@scr_bytes_retain");
      expect(ir).not.toContain("@scr_bytes_release");
      expect(ir).not.toContain("@scr_bytes_fill_elem");
    }

    for (const name of ["fillValI32", "fillF64"]) {
      const ir = fnIr(name);
      expect(ir).not.toContain("@scr_bytes_retain");
      expect(ir).not.toContain("@scr_bytes_release");
      expect(ir).not.toContain("@scr_bytes_fill_elem");
    }

    // Returning the receiver keeps the single retain for the owned return value,
    // without calling @scr_bytes_fill_elem or releasing.
    const retIr = fnIr("fillRetU8");
    expect(retIr).toContain("@llvm.memset");
    expect(retIr).not.toContain("@scr_bytes_fill_elem");
    expect(retIr).not.toContain("@scr_bytes_release");

    // Buffer.fill with bounds checks still lowers the fast path to @llvm.memset
    // with zero RC calls on the fast path.
    const bufRangeIr = fnIr("fillBufRange");
    expect(bufRangeIr).toContain("@llvm.memset");
    expect(bufRangeIr).not.toContain("@scr_bytes_retain");

    const binRes = await compile(entry, {
      outDir: dir,
      outPath: binPath,
      keepExports: true,
      sanitize: process.env["SCRIPTC_SAN"] === "1",
    });
    expect(binRes.ok).toBe(true);
    const out = execFileSync(binPath, { encoding: "utf8", timeout: 10000 }).trim();
    expect(out).toBe(
      [
        "0,0,0,4,5,6",
        "0,0,0,171,171,6",
        "0,0,0,171,171,6",
        "7,7,0,171,8,8",
        "0,0,0,0,0,0",
        "true:42,42,0,0,0,0",
        "255,255,0,2",
        "0,0,-7,-7",
        "true:true:3.5",
        "1,9,9,4",
        "0,0,0,0",
        "RangeError",
      ].join("|"),
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}, 30000);
