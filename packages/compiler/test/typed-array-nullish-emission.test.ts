import { execFile } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { expect, test } from "vitest";
import { compile, deserializeModule, validateModule } from "../src/index.js";
import { emitLlvmModule } from "../src/backend/llvm/emitter.js";

const execFileAsync = promisify(execFile);

const SOURCE = `
let fallbackRuns = 0;
function lazyFallback(v: number): number {
  fallbackRuns++;
  return v;
}

function readI32(a: Int32Array, i: number): number {
  return a[i] ?? -1;
}
function readU32(a: Uint32Array, i: number): number {
  return a[i] ?? 0;
}
function readU8(a: Uint8Array, i: number): number {
  return a[i] ?? 255;
}
function readI8(a: Int8Array, i: number): number {
  return a[i] ?? -128;
}
function readI16(a: Int16Array, i: number): number {
  return a[i] ?? -7;
}
function readU16(a: Uint16Array, i: number): number {
  return a[i] ?? 999;
}
function readF32(a: Float32Array, i: number): number {
  return a[i] ?? -5;
}
function readF64(a: Float64Array, i: number): number {
  return a[i] ?? -99;
}
function readLazy(a: Int32Array, i: number): number {
  return a[i] ?? lazyFallback(777);
}
function readLocal(a: Int32Array, i: number): number {
  const v = a[i];
  return v ?? -1;
}

const i32 = new Int32Array([0, -42, 2147483647]);
const u32 = new Uint32Array([0, 4294967295]);
const u8 = new Uint8Array([0, 42, 255]);
const i8 = new Int8Array([0, -1, 127]);
const i16 = new Int16Array([0, -32768, 32767]);
const u16 = new Uint16Array([0, 65535]);
const f32 = new Float32Array([0, -0, NaN, 1.5]);
const f64 = new Float64Array([0, -0, NaN, 3.25]);

console.log(
  "i32:",
  readI32(i32, 0),
  readI32(i32, 1),
  readI32(i32, 2),
  readI32(i32, -1),
  readI32(i32, 3),
  readI32(i32, 1.5),
  readI32(i32, NaN),
  readI32(i32, -0),
);
console.log(
  "u32:",
  readU32(u32, 0),
  readU32(u32, 1),
  readU32(u32, -1),
  readU32(u32, 2),
);
console.log(
  "u8:",
  readU8(u8, 0),
  readU8(u8, 1),
  readU8(u8, -1),
  readU8(u8, 3),
);
console.log("i8:", readI8(i8, 0), readI8(i8, 1), readI8(i8, 5));
console.log("i16:", readI16(i16, 0), readI16(i16, 1), readI16(i16, -2));
console.log("u16:", readU16(u16, 0), readU16(u16, 1), readU16(u16, 2));
console.log(
  "f32:",
  readF32(f32, 0),
  Object.is(readF32(f32, 1), -0),
  Number.isNaN(readF32(f32, 2)),
  readF32(f32, 3),
  readF32(f32, -1),
  readF32(f32, 4),
);
console.log(
  "f64:",
  readF64(f64, 0),
  Object.is(readF64(f64, 1), -0),
  Number.isNaN(readF64(f64, 2)),
  readF64(f64, 3),
  readF64(f64, -1),
  readF64(f64, 4),
);
console.log(
  "lazy:",
  readLazy(i32, 0),
  fallbackRuns,
  readLazy(i32, 9),
  fallbackRuns,
  readLocal(i32, 0),
  readLocal(i32, 9),
);
`;

function functionBody(llvm: string, name: string): string {
  const match = llvm.match(new RegExp(`define [^@]*@sc_bf_${name}(?:\\.i32)?[\\s\\S]*?\\n\\}`));
  if (!match) throw new Error(`missing function sc_bf_${name} in emitted LLVM`);
  return match[0];
}

test("TypedArray[idx] ?? fallback lowers without scr_union_new under noUncheckedIndexedAccess and matches Node", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-ta-nullish-"));
  try {
    await writeFile(
      join(dir, "tsconfig.json"),
      JSON.stringify({
        compilerOptions: {
          strict: true,
          noUncheckedIndexedAccess: true,
          target: "ES2022",
          module: "ESNext",
        },
      }),
    );
    const entry = join(dir, "main.ts");
    const irPath = join(dir, "main.ir.json");
    const exePath = join(dir, "main");
    await writeFile(entry, SOURCE);

    const irRes = await compile(entry, { outDir: dir, outPath: irPath, outputKind: "ir" });
    if (!irRes.ok)
      throw new Error(irRes.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    const mod = deserializeModule(await readFile(irPath, "utf8"));
    expect(validateModule(mod)).toEqual([]);

    const checkedFns = [
      "readI32",
      "readU32",
      "readU8",
      "readI8",
      "readI16",
      "readU16",
      "readF32",
      "readF64",
      "readLazy",
      "readLocal",
    ];
    for (const debug of [false, true]) {
      const llvm = emitLlvmModule(mod, { debug });
      for (const name of checkedFns) {
        const body = functionBody(llvm, name);
        expect(body, `${name} (debug=${debug}) must not call scr_union_new`).not.toContain(
          "scr_union_new",
        );
        expect(body, `${name} (debug=${debug}) must not call %bytes.idxOr`).not.toContain(
          "bytes_idxOr",
        );
      }
    }

    const exeRes = await compile(entry, {
      outDir: dir,
      outPath: exePath,
      outputKind: "exe",
      optimization: "release",
      sanitize: process.env["SCRIPTC_SAN"] === "1",
    });
    if (!exeRes.ok)
      throw new Error(exeRes.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));

    const [{ stdout: nodeOut }, { stdout: nativeOut }] = await Promise.all([
      execFileAsync(process.execPath, [entry], { encoding: "utf8" }),
      execFileAsync(exePath, [], { encoding: "utf8" }),
    ]);
    expect(nativeOut).toBe(nodeOut);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
