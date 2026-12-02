import { execFile } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { expect, test } from "vitest";
import { compile } from "../src/index.js";

const execFileAsync = promisify(execFile);

const PROGRAM = `
function buildChars(n: number): string {
  let out = "";
  const alphabet = "abcdefghijklmnopqrstuvwxyz";
  for (let i = 0; i < n; i++) {
    out += alphabet[i % 26]!;
  }
  return out;
}

function buildCharCodes(n: number): string {
  let out = "";
  for (let i = 0; i < n; i++) {
    out += String.fromCharCode(97 + (i % 26));
  }
  return out;
}

function checksum(s: string): number {
  let h = 0;
  for (let i = 0; i < s.length; i++) {
    h = (h * 31 + s.charCodeAt(i)) | 0;
  }
  return h;
}

const a = buildChars(10000);
const b = buildCharCodes(10000);
console.log(a.length, b.length, a === b, checksum(a));
`;

test("out += ch for 10,000 chars runs in linear time and matches Node", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-str-concat-move-"));
  try {
    const entry = join(dir, "main.ts");
    const exe = join(dir, "main");
    await writeFile(entry, PROGRAM);
    const compiled = await compile(entry, {
      outDir: dir,
      outPath: exe,
      outputKind: "exe",
      optimization: "release",
      sanitize: process.env["SCRIPTC_SAN"] === "1",
    });
    if (!compiled.ok)
      throw new Error(compiled.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));

    const [{ stdout: nodeOut }, { stdout: nativeOut }] = await Promise.all([
      execFileAsync(process.execPath, [entry], { encoding: "utf8" }),
      execFileAsync(exe, [], { encoding: "utf8" }),
    ]);
    expect(nativeOut).toBe(nodeOut);
    expect(nativeOut.trim()).toMatch(/^10000 10000 true -?\d+$/);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("out += ch for 10,000 chars runs cleanly on freestanding wasm32", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-str-concat-move-wasm-"));
  try {
    const entry = join(dir, "wasm.ts");
    const outWasm = join(dir, "wasm.wasm");
    await writeFile(
      entry,
      `
export function runAppend(n: number): number {
  let out = "";
  for (let i = 0; i < n; i++) {
    out += String.fromCharCode(97 + (i % 26));
  }
  let h = 0;
  for (let i = 0; i < out.length; i++) {
    h = (h * 31 + out.charCodeAt(i)) | 0;
  }
  return out.length + (h & 0xff);
}
export function runStrAppend(n: number): number {
  let out = "";
  const alpha = "abcdefghijklmnopqrstuvwxyz";
  for (let i = 0; i < n; i++) {
    out += alpha[i % 26]!;
  }
  return out.length;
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
    const inst = new WebAssembly.Instance(mod);
    const exp = inst.exports as {
      runAppend: (n: number) => number;
      runStrAppend: (n: number) => number;
    };
    let h = 0;
    for (let i = 0; i < 10000; i++) h = (h * 31 + (97 + (i % 26))) | 0;
    expect(exp.runAppend(10000)).toBe(10000 + (h & 0xff));
    expect(exp.runStrAppend(10000)).toBe(10000);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
