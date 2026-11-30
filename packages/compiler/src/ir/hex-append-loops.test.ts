import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { compile, deserializeModule } from "../index.js";
import { encodeHexAppendLoops } from "./hex-append-loops.js";
import type { IrFunction, IrModule } from "./ir.js";
import { everyStmtList } from "./traverse.js";
import { validateModule } from "./validate.js";

async function lower(source: string): Promise<IrModule> {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-hex-append-"));
  try {
    const entry = join(dir, "main.ts");
    const outPath = join(dir, "main.ir.json");
    await writeFile(entry, source);
    const result = await compile(entry, {
      outDir: dir,
      outPath,
      outputKind: "ir",
    });
    if (!result.ok)
      throw new Error(result.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    return deserializeModule(await readFile(outPath, "utf8"));
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

const fn = (mod: IrModule, name: string): IrFunction => mod.functions.find((f) => f.name === name)!;

/** A function's loops and encoder calls, in order: `for`, and `toString/<args>`. */
function shape(f: IrFunction): string[] {
  const out: string[] = [];
  everyStmtList(f.body, {
    stmt: (s) => {
      if (s.kind === "for") out.push("for");
      return true;
    },
    expr: (e) => {
      if (e.kind === "bytesIntrinsic" && e.method === "toString")
        out.push(`toString/${e.args.length}`);
      return true;
    },
  });
  return out;
}

const ENCODERS = `
const HEX_CHARS = "0123456789abcdef";
const HEX_LOWER = "0123456789abcdef";

function bytesToHex(bytes: Uint8Array): string {
  let out = "";
  const n = bytes.length | 0;
  for (let i = 0; i < n; i = (i + 1) | 0) {
    const b = bytes[i] | 0;
    out += HEX_CHARS[(b >>> 4) & 0xf];
    out += HEX_CHARS[b & 0xf];
  }
  return out;
}

function hexEncode(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i = (i + 1) | 0) {
    const b = bytes[i] & 0xff;
    out += HEX_LOWER.charAt(b >>> 4);
    out += HEX_LOWER.charAt(b & 0x0f);
  }
  return out;
}

function pairOfDigits(bytes: Buffer): string {
  let out = "";
  const n = bytes.length;
  for (let i = 0; i < n; i++) {
    const b = bytes[i]!;
    out += "0123456789abcdef".charAt(b >> 4) + "0123456789abcdef".charAt(b & 15);
  }
  return out;
}

console.log(bytesToHex(new Uint8Array([1])), hexEncode(new Uint8Array([2])), pairOfDigits(Buffer.from([3])));
`;

test("a function appending each byte's two hex digits to an empty string returns the hex encoder's text", async () => {
  const mod = await lower(ENCODERS);
  const encoded = encodeHexAppendLoops(mod);
  // `bytes.length | 0` truncates past 2^31 bytes: the encoder reads the
  // prefix the counter reaches.
  expect(shape(fn(encoded, "bytesToHex"))).toEqual(["toString/3"]);
  expect(shape(fn(encoded, "hexEncode"))).toEqual(["toString/1"]);
  expect(shape(fn(encoded, "pairOfDigits"))).toEqual(["toString/1"]);
  expect(validateModule(encoded)).toEqual([]);
});

test("a program with workers keeps its hex append loops", async () => {
  const mod = { ...(await lower(ENCODERS)), workers: true };
  expect(encodeHexAppendLoops(mod)).toBe(mod);
});

const REFUSED = `
const HEX = "0123456789abcdef";
const UPPER = "0123456789ABCDEF";
const SHORT = "0123456789abcde";
let reassigned = "0123456789abcdef";
function rebind(): void {
  reassigned = "fedcba9876543210";
}

// The controls: each function below differs from one of these in one
// condition.
function baseline(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i]!;
    out += HEX[b >>> 4];
    out += HEX[b & 15];
  }
  return out;
}

function countedBaseline(bytes: Uint8Array): string {
  let out = "";
  const n = bytes.length | 0;
  for (let i = 0; i < n; i++) {
    const b = bytes[i] | 0;
    out += HEX[b >>> 4];
    out += HEX[b & 15];
  }
  return out;
}
function upperTable(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i]!;
    out += UPPER[b >>> 4];
    out += UPPER[b & 15];
  }
  return out;
}

function shortTable(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i]!;
    out += SHORT[b >>> 4];
    out += SHORT[b & 15];
  }
  return out;
}

function reassignedTable(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i]!;
    out += reassigned[b >>> 4];
    out += reassigned[b & 15];
  }
  return out;
}

function lowFirst(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i]!;
    out += HEX[b & 15];
    out += HEX[b >>> 4];
  }
  return out;
}

function wrongMask(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i]!;
    out += HEX[b >>> 4];
    out += HEX[b & 7];
  }
  return out;
}

function wrongShift(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i]!;
    out += HEX[(b >>> 3) & 15];
    out += HEX[b & 15];
  }
  return out;
}

function fromOne(bytes: Uint8Array): string {
  let out = "";
  for (let i = 1; i < bytes.length; i++) {
    const b = bytes[i]!;
    out += HEX[b >>> 4];
    out += HEX[b & 15];
  }
  return out;
}

function shortCount(bytes: Uint8Array): string {
  let out = "";
  const n = bytes.length - 1;
  for (let i = 0; i < n; i++) {
    const b = bytes[i]!;
    out += HEX[b >>> 4];
    out += HEX[b & 15];
  }
  return out;
}

function mutableCount(bytes: Uint8Array): string {
  let out = "";
  let n = bytes.length | 0;
  for (let i = 0; i < n; i++) {
    const b = bytes[i]!;
    out += HEX[b >>> 4];
    out += HEX[b & 15];
  }
  return out;
}

function rebound(bytes: Uint8Array): string {
  let out = "";
  const n = bytes.length | 0;
  bytes = bytes.subarray(1);
  for (let i = 0; i < n; i++) {
    const b = bytes[i] | 0;
    out += HEX[b >>> 4];
    out += HEX[b & 15];
  }
  return out;
}

function prefixed(bytes: Uint8Array): string {
  let out = "0x";
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i]!;
    out += HEX[b >>> 4];
    out += HEX[b & 15];
  }
  return out;
}

function appendedTo(bytes: Uint8Array, out: string): string {
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i]!;
    out += HEX[b >>> 4];
    out += HEX[b & 15];
  }
  return out;
}

function captured(bytes: Uint8Array): string {
  let out = "";
  const peek = (): number => out.length;
  console.log(peek());
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i]!;
    out += HEX[b >>> 4];
    out += HEX[b & 15];
  }
  return out;
}

function logged(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i]!;
    console.log(b);
    out += HEX[b >>> 4];
    out += HEX[b & 15];
  }
  return out;
}

function counterIndexed(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i]!;
    out += HEX[b >>> 4];
    out += HEX[i & 15];
  }
  return out;
}

function counterAfter(bytes: Uint8Array): string {
  let out = "";
  for (var i = 0; i < bytes.length; i++) {
    const b = bytes[i]!;
    out += HEX[b >>> 4];
    out += HEX[b & 15];
  }
  console.log(i);
  return out;
}

function signedBytes(bytes: Int8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i]! & 0xff;
    out += HEX[b >>> 4];
    out += HEX[b & 15];
  }
  return out;
}

function wideElements(bytes: Uint16Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i]!;
    out += HEX[b >>> 4];
    out += HEX[b & 15];
  }
  return out;
}

const u8 = new Uint8Array([0, 171, 255]);
rebind();
console.log(
  baseline(u8), countedBaseline(u8), upperTable(u8), shortTable(u8), reassignedTable(u8), lowFirst(u8), wrongMask(u8),
  wrongShift(u8), fromOne(u8), shortCount(u8), mutableCount(u8), rebound(u8), prefixed(u8),
  appendedTo(u8, "x"), captured(u8), logged(u8), counterIndexed(u8), counterAfter(u8),
  signedBytes(new Int8Array([-1, 1])), wideElements(new Uint16Array([1, 256])),
);
`;

test("a loop whose table, nibbles, traversal, output or bindings differ keeps its appends", async () => {
  const mod = await lower(REFUSED);
  const encoded = encodeHexAppendLoops(mod);
  expect(shape(fn(encoded, "baseline"))).toEqual(["toString/1"]);
  expect(shape(fn(encoded, "countedBaseline"))).toEqual(["toString/3"]);
  for (const name of [
    "upperTable",
    "shortTable",
    "reassignedTable",
    "lowFirst",
    "wrongMask",
    "wrongShift",
    "fromOne",
    "shortCount",
    "mutableCount",
    "rebound",
    "prefixed",
    "appendedTo",
    "captured",
    "logged",
    "counterIndexed",
    "counterAfter",
    "signedBytes",
    "wideElements",
  ])
    expect(fn(encoded, name), name).toBe(fn(mod, name));
});
