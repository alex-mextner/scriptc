import { expect, test } from "vitest";
import { check, messages } from "./nothrow-compile.js";

const head = `import type { Int32, NoThrow } from "@scriptc/types";
`;

// `new Uint8Array(n)` throws a RangeError for a negative size and for one above the target's limit:
// the wasm32 runtime refuses a length above SIZE_MAX / 8 = 0x1fffffff, and a NoThrow contract holds
// on every target.
test.each([
  [
    "a literal size",
    `function make(): NoThrow<Uint8Array> { return new Uint8Array(16); }`,
    "make().length",
  ],
  [
    "the longest length every target allocates",
    `function make(): NoThrow<Uint8Array> { return new Uint8Array(0x1fffffff); }`,
    "make().length",
  ],
  [
    "a module constant written once by a constant expression",
    `const FIXED: Int32 = 64 * 1024;
function make(): NoThrow<Uint8Array> { return new Uint8Array(FIXED); }`,
    "make().length",
  ],
  [
    "a string length bounded by a guard",
    `function make(text: string): NoThrow<Uint8Array> {
  const n: Int32 = text.length | 0;
  if (n > 4096) return new Uint8Array(0);
  return new Uint8Array(n);
}`,
    'make("abc").length',
  ],
])(
  "a typed-array size the analysis bounds by the target limit cannot throw: %s",
  async (_name, declarations, call) => {
    const result = await check(`${head}${declarations}\nconsole.log(${call});\n`);
    expect(messages(result)).toEqual([]);
  },
);

test.each([
  [
    "an Int32 parameter",
    `function make(n: Int32): NoThrow<Uint8Array> { return new Uint8Array(n); }`,
    "make(4).length",
    "bytesNew",
  ],
  [
    "a string length no guard bounds",
    `function make(text: string): NoThrow<Uint8Array> { return new Uint8Array(text.length | 0); }`,
    'make("abc").length',
    "bytesNew",
  ],
  [
    "a literal above the longest length every target allocates",
    `function make(): NoThrow<Uint8Array> { return new Uint8Array(0x20000000); }`,
    "make().length",
    "bytesNew",
  ],
  [
    "a module binding some function rewrites",
    `let FIXED: Int32 = 64;
function reset(): void { FIXED = -1; }
function make(): NoThrow<Uint8Array> { return new Uint8Array(FIXED); }`,
    "(reset(), make().length)",
    "bytesNew",
  ],
  [
    "a read before the constant's own initialization",
    `function make(): NoThrow<Uint8Array> { return new Uint8Array(LATE); }
const early = make();
const LATE: Int32 = 64;`,
    "early.length",
    "intrinsic module\\.tdzCheck",
  ],
])(
  "a typed-array size the analysis cannot bound still throws: %s",
  async (_name, declarations, call, cause) => {
    const result = await check(`${head}${declarations}\nconsole.log(${call});\n`);
    expect(messages(result)).toEqual([
      expect.stringMatching(
        new RegExp(`^SC7001: 'make' is declared NoThrow but may throw: ${cause}`),
      ),
    ]);
  },
);

// A view built over a buffer checks its offset and length (alignment, bounds) whatever the
// function's contract: no check-free indexing proof covers a constructor.
test.each([
  [
    "a typed array over x.buffer",
    `function make(src: Uint8Array, off: number): CheckFree<NoThrow<Uint16Array>> {
  return new Uint16Array(src.buffer, off, 1);
}`,
    "make(new Uint8Array(8), 2).length",
    "bytesIntrinsic bufferView",
  ],
  [
    "a DataView over x.buffer",
    `function make(src: Uint8Array, off: number): CheckFree<NoThrow<DataView>> {
  return new DataView(src.buffer, off, 1);
}`,
    "make(new Uint8Array(8), 2).byteLength",
    "bytesIntrinsic dataViewNew",
  ],
])(
  "a view's construction over a buffer throws in a CheckFree function: %s",
  async (_name, declarations, call, cause) => {
    const result = await check(
      `import type { CheckFree, NoThrow } from "@scriptc/types";\n${declarations}\nconsole.log(${call});\n`,
    );
    expect(messages(result)).toEqual([
      expect.stringMatching(
        new RegExp(`^SC7001: 'make' is declared NoThrow but may throw: ${cause}`),
      ),
    ]);
  },
);
