import { expect, test } from "vitest";
import { check, messages } from "./nothrow-compile.js";

const head = `import type { NoThrow, UInt64 } from "@scriptc/types";
`;

// A UInt64 divisor whose own form excludes zero needs no zero check: a
// non-zero literal, an `x | C` with C a non-zero literal, or a local written
// once, at its declaration, from such a form. The division cannot throw.
test.each([
  ["a non-zero literal", `function f(a: UInt64): NoThrow<UInt64> { return a % 10n; }`, "f(23n)"],
  [
    "a direct literal past 64 bits, which divides at full width",
    `function f(a: bigint): NoThrow<bigint> { return a / 0x10000000000000000n; }`,
    "f(3n * 0x10000000000000000n)",
  ],
  [
    "an or with a non-zero literal",
    `function f(a: UInt64, b: UInt64): NoThrow<UInt64> { return a % (b | 1n); }`,
    "f(23n, 4n)",
  ],
  [
    "a const local from an or with a non-zero literal",
    `function f(a: UInt64, b: UInt64): NoThrow<UInt64> {
  const d: UInt64 = (b & 0xffffn) | 0x10000n;
  return a / d;
}`,
    "f(1000000n, 3n)",
  ],
])(
  "a UInt64 division by a divisor whose form excludes zero cannot throw: %s",
  async (_name, declarations, call) => {
    const result = await check(`${head}${declarations}\nconsole.log(String(${call}));\n`);
    expect(messages(result)).toEqual([]);
  },
);

test.each([
  [
    "a parameter",
    `function f(a: UInt64, b: UInt64): NoThrow<UInt64> { return a % b; }`,
    "f(23n, 4n)",
  ],
  [
    "a local the function writes again",
    `function f(a: UInt64, b: UInt64): NoThrow<UInt64> {
  let d: UInt64 = b | 1n;
  d = b;
  return a / d;
}`,
    "f(23n, 4n)",
  ],
  [
    "a const local whose literal has zero low 64 bits",
    `function f(a: UInt64): NoThrow<UInt64> {
  const d: UInt64 = 0x10000000000000000n;
  return a / d;
}`,
    "f(23n)",
  ],
  [
    "an or with a literal whose low 64 bits are zero",
    `function f(a: UInt64, b: UInt64): NoThrow<UInt64> {
  const d: UInt64 = b | 0x10000000000000000n;
  return a / d;
}`,
    "f(23n, 0n)",
  ],
  [
    "an and with a literal",
    `function f(a: UInt64, b: UInt64): NoThrow<UInt64> { return a % (b & 1n); }`,
    "f(23n, 4n)",
  ],
])(
  "a UInt64 division by a divisor that may be zero still throws: %s",
  async (_name, declarations, call) => {
    const result = await check(`${head}${declarations}\nconsole.log(String(${call}));\n`);
    expect(messages(result)).toEqual([
      expect.stringMatching(/^SC7001: 'f' is declared NoThrow but may throw/),
    ]);
  },
);
