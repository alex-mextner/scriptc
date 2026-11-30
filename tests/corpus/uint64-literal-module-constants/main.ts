// UInt64 module constants imported from another module: the word reads in
// the digit loop and the mask must compute what Node computes, a read that
// wants the BigInt sees the value the initializer stored, and bindings
// without a word (a negative or wider literal, a narrowing, a binding
// assigned again) keep their BigInt semantics. `import type` is erased:
// Node never loads the package.
import type { UInt64 } from "@scriptc/types";
import { NARROW, NEG, U64_MASK, U64_ZERO, WIDE, lower, moving } from "./words.ts";

function digits(key: string): UInt64 {
  let acc: UInt64 = U64_ZERO;
  for (let i = 0; i < key.length; i++) acc = acc * 10n + BigInt((key.charCodeAt(i) - 48) | 0);
  return acc;
}

function wrap(lo: number, hi: number): UInt64 {
  if (lo < 0) return U64_ZERO;
  return (BigInt(lo >>> 0) | (BigInt(hi >>> 0) << 32n)) & U64_MASK;
}

function halfNeg(): UInt64 {
  return NEG / 2n;
}

function halfWide(): UInt64 {
  return WIDE / 2n;
}

function halfNarrow(): UInt64 {
  return NARROW / 2n;
}

function halfMoving(): UInt64 {
  return moving / 2n;
}

function mask(): bigint {
  return U64_MASK;
}

let sum: UInt64 = U64_ZERO;
for (const key of ["0", "7", "4294967294", "18446744073709551615"]) {
  const value = digits(key);
  sum = (sum + value) & U64_MASK;
  console.log(key, String(value));
}
console.log("sum", String(sum));
console.log("wrap", String(wrap(-1, 0)), String(wrap(0xdeadbeef, 0xcafef00d | 0)), String(wrap(7, -1)));
console.log("half", String(halfNeg()), String(halfWide()), String(halfNarrow()), String(halfMoving()));
lower();
console.log("moved", String(moving), String(halfMoving()));
const boxed: bigint[] = [U64_ZERO, U64_MASK];
console.log("boxed", typeof U64_ZERO, String(mask()), mask() === 0xffffffffffffffffn, String(boxed[0]), String(boxed[1]));