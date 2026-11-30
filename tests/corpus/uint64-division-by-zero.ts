// A UInt64 division or remainder by a run-time zero throws Node's RangeError,
// which the caller's `try` catches like any other error.
import type { UInt64 } from "@scriptc/types";
function div(a: UInt64, d: UInt64): UInt64 {
  return a / d;
}
function rem(a: UInt64, d: UInt64): UInt64 {
  return a % d;
}
function runDiv(n: number): string {
  try {
    return String(div(5n, BigInt(n)));
  } catch (e) {
    return `threw ${(e as Error).name}: ${(e as Error).message}`;
  }
}
function runRem(n: number): string {
  try {
    return String(rem(7n, BigInt(n)));
  } catch (e) {
    return `threw ${(e as Error).name}: ${(e as Error).message}`;
  }
}
const zero = process.argv.length - 2;
console.log(runDiv(zero), runDiv(zero + 2));
console.log(runRem(zero), runRem(zero + 4));
