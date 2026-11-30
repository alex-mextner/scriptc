// Module bindings declared UInt64. Only the ones stored once from an
// in-range literal (U64_ZERO, U64_MASK) have a word the compiler may use in
// place of a read; the others always read the BigInt they hold.
import type { UInt64 } from "@scriptc/types";

export const U64_ZERO: UInt64 = 0n;
export const U64_MASK: UInt64 = 0xffffffffffffffffn;
export const NEG: UInt64 = -1n;
export const WIDE: UInt64 = 0x10000000000000000n;
export const NARROW: UInt64 = BigInt.asUintN(64, -1n);
export let moving: UInt64 = 1n;

export function lower(): void {
  moving = moving - 2n;
}