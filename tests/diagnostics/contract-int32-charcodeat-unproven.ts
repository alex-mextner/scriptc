// A `charCodeAt` read whose index is not proven inside the string can be NaN, so an Int32 slot refuses it: each
// reported read needs a guard on the path or an explicit `| 0`.
import type { Int32 } from "@scriptc/types";

function unguarded(text: string, i: number): Int32 {
  const c: Int32 = text.charCodeAt(i);
  return c;
}

function lookahead(text: string): Int32 {
  const n: Int32 = text.length;
  let total: Int32 = 0;
  for (let i: Int32 = 0; i < n; i = (i + 1) | 0) {
    const c: Int32 = text.charCodeAt(i + 1);
    total = (total + c) | 0;
  }
  return total;
}

function otherString(text: string, other: string): Int32 {
  let total: Int32 = 0;
  for (let i: Int32 = 0; i < other.length; i = (i + 1) | 0) {
    const c: Int32 = text.charCodeAt(i);
    total = (total + c) | 0;
  }
  return total;
}

function reset(text: string, back: number): Int32 {
  let total: Int32 = 0;
  for (let i: Int32 = 0; i < text.length; i = (i + 1) | 0) {
    if (total > 100) i = back;
    const c: Int32 = text.charCodeAt(i);
    total = (total + c) | 0;
  }
  return total;
}

function shifted(hex: string): Int32 {
  let total: Int32 = 0;
  for (let i: Int32 = 0; i < hex.length >>> 1; i = (i + 1) | 0) {
    const c: Int32 = hex.charCodeAt(i << 1);
    total = (total + c) | 0;
  }
  return total;
}

// A write inside a later operand of the condition kills what the earlier operands proved.
function rewrittenInCondition(text: string, i: number): Int32 {
  if (i >= 0 && i < text.length && (i = text.length) >= 0) {
    const c: Int32 = text.charCodeAt(i);
    return c;
  }
  return -1;
}

// A huge step rounds, so adding and subtracting the same amount does not bring the index back.
function roundTrip(text: string): Int32 {
  let i = 1;
  if (i < text.length) {
    i = i + 9007199254740991;
    i = i - 9007199254740991;
    const c: Int32 = text.charCodeAt(i);
    return c;
  }
  return -1;
}

// A number with a fraction can round up when it steps, so the bound does not survive the step.
function fractional(text: string, i: number): Int32 {
  if (i >= 0 && i + 3 < text.length) {
    i = i + 1;
    const c: Int32 = text.charCodeAt(i + 2);
    return c;
  }
  return -1;
}

// Nothing is proven for an index that is not known to be an integer: for i = 1.9999999999999998 the guard below is true
// and i + 2 rounds to 4, so the read is NaN, not a code unit.
function rearranged(text: string, i: number): Int32 {
  if (i >= 0 && i - 2 < text.length - 4) {
    const c: Int32 = text.charCodeAt(i + 2);
    return c;
  }
  return -1;
}

console.log(unguarded("ab", 1), lookahead("ab"), otherString("ab", "cd"), reset("ab", 0), shifted("ab"));
console.log(rewrittenInCondition("ab", 1));
console.log(roundTrip("ab"), fractional("abcdef", 0.5));
console.log(rearranged("abcd", 1.9999999999999998));
