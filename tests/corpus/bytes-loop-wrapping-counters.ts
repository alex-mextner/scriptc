// Typed-array loops whose counter steps by `i = (i + k) | 0` and whose index
// may be `(base + i) | 0`. Where the counter's steps and the index stay
// int32s and in bounds, the loop runs without per-element checks; the inputs
// below also take every other way out: a limit past 2^31 - k, so that the
// counter wraps; a negative start; an end past the receiver; a base whose
// sum passes 2^31 and wraps to a negative index; a zero-trip loop; a
// descending index; and a receiver rebound in the body.
import type { Int32 } from "@scriptc/types";

function scan(members: Uint32Array, start: number, end: number): number {
  let prev = members[start] & 0xffff;
  let same = 1;
  let runs = 1;
  for (let i = (start + 1) | 0; i < end; i = (i + 1) | 0) {
    const low = members[i] & 0xffff;
    const d = (low - prev) | 0;
    if (d !== 1) runs = (runs + 1) | 0;
    if (d !== 3) same = 0;
    prev = low;
  }
  return runs * 2 + same;
}

function scanInclusive(members: Uint32Array, start: number, last: number): number {
  let sum = 0;
  for (let i = start | 0; i <= last; i = (i + 3) | 0) sum = (sum + members[i]) | 0;
  return sum;
}

function fill(out: Uint8Array, base: Int32, n: Int32, value: number): void {
  for (let i: Int32 = 0; i < n; i = (i + 1) | 0) out[(base + i) | 0] = value;
}

function fillDown(out: Uint8Array, top: Int32, n: Int32): void {
  for (let i: Int32 = 0; i < n; i = (i + 1) | 0) out[(top - i) | 0] = 9;
}

// Near 2^31 the counter wraps to -2^31; the loop stops after `count` steps.
function wrapsAround(members: Uint32Array, start: number, end: number, count: number): string {
  const seen: number[] = [];
  for (let i = start | 0; i < end; i = (i + 1) | 0) {
    seen.push(i, members[i & 7] ?? -1, members[i] ?? -1);
    if (seen.length >= count * 3) break;
  }
  return seen.join(",");
}

function rebinds(a: Uint8Array, b: Uint8Array, n: number): number {
  let view = a;
  let sum = 0;
  for (let i = 0; i < n; i = (i + 1) | 0) {
    sum += view[i] ?? 100;
    if (i === 2) view = b;
  }
  return sum;
}

function bytesOf(out: Uint8Array): string {
  let h = 0;
  for (let i = 0; i < out.length; i++) h = (Math.imul(h, 31) + out[i]) >>> 0;
  return `${out.length}:${h}:${out.slice(0, 12).join(" ")}`;
}

const members = new Uint32Array(64);
for (let i = 0; i < members.length; i++) members[i] = 5 + i * 3 + (i % 7 === 0 ? 1 : 0);

console.log("scan", scan(members, 0, 64), scan(members, 4, 40), scan(members, 10, 11));
console.log("scan past end", scan(members, 50, 80), scan(members, 60, 70.5));
console.log("scan negative start", scan(members, -3, 6));
console.log("scan fractional end", scan(members, 0, 20.5), scan(members, 0, NaN));
console.log("inclusive", scanInclusive(members, 0, 63), scanInclusive(members, 1, 64));
console.log("inclusive past end", scanInclusive(members, 50, 70));

const out = new Uint8Array(40);
fill(out, 0, 40, 1);
console.log("fill all", bytesOf(out));
fill(out, 5, 10, 2);
console.log("fill middle", bytesOf(out));
fill(out, 35, 10, 3);
console.log("fill past end", bytesOf(out));
fill(out, -4, 8, 4);
console.log("fill negative base", bytesOf(out));
fill(out, 2147483646, 4, 5);
console.log("fill wrapping base", bytesOf(out));
fill(out, 0, 0, 6);
fill(out, 3, -5, 6);
console.log("fill zero trip", bytesOf(out));
fillDown(out, 39, 40);
console.log("fill down", bytesOf(out));
fillDown(out, 5, 10);
console.log("fill down below zero", bytesOf(out));
fillDown(out, -2147483647, 3);
console.log("fill down wrapping", bytesOf(out));

console.log("wraps", wrapsAround(members, 2147483645, 2147483650, 6));
console.log("wraps at ceiling", wrapsAround(members, 2147483645, 2147483648, 6));
console.log("no wrap", wrapsAround(members, 2147483640, 2147483647, 3));

const a = new Uint8Array([1, 2, 3, 4, 5, 6]);
const b = new Uint8Array([10, 20, 30, 40]);
console.log("rebinds", rebinds(a, b, 6), rebinds(a, b, 3));
