// ReadonlyUint8Array (@scriptc/types): a Uint8Array seen through its length,
// byte length and elements alone. A Uint8Array passes where one is expected,
// and the view reads the same bytes: a write through the Uint8Array shows
// through every view of it. Node sees the same object: the annotation is
// erased.
import type { ReadonlyUint8Array } from "@scriptc/types";

function sum(bytes: ReadonlyUint8Array): number {
  let total = 0;
  for (let i = 0; i < bytes.length; i++) total += bytes[i]!;
  return total;
}

function hex(bytes: ReadonlyUint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i++) out += bytes[i]!.toString(16).padStart(2, "0");
  return out;
}

function equal(a: ReadonlyUint8Array, b: ReadonlyUint8Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

type Key = ReadonlyUint8Array;

interface Entry {
  readonly key: Key;
  readonly size: number;
}

function entryOf(key: Key): Entry {
  return { key, size: key.length };
}

class Digest {
  readonly bytes: ReadonlyUint8Array;
  constructor(bytes: ReadonlyUint8Array) {
    this.bytes = bytes;
  }
}

function first(views: readonly ReadonlyUint8Array[]): number {
  return views.length === 0 ? -1 : (views[0]![0] ?? -1);
}

const entry = entryOf(new Uint8Array([5, 6]));
console.log(entry.size, hex(entry.key), first([entry.key, new Uint8Array(1)]), first([]));

const owned = new Uint8Array([1, 2, 3, 250]);
const view: ReadonlyUint8Array = owned;
console.log(sum(view), view.length, view.byteLength, hex(view));
console.log(view[4] === undefined, view[0]);

owned[0] = 9;
console.log(sum(view), hex(view));

// A view type, not a capability: the value is the Uint8Array it views.
function recover(bytes: ReadonlyUint8Array): number {
  if (bytes instanceof Uint8Array) bytes[1] = 8;
  return bytes[1]!;
}
console.log(recover(view), owned[1], hex(view));

const tail = owned.subarray(2);
console.log(hex(tail), tail.byteLength, equal(tail, owned.subarray(2)), equal(tail, view));

const digest = new Digest(new Uint8Array(32).fill(7));
console.log(digest.bytes.length, sum(digest.bytes));

const copy = Uint8Array.from(view);
copy[1] = 0;
console.log(hex(copy), hex(view), equal(copy, view));
