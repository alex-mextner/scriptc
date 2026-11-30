// Exact byte windows of a Uint8Array, `new DataView(a.buffer, a.byteOffset,
// a.byteLength)`: reads and writes share the array's memory, offsets follow
// a subarray or a SharedArrayBuffer view, a bad offset throws the DataView
// RangeError, and a window whose identity is observed, kept or passed where
// it may be kept stays a view of its own. Constructor arguments evaluate in
// order: the receiver's buffer is chosen before a later argument runs.
// Node is the oracle.

function lane(view: DataView, at: number): number {
  return view.getUint32(at, true);
}

function mix(view: DataView): number {
  let h = view.byteLength;
  for (let at = 0; at + 4 <= view.byteLength; at += 4)
    h = (Math.imul(h, 31) + lane(view, at)) >>> 0;
  return h;
}

function probeOf(key: Uint8Array): number {
  const view = new DataView(key.buffer, key.byteOffset, key.byteLength);
  return (mix(view) ^ view.getUint16(0, false)) >>> 0;
}

function wideOf(key: Uint8Array): number {
  const view = new DataView(key.buffer, key.byteOffset, key.byteLength);
  return Number(view.getBigUint64(0, true)) + view.getUint8(1.5);
}

function stamp(key: Uint8Array, value: number): void {
  const view = new DataView(key.buffer, key.byteOffset, key.byteLength);
  view.setUint32(0, value, true);
  view.setBigUint64(4, 0x0102030405060708n, false);
}

function placeOf(key: Uint8Array): string {
  const view = new DataView(key.buffer, key.byteOffset, key.byteLength);
  return `${view.byteOffset} ${view.byteLength} ${view.buffer === key.buffer}`;
}

function rebound(key: Uint8Array): number {
  let source = key;
  const view = new DataView(source.buffer, source.byteOffset, source.byteLength);
  source = new Uint8Array([9, 9, 9, 9]);
  return view.getUint8(0) * 100 + source[0]!;
}

function outOfRange(key: Uint8Array): number {
  const view = new DataView(key.buffer, key.byteOffset, key.byteLength);
  return view.getUint32(key.byteLength - 2, true);
}

function sameAs(key: Uint8Array): boolean {
  const view = new DataView(key.buffer, key.byteOffset, key.byteLength);
  return (view as unknown) === (key as unknown);
}

function kept(key: Uint8Array): DataView {
  const view = new DataView(key.buffer, key.byteOffset, key.byteLength);
  return view;
}

const held: DataView[] = [];
function hold(view: DataView): number {
  held.push(view);
  return view.byteLength;
}

function stored(key: Uint8Array): number {
  const view = new DataView(key.buffer, key.byteOffset, key.byteLength);
  return hold(view);
}

function captured(key: Uint8Array): () => number {
  const view = new DataView(key.buffer, key.byteOffset, key.byteLength);
  return () => view.getUint8(0);
}

function shown(key: Uint8Array): boolean {
  const view = new DataView(key.buffer, key.byteOffset, key.byteLength);
  return ArrayBuffer.isView(view);
}

function shifted(key: Uint8Array): number {
  const view = new DataView(key.buffer, key.byteOffset + 1, key.byteLength - 1);
  return view.getUint8(0) + view.byteOffset;
}

function words(values: Uint16Array): number {
  const view = new DataView(values.buffer, values.byteOffset, values.byteLength);
  return view.getUint16(0, true) + view.byteLength;
}

function whole(key: Uint8Array): string {
  const all = new DataView(key.buffer);
  const tail = new DataView(key.buffer, key.byteOffset);
  return `${all.byteOffset} ${all.byteLength} ${tail.byteOffset} ${tail.byteLength}`;
}

let current = new Uint8Array([1, 2, 3, 4]);
function replace(): number {
  current = new Uint8Array([7, 7, 7, 7]);
  return 1;
}
function ordered(): number {
  const view = new DataView(current.buffer, replace(), 2);
  return view.getUint8(0) * 10 + current[0]!;
}

function caught(label: string, fn: () => unknown): void {
  try {
    console.log(label, "ok", fn());
  } catch (e) {
    if (e instanceof RangeError) console.log(label, "RangeError:", e.message);
    else console.log(label, "unexpected");
  }
}

const bytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
const middle = bytes.subarray(4, 16);
console.log("probe", probeOf(bytes), probeOf(middle));
console.log("wide", wideOf(bytes), wideOf(middle));
console.log("place", placeOf(bytes), placeOf(middle));
console.log("rebound", rebound(middle));
caught("range", () => outOfRange(middle));
stamp(middle, 0xdeadbeef);
console.log("stamped", Array.from(bytes).join(","));
console.log(
  "identity",
  sameAs(bytes),
  kept(middle).byteOffset,
  stored(middle),
  held[0]!.getUint8(0),
);
console.log("captured", captured(middle)(), shown(middle));
console.log("shifted", shifted(middle), words(new Uint16Array([513, 1027, 1541])));
console.log("whole", whole(middle));
console.log("ordered", ordered());

const shared = new Uint8Array(new SharedArrayBuffer(16));
shared.set(bytes);
const sharedMiddle = shared.subarray(4);
console.log("shared", probeOf(sharedMiddle), placeOf(sharedMiddle));
stamp(sharedMiddle, 7);
console.log("shared stamped", Array.from(shared).join(","));