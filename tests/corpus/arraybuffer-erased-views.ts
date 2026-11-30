// A buffer that never exists as a value erases into the view built over it:
// `new T(new ArrayBuffer(n), …)` and `new T(x.buffer, …)`. The views keep
// Node's semantics: offsets relative to the one buffer behind x (a
// subarray's included), aliasing writes, and every RangeError message of the
// length and index checks. Number.isNaN is the unordered self-compare, and a
// typed array that gains a named property releases it when it dies.

function caught(label: string, fn: () => string | number): void {
  try {
    console.log(label, "ok", fn());
  } catch (e) {
    if (e instanceof RangeError) console.log(label, "RangeError:", e.message);
    else console.log(label, "unexpected");
  }
}

function len(n: number): number {
  return n;
}

// A fresh buffer's length: ToIndex, then Node's one message.
caught("dv-fresh", () => new DataView(new ArrayBuffer(len(16))).byteLength);
caught("dv-fresh-frac", () => new DataView(new ArrayBuffer(len(3.9))).byteLength);
caught("dv-fresh-nan", () => new DataView(new ArrayBuffer(len(0 / 0))).byteLength);
caught("dv-fresh-neg", () => new DataView(new ArrayBuffer(len(-1))).byteLength);
caught("dv-fresh-huge", () => new DataView(new ArrayBuffer(len(2 ** 54))).byteLength);
caught("dv-fresh-off", () => new DataView(new ArrayBuffer(len(8)), 3).byteLength);
caught("dv-fresh-off-len", () => new DataView(new ArrayBuffer(len(8)), 3, 2).byteLength);
caught("dv-fresh-off-past", () => new DataView(new ArrayBuffer(len(8)), 9).byteLength);
caught("dv-fresh-len-over", () => new DataView(new ArrayBuffer(len(8)), 4, 5).byteLength);

// Typed arrays over a fresh buffer: the element width divides the offset and
// the remaining length.
caught("f64-fresh", () => new Float64Array(new ArrayBuffer(len(24))).length);
caught("f64-fresh-ragged", () => new Float64Array(new ArrayBuffer(len(12))).length);
caught("f64-fresh-off", () => new Float64Array(new ArrayBuffer(len(24)), 8).length);
caught("f64-fresh-misaligned", () => new Float64Array(new ArrayBuffer(len(24)), 4).length);
caught("u32-fresh-off-len", () => new Uint32Array(new ArrayBuffer(len(16)), 4, 2).length);
caught("u32-fresh-len-over", () => new Uint32Array(new ArrayBuffer(len(16)), 4, 4).length);
caught("u8-fresh-zeroed", () => new Uint8Array(new ArrayBuffer(len(4))).join(","));

// Views over x.buffer are relative to the buffer, not to x.
const whole = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
const tail = whole.subarray(8);
caught("dv-sub", () => new DataView(tail.buffer).byteLength);
caught("dv-sub-off", () => new DataView(tail.buffer, 2, 4).getUint8(0));
caught("u8-sub", () => new Uint8Array(tail.buffer).length);
caught("u8-sub-off", () => new Uint8Array(tail.buffer, 8, 2).join(","));
caught("u16-sub-off", () => new Uint16Array(tail.buffer, 6, 3).join(","));
caught("u16-sub-misaligned", () => new Uint16Array(tail.buffer, 3).length);
caught("u32-sub-len-over", () => new Uint32Array(tail.buffer, 8, 3).length);
caught("dv-of-dv", () => new DataView(new DataView(tail.buffer, 4).buffer, 1, 1).getUint8(0));

// Writes through any view reach the one storage.
const shared = new Uint8Array(8);
const words = new Uint32Array(shared.buffer, 4, 1);
words[0] = 0x01020304;
new DataView(shared.buffer).setUint8(0, 9);
console.log("aliased", shared.join(","));
const scratch = new DataView(new ArrayBuffer(len(8)));
scratch.setFloat64(0, 1.5, true);
console.log("scratch", scratch.getFloat64(0, true), new Uint8Array(scratch.buffer).join(","));

// Number.isNaN over numbers.
for (const x of [0 / 0, 0, -0, 1 / 0, -(1 / 0), 1.5, Number.NaN]) {
  console.log("isNaN", x, Number.isNaN(x));
}

// A typed array's named property dies with it.
function tagged(): number {
  const view = new Uint8Array(2) as Uint8Array & { tag?: string };
  view.tag = "kept";
  return view.tag.length + view.length;
}
console.log("tagged", tagged(), tagged());
