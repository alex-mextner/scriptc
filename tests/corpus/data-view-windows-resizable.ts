// Exact DataView windows in a program whose buffers resize and detach: a
// window keeps its own bounds and liveness, so shrinking the buffer under
// it and constructing one over a detached array both throw Node's
// TypeError. Node is the oracle.

function probeOf(key: Uint8Array): number {
  const view = new DataView(key.buffer, key.byteOffset, key.byteLength);
  return view.getUint32(0, true);
}

function kept(key: Uint8Array): DataView {
  const view = new DataView(key.buffer, key.byteOffset, key.byteLength);
  return view;
}

function caught(label: string, fn: () => unknown): void {
  try {
    console.log(label, "ok", fn());
  } catch (e) {
    if (e instanceof TypeError) console.log(label, "TypeError:", e.message);
    else if (e instanceof RangeError) console.log(label, "RangeError:", e.message);
    else console.log(label, "unexpected");
  }
}

const growable = new ArrayBuffer(8, { maxByteLength: 16 });
const bytes = new Uint8Array(growable);
bytes.set([1, 2, 3, 4, 5, 6, 7, 8]);
caught("probe", () => probeOf(bytes.subarray(2, 8)));
const view = kept(bytes.subarray(2, 8));
growable.resize(4);
caught("shrunk", () => view.getUint8(0));
caught("tracking", () => probeOf(bytes));

const moved = new Uint8Array([9, 8, 7, 6]);
moved.buffer.transfer();
caught("detached", () => probeOf(moved));