declare function bvOpen(fill: number): number;
declare function bvView(handle: number): Uint8Array | null;
declare function bvFree(handle: number): void;
declare function bvSum(bytes: Uint8Array): number;
declare function bvFill(bytes: Uint8Array, value: number): void;

// A scriptc function that reads a view and keeps nothing.
function total(bytes: Uint8Array): number {
  let sum = 0;
  for (let i = 0; i < bytes.length; i++) sum += bytes[i]!;
  return sum;
}

// Returning a view to the caller: the handle outlives the call.
function viewOf(handle: number): Uint8Array {
  const view = bvView(handle);
  if (view === null) throw new Error("no view");
  return view;
}

// A closure handed to a parameter that only calls it keeps nothing.
function twice(read: () => number): number {
  return read() + read();
}

// A view passed down through two functions that keep nothing.
function firstOf(bytes: Uint8Array): number {
  return total(bytes.subarray(0, 1));
}

// A finally whose own break and continue override the ones that reach it.
function overridden(bytes: Uint8Array): number {
  let n = 0;
  done: {
    try {
      n = 1;
      break done;
    } finally {
      n += bytes.length;
      // oxlint-disable-next-line no-unsafe-finally
      break done;
    }
  }
  for (let i = 0; i < 2; i++) {
    try {
      continue;
    } finally {
      n += bytes[i]!;
      // oxlint-disable-next-line no-unsafe-finally
      continue;
    }
  }
  return n;
}

// A finally whose own return overrides the try's: the view never reaches
// the caller, so the release in the finally ends nothing it uses.
function dropped(handle: number): Uint8Array | null {
  try {
    return bvView(handle);
  } finally {
    bvFree(handle);
    // oxlint-disable-next-line no-unsafe-finally
    return null;
  }
}

// A release the caller's body cannot see: the runtime detaches the views.
function release(handle: number): void {
  bvFree(handle);
}

function main(): void {
  const handle = bvOpen(1);
  const view = viewOf(handle);
  view[0] = 9;
  const tail = view.subarray(12);
  tail[0] = 7;
  console.log(view.length, view[0], view[12], tail.length);
  console.log(total(view), bvSum(tail));
  bvFill(tail, 2);
  const first = view[0]!;
  let seen = 0;
  [0, 1, 2].forEach((i) => {
    seen += view[i]!;
  });
  console.log(first, seen, view[15]);
  const dv = new DataView(view.buffer, 12, 4);
  console.log(
    twice(() => view[1]!),
    firstOf(view),
    dv.getUint16(0, true),
  );
  console.log(overridden(view));
  console.log(dropped(bvOpen(3)) === null);
  release(handle);
  console.log(view.length, tail.length, view.byteLength, tail.byteLength);
  console.log(bvView(handle) === null);
}

main();
