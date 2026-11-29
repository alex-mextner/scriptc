// A defaulted Int32 parameter: the default and every argument passed in its place must be an int32, an omitted
// argument and `undefined` select the default.
import type { Int32 } from "@scriptc/types";

function scale(x: Int32, by: Int32 = 2.5): Int32 {
  return (x * by) | 0;
}

function widen(x: Int32, by: Int32 = 2): Int32 {
  return (x * by) | 0;
}

class Box {
  readonly size: Int32;
  constructor(size: Int32 = 1) {
    this.size = size;
  }
}

function maybe(n: number): number | undefined {
  return n > 100 ? n : undefined;
}

const half = 7 / 2;
console.log(scale(1), widen(3, half), widen(3, maybe(5)), new Box(half).size);
console.log(widen(3), widen(3, undefined), widen(3, 4), new Box().size);

function halve(by: Int32 = 8): Int32 {
  by = by / 2;
  return by;
}
console.log(halve());

// An optional parameter the program rewrites is not a default: the ternary reads like one, but `p` can hold 1.5.
function rewritten(rewrite: boolean, p?: number): Int32 {
  if (rewrite) p = 1.5;
  const x: Int32 = p === undefined ? 0 : p;
  return x;
}
console.log(rewritten(true), rewritten(false, 3));
