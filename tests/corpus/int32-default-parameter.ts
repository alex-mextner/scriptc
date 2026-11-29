// A defaulted Int32 parameter: the default is an int32 literal and every
// argument passed in its place is checked at the call, so the body reads the
// parameter as an int32 whether the argument was given, omitted or `undefined`.
import type { Int32 } from "@scriptc/types";

class Span {
  readonly lo: Int32;
  readonly hi: Int32;
  constructor(lo: Int32, hi: Int32 = 0) {
    this.lo = lo;
    this.hi = hi;
  }
  width(pad: Int32 = 1): Int32 {
    return (this.hi - this.lo + pad) | 0;
  }
}

function clamp(x: Int32, lo: Int32 = -5, hi: Int32 = 5): Int32 {
  return x < lo ? lo : x > hi ? hi : x;
}

function bump(x: Int32, by: Int32 = 1): Int32 {
  return (x + by) | 0;
}

const given: Int32 = 7;
console.log(new Span(1).hi, new Span(1, given).hi, new Span(2, 9).width(), new Span(2, 9).width(3));
console.log(clamp(9), clamp(-9), clamp(3, 0, 2), clamp(9, undefined, 20), clamp(-9, -20));
console.log(bump(1), bump(1, 2), bump(2147483647), bump(1, undefined), bump(given | 0, given));
