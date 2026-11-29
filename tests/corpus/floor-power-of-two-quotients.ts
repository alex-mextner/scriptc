// Math.floor(a / 2^k) of an exact integer dividend is the floor quotient,
// which an arithmetic shift of the 64-bit integer computes: a negative
// dividend rounds down, a dividend past 32 bits keeps its high bits, and no
// result is -0. A negative, fractional or other divisor, an exponent past
// 52, and a dividend that is not an exact integer (a fraction, -0, NaN, an
// infinity, a double past 2^53) keep the floating-point floor.
function show(x: number): string {
  return Object.is(x, -0) ? "-0" : String(x);
}

const words = new Uint32Array([0, 1, 7, 8, 9, 2147483647, 2147483648, 4294967288, 4294967295]);
const unsigned: string[] = [];
for (let i = 0; i < words.length; i++) {
  const w = words[i]! >>> 0;
  unsigned.push(
    show(Math.floor(w / 8)),
    show(Math.floor((w + 4294967296) / 8)),
    show(Math.floor(w / 1)),
    show(Math.floor(w / 4503599627370496)),
    show(Math.floor(w / 9007199254740992)),
  );
}
console.log("unsigned", unsigned.join(" "));

const ints = new Int32Array([0, -1, -7, -8, -9, -2147483648, 2147483647]);
const signed: string[] = [];
for (let i = 0; i < ints.length; i++) {
  const v = ints[i]! | 0;
  signed.push(
    show(Math.floor(v / 8)),
    show(Math.floor(v / 64)),
    show(Math.floor(v / -8)),
    show(Math.floor(v / 3)),
    show(Math.floor(v / 0.5)),
  );
}
console.log("signed", signed.join(" "));

const doubles = [2.5, -2.5, 0.5, -0.5, -0, NaN, Infinity, -Infinity, 9007199254740993, 1e300, -1e-300];
const inexact: string[] = [];
for (const x of doubles) inexact.push(show(Math.floor(x / 8)), show(Math.floor(x / 9007199254740992)));
console.log("inexact", inexact.join(" "));
console.log("literals", show(Math.floor(4294967296 / 8)), show(Math.floor(-0 / 8)), show(Math.floor(0 / -8)));

// A bit scatter whose positions pass 2^32: positions past the buffer are
// out-of-bounds stores, which change nothing.
const bits = new Uint8Array(1 << 12);
let base = 5;
for (let k = 0; k < words.length; k = (k + 1) | 0) {
  const p = (words[k]! >>> 0) + k;
  const at = base + Math.floor(p / 8);
  bits[at] = bits[at]! | (1 << (p & 7));
  base = (base + 3) | 0;
}
let digest = 0;
for (let i = 0; i < bits.length; i++) digest = (Math.imul(digest, 31) + bits[i]!) | 0;
console.log("scatter", digest);