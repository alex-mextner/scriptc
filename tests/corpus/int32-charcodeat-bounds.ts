// A `charCodeAt` read of an index that a loop condition, an `if` or an early return keeps inside the string is a
// code unit, so an Int32 slot accepts it without `| 0`: it is never NaN.
import type { Int32 } from "@scriptc/types";

function sum(text: string): Int32 {
  let total: Int32 = 0;
  for (let i: Int32 = 0; i < text.length; i = (i + 1) | 0) {
    const c: Int32 = text.charCodeAt(i);
    total = (total + c) | 0;
  }
  return total;
}

// The surrogate pair walk of a UTF-8 encoder: the lookahead is guarded, then the cursor steps past the pair.
function utf8Length(text: string): Int32 {
  const n: Int32 = text.length;
  let bytes: Int32 = 0;
  for (let i: Int32 = 0; i < n; i = (i + 1) | 0) {
    let c: Int32 = text.charCodeAt(i);
    if (c >= 0xd800 && c <= 0xdbff) {
      if (i + 1 >= n) return -1;
      const c2: Int32 = text.charCodeAt(i + 1);
      c = (0x10000 + ((c - 0xd800) << 10) + (c2 - 0xdc00)) | 0;
      i = (i + 1) | 0;
    }
    bytes = (bytes + (c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : 4)) | 0;
  }
  return bytes;
}

// Two cursors under one `&&` condition, as a code-point comparison walks two strings.
function compare(left: string, right: string): Int32 {
  const ll: Int32 = left.length;
  const rl: Int32 = right.length;
  let la: Int32 = 0;
  let ra: Int32 = 0;
  while (la < ll && ra < rl) {
    let lc: Int32 = left.charCodeAt(la);
    if (lc >= 0xd800 && lc <= 0xdbff && la + 1 < ll) {
      const l2: Int32 = left.charCodeAt(la + 1);
      if (l2 >= 0xdc00 && l2 <= 0xdfff) {
        lc = (0x10000 + ((lc - 0xd800) << 10) + (l2 - 0xdc00)) | 0;
        la = (la + 1) | 0;
      }
    }
    const rc: Int32 = right.charCodeAt(ra);
    if (lc !== rc) return lc < rc ? -1 : 1;
    la = (la + 1) | 0;
    ra = (ra + 1) | 0;
  }
  return ll - la < rl - ra ? -1 : ll - la > rl - ra ? 1 : 0;
}

// A constant index under an early return on the length, and under `||`.
function sessionNumber(address: string): Int32 {
  if (address.length < 2 || address.charCodeAt(0) !== 0x73) return -1;
  const first: Int32 = address.charCodeAt(1);
  return first < 0x31 || first > 0x39 ? -1 : first - 0x30;
}

// Two units per step: the loop condition keeps both reads inside the string.
function pairs(text: string): Int32 {
  let total: Int32 = 0;
  for (let i: Int32 = 0; i + 1 < text.length; i += 2) {
    const high: Int32 = text.charCodeAt(i);
    const low: Int32 = text.charCodeAt(i + 1);
    total = (total + ((high << 8) | low)) | 0;
  }
  return total;
}

// An index that arrives as a plain number is converted to an integer before the guard that proves the read.
function checked(text: string, at: number): Int32 {
  const index = at | 0;
  if (index >= 0 && index < text.length) {
    const c: Int32 = text.charCodeAt(index);
    return c;
  }
  return -1;
}

// A parameter that can arrive as undefined is narrowed at each use; the reads are still proven by the loop.
function widenedSum(text: string): Int32 {
  const n: Int32 = text.length;
  let total: Int32 = 0;
  for (let i: Int32 = 0; i < n; i = (i + 1) | 0) {
    const c: Int32 = text.charCodeAt(i);
    total = (total + c) | 0;
  }
  return total;
}

function maybeSum(text: string | undefined): Int32 {
  return text === undefined ? -1 : widenedSum(text);
}

function forcedSum(text: string | undefined): Int32 {
  return widenedSum(text!);
}

const samples = ["", "a", "sa", "s0", "s7", "héllo", "a\u{1f600}b", "\ud800", "x\ud800", "abcd"];
for (const text of samples) {
  console.log(JSON.stringify(text), sum(text), utf8Length(text), sessionNumber(text), pairs(text), checked(text, 1));
}
console.log(maybeSum(undefined), maybeSum("abc"), forcedSum("xyz"));
console.log(compare("abc", "abd"), compare("a\u{1f600}", "a\ue000"), compare("", ""), compare("ab", "a"));
