import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, test } from "vitest";
import { compile, deserializeModule } from "../index.js";
import type { IrExpr, IrModule } from "./ir.js";
import { provenCharCodeReads } from "./string-index-bounds.js";
import { everyStmtList } from "./traverse.js";

/** Each function's `charCodeAt` reads, and how many of them the analysis proves in bounds. */
async function readsOf(source: string): Promise<Map<string, { total: number; proven: number }>> {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-string-index-"));
  try {
    const entry = join(dir, "main.ts");
    const output = join(dir, "main.ir.json");
    await writeFile(entry, source);
    const result = await compile(entry, { outDir: dir, outPath: output, outputKind: "ir" });
    if (!result.ok)
      throw new Error(result.diagnostics.map((item) => `${item.code}: ${item.message}`).join("\n"));
    const mod: IrModule = deserializeModule(await readFile(output, "utf8"));
    const out = new Map<string, { total: number; proven: number }>();
    for (const fn of mod.functions) {
      const proven = provenCharCodeReads(fn);
      const reads: IrExpr[] = [];
      everyStmtList(fn.body, {
        stmt: () => true,
        expr: (e) => {
          if (e.kind === "strIntrinsic" && e.method === "charCodeAt") reads.push(e);
          return true;
        },
      });
      out.set(fn.name, { total: reads.length, proven: reads.filter((r) => proven.has(r)).length });
    }
    return out;
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

const PROVEN = `
export function loopLength(s: string): number {
  let t = 0;
  for (let i = 0; i < s.length; i = (i + 1) | 0) t = (t + s.charCodeAt(i)) | 0;
  return t;
}
export function loopIncrement(s: string): number {
  let t = 0;
  for (let i = 0; i < s.length; i++) t = (t + s.charCodeAt(i)) | 0;
  return t;
}
export function aliasLoop(s: string): number {
  const n = s.length;
  let t = 0;
  for (let i = 0; i < n; i++) t = (t + s.charCodeAt(i)) | 0;
  return t;
}
export function whileStep(s: string): number {
  let i = 0;
  let t = 0;
  while (i < s.length) {
    t = (t + s.charCodeAt(i)) | 0;
    i = (i + 1) | 0;
  }
  return t;
}
export function lookahead(s: string): number {
  const n = s.length;
  let t = 0;
  for (let i = 0; i < n; i++) {
    t = (t + s.charCodeAt(i)) | 0;
    if (i + 1 < n) t = (t + s.charCodeAt(i + 1)) | 0;
  }
  return t;
}
export function pairSkip(s: string): number {
  const n = s.length;
  let i = 0;
  let t = 0;
  while (i < n) {
    const c = s.charCodeAt(i);
    if (c >= 0xd800 && i + 1 < n) {
      t = (t + s.charCodeAt(i + 1)) | 0;
      i = (i + 1) | 0;
    }
    t = (t + c) | 0;
    i = (i + 1) | 0;
  }
  return t;
}
export function andPairSkip(left: string, right: string): number {
  const ll = left.length;
  const rl = right.length;
  let la = 0;
  let ra = 0;
  while (la < ll && ra < rl) {
    let lc = left.charCodeAt(la);
    if (lc >= 0xd800 && la + 1 < ll) {
      lc = left.charCodeAt(la + 1);
      la = (la + 1) | 0;
    }
    const rc = right.charCodeAt(ra);
    if (lc !== rc) return 1;
    la = (la + 1) | 0;
    ra = (ra + 1) | 0;
  }
  return 0;
}
export function earlyReturn(s: string): number {
  if (s.length < 2) return -1;
  return s.charCodeAt(0) + s.charCodeAt(1);
}
export function orGuard(a: string): number {
  if (a.length < 2 || a.charCodeAt(0) !== 0x73) return -1;
  return a.charCodeAt(1);
}
export function guardThenStep(text: string): number {
  const n = text.length;
  let t = 0;
  for (let i = 0; i < n; i = (i + 1) | 0) {
    let c = text.charCodeAt(i);
    if (c >= 0xd800 && c <= 0xdbff) {
      if (i + 1 >= n) return -1;
      const c2 = text.charCodeAt(i + 1);
      c = c + c2;
      i = (i + 1) | 0;
    }
    t = (t + c) | 0;
  }
  return t;
}
export function lengthMinusOne(s: string): number {
  let t = 0;
  for (let i = 0; i < s.length - 1; i++) t = (t + s.charCodeAt(i + 1)) | 0;
  return t;
}
export function ternary(s: string): number {
  return s.length > 0 ? s.charCodeAt(0) : -1;
}
export function strideTwo(s: string): number {
  const n = s.length;
  let t = 0;
  for (let i = 0; i + 1 < n; i += 2) t = (t + s.charCodeAt(i) + s.charCodeAt(i + 1)) | 0;
  return t;
}
// A parameter that arrives as string-or-undefined is narrowed at each use, and is never rewritten.
export function optionalParam(s?: string): number {
  if (s === undefined) return -1;
  let t = 0;
  for (let i = 0; i < s.length; i++) t = (t + s.charCodeAt(i)) | 0;
  return t;
}
function widened(text: string): number {
  const n = text.length;
  let t = 0;
  for (let i = 0; i < n; i = (i + 1) | 0) t = (t + text.charCodeAt(i)) | 0;
  return t;
}
export function viaMaybe(x: string | undefined): number {
  return widened(x!);
}
// An integer parameter (through | 0) that a condition bounds keeps the bound across an exact step.
export function integerParameter(s: string, p: number): number {
  let i = p | 0;
  if (i >= 0 && i + 3 < s.length) {
    i = i + 1;
    return s.charCodeAt(i + 2);
  }
  return -1;
}
console.log(loopLength("ab"), loopIncrement("ab"), aliasLoop("ab"), whileStep("ab"), lookahead("ab"));
console.log(pairSkip("ab"), andPairSkip("ab", "cd"), earlyReturn("ab"), orGuard("sa"), guardThenStep("ab"));
console.log(lengthMinusOne("ab"), ternary("ab"), strideTwo("abcd"));
console.log(optionalParam("ab"), viaMaybe("ab"), integerParameter("abcdef", 1));
`;

const UNPROVEN = `
export function unguarded(s: string, i: number): number {
  return s.charCodeAt(i);
}
export function lookaheadUnguarded(s: string): number {
  const n = s.length;
  let t = 0;
  for (let i = 0; i < n; i++) t = (t + s.charCodeAt(i + 1)) | 0;
  return t;
}
export function counterReset(s: string, k: number): number {
  const n = s.length;
  let t = 0;
  for (let i = 0; i < n; i++) {
    if (t > 100) i = k;
    t = (t + s.charCodeAt(i)) | 0;
  }
  return t;
}
export function counterDown(s: string): number {
  const n = s.length;
  let t = 0;
  for (let i = 0; i < n; i++) {
    t = (t + s.charCodeAt(i)) | 0;
    if (t > 100) i = (i - 3) | 0;
  }
  return t;
}
export function otherString(s: string, u: string): number {
  let t = 0;
  for (let i = 0; i < u.length; i++) t = (t + s.charCodeAt(i)) | 0;
  return t;
}
export function reassigned(a: string, b: string): number {
  let s = a;
  if (s.length > 0) {
    s = b;
    return s.charCodeAt(0);
  }
  return -1;
}
export function writtenAfterGuard(s: string, i: number): number {
  const n = s.length;
  if (i >= 0 && i < n) {
    i = i + 5;
    return s.charCodeAt(i);
  }
  return -1;
}
export function orTrue(s: string, x: boolean): number {
  if (s.length > 0 || x) return s.charCodeAt(0);
  return -1;
}
export function continueAfterReset(s: string, k: number): number {
  const n = s.length;
  let t = 0;
  for (let i = 0; i < n; i = (i + 1) | 0) {
    if (t > 100) {
      i = k;
      continue;
    }
    t = (t + s.charCodeAt(i)) | 0;
  }
  return t;
}
export function shiftedIndex(hex: string): number {
  let t = 0;
  for (let i = 0; i < hex.length >>> 1; i++) t = (t + hex.charCodeAt(i << 1)) | 0;
  return t;
}
export function afterLoop(s: string): number {
  let i = 0;
  while (i < s.length) i++;
  return s.charCodeAt(i);
}
export function nanGuard(s: string, i: number): number {
  if (i < 0 || i >= s.length) return -1;
  return s.charCodeAt(i);
}
// A write inside a later operand of the condition kills what the earlier operands proved: facts follow evaluation order.
export function writeInsideAnd(s: string, i: number): number {
  if (i >= 0 && i < s.length && (i = s.length) >= 0 && i >= 0) return s.charCodeAt(i);
  return -1;
}
export function writeInsideNegatedAnd(s: string, i: number): number {
  if (!(i >= 0 && i < s.length && (i = s.length) >= 0)) return -1;
  return s.charCodeAt(i);
}
export function writeInsideOr(s: string, i: number): number {
  if (i < 0 || i >= s.length || (i = s.length) < 0) return -1;
  return s.charCodeAt(i);
}
// A step carries the bound only when the arithmetic is exact: a huge step rounds, so i + K - K is not always i.
export function hugeStep(s: string): number {
  let i = 1;
  if (i < s.length) {
    i = i + 9007199254740991;
    i = i - 9007199254740991;
    return s.charCodeAt(i);
  }
  return -1;
}
export function hugeStepUp(s: string): number {
  let i = 0;
  if (i + 1 < s.length) {
    i = i + 4294967296;
    return s.charCodeAt(i);
  }
  return -1;
}
// A number with a fraction can round up across a power of two when it steps, so its bound is dropped.
export function fractionalStep(s: string, i: number): number {
  if (i >= 0 && i + 3 < s.length) {
    i = i + 1;
    return s.charCodeAt(i + 2);
  }
  return -1;
}
// Without an integer index root nothing is proven: the bound moves literals across the comparison, which a number
// with a fraction does not follow (for i = 1.9999999999999998 the sum i + 2 rounds to 4).
export function rearranged(s: string, i: number): number {
  if (i >= 0 && i - 2 < s.length - 4) return s.charCodeAt(i + 2);
  return -1;
}
export function checkedParameter(s: string, i: number): number {
  if (i >= 0 && i < s.length) return s.charCodeAt(i);
  return -1;
}
console.log(unguarded("ab", 1), lookaheadUnguarded("ab"), counterReset("ab", 0), counterDown("ab"));
console.log(otherString("ab", "cd"), reassigned("a", "b"), writtenAfterGuard("ab", 0), orTrue("a", false));
console.log(continueAfterReset("ab", 0), shiftedIndex("ab"), afterLoop("ab"), nanGuard("ab", 1));
console.log(writeInsideAnd("ab", 1), writeInsideNegatedAnd("ab", 1), writeInsideOr("ab", 1));
console.log(hugeStep("ab"), hugeStepUp("ab"), fractionalStep("abcdef", 0.5));
console.log(rearranged("abcd", 1.9999999999999998), checkedParameter("ab", 1));
`;

describe("provenCharCodeReads", () => {
  test("proves the reads whose index is below the string's length on every path", async () => {
    const reads = await readsOf(PROVEN);
    const names = [...reads.keys()].filter((name) => reads.get(name)!.total > 0);
    expect(names.length).toBe(16);
    for (const name of names) {
      const { total, proven } = reads.get(name)!;
      expect({ name, proven }).toEqual({ name, proven: total });
    }
  });

  test("refuses the reads whose index can be outside the string or NaN", async () => {
    const reads = await readsOf(UNPROVEN);
    const names = [...reads.keys()].filter((name) => reads.get(name)!.total > 0);
    expect(names.length).toBeGreaterThanOrEqual(11);
    for (const name of names)
      expect({ name, proven: reads.get(name)!.proven }).toEqual({ name, proven: 0 });
  });
});
