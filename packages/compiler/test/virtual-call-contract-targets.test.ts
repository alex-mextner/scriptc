/* A virtual call can run only the implementations its receiver's class
 * admits: the one the static class declares or inherits, and the overrides
 * below it. The Int32, Int32[] and Immutable contracts check a virtual
 * call's arguments and result against exactly those implementations
 * (docs/content/docs/contracts.mdx, "Int32": arguments are stores into the
 * callee's slots), never against an unrelated class's method that shares
 * the name. */
import { mkdtemp, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { compile } from "../src/index.js";

const repoRoot = join(import.meta.dirname, "../../..");

/** The contract diagnostics of a program, as `CODE message` lines. */
async function contractDiagnostics(
  source: string,
  {
    modules = {},
    keepExports = false,
  }: { modules?: Record<string, string>; keepExports?: boolean } = {},
): Promise<string[]> {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-virtual-call-contracts-"));
  try {
    await symlink(join(repoRoot, "node_modules"), join(dir, "node_modules"));
    const entry = join(dir, "main.ts");
    await writeFile(entry, source);
    for (const [name, text] of Object.entries(modules)) await writeFile(join(dir, name), text);
    const result = await compile(entry, {
      outDir: dir,
      outPath: join(dir, "main.ir.json"),
      outputKind: "ir",
      keepExports,
    });
    return result.ok ? [] : result.diagnostics.map((d) => `${d.code} ${d.message}`);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

test("an Int32 parameter of an unrelated class's same-named method does not constrain a virtual call", async () => {
  const diagnostics = await contractDiagnostics(`
import type { Int32 } from "@scriptc/types";
class Storage {
  constructor(readonly cells: number[]) {}
  isNull(row: Int32): boolean { return this.cells[row] === 0; }
}
class Identity {
  isNull(column: number, row: number): boolean { return column === row; }
}
class Named extends Identity {
  override isNull(column: number, row: number): boolean { return column > row; }
}
function present(cols: Identity, column: number, row: number): boolean { return cols.isNull(column, row); }
console.log(new Storage([0, 1]).isNull(1), present(new Identity(), 2.5, 2), present(new Named(), 3, 2));
`);
  expect(diagnostics).toEqual([]);
});

test("a virtual call whose receiver can dispatch to an Int32 override still proves its argument", async () => {
  const diagnostics = await contractDiagnostics(`
import type { Int32 } from "@scriptc/types";
class Rows {
  isNull(column: number, row: number): boolean { return column === row; }
}
class Stored extends Rows {
  constructor(readonly cells: number[]) { super(); }
  override isNull(column: number, row: Int32): boolean { return this.cells[row] === column; }
}
function present(rows: Rows, column: number, row: number): boolean { return rows.isNull(column, row); }
console.log(present(new Rows(), 1, 2.5), present(new Stored([1]), 1, 0));
`);
  expect(diagnostics).toEqual([
    "SC7002 the argument for 'row' (Int32) is not provably an int32: 'row'",
  ]);
});

test("an Int32[] parameter of an unrelated class's same-named method does not constrain a virtual call", async () => {
  const diagnostics = await contractDiagnostics(`
import type { Int32 } from "@scriptc/types";
class Ints {
  take(xs: Int32[]): number { let s = 0; for (let i = 0; i < xs.length; i++) s = (s + xs[i]) | 0; return s; }
}
class Floats {
  take(xs: number[]): number { return xs.length; }
}
class MoreFloats extends Floats {
  override take(xs: number[]): number { return xs.length + 1; }
}
function feed(f: Floats): number { return f.take([1.5, 2.5]); }
console.log(new Ints().take([1, 2]), feed(new Floats()), feed(new MoreFloats()));
`);
  expect(diagnostics).toEqual([]);
});

test("a virtual call whose receiver can dispatch to an Int32[] override still proves the elements it passes", async () => {
  const diagnostics = await contractDiagnostics(`
import type { Int32 } from "@scriptc/types";
class Floats {
  take(xs: number[]): number { return xs.length; }
}
class Ints extends Floats {
  override take(xs: Int32[]): number { let s = 0; for (let i = 0; i < xs.length; i++) s = (s + xs[i]) | 0; return s; }
}
function feed(f: Floats): number { return f.take([1.5, 2.5]); }
console.log(feed(new Floats()), feed(new Ints()));
`);
  expect(diagnostics).toEqual([
    "SC7002 the array literal element '1.5' is not provably an int32 (the array can reach 'xs', declared Int32[])",
    "SC7002 the array literal element '2.5' is not provably an int32 (the array can reach 'xs', declared Int32[])",
  ]);
});

test("an Int32[] result of an unrelated class's same-named method does not constrain a virtual call's result", async () => {
  const diagnostics = await contractDiagnostics(`
import type { Int32 } from "@scriptc/types";
class Ints {
  make(): Int32[] { return [1, 2]; }
}
class Floats {
  make(): number[] { return [1]; }
}
class MoreFloats extends Floats {
  override make(): number[] { return [2]; }
}
function grow(f: Floats): number { const ys = f.make(); ys.push(1.5); return ys.length; }
let s = 0;
for (const x of new Ints().make()) s = (s + x) | 0;
console.log(s, grow(new Floats()), grow(new MoreFloats()));
`);
  expect(diagnostics).toEqual([]);
});

test("a virtual call whose receiver can dispatch to an Int32[] override keeps its result an Int32[]", async () => {
  const diagnostics = await contractDiagnostics(`
import type { Int32 } from "@scriptc/types";
class Floats {
  make(): number[] { return [1]; }
}
class Ints extends Floats {
  override make(): Int32[] { return [1, 2]; }
}
function grow(f: Floats): number { const ys = f.make(); ys.push(1.5); return ys.length; }
console.log(grow(new Floats()), grow(new Ints()));
`);
  expect(diagnostics).toEqual([
    "SC7002 the element stored into 'ys' is not provably an int32: '1.5' (the array can reach 'make', declared Int32[])",
  ]);
});

test("an Immutable parameter of an unrelated class's same-named method does not constrain a virtual call", async () => {
  const diagnostics = await contractDiagnostics(`
import type { Immutable } from "@scriptc/types";
class Keeper {
  kept: Immutable<number[]> = [];
  use(xs: Immutable<number[]>): number { this.kept = xs; return xs.length; }
}
class Editor {
  use(xs: number[]): number { xs.push(1); return xs.length; }
}
class LoudEditor extends Editor {
  override use(xs: number[]): number { xs.push(2); return xs.length; }
}
function edit(e: Editor, xs: number[]): number { return e.use(xs); }
const mine = [1, 2];
console.log(new Keeper().use([3]), edit(new Editor(), mine), edit(new LoudEditor(), mine));
`);
  expect(diagnostics).toEqual([]);
});

test("a virtual call whose receiver can dispatch to an Immutable override still passes only fresh values", async () => {
  const diagnostics = await contractDiagnostics(`
import type { Immutable } from "@scriptc/types";
class Editor {
  use(xs: number[]): number { xs.push(1); return xs.length; }
}
class Keeper extends Editor {
  kept: Immutable<number[]> = [];
  override use(xs: Immutable<number[]>): number { this.kept = xs; return xs.length; }
}
function edit(e: Editor, xs: number[]): number { return e.use(xs); }
const mine = [1, 2];
console.log(edit(new Editor(), mine), edit(new Keeper(), mine));
`);
  expect(diagnostics).toEqual([
    "SC7004 the value stored into 'xs' (Immutable) may be referenced elsewhere: 'xs' is not a fresh literal, construction or factory result",
  ]);
});

test("an Immutable result of an unrelated class's same-named method does not make a virtual call's result Immutable", async () => {
  const diagnostics = await contractDiagnostics(`
import type { Immutable } from "@scriptc/types";
const FROZEN: Immutable<number[]> = [1, 2];
class Frozen {
  get(): Immutable<number[]> { return FROZEN; }
}
class Live {
  readonly xs: number[] = [1];
  get(): number[] { return this.xs; }
}
class LiveToo extends Live {
  override get(): number[] { return [2]; }
}
function grow(l: Live): number { const ys = l.get(); ys.push(3); return ys.length; }
console.log(new Frozen().get().length, grow(new Live()), grow(new LiveToo()));
`);
  expect(diagnostics).toEqual([]);
});

test("a virtual call whose receiver can dispatch to an Immutable override keeps its result Immutable", async () => {
  const diagnostics = await contractDiagnostics(`
import type { Immutable } from "@scriptc/types";
const FROZEN: Immutable<number[]> = [1, 2];
class Live {
  readonly xs: number[] = [1];
  get(): readonly number[] { return this.xs; }
}
class Frozen extends Live {
  override get(): Immutable<number[]> { return FROZEN; }
}
function grow(l: Live): number { const ys = l.get() as number[]; ys.push(3); return ys.length; }
console.log(grow(new Live()), grow(new Frozen()));
`);
  expect(diagnostics).toEqual([
    "SC7004 'ys.push(3)' writes to a value that may be Immutable ('ys' may be an Immutable value stored at main.ts:11:45)",
  ]);
});

// Kept exports keep calls through an abstract receiver virtual, so the
// result is known only through the implementations the receiver admits.
const ABSTRACT_BASE = `
import type { Int32 } from "@scriptc/types";
export abstract class Base {
  abstract alloc(n: Int32): number;
}
export abstract class Mid extends Base {
  readonly page: Int32;
  constructor(page: Int32) { super(); this.page = page | 0; }
}
`;

test("a virtual call returns Int32 when every implementation its receiver admits returns Int32", async () => {
  const diagnostics = await contractDiagnostics(
    `
import type { Int32 } from "@scriptc/types";
import { Mid } from "./base.ts";
class Leaf extends Mid {
  constructor() { super(4096); }
  override alloc(n: Int32): Int32 { return (n * 3) | 0; }
}
function one(leaf: Mid, n: Int32): Int32 {
  const h: Int32 = leaf.alloc(n);
  return h;
}
export function probe(n: Int32): Int32 { return one(new Leaf(), n); }
`,
    { modules: { "base.ts": ABSTRACT_BASE }, keepExports: true },
  );
  expect(diagnostics).toEqual([]);
});

test("a virtual call whose receiver admits an implementation without an Int32 result is no int32", async () => {
  const diagnostics = await contractDiagnostics(
    `
import type { Int32 } from "@scriptc/types";
import { Mid } from "./base.ts";
class Exact extends Mid {
  constructor() { super(4096); }
  override alloc(n: Int32): Int32 { return (n * 3) | 0; }
}
class Halved extends Mid {
  constructor() { super(4096); }
  override alloc(n: Int32): number { return n / 2; }
}
function one(leaf: Mid, n: Int32): Int32 {
  const h: Int32 = leaf.alloc(n);
  return h;
}
export function probe(n: Int32): Int32 { return (one(new Exact(), n) + one(new Halved(), n)) | 0; }
`,
    { modules: { "base.ts": ABSTRACT_BASE }, keepExports: true },
  );
  expect(diagnostics).toEqual([
    "SC7002 the value stored into 'h' (Int32) is not provably an int32: 'leaf.alloc(n)'",
  ]);
});
