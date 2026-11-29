import { spawnSync } from "node:child_process";
import { mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { compile, deserializeModule } from "../src/index.js";
import { emitLlvmModule } from "../src/backend/llvm/emitter.js";

const repoRoot = join(import.meta.dirname, "../../..");

/** A table of (key, value) pairs of 64-bit words. `lookup` returns its hit
 * as a record union; `total` only reads the hit, and `keep` stores it. */
const program = `
import type { UInt64 } from "@scriptc/types";

type Hit = { readonly found: true; readonly value: UInt64 } | { readonly found: false };

function lookup(view: DataView, rows: number, want: UInt64): Hit {
  for (let i = 0; i < rows; i++) {
    const key: UInt64 = view.getBigUint64(i * 16, true);
    if (key === want) {
      const value: UInt64 = view.getBigUint64(i * 16 + 8, true);
      return { found: true, value };
    }
  }
  return { found: false };
}

function total(view: DataView, rows: number): UInt64 {
  let sum: UInt64 = 0n;
  let want: UInt64 = 0n;
  for (let k = 0; k <= rows; k++) {
    want = want + 1n;
    const hit = lookup(view, rows, want);
    if (hit.found) sum = sum ^ hit.value;
  }
  return sum;
}

const kept: Hit[] = [];
function keep(view: DataView, rows: number, want: UInt64): void {
  kept.push(lookup(view, rows, want));
}

// The operands are plain bigints past 64 bits: only the quotient is a UInt64.
function ratio(x: bigint, y: bigint): Hit {
  return { found: true, value: BigInt.asUintN(64, x / y) };
}
function quotient(x: bigint, y: bigint): string {
  const hit = ratio(x, y);
  return hit.found ? hit.value.toString() : "miss";
}

// The sum is past 64 bits before the division brings it back.
function half(u: UInt64): Hit {
  return { found: true, value: BigInt.asUintN(64, (u + 1n) / 2n) };
}
function halved(u: UInt64): string {
  const hit = half(u);
  return hit.found ? hit.value.toString() : "miss";
}

// A UInt64 member divided by a plain bigint past 64 bits.
function scaled(view: DataView, rows: number, want: UInt64, by: bigint): number {
  const hit = lookup(view, rows, want);
  return hit.found ? Number(hit.value / by) : -1;
}

// A result compared by identity is an object, and one compared by value is not.
function same(view: DataView, rows: number, want: UInt64): string {
  const a = lookup(view, rows, want);
  const b = a;
  const c = lookup(view, rows, want);
  return [a === b, a === c].join(" ");
}
function equal(view: DataView, rows: number, want: UInt64): boolean {
  const a = lookup(view, rows, want);
  const c = lookup(view, rows, want);
  return a.found && c.found && a.value === c.value;
}

const values = [0n, 9007199254740993n, 9223372036854775808n, 18446744073709551615n];
const view = new DataView(new ArrayBuffer(16 * values.length));
for (let i = 0; i < values.length; i++) {
  view.setBigUint64(i * 16, BigInt(i + 1), true);
  view.setBigUint64(i * 16 + 8, values[i]!, true);
}
console.log(total(view, values.length).toString());
for (let k = 0; k <= values.length; k++) keep(view, values.length, BigInt(k + 1));
for (const hit of kept) console.log(hit.found ? hit.value.toString() : "miss");
console.log(
  quotient(18446744073709551616n, 18446744073709551616n),
  quotient(55340232221128654848n, 18446744073709551616n),
);
console.log(halved(18446744073709551615n));
console.log(scaled(view, values.length, 2n, 18446744073709551616n));
console.log(same(view, values.length, 4n), equal(view, values.length, 4n));
`;

const expected = [
  (0n ^ 9007199254740993n ^ 9223372036854775808n ^ 18446744073709551615n).toString(),
  "0",
  "9007199254740993",
  "9223372036854775808",
  "18446744073709551615",
  "miss",
  "1 3",
  "9223372036854775808",
  "0",
  "true false true",
  "",
].join("\n");

const fnBody = (ll: string, name: string): string => {
  const match = ll.match(
    new RegExp(
      `define internal [^\\n]+ @sc_(?:b)?f_${name}(?:\\.i32)?\\([^\\n]*\\)[^\\n]*\\{ ;[^\\n]*\\n([\\s\\S]*?)\\n\\}`,
    ),
  );
  if (!match) throw new Error(`missing LLVM function ${name}`);
  return match[1]!;
};

async function build(source: string, run: boolean): Promise<{ ll: string; stdout: string }> {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-u64-fields-"));
  try {
    await symlink(join(repoRoot, "node_modules"), join(dir, "node_modules"));
    const entry = join(dir, "main.ts");
    await writeFile(entry, source);
    const llPath = join(dir, "main.ll");
    const lowered = await compile(entry, { outDir: dir, outPath: llPath, outputKind: "llvm" });
    if (!lowered.ok)
      throw new Error(lowered.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    const ll = await readFile(llPath, "utf8");
    if (!run) return { ll, stdout: "" };
    const binary = join(dir, "program");
    const linked = await compile(entry, { outDir: dir, outPath: binary, optimization: "speed" });
    if (!linked.ok)
      throw new Error(linked.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    const ran = spawnSync(binary, [], { encoding: "utf8" });
    expect(ran.status).toBe(0);
    return { ll, stdout: ran.stdout };
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

test.skipIf(process.platform === "win32")(
  "a UInt64 member of a result read in place is never a BigInt, and one that is stored is boxed once",
  async () => {
    const { ll, stdout } = await build(program, true);
    // The producer returns its tag, its boolean and the 64 bits: no pointer.
    expect(ll).toMatch(/define internal \{ i32, i32, i64 \} @sc_(?:b)?f_lookup\.i32\(/);
    const producer = fnBody(ll, "lookup");
    expect(producer).not.toContain("@scr_bigint_from_mag64");
    const reader = fnBody(ll, "total");
    expect(reader).not.toContain("@scr_bigint_from_mag64");
    expect(reader).not.toContain("@scr_bigint_to_u64");
    expect(reader).not.toContain("@scr_bigint_release");
    // A stored hit is a heap record, whose field is a BigInt.
    expect(fnBody(ll, "keep")).toContain("@scr_bigint_from_mag64");
    // A result compared by identity is the heap record; its members compare
    // as 64-bit words when the result is only read.
    expect(fnBody(ll, "same")).toContain("@scr_bigint_from_mag64");
    const compared = fnBody(ll, "equal");
    expect(compared).not.toContain("@scr_bigint_from_mag64");
    expect(compared).toMatch(/icmp eq i64 /);
    expect(stdout).toBe(expected);
  },
);

test("a WebAssembly target holds the UInt64 member in the same 64-bit lane", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-u64-fields-wasm-"));
  try {
    await symlink(join(repoRoot, "node_modules"), join(dir, "node_modules"));
    const entry = join(dir, "main.ts");
    const irPath = join(dir, "main.ir.json");
    await writeFile(entry, program);
    const lowered = await compile(entry, { outDir: dir, outPath: irPath, outputKind: "ir" });
    if (!lowered.ok)
      throw new Error(lowered.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    const ll = emitLlvmModule(deserializeModule(await readFile(irPath, "utf8")), {
      targetTriple: "wasm32-wasi",
      wasi: true,
      pointerBits: 32,
    });
    expect(ll).toMatch(/define internal \{ i32, i32, i64 \} @sc_(?:b)?f_lookup\.i32\(/);
    const reader = fnBody(ll, "total");
    expect(reader).not.toContain("@scr_bigint_from_mag64");
    expect(reader).not.toContain("@scr_bigint_to_u64");
    expect(fnBody(ll, "keep")).toContain("@scr_bigint_from_mag64");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("a UInt64 member that some object gives a plain bigint is refused", async () => {
  const source = `
import type { UInt64 } from "@scriptc/types";
type Hit = { readonly found: true; readonly value: UInt64 } | { readonly found: false };
function wide(x: bigint): Hit {
  return { found: true, value: x * x };
}
const hit = wide(BigInt(process.argv.length));
console.log(hit.found ? hit.value.toString() : "miss");
`;
  await expect(build(source, false)).rejects.toThrow(
    /SC7003: the UInt64 contract on 'value' cannot be checked: a value stored into it here is not a UInt64/,
  );
});

test.each([
  ["an assignment", "row.value = x;"],
  ["a compound assignment", "row.value += x;"],
  ["a spread with an override", "return { ...row, value: x };"],
])("a plain bigint written into a UInt64 member by %s is refused", async (_, write) => {
  const source = `
import type { UInt64 } from "@scriptc/types";
type Row = { value: UInt64 };
function widen(x: bigint): Row {
  const row: Row = { value: 1n };
  ${write}
  return row;
}
console.log(widen(BigInt(process.argv.length) << 64n).value.toString());
`;
  await expect(build(source, false)).rejects.toThrow(
    /SC7003: the UInt64 contract on 'value' cannot be checked: a value stored into it here is not a UInt64/,
  );
});

test("an optional UInt64 member of a type the program never builds is refused", async () => {
  const source = `
import type { UInt64 } from "@scriptc/types";
type Unused = { readonly value?: UInt64 };
console.log(1);
`;
  await expect(build(source, false)).rejects.toThrow(
    /SC7003: the UInt64 contract on 'value' cannot be checked: the member is not a required plain bigint of a record type/,
  );
});

test("an optional UInt64 member is refused", async () => {
  const source = `
import type { UInt64 } from "@scriptc/types";
type Row = { readonly key: number; readonly value?: UInt64 };
function row(key: number): Row {
  return { key };
}
console.log(row(1).key);
`;
  await expect(build(source, false)).rejects.toThrow(
    /SC7003: the UInt64 contract on 'value' cannot be checked: the member is not a required plain bigint of a record type/,
  );
});

test.skipIf(process.platform === "win32")(
  "a shift by an unbounded amount and a conversion of an unproven number keep their BigInt results and errors",
  async () => {
    const source = `
import type { UInt64 } from "@scriptc/types";

function attempt(run: () => string): string {
  try {
    return run();
  } catch (error) {
    return error instanceof RangeError ? "RangeError" : "other";
  }
}
function shifted(k: UInt64): number {
  return Number(BigInt.asUintN(64, 1n << k));
}
function unshifted(k: bigint): number {
  return Number(BigInt.asUintN(64, 1n >> -k));
}
function converted(x: number): string {
  return BigInt.asUintN(64, BigInt(x)).toString();
}
function above(u: UInt64, x: number): boolean {
  return u > BigInt(x);
}
function truthy(x: number): boolean {
  return BigInt.asUintN(64, BigInt(x)) ? true : false;
}
// A right shift only loses bits: it stays in 64 bits by any UInt64 count.
function lowered(u: UInt64, k: UInt64): number {
  return Number(u >> k);
}

const huge: UInt64 = 1073741824n;
const amounts = [3, 1.5, -1, 18446744073709551616];
console.log(shifted(3n), attempt(() => String(shifted(huge))), attempt(() => String(unshifted(huge))));
console.log(amounts.map((x) => attempt(() => converted(x))).join(" "));
console.log(above(0n, -1), above(0n, 1), truthy(18446744073709551616), truthy(-1));
const all: UInt64 = 18446744073709551615n;
console.log(lowered(all, 63n), lowered(all, 64n), lowered(all, 65n), lowered(all, all));
`;
    const { ll, stdout } = await build(source, true);
    const shift = fnBody(ll, "lowered");
    expect(shift).toContain("lshr i64");
    expect(shift).not.toContain("@scr_bigint_");
    expect(stdout).toBe(
      [
        "8 RangeError RangeError",
        "3 RangeError 18446744073709551615 0",
        "true false false true",
        "1 0 0 0",
        "",
      ].join("\n"),
    );
  },
);

test("a UInt64 member read from an object the program did not build is not a UInt64 until narrowed", async () => {
  const pick = (value: string): string => `
import type { UInt64 } from "@scriptc/types";
type Row = { value: UInt64 };
type Hit = { readonly found: true; readonly value: UInt64 } | { readonly found: false };
function pick(row: Row): Hit {
  return { found: true, value: ${value} };
}
const input: unknown = { value: 1n << BigInt(process.argv.length + 62) };
const hit = pick(input as Row);
console.log(hit.found ? hit.value.toString() : "miss");
`;
  await expect(build(pick("row.value"), false)).rejects.toThrow(
    /SC7003: the UInt64 contract on 'value' cannot be checked: a value stored into it here is not a UInt64/,
  );
  await build(pick("BigInt.asUintN(64, row.value)"), false);
});

test.skipIf(process.platform === "win32")(
  "a left shift by a count proven below 64 stays in 64 bits; an unbounded count stays a BigInt",
  async () => {
    const source = `
import type { UInt64 } from "@scriptc/types";

// A mask of the bits from \`start\` up: the count is a number masked to six bits.
function above(start: number): UInt64 {
  return (0xffffffffffffffffn << BigInt((start & 63) >>> 0)) & 0xffffffffffffffffn;
}
// The count is any uint32: 2n ** 70n is no UInt64 until it is narrowed.
function wide(count: number): UInt64 {
  return BigInt.asUintN(64, 1n << BigInt(count >>> 0));
}

console.log(above(0).toString(16), above(3).toString(16), above(63).toString(16), above(64).toString(16));
console.log(wide(3).toString(), wide(63).toString(), wide(64).toString(), wide(70).toString());
`;
    const { ll, stdout } = await build(source, true);
    const bounded = fnBody(ll, "above");
    expect(bounded).toMatch(/= shl i64 /);
    expect(bounded).not.toContain("@scr_bigint_shl");
    expect(bounded).not.toContain("@scr_bigint_from_f64");
    expect(fnBody(ll, "wide")).toContain("@scr_bigint_shl");
    expect(stdout).toBe(
      [
        "ffffffffffffffff fffffffffffffff8 8000000000000000 ffffffffffffffff",
        "8 9223372036854775808 0 0",
        "",
      ].join("\n"),
    );
  },
);
