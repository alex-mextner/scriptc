import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { runFrontend } from "../frontend/pipeline.js";
import { loadProgram } from "../frontend/program-node.js";
import { everyModuleNode } from "../ir/traverse.js";
import { loadLibraryProfile } from "./library-profile.js";
import { prepareLibrary } from "./prepare.js";

function prepare(source: string): ReturnType<typeof prepareLibrary> {
  const dir = mkdtempSync(join(tmpdir(), "scriptc-collection-library-"));
  try {
    const entry = join(dir, "input.ts");
    const profilePath = join(dir, "profile.json");
    writeFileSync(entry, source);
    writeFileSync(
      profilePath,
      JSON.stringify({
        profile_format: 1,
        name: "closed-iterables",
        entry,
        emission: "llvm",
        abi: {
          prefix: "ci_",
          init_symbol: "ci_init",
          sink_register_symbol: "ci_sink",
          collect_symbol: null,
          result_reset_symbol: null,
        },
        exports: [{ export: "f", symbol: "ci_f", params: [], returns: "f64" }],
      }),
    );
    const profile = loadLibraryProfile(profilePath);
    if (!profile.ok) throw new Error(profile.diagnostics.map((diag) => diag.message).join("\n"));
    return prepareLibrary(
      profile.profile,
      profilePath,
      "0.4.17",
      process.platform,
      (path, selection, types, packages) =>
        runFrontend(path, loadProgram, selection, types, packages),
    );
  } finally {
    rmSync(dir, { force: true, recursive: true });
  }
}

// Synchronous iteration's live order is the same after widening, but the
// library value is a closed sum of supported layouts, not a fiber.
test("a library walks a widened array or Set without a generator", () => {
  const result = prepare(
    "function sum(xs: Iterable<number>): number { let n = 0; for (const x of xs) n += x; return n; }\n" +
      "export function f(): number { return sum([1, 2]) + sum(new Set([3, 4])); }\n",
  );
  if (!result.ok) throw new Error(result.diagnostics.map((diag) => diag.message).join("\n"));
  expect(result.mod.functions.some((fn) => fn.generator !== undefined)).toBe(false);
});

test("the synchronous library still refuses a genuine user generator", () => {
  const result = prepare(
    "function* values(): Generator<number> { yield 4; }\n" +
      "export function f(): number { return values().next().value ?? 0; }\n",
  );
  expect(result.ok).toBe(false);
  if (!result.ok) expect(result.diagnostics.map((diag) => diag.code)).toContain("SC4005");
});

test("a real generator declared Iterable reaches the same library refusal", () => {
  const result = prepare(
    "function* values(): Iterable<number> { yield 4; } " +
      "export function f(): number { let n = 0; for (const x of values()) n += x; return n; }",
  );
  expect(result.ok).toBe(false);
  if (!result.ok) expect(result.diagnostics.map((diag) => diag.code)).toContain("SC4005");
});

test("primitive collection cursors can be stored and drained without synthesizing a generator", () => {
  const result = prepare(
    "function sorted(values: Iterable<string>): string { return [...values].sort().join(','); } " +
      "export function f(): number { " +
      "const m = new Map<string, number>([['b', 5], ['a', 1]]); " +
      "const existing = sorted(m.keys()); " +
      "const st: { cursor: Iterator<string, undefined, undefined> } = { cursor: m.keys() }; " +
      "const alias = st.cursor; const one = st.cursor.next(); " +
      "m.delete('a'); m.set('c', 9); const two = alias.next(); " +
      "return existing.length + (one.done || two.done ? 0 : one.value.length + two.value.length); }",
  );
  if (!result.ok) throw new Error(result.diagnostics.map((diag) => diag.message).join("; "));
  expect(result.mod.functions.some((fn) => fn.generator !== undefined)).toBe(false);
});

test("a structural iterator implementation is not admitted as a builtin collection cursor", () => {
  const result = prepare(
    "export function f(): number { " +
      "const cursor: Iterator<number> = { next() { return {value: 1, done: false}; } }; " +
      "return cursor.next().value; }",
  );
  expect(result.ok).toBe(false);
});

test.each([
  "interface Holder { label: string }; " +
    "export function f(): number { " +
    "const map = new Map<string, Holder>([['a', { label: 'A' }], ['b', { label: 'B' }]]); " +
    "return [...map.keys()].join('').length; }",
  "interface Holder { label: string }; " +
    "export function f(): number { " +
    "const set = new Set<Holder>([{ label: 'A' }, { label: 'B' }]); " +
    "return [...set.keys(), ...set.values()].length; }",
])("an immediate collection spread drains without an owned cursor (%#)", (source) => {
  const result = prepare(source);
  if (!result.ok) throw new Error(result.diagnostics.map((diag) => diag.message).join("; "));
  expect(
    everyModuleNode(result.mod, {
      expr: (expr) => expr.kind !== "libCall" || expr.fn !== "dyn.newCollectionIterator",
      stmt: () => true,
      type: () => true,
    }),
  ).toBe(true);
  expect(result.mod.functions.some((fn) => fn.generator !== undefined)).toBe(false);
});
test("primitive projection cannot hide a cursor cycle in its backing Map", () => {
  const result = prepare(
    "interface Holder { cursor?: Iterator<string, undefined, undefined>; } " +
      "export function f(): number { " +
      "const holder: Holder = {}; const map = new Map<string, Holder>(); " +
      "map.set('key', holder); holder.cursor = map.keys(); return map.size; }",
  );
  expect(result.ok).toBe(false);
  if (!result.ok)
    expect(result.diagnostics.some((diag) => diag.message.includes("retain its own cursor"))).toBe(
      true,
    );
});

test.each([
  "interface Holder { label: string }; class Side { cursor?: Iterator<string, undefined, undefined> }; " +
    "function check(value: unknown): Holder { return value as Holder; } " +
    "export function f(): number { " +
    'const side = new Side(); const src = JSON.parse(\'{"label":"x"}\'); src.side = side; ' +
    "const map = new Map<string, Holder>(); map.set('k', check(src)); " +
    "side.cursor = map.keys(); return map.size; }",
  "interface Holder { label: string }; " +
    "interface Rich { label: string; cursor?: Iterator<string, undefined, undefined> }; " +
    "export function f(): number { " +
    "const rich: Rich = { label: 'x' }; const map = new Map<string, Holder>(); " +
    "map.set('k', rich); rich.cursor = map.keys(); return map.size; }",
])("an owned cursor refuses a record backing, including hidden properties (%#)", (source) => {
  const result = prepare(source);
  expect(result.ok).toBe(false);
  if (!result.ok)
    expect(result.diagnostics.some((diag) => diag.message.includes("retain its own cursor"))).toBe(
      true,
    );
});

test("fused Map.keys iteration does not need an owned cursor", () => {
  const result = prepare(
    "interface Holder { label: string }; " +
      "export function f(): number { " +
      "const map = new Map<string, Holder>([['key', { label: 'value' }]]); " +
      "let count = 0; for (const name of map.keys()) count += name.length; return count; }",
  );
  if (!result.ok) throw new Error(result.diagnostics.map((diag) => diag.message).join("; "));
  expect(result.mod.functions.some((fn) => fn.generator !== undefined)).toBe(false);
});

test("a checked widened collection cursor seeds a Set without a generator", () => {
  const result = prepare(
    "function count(input: Iterable<string>): number { return new Set(input).size; } " +
      "export function f(): number { " +
      "const map = new Map<string, number>([['yes', 1]]); " +
      "return count(map.keys()) + count(['yes', 'yes']) + count(new Set(['no'])); }",
  );
  if (!result.ok) throw new Error(result.diagnostics.map((diag) => diag.message).join("; "));
  expect(result.mod.functions.some((fn) => fn.generator !== undefined)).toBe(false);
});
