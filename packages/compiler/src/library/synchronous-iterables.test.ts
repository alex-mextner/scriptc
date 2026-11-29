import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { runFrontend } from "../frontend/pipeline.js";
import { loadProgram } from "../frontend/program-node.js";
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
