import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { beforeAll, expect, test } from "vitest";

const execFileAsync = promisify(execFile);
const testDir = import.meta.dirname;
const bin = join(testDir, "build", "test_string");
const STRING_RUNTIME_SOURCES = [
  "scr_string.c",
  "scr_number.c",
  // scr_str_split returns a real string[]: the array module and its
  // own dependencies join the link (the array.test.ts set).
  "scr_array.c",
  "scr_arena.c",
  // Checked-value collection equality shares the native JSON value runtime.
  "scr_json.c",
  "scr_map.c",
  "scr_union.c",
  "scr_bigint.c",
  "scr_closure.c",
  "scr_bytes.c",
  "scr_shared.c",
  "scr_lib.c",
  "scr_hash.c",
  "scr_console.c",
  "scr_path.c",
  "scr_url.c",
  "scr_url_params.c",
  "scr_error.c",
  "scr_exception.c",
  "scr_object.c",
  "scr_cycle.c",
  "scr_alloc.c",
] as const;

// Compiles the C-side oracle test once for both tests below. Built with
// ASan + the RC audit so the oracle run also proves the new string
// functions neither leak nor double-free across ~26k calls.
beforeAll(async () => {
  await mkdir(join(testDir, "build"), { recursive: true });
  await execFileAsync("clang", [
    "-std=c11",
    "-O1",
    "-Wall",
    "-Wextra",
    "-fsanitize=address",
    "-DSCR_RC_AUDIT",
    "-DSCR_SIDX_TEST",
    ...(process.platform === "linux" ? ["-D_GNU_SOURCE"] : []),
    "-o",
    bin,
    join(testDir, "test_string.c"),
    ...STRING_RUNTIME_SOURCES.map((name) => join(testDir, "../src", name)),
    ...(process.platform === "linux" ? ["-lm"] : []),
  ]);
});

// Runs against the committed case file generated from Node via
// gen-string-cases.mjs. The first test below also verifies the checked-in
// oracle against the generator, so a stale result cannot pass. Covers UTF-16
// length/charCodeAt/indexOf/includes/startsWith/endsWith/slice/repeat/
// trim/trimStart/trimEnd/split/padStart/padEnd/charAt plus parseInt over
// ASCII, Latin-1, CJK, astral, and combining-mark strings, including the
// documented lone-surrogate → U+FFFD divergence.
//
// parseInt cases whose Node answer differs between arm64 and x64 are
// recorded once per architecture ("parseInt.arm64" / "parseInt.x64", see
// ARCH_PARSEINT in gen-string-cases.mjs), so the generated file is the same
// on either machine and the C harness checks this architecture's answer.
test("committed string oracle matches Node", async () => {
  const caseFile = join(testDir, "string-cases.txt");
  const [{ stdout }, committed] = await Promise.all([
    execFileAsync(process.execPath, [join(testDir, "gen-string-cases.mjs")], {
      maxBuffer: 2 * 1024 * 1024,
    }),
    readFile(caseFile, "utf8"),
  ]);
  const generated = stdout.split("\n");
  const expected = committed.split("\n");
  expect(generated).toHaveLength(expected.length);
  expect(generated.filter((line, index) => line !== expected[index])).toEqual([]);
});

test("string methods match Node on committed oracle cases", async () => {
  const r = await execFileAsync(bin, [join(testDir, "string-cases.txt")]).then(
    (v) => ({ stderr: v.stderr }),
    (e: Error & { stderr?: string }) => ({ stderr: e.stderr ?? "" }),
  );
  expect(r.stderr.trim()).toMatch(/^(\d+)\/\1 cases passed$/);
});

// A template literal of strings and numbers allocates exactly its length:
// numbers format before the result is sized, not into a reserved maximum.
test("template-literal concatenation allocates its exact length", async () => {
  const { stderr } = await execFileAsync(bin, ["--concat-capacity"]);
  expect(stderr.trim()).toBe("0 concat capacity failures");
});

// repeat(count) with count < 0 or Infinity is Node's catchable RangeError
// ("Invalid count value: -1"); the runtime leaves it pending.
test.each([
  ["--crash-repeat", "-1"],
  ["--crash-repeat-inf", "Infinity"],
])("repeat throws a catchable RangeError (%s)", async (mode, shown) => {
  const { stderr } = await execFileAsync(bin, [mode]);
  expect(stderr).toContain(`Uncaught RangeError: Invalid count value: ${shown}`);
});

// Compact UTF-16 length table (the 128-slot configuration used on freestanding
// wasm32): hash slot indexing must stay strictly inside [0, SCR_U16LEN_N) under
// ASan/UBSan and the RC audit across hundreds of long non-ASCII strings.
test.skipIf(process.platform === "win32")(
  "compact SCR_U16LEN_BITS=7 UTF-16 length table stays in bounds under ASan/UBSan + RC audit",
  async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-u16len-compact-"));
    try {
      const src = join(dir, "u16len_compact.c");
      const out = join(dir, "u16len_compact");
      const runtimeSrc = join(testDir, "../src");
      await writeFile(
        src,
        `
#include "scr_runtime.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

long scr_str_live_count(void); /* provided by scr_string.c */

int main(void) {
  enum { N = 256 };
  ScrStr *strs[N];
  char buf[160];
  for (int i = 0; i < N; i++) {
    /* > 64 bytes with multi-byte UTF-8 (U+00E9, 2 bytes -> 1 UTF-16 unit) and
     * an astral scalar (U+1F600, 4 bytes -> 2 UTF-16 units). */
    int n = snprintf(buf, sizeof(buf),
                     "u16len-compact-table-probe-prefix-0123456789abcdef-\\xc3\\xa9-\\xf0\\x9f\\x98\\x80-item-%04d",
                     i);
    assert(n > 64);
    strs[i] = scr_str_new(buf, (size_t)n);
    assert(strs[i] != NULL);
    /* Bytes: n. U+00E9 saves 1 unit (2->1); U+1F600 saves 2 units (4->2). */
    double expected = (double)(n - 3);
    assert(scr_str_utf16_len(strs[i]) == expected);
    assert(scr_str_utf16_len(strs[i]) == expected);
    scr_str_note_utf16_len(strs[i], (size_t)expected);
    assert(scr_str_utf16_len(strs[i]) == expected);
  }
  for (int i = 0; i < N; i++) {
    scr_str_release(strs[i]);
  }
#ifdef SCR_RC_AUDIT
  assert(scr_str_live_count() == 0);
#endif
  puts("u16len compact ok");
  return 0;
}
`,
      );
      await execFileAsync("clang", [
        "-std=c11",
        "-O1",
        "-Wall",
        "-Wextra",
        "-Wno-deprecated-declarations",
        "-fsanitize=address,undefined",
        "-DSCR_RC_AUDIT",
        "-DSCR_U16LEN_BITS=7",
        "-pthread",
        "-I",
        runtimeSrc,
        ...(process.platform === "linux" ? ["-D_GNU_SOURCE"] : []),
        src,
        ...STRING_RUNTIME_SOURCES.map((name) => join(runtimeSrc, name)),
        ...(process.platform === "linux" ? ["-lm"] : []),
        "-o",
        out,
      ]);
      const { stdout } = await execFileAsync(out, [], {
        env: { ...process.env, UBSAN_OPTIONS: "halt_on_error=1" },
      });
      expect(stdout.trim()).toBe("u16len compact ok");
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  },
  60_000,
);
