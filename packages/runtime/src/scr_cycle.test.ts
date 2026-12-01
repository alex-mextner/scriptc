import { execFile } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { expect, test } from "vitest";
import { EXECUTABLE_RUNTIME_SOURCES } from "../../compiler/src/backend/native-toolchain.js";

const exec = promisify(execFile);

test.skipIf(process.platform === "win32")(
  "SCR_CYC_MAX_TYPES shrinks the cycle-type registry and traps past its capacity",
  async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-cycle-"));
    try {
      const bin = join(dir, "cycle");
      await exec("clang", [
        "-std=c11",
        "-O1",
        "-Wall",
        "-Wextra",
        "-Wno-deprecated-declarations",
        "-pthread",
        "-DSCR_CYC_MAX_TYPES=4",
        ...(process.platform === "linux" ? ["-D_GNU_SOURCE"] : []),
        join(import.meta.dirname, "scr_cycle.test.c"),
        ...EXECUTABLE_RUNTIME_SOURCES.map((name) => join(import.meta.dirname, name)),
        ...(process.platform === "linux" ? ["-lm"] : []),
        "-o",
        bin,
      ]);
      const failure = await exec(bin, []).then(
        () => null,
        (error: { stdout: string; stderr: string; signal: string | null }) => error,
      );
      expect(failure).not.toBeNull();
      expect(failure?.signal).toBe("SIGABRT");
      expect(failure?.stdout).toBe("registered 3 cycle types in a table of 4\n");
      expect(failure?.stderr).toContain("scriptc: too many cycle-collected types");
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  },
);

test.skipIf(process.platform === "win32")(
  "default lazy cycle-type registry keeps static storage tiny and grows slabs on demand",
  async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-cycle-lazy-"));
    try {
      const src = join(dir, "lazy_cycle.c");
      const bin = join(dir, "lazy_cycle");
      await writeFile(
        src,
        `
#include "scr_runtime.h"
#include <assert.h>
#include <stdio.h>

static ScrCycType types[300];
static void dummy_trace(void *p, void (*visit)(void *, void *), void *ctx) {
  (void)p;
  (void)visit;
  (void)ctx;
}
static void dummy_free(void *p) { (void)p; }

int main(void) {
  assert(sizeof(scr_cyc_type_slabs) <= 128);
  for (uint32_t s = 0; s < SCR_CYC_NSLABS; s++) {
    assert(scr_cyc_type_slabs[s] == NULL);
  }
  for (uint32_t i = 0; i < 300; i++) {
    types[i].trace = &dummy_trace;
    types[i].free_fn = &dummy_free;
    types[i].kind = (uint8_t)(i & 3u);
    uint32_t id = scr_cyc_type_id(&types[i]);
    assert(id == i + 1);
    ScrCycHdr hdr = {0};
    hdr.id = (uint16_t)id;
    const ScrCycType *entry = scr_cyc_type(&hdr);
    assert(entry->trace == &dummy_trace && entry->free_fn == &dummy_free);
    assert(entry->kind == (uint8_t)(i & 3u));
  }
  /* Second lookup returns the cached id without re-registering. */
  for (uint32_t i = 0; i < 300; i++) {
    uint32_t id = scr_cyc_type_id(&types[i]);
    assert(id == i + 1);
    ScrCycHdr hdr = {0};
    hdr.id = (uint16_t)id;
    assert(scr_cyc_type(&hdr)->kind == (uint8_t)(i & 3u));
  }
  puts("lazy slabs ok");
  return 0;
}
`,
      );
      await exec("clang", [
        "-std=c11",
        "-O1",
        "-Wall",
        "-Wextra",
        "-Wno-deprecated-declarations",
        "-fsanitize=address,undefined",
        "-DSCR_RC_AUDIT",
        "-pthread",
        "-I",
        import.meta.dirname,
        ...(process.platform === "linux" ? ["-D_GNU_SOURCE"] : []),
        src,
        ...EXECUTABLE_RUNTIME_SOURCES.map((name) => join(import.meta.dirname, name)),
        ...(process.platform === "linux" ? ["-lm"] : []),
        "-o",
        bin,
      ]);
      const { stdout } = await exec(bin, [], {
        env: { ...process.env, UBSAN_OPTIONS: "halt_on_error=1" },
      });
      expect(stdout.trim()).toBe("lazy slabs ok");
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  },
);
