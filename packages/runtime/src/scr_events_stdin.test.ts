import { execFile } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { EXECUTABLE_RUNTIME_SOURCES } from "../../compiler/src/backend/native-toolchain.js";
import { buildCFixture } from "../test/build-c.js";

const exec = promisify(execFile);

describe.skipIf(process.platform === "win32")("events stdin loop termination", () => {
  let dir = "";
  let bin = "";

  beforeAll(async () => {
    dir = await mkdtemp(join(tmpdir(), "scriptc-events-stdin-"));
    bin = join(dir, "events-stdin");
    await buildCFixture({
      output: bin,
      flags: [
        "-std=c11",
        "-O1",
        "-Wall",
        "-Wextra",
        "-Wno-deprecated-declarations",
        "-pthread",
        "-fsanitize=address,undefined",
        "-DSCR_RC_AUDIT",
        ...(process.platform === "linux" ? ["-D_GNU_SOURCE"] : []),
      ],
      sources: [
        "scr_events_stdin.test.c",
        "scr_events.c",
        "scr_async_dyn.c",
        ...EXECUTABLE_RUNTIME_SOURCES,
      ].map((name) => join(import.meta.dirname, name)),
      libraries: process.platform === "linux" ? ["-lm"] : [],
    });
  });

  afterAll(async () => {
    if (dir !== "") await rm(dir, { recursive: true, force: true });
  });

  test.each([
    ["devnull", "devnull: ok\n"],
    ["closed-fd", "closed-fd: ok\n"],
    ["closed-fd-error", "closed-fd-error: ok\n"],
    ["pipe-eof", "pipe-eof: ok\n"],
    ["pipe-data-then-eof", "pipe-data-then-eof: ok\n"],
    ["paused-for-await", "paused-for-await: ok\n"],
    ["buffered-eof-resume", "buffered-eof-resume: ok\n"],
  ])("%s exits without spinning", async (mode, expected) => {
    const result = await exec(bin, [mode], {
      timeout: 5000,
      env: {
        ...process.env,
        ASAN_OPTIONS: "halt_on_error=1",
        UBSAN_OPTIONS: "halt_on_error=1",
      },
    });
    expect(result.stdout).toBe(expected);
    expect(result.stderr).toBe("");
  });
});
