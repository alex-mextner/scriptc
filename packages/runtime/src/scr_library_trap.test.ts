import { execFile } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { buildCFixture } from "../test/build-c.js";

const exec = promisify(execFile);

describe.skipIf(process.platform === "win32")("freestanding library trap formatting", () => {
  let dir = "";
  let bin = "";

  beforeAll(async () => {
    dir = await mkdtemp(join(tmpdir(), "scriptc-library-trap-"));
    bin = join(dir, "library-trap");
    await buildCFixture({
      output: bin,
      flags: [
        "-std=c11",
        "-O1",
        "-Wall",
        "-Wextra",
        "-Wno-deprecated-declarations",
        "-DSCR_LIB",
        "-fsanitize=address,undefined",
        ...(process.platform === "linux" ? ["-D_GNU_SOURCE"] : []),
      ],
      sources: ["scr_library_trap.test.c", "scr_library.c", "scr_number.c"].map((name) =>
        join(import.meta.dirname, name),
      ),
      libraries: process.platform === "linux" ? ["-lm"] : [],
    });
  });

  afterAll(async () => {
    if (dir !== "") await rm(dir, { recursive: true, force: true });
  });

  test("formats trap messages and special doubles without vsnprintf or stpcpy", async () => {
    const result = await exec(bin, [], {
      timeout: 5000,
      env: {
        ...process.env,
        ASAN_OPTIONS: "halt_on_error=1",
        UBSAN_OPTIONS: "halt_on_error=1",
      },
    });
    expect(result.stdout.trim()).toBe("ok");
    expect(result.stderr).toBe("");
  });

  test("scr_library.c and scr_number.c emit no undefined vsnprintf or stpcpy symbols", async () => {
    const libObj = join(dir, "scr_library.o");
    const numObj = join(dir, "scr_number.o");
    const cc = process.env["CC"] ?? "clang";
    const baseFlags = ["-std=c11", "-O2", "-c", "-DSCR_LIB", "-I", import.meta.dirname];
    await exec(cc, [...baseFlags, join(import.meta.dirname, "scr_library.c"), "-o", libObj]);
    await exec(cc, [...baseFlags, join(import.meta.dirname, "scr_number.c"), "-o", numObj]);
    const libSyms = (await exec("nm", ["-u", libObj])).stdout;
    const numSyms = (await exec("nm", ["-u", numObj])).stdout;
    expect(libSyms).not.toMatch(/\b_?vsnprintf\b/);
    expect(numSyms).not.toMatch(/\b_?stpcpy\b/);
  });
});
