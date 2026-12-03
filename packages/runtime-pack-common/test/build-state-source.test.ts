import { spawnSync } from "node:child_process";
import { copyFile, mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import * as common from "../scripts/build-state.mjs";
import * as darwin from "../../runtime-darwin-arm64/scripts/build-state.mjs";

test("shared runtime build state loads without another platform package", async () => {
  const root = await mkdtemp(join(tmpdir(), "scriptc-runtime-state-source-"));
  try {
    const scripts = join(root, "packages", "runtime-pack-common", "scripts");
    await mkdir(scripts, { recursive: true });
    await copyFile(
      new URL("../scripts/build-state.mjs", import.meta.url),
      join(scripts, "build-state.mjs"),
    );
    const result = spawnSync(
      process.execPath,
      [
        "--input-type=module",
        "-e",
        [
          'import assert from "node:assert/strict";',
          'import { existsSync } from "node:fs";',
          'import { mkdir, utimes } from "node:fs/promises";',
          'import * as state from ' +
            '"./packages/runtime-pack-common/scripts/build-state.mjs";',
          'const { installRuntimePack, withBuildLock } = state;',
          'assert.equal(typeof installRuntimePack, "function");',
          'assert.equal(await withBuildLock("probe.lock", async () => 42), 42);',
          'assert.equal(existsSync("probe.lock"), false);',
          'await mkdir("abandoned.lock");',
          'await utimes("abandoned.lock", new Date(0), new Date(0));',
          'assert.equal(await withBuildLock("abandoned.lock", async () => 43), 43);',
          'assert.equal(existsSync("abandoned.lock"), false);',
        ].join("\n"),
      ],
      { cwd: root, encoding: "utf8", timeout: 5_000 },
    );
    expect(result.error).toBeUndefined();
    expect(result.status, result.stderr).toBe(0);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test("the existing Darwin entry exports the shared implementation", () => {
  expect(darwin.withBuildLock).toBe(common.withBuildLock);
  expect(darwin.installRuntimePack).toBe(common.installRuntimePack);
});
