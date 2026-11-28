import { execFile } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { expect, test } from "vitest";

const exec = promisify(execFile);

/* Both backends compile everywhere (each is empty off its platform), so the
 * one program proves the contract on the host's own poller, under
 * AddressSanitizer and UndefinedBehaviorSanitizer. */
test.skipIf(process.platform === "win32")(
	"a park's batch is drained once and follows the registrations",
	async () => {
		const dir = await mkdtemp(join(tmpdir(), "scriptc-park-"));
		try {
			const bin = join(dir, "park");
			await exec("clang", [
				"-std=c11",
				"-O1",
				"-g",
				"-pthread",
				"-fsanitize=address,undefined",
				join(import.meta.dirname, "scr_loop_park.test.c"),
				join(import.meta.dirname, "scr_loop_kqueue.c"),
				join(import.meta.dirname, "scr_loop_epoll.c"),
				...(process.platform === "linux" ? ["-lm"] : []),
				"-o",
				bin,
			]);
			const result = await exec(bin, [], {
				timeout: 60000,
				env: { ...process.env, UBSAN_OPTIONS: "halt_on_error=1" },
			});
			expect(result.stdout).toBe(
				"a park's batch is drained once and follows the registrations\n",
			);
			expect(result.stderr).toBe("");
		} finally {
			await rm(dir, { recursive: true, force: true });
		}
	},
);
