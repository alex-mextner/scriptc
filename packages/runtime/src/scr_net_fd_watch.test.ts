import { execFile } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { expect, test } from "vitest";
import { EXECUTABLE_RUNTIME_SOURCES } from "../../compiler/src/backend/native-toolchain.js";

const exec = promisify(execFile);

/* The net unit links beside the always-linked runtime and the poller
 * backends (each backend is empty off its platform), under AddressSanitizer
 * and UndefinedBehaviorSanitizer: the cases free tokens inside callbacks. */
test.skipIf(process.platform === "win32")(
	"a caller-owned descriptor is watched on the net unit's poller",
	async () => {
		const dir = await mkdtemp(join(tmpdir(), "scriptc-fd-watch-"));
		try {
			const bin = join(dir, "fd-watch");
			await exec("clang", [
				"-std=c11",
				"-O1",
				"-g",
				"-pthread",
				"-Wno-deprecated-declarations",
				"-fsanitize=address,undefined",
				...(process.platform === "linux" ? ["-D_GNU_SOURCE"] : []),
				join(import.meta.dirname, "scr_net_fd_watch.test.c"),
				...[
					...EXECUTABLE_RUNTIME_SOURCES,
					"scr_net.c",
					"scr_dyn_handle.c",
					"scr_stream_defaults.c",
					"scr_loop_kqueue.c",
					"scr_loop_epoll.c",
					"scr_loop_wsapoll.c",
				].map((name) => join(import.meta.dirname, name)),
				...(process.platform === "linux" ? ["-lm"] : []),
				"-o",
				bin,
			]);
			const result = await exec(bin, [], {
				timeout: 60000,
				env: { ...process.env, UBSAN_OPTIONS: "halt_on_error=1" },
			});
			expect(result.stdout).toBe(
				[
					"a readable descriptor ends the sleep, before or after it begins",
					"an undrained descriptor is reported again",
					"a closed watch leaves its descriptor open and unwatched",
					"a report of a closed registration reaches nobody",
					"a killed peer is seen without a wake",
					"",
				].join("\n"),
			);
		} finally {
			await rm(dir, { recursive: true, force: true });
		}
	},
);
