import { execFileSync } from "node:child_process";
import { mkdtemp, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { expect, test } from "vitest";
import { compile } from "../src/index.js";

test("dynamic indexing and util.inspect on >=11-element tuples follow numeric position order", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-tuple-dyn-index-"));
  try {
    await symlink(resolve(process.cwd(), "node_modules"), join(dir, "node_modules"));
    const entry = join(dir, "main.ts");
    const binPath = join(dir, "main");
    await writeFile(
      entry,
      `
import { inspect } from "node:util";

const MSG_PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8] as const;
const MIXED = ["a", 1, "b", 3, "c", 5, "d", 7, "e", 9, "f", 11] as const;

function readPerm(i: number): number | undefined {
  return MSG_PERM[i];
}
function readMixed(i: number): string | number | undefined {
  return MIXED[i];
}

const permOut: string[] = [];
for (let i = 0; i < 16; i++) permOut.push(String(readPerm(i)));
console.log("perm:" + permOut.join(","));
console.log("oob:" + [readPerm(-1), readPerm(16), readPerm(1.5), readPerm(NaN)].map(String).join(","));

const mixedOut: string[] = [];
for (let i = 0; i < 12; i++) mixedOut.push(String(readMixed(i)));
console.log("mixed:" + mixedOut.join(","));
console.log("inspect:" + inspect(MSG_PERM, { compact: true }));
`,
    );
    const res = await compile(entry, {
      outDir: dir,
      outPath: binPath,
      sanitize: process.env["SCRIPTC_SAN"] === "1",
    });
    expect(res.ok).toBe(true);
    const out = execFileSync(binPath, { encoding: "utf8", timeout: 10000 }).trim().split("\n");
    expect(out).toEqual([
      "perm:2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8",
      "oob:undefined,undefined,undefined,undefined",
      "mixed:a,1,b,3,c,5,d,7,e,9,f,11",
      "inspect:[ 2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8 ]",
    ]);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}, 30000);
