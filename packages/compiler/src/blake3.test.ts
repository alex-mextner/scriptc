import { execFileSync } from "node:child_process";
import { mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test } from "vitest";
import { blake3, blake3Hex } from "./blake3.js";
import { compile } from "./index.js";

const EXPECTED_VECTORS: readonly [string, string][] = [
  ["empty", "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"],
  ["abc", "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"],
  ["1", "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"],
  ["64", "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"],
  ["1024", "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"],
  ["1025", "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"],
  ["2048", "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"],
  ["3072", "b98cb0ff3623be03326b373de6b9095218513e64f1ee2edd2525c7ad1e5cffd2"],
  ["10000", "5f81f9e4ab67627b6b036d5d4e3bc40d9d3daa6fcc2b6dd07ab2bbf0a877da54"],
];

test("pure-TS BLAKE3-256 matches official BLAKE3 test vectors across single-block, single-chunk, and multi-chunk inputs", () => {
  // Official BLAKE3 vectors for empty string and "abc"
  expect(blake3Hex("")).toBe(EXPECTED_VECTORS[0]![1]);
  expect(blake3Hex("abc")).toBe(EXPECTED_VECTORS[1]![1]);

  // Official BLAKE3 reference test vectors (input[i] = i % 251)
  const seq = (len: number): Uint8Array => {
    const out = new Uint8Array(len);
    for (let i = 0; i < len; i++) out[i] = i % 251;
    return out;
  };
  expect(blake3Hex(seq(1))).toBe(EXPECTED_VECTORS[2]![1]);
  expect(blake3Hex(seq(64))).toBe(EXPECTED_VECTORS[3]![1]);
  expect(blake3Hex(seq(1024))).toBe(EXPECTED_VECTORS[4]![1]);
  expect(blake3Hex(seq(1025))).toBe(EXPECTED_VECTORS[5]![1]);
  expect(blake3Hex(seq(2048))).toBe(EXPECTED_VECTORS[6]![1]);
  expect(blake3Hex(seq(3072))).toBe(EXPECTED_VECTORS[7]![1]);
  expect(blake3Hex(seq(10000))).toBe(EXPECTED_VECTORS[8]![1]);
  const raw = blake3("abc");
  expect(raw).toBeInstanceOf(Uint8Array);
  expect(raw.length).toBe(32);
  expect(Buffer.from(raw).toString("hex")).toBe(EXPECTED_VECTORS[1]![1]);
});

test("native-compiled BLAKE3 matches official test vectors with both Uint8Array and as-const tuple MSG_PERM", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-blake3-native-"));
  const blake3Path = join(dirname(fileURLToPath(import.meta.url)), "blake3.ts");
  try {
    await symlink(resolve(process.cwd(), "node_modules"), join(dir, "node_modules"));
    const tupleBlake3Path = join(dir, "blake3-tuple.ts");
    const blake3Src = await readFile(blake3Path, "utf8");
    const tupleBlake3Src = blake3Src.replace(
      /const MSG_PERM = [^\n;]+;/,
      "const MSG_PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8] as const;",
    );
    expect(tupleBlake3Src).not.toBe(blake3Src);
    await writeFile(tupleBlake3Path, tupleBlake3Src);

    const entry = join(dir, "main.ts");
    const binPath = join(dir, "main");
    await writeFile(
      entry,
      `
import { blake3Hex as hexTyped } from ${JSON.stringify(blake3Path)};
import { blake3Hex as hexTuple } from "./blake3-tuple.js";

const seq = (len: number): Uint8Array => {
  const out = new Uint8Array(len);
  for (let i = 0; i < len; i++) out[i] = i % 251;
  return out;
};
const inputs: [string, Uint8Array | string][] = [
  ["empty", ""],
  ["abc", "abc"],
  ["1", seq(1)],
  ["64", seq(64)],
  ["1024", seq(1024)],
  ["1025", seq(1025)],
  ["2048", seq(2048)],
  ["3072", seq(3072)],
  ["10000", seq(10000)],
];
for (const [label, input] of inputs) {
  console.log(label + ":" + hexTyped(input) + ":" + hexTuple(input));
}
`,
    );
    const res = await compile(entry, {
      outDir: dir,
      outPath: binPath,
      sanitize: process.env["SCRIPTC_SAN"] === "1",
    });
    expect(res.ok).toBe(true);
    const lines = execFileSync(binPath, { encoding: "utf8", timeout: 15000 }).trim().split("\n");
    expect(lines).toEqual(EXPECTED_VECTORS.map(([label, hex]) => `${label}:${hex}:${hex}`));
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}, 45000);
