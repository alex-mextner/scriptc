import { expect, test } from "vitest";
import { blake3, blake3Hex } from "./blake3.js";

test("pure-TS BLAKE3-256 matches official BLAKE3 test vectors across single-block, single-chunk, and multi-chunk inputs", () => {
  // Official BLAKE3 vectors for empty string and "abc"
  expect(blake3Hex("")).toBe("af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262");
  expect(blake3Hex("abc")).toBe("6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85");

  // Official BLAKE3 reference test vectors (input[i] = i % 251)
  const seq = (len: number): Uint8Array => {
    const out = new Uint8Array(len);
    for (let i = 0; i < len; i++) out[i] = i % 251;
    return out;
  };
  expect(blake3Hex(seq(1))).toBe(
    "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213",
  );
  expect(blake3Hex(seq(64))).toBe(
    "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98",
  );
  expect(blake3Hex(seq(1024))).toBe(
    "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
  );
  expect(blake3Hex(seq(1025))).toBe(
    "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444",
  );
  expect(blake3Hex(seq(2048))).toBe(
    "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a",
  );
  expect(blake3Hex(seq(3072))).toBe(
    "b98cb0ff3623be03326b373de6b9095218513e64f1ee2edd2525c7ad1e5cffd2",
  );
  expect(blake3Hex(seq(10000))).toBe(
    "5f81f9e4ab67627b6b036d5d4e3bc40d9d3daa6fcc2b6dd07ab2bbf0a877da54",
  );
  const raw = blake3("abc");
  expect(raw).toBeInstanceOf(Uint8Array);
  expect(raw.length).toBe(32);
  expect(Buffer.from(raw).toString("hex")).toBe(
    "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85",
  );
});
