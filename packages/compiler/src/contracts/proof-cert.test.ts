import { expect, test } from "vitest";
import {
  blake3Hex,
  parseProofCert,
  PROOF_CERT_SCHEMA,
  type HttscProofCert,
} from "./proof-cert.js";

test("pure-TS BLAKE3-256 matches official BLAKE3 test vectors across single-block, single-chunk, and multi-chunk inputs", () => {
  // Official BLAKE3 vectors for empty string and "abc"
  expect(blake3Hex("")).toBe(
    "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
  );
  expect(blake3Hex("abc")).toBe(
    "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85",
  );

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
});

test("parseProofCert accepts valid httsc-proof-cert/v1 and fails closed on schema violations", () => {
  const valid: HttscProofCert = {
    schema: PROOF_CERT_SCHEMA,
    prover: { tool: "httsc", version: "0.1.0" },
    modules: [
      {
        path: "src/kernel.ts",
        blake3: blake3Hex("export function f() {}"),
        functions: [
          {
            name: "f",
            span: { startByte: 0, endByte: 22, line: 1, col: 1 },
            claims: ["checkfree", "nothrow"],
            params: [{ index: 0, name: "buf", aspects: ["NonEmpty", "MinByteLength(32)"] }],
            disjointPairs: [[0, 1]],
            accesses: [
              {
                span: { startByte: 10, endByte: 16, line: 1, col: 11 },
                kind: "typedArrayGet",
                receiver: "buf",
                width: 4,
                rule: "counted-loop-slice",
                indexRange: { min: 0, max: 2147483647 },
              },
            ],
            nonZeroDivisors: [{ span: { startByte: 17, endByte: 20, line: 1, col: 18 } }],
          },
        ],
      },
    ],
  };

  const parsed = parseProofCert(JSON.stringify(valid));
  expect(parsed.ok).toBe(true);
  if (parsed.ok) {
    expect(parsed.loaded.certHash).toMatch(/^[0-9a-f]{64}$/);
    expect(parsed.loaded.modulesByBlake3.size).toBe(1);
  }

  // Bad schema
  expect(parseProofCert(JSON.stringify({ ...valid, schema: "httsc-proof-cert/v2" })).ok).toBe(false);
  // Malformed hex (uppercase)
  expect(
    parseProofCert(
      JSON.stringify({
        ...valid,
        modules: [{ ...valid.modules[0]!, blake3: "A".repeat(64) }],
      }),
    ).ok,
  ).toBe(false);
  // Malformed hex (wrong length)
  expect(
    parseProofCert(
      JSON.stringify({
        ...valid,
        modules: [{ ...valid.modules[0]!, blake3: "deadbeef" }],
      }),
    ).ok,
  ).toBe(false);
  // Invalid disjointPair (self-pair)
  expect(
    parseProofCert(
      JSON.stringify({
        ...valid,
        modules: [
          {
            ...valid.modules[0]!,
            functions: [{ ...valid.modules[0]!.functions[0]!, disjointPairs: [[0, 0]] }],
          },
        ],
      }),
    ).ok,
  ).toBe(false);
  // Invalid indexRange (min > max)
  expect(
    parseProofCert(
      JSON.stringify({
        ...valid,
        modules: [
          {
            ...valid.modules[0]!,
            functions: [
              {
                ...valid.modules[0]!.functions[0]!,
                accesses: [
                  {
                    ...valid.modules[0]!.functions[0]!.accesses![0]!,
                    indexRange: { min: 10, max: 5 },
                  },
                ],
              },
            ],
          },
        ],
      }),
    ).ok,
  ).toBe(false);
});
