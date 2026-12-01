import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { loadFfiProfile } from "./ffi-manifest.js";

test("format 7 catalogs normalize Node bool and allocate distinct static callback slots", () => {
  const dir = mkdtempSync(join(tmpdir(), "scriptc-ffi-catalog-"));
  const file = join(dir, "ffi.json");
  try {
    const profile = {
      ffi_format: 7,
      frameworks: ["Foundation"],
      functions: [
        {
          name: "__scriptc_ffi_callback_0_0",
          symbol: "nativeBool",
          library: "native",
          params: ["bool"],
          returns: "bool",
        },
      ],
      callbacks: [{ library: "native", params: ["bool", "pointer"], returns: "bool", capacity: 2 }],
    };
    writeFileSync(file, JSON.stringify(profile));
    const result = loadFfiProfile(file);
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.profile.frameworks).toEqual(["Foundation"]);
    expect(result.profile.functions[0]).toMatchObject({ params: ["u8"], returns: "u8" });
    expect(result.profile.functions).toHaveLength(5);
    expect(new Set(result.profile.functions.map((fn) => fn.name)).size).toBe(5);
    const registrations = result.profile.functions.filter(
      (fn) => fn.callbackOperation === "register",
    );
    expect(registrations).toHaveLength(2);
    expect(registrations[0]?.params).toEqual([
      {
        callback: {
          id: "callback",
          params: ["u8", "pointer"],
          returns: "u8",
          lifetime: "retained",
          invoke: "script-thread",
        },
      },
    ]);
    for (const change of [
      { ffi_format: 6 },
      { frameworks: ["-framework"] },
      { frameworks: ["A", "A"] },
      { callbacks: [{ library: "native\0", params: [], returns: "void" }] },
      ...[0, 257, 1.5].map((capacity) => ({
        callbacks: [{ library: "native", params: [], returns: "void", capacity }],
      })),
      { callbacks: [{ library: "native", params: ["cstring"], returns: "void" }] },
    ]) {
      writeFileSync(file, JSON.stringify({ ...profile, ...change }));
      expect(loadFfiProfile(file).ok).toBe(false);
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test.each(["i64", "u64", "pointer"])("%s requires format 7 across calls and callbacks", (cls) => {
  const dir = mkdtempSync(join(tmpdir(), "scriptc-ffi-wide-version-"));
  const file = join(dir, "ffi.json");
  try {
    for (const placement of ["parameter", "return", "callback-parameter", "callback-return"]) {
      const callback = {
        id: "cb",
        params: [placement === "callback-parameter" ? cls : "f64"],
        returns: placement === "callback-return" ? cls : "f64",
        lifetime: "call",
      };
      const fn = {
        name: "native",
        symbol: "native",
        params: placement.startsWith("callback-")
          ? [{ callback }]
          : [placement === "parameter" ? cls : "f64"],
        returns: placement === "return" ? cls : "f64",
      };
      for (let format = placement.startsWith("callback-") ? 2 : 1; format <= 7; format++) {
        writeFileSync(file, JSON.stringify({ ffi_format: format, functions: [fn] }));
        const result = loadFfiProfile(file);
        expect(result.ok).toBe(format === 7);
        if (!result.ok)
          expect(result.diagnostics[0]?.message).toContain(`class '${cls}' requires ffi_format 7`);
      }
    }
    writeFileSync(
      file,
      JSON.stringify({
        ffi_format: 7,
        functions: [
          {
            name: "native",
            symbol: "native",
            params: [
              {
                callback: {
                  id: "cb",
                  params: [cls, { context: "cb" }],
                  returns: "void",
                  lifetime: "retained",
                  invoke: "foreign",
                },
              },
              { context: "cb" },
            ],
            returns: "void",
          },
        ],
      }),
    );
    const result = loadFfiProfile(file);
    expect(result.ok).toBe(false);
    if (!result.ok)
      expect(result.diagnostics[0]?.message).toContain(
        "does not support 64-bit or pointer arguments yet",
      );
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test.each(["f32", "i8", "u16", "i16"])("%s requires format 6 at every ABI position", (cls) => {
  const dir = mkdtempSync(join(tmpdir(), "scriptc-ffi-version-"));
  const file = join(dir, "ffi.json");
  try {
    for (const placement of ["parameter", "return", "callback-parameter", "callback-return"]) {
      const callback = {
        id: "convert",
        params: [placement === "callback-parameter" ? cls : "f64"],
        returns: placement === "callback-return" ? cls : "f64",
        lifetime: "call",
      };
      const fn = {
        name: "native",
        symbol: "native",
        params: placement.startsWith("callback-")
          ? [{ callback }]
          : [placement === "parameter" ? cls : "f64"],
        returns: placement === "return" ? cls : "f64",
      };
      for (let format = placement.startsWith("callback-") ? 2 : 1; format <= 6; format++) {
        writeFileSync(file, JSON.stringify({ ffi_format: format, functions: [fn] }));
        const result = loadFfiProfile(file);
        if (format === 6) expect(result.ok).toBe(true);
        else {
          expect(result.ok).toBe(false);
          if (!result.ok)
            expect(result.diagnostics[0]?.message).toContain(
              `class '${cls}' requires ffi_format 6`,
            );
        }
      }
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("mutable byte spans require format 6 and cannot be returns or callback arguments", () => {
  const dir = mkdtempSync(join(tmpdir(), "scriptc-ffi-mutable-"));
  const file = join(dir, "ffi.json");
  try {
    for (let format = 1; format <= 6; format++) {
      writeFileSync(
        file,
        JSON.stringify({
          ffi_format: format,
          functions: [{ name: "fill", symbol: "fill", params: ["mutable-bytes"], returns: "void" }],
        }),
      );
      const result = loadFfiProfile(file);
      expect(result.ok).toBe(format === 6);
      if (!result.ok) expect(result.diagnostics[0]?.message).toContain("requires ffi_format 6");
    }
    for (const fn of [
      { name: "fill", symbol: "fill", params: [], returns: "mutable-bytes" },
      {
        name: "fill",
        symbol: "fill",
        params: [
          { callback: { id: "cb", params: ["mutable-bytes"], returns: "void", lifetime: "call" } },
        ],
        returns: "void",
      },
    ]) {
      writeFileSync(file, JSON.stringify({ ffi_format: 6, functions: [fn] }));
      expect(loadFfiProfile(file).ok).toBe(false);
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("format 8 borrowed-bytes returns name an integer owner and a release of the same class", () => {
  const dir = mkdtempSync(join(tmpdir(), "scriptc-ffi-borrowed-"));
  const file = join(dir, "ffi.json");
  const view = (borrow: unknown, params: unknown[] = ["i32"]) => ({
    name: "lockedView",
    symbol: "locked_view",
    params,
    returns: { "borrowed-bytes": borrow },
  });
  const free = { name: "lockedFree", symbol: "locked_free", params: ["i32"], returns: "void" };
  const load = (format: number, functions: unknown[]) => {
    writeFileSync(file, JSON.stringify({ ffi_format: format, functions }));
    return loadFfiProfile(file);
  };
  try {
    const accepted = load(8, [view({ owner: 0, released_by: "lockedFree" }), free]);
    expect(accepted.ok).toBe(true);
    if (accepted.ok)
      expect(accepted.profile.functions[0]?.returns).toEqual({
        borrowedBytes: { owner: 0, releasedBy: "lockedFree" },
      });

    const refused: [number, unknown[], string][] = [
      [
        7,
        [view({ owner: 0, released_by: "lockedFree" }), free],
        "'functions[0].returns' must be a string",
      ],
      [8, [view({ owner: 1, released_by: "lockedFree" }), free], "'lockedView' has 1 parameter(s)"],
      [8, [view({ owner: -1, released_by: "lockedFree" }), free], "must be a parameter index"],
      [
        8,
        [view({ owner: 0, released_by: "lockedFree" }, ["f64"]), { ...free, params: ["f64"] }],
        "which must be one of",
      ],
      [8, [view({ owner: 0, released_by: "lockedFree" }, ["bytes"]), free], "which must be one of"],
      [8, [view({ owner: 0, released_by: "missing" }), free], "not a function of this manifest"],
      [
        8,
        [view({ owner: 0, released_by: "lockedView" }), free],
        "names the borrowing function itself",
      ],
      [
        8,
        [view({ owner: 0, released_by: "lockedFree" }), { ...free, params: ["u32"] }],
        "parameter 0 must have the owner's class 'i32'",
      ],
      [
        8,
        [view({ owner: 0, released_by: "lockedFree" }), { ...free, params: [] }],
        "parameter 0 must have the owner's class 'i32'",
      ],
      [8, [view({ owner: 0, released_by: "lockedFree", extra: 1 }), free], "unknown field"],
      [
        8,
        [view({ owner: 0, released_by: "lockedFree" }), { ...free, params: ["i32", "bytes"] }],
        "must take no bytes, mutable-bytes, callback or context parameter",
      ],
      [
        8,
        [
          view({ owner: 0, released_by: "lockedFree" }),
          { ...free, params: ["i32", "mutable-bytes"] },
        ],
        "must take no bytes, mutable-bytes, callback or context parameter",
      ],
      [
        8,
        [
          view({ owner: 0, released_by: "lockedFree" }),
          {
            ...free,
            params: [
              "i32",
              { callback: { id: "cb", params: [], returns: "void", lifetime: "call" } },
            ],
          },
        ],
        "must take no bytes, mutable-bytes, callback or context parameter",
      ],
      [8, [view({ owner: 0 }), free], "released_by' must be a string"],
      [
        8,
        [{ ...view({ owner: 0, released_by: "lockedFree" }), library: "native" }, free],
        "exposes only scalar and pointer signatures",
      ],
      [
        8,
        [{ ...free, returns: "borrowed-bytes" }],
        "or a borrowed-bytes object, got 'borrowed-bytes'",
      ],
    ];
    for (const [format, functions, message] of refused) {
      const result = load(format, functions);
      expect(result.ok, message).toBe(false);
      if (!result.ok) expect(result.diagnostics[0]?.message).toContain(message);
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("wasm_module defaults on root and overrides per function", () => {
  const dir = mkdtempSync(join(tmpdir(), "scriptc-ffi-wasm-module-"));
  const file = join(dir, "ffi.json");
  try {
    writeFileSync(
      file,
      JSON.stringify({
        ffi_format: 7,
        wasm_module: "host",
        functions: [
          { name: "fnA", symbol: "fn_a", params: ["i32"], returns: "i32" },
          { name: "fnB", symbol: "fn_b", wasm_module: "custom", params: ["i32"], returns: "i32" },
        ],
      }),
    );
    const ok = loadFfiProfile(file);
    expect(ok.ok).toBe(true);
    if (ok.ok) {
      expect(ok.profile.functions[0]?.wasmModule).toBe("host");
      expect(ok.profile.functions[1]?.wasmModule).toBe("custom");
    }

    for (const bad of [
      { ffi_format: 7, wasm_module: "", functions: [] },
      { ffi_format: 7, wasm_module: "a\0b", functions: [] },
      {
        ffi_format: 7,
        functions: [{ name: "fnA", symbol: "fn_a", wasm_module: "", params: [], returns: "void" }],
      },
    ]) {
      writeFileSync(file, JSON.stringify(bad));
      expect(loadFfiProfile(file).ok).toBe(false);
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
