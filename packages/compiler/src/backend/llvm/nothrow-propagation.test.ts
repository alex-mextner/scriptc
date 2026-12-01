import { execFileSync } from "node:child_process";
import { mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { expect, test } from "vitest";
import { compile } from "../../index.js";

test("callers of pure internal helpers skip @scr_exc_active reloads while throwing helpers preserve unwinding", async () => {
  const source = `
import type { CheckFree, UInt64 } from "@scriptc/types";

function scanCell(dv: DataView, base: number, count: number, target: UInt64): CheckFree<number> {
  for (let i = 0; i < count; i++) {
    const val = dv.getBigUint64(base + i * 8, true);
    if (val === target) return i;
  }
  return -1;
}

function mixWord(x: UInt64, y: UInt64): UInt64 {
  return BigInt.asUintN(64, (x ^ y) + 1n);
}

function readSumInBounds(dv: DataView): number {
  let sum = 0;
  for (let i = 0; i + 4 <= dv.byteLength; i += 4) {
    sum += dv.getUint32(i, true);
  }
  return sum;
}

class LookupBase {
  find(k: number): number {
    return k;
  }
}

class TableLookup extends LookupBase {
  keys: Uint32Array;
  constructor(keys: Uint32Array) {
    super();
    this.keys = keys;
  }
  override find(k: number): CheckFree<number> {
    const a = this.keys;
    for (let i = 0; i < a.length; i++) {
      if (a[i] === k) return i;
    }
    return -1;
  }
}

class ThrowingLookup {
  find(k: number): number {
    if (k < 0) throw new RangeError("negative key");
    return k * 2;
  }
}

function maybeFail(x: number): number {
  if (x < 0) throw new RangeError("bad input");
  return x + 10;
}

export function lookupCaller(dv: DataView, base: number, count: number, target: UInt64): number {
  return scanCell(dv, base, count, target);
}

export function mixCaller(x: UInt64, y: UInt64): UInt64 {
  const a = mixWord(x, y);
  return mixWord(a, x >> 3n);
}

export function sumCaller(dv: DataView): number {
  return readSumInBounds(dv);
}

export function virtualCleanCaller(table: LookupBase, k: number): number {
  return table.find(k);
}

export function throwingCaller(x: number): number {
  return maybeFail(x);
}

export function virtualThrowingCaller(other: ThrowingLookup, k: number): number {
  return other.find(k);
}

const dv = new DataView(new ArrayBuffer(32));
dv.setBigUint64(0, 11n, true);
dv.setBigUint64(8, 22n, true);
dv.setBigUint64(16, 33n, true);
dv.setBigUint64(24, 44n, true);

const keys = new Uint32Array([5, 10, 15, 20]);
const table: LookupBase = new TableLookup(keys);
const other = new ThrowingLookup();

let caughtDirect = "";
try {
  throwingCaller(-1);
} catch (e) {
  caughtDirect = (e as Error).name + ":" + (e as Error).message;
}

let caughtVirtual = "";
try {
  virtualThrowingCaller(other, -2);
} catch (e) {
  caughtVirtual = (e as Error).name + ":" + (e as Error).message;
}

// Observe Error.stack so stack-frame tracking is active in the module.
const hasStack = (new Error("probe").stack ?? "").length > 0;

console.log(
  lookupCaller(dv, 0, 4, 33n),
  mixCaller(10n, 3n).toString(),
  sumCaller(dv),
  virtualCleanCaller(table, 15),
  throwingCaller(5),
  virtualThrowingCaller(other, 4),
  caughtDirect,
  caughtVirtual,
  hasStack,
);
`;
  const dir = await mkdtemp(join(tmpdir(), "scriptc-nothrow-prop-"));
  try {
    await symlink(resolve(process.cwd(), "node_modules"), join(dir, "node_modules"));
    const entry = join(dir, "main.ts");
    const llPath = join(dir, "main.ll");
    const binPath = join(dir, "main");
    await writeFile(entry, source);

    const llRes = await compile(entry, {
      outDir: dir,
      outPath: llPath,
      outputKind: "llvm",
      keepExports: true,
    });
    expect(llRes.ok).toBe(true);
    const ll = await readFile(llPath, "utf8");

    for (const name of [
      "scanCell",
      "lookupCaller",
      "mixCaller",
      "sumCaller",
      "virtualCleanCaller",
    ]) {
      const fnDef = new RegExp(
        `^define internal [^\\n]*@sc_b?f_${name}(?:\\.i32)?\\([^]*?^}`,
        "m",
      ).exec(ll)?.[0];
      expect(fnDef).toBeDefined();
      expect(fnDef).not.toContain("@scr_exc_active");
    }

    for (const name of ["throwingCaller", "virtualThrowingCaller"]) {
      const fnDef = new RegExp(
        `^define internal [^\\n]*@sc_b?f_${name}(?:\\.i32)?\\([^]*?^}`,
        "m",
      ).exec(ll)?.[0];
      expect(fnDef).toBeDefined();
      expect(fnDef).toContain("@scr_exc_active");
    }

    const binRes = await compile(entry, {
      outDir: dir,
      outPath: binPath,
      sanitize: process.env["SCRIPTC_SAN"] === "1",
    });
    expect(binRes.ok).toBe(true);
    const stdout = execFileSync(binPath, [], { encoding: "utf8", timeout: 10000 }).trim();
    const a = BigInt.asUintN(64, (10n ^ 3n) + 1n);
    const expectedMix = BigInt.asUintN(64, (a ^ (10n >> 3n)) + 1n);
    expect(stdout).toBe(
      `2 ${expectedMix} 110 2 15 8 RangeError:bad input RangeError:negative key true`,
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}, 30000);
