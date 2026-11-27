import { spawnSync } from "node:child_process";
import { mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { compile } from "../src/index.js";

const repoRoot = join(import.meta.dirname, "../../..");

const source = `
import type { Int32, UInt64 } from "@scriptc/types";

class Box64 {
  hi: number;
  lo: number;
  raw: bigint;
  constructor(v: UInt64) {
    this.hi = Number(v >> 32n);
    this.lo = Number(v & 0xffffffffn);
    this.raw = v;
  }
}

class Tagged64 {
  tag: number;
  hi: number;
  lo: number;
  flags: number;
  constructor(tag: Int32, v: UInt64, flags: Int32) {
    this.tag = tag;
    this.hi = Number(v >> 32n);
    this.lo = Number(v & 0xffffffffn);
    this.flags = flags;
  }
}

const escaped: Escaped64[] = [];
class Escaped64 {
  raw: bigint;
  tag: number;
  constructor(v: UInt64, tag: Int32) {
    escaped.push(this);
    this.raw = v;
    this.tag = tag;
  }
}

class SubTagged64 extends Tagged64 {
  extra: number;
  constructor(tag: Int32, v: UInt64, flags: Int32, extra: Int32) {
    super(tag, v, flags);
    this.extra = extra;
  }
}

function pickHolder(holders: Box64[], idx: Int32, mask: UInt64): Box64 {
  return holders[idx + Number(mask & 1n)]!;
}

function readPicked(holders: Box64[], idx: Int32, mask: UInt64): number {
  return pickHolder(holders, idx, mask).lo;
}

function makeFromLit(): Box64 {
  return new Box64(0xdeadbeefcafebaben);
}

function makeFromLocal(x: UInt64): Box64 {
  const shifted: UInt64 = (x << 4n) ^ 0x1234n;
  return new Box64(shifted);
}

function makeFromField(src: Box64): Box64 {
  return new Box64(src.raw);
}

function makeTagged(tag: Int32, x: UInt64, flags: Int32): Tagged64 {
  return new Tagged64(tag, x, flags);
}

function makeEscaped(x: UInt64, tag: Int32): Escaped64 {
  return new Escaped64(x, tag);
}

function stackOnly(x: UInt64, tag: Int32): number {
  const tmp = new Tagged64(tag, x, 9);
  return tmp.tag + tmp.hi + tmp.lo + tmp.flags;
}

const a = makeFromLit();
const seed: UInt64 = 0x0123456789abcdefn;
const b = makeFromLocal(seed);
const c = makeFromField(a);
const d = makeTagged(7, 0xfedcba9876543210n, 3);
const e = makeEscaped(0x1122334455667788n, 5);
const s = stackOnly(0x0000000100000002n, 4);
const Ctor = Box64;
const f = new Ctor(0x8877665544332211n);
const g = new SubTagged64(9, 0x0f1e2d3c4b5a6978n, 2, 11);
const pickedLo = readPicked([a, b], 0, 1n);

console.log(a.hi.toString(16), a.lo.toString(16), a.raw.toString(16));
console.log(b.hi.toString(16), b.lo.toString(16), b.raw.toString(16));
console.log(c.hi.toString(16), c.lo.toString(16), c.raw.toString(16));
console.log(d.tag, d.hi.toString(16), d.lo.toString(16), d.flags);
console.log(e.raw.toString(16), e.tag, escaped.length);
console.log(s);
console.log(f.hi.toString(16), f.lo.toString(16), f.raw.toString(16));
console.log(g.tag, g.hi.toString(16), g.lo.toString(16), g.flags, g.extra);
console.log(pickedLo.toString(16));
`;

const fnBody = (ll: string, name: string): string => {
  const match = ll.match(
    new RegExp(
      `define internal [^\\n]+ @sc_(?:b)?f_${name}(?:\\.i32)?\\([^\\n]*\\)[^\\n]*\\{ ;[^\\n]*\\n([\\s\\S]*?)\\n\\}`,
    ),
  );
  if (!match) throw new Error(`missing LLVM function ${name}`);
  return match[1]!;
};

test.skipIf(process.platform === "win32")(
  "new with UInt64 and mixed Int32+UInt64 constructor params passes unboxed i64 and runs natively under speed optimization",
  async () => {
    const dir = await mkdtemp(join(tmpdir(), "scriptc-u64-ctor-"));
    try {
      await symlink(join(repoRoot, "node_modules"), join(dir, "node_modules"));
      const entry = join(dir, "main.ts");
      const llPath = join(dir, "main.ll");
      const binPath = join(dir, "program");
      await writeFile(entry, source);

      const llResult = await compile(entry, {
        outDir: dir,
        outPath: llPath,
        outputKind: "llvm",
        optimization: "speed",
      });
      if (!llResult.ok)
        throw new Error(llResult.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
      const ll = await readFile(llPath, "utf8");

      // Direct `new` with literal / local UInt64 args must pass `i64` into `.i32`
      // constructors with zero @sc_bigint_ / @scr_bigint_ boxing or runtime calls.
      const fromLit = fnBody(ll, "makeFromLit");
      expect(fromLit).toMatch(/call void @sc_(?:b)?f_[^(\s]+constructor\.i32\(ptr [^,]+, i64 /);
      expect(fromLit).not.toContain("@sc_bigint_");
      expect(fromLit).not.toContain("@scr_bigint_");

      const fromLocal = fnBody(ll, "makeFromLocal");
      expect(fromLocal).toMatch(/call void @sc_(?:b)?f_[^(\s]+constructor\.i32\(ptr [^,]+, i64 /);
      expect(fromLocal).not.toContain("@sc_bigint_");
      expect(fromLocal).not.toContain("@scr_bigint_");

      const fromField = fnBody(ll, "makeFromField");
      expect(fromField).toMatch(/call void @sc_(?:b)?f_[^(\s]+constructor\.i32\(ptr [^,]+, i64 /);

      const tagged = fnBody(ll, "makeTagged");
      expect(tagged).toMatch(
        /call void @sc_(?:b)?f_[^(\s]+constructor\.i32\(ptr [^,]+, i32 [^,]+, i64 [^,]+, i32 /,
      );
      expect(tagged).not.toContain("@sc_bigint_");
      expect(tagged).not.toContain("@scr_bigint_");

      const escapedFn = fnBody(ll, "makeEscaped");
      expect(escapedFn).toMatch(
        /call void @sc_(?:b)?f_[^(\s]+constructor\.i32\(ptr [^,]+, i64 [^,]+, i32 /,
      );
      expect(escapedFn).not.toContain("@sc_bigint_");
      expect(escapedFn).not.toContain("@scr_bigint_");

      const stackFn = fnBody(ll, "stackOnly");
      expect(stackFn).toMatch(
        /call void @sc_(?:b)?f_[^(\s]+constructor\.i32\(ptr [^,]+, i32 [^,]+, i64 [^,]+, i32 /,
      );
      expect(stackFn).not.toContain("@sc_bigint_");
      expect(stackFn).not.toContain("@scr_bigint_");

      const built = await compile(entry, {
        outDir: dir,
        outPath: binPath,
        optimization: "speed",
        sanitize: process.env["SCRIPTC_SAN"] === "1",
      });
      if (!built.ok)
        throw new Error(built.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));

      const run = spawnSync(built.binaryPath, [], { timeout: 30_000 });
      expect(run.error).toBeUndefined();
      expect(run.status).toBe(0);
      expect(run.stdout.toString()).toBe(
        [
          "deadbeef cafebabe deadbeefcafebabe",
          "12345678 9abcccc4 123456789abcccc4",
          "deadbeef cafebabe deadbeefcafebabe",
          "7 fedcba98 76543210 3",
          "1122334455667788 5 1",
          "16",
          "88776655 44332211 8877665544332211",
          "9 f1e2d3c 4b5a6978 2 11",
          "9abcccc4",
          "",
        ].join("\n"),
      );
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  },
);
