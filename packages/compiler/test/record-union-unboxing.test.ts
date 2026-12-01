import { spawnSync } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { compile } from "../src/index.js";

function extractFn(ll: string, pattern: RegExp): string {
  const m = pattern.exec(ll);
  if (!m) throw new Error(`missing LLVM function matching ${pattern}`);
  return m[0];
}

async function compileAndRun(
  source: string,
  extraEnv?: Record<string, string>,
): Promise<{ llvm: string; stdout: string }> {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-record-union-exec-"));
  const savedEnv: Record<string, string | undefined> = {};
  if (extraEnv) {
    for (const [k, v] of Object.entries(extraEnv)) {
      savedEnv[k] = process.env[k];
      process.env[k] = v;
    }
  }
  try {
    const entry = join(dir, "main.ts");
    const llPath = join(dir, "main.ll");
    const binPath = join(dir, "main.bin");
    await writeFile(entry, source);

    const llRes = await compile(entry, { outDir: dir, outPath: llPath, outputKind: "llvm" });
    if (!llRes.ok) {
      throw new Error(llRes.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    }
    const llvm = await readFile(llPath, "utf8");

    const binRes = await compile(entry, {
      outDir: dir,
      outPath: binPath,
      outputKind: "exe",
      sanitize: process.env["SCRIPTC_SAN"] === "1",
    });
    if (!binRes.ok) {
      throw new Error(binRes.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    }
    const run = spawnSync(binPath, [], { encoding: "utf8" });
    if (run.status !== 0) {
      throw new Error(
        `native binary exited ${run.status}: stderr=${run.stderr} stdout=${run.stdout}`,
      );
    }
    return { llvm, stdout: run.stdout };
  } finally {
    if (extraEnv) {
      for (const [k, v] of Object.entries(savedEnv)) {
        if (v === undefined) delete process.env[k];
        else process.env[k] = v;
      }
    }
    await rm(dir, { recursive: true, force: true });
  }
}

test("parseDecimal loop: 0 heap allocations in callee & caller, bit-exact native parity across ok/invalid/overflow/empty", async () => {
  const source = `
type ParseOk = { readonly ok: true; readonly value: number; readonly next: number };
type ParseErr = { readonly ok: false; readonly code: number; readonly offset: number };
type ParseResult = ParseOk | ParseErr;

function parseDecimal(buf: Uint8Array, start: number, end: number): ParseResult {
  if (start >= end) {
    return { ok: false, code: 1, offset: start };
  }
  let value = 0;
  for (let i = start; i < end; i++) {
    const b = buf[i]!;
    if (b < 48 || b > 57) {
      return { ok: false, code: 2, offset: i };
    }
    value = value * 10 + (b - 48);
    if (value > 9007199254740991) {
      return { ok: false, code: 3, offset: i };
    }
  }
  return { ok: true, value, next: end };
}

function bytesOf(s: string): Uint8Array {
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

function runBatch(inputs: Uint8Array[]): string {
  let okCount = 0;
  let errCount = 0;
  let acc = 0;
  const lines: string[] = [];
  for (let i = 0; i < inputs.length; i++) {
    const buf = inputs[i]!;
    const r = parseDecimal(buf, 0, buf.length);
    if (r.ok) {
      okCount++;
      acc += r.value + r.next;
      lines.push("OK:" + r.value + ":" + r.next);
    } else {
      errCount++;
      acc -= r.code * 100 + r.offset;
      lines.push("ERR:" + r.code + ":" + r.offset);
    }
  }
  return okCount + "|" + errCount + "|" + acc + "|" + lines.join(",");
}

const cases = [
  bytesOf("0"),
  bytesOf("42"),
  bytesOf("1234567890"),
  bytesOf(""),
  bytesOf("12x45"),
  bytesOf("abc"),
  bytesOf("9007199254740991"),
  bytesOf("9007199254740992"),
  bytesOf("99999999999999999999"),
  bytesOf("7"),
];
console.log(runBatch(cases));
`;

  const unboxed = await compileAndRun(source);
  const pd = extractFn(
    unboxed.llvm,
    /^define internal \{ i32, i32, i64, i64 \} @sc_bf_parseDecimal\.i32\([^\n]*\{[^]*?^}/m,
  );
  const runBatch = extractFn(
    unboxed.llvm,
    /^define internal ptr @sc_bf_runBatch\([^\n]*\{[^]*?^}/m,
  );
  expect(pd).not.toMatch(/@sc_rnew_|@scr_alloc/);
  expect(runBatch).toContain("call { i32, i32, i64, i64 } @sc_bf_parseDecimal.i32(");
  expect(runBatch).not.toMatch(/@sc_rnew_|@scr_arena_|@sc_stag\.|@sc_srelease\./);

  expect(unboxed.stdout.trim()).toBe(
    "5|5|9007200489307828|OK:0:1,OK:42:2,OK:1234567890:10,ERR:1:0,ERR:2:2,ERR:2:0,OK:9007199254740991:16,ERR:3:15,ERR:3:15,OK:7:1",
  );

  // Bit-exact parity against boxed baseline.
  const boxed = await compileAndRun(source, { SCRIPTC_UNBOX_RESULT: "0" });
  expect(unboxed.stdout).toBe(boxed.stdout);
}, 60_000);

test("owner-preservation & asymmetric multi-field loop: zero stale field bleed across ok/err reassignments", async () => {
  // Mirrors Astra result_abi.bend: `cold_sret_overwrites_old_error_but_not_from_the_success_arm`
  // and `register_return_preserves_completion`.
  const source = `
type OkArm = {
  readonly ok: true;
  readonly owner: number;
  readonly value: number;
  readonly next: number;
};
type ErrArm = {
  readonly ok: false;
  readonly owner: number;
  readonly code: number;
  readonly offset: number;
  readonly detail: number;
};
type SpanResult = OkArm | ErrArm;

function step(owner: number, mode: number, arg: number): SpanResult {
  if (mode === 0) {
    return { ok: true, owner, value: arg * 3, next: arg + 1 };
  }
  if (mode === 1) {
    return { ok: false, owner, code: 11, offset: arg, detail: arg * 100 + 7 };
  }
  return { ok: false, owner, code: 22, offset: arg + 5, detail: 0 };
}

function verifyLoop(): string {
  // Reassigned local (let r = ...; r = ...) exercises overwriting the exact same slot.
  let r: SpanResult = step(1, 1, 9);
  const out: string[] = [];
  const check = (expectedOwner: number): void => {
    // Re-read r through outer loop below
    void expectedOwner;
  };
  void check;
  const seq: [number, number, number][] = [
    [10, 1, 3],   // Err: owner=10, code=11, offset=3, detail=307
    [20, 0, 100], // Ok:  owner=20, value=300, next=101
    [30, 2, 4],   // Err: owner=30, code=22, offset=9, detail=0 (must NOT bleed detail=307!)
    [40, 1, 0],   // Err: owner=40, code=11, offset=0, detail=7 (must NOT bleed offset=9!)
    [50, 0, 0],   // Ok:  owner=50, value=0, next=1 (must NOT bleed value=300!)
    [60, 2, 12],  // Err: owner=60, code=22, offset=17, detail=0
  ];
  for (let i = 0; i < seq.length; i++) {
    const item = seq[i]!;
    r = step(item[0], item[1], item[2]);
    if (r.ok) {
      out.push("OK:" + r.owner + ":" + r.value + ":" + r.next);
    } else {
      out.push("ERR:" + r.owner + ":" + r.code + ":" + r.offset + ":" + r.detail);
    }
  }
  return out.join("|");
}

console.log(verifyLoop());
`;
  const unboxed = await compileAndRun(source);
  const stepFn = extractFn(
    unboxed.llvm,
    /^define internal \{ i32, i32, i64, i64, i64, i64 \} @sc_f_step\.i32\([^\n]*\{[^]*?^}/m,
  );
  expect(stepFn).not.toMatch(/@sc_rnew_|@scr_alloc/);
  expect(unboxed.stdout.trim()).toBe(
    "ERR:10:11:3:307|OK:20:300:101|ERR:30:22:9:0|ERR:40:11:0:7|OK:50:0:1|ERR:60:22:17:0",
  );
}, 60_000);

test("escape, identity, mutation, indirect call, bigint/string payloads, switch discriminant, and exceptions stay 100% sound", async () => {
  const source = `
type MixedRes =
  | { readonly ok: true; readonly value: bigint; readonly next: number }
  | { readonly ok: false; readonly code: number; readonly msg: string };

type KindRes =
  | { kind: "ok"; value: number }
  | { kind: "err"; code: number };

function parseBig(x: number): MixedRes {
  if (x === -99) throw new Error("boom");
  if (x < 0) return { ok: false, code: -x, msg: "err-" + (-x) };
  return { ok: true, value: BigInt(x) * 1000000000000n, next: x + 1 };
}

function classify(x: number): KindRes {
  if (x < 0) return { kind: "err", code: -x };
  return { kind: "ok", value: x * 2 };
}

function passthrough(r: KindRes): KindRes {
  return r;
}

function mainTest(): string {
  // 1. Unboxed bigint + dynamic string payload loop (exercises ptr-lane retain/release + reassignment).
  let bigAcc = 0n;
  let msgLen = 0;
  let cur: MixedRes = parseBig(1);
  for (let i = -3; i <= 3; i++) {
    cur = parseBig(i);
    if (cur.ok) {
      bigAcc += cur.value + BigInt(cur.next);
    } else {
      msgLen += cur.msg.length + cur.code;
    }
  }

  // 2. Exception unwind from inside unboxed producer.
  let caught = "";
  try {
    const boom = parseBig(-99);
    if (boom.ok) caught = "unreachable";
  } catch (e) {
    caught = (e as Error).message;
  }

  // 3. String discriminant switch (unboxed).
  let kindAcc = 0;
  for (let i = -2; i <= 2; i++) {
    const k = classify(i);
    switch (k.kind) {
      case "ok":
        kindAcc += k.value;
        break;
      case "err":
        kindAcc -= k.code;
        break;
    }
  }

  // 4. Escape into array + identity (===) + mutation + indirect call.
  const kept: KindRes[] = [];
  const e1 = classify(5);
  const e2 = classify(5);
  kept.push(e1);
  const sameId = passthrough(e1) === kept[0];
  const distinctId = e1 !== e2;
  if (e1.kind === "ok") e1.value = 777;
  const mutatedSeen = kept[0]!.kind === "ok" ? kept[0]!.value : -1;

  const indirect: (n: number) => KindRes = classify;
  const e3 = indirect(9);
  const indirectVal = e3.kind === "ok" ? e3.value : -1;

  // 5. Direct inline discriminant read without local binding.
  const inlineOk = classify(4).kind === "ok" && !parseBig(-1).ok;

  return [
    bigAcc.toString(),
    String(msgLen),
    caught,
    String(kindAcc),
    String(sameId),
    String(distinctId),
    String(mutatedSeen),
    String(indirectVal),
    String(inlineOk),
  ].join("|");
}

console.log(mainTest());
`;
  const unboxed = await compileAndRun(source);
  const parseBigFn = extractFn(
    unboxed.llvm,
    /^define internal \{ i32, i32, i64, ptr \} @sc_f_parseBig\.i32\([^\n]*\{[^]*?^}/m,
  );
  expect(parseBigFn).not.toMatch(/@sc_rnew_/);

  const boxed = await compileAndRun(source, { SCRIPTC_UNBOX_RESULT: "0" });
  expect(unboxed.stdout).toBe(boxed.stdout);
  expect(unboxed.stdout.trim()).toBe("6000000000010|21|boom|3|true|true|777|18|true");
}, 60_000);

test("borrowed pointer-field read on reassigned unboxed record-union local retains in statement frame without boxed fallback", async () => {
  const source = `
function caseBranch(x: number): { receiver: string; key: string; returns: boolean } | null {
  if (x < 0) return null;
  return { receiver: "r", key: "k" + x, returns: (x & 1) === 1 };
}
function caseBranchRuns(xs: number[]): number {
  let total = 0;
  let i = 0;
  while (i < xs.length) {
    const first = caseBranch(xs[i]!);
    if (first === null) {
      i++;
      continue;
    }
    const runReturns = new Map<string, boolean>();
    let branch: ReturnType<typeof caseBranch> = first;
    while (branch !== null && branch.receiver === first.receiver) {
      const earlier = runReturns.get(branch.key);
      if (earlier === false) break;
      if (earlier === undefined) runReturns.set(branch.key, branch.returns);
      total++;
      i++;
      branch = i < xs.length ? caseBranch(xs[i]!) : null;
    }
  }
  return total;
}
console.log(caseBranchRuns([1, 2, 3]), caseBranchRuns([-1, 2, 2, 1, 1]));
`;
  const unboxed = await compileAndRun(source);
  const runsFn = extractFn(
    unboxed.llvm,
    /^define internal double @sc_bf_caseBranchRuns\([^\n]*\{[^]*?^}/m,
  );
  expect(runsFn).toMatch(/call \{ i32, i32, ptr, ptr \} @sc_b?f_caseBranch/);
  expect(runsFn).not.toContain("load ptr, ptr %sc_l_branch_0");
  expect(unboxed.stdout.trim()).toBe("3 4");

  const boxed = await compileAndRun(source, { SCRIPTC_UNBOX_RESULT: "0" });
  expect(unboxed.stdout).toBe(boxed.stdout);
}, 60_000);
