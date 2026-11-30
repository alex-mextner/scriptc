/* The canonical first-equal byte search loop:
 *
 *   for (let i = base; i < end; i = (i + 1) | 0) {
 *     if (receiver.getUint8(i) === needle) return (i - base) | 0;
 *   }
 *
 * over a DataView, or reading `receiver[i]` of a Uint8Array, with either
 * operand order of `===`. The shape only names the loop: running it as one
 * word or vector compare takes a proven fact about it (contracts/facts.ts
 * ByteSearchFact), and without one it stays this loop. */

import type { IrExpr, IrLocal, IrStmt } from "./ir.js";

type VarRef = IrExpr & { kind: "varRef" };

export interface ByteSearchLoop {
  readonly kind: "dataViewGet" | "typedArrayGet";
  /** The loop's counter, a fresh `let` only the update writes. */
  readonly index: string;
  readonly receiver: VarRef;
  readonly base: VarRef;
  readonly end: VarRef;
  readonly needle: VarRef;
}

const isRef = (e: IrExpr | null | undefined): e is VarRef => e?.kind === "varRef";

const isLiteral = (e: IrExpr, value: number): boolean =>
  e.kind === "numLit" && Object.is(e.value, value);

/** `x | 0`, as `x`. */
function int32Operand(e: IrExpr): IrExpr | null {
  return e.kind === "bin" && e.op === "|" && isLiteral(e.right, 0) ? e.left : null;
}

/** `a - b` of the locals `a` and `b`. */
function difference(e: IrExpr | null, a: string, b: string): boolean {
  return (
    e?.kind === "bin" &&
    e.op === "-" &&
    isRef(e.left) &&
    e.left.localId === a &&
    isRef(e.right) &&
    e.right.localId === b
  );
}

interface ByteRead {
  readonly kind: ByteSearchLoop["kind"];
  readonly receiver: VarRef;
}

/** A one-byte read of a local receiver at the counter `index`. */
function byteRead(e: IrExpr, index: string): ByteRead | null {
  if (e.kind !== "bytesIntrinsic" || e.args.length !== 1) return null;
  const receiver = e.receiver;
  const at = e.args[0]!;
  if (!isRef(receiver) || !isRef(at) || at.localId !== index) return null;
  if (e.method === "dvGetUint8") return { kind: "dataViewGet", receiver };
  return e.method === "get" && receiver.type.kind === "bytes" && receiver.type.elem === "u8"
    ? { kind: "typedArrayGet", receiver }
    : null;
}

/** A plain local of the function: not boxed for a closure, not a TDZ binding. */
function plain(locals: ReadonlyMap<string, IrLocal>, id: string): IrLocal | null {
  const local = locals.get(id);
  return local === undefined || local.boxed || local.tdz ? null : local;
}

/** `s` as the canonical byte search loop, or null. */
export function matchByteSearchLoop(
  s: IrStmt,
  locals: ReadonlyMap<string, IrLocal>,
): ByteSearchLoop | null {
  if (s.kind !== "for" || s.init?.kind !== "varDecl" || !isRef(s.init.init)) return null;
  const index = s.init.localId;
  const base = s.init.init;
  const cond = s.cond;
  if (cond?.kind !== "bin" || cond.op !== "<" || !isRef(cond.left) || !isRef(cond.right))
    return null;
  if (cond.left.localId !== index) return null;
  const end = cond.right;
  const step = s.update?.kind === "assign" && s.update.localId === index ? s.update.value : null;
  const sum = step === null ? null : int32Operand(step);
  if (sum === null || sum.kind !== "bin" || sum.op !== "+" || !isRef(sum.left)) return null;
  if (sum.left.localId !== index || !isLiteral(sum.right, 1)) return null;
  const test = s.body.length === 1 ? s.body[0]! : null;
  if (test?.kind !== "if" || test.else_ !== null || test.then.length !== 1) return null;
  const exit = test.then[0]!;
  if (exit.kind !== "return" || exit.value === null) return null;
  if (!difference(int32Operand(exit.value), index, base.localId)) return null;
  const eq = test.cond;
  if (eq.kind !== "bin" || eq.op !== "===") return null;
  const left = byteRead(eq.left, index);
  const read = left ?? byteRead(eq.right, index);
  const needle = left !== null ? eq.right : eq.left;
  if (read === null || !isRef(needle)) return null;
  const { kind, receiver } = read;
  const counter = plain(locals, index);
  if (counter === null || !counter.mutable || counter.type.kind !== "f64") return null;
  for (const operand of [base, end, needle]) {
    if (operand.localId === index || plain(locals, operand.localId)?.type.kind !== "f64")
      return null;
  }
  if (receiver.localId === index || plain(locals, receiver.localId) === null) return null;
  return { kind, index, receiver, base, end, needle };
}
