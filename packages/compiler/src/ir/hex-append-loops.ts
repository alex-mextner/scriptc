import { findBytesHeaderMutators } from "./bytes-header-mutators.js";
import { optionalCharRead } from "./char-unit-locals.js";
import { singleLiteralGlobals } from "./constant-globals.js";
import { walkStmtFields } from "./fields.generated.js";
import { matchIntegerCountedForLoop } from "./integer-loops.js";
import {
  BOOL,
  F64,
  STRING,
  type IrExpr,
  type IrFunction,
  type IrModule,
  type IrStmt,
} from "./ir.js";
import { type IrNodeIndex, type IrNodeKind, lacksKinds } from "./node-index.js";

type LocalRef = IrExpr & { kind: "varRef" };

/** Buffer's "hex" digits: a byte encodes as the digit of its high nibble,
 * then the digit of its low nibble. */
const HEX_DIGITS = "0123456789abcdef";

const CONCAT_KINDS: readonly IrNodeKind[] = ["strConcat"];

/** A function that returns Buffer's "hex" encoding of a byte view, built by
 * appending two digits per byte to an empty string, makes it with one call
 * of the runtime's encoder (`bytes.toString("hex")`), which allocates the
 * result once at its size where the appends grow it 2n times.
 *
 * The body is `let out = ""`, optionally `const n = bytes.length` or
 * `bytes.length | 0`, statements that name none of the loop's bindings, the
 * loop, and `return out`. The loop counts `i` from 0 by 1 (`i + 1` or
 * `(i + 1) | 0`) on `i < bytes.length` or `i < n` over a Uint8Array or
 * Buffer parameter `bytes`. Its body declares `b` as `bytes[i]` (also
 * `| 0` or `& 0xff`) and appends the digits at `b`'s high nibble (`b >>> 4`
 * or `b >> 4`, also masked with `& 0xf`) and low nibble (`b & 0xf`), in that
 * order, read by `[]` or `charAt` from the digits' literal or from a module
 * constant whose one write stores it (singleLiteralGlobals), in two appends
 * or in one append of the pair of `charAt` reads (a pair of `[]` reads adds
 * two optional values, which the frontend lowers as a union addition, and
 * is not matched).
 * return follows the loop, so nothing reads the counter or the byte after
 * it.
 *
 * An empty view returns the "" literal, as the loop does. A view of 2^31
 * bytes or more truncates `n = bytes.length | 0`: the loop then reads
 * nothing when `n <= 0` and the first `n` bytes otherwise, which
 * `bytes.toString("hex", 0, n)` encodes. On `i < bytes.length` a counter
 * stepped as `(i + 1) | 0` cannot wrap: the appends exhaust a string's
 * capacity (2^31 - 1 bytes) before it reaches 2^31, as the encoder's one
 * allocation does. The encoder reads each byte once, as the loop does,
 * where no other thread writes the view: programs with workers or
 * per-thread library instances (whose encoder copies a shared view first,
 * SCR_BYTES_SNAPSHOT) and programs whose view headers may change keep their
 * loops. `nodes`, an index of `mod`, lets the pass skip the functions
 * without a string concatenation. */
export function encodeHexAppendLoops(mod: IrModule, nodes?: IrNodeIndex): IrModule {
  if (mod.workers === true || mod.threadInstances === true || mod.bytesHeadersMutable === true)
    return mod;
  const headerMutators = findBytesHeaderMutators(mod);
  const concats = nodes?.scan(CONCAT_KINDS);
  let tables: ReadonlyMap<string, true> | undefined;
  const digitTables = (): ReadonlyMap<string, true> =>
    (tables ??= singleLiteralGlobals(
      mod,
      (g) => g.type.kind === "string",
      (value) => (value.kind === "strLit" && value.value === HEX_DIGITS ? true : null),
      nodes,
    ));
  let changed = false;
  const functions = mod.functions.map((fn) => {
    if (headerMutators.has(fn.name) || lacksKinds(fn, concats)) return fn;
    const body = hexEncodingBody(fn, digitTables);
    if (body === null) return fn;
    changed = true;
    return { ...fn, body };
  });
  return changed ? { ...mod, functions } : mod;
}

/** `fn`'s body with the loop replaced by the encoder's call, or null when
 * the body is not the one encodeHexAppendLoops names. */
function hexEncodingBody(
  fn: IrFunction,
  digitTables: () => ReadonlyMap<string, true>,
): IrStmt[] | null {
  const body = fn.body;
  const k = body.length - 2;
  const loop = body[k];
  const ret = body[k + 1];
  if (loop?.kind !== "for" || ret?.kind !== "return" || ret.value?.kind !== "varRef") return null;
  const out = ret.value.localId;
  const locals = new Map(fn.locals.map((l) => [l.id, l]));
  const counted = matchIntegerCountedForLoop(loop, locals);
  if (counted === null || counted.step !== 1 || counted.inclusive || counted.followers.length > 0)
    return null;
  const start = counted.start;
  if (start.kind !== "numLit" || start.value !== 0 || Object.is(start.value, -0)) return null;
  const i = counted.localId;
  const [decl, ...appends] = loop.body;
  if (decl?.kind !== "varDecl" || decl.init === null) return null;
  const b = decl.localId;
  const bytes = byteRead(decl.init, i);
  if (
    bytes === null ||
    locals.get(b)?.boxed ||
    locals.get(bytes.localId)?.boxed ||
    !fn.params.some((p) => p.localId === bytes.localId)
  )
    return null;
  const digits = appendedDigits(appends, out);
  if (
    digits === null ||
    !digitRead(digits[0], b, "high", digitTables) ||
    !digitRead(digits[1], b, "low", digitTables)
  )
    return null;
  const output = locals.get(out);
  if (output?.type.kind !== "string" || output.boxed || output.tdz) return null;

  const isLength = (x: IrExpr): boolean =>
    x.kind === "bytesIntrinsic" &&
    x.method === "length" &&
    x.args.length === 0 &&
    x.receiver.kind === "varRef" &&
    x.receiver.localId === bytes.localId;
  const limit = counted.limit;
  const n = limit.kind === "varRef" ? limit.localId : null;
  if (n === null && !isLength(limit)) return null;
  // Ahead of the loop: the declarations of `out` and `n`, and statements
  // that name none of the loop's bindings.
  const bound = new Set([out, bytes.localId, i, b]);
  if (n !== null) bound.add(n);
  let emptyOut = false;
  let count: IrExpr | null = null;
  for (let j = 0; j < k; j++) {
    const s = body[j]!;
    if (
      s.kind === "varDecl" &&
      s.localId === out &&
      !emptyOut &&
      s.init?.kind === "strLit" &&
      s.init.value === ""
    )
      emptyOut = true;
    else if (s.kind === "varDecl" && s.localId === n && count === null && s.init !== null)
      count = s.init;
    else if (names(s, bound)) return null;
  }
  if (!emptyOut) return null;
  let truncated = false;
  if (n !== null) {
    const local = locals.get(n);
    if (count === null || local === undefined || local.mutable || local.boxed) return null;
    if (
      count.kind === "bin" &&
      count.op === "|" &&
      isLength(count.left) &&
      count.right.kind === "numLit" &&
      count.right.value === 0
    )
      truncated = true;
    else if (!isLength(count)) return null;
  }

  const loc = loop.loc;
  const view = (): LocalRef => ({ ...bytes, loc });
  const zero = (): IrExpr => ({ kind: "numLit", value: 0, type: F64, loc });
  const amount: IrExpr =
    n === null
      ? { kind: "bytesIntrinsic", method: "length", receiver: view(), args: [], type: F64, loc }
      : { ...limit, loc };
  const args: IrExpr[] = [{ kind: "strLit", value: "hex", type: STRING, loc }];
  if (truncated) args.push(zero(), { ...limit, loc });
  const encode: IrStmt = {
    kind: "if",
    cond: { kind: "bin", op: ">", left: amount, right: zero(), type: BOOL, loc },
    then: [
      {
        kind: "assign",
        localId: out,
        value: {
          kind: "bytesIntrinsic",
          method: "toString",
          receiver: view(),
          args,
          type: STRING,
          loc,
        },
        loc,
      },
    ],
    else_: null,
    loc,
  };
  return [...body.slice(0, k), encode, ret];
}

/** Whether `s` names any of `ids`, in any field but types. */
function names(s: IrStmt, ids: ReadonlySet<string>): boolean {
  let found = false;
  walkStmtFields(
    s,
    {
      node: () => {},
      string: (value) => {
        if (ids.has(value)) found = true;
      },
    },
    true,
  );
  return found;
}

/** The view `e` reads at the counter `i` as an unsigned byte: `bytes[i]`,
 * `bytes[i] | 0` or `bytes[i] & 0xff` of a Uint8Array or Buffer binding. */
function byteRead(e: IrExpr, i: string): LocalRef | null {
  const read =
    e.kind === "bin" &&
    e.right.kind === "numLit" &&
    ((e.op === "|" && e.right.value === 0) || (e.op === "&" && e.right.value === 255))
      ? e.left
      : e;
  if (read.kind !== "bytesIntrinsic" || read.method !== "get" || read.args.length !== 1)
    return null;
  const index = read.args[0]!;
  const bytes = read.receiver;
  return index.kind === "varRef" &&
    index.localId === i &&
    bytes.kind === "varRef" &&
    bytes.type.kind === "bytes" &&
    bytes.type.elem === "u8"
    ? bytes
    : null;
}

/** The two pieces `appends` add to `out`, in order: each statement assigns
 * `out` a concatenation whose first piece is `out` itself. */
function appendedDigits(appends: readonly IrStmt[], out: string): [IrExpr, IrExpr] | null {
  const pieces: IrExpr[] = [];
  for (const s of appends) {
    if (s.kind !== "assign" || s.localId !== out || s.initializes) return null;
    const [head, ...rest] = concatPieces(s.value);
    if (head?.kind !== "varRef" || head.localId !== out || rest.length === 0) return null;
    pieces.push(...rest);
  }
  return pieces.length === 2 ? [pieces[0]!, pieces[1]!] : null;
}

/** The strings a concatenation joins, left to right. */
function concatPieces(e: IrExpr): IrExpr[] {
  return e.kind === "strConcat" ? [...concatPieces(e.left), ...concatPieces(e.right)] : [e];
}

/** Whether `e` reads the hex digit at the given nibble of the byte `b`:
 * `digits[x]` (an optional read) or `digits.charAt(x)`. */
function digitRead(
  e: IrExpr,
  b: string,
  nibble: "high" | "low",
  digitTables: () => ReadonlyMap<string, true>,
): boolean {
  if (e.kind === "strIntrinsic" && e.method === "charAt" && e.args.length === 1)
    return isDigits(e.receiver, digitTables) && isNibble(e.args[0]!, b, nibble);
  if (e.kind === "toString") {
    const read = optionalCharRead(e.operand);
    return read !== null && isDigits(read.receiver, digitTables) && isNibble(read.index, b, nibble);
  }
  return false;
}

/** The hex digits: their literal, or a global whose every read sees it. */
function isDigits(e: IrExpr, digitTables: () => ReadonlyMap<string, true>): boolean {
  return (
    (e.kind === "strLit" && e.value === HEX_DIGITS) ||
    (e.kind === "varRef" && digitTables().has(e.localId))
  );
}

/** The high nibble of a byte `b` in [0, 255] is `b >>> 4` or `b >> 4`, also
 * masked with `& 0xf`; its low nibble is `b & 0xf`. */
function isNibble(e: IrExpr, b: string, nibble: "high" | "low"): boolean {
  const isByte = (x: IrExpr): boolean => x.kind === "varRef" && x.localId === b;
  const isLiteral = (x: IrExpr, value: number): boolean => x.kind === "numLit" && x.value === value;
  if (nibble === "low")
    return e.kind === "bin" && e.op === "&" && isByte(e.left) && isLiteral(e.right, 15);
  const shifted = (x: IrExpr): boolean =>
    x.kind === "bin" &&
    (x.op === ">>>" || x.op === ">>") &&
    isByte(x.left) &&
    isLiteral(x.right, 4);
  return (
    shifted(e) || (e.kind === "bin" && e.op === "&" && shifted(e.left) && isLiteral(e.right, 15))
  );
}
