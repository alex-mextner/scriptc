// Reads and tag tests over a wide value union answer from the union's own
// tag: an element read of `readonly Value[]` as `Value | undefined`, a
// typed-array `instanceof`, a program-class `instanceof`, and a program
// symbol's `in` over object arms, beside `typeof` and Array.isArray.

const PROBE: unique symbol = Symbol.for("union-tag-tests.probe");

// A phantom brand: its key has no run-time value, so the branded view is a
// plain Uint8Array and reaching it through a cast changes no answer.
declare const VIEW_BRAND: unique symbol;
type BrandedView = Uint8Array & { readonly [VIEW_BRAND]: true };

abstract class OpenValue {
  abstract describe(): string;
}
class OpenText extends OpenValue {
  readonly text: string;
  constructor(text: string) {
    super();
    this.text = text;
  }
  describe(): string {
    return `text:${this.text}`;
  }
}
class OpenNull extends OpenValue {
  describe(): string {
    return "null";
  }
}

interface RecordValue {
  readonly [attr: string]: Value | undefined;
}
type Value =
  | boolean
  | number
  | bigint
  | string
  | Uint8Array
  | OpenValue
  | RecordValue
  | readonly Value[]
  | ReadonlyMap<string, Value>
  | ReadonlySet<string>;

function isOpen(raw: Value | undefined): raw is OpenValue {
  return raw instanceof OpenValue;
}
function isBytes(raw: Value | undefined): raw is Uint8Array {
  return raw instanceof Uint8Array;
}
function isList(raw: Value | undefined): raw is readonly Value[] {
  return Array.isArray(raw);
}
function probed(raw: Value | undefined): boolean {
  return typeof raw === "object" && raw !== null && PROBE in raw;
}

function census(items: readonly Value[]): string {
  const seen: string[] = [];
  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    let row = `${i}:${typeof item}`;
    if (isOpen(item)) row += ` open(${item.describe()})`;
    if (isBytes(item)) row += ` bytes(${item.length})`;
    if (isList(item)) row += ` list(${item.length})`;
    if (item instanceof OpenText) row += " text";
    if (probed(item)) row += " probed";
    seen.push(row);
  }
  return seen.join("\n");
}

const view = new Uint8Array([1, 2, 3]) as BrandedView;
const values: Value[] = [
  true,
  7,
  9n,
  "s",
  new Uint8Array(2),
  view,
  new OpenText("x"),
  new OpenNull(),
  { a: 1, b: "two" },
  [1, [2, 3]],
  new Map<string, Value>([["k", 1]]),
  new Set(["m"]),
];
console.log(census(values));

// The same element read in a loop: every arm is read in place, so a long
// walk sums the same as a short one.
let total = 0;
for (let round = 0; round < 1000; round++) {
  for (let i = 0; i < values.length; i++) {
    const item = values[i];
    if (isOpen(item)) total += 1;
    if (isBytes(item)) total += item.length;
    if (isList(item)) total += item.length;
    if (probed(item)) total += 100;
  }
}
console.log(total);
console.log(view instanceof Uint8Array, PROBE in view);

// A union with no class arm: no arm can hold a property keyed by a program
// symbol, so `PROBE in` answers from the tag over every object arm.
type Plain = string | number | Uint8Array | readonly Plain[] | ReadonlyMap<string, number> | { readonly [k: string]: number };
function plainProbed(raw: Plain | undefined): boolean {
  return typeof raw === "object" && PROBE in raw;
}
const plain: Plain[] = ["p", 1, new Uint8Array(1), ["q"], new Map([["r", 2]]), { s: 3 }, view];
let hits = 0;
let objects = 0;
for (let round = 0; round < 1000; round++) {
  for (let i = 0; i < plain.length; i++) {
    const item = plain[i];
    if (plainProbed(item)) hits += 1;
    if (typeof item === "object") objects += 1;
  }
}
console.log(hits, objects);
