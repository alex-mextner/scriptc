// SC2022: a symbol brand whose key has a run-time value is a real property
// of the value (`TAG in v` reads it), and no record representation holds a
// symbol-keyed member, so an object type carrying one is refused rather than
// erased. A brand over a key declared without a value stays phantom.
const TAG: unique symbol = Symbol.for("runtime-symbol-brands.tag");
type Tagged = { readonly [TAG]: true } & { readonly k: string };
function tag(k: string): Tagged {
  return { [TAG]: true, k };
}
console.log(tag("a").k);

// The same brand on one arm of a union names that arm.
function label(value: Tagged | string): string {
  return typeof value === "string" ? value : value.k;
}
console.log(label("b"));

// Phantom: the key has no run-time value, so the view is the Uint8Array.
declare const VIEW: unique symbol;
type View = Uint8Array & { readonly [VIEW]: true };
const view = new Uint8Array(1) as View;
console.log(view.length);
