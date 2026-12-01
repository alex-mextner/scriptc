import type { LlvmEmitterContext } from "./expr-context.js";

/** Alias categories of typed-array storage. A ScrBytes header (length,
 * data pointer, shared backing) is fixed at construction and only ever
 * written by runtime code, never by emitted code. Element storage is one
 * category for every element type: views of different types may share a
 * buffer. Neither overlaps the other, a native field, array storage or a
 * module global's slot, so element stores leave header loads and global
 * receiver slots loop-invariant. Untagged accesses and calls still alias
 * every category.
 *
 * Header loads that only bound or address an access to the view are also
 * `!invariant.load`: no store or call between the construction of a view
 * and its release changes them, and their values reach only that access,
 * which runs while the view is alive. Without it, a data pointer load
 * ahead of a bounds branch is sunk into the in-bounds block, and LICM keeps
 * a conditionally executed load inside the loop. */
export function bytesHeaderAlias(host: LlvmEmitterContext): string {
  const tag = host.memoryAliasAttachment("bytes:header");
  if (tag === "") return "";
  // A program whose JavaScript resizes, grows or detaches a buffer
  // (IrModule.bytesHeadersMutable) or a function that can reach
  // `experimental.updateExternalBytesView` (`host.currentBytesHeadersMutable`):
  // a view's length and data pointer can change under a call, so the header
  // keeps its alias tag and loses invariance. Calls alias every category, so
  // a reload is never hoisted across the call that changed the length.
  // CheckFree proves bounds only, never header stability.
  if (host.currentBytesHeadersMutable) return tag;
  return `${tag}, !invariant.load !{}`;
}

/** A header load whose value the program reads (`length`, `byteLength`)
 * keeps the alias tag only by default, because a local temporary view may
 * be released before the length's last use. When `invariant` is true
 * (borrowed parameters or readonly class fields) and headers are immutable
 * in the current function, the view outlives the call and the load carries
 * `!invariant.load !{}`. */
export function bytesHeaderValueAlias(host: LlvmEmitterContext, invariant = false): string {
  const tag = host.memoryAliasAttachment("bytes:header");
  if (tag === "") return "";
  if (invariant && !host.currentBytesHeadersMutable) {
    return `${tag}, !invariant.load !{}`;
  }
  return tag;
}

/** Element storage's tag, and the alias scope of the access being emitted
 * in a loop version's fast copy (bytesAccessScope). */
export function bytesElementAlias(host: LlvmEmitterContext): string {
  return host.memoryAliasAttachment("bytes:elements") + host.bytesAccessScope;
}

/** A module global's slot is its own category for whole-slot loads of a
 * scalar or typed-array binding. Stores stay untagged (and so alias it). */
export function globalSlotAlias(host: LlvmEmitterContext, id: string, type: string): string {
  return type === "bytes" || type === "f64" ? host.memoryAliasAttachment(`global:${id}`) : "";
}
