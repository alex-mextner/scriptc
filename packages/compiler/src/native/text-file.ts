import { closeSync, openSync, writeSync } from "node:fs";

/** Native compiler strings stop at 2^31 - 1 UTF-8 bytes, and exceeding that
 * traps instead of throwing. Large artifacts therefore travel as bounded
 * parts; this is the part size that batching aims for. */
export const TEXT_BATCH_LENGTH = 16 * 1024 * 1024;

/** Join consecutive small parts into batches of about TEXT_BATCH_LENGTH
 * UTF-16 units, so callers hold and write few, still-bounded strings. */
export function batchTextParts(parts: readonly string[]): string[] {
  const batches: string[] = [];
  let batch: string[] = [];
  let length = 0;
  for (const part of parts) {
    batch.push(part);
    length += part.length;
    if (length >= TEXT_BATCH_LENGTH) {
      batches.push(batch.join(""));
      batch = [];
      length = 0;
    }
  }
  if (batch.length > 0) batches.push(batch.join(""));
  return batches;
}

/** The most UTF-16 units of a part that one write encodes. */
const TEXT_WRITE_LENGTH = 1024 * 1024;

/** Supplies parts synchronously without materializing a second copy. */
export type TextPartsProducer = (emit: (part: string) => void) => void;

/** `text` in slices of at most `length` (2 or more) UTF-16 units. A slice
 * never ends between the two halves of a surrogate pair, so the slices
 * encode, as UTF-8 or as JSON string contents, to the encoding of `text`. */
export function visitTextSlices(
  text: string,
  emit: (slice: string) => void,
  length = TEXT_WRITE_LENGTH,
): void {
  for (let start = 0; start < text.length;) {
    let end = Math.min(text.length, start + length);
    if (end < text.length) {
      const unit = text.charCodeAt(end - 1);
      if (unit >= 0xd800 && unit <= 0xdbff) end--;
    }
    emit(text.slice(start, end));
    start = end;
  }
}

/** `parts` with consecutive parts joined into strings of about
 * TEXT_WRITE_LENGTH UTF-16 units (a longer part passes through whole), so
 * writing or escaping many small parts takes few calls. */
export function visitJoinedParts(parts: readonly string[], emit: (part: string) => void): void {
  let batch: string[] = [];
  let length = 0;
  for (const part of parts) {
    batch.push(part);
    length += part.length;
    if (length >= TEXT_WRITE_LENGTH) {
      emit(batch.length === 1 ? batch[0]! : batch.join(""));
      batch = [];
      length = 0;
    }
  }
  if (batch.length > 0) emit(batch.join(""));
}

/** Encodes and writes a part in bounded slices. `written` sees each slice
 * after it is written. */
function writeTextPart(fd: number, part: string, written?: (slice: string) => void): void {
  visitTextSlices(part, (slice) => {
    const bytes = Buffer.from(slice, "utf8");
    for (let offset = 0; offset < bytes.length;) {
      offset += writeSync(fd, bytes, offset, bytes.length - offset);
    }
    written?.(slice);
  });
}

/** Write ordered parts without joining them whole. Arrays are batched;
 * a producer supplies its parts directly while the file is open. */
export function writeTextPartsSync(
  path: string,
  parts: readonly string[] | TextPartsProducer,
  written?: (slice: string) => void,
): void {
  const fd = openSync(path, "w");
  try {
    const write = (part: string): void => writeTextPart(fd, part, written);
    if (typeof parts === "function") parts(write);
    else visitJoinedParts(parts, write);
  } finally {
    closeSync(fd);
  }
}
