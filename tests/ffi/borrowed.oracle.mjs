// Node's ArrayBuffer.prototype.transfer() detaches every view of a buffer: the
// oracle for the native release, which detaches every view of its handle.
const slots = [];
globalThis.bvOpen = (fill) => {
  const buffer = new ArrayBuffer(16);
  new Uint8Array(buffer).fill(fill);
  slots.push(buffer);
  return slots.length - 1;
};
globalThis.bvView = (handle) => {
  const buffer = slots[handle];
  return buffer === undefined || buffer.detached ? null : new Uint8Array(buffer);
};
globalThis.bvFree = (handle) => {
  const buffer = slots[handle];
  if (buffer !== undefined && !buffer.detached) buffer.transfer();
};
globalThis.bvSum = (bytes) => bytes.reduce((sum, byte) => sum + byte, 0);
globalThis.bvFill = (bytes, value) => {
  bytes.fill(value);
};
