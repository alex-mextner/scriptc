// Functions that build the hex text of a byte view by appending two digits
// per byte to an empty string, run on empty, one-byte, every-byte, Buffer
// and subarray inputs. The compiler makes such a function's text with one
// call of the runtime's hex encoder; the variants after them differ in the
// table, the nibbles, the traversal, the output or a binding the loop
// leaves observable, and keep their appends. Both must print what Node
// prints.
import type { Int32 } from "@scriptc/types";

const HEX_CHARS = "0123456789abcdef";
const HEX_LOWER = "0123456789abcdef";
const UPPER = "0123456789ABCDEF";
let reassigned = "0123456789abcdef";

function bytesToHex(bytes: Uint8Array): string {
	let out = "";
	const n: Int32 = bytes.length | 0;
	for (let i: Int32 = 0; i < n; i = (i + 1) | 0) {
		const b: Int32 = bytes[i] | 0;
		out += HEX_CHARS[(b >>> 4) & 0xf];
		out += HEX_CHARS[b & 0xf];
	}
	return out;
}

function hexEncode(bytes: Uint8Array): string {
	let out = "";
	for (let i: Int32 = 0; i < bytes.length; i = (i + 1) | 0) {
		const b: Int32 = bytes[i] & 0xff;
		out += HEX_LOWER.charAt(b >>> 4);
		out += HEX_LOWER.charAt(b & 0x0f);
	}
	return out;
}

function pairOfDigits(bytes: Buffer): string {
	let out = "";
	const n = bytes.length;
	for (let i = 0; i < n; i++) {
		const b = bytes[i]!;
		out += "0123456789abcdef".charAt(b >> 4) + "0123456789abcdef".charAt(b & 15);
	}
	return out;
}

function upperTable(bytes: Uint8Array): string {
	let out = "";
	for (let i = 0; i < bytes.length; i++) {
		const b = bytes[i]!;
		out += UPPER[b >>> 4];
		out += UPPER[b & 15];
	}
	return out;
}

function reassignedTable(bytes: Uint8Array): string {
	let out = "";
	for (let i = 0; i < bytes.length; i++) {
		const b = bytes[i]!;
		out += reassigned[b >>> 4];
		out += reassigned[b & 15];
	}
	return out;
}

function lowFirst(bytes: Uint8Array): string {
	let out = "";
	for (let i = 0; i < bytes.length; i++) {
		const b = bytes[i]!;
		out += HEX_CHARS[b & 15];
		out += HEX_CHARS[b >>> 4];
	}
	return out;
}

function wrongMask(bytes: Uint8Array): string {
	let out = "";
	for (let i = 0; i < bytes.length; i++) {
		const b = bytes[i]!;
		out += HEX_CHARS[b >>> 4];
		out += HEX_CHARS[b & 7];
	}
	return out;
}

function shortCount(bytes: Uint8Array): string {
	let out = "";
	const n = bytes.length - 1;
	for (let i = 0; i < n; i++) {
		const b = bytes[i]!;
		out += HEX_CHARS[b >>> 4];
		out += HEX_CHARS[b & 15];
	}
	return out;
}

function rebound(bytes: Uint8Array): string {
	let out = "";
	const n = bytes.length | 0;
	bytes = bytes.subarray(1);
	for (let i = 0; i < n; i++) {
		const b = bytes[i] | 0;
		out += HEX_CHARS[b >>> 4];
		out += HEX_CHARS[b & 15];
	}
	return out;
}

function prefixed(bytes: Uint8Array): string {
	let out = "0x";
	for (let i = 0; i < bytes.length; i++) {
		const b = bytes[i]!;
		out += HEX_CHARS[b >>> 4];
		out += HEX_CHARS[b & 15];
	}
	return out;
}

function counterAfter(bytes: Uint8Array): string {
	let out = "";
	for (var i = 0; i < bytes.length; i++) {
		const b = bytes[i]!;
		out += HEX_CHARS[b >>> 4];
		out += HEX_CHARS[b & 15];
	}
	console.log("counter after", i);
	return out;
}

function signedBytes(bytes: Int8Array): string {
	let out = "";
	for (let i = 0; i < bytes.length; i++) {
		const b = bytes[i]! & 0xff;
		out += HEX_CHARS[b >>> 4];
		out += HEX_CHARS[b & 15];
	}
	return out;
}

const every = new Uint8Array(256);
for (let i = 0; i < 256; i++) every[i] = i;
const backing = Buffer.from([9, 8, 0x7f, 0x80, 0xfe, 7, 6]);
const inputs: [string, Uint8Array][] = [
	["empty", new Uint8Array(0)],
	["one", new Uint8Array([0xa5])],
	["every", every],
	["buffer", Buffer.from("scriptc")],
	["subarray", backing.subarray(2, 5)],
	["empty subarray", backing.subarray(3, 3)],
];

for (const [name, bytes] of inputs) {
	const empty = bytesToHex(bytes);
	console.log(
		name,
		bytesToHex(bytes),
		hexEncode(bytes),
		pairOfDigits(Buffer.from(bytes)),
	);
	console.log(
		name,
		empty === "",
		bytesToHex(bytes) === Buffer.from(bytes).toString("hex"),
	);
	console.log(
		name,
		upperTable(bytes),
		lowFirst(bytes),
		wrongMask(bytes),
		shortCount(bytes),
	);
	console.log(name, rebound(bytes), prefixed(bytes), counterAfter(bytes));
	console.log(
		name,
		signedBytes(new Int8Array(bytes)),
	);
}
console.log(reassignedTable(new Uint8Array([1, 0xfe])));
reassigned = "fedcba9876543210";
console.log(reassignedTable(new Uint8Array([1, 0xfe])));
