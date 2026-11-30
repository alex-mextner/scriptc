// Empty arrays filled by counted loops: the loops that append once per
// iteration construct their array with capacity for the loop's length; the
// rest grow as they append. Either way the arrays hold the same values.
type Int32 = number;
interface Ref {
	readonly key: string;
	readonly generation: bigint;
}
interface Start {
	readonly chain: string;
	readonly scope: Ref[];
}

function cloneScope(s: Start): Ref[] {
	const scope: Ref[] = [];
	for (let i: Int32 = 0; i < s.scope.length; i = (i + 1) | 0) {
		scope.push({ key: s.scope[i].key, generation: s.scope[i].generation });
	}
	return scope;
}

function squares(n: number): number[] {
	const out: number[] = [];
	for (let i = 0; i < n; i++) out.push(i * i);
	return out;
}

function halves(bytes: Uint8Array): number[] {
	const out: number[] = [];
	for (let i = 0; i < bytes.length; i++) out.push(bytes[i] / 2);
	return out;
}

function untilNegative(xs: number[]): number[] | null {
	const out: number[] = [];
	for (let i = 0; i < xs.length; i++) {
		if (xs[i] < 0) return null;
		out.push(xs[i] * 2);
	}
	return out;
}

function evens(xs: number[]): number[] {
	const out: number[] = [];
	for (let i = 0; i < xs.length; i++) {
		if (xs[i] % 2 !== 0) continue;
		out.push(xs[i]);
	}
	return out;
}

function grown(xs: number[]): number[] {
	const out: number[] = [];
	for (let i = 0; i < xs.length; i++) {
		out.push(xs[i]);
		if (i === 2) xs.push(100 + i);
	}
	return out;
}

for (const size of [0, 1, 3, 4, 5, 9, 40]) {
	const scope: Ref[] = [];
	for (let i = 0; i < size; i++)
		scope.push({ key: `k${i}`, generation: BigInt(i) });
	const copy = cloneScope({ chain: "c", scope });
	const last = copy.length > 0 ? copy[copy.length - 1] : null;
	console.log(
		size,
		copy.length,
		last === null ? "-" : `${last.key}/${last.generation}`,
	);
	console.log(squares(size).join(","));
}
console.log(squares(2.5).join(","), squares(-3).length);
console.log(halves(new Uint8Array([0, 15, 16, 255, 7])).join(" "));
console.log(untilNegative([1, 2, 3, 4, 5]), untilNegative([1, -2, 3]));
console.log(evens([1, 2, 3, 4, 5, 6, 7, 8]).join(","));
console.log(grown([1, 2, 3, 4]).join(","));
