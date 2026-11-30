function nameFor(run: string, code: number): string {
	const describe = (n: number): string => `${run}:${n}`;
	if (code < 0) return describe(-code);
	return code === 0 ? run : describe(code);
}
function deferred(run: string): (n: number) => string {
	const describe = (n: number): string => `${run}:${n}`;
	return describe;
}
function rebound(run: string): string {
	const describe = (): string => run;
	run = `${run}!`;
	return describe();
}
console.log(
	nameFor("scope", 0),
	nameFor("scope", 7),
	nameFor("scope", -2),
	deferred("kept")(9),
	rebound("changed"),
);
