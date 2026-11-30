import { execFileSync } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { compile, deserializeModule } from "../src/index.js";

/** The IR type kind of each named module-level binding. */
async function globalKinds(source: string): Promise<Record<string, string>> {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-dictionary-views-"));
  try {
    const entry = join(dir, "main.ts");
    const outPath = join(dir, "main.ir.json");
    await writeFile(entry, source);
    const result = await compile(entry, { outDir: dir, outPath, outputKind: "ir" });
    if (!result.ok)
      throw new Error(result.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
    const mod = deserializeModule(await readFile(outPath, "utf8"));
    return Object.fromEntries((mod.globals ?? []).map((g) => [g.name, g.type.kind]));
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

const program = (body: string): string => `
const key = String(process.argv.length);
const counts: Record<string, number> = { a: 1 };
counts[key] = 2;
${body}
console.log(JSON.stringify(counts));
`;

test("a record written through a dictionary keeps that dictionary type checked", async () => {
  const kinds = await globalKinds(
    program(`const point: { a: string } = { a: "x" };
const table: Record<string, string> = point;
table[key] = "y";
console.log(JSON.stringify(point));`),
  );
  expect(kinds["table"]).toBe("dyn");
  // Dictionaries of other value types keep their native layout.
  expect(kinds["counts"]).toBe("record");
});

test("a record reaching a dictionary through a {} parameter keeps it checked", async () => {
  const kinds = await globalKinds(
    program(`function stamp(value: {}): void {
  const inner: Record<string, string> = value;
  inner[key] = "y";
}
const point: { a: string } = { a: "x" };
stamp(point);
const other: Record<string, string> = { b: "z" };
console.log(JSON.stringify(point), other["b"]);`),
  );
  expect(kinds["other"]).toBe("dyn");
});

test("dictionaries keep their native layout without a record flowing in", async () => {
  const kinds = await globalKinds(
    program(`const table: Record<string, string> = { a: "x" };
table[key] = "y";
const copy: Record<string, string> = table;
copy[key] = "z";
console.log(JSON.stringify(table));`),
  );
  expect(kinds["table"]).toBe("record");
  expect(kinds["copy"]).toBe("record");
});

test("a record converted to a dictionary that is only read keeps the native layout", async () => {
  const kinds = await globalKinds(
    program(`const point: { a: string } = { a: "x" };
const table: Record<string, string> = point;
console.log(table["a"]);`),
  );
  expect(kinds["table"]).toBe("record");
});

test("a dictionary literal whose methods read this keeps checked identity", async () => {
  const kinds = await globalKinds(
    program(`interface Table { [key: string]: () => number }
const methods: Table = {
  base() { return 2; },
  twice() { return this.base() * 2; },
};
console.log(methods.twice());`),
  );
  expect(kinds["methods"]).toBe("dyn");
});

test("immutable plain records observed only by own-key reads, sentinel equality, or Map value stores keep native dictionary layout and union with classes", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-dictionary-views-run-"));
  try {
    const entry = join(dir, "main.ts");
    const exe = join(dir, "main");
    await writeFile(
      entry,
      `
interface ReadDict {
  readonly [key: string]: string | undefined;
}
class CustomSource {
  readonly label: string;
  constructor(label: string) {
    this.label = label;
  }
}
const EMPTY_SENTINEL: ReadDict = {};
const fixed: { readonly a: string; readonly b: string } = { a: "alpha", b: "beta" };
const dict: ReadDict = fixed;
const stored = new Map<string, ReadDict>();
stored.set("k", dict);

function summarize(value: ReadDict | CustomSource): string {
  if (value instanceof CustomSource) return "class:" + value.label;
  if (value === EMPTY_SENTINEL) return "empty";
  const keys = Object.keys(value);
  const copy: Record<string, string | undefined> = { ...value };
  let count = 0;
  for (const k in value) if (k in copy) count++;
  return keys.join(",") + ":" + Object.entries(value).length + ":" + count;
}

console.log(
  summarize(dict),
  summarize(EMPTY_SENTINEL),
  summarize(new CustomSource("ok")),
  stored.get("k")?.["a"],
);
`,
    );
    const result = await compile(entry, { outDir: dir, outPath: exe, tier: "static-only" });
    expect(
      result.ok,
      result.ok ? "" : result.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"),
    ).toBe(true);
    if (result.ok) {
      const stdout = execFileSync(exe, [], { encoding: "utf8" }).trim();
      expect(stdout).toBe("a,b:2:2 empty class:ok alpha");
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("a mutated plain record observed via Object.entries still keeps checked dictionary identity", async () => {
  const kinds = await globalKinds(
    program(`function mutate(q: { a: string }): void {
  q.a = "y";
}
const point = { a: "x" };
const table: { readonly [k: string]: string } = point;
mutate(point);
console.log(Object.entries(table).length);`),
  );
  expect(kinds["table"]).toBe("dyn");
});

test("a plain record compared by === against another dictionary (non-sentinel) keeps checked identity", async () => {
  const kinds = await globalKinds(
    program(`function same(a: { readonly [k: string]: string }, b: { readonly [k: string]: string }): boolean {
  return a === b;
}
const point: { readonly a: string } = { a: "x" };
const table: { readonly [k: string]: string } = point;
console.log(same(table, point));`),
  );
  expect(kinds["table"]).toBe("dyn");
});

test("a plain record keyed in a Map as a dictionary keeps checked identity", async () => {
  const kinds = await globalKinds(
    program(`const point: { readonly a: string } = { a: "x" };
const table: { readonly [k: string]: string } = point;
const index = new Map<{ readonly [k: string]: string }, number>();
index.set(table, 1);
console.log(index.get(table));`),
  );
  expect(kinds["table"]).toBe("dyn");
});

test("a class instance flowing into a dictionary observed by for-in keeps checked identity", async () => {
  const kinds = await globalKinds(
    program(`class Box {
  a = "x";
}
const box = new Box();
const boxView: {} = box;
const table: { readonly [k: string]: string } = boxView;
let n = 0;
for (const _k in table) n++;
console.log(n);`),
  );
  expect(kinds["table"]).toBe("dyn");
});
