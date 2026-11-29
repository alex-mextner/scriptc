import { expect, test } from "vitest";
import { check, messages, runBoth } from "./nothrow-compile.js";

const pairs = `class Pair {
  name: string;
  value: string;
  constructor(name: string, value: string) {
    this.name = name;
    this.value = value;
  }
}
function same(a: string, b: string): NoThrow<boolean> { return a === b; }
`;

test.each([
  [
    "the right operand of &&",
    `function pick(list: Pair[], key: string): NoThrow<string> {
  for (let i = 0; i < list.length; i++) {
    const p: Pair | undefined = list[i];
    if (p !== undefined && same(p.name, key) && p.value.length > 0) return p.value;
  }
  return "";
}`,
  ],
  [
    "the right operand of || through its negation",
    `function pick(list: Pair[], key: string): NoThrow<string> {
  for (let i = 0; i < list.length; i++) {
    const p: Pair | undefined = list[i];
    if (p === undefined || !same(p.name, key)) continue;
    return p.value;
  }
  return "";
}`,
  ],
  [
    "the right operand of || in statement position",
    `function pick(list: Pair[], key: string): NoThrow<string> {
  let found = "";
  for (let i = 0; i < list.length; i++) {
    const p: Pair | undefined = list[i];
    p === undefined || (found = p.name + key);
  }
  return found;
}`,
  ],
  [
    "the right operand of && in statement position",
    `function pick(list: Pair[], key: string): NoThrow<string> {
  let found = "";
  for (let i = 0; i < list.length; i++) {
    const p: Pair | undefined = list[i];
    p !== undefined && (found = p.name + key);
  }
  return found;
}`,
  ],
  [
    "the true arm of a conditional expression",
    `function pick(list: Pair[], key: string): NoThrow<string> {
  const p: Pair | undefined = list[0];
  return p !== undefined ? p.name + key : "";
}`,
  ],
])("a field read narrowed by the same condition cannot throw: %s", async (_name, fn) => {
  const result = await check(`import type { NoThrow } from "@scriptc/types";
${pairs}${fn}
console.log(pick([new Pair("a", "b")], "a"));
`);
  expect(messages(result)).toEqual([]);
});

/** A module that prints `TypeError` when `call` throws one, as Node does for an absent receiver. */
const catching = (declarations: string, call: string): string => `${declarations}
try { console.log(${call}); } catch (err) { console.log(err instanceof TypeError ? "TypeError" : "other"); }
`;

test.each([
  [
    "||= skips its right operand",
    catching(
      `class Pair { ok = true; }
function read(xs: Pair[], initial: boolean): boolean {
  const p = xs[0];
  let flag = initial;
  return (flag ||= p.ok) && p.ok;
}`,
      "read([], true)",
    ),
  ],
  [
    "&&= skips its right operand",
    catching(
      `class Pair { ok = true; }
function read(xs: Pair[], initial: boolean): boolean {
  const p = xs[0];
  let flag = initial;
  return (flag &&= p.ok) || p.ok;
}`,
      "read([], false)",
    ),
  ],
  [
    "??= skips its right operand",
    catching(
      `class Pair { ok = true; }
function read(xs: Pair[], initial: boolean): boolean {
  const p = xs[0];
  let flag: boolean | undefined = initial ? true : undefined;
  return (flag ??= p.ok) && p.ok;
}`,
      "read([], true)",
    ),
  ],
  [
    "a later operand of a flattened || chain rewrites the binding",
    catching(
      `class Pair { next: Pair | undefined = undefined; self: Pair = this; }
function read(xs: Pair[], q: Pair | undefined): Pair {
  let p = xs[0];
  return p.next || (p = xs[1], q) || p.self;
}`,
      "read([new Pair()], undefined) instanceof Pair",
    ),
  ],
])("an absent receiver throws the TypeError Node throws where %s", async (_name, source) => {
  const { compiled, node } = await runBoth(source);
  expect(node.stdout).toBe("TypeError\n");
  expect(compiled).toEqual(node);
});

test("a presence test no later operand disturbs keeps its narrowing at run time", async () => {
  const { compiled, node } =
    await runBoth(`class Pair { next: Pair | undefined = undefined; self: Pair = this; }
function read(xs: Pair[], q: Pair | undefined): Pair {
  let p = xs[0];
  return p.next || q || p.self;
}
console.log(read([new Pair()], undefined) instanceof Pair);
`);
  expect(node.stdout).toBe("true\n");
  expect(compiled).toEqual(node);
});
