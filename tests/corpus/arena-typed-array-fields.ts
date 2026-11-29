// Objects whose constructors make typed arrays by length join the group of
// the builder that makes them: `new Int32Array(n)` runs no program code. A
// bad length throws Node's RangeError out of the constructor part way
// through a group, and building goes on afterwards.
class Cell {
  readonly words = new Int32Array(4);
  readonly bytes: Uint8Array;
  constructor(id: number, width: number) {
    this.bytes = new Uint8Array(width);
    this.reset(id);
  }
  reset(id: number): void {
    this.words.fill(id);
    this.bytes.fill(id & 0xff);
  }
  sum(): number {
    let s = 0;
    for (let i = 0; i < this.words.length; i++) s += this.words[i]!;
    for (let i = 0; i < this.bytes.length; i++) s += this.bytes[i]!;
    return s;
  }
}

function cells(n: number, badAt: number): Cell[] {
  const out: Cell[] = [];
  for (let i = 0; i < n; i++) out.push(new Cell(i, i === badAt ? -1 : 8 + (i % 5)));
  return out;
}

function total(list: Cell[]): number {
  let s = 0;
  for (const c of list) s += c.sum();
  return s;
}

let sum = 0;
let failed = 0;
for (let round = 0; round < 40; round++) {
  try {
    const list = cells(16 + (round % 9), round % 7 === 0 ? 5 : -1);
    sum += total(list) + list.length;
  } catch (e) {
    failed++;
    if (round < 15) console.log("caught", (e as Error).name, (e as Error).message);
  }
}
console.log("sum", sum, "failed", failed);
const last = cells(3, -1);
console.log(last[2]!.words.join(","), last[1]!.bytes.length, total(last));
