// A builder that returns its tree or null: the group arena takes the tree
// when there is one, and a null result drops an empty group. A builder that
// hands back a module object beside null keeps the heap, and the module
// object outlives every group.
class Node {
  left: Node | null;
  right: Node | null;
  label: string[];
  constructor(left: Node | null, right: Node | null, depth: number) {
    this.left = left;
    this.right = right;
    this.label = [`d${depth}`];
  }
}

const shared = new Node(null, null, -1);

function tree(depth: number): Node | null {
  if (depth < 0) return null;
  return new Node(tree(depth - 1), tree(depth - 1), depth);
}

function sharedOrNull(depth: number): Node | null {
  return depth < 0 ? null : shared;
}

function count(n: Node | null): number {
  return n === null ? 0 : 1 + n.label[0]!.length + count(n.left) + count(n.right);
}

let total = 0;
let empty = 0;
for (let round = -3; round < 40; round++) {
  const t = tree((round % 6) - 1);
  if (t === null) empty++;
  total += count(t) + count(sharedOrNull(round));
}
console.log("total", total, "empty", empty);
const last = tree(2);
console.log(last === null ? "none" : `${last.label[0]} ${last.left!.label.join("/")} ${count(last)}`);
console.log(shared.label.join(","), count(shared));
