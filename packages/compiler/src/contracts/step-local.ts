/* Step-local allocations: the checks scriptc makes
 * of an allocation a verified certificate attests step-local before it
 * places the allocation in the host's lent step region.
 *
 * The certificate's prover owns the claim (the value is read and passed
 * down, never returned past the step, stored in state, or live across a
 * `yield` or an `await`), and its interprocedural part. scriptc refuses an
 * attestation its own IR contradicts:
 * - the object holds a counted reference: nothing releases a field of a
 *   region object, and a reset reclaims bytes, not counts;
 * - the value, or a local that holds it, is stored in a module binding or
 *   into the graph of one, captured by a closure, or thrown, in the
 *   allocating function.
 * A refusal is a proof error, never a silent heap fallback: an attestation
 * that does not hold means the certificate is wrong. */
import {
  isRefCounted,
  type IrClassDef,
  type IrExpr,
  type IrFunction,
  type IrModule,
} from "../ir/ir.js";
import { storeOf, storeTarget } from "../backend/llvm/region-groups.js";
import { forEachNode, type Node } from "../backend/llvm/region-ir.js";
import { transparent } from "../ir/analysis.js";

export interface StepLocalRefusal {
  site: IrExpr;
  reason: string;
}

/** Module bindings are named `%g.<qualifier>.<name>` (ir.ts IrGlobal). */
const moduleBinding = (id: string): boolean => id.startsWith("%g.");

/** The reference field of the allocated type that makes it unfit for the
 * region, or null. */
function countedField(
  mod: IrModule,
  classes: ReadonlyMap<string, IrClassDef>,
  site: IrExpr,
): string | null {
  if (site.type.kind === "record") {
    const shapeId = site.type.shapeId;
    const shape = (mod.records ?? []).find((r) => r.id === shapeId);
    if (shape === undefined || shape.indexValue !== undefined) return "an index signature";
    return shape.fields.find((f) => isRefCounted(f.type))?.name ?? null;
  }
  if (site.kind === "new") {
    for (let cls = classes.get(site.className); cls !== undefined;) {
      const field = cls.fields.find((f) => isRefCounted(f.type));
      if (field !== undefined) return field.name;
      cls = cls.base === undefined ? undefined : classes.get(cls.base);
    }
    return null;
  }
  return "no object layout";
}

/** The refusals of the step-local `sites` of `fn`. */
export function stepLocalRefusals(
  mod: IrModule,
  fn: IrFunction,
  sites: ReadonlySet<IrExpr>,
): StepLocalRefusal[] {
  const out: StepLocalRefusal[] = [];
  if (sites.size === 0) return out;
  const classes = new Map((mod.classes ?? []).map((c) => [c.name, c]));
  const parent = new Map<Node, Node | undefined>();
  const refs = new Map<string, Node[]>();
  forEachNode(fn.body, (node, p) => {
    parent.set(node, p);
    if (node.kind === "varRef") {
      const list = refs.get(node.localId);
      if (list === undefined) refs.set(node.localId, [node]);
      else list.push(node);
    }
  });
  const boxed = new Set(fn.locals.filter((l) => l.boxed === true).map((l) => l.id));
  const captured = new Set<string>();
  forEachNode(fn.body, (node) => {
    if (node.kind === "closure") for (const id of node.captures) captured.add(id);
  });
  for (const site of sites) {
    const field = countedField(mod, classes, site);
    if (field !== null) {
      out.push({
        site,
        reason: `its object holds a counted reference (${field}) a region never releases`,
      });
      continue;
    }
    // The locals that hold the value in this function, and where it goes.
    const held = new Set<string>();
    const pending: Node[] = [site];
    let reason: string | null = null;
    while (pending.length > 0 && reason === null) {
      let value = pending.pop()!;
      let p = parent.get(value);
      while (p !== undefined && transparent(value, p)) {
        value = p;
        p = parent.get(value);
      }
      if (p === undefined) continue;
      if (p.kind === "throw") reason = "it is thrown";
      else if (
        (p.kind === "varDecl" && p.init === value) ||
        ((p.kind === "assign" || p.kind === "assignExpr") && p.value === value)
      ) {
        const id = p.localId;
        if (moduleBinding(id)) reason = "it is stored in a module binding";
        else if (boxed.has(id) || captured.has(id))
          reason = "a closure captures the local that holds it";
        else if (!held.has(id)) {
          held.add(id);
          pending.push(...(refs.get(id) ?? []));
        }
      } else {
        const target = storeTarget(storeOf(value, p));
        if (target !== null && moduleBinding(target))
          reason = "it is stored into a module binding's graph";
      }
    }
    if (reason !== null) out.push({ site, reason });
  }
  return out;
}
