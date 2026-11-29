import type { IrClassDef } from "./ir.js";

/** The module functions a virtual call can reach: the implementation the
 * static class dispatches to (its nearest concrete declaration, past any
 * abstract re-declaration, as vtEntriesFor fills the vtable), plus every
 * override in its subtree. Runtime classes keep their dispatch out of view,
 * so they answer null. */
export class VirtualTargets {
  private readonly classes = new Map<string, IrClassDef>();
  private readonly children = new Map<string, IrClassDef[]>();
  private readonly cache = new Map<string, readonly string[] | null>();

  constructor(classes: readonly IrClassDef[]) {
    for (const cls of classes) this.classes.set(cls.name, cls);
    for (const cls of classes) {
      if (cls.base === undefined) continue;
      let list = this.children.get(cls.base);
      if (!list) this.children.set(cls.base, (list = []));
      list.push(cls);
    }
  }

  targets(className: string, method: string): readonly string[] | null {
    const key = `${className}\0${method}`;
    const known = this.cache.get(key);
    if (known !== undefined) return known;
    const result = this.compute(className, method);
    this.cache.set(key, result);
    return result;
  }

  private compute(className: string, method: string): readonly string[] | null {
    const concrete = (cls: IrClassDef): boolean =>
      cls.methods?.includes(method) === true && cls.abstractMethods?.includes(method) !== true;
    const targets = new Set<string>();
    // The nearest concrete declaration on the static class or its ancestors:
    // a class whose chain re-declares the method abstract without a body
    // below it still runs the concrete ancestor's (vtEntriesFor).
    for (let name: string | undefined = className; name !== undefined;) {
      const cls = this.classes.get(name);
      if (!cls || cls.runtime) return null;
      if (concrete(cls)) {
        targets.add(`%${cls.name}.${method}`);
        break;
      }
      name = cls.base;
    }
    const pending = [...(this.children.get(className) ?? [])];
    while (pending.length > 0) {
      const cls = pending.pop()!;
      if (cls.runtime) return null;
      if (concrete(cls)) targets.add(`%${cls.name}.${method}`);
      pending.push(...(this.children.get(cls.name) ?? []));
    }
    return [...targets];
  }
}
