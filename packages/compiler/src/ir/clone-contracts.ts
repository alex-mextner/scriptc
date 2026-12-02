import type { IrContracts } from "./ir.js";

const CLONE_SUFFIX_RE =
  /\.(?:nativeNumber_*|int32Params_*|int32Fallback_*|constLen_*|typedArg_*|cb\d+_*|fn\d+_*)$/;

/** Strip specialization/versioning suffixes added to cloned IR function names. */
export function stripCloneSuffix(name: string): string {
  let current = name;
  for (;;) {
    const next = current.replace(CLONE_SUFFIX_RE, "");
    if (next === current) return current;
    current = next;
  }
}

/** Extend function-keyed contract lists in `contracts` to every cloned copy
 * recorded in `sourceOf` (`cloneName -> originalFunctionName`). */
export function extendContractsForClones(
  contracts: IrContracts,
  sourceOf: ReadonlyMap<string, string>,
  options: { skipReturns?: boolean } = {},
): IrContracts {
  if (sourceOf.size === 0) return contracts;
  const sources = new Map<string, string[]>();
  for (const [copy, source] of sourceOf) {
    const list = sources.get(source);
    if (list) list.push(copy);
    else sources.set(source, [copy]);
  }
  const keyed = (list: string[]): string[] => {
    const seen = new Set(list);
    const out = [...list];
    for (const entry of list) {
      const split = entry.indexOf("\0");
      const fn = split < 0 ? entry : entry.slice(0, split);
      for (const copy of sources.get(fn) ?? []) {
        const next = split < 0 ? copy : copy + entry.slice(split);
        if (!seen.has(next)) {
          seen.add(next);
          out.push(next);
        }
      }
    }
    return out;
  };
  const keyedElements = (list: string[]): string[] => {
    const seen = new Set(list);
    const out = [...list];
    for (const entry of list) {
      if (entry.startsWith("l:")) {
        const rest = entry.slice(2);
        const split = rest.indexOf("\0");
        if (split < 0) continue;
        const fn = rest.slice(0, split);
        for (const copy of sources.get(fn) ?? []) {
          const next = `l:${copy}${rest.slice(split)}`;
          if (!seen.has(next)) {
            seen.add(next);
            out.push(next);
          }
        }
      } else if (!options.skipReturns && entry.startsWith("r:")) {
        const fn = entry.slice(2);
        for (const copy of sources.get(fn) ?? []) {
          const next = `r:${copy}`;
          if (!seen.has(next)) {
            seen.add(next);
            out.push(next);
          }
        }
      }
    }
    return out;
  };
  const out: IrContracts = { ...contracts };
  if (contracts.int32Params) out.int32Params = keyed(contracts.int32Params);
  if (!options.skipReturns && contracts.int32Returns)
    out.int32Returns = keyed(contracts.int32Returns);
  if (contracts.int32Locals) out.int32Locals = keyed(contracts.int32Locals);
  if (contracts.uint64Params) out.uint64Params = keyed(contracts.uint64Params);
  if (!options.skipReturns && contracts.uint64Returns)
    out.uint64Returns = keyed(contracts.uint64Returns);
  if (contracts.uint64Locals) out.uint64Locals = keyed(contracts.uint64Locals);
  if (contracts.int32Elements) out.int32Elements = keyedElements(contracts.int32Elements);
  if (contracts.noThrow) out.noThrow = keyed(contracts.noThrow);
  if (contracts.checkFree) out.checkFree = keyed(contracts.checkFree);
  if (contracts.immutableParams) out.immutableParams = keyed(contracts.immutableParams);
  return out;
}
