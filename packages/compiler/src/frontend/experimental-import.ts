/* Provenance of the @scriptc/experimental exports. The package is scriptc's
 * own (packages/experimental): Node.js runs its JavaScript implementation,
 * scriptc builds lower its exports (lowering/lifetime-regions.ts,
 * lowering/intern-tables.ts, lowering/thread-slots.ts) and never compile
 * its body. */
import { dirname, join } from "node:path";
import * as ts from "./ts7/adapter.js";
import { trackedReadFile } from "./input-tracker.js";

export const EXPERIMENTAL_MODULE = "@scriptc/experimental";

export type ExperimentalMember =
  | "LifetimeRegion"
  | "InternTable"
  | "ThreadSlots"
  | "parallelInto"
  | "parallelReduce"
  | "parallelFor"
  | "comptimeHoleU32"
  | "popcnt32"
  | "ctz32"
  | "popcnt64"
  | "ctz64"
  | "probeEnabled"
  | "probeFire"
  | "descriptorWatchOpen"
  | "descriptorWatchArm"
  | "descriptorWatchDisarm"
  | "descriptorWatchClose"
  | "pointerSize"
  | "wasmMemorySize"
  | "wasmMemoryGrow"
  | "wasmLinearMemoryView"
  | "externalBytesView"
  | "updateExternalBytesView";

/** The @scriptc/experimental export an identifier is a named-import binding of. */
export function experimentalImportOf(
  program: ts.Program,
  ident: ts.Identifier,
): ExperimentalMember | null {
  const checker = program.getTypeChecker();
  const symbol = checker.getSymbolAtLocation(ident);
  const decl = symbol ? symbol.declarations[0] : undefined;
  if (decl === undefined || !ts.isImportSpecifier(decl)) return null;
  const importDecl = decl.parent?.parent?.parent;
  if (
    !ts.isImportDeclaration(importDecl) ||
    !ts.isStringLiteral(importDecl.moduleSpecifier) ||
    importDecl.moduleSpecifier.text !== EXPERIMENTAL_MODULE
  )
    return null;
  const member = decl.propertyName?.text ?? decl.name.text;
  return member === "LifetimeRegion" ||
    member === "InternTable" ||
    member === "ThreadSlots" ||
    member === "parallelInto" ||
    member === "parallelReduce" ||
    member === "parallelFor" ||
    member === "comptimeHoleU32" ||
    member === "popcnt32" ||
    member === "ctz32" ||
    member === "popcnt64" ||
    member === "ctz64" ||
    member === "probeEnabled" ||
    member === "probeFire" ||
    member === "descriptorWatchOpen" ||
    member === "descriptorWatchArm" ||
    member === "descriptorWatchDisarm" ||
    member === "descriptorWatchClose" ||
    member === "pointerSize" ||
    member === "wasmMemorySize" ||
    member === "wasmMemoryGrow" ||
    member === "wasmLinearMemoryView" ||
    member === "externalBytesView" ||
    member === "updateExternalBytesView"
    ? member
    : null;
}

/** Whether `sf` is the package's own declaration file: its directory's
 * package.json names @scriptc/experimental. `known` caches the answer per
 * directory (the caller owns it for one compile). */
export function isExperimentalDeclarationFile(
  sf: ts.SourceFile,
  known: Map<string, boolean>,
): boolean {
  if (!sf.isDeclarationFile) return false;
  const dir = dirname(sf.fileName);
  let answer = known.get(dir);
  if (answer === undefined) {
    const manifest = join(dir, "package.json");
    try {
      const text = trackedReadFile(manifest);
      const data: unknown = text === null ? null : JSON.parse(text);
      answer =
        data !== null &&
        typeof data === "object" &&
        "name" in data &&
        data.name === EXPERIMENTAL_MODULE;
    } catch {
      answer = false;
    }
    known.set(dir, answer);
  }
  return answer;
}

/** The LifetimeRegion member a property access names (`region.run`), by
 * the declaration it resolves to. */
export function lifetimeRegionMemberOf(
  program: ts.Program,
  access: ts.PropertyAccessExpression,
  known: Map<string, boolean>,
): "run" | "release" | null {
  const checker = program.getTypeChecker();
  const symbol = checker.getSymbolAtLocation(access.name);
  const decl = symbol ? symbol.declarations[0] : undefined;
  if (decl === undefined || !ts.isMethodDeclaration(decl)) return null;
  const owner = decl.parent;
  if (
    !ts.isClassDeclaration(owner) ||
    owner.name?.text !== "LifetimeRegion" ||
    !isExperimentalDeclarationFile(ts.getSourceFileOfNode(owner), known)
  )
    return null;
  const name = access.name.text;
  return name === "run" || name === "release" ? name : null;
}

export type InternTableMember = "get" | "has" | "getOrInsert" | "getOrInsertComputed" | "size";

/** The InternTable member a property access names (`table.get`), by the
 * declaration it resolves to. */
export function internTableMemberOf(
  program: ts.Program,
  access: ts.PropertyAccessExpression,
  known: Map<string, boolean>,
): InternTableMember | null {
  const checker = program.getTypeChecker();
  const symbol = checker.getSymbolAtLocation(access.name);
  const decl = symbol ? symbol.declarations[0] : undefined;
  if (
    decl === undefined ||
    !(
      ts.isMethodDeclaration(decl) ||
      ts.isPropertyDeclaration(decl) ||
      ts.isGetAccessorDeclaration(decl)
    )
  )
    return null;
  const owner = decl.parent;
  if (
    !ts.isClassDeclaration(owner) ||
    owner.name?.text !== "InternTable" ||
    !isExperimentalDeclarationFile(ts.getSourceFileOfNode(owner), known)
  )
    return null;
  const name = access.name.text;
  return name === "get" ||
    name === "has" ||
    name === "getOrInsert" ||
    name === "getOrInsertComputed" ||
    name === "size"
    ? name
    : null;
}

export type ThreadSlotsMember = "get" | "has" | "set" | "delete";

/** The ThreadSlots member a property access names (`slots.get`), by the
 * declaration it resolves to. */
export function threadSlotsMemberOf(
  program: ts.Program,
  access: ts.PropertyAccessExpression,
  known: Map<string, boolean>,
): ThreadSlotsMember | null {
  const checker = program.getTypeChecker();
  const symbol = checker.getSymbolAtLocation(access.name);
  const decl = symbol ? symbol.declarations[0] : undefined;
  if (decl === undefined || !ts.isMethodDeclaration(decl)) return null;
  const owner = decl.parent;
  if (
    !ts.isClassDeclaration(owner) ||
    owner.name?.text !== "ThreadSlots" ||
    !isExperimentalDeclarationFile(ts.getSourceFileOfNode(owner), known)
  )
    return null;
  const name = access.name.text;
  return name === "get" || name === "has" || name === "set" || name === "delete" ? name : null;
}
