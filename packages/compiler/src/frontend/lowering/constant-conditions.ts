import type { IrExpr } from "../../ir/ir.js";
import * as ts from "../ts7/adapter.js";
import { withoutParentheses } from "../outer-expressions.js";
import { definedEnvValue, definedIdentifierValue, type DefineValue } from "../defines.js";
import { definedValue } from "../define-branches.js";
import { experimentalImportOf } from "../experimental-import.js";
import { isWriteTarget } from "./binding-analysis.js";
import { denotesEnvironment } from "./builtins/environment.js";
import { erasedGlobalBindingOf } from "./global-object-writes.js";
import { ambientUndefinedVarSymbolOf } from "./lower-namespaces.js";
import type { Lowerer } from "./lowerer.js";
import { unitReuseEnabled } from "./unit-reuse.js";

/* Conditions that have one value in every run of the program:
 *
 *   const DEV = false;
 *   if (DEV) {
 *     Object.freeze(config);
 *   }
 *
 * The untaken arm of such an `if` is code the program never runs, so it does
 * not lower (lowerStatement), and what lowering it would have switched on
 * for the whole program stays off: the integrity words and write checks of
 * a program that freezes untyped values (frozen-records.ts
 * noteUntypedIntegrity) are the case this exists for. The right operand of
 * `&&` and `||` after a constant left operand that decides the result is
 * the same case (`DEV && check(x)`, expressions/binary.ts), and so is the
 * unselected arm of a conditional expression (`DEV ? check(x) : x`,
 * expressions/narrowing.ts lowerTernary).
 *
 * What is left is never more than the code without the fold. A condition
 * that runs nothing (conditionRunsNothing) is left out, so the `if` is its
 * taken arm and the conditional expression is its selected operand, the
 * same IR as that code written alone. A condition that can throw, a
 * `const` read before its declaration, still runs: the `if` evaluates it
 * and then runs the taken arm, and the conditional expression keeps both
 * operands.
 *
 * A `--define`d `process.env.NAME` holds its value in every run because the
 * executable sets it when it starts and a change that names it is a build
 * error (refuseDefinedEnvWrite). A change through a name the build cannot
 * read (`process.env[name] = v`) could be a change of that variable, so in
 * a program that makes one the comparisons `--define` decides are not
 * constant here (changesEnvironmentByComputedName) and follow the variable
 * as under Node. The same holds where the build cannot read every writer
 * at all (definedConditionsFollowTheRun): in a program that runs code in
 * Node.js, whose JavaScript shares the process's environment and is not
 * lowered, and in a build that reuses lowered units, whose stored units
 * are not lowered again when another declaration gains such a write.
 *
 * In addition to boolean literals and `process.env.NAME` defines, pure
 * compile-time constants include target constants (`process.arch`,
 * `process.platform`, `@scriptc/experimental`'s `pointerSize()`), identifier
 * `--define NAME=VALUE` bindings, `const` bindings initialized from them,
 * and pure scalar unary/binary/conditional expressions over those values. */

/** The compile-time `--define` value of `id`, or undefined when `id` is not
 * defined or is shadowed by a non-ambient local, module, or imported binding. */
export function definedIdentifierAt(lowerer: Lowerer, id: ts.Identifier): DefineValue | undefined {
  const value = definedIdentifierValue(lowerer.define, id.text);
  if (value === undefined) return undefined;
  const parent = id.parent;
  const rawSym =
    parent !== undefined && ts.isShorthandPropertyAssignment(parent) && parent.name === id
      ? lowerer.checker.getShorthandAssignmentValueSymbol(parent)
      : lowerer.checker.getSymbolAtLocation(id);
  if (rawSym === undefined) return value;
  if ((rawSym.flags & ts.SymbolFlags.Alias) !== 0) return undefined;
  if (ambientUndefinedVarSymbolOf(lowerer, id) !== null || erasedGlobalBindingOf(lowerer, id)) {
    return value;
  }
  return undefined;
}

/** The value of a constant condition, or null when it needs evaluation. */
export function constantCondition(lowerer: Lowerer, expr: ts.Expression): boolean | null {
  const value = constantScalarValue(lowerer, expr, new Set());
  return value === null ? null : Boolean(value);
}

/** The compile-time scalar value of `expr` (string, boolean, or finite number),
 * or null when evaluation must happen at run time. Pure AST evaluation only. */
export function constantScalarValue(
  lowerer: Lowerer,
  expr: ts.Expression,
  seen: Set<ts.Node> = new Set(),
): DefineValue | null {
  const e = withoutParentheses(expr);
  if (e.kind === ts.SyntaxKind.TrueKeyword) return true;
  if (e.kind === ts.SyntaxKind.FalseKeyword) return false;
  if (ts.isStringLiteral(e) || ts.isNoSubstitutionTemplateLiteral(e)) return e.text;
  if (ts.isNumericLiteral(e)) {
    const n = Number(e.text);
    return Number.isFinite(n) ? n : null;
  }
  const targetConst = targetConstantValue(lowerer, e);
  if (targetConst !== null) return targetConst;
  const envConst = definedEnvReadValue(lowerer, e);
  if (envConst !== null) return envConst;
  if (ts.isIdentifier(e)) {
    const defined = definedIdentifierAt(lowerer, e);
    if (defined !== undefined) return defined;
    const initializer = constInitializer(lowerer, e);
    if (initializer === null || seen.has(initializer)) return null;
    seen.add(initializer);
    const val = constantScalarValue(lowerer, initializer, seen);
    seen.delete(initializer);
    return val;
  }
  if (ts.isTypeOfExpression(e)) {
    const operand = constantScalarValue(lowerer, e.expression, seen);
    return operand === null ? null : typeof operand;
  }
  if (ts.isPrefixUnaryExpression(e)) {
    const operand = constantScalarValue(lowerer, e.operand, seen);
    if (operand === null) return null;
    switch (e.operator) {
      case ts.SyntaxKind.ExclamationToken:
        return !operand;
      case ts.SyntaxKind.PlusToken:
        return typeof operand === "number" ? +operand : null;
      case ts.SyntaxKind.MinusToken:
        return typeof operand === "number" && Number.isFinite(-operand) ? -operand : null;
      case ts.SyntaxKind.TildeToken:
        return typeof operand === "number" ? ~operand : null;
      default:
        return null;
    }
  }
  if (ts.isConditionalExpression(e)) {
    const cond = constantScalarValue(lowerer, e.condition, seen);
    if (cond === null) return null;
    return constantScalarValue(lowerer, cond ? e.whenTrue : e.whenFalse, seen);
  }
  if (!ts.isBinaryExpression(e)) return null;
  const op = e.operatorToken.kind;
  if (op === ts.SyntaxKind.AmpersandAmpersandToken || op === ts.SyntaxKind.BarBarToken) {
    const isAnd = op === ts.SyntaxKind.AmpersandAmpersandToken;
    const left = constantScalarValue(lowerer, e.left, seen);
    if (left === null) return null;
    if (Boolean(left) !== isAnd) return left;
    return constantScalarValue(lowerer, e.right, seen);
  }
  const left = constantScalarValue(lowerer, e.left, seen);
  if (left === null) return null;
  const right = constantScalarValue(lowerer, e.right, seen);
  if (right === null) return null;
  switch (op) {
    case ts.SyntaxKind.EqualsEqualsEqualsToken:
      return left === right;
    case ts.SyntaxKind.ExclamationEqualsEqualsToken:
      return left !== right;
    case ts.SyntaxKind.EqualsEqualsToken:
      return typeof left === typeof right ? left === right : null;
    case ts.SyntaxKind.ExclamationEqualsToken:
      return typeof left === typeof right ? left !== right : null;
    case ts.SyntaxKind.LessThanToken:
      return typeof left === typeof right && (typeof left === "number" || typeof left === "string")
        ? left < right
        : null;
    case ts.SyntaxKind.LessThanEqualsToken:
      return typeof left === typeof right && (typeof left === "number" || typeof left === "string")
        ? left <= right
        : null;
    case ts.SyntaxKind.GreaterThanToken:
      return typeof left === typeof right && (typeof left === "number" || typeof left === "string")
        ? left > right
        : null;
    case ts.SyntaxKind.GreaterThanEqualsToken:
      return typeof left === typeof right && (typeof left === "number" || typeof left === "string")
        ? left >= right
        : null;
    case ts.SyntaxKind.PlusToken:
      if (typeof left === "number" && typeof right === "number") {
        const sum = left + right;
        return Number.isFinite(sum) ? sum : null;
      }
      if (typeof left === "string" && typeof right === "string") return left + right;
      return null;
    case ts.SyntaxKind.MinusToken:
      if (typeof left === "number" && typeof right === "number") {
        const diff = left - right;
        return Number.isFinite(diff) ? diff : null;
      }
      return null;
    case ts.SyntaxKind.AsteriskToken:
      if (typeof left === "number" && typeof right === "number") {
        const prod = left * right;
        return Number.isFinite(prod) ? prod : null;
      }
      return null;
    case ts.SyntaxKind.SlashToken:
      if (typeof left === "number" && typeof right === "number" && right !== 0) {
        const quot = left / right;
        return Number.isFinite(quot) ? quot : null;
      }
      return null;
    case ts.SyntaxKind.PercentToken:
      if (typeof left === "number" && typeof right === "number" && right !== 0) {
        const rem = left % right;
        return Number.isFinite(rem) ? rem : null;
      }
      return null;
    case ts.SyntaxKind.LessThanLessThanToken:
      return typeof left === "number" && typeof right === "number" ? left << right : null;
    case ts.SyntaxKind.GreaterThanGreaterThanToken:
      return typeof left === "number" && typeof right === "number" ? left >> right : null;
    case ts.SyntaxKind.GreaterThanGreaterThanGreaterThanToken:
      return typeof left === "number" && typeof right === "number" ? left >>> right : null;
    case ts.SyntaxKind.BarToken:
      return typeof left === "number" && typeof right === "number" ? left | right : null;
    case ts.SyntaxKind.AmpersandToken:
      return typeof left === "number" && typeof right === "number" ? left & right : null;
    case ts.SyntaxKind.CaretToken:
      return typeof left === "number" && typeof right === "number" ? left ^ right : null;
    default:
      return null;
  }
}

/** Compile-time target constants: `process.arch`, `process.platform`, and
 * `@scriptc/experimental`'s `pointerSize()`. */
function targetConstantValue(lowerer: Lowerer, e: ts.Expression): string | number | null {
  if (ts.isPropertyAccessExpression(e) && e.questionDotToken === undefined) {
    if (lowerer.isStdlibGlobal(e.expression, "process")) {
      if (e.name.text === "arch") return lowerer.targetArch;
      if (e.name.text === "platform") return lowerer.targetPlatform;
    }
    return null;
  }
  if (ts.isElementAccessExpression(e) && e.questionDotToken === undefined) {
    const key = withoutParentheses(e.argumentExpression);
    if (
      (ts.isStringLiteral(key) || ts.isNoSubstitutionTemplateLiteral(key)) &&
      lowerer.isStdlibGlobal(e.expression, "process")
    ) {
      if (key.text === "arch") return lowerer.targetArch;
      if (key.text === "platform") return lowerer.targetPlatform;
    }
    return null;
  }
  if (
    ts.isCallExpression(e) &&
    e.questionDotToken === undefined &&
    e.arguments.nodes.length === 0 &&
    ts.isIdentifier(e.expression) &&
    experimentalImportOf(lowerer.program, e.expression) === "pointerSize"
  ) {
    return lowerer.targetPointerSize;
  }
  return null;
}

/** The string value of a `--define`d `process.env.NAME` / `process.env["NAME"]`
 * read, subject to the environment-write and island guards. */
function definedEnvReadValue(lowerer: Lowerer, e: ts.Expression): string | null {
  if (lowerer.define === undefined) return null;
  let name: string | null = null;
  let envExpr: ts.Expression | null = null;
  if (ts.isPropertyAccessExpression(e) && e.questionDotToken === undefined) {
    envExpr = e.expression;
    name = e.name.text;
  } else if (ts.isElementAccessExpression(e) && e.questionDotToken === undefined) {
    const key = withoutParentheses(e.argumentExpression);
    if (ts.isStringLiteral(key) || ts.isNoSubstitutionTemplateLiteral(key)) {
      envExpr = e.expression;
      name = key.text;
    }
  }
  if (name === null || envExpr === null) return null;
  const env = withoutParentheses(envExpr);
  if (
    !ts.isPropertyAccessExpression(env) ||
    env.questionDotToken !== undefined ||
    env.name.text !== "env" ||
    !lowerer.isStdlibGlobal(env.expression, "process")
  ) {
    return null;
  }
  const value = definedEnvValue(lowerer.define, name);
  if (value === undefined) return null;
  if (definedConditionsFollowTheRun(lowerer) || changesEnvironmentByComputedName(lowerer)) {
    return null;
  }
  return value;
}

/** The initializer of the `const` declaration `ident` reads, or null: a
 * `let`, a `var`, a parameter, a destructured name and an ambient
 * declaration can hold other values. */
function constInitializer(lowerer: Lowerer, ident: ts.Identifier): ts.Expression | null {
  const declaration = lowerer.resolveValueSymbol(ident)?.valueDeclaration;
  if (
    declaration === undefined ||
    !ts.isVariableDeclaration(declaration) ||
    !ts.isIdentifier(declaration.name) ||
    declaration.initializer === undefined
  )
    return null;
  const list = declaration.parent;
  const blockScoped = ts.NodeFlags.Let | ts.NodeFlags.Const | ts.NodeFlags.Using;
  if (
    list === undefined ||
    !ts.isVariableDeclarationList(list) ||
    (list.flags & blockScoped) !== ts.NodeFlags.Const ||
    (ts.getCombinedModifierFlags(declaration) & ts.ModifierFlags.Ambient) !== 0
  )
    return null;
  return declaration.initializer;
}

/** The value of a condition `--define` decides, when each `process` it
 * names is Node's global, the build reads every writer of the environment
 * and the program changes no variable through a name the build cannot
 * read. Such a condition reads the environment and nothing else. */
function definedCondition(lowerer: Lowerer, e: ts.Expression): boolean | null {
  if (lowerer.define === undefined) return null;
  const value = definedValue(e, lowerer.define);
  if (typeof value !== "boolean" || definedConditionsFollowTheRun(lowerer)) return null;
  let global = true;
  const visit = (n: ts.Node): void => {
    if (!global) return;
    if (ts.isIdentifier(n)) {
      if (n.text === "process" && !lowerer.isStdlibGlobal(n, "process")) global = false;
      return;
    }
    ts.forEachChild(n, visit);
  };
  visit(e);
  return global && !changesEnvironmentByComputedName(lowerer) ? value : null;
}

/** Whether this build cannot read every writer of the environment, so that
 * no comparison `--define` decides is constant in it:
 *
 * - The program runs code in Node.js (Lowerer.mayRunInNode). A Node island
 *   is the same process with the same environment, and its JavaScript is
 *   not lowered: neither the build error for a change that names a defined
 *   variable nor the walk for computed names reads it.
 *
 *     import { configure } from "island-package"; // sets process.env.NODE_ENV
 *     configure();
 *     if (process.env.NODE_ENV !== "production") check();
 *
 * - The build reuses lowered units (unit-reuse.ts). A stored unit that
 *   holds a folded condition spells only the names of its own text, so it
 *   would apply unchanged after another declaration gains
 *   `process.env[name] = v`. */
function definedConditionsFollowTheRun(lowerer: Lowerer): boolean {
  return unitReuseEnabled() || lowerer.mayRunInNode();
}

/** Whether the program writes or deletes an environment variable through a
 * name that is not a literal, found on first use:
 *
 *   process.env[name] = value;
 *   delete env[key]; // const env = process.env
 *
 * The variable could be one `--define` fixes, which no build error can say
 * (refuseDefinedEnvWrite reads literal names). Every form that targets the
 * member counts, whether or not its write reaches the environment today:
 * the compound assignments, `++`, a destructuring pattern, a `for` loop's
 * variable. */
function changesEnvironmentByComputedName(lowerer: Lowerer): boolean {
  if (lowerer.computedEnvironmentWrite !== null) return lowerer.computedEnvironmentWrite;
  let found = false;
  for (const sf of lowerer.program.getImplementationSourceFiles()) {
    if (found) break;
    if (sf.isDeclarationFile) continue;
    ts.walkPreorder(sf, (node) => {
      if (found) return "skip";
      if (
        ts.isElementAccessExpression(node) &&
        !ts.isStringLiteralLike(withoutParentheses(node.argumentExpression)) &&
        isWritten(node) &&
        denotesEnvironment(lowerer, node.expression)
      )
        found = true;
      return undefined;
    });
  }
  lowerer.computedEnvironmentWrite = found;
  return found;
}

/** Whether an access is assigned, updated or deleted (isWriteTarget), also
 * under the wrappers that name the same member, as an element of a
 * destructuring pattern, and as the variable of a `for` loop. */
function isWritten(access: ts.Expression): boolean {
  let node: ts.Node = access;
  for (;;) {
    const parent = node.parent;
    if (parent === undefined) return false;
    if (ts.isForOfStatement(parent) || ts.isForInStatement(parent))
      return parent.initializer === node;
    if (
      ts.isParenthesizedExpression(parent) ||
      ts.isAsExpression(parent) ||
      ts.isNonNullExpression(parent) ||
      ts.isSatisfiesExpression(parent) ||
      ts.isArrayLiteralExpression(parent) ||
      ts.isSpreadElement(parent) ||
      ts.isObjectLiteralExpression(parent) ||
      ts.isSpreadAssignment(parent) ||
      (ts.isPropertyAssignment(parent) && parent.initializer === node)
    ) {
      node = parent;
      continue;
    }
    return isWriteTarget(node as ts.Expression);
  }
}

/** Whether a constant condition, lowered to `cond`, runs nothing, so that
 * the code it selects may stand without it: a literal, a read of a binding
 * that needs no check, `!` of one, or a condition that only reads the
 * environment (definedCondition). A binding that can be read before its
 * declaration has run is checked at the read, which throws as under Node,
 * so such a condition has to run:
 * - a module binding with an initialization flag gets the check after its
 *   function is lowered, on the reference that is still there
 *   (cycle-initialization.ts), so every read of a flagged binding counts;
 * - a local that a closure declared above it reads is a `tdz` local, whose
 *   references the backend checks.
 * A module binding's own `tdz` guard needs pointer storage, which a
 * reference of type bool does not have. */
function irRunsNothing(lowerer: Lowerer, e: IrExpr): boolean {
  switch (e.kind) {
    case "boolLit":
    case "numLit":
    case "strLit":
    case "unitLit":
      return true;
    case "varRef": {
      const id = e.localId;
      if (lowerer.cycleInitFlags.has(id)) return false;
      if (lowerer.ctx.locals.find((local) => local.id === id)?.tdz === true) return false;
      if (id.startsWith("%g.")) {
        const global = lowerer.globalsList.find((g) => g.id === id);
        if (global?.tdz === true || global?.initFlag !== undefined) return false;
      }
      return true;
    }
    case "unary":
    case "toBool":
      return irRunsNothing(lowerer, e.operand);
    case "bin":
    case "strEq":
    case "strCmp":
    case "logical":
      return irRunsNothing(lowerer, e.left) && irRunsNothing(lowerer, e.right);
    case "ternary":
      return (
        irRunsNothing(lowerer, e.cond) &&
        irRunsNothing(lowerer, e.then) &&
        irRunsNothing(lowerer, e.else_)
      );
    default:
      return false;
  }
}

export function conditionRunsNothing(lowerer: Lowerer, expr: ts.Expression, cond: IrExpr): boolean {
  if (irRunsNothing(lowerer, cond)) return true;
  return definedCondition(lowerer, expr) !== null;
}
