/** A compile-time defined constant value: string, boolean, or finite number. */
export type DefineValue = string | boolean | number;

/** `--define` values: `process.env.NAME` (string, also set at process startup
 * and resolved in JavaScript branches) or an identifier `NAME` (string,
 * boolean, or finite number, folded at compile time wherever it refers to an
 * unbound or ambient global identifier). */
export type Defines = Readonly<Record<string, DefineValue>>;

export const DEFINE_ENV_KEY_RE = /^process\.env\.[A-Za-z_][A-Za-z0-9_]*$/;
export const DEFINE_IDENT_KEY_RE = /^[A-Za-z_$][A-Za-z0-9_$]*$/;

export function isProcessEnvDefineKey(key: string): boolean {
  return DEFINE_ENV_KEY_RE.test(key);
}

export function isIdentifierDefineKey(key: string): boolean {
  return DEFINE_IDENT_KEY_RE.test(key);
}

export function definedEnvValue(defines: Defines | undefined, name: string): string | undefined {
  const value = defines?.[`process.env.${name}`];
  return typeof value === "string" ? value : undefined;
}

export function definedIdentifierValue(
  defines: Defines | undefined,
  name: string,
): DefineValue | undefined {
  if (defines === undefined || !isIdentifierDefineKey(name)) return undefined;
  return Object.prototype.hasOwnProperty.call(defines, name) ? defines[name] : undefined;
}

/** Validate and merge programmatic `define` and `defines` option maps into one
 * canonical `Defines` record, or return undefined when neither is set. */
export function mergeDefines(
  define: Defines | undefined,
  defines: Defines | undefined,
): Defines | undefined {
  if (define === undefined && defines === undefined) return undefined;
  const merged: Record<string, DefineValue> = {};
  for (const source of [define, defines]) {
    if (source === undefined) continue;
    for (const [key, value] of Object.entries(source)) {
      if (isProcessEnvDefineKey(key)) {
        if (typeof value !== "string") {
          throw new Error(`--define: ${key} value must be a string`);
        }
      } else if (isIdentifierDefineKey(key)) {
        if (
          typeof value !== "string" &&
          typeof value !== "boolean" &&
          !(typeof value === "number" && Number.isFinite(value))
        ) {
          throw new Error(`--define: ${key} value must be a string, boolean, or finite number`);
        }
      } else {
        throw new Error(
          `--define: defining '${key}' is not supported (expected an identifier NAME or process.env.NAME)`,
        );
      }
      if (Object.prototype.hasOwnProperty.call(merged, key) && merged[key] !== value) {
        throw new Error(`--define: ${key} is defined twice with different values`);
      }
      merged[key] = value;
    }
  }
  return Object.keys(merged).length > 0 ? merged : undefined;
}
