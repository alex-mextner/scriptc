/** A USDT probe name as `probeFire` spells it: a bare name, whose arguments
 * keep the default wire types (`int` for a number, `uint64_t` for a bigint),
 * or a D prototype `name(type, ...)` naming each argument's exact wire type
 * as `dtrace -h` and SystemTap notes carry it. */
export type ProbeWireType = "uint8_t" | "uint32_t" | "uint64_t" | "char*";

export interface ProbePrototype {
  readonly name: string;
  /** `null` for a bare name. */
  readonly wire: readonly ProbeWireType[] | null;
}

const PROBE_NAME = /^[A-Za-z_][A-Za-z0-9_-]*$/;
const WIRE_TYPES: ReadonlySet<string> = new Set(["uint8_t", "uint32_t", "uint64_t", "char*"]);

/** The prototype `text` spells, or the reason it spells none. */
export function parseProbePrototype(text: string): ProbePrototype | string {
  const open = text.indexOf("(");
  if (open < 0) {
    return PROBE_NAME.test(text)
      ? { name: text, wire: null }
      : `probe name must match ${PROBE_NAME.source}`;
  }
  const name = text.slice(0, open);
  if (!PROBE_NAME.test(name)) return `probe name must match ${PROBE_NAME.source}`;
  if (!text.endsWith(")")) return `probe prototype must end with ")"`;
  const inner = text.slice(open + 1, -1).trim();
  const wire: ProbeWireType[] = [];
  if (inner !== "") {
    for (const part of inner.split(",")) {
      const type = part.trim();
      if (!WIRE_TYPES.has(type))
        return `probe wire type "${type}" is not one of uint8_t, uint32_t, uint64_t, char*`;
      wire.push(type as ProbeWireType);
    }
  }
  return { name, wire };
}

/** The C type name Apple's `dtrace -h` mangles into a probe symbol. */
export function probeWireCType(type: ProbeWireType): string {
  return type === "char*" ? "char *" : type;
}
