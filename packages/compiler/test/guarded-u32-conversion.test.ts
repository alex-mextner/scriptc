import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { compile } from "../src/index.js";

test("only an ordered guard elides the general ToUint32 fallback", async () => {
  const dir = await mkdtemp(join(tmpdir(), "scriptc-guarded-word-"));
  try {
    const entry = join(dir, "convert.ts"),
      outPath = join(dir, "convert.ll");
    await writeFile(
      entry,
      `
      export function guarded(input: number): number {
        const x = input / 1;
        if (!(x >= 0 && x <= 4294967295)) return -1;
        const cell = x >>> 0;
        if (cell !== x) return -1;
        return cell;
      }
      export function unordered(x: number): number {
        // Both comparisons are false for NaN: it reaches the conversion.
        if (x < 0 || x > 4294967295) return -1;
        const cell = x >>> 0;
        return cell;
      }
      export function general(x: number): number { return x >>> 0; }
      export function versioned(input: number, n: number): number {
        const y=input/3;let i=0;let sum=0;
        while(i<n){const x=y+1;sum+=y%60;if(!(x>=0&&x<=4294967295))return sum;
          const word=x>>>0;if(x===65)sum+=word;i=(i+1)|0;
        }return sum;
      }
      export function afterLoop(x: number, n: number): number {
        let sum=0;
        for(let i=0;i<n;i=(i+1)|0){
          if(!(x>=0&&x<=4294967295))return sum;
          const word=x>>>0;sum+=word;
        }
        return Math.imul(x,3)+sum;
      }
      export function codeUnit(s: string, n: number): number {
        let sum=0;
        for(let i=0;i<n;i=(i+1)|0){const x=s.charCodeAt(i);
          if(x===65)sum+=1;
          if(!(x>=0&&x<=4294967295))return sum;
          const word=x>>>0;
          sum+=word;
        }return sum;
      }
      export function guardedLoop(xs: Float64Array): number {
        let sum=0;
        for(let i=0;i<xs.length;i++){const x=xs[i]!;
          if (!(x >= 0 && x <= 4294967295)) return -1;
          const cell=x>>>0; if(cell!==x)return -1;sum+=cell;
        }return sum;
      }
      export function mixed(xs: Float64Array): number {
        let sum=0;
        for(let i=0;i<xs.length;i++){const x=xs[i]!;sum+=x|0;
          if (!(x >= 0 && x <= 4294967295)) return -1;
          const cell=x>>>0; if(cell!==x)return -1;sum+=cell;
        }return sum;
      }
    `,
    );
    const built = await compile(entry, {
      entry,
      outDir: dir,
      outPath,
      outputKind: "llvm",
      keepExports: true,
    });
    expect(built.ok, JSON.stringify(built)).toBe(true);
    const ir = await readFile(outPath, "utf8");
    function body(name: string, borrowed = false): string {
      const found = new RegExp(
        `^define internal [^\\n]*@sc_${borrowed ? "bf" : "f"}_${name}\\([^]*?^}`,
        "m",
      ).exec(ir);
      expect(found, name).not.toBeNull();
      return found![0];
    }
    expect(body("guarded")).toMatch(/fptoui double %\S+ to i32/);
    expect(body("guarded")).not.toContain("uint32.coerce.slow");
    expect(body("guarded")).toMatch(/fcmp (?:u?ne|oeq) double/);
    expect(body("unordered")).toContain("uint32.coerce.slow");
    expect(body("general")).toContain("uint32.coerce.slow");
    expect(body("guardedLoop", true)).toContain("fptoui double");
    expect(body("guardedLoop", true)).not.toContain("uint32.coerce.slow");
    expect(body("guardedLoop", true)).not.toContain("integer view x");
    expect(body("mixed", true)).toContain("uint32.coerce.slow");
    expect(body("mixed", true)).toContain("integer view x");
    const codeUnit = body("codeUnit", true);
    expect(codeUnit).toContain("integer view x");
    expect(codeUnit).toContain("ordered view x");
    expect(codeUnit).toMatch(/(%\w+) = trunc i64 65 to i32\n\s*%\w+ = icmp eq i32 %\w+, \1\b/);
    expect(body("afterLoop_int32Params[.]i32")).toContain("integer view x");
    expect(body("afterLoop_int32Fallback")).toContain("integer view x");
    expect(ir).toContain("entry.fast");
    expect(ir).toMatch(/; versioned[^}]*integer view x/);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
