/* The host's lent step region (runtime
 * scr_lent_region.h): where an allocation a verified certificate attests
 * step-local is placed while the host has a step region bound on the thread.
 *
 * The host reserves the region's bytes (8-aligned, committed as touched, so
 * the base never moves), binds it before a step runs and resets it when the
 * step ends or yields; a reset is one store of the top. An attested site
 * calls the step constructor `<new>.s`:
 * - no region bound: the heap constructor, as without the certificate;
 * - room: a pointer bump at the top, the object zeroed and given the
 *   immortal count (its retains and releases change nothing, and nothing
 *   frees it singly), the interval's peak and the region's high-water mark
 *   raised;
 * - no room: the step ends (§4.3 rule 6). The constructor records the
 *   request in the region's `exhausted` and leaves the noncatchable
 *   termination pending (SCR_EXC_TERMINATE); the site checks it at once,
 *   and every unwind of a module with step sites skips the program's catch
 *   and finally handlers for it (LlEmitter.emitUnwind), so it reaches the
 *   host at the export boundary with nothing after the site run. The
 *   object comes from the heap so the frame unwinds over a valid value.
 * The bind, the reset and the thread's binding are defined here,
 * weak_odr, by every object that has a step site, so a link holds one
 * of each. */
import type { ArenaHost } from "./arenas.js";

/** The step constructor of a heap constructor `newSym`. */
export function lentNewSym(newSym: string): string {
  return `${newSym}.s`;
}

/** ScrExcKind's noncatchable context shutdown (scr_exception.h). */
export const SCR_EXC_TERMINATE = 8;

const REGION = "%ScrLentRegion";

/** The region's layout, the thread's binding, and bind and reset. */
function declareRegion(host: ArenaHost): void {
  host.declare(
    `${REGION} = type { ptr, i64, i64, i64, i64, i64 } ; base, top, end, peak, hwm, exhausted`,
  );
  host.declare(`@scr_lent_region_cur = weak_odr thread_local global ptr null`);
  host.declare(`declare nonnull ptr @llvm.threadlocal.address.p0(ptr nonnull)`);
  host.declare(
    [
      `define weak_odr i32 @scr_lent_region_bind(ptr %r) nounwind {`,
      `entry:`,
      `  %cur = call ptr @llvm.threadlocal.address.p0(ptr @scr_lent_region_cur)`,
      `  %bound = load ptr, ptr %cur`,
      `  %busy = icmp ne ptr %bound, null`,
      `  br i1 %busy, label %refuse, label %bind`,
      `refuse:`,
      `  ret i32 1`,
      `bind:`,
      `  store ptr %r, ptr %cur`,
      `  ret i32 0`,
      `}`,
    ].join("\n"),
  );
  // Only the region bound on this thread is reset: a reset of any other
  // changes nothing and answers 1.
  host.declare(
    [
      `define weak_odr i32 @scr_lent_region_reset(ptr %r, ptr %peak.out) nounwind {`,
      `entry:`,
      `  %cur = call ptr @llvm.threadlocal.address.p0(ptr @scr_lent_region_cur)`,
      `  %bound = load ptr, ptr %cur`,
      `  %mine = icmp eq ptr %bound, %r`,
      `  br i1 %mine, label %reset, label %refuse`,
      `refuse:`,
      `  ret i32 1`,
      `reset:`,
      `  %peakp = getelementptr inbounds ${REGION}, ptr %r, i32 0, i32 3`,
      `  %peak = load i64, ptr %peakp`,
      `  store i64 %peak, ptr %peak.out`,
      `  %topp = getelementptr inbounds ${REGION}, ptr %r, i32 0, i32 1`,
      `  store i64 0, ptr %topp`,
      `  store i64 0, ptr %peakp`,
      `  %exhp = getelementptr inbounds ${REGION}, ptr %r, i32 0, i32 5`,
      `  store i64 0, ptr %exhp`,
      `  store ptr null, ptr %cur`,
      `  ret i32 0`,
      `}`,
    ].join("\n"),
  );
}

/**
 * The step constructor `<new>.s` of an object of `size` bytes (a `size_t`
 * constant expression). `init` stores the header the way the heap
 * constructor does, with the immortal count, into `%o`; `result` is what
 * the constructor returns.
 */
export function lentNewLines(
  host: ArenaHost,
  newSym: string,
  size: string,
  init: string[],
  result: string,
): string[] {
  declareRegion(host);
  const S = host.sizeType;
  host.declare(`declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)`);
  host.declare(`declare i64 @llvm.umax.i64(i64, i64)`);
  host.declare(`declare void @scr_exc_clear()`);
  host.declare(`declare ptr @scr_exc_current_cell()`);
  host.declare(`declare void @scr_exc_cell_changed()`);
  return [
    `define internal ptr @${lentNewSym(newSym)}() alwaysinline { ; in the bound step region`,
    `entry:`,
    `  %cur = call ptr @llvm.threadlocal.address.p0(ptr @scr_lent_region_cur)`,
    `  %r = load ptr, ptr %cur`,
    `  %on = icmp ne ptr %r, null`,
    `  br i1 %on, label %region, label %heap`,
    `region:`,
    `  %topp = getelementptr inbounds ${REGION}, ptr %r, i32 0, i32 1`,
    `  %top = load i64, ptr %topp`,
    `  %endp = getelementptr inbounds ${REGION}, ptr %r, i32 0, i32 2`,
    `  %end = load i64, ptr %endp`,
    `  %off0 = add i64 %top, 7`,
    `  %off = and i64 %off0, -8`,
    ...(S === "i64"
      ? [`  %n0 = add i64 ${size}, 7`]
      : [`  %nw = zext i32 ${size} to i64`, `  %n0 = add i64 %nw, 7`]),
    `  %n = and i64 %n0, -8`,
    `  %next = add i64 %off, %n`,
    `  %fits = icmp ule i64 %next, %end`,
    `  br i1 %fits, label %carve, label %full`,
    `carve:`,
    `  store i64 %next, ptr %topp`,
    `  %peakp = getelementptr inbounds ${REGION}, ptr %r, i32 0, i32 3`,
    `  %peak = load i64, ptr %peakp`,
    `  %peak1 = call i64 @llvm.umax.i64(i64 %peak, i64 %next)`,
    `  store i64 %peak1, ptr %peakp`,
    `  %hwmp = getelementptr inbounds ${REGION}, ptr %r, i32 0, i32 4`,
    `  %hwm = load i64, ptr %hwmp`,
    `  %hwm1 = call i64 @llvm.umax.i64(i64 %hwm, i64 %next)`,
    `  store i64 %hwm1, ptr %hwmp`,
    `  %base = load ptr, ptr %r`,
    `  %o = getelementptr inbounds i8, ptr %base, i64 %off`,
    // Bytes an earlier step wrote are below the mark: clear them.
    `  call void @llvm.memset.p0.i64(ptr align 8 %o, i8 0, i64 %n, i1 false)`,
    ...init,
    `  ret ptr ${result}`,
    `full:`,
    `  %exhp = getelementptr inbounds ${REGION}, ptr %r, i32 0, i32 5`,
    `  store i64 %next, ptr %exhp`,
    `  call void @scr_exc_clear()`,
    `  %cell = call ptr @scr_exc_current_cell()`,
    `  store i32 ${SCR_EXC_TERMINATE}, ptr %cell ; ScrExcCell.kind`,
    `  call void @scr_exc_cell_changed()`,
    `  br label %heap`,
    `heap:`,
    `  %h = call ptr @${newSym}()`,
    `  ret ptr %h`,
    `}`,
    ``,
  ];
}
