/* What runs right after a build disposes its frontend. The native compiler
 * sets it to a full cycle collection (native/cli.ts): the frontend's syntax
 * trees and program state refer to each other, so disposing them leaves
 * cyclic garbage that reference counting cannot free. Under Node it is
 * unset. */
let afterDispose: (() => void) | null = null;

/** The verify and stats modes' running totals (lowering-facts.ts,
 * type-mapper.ts), printed each time a build disposes its frontend: once per
 * round of a build that retries, the totals so far each time. A resident
 * compiler, or one linked into another program, never exits, so a disposed
 * frontend is where the totals can be read. */
const reports: (() => void)[] = [];

export function reportAfterDispose(report: () => void): void {
  reports.push(report);
}

export function setFrontendDisposedHook(hook: () => void): void {
  afterDispose = hook;
}

export function frontendDisposed(): void {
  if (afterDispose !== null) afterDispose();
  for (const report of reports) report();
}
