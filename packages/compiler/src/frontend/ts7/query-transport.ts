/** Synchronous queries on a lent Program. Reply bytes remain live until the
 * borrower disposes its projection. */
export type Ts7BorrowedQuery = (method: string, payload: Uint8Array) => Uint8Array;

/** Zero-dependency synchronous request/response transport for TypeScript 7
 * queries. Callers send UTF-8 JSON request payloads in borrowed `Uint8Array`
 * frames and receive raw UTF-8 JSON or binary AST response frames, without
 * requiring a child process or MessagePack pipe.
 *
 * Hooks are function-valued properties (rather than class methods) so callers
 * can pass plain records without dynamic dispatch in native builds. */
export interface QueryTransport {
  /** Execute one synchronous query (`method`, UTF-8 JSON `payload`) and return
   * the raw response bytes (UTF-8 JSON or binary AST). */
  readonly request: (method: string, payload: Uint8Array) => Uint8Array;
  /** Release transport-owned resources when the owning session closes. */
  readonly close?: (() => void) | undefined;
  /** Register a host callback (such as virtual filesystem hooks) when the
   * transport invokes client callbacks during a request. */
  readonly registerCallback?:
    | ((name: string, callback: (payload: string) => string) => void)
    | undefined;
  /** Whether the transport answers server-side timing (`getServerTiming`). */
  readonly hasServerTiming?: boolean | undefined;
}

/** Wrap a synchronous borrowed-program query callback as a `QueryTransport`. */
export function borrowedQueryTransport(
  query: Ts7BorrowedQuery,
  close?: () => void,
): QueryTransport {
  return close === undefined ? { request: query } : { request: query, close };
}
