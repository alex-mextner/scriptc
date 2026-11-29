/* The lent step region (llvm/lent-region.ts): a bump region a host lends a
 * compiled library for one step. Allocations a verified certificate attests
 * step-local are placed in it while it is bound on the calling thread; the
 * host resets it when the step ends or yields, which reclaims them all at
 * once.
 *
 * The definitions are emitted, weak_odr, by every object that has a
 * step-local site, so a link holds one of each; a host that links no such
 * object binds nothing. The runtime archive defines none of them: this
 * header declares them so every name the backend emits has its C
 * declaration (scr_runtime.h includes it).
 *
 * Host protocol:
 * - The host lends the descriptor and its bytes exclusively to one thread
 *   from bind to reset: nothing else reads or writes them in that interval.
 *   `base` is 8-aligned and committed as touched, so it never moves; `end`
 *   is its size. Keep the region from step to step.
 * - Bind it before a step runs: 0 bound; 1 refused, because this thread
 *   already has a bound region (one writer per thread), which stays bound.
 * - When the step returns, suspends or ends, first copy out what must
 *   outlive it, then reset. Only the thread that bound the region resets
 *   it: 0 with `*peak` the highest top the step reached, the top, the peak
 *   and `exhausted` zeroed and the binding cleared; 1 for a region not bound
 *   on this thread, which changes nothing. `hwm` keeps the highest top any
 *   step reached: bytes below it hold what an earlier step wrote.
 * - A step that finds the region full ends: `exhausted` holds the top the
 *   allocation needed, and the export returns with the noncatchable
 *   termination pending (ScrExcKind SCR_EXC_TERMINATE). The program's catch
 *   and finally handlers do not run for it, and nothing after the
 *   allocating site does. The host reads `exhausted`, clears the
 *   exception (scr_exc_clear), resets, and binds the next step.
 * Without a bound region every site allocates on the heap. */
#ifndef SCR_LENT_REGION_H
#define SCR_LENT_REGION_H

#include <stdint.h>

typedef struct ScrLentRegion {
  uint8_t *base;
  uint64_t top;       /* next free offset; step-local allocations bump it */
  uint64_t end;       /* bytes reserved at base */
  uint64_t peak;      /* highest top of the bound interval */
  uint64_t hwm;       /* highest top any interval reached */
  uint64_t exhausted; /* the top a refused allocation needed; 0 while none was */
} ScrLentRegion;

/* The region bound on the calling thread, or NULL; bind and reset own it. */
extern _Thread_local ScrLentRegion *scr_lent_region_cur;

int32_t scr_lent_region_bind(ScrLentRegion *region);
int32_t scr_lent_region_reset(ScrLentRegion *region, uint64_t *peak);

#endif
