/* The lent step region (llvm/lent-region.ts): a bump region a host lends a
 * compiled library for one step. Allocations a verified certificate attests
 * step-local are placed in it while it is bound on the calling thread; the
 * host resets it when the step ends or yields, which reclaims them all at
 * once.
 *
 * The definitions are emitted, weak_odr, by every object that has a
 * step-local site, so a link holds one of each; a host that links no such
 * object binds nothing. The runtime archive defines none of them.
 *
 * Host protocol, per thread:
 * - Reserve `base` once (8-aligned, committed as touched: it never moves)
 *   and set `end` to its size; keep the region from step to step.
 * - Bind it before a step runs: 0 bound, 1 refused because this thread
 *   already has a bound region (one writer per thread; the bound one stays).
 * - When the step returns, suspends or is refused, first copy out what must
 *   outlive it, then reset: the top and the interval's peak go to 0, the
 *   thread's binding is cleared if it is this region, and the reset returns
 *   the peak `top` the step reached. `hwm` keeps the highest top any step
 *   reached: bytes below it hold what an earlier step wrote.
 * - A step that finds the region full ends with a RangeError pending at the
 *   export boundary (scr_exc_pending); the host clears it, resets, and binds
 *   the next step. No unbound fallback stands in for a bound region.
 * Without a bound region every site allocates on the heap. */
#ifndef SCR_LENT_REGION_H
#define SCR_LENT_REGION_H

#include <stdint.h>

typedef struct ScrLentRegion {
  uint8_t *base;
  uint64_t top;  /* next free offset; step-local allocations bump it */
  uint64_t end;  /* bytes reserved at base */
  uint64_t peak; /* highest top of the bound interval; reset returns and clears it */
  uint64_t hwm;  /* highest top any interval reached */
} ScrLentRegion;

int32_t scr_lent_region_bind(ScrLentRegion *region);
uint64_t scr_lent_region_reset(ScrLentRegion *region);

#endif
