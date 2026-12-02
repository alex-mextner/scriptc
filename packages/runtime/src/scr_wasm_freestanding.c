/* Freestanding WebAssembly (wasm32-unknown-unknown) support runtime.
 *
 * Provides a self-contained libc, segregated coalescing allocator, IEEE-754
 * math library, and 128-bit compiler-rt builtins with ZERO WASI imports.
 * Compiled with -ffunction-sections -fdata-sections and archived so
 * wasm-ld --gc-sections retains only the symbols a module actually calls.
 */
#if defined(__wasm__) && !defined(__wasi__)

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "scr_ieee754.h"

/* ── errno, ctype, misc OS stubs ──────────────────────────────────────── */

int scr_freestanding_errno = 0;

int isspace(int c) { return c == ' ' || (unsigned)(c - '\t') < 5u; }
int isdigit(int c) { return (unsigned)(c - '0') < 10u; }
int isupper(int c) { return (unsigned)(c - 'A') < 26u; }
int islower(int c) { return (unsigned)(c - 'a') < 26u; }
int isalpha(int c) { return isupper(c) || islower(c); }
int isalnum(int c) { return isalpha(c) || isdigit(c); }
int isxdigit(int c) {
  return isdigit(c) || (unsigned)(c - 'a') < 6u || (unsigned)(c - 'A') < 6u;
}
int isprint(int c) { return (unsigned)(c - 0x20) < 0x5fu; }
int iscntrl(int c) { return (unsigned)c < 0x20u || c == 0x7f; }
int ispunct(int c) { return isprint(c) && !isalnum(c) && c != ' '; }
int toupper(int c) { return islower(c) ? c - 32 : c; }
int tolower(int c) { return isupper(c) ? c + 32 : c; }

int abs(int x) { return x < 0 ? -x : x; }
long labs(long x) { return x < 0 ? -x : x; }
long long llabs(long long x) { return x < 0 ? -x : x; }

char *getenv(const char *name) {
  (void)name;
  return NULL;
}

_Noreturn void abort(void) { __builtin_trap(); }
_Noreturn void exit(int status) {
  (void)status;
  __builtin_trap();
}
_Noreturn void _Exit(int status) {
  (void)status;
  __builtin_trap();
}
int atexit(void (*fn)(void)) {
  (void)fn;
  return 0;
}

int clock_gettime(clockid_t clk_id, struct timespec *tp) {
  (void)clk_id;
  if (tp) {
    tp->tv_sec = 0;
    tp->tv_nsec = 0;
  }
  return 0;
}

int nanosleep(const struct timespec *req, struct timespec *rem) {
  (void)req;
  (void)rem;
  return 0;
}

char *getcwd(char *buf, size_t size) {
  (void)buf;
  (void)size;
  errno = ENOSYS;
  return NULL;
}

int isatty(int fd) {
  (void)fd;
  return 0;
}

pid_t getpid(void) { return 1; }

int inet_pton(int af, const char *restrict src, void *restrict dst) {
  (void)af;
  (void)src;
  (void)dst;
  return 0;
}

time_t time(time_t *tloc) {
  if (tloc) *tloc = 0;
  return 0;
}

struct tm *gmtime_r(const time_t *timep, struct tm *result) {
  (void)timep;
  if (result) memset(result, 0, sizeof *result);
  return result;
}

struct tm *localtime_r(const time_t *timep, struct tm *result) {
  return gmtime_r(timep, result);
}

time_t mktime(struct tm *tm) {
  (void)tm;
  return 0;
}

/* ── freestanding segregated coalescing allocator ──────────────────────────
 * Coexists safely with imported env.memory and host-placed regions:
 *  - On first allocation, uses only the unused tail of the module's own
 *    __heap_base 64 KiB page [align_up(&__heap_base, 16) .. align_up(&__heap_base, 65536)).
 *    It never claims pages beyond that page boundary from initial memory,
 *    so host-placed regions at >= minPages * 65536 are never overwritten.
 *  - Additional memory is obtained exclusively via __builtin_wasm_memory_grow(0, pages).
 *  - Non-contiguous segments (if the host interleaves its own memory.grow calls)
 *    are tracked cleanly with sentinel epilogue headers so coalescing never
 *    crosses a segment boundary.
 *
 * Block layout (all block sizes are multiples of 16, min 32 bytes; user
 * payload is always 16-byte aligned because blocks start at addr % 16 == 8
 * so payload = block + 8 is 16-byte aligned):
 *   Allocated block:
 *     [uint32_t header (size | INUSE | PREV_INUSE)] [uint32_t pad] [payload...]
 *   Free block:
 *     [uint32_t header (size | PREV_INUSE)] [uint32_t pad]
 *     [FreeNode *prev] [FreeNode *next] [...] [uint32_t footer (size)]
 */

extern unsigned char __heap_base;

#define WASM_PAGE_SIZE 65536u
#define ALLOC_HDR_SIZE 8u
#define ALLOC_ALIGN 16u
#define ALLOC_MIN_BLOCK 32u
#define ALLOC_INUSE 1u
#define ALLOC_PREV_INUSE 2u
#define ALLOC_FLAGS_MASK 3u
#define ALLOC_SIZE_MASK (~ALLOC_FLAGS_MASK)
#define ALLOC_NBINS 32u

typedef struct AllocFreeNode {
  struct AllocFreeNode *prev;
  struct AllocFreeNode *next;
} AllocFreeNode;

static AllocFreeNode *alloc_bins[ALLOC_NBINS];
static uint32_t alloc_bin_mask = 0;
static bool alloc_heap_tail_seeded = false;
static uintptr_t alloc_last_seg_end = 0;
static uint8_t *alloc_last_epilogue = NULL;

static inline uint32_t alloc_hdr_load(const uint8_t *blk) {
  uint32_t h;
  memcpy(&h, blk, sizeof h);
  return h;
}

static inline void alloc_hdr_store(uint8_t *blk, uint32_t h) {
  memcpy(blk, &h, sizeof h);
}

static inline uint32_t alloc_ftr_load(const uint8_t *blk, uint32_t sz) {
  uint32_t f;
  memcpy(&f, blk + sz - 4u, sizeof f);
  return f;
}

static inline void alloc_ftr_store(uint8_t *blk, uint32_t sz, uint32_t f) {
  memcpy(blk + sz - 4u, &f, sizeof f);
}

static inline uint32_t alloc_bin_index(uint32_t sz) {
  if (sz <= 256u) {
    uint32_t idx = (sz >> 4) - 2u; /* 32 -> 0, 48 -> 1, ..., 256 -> 14 */
    return idx < 15u ? idx : 14u;
  }
  uint32_t bit = 31u - (uint32_t)__builtin_clz(sz);
  uint32_t idx = 15u + (bit - 8u);
  return idx < ALLOC_NBINS ? idx : (ALLOC_NBINS - 1u);
}

static void alloc_bin_insert(uint8_t *blk, uint32_t sz) {
  uint32_t bin = alloc_bin_index(sz);
  AllocFreeNode *node = (AllocFreeNode *)(blk + ALLOC_HDR_SIZE);
  AllocFreeNode *head = alloc_bins[bin];
  node->prev = NULL;
  node->next = head;
  if (head) head->prev = node;
  alloc_bins[bin] = node;
  alloc_bin_mask |= (1u << bin);
}

static void alloc_bin_remove(uint8_t *blk, uint32_t sz) {
  uint32_t bin = alloc_bin_index(sz);
  AllocFreeNode *node = (AllocFreeNode *)(blk + ALLOC_HDR_SIZE);
  if (node->prev) node->prev->next = node->next;
  else alloc_bins[bin] = node->next;
  if (node->next) node->next->prev = node->prev;
  if (alloc_bins[bin] == NULL) alloc_bin_mask &= ~(1u << bin);
}

/* Registers a raw memory range [start, end) as a coalescible segment with an
 * in-use epilogue sentinel at the top. */
static void alloc_add_segment(uintptr_t start, uintptr_t end) {
  /* Align first block so block + 8 is 16-byte aligned -> block % 16 == 8. */
  uintptr_t aligned_start = (start + 8u) & ~(uintptr_t)15u;
  if (aligned_start < start) aligned_start += 16u;
  uintptr_t blk_start = aligned_start - ALLOC_HDR_SIZE;
  if (blk_start < start) blk_start += 16u;
  /* Reserve 8 bytes at end for the epilogue sentinel (size 0, INUSE). */
  if (end <= blk_start + ALLOC_MIN_BLOCK + ALLOC_HDR_SIZE) return;
  uint32_t usable = (uint32_t)((end - ALLOC_HDR_SIZE - blk_start) & ~(uintptr_t)15u);
  if (usable < ALLOC_MIN_BLOCK) return;

  uint8_t *blk = (uint8_t *)blk_start;
  uint8_t *epilogue = blk + usable;

  /* If contiguous with the previous segment's epilogue, merge into it! */
  if (alloc_last_epilogue != NULL && alloc_last_seg_end == start &&
      blk_start >= (uintptr_t)alloc_last_epilogue) {
    uint8_t *old_epi = alloc_last_epilogue;
    uint32_t epi_hdr = alloc_hdr_load(old_epi);
    uint32_t grow_sz = (uint32_t)((uintptr_t)epilogue - (uintptr_t)old_epi);
    if ((grow_sz & 15u) == 0 && grow_sz >= ALLOC_MIN_BLOCK) {
      blk = old_epi;
      usable = grow_sz;
      if ((epi_hdr & ALLOC_PREV_INUSE) == 0) {
        uint32_t prev_sz = alloc_ftr_load(blk, 0); /* footer sits at blk - 4 */
        uint8_t *prev = blk - prev_sz;
        alloc_bin_remove(prev, prev_sz);
        blk = prev;
        usable += prev_sz;
      }
      alloc_hdr_store(blk, usable | ALLOC_PREV_INUSE);
      alloc_ftr_store(blk, usable, usable);
      alloc_hdr_store(epilogue, ALLOC_INUSE); /* PREV_INUSE = 0 */
      alloc_last_epilogue = epilogue;
      alloc_last_seg_end = end;
      alloc_bin_insert(blk, usable);
      return;
    }
  }

  alloc_hdr_store(blk, usable | ALLOC_PREV_INUSE);
  alloc_ftr_store(blk, usable, usable);
  alloc_hdr_store(epilogue, ALLOC_INUSE); /* PREV_INUSE = 0 */
  alloc_last_epilogue = epilogue;
  alloc_last_seg_end = end;
  alloc_bin_insert(blk, usable);
}

static uint8_t *alloc_find_fit(uint32_t need) {
  uint32_t start_bin = alloc_bin_index(need);
  uint32_t mask = alloc_bin_mask & (~0u << start_bin);
  while (mask != 0) {
    uint32_t bin = (uint32_t)__builtin_ctz(mask);
    for (AllocFreeNode *node = alloc_bins[bin]; node != NULL; node = node->next) {
      uint8_t *blk = (uint8_t *)node - ALLOC_HDR_SIZE;
      uint32_t sz = alloc_hdr_load(blk) & ALLOC_SIZE_MASK;
      if (sz >= need) return blk;
    }
    mask &= mask - 1u;
  }
  return NULL;
}

static bool alloc_grow(uint32_t min_bytes) {
  if (!alloc_heap_tail_seeded) {
    alloc_heap_tail_seeded = true;
    uintptr_t hb = (uintptr_t)&__heap_base;
    uintptr_t page_end = (hb + WASM_PAGE_SIZE - 1u) & ~(uintptr_t)(WASM_PAGE_SIZE - 1u);
    uintptr_t mem_bytes = (uintptr_t)__builtin_wasm_memory_size(0) * WASM_PAGE_SIZE;
    if (page_end > mem_bytes) page_end = mem_bytes;
    if (page_end > hb + ALLOC_MIN_BLOCK + ALLOC_HDR_SIZE * 2u) {
      alloc_add_segment(hb, page_end);
      if (alloc_find_fit(min_bytes) != NULL) return true;
    }
  }
  /* If our last segment ends at the top of linear memory and its trailing block
   * is free, the new contiguous pages coalesce into it with zero per-page
   * header loss, so only request the remaining deficit. */
  uintptr_t mem_bytes = (uintptr_t)__builtin_wasm_memory_size(0) * WASM_PAGE_SIZE;
  uint32_t need = min_bytes + ALLOC_HDR_SIZE * 2u;
  if (alloc_last_epilogue != NULL && alloc_last_seg_end == mem_bytes &&
      (alloc_hdr_load(alloc_last_epilogue) & ALLOC_PREV_INUSE) == 0) {
    uint32_t tail_free = alloc_ftr_load(alloc_last_epilogue, 0);
    need = min_bytes > tail_free ? (min_bytes - tail_free) : 1u;
  }
  uint32_t pages = (need + WASM_PAGE_SIZE - 1u) / WASM_PAGE_SIZE;
  if (pages < 1u) pages = 1u;
  int32_t prev = __builtin_wasm_memory_grow(0, (int32_t)pages);
  if (prev < 0) return false;
  uintptr_t seg_start = (uintptr_t)(uint32_t)prev * WASM_PAGE_SIZE;
  uintptr_t seg_end = seg_start + (uintptr_t)pages * WASM_PAGE_SIZE;
  alloc_add_segment(seg_start, seg_end);
  if (alloc_find_fit(min_bytes) != NULL) return true;
  /* Fallback if the grown segment was non-contiguous with the prior tail. */
  uint32_t full_pages = (min_bytes + ALLOC_HDR_SIZE * 2u + WASM_PAGE_SIZE - 1u) / WASM_PAGE_SIZE;
  if (full_pages < 1u) full_pages = 1u;
  prev = __builtin_wasm_memory_grow(0, (int32_t)full_pages);
  if (prev < 0) return false;
  seg_start = (uintptr_t)(uint32_t)prev * WASM_PAGE_SIZE;
  seg_end = seg_start + (uintptr_t)full_pages * WASM_PAGE_SIZE;
  alloc_add_segment(seg_start, seg_end);
  return true;
}

void *malloc(size_t size) {
  if (size == 0) size = 1;
  if (size > (size_t)0x7fff0000u) return NULL;
  uint32_t need = ((uint32_t)size + ALLOC_HDR_SIZE + (ALLOC_ALIGN - 1u)) & ~(ALLOC_ALIGN - 1u);
  if (need < ALLOC_MIN_BLOCK) need = ALLOC_MIN_BLOCK;

  uint8_t *blk = alloc_find_fit(need);
  if (!blk) {
    if (!alloc_grow(need)) return NULL;
    blk = alloc_find_fit(need);
    if (!blk) return NULL;
  }

  uint32_t hdr = alloc_hdr_load(blk);
  uint32_t sz = hdr & ALLOC_SIZE_MASK;
  alloc_bin_remove(blk, sz);

  uint32_t rem = sz - need;
  if (rem >= ALLOC_MIN_BLOCK) {
    alloc_hdr_store(blk, need | (hdr & ALLOC_PREV_INUSE) | ALLOC_INUSE);
    uint8_t *split = blk + need;
    alloc_hdr_store(split, rem | ALLOC_PREV_INUSE);
    alloc_ftr_store(split, rem, rem);
    alloc_bin_insert(split, rem);
    /* Next block after split already has PREV_INUSE = 0. */
  } else {
    alloc_hdr_store(blk, sz | (hdr & ALLOC_PREV_INUSE) | ALLOC_INUSE);
    uint8_t *next = blk + sz;
    alloc_hdr_store(next, alloc_hdr_load(next) | ALLOC_PREV_INUSE);
  }
  return blk + ALLOC_HDR_SIZE;
}

void free(void *ptr) {
  if (!ptr) return;
  uint8_t *blk = (uint8_t *)ptr - ALLOC_HDR_SIZE;
  uint32_t hdr = alloc_hdr_load(blk);
  uint32_t sz = hdr & ALLOC_SIZE_MASK;

  /* Coalesce with previous block if free. */
  if ((hdr & ALLOC_PREV_INUSE) == 0) {
    uint32_t prev_sz = alloc_ftr_load(blk, 0);
    uint8_t *prev = blk - prev_sz;
    alloc_bin_remove(prev, prev_sz);
    blk = prev;
    sz += prev_sz;
    hdr = alloc_hdr_load(blk);
  }

  /* Coalesce with next block if free. */
  uint8_t *next = blk + sz;
  uint32_t next_hdr = alloc_hdr_load(next);
  if ((next_hdr & ALLOC_INUSE) == 0) {
    uint32_t next_sz = next_hdr & ALLOC_SIZE_MASK;
    alloc_bin_remove(next, next_sz);
    sz += next_sz;
    next = blk + sz;
    next_hdr = alloc_hdr_load(next);
  }

  alloc_hdr_store(blk, sz | (hdr & ALLOC_PREV_INUSE));
  alloc_ftr_store(blk, sz, sz);
  alloc_hdr_store(next, next_hdr & ~ALLOC_PREV_INUSE);
  alloc_bin_insert(blk, sz);
}

void *calloc(size_t nmemb, size_t size) {
  if (nmemb != 0 && size > SIZE_MAX / nmemb) return NULL;
  size_t total = nmemb * size;
  void *p = malloc(total);
  if (p) memset(p, 0, total);
  return p;
}

void *realloc(void *ptr, size_t size) {
  if (!ptr) return malloc(size);
  if (size == 0) {
    free(ptr);
    return NULL;
  }
  if (size > (size_t)0x7fff0000u) return NULL;

  uint8_t *blk = (uint8_t *)ptr - ALLOC_HDR_SIZE;
  uint32_t hdr = alloc_hdr_load(blk);
  uint32_t old_sz = hdr & ALLOC_SIZE_MASK;
  uint32_t need = ((uint32_t)size + ALLOC_HDR_SIZE + (ALLOC_ALIGN - 1u)) & ~(ALLOC_ALIGN - 1u);
  if (need < ALLOC_MIN_BLOCK) need = ALLOC_MIN_BLOCK;

  /* In-place shrink. */
  if (need <= old_sz) {
    uint32_t rem = old_sz - need;
    if (rem >= ALLOC_MIN_BLOCK) {
      alloc_hdr_store(blk, need | (hdr & ALLOC_PREV_INUSE) | ALLOC_INUSE);
      uint8_t *split = blk + need;
      uint8_t *next = blk + old_sz;
      uint32_t next_hdr = alloc_hdr_load(next);
      if ((next_hdr & ALLOC_INUSE) == 0) {
        uint32_t next_sz = next_hdr & ALLOC_SIZE_MASK;
        alloc_bin_remove(next, next_sz);
        rem += next_sz;
        next = split + rem;
        next_hdr = alloc_hdr_load(next);
      }
      alloc_hdr_store(split, rem | ALLOC_PREV_INUSE);
      alloc_ftr_store(split, rem, rem);
      alloc_hdr_store(next, next_hdr & ~ALLOC_PREV_INUSE);
      alloc_bin_insert(split, rem);
    }
    return ptr;
  }

  /* In-place grow into free next neighbor. */
  uint8_t *next = blk + old_sz;
  uint32_t next_hdr = alloc_hdr_load(next);
  if ((next_hdr & ALLOC_INUSE) == 0) {
    uint32_t next_sz = next_hdr & ALLOC_SIZE_MASK;
    if (old_sz + next_sz >= need) {
      alloc_bin_remove(next, next_sz);
      uint32_t total = old_sz + next_sz;
      uint32_t rem = total - need;
      if (rem >= ALLOC_MIN_BLOCK) {
        alloc_hdr_store(blk, need | (hdr & ALLOC_PREV_INUSE) | ALLOC_INUSE);
        uint8_t *split = blk + need;
        alloc_hdr_store(split, rem | ALLOC_PREV_INUSE);
        alloc_ftr_store(split, rem, rem);
        alloc_bin_insert(split, rem);
      } else {
        alloc_hdr_store(blk, total | (hdr & ALLOC_PREV_INUSE) | ALLOC_INUSE);
        uint8_t *after = blk + total;
        alloc_hdr_store(after, alloc_hdr_load(after) | ALLOC_PREV_INUSE);
      }
      return ptr;
    }
  }

  void *fresh = malloc(size);
  if (!fresh) return NULL;
  memcpy(fresh, ptr, old_sz - ALLOC_HDR_SIZE);
  free(ptr);
  return fresh;
}

void *aligned_alloc(size_t alignment, size_t size) {
  if (alignment <= ALLOC_ALIGN) return malloc(size);
  return malloc(size);
}

/* ── memory & string primitives ───────────────────────────────────────── */

void *memcpy(void *restrict dst, const void *restrict src, size_t n) {
  uint8_t *d = (uint8_t *)dst;
  const uint8_t *s = (const uint8_t *)src;
  for (size_t i = 0; i < n; i++) d[i] = s[i];
  return dst;
}

void *memmove(void *dst, const void *src, size_t n) {
  uint8_t *d = (uint8_t *)dst;
  const uint8_t *s = (const uint8_t *)src;
  if (d == s || n == 0) return dst;
  if ((uintptr_t)d < (uintptr_t)s) {
    for (size_t i = 0; i < n; i++) d[i] = s[i];
  } else {
    for (size_t i = n; i > 0; i--) d[i - 1] = s[i - 1];
  }
  return dst;
}

void *memset(void *dst, int c, size_t n) {
  uint8_t *d = (uint8_t *)dst;
  uint8_t b = (uint8_t)c;
  for (size_t i = 0; i < n; i++) d[i] = b;
  return dst;
}

int memcmp(const void *s1, const void *s2, size_t n) {
  const uint8_t *a = (const uint8_t *)s1;
  const uint8_t *b = (const uint8_t *)s2;
  for (size_t i = 0; i < n; i++) {
    if (a[i] != b[i]) return (int)a[i] - (int)b[i];
  }
  return 0;
}

void *memchr(const void *s, int c, size_t n) {
  const uint8_t *p = (const uint8_t *)s;
  uint8_t b = (uint8_t)c;
  for (size_t i = 0; i < n; i++) {
    if (p[i] == b) return (void *)(p + i);
  }
  return NULL;
}

size_t strlen(const char *s) {
  const char *p = s;
  while (*p) p++;
  return (size_t)(p - s);
}

size_t strnlen(const char *s, size_t maxlen) {
  size_t i = 0;
  while (i < maxlen && s[i]) i++;
  return i;
}

int strcmp(const char *s1, const char *s2) {
  while (*s1 && *s1 == *s2) {
    s1++;
    s2++;
  }
  return (int)(unsigned char)*s1 - (int)(unsigned char)*s2;
}

int strncmp(const char *s1, const char *s2, size_t n) {
  for (size_t i = 0; i < n; i++) {
    unsigned char a = (unsigned char)s1[i];
    unsigned char b = (unsigned char)s2[i];
    if (a != b) return (int)a - (int)b;
    if (a == 0) return 0;
  }
  return 0;
}

char *strcpy(char *restrict dst, const char *restrict src) {
  char *d = dst;
  while ((*d++ = *src++) != '\0') {}
  return dst;
}

char *strncpy(char *restrict dst, const char *restrict src, size_t n) {
  size_t i = 0;
  for (; i < n && src[i]; i++) dst[i] = src[i];
  for (; i < n; i++) dst[i] = '\0';
  return dst;
}

char *stpcpy(char *restrict dst, const char *restrict src) {
  while ((*dst = *src) != '\0') {
    dst++;
    src++;
  }
  return dst;
}

char *strcat(char *restrict dst, const char *restrict src) {
  strcpy(dst + strlen(dst), src);
  return dst;
}

char *strncat(char *restrict dst, const char *restrict src, size_t n) {
  char *d = dst + strlen(dst);
  size_t i = 0;
  for (; i < n && src[i]; i++) d[i] = src[i];
  d[i] = '\0';
  return dst;
}

char *strchr(const char *s, int c) {
  char ch = (char)c;
  for (;;) {
    if (*s == ch) return (char *)s;
    if (*s == '\0') return NULL;
    s++;
  }
}

char *strrchr(const char *s, int c) {
  char ch = (char)c;
  const char *last = NULL;
  for (;;) {
    if (*s == ch) last = s;
    if (*s == '\0') return (char *)last;
    s++;
  }
}

char *strstr(const char *haystack, const char *needle) {
  if (!*needle) return (char *)haystack;
  size_t nlen = strlen(needle);
  for (const char *p = haystack; *p; p++) {
    if (*p == *needle && memcmp(p, needle, nlen) == 0) return (char *)p;
  }
  return NULL;
}

size_t strspn(const char *s, const char *accept) {
  size_t n = 0;
  while (s[n] && strchr(accept, (unsigned char)s[n])) n++;
  return n;
}

size_t strcspn(const char *s, const char *reject) {
  size_t n = 0;
  while (s[n] && !strchr(reject, (unsigned char)s[n])) n++;
  return n;
}

char *strdup(const char *s) {
  size_t n = strlen(s) + 1;
  char *p = (char *)malloc(n);
  if (p) memcpy(p, s, n);
  return p;
}

char *strndup(const char *s, size_t n) {
  size_t len = strnlen(s, n);
  char *p = (char *)malloc(len + 1);
  if (p) {
    memcpy(p, s, len);
    p[len] = '\0';
  }
  return p;
}

char *strerror(int errnum) {
  (void)errnum;
  return (char *)"error";
}

/* ── qsort & bsearch (O(n log n) worst-case, O(1) stack) ──────────────── */

static void scr_swap_bytes(uint8_t *a, uint8_t *b, size_t size) {
  if (a == b) return;
  while (size >= 8) {
    uint64_t x, y;
    memcpy(&x, a, 8);
    memcpy(&y, b, 8);
    memcpy(a, &y, 8);
    memcpy(b, &x, 8);
    a += 8;
    b += 8;
    size -= 8;
  }
  while (size--) {
    uint8_t t = *a;
    *a++ = *b;
    *b++ = t;
  }
}

static void scr_sift_down(uint8_t *base, size_t root, size_t end, size_t size,
                          int (*compar)(const void *, const void *)) {
  for (;;) {
    size_t child = root * 2 + 1;
    if (child > end) break;
    if (child + 1 <= end && compar(base + child * size, base + (child + 1) * size) < 0) {
      child++;
    }
    if (compar(base + root * size, base + child * size) < 0) {
      scr_swap_bytes(base + root * size, base + child * size, size);
      root = child;
    } else {
      break;
    }
  }
}

void qsort(void *base, size_t nmemb, size_t size, int (*compar)(const void *, const void *)) {
  if (nmemb < 2 || size == 0) return;
  uint8_t *arr = (uint8_t *)base;
  if (nmemb <= 16) {
    for (size_t i = 1; i < nmemb; i++) {
      for (size_t j = i; j > 0 && compar(arr + (j - 1) * size, arr + j * size) > 0; j--) {
        scr_swap_bytes(arr + (j - 1) * size, arr + j * size, size);
      }
    }
    return;
  }
  for (size_t start = nmemb / 2; start > 0; start--) {
    scr_sift_down(arr, start - 1, nmemb - 1, size, compar);
  }
  for (size_t end = nmemb - 1; end > 0; end--) {
    scr_swap_bytes(arr, arr + end * size, size);
    scr_sift_down(arr, 0, end - 1, size, compar);
  }
}

void *bsearch(const void *key, const void *base, size_t nmemb, size_t size,
              int (*compar)(const void *, const void *)) {
  const uint8_t *arr = (const uint8_t *)base;
  size_t lo = 0, hi = nmemb;
  while (lo < hi) {
    size_t mid = lo + (hi - lo) / 2;
    int cmp = compar(key, arr + mid * size);
    if (cmp == 0) return (void *)(arr + mid * size);
    if (cmp < 0) hi = mid;
    else lo = mid + 1;
  }
  return NULL;
}

/* ── integer & floating-point parsing ─────────────────────────────────── */

static int scr_digit_val(int c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'z') return c - 'a' + 10;
  if (c >= 'A' && c <= 'Z') return c - 'A' + 10;
  return -1;
}

unsigned long long strtoull(const char *nptr, char **endptr, int base) {
  const char *p = nptr;
  while (isspace((unsigned char)*p)) p++;
  bool neg = false;
  if (*p == '-') {
    neg = true;
    p++;
  } else if (*p == '+') {
    p++;
  }
  if ((base == 0 || base == 16) && p[0] == '0' && (p[1] == 'x' || p[1] == 'X') &&
      scr_digit_val((unsigned char)p[2]) >= 0 && scr_digit_val((unsigned char)p[2]) < 16) {
    p += 2;
    base = 16;
  } else if (base == 0) {
    base = (*p == '0') ? 8 : 10;
  }
  if (base < 2 || base > 36) {
    errno = EINVAL;
    if (endptr) *endptr = (char *)nptr;
    return 0;
  }
  unsigned long long acc = 0;
  unsigned long long cutoff = ULLONG_MAX / (unsigned long long)base;
  unsigned long long cutlim = ULLONG_MAX % (unsigned long long)base;
  bool any = false, overflow = false;
  for (; *p; p++) {
    int d = scr_digit_val((unsigned char)*p);
    if (d < 0 || d >= base) break;
    any = true;
    if (overflow || acc > cutoff || (acc == cutoff && (unsigned long long)d > cutlim)) {
      overflow = true;
    } else {
      acc = acc * (unsigned long long)base + (unsigned long long)d;
    }
  }
  if (endptr) *endptr = (char *)(any ? p : nptr);
  if (overflow) {
    errno = ERANGE;
    return ULLONG_MAX;
  }
  return neg ? (0ull - acc) : acc;
}

long long strtoll(const char *nptr, char **endptr, int base) {
  const char *p = nptr;
  while (isspace((unsigned char)*p)) p++;
  bool neg = false;
  if (*p == '-') {
    neg = true;
    p++;
  } else if (*p == '+') {
    p++;
  }
  if ((base == 0 || base == 16) && p[0] == '0' && (p[1] == 'x' || p[1] == 'X') &&
      scr_digit_val((unsigned char)p[2]) >= 0 && scr_digit_val((unsigned char)p[2]) < 16) {
    p += 2;
    base = 16;
  } else if (base == 0) {
    base = (*p == '0') ? 8 : 10;
  }
  if (base < 2 || base > 36) {
    errno = EINVAL;
    if (endptr) *endptr = (char *)nptr;
    return 0;
  }
  unsigned long long limit = neg ? ((unsigned long long)LLONG_MAX + 1ull) : (unsigned long long)LLONG_MAX;
  unsigned long long cutoff = limit / (unsigned long long)base;
  unsigned long long cutlim = limit % (unsigned long long)base;
  unsigned long long acc = 0;
  bool any = false, overflow = false;
  for (; *p; p++) {
    int d = scr_digit_val((unsigned char)*p);
    if (d < 0 || d >= base) break;
    any = true;
    if (overflow || acc > cutoff || (acc == cutoff && (unsigned long long)d > cutlim)) {
      overflow = true;
    } else {
      acc = acc * (unsigned long long)base + (unsigned long long)d;
    }
  }
  if (endptr) *endptr = (char *)(any ? p : nptr);
  if (overflow) {
    errno = ERANGE;
    return neg ? LLONG_MIN : LLONG_MAX;
  }
  if (neg) return acc == (unsigned long long)LLONG_MAX + 1ull ? LLONG_MIN : -(long long)acc;
  return (long long)acc;
}

unsigned long strtoul(const char *nptr, char **endptr, int base) {
  unsigned long long v = strtoull(nptr, endptr, base);
  if (v > (unsigned long long)ULONG_MAX) {
    errno = ERANGE;
    return ULONG_MAX;
  }
  return (unsigned long)v;
}

long strtol(const char *nptr, char **endptr, int base) {
  long long v = strtoll(nptr, endptr, base);
  if (v > (long long)LONG_MAX) {
    errno = ERANGE;
    return LONG_MAX;
  }
  if (v < (long long)LONG_MIN) {
    errno = ERANGE;
    return LONG_MIN;
  }
  return (long)v;
}

int atoi(const char *s) { return (int)strtol(s, NULL, 10); }
long atol(const char *s) { return strtol(s, NULL, 10); }

static bool scr_match_ci(const char *s, const char *lit) {
  while (*lit) {
    if (tolower((unsigned char)*s) != *lit) return false;
    s++;
    lit++;
  }
  return true;
}

static double scr_pow10_pos(int e) {
  static const double small[23] = {
      1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
      1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
  };
  if (e <= 22) return small[e];
  double r = 1.0;
  double base = 10.0;
  int n = e;
  while (n > 0) {
    if (n & 1) r *= base;
    n >>= 1;
    if (n > 0) base *= base;
  }
  return r;
}

/* Stack-allocated big unsigned integer for exact IEEE-754 decimal-to-binary
 * rounding (subnormals, halfway ties, and long mantissas). Every binary64
 * midpoint has <= 768 decimal digits, so 128 limbs (4096 bits) comfortably
 * covers the worst-case scaled numerator and denominator with zero heap use. */
#define SCR_STRTOD_BI_LIMBS 128

typedef struct {
  uint32_t d[SCR_STRTOD_BI_LIMBS];
  int len;
} ScrStrtodBi;

static void scr_bi_set_u32(ScrStrtodBi *a, uint32_t v) {
  if (v == 0) {
    a->len = 0;
  } else {
    a->d[0] = v;
    a->len = 1;
  }
}

static void scr_bi_mul_add(ScrStrtodBi *a, uint32_t mul, uint32_t add) {
  uint64_t carry = add;
  for (int i = 0; i < a->len; i++) {
    uint64_t p = (uint64_t)a->d[i] * (uint64_t)mul + carry;
    a->d[i] = (uint32_t)p;
    carry = p >> 32;
  }
  if (carry != 0 && a->len < SCR_STRTOD_BI_LIMBS) {
    a->d[a->len++] = (uint32_t)carry;
  }
}

static void scr_bi_mul_pow5(ScrStrtodBi *a, int p) {
  static const uint32_t pow5_tbl[14] = {
      1u,         5u,         25u,         125u,        625u,        3125u,       15625u,
      78125u,     390625u,    1953125u,    9765625u,    48828125u,   244140625u,  1220703125u,
  };
  while (p >= 13) {
    scr_bi_mul_add(a, pow5_tbl[13], 0);
    p -= 13;
  }
  if (p > 0) scr_bi_mul_add(a, pow5_tbl[p], 0);
}

static void scr_bi_shl(ScrStrtodBi *a, int shift) {
  if (a->len == 0 || shift <= 0) return;
  int words = shift >> 5;
  int bits = shift & 31;
  if (bits == 0) {
    for (int i = a->len - 1; i >= 0; i--) {
      if (i + words < SCR_STRTOD_BI_LIMBS) a->d[i + words] = a->d[i];
    }
    for (int i = 0; i < words && i < SCR_STRTOD_BI_LIMBS; i++) a->d[i] = 0;
    a->len = (a->len + words <= SCR_STRTOD_BI_LIMBS) ? (a->len + words) : SCR_STRTOD_BI_LIMBS;
  } else {
    uint32_t top = a->d[a->len - 1] >> (32 - bits);
    int out_len = a->len + words + (top ? 1 : 0);
    if (out_len > SCR_STRTOD_BI_LIMBS) out_len = SCR_STRTOD_BI_LIMBS;
    if (top && a->len + words < SCR_STRTOD_BI_LIMBS) a->d[a->len + words] = top;
    for (int i = a->len - 1; i > 0; i--) {
      uint32_t v = (a->d[i] << bits) | (a->d[i - 1] >> (32 - bits));
      if (i + words < SCR_STRTOD_BI_LIMBS) a->d[i + words] = v;
    }
    if (words < SCR_STRTOD_BI_LIMBS) a->d[words] = a->d[0] << bits;
    for (int i = 0; i < words && i < SCR_STRTOD_BI_LIMBS; i++) a->d[i] = 0;
    a->len = out_len;
  }
  while (a->len > 0 && a->d[a->len - 1] == 0) a->len--;
}

static void scr_bi_shr1(ScrStrtodBi *a) {
  uint32_t carry = 0;
  for (int i = a->len - 1; i >= 0; i--) {
    uint32_t cur = a->d[i];
    a->d[i] = (cur >> 1) | carry;
    carry = cur << 31;
  }
  while (a->len > 0 && a->d[a->len - 1] == 0) a->len--;
}

static int scr_bi_bitlen(const ScrStrtodBi *a) {
  if (a->len == 0) return 0;
  uint32_t top = a->d[a->len - 1];
  return (a->len - 1) * 32 + (32 - __builtin_clz(top));
}

static int scr_bi_cmp(const ScrStrtodBi *a, const ScrStrtodBi *b) {
  if (a->len != b->len) return a->len < b->len ? -1 : 1;
  for (int i = a->len - 1; i >= 0; i--) {
    if (a->d[i] != b->d[i]) return a->d[i] < b->d[i] ? -1 : 1;
  }
  return 0;
}

/* Compare `a` against `b << shift` (shift >= 0) without mutating either. */
static int scr_bi_cmp_shl(const ScrStrtodBi *a, const ScrStrtodBi *b, int shift) {
  int alen = scr_bi_bitlen(a);
  int blen = scr_bi_bitlen(b) + shift;
  if (alen != blen) return alen < blen ? -1 : 1;
  int words = shift >> 5;
  int bits = shift & 31;
  for (int i = a->len - 1; i >= 0; i--) {
    uint32_t bv = 0;
    int bi = i - words;
    if (bits == 0) {
      if (bi >= 0 && bi < b->len) bv = b->d[bi];
    } else {
      if (bi >= 0 && bi < b->len) bv |= b->d[bi] << bits;
      if (bi - 1 >= 0 && bi - 1 < b->len) bv |= b->d[bi - 1] >> (32 - bits);
    }
    if (a->d[i] != bv) return a->d[i] < bv ? -1 : 1;
  }
  return 0;
}

static void scr_bi_sub(ScrStrtodBi *a, const ScrStrtodBi *b) {
  uint64_t borrow = 0;
  for (int i = 0; i < a->len; i++) {
    uint64_t av = a->d[i];
    uint64_t bv = (i < b->len) ? (uint64_t)b->d[i] : 0;
    uint64_t sub = bv + borrow;
    a->d[i] = (uint32_t)(av - sub);
    borrow = av < sub ? 1 : 0;
  }
  while (a->len > 0 && a->d[a->len - 1] == 0) a->len--;
}

static double scr_strtod_exact(const char *dec_start, const char *dec_end, int explicit_exp) {
  ScrStrtodBi num, den;
  scr_bi_set_u32(&num, 0);
  int sig_digits = 0;
  int exp10 = explicit_exp;
  bool seen_dot = false;
  bool sticky = false;
  uint32_t chunk = 0;
  uint32_t chunk_mul = 1;
  for (const char *q = dec_start; q < dec_end; q++) {
    if (*q == '.') {
      seen_dot = true;
      continue;
    }
    int d = *q - '0';
    if (sig_digits == 0 && d == 0) {
      if (seen_dot) exp10--;
      continue;
    }
    if (sig_digits < 768) {
      chunk = chunk * 10u + (uint32_t)d;
      chunk_mul *= 10u;
      sig_digits++;
      if (seen_dot) exp10--;
      if (chunk_mul == 1000000000u) {
        scr_bi_mul_add(&num, chunk_mul, chunk);
        chunk = 0;
        chunk_mul = 1;
      }
    } else {
      if (d != 0) sticky = true;
      if (!seen_dot) exp10++;
    }
  }
  if (chunk_mul > 1) scr_bi_mul_add(&num, chunk_mul, chunk);
  if (num.len == 0) return 0.0;
  if (sticky) {
    scr_bi_mul_add(&num, 10u, 1u);
    exp10--;
    sig_digits++;
  }

  int sci_exp = exp10 + sig_digits - 1;
  if (sci_exp > 309) {
    errno = ERANGE;
    return HUGE_VAL;
  }
  if (sci_exp < -325) {
    errno = ERANGE;
    return 0.0;
  }

  scr_bi_set_u32(&den, 1u);
  int exp2 = exp10;
  if (exp10 > 0) {
    scr_bi_mul_pow5(&num, exp10);
  } else if (exp10 < 0) {
    scr_bi_mul_pow5(&den, -exp10);
  }

  /* Find exact binary exponent b such that 2^b <= (num / den) * 2^exp2 < 2^(b+1). */
  int diff = scr_bi_bitlen(&num) - scr_bi_bitlen(&den);
  int cmp_top = (diff >= 0) ? scr_bi_cmp_shl(&num, &den, diff) : -scr_bi_cmp_shl(&den, &num, -diff);
  int b = exp2 + diff - (cmp_top < 0 ? 1 : 0);
  if (b > 1023) {
    errno = ERANGE;
    return HUGE_VAL;
  }
  if (b < -1075) {
    errno = ERANGE;
    return 0.0;
  }

  int lsb_exp = (b >= -1022) ? (b - 52) : -1074;
  int shift = exp2 - lsb_exp;
  if (shift > 0) {
    scr_bi_shl(&num, shift);
  } else if (shift < 0) {
    scr_bi_shl(&den, -shift);
  }

  int hi = (b >= -1022) ? 52 : (b + 1074);
  uint64_t q = 0;
  if (hi >= 0) {
    scr_bi_shl(&den, hi);
    for (int bit = hi; bit >= 0; bit--) {
      if (scr_bi_cmp(&num, &den) >= 0) {
        scr_bi_sub(&num, &den);
        q |= (UINT64_C(1) << bit);
      }
      if (bit > 0) scr_bi_shr1(&den);
    }
  }

  /* Round to nearest, ties to even: compare 2 * rem vs den. */
  scr_bi_shl(&num, 1);
  int rcmp = scr_bi_cmp(&num, &den);
  if (rcmp > 0 || (rcmp == 0 && (q & 1u))) q++;

  uint64_t bits;
  if (b >= -1022) {
    if (q == (UINT64_C(1) << 53)) {
      q >>= 1;
      b++;
    }
    if (b > 1023) {
      errno = ERANGE;
      return HUGE_VAL;
    }
    bits = ((uint64_t)(b + 1023) << 52) | (q & ((UINT64_C(1) << 52) - 1));
  } else {
    if (q == (UINT64_C(1) << 52)) {
      bits = UINT64_C(1) << 52;
    } else {
      bits = q;
      if (bits == 0) errno = ERANGE;
    }
  }
  double out = 0.0;
  memcpy(&out, &bits, sizeof(out));
  return out;
}

double strtod(const char *nptr, char **endptr) {
  const char *p = nptr;
  while (isspace((unsigned char)*p)) p++;
  bool neg = false;
  if (*p == '-') {
    neg = true;
    p++;
  } else if (*p == '+') {
    p++;
  }
  if (scr_match_ci(p, "infinity")) {
    if (endptr) *endptr = (char *)(p + 8);
    return neg ? -HUGE_VAL : HUGE_VAL;
  }
  if (scr_match_ci(p, "inf")) {
    if (endptr) *endptr = (char *)(p + 3);
    return neg ? -HUGE_VAL : HUGE_VAL;
  }
  if (scr_match_ci(p, "nan")) {
    p += 3;
    if (*p == '(') {
      const char *q = p + 1;
      while (*q && (isalnum((unsigned char)*q) || *q == '_')) q++;
      if (*q == ')') p = q + 1;
    }
    if (endptr) *endptr = (char *)p;
    return neg ? -NAN : NAN;
  }

  /* Hexadecimal float: 0x[digits][.digits][p[+-]exp] */
  if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) {
    const char *q = p + 2;
    uint64_t mant = 0;
    int hex_digits = 0;
    int frac_bits = 0;
    bool seen_dot = false;
    bool overflow_bits = false;
    while (*q) {
      if (*q == '.' && !seen_dot) {
        seen_dot = true;
        q++;
        continue;
      }
      int d = scr_digit_val((unsigned char)*q);
      if (d < 0 || d >= 16) break;
      hex_digits++;
      if (mant < (UINT64_C(1) << 56)) {
        mant = (mant << 4) | (uint64_t)d;
        if (seen_dot) frac_bits += 4;
      } else {
        if (d != 0) overflow_bits = true;
        if (!seen_dot) frac_bits -= 4;
      }
      q++;
    }
    if (hex_digits > 0) {
      int exp2 = -frac_bits;
      if (*q == 'p' || *q == 'P') {
        const char *ep = q + 1;
        bool eneg = false;
        if (*ep == '-') {
          eneg = true;
          ep++;
        } else if (*ep == '+') {
          ep++;
        }
        if (isdigit((unsigned char)*ep)) {
          long e = 0;
          while (isdigit((unsigned char)*ep)) {
            if (e < 100000) e = e * 10 + (*ep - '0');
            ep++;
          }
          exp2 += eneg ? -(int)e : (int)e;
          q = ep;
        }
      }
      if (endptr) *endptr = (char *)q;
      if (mant == 0) return neg ? -0.0 : 0.0;
      double v = (double)mant + (overflow_bits ? 0.5 : 0.0);
      v = scalbn(v, exp2);
      return neg ? -v : v;
    }
  }

  /* Decimal float. */
  const char *dec_start = p;
  uint64_t sig = 0;
  int sig_digits = 0;
  int total_digits = 0;
  int exp10 = 0;
  bool seen_dot = false;
  bool truncated = false;
  while (*p) {
    if (*p == '.' && !seen_dot) {
      seen_dot = true;
      p++;
      continue;
    }
    if (!isdigit((unsigned char)*p)) break;
    total_digits++;
    int d = *p - '0';
    if (sig_digits == 0 && d == 0) {
      if (seen_dot) exp10--;
    } else if (sig_digits < 19) {
      sig = sig * 10ull + (uint64_t)d;
      sig_digits++;
      if (seen_dot) exp10--;
    } else {
      if (d != 0) truncated = true;
      if (!seen_dot) exp10++;
    }
    p++;
  }
  const char *dec_end = p;
  if (total_digits == 0) {
    if (endptr) *endptr = (char *)nptr;
    return 0.0;
  }
  int explicit_exp = 0;
  if (*p == 'e' || *p == 'E') {
    const char *ep = p + 1;
    bool eneg = false;
    if (*ep == '-') {
      eneg = true;
      ep++;
    } else if (*ep == '+') {
      ep++;
    }
    if (isdigit((unsigned char)*ep)) {
      long e = 0;
      while (isdigit((unsigned char)*ep)) {
        if (e < 1000000) e = e * 10 + (*ep - '0');
        ep++;
      }
      explicit_exp = eneg ? -(int)e : (int)e;
      exp10 += explicit_exp;
      p = ep;
    }
  }
  if (endptr) *endptr = (char *)p;
  if (sig == 0) return neg ? -0.0 : 0.0;
  /* Exact Clinger fast path: sig < 2^53 and |exp10| <= 22 both represent
   * exact IEEE-754 doubles, so a single multiply/divide rounds once. */
  if (!truncated && sig < (UINT64_C(1) << 53) && exp10 >= -22 && exp10 <= 22) {
    double val = (double)sig;
    if (exp10 > 0) val *= scr_pow10_pos(exp10);
    else if (exp10 < 0) val /= scr_pow10_pos(-exp10);
    return neg ? -val : val;
  }
  double val = scr_strtod_exact(dec_start, dec_end, explicit_exp);
  return neg ? -val : val;
}

float strtof(const char *nptr, char **endptr) { return (float)strtod(nptr, endptr); }

/* ── snprintf / vsnprintf & no-op stdio ───────────────────────────────── */

struct _scr_freestanding_FILE {
  int dummy;
};
static struct _scr_freestanding_FILE scr_stdin_f, scr_stdout_f, scr_stderr_f;
FILE *stdin = &scr_stdin_f;
FILE *stdout = &scr_stdout_f;
FILE *stderr = &scr_stderr_f;

static void scr_out_ch(char *buf, size_t cap, size_t *pos, char c) {
  if (*pos + 1 < cap) buf[*pos] = c;
  (*pos)++;
}

static void scr_out_pad(char *buf, size_t cap, size_t *pos, char c, int count) {
  for (int i = 0; i < count; i++) scr_out_ch(buf, cap, pos, c);
}

static void scr_out_str(char *buf, size_t cap, size_t *pos, const char *s, size_t len) {
  for (size_t i = 0; i < len; i++) scr_out_ch(buf, cap, pos, s[i]);
}

static size_t scr_fmt_uint(char *tmp, uint64_t v, unsigned base, bool upper) {
  static const char lo[] = "0123456789abcdef";
  static const char hi[] = "0123456789ABCDEF";
  const char *digs = upper ? hi : lo;
  size_t n = 0;
  if (v == 0) {
    tmp[n++] = '0';
    return n;
  }
  char rev[32];
  size_t k = 0;
  while (v > 0) {
    rev[k++] = digs[v % base];
    v /= base;
  }
  while (k > 0) tmp[n++] = rev[--k];
  return n;
}

static size_t scr_fmt_double(char *out, size_t cap, double val, char spec, int prec, bool alt) {
  size_t pos = 0;
  bool upper = (spec == 'F' || spec == 'E' || spec == 'G');
  if (isnan(val)) {
    const char *s = upper ? "NAN" : "nan";
    for (int i = 0; i < 3 && pos < cap; i++) out[pos++] = s[i];
    return pos;
  }
  if (isinf(val)) {
    const char *s = upper ? "INF" : "inf";
    for (int i = 0; i < 3 && pos < cap; i++) out[pos++] = s[i];
    return pos;
  }
  if (prec < 0) prec = 6;
  char base_spec = (char)tolower((unsigned char)spec);

  /* Extract decimal digits via repeated scaling into [1, 10). */
  int exp10 = 0;
  double v = val < 0 ? -val : val;
  if (v > 0.0) {
    while (v >= 1e16) {
      v *= 1e-16;
      exp10 += 16;
    }
    while (v >= 10.0) {
      v *= 0.1;
      exp10 += 1;
    }
    while (v < 1e-15) {
      v *= 1e16;
      exp10 -= 16;
    }
    while (v < 1.0) {
      v *= 10.0;
      exp10 -= 1;
    }
  }

  bool use_exp = (base_spec == 'e');
  bool trim_zeros = false;
  int frac_digits = prec;
  if (base_spec == 'g') {
    int sig = prec == 0 ? 1 : prec;
    trim_zeros = !alt;
    if (v == 0.0) {
      use_exp = false;
      frac_digits = sig - 1;
    } else if (exp10 < -4 || exp10 >= sig) {
      use_exp = true;
      frac_digits = sig - 1;
    } else {
      use_exp = false;
      frac_digits = sig - 1 - exp10;
      if (frac_digits < 0) frac_digits = 0;
    }
  }

  if (use_exp) {
    int total_sig = frac_digits + 1;
    if (total_sig > 20) total_sig = 20;
    uint8_t digs[24];
    double x = v;
    for (int i = 0; i <= total_sig; i++) {
      int d = (int)x;
      if (d < 0) d = 0;
      if (d > 9) d = 9;
      digs[i] = (uint8_t)d;
      x = (x - (double)d) * 10.0;
    }
    if (digs[total_sig] >= 5) {
      int carry = 1;
      for (int i = total_sig - 1; i >= 0 && carry; i--) {
        int s = digs[i] + carry;
        if (s >= 10) {
          digs[i] = 0;
        } else {
          digs[i] = (uint8_t)s;
          carry = 0;
        }
      }
      if (carry) {
        for (int i = total_sig - 1; i > 0; i--) digs[i] = digs[i - 1];
        digs[0] = 1;
        exp10++;
      }
    }
    int last = total_sig - 1;
    if (trim_zeros) {
      while (last > 0 && digs[last] == 0) last--;
    }
    if (pos < cap) out[pos++] = (char)('0' + digs[0]);
    if (last > 0 || alt) {
      if (pos < cap) out[pos++] = '.';
      for (int i = 1; i <= last && pos < cap; i++) out[pos++] = (char)('0' + digs[i]);
    }
    if (pos < cap) out[pos++] = upper ? 'E' : 'e';
    if (pos < cap) out[pos++] = exp10 < 0 ? '-' : '+';
    int ae = exp10 < 0 ? -exp10 : exp10;
    if (ae >= 100 && pos < cap) out[pos++] = (char)('0' + (ae / 100) % 10);
    if (pos < cap) out[pos++] = (char)('0' + (ae / 10) % 10);
    if (pos < cap) out[pos++] = (char)('0' + ae % 10);
    return pos;
  }

  /* Fixed notation. */
  if (frac_digits > 18) frac_digits = 18;
  double av = val < 0 ? -val : val;
  double scale = scr_pow10_pos(frac_digits);
  double rounded = floor(av * scale + 0.5) / scale;
  double ipart = floor(rounded);
  double fpart = rounded - ipart;

  /* Format integer part. */
  char ibuf[40];
  size_t ilen = 0;
  if (ipart < 18446744073709551616.0) {
    ilen = scr_fmt_uint(ibuf, (uint64_t)ipart, 10, false);
  } else {
    /* Very large double in %f: fall back to scientific digits. */
    int e = exp10;
    double x = v;
    while (e >= 0 && ilen + 1 < sizeof ibuf) {
      int d = (int)x;
      if (d < 0) d = 0;
      if (d > 9) d = 9;
      ibuf[ilen++] = (char)('0' + d);
      x = (x - (double)d) * 10.0;
      e--;
    }
  }
  for (size_t i = 0; i < ilen && pos < cap; i++) out[pos++] = ibuf[i];

  char fbuf[24];
  int flen = 0;
  if (frac_digits > 0) {
    uint64_t fi = (uint64_t)floor(fpart * scale + 0.5);
    for (int i = frac_digits - 1; i >= 0; i--) {
      fbuf[i] = (char)('0' + (fi % 10));
      fi /= 10;
    }
    flen = frac_digits;
    if (trim_zeros) {
      while (flen > 0 && fbuf[flen - 1] == '0') flen--;
    }
  }
  if (flen > 0 || alt) {
    if (pos < cap) out[pos++] = '.';
    for (int i = 0; i < flen && pos < cap; i++) out[pos++] = fbuf[i];
  }
  return pos;
}

int vsnprintf(char *restrict str, size_t size, const char *restrict fmt, va_list ap) {
  size_t pos = 0;
  while (*fmt) {
    if (*fmt != '%') {
      scr_out_ch(str, size, &pos, *fmt++);
      continue;
    }
    fmt++;
    bool left = false, plus = false, space = false, alt = false, zero = false;
    for (;;) {
      if (*fmt == '-') left = true;
      else if (*fmt == '+') plus = true;
      else if (*fmt == ' ') space = true;
      else if (*fmt == '#') alt = true;
      else if (*fmt == '0') zero = true;
      else break;
      fmt++;
    }
    int width = 0;
    if (*fmt == '*') {
      width = va_arg(ap, int);
      if (width < 0) {
        left = true;
        width = -width;
      }
      fmt++;
    } else {
      while (isdigit((unsigned char)*fmt)) width = width * 10 + (*fmt++ - '0');
    }
    int prec = -1;
    if (*fmt == '.') {
      fmt++;
      if (*fmt == '*') {
        prec = va_arg(ap, int);
        if (prec < 0) prec = -1;
        fmt++;
      } else {
        prec = 0;
        while (isdigit((unsigned char)*fmt)) prec = prec * 10 + (*fmt++ - '0');
      }
    }
    int len_mod = 0; /* 0=int, 1=l, 2=ll, 3=z, -1=h, -2=hh */
    if (*fmt == 'h') {
      fmt++;
      if (*fmt == 'h') {
        len_mod = -2;
        fmt++;
      } else {
        len_mod = -1;
      }
    } else if (*fmt == 'l') {
      fmt++;
      if (*fmt == 'l') {
        len_mod = 2;
        fmt++;
      } else {
        len_mod = 1;
      }
    } else if (*fmt == 'z' || *fmt == 't') {
      len_mod = 3;
      fmt++;
    } else if (*fmt == 'j') {
      len_mod = 2;
      fmt++;
    }

    char spec = *fmt ? *fmt++ : '\0';
    if (spec == '%') {
      scr_out_ch(str, size, &pos, '%');
      continue;
    }
    if (spec == 'c') {
      char ch = (char)va_arg(ap, int);
      if (!left && width > 1) scr_out_pad(str, size, &pos, ' ', width - 1);
      scr_out_ch(str, size, &pos, ch);
      if (left && width > 1) scr_out_pad(str, size, &pos, ' ', width - 1);
      continue;
    }
    if (spec == 's') {
      const char *s = va_arg(ap, const char *);
      if (!s) s = "(null)";
      size_t slen = prec >= 0 ? strnlen(s, (size_t)prec) : strlen(s);
      int pad = width > (int)slen ? width - (int)slen : 0;
      if (!left) scr_out_pad(str, size, &pos, ' ', pad);
      scr_out_str(str, size, &pos, s, slen);
      if (left) scr_out_pad(str, size, &pos, ' ', pad);
      continue;
    }
    if (spec == 'd' || spec == 'i' || spec == 'u' || spec == 'x' || spec == 'X' || spec == 'o' ||
        spec == 'p') {
      bool is_signed = (spec == 'd' || spec == 'i');
      unsigned base = (spec == 'x' || spec == 'X' || spec == 'p') ? 16u : (spec == 'o' ? 8u : 10u);
      bool upper = (spec == 'X');
      uint64_t uval = 0;
      const char *pfx = "";
      if (spec == 'p') {
        uval = (uint64_t)(uintptr_t)va_arg(ap, void *);
        pfx = "0x";
      } else if (is_signed) {
        int64_t sv;
        if (len_mod == 2) sv = va_arg(ap, long long);
        else if (len_mod == 1) sv = va_arg(ap, long);
        else if (len_mod == 3) sv = (int64_t)va_arg(ap, ptrdiff_t);
        else sv = va_arg(ap, int);
        if (sv < 0) {
          pfx = "-";
          uval = (uint64_t)(-(sv + 1)) + 1ull;
        } else {
          if (plus) pfx = "+";
          else if (space) pfx = " ";
          uval = (uint64_t)sv;
        }
      } else {
        if (len_mod == 2) uval = va_arg(ap, unsigned long long);
        else if (len_mod == 1) uval = va_arg(ap, unsigned long);
        else if (len_mod == 3) uval = (uint64_t)va_arg(ap, size_t);
        else uval = va_arg(ap, unsigned int);
        if (alt && uval != 0) {
          if (spec == 'x') pfx = "0x";
          else if (spec == 'X') pfx = "0X";
          else if (spec == 'o') pfx = "0";
        }
      }
      char tmp[32];
      size_t dlen = (prec == 0 && uval == 0) ? 0 : scr_fmt_uint(tmp, uval, base, upper);
      size_t plen = strlen(pfx);
      int zpad = prec > (int)dlen ? prec - (int)dlen : 0;
      int total = (int)plen + zpad + (int)dlen;
      int pad = width > total ? width - total : 0;
      if (!left && (!zero || prec >= 0)) scr_out_pad(str, size, &pos, ' ', pad);
      scr_out_str(str, size, &pos, pfx, plen);
      if (!left && zero && prec < 0) scr_out_pad(str, size, &pos, '0', pad);
      scr_out_pad(str, size, &pos, '0', zpad);
      scr_out_str(str, size, &pos, tmp, dlen);
      if (left) scr_out_pad(str, size, &pos, ' ', pad);
      continue;
    }
    if (spec == 'f' || spec == 'F' || spec == 'e' || spec == 'E' || spec == 'g' || spec == 'G') {
      double dv = va_arg(ap, double);
      const char *pfx = "";
      if (signbit(dv) && !isnan(dv)) pfx = "-";
      else if (plus) pfx = "+";
      else if (space) pfx = " ";
      char fbuf[96];
      size_t flen = scr_fmt_double(fbuf, sizeof fbuf, dv, spec, prec, alt);
      size_t plen = strlen(pfx);
      int pad = width > (int)(plen + flen) ? width - (int)(plen + flen) : 0;
      if (!left && !zero) scr_out_pad(str, size, &pos, ' ', pad);
      scr_out_str(str, size, &pos, pfx, plen);
      if (!left && zero) scr_out_pad(str, size, &pos, '0', pad);
      scr_out_str(str, size, &pos, fbuf, flen);
      if (left) scr_out_pad(str, size, &pos, ' ', pad);
      continue;
    }
  }
  if (size > 0) str[pos < size ? pos : size - 1] = '\0';
  return (int)pos;
}

int snprintf(char *restrict str, size_t size, const char *restrict format, ...) {
  va_list ap;
  va_start(ap, format);
  int r = vsnprintf(str, size, format, ap);
  va_end(ap);
  return r;
}

int vsprintf(char *restrict str, const char *restrict format, va_list ap) {
  return vsnprintf(str, (size_t)INT_MAX, format, ap);
}

int sprintf(char *restrict str, const char *restrict format, ...) {
  va_list ap;
  va_start(ap, format);
  int r = vsprintf(str, format, ap);
  va_end(ap);
  return r;
}

int vfprintf(FILE *restrict stream, const char *restrict format, va_list ap) {
  (void)stream;
  (void)format;
  (void)ap;
  return 0;
}

int fprintf(FILE *restrict stream, const char *restrict format, ...) {
  (void)stream;
  (void)format;
  return 0;
}

int printf(const char *restrict format, ...) {
  (void)format;
  return 0;
}

size_t fwrite(const void *restrict ptr, size_t size, size_t nmemb, FILE *restrict stream) {
  (void)ptr;
  (void)size;
  (void)stream;
  return nmemb;
}

size_t fread(void *restrict ptr, size_t size, size_t nmemb, FILE *restrict stream) {
  (void)ptr;
  (void)size;
  (void)nmemb;
  (void)stream;
  return 0;
}

int fputs(const char *restrict s, FILE *restrict stream) {
  (void)s;
  (void)stream;
  return 0;
}

int fputc(int c, FILE *restrict stream) {
  (void)stream;
  return (unsigned char)c;
}

int puts(const char *s) {
  (void)s;
  return 0;
}

int putchar(int c) { return (unsigned char)c; }
int fflush(FILE *stream) {
  (void)stream;
  return 0;
}
FILE *fopen(const char *restrict pathname, const char *restrict mode) {
  (void)pathname;
  (void)mode;
  errno = ENOSYS;
  return NULL;
}

int fclose(FILE *stream) {
  (void)stream;
  return 0;
}

int ferror(FILE *stream) {
  (void)stream;
  return 0;
}
void clearerr(FILE *stream) { (void)stream; }

/* ── IEEE-754 math library ────────────────────────────────────────────── */

static inline uint64_t fs_f64_bits(double d) {
  uint64_t b;
  memcpy(&b, &d, sizeof b);
  return b;
}

static inline double fs_f64_from_bits(uint64_t b) {
  double d;
  memcpy(&d, &b, sizeof d);
  return d;
}

double fabs(double x) { return __builtin_fabs(x); }
float fabsf(float x) { return __builtin_fabsf(x); }
double copysign(double x, double y) { return __builtin_copysign(x, y); }
float copysignf(float x, float y) { return __builtin_copysignf(x, y); }
double floor(double x) { return __builtin_floor(x); }
float floorf(float x) { return __builtin_floorf(x); }
double ceil(double x) { return __builtin_ceil(x); }
float ceilf(float x) { return __builtin_ceilf(x); }
double trunc(double x) { return __builtin_trunc(x); }
float truncf(float x) { return __builtin_truncf(x); }
double rint(double x) { return __builtin_rint(x); }
double nearbyint(double x) { return __builtin_rint(x); }
double sqrt(double x) { return __builtin_sqrt(x); }
float sqrtf(float x) { return __builtin_sqrtf(x); }

double round(double x) {
  uint64_t bits = fs_f64_bits(x);
  int e = (int)((bits >> 52) & 0x7ffu) - 1023;
  if (e >= 52) return e == 1024 ? x + x : x;
  if (e < 0) {
    uint64_t sign = bits & (UINT64_C(1) << 63);
    return e == -1 ? fs_f64_from_bits(sign | fs_f64_bits(1.0)) : fs_f64_from_bits(sign);
  }
  uint64_t frac = (UINT64_C(1) << (52 - e)) - 1u;
  if ((bits & frac) == 0) return x;
  bits += UINT64_C(1) << (51 - e);
  return fs_f64_from_bits(bits & ~frac);
}

float roundf(float x) { return (float)round((double)x); }

double fmin(double x, double y) {
  if (isnan(x)) return y;
  if (isnan(y)) return x;
  if (x == 0.0 && y == 0.0) return signbit(x) ? x : y;
  return x < y ? x : y;
}

double fmax(double x, double y) {
  if (isnan(x)) return y;
  if (isnan(y)) return x;
  if (x == 0.0 && y == 0.0) return signbit(x) ? y : x;
  return x > y ? x : y;
}

float fminf(float x, float y) {
  if (isnan(x)) return y;
  if (isnan(y)) return x;
  if (x == 0.0f && y == 0.0f) return signbit(x) ? x : y;
  return x < y ? x : y;
}

float fmaxf(float x, float y) {
  if (isnan(x)) return y;
  if (isnan(y)) return x;
  if (x == 0.0f && y == 0.0f) return signbit(x) ? y : x;
  return x > y ? x : y;
}

double scalbn(double x, int n) {
  if (n > 1023) {
    x *= 0x1p1023;
    n -= 1023;
    if (n > 1023) {
      x *= 0x1p1023;
      n -= 1023;
      if (n > 1023) n = 1023;
    }
  } else if (n < -1022) {
    x *= 0x1p-1022 * 0x1p53;
    n += 1022 - 53;
    if (n < -1022) {
      x *= 0x1p-1022 * 0x1p53;
      n += 1022 - 53;
      if (n < -1022) n = -1022;
    }
  }
  return x * fs_f64_from_bits((uint64_t)(0x3ff + n) << 52);
}

double ldexp(double x, int exp) { return scalbn(x, exp); }

double frexp(double x, int *e) {
  uint64_t bits = fs_f64_bits(x);
  int biased = (int)((bits >> 52) & 0x7ffu);
  if (biased == 0) {
    if ((bits << 1) == 0) {
      *e = 0;
      return x;
    }
    x = frexp(x * 0x1p64, e);
    *e -= 64;
    return x;
  }
  if (biased == 0x7ff) {
    *e = 0;
    return x;
  }
  *e = biased - 1022;
  return fs_f64_from_bits((bits & ~(UINT64_C(0x7ff) << 52)) | (UINT64_C(0x3fe) << 52));
}

double modf(double x, double *iptr) {
  if (isinf(x)) {
    *iptr = x;
    return copysign(0.0, x);
  }
  if (isnan(x)) {
    *iptr = x;
    return x;
  }
  double t = trunc(x);
  *iptr = t;
  return copysign(x - t, x);
}

static inline uint64_t fs_significand(uint64_t bits, int *exponent) {
  int biased = (int)((bits >> 52) & 0x7ffu);
  uint64_t sig = bits & ((UINT64_C(1) << 52) - 1u);
  if (biased == 0) {
    *exponent = -1074;
    return sig;
  }
  *exponent = biased - 1075;
  return sig | (UINT64_C(1) << 52);
}

double fmod(double x, double y) {
  uint64_t xb = fs_f64_bits(x), yb = fs_f64_bits(y);
  uint64_t sign = UINT64_C(1) << 63;
  uint64_t xmag = xb & ~sign, ymag = yb & ~sign;
  uint64_t inf_bits = UINT64_C(0x7ff0000000000000);
  if (ymag == 0 || xmag >= inf_bits || ymag > inf_bits) return (x * y) / (x * y);
  if (xmag < ymag) return x;
  if (xmag == ymag) return 0.0 * x;
  int ex, ey;
  uint64_t mx = fs_significand(xb, &ex);
  uint64_t my = fs_significand(yb, &ey);
  while (mx < (UINT64_C(1) << 52)) {
    mx <<= 1;
    ex--;
  }
  while (my < (UINT64_C(1) << 52)) {
    my <<= 1;
    ey--;
  }
  for (; ex > ey; ex--) {
    if (mx >= my) mx -= my;
    if (mx == 0) return 0.0 * x;
    mx <<= 1;
  }
  if (mx >= my) mx -= my;
  if (mx == 0) return 0.0 * x;
  while (mx < (UINT64_C(1) << 52)) {
    mx <<= 1;
    ey--;
  }
  uint64_t result;
  if (ey + 1075 >= 1) {
    result = ((uint64_t)(ey + 1075) << 52) | (mx & ((UINT64_C(1) << 52) - 1u));
  } else {
    result = mx >> (1 - (ey + 1075));
  }
  return fs_f64_from_bits(result | (xb & sign));
}

float fmodf(float x, float y) { return (float)fmod((double)x, (double)y); }

double remainder(double x, double y) {
  double r = fmod(x, y);
  if (isnan(r)) return r;
  double ay = fabs(y);
  double ar = fabs(r);
  if (ar > 0.5 * ay || (ar == 0.5 * ay && fmod(trunc(x / y), 2.0) != 0.0)) {
    r = r < 0 ? r + ay : r - ay;
  }
  return r;
}

double exp(double x) { return scr_ieee754_exp(x); }
double expm1(double x) { return scr_ieee754_expm1(x); }
double log(double x) { return scr_ieee754_log(x); }
double log2(double x) { return scr_ieee754_log2(x); }
double log10(double x) { return scr_ieee754_log10(x); }
double log1p(double x) { return scr_ieee754_log1p(x); }
double sin(double x) { return scr_ieee754_sin(x); }
double cos(double x) { return scr_ieee754_cos(x); }
double tan(double x) { return scr_ieee754_tan(x); }
double asin(double x) { return scr_ieee754_asin(x); }
double acos(double x) { return scr_ieee754_acos(x); }
double atan(double x) { return scr_ieee754_atan(x); }
double atan2(double y, double x) { return scr_ieee754_atan2(y, x); }
double sinh(double x) { return scr_ieee754_sinh(x); }
double cosh(double x) { return scr_ieee754_cosh(x); }
double tanh(double x) { return scr_ieee754_tanh(x); }
double asinh(double x) { return scr_ieee754_asinh(x); }
double acosh(double x) { return scr_ieee754_acosh(x); }
double atanh(double x) { return scr_ieee754_atanh(x); }
double cbrt(double x) { return scr_ieee754_cbrt(x); }

double exp2(double x) {
  if (isnan(x)) return x;
  if (x >= 1024.0) return HUGE_VAL;
  if (x <= -1075.0) return 0.0;
  double k = rint(x);
  double f = x - k;
  return scalbn(scr_ieee754_exp(f * M_LN2), (int)k);
}

static bool fs_is_odd_integer(double y) {
  if (!isfinite(y) || fabs(y) >= 0x1p53) return false;
  double t = trunc(y);
  if (t != y) return false;
  return fmod(t, 2.0) != 0.0;
}

double pow(double x, double y) {
  if (y == 0.0 || x == 1.0) return 1.0;
  if (isnan(x) || isnan(y)) return NAN;
  if (isinf(y)) {
    double ax = fabs(x);
    if (ax == 1.0) return 1.0;
    if (y > 0) return ax > 1.0 ? HUGE_VAL : 0.0;
    return ax < 1.0 ? HUGE_VAL : 0.0;
  }
  if (x == 0.0) {
    bool odd = fs_is_odd_integer(y);
    double z = y < 0 ? HUGE_VAL : 0.0;
    return (signbit(x) && odd) ? -z : z;
  }
  if (isinf(x)) {
    bool odd = fs_is_odd_integer(y);
    double r = (y > 0) ? HUGE_VAL : 0.0;
    return (x < 0 && odd) ? -r : r;
  }
  if (x < 0.0) {
    if (trunc(y) != y) return NAN;
    double r = pow(-x, y);
    return fs_is_odd_integer(y) ? -r : r;
  }
  if (x == 2.0) return exp2(y);
  if (y == 0.5) return sqrt(x);
  if (y == -0.5) return 1.0 / sqrt(x);
  if (trunc(y) == y && fabs(y) <= 1024.0) {
    int n = (int)y;
    bool neg_exp = n < 0;
    unsigned k = (unsigned)(neg_exp ? -n : n);
    double base = x;
    double r = 1.0;
    while (k > 0) {
      if (k & 1u) r *= base;
      k >>= 1;
      if (k > 0) base *= base;
    }
    return neg_exp ? (1.0 / r) : r;
  }
  return exp(y * log(x));
}

double hypot(double x, double y) {
  x = fabs(x);
  y = fabs(y);
  if (isinf(x) || isinf(y)) return HUGE_VAL;
  if (isnan(x) || isnan(y)) return NAN;
  if (x < y) {
    double t = x;
    x = y;
    y = t;
  }
  if (x == 0.0) return 0.0;
  double r = y / x;
  return x * sqrt(1.0 + r * r);
}

double fma(double x, double y, double z) { return x * y + z; }
long lrint(double x) { return (long)rint(x); }
long long llrint(double x) { return (long long)rint(x); }
long lround(double x) { return (long)round(x); }
long long llround(double x) { return (long long)round(x); }
double nan(const char *tagp) {
  (void)tagp;
  return NAN;
}

/* ── 128-bit compiler-rt builtins ─────────────────────────────────────── */

typedef __int128 ti_int;
typedef unsigned __int128 tu_int;

typedef union {
  tu_int all;
  struct {
    uint64_t low;
    uint64_t high;
  } s;
} tu_words;

ti_int __multi3(ti_int a, ti_int b) {
  tu_words x = {.all = (tu_int)a};
  tu_words y = {.all = (tu_int)b};
  uint64_t x0 = (uint32_t)x.s.low;
  uint64_t x1 = x.s.low >> 32;
  uint64_t y0 = (uint32_t)y.s.low;
  uint64_t y1 = y.s.low >> 32;
  uint64_t p00 = x0 * y0;
  uint64_t p01 = x0 * y1;
  uint64_t p10 = x1 * y0;
  uint64_t p11 = x1 * y1;
  uint64_t mid = (p00 >> 32) + (uint32_t)p01 + (uint32_t)p10;
  tu_words r;
  r.s.low = (p00 & 0xffffffffull) | (mid << 32);
  r.s.high = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32) + x.s.low * y.s.high + x.s.high * y.s.low;
  return (ti_int)r.all;
}

ti_int __ashlti3(ti_int a, int b) {
  unsigned s = (unsigned)b & 127u;
  tu_words x = {.all = (tu_int)a};
  tu_words r;
  if (s == 0) return a;
  if (s >= 64u) {
    r.s.low = 0;
    r.s.high = x.s.low << (s - 64u);
  } else {
    r.s.low = x.s.low << s;
    r.s.high = (x.s.high << s) | (x.s.low >> (64u - s));
  }
  return (ti_int)r.all;
}

ti_int __lshrti3(ti_int a, int b) {
  unsigned s = (unsigned)b & 127u;
  tu_words x = {.all = (tu_int)a};
  tu_words r;
  if (s == 0) return a;
  if (s >= 64u) {
    r.s.high = 0;
    r.s.low = x.s.high >> (s - 64u);
  } else {
    r.s.high = x.s.high >> s;
    r.s.low = (x.s.low >> s) | (x.s.high << (64u - s));
  }
  return (ti_int)r.all;
}

ti_int __ashrti3(ti_int a, int b) {
  unsigned s = (unsigned)b & 127u;
  tu_words x = {.all = (tu_int)a};
  tu_words r;
  if (s == 0) return a;
  if (s >= 64u) {
    r.s.high = (uint64_t)((int64_t)x.s.high >> 63);
    r.s.low = (uint64_t)((int64_t)x.s.high >> (s - 64u));
  } else {
    r.s.high = (uint64_t)((int64_t)x.s.high >> s);
    r.s.low = (x.s.low >> s) | (x.s.high << (64u - s));
  }
  return (ti_int)r.all;
}

static inline unsigned tu_clz(tu_int x) {
  tu_words w = {.all = x};
  if (w.s.high != 0) return (unsigned)__builtin_clzll(w.s.high);
  if (w.s.low != 0) return 64u + (unsigned)__builtin_clzll(w.s.low);
  return 128u;
}

tu_int __udivmodti4(tu_int n, tu_int d, tu_int *rem) {
  if (d == 0) __builtin_trap();
  if (n < d) {
    if (rem) *rem = n;
    return 0;
  }
  if (d == 1) {
    if (rem) *rem = 0;
    return n;
  }
  unsigned shift = tu_clz(d) - tu_clz(n);
  d = (tu_int)__ashlti3((ti_int)d, (int)shift);
  tu_int q = 0;
  for (unsigned i = 0; i <= shift; i++) {
    q = (tu_int)__ashlti3((ti_int)q, 1);
    if (n >= d) {
      n -= d;
      q |= 1;
    }
    d = (tu_int)__lshrti3((ti_int)d, 1);
  }
  if (rem) *rem = n;
  return q;
}

tu_int __udivti3(tu_int a, tu_int b) { return __udivmodti4(a, b, NULL); }
tu_int __umodti3(tu_int a, tu_int b) {
  tu_int r = 0;
  (void)__udivmodti4(a, b, &r);
  return r;
}

ti_int __divmodti4(ti_int a, ti_int b, ti_int *rem) {
  bool neg_a = a < 0;
  bool neg_b = b < 0;
  tu_int ua = neg_a ? (0u - (tu_int)a) : (tu_int)a;
  tu_int ub = neg_b ? (0u - (tu_int)b) : (tu_int)b;
  tu_int ur = 0;
  tu_int uq = __udivmodti4(ua, ub, &ur);
  if (rem) *rem = neg_a ? (ti_int)(0u - ur) : (ti_int)ur;
  return (neg_a != neg_b) ? (ti_int)(0u - uq) : (ti_int)uq;
}

ti_int __divti3(ti_int a, ti_int b) { return __divmodti4(a, b, NULL); }
ti_int __modti3(ti_int a, ti_int b) {
  ti_int r = 0;
  (void)__divmodti4(a, b, &r);
  return r;
}

double __floatuntidf(tu_int a) {
  tu_words w = {.all = a};
  return (double)w.s.high * 18446744073709551616.0 + (double)w.s.low;
}

double __floattidf(ti_int a) {
  if (a < 0) return -__floatuntidf(0u - (tu_int)a);
  return __floatuntidf((tu_int)a);
}

tu_int __fixunsdfti(double a) {
  if (!(a > 0.0)) return 0;
  if (a >= 0x1p128) return ~(tu_int)0;
  double hi_d = floor(a * 0x1p-64);
  uint64_t hi = (uint64_t)hi_d;
  uint64_t lo = (uint64_t)(a - hi_d * 0x1p64);
  tu_words w;
  w.s.high = hi;
  w.s.low = lo;
  return w.all;
}

ti_int __fixdfti(double a) {
  if (a < 0.0) return (ti_int)(0u - __fixunsdfti(-a));
  return (ti_int)__fixunsdfti(a);
}

/* ── freestanding pure-JS runtime helpers (when scr_lib.c is not linked) ─ */

#include "scr_runtime.h"

double scr_math_min(double a, double b) {
  if (isnan(a) || isnan(b)) return (double)NAN;
  if (a == 0.0 && b == 0.0) return signbit(a) ? a : b;
  return a < b ? a : b;
}

double scr_math_max(double a, double b) {
  if (isnan(a) || isnan(b)) return (double)NAN;
  if (a == 0.0 && b == 0.0) return signbit(a) ? b : a;
  return a > b ? a : b;
}

double scr_math_round(double x) {
  if (isnan(x) || isinf(x) || x == 0.0) return x;
  double f = floor(x);
  double diff = x - f;
  double r = diff < 0.5 ? f : f + 1.0;
  return (r == 0.0 && x < 0.0) ? -0.0 : r;
}

double scr_math_pow(double base, double exponent) {
  if (isnan(exponent) || (isinf(exponent) && fabs(base) == 1.0)) return (double)NAN;
  if (isnan(base)) base = (double)NAN;
  if (exponent == 2.0) return base * base;
  if (exponent == 0.5) return isinf(base) ? INFINITY : sqrt(base + 0.0);
  if (base == 2.0 && exponent >= -1074.0 && exponent <= 1023.0) {
    int32_t n = (int32_t)exponent;
    if ((double)n == exponent) {
      uint64_t bits = n >= -1022 ? (uint64_t)(n + 1023) << 52 : UINT64_C(1) << (n + 1074);
      double result;
      memcpy(&result, &bits, sizeof result);
      return result;
    }
  }
  return pow(base, exponent);
}

double scr_math_clz32(double x) {
  uint32_t bits = scr_to_uint32(x);
  if (bits == 0) return 32.0;
  return (double)__builtin_clz(bits);
}

double scr_math_fround(double x) { return (double)(float)x; }

double scr_math_imul(double a, double b) {
  uint32_t bits = scr_to_uint32(a) * scr_to_uint32(b);
  return bits >= UINT32_C(0x80000000) ? (double)(uint64_t)bits - 4294967296.0 : (double)bits;
}

double scr_math_hypot(double x, double y) { return hypot(x, y); }

static uint64_t scr_wasm_rand_state[2] = {UINT64_C(0x9e3779b97f4a7c15),
                                          UINT64_C(0xbf58476d1ce4e5b9)};

double scr_math_random(void) {
  uint64_t s1 = scr_wasm_rand_state[0];
  uint64_t s0 = scr_wasm_rand_state[1];
  scr_wasm_rand_state[0] = s0;
  s1 ^= s1 << 23;
  s1 ^= s1 >> 17;
  s1 ^= s0 ^ (s0 >> 26);
  scr_wasm_rand_state[1] = s1;
  return (double)((s0 + s1) >> 11) * 0x1.0p-53;
}

bool scr_num_is_finite(double x) { return isfinite(x) != 0; }
bool scr_num_is_nan(double x) { return isnan(x) != 0; }
bool scr_num_is_integer(double x) { return isfinite(x) && trunc(x) == x; }
bool scr_num_is_safe_integer(double x) {
  return isfinite(x) && trunc(x) == x && fabs(x) <= 9007199254740991.0;
}

static size_t scr_wasm_num_exp_suffix(char *o, int e) {
  size_t n = 0;
  o[n++] = 'e';
  o[n++] = e < 0 ? '-' : '+';
  int a = e < 0 ? -e : e;
  char rev[8];
  int k = 0;
  do {
    rev[k++] = (char)('0' + a % 10);
    a /= 10;
  } while (a != 0);
  while (k > 0) o[n++] = rev[--k];
  return n;
}

ScrStr *scr_num_to_fixed0(double x) {
  if (isnan(x)) return scr_str_new("NaN", 3);
  if (fabs(x) >= 1e21) return scr_f64_to_scrstr(x);
  double a = fabs(x);
  double fl = floor(a);
  double n = (a - fl >= 0.5) ? fl + 1 : fl;
  ScrStr *digits = scr_f64_to_scrstr(n);
  if (!digits || !(x < 0)) return digits;
  size_t len = digits->len;
  char buf[64];
  buf[0] = '-';
  memcpy(buf + 1, digits->data, len);
  ScrStr *r = scr_str_new(buf, len + 1);
  scr_str_release(digits);
  return r;
}

ScrStr *scr_num_to_fixed(double x, double fraction_digits) {
  double fd = isnan(fraction_digits) ? 0 : trunc(fraction_digits);
  if (!(fd >= 0 && fd <= 100)) {
    static const char msg[] = "toFixed() digits argument must be between 0 and 100";
    scr_throw_error_msg(SCR_ERR_RANGE, msg, sizeof msg - 1);
    return NULL;
  }
  if (!isfinite(x) || fabs(x) >= 1e21) return scr_f64_to_scrstr(x);
  char out[128];
  size_t len = scr_f64_to_fixed(x, (int)fd, out);
  return scr_str_new(out, len);
}

ScrStr *scr_num_to_exponential(double x) {
  if (isnan(x)) return scr_str_new("NaN", 3);
  if (isinf(x)) return x < 0 ? scr_str_new("-Infinity", 9) : scr_str_new("Infinity", 8);
  if (x == 0) return scr_str_new("0e+0", 4);
  char d[18];
  int n = 0;
  int k = scr_f64_digits(fabs(x), d, &n);
  char out[64];
  size_t o = 0;
  if (x < 0) out[o++] = '-';
  out[o++] = d[0];
  if (k > 1) {
    out[o++] = '.';
    memcpy(out + o, d + 1, (size_t)(k - 1));
    o += (size_t)(k - 1);
  }
  o += scr_wasm_num_exp_suffix(out + o, n - 1);
  return scr_str_new(out, o);
}

ScrStr *scr_num_to_exponential_digits(double x, double fraction_digits) {
  if (!isfinite(x)) return scr_f64_to_scrstr(x);
  double f = isnan(fraction_digits) ? 0 : trunc(fraction_digits);
  if (!(f >= 0 && f <= 100)) {
    static const char msg[] = "toExponential() argument must be between 0 and 100";
    scr_throw_error_msg(SCR_ERR_RANGE, msg, sizeof msg - 1);
    return NULL;
  }
  int count = (int)f + 1;
  char out[160];
  size_t o = 0;
  double a = x;
  if (x < 0) {
    out[o++] = '-';
    a = -x;
  }
  char d[104];
  int e = 0;
  if (a == 0) {
    memset(d, '0', (size_t)count);
    d[count] = '\0';
  } else {
    scr_f64_precision_digits(a, count, d, &e);
  }
  out[o++] = d[0];
  if (count != 1) {
    out[o++] = '.';
    memcpy(out + o, d + 1, (size_t)(count - 1));
    o += (size_t)(count - 1);
  }
  o += scr_wasm_num_exp_suffix(out + o, e);
  return scr_str_new(out, o);
}

ScrStr *scr_num_to_precision(double x, double precision, bool has_precision) {
  if (!has_precision || !isfinite(x)) return scr_f64_to_scrstr(x);
  double p = isnan(precision) ? 0 : trunc(precision);
  if (!(p >= 1 && p <= 100)) {
    static const char msg[] = "toPrecision() argument must be between 1 and 100";
    scr_throw_error_msg(SCR_ERR_RANGE, msg, sizeof msg - 1);
    return NULL;
  }
  int digits_count = (int)p;
  char out[160];
  size_t o = 0;
  double a = x;
  if (x < 0) {
    out[o++] = '-';
    a = -x;
  }
  char d[104];
  int e = 0;
  if (a == 0) {
    memset(d, '0', (size_t)digits_count);
    d[digits_count] = '\0';
  } else {
    scr_f64_precision_digits(a, digits_count, d, &e);
  }
  if (e < -6 || e >= digits_count) {
    out[o++] = d[0];
    if (digits_count != 1) {
      out[o++] = '.';
      memcpy(out + o, d + 1, (size_t)(digits_count - 1));
      o += (size_t)(digits_count - 1);
    }
    o += scr_wasm_num_exp_suffix(out + o, e);
  } else if (e >= 0) {
    memcpy(out + o, d, (size_t)(e + 1));
    o += (size_t)(e + 1);
    if (e + 1 < digits_count) {
      out[o++] = '.';
      memcpy(out + o, d + e + 1, (size_t)(digits_count - e - 1));
      o += (size_t)(digits_count - e - 1);
    }
  } else {
    out[o++] = '0';
    out[o++] = '.';
    for (int i = 0; i < -(e + 1); i++) out[o++] = '0';
    memcpy(out + o, d, (size_t)digits_count);
    o += (size_t)digits_count;
  }
  return scr_str_new(out, o);
}

ScrStr *scr_num_to_string_radix_f64(double value, double requested) {
  requested = isnan(requested) ? 0 : trunc(requested);
  if (requested < 2 || requested > 36 || !isfinite(requested)) {
    static const char message[] = "toString() radix argument must be between 2 and 36";
    scr_throw_error_msg(SCR_ERR_RANGE, message, sizeof message - 1);
    return NULL;
  }
  int radix = (int)requested;
  if (radix == 10 || !isfinite(value) || value == 0) return scr_f64_to_scrstr(value);
  static const char digits[] = "0123456789abcdefghijklmnopqrstuvwxyz";
  char buffer[2200];
  const size_t middle = sizeof buffer / 2;
  size_t begin = middle, end = middle;
  bool negative = value < 0;
  value = fabs(value);
  double integer = floor(value), fraction = value - integer;
  uint64_t value_bits;
  memcpy(&value_bits, &value, sizeof value_bits);
  value_bits += 1;
  double next;
  memcpy(&next, &value_bits, sizeof next);
  double tolerance = 0.5 * (next - value);
  if (tolerance <= 0) tolerance = 0x1p-1074;
  if (fraction >= tolerance) {
    buffer[end++] = '.';
    do {
      fraction *= radix;
      tolerance *= radix;
      int digit = (int)fraction;
      buffer[end++] = digits[digit];
      fraction -= digit;
      if ((fraction > 0.5 || (fraction == 0.5 && (digit & 1))) && fraction + tolerance > 1) {
        for (;;) {
          end--;
          if (end == middle) {
            integer += 1;
            break;
          }
          char last = buffer[end];
          digit = last > '9' ? last - 'a' + 10 : last - '0';
          if (digit + 1 < radix) {
            buffer[end++] = digits[digit + 1];
            break;
          }
        }
        break;
      }
    } while (fraction >= tolerance);
  }
  while (integer / radix >= 0x1p53) {
    integer /= radix;
    buffer[--begin] = '0';
  }
  do {
    double remainder = fmod(integer, radix);
    buffer[--begin] = digits[(int)remainder];
    integer = (integer - remainder) / radix;
  } while (integer > 0);
  if (negative) buffer[--begin] = '-';
  return scr_str_new(buffer + begin, end - begin);
}

ScrStr *scr_str_substr(ScrStr *s, double start, double length, bool has_length) {
  double size = scr_str_utf16_len(s);
  double first = isnan(start) ? 0 : trunc(start);
  if (first < 0) {
    first = size + first;
    if (first < 0) first = 0;
  } else if (first > size) {
    first = size;
  }
  double count = has_length ? (isnan(length) ? 0 : trunc(length)) : size;
  if (count < 0) count = 0;
  double end = first + count;
  if (end > size) end = size;
  return scr_str_substring(s, first, end);
}

void *scr_caught_check_obj(const ScrCaught *c, size_t pre, size_t post, const char *cls) {
  if (scr_caught_instanceof(c, pre, post)) return c->retain_fn(c->payload);
  char msg[160];
  int len = snprintf(msg, sizeof msg, "caught value is not an instance of %s (checked cast)", cls);
  scr_throw_error_msg(SCR_ERR_TYPE, msg, (size_t)len);
  return NULL;
}

static bool scr_wasm_set_to_arr_sparse(const ScrMap *s, ScrArr *out) {
  if (out->cap >= s->nlive) return false;
  for (size_t i = 0; i < s->nentries; i++) {
    if (!scr_map_entry_live(s, i)) continue;
    if (out->elem == SCR_ELEM_F64) scr_arr_push_f64(out, scr_map_iter_key_f64(s, (double)i));
    else if (out->elem == SCR_ELEM_BOOL) scr_arr_push_bool(out, scr_map_iter_key_bool(s, (double)i));
    else if (out->elem == SCR_ELEM_STR) scr_arr_push_ref(out, scr_map_iter_key_str(s, (double)i));
    else scr_arr_push_ref(out, scr_map_iter_key_ref(s, (double)i));
  }
  return true;
}

ScrArr *scr_set_to_arr_f64(const ScrMap *s) {
  ScrArr *out = scr_arr_new(SCR_ELEM_F64, s->nlive);
  if (!out) return NULL;
  if (scr_wasm_set_to_arr_sparse(s, out)) return out;
  for (size_t i = 0; i < s->nentries; i++) {
    if (!scr_map_entry_live(s, i)) continue;
    out->data[out->len++] = scr_map_entry_at(s, i)->key;
  }
  scr_arr_refill(out);
  return out;
}

ScrArr *scr_set_to_arr_bool(const ScrMap *s) {
  ScrArr *out = scr_arr_new(SCR_ELEM_BOOL, s->nlive);
  if (!out) return NULL;
  if (scr_wasm_set_to_arr_sparse(s, out)) return out;
  for (size_t i = 0; i < s->nentries; i++) {
    if (!scr_map_entry_live(s, i)) continue;
    scr_arr_dense_put(out, out->len++, scr_map_entry_at(s, i)->key != 0);
  }
  scr_arr_refill(out);
  return out;
}

ScrArr *scr_set_to_arr_str(const ScrMap *s) {
  ScrArr *out = scr_arr_new(SCR_ELEM_STR, s->nlive);
  if (!out) return NULL;
  if (scr_wasm_set_to_arr_sparse(s, out)) return out;
  for (size_t i = 0; i < s->nentries; i++) {
    if (!scr_map_entry_live(s, i)) continue;
    scr_str_retain((ScrStr *)(uintptr_t)scr_map_entry_at(s, i)->key);
    out->data[out->len++] = scr_map_entry_at(s, i)->key;
  }
  scr_arr_refill(out);
  return out;
}

ScrArr *scr_set_to_arr_ref(const ScrMap *s, const ScrArrOps *ops) {
  ScrArr *out = scr_arr_new_ops(ops, s->nlive);
  if (!out) return NULL;
  if (scr_wasm_set_to_arr_sparse(s, out)) return out;
  for (size_t i = 0; i < s->nentries; i++) {
    if (!scr_map_entry_live(s, i)) continue;
    void *p = (void *)(uintptr_t)scr_map_entry_at(s, i)->key;
    if (p && ops->retain) ops->retain(p);
    out->data[out->len++] = scr_map_entry_at(s, i)->key;
  }
  scr_arr_refill(out);
  return out;
}

/* ── String.fromCharCode / String.fromCodePoint ───────────────────────── */

static ScrStr *scr_str_from_units(size_t n, uint32_t (*unit)(void *, size_t), void *src) {
  if (n == 1) return scr_str_from_char_code_one((double)unit(src, 0));
  char small[64 * 3 + 1];
  char *out = n <= 64 ? small : malloc(n * 3 + 1);
  if (!out) SCR_OOM_RET(NULL);
  size_t o = 0;
  for (size_t i = 0; i < n; i++) {
    uint32_t cp = unit(src, i);
    if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < n) {
      uint32_t lo = unit(src, i + 1);
      if (lo >= 0xDC00 && lo <= 0xDFFF) {
        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
        i++;
      }
    }
    o += scr_wtf8_put(out + o, cp);
  }
  ScrStr *s = scr_str_new(out, o);
  if (out != small) free(out);
  return s;
}

static uint32_t scr_fcc_units_unit(void *src, size_t i) {
  return scr_to_uint32(((const double *)src)[i]) & 0xFFFFu;
}

ScrStr *scr_str_from_char_codes(const double *codes, size_t n) {
  return scr_str_from_units(n, scr_fcc_units_unit, (void *)codes);
}

static uint32_t scr_fcc_arr_unit(void *src, size_t i) {
  return scr_to_uint32(scr_arr_get_f64((ScrArr *)src, (double)i)) & 0xFFFFu;
}

ScrStr *scr_str_from_char_code(ScrArr *codes) {
  return scr_str_from_units(codes->len, scr_fcc_arr_unit, codes);
}

static uint32_t scr_fcc_bytes_unit(void *src, size_t i) {
  return scr_to_uint32(scr_bytes_get((const ScrBytes *)src, (double)i)) & 0xFFFFu;
}

ScrStr *scr_str_from_char_code_bytes(ScrBytes *codes) {
  return scr_str_from_units(codes->len, scr_fcc_bytes_unit, codes);
}

static double scr_fcp_array_value(void *source, size_t i) {
  return scr_arr_get_number((ScrArr *)source, (double)i);
}

static double scr_fcp_bytes_value(void *source, size_t i) {
  return scr_bytes_get((const ScrBytes *)source, (double)i);
}

static ScrStr *scr_str_from_points(size_t n, double (*value)(void *, size_t), void *source) {
  for (size_t i = 0; i < n; i++) {
    double point = value(source, i);
    if (!isfinite(point) || point < 0 || point > 0x10ffff || trunc(point) != point) {
      char number[64], message[96];
      size_t len = scr_f64_to_str(point, number);
      int size = snprintf(message, sizeof message, "Invalid code point %.*s", (int)len, number);
      scr_throw_error_msg(SCR_ERR_RANGE, message, (size_t)size);
      return NULL;
    }
  }
  if (n > (SIZE_MAX - 1) / 4) SCR_OOM_RET(NULL);
  char *out = malloc(n * 4 + 1);
  if (!out) SCR_OOM_RET(NULL);
  size_t offset = 0;
  for (size_t i = 0; i < n; i++) {
    uint32_t point = (uint32_t)value(source, i);
    if (point >= 0xd800 && point <= 0xdbff && i + 1 < n) {
      uint32_t next = (uint32_t)value(source, i + 1);
      if (next >= 0xdc00 && next <= 0xdfff) {
        point = 0x10000 + ((point - 0xd800) << 10) + (next - 0xdc00);
        i++;
      }
    }
    offset += scr_wtf8_put(out + offset, point);
  }
  ScrStr *result = scr_str_new(out, offset);
  free(out);
  return result;
}

ScrStr *scr_str_from_code_point(ScrArr *codes) {
  return scr_str_from_points(codes->len, scr_fcp_array_value, codes);
}

ScrStr *scr_str_from_code_point_bytes(ScrBytes *codes) {
  return scr_str_from_points(codes->len, scr_fcp_bytes_value, codes);
}

/* ── Intl.NumberFormat("en-US") ───────────────────────────────────────── */

static bool scr_dec_inc(char *d, int len) {
  for (int i = len - 1; i >= 0; i--) {
    if (d[i] != '9') {
      d[i]++;
      return false;
    }
    d[i] = '0';
  }
  d[0] = '1';
  return true;
}

ScrStr *scr_intl_num_format_en_us(double x) {
  if (isnan(x)) return scr_str_new("NaN", 3);
  if (isinf(x)) {
    return x < 0 ? scr_str_new("-\xE2\x88\x9E", 4) : scr_str_new("\xE2\x88\x9E", 3);
  }
  bool neg = signbit(x) != 0;
  if (x == 0) return neg ? scr_str_new("-0", 2) : scr_str_new("0", 1);
  double a = neg ? -x : x;

  char d[18];
  int n;
  int k = scr_f64_digits(a, d, &n);

  int keep = n + 3;
  if (keep < k) {
    bool up = keep >= 0 && d[keep] >= '5';
    k = keep < 0 ? 0 : keep;
    if (up && scr_dec_inc(d, k)) {
      k = 1;
      n += 1;
    } else if (k == 0) {
      return neg ? scr_str_new("-0", 2) : scr_str_new("0", 1);
    }
  }

  char frac[3];
  int flen = 0;
  for (int p = 1; p <= 3; p++) {
    int idx = n + p - 1;
    frac[flen++] = (idx >= 0 && idx < k) ? d[idx] : '0';
  }
  while (flen > 0 && frac[flen - 1] == '0') flen--;

  char out[512];
  int o = 0;
  if (neg) out[o++] = '-';
  if (n <= 0) {
    out[o++] = '0';
  } else {
    for (int i = 0; i < n; i++) {
      if (i > 0 && (n - i) % 3 == 0) out[o++] = ',';
      out[o++] = (i < k) ? d[i] : '0';
    }
  }
  if (flen > 0) {
    out[o++] = '.';
    memcpy(out + o, frac, (size_t)flen);
    o += flen;
  }
  return scr_str_new(out, (size_t)o);
}

/* ── freestanding internal archive cross-reference closures ───────────── */

bool scr_exit_frees(void) { return false; }
void scr_stdout_settle(void) {}
void scr_lib_session_cleanup(void) {}
bool scr_dyn_date_instance_is(const ScrDyn *value) {
  (void)value;
  return false;
}
double scr_dyn_native_date_value(const ScrDyn *value) {
  (void)value;
  return (double)NAN;
}

static ScrDyn *scr_wasm_global_obj = NULL;
ScrDyn *scr_global_object(void) {
  if (!scr_wasm_global_obj) scr_wasm_global_obj = scr_dyn_new_obj();
  return scr_wasm_global_obj;
}

double scr_perf_now(void) { return 0.0; }
double scr_date_now(void) { return 0.0; }
uint64_t scr_hrtime_ns(void) { return 0; }
void scr_init(void) {}

#endif /* defined(__wasm__) && !defined(__wasi__) */
