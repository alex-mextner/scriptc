/* Unit tests for freestanding scr_trap_fmt formatting and scr_f64_to_str
 * special-value spelling (no libc vsnprintf / stpcpy dependencies). */
#include "scr_runtime.h"

#include <limits.h>
#include <math.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static jmp_buf trap_env;
static char captured[2048];
static size_t captured_len = 0;

static void test_sink(void *ctx, const uint8_t *msg, size_t len, uint64_t addr) {
  (void)ctx;
  (void)addr;
  if (len >= sizeof captured) len = sizeof captured - 1;
  memcpy(captured, msg, len);
  captured[len] = '\0';
  captured_len = len;
  longjmp(trap_env, 1);
}

static void expect_contains(const char *haystack, const char *needle, const char *label) {
  if (strstr(haystack, needle) == NULL) {
    fprintf(stderr, "FAIL %s: expected '%s' in '%s'\n", label, needle, haystack);
    exit(1);
  }
}

static void expect_eq(const char *actual, const char *expected, const char *label) {
  if (strcmp(actual, expected) != 0) {
    fprintf(stderr, "FAIL %s: got '%s', want '%s'\n", label, actual, expected);
    exit(1);
  }
}

/* Stubs required only by unexercised symbols in scr_library.c. */
const char *const scr_library_trap_overlays[] = {NULL};
const size_t scr_library_trap_overlays_len = 0;
void scr_exc_clear(void) {}
void scr_lib_session_cleanup(void) {}
void scr_collect_cycles(void) {}
ScrStr *scr_str_new(const char *s, size_t len) { (void)s; (void)len; return NULL; }
ScrStr *scr_str_from_utf8_lossy(const uint8_t *s, size_t len) { (void)s; (void)len; return NULL; }
void scr_str_release(ScrStr *s) { (void)s; }
ScrBytes *scr_bytes_new(ScrBytesElem elem, double n) { (void)elem; (void)n; return NULL; }
void scr_bytes_release(ScrBytes *b) { (void)b; }

int main(void) {
  /* 1. Verify scr_f64_to_str special values (NaN, 0, -0, Infinity, -Infinity). */
  char numbuf[64];
  size_t n = scr_f64_to_str(NAN, numbuf);
  if (n != 3) return 2;
  expect_eq(numbuf, "NaN", "NaN");

  n = scr_f64_to_str(0.0, numbuf);
  if (n != 1) return 3;
  expect_eq(numbuf, "0", "+0");

  n = scr_f64_to_str(-0.0, numbuf);
  if (n != 1) return 4;
  expect_eq(numbuf, "0", "-0");

  n = scr_f64_to_str(INFINITY, numbuf);
  if (n != 8) return 5;
  expect_eq(numbuf, "Infinity", "+Infinity");

  n = scr_f64_to_str(-INFINITY, numbuf);
  if (n != 9) return 6;
  expect_eq(numbuf, "-Infinity", "-Infinity");

  /* 2. Verify scr_trap_fmt formatting via sink + setjmp recovery. */
  scr_library_set_sink(test_sink, NULL);

  if (setjmp(trap_env) == 0) {
    scr_trap_fmt("scriptc: RangeError: array index %s out of bounds (length %zu)\n", "-1",
                 (size_t)42);
  }
  expect_contains(captured, "array index -1 out of bounds (length 42)\n", "array-oob");
  expect_contains(captured, "\x1f" "SC" "4014\x1f", "array-oob-code");

  if (setjmp(trap_env) == 0) {
    scr_trap_fmt("flags '%c' %% null=%s i=%d ld=%ld lld=%lld u=%u x=%x X=%X", 'g',
                 (const char *)NULL, -7, (long)-123456, (long long)INT64_MIN, 99u, 0x2au, 0x2au);
  }
  expect_contains(captured, "flags 'g' % null=(null) i=-7 ld=-123456 lld=-9223372036854775808 u=99 x=2a X=2A",
                  "all-specifiers");

  /* 3. Verify truncation cleanly caps long formatted messages without overflow. */
  char big[700];
  memset(big, 'A', sizeof big - 1);
  big[sizeof big - 1] = '\0';
  if (setjmp(trap_env) == 0) {
    scr_trap_fmt("prefix:%s:suffix", big);
  }
  if (captured_len == 0 || captured[0] != '\x01') {
    fprintf(stderr, "FAIL truncation: missing structured header\n");
    return 7;
  }
  expect_contains(captured, "prefix:AAAA", "truncation-prefix");

  puts("ok");
  return 0;
}
