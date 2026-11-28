/* The macOS/BSD backend of the platform readiness contract
 * (scr_platform.h): a thin spelling over the exact kqueue syscall
 * sequences scr_net.c and scr_dgram.c inlined historically — the corpus
 * pins those units' behavior exactly, so this backend adds NO extra
 * syscalls beyond what the inline code issued, and its only state is the
 * one batch a park collected and the next drain has not yet returned:
 *
 * - watch read/write     EV_SET(fd, EVFILT_READ/WRITE, EV_ADD/EV_DELETE,
 *                        0, 0, udata) + a zero-timeout kevent, failures
 *                        ignored exactly as the units always ignored them
 *                        (EV_DELETE of a missing filter included).
 * - one-shot timer(key)  EVFILT_TIMER ident=(uintptr_t)key, EV_ADD|
 *                        EV_ONESHOT, data in milliseconds (the default
 *                        unit) — scr_net's idle-timer spelling; EV_ADD on
 *                        an armed ident re-arms, EV_DELETE of a fired one
 *                        is the ignored "may already have fired" case.
 * - forget(fd)           no syscall: kqueue drops an fd's filters when the
 *                        fd closes, and the historical code relied on
 *                        exactly that. It drops the fd's held events, as
 *                        the kernel drops its queued ones (see park).
 * - drain                kevent(NULL, 0, evs, N, {0,0}); each kevent maps
 *                        to ONE ScrPollerEvent with a single SCRP_* bit
 *                        (kqueue's separate filters never coalesce), so
 *                        dispatch order through the contract is the
 *                        kernel's delivery order, unchanged.
 * - park                 kevent(NULL, 0, held, N, timeout): the loop's
 *                        sleep and the collection in one syscall. The
 *                        batch stays HERE, in kernel delivery order, until
 *                        the next drain returns it; until then every call
 *                        that would have removed a queued kernel event
 *                        (EV_DELETE of the filter, a timer re-arm or
 *                        cancel, forget before close) removes the held
 *                        one, and an EV_ADD that replaces udata replaces
 *                        it in the held one, so a drain after a park
 *                        reports what a drain of the kernel queue would.
 *
 * No fd table lives here: kqueue keys interest by (ident, filter) and
 * carries udata per filter, so the kernel IS the table, and the held batch
 * is addressed the same way. The epoll backend (scr_loop_epoll.c) is the
 * stateful one. */
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__NetBSD__) || \
    defined(__OpenBSD__) || defined(__DragonFly__)

#include "scr_platform.h"

#include <stdint.h>
#include <stdlib.h>
#include <sys/event.h>
#include <sys/time.h>
#include <unistd.h>

enum { SCRP_BATCH = 64 };

struct ScrPoller {
  int kq;
  int nheld; /* events a park collected that no drain has returned */
  struct kevent held[SCRP_BATCH];
};

ScrPoller *scrp_poller_new(void) {
  ScrPoller *p = malloc(sizeof *p);
  if (p == NULL) return NULL;
  p->kq = kqueue();
  p->nheld = 0;
  if (p->kq < 0) {
    free(p);
    return NULL;
  }
  return p;
}

void scrp_poller_free(ScrPoller *p) {
  if (p == NULL) return;
  close(p->kq);
  free(p);
}

int scrp_poller_fd(const ScrPoller *p) { return p->kq; }

static bool scrp_kev(ScrPoller *p, uintptr_t ident, int16_t filter, uint16_t flags,
                     int64_t data, void *udata) {
  struct kevent ev;
  EV_SET(&ev, ident, filter, flags, 0, data, udata);
  struct timespec zero = {0, 0};
  return kevent(p->kq, &ev, 1, NULL, 0, &zero) == 0;
}

/* Remove the held events of (ident, filter), keeping the others in order. */
static void scrp_unhold(ScrPoller *p, uintptr_t ident, int16_t filter) {
  int kept = 0;
  for (int i = 0; i < p->nheld; i++) {
    if (p->held[i].ident == ident && p->held[i].filter == filter) continue;
    p->held[kept++] = p->held[i];
  }
  p->nheld = kept;
}

static bool scrp_watch(ScrPoller *p, int fd, int16_t filter, void *udata, bool on) {
  if (fd < 0) return true; /* the historical guard in scr_net_filter */
  if (!on) {
    scrp_unhold(p, (uintptr_t)fd, filter);
  } else {
    for (int i = 0; i < p->nheld; i++) {
      if (p->held[i].ident == (uintptr_t)fd && p->held[i].filter == filter) p->held[i].udata = udata;
    }
  }
  return scrp_kev(p, (uintptr_t)fd, filter, on ? EV_ADD : EV_DELETE, 0, udata);
}

bool scrp_watch_read(ScrPoller *p, int fd, void *udata, bool on) {
  return scrp_watch(p, fd, EVFILT_READ, udata, on);
}

bool scrp_watch_write(ScrPoller *p, int fd, void *udata, bool on) {
  return scrp_watch(p, fd, EVFILT_WRITE, udata, on);
}

void scrp_forget(ScrPoller *p, int fd) {
  /* No syscall: close(2) drops the fd's filters, which is what the inline
   * code always relied on. The held batch is not the kernel's to drop. */
  if (fd < 0) return;
  scrp_unhold(p, (uintptr_t)fd, EVFILT_READ);
  scrp_unhold(p, (uintptr_t)fd, EVFILT_WRITE);
}

bool scrp_timer_arm(ScrPoller *p, void *key, double ms, void *udata) {
  scrp_unhold(p, (uintptr_t)key, EVFILT_TIMER); /* a re-arm replaces the firing */
  return scrp_kev(p, (uintptr_t)key, EVFILT_TIMER, EV_ADD | EV_ONESHOT, (int64_t)ms, udata);
}

void scrp_timer_cancel(ScrPoller *p, void *key) {
  scrp_unhold(p, (uintptr_t)key, EVFILT_TIMER);
  /* May already have fired — the failure is ignored, as always. */
  (void)scrp_kev(p, (uintptr_t)key, EVFILT_TIMER, EV_DELETE, 0, NULL);
}

static void scrp_report(const struct kevent *evs, int n, ScrPollerEvent *out) {
  for (int i = 0; i < n; i++) {
    out[i].udata = evs[i].udata;
    out[i].events = evs[i].filter == EVFILT_TIMER   ? SCRP_TIMER
                    : evs[i].filter == EVFILT_WRITE ? SCRP_WRITABLE
                                                    : SCRP_READABLE;
  }
}

int scrp_drain(ScrPoller *p, ScrPollerEvent *out, int max) {
  if (max <= 0) return 0;
  int want = max < SCRP_BATCH ? max : SCRP_BATCH;
  if (p->nheld > 0) {
    /* The parked batch first, and alone: the kernel queue is read again by
     * the drain after it. */
    int n = p->nheld < want ? p->nheld : want;
    scrp_report(p->held, n, out);
    p->nheld -= n;
    for (int i = 0; i < p->nheld; i++) p->held[i] = p->held[n + i];
    return n;
  }
  struct kevent evs[SCRP_BATCH];
  struct timespec zero = {0, 0};
  int n = kevent(p->kq, NULL, 0, evs, want, &zero);
  if (n <= 0) return 0; /* EINTR/none: a spurious pass, as today */
  scrp_report(evs, n, out);
  return n;
}

int scrp_park(ScrPoller *p, int timeout_ms) {
  if (p->nheld > 0) return p->nheld; /* a batch is owed to the next drain */
  struct timespec ts = {timeout_ms / 1000, (long)(timeout_ms % 1000) * 1000000L};
  int n = kevent(p->kq, NULL, 0, p->held, SCRP_BATCH, timeout_ms < 0 ? NULL : &ts);
  p->nheld = n > 0 ? n : 0; /* EINTR/timeout: nothing held, the caller re-derives its deadline */
  return p->nheld;
}

#else /* !BSD */

/* Empty TU off-BSD: the epoll backend (scr_loop_epoll.c) carries the
 * Linux implementation; linking both everywhere is harmless. */
typedef int scr_loop_kqueue_unused;

#endif
