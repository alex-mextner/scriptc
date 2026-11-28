#undef NDEBUG
#define _GNU_SOURCE 1
#include "scr_platform.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

/* The poller's park (scr_platform.h), through the contract alone, so the
 * same program holds for the kqueue and the epoll backend: a park is the
 * sleep and the collection in one call, its batch is returned once by the
 * next drain, and until then the batch follows the registrations. */

static int tag_a, tag_b, tag_c, timer_key;

static void pair(int sv[2]) {
  assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
  for (int i = 0; i < 2; i++) assert(fcntl(sv[i], F_SETFL, O_NONBLOCK) == 0);
}

static void put(int fd) {
  char byte = 'x';
  assert(write(fd, &byte, 1) == 1);
}

static bool reported(const ScrPollerEvent *evs, int n, const void *udata, unsigned bit) {
  for (int i = 0; i < n; i++) {
    if (evs[i].udata == udata && (evs[i].events & bit) != 0) return true;
  }
  return false;
}

static void *writer(void *fd) {
  put(*(int *)fd);
  return NULL;
}

int main(void) {
  ScrPoller *p = scrp_poller_new();
  assert(p != NULL);
  ScrPollerEvent evs[8];
  int a[2], b[2];
  pair(a);
  pair(b);
  assert(scrp_watch_read(p, a[0], &tag_a, true));
  assert(scrp_watch_read(p, b[0], &tag_b, true));

  /* Nothing ready: the deadline ends the park and nothing is held. */
  assert(scrp_park(p, 1) == 0);
  assert(scrp_drain(p, evs, 8) == 0);

  /* Arrival before the park: it returns at once, and the batch is the next
   * drain's, once. */
  put(a[1]);
  assert(scrp_park(p, -1) == 1);
  assert(scrp_park(p, -1) == 1); /* a held batch is not waited on again */
  int n = scrp_drain(p, evs, 8);
  assert(n == 1 && reported(evs, n, &tag_a, SCRP_READABLE));
  char byte;
  assert(read(a[0], &byte, 1) == 1);
  assert(scrp_drain(p, evs, 8) == 0);

  /* Arrival around the park, from another thread, in whichever order the
   * scheduler picks: the park ends with the event either way. */
  pthread_t thread;
  assert(pthread_create(&thread, NULL, writer, &a[1]) == 0);
  assert(scrp_park(p, -1) == 1);
  assert(pthread_join(thread, NULL) == 0);
  n = scrp_drain(p, evs, 8);
  assert(n == 1 && reported(evs, n, &tag_a, SCRP_READABLE));
  assert(read(a[0], &byte, 1) == 1);

  /* Two sources ready at once are one batch, both reported. */
  put(a[1]);
  put(b[1]);
  assert(scrp_park(p, -1) == 2);
  n = scrp_drain(p, evs, 8);
  assert(n == 2 && reported(evs, n, &tag_a, SCRP_READABLE) && reported(evs, n, &tag_b, SCRP_READABLE));

  /* A held report whose condition was consumed in between is still
   * delivered, and the fd answers EAGAIN: readiness is advisory. */
  assert(scrp_park(p, -1) == 2);
  assert(read(a[0], &byte, 1) == 1);
  n = scrp_drain(p, evs, 8);
  assert(n == 2 && reported(evs, n, &tag_a, SCRP_READABLE));
  assert(read(a[0], &byte, 1) == -1 && errno == EAGAIN);
  n = scrp_drain(p, evs, 8);
  assert(n == 1 && reported(evs, n, &tag_b, SCRP_READABLE)); /* the level is read again */

  /* Unwatching a held direction removes its report. */
  assert(scrp_park(p, -1) == 1);
  assert(scrp_watch_read(p, b[0], &tag_b, false));
  assert(scrp_drain(p, evs, 8) == 0);
  assert(scrp_watch_read(p, b[0], &tag_b, true));

  /* A watch that replaces udata replaces it in a held report. */
  assert(scrp_park(p, -1) == 1);
  assert(scrp_watch_read(p, b[0], &tag_c, true));
  n = scrp_drain(p, evs, 8);
  assert(n == 1 && reported(evs, n, &tag_c, SCRP_READABLE) && !reported(evs, n, &tag_b, SCRP_READABLE));

  /* The fd closes while its report is held, and its number is reused: the
   * old report never reaches the new registration's dispatch. */
  assert(scrp_park(p, -1) == 1);
  int closed = b[0];
  scrp_forget(p, closed);
  close(closed);
  int c[2];
  pair(c);
  int reused = c[0] == closed ? c[0] : dup2(c[0], closed);
  assert(reused == closed);
  assert(scrp_watch_read(p, reused, &tag_a, true));
  assert(scrp_drain(p, evs, 8) == 0);
  scrp_forget(p, reused);

  /* A fired timer held by a park is not delivered once cancelled, and is
   * delivered once, at its new deadline, when re-armed. */
  assert(scrp_timer_arm(p, &timer_key, 1, &timer_key));
  assert(scrp_park(p, -1) == 1);
  scrp_timer_cancel(p, &timer_key);
  assert(scrp_drain(p, evs, 8) == 0);
  assert(scrp_timer_arm(p, &timer_key, 1, &timer_key));
  assert(scrp_park(p, -1) == 1);
  assert(scrp_timer_arm(p, &timer_key, 1, &timer_key));
  assert(scrp_drain(p, evs, 8) == 0);
  assert(scrp_park(p, -1) == 1);
  n = scrp_drain(p, evs, 8);
  assert(n == 1 && reported(evs, n, &timer_key, SCRP_TIMER));

  /* A park while a batch is owed keeps it: a one-shot timer collected once
   * exists nowhere else, so a second collection must not replace it. */
  assert(scrp_timer_arm(p, &timer_key, 1, &timer_key));
  assert(scrp_park(p, -1) == 1);
  put(a[1]);
  assert(scrp_park(p, -1) == 1);
  n = scrp_drain(p, evs, 8);
  assert(n == 1 && reported(evs, n, &timer_key, SCRP_TIMER));
  n = scrp_drain(p, evs, 8);
  assert(n == 1 && reported(evs, n, &tag_a, SCRP_READABLE));
  assert(read(a[0], &byte, 1) == 1);
  assert(scrp_park(p, 1) == 0);

  scrp_poller_free(p);
  puts("a park's batch is drained once and follows the registrations");
  return 0;
}