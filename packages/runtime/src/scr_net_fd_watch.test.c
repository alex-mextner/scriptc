#undef NDEBUG
#define _GNU_SOURCE 1
#include "scr_runtime.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/event.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#endif

/* The net unit's caller-owned descriptor watch (scr_net.h: ScrNetFdWatch),
 * through its contract alone and on kernel descriptors, driven by the real
 * loop: every wait below is scr_loop_run's sleep on the unit's poller, ended
 * by the descriptor becoming readable. Nothing here reads a clock. */

static void pair(int sv[2]) {
  assert(socketpair(AF_UNIX, SOCK_DGRAM, 0, sv) == 0);
  for (int i = 0; i < 2; i++) assert(fcntl(sv[i], F_SETFL, O_NONBLOCK) == 0);
}

static void put(int fd) {
  char byte = 'x';
  assert(send(fd, &byte, 1, 0) == 1);
}

/* The owner's drain: false when the descriptor held nothing. */
static bool take(int fd) {
  char byte;
  ssize_t n = recv(fd, &byte, 1, 0);
  assert(n == 1 || (n < 0 && errno == EAGAIN));
  return n == 1;
}

static void run(void) {
  assert(!scr_loop_run(NULL));
  assert(!scr_exc_pending());
}

typedef struct {
  ScrNetFdWatch *w;
  int fd;
  int calls;
  int leave; /* reports to leave undrained before draining and disarming */
} Wake;

static void wake_ready(void *ctx) {
  Wake *k = (Wake *)ctx;
  k->calls++;
  if (k->leave > 0) {
    k->leave--;
    return;
  }
  assert(take(k->fd));
  scr_net_fd_watch_disarm(k->w);
}

static void *writer(void *fd) {
  put(*(int *)fd);
  return NULL;
}

/* Readable before the loop first sleeps, and readable only once the loop
 * is asleep (or about to be: either order ends the sleep). */
static void a_readable_descriptor_ends_the_sleep(void) {
  int sv[2];
  pair(sv);
  Wake k = {.fd = sv[0]};
  k.w = scr_net_fd_watch_new(wake_ready, &k);
  assert(k.w != NULL);

  put(sv[1]);
  assert(scr_net_fd_watch_arm(k.w, sv[0]));
  assert(scr_net_fd_watch_arm(k.w, sv[0])); /* the goal already holds */
  run();
  assert(k.calls == 1);

  /* The same token, armed again. */
  assert(scr_net_fd_watch_arm(k.w, sv[0]));
  pthread_t thread;
  assert(pthread_create(&thread, NULL, writer, &sv[1]) == 0);
  run();
  assert(pthread_join(thread, NULL) == 0);
  assert(k.calls == 2);

  scr_net_fd_watch_disarm(k.w); /* twice is nothing */
  scr_net_fd_watch_free(k.w);
  close(sv[0]);
  close(sv[1]);
  puts("a readable descriptor ends the sleep, before or after it begins");
}

/* An owner that does not drain is called again: the registration is the
 * kernel's level, not an edge the unit could lose. */
static void an_undrained_descriptor_is_reported_again(void) {
  int sv[2];
  pair(sv);
  Wake k = {.fd = sv[0], .leave = 3};
  k.w = scr_net_fd_watch_new(wake_ready, &k);
  put(sv[1]);
  assert(scr_net_fd_watch_arm(k.w, sv[0]));
  run();
  assert(k.calls == 4);
  assert(!take(sv[0]));
  scr_net_fd_watch_free(k.w);
  close(sv[0]);
  close(sv[1]);
  puts("an undrained descriptor is reported again");
}

/* Closing the watch must unregister, not close the caller's descriptor.
 * Keep another registration alive so any report of the closed watch would
 * still be collected by the real loop. */
static void a_closed_watch_leaves_its_descriptor_open_and_unwatched(void) {
  int closed[2], live[2];
  pair(closed);
  pair(live);
  Wake a = {.fd = closed[0]}, b = {.fd = live[0]};
  a.w = scr_net_fd_watch_new(wake_ready, &a);
  b.w = scr_net_fd_watch_new(wake_ready, &b);
  assert(scr_net_fd_watch_arm(a.w, closed[0]));
  assert(scr_net_fd_watch_arm(b.w, live[0]));
  scr_net_fd_watch_free(a.w);
  put(closed[1]);
  put(live[1]);
  run();
  assert(a.calls == 0 && b.calls == 1);
  assert(take(closed[0]));
  scr_net_fd_watch_free(b.w);
  close(closed[0]);
  close(closed[1]);
  close(live[0]);
  close(live[1]);
  puts("a closed watch leaves its descriptor open and unwatched");
}

/* Two watchers ready in one batch. Whichever runs first stops the other,
 * closes its descriptor, gives that number to a new descriptor that is not
 * readable and arms the other's own token on it. The batch's report for
 * that number is the closed registration's: the token must not get it.
 *
 * The new descriptor's one message is sent from a later batch (a third
 * watcher the winner makes ready, which also frees itself in its callback),
 * so the stale report is judged before any message exists. */
typedef struct Rival {
  ScrNetFdWatch *w;
  struct Rival *other;
  int fd;
  int calls, empty;
  bool reborn;
} Rival;

typedef struct {
  ScrNetFdWatch *w;
  int fd;
  int target; /* where to send the reborn watcher's message */
  int calls;
} Courier;

static Courier courier;
static int spare[2], relay[2];

static void courier_ready(void *ctx) {
  Courier *k = (Courier *)ctx;
  k->calls++;
  assert(take(k->fd));
  put(k->target);
  scr_net_fd_watch_free(k->w); /* its own token, inside its own callback */
}

static void rival_ready(void *ctx) {
  Rival *r = (Rival *)ctx;
  r->calls++;
  if (!take(r->fd)) {
    r->empty++;
    return;
  }
  scr_net_fd_watch_disarm(r->w);
  if (r->reborn) return;
  Rival *o = r->other;
  int number = o->fd;
  scr_net_fd_watch_disarm(o->w); /* before close(2) */
  close(number);
  pair(spare);
  if (spare[0] != number) { /* else the kernel already reused the number */
    assert(dup2(spare[0], number) == number);
    close(spare[0]);
  }
  o->reborn = true;
  assert(scr_net_fd_watch_arm(o->w, number));
  pair(relay);
  courier = (Courier){.fd = relay[0], .target = spare[1]};
  courier.w = scr_net_fd_watch_new(courier_ready, &courier);
  put(relay[1]);
  assert(scr_net_fd_watch_arm(courier.w, relay[0]));
}

static void a_report_of_a_closed_registration_reaches_nobody(void) {
  int a[2], b[2];
  pair(a);
  pair(b);
  Rival ra = {.fd = a[0]}, rb = {.fd = b[0]};
  ra.other = &rb;
  rb.other = &ra;
  ra.w = scr_net_fd_watch_new(rival_ready, &ra);
  rb.w = scr_net_fd_watch_new(rival_ready, &rb);
  put(a[1]);
  put(b[1]);
  assert(scr_net_fd_watch_arm(ra.w, a[0]));
  assert(scr_net_fd_watch_arm(rb.w, b[0]));
  run();
  Rival *reborn = ra.reborn ? &ra : &rb;
  Rival *winner = reborn->other;
  assert(!winner->reborn && winner->calls == 1 && winner->empty == 0);
  assert(reborn->calls == 1 && reborn->empty == 0);
  assert(courier.calls == 1);
  scr_net_fd_watch_free(ra.w);
  scr_net_fd_watch_free(rb.w);
  close(winner->fd);
  close(reborn->fd);
  close(a[1]);
  close(b[1]);
  close(spare[1]);
  close(relay[0]);
  close(relay[1]);
  puts("a report of a closed registration reaches nobody");
}

/* A process exit is its own descriptor: a pidfd on Linux, a kqueue holding
 * a NOTE_EXIT filter on macOS. The child is killed, runs no handler and
 * never writes the wake pair its parent also watches. */
typedef struct {
  ScrNetFdWatch *w, *wake;
  int fd;
  int calls;
} Exit;

static void exit_ready(void *ctx) {
  Exit *x = (Exit *)ctx;
  x->calls++;
#if defined(__APPLE__)
  struct kevent ev;
  struct timespec now = {0, 0};
  assert(kevent(x->fd, NULL, 0, &ev, 1, &now) == 1);
  assert(ev.filter == EVFILT_PROC && (ev.fflags & NOTE_EXIT) != 0);
#endif
  scr_net_fd_watch_disarm(x->w);
  scr_net_fd_watch_disarm(x->wake);
}

static void a_killed_peer_is_seen_without_a_wake(void) {
#if defined(__APPLE__) || defined(__linux__)
  int sv[2], hold[2];
  pair(sv);
  assert(pipe(hold) == 0);
  pid_t child = fork();
  assert(child >= 0);
  if (child == 0) {
    char byte;
    close(hold[1]);
    (void)read(hold[0], &byte, 1); /* never written: the child only dies */
    _exit(0);
  }
  close(hold[0]);
  Exit x = {0};
#if defined(__APPLE__)
  x.fd = kqueue();
  assert(x.fd >= 0);
  struct kevent reg;
  EV_SET(&reg, child, EVFILT_PROC, EV_ADD | EV_ONESHOT, NOTE_EXIT, 0, NULL);
  assert(kevent(x.fd, &reg, 1, NULL, 0, NULL) == 0);
#else
  x.fd = (int)syscall(SYS_pidfd_open, child, 0);
  assert(x.fd >= 0);
#endif
  Wake k = {.fd = sv[0]};
  k.w = scr_net_fd_watch_new(wake_ready, &k);
  x.w = scr_net_fd_watch_new(exit_ready, &x);
  x.wake = k.w;
  assert(scr_net_fd_watch_arm(k.w, sv[0]));
  assert(scr_net_fd_watch_arm(x.w, x.fd));
  assert(kill(child, SIGKILL) == 0);
  run();
  assert(x.calls == 1 && k.calls == 0);
  int status;
  assert(waitpid(child, &status, 0) == child);
  assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL);
  scr_net_fd_watch_free(x.w);
  scr_net_fd_watch_free(k.w);
  close(x.fd);
  close(hold[1]);
  close(sv[0]);
  close(sv[1]);
#endif
  puts("a killed peer is seen without a wake");
}

int main(void) {
  scr_init();
  a_readable_descriptor_ends_the_sleep();
  an_undrained_descriptor_is_reported_again();
  a_closed_watch_leaves_its_descriptor_open_and_unwatched();
  a_report_of_a_closed_registration_reaches_nobody();
  a_killed_peer_is_seen_without_a_wake();
  return 0;
}