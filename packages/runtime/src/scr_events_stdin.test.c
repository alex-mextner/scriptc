#undef NDEBUG
#define _XOPEN_SOURCE 700
#include "scr_runtime.h"

#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Regression tests for process.stdin event-loop termination and readiness:
 * - /dev/null on fd 0 (macOS poll(2) reports POLLNVAL) must observe EOF and
 *   exit without spinning.
 * - Closed fd 0 (POSIX poll(2) reports POLLNVAL) must observe EBADF and end
 *   without spinning.
 * - Real pipes closed before or after data delivery must deliver EOF cleanly
 *   and exit in bounded turns.
 * - Paused for-await waiters and buffered-EOF-then-resume must deliver data
 *   and EOF without re-polling an already-ended fd 0. */

static size_t turn_count = 0;
static size_t data_calls = 0;
static size_t data_bytes = 0;
static char data_buf[128];
static size_t end_calls = 0;
static size_t err_calls = 0;
static int close_on_data_fd = -1;

static void count_turn(void) { turn_count++; }

static void on_data_cb(ScrClosure *cb, ScrBytes *chunk) {
  (void)cb;
  data_calls++;
  if (chunk->len > 0 && data_bytes + chunk->len <= sizeof data_buf) {
    memcpy(data_buf + data_bytes, chunk->data, chunk->len);
  }
  data_bytes += chunk->len;
  if (close_on_data_fd >= 0) {
    close(close_on_data_fd);
    close_on_data_fd = -1;
  }
  scr_bytes_release(chunk);
}

static void on_end_cb(ScrClosure *cb) {
  (void)cb;
  end_calls++;
}

static void on_err_cb(ScrClosure *cb, ScrStr *msg) {
  (void)cb;
  assert(msg != NULL && msg->len > 0);
  err_calls++;
}

static void attach_basic_listeners(bool with_error) {
  scr_stdin_on_data(scr_closure_new((void *)&on_data_cb, 0), &scr_stdin_data_thunk_bytes, false);
  scr_stdin_on_end(scr_closure_new((void *)&on_end_cb, 0), false);
  if (with_error) {
    scr_stdin_on_error(scr_closure_new((void *)&on_err_cb, 0), &on_err_cb, false);
  }
}

static void run_devnull(void) {
  int fd = open("/dev/null", O_RDONLY);
  assert(fd >= 0);
  assert(dup2(fd, 0) == 0);
  if (fd != 0) close(fd);

  attach_basic_listeners(true);
  assert(!scr_loop_run(NULL) && !scr_exc_pending());
  assert(data_calls == 0);
  assert(err_calls == 0);
  assert(end_calls == 1);
  assert(scr_stdin_ended());
  assert(turn_count == 0);
  puts("devnull: ok");
}

static void run_closed_fd(bool with_error) {
  assert(close(0) == 0);

  attach_basic_listeners(with_error);
  assert(!scr_loop_run(NULL) && !scr_exc_pending());
  assert(data_calls == 0);
  if (with_error) {
    assert(err_calls == 1);
    assert(end_calls == 0);
  } else {
    assert(err_calls == 0);
    assert(end_calls == 1);
  }
  assert(scr_stdin_ended());
  assert(turn_count == 0);
  puts(with_error ? "closed-fd-error: ok" : "closed-fd: ok");
}

static void run_pipe_eof(void) {
  int pfd[2];
  assert(pipe(pfd) == 0);
  assert(close(pfd[1]) == 0);
  assert(dup2(pfd[0], 0) == 0);
  if (pfd[0] != 0) close(pfd[0]);

  attach_basic_listeners(true);
  assert(!scr_loop_run(NULL) && !scr_exc_pending());
  assert(data_calls == 0);
  assert(err_calls == 0);
  assert(end_calls == 1);
  assert(scr_stdin_ended());
  assert(turn_count == 0);
  puts("pipe-eof: ok");
}

static void run_pipe_data_then_eof(void) {
  int pfd[2];
  assert(pipe(pfd) == 0);
  assert(write(pfd[1], "hello", 5) == 5);
  assert(dup2(pfd[0], 0) == 0);
  if (pfd[0] != 0) close(pfd[0]);
  close_on_data_fd = pfd[1];

  attach_basic_listeners(true);
  assert(!scr_loop_run(NULL) && !scr_exc_pending());
  assert(close_on_data_fd == -1);
  assert(data_calls == 1);
  assert(data_bytes == 5 && memcmp(data_buf, "hello", 5) == 0);
  assert(err_calls == 0);
  assert(end_calls == 1);
  assert(scr_stdin_ended());
  assert(turn_count <= 2);
  puts("pipe-data-then-eof: ok");
}

static void run_paused_for_await(void) {
  int pfd[2];
  assert(pipe(pfd) == 0);
  assert(write(pfd[1], "hi", 2) == 2);
  assert(close(pfd[1]) == 0);
  assert(dup2(pfd[0], 0) == 0);
  if (pfd[0] != 0) close(pfd[0]);

  scr_stdin_pause();
  assert(scr_stdin_is_paused());

  ScrPromise *first = scr_stdin_next_chunk();
  assert(!scr_loop_run(NULL) && !scr_exc_pending());
  ScrBytes *chunk = (ScrBytes *)scr_promise_payload_ref(first);
  assert(chunk != NULL && chunk->len == 2 && memcmp(chunk->data, "hi", 2) == 0);
  scr_bytes_release(chunk);
  scr_promise_release(first);

  ScrPromise *second = scr_stdin_next_chunk();
  assert(!scr_loop_run(NULL) && !scr_exc_pending());
  ScrBytes *done = (ScrBytes *)scr_promise_payload_ref(second);
  assert(done != NULL && done->len == 0);
  scr_bytes_release(done);
  scr_promise_release(second);

  assert(scr_stdin_ended());
  assert(turn_count <= 2);
  puts("paused-for-await: ok");
}

static void run_buffered_eof_resume(void) {
  int pfd[2];
  assert(pipe(pfd) == 0);
  assert(write(pfd[1], "buf", 3) == 3);
  assert(close(pfd[1]) == 0);
  assert(dup2(pfd[0], 0) == 0);
  if (pfd[0] != 0) close(pfd[0]);

  scr_stdin_pause();
  /* Trigger read-ahead while paused; reads data + EOF into the buffer. */
  assert(scr_stdin_read_bytes(true, 0.0) == NULL);
  assert(!scr_loop_run(NULL) && !scr_exc_pending());
  assert(scr_stdin_readable_length() == 3);
  assert(!scr_stdin_ended());
  size_t turns_before = turn_count;
  assert(turns_before <= 2);

  /* Close fd 0 to prove buffered delivery and EOF never touch fd 0 again. */
  assert(close(0) == 0);

  attach_basic_listeners(true);
  scr_stdin_resume();
  assert(!scr_loop_run(NULL) && !scr_exc_pending());
  assert(data_calls == 1);
  assert(data_bytes == 3 && memcmp(data_buf, "buf", 3) == 0);
  assert(err_calls == 0);
  assert(end_calls == 1);
  assert(scr_stdin_ended());
  assert(turn_count - turns_before <= 2);
  puts("buffered-eof-resume: ok");
}

int main(int argc, char **argv) {
  assert(argc == 2);
  scr_events_install();
  scr_loop_set_metrics_hooks(count_turn, NULL);
  if (strcmp(argv[1], "devnull") == 0) run_devnull();
  else if (strcmp(argv[1], "closed-fd") == 0) run_closed_fd(false);
  else if (strcmp(argv[1], "closed-fd-error") == 0) run_closed_fd(true);
  else if (strcmp(argv[1], "pipe-eof") == 0) run_pipe_eof();
  else if (strcmp(argv[1], "pipe-data-then-eof") == 0) run_pipe_data_then_eof();
  else if (strcmp(argv[1], "paused-for-await") == 0) run_paused_for_await();
  else if (strcmp(argv[1], "buffered-eof-resume") == 0) run_buffered_eof_resume();
  else return 2;
  return 0;
}
