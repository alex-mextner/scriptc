#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Four 16-byte slots a handle names. A view of a slot stays valid until
 * bv_free clears the slot and frees the handle, as a locked-memory leaf
 * zeroizes and unlocks its pages. */
static uint8_t slots[4][16];
static int live[4];

int32_t bv_open(uint8_t fill) {
  for (int32_t handle = 0; handle < 4; handle++) {
    if (live[handle]) continue;
    live[handle] = 1;
    memset(slots[handle], fill, sizeof slots[handle]);
    return handle;
  }
  return -1;
}

uint8_t *bv_view(int32_t handle, size_t *len) {
  if (handle < 0 || handle >= 4 || !live[handle]) return NULL;
  *len = sizeof slots[handle];
  return slots[handle];
}

void bv_free(int32_t handle) {
  if (handle < 0 || handle >= 4 || !live[handle]) return;
  memset(slots[handle], 0, sizeof slots[handle]);
  live[handle] = 0;
}

double bv_sum(const uint8_t *data, size_t len) {
  double sum = 0;
  for (size_t i = 0; i < len; i++) sum += data[i];
  return sum;
}

void bv_fill(uint8_t *data, size_t len, uint8_t value) { memset(data, value, len); }
