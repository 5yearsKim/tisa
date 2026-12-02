#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#ifndef GEMMINI_M
#error Set GEMMINI_M, GEMMINI_K and GEMMINI_N to the exported kernel shape.
#endif

#if defined(GEMMINI_ADD) && !defined(GEMMINI_HOST_ADD)
void tisa_matmul_add(const int8_t* a, const int8_t* b, int32_t* c,
                     const int32_t* d);
#else
void tisa_matmul(const int8_t* a, const int8_t* b, int32_t* c);
#endif

#ifdef GEMMINI_ADD
static int32_t addend(int i, int trial) {
  if (trial < 2) return i % 2 ? INT32_MIN + i : INT32_MAX - i;
  const int value = (i + 3) * (trial + 17) * 257;
  return i % 2 ? -value : value;
}
#endif

static inline uint64_t read_cycle(void) {
  uint64_t cycle;
  asm volatile("rdcycle %0" : "=r"(cycle) : : "memory");
  return cycle;
}

int main(void) {
  _Alignas(64) static int8_t a[GEMMINI_M * GEMMINI_K];
  _Alignas(64) static int8_t b[GEMMINI_K * GEMMINI_N];
  _Alignas(64) static int32_t guarded[16 + GEMMINI_M * GEMMINI_N + 1];
#ifdef GEMMINI_ADD
  _Alignas(64) static int32_t d[GEMMINI_M * GEMMINI_N];
#endif
  int32_t* const c = guarded + 16;
  const int32_t guard = 0x12345678;
  uint64_t cycles[8];

  guarded[15] = c[GEMMINI_M * GEMMINI_N] = guard;
  for (int trial = 0; trial < 8; ++trial) {
    // Change the inputs on each call to check that no tiles leak between calls.
    for (int i = 0; i < GEMMINI_M * GEMMINI_K; ++i)
      a[i] = (i * 31 + trial * 11) % 255 - 127;
    for (int i = 0; i < GEMMINI_K * GEMMINI_N; ++i)
      b[i] = (i * 17 + trial * 13 + 63) % 255 - 127;
    for (int i = 0; i < GEMMINI_M * GEMMINI_N; ++i)
      c[i] = guard;
#ifdef GEMMINI_ADD
    for (int i = 0; i < GEMMINI_M * GEMMINI_N; ++i)
      d[i] = addend(i, trial);
#endif
    const uint64_t start = read_cycle();
#if defined(GEMMINI_ADD) && !defined(GEMMINI_HOST_ADD)
    tisa_matmul_add(a, b, c, d);
#else
    tisa_matmul(a, b, c);
#endif
#ifdef GEMMINI_HOST_ADD
    for (int i = 0; i < GEMMINI_M * GEMMINI_N; ++i) {
      const uint32_t sum = (uint32_t)c[i] + (uint32_t)d[i];
      memcpy(&c[i], &sum, sizeof(sum));
    }
#endif
    cycles[trial] = read_cycle() - start;

    for (int i = 0; i < GEMMINI_M; ++i) {
      for (int j = 0; j < GEMMINI_N; ++j) {
#ifdef GEMMINI_ADD
        const int index = i * GEMMINI_N + j;
        uint32_t expected = (uint32_t)addend(index, trial);
        if (d[index] != addend(index, trial)) {
          fputs("kernel modified D\n", stderr);
          return 1;
        }
#else
        int32_t expected = 0;
#endif
        for (int k = 0; k < GEMMINI_K; ++k)
          expected += (int32_t)a[i * GEMMINI_K + k] * b[k * GEMMINI_N + j];
#ifdef GEMMINI_ADD
        if ((uint32_t)c[index] != expected) {
          fprintf(stderr,
                  "trial %d C[%d,%d] = 0x%08" PRIx32 ", expected 0x%08" PRIx32 "\n",
                  trial, i, j, (uint32_t)c[index], expected);
          return 1;
        }
#else
        if (c[i * GEMMINI_N + j] != expected) {
          fprintf(stderr,
                  "trial %d C[%d,%d] = %" PRId32 ", expected %" PRId32 "\n",
                  trial, i, j, c[i * GEMMINI_N + j], expected);
          return 1;
        }
#endif
      }
    }
    if (guarded[15] != guard || c[GEMMINI_M * GEMMINI_N] != guard) {
      fputs("kernel wrote outside C\n", stderr);
      return 1;
    }
  }
  char line[192];
  const int length = snprintf(
      line, sizeof(line),
      "kernel cycles: %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64
      " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
      cycles[0], cycles[1], cycles[2], cycles[3],
      cycles[4], cycles[5], cycles[6], cycles[7]);
  return length <= 0 || length >= (int)sizeof(line) ||
         write(STDOUT_FILENO, line, length) != length;
}
