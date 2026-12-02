#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>

#include "layer_plan.h"
#include "layer_fixtures.h"

void LAYER_ENTRY(const int8_t* a, const int8_t* b, const int8_t* c,
                 LayerOutput* output);

static inline uint64_t read_cycle(void) {
  uint64_t cycle;
  asm volatile("rdcycle %0" : "=r"(cycle) : : "memory");
  return cycle;
}

int main(void) {
  _Alignas(64) static LayerOutput guarded[16 + OUTPUT_ELEMENTS + 1];
  LayerOutput* const output = guarded + 16;
  const LayerOutput guard = -105;
  uint64_t cycles[FIXTURE_COUNT];
  guarded[15] = output[OUTPUT_ELEMENTS] = guard;

  for (int test = 0; test < FIXTURE_COUNT; ++test) {
    for (int i = 0; i < OUTPUT_ELEMENTS; ++i)
      output[i] = ~expected[test][i];
    const uint64_t begin = read_cycle();
    LAYER_ENTRY(input0[test], input1[test], input2[test], output);
    cycles[test] = read_cycle() - begin;
    for (int i = 0; i < OUTPUT_ELEMENTS; ++i) {
      if (output[i] != expected[test][i]) {
        fprintf(stderr,
                "fixture %d output %d: got %" PRId32 ", expected %" PRId32 "\n",
                test, i, (int32_t)output[i], (int32_t)expected[test][i]);
        return 1;
      }
    }
    if (guarded[15] != guard || output[OUTPUT_ELEMENTS] != guard) {
      fputs("layer wrote outside the output tensor\n", stderr);
      return 1;
    }
  }
  char line[160];
  const int length = snprintf(line, sizeof(line),
      "layer cycles: %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
      cycles[0], cycles[1], cycles[2], cycles[3], cycles[4]);
  return length <= 0 || length >= (int)sizeof(line) ||
         write(STDOUT_FILENO, line, length) != length;
}
