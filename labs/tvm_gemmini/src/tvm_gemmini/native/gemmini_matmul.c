#include "include/gemmini.h"

_Static_assert(DIM == 2, "Use the DIM=2 Gemmini parameter header");
_Static_assert(__builtin_types_compatible_p(elem_t, int8_t),
               "Gemmini must accept signed int8 elements");
_Static_assert(__builtin_types_compatible_p(acc_t, int32_t),
               "Gemmini must have a signed int32 accumulator");

void gemmini_matmul_2x2(const int8_t* a, const int8_t* b, int32_t* c) {
  const uint32_t a_row = 0;
  const uint32_t b_row = DIM;
  // Bit 31 selects accumulator row zero. Bit 29 requests full-width reads.
  const uint32_t accumulator = UINT32_C(1) << (ADDR_LEN - 1);
  const uint32_t full_width = UINT32_C(1) << (ADDR_LEN - 3);

  gemmini_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0);
  gemmini_config_ld(DIM * sizeof(elem_t));
  gemmini_config_st(DIM * sizeof(acc_t));
  gemmini_mvin(a, a_row);
  gemmini_mvin(b, b_row);
  gemmini_preload(b_row, accumulator);
  gemmini_compute_preloaded(a_row, GARBAGE_ADDR);
  gemmini_mvout(c, accumulator | full_width);
  // The memory clobber also orders CPU accesses across inlined RoCC commands.
  asm volatile("fence" ::: "memory");
}
