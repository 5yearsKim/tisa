#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "include/gemmini.h"

_Static_assert(DIM == 2, "compile with the DIM=2 simulator's generated header");

#define ACC (UINT32_C(1) << 31)
#define ADD (UINT32_C(1) << 30)
#define FULL_WIDTH (UINT32_C(1) << 29)

static int8_t load_input[64] __attribute__((aligned(64)));
static int8_t load_output[8];
static int32_t acc_input[4] __attribute__((aligned(64))) = {1, 2, 3, 4};
static int32_t store_output[4][8] __attribute__((aligned(64)));
static int8_t ones[4] __attribute__((aligned(64))) = {1, 1, 1, 1};
static int32_t compute_output[4] __attribute__((aligned(64)));

static void finish(void) {
    asm volatile("fence" ::: "memory");
}

static void probe_load(int rows, int cols, int stride, int offset) {
    int8_t *src = load_input + offset;
    gemmini_extended4_config_ld(stride, MVIN_SCALE_IDENTITY, false, DIM, 0);
    gemmini_extended_mvin(src, 0, cols, rows);
    finish();
    gemmini_extended_mvin(src, 0, cols, rows);
    finish();

    // Each command in the burst writes a different local tile.
    gemmini_extended_mvin(src, 0, cols, rows);
    gemmini_extended_mvin(src, 2, cols, rows);
    gemmini_extended_mvin(src, 4, cols, rows);
    gemmini_extended_mvin(src, 6, cols, rows);
    gemmini_extended_mvin(src, 8, cols, rows);
    gemmini_extended_mvin(src, 10, cols, rows);
    gemmini_extended_mvin(src, 12, cols, rows);
    gemmini_extended_mvin(src, 14, cols, rows);
    finish();
    gemmini_config_st(cols);
    gemmini_extended_mvout(load_output, 14, cols, rows);
    finish();
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            if (load_output[row * cols + col] != src[row * stride + col]) {
                abort();
            }
        }
    }
}

static void probe_store(int rows, int cols, int stride, int offset) {
    gemmini_config_st(stride * sizeof(int32_t));
    gemmini_extended_mvout(store_output[0] + offset, ACC | FULL_WIDTH, cols, rows);
    finish();
    gemmini_extended_mvout(store_output[0] + offset, ACC | FULL_WIDTH, cols, rows);
    finish();

    gemmini_extended_mvout(store_output[0] + offset, ACC | FULL_WIDTH, cols, rows);
    gemmini_extended_mvout(store_output[1] + offset, ACC | FULL_WIDTH | 2, cols, rows);
    gemmini_extended_mvout(store_output[2] + offset, ACC | FULL_WIDTH | 4, cols, rows);
    gemmini_extended_mvout(store_output[3] + offset, ACC | FULL_WIDTH | 6, cols, rows);
    finish();
    for (int slot = 0; slot < 4; ++slot) {
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < cols; ++col) {
                if (store_output[slot][offset + row * stride + col] != acc_input[row * DIM + col]) {
                    abort();
                }
            }
        }
    }
}

static void compute(int rows, int cols, int depth, uint32_t destination, bool reuse) {
    if (reuse) {
        gemmini_extended_preload(GARBAGE_ADDR, destination, cols, depth, cols, rows);
        gemmini_extended_compute_accumulated(0, GARBAGE_ADDR, depth, rows, cols, rows);
    } else {
        gemmini_extended_preload(2, destination, cols, depth, cols, rows);
        gemmini_extended_compute_preloaded(0, GARBAGE_ADDR, depth, rows, cols, rows);
    }
}

static void probe_compute(int rows, int cols, int depth) {
    compute(rows, cols, depth, ACC, false);
    finish();
    compute(rows, cols, depth, ACC | 2, true);
    finish();
    compute(rows, cols, depth, ACC | ADD, false);
    finish();
    compute(rows, cols, depth, ACC | ADD | 2, true);
    finish();

    gemmini_config_st(cols * sizeof(int32_t));
    for (uint32_t slot = 0; slot <= 2; slot += 2) {
        gemmini_extended_mvout(compute_output, ACC | FULL_WIDTH | slot, cols, rows);
        finish();
        for (int i = 0; i < rows * cols; ++i) {
            if (compute_output[i] != 2 * depth) {
                abort();
            }
        }
    }
}

int main(void) {
    for (int i = 0; i < 64; ++i) {
        load_input[i] = i + 1;
    }
    gemmini_flush(0);
    gemmini_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0);
    for (int rows = 1; rows <= DIM; ++rows) {
        for (int cols = 1; cols <= DIM; ++cols) {
            for (int stride = cols; stride <= 4; ++stride) {
                for (int offset = 0; offset <= 1; ++offset) {
                    probe_load(rows, cols, stride, offset);
                }
            }
        }
    }

    gemmini_extended4_config_ld(sizeof(int32_t) * DIM, MVIN_SCALE_IDENTITY, false, DIM, 0);
    for (int tile = 0; tile < 4; ++tile) {
        gemmini_extended_mvin(acc_input, ACC | (tile * DIM), DIM, DIM);
    }
    finish();
    for (int rows = 1; rows <= DIM; ++rows) {
        for (int cols = 1; cols <= DIM; ++cols) {
            for (int stride = cols; stride <= 4; ++stride) {
                for (int offset = 0; offset <= 1; ++offset) {
                    probe_store(rows, cols, stride, offset);
                }
            }
        }
    }

    gemmini_extended4_config_ld(DIM, MVIN_SCALE_IDENTITY, false, DIM, 0);
    gemmini_extended_mvin(ones, 0, DIM, DIM);
    gemmini_extended_mvin(ones, DIM, DIM, DIM);
    finish();
    for (int rows = 1; rows <= DIM; ++rows) {
        for (int cols = 1; cols <= DIM; ++cols) {
            for (int depth = 1; depth <= DIM; ++depth) {
                probe_compute(rows, cols, depth);
            }
        }
    }
    puts("Gemmini timing probes passed");
    return 0;
}
