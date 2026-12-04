"""State for the 2 x 2 weight-stationary Gemmini example."""

import tisa


@tisa.state
class GemminiState:
    dram_i8: tisa.i8[32]
    dram_i32: tisa.i32[16]
    spad: tisa.i8[8, 2, 2]
    acc: tisa.i32[4, 2, 2]
    weights: tisa.i8[1, 2, 2]
    preload_b: tisa.i32[1]
    load_stride: tisa.i32[3]
    accumulate: tisa.i32[1]
