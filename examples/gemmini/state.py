"""State for the 2 x 2 weight-stationary Gemmini example."""

import tisa

TILE_SIZE = 2
SPAD_SLOTS = 8
ACC_SLOTS = 4
# Local addresses count rows, and each tile slot occupies TILE_SIZE rows.
SLOT_STRIDES = {"spad": TILE_SIZE, "acc": TILE_SIZE}

# Gemmini local addresses count rows. The high bits select accumulator behavior.
ACC = 1 << 31
ACCUMULATE = 1 << 30
FULL_WIDTH = 1 << 29
GARBAGE = 0xFFFF_FFFF


@tisa.state
class GemminiState:
    dram_i8: tisa.i8[32]
    dram_i32: tisa.i32[16]
    spad: tisa.i8[SPAD_SLOTS, TILE_SIZE, TILE_SIZE]
    acc: tisa.i32[ACC_SLOTS, TILE_SIZE, TILE_SIZE]
    weights: tisa.i8[1, TILE_SIZE, TILE_SIZE]
    preload_weights: tisa.i8[1, TILE_SIZE, TILE_SIZE]
    output_row: tisa.i32[1]
    output_rows: tisa.i32[1]
    output_cols: tisa.i32[1]
    output_mode: tisa.i32[1]
    load_stride: tisa.i32[3]
    accumulate: tisa.i32[1]
    # Programmed fields of the LoopConv slot being configured.
    conv_in_rows: tisa.i32[1]
    conv_out_rows: tisa.i32[1]
    conv_pool_out_cols: tisa.i32[1]
    conv_tile_kernel: tisa.i32[1]
    conv_kernel_dilation: tisa.i32[1]
    conv_out_cols: tisa.i32[1]
    conv_kernel_dim: tisa.i32[1]
    conv_in_cols: tisa.i32[1]
    conv_weights_addr: tisa.i32[1]
    conv_output_addr: tisa.i32[1]
    conv_input_addr: tisa.i32[1]
