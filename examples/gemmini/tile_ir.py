"""Vendor-defined tile IR for the 2 x 2 Gemmini target.

The companion schedule is in `schedule_tile_ir.py`.

In a rule, a view exposes its bank, active shape, and physical layout. The
local views below start at a slot boundary and expose a slot index. DRAM
views have contiguous columns and expose their start address and row stride
in bytes. A move into a scratchpad slot owns the full slot, including padding.
"""

import tisa

from .instructions import gemmini
from .state import ACC, ACCUMULATE, GARBAGE, TILE_SIZE

s = gemmini.locations
R, D, Q = tisa.dims("R D Q")


# Bind the local name to the active rectangle at dst after the load.
# dst supplies the slot and src supplies the dtype and logical shape.
@gemmini.tile_ir(pattern="load(src, dst=dst)")
def load_tile(
    src: tisa.i8[R, D] @ s.dram_i8, *, dst: tisa.i8[R, D] @ s.spad
) -> tisa.i8[R, D] @ s.spad:
    rows, cols = src.shape
    gemmini.config_mvin(src.byte_strides[0], 0)
    gemmini.mvin(src.byte_address, dst.slot, rows, cols, 0)
    return dst


@gemmini.tile_ir(pattern="store(src, dst=dst)")
def store_tile(
    src: tisa.i32[R, Q] @ s.acc, *, dst: tisa.i32[R, Q] @ s.dram_i32
) -> None:
    rows, cols = src.shape
    gemmini.mvout(dst.byte_address, dst.byte_strides[0], src.slot, rows, cols)


def emit_product(
    a: tisa.i8[R, D] @ s.spad,
    b: tisa.i8[D, Q] @ (s.spad | s.weights),
    dst_addr: tisa.u32,
) -> None:
    rows, depth = a.shape
    _, cols = b.shape
    # The matched operand's bank is known during expansion.
    if b.bank == s.spad:
        gemmini.matmul_preload(b.slot * TILE_SIZE, depth, cols, dst_addr, rows, cols)
        gemmini.matmul_compute_preloaded(a.slot, depth, rows=rows, cols=cols)
    else:
        # Configure the new output tile and reuse the array's current weights.
        gemmini.matmul_preload(GARBAGE, depth, cols, dst_addr, rows, cols)
        gemmini.matmul_compute_accumulated(a.slot, depth, rows=rows, cols=cols)


# The typed left-hand operand dst must resolve to an existing accumulator
# view. Assignment overwrites its active region and += adds to that region.
@gemmini.tile_ir(pattern="dst = matmul(a, b)")
def matmul_set(
    dst: tisa.i32[R, Q] @ s.acc,
    a: tisa.i8[R, D] @ s.spad,
    b: tisa.i8[D, Q] @ (s.spad | s.weights),
) -> None:
    emit_product(a, b, ACC | (dst.slot * TILE_SIZE))


@gemmini.tile_ir(pattern="dst += matmul(a, b)")
def matmul_accumulate(
    dst: tisa.i32[R, Q] @ s.acc,
    a: tisa.i8[R, D] @ s.spad,
    b: tisa.i8[D, Q] @ (s.spad | s.weights),
) -> None:
    emit_product(a, b, ACC | ACCUMULATE | (dst.slot * TILE_SIZE))
