"""Design sketch for vendor-defined tile IR on the 2 x 2 Gemmini target.

`define_tile_ir` groups the proposed registrations so the example can be
imported while the frontend is under design. Read the rules first, then the
schedule that uses them.

In a rule, a view exposes its bank, active shape, and physical layout. The
local views below start at a slot boundary and expose a slot index. DRAM
views have contiguous columns and expose their start address and row stride
in bytes. A move into a scratchpad slot owns the full slot, including padding.
"""

import tisa

from .goal import K, M, N
from .goal import matmul as matmul_goal
from .instructions import gemmini
from .state import ACC, ACCUMULATE, GARBAGE, TILE_SIZE


def define_tile_ir() -> None:
    s = gemmini.locations
    R, D, Q = tisa.dims("R D Q")

    # Bind the local name to the active rectangle at dst after the load.
    # dst supplies the slot and src supplies the dtype and logical shape.
    @gemmini.tile_ir(pattern="name = load(src, dst=dst)")
    def load_tile(src: tisa.i8[R, D] @ s.dram_i8, dst: tisa.i8[R, D] @ s.spad) -> None:
        rows, cols = src.shape
        gemmini.config_mvin(src.byte_strides[0], 0)
        gemmini.mvin(src.byte_address, dst.slot, rows, cols, 0)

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
            gemmini.matmul_preload(
                b.slot * TILE_SIZE, depth, cols, dst_addr, rows, cols
            )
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

    load = gemmini.ops.load
    matmul = gemmini.ops.matmul
    store = gemmini.ops.store

    @gemmini.schedule(implements=matmul_goal)
    def matmul_weight_stationary(
        A: tisa.i8[M, K] @ s.dram_i8,
        B: tisa.i8[K, N] @ s.dram_i8,
        *,
        C: tisa.i32[M, N] @ s.dram_i32,
    ) -> None:
        M, K = A.shape
        _, N = B.shape
        tisa.requires(M <= 4, K <= 4, N <= 4)
        tisa.may_overwrite(
            s.spad[0],
            s.spad[1],
            s.acc,
            s.weights,
            s.preload_weights,
            s.load_stride,
            s.accumulate,
            s.output_row,
            s.output_rows,
            s.output_cols,
            s.output_mode,
        )

        for n in range(0, N, TILE_SIZE):
            cols = min(TILE_SIZE, N - n)
            for k in range(0, K, TILE_SIZE):
                depth = min(TILE_SIZE, K - k)
                b = load(B[k : k + depth, n : n + cols], dst=s.spad[1])
                for m in range(0, M, TILE_SIZE):
                    rows = min(TILE_SIZE, M - m)
                    a = load(A[m : m + rows, k : k + depth], dst=s.spad[0])
                    c = s.acc[m // TILE_SIZE][:rows, :cols]
                    if m == 0:
                        # Computing the first row tile installs b in s.weights[0].
                        if k == 0:
                            c = matmul(a, b)
                        else:
                            c += matmul(a, b)
                    else:
                        w = s.weights[0][:depth, :cols]
                        if k == 0:
                            c = matmul(a, w)
                        else:
                            c += matmul(a, w)

            for m in range(0, M, TILE_SIZE):
                rows = min(TILE_SIZE, M - m)
                out = C[m : m + rows, n : n + cols]
                store(s.acc[m // TILE_SIZE][:rows, :cols], dst=out)
