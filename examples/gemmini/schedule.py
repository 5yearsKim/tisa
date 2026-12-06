"""Reuse each preloaded B tile across the output row tiles."""

import tisa

from .goal import K, M, N, matmul
from .instructions import gemmini
from .state import ACC, ACCUMULATE, GARBAGE, TILE_SIZE


@gemmini.schedule(implements=matmul)
def matmul_weight_stationary(
    A: tisa.i8[M, K], B: tisa.i8[K, N], *, C: tisa.i32[M, N]
) -> None:
    M, K = A.shape
    _, N = B.shape
    s = tisa.get_state()

    tisa.requires(M <= 4, K <= 4, N <= 4)
    tisa.place(A, B, in_bank=s.dram_i8)
    tisa.place(C, in_bank=s.dram_i32)
    a, b = s.spad[0], s.spad[1]
    tisa.may_overwrite(
        a,
        b,
        s.weights,
        s.acc,
        s.load_stride,
        s.accumulate,
        s.preload_weights,
        s.output_row,
        s.output_rows,
        s.output_cols,
        s.output_mode,
    )
    gemmini.config_mvin(K, 0)
    gemmini.config_mvin(N, 1)

    for n in range(0, N, TILE_SIZE):
        cols = min(TILE_SIZE, N - n)
        for k in range(0, K, TILE_SIZE):
            depth = min(TILE_SIZE, K - k)
            gemmini.mvin(tisa.base(B) + k * N + n, b, depth, cols, 1)
            # Only later K tiles add to the existing output.
            dst_addr = ACC + min(1, k) * ACCUMULATE
            first_rows = min(TILE_SIZE, M)
            gemmini.mvin(tisa.base(A) + k, a, first_rows, depth, 0)
            gemmini.matmul_preload(TILE_SIZE, depth, cols, dst_addr, first_rows, cols)
            gemmini.matmul_compute_preloaded(a, depth, rows=first_rows, cols=cols)
            # Subsequent output rows use the weights retained by that compute.
            for m in range(TILE_SIZE, M, TILE_SIZE):
                rows = min(TILE_SIZE, M - m)
                gemmini.mvin(tisa.base(A) + m * K + k, a, rows, depth, 0)
                gemmini.matmul_preload(
                    GARBAGE, depth, cols, dst_addr + m * TILE_SIZE, rows, cols
                )
                gemmini.matmul_compute_accumulated(a, depth, rows=rows, cols=cols)

        for m in range(0, M, TILE_SIZE):
            rows = min(TILE_SIZE, M - m)
            gemmini.mvout(4 * (tisa.base(C) + m * N + n), 4 * N, m, rows, cols)


@gemmini.schedule(implements=matmul)
def matmul_output_stationary(
    A: tisa.i8[M, K], B: tisa.i8[K, N], *, C: tisa.i32[M, N]
) -> None:
    M, K = A.shape
    _, N = B.shape
    s = tisa.get_state()

    tisa.requires(M <= 4, K <= 4, N <= 4)
    tisa.place(A, B, in_bank=s.dram_i8)
    tisa.place(C, in_bank=s.dram_i32)
    a, b, c = s.spad[0], s.spad[1], s.acc[0]
    tisa.may_overwrite(
        a,
        b,
        c,
        s.weights,
        s.load_stride,
        s.accumulate,
        s.preload_weights,
        s.output_row,
        s.output_rows,
        s.output_cols,
        s.output_mode,
    )
    gemmini.config_mvin(K, 0)
    gemmini.config_mvin(N, 1)

    for m in range(0, M, TILE_SIZE):
        rows = min(TILE_SIZE, M - m)
        for n in range(0, N, TILE_SIZE):
            cols = min(TILE_SIZE, N - n)
            for k in range(0, K, TILE_SIZE):
                depth = min(TILE_SIZE, K - k)
                gemmini.mvin(tisa.base(A) + m * K + k, a, rows, depth, 0)
                gemmini.mvin(tisa.base(B) + k * N + n, b, depth, cols, 1)
                dst_addr = ACC + min(1, k) * ACCUMULATE
                gemmini.matmul_preload(TILE_SIZE, depth, cols, dst_addr, rows, cols)
                gemmini.matmul_compute_preloaded(a, depth, rows=rows, cols=cols)
            gemmini.mvout(4 * (tisa.base(C) + m * N + n), 4 * N, c, rows, cols)
