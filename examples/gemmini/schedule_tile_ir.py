"""Tile IR counterpart to `matmul_weight_stationary` in `schedule.py`."""

import tisa

from .contract import K, M, N
from .contract import matmul as matmul_contract
from .instructions import gemmini
from .state import TILE_SIZE
from .tile_ir import s

load = gemmini.ops.load
matmul = gemmini.ops.matmul
store = gemmini.ops.store


@gemmini.schedule(implements=matmul_contract, tile_ir_only=True)
def matmul_weight_stationary_tile_ir(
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

    for n in tisa.named(range(0, N, TILE_SIZE), "output_tiles"):
        cols = min(TILE_SIZE, N - n)
        for k in range(0, K, TILE_SIZE):
            depth = min(TILE_SIZE, K - k)
            b = load(B[k : k + depth, n : n + cols], dst=s.spad[1])
            # The first compute installs b in the array.
            first_rows = min(TILE_SIZE, M)
            first_a = load(A[:first_rows, k : k + depth], dst=s.spad[0])
            first_c = s.acc[0][:first_rows, :cols]
            if k == 0:
                first_c = matmul(first_a, b)
            else:
                first_c += matmul(first_a, b)

            for m in range(TILE_SIZE, M, TILE_SIZE):
                rows = min(TILE_SIZE, M - m)
                a = load(A[m : m + rows, k : k + depth], dst=s.spad[0])
                c = s.acc[m // TILE_SIZE][:rows, :cols]
                w = s.weights[0][:depth, :cols]
                if k == 0:
                    c = matmul(a, w)
                else:
                    c += matmul(a, w)

        for m in range(0, M, TILE_SIZE):
            rows = min(TILE_SIZE, M - m)
            out = C[m : m + rows, n : n + cols]
            store(s.acc[m // TILE_SIZE][:rows, :cols], dst=out)
