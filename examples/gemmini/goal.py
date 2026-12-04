"""Signed integer matrix multiplication on the Gemmini example's buffers."""

import tisa

from .instructions import gemmini

M, K, N = tisa.dims("M K N")


@gemmini.goal
def matmul(
    A: tisa.i8[M, K],
    B: tisa.i8[K, N],
    *,
    C: tisa.i32[M, N],
):
    tisa.requires(1 <= M, M <= 4, 1 <= K, K <= 4, 1 <= N, N <= 4)
    tisa.minimize(tisa.cycles)

    for i in range(M):
        for j in range(N):
            dot = sum(tisa.i32(A[i, k]) * tisa.i32(B[k, j]) for k in range(K))
            tisa.ensure(C[i, j] == tisa.wrap_i32(dot))
