"""Contracts for Gemmini matrix multiplication and saturated CNN convolution."""

import tisa

from .instructions import gemmini

__all__ = ["H", "K", "M", "N", "OH", "OW", "W", "conv2d", "matmul"]

M, K, N = tisa.dims("M K N")
s = gemmini.locations


@gemmini.goal
def matmul(
    A: tisa.i8[M, K] @ s.dram_i8,
    B: tisa.i8[K, N] @ s.dram_i8,
    *,
    C: tisa.i32[M, N] @ s.dram_i32,
) -> None:
    for i in range(M):
        for j in range(N):
            dot = sum(A[i, k] * B[k, j] for k in range(K))
            tisa.ensure(C[i, j] == tisa.cast(dot, dtype="i32", overflow="wrap"))


H, W, OH, OW = tisa.dims("H W OH OW")


@gemmini.goal
def conv2d(
    X: tisa.i8[H, W] @ s.dram_i8,
    F: tisa.i8[K, K] @ s.dram_i8,
    *,
    Y: tisa.i8[OH, OW] @ s.dram_i8,
) -> None:
    # Valid single-channel cross-correlation with identity output scaling.
    tisa.requires(OH + K == H + 1, OW + K == W + 1)
    for y in range(OH):
        for x in range(OW):
            dot = sum(
                sum(X[y + r, x + c] * F[r, c] for c in range(K)) for r in range(K)
            )
            tisa.ensure(Y[y, x] == tisa.cast(dot, dtype="i8", overflow="saturate"))
