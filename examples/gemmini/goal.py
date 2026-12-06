"""Contracts for Gemmini matrix multiplication and saturated CNN convolution."""

import tisa

from .instructions import gemmini

__all__ = ["H", "K", "M", "N", "OH", "OW", "W", "conv2d", "matmul"]

M, K, N = tisa.dims("M K N")


@gemmini.goal
def matmul(
    A: tisa.i8[M, K],
    B: tisa.i8[K, N],
    *,
    C: tisa.i32[M, N],
) -> None:
    for i in range(M):
        for j in range(N):
            dot = sum(tisa.i32(A[i, k]) * tisa.i32(B[k, j]) for k in range(K))
            tisa.ensure(C[i, j] == tisa.wrap_i32(dot))


H, W, OH, OW = tisa.dims("H W OH OW")


@gemmini.goal
def conv2d(X: tisa.i8[H, W], F: tisa.i8[K, K], *, Y: tisa.i8[OH, OW]) -> None:
    # Valid single-channel cross-correlation with identity output scaling.
    tisa.requires(OH + K == H + 1, OW + K == W + 1)
    for y in range(OH):
        for x in range(OW):
            dot = sum(
                sum(tisa.i32(X[y + r, x + c]) * tisa.i32(F[r, c]) for c in range(K))
                for r in range(K)
            )
            tisa.ensure(Y[y, x] == tisa.saturate_i8(dot))
