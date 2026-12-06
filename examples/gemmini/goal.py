"""Gemmini signed i8 matrix multiplication with signed i32 wraparound."""

import tisa

from .instructions import gemmini

__all__ = ["K", "M", "N", "matmul"]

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
