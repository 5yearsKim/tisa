"""Portable signed i8 matrix multiplication with signed i32 wraparound."""

import tisa


M, K, N = tisa.dims("M K N")


@tisa.goal("tisa.matmul.i8_i32", version=1)
def matmul(
    A: tisa.i8[M, K],
    B: tisa.i8[K, N],
    *,
    C: tisa.i32[M, N],
):
    for i in range(M):
        for j in range(N):
            dot = sum(tisa.i32(A[i, k]) * tisa.i32(B[k, j]) for k in range(K))
            tisa.ensure(C[i, j] == tisa.wrap_i32(dot))
