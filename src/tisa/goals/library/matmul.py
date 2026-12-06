"""Portable signed i8 matrix multiplication with signed i32 wraparound."""

import tisa

M, K, N = tisa.dims("M K N")


@tisa.portable_goal("tisa.matmul.i8_i32")
def matmul_i8_i32(
    A: tisa.i8[M, K],
    B: tisa.i8[K, N],
    *,
    C: tisa.i32[M, N],
) -> None:
    for i in range(M):
        for j in range(N):
            dot = sum(A[i, k] * B[k, j] for k in range(K))
            tisa.ensure(C[i, j] == tisa.cast(dot, dtype="i32", overflow="wrap"))
