"""Portable numeric matrix multiplication."""

import tisa

M, K, N = tisa.dims("M K N")


@tisa.portable_contract("tisa.matmul")
def matmul(
    A: tisa.Numeric[M, K],
    B: tisa.Numeric[K, N],
    *,
    C: tisa.Numeric[M, N],
) -> None:
    for i in range(M):
        for j in range(N):
            dot = sum(A[i, k] * B[k, j] for k in range(K))
            tisa.ensure(C[i, j] == tisa.cast(dot, dtype=C.dtype))
