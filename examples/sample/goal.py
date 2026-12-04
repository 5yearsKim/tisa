"""Matrix multiplication goal for the sample ISA."""

import tisa

from .instructions import sample

M, K, N = tisa.dims("M K N")


@sample.goal
def matmul(
    A: tisa.i8[M, K],
    B: tisa.i8[K, N],
    *,
    C: tisa.i32[M, N],
):
    tisa.requires(M >= 1, K >= 1, N >= 1)
    tisa.minimize(tisa.cycles)

    for i in range(M):
        for j in range(N):
            dot = sum(tisa.i32(A[i, k]) * tisa.i32(B[k, j]) for k in range(K))
            tisa.ensure(C[i, j] == tisa.wrap_i32(dot))
