"""Tiled matrix multiplication schedule for the sample ISA."""

import tisa

from .goal import matmul
from .instructions import sample


@sample.schedule(implements=matmul)
def matmul_tiled(A, B, *, C):
    M, K = A.shape
    _, N = B.shape
    s = tisa.get_state()

    tisa.place(A, B, in_bank=s.host_i8)
    tisa.place(C, in_bank=s.host_i32)
    a, b, c = s.spad[0], s.spad[1], s.acc[0]
    tisa.may_overwrite(a, b, c)

    for m in range(0, M, 2):
        rows = min(2, M - m)
        for n in range(0, N, 2):
            cols = min(2, N - n)
            sample.zero(c)
            for k in range(0, K, 2):
                depth = min(2, K - k)
                sample.load(a, tisa.base(A) + m * K + k, K, rows, depth)
                sample.load(b, tisa.base(B) + k * N + n, N, depth, cols)
                sample.mma(c, a, b)
            sample.store(c, tisa.base(C) + m * N + n, N, rows, cols)
