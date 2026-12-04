"""Reuse each preloaded B tile across the output row tiles."""

import tisa

from .goal import matmul
from .instructions import gemmini


@gemmini.schedule(implements=matmul)
def matmul_weight_stationary(A, B, *, C):
    M, K = A.shape
    _, N = B.shape
    s = tisa.get_state()

    tisa.place(A, B, in_bank=s.dram_i8)
    tisa.place(C, in_bank=s.dram_i32)
    a, b = s.spad[0], s.spad[1]
    tisa.may_overwrite(a, b, s.weights, s.acc, s.load_stride, s.accumulate, s.preload_b)
    gemmini.config_mvin(K, 0)
    gemmini.config_mvin(N, 1)

    for n in range(0, N, 2):
        cols = min(2, N - n)
        for k in range(0, K, 2):
            depth = min(2, K - k)
            gemmini.mvin(tisa.base(B) + k * N + n, b, depth, cols, 1)
            # Only later K tiles add to the existing output.
            gemmini.matmul_preload(b, min(1, k))
            gemmini.mvin(tisa.base(A) + k, a, min(2, M), depth, 0)
            gemmini.matmul_compute_preloaded(a, 0)
            # Subsequent output rows use the weights retained by that compute.
            for m in range(2, M, 2):
                rows = min(2, M - m)
                gemmini.mvin(tisa.base(A) + m * K + k, a, rows, depth, 0)
                gemmini.matmul_compute_accumulated(a, m)

        for m in range(0, M, 2):
            rows = min(2, M - m)
            gemmini.mvout(4 * (tisa.base(C) + m * N + n), 4 * N, m, rows, cols)
