"""Weight-stationary Gemmini schedules for matrix multiplication and convolution."""

from dataclasses import replace

import tisa
from tisa.schedules.definition import Overwrite, ScheduleDefinition, StateFieldReference

from .goal import OH, OW, H, K, M, N, W, conv2d, matmul
from .instructions import gemmini
from .state import ACC, ACCUMULATE, GARBAGE, TILE_SIZE


@gemmini.schedule(implements=matmul)
def matmul_weight_stationary(
    A: tisa.i8[M, K], B: tisa.i8[K, N], *, C: tisa.i32[M, N]
) -> None:
    M, K = A.shape
    _, N = B.shape
    s = tisa.get_state()

    tisa.requires(M <= 4, K <= 4, N <= 4)
    tisa.place(A, B, in_bank=s.dram_i8)
    tisa.place(C, in_bank=s.dram_i32)
    a, b = s.spad[0], s.spad[1]
    tisa.may_overwrite(
        a,
        b,
        s.weights,
        s.acc,
        s.load_stride,
        s.accumulate,
        s.preload_weights,
        s.output_row,
        s.output_rows,
        s.output_cols,
        s.output_mode,
    )
    gemmini.config_mvin(K, 0)
    gemmini.config_mvin(N, 1)

    for n in tisa.named(range(0, N, TILE_SIZE), "output_tiles"):
        cols = min(TILE_SIZE, N - n)
        for k in range(0, K, TILE_SIZE):
            depth = min(TILE_SIZE, K - k)
            gemmini.mvin(tisa.base(B) + k * N + n, b, depth, cols, 1)
            # Only later K tiles add to the existing output.
            dst_addr = ACC + min(1, k) * ACCUMULATE
            first_rows = min(TILE_SIZE, M)
            gemmini.mvin(tisa.base(A) + k, a, first_rows, depth, 0)
            gemmini.matmul_preload(TILE_SIZE, depth, cols, dst_addr, first_rows, cols)
            gemmini.matmul_compute_preloaded(a, depth, rows=first_rows, cols=cols)
            # Subsequent output rows use the weights retained by that compute.
            for m in range(TILE_SIZE, M, TILE_SIZE):
                rows = min(TILE_SIZE, M - m)
                gemmini.mvin(tisa.base(A) + m * K + k, a, rows, depth, 0)
                gemmini.matmul_preload(
                    GARBAGE, depth, cols, dst_addr + m * TILE_SIZE, rows, cols
                )
                gemmini.matmul_compute_accumulated(a, depth, rows=rows, cols=cols)

        for m in range(0, M, TILE_SIZE):
            rows = min(TILE_SIZE, M - m)
            gemmini.mvout(4 * (tisa.base(C) + m * N + n), 4 * N, m, rows, cols)


@gemmini.schedule(implements=matmul)
def matmul_output_stationary(
    A: tisa.i8[M, K], B: tisa.i8[K, N], *, C: tisa.i32[M, N]
) -> None:
    M, K = A.shape
    _, N = B.shape
    s = tisa.get_state()

    tisa.requires(M <= 4, K <= 4, N <= 4)
    tisa.place(A, B, in_bank=s.dram_i8)
    tisa.place(C, in_bank=s.dram_i32)
    a, b, c = s.spad[0], s.spad[1], s.acc[0]
    tisa.may_overwrite(
        a,
        b,
        c,
        s.weights,
        s.load_stride,
        s.accumulate,
        s.preload_weights,
        s.output_row,
        s.output_rows,
        s.output_cols,
        s.output_mode,
    )
    gemmini.config_mvin(K, 0)
    gemmini.config_mvin(N, 1)

    for m in tisa.named(range(0, M, TILE_SIZE), "output_tiles"):
        for n in range(0, N, TILE_SIZE):
            rows = min(TILE_SIZE, M - m)
            cols = min(TILE_SIZE, N - n)
            for k in tisa.named(range(0, K, TILE_SIZE), "reduction"):
                depth = min(TILE_SIZE, K - k)
                gemmini.mvin(tisa.base(A) + m * K + k, a, rows, depth, 0)
                gemmini.mvin(tisa.base(B) + k * N + n, b, depth, cols, 1)
                dst_addr = ACC + min(1, k) * ACCUMULATE
                gemmini.matmul_preload(TILE_SIZE, depth, cols, dst_addr, rows, cols)
                gemmini.matmul_compute_preloaded(a, depth, rows=rows, cols=cols)
            gemmini.mvout(4 * (tisa.base(C) + m * N + n), 4 * N, c, rows, cols)


def matmul_candidates() -> tuple[ScheduleDefinition, ...]:
    """Apply the Gemmini output traversal and weight-reuse recipes."""
    baseline = matmul_output_stationary
    region = "output_tiles"
    column_order = baseline.reorder(
        region=region, order=("n", "m"), name="matmul_output_by_column"
    )
    weight_reuse = baseline.replace(
        region=region,
        rewrite=lambda _: (matmul_weight_stationary.find_loop(region),),
        name="matmul_reuse_weights",
    )
    # Reusing weights holds several output tiles live in the accumulator bank.
    weights_footprint = Overwrite((StateFieldReference("acc"),))
    return (
        baseline,
        column_order,
        replace(weight_reuse, body=(weights_footprint, *weight_reuse.body)),
    )


@gemmini.schedule(implements=conv2d)
def conv2d_weight_stationary(
    X: tisa.i8[H, W], F: tisa.i8[K, K], *, Y: tisa.i8[OH, OW]
) -> None:
    H, W = X.shape
    K, _ = F.shape
    OH, OW = Y.shape
    s = tisa.get_state()
    tisa.requires(K <= 2, H * W + K * K + OH * OW <= 32)
    tisa.place(X, F, in_bank=s.dram_i8)
    tisa.place(Y, in_bank=s.dram_i8)
    tisa.may_overwrite(
        s.spad,
        s.acc,
        s.weights,
        s.preload_weights,
        s.load_stride,
        s.output_row,
        s.output_rows,
        s.output_cols,
        s.output_mode,
        s.accumulate,
    )
    tisa.may_overwrite(
        s.conv_in_rows,
        s.conv_out_rows,
        s.conv_pool_out_cols,
        s.conv_tile_kernel,
        s.conv_kernel_dilation,
        s.conv_out_cols,
        s.conv_kernel_dim,
        s.conv_in_cols,
        s.conv_weights_addr,
        s.conv_output_addr,
        s.conv_input_addr,
    )
    for y in range(OH):
        for x in range(OW):
            gemmini.loop_conv_ws_config_1(H, OH, OW)
            gemmini.loop_conv_ws_config_2(K, OW)
            gemmini.loop_conv_ws_config_3(K, W)
            gemmini.loop_conv_ws_config_4(1)
            gemmini.loop_conv_ws_config_5(tisa.base(F), tisa.base(Y) + y * OW + x)
            gemmini.loop_conv_ws_config_6(tisa.base(X) + y * W + x)
            gemmini.loop_conv_ws()
