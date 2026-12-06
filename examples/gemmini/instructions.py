"""Weight-stationary Gemmini operations with explicit tile slots."""

import tisa
from tisa import u16, u32, u64
from tisa.instructions.state_view import StateViewer, _StateField
from tisa.nodes import Expression

from .export import GEMMINI_C_EXPORTER
from .state import (
    ACC,
    ACC_SLOTS,
    ACCUMULATE,
    FULL_WIDTH,
    GARBAGE,
    SPAD_SLOTS,
    TILE_SIZE,
    GemminiState,
)

gemmini = tisa.ISA("gemmini", state=GemminiState, c_exporter=GEMMINI_C_EXPORTER)


@gemmini.instruction(
    c="gemmini_extended4_config_ld({stride_bytes}, MVIN_SCALE_IDENTITY, false, DIM, {channel});"
)
def config_mvin(stride_bytes: u64, channel: u16) -> None:
    s = tisa.get_state()
    tisa.requires(0 < stride_bytes, stride_bytes <= 2147483647, channel < 3)
    s.load_stride.next[channel] = tisa.scalar(
        stride_bytes
    )  # TODO: check if scalar is actually needed.


@gemmini.instruction(c="move_in({host_addr}, {dst}, {cols}, {rows}, {channel});")
def mvin(host_addr: u64, dst: u32, rows: u16, cols: u16, channel: u16) -> None:
    s = tisa.get_state()
    stride_bytes = tisa.read_scalar(s.load_stride[channel])
    if rows == 1:
        last_row = host_addr
    else:
        last_row = host_addr + stride_bytes
    end = last_row + cols
    tisa.requires(
        channel < 3,
        dst < SPAD_SLOTS,
        0 < rows,
        rows <= TILE_SIZE,
        0 < cols,
        cols <= TILE_SIZE,
        cols <= stride_bytes,
        end <= 32,
    )
    source = s.dram_i8[tisa.grid(host_addr, rows, cols, stride_bytes)]
    s.spad.next[dst] = tisa.pad_tile(source, TILE_SIZE, TILE_SIZE)


@gemmini.instruction(
    c="gemmini_extended_preload({src_addr}, {dst_addr}, "
    "{src_cols}, {src_rows}, {dst_cols}, {dst_rows});"
)
def matmul_preload(
    src_addr: u32,
    src_rows: u16,
    src_cols: u16,
    dst_addr: u32,
    dst_rows: u16,
    dst_cols: u16,
) -> None:
    """Stage B from local scratchpad rows and configure the next C write."""
    s = tisa.get_state()
    tisa.requires(
        0 < src_rows,
        src_rows <= TILE_SIZE,
        0 < src_cols,
        src_cols <= TILE_SIZE,
        0 < dst_rows,
        dst_rows <= TILE_SIZE,
        0 < dst_cols,
        dst_cols <= TILE_SIZE,
    )
    if src_addr == GARBAGE:
        s.preload_weights.next[0] = tisa.tile_literal(*([[0] * TILE_SIZE] * TILE_SIZE))
    else:
        tisa.requires(src_addr + src_rows <= SPAD_SLOTS * TILE_SIZE)
        source = s.spad[tisa.grid(src_addr * TILE_SIZE, src_rows, src_cols, TILE_SIZE)]
        s.preload_weights.next[0] = tisa.pad_tile(source, TILE_SIZE, TILE_SIZE)

    if dst_addr == GARBAGE:
        dst = ACC
        mode = 2
    else:
        dst = dst_addr
        mode = 1
    row = dst & (ACCUMULATE - 1)
    tisa.requires(ACC <= dst, row + dst_rows <= ACC_SLOTS * TILE_SIZE)
    s.output_row.next[0] = tisa.scalar(row)
    s.output_rows.next[0] = tisa.scalar(dst_rows)
    s.output_cols.next[0] = tisa.scalar(dst_cols)
    s.accumulate.next[0] = tisa.scalar(dst & ACCUMULATE)
    s.output_mode.next[0] = tisa.scalar(mode)


def _write_product(
    s: StateViewer,
    a: int | Expression,
    depth: int | Expression,
    weights: _StateField,
    *,
    rows: int | Expression,
    cols: int | Expression,
) -> None:
    row = tisa.read_scalar(s.output_row[0])
    mode = tisa.read_scalar(s.output_mode[0])
    accumulate = tisa.read_scalar(s.accumulate[0])
    tisa.requires(
        a < SPAD_SLOTS,
        0 < depth,
        depth <= TILE_SIZE,
        0 < rows,
        rows <= TILE_SIZE,
        0 < cols,
        cols <= TILE_SIZE,
        rows == tisa.read_scalar(s.output_rows[0]),
        cols == tisa.read_scalar(s.output_cols[0]),
        0 <= row,
        row + rows <= ACC_SLOTS * TILE_SIZE,
        0 < mode,
        mode <= 2,
    )
    left = s.spad[tisa.grid(a * TILE_SIZE**2, rows, depth, TILE_SIZE)]
    right = weights[tisa.grid(0, depth, cols, TILE_SIZE)]
    output = tisa.grid(row * TILE_SIZE * 4, rows, cols, TILE_SIZE * 4)
    product = tisa.matmul_int(left, right)
    result = tisa.select_tile(
        accumulate == ACCUMULATE,
        tisa.cast(s.acc[output] + product, dtype="i32", overflow="wrap"),
        tisa.cast(product, dtype="i32", overflow="wrap"),
    )
    s.acc.next[output] = tisa.write_if(mode == 1, result)
    s.output_mode.next[0] = tisa.scalar(0)


@gemmini.instruction(
    c="gemmini_extended_compute_preloaded("
    "{a}, GARBAGE_ADDR, {depth}, {rows}, {cols}, {rows});"
)
def matmul_compute_preloaded(a: u32, depth: u16, *, rows: u16, cols: u16) -> None:
    s = tisa.get_state()
    s.weights.next[0] = s.preload_weights[0]
    _write_product(s, a, depth, s.preload_weights, rows=rows, cols=cols)


@gemmini.instruction(
    c="gemmini_extended_compute_accumulated("
    "{a}, GARBAGE_ADDR, {depth}, {rows}, {cols}, {rows});"
)
def matmul_compute_accumulated(a: u32, depth: u16, *, rows: u16, cols: u16) -> None:
    s = tisa.get_state()
    _write_product(s, a, depth, s.weights, rows=rows, cols=cols)


@gemmini.instruction(
    c="if (store_stride != {stride_bytes}) {{\n"
    "    gemmini_config_st({stride_bytes});\n"
    "    store_stride = {stride_bytes};\n"
    "}}\n"
    "gemmini_extended_mvout({host_addr}, "
    f"({ACC | FULL_WIDTH:#x}u | {{src}}), {{cols}}, {{rows}});"
)
def mvout(host_addr: u64, stride_bytes: u32, src: u32, rows: u16, cols: u16) -> None:
    s = tisa.get_state()
    last_row = host_addr if rows == 1 else host_addr + stride_bytes
    end = last_row + 4 * cols
    tisa.requires(
        src < ACC_SLOTS,
        0 < rows,
        rows <= TILE_SIZE,
        0 < cols,
        cols <= TILE_SIZE,
        4 * cols <= stride_bytes,
        end <= 64,
    )
    region = tisa.grid(host_addr, rows, cols, stride_bytes)
    s.dram_i32.next[region] = tisa.crop_tile(s.acc[src], rows, cols)


# Single batch/channel, stride one, no padding, pooling, bias, or activation.
# Each loop consumes one complete kernel and writes one saturated output pixel.
def _conv_config(number: int, rs1: str, rs2: str) -> str:
    return f"ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, {rs1}, {rs2}, k_LOOP_CONV_WS_CONFIG_{number});"


@gemmini.instruction(
    c="if (store_stride != 1) {{ gemmini_config_st(1); store_stride = 1; }}\n"
    + _conv_config(
        1,
        "(1ULL << 48) | (1ULL << 32) | ((uint64_t){in_rows} << 16) | 1",
        "(1ULL << 48) | ((uint64_t){out_cols} << 32) | ((uint64_t){out_rows} << 16) | {out_rows}",
    )
)
def loop_conv_ws_config_1(in_rows: u16, out_rows: u16, out_cols: u16) -> None:
    """Set the image height and unpooled output dimensions for one batch and channel."""
    s = tisa.get_state()
    tisa.requires(0 < out_rows, out_rows <= in_rows, 0 < out_cols)
    s.conv_in_rows.next[0] = tisa.scalar(in_rows)
    s.conv_out_rows.next[0] = tisa.scalar(out_rows)
    s.conv_out_cols.next[0] = tisa.scalar(out_cols)


@gemmini.instruction(
    c=_conv_config(
        2,
        "((uint64_t){kernel_dim} << 48) | ((uint64_t){out_cols} << 32) | (1ULL << 16) | (1ULL << 8)",
        "(1ULL << 48) | (1ULL << 32) | (1ULL << 16) | 1",
    )
)
def loop_conv_ws_config_2(kernel_dim: u16, out_cols: u16) -> None:
    """Set the square kernel size and select one unpooled output per tile."""
    s = tisa.get_state()
    tisa.requires(0 < kernel_dim, kernel_dim <= 2, 0 < out_cols)
    s.conv_pool_out_cols.next[0] = tisa.scalar(out_cols)
    s.conv_kernel_dim.next[0] = tisa.scalar(kernel_dim)


@gemmini.instruction(
    c=_conv_config(
        3,
        "((uint64_t){kernel_dim} << 48) | ((uint64_t){kernel_dim} << 32) | (1ULL << 16)",
        "{in_cols}",
    )
)
def loop_conv_ws_config_3(kernel_dim: u16, in_cols: u16) -> None:
    """Use the complete filter, zero tile padding, and the full input row pitch."""
    s = tisa.get_state()
    tisa.requires(0 < kernel_dim, kernel_dim <= 2, kernel_dim <= in_cols)
    s.conv_tile_kernel.next[0] = tisa.scalar(kernel_dim)
    s.conv_in_cols.next[0] = tisa.scalar(in_cols)


@gemmini.instruction(
    c=_conv_config(
        4,
        "(1ULL << 48) | {kernel_dilation}",
        "(1ULL << 48) | (1ULL << 32) | (1ULL << 16) | 1",
    )
)
def loop_conv_ws_config_4(kernel_dilation: u16) -> None:
    """Set kernel dilation, tile height/width, and channel strides to one."""
    s = tisa.get_state()
    tisa.requires(kernel_dilation == 1)
    s.conv_kernel_dilation.next[0] = tisa.scalar(kernel_dilation)


@gemmini.instruction(c=_conv_config(5, "{weights_addr}", "{output_addr}"))
def loop_conv_ws_config_5(weights_addr: u64, output_addr: u64) -> None:
    """Set host offsets for the filter and the destination pixel."""
    s = tisa.get_state()
    tisa.requires(weights_addr < 32, output_addr < 32)
    s.conv_weights_addr.next[0] = tisa.scalar(weights_addr)
    s.conv_output_addr.next[0] = tisa.scalar(output_addr)


@gemmini.instruction(c=_conv_config(6, "1", "{input_addr}"))
def loop_conv_ws_config_6(input_addr: u64) -> None:
    """Use the SDK's non-null bias sentinel so each no-bias tile starts at zero."""
    s = tisa.get_state()
    tisa.requires(input_addr < 32)
    s.conv_input_addr.next[0] = tisa.scalar(input_addr)


@gemmini.instruction(
    c="ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, (1ULL << 8) | 1, 1, k_LOOP_CONV_WS);"
)
def loop_conv_ws() -> None:
    """Launch with one pixel per mesh row, no bias, and no pooling."""
    s = tisa.get_state()
    k = tisa.read_scalar(s.conv_kernel_dim[0])
    width = tisa.read_scalar(s.conv_in_cols[0])
    out_cols = tisa.read_scalar(s.conv_out_cols[0])
    src = tisa.read_scalar(s.conv_input_addr[0])
    filt = tisa.read_scalar(s.conv_weights_addr[0])
    dst = tisa.read_scalar(s.conv_output_addr[0])
    tisa.requires(
        0 < k,
        k <= 2,
        k == tisa.read_scalar(s.conv_tile_kernel[0]),
        tisa.read_scalar(s.conv_kernel_dilation[0]) == 1,
        tisa.read_scalar(s.conv_out_rows[0]) + k
        == tisa.read_scalar(s.conv_in_rows[0]) + 1,
        out_cols == tisa.read_scalar(s.conv_pool_out_cols[0]),
        width == out_cols + k - 1,
        0 <= src,
        src + (k - 1) * width + k <= 32,
        0 <= filt,
        filt + k * k <= 32,
        0 <= dst,
        dst < 32,
    )
    patch = s.dram_i8[tisa.grid(src, k, k, width)]
    weights = s.dram_i8[tisa.grid(filt, k, k, k)]
    # Subsequent config commands target another hardware slot.
    tisa.clobbers(
        s.conv_in_rows,
        s.conv_out_rows,
        s.conv_out_cols,
        s.conv_kernel_dim,
        s.conv_pool_out_cols,
        s.conv_tile_kernel,
        s.conv_in_cols,
        s.conv_kernel_dilation,
        s.conv_weights_addr,
        s.conv_output_addr,
        s.conv_input_addr,
    )
    # The double-buffered unroller owns both halves of the local memories.
    tisa.clobbers(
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
    s.dram_i8.next[dst] = tisa.cast(
        tisa.dot_int(patch, weights), dtype="i8", overflow="saturate"
    )
