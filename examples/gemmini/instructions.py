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
        tisa.wrap_i32(s.acc[output] + product),
        tisa.wrap_i32(product),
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
