"""Weight-stationary Gemmini operations with explicit tile slots."""

import tisa
from tisa import u16, u32, u64

from .state import GemminiState


gemmini = tisa.ISA("gemmini", state=GemminiState)


@gemmini.instruction
def config_mvin(stride_bytes: u64, channel: u16):
    s = tisa.get_state()
    tisa.requires(0 < stride_bytes, stride_bytes <= 2147483647, channel < 3)
    tisa.reads()
    tisa.writes(s.load_stride[channel])
    s.load_stride.next[channel] = tisa.scalar(stride_bytes)


@gemmini.instruction
def mvin(host_addr: u64, dst: u32, rows: u16, cols: u16, channel: u16):
    s = tisa.get_state()
    stride_bytes = tisa.read_scalar(s.load_stride[channel])
    end = host_addr + tisa.select_eq(rows, 1, 0, stride_bytes) + cols
    tisa.requires(channel < 3, dst < 8, 0 < rows, rows <= 2, 0 < cols, cols <= 2,
                  cols <= stride_bytes, end <= 32)
    source = s.dram_i8[tisa.grid(host_addr, rows, cols, stride_bytes)]
    tisa.reads(s.load_stride[channel], source)
    tisa.writes(s.spad[dst])
    s.spad.next[dst] = tisa.pad_tile(source, 2, 2)


@gemmini.instruction
def matmul_preload(b: u32, accumulate: u16):
    s = tisa.get_state()
    tisa.requires(b < 8, accumulate <= 1)
    tisa.reads()
    tisa.writes(s.preload_b[0], s.accumulate[0])
    s.preload_b.next[0] = tisa.scalar(b)
    s.accumulate.next[0] = tisa.scalar(accumulate)


def _write_product(s, a, b_tile, c):
    accumulate = tisa.read_scalar(s.accumulate[0])
    tisa.requires(a < 8, c < 4, 0 <= accumulate, accumulate <= 1)
    product = tisa.matmul_int(s.spad[a], b_tile)
    s.acc.next[c] = tisa.select_tile(
        accumulate == 1, tisa.wrap_i32(s.acc[c] + product), tisa.wrap_i32(product)
    )


@gemmini.instruction
def matmul_compute_preloaded(a: u32, c: u32):
    s = tisa.get_state()
    b = tisa.read_scalar(s.preload_b[0])
    tisa.requires(0 <= b, b < 8)
    selected = s.spad[b]
    tisa.reads(s.spad[a], s.preload_b[0], selected, s.accumulate[0], s.acc[c])
    tisa.writes(s.weights[0], s.acc[c])
    s.weights.next[0] = selected
    _write_product(s, a, selected, c)


@gemmini.instruction
def matmul_compute_accumulated(a: u32, c: u32):
    s = tisa.get_state()
    tisa.reads(s.spad[a], s.weights[0], s.accumulate[0], s.acc[c])
    tisa.writes(s.acc[c])
    _write_product(s, a, s.weights[0], c)


@gemmini.instruction
def mvout(host_addr: u64, stride_bytes: u32, src: u32, rows: u16, cols: u16):
    s = tisa.get_state()
    end = host_addr + tisa.select_eq(rows, 1, 0, stride_bytes) + 4 * cols
    tisa.requires(src < 4, 0 < rows, rows <= 2, 0 < cols, cols <= 2,
                  4 * cols <= stride_bytes, end <= 64)
    region = tisa.grid(host_addr, rows, cols, stride_bytes)
    tisa.reads(s.acc[src])
    tisa.writes(s.dram_i32[region])
    s.dram_i32.next[region] = tisa.crop_tile(s.acc[src], rows, cols)
