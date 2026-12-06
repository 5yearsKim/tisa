import tisa
from tisa import u16, u32

from .state import SampleState

sample = tisa.ISA("sample", state=SampleState)


@sample.instruction
def slice_copy(dst: u32, src: u32, length: u32) -> None:
    s = tisa.get_state()
    tisa.requires(src + length <= 6, dst + length <= 6)
    s.buf.next[dst : dst + length] = s.buf[src : src + length]


@sample.instruction
def mma(c: u32, a: u32, b: u32) -> None:
    s = tisa.get_state()
    tisa.requires(c < 2, a < 2, b < 2)
    s.acc.next[c] = tisa.cast(
        s.acc[c] + tisa.matmul_int(s.spad[a], s.spad[b]), dtype="i32", overflow="wrap"
    )


@sample.instruction
def zero(c: u32) -> None:
    s = tisa.get_state()
    tisa.requires(c < 2)
    s.acc.next[c] = tisa.tile_literal((0, 0), (0, 0))


@sample.instruction
def load(dst: u32, offset: u32, stride: u32, rows: u16, cols: u16) -> None:
    s = tisa.get_state()
    end = offset + (0 if rows == 1 else stride) + cols
    tisa.requires(
        dst < 2, 0 < rows, rows <= 2, 0 < cols, cols <= 2, cols <= stride, end <= 64
    )
    s.spad.next[dst] = tisa.pad_tile(
        s.host_i8[tisa.grid(offset, rows, cols, stride)], 2, 2
    )


@sample.instruction
def store(src: u32, offset: u32, stride: u32, rows: u16, cols: u16) -> None:
    s = tisa.get_state()
    end = offset + (0 if rows == 1 else stride) + cols
    tisa.requires(
        src < 2, 0 < rows, rows <= 2, 0 < cols, cols <= 2, cols <= stride, end <= 64
    )
    tisa.writes_within(s.host_i32[0:64])
    region = tisa.grid(4 * offset, rows, cols, 4 * stride)
    s.host_i32.next[region] = tisa.crop_tile(s.acc[src], rows, cols)
