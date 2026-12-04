import tisa
from tisa import u16, u32

if __package__:
    from .state import SampleState
else:
    from state import SampleState


sample = tisa.ISA("sample", state=SampleState)


@sample.instruction
def slice_copy(dst: u32, src: u32, length: u32):
    s = tisa.get_state()
    tisa.requires(src + length <= 6, dst + length <= 6)
    tisa.reads(s.buf[src : src + length])
    tisa.writes(s.buf[dst : dst + length])
    s.buf.next[dst : dst + length] = s.buf[src : src + length]


@sample.instruction
def mma(c: u32, a: u32, b: u32):
    s = tisa.get_state()
    tisa.requires(c < 2, a < 2, b < 2)
    tisa.reads(s.spad[a], s.spad[b], s.acc[c])
    tisa.writes(s.acc[c])
    s.acc.next[c] = tisa.wrap_i32(s.acc[c] + tisa.matmul_int(s.spad[a], s.spad[b]))


@sample.instruction
def zero(c: u32):
    s = tisa.get_state()
    tisa.requires(c < 2)
    tisa.reads()
    tisa.writes(s.acc[c])
    s.acc.next[c] = tisa.tile_literal((0, 0), (0, 0))


@sample.instruction
def load(dst: u32, offset: u32, stride: u32, rows: u16, cols: u16):
    s = tisa.get_state()
    end = offset + tisa.select_eq(rows, 1, 0, stride) + cols
    tisa.requires(dst < 2, 0 < rows, rows <= 2, 0 < cols, cols <= 2,
                  cols <= stride, end <= 64)
    tisa.reads(s.host_i8[0:64])
    tisa.writes(s.spad[dst])
    s.spad.next[dst] = tisa.pad_tile(s.host_i8[tisa.grid(offset, rows, cols, stride)], 2, 2)


@sample.instruction
def store(src: u32, offset: u32, stride: u32, rows: u16, cols: u16):
    s = tisa.get_state()
    end = offset + tisa.select_eq(rows, 1, 0, stride) + cols
    tisa.requires(src < 2, 0 < rows, rows <= 2, 0 < cols, cols <= 2,
                  cols <= stride, end <= 64)
    tisa.reads(s.acc[src])
    tisa.writes_within(s.host_i32[0:64])
    region = tisa.grid(4 * offset, rows, cols, 4 * stride)
    s.host_i32.next[region] = tisa.crop_tile(s.acc[src], rows, cols)
