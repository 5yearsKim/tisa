"""Translate the example's weight-stationary matmul to Gemmini commands."""

from dataclasses import dataclass
from math import prod

from tisa.schedules.evaluation import TileSlot, expand_schedule, place_tensors
from tisa.state_layout import get_state_fields

from .goal import matmul
from .instructions import gemmini
from .state import ACC, ACCUMULATE, ACC_SLOTS, FULL_WIDTH, GARBAGE, SPAD_SLOTS, TILE_SIZE


@dataclass(frozen=True)
class Tile:
    address: int
    rows: int
    cols: int


@dataclass(frozen=True)
class Pointer:
    tensor: str
    byte_offset: int


@dataclass(frozen=True)
class ConfigWS:
    """Select weight-stationary execution with identity scaling."""


@dataclass(frozen=True)
class ConfigLoad:
    stride: int
    channel: int


@dataclass(frozen=True)
class ConfigStore:
    stride: int


@dataclass(frozen=True)
class MoveIn:
    source: Pointer
    dest: Tile
    channel: int


@dataclass(frozen=True)
class MoveOut:
    dest: Pointer
    source: Tile


@dataclass(frozen=True)
class Preload:
    weights: Tile
    output: Tile


@dataclass(frozen=True)
class Compute:
    a: Tile
    bias: Tile
    reuse_weights: bool


def _slot(operand, bank, fields):
    if isinstance(operand, TileSlot):
        if operand.bank != bank:
            raise ValueError(f"expected {bank} slot, got {operand.bank}")
        operand = operand.index
    if not 0 <= operand < fields[bank].shape[0]:
        raise ValueError(f"invalid {bank} slot {operand}")
    return operand


def _pointer(placements, bank, address, rows, cols, stride):
    width = 4 if bank == "dram_i32" else 1
    end = address + (rows - 1) * stride + cols * width
    for name, placement in placements.items():
        base = placement.base * width
        limit = base + prod(placement.shape) * width
        if placement.bank == bank and base <= address and end <= limit:
            return Pointer(name, address - base)
    raise ValueError(f"DMA at {bank} byte {address} crosses a tensor boundary")


def _cells(row, rows, cols):
    return {(r, c) for r in range(row, row + rows) for c in range(cols)}


def lower_gemmini(schedule, *, shape):
    """Return a reusable list of commands for one concrete Gemmini matmul."""
    if schedule.isa is not gemmini or schedule.goal is not matmul:
        raise ValueError("expected a schedule for the example Gemmini matmul goal")
    fields = get_state_fields(gemmini.state)
    placements = place_tensors(schedule, shape, fields)
    if {name: p.bank for name, p in placements.items()} != {
        "A": "dram_i8", "B": "dram_i8", "C": "dram_i32"
    }:
        raise ValueError("expected A and B in dram_i8 and C in dram_i32")

    commands = [ConfigWS()]
    loads = {}
    initialized_spad = set()
    initialized_acc = set()
    output = store_stride = None
    retained = False
    for name, args in expand_schedule(schedule, shape, fields, placements):
        if name == "config_mvin":
            stride, channel = args
            if channel not in (0, 1, 2) or not 0 < stride <= 0x7fff_ffff:
                raise ValueError("invalid Gemmini load configuration")
            loads[channel] = stride
            commands.append(ConfigLoad(stride, channel))
        elif name == "mvin":
            address, dst, rows, cols, channel = args
            slot = _slot(dst, "spad", fields)
            if channel not in loads or not (1 <= rows <= TILE_SIZE and 1 <= cols <= TILE_SIZE):
                raise ValueError("mvin requires a configured channel and a valid tile size")
            if loads[channel] < cols:
                raise ValueError("mvin stride is shorter than a row")
            source = _pointer(placements, "dram_i8", address, rows, cols, loads[channel])
            initialized_spad.difference_update(_cells(slot * TILE_SIZE, TILE_SIZE, TILE_SIZE))
            initialized_spad.update(_cells(slot * TILE_SIZE, rows, cols))
            commands.append(MoveIn(source, Tile(slot * TILE_SIZE, rows, cols), channel))
        elif name == "matmul_preload":
            src_addr, src_rows, src_cols, dst_addr, dst_rows, dst_cols = args
            if not all(1 <= n <= TILE_SIZE for n in (src_rows, src_cols, dst_rows, dst_cols)):
                raise ValueError("preload tile dimensions are outside the array")
            if src_addr != GARBAGE and not 0 <= src_addr <= SPAD_SLOTS * TILE_SIZE - src_rows:
                raise ValueError("preload source exceeds scratchpad rows")
            if dst_addr != GARBAGE and (
                not ACC <= dst_addr <= GARBAGE or
                (dst_addr & (ACCUMULATE - 1)) + dst_rows > ACC_SLOTS * TILE_SIZE
            ):
                raise ValueError("preload requires an accumulator destination or GARBAGE")
            if src_addr != GARBAGE and not _cells(src_addr, src_rows, src_cols) <= initialized_spad:
                raise ValueError("preload reads uninitialized scratchpad data")
            output = Tile(dst_addr, dst_rows, dst_cols)
            commands.append(Preload(Tile(src_addr, src_rows, src_cols), output))
        elif name in ("matmul_compute_preloaded", "matmul_compute_accumulated"):
            a_slot, depth = args
            slot = _slot(a_slot, "spad", fields)
            if output is None or not 1 <= depth <= TILE_SIZE:
                raise ValueError("compute requires a preload and a valid reduction depth")
            reuse = name == "matmul_compute_accumulated"
            if reuse and not retained:
                raise ValueError("no active weights to reuse")
            a = Tile(slot * TILE_SIZE, output.rows, depth)
            if not _cells(a.address, a.rows, a.cols) <= initialized_spad:
                raise ValueError("compute reads uninitialized scratchpad data")
            if output.address != GARBAGE:
                cells = _cells(output.address & (ACCUMULATE - 1), output.rows, output.cols)
                if output.address & ACCUMULATE and not cells <= initialized_acc:
                    raise ValueError("accumulation requires an initialized output")
                initialized_acc.update(cells)
            commands.append(Compute(a, Tile(GARBAGE, output.rows, output.cols), reuse))
            retained = True
            output = None
        elif name == "mvout":
            address, stride, src, rows, cols = args
            slot = _slot(src, "acc", fields)
            if not (1 <= rows <= TILE_SIZE and 1 <= cols <= TILE_SIZE and 4 * cols <= stride):
                raise ValueError("mvout requires a valid store extent")
            if not _cells(slot * TILE_SIZE, rows, cols) <= initialized_acc:
                raise ValueError("mvout requires a computed tile")
            dest = _pointer(placements, "dram_i32", address, rows, cols, stride)
            if store_stride != stride:
                commands.append(ConfigStore(stride))
                store_stride = stride
            commands.append(MoveOut(dest, Tile(ACC | FULL_WIDTH | (slot * TILE_SIZE), rows, cols)))
        else:
            raise ValueError(f"unsupported Gemmini instruction {name!r}")
    return commands
