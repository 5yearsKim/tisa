"""Translate the example's weight-stationary matmul to Gemmini commands."""

from dataclasses import dataclass, replace
from math import prod

from tisa.schedules.evaluation import TileSlot, expand_schedule, place_tensors
from tisa.state_layout import get_state_fields

from .goal import matmul
from .instructions import gemmini


DIM = 2
ACC = 1 << 31
ACCUMULATE = 1 << 30
FULL_WIDTH = 1 << 29
GARBAGE = 0xffff_ffff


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
    scratchpad = {}
    outputs = {}
    selected_b = retained = store_stride = None
    accumulate = 0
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
            if channel not in loads or not (1 <= rows <= DIM and 1 <= cols <= DIM):
                raise ValueError("mvin requires a configured channel and a valid tile size")
            if loads[channel] < cols:
                raise ValueError("mvin stride is shorter than a row")
            source = _pointer(placements, "dram_i8", address, rows, cols, loads[channel])
            scratchpad[slot] = Tile(slot * DIM, rows, cols)
            commands.append(MoveIn(source, scratchpad[slot], channel))
        elif name == "matmul_preload":
            b, accumulate = args
            selected_b = _slot(b, "spad", fields)
            if accumulate not in (0, 1):
                raise ValueError("expected a one-bit accumulate flag")
        elif name in ("matmul_compute_preloaded", "matmul_compute_accumulated"):
            a_slot, c_slot = args
            a = scratchpad.get(_slot(a_slot, "spad", fields))
            c = _slot(c_slot, "acc", fields)
            reuse = name == "matmul_compute_accumulated"
            if not reuse:
                retained = scratchpad.get(selected_b)
            if selected_b is None or a is None or retained is None:
                raise ValueError(f"{name} requires initialized inputs and weights")
            size = (a.rows, retained.cols)
            if accumulate and outputs.get(c) != size:
                raise ValueError("accumulation requires an initialized output of the same size")
            outputs[c] = size
            output = Tile(ACC | (ACCUMULATE * accumulate) | (c * DIM), *size)
            weights = replace(retained, address=GARBAGE) if reuse else retained
            commands.append(Preload(weights, output))
            commands.append(Compute(a, Tile(GARBAGE, *size), reuse))
        elif name == "mvout":
            address, stride, src, rows, cols = args
            slot = _slot(src, "acc", fields)
            height, width = outputs.get(slot, (0, 0))
            if not (1 <= rows <= height and 1 <= cols <= width and 4 * cols <= stride):
                raise ValueError("mvout requires a computed tile and a valid store extent")
            dest = _pointer(placements, "dram_i32", address, rows, cols, stride)
            if store_stride != stride:
                commands.append(ConfigStore(stride))
                store_stride = stride
            commands.append(MoveOut(dest, Tile(ACC | FULL_WIDTH | (slot * DIM), rows, cols)))
        else:
            raise ValueError(f"unsupported Gemmini instruction {name!r}")
    return commands
