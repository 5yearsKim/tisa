"""Address resolution and operand types for schedule export."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING

from ..schedules.evaluation import Operand, PlacedTensor, TileSlot
from ..states.access import ELEMENT_BYTES
from ..states.definition import StateFieldType

if TYPE_CHECKING:
    from ..schedules.definition import ScheduleDefinition


@dataclass(frozen=True)
class Pointer:
    tensor: str
    byte_offset: int


ExpandedCall = tuple[str, tuple[Operand, ...]]
ExportOperand = Operand | Pointer
ExportCall = tuple[str, tuple[ExportOperand, ...]]
PrepareCalls = Callable[
    ["ScheduleDefinition", Mapping[str, PlacedTensor], Iterable[ExpandedCall]],
    Iterable[ExportCall],
]


def tensor_pointer(
    placements: Mapping[str, PlacedTensor],
    fields: Mapping[str, StateFieldType],
    bank: str,
    address: int,
    *,
    rows: int,
    cols: int,
    stride: int,
) -> Pointer:
    """Find the tensor containing a rectangular transfer at a bank byte address."""
    width = ELEMENT_BYTES[fields[bank].dtype]
    if (
        rows < 1
        or cols < 1
        or stride < cols * width
        or address % width
        or stride % width
    ):
        raise ValueError(f"invalid DMA extent or alignment at {bank} byte {address}")
    end = address + (rows - 1) * stride + cols * width
    for name, placement in placements.items():
        base = placement.base * width
        limit = base + prod(placement.shape) * width
        if placement.bank == bank and base <= address and end <= limit:
            return Pointer(name, address - base)
    raise ValueError(f"DMA at {bank} byte {address} crosses a tensor boundary")


def slot_address(
    operand: Operand, bank: str, fields: Mapping[str, StateFieldType], *, stride: int
) -> int:
    """Convert a tile slot to an address in the target's declared units."""
    if type(stride) is not int or stride <= 0:
        raise ValueError(f"{bank} slot stride must be a positive integer")
    if isinstance(operand, TileSlot):
        if operand.bank != bank:
            raise ValueError(f"expected {bank} slot, got {operand.bank}")
        operand = operand.index
    shape = fields[bank].shape or ()
    slots = shape[0] if len(shape) == 3 else int(len(shape) == 2)
    if not 0 <= operand < slots:
        raise ValueError(f"invalid {bank} slot {operand}")
    return operand * stride
