"""Render C instruction templates and resolve addresses for schedule export."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from math import prod
from pathlib import Path
from typing import TYPE_CHECKING

from .schedules.evaluation import (
    Operand,
    PlacedTensor,
    TileSlot,
    expand_schedule,
    place_tensors,
)
from .states.access import ELEMENT_BYTES
from .states.definition import StateFieldType
from .utils import validate_identifier

if TYPE_CHECKING:
    from .schedules.definition import ScheduleDefinition


@dataclass(frozen=True)
class Pointer:
    tensor: str
    byte_offset: int


ExpandedCall = tuple[str, tuple[Operand, ...]]
ExportCall = tuple[str, tuple[int | TileSlot | Pointer, ...]]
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


@dataclass(frozen=True)
class CExporter:
    """Describe the C environment and operand conversions for an ISA."""

    preamble: str = ""
    prologue: tuple[str, ...] = ()
    epilogue: tuple[str, ...] = ()
    slot_strides: Mapping[str, int] = field(default_factory=dict)
    prepare_calls: PrepareCalls | None = None
    default_symbol: str | None = None

    def write(
        self,
        schedule: "ScheduleDefinition",
        path: str | Path,
        *,
        shape: Mapping[str, int],
        symbol: str | None = None,
    ) -> None:
        """Render one callable C function for a concrete schedule shape."""
        if symbol is None:
            symbol = self.default_symbol or schedule.name
        validate_identifier(symbol)
        fields = schedule.isa.state or {}
        placements = place_tensors(schedule, shape, fields)
        expanded = expand_schedule(schedule, shape, fields, placements)
        calls = (
            expanded
            if self.prepare_calls is None
            else self.prepare_calls(schedule, placements, expanded)
        )

        inputs = {tensor.name for tensor in schedule.goal.inputs}
        parameters = []
        for tensor in (*schedule.goal.inputs, *schedule.goal.outputs):
            qualifier = "const " if tensor.name in inputs else ""
            bits = 8 * ELEMENT_BYTES[tensor.layout.dtype]
            parameters.append(f"{qualifier}int{bits}_t *{tensor.name}")
        lines = ["#include <stdint.h>", ""]
        if self.preamble:
            lines.extend([self.preamble, ""])
        lines.append(f"void {symbol}({', '.join(parameters) or 'void'}) {{")
        lines.extend(f"    {line}" for line in self.prologue)
        for name, args in calls:
            definition = schedule.isa._instructions[name]
            if definition.c is None:
                raise ValueError(f"{name}: missing C template")
            operands = {
                parameter: self._operand(operand, fields, inputs)
                for parameter, operand in zip(definition.operands, args, strict=True)
            }
            lines.extend(
                f"    {line}" for line in definition.c.format_map(operands).splitlines()
            )
        lines.extend(f"    {line}" for line in self.epilogue)
        lines.extend(["}", ""])
        Path(path).write_text("\n".join(lines), encoding="utf-8")

    def _operand(
        self,
        operand: int | TileSlot | Pointer,
        fields: Mapping[str, StateFieldType],
        inputs: set[str],
    ) -> str:
        if isinstance(operand, Pointer):
            qualifier = "const " if operand.tensor in inputs else ""
            return f"(({qualifier}uint8_t *){operand.tensor} + {operand.byte_offset})"
        if isinstance(operand, TileSlot):
            stride = self.slot_strides.get(operand.bank)
            if stride is None:
                raise ValueError(f"no slot stride declared for {operand.bank!r}")
            operand = slot_address(operand, operand.bank, fields, stride=stride)
        return str(operand)
