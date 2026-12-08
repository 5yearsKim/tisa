"""Render a concrete TISA schedule into a C function."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ..dtype import FloatingType
from ..schedules.evaluation import TileSlot, expand_schedule, place_tensors
from ..states.definition import StateFieldType
from ..utils import validate_identifier
from .operands import ExportCall, ExportOperand, Pointer, PrepareCalls, slot_address

if TYPE_CHECKING:
    from ..schedules.definition import ScheduleDefinition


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
            dtype = tensor.layout.dtype
            if isinstance(dtype, FloatingType):
                c_type = {16: "_Float16", 32: "float", 64: "double"}[dtype.bits]
            else:
                c_type = f"{'int' if dtype.signed else 'uint'}{dtype.bits}_t"
            parameters.append(f"{qualifier}{c_type} *{tensor.name}")
        lines = ["#include <stdint.h>", ""]
        if self.preamble:
            lines.extend([self.preamble, ""])
        lines.append(f"void {symbol}({', '.join(parameters) or 'void'}) {{")
        lines.extend(f"    {line}" for line in self.prologue)
        for call in calls:
            source = self._render_call(schedule, call, fields, inputs)
            lines.extend(f"    {line}" for line in source.splitlines())
        lines.extend(f"    {line}" for line in self.epilogue)
        lines.extend(["}", ""])
        Path(path).write_text("\n".join(lines), encoding="utf-8")

    def _render_call(
        self,
        schedule: "ScheduleDefinition",
        call: ExportCall,
        fields: Mapping[str, StateFieldType],
        inputs: set[str],
    ) -> str:
        name, args = call
        definition = schedule.isa._instructions[name]
        if definition.c is None:
            raise ValueError(f"{name}: missing C template")
        operands = {
            parameter: self._operand(operand, fields, inputs)
            for parameter, operand in zip(definition.operands, args, strict=True)
        }
        return definition.c.format_map(operands)

    def _operand(
        self,
        operand: ExportOperand,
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
