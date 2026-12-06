"""Place tensors and expand captured schedules for concrete goal dimensions."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from math import prod
from typing import TypeAlias, TypeVar

from ..evaluation import comparison, scalar
from ..goals.definition import GoalDefinition
from ..nodes import BankAccess, Name
from ..states.definition import StateFieldType, format_dimension
from .definition import (
    Invocation,
    Local,
    Loop,
    Overwrite,
    ScheduleDefinition,
    StateFieldReference,
    Statement,
    UnrolledIterations,
)

ElementT = TypeVar("ElementT")
NestedTensor: TypeAlias = ElementT | list["NestedTensor[ElementT]"]


@dataclass(frozen=True)
class TileSlot:
    bank: str
    index: int


Operand = int | TileSlot


@dataclass(frozen=True)
class PlacedTensor:
    bank: str
    base: int
    shape: tuple[int, ...]

    def read(self, bank: Sequence[ElementT]) -> NestedTensor[ElementT]:
        """Read this contiguous placement as a nested tensor, or a scalar."""
        values = iter(bank[self.base : self.base + prod(self.shape)])

        def unpack(axis: int) -> NestedTensor[ElementT]:
            if axis == len(self.shape):
                return next(values)
            return [unpack(axis + 1) for _ in range(self.shape[axis])]

        return unpack(0)


class ScheduleNotApplicable(ValueError):
    """The requested shape falls outside a schedule's supported range."""


def validate_goal_shape(goal: GoalDefinition, shape: Mapping[str, int]) -> None:
    if shape.keys() != set(goal.dimensions):
        expected = ", ".join(goal.dimensions)
        raise ValueError(
            f"shape must provide exactly these goal dimensions: {expected}"
        )
    if any(type(size) is not int or size <= 0 for size in shape.values()):
        raise ValueError("shape dimensions must be positive integers")
    for predicate in goal.requirements:
        if not comparison(predicate, lambda node: scalar(node, shape)):
            raise ValueError(f"goal {goal.name!r} requires {predicate}")


def place_tensors(
    schedule: ScheduleDefinition,
    shape: Mapping[str, int],
    fields: Mapping[str, StateFieldType],
) -> dict[str, PlacedTensor]:
    validate_goal_shape(schedule.goal, shape)
    for predicate in schedule.requirements:
        if not comparison(predicate, lambda node: scalar(node, shape)):
            raise ScheduleNotApplicable(
                f"schedule {schedule.name!r} requires {predicate}"
            )

    tensors = {
        tensor.name: tensor
        for tensor in (*schedule.goal.inputs, *schedule.goal.outputs)
    }
    ends = {}
    placements = {}
    for placement in schedule.placements:
        bank = placement.bank
        layout = fields[bank]
        for name in placement.tensors:
            tensor = tensors[name]
            if layout.dtype != tensor.layout.dtype or len(layout.shape or ()) != 1:
                raise ValueError(
                    f"tensor {name!r} requires a flat {tensor.layout.dtype} bank"
                )
            base = ends.get(bank, 0)
            dimensions = tuple(
                dim if type(dim) is int else shape[format_dimension(dim)]
                for dim in tensor.layout.shape
            )
            placements[name] = PlacedTensor(bank, base, dimensions)
            ends[bank] = base + prod(dimensions)
            if ends[bank] > layout.shape[0]:
                raise ScheduleNotApplicable(
                    f"tensor {name!r} exceeds the capacity of bank {bank!r}"
                )
    return placements


def expand_schedule(
    schedule: ScheduleDefinition,
    shape: Mapping[str, int],
    fields: Mapping[str, StateFieldType],
    placements: Mapping[str, PlacedTensor],
    *,
    on_overwrite: Callable[[str | TileSlot], None] | None = None,
) -> Iterator[tuple[str, tuple[Operand, ...]]]:
    bases = {name: placement.base for name, placement in placements.items()}
    yield from _expand(schedule.body, dict(shape), bases, fields, on_overwrite)


def _expand(
    statements: Iterable[Statement],
    values: dict[str, Operand],
    bases: Mapping[str, int],
    fields: Mapping[str, StateFieldType],
    on_overwrite: Callable[[str | TileSlot], None] | None,
) -> Iterator[tuple[str, tuple[Operand, ...]]]:
    for statement in statements:
        if isinstance(statement, Local):
            node = statement.value
            if isinstance(node, BankAccess):
                bank = node.bank
                index = scalar(node.selector, values, bases)
                layout = fields[bank].shape or ()
                slots = layout[0] if len(layout) == 3 else 1
                if len(layout) < 2 or not 0 <= index < slots:
                    raise ValueError(f"invalid tile slot {bank}[{index}]")
                values[statement.name] = TileSlot(bank, index)
            else:
                values[statement.name] = scalar(node, values, bases)
        elif isinstance(statement, Loop):
            start = scalar(statement.start, values, bases)
            stop = scalar(statement.stop, values, bases)
            step = (
                1 if statement.step is None else scalar(statement.step, values, bases)
            )
            for index in range(start, stop, step):
                scope = {**values, statement.index: index}
                yield from _expand(statement.body, scope, bases, fields, on_overwrite)
        elif isinstance(statement, UnrolledIterations):
            start = scalar(statement.start, values, bases)
            stop = scalar(statement.stop, values, bases)
            step = scalar(statement.step, values, bases)
            for index in range(start, stop, step)[: statement.factor]:
                scope = {**values, statement.index: index}
                yield from _expand(statement.body, scope, bases, fields, on_overwrite)
        elif isinstance(statement, Invocation):
            operands = []
            for operand in statement.operands:
                value = values.get(operand.name) if isinstance(operand, Name) else None
                if not isinstance(value, TileSlot):
                    value = scalar(operand, values, bases)
                operands.append(value)
            yield statement.name, tuple(operands)
        elif isinstance(statement, Overwrite) and on_overwrite is not None:
            for location in statement.locations:
                if isinstance(location, StateFieldReference):
                    on_overwrite(location.name)
                else:
                    on_overwrite(values[location.name])
