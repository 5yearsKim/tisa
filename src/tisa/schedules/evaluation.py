"""Place tensors and expand captured schedules for concrete goal dimensions."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from math import prod
from typing import TypeAlias, TypeVar

from ..evaluation import comparison, scalar
from ..goals.definition import GoalDefinition
from ..nodes import BankAccess, Expression, Name
from ..states.definition import Dimension, StateFieldType, format_dimension
from ..tile_ir.lowering import lower_rule
from ..tile_ir.views import (
    Slot,
    TileName,
    View,
    ViewExpression,
    argument_view,
    resolve_view,
)
from .definition import (
    Conditional,
    Invocation,
    Local,
    Loop,
    Overwrite,
    ScheduleDefinition,
    StateFieldReference,
    Statement,
    TileCall,
    TileRuleCall,
    UnrolledIterations,
    ViewBinding,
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


class GoalShapeNotApplicable(ValueError):
    """The requested shape falls outside a goal's supported range."""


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
            raise GoalShapeNotApplicable(f"goal {goal.name!r} requires {predicate}")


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

    ends = {}
    placements = {}
    for bank, name, tensor_layout, capacity in tensor_banks(schedule, fields):
        base = ends.get(bank, 0)
        dimensions = tuple(
            dim if type(dim) is int else shape[format_dimension(dim)]
            for dim in tensor_layout.shape
        )
        placements[name] = PlacedTensor(bank, base, dimensions)
        ends[bank] = base + prod(dimensions)
        if ends[bank] > capacity:
            raise ScheduleNotApplicable(
                f"tensor {name!r} exceeds the capacity of bank {bank!r}"
            )
    return placements


def tensor_banks(
    schedule: ScheduleDefinition, fields: Mapping[str, StateFieldType]
) -> Iterator[tuple[str, str, StateFieldType, int]]:
    """Yield validated tensor layouts in their allocation order."""
    tensors = {
        tensor.name: tensor
        for tensor in (*schedule.goal.inputs, *schedule.goal.outputs)
    }
    for placement in schedule.placements:
        bank = placement.bank
        layout = fields[bank]
        for name in placement.tensors:
            tensor = tensors[name]
            if tensor.bank is not None and tensor.bank != bank:
                raise ValueError(f"tensor {name!r} requires bank {tensor.bank!r}")
            if layout.dtype != tensor.layout.dtype or len(layout.shape or ()) != 1:
                raise ValueError(
                    f"tensor {name!r} requires a flat {tensor.layout.dtype} bank"
                )
            yield bank, name, tensor.layout, layout.shape[0]


def expand_schedule(
    schedule: ScheduleDefinition,
    shape: Mapping[str, int],
    fields: Mapping[str, StateFieldType],
    placements: Mapping[str, PlacedTensor],
    *,
    on_overwrite: Callable[[str | TileSlot], None] | None = None,
) -> Iterator[tuple[str, tuple[Operand, ...]]]:
    bases = {name: placement.base for name, placement in placements.items()}
    context = Expansion(schedule, bases, fields, on_overwrite)
    values = {
        name: argument_view(schedule.isa.locations.banks[placement.bank], placement)
        for name, placement in placements.items()
    }
    yield from context.expand(schedule.body, {**shape, **values})


class Expansion:
    def __init__(
        self,
        schedule: ScheduleDefinition,
        bases: Mapping[str, int],
        fields: Mapping[str, StateFieldType],
        on_overwrite: Callable[[str | TileSlot], None] | None,
    ) -> None:
        self.schedule = schedule
        self.bases = bases
        self.fields = fields
        self.on_overwrite = on_overwrite

    def expand(
        self, statements: Iterable[Statement], values: dict[str, Operand | View]
    ) -> Iterator[tuple[str, tuple[Operand, ...]]]:
        def evaluate(expression: Expression) -> int:
            return scalar(expression, values, self.bases)

        for statement in statements:
            if isinstance(statement, Local):
                node = statement.value
                if isinstance(node, BankAccess):
                    bank = node.bank
                    index = evaluate(node.selector)
                    layout = self.fields[bank].shape or ()
                    slots = layout[0] if len(layout) == 3 else 1
                    if len(layout) < 2 or not 0 <= index < slots:
                        raise ValueError(f"invalid tile slot {bank}[{index}]")
                    values[statement.name] = TileSlot(bank, index)
                else:
                    values[statement.name] = evaluate(node)
            elif isinstance(statement, (Loop, UnrolledIterations)):
                start, stop = evaluate(statement.start), evaluate(statement.stop)
                step = 1 if statement.step is None else evaluate(statement.step)
                indices = range(start, stop, step)
                if isinstance(statement, UnrolledIterations):
                    indices = indices[: statement.factor]
                for index in indices:
                    yield from self.expand(
                        statement.body, {**values, statement.index: index}
                    )
            elif isinstance(statement, Conditional):
                arm = (
                    statement.when_true
                    if comparison(statement.condition, evaluate)
                    else statement.when_false
                )
                yield from self.expand(arm, values.copy())
            elif isinstance(statement, ViewBinding):
                view = resolve_view(statement.view, values, self.bases)
                values[statement.name] = (
                    view.with_shape(view.shape) if view.whole_slot else view
                )
            elif isinstance(statement, TileCall):
                yield from self.tile_call(statement, values)
            elif isinstance(statement, Invocation):
                if self.schedule.tile_ir_only:
                    raise ValueError(
                        f"tile_ir_only schedule contains instruction {statement.name!r}"
                    )
                operands = []
                for operand in statement.operands:
                    if isinstance(operand, (Slot, TileName)):
                        view = resolve_view(operand, values, self.bases)
                        operands.append(TileSlot(view.bank.name, view.slot))
                        continue
                    value = (
                        values.get(operand.name) if isinstance(operand, Name) else None
                    )
                    operands.append(
                        value if isinstance(value, TileSlot) else evaluate(operand)
                    )
                yield statement.name, tuple(operands)
            elif isinstance(statement, Overwrite) and self.on_overwrite is not None:
                for location in statement.locations:
                    if isinstance(location, StateFieldReference):
                        self.on_overwrite(location.name)
                    elif isinstance(location, (Slot, TileName)):
                        view = resolve_view(location, values, self.bases)
                        self.on_overwrite(TileSlot(view.bank.name, view.slot))
                    else:
                        self.on_overwrite(values[location.name])

    def tile_call(
        self, statement: TileCall, values: dict[str, Operand | View]
    ) -> Iterator[tuple[str, tuple[Operand, ...]]]:
        try:
            match, operands, dimensions = self.match_rule(statement, values)
            calls, result = lower_rule(
                self.schedule.isa, match.rule, operands, dimensions
            )
        except (TypeError, ValueError, ArithmeticError) as error:
            raise ValueError(
                f"{statement.location}: {statement.name}: {error}"
            ) from error
        if statement.result is not None:
            values[statement.result] = result
        yield from calls

    def match_rule(
        self, statement: TileCall, values: Mapping[str, Operand | View]
    ) -> tuple[TileRuleCall, dict[str, View | int], dict[Dimension, int]]:
        matches = []
        failures = []
        for alternative in statement.alternatives:
            try:
                operands = {
                    name: (
                        resolve_view(operand, values, self.bases)
                        if isinstance(operand, ViewExpression)
                        else scalar(operand, values, self.bases)
                    )
                    for name, operand in alternative.operands
                }
                bound, dimensions = alternative.rule.bind(operands)
            except ValueError as error:
                failures.append(str(error))
                continue
            matches.append((alternative, bound, dimensions))
        if not matches:
            raise ValueError(
                "no matching tile rule: " + "; ".join(dict.fromkeys(failures))
            )
        if len(matches) > 1:
            names = ", ".join(
                rule.rule.source.function.__name__ for rule, _, _ in matches
            )
            raise ValueError(f"ambiguous tile rules: {names}")
        return matches[0]
