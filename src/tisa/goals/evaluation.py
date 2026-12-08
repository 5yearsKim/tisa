"""Evaluate a goal over entry inputs and the outputs of one execution."""

from __future__ import annotations

import operator
from collections.abc import Iterator, Mapping
from fractions import Fraction
from itertools import product
from math import isfinite
from typing import TYPE_CHECKING

from ..evaluation import ConditionValue, ScalarValue
from ..nodes import (
    Binary,
    Cast,
    Constant,
    Element,
    Expression,
    Name,
    Sum,
    TensorDType,
    element_name,
)

if TYPE_CHECKING:
    from ..instructions.simulation import Simulation
    from ..schedules.evaluation import NestedTensor, PlacedTensor
    from ..states.access import Address
    from ..verifier.symbolic_execution import SymbolicExecution
    from .definition import GoalDefinition


GoalCheck = tuple[str, ScalarValue | ConditionValue, ScalarValue | ConditionValue]


_OPERATORS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
    ">=": operator.ge,
    ">": operator.gt,
}


def element_coordinates(
    element: Element, values: GoalEvaluation, indices: Mapping[str, int]
) -> tuple[ScalarValue, ...]:
    return tuple(evaluate(index, values, indices) for index in element.indices)


def evaluate(
    node: Expression, values: GoalEvaluation | None, indices: Mapping[str, int]
) -> ScalarValue | ConditionValue:
    """Evaluate a scalar goal expression with the current tensor and index bindings."""
    match node:
        case Constant(value):
            return value
        case Name(name):
            return indices[name]
        case Element():
            return values.read(node.name, element_coordinates(node, values, indices))
        case Binary(left, op, right):
            return _OPERATORS[op](
                evaluate(left, values, indices), evaluate(right, values, indices)
            )
        case Cast(operand, dtype, overflow):
            if isinstance(dtype, TensorDType):
                raise ValueError(
                    "evaluate a concrete caller goal to resolve tensor.dtype"
                )
            return values.execution.cast(
                evaluate(operand, values, indices), dtype, overflow
            )
        case Sum(index, upper, term):
            stop = evaluate(upper, values, indices)
            return sum(
                evaluate(term, values, {**indices, index: i}) for i in range(stop)
            )
    raise TypeError(f"unsupported goal expression {type(node).__name__}")


class GoalEvaluation:
    def __init__(
        self,
        execution: Simulation | SymbolicExecution,
        inputs: Mapping[str, NestedTensor[ScalarValue]],
    ) -> None:
        self.execution = execution
        self.tensors = dict(inputs)

    def read(self, name: str, coordinates: tuple[ScalarValue, ...]) -> ScalarValue:
        def gather(
            elements: NestedTensor[ScalarValue], axis: int
        ) -> NestedTensor[ScalarValue]:
            if axis == len(coordinates):
                return elements
            index = coordinates[axis]
            if type(index) is int:
                if not 0 <= index < len(elements):
                    raise ValueError(
                        f"goal reads outside {element_name(name, coordinates)}"
                    )
                return gather(elements[index], axis + 1)
            self.execution.require(
                (index >= 0) & (index < len(elements)),
                f"goal reads outside {element_name(name, coordinates)}",
            )
            choices = [gather(child, axis + 1) for child in elements]
            return self.execution.select_value(index, choices)

        value = gather(self.tensors[name], 0)
        return (
            Fraction(value) if isinstance(value, float) and isfinite(value) else value
        )

    def preconditions(
        self, goal: GoalDefinition, shape: Mapping[str, int]
    ) -> Iterator[tuple[str, ConditionValue]]:
        for condition in goal.preconditions:
            for indices in condition.bindings(shape):
                yield (
                    str(condition.predicate),
                    evaluate(condition.predicate, self, indices),
                )

    def read_outputs(
        self, goal: GoalDefinition, placements: Mapping[str, PlacedTensor]
    ) -> set[Address]:
        addresses = set()
        for tensor in goal.outputs:
            region = placements[tensor.name]
            self.tensors[tensor.name] = region.read(self.execution.banks[region.bank])
            coordinates = product(*(range(size) for size in region.shape))
            for index, position in enumerate(coordinates, region.base):
                address = region.bank, index
                if address not in self.execution.written:
                    raise ValueError(
                        f"counterexample at {element_name(tensor.name, position)}: "
                        "schedule left output unwritten"
                    )
                addresses.add(address)
        return addresses

    def checks(
        self, goal: GoalDefinition, shape: Mapping[str, int]
    ) -> Iterator[GoalCheck]:
        for condition in goal.postconditions:
            yield from condition.checks(self, shape)
