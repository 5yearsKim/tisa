"""Evaluate a contract over entry inputs and the outputs of one execution."""

from __future__ import annotations

import operator
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import isfinite
from typing import TYPE_CHECKING, Generic, TypeVar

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
    from ..instructions.simulator import Simulator
    from ..schedules.evaluation import NestedTensor, PlacedTensor
    from ..states.access import Address
    from .definition import ContractDefinition


ContractCheck = tuple[str, ScalarValue | ConditionValue, ScalarValue | ConditionValue]
BoundsRequirement = tuple[ConditionValue, str]
ValueT = TypeVar("ValueT")


@dataclass(frozen=True)
class Evaluated(Generic[ValueT]):
    """An evaluated value and the symbolic bounds required to use it."""

    value: ValueT
    bounds: tuple[BoundsRequirement, ...] = ()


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


def evaluate(
    node: Expression,
    tensors: Mapping[str, NestedTensor[ScalarValue]],
    indices: Mapping[str, int],
) -> Evaluated[ScalarValue | ConditionValue]:
    """Evaluate a scalar contract expression and collect its symbolic bounds."""
    bounds: list[BoundsRequirement] = []

    def visit(
        expression: Expression, bindings: Mapping[str, int]
    ) -> ScalarValue | ConditionValue:
        match expression:
            case Constant(value):
                return value
            case Name(name):
                return bindings[name]
            case Element(name, subscripts):
                coordinates = tuple(visit(index, bindings) for index in subscripts)
                result = read_element(name, tensors[name], coordinates)
                bounds.extend(result.bounds)
                return result.value
            case Binary(left, op, right):
                return _OPERATORS[op](visit(left, bindings), visit(right, bindings))
            case Cast(operand, dtype, overflow):
                from ..instructions.simulator import Simulator

                if isinstance(dtype, TensorDType):
                    raise ValueError(
                        "evaluate a concrete caller contract to resolve tensor.dtype"
                    )
                return Simulator.cast(visit(operand, bindings), dtype, overflow)
            case Sum(index, upper, term):
                return sum(
                    visit(term, {**bindings, index: i})
                    for i in range(visit(upper, bindings))
                )
        raise TypeError(f"unsupported contract expression {type(expression).__name__}")

    value = visit(node, indices)
    return Evaluated(value, tuple(bounds))


def read_element(
    name: str,
    tensor: NestedTensor[ScalarValue],
    coordinates: tuple[ScalarValue, ...],
) -> Evaluated[ScalarValue]:
    """Read a tensor element and collect bounds for symbolic indices."""
    bounds: list[BoundsRequirement] = []

    def gather(
        elements: NestedTensor[ScalarValue], axis: int
    ) -> NestedTensor[ScalarValue]:
        if axis == len(coordinates):
            return elements
        index = coordinates[axis]
        size = len(elements)
        if type(index) is int:
            if not 0 <= index < size:
                raise ValueError(
                    f"contract reads outside {element_name(name, coordinates)}"
                )
            return gather(elements[index], axis + 1)

        from ..instructions.simulator import Simulator

        message = f"contract reads outside {element_name(name, coordinates)}"
        if size == 0:
            raise ValueError(message)
        bounds.append(((index >= 0) & (index < size), message))
        choices = [gather(child, axis + 1) for child in elements]
        return Simulator.select_value(index, choices)

    value = gather(tensor, 0)
    if isinstance(value, float) and isfinite(value):
        value = Fraction(value)
    return Evaluated(value, tuple(bounds))


def read_outputs(
    simulator: Simulator,
    contract: ContractDefinition,
    placements: Mapping[str, PlacedTensor],
) -> tuple[dict[str, NestedTensor[ScalarValue]], set[Address]]:
    """Read the output tensors and return the addresses they occupy."""
    outputs = {}
    addresses = set()
    for tensor in contract.outputs:
        region = placements[tensor.name]
        coordinates = product(*(range(size) for size in region.shape))
        for index, position in enumerate(coordinates, region.base):
            address = region.bank, index
            if address not in simulator.written:
                raise ValueError(
                    f"counterexample at {element_name(tensor.name, position)}: "
                    "schedule left output unwritten"
                )
            addresses.add(address)
        outputs[tensor.name] = region.read(simulator.banks[region.bank])
    return outputs, addresses
