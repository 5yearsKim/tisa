"""Signatures and conditions for TISA contracts."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING

from ..evaluation import ConditionValue, ScalarValue, comparison, scalar
from ..nodes import (
    Binary,
    Comparison,
    Constant,
    Element,
    Expression,
    Name,
    element_name,
)
from ..states.definition import StateFieldType
from .evaluation import ContractCheck, Evaluated, evaluate, read_element

if TYPE_CHECKING:
    from ..isa import ISA
    from ..schedules.evaluation import NestedTensor


@dataclass(frozen=True)
class Tensor:
    name: str
    layout: StateFieldType
    bank: str | None = None


@dataclass(frozen=True)
class Condition:
    loops: tuple[tuple[str, Constant | Name], ...]
    predicate: Binary

    def bindings(self, dimensions: Mapping[str, int]) -> Iterator[dict[str, int]]:
        ranges = [range(scalar(bound, dimensions)) for _, bound in self.loops]
        names = [name for name, _ in self.loops]
        for coordinates in product(*ranges):
            yield {**dimensions, **dict(zip(names, coordinates, strict=True))}

    def checks(
        self,
        tensors: Mapping[str, NestedTensor[ScalarValue]],
        dimensions: Mapping[str, int],
    ) -> Iterator[Evaluated[ContractCheck]]:
        """Yield each predicate's check and the bounds it needs."""
        for indices in self.bindings(dimensions):
            left, op, right = (
                self.predicate.left,
                self.predicate.op,
                self.predicate.right,
            )
            if op == "==" and isinstance(left, Element):
                subscripts = tuple(
                    evaluate(index, tensors, indices) for index in left.indices
                )
                coordinates = tuple(subscript.value for subscript in subscripts)
                expected = evaluate(right, tensors, indices)
                actual = read_element(left.name, tensors[left.name], coordinates)
                bounds = tuple(
                    bound
                    for result in (*subscripts, expected, actual)
                    for bound in result.bounds
                )
                yield Evaluated(
                    (
                        element_name(left.name, coordinates),
                        expected.value,
                        actual.value,
                    ),
                    bounds,
                )
            else:
                scope = ", ".join(f"{name}={indices[name]}" for name, _ in self.loops)
                label = f"{self.predicate} ({scope})" if scope else str(self.predicate)
                result = evaluate(self.predicate, tensors, indices)
                yield Evaluated((label, True, result.value), result.bounds)


class ContractShapeNotApplicable(ValueError):
    """The requested shape falls outside a contract's supported range."""


@dataclass(frozen=True)
class ContractDefinition:
    isa: "ISA | None"
    name: str
    dimensions: tuple[str, ...]
    inputs: tuple[Tensor, ...]
    outputs: tuple[Tensor, ...]
    requirements: tuple[Comparison, ...]
    objective: str | None
    postconditions: tuple[Condition, ...]
    preconditions: tuple[Condition, ...]
    calls: tuple["ContractDefinition", ...] = ()

    def validate_shape(self, shape: Mapping[str, int]) -> None:
        """Validate dimension values and the contract's shape requirements."""
        if shape.keys() != set(self.dimensions):
            expected = ", ".join(self.dimensions)
            raise ValueError(
                f"shape must provide exactly these contract dimensions: {expected}"
            )
        if any(type(size) is not int or size <= 0 for size in shape.values()):
            raise ValueError("shape dimensions must be positive integers")
        for predicate in self.requirements:
            if not comparison(predicate, lambda node: scalar(node, shape)):
                raise ContractShapeNotApplicable(f"contract {self.name!r} requires {predicate}")

    def evaluate_preconditions(
        self,
        inputs: Mapping[str, NestedTensor[ScalarValue]],
        shape: Mapping[str, int],
    ) -> Iterator[Evaluated[tuple[str, ConditionValue]]]:
        """Yield each input predicate and the bounds it needs."""
        for condition in self.preconditions:
            label = str(condition.predicate)
            for indices in condition.bindings(shape):
                result = evaluate(condition.predicate, inputs, indices)
                yield Evaluated((label, result.value), result.bounds)

    def evaluate_postconditions(
        self,
        tensors: Mapping[str, NestedTensor[ScalarValue]],
        shape: Mapping[str, int],
    ) -> Iterator[Evaluated[ContractCheck]]:
        """Yield checks over the original inputs and final outputs."""
        for condition in self.postconditions:
            yield from condition.checks(tensors, shape)

    @property
    def output(self) -> Tensor:
        """The output of a single-output contract."""
        (output,) = self.outputs
        return output

    def _output_equation(self) -> Binary:
        (condition,) = self.postconditions
        predicate = condition.predicate
        if (
            predicate.op != "=="
            or not isinstance(predicate.left, Element)
            or predicate.left.name != self.output.name
        ):
            raise ValueError("expected one output equation")
        return predicate

    @property
    def output_indices(self) -> tuple[str, ...]:
        return tuple(map(str, self._output_equation().left.indices))

    @property
    def formula(self) -> Expression:
        return self._output_equation().right

    @property
    def expression(self) -> str:
        return str(self.formula)
