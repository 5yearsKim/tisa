"""The signature and contract of a Python goal."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING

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
from .evaluation import GoalCheck, GoalEvaluation, element_coordinates, evaluate

if TYPE_CHECKING:
    from ..isa import ISA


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
        ranges = [range(evaluate(bound, None, dimensions)) for _, bound in self.loops]
        names = [name for name, _ in self.loops]
        for coordinates in product(*ranges):
            yield {**dimensions, **dict(zip(names, coordinates, strict=True))}

    def checks(
        self, values: GoalEvaluation, dimensions: Mapping[str, int]
    ) -> Iterator[GoalCheck]:
        """Yield a label, expected value and observed value for each predicate instance."""
        for indices in self.bindings(dimensions):
            left, op, right = (
                self.predicate.left,
                self.predicate.op,
                self.predicate.right,
            )
            if op == "==" and isinstance(left, Element):
                coordinates = element_coordinates(left, values, indices)
                yield (
                    element_name(left.name, coordinates),
                    evaluate(right, values, indices),
                    values.read(left.name, coordinates),
                )
            else:
                scope = ", ".join(f"{name}={indices[name]}" for name, _ in self.loops)
                label = f"{self.predicate} ({scope})" if scope else str(self.predicate)
                yield label, True, evaluate(self.predicate, values, indices)


@dataclass(frozen=True)
class GoalDefinition:
    isa: "ISA | None"
    name: str
    dimensions: tuple[str, ...]
    inputs: tuple[Tensor, ...]
    outputs: tuple[Tensor, ...]
    requirements: tuple[Comparison, ...]
    objective: str | None
    postconditions: tuple[Condition, ...]
    preconditions: tuple[Condition, ...]
    calls: tuple["GoalDefinition", ...] = ()

    @property
    def output(self) -> Tensor:
        """The output of a single-output goal."""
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
