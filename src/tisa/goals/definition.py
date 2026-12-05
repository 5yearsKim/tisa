"""The signature and contract of a Python goal."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .expression import Expression
from ..state_layout import StateFieldType

if TYPE_CHECKING:
    from ..isa import ISA


@dataclass(frozen=True)
class Tensor:
    name: str
    layout: StateFieldType


@dataclass(frozen=True)
class GoalDefinition:
    isa: "ISA | None"
    name: str
    dimensions: tuple[str, ...]
    inputs: tuple[Tensor, ...]
    output: Tensor
    requirements: tuple[str, ...]
    objective: str | None
    row: str
    column: str
    formula: Expression
    version: int | None = None

    @property
    def identity(self):
        return (self.name, self.version) if self.version is not None else None

    @property
    def expression(self):
        return str(self.formula)
