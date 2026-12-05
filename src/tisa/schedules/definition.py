"""Tensor placements and ordered schedule statements."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..goals.definition import GoalDefinition
from ..nodes import BankAccess, Binary, Call, Comparison, Constant, Name

if TYPE_CHECKING:
    from ..isa import ISA


ScalarExpression = Constant | Name | Binary | Call


@dataclass(frozen=True)
class StateFieldReference:
    name: str


@dataclass(frozen=True)
class Placement:
    kind: str
    tensors: tuple[str, ...]
    bank: str


@dataclass(frozen=True)
class Local:
    name: str
    value: ScalarExpression | BankAccess


@dataclass(frozen=True)
class Invocation:
    name: str
    operands: tuple[ScalarExpression, ...]


@dataclass(frozen=True)
class Overwrite:
    locations: tuple[StateFieldReference | Name, ...]


@dataclass(frozen=True)
class Loop:
    index: str
    start: ScalarExpression
    stop: ScalarExpression
    step: ScalarExpression | None
    body: "tuple[Statement, ...]"


Statement = Local | Invocation | Overwrite | Loop


@dataclass(frozen=True)
class ScheduleDefinition:
    isa: "ISA"
    goal: GoalDefinition
    name: str
    placements: tuple[Placement, ...]
    body: tuple[Statement, ...]
    requirements: tuple[Comparison, ...] = ()
