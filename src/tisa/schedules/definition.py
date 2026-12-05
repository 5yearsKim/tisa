"""Tensor placements and ordered schedule statements."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..goals.definition import GoalDefinition

if TYPE_CHECKING:
    from ..isa import ISA


@dataclass(frozen=True)
class Placement:
    kind: str
    tensors: tuple[str, ...]
    bank: str


@dataclass(frozen=True)
class Local:
    name: str
    value: str


@dataclass(frozen=True)
class Invocation:
    name: str
    operands: tuple[str, ...]


@dataclass(frozen=True)
class Overwrite:
    locations: tuple[str, ...]


@dataclass(frozen=True)
class Loop:
    index: str
    start: str
    stop: str
    step: str | None
    body: "tuple[Statement, ...]"


Statement = Local | Invocation | Overwrite | Loop


@dataclass(frozen=True)
class ScheduleDefinition:
    isa: "ISA"
    goal: GoalDefinition
    name: str
    placements: tuple[Placement, ...]
    body: tuple[Statement, ...]
    requirements: tuple[str, ...] = ()
