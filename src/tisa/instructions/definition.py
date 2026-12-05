"""Instruction definitions and operand widths."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from ..expressions import TileChoice
from ..nodes import BankAccess, Comparison, Expression

if TYPE_CHECKING:
    from ..isa import ISA


class Width(Enum):
    U16 = "u16"
    U32 = "u32"
    U64 = "u64"


u16 = Width.U16
u32 = Width.U32
u64 = Width.U64


@dataclass(frozen=True)
class GuardedWrite:
    condition: Comparison
    value: Expression | TileChoice


@dataclass
class InstructionDefinition:
    isa: "ISA"
    name: str
    operands: dict[str, Width]
    predicates: list[Expression] = field(default_factory=list)
    branches: list["InstructionBranch"] = field(default_factory=list)
    reads: list[BankAccess] = field(default_factory=list)
    write_bounds: list[BankAccess] = field(default_factory=list)
    equations: list[tuple[BankAccess, Expression | TileChoice | GuardedWrite]] = field(
        default_factory=list
    )

    def blocks(self) -> Iterator["InstructionDefinition"]:
        yield self
        for branch in self.branches:
            yield from branch.when_true.blocks()
            yield from branch.when_false.blocks()


@dataclass
class InstructionBranch:
    condition: Expression
    when_true: InstructionDefinition
    when_false: InstructionDefinition
