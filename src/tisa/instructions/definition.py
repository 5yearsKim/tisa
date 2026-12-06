"""Instruction definitions and operand widths."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from inspect import Signature
from typing import TYPE_CHECKING

from ..dtype import IntegerType
from ..nodes import BankAccess, Expression

if TYPE_CHECKING:
    from ..isa import ISA


# Compatibility spelling for operand type constants.
Width = IntegerType


@dataclass(frozen=True)
class GuardedWrite:
    condition: Expression
    value: Expression


@dataclass
class InstructionDefinition:
    isa: "ISA"
    name: str
    operands: dict[str, IntegerType]
    predicates: list[Expression] = field(default_factory=list)
    branches: list["InstructionBranch"] = field(default_factory=list)
    reads: list[BankAccess] = field(default_factory=list)
    write_bounds: list[BankAccess] = field(default_factory=list)
    equations: list[tuple[BankAccess, Expression | GuardedWrite]] = field(
        default_factory=list
    )
    clobbered_banks: set[str] = field(default_factory=set)
    signature: Signature = field(default_factory=Signature)
    c: str | None = None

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
