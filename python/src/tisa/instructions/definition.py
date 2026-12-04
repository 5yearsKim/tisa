"""Instruction definitions and operand widths."""

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from ..expressions import TileChoice

if TYPE_CHECKING:
    from ..isa import ISA


class Width(Enum):
    U16 = "u16"
    U32 = "u32"
    U64 = "u64"


u16 = Width.U16
u32 = Width.U32
u64 = Width.U64


@dataclass
class InstructionDefinition:
    isa: "ISA"
    name: str
    operands: dict[str, Width]
    predicates: list[str] = field(default_factory=list)
    reads: list[str] | None = None
    writes: list[str] | None = None
    equations: list[tuple[str, str | TileChoice]] = field(default_factory=list)
    writes_within: bool = False
