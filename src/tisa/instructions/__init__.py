"""Define instructions and record their effects."""

from ..commands import get_state, requires, write_if, writes_within
from ..dtype import u16, u32, u64
from .compile import compile_instruction
from .definition import InstructionDefinition, Width

__all__ = [
    "InstructionDefinition",
    "Width",
    "compile_instruction",
    "get_state",
    "requires",
    "u16",
    "u32",
    "u64",
    "write_if",
    "writes_within",
]
