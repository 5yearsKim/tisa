"""Define instructions and record their effects."""

from ..commands import get_state, requires, write_if, writes_within
from .compile import compile_instruction
from .definition import InstructionDefinition, Width, u16, u32, u64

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
