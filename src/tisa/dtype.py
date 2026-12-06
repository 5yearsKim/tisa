"""Integer types shared by state, tensors, casts, and instruction operands."""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .states.definition import Dimension, StateFieldType


class IntegerType(Enum):
    I8 = "i8"
    I32 = "i32"
    U16 = "u16"
    U32 = "u32"
    U64 = "u64"

    def __str__(self) -> str:
        return self.value

    @property
    def bits(self) -> int:
        return int(self.value[1:])

    @property
    def signed(self) -> bool:
        return self.value.startswith("i")

    @property
    def bytes(self) -> int:
        return self.bits // 8

    @property
    def bounds(self) -> tuple[int, int]:
        size = 1 << self.bits
        minimum = -(size // 2) if self.signed else 0
        return minimum, minimum + size - 1

    def __getitem__(
        self, dimensions: int | Dimension | tuple[int | Dimension, ...]
    ) -> StateFieldType:
        from .states.definition import StateFieldType

        shape = dimensions if isinstance(dimensions, tuple) else (dimensions,)
        return StateFieldType(self, shape)


i8 = IntegerType.I8
i32 = IntegerType.I32
u16 = IntegerType.U16
u32 = IntegerType.U32
u64 = IntegerType.U64
