"""Concrete numeric dtypes and abstract families for tensor contracts."""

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


class FloatingType(Enum):
    F16 = "f16"
    F32 = "f32"
    F64 = "f64"

    def __str__(self) -> str:
        return self.value

    @property
    def bits(self) -> int:
        return int(self.value[1:])

    @property
    def bytes(self) -> int:
        return self.bits // 8

    def __getitem__(
        self, dimensions: int | Dimension | tuple[int | Dimension, ...]
    ) -> StateFieldType:
        from .states.definition import StateFieldType

        shape = dimensions if isinstance(dimensions, tuple) else (dimensions,)
        return StateFieldType(self, shape)


class NumericFamily(Enum):
    NUMERIC = "Numeric"
    INTEGER = "Integer"
    FLOATING_POINT = "FloatingPoint"

    def __str__(self) -> str:
        return self.value

    def accepts(self, dtype: DType) -> bool:
        if self is Numeric:
            return isinstance(dtype, (IntegerType, FloatingType, NumericFamily))
        if self is Integer:
            return isinstance(dtype, IntegerType) or dtype is Integer
        return isinstance(dtype, FloatingType) or dtype is FloatingPoint

    def __getitem__(
        self, dimensions: int | Dimension | tuple[int | Dimension, ...]
    ) -> StateFieldType:
        from .states.definition import StateFieldType

        shape = dimensions if isinstance(dimensions, tuple) else (dimensions,)
        return StateFieldType(self, shape)


Numeric = NumericFamily.NUMERIC
Integer = NumericFamily.INTEGER
FloatingPoint = NumericFamily.FLOATING_POINT
f16 = FloatingType.F16
f32 = FloatingType.F32
f64 = FloatingType.F64
DType = IntegerType | FloatingType | NumericFamily


def resolve_dtype(dtype: object) -> DType:
    if isinstance(dtype, (IntegerType, FloatingType, NumericFamily)):
        return dtype
    try:
        return IntegerType(dtype)
    except ValueError:
        return FloatingType(dtype)
