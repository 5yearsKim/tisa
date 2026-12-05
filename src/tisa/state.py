"""Declare and validate state layouts."""

import inspect
from dataclasses import dataclass
from types import MappingProxyType
from typing import TypeVar

from .dimensions import Dimension
from .syntax import validate_identifier

StateClass = TypeVar("StateClass", bound=type)


@dataclass(frozen=True)
class StateFieldType:
    dtype: str
    shape: tuple[int | Dimension, ...] | None = None

    def __getitem__(
        self, dimensions: int | Dimension | tuple[int | Dimension, ...]
    ) -> "StateFieldType":
        if self.shape is not None:
            raise ValueError("state field shape is already specified")
        shape = dimensions if isinstance(dimensions, tuple) else (dimensions,)
        return StateFieldType(self.dtype, shape)


i8 = StateFieldType("i8")
i32 = StateFieldType("i32")


def state(cls: StateClass) -> StateClass:
    """Declare a state layout from ordered, shape-annotated class fields."""
    if not isinstance(cls, type):
        raise TypeError("@tisa.state expects a class")
    fields = inspect.get_annotations(cls, eval_str=True)
    if not fields:
        raise ValueError(f"{cls.__name__}: declare at least one state field")
    for name, layout in fields.items():
        field_name = f"{cls.__name__}.{name}"
        try:
            validate_identifier(name)
        except ValueError as error:
            raise ValueError(f"{field_name}: {error}") from error
        if name.startswith("__") and name.endswith("__"):
            raise ValueError(f"{field_name}: reserved class attribute")
        if not isinstance(layout, StateFieldType):
            raise TypeError(f"{field_name}: expected a TISA state field type")
        if layout.shape is not None:
            if not 1 <= len(layout.shape) <= 3:
                raise ValueError(f"{field_name}: expected one to three dimensions")
            if any(type(size) is not int or size <= 0 for size in layout.shape):
                raise ValueError(f"{field_name}: dimensions must be positive integers")
    for name, layout in fields.items():
        setattr(cls, name, layout)
    cls.__tisa_fields__ = MappingProxyType(fields)
    # GemminiState["spad"] calls the field map's lookup with just the bank name.
    cls.__class_getitem__ = staticmethod(cls.__tisa_fields__.__getitem__)
    return cls
