"""Declare state banks from the annotated fields of a Python class."""

import inspect
from types import MappingProxyType
from typing import TypeVar

from ..dtype import FloatingType, IntegerType, NumericFamily
from ..utils import validate_identifier
from .definition import StateFieldType

StateClass = TypeVar("StateClass", bound=type)


def _validate_field(owner: str, name: str, layout: object) -> None:
    field_name = f"{owner}.{name}"
    try:
        validate_identifier(name)
    except ValueError as error:
        raise ValueError(f"{field_name}: {error}") from error
    if name.startswith("__") and name.endswith("__"):
        raise ValueError(f"{field_name}: reserved class attribute")
    if not isinstance(layout, StateFieldType):
        raise TypeError(f"{field_name}: expected a TISA state field type")
    if isinstance(layout.dtype, NumericFamily):
        raise TypeError(f"{field_name}: state banks require a concrete dtype")
    shape = layout.shape
    if shape is None:
        return
    if not 1 <= len(shape) <= 3:
        raise ValueError(f"{field_name}: expected one to three dimensions")
    if any(type(size) is not int or size <= 0 for size in shape):
        raise ValueError(f"{field_name}: dimensions must be positive integers")


def state(cls: StateClass) -> StateClass:
    """Declare a state layout from ordered, shape-annotated class fields."""
    if not isinstance(cls, type):
        raise TypeError("@tisa.state expects a class")
    fields = {
        name: StateFieldType(layout)
        if isinstance(layout, (IntegerType, FloatingType))
        else layout
        for name, layout in inspect.get_annotations(cls, eval_str=True).items()
    }
    if not fields:
        raise ValueError(f"{cls.__name__}: declare at least one state field")
    for name, layout in fields.items():
        _validate_field(cls.__name__, name, layout)

    for name, layout in fields.items():
        setattr(cls, name, layout)
    cls.__tisa_fields__ = MappingProxyType(fields)
    cls.__class_getitem__ = staticmethod(cls.__tisa_fields__.__getitem__)
    return cls
