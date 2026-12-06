"""Declare a chip and register its physical resources."""

from typing import TypeVar

from .definition import Engine, MacArray, Memory

ChipClass = TypeVar("ChipClass", bound=type)


def hardware(cls: ChipClass) -> ChipClass:
    """Declare a chip using Memory, MacArray, and Engine class attributes."""
    if not isinstance(cls, type):
        raise TypeError("@tisa.hardware expects a class")
    resources = {
        resource: name
        for name, resource in vars(cls).items()
        if isinstance(resource, (Memory, MacArray, Engine))
    }
    if not resources:
        raise ValueError(f"{cls.__name__}: declare at least one hardware resource")
    cls.__tisa_resources__ = resources
    return cls
