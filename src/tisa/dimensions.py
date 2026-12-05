"""Dimension names used in goal annotations."""

from dataclasses import dataclass

from .syntax import validate_identifier


@dataclass(frozen=True)
class Dimension:
    name: str


def format_dimension(size: int | Dimension) -> str:
    return size.name if isinstance(size, Dimension) else str(size)


def dims(names: str) -> tuple[Dimension, ...]:
    """Declare symbolic dimensions from a space-separated list of names."""
    identifiers = names.split()
    if not identifiers or len(identifiers) != len(set(identifiers)):
        raise ValueError("expected a nonempty list of distinct dimension names")
    return tuple(Dimension(validate_identifier(name)) for name in identifiers)
