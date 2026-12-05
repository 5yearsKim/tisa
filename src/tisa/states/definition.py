"""Field types and dimension names used to describe bank and tensor shapes."""

from dataclasses import dataclass

from ..utils import validate_identifier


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
