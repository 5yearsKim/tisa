"""Physical resources used by the Python cycle estimator."""

from dataclasses import dataclass

from ..dtype import IntegerType


def _check_integer(name: str, value: int, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True, eq=False)
class Engine:
    """An independent command pipeline on a chip."""


@dataclass(frozen=True, eq=False)
class Memory:
    """A byte-addressed memory with a fixed capacity."""

    capacity_bytes: int

    def __post_init__(self) -> None:
        _check_integer("capacity_bytes", self.capacity_bytes, 1)


@dataclass(frozen=True, eq=False)
class MacArray:
    """An integer multiply-accumulate array with input and accumulator types."""

    input_dtype: IntegerType
    accumulator_dtype: IntegerType

    def __post_init__(self) -> None:
        if any(
            not isinstance(dtype, IntegerType)
            for dtype in (self.input_dtype, self.accumulator_dtype)
        ):
            raise ValueError("MAC array dtypes must be unshaped TISA integer types")
