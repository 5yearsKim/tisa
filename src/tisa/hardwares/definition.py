"""Physical resources used by the Python cycle estimator."""

from dataclasses import dataclass

from ..states.definition import StateFieldType, i8, i32


def _check_integer(name: str, value: int, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True, eq=False)
class Memory:
    """A byte-addressed memory with optional transfer timing."""

    capacity_bytes: int
    read_latency_cycles: int = 0
    write_latency_cycles: int = 0
    bandwidth_bytes_per_cycle: int | None = None

    def __post_init__(self) -> None:
        _check_integer("capacity_bytes", self.capacity_bytes, 1)
        _check_integer("read_latency_cycles", self.read_latency_cycles, 0)
        _check_integer("write_latency_cycles", self.write_latency_cycles, 0)
        if self.bandwidth_bytes_per_cycle is not None:
            _check_integer(
                "bandwidth_bytes_per_cycle", self.bandwidth_bytes_per_cycle, 1
            )


@dataclass(frozen=True, eq=False)
class MacArray:
    """An integer multiply-accumulate array with a sustained MAC rate."""

    input_dtype: StateFieldType
    accumulator_dtype: StateFieldType
    macs_per_cycle: int

    def __post_init__(self) -> None:
        if self.input_dtype not in (i8, i32) or self.accumulator_dtype not in (i8, i32):
            raise ValueError("MAC array dtypes must be unshaped tisa.i8 or tisa.i32")
        _check_integer("macs_per_cycle", self.macs_per_cycle, 1)
