"""Scalar source emission shared by goals and concrete vendor kernels."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import product

from tisa.nodes import element_name

from .spec import TensorSpec

Index = int | str


def coordinates(shape: Iterable[Index]) -> Iterator[tuple[int, ...]]:
    return product(*(range(int(size)) for size in shape))


def read_tensor(name: str, spec: TensorSpec, indices: tuple[Index, ...]) -> str:
    return element_name(name, indices)


def multiply(left: str, right: str) -> str:
    return f"({left} * {right})"


def narrow(value: str, dtype: str) -> str:
    return f"tisa.cast({value}, dtype='i{dtype[3:]}', overflow='wrap')"


def nonnegative(value: str) -> str:
    return f"tisa.cast({value}, dtype='u32', overflow='saturate')"


@dataclass(frozen=True)
class ScalarEmitter:
    """Source syntax for tensor reads, arithmetic, and reductions."""

    read: Callable[[str, TensorSpec, tuple[Index, ...]], str] = read_tensor
    multiply: Callable[[str, str], str] = multiply
    narrow: Callable[[str, str], str] = narrow
    nonnegative: Callable[[str], str] = nonnegative
    unroll: bool = False

    def reduce_sum(
        self,
        bounds: tuple[Index, ...],
        term: Callable[[tuple[Index, ...]], str],
        names: Iterator[str],
    ) -> str:
        if self.unroll:
            return " + ".join(term(indices) for indices in coordinates(bounds))

        indices = tuple(next(names) for _ in bounds)
        value = term(indices)
        for index, size in reversed(tuple(zip(indices, bounds, strict=True))):
            value = f"sum({value} for {index} in range({size}))"
        return value


TISA_EXPRESSIONS = ScalarEmitter()
CONCRETE_TISA_EXPRESSIONS = ScalarEmitter(unroll=True)
