"""Tensor nodes and the loop nests they lower to."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from .lowering import TISA_EXPRESSIONS, Index, ScalarEmitter
from .spec import TensorSpec


@dataclass(frozen=True)
class LoopNest:
    """Loop bounds in tensor axis order and the expression at those indices."""

    axes: tuple[int | str, ...]
    element: Callable[[tuple[Index, ...], Iterator[str]], str]


@dataclass(frozen=True, eq=False)
class TensorNode(ABC):
    spec: TensorSpec
    operands: tuple["TensorNode", ...]

    @abstractmethod
    def lower(self, emitter: ScalarEmitter = TISA_EXPRESSIONS) -> LoopNest:
        """Describe the loops and calculation for materializing this tensor."""


@dataclass(frozen=True, eq=False)
class InputNode(TensorNode):
    name: str
    operands: tuple[TensorNode, ...] = field(default=(), init=False)

    def lower(self, emitter: ScalarEmitter = TISA_EXPRESSIONS) -> LoopNest:
        def element(indices: tuple[Index, ...], names: Iterator[str]) -> str:
            return emitter.read(self.name, self.spec, indices)

        return LoopNest(self.spec.shape, element)
