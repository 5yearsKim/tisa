"""Rectified linear activation for TISA graph patterns."""

from collections.abc import Iterator

from ...graph import LoopNest, TensorNode
from ...graph.lowering import TISA_EXPRESSIONS, Index, ScalarEmitter


class Relu(TensorNode):
    """Apply a clamp to each value in the operand's loop nest."""

    def __init__(self, value: TensorNode) -> None:
        if not isinstance(value, TensorNode):
            raise TypeError("relu expects a pattern tensor")
        super().__init__(value.spec, (value,))

    def lower(self, emitter: ScalarEmitter = TISA_EXPRESSIONS) -> LoopNest:
        (value,) = self.operands
        loop_nest = value.lower(emitter)

        def element(indices: tuple[Index, ...], names: Iterator[str]) -> str:
            operand = loop_nest.element(indices, names)
            return emitter.narrow(emitter.nonnegative(operand), self.spec.dtype)

        return LoopNest(loop_nest.axes, element)


def relu(value: TensorNode) -> Relu:
    """Clamp negative elements to zero and preserve the input dtype."""
    return Relu(value)
