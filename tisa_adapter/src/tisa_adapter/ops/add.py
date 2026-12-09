"""Broadcast tensor addition for TISA graph patterns."""

from collections.abc import Iterator
from itertools import zip_longest

from ..graph import LoopNest, TensorNode, TensorSpec
from ..graph.lowering import TISA_EXPRESSIONS, Index, ScalarEmitter


class Add(TensorNode):
    """Add two tensors using trailing-axis broadcasting."""

    def __init__(self, a: TensorNode, b: TensorNode) -> None:
        if not isinstance(a, TensorNode) or not isinstance(b, TensorNode):
            raise TypeError("add expects two pattern tensors")
        shape = []
        for left, right in zip_longest(
            reversed(a.spec.shape), reversed(b.spec.shape), fillvalue=1
        ):
            if left != right and left != 1 and right != 1:
                raise ValueError("add tensor shapes must be broadcastable")
            shape.append(right if left == 1 else left)
        dtype = "int32" if "int32" in (a.spec.dtype, b.spec.dtype) else "int8"
        super().__init__(TensorSpec(tuple(reversed(shape)), dtype), (a, b))

    def lower(self, emitter: ScalarEmitter = TISA_EXPRESSIONS) -> LoopNest:
        operands = tuple(operand.lower(emitter) for operand in self.operands)

        def element(indices: tuple[Index, ...], names: Iterator[str]) -> str:
            values = []
            for operand in operands:
                tail = indices[-len(operand.axes) :]
                broadcast = tuple(
                    0 if size == 1 else index
                    for size, index in zip(operand.axes, tail, strict=True)
                )
                values.append(operand.element(broadcast, names))
            left, right = values
            return emitter.narrow(f"({left} + {right})", self.spec.dtype)

        return LoopNest(self.spec.shape, element)


def add(a: TensorNode, b: TensorNode) -> Add:
    return Add(a, b)
