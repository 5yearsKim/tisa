"""Valid, unit-stride NCHW convolution for TISA graph patterns."""

from collections.abc import Iterator

from ...graph import LoopNest, TensorNode, TensorSpec
from ...graph.lowering import TISA_EXPRESSIONS, Index, ScalarEmitter

CONV2D_ATTRIBUTES = {"stride": 1, "padding": 0, "dilation": 1, "groups": 1}


def offset(index: Index, delta: Index) -> Index:
    if isinstance(index, int) and isinstance(delta, int):
        return index + delta
    return f"({index} + {delta})"


class Conv2d(TensorNode):
    """Cross-correlate NCHW inputs and OIHW weights without padding."""

    def __init__(self, x: TensorNode, weight: TensorNode) -> None:
        if not isinstance(x, TensorNode) or not isinstance(weight, TensorNode):
            raise TypeError("conv2d expects two pattern tensors")
        if len(x.spec.shape) != 4 or len(weight.spec.shape) != 4:
            raise ValueError("conv2d requires NCHW and OIHW rank-four inputs")
        batch, channels, height, width = x.spec.shape
        filters, weight_channels, kernel_height, kernel_width = weight.spec.shape
        if channels != weight_channels:
            raise ValueError("conv2d input channels must match weight channels")
        if x.spec.dtype != weight.spec.dtype:
            raise ValueError("conv2d operand dtypes must match")
        if any(
            isinstance(size, str)
            for size in (height, width, kernel_height, kernel_width)
        ):
            raise ValueError(
                "conv2d requires concrete input and kernel spatial dimensions"
            )
        shape = (batch, filters, height - kernel_height + 1, width - kernel_width + 1)
        super().__init__(TensorSpec(shape, x.spec.dtype), (x, weight))

    def lower(self, emitter: ScalarEmitter = TISA_EXPRESSIONS) -> LoopNest:
        x, weight = self.operands
        input_loop, weight_loop = x.lower(emitter), weight.lower(emitter)
        bounds = weight.spec.shape[1:]

        def element(indices: tuple[Index, ...], names: Iterator[str]) -> str:
            batch, channel, y, x = indices

            def term(reduction_indices: tuple[Index, ...]) -> str:
                c, r, s = reduction_indices
                left = input_loop.element((batch, c, offset(y, r), offset(x, s)), names)
                right = weight_loop.element((channel, c, r, s), names)
                return emitter.multiply(left, right)

            return emitter.narrow(
                emitter.reduce_sum(bounds, term, names), self.spec.dtype
            )

        return LoopNest(self.spec.shape, element)


def conv2d(x: TensorNode, weight: TensorNode) -> Conv2d:
    return Conv2d(x, weight)
