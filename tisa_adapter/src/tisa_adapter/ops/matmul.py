"""Matrix multiplication for TISA graph patterns."""

from collections.abc import Iterator

from ..graph import LoopNest, TensorNode, TensorSpec
from ..graph.lowering import TISA_EXPRESSIONS, Index, ScalarEmitter


class Matmul(TensorNode):
    """Matrix multiplication with per-batch or shared weights."""

    def __init__(self, a: TensorNode, b: TensorNode) -> None:
        if not isinstance(a, TensorNode) or not isinstance(b, TensorNode):
            raise TypeError("matmul expects two pattern tensors")
        if len(a.spec.shape) not in (2, 3) or len(b.spec.shape) not in (2, 3):
            raise ValueError("matmul expects rank-two or rank-three operands")
        *batch, rows, reduction = a.spec.shape
        *weight_batch, weight_reduction, columns = b.spec.shape
        if weight_batch and weight_batch != batch:
            raise ValueError("matmul batch dimensions must match for batched weights")
        if reduction != weight_reduction:
            raise ValueError("matmul reduction dimensions must match")
        if a.spec.dtype != b.spec.dtype:
            raise ValueError("matmul operand dtypes must match")
        super().__init__(TensorSpec((*batch, rows, columns), a.spec.dtype), (a, b))

    def lower(self, emitter: ScalarEmitter = TISA_EXPRESSIONS) -> LoopNest:
        a, b = self.operands
        left_loop, right_loop = a.lower(emitter), b.lower(emitter)
        reduction = a.spec.shape[-1]
        batched_weights = len(b.spec.shape) == 3

        def element(indices: tuple[Index, ...], names: Iterator[str]) -> str:
            *batch_indices, row, column = indices
            right_batch = batch_indices if batched_weights else ()

            def term(reduction_indices: tuple[Index, ...]) -> str:
                (k,) = reduction_indices
                left = left_loop.element((*batch_indices, row, k), names)
                right = right_loop.element((*right_batch, k, column), names)
                return emitter.multiply(left, right)

            return emitter.narrow(
                emitter.reduce_sum((reduction,), term, names), self.spec.dtype
            )

        return LoopNest(self.spec.shape, element)


def matmul(a: TensorNode, b: TensorNode) -> Matmul:
    """Multiply matrices or batched matrices with per-batch or shared weights."""
    return Matmul(a, b)
