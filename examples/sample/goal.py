"""Matrix multiplication contract for the sample ISA."""

import tisa
from tisa.goals.library.matmul import K, M, N
from tisa.goals.library.matmul import matmul as portable_matmul

from .instructions import sample

__all__ = ["K", "M", "N", "matmul"]


@sample.goal
def matmul(
    A: tisa.i8[M, K],
    B: tisa.i8[K, N],
    *,
    C: tisa.i32[M, N],
) -> None:
    portable_matmul(A, B, C=C)
