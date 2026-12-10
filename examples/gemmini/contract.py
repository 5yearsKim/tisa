"""Contracts for Gemmini matrix multiplication and saturated CNN convolution."""

import tisa
from tisa.contracts.library.conv2d import OH, OW, H, W
from tisa.contracts.library.conv2d import conv2d as portable_conv2d
from tisa.contracts.library.matmul import K, M, N
from tisa.contracts.library.matmul import matmul as portable_matmul

from .instructions import gemmini

__all__ = ["H", "K", "M", "N", "OH", "OW", "W", "conv2d", "matmul"]

s = gemmini.locations


@gemmini.contract
def matmul(
    A: tisa.i8[M, K] @ s.dram_i8,
    B: tisa.i8[K, N] @ s.dram_i8,
    *,
    C: tisa.i32[M, N] @ s.dram_i32,
) -> None:
    portable_matmul(A, B, C=C)


@gemmini.contract
def conv2d(
    X: tisa.i8[H, W] @ s.dram_i8,
    F: tisa.i8[K, K] @ s.dram_i8,
    *,
    Y: tisa.i8[OH, OW] @ s.dram_i8,
) -> None:
    portable_conv2d(X, F, Y=Y)
