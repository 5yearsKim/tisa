"""Shared matrix multiplication goal used by the sample ISA."""

from tisa.goals.library.matmul import K, M, N, matmul_i8_i32 as matmul

__all__ = ["K", "M", "N", "matmul"]
