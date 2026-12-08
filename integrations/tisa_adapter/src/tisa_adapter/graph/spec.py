"""Shape and dtype of a tensor in a graph pattern."""

from dataclasses import dataclass
from keyword import iskeyword

import torch

from tisa.utils import validate_identifier


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple[int | str, ...]
    dtype: str = "int8"

    def __post_init__(self) -> None:
        if self.dtype not in ("int8", "int32") or not self.shape:
            raise ValueError("expected a nonempty shape and int8 or int32 dtype")
        for size in self.shape:
            if isinstance(size, str) and not iskeyword(size):
                validate_identifier(size)
            elif type(size) is not int or size <= 0:
                raise ValueError("expected positive integers or named dimensions")

    def empty(self) -> torch.Tensor:
        if any(isinstance(size, str) for size in self.shape):
            raise ValueError("Torch pattern capture requires concrete input shapes")
        return torch.zeros(self.shape, dtype=getattr(torch, self.dtype))
