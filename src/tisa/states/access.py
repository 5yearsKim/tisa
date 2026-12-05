"""Resolve bank selections to concrete regions and element addresses."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from math import prod

from ..evaluation import bank_selection, call_arguments
from ..nodes import Expression, Name, Slice
from ..schedules.evaluation import TileSlot
from .definition import StateFieldType

ELEMENT_BYTES = {"i8": 1, "i32": 4}
Address = tuple[str, int]


@dataclass(frozen=True)
class Access:
    bank: str
    dtype: str
    offset: int
    rows: int
    columns: int
    stride: int

    def row_starts(self) -> Iterator[int]:
        width = ELEMENT_BYTES[self.dtype]
        return ((self.offset + row * self.stride) // width for row in range(self.rows))

    def addresses(self) -> Iterator[Address]:
        for start in self.row_starts():
            for column in range(self.columns):
                yield self.bank, start + column


def resolve_access(
    fields: Mapping[str, StateFieldType],
    node: Expression,
    integer: Callable[[Expression], int],
    slots: Mapping[str, TileSlot],
) -> Access:
    bank, selector = bank_selection(node)
    if bank not in fields:
        raise ValueError(f"unknown state bank {bank!r}")
    layout = fields[bank]
    shape = layout.shape or ()
    element_bytes = ELEMENT_BYTES[layout.dtype]
    grid = call_arguments(selector, "grid", 4)
    if grid is not None and shape:
        offset, rows, columns, stride = map(integer, grid)
        if (
            offset < 0
            or offset % element_bytes
            or stride % element_bytes
            or rows <= 0
            or columns <= 0
            or stride < columns * element_bytes
        ):
            raise ValueError(f"invalid grid in bank {bank!r}")
    elif isinstance(selector, Slice) and len(shape) == 1:
        start, stop = map(integer, (selector.start, selector.stop))
        if not 0 <= start <= stop <= shape[0]:
            raise ValueError(f"slice exceeds bank {bank!r}")
        offset, rows, columns = start * element_bytes, 1, stop - start
        stride = columns * element_bytes
    elif not isinstance(selector, Slice) and grid is None:
        index = integer(selector)
        if isinstance(selector, Name) and selector.name in slots:
            if slots[selector.name].bank != bank or len(shape) < 2:
                raise ValueError(
                    f"tile operand {selector.name!r} must select bank {bank!r}"
                )
        count = shape[0] if len(shape) in (1, 3) else 1
        if not 0 <= index < count:
            raise ValueError(f"index exceeds bank {bank!r}")
        rows, columns = shape[-2:] if len(shape) >= 2 else (1, 1)
        stride = columns * element_bytes
        offset = index * rows * stride
    else:
        raise ValueError(f"unsupported selection in bank {bank!r}")
    end = offset + (rows - 1) * stride + columns * element_bytes
    if end > prod(shape) * element_bytes:
        raise ValueError(f"access exceeds bank {bank!r}")
    return Access(bank, layout.dtype, offset, rows, columns, stride)
