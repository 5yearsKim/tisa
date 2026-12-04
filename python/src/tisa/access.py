"""Concrete bank selections and instruction operands."""

import ast
from dataclasses import dataclass
from math import prod

from .schedules.evaluation import TileSlot, bank_selection, call_arguments, comparison, scalar


ELEMENT_BYTES = {"i8": 1, "i32": 4}


@dataclass(frozen=True)
class Access:
    bank: str
    dtype: str
    offset: int
    rows: int
    columns: int
    stride: int

    def row_starts(self):
        width = ELEMENT_BYTES[self.dtype]
        return ((self.offset + row * self.stride) // width for row in range(self.rows))

    def addresses(self):
        for start in self.row_starts():
            for column in range(self.columns):
                yield self.bank, start + column


def resolve_access(fields, node, values, slots):
    bank, selector = bank_selection(node)
    if bank not in fields:
        raise ValueError(f"unknown state bank {bank!r}")
    layout = fields[bank]
    shape = layout.shape or ()
    element_bytes = ELEMENT_BYTES[layout.dtype]
    grid = call_arguments(selector, "grid", 4)
    if grid is not None and len(shape) == 1:
        offset, rows, columns, stride = (scalar(arg, values) for arg in grid)
        if (
            offset < 0 or offset % element_bytes or stride % element_bytes
            or rows <= 0 or columns <= 0 or stride < columns * element_bytes
        ):
            raise ValueError(f"invalid grid in bank {bank!r}")
    elif isinstance(selector, ast.Slice) and len(shape) == 1:
        start, stop = (scalar(bound, values) for bound in (selector.lower, selector.upper))
        if not 0 <= start <= stop <= shape[0]:
            raise ValueError(f"slice exceeds bank {bank!r}")
        offset, rows, columns = start * element_bytes, 1, stop - start
        stride = columns * element_bytes
    elif not isinstance(selector, ast.Slice) and grid is None:
        index = scalar(selector, values)
        if isinstance(selector, ast.Name) and selector.id in slots:
            if slots[selector.id].bank != bank or len(shape) < 2:
                raise ValueError(f"tile operand {selector.id!r} must select bank {bank!r}")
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


def bind_operands(definition, operands):
    values = {}
    slots = {}
    for (name, width), operand in zip(definition.operands.items(), operands, strict=True):
        if isinstance(operand, TileSlot):
            slots[name] = operand
            operand = operand.index
        if not 0 <= operand < 1 << int(width.value[1:]):
            raise ValueError(f"operand {name!r} is outside {width.value}")
        values[name] = operand
    for predicate in definition.predicates:
        if not comparison(predicate, values):
            raise ValueError(f"operands must satisfy {predicate}")
    return values, slots
