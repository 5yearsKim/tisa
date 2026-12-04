"""Concrete bank selections and instruction operands."""

import ast
from dataclasses import dataclass
from math import prod

from .expressions import TileChoice
from .schedules.evaluation import (
    TileSlot, bank_selection, call_arguments, comparison, parse_expression, scalar,
)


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


def resolve_access(fields, node, integer, slots):
    bank, selector = bank_selection(node)
    if bank not in fields:
        raise ValueError(f"unknown state bank {bank!r}")
    layout = fields[bank]
    shape = layout.shape or ()
    element_bytes = ELEMENT_BYTES[layout.dtype]
    grid = call_arguments(selector, "grid", 4)
    if grid is not None and len(shape) == 1:
        offset, rows, columns, stride = map(integer, grid)
        if (
            offset < 0 or offset % element_bytes or stride % element_bytes
            or rows <= 0 or columns <= 0 or stride < columns * element_bytes
        ):
            raise ValueError(f"invalid grid in bank {bank!r}")
    elif isinstance(selector, ast.Slice) and len(shape) == 1:
        start, stop = map(integer, (selector.lower, selector.upper))
        if not 0 <= start <= stop <= shape[0]:
            raise ValueError(f"slice exceeds bank {bank!r}")
        offset, rows, columns = start * element_bytes, 1, stop - start
        stride = columns * element_bytes
    elif not isinstance(selector, ast.Slice) and grid is None:
        index = integer(selector)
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


class InstructionOperands:
    """Resolve an instruction's operands and register reads at entry."""

    def __init__(self, definition, operands, fields, read_value):
        self.fields = fields
        self.read_value = read_value
        self.scalar_reads = set()
        self.values = {}
        self.slots = {}
        for (name, width), operand in zip(definition.operands.items(), operands, strict=True):
            if isinstance(operand, TileSlot):
                self.slots[name] = operand
                operand = operand.index
            if not 0 <= operand < 1 << int(width.value[1:]):
                raise ValueError(f"operand {name!r} is outside {width.value}")
            self.values[name] = operand
        self.predicates = definition.predicates

    def check_requirements(self, require):
        for predicate in self.predicates:
            require(comparison(predicate, self.scalar), f"operands must satisfy {predicate}")

    def scalar(self, node):
        return scalar(node, self.values, read=self._read)

    def equation_value(self, expression):
        if isinstance(expression, TileChoice):
            condition = comparison(expression.condition, self.scalar)
            if not isinstance(condition, bool):
                raise RuntimeError("verification inconclusive: tile selection requires a configured predicate")
            expression = expression.when_true if condition else expression.when_false
        return parse_expression(expression)

    def integer(self, node):
        value = self.scalar(node)
        if type(value) is not int:
            raise RuntimeError(f"symbolic address or extent is unsupported: {ast.unparse(node)}")
        return value

    def access(self, node):
        return resolve_access(self.fields, node, self.integer, self.slots)

    def footprint(self, locations):
        return {
            address for location in locations
            for address in self.access(parse_expression(location)).addresses()
        }

    def scalar_assignment(self, expression, destination):
        args = call_arguments(expression, "scalar", 1)
        if args is None:
            return None
        if len(self.fields[destination.bank].shape or ()) > 1 or (
            destination.rows, destination.columns
        ) != (1, 1):
            raise ValueError("scalar assignment requires a single scalar bank element")
        return self.scalar(args[0])

    def check_scalar_reads(self, readable):
        for access in self.scalar_reads:
            if not readable.issuperset(access.addresses()):
                raise ValueError(f"scalar read outside declared footprint in {access.bank!r}")

    def _read(self, node):
        bank, selector = bank_selection(node)
        access = self.access(node)
        if (len(self.fields[bank].shape or ()) > 1 or isinstance(selector, ast.Slice)
                or call_arguments(selector, "grid", 4) is not None):
            raise ValueError("read_scalar requires an indexed scalar bank element")
        self.scalar_reads.add(access)
        address = next(access.addresses())
        value = self.read_value(address)
        if value is None:
            raise ValueError(f"no known value for register {address[0]}[{address[1]}]")
        return value
