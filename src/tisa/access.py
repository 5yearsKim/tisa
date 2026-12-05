"""Concrete bank selections and instruction operands."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from math import prod

from .evaluation import (
    ConditionValue,
    MergeScalar,
    ScalarValue,
    bank_selection,
    call_arguments,
    comparison,
    scalar,
    selected,
)
from .expressions import TileChoice, tile_alternatives
from .instructions.definition import GuardedWrite, InstructionDefinition
from .nodes import BankAccess, Expression, Name, Slice
from .schedules.evaluation import Operand, TileSlot
from .state import StateFieldType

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


class InstructionOperands:
    """Resolve an instruction's operands and register reads at entry."""

    def __init__(
        self,
        definition: InstructionDefinition,
        operands: Iterable[Operand],
        fields: Mapping[str, StateFieldType],
        read_value: Callable[[Address], ScalarValue | None],
    ) -> None:
        self.fields = fields
        self.read_value = read_value
        self.scalar_reads = set()
        self.values = {}
        self.slots = {}
        for (name, width), operand in zip(
            definition.operands.items(), operands, strict=True
        ):
            if isinstance(operand, TileSlot):
                self.slots[name] = operand
                operand = operand.index
            if not 0 <= operand < 1 << int(width.value[1:]):
                raise ValueError(f"operand {name!r} is outside {width.value}")
            self.values[name] = operand

    def active_blocks(
        self,
        definition: InstructionDefinition,
        require: Callable[[ConditionValue, str], None],
    ) -> Iterator[InstructionDefinition]:
        for predicate in definition.predicates:
            require(
                comparison(predicate, self.scalar), f"operands must satisfy {predicate}"
            )
        yield definition
        for branch in definition.branches:
            block = selected(branch, self.scalar)
            yield from self.active_blocks(block, require)

    def scalar(self, node: Expression) -> ScalarValue:
        return scalar(node, self.values, read=self._read)

    def active_equations(
        self, definition: InstructionDefinition
    ) -> Iterator[tuple[BankAccess, Expression | TileChoice]]:
        for target, value in definition.equations:
            if isinstance(value, GuardedWrite):
                enabled = comparison(value.condition, self.scalar)
                if not isinstance(enabled, bool):
                    raise RuntimeError(
                        "verification inconclusive: write_if requires a configured predicate"
                    )
                if not enabled:
                    continue
                value = value.value
            yield target, value

    def equation_value(self, expression: Expression | TileChoice) -> Expression:
        return next(
            tile_alternatives(
                expression, lambda choice: (selected(choice, self.scalar),)
            )
        )

    def integer(self, node: Expression) -> int:
        value = self.scalar(node)
        if type(value) is not int:
            raise RuntimeError(f"symbolic address or extent is unsupported: {node}")
        return value

    def access(self, node: Expression) -> Access:
        return resolve_access(self.fields, node, self.integer, self.slots)

    def footprint(self, locations: Iterable[Expression]) -> set[Address]:
        return {
            address
            for location in locations
            for address in self.access(location).addresses()
        }

    def scalar_assignment(
        self,
        expression: Expression,
        destination: Access,
        *,
        merge: MergeScalar | None = None,
    ) -> ScalarValue | None:
        args = call_arguments(expression, "scalar", 1)
        if args is None:
            return None
        if len(self.fields[destination.bank].shape or ()) > 1 or (
            destination.rows,
            destination.columns,
        ) != (1, 1):
            raise ValueError("scalar assignment requires a single scalar bank element")
        return scalar(args[0], self.values, read=self._read, merge=merge)

    def _read(self, node: BankAccess) -> ScalarValue:
        bank, selector = bank_selection(node)
        access = self.access(node)
        if (
            len(self.fields[bank].shape or ()) > 1
            or isinstance(selector, Slice)
            or call_arguments(selector, "grid", 4) is not None
        ):
            raise ValueError("read_scalar requires an indexed scalar bank element")
        self.scalar_reads.add(access)
        address = next(access.addresses())
        value = self.read_value(address)
        if value is None:
            raise ValueError(f"no known value for register {address[0]}[{address[1]}]")
        return value
