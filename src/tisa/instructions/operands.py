"""Resolve operands, register reads, and active equations for an instruction call."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping

from ..evaluation import (
    ConditionValue,
    MergeScalar,
    ScalarValue,
    bank_selection,
    call_arguments,
    comparison,
    scalar,
    selected,
    tile_alternatives,
)
from ..nodes import BankAccess, Expression, Slice
from ..schedules.evaluation import Operand, TileSlot
from ..states.access import Access, Address, resolve_access
from ..states.definition import StateFieldType
from .definition import GuardedWrite, InstructionDefinition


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
        for (name, dtype), operand in zip(
            definition.operands.items(), operands, strict=True
        ):
            if isinstance(operand, TileSlot):
                self.slots[name] = operand
                operand = operand.index
            minimum, maximum = dtype.bounds
            if not minimum <= operand <= maximum:
                raise ValueError(f"operand {name!r} is outside {dtype}")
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
    ) -> Iterator[tuple[BankAccess, Expression]]:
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

    def equation_value(self, expression: Expression) -> Expression:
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
