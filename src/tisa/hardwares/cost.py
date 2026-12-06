"""Estimate serial schedule latency from Python instruction equations."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING

from ..evaluation import bank_selection, call_arguments, tile_alternatives
from ..goal_achiever import GoalAchiever, SelectionResult
from ..goals.definition import GoalDefinition
from ..instructions.definition import GuardedWrite, InstructionDefinition
from ..instructions.operands import InstructionOperands
from ..instructions.simulation import check_element
from ..nodes import BankAccess, Binary, Expression, TileLiteral
from ..schedules.definition import ScheduleDefinition
from ..schedules.evaluation import Operand, expand_schedule, place_tensors
from ..states.access import ELEMENT_BYTES, Access, Address
from .definition import MacArray, Memory

if TYPE_CHECKING:
    from ..isa import ISA


def _ceildiv(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


@dataclass(frozen=True)
class InstructionCost:
    count: int
    cycles: int


@dataclass(frozen=True)
class CostEstimate:
    cycles: int
    by_instruction: dict[str, InstructionCost]


class Target:
    """An ISA with logical banks and instructions bound to chip resources."""

    def __init__(
        self, isa: ISA, chip: type, mapping: Mapping[str, Memory | MacArray]
    ) -> None:
        self._isa = isa
        if not isinstance(isa.state, type):
            raise ValueError("hardware costing requires a Python @tisa.state layout")
        self._fields = isa.state.__tisa_fields__
        resources = (
            vars(chip).get("__tisa_resources__") if isinstance(chip, type) else None
        )
        if resources is None:
            raise TypeError("decorate the chip class with @tisa.hardware")

        self._memories = {}
        self._arrays = {}
        reserved = Counter()
        for name, resource in mapping.items():
            if (
                not isinstance(resource, (Memory, MacArray))
                or resource not in resources
            ):
                raise ValueError(f"{name!r} must map to a resource on {chip.__name__}")
            if isinstance(resource, Memory):
                if name not in self._fields:
                    raise ValueError(f"{name!r} is not a state bank on {isa.name}")
                self._memories[name] = resource
                layout = self._fields[name]
                reserved[resource] += (
                    prod(layout.shape or ()) * ELEMENT_BYTES[layout.dtype]
                )
            else:
                definition = isa._instructions.get(name)
                if definition is None:
                    raise ValueError(f"{name!r} is not an instruction on {isa.name}")
                self._check_array_binding(definition, resource)
                self._arrays[name] = resource
        for memory, size in reserved.items():
            if size > memory.capacity_bytes:
                raise ValueError(
                    f"banks mapped to {resources[memory]} require {size} bytes; "
                    f"capacity is {memory.capacity_bytes}"
                )

    def _check_array_binding(
        self, definition: InstructionDefinition, array: MacArray
    ) -> None:
        products = []
        for target, expression in (
            eq for block in definition.blocks() for eq in block.equations
        ):
            if isinstance(expression, GuardedWrite):
                expression = expression.value
            for value in tile_alternatives(
                expression, lambda c: (c.when_true, c.when_false)
            ):
                operation = _mac_expression(value)
                if operation is not None:
                    products.append((target, operation))
        if not products:
            raise ValueError(
                f"{definition.name!r} has no supported matrix operation to bind"
            )
        for dst, operation in products:
            inputs = operation.inputs
            output_dtype = (
                "i8" if operation.saturated else array.accumulator_dtype.dtype
            )
            expected = (array.input_dtype.dtype, array.input_dtype.dtype, output_dtype)
            actual = tuple(
                self._fields[bank_selection(view)[0]].dtype for view in (*inputs, dst)
            )
            if actual != expected:
                raise ValueError(
                    f"{definition.name!r} tile dtypes do not match the mapped MAC array"
                )

    def build(
        self, schedule: ScheduleDefinition, *, shape: Mapping[str, int] | None = None
    ) -> CostEstimate:
        """Estimate cycles for a schedule and concrete dimensions."""
        if (
            not isinstance(schedule, ScheduleDefinition)
            or schedule.isa is not self._isa
        ):
            raise ValueError("expected a schedule on this target's ISA")
        shape = {} if shape is None else dict(shape)
        calls = Counter()
        cycles = Counter()
        registers = {}
        placements = place_tensors(schedule, shape, self._fields)
        for placement in placements.values():
            if placement.bank not in self._memories:
                raise ValueError(
                    f"no memory mapped for placement bank {placement.bank!r}"
                )
        for name, operands in expand_schedule(
            schedule, shape, self._fields, placements
        ):
            try:
                cost = self._instruction_cycles(
                    self._isa._instructions[name], operands, registers
                )
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from error
            calls[name] += 1
            cycles[name] += cost
        return CostEstimate(
            sum(cycles.values()),
            {
                name: InstructionCost(count, cycles[name])
                for name, count in calls.items()
            },
        )

    def schedules(self, goal: GoalDefinition) -> tuple[ScheduleDefinition, ...]:
        """List the schedules registered for a goal on this target."""
        return self._isa.schedules(goal)

    def select(
        self,
        goal: GoalDefinition,
        *,
        shape: Mapping[str, int] | None = None,
        max_cycles: int | None = None,
    ) -> SelectionResult:
        """Choose the lowest-cycle verified schedule registered for this goal."""
        return GoalAchiever.achieve(
            self,
            goal,
            self.schedules(goal),
            shape=shape,
            max_cycles=max_cycles,
        )

    def _instruction_cycles(
        self,
        definition: InstructionDefinition,
        operands: Iterable[Operand],
        registers: dict[Address, int],
    ) -> int:
        args = InstructionOperands(definition, operands, self._fields, registers.get)
        blocks = list(args.active_blocks(definition, _require))
        if not any(block.equations for block in definition.blocks()):
            raise ValueError("no timing rule for an instruction without equations")

        total = 0
        writes = {}
        for target, expression in (
            eq for block in blocks for eq in args.active_equations(block)
        ):
            dst = self._access(target, args)
            value = args.equation_value(expression)
            scalar_value = args.scalar_assignment(value, dst)
            if scalar_value is not None:
                check_element(scalar_value, dst.dtype)
                cost = self._transfer_cycles(dst, write=True)
            else:
                cost = self._mac_cycles(definition.name, value, dst, args)
                if cost is None:
                    if _literal_shape(value) == (dst.rows, dst.columns):
                        cost = self._transfer_cycles(dst, write=True)
                    else:
                        cost = self._copy_cycles(value, dst, args)
            total += cost
            if len(self._fields[dst.bank].shape or ()) <= 1:
                for address in dst.addresses():
                    if address not in writes:
                        writes[address] = scalar_value
                    elif writes[address] != scalar_value:
                        # A data write may overlap a register assignment.
                        # Costing can keep a value only if it knows both agree.
                        writes[address] = None

        total += sum(
            self._transfer_cycles(access, write=False) for access in args.scalar_reads
        )
        clobbered = {bank for block in blocks for bank in block.clobbered_banks}
        if clobbered:
            for address in list(registers):
                if address[0] in clobbered:
                    del registers[address]
        for address, value in writes.items():
            if value is None:
                registers.pop(address, None)
            else:
                registers[address] = value
        return total

    def _copy_cycles(
        self, value: Expression, dst: Access, operands: InstructionOperands
    ) -> int:
        resize = None
        for kind in ("pad_tile", "crop_tile"):
            args = call_arguments(value, kind, 3)
            if args is not None:
                value, rows, columns = args
                resize = kind
                rows = operands.integer(call_arguments(rows, "scalar", 1)[0])
                columns = operands.integer(call_arguments(columns, "scalar", 1)[0])
                break
        if not isinstance(value, BankAccess):
            raise ValueError(f"no timing rule for {str(value)!r}")
        src = self._access(value, operands)
        if resize is None:
            rows, columns = src.rows, src.columns
        elif resize == "pad_tile" and (src.rows > rows or src.columns > columns):
            raise ValueError("padding cannot shrink a tile")
        elif resize == "crop_tile" and (src.rows < rows or src.columns < columns):
            raise ValueError("cropping cannot grow a tile")
        if src.dtype != dst.dtype or (rows, columns) != (dst.rows, dst.columns):
            raise ValueError(
                "copy dimensions and element type must match the destination"
            )
        return self._transfer_cycles(src, write=False) + self._transfer_cycles(
            dst, write=True
        )

    def _mac_cycles(
        self,
        instruction: str,
        value: Expression,
        dst: Access,
        operands: InstructionOperands,
    ) -> int | None:
        operation = _mac_expression(value)
        if operation is None:
            return None
        array = self._arrays.get(instruction)
        if array is None:
            raise ValueError("no MAC array mapped for this instruction")
        left, right = (self._access(arg, operands) for arg in operation.inputs)
        if operation.kind == "dot_int":
            if (left.rows, left.columns) != (right.rows, right.columns) or (
                dst.rows,
                dst.columns,
            ) != (1, 1):
                raise ValueError("incompatible dot product dimensions")
            return (
                self._transfer_cycles(left, write=False)
                + self._transfer_cycles(right, write=False)
                + _ceildiv(left.rows * left.columns, array.macs_per_cycle)
                + self._transfer_cycles(dst, write=True)
            )
        acc = operation.accumulator
        if acc is not None and self._access(acc, operands) != dst:
            raise ValueError("accumulation must read the destination tile")
        if left.columns != right.rows or (left.rows, right.columns) != (
            dst.rows,
            dst.columns,
        ):
            raise ValueError("incompatible matrix tile dimensions")
        return _ceildiv(left.rows * left.columns * right.columns, array.macs_per_cycle)

    def _access(self, node: Expression, operands: InstructionOperands) -> Access:
        bank, _ = bank_selection(node)
        self._memory(bank)
        return operands.access(node)

    def _memory(self, bank: str) -> Memory:
        if bank not in self._memories:
            raise ValueError(f"no memory mapped for bank {bank!r}")
        return self._memories[bank]

    def _transfer_cycles(self, access: Access, *, write: bool) -> int:
        memory = self._memory(access.bank)
        row_bytes = access.columns * ELEMENT_BYTES[access.dtype]
        if not row_bytes:
            return 0
        bandwidth = memory.bandwidth_bytes_per_cycle
        if bandwidth is None:
            raise ValueError(
                f"memory mapped to {access.bank!r} has no transfer bandwidth"
            )
        latency = memory.write_latency_cycles if write else memory.read_latency_cycles
        if access.stride == row_bytes:
            return latency + _ceildiv(access.rows * row_bytes, bandwidth)
        return access.rows * (latency + _ceildiv(row_bytes, bandwidth))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _literal_shape(node: Expression) -> tuple[int, int] | None:
    if not isinstance(node, TileLiteral):
        return None
    # The instruction DSL already validates that tile literals are rectangular.
    return len(node.rows), len(node.rows[0])


@dataclass(frozen=True)
class MacExpression:
    kind: str
    inputs: tuple[Expression, ...]
    accumulator: Expression | None = None
    saturated: bool = False


def _mac_expression(value: Expression) -> MacExpression | None:
    saturated = call_arguments(value, "saturate_i8", 1)
    if saturated is not None:
        value = saturated[0]
    wrap = call_arguments(value, "wrap_i32", 1)
    if wrap is not None:
        value = wrap[0]
    for kind in ("matmul_int", "dot_int"):
        args = call_arguments(value, kind, 2)
        if args is not None:
            return MacExpression(kind, args, saturated=saturated is not None)
    if isinstance(value, Binary) and value.op == "+":
        for product, acc in ((value.left, value.right), (value.right, value.left)):
            args = call_arguments(product, "matmul_int", 2)
            if args is not None:
                return MacExpression("matmul_int", args, acc, saturated is not None)
    return None
