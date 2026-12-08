"""Estimate schedule latency from engine timing and instruction footprints."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import prod
from types import MappingProxyType
from typing import TYPE_CHECKING

from ..dtype import IntegerType
from ..evaluation import bank_selection, call_arguments, tile_alternatives
from ..exporter.operands import ExpandedCall
from ..goal_achiever import GoalAchiever, SelectionResult
from ..goals.definition import GoalDefinition
from ..instructions.compile import bank_reads
from ..instructions.definition import GuardedWrite, InstructionDefinition
from ..instructions.operands import InstructionOperands
from ..instructions.simulation import check_element
from ..nodes import Binary, Cast, Expression
from ..schedules.definition import ScheduleDefinition
from ..schedules.evaluation import Operand, expand_schedule, place_tensors
from ..states.access import Access, Address
from .definition import MacArray, Memory
from .timing import Footprint, OpTiming, Timeline, TimingFunction, TimingModel

if TYPE_CHECKING:
    from ..isa import ISA


@dataclass(frozen=True)
class InstructionCost:
    """Call count and summed latency. Paired operations charge the final opcode."""

    count: int
    cycles: int


@dataclass(frozen=True)
class CostEstimate:
    cycles: int
    by_instruction: dict[str, InstructionCost]


class Target:
    """An ISA with logical banks and instructions bound to chip resources."""

    def __init__(
        self,
        isa: ISA,
        chip: type,
        mapping: Mapping[str, Memory | MacArray],
        *,
        timing: TimingModel,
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
        if not isinstance(timing, TimingModel):
            raise TypeError("timing must be a TimingModel")
        for key, rule in timing.operations.items():
            names = (key,) if isinstance(key, str) else key
            for name in names:
                if name not in isa._instructions:
                    raise ValueError(f"{name!r} is not an instruction on {isa.name}")
            if isinstance(rule, OpTiming) and rule.engine not in resources:
                raise ValueError(f"{key!r} must use an engine on {chip.__name__}")
        self._resources = frozenset(resources)
        self._timing = timing

        self._mapped_banks: set[str] = set()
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
                self._mapped_banks.add(name)
                layout = self._fields[name]
                reserved[resource] += prod(layout.shape or ()) * layout.dtype.bytes
            else:
                definition = isa._instructions.get(name)
                if definition is None:
                    raise ValueError(f"{name!r} is not an instruction on {isa.name}")
                self._check_array_binding(definition, resource)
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
            output_dtype = operation.output_dtype or array.accumulator_dtype
            expected = (array.input_dtype, array.input_dtype, output_dtype)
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
        placements = place_tensors(schedule, shape, self._fields)
        for placement in placements.values():
            if placement.bank not in self._mapped_banks:
                raise ValueError(
                    f"no memory mapped for placement bank {placement.bank!r}"
                )
        expanded = expand_schedule(schedule, shape, self._fields, placements)
        return self._build_timeline(expanded, self._timing)

    def _build_timeline(
        self, expanded: Iterable[ExpandedCall], timing: TimingModel
    ) -> CostEstimate:
        calls = Counter()
        latencies = Counter()
        registers: dict[Address, int] = {}
        timeline = Timeline()
        submitted_at = 0

        for group, rule in timing.group(expanded):
            footprint = Footprint()
            operand_maps = []
            for name, operands in group:
                try:
                    named_operands = self._record_accesses(
                        self._isa._instructions[name], operands, registers, footprint
                    )
                except ValueError as error:
                    raise ValueError(f"{name}: {error}") from error
                operand_maps.append(named_operands)
                calls[name] += 1
            op_timing = (
                rule
                if isinstance(rule, OpTiming)
                else self._resolve_timing(rule, group, operand_maps)
            )
            # A pair can start after its second command enters the execute queue.
            timeline.schedule(
                op_timing,
                submitted_at + (len(group) - 1) * timing.issue_interval_cycles,
                footprint,
            )
            submitted_at += len(group) * timing.issue_interval_cycles
            latencies[group[-1][0]] += op_timing.latency_cycles

        return CostEstimate(
            timeline.cycles,
            {
                name: InstructionCost(count, latencies[name])
                for name, count in calls.items()
            },
        )

    def _resolve_timing(
        self,
        rule: TimingFunction,
        group: tuple[ExpandedCall, ...],
        operand_maps: Iterable[dict[str, int]],
    ) -> OpTiming:
        opcodes = " + ".join(name for name, _ in group)
        try:
            timing = rule(*(MappingProxyType(operands) for operands in operand_maps))
        except (KeyError, ValueError) as error:
            raise ValueError(
                f"{opcodes}: timing function could not price operands: {error}"
            ) from error
        if not isinstance(timing, OpTiming):
            raise ValueError(f"{opcodes}: timing function must return an OpTiming")
        if timing.engine not in self._resources:
            raise ValueError(
                f"{opcodes}: timing function must use an engine on the target chip"
            )
        return timing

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

    def _record_accesses(
        self,
        definition: InstructionDefinition,
        operands: Iterable[Operand],
        registers: dict[Address, int],
        footprint: Footprint,
    ) -> dict[str, int]:
        args = InstructionOperands(definition, operands, self._fields, registers.get)
        blocks = list(args.active_blocks(definition, _require))

        writes = {}
        for target, expression in (
            eq for block in blocks for eq in args.active_equations(block)
        ):
            dst = self._access(target, args)
            value = args.equation_value(expression)
            scalar_value = args.scalar_assignment(value, dst)
            addresses = tuple(dst.addresses())
            footprint.writes.update(addresses)
            if scalar_value is None:
                for read in bank_reads(value):
                    footprint.reads.update(self._access(read, args).addresses())
            else:
                check_element(scalar_value, dst.dtype)
            if len(self._fields[dst.bank].shape or ()) <= 1:
                for address in addresses:
                    if address not in writes:
                        writes[address] = scalar_value
                    elif writes[address] != scalar_value:
                        # A data write may overlap a register assignment.
                        # Costing can keep a value only if it knows both agree.
                        writes[address] = None

        clobbered = {bank for block in blocks for bank in block.clobbered_banks}
        for access in args.scalar_reads:
            self._require_memory(access.bank)
            footprint.reads.update(access.addresses())
        for bank in clobbered:
            self._require_memory(bank)
            footprint.writes.update(
                (bank, index) for index in range(prod(self._fields[bank].shape or ()))
            )
        if clobbered:
            for address in list(registers):
                if address[0] in clobbered:
                    del registers[address]
        for address, value in writes.items():
            if value is None:
                registers.pop(address, None)
            else:
                registers[address] = value
        return args.values

    def _access(self, node: Expression, operands: InstructionOperands) -> Access:
        bank, _ = bank_selection(node)
        self._require_memory(bank)
        return operands.access(node)

    def _require_memory(self, bank: str) -> None:
        if bank not in self._mapped_banks:
            raise ValueError(f"no memory mapped for bank {bank!r}")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class MacExpression:
    inputs: tuple[Expression, ...]
    output_dtype: IntegerType | None


def _mac_expression(value: Expression) -> MacExpression | None:
    output_dtype = value.dtype if isinstance(value, Cast) else None
    while isinstance(value, Cast):
        value = value.operand
    for kind in ("matmul_int", "dot_int"):
        args = call_arguments(value, kind, 2)
        if args is not None:
            return MacExpression(args, output_dtype)
    if isinstance(value, Binary) and value.op == "+":
        for product in (value.left, value.right):
            args = call_arguments(product, "matmul_int", 2)
            if args is not None:
                return MacExpression(args, output_dtype)
    return None
