"""Estimate serial schedule latency from Python instruction equations."""

import ast
from collections import Counter
from dataclasses import dataclass
from math import prod

from .access import ELEMENT_BYTES, bind_operands, resolve_access
from .hardware import MacArray, Memory
from .schedules.definition import ScheduleDefinition
from .schedules.evaluation import (
    bank_selection,
    call_arguments,
    expand_schedule,
    place_tensors,
    parse_expression,
    scalar,
)
from .state_layout import get_state_fields


def _ceildiv(numerator, denominator):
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

    def __init__(self, isa, chip, mapping):
        self._isa = isa
        if not isinstance(isa.state, type):
            raise ValueError("hardware costing requires a Python @tisa.state layout")
        self._fields = get_state_fields(isa.state)
        resources = vars(chip).get("__tisa_resources__") if isinstance(chip, type) else None
        if resources is None:
            raise TypeError("decorate the chip class with @tisa.hardware")

        self._memories = {}
        self._arrays = {}
        reserved = Counter()
        for name, resource in mapping.items():
            if not isinstance(resource, (Memory, MacArray)) or resource not in resources:
                raise ValueError(f"{name!r} must map to a resource on {chip.__name__}")
            if isinstance(resource, Memory):
                if name not in self._fields:
                    raise ValueError(f"{name!r} is not a state bank on {isa.name}")
                self._memories[name] = resource
                layout = self._fields[name]
                reserved[resource] += prod(layout.shape or ()) * ELEMENT_BYTES[layout.dtype]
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

    def _check_array_binding(self, definition, array):
        products = [
            (parse_expression(target), operation[0])
            for target, value in definition.equations
            if (operation := _matmul_expression(parse_expression(value))) is not None
        ]
        if not products:
            raise ValueError(f"{definition.name!r} has no supported matrix operation to bind")
        expected = (
            array.input_dtype.dtype, array.input_dtype.dtype, array.accumulator_dtype.dtype,
        )
        for dst, inputs in products:
            actual = tuple(self._fields[bank_selection(view)[0]].dtype for view in (*inputs, dst))
            if actual != expected:
                raise ValueError(f"{definition.name!r} tile dtypes do not match the mapped MAC array")

    def build(self, schedule, *, shape=None):
        """Estimate cycles for a schedule and concrete dimensions."""
        if not isinstance(schedule, ScheduleDefinition) or schedule.isa is not self._isa:
            raise ValueError("expected a schedule on this target's ISA")
        shape = {} if shape is None else dict(shape)
        calls = Counter()
        cycles = Counter()
        placements = place_tensors(schedule, shape, self._fields)
        for placement in placements.values():
            if placement.bank not in self._memories:
                raise ValueError(f"no memory mapped for placement bank {placement.bank!r}")
        for name, operands in expand_schedule(schedule, shape, self._fields, placements):
            try:
                cost = self._instruction_cycles(self._isa._instructions[name], operands)
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from error
            calls[name] += 1
            cycles[name] += cost
        return CostEstimate(
            sum(cycles.values()),
            {name: InstructionCost(count, cycles[name]) for name, count in calls.items()},
        )

    def _instruction_cycles(self, definition, operands):
        values, slots = bind_operands(definition, operands)
        if not definition.equations:
            raise ValueError("no timing rule for an instruction without equations")

        total = 0
        for target, expression in definition.equations:
            dst = self._access(parse_expression(target), values, slots)
            value = parse_expression(expression)
            compute_cycles = self._matmul_cycles(definition.name, value, dst, values, slots)
            if compute_cycles is not None:
                total += compute_cycles
            elif _literal_shape(value) == (dst.rows, dst.columns):
                total += self._transfer_cycles(dst, write=True)
            else:
                total += self._copy_cycles(value, dst, values, slots)
        return total

    def _copy_cycles(self, value, dst, values, slots):
        resize = None
        for kind in ("pad_tile", "crop_tile"):
            args = call_arguments(value, kind, 3)
            if args is not None:
                value, rows, columns = args
                resize = kind
                rows = scalar(call_arguments(rows, "scalar", 1)[0], values)
                columns = scalar(call_arguments(columns, "scalar", 1)[0], values)
                break
        if not isinstance(value, ast.Subscript):
            raise ValueError(f"no timing rule for {ast.unparse(value)!r}")
        src = self._access(value, values, slots)
        if resize is None:
            rows, columns = src.rows, src.columns
        elif resize == "pad_tile" and (src.rows > rows or src.columns > columns):
            raise ValueError("padding cannot shrink a tile")
        elif resize == "crop_tile" and (src.rows < rows or src.columns < columns):
            raise ValueError("cropping cannot grow a tile")
        if src.dtype != dst.dtype or (rows, columns) != (dst.rows, dst.columns):
            raise ValueError("copy dimensions and element type must match the destination")
        return self._transfer_cycles(src, write=False) + self._transfer_cycles(dst, write=True)

    def _matmul_cycles(self, instruction, value, dst, values, slots):
        operation = _matmul_expression(value)
        if operation is None:
            return None
        args, acc = operation
        array = self._arrays.get(instruction)
        if array is None:
            raise ValueError("no MAC array mapped for this instruction")
        left, right = (self._access(arg, values, slots) for arg in args)
        if acc is not None and self._access(acc, values, slots) != dst:
            raise ValueError("accumulation must read the destination tile")
        if left.columns != right.rows or (left.rows, right.columns) != (dst.rows, dst.columns):
            raise ValueError("incompatible matrix tile dimensions")
        return _ceildiv(left.rows * left.columns * right.columns, array.macs_per_cycle)

    def _access(self, node, values, slots):
        bank, _ = bank_selection(node)
        if bank not in self._memories:
            raise ValueError(f"no memory mapped for bank {bank!r}")
        return resolve_access(self._fields, node, values, slots)

    def _transfer_cycles(self, access, *, write):
        memory = self._memories[access.bank]
        row_bytes = access.columns * ELEMENT_BYTES[access.dtype]
        if not row_bytes:
            return 0
        bandwidth = memory.bandwidth_bytes_per_cycle
        if bandwidth is None:
            raise ValueError(f"memory mapped to {access.bank!r} has no transfer bandwidth")
        latency = memory.write_latency_cycles if write else memory.read_latency_cycles
        if access.stride == row_bytes:
            return latency + _ceildiv(access.rows * row_bytes, bandwidth)
        return access.rows * (latency + _ceildiv(row_bytes, bandwidth))


def _literal_shape(node):
    if not isinstance(node, ast.List) or not node.elts or not isinstance(node.elts[0], ast.List):
        return None
    # The instruction DSL already validates that tile literals are rectangular.
    return len(node.elts), len(node.elts[0].elts)


def _matmul_expression(value):
    wrap = call_arguments(value, "wrap_i32", 1)
    if wrap is not None:
        value = wrap[0]
    args = call_arguments(value, "matmul_int", 2)
    if args is not None:
        return args, None
    if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
        for product, acc in ((value.left, value.right), (value.right, value.left)):
            args = call_arguments(product, "matmul_int", 2)
            if args is not None:
                return args, acc
    return None
