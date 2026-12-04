"""Expand captured Python schedules for concrete goal dimensions."""

import ast
import operator
import re
from dataclasses import dataclass
from functools import lru_cache
from math import prod

from ..dimensions import format_dimension
from .definition import Invocation, Local, Loop, Overwrite


_ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}
_COMPARISONS = {
    ast.Lt: operator.lt, ast.LtE: operator.le, ast.Eq: operator.eq,
    ast.NotEq: operator.ne, ast.Gt: operator.gt, ast.GtE: operator.ge,
}
_BANK = re.compile(r"\$([a-zA-Z_][a-zA-Z_0-9]*)'?")


@lru_cache(maxsize=1024)
def parse_expression(text):
    # The captured expressions use dollar-prefixed bank names and a prime
    # for writes. The equation already distinguishes the write from the read.
    return ast.parse(_BANK.sub(r"__banks.\1", text), mode="eval").body


def bank_selection(node):
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "__banks"
    ):
        return node.value.attr, node.slice
    raise ValueError("expected a state bank selection")


def call_arguments(node, name, count):
    if (
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == name and len(node.args) == count and not node.keywords
    ):
        return node.args
    return None


def scalar(node, values, bases=None, *, read=None):
    def evaluate(child):
        return scalar(child, values, bases, read=read)

    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name):
        value = values.get(node.id)
        if type(value) is not int:
            raise ValueError(f"expected an integer for {node.id!r}")
        return value
    if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
        return _ARITHMETIC[type(node.op)](evaluate(node.left), evaluate(node.right))
    if isinstance(node, ast.Subscript) and read is not None:
        return read(node)
    args = call_arguments(node, "min", 2)
    if args is not None:
        return min(evaluate(arg) for arg in args)
    args = call_arguments(node, "base", 1)
    if args is not None and bases is not None and isinstance(args[0], ast.Name):
        return bases[args[0].id]
    args = call_arguments(node, "select_eq", 4)
    if args is not None:
        left, right, equal, unequal = args
        condition = evaluate(left) == evaluate(right)
        if not isinstance(condition, bool):
            raise RuntimeError("symbolic select_eq condition is unsupported")
        return evaluate(equal if condition else unequal)
    raise ValueError(f"unsupported scalar expression {ast.unparse(node)!r}")


def comparison(text, evaluate):
    node = parse_expression(text)
    return _COMPARISONS[type(node.ops[0])](
        evaluate(node.left), evaluate(node.comparators[0])
    )


@dataclass(frozen=True)
class TileSlot:
    bank: str
    index: int


@dataclass(frozen=True)
class PlacedTensor:
    bank: str
    base: int
    shape: tuple[int, int]


def place_tensors(schedule, shape, fields):
    if shape.keys() != set(schedule.goal.dimensions):
        expected = ", ".join(schedule.goal.dimensions)
        raise ValueError(f"shape must provide exactly these goal dimensions: {expected}")
    if any(type(size) is not int or size <= 0 for size in shape.values()):
        raise ValueError("shape dimensions must be positive integers")
    for predicate in schedule.goal.requirements:
        if not comparison(predicate, lambda node: scalar(node, shape)):
            raise ValueError(f"goal {schedule.goal.name!r} requires {predicate}")

    tensors = {tensor.name: tensor for tensor in (*schedule.goal.inputs, schedule.goal.output)}
    ends = {}
    placements = {}
    for placement in schedule.placements:
        bank = placement.bank
        layout = fields[bank]
        for name in placement.tensors:
            tensor = tensors[name]
            if layout.dtype != tensor.layout.dtype or len(layout.shape or ()) != 1:
                raise ValueError(f"tensor {name!r} requires a flat {tensor.layout.dtype} bank")
            base = ends.get(bank, 0)
            dimensions = tuple(dim if type(dim) is int else shape[format_dimension(dim)]
                               for dim in tensor.layout.shape)
            placements[name] = PlacedTensor(bank, base, dimensions)
            ends[bank] = base + prod(dimensions)
            if ends[bank] > layout.shape[0]:
                raise ValueError(f"tensor {name!r} exceeds the capacity of bank {bank!r}")
    return placements


def expand_schedule(schedule, shape, fields, placements, *, on_overwrite=None):
    bases = {name: placement.base for name, placement in placements.items()}
    yield from _expand(schedule.body, dict(shape), bases, fields, on_overwrite)


def _expand(statements, values, bases, fields, on_overwrite):
    for statement in statements:
        if isinstance(statement, Local):
            node = parse_expression(statement.value)
            if statement.value.startswith("$"):
                bank, selector = bank_selection(node)
                index = scalar(selector, values, bases)
                layout = fields[bank].shape or ()
                slots = layout[0] if len(layout) == 3 else 1
                if len(layout) < 2 or not 0 <= index < slots:
                    raise ValueError(f"invalid tile slot {bank}[{index}]")
                values[statement.name] = TileSlot(bank, index)
            else:
                values[statement.name] = scalar(node, values, bases)
        elif isinstance(statement, Loop):
            start = scalar(parse_expression(statement.start), values, bases)
            stop = scalar(parse_expression(statement.stop), values, bases)
            step = 1 if statement.step is None else scalar(
                parse_expression(statement.step), values, bases
            )
            for index in range(start, stop, step):
                scope = {**values, statement.index: index}
                yield from _expand(statement.body, scope, bases, fields, on_overwrite)
        elif isinstance(statement, Invocation):
            operands = []
            for text in statement.operands:
                value = values.get(text)
                if not isinstance(value, TileSlot):
                    value = scalar(parse_expression(text), values, bases)
                operands.append(value)
            yield statement.name, tuple(operands)
        elif isinstance(statement, Overwrite) and on_overwrite is not None:
            for location in statement.locations:
                on_overwrite(location[1:] if location.startswith("$") else values[location])
