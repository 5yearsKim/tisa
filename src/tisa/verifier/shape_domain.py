"""Shape bounds derived from tensor placements in finite state banks."""

from collections.abc import Iterator, Mapping
from math import prod

import z3

from ..evaluation import ConditionValue, comparison
from ..nodes import Binary, Call, Choice, Constant, Expression, Name
from ..schedules.definition import ScheduleDefinition
from ..schedules.evaluation import tensor_banks
from ..states.definition import Dimension, StateFieldType
from .symbolic_execution import VerificationInconclusive

Index = int | z3.ArithRef


def index_expression(
    node: Expression,
    values: Mapping[str, Index],
    bases: Mapping[str, Index],
) -> Index:
    def evaluate(child: Expression) -> Index:
        return index_expression(child, values, bases)

    match node:
        case Constant(value):
            return value
        case Name(name):
            return values[name]
        case Binary(left, "+", right):
            return evaluate(left) + evaluate(right)
        case Binary(left, "-", right):
            return evaluate(left) - evaluate(right)
        case Binary(left, "*", right):
            return evaluate(left) * evaluate(right)
        case Binary(left, "//", right):
            divisor = constant_integer(evaluate(right))
            if divisor is not None and divisor != 0:
                value = evaluate(left)
                if type(value) is int:
                    return value // divisor
                # Z3 and Python use different conventions for a negative divisor.
                return value / divisor if divisor > 0 else -value / -divisor
        case Call("base", (Name(name),)):
            return bases[name]
        case Call("min" | "max" as operation, (left, right)):
            a, b = evaluate(left), evaluate(right)
            return choose(a <= b if operation == "min" else a >= b, a, b)
        case Choice(condition, when_true, when_false):
            predicate = index_condition(condition, values, bases)
            if isinstance(predicate, bool):
                return evaluate(when_true if predicate else when_false)
            return z3.If(predicate, evaluate(when_true), evaluate(when_false))
    raise VerificationInconclusive(f"unsupported symbolic index expression {node}")


def index_condition(
    node: Expression, values: Mapping[str, Index], bases: Mapping[str, Index]
) -> ConditionValue:
    if isinstance(node, Choice):
        condition = index_condition(node.condition, values, bases)
        if isinstance(condition, bool):
            arm = node.when_true if condition else node.when_false
            return index_condition(arm, values, bases)
        return z3.If(
            condition,
            index_condition(node.when_true, values, bases),
            index_condition(node.when_false, values, bases),
        )
    return comparison(
        node, lambda expression: index_expression(expression, values, bases)
    )


def choose(condition: bool | z3.BoolRef, left: Index, right: Index) -> Index:
    if isinstance(condition, bool):
        return left if condition else right
    return z3.If(condition, left, right)


def constant_integer(value: Index) -> int | None:
    if type(value) is int:
        return value
    simplified = z3.simplify(value)
    return simplified.as_long() if z3.is_int_value(simplified) else None


class ShapeDomain:
    """Derive finite bounds and enumerate feasible placements on demand."""

    def __init__(
        self, schedule: ScheduleDefinition, fields: Mapping[str, StateFieldType]
    ) -> None:
        self.allocations = list(tensor_banks(schedule, fields))
        self.bounds: dict[str, int] = {}
        for _, _, layout, capacity in self.allocations:
            fixed_size = prod(dim for dim in layout.shape if type(dim) is int)
            for dim in layout.shape:
                if isinstance(dim, Dimension):
                    bound = capacity // fixed_size
                    self.bounds[dim.name] = min(self.bounds.get(dim.name, bound), bound)
        if self.bounds.keys() != set(schedule.goal.dimensions):
            raise ValueError("every goal dimension must occur in a placed tensor")

    def shapes(self) -> Iterator[dict[str, int]]:
        names = tuple(self.bounds)
        shape = dict.fromkeys(names, 1)

        def visit(axis: int) -> Iterator[dict[str, int]]:
            if axis == len(names):
                yield shape.copy()
                return
            name = names[axis]
            for size in range(1, self.bounds[name] + 1):
                shape[name] = size
                # Later dimensions are at their minimum, so larger values
                # of this dimension cannot fit once this one fails.
                if not self.fits(shape):
                    break
                yield from visit(axis + 1)
            shape[name] = 1

        if names or self.fits(shape):
            yield from visit(0)

    def fits(self, shape: Mapping[str, int]) -> bool:
        ends: dict[str, int] = {}
        for bank, _, layout, capacity in self.allocations:
            size = prod(
                shape[dim.name] if isinstance(dim, Dimension) else dim
                for dim in layout.shape
            )
            ends[bank] = ends.get(bank, 0) + size
            if ends[bank] > capacity:
                return False
        return True
