"""Linear integer expressions and the admissible shape domain."""

from collections.abc import Mapping
from dataclasses import dataclass

import z3

from ..evaluation import ConditionValue, comparison
from ..nodes import Binary, Call, Choice, Constant, Expression, Name
from ..schedules.definition import ScheduleDefinition
from ..schedules.evaluation import tensor_banks
from ..states.definition import Dimension
from .symbolic_executor import VerificationInconclusive

Index = int | z3.ArithRef


def constant_integer(value: Index) -> int | None:
    if type(value) is int:
        return value
    simplified = z3.simplify(value)
    return simplified.as_long() if z3.is_int_value(simplified) else None


def linear_product(left: Index, right: Index) -> Index:
    scalar = constant_integer(left)
    if scalar is not None:
        return scalar * right
    scalar = constant_integer(right)
    if scalar is not None:
        return left * scalar
    raise VerificationInconclusive(
        "symbolic indexing requires linear integer arithmetic"
    )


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
        case Name(name) if name in values:
            return values[name]
        case Binary(left, "+", right):
            return evaluate(left) + evaluate(right)
        case Binary(left, "-", right):
            return evaluate(left) - evaluate(right)
        case Binary(left, "*", right):
            return linear_product(evaluate(left), evaluate(right))
        case Binary(left, "//", right):
            divisor = constant_integer(evaluate(right))
            if divisor is not None and divisor != 0:
                value = evaluate(left)
                if type(value) is int:
                    return value // divisor
                return value / divisor if divisor > 0 else -value / -divisor
        case Call("base", (Name(name),)) if name in bases:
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


def choose(condition: ConditionValue, left: Index, right: Index) -> Index:
    if isinstance(condition, bool):
        return left if condition else right
    return z3.If(condition, left, right)


@dataclass(frozen=True)
class Cell:
    bank: str
    index: Index

    def matches(self, other: "Cell") -> ConditionValue:
        return self.bank == other.bank and self.index == other.index


@dataclass(frozen=True)
class TensorRegion:
    bank: str
    base: Index
    shape: tuple[Index, ...]
    size: Index

    def contains(self, cell: Cell) -> ConditionValue:
        return cell.bank == self.bank and (
            (self.base <= cell.index) & (cell.index < self.base + self.size)
        )

    def cell(self, coordinates: tuple[Index, ...]) -> Cell:
        index = 0
        for size, coordinate in zip(self.shape, coordinates, strict=True):
            index = linear_product(index, size) + coordinate
        return Cell(self.bank, self.base + index)


class ShapeDomain:
    """Check obligations under the contract, schedule, and placement constraints."""

    def __init__(self, schedule: ScheduleDefinition) -> None:
        self.context = z3.Context()
        self.solver = z3.Then("simplify", "qe-light", "qsat", ctx=self.context).solver()
        self.solver.set(timeout=5_000)
        self.true = z3.BoolVal(True, ctx=self.context)
        self.false = z3.BoolVal(False, ctx=self.context)
        self.dimensions = {
            name: self.integer(name) for name in schedule.contract.dimensions
        }
        self.solver.add(*(value > 0 for value in self.dimensions.values()))

        ends: dict[str, Index] = {}
        self.tensors: dict[str, TensorRegion] = {}
        for bank, name, layout, capacity in tensor_banks(schedule):
            shape = tuple(
                self.dimensions[dim.name] if isinstance(dim, Dimension) else dim
                for dim in layout.shape
            )
            size = 1
            for extent in shape:
                size = linear_product(size, extent)
            base = ends.get(bank, 0)
            self.tensors[name] = TensorRegion(bank, base, shape, size)
            ends[bank] = base + size
            self.solver.add(ends[bank] <= capacity)
        self.bases = {name: region.base for name, region in self.tensors.items()}
        for predicate in (*schedule.contract.requirements, *schedule.requirements):
            self.solver.add(index_condition(predicate, self.dimensions, {}))
        if self.find(self.true) is None:
            raise ValueError(f"schedule {schedule.name!r} has no admissible shapes")

    def integer(self, name: str) -> z3.ArithRef:
        return z3.FreshInt(name, ctx=self.context)

    def all(self, *conditions: ConditionValue) -> z3.BoolRef:
        return z3.And(self.true, *conditions)

    def any(self, *conditions: ConditionValue) -> z3.BoolRef:
        return z3.Or(self.false, *conditions)

    def negate(self, condition: ConditionValue) -> z3.BoolRef:
        return z3.Not(condition, ctx=self.context)

    def find(self, condition: ConditionValue) -> z3.ModelRef | None:
        condition = z3.simplify(self.all(condition))
        if z3.is_false(condition):
            return None
        # Use a push frame so qsat reconstructs a model for free witnesses.
        self.solver.push()
        try:
            self.solver.add(condition)
            status = self.solver.check()
            if status == z3.unknown:
                raise VerificationInconclusive(
                    f"symbolic shape query was inconclusive: {self.solver.reason_unknown()}"
                )
            return self.solver.model() if status == z3.sat else None
        finally:
            self.solver.pop()

    def shape(self, model: z3.ModelRef) -> dict[str, int]:
        return {name: number(model, value) for name, value in self.dimensions.items()}

    def require(
        self, condition: ConditionValue, when: ConditionValue, message: str
    ) -> None:
        model = self.find(self.all(when, self.negate(condition)))
        if model is not None:
            raise ValueError(f"shape={self.shape(model)}: counterexample: {message}")

    def admit(
        self, condition: ConditionValue, when: ConditionValue, message: str
    ) -> None:
        model = self.find(self.all(when, self.negate(condition)))
        if model is not None:
            raise VerificationInconclusive(f"shape={self.shape(model)}: {message}")


def number(model: z3.ModelRef, value: Index) -> int:
    return (
        value
        if type(value) is int
        else model.eval(value, model_completion=True).as_long()
    )
