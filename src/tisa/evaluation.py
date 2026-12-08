"""Evaluate structured expressions."""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterable, Iterator, Mapping
from fractions import Fraction
from itertools import product
from typing import TYPE_CHECKING

from z3 import ArithRef, BoolRef

from .nodes import (
    BankAccess,
    Binary,
    Call,
    Cast,
    Choice,
    Comparison,
    Constant,
    Expression,
    Name,
)

if TYPE_CHECKING:
    from .instructions.definition import InstructionBranch, InstructionDefinition


ScalarValue = int | float | Fraction | ArithRef
ConditionValue = bool | BoolRef
MergeScalar = Callable[[ConditionValue, ScalarValue, ScalarValue], ScalarValue]


_ARITHMETIC = {"+": operator.add, "-": operator.sub, "*": operator.mul}
_COMPARISONS = {
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    ">=": operator.ge,
}


def bank_selection(node: Expression) -> tuple[str, Expression]:
    if isinstance(node, BankAccess):
        return node.bank, node.selector
    raise ValueError("expected a state bank selection")


def call_arguments(
    node: Expression, name: str, count: int
) -> tuple[Expression, ...] | None:
    if isinstance(node, Call) and node.name == name and len(node.arguments) == count:
        return node.arguments
    return None


def scalar(
    node: Expression,
    values: Mapping[str, object],
    bases: Mapping[str, int] | None = None,
    *,
    read: Callable[[BankAccess], ScalarValue] | None = None,
    merge: MergeScalar | None = None,
) -> ScalarValue:
    def evaluate(child: Expression) -> ScalarValue:
        return scalar(child, values, bases, read=read, merge=merge)

    if isinstance(node, Choice):
        condition = comparison(node.condition, evaluate)
        if isinstance(condition, bool):
            return evaluate(node.when_true if condition else node.when_false)
        if merge is None:
            raise RuntimeError("symbolic scalar choice requires a configured predicate")
        try:
            return merge(condition, evaluate(node.when_true), evaluate(node.when_false))
        except ValueError as error:
            raise RuntimeError(
                "verification inconclusive: cannot evaluate both symbolic arms"
            ) from error

    if isinstance(node, Constant):
        return node.value
    if isinstance(node, Name):
        value = values.get(node.name)
        if type(value) is not int:
            raise ValueError(f"expected an integer for {node.name!r}")
        return value
    if isinstance(node, Binary) and node.op == "&":
        value, mask = evaluate(node.left), evaluate(node.right)
        if type(value) is int and type(mask) is int:
            return value & mask
        raise RuntimeError("symbolic bit masks require concrete operands")
    if isinstance(node, Binary) and node.op == "//":
        left, right = evaluate(node.left), evaluate(node.right)
        if type(left) is int and type(right) is int and right != 0:
            return left // right
        raise ValueError(
            "floor division requires concrete integers and a nonzero divisor"
        )
    if isinstance(node, Binary) and node.op in _ARITHMETIC:
        return _ARITHMETIC[node.op](evaluate(node.left), evaluate(node.right))
    if isinstance(node, BankAccess) and read is not None:
        return read(node)
    args = call_arguments(node, "min", 2)
    if args is not None:
        return min(evaluate(arg) for arg in args)
    args = call_arguments(node, "max", 2)
    if args is not None:
        return max(evaluate(arg) for arg in args)
    args = call_arguments(node, "base", 1)
    if args is not None and bases is not None and isinstance(args[0], Name):
        return bases[args[0].name]
    raise ValueError(f"unsupported scalar expression {str(node)!r}")


def selected(
    choice: Choice | InstructionBranch,
    evaluate: Callable[[Expression], ScalarValue],
) -> Expression | InstructionDefinition:
    condition = comparison(choice.condition, evaluate)
    if not isinstance(condition, bool):
        raise RuntimeError(
            "verification inconclusive: instruction branch requires a configured predicate"
        )
    return choice.when_true if condition else choice.when_false


def comparison(
    node: Expression, evaluate: Callable[[Expression], ScalarValue]
) -> ConditionValue:
    if isinstance(node, Choice):
        return comparison(selected(node, evaluate), evaluate)
    if not isinstance(node, Comparison):
        raise ValueError("expected a scalar comparison")
    return _COMPARISONS[node.op](evaluate(node.left), evaluate(node.right))


def tile_alternatives(
    node: Expression,
    branches: Callable[[Choice], Iterable[Expression]],
) -> Iterator[Expression]:
    """Substitute tile choices, including choices nested inside tile arithmetic."""
    if isinstance(node, Choice):
        for arm in branches(node):
            yield from tile_alternatives(arm, branches)
    elif isinstance(node, Binary):
        for left, right in product(
            tile_alternatives(node.left, branches),
            tile_alternatives(node.right, branches),
        ):
            yield Binary(left, node.op, right)
    elif isinstance(node, Cast):
        for operand in tile_alternatives(node.operand, branches):
            yield Cast(operand, node.dtype, node.overflow, node.integer_overflow)
    elif isinstance(node, Call) and node.name != "scalar":
        for arguments in product(
            *(tile_alternatives(arg, branches) for arg in node.arguments)
        ):
            yield Call(node.name, arguments)
    else:
        yield node
