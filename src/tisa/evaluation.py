"""Evaluate structured expressions and parse textual schedule expressions."""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Callable, Mapping
from functools import lru_cache
from typing import TYPE_CHECKING

from z3 import ArithRef, BoolRef

from .nodes import (
    BankAccess,
    Binary,
    Call,
    Choice,
    Comparison,
    Constant,
    Expression,
    Name,
    Slice,
    TileLiteral,
)

if TYPE_CHECKING:
    from .expressions import TileChoice
    from .instructions.definition import InstructionBranch, InstructionDefinition


ScalarValue = int | ArithRef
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
_AST_OPERATORS = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.BitAnd: "&",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Gt: ">",
    ast.GtE: ">=",
}
_BANK = re.compile(r"\$([a-zA-Z_][a-zA-Z_0-9]*)'?")


@lru_cache(maxsize=1024)
def parse_expression(text: str) -> Expression:
    """Parse textual schedules or explicitly constructed legacy expressions."""
    return _from_ast(ast.parse(_BANK.sub(r"__banks.\1", text), mode="eval").body)


def _from_ast(node: ast.expr | None) -> Expression:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return Constant(node.value)
    if isinstance(node, ast.Name):
        return Name(node.id)
    if isinstance(node, ast.BinOp) and type(node.op) in _AST_OPERATORS:
        return Binary(
            _from_ast(node.left), _AST_OPERATORS[type(node.op)], _from_ast(node.right)
        )
    if (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and type(node.ops[0]) in _AST_OPERATORS
    ):
        return Comparison(
            _from_ast(node.left),
            _AST_OPERATORS[type(node.ops[0])],
            _from_ast(node.comparators[0]),
        )
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and not node.keywords
    ):
        return Call(node.func.id, tuple(map(_from_ast, node.args)))
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and (
            isinstance(node.value.value, ast.Name) and node.value.value.id == "__banks"
        )
    ):
        return BankAccess(node.value.attr, _from_ast(node.slice))
    if isinstance(node, ast.Slice) and node.step is None:
        return Slice(_from_ast(node.lower), _from_ast(node.upper))
    if isinstance(node, ast.List):
        rows = ast.literal_eval(node)
        return TileLiteral(tuple(tuple(row) for row in rows))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return Binary(Constant(0), "-", _from_ast(node.operand))
    raise ValueError(f"unsupported expression {ast.unparse(node)!r}")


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

    def choose(
        condition: ConditionValue, left: Expression, right: Expression
    ) -> ScalarValue:
        if isinstance(condition, bool):
            return evaluate(left if condition else right)
        if merge is None:
            raise RuntimeError("symbolic scalar choice requires a configured predicate")
        try:
            return merge(condition, evaluate(left), evaluate(right))
        except ValueError as error:
            raise RuntimeError(
                "verification inconclusive: cannot evaluate both symbolic arms"
            ) from error

    if isinstance(node, Choice):
        return choose(
            comparison(node.condition, evaluate), node.when_true, node.when_false
        )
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
    if isinstance(node, Binary) and node.op in _ARITHMETIC:
        return _ARITHMETIC[node.op](evaluate(node.left), evaluate(node.right))
    if isinstance(node, BankAccess) and read is not None:
        return read(node)
    args = call_arguments(node, "min", 2)
    if args is not None:
        return min(evaluate(arg) for arg in args)
    args = call_arguments(node, "base", 1)
    if args is not None and bases is not None and isinstance(args[0], Name):
        return bases[args[0].name]
    args = call_arguments(node, "select_eq", 4)
    if args is not None:
        left, right, equal, unequal = args
        return choose(evaluate(left) == evaluate(right), equal, unequal)
    raise ValueError(f"unsupported scalar expression {str(node)!r}")


def selected(
    choice: Choice | TileChoice | InstructionBranch,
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
