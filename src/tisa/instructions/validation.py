"""Check which expression trees can serve as instruction indices, predicates, and tiles."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeGuard

from ..nodes import (
    BankAccess,
    Binary,
    Call,
    Choice,
    Comparison,
    Constant,
    Expression,
    Name,
    TileLiteral,
)
from ..states.location import Location

if TYPE_CHECKING:
    from .definition import InstructionDefinition


def is_index(
    value: object, scope: InstructionDefinition | None = None
) -> TypeGuard[Expression]:
    match value:
        case Constant():
            return True
        case Name(name):
            return scope is None or name in scope.operands
        case BankAccess(bank, selector):
            if scope is not None:
                state = scope.isa.state
                fields = state.__tisa_fields__ if state is not None else {}
                if bank not in fields or len(fields[bank].shape or ()) > 1:
                    return False
            return is_index(selector, scope)
        case Binary(left, op, right):
            return (
                op in ("+", "-", "*", "&")
                and is_index(left, scope)
                and is_index(right, scope)
            )
        case Choice(condition, left, right):
            return (
                is_predicate(condition, scope)
                and is_index(left, scope)
                and is_index(right, scope)
            )
    return False


def is_predicate(
    value: object, scope: InstructionDefinition | None = None
) -> TypeGuard[Expression]:
    match value:
        case Comparison(left, op, right):
            return (
                op in ("<", "<=", "==", "!=", ">", ">=")
                and is_index(left, scope)
                and is_index(right, scope)
            )
        case Choice(condition, left, right):
            return all(is_predicate(part, scope) for part in (condition, left, right))
    return False


def index_node(value: object, scope: InstructionDefinition | None = None) -> Expression:
    if type(value) is int and value >= 0:
        return Constant(value)
    if is_index(value, scope):
        return value
    raise TypeError(
        f"expected an integer expression or nonnegative integer, got {value}"
    )


def is_tile(value: object, scope: InstructionDefinition | None = None) -> bool:
    match value:
        case Location():
            return is_tile(value.node, scope)
        case BankAccess() | TileLiteral():
            return True
        case Binary(left, "+", right):
            return is_tile(left, scope) and is_tile(right, scope)
        case Choice(condition, left, right):
            return (
                is_predicate(condition, scope)
                and is_tile(left, scope)
                and is_tile(right, scope)
            )
        case Call("scalar", (arg,)):
            return is_index(arg, scope)
        case Call("wrap_i32" | "saturate_i8", (arg,)):
            return is_tile(arg, scope)
        case Call("matmul_int" | "dot_int", (left, right)):
            return is_tile(left, scope) and is_tile(right, scope)
        case Call(
            "crop_tile" | "pad_tile",
            (tile, Call("scalar", (rows,)), Call("scalar", (cols,))),
        ):
            return (
                is_tile(tile, scope) and is_index(rows, scope) and is_index(cols, scope)
            )
    return False


def tile_node(value: object, scope: InstructionDefinition | None = None) -> Expression:
    if isinstance(value, Location):
        value = value.node
    if isinstance(value, Expression) and is_tile(value, scope):
        return value
    raise TypeError("expected a TISA bank selection or tile expression")
