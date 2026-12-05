"""Build TISA expression trees for Python instruction definitions."""

from __future__ import annotations

from collections.abc import Sequence

from .instructions.validation import index_node, is_predicate, tile_node
from .nodes import BankAccess, Call, Choice, Expression, TileChoice, TileLiteral
from .states.location import Grid, Location


def format_index(value: Expression | int) -> str:
    return str(index_node(value))


def grid(
    offset: Expression | int,
    rows: Expression | int,
    columns: Expression | int,
    stride: Expression | int,
) -> Grid:
    """Select a rectangle using a byte offset and byte stride."""
    return Grid(Call("grid", tuple(map(index_node, (offset, rows, columns, stride)))))


def format_tile_expression(value: Expression | Location) -> str:
    return str(tile_node(value))


def select_tile(
    condition: Expression,
    when_true: Expression | Location,
    when_false: Expression | Location,
) -> TileChoice:
    """Choose a next-state tile expression using a configured predicate."""
    if not is_predicate(condition):
        raise TypeError("select_tile expects a symbolic comparison")
    return TileChoice(condition, tile_node(when_true), tile_node(when_false))


def matmul_int(a: Expression | Location, b: Expression | Location) -> Call:
    return Call("matmul_int", (tile_node(a), tile_node(b)))


def wrap_i32(value: Expression | Location) -> Call:
    return Call("wrap_i32", (tile_node(value),))


def tile_literal(*rows: Sequence[int]) -> TileLiteral:
    if (
        not rows
        or not rows[0]
        or any(len(row) != len(rows[0]) for row in rows)
        or any(type(value) is not int for row in rows for value in row)
    ):
        raise ValueError("expected a nonempty rectangular integer tile")
    return TileLiteral(tuple(tuple(row) for row in rows))


def _resize_tile(
    operation: str,
    value: Expression | Location,
    rows: Expression | int,
    columns: Expression | int,
) -> Call:
    return Call(operation, (tile_node(value), scalar(rows), scalar(columns)))


def pad_tile(
    value: Expression | Location, rows: Expression | int, columns: Expression | int
) -> Call:
    return _resize_tile("pad_tile", value, rows, columns)


def crop_tile(
    value: Expression | Location, rows: Expression | int, columns: Expression | int
) -> Call:
    return _resize_tile("crop_tile", value, rows, columns)


def read_scalar(location: Location | BankAccess | Choice) -> Expression:
    """Use an indexed scalar bank element as an instruction operand."""
    if isinstance(location, (BankAccess, Choice)):
        return index_node(location)
    if not isinstance(location, Location):
        raise TypeError("read_scalar expects an indexed state location")
    return index_node(location.node)


def scalar(value: Expression | int) -> Call:
    """Use an integer expression as the value of a scalar state assignment."""
    return Call("scalar", (index_node(value),))
