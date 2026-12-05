"""Symbolic Python operators that build structured TISA expressions."""

from dataclasses import dataclass
from itertools import product

from .evaluation import parse_expression
from .nodes import Binary, Call, Choice, Comparison, Constant, Expression, TileLiteral


class _Symbol:
    def __init__(self, text):
        self.node = parse_expression(text) if isinstance(text, str) else text

    def __bool__(self):
        raise TypeError("symbolic TISA expressions have no Python truth value")

    @property
    def text(self):
        return str(self.node)


class Index(_Symbol):
    def __add__(self, other):
        return Index(Binary(self.node, "+", index_node(other)))

    __radd__ = __add__

    def __mul__(self, other):
        return Index(Binary(self.node, "*", index_node(other)))

    __rmul__ = __mul__

    def __and__(self, other):
        return Index(Binary(self.node, "&", index_node(other)))

    def __lt__(self, other):
        return Predicate(Comparison(self.node, "<", index_node(other)))

    def __le__(self, other):
        return Predicate(Comparison(self.node, "<=", index_node(other)))

    def __gt__(self, other):
        return Predicate(Comparison(index_node(other), "<", self.node))

    def __ge__(self, other):
        return Predicate(Comparison(index_node(other), "<=", self.node))

    def __ne__(self, other):
        return Predicate(Comparison(self.node, "!=", index_node(other)))

    def __eq__(self, other):
        return Predicate(Comparison(self.node, "==", index_node(other)))


def index_node(value):
    if isinstance(value, Index):
        return value.node
    if type(value) is int and value >= 0:
        return Constant(value)
    raise TypeError("expected a symbolic index or nonnegative integer")


def format_index(value):
    return str(index_node(value))


def select_eq(left, right, equal, unequal):
    return Index(Call("select_eq", tuple(map(index_node, (left, right, equal, unequal)))))


@dataclass(frozen=True)
class Grid:
    node: Call

    @property
    def text(self):
        return str(self.node)


def grid(offset, rows, columns, stride):
    """Select a rectangle using a byte offset and byte stride."""
    return Grid(Call("grid", tuple(map(index_node, (offset, rows, columns, stride)))))


class Predicate(_Symbol):
    pass

class Tile(_Symbol):
    def __add__(self, other):
        return Tile(Binary(self.node, "+", tile_node(other)))


def tile_node(value):
    if not isinstance(value, Tile):
        raise TypeError("expected a TISA bank selection or tile expression")
    return value.node


def format_tile_expression(value):
    return str(tile_node(value))


@dataclass(frozen=True)
class TileChoice(_Symbol):
    condition: Comparison
    when_true: Expression
    when_false: Expression

    @property
    def text(self):
        return str(self)

    def __str__(self):
        return f"if {self.condition} {{ {self.when_true} }} else {{ {self.when_false} }}"


def select_tile(condition, when_true, when_false):
    """Choose a next-state tile expression using a configured predicate."""
    if not isinstance(condition, Predicate):
        raise TypeError("select_tile expects a symbolic comparison")
    return TileChoice(condition.node, tile_node(when_true), tile_node(when_false))


def matmul_int(a, b):
    return Tile(Call("matmul_int", (tile_node(a), tile_node(b))))


def signed_i32(value):
    """Wrap an integer to the signed 32-bit range."""
    return ((value + (1 << 31)) % (1 << 32)) - (1 << 31)


def wrap_i32(value):
    return Tile(Call("wrap_i32", (tile_node(value),)))


def tile_literal(*rows):
    if (
        not rows or not rows[0]
        or any(len(row) != len(rows[0]) for row in rows)
        or any(type(value) is not int for row in rows for value in row)
    ):
        raise ValueError("expected a nonempty rectangular integer tile")
    return Tile(TileLiteral(tuple(tuple(row) for row in rows)))


def _resize_tile(operation, value, rows, columns):
    return Tile(Call(operation, (tile_node(value), scalar(rows).node, scalar(columns).node)))


def pad_tile(value, rows, columns):
    return _resize_tile("pad_tile", value, rows, columns)


def crop_tile(value, rows, columns):
    return _resize_tile("crop_tile", value, rows, columns)


class Location(Tile):
    pass


def read_scalar(location):
    """Use an indexed scalar bank element as an instruction operand."""
    if not isinstance(location, Location):
        raise TypeError("read_scalar expects an indexed state location")
    return Index(location.node)


def scalar(value):
    """Use an integer expression as the value of a scalar state assignment."""
    return Tile(Call("scalar", (index_node(value),)))


def tile_alternatives(node, branches):
    """Substitute tile choices, including choices nested inside tile arithmetic."""
    if isinstance(node, (Choice, TileChoice)):
        for arm in branches(node):
            yield from tile_alternatives(arm, branches)
    elif isinstance(node, Binary):
        for left, right in product(tile_alternatives(node.left, branches),
                                   tile_alternatives(node.right, branches)):
            yield Binary(left, node.op, right)
    elif isinstance(node, Call) and node.name != "scalar":
        for arguments in product(*(tile_alternatives(arg, branches) for arg in node.arguments)):
            yield Call(node.name, arguments)
    else:
        yield node
