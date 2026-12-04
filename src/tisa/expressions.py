"""Symbolic indices, predicates, and tile expressions."""

from dataclasses import dataclass


class _Symbol:
    def __bool__(self):
        raise TypeError("symbolic TISA expressions have no Python truth value")


class Index(_Symbol):
    def __init__(self, text):
        self.text = text

    def __add__(self, other):
        return Index(f"({self.text} + {format_index(other)})")

    __radd__ = __add__

    def __mul__(self, other):
        return Index(f"({self.text} * {format_index(other)})")

    __rmul__ = __mul__

    def __lt__(self, other):
        return Predicate(f"{self.text} < {format_index(other)}")

    def __le__(self, other):
        return Predicate(f"{self.text} <= {format_index(other)}")

    def __gt__(self, other):
        return Predicate(f"{format_index(other)} < {self.text}")

    def __ge__(self, other):
        return Predicate(f"{format_index(other)} <= {self.text}")

    def __eq__(self, other):
        return Predicate(f"{self.text} == {format_index(other)}")


def format_index(value):
    if isinstance(value, Index):
        return value.text
    if type(value) is int and value >= 0:
        return str(value)
    raise TypeError("expected a symbolic index or nonnegative integer")


def select_eq(left, right, equal, unequal):
    arguments = ", ".join(map(format_index, (left, right, equal, unequal)))
    return Index(f"select_eq({arguments})")


@dataclass(frozen=True)
class Grid:
    text: str


def grid(offset, rows, columns, stride):
    """Select a rectangle using a byte offset and byte stride."""
    arguments = ", ".join(map(format_index, (offset, rows, columns, stride)))
    return Grid(f"grid({arguments})")


@dataclass(eq=False)
class Predicate(_Symbol):
    text: str


@dataclass(eq=False)
class Tile(_Symbol):
    text: str

    def __add__(self, other):
        return Tile(f"{self.text} + {format_tile_expression(other)}")


def format_tile_expression(value):
    if not isinstance(value, Tile):
        raise TypeError("expected a TISA bank selection or tile expression")
    return value.text


@dataclass(frozen=True)
class TileChoice(_Symbol):
    condition: str
    when_true: str
    when_false: str

    def __str__(self):
        return f"if {self.condition} {{ {self.when_true} }} else {{ {self.when_false} }}"


def select_tile(condition, when_true, when_false):
    """Choose a next-state tile expression using a configured predicate."""
    if not isinstance(condition, Predicate):
        raise TypeError("select_tile expects a symbolic comparison")
    return TileChoice(condition.text, format_tile_expression(when_true),
                      format_tile_expression(when_false))


def matmul_int(a, b):
    left = format_tile_expression(a)
    right = format_tile_expression(b)
    return Tile(f"matmul_int({left}, {right})")


def signed_i32(value):
    """Wrap an integer to the signed 32-bit range."""
    return ((value + (1 << 31)) % (1 << 32)) - (1 << 31)


def wrap_i32(value):
    return Tile(f"wrap_i32({format_tile_expression(value)})")


def tile_literal(*rows):
    if (
        not rows or not rows[0]
        or any(len(row) != len(rows[0]) for row in rows)
        or any(type(value) is not int for row in rows for value in row)
    ):
        raise ValueError("expected a nonempty rectangular integer tile")
    elements = ", ".join("[" + ", ".join(map(str, row)) + "]" for row in rows)
    return Tile(f"[{elements}]")


def _resize_tile(operation, value, rows, columns):
    tile = format_tile_expression(value)
    height, width = format_index(rows), format_index(columns)
    return Tile(f"{operation}({tile}, scalar({height}), scalar({width}))")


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
    return Index(location.text)


def scalar(value):
    """Use an integer expression as the value of a scalar state assignment."""
    return Tile(f"scalar({format_index(value)})")
