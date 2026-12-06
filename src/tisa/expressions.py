"""Instruction expression builders and formatting helpers."""

from .commands import (
    crop_tile,
    grid,
    matmul_int,
    pad_tile,
    read_scalar,
    scalar,
    select_tile,
    tile_literal,
    wrap_i32,
)
from .instructions.validation import index_node, tile_node
from .nodes import Expression
from .states.location import Location

__all__ = [
    "crop_tile",
    "format_index",
    "format_tile_expression",
    "grid",
    "matmul_int",
    "pad_tile",
    "read_scalar",
    "scalar",
    "select_tile",
    "tile_literal",
    "wrap_i32",
]


def format_index(value: Expression | int) -> str:
    return str(index_node(value))


def format_tile_expression(value: Expression | Location) -> str:
    return str(tile_node(value))
