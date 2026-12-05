"""Symbolic bank locations and rectangular grid selections."""

from dataclasses import dataclass

from ..nodes import Call, Expression


@dataclass(frozen=True)
class Grid:
    node: Call

    @property
    def text(self) -> str:
        return str(self.node)


class Location:
    """A state location or local location alias used by the Python API."""

    def __init__(self, node: Expression) -> None:
        if not isinstance(node, Expression):
            raise TypeError("Location expects an expression node")
        self.node = node

    @property
    def text(self) -> str:
        return str(self.node)

    def __bool__(self) -> bool:
        raise TypeError("symbolic TISA expressions have no Python truth value")
