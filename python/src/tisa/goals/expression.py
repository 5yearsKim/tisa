"""Executable scalar expressions in a goal's output equation."""

import operator
from dataclasses import dataclass

from ..expressions import signed_i32


def _index(token, indices):
    return int(token) if token.isdecimal() else indices[token]


@dataclass(frozen=True)
class Constant:
    value: int

    def __str__(self):
        return str(self.value)

    def evaluate(self, inputs, indices, wrap=signed_i32):
        return self.value


@dataclass(frozen=True)
class Element:
    name: str
    row: str
    column: str

    def __str__(self):
        return f"{self.name}[{self.row},{self.column}]"

    def evaluate(self, inputs, indices, wrap=signed_i32):
        row, col = _index(self.row, indices), _index(self.column, indices)
        try:
            return inputs[self.name][row][col]
        except IndexError:
            raise ValueError(f"goal reads outside {self.name}[{row},{col}]") from None


_OPERATORS = {"+": operator.add, "-": operator.sub, "*": operator.mul}


@dataclass(frozen=True)
class Binary:
    left: "Expression"
    op: str
    right: "Expression"

    def __str__(self):
        return f"({self.left} {self.op} {self.right})"

    def evaluate(self, inputs, indices, wrap=signed_i32):
        left = self.left.evaluate(inputs, indices, wrap)
        right = self.right.evaluate(inputs, indices, wrap)
        return _OPERATORS[self.op](left, right)


@dataclass(frozen=True)
class Cast:
    name: str
    operand: "Expression"

    def __str__(self):
        return f"{self.name}({self.operand})"

    def evaluate(self, inputs, indices, wrap=signed_i32):
        value = self.operand.evaluate(inputs, indices, wrap)
        # All supported input elements already fit in signed i32.
        return value if isinstance(self.operand, Element) else wrap(value)


@dataclass(frozen=True)
class Sum:
    index: str
    upper: str
    term: "Expression"

    def __str__(self):
        return f"sum {self.index} in 0..{self.upper} {{ {self.term} }}"

    def evaluate(self, inputs, indices, wrap=signed_i32):
        return sum(self.term.evaluate(inputs, {**indices, self.index: i}, wrap)
                   for i in range(_index(self.upper, indices)))


Expression = Constant | Element | Binary | Cast | Sum
