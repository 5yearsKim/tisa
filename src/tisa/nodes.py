"""Structured expressions shared by instruction capture and evaluation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Constant:
    value: int

    def __str__(self):
        return str(self.value)


@dataclass(frozen=True)
class Name:
    name: str

    def __str__(self):
        return self.name


@dataclass(frozen=True)
class Binary:
    left: Expression
    op: str
    right: Expression

    def __str__(self):
        return f"({self.left} {self.op} {self.right})"


@dataclass(frozen=True)
class Comparison:
    left: Expression
    op: str
    right: Expression

    def __str__(self):
        return f"{self.left} {self.op} {self.right}"


@dataclass(frozen=True)
class Choice:
    condition: Expression
    when_true: Expression
    when_false: Expression

    def __str__(self):
        return f"({self.when_true} if {self.condition} else {self.when_false})"


@dataclass(frozen=True)
class Call:
    name: str
    arguments: tuple[Expression, ...]

    def __str__(self):
        return f"{self.name}({', '.join(map(str, self.arguments))})"


@dataclass(frozen=True)
class Slice:
    start: Expression
    stop: Expression

    def __str__(self):
        return f"{self.start} : {self.stop}"


@dataclass(frozen=True)
class BankAccess:
    bank: str
    selector: Expression

    def __str__(self):
        return f"${self.bank}[{self.selector}]"


@dataclass(frozen=True)
class TileLiteral:
    rows: tuple[tuple[int, ...], ...]

    def __str__(self):
        return str([list(row) for row in self.rows])


Expression = Choice | Constant | Name | Binary | Comparison | Call | Slice | BankAccess | TileLiteral
