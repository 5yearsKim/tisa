"""Expression nodes for goals, instructions, and schedules."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from .dtype import DType

CastOverflow = Literal["wrap", "saturate", "round", "auto"]


def element_name(name: str, coordinates: Iterable[object]) -> str:
    indices = ",".join(map(str, coordinates)) or "()"
    return f"{name}[{indices}]"


@dataclass(frozen=True)
class Constant:
    value: int

    def __str__(self) -> str:
        return str(self.value)


@dataclass(frozen=True)
class Name:
    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Element:
    name: str
    indices: tuple[Expression, ...]

    def __str__(self) -> str:
        return element_name(self.name, self.indices)


@dataclass(frozen=True)
class Binary:
    left: Expression
    op: str
    right: Expression

    def __str__(self) -> str:
        return f"({self.left} {self.op} {self.right})"


@dataclass(frozen=True)
class TensorDType:
    name: str

    def __str__(self) -> str:
        return f"{self.name}.dtype"


@dataclass(frozen=True)
class Cast:
    operand: Expression
    dtype: DType | TensorDType
    overflow: CastOverflow
    integer_overflow: CastOverflow | None = None

    def __str__(self) -> str:
        dtype = (
            str(self.dtype)
            if isinstance(self.dtype, TensorDType)
            else repr(self.dtype.value)
        )
        policy = (
            f"integer_overflow={self.integer_overflow!r}"
            if self.integer_overflow is not None
            else f"overflow={self.overflow!r}"
        )
        return f"cast({self.operand}, dtype={dtype}, {policy})"


@dataclass(frozen=True)
class Sum:
    index: str
    upper: Constant | Name
    term: Expression

    def __str__(self) -> str:
        return f"sum {self.index} in 0..{self.upper} {{ {self.term} }}"


@dataclass(frozen=True)
class Comparison:
    left: Expression
    op: str
    right: Expression

    def __str__(self) -> str:
        return f"{self.left} {self.op} {self.right}"


@dataclass(frozen=True)
class Choice:
    condition: Expression
    when_true: Expression
    when_false: Expression

    def __str__(self) -> str:
        return f"({self.when_true} if {self.condition} else {self.when_false})"


class TileChoice(Choice):
    """An explicit tile selection, rendered in instruction syntax."""

    @property
    def text(self) -> str:
        return str(self)

    def __str__(self) -> str:
        return (
            f"if {self.condition} {{ {self.when_true} }} else {{ {self.when_false} }}"
        )


@dataclass(frozen=True)
class Call:
    name: str
    arguments: tuple[Expression, ...]

    def __str__(self) -> str:
        return f"{self.name}({', '.join(map(str, self.arguments))})"


@dataclass(frozen=True)
class Slice:
    start: Expression
    stop: Expression

    def __str__(self) -> str:
        return f"{self.start} : {self.stop}"


@dataclass(frozen=True)
class BankAccess:
    bank: str
    selector: Expression

    def __str__(self) -> str:
        return f"${self.bank}[{self.selector}]"


@dataclass(frozen=True)
class TileLiteral:
    rows: tuple[tuple[int, ...], ...]

    def __str__(self) -> str:
        return str([list(row) for row in self.rows])


Expression = (
    Constant
    | Name
    | Binary
    | Element
    | Cast
    | Sum
    | Comparison
    | Choice
    | Call
    | Slice
    | BankAccess
    | TileLiteral
)
