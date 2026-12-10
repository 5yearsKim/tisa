"""Expression nodes for contracts, instructions, and schedules."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from .dtype import DType

CastOverflow = Literal["wrap", "saturate", "round", "auto"]


def element_name(name: str, coordinates: Iterable[object]) -> str:
    indices = ",".join(map(str, coordinates)) or "()"
    return f"{name}[{indices}]"


# Integer literal like the 2 in range(0, M, 2).
@dataclass(frozen=True)
class Constant:
    value: int

    def __str__(self) -> str:
        return str(self.value)


# Reference to a loop variable such as k.
@dataclass(frozen=True)
class Name:
    name: str

    def __str__(self) -> str:
        return self.name


# Tensor element A[i, k] in a contract.
@dataclass(frozen=True)
class Element:
    name: str
    indices: tuple[Expression, ...]

    def __str__(self) -> str:
        return element_name(self.name, self.indices)


# Two operands joined by an operator, as in m * K.
@dataclass(frozen=True)
class Binary:
    left: Expression
    op: str
    right: Expression

    def __str__(self) -> str:
        return f"({self.left} {self.op} {self.right})"


# The referenced result type C.dtype in a contract.
@dataclass(frozen=True)
class TensorDType:
    name: str

    def __str__(self) -> str:
        return f"{self.name}.dtype"


# Conversion such as tisa.cast(dot, dtype=C.dtype).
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


# Reduction such as sum(A[i, k] * B[k, j] for k in range(K)).
@dataclass(frozen=True)
class Sum:
    index: str
    upper: Constant | Name
    term: Expression

    def __str__(self) -> str:
        return f"sum {self.index} in 0..{self.upper} {{ {self.term} }}"


# Predicate dst < 2 in tisa.requires(dst < 2).
@dataclass(frozen=True)
class Comparison:
    left: Expression
    op: str
    right: Expression

    def __str__(self) -> str:
        return f"{self.left} {self.op} {self.right}"


# Conditional value 0 if rows == 1 else stride.
@dataclass(frozen=True)
class Choice:
    condition: Expression
    when_true: Expression
    when_false: Expression

    def __str__(self) -> str:
        return f"({self.when_true} if {self.condition} else {self.when_false})"


# Tile selected by tisa.select_tile(condition, a, b).
class TileChoice(Choice):
    """An explicit tile selection, rendered in instruction syntax."""

    @property
    def text(self) -> str:
        return str(self)

    def __str__(self) -> str:
        return (
            f"if {self.condition} {{ {self.when_true} }} else {{ {self.when_false} }}"
        )


# Built-in call such as tisa.base(A).
@dataclass(frozen=True)
class Call:
    name: str
    arguments: tuple[Expression, ...]

    def __str__(self) -> str:
        return f"{self.name}({', '.join(map(str, self.arguments))})"


# Bounds start:stop in s.buf[start:stop].
@dataclass(frozen=True)
class Slice:
    start: Expression
    stop: Expression

    def __str__(self) -> str:
        return f"{self.start} : {self.stop}"


# State bank access such as s.spad[a].
@dataclass(frozen=True)
class BankAccess:
    bank: str
    selector: Expression

    def __str__(self) -> str:
        return f"${self.bank}[{self.selector}]"


# Fixed tile from tisa.tile_literal((0, 0), (0, 0)).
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
