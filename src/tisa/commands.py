"""Public DSL commands and the definition kinds that accept them."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import Enum
from typing import TYPE_CHECKING, NoReturn, TypeVar

from .dtype import DType, FloatingType, NumericFamily, resolve_dtype
from .nodes import (
    BankAccess,
    Call,
    Cast,
    CastOverflow,
    Choice,
    Expression,
    TensorDType,
    TileChoice,
    TileLiteral,
)
from .states import Grid, Location, StateFieldType

if TYPE_CHECKING:
    from .contracts.definition import Tensor
    from .instructions.definition import GuardedWrite
    from .instructions.state_view import StateViewer, _StateField


class Part(Enum):
    CONTRACT = "contract"
    SCHEDULE = "schedule"
    INSTRUCTION = "instruction"


COMMAND_CONTEXTS: dict[str, frozenset[Part]] = {}
Command = TypeVar("Command", bound=Callable[..., object])


def valid_in(*parts: Part) -> Callable[[Command], Command]:
    """Record where the decorated command is valid and preserve its signature."""

    def register(command: Command) -> Command:
        COMMAND_CONTEXTS[command.__name__] = frozenset(parts)
        return command

    return register


@valid_in(Part.CONTRACT)
def ensure(*conditions: bool) -> NoReturn:
    raise RuntimeError("ensure is available inside contract definitions")


@valid_in(Part.CONTRACT)
def minimize(metric: str) -> NoReturn:
    raise RuntimeError("minimize is available inside contract definitions")


cycles = "cycles"


@valid_in(Part.SCHEDULE)
def place(*tensors: Tensor, in_bank: StateFieldType) -> NoReturn:
    raise RuntimeError("place is available inside @isa.schedule definitions")


@valid_in(Part.SCHEDULE)
def may_overwrite(*locations: Location | StateFieldType) -> NoReturn:
    raise RuntimeError("may_overwrite is available inside @isa.schedule definitions")


@valid_in(Part.SCHEDULE)
def named(iterable: range, label: str) -> NoReturn:
    """Label a range-based loop inside a schedule."""
    raise RuntimeError("named is available inside @isa.schedule definitions")


@valid_in(Part.SCHEDULE)
def base(tensor: Tensor) -> NoReturn:
    raise RuntimeError("base is available inside @isa.schedule definitions")


@valid_in(Part.SCHEDULE, Part.INSTRUCTION)
def get_state() -> StateViewer:
    """Access the active instruction's symbolic state fields."""
    from .instructions.control import active_instruction
    from .instructions.state_view import StateViewer

    return StateViewer(active_instruction().isa)


@valid_in(Part.INSTRUCTION)
def write_if(condition: Expression, value: Location | Expression) -> GuardedWrite:
    """Guard a .next assignment with a concrete instruction predicate."""
    from .instructions.definition import GuardedWrite
    from .instructions.validation import is_predicate, tile_node

    if not is_predicate(condition):
        raise TypeError("write_if expects a symbolic comparison")
    return GuardedWrite(condition, tile_node(value))


@valid_in(Part.CONTRACT, Part.SCHEDULE, Part.INSTRUCTION)
def requires(*conditions: Expression) -> None:
    from .instructions.control import active_instruction
    from .instructions.validation import is_predicate

    scope = active_instruction()
    if not conditions or not all(is_predicate(c, scope) for c in conditions):
        raise TypeError("requires expects symbolic comparisons")
    scope.predicates.extend(conditions)


@valid_in(Part.INSTRUCTION)
def clobbers(*banks: _StateField) -> None:
    """Mark private banks whose contents after this instruction are unspecified."""
    from .instructions.control import active_instruction
    from .instructions.state_view import _StateField

    definition = active_instruction()
    for bank in banks:
        if not isinstance(bank, _StateField) or bank.isa is not definition.isa:
            raise TypeError("clobbers expects state banks on this ISA")
        definition.clobbered_banks.add(bank.name)


@valid_in(Part.INSTRUCTION)
def writes_within(*locations: Location | BankAccess) -> None:
    """Optionally bound all writes by the union of the given regions."""
    from .instructions.control import active_instruction

    definition = active_instruction()
    if definition.write_bounds:
        raise ValueError("duplicate writes_within declaration")
    if not locations:
        raise ValueError("writes_within requires a state region")
    nodes = [loc.node if isinstance(loc, Location) else loc for loc in locations]
    if not all(isinstance(node, BankAccess) for node in nodes):
        raise TypeError("writes_within expects bank locations")
    definition.write_bounds = nodes


@valid_in(Part.INSTRUCTION)
def grid(
    offset: Expression | int,
    rows: Expression | int,
    columns: Expression | int,
    stride: Expression | int,
) -> Grid:
    """Select a rectangle using a byte offset and byte stride."""
    from .instructions.validation import index_node

    return Grid(Call("grid", tuple(map(index_node, (offset, rows, columns, stride)))))


@valid_in(Part.INSTRUCTION)
def select_tile(
    condition: Expression,
    when_true: Expression | Location,
    when_false: Expression | Location,
) -> TileChoice:
    """Choose a next-state tile expression using a configured predicate."""
    from .instructions.validation import is_predicate, tile_node

    if not is_predicate(condition):
        raise TypeError("select_tile expects a symbolic comparison")
    return TileChoice(condition, tile_node(when_true), tile_node(when_false))


@valid_in(Part.INSTRUCTION)
def matmul_int(a: Expression | Location, b: Expression | Location) -> Call:
    from .instructions.validation import tile_node

    return Call("matmul_int", (tile_node(a), tile_node(b)))


@valid_in(Part.INSTRUCTION)
def dot_int(a: Expression | Location, b: Expression | Location) -> Call:
    """Reduce the elementwise product of equally shaped tiles to a 1×1 tile."""
    from .instructions.validation import tile_node

    return Call("dot_int", (tile_node(a), tile_node(b)))


def resolve_cast_dtype(dtype: object, overflow: object) -> DType:
    try:
        concrete = resolve_dtype(dtype)
    except (ValueError, TypeError) as error:
        raise ValueError(f"unsupported cast dtype {dtype!r}") from error
    if isinstance(concrete, NumericFamily):
        raise ValueError("cast requires a concrete dtype or tensor.dtype")
    policies = (
        ("auto", "round")
        if isinstance(concrete, FloatingType)
        else ("auto", "wrap", "saturate")
    )
    if overflow not in policies:
        raise ValueError(f"unsupported cast overflow {overflow!r} for {concrete}")
    return concrete


def make_cast(
    operand: Expression,
    dtype: object,
    overflow: CastOverflow = "auto",
    integer_overflow: CastOverflow | None = None,
) -> Cast:
    """Resolve numeric conversion policies, retaining unresolved tensor dtypes."""
    if integer_overflow is not None:
        if integer_overflow not in ("wrap", "saturate"):
            raise ValueError("integer_overflow must be 'wrap' or 'saturate'")
        if overflow != "auto":
            raise ValueError("specify either overflow or integer_overflow")
    if overflow not in ("auto", "wrap", "saturate", "round"):
        raise ValueError(f"unsupported cast overflow {overflow!r}")
    if isinstance(dtype, TensorDType):
        return Cast(operand, dtype, overflow, integer_overflow)
    concrete = resolve_cast_dtype(dtype, overflow)
    if overflow == "auto":
        overflow = (
            "round"
            if isinstance(concrete, FloatingType)
            else (integer_overflow or "wrap")
        )
    return Cast(operand, concrete, overflow)


@valid_in(Part.CONTRACT, Part.INSTRUCTION)
def cast(
    value: Expression | Location,
    /,
    *,
    dtype: str | DType,
    overflow: CastOverflow = "auto",
    integer_overflow: CastOverflow | None = None,
) -> Cast:
    """Convert elements with integer overflow or floating-point rounding semantics."""
    from .instructions.validation import tile_node

    return make_cast(tile_node(value), dtype, overflow, integer_overflow)


@valid_in(Part.INSTRUCTION)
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
    from .instructions.validation import tile_node

    return Call(operation, (tile_node(value), scalar(rows), scalar(columns)))


@valid_in(Part.INSTRUCTION)
def pad_tile(
    value: Expression | Location, rows: Expression | int, columns: Expression | int
) -> Call:
    return _resize_tile("pad_tile", value, rows, columns)


@valid_in(Part.INSTRUCTION)
def crop_tile(
    value: Expression | Location, rows: Expression | int, columns: Expression | int
) -> Call:
    return _resize_tile("crop_tile", value, rows, columns)


@valid_in(Part.INSTRUCTION)
def read_scalar(location: Location | BankAccess | Choice) -> Expression:
    """Use an indexed scalar bank element as an instruction operand."""
    from .instructions.validation import index_node

    if isinstance(location, (BankAccess, Choice)):
        return index_node(location)
    if not isinstance(location, Location):
        raise TypeError("read_scalar expects an indexed state location")
    return index_node(location.node)


@valid_in(Part.INSTRUCTION)
def scalar(value: Expression | int) -> Call:
    """Use an integer expression as the value of a scalar state assignment."""
    from .instructions.validation import index_node

    return Call("scalar", (index_node(value),))
