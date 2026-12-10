"""Tensor placements and ordered schedule statements."""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..contracts.definition import ContractDefinition
from ..nodes import BankAccess, Binary, Call, Choice, Comparison, Constant, Name
from ..tile_ir.rules import Rule
from ..tile_ir.views import Slot, TileName, ViewExpression, argument_view

if TYPE_CHECKING:
    from ..isa import ISA
    from .evaluation import Operand, PlacedTensor, TileSlot


ScalarExpression = Constant | Name | Binary | Call | Choice


@dataclass(frozen=True)
class StateFieldReference:
    name: str


@dataclass(frozen=True)
class Placement:
    kind: str
    tensors: tuple[str, ...]
    bank: str


@dataclass(frozen=True)
class Local:
    name: str
    value: ScalarExpression | BankAccess


@dataclass(frozen=True)
class Invocation:
    name: str
    operands: tuple[ScalarExpression | Slot | TileName, ...]


@dataclass(frozen=True)
class Overwrite:
    locations: tuple[StateFieldReference | Name | Slot | TileName, ...]


@dataclass(frozen=True)
class Loop:
    index: str
    start: ScalarExpression
    stop: ScalarExpression
    step: ScalarExpression | None
    body: "tuple[Statement, ...]"
    label: str | None = None


@dataclass(frozen=True)
class UnrolledIterations:
    index: str
    start: ScalarExpression
    stop: ScalarExpression
    step: ScalarExpression
    factor: int
    body: "tuple[Statement, ...]"


@dataclass(frozen=True)
class Conditional:
    condition: Comparison
    when_true: "tuple[Statement, ...]"
    when_false: "tuple[Statement, ...]"


@dataclass(frozen=True)
class ViewBinding:
    name: str
    view: ViewExpression


@dataclass(frozen=True)
class TileRuleCall:
    rule: Rule
    operands: tuple[tuple[str, ViewExpression | ScalarExpression], ...]


@dataclass(frozen=True)
class TileCall:
    name: str
    alternatives: tuple[TileRuleCall, ...]
    result: str | None
    text: str
    location: str


Statement = (
    Local
    | Invocation
    | Overwrite
    | Loop
    | UnrolledIterations
    | Conditional
    | ViewBinding
    | TileCall
)


@dataclass(frozen=True)
class ScheduleDefinition:
    isa: "ISA"
    contract: ContractDefinition
    name: str
    placements: tuple[Placement, ...]
    body: tuple[Statement, ...]
    requirements: tuple[Comparison, ...] = ()
    tile_ir_only: bool = False

    def find_loop(self, region: str, *, index: str | None = None) -> Loop:
        """Find a region's outer loop or one uniquely named index inside it."""
        from .transforms import find_loop

        return find_loop(self, region, index)

    def split(
        self,
        *,
        region: str,
        factor: int,
        index: str | None = None,
        name: str | None = None,
    ) -> "ScheduleDefinition":
        """Group consecutive iterations while preserving their order and tail."""
        from .transforms import split

        return split(self, region, index, factor, name=name)

    def tile(
        self, *, region: str, factors: Mapping[str, int], name: str | None = None
    ) -> "ScheduleDefinition":
        """Split directly nested loops and group their tile loops outside."""
        from .transforms import tile

        return tile(self, region, factors, name=name)

    def unroll(
        self,
        *,
        region: str,
        factor: int,
        index: str | None = None,
        name: str | None = None,
    ) -> "ScheduleDefinition":
        """Materialize runs of up to factor iterations in a loop body."""
        from .transforms import unroll

        return unroll(self, region, index, factor, name=name)

    def reorder(
        self,
        *,
        region: str,
        order: Sequence[str],
        index: str | None = None,
        name: str | None = None,
    ) -> "ScheduleDefinition":
        """Create a candidate by permuting directly nested loops."""
        from .transforms import reorder

        return reorder(self, region, index, order, name=name)

    def replace(
        self,
        *,
        region: str,
        rewrite: Callable[[Loop], Iterable[Statement]],
        index: str | None = None,
        name: str | None = None,
    ) -> "ScheduleDefinition":
        """Create a candidate by applying a vendor rewrite to a loop."""
        from .transforms import replace_loop

        return replace_loop(self, region, index, rewrite, name=name)

    def expand(
        self,
        shape: Mapping[str, int],
        placements: Mapping[str, "PlacedTensor"],
        *,
        on_overwrite: Callable[["str | TileSlot"], None] | None = None,
    ) -> Iterator[tuple[str, tuple["Operand", ...]]]:
        """Yield instruction calls with concrete operands for this shape."""
        from .evaluation import Expansion

        bases = {name: placement.base for name, placement in placements.items()}
        expansion = Expansion(self, bases, on_overwrite)
        values = {
            name: argument_view(self.isa.locations.banks[placement.bank], placement)
            for name, placement in placements.items()
        }
        yield from expansion.expand(self.body, {**shape, **values})

    def export(
        self, path: str | Path, *, shape: Mapping[str, int], symbol: str | None = None
    ) -> None:
        """Write this schedule as C using its ISA's export configuration."""
        self.isa.c_exporter.write(self, path, shape=shape, symbol=symbol)
