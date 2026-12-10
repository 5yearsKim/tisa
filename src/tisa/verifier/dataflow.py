"""Recover input origins and the products that reach an output store."""

from collections.abc import Iterable
from dataclasses import dataclass

import z3

from .events import Accumulate, Order, Write, before
from .shape_domain import Cell, ShapeDomain, TensorRegion


@dataclass(frozen=True)
class Origins:
    """A read's direct input and its possible latest scratch writes."""

    domain: ShapeDomain
    direct: Cell | None
    copies: tuple[tuple[Write, z3.BoolRef], ...]

    def from_input(self, region: TensorRegion, cell: Cell | None = None) -> z3.BoolRef:
        d = self.domain

        def matches(source: Cell) -> z3.BoolRef:
            return d.all(region.contains(source), cell is None or source.matches(cell))

        return d.any(
            self.direct is not None and matches(self.direct),
            *(
                write.exists(d.all(last, matches(write.value)))
                for write, last in self.copies
                if isinstance(write.value, Cell)
            ),
        )

    def zero(self) -> z3.BoolRef:
        return self.domain.any(
            *(
                write.exists(last)
                for write, last in self.copies
                if type(write.value) is int and write.value == 0
            )
        )


class Dataflow:
    def __init__(self, domain: ShapeDomain, writes: tuple[Write, ...]) -> None:
        self.domain = domain
        self.writes = writes

    def to_bank(self, bank: str) -> Iterable[Write]:
        return (write.fresh() for write in self.writes if write.target.bank == bank)

    def intervening(
        self,
        cell: Cell,
        start: Order,
        end: Order | None,
        *,
        include_updates: bool = True,
    ) -> z3.BoolRef:
        d = self.domain
        return d.any(
            *(
                write.exists(
                    d.all(
                        write.target.matches(cell),
                        before(d, start, write.order),
                        end is None or before(d, write.order, end),
                    )
                )
                for write in self.to_bank(cell.bank)
                if include_updates or not isinstance(write.value, Accumulate)
            )
        )

    def latest(
        self, cell: Cell, end: Order | None, *, include_updates: bool = True
    ) -> Iterable[tuple[Write, z3.BoolRef]]:
        d = self.domain
        for write in self.to_bank(cell.bank):
            if not include_updates and isinstance(write.value, Accumulate):
                continue
            yield (
                write,
                d.all(
                    write.target.matches(cell),
                    end is None or before(d, write.order, end),
                    d.negate(
                        self.intervening(
                            cell, write.order, end, include_updates=include_updates
                        )
                    ),
                ),
            )

    def origins(self, cell: Cell, end: Order) -> Origins:
        # Inputs are immutable throughout the symbolic fragment. A read in an
        # input region therefore cannot also match a scratch write.
        return Origins(self.domain, cell, tuple(self.latest(cell, end)))
