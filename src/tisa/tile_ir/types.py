"""Symbolic bank locations and location-qualified annotations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..dtype import NumericFamily
from ..states.definition import StateFieldType

if TYPE_CHECKING:
    from ..isa import ISA


@dataclass(frozen=True)
class Bank:
    isa: ISA = field(repr=False)
    name: str

    @property
    def layout(self) -> StateFieldType:
        return self.isa.state.__tisa_fields__[self.name]

    def __or__(self, other: Bank | BankSet) -> BankSet:
        return BankSet(frozenset((self,))) | other

    def __rmatmul__(self, layout: StateFieldType) -> LocatedType:
        return BankSet(frozenset((self,))).__rmatmul__(layout)


@dataclass(frozen=True)
class BankSet:
    banks: frozenset[Bank]

    def __or__(self, other: Bank | BankSet) -> BankSet:
        if isinstance(other, Bank):
            return BankSet(self.banks | {other})
        if isinstance(other, BankSet):
            return BankSet(self.banks | other.banks)
        return NotImplemented

    def __rmatmul__(self, layout: StateFieldType) -> LocatedType:
        if not isinstance(layout, StateFieldType) or layout.shape is None:
            return NotImplemented
        if any(
            not layout.dtype.accepts(bank.layout.dtype)
            if isinstance(layout.dtype, NumericFamily)
            else bank.layout.dtype != layout.dtype
            for bank in self.banks
        ):
            raise ValueError("tensor dtype must match its state banks")
        return LocatedType(layout, self.banks)


@dataclass(frozen=True)
class LocatedType:
    layout: StateFieldType
    banks: frozenset[Bank]

    def argument_bank(self, isa: ISA | None) -> str:
        if len(self.banks) != 1:
            raise ValueError("a tensor argument requires exactly one state bank")
        (bank,) = self.banks
        if bank.isa is not isa:
            raise ValueError("tensor placement requires a bank on the owning ISA")
        if len(bank.layout.shape or ()) != 1:
            raise ValueError("tensor placement requires a flat bank")
        return bank.name


class Locations:
    """Read-only namespace of the banks declared by an ISA."""

    def __init__(self, isa: ISA, fields: Mapping[str, StateFieldType]) -> None:
        self.banks = {name: Bank(isa, name) for name in fields}

    def __getattr__(self, name: str) -> Bank:
        try:
            return self.banks[name]
        except KeyError:
            raise AttributeError(f"unknown state bank {name!r}") from None
