"""Resolve tile views at the concrete shape used for schedule expansion."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import prod
from typing import TYPE_CHECKING

from ..evaluation import scalar
from ..nodes import Expression
from .types import Bank

if TYPE_CHECKING:
    from ..schedules.evaluation import PlacedTensor


@dataclass(frozen=True)
class TileName:
    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Slot:
    bank: Bank
    index: Expression

    def __str__(self) -> str:
        return f"{self.bank.name}[{self.index}]"


@dataclass(frozen=True)
class TileSlice:
    base: ViewExpression
    bounds: tuple[tuple[Expression | None, Expression | None], ...]

    def __str__(self) -> str:
        slices = ", ".join(
            f"{'' if start is None else start}:{'' if stop is None else stop}"
            for start, stop in self.bounds
        )
        return f"{self.base}[{slices}]"


ViewExpression = TileName | Slot | TileSlice


@dataclass(frozen=True)
class View:
    bank: Bank
    shape: tuple[int, ...]
    byte_strides: tuple[int, ...]
    byte_address: int
    slot_index: int | None = None
    slot_address: int | None = None
    whole_slot: bool = False

    @property
    def slot(self) -> int:
        if self.slot_index is None or self.byte_address != self.slot_address:
            raise ValueError("expected a tile view beginning at a slot boundary")
        return self.slot_index

    def with_shape(self, shape: tuple[int, ...]) -> View:
        if len(shape) != len(self.shape) or any(
            not 0 < size <= capacity
            for size, capacity in zip(shape, self.shape, strict=True)
        ):
            raise ValueError("tile shape exceeds its storage region")
        return replace(self, shape=shape, whole_slot=False)

    def slice(self, bounds: tuple[tuple[int | None, int | None], ...]) -> View:
        if len(bounds) > len(self.shape):
            raise ValueError("too many axes for tile view")
        shape = list(self.shape)
        address = self.byte_address
        for axis, (start, stop) in enumerate(bounds):
            extent = shape[axis]
            start = 0 if start is None else start
            stop = extent if stop is None else stop
            if not 0 <= start < stop <= extent:
                raise ValueError(
                    f"tile slice {start}:{stop} exceeds axis of size {extent}"
                )
            address += start * self.byte_strides[axis]
            shape[axis] = stop - start
        return replace(self, shape=tuple(shape), byte_address=address, whole_slot=False)


def strides(shape: tuple[int, ...], width: int) -> tuple[int, ...]:
    return tuple(prod(shape[axis + 1 :]) * width for axis in range(len(shape)))


def argument_view(bank: Bank, tensor: PlacedTensor) -> View:
    width = bank.layout.dtype.bytes
    return View(bank, tensor.shape, strides(tensor.shape, width), tensor.base * width)


def resolve_view(
    expression: ViewExpression, values: Mapping[str, object], bases: Mapping[str, int]
) -> View:
    if isinstance(expression, TileName):
        value = values.get(expression.name)
        if not isinstance(value, View):
            raise ValueError(f"expected a tile view for {expression.name!r}")
        return value
    if isinstance(expression, Slot):
        bank = expression.bank
        shape = bank.layout.shape or ()
        index = scalar(expression.index, values, bases)
        count = shape[0] if len(shape) == 3 else int(len(shape) == 2)
        if not 0 <= index < count:
            raise ValueError(f"invalid tile slot {bank.name}[{index}]")
        tile = shape[-2:]
        width = bank.layout.dtype.bytes
        base = index * prod(tile) * width
        return View(bank, tile, strides(tile, width), base, index, base, True)
    base = resolve_view(expression.base, values, bases)
    bounds = tuple(
        tuple(None if bound is None else scalar(bound, values, bases) for bound in axis)
        for axis in expression.bounds
    )
    return base.slice(bounds)
