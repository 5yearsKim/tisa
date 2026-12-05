"""Commands used to describe instruction effects."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..expressions import (
    Grid,
    Index,
    Location,
    Predicate,
    Tile,
    TileChoice,
    index_node,
    tile_node,
)
from ..nodes import BankAccess, Slice
from .control import active_instruction
from .definition import GuardedWrite

if TYPE_CHECKING:
    from ..isa import ISA


class StateViewer:
    __slots__ = ("__isa",)

    def __init__(self, isa: ISA) -> None:
        self.__isa = isa

    def __getattr__(self, name: str) -> _StateField:
        state = self.__isa.state
        if state is None or name not in state.__tisa_fields__:
            raise AttributeError(f"undeclared state field {name}")
        return _StateField(self.__isa, name)


def get_state() -> StateViewer:
    """Access the active instruction's symbolic state fields."""
    return StateViewer(active_instruction().isa)


class _StateField:
    # Indexing constructs a location, so Python sequence iteration cannot terminate.
    __iter__ = None

    def __init__(self, isa: ISA, name: str) -> None:
        self.isa = isa
        self.name = name

    def _location(self, key: Grid | Index | int | slice) -> BankAccess:
        if active_instruction().isa is not self.isa:
            raise ValueError(f"state field {self.name} belongs to a different ISA")
        if isinstance(key, slice):
            if key.step is not None:
                raise ValueError("TISA slices do not accept a step")
            selection = Slice(index_node(key.start), index_node(key.stop))
        elif isinstance(key, Grid):
            selection = key.node
        else:
            selection = index_node(key)
        return BankAccess(self.name, selection)

    def __getitem__(self, key: Grid | Index | int | slice) -> Location:
        return Location(self._location(key))

    @property
    def next(self) -> _NextStateField:
        return _NextStateField(self)


class _NextStateField:
    def __init__(self, state_field: _StateField) -> None:
        self.state_field = state_field

    def __setitem__(
        self, key: Grid | Index | int | slice, value: Tile | TileChoice | GuardedWrite
    ) -> None:
        target = self.state_field._location(key)
        expression = (
            value if isinstance(value, (TileChoice, GuardedWrite)) else tile_node(value)
        )
        active_instruction().equations.append((target, expression))


def write_if(condition: Predicate, value: Tile | TileChoice) -> GuardedWrite:
    """Guard a .next assignment with a concrete instruction predicate."""
    if not isinstance(condition, Predicate):
        raise TypeError("write_if expects a symbolic comparison")
    expression = value if isinstance(value, TileChoice) else tile_node(value)
    return GuardedWrite(condition.node, expression)


def requires(*conditions: Predicate) -> None:
    if not conditions or not all(isinstance(c, Predicate) for c in conditions):
        raise TypeError("requires expects symbolic comparisons")
    active_instruction().predicates.extend(c.node for c in conditions)


def writes_within(*locations: Location) -> None:
    """Optionally bound all writes by the union of the given regions."""
    definition = active_instruction()
    if definition.write_bounds:
        raise ValueError("duplicate writes_within declaration")
    if not locations:
        raise ValueError("writes_within requires a state region")
    if not all(isinstance(loc, Location) for loc in locations):
        raise TypeError("writes_within expects bank locations")
    definition.write_bounds = [loc.node for loc in locations]
