"""Commands used to describe instruction effects."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..nodes import BankAccess, Call, Expression, Slice
from ..states.location import Grid, Location
from .control import active_instruction
from .definition import GuardedWrite
from .validation import (
    index_node,
    is_predicate,
    tile_node,
)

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

    def __getitem__(self, key: Grid | Expression | int | slice) -> BankAccess:
        scope = active_instruction()
        if scope.isa is not self.isa:
            raise ValueError(f"state field {self.name} belongs to a different ISA")
        if isinstance(key, slice):
            if key.step is not None:
                raise ValueError("TISA slices do not accept a step")
            selection = Slice(index_node(key.start, scope), index_node(key.stop, scope))
        elif isinstance(key, Grid):
            selection = Call(
                "grid", tuple(index_node(arg, scope) for arg in key.node.arguments)
            )
        else:
            selection = index_node(key, scope)
        return BankAccess(self.name, selection)

    @property
    def next(self) -> _NextStateField:
        return _NextStateField(self)


class _NextStateField:
    def __init__(self, state_field: _StateField) -> None:
        self.state_field = state_field

    def __setitem__(
        self,
        key: Grid | Expression | int | slice,
        value: Location | Expression | GuardedWrite,
    ) -> None:
        target = self.state_field[key]
        scope = active_instruction()
        if isinstance(value, GuardedWrite):
            if not is_predicate(value.condition, scope):
                raise TypeError("write_if expects a symbolic comparison")
            tile_node(value.value, scope)
            expression = value
        else:
            expression = tile_node(value, scope)
        scope.equations.append((target, expression))


def write_if(condition: Expression, value: Location | Expression) -> GuardedWrite:
    """Guard a .next assignment with a concrete instruction predicate."""
    if not is_predicate(condition):
        raise TypeError("write_if expects a symbolic comparison")
    return GuardedWrite(condition, tile_node(value))


def requires(*conditions: Expression) -> None:
    scope = active_instruction()
    if not conditions or not all(is_predicate(c, scope) for c in conditions):
        raise TypeError("requires expects symbolic comparisons")
    scope.predicates.extend(conditions)


def writes_within(*locations: Location | BankAccess) -> None:
    """Optionally bound all writes by the union of the given regions."""
    definition = active_instruction()
    if definition.write_bounds:
        raise ValueError("duplicate writes_within declaration")
    if not locations:
        raise ValueError("writes_within requires a state region")
    nodes = [loc.node if isinstance(loc, Location) else loc for loc in locations]
    if not all(isinstance(node, BankAccess) for node in nodes):
        raise TypeError("writes_within expects bank locations")
    definition.write_bounds = nodes
