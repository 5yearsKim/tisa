"""Commands used to describe instruction effects."""

from pathlib import Path

from ..expressions import Grid, Location, Predicate, TileChoice, format_index, format_tile_expression
from ..state_layout import get_state_fields
from ..syntax import validate_identifier
from .capture import _get_active_instruction


class StateViewer:
    __slots__ = ("__isa",)

    def __init__(self, isa):
        self.__isa = isa

    def __getattr__(self, name):
        state = self.__isa.state
        if isinstance(state, Path):
            try:
                validate_identifier(name)
            except ValueError as error:
                raise AttributeError(str(error)) from error
        elif state is None or name not in get_state_fields(state):
            raise AttributeError(f"undeclared state field {name}")
        return _StateField(self.__isa, name)


def get_state():
    """Access the active instruction's symbolic state fields."""
    return StateViewer(_get_active_instruction().isa)


class _StateField:
    # Indexing constructs a location, so Python sequence iteration cannot terminate.
    __iter__ = None

    def __init__(self, isa, name):
        self.isa = isa
        self.name = name

    def _format_location(self, key, prime=""):
        if _get_active_instruction().isa is not self.isa:
            raise ValueError(f"state field {self.name} belongs to a different ISA")
        if isinstance(key, slice):
            if key.step is not None:
                raise ValueError("TISA slices do not accept a step")
            selection = f"{format_index(key.start)} : {format_index(key.stop)}"
        elif isinstance(key, Grid):
            selection = key.text
        else:
            selection = format_index(key)
        return f"${self.name}{prime}[{selection}]"

    def __getitem__(self, key):
        return Location(self._format_location(key))

    @property
    def next(self):
        return _NextStateField(self)


class _NextStateField:
    def __init__(self, state_field):
        self.state_field = state_field

    def __setitem__(self, key, value):
        target = self.state_field._format_location(key, "'")
        expression = value if isinstance(value, TileChoice) else format_tile_expression(value)
        _get_active_instruction().equations.append((target, expression))


def requires(*conditions):
    if not conditions or not all(isinstance(c, Predicate) for c in conditions):
        raise TypeError("requires expects symbolic comparisons")
    _get_active_instruction().predicates.extend(c.text for c in conditions)


def _declare_footprint(kind, locations):
    definition = _get_active_instruction()
    if getattr(definition, kind) is not None:
        raise ValueError(f"duplicate {kind} declaration")
    if not all(isinstance(loc, Location) for loc in locations):
        raise TypeError(f"{kind} expects bank locations")
    setattr(definition, kind, [loc.text for loc in locations])


def reads(*locations):
    _declare_footprint("reads", locations)


def writes(*locations):
    _declare_footprint("writes", locations)


def writes_within(*locations):
    if not locations:
        raise ValueError("writes_within requires a state region")
    _declare_footprint("writes", locations)
    _get_active_instruction().writes_within = True
