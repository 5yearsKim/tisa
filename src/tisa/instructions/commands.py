"""Commands used to describe instruction effects."""

from ..expressions import Grid, Location, Predicate, TileChoice, index_node, tile_node
from ..nodes import BankAccess, Slice
from ..state_layout import get_state_fields
from .capture import _get_active_instruction


class StateViewer:
    __slots__ = ("__isa",)

    def __init__(self, isa):
        self.__isa = isa

    def __getattr__(self, name):
        state = self.__isa.state
        if state is None or name not in get_state_fields(state):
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

    def _location(self, key):
        if _get_active_instruction().isa is not self.isa:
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

    def __getitem__(self, key):
        return Location(self._location(key))

    @property
    def next(self):
        return _NextStateField(self)


class _NextStateField:
    def __init__(self, state_field):
        self.state_field = state_field

    def __setitem__(self, key, value):
        target = self.state_field._location(key)
        expression = value if isinstance(value, TileChoice) else tile_node(value)
        _get_active_instruction().equations.append((target, expression))


def requires(*conditions):
    if not conditions or not all(isinstance(c, Predicate) for c in conditions):
        raise TypeError("requires expects symbolic comparisons")
    _get_active_instruction().predicates.extend(c.node for c in conditions)


def _declare_footprint(kind, locations):
    definition = _get_active_instruction()
    if getattr(definition, kind) is not None:
        raise ValueError(f"duplicate {kind} declaration")
    if not all(isinstance(loc, Location) for loc in locations):
        raise TypeError(f"{kind} expects bank locations")
    setattr(definition, kind, [loc.node for loc in locations])


def reads(*locations):
    _declare_footprint("reads", locations)


def writes(*locations):
    _declare_footprint("writes", locations)


def writes_within(*locations):
    if not locations:
        raise ValueError("writes_within requires a state region")
    _declare_footprint("writes", locations)
    _get_active_instruction().writes_within = True
