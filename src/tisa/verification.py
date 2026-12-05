"""Check Python schedules against their declared goals."""

from collections.abc import Iterator, Mapping
from math import prod
from numbers import Integral

from .goals.definition import Tensor
from .goals.evaluation import GoalEvaluation
from .nodes import element_name
from .proof import prove
from .schedules.definition import ScheduleDefinition
from .schedules.evaluation import PlacedTensor, expand_schedule, place_tensors
from .simulation import Simulation, check_element
from .state import StateFieldType


def check(
    schedule: ScheduleDefinition, *, shape: Mapping[str, int] | None = None
) -> bool:
    """Verify a schedule symbolically for a concrete shape."""
    return check_schedule(schedule, shape=shape)


def check_schedule(
    schedule: ScheduleDefinition, *, shape: Mapping[str, int] | None = None
) -> bool:
    """Prove schedule correctness for all initial states at the given shape.

    Returns True on proof, raises ValueError for a violation, and raises
    RuntimeError if Z3 cannot decide the verification condition.
    """
    shape, fields, placements = _prepare(schedule, shape)
    prove(schedule, shape, fields, placements)
    return True


def test_schedule(
    schedule: ScheduleDefinition,
    *,
    inputs: Mapping[str, object],
    shape: Mapping[str, int] | None = None,
) -> bool:
    """Run one concrete input case with other bank elements initialized to one."""
    shape, fields, placements = _prepare(schedule, shape)
    goal = schedule.goal
    if set(inputs) != {tensor.name for tensor in goal.inputs}:
        names = ", ".join(tensor.name for tensor in goal.inputs)
        raise ValueError(f"inputs must provide exactly these tensors: {names}")

    simulation = Simulation(fields)
    original = {}
    for tensor in goal.inputs:
        region = placements[tensor.name]
        values = list(_input_elements(tensor, inputs[tensor.name], region.shape))
        bank = simulation.banks[region.bank]
        bank[region.base : region.base + prod(region.shape)] = values
        original[tensor.name] = region.read(bank)

    values = GoalEvaluation(simulation, original)
    for predicate, holds in values.preconditions(goal, shape):
        simulation.require(
            holds, f"inputs violate {goal.name} precondition {predicate}"
        )

    for name, operands in expand_schedule(schedule, shape, fields, placements):
        try:
            simulation.execute(schedule.isa._instructions[name], operands)
        except ValueError as error:
            raise ValueError(f"{schedule.name}: {name}: {error}") from error

    values.read_outputs(goal, placements)
    for location, expected, actual in values.checks(goal, shape):
        if actual != expected:
            raise ValueError(
                f"{schedule.name} violates {goal.name} at {location}: expected {expected}, got {actual}"
            )
    return True


def _prepare(
    schedule: ScheduleDefinition, shape: Mapping[str, int] | None
) -> tuple[dict[str, int], Mapping[str, StateFieldType], dict[str, PlacedTensor]]:
    if not isinstance(schedule, ScheduleDefinition) or not isinstance(
        schedule.isa.state, type
    ):
        raise ValueError("expected a schedule with a Python state layout")
    fields = schedule.isa.state.__tisa_fields__
    shape = {} if shape is None else dict(shape)
    return shape, fields, place_tensors(schedule, shape, fields)


def _input_elements(
    tensor: Tensor,
    value: object,
    shape: tuple[int, ...],
    coordinates: tuple[int, ...] = (),
) -> Iterator[int]:
    axis = len(coordinates)
    if axis == len(shape):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(
                f"{element_name(tensor.name, coordinates)} must be an integer"
            )
        yield check_element(int(value), tensor.layout.dtype)
        return
    try:
        length = len(value)
    except TypeError:
        length = None
    if length != shape[axis]:
        raise ValueError(f"{tensor.name} must have shape {' x '.join(map(str, shape))}")
    for index, child in enumerate(value):
        yield from _input_elements(tensor, child, shape, (*coordinates, index))
