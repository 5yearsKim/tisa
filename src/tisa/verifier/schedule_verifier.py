"""Check Python schedules against their declared goals."""

from collections.abc import Iterator, Mapping, Sequence
from numbers import Integral, Real

from ..dtype import FloatingType
from ..goals.definition import Tensor
from ..goals.evaluation import read_outputs
from ..instructions.simulator import Simulator, check_element
from ..nodes import element_name
from ..schedules.definition import ScheduleDefinition
from ..schedules.evaluation import (
    NestedTensor,
    PlacedTensor,
    place_tensors,
)
from .proof import prove, prove_all_shapes


class ScheduleVerifier:
    """Prove schedules over supported shapes or test them on concrete inputs."""

    def verify(
        self,
        schedule: ScheduleDefinition,
        *,
        shape: Mapping[str, int] | None = None,
        max_shapes: int | None = None,
    ) -> bool:
        """Prove correctness at the given shape or across all admissible shapes.

        With shape=None, try a symbolic proof before enumerating shapes when
        the goal has shape parameters. max_shapes caps that enumeration, and
        zero requires a symbolic proof in that case.

        Returns True on proof, raises ValueError for a violation, and raises
        VerificationInconclusive if the proof cannot be completed.
        """
        if max_shapes is not None and (type(max_shapes) is not int or max_shapes < 0):
            raise ValueError("max_shapes must be a nonnegative integer")
        if not isinstance(schedule, ScheduleDefinition) or not isinstance(
            schedule.isa.state, type
        ):
            raise ValueError("expected a schedule with a Python state layout")
        if shape is None and schedule.goal.dimensions:
            prove_all_shapes(schedule, max_shapes)
        else:
            prove(schedule, {} if shape is None else dict(shape))
        return True

    def test(
        self,
        schedule: ScheduleDefinition,
        *,
        inputs: Mapping[str, object],
        shape: Mapping[str, int] | None = None,
    ) -> bool:
        """Run one concrete input case with other bank elements initialized to one."""
        if not isinstance(schedule, ScheduleDefinition) or not isinstance(
            schedule.isa.state, type
        ):
            raise ValueError("expected a schedule with a Python state layout")
        shape = {} if shape is None else dict(shape)
        placements = place_tensors(schedule, shape)
        goal = schedule.goal
        simulator = Simulator(schedule.isa.state_fields)
        original = _load_inputs(simulator, goal.inputs, inputs, placements)
        for result in goal.evaluate_preconditions(original, shape):
            predicate, holds = result.value
            simulator.require(
                holds, f"inputs violate {goal.name} precondition {predicate}"
            )

        for name, operands in schedule.expand(shape, placements):
            try:
                simulator.execute(schedule.isa._instructions[name], operands)
            except ValueError as error:
                raise ValueError(f"{schedule.name}: {name}: {error}") from error

        outputs, _ = read_outputs(simulator, goal, placements)
        for result in goal.evaluate_postconditions({**original, **outputs}, shape):
            location, expected, actual = result.value
            if actual != expected:
                raise ValueError(
                    f"{schedule.name} violates {goal.name} at {location}: expected {expected}, got {actual}"
                )
        return True


def _load_inputs(
    simulator: Simulator,
    tensors: Sequence[Tensor],
    inputs: Mapping[str, object],
    placements: Mapping[str, PlacedTensor],
) -> dict[str, NestedTensor[int]]:
    """Load validated input tensors into banks and snapshot their entry values."""
    if set(inputs) != {tensor.name for tensor in tensors}:
        names = ", ".join(tensor.name for tensor in tensors)
        raise ValueError(f"inputs must provide exactly these tensors: {names}")

    original = {}
    for tensor in tensors:
        region = placements[tensor.name]
        elements = list(_input_elements(tensor, inputs[tensor.name], region.shape))
        bank = simulator.banks[region.bank]
        bank[region.base : region.base + len(elements)] = elements
        original[tensor.name] = region.read(bank)
    return original


def _input_elements(
    tensor: Tensor,
    value: object,
    shape: tuple[int, ...],
    coordinates: tuple[int, ...] = (),
) -> Iterator[int | float]:
    axis = len(coordinates)
    if axis == len(shape):
        if isinstance(tensor.layout.dtype, FloatingType):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(
                    f"{element_name(tensor.name, coordinates)} must be a real number"
                )
            yield check_element(float(value), tensor.layout.dtype)
            return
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
