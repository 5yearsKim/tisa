"""Check Python schedules against their declared goals."""

from numbers import Integral

from .proof import prove
from .schedules.definition import ScheduleDefinition
from .schedules.evaluation import expand_schedule, place_tensors
from .simulation import Simulation, check_element
from .state_layout import get_state_fields


def check(schedule, *, shape=None):
    """Verify a schedule symbolically for a concrete shape."""
    return check_schedule(schedule, shape=shape)


def check_schedule(schedule, *, shape=None):
    """Prove schedule correctness for all initial states at the given shape.

    Returns True on proof, raises ValueError for a violation, and raises
    RuntimeError if Z3 cannot decide the verification condition.
    """
    shape, fields, placements = _prepare(schedule, shape)
    prove(schedule, shape, fields, placements)
    return True


def test_schedule(schedule, *, inputs, shape=None):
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
        matrix = _input_matrix(tensor, inputs[tensor.name], region.shape)
        original[tensor.name] = matrix
        for i, row in enumerate(matrix):
            start = region.base + i * region.shape[1]
            simulation.banks[region.bank][start:start + len(row)] = row

    for name, operands in expand_schedule(schedule, shape, fields, placements):
        try:
            simulation.execute(schedule.isa._instructions[name], operands)
        except ValueError as error:
            raise ValueError(f"{schedule.name}: {name}: {error}") from error

    output = goal.output.name
    region = placements[output]
    rows, cols = region.shape
    for i in range(rows):
        for j in range(cols):
            indices = {**shape, goal.row: i, goal.column: j}
            expected = goal.formula.evaluate(original, indices)
            address = region.base + i * cols + j
            actual = simulation.banks[region.bank][address]
            if (region.bank, address) not in simulation.written:
                actual = "unwritten"
            if actual != expected:
                raise ValueError(
                    f"{schedule.name} violates {goal.name} at {output}[{i},{j}]: "
                    f"expected {expected}, got {actual}"
                )
    return True


def _prepare(schedule, shape):
    if not isinstance(schedule, ScheduleDefinition) or not isinstance(schedule.isa.state, type):
        raise ValueError("expected a schedule with a Python state layout")
    fields = get_state_fields(schedule.isa.state)
    shape = {} if shape is None else dict(shape)
    return shape, fields, place_tensors(schedule, shape, fields)


def _input_matrix(tensor, matrix, shape):
    rows, cols = shape
    try:
        valid_shape = len(matrix) == rows and all(len(row) == cols for row in matrix)
    except TypeError:
        valid_shape = False
    if not valid_shape:
        raise ValueError(f"{tensor.name} must have shape {rows} x {cols}")
    result = []
    for i, row in enumerate(matrix):
        elements = []
        for j, value in enumerate(row):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{tensor.name}[{i},{j}] must be an integer")
            elements.append(check_element(int(value), tensor.layout.dtype))
        result.append(elements)
    return result
