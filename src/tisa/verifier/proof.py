"""Prove that a schedule satisfies its goal and preserves protected bank state."""

from collections.abc import Mapping
from math import prod

from ..dtype import FloatingType
from ..goals.definition import GoalShapeNotApplicable
from ..goals.evaluation import read_outputs
from ..schedules.definition import ScheduleDefinition
from ..schedules.evaluation import (
    PlacedTensor,
    ScheduleNotApplicable,
    TileSlot,
    place_tensors,
)
from .matmul import MatmulProof
from .pointwise import PointwiseProof
from .shape_domain import ShapeDomain
from .shape_proof import ShapeProofFailure
from .symbolic_executor import SymbolicExecutor, VerificationInconclusive


def prove(
    schedule: ScheduleDefinition,
    shape: Mapping[str, int],
    *,
    placements: Mapping[str, PlacedTensor] | None = None,
) -> None:
    fields = schedule.isa.state_fields
    if placements is None:
        placements = place_tensors(schedule, shape)
    execution = SymbolicExecutor(fields)
    simulator = execution.simulator
    goal = schedule.goal
    inputs = {}
    for tensor in goal.inputs:
        region = placements[tensor.name]
        inputs[tensor.name] = region.read(execution.initial[region.bank])

    for result in goal.evaluate_preconditions(inputs, shape):
        execution.check_bounds(result.bounds)
        _, holds = result.value
        execution.assume(holds)
    allowed_writes = set()

    def allow_overwrite(location: str | TileSlot) -> None:
        if isinstance(location, TileSlot):
            size = prod(fields[location.bank].shape[-2:])
            start = location.index * size
            allowed_writes.update(
                (location.bank, i) for i in range(start, start + size)
            )
        else:
            if location not in fields:
                raise ValueError(f"unknown overwrite bank {location!r}")
            allowed_writes.update(
                (location, i) for i in range(len(execution.initial[location]))
            )

    steps = schedule.expand(shape, placements, on_overwrite=allow_overwrite)
    for step, (name, operands) in enumerate(steps, 1):
        try:
            execution.execute(schedule.isa._instructions[name], operands)
        except ValueError as error:
            raise ValueError(f"instruction {step} ({name}): {error}") from error
        except RuntimeError as error:
            raise VerificationInconclusive(
                f"instruction {step} ({name}): {error}"
            ) from error

    outputs, output_addresses = read_outputs(simulator, goal, placements)
    allowed_writes.update(output_addresses)
    checks = []
    for result in goal.evaluate_postconditions({**inputs, **outputs}, shape):
        execution.check_bounds(result.bounds)
        checks.append(result.value)

    for bank, index in sorted(simulator.written - allowed_writes):
        checks.append(
            (
                f"${bank}[{index}]",
                execution.initial[bank][index],
                simulator.banks[bank][index],
            )
        )
    execution.compare(checks, inputs)


def prove_all_shapes(
    schedule: ScheduleDefinition,
    max_shapes: int | None,
) -> None:
    if any(
        isinstance(field.dtype, FloatingType)
        for field in schedule.isa.state_fields.values()
    ):
        raise VerificationInconclusive(
            "symbolic verification of floating-point state is unavailable"
        )
    domain = ShapeDomain(schedule)
    witness = None
    reasons = []
    for backend in (PointwiseProof, MatmulProof):
        try:
            backend(domain).prove()
            return
        except ShapeProofFailure as error:
            witness = error.shape
            reasons.append("symbolic proof obligations need concrete verification")
        except VerificationInconclusive as error:
            reasons.append(str(error))

    checked = 0

    def check(shape: dict[str, int]) -> None:
        nonlocal checked
        try:
            placements = place_tensors(schedule, shape)
        except (GoalShapeNotApplicable, ScheduleNotApplicable):
            return
        except (ArithmeticError, ValueError) as error:
            raise ValueError(f"shape={shape}: {error}") from error
        if max_shapes is not None and checked >= max_shapes:
            raise VerificationInconclusive(
                f"concrete shape limit ({max_shapes}) reached: {', '.join(reasons)}"
            )
        try:
            prove(schedule, shape, placements=placements)
        except ValueError as error:
            raise ValueError(f"shape={shape}: {error}") from error
        except RuntimeError as error:
            raise VerificationInconclusive(f"shape={shape}: {error}") from error
        checked += 1

    if witness is not None:
        check(witness)
    for shape in domain.shapes():
        if shape != witness:
            check(shape)
    if checked == 0:
        raise ValueError(f"schedule {schedule.name!r} has no admissible shapes")
