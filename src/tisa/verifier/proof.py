"""Prove that a schedule satisfies its goal and preserves protected bank state."""

from collections.abc import Mapping
from math import prod

from ..goals.evaluation import GoalEvaluation
from ..schedules.definition import ScheduleDefinition
from ..schedules.evaluation import PlacedTensor, TileSlot, expand_schedule
from ..states.definition import StateFieldType
from .symbolic_execution import SymbolicExecution, VerificationInconclusive


def prove(
    schedule: ScheduleDefinition,
    shape: Mapping[str, int],
    fields: Mapping[str, StateFieldType],
    placements: Mapping[str, PlacedTensor],
) -> None:
    execution = SymbolicExecution(fields)
    goal = schedule.goal
    inputs = {}
    for tensor in goal.inputs:
        region = placements[tensor.name]
        inputs[tensor.name] = region.read(execution.initial[region.bank])

    values = GoalEvaluation(execution, inputs)
    for _, holds in values.preconditions(goal, shape):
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

    steps = expand_schedule(
        schedule, shape, fields, placements, on_overwrite=allow_overwrite
    )
    for step, (name, operands) in enumerate(steps, 1):
        try:
            execution.execute(schedule.isa._instructions[name], operands)
        except ValueError as error:
            raise ValueError(f"instruction {step} ({name}): {error}") from error
        except RuntimeError as error:
            raise VerificationInconclusive(
                f"instruction {step} ({name}): {error}"
            ) from error

    allowed_writes.update(values.read_outputs(goal, placements))
    checks = list(values.checks(goal, shape))

    for bank, index in sorted(execution.written - allowed_writes):
        checks.append(
            (
                f"${bank}[{index}]",
                execution.initial[bank][index],
                execution.banks[bank][index],
            )
        )
    execution.compare(checks, inputs)
