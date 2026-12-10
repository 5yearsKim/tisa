"""Prove that a schedule satisfies its contract and preserves protected bank state."""

from collections.abc import Mapping
from math import prod

from ..contracts.evaluation import read_outputs
from ..schedules.definition import ScheduleDefinition
from ..schedules.evaluation import TileSlot, place_tensors
from .symbolic_executor import SymbolicExecutor, VerificationInconclusive


def prove(schedule: ScheduleDefinition, shape: Mapping[str, int]) -> None:
    fields = schedule.isa.state_fields
    placements = place_tensors(schedule, shape)
    execution = SymbolicExecutor(fields)
    simulator = execution.simulator
    contract = schedule.contract
    inputs = {}
    for tensor in contract.inputs:
        region = placements[tensor.name]
        inputs[tensor.name] = region.read(execution.initial[region.bank])

    for result in contract.evaluate_preconditions(inputs, shape):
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

    outputs, output_addresses = read_outputs(simulator, contract, placements)
    allowed_writes.update(output_addresses)
    checks = []
    for result in contract.evaluate_postconditions({**inputs, **outputs}, shape):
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
