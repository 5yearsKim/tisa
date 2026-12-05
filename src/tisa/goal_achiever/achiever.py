"""Select a proven schedule for a concrete workload."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Mapping

from ..goals.definition import GoalDefinition
from ..schedules.definition import ScheduleDefinition
from ..schedules.evaluation import ScheduleNotApplicable, validate_goal_shape
from ..verifier import ScheduleVerifier, VerificationInconclusive

if TYPE_CHECKING:
    from ..hardwares.cost import CostEstimate, Target


@dataclass(frozen=True)
class CandidateResult:
    schedule: ScheduleDefinition
    status: Literal[
        "eligible", "inapplicable", "invalid", "inconclusive", "unpriced", "over_budget"
    ]
    reason: str | None = None
    estimate: "CostEstimate | None" = None


@dataclass(frozen=True)
class SelectionResult:
    shape: Mapping[str, int]
    winner: CandidateResult | None
    candidates: tuple[CandidateResult, ...]


class GoalAchiever:
    """Choose a verified schedule for a goal on a concrete target."""

    @staticmethod
    def achieve(
        target: Target,
        goal: GoalDefinition,
        candidates: Iterable[ScheduleDefinition],
        *,
        shape: Mapping[str, int] | None = None,
        max_cycles: int | None = None,
    ) -> SelectionResult:
        shape = MappingProxyType({} if shape is None else dict(shape))
        validate_goal_shape(goal, shape)
        if max_cycles is not None and (type(max_cycles) is not int or max_cycles < 0):
            raise ValueError("max_cycles must be a nonnegative integer")

        results = tuple(
            _evaluate(target, schedule, shape, max_cycles) for schedule in candidates
        )
        winner = min(
            (result for result in results if result.status == "eligible"),
            key=lambda result: (result.estimate.cycles, result.schedule.name),
            default=None,
        )
        return SelectionResult(shape, winner, results)


def _evaluate(
    target: Target,
    schedule: ScheduleDefinition,
    shape: Mapping[str, int],
    max_cycles: int | None,
) -> CandidateResult:
    try:
        ScheduleVerifier().verify(schedule, shape=shape)
    except ScheduleNotApplicable as error:
        return CandidateResult(schedule, "inapplicable", str(error))
    except VerificationInconclusive as error:
        return CandidateResult(schedule, "inconclusive", str(error))
    except ValueError as error:
        return CandidateResult(schedule, "invalid", str(error))

    try:
        estimate = target.build(schedule, shape=shape)
    except ValueError as error:
        return CandidateResult(schedule, "unpriced", str(error))
    if max_cycles is not None and estimate.cycles > max_cycles:
        reason = f"estimated {estimate.cycles} cycles exceeds limit {max_cycles}"
        return CandidateResult(schedule, "over_budget", reason, estimate)
    return CandidateResult(schedule, "eligible", estimate=estimate)
