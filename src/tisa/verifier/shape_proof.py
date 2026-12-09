"""Shared Z3 context and obligations for symbolic schedule proofs."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from math import prod

import z3

from ..evaluation import ConditionValue
from ..instructions.definition import InstructionDefinition
from ..schedules.definition import ScheduleDefinition
from ..states.definition import Dimension, StateFieldType
from .shape_domain import Index, ShapeDomain, index_condition
from .symbolic_execution import VerificationInconclusive


class ShapeProofFailure(Exception):
    """A shape where the proof's sufficient conditions failed."""

    def __init__(self, shape: dict[str, int]) -> None:
        self.shape = shape


@dataclass(frozen=True)
class TensorRegion:
    bank: str
    base: z3.ArithRef
    shape: tuple[Index, ...]

    def contains(self, index: Index) -> z3.BoolRef:
        return z3.And(self.base <= index, index < self.base + prod(self.shape))

    def address(self, coordinates: tuple[Index, ...]) -> Index:
        index = 0
        for size, coordinate in zip(self.shape, coordinates, strict=True):
            index = index * size + coordinate
        return self.base + index


class ShapeProof(ABC):
    def __init__(
        self,
        schedule: ScheduleDefinition,
        fields: Mapping[str, StateFieldType],
        domain: ShapeDomain,
    ) -> None:
        self.check_schedule(schedule)
        self.schedule = schedule
        self.fields = fields
        self.context = z3.Context()
        self.solver = z3.Solver(ctx=self.context)
        self.solver.set(timeout=5_000)
        self.true = z3.BoolVal(True, ctx=self.context)
        self.false = z3.BoolVal(False, ctx=self.context)
        self.dimensions = {
            name: z3.FreshInt(name, ctx=self.context) for name in domain.bounds
        }
        for name, symbol in self.dimensions.items():
            self.solver.add(1 <= symbol, symbol <= domain.bounds[name])

        ends: dict[str, z3.ArithRef] = {}
        tensors: dict[str, TensorRegion] = {}
        for bank, name, layout, capacity in domain.allocations:
            shape = tuple(
                self.dimensions[dim.name] if isinstance(dim, Dimension) else dim
                for dim in layout.shape
            )
            base = ends.get(bank, z3.IntVal(0, ctx=self.context))
            tensors[name] = TensorRegion(bank, base, shape)
            ends[bank] = base + prod(shape)
            self.solver.add(ends[bank] <= capacity)
        self.bases = {name: region.base for name, region in tensors.items()}
        self.inputs = {
            tensor.name: tensors[tensor.name] for tensor in schedule.goal.inputs
        }
        self.outputs = {
            tensor.name: tensors[tensor.name] for tensor in schedule.goal.outputs
        }
        for predicate in (*schedule.goal.requirements, *schedule.requirements):
            self.solver.add(index_condition(predicate, self.dimensions, {}))

    @staticmethod
    @abstractmethod
    def check_schedule(schedule: ScheduleDefinition) -> None:
        """Reject an incompatible goal or schedule before setting up Z3."""

    def query(self, condition: z3.BoolRef) -> z3.CheckSatResult:
        status = self.solver.check(condition)
        if status == z3.unknown:
            raise VerificationInconclusive(
                f"symbolic shape query was inconclusive: {self.solver.reason_unknown()}"
            )
        return status

    def require(self, condition: ConditionValue, when: z3.BoolRef) -> None:
        if isinstance(condition, bool) and condition:
            return
        failure = z3.simplify(z3.And(when, z3.Not(condition, ctx=self.context)))
        if not z3.is_false(failure) and self.query(failure) == z3.sat:
            model = self.solver.model()
            raise ShapeProofFailure(
                {
                    name: model.eval(value).as_long()
                    for name, value in self.dimensions.items()
                }
            )

    def require_operands(
        self,
        definition: InstructionDefinition,
        values: Mapping[str, Index],
        when: z3.BoolRef,
    ) -> None:
        for name, dtype in definition.operands.items():
            minimum, maximum = dtype.bounds
            value = values[name]
            self.require(z3.And(self.true, minimum <= value, value <= maximum), when)
        for predicate in definition.predicates:
            self.require(index_condition(predicate, values, {}), when)

    def require_shape(self) -> None:
        if self.query(self.true) == z3.unsat:
            raise ValueError(
                f"schedule {self.schedule.name!r} has no admissible shapes"
            )
