"""Execute instructions over symbolic bank values and report Z3 counterexamples."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import z3
from z3.z3util import get_vars

from ..contracts.evaluation import BoundsRequirement, ContractCheck
from ..dtype import FloatingType
from ..evaluation import ConditionValue, ScalarValue
from ..instructions.definition import InstructionDefinition
from ..instructions.simulator import Simulator
from ..schedules.evaluation import NestedTensor, Operand
from ..states.definition import StateFieldType


class VerificationInconclusive(RuntimeError):
    """Verification could not establish or refute the contract."""


class SymbolicExecutor:
    """Configure a simulator and solver for a single proof."""

    def __init__(self, fields: Mapping[str, StateFieldType]) -> None:
        if any(isinstance(field.dtype, FloatingType) for field in fields.values()):
            raise VerificationInconclusive(
                "symbolic verification of floating-point state is unavailable"
            )
        self.context = z3.Context()
        self._solver = z3.Solver(ctx=self.context)
        self._solver.set(timeout=5_000)
        self.simulator = Simulator(fields)
        self.initial = {}
        for bank, field in fields.items():
            values = [
                z3.Int(f"{bank}[{i}]", ctx=self.context)
                for i in range(len(self.simulator.banks[bank]))
            ]
            self.initial[bank] = values
            self.simulator.banks[bank] = values.copy()
            minimum, maximum = field.dtype.bounds
            for value in values:
                self._solver.add(minimum <= value, value <= maximum)

    def execute(
        self, definition: InstructionDefinition, operands: Iterable[Operand]
    ) -> None:
        effects = self.simulator.evaluate(definition, operands)
        for condition, message in effects.requirements:
            self.require(condition, message)
        if effects.error is not None:
            raise effects.error
        clobbers = {
            address: self._clobber_value(address[0]) for address in effects.clobbers
        }
        self.simulator.commit(effects.writes | clobbers)

    def _clobber_value(self, bank: str) -> ScalarValue:
        value = z3.FreshInt(f"clobbered_{bank}", ctx=self.context)
        minimum, maximum = self.simulator.fields[bank].dtype.bounds
        self._solver.add(minimum <= value, value <= maximum)
        return value

    def _counterexample(self, violation: z3.BoolRef) -> z3.ModelRef | None:
        violation = z3.simplify(violation)
        if z3.is_false(violation):
            return None
        status = self._solver.check(violation)
        if status == z3.unknown:
            raise VerificationInconclusive(
                f"verification inconclusive: {self._solver.reason_unknown()}"
            )
        return self._solver.model() if status == z3.sat else None

    def assume(self, condition: ConditionValue) -> None:
        """Restrict the initial states considered by this proof."""
        self._solver.add(condition)

    def require(self, condition: ConditionValue, message: str) -> None:
        violation = self.negate(condition)
        model = self._counterexample(violation)
        if model is not None:
            raise ValueError(
                f"{message}; counterexample: {_initial_values(model, violation)}"
            )

    def check_bounds(self, bounds: Iterable[BoundsRequirement]) -> None:
        """Prove the bounds required by an evaluated contract expression."""
        for condition, message in bounds:
            self.require(condition, message)

    def negate(self, condition: ConditionValue) -> z3.BoolRef:
        if isinstance(condition, bool):
            return z3.BoolVal(not condition, ctx=self.context)
        return z3.Not(condition)

    def compare(
        self,
        checks: Sequence[ContractCheck],
        inputs: Mapping[str, NestedTensor[ScalarValue]],
    ) -> None:
        if not checks:
            return
        violations = [
            (location, wanted, got, z3.simplify(self.negate(wanted == got)))
            for location, wanted, got in checks
        ]
        model = self._counterexample(z3.Or(*(diff for _, _, _, diff in violations)))
        if model is None:
            return
        for location, wanted, got, diff in violations:
            if z3.is_true(model.eval(diff, model_completion=True)):
                tensors = {name: _eval(model, value) for name, value in inputs.items()}
                relevant = _initial_values(model, diff)
                raise ValueError(
                    f"counterexample at {location}: expected {_eval(model, wanted)}, "
                    f"got {_eval(model, got)}; inputs={tensors}; initial state={relevant}"
                )
        raise VerificationInconclusive(
            "verification inconclusive: could not display the counterexample"
        )


def _initial_values(
    model: z3.ModelRef, expression: z3.ExprRef
) -> dict[str, int | bool]:
    return {str(value): _eval(model, value) for value in get_vars(expression)}


def _eval(
    model: z3.ModelRef, value: NestedTensor[ScalarValue | ConditionValue]
) -> NestedTensor[int | bool]:
    if type(value) in (bool, int):
        return value
    if isinstance(value, list):
        return [_eval(model, item) for item in value]
    result = model.eval(value, model_completion=True)
    return z3.is_true(result) if z3.is_bool(result) else result.as_long()
