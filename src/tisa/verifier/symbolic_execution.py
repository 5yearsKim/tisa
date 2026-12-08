"""Execute instructions over symbolic bank values and report Z3 counterexamples."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import z3
from z3.z3util import get_vars

from ..dtype import FloatingType, IntegerType
from ..evaluation import ConditionValue, ScalarValue
from ..goals.evaluation import GoalCheck
from ..instructions.simulation import Simulation
from ..schedules.evaluation import NestedTensor
from ..states.access import Address
from ..states.definition import StateFieldType


class VerificationInconclusive(RuntimeError):
    """Verification could not establish or refute the contract."""


def _without_inner_modulo(value: z3.ArithRef, modulus: int) -> z3.ArithRef:
    """Return a congruent expression for use inside an outer wrap."""
    kind = value.decl().kind()
    if kind == z3.Z3_OP_MOD:
        inner_modulus = value.arg(1)
        if z3.is_int_value(inner_modulus) and inner_modulus.as_long() == modulus:
            return _without_inner_modulo(value.arg(0), modulus)
    if kind in (z3.Z3_OP_ADD, z3.Z3_OP_SUB, z3.Z3_OP_MUL, z3.Z3_OP_UMINUS):
        return value.decl()(
            *(_without_inner_modulo(arg, modulus) for arg in value.children())
        )
    return value


class SymbolicExecution(Simulation):
    """A fresh symbolic bank state and solver for a single proof."""

    merge_scalar = staticmethod(z3.If)

    def __init__(self, fields: Mapping[str, StateFieldType]) -> None:
        if any(isinstance(field.dtype, FloatingType) for field in fields.values()):
            raise VerificationInconclusive(
                "symbolic verification of floating-point state is unavailable"
            )
        super().__init__(fields)
        self.context = z3.Context()
        self._solver = z3.Solver(ctx=self.context)
        self._solver.set(timeout=5_000)
        self.initial = {}
        for bank, field in fields.items():
            values = [
                z3.Int(f"{bank}[{i}]", ctx=self.context)
                for i in range(len(self.banks[bank]))
            ]
            self.initial[bank] = values
            self.banks[bank] = values.copy()
            minimum, maximum = field.dtype.bounds
            for value in values:
                self._solver.add(minimum <= value, value <= maximum)

    def _clobber_value(self, bank: str) -> ScalarValue:
        value = z3.FreshInt(f"clobbered_{bank}", ctx=self.context)
        minimum, maximum = self.fields[bank].dtype.bounds
        self._solver.add(minimum <= value, value <= maximum)
        return value

    @staticmethod
    def _saturate(value: ScalarValue, minimum: int, maximum: int) -> ScalarValue:
        if type(value) is int:
            return Simulation._saturate(value, minimum, maximum)
        return z3.If(value < minimum, minimum, z3.If(value > maximum, maximum, value))

    @staticmethod
    def _wrap(value: ScalarValue, minimum: int, modulus: int) -> ScalarValue:
        if type(value) is int:
            return Simulation._wrap(value, minimum, modulus)
        # Modular arithmetic makes earlier wraps redundant inside +, - and *.
        value = _without_inner_modulo(value, modulus)
        return z3.simplify(
            Simulation._wrap(value, minimum, modulus), som=True, sort_sums=True
        )

    @staticmethod
    def select_value(index: z3.ArithRef, choices: Sequence[ScalarValue]) -> ScalarValue:
        value = choices[-1]
        for position in reversed(range(len(choices) - 1)):
            value = z3.If(index == position, choices[position], value)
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

    def require_range(
        self, value: ScalarValue, dtype: IntegerType, message: str
    ) -> None:
        minimum, maximum = dtype.bounds
        if type(value) is int:
            self.require(minimum <= value <= maximum, message)
        else:
            self.require(z3.And(minimum <= value, value <= maximum), message)

    def _check_write(
        self, value: ScalarValue, dtype: IntegerType, address: Address
    ) -> None:
        self.require_range(value, dtype, f"value outside {dtype} at {address}")

    def negate(self, condition: ConditionValue) -> z3.BoolRef:
        if isinstance(condition, bool):
            return z3.BoolVal(not condition, ctx=self.context)
        return z3.Not(condition)

    def compare(
        self,
        checks: Sequence[GoalCheck],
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
