"""Execute instructions over symbolic bank values and report Z3 counterexamples."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import z3
from z3.z3util import get_vars

from ..evaluation import ConditionValue, ScalarValue, signed_i32
from ..goals.evaluation import GoalCheck
from ..instructions.simulation import Simulation, signed_limit
from ..schedules.evaluation import NestedTensor
from ..states.access import Address
from ..states.definition import StateFieldType


class VerificationInconclusive(RuntimeError):
    """Verification could not establish or refute the contract."""


def _without_inner_i32_modulo(value: z3.ArithRef) -> z3.ArithRef:
    """Return a congruent expression for use inside an outer i32 wrap."""
    kind = value.decl().kind()
    if kind == z3.Z3_OP_MOD:
        modulus = value.arg(1)
        if z3.is_int_value(modulus) and modulus.as_long() == 1 << 32:
            return _without_inner_i32_modulo(value.arg(0))
    if kind in (z3.Z3_OP_ADD, z3.Z3_OP_SUB, z3.Z3_OP_MUL, z3.Z3_OP_UMINUS):
        return value.decl()(
            *(_without_inner_i32_modulo(arg) for arg in value.children())
        )
    return value


class SymbolicExecution(Simulation):
    """A fresh symbolic bank state and solver for a single proof."""

    merge_scalar = staticmethod(z3.If)

    def __init__(self, fields: Mapping[str, StateFieldType]) -> None:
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
            limit = signed_limit(field.dtype)
            for value in values:
                self._solver.add(-limit <= value, value < limit)

    def _clobber_value(self, bank: str) -> ScalarValue:
        value = z3.FreshInt(f"clobbered_{bank}", ctx=self.context)
        limit = signed_limit(self.fields[bank].dtype)
        self._solver.add(-limit <= value, value < limit)
        return value

    @staticmethod
    def saturate_i8(value: ScalarValue) -> ScalarValue:
        if type(value) is int:
            return Simulation.saturate_i8(value)
        return z3.If(value < -128, -128, z3.If(value > 127, 127, value))

    @staticmethod
    def wrap(value: ScalarValue) -> ScalarValue:
        if type(value) is int:
            return signed_i32(value)
        # Modular arithmetic makes earlier wraps redundant inside +, - and *.
        value = _without_inner_i32_modulo(value)
        return z3.simplify(signed_i32(value), som=True, sort_sums=True)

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

    def require_range(self, value: ScalarValue, dtype: str, message: str) -> None:
        limit = signed_limit(dtype)
        if type(value) is int:
            self.require(-limit <= value < limit, message)
        else:
            self.require(z3.And(-limit <= value, value < limit), message)

    def _check_write(self, value: ScalarValue, dtype: str, address: Address) -> None:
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
