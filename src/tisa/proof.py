"""Prove a concrete schedule shape against symbolic inputs and bank state."""

from math import prod

import z3
from z3.z3util import get_vars

from .expressions import signed_i32
from .schedules.evaluation import TileSlot, expand_schedule
from .simulation import Simulation, signed_limit


class VerificationInconclusive(RuntimeError):
    """Verification could not establish or refute the contract."""


def _without_inner_i32_modulo(value):
    """Return a congruent expression for use inside an outer i32 wrap."""
    kind = value.decl().kind()
    if kind == z3.Z3_OP_MOD:
        modulus = value.arg(1)
        if z3.is_int_value(modulus) and modulus.as_long() == 1 << 32:
            return _without_inner_i32_modulo(value.arg(0))
    if kind in (z3.Z3_OP_ADD, z3.Z3_OP_SUB, z3.Z3_OP_MUL, z3.Z3_OP_UMINUS):
        return value.decl()(*(_without_inner_i32_modulo(arg) for arg in value.children()))
    return value


class _SymbolicExecution(Simulation):
    def __init__(self, fields):
        super().__init__(fields)
        self.context = z3.Context()
        self.solver = z3.Solver(ctx=self.context)
        self.solver.set(timeout=5_000)
        self.initial = {}
        for bank, field in fields.items():
            values = [z3.Int(f"{bank}[{i}]", ctx=self.context)
                      for i in range(len(self.banks[bank]))]
            self.initial[bank] = values
            self.banks[bank] = values.copy()
            limit = signed_limit(field.dtype)
            for value in values:
                self.solver.add(-limit <= value, value < limit)

    @staticmethod
    def wrap(value):
        if type(value) is int:
            return signed_i32(value)
        # Modular arithmetic makes earlier wraps redundant inside +, - and *.
        value = _without_inner_i32_modulo(value)
        return z3.simplify(signed_i32(value), som=True, sort_sums=True)

    def _counterexample(self, violation):
        violation = z3.simplify(violation)
        if z3.is_false(violation):
            return None
        status = self.solver.check(violation)
        if status == z3.unknown:
            raise VerificationInconclusive(f"verification inconclusive: {self.solver.reason_unknown()}")
        return self.solver.model() if status == z3.sat else None

    def require(self, condition, message):
        violation = self.negate(condition)
        model = self._counterexample(violation)
        if model is not None:
            raise ValueError(f"{message}; counterexample: {_initial_values(model, violation)}")

    def require_range(self, value, dtype, message):
        limit = signed_limit(dtype)
        if type(value) is int:
            self.require(-limit <= value < limit, message)
        else:
            self.require(z3.And(-limit <= value, value < limit), message)

    def _check_write(self, value, dtype, address):
        self.require_range(value, dtype, f"value outside {dtype} at {address}")

    def negate(self, condition):
        if isinstance(condition, bool):
            return z3.BoolVal(not condition, ctx=self.context)
        return z3.Not(condition)

    def compare(self, checks, inputs):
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
                matrices = {
                    name: [[_eval(model, value) for value in row] for row in matrix]
                    for name, matrix in inputs.items()
                }
                relevant = _initial_values(model, diff)
                raise ValueError(
                    f"counterexample at {location}: expected {_eval(model, wanted)}, "
                    f"got {_eval(model, got)}; inputs={matrices}; initial state={relevant}"
                )
        raise VerificationInconclusive("verification inconclusive: could not display the counterexample")


def _initial_values(model, expression):
    return {str(value): _eval(model, value) for value in get_vars(expression)}


def _eval(model, value):
    return value if type(value) is int else model.eval(value, model_completion=True).as_long()


def prove(schedule, shape, fields, placements):
    execution = _SymbolicExecution(fields)
    goal = schedule.goal
    inputs = {}
    for tensor in goal.inputs:
        region = placements[tensor.name]
        rows, cols = region.shape
        bank = execution.initial[region.bank]
        inputs[tensor.name] = [
            bank[start:start + cols]
            for start in range(region.base, region.base + rows * cols, cols)
        ]

    clobbers = set()

    def allow_overwrite(location):
        if isinstance(location, TileSlot):
            size = prod(fields[location.bank].shape[-2:])
            start = location.index * size
            clobbers.update((location.bank, i) for i in range(start, start + size))
        else:
            if location not in fields:
                raise ValueError(f"unknown overwrite bank {location!r}")
            clobbers.update((location, i) for i in range(len(execution.initial[location])))

    steps = expand_schedule(schedule, shape, fields, placements, on_overwrite=allow_overwrite)
    for step, (name, operands) in enumerate(steps, 1):
        try:
            execution.execute(schedule.isa._instructions[name], operands)
        except ValueError as error:
            raise ValueError(f"instruction {step} ({name}): {error}") from error
        except RuntimeError as error:
            raise VerificationInconclusive(f"instruction {step} ({name}): {error}") from error

    output = placements[goal.output.name]
    rows, cols = output.shape
    checks = []
    for row in range(rows):
        for column in range(cols):
            indices = {**shape, goal.row: row, goal.column: column}
            index = output.base + row * cols + column
            value = goal.formula.evaluate(inputs, indices, execution.wrap)
            location = f"{goal.output.name}[{row},{column}]"
            dtype = goal.output.layout.dtype
            execution.require_range(value, dtype, f"goal output outside {dtype} at {location}")
            checks.append((location, value, execution.banks[output.bank][index]))
            clobbers.add((output.bank, index))

    for bank, index in sorted(execution.written - clobbers):
        checks.append((f"${bank}[{index}]", execution.initial[bank][index],
                       execution.banks[bank][index]))
    execution.compare(checks, inputs)
