import unittest
from fractions import Fraction

import tisa
from examples.gemmini.goal import matmul as gemmini_matmul
from examples.gemmini.instructions import gemmini
from examples.gemmini.schedule import matmul_weight_stationary
from examples.sample.goal import matmul as sample_matmul
from tisa.goals.evaluation import GoalEvaluation, evaluate
from tisa.goals.library.matmul import K, M, N, matmul
from tisa.instructions.simulation import Simulation, check_element, round_float
from tisa.nodes import TensorDType
from tisa.verifier import VerificationInconclusive


(L,) = tisa.dims("L")


@tisa.portable_goal("test.numeric_copy")
def numeric_copy(X: tisa.Numeric[L], *, Y: tisa.Numeric[L]):
    for i in range(L):
        tisa.ensure(Y[i] == tisa.cast(X[i], dtype=Y.dtype))


@tisa.portable_goal("test.integer_copy")
def integer_copy(X: tisa.Integer[L], *, Y: tisa.Integer[L]):
    numeric_copy(X, Y=Y)


class GoalCompositionTest(unittest.TestCase):
    def test_numeric_families_cover_integer_and_float(self):
        for dtype in (*tisa.IntegerType, *tisa.FloatingType):
            self.assertTrue(tisa.Numeric.accepts(dtype))
        self.assertTrue(tisa.Integer.accepts(tisa.i8))
        self.assertFalse(tisa.Integer.accepts(tisa.f32))
        self.assertTrue(tisa.FloatingPoint.accepts(tisa.f64))
        self.assertFalse(tisa.FloatingPoint.accepts(tisa.u64))
        self.assertTrue(all(t.bank is None for t in (*matmul.inputs, *matmul.outputs)))
        self.assertIsInstance(matmul.formula.dtype, TensorDType)
        self.assertFalse(hasattr(tisa, "dtype_var"))
        self.assertFalse(hasattr(matmul, "specialize"))

    def test_gemmini_refines_types_and_locations_and_reuses_equation(self):
        self.assertIs(gemmini_matmul.isa, gemmini)
        self.assertEqual(
            [t.bank for t in gemmini_matmul.inputs], ["dram_i8", "dram_i8"]
        )
        self.assertEqual(gemmini_matmul.output.bank, "dram_i32")
        self.assertEqual(gemmini_matmul.postconditions, sample_matmul.postconditions)
        self.assertEqual(gemmini_matmul.formula.dtype, tisa.i32)
        self.assertEqual(gemmini_matmul.formula.overflow, "wrap")
        self.assertIn(matmul_weight_stationary, gemmini.schedules(matmul))

        @tisa.portable_goal("test.float_matmul_request")
        def incompatible(A: tisa.f32[M, K], B: tisa.f32[K, N], *, C: tisa.f32[M, N]):
            matmul(A, B, C=C)

        self.assertEqual(gemmini.schedules(incompatible), ())

    def test_call_renames_tensors_and_dimensions_without_capturing_indices(self):
        (i,) = tisa.dims("i")

        @tisa.portable_goal("test.renamed")
        def renamed(A: tisa.i8[i], *, C: tisa.i32[i]):
            integer_copy(A, Y=C)

        values = GoalEvaluation(Simulation({}), {"A": [-128, 127], "C": [-128, 127]})
        checks = list(values.checks(renamed, {"i": 2}))
        self.assertEqual(
            [(wanted, got) for _, wanted, got in checks], [(-128, -128), (127, 127)]
        )
        self.assertEqual(renamed.postconditions[0].loops[0][0], "_i")
        self.assertEqual(renamed.formula.dtype, tisa.i32)

    def test_integer_and_float_conversions(self):
        @tisa.portable_goal("test.narrow")
        def narrow(A: tisa.i32[L], *, C: tisa.i8[L]):
            numeric_copy(A, Y=C)

        @tisa.portable_goal("test.float_copy")
        def float_copy(A: tisa.f64[L], *, C: tisa.f32[L]):
            numeric_copy(A, Y=C)

        values = GoalEvaluation(Simulation({}), {"A": [255]})
        self.assertEqual(evaluate(narrow.formula, values, {"i": 0}), -1)
        self.assertEqual(float_copy.formula.overflow, "round")
        # A value just above an f32 midpoint must round upward even when a
        # binary64 intermediate would round it back to the midpoint.
        midpoint = Fraction(1) + Fraction(1, 2**24)
        self.assertEqual(
            round_float(midpoint + Fraction(1, 2**80), tisa.f32), 1 + 2**-23
        )
        self.assertEqual(round_float(midpoint, tisa.f32), 1.0)
        for dtype in tisa.FloatingType:
            self.assertEqual(check_element(1.5, dtype), 1.5)
        with self.assertRaisesRegex(ValueError, "outside f32"):
            check_element(1.1, tisa.f32)

    def test_float_matmul_uses_exact_dot_then_output_rounding(self):
        @tisa.portable_goal("test.float_matmul")
        def float_matmul(A: tisa.f32[1, 3], B: tisa.f32[3, 1], *, C: tisa.f32[1, 1]):
            matmul(A, B, C=C)

        values = GoalEvaluation(
            Simulation({}),
            {"A": [[2.0**24, 1.0, -(2.0**24)]], "B": [[1.0], [1.0], [1.0]]},
        )
        self.assertEqual(evaluate(float_matmul.formula, values, {"i": 0, "j": 0}), 1.0)
        self.assertEqual(float_matmul.formula.dtype, tisa.f32)

    def test_composed_preconditions_and_multiple_outputs(self):
        @tisa.portable_goal("test.positive_total")
        def positive_total(
            X: tisa.Numeric[L], *, total: tisa.Numeric[()], count: tisa.i32[()]
        ):
            tisa.requires(L >= 2)
            for j in range(L):
                tisa.requires(X[j] >= 0)
            tisa.ensure(
                total[()] == tisa.cast(sum(X[j] for j in range(L)), dtype=total.dtype)
            )
            tisa.ensure(count[()] == L)

        @tisa.portable_goal("test.fixed_total")
        def fixed_total(A: tisa.i8[3], *, result: tisa.i32[()], size: tisa.i32[()]):
            positive_total(A, total=result, count=size)

        values = GoalEvaluation(
            Simulation({}), {"A": [1, 2, 3], "result": 6, "size": 3}
        )
        self.assertEqual(
            [(wanted, got) for _, wanted, got in values.checks(fixed_total, {})],
            [(6, 6), (3, 3)],
        )
        self.assertTrue(
            all(result for _, result in values.preconditions(fixed_total, {}))
        )
        values.tensors["A"] = [-1, 2, 3]
        self.assertFalse(
            all(result for _, result in values.preconditions(fixed_total, {}))
        )
        self.assertEqual(str(fixed_total.requirements[0]), "2 <= 3")

    def test_reject_incompatible_calls(self):
        with self.assertRaisesRegex(ValueError, "does not satisfy Integer"):

            @tisa.portable_goal("test.bad_integer")
            def bad_integer(A: tisa.f32[L], *, C: tisa.f32[L]):
                integer_copy(A, Y=C)

        with self.assertRaisesRegex(ValueError, "inconsistent dimension"):

            @tisa.portable_goal("test.bad_shape")
            def bad_shape(A: tisa.i8[2], *, C: tisa.i8[3]):
                numeric_copy(A, Y=C)

        with self.assertRaisesRegex(ValueError, "input/output role"):

            @tisa.portable_goal("test.bad_role")
            def bad_role(A: tisa.i8[L], *, C: tisa.i8[L]):
                numeric_copy(C, Y=A)

        with self.assertRaisesRegex(ValueError, "outputs must match"):

            @tisa.portable_goal("test.bad_keyword")
            def bad_keyword(A: tisa.i8[L], *, C: tisa.i8[L]):
                numeric_copy(A, C=C)

        with self.assertRaisesRegex(ValueError, "unsupported cast overflow"):

            @tisa.portable_goal("test.float_wrap")
            def float_wrap(A: tisa.f32[L], *, C: tisa.f32[L]):
                for i in range(L):
                    tisa.ensure(C[i] == tisa.cast(A[i], dtype=C.dtype, overflow="wrap"))

    def test_bank_checks_and_concrete_state(self):
        @tisa.state
        class State:
            data: tisa.i8[8]
            out: tisa.i32[8]

        isa = tisa.ISA("composed", state=State)
        other = tisa.ISA("foreign", state=State)
        s = isa.locations
        foreign = other.locations
        with self.assertRaisesRegex(ValueError, "tensor dtype must match"):
            tisa.i32[L] @ s.data
        with self.assertRaisesRegex(ValueError, "owning ISA"):

            @isa.goal
            def wrong_owner(A: tisa.i8[L] @ foreign.data, *, C: tisa.i32[L] @ s.out):
                numeric_copy(A, Y=C)

        with self.assertRaisesRegex(TypeError, "concrete dtype"):

            @tisa.state
            class AbstractState:
                data: tisa.Numeric[8]

    def test_float_goal_through_simulation_entry_point(self):
        @tisa.state
        class State:
            data: tisa.f32[4]

        isa = tisa.ISA("float_copy", state=State)
        s = isa.locations

        @isa.instruction
        def copy(dst: tisa.u16, src: tisa.u16):
            state = tisa.get_state()
            tisa.requires(dst < 4, src < 4)
            state.data.next[dst] = state.data[src]

        @isa.goal
        def copy_goal(A: tisa.f32[L] @ s.data, *, C: tisa.f32[L] @ s.data):
            numeric_copy(A, Y=C)

        @isa.schedule(implements=copy_goal)
        def copy_values(A, *, C):
            (L,) = A.shape
            for i in range(L):
                isa.copy(tisa.base(C) + i, tisa.base(A) + i)

        verifier = tisa.ScheduleVerifier()
        self.assertTrue(
            verifier.test(copy_values, inputs={"A": [1.5, -2.0]}, shape={"L": 2})
        )
        with self.assertRaisesRegex(VerificationInconclusive, "floating-point state"):
            verifier.verify(copy_values, shape={"L": 2})
