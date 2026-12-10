"""Contract composition, portable operators, and relational contracts."""

import unittest
from dataclasses import replace
from fractions import Fraction

import z3

import tisa
from examples.gemmini.contract import conv2d as gemmini_conv2d
from examples.gemmini.contract import matmul as gemmini_matmul
from examples.gemmini.hardware_mapping import chip, gemmini_timing, mapping
from examples.gemmini.instructions import gemmini
from examples.gemmini.schedule import conv2d_weight_stationary, matmul_weight_stationary
from examples.sample.contract import matmul as sample_matmul
from tisa.contracts.evaluation import evaluate
from tisa.contracts.library.conv2d import conv2d
from tisa.contracts.library.matmul import K, M, N, matmul
from tisa.instructions.simulator import check_element, round_float
from tisa.nodes import Constant, TensorDType
from tisa.schedules.definition import Invocation
from tisa.verifier import VerificationInconclusive

(L,) = tisa.dims("L")


@tisa.portable_contract("test.numeric_copy")
def numeric_copy(X: tisa.Numeric[L], *, Y: tisa.Numeric[L]):
    for i in range(L):
        tisa.ensure(Y[i] == tisa.cast(X[i], dtype=Y.dtype))


@tisa.portable_contract("test.integer_copy")
def integer_copy(X: tisa.Integer[L], *, Y: tisa.Integer[L]):
    numeric_copy(X, Y=Y)


class ContractCompositionTest(unittest.TestCase):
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

        @tisa.portable_contract("test.float_matmul_request")
        def incompatible(A: tisa.f32[M, K], B: tisa.f32[K, N], *, C: tisa.f32[M, N]):
            matmul(A, B, C=C)

        self.assertEqual(gemmini.schedules(incompatible), ())

    def test_call_renames_tensors_and_dimensions_without_capturing_indices(self):
        (i,) = tisa.dims("i")

        @tisa.portable_contract("test.renamed")
        def renamed(A: tisa.i8[i], *, C: tisa.i32[i]):
            integer_copy(A, Y=C)

        tensors = {"A": [-128, 127], "C": [-128, 127]}
        results = renamed.evaluate_postconditions(tensors, {"i": 2})
        checks = (result.value for result in results)
        self.assertEqual(
            [(wanted, got) for _, wanted, got in checks], [(-128, -128), (127, 127)]
        )
        self.assertEqual(renamed.postconditions[0].loops[0][0], "_i")
        self.assertEqual(renamed.formula.dtype, tisa.i32)

    def test_integer_and_float_conversions(self):
        @tisa.portable_contract("test.narrow")
        def narrow(A: tisa.i32[L], *, C: tisa.i8[L]):
            numeric_copy(A, Y=C)

        @tisa.portable_contract("test.float_copy")
        def float_copy(A: tisa.f64[L], *, C: tisa.f32[L]):
            numeric_copy(A, Y=C)

        self.assertEqual(evaluate(narrow.formula, {"A": [255]}, {"i": 0}).value, -1)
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
        @tisa.portable_contract("test.float_matmul")
        def float_matmul(A: tisa.f32[1, 3], B: tisa.f32[3, 1], *, C: tisa.f32[1, 1]):
            matmul(A, B, C=C)

        inputs = {"A": [[2.0**24, 1.0, -(2.0**24)]], "B": [[1.0], [1.0], [1.0]]}
        result = evaluate(float_matmul.formula, inputs, {"i": 0, "j": 0})
        self.assertEqual(result.value, 1.0)
        self.assertEqual(float_matmul.formula.dtype, tisa.f32)

    def test_composed_preconditions_and_multiple_outputs(self):
        @tisa.portable_contract("test.positive_total")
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

        @tisa.portable_contract("test.fixed_total")
        def fixed_total(A: tisa.i8[3], *, result: tisa.i32[()], size: tisa.i32[()]):
            positive_total(A, total=result, count=size)

        inputs = {"A": [1, 2, 3]}
        tensors = {**inputs, "result": 6, "size": 3}
        results = fixed_total.evaluate_postconditions(tensors, {})
        checks = (result.value for result in results)
        self.assertEqual(
            [(wanted, got) for _, wanted, got in checks],
            [(6, 6), (3, 3)],
        )
        predicates = fixed_total.evaluate_preconditions(inputs, {})
        self.assertTrue(all(result.value[1] for result in predicates))
        self.assertFalse(
            all(
                result.value[1]
                for result in fixed_total.evaluate_preconditions({"A": [-1, 2, 3]}, {})
            )
        )
        self.assertEqual(str(fixed_total.requirements[0]), "2 <= 3")

    def test_reject_incompatible_calls(self):
        with self.assertRaisesRegex(ValueError, "does not satisfy Integer"):

            @tisa.portable_contract("test.bad_integer")
            def bad_integer(A: tisa.f32[L], *, C: tisa.f32[L]):
                integer_copy(A, Y=C)

        with self.assertRaisesRegex(ValueError, "inconsistent dimension"):

            @tisa.portable_contract("test.bad_shape")
            def bad_shape(A: tisa.i8[2], *, C: tisa.i8[3]):
                numeric_copy(A, Y=C)

        with self.assertRaisesRegex(ValueError, "input/output role"):

            @tisa.portable_contract("test.bad_role")
            def bad_role(A: tisa.i8[L], *, C: tisa.i8[L]):
                numeric_copy(C, Y=A)

        with self.assertRaisesRegex(ValueError, "outputs must match"):

            @tisa.portable_contract("test.bad_keyword")
            def bad_keyword(A: tisa.i8[L], *, C: tisa.i8[L]):
                numeric_copy(A, C=C)

        with self.assertRaisesRegex(ValueError, "unsupported cast overflow"):

            @tisa.portable_contract("test.float_wrap")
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

            @isa.contract
            def wrong_owner(A: tisa.i8[L] @ foreign.data, *, C: tisa.i32[L] @ s.out):
                numeric_copy(A, Y=C)

        with self.assertRaisesRegex(TypeError, "concrete dtype"):

            @tisa.state
            class AbstractState:
                data: tisa.Numeric[8]

    def test_float_contract_through_simulation_entry_point(self):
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

        @isa.contract
        def copy_contract(A: tisa.f32[L] @ s.data, *, C: tisa.f32[L] @ s.data):
            numeric_copy(A, Y=C)

        @isa.schedule(implements=copy_contract)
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


class PortableConv2dTest(unittest.TestCase):
    def test_gemmini_refines_portable_convolution(self):
        self.assertIsNone(conv2d.isa)
        self.assertEqual(conv2d.name, "tisa.conv2d")
        for tensor in (*conv2d.inputs, *conv2d.outputs):
            self.assertEqual(tensor.layout.dtype, tisa.Numeric)
            self.assertIsNone(tensor.bank)
        self.assertEqual(gemmini_conv2d.calls, (conv2d,))
        self.assertEqual(gemmini_conv2d.requirements, conv2d.requirements)
        self.assertEqual(gemmini_conv2d.formula.dtype, tisa.i8)
        self.assertEqual(gemmini_conv2d.formula.overflow, "saturate")
        self.assertEqual(
            [
                tensor.bank
                for tensor in (*gemmini_conv2d.inputs, *gemmini_conv2d.outputs)
            ],
            ["dram_i8", "dram_i8", "dram_i8"],
        )
        target = gemmini.map_hardware(chip, mapping=mapping, timing=gemmini_timing)
        result = target.select(conv2d, shape=dict(H=3, W=4, K=2, OH=2, OW=3))
        self.assertIs(result.winner.schedule, conv2d_weight_stationary)

    def test_integer_outputs_saturate_and_filter_is_cross_correlated(self):
        @tisa.portable_contract("test.integer_conv2d")
        def integer_conv2d(X: tisa.i32[2, 3], F: tisa.i32[2, 2], *, Y: tisa.i8[1, 2]):
            conv2d(X, F, Y=Y)

        cases = (
            ([[1000, -1000, 1000], [0, 0, 0]], [[1, 0], [0, 0]], [[127, -128]]),
            ([[1, 2, 3], [4, 5, 6]], [[1, 2], [3, 4]], [[37, 47]]),
        )
        for image, kernel, output in cases:
            with self.subTest(image=image):
                tensors = {"X": image, "F": kernel, "Y": output}
                checks = (
                    result.value
                    for result in integer_conv2d.evaluate_postconditions(tensors, {})
                )
                self.assertTrue(
                    all(expected == actual for _, expected, actual in checks)
                )

    def test_float_outputs_round_after_exact_accumulation(self):
        @tisa.portable_contract("test.float_conv2d")
        def float_conv2d(X: tisa.f32[3, 3], F: tisa.f32[3, 3], *, Y: tisa.f32[1, 1]):
            conv2d(X, F, Y=Y)

        tensors = {
            "X": [[2.0**24, 1.0, -(2.0**24)], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "F": [[1.0] * 3 for _ in range(3)],
            "Y": [[1.0]],
        }
        self.assertEqual(float_conv2d.formula.dtype, tisa.f32)
        self.assertEqual(float_conv2d.formula.overflow, "round")
        results = float_conv2d.evaluate_postconditions(tensors, {})
        checks = (result.value for result in results)
        self.assertEqual(
            [(expected, actual) for _, expected, actual in checks],
            [(1.0, 1.0)],
        )

    def test_geometry_and_conversion_policy_are_checked(self):
        with self.assertRaisesRegex(ValueError, "requires"):
            conv2d.validate_shape(dict(H=2, W=2, K=2, OH=2, OW=1))
        with self.assertRaisesRegex(ValueError, "inconsistent dimension K"):

            @tisa.portable_contract("test.nonsquare_conv2d")
            def nonsquare_conv2d(
                X: tisa.i8[2, 3], F: tisa.i8[1, 2], *, Y: tisa.i8[2, 2]
            ):
                conv2d(X, F, Y=Y)

        with self.assertRaisesRegex(ValueError, "either overflow or integer_overflow"):

            @tisa.portable_contract("test.conflicting_conversion")
            def conflicting_conversion(X: tisa.i8[1], *, Y: tisa.i8[1]):
                tisa.ensure(
                    Y[0]
                    == tisa.cast(
                        X[0],
                        dtype=Y.dtype,
                        overflow="wrap",
                        integer_overflow="saturate",
                    )
                )


schedule_verifier = tisa.ScheduleVerifier()


@tisa.state
class Layout:
    data: tisa.i32[12]


isa = tisa.ISA("relations", state=Layout)


@isa.instruction
def store(dst: tisa.u16, value: tisa.u16):
    s = tisa.get_state()
    tisa.requires(dst < 12)
    s.data.next[dst] = tisa.scalar(value)


@isa.instruction
def copy(dst: tisa.u16, src: tisa.u16):
    s = tisa.get_state()
    tisa.requires(dst < 12, src < 12)
    s.data.next[dst] = s.data[src]


@isa.instruction
def add(dst: tisa.u16, src: tisa.u16):
    s = tisa.get_state()
    tisa.requires(dst < 12, src < 12)
    s.data.next[dst] = tisa.cast(s.data[dst] + s.data[src], dtype="i32", overflow="wrap")


@tisa.portable_contract("test.sum_and_count")
def sum_and_count(X: tisa.i32[N], *, total: tisa.i32[()], count: tisa.i32[()]):
    tisa.ensure(total[()] == tisa.cast(sum(X[j] for j in range(N)), dtype="i32", overflow="wrap"))
    tisa.ensure(count[()] == N)


@isa.schedule(implements=sum_and_count)
def accumulate(X, *, total, count):
    s = tisa.get_state()
    tisa.place(X, in_bank=s.data)
    tisa.place(total, count, in_bank=s.data)
    N, = X.shape
    isa.store(tisa.base(total), 0)
    for j in range(N):
        isa.add(tisa.base(total), tisa.base(X) + j)
    isa.store(tisa.base(count), N)


@tisa.portable_contract("test.argmax")
def argmax(X: tisa.i32[N], *, index: tisa.i32[()]):
    tisa.requires(N > 0)
    i = index[()]
    tisa.ensure(0 <= i < N)
    for j in range(N):
        tisa.ensure(X[i] >= X[j])


@isa.schedule(implements=argmax)
def choose_first(X, *, index):
    s = tisa.get_state()
    tisa.place(X, in_bank=s.data)
    tisa.place(index, in_bank=s.data)
    isa.store(tisa.base(index), 0)


@isa.instruction
def argmax_pair(dst: tisa.u16, first: tisa.u16, second: tisa.u16, tie: tisa.u16):
    s = tisa.get_state()
    tisa.requires(dst < 12, first < 12, second < 12, tie <= 1)
    a = tisa.read_scalar(s.data[first])
    b = tisa.read_scalar(s.data[second])
    s.data.next[dst] = tisa.scalar(0 if a > b else (1 if b > a else tie))


@isa.schedule(implements=argmax)
def choose_greater(X, *, index):
    tisa.requires(N == 2)
    s = tisa.get_state()
    tisa.place(X, in_bank=s.data)
    tisa.place(index, in_bank=s.data)
    isa.argmax_pair(tisa.base(index), tisa.base(X), tisa.base(X) + 1, 0)


class RelationalContractTest(unittest.TestCase):
    def test_sum_and_count(self):
        shape = {"N": 3}
        inputs = {"X": [2**31 - 1, 1, 3]}
        self.assertTrue(schedule_verifier.test(accumulate, inputs=inputs, shape=shape))
        self.assertTrue(schedule_verifier.verify(accumulate, shape=shape))
        for schedule in (
            replace(accumulate, body=accumulate.body[:-1]),
            replace(
                accumulate,
                body=(*accumulate.body[:-1], Invocation("store", (Constant(4), Constant(2)))),
            ),
        ):
            with self.assertRaisesRegex(ValueError, r"count\[\(\)\]"):
                schedule_verifier.test(schedule, inputs=inputs, shape=shape)
            with self.assertRaisesRegex(ValueError, r"count\[\(\)\]"):
                schedule_verifier.verify(schedule, shape=shape)

    def test_argmax_with_ties(self):
        shape = {"N": 2}
        for tie in (Constant(0), Constant(1)):
            step, = choose_greater.body
            schedule = replace(choose_greater, body=(replace(step, operands=(*step.operands[:-1], tie)),))
            self.assertTrue(schedule_verifier.verify(schedule, shape=shape))
            for pair in ([7, 7], [2, -3], [-4, 1]):
                self.assertTrue(schedule_verifier.test(schedule, shape=shape, inputs={"X": pair}))
        choose_last = replace(choose_first, body=(Invocation("store", (Constant(2), Constant(1))),))
        for schedule in (choose_first, choose_last):
            self.assertTrue(schedule_verifier.test(schedule, shape=shape, inputs={"X": [7, 7]}))
            with self.assertRaisesRegex(ValueError, "counterexample.*>="):
                schedule_verifier.verify(schedule, shape=shape)
        with self.assertRaisesRegex(ValueError, ">="):
            schedule_verifier.test(choose_first, shape=shape, inputs={"X": [1, 2]})
        self.assertTrue(schedule_verifier.verify(choose_first, shape={"N": 1}))

    def test_output_dependent_index_and_independent_scopes(self):
        @tisa.portable_contract("test.select")
        def select(X: tisa.i32[2], pos: tisa.i32[()], *, index: tisa.i32[()], Y: tisa.i32[2]):
            tisa.requires(0 <= pos[()] < 2)
            tisa.requires(X[pos[()]] >= -8)
            i = index[()]
            tisa.ensure(i == pos[()])
            tisa.ensure(Y[i] == X[i])
            for j in range(2):
                tisa.ensure(Y[j] >= X[j])

        @isa.schedule(implements=select)
        def copy_both(X, pos, *, index, Y):
            s = tisa.get_state()
            tisa.place(X, pos, in_bank=s.data)
            tisa.place(index, Y, in_bank=s.data)
            isa.copy(tisa.base(index), tisa.base(pos))
            for j in range(2):
                isa.copy(tisa.base(Y) + j, tisa.base(X) + j)

        self.assertTrue(schedule_verifier.verify(copy_both))
        for index in (0, 1):
            self.assertTrue(schedule_verifier.test(copy_both, inputs={"X": [-8, 2], "pos": index}))
        with self.assertRaisesRegex(ValueError, "precondition"):
            schedule_verifier.test(copy_both, inputs={"X": [-8, 2], "pos": -1})
        bad = replace(
            copy_both,
            body=(Invocation("store", (Constant(3), Constant(2))), *copy_both.body[1:]),
        )
        with self.assertRaisesRegex(ValueError, "contract reads outside"):
            schedule_verifier.verify(bad)

    def test_select_multi_output_schedule_across_banks(self):
        @tisa.state
        class MixedState:
            bytes: tisa.i8[4]
            words: tisa.i32[1]

        mixed = tisa.ISA("mixed", state=MixedState)

        @tisa.portable_contract("test.copy_and_count")
        def copy_and_count(X: tisa.i8[2], *, Y: tisa.i8[2], count: tisa.i32[()]):
            for i in range(2):
                tisa.ensure(Y[i] == X[i])
            tisa.ensure(count[()] == 2)

        @mixed.instruction
        def run(dst: tisa.u16, src: tisa.u16):
            s = tisa.get_state()
            tisa.requires(src + 2 <= 4, dst + 2 <= 4)
            s.bytes.next[dst:dst + 2] = s.bytes[src:src + 2]
            s.words.next[0] = tisa.scalar(2)

        @mixed.schedule(implements=copy_and_count)
        def copy_with_length(X, *, Y, count):
            s = tisa.get_state()
            tisa.place(X, in_bank=s.bytes)
            tisa.place(Y, in_bank=s.bytes)
            tisa.place(count, in_bank=s.words)
            mixed.run(tisa.base(Y), tisa.base(X))

        @tisa.hardware
        class Chip:
            ram = tisa.Memory(capacity_bytes=8)
            execute = tisa.Engine()

        target = mixed.map_hardware(
            Chip,
            mapping={"bytes": Chip.ram, "words": Chip.ram},
            timing=tisa.TimingModel({"run": tisa.OpTiming(Chip.execute, 3, 1)}),
        )
        self.assertIs(target.select(copy_and_count).winner.schedule, copy_with_length)
        self.assertTrue(schedule_verifier.test(copy_with_length, inputs={"X": [-8, 10]}))

    def test_unbounded_input_index_is_an_error(self):
        @tisa.portable_contract("test.pick")
        def pick(X: tisa.i32[2], pos: tisa.i32[()], *, value: tisa.i32[()]):
            tisa.ensure(value[()] == X[pos[()]])

        pos = z3.Int("pos")
        tensors = {"X": [10, 20], "pos": pos, "value": 20}
        (result,) = pick.evaluate_postconditions(tensors, {})
        ((condition, message),) = result.bounds
        self.assertEqual(message, "contract reads outside X[pos]")
        invalid = z3.substitute(condition, (pos, z3.IntVal(2)))
        self.assertTrue(z3.is_false(z3.simplify(invalid)))

        @isa.schedule(implements=pick)
        def pick_first(X, pos, *, value):
            s = tisa.get_state()
            tisa.place(X, pos, in_bank=s.data)
            tisa.place(value, in_bank=s.data)
            isa.copy(tisa.base(value), tisa.base(X))

        with self.assertRaisesRegex(ValueError, "contract reads outside"):
            schedule_verifier.test(pick_first, inputs={"X": [0, 0], "pos": -1})
        with self.assertRaisesRegex(ValueError, "contract reads outside.*counterexample"):
            schedule_verifier.verify(pick_first)
