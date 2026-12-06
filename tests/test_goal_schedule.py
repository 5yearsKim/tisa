import unittest
from dataclasses import replace

import tisa
from examples.sample.goal import M, K, N, matmul
from examples.sample.instructions import sample, slice_copy
from examples.sample.schedule import matmul_tiled
from tisa.goals.utils import format_goal
from tisa.nodes import Constant
from tisa.schedules.definition import Invocation, Loop, Overwrite
from tisa.verifier import VerificationInconclusive


schedule_verifier = tisa.ScheduleVerifier()


def remove_zero(statements):
    return tuple(
        replace(statement, body=remove_zero(statement.body))
        if isinstance(statement, Loop) else statement
        for statement in statements
        if not isinstance(statement, Invocation) or statement.name != "zero"
    )


class GoalScheduleTest(unittest.TestCase):
    def test_goal_signature_and_contract(self):
        self.assertEqual(matmul.dimensions, ("M", "K", "N"))
        self.assertEqual([(tensor.name, tensor.layout.shape) for tensor in matmul.inputs],
                         [("A", (M, K)), ("B", (K, N))])
        self.assertEqual((matmul.output.name, matmul.output.layout.shape), ("C", (M, N)))
        self.assertEqual(matmul.name, "tisa.matmul.i8_i32")
        self.assertIn("sum k in 0..K", format_goal(matmul))

    def test_vector_to_batched_tensor_and_back(self):
        @tisa.portable_goal("test.batch")
        def batch(A: tisa.i8[N], *, C: tisa.i8[1, N, 1]):
            for j in range(N):
                for b in range(1):
                    for k in range(1):
                        tisa.ensure(C[b, j, k] == A[j])

        @tisa.portable_goal("test.unbatch")
        def unbatch(A: tisa.i8[1, N, 1], *, C: tisa.i8[N]):
            tisa.requires(N >= 2)
            for j in range(N):
                tisa.ensure(C[j] == A[0, j, 0])

        self.assertEqual(batch.output_indices, ("b", "j", "k"))
        self.assertEqual(unbatch.output_indices, ("j",))
        self.assertIn("C[b,j,k] == A[j]", format_goal(batch))
        self.assertIn("requires 2 <= N", format_goal(unbatch))
        for goal, values in ((batch, [3, -2, 7]), (unbatch, [[[3], [-2], [7]]])):
            isa = tisa.ISA("copy", state=sample.state)

            isa.instruction(slice_copy)

            @isa.schedule(implements=goal)
            def copy_tensor(A, *, C):
                s = tisa.get_state()
                tisa.place(A, in_bank=s.buf)
                tisa.place(C, in_bank=s.buf)
                isa.slice_copy(tisa.base(C), tisa.base(A), 3)

            shape = {"N": 3}
            self.assertTrue(schedule_verifier.test(copy_tensor, shape=shape, inputs={"A": values}))
            self.assertTrue(schedule_verifier.verify(copy_tensor, shape=shape))
            with self.assertRaisesRegex(ValueError, "counterexample at C"):
                schedule_verifier.verify(replace(copy_tensor, body=()), shape=shape)
        with self.assertRaisesRegex(ValueError, "shape 1 x 3 x 1"):
            schedule_verifier.test(copy_tensor, shape=shape, inputs={"A": [[[3], [], [7]]]})
        with self.assertRaisesRegex(ValueError, "requires 2 <= N"):
            schedule_verifier.verify(copy_tensor, shape={"N": 1})

    def test_batched_transpose(self):
        @tisa.portable_goal("test.batch_transpose")
        def transpose(A: tisa.i8[2, 2, 3], *, C: tisa.i8[2, 3, 2]):
            for b in range(2):
                for i in range(2):
                    for j in range(3):
                        tisa.ensure(C[b, j, i] == A[b, i, j])

        @tisa.state
        class Layout:
            buf: tisa.i8[24]

        isa = tisa.ISA("transpose", state=Layout)

        @isa.instruction
        def copy(dst: tisa.u16, src: tisa.u16):
            s = tisa.get_state()
            tisa.requires(src < 24, dst < 24)
            s.buf.next[dst] = s.buf[src]

        @isa.schedule(implements=transpose)
        def transpose_schedule(A, *, C):
            s = tisa.get_state()
            tisa.place(A, in_bank=s.buf)
            tisa.place(C, in_bank=s.buf)
            for b in range(2):
                for i in range(2):
                    for j in range(3):
                        isa.copy(tisa.base(C) + b * 6 + j * 2 + i,
                                 tisa.base(A) + b * 6 + i * 3 + j)

        data = [[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]]
        self.assertTrue(schedule_verifier.test(transpose_schedule, inputs={"A": data}))
        self.assertTrue(schedule_verifier.verify(transpose_schedule))

    def test_scalar_output_reduction(self):
        @tisa.portable_goal("test.total")
        def total(A: tisa.i8[1], *, C: tisa.i8[()]):
            value = sum(A[k] for k in range(1))
            tisa.ensure(C[()] == value)

        @sample.schedule(implements=total)
        def copy_one(A, *, C):
            s = tisa.get_state()
            tisa.place(A, in_bank=s.buf)
            tisa.place(C, in_bank=s.buf)
            sample.slice_copy(tisa.base(C), tisa.base(A), 1)

        self.assertEqual(total.output_indices, ())
        self.assertTrue(schedule_verifier.test(copy_one, inputs={"A": [-7]}))
        self.assertTrue(schedule_verifier.verify(copy_one))

    def test_reject_wrong_rank(self):
        with self.assertRaisesRegex(ValueError, "A expects 1 indices"):
            @tisa.portable_goal("test.wrong_rank")
            def bad_read(A: tisa.i8[2], *, C: tisa.i8[2]):
                for i in range(2):
                    tisa.ensure(C[i] == A[0, i])

    def test_verifier_branches_on_configured_register(self):
        @tisa.state
        class Layout:
            data: tisa.i32[2]
            flag: tisa.i32[1]

        isa = tisa.ISA("branch_proof", state=Layout)

        @isa.instruction
        def configure(flag: tisa.u16):
            s = tisa.get_state()
            tisa.requires(flag <= 1)
            s.flag.next[0] = tisa.scalar(flag)

        @isa.instruction
        def copy(src: tisa.u16, dst: tisa.u16):
            s = tisa.get_state()
            tisa.requires(src < 2, dst < 2)
            if tisa.read_scalar(s.flag[0]) == 1:
                s.data.next[dst] = s.data[src]
            else:
                s.data.next[dst] = tisa.scalar(0)

        @isa.goal
        def identity(A: tisa.i32[1, 1], *, C: tisa.i32[1, 1]):
            for i in range(1):
                for j in range(1):
                    tisa.ensure(C[i, j] == A[i, j])

        @isa.schedule(implements=identity)
        def configured(A, *, C):
            s = tisa.get_state()
            tisa.place(A, in_bank=s.data)
            tisa.place(C, in_bank=s.data)
            tisa.may_overwrite(s.flag)
            isa.configure(1)
            isa.copy(tisa.base(A), tisa.base(C))

        self.assertTrue(schedule_verifier.verify(configured))
        unconfigured = tuple(step for step in configured.body
                             if not isinstance(step, Invocation) or step.name != "configure")
        with self.assertRaisesRegex(VerificationInconclusive, "configured predicate"):
            schedule_verifier.verify(replace(configured, body=unconfigured))

    def test_reject_unreferenced_output_and_precondition_on_result(self):
        with self.assertRaisesRegex(ValueError, "no postcondition mentions D"):
            @tisa.portable_goal("test.missing")
            def missing(A: tisa.i8[2], *, C: tisa.i8[2], D: tisa.i8[2]):
                for i in range(2):
                    tisa.ensure(C[i] == A[i])

        with self.assertRaisesRegex(ValueError, "preconditions may only read inputs"):
            @tisa.portable_goal("test.circular")
            def circular(A: tisa.i8[2], *, C: tisa.i8[2]):
                result = C[0]
                tisa.requires(result == A[0])
                tisa.ensure(C[0] == result)

    def test_schedule_rejects_unknown_instruction(self):
        with self.assertRaisesRegex(ValueError, r"test_goal_schedule.py:\d+: unknown instruction 'zmma'"):
            @sample.schedule(implements=matmul)
            def misspelled(A, B, *, C):
                sample.zmma(0, 0, 1)

    def test_concrete_schedule_on_partial_tiles(self):
        shape = {"M": 3, "K": 3, "N": 3}
        inputs = {"A": [[1, -2, 3], [4, 0, 6], [-7, 8, 9]],
                  "B": [[2, -3, 0], [1, 2, 4], [0, -2, 2]]}
        self.assertTrue(schedule_verifier.test(matmul_tiled, inputs=inputs, shape=shape))
        broken = replace(matmul_tiled, body=remove_zero(matmul_tiled.body))
        with self.assertRaisesRegex(ValueError, r"C\[0,0\]: expected 0, got 1"):
            schedule_verifier.test(broken, inputs=inputs, shape=shape)

    def test_concrete_schedule_inputs_and_unwritten_output(self):
        shape = {"M": 1, "K": 1, "N": 1}
        for inputs, message in (
            ({"A": [[1]]}, "exactly these tensors"),
            ({"A": [1], "B": [[1]]}, "shape 1 x 1"),
            ({"A": [[128]], "B": [[1]]}, "outside i8"),
        ):
            with self.subTest(inputs=inputs), self.assertRaisesRegex(ValueError, message):
                schedule_verifier.test(matmul_tiled, inputs=inputs, shape=shape)
        with self.assertRaisesRegex(ValueError, r"C\[0,0\].*unwritten"):
            schedule_verifier.test(replace(matmul_tiled, body=()), shape=shape,
                                inputs={"A": [[1]], "B": [[1]]})

    def test_simultaneous_writes_to_shared_tensor_bank(self):
        @tisa.state
        class Layout:
            buf: tisa.i32[8]

        isa = tisa.ISA("transpose", state=Layout)

        @isa.instruction
        def copy(src: tisa.u32, dst: tisa.u32):
            s = tisa.get_state()
            tisa.requires(src + 4 <= 8, dst + 4 <= 8)
            s.buf.next[dst:dst + 4] = s.buf[src:src + 4]

        @isa.instruction
        def swap(a: tisa.u32, b: tisa.u32):
            s = tisa.get_state()
            tisa.requires(a < 8, b < 8)
            s.buf.next[a] = s.buf[b]
            s.buf.next[b] = s.buf[a]

        @isa.goal
        def transpose(A: tisa.i32[2, 2], *, C: tisa.i32[2, 2]):
            for i in range(2):
                for j in range(2):
                    tisa.ensure(C[i, j] == A[j, i])

        @isa.schedule(implements=transpose)
        def transpose_copy(A, *, C):
            s = tisa.get_state()
            tisa.place(A, in_bank=s.buf)
            tisa.place(C, in_bank=s.buf)
            isa.copy(tisa.base(A), tisa.base(C))
            isa.swap(tisa.base(C) + 1, tisa.base(C) + 2)

        self.assertTrue(schedule_verifier.test(transpose_copy, inputs={"A": [[1, 2], [3, 4]]}))

        self.assertTrue(schedule_verifier.verify(transpose_copy))

    def test_symbolic_partial_tiles_and_old_accumulator(self):
        self.assertTrue(schedule_verifier.verify(matmul_tiled, shape={"M": 3, "K": 3, "N": 3}))
        shape = {"M": 2, "K": 2, "N": 2}
        self.assertTrue(schedule_verifier.verify(matmul_tiled, shape=shape))
        broken = replace(matmul_tiled, body=remove_zero(matmul_tiled.body))
        with self.assertRaisesRegex(ValueError, r"counterexample at C\[.*acc\["):
            schedule_verifier.verify(broken, shape=shape)

    def test_symbolic_preserves_state_outside_overwrite_regions(self):
        body = tuple(stmt for stmt in matmul_tiled.body if not isinstance(stmt, Overwrite))
        with self.assertRaisesRegex(ValueError, r"counterexample at \$"):
            schedule_verifier.verify(replace(matmul_tiled, body=body), shape={"M": 1, "K": 1, "N": 1})

    def test_cast_preserves_inner_wrap_and_saturates_to_i32(self):
        @tisa.state
        class Layout:
            buf: tisa.i32[3]

        isa = tisa.ISA("mixed_width_cast", state=Layout)

        @isa.instruction
        def cast_pair(src: tisa.u32, dst: tisa.u32):
            s = tisa.get_state()
            tisa.requires(src < 3, dst < 2)
            narrowed = tisa.cast(s.buf[src], dtype="i8", overflow="wrap")
            s.buf.next[dst] = tisa.cast(narrowed, dtype="i32", overflow="wrap")
            s.buf.next[dst + 1] = tisa.cast(
                s.buf[src] + tisa.tile_literal([2147483647]), dtype="i32", overflow="saturate"
            )

        @isa.goal
        def converted(A: tisa.i32[1], *, C: tisa.i32[2]):
            tisa.requires(A[0] >= 128, A[0] <= 255)
            tisa.ensure(C[0] == A[0] - 256)
            tisa.ensure(C[0] == tisa.cast(A[0], overflow="wrap", dtype="i8"))
            tisa.ensure(C[1] == 2147483647)

        @isa.schedule(implements=converted)
        def convert(A, *, C):
            s = tisa.get_state()
            tisa.place(A, in_bank=s.buf)
            tisa.place(C, in_bank=s.buf)
            isa.cast_pair(tisa.base(A), tisa.base(C))

        self.assertTrue(schedule_verifier.test(convert, inputs={"A": [128]}))
        self.assertTrue(schedule_verifier.verify(convert))

    def test_symbolic_write_overflow_and_out_of_bounds(self):
        @tisa.state
        class Layout:
            buf: tisa.i32[2]

        isa = tisa.ISA("doubler", state=Layout)

        @isa.instruction
        def double(dst: tisa.u32):
            s = tisa.get_state()
            tisa.requires(dst <= 2)
            s.buf.next[dst] = s.buf[0] + s.buf[0]

        @isa.instruction
        def double_wrapped(dst: tisa.u32):
            s = tisa.get_state()
            tisa.requires(dst <= 2)
            s.buf.next[dst] = tisa.cast(s.buf[0] + s.buf[0], dtype="i32", overflow="wrap")

        @isa.goal
        def doubled(A: tisa.i32[1, 1], *, C: tisa.i32[1, 1]):
            for i in range(1):
                for j in range(1):
                    tisa.ensure(
                        C[i, j] == tisa.cast(A[i, j] + A[i, j], dtype="i32", overflow="wrap")
                    )

        @isa.schedule(implements=doubled)
        def wrapped(A, *, C):
            s = tisa.get_state()
            tisa.place(A, in_bank=s.buf)
            tisa.place(C, in_bank=s.buf)
            isa.double_wrapped(tisa.base(C))

        self.assertTrue(schedule_verifier.verify(wrapped))
        for invocation, message in (
            (Invocation("double", (Constant(1),)), "double.*value outside i32.*counterexample"),
            (Invocation("double_wrapped", (Constant(2),)), "double_wrapped.*index exceeds bank"),
        ):
            with self.subTest(invocation=invocation), self.assertRaisesRegex(ValueError, message):
                schedule_verifier.verify(replace(wrapped, body=(invocation,)))
