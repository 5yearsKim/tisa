"""Schedule verification, loop transformations, and selection."""

import re
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import tisa
from examples.gemmini.contract import matmul as gemmini_matmul
from examples.gemmini.hardware_mapping import chip, gemmini, gemmini_timing, mapping
from examples.gemmini.schedule import matmul_output_stationary, matmul_weight_stationary
from examples.sample.contract import K, M, N, matmul
from examples.sample.contract import matmul as sample_matmul
from examples.sample.hardware import sample_timing
from examples.sample.instructions import sample, slice_copy
from examples.sample.run import chip as sample_chip
from examples.sample.run import mapping as sample_mapping
from examples.sample.schedule import matmul_tiled
from tisa.contracts.library.matmul import matmul as portable_matmul
from tisa.contracts.utils import format_contract
from tisa.nodes import Call, Comparison, Constant, Name
from tisa.schedule_selection import ScheduleSelector
from tisa.schedules import format_schedule
from tisa.schedules.definition import Invocation, Loop, Overwrite
from tisa.schedules.evaluation import place_tensors
from tisa.verifier import VerificationInconclusive

schedule_verifier = tisa.ScheduleVerifier()


def remove_zero(statements):
    return tuple(
        replace(statement, body=remove_zero(statement.body))
        if isinstance(statement, Loop) else statement
        for statement in statements
        if not isinstance(statement, Invocation) or statement.name != "zero"
    )


class ContractScheduleTest(unittest.TestCase):
    def test_matmul_contract_signature(self):
        self.assertEqual(matmul.dimensions, ("M", "K", "N"))
        self.assertEqual([(tensor.name, tensor.layout.shape) for tensor in matmul.inputs],
                         [("A", (M, K)), ("B", (K, N))])
        self.assertEqual((matmul.output.name, matmul.output.layout.shape), ("C", (M, N)))
        self.assertEqual(matmul.name, "matmul")
        self.assertIn("sum k in 0..K", format_contract(matmul))

    def test_vector_to_batched_tensor_and_back(self):
        @tisa.portable_contract("test.batch")
        def batch(A: tisa.i8[N], *, C: tisa.i8[1, N, 1]):
            for j in range(N):
                for b in range(1):
                    for k in range(1):
                        tisa.ensure(C[b, j, k] == A[j])

        @tisa.portable_contract("test.unbatch")
        def unbatch(A: tisa.i8[1, N, 1], *, C: tisa.i8[N]):
            tisa.requires(N >= 2)
            for j in range(N):
                tisa.ensure(C[j] == A[0, j, 0])

        self.assertEqual(batch.output_indices, ("b", "j", "k"))
        self.assertEqual(unbatch.output_indices, ("j",))
        self.assertIn("C[b,j,k] == A[j]", format_contract(batch))
        self.assertIn("requires 2 <= N", format_contract(unbatch))
        for contract, values in ((batch, [3, -2, 7]), (unbatch, [[[3], [-2], [7]]])):
            isa = tisa.ISA("copy", state=sample.state)

            isa.instruction(slice_copy)

            @isa.schedule(implements=contract)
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
        @tisa.portable_contract("test.batch_transpose")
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
        @tisa.portable_contract("test.total")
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
            @tisa.portable_contract("test.wrong_rank")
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

        @isa.contract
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
            @tisa.portable_contract("test.missing")
            def missing(A: tisa.i8[2], *, C: tisa.i8[2], D: tisa.i8[2]):
                for i in range(2):
                    tisa.ensure(C[i] == A[i])

        with self.assertRaisesRegex(ValueError, "preconditions may only read inputs"):
            @tisa.portable_contract("test.circular")
            def circular(A: tisa.i8[2], *, C: tisa.i8[2]):
                result = C[0]
                tisa.requires(result == A[0])
                tisa.ensure(C[0] == result)

    def test_schedule_rejects_unknown_instruction(self):
        with self.assertRaisesRegex(
            ValueError, rf"{re.escape(__file__)}:\d+: unknown instruction 'zmma'"
        ):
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

        @isa.contract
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

        @isa.contract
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

        @isa.contract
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


@sample.contract
def copy_vector(A: tisa.i8[N], *, C: tisa.i8[N]):
    for i in range(N):
        tisa.ensure(C[i] == A[i])


@sample.schedule(implements=copy_vector)
def reverse_copy(A, *, C):
    (n,) = A.shape
    s = tisa.get_state()
    tisa.place(A, in_bank=s.buf)
    tisa.place(C, in_bank=s.buf)
    for i in tisa.named(range(n - 1, -1, -1), "copy"):
        sample.slice_copy(tisa.base(C) + i, tisa.base(A) + i, 1)


def invocations(schedule, shape):
    placements = place_tensors(schedule, shape)
    return list(schedule.expand(shape, placements))


class LoopRegionTest(unittest.TestCase):
    def test_split_and_unroll_preserve_order_and_tail_in_both_directions(self):
        for schedule, region, shape in (
            (reverse_copy, "copy", {"N": 3}),
            (matmul_output_stationary, "reduction", {"M": 3, "K": 3, "N": 3}),
        ):
            original = invocations(schedule, shape)
            for transform in (schedule.split, schedule.unroll):
                with self.subTest(schedule=schedule.name, transform=transform.__name__):
                    automatic = transform(region=region, factor=2)
                    index = schedule.find_loop(region).index
                    self.assertEqual(
                        automatic.name,
                        f"{schedule.name}_{transform.__name__}_{index}_2",
                    )
                    candidate = transform(
                        region=region, factor=2, name="custom_candidate"
                    )
                    self.assertEqual(candidate.name, "custom_candidate")
                    self.assertEqual(invocations(candidate, shape), original)
                    self.assertTrue(
                        tisa.ScheduleVerifier().verify(candidate, shape=shape)
                    )
                    self.assertTrue(
                        candidate.find_loop(region).index.endswith("_outer")
                    )
                    self.assertEqual(schedule.find_loop(region).label, region)
                    with self.assertRaisesRegex(ValueError, "invalid TISA identifier"):
                        transform(region=region, factor=2, name="")

    def test_split_and_unroll_export_the_same_gemmini_instructions(self):
        shape = {"M": 3, "K": 3, "N": 3}
        schedule = matmul_output_stationary
        candidate = schedule.split(region="reduction", factor=2).unroll(
            region="reduction", index="k", factor=2
        )
        formatted = format_schedule(candidate)
        self.assertIn(
            "for k_outer in tisa.named(range(0, K, (2 * 2)), 'reduction'):", formatted
        )
        self.assertIn("unroll k from", formatted)
        with TemporaryDirectory() as directory:
            original = Path(directory) / "original.c"
            rewritten = Path(directory) / "rewritten.c"
            schedule.export(original, shape=shape, symbol="kernel")
            candidate.export(rewritten, shape=shape, symbol="kernel")
            self.assertEqual(original.read_text(), rewritten.read_text())

    def test_reorder_and_tile_create_distinct_candidates(self):
        @sample.schedule(implements=copy_vector)
        def independent_copy(A, *, C):
            (N,) = A.shape
            tisa.requires(N == 3)
            s = tisa.get_state()
            tisa.place(A, in_bank=s.buf)
            tisa.place(C, in_bank=s.buf)
            for i in tisa.named(range(3), "grid"):
                for j in range(3):
                    # Each row repeats the same write, so the order can change.
                    sample.slice_copy(tisa.base(C) + i, tisa.base(A) + i, 1)

        shape = {"N": 3}
        reordered = independent_copy.reorder(
            region="grid", order=("j", "i"), name="copy_by_column"
        )
        self.assertEqual(reordered.name, "copy_by_column")
        self.assertEqual(reordered.find_loop("grid").index, "j")
        self.assertNotEqual(
            invocations(reordered, shape), invocations(independent_copy, shape)
        )
        tiled = reordered.tile(
            region="grid", factors={"j": 2, "i": 2}, name="copy_tiled"
        )
        self.assertEqual(tiled.name, "copy_tiled")
        root = tiled.find_loop("grid")
        self.assertEqual((root.index, root.body[0].index), ("j_outer", "i_outer"))
        self.assertCountEqual(invocations(tiled, shape), invocations(reordered, shape))
        verifier = tisa.ScheduleVerifier()
        self.assertTrue(verifier.verify(reordered, shape=shape))
        self.assertTrue(verifier.verify(tiled, shape=shape))

    def test_reorder_rejects_bound_changes_and_intervening_statements(self):
        @sample.schedule(implements=copy_vector)
        def triangular_copy(A, *, C):
            (n,) = A.shape
            s = tisa.get_state()
            tisa.place(A, in_bank=s.buf)
            tisa.place(C, in_bank=s.buf)
            for i in tisa.named(range(n), "triangle"):
                for j in range(i + 1):
                    sample.slice_copy(tisa.base(C) + j, tisa.base(A) + j, 1)

        with self.assertRaisesRegex(ValueError, "scope of i in bounds of 'j'"):
            triangular_copy.reorder(region="triangle", order=("j", "i"))
        with self.assertRaisesRegex(ValueError, "directly nested loops"):
            matmul_output_stationary.reorder(region="reduction", order=("m", "k"))

    def test_replace_loop_with_vendor_instruction(self):
        def copy_tile(loop):
            self.assertEqual(loop.index, "i")
            return (
                Invocation(
                    "slice_copy",
                    (
                        Call("base", (Name("C"),)),
                        Call("base", (Name("A"),)),
                        Name("N"),
                    ),
                ),
            )

        candidate = reverse_copy.replace(
            region="copy", rewrite=copy_tile, name="copy_full"
        )
        self.assertEqual(candidate.name, "copy_full")
        shape = {"N": 3}
        self.assertEqual(len(invocations(candidate, shape)), 1)
        self.assertTrue(tisa.ScheduleVerifier().verify(candidate, shape=shape))
        with self.assertRaisesRegex(ValueError, "unknown loop region 'copy'"):
            candidate.find_loop("copy")
        with self.assertRaisesRegex(ValueError, "unknown replacement instruction"):
            reverse_copy.replace(
                region="copy", rewrite=lambda loop: (Invocation("unknown", ()),)
            )
        broken = reverse_copy.replace(region="copy", rewrite=lambda loop: ())
        with self.assertRaisesRegex(ValueError, "counterexample at C"):
            tisa.ScheduleVerifier().verify(broken, shape=shape)

    def test_region_validation_and_ambiguous_index(self):
        def duplicate(A, *, C):
            s = tisa.get_state()
            tisa.place(A, in_bank=s.buf)
            tisa.place(C, in_bank=s.buf)
            for i in tisa.named(range(1), "rows"):
                for j in tisa.named(range(1), "rows"):
                    sample.slice_copy(tisa.base(C), tisa.base(A), 1)

        def wrong_iterable(A, *, C):
            s = tisa.get_state()
            tisa.place(A, in_bank=s.buf)
            tisa.place(C, in_bank=s.buf)
            for i in tisa.named((0,), "rows"):
                sample.slice_copy(tisa.base(C), tisa.base(A), 1)

        def wrong_label(A, *, C):
            s = tisa.get_state()
            tisa.place(A, in_bank=s.buf)
            tisa.place(C, in_bank=s.buf)
            for i in tisa.named(range(1), 0):
                sample.slice_copy(tisa.base(C), tisa.base(A), 1)

        @sample.schedule(implements=copy_vector)
        def same_index(A, *, C):
            s = tisa.get_state()
            tisa.place(A, in_bank=s.buf)
            tisa.place(C, in_bank=s.buf)
            for i in tisa.named(range(1), "rows"):
                for j in range(1):
                    sample.slice_copy(tisa.base(C), tisa.base(A), 1)
                for j in range(1):
                    sample.slice_copy(tisa.base(C), tisa.base(A), 1)

        with self.assertRaisesRegex(ValueError, "duplicate loop label 'rows'"):
            sample.schedule(implements=copy_vector)(duplicate)
        with self.assertRaisesRegex(ValueError, "expected for index in tisa.named"):
            sample.schedule(implements=copy_vector)(wrong_iterable)
        with self.assertRaisesRegex(ValueError, "expected tisa.named"):
            sample.schedule(implements=copy_vector)(wrong_label)
        with self.assertRaisesRegex(ValueError, "ambiguous loop index 'j'"):
            same_index.find_loop("rows", index="j")


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.sample = sample.map_hardware(sample_chip, mapping=sample_mapping, timing=sample_timing)
        self.gemmini_hw = gemmini.map_hardware(
            chip, mapping=mapping, timing=gemmini_timing
        )

    def test_targets_select_schedules_for_their_matmul_contract(self):
        shape = {"M": 3, "K": 3, "N": 3}
        self.assertIs(matmul_tiled.contract, sample_matmul)
        self.assertIs(gemmini_matmul.isa, gemmini)
        self.assertEqual(gemmini_matmul.postconditions, sample_matmul.postconditions)
        self.assertIs(matmul_weight_stationary.contract, gemmini_matmul)
        self.assertIs(matmul_output_stationary.contract, gemmini_matmul)
        self.assertIn(matmul_weight_stationary, self.gemmini_hw.schedules(portable_matmul))
        self.assertIn(matmul_output_stationary, self.gemmini_hw.schedules(portable_matmul))
        self.assertIs(self.sample.select(replace(portable_matmul), shape=shape).winner.schedule, matmul_tiled)
        contract = gemmini_matmul
        result = ScheduleSelector.select(
            self.gemmini_hw, contract, self.gemmini_hw.schedules(contract), shape=shape
        )
        self.assertEqual(result, self.gemmini_hw.select(contract, shape=shape))
        self.assertIs(result.winner.schedule, matmul_weight_stationary)
        estimates = {item.schedule.name: item.estimate.cycles for item in result.candidates}
        self.assertEqual(estimates[matmul_weight_stationary.name], 250)
        self.assertEqual(estimates[matmul_output_stationary.name], 264)
        self.assertIs(
            self.gemmini_hw.select(
                gemmini_matmul, shape={"M": 2, "K": 2, "N": 2}
            ).winner.schedule,
            matmul_output_stationary,
        )

    def test_shape_limits_belong_to_schedules_and_can_prompt_fallback(self):
        shape = {"M": 5, "K": 2, "N": 2}
        result = self.gemmini_hw.select(gemmini_matmul, shape=shape)
        self.assertIsNone(result.winner)
        self.assertEqual({item.status for item in result.candidates}, {"inapplicable"})
        self.assertIn("M <= 4", result.candidates[0].reason)
        with self.assertRaisesRegex(ValueError, "M <= 4"):
            schedule_verifier.verify(matmul_weight_stationary, shape=shape)
        self.assertIs(self.sample.select(portable_matmul, shape=shape).winner.schedule, matmul_tiled)
        result = self.sample.select(portable_matmul, shape={"M": 100, "K": 2, "N": 2})
        self.assertIsNone(result.winner)
        self.assertIn("capacity", result.candidates[0].reason)

    def test_conflicting_definition_and_invalid_shape_are_request_errors(self):
        with self.assertRaisesRegex(ValueError, "conflicting definitions"):
            self.sample.select(
                replace(portable_matmul, requirements=(Comparison(Name("M"), "==", Constant(1)),)),
                shape={"M": 1, "K": 1, "N": 1},
            )
        with self.assertRaisesRegex(ValueError, "exactly these contract dimensions"):
            self.sample.select(portable_matmul, shape={"M": 1})
        other_contract = replace(portable_matmul, name="vendor.other_matmul", calls=())
        self.assertEqual(self.sample.schedules(other_contract), ())

    def test_cheapest_incorrect_candidate_cannot_win(self):
        broken = replace(matmul_tiled, name="broken", body=())
        with patch.dict(sample._schedules, broken=broken):
            result = self.sample.select(portable_matmul, shape={"M": 2, "K": 2, "N": 2})
        self.assertIs(result.winner.schedule, matmul_tiled)
        rejection = next(item for item in result.candidates if item.schedule is broken)
        self.assertEqual(rejection.status, "invalid")
        self.assertIn("counterexample", rejection.reason)

    def test_reject_unproven_and_over_budget_candidates(self):
        shape = {"M": 1, "K": 1, "N": 1}
        with patch.object(tisa.ScheduleVerifier, "verify", side_effect=VerificationInconclusive("timeout")):
            result = self.sample.select(portable_matmul, shape=shape)
        self.assertIsNone(result.winner)
        self.assertEqual(result.candidates[0].status, "inconclusive")

        result = self.sample.select(portable_matmul, shape=shape, max_cycles=0)
        self.assertIsNone(result.winner)
        self.assertEqual(result.candidates[0].status, "over_budget")
        self.assertGreater(result.candidates[0].estimate.cycles, 0)

        incomplete_timing = replace(sample_timing, operations={
            name: rule for name, rule in sample_timing.operations.items() if name != "mma"
        })
        target = sample.map_hardware(sample_chip, mapping=sample_mapping, timing=incomplete_timing)
        result = target.select(portable_matmul, shape=shape)
        self.assertIsNone(result.winner)
        self.assertEqual(result.candidates[0].status, "unpriced")
        self.assertIn("mma: no operation in target timing model", result.candidates[0].reason)
