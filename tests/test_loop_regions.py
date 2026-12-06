import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import tisa
from examples.gemmini.schedule import matmul_output_stationary
from examples.sample.instructions import sample
from tisa.nodes import Call, Name
from tisa.schedules import format_schedule
from tisa.schedules.definition import Invocation
from tisa.schedules.evaluation import expand_schedule, place_tensors


(N,) = tisa.dims("N")


@sample.goal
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
    fields = schedule.isa.state.__tisa_fields__
    placements = place_tensors(schedule, shape, fields)
    return list(expand_schedule(schedule, shape, fields, placements))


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
