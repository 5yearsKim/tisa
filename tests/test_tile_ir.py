import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import tisa
from examples.gemmini.goal import K, M, N, matmul
from examples.gemmini.instructions import gemmini
from examples.gemmini.schedule import matmul_weight_stationary
from examples.gemmini.schedule_tile_ir import matmul_weight_stationary_tile_ir
from examples.gemmini.state import GARBAGE
from tisa.schedules import format_schedule
from tisa.schedules.evaluation import expand_schedule, place_tensors


s = gemmini.locations
multiply = gemmini.ops.matmul
verifier = tisa.ScheduleVerifier()


class TileIRTest(unittest.TestCase):
    def test_weight_stationary_schedule_proves_lowers_and_exports(self):
        schedule = matmul_weight_stationary_tile_ir
        fields = gemmini.state.__tisa_fields__
        for rows, depth, columns in ((4, 4, 4), (3, 3, 4)):
            with self.subTest(rows=rows, depth=depth, columns=columns):
                shape = dict(M=rows, K=depth, N=columns)
                self.assertTrue(verifier.verify(schedule, shape=shape))
                self.assertTrue(verifier.verify(matmul_weight_stationary, shape=shape))
                placements = place_tensors(schedule, shape, fields)
                calls = list(expand_schedule(schedule, shape, fields, placements))
                counts = Counter(name for name, _ in calls)
                self.assertEqual(counts["mvin"], 12)
                self.assertEqual(counts["matmul_compute_preloaded"], 4)
                self.assertEqual(counts["matmul_compute_accumulated"], 4)
                self.assertEqual(
                    sum(
                        name == "matmul_preload" and args[0] != GARBAGE
                        for name, args in calls
                    ),
                    4,
                )

                with TemporaryDirectory() as directory:
                    path = Path(directory) / "tile_ir.c"
                    schedule.export(path, shape=shape)
                    source = path.read_text()
                self.assertIn("void matmul_weight_stationary_tile_ir(", source)
                self.assertEqual(
                    source.count("gemmini_extended_compute_accumulated("), 4
                )
        self.assertIn("first_c += matmul(first_a, b)", format_schedule(schedule))

    def test_wrong_bank_rejects_tile_call_at_expansion(self):
        @gemmini.schedule(implements=matmul, tile_ir_only=True)
        def wrong_bank(A, B, *, C):
            c = s.acc[0][:1, :1]
            c = multiply(A[:1, :1], B[:1, :1])

        with self.assertRaisesRegex(
            ValueError, "no matching tile rule: a requires a view in spad"
        ):
            verifier.verify(wrong_bank, shape=dict(M=1, K=1, N=1))

    def test_repeated_rule_dimension_must_match(self):
        @gemmini.schedule(implements=matmul, tile_ir_only=True)
        def wrong_depth(A, B, *, C):
            a = s.spad[0][:1, :2]
            b = s.spad[1][:1, :1]
            c = s.acc[0][:1, :1]
            c = multiply(a, b)

        with self.assertRaisesRegex(ValueError, "b has extent 1, expected 2"):
            verifier.verify(wrong_depth, shape=dict(M=1, K=1, N=1))

    def test_tile_only_rejects_instruction_calls_inside_conditionals(self):
        with self.assertRaisesRegex(ValueError, "tile_ir_only.*config_mvin"):

            @gemmini.schedule(implements=matmul, tile_ir_only=True)
            def instruction_in_branch(A, B, *, C):
                if 1 == 1:
                    gemmini.config_mvin(1, 0)

    def test_argument_placement_must_match_goal(self):
        @tisa.state
        class Banks:
            left: tisa.i8[4]
            right: tisa.i8[4]

        isa = tisa.ISA("placement_test", state=Banks)
        banks = isa.locations

        @isa.goal
        def copy(A: tisa.i8[1] @ banks.left, *, B: tisa.i8[1] @ banks.right):
            tisa.ensure(B[0] == A[0])

        with self.assertRaisesRegex(ValueError, "A: goal requires bank 'left'"):

            @isa.schedule(implements=copy)
            def wrong_placement(
                A: tisa.i8[1] @ banks.right, *, B: tisa.i8[1] @ banks.right
            ):
                pass
