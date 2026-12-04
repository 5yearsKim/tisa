import subprocess
import unittest
from dataclasses import replace
from pathlib import Path

import tisa
from examples.goal import M, K, N, matmul
from examples.sample import sample
from examples.schedule import matmul_tiled
from tisa.emit import format_goal
from tisa.schedules.definition import Invocation, Loop

CHECKER = Path(__file__).resolve().parents[2] / "bazel-bin/tisa-check"


class GoalScheduleTest(unittest.TestCase):
    def test_goal_signature_and_contract(self):
        self.assertEqual(matmul.dimensions, ("M", "K", "N"))
        self.assertEqual([(tensor.name, tensor.layout.shape) for tensor in matmul.inputs],
                         [("A", (M, K)), ("B", (K, N))])
        self.assertEqual((matmul.output.name, matmul.output.layout.shape), ("C", (M, N)))
        self.assertIn("minimize cycles", format_goal(matmul))
        self.assertIn("sum k in 0..K", format_goal(matmul))

    def test_goal_rejects_incomplete_output_loop(self):
        with self.assertRaisesRegex(ValueError, r"test_goal_schedule.py:\d+: row loop must cover"):
            @sample.goal
            def incomplete(A: tisa.i8[2, 2], *, C: tisa.i8[2, 2]):
                for i in range(1):
                    for j in range(2):
                        tisa.ensure(C[i, j] == A[i, j])

    def test_schedule_rejects_unknown_instruction(self):
        with self.assertRaisesRegex(ValueError, r"test_goal_schedule.py:\d+: unknown instruction 'zmma'"):
            @sample.schedule(implements=matmul)
            def misspelled(A, B, *, C):
                sample.zmma(0, 0, 1)

    @unittest.skipUnless(CHECKER.is_file(), "build //:tisa-check to verify schedules")
    def test_partial_tiles_and_old_accumulator(self):
        shape = {"M": 3, "K": 3, "N": 3}
        verified = tisa.check(matmul_tiled, shape=shape, checker=CHECKER)
        self.assertIn("Verified matmul_tiled for M=3,K=3,N=3", verified.stdout)

        def remove_zero(statements):
            return tuple(
                replace(statement, body=remove_zero(statement.body))
                if isinstance(statement, Loop) else statement
                for statement in statements
                if not isinstance(statement, Invocation) or statement.name != "zero"
            )

        broken = replace(matmul_tiled, body=remove_zero(matmul_tiled.body))
        with self.assertRaises(subprocess.CalledProcessError) as failure:
            tisa.check(broken, shape=shape, checker=CHECKER)
        self.assertIn("counterexample", failure.exception.stderr)
