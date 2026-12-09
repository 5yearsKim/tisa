"""Schedule verification over all admissible dimension assignments."""

import re
import unittest
from dataclasses import replace
from unittest.mock import patch

import z3

import tisa
from examples.gemmini.schedule import matmul_weight_stationary
from examples.sample.schedule import matmul_tiled
from tisa.nodes import Comparison, Constant, Name, TileLiteral
from tisa.schedules.definition import Invocation
from tisa.verifier import VerificationInconclusive
from tisa.verifier.proof import prove

(N,) = tisa.dims("N")


@tisa.state
class Layout:
    bank: tisa.i8[32]


isa = tisa.ISA("all_shapes", state=Layout)


@isa.instruction
def move_cell(dst: tisa.u16, src: tisa.u16):
    s = tisa.get_state()
    tisa.requires(src < 32, dst < 32)
    s.bank.next[dst] = s.bank[src]


@tisa.portable_goal("test.all_shapes_transpose")
def transpose(A: tisa.i8[N, 2, 1, 1, 2], *, C: tisa.i8[2, N, 1, 1, 2]):
    for i in range(N):
        for j in range(2):
            for k in range(2):
                tisa.ensure(C[j, i, 0, 0, k] == A[i, j, 0, 0, k])


@isa.schedule(implements=transpose)
def transpose_schedule(A, *, C):
    n, cols, singleton_a, singleton_b, width = A.shape
    s = tisa.get_state()
    tisa.place(A, in_bank=s.bank)
    tisa.place(C, in_bank=s.bank)
    for i in tisa.named(range(n), "rows"):
        for j in range(cols):
            for k in range(width):
                isa.move_cell(
                    tisa.base(C) + j * n * 2 + i * 2 + k,
                    tisa.base(A) + i * 4 + j * 2 + k,
                )


@isa.schedule(implements=transpose)
def plain_copy(A, *, C):
    n, cols, singleton_a, singleton_b, width = A.shape
    s = tisa.get_state()
    tisa.place(A, in_bank=s.bank)
    tisa.place(C, in_bank=s.bank)
    for cell in range(n * cols * width):
        isa.move_cell(tisa.base(C) + cell, tisa.base(A) + cell)


class AllShapesTest(unittest.TestCase):
    def setUp(self):
        self.verifier = tisa.ScheduleVerifier()

    def test_rank_five_transpose_uses_a_symbolic_proof(self):
        self.assertTrue(
            self.verifier.verify_all_shapes(transpose_schedule, max_shapes=0)
        )
        for n in range(1, 5):
            self.assertTrue(self.verifier.verify(transpose_schedule, shape={"N": n}))

    def test_transformed_loops_prove_coverage_including_the_tail(self):
        for schedule in (
            transpose_schedule.split(region="rows", factor=3),
            transpose_schedule.unroll(region="rows", factor=3),
            transpose_schedule.reorder(region="rows", order=("j", "i")),
        ):
            self.assertTrue(self.verifier.verify_all_shapes(schedule, max_shapes=0))

    def test_counterexample_shape_can_be_replayed(self):
        message = r"shape=\{'N': ([2-4])\}.*counterexample"
        with self.assertRaisesRegex(ValueError, message) as result:
            self.verifier.verify_all_shapes(plain_copy)
        n = int(re.search(message, str(result.exception))[1])
        with self.assertRaisesRegex(ValueError, "counterexample"):
            self.verifier.verify(plain_copy, shape={"N": n})

    def test_missing_output_and_unsafe_writes(self):
        with self.assertRaisesRegex(ValueError, r"shape=.*unwritten"):
            self.verifier.verify_all_shapes(replace(transpose_schedule, body=()))
        for target, error in (
            (32, "operands must satisfy"),
            (0, r"counterexample at \$bank\[0\]"),
        ):
            invalid = Invocation("move_cell", (Constant(target), Constant(1)))
            broken = replace(
                transpose_schedule, body=(*transpose_schedule.body, invalid)
            )
            with (
                self.subTest(target=target),
                self.assertRaisesRegex(ValueError, f"shape=.*{error}"),
            ):
                self.verifier.verify_all_shapes(broken)

    def test_no_admissible_shapes(self):
        impossible = replace(
            transpose_schedule, requirements=(Comparison(Name("N"), ">", Constant(4)),)
        )
        with self.assertRaisesRegex(ValueError, "no admissible shapes"):
            self.verifier.verify_all_shapes(impossible)

    def test_tiled_matmul_uses_a_symbolic_reduction_proof(self):
        with patch("tisa.verifier.shape_proof.z3.Solver", wraps=z3.Solver) as solver:
            self.assertTrue(self.verifier.verify_all_shapes(matmul_tiled, max_shapes=0))
            self.assertEqual(solver.call_count, 1)
        for shape in ({"M": 3, "K": 3, "N": 3}, {"M": 2, "K": 17, "N": 1}):
            self.assertTrue(self.verifier.verify(matmul_tiled, shape=shape))

    def test_symbolic_matmul_finds_a_broken_reduction_tail(self):
        prefix, rows = matmul_tiled.body[:-1], matmul_tiled.body[-1]
        row_info, columns = rows.body
        col_info, reset, reduction, store = columns.body
        depth, *calls = reduction.body
        full_tiles = replace(
            reduction, body=(replace(depth, value=Constant(2)), *calls)
        )
        columns = replace(columns, body=(col_info, reset, full_tiles, store))
        broken = replace(
            matmul_tiled, body=(*prefix, replace(rows, body=(row_info, columns)))
        )
        with self.assertRaisesRegex(ValueError, r"shape=\{.*\}.*counterexample"):
            self.verifier.verify_all_shapes(broken, max_shapes=1)

    def test_symbolic_matmul_checks_the_instruction_equations(self):
        definitions = matmul_tiled.isa._instructions
        mma = definitions["mma"]
        [(target, result)] = mma.equations
        changed = replace(
            mma, equations=[(target, replace(result, overflow="saturate"))]
        )
        with (
            patch.dict(definitions, {"mma": changed}),
            self.assertRaisesRegex(VerificationInconclusive, "a wrapping update"),
        ):
            self.verifier.verify_all_shapes(matmul_tiled, max_shapes=0)

    def test_symbolic_matmul_requires_an_empty_accumulator_prefix(self):
        definitions = matmul_tiled.isa._instructions
        zero = definitions["zero"]
        [(target, _)] = zero.equations
        changed = replace(zero, equations=[(target, TileLiteral(((1, 1), (1, 1))))])
        with (
            patch.dict(definitions, {"zero": changed}),
            self.assertRaisesRegex(ValueError, r"shape=\{.*\}.*counterexample"),
        ):
            self.verifier.verify_all_shapes(matmul_tiled, max_shapes=1)

    def test_tiled_matmul_fallback_checks_all_admissible_shapes(self):
        bounded = replace(
            matmul_weight_stationary,
            requirements=tuple(
                Comparison(Name(dim), "<=", Constant(3)) for dim in ("M", "K", "N")
            ),
        )
        with patch("tisa.verifier.proof.prove", wraps=prove) as concrete_proof:
            self.assertTrue(self.verifier.verify_all_shapes(bounded, max_shapes=27))
            self.assertEqual(concrete_proof.call_count, 27)
        with self.assertRaisesRegex(VerificationInconclusive, "concrete shape limit"):
            self.verifier.verify_all_shapes(bounded, max_shapes=1)


if __name__ == "__main__":
    unittest.main()
