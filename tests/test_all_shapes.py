"""Schedule verification over all admissible dimension assignments."""

import ast
import re
import unittest
from dataclasses import replace
from unittest.mock import patch

import tisa
from examples.gemmini.schedule import matmul_weight_stationary
from examples.sample.instructions import sample
from examples.sample.schedule import matmul_tiled
from tisa.nodes import Binary, Call, Comparison, Constant, Name
from tisa.schedules.definition import Invocation
from tisa.verifier import VerificationInconclusive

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


@tisa.portable_contract("test.all_shapes_transpose")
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
        self.assertTrue(self.verifier.verify(transpose_schedule))
        for n in range(1, 5):
            self.assertTrue(self.verifier.verify(transpose_schedule, shape={"N": n}))

    def test_transformed_loops_prove_coverage_including_the_tail(self):
        for schedule in (
            transpose_schedule.split(region="rows", factor=3),
            transpose_schedule.unroll(region="rows", factor=3),
            transpose_schedule.reorder(region="rows", order=("j", "i")),
        ):
            self.assertTrue(self.verifier.verify(schedule))

    def test_counterexample_shape_can_be_replayed(self):
        self.assertTrue(self.verifier.verify(plain_copy, shape={"N": 1}))
        message = r"shape=\{'N': ([2-4])\}.*counterexample"
        with self.assertRaisesRegex(ValueError, message) as result:
            self.verifier.verify(plain_copy)
        n = int(re.search(message, str(result.exception))[1])
        with self.assertRaisesRegex(ValueError, "counterexample"):
            self.verifier.verify(plain_copy, shape={"N": n})

    def test_missing_output_and_unsafe_writes(self):
        with self.assertRaisesRegex(ValueError, r"shape=.*unwritten"):
            self.verifier.verify(replace(transpose_schedule, body=()))
        invalid = Invocation("move_cell", (Constant(32), Constant(1)))
        with self.assertRaisesRegex(ValueError, "shape=.*operands must satisfy"):
            self.verifier.verify(
                replace(transpose_schedule, body=(*transpose_schedule.body, invalid))
            )
        protected = Invocation("move_cell", (Constant(0), Constant(1)))
        with self.assertRaisesRegex(VerificationInconclusive, "declared scratch"):
            self.verifier.verify(
                replace(transpose_schedule, body=(*transpose_schedule.body, protected))
            )

    def test_no_admissible_shapes(self):
        impossible = replace(
            transpose_schedule, requirements=(Comparison(Name("N"), ">", Constant(4)),)
        )
        with self.assertRaisesRegex(ValueError, "no admissible shapes"):
            self.verifier.verify(impossible)

    def test_nonlinear_layouts_require_an_explicit_shape(self):
        for schedule in (matmul_tiled, matmul_weight_stationary):
            with (
                self.subTest(schedule=schedule.name),
                patch(
                    "tisa.verifier.schedule_verifier.prove",
                    side_effect=AssertionError("fixed-shape proof"),
                ),
                self.assertRaisesRegex(
                    VerificationInconclusive, "linear integer arithmetic"
                ),
            ):
                self.verifier.verify(schedule)
            self.assertTrue(
                self.verifier.verify(schedule, shape={"M": 3, "K": 3, "N": 3})
            )


(M,) = tisa.dims("M")


@sample.contract
def affine_matmul(A: tisa.i8[M, 2], B: tisa.i8[2, 2], *, C: tisa.i32[M, 2]):
    for i in range(M):
        for j in range(2):
            tisa.ensure(
                C[i, j]
                == tisa.cast(sum(A[i, k] * B[k, j] for k in range(2)), dtype=C.dtype)
            )


@sample.schedule(implements=affine_matmul)
def affine_tiles(A, B, *, C):
    m, _ = A.shape
    s = tisa.get_state()
    tisa.place(A, B, in_bank=s.host_i8)
    tisa.place(C, in_bank=s.host_i32)
    a, b, acc = s.spad[0], s.spad[1], s.acc[0]
    tisa.may_overwrite(a, b, acc)
    sample.load(b, tisa.base(B), 2, 2, 2)
    for row in range(0, m, 2):
        rows = min(2, m - row)
        sample.load(a, tisa.base(A) + 2 * row, 2, rows, 2)
        sample.zero(acc)
        sample.mma(acc, a, b)
        sample.store(acc, tisa.base(C) + 2 * row, 2, rows, 2)


class SymbolicContractionTest(unittest.TestCase):
    def test_output_coordinates_and_loop_carried_scratch(self):
        verifier = tisa.ScheduleVerifier()
        with patch(
            "tisa.verifier.schedule_verifier.prove",
            side_effect=AssertionError("fixed-shape proof"),
        ):
            self.assertTrue(verifier.verify(affine_tiles))
        for m in (1, 2, 3):
            self.assertTrue(verifier.verify(affine_tiles, shape={"M": m}))


(K,) = tisa.dims("K")


@tisa.state
class DotState:
    memory: tisa.i8[96]
    scratch: tisa.i8[2, 1, 2]
    acc: tisa.i32[1]
    words: tisa.i32[1]


dot_isa = tisa.ISA("dot", state=DotState)


@dot_isa.instruction
def load(slot: tisa.u16, start: tisa.u16, count: tisa.u16):
    tisa.requires(slot < 2, count <= 2, start + count <= 96)
    s = tisa.get_state()
    s.scratch.next[slot] = tisa.pad_tile(s.memory[start : start + count], 1, 2)


@dot_isa.instruction
def clear(dst: tisa.u16):
    tisa.requires(dst < 1)
    s = tisa.get_state()
    s.acc.next[dst] = tisa.scalar(0)


@dot_isa.instruction
def update(lhs: tisa.u16, rhs: tisa.u16):
    tisa.requires(lhs < 2, rhs < 2)
    s = tisa.get_state()
    s.acc.next[0] = tisa.cast(
        s.acc[0] + tisa.dot_int(s.scratch[lhs], s.scratch[rhs]),
        dtype="i32",
        overflow="wrap",
    )


@dot_isa.instruction
def store(dst: tisa.u16):
    tisa.requires(dst < 1)
    s = tisa.get_state()
    s.words.next[dst] = s.acc[0]


@tisa.portable_contract("test.symbolic_dot")
def dot(A: tisa.i8[K], B: tisa.i8[K], *, total: tisa.i32[()]):
    tisa.ensure(
        total[()] == tisa.cast(sum(A[i] * B[i] for i in range(K)), dtype=total.dtype)
    )


@dot_isa.schedule(implements=dot)
def reverse(A, B, *, total):
    (k,) = A.shape
    s = tisa.get_state()
    tisa.place(A, B, in_bank=s.memory)
    tisa.place(total, in_bank=s.words)
    tisa.may_overwrite(s.scratch, s.acc)
    dot_isa.clear(0)
    for i in range(k - 1, -1, -1):
        dot_isa.load(0, tisa.base(A) + i, 1)
        dot_isa.load(1, tisa.base(B) + i, 1)
        dot_isa.update(0, 1)
    dot_isa.store(tisa.base(total))


@dot_isa.schedule(implements=dot)
def tiled(A, B, *, total):
    (k,) = A.shape
    s = tisa.get_state()
    tisa.place(A, B, in_bank=s.memory)
    tisa.place(total, in_bank=s.words)
    tisa.may_overwrite(s.scratch, s.acc)
    dot_isa.clear(0)
    for i in tisa.named(range(0, k, 2), "tiles"):
        count = min(2, k - i)
        dot_isa.load(0, tisa.base(A) + i, count)
        dot_isa.load(1, tisa.base(B) + i, count)
        dot_isa.update(1, 0)
    dot_isa.store(tisa.base(total))


class SymbolicDotTest(unittest.TestCase):
    def setUp(self):
        self.verifier = tisa.ScheduleVerifier()

    def test_dot_with_symbolic_shape_and_reused_scratch(self):
        loop, store = reverse.body[-2:]
        forward = replace(
            reverse,
            name="forward",
            body=(
                *reverse.body[:-2],
                replace(loop, start=Constant(0), stop=Name("K"), step=Constant(1)),
                store,
            ),
        )
        for schedule in (forward, reverse, tiled):
            with (
                self.subTest(schedule=schedule.name),
                patch(
                    "tisa.verifier.schedule_verifier.prove",
                    side_effect=AssertionError("fixed-shape proof"),
                ),
            ):
                self.assertTrue(self.verifier.verify(schedule))
            for k in (1, 2, 3, 5):
                self.assertTrue(self.verifier.verify(schedule, shape={"K": k}))

    def assert_counterexample_replays(self, schedule):
        with self.assertRaisesRegex(ValueError, "counterexample at total") as result:
            self.verifier.verify(schedule)
        shape, inputs = re.search(
            r"shape=(\{.*?\}).*inputs=(\{.*\})", str(result.exception)
        ).groups()
        with self.assertRaisesRegex(ValueError, "violates"):
            self.verifier.test(
                schedule, shape=ast.literal_eval(shape), inputs=ast.literal_eval(inputs)
            )

    def test_stale_weight(self):
        loop, store = reverse.body[-2:]
        load_a, load_b, mac = loop.body
        slot, _, count = load_b.operands
        last_weight = Binary(
            Call("base", (Name("B"),)), "+", Binary(Name("K"), "-", Constant(1))
        )
        load_b = replace(load_b, operands=(slot, last_weight, count))
        stale = replace(
            reverse,
            body=(*reverse.body[:-2], load_b, replace(loop, body=(load_a, mac)), store),
        )
        self.assert_counterexample_replays(stale)

    def test_later_reset_discards_earlier_contributions(self):
        loop, store = reverse.body[-2:]
        reset = reverse.body[-3]
        broken = replace(
            reverse,
            body=(*reverse.body[:-2], replace(loop, body=(reset, *loop.body)), store),
        )
        self.assert_counterexample_replays(broken)

    def test_missing_tail(self):
        loop, store = tiled.body[-2:]
        broken = replace(
            tiled, body=(*tiled.body[:-2], replace(loop, stop=Constant(1)), store)
        )
        self.assert_counterexample_replays(broken)

    def test_duplicate_contribution_leaves_fragment(self):
        loop, store = reverse.body[-2:]
        broken = replace(
            reverse,
            body=(
                *reverse.body[:-2],
                replace(loop, body=(*loop.body, loop.body[-1])),
                store,
            ),
        )
        with self.assertRaisesRegex(VerificationInconclusive, "repeat an input pair"):
            self.verifier.verify(broken)


if __name__ == "__main__":
    unittest.main()
