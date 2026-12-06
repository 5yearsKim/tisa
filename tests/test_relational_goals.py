import unittest
from dataclasses import replace

import tisa
from tisa.nodes import Constant
from tisa.schedules.definition import Invocation


schedule_verifier = tisa.ScheduleVerifier()


N, = tisa.dims("N")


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


@tisa.portable_goal("test.sum_and_count")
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


@tisa.portable_goal("test.argmax")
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


class RelationalGoalTest(unittest.TestCase):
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
        @tisa.portable_goal("test.select")
        def select(X: tisa.i32[2], pos: tisa.i32[()], *, index: tisa.i32[()], Y: tisa.i32[2]):
            tisa.requires(0 <= pos[()] < 2)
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
        with self.assertRaisesRegex(ValueError, "goal reads outside"):
            schedule_verifier.verify(bad)

    def test_select_multi_output_schedule_across_banks(self):
        @tisa.state
        class MixedState:
            bytes: tisa.i8[4]
            words: tisa.i32[1]

        mixed = tisa.ISA("mixed", state=MixedState)

        @tisa.portable_goal("test.copy_and_count")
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
        @tisa.portable_goal("test.pick")
        def pick(X: tisa.i32[2], pos: tisa.i32[()], *, value: tisa.i32[()]):
            tisa.ensure(value[()] == X[pos[()]])

        @isa.schedule(implements=pick)
        def pick_first(X, pos, *, value):
            s = tisa.get_state()
            tisa.place(X, pos, in_bank=s.data)
            tisa.place(value, in_bank=s.data)
            isa.copy(tisa.base(value), tisa.base(X))

        with self.assertRaisesRegex(ValueError, "goal reads outside"):
            schedule_verifier.test(pick_first, inputs={"X": [0, 0], "pos": -1})
        with self.assertRaisesRegex(ValueError, "goal reads outside.*counterexample"):
            schedule_verifier.verify(pick_first)
