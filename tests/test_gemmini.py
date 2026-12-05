import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import tisa
from examples.gemmini.export import write_gemmini_asm, write_gemmini_c
from examples.gemmini.lowering import Compute, MoveIn, MoveOut, Pointer, Preload, Tile, lower_gemmini
from examples.gemmini.run import chip, gemmini, mapping
from examples.gemmini.schedule import matmul_weight_stationary
from examples.gemmini.state import ACC, ACCUMULATE, GARBAGE
from tisa.instructions.simulation import Simulation
from tisa.nodes import Call, Constant, Name
from tisa.schedules.definition import Invocation, Loop, Overwrite, StateFieldReference


schedule_verifier = tisa.ScheduleVerifier()


class GemminiTest(unittest.TestCase):
    def test_lowering_tracks_partial_tiles_and_host_byte_offsets(self):
        commands = lower_gemmini(matmul_weight_stationary, shape={"M": 3, "K": 3, "N": 3})
        self.assertIn(MoveIn(Pointer("B", 8), Tile(2, 1, 1), 1), commands)
        self.assertIn(MoveIn(Pointer("A", 8), Tile(0, 1, 1), 0), commands)
        self.assertEqual(commands[-1], MoveOut(Pointer("C", 32), Tile(0xa0000004, 1, 1)))
        last_preload = Preload(Tile(0xffffffff, 1, 1), Tile(0xc0000004, 1, 1))
        last_compute = Compute(Tile(0, 1, 1), Tile(0xffffffff, 1, 1), reuse_weights=True)
        index = commands.index(last_preload)
        self.assertEqual(commands[index + 1], last_compute)

    def test_export_uses_preload_fields_at_issue(self):
        # Load a full B tile, stage only its last row, then load A.
        instructions = (
            Invocation("config_mvin", (Constant(2), Constant(0))),
            Invocation("mvin", (Call("base", (Name("B"),)), *map(Constant, (1, 2, 2, 0)))),
            Invocation("matmul_preload", tuple(map(Constant, (3, 1, 2, ACC + 1, 1, 1)))),
            Invocation("mvin", (Call("base", (Name("A"),)), *map(Constant, (0, 1, 1, 0)))),
            Invocation("matmul_compute_preloaded", (Constant(0), Constant(1))),
        )
        schedule = replace(matmul_weight_stationary, body=instructions)
        commands = lower_gemmini(schedule, shape={"M": 2, "K": 2, "N": 2})
        self.assertEqual(commands[-3], Preload(Tile(3, 1, 2), Tile(ACC + 1, 1, 1)))
        self.assertIsInstance(commands[-2], MoveIn)
        self.assertIsInstance(commands[-1], Compute)

    def test_write_both_formats_from_one_lowering(self):
        commands = lower_gemmini(matmul_weight_stationary, shape={"M": 1, "K": 2, "N": 1})
        with TemporaryDirectory() as work:
            c, asm = Path(work) / "kernel.c", Path(work) / "kernel.S"
            write_gemmini_c(commands, c)
            write_gemmini_asm(commands, asm)
            source, assembly = c.read_text(), asm.read_text()
        self.assertIn("gemmini_extended_preload(0x2, 0x80000000, 1, 2, 1, 1)", source)
        self.assertIn("li t0, 0x2000100000002\n    li t1, 0x1000180000000\n"
                      "    .insn r 0x7b, 3, 6, x0, t0, t1", assembly)
        self.assertIn("addi t0, a1, 0", assembly)
        self.assertIn("addi t0, a2, 0", assembly)
        self.assertIn("fence\n    ret", assembly)

    def test_partial_tiles_and_weight_reuse(self):
        shape = {"M": 3, "K": 3, "N": 3}
        self.assertTrue(schedule_verifier.verify(matmul_weight_stationary, shape=shape))
        target = gemmini.map_hardware(chip, mapping=mapping)
        estimate = target.build(matmul_weight_stationary, shape=shape)
        self.assertEqual(estimate.cycles, 225)
        self.assertEqual(
            {name: (cost.count, cost.cycles) for name, cost in estimate.by_instruction.items()},
            {
                "config_mvin": (2, 2),
                "mvin": (12, 54),
                "matmul_preload": (8, 82),
                "matmul_compute_preloaded": (4, 45),
                "matmul_compute_accumulated": (4, 28),
                "mvout": (4, 14),
            },
        )

    def test_mvin_requires_configured_channel_strides(self):
        shape = {"M": 3, "K": 2, "N": 4}
        self.assertTrue(schedule_verifier.verify(matmul_weight_stationary, shape=shape))
        target = gemmini.map_hardware(chip, mapping=mapping)
        self.assertEqual(target.build(matmul_weight_stationary, shape=shape)
                         .by_instruction["config_mvin"].count, 2)

        body = self._without_instruction(matmul_weight_stationary.body, "config_mvin")
        broken = replace(matmul_weight_stationary, body=body)
        with self.assertRaisesRegex(ValueError, r"mvin.*counterexample.*load_stride\[1\]"):
            schedule_verifier.verify(broken, shape=shape)
        with self.assertRaisesRegex(ValueError, r"mvin.*no known value for register load_stride\[1\]"):
            target.build(broken, shape=shape)

    def test_verifier_requires_preload_and_accumulation(self):
        for name in ("matmul_preload", "matmul_compute_accumulated"):
            with self.subTest(instruction=name):
                body = self._without_instruction(matmul_weight_stationary.body, name)
                broken = replace(matmul_weight_stationary, body=body)
                with self.assertRaisesRegex(ValueError, "counterexample"):
                    schedule_verifier.verify(broken, shape={"M": 3, "K": 3, "N": 1})

    def test_selected_and_retained_weights(self):
        initial = Simulation(gemmini.state)
        b1 = [2, 3, 4, 5]
        b2 = [-1, 6, 7, 0]
        initial.banks["spad"][:12] = [1, 0, 0, 1] + b1 + b2
        instructions = gemmini._instructions
        initial.execute(instructions["matmul_preload"], (2, 2, 2, ACC, 2, 2))
        initial.banks["spad"][4:8] = [0] * 4
        initial.execute(instructions["matmul_compute_preloaded"], (0, 2))
        self.assertEqual(initial.banks["acc"][:4], b1)
        initial.execute(instructions["matmul_preload"], (4, 2, 2, ACC + 2, 2, 2))
        self.assertEqual(initial.banks["weights"], b1)
        self.assertEqual(initial.banks["preload_weights"], b2)

        for command, expected in (("matmul_compute_preloaded", b2),
                                  ("matmul_compute_accumulated", b1)):
            with self.subTest(command=command):
                execution = Simulation(initial.fields)
                execution.banks = {name: values.copy() for name, values in initial.banks.items()}
                execution.execute(instructions[command], (0, 2))
                self.assertEqual(execution.banks["acc"][4:8], expected)
                self.assertEqual(execution.banks["weights"], expected)

    def test_preload_partial_rows_and_discard(self):
        execution = Simulation(gemmini.state)
        instructions = gemmini._instructions
        execution.banks["spad"][:6] = [1, 0, 0, 1, 5, 7]
        # Source row 2 contains [5, 7]. Only the first column is requested.
        execution.execute(instructions["matmul_preload"], (2, 1, 1, ACC + 1, 2, 1))
        self.assertEqual(execution.banks["preload_weights"], [5, 0, 0, 0])
        execution.execute(instructions["matmul_compute_preloaded"], (0, 2))
        self.assertEqual(execution.banks["acc"][:6], [1, 1, 5, 1, 0, 1])

        execution.execute(instructions["matmul_preload"], (GARBAGE, 2, 2, GARBAGE, 2, 2))
        execution.written.clear()
        execution.execute(instructions["matmul_compute_preloaded"], (0, 2))
        self.assertEqual(execution.banks["weights"], [0] * 4)
        self.assertFalse(any(bank == "acc" for bank, _ in execution.written))
        with self.assertRaises(ValueError):
            execution.execute(instructions["matmul_compute_preloaded"], (0, 2))

    def test_preload_bit_controls_both_compute_commands(self):
        shape = {"M": 1, "K": 1, "N": 1}
        for command in ("matmul_compute_preloaded", "matmul_compute_accumulated"):
            def single_tile(dst_addr):
                banks = (
                    "load_stride", "spad", "preload_weights", "weights", "acc",
                    "output_row", "output_rows", "output_cols", "output_mode", "accumulate",
                )
                body = (
                    Overwrite(tuple(map(StateFieldReference, banks))),
                    Invocation("config_mvin", (Constant(1), Constant(0))),
                    Invocation("mvin", (Call("base", (Name("A"),)), *map(Constant, (0, 1, 1, 0)))),
                    Invocation("mvin", (Call("base", (Name("B"),)), *map(Constant, (1, 1, 1, 0)))),
                    Invocation("matmul_preload", tuple(map(Constant, (2, 1, 1, GARBAGE, 1, 1)))),
                    Invocation("matmul_compute_preloaded", (Constant(0), Constant(1))),
                    Invocation("matmul_preload", tuple(map(Constant, (2, 1, 1, dst_addr, 1, 1)))),
                    Invocation(command, (Constant(0), Constant(1))),
                    Invocation("mvout", tuple(map(Constant, (0, 4, 0, 1, 1)))),
                )
                return replace(matmul_weight_stationary, body=body)

            with self.subTest(command=command):
                self.assertTrue(schedule_verifier.verify(single_tile(ACC), shape=shape))
                with self.assertRaisesRegex(ValueError, r"counterexample at C\[0,0\].*acc\[0\]"):
                    schedule_verifier.verify(single_tile(ACC | ACCUMULATE), shape=shape)
                with self.assertRaisesRegex(ValueError, r"matmul_preload.*operands must satisfy"):
                    schedule_verifier.verify(single_tile(ACC + 8), shape=shape)

    @staticmethod
    def _without_instruction(body, name):
        return tuple(
            replace(stmt, body=GemminiTest._without_instruction(stmt.body, name))
            if isinstance(stmt, Loop) else stmt
            for stmt in body if not isinstance(stmt, Invocation) or stmt.name != name
        )
