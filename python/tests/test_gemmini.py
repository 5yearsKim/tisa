import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import tisa
from examples.gemmini.export import write_gemmini_asm, write_gemmini_c
from examples.gemmini.lowering import Compute, MoveIn, MoveOut, Pointer, Preload, Tile, lower_gemmini
from examples.gemmini.run import chip, gemmini, mapping
from examples.gemmini.schedule import matmul_weight_stationary
from tisa.schedules.definition import Invocation, Loop, Overwrite
from tisa.simulation import Simulation
from tisa.state_layout import get_state_fields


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
        self.assertTrue(tisa.check_schedule(matmul_weight_stationary, shape=shape))
        target = gemmini.map_hardware(chip, mapping=mapping)
        estimate = target.build(matmul_weight_stationary, shape=shape)
        self.assertEqual(estimate.cycles, 138)
        self.assertEqual(
            {name: (cost.count, cost.cycles) for name, cost in estimate.by_instruction.items()},
            {
                "config_mvin": (2, 2),
                "mvin": (12, 54),
                "matmul_preload": (4, 8),
                "matmul_compute_preloaded": (4, 48),
                "matmul_compute_accumulated": (4, 12),
                "mvout": (4, 14),
            },
        )

    def test_mvin_requires_configured_channel_strides(self):
        shape = {"M": 3, "K": 2, "N": 4}
        self.assertTrue(tisa.check_schedule(matmul_weight_stationary, shape=shape))
        target = gemmini.map_hardware(chip, mapping=mapping)
        self.assertEqual(target.build(matmul_weight_stationary, shape=shape)
                         .by_instruction["config_mvin"].count, 2)

        body = self._without_instruction(matmul_weight_stationary.body, "config_mvin")
        broken = replace(matmul_weight_stationary, body=body)
        with self.assertRaisesRegex(ValueError, r"mvin.*counterexample.*load_stride\[1\]"):
            tisa.check_schedule(broken, shape=shape)
        with self.assertRaisesRegex(ValueError, r"mvin.*no known value for register load_stride\[1\]"):
            target.build(broken, shape=shape)

    def test_verifier_requires_preload_and_accumulation(self):
        for name in ("matmul_preload", "matmul_compute_accumulated"):
            with self.subTest(instruction=name):
                body = self._without_instruction(matmul_weight_stationary.body, name)
                broken = replace(matmul_weight_stationary, body=body)
                with self.assertRaisesRegex(ValueError, "counterexample"):
                    tisa.check_schedule(broken, shape={"M": 3, "K": 3, "N": 1})

    def test_selected_and_retained_weights(self):
        initial = Simulation(get_state_fields(gemmini.state))
        b1 = [2, 3, 4, 5]
        b2 = [-1, 6, 7, 0]
        initial.banks["spad"][:12] = [1, 0, 0, 1] + b1 + b2
        instructions = gemmini._instructions
        initial.execute(instructions["matmul_preload"], (1, 0))
        initial.execute(instructions["matmul_compute_preloaded"], (0, 0))
        initial.execute(instructions["matmul_preload"], (2, 0))
        self.assertEqual(initial.banks["weights"], b1)

        for command, expected in (("matmul_compute_preloaded", b2),
                                  ("matmul_compute_accumulated", b1)):
            with self.subTest(command=command):
                execution = Simulation(initial.fields)
                execution.banks = {name: values.copy() for name, values in initial.banks.items()}
                execution.execute(instructions[command], (0, 1))
                self.assertEqual(execution.banks["acc"][4:8], expected)
                self.assertEqual(execution.banks["weights"], expected)

    def test_preload_bit_controls_both_compute_commands(self):
        shape = {"M": 1, "K": 1, "N": 1}
        for command in ("matmul_compute_preloaded", "matmul_compute_accumulated"):
            def single_tile(bit):
                body = (
                    Overwrite(("$load_stride", "$spad", "$weights", "$acc", "$accumulate", "$preload_b")),
                    Invocation("config_mvin", ("1", "0")),
                    Invocation("mvin", ("base(A)", "0", "1", "1", "0")),
                    Invocation("mvin", ("base(B)", "1", "1", "1", "0")),
                    Invocation("matmul_preload", ("1", "0")),
                    Invocation("matmul_compute_preloaded", ("0", "1")),
                    Invocation("matmul_preload", ("1", str(bit))),
                    Invocation(command, ("0", "0")),
                    Invocation("mvout", ("0", "4", "0", "1", "1")),
                )
                return replace(matmul_weight_stationary, body=body)

            with self.subTest(command=command):
                self.assertTrue(tisa.check_schedule(single_tile(0), shape=shape))
                with self.assertRaisesRegex(ValueError, r"counterexample at C\[0,0\].*acc\[0\]"):
                    tisa.check_schedule(single_tile(1), shape=shape)
                with self.assertRaisesRegex(ValueError, r"matmul_preload.*accumulate <= 1"):
                    tisa.check_schedule(single_tile(2), shape=shape)

    @staticmethod
    def _without_instruction(body, name):
        return tuple(
            replace(stmt, body=GemminiTest._without_instruction(stmt.body, name))
            if isinstance(stmt, Loop) else stmt
            for stmt in body if not isinstance(stmt, Invocation) or stmt.name != name
        )
