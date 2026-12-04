import unittest
from dataclasses import replace

import tisa
from examples.gemmini.run import chip, gemmini, mapping
from examples.gemmini.schedule import matmul_weight_stationary
from tisa.schedules.definition import Invocation, Loop, Overwrite
from tisa.simulation import Simulation
from tisa.state_layout import get_state_fields


class GemminiTest(unittest.TestCase):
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
