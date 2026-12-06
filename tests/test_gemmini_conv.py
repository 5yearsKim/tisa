import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import tisa
from examples.gemmini.goal import conv2d
from examples.gemmini.hardware_mapping import chip, gemmini, gemmini_timing, mapping
from examples.gemmini.schedule import conv2d_weight_stationary
from tisa.instructions.simulation import Simulation
from tisa.nodes import Constant
from tisa.schedules.definition import Invocation, Loop, Overwrite
from tisa.schedules.evaluation import expand_schedule, place_tensors


class GemminiConvTest(unittest.TestCase):
    def test_overlapping_windows_and_saturated_store(self):
        shape = dict(H=3, W=4, K=2, OH=2, OW=3)
        schedule = conv2d_weight_stationary
        gemmini_hw = gemmini.map_hardware(chip, mapping=mapping, timing=gemmini_timing)
        selected = gemmini_hw.select(conv2d, shape=shape).winner
        self.assertIs(selected.schedule, schedule)
        self.assertEqual(selected.estimate.by_instruction["loop_conv_ws"].count, 6)
        self.assertEqual(selected.estimate.cycles, 180)
        fields = gemmini.state.__tisa_fields__
        placements = place_tensors(schedule, shape, fields)
        execution = Simulation(fields)
        image = [-128, -100, 1, 0, -128, 2, -3, 5, 127, 100, 22, -99]
        kernel = [1, -2, 1, 2]
        for name, data in (("X", image), ("F", kernel)):
            base = placements[name].base
            execution.banks["dram_i8"][base : base + len(data)] = data
        for name, args in expand_schedule(schedule, shape, fields, placements):
            execution.execute(gemmini._instructions[name], args)
        expected = []
        for row in range(2):
            for col in range(3):
                total = sum(
                    image[(row + i) * 4 + col + j] * kernel[2 * i + j]
                    for i in range(2)
                    for j in range(2)
                )
                expected.append(min(127, max(-128, total)))
        self.assertIn(-128, expected)
        self.assertIn(127, expected)
        self.assertEqual(
            placements["Y"].read(execution.banks["dram_i8"]),
            [expected[:3], expected[3:]],
        )

        with TemporaryDirectory() as directory:
            path = Path(directory) / "conv.c"
            schedule.export(path, shape=shape)
            c = path.read_text()
        self.assertIn("const int8_t *X, const int8_t *F, int8_t *Y", c)
        functions = [
            line.split(", k_LOOP_")[1].split(")")[0]
            for line in c.splitlines()
            if "ROCC_INSTRUCTION_RS1_RS2" in line
        ]
        self.assertEqual(
            functions, ([f"CONV_WS_CONFIG_{i}" for i in range(1, 7)] + ["CONV_WS"]) * 6
        )
        self.assertIn("((const uint8_t *)X + 6), k_LOOP_CONV_WS_CONFIG_6", c)
        self.assertIn("((uint8_t *)Y + 5), k_LOOP_CONV_WS_CONFIG_5", c)

    def test_latest_configuration_is_used_at_launch(self):
        execution = Simulation(gemmini.state)
        instructions = gemmini._instructions
        data = execution.banks["dram_i8"]
        data[:8] = [1, 2, 3, 4, 1, 0, -1, 2]
        execution.execute(instructions["loop_conv_ws_config_5"], (0, 8))
        execution.execute(instructions["loop_conv_ws_config_5"], (4, 9))
        execution.execute(instructions["loop_conv_ws_config_6"], (0,))
        execution.execute(instructions["loop_conv_ws_config_1"], (2, 1, 1))
        execution.execute(instructions["loop_conv_ws_config_2"], (1, 1))
        execution.execute(instructions["loop_conv_ws_config_3"], (2, 2))
        execution.execute(instructions["loop_conv_ws_config_4"], (1,))
        with self.assertRaisesRegex(ValueError, "operands must satisfy"):
            execution.execute(instructions["loop_conv_ws"], ())
        execution.execute(instructions["loop_conv_ws_config_2"], (2, 1))
        execution.execute(instructions["loop_conv_ws"], ())
        self.assertEqual(data[8:10], [1, 6])

    def test_loop_cannot_preserve_live_accumulator(self):
        schedule = conv2d_weight_stationary
        body = tuple(
            replace(
                stmt,
                locations=tuple(loc for loc in stmt.locations if loc.name != "acc"),
            )
            if isinstance(stmt, Overwrite)
            else stmt
            for stmt in schedule.body
        )
        with self.assertRaisesRegex(ValueError, r"counterexample at \$acc"):
            tisa.ScheduleVerifier().verify(
                replace(schedule, body=body), shape=dict(H=2, W=2, K=2, OH=1, OW=1)
            )

    def test_missing_configuration_and_cross_tensor_read(self):
        schedule = conv2d_weight_stationary
        shape = dict(H=3, W=3, K=2, OH=2, OW=2)
        outer = schedule.body[-1]
        (inner,) = outer.body
        self.assertIsInstance(inner, Loop)

        def with_calls(calls):
            return replace(
                schedule,
                body=(
                    *schedule.body[:-1],
                    replace(outer, body=(replace(inner, body=tuple(calls)),)),
                ),
            )

        missing = with_calls(c for c in inner.body if c.name != "loop_conv_ws_config_4")
        with self.assertRaisesRegex(ValueError, "loop_conv_ws.*counterexample"):
            tisa.ScheduleVerifier().verify(missing, shape=shape)
        # A window beginning at the final byte of X reaches the adjacent F tensor.
        crosses = with_calls(
            Invocation(c.name, (Constant(8),))
            if c.name == "loop_conv_ws_config_6"
            else c
            for c in inner.body
        )
        with TemporaryDirectory() as temp:
            path = Path(temp) / "conv.c"
            with self.assertRaisesRegex(ValueError, "crosses a tensor boundary"):
                crosses.export(path, shape=shape)
            self.assertFalse(path.exists())

    def test_pointwise_kernel_and_unsupported_tiles(self):
        gemmini_hw = gemmini.map_hardware(chip, mapping=mapping, timing=gemmini_timing)
        for h, w, k, fits in [
            (1, 1, 1, True),
            (3, 5, 1, True),
            (5, 5, 2, False),
            (3, 3, 3, False),
        ]:
            shape = dict(H=h, W=w, K=k, OH=h - k + 1, OW=w - k + 1)
            self.assertEqual(
                gemmini_hw.select(conv2d, shape=shape).winner is not None, fits
            )
