"""Gemmini execution semantics, matmul and convolution schedules, and C export."""

import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import tisa
from examples.gemmini.goal import conv2d
from examples.gemmini.hardware_mapping import chip, gemmini, gemmini_timing, mapping
from examples.gemmini.schedule import conv2d_weight_stationary, matmul_weight_stationary
from examples.gemmini.state import ACC, ACCUMULATE, GARBAGE
from tisa.instructions.simulation import Simulation
from tisa.nodes import Call, Constant, Name
from tisa.schedules.definition import Invocation, Loop, Overwrite, StateFieldReference
from tisa.schedules.evaluation import expand_schedule, place_tensors

schedule_verifier = tisa.ScheduleVerifier()


class GemminiTest(unittest.TestCase):
    def test_cli_compares_generated_schedules_and_exports_the_requested_one(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "columns.c"
            report = subprocess.run(
                [
                    sys.executable, "-m", "examples.gemmini.run", "--compare",
                    "--shape", "3", "3", "3", "--schedule", "matmul_output_by_column",
                    "--emit-c", str(output),
                ], capture_output=True, text=True, check=True,
            ).stdout
            source = output.read_text()

        self.assertIn("Using Gemmini engine timings", report)
        self.assertIn("matmul_output_stationary: 264 estimated cycles, 16 tile loads", report)
        self.assertIn("matmul_output_by_column: 264 estimated cycles, 16 tile loads", report)
        self.assertIn("matmul_reuse_weights: 250 estimated cycles, 12 tile loads", report)
        self.assertIn("Verified matmul_output_by_column", report)
        # Column-first traversal stores the lower-left tile before the upper-right.
        stores = [line for line in source.splitlines() if "gemmini_extended_mvout" in line]
        self.assertIn("((uint8_t *)C + 24)", stores[1])
        self.assertIn("((uint8_t *)C + 8)", stores[2])

    def test_export_uses_the_schedules_goal_signature(self):
        @gemmini.goal
        def square_value(X: tisa.i8[1], *, Y: tisa.i32[1]):
            tisa.ensure(Y[0] == X[0] * X[0])

        @gemmini.schedule(implements=square_value)
        def square_kernel(X, *, Y):
            s = tisa.get_state()
            tisa.place(X, in_bank=s.dram_i8)
            tisa.place(Y, in_bank=s.dram_i32)
            a, b, c = s.spad[0], s.spad[1], s.acc[0]
            tisa.may_overwrite(
                a, b, c, s.load_stride, s.weights, s.preload_weights,
                s.output_row, s.output_rows, s.output_cols, s.output_mode, s.accumulate,
            )
            gemmini.config_mvin(1, 0)
            gemmini.mvin(tisa.base(X), a, 1, 1, 0)
            gemmini.mvin(tisa.base(X), b, 1, 1, 0)
            gemmini.matmul_preload(2, 1, 1, ACC, 1, 1)
            gemmini.matmul_compute_preloaded(a, 1, rows=1, cols=1)
            gemmini.mvout(4 * tisa.base(Y), 4, c, 1, 1)

        self.assertTrue(schedule_verifier.verify(square_kernel, shape={}))
        with TemporaryDirectory() as work:
            path = Path(work) / "square.c"
            square_kernel.export(path, shape={})
            source = path.read_text()
        self.assertIn("void square_kernel(const int8_t *X, int32_t *Y)", source)
        self.assertIn("move_in(((const uint8_t *)X + 0), 2, 1, 1, 0);", source)
        self.assertIn("gemmini_extended_mvout(((uint8_t *)Y + 0),", source)

    def test_c_templates_track_partial_tiles_and_host_byte_offsets(self):
        shape = {"M": 3, "K": 3, "N": 3}
        with TemporaryDirectory() as work:
            path = Path(work) / "kernel.c"
            matmul_weight_stationary.export(path, shape=shape, symbol="test_kernel")
            source = path.read_text()
        self.assertIn("void test_kernel(", source)
        self.assertIn("move_in(((const uint8_t *)B + 8), 2, 1, 1, 1);", source)
        self.assertIn("move_in(((const uint8_t *)A + 8), 0, 1, 1, 0);", source)
        self.assertIn("gemmini_extended_mvout(((uint8_t *)C + 32), (0xa0000000u | 4), 1, 1);", source)
        self.assertIn(
            "gemmini_extended_preload(4294967295, 3221225476, 1, 1, 1, 1);\n"
            "    gemmini_extended_compute_accumulated(0, GARBAGE_ADDR, 1, 1, 1, 1);",
            source,
        )
        self.assertIn("if (store_stride != 12) {\n        gemmini_config_st(12);", source)

    def test_export_uses_preload_fields_at_issue(self):
        # Load a full B tile, stage only its last row, then load A.
        instructions = (
            Invocation("config_mvin", (Constant(2), Constant(0))),
            Invocation("mvin", (Call("base", (Name("B"),)), *map(Constant, (1, 2, 2, 0)))),
            Invocation("matmul_preload", tuple(map(Constant, (3, 1, 2, ACC + 1, 1, 1)))),
            Invocation("mvin", (Call("base", (Name("A"),)), *map(Constant, (0, 1, 1, 0)))),
            Invocation("matmul_compute_preloaded", tuple(map(Constant, (0, 1, 1, 1)))),
        )
        schedule = replace(matmul_weight_stationary, body=instructions)
        shape = {"M": 2, "K": 2, "N": 2}
        with TemporaryDirectory() as work:
            path = Path(work) / "kernel.c"
            schedule.export(path, shape=shape)
            source = path.read_text()
        self.assertIn(
            "gemmini_extended_preload(3, 2147483649, 2, 1, 1, 1);\n"
            "    move_in(((const uint8_t *)A + 0), 0, 1, 1, 0);\n"
            "    gemmini_extended_compute_preloaded(0, GARBAGE_ADDR, 1, 1, 1, 1);",
            source,
        )

    def test_export_full_and_partial_tile(self):
        for size in (1, 2):
            shape = {"M": size, "K": 2, "N": size}
            with TemporaryDirectory() as work:
                path = Path(work) / "kernel.c"
                matmul_weight_stationary.export(path, shape=shape)
                source = path.read_text()
            self.assertIn(
                f"gemmini_extended_compute_preloaded(0, GARBAGE_ADDR, 2, {size}, {size}, {size});",
                source,
            )

    def test_partial_tiles_and_weight_reuse(self):
        shape = {"M": 3, "K": 3, "N": 3}
        self.assertTrue(schedule_verifier.verify(matmul_weight_stationary, shape=shape))
        gemmini_hw = gemmini.map_hardware(chip, mapping=mapping, timing=gemmini_timing)
        estimate = gemmini_hw.build(matmul_weight_stationary, shape=shape)
        self.assertEqual(estimate.cycles, 250)
        self.assertEqual(
            {name: (cost.count, cost.cycles) for name, cost in estimate.by_instruction.items()},
            {
                "config_mvin": (2, 2),
                "mvin": (12, 246),
                "matmul_preload": (8, 0),
                "matmul_compute_preloaded": (4, 40),
                "matmul_compute_accumulated": (4, 40),
                "mvout": (4, 10),
            },
        )

    def test_mvin_requires_configured_channel_strides(self):
        shape = {"M": 3, "K": 2, "N": 4}
        self.assertTrue(schedule_verifier.verify(matmul_weight_stationary, shape=shape))
        gemmini_hw = gemmini.map_hardware(chip, mapping=mapping, timing=gemmini_timing)
        estimate = gemmini_hw.build(matmul_weight_stationary, shape=shape)
        self.assertEqual(estimate.by_instruction["config_mvin"].count, 2)

        body = self._without_instruction(matmul_weight_stationary.body, "config_mvin")
        broken = replace(matmul_weight_stationary, body=body)
        with self.assertRaisesRegex(ValueError, r"mvin.*counterexample.*load_stride\[1\]"):
            schedule_verifier.verify(broken, shape=shape)
        with self.assertRaisesRegex(ValueError, r"mvin.*no known value for register load_stride\[1\]"):
            gemmini_hw.build(broken, shape=shape)

    def test_verifier_requires_preload_and_accumulation(self):
        for name in ("matmul_preload", "matmul_compute_accumulated"):
            with self.subTest(instruction=name):
                body = self._without_instruction(matmul_weight_stationary.body, name)
                broken = replace(matmul_weight_stationary, body=body)
                with self.assertRaisesRegex(ValueError, "counterexample"):
                    schedule_verifier.verify(broken, shape={"M": 3, "K": 3, "N": 1})

    def test_compute_dimensions_must_match_preload(self):
        execution = Simulation(gemmini.state)
        instructions = gemmini._instructions
        execution.execute(instructions["matmul_preload"], (2, 2, 2, ACC, 2, 2))
        with self.assertRaisesRegex(ValueError, "operands must satisfy"):
            execution.execute(instructions["matmul_compute_preloaded"], (0, 2, 1, 2))

    def test_selected_and_retained_weights(self):
        initial = Simulation(gemmini.state)
        b1 = [2, 3, 4, 5]
        b2 = [-1, 6, 7, 0]
        initial.banks["spad"][:12] = [1, 0, 0, 1] + b1 + b2
        instructions = gemmini._instructions
        initial.execute(instructions["matmul_preload"], (2, 2, 2, ACC, 2, 2))
        initial.banks["spad"][4:8] = [0] * 4
        initial.execute(instructions["matmul_compute_preloaded"], (0, 2, 2, 2))
        self.assertEqual(initial.banks["acc"][:4], b1)
        initial.execute(instructions["matmul_preload"], (4, 2, 2, ACC + 2, 2, 2))
        self.assertEqual(initial.banks["weights"], b1)
        self.assertEqual(initial.banks["preload_weights"], b2)

        for command, expected in (("matmul_compute_preloaded", b2),
                                  ("matmul_compute_accumulated", b1)):
            with self.subTest(command=command):
                execution = Simulation(initial.fields)
                execution.banks = {name: values.copy() for name, values in initial.banks.items()}
                execution.execute(instructions[command], (0, 2, 2, 2))
                self.assertEqual(execution.banks["acc"][4:8], expected)
                self.assertEqual(execution.banks["weights"], expected)

    def test_preload_partial_rows_and_discard(self):
        execution = Simulation(gemmini.state)
        instructions = gemmini._instructions
        execution.banks["spad"][:6] = [1, 0, 0, 1, 5, 7]
        # Source row 2 contains [5, 7]. Only the first column is requested.
        execution.execute(instructions["matmul_preload"], (2, 1, 1, ACC + 1, 2, 1))
        self.assertEqual(execution.banks["preload_weights"], [5, 0, 0, 0])
        execution.execute(instructions["matmul_compute_preloaded"], (0, 2, 2, 1))
        self.assertEqual(execution.banks["acc"][:6], [1, 1, 5, 1, 0, 1])

        execution.execute(instructions["matmul_preload"], (GARBAGE, 2, 2, GARBAGE, 2, 2))
        execution.written.clear()
        execution.execute(instructions["matmul_compute_preloaded"], (0, 2, 2, 2))
        self.assertEqual(execution.banks["weights"], [0] * 4)
        self.assertFalse(any(bank == "acc" for bank, _ in execution.written))
        with self.assertRaises(ValueError):
            execution.execute(instructions["matmul_compute_preloaded"], (0, 2, 2, 2))

    def test_preload_bit_controls_both_compute_commands(self):
        shape = {"M": 1, "K": 1, "N": 1}
        for command in ("matmul_compute_preloaded", "matmul_compute_accumulated"):
            def single_tile(dst_addr, *, compute_rows=1):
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
                    Invocation("matmul_compute_preloaded", tuple(map(Constant, (0, 1, 1, 1)))),
                    Invocation("matmul_preload", tuple(map(Constant, (2, 1, 1, dst_addr, 1, 1)))),
                    Invocation(command, tuple(map(Constant, (0, 1, compute_rows, 1)))),
                    Invocation("mvout", tuple(map(Constant, (0, 4, 0, 1, 1)))),
                )
                return replace(matmul_weight_stationary, body=body)

            with self.subTest(command=command):
                self.assertTrue(schedule_verifier.verify(single_tile(ACC), shape=shape))
                with self.assertRaisesRegex(ValueError, r"counterexample at C\[0,0\].*acc\[0\]"):
                    schedule_verifier.verify(single_tile(ACC | ACCUMULATE), shape=shape)
                with self.assertRaisesRegex(ValueError, r"matmul_preload.*operands must satisfy"):
                    schedule_verifier.verify(single_tile(ACC + 8), shape=shape)
                mismatch = single_tile(ACC, compute_rows=2)
                with self.assertRaisesRegex(ValueError, rf"{command}.*operands must satisfy"):
                    schedule_verifier.verify(mismatch, shape=shape)

    def test_export_checks_partial_dma_scratchpad_coverage(self):
        shape = {"M": 2, "K": 2, "N": 2}
        config = Invocation("config_mvin", (Constant(2), Constant(0)))
        src = Call("base", (Name("B"),))
        full_load = Invocation("mvin", (src, *map(Constant, (1, 2, 2, 0))))
        partial_load = Invocation("mvin", (src, *map(Constant, (1, 1, 2, 0))))
        preload = Invocation("matmul_preload", tuple(map(Constant, (3, 1, 2, ACC, 1, 2))))
        schedule = replace(
            matmul_weight_stationary, body=(config, full_load, partial_load, preload)
        )
        with TemporaryDirectory() as work:
            path = Path(work) / "kernel.c"
            with self.assertRaisesRegex(ValueError, "preload reads uninitialized scratchpad"):
                schedule.export(path, shape=shape)
            self.assertFalse(path.exists())

    @staticmethod
    def _without_instruction(body, name):
        return tuple(
            replace(stmt, body=GemminiTest._without_instruction(stmt.body, name))
            if isinstance(stmt, Loop) else stmt
            for stmt in body if not isinstance(stmt, Invocation) or stmt.name != name
        )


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
