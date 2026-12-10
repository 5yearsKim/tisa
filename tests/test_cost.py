import unittest
from dataclasses import replace
from unittest.mock import patch

import tisa
from examples.sample.hardware import ExampleChip as chip
from examples.sample.hardware import sample_timing
from examples.sample.instructions import sample
from examples.sample.run import mapping
from examples.sample.schedule import matmul_tiled
from tisa.nodes import Constant
from tisa.schedules.definition import Invocation

SHAPE = {"M": 3, "K": 3, "N": 3}


class CostTest(unittest.TestCase):
    def test_engine_overlap_and_scratchpad_reuse(self):
        rules = {
            "load": tisa.OpTiming(chip.load, 8, 3),
            "mma": tisa.OpTiming(chip.execute, 6, 3),
            "store": tisa.OpTiming(chip.store, 5, 3),
        }
        target = sample.map_hardware(chip, mapping=mapping, timing=tisa.TimingModel(rules))

        def call(name, *args):
            return Invocation(name, tuple(map(Constant, args)))

        load_a = call("load", 0, 0, 2, 2, 2)
        load_b = call("load", 1, 4, 2, 2, 2)
        compute_a = call("mma", 0, 0, 0)
        compute_b = call("mma", 1, 1, 1)
        store_a = call("store", 0, 0, 2, 2, 2)
        store_b = call("store", 1, 4, 2, 2, 2)
        separate = replace(
            matmul_tiled,
            body=(load_a, compute_a, load_b, compute_b, store_a, store_b),
        )
        self.assertEqual(target.build(separate, shape=SHAPE).cycles, 22)

        reuse = replace(separate, body=(
            load_a, compute_a, call("load", 0, 4, 2, 2, 2),
            call("mma", 1, 0, 0), store_a, store_b,
        ))
        self.assertEqual(target.build(reuse, shape=SHAPE).cycles, 33)

        same_destination = replace(separate, body=(load_a, load_a))
        self.assertEqual(target.build(same_destination, shape=SHAPE).cycles, 16)

        def load_mma_timing(load_operands, mma_operands):
            latency = 4 + load_operands["rows"] + mma_operands["a"]
            return tisa.OpTiming(chip.execute, latency, 3)

        paired_rules = {**rules, ("load", "mma"): load_mma_timing}
        paired = sample.map_hardware(
            chip, mapping=mapping, timing=tisa.TimingModel(paired_rules, issue_interval_cycles=3)
        )
        estimate = paired.build(replace(separate, body=(load_a, compute_a, store_a)), shape=SHAPE)
        self.assertEqual(estimate.cycles, 14)
        self.assertEqual(estimate.by_instruction["load"].count, 1)
        self.assertEqual(estimate.by_instruction["mma"].cycles, 6)

    def test_operand_timing_controls_latency_and_start_interval(self):
        by_tile = {
            (1, 1): tisa.OpTiming(chip.load, 5, 2),
            (2, 2): tisa.OpTiming(chip.load, 8, 4),
        }

        def load_timing(operands):
            return by_tile[operands["rows"], operands["cols"]]

        profile = tisa.TimingModel({"load": load_timing})
        target = sample.map_hardware(chip, mapping=mapping, timing=profile)
        full = Invocation("load", tuple(map(Constant, (0, 0, 2, 2, 2))))
        partial = Invocation("load", tuple(map(Constant, (1, 4, 2, 1, 1))))
        for order, cycles in [((full, partial), 9), ((partial, full), 10)]:
            with self.subTest(order=order):
                result = target.build(replace(matmul_tiled, body=order), shape=SHAPE)
                self.assertEqual(result.cycles, cycles)
                self.assertEqual(result.by_instruction["load"].cycles, 13)

    def test_unpriced_operands_and_invalid_timing_function_results(self):
        missing_tiles = {}

        for rule, reason in [
            (lambda operands: missing_tiles[operands["rows"]], "could not price operands"),
            (lambda operands: None, "must return an OpTiming"),
            (
                lambda operands: tisa.OpTiming(tisa.Engine(), 1, 1),
                "must use an engine on the target chip",
            ),
        ]:
            with self.subTest(reason=reason):
                profile = replace(
                    sample_timing, operations={**sample_timing.operations, "load": rule}
                )
                target = sample.map_hardware(chip, mapping=mapping, timing=profile)
                candidate = target.select(matmul_tiled.contract, shape=SHAPE).candidates[0]
                self.assertEqual(candidate.status, "unpriced")
                self.assertIn(f"load: timing function {reason}", candidate.reason)

    def test_tiled_schedule(self):
        target = sample.map_hardware(chip, mapping=mapping, timing=sample_timing)
        with patch("ast.parse", side_effect=AssertionError("unexpected expression parsing")):
            result = target.build(matmul_tiled, shape=SHAPE)
        self.assertEqual(result.cycles, 433)
        self.assertEqual(
            {name: (cost.count, cost.cycles) for name, cost in result.by_instruction.items()},
            {"zero": (4, 4), "load": (16, 672), "mma": (8, 32), "store": (4, 128)},
        )
        faster_timing = replace(
            sample_timing,
            operations={**sample_timing.operations, "load": tisa.OpTiming(chip.load, 8, 4)},
        )
        faster = sample.map_hardware(chip, mapping=mapping, timing=faster_timing)
        self.assertLess(faster.build(matmul_tiled, shape=SHAPE).cycles, result.cycles)

    def test_resource_validation(self):
        with self.assertRaisesRegex(ValueError, "state bank"):
            sample.map_hardware(chip, mapping={"misspelled": chip.sram0}, timing=sample_timing)
        with self.assertRaisesRegex(ValueError, "resource on ExampleChip"):
            sample.map_hardware(chip, mapping={"spad": replace(chip.sram0)}, timing=sample_timing)
        with self.assertRaisesRegex(ValueError, "require 72 bytes"):
            sample.map_hardware(
                chip, mapping={"host_i8": chip.sram0, "spad": chip.sram0}, timing=sample_timing
            )
        with self.assertRaisesRegex(ValueError, "no supported matrix operation"):
            sample.map_hardware(chip, mapping={"load": chip.array}, timing=sample_timing)

        @tisa.hardware
        class IncompatibleChip:
            array = replace(chip.array, input_dtype=tisa.i32)

        with self.assertRaisesRegex(ValueError, "tile dtypes do not match"):
            sample.map_hardware(
                IncompatibleChip,
                mapping={"mma": IncompatibleChip.array},
                timing=tisa.TimingModel({}),
            )

    def test_target_requires_timing_on_its_own_engines(self):
        with self.assertRaisesRegex(TypeError, "required.*timing"):
            sample.map_hardware(chip, mapping=mapping)
        with self.assertRaisesRegex(TypeError, "timing must be a TimingModel"):
            sample.map_hardware(chip, mapping=mapping, timing=None)
        invalid_timing = tisa.TimingModel({"load": tisa.OpTiming(tisa.Engine(), 1, 1)})
        with self.assertRaisesRegex(ValueError, "must use an engine on ExampleChip"):
            sample.map_hardware(chip, mapping=mapping, timing=invalid_timing)
