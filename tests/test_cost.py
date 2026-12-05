from dataclasses import replace
import unittest
from unittest.mock import patch

import tisa
from examples.sample.hardware import ExampleChip as chip
from examples.sample.instructions import sample
from examples.sample.run import mapping
from examples.sample.schedule import matmul_tiled
from tisa.nodes import Constant
from tisa.schedules.definition import Invocation


SHAPE = {"M": 3, "K": 3, "N": 3}


def make_target(*, dram=chip.dram, array=chip.array):
    @tisa.hardware
    class Chip:
        host = dram
        spad = chip.sram0
        acc = chip.sram1
        mac = array

    return sample.map_hardware(Chip, mapping={
        **mapping, "host_i8": Chip.host, "host_i32": Chip.host, "mma": Chip.mac,
    })


class CostTest(unittest.TestCase):
    def test_instruction_cost_uses_structured_expressions(self):
        with patch("ast.parse", side_effect=AssertionError("unexpected expression parsing")):
            target = make_target()
            self.assertEqual(target._instruction_cycles(sample._instructions["mma"], [0, 0, 1], {}), 4)
            self.assertEqual(target._instruction_cycles(sample._instructions["zero"], [0], {}), 1)

    def test_tiled_schedule(self):
        with patch("ast.parse", side_effect=AssertionError("unexpected expression parsing")):
            result = make_target().build(matmul_tiled, shape=SHAPE)
        self.assertEqual(result.cycles, 1226)
        self.assertEqual(
            {name: (cost.count, cost.cycles) for name, cost in result.by_instruction.items()},
            {"zero": (4, 4), "load": (16, 1000), "mma": (8, 32), "store": (4, 190)},
        )

        faster = make_target(array=replace(chip.array, macs_per_cycle=4))
        self.assertEqual(faster.build(matmul_tiled, shape=SHAPE).by_instruction["mma"].cycles, 16)

        slower = make_target(dram=replace(chip.dram, read_latency_cycles=41))
        result = slower.build(matmul_tiled, shape=SHAPE)
        self.assertEqual(result.by_instruction["load"].cycles, 1024)
        self.assertEqual(result.by_instruction["mma"].cycles, 32)
        self.assertEqual(result.by_instruction["store"].cycles, 190)

    def test_memory_transfer_uses_actual_grid_and_full_sram_tile(self):
        # At one byte per cycle the difference in payload is visible in the total.
        target = make_target(dram=replace(chip.dram, bandwidth_bytes_per_cycle=1))
        for stride, rows, columns, expected in ((2, 2, 2, 45), (3, 2, 2, 85), (3, 1, 1, 42)):
            with self.subTest(stride=stride, rows=rows, columns=columns):
                call = Invocation("load", tuple(map(Constant, (0, 0, stride, rows, columns))))
                schedule = replace(matmul_tiled, body=(call,))
                self.assertEqual(target.build(schedule, shape=SHAPE).cycles, expected)

    def test_resource_validation(self):
        with self.assertRaisesRegex(ValueError, "state bank"):
            sample.map_hardware(chip, mapping={"misspelled": chip.sram0})
        with self.assertRaisesRegex(ValueError, "resource on ExampleChip"):
            sample.map_hardware(chip, mapping={"spad": replace(chip.sram0)})
        with self.assertRaisesRegex(ValueError, "require 72 bytes"):
            sample.map_hardware(chip, mapping={"host_i8": chip.sram0, "spad": chip.sram0})
        with self.assertRaisesRegex(ValueError, "no supported matrix operation"):
            sample.map_hardware(chip, mapping={"load": chip.array})
        with self.assertRaisesRegex(ValueError, "tile dtypes do not match"):
            make_target(array=replace(chip.array, input_dtype=tisa.i32))
        with self.assertRaisesRegex(ValueError, "mma: no MAC array"):
            without_array = {name: resource for name, resource in mapping.items() if name != "mma"}
            target = sample.map_hardware(chip, mapping=without_array)
            target.build(matmul_tiled, shape=SHAPE)
        with self.assertRaisesRegex(ValueError, "load:.*no transfer bandwidth"):
            target = make_target(dram=replace(chip.dram, bandwidth_bytes_per_cycle=None))
            target.build(matmul_tiled, shape=SHAPE)
