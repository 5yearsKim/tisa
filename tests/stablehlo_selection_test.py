import re
import runpy
import unittest

from examples.gemmini.goal import matmul
from examples.gemmini.hardware_mapping import chip, gemmini, gemmini_timing, mapping
from examples.sample.hardware import sample_timing
from examples.sample.run import chip as sample_chip, sample, mapping as sample_mapping
from stablehlo_test import EXAMPLE, IMPORTER, TRANSPOSED


select_matmul = runpy.run_path(str(IMPORTER))["select_matmul"]


def workload(m, k, n):
    shapes = {"2x4": f"{m}x{k}", "4x2": f"{k}x{n}", "2x2": f"{m}x{n}"}
    return re.sub(r"(?<=tensor<)(2x4|4x2|2x2)", lambda match: shapes[match[0]], EXAMPLE.read_text())


class StablehloSelectionTest(unittest.TestCase):
    def test_one_adapter_dispatches_to_both_targets(self):
        gemmini_hw = gemmini.map_hardware(chip, mapping=mapping, timing=gemmini_timing)
        targets = (
            (
                sample.map_hardware(sample_chip, mapping=sample_mapping, timing=sample_timing),
                None,
                "matmul_tiled",
            ),
            (gemmini_hw, matmul, "matmul_weight_stationary"),
        )
        for target, goal, schedule in targets:
            with self.subTest(schedule=schedule):
                result = select_matmul(workload(3, 3, 3), target, goal=goal)
                self.assertEqual(result.shape, {"M": 3, "K": 3, "N": 3})
                self.assertEqual(result.winner.schedule.name, schedule)

    def test_adapter_defers_unmatched_or_inapplicable_workloads(self):
        gemmini_hw = gemmini.map_hardware(chip, mapping=mapping, timing=gemmini_timing)
        self.assertIsNone(select_matmul(TRANSPOSED, gemmini_hw, goal=matmul))
        accumulated = EXAMPLE.with_name("matmul_accumulate_i8.mlir").read_text()
        self.assertIsNone(select_matmul(accumulated, gemmini_hw, goal=matmul))
        self.assertIsNone(select_matmul(workload(5, 2, 2), gemmini_hw, goal=matmul).winner)
