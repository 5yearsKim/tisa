import re
import runpy
import unittest

from examples.gemmini.goal import matmul
from examples.gemmini.run import chip as gemmini_chip, gemmini, mapping as gemmini_mapping
from examples.sample.run import chip as sample_chip, sample, mapping as sample_mapping
from stablehlo_test import EXAMPLE, IMPORTER, TRANSPOSED


select_matmul = runpy.run_path(str(IMPORTER))["select_matmul"]


def workload(m, k, n):
    shapes = {"2x4": f"{m}x{k}", "4x2": f"{k}x{n}", "2x2": f"{m}x{n}"}
    return re.sub(r"(?<=tensor<)(2x4|4x2|2x2)", lambda match: shapes[match[0]], EXAMPLE.read_text())


class StablehloSelectionTest(unittest.TestCase):
    def test_one_adapter_dispatches_to_both_targets(self):
        targets = (
            (sample.map_hardware(sample_chip, mapping=sample_mapping), None, "matmul_tiled"),
            (gemmini.map_hardware(gemmini_chip, mapping=gemmini_mapping), matmul, "matmul_weight_stationary"),
        )
        for target, goal, schedule in targets:
            with self.subTest(schedule=schedule):
                result = select_matmul(workload(3, 3, 3), target, goal=goal)
                self.assertEqual(result.shape, {"M": 3, "K": 3, "N": 3})
                self.assertEqual(result.winner.schedule.name, schedule)

    def test_adapter_defers_unmatched_or_inapplicable_workloads(self):
        target = gemmini.map_hardware(gemmini_chip, mapping=gemmini_mapping)
        self.assertIsNone(select_matmul(TRANSPOSED, target, goal=matmul))
        accumulated = EXAMPLE.with_name("matmul_accumulate_i8.mlir").read_text()
        self.assertIsNone(select_matmul(accumulated, target, goal=matmul))
        self.assertIsNone(select_matmul(workload(5, 2, 2), target, goal=matmul).winner)
