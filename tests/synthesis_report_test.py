import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "tools/simulation_report.py"


def load_workload(name):
    return json.loads((ROOT / "workloads" / f"{name}.json").read_text())


class SynthesisReportTest(unittest.TestCase):
    def run_workload(self, specification, exit_code=0):
        with tempfile.TemporaryDirectory() as directory:
            spec_path = Path(directory) / "run.json"
            report_path = Path(directory) / "report.json"
            spec_path.write_text(json.dumps(specification))
            result = subprocess.run(
                [sys.executable, RUNNER, spec_path, "--output", report_path],
                cwd=ROOT, capture_output=True, text=True, timeout=45,
            )
            self.assertEqual(result.returncode, exit_code, result.stderr)
            return json.loads(report_path.read_text())

    def check_sequence(self, report, expected):
        self.assertEqual(report["synthesis_status"], "proved", report["log"])
        self.assertEqual(
            [(call["instruction"], call["operands"])
             for call in report["synthesized_instructions"]],
            expected,
        )
        self.assertTrue(report["final_output"]["matches_reference"])

    def test_matmul(self):
        report = self.run_workload(load_workload("matmul_tile"))
        self.check_sequence(report, [("zero", [0]), ("mma", [0, 0, 1])])
        self.assertEqual(report["final_output"]["banks"]["acc"], [1, 1, -3, 7] + [99] * 4)

    def test_matmul_accumulation_with_signed_overflow(self):
        report = self.run_workload(load_workload("matmul_accumulate"))
        self.check_sequence(report, [("mma", [0, 0, 1])])
        self.assertEqual(report["final_output"]["banks"]["acc"],
                         [-(2**31), 43, 39, 49] + [99] * 4)

    def test_convolution_needs_both_positions(self):
        specification = load_workload("convolution")
        report = self.run_workload(specification)
        self.check_sequence(report, [("convolve_at", [0]), ("convolve_at", [1])])
        self.assertEqual(report["final_output"]["banks"]["output"], [12, 15])

        specification["workload"]["immediates"] = [0]
        report = self.run_workload(specification, exit_code=1)
        self.assertEqual(report["synthesis_status"], "no_proved_sequence")
        self.assertIsNone(report["synthesized_instructions"])

    def test_gemmini_strides(self):
        report = self.run_workload(load_workload("gemmini_strides"))
        self.check_sequence(report, [
            ("loop_ws_config_strides_ab", [4, 4]),
            ("loop_ws_config_strides_dc", [4, 4]),
        ])
        for name in "abdc":
            self.assertEqual(report["final_output"]["banks"][f"loop_{name}_stride"], [4])

    def test_gemmini_matmul_add_replays_manually(self):
        report = self.run_workload(load_workload("gemmini_matmul_add"))
        self.assertEqual(report["synthesis_status"], "no_proved_sequence")
        self.assertIsNone(report["synthesized_instructions"])
        self.assertEqual(report["log"][-1]["source"], "manual")
        self.assertTrue(report["final_output"]["matches_reference"])
        self.assertEqual(report["final_output"]["matrix"], [[9, 6, 7, 8], [-3, 14, 13, 4]])

    def test_gemmini_attention_scores(self):
        report = self.run_workload(load_workload("gemmini_attention_scores"))
        self.check_sequence(report, [("matmul_compute_preloaded", [0, 2, 2, 0, 0, 0])])
        self.assertEqual(report["final_output"]["matrix"], [[2, 7], [6, 15]])

    def test_attention_proof_needs_the_starting_configuration(self):
        specification = load_workload("gemmini_attention_scores")
        del specification["workload"]["goal"]["assumptions"]["transpose_b"]
        del specification["simulation"]
        report = self.run_workload(specification, exit_code=1)
        self.assertEqual(report["synthesis_status"], "no_proved_sequence")
        self.assertIsNone(report["synthesized_instructions"])

    def test_legacy_tisa_goal(self):
        with tempfile.TemporaryDirectory() as directory:
            goal = Path(directory) / "goal.tisa"
            state = (ROOT / "examples/sample/state.tisa").read_text()
            goal.write_text(state + """
instruction clear() {
  requires 0 == 0
  reads none
  writes $acc[0]
  ensures $acc'[0] = [[0, 0], [0, 0]]
}
""")
            report = self.run_workload({
                "workload": {
                    "isa": "examples/sample/instructions.tisa",
                    "goal": str(goal),
                    "goal_instruction": "clear",
                    "immediates": [0],
                },
                "simulation": {"zero_initialize": True, "initial_state": {}},
            })
        self.check_sequence(report, [("zero", [0])])


if __name__ == "__main__":
    unittest.main()
