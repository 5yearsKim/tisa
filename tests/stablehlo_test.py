import sys
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
IMPORTER = ROOT / "src/frontends/stablehlo/import_workload.py"
EXAMPLE = ROOT / "examples/workloads/matmul_i8.mlir"
ISA = ROOT / "examples/gemmini/instructions.tisa"
COMPILER = ROOT / "bazel-bin/tisa-compile"
import_contraction = runpy.run_path(str(IMPORTER))["import_contraction"]

TRANSPOSED = """module {
  func.func @transposed(%a: tensor<2x3xi8>, %b: tensor<1x3xi8>) -> tensor<2x1xi32> {
    %a32 = stablehlo.convert %a : (tensor<2x3xi8>) -> tensor<2x3xi32>
    %b32 = stablehlo.convert %b : (tensor<1x3xi8>) -> tensor<1x3xi32>
    %c = stablehlo.dot_general %a32, %b32, contracting_dims = [1] x [1],
      precision = [DEFAULT, DEFAULT] : (tensor<2x3xi32>, tensor<1x3xi32>) -> tensor<2x1xi32>
    return %c : tensor<2x1xi32>
  }
}
"""


class StablehloTest(unittest.TestCase):
    def test_example(self):
        contraction = import_contraction(EXAMPLE.read_text())
        self.assertEqual(contraction.compiler_arguments(), ["matmul", "2", "4", "4", "2", "1", "0"])

    def test_transposed_operand(self):
        contraction = import_contraction(TRANSPOSED)
        self.assertEqual(contraction.compiler_arguments(), ["transposed", "2", "3", "1", "3", "1", "1"])

    def test_reject_nondefault_precision(self):
        source = EXAMPLE.read_text().replace("[DEFAULT, DEFAULT]", "[HIGH, DEFAULT]")
        with self.assertRaisesRegex(ValueError, "expected default dot_general precision"):
            import_contraction(source)

    def test_emit_assembly_from_mlir(self):
        with tempfile.TemporaryDirectory() as directory:
            workload = Path(directory) / "transpose.mlir"
            workload.write_text(TRANSPOSED)
            result = subprocess.run(
                [sys.executable, IMPORTER, workload, "--isa", ISA, "--compiler", COMPILER],
                check=True, capture_output=True, text=True,
            )
        self.assertIn("tisa_matmul:", result.stdout)
        self.assertIn("li t1, 0x2\n  .word 0x1062b07b  # loop_ws\n", result.stdout)

    def test_unsupported_workload_fails_synthesis(self):
        result = subprocess.run(
            [COMPILER, ISA, "matmul", "2", "6", "6", "2", "1", "0"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("synthesis does not support this Gemmini workload", result.stderr)


if __name__ == "__main__":
    unittest.main()
