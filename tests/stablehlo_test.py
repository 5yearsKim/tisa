from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]
IMPORTER = ROOT / "src/frontends/stablehlo/import_workload.py"
EXAMPLE = ROOT / "examples/workloads/matmul_i8.mlir"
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
        self.assertEqual(contraction.name, "matmul")
        self.assertEqual(contraction.lhs_shape, (2, 4))
        self.assertEqual(contraction.rhs_shape, (4, 2))
        self.assertEqual((contraction.lhs_axis, contraction.rhs_axis), (1, 0))
        self.assertEqual(contraction.output_shape, (2, 2))

    def test_transposed_operand(self):
        contraction = import_contraction(TRANSPOSED)
        self.assertEqual(contraction.name, "transposed")
        self.assertEqual(contraction.lhs_shape, (2, 3))
        self.assertEqual(contraction.rhs_shape, (1, 3))
        self.assertEqual((contraction.lhs_axis, contraction.rhs_axis), (1, 1))
        self.assertEqual(contraction.output_shape, (2, 1))

    def test_reject_nondefault_precision(self):
        source = EXAMPLE.read_text().replace("[DEFAULT, DEFAULT]", "[HIGH, DEFAULT]")
        with self.assertRaisesRegex(ValueError, "expected default dot_general precision"):
            import_contraction(source)


if __name__ == "__main__":
    unittest.main()
