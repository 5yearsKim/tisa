import subprocess
import tempfile
import unittest
from pathlib import Path

import tisa
from examples.sample.instructions import sample
from tisa.emit import write_isa

SIMULATOR = Path(__file__).resolve().parents[2] / "bazel-bin/tisa"


state = Path(__file__).resolve().parents[2] / "examples/sample/state.tisa"


class DefinitionTest(unittest.TestCase):
    def test_state_lookup_is_scoped_to_instruction(self):
        @tisa.state
        class Layout:
            buf: tisa.i8[4]

        isa = tisa.ISA("layout", state=Layout)
        with self.assertRaisesRegex(AttributeError, "undeclared state field spad"):
            @isa.instruction
            def bad(a: tisa.u32):
                tisa.reads(tisa.get_state().spad[a])

        with self.assertRaisesRegex(RuntimeError, "active"):
            tisa.get_state()

    def test_scalar_buffer_and_single_tile_layout(self):
        @tisa.state
        class Layout:
            counter: tisa.i32
            buf: tisa.i32[1]
            tile: tisa.i8[2, 3]

        isa = tisa.ISA("layout", state=Layout)

        @isa.instruction
        def noop(a: tisa.u32):
            tisa.requires(a == 0)
            tisa.reads()
            tisa.writes()

        with tempfile.TemporaryDirectory() as directory:
            module = Path(directory) / "layout.tisa"
            write_isa(isa, module)
            self.assertIn(
                "counter: i32\n    buf: i32[1]\n    tile: Tile<i8, 2, 3>[1]\n",
                module.read_text(),
            )

    def test_sample_layout_matches_native_state(self):
        with tempfile.TemporaryDirectory() as directory:
            module = Path(directory) / "sample.tisa"
            write_isa(sample, module)
            emitted = module.read_text().split("state {", 1)[1].split("}", 1)[0]
        native = state.read_text().split("state {", 1)[1].split("}", 1)[0]
        self.assertEqual("".join(emitted.split()), "".join(native.split()))

    def test_invalid_state_fields_name_the_field(self):
        for shape in (0, -1, True, 1.5, "N"):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, r"Layout.buf:.*positive integers"):
                    @tisa.state
                    class Layout:
                        buf: tisa.i8[shape]

        with self.assertRaisesRegex(ValueError, r"Layout.buf:.*one to three"):
            @tisa.state
            class Layout:
                buf: tisa.i32[1, 2, 3, 4]

        with self.assertRaisesRegex(TypeError, r"Layout.buf:.*TISA state field type"):
            @tisa.state
            class Layout:
                buf: int

    def test_symbolic_python_branch_is_rejected(self):
        isa = tisa.ISA("test", state=state)
        with self.assertRaisesRegex(TypeError, "truth value"):
            @isa.instruction
            def bad(a: tisa.u32):
                if a < 2:
                    tisa.reads()

        with self.assertRaisesRegex(ValueError, "no instructions"):
            write_isa(isa, "unused.tisa")


@unittest.skipUnless(SIMULATOR.is_file(), "build //:tisa to run simulator tests")
class SimulationTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.module = Path(temporary.name) / "sample.tisa"
        write_isa(sample, self.module)

    def simulate(self, module, instruction, operands):
        banks = {
            "buf": [10, 20, 30, 40, 50, 60],
            "spad": [1, 2, 3, 4, 1, 0, 0, 1],
            "acc": [2147483647, 20, 30, 40, 0, 0, 0, 0],
            "host_i8": list(range(64)),
            "host_i32": [0] * 64,
            "softmax_scratch": [0] * 4,
        }
        initial = [f"{key}=" + ",".join(map(str, values)) for key, values in banks.items()]
        return subprocess.run(
            [SIMULATOR, module, instruction, *map(str, operands), "--", *initial],
            capture_output=True, text=True,
        )

    def check_result(self, instruction, operands, expected_bank):
        generated = self.simulate(self.module, instruction, operands)
        self.assertEqual(generated.returncode, 0, generated.stderr)
        self.assertIn(expected_bank, generated.stdout.splitlines())
        original = self.simulate(state.with_name("instructions.tisa"), instruction, operands)
        self.assertEqual(original.returncode, 0, original.stderr)
        self.assertEqual(generated.stdout, original.stdout)

    def test_overlapping_slices(self):
        self.check_result("slice_copy", [1, 0, 4], "buf=10,10,20,30,40,60")

    def test_accumulate_and_wrap(self):
        self.check_result("mma", [0, 0, 1], "acc=-2147483648,22,33,44,0,0,0,0")

    def test_partial_tile_transfers(self):
        self.check_result("load", [1, 3, 8, 1, 2], "spad=1,2,3,4,3,4,0,0")
        self.check_result(
            "store", [0, 1, 5, 2, 1],
            "host_i32=" + ",".join(map(str, [0, 2147483647, 0, 0, 0, 0, 30] + [0] * 57)),
        )

    def test_invalid_operands(self):
        for instruction, operands in [("mma", [2, 0, 1]), ("slice_copy", [4, 0, 3])]:
            with self.subTest(instruction=instruction):
                generated = self.simulate(self.module, instruction, operands)
                self.assertNotEqual(generated.returncode, 0)
                original = self.simulate(state.with_name("instructions.tisa"), instruction, operands)
                self.assertEqual(generated.stderr, original.stderr)
