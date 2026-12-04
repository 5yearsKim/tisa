import unittest
from unittest.mock import patch

import tisa
from examples.sample.instructions import sample
from tisa.simulation import Simulation
from tisa.state_layout import get_state_fields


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
        fields = get_state_fields(isa.state)
        self.assertEqual(fields["counter"].shape, None)
        self.assertEqual(fields["buf"].shape, (1,))
        self.assertEqual(fields["tile"].shape, (2, 3))

    def test_state_requires_a_decorated_class(self):
        with self.assertRaisesRegex(TypeError, "state must be a class"):
            tisa.ISA("test", state="state.tisa")

        class Layout:
            buf: tisa.i8[4]

        with self.assertRaisesRegex(TypeError, "decorate the state class"):
            tisa.ISA("test", state=Layout)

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

    def test_capture_and_execution_use_structured_expressions(self):
        @tisa.state
        class Layout:
            buf: tisa.i32[4]
            reg: tisa.i32[1]

        isa = tisa.ISA("structured", state=Layout)
        # Instruction capture and execution must work with the text parser disabled.
        with patch("ast.parse", side_effect=AssertionError("unexpected expression parsing")):
            @isa.instruction
            def update(dst: tisa.u32, value: tisa.u32):
                s = tisa.get_state()
                offset = tisa.read_scalar(s.reg[0])
                tisa.requires(dst < 4, value < 100, offset < 4)
                tisa.reads(s.reg[0], s.buf[offset])
                tisa.writes(s.reg[0], s.buf[dst])
                s.reg.next[0] = tisa.scalar(dst)
                s.buf.next[dst] = tisa.select_tile(
                    value == 0, tisa.tile_literal([-7]),
                    tisa.wrap_i32(s.buf[offset] + tisa.tile_literal([3])),
                )

            simulation = Simulation(get_state_fields(Layout))
            simulation.banks["buf"] = [10, 20, 30, 40]
            simulation.banks["reg"] = [1]
            definition = isa._instructions["update"]
            simulation.execute(definition, [2, 1])
            self.assertEqual(simulation.banks["buf"], [10, 20, 23, 40])
            self.assertEqual(simulation.banks["reg"], [2])
            simulation.execute(definition, [0, 0])
            self.assertEqual(simulation.banks["buf"], [-7, 20, 23, 40])

    def test_text_expression_constructors(self):
        @tisa.state
        class Layout:
            buf: tisa.i32[2]

        isa = tisa.ISA("text_expressions", state=Layout)

        @isa.instruction
        def decrement(a: tisa.u32):
            s = tisa.get_state()
            tisa.requires(tisa.Predicate(text="a < 2"))
            tisa.reads(tisa.Location(text="$buf[a]"))
            tisa.writes(s.buf[a])
            s.buf.next[a] = tisa.Tile(text="wrap_i32($buf[a] + [[-2]])")

        simulation = Simulation(get_state_fields(Layout))
        simulation.execute(isa._instructions["decrement"], [1])
        self.assertEqual(simulation.banks["buf"], [1, -1])
        self.assertEqual((tisa.Index(text="a") + 1).text, "(a + 1)")

    def test_nested_tile_arithmetic_and_literal_snapshot(self):
        @tisa.state
        class Layout:
            tile: tisa.i32[2, 2]

        isa = tisa.ISA("nested", state=Layout)
        rows = [[1, -2], [3, 4]]
        literal = tisa.tile_literal(*rows)
        rows[0][0] = 99

        @isa.instruction
        def compute(a: tisa.u32):
            s = tisa.get_state()
            tisa.requires(a == 0)
            tisa.reads(s.tile[0])
            tisa.writes(s.tile[0])
            s.tile.next[0] = tisa.wrap_i32(tisa.matmul_int(
                s.tile[0] + literal, tisa.tile_literal([1, 0], [0, 1])
            ) + (literal + literal))

        simulation = Simulation(get_state_fields(Layout))
        simulation.execute(isa._instructions["compute"], [0])
        self.assertEqual(simulation.banks["tile"], [4, -5, 10, 13])

    def test_symbolic_python_branch_is_rejected(self):
        isa = tisa.ISA("test", state=sample.state)
        with self.assertRaisesRegex(TypeError, "truth value"):
            @isa.instruction
            def bad(a: tisa.u32):
                if a < 2:
                    tisa.reads()


class SimulationTest(unittest.TestCase):
    def setUp(self):
        self.simulation = Simulation(get_state_fields(sample.state))
        self.simulation.banks.update({
            "buf": [10, 20, 30, 40, 50, 60],
            "spad": [1, 2, 3, 4, 1, 0, 0, 1],
            "acc": [2147483647, 20, 30, 40, 0, 0, 0, 0],
            "host_i8": list(range(64)),
            "host_i32": [0] * 64,
        })

    def execute(self, instruction, operands):
        self.simulation.execute(sample._instructions[instruction], operands)

    def test_overlapping_slices(self):
        self.execute("slice_copy", [1, 0, 4])
        self.assertEqual(self.simulation.banks["buf"], [10, 10, 20, 30, 40, 60])

    def test_accumulate_and_wrap(self):
        self.execute("mma", [0, 0, 1])
        self.assertEqual(self.simulation.banks["acc"], [-2147483648, 22, 33, 44, 0, 0, 0, 0])

    def test_partial_tile_transfers(self):
        self.execute("load", [1, 3, 8, 1, 2])
        self.assertEqual(self.simulation.banks["spad"], [1, 2, 3, 4, 3, 4, 0, 0])
        self.execute("store", [0, 1, 5, 2, 1])
        self.assertEqual(
            self.simulation.banks["host_i32"],
            [0, 2147483647, 0, 0, 0, 0, 30] + [0] * 57,
        )

    def test_invalid_operands(self):
        for instruction, operands in [("mma", [2, 0, 1]), ("slice_copy", [4, 0, 3])]:
            with self.subTest(instruction=instruction):
                before = {name: list(values) for name, values in self.simulation.banks.items()}
                with self.assertRaises(ValueError):
                    self.execute(instruction, operands)
                self.assertEqual(self.simulation.banks, before)
