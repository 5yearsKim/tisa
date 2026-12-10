"""Python DSL commands and parser tests."""

import ast
import inspect
import unittest
from unittest.mock import patch

import tisa
from examples.sample.instructions import sample
from tisa import commands
from tisa.commands import COMMAND_CONTEXTS, Part
from tisa.contracts.compile import compile_contract
from tisa.instructions.compile import compile_instruction
from tisa.instructions.simulator import Simulator
from tisa.parser import ParsedFunction, TisaParser
from tisa.schedules.compile import compile_schedule


class CommandTest(unittest.TestCase):
    def test_state_operands_and_casts_share_integer_types(self):
        @tisa.state
        class Layout:
            buf: tisa.i32[1]

        isa = tisa.ISA("shared_types", state=Layout)

        @isa.instruction
        def encode(value: tisa.Width.U32):
            tisa.requires(value <= 1)

        cast = tisa.cast(tisa.tile_literal([1]), dtype="i32", overflow="wrap")
        self.assertIs(cast.dtype, Layout.buf.dtype)
        self.assertIs(Layout.buf.dtype, tisa.IntegerType.I32)
        self.assertIs(isa._instructions["encode"].operands["value"], tisa.u32)
        self.assertEqual(tisa.i32.bounds, (-(1 << 31), (1 << 31) - 1))
        self.assertEqual(tisa.u32.bounds, (0, (1 << 32) - 1))
        self.assertEqual(tisa.i32.bytes, tisa.u32.bytes)
        for dtype in tisa.IntegerType:
            with self.subTest(dtype=dtype):
                self.assertIs(dtype[1].dtype, dtype)
                self.assertIs(
                    tisa.cast(tisa.tile_literal([1]), dtype=dtype.value, overflow="wrap").dtype,
                    dtype,
                )

    def test_command_contexts_and_exports(self):
        self.assertEqual(COMMAND_CONTEXTS["requires"], set(Part))
        self.assertEqual(COMMAND_CONTEXTS["cast"], {Part.CONTRACT, Part.INSTRUCTION})
        self.assertEqual(
            {name for name, parts in COMMAND_CONTEXTS.items() if Part.SCHEDULE in parts},
            {"base", "get_state", "may_overwrite", "named", "place", "requires"},
        )
        self.assertNotIn("cycles", COMMAND_CONTEXTS)
        for name in COMMAND_CONTEXTS:
            self.assertIs(getattr(commands, name), getattr(tisa, name))

    def test_cast_rejects_unknown_options(self):
        def bad_contract(A: tisa.i32[1], *, C: tisa.i32[1]):
            tisa.ensure(C[0] == tisa.cast(A[0], dtype="i16", overflow="wrap"))

        with self.assertRaisesRegex(ValueError, "unsupported cast dtype 'i16'"):
            tisa.portable_contract("test.bad_cast")(bad_contract)
        with self.assertRaisesRegex(ValueError, "unsupported cast overflow 'clamp'"):
            tisa.cast(tisa.tile_literal([1]), dtype="i8", overflow="clamp")

    def test_canonical_namespace_and_import_aliases(self):
        def body(i):
            import tisa.commands as dsl
            from tisa.commands import requires as check

            check(i < 1)
            dsl.requires(i < 2)
            tisa.commands.requires(i < 3)
            commands.requires(i < 4)

        parsed = TisaParser.parse(body)
        calls = [s.value for s in parsed.node.body if isinstance(s, ast.Expr)]
        self.assertEqual([parsed.command(call) for call in calls], ["requires"] * 4)

    def test_wrong_context_reports_the_call_site(self):
        isa = tisa.ISA("test")

        @isa.contract
        def copy(A: tisa.i8[1], *, C: tisa.i8[1]):
            tisa.ensure(C[0] == A[0])

        def bad_contract(A: tisa.i8[1], *, C: tisa.i8[1]):
            commands.place(A)
            tisa.ensure(C[0] == A[0])

        def bad_schedule(A, *, C):
            commands.ensure(C[0] == A[0])

        def bad_instruction(i: tisa.u16):
            commands.minimize(tisa.cycles)

        for decorator, body, command, part in (
            (isa.contract, bad_contract, "place", Part.CONTRACT),
            (isa.schedule(implements=copy), bad_schedule, "ensure", Part.SCHEDULE),
            (isa.instruction, bad_instruction, "minimize", Part.INSTRUCTION),
        ):
            with self.subTest(part=part):
                line = inspect.getsourcelines(body)[1] + 1
                with self.assertRaises(ValueError) as error:
                    decorator(body)
                self.assertEqual(
                    str(error.exception),
                    f"{__file__}:{line}: {command} is unavailable in {part.value} definitions",
                )


class ParserTest(unittest.TestCase):
    def test_compilers_accept_the_parsed_tree(self):
        from tisa import ensure as postcondition
        from tisa import get_state as state
        from tisa import place as put
        from tisa import requires as require
        from tisa import scalar as scalar_value

        def contract(A: tisa.i8[2], *, C: tisa.i8[2]):
            for i in range(2):
                postcondition(C[i] == A[i])

        def placement(A, *, C):
            s = state()
            put(A, in_bank=s.buf)
            put(C, in_bank=s.buf)

        def write(i: tisa.u16):
            s = state()
            require(i < 2)
            s.buf.next[i] = scalar_value(3)

        contract_tree, schedule_tree, instruction_tree = map(
            TisaParser.parse, (contract, placement, write)
        )
        self.assertIsInstance(contract_tree.node, ast.FunctionDef)
        (loop,) = contract_tree.node.body
        self.assertIsInstance(loop, ast.For)
        condition = loop.body[0].value.args[0]
        self.assertIsInstance(condition, ast.Compare)
        self.assertIsInstance(condition.left, ast.Subscript)

        # Change only the parsed literal. Instruction capture must use this tree.
        assignment = instruction_tree.node.body[-1]
        assignment.value.args[0].value = 7
        original = ast.dump(instruction_tree.node, include_attributes=True)

        with patch(
            "inspect.getsourcelines", side_effect=AssertionError("reparsed source")
        ):
            contract = compile_contract(sample, "contract", contract_tree)
            schedule = compile_schedule(sample, "placement", contract, schedule_tree)
            instruction = compile_instruction(sample, "write", instruction_tree)
        self.assertEqual(
            ast.dump(instruction_tree.node, include_attributes=True), original
        )
        self.assertIs(schedule.contract, contract)
        sim = Simulator(sample.state)
        sim.execute(instruction, [1])
        self.assertEqual(sim.banks["buf"][1], 7)

    def test_recognition_preserves_nodes_and_resolves_aliases(self):
        import tisa as dsl
        from tisa import requires as require

        def body(i, other):
            dsl.requires(i < 4)
            require(i > 0)
            other.requires(i)
            dsl.unknown(i)

        parsed = TisaParser.parse(body)
        self.assertIs(type(parsed), ParsedFunction)
        self.assertIs(TisaParser.parse(parsed), parsed)
        calls = [statement.value for statement in parsed.node.body]
        self.assertEqual(
            [parsed.command(call) for call in calls],
            ["requires", "requires", None, None],
        )
        self.assertIsInstance(calls[0].args[0], ast.Compare)

    def test_recognition_respects_lexical_shadowing(self):
        def body(tisa, items):
            import tisa as dsl
            from tisa import requires as check

            tisa.requires(1)
            dsl.requires(2)
            check(3)
            [dsl.requires(4) for dsl in items]
            (lambda check: check(5))(check)
            [item for dsl in dsl.scalar(6) for item in dsl.scalar(7)]
            return dsl.scalar(8)

        parsed = TisaParser.parse(body)
        calls = {
            call.args[0].value: parsed.command(call)
            for call in ast.walk(parsed.node)
            if isinstance(call, ast.Call)
            and call.args
            and isinstance(call.args[0], ast.Constant)
        }
        self.assertEqual(
            calls,
            {
                1: None,
                2: "requires",
                3: "requires",
                4: None,
                5: None,
                6: "scalar",
                7: None,
                8: "scalar",
            },
        )

        def rebound():
            tisa.requires(1)
            tisa = object()
            return tisa

        parsed = TisaParser.parse(rebound)
        self.assertIsNone(parsed.command(parsed.node.body[0].value))

    def test_source_locations_in_nested_function(self):
        def invalid(A: tisa.i8[2], *, C: tisa.i8[2]):
            for i in range(2):
                tisa.ensure(C[i] == A[i, i])

        lines, first_line = inspect.getsourcelines(invalid)
        parsed = TisaParser.parse(invalid)
        access = parsed.node.body[0].body[0].value.args[0].comparators[0]
        self.assertEqual(access.lineno, first_line + 2)
        self.assertEqual(access.col_offset, lines[2].index("A[i, i]"))
        with self.assertRaises(ValueError) as error:
            compile_contract(None, "invalid", parsed)
        self.assertEqual(
            str(error.exception),
            f"{__file__}:{first_line + 2}: A expects 1 indices, got 2",
        )

    def test_python_helper_with_symbolic_control_flow(self):
        def select(i):
            values = [n * 2 for n in range(3)]
            offset = values[-1]
            if i == 0:
                offset += 2
            return offset

        def write(i: tisa.u16):
            s = tisa.get_state()
            tisa.requires(i < 2)
            s.buf.next[i] = tisa.scalar(select(i))

        compiled = compile_instruction(sample, "write", TisaParser.parse(write))
        sim = Simulator(sample.state)
        for i in (0, 1):
            sim.execute(compiled, [i])
        self.assertEqual(sim.banks["buf"][:2], [6, 4])
