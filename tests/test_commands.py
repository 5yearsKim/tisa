import ast
import inspect
import unittest

import tisa
from tisa import commands
from tisa.commands import COMMAND_CONTEXTS, Part
from tisa.parser import TisaParser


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
        self.assertEqual(COMMAND_CONTEXTS["cast"], {Part.GOAL, Part.INSTRUCTION})
        self.assertEqual(
            {name for name, parts in COMMAND_CONTEXTS.items() if Part.SCHEDULE in parts},
            {"base", "get_state", "may_overwrite", "named", "place", "requires"},
        )
        self.assertNotIn("cycles", COMMAND_CONTEXTS)
        for name in COMMAND_CONTEXTS:
            self.assertIs(getattr(commands, name), getattr(tisa, name))

    def test_cast_rejects_unknown_options(self):
        def bad_goal(A: tisa.i32[1], *, C: tisa.i32[1]):
            tisa.ensure(C[0] == tisa.cast(A[0], dtype="i16", overflow="wrap"))

        with self.assertRaisesRegex(ValueError, "unsupported cast dtype 'i16'"):
            tisa.portable_goal("test.bad_cast")(bad_goal)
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

        @isa.goal
        def copy(A: tisa.i8[1], *, C: tisa.i8[1]):
            tisa.ensure(C[0] == A[0])

        def bad_goal(A: tisa.i8[1], *, C: tisa.i8[1]):
            commands.place(A)
            tisa.ensure(C[0] == A[0])

        def bad_schedule(A, *, C):
            commands.ensure(C[0] == A[0])

        def bad_instruction(i: tisa.u16):
            commands.minimize(tisa.cycles)

        for decorator, body, command, part in (
            (isa.goal, bad_goal, "place", Part.GOAL),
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
