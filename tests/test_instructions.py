import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import tisa
from examples.sample.instructions import sample
from tisa.instructions.simulator import Simulator
from tisa.nodes import BankAccess, Binary, Comparison, Constant, Name, TileLiteral
from tisa.verifier.symbolic_executor import SymbolicExecutor


class DefinitionTest(unittest.TestCase):
    def test_schedule_export_uses_target_slot_stride(self):
        @tisa.state
        class Layout:
            dram: tisa.i8[2]
            scratch: tisa.i8[2, 2, 2]

        isa = tisa.ISA("test", state=Layout, c_exporter=tisa.CExporter(slot_strides={"scratch": 32}))

        @isa.instruction(c="load({dst});")
        def load(dst: tisa.u32):
            tisa.requires(dst < 2)

        @isa.contract
        def contract(A: tisa.i8[1], *, C: tisa.i8[1]):
            tisa.ensure(C[0] == A[0])

        @isa.schedule(implements=contract)
        def kernel(A, *, C):
            s = tisa.get_state()
            tisa.place(A, in_bank=s.dram)
            tisa.place(C, in_bank=s.dram)
            slot = s.scratch[1]
            isa.load(slot)

        with TemporaryDirectory() as work:
            path = Path(work) / "kernel.c"
            kernel.export(path, shape={})
            source = path.read_text()
        self.assertIn("void kernel(const int8_t *A, int8_t *C)", source)
        self.assertIn("load(32);", source)

    def test_unsigned_tensor_casts_verify_and_export(self):
        @tisa.state
        class Layout:
            src: tisa.i32[1]
            dst: tisa.u16[2]

        isa = tisa.ISA("unsigned_cast", state=Layout, c_exporter=tisa.CExporter())

        @isa.instruction(c="cast_pair({src}, {dst});")
        def cast_pair(src: tisa.u16, dst: tisa.u16):
            s = tisa.get_state()
            tisa.requires(src == 0, dst == 0)
            s.dst.next[dst] = tisa.cast(s.src[src], dtype="u16", overflow="wrap")
            s.dst.next[dst + 1] = tisa.cast(s.src[src], dtype="u16", overflow="saturate")

        @isa.contract
        def converted(A: tisa.i32[1], *, C: tisa.u16[2]):
            tisa.requires(A[0] == -1)
            tisa.ensure(C[0] == 65535, C[1] == 0)
            tisa.ensure(C[0] == tisa.cast(A[0], dtype="u16", overflow="wrap"))

        @isa.schedule(implements=converted)
        def convert(A, *, C):
            s = tisa.get_state()
            tisa.place(A, in_bank=s.src)
            tisa.place(C, in_bank=s.dst)
            isa.cast_pair(tisa.base(A), tisa.base(C))

        verifier = tisa.ScheduleVerifier()
        self.assertTrue(verifier.test(convert, inputs={"A": [-1]}))
        self.assertTrue(verifier.verify(convert))
        with TemporaryDirectory() as work:
            path = Path(work) / "convert.c"
            convert.export(path, shape={})
            self.assertIn("void convert(const int32_t *A, uint16_t *C)", path.read_text())

    def test_c_template_validates_operands(self):
        isa = tisa.ISA("test")

        def emit(value: tisa.u16, *, channel: tisa.u16):
            tisa.requires(value > 0, channel < 3)

        with self.assertRaisesRegex(ValueError, "unknown C template operand 'wrong'"):
            isa.instruction(c="send({wrong});")(emit)
        with self.assertRaisesRegex(ValueError, "invalid C template"):
            isa.instruction(c="send({value);")(emit)
        with self.assertRaisesRegex(ValueError, "use plain operand names"):
            isa.instruction(c="send({value:x});")(emit)
        template = "{{ send({value}, {channel}); }}"
        self.assertIs(isa.instruction(c=template)(emit), emit)
        self.assertEqual(isa._instructions["emit"].c, template)

    def test_schedule_binds_keyword_only_operands(self):
        @tisa.state
        class Layout:
            dram: tisa.i8[2]

        isa = tisa.ISA("test", state=Layout)

        @isa.instruction(c="copy({src}, {dst});")
        def copy(src: tisa.u16, *, dst: tisa.u16):
            s = tisa.get_state()
            tisa.requires(src < 2, dst < 2)
            s.dram.next[dst] = s.dram[src]

        @isa.contract
        def contract(A: tisa.i8[1], *, C: tisa.i8[1]):
            tisa.ensure(C[0] == A[0])

        def valid(A, *, C):
            s = tisa.get_state()
            tisa.place(A, in_bank=s.dram)
            tisa.place(C, in_bank=s.dram)
            isa.copy(dst=tisa.base(C), src=tisa.base(A))

        def positional_dst(A, *, C):
            isa.copy(0, 1)

        def missing_dst(A, *, C):
            isa.copy(0)

        def duplicate_src(A, *, C):
            isa.copy(0, src=0, dst=1)

        def unknown_keyword(A, *, C):
            isa.copy(0, dst=1, extra=2)

        register = isa.schedule(implements=contract)
        self.assertTrue(tisa.ScheduleVerifier().verify(register(valid), shape={}))
        for body, message in (
            (positional_dst, "too many positional arguments"),
            (missing_dst, "missing a required (keyword-only )?argument: 'dst'"),
            (duplicate_src, "multiple values for argument 'src'"),
            (unknown_keyword, "unexpected keyword argument 'extra'"),
        ):
            with self.subTest(body=body.__name__), self.assertRaisesRegex(ValueError, message):
                register(body)

    def test_state_lookup_is_scoped_to_instruction(self):
        @tisa.state
        class Layout:
            buf: tisa.i8[4]

        isa = tisa.ISA("layout", state=Layout)
        with self.assertRaisesRegex(AttributeError, "undeclared state field spad"):
            @isa.instruction
            def bad(a: tisa.u32):
                s = tisa.get_state()
                s.buf.next[a] = s.spad[a]

        with self.assertRaisesRegex(RuntimeError, "active"):
            tisa.get_state()

    def test_scalar_buffer_and_single_tile_layout(self):
        @tisa.state
        class Layout:
            counter: tisa.i32
            buf: tisa.i32[1]
            tile: tisa.i8[2, 3]

        isa = tisa.ISA("layout", state=Layout)
        self.assertIs(isa.state, Layout)
        self.assertIs(isa.state.tile, isa.state["tile"])
        with self.assertRaises(KeyError):
            isa.state["missing"]
        with self.assertRaises(TypeError):
            isa.state["tile"] = tisa.i8
        self.assertIsNone(isa.state.counter.shape)
        self.assertEqual(isa.state.buf.shape, (1,))
        self.assertEqual(isa.state.tile.shape, (2, 3))
        self.assertIs(isa.state.tile.dtype, tisa.i8)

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

        @isa.instruction
        def update(dst: tisa.u32, value: tisa.u32):
            s = tisa.get_state()
            offset = tisa.read_scalar(s.reg[0])
            tisa.requires(dst < 4, value < 100, offset < 4)
            s.reg.next[0] = tisa.scalar(dst)
            s.buf.next[dst] = tisa.select_tile(
                value == 0, tisa.tile_literal([-7]),
                tisa.cast(s.buf[offset] + tisa.tile_literal([3]), dtype="i32", overflow="wrap"),
            )

        simulation = Simulator(isa.state)
        simulation.banks["buf"] = [10, 20, 30, 40]
        simulation.banks["reg"] = [1]
        definition = isa._instructions["update"]
        simulation.execute(definition, [2, 1])
        self.assertEqual(simulation.banks["buf"], [10, 20, 23, 40])
        self.assertEqual(simulation.banks["reg"], [2])
        simulation.execute(definition, [0, 0])
        self.assertEqual(simulation.banks["buf"], [-7, 20, 23, 40])

    def test_inferred_reads_and_optional_write_bound(self):
        @tisa.state
        class Layout:
            regs: tisa.i32[4]
            buf: tisa.i32[4]

        isa = tisa.ISA("bounded", state=Layout)

        @isa.instruction
        def update(mode: tisa.u32):
            s = tisa.get_state()
            tisa.requires(tisa.read_scalar(s.regs[0]) < 4)
            dst = tisa.read_scalar(s.regs[1])
            tisa.writes_within(s.buf[0:2])
            s.buf.next[dst] = tisa.select_tile(
                mode == 0, s.buf[0], s.buf[tisa.read_scalar(s.regs[2])]
            )

        definition = isa._instructions["update"]
        self.assertEqual({str(read) for read in definition.reads}, {
            "$regs[0]", "$regs[1]", "$regs[2]", "$buf[0]", "$buf[$regs[2]]",
        })
        simulation = Simulator(isa.state)
        simulation.banks["buf"] = [2, 3, 5, 7]
        simulation.execute(definition, [0])
        self.assertEqual(simulation.banks["buf"], [2, 2, 5, 7])
        simulation.banks["regs"][1] = 3
        with self.assertRaisesRegex(ValueError, "write outside declared footprint"):
            simulation.execute(definition, [0])
        self.assertEqual(simulation.banks["buf"], [2, 2, 5, 7])

    def test_disabled_write_skips_addresses_and_source(self):
        @tisa.state
        class Layout:
            buf: tisa.i8[2]

        isa = tisa.ISA("guard", state=Layout)

        @isa.instruction
        def copy(index: tisa.u32):
            s = tisa.get_state()
            tisa.requires(index <= 2)
            s.buf.next[index] = tisa.write_if(index < 2, s.buf[index])

        simulation = Simulator(isa.state)
        simulation.execute(isa._instructions["copy"], [2])
        self.assertEqual(simulation.written, set())
        simulation.execute(isa._instructions["copy"], [1])
        self.assertEqual(simulation.written, {("buf", 1)})

    def test_explicit_expression_nodes(self):
        @tisa.state
        class Layout:
            buf: tisa.i32[2]

        isa = tisa.ISA("explicit_expressions", state=Layout)

        @isa.instruction
        def decrement(a: tisa.u32):
            s = tisa.get_state()
            tisa.requires(Comparison(Name("a"), "<", Constant(2)))
            s.buf.next[a] = tisa.cast(
                Binary(BankAccess("buf", Name("a")), "+", TileLiteral(((-2,),))),
                dtype="i32",
                overflow="wrap",
            )

        simulation = Simulator(isa.state)
        simulation.execute(isa._instructions["decrement"], [1])
        self.assertEqual(simulation.banks["buf"], [1, -1])

    def test_raw_nodes_and_inferred_bank_indices(self):
        @tisa.state
        class Layout:
            regs: tisa.i32[4]
            tile: tisa.i8[2, 2]

        isa = tisa.ISA("indices", state=Layout)

        def next_index(index):
            index += 1
            return index

        @isa.instruction
        def copy(i: tisa.u16, j: tisa.u16):
            s = tisa.get_state()
            offset = next_index(s.regs[i])
            tisa.requires(i == j)
            s.regs.next[offset] = s.regs[i]

        definition = isa._instructions["copy"]
        self.assertEqual(definition.predicates, [Comparison(Name("i"), "==", Name("j"))])
        source = BankAccess("regs", Name("i"))
        self.assertEqual(definition.equations, [
            (BankAccess("regs", Binary(source, "+", Constant(1))), source)
        ])
        simulation = Simulator(isa.state)
        simulation.banks["regs"] = [2, 0, 0, 0]
        simulation.execute(definition, [0, 0])
        self.assertEqual(simulation.banks["regs"], [2, 0, 0, 2])

        for invalid in (BankAccess("tile", Constant(0)), definition.predicates[0], Name("undeclared")):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(TypeError, "integer expression"):
                @isa.instruction
                def bad(i: tisa.u16):
                    s = tisa.get_state()
                    tisa.requires(i < 4)
                    s.regs.next[invalid] = s.regs[i]

    def test_direct_nodes_without_instruction_source(self):
        isa = tisa.ISA("generated", state=sample.state)
        env = dict(tisa=tisa, Comparison=Comparison, Constant=Constant)
        exec("def copy(i: tisa.u16):\n"
             "    s = tisa.get_state()\n"
             "    tisa.requires(Comparison(i, '<', Constant(2)))\n"
             "    s.buf.next[i] = s.buf[0]\n", env)
        isa.instruction(env["copy"])
        simulation = Simulator(isa.state)
        simulation.banks["buf"][0] = 5
        simulation.execute(isa._instructions["copy"], [1])
        self.assertEqual(simulation.banks["buf"][1], 5)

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
            s.tile.next[0] = tisa.cast(
                tisa.matmul_int(s.tile[0] + literal, tisa.tile_literal([1, 0], [0, 1]))
                + (literal + literal),
                dtype="i32",
                overflow="wrap",
            )

        simulation = Simulator(isa.state)
        simulation.execute(isa._instructions["compute"], [0])
        self.assertEqual(simulation.banks["tile"], [4, -5, 10, 13])

    def test_symbolic_branches_merge_locals_and_guard_effects(self):
        @tisa.state
        class Layout:
            buf: tisa.i32[4]
            flag: tisa.i32[1]

        isa = tisa.ISA("branches", state=Layout)

        @isa.instruction
        def update(mode: tisa.u32, src: tisa.u32):
            s = tisa.get_state()
            tisa.requires(mode <= 2)
            offset = 0
            if mode == 0:
                tisa.requires(src < 4)
                offset = src
                tile = s.buf[src]
                if tisa.read_scalar(s.flag[0]) != 0:
                    s.buf.next[3] = s.buf[0]
            elif mode == 1:
                tile = s.buf[1]
            else:
                tile = s.buf[2]
            s.buf.next[offset] = tisa.cast(tile + s.buf[0], dtype="i32", overflow="wrap")

        simulation = Simulator(isa.state)
        instruction = isa._instructions["update"]
        for mode, source, flag, expected in [
            (0, 2, 1, [1, 2, 4, 1]), (0, 2, 0, [1, 2, 4, 4]),
            (1, 99, 1, [3, 2, 3, 4]), (2, 99, 1, [4, 2, 3, 4]),
        ]:
            with self.subTest(mode=mode, flag=flag):
                simulation.banks["buf"] = [1, 2, 3, 4]
                simulation.banks["flag"] = [flag]
                simulation.execute(instruction, [mode, source])
                self.assertEqual(simulation.banks["buf"], expected)
        with self.assertRaisesRegex(ValueError, "src < 4"):
            simulation.execute(instruction, [0, 99])

    def test_branch_conditions_short_circuit_and_use_incoming_state(self):
        @tisa.state
        class Layout:
            buf: tisa.i32[2]

        isa = tisa.ISA("conditions", state=Layout)

        @isa.instruction
        def update(index: tisa.u32):
            s = tisa.get_state()
            tisa.requires(index <= 2)
            s.buf.next[0] = tisa.scalar(7)
            if 0 <= index < 2 and tisa.read_scalar(s.buf[index]) == 1:
                s.buf.next[1] = s.buf[index] if index == 0 else s.buf[0]

        sim = Simulator(isa.state)
        for index, expected in ((0, [7, 1]), (1, [7, 3]), (2, [7, 3])):
            sim.banks["buf"] = [1, 3]
            sim.execute(isa._instructions["update"], [index])
            self.assertEqual(sim.banks["buf"], expected)

    def test_local_needs_a_value_on_both_paths(self):
        isa = tisa.ISA("unbound", state=sample.state)
        with self.assertRaisesRegex(UnboundLocalError, "offset.*every incoming path"):
            @isa.instruction
            def update(index: tisa.u32):
                s = tisa.get_state()
                tisa.requires(index < 2)
                if index == 0:
                    offset = 1
                s.buf.next[offset] = tisa.scalar(2)

    def test_concrete_loop_with_a_symbolic_branch(self):
        isa = tisa.ISA("loop_branch", state=sample.state)
        count = 3

        @isa.instruction
        def update(index: tisa.u32):
            s = tisa.get_state()
            tisa.requires(index < count)
            for i in range(count):
                if i == index:
                    s.buf.next[i] = tisa.scalar(i)

        sim = Simulator(isa.state)
        sim.execute(isa._instructions["update"], [2])
        self.assertEqual(sim.written, {("buf", 2)})



class SimulationTest(unittest.TestCase):
    def setUp(self):
        self.simulation = Simulator(sample.state)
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

    def test_evaluate_stages_writes_until_commit(self):
        instruction = sample._instructions["slice_copy"]
        effects = self.simulation.evaluate(instruction, [1, 0, 4])

        self.assertEqual(self.simulation.banks["buf"], [10, 20, 30, 40, 50, 60])
        self.assertEqual(self.simulation.written, set())
        self.assertEqual(effects.requirements, [])
        self.assertIsNone(effects.error)

        self.simulation.commit(effects.writes)
        self.assertEqual(self.simulation.banks["buf"], [10, 10, 20, 30, 40, 60])

    def test_symbolic_requirement_is_checked_before_a_later_access_fails(self):
        @tisa.state
        class Layout:
            enabled: tisa.i32[1]
            buf: tisa.i8[2]

        isa = tisa.ISA("guarded_copy", state=Layout)

        @isa.instruction
        def copy(dst: tisa.u16):
            state = tisa.get_state()
            tisa.requires(tisa.read_scalar(state.enabled[0]) == 1)
            state.buf.next[dst] = state.buf[0]

        executor = SymbolicExecutor(isa.state.__tisa_fields__)
        with self.assertRaisesRegex(ValueError, "operands must satisfy.*counterexample"):
            executor.execute(isa._instructions["copy"], [2])
        self.assertEqual(executor.simulator.written, set())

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
