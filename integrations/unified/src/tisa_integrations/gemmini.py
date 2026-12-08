"""Correctness-first Gemmini lowering with RISC-V scalar epilogues.

Every product uses the existing verified Gemmini 1x1 matmul. Scalar additions,
integer narrowing and ReLU execute on the RISC-V host inside the delegated kernel.
"""

import hashlib
import subprocess
import tempfile
from math import prod
from pathlib import Path

import numpy as np

import tisa

from .generate import load_module
from .patterns import coordinates, flat_index, scalar_expression
from .runtime import Kernel


class Gemmini:
    def __init__(self, *, compiler, sdk, params, simulator, work_dir, timeout=120):
        self.compiler, self.sdk, self.params, self.simulator = map(
            lambda p: Path(p).resolve(), (compiler, sdk, params, simulator)
        )
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.launches = 0
        self.completed = 0

    def prepare(self, record, goal):
        # The primitive consumes signed bytes. Additional operator rules can
        # provide other hardware lowerings through the same vendor interface.
        if not any(n["op"] in ("matmul", "conv2d") for n in record["nodes"]):
            return None
        if any(n["dtype"] != "int8" for n in record["nodes"]):
            return None
        if any(prod(n["shape"]) > 64 for n in record["nodes"]):
            return None
        work = self.work_dir / record["contract"].split(".")[-1]
        work.mkdir(exist_ok=True)
        source = vendor_source(record)
        # The goals module used by this schedule is the caller's canonical contract.
        module_path = work / "schedule.py"
        module_path.write_text(source)
        module = load_module(module_path)
        module.bind(goal)
        schedule = module.schedule
        tisa.ScheduleVerifier().verify(schedule, shape={})
        kernel = work / "kernel.c"
        module.isa.exporter.write(schedule, kernel, shape={}, symbol="delegated")
        return Kernel(record, schedule, lambda arrays: self.run(record, kernel, arrays))

    def run(self, record, kernel, arrays):
        from gemmini.schedule import matmul_weight_stationary

        shape = dict(M=1, K=1, N=1)
        tisa.ScheduleVerifier().verify(matmul_weight_stationary, shape=shape)
        with tempfile.TemporaryDirectory(
            prefix="call_", dir=kernel.parent
        ) as temporary:
            return self.run_in_directory(
                record, kernel, arrays, matmul_weight_stationary, shape, Path(temporary)
            )

    def run_in_directory(
        self, record, kernel, arrays, primitive_schedule, shape, directory
    ):
        primitive = directory / "primitive.c"
        primitive_schedule.export(primitive, shape=shape, symbol="gemmini_product")
        header = directory / "include"
        header.mkdir(exist_ok=True)
        (header / "gemmini_params.h").write_bytes(self.params.read_bytes())
        declarations = []
        for i, array in enumerate(arrays):
            values = ",".join(map(str, array.ravel().tolist()))
            declarations.append(f"int8_t input_{i}[] = {{{values}}};")
        output = record["nodes"][-1]
        count = prod(output["shape"])
        args = ",".join([f"input_{i}" for i in range(len(arrays))] + ["output"])
        driver = (
            "\n".join(declarations)
            + f'\nint8_t output[{count}];\nint main(void) {{ delegated({args}); puts("TISA_BEGIN"); for (int i=0;i<{count};++i) printf("%d\\n",(int)output[i]); puts("TISA_END"); return 0; }}\n'
        )
        source = directory / "driver.c"
        source.write_text(
            "#include <stdio.h>\n"
            + primitive.read_text()
            + "\n"
            + kernel.read_text()
            + "\n"
            + driver
        )
        digest = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
        elf = directory / f"{digest}.elf"
        if not elf.exists():
            subprocess.run(
                [
                    str(self.compiler),
                    "-O2",
                    "-ffunction-sections",
                    "-fdata-sections",
                    "-march=rv64gc",
                    "-mabi=lp64d",
                    "-specs=htif.specs",
                    "-Wl,--gc-sections",
                    f"-I{directory}",
                    f"-I{self.sdk}",
                    str(source),
                    "-o",
                    str(elf),
                ],
                check=True,
                capture_output=True,
            )
        self.launches += 1
        result = subprocess.run(
            [
                str(self.simulator),
                "+permissive",
                "+max-cycles=1000000",
                f"+loadmem={elf}",
                "+permissive-off",
                str(elf),
            ],
            cwd=self.simulator.parent,
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )
        if (
            result.returncode
            or "TISA_BEGIN\n" not in result.stdout
            or "\nTISA_END" not in result.stdout
        ):
            raise RuntimeError(
                f"Gemmini execution failed: {result.stdout}\n{result.stderr}"
            )
        payload = result.stdout.split("TISA_BEGIN\n", 1)[1].split("\nTISA_END", 1)[0]
        values = [int(line) for line in payload.splitlines()]
        if len(values) != count or any(v < -128 or v > 127 for v in values):
            raise RuntimeError("invalid accelerator result")
        self.completed += 1
        return np.array(values, dtype=np.int8).reshape(output["shape"])


def vendor_source(record):
    lookup = {n["name"]: n for n in record["nodes"]}
    inputs = [n for n in record["nodes"] if n["op"] == "input"]
    output = record["nodes"][-1]
    # One state bank per tensor makes ownership and intermediate clobbers explicit.
    lines = ["import tisa", "from tisa import u16", "@tisa.state", "class State:"]
    lines += [
        f"    b_{n['name']}: tisa.i8[{prod(n['shape'])}]" for n in record["nodes"]
    ]
    lines += ["isa = tisa.ISA('unified_gemmini', state=State)"]
    c_functions, calls = [], []
    for node in record["nodes"]:
        if node["op"] == "input":
            continue
        name = node["name"]

        def read(parent, index):
            return f"s.b_{parent['name']}[tisa.grid({flat_index(parent['shape'], index)}, 1, 1, 1)]"

        def cast(v, dtype):
            return f"tisa.cast(({v}), dtype='i8', overflow='wrap')"

        def positive(v):
            return f"tisa.cast(({v}), dtype='u32', overflow='saturate')"

        parameters = ", ".join(
            [n["name"] for n in inputs]
            + [
                f"buf_{n['name']}"
                for n in record["nodes"]
                if n["op"] != "input" and n is not output
            ]
            + ["Y"]
        )
        calls.append(f"    isa.op_{name}({prod(node['shape'])})")
        lines += [
            f'@isa.instruction(c="op_{name}({parameters});")',
            f"def op_{name}(extent: u16):",
            f"    tisa.requires(extent == {prod(node['shape'])})",
            "    s = tisa.get_state()",
        ]
        for index in coordinates(node["shape"]):
            value = scalar_expression(
                node,
                index,
                lookup,
                read,
                cast,
                positive,
                lambda a, b: f"tisa.dot_int({a}, {b})",
            )
            lines.append(
                f"    s.b_{name}.next[tisa.grid({flat_index(node['shape'], index)}, 1, 1, 1)] = {value}"
            )

        def pointer(n):
            return (
                n["name"]
                if n["op"] == "input"
                else ("Y" if n is output else f"buf_{n['name']}")
            )

        def c_read(n, index):
            return f"{pointer(n)}[{flat_index(n['shape'], index)}]"

        body = []
        for index in coordinates(node["shape"]):
            # Use a hardware multiply for every term, preserving byte input semantics.
            if node["op"] in ("matmul", "conv2d"):
                a, b = [lookup[k] for k in node["inputs"]]
                if node["op"] == "matmul":
                    terms = [
                        (c_read(a, (index[0], k)), c_read(b, (k, index[1])))
                        for k in range(a["shape"][1])
                    ]
                else:
                    batch, channel, y, x = index
                    terms = [
                        (
                            c_read(a, (batch, c, y + r, x + s)),
                            c_read(b, (channel, c, r, s)),
                        )
                        for c in range(b["shape"][1])
                        for r in range(b["shape"][2])
                        for s in range(b["shape"][3])
                    ]
                value = " + ".join(f"(uint32_t)product({a}, {b})" for a, b in terms)
                value = f"narrow({value})"
            else:
                value = scalar_expression(
                    node,
                    index,
                    lookup,
                    c_read,
                    lambda v, d: f"narrow((uint32_t)({v}))",
                    lambda v: f"positive({v})",
                )
            body.append(
                f"{pointer(node)}[{flat_index(node['shape'], index)}] = {value};"
            )
        c_parameters = ", ".join(
            [f"const int8_t *{n['name']}" for n in inputs]
            + [
                f"int8_t *buf_{n['name']}"
                for n in record["nodes"]
                if n["op"] != "input" and n is not output
            ]
            + ["int8_t *Y"]
        )
        c_functions.append(
            f"static void op_{name}({c_parameters}) {{ {' '.join(body)} }}"
        )
    preamble = (
        "static int8_t narrow(uint32_t v) { int32_t b = v & 255; return (int8_t)(b < 128 ? b : b - 256); }\n"
        "static int32_t positive(int32_t v) { return v < 0 ? 0 : v; }\n"
        "static int32_t product(int8_t a, int8_t b) { int32_t c; gemmini_product(&a, &b, &c); return c; }\n"
        + "\n".join(c_functions)
    )
    prologue = tuple(
        f"int8_t buf_{n['name']}[{prod(n['shape'])}];"
        for n in record["nodes"]
        if n["op"] != "input" and n is not output
    )
    lines += [
        f"isa.exporter = tisa.CExporter(preamble={preamble!r}, prologue={prologue!r})",
        "def bind(goal):",
        "    global schedule",
        "    @isa.schedule(implements=goal)",
    ]

    def annotation(n):
        return f"tisa.i8[{', '.join(map(str, n['shape']))}]"

    params = [f"{n['name']}: {annotation(n)}" for n in inputs] + [
        "*",
        f"Y: {annotation(output)}",
    ]
    lines += [
        f"    def implementation({', '.join(params)}):",
        "        s = isa.locations",
    ]
    for n in inputs:
        lines.append(f"        tisa.place({n['name']}, in_bank=s.b_{n['name']})")
    lines.append(f"        tisa.place(Y, in_bank=s.b_{output['name']})")
    for n in record["nodes"]:
        if n["op"] != "input" and n is not output:
            lines.append(f"        tisa.may_overwrite(s.b_{n['name']})")
    lines += ["    " + call for call in calls]
    lines += ["    schedule = implementation"]
    return "\n".join(lines) + "\n"
