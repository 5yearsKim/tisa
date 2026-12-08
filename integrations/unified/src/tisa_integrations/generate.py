"""Emit inspectable portable goals and compiler registrations."""

import importlib.util
import json
from pathlib import Path

from .patterns import capture, coordinates, scalar_expression


def load_module(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(
        f"tisa_generated_{path.stem}_{abs(hash(str(path)))}", path
    )
    module = importlib.util.module_from_spec(spec)
    exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
    return module


def goal_source(record):
    lookup = {n["name"]: n for n in record["nodes"]}
    inputs = [n for n in record["nodes"] if n["op"] == "input"]
    output = lookup[record["output"]]

    def annotation(n):
        shape = ", ".join(map(str, n["shape"]))
        return f"tisa.i{n['dtype'][3:]}[{shape}]"

    arguments = [f"{n['name']}: {annotation(n)}" for n in inputs]
    arguments += ["*", f"Y: {annotation(output)}"]
    lines = [
        f"@tisa.portable_goal({record['contract']!r})",
        f"def {record['name']}({', '.join(arguments)}):",
    ]

    def read(n, index):
        if n["op"] == "input":
            return f"{n['name']}[{', '.join(map(str, index))}]"
        return scalar_expression(n, index, lookup, read, cast, positive)

    def cast(value, dtype):
        return f"tisa.cast(({value}), dtype='i{dtype[3:]}', overflow='wrap')"

    def positive(value):
        return f"tisa.cast(({value}), dtype='u32', overflow='saturate')"

    for index in coordinates(output["shape"]):
        lines.append(
            f"    tisa.ensure(Y[{', '.join(map(str, index))}] == {read(output, index)})"
        )
    return "\n".join(lines)


def generate(patterns, signatures, compilers, output_dir):
    if len(patterns) != len(signatures) or not patterns:
        raise ValueError("provide one signature per pattern")
    if not compilers or set(compilers) - {"torch", "tvm"}:
        raise ValueError("supported compiler names are torch and tvm")
    records = [capture(fn, signature) for fn, signature in zip(patterns, signatures)]
    names = [r["name"] for r in records]
    if len(set(names)) != len(names) or any(
        not name.isidentifier() or name == "tisa" for name in names
    ):
        raise ValueError("pattern names must be unique Python identifiers")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "patterns.json").write_text(json.dumps(records, indent=2) + "\n")
    (directory / "goals.py").write_text(
        "import tisa\n\n" + "\n\n".join(goal_source(r) for r in records) + "\n"
    )
    for compiler in dict.fromkeys(compilers):
        (directory / f"{compiler}_adapter.py").write_text(
            "from pathlib import Path\n"
            "from tisa_integrations.runtime import Bundle\n"
            f"from tisa_integrations.{compiler}_adapter import integrate\n\n"
            "def install(vendor):\n"
            "    bundle = Bundle(Path(__file__).parent, vendor)\n"
            "    return integrate(bundle)\n"
        )
    return directory
