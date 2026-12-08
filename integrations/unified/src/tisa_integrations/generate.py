"""Emit inspectable portable goals and compiler registrations."""

import json
from collections.abc import Iterable
from pathlib import Path

from .adapter.torch import TorchAdapter
from .adapter.tvm import TVMAdapter
from .goal_generator.generator import goal_source
from .graph import TensorGraph
from .graph.records import compiler_pattern_records, convert_record_to_graph
from .patterns import capture
from .runtime import load_module as load_module

ADAPTERS = {"torch": TorchAdapter, "tvm": TVMAdapter}


def generate(patterns, signatures, compilers, output_dir):
    if len(patterns) != len(signatures) or not patterns:
        raise ValueError("provide one signature per pattern")
    graphs = (
        convert_record_to_graph(capture(fn, signature))
        for fn, signature in zip(patterns, signatures, strict=True)
    )
    return generate_bundle(graphs, compilers=compilers, output_dir=output_dir)


def generate_bundle(
    graphs: Iterable[TensorGraph], *, compilers: Iterable[str], output_dir: str | Path
) -> Path:
    """Generate portable goals and compiler adapters for the same concrete graphs."""
    compiler_names = tuple(dict.fromkeys(compilers))
    if not compiler_names or set(compiler_names) - ADAPTERS.keys():
        raise ValueError("supported compiler names are torch and tvm")
    graphs = tuple(graphs)
    records = compiler_pattern_records(graphs)
    goals = [
        goal_source(graph, portable_contract=record["contract"])
        for graph, record in zip(graphs, records, strict=True)
    ]
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "patterns.json").write_text(json.dumps(records, indent=2) + "\n")
    (directory / "goals.py").write_text("import tisa\n\n" + "\n\n".join(goals) + "\n")
    for compiler in compiler_names:
        ADAPTERS[compiler].generate(graphs, path=directory / f"{compiler}_adapter.py")
    return directory
