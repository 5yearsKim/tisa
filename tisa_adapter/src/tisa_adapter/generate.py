"""Emit inspectable portable contracts and compiler registrations."""

import json
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

from .adapter.torch import TorchAdapter
from .adapter.tvm import TVMAdapter
from .contract_generator.generator import contract_source
from .graph import TensorGraph
from .graph.records import compiler_pattern_records

ADAPTERS = {"torch": TorchAdapter, "tvm": TVMAdapter}


def _write_portable_contracts(
    graphs: tuple[TensorGraph, ...], records: list[dict], path: Path
) -> Path:
    contracts = [
        contract_source(graph, portable_contract=record["contract"])
        for graph, record in zip(graphs, records, strict=True)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(
            "import tisa\n\n" + "\n\n".join(contracts) + "\n", encoding="utf-8"
        )
        temporary.replace(path)
    return path


def generate_portable_contracts(graphs: Iterable[TensorGraph], *, path: str | Path) -> Path:
    """Write the portable contracts for concrete graphs without generating adapters."""
    graphs = tuple(graphs)
    return _write_portable_contracts(graphs, compiler_pattern_records(graphs), Path(path))


def generate_bundle(
    graphs: Iterable[TensorGraph], *, compilers: Iterable[str], output_dir: str | Path
) -> Path:
    """Generate portable contracts and compiler adapters for the same concrete graphs."""
    compiler_names = tuple(dict.fromkeys(compilers))
    if not compiler_names or set(compiler_names) - ADAPTERS.keys():
        raise ValueError("supported compiler names are torch and tvm")
    graphs = tuple(graphs)
    records = compiler_pattern_records(graphs)
    directory = Path(output_dir)
    _write_portable_contracts(graphs, records, directory / "contracts.py")
    (directory / "patterns.json").write_text(json.dumps(records, indent=2) + "\n")
    for compiler in compiler_names:
        ADAPTERS[compiler].generate(graphs, path=directory / f"{compiler}_adapter.py")
    return directory
