"""Write symbolic Python contracts that register when imported."""

from collections.abc import Iterable, Mapping
from itertools import count
from keyword import iskeyword
from pathlib import Path
from tempfile import TemporaryDirectory

from tisa.nodes import element_name
from tisa.utils import validate_identifier

from ..graph import GraphPattern, TensorGraph, TensorNode
from ..graph.lowering import CONCRETE_TISA_EXPRESSIONS, Index, coordinates


def annotation(value: TensorNode) -> str:
    shape = ", ".join(map(str, value.spec.shape))
    return f"tisa.i{value.spec.dtype[3:]}[{shape}]"


def contract_parameters(inputs: Mapping[str, TensorNode], output: TensorNode) -> str:
    args = [f"{key}: {annotation(value)}" for key, value in inputs.items()]
    args.extend(("*", f"Y: {annotation(output)}"))
    return ", ".join(args)


def contract_source(graph: TensorGraph, *, portable_contract: str | None = None) -> str:
    reserved = graph.inputs.keys() | set(graph.dimensions) | {"Y"}
    candidates = (f"i{number}" for number in count())
    names = (index for index in candidates if index not in reserved)
    signature = f"def {graph.name}({contract_parameters(graph.inputs, graph.root)}):"

    def ensure(indices: tuple[Index, ...], value: str) -> str:
        return f"tisa.ensure({element_name('Y', indices)} == {value})"

    if portable_contract is not None:
        loop_nest = graph.root.lower(CONCRETE_TISA_EXPRESSIONS)
        lines = [f"@tisa.portable_contract({portable_contract!r})", signature]
        for indices in coordinates(loop_nest.axes):
            lines.append(f"    {ensure(indices, loop_nest.element(indices, names))}")
        return "\n".join(lines)

    lines = ["@isa.contract", signature]
    indent = "    "
    loop_nest = graph.root.lower()
    indices = tuple(next(names) for _ in loop_nest.axes)
    for index, size in zip(indices, loop_nest.axes, strict=True):
        lines.append(f"{indent}for {index} in range({size}):")
        indent += "    "
    lines.append(f"{indent}{ensure(indices, loop_nest.element(indices, names))}")
    return "\n".join(lines)


class ContractGenerator:
    """Write importable contract modules for an ISA specified as 'module:attribute'."""

    def __init__(self, *, isa_import: str) -> None:
        module, _, attribute = isa_import.partition(":")
        if any(
            not name.isidentifier() or iskeyword(name)
            for name in (*module.split("."), attribute)
        ):
            raise ValueError(
                "isa_import must be a Python module and attribute, such as 'gemmini.instructions:gemmini'"
            )
        self._isa_import_line = f"from {module} import {attribute} as isa"

    def generate(
        self, patterns: Iterable[GraphPattern | TensorGraph], *, path: str | Path
    ) -> Path:
        """Write the contract module and return its path."""
        source = self._module_source(tuple(patterns))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory) / path.name
            temporary.write_text(source, encoding="utf-8")
            temporary.replace(path)
        return path

    def _module_source(self, patterns: tuple[GraphPattern | TensorGraph, ...]) -> str:
        names = [validate_identifier(pattern.name) for pattern in patterns]
        contract_names = set(names)
        reserved = {"isa", "tisa", "range", "sum"}
        if (
            not names
            or len(names) != len(contract_names)
            or any(name in reserved or iskeyword(name) for name in names)
        ):
            raise ValueError("provide unique, nonreserved Python contract names")

        contracts = []
        dimensions = {}
        for pattern in patterns:
            graph = (
                pattern if isinstance(pattern, TensorGraph) else TensorGraph(pattern)
            )
            symbols = dict.fromkeys(graph.dimensions)
            for name in graph.inputs:
                validate_identifier(name)
            if (graph.inputs.keys() | symbols.keys()) & (reserved | {"Y"}):
                raise ValueError(f"{graph.name}: reserved tensor or dimension name")
            if graph.inputs.keys() & symbols.keys() or symbols.keys() & contract_names:
                raise ValueError(
                    f"{graph.name}: dimension names must differ from tensor and contract names"
                )
            dimensions.update(symbols)
            contracts.append(contract_source(graph))

        sections = [f"import tisa\n{self._isa_import_line}"]
        if dimensions:
            assignments = ", ".join(dimensions) + ("," if len(dimensions) == 1 else "")
            sections.append(f"{assignments} = tisa.dims({' '.join(dimensions)!r})")
        return "\n\n\n".join([*sections, *contracts]) + "\n"


def generate_contracts(
    patterns: Iterable[GraphPattern | TensorGraph], *, isa_import: str, path: str | Path
) -> Path:
    """Write contracts for the ISA identified by a 'module:attribute' import path."""
    return ContractGenerator(isa_import=isa_import).generate(patterns, path=path)
