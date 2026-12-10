"""Build hardware-neutral reference schedules for concrete tensor graphs."""

from collections.abc import Iterable
from dataclasses import replace
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

from tisa.contracts.definition import ContractDefinition

from tisa_adapter import Implementation, Kernel, TensorGraph, TensorSpec, load_module
from tisa_adapter.contract_generator.generator import contract_parameters
from tisa_adapter.graph.lowering import CONCRETE_TISA_EXPRESSIONS, Index, coordinates
from tisa_adapter.graph.records import compiler_pattern_records


def create_reference_implementation(
    graphs: Iterable[TensorGraph], *, work_dir: str | Path
) -> Implementation:
    """Supply reference schedules for compilation and save their TISA source."""
    graphs = tuple(graphs)
    graphs_by_contract = {
        record["contract"]: graph
        for record, graph in zip(compiler_pattern_records(graphs), graphs, strict=True)
    }
    work_dir = Path(work_dir)

    def implementation(contract: ContractDefinition) -> Kernel | None:
        graph = graphs_by_contract.get(contract.name)
        if graph is None:
            return None
        path = work_dir / contract.name.rsplit(".", 1)[-1] / "schedule.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory) / path.name
            temporary.write_text(_schedule_source(graph), encoding="utf-8")
            temporary.replace(path)
        return Kernel(load_module(path).bind(contract))

    return implementation


def _schedule_source(graph: TensorGraph) -> str:
    """Lower the graph into one abstract instruction with input and output banks."""

    def read_input(name: str, spec: TensorSpec, indices: tuple[Index, ...]) -> str:
        offset = 0
        for size, index in zip(spec.shape, indices, strict=True):
            offset = offset * int(size) + int(index)
        return f"s.b_{name}[{offset}]"

    emitter = replace(
        CONCRETE_TISA_EXPRESSIONS,
        read=read_input,
        multiply=lambda left, right: f"tisa.dot_int({left}, {right})",
    )
    output = graph.root.lower(emitter)
    count = prod(map(int, output.axes))
    isa_name = "isa"
    while isa_name in graph.inputs:
        isa_name += "_"
    lines = ["import tisa", "", "@tisa.state", "class State:"]
    for name, node in (*graph.inputs.items(), ("Y", graph.root)):
        dtype = node.spec.dtype.removeprefix("int")
        size = prod(map(int, node.spec.shape))
        lines.append(f"    b_{name}: tisa.i{dtype}[{size}]")
    lines += [
        "",
        f"{isa_name} = tisa.ISA('reference', state=State)",
        "",
        f"@{isa_name}.instruction",
        "def compute(elements: tisa.u64):",
        f"    tisa.requires(elements == {count})",
        "    s = tisa.get_state()",
    ]
    for offset, indices in enumerate(coordinates(output.axes)):
        value = output.element(indices, iter(()))
        lines.append(f"    s.b_Y.next[{offset}] = {value}")
    lines += [
        "",
        "def bind(contract):",
        f"    @{isa_name}.schedule(implements=contract)",
        f"    def reference({contract_parameters(graph.inputs, graph.root)}):",
    ]
    for name in (*graph.inputs, "Y"):
        lines.append(
            f"        tisa.place({name}, in_bank={isa_name}.locations.b_{name})"
        )
    lines += [f"        {isa_name}.compute({count})", "    return reference"]
    return "\n".join(lines) + "\n"
