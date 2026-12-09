"""Build concrete matcher records for compiler bundles."""

import hashlib
import json
from collections.abc import Iterable
from keyword import iskeyword

from tisa.utils import validate_identifier

from ..ops.add import Add
from ..ops.matmul import Matmul
from ..ops.nn.conv2d import CONV2D_ATTRIBUTES, Conv2d
from ..ops.nn.relu import Relu
from .graph import TensorGraph
from .node import InputNode

OPERATION_NAMES = {Add: "add", Conv2d: "conv2d", Matmul: "matmul", Relu: "relu"}


def pattern_record(name: str, nodes: list[dict], output: str) -> dict:
    raw = json.dumps(nodes, sort_keys=True)
    digest = hashlib.sha256(raw.encode()).hexdigest()[:24]
    return {
        "name": name,
        "contract": f"generated.p_{digest}",
        "nodes": nodes,
        "output": output,
    }


def convert_graph_to_record(graph: TensorGraph) -> dict:
    """Build a concrete matcher record from a tensor graph."""
    if graph.dimensions:
        raise ValueError(
            f"{graph.name}: compiler adapter generation requires concrete tensor shapes"
        )
    names = {node: name for name, node in graph.named_nodes.items()}
    nodes = []
    for name, node in graph.named_nodes.items():
        if validate_identifier(name) in {"Y", "tisa"} or iskeyword(name):
            raise ValueError(f"{graph.name}: reserved tensor name {name!r}")
        op = "input" if isinstance(node, InputNode) else OPERATION_NAMES.get(type(node))
        if op is None:
            raise ValueError(
                f"{graph.name}: unsupported compiler operator {type(node).__name__}"
            )
        nodes.append(
            dict(
                name=name,
                op=op,
                inputs=[names[parent] for parent in node.operands],
                attrs=dict(CONV2D_ATTRIBUTES) if op == "conv2d" else {},
                shape=list(node.spec.shape),
                dtype=node.spec.dtype,
            )
        )
    return pattern_record(graph.name, nodes, names[graph.root])


def compiler_pattern_records(graphs: Iterable[TensorGraph]) -> list[dict]:
    records = [convert_graph_to_record(graph) for graph in graphs]
    names = [record["name"] for record in records]
    if (
        not names
        or len(set(names)) != len(names)
        or any(
            not name.isidentifier() or iskeyword(name) or name == "tisa"
            for name in names
        )
    ):
        raise ValueError("provide unique Python pattern names")
    return records
