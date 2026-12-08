"""Typed Torch patterns shared by the goal generator and compiler matchers."""

import inspect
import operator

import torch
from torch.fx import symbolic_trace
from torch.fx.passes.shape_prop import ShapeProp

from .graph.records import pattern_record
from .graph.spec import TensorSpec
from .ops.nn.conv2d import CONV2D_ATTRIBUTES


def pattern(function):
    """Mark a pure Torch function as a delegation pattern."""
    return function


TORCH_OPERATIONS = {
    torch.matmul: "matmul",
    operator.matmul: "matmul",
    torch.add: "add",
    operator.add: "add",
    torch.relu: "relu",
    torch.nn.functional.relu: "relu",
    torch.nn.functional.conv2d: "conv2d",
}


def normalize_torch_call(
    node: torch.fx.Node,
) -> tuple[str, tuple[torch.fx.Node, ...], dict[str, int]]:
    """Read the operation, tensor operands, and attributes of a supported FX call."""
    op = TORCH_OPERATIONS.get(node.target) if node.op == "call_function" else None
    if op is None:
        raise ValueError(f"unsupported Torch pattern node {node.op}: {node.target}")
    count = 1 if op == "relu" else 2
    inputs = node.args[:count]
    if len(inputs) != count or not all(
        isinstance(arg, torch.fx.Node) for arg in inputs
    ):
        raise ValueError("operator inputs must be tensors")

    attrs = {}
    if op == "conv2d":
        options = dict(
            zip(("bias", "stride", "padding", "dilation", "groups"), node.args[2:])
        ) | dict(node.kwargs)
        attrs = dict(CONV2D_ATTRIBUTES)
        defaults = {"bias": None, **attrs}
        for key, value in options.items():
            expected = defaults.get(key)
            if value != expected and value != (expected, expected):
                raise ValueError(f"unsupported conv2d option {key}={value}")
    elif len(node.args) != count or any(
        k != "alpha" or v != 1 for k, v in node.kwargs.items()
    ):
        raise ValueError(f"unsupported {op} options")
    return op, inputs, attrs


def capture(function, signature):
    names = tuple(inspect.signature(function).parameters)
    if tuple(signature) != names:
        raise ValueError("signature entries must follow the function's input order")
    gm = symbolic_trace(function)
    ShapeProp(gm).propagate(*(spec.empty() for spec in signature.values()))
    nodes = []
    for node in gm.graph.nodes:
        if node.op == "output":
            if not isinstance(node.args[0], torch.fx.Node):
                raise ValueError("patterns must have one tensor output")
            output = node.args[0].name
            continue
        attrs = {}
        if node.op == "placeholder":
            op, inputs = "input", []
        else:
            op, operands, attrs = normalize_torch_call(node)
            inputs = [arg.name for arg in operands]
        meta = node.meta["tensor_meta"]
        spec = TensorSpec(tuple(meta.shape), str(meta.dtype).removeprefix("torch."))
        nodes.append(
            dict(
                name=node.name,
                op=op,
                inputs=inputs,
                attrs=attrs,
                shape=list(spec.shape),
                dtype=spec.dtype,
            )
        )
    lookup = {n["name"]: n for n in nodes}
    if any(n["name"] in {"Y", "tisa"} for n in nodes):
        raise ValueError("Y and tisa are reserved names")
    for node in nodes:
        if node["op"] == "matmul" and any(
            len(lookup[name]["shape"]) != 2 for name in node["inputs"]
        ):
            raise ValueError("initial matmul support requires two rank-two matrices")
    if output != nodes[-1]["name"] or nodes[-1]["op"] == "input":
        raise ValueError("expected a computation with one terminal output")
    used = {output}
    for node in reversed(nodes):
        if node["name"] in used:
            used.update(node["inputs"])
    if any(n["name"] not in used for n in nodes):
        raise ValueError("unused inputs or operations in pattern")
    return pattern_record(function.__name__, nodes, output)
