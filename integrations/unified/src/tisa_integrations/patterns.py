"""Typed Torch patterns shared by the goal generator and compiler matchers."""

import hashlib
import inspect
import itertools
import json
import operator
from dataclasses import dataclass
from math import prod

import torch
from torch.fx import symbolic_trace
from torch.fx.passes.shape_prop import ShapeProp


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple[int, ...]
    dtype: str = "int8"

    def __post_init__(self):
        if (
            self.dtype not in ("int8", "int32")
            or not self.shape
            or any(type(n) is not int or n <= 0 for n in self.shape)
        ):
            raise ValueError("expected a positive static shape and int8 or int32 dtype")

    def empty(self):
        return torch.zeros(self.shape, dtype=getattr(torch, self.dtype))


def pattern(function):
    """Mark a pure Torch function as a delegation pattern."""
    return function


def capture(function, signature):
    names = tuple(inspect.signature(function).parameters)
    if tuple(signature) != names:
        raise ValueError("signature entries must follow the function's input order")
    gm = symbolic_trace(function)
    ShapeProp(gm).propagate(*(spec.empty() for spec in signature.values()))
    nodes = []
    supported = {
        torch.matmul: "matmul",
        operator.matmul: "matmul",
        torch.add: "add",
        operator.add: "add",
        torch.relu: "relu",
        torch.nn.functional.relu: "relu",
        torch.nn.functional.conv2d: "conv2d",
    }
    for node in gm.graph.nodes:
        if node.op == "output":
            if not isinstance(node.args[0], torch.fx.Node):
                raise ValueError("patterns must have one tensor output")
            output = node.args[0].name
            continue
        attrs = {}
        if node.op == "placeholder":
            op, inputs = "input", []
        elif node.op == "call_function" and node.target in supported:
            op = supported[node.target]
            if not all(
                isinstance(arg, torch.fx.Node)
                for arg in node.args[: 2 if op in ("matmul", "conv2d", "add") else 1]
            ):
                raise ValueError("operator inputs must be tensors")
            count = 1 if op == "relu" else 2
            inputs = [arg.name for arg in node.args[:count]]
            if op == "conv2d":
                options = dict(
                    zip(
                        ("bias", "stride", "padding", "dilation", "groups"),
                        node.args[2:],
                    )
                ) | dict(node.kwargs)
                defaults = {
                    "bias": None,
                    "stride": 1,
                    "padding": 0,
                    "dilation": 1,
                    "groups": 1,
                }
                for key, value in options.items():
                    expected = defaults.get(key)
                    if value != expected and value != (expected, expected):
                        raise ValueError(f"unsupported conv2d option {key}={value}")
                attrs = {"stride": 1, "padding": 0, "dilation": 1, "groups": 1}
            elif len(node.args) != count or any(
                k != "alpha" or v != 1 for k, v in node.kwargs.items()
            ):
                raise ValueError(f"unsupported {op} options")
        else:
            raise ValueError(f"unsupported Torch pattern node {node.op}: {node.target}")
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
        if node["op"] == "conv2d" and any(
            len(lookup[name]["shape"]) != 4 for name in node["inputs"]
        ):
            raise ValueError(
                "initial conv2d support requires NCHW and OIHW rank-four inputs"
            )
    if output != nodes[-1]["name"] or nodes[-1]["op"] == "input":
        raise ValueError("expected a computation with one terminal output")
    used = {output}
    for node in reversed(nodes):
        if node["name"] in used:
            used.update(node["inputs"])
    if any(n["name"] not in used for n in nodes):
        raise ValueError("unused inputs or operations in pattern")
    raw = json.dumps(nodes, sort_keys=True)
    digest = hashlib.sha256(raw.encode()).hexdigest()[:24]
    return dict(
        name=function.__name__,
        contract=f"generated.p_{digest}",
        nodes=nodes,
        output=output,
    )


def coordinates(shape):
    return itertools.product(*(range(n) for n in shape))


def flat_index(shape, index):
    return sum(i * prod(shape[j + 1 :]) for j, i in enumerate(index))


def scalar_expression(node, index, lookup, read, cast, positive, multiply=None):
    """Compose exact integer expressions, preserving narrowing at each operation."""
    if multiply is None:
        multiply = lambda a, b: f"({a} * {b})"
    parents = [lookup[name] for name in node["inputs"]]
    op = node["op"]
    if op == "matmul":
        a, b = parents
        terms = [
            multiply(read(a, (index[0], k)), read(b, (k, index[1])))
            for k in range(a["shape"][1])
        ]
        value = " + ".join(terms)
    elif op == "conv2d":
        a, b = parents
        batch, channel, y, x = index
        terms = [
            multiply(read(a, (batch, c, y + r, x + s)), read(b, (channel, c, r, s)))
            for c in range(b["shape"][1])
            for r in range(b["shape"][2])
            for s in range(b["shape"][3])
        ]
        value = " + ".join(terms)
    elif op == "add":
        values = []
        for parent in parents:
            tail = index[-len(parent["shape"]) :]
            values.append(
                read(
                    parent,
                    tuple(
                        0 if size == 1 else i for size, i in zip(parent["shape"], tail)
                    ),
                )
            )
        value = f"({values[0]} + {values[1]})"
    elif op == "relu":
        value = positive(read(parents[0], index))
    else:
        raise ValueError(f"unsupported operator {op}")
    return cast(value, node["dtype"])
