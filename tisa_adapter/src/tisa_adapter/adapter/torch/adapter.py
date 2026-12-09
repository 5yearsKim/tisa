"""Match registered patterns in torch.compile FX graphs."""

import operator
from collections.abc import Callable
from functools import cache

import torch

from ...ops.nn.conv2d import CONV2D_ATTRIBUTES
from ..adapter import Adapter

TORCH_OPERATIONS = {
    torch.matmul: "matmul",
    operator.matmul: "matmul",
    torch.add: "add",
    operator.add: "add",
    torch.relu: "relu",
    torch.nn.functional.relu: "relu",
    torch.nn.functional.conv2d: "conv2d",
}
EXTERNAL_OPS = torch.library.Library("tisa", "FRAGMENT")


@cache
def external_operator(
    symbol: str, input_count: int, shape: tuple[int, ...], dtype: str
) -> torch._ops.OpOverload:
    name = symbol.split("::", 1)[1]
    parameters = ", ".join(f"Tensor arg{i}" for i in range(input_count))
    EXTERNAL_OPS.define(f"{name}({parameters}) -> Tensor")

    def infer(*inputs: torch.Tensor) -> torch.Tensor:
        return inputs[0].new_empty(shape, dtype=getattr(torch, dtype))

    torch.library.register_fake(symbol, infer, lib=EXTERNAL_OPS)
    return getattr(torch.ops.tisa, name).default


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


def match(
    record: dict, root: torch.fx.Node
) -> tuple[dict[str, torch.fx.Node], set[torch.fx.Node]] | None:
    lookup = {n["name"]: n for n in record["nodes"]}
    bound, matched = {}, set()

    def visit(spec: dict, node: object) -> bool:
        if not isinstance(node, torch.fx.Node):
            return False
        meta = node.meta.get("example_value")
        if (
            meta is None
            or meta.device.type != "cpu"
            or list(meta.shape) != spec["shape"]
            or str(meta.dtype) != "torch." + spec["dtype"]
        ):
            return False
        if spec["name"] in bound:
            return bound[spec["name"]] is node
        if spec["op"] != "input":
            try:
                op, operands, attrs = normalize_torch_call(node)
            except ValueError:
                return False
            if op != spec["op"] or attrs != spec["attrs"]:
                return False
            if not all(
                visit(lookup[name], arg)
                for name, arg in zip(spec["inputs"], operands, strict=True)
            ):
                return False
            matched.add(node)
        bound[spec["name"]] = node
        return True

    if not visit(lookup[record["output"]], root):
        return None
    if any(
        any(user not in matched for user in node.users)
        for node in matched
        if node is not root
    ):
        return None
    return bound, matched


class TorchAdapter(Adapter):
    def install(self) -> Callable[..., object]:
        bundle = self.bundle

        def backend(
            gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]
        ) -> Callable[..., object]:
            removed = set()
            for root in reversed(list(gm.graph.nodes)):
                if root in removed or root.op != "call_function":
                    continue
                for record in self.records:
                    found = match(record, root)
                    if found is None:
                        continue
                    kernel = bundle.select(record)
                    if kernel is None:
                        continue
                    bound, matched = found
                    removed.update(matched)
                    inputs = tuple(
                        bound[n["name"]] for n in record["nodes"] if n["op"] == "input"
                    )

                    def execute(
                        *args: torch.Tensor, record: dict = record
                    ) -> torch.Tensor:
                        arrays = [arg.detach().numpy() for arg in args]
                        return torch.from_numpy(bundle.execute(record, arrays))

                    if kernel.run is None:
                        output = record["nodes"][-1]
                        target = external_operator(
                            bundle.external_symbol(record, "::"),
                            len(inputs),
                            tuple(output["shape"]),
                            output["dtype"],
                        )
                    else:
                        execute.__name__ = f"tisa_{record['name']}"
                        target = execute
                    with gm.graph.inserting_before(root):
                        replacement = gm.graph.call_function(target, inputs)
                    replacement.meta = root.meta.copy()
                    root.replace_all_uses_with(replacement)
                    for node in reversed(list(gm.graph.nodes)):
                        if node in matched:
                            gm.graph.erase_node(node)
                    break
            gm.graph.lint()
            gm.recompile()
            return gm.forward

        backend.bundle = bundle
        return backend
