"""Match registered patterns in torch.compile FX graphs."""

from collections.abc import Callable

import torch

from ...patterns import normalize_torch_call
from ..adapter import Adapter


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
                    if found is None or bundle.select(record) is None:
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

                    execute.__name__ = f"tisa_{record['name']}"
                    with gm.graph.inserting_before(root):
                        replacement = gm.graph.call_function(execute, inputs)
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
