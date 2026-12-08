"""Match registered patterns in torch.compile FX graphs."""

import operator

import torch


def node_op(node):
    targets = {
        torch.matmul: "matmul",
        operator.matmul: "matmul",
        torch.add: "add",
        operator.add: "add",
        torch.relu: "relu",
        torch.nn.functional.relu: "relu",
        torch.nn.functional.conv2d: "conv2d",
    }
    return targets.get(node.target) if node.op == "call_function" else None


def match(record, root):
    lookup = {n["name"]: n for n in record["nodes"]}
    bound, matched = {}, set()

    def visit(spec, node):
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
            if node_op(node) != spec["op"]:
                return False
            count = len(spec["inputs"])
            if spec["op"] == "conv2d":
                options = dict(
                    zip(
                        ("bias", "stride", "padding", "dilation", "groups"),
                        node.args[2:],
                    )
                ) | dict(node.kwargs)
                defaults = dict(bias=None, stride=1, padding=0, dilation=1, groups=1)
                if any(
                    v != defaults.get(k) and v != (defaults.get(k), defaults.get(k))
                    for k, v in options.items()
                ):
                    return False
            elif len(node.args) != count or any(
                k != "alpha" or v != 1 for k, v in node.kwargs.items()
            ):
                return False
            if not all(
                visit(lookup[name], arg)
                for name, arg in zip(spec["inputs"], node.args[:count])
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


def integrate(bundle):
    records = sorted(
        bundle.records, key=lambda r: -sum(n["op"] != "input" for n in r["nodes"])
    )

    def backend(gm, example_inputs):
        removed = set()
        for root in reversed(list(gm.graph.nodes)):
            if root in removed or root.op != "call_function":
                continue
            for record in records:
                found = match(record, root)
                if found is None or bundle.select(record) is None:
                    continue
                bound, matched = found
                removed.update(matched)
                inputs = [
                    bound[n["name"]] for n in record["nodes"] if n["op"] == "input"
                ]

                def execute(*args, record=record):
                    arrays = [arg.detach().numpy() for arg in args]
                    return torch.from_numpy(bundle.execute(record, arrays))

                execute.__name__ = f"tisa_{record['name']}"
                with gm.graph.inserting_before(root):
                    replacement = gm.graph.call_function(execute, tuple(inputs))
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
