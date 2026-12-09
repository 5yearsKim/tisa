"""An authored tensor pattern and its captured graph."""

import inspect
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass

from .node import InputNode, TensorNode
from .spec import TensorSpec


@dataclass(frozen=True)
class GraphPattern:
    name: str
    graph: Callable[..., TensorNode]
    inputs: Mapping[str, TensorSpec]


class TensorGraph:
    """A tensor graph with named inputs and a single root operation."""

    def __init__(self, pattern: GraphPattern) -> None:
        parameters = inspect.signature(pattern.graph).parameters
        variadic = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        if (
            not parameters
            or parameters.keys() != pattern.inputs.keys()
            or any(parameter.kind in variadic for parameter in parameters.values())
        ):
            raise ValueError(
                f"{pattern.name}: provide a TensorSpec for each graph parameter"
            )
        if not all(isinstance(spec, TensorSpec) for spec in pattern.inputs.values()):
            raise TypeError(f"{pattern.name}: graph inputs must be TensorSpec objects")

        inputs = {
            name: InputNode(name=name, spec=pattern.inputs[name]) for name in parameters
        }
        args = []
        kwargs = {}
        for name, parameter in parameters.items():
            if parameter.kind == inspect.Parameter.KEYWORD_ONLY:
                kwargs[name] = inputs[name]
            else:
                args.append(inputs[name])
        try:
            root = pattern.graph(*args, **kwargs)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{pattern.name}: {error}") from error
        if not isinstance(root, TensorNode) or not root.operands:
            raise ValueError(
                f"{pattern.name}: expected one tensor produced by an operation"
            )

        self.name = pattern.name
        self.inputs = inputs
        self.root = root
        ordered = tuple(self.dependencies_first())
        leaves = {node for node in ordered if not node.operands}
        if leaves != set(self.inputs.values()):
            raise ValueError(f"{self.name}: graph must use exactly its declared inputs")
        self.named_nodes: dict[str, TensorNode] = dict(self.inputs)
        ordinal = 0
        for node in ordered:
            if node in leaves:
                continue
            while f"node_{ordinal}" in self.named_nodes:
                ordinal += 1
            self.named_nodes[f"node_{ordinal}"] = node
            ordinal += 1

    @property
    def dimensions(self) -> tuple[str, ...]:
        """Return symbolic dimensions in input signature order."""
        return tuple(
            dict.fromkeys(
                size
                for node in self.inputs.values()
                for size in node.spec.shape
                if isinstance(size, str)
            )
        )

    def walk(self) -> Iterator[TensorNode]:
        """Visit each reachable node once, starting at the root."""
        pending = [self.root]
        visited = set()
        while pending:
            node = pending.pop()
            if node in visited:
                continue
            visited.add(node)
            yield node
            pending.extend(reversed(node.operands))

    def dependencies_first(self) -> Iterator[TensorNode]:
        """Visit each node after all of its operands."""
        pending = [(self.root, False)]
        visited = set()
        active = set()
        while pending:
            node, ready = pending.pop()
            if node in visited:
                continue
            if ready:
                active.remove(node)
                visited.add(node)
                yield node
            else:
                if node in active:
                    raise ValueError(f"{self.name}: graph contains a cycle")
                active.add(node)
                pending.append((node, True))
                pending.extend((operand, False) for operand in reversed(node.operands))
