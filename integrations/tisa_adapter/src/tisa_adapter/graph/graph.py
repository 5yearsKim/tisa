"""An authored tensor pattern and its captured graph."""

import inspect
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Self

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
        self._set_nodes(pattern.name, inputs, root)

    @classmethod
    def from_nodes(
        cls,
        name: str,
        inputs: Mapping[str, InputNode],
        root: TensorNode,
        *,
        named_nodes: Mapping[str, TensorNode] | None = None,
    ) -> Self:
        """Build a graph from nodes that have already been constructed."""
        graph = cls.__new__(cls)
        graph._set_nodes(name, inputs, root, named_nodes=named_nodes)
        return graph

    def _set_nodes(
        self,
        name: str,
        inputs: Mapping[str, InputNode],
        root: TensorNode,
        *,
        named_nodes: Mapping[str, TensorNode] | None = None,
    ) -> None:
        if not isinstance(root, TensorNode) or not root.operands:
            raise ValueError(f"{name}: expected one tensor produced by an operation")
        if any(
            not isinstance(node, InputNode) or key != node.name
            for key, node in inputs.items()
        ):
            raise ValueError(f"{name}: graph input names must match their input nodes")

        self.name = name
        self.inputs = dict(inputs)
        self.root = root
        ordered = tuple(self.dependencies_first())
        leaves = {node for node in ordered if not node.operands}
        if leaves != set(self.inputs.values()):
            raise ValueError(f"{name}: graph must use exactly its declared inputs")
        if named_nodes is not None:
            seen = set()
            for node in named_nodes.values():
                if node in seen or not seen.issuperset(node.operands):
                    raise ValueError(
                        f"{name}: named nodes must be unique and in dependency order"
                    )
                seen.add(node)
            inputs_in_order = tuple(
                (key, node) for key, node in named_nodes.items() if node in leaves
            )
            if seen != set(ordered) or inputs_in_order != tuple(self.inputs.items()):
                raise ValueError(
                    f"{name}: named nodes must cover the graph and preserve input order"
                )
            self.named_nodes = dict(named_nodes)
            return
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
