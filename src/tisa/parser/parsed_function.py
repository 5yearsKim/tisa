"""A parsed DSL function and its Python source context."""

import ast
import builtins
from collections import ChainMap
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from types import FunctionType

from ..commands import COMMAND_CONTEXTS, Part


@dataclass(frozen=True)
class ParsedFunction:
    node: ast.FunctionDef
    path: str
    first_line: int
    names: ChainMap[str, object]
    function: FunctionType
    references: Mapping[ast.expr, str]

    def error(self, node: ast.stmt | ast.expr, message: str) -> ValueError:
        return ValueError(f"{self.path}:{node.lineno}: {message}")

    def command(self, call: ast.Call) -> str | None:
        """Return the DSL command identified at parse time, if any."""
        name = self.references.get(call.func)
        return name if name in COMMAND_CONTEXTS else None

    def validate_commands(self, part: Part) -> None:
        """Check the context of recognized calls before compiling the body."""
        for statement in self.node.body:
            for node in ast.walk(statement):
                if isinstance(node, ast.Call):
                    name = self.command(node)
                    if name is not None and part not in COMMAND_CONTEXTS[name]:
                        raise self.error(
                            node, f"{name} is unavailable in {part.value} definitions"
                        )

    def is_builtin(
        self, node: ast.expr, name: str, local_names: Collection[str]
    ) -> bool:
        return (
            isinstance(node, ast.Name)
            and node.id == name
            and name not in local_names
            and self.names.get(name) is getattr(builtins, name)
        )
