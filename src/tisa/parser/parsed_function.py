"""A parsed DSL function and its Python source context."""

import ast
import builtins
from collections import ChainMap
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from types import FunctionType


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
        return None if name == "cycles" else name

    def is_builtin(
        self, node: ast.expr, name: str, local_names: Collection[str]
    ) -> bool:
        return (
            isinstance(node, ast.Name)
            and node.id == name
            and name not in local_names
            and self.names.get(name) is getattr(builtins, name)
        )
