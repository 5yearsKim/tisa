"""Read Python DSL bodies and report errors at their source locations."""

import ast
import builtins
import inspect
import sys
import textwrap
from collections import ChainMap
from collections.abc import Collection
from types import FunctionType

BINARY_OPERATORS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}
COMPARISONS = {
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.GtE: ">=",
    ast.Gt: ">",
}


class FunctionSource:
    def __init__(self, function: FunctionType) -> None:
        try:
            lines, first_line = inspect.getsourcelines(function)
        except (OSError, TypeError) as error:
            raise ValueError(
                f"{function.__name__}: Python source is required"
            ) from error
        self.path = function.__code__.co_filename
        self.first_line = first_line
        self.node = ast.parse(textwrap.dedent("".join(lines))).body[0]
        if not isinstance(self.node, ast.FunctionDef):
            raise self.error(self.node, "expected a synchronous function")
        self.names = ChainMap(
            inspect.getclosurevars(function).nonlocals,
            function.__globals__,
            vars(builtins),
        )

    def error(self, node: ast.stmt | ast.expr, message: str) -> ValueError:
        return ValueError(f"{self.path}:{self.first_line + node.lineno - 1}: {message}")

    def tisa_command(self, node: ast.expr, local_names: Collection[str]) -> str | None:
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id not in local_names
            and self.names.get(node.value.id) is sys.modules[__package__]
        ):
            return node.attr
        return None

    def is_builtin(
        self, node: ast.expr, name: str, local_names: Collection[str]
    ) -> bool:
        return (
            isinstance(node, ast.Name)
            and node.id == name
            and name not in local_names
            and self.names.get(name) is getattr(builtins, name)
        )
