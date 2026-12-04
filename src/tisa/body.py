"""Read Python DSL bodies and report errors at their source locations."""

import ast
import builtins
import inspect
import sys
import textwrap
from collections import ChainMap


BINARY_OPERATORS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}
COMPARISONS = {
    ast.Lt: "<", ast.LtE: "<=", ast.Eq: "==",
    ast.NotEq: "!=", ast.GtE: ">=", ast.Gt: ">",
}


class FunctionSource:
    def __init__(self, function):
        try:
            lines, first_line = inspect.getsourcelines(function)
        except (OSError, TypeError) as error:
            raise ValueError(f"{function.__name__}: Python source is required") from error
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

    def error(self, node, message):
        return ValueError(f"{self.path}:{self.first_line + node.lineno - 1}: {message}")

    def tisa_command(self, node, local_names):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id not in local_names
            and self.names.get(node.value.id) is sys.modules[__package__]
        ):
            return node.attr
        return None

    def is_builtin(self, node, name, local_names):
        return (
            isinstance(node, ast.Name)
            and node.id == name
            and name not in local_names
            and self.names.get(name) is getattr(builtins, name)
        )


def ensure(condition):
    raise RuntimeError("ensure is available inside @isa.goal definitions")


def minimize(metric):
    raise RuntimeError("minimize is available inside @isa.goal definitions")


def place(*tensors, in_bank):
    raise RuntimeError("place is available inside @isa.schedule definitions")


def may_overwrite(*locations):
    raise RuntimeError("may_overwrite is available inside @isa.schedule definitions")


def base(tensor):
    raise RuntimeError("base is available inside @isa.schedule definitions")


cycles = "cycles"
