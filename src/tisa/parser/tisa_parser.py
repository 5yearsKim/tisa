"""Read the Python syntax tree and source context of a DSL function."""

import ast
import builtins
import inspect
from collections import ChainMap
from types import FunctionType

from .parsed_function import ParsedFunction
from .recognition import find_references


class TisaParser:
    @staticmethod
    def parse(function: FunctionType | ParsedFunction) -> ParsedFunction:
        """Parse a synchronous function and identify TISA commands in its body."""
        if isinstance(function, ParsedFunction):
            return function

        try:
            lines, first_line = inspect.getsourcelines(function)
        except (OSError, TypeError) as error:
            raise ValueError(
                f"{function.__name__}: Python source is required"
            ) from error

        path = function.__code__.co_filename
        source = "".join(lines)
        if lines[0][:1].isspace():
            # A surrounding suite preserves original columns and multiline literals.
            suite = ast.parse("if True:\n" + source).body[0]
            node = suite.body[0]
            ast.increment_lineno(node, first_line - 2)
        else:
            node = ast.parse(source).body[0]
            ast.increment_lineno(node, first_line - 1)
        if not isinstance(node, ast.FunctionDef):
            raise ValueError(f"{path}:{node.lineno}: expected a synchronous function")

        names = ChainMap(
            inspect.getclosurevars(function).nonlocals,
            function.__globals__,
            vars(builtins),
        )
        return ParsedFunction(
            node=node,
            path=path,
            first_line=first_line,
            names=names,
            function=function,
            references=find_references(node, names),
        )
