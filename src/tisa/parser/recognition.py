"""Recognize statically bound TISA references in a parsed function body."""

import ast
import sys
from collections.abc import Collection, Iterable, Iterator, Mapping
from types import MappingProxyType

# Body-level DSL operations, including the goal cast and objective.
DSL_NAMES = frozenset(
    {
        "base",
        "crop_tile",
        "cycles",
        "ensure",
        "get_state",
        "grid",
        "i32",
        "matmul_int",
        "may_overwrite",
        "minimize",
        "pad_tile",
        "place",
        "read_scalar",
        "requires",
        "scalar",
        "select_tile",
        "tile_literal",
        "wrap_i32",
        "write_if",
        "writes_within",
    }
)

DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def binding_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """Bindings in this scope, excluding nested definitions and comprehension targets."""
    yield node
    if isinstance(node, (*DEFINITIONS, ast.Lambda)):
        return
    if isinstance(node, ast.comprehension):
        # Walrus assignments in the iterable and filters bind in the outer scope.
        children = (node.iter, *node.ifs)
    else:
        children = ast.iter_child_nodes(node)
    for child in children:
        yield from binding_nodes(child)


def local_bindings(
    body: Iterable[ast.AST], arguments: ast.arguments
) -> dict[str, ast.AST | None]:
    """Record unambiguous binding sites. Rebound names stay unknown."""
    bindings: dict[str, ast.AST | None] = {}
    for arg in (
        *arguments.posonlyargs,
        *arguments.args,
        *arguments.kwonlyargs,
        arguments.vararg,
        arguments.kwarg,
    ):
        if arg is not None:
            bindings[arg.arg] = arg
    for statement in body:
        for node in binding_nodes(statement):
            if isinstance(node, ast.Name) and isinstance(
                node.ctx, (ast.Store, ast.Del)
            ):
                name = node.id
            elif isinstance(node, DEFINITIONS):
                name = node.name
            elif isinstance(node, ast.alias):
                name = node.asname or node.name.split(".")[0]
            elif (
                isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar))
                and node.name
            ):
                name = node.name
            elif isinstance(node, ast.MatchMapping) and node.rest:
                name = node.rest
            else:
                continue
            bindings[name] = None if name in bindings else node
    return bindings


class Recognizer(ast.NodeVisitor):
    def __init__(
        self, aliases: dict[str, str], references: dict[ast.expr, str]
    ) -> None:
        self.aliases = aliases
        self.references = references

    def scoped(self, bindings: Collection[str]) -> "Recognizer":
        return Recognizer(
            {k: v for k, v in self.aliases.items() if k not in bindings},
            self.references,
        )

    def visit_Name(self, node: ast.Name) -> None:
        name = self.aliases.get(node.id)
        if isinstance(node.ctx, ast.Load) and name in DSL_NAMES:
            self.references[node] = name

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if (
            isinstance(node.ctx, ast.Load)
            and isinstance(node.value, ast.Name)
            and self.aliases.get(node.value.id) == "tisa"
            and node.attr in DSL_NAMES
        ):
            self.references[node] = node.attr
        self.generic_visit(node)

    def visit_FunctionDef(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
    ) -> None:
        # A nested definition is a separate function or class, with its own bindings.
        pass

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.visit(node.args)
        self.scoped(local_bindings([node.body], node.args)).visit(node.body)

    def visit_GeneratorExp(
        self, node: ast.GeneratorExp | ast.ListComp | ast.SetComp | ast.DictComp
    ) -> None:
        first, *rest = node.generators
        self.visit(first.iter)
        targets = {
            n.id
            for g in node.generators
            for n in ast.walk(g.target)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        inner = self.scoped(targets)
        for condition in first.ifs:
            inner.visit(condition)
        for generator in rest:
            inner.visit(generator)
        if isinstance(node, ast.DictComp):
            inner.visit(node.key)
            inner.visit(node.value)
        else:
            inner.visit(node.elt)

    visit_ListComp = visit_GeneratorExp
    visit_SetComp = visit_GeneratorExp
    visit_DictComp = visit_GeneratorExp


def find_references(
    node: ast.FunctionDef, names: Mapping[str, object]
) -> Mapping[ast.expr, str]:
    """Index statically bound DSL references by their original AST nodes."""
    module = sys.modules["tisa"]
    exports = vars(module)
    # An ordinary string equal to tisa.cycles has no identifiable import origin.
    by_identity = {id(exports[name]): name for name in DSL_NAMES - {"cycles"}}
    aliases = {}
    for name, value in names.items():
        if value is module:
            aliases[name] = "tisa"
        elif id(value) in by_identity:
            aliases[name] = by_identity[id(value)]

    references = {}
    bindings = local_bindings(node.body, node.args)
    visitor = Recognizer(aliases, references).scoped(bindings)
    for statement in node.body:
        visitor.visit(statement)
        # An unconditional import with a single binding is known from this point.
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            for alias in statement.names:
                name = alias.asname or alias.name
                if bindings.get(name) is not alias:
                    continue
                if isinstance(statement, ast.Import) and alias.name == "tisa":
                    visitor.aliases[name] = "tisa"
                elif (
                    isinstance(statement, ast.ImportFrom)
                    and statement.level == 0
                    and statement.module == "tisa"
                    and alias.name in DSL_NAMES
                ):
                    visitor.aliases[name] = alias.name
    return MappingProxyType(references)
