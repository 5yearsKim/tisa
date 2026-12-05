"""Capture Python instruction branches with separate locals and shared incoming state."""

from __future__ import annotations

import ast
import dis
import operator
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from types import CodeType, FunctionType
from typing import Any, Literal, NoReturn, TypeVar

from ..expressions import (
    Grid,
    Index,
    Location,
    Predicate,
    Tile,
    TileChoice,
    index_node,
    tile_node,
)
from ..nodes import Call, Choice, Comparison, Constant, Expression
from ..source import FunctionSource
from .definition import InstructionBranch, InstructionDefinition

ArmResult = TypeVar("ArmResult")
_active: ContextVar[InstructionDefinition] = ContextVar("active_instruction")


def active_instruction() -> InstructionDefinition:
    try:
        return _active.get()
    except LookupError:
        raise RuntimeError("expected an active @isa.instruction definition") from None


@contextmanager
def capturing(definition: InstructionDefinition) -> Iterator[None]:
    token = _active.set(definition)
    try:
        yield
    finally:
        _active.reset(token)


def as_test(value: object) -> object:
    return value != 0 if isinstance(value, Index) else value


def merged(condition: Predicate, left: object, right: object) -> object:
    if left is right:
        return left
    if isinstance(left, (Predicate, bool)) and isinstance(right, (Predicate, bool)):

        def boolean_node(value: Predicate | bool) -> Expression:
            if isinstance(value, Predicate):
                return value.node
            return Comparison(Constant(int(value)), "==", Constant(1))

        return Predicate(
            Choice(condition.node, boolean_node(left), boolean_node(right))
        )
    if isinstance(left, (Index, int, Predicate)) and isinstance(
        right, (Index, int, Predicate)
    ):

        def integer_node(value: Index | int | Predicate) -> Expression:
            if isinstance(value, Predicate):
                return Choice(value.node, Constant(1), Constant(0))
            return (
                Constant(int(value)) if isinstance(value, bool) else index_node(value)
            )

        return Index(Choice(condition.node, integer_node(left), integer_node(right)))
    if isinstance(left, Grid) and isinstance(right, Grid):
        args = tuple(
            Choice(condition.node, a, b)
            for a, b in zip(left.node.arguments, right.node.arguments, strict=True)
        )
        return Grid(Call("grid", args))
    if isinstance(left, Location) and isinstance(right, Location):
        return Location(Choice(condition.node, left.node, right.node))
    if isinstance(left, (Tile, TileChoice)) and isinstance(right, (Tile, TileChoice)):

        def tile(value: Tile | TileChoice) -> Expression | TileChoice:
            return value if isinstance(value, TileChoice) else tile_node(value)

        return Tile(Choice(condition.node, tile(left), tile(right)))
    raise TypeError(
        "symbolic branches must assign compatible integer, tile, or predicate values"
    )


def capture_arms(
    condition: Predicate,
    then: Callable[[], ArmResult],
    otherwise: Callable[[], ArmResult],
) -> list[ArmResult]:
    parent = active_instruction()
    blocks = []
    values = []
    for arm in (then, otherwise):
        block = InstructionDefinition(parent.isa, parent.name, parent.operands)
        with capturing(block):
            values.append(arm())
        blocks.append(block)
    if any(b.predicates or b.equations or b.branches or b.write_bounds for b in blocks):
        parent.branches.append(InstructionBranch(condition.node, *blocks))
    return values


def choose(
    condition: object, then: Callable[[], object], otherwise: Callable[[], object]
) -> object:
    condition = as_test(condition)
    if not isinstance(condition, Predicate):
        return then() if condition else otherwise()
    return merged(condition, *capture_arms(condition, then, otherwise))


COMPARISONS = {
    "Lt": operator.lt,
    "LtE": operator.le,
    "Eq": operator.eq,
    "NotEq": operator.ne,
    "Gt": operator.gt,
    "GtE": operator.ge,
    "Is": operator.is_,
    "IsNot": operator.is_not,
    "In": lambda a, b: a in b,
    "NotIn": lambda a, b: a not in b,
}


def compare_chain(
    left: Any, ops: Sequence[str], operands: Sequence[Callable[[], Any]]
) -> object:
    right = operands[0]()
    test = COMPARISONS[ops[0]](left, right)
    if len(ops) == 1:
        return test
    return logical("and", test, lambda: compare_chain(right, ops[1:], operands[1:]))


def logical(
    op: Literal["and", "or"], left: object, rest: Callable[[], object]
) -> object:
    condition = as_test(left)
    if op == "and":
        return choose(condition, rest, lambda: left)
    return choose(condition, lambda: left, rest)


class Expressions(ast.NodeTransformer):
    """Lower expression conditionals to lazy Python callables."""

    def __init__(self, choose_name: str, logical_name: str, compare_name: str) -> None:
        self.choose_name = choose_name
        self.logical_name = logical_name
        self.compare_name = compare_name

    @staticmethod
    def lazy(body: ast.expr) -> ast.Lambda:
        args = ast.arguments(
            posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]
        )
        return ast.Lambda(args, body)

    def choice(
        self, origin: ast.expr, test: ast.expr, left: ast.expr, right: ast.expr
    ) -> ast.Call:
        call = ast.Call(
            ast.Name(self.choose_name, ast.Load()),
            [test, self.lazy(left), self.lazy(right)],
            [],
        )
        return ast.copy_location(call, origin)

    def visit_IfExp(self, node: ast.IfExp) -> ast.Call:
        return self.choice(
            node, self.visit(node.test), self.visit(node.body), self.visit(node.orelse)
        )

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.expr:
        op = ast.Constant("and" if isinstance(node.op, ast.And) else "or")
        values = [self.visit(value) for value in node.values]
        result = values.pop()
        for value in reversed(values):
            result = ast.Call(
                ast.Name(self.logical_name, ast.Load()),
                [op, value, self.lazy(result)],
                [],
            )
        return ast.copy_location(result, node)

    def visit_Compare(self, node: ast.Compare) -> ast.Compare | ast.Call:
        if len(node.ops) == 1:
            return self.generic_visit(node)
        ops = ast.Tuple(
            [ast.Constant(type(op).__name__) for op in node.ops], ast.Load()
        )
        operands = ast.Tuple(
            [self.lazy(self.visit(expr)) for expr in node.comparators], ast.Load()
        )
        call = ast.Call(
            ast.Name(self.compare_name, ast.Load()),
            [self.visit(node.left), ops, operands],
            [],
        )
        return ast.copy_location(call, node)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.UnaryOp | ast.Call:
        if isinstance(node.op, ast.Not):
            return self.choice(
                node, self.visit(node.operand), ast.Constant(False), ast.Constant(True)
            )
        return self.generic_visit(node)


class ControlTransfer(Exception):
    def __init__(self, kind: str, value: object = None) -> None:
        self.kind = kind
        self.value = value


class InstructionScope(dict[str, Any]):
    def __init__(self, values: Mapping[str, Any], locals_: set[str]) -> None:
        super().__init__(values)
        self.local_names = locals_

    def __missing__(self, name: str) -> NoReturn:
        if name in self.local_names:
            raise UnboundLocalError(
                f"instruction local {name!r} needs a value on every incoming path"
            )
        raise KeyError(name)

    def copy(self) -> InstructionScope:
        return InstructionScope(self, self.local_names)


class InstructionBody:
    def __init__(self, source: FunctionSource, function: FunctionType) -> None:
        self.source = source
        self.locals = set(function.__code__.co_varnames) | set(
            function.__code__.co_cellvars
        )
        self.env = InstructionScope(
            {**function.__globals__, **source.names.maps[0]}, self.locals
        )
        for name in self.locals:
            self.env.pop(name, None)

        def available_name(suffix: str) -> str:
            name = "__tisa_" + suffix
            while name in self.env or name in self.locals:
                name += "_"
            return name

        def bind(helper: Callable[..., object]) -> str:
            name = available_name(helper.__name__)
            self.env[name] = helper
            return name

        self.iteration_name = available_name("iteration_value")
        self.expressions = Expressions(bind(choose), bind(logical), bind(compare_chain))

    def error(self, node: ast.stmt | ast.expr, message: str) -> ValueError:
        return ValueError(f"{self.source.path}:{node.lineno}: {message}")

    def code(self, tree: ast.AST, mode: Literal["exec", "eval"]) -> CodeType:
        ast.fix_missing_locations(tree)
        return compile(tree, self.source.path, mode)

    def evaluate(self, expr: ast.expr, env: InstructionScope) -> Any:
        return eval(self.code(ast.Expression(expr), "eval"), env)

    def run(self, statements: Iterable[ast.stmt], env: InstructionScope) -> None:
        for statement in statements:
            if isinstance(statement, ast.If):
                condition = as_test(self.evaluate(statement.test, env))
                if isinstance(condition, Predicate):
                    self.branch(statement, condition, env)
                else:
                    self.run(statement.body if condition else statement.orelse, env)
            elif isinstance(statement, ast.For):
                target = ast.Name(self.iteration_name, ast.Load())
                assignment = ast.copy_location(
                    ast.Assign([statement.target], target), statement
                )
                bind = self.code(ast.Module([assignment], []), "exec")
                for value in self.evaluate(statement.iter, env):
                    env[self.iteration_name] = value
                    exec(bind, env)
                    try:
                        self.run(statement.body, env)
                    except ControlTransfer as jump:
                        if jump.kind == "break":
                            break
                        if jump.kind != "continue":
                            raise
                else:
                    self.run(statement.orelse, env)
            elif isinstance(statement, ast.Return):
                value = (
                    self.evaluate(statement.value, env)
                    if statement.value is not None
                    else None
                )
                raise ControlTransfer("return", value)
            elif isinstance(statement, (ast.Break, ast.Continue)):
                raise ControlTransfer(type(statement).__name__.lower())
            else:
                exec(self.code(ast.Module([statement], []), "exec"), env)

    def branch(
        self, statement: ast.If, condition: Predicate, env: InstructionScope
    ) -> None:
        def arm(statements: Iterable[ast.stmt]) -> InstructionScope:
            scope = env.copy()
            try:
                self.run(statements, scope)
            except ControlTransfer as jump:
                raise self.error(
                    statement, f"{jump.kind} cannot exit a symbolic branch"
                ) from None
            return scope

        left, right = capture_arms(
            condition, lambda: arm(statement.body), lambda: arm(statement.orelse)
        )
        for name in self.locals:
            if name in left and name in right:
                try:
                    env[name] = merged(condition, left[name], right[name])
                except TypeError as error:
                    raise self.error(statement, f"local {name!r}: {error}") from error
            else:
                # A local assigned on just one path has no value after the join.
                env.pop(name, None)


def capture_body(function: FunctionType, arguments: Sequence[Index]) -> object:
    # Straight-line and source-less instruction definitions can still run directly.
    if not any(
        "JUMP" in op.opname and "IF" in op.opname
        for op in dis.get_instructions(function)
    ):
        return function(*arguments)
    try:
        source = FunctionSource(function)
    except ValueError:
        return function(*arguments)
    if not any(isinstance(n, (ast.If, ast.IfExp)) for n in ast.walk(source.node)):
        return function(*arguments)
    body = InstructionBody(source, function)
    statements = [body.expressions.visit(s) for s in source.node.body]
    for statement in statements:
        ast.fix_missing_locations(statement)
        ast.increment_lineno(statement, source.first_line - 1)
    body.env.update(zip(active_instruction().operands, arguments, strict=True))
    try:
        body.run(statements, body.env)
    except ControlTransfer as jump:
        if jump.kind != "return":
            raise
        return jump.value
