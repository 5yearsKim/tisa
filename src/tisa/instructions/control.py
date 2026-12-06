"""Capture Python instruction branches with separate locals and shared incoming state."""

from __future__ import annotations

import ast
import dis
import inspect
import operator
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from types import CodeType, FunctionType
from typing import Any, Literal, NoReturn, TypeVar

from ..commands import Part
from ..nodes import Binary, Call, Choice, Comparison, Constant, Expression
from ..parser import ParsedFunction, TisaParser
from ..states.location import Grid, Location
from .definition import InstructionBranch, InstructionDefinition
from .validation import (
    index_node,
    is_index,
    is_predicate,
    is_tile,
    tile_node,
)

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
    if is_index(value, active_instruction()):
        return Comparison(index_node(value), "!=", Constant(0))
    if isinstance(value, Expression) and not is_predicate(value, active_instruction()):
        raise TypeError("expected an integer or predicate in an instruction condition")
    return value


def merged(condition: Expression, left: object, right: object) -> object:
    if left is right:
        return left
    if all(is_predicate(v) or isinstance(v, bool) for v in (left, right)):

        def boolean_node(value: object) -> Expression:
            if isinstance(value, bool):
                return Comparison(Constant(int(value)), "==", Constant(1))
            return value

        return Choice(condition, boolean_node(left), boolean_node(right))
    if all(
        is_index(v, active_instruction()) or is_predicate(v) or isinstance(v, int)
        for v in (left, right)
    ):

        def integer_node(value: object) -> Expression:
            if is_predicate(value):
                return Choice(value, Constant(1), Constant(0))
            return (
                Constant(int(value)) if isinstance(value, bool) else index_node(value)
            )

        return Choice(condition, integer_node(left), integer_node(right))
    if isinstance(left, Grid) and isinstance(right, Grid):
        args = tuple(
            Choice(condition, a, b)
            for a, b in zip(left.node.arguments, right.node.arguments, strict=True)
        )
        return Grid(Call("grid", args))
    if isinstance(left, Location) and isinstance(right, Location):
        return Location(Choice(condition, left.node, right.node))
    if is_tile(left) and is_tile(right):
        return Choice(condition, tile_node(left), tile_node(right))
    raise TypeError(
        "symbolic branches must assign compatible integer, tile, or predicate values"
    )


def capture_arms(
    condition: Expression,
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
    if any(
        b.predicates or b.equations or b.branches or b.write_bounds or b.clobbered_banks
        for b in blocks
    ):
        parent.branches.append(InstructionBranch(condition, *blocks))
    return values


def choose(
    condition: object, then: Callable[[], object], otherwise: Callable[[], object]
) -> object:
    condition = as_test(condition)
    if not is_predicate(condition):
        return then() if condition else otherwise()
    return merged(condition, *capture_arms(condition, then, otherwise))


COMPARISONS = {
    "Lt": ("<", operator.lt),
    "LtE": ("<=", operator.le),
    "Eq": ("==", operator.eq),
    "NotEq": ("!=", operator.ne),
    "Gt": (">", operator.gt),
    "GtE": (">=", operator.ge),
    "Is": (None, operator.is_),
    "IsNot": (None, operator.is_not),
    "In": (None, lambda a, b: a in b),
    "NotIn": (None, lambda a, b: a not in b),
}
BINARY = {
    "Add": ("+", operator.add, operator.iadd),
    "Sub": ("-", operator.sub, operator.isub),
    "Mult": ("*", operator.mul, operator.imul),
    "BitAnd": ("&", operator.and_, operator.iand),
}


def binary(op: str, left: Any, right: Any, inplace: bool = False) -> object:
    symbol, concrete, update = BINARY[op]
    if not isinstance(left, (Expression, Location)) and not isinstance(
        right, (Expression, Location)
    ):
        return update(left, right) if inplace else concrete(left, right)
    if symbol == "+" and is_tile(left) and is_tile(right):
        return Binary(tile_node(left), symbol, tile_node(right))
    return Binary(index_node(left), symbol, index_node(right))


def compare_chain(
    left: Any, ops: Sequence[str], operands: Sequence[Callable[[], Any]]
) -> object:
    right = operands[0]()
    symbol, concrete = COMPARISONS[ops[0]]
    if symbol is not None and (
        isinstance(left, (Expression, Location))
        or isinstance(right, (Expression, Location))
    ):
        test = Comparison(index_node(left), symbol, index_node(right))
    else:
        test = concrete(left, right)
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
    """Build expression nodes for symbolic operators and preserve lazy conditionals."""

    def __init__(
        self, bind: Callable[[Callable[..., object]], str], source: ParsedFunction
    ) -> None:
        self.source = source
        self.choose_name = bind(choose)
        self.logical_name = bind(logical)
        self.compare_name = bind(compare_chain)
        self.binary_name = bind(binary)
        self.call_name = bind(call_helper)

    def generic_visit(self, node: ast.AST) -> ast.AST:
        # Look annotations up on the original children; transform a fresh parent.
        result = copy(node)
        for field, value in ast.iter_fields(node):
            if isinstance(value, list):
                setattr(result, field, value.copy())
        return super().generic_visit(result)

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

    def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
        op = type(node.op).__name__
        if op not in BINARY:
            return self.generic_visit(node)
        return ast.copy_location(
            ast.Call(
                ast.Name(self.binary_name, ast.Load()),
                [ast.Constant(op), self.visit(node.left), self.visit(node.right)],
                [],
            ),
            node,
        )

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.stmt:
        op = type(node.op).__name__
        if not isinstance(node.target, ast.Name) or op not in BINARY:
            return self.generic_visit(node)
        current = ast.Name(node.target.id, ast.Load())
        value = ast.Call(
            ast.Name(self.binary_name, ast.Load()),
            [ast.Constant(op), current, self.visit(node.value), ast.Constant(True)],
            [],
        )
        return ast.copy_location(ast.Assign([self.visit(node.target)], value), node)

    def visit_Call(self, node: ast.Call) -> ast.Call:
        command = self.source.command(node)
        call = self.generic_visit(node)
        return ast.copy_location(
            ast.Call(
                ast.Name(self.call_name, ast.Load()),
                [call.func, ast.Constant(command), *call.args],
                call.keywords,
            ),
            node,
        )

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

    def visit_Compare(self, node: ast.Compare) -> ast.Call:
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
    def __init__(self, source: ParsedFunction) -> None:
        self.source = source
        function = source.function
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
        self.expressions = Expressions(bind, source)
        self.compiled: dict[ast.expr | ast.stmt, CodeType] = {}

    def code(self, node: ast.expr | ast.stmt) -> CodeType:
        # A loop or symbolic branch may execute the same source node many times.
        if node in self.compiled:
            return self.compiled[node]
        mode: Literal["eval", "exec"]
        if isinstance(node, ast.expr):
            module = ast.Expression(node)
            mode = "eval"
        else:
            statement = node
            if isinstance(node, ast.For):
                value = ast.Name(self.iteration_name, ast.Load())
                statement = ast.copy_location(ast.Assign([node.target], value), node)
            module = ast.Module([statement], [])
            mode = "exec"
        module = self.expressions.visit(module)
        ast.fix_missing_locations(module)
        code = compile(module, self.source.path, mode)
        self.compiled[node] = code
        return code

    def run(self, statements: Iterable[ast.stmt], env: InstructionScope) -> None:
        for statement in statements:
            if isinstance(statement, ast.If):
                condition = as_test(eval(self.code(statement.test), env))
                if is_predicate(condition):
                    self.branch(statement, condition, env)
                else:
                    self.run(statement.body if condition else statement.orelse, env)
            elif isinstance(statement, ast.For):
                bind = self.code(statement)
                for value in eval(self.code(statement.iter), env):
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
                    eval(self.code(statement.value), env)
                    if statement.value is not None
                    else None
                )
                raise ControlTransfer("return", value)
            elif isinstance(statement, (ast.Break, ast.Continue)):
                raise ControlTransfer(type(statement).__name__.lower())
            else:
                exec(self.code(statement), env)

    def branch(
        self, statement: ast.If, condition: Expression, env: InstructionScope
    ) -> None:
        def arm(statements: Iterable[ast.stmt]) -> InstructionScope:
            scope = env.copy()
            try:
                self.run(statements, scope)
            except ControlTransfer as jump:
                raise self.source.error(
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
                    raise self.source.error(
                        statement, f"local {name!r}: {error}"
                    ) from error
            else:
                # A local assigned on just one path has no value after the join.
                env.pop(name, None)


def call_helper(
    function: Callable[..., Any], command: str | None, /, *args: Any, **kwargs: Any
) -> Any:
    # DSL commands already consume nodes. Lower Python helpers that receive
    # symbolic arguments using the same rules as their enclosing instruction.
    from .state_view import StateViewer, _StateField

    if command is not None and function is vars(sys.modules["tisa"]).get(command):
        return function(*args, **kwargs)
    if function is bool and args and isinstance(args[0], (Expression, Location)):
        raise TypeError("symbolic TISA expressions have no Python truth value")
    if inspect.ismethod(function):
        args = (function.__self__, *args)
        function = function.__func__
    if isinstance(function, FunctionType) and not (
        function.__module__ or ""
    ).startswith("tisa."):
        symbolic = (Expression, Location, Grid, StateViewer, _StateField)
        if (
            any(isinstance(v, symbolic) for v in (*args, *kwargs.values()))
            or "get_state" in function.__code__.co_names
        ):
            return capture_body(function, args, kwargs)
    return function(*args, **kwargs)


def capture_body(
    function: FunctionType | ParsedFunction,
    arguments: Sequence[object],
    keywords: Mapping[str, object] | None = None,
) -> object:
    keywords = keywords or {}
    try:
        source = TisaParser.parse(function)
    except ValueError:
        # Structural node equality or a Python truth test could otherwise
        # silently turn a symbolic condition into a concrete bool.
        if isinstance(function, ParsedFunction) or any(
            op.opname == "COMPARE_OP" or "IF" in op.opname and "JUMP" in op.opname
            for op in dis.get_instructions(function)
        ):
            raise
        return function(*arguments, **keywords)
    source.validate_commands(Part.INSTRUCTION)
    function = source.function
    parameters = inspect.signature(function).bind(*arguments, **keywords)
    parameters.apply_defaults()
    body = InstructionBody(source)
    body.env.update(parameters.arguments)
    try:
        body.run(source.node.body, body.env)
    except ControlTransfer as jump:
        if jump.kind != "return":
            raise
        return jump.value
