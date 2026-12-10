"""Lower Python contract definitions over symbolic tensors."""

from __future__ import annotations

import ast
import inspect
from collections.abc import Iterable, Iterator, Mapping
from types import FunctionType
from typing import TYPE_CHECKING

from ..commands import Part, cycles, make_cast
from ..dtype import NumericFamily
from ..nodes import (
    Binary,
    Cast,
    Comparison,
    Constant,
    Element,
    Expression,
    Name,
    Sum,
    TensorDType,
)
from ..parser import ParsedFunction, TisaParser
from ..parser.operators import ARITHMETIC, COMPARISONS
from ..states.definition import Dimension, StateFieldType
from ..tile_ir.types import LocatedType
from ..utils import validate_identifier
from .composition import instantiate
from .definition import Condition, ContractDefinition, Tensor

if TYPE_CHECKING:
    from ..isa import ISA


def _expression_nodes(expression: Expression) -> Iterator[Expression]:
    yield expression
    match expression:
        case Element(indices=indices):
            for index in indices:
                yield from _expression_nodes(index)
        case Binary(left, _, right):
            yield from _expression_nodes(left)
            yield from _expression_nodes(right)
        case Cast(operand=operand) | Sum(_, _, operand):
            yield from _expression_nodes(operand)


def compile_contract(
    isa: ISA | None,
    name: str,
    function: FunctionType | ParsedFunction,
) -> ContractDefinition:
    source = TisaParser.parse(function)
    source.validate_commands(Part.CONTRACT)
    inputs = []
    outputs = []
    dimensions = {}
    for parameter in inspect.signature(
        source.function, eval_str=True
    ).parameters.values():
        layout = parameter.annotation
        bank = None
        if isinstance(layout, LocatedType):
            try:
                bank = layout.argument_bank(isa)
            except ValueError as error:
                raise source.error(source.node, f"{parameter.name}: {error}") from error
            layout = layout.layout
        if (
            parameter.kind
            not in (
                parameter.POSITIONAL_ONLY,
                parameter.POSITIONAL_OR_KEYWORD,
                parameter.KEYWORD_ONLY,
            )
            or parameter.default is not parameter.empty
            or not isinstance(layout, StateFieldType)
            or layout.shape is None
        ):
            raise source.error(
                source.node,
                f"{parameter.name}: expected a tensor with an explicit shape",
            )
        for size in layout.shape:
            if isinstance(size, Dimension):
                dimensions[validate_identifier(size.name)] = None
            elif type(size) is not int or size <= 0:
                raise source.error(
                    source.node,
                    "tensor dimensions must be positive integers or symbolic dimensions",
                )
        tensor = Tensor(validate_identifier(parameter.name), layout, bank)
        if parameter.kind == parameter.KEYWORD_ONLY:
            outputs.append(tensor)
        else:
            inputs.append(tensor)
    if not outputs:
        raise source.error(
            source.node, "expected at least one keyword-only output tensor"
        )
    tensors = {tensor.name: tensor for tensor in inputs + outputs}
    if tensors.keys() & dimensions.keys():
        raise source.error(source.node, "tensor names must differ from dimension names")
    output_names = {tensor.name for tensor in outputs}
    body = ContractBody(source, tensors, dimensions, output_names)
    body.compile(source.node.body)
    missing = output_names - body.referenced_outputs
    if missing:
        raise source.error(
            source.node, f"no postcondition mentions {', '.join(sorted(missing))}"
        )
    return ContractDefinition(
        isa,
        name,
        tuple(dimensions),
        tuple(inputs),
        tuple(outputs),
        tuple(body.requirements),
        body.objective,
        tuple(body.postconditions),
        tuple(body.preconditions),
        tuple(body.calls),
    )


class ContractBody:
    def __init__(
        self,
        source: ParsedFunction,
        tensors: Mapping[str, Tensor],
        dimensions: Mapping[str, None],
        outputs: set[str],
    ) -> None:
        self.source = source
        self.tensors = tensors
        self.dimensions = dimensions
        self.outputs = outputs
        self.calls = []
        self.indices = set()
        self.locals = {}
        self.requirements = []
        self.preconditions = []
        self.postconditions = []
        self.referenced_outputs = set()
        self.objective = None

    @property
    def local_names(self) -> set[str]:
        return self.tensors.keys() | self.indices | self.locals.keys()

    def bound(self, node: ast.expr) -> Constant | Name:
        if (
            isinstance(node, ast.Constant)
            and type(node.value) is int
            and node.value >= 0
        ):
            return Constant(node.value)
        if isinstance(node, ast.Name) and node.id not in self.local_names:
            value = self.source.names.get(node.id)
            if isinstance(value, Dimension) and value.name in self.dimensions:
                return Name(value.name)
        raise self.source.error(
            node, "expected a contract dimension or nonnegative integer"
        )

    def range_bound(self, node: ast.expr) -> Constant | Name:
        if (
            isinstance(node, ast.Call)
            and self.source.is_builtin(node.func, "range", self.local_names)
            and len(node.args) == 1
            and not node.keywords
        ):
            return self.bound(node.args[0])
        raise self.source.error(node, "expected range(bound)")

    def bind_index(self, target: ast.expr) -> str:
        if not isinstance(target, ast.Name):
            raise self.source.error(target, "expected an index name")
        name = validate_identifier(target.id)
        if name in self.local_names or name in self.dimensions:
            raise self.source.error(target, f"index {name!r} shadows an existing name")
        self.indices.add(name)
        return name

    def tensor_element(self, node: ast.Subscript) -> Element:
        if not isinstance(node.value, ast.Name) or node.value.id not in self.tensors:
            raise self.source.error(node, "expected an indexed tensor element")
        name = node.value.id
        subscripts = (
            node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        )
        rank = len(self.tensors[name].layout.shape)
        if len(subscripts) != rank:
            raise self.source.error(
                node, f"{name} expects {rank} indices, got {len(subscripts)}"
            )
        return Element(name, tuple(self.expression(index) for index in subscripts))

    def expression(self, node: ast.expr) -> Expression:
        if isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC:
            return Binary(
                self.expression(node.left),
                ARITHMETIC[type(node.op)],
                self.expression(node.right),
            )
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return Binary(Constant(0), "-", self.expression(node.operand))
        if isinstance(node, ast.Name):
            if node.id in self.locals:
                return self.locals[node.id]
            if node.id in self.indices:
                return Name(node.id)
            return self.bound(node)
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return Constant(node.value)
        if isinstance(node, ast.Subscript):
            return self.tensor_element(node)
        if isinstance(node, ast.Call):
            if self.source.command(node) == "cast":
                return self.cast(node)
            if (
                len(node.args) == 1
                and not node.keywords
                and self.source.is_builtin(node.func, "sum", self.local_names)
            ):
                return self.reduction(node.args[0])
        raise self.source.error(node, "unsupported contract expression")

    def cast(self, node: ast.Call) -> Cast:
        options = {option.arg: option.value for option in node.keywords}
        if (
            len(node.args) != 1
            or len(options) != len(node.keywords)
            or "dtype" not in options
            or options.keys() - {"dtype", "overflow", "integer_overflow"}
        ):
            raise self.source.error(
                node, "expected cast(value, dtype=..., overflow=...)"
            )
        dtype_node = options["dtype"]
        overflow_node = options.get("overflow", ast.Constant(value="auto"))
        overflow = (
            overflow_node.value if isinstance(overflow_node, ast.Constant) else None
        )
        if (
            isinstance(dtype_node, ast.Attribute)
            and dtype_node.attr == "dtype"
            and isinstance(dtype_node.value, ast.Name)
            and dtype_node.value.id in self.tensors
        ):
            tensor = self.tensors[dtype_node.value.id]
            dtype = (
                TensorDType(tensor.name)
                if isinstance(tensor.layout.dtype, NumericFamily)
                else tensor.layout.dtype
            )
        else:
            dtype = dtype_node.value if isinstance(dtype_node, ast.Constant) else None
        integer_overflow = None
        if "integer_overflow" in options:
            policy = options["integer_overflow"]
            if not isinstance(policy, ast.Constant) or policy.value not in (
                "wrap",
                "saturate",
            ):
                raise self.source.error(
                    node, "integer_overflow must be 'wrap' or 'saturate'"
                )
            integer_overflow = policy.value
        try:
            return make_cast(
                self.expression(node.args[0]), dtype, overflow, integer_overflow
            )
        except ValueError as error:
            raise self.source.error(node, str(error)) from error

    def contract_call(self, node: ast.Call, contract: ContractDefinition) -> None:
        if contract.isa is not None:
            raise self.source.error(node, "contract calls require a portable contract")
        if len(node.args) > len(contract.inputs):
            raise self.source.error(
                node, "contract call inputs must match the portable signature"
            )
        arguments = {
            formal.name: actual for formal, actual in zip(contract.inputs, node.args)
        }
        expected = {t.name for t in (*contract.inputs, *contract.outputs)}
        for keyword in node.keywords:
            if keyword.arg not in expected or keyword.arg in arguments:
                raise self.source.error(
                    node,
                    "contract call inputs and outputs must match the portable signature",
                )
            arguments[keyword.arg] = keyword.value
        if arguments.keys() != expected:
            raise self.source.error(
                node, "contract call inputs and outputs must match the portable signature"
            )
        actuals = {}
        for formal in (*contract.inputs, *contract.outputs):
            actual = arguments[formal.name]
            if not isinstance(actual, ast.Name) or actual.id not in self.tensors:
                raise self.source.error(node, "contract arguments must be caller tensors")
            if (formal in contract.outputs) != (actual.id in self.outputs):
                raise self.source.error(
                    node, f"{formal.name}: input/output role must match the called contract"
                )
            actuals[formal.name] = self.tensors[actual.id]
        if len({t.name for t in actuals.values() if t.name in self.outputs}) != len(
            contract.outputs
        ):
            raise self.source.error(node, "contract outputs must be distinct tensors")
        try:
            instance = instantiate(
                contract, actuals, self.local_names | self.dimensions.keys()
            )
        except ValueError as error:
            raise self.source.error(node, str(error)) from error
        self.requirements.extend(instance.requirements)
        self.preconditions.extend(instance.preconditions)
        self.postconditions.extend(instance.postconditions)
        self.referenced_outputs.update(t.name for t in instance.outputs)
        self.calls.append(contract)

    def reduction(self, node: ast.expr) -> Sum:
        if not isinstance(node, ast.GeneratorExp) or len(node.generators) != 1:
            raise self.source.error(node, "expected sum of a single range generator")
        generator = node.generators[0]
        if generator.ifs or generator.is_async:
            raise self.source.error(node, "expected an unfiltered range generator")
        upper = self.range_bound(generator.iter)
        index = self.bind_index(generator.target)
        value = self.expression(node.elt)
        self.indices.remove(index)
        return Sum(index, upper, value)

    def condition(
        self,
        node: ast.expr,
        command: str,
        loops: tuple[tuple[str, Constant | Name], ...],
    ) -> None:
        if not isinstance(node, ast.Compare):
            raise self.source.error(node, f"expected a comparison in {command}")
        left = self.expression(node.left)
        for operation, operand in zip(node.ops, node.comparators, strict=True):
            op = COMPARISONS.get(type(operation))
            if op is None:
                raise self.source.error(node, f"unsupported comparison in {command}")
            right = self.expression(operand)
            predicate = Binary(left, op, right)
            nodes = tuple(_expression_nodes(predicate))
            outputs = self.outputs.intersection(
                item.name for item in nodes if isinstance(item, Element)
            )
            if command == "requires" and outputs:
                raise self.source.error(node, "preconditions may only read inputs")
            if command == "ensure":
                self.postconditions.append(Condition(loops, predicate))
                self.referenced_outputs.update(outputs)
            elif not loops and all(
                isinstance(item, (Binary, Constant, Name)) for item in nodes
            ):
                if op in (">", ">="):
                    self.requirements.append(
                        Comparison(right, "<" if op == ">" else "<=", left)
                    )
                else:
                    self.requirements.append(Comparison(left, op, right))
            else:
                self.preconditions.append(Condition(loops, predicate))
            left = right

    def compile(
        self,
        statements: Iterable[ast.stmt],
        loops: tuple[tuple[str, Constant | Name], ...] = (),
    ) -> None:
        for statement in statements:
            if isinstance(statement, ast.For) and not statement.orelse:
                upper = self.range_bound(statement.iter)
                index = self.bind_index(statement.target)
                outer_locals = self.locals
                self.locals = outer_locals.copy()
                self.compile(statement.body, (*loops, (index, upper)))
                self.locals = outer_locals
                self.indices.remove(index)
                continue
            if (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
            ):
                name = validate_identifier(statement.targets[0].id)
                if name in self.local_names or name in self.dimensions:
                    raise self.source.error(
                        statement, f"local {name!r} shadows an existing name"
                    )
                self.locals[name] = self.expression(statement.value)
                continue
            if isinstance(statement, ast.Expr) and isinstance(
                statement.value, ast.Call
            ):
                call = statement.value
                command = self.source.command(call)
                callee = (
                    self.source.names.get(call.func.id)
                    if isinstance(call.func, ast.Name)
                    and call.func.id not in self.local_names
                    else None
                )
                if isinstance(callee, ContractDefinition):
                    if loops:
                        raise self.source.error(
                            call, "whole-tensor contract calls must be at top level"
                        )
                    self.contract_call(call, callee)
                    continue
                if (
                    command in ("requires", "ensure")
                    and call.args
                    and not call.keywords
                ):
                    for argument in call.args:
                        self.condition(argument, command, loops)
                    continue
                if command == "minimize" and len(call.args) == 1 and not call.keywords:
                    metric = self.source.references.get(call.args[0])
                    if loops or self.objective is not None or metric != cycles:
                        raise self.source.error(
                            call, "expected a single top-level minimize(tisa.cycles)"
                        )
                    self.objective = cycles
                    continue
            raise self.source.error(
                statement, "expected a range loop, local assignment or contract command"
            )
