"""Lower Python schedule bodies to ordered statements."""

from __future__ import annotations

import ast
import inspect
from collections.abc import Iterable, Iterator, Mapping
from types import FunctionType
from typing import TYPE_CHECKING

from ..commands import Part
from ..contracts.definition import ContractDefinition, Tensor
from ..nodes import BankAccess, Binary, Call, Comparison, Constant, Name
from ..parser import ParsedFunction, TisaParser
from ..parser.operators import ARITHMETIC, COMPARISONS
from ..states.definition import Dimension, StateFieldType
from ..states.location import Location
from ..tile_ir.rules import Form, Operation
from ..tile_ir.types import Bank, LocatedType, Locations
from ..tile_ir.views import Slot, TileName, TileSlice, ViewExpression
from ..utils import validate_identifier
from .definition import (
    Conditional,
    Invocation,
    Local,
    Loop,
    Overwrite,
    Placement,
    ScalarExpression,
    ScheduleDefinition,
    StateFieldReference,
    Statement,
    TileCall,
    TileRuleCall,
    ViewBinding,
)

if TYPE_CHECKING:
    from ..isa import ISA


def compile_schedule(
    isa: ISA,
    name: str,
    contract: ContractDefinition,
    function: FunctionType | ParsedFunction,
    *,
    tile_ir_only: bool = False,
) -> ScheduleDefinition:
    source = TisaParser.parse(function)
    source.validate_commands(Part.SCHEDULE)
    parameters = tuple(
        inspect.signature(source.function, eval_str=True).parameters.values()
    )
    tensors = (*contract.inputs, *contract.outputs)
    if len(parameters) != len(tensors) or any(
        parameter.name != tensor.name
        or parameter.default is not parameter.empty
        or parameter.kind
        not in (
            (parameter.KEYWORD_ONLY,)
            if tensor in contract.outputs
            else (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
        )
        for parameter, tensor in zip(parameters, tensors)
    ):
        raise source.error(
            source.node, "schedule parameters must match the contract signature"
        )
    body = ScheduleBody(isa, contract, source, tile_ir_only=tile_ir_only)
    for parameter, tensor in zip(parameters, tensors, strict=True):
        body.parameter(parameter, tensor)
    statements = body.compile(
        source.node.body, {tensor.name: tensor for tensor in tensors}
    )
    missing = {tensor.name for tensor in tensors} - body.placed
    if missing:
        raise source.error(
            source.node, f"missing placement for {', '.join(sorted(missing))}"
        )
    return ScheduleDefinition(
        isa,
        contract,
        name,
        tuple(body.placements),
        statements,
        tuple(body.requirements),
        tile_ir_only,
    )


class ScheduleBody:
    def __init__(
        self,
        isa: ISA,
        contract: ContractDefinition,
        source: ParsedFunction,
        *,
        tile_ir_only: bool,
    ) -> None:
        self.isa = isa
        self.contract = contract
        self.source = source
        self.tile_ir_only = tile_ir_only
        self.state = object()
        self.placements = []
        self.placed = set()
        self.requirements = []
        self.loop_labels: set[str] = set()

    def parameter(self, parameter: inspect.Parameter, tensor: Tensor) -> None:
        annotation = parameter.annotation
        if isinstance(annotation, LocatedType):
            if annotation.layout != tensor.layout:
                raise self.source.error(
                    self.source.node,
                    f"{tensor.name}: dtype and shape must match the contract",
                )
            try:
                bank = annotation.argument_bank(self.isa)
            except ValueError as error:
                raise self.source.error(
                    self.source.node, f"{tensor.name}: {error}"
                ) from error
            self.place_tensor(tensor, bank, self.source.node)
        elif isinstance(annotation, StateFieldType) and annotation != tensor.layout:
            raise self.source.error(
                self.source.node, f"{tensor.name}: dtype and shape must match the contract"
            )
        elif tensor.bank is not None:
            self.place_tensor(tensor, tensor.bank, self.source.node)

    def place_tensor(
        self, tensor: Tensor, bank: str, node: ast.stmt | ast.expr
    ) -> None:
        if tensor.name in self.placed:
            raise self.source.error(node, f"duplicate placement for {tensor.name!r}")
        if tensor.bank is not None and tensor.bank != bank:
            raise self.source.error(
                node, f"{tensor.name}: contract requires bank {tensor.bank!r}"
            )
        kind = "output" if tensor in self.contract.outputs else "input"
        self.placements.append(Placement(kind, (tensor.name,), bank))
        self.placed.add(tensor.name)

    def require_shape(self, call: ast.Call) -> None:
        if not call.args or call.keywords:
            raise self.source.error(
                call, "expected one or more schedule shape comparisons"
            )
        dimensions = {name: Name(name) for name in self.contract.dimensions}
        for condition in call.args:
            if isinstance(condition, ast.Compare) and len(condition.ops) == 1:
                op = COMPARISONS.get(type(condition.ops[0]))
                if op is not None:
                    left = self.scalar(condition.left, dimensions)
                    right = self.scalar(condition.comparators[0], dimensions)
                    self.requirements.append(Comparison(left, op, right))
                    continue
            raise self.source.error(
                condition, "expected a comparison between shape expressions"
            )

    def value(self, node: ast.expr, names: Mapping[str, object]) -> object:
        if isinstance(node, ast.Name):
            if node.id in names:
                return names[node.id]
            constant = self.source.names.get(node.id)
            if type(constant) is int:
                return Constant(constant)
            if constant is self.isa.locations:
                return constant
            if constant is self.isa:
                return constant
            if isinstance(constant, Bank) and constant.isa is self.isa:
                return constant
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return Constant(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return Binary(Constant(0), "-", self.scalar(node.operand, names))
        if isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC:
            left = self.scalar(node.left, names)
            right = self.scalar(node.right, names)
            return Binary(left, ARITHMETIC[type(node.op)], right)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.FloorDiv):
            return Binary(
                self.scalar(node.left, names), "//", self.scalar(node.right, names)
            )
        if isinstance(node, ast.Tuple):
            return tuple(self.value(item, names) for item in node.elts)
        if isinstance(node, ast.Attribute):
            owner = self.value(node.value, names)
            if owner is self.isa and node.attr == "locations":
                return self.isa.locations
            if isinstance(owner, Tensor) and node.attr == "shape":
                return tuple(
                    Name(size.name) if isinstance(size, Dimension) else Constant(size)
                    for size in owner.layout.shape
                )
            if isinstance(owner, Locations) and node.attr in owner.banks:
                return owner.banks[node.attr]
            if owner is self.state:
                if (
                    self.isa.state is None
                    or node.attr not in self.isa.state.__tisa_fields__
                ):
                    raise self.source.error(
                        node, f"undeclared state field {node.attr!r}"
                    )
                return StateFieldReference(validate_identifier(node.attr))
        if isinstance(node, ast.Subscript):
            field = self.value(node.value, names)
            if isinstance(field, StateFieldReference):
                index = self.scalar(node.slice, names)
                return Location(BankAccess(field.name, index))
            if isinstance(field, Bank):
                return Slot(field, self.scalar(node.slice, names))
            if isinstance(field, (Tensor, ViewExpression)):
                axes = (
                    node.slice.elts
                    if isinstance(node.slice, ast.Tuple)
                    else (node.slice,)
                )
                bounds = []
                for axis in axes:
                    if not isinstance(axis, ast.Slice) or axis.step is not None:
                        raise self.source.error(
                            axis, "expected a tile slice without a step"
                        )
                    bounds.append(
                        tuple(
                            None if bound is None else self.scalar(bound, names)
                            for bound in (axis.lower, axis.upper)
                        )
                    )
                base = TileName(field.name) if isinstance(field, Tensor) else field
                return TileSlice(base, tuple(bounds))
        if isinstance(node, ast.Call) and not node.keywords:
            command = self.source.command(node)
            if command == "get_state" and not node.args:
                return self.state
            if command == "base" and len(node.args) == 1:
                tensor = self.value(node.args[0], names)
                if isinstance(tensor, Tensor):
                    return Call("base", (Name(tensor.name),))
            if self.source.is_builtin(node.func, "min", names) and len(node.args) == 2:
                return Call("min", tuple(self.scalar(arg, names) for arg in node.args))
        raise self.source.error(node, "unsupported schedule expression")

    def scalar(self, node: ast.expr, names: Mapping[str, object]) -> ScalarExpression:
        value = self.value(node, names)
        if isinstance(value, ScalarExpression):
            return value
        raise self.source.error(node, "expected a scalar schedule expression")

    def bind(self, target: ast.expr, value: object, names: dict[str, object]) -> str:
        if not isinstance(target, ast.Name):
            raise self.source.error(target, "expected a local name")
        name = validate_identifier(target.id)
        if name in names or (name in self.contract.dimensions and value != Name(name)):
            raise self.source.error(target, f"local {name!r} shadows an existing name")
        names[name] = value
        return name

    def assign(
        self, target: ast.expr, value: object, names: dict[str, object]
    ) -> Iterator[Local | ViewBinding]:
        if (
            isinstance(target, ast.Tuple)
            and isinstance(value, tuple)
            and len(target.elts) == len(value)
        ):
            for element, item in zip(target.elts, value):
                if isinstance(item, ScalarExpression):
                    self.bind(element, item, names)
                else:
                    yield from self.assign(element, item, names)
        elif isinstance(value, Location):
            name = self.bind(target, value, names)
            if isinstance(value.node, BankAccess):
                names[name] = Location(Name(name))
                yield Local(name, value.node)
        elif isinstance(value, ViewExpression):
            name = self.bind(target, value, names)
            names[name] = TileName(name)
            yield ViewBinding(name, value)
        elif isinstance(value, ScalarExpression):
            if isinstance(target, ast.Name) and target.id in self.contract.dimensions:
                self.bind(target, value, names)
            else:
                name = self.bind(target, value, names)
                names[name] = Name(name)
                yield Local(name, value)
        else:
            self.bind(target, value, names)

    def placement(self, call: ast.Call, names: Mapping[str, object]) -> None:
        if (
            not call.args
            or len(call.keywords) != 1
            or call.keywords[0].arg != "in_bank"
        ):
            raise self.source.error(
                call, "expected place(tensor, ..., in_bank=state.field)"
            )
        field = self.value(call.keywords[0].value, names)
        if isinstance(field, Bank):
            field = StateFieldReference(field.name)
        tensors = tuple(self.value(argument, names) for argument in call.args)
        if not isinstance(field, StateFieldReference) or any(
            not isinstance(tensor, Tensor) for tensor in tensors
        ):
            raise self.source.error(
                call, "placement requires tensors and a state field"
            )
        kind = "output" if tensors[0] in self.contract.outputs else "input"
        for tensor in tensors:
            if (tensor in self.contract.outputs) != (kind == "output"):
                raise self.source.error(call, "place inputs and output separately")
            if tensor.name in self.placed:
                raise self.source.error(
                    call, f"duplicate placement for {tensor.name!r}"
                )
            if tensor.bank is not None and tensor.bank != field.name:
                raise self.source.error(
                    call, f"{tensor.name}: contract requires bank {tensor.bank!r}"
                )
            self.placed.add(tensor.name)
        tensor_names = tuple(tensor.name for tensor in tensors)
        self.placements.append(Placement(kind, tensor_names, field.name))

    def invoke(self, call: ast.Call, names: Mapping[str, object]) -> Invocation:
        receiver = call.func
        if (
            not isinstance(receiver, ast.Attribute)
            or not isinstance(receiver.value, ast.Name)
            or receiver.value.id in names
            or self.source.names.get(receiver.value.id) is not self.isa
        ):
            raise self.source.error(
                call, "expected a call to an instruction on this ISA"
            )
        name = receiver.attr
        definition = self.isa._instructions.get(name)
        if definition is None:
            raise self.source.error(call, f"unknown instruction {name!r}")
        if self.tile_ir_only:
            raise self.source.error(
                call, f"tile_ir_only schedule cannot call instruction {name!r} directly"
            )
        if any(isinstance(arg, ast.Starred) for arg in call.args):
            raise self.source.error(call, "instruction calls require explicit operands")
        keywords = {}
        for keyword in call.keywords:
            if keyword.arg is None:
                raise self.source.error(
                    keyword, "instruction calls require explicit operands"
                )
            if keyword.arg in keywords:
                raise self.source.error(keyword, f"duplicate operand {keyword.arg!r}")
            keywords[keyword.arg] = keyword.value
        try:
            bound = definition.signature.bind(*call.args, **keywords)
        except TypeError as error:
            raise self.source.error(call, f"{name}: {error}") from error
        operands = []
        for argument in bound.arguments.values():
            value = self.value(argument, names)
            if isinstance(value, Location) and isinstance(argument, ast.Name):
                value = value.node
            if not isinstance(value, (ScalarExpression, Slot, TileName)):
                raise self.source.error(
                    argument, "expected a scalar or local tile alias"
                )
            operands.append(value)
        return Invocation(name, tuple(operands))

    def operation(
        self, call: ast.expr, names: Mapping[str, object]
    ) -> Operation | None:
        if not isinstance(call, ast.Call):
            return None
        target = call.func
        if isinstance(target, ast.Name) and target.id not in names:
            value = self.source.names.get(target.id)
            if isinstance(value, Operation):
                return value
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Attribute)
            and target.value.attr == "ops"
            and isinstance(target.value.value, ast.Name)
            and target.value.value.id not in names
            and self.source.names.get(target.value.value.id) is self.isa
        ):
            try:
                return getattr(self.isa.ops, target.attr)
            except AttributeError as error:
                raise self.source.error(call, str(error)) from error
        return None

    def tile_call(
        self,
        operation: Operation,
        statement: ast.stmt,
        call: ast.Call,
        names: dict[str, object],
        target: ast.expr | None,
        form: Form,
    ) -> TileCall:
        if operation.isa is not self.isa:
            raise self.source.error(call, "tile operation belongs to a different ISA")
        existing = isinstance(target, ast.Name) and target.id in names
        expected_form = "call" if form == "set" and not existing else form
        wants_result = target is not None and expected_form == "call"
        if expected_form == "add" and not existing:
            raise self.source.error(
                statement, "tile accumulation requires a bound destination"
            )
        kwargs = {keyword.arg: keyword.value for keyword in call.keywords}
        if (
            None in kwargs
            or len(kwargs) != len(call.keywords)
            or any(isinstance(argument, ast.Starred) for argument in call.args)
        ):
            raise self.source.error(
                call, "tile calls require explicit, unique operands"
            )
        alternatives = []
        failures = []
        for rule in self.isa.ops._rules[operation.name]:
            if rule.form != expected_form or (rule.result is not None) != wants_result:
                continue
            try:
                captures = rule.capture(call.args, kwargs, target)
            except TypeError as error:
                failures.append(str(error))
                continue
            operands = []
            for name, node in captures.items():
                value = self.value(node, names)
                if isinstance(value, Tensor):
                    value = TileName(value.name)
                if not isinstance(value, (ViewExpression, ScalarExpression)):
                    raise self.source.error(
                        node, "expected a tile view or integer operand"
                    )
                operands.append((name, value))
            alternatives.append(TileRuleCall(rule, tuple(operands)))
        if not alternatives:
            reason = f": {failures[0]}" if failures else ""
            if form == "set" and not existing and not failures:
                reason = "; an overwrite rule requires a bound destination"
            raise self.source.error(
                call, f"no matching {operation.name} tile rule{reason}"
            )
        result = None
        if wants_result:
            result = self.bind(target, None, names)
            names[result] = TileName(result)
        return TileCall(
            operation.name,
            tuple(alternatives),
            result,
            ast.unparse(statement),
            f"{self.source.path}:{statement.lineno}",
        )

    def loop(self, statement: ast.For, names: dict[str, object]) -> Loop:
        call = statement.iter
        label = None
        if isinstance(call, ast.Call) and self.source.command(call) == "named":
            call, label = self.named_loop(call)
        if (
            statement.orelse
            or not isinstance(call, ast.Call)
            or not self.source.is_builtin(call.func, "range", names)
            or call.keywords
            or not 1 <= len(call.args) <= 3
        ):
            message = (
                "expected for index in range(...)"
                if label is None
                else "expected for index in tisa.named(range(...), 'label')"
            )
            raise self.source.error(statement, message)
        bounds = [self.scalar(arg, names) for arg in call.args]
        start, stop = (Constant(0), bounds[0]) if len(bounds) == 1 else bounds[:2]
        step = bounds[2] if len(bounds) == 3 else None
        scope = names.copy()
        name = self.bind(statement.target, None, scope)
        scope[name] = Name(name)
        body = self.compile(statement.body, scope, inside_loop=True)
        return Loop(name, start, stop, step, body, label=label)

    def named_loop(self, call: ast.Call) -> tuple[ast.expr, str]:
        expected = "expected tisa.named(range(...), 'label')"
        if len(call.args) != 2 or call.keywords:
            raise self.source.error(call, expected)
        iterable, label_node = call.args
        if not isinstance(label_node, ast.Constant) or not isinstance(
            label_node.value, str
        ):
            raise self.source.error(label_node, expected)
        label = label_node.value
        try:
            validate_identifier(label)
        except ValueError as error:
            raise self.source.error(label_node, str(error)) from error
        if label in self.loop_labels:
            raise self.source.error(label_node, f"duplicate loop label {label!r}")
        self.loop_labels.add(label)
        return iterable, label

    def compile(
        self,
        statements: Iterable[ast.stmt],
        names: dict[str, object],
        *,
        inside_loop: bool = False,
    ) -> tuple[Statement, ...]:
        lowered = []
        for statement in statements:
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                operation = self.operation(statement.value, names)
                if operation is not None:
                    lowered.append(
                        self.tile_call(
                            operation,
                            statement,
                            statement.value,
                            names,
                            statement.targets[0],
                            "set",
                        )
                    )
                    continue
                value = self.value(statement.value, names)
                lowered.extend(self.assign(statement.targets[0], value, names))
                continue
            if isinstance(statement, ast.For):
                lowered.append(self.loop(statement, names))
                continue
            if isinstance(statement, ast.If):
                test = statement.test
                if (
                    not isinstance(test, ast.Compare)
                    or len(test.ops) != 1
                    or type(test.ops[0]) not in COMPARISONS
                ):
                    raise self.source.error(
                        test, "expected a schedule scalar comparison"
                    )
                condition = Comparison(
                    self.scalar(test.left, names),
                    COMPARISONS[type(test.ops[0])],
                    self.scalar(test.comparators[0], names),
                )
                lowered.append(
                    Conditional(
                        condition,
                        self.compile(statement.body, names.copy(), inside_loop=True),
                        self.compile(statement.orelse, names.copy(), inside_loop=True),
                    )
                )
                continue
            if isinstance(statement, ast.AugAssign) and isinstance(
                statement.op, ast.Add
            ):
                operation = self.operation(statement.value, names)
                if operation is not None:
                    lowered.append(
                        self.tile_call(
                            operation,
                            statement,
                            statement.value,
                            names,
                            statement.target,
                            "add",
                        )
                    )
                    continue
            if not isinstance(statement, ast.Expr) or not isinstance(
                statement.value, ast.Call
            ):
                raise self.source.error(statement, "unsupported schedule statement")
            call = statement.value
            operation = self.operation(call, names)
            if operation is not None:
                lowered.append(
                    self.tile_call(operation, statement, call, names, None, "call")
                )
                continue
            command = self.source.command(call)
            if command == "named":
                raise self.source.error(call, "use named as the iterable of a for loop")
            if command == "requires" and not inside_loop:
                self.require_shape(call)
            elif command == "place" and not inside_loop:
                self.placement(call, names)
            elif (
                command == "may_overwrite"
                and not inside_loop
                and call.args
                and not call.keywords
            ):
                locations = []
                for argument in call.args:
                    value = self.value(argument, names)
                    if (
                        isinstance(value, Location)
                        and isinstance(argument, ast.Name)
                        and isinstance(value.node, Name)
                    ):
                        locations.append(value.node)
                    elif isinstance(value, StateFieldReference):
                        locations.append(value)
                    elif isinstance(value, Bank):
                        locations.append(StateFieldReference(value.name))
                    elif isinstance(value, (Slot, TileName)):
                        locations.append(value)
                    else:
                        raise self.source.error(
                            argument, "expected a state field or local tile alias"
                        )
                lowered.append(Overwrite(tuple(locations)))
            else:
                lowered.append(self.invoke(call, names))
        return tuple(lowered)
