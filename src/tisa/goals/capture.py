"""Lower goal functions to contracts over symbolic tensors."""

import ast
import inspect

from ..dimensions import Dimension, format_dimension
from ..source import BINARY_OPERATORS, COMPARISONS, FunctionSource
from ..state_layout import StateFieldType
from ..syntax import validate_identifier
from .commands import cycles
from .definition import GoalDefinition, Tensor
from .expression import Binary, Cast, Constant, Element, Sum


def compile_goal(isa, name, function, *, version=None):
    source = FunctionSource(function)
    inputs = []
    outputs = []
    dimensions = {}
    for parameter in inspect.signature(function, eval_str=True).parameters.values():
        layout = parameter.annotation
        if (
            parameter.kind not in (
                parameter.POSITIONAL_ONLY,
                parameter.POSITIONAL_OR_KEYWORD,
                parameter.KEYWORD_ONLY,
            )
            or parameter.default is not parameter.empty
            or not isinstance(layout, StateFieldType)
            or layout.dtype not in ("i8", "i32")
            or layout.shape is None
            or len(layout.shape) != 2
        ):
            raise source.error(source.node, f"{parameter.name}: expected a rank-two tensor")
        for size in layout.shape:
            if isinstance(size, Dimension):
                dimensions[validate_identifier(size.name)] = None
            elif type(size) is not int or size <= 0:
                raise source.error(
                    source.node, "tensor dimensions must be positive integers or symbolic dimensions"
                )
        tensor = Tensor(validate_identifier(parameter.name), layout)
        if parameter.kind == parameter.KEYWORD_ONLY:
            outputs.append(tensor)
        else:
            inputs.append(tensor)
    if len(outputs) != 1:
        raise source.error(source.node, "expected exactly one keyword-only output tensor")
    tensors = {tensor.name: tensor for tensor in inputs + outputs}
    if tensors.keys() & dimensions.keys():
        raise source.error(source.node, "tensor names must differ from dimension names")
    body = GoalBody(source, tensors, dimensions, outputs[0])
    requirements, objective, row, column, expression = body.compile()
    return GoalDefinition(
        isa, name, tuple(dimensions), tuple(inputs), outputs[0],
        tuple(requirements), objective, row, column, expression, version,
    )


class GoalBody:
    def __init__(self, source, tensors, dimensions, output):
        self.source = source
        self.tensors = tensors
        self.dimensions = dimensions
        self.output = output
        self.indices = set()
        self.locals = {}

    @property
    def local_names(self):
        return self.tensors.keys() | self.indices | self.locals.keys()

    def bound(self, node):
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value >= 0:
            return str(node.value)
        if isinstance(node, ast.Name) and node.id not in self.local_names:
            value = self.source.names.get(node.id)
            if isinstance(value, Dimension) and value.name in self.dimensions:
                return value.name
        raise self.source.error(node, "expected a goal dimension or nonnegative integer")

    def range_bound(self, node):
        if (
            isinstance(node, ast.Call)
            and self.source.is_builtin(node.func, "range", self.local_names)
            and len(node.args) == 1
            and not node.keywords
        ):
            return self.bound(node.args[0])
        raise self.source.error(node, "expected range(bound)")

    def bind_index(self, target):
        if not isinstance(target, ast.Name):
            raise self.source.error(target, "expected an index name")
        name = validate_identifier(target.id)
        if name in self.local_names or name in self.dimensions:
            raise self.source.error(target, f"index {name!r} shadows an existing name")
        self.indices.add(name)
        return name

    def scalar(self, node, operand):
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPERATORS:
            op = BINARY_OPERATORS[type(node.op)]
            return f"({self.scalar(node.left, operand)} {op} {self.scalar(node.right, operand)})"
        return operand(node)

    def comparison(self, node):
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            op = COMPARISONS.get(type(node.ops[0]))
            if op is not None:
                left = self.scalar(node.left, self.bound)
                right = self.scalar(node.comparators[0], self.bound)
                # Normalize comparisons to put lower bounds on the left.
                if op in (">", ">="):
                    left, right = right, left
                    op = "<=" if op == ">=" else "<"
                return f"{left} {op} {right}"
        raise self.source.error(node, "expected a comparison between dimension expressions")

    def tensor_element(self, node, expected=None):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id in self.tensors
            and isinstance(node.slice, ast.Tuple)
            and len(node.slice.elts) == 2
        ):
            name = node.value.id
            if expected is not None and name != expected:
                raise self.source.error(node, f"expected output tensor {expected!r}")
            indices = []
            for index in node.slice.elts:
                if isinstance(index, ast.Name) and index.id in self.indices:
                    indices.append(index.id)
                elif (
                    isinstance(index, ast.Constant)
                    and type(index.value) is int
                    and index.value >= 0
                ):
                    indices.append(str(index.value))
                else:
                    raise self.source.error(index, "expected a loop index or nonnegative integer")
            return name, indices
        raise self.source.error(node, "expected a tensor element indexed by row and column")

    def expression(self, node):
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPERATORS:
            return Binary(self.expression(node.left), BINARY_OPERATORS[type(node.op)],
                          self.expression(node.right))
        if isinstance(node, ast.Name) and node.id in self.locals:
            return self.locals[node.id]
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return Constant(node.value)
        if isinstance(node, ast.Subscript):
            name, indices = self.tensor_element(node)
            if name == self.output.name:
                raise self.source.error(node, "the goal expression may only read input tensors")
            return Element(name, *indices)
        if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
            command = self.source.tisa_command(node.func, self.local_names)
            if command in ("i32", "wrap_i32"):
                return Cast(command, self.expression(node.args[0]))
            if self.source.is_builtin(node.func, "sum", self.local_names):
                return self.reduction(node.args[0])
        raise self.source.error(node, "unsupported goal expression")

    def reduction(self, node):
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

    def compile(self):
        statements = self.source.node.body
        requirements = []
        objective = None
        for statement in statements[:-1]:
            if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
                call = statement.value
                command = self.source.tisa_command(call.func, self.tensors)
                if command == "requires" and call.args and not call.keywords:
                    requirements.extend(self.comparison(arg) for arg in call.args)
                    continue
                if command == "minimize" and len(call.args) == 1 and not call.keywords:
                    metric = self.source.tisa_command(call.args[0], self.tensors)
                    if objective is not None or metric != cycles:
                        raise self.source.error(call, "expected a single minimize(tisa.cycles)")
                    objective = cycles
                    continue
            raise self.source.error(statement, "expected a goal requirement or objective")
        row_loop = statements[-1]
        if not isinstance(row_loop, ast.For) or row_loop.orelse or len(row_loop.body) != 1:
            raise self.source.error(row_loop, "expected nested output row and column loops")
        column_loop = row_loop.body[0]
        if not isinstance(column_loop, ast.For) or column_loop.orelse:
            raise self.source.error(column_loop, "expected an output column loop")
        rows, columns = map(format_dimension, self.output.layout.shape)
        if self.range_bound(row_loop.iter) != rows:
            raise self.source.error(row_loop.iter, "row loop must cover the output shape")
        row = self.bind_index(row_loop.target)
        if self.range_bound(column_loop.iter) != columns:
            raise self.source.error(column_loop.iter, "column loop must cover the output shape")
        column = self.bind_index(column_loop.target)
        for statement in column_loop.body[:-1]:
            if (
                not isinstance(statement, ast.Assign)
                or len(statement.targets) != 1
                or not isinstance(statement.targets[0], ast.Name)
            ):
                raise self.source.error(statement, "expected a local goal expression assignment")
            name = validate_identifier(statement.targets[0].id)
            if name in self.local_names or name in self.dimensions:
                raise self.source.error(statement, f"local {name!r} shadows an existing name")
            self.locals[name] = self.expression(statement.value)
        return requirements, objective, row, column, self.ensure(column_loop.body[-1], row, column)

    def ensure(self, statement, row, column):
        if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
            raise self.source.error(statement, "expected an ensure statement")
        call = statement.value
        if (
            self.source.tisa_command(call.func, self.local_names) != "ensure"
            or len(call.args) != 1
            or call.keywords
        ):
            raise self.source.error(call, "expected ensure(output[row, column] == expression)")
        comparison = call.args[0]
        if (
            not isinstance(comparison, ast.Compare)
            or len(comparison.ops) != 1
            or not isinstance(comparison.ops[0], ast.Eq)
        ):
            raise self.source.error(comparison, "expected an equality in ensure")
        _, indices = self.tensor_element(comparison.left, self.output.name)
        if indices != [row, column]:
            raise self.source.error(comparison.left, "ensure must constrain each output element")
        return self.expression(comparison.comparators[0])
