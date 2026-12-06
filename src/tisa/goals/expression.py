"""Goal expression traversal and compatibility names for shared nodes."""

from collections.abc import Iterator

from ..nodes import Binary, Cast, Constant, Element, Name, Sum, element_name

Variable = Name
Expression = Constant | Name | Element | Binary | Cast | Sum


def operands(expression: Expression) -> Iterator[Expression]:
    """Walk a captured expression, including subscripts and expanded local aliases."""
    yield expression
    match expression:
        case Element(indices=indices):
            for index in indices:
                yield from operands(index)
        case Binary(left, _, right):
            yield from operands(left)
            yield from operands(right)
        case Cast(operand=operand) | Sum(_, _, operand):
            yield from operands(operand)
