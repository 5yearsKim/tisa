"""Type-check contract calls and substitute their conditions into the caller."""

from collections.abc import Mapping
from dataclasses import replace

from ..commands import make_cast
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
from ..states.definition import Dimension
from .definition import Condition, ContractDefinition, Tensor


def instantiate(
    contract: ContractDefinition,
    arguments: Mapping[str, Tensor],
    used_names: set[str],
) -> ContractDefinition:
    dimensions = {}
    formals = (*contract.inputs, *contract.outputs)
    for formal in formals:
        actual = arguments[formal.name]
        expected = formal.layout.dtype
        observed = actual.layout.dtype
        compatible = (
            expected.accepts(observed)
            if isinstance(expected, NumericFamily)
            else expected == observed
        )
        if not compatible:
            raise ValueError(
                f"{formal.name}: dtype {observed} does not satisfy {expected}"
            )
        if formal.bank is not None and actual.bank != formal.bank:
            raise ValueError(f"{formal.name}: requires bank {formal.bank!r}")
        if len(formal.layout.shape) != len(actual.layout.shape):
            raise ValueError(f"{formal.name}: tensor rank must match the called contract")
        for expected_size, actual_size in zip(
            formal.layout.shape, actual.layout.shape, strict=True
        ):
            if isinstance(expected_size, Dimension):
                previous = dimensions.setdefault(expected_size.name, actual_size)
                if previous != actual_size:
                    raise ValueError(
                        f"{formal.name}: inconsistent dimension {expected_size.name}"
                    )
            elif expected_size != actual_size:
                raise ValueError(f"{formal.name}: expected dimension {expected_size}")

    def substitute(node: Expression, indices: Mapping[str, str]) -> Expression:
        match node:
            case Name(name):
                if name in indices:
                    return Name(indices[name])
                size = dimensions[name]
                return (
                    Name(size.name) if isinstance(size, Dimension) else Constant(size)
                )
            case Element(name, coordinates):
                return Element(
                    arguments[name].name,
                    tuple(substitute(i, indices) for i in coordinates),
                )
            case Binary(left, op, right):
                return Binary(substitute(left, indices), op, substitute(right, indices))
            case Comparison(left, op, right):
                return Comparison(
                    substitute(left, indices), op, substitute(right, indices)
                )
            case Cast(operand, dtype, overflow, integer_overflow):
                if isinstance(dtype, TensorDType):
                    tensor = arguments[dtype.name]
                    dtype = (
                        TensorDType(tensor.name)
                        if isinstance(tensor.layout.dtype, NumericFamily)
                        else tensor.layout.dtype
                    )
                return make_cast(
                    substitute(operand, indices), dtype, overflow, integer_overflow
                )
            case Sum(index, upper, term):
                bound = substitute(upper, indices)
                renamed = fresh_index(index, used_names | set(indices.values()))
                return Sum(
                    renamed, bound, substitute(term, {**indices, index: renamed})
                )
            case Constant():
                return node
        raise TypeError(f"unsupported contract expression {type(node).__name__}")

    def condition(value: Condition) -> Condition:
        indices = {}
        loops = []
        for index, upper in value.loops:
            bound = substitute(upper, indices)
            renamed = fresh_index(index, used_names | set(indices.values()))
            indices[index] = renamed
            loops.append((renamed, bound))
        return Condition(tuple(loops), substitute(value.predicate, indices))

    return replace(
        contract,
        inputs=tuple(arguments[t.name] for t in contract.inputs),
        outputs=tuple(arguments[t.name] for t in contract.outputs),
        requirements=tuple(substitute(p, {}) for p in contract.requirements),
        preconditions=tuple(condition(c) for c in contract.preconditions),
        postconditions=tuple(condition(c) for c in contract.postconditions),
    )


def fresh_index(name: str, used: set[str]) -> str:
    candidate = name
    while candidate in used:
        candidate = f"_{candidate}"
    return candidate


def portable_origins(contract: ContractDefinition) -> dict[str, ContractDefinition]:
    origins = {contract.name: contract} if contract.isa is None else {}
    for callee in contract.calls:
        for name, definition in portable_origins(callee).items():
            if name in origins and origins[name] != definition:
                raise ValueError(f"conflicting definitions for contract {name!r}")
            origins[name] = definition
    return origins


def matches_composed_contract(contract: ContractDefinition, requested: ContractDefinition) -> bool:
    """Match concrete contracts descended from the same portable definition."""
    left = portable_origins(contract)
    right = portable_origins(requested)
    common = left.keys() & right.keys()
    for name in common:
        if left[name] != right[name]:
            raise ValueError(f"conflicting definitions for contract {name!r}")
    if not common or contract.dimensions != requested.dimensions:
        return False
    actuals = {t.name: t for t in (*contract.inputs, *contract.outputs)}
    if tuple(t.name for t in contract.inputs) != tuple(
        t.name for t in requested.inputs
    ) or tuple(t.name for t in contract.outputs) != tuple(
        t.name for t in requested.outputs
    ):
        return False
    try:
        instance = instantiate(
            requested, actuals, actuals.keys() | set(contract.dimensions)
        )
    except ValueError:
        return False
    return (
        instance.requirements == contract.requirements
        and instance.preconditions == contract.preconditions
        and instance.postconditions == contract.postconditions
    )
