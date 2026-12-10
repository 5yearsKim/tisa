"""Build schedule candidates by editing named loops."""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace

from ..nodes import Binary, Call, Choice, Comparison, Constant, Name
from ..utils import validate_identifier
from .definition import (
    Conditional,
    Invocation,
    Local,
    Loop,
    ScalarExpression,
    ScheduleDefinition,
    Statement,
    TileCall,
    UnrolledIterations,
    ViewBinding,
)


def walk(body: tuple[Statement, ...]) -> Iterator[Statement]:
    for statement in body:
        yield statement
        if isinstance(statement, (Loop, UnrolledIterations)):
            yield from walk(statement.body)
        elif isinstance(statement, Conditional):
            yield from walk(statement.when_true)
            yield from walk(statement.when_false)


def find_loop(schedule: ScheduleDefinition, region: str, index: str | None) -> Loop:
    roots = [
        statement
        for statement in walk(schedule.body)
        if isinstance(statement, Loop) and statement.label == region
    ]
    if not roots:
        raise ValueError(f"unknown loop region {region!r}")
    if len(roots) != 1:
        raise ValueError(f"ambiguous loop region {region!r}")
    (root,) = roots
    if index is None:
        return root
    matches = [
        statement
        for statement in walk((root,))
        if isinstance(statement, Loop) and statement.index == index
    ]
    if not matches:
        raise ValueError(f"no loop over {index!r} in region {region!r}")
    if len(matches) != 1:
        raise ValueError(f"ambiguous loop index {index!r} in region {region!r}")
    return matches[0]


def edit(
    schedule: ScheduleDefinition,
    loop: Loop,
    replacement: tuple[Statement, ...],
    suffix: str,
    *,
    name: str | None = None,
) -> ScheduleDefinition:
    def edit_body(body: tuple[Statement, ...]) -> tuple[Statement, ...]:
        result = []
        for statement in body:
            if statement is loop:
                result.extend(replacement)
            elif isinstance(statement, (Loop, UnrolledIterations)):
                result.append(replace(statement, body=edit_body(statement.body)))
            elif isinstance(statement, Conditional):
                result.append(
                    replace(
                        statement,
                        when_true=edit_body(statement.when_true),
                        when_false=edit_body(statement.when_false),
                    )
                )
            else:
                result.append(statement)
        return tuple(result)

    return replace(
        schedule,
        name=candidate_name(schedule, suffix, name),
        body=edit_body(schedule.body),
    )


def candidate_name(schedule: ScheduleDefinition, suffix: str, name: str | None) -> str:
    return f"{schedule.name}_{suffix}" if name is None else validate_identifier(name)


def block_loop(schedule: ScheduleDefinition, loop: Loop, factor: int) -> Loop:
    if type(factor) is not int or factor < 2:
        raise ValueError("loop factor must be an integer of at least 2")
    names = set(schedule.contract.dimensions)
    for statement in walk(schedule.body):
        if isinstance(statement, (Loop, UnrolledIterations)):
            names.add(statement.index)
        elif isinstance(statement, (Local, ViewBinding)):
            names.add(statement.name)
        elif isinstance(statement, TileCall) and statement.result is not None:
            names.add(statement.result)
    index = f"{loop.index}_outer"
    while index in names:
        index += "_"
    step = Constant(1) if loop.step is None else loop.step
    return replace(loop, index=index, step=Binary(step, "*", Constant(factor)))


def split(
    schedule: ScheduleDefinition,
    region: str,
    index: str | None,
    factor: int,
    *,
    name: str | None = None,
) -> ScheduleDefinition:
    loop = find_loop(schedule, region, index)
    return edit(
        schedule,
        loop,
        (split_loop(schedule, loop, factor),),
        f"split_{loop.index}_{factor}",
        name=name,
    )


def split_loop(schedule: ScheduleDefinition, loop: Loop, factor: int) -> Loop:
    outer = block_loop(schedule, loop, factor)
    start = Name(outer.index)
    end = Binary(start, "+", outer.step)
    step = Constant(1) if loop.step is None else loop.step
    # Clip the inner loop at the original bound in either direction.
    stop = Choice(
        Comparison(step, ">", Constant(0)),
        Call("min", (end, loop.stop)),
        Call("max", (end, loop.stop)),
    )
    inner = replace(loop, start=start, stop=stop, label=None)
    return replace(outer, body=(inner,))


def tile(
    schedule: ScheduleDefinition,
    region: str,
    factors: Mapping[str, int],
    *,
    name: str | None = None,
) -> ScheduleDefinition:
    if not factors:
        raise ValueError("tile requires at least one loop index and factor")
    indices = tuple(factors)
    root = find_loop(schedule, region, indices[0])
    chain = loop_chain(root, len(indices))
    if tuple(loop.index for loop in chain) != indices:
        raise ValueError(
            "tile factors must list directly nested loop indices from outer to inner"
        )

    candidate = schedule
    tile_indices = []
    for index, factor in factors.items():
        loop = find_loop(candidate, region, index)
        outer = split_loop(candidate, loop, factor)
        candidate = edit(candidate, loop, (outer,), f"split_{index}_{factor}")
        tile_indices.append(outer.index)
    blocked = reorder(candidate, region, tile_indices[0], (*tile_indices, *indices))
    suffix = "_".join(f"{index}_{factor}" for index, factor in factors.items())
    return replace(blocked, name=candidate_name(schedule, f"tile_{suffix}", name))


def unroll(
    schedule: ScheduleDefinition,
    region: str,
    index: str | None,
    factor: int,
    *,
    name: str | None = None,
) -> ScheduleDefinition:
    loop = find_loop(schedule, region, index)
    outer = block_loop(schedule, loop, factor)
    step = Constant(1) if loop.step is None else loop.step
    lanes = UnrolledIterations(
        loop.index, Name(outer.index), loop.stop, step, factor, loop.body
    )
    return edit(
        schedule,
        loop,
        (replace(outer, body=(lanes,)),),
        f"unroll_{loop.index}_{factor}",
        name=name,
    )


def references(expression: ScalarExpression | None) -> set[str]:
    if isinstance(expression, Name):
        return {expression.name}
    if isinstance(expression, Binary):
        return references(expression.left) | references(expression.right)
    if isinstance(expression, Call) and expression.name != "base":
        return set().union(*(references(arg) for arg in expression.arguments))
    if isinstance(expression, Choice):
        return (
            references(expression.condition.left)
            | references(expression.condition.right)
            | references(expression.when_true)
            | references(expression.when_false)
        )
    return set()


def loop_chain(root: Loop, count: int) -> list[Loop]:
    chain = [root]
    for _ in range(1, count):
        body = chain[-1].body
        if len(body) != 1 or not isinstance(body[0], Loop):
            raise ValueError(
                "expected directly nested loops with no intervening statements"
            )
        if body[0].label is not None:
            raise ValueError(f"cannot cross loop region {body[0].label!r}")
        chain.append(body[0])
    return chain


def reorder(
    schedule: ScheduleDefinition,
    region: str,
    index: str | None,
    order: Sequence[str],
    *,
    name: str | None = None,
) -> ScheduleDefinition:
    root = find_loop(schedule, region, index)
    if isinstance(order, str) or len(order) < 2:
        raise ValueError("reorder requires at least two loop indices")
    chain = loop_chain(root, len(order))

    loops = {loop.index: loop for loop in chain}
    if len(loops) != len(order) or set(order) != loops.keys():
        raise ValueError(
            "reorder must list each loop index in the selected nest exactly once"
        )
    old_outer: set[str] = set()
    for loop in chain:
        new_outer = set(order[: order.index(loop.index)])
        bounds = references(loop.start) | references(loop.stop) | references(loop.step)
        changed = bounds & (new_outer ^ old_outer)
        if changed:
            indices = ", ".join(sorted(changed))
            raise ValueError(
                f"reorder would change the scope of {indices} in bounds of {loop.index!r}"
            )
        old_outer.add(loop.index)

    body = chain[-1].body
    for loop_index in reversed(order):
        body = (replace(loops[loop_index], body=body, label=None),)
    (outer,) = body
    return edit(
        schedule,
        root,
        (replace(outer, label=root.label),),
        "reorder_" + "_".join(order),
        name=name,
    )


def replace_loop(
    schedule: ScheduleDefinition,
    region: str,
    index: str | None,
    rewrite: Callable[[Loop], Iterable[Statement]],
    *,
    name: str | None = None,
) -> ScheduleDefinition:
    loop = find_loop(schedule, region, index)
    replacement = tuple(rewrite(loop))
    for statement in walk(replacement):
        if isinstance(statement, Invocation):
            if schedule.tile_ir_only:
                raise ValueError(
                    "tile_ir_only schedule cannot add a direct instruction"
                )
            definition = schedule.isa._instructions.get(statement.name)
            if definition is None:
                raise ValueError(f"unknown replacement instruction {statement.name!r}")
            if len(statement.operands) != len(definition.operands):
                raise ValueError(
                    f"incorrect operand count for replacement instruction {statement.name!r}"
                )
        elif not isinstance(
            statement,
            (Local, Loop, UnrolledIterations, Conditional, ViewBinding, TileCall),
        ):
            raise ValueError(
                "replacement must contain loop, local, tile, or instruction statements"
            )
    candidate = edit(schedule, loop, replacement, f"replace_{loop.index}", name=name)
    labels = set()
    for statement in walk(candidate.body):
        if isinstance(statement, Loop) and statement.label is not None:
            label = validate_identifier(statement.label)
            if label in labels:
                raise ValueError(f"duplicate loop region {label!r}")
            labels.add(label)
    return candidate
