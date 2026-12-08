"""Engine timing and state dependencies for command streams with unlimited queues."""

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from ..exporter.operands import ExpandedCall
from ..states.access import Address
from .definition import Engine, _check_integer

OpcodePair = tuple[str, str]


@dataclass(frozen=True)
class OpTiming:
    """Cycles until completion and minimum spacing between starts on an engine."""

    engine: Engine
    latency_cycles: int
    interval_cycles: int

    def __post_init__(self) -> None:
        if not isinstance(self.engine, Engine):
            raise TypeError("engine must be an Engine")
        _check_integer("latency_cycles", self.latency_cycles, 1)
        _check_integer("interval_cycles", self.interval_cycles, 1)


# A timing function receives one named operand mapping per opcode in the rule.
TimingFunction = Callable[..., OpTiming]
TimingRule = OpTiming | TimingFunction


@dataclass(frozen=True)
class TimingModel:
    """Time opcodes or adjacent opcode pairs using fixed or operand-based rules."""

    operations: Mapping[str | OpcodePair, TimingRule]
    issue_interval_cycles: int = 1

    def __post_init__(self) -> None:
        _check_integer("issue_interval_cycles", self.issue_interval_cycles, 1)
        operations = dict(self.operations)
        for key, rule in operations.items():
            if not isinstance(key, str) and (
                not isinstance(key, tuple)
                or len(key) != 2
                or not all(isinstance(name, str) for name in key)
            ):
                raise TypeError("expected an opcode or a pair of opcodes")
            if not isinstance(rule, OpTiming) and not callable(rule):
                raise TypeError(f"{key!r} must be assigned an OpTiming or timing function")
        object.__setattr__(self, "operations", MappingProxyType(operations))

    def group(
        self, calls: Iterable[ExpandedCall]
    ) -> Iterator[tuple[tuple[ExpandedCall, ...], TimingRule]]:
        """Prefer a pair rule when both opcodes occur consecutively."""
        pending = iter(calls)
        call = next(pending, None)
        while call is not None:
            following = next(pending, None)
            if following is not None:
                rule = self.operations.get((call[0], following[0]))
                if rule is not None:
                    yield (call, following), rule
                    call = next(pending, None)
                    continue
            rule = self.operations.get(call[0])
            if rule is None:
                raise ValueError(f"{call[0]}: no operation in target timing model")
            yield (call,), rule
            call = following


@dataclass
class Footprint:
    reads: set[Address] = field(default_factory=set)
    writes: set[Address] = field(default_factory=set)


class Timeline:
    def __init__(self) -> None:
        self.cycles = 0
        self._engine_start: dict[Engine, int] = {}
        self._read_finish: dict[Address, int] = {}
        self._write_finish: dict[Address, int] = {}

    def schedule(
        self, timing: OpTiming, submitted_at: int, accesses: Footprint
    ) -> None:
        prior_writes = max(
            (
                self._write_finish.get(address, 0)
                for address in accesses.reads | accesses.writes
            ),
            default=0,
        )
        prior_reads = max(
            (self._read_finish.get(address, 0) for address in accesses.writes),
            default=0,
        )
        start = max(
            submitted_at,
            self._engine_start.get(timing.engine, 0),
            prior_writes,
            prior_reads,
        )
        finish = start + timing.latency_cycles
        self._engine_start[timing.engine] = start + timing.interval_cycles
        for address in accesses.reads:
            self._read_finish[address] = max(self._read_finish.get(address, 0), finish)
        for address in accesses.writes:
            self._write_finish[address] = finish
        self.cycles = max(self.cycles, finish)
