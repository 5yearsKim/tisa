"""Engine timing and state dependencies for command streams with unlimited queues."""

from collections.abc import Iterable, Iterator, Mapping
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


@dataclass(frozen=True)
class TimingModel:
    """Time individual opcodes or pairs of adjacent opcodes on a target."""

    operations: Mapping[str | OpcodePair, OpTiming]
    issue_interval_cycles: int = 1

    def __post_init__(self) -> None:
        _check_integer("issue_interval_cycles", self.issue_interval_cycles, 1)
        operations = dict(self.operations)
        for key, timing in operations.items():
            if not isinstance(key, str) and (
                not isinstance(key, tuple)
                or len(key) != 2
                or not all(isinstance(name, str) for name in key)
            ):
                raise TypeError("expected an opcode or a pair of opcodes")
            if not isinstance(timing, OpTiming):
                raise TypeError(f"{key!r} must be assigned an OpTiming")
        object.__setattr__(self, "operations", MappingProxyType(operations))

    def group(
        self, calls: Iterable[ExpandedCall]
    ) -> Iterator[tuple[tuple[ExpandedCall, ...], OpTiming]]:
        """Prefer a pair rule when both opcodes occur consecutively."""
        pending = iter(calls)
        call = next(pending, None)
        while call is not None:
            following = next(pending, None)
            if following is not None:
                timing = self.operations.get((call[0], following[0]))
                if timing is not None:
                    yield (call, following), timing
                    call = next(pending, None)
                    continue
            timing = self.operations.get(call[0])
            if timing is None:
                raise ValueError(f"{call[0]}: no operation in target timing model")
            yield (call,), timing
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
