"""Associate a state layout and instruction definitions with an ISA."""

from collections.abc import Callable, Mapping
from types import FunctionType
from typing import TypeVar, overload

from .exporter import CExporter
from .goals.compile import compile_goal
from .goals.composition import matches_composed_goal
from .goals.definition import GoalDefinition
from .hardwares import MacArray, Memory, TimingModel
from .hardwares.cost import Target
from .instructions import compile_instruction
from .instructions.definition import InstructionDefinition
from .schedules.compile import compile_schedule
from .schedules.definition import ScheduleDefinition
from .states.definition import StateFieldType
from .tile_ir.rules import Operations
from .tile_ir.types import Locations
from .utils import validate_identifier

InstructionFunction = TypeVar("InstructionFunction", bound=FunctionType)


class ISA:
    def __init__(
        self,
        name: str,
        *,
        state: type | None = None,
        c_exporter: CExporter | None = None,
    ) -> None:
        self.name = validate_identifier(name)
        if state is not None and not isinstance(state, type):
            raise TypeError("state must be a class decorated with @tisa.state")
        if state is not None and "__tisa_fields__" not in vars(state):
            raise TypeError("decorate the state class with @tisa.state")
        self.state = state
        self.c_exporter = c_exporter if c_exporter is not None else CExporter()
        self._instructions: dict[str, InstructionDefinition] = {}
        self._goals: dict[str, GoalDefinition] = {}
        self._schedules: dict[str, ScheduleDefinition] = {}
        self.locations = Locations(self)
        self.ops = Operations(self)

    @property
    def state_fields(self) -> Mapping[str, StateFieldType]:
        """Return the bank layouts declared on this ISA."""
        return self.state.__tisa_fields__ if self.state is not None else {}

    def map_hardware(
        self,
        chip: type,
        *,
        mapping: Mapping[str, Memory | MacArray],
        timing: TimingModel,
    ) -> Target:
        """Bind state banks and instructions to chip resources and timing."""
        return Target(self, chip, mapping, timing=timing)

    @overload
    def instruction(self, function: InstructionFunction) -> InstructionFunction: ...

    @overload
    def instruction(
        self, *, c: str
    ) -> Callable[[InstructionFunction], InstructionFunction]: ...

    def instruction(
        self, function: InstructionFunction | None = None, *, c: str | None = None
    ) -> InstructionFunction | Callable[[InstructionFunction], InstructionFunction]:
        """Register an instruction with an optional C template."""

        def register(function: InstructionFunction) -> InstructionFunction:
            name = validate_identifier(function.__name__)
            if name in self._instructions:
                raise ValueError(f"duplicate instruction {name}")
            self._instructions[name] = compile_instruction(self, name, function, c=c)
            return function

        return register if function is None else register(function)

    def goal(self, function: FunctionType) -> GoalDefinition:
        name = validate_identifier(function.__name__)
        if name in self._goals:
            raise ValueError(f"duplicate goal {name}")
        definition = compile_goal(self, name, function)
        self._goals[name] = definition
        return definition

    def tile_ir(
        self, *, pattern: str
    ) -> Callable[[InstructionFunction], InstructionFunction]:
        """Register a typed tile operation and its instruction expansion."""

        def register(function: InstructionFunction) -> InstructionFunction:
            self.ops._register(pattern, function)
            return function

        return register

    def schedule(
        self, *, implements: GoalDefinition, tile_ir_only: bool = False
    ) -> Callable[[FunctionType], ScheduleDefinition]:
        if not isinstance(implements, GoalDefinition):
            raise ValueError("implements must be a TISA goal")
        if implements.isa is not None and (
            implements.isa is not self
            or self._goals.get(implements.name) is not implements
        ):
            raise ValueError(
                "implements must be a portable goal or a goal registered on this ISA"
            )

        def register_schedule(function: FunctionType) -> ScheduleDefinition:
            name = validate_identifier(function.__name__)
            if name in self._schedules:
                raise ValueError(f"duplicate schedule {name}")
            definition = compile_schedule(
                self, name, implements, function, tile_ir_only=tile_ir_only
            )
            self._schedules[name] = definition
            return definition

        return register_schedule

    def schedules(self, goal: GoalDefinition) -> tuple[ScheduleDefinition, ...]:
        """Return schedules for a goal and detect conflicting portable contracts."""
        if not isinstance(goal, GoalDefinition):
            raise TypeError("expected a TISA goal")
        candidates = []
        for schedule in self._schedules.values():
            contract = schedule.goal
            if contract is goal:
                candidates.append(schedule)
            elif (
                goal.isa is None and contract.isa is None and contract.name == goal.name
            ):
                if contract != goal:
                    raise ValueError(f"conflicting definitions for goal {goal.name!r}")
                candidates.append(schedule)
            elif goal.isa is None and matches_composed_goal(contract, goal):
                candidates.append(schedule)
        return tuple(candidates)
