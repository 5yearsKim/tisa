"""Associate a state layout and instruction definitions with an ISA."""

from collections.abc import Callable, Mapping
from types import FunctionType
from typing import TypeVar, overload

from .contracts.compile import compile_contract
from .contracts.composition import matches_composed_contract
from .contracts.definition import ContractDefinition
from .exporter import CExporter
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
        self._contracts: dict[str, ContractDefinition] = {}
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

    def contract(self, function: FunctionType) -> ContractDefinition:
        name = validate_identifier(function.__name__)
        if name in self._contracts:
            raise ValueError(f"duplicate contract {name}")
        definition = compile_contract(self, name, function)
        self._contracts[name] = definition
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
        self, *, implements: ContractDefinition, tile_ir_only: bool = False
    ) -> Callable[[FunctionType], ScheduleDefinition]:
        if not isinstance(implements, ContractDefinition):
            raise ValueError("implements must be a TISA contract")
        if implements.isa is not None and (
            implements.isa is not self
            or self._contracts.get(implements.name) is not implements
        ):
            raise ValueError(
                "implements must be a portable contract or a contract registered on this ISA"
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

    def schedules(self, contract: ContractDefinition) -> tuple[ScheduleDefinition, ...]:
        """Return schedules for a contract and detect conflicting portable contracts."""
        if not isinstance(contract, ContractDefinition):
            raise TypeError("expected a TISA contract")
        candidates = []
        for schedule in self._schedules.values():
            schedule_contract = schedule.contract
            if schedule_contract is contract:
                candidates.append(schedule)
            elif (
                contract.isa is None
                and schedule_contract.isa is None
                and schedule_contract.name == contract.name
            ):
                if schedule_contract != contract:
                    raise ValueError(
                        f"conflicting definitions for contract {contract.name!r}"
                    )
                candidates.append(schedule)
            elif contract.isa is None and matches_composed_contract(
                schedule_contract, contract
            ):
                candidates.append(schedule)
        return tuple(candidates)
