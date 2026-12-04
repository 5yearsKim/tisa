"""Associate a state layout and instruction definitions with an ISA."""

from .cost import Target
from .goals.capture import compile_goal
from .goals.definition import GoalDefinition
from .instructions import compile_instruction
from .schedules.capture import compile_schedule
from .state_layout import get_state_fields
from .syntax import validate_identifier


class ISA:
    def __init__(self, name, *, state=None):
        self.name = validate_identifier(name)
        if isinstance(state, type):
            get_state_fields(state)
        elif state is not None:
            raise TypeError("state must be a class decorated with @tisa.state")
        self.state = state
        self._instructions = {}
        self._goals = {}
        self._schedules = {}

    def map_hardware(self, chip, *, mapping):
        """Bind state banks and instructions to the chip's resources."""
        return Target(self, chip, mapping)

    def instruction(self, function):
        name = validate_identifier(function.__name__)
        if name in self._instructions:
            raise ValueError(f"duplicate instruction {name}")
        self._instructions[name] = compile_instruction(self, name, function)
        return function

    def goal(self, function):
        name = validate_identifier(function.__name__)
        if name in self._goals:
            raise ValueError(f"duplicate goal {name}")
        definition = compile_goal(self, name, function)
        self._goals[name] = definition
        return definition

    def schedule(self, *, implements):
        if not isinstance(implements, GoalDefinition) or implements.isa is not self:
            raise ValueError("implements must be a goal registered on this ISA")
        if self._goals.get(implements.name) is not implements:
            raise ValueError("implements must be a goal registered on this ISA")

        def register_schedule(function):
            name = validate_identifier(function.__name__)
            if name in self._schedules:
                raise ValueError(f"duplicate schedule {name}")
            definition = compile_schedule(self, name, implements, function)
            self._schedules[name] = definition
            return definition

        return register_schedule
