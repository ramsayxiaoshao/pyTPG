"""Immutable program representation."""

import math
from dataclasses import dataclass

from pytpg.core._validation import require_non_negative_integer
from pytpg.core.identifiers import ProgramID
from pytpg.core.instruction import Instruction


@dataclass(frozen=True, slots=True)
class Program:
    """A stable ID and non-empty ordered sequence of instructions.

    Parameters
    ----------
    id
        Graph-local program ID.
    instructions
        Instructions in execution order.
    initial_registers
        Values that registers ``0, 1, ...`` start from. Registers beyond the tuple
        start at zero.
    """

    id: ProgramID
    instructions: tuple[Instruction, ...]
    initial_registers: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        require_non_negative_integer(self.id, "program ID")
        if not isinstance(self.instructions, tuple):
            raise TypeError("program instructions must be a tuple")
        if not self.instructions:
            raise ValueError("program must contain at least one instruction")
        if not all(isinstance(item, Instruction) for item in self.instructions):
            raise TypeError("program instructions contain an unsupported value")
        if not isinstance(self.initial_registers, tuple):
            raise TypeError("program initial_registers must be a tuple")
        for value in self.initial_registers:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError("program initial_registers must be real numbers")
            if not math.isfinite(value):
                raise ValueError("program initial_registers must be finite")
        object.__setattr__(
            self,
            "initial_registers",
            tuple(float(value) for value in self.initial_registers),
        )


__all__ = ["Program"]
