"""Random construction of valid instructions, programs, and atomic learners."""

from __future__ import annotations

import math
from dataclasses import dataclass

from pytpg.core import (
    ActionID,
    AtomicAction,
    ConstantOperand,
    InputIndex,
    InputOperand,
    Instruction,
    Learner,
    LearnerID,
    OperatorName,
    Program,
    ProgramID,
    RegisterIndex,
    RegisterOperand,
)
from pytpg.evolution.errors import EvolutionConfigurationError
from pytpg.evolution.rng import RandomGenerator
from pytpg.runtime import (
    BUILTIN_OPERATOR_NAMES,
    DEFAULT_OPERATOR_NAMES,
    Operator,
    OperatorRegistry,
    RuntimeConfig,
    builtin_operator_registry,
)
from pytpg.runtime.operators import OperandKind


@dataclass(frozen=True, slots=True)
class GenomeConfig:
    """Shape and bounded random-construction policy for graph genomes.

    Parameters
    ----------
    input_size
        Number of observation values.
    register_count
        Number of registers per program.
    n_actions
        Number of atomic actions.
    min_program_length
        Fewest instructions per program.
    max_program_length
        Most instructions per program.
    constant_min
        Lower bound of random constants.
    constant_max
        Upper bound of random constants (exclusive).
    operators
        Names of the built-in operators used in new and mutated instructions. The
        order matters for reproducibility.
    evolve_initial_registers
        Give every program its own random starting values for its registers and
        mutate them together with its instructions. By default, registers start at
        zero.
    """

    input_size: int
    register_count: int
    n_actions: int
    min_program_length: int = 1
    max_program_length: int = 16
    constant_min: float = -1.0
    constant_max: float = 1.0
    operators: tuple[str, ...] = DEFAULT_OPERATOR_NAMES
    evolve_initial_registers: bool = False

    def __post_init__(self) -> None:
        RuntimeConfig(self.input_size, self.register_count)
        if (
            isinstance(self.n_actions, bool)
            or not isinstance(self.n_actions, int)
            or self.n_actions < 1
        ):
            msg = f"n_actions must be a positive integer, got {self.n_actions!r}"
            raise EvolutionConfigurationError(msg)
        if (
            isinstance(self.min_program_length, bool)
            or not isinstance(self.min_program_length, int)
            or self.min_program_length < 1
        ):
            raise EvolutionConfigurationError(
                "min_program_length must be a positive integer"
            )
        if (
            isinstance(self.max_program_length, bool)
            or not isinstance(self.max_program_length, int)
            or self.max_program_length < self.min_program_length
        ):
            raise EvolutionConfigurationError(
                "max_program_length must be at least min_program_length"
            )
        constants = (self.constant_min, self.constant_max)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in constants
        ):
            raise EvolutionConfigurationError(
                "constant bounds must be finite real numbers"
            )
        if self.constant_min >= self.constant_max:
            raise EvolutionConfigurationError(
                "constant_min must be strictly less than constant_max"
            )
        if not isinstance(self.operators, tuple) or not self.operators:
            raise EvolutionConfigurationError("operators must be a non-empty tuple")
        unknown = [
            name for name in self.operators if name not in BUILTIN_OPERATOR_NAMES
        ]
        if unknown:
            raise EvolutionConfigurationError(f"unknown built-in operators {unknown}")
        if len(set(self.operators)) != len(self.operators):
            raise EvolutionConfigurationError("operators must not contain duplicates")
        if not isinstance(self.evolve_initial_registers, bool):
            raise EvolutionConfigurationError("evolve_initial_registers must be a bool")


class GenomeFactory:
    """Construct random valid genome values using only a supplied RNG.

    Parameters
    ----------
    config
        Genome shape and random-construction policy.
    operators
        Custom registry that replaces the built-in operators named in ``config``.
    """

    __slots__ = ("config", "operators")

    def __init__(
        self,
        config: GenomeConfig,
        operators: OperatorRegistry | None = None,
    ) -> None:
        self.config = config
        self.operators = operators or builtin_operator_registry(config.operators)
        if not self.operators.names:
            raise EvolutionConfigurationError("operator registry cannot be empty")
        for name in self.operators.names:
            if not self.accepted_operand_kinds(self.operators.resolve(name)):
                raise EvolutionConfigurationError(
                    f"operator {name!r} accepts no operand available to this genome"
                )

    @property
    def runtime_config(self) -> RuntimeConfig:
        return RuntimeConfig(self.config.input_size, self.config.register_count)

    def random_instruction(
        self,
        rng: RandomGenerator,
        *,
        destination: RegisterIndex | None = None,
    ) -> Instruction:
        """Construct one registry-valid, in-bounds instruction."""

        name = self.operators.names[int(rng.integers(len(self.operators.names)))]
        operator = self.operators.resolve(name)
        destination_index = (
            RegisterIndex(int(rng.integers(self.config.register_count)))
            if destination is None
            else destination
        )
        return Instruction(
            OperatorName(name),
            destination_index,
            tuple(self.random_operand(rng, operator) for _ in range(operator.arity)),
        )

    def random_operand(
        self,
        rng: RandomGenerator,
        operator: Operator | None = None,
    ) -> InputOperand | RegisterOperand | ConstantOperand:
        """Choose uniformly from addressable operand variants.

        Parameters
        ----------
        rng
            Source of random draws.
        operator
            Restrict the choice to variants this operator accepts.
        """

        if operator is None:
            kinds = self.operand_kinds
        else:
            kinds = self.accepted_operand_kinds(operator)
        return self.random_operand_of_kind(rng, kinds[int(rng.integers(len(kinds)))])

    @property
    def operand_kinds(self) -> tuple[OperandKind, ...]:
        """Return the operand variants addressable under this genome shape."""

        if self.config.input_size == 0:
            return ("register", "constant")
        return ("input", "register", "constant")

    def accepted_operand_kinds(self, operator: Operator) -> tuple[OperandKind, ...]:
        """Return the addressable operand variants that an operator accepts.

        Parameters
        ----------
        operator
            The operator that would receive the operand.
        """

        return tuple(
            kind for kind in self.operand_kinds if kind in operator.operand_kinds
        )

    def random_operand_of_kind(
        self,
        rng: RandomGenerator,
        kind: OperandKind,
    ) -> InputOperand | RegisterOperand | ConstantOperand:
        """Construct one in-bounds operand of the requested variant."""

        if kind == "input":
            if self.config.input_size == 0:
                raise EvolutionConfigurationError(
                    "input operands are unavailable when input_size is 0"
                )
            return InputOperand(InputIndex(int(rng.integers(self.config.input_size))))
        if kind == "register":
            return RegisterOperand(
                RegisterIndex(int(rng.integers(self.config.register_count)))
            )
        return ConstantOperand(
            float(rng.uniform(self.config.constant_min, self.config.constant_max))
        )

    def random_program(
        self,
        program_id: ProgramID,
        length: int,
        rng: RandomGenerator,
    ) -> Program:
        """Construct a program whose final instruction writes bid register 0."""

        if (
            not self.config.min_program_length
            <= length
            <= self.config.max_program_length
        ):
            msg = (
                f"program length {length} is outside "
                f"[{self.config.min_program_length}, {self.config.max_program_length}]"
            )
            raise EvolutionConfigurationError(msg)
        instructions = [self.random_instruction(rng) for _ in range(length - 1)]
        instructions.append(self.random_instruction(rng, destination=RegisterIndex(0)))
        return Program(
            program_id, tuple(instructions), self.random_initial_registers(rng)
        )

    def random_initial_registers(self, rng: RandomGenerator) -> tuple[float, ...]:
        """Draw one starting value per register, if the genome evolves them.

        Parameters
        ----------
        rng
            Source of random draws; unused if registers start at zero.
        """

        if not self.config.evolve_initial_registers:
            return ()
        return tuple(
            float(rng.uniform(self.config.constant_min, self.config.constant_max))
            for _ in range(self.config.register_count)
        )

    def mutate_initial_registers(
        self,
        values: tuple[float, ...],
        rng: RandomGenerator,
    ) -> tuple[float, ...]:
        """Perturb every starting value, if the genome evolves them.

        Each value is multiplied by a factor drawn uniformly from [0.5, 2) and
        changes sign with probability 0.1, the rule of AutoML-Zero (Real et al.,
        2020). A product that overflows keeps the old value.

        Parameters
        ----------
        values
            Starting values of the parent program.
        rng
            Source of random draws; unused if registers start at zero.
        """

        if not self.config.evolve_initial_registers:
            return values
        mutated: list[float] = []
        for value in values:
            candidate = value * float(rng.uniform(0.5, 2.0))
            if float(rng.random()) < 0.1:
                candidate = -candidate
            mutated.append(candidate if math.isfinite(candidate) else value)
        return tuple(mutated)

    def random_atomic_learner(
        self,
        learner_id: LearnerID,
        program_id: ProgramID,
        program_length: int,
        rng: RandomGenerator,
    ) -> Learner:
        """Construct one learner with a valid random atomic action."""

        action_id = ActionID(int(rng.integers(self.config.n_actions)))
        return Learner(
            learner_id,
            self.random_program(program_id, program_length, rng),
            AtomicAction(action_id),
        )


__all__ = ["GenomeConfig", "GenomeFactory", "OperandKind"]
