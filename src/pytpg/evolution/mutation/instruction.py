"""Focused instruction insertion, deletion, and modification operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

from pytpg.core import (
    ConstantOperand,
    InputIndex,
    InputOperand,
    Instruction,
    Learner,
    Operand,
    OperatorName,
    Program,
    RegisterIndex,
    RegisterOperand,
    TPGGraph,
)
from pytpg.evolution._ids import GraphIDAllocator
from pytpg.evolution.genome import GenomeFactory
from pytpg.evolution.mutation._utils import (
    choose_index,
    noop,
    replace_learner,
    validated_outcome,
)
from pytpg.evolution.mutation.base import MutationOutcome
from pytpg.evolution.rng import RandomGenerator
from pytpg.runtime import Operator


def _memberships(
    graph: TPGGraph,
    *,
    minimum_length: int | None = None,
    maximum_length: int | None = None,
) -> tuple[tuple[int, int], ...]:
    return tuple(
        (team_index, learner_index)
        for team_index, team in enumerate(graph.teams)
        for learner_index, learner in enumerate(team.learners)
        if (
            minimum_length is None or len(learner.program.instructions) > minimum_length
        )
        and (
            maximum_length is None or len(learner.program.instructions) < maximum_length
        )
    )


@dataclass(frozen=True, slots=True)
class InsertInstructionMutation:
    factory: GenomeFactory
    name: str = "instruction_insert"

    def mutate(self, graph: TPGGraph, rng: RandomGenerator) -> MutationOutcome:
        candidates = _memberships(
            graph,
            maximum_length=self.factory.config.max_program_length,
        )
        if not candidates:
            return noop(graph, self.name, "no program is below maximum length")
        team_index, learner_index = candidates[choose_index(rng, len(candidates))]
        source = graph.teams[team_index].learners[learner_index]
        instructions = list(source.program.instructions)
        position = int(rng.integers(len(instructions) + 1))
        instructions.insert(position, self.factory.random_instruction(rng))
        ids = GraphIDAllocator.from_graph(graph)
        learner = Learner(
            ids.learner_id(),
            Program(
                ids.program_id(),
                tuple(instructions),
                self.factory.mutate_initial_registers(
                    source.program.initial_registers, rng
                ),
            ),
            source.action,
        )
        candidate = replace_learner(graph, team_index, learner_index, learner)
        return validated_outcome(
            graph,
            candidate,
            self.factory,
            self.name,
            f"inserted instruction {position} in team {graph.teams[team_index].id}",
        )


@dataclass(frozen=True, slots=True)
class DeleteInstructionMutation:
    factory: GenomeFactory
    name: str = "instruction_delete"

    def mutate(self, graph: TPGGraph, rng: RandomGenerator) -> MutationOutcome:
        candidates = _memberships(
            graph,
            minimum_length=self.factory.config.min_program_length,
        )
        if not candidates:
            return noop(graph, self.name, "no program is above minimum length")
        team_index, learner_index = candidates[choose_index(rng, len(candidates))]
        source = graph.teams[team_index].learners[learner_index]
        instructions = list(source.program.instructions)
        position = choose_index(rng, len(instructions))
        del instructions[position]
        ids = GraphIDAllocator.from_graph(graph)
        learner = Learner(
            ids.learner_id(),
            Program(
                ids.program_id(),
                tuple(instructions),
                self.factory.mutate_initial_registers(
                    source.program.initial_registers, rng
                ),
            ),
            source.action,
        )
        candidate = replace_learner(graph, team_index, learner_index, learner)
        return validated_outcome(
            graph,
            candidate,
            self.factory,
            self.name,
            f"deleted instruction {position} in team {graph.teams[team_index].id}",
        )


def _other_index(rng: RandomGenerator, current: int, count: int) -> int:
    """Choose uniformly from ``range(count)`` excluding ``current``."""

    choice = choose_index(rng, count - 1)
    return choice + 1 if choice >= current else choice


_InstructionField: TypeAlias = (
    tuple[Literal["operator"], None]
    | tuple[Literal["destination"], None]
    | tuple[Literal["operand_source", "operand_value"], int]
)


@dataclass(frozen=True, slots=True)
class ModifyInstructionMutation:
    """Change exactly one field of one instruction to a different legal value.

    Mirrors the reference TPG point mutation (``instruction::Mutate`` with
    ``randomize=false``): the operator, the destination register, one operand's
    source kind, or one operand's index/constant changes while the rest of the
    instruction is kept. Changing the operator keeps the existing operands, so
    ``r0 = a + b`` can become ``r0 = a * b``. Operands are truncated or extended
    with fresh random operands when the new operator has a different arity, and
    operands of a kind that the new operator does not accept are redrawn.
    """

    factory: GenomeFactory
    name: str = "instruction_modify"

    def mutate(self, graph: TPGGraph, rng: RandomGenerator) -> MutationOutcome:
        candidates = _memberships(graph)
        team_index, learner_index = candidates[choose_index(rng, len(candidates))]
        source = graph.teams[team_index].learners[learner_index]
        instructions = list(source.program.instructions)
        position = choose_index(rng, len(instructions))
        original = instructions[position]
        fields = self._mutable_fields(original)
        if not fields:
            return noop(graph, self.name, f"instruction {position} has no alternative")
        field = fields[choose_index(rng, len(fields))]
        modified = self._modify_field(original, field, rng)
        label = field[0] if field[1] is None else f"{field[0]} {field[1]}"
        if modified == original:
            return noop(
                graph,
                self.name,
                f"redrawn {label} of instruction {position} equals its old value",
            )
        instructions[position] = modified
        ids = GraphIDAllocator.from_graph(graph)
        learner = Learner(
            ids.learner_id(),
            Program(
                ids.program_id(),
                tuple(instructions),
                self.factory.mutate_initial_registers(
                    source.program.initial_registers, rng
                ),
            ),
            source.action,
        )
        candidate = replace_learner(graph, team_index, learner_index, learner)
        return validated_outcome(
            graph,
            candidate,
            self.factory,
            self.name,
            f"modified {label} of instruction {position} "
            f"in team {graph.teams[team_index].id}",
        )

    def _mutable_fields(self, instruction: Instruction) -> list[_InstructionField]:
        config = self.factory.config
        fields: list[_InstructionField] = []
        if len(self.factory.operators.names) > 1:
            fields.append(("operator", None))
        if config.register_count > 1:
            fields.append(("destination", None))
        operator = self.factory.operators.resolve(instruction.operator)
        kind_count = len(self.factory.accepted_operand_kinds(operator))
        for index, operand in enumerate(instruction.operands):
            if kind_count > 1:
                fields.append(("operand_source", index))
            if (
                isinstance(operand, ConstantOperand)
                or (isinstance(operand, InputOperand) and config.input_size > 1)
                or (isinstance(operand, RegisterOperand) and config.register_count > 1)
            ):
                fields.append(("operand_value", index))
        return fields

    def _modify_field(
        self,
        instruction: Instruction,
        field: _InstructionField,
        rng: RandomGenerator,
    ) -> Instruction:
        kind, index = field
        if kind == "operator":
            names = self.factory.operators.names
            name = names[
                _other_index(rng, names.index(instruction.operator), len(names))
            ]
            operator = self.factory.operators.resolve(name)
            new_operands: list[Operand] = []
            for position in range(operator.arity):
                if (
                    position < len(instruction.operands)
                    and instruction.operands[position].kind in operator.operand_kinds
                ):
                    new_operands.append(instruction.operands[position])
                else:
                    new_operands.append(self.factory.random_operand(rng, operator))
            return Instruction(
                OperatorName(name), instruction.destination, tuple(new_operands)
            )
        if kind == "destination":
            destination = _other_index(
                rng, instruction.destination, self.factory.config.register_count
            )
            return Instruction(
                instruction.operator,
                RegisterIndex(destination),
                instruction.operands,
            )
        assert index is not None
        operands = list(instruction.operands)
        if kind == "operand_source":
            operator = self.factory.operators.resolve(instruction.operator)
            operands[index] = self._switch_source(operands[index], operator, rng)
        else:
            operands[index] = self._change_value(operands[index], rng)
        return Instruction(
            instruction.operator, instruction.destination, tuple(operands)
        )

    def _switch_source(
        self,
        operand: Operand,
        operator: Operator,
        rng: RandomGenerator,
    ) -> Operand:
        """Move an operand to another source kind, keeping its index if in range."""

        kinds = self.factory.accepted_operand_kinds(operator)
        target = kinds[_other_index(rng, kinds.index(operand.kind), len(kinds))]
        config = self.factory.config
        if not isinstance(operand, ConstantOperand):
            if target == "input" and operand.index < config.input_size:
                return InputOperand(InputIndex(operand.index))
            if target == "register" and operand.index < config.register_count:
                return RegisterOperand(RegisterIndex(operand.index))
        return self.factory.random_operand_of_kind(rng, target)

    def _change_value(self, operand: Operand, rng: RandomGenerator) -> Operand:
        """Keep an operand's source kind and choose a different index or constant."""

        config = self.factory.config
        if isinstance(operand, InputOperand):
            return InputOperand(
                InputIndex(_other_index(rng, operand.index, config.input_size))
            )
        if isinstance(operand, RegisterOperand):
            return RegisterOperand(
                RegisterIndex(_other_index(rng, operand.index, config.register_count))
            )
        return self.factory.random_operand_of_kind(rng, "constant")


__all__ = [
    "DeleteInstructionMutation",
    "InsertInstructionMutation",
    "ModifyInstructionMutation",
]
