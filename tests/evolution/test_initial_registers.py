"""Tests for evolved starting values of program registers."""

import json
import math

import pytest

from pytpg.config import TPGConfig
from pytpg.core import Program, ProgramID, TPGGraph
from pytpg.evolution import (
    DeleteInstructionMutation,
    EvolutionConfigurationError,
    GenomeConfig,
    GenomeFactory,
    GraphInitializer,
    InitializationConfig,
    InsertInstructionMutation,
    ModifyInstructionMutation,
    MutateLearnerAction,
    create_rng,
)
from pytpg.serialization import dumps_graph, graph_to_dict, loads_graph


def programs(graph: TPGGraph) -> dict[int, Program]:
    return {
        learner.program.id: learner.program
        for team in graph.teams
        for learner in team.learners
    }


def initializer(evolve: bool) -> GraphInitializer:
    genome = GenomeConfig(3, 4, 2, evolve_initial_registers=evolve)
    return GraphInitializer(InitializationConfig(genome))


def test_registers_start_at_zero_without_extra_random_draws_by_default() -> None:
    factory = initializer(False).factory
    rng = create_rng(1)

    assert factory.random_initial_registers(rng) == ()
    assert factory.mutate_initial_registers((0.5, -0.25), rng) == (0.5, -0.25)
    assert rng.random() == create_rng(1).random()
    graph = initializer(False).initialize(rng)
    assert all(program.initial_registers == () for program in programs(graph).values())


def test_new_programs_get_bounded_initial_registers() -> None:
    graph = initializer(True).initialize(create_rng(1))

    for program in programs(graph).values():
        assert len(program.initial_registers) == 4
        assert all(-1.0 <= value < 1.0 for value in program.initial_registers)
        assert len(set(program.initial_registers)) == 4


@pytest.mark.parametrize(
    "mutation_type",
    [InsertInstructionMutation, DeleteInstructionMutation, ModifyInstructionMutation],
)
def test_instruction_mutation_also_changes_initial_registers(
    mutation_type: type,
) -> None:
    source = initializer(True)
    graph = source.initialize(create_rng(2))

    outcome = mutation_type(source.factory).mutate(graph, create_rng(3))

    old = programs(graph)
    changed = [p for i, p in programs(outcome.graph).items() if i not in old]
    assert outcome.applied
    assert len(changed) == 1
    unchanged = {program.initial_registers for program in old.values()}
    assert changed[0].initial_registers not in unchanged


def test_action_mutation_keeps_initial_registers() -> None:
    source = initializer(True)
    graph = source.initialize(create_rng(2))

    outcome = MutateLearnerAction(source.factory).mutate(graph, create_rng(3))

    assert outcome.applied
    assert programs(outcome.graph) == programs(graph)


def test_mutation_scales_and_sometimes_negates_values() -> None:
    factory = initializer(True).factory
    rng = create_rng(4)

    ratios = [factory.mutate_initial_registers((1.0,), rng)[0] for _ in range(4000)]

    assert all(0.5 <= abs(ratio) < 2.0 for ratio in ratios)
    assert 0.08 < sum(ratio < 0.0 for ratio in ratios) / len(ratios) < 0.12
    huge = factory.mutate_initial_registers((1.7e308,) * 50, rng)
    assert all(math.isfinite(value) for value in huge)


def test_initial_registers_survive_graph_json() -> None:
    evolved = initializer(True).initialize(create_rng(5))
    default = initializer(False).initialize(create_rng(5))

    assert loads_graph(dumps_graph(evolved)) == evolved
    assert "initial_registers" not in json.dumps(graph_to_dict(default))


def test_config_records_evolved_initial_registers() -> None:
    evolved = TPGConfig(initializer(True).config)
    default = TPGConfig(initializer(False).config)

    restored = TPGConfig.from_dict(json.loads(json.dumps(evolved.to_dict())))

    assert restored == evolved
    assert evolved.digest != default.digest
    assert "evolve_initial_registers" not in json.dumps(default.to_dict())
    assert TPGConfig.from_dict(default.to_dict()) == default


def test_evolve_initial_registers_must_be_a_bool() -> None:
    with pytest.raises(EvolutionConfigurationError, match="evolve_initial_registers"):
        GenomeConfig(3, 4, 2, evolve_initial_registers=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("values", [[0.0], (math.nan,), (True,), ("1",)])
def test_program_rejects_invalid_initial_registers(values: object) -> None:
    source = GenomeFactory(GenomeConfig(1, 1, 1)).random_program(
        ProgramID(0), 1, create_rng(0)
    )

    with pytest.raises((TypeError, ValueError), match="initial_registers"):
        Program(source.id, source.instructions, values)  # type: ignore[arg-type]
