"""Tests for program registers that persist between the decisions of an episode."""

from dataclasses import replace

import pytest

from pytpg.core import (
    Action,
    ActionID,
    AtomicAction,
    ConstantOperand,
    InputIndex,
    InputOperand,
    Instruction,
    Learner,
    LearnerID,
    Operand,
    OperatorName,
    Program,
    ProgramID,
    RegisterIndex,
    RegisterOperand,
    Team,
    TeamID,
    TeamReference,
    TPGGraph,
)
from pytpg.memory import (
    MemoryConfigurationError,
    MemorySnapshot,
    MemoryStateError,
    NullMemory,
    ObservationHistoryMemory,
    RegisterMemory,
    StatefulGraphRuntime,
)
from pytpg.runtime import GraphRuntime, RuntimeConfig, TraversalLimitExceededError


def instruction(operator: str, destination: int, *operands: Operand) -> Instruction:
    return Instruction(OperatorName(operator), RegisterIndex(destination), operands)


def observed(index: int) -> InputOperand:
    return InputOperand(InputIndex(index))


def register(index: int) -> RegisterOperand:
    return RegisterOperand(RegisterIndex(index))


def accumulator(
    program_id: int = 0, initial_registers: tuple[float, ...] = ()
) -> Program:
    """R[1] = R[1] + I[0]; R[0] = R[1] - I[1]"""

    return Program(
        ProgramID(program_id),
        (
            instruction("add", 1, register(1), observed(0)),
            instruction("subtract", 0, register(1), observed(1)),
        ),
        initial_registers,
    )


def constant(program_id: int, value: float) -> Program:
    return Program(
        ProgramID(program_id), (instruction("identity", 0, ConstantOperand(value)),)
    )


def graph(*teams: tuple[tuple[Program, Action], ...]) -> TPGGraph:
    """Build teams of (program, action) learners; team 0 is the root."""

    learner_id = 0
    built: list[Team] = []
    for team_id, members in enumerate(teams):
        learners: list[Learner] = []
        for program, action in members:
            learners.append(Learner(LearnerID(learner_id), program, action))
            learner_id += 1
        built.append(Team(TeamID(team_id), tuple(learners)))
    return TPGGraph(tuple(built), (TeamID(0),))


ACT_0 = AtomicAction(ActionID(0))
ACT_1 = AtomicAction(ActionID(1))
SINGLE = graph(((accumulator(), ACT_0),))


def runtime(input_size: int = 2) -> GraphRuntime:
    return GraphRuntime(RuntimeConfig(input_size, register_count=2))


def test_registers_persist_by_default() -> None:
    controller = StatefulGraphRuntime(runtime())
    assert controller.persistent_registers is True
    assert controller.observation_size == 2
    controller.reset_episode()

    first = controller.traverse(SINGLE, (1.0, 2.0))
    second = controller.traverse(SINGLE, (3.0, 5.0))

    assert first.traversal.steps[0].bid == -1.0
    assert first.memory_before.program_registers == ()
    assert first.memory_after.program_registers == ((0, (-1.0, 1.0)),)
    assert second.traversal.steps[0].bid == -1.0
    assert second.augmented_observation == (3.0, 5.0)
    assert second.memory_before == first.memory_after
    assert second.memory_after.program_registers == ((0, (-1.0, 4.0)),)


def test_external_memory_replaces_register_persistence() -> None:
    controller = StatefulGraphRuntime(runtime(4), ObservationHistoryMemory(2))
    assert controller.persistent_registers is False
    assert controller.observation_size == 2
    controller.reset_episode()

    controller.act(SINGLE, (1.0, 2.0))
    second = controller.traverse(SINGLE, (3.0, 5.0))

    assert second.augmented_observation == (3.0, 5.0, 1.0, 2.0)
    assert second.traversal.steps[0].bid == -2.0
    assert second.memory_after == MemorySnapshot((3.0, 5.0), 2)


def test_registers_and_external_memory_can_be_combined() -> None:
    controller = StatefulGraphRuntime(
        runtime(4), ObservationHistoryMemory(2), persistent_registers=True
    )
    controller.reset_episode()

    controller.act(SINGLE, (1.0, 2.0))
    second = controller.traverse(SINGLE, (3.0, 5.0))

    assert second.traversal.steps[0].bid == -1.0
    assert second.memory_after == MemorySnapshot((3.0, 5.0), 2, ((0, (-1.0, 4.0)),))


@pytest.mark.parametrize(
    "controller",
    [
        StatefulGraphRuntime(runtime(), NullMemory(), 2),
        StatefulGraphRuntime(runtime(), persistent_registers=False),
    ],
)
def test_register_persistence_can_be_disabled(controller: StatefulGraphRuntime) -> None:
    controller.reset_episode()
    controller.act(SINGLE, (1.0, 2.0))

    second = controller.traverse(SINGLE, (3.0, 5.0))

    assert second.traversal == runtime().traverse(SINGLE, (3.0, 5.0))
    assert second.memory_after.program_registers == ()


def test_every_episode_starts_from_the_initial_registers() -> None:
    model = graph(((accumulator(initial_registers=(9.0, 0.5)), ACT_0),))
    controller = StatefulGraphRuntime(runtime())

    for _ in range(2):
        assert controller.reset_episode().program_registers == ()
        bids = [
            controller.traverse(model, (1.0, 0.0)).traversal.steps[0].bid
            for _ in range(3)
        ]
        assert bids == [1.5, 2.5, 3.5]
        final = controller.end_episode()
        assert final.program_registers == ((0, (3.5, 3.5)),)


def test_only_executed_programs_change_their_registers() -> None:
    gate = Program(ProgramID(0), (instruction("identity", 0, observed(1)),))
    model = graph(
        ((gate, TeamReference(TeamID(1))), (constant(1, 0.0), ACT_0)),
        ((accumulator(2), ACT_1),),
    )
    controller = StatefulGraphRuntime(runtime())
    controller.reset_episode()

    actions = []
    totals = []
    for observation in ((1.0, 1.0), (1.0, -1.0), (1.0, 1.0)):
        result = controller.traverse(model, observation)
        actions.append(result.action_id)
        totals.append(dict(result.memory_after.program_registers)[2][1])

    assert actions == [1, 0, 1]
    assert totals == [1.0, 1.0, 2.0]


def test_a_program_shared_by_two_teams_has_one_register_file() -> None:
    shared = accumulator(0)
    model = graph(
        ((shared, ACT_0), (constant(1, 100.0), TeamReference(TeamID(1)))),
        ((shared, ACT_1),),
    )
    controller = StatefulGraphRuntime(runtime())
    controller.reset_episode()

    result = controller.traverse(model, (1.0, 0.0))

    assert dict(result.memory_after.program_registers)[0] == (2.0, 2.0)


def test_failed_decision_changes_no_registers() -> None:
    def fail_update(*args: object) -> tuple[float, ...]:
        raise RuntimeError("injected update failure")

    model = graph(
        ((constant(0, 1.0), TeamReference(TeamID(1))), (accumulator(1), ACT_0)),
        ((constant(2, 1.0), ACT_1),),
    )
    limited = GraphRuntime(RuntimeConfig(2, 2), max_steps=1)
    stopped = StatefulGraphRuntime(limited)
    failing = StatefulGraphRuntime(
        runtime(3), RegisterMemory(1, updater=fail_update), persistent_registers=True
    )

    for controller, error in (
        (stopped, TraversalLimitExceededError),
        (failing, RuntimeError),
    ):
        before = controller.reset_episode()
        with pytest.raises(error):
            controller.act(model, (0.0, 0.0))
        assert controller.snapshot() == before


def test_restored_episode_continues_with_the_same_registers() -> None:
    controller = StatefulGraphRuntime(runtime())
    controller.reset_episode()
    controller.act(SINGLE, (1.0, 2.0))
    snapshot = controller.snapshot()
    expected = controller.traverse(SINGLE, (3.0, 5.0))

    other = StatefulGraphRuntime(runtime())
    assert other.restore_episode(snapshot) == snapshot
    assert other.traverse(SINGLE, (3.0, 5.0)) == expected
    # changes after the snapshot do not reach it
    assert snapshot.program_registers == ((0, (-1.0, 1.0)),)


def test_incompatible_register_snapshot_is_rejected() -> None:
    controller = StatefulGraphRuntime(runtime())
    snapshot = replace(controller.reset_episode(), program_registers=((0, (1.0,)),))

    with pytest.raises(MemoryStateError, match="length 1"):
        controller.restore_episode(snapshot)
    with pytest.raises(MemoryStateError, match="does not keep"):
        StatefulGraphRuntime(runtime(), NullMemory()).restore_episode(snapshot)
    with pytest.raises(MemoryStateError, match="MemorySnapshot"):
        controller.restore_episode(None)  # type: ignore[arg-type]


def test_persistent_registers_must_be_a_bool() -> None:
    with pytest.raises(MemoryConfigurationError, match="persistent_registers"):
        StatefulGraphRuntime(
            runtime(),
            persistent_registers=1,  # type: ignore[arg-type]
        )


def test_graph_runtime_updates_a_supplied_register_mapping() -> None:
    registers: dict[int, tuple[float, ...]] = {}
    engine = runtime()

    engine.traverse(SINGLE, (1.0, 2.0), registers=registers)
    detailed = engine.traverse_detailed(SINGLE, (3.0, 5.0), registers=registers)

    assert detailed.team_decisions[0].winner_bid == -1.0
    assert registers == {0: (-1.0, 4.0)}
