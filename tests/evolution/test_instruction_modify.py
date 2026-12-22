"""Single-field semantics of the instruction modification mutation."""

from collections import deque

import pytest

from pytpg.core import (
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
    TPGGraph,
)
from pytpg.evolution import (
    GenomeConfig,
    GenomeFactory,
    ModifyInstructionMutation,
    create_rng,
)
from pytpg.runtime import Operator, OperatorRegistry

# Default registry order: identity, add, subtract, multiply, divide, sin, cos,
# log, min, max. Operand kinds with inputs: input, register, constant.
FACTORY = GenomeFactory(GenomeConfig(input_size=3, register_count=4, n_actions=2))


class ScriptedRNG:
    """Replay exact integer and uniform draws, failing on any extra draw."""

    def __init__(self, integers: list[int], uniforms: tuple[float, ...] = ()) -> None:
        self._integers = deque(integers)
        self._uniforms = deque(uniforms)

    def integers(self, high: int) -> int:
        value = self._integers.popleft()
        assert 0 <= value < high
        return value

    def uniform(self, low: float, high: float) -> float:
        value = self._uniforms.popleft()
        assert low <= value < high
        return value

    def choice(self, values: int, *, size: int, replace: bool) -> tuple[int, ...]:
        raise AssertionError("choice is not used by instruction modification")

    def random(self) -> float:
        raise AssertionError("random is not used by instruction modification")

    def exhausted(self) -> bool:
        return not self._integers and not self._uniforms


def r(index: int) -> RegisterOperand:
    return RegisterOperand(RegisterIndex(index))


def x(index: int) -> InputOperand:
    return InputOperand(InputIndex(index))


def c(value: float) -> ConstantOperand:
    return ConstantOperand(value)


def op(name: str, destination: int, *operands: Operand) -> Instruction:
    return Instruction(OperatorName(name), RegisterIndex(destination), operands)


def graph_of(*instructions: Instruction) -> TPGGraph:
    learner = Learner(
        LearnerID(0),
        Program(ProgramID(0), instructions),
        AtomicAction(ActionID(0)),
    )
    return TPGGraph((Team(TeamID(0), (learner,)),), (TeamID(0),))


def modified(
    source: Instruction,
    draws: list[int],
    uniforms: tuple[float, ...] = (),
    factory: GenomeFactory = FACTORY,
) -> Instruction:
    """Run the mutation on a one-instruction graph with scripted draws.

    The first two integer draws select the only membership and instruction.
    """

    rng = ScriptedRNG([0, 0, *draws], uniforms)
    outcome = ModifyInstructionMutation(factory).mutate(graph_of(source), rng)
    assert outcome.applied
    assert rng.exhausted()
    return outcome.graph.teams[0].learners[0].program.instructions[0]


# Fields of add(x0, r2): operator, destination, source 0, value 0, source 1,
# value 1.
ADD = op("add", 1, x(0), r(2))


def test_operator_change_keeps_destination_and_operands() -> None:
    # alternatives to "add" (index 1) skip it: draw 2 -> index 3 "multiply"
    assert modified(ADD, [0, 2]) == op("multiply", 1, x(0), r(2))


def test_operator_change_to_smaller_arity_truncates_operands() -> None:
    # draw 4 -> index 5 "sin"
    assert modified(ADD, [0, 4]) == op("sin", 1, x(0))


def test_operator_change_to_larger_arity_appends_random_operands() -> None:
    # identity -> add, then one new operand: kind register, index 2
    source = op("identity", 0, r(3))
    assert modified(source, [0, 0, 1, 2]) == op("add", 0, r(3), r(2))


def test_destination_change_keeps_everything_else() -> None:
    # alternatives to register 1: draw 1 -> register 2
    assert modified(ADD, [1, 1]) == op("add", 2, x(0), r(2))


def test_operand_source_switch_keeps_in_range_index() -> None:
    # input -> register keeps index 0; register -> input keeps index 2
    assert modified(ADD, [2, 0]) == op("add", 1, r(0), r(2))
    assert modified(ADD, [4, 0]) == op("add", 1, x(0), x(2))


def test_operand_source_switch_redraws_out_of_range_index() -> None:
    # register 3 has no matching input (input_size 3): redraw input index 1
    source = op("identity", 0, r(3))
    assert modified(source, [2, 0, 1]) == op("identity", 0, x(1))


def test_operand_source_switch_to_constant_draws_constant() -> None:
    assert modified(ADD, [4, 1], (0.5,)) == op("add", 1, x(0), c(0.5))


def test_operand_value_change_keeps_source_kind() -> None:
    # alternatives to input 0: draw 0 -> input 1
    assert modified(ADD, [3, 0]) == op("add", 1, x(1), r(2))
    # alternatives to register 2: draw 2 -> register 3
    assert modified(ADD, [5, 2]) == op("add", 1, x(0), r(3))


def test_constant_only_operator_never_gets_another_operand_kind() -> None:
    config = GenomeConfig(
        3, register_count=4, n_actions=2, operators=("add", "set_constant")
    )
    factory = GenomeFactory(config)
    # add -> set_constant redraws input 0 as a constant (its only kind: draw 0)
    changed = modified(ADD, [0, 0, 0], (0.5,), factory)
    assert changed == op("set_constant", 1, c(0.5))
    # set_constant -> add keeps the constant and appends register 2
    assert modified(changed, [0, 0, 1, 2], (), factory) == op("add", 1, c(0.5), r(2))
    # fields: operator, destination, value 0; there is no source field
    assert modified(changed, [2], (0.75,), factory) == op("set_constant", 1, c(0.75))


def test_instruction_without_any_alternative_is_an_explicit_noop() -> None:
    read_input = Operator("read_input", 1, lambda v: v[0], operand_kinds=("input",))
    factory = GenomeFactory(GenomeConfig(1, 1, 2), OperatorRegistry((read_input,)))
    graph = graph_of(op("read_input", 0, x(0)))

    outcome = ModifyInstructionMutation(factory).mutate(graph, ScriptedRNG([0, 0]))

    assert not outcome.applied
    assert outcome.graph is graph


def test_constant_value_change_redraws_constant() -> None:
    source = op("identity", 0, c(0.25))
    assert modified(source, [3], (0.75,)) == op("identity", 0, c(0.75))


def test_constant_redraw_equal_to_old_value_is_explicit_no_op() -> None:
    source = graph_of(op("identity", 0, c(0.25)))
    rng = ScriptedRNG([0, 0, 3], (0.25,))

    outcome = ModifyInstructionMutation(FACTORY).mutate(source, rng)

    assert not outcome.applied
    assert outcome.graph is source


def test_fields_without_alternatives_are_never_chosen() -> None:
    # One operator, one register, no inputs: only the operand source can move.
    registry = OperatorRegistry((Operator("identity", 1, lambda values: values[0]),))
    factory = GenomeFactory(GenomeConfig(0, 1, 1), registry)
    source = graph_of(op("identity", 0, r(0)))
    rng = ScriptedRNG([0, 0, 0, 0], (0.5,))

    outcome = ModifyInstructionMutation(factory).mutate(source, rng)

    instruction = outcome.graph.teams[0].learners[0].program.instructions[0]
    assert instruction == op("identity", 0, c(0.5))
    assert rng.exhausted()


def _single_field_changed(before: Instruction, after: Instruction) -> bool:
    if before.operator != after.operator:
        shared = min(len(before.operands), len(after.operands))
        return (
            before.destination == after.destination
            and before.operands[:shared] == after.operands[:shared]
        )
    if before.destination != after.destination:
        return before.operands == after.operands
    changed = [
        index
        for index, (old, new) in enumerate(
            zip(before.operands, after.operands, strict=True)
        )
        if old != new
    ]
    return len(changed) == 1


@pytest.mark.parametrize("seed", range(200))
def test_random_modification_changes_exactly_one_field(seed: int) -> None:
    rng = create_rng(seed)
    program = FACTORY.random_program(ProgramID(0), 6, rng)
    source = graph_of(*program.instructions)

    outcome = ModifyInstructionMutation(FACTORY).mutate(source, rng)

    assert outcome.applied
    before = source.teams[0].learners[0].program.instructions
    after = outcome.graph.teams[0].learners[0].program.instructions
    differing = [
        index
        for index, pair in enumerate(zip(before, after, strict=True))
        if pair[0] != pair[1]
    ]
    assert len(differing) == 1
    assert _single_field_changed(before[differing[0]], after[differing[0]])
