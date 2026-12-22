"""Unit tests for the extensible operator registry."""

import math

import pytest

from pytpg.core import (
    ConstantOperand,
    InputIndex,
    InputOperand,
    Instruction,
    OperatorName,
    Program,
    ProgramID,
    RegisterIndex,
)
from pytpg.runtime import (
    BUILTIN_OPERATOR_NAMES,
    InvalidInstructionError,
    Operator,
    OperatorRegistry,
    ProgramExecutor,
    RuntimeConfig,
    UnknownOperatorError,
    builtin_operator_registry,
    default_operator_registry,
)


def test_default_registry_has_stable_documented_order() -> None:
    registry = default_operator_registry()

    assert registry.names == (
        "identity",
        "add",
        "subtract",
        "multiply",
        "divide",
        "sin",
        "cos",
        "log",
        "min",
        "max",
    )


@pytest.mark.parametrize(
    ("name", "values", "expected"),
    [
        ("identity", (2.5,), 2.5),
        ("add", (5.0, 2.0), 7.0),
        ("subtract", (5.0, 2.0), 3.0),
        ("multiply", (5.0, 2.0), 10.0),
        ("divide", (5.0, 2.0), 2.5),
        ("sin", (0.0,), 0.0),
        ("cos", (0.0,), 1.0),
        ("log", (math.e,), 1.0),
        ("min", (5.0, 2.0), 2.0),
        ("max", (5.0, 2.0), 5.0),
    ],
)
def test_default_operator_results(
    name: str,
    values: tuple[float, ...],
    expected: float,
) -> None:
    operator = default_operator_registry().resolve(OperatorName(name))

    assert math.isclose(operator.function(values), expected)


def run_builtin(name: str, *values: float) -> float:
    """Execute ``r0 = 2`` and then ``r0 = name(values)`` with the default executor."""

    program = Program(
        ProgramID(0),
        (
            Instruction(
                OperatorName("set_constant"),
                RegisterIndex(0),
                (ConstantOperand(2.0),),
            ),
            Instruction(
                OperatorName(name),
                RegisterIndex(0),
                tuple(ConstantOperand(value) for value in values),
            ),
        ),
    )
    return ProgramExecutor(RuntimeConfig(0, 1)).execute(program, ()).output


@pytest.mark.parametrize(
    ("name", "values", "expected"),
    [
        ("set_constant", (-0.5,), -0.5),
        ("abs", (-3.0,), 3.0),
        ("reciprocal", (4.0,), 0.25),
        ("square", (-3.0,), 9.0),
        ("cube", (-3.0,), -27.0),
        ("sqrt", (9.0,), 3.0),
        ("pow", (2.0, -1.0), 0.5),
        ("exp", (1.0,), math.e),
        ("tan", (math.pi / 4,), 1.0),
        ("arcsin", (1.0,), math.pi / 2),
        ("arccos", (-1.0,), math.pi),
        ("arctan", (1.0,), math.pi / 4),
        ("tanh", (0.5,), math.tanh(0.5)),
        ("heaviside", (0.0,), 1.0),
        ("heaviside", (-0.1,), 0.0),
        # register 0 holds 2 before the instruction
        ("conditional_negate", (1.0, 3.0), -2.0),
        ("conditional_negate", (3.0, 1.0), 2.0),
        ("conditional_negate", (1.0, 1.0), 2.0),
    ],
)
def test_optional_builtin_results(
    name: str,
    values: tuple[float, ...],
    expected: float,
) -> None:
    assert math.isclose(run_builtin(name, *values), expected)


@pytest.mark.parametrize(
    ("name", "values"),
    [
        ("reciprocal", (0.0,)),
        ("sqrt", (-1.0,)),
        ("pow", (-2.0, 0.5)),
        ("pow", (0.0, -1.0)),
        ("pow", (1e200, 2.0)),
        ("square", (1e200,)),
        ("cube", (1e200,)),
        ("exp", (1000.0,)),
        ("arcsin", (1.5,)),
        ("arccos", (-1.5,)),
    ],
)
def test_undefined_or_overflowing_results_are_zero(
    name: str,
    values: tuple[float, ...],
) -> None:
    assert run_builtin(name, *values) == 0.0


def test_builtin_registry_keeps_requested_order() -> None:
    assert builtin_operator_registry().names == BUILTIN_OPERATOR_NAMES
    assert builtin_operator_registry(("exp", "add")).names == ("exp", "add")
    with pytest.raises(UnknownOperatorError, match="built-in"):
        builtin_operator_registry(("missing",))


def test_operand_of_unaccepted_kind_is_invalid() -> None:
    instruction = Instruction(
        OperatorName("set_constant"),
        RegisterIndex(0),
        (InputOperand(InputIndex(0)),),
    )

    with pytest.raises(InvalidInstructionError, match="does not accept input"):
        ProgramExecutor(RuntimeConfig(1, 1)).validate_instruction(instruction)


@pytest.mark.parametrize(
    "options",
    [{"operand_kinds": ()}, {"operand_kinds": ("memory",)}, {"reads_destination": 1}],
)
def test_invalid_operator_options_are_rejected(options: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="operator"):
        Operator(
            "custom",
            1,
            lambda values: values[0],
            **options,  # type: ignore[arg-type]
        )


def test_protected_division_by_zero_returns_zero() -> None:
    operator = default_operator_registry().resolve(OperatorName("divide"))

    assert operator.function((9.0, 0.0)) == 0.0


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_protected_log_of_non_positive_value_returns_zero(value: float) -> None:
    operator = default_operator_registry().resolve(OperatorName("log"))

    assert operator.function((value,)) == 0.0


def test_registry_accepts_custom_operator_without_executor_changes() -> None:
    square = Operator(OperatorName("square"), 1, lambda values: values[0] ** 2)
    registry = OperatorRegistry((square,))

    assert registry.resolve(OperatorName("square")).function((3.0,)) == 9.0


def test_registry_rejects_duplicate_names() -> None:
    registry = OperatorRegistry()
    identity = Operator(OperatorName("identity"), 1, lambda values: values[0])
    registry.register(identity)

    with pytest.raises(ValueError, match="already registered"):
        registry.register(identity)


def test_default_registries_do_not_share_mutable_state() -> None:
    first = default_operator_registry()
    second = default_operator_registry()
    first.register(Operator(OperatorName("square"), 1, lambda values: values[0] ** 2))

    with pytest.raises(UnknownOperatorError):
        second.resolve(OperatorName("square"))


def test_unknown_operator_has_specific_diagnostic() -> None:
    with pytest.raises(UnknownOperatorError, match="unknown operator"):
        OperatorRegistry().resolve(OperatorName("missing"))
