"""Extensible operators and protected built-in arithmetic."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal, TypeAlias, get_args

from pytpg.runtime.errors import UnknownOperatorError

OperatorFunction: TypeAlias = Callable[[tuple[float, ...]], float]
OperandKind: TypeAlias = Literal["input", "register", "constant"]

OPERAND_KINDS: tuple[OperandKind, ...] = get_args(OperandKind)


@dataclass(frozen=True, slots=True)
class Operator:
    """A named fixed-arity operation callable by the program executor.

    Parameters
    ----------
    name
        Unique name within a registry.
    arity
        Number of operands an instruction supplies.
    function
        Computes the result from a tuple of operand values.
    operand_kinds
        Operand variants the operator accepts (default all).
    reads_destination
        Append the destination register's current value to the operand values
        passed to ``function``. It does not count towards ``arity``.
    """

    name: str
    arity: int
    function: OperatorFunction
    operand_kinds: tuple[OperandKind, ...] = OPERAND_KINDS
    reads_destination: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("operator name must be a non-empty string")
        if isinstance(self.arity, bool) or not isinstance(self.arity, int):
            raise ValueError("operator arity must be an integer")
        if self.arity < 1:
            raise ValueError("operator arity must be positive")
        if not callable(self.function):
            raise TypeError("operator function must be callable")
        if (
            not isinstance(self.operand_kinds, tuple)
            or not self.operand_kinds
            or any(kind not in OPERAND_KINDS for kind in self.operand_kinds)
        ):
            raise ValueError(
                f"operator operand_kinds must be a non-empty tuple from {OPERAND_KINDS}"
            )
        if not isinstance(self.reads_destination, bool):
            raise ValueError("operator reads_destination must be a boolean")


class OperatorRegistry:
    """An explicitly owned registry with no process-global mutable state."""

    __slots__ = ("_operators",)

    def __init__(self, operators: Iterable[Operator] = ()) -> None:
        self._operators: dict[str, Operator] = {}
        for operator in operators:
            self.register(operator)

    def register(self, operator: Operator) -> None:
        """Register an operator, rejecting ambiguous replacement."""

        if not isinstance(operator, Operator):
            raise TypeError("registry accepts Operator values")
        if operator.name in self._operators:
            msg = f"operator {operator.name!r} is already registered"
            raise ValueError(msg)
        self._operators[operator.name] = operator

    def resolve(self, name: str) -> Operator:
        """Resolve a name or raise a runtime-specific diagnostic."""

        try:
            return self._operators[name]
        except KeyError as error:
            msg = f"unknown operator {name!r}"
            raise UnknownOperatorError(msg) from error

    @property
    def names(self) -> tuple[str, ...]:
        """Return names in deterministic registration order."""

        return tuple(self._operators)


def _identity(values: tuple[float, ...]) -> float:
    return values[0]


def _add(values: tuple[float, ...]) -> float:
    return values[0] + values[1]


def _subtract(values: tuple[float, ...]) -> float:
    return values[0] - values[1]


def _multiply(values: tuple[float, ...]) -> float:
    return values[0] * values[1]


def _divide(values: tuple[float, ...]) -> float:
    return 0.0 if values[1] == 0.0 else values[0] / values[1]


def _sin(values: tuple[float, ...]) -> float:
    return math.sin(values[0])


def _cos(values: tuple[float, ...]) -> float:
    return math.cos(values[0])


def _log(values: tuple[float, ...]) -> float:
    return 0.0 if values[0] <= 0.0 else math.log(values[0])


def _minimum(values: tuple[float, ...]) -> float:
    return min(values[0], values[1])


def _maximum(values: tuple[float, ...]) -> float:
    return max(values[0], values[1])


def _set_constant(values: tuple[float, ...]) -> float:
    return values[0]


def _absolute(values: tuple[float, ...]) -> float:
    return abs(values[0])


def _reciprocal(values: tuple[float, ...]) -> float:
    return 0.0 if values[0] == 0.0 else 1.0 / values[0]


def _square(values: tuple[float, ...]) -> float:
    return values[0] * values[0]


def _cube(values: tuple[float, ...]) -> float:
    return values[0] * values[0] * values[0]


def _square_root(values: tuple[float, ...]) -> float:
    return 0.0 if values[0] < 0.0 else math.sqrt(values[0])


def _power(values: tuple[float, ...]) -> float:
    return math.pow(values[0], values[1])


def _exponential(values: tuple[float, ...]) -> float:
    return math.exp(values[0])


def _tan(values: tuple[float, ...]) -> float:
    return math.tan(values[0])


def _arcsin(values: tuple[float, ...]) -> float:
    return math.asin(values[0])


def _arccos(values: tuple[float, ...]) -> float:
    return math.acos(values[0])


def _arctan(values: tuple[float, ...]) -> float:
    return math.atan(values[0])


def _tanh(values: tuple[float, ...]) -> float:
    return math.tanh(values[0])


def _heaviside(values: tuple[float, ...]) -> float:
    return 1.0 if values[0] >= 0.0 else 0.0


def _conditional_negate(values: tuple[float, ...]) -> float:
    left, right, destination = values
    return -destination if left < right else destination


_BUILTIN_OPERATORS: dict[str, Operator] = {
    operator.name: operator
    for operator in (
        Operator("identity", 1, _identity),
        Operator("add", 2, _add),
        Operator("subtract", 2, _subtract),
        Operator("multiply", 2, _multiply),
        Operator("divide", 2, _divide),
        Operator("sin", 1, _sin),
        Operator("cos", 1, _cos),
        Operator("log", 1, _log),
        Operator("min", 2, _minimum),
        Operator("max", 2, _maximum),
        Operator("set_constant", 1, _set_constant, operand_kinds=("constant",)),
        Operator("abs", 1, _absolute),
        Operator("reciprocal", 1, _reciprocal),
        Operator("square", 1, _square),
        Operator("cube", 1, _cube),
        Operator("sqrt", 1, _square_root),
        Operator("pow", 2, _power),
        Operator("exp", 1, _exponential),
        Operator("tan", 1, _tan),
        Operator("arcsin", 1, _arcsin),
        Operator("arccos", 1, _arccos),
        Operator("arctan", 1, _arctan),
        Operator("tanh", 1, _tanh),
        Operator("heaviside", 1, _heaviside),
        Operator("conditional_negate", 2, _conditional_negate, reads_destination=True),
    )
}

BUILTIN_OPERATOR_NAMES: tuple[str, ...] = tuple(_BUILTIN_OPERATORS)
"""Every built-in operator name, in registration order."""

DEFAULT_OPERATOR_NAMES: tuple[str, ...] = BUILTIN_OPERATOR_NAMES[:10]
"""The operators that random construction and mutation use by default."""


def builtin_operator_registry(
    names: Iterable[str] = BUILTIN_OPERATOR_NAMES,
) -> OperatorRegistry:
    """Create a fresh registry containing the named built-in operators.

    Parameters
    ----------
    names
        Built-in operator names, in registration order (default all).
    """

    operators: list[Operator] = []
    for name in names:
        if name not in _BUILTIN_OPERATORS:
            raise UnknownOperatorError(f"unknown built-in operator {name!r}")
        operators.append(_BUILTIN_OPERATORS[name])
    return OperatorRegistry(operators)


def default_operator_registry() -> OperatorRegistry:
    """Create a fresh registry containing the deterministic reference set."""

    return builtin_operator_registry(DEFAULT_OPERATOR_NAMES)


__all__ = [
    "BUILTIN_OPERATOR_NAMES",
    "DEFAULT_OPERATOR_NAMES",
    "Operator",
    "OperatorFunction",
    "OperatorRegistry",
    "OperandKind",
    "builtin_operator_registry",
    "default_operator_registry",
]
