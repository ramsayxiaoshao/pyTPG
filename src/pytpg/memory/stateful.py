"""Episode-scoped program registers and memory around the graph runtime."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from pytpg.core import TPGGraph
from pytpg.memory._validation import finite_values, non_negative_integer
from pytpg.memory.base import Memory, MemorySnapshot, MemoryUpdate
from pytpg.memory.errors import MemoryConfigurationError, MemoryStateError
from pytpg.memory.null import NullMemory
from pytpg.runtime import GraphRuntime, TraversalResult


@dataclass(frozen=True, slots=True)
class StatefulTraversalResult:
    """A graph traversal together with its exact memory transition."""

    traversal: TraversalResult
    augmented_observation: tuple[float, ...]
    memory_before: MemorySnapshot
    memory_after: MemorySnapshot

    @property
    def action_id(self) -> int:
        return self.traversal.action_id


class StatefulGraphRuntime:
    """Carry state from one decision to the next within an episode.

    By default, every program keeps its registers between decisions. With a memory
    component, registers start afresh for every decision instead, and the memory
    values are appended to the observation. ``persistent_registers=True`` combines
    the two.

    Parameters
    ----------
    runtime
        Graph runtime that makes the decisions.
    memory
        Memory component whose values are appended to the observation.
    observation_size
        Number of raw observation values. The default is the runtime's ``input_size``
        without the memory values.
    persistent_registers
        Whether programs keep their registers between decisions. The default is
        ``True`` without ``memory`` and ``False`` with it.
    """

    __slots__ = (
        "_episode_active",
        "_registers",
        "memory",
        "observation_size",
        "persistent_registers",
        "runtime",
    )

    def __init__(
        self,
        runtime: GraphRuntime,
        memory: Memory | None = None,
        observation_size: int | None = None,
        *,
        persistent_registers: bool | None = None,
    ) -> None:
        if not isinstance(runtime, GraphRuntime):
            raise MemoryConfigurationError("runtime must be a GraphRuntime")
        if persistent_registers is None:
            persistent_registers = memory is None
        elif not isinstance(persistent_registers, bool):
            raise MemoryConfigurationError("persistent_registers must be a bool")
        if memory is None:
            memory = NullMemory()
        memory_size = non_negative_integer(memory.size, "memory size")
        if observation_size is None:
            observation_size = runtime.config.input_size - memory_size
        self.observation_size = non_negative_integer(
            observation_size, "observation_size"
        )
        expected_input_size = self.observation_size + memory_size
        if runtime.config.input_size != expected_input_size:
            raise MemoryConfigurationError(
                f"runtime input_size {runtime.config.input_size} does not equal "
                f"observation_size + memory_size ({expected_input_size})"
            )
        self.runtime = runtime
        self.memory = memory
        self.persistent_registers = persistent_registers
        self._registers: dict[int, tuple[float, ...]] = {}
        self._episode_active = False
        self._validate_snapshot(memory.snapshot())

    @property
    def episode_active(self) -> bool:
        return self._episode_active

    def snapshot(self) -> MemorySnapshot:
        """Return the current memory values and program registers."""

        return self._with_registers(self.memory.snapshot())

    def reset_episode(self) -> MemorySnapshot:
        """Reset memory and registers and make the controller ready for decisions."""

        snapshot = self.memory.reset()
        self._validate_snapshot(snapshot)
        self._registers = {}
        self._episode_active = True
        return snapshot

    def restore_episode(self, snapshot: MemorySnapshot) -> MemorySnapshot:
        """Restore memory and registers and make the controller ready for decisions.

        Parameters
        ----------
        snapshot
            State returned by an earlier call on a compatible controller.
        """

        registers = self._registers_from(snapshot)
        restored = self.memory.restore(replace(snapshot, program_registers=()))
        self._validate_snapshot(restored)
        self._registers = registers
        self._episode_active = True
        return self._with_registers(restored)

    def end_episode(self) -> MemorySnapshot:
        """End the episode without discarding its inspectable final state."""

        if not self._episode_active:
            raise MemoryStateError("no memory episode is active")
        self._episode_active = False
        return self.snapshot()

    def traverse(
        self,
        graph: TPGGraph,
        observation: Sequence[float],
        *,
        root_team_id: int | None = None,
    ) -> StatefulTraversalResult:
        """Traverse with the prior state, then apply one atomic state update.

        Parameters
        ----------
        graph
            Graph to traverse; the same one for the whole episode.
        observation
            Raw observation without memory values.
        root_team_id
            Root to start from; required when the graph declares several.
        """

        if not self._episode_active:
            raise MemoryStateError("reset_episode is required before traversal")
        normalized = finite_values(
            observation,
            self.observation_size,
            "stateful observation",
        )
        before = self.snapshot()
        registers = dict(self._registers)
        augmented = normalized + before.values
        traversal = self.runtime.traverse(
            graph,
            augmented,
            root_team_id=root_team_id,
            registers=registers if self.persistent_registers else None,
        )
        after = self.memory.update(
            MemoryUpdate(normalized, traversal.action_id, traversal)
        )
        self._validate_snapshot(after)
        self._registers = registers
        return StatefulTraversalResult(
            traversal, augmented, before, self._with_registers(after)
        )

    def act(
        self,
        graph: TPGGraph,
        observation: Sequence[float],
        *,
        root_team_id: int | None = None,
    ) -> int:
        """Return only the atomic action while retaining the state update."""

        return self.traverse(
            graph,
            observation,
            root_team_id=root_team_id,
        ).action_id

    def _with_registers(self, snapshot: MemorySnapshot) -> MemorySnapshot:
        """Validate a component snapshot and add the current program registers."""

        self._validate_snapshot(snapshot)
        if not self._registers:
            return snapshot
        return replace(
            snapshot, program_registers=tuple(sorted(self._registers.items()))
        )

    def _registers_from(self, snapshot: MemorySnapshot) -> dict[int, tuple[float, ...]]:
        """Return the program registers of a snapshot, checked for this controller."""

        if not isinstance(snapshot, MemorySnapshot):
            raise MemoryStateError("restore requires a MemorySnapshot")
        if snapshot.program_registers and not self.persistent_registers:
            raise MemoryStateError("this controller does not keep program registers")
        register_count = self.runtime.config.register_count
        return {
            program_id: finite_values(values, register_count, "program registers")
            for program_id, values in snapshot.program_registers
        }

    def _validate_snapshot(self, snapshot: MemorySnapshot) -> None:
        if not isinstance(snapshot, MemorySnapshot):
            raise MemoryStateError("memory component returned an invalid snapshot")
        if snapshot.size != self.memory.size:
            raise MemoryStateError(
                f"memory snapshot size {snapshot.size} does not match component "
                f"size {self.memory.size}"
            )


__all__ = ["StatefulGraphRuntime", "StatefulTraversalResult"]
