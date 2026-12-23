# Stateful TPG specification

Status: **implemented**.

A stateless controller chooses each action from the current observation alone. A
stateful controller also carries state from one decision to the next within an
episode. There are two independent kinds of state:

- **Persistent program registers** (the default): every program keeps its own
  registers between decisions, so evolved instructions decide what is remembered.
- **External memory** (optional): a memory component appends extra values to the
  observation, and its hand-written update rule decides what is remembered.

`StatefulGraphRuntime` selects them as follows:

| Construction | Registers persist | Memory inputs |
| --- | --- | --- |
| `StatefulGraphRuntime(runtime)` | yes | none |
| `StatefulGraphRuntime(runtime, memory)` | no | yes |
| `StatefulGraphRuntime(runtime, memory, persistent_registers=True)` | yes | yes |

Neither kind of state is stored in `TPGGraph`, `Team`, `Learner`, `Program`, or
`Instruction` values. Evaluation remains stateless unless one of them is requested.

## Persistent program registers

At the first decision of an episode in which a program is executed, its registers
start from `Program.initial_registers`. Every later execution in that episode MUST
start from the values the same program left behind, including register 0. For
example, with initial registers `[0, 0]` and the program

```text
R[1] = R[1] + I[0]
R[0] = R[1] - I[1]
```

| Decision | Observation | Registers before | Registers after | Bid |
| ---: | --- | --- | --- | ---: |
| 1 | `[1, 2]` | `[0, 0]` | `[-1, 1]` | -1 |
| 2 | `[3, 5]` | `[-1, 1]` | `[-1, 4]` | -1 |

Registers belong to a program ID. A program that several learners share has one set
of registers, and executing it twice in one decision advances them twice. Only
executed programs change their registers: those of the eligible learners in visited
teams. The observation and the graph's input size are unchanged.

A decision is atomic. If traversal or a memory update fails, all registers MUST keep
their values from before the decision. One episode MUST use one graph.

`GraphRuntime.traverse` accepts the same state explicitly as a mapping from program
ID to register values, and updates that mapping in place.

## State ownership and episode lifecycle

A `Memory` instance belongs to exactly one controller episode at a time. A
stateful controller MUST be reset before its first decision and MUST be reset
between episodes. Reset discards all program registers and restores the memory
component's configured initial state and revision zero. Ending an episode makes
another decision illegal until the next reset.

`StatefulGraphRuntime.snapshot()` returns the memory values together with all
program registers, and `restore_episode()` continues from such a snapshot. A
snapshot with program registers MUST be rejected by a controller that does not keep
them.

Population graphs MUST NOT share live state during fitness evaluation.
An evaluator MAY reuse one memory object across sequential episodes only when it
resets that object before every episode.

Generation-boundary checkpoints contain graphs and evolutionary state, not a
running environment or mid-episode state. Milestone 6 therefore makes no claim
that an environment episode can be resumed from a research checkpoint.

## Decision semantics with external memory

For a raw environment observation `o_t` and memory snapshot `m_t`, the stateful
controller MUST construct:

```text
augmented_observation_t = o_t + m_t
```

where `+` is tuple concatenation. Raw observation values precede memory values.
Both sequences MUST have their configured exact lengths and contain only finite
real numbers. The composed graph runtime's `input_size` MUST equal:

```text
raw_observation_size + memory_size
```

The `GraphRuntime` traverses the graph once using that augmented observation. Only after traversal returns an atomic action does the controller
call the memory update exactly once with the raw observation, atomic action, and
complete traversal result. A failed traversal MUST NOT invoke memory update.

The returned stateful result exposes the augmented observation, traversal, and
state snapshots immediately before and after the update.

Memory values are input operands on the next decision; they are not implicit initial
register values. The genome's `input_size` MUST include them, otherwise evolved
programs can never read the memory. New instructions that explicitly address memory
remain a possible alternative.

## Memory protocol

A memory component exposes a fixed non-negative `size` and these operations:

- `reset()` restores the episode initial state;
- `snapshot()` returns immutable finite values and a non-negative revision;
- `update(context)` atomically derives the next state after a successful
  decision; and
- `restore(snapshot)` restores a compatible previously captured state.

Custom memory implementations MUST keep `size` stable for their lifetime. An
update either completes with one valid new snapshot or leaves the prior state
unchanged.

## Reference components

`NullMemory` has size zero and never changes. Passing it explicitly to
`StatefulGraphRuntime` is behaviorally equivalent to stateless traversal after
the required episode reset.

`RegisterMemory` owns a fixed tuple of finite values. A supplied `MemoryUpdater`
receives the previous snapshot and decision context and returns the entire next
value tuple. Candidate values are fully validated before they replace the
current state. With no updater, transition updates retain the values but still
advance the revision; callers may use explicit atomic `write()` operations.

`ObservationHistoryMemory` composes `RegisterMemory`. With raw observation width
`W` and history depth `D`, it exposes `W * D` values ordered from oldest to most
recent. Reset fills all positions with zero. After each successful decision it
drops the oldest width-`W` frame and appends the current raw observation. Thus a
decision never sees the observation from its own subsequent update.

## Gymnasium evaluation

`GymnasiumFitness(..., persistent_registers=True)` keeps program registers within
each episode. An optional `MemoryFactory` creates one memory component per graph
evaluation. Both are reset for every seeded episode and use the same episode seeds
as the stateless evaluator. Without either, evaluation is stateless.

These are evaluator settings and are therefore not part of `TPGConfig` or its digest;
an experiment SHOULD record them, for example as metadata tags.
