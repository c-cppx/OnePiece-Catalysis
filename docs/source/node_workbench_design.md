# DataFrame Workflow Design

OnePiece Studio models a reproducible pandas workflow, not a collection of
special node classes.

## Three object types

### DataFrame nodes

A `DataFrameNode` names a DataFrame state and stores layout and display hints.
It is either a root or a derived node. A node declaration does not prove the
frame is materialized; consult the executor or its `GraphTrace`.

### DataFrame edges

A `DataFrameEdge` is the only mechanism that creates a derived DataFrame. It
declares ordered source nodes, exactly one target, a registered operation ID,
and JSON parameters. It contains no callable and no cached DataFrame.

### Views

A `ViewSpec` displays one or more prepared DataFrames. Tables, comparison plots,
and phase diagrams are views. They may configure labels, ranges, fonts, colors,
axis direction, and export names. They may not filter rows or create columns.

```text
root node ── edge ──▶ derived node ── edge ──▶ derived node
    │                       │
    └──── ViewSpec          └──── ViewSpec
```

## Graph invariants

- Every root has no producer.
- Every non-root has exactly one producer.
- Every referenced node exists.
- Every operation ID is registered.
- Source order is explicit for multi-input operations.
- Parameters are JSON-compatible and pass operation validation.
- The DataFrame graph is acyclic.
- Views reference nodes but do not alter dependency topology.

Invalid graphs should remain inspectable through diagnostics, but execution is
blocked until the invariants hold.

## DataFrame operations

An operation accepts a tuple of `OnePieceFrame` inputs and a parameter mapping,
then returns a pandas DataFrame. Generic operations use pandas directly:

- calculate, select, rename, and cast columns;
- filter, sort, deduplicate, and fill missing values;
- set or reset indexes;
- merge and concatenate frames;
- group and aggregate;
- explode, pivot, and melt;
- validate a frame.

OnePiece-specific operations follow the same contract. Their scientific
implementation belongs in the backend package and is exposed through the V2
registry. The Tk layer must not implement a second version.

Operations should return a new result and leave inputs unchanged. The executor
checks this condition, normalizes the result to `OnePieceFrame`, records the
column and row effects, and publishes only after success.

## Selection and editing

Selecting a node is inspection. It may show materialization status, row and
column counts, revision identity, a table, or schema. It never runs an edge.

Adding or editing an edge changes a declaration. Execution is a separate
action. The V2 UI validates the candidate graph before replacing its current
graph.

Selecting a view edits presentation configuration only. For example, the
fixed-temperature phase view stores its PNG name and whether the x-axis limits
are swapped. Neither setting creates a new DataFrame revision.

## Execution and provenance

`DataFrameExecutor.execute_all()` uses topological order. Each successful edge
produces an `ExecutionRecord` containing:

- operation and edge identity;
- input and output revisions;
- input and output row counts;
- added, removed, and modified columns;
- start and finish times;
- an execution key for incremental reuse.

An unchanged implementation version, parameter mapping, and set of input
revisions may reuse the current target. Any change creates a new execution.

## Views consume prepared data

Graph creation is the final presentation step. Upstream edges must already have
performed all filtering, reference matching, normalization, and derived-column
creation. This rule makes the table entering a plot inspectable and ensures an
export cannot silently disagree with the workflow.

## Persistence and migration

V2 projects save strict declarations and root snapshots. Derived frames are
recreated from edges. Older workspaces are accepted through a migration adapter
that translates known declarations without executing project Python. A migrated
project should be saved back in V2 format.

## Developer checklist

For a new feature, ask in order:

1. Does it produce a new DataFrame? Add or reuse a registered operation.
2. Is it only presentation? Add a `ViewSpec` parameter or renderer behavior.
3. Is it scientific? Implement the reusable calculation under `src/onepiece`.
4. Can it mutate an input or partially publish? Redesign it before exposing it.
5. Is its state JSON-compatible and migration-safe?
6. Is there a backend test and a real V2 Tk interaction test?
