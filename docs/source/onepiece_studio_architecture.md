# OnePiece Studio Architecture

OnePiece Studio is a thin Tk tracer over a strict pandas workflow backend.

```text
source file or root snapshot
            │
            ▼
     OnePieceFrame root
            │
  registered DataFrameEdge
            │
            ▼
   OnePieceFrame revision ──────▶ ViewSpec
            │                       │
            └── provenance          └── table or graph rendering only
```

## Layer ownership

### Backend package

`onepiece.workbench_v2` owns workflow truth:

- the `OnePieceFrame` DataFrame subclass and immutable metadata;
- node, edge, and view declarations;
- graph validation and topological ordering;
- the registered operation catalogue;
- input-mutation detection and atomic execution;
- revision and execution records;
- read-only graph traces;
- persistence and migration adapters.

Scientific calculations remain in normal `onepiece` modules. Register them for
Studio instead of reimplementing them in the UI.

### Studio package

`onepiece_studio.dataframe_workbench_v2` owns:

- Tk widgets and canvas rendering;
- user selection and file dialogs;
- operation and JSON-parameter entry;
- background execution coordination;
- DataFrame inspection;
- saved-view controls and rendering;
- V2 open/save interaction.

The UI may assemble declarations, but it may not calculate a scientific column,
filter rows invisibly, mutate an input frame, or invent a reference fallback.

## Graph objects

`DataFrameNode` describes identity, root status, layout, and presentation. It is
not the DataFrame itself. Materialization lives in `DataFrameExecutor.frames`.

`DataFrameEdge` contains ordered source node IDs, one target node ID, a stable
operation ID, and JSON-compatible parameters. Each non-root node has exactly
one producer.

`ViewSpec` references one or more prepared nodes and stores presentation
configuration. Views do not participate in DataFrame topology and do not have
fake output nodes.

All three declarations are frozen dataclasses. Replace graph objects instead of
mutating them behind the validator.

## Execution transaction

For each topologically ready edge, `DataFrameExecutor`:

1. validates the operation and parameters;
2. resolves materialized inputs;
3. builds an execution key from the operation version, parameters, and input
   revisions;
4. reuses an unchanged result when the execution key still matches;
5. snapshots inputs and calls the registered operation;
6. rejects non-DataFrame results and input mutation;
7. assigns a new revision and `ExecutionRecord`;
8. publishes the frame and record last.

This publication order is the failure-safety boundary. Do not publish partial
results from UI code.

## UI projection and threading

`build_graph_trace()` converts backend state into immutable `NodeTrace`,
`EdgeTrace`, and validation issues. Rendering should consume this projection
instead of inferring readiness from canvas objects.

Tk is main-thread-only. The executor may run in a worker; widget access,
message boxes, and Matplotlib/Tk canvas construction must occur in callbacks
scheduled on the main thread.

## Views

Views receive DataFrames that already contain every required scientific column.
For example, phase-diagram views may choose columns, axis limits, labels,
colors, fonts, and axis direction, but upstream operations must create phase
expressions, compositions, references, and filters.

Saved filename and presentation settings belong in the `ViewSpec`. They do not
change DataFrame revisions.

## Extension checklist

When adding behavior:

1. Decide whether it creates a DataFrame or only presents one.
2. Put reusable transformation or scientific logic in the backend.
3. Register a stable DataFrame-to-DataFrame operation with validation.
4. Add graph/executor tests that do not require Tk.
5. Add an interactive V2 Tk test for the real button, menu, or dialog.
6. Update migration only when an older declaration has a safe deterministic
   translation.
7. Keep new saves in the V2 format.

