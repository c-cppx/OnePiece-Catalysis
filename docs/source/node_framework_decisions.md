# DataFrame Graph Framework Decisions

## Graph Semantics

- A node represents one DataFrame state.
- An edge represents one transformation.
- Selecting a node is read-only inspection.
- Editing or running an edge is the only way to derive a new DataFrame state.
- Every node and edge has a stable project identifier. Nodes own layout
  metadata; edges own operation parameters.
- A graph must be acyclic and every edge input must resolve to an existing
  materialized or computable DataFrame.

## Execution

- Operations are registered by stable, domain-agnostic names.
- An operation receives one or more DataFrames plus explicit parameters.
- An operation must return a DataFrame.
- The executor publishes a result only after successful completion.
- A failure preserves the last valid result.
- Execution records input rows, output rows, and columns added, removed, or
  modified.

## Data And Row Identity

- Source identity and provenance columns survive transformations unless the
  user explicitly removes them.
- Filtering never mutates its input DataFrame.
- Join cardinality is explicit and validated when declared.
- Aggregations record their contributing inputs in operation provenance.
- Missing columns and incompatible dtypes are errors, not silent no-ops.

## Scientific Operations

- The graph itself contains no adsorption-, alloy-, or phase-specific node
  classes.
- Scientific templates configure generic edges and explicit role-to-column
  mappings.
- Reusable scientific calculations remain plain backend functions.
- Reference schemes, energy bases, units, and normalization conventions are
  stored in edge parameters and provenance.

## Operation Trust

- Edges contain registered operation IDs, never arbitrary callable objects.
- Opening or migrating a project never executes embedded Python.
- Unsupported executable legacy edges remain blocked with a diagnostic.
- A trusted reusable calculation is implemented in the backend and registered
  as a DataFrame-to-DataFrame operation.

## Persistence

- Project JSON stores graph structure, edge parameters, and layout.
- A neighboring HDF file stores root/source snapshots.
- The JSON stores and verifies the HDF checksum.
- Project persistence does not use pickle.
- Derived frames are rebuilt from their producing edges.

## UI Boundary

- `onepiece.workbench_v2` owns frame, graph, operation, execution, trace,
  persistence, and migration contracts.
- `onepiece_studio.dataframe_workbench_v2` owns Tk layout and interaction.
- Backend operations are testable without Tk.
- Real V2 Tk tests exercise the actual buttons, dialogs, saved view controls,
  save, reopen, and continued editing.
