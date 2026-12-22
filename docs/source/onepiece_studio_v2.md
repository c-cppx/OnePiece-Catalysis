# OnePiece Studio

OnePiece Studio V2 is the supported local workflow UI and the default target of
`onepiece-studio`. Developer documentation uses “Studio” to mean this version.
The older workbench remains only as a migration input and must not receive new
features.

## Start the UI

```bash
onepiece-studio
onepiece-studio v2 path/to/project.onepiece-v2.json
```

The default command and the explicit `v2` command both call
`onepiece_studio.dataframe_workbench_v2.run_dataframe_workbench_v2`.

## Data contract

The only materialized workflow object is
`onepiece.workbench_v2.OnePieceFrame`, a `pandas.DataFrame` subclass. Its
`onepiece_meta` attribute is an immutable `OnePieceFrameMetadata` dataclass
containing frame and revision identities, parent revisions, source
fingerprints, provenance identity, and reference conventions.

`OnePieceFrame` deliberately remains a DataFrame. Operations use normal pandas
indexing, joins, grouping, expressions, and column assignment. Metadata is
attached by the executor; operation functions must not manufacture or edit
workflow revisions.

## Strict workflow rules

- Root nodes are loaded from declared files or saved root snapshots.
- Every derived node has exactly one producing `DataFrameEdge`.
- Every edge names a registered DataFrame-to-DataFrame operation.
- Operation parameters are JSON-compatible and validated before execution.
- Operations may read, copy, filter, join, or transform inputs but may not
  mutate them.
- The return value must be a pandas DataFrame. The executor normalizes it to a
  new `OnePieceFrame` revision.
- Publication is atomic: a failure leaves the last valid target unchanged.
- `ViewSpec` objects consume prepared DataFrame nodes. A view never creates or
  repairs workflow data.

`DataFrameGraph.validate()` enforces node references, one producer per derived
node, root/producer separation, registered operations, JSON parameters, view
references, and acyclicity. Do not duplicate those checks in Tk callbacks.

## Backend modules

| Module | Responsibility |
|---|---|
| `workbench_v2.frame` | `OnePieceFrame`, immutable metadata, normalization |
| `workbench_v2.graph` | frozen node, edge, view declarations and validation |
| `workbench_v2.operations` | operation specifications and registries |
| `workbench_v2.executor` | mutation detection, revisions, audit, incremental reuse, atomic publication |
| `workbench_v2.access` | immutable frame handles, revision-checked row slices, backend export |
| `workbench_v2.trace` | immutable UI-facing graph projections |
| `workbench_v2.persistence` | V2 JSON declarations |
| `workbench_v2.migration` | safe declaration-only import of older workspaces |

## Adding an operation

Reusable scientific logic belongs in `src/onepiece`, with a thin registration
adapter in `onepiece_operation_registry()`. A direct operation has this shape:

```python
def add_ratio(inputs, parameters):
    frame = inputs[0]
    result = frame.copy()
    result[parameters["output"]] = (
        result[parameters["numerator"]]
        / result[parameters["denominator"]]
    )
    return result
```

Register it as an `OperationSpec` with a stable ID, input-count limits, a
parameter validator, and an implementation version. Never call UI objects from
an operation. Never hide filtering, reference selection, or scientific
fallbacks in a view renderer.

## UI boundary

`DataFrameWorkbenchV2` owns windows, canvas layout, file choosers, selection,
status text, table display, and view controls. It sends graph declarations to
the backend and renders `GraphTrace`; it does not own DataFrame formulas.

Table presentation uses the backend-owned `WorkspaceSession`, `FrameAccess`,
and `FrameQueryService`. The UI receives a `FrameHandle` for identity,
revision, dimensions, and schema, followed by bounded `FrameSlice` values. It
must not retain a pandas DataFrame merely to populate or export a table. Slice
requests run off the Tk thread, include the expected revision, and supersede
older requests from the same table consumer, so stale reads cannot overwrite a
newer viewport or mix two materializations.

Loading is staged by cost. Node lists use the cheap `FrameSummary`; selecting a
node obtains and caches its `FrameHandle` schema; row values are requested only
when the Table tab is visible. Selection changes cancel pending table loads.
Sorting, filtering, value stringification, graph preview decoding, and plot
rendering remain demand-driven rather than part of schema discovery. Column
profiles are computed only when requested and cached by node revision.

The Tk table is a virtual viewport backed by a Parquet display projection. It
requests only the number of rows that fit in its current height and replaces
that bounded window when the user
scrolls, drags the scrollbar, pages, jumps to either end, or resizes the table.

Sorting, quick text filtering, and viewport position live in a per-node
`TableViewState` owned by Studio. They are passed only to `FrameAccess.slice()`
and are deliberately absent from `DataFrameGraph`, operation parameters,
revisions, provenance, and saved workspace declarations. A heading click cycles
ascending, descending, and unsorted display order; the **View only** filter bar
performs a case-insensitive literal match. Use registered operations when a
sort or filter must become a reproducible workflow DataFrame.

Object-valued scientific columns use explicit bounded display adapters, while
the authoritative DataFrame retains its ASE and Python objects.
`ViewRenderService` owns scientific figure construction. Tk receives a
Matplotlib figure to embed or export; it does not fetch a DataFrame to calculate
the plot. A memory-budgeted LRU can evict full derived frames after their
fingerprinted display projection and differential checkpoint are durable.

Graph execution runs outside the Tk event loop. Workers publish immutable
events through a queue, and only `root.after` callbacks update widgets.

## Saved DataFrames and startup behavior

Opening a workspace never runs transformations automatically. Studio restores
root snapshots and any derived DataFrames whose saved operation fingerprint
still matches the graph. If the fingerprint changed, derived snapshots are
ignored and the user must run the graph explicitly.

**Save as V2** writes the root DataFrames and every currently materialized
derived DataFrame to the workspace HDF, alongside the JSON graph declaration.
The Workflow menu option **Automatically save DataFrames after Run all** can
persist the same snapshots after every successful full run. It is enabled by
default and stored in the workspace.

During **Run all**, every derived DataFrame is synchronously written to the
run-materialization cache immediately after its operation succeeds and before
the next edge starts. A successful run then publishes the complete set as the
normal V2 workspace snapshot. A workspace must therefore be saved before Run
all can start.

Rendered graph windows provide **Export PDF…**, **Export SVG…**, and **Export
PNG…**. These actions save the Matplotlib figure already attached to the
visible canvas, at its current width and height, without rerendering, resizing,
or tight-cropping it.

Every saved graph exposes 1–40 pt font sliders with one-point steps. Valid
control changes are debounced and rerender an already materialized graph in the
same window. If a source node is missing, editing controls only updates the view
declaration; **Render view** then executes exactly the missing upstream branch
before drawing. Fixed-temperature phase colors use the native RGB color chooser
(including its lightness control on macOS).

## Compatibility

Studio can read the prior JSON/HDF workspace pair through `migrate_v1_graph()`.
Migration parses declarations and does not execute embedded project code.
Known operations are translated to registered IDs; unknown Python is blocked.
Legacy saved-graph edges become `ViewSpec` records, so graph placeholders are
not mistaken for DataFrame nodes.

New saves keep authoritative V2 roots and may include fingerprint-validated
derived-frame caches for immediate reopening. Run-all execution still rebuilds
derived frames from registered edges. Compatibility is an import boundary,
not permission to add new behavior to the old frontend or old schema.

## Verification

Use the OnePiece environment and test both the backend contract and the actual
Tk gesture when changing Studio:

```bash
python -m pytest -q \
  tests/test_workbench_v2.py

python -m pytest -q tests/ui/test_workbench_v2_ui.py
```
