# OnePiece Studio V2: Developer Rules

Read the repository-level `AGENTS.md` before changing this package.

## Active frontend

The supported local Tk frontend is the modular `workbench_v3` package.

- `onepiece-studio` and `onepiece-studio v3` call
  `run_dataframe_workbench_v3`.
- `onepiece-studio v2` remains available as a compatibility frontend.
- V3 preserves the strict V2 workspace format; the frontend version does not
  create a second scientific graph or persistence contract.
- `dataframe_workbench.py` is retained for importing and comparing older
  workspaces. Do not add new features there.
- `desktop_app.py` is not the supported workflow editor.
- `ui/streamlit_app.py` serves the separate demo, tutorial, and HDF commands.

Confirm routing in `cli.py` before editing.

## Product contract

Studio is a strict pandas workflow tracer:

```text
OnePieceFrame node ── registered DataFrameEdge ──▶ OnePieceFrame node
        │
        └── ViewSpec (presentation only)
```

The backend is authoritative. The Tk frontend owns controls, layout, selection,
dialogs, status, and rendering. It must not implement calculations, filtering,
reference matching, or DataFrame repair.

## Required invariants

- `OnePieceFrame` remains a real pandas DataFrame subclass.
- Root nodes have no producer; every derived node has exactly one.
- Edges contain registered operation IDs and JSON parameters, not callables.
- Operations return a DataFrame and never mutate input frames.
- Results and execution records publish only after complete success.
- Views reference prepared nodes and never create workflow DataFrames.
- Project opening never executes embedded Python.
- New saves keep authoritative V2 root snapshots and may include derived-frame
  caches guarded by the graph-operation fingerprint. Cached frames never replace
  registered edges or restored execution records.
- Tk widgets are accessed only from the main thread.
- The UI renders `GraphTrace` rather than inventing backend state.

## Where changes belong

- DataFrame contract, graph validation, execution, trace, persistence, and
  migration: `src/onepiece/workbench_v2/`.
- Reusable scientific transformation: the relevant `src/onepiece/` module,
  then a V2 operation registration.
- V3 application composition: `workbench_v3/`.
- Shared Tk presentation services: `workbench_ui/`.
- V2 compatibility controller: `dataframe_workbench_v2.py`.
- Plot rendering: backend plotting functions called by a `ViewSpec`; plots
  consume the frame as-is.

## Threading

Long graph execution runs in a worker. Workers may emit immutable queue events
but must not call Tk, message boxes, or construct Matplotlib Tk canvases.
`root.after` polling handles UI publication. Always restore button and status
state on success and failure.

## Compatibility

Older workspace JSON is an import format. `migrate_v1_graph()` translates known
declarations without executing project code, blocks unknown Python, and turns
saved graph edges into `ViewSpec` objects. Do not extend the old frontend or
schema to implement a new request.

## Testing expectations

Use headless tests for operation, graph, executor, persistence, and migration
contracts. For controls, invoke the real V2 widget or menu in
`tests/ui/test_workbench_v2_ui.py`, process Tk callbacks, and assert the visible
or persisted result.

Useful commands:

```bash
python -m pytest -q \
  tests/test_workbench_v2.py

python -m pytest -q tests/ui/test_workbench_v2_ui.py
```

Use the OnePiece Conda environment. Report environment/import failures
separately from code regressions.
