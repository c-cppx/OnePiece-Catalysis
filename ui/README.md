# OnePiece Studio V2

OnePiece Studio is the Tk workflow tracer for the `onepiece` scientific
backend. V2 is the supported implementation and the default CLI route.

New users should begin with
[`How To Think About OnePiece Studio`](../docs/source/studio_philosophy.md). It
explains why nodes represent complete DataFrame states, why transformations are
explicit edges, why alternatives should branch, and why views must consume
already prepared data.

## Install and run

Use the repository OnePiece environment because Tkinter, NumPy, pandas, and
PyTables contain native components that must agree:

```bash
conda env update -n OnePiece -f environment.yml --prune
conda activate OnePiece
pip install -e . -e ./ui
onepiece-studio doctor
onepiece-studio
```

Open a project explicitly when needed:

```bash
onepiece-studio v2 /path/to/project.onepiece-v2.json
```

The default route imports `dataframe_workbench_v2.py`. The older Tk workbench
is a compatibility source for migration; new features belong in V2.

The **Export all graphs** toolbar action first executes every DataFrame operation,
then renders every saved view and writes it as PDF into the workspace's existing
`images/` directory. Studio reports an error and does not start execution when
that directory is missing; it never creates the asset directory implicitly.

## Mental model

- `OnePieceFrame` is a pandas DataFrame subclass with immutable workflow
  metadata.
- `DataFrameNode` declares a root or derived DataFrame state.
- `DataFrameEdge` applies one registered DataFrame operation to create one
  derived node.
- `ViewSpec` presents prepared DataFrames without changing them.
- `DataFrameExecutor` validates, detects input mutation, records revisions, and
  publishes results atomically.
- `GraphTrace` is the read-only projection rendered by Tk.

The UI owns interaction and presentation. DataFrame transformations and
scientific formulas belong in the backend.

## Plotly row selections

Plotly marks backed by exactly one DataFrame row are structure-selection
controls throughout Studio. Each such trace must put the stable source-row
identity in `customdata`, enable point selection, and pass the event through
`open_selected_plot_atoms`. Clicking the mark then opens the ASE `Atoms`
object materialized in that row in the local ASE viewer. The shared helper
deduplicates Streamlit reruns so one click launches one viewer.

Plots whose marks aggregate multiple rows, including histogram bins and
summary totals, must not pretend to identify a structure. They only gain this
behavior if the interaction first resolves to one unambiguous source row.
Plot interaction must never use `Path` to reopen calculation folders; a
missing structure remains missing materialized data and the viewer is not
opened.

## Workbench layout

Studio V2 provides the complete local workbench shell around those contracts:

- a DataFrame palette and registry-backed operation palette;
- the node-edge workflow canvas with a separate saved-graphs gallery;
- a persistent lower table that follows the selected materialized node;
- schema, operation-history, and validation-diagnostics tabs;
- a selection inspector with producer, input, parameter, revision, and row details;
- CSV/parquet export plus run and graph-rendering progress.

The active node canvas uses a **Layered (NetworkX)** presentation that derives a
deterministic left-to-right DAG layout without modifying saved node coordinates.
It fixes the column containing the most nodes in alphabetical order, then orders
the remaining columns around that anchor to shorten the summed node-to-node edge
paths. The earlier stored-position renderer
remains in the source for possible rollback, but it is inactive and is not
initialized or exposed by the UI.

Canvas scrolling and panning reuse the existing Tk items during a gesture and
coalesce viewport-culling redraws afterward. At overview zoom, edge arrowheads,
labels, smoothing, and unselected node text are omitted to keep large workflows
responsive.

When an executor publishes a result frame, its visible node turns green on the
next Tk event poll, before node-cache and manifest checkpoint writing finishes.
The materialized color remains green after an intermediate frame is evicted
from memory because the execution record or validated checkpoint still exists.

DataFrames remain in the Python backend. The Tk frontend holds lightweight
handles, schemas, revisions, and the currently visible table slice; scrolling
requests another bounded window rather than copying the full frame into widget
state. Column profiles and other expensive details are calculated only when
requested. Temporary table filters and sorting are view state and do not alter
the workflow graph.

**File → Crawl folder…** accepts an editable list of calculation roots. The
user can retain one root node per folder or merge the frames after prefixing
`Name` with the folder name. Crawling has a separate progress window, and its
default output filename combines the current date with the selected folder
names.

Saved views remain presentation-only objects, but the workflow canvas connects
each view box to every DataFrame node it consumes with a dashed lineage arrow.
On macOS, two-finger trackpad movement pans the canvas with its native
high-resolution deltas. Pinch magnification is used when the installed Aqua/Tk
runtime exposes it; Command- or Control-modified trackpad movement provides the
same smooth centered zoom on runtimes without the native magnify event.
Trackpad scrolling is routed through child widgets to their enclosing
scrollable area, including the saved-graphs gallery, palettes, table, inspector,
schema, history, and diagnostics. Horizontal or Shift-trackpad gestures use the
corresponding horizontal view when that area can overflow sideways.

Selecting a node updates the docked table instead of opening another table
window. Scientific operations still execute only through registered V2 edges,
and saved graphs still consume already prepared DataFrames.

Large workflows are handled incrementally: execution-time canvas redraws are
throttled, saved-graph previews decode only when selected, consumed intermediate
DataFrames are evicted after their last downstream operation unless needed by a
view or current selection, and the Tk canvas creates objects only for nodes and
edges near the visible viewport. Root, terminal, selected, and view-source
frames remain available; evicted cached frames reload on demand.

**Run all**, **Run until here**, and **Export all graphs** open a separate
non-blocking progress window when more than one DataFrame operation is involved.
It reports the active operation, cached results, completed/total counts, and
overall progress, then remains available for review until the user closes it.

Saved-graph dialogs expose editable edge/view parameters and rerender after a
presentation setting changes when the source frame is materialized. Font-size
sliders cover 1–40 pt in 1 pt steps, and colors use the native RGB color chooser.
An individual graph window exports the figure at its currently rendered width
and height as PDF, SVG, or PNG. If its source branch is not materialized, the
user explicitly chooses **Render Graph**, which executes only the required
upstream branch.

The V2 X/Y window supports up to ten series drawn from one or several
materialized DataFrame nodes. Each series has independent X and Y column
selectors; additional Y series advance through the available numerical columns.
Linear regression can be fitted across all points or separately per series,
with equations, R² values, and total finite-point counts shown in the window.
Plot title, axis labels, figure dimensions, and all font sizes are persisted in
the `ViewSpec` and update the embedded graph without changing a DataFrame.

## Project files

New projects use the `onepiece-dataframe-workbench-v2` JSON format and a
neighboring checksummed HDF containing authoritative root snapshots. Frames that
were already materialized when the project was saved are stored as a validated
cache and loaded immediately when the workspace is reopened. A graph-operation
fingerprint prevents stale caches from loading after operation semantics change;
**Run all** still recreates derived frames through registered edges. Studio can
migrate supported older workspace declarations, but saving writes V2.

The default slab-layer operation uses a validated size-label fast path: a label
such as `3x3x4` supplies four layers only when `3 * 3 * 4` matches `natoms` and
the stored ASE structure length. Other rows retain the KneeLocator/KMeans
fallback. Its V2 implementation version is incremented when this behavior
changes, so older cached layer-count results are not silently reused.

## Add an operation

1. Implement reusable logic in `src/onepiece` when it is scientific.
2. Expose it as an `OperationSpec` in the V2 registry.
3. Accept `tuple[OnePieceFrame, ...]` plus JSON-compatible parameters.
4. Return a pandas DataFrame without mutating an input.
5. Add headless graph/executor tests.
6. Add a V2 Tk test if a widget or gesture changes.

Views must not be used as hidden operations. A plot receives the DataFrame as
prepared by its source node.

## Relevant files

- `src/onepiece/workbench_v2/`: frame, graph, registry, executor, trace,
  persistence, and migration contracts.
- `ui/src/onepiece_studio/dataframe_workbench_v2.py`: thin Tk frontend.
- `tests/test_workbench_v2*.py`: headless backend and migration tests.
- `tests/ui/test_workbench_v2_ui.py`: interactive Tk behavior.
- `docs/source/onepiece_studio_v2.md`: developer contract.
- `docs/source/onepiece_studio_architecture.md`: layer boundaries.

## Tests

Run tests in the OnePiece environment:

```bash
python -m pytest -q \
  tests/test_workbench_v2.py

python -m pytest -q tests/ui/test_workbench_v2_ui.py
```

The second command needs a display because it invokes real Tk controls.
