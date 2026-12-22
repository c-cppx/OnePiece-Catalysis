# Studio V2 and workbench parity

The Chapter 3 oxide-reference workflow can now be generated as either the
existing workbench declaration or a native strict V2 workspace.

## Native V2 generator

```bash
PYTHONPATH=src:ui/src python scripts/create_four_alloy_v2_workspace.py
```

The generator uses the existing workbench declaration as the single graph
authority, converts it without executing arbitrary Python, validates every
operation against the V2 registry, executes the strict graph, and stores every
root and derived DataFrame in the V2 HDF snapshot. Generation fails if any
operation cannot be represented by a registered V2 operation.

Current generated inventory:

| Asset | Count |
|---|---:|
| DataFrame nodes | 425 |
| Registered operation edges | 424 |
| Saved views | 38 |
| Materialized DataFrames | 425 |
| Blocked operations | 0 |
| Migration warnings | 0 |

V1 has 363 nodes and 362 edges because its 38 saved graphs are represented by
artificial target nodes and `view.saved_graph` edges. V2 represents those
graphs as 38 `ViewSpec` declarations. V3 phase migration then adds 50 explicit
candidate-selection nodes and 50 graph-ready region/interval nodes, so phase
row selection and stability calculations are inspectable operations rather
than renderer behavior.

The regenerated phase preparation records six explicitly excluded bulk rows
whose requested phase-expression column is missing: NiZn rows
`Ni-bulk-spin-bulk-ISIF7-Ni3Zn4` and
`Ni-bulk-spin-bulk-ISIF7-Ni9Zn4`, plus CuGa rows `Cu-bulk-Cu4Ga`,
`Cu-bulk-Cu5Ga8`, `Cu-bulk-Cu9Al4`, and `Cu-bulk-Cu9Ga7`. The NiGa(211) and
NiGa(110) Ni3Ga-reference temperature branches, and the corresponding two
fixed-temperature panels, contain no valid candidates and are materialized as
empty schema-valid assets rather than rendered as phase diagrams.

## Assessment

The V2 backend can represent this workflow at least as well as the workbench:

- all scientific transformations are registered DataFrame operations;
- every derived node has one declared producer;
- saved frames are fingerprinted against operation semantics;
- all 38 graph configurations and explicit export names are preserved;
- arbitrary Python operations are rejected rather than silently trusted;
- roots and all derived DataFrames can be loaded without rerunning the graph.

The remaining difference is primarily UI maturity, not the restrictive
DataFrame-node contract. Important workbench interactions still missing or less
complete in V2 include:

- edge input editing, deletion, preview, and “recalculate until here”;
- recipe templates and richer operation parameter editors;
- advanced table sorting, filtering, copy, search, column provenance, structure
  opening, and visible-column management;
- several specialized plot-builder windows.

The first UI-parity pass now provides workbench-style toolbar wording,
typography, canvas colors, scaled nodes and edges, selected-node outlines,
scrollbar navigation, mouse-wheel and Shift-wheel scrolling, middle-button
panning, Ctrl/Command-wheel zoom, zoom controls, fit-to-canvas, draggable nodes
with persisted coordinates, and a scrollable card-based saved-graph gallery.
Saved views use one window per view regardless of whether they are opened from
the Nodes canvas or Graphs gallery. Rendering that window calculates only its
missing upstream dependency closure, then embeds the completed Matplotlib
figure and SVG export action into the same window; completed figures also
appear incrementally in an already-open gallery.
