# OnePiece Studio 3

Studio 3 is the supported local Tk frontend. It keeps the strict V2 workflow
data contract while separating frontend concerns into importable modules.
Workspace files intentionally retain the `onepiece-dataframe-workbench-v2`
format: version 3 names the frontend architecture, not an incompatible
scientific-data format.

Launch it with either command:

```bash
onepiece-studio
onepiece-studio v3 path/to/project.onepiece-v2.json
```

The explicit `v2` command remains available for compatibility testing.

## Frontend modules

- `onepiece_studio.workbench_v3.app` owns the V3 application shell.
- `onepiece_studio.workbench_v3.launcher` owns Tk startup and shutdown.
- `onepiece_studio.workbench_v3.rendering` is the presentation controller that
  delegates every DataFrame-to-figure request to backend `ViewRenderService`.
- `onepiece_studio.workbench_ui.defaults` owns operation-editor defaults.
- `onepiece_studio.workbench_ui.layout` owns pure naming and canvas placement.
- `onepiece_studio.workbench_ui.table` owns ephemeral table presentation state.
- `onepiece_studio.workbench_ui.figures` owns figure adaptation and export.
- `onepiece_studio.workbench_ui.widgets` owns reusable Tk widgets.

Scientific transformations, graph validation, execution, provenance,
materialization, and scientific rendering remain backend responsibilities under
`onepiece.workbench_v2` and the relevant `onepiece` scientific modules.

V3 deliberately rejects the legacy Tk-owned reaction, adsorbate-comparison,
and phase-figure builders. Controls may update `ViewSpec` presentation
configuration, but only `ViewRenderService.render()` may interpret scientific
columns and create a figure.

Phase views receive an additional strict boundary. When V3 opens an older
temperature or fixed-temperature phase view, it adds registered
`phase_view.prepare_temperature_regions` or
`phase_view.prepare_fixed_temperature_intervals` edges. These operations
materialize graph-ready region or interval DataFrames before rendering. Missing
or invalid phase expressions are hard errors and must be repaired or filtered
by an explicit upstream edge; the renderer no longer silently removes them.

Linear and polynomial regression remain view-level diagnostics. They do not
modify the source DataFrame, and non-finite input omissions must remain visible
in the plot feedback.

## Compatibility boundary

`DataFrameWorkbenchV3` currently preserves the tested V2 interaction contract
through inheritance while frontend services are extracted incrementally. New
frontend behavior belongs in the V3 package. V2 remains a stable compatibility
surface and must not acquire new features.
