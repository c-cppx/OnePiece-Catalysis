"""V3 application shell.

V3 starts with the behavior-compatible V2 controller while presentation models,
layout rules, figure adaptation, widgets, and launching live in separate modules.
Keeping this class small makes subsequent controller extraction an internal
refactor instead of another public entry-point change.
"""

from __future__ import annotations

import tkinter as tk
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from onepiece.workbench_v2 import (
    DataFrameEdge,
    DataFrameGraph,
    DataFrameNode,
    PreparedViewRenderService,
)
from onepiece_studio.dataframe_workbench_v2 import DataFrameWorkbenchV2
from onepiece_studio.workbench_v3.operation_inputs import (
    AlloyCompositionModelInputDialog,
    LayerCountInputDialog,
)
from onepiece_studio.workbench_v3.phase_migration import migrate_phase_views_to_prepared_data
from onepiece_studio.workbench_v3.rendering import (
    ViewRenderingController,
    reject_legacy_scientific_renderer,
)


class DataFrameWorkbenchV3(DataFrameWorkbenchV2):
    """Supported modular Studio frontend."""

    frontend_version = 3
    use_tabbed_pie_editor = True

    def __init__(self, root: tk.Tk, path: str | Path | None = None) -> None:
        super().__init__(root, path=path)
        self._install_prepared_renderer()

    def _install_prepared_renderer(self) -> None:
        renderer = PreparedViewRenderService(self.session)
        self.session.renderer = renderer
        self.view_rendering = ViewRenderingController(renderer)

    def _cached_columns(self, node_id: str) -> tuple[str, ...]:
        frame = self.executor.frames.get(node_id)
        return tuple(map(str, frame.columns)) if frame is not None else ()

    def add_operation(
        self,
        operation_id: str | None = None,
        initial_parameters: dict[str, object] | None = None,
        initial_source_nodes: tuple[str, ...] | None = None,
    ) -> None:
        """Use typed V3 inputs for migrated operations and V2 fallback for the rest."""

        typed_dialogs = {
            LayerCountInputDialog.operation_id: LayerCountInputDialog,
            AlloyCompositionModelInputDialog.operation_id: AlloyCompositionModelInputDialog,
        }
        dialog_type = typed_dialogs.get(operation_id or "")
        if dialog_type is None:
            super().add_operation(operation_id, initial_parameters, initial_source_nodes)
            return
        if not self.graph.nodes:
            super().add_operation(operation_id, initial_parameters, initial_source_nodes)
            return
        source = (
            initial_source_nodes[0]
            if initial_source_nodes
            else self.selected_node or next(iter(self.graph.nodes))
        )

        def apply(parameters: dict[str, object], metadata: dict[str, str]) -> None:
            selected_source = metadata["source"]
            target = metadata["target"]
            if selected_source not in self.graph.nodes:
                raise ValueError("Choose a valid input DataFrame")
            if not target or target in self.graph.nodes:
                raise ValueError("Target node ID must be new and non-empty")
            self.registry.get(operation_id).validate(1, parameters)
            source_node = self.graph.nodes[selected_source]
            x, y = source_node.x + 340.0, source_node.y
            occupied = {(round(node.x), round(node.y)) for node in self.graph.nodes.values()}
            while (round(x), round(y)) in occupied:
                y += 130.0
            node = DataFrameNode(target, metadata["name"] or target, x=x, y=y)
            edge = DataFrameEdge(
                f"edge_{uuid4().hex[:8]}",
                (selected_source,),
                target,
                operation_id,
                parameters,
                metadata["label"] or "Count structure layers",
            )
            candidate = DataFrameGraph(
                nodes={**self.graph.nodes, target: node},
                edges={**self.graph.edges, edge.id: edge},
                views=self.graph.views,
            )
            candidate.validate(self.registry)
            self.graph = candidate
            self.selected_node = target
            self.refresh()

        dialog = dialog_type(
            self.root,
            node_ids=self.graph.nodes,
            source_node=source,
            columns=self._cached_columns(source),
            parameters=initial_parameters,
            target_node=(
                f"layer_count_{uuid4().hex[:8]}"
                if operation_id == LayerCountInputDialog.operation_id
                else f"alloy_composition_model_{uuid4().hex[:8]}"
            ),
            on_apply=apply,
        )
        self._last_operation_dialog_controls = {
            "window": dialog.window,
            "dialog": dialog,
            "notebook": getattr(dialog, "notebook", None),
            "variables": dialog.variables,
            "metadata": dialog.meta,
            "add_button": dialog.apply_button,
        }

    def edit_selected_operation(self) -> None:
        edge = self._selected_producer()
        typed_dialogs = {
            LayerCountInputDialog.operation_id: LayerCountInputDialog,
            AlloyCompositionModelInputDialog.operation_id: AlloyCompositionModelInputDialog,
        }
        dialog_type = typed_dialogs.get(edge.operation_id if edge is not None else "")
        if edge is None or dialog_type is None:
            super().edit_selected_operation()
            return

        def apply(parameters: dict[str, object], metadata: dict[str, str]) -> None:
            self.registry.get(edge.operation_id).validate(len(edge.source_nodes), parameters)
            updated = replace(
                edge,
                parameters=parameters,
                label=metadata["label"] or edge.operation_id,
            )
            candidate = DataFrameGraph(
                nodes=self.graph.nodes,
                edges={**self.graph.edges, edge.id: updated},
                views=self.graph.views,
            )
            candidate.validate(self.registry)
            self.graph = candidate
            self._invalidate_from_node(edge.target_node)
            self.refresh()
            self.select_edge(edge.id)
            self.status.set("Operation parameters updated; recalculate this branch")

        dialog = dialog_type(
            self.root,
            node_ids=self.graph.nodes,
            source_node=edge.source_nodes[0],
            columns=self._cached_columns(edge.source_nodes[0]),
            parameters=edge.parameters,
            edge_label=edge.label,
            on_apply=apply,
            editing=True,
        )
        self._last_edge_editor_controls = {
            "window": dialog.window,
            "dialog": dialog,
            "notebook": getattr(dialog, "notebook", None),
            "variables": dialog.variables,
            "label": dialog.meta["label"],
            "apply_button": dialog.apply_button,
        }

    def _prepare_opened_graph(self, graph: DataFrameGraph) -> DataFrameGraph:
        """Add prepared phase nodes before materialization caches are validated."""

        return migrate_phase_views_to_prepared_data(graph)

    def open_project_path(self, path: Path) -> None:
        super().open_project_path(path)
        self._install_prepared_renderer()

    def open_view(self, view_id: str) -> tk.Toplevel:
        """Materialize V3 phase-preparation declarations before opening a view."""

        migrated = migrate_phase_views_to_prepared_data(self.graph)
        if migrated is not self.graph:
            migrated.validate(self.registry)
            self.graph = migrated
            self.refresh()
        return super().open_view(view_id)

    def _update_window_title(self) -> None:
        filename = self.project_path.name if self.project_path is not None else "untitled.json"
        self.root.title(f"OnePiece Studio 3 — {filename}")

    def _figure_for_view(self, view_id: str) -> object:
        """Use the backend as V3's only DataFrame-to-figure boundary."""

        controller = getattr(self, "view_rendering", None)
        if controller is None:
            return self.session.renderer.render(self.graph, view_id)
        return controller.render(self.graph, view_id)

    def _reaction_profile_figure(self, *_args: object, **_kwargs: object) -> object:
        reject_legacy_scientific_renderer("_reaction_profile_figure")

    def _adsorbate_comparison_figure(self, *_args: object, **_kwargs: object) -> object:
        reject_legacy_scientific_renderer("_adsorbate_comparison_figure")

    def _phase_temperature_figure(self, *_args: object, **_kwargs: object) -> object:
        reject_legacy_scientific_renderer("_phase_temperature_figure")

    def _phase_fixed_temperature_figure(self, *_args: object, **_kwargs: object) -> object:
        reject_legacy_scientific_renderer("_phase_fixed_temperature_figure")
