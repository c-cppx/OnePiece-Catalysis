"""Thin Tk graph tracer for the strict OnePiece DataFrame workflow backend."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import queue
import re
import subprocess  # nosec B404 - argv-only local folder reveal after explicit UI click
import sys
import threading
import time
import tkinter as tk
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from tkinter import colorchooser, filedialog, messagebox, simpledialog, ttk
from uuid import uuid4

import pandas as pd

from onepiece.ase_analysis import LAYER_COUNT_DEFAULT_PARAMETERS
from onepiece.dataframe_graph import column_value_counts
from onepiece.dftdataframe_import import crawl_ui_root_to_frame
from onepiece.phase_diagrams import (
    build_fixed_temperature_phase_intervals,
    build_h2_h2o_temperature_phase_diagram,
    build_ordered_phase_boundaries,
    plot_fixed_temperature_phase_diagram,
    plot_h2_h2o_temperature_phase_diagram,
    plot_ordered_phase_boundaries,
)
from onepiece.sources import read_dataset_path
from onepiece.vasp import DEFAULT_VASP_VALENCE_ELECTRONS
from onepiece.workbench_v2 import (
    DEFAULT_PHASE_EXPRESSION_COLUMNS,
    DEFAULT_VIEW_COLUMNS,
    DEFAULT_XY_X_COLUMNS,
    OPERATION_CATEGORY_ORDER,
    REACTION_DIAGRAM_VIEW_DEFAULTS,
    DataFrameEdge,
    DataFrameExecutor,
    DataFrameGraph,
    DataFrameNode,
    FrameHandle,
    FrameSlice,
    GraphTrace,
    OperationSpec,
    ViewSpec,
    WorkspaceSession,
    graph_from_v2_payload,
    layered_canvas_layout,
    materialization_fingerprint,
    materialization_keys,
    migrate_v1_graph,
    onepiece_operation_registry,
    operation_guidance,
    read_asset_manifest,
    view_materialization_keys,
    workflow_networkx_graph,
    write_asset_manifest,
)
from onepiece.workbench_v2.safe_plotting import validate_plot_snippet
from onepiece_studio.branding import (
    TkStartupSplash,
    activate_tk_window,
    apply_tk_application_identity,
    apply_tk_window_icon,
)
from onepiece_studio.desktop_project import (
    LazySnapshotFrames,
    _write_snapshot_hdf,
    dataframe_snapshot_fingerprint,
    node_delta_inventory,
    read_node_delta,
    write_node_delta,
)

APPEND_SELECTED_ROW_DEFAULT_PARAMETERS = {
    "selector_column": "Name",
    "selector_value": "",
    "column_mapping": {},
    "literal_values": {},
    "position": "end",
}

COORDINATE_MATCHED_BADER_DEFAULT_PARAMETERS = {
    "structure_column": "struc",
    "coordinates_column": "acf_coordinates_A",
    "population_column": "integrated_electron_populations",
    "source_column": "charge_source_used",
    "required_source": "acf",
    "valence_electrons": dict(DEFAULT_VASP_VALENCE_ELECTRONS),
    "column_template": "average_{element}_Bader_charge_e",
}
MATERIALIZE_ACF_DEFAULT_PARAMETERS = {
    "path_column": "Path",
    "filename": "ACF.dat",
    "coordinates_column": "acf_coordinates_A",
    "population_column": "integrated_electron_populations",
    "source_column": "charge_source_used",
}

CANVAS_LAYOUT_LAYERED = "Layered (NetworkX)"
CANVAS_LAYOUT_STORED = "Stored positions"


def _operation_default_parameters(operation_id: str) -> dict[str, object]:
    defaults = dict(operation_guidance(operation_id).default_parameters)
    if operation_id == "atomic_information.apply_function":
        defaults.update(
            {
                "function": "average_absolute_ni_magnetic_moment_with_zn_neighbor",
                "output_column": "average_absolute_Ni_magnetic_moment_with_Zn_neighbor_muB",
                "structure_column": "struc",
                "neighbor_cutoff_A": 3.0,
            }
        )
        return defaults
    if operation_id == "structures.layer_count":
        defaults.update(LAYER_COUNT_DEFAULT_PARAMETERS)
        return defaults
    if operation_id == "rows.append_selected_row":
        defaults.update(APPEND_SELECTED_ROW_DEFAULT_PARAMETERS)
        return defaults
    if operation_id == "charges.element_average_bader_by_coordinates":
        defaults.update(
            {
                **COORDINATE_MATCHED_BADER_DEFAULT_PARAMETERS,
                "valence_electrons": dict(DEFAULT_VASP_VALENCE_ELECTRONS),
            }
        )
        return defaults
    if operation_id == "charges.materialize_acf":
        defaults.update(MATERIALIZE_ACF_DEFAULT_PARAMETERS)
    return defaults


def _composition_element_from_reference(label: object) -> str | None:
    match = re.search(r"%\s*([A-Z][a-z]?)\s*$", str(label))
    return match.group(1) if match else None


def _crawl_workspace_filename(paths: list[str] | tuple[str, ...]) -> str:
    """Return a dated, filesystem-safe workspace name for selected crawl roots."""

    folder_names = []
    for value in paths:
        name = Path(value).expanduser().name or "root"
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-._") or "folder"
        folder_names.append(safe_name)
    suffix = "_".join(folder_names) if folder_names else "crawl"
    stem = f"{date.today().isoformat()}_{suffix}"
    if len(stem) > 220:
        digest = hashlib.sha256(stem.encode("utf-8")).hexdigest()[:10]
        stem = f"{stem[:209]}_{digest}"
    return f"{stem}.json"


def _workbench_source_position(node_count: int) -> tuple[float, float]:
    """Match the legacy workbench's single vertical source lane."""

    return 80.0, 100.0 + node_count * 120.0


def _workbench_derived_position(
    nodes: dict[str, DataFrameNode], source_id: str
) -> tuple[float, float]:
    """Place a result to the right of its source using legacy collision spacing."""

    source = nodes[source_id]
    x, y = source.x + 340.0, source.y
    occupied = {(round(node.x), round(node.y)) for node in nodes.values()}
    while (round(x), round(y)) in occupied:
        y += 130.0
    return x, y


def _format_composition_phase_label(value: object, element: str) -> str:
    """Format a numeric alloy percentage for a temperature-phase legend."""

    match = re.fullmatch(
        r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(?:%\s*[A-Z][a-z]?)?\s*",
        str(value),
    )
    if match is None:
        return str(value)
    number = float(match.group(1))
    return f"{number:.1f} % {element}" if math.isfinite(number) else str(value)


@dataclass(slots=True)
class TableViewState:
    """Ephemeral table presentation state; never part of the workflow graph."""

    row_start: int = 0
    sort_column: str | None = None
    sort_ascending: bool = True
    filter_column: str | None = None
    filter_text: str = ""
    visible_columns: tuple[str, ...] | None = None


class _HoverHelp:
    """Small hover/focus explanation shared by configuration dialogs."""

    def __init__(self, widget: tk.Misc, text: str, explanation: tk.StringVar) -> None:
        self.widget = widget
        self.text = text
        self.explanation = explanation
        self.popup: tk.Toplevel | None = None
        widget.bind("<Enter>", self._show, add=True)
        widget.bind("<Leave>", self._hide, add=True)
        widget.bind("<FocusIn>", self._show, add=True)
        widget.bind("<FocusOut>", self._hide, add=True)

    def _show(self, _event: object | None = None) -> None:
        self.explanation.set(self.text)
        if self.popup is not None or not self.widget.winfo_exists():
            return
        x = self.widget.winfo_rootx() + 18
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        popup = tk.Toplevel(self.widget)
        popup.wm_overrideredirect(True)
        popup.wm_geometry(f"+{x}+{y}")
        ttk.Label(
            popup,
            text=self.text,
            padding=(8, 6),
            relief="solid",
            wraplength=430,
            justify="left",
        ).pack()
        self.popup = popup

    def _hide(self, _event: object | None = None) -> None:
        if self.popup is not None:
            self.popup.destroy()
            self.popup = None


def _validated_view_export_name(value: str) -> str:
    name = value.strip()
    if not name:
        raise ValueError("Choose a PDF filename for the saved graph")
    if "/" in name or "\\" in name or name in {".", ".."}:
        raise ValueError("The PDF filename must not contain a folder path")
    if Path(name).suffix and Path(name).suffix.lower() not in {".pdf", ".png"}:
        raise ValueError("The saved graph filename must use the .pdf extension")
    return str(Path(name).with_suffix(".pdf"))


def _view_export_name(view: object) -> str:
    parameters = dict(getattr(view, "parameters", {}))
    config = parameters.get("config")
    if isinstance(config, dict) and config.get("export_name"):
        return str(config["export_name"])
    if parameters.get("export_name"):
        return str(parameters["export_name"])
    return f"{getattr(view, 'id', 'saved_view')}.pdf"


def _is_plotly_figure(figure: object) -> bool:
    return figure.__class__.__module__.startswith("plotly.") and hasattr(figure, "write_image")


def _save_rendered_figure(
    figure: object,
    target: str | Path | io.BytesIO,
    *,
    file_format: str,
    dpi: int | None = None,
    tight: bool = False,
) -> None:
    """Export Matplotlib and Plotly figures through one V2 boundary."""

    if _is_plotly_figure(figure):
        scale = max(1.0, float(dpi or 100) / 100.0)
        if isinstance(target, io.BytesIO):
            target.write(figure.to_image(format=file_format, scale=scale))
        else:
            figure.write_image(str(target), format=file_format, scale=scale)
        return
    options: dict[str, object] = {"format": file_format}
    if dpi is not None:
        options["dpi"] = dpi
    if tight:
        options["bbox_inches"] = "tight"
    figure.savefig(target, **options)


def _plotly_png_snapshot(figure: object) -> bytes | None:
    """Rasterize a Plotly figure once for all Tk snapshot consumers."""

    if not _is_plotly_figure(figure):
        return None
    return bytes(figure.to_image(format="png", scale=1))


def _matplotlib_display_figure(figure: object, *, plotly_png: bytes | None = None) -> object:
    """Convert a Plotly figure to the immutable snapshot embedded by Tk."""

    if not _is_plotly_figure(figure):
        return figure
    from matplotlib.figure import Figure
    from PIL import Image

    stream = io.BytesIO(plotly_png or _plotly_png_snapshot(figure) or b"")
    with Image.open(stream) as source:
        image = source.convert("RGBA").copy()
    width, height = image.size
    snapshot = Figure(figsize=(width / 100, height / 100), dpi=100)
    axis = snapshot.add_axes((0, 0, 1, 1))
    axis.imshow(image)
    axis.set_axis_off()
    return snapshot




class DataFrameWorkbenchV2:
    """Render backend graph state without owning DataFrame transformations."""

    def __init__(self, root: tk.Tk, *, path: str | Path | None = None) -> None:
        self.root = root
        apply_tk_application_identity(self.root)
        apply_tk_window_icon(self.root)
        self.root.title("OnePiece — untitled.json")
        self.root.geometry("1280x780")
        self.registry = onepiece_operation_registry()
        self.graph = DataFrameGraph()
        self.session = WorkspaceSession(self.registry)
        self.executor = self.session.executor
        self.frame_access = self.session.access
        self.frame_queries = self.session.queries
        self.project_path: Path | None = None
        self.source_frames: dict[str, pd.DataFrame] | LazySnapshotFrames = {}
        self.selected_node: str | None = None
        self.selected_edge: str | None = None
        self._last_edge_editor_controls: dict[str, object] | None = None
        self._last_operation_dialog_controls: dict[str, object] | None = None
        self._run_events: queue.Queue[tuple[str, object]] = queue.Queue()
        self._run_thread: threading.Thread | None = None
        self._run_progress_window: tk.Toplevel | None = None
        self._run_progress_heading: ttk.Label | None = None
        self._run_progress_current = tk.StringVar(value="")
        self._run_progress_close_button: ttk.Button | None = None
        self._run_label = "Run all"
        self._run_target_node: str | None = None
        self._view_run_thread: threading.Thread | None = None
        self._profile_events: queue.Queue[tuple[str, object]] = queue.Queue()
        self._profile_thread: threading.Thread | None = None
        self._crawl_executor: ThreadPoolExecutor | None = None
        self._crawl_future: Future[list[tuple[Path, pd.DataFrame]]] | None = None
        self._crawl_paths: tuple[Path, ...] = ()
        self._crawl_merge_results = False
        self._crawl_save_path: Path | None = None
        self._crawl_replace_node_id: str | None = None
        self._last_crawl_dialog_controls: dict[str, object] | None = None
        self._last_visible_columns_dialog_controls: dict[str, object] | None = None
        self._crawl_progress_events: queue.Queue[tuple[str, object]] = queue.Queue()
        self._crawl_progress_window: tk.Toplevel | None = None
        self._crawl_progress_heading = tk.StringVar(value="")
        self._crawl_progress_detail = tk.StringVar(value="")
        self._crawl_progress_value = tk.DoubleVar(value=0.0)
        self._crawl_progress_close_button: ttk.Button | None = None
        self._export_views_after_run = False
        self._view_canvases: list[object] = []
        self._rendered_view_cache: dict[str, tuple[str, object, bytes | None]] = {}
        self._graph_gallery_images: dict[str, object] = {}
        self._graph_gallery_preview_labels: dict[str, ttk.Label] = {}
        self._last_exported_graphs: dict[str, tuple[str, str]] = {}
        self._loaded_graph_files: dict[str, tuple[Path, Path]] = {}
        self._node_delta_files: dict[str, Path] = {}
        self._valid_cached_nodes: set[str] = set()
        self._materialization_keys: dict[str, str] = {}
        self._root_fingerprints: dict[str, str] = {}
        self._table_handle: FrameHandle | None = None
        self._table_window_size = 0
        self._table_view_total_rows = 0
        self._table_scroll_remainder = 0.0
        self._table_resize_after: str | None = None
        self._table_load_after: str | None = None
        self._table_view_states: dict[str, TableViewState] = {}
        self._find_text = ""
        self._find_matches: list[str] = []
        self._find_cursor = -1
        self._active_table_cell: tuple[str, int] | None = None
        self._scroll_routes: dict[str, tuple[object | None, object | None]] = {}
        self._scroll_remainders: dict[tuple[str, str], float] = {}
        self._last_view_controls: dict[str, object] | None = None
        self._view_controls_by_id: dict[str, dict[str, object]] = {}
        self._last_figure_controls: dict[str, object] | None = None
        self._last_run_trace_refresh = 0.0
        self._run_trace_dirty = False
        self._canvas_content_bounds = (0.0, 0.0, 1200.0, 700.0)
        self._last_embedded_export_controls: dict[str, object] | None = None
        self._open_view_windows: dict[str, tk.Toplevel] = {}
        self._canvas_zoom = 1.0
        self.canvas_zoom_text = tk.StringVar(value="100%")
        self.canvas_layout_mode = tk.StringVar(value=CANVAS_LAYOUT_LAYERED)
        self._layered_position_overrides: dict[str, tuple[float, float]] = {}
        self._layered_layout_cache_key: tuple[object, ...] | None = None
        self._layered_layout_cache: dict[str, tuple[float, float]] = {}
        self._drag_node_id: str | None = None
        self._drag_last: tuple[int, int] | None = None
        self.progress = tk.DoubleVar(value=0.0)
        self.progress_text = tk.StringVar(value="Ready")
        self.status = tk.StringVar(value="Open a V1 workspace to inspect its V2 graph conversion")
        self._build_ui()
        if path is not None:
            self.open_project_path(Path(path))
        else:
            self.refresh()

    def _update_window_title(self) -> None:
        filename = self.project_path.name if self.project_path is not None else "untitled.json"
        self.root.title(f"OnePiece — {filename}")

    def _build_ui(self) -> None:
        menu = tk.Menu(self.root)
        file_menu = tk.Menu(menu, tearoff=False)
        file_menu.add_command(label="Open workspace…", command=self.open_project)
        file_menu.add_command(label="Add source DataFrame…", command=self.add_source)
        file_menu.add_command(label="Crawl folder…", command=self.choose_crawl_folder)
        file_menu.add_command(
            label="Replace selected root from crawl…",
            command=self.choose_root_replacement_folder,
        )
        file_menu.add_separator()
        file_menu.add_command(label="Save as V2…", command=self.save_project)
        file_menu.add_command(label="Export selected DataFrame…", command=self.export_selected)
        file_menu.add_command(
            label="Export selected node data…",
            command=self.export_selected_calculation_bundle,
        )
        file_menu.add_command(label="Export visible table…", command=self.export_visible_table)
        menu.add_cascade(label="File", menu=file_menu)
        edit_menu = tk.Menu(menu, tearoff=False)
        edit_menu.add_command(label="Copy cell", command=self.copy_selected_cell)
        edit_menu.add_command(label="Copy selected rows", command=self.copy_selected_rows)
        edit_menu.add_command(label="Copy visible table", command=self.copy_visible_table)
        edit_menu.add_separator()
        edit_menu.add_command(label="Select all visible rows", command=self.select_all_rows)
        edit_menu.add_command(label="Find…", command=self.find_in_table)
        edit_menu.add_command(label="Find next", command=self.find_next)
        edit_menu.add_separator()
        edit_menu.add_command(label="Reset table sorting", command=self.reset_table_sort)
        edit_menu.add_command(label="Fit column widths", command=self.auto_fit_columns)
        menu.add_cascade(label="Edit", menu=edit_menu)
        workflow_menu = tk.Menu(menu, tearoff=False)
        workflow_menu.add_command(label="Add operation…", command=self.add_operation)
        workflow_menu.add_command(
            label="Create gas reference table…",
            command=lambda: self.create_reference_table_wizard("gas"),
        )
        workflow_menu.add_command(
            label="Create bulk reference table…",
            command=lambda: self.create_reference_table_wizard("bulk"),
        )
        workflow_menu.add_command(label="Validate graph", command=self.refresh)
        workflow_menu.add_separator()
        workflow_menu.add_command(label="Run all", command=self.run_all)
        workflow_menu.add_command(label="Export all graphs", command=self.run_all_graphs)
        menu.add_cascade(label="Workflow", menu=workflow_menu)
        view_menu = tk.Menu(menu, tearoff=False)
        view_menu.add_command(label="Pie chart…", command=self.open_pie_chart)
        view_menu.add_command(label="X vs Y plot…", command=lambda: self.create_view("xy"))
        view_menu.add_command(
            label="Reaction diagram…",
            command=lambda: self.create_view("reaction_diagram"),
        )
        view_menu.add_command(
            label="Adsorbate reaction profile…",
            command=lambda: self.create_view("reaction_profile"),
        )
        view_menu.add_command(
            label="Value per category…",
            command=lambda: self.create_view("value_per_category"),
        )
        view_menu.add_command(
            label="Reaction-state bump chart…",
            command=lambda: self.create_view("adsorption_bump"),
        )
        view_menu.add_command(
            label="Reaction-state waterfall…",
            command=lambda: self.create_view("adsorption_waterfall"),
        )
        view_menu.add_command(
            label="DataFrame difference waterfall…",
            command=lambda: self.create_view("dataframe_difference_waterfall"),
        )
        view_menu.add_command(
            label="Methanol - Phase Diagram…",
            command=lambda: self.create_view("phase_temperature"),
        )
        view_menu.add_command(
            label="Methanol - Phase diagram at T…",
            command=lambda: self.create_view("phase_fixed_temperature"),
        )
        view_menu.add_command(
            label="Other operating conditions…",
            command=self.create_operating_conditions_view,
        )
        view_menu.add_separator()
        view_menu.add_command(label="Open selected saved graph", command=self.open_selected_view)
        view_menu.add_command(label="Fit node canvas", command=self.fit_canvas)
        menu.add_cascade(label="View", menu=view_menu)
        self.root.configure(menu=menu)

        toolbar = ttk.Frame(self.root, padding=(10, 8))
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Open project", command=self.open_project).pack(side="left")
        ttk.Button(toolbar, text="Open DataFrame", command=self.add_source).pack(
            side="left", padx=(8, 0)
        )
        ttk.Button(
            toolbar,
            text="Replace root…",
            command=self.choose_root_replacement_folder,
        ).pack(side="left", padx=(8, 0))
        ttk.Button(toolbar, text="Transform DataFrame…", command=self.add_operation).pack(
            side="left", padx=(8, 0)
        )
        templates = ttk.Menubutton(toolbar, text="Templates")
        template_menu = tk.Menu(templates, tearoff=False)
        template_menu.add_command(
            label="Adsorption-energy column template",
            command=lambda: self.add_operation(
                "columns.calculate",
                {
                    "expressions": {
                        "adsorption_energy": (
                            "E_adsorbed - E_clean - n_adsorbate * @reference_energy"
                        )
                    },
                    "variables": {"reference_energy": 0.0},
                },
            ),
        )
        template_menu.add_command(
            label="Alloy-formation column template",
            command=lambda: self.add_operation(
                "columns.calculate",
                {
                    "expressions": {"formation_energy": "E_total - n_A * @mu_A - n_B * @mu_B"},
                    "variables": {"mu_A": 0.0, "mu_B": 0.0},
                },
            ),
        )
        template_menu.add_separator()
        template_menu.add_command(
            label="Append one selected row",
            command=lambda: self.add_operation(
                "rows.append_selected_row",
                dict(APPEND_SELECTED_ROW_DEFAULT_PARAMETERS),
            ),
        )
        template_menu.add_separator()
        for label, operation_id in (
            ("Slab layer-count column", "structures.layer_count"),
            ("Select elemental bulk references", "references.elemental_reservoirs"),
            ("Select pure cluster references", "references.pure_cluster_candidates"),
            ("Assign clean surface references from Name", "references.surface_names"),
            ("Select ZnO and Ga2O3 reservoirs", "references.oxide_reservoirs"),
            ("Bulk alloy formation + references", "energy.bulk_alloy_formation"),
            ("Cluster alloy formation + references", "energy.cluster_alloy_formation"),
            ("Oxide-buffered surface-alloy SymPy energy", "energy.surface_alloying_symbolic"),
            ("Evaluate SymPy expression", "expressions.evaluate_symbol"),
        ):
            command = (
                (lambda: self.create_reference_table_wizard("bulk"))
                if operation_id == "references.elemental_reservoirs"
                else (lambda selected=operation_id: self.add_operation(selected))
            )
            template_menu.add_command(
                label=label,
                command=command,
                state="normal" if operation_id in self.registry else "disabled",
            )
        templates.configure(menu=template_menu)
        templates.pack(side="left", padx=(8, 0))
        ttk.Button(toolbar, text="Preview", command=self.preview_selected_operation).pack(
            side="left", padx=(8, 0)
        )
        ttk.Button(toolbar, text="Validate", command=self.refresh).pack(side="left", padx=(8, 0))
        self.run_button = ttk.Button(toolbar, text="Run all", command=self.run_all)
        self.run_button.pack(side="left", padx=(8, 0))
        self.run_graphs_button = ttk.Button(
            toolbar, text="Export all graphs", command=self.run_all_graphs
        )
        self.run_graphs_button.pack(side="left", padx=(8, 0))
        ttk.Button(toolbar, text="Save as V2…", command=self.save_project).pack(
            side="left", padx=(8, 0)
        )
        ttk.Button(toolbar, text="Export", command=self.export_selected).pack(
            side="left", padx=(8, 0)
        )

        vertical = ttk.Panedwindow(self.root, orient="vertical")
        vertical.pack(fill="both", expand=True)
        upper = ttk.Panedwindow(vertical, orient="horizontal")
        self._upper_panes = upper
        lower = ttk.Frame(vertical)
        vertical.add(upper, weight=3)
        vertical.add(lower, weight=2)

        palette = ttk.Frame(upper, padding=8)
        upper.add(palette, weight=1)
        ttk.Label(palette, text="DataFrames", font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
        self.node_list = tk.Listbox(palette, exportselection=False, height=10)
        self.node_list.pack(fill="x", pady=(5, 12))
        self.node_list.bind("<<ListboxSelect>>", self._node_list_selected)
        self._register_scroll_route(self.node_list, self.node_list, self.node_list)
        ttk.Label(palette, text="Operations", font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
        self.operation_list = ttk.Treeview(palette, show="tree", selectmode="browse")
        self._operation_tree_ids: dict[str, str] = {}
        self.operation_help = tk.StringVar(
            value="Hover over an operation to see its required columns."
        )
        specs_by_category = {
            category: sorted(
                (spec for spec in self.registry.specs() if spec.category == category),
                key=lambda item: item.title.casefold(),
            )
            for category in OPERATION_CATEGORY_ORDER
        }
        for category in OPERATION_CATEGORY_ORDER:
            specs = specs_by_category[category]
            if not specs:
                continue
            category_id = f"category::{category}"
            self.operation_list.insert("", "end", iid=category_id, text=category, open=True)
            for spec in specs:
                item_id = f"operation::{spec.id}"
                self.operation_list.insert(category_id, "end", iid=item_id, text=spec.title)
                self._operation_tree_ids[item_id] = spec.id
        self.operation_list.pack(fill="both", expand=True, pady=5)
        self.operation_list.bind("<Double-Button-1>", self._operation_list_activated)

        def show_operation_requirements(event: tk.Event[tk.Misc]) -> None:
            item_id = self.operation_list.identify_row(event.y)
            operation_id = self._operation_tree_ids.get(item_id)
            if operation_id is None:
                self.operation_help.set("Hover over an operation to see its required columns.")
                return
            self.operation_help.set(self._operation_requirement_text(operation_id))

        self.operation_list.bind("<Motion>", show_operation_requirements, add=True)
        self._register_scroll_route(self.operation_list, self.operation_list, self.operation_list)
        ttk.Label(
            palette,
            textvariable=self.operation_help,
            foreground="#475569",
            wraplength=250,
            justify="left",
        ).pack(fill="x", pady=(0, 4))
        ttk.Button(
            palette, text="Add selected operation", command=self._add_palette_operation
        ).pack(fill="x", pady=(4, 0))

        centre = ttk.Frame(upper)
        upper.add(centre, weight=5)
        self.workspace_tabs = ttk.Notebook(centre)
        self.workspace_tabs.pack(fill="both", expand=True)
        nodes_tab = ttk.Frame(self.workspace_tabs)
        graphs_tab = ttk.Frame(self.workspace_tabs)
        self.workspace_tabs.add(nodes_tab, text="Nodes")
        self.workspace_tabs.add(graphs_tab, text="Graphs")

        canvas_bar = ttk.Frame(nodes_tab, padding=(4, 2))
        canvas_bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Label(canvas_bar, text="DataFrame workflow").pack(side="left")
        ttk.Label(canvas_bar, text="NetworkX optimized", foreground="#64748b").pack(
            side="left", padx=(12, 0)
        )
        ttk.Button(canvas_bar, text="Fit", width=4, command=self.fit_canvas).pack(side="right")
        ttk.Button(canvas_bar, text="+", width=3, command=self.zoom_in).pack(side="right")
        ttk.Button(
            canvas_bar,
            textvariable=self.canvas_zoom_text,
            width=6,
            command=self.reset_canvas_zoom,
        ).pack(side="right", padx=3)
        ttk.Button(canvas_bar, text="−", width=3, command=self.zoom_out).pack(side="right")

        self.canvas = tk.Canvas(nodes_tab, background="#f8fafc", highlightthickness=0)
        xbar = ttk.Scrollbar(nodes_tab, orient="horizontal", command=self._canvas_xview)
        ybar = ttk.Scrollbar(nodes_tab, orient="vertical", command=self._canvas_yview)
        self.canvas.configure(xscrollcommand=xbar.set, yscrollcommand=ybar.set)
        self.canvas.bind("<MouseWheel>", self._canvas_scroll_vertical)
        self.canvas.bind("<Shift-MouseWheel>", self._canvas_scroll_horizontal)
        self.canvas.bind("<Button-4>", self._canvas_scroll_vertical)
        self.canvas.bind("<Button-5>", self._canvas_scroll_vertical)
        self.canvas.bind("<Shift-Button-4>", self._canvas_scroll_horizontal)
        self.canvas.bind("<Shift-Button-5>", self._canvas_scroll_horizontal)
        self.canvas.bind("<ButtonPress-2>", self._canvas_pan_start)
        self.canvas.bind("<B2-Motion>", self._canvas_pan_move)
        self.canvas.bind("<Control-MouseWheel>", self._canvas_zoom_wheel)
        self.canvas.bind("<Command-MouseWheel>", self._canvas_zoom_wheel)
        self.canvas.bind("<Control-Button-4>", self._canvas_zoom_wheel)
        self.canvas.bind("<Control-Button-5>", self._canvas_zoom_wheel)
        self._native_magnify_bound = False
        if sys.platform == "darwin":
            try:
                self.canvas.bind("<Magnify>", self._canvas_magnify)
            except tk.TclError:
                pass
            else:
                self._native_magnify_bound = True
        self.canvas.bind("<Configure>", lambda _event: None)
        self.canvas.bind("<Button-1>", self._canvas_background_clicked, add=True)
        self.canvas.grid(row=1, column=0, sticky="nsew")
        ybar.grid(row=1, column=1, sticky="ns")
        xbar.grid(row=2, column=0, sticky="ew")
        nodes_tab.rowconfigure(1, weight=1)
        nodes_tab.columnconfigure(0, weight=1)

        graph_tools = ttk.Frame(graphs_tab, padding=8)
        graph_tools.pack(fill="x")
        ttk.Label(
            graph_tools, text="Saved graph visualizations", font=("TkDefaultFont", 11, "bold")
        ).pack(side="left")
        ttk.Button(graph_tools, text="Open", command=self.open_selected_view).pack(side="right")
        self.graph_list = ttk.Treeview(
            graphs_tab,
            columns=("type", "sources", "file"),
            show="tree headings",
            selectmode="browse",
        )
        self.graph_list.heading("#0", text="Graph")
        self.graph_list.heading("type", text="Type")
        self.graph_list.heading("sources", text="DataFrame sources")
        self.graph_list.heading("file", text="Export filename")
        self.graph_list.column("#0", width=260)
        self.graph_list.column("type", width=170)
        self.graph_list.column("sources", width=280)
        self.graph_list.column("file", width=260)
        self.graph_list.bind("<Double-Button-1>", lambda _event: self.open_selected_view())
        self.graph_list.bind("<<TreeviewSelect>>", self._graph_list_selected)
        self.graph_gallery_canvas = tk.Canvas(
            graphs_tab,
            background="#f8fafc",
            highlightthickness=0,
            yscrollincrement=32,
        )
        graph_y = ttk.Scrollbar(
            graphs_tab, orient="vertical", command=self.graph_gallery_canvas.yview
        )
        self.graph_gallery_canvas.configure(yscrollcommand=graph_y.set)
        self.graph_gallery_canvas.pack(side="left", fill="both", expand=True)
        graph_y.pack(side="right", fill="y")
        self.graph_gallery_content = ttk.Frame(self.graph_gallery_canvas, padding=(18, 14))
        self._graph_gallery_window = self.graph_gallery_canvas.create_window(
            (0, 0), window=self.graph_gallery_content, anchor="nw"
        )
        self.graph_gallery_content.bind(
            "<Configure>",
            lambda _event: self.graph_gallery_canvas.configure(
                scrollregion=self.graph_gallery_canvas.bbox("all")
            ),
        )
        self.graph_gallery_canvas.bind(
            "<Configure>",
            lambda event: self.graph_gallery_canvas.itemconfigure(
                self._graph_gallery_window, width=event.width
            ),
        )
        self._register_scroll_route(
            self.graph_gallery_canvas,
            self.graph_gallery_canvas,
            self.graph_gallery_canvas,
        )
        self._register_scroll_route(
            self.graph_gallery_content,
            self.graph_gallery_canvas,
            self.graph_gallery_canvas,
        )

        inspector = ttk.Frame(upper, padding=8)
        self.inspector = inspector
        upper.add(inspector, weight=1)
        self._inspector_visible = True
        self.inspector_title = ttk.Label(
            inspector, text="Nothing selected", font=("TkDefaultFont", 11, "bold")
        )
        self.inspector_title.pack(anchor="w")
        self.inspector_text = tk.Text(inspector, width=34, height=18, wrap="word", state="disabled")
        self.inspector_text.pack(fill="both", expand=True, pady=(6, 8))
        self._register_scroll_route(self.inspector_text, self.inspector_text, self.inspector_text)
        self.transform_selected_button = ttk.Button(
            inspector, text="Transform DataFrame…", command=self.add_operation
        )
        self.transform_selected_button.pack(fill="x")
        self.create_atomic_frame_button = ttk.Button(
            inspector,
            text="Create AtomicFrame",
            command=self.create_or_open_atomic_frame,
        )
        self.run_until_button = ttk.Button(
            inspector, text="Run until here", command=self.run_until_selected
        )
        self.run_until_button.pack(fill="x", pady=(4, 0))
        self.preview_operation_button = ttk.Button(
            inspector,
            text="Preview changes",
            command=self.preview_selected_operation,
        )
        self.preview_operation_button.pack(fill="x", pady=(4, 0))
        self.edit_operation_button = ttk.Button(
            inspector,
            text="Edit operation parameters…",
            command=self.edit_selected_operation,
        )
        self.edit_operation_button.pack(fill="x", pady=(4, 0))
        self.change_inputs_button = ttk.Button(
            inspector,
            text="Change input DataFrame(s)…",
            command=self.change_selected_operation_inputs,
        )
        self.change_inputs_button.pack(fill="x", pady=(4, 0))
        self.delete_operation_button = ttk.Button(
            inspector,
            text="Delete transformation",
            command=self.delete_selected_operation,
        )
        self.delete_operation_button.pack(fill="x", pady=(4, 0))
        self.rename_selected_button = ttk.Button(
            inspector, text="Rename DataFrame…", command=self.rename_selected
        )
        self.rename_selected_button.pack(fill="x", pady=(4, 0))
        self.export_selected_button = ttk.Button(
            inspector, text="Export DataFrame…", command=self.export_selected
        )
        self.export_selected_button.pack(fill="x", pady=(4, 0))
        self.export_all_structures_button = ttk.Button(
            inspector,
            text="Export all structures",
            command=self.export_all_structures,
        )
        self.export_all_structures_button.pack(fill="x", pady=(4, 0))
        self.export_calculation_bundle_button = ttk.Button(
            inspector,
            text="Export selected node data…",
            command=self.export_selected_calculation_bundle,
        )
        self.export_calculation_bundle_button.pack(fill="x", pady=(4, 0))
        self.open_saved_graph_button = ttk.Button(
            inspector, text="Open saved graph", command=self.open_selected_view
        )
        self.open_saved_graph_button.pack(fill="x", pady=(12, 0))
        self._inspector_action_buttons = (
            self.transform_selected_button,
            self.create_atomic_frame_button,
            self.run_until_button,
            self.preview_operation_button,
            self.edit_operation_button,
            self.change_inputs_button,
            self.delete_operation_button,
            self.rename_selected_button,
            self.export_selected_button,
            self.export_all_structures_button,
            self.export_calculation_bundle_button,
            self.open_saved_graph_button,
        )
        self._collapse_inspector()

        details = ttk.Notebook(lower)
        self.details_notebook = details
        details.pack(fill="both", expand=True)
        table_tab = ttk.Frame(details)
        self.table_tab = table_tab
        schema_tab = ttk.Frame(details)
        history_tab = ttk.Frame(details)
        network_tab = ttk.Frame(details)
        self.network_tab = network_tab
        diagnostics_tab = ttk.Frame(details)
        details.add(table_tab, text="Table")
        details.add(schema_tab, text="Schema")
        details.add(history_tab, text="History")
        details.add(network_tab, text="NetworkX")
        details.add(diagnostics_tab, text="Diagnostics")
        details.bind("<<NotebookTabChanged>>", self._details_tab_changed)
        table_view_bar = ttk.Frame(table_tab, padding=(6, 4))
        table_view_bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Label(table_view_bar, text="View only", foreground="#64748b").pack(side="left")
        self.table_filter_column = tk.StringVar()
        self.table_filter_column_selector = ttk.Combobox(
            table_view_bar,
            textvariable=self.table_filter_column,
            state="readonly",
            width=22,
        )
        self.table_filter_column_selector.pack(side="left", padx=(10, 4))
        self.table_filter_text = tk.StringVar()
        table_filter_entry = ttk.Entry(
            table_view_bar, textvariable=self.table_filter_text, width=24
        )
        table_filter_entry.pack(side="left", padx=4)
        table_filter_entry.bind("<Return>", lambda _event: self._apply_table_view_filter())
        self.table_filter_button = ttk.Button(
            table_view_bar,
            text="Apply filter",
            command=self._apply_table_view_filter,
            state="disabled",
        )
        self.table_filter_button.pack(side="left", padx=4)
        self.table_clear_view_button = ttk.Button(
            table_view_bar, text="Clear view", command=self._clear_table_view_state
        )
        self.table_clear_view_button.configure(state="disabled")
        self.table_clear_view_button.pack(side="left", padx=4)
        self.table_profile_button = ttk.Button(
            table_view_bar,
            text="Profile column",
            command=self._profile_table_column,
            state="disabled",
        )
        self.table_profile_button.pack(side="left", padx=4)
        self.table_columns_button = ttk.Button(
            table_view_bar,
            text="Columns…",
            command=self.choose_visible_columns,
            state="disabled",
        )
        self.table_columns_button.pack(side="left", padx=4)
        self.table_view_status = tk.StringVar(value="Select a DataFrame")
        ttk.Label(
            table_view_bar,
            textvariable=self.table_view_status,
            foreground="#475569",
        ).pack(side="left", padx=(10, 0))
        self.table = ttk.Treeview(table_tab, show="headings", selectmode="extended")
        table_y = ttk.Scrollbar(table_tab, orient="vertical", command=self._table_yview)
        table_x = ttk.Scrollbar(table_tab, orient="horizontal", command=self.table.xview)
        self.table_y_scrollbar = table_y
        self.table.configure(xscrollcommand=table_x.set)
        self.table.bind("<Configure>", self._table_resized)
        self.table.bind("<Button-1>", self._select_table_cell, add=True)
        self.table.bind("<Button-3>", self._show_table_context_menu)
        self.table.bind("<Control-Button-1>", self._show_table_context_menu)
        self.table.bind("<MouseWheel>", self._table_mousewheel)
        self.table.bind("<Shift-MouseWheel>", self._table_horizontal_mousewheel)
        self.table.bind("<Button-4>", self._table_mousewheel)
        self.table.bind("<Button-5>", self._table_mousewheel)
        self.table.bind("<Shift-Button-4>", self._table_horizontal_mousewheel)
        self.table.bind("<Shift-Button-5>", self._table_horizontal_mousewheel)
        self.root.bind("<Command-c>", lambda _event: self.copy_selected_cell())
        self.root.bind("<Control-c>", lambda _event: self.copy_selected_cell())
        self.root.bind("<Command-a>", lambda _event: self.select_all_rows())
        self.root.bind("<Control-a>", lambda _event: self.select_all_rows())
        self.root.bind("<Command-f>", lambda _event: self.find_in_table())
        self.root.bind("<Control-f>", lambda _event: self.find_in_table())
        self.table.bind("<Prior>", lambda _event: self._table_scroll_pages(-1))
        self.table.bind("<Next>", lambda _event: self._table_scroll_pages(1))
        self.table.bind("<Home>", lambda _event: self._table_move_to_row(0))
        self.table.bind("<End>", lambda _event: self._table_move_to_end())
        self._register_scroll_route(self.table, self.table, None, bind_direct=False)
        self.table.grid(row=1, column=0, sticky="nsew")
        table_y.grid(row=1, column=1, sticky="ns")
        table_x.grid(row=2, column=0, sticky="ew")
        self.table_summary = ttk.Label(
            table_tab, text="Select a materialized DataFrame", padding=(6, 4)
        )
        self.table_summary.grid(row=3, column=0, sticky="w")
        table_tab.rowconfigure(1, weight=1)
        table_tab.columnconfigure(0, weight=1)
        self.schema_text = tk.Text(schema_tab, state="disabled", wrap="none")
        self.schema_text.pack(fill="both", expand=True)
        self._register_scroll_route(self.schema_text, self.schema_text, self.schema_text)
        self.history_text = tk.Text(history_tab, state="disabled", wrap="word")
        self.history_text.pack(fill="both", expand=True)
        self._register_scroll_route(self.history_text, self.history_text, self.history_text)
        self.networkx_text = tk.Text(network_tab, state="disabled", wrap="word")
        self.networkx_text.pack(fill="both", expand=True)
        self._register_scroll_route(self.networkx_text, self.networkx_text, self.networkx_text)
        ttk.Label(
            diagnostics_tab, text="Validation and migration diagnostics", padding=(6, 4)
        ).pack(anchor="w")
        self.issues = tk.Text(diagnostics_tab, height=8, wrap="word", state="disabled")
        self.issues.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        self._register_scroll_route(self.issues, self.issues, self.issues)

        self.root.bind_all("<MouseWheel>", self._global_scroll_vertical, add="+")
        self.root.bind_all("<Shift-MouseWheel>", self._global_scroll_horizontal, add="+")
        self.root.bind_all("<Button-4>", self._global_scroll_vertical, add="+")
        self.root.bind_all("<Button-5>", self._global_scroll_vertical, add="+")
        self.root.bind_all("<Shift-Button-4>", self._global_scroll_horizontal, add="+")
        self.root.bind_all("<Shift-Button-5>", self._global_scroll_horizontal, add="+")

        status_frame = ttk.Frame(self.root, padding=(8, 4), relief="sunken")
        status_frame.pack(side="bottom", fill="x")
        ttk.Label(status_frame, textvariable=self.status).pack(side="left", fill="x", expand=True)
        ttk.Label(status_frame, textvariable=self.progress_text).pack(side="right", padx=(8, 0))
        ttk.Progressbar(status_frame, variable=self.progress, maximum=100, length=180).pack(
            side="right", padx=(8, 0)
        )

    def open_project(self) -> None:
        selected = filedialog.askopenfilename(
            parent=self.root,
            filetypes=[("OnePiece workbench", "*.json"), ("JSON", "*.json")],
        )
        if selected:
            self.open_project_path(Path(selected))

    def _prepare_opened_graph(self, graph: DataFrameGraph) -> DataFrameGraph:
        """Return the graph used for validation and materialization-cache checks."""

        return graph

    def open_project_path(self, path: Path) -> None:
        try:
            resolved = path.expanduser().resolve()
            payload = json.loads(resolved.read_text(encoding="utf-8"))
            if payload.get("format") == "onepiece-dataframe-workbench-v2":
                graph = graph_from_v2_payload(payload)
                warnings: tuple[str, ...] = ()
            else:
                migration = migrate_v1_graph(payload)
                graph = migration.graph
                warnings = migration.warnings
            graph = self._prepare_opened_graph(graph)
            graph.validate(self.registry)
            data_path = resolved.parent / str(payload["data_file"])
            expected = payload.get("data_sha256")
            if expected and hashlib.sha256(data_path.read_bytes()).hexdigest() != expected:
                raise ValueError("Project HDF checksum mismatch")
            root_nodes = tuple(payload.get("snapshot_nodes", ())) or tuple(
                node.id for node in graph.nodes.values() if node.is_root
            )
            declared_cached_nodes = tuple(
                node_id
                for node_id in payload.get("materialized_nodes", ())
                if node_id in graph.nodes and not graph.nodes[node_id].is_root
            )
            roots_only = LazySnapshotFrames(data_path, root_nodes)
            root_fingerprints = {
                node_id: dataframe_snapshot_fingerprint(roots_only[node_id])
                for node_id in root_nodes
            }
            current_keys = materialization_keys(graph, self.registry, root_fingerprints)
            cache_directory = resolved.with_suffix(".node-cache")
            delta_inventory = node_delta_inventory(cache_directory)
            conventional_manifest = resolved.with_suffix(".materializations.txt")
            manifest_name = payload.get("asset_manifest_file") or (
                conventional_manifest.name if conventional_manifest.is_file() else None
            )
            asset_manifest = (
                read_asset_manifest(resolved.parent / str(manifest_name))
                if manifest_name
                else {"dataframe": {}, "edge": {}, "graph": {}}
            )
            saved_keys = {
                str(node_id): str(value)
                for node_id, value in dict(payload.get("materialization_keys", {})).items()
            }
            manifest_dataframe_keys = {
                node_id: fields[-1] for node_id, fields in asset_manifest["dataframe"].items()
            }
            manifest_edge_keys = {
                edge_id: fields[-1] for edge_id, fields in asset_manifest["edge"].items()
            }
            producers = {edge.target_node: edge for edge in graph.edges.values()}

            def manifest_lineage_matches(node_id: str) -> bool:
                if not manifest_edge_keys:
                    return True
                pending = [node_id]
                checked: set[str] = set()
                while pending:
                    current_node = pending.pop()
                    edge = producers.get(current_node)
                    if edge is None or edge.id in checked:
                        continue
                    checked.add(edge.id)
                    if manifest_edge_keys.get(edge.id) != current_keys.get(edge.target_node):
                        return False
                    pending.extend(edge.source_nodes)
                return True

            cache_candidates = tuple(dict.fromkeys((*declared_cached_nodes, *delta_inventory)))
            if saved_keys or manifest_dataframe_keys or delta_inventory:
                cached_nodes = tuple(
                    node_id
                    for node_id in cache_candidates
                    if node_id in graph.nodes
                    if (
                        (
                            delta_inventory[node_id][1]
                            if node_id in delta_inventory
                            else manifest_dataframe_keys.get(node_id, saved_keys.get(node_id))
                        )
                        == current_keys.get(node_id)
                        and (
                            node_id not in producers
                            or manifest_edge_keys.get(
                                producers[node_id].id, saved_keys.get(node_id)
                            )
                            == current_keys.get(node_id)
                        )
                        and manifest_lineage_matches(node_id)
                    )
                )
                rejected = sorted(set(cache_candidates) - set(cached_nodes))
                if rejected:
                    warnings = (
                        *warnings,
                        f"Ignored {len(rejected)} stale derived DataFrame(s); their edge or input materialization changed.",
                    )
            else:
                saved_fingerprint = payload.get("materialization_fingerprint")
                current_fingerprint = materialization_fingerprint(graph, self.registry)
                cached_nodes = (
                    declared_cached_nodes if saved_fingerprint == current_fingerprint else ()
                )
                if declared_cached_nodes and not cached_nodes:
                    warnings = (
                        *warnings,
                        "Saved derived DataFrames were not loaded because the graph operation fingerprint changed.",
                    )
            saved_nodes = tuple(
                dict.fromkeys(
                    (
                        *root_nodes,
                        *(node_id for node_id in cached_nodes if node_id in declared_cached_nodes),
                    )
                )
            )
            source_frames = LazySnapshotFrames(data_path, saved_nodes)
            loaded_graph_files: dict[str, tuple[Path, Path]] = {}
            if manifest_name:
                current_view_keys = view_materialization_keys(graph, current_keys)
                for view_id, fields in asset_manifest["graph"].items():
                    if view_id not in graph.views:
                        continue
                    pdf_name, preview_name, saved_view_key = fields
                    pdf_path = resolved.parent / pdf_name
                    preview_path = resolved.parent / preview_name
                    if (
                        saved_view_key == current_view_keys.get(view_id)
                        and pdf_path.is_file()
                        and preview_path.is_file()
                    ):
                        loaded_graph_files[view_id] = (pdf_path, preview_path)
        except Exception as exc:
            messagebox.showerror("Could not open workspace", str(exc), parent=self.root)
            return
        self.graph = graph
        self._rendered_view_cache.clear()
        self._table_view_states.clear()
        self.source_frames = source_frames
        self._node_delta_files = {
            node_id: delta_inventory[node_id][0]
            for node_id in cached_nodes
            if node_id in delta_inventory
        }
        self._valid_cached_nodes = set(cached_nodes)
        self._materialization_keys = current_keys
        self._root_fingerprints = root_fingerprints
        self.session.close()
        self.session = WorkspaceSession(
            self.registry,
            cache_directory=resolved.with_suffix(".display-cache"),
            frame_loader=self._load_cached_frame,
        )
        self.executor = self.session.executor
        self.frame_access = self.session.access
        self.frame_queries = self.session.queries
        self.session.validate_display_materializations(current_keys, set(cached_nodes))
        for node_id in root_nodes:
            self.executor.set_root(node_id, source_frames[node_id])
        self.project_path = resolved
        self._update_window_title()
        self._loaded_graph_files = loaded_graph_files
        self._load_cached_graph_previews()
        self._migration_warnings = warnings
        self.status.set(
            f"{self.project_path.name}: {len(self.graph.nodes)} DataFrame nodes, "
            f"{len(self.graph.edges)} operations, {len(self.graph.views)} views, "
            f"{self.session.memory_count} loaded, {len(cached_nodes)} reusable DataFrames"
        )
        self.refresh()

    def _load_cached_graph_previews(self) -> None:
        """Keep validated preview paths lazy until a gallery card requests one."""

        self._graph_gallery_images.clear()

    def _ensure_graph_gallery_preview(self, view_id: str) -> None:
        """Decode one cached preview on demand instead of loading the full gallery."""

        if view_id in self._graph_gallery_images:
            return
        cached = self._loaded_graph_files.get(view_id)
        if cached is None:
            return
        from PIL import Image, ImageTk

        with Image.open(cached[1]) as source:
            preview = source.copy()
        preview.thumbnail((900, 520))
        image = ImageTk.PhotoImage(preview, master=self.root)
        self._graph_gallery_images[view_id] = image
        label = self._graph_gallery_preview_labels.get(view_id)
        if label is not None and label.winfo_exists():
            label.configure(image=image, text="")

    def _load_cached_frame(self, node_id: str) -> pd.DataFrame:
        """Reconstruct one validated cached node only when it is first needed."""

        loaded = self.session.memory_frame(node_id)
        if loaded is not None:
            return loaded
        if node_id not in self._valid_cached_nodes:
            raise KeyError(node_id)
        delta = self._node_delta_files.get(node_id)
        if delta is not None:
            return read_node_delta(delta, self._delta_reference_frame(node_id))
        return self.source_frames[node_id]

    def _upstream_root_ids(self, node_id: str) -> tuple[str, ...]:
        """Return the roots that actually contribute to one workflow node."""

        producers = {edge.target_node: edge for edge in self.graph.edges.values()}
        roots: set[str] = set()
        pending = [node_id]
        visited: set[str] = set()
        while pending:
            current = pending.pop()
            if current in visited:
                continue
            visited.add(current)
            node = self.graph.nodes[current]
            if node.is_root:
                roots.add(current)
                continue
            edge = producers.get(current)
            if edge is not None:
                pending.extend(edge.source_nodes)
        return tuple(sorted(roots))

    def _delta_reference_frame(self, node_id: str) -> pd.DataFrame:
        """Choose a compact cache reference without assuming a single graph root.

        A branch fed by one root still stores only changed columns. Results that
        combine roots are self-contained deltas because no individual root is a
        valid reference for all of their rows.
        """

        roots = self._upstream_root_ids(node_id)
        if len(roots) != 1:
            return pd.DataFrame({"Name": pd.Series(dtype="str")})
        root_id = roots[0]
        root = self.session.memory_frame(root_id)
        if root is None:
            root = self.source_frames[root_id]
        return root

    def _checkpoint_node(self, node_id: str, frame: pd.DataFrame) -> None:
        """Persist each successfully calculated node immediately as a delta."""

        if self.project_path is None:
            return
        if node_id not in self._materialization_keys:
            self._materialization_keys = materialization_keys(
                self.graph, self.registry, self._root_fingerprints
            )
        path = write_node_delta(
            self.project_path.with_suffix(".node-cache"),
            node_id,
            frame,
            self._delta_reference_frame(node_id),
            self._materialization_keys[node_id],
        )
        self._node_delta_files[node_id] = path
        self._valid_cached_nodes.add(node_id)
        self.frame_access.publish(node_id, materialization_key=self._materialization_keys[node_id])
        self._write_current_manifest()

    def _write_current_manifest(self) -> None:
        if self.project_path is None or not self._materialization_keys:
            return
        graph_files = dict(self._last_exported_graphs)
        for view_id, (pdf_path, preview_path) in self._loaded_graph_files.items():
            graph_files.setdefault(
                view_id,
                (
                    str(pdf_path.relative_to(self.project_path.parent)),
                    str(preview_path.relative_to(self.project_path.parent)),
                ),
            )
        write_asset_manifest(
            self.project_path.with_suffix(".materializations.txt"),
            data_file=self.project_path.with_suffix(".h5").name,
            graph=self.graph,
            node_keys=self._materialization_keys,
            graph_files=graph_files,
            saved_nodes={node.id for node in self.graph.nodes.values() if node.is_root}
            | self._valid_cached_nodes,
            dataframe_files={
                node_id: str(path.relative_to(self.project_path.parent))
                for node_id, path in self._node_delta_files.items()
            },
        )

    def add_source(self) -> None:
        selected = filedialog.askopenfilename(
            parent=self.root,
            filetypes=[
                ("DataFrame files", "*.csv *.tsv *.parquet *.h5 *.hdf *.json"),
                ("All files", "*"),
            ],
        )
        if not selected:
            return
        try:
            frame = read_dataset_path(Path(selected))
        except Exception as exc:
            messagebox.showerror("Could not load source", str(exc), parent=self.root)
            return
        self._add_source_frame(
            frame,
            name=Path(selected).stem,
            source_path=Path(selected).resolve(),
        )
        self.status.set(f"Added source {Path(selected).name}: {len(frame):,} rows")

    def choose_crawl_folder(self) -> None:
        """Open a dialog that collects one or more calculation roots."""

        dialog = tk.Toplevel(self.root)
        dialog.title("Crawl calculation folders")
        dialog.geometry("760x430")
        dialog.transient(self.root)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=14)
        body.pack(fill="both", expand=True)
        ttk.Label(
            body,
            text=(
                "Add every calculation root that should be crawled, then choose "
                "whether the results remain separate or are merged. Paths can be "
                "typed or edited directly, one per line. Clicking the blank line "
                "after the last path starts a sibling path from the same parent folder."
            ),
            wraplength=710,
        ).pack(anchor="w", pady=(0, 10))
        listing = tk.Text(body, height=11, wrap="none", undo=True)
        listing.pack(fill="both", expand=True)

        def folder_lines() -> list[str]:
            return [
                line.strip() for line in listing.get("1.0", "end-1c").splitlines() if line.strip()
            ]

        def append_folder(value: str) -> None:
            if listing.get("1.0", "end-1c") and not listing.get("1.0", "end-1c").endswith("\n"):
                listing.insert("end", "\n")
            listing.insert("end", value)
            listing.mark_set("insert", "end-1c")
            listing.see("insert")

        def begin_sibling_path(event: tk.Event[object]) -> str | None:
            lines = folder_lines()
            if not lines:
                return None
            clicked_line = int(listing.index(f"@{event.x},{event.y}").split(".", 1)[0])
            if clicked_line != len(lines) + 1:
                return None
            current = listing.get(f"{clicked_line}.0", f"{clicked_line}.end").strip()
            if current:
                return None
            parent = Path(lines[-1]).expanduser().parent
            listing.insert(f"{clicked_line}.0", f"{parent}{os.sep}")
            listing.mark_set("insert", f"{clicked_line}.end")
            listing.focus_set()
            return "break"

        listing.bind("<Button-1>", begin_sibling_path, add=True)
        result_mode = tk.StringVar(value="separate")
        result_options = ttk.LabelFrame(body, text="Result DataFrames", padding=8)
        result_options.pack(fill="x", pady=(10, 0))
        ttk.Radiobutton(
            result_options,
            text="Keep one root DataFrame node per folder",
            variable=result_mode,
            value="separate",
        ).pack(anchor="w")
        ttk.Radiobutton(
            result_options,
            text="Merge into one root and prefix Name with the folder name",
            variable=result_mode,
            value="merge",
        ).pack(anchor="w", pady=(4, 0))
        output_row = ttk.Frame(body)
        output_row.pack(fill="x", pady=(10, 0))
        ttk.Label(output_row, text="Save crawl workspace as").pack(side="left")
        workspace_dir = Path.cwd() / "workspaces"
        if not workspace_dir.is_dir():
            workspace_dir = Path.cwd()
        crawl_output = tk.StringVar(
            value=str(workspace_dir / _crawl_workspace_filename(folder_lines()))
        )
        generated_output = {"value": crawl_output.get(), "updating": False}

        def update_generated_output(_event: object | None = None) -> None:
            if _event is not None and listing.edit_modified():
                listing.edit_modified(False)
            current = crawl_output.get()
            if current != generated_output["value"]:
                return
            generated_output["updating"] = True
            generated_output["value"] = str(
                workspace_dir / _crawl_workspace_filename(folder_lines())
            )
            crawl_output.set(generated_output["value"])
            generated_output["updating"] = False

        listing.bind("<<Modified>>", update_generated_output, add=True)
        listing.edit_modified(False)
        ttk.Entry(output_row, textvariable=crawl_output).pack(
            side="left", fill="x", expand=True, padx=(8, 6)
        )

        def choose_output() -> None:
            selected = filedialog.asksaveasfilename(
                parent=dialog,
                title="Save crawl workspace",
                defaultextension=".json",
                initialfile=(
                    Path(crawl_output.get()).name or _crawl_workspace_filename(folder_lines())
                ),
                filetypes=[("OnePiece V2 workspace", "*.json")],
            )
            if selected:
                crawl_output.set(selected)

        ttk.Button(output_row, text="Browse…", command=choose_output).pack(side="left")

        def add_folders() -> None:
            selected = filedialog.askdirectory(
                parent=dialog,
                title="Add calculation folder",
                initialdir=str(Path.cwd()),
            )
            if not selected:
                return
            resolved = str(Path(selected).expanduser().resolve())
            append_folder(resolved)

        def remove_selected() -> None:
            try:
                start = listing.index("sel.first")
                stop = listing.index("sel.last")
            except tk.TclError:
                line = listing.index("insert").split(".", 1)[0]
                start, stop = f"{line}.0", f"{line}.end+1c"
            listing.delete(start, stop)

        def start_crawl() -> None:
            paths = tuple(Path(value) for value in folder_lines())
            if not paths:
                messagebox.showinfo(
                    "Choose folders",
                    "Add at least one calculation folder.",
                    parent=dialog,
                )
                return
            output_text = crawl_output.get().strip()
            if not output_text:
                messagebox.showinfo(
                    "Choose output",
                    "Choose a JSON filename for the crawl workspace.",
                    parent=dialog,
                )
                return
            output_path = Path(output_text).expanduser()
            if not output_path.is_absolute():
                output_path = (Path.cwd() / output_path).resolve()
            if output_path.suffix.lower() != ".json":
                messagebox.showerror(
                    "Invalid output filename",
                    "The crawl workspace filename must end in .json.",
                    parent=dialog,
                )
                return
            dialog.destroy()
            self.crawl_folders(
                paths,
                merge=result_mode.get() == "merge",
                save_path=output_path,
            )

        actions = ttk.Frame(body)
        actions.pack(fill="x", pady=(10, 0))
        add_button = ttk.Button(actions, text="Add folder…", command=add_folders)
        add_button.pack(side="left")
        remove_button = ttk.Button(actions, text="Remove selected", command=remove_selected)
        remove_button.pack(side="left", padx=(8, 0))
        ttk.Button(actions, text="Cancel", command=dialog.destroy).pack(side="right")
        crawl_button = ttk.Button(actions, text="Crawl selected folders", command=start_crawl)
        crawl_button.pack(side="right", padx=(0, 8))
        self._last_crawl_dialog_controls = {
            "window": dialog,
            "folders": listing,
            "folder_lines": folder_lines,
            "begin_sibling_path": begin_sibling_path,
            "result_mode": result_mode,
            "crawl_output": crawl_output,
            "add_button": add_button,
            "remove_button": remove_button,
            "crawl_button": crawl_button,
        }

    def crawl_folder(self, path: Path) -> None:
        """Compatibility helper for starting a one-folder crawl."""

        self.crawl_folders((path,))

    def choose_root_replacement_folder(self) -> None:
        """Recrawl one folder into the selected root while preserving its graph identity."""

        node_id = self.selected_node
        if node_id not in self.graph.nodes or not self.graph.nodes[node_id].is_root:
            messagebox.showinfo(
                "Select a root DataFrame",
                "Select the root node whose crawl data should be replaced.",
                parent=self.root,
            )
            return
        selected = filedialog.askdirectory(
            parent=self.root,
            title=f"Replace {self.graph.nodes[node_id].name} from calculation folder",
            initialdir=str(Path.cwd()),
        )
        if not selected:
            return
        self.crawl_folders(
            (Path(selected),),
            save_path=self.project_path,
            replace_node_id=node_id,
        )

    def crawl_folders(
        self,
        paths: tuple[Path, ...],
        *,
        merge: bool = False,
        save_path: Path | None = None,
        replace_node_id: str | None = None,
    ) -> None:
        """Crawl several folders without blocking Tk's event loop."""

        if self._crawl_future is not None and not self._crawl_future.done():
            messagebox.showinfo(
                "Crawl already running",
                "Wait for the current folder crawl to finish.",
                parent=self.root,
            )
            return
        roots = tuple(path.expanduser().resolve() for path in paths)
        missing = [root for root in roots if not root.is_dir()]
        if missing:
            messagebox.showerror(
                "Could not crawl folders",
                "Folder does not exist:\n" + "\n".join(map(str, missing)),
                parent=self.root,
            )
            return
        if not roots:
            return
        if replace_node_id is not None:
            if replace_node_id not in self.graph.nodes or not self.graph.nodes[replace_node_id].is_root:
                raise ValueError("A crawl can replace only an existing root DataFrame node")
            if len(roots) != 1:
                raise ValueError("Root replacement currently accepts exactly one crawl folder")
        self._crawl_paths = roots
        self._crawl_merge_results = bool(merge)
        self._crawl_save_path = save_path
        self._crawl_replace_node_id = replace_node_id
        self.status.set(f"Crawling {len(roots)} calculation folder(s)…")
        self.progress_text.set(f"Crawling {len(roots)} calculation folder(s)…")
        self.progress.set(0.0)
        self._open_crawl_progress_window(len(roots))
        self._crawl_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="onepiece-v2-crawl"
        )
        self._crawl_future = self._crawl_executor.submit(self._crawl_folder_frames, roots)
        self.root.after(100, self._poll_folder_crawl)

    def _open_crawl_progress_window(self, folder_count: int) -> None:
        if self._crawl_progress_window is not None:
            self._crawl_progress_window.destroy()
        window = tk.Toplevel(self.root)
        window.title("Crawling calculation folders")
        window.geometry("680x210")
        window.transient(self.root)
        body = ttk.Frame(window, padding=16)
        body.pack(fill="both", expand=True)
        self._crawl_progress_heading.set(f"Preparing {folder_count} folder(s)…")
        self._crawl_progress_detail.set("")
        self._crawl_progress_value.set(0.0)
        ttk.Label(
            body,
            textvariable=self._crawl_progress_heading,
            font=("TkDefaultFont", 11, "bold"),
        ).pack(anchor="w")
        ttk.Progressbar(
            body,
            variable=self._crawl_progress_value,
            maximum=100.0,
            mode="determinate",
        ).pack(fill="x", pady=(14, 8))
        ttk.Label(
            body,
            textvariable=self._crawl_progress_detail,
            wraplength=630,
        ).pack(anchor="w")
        self._crawl_progress_close_button = ttk.Button(
            body, text="Close", command=window.destroy, state="disabled"
        )
        self._crawl_progress_close_button.pack(anchor="e", pady=(12, 0))
        self._crawl_progress_window = window

    def _crawl_folder_frames(self, paths: tuple[Path, ...]) -> list[tuple[Path, pd.DataFrame]]:
        results: list[tuple[Path, pd.DataFrame]] = []
        folder_count = len(paths)
        for folder_index, path in enumerate(paths, start=1):

            def report(
                completed: int,
                total: int,
                current: str,
                *,
                active_folder_index: int = folder_index,
                active_path: Path = path,
            ) -> None:
                self._crawl_progress_events.put(
                    (
                        "progress",
                        (
                            active_folder_index,
                            folder_count,
                            completed,
                            total,
                            current,
                            active_path,
                        ),
                    )
                )

            results.append(
                (
                    path,
                    crawl_ui_root_to_frame(path, progress_callback=report),
                )
            )
        return results

    def _poll_folder_crawl(self) -> None:
        future = self._crawl_future
        if future is None:
            return
        while not self._crawl_progress_events.empty():
            kind, value = self._crawl_progress_events.get_nowait()
            if kind != "progress":
                continue
            folder_index, folder_count, completed, total, current, path = value
            within_folder = completed / total if total else 1.0
            overall = ((folder_index - 1) + within_folder) / folder_count
            self._crawl_progress_value.set(100.0 * overall)
            self._crawl_progress_heading.set(f"Folder {folder_index}/{folder_count}: {path.name}")
            self._crawl_progress_detail.set(f"Reading structure {completed:,}/{total:,}\n{current}")
        if not future.done():
            self.root.after(100, self._poll_folder_crawl)
            return
        try:
            results = future.result()
            if self._crawl_replace_node_id is not None:
                path, frame = results[0]
                self._replace_root_frame(self._crawl_replace_node_id, frame, source_path=path)
            elif self._crawl_merge_results:
                prefixed = [self._prefix_crawled_names(frame, path) for path, frame in results]
                merged = pd.concat(prefixed, ignore_index=True, sort=False)
                if "Name" in merged:
                    merged.index = pd.Index(merged["Name"].astype(str), name="Name")
                labels = " + ".join(path.name for path, _frame in results)
                self._add_source_frame(
                    merged,
                    name=f"Merged crawl · {labels}",
                    source_path=results[0][0].parent,
                    source_description=(
                        "Merged UI crawl from: " + ", ".join(str(path) for path, _frame in results)
                    ),
                )
            else:
                for path, frame in results:
                    self._add_source_frame(
                        frame,
                        name=path.name or str(path),
                        source_path=path,
                    )
        except Exception as exc:
            self.status.set(f"Folder crawl failed: {exc}")
            self.progress_text.set("Crawl failed")
            messagebox.showerror("Could not crawl folder", str(exc), parent=self.root)
            self._crawl_progress_heading.set("Crawl failed")
            self._crawl_progress_detail.set(str(exc))
        else:
            row_count = sum(len(frame) for _path, frame in results)
            saved = (
                self._save_project_to(self._crawl_save_path, include_materialized=False)
                if self._crawl_save_path is not None
                else True
            )
            result_description = (
                f"replaced root {self._crawl_replace_node_id}"
                if self._crawl_replace_node_id is not None
                else "merged root"
                if self._crawl_merge_results
                else "separate roots"
            )
            self.status.set(
                f"Crawled {len(results)} folder(s): {row_count:,} calculations · "
                + result_description
                + (
                    f" · saved {self._crawl_save_path.name}"
                    if saved and self._crawl_save_path is not None
                    else ""
                )
            )
            self.progress_text.set(f"Crawl complete: {row_count:,} calculations")
            self.progress.set(100.0)
            self._crawl_progress_value.set(100.0)
            self._crawl_progress_heading.set("Crawl complete")
            self._crawl_progress_detail.set(
                f"{len(results)} folder(s) · {row_count:,} calculation rows"
            )
        finally:
            if self._crawl_progress_close_button is not None:
                self._crawl_progress_close_button.configure(state="normal")
            if self._crawl_executor is not None:
                self._crawl_executor.shutdown(wait=False)
            self._crawl_executor = None
            self._crawl_future = None
            self._crawl_paths = ()
            self._crawl_merge_results = False
            self._crawl_save_path = None
            self._crawl_replace_node_id = None

    @staticmethod
    def _prefix_crawled_names(frame: pd.DataFrame, path: Path) -> pd.DataFrame:
        """Prefix row identity before merging independently crawled roots."""

        result = frame.copy()
        prefix = f"{path.name}-"
        names = (
            result["Name"].astype(str)
            if "Name" in result
            else pd.Series(result.index.astype(str), index=result.index)
        )
        result["Name"] = names.map(
            lambda value: value if value.startswith(prefix) else f"{prefix}{value}"
        )
        result["crawl_source_folder"] = path.name
        result["crawl_source_path"] = str(path)
        return result

    def _add_source_frame(
        self,
        frame: pd.DataFrame,
        *,
        name: str,
        source_path: Path,
        source_description: str | None = None,
    ) -> str:
        """Add an already loaded or crawled frame as a V2 root node."""

        node_id = f"source_{uuid4().hex[:8]}"
        candidate_nodes = dict(self.graph.nodes)
        x, y = _workbench_source_position(len(candidate_nodes))
        candidate_nodes[node_id] = DataFrameNode(
            node_id,
            name,
            is_root=True,
            description=source_description or f"Source: {source_path}",
            x=x,
            y=y,
            display_columns=tuple(map(str, frame.columns[:8])),
        )
        candidate = DataFrameGraph(
            nodes=candidate_nodes, edges=self.graph.edges, views=self.graph.views
        )
        candidate.validate(self.registry)
        self.graph = candidate
        self.executor.set_root(node_id, frame)
        self.selected_node = node_id
        self.refresh()
        return node_id

    def _replace_root_frame(
        self,
        node_id: str,
        frame: pd.DataFrame,
        *,
        source_path: Path,
    ) -> None:
        """Replace root data without replacing the node or its workflow connections."""

        node = self.graph.nodes.get(node_id)
        if node is None or not node.is_root:
            raise ValueError("Only an existing root DataFrame can be replaced")
        updated_node = replace(
            node,
            description=f"Source: {source_path.expanduser().resolve()}",
            display_columns=tuple(map(str, frame.columns[:8])),
        )
        candidate = DataFrameGraph(
            nodes={**self.graph.nodes, node_id: updated_node},
            edges=self.graph.edges,
            views=self.graph.views,
        )
        candidate.validate(self.registry)
        self.graph = candidate
        self.source_frames[node_id] = frame
        self.executor.set_root(node_id, frame)
        self._invalidate_from_node(node_id)
        self._rendered_view_cache.clear()
        self._loaded_graph_files.clear()
        self.selected_node = node_id
        self.refresh()

    def create_reference_table_wizard(self, kind: str) -> None:
        """Guide creation of a canonical gas or elemental bulk reference node."""
        if kind not in {"gas", "bulk"}:
            raise ValueError("Reference wizard kind must be 'gas' or 'bulk'")
        materialized_nodes = tuple(
            node_id for node_id in self.graph.nodes if self.frame_access.handle(node_id) is not None
        )
        if not materialized_nodes:
            messagebox.showinfo(
                "Create reference table",
                "Materialize a source DataFrame first.",
                parent=self.root,
            )
            return
        selected = (
            self.selected_node
            if self.selected_node in materialized_nodes
            else materialized_nodes[0]
        )
        dialog = tk.Toplevel(self.root)
        dialog.title(
            "Create gas reference table" if kind == "gas" else "Create bulk reference table"
        )
        dialog.transient(self.root)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=14)
        body.pack(fill="both", expand=True)
        node_var = tk.StringVar(value=selected)
        ttk.Label(body, text="Source DataFrame").grid(row=0, column=0, sticky="w", pady=3)
        node_box = ttk.Combobox(
            body,
            textvariable=node_var,
            values=materialized_nodes,
            state="readonly",
            width=44,
        )
        node_box.grid(row=0, column=1, sticky="ew", pady=3)
        ttk.Label(
            body,
            text=(
                "The result uses the canonical gas-reference schema."
                if kind == "gas"
                else "Choose one pure-bulk calculation for each elemental species."
            ),
            foreground="#475569",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(2, 8))
        options = ttk.Frame(body)
        options.grid(row=2, column=0, columnspan=2, sticky="nsew")
        controls: dict[str, tk.Variable] = {}

        def columns_for(node_id: str) -> tuple[str, ...]:
            handle = self.frame_access.handle(node_id)
            return tuple(column.name for column in handle.columns) if handle else ()

        def rebuild_options(_event: object | None = None) -> None:
            for child in options.winfo_children():
                child.destroy()
            controls.clear()
            columns = columns_for(node_var.get())
            if kind == "gas":
                fields = (
                    ("Name", "name_column"),
                    ("Gibbs/free energy", "free_energy_column"),
                    ("Thermochemistry status", "thermochemistry_status_column"),
                    ("Electronic energy", "energy_column"),
                    ("Path", "path_column"),
                    ("Row identity", "row_id_column"),
                    ("Temperature", "temperature_column"),
                )
                defaults = _operation_default_parameters("adsorbate_workspace.gas_references")
                for row, (label, key) in enumerate(fields):
                    value = str(defaults[key])
                    if value not in columns and columns:
                        value = columns[0]
                    variable = tk.StringVar(value=value)
                    controls[key] = variable
                    ttk.Label(options, text=label).grid(row=row, column=0, sticky="w", pady=3)
                    ttk.Combobox(
                        options,
                        textvariable=variable,
                        values=columns,
                        state="readonly",
                        width=42,
                    ).grid(row=row, column=1, sticky="ew", pady=3)
            else:
                defaults = {
                    "name_column": "Name",
                    "energy_column": "E",
                    "atom_count_column": "natoms",
                    "energy_basis": "electronic_E",
                }
                for row, (label, key) in enumerate(
                    (
                        ("Calculation name", "name_column"),
                        ("Energy", "energy_column"),
                        ("Total atom count", "atom_count_column"),
                    )
                ):
                    value = defaults[key] if defaults[key] in columns else columns[0]
                    variable = tk.StringVar(value=value)
                    controls[key] = variable
                    ttk.Label(options, text=label).grid(row=row, column=0, sticky="w", pady=3)
                    ttk.Combobox(
                        options,
                        textvariable=variable,
                        values=columns,
                        state="readonly",
                        width=42,
                    ).grid(row=row, column=1, sticky="ew", pady=3)
                basis = tk.StringVar(value="electronic_E")
                controls["energy_basis"] = basis
                ttk.Label(options, text="Energy basis").grid(row=3, column=0, sticky="w", pady=3)
                ttk.Combobox(
                    options,
                    textvariable=basis,
                    values=("electronic_E", "Gibbs_G"),
                    state="readonly",
                    width=42,
                ).grid(row=3, column=1, sticky="ew", pady=3)
                frame = self.session.frame_for_compute(node_var.get())
                name_column = str(controls["name_column"].get())
                names = (
                    tuple(sorted(frame[name_column].dropna().astype(str).unique()))
                    if name_column in frame
                    else ()
                )
                element_columns = tuple(
                    column for column in columns if re.fullmatch(r"[A-Z][a-z]?", column)
                )
                ttk.Label(options, text="Species").grid(row=4, column=0, sticky="w", pady=(10, 3))
                ttk.Label(options, text="Pure-bulk calculation").grid(
                    row=4, column=1, sticky="w", pady=(10, 3)
                )
                for offset, species in enumerate(element_columns, start=5):
                    enabled = tk.BooleanVar(value=species in {"Cu", "Ni", "Ga", "Zn"})
                    reference = tk.StringVar(value="")
                    controls[f"enabled:{species}"] = enabled
                    controls[f"reference:{species}"] = reference
                    ttk.Checkbutton(options, text=species, variable=enabled).grid(
                        row=offset, column=0, sticky="w", pady=2
                    )
                    ttk.Combobox(
                        options,
                        textvariable=reference,
                        values=names,
                        state="readonly",
                        width=58,
                    ).grid(row=offset, column=1, sticky="ew", pady=2)
            options.columnconfigure(1, weight=1)

        rebuild_options()
        node_box.bind("<<ComboboxSelected>>", rebuild_options)

        def continue_to_operation() -> None:
            try:
                parameters = {
                    key: variable.get() for key, variable in controls.items() if ":" not in key
                }
                operation_id = "adsorbate_workspace.gas_references"
                if kind == "bulk":
                    references = {
                        key.split(":", 1)[1]: str(
                            controls[f"reference:{key.split(':', 1)[1]}"].get()
                        )
                        for key, variable in controls.items()
                        if key.startswith("enabled:")
                        and bool(variable.get())
                        and str(controls[f"reference:{key.split(':', 1)[1]}"].get())
                    }
                    if not references:
                        raise ValueError("Choose at least one species and bulk calculation")
                    parameters["reference_names"] = references
                    operation_id = "references.elemental_reservoirs"
            except (KeyError, ValueError) as exc:
                messagebox.showerror("Invalid reference table", str(exc), parent=dialog)
                return
            source = node_var.get()
            dialog.destroy()
            self.add_operation(
                operation_id,
                parameters,
                initial_source_nodes=(source,),
            )

        buttons = ttk.Frame(body)
        buttons.grid(row=3, column=0, columnspan=2, sticky="e", pady=(12, 0))
        ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side="left")
        ttk.Button(buttons, text="Continue", command=continue_to_operation).pack(
            side="left", padx=(8, 0)
        )
        body.columnconfigure(1, weight=1)
        body.rowconfigure(2, weight=1)

    def add_operation(
        self,
        operation_id: str | None = None,
        initial_parameters: dict[str, object] | None = None,
        initial_source_nodes: tuple[str, ...] | None = None,
    ) -> None:
        if not self.graph.nodes:
            messagebox.showinfo("Add operation", "Add or open a source first.", parent=self.root)
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("Add registered DataFrame operation")
        dialog.transient(self.root)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=14)
        body.pack(fill="both", expand=True)
        category_order = {name: index for index, name in enumerate(OPERATION_CATEGORY_ORDER)}
        specs = sorted(
            self.registry.specs(),
            key=lambda spec: (category_order[spec.category], spec.title.casefold(), spec.id),
        )
        labels = [f"{spec.category} — {spec.title}  [{spec.id}]" for spec in specs]
        initial_index = next(
            (index for index, spec in enumerate(specs) if spec.id == operation_id), 0
        )
        operation_var = tk.StringVar(value=labels[initial_index])
        operation_requirement = tk.StringVar(
            value=self._operation_requirement_text(specs[initial_index].id)
        )
        sources_var = tk.StringVar(
            value=initial_source_nodes[0]
            if initial_source_nodes
            else self.selected_node or next(iter(self.graph.nodes))
        )
        node_ids = tuple(self.graph.nodes)
        fallback_inputs = tuple(
            node_id for node_id in node_ids if node_id != sources_var.get()
        ) or (sources_var.get(),)
        additional_source_vars = [
            tk.StringVar(
                value=(
                    initial_source_nodes[position]
                    if initial_source_nodes is not None and len(initial_source_nodes) > position
                    else fallback_inputs[min(position - 1, len(fallback_inputs) - 1)]
                )
            )
            for position in (1, 2)
        ]
        target_var = tk.StringVar(value=f"result_{uuid4().hex[:8]}")
        name_var = tk.StringVar(value="Derived DataFrame")
        operation_combo: ttk.Combobox | None = None
        for row, (label, variable) in enumerate(
            (
                ("Operation", operation_var),
                ("First DataFrame", sources_var),
                ("Target node ID", target_var),
                ("Target name", name_var),
            )
        ):
            ttk.Label(body, text=label).grid(row=row, column=0, sticky="w", pady=3)
            if row == 0:
                operation_combo = ttk.Combobox(
                    body, textvariable=variable, values=labels, state="readonly", width=66
                )
                operation_combo.grid(row=row, column=1, sticky="ew", pady=3)
            elif row == 1:
                ttk.Combobox(
                    body, textvariable=variable, values=node_ids, state="readonly", width=66
                ).grid(row=row, column=1, sticky="ew", pady=3)
            else:
                ttk.Entry(body, textvariable=variable, width=70).grid(
                    row=row, column=1, sticky="ew", pady=3
                )
        additional_inputs_label = ttk.Label(body, text="Additional DataFrames")
        additional_inputs_label.grid(row=4, column=0, sticky="nw", pady=3)
        additional_inputs_frame = ttk.Frame(body)
        additional_inputs_frame.grid(row=4, column=1, sticky="ew", pady=3)
        additional_input_selectors: list[ttk.Combobox] = []
        additional_input_listbox: tk.Listbox | None = None

        def update_input_controls(spec: OperationSpec) -> None:
            nonlocal additional_input_listbox
            for child in additional_inputs_frame.winfo_children():
                child.destroy()
            additional_input_selectors.clear()
            additional_input_listbox = None
            minimum = int(spec.minimum_inputs)
            maximum = spec.maximum_inputs
            if maximum == 1:
                additional_inputs_label.grid_remove()
                additional_inputs_frame.grid_remove()
                return
            additional_inputs_label.grid()
            additional_inputs_frame.grid()
            if maximum is None:
                ttk.Label(
                    additional_inputs_frame,
                    text="Select any additional DataFrames (Command/Ctrl-click for several)",
                    foreground="#475569",
                ).pack(anchor="w")
                additional_input_listbox = tk.Listbox(
                    additional_inputs_frame,
                    selectmode="extended",
                    exportselection=False,
                    height=min(6, max(2, len(node_ids))),
                )
                for node_id in node_ids:
                    additional_input_listbox.insert("end", node_id)
                for node_id in tuple(initial_source_nodes or ())[1:]:
                    if node_id in node_ids:
                        additional_input_listbox.selection_set(node_ids.index(node_id))
                additional_input_listbox.pack(fill="x")
                return
            for position in range(1, int(maximum)):
                required = position < minimum
                has_initial = (
                    initial_source_nodes is not None and len(initial_source_nodes) > position
                )
                if not required and not has_initial:
                    additional_source_vars[position - 1].set("")
                elif required and not additional_source_vars[position - 1].get():
                    additional_source_vars[position - 1].set(
                        fallback_inputs[min(position - 1, len(fallback_inputs) - 1)]
                    )
                row = ttk.Frame(additional_inputs_frame)
                row.pack(fill="x", pady=1)
                ttk.Label(
                    row,
                    text=f"Input {position + 1} ({'required' if required else 'optional'})",
                    width=20,
                ).pack(side="left")
                selector = ttk.Combobox(
                    row,
                    textvariable=additional_source_vars[position - 1],
                    values=node_ids if required else ("", *node_ids),
                    state="readonly",
                    width=44,
                )
                selector.pack(side="left", fill="x", expand=True)
                additional_input_selectors.append(selector)

        update_input_controls(specs[initial_index])
        ttk.Label(
            body,
            textvariable=operation_requirement,
            foreground="#475569",
            wraplength=720,
        ).grid(row=5, column=0, columnspan=2, sticky="w", pady=(6, 3))
        ttk.Label(body, text="Parameters (JSON object)").grid(row=6, column=0, sticky="nw", pady=3)
        parameters_text = tk.Text(body, width=70, height=10)
        default_parameters = dict(initial_parameters or {})
        if initial_parameters is None:
            default_parameters = _operation_default_parameters(specs[initial_index].id)
        parameters_text.insert("1.0", json.dumps(default_parameters, indent=2))
        parameters_text.grid(row=6, column=1, sticky="nsew", pady=3)

        if initial_parameters is None and operation_combo is not None:

            def refresh_default_parameters(_event: object | None = None) -> None:
                selected_spec = specs[labels.index(operation_var.get())]
                operation_requirement.set(self._operation_requirement_text(selected_spec.id))
                update_input_controls(selected_spec)
                defaults = _operation_default_parameters(selected_spec.id)
                parameters_text.delete("1.0", "end")
                parameters_text.insert("1.0", json.dumps(defaults, indent=2))

            operation_combo.bind("<<ComboboxSelected>>", refresh_default_parameters)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(6, weight=1)

        def apply() -> None:
            try:
                spec = specs[labels.index(operation_var.get())]
                primary_source = sources_var.get().strip()
                if primary_source not in self.graph.nodes:
                    raise ValueError("Choose a valid first DataFrame")
                sources = (primary_source,)
                if spec.maximum_inputs is None:
                    selected = (
                        tuple(additional_input_listbox.curselection())
                        if additional_input_listbox is not None
                        else ()
                    )
                    sources = (*sources, *(node_ids[position] for position in selected))
                elif spec.maximum_inputs > 1:
                    extras = tuple(
                        variable.get().strip()
                        for variable in additional_source_vars[: spec.maximum_inputs - 1]
                        if variable.get().strip()
                    )
                    sources = (*sources, *extras)
                parameters = json.loads(parameters_text.get("1.0", "end"))
                if not isinstance(parameters, dict):
                    raise ValueError("Parameters must be a JSON object")
                target = target_var.get().strip()
                if not target or target in self.graph.nodes:
                    raise ValueError("Target node ID must be new and non-empty")
                x, y = _workbench_derived_position(self.graph.nodes, sources[0])
                node = DataFrameNode(
                    target,
                    name_var.get().strip() or target,
                    x=x,
                    y=y,
                )
                edge_id = f"edge_{uuid4().hex[:8]}"
                edge = DataFrameEdge(edge_id, sources, target, spec.id, parameters, spec.title)
                candidate = DataFrameGraph(
                    nodes={**self.graph.nodes, target: node},
                    edges={**self.graph.edges, edge_id: edge},
                    views=self.graph.views,
                )
                candidate.validate(self.registry)
            except Exception as exc:
                messagebox.showerror("Invalid operation", str(exc), parent=dialog)
                return
            self.graph = candidate
            self.selected_node = target
            dialog.destroy()
            self.refresh()

        buttons = ttk.Frame(body)
        buttons.grid(row=7, column=1, sticky="e", pady=(10, 0))
        ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side="left")
        add_button = ttk.Button(buttons, text="Add", command=apply)
        add_button.pack(side="left", padx=(8, 0))
        self._last_operation_dialog_controls = {
            "window": dialog,
            "operation": operation_var,
            "sources": sources_var,
            "second_source": additional_source_vars[0],
            "second_source_selector": (
                additional_input_selectors[0] if additional_input_selectors else None
            ),
            "additional_source_vars": additional_source_vars,
            "additional_input_selectors": additional_input_selectors,
            "additional_input_listbox": lambda: additional_input_listbox,
            "target": target_var,
            "name": name_var,
            "parameters": parameters_text,
            "add_button": add_button,
        }

    def _node_list_selected(self, _event: object | None = None) -> None:
        selection = self.node_list.curselection()
        if selection:
            self.select_node(self._node_ids[int(selection[0])])

    def _selected_producer(self) -> DataFrameEdge | None:
        if self.selected_edge in self.graph.edges:
            return self.graph.edges[self.selected_edge]
        if self.selected_node is None:
            return None
        return next(
            (edge for edge in self.graph.edges.values() if edge.target_node == self.selected_node),
            None,
        )

    def _invalidate_from_node(self, node_id: str) -> None:
        pending = [node_id]
        invalidated: set[str] = set()
        while pending:
            current = pending.pop()
            if current in invalidated:
                continue
            invalidated.add(current)
            pending.extend(
                edge.target_node
                for edge in self.graph.edges.values()
                if current in edge.source_nodes
            )
        for current in invalidated:
            if not self.graph.nodes[current].is_root:
                self.executor.frames.pop(current, None)
                self._valid_cached_nodes.discard(current)
        for edge_id, edge in self.graph.edges.items():
            if edge.target_node in invalidated:
                self.executor.records.pop(edge_id, None)

    def preview_selected_operation(self) -> None:
        """Evaluate one operation in an isolated executor and show a bounded preview."""

        edge = self._selected_producer()
        if edge is None:
            return
        missing = [
            node_id for node_id in edge.source_nodes if self.frame_access.handle(node_id) is None
        ]
        if missing:
            messagebox.showinfo(
                "Preview inputs are not ready",
                "Materialize these input DataFrames first: " + ", ".join(missing),
                parent=self.root,
            )
            return
        temporary = DataFrameExecutor(self.registry)
        try:
            for node_id in edge.source_nodes:
                temporary.set_root(node_id, self.session.frame_for_compute(node_id))
            result = temporary.execute_edge(edge)
        except Exception as exc:
            messagebox.showerror("Preview failed", str(exc), parent=self.root)
            return
        window = tk.Toplevel(self.root)
        window.title(f"Preview · {edge.label or edge.operation_id}")
        window.geometry("1000x560")
        window.transient(self.root)
        ttk.Label(
            window,
            text=(
                f"{', '.join(str(len(temporary.frames[node_id])) for node_id in edge.source_nodes)} "
                f"input rows → {len(result):,} preview rows · DataFrame unchanged"
            ),
            padding=10,
            font=("TkDefaultFont", 10, "bold"),
        ).pack(anchor="w")
        columns = tuple(map(str, result.columns))
        table = ttk.Treeview(window, columns=columns, show="headings")
        for column in columns:
            table.heading(column, text=column)
            table.column(column, width=max(90, min(220, len(column) * 9)), stretch=False)
        for row in result.head(100).itertuples(index=False, name=None):
            table.insert("", "end", values=tuple(self._display_value(value) for value in row))
        xbar = ttk.Scrollbar(window, orient="horizontal", command=table.xview)
        ybar = ttk.Scrollbar(window, orient="vertical", command=table.yview)
        table.configure(xscrollcommand=xbar.set, yscrollcommand=ybar.set)
        table.pack(fill="both", expand=True, padx=(10, 24))
        xbar.pack(fill="x", padx=(10, 24))
        ybar.place(relx=1.0, rely=0.09, relheight=0.82, anchor="ne")
        ttk.Button(window, text="Close", command=window.destroy).pack(anchor="e", padx=10, pady=10)
        self.status.set("Operation preview calculated without changing workflow state")

    def edit_selected_operation(self) -> None:
        edge = self._selected_producer()
        if edge is None:
            return
        dialog = tk.Toplevel(self.root)
        dialog.title(f"Edit operation · {edge.label or edge.operation_id}")
        dialog.transient(self.root)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=12)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="Edge label").pack(anchor="w")
        edge_label = tk.StringVar(value=edge.label or edge.operation_id)
        label_entry = ttk.Entry(body, textvariable=edge_label, width=76)
        label_entry.pack(fill="x", pady=(4, 10))
        ttk.Label(body, text="Parameters (JSON object)").pack(anchor="w")
        editor = tk.Text(body, width=76, height=18, wrap="none")
        editor.insert("1.0", json.dumps(dict(edge.parameters), indent=2, default=str))
        editor.pack(fill="both", expand=True, pady=(4, 10))

        def apply() -> None:
            try:
                parameters = json.loads(editor.get("1.0", "end"))
                if not isinstance(parameters, dict):
                    raise ValueError("Parameters must be a JSON object")
                self.registry.get(edge.operation_id).validate(len(edge.source_nodes), parameters)
                updated_edge = replace(
                    edge,
                    parameters=parameters,
                    label=edge_label.get().strip() or edge.operation_id,
                )
                candidate = DataFrameGraph(
                    nodes=self.graph.nodes,
                    edges={**self.graph.edges, edge.id: updated_edge},
                    views=self.graph.views,
                )
                candidate.validate(self.registry)
            except Exception as exc:
                messagebox.showerror("Invalid operation parameters", str(exc), parent=dialog)
                return
            self.graph = candidate
            self._invalidate_from_node(edge.target_node)
            dialog.destroy()
            self.refresh()
            self.select_edge(edge.id)
            self.status.set("Operation parameters updated; recalculate this branch")

        buttons = ttk.Frame(body)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side="right")
        apply_button = ttk.Button(buttons, text="Apply", command=apply)
        apply_button.pack(side="right", padx=6)
        self._last_edge_editor_controls = {
            "window": dialog,
            "label": edge_label,
            "label_entry": label_entry,
            "parameters": editor,
            "apply_button": apply_button,
        }
        label_entry.focus_set()

    def change_selected_operation_inputs(self) -> None:
        edge = self._selected_producer()
        if edge is None:
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("Change input DataFrames")
        dialog.transient(self.root)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=12)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="Select the new input DataFrame(s)").pack(anchor="w")
        node_ids = [node_id for node_id in self.graph.nodes if node_id != edge.target_node]
        listing = tk.Listbox(body, selectmode="extended", exportselection=False, height=14)
        for position, node_id in enumerate(node_ids):
            listing.insert("end", f"{self.graph.nodes[node_id].name}  [{node_id}]")
            if node_id in edge.source_nodes:
                listing.selection_set(position)
        listing.pack(fill="both", expand=True, pady=(4, 10))

        def apply() -> None:
            sources = tuple(node_ids[int(index)] for index in listing.curselection())
            try:
                self.registry.get(edge.operation_id).validate(len(sources), edge.parameters)
                updated_edge = replace(edge, source_nodes=sources)
                candidate = DataFrameGraph(
                    nodes=self.graph.nodes,
                    edges={**self.graph.edges, edge.id: updated_edge},
                    views=self.graph.views,
                )
                candidate.validate(self.registry)
            except Exception as exc:
                messagebox.showerror("Invalid operation inputs", str(exc), parent=dialog)
                return
            self.graph = candidate
            self._invalidate_from_node(edge.target_node)
            dialog.destroy()
            self.refresh()
            self.select_edge(edge.id)
            self.status.set("Operation inputs updated; recalculate this branch")

        buttons = ttk.Frame(body)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side="right")
        ttk.Button(buttons, text="Update inputs", command=apply).pack(side="right", padx=6)

    def delete_selected_operation(self) -> None:
        edge = self._selected_producer()
        if edge is None:
            return
        consumers = [
            candidate
            for candidate in self.graph.edges.values()
            if candidate.id != edge.id and edge.target_node in candidate.source_nodes
        ]
        dependent_views = [
            view for view in self.graph.views.values() if edge.target_node in view.source_nodes
        ]
        if consumers or dependent_views:
            messagebox.showerror(
                "Result is still in use",
                "Reconnect or remove downstream operations and saved views first.",
                parent=self.root,
            )
            return
        if not messagebox.askyesno(
            "Delete transformation?",
            "Delete this transformation and its generated result DataFrame node?",
            parent=self.root,
        ):
            return
        nodes = dict(self.graph.nodes)
        edges = dict(self.graph.edges)
        nodes.pop(edge.target_node)
        edges.pop(edge.id)
        self.graph = DataFrameGraph(nodes=nodes, edges=edges, views=self.graph.views)
        self.executor.frames.pop(edge.target_node, None)
        self.executor.records.pop(edge.id, None)
        self._valid_cached_nodes.discard(edge.target_node)
        self.selected_node = edge.source_nodes[0] if edge.source_nodes else None
        self.refresh()
        if self.selected_node is not None:
            self.select_node(self.selected_node)
        self.status.set("Transformation and unused result DataFrame deleted")

    def _operation_list_activated(self, _event: object | None = None) -> None:
        self._add_palette_operation()

    def _operation_requirement_text(self, operation_id: str) -> str:
        guidance = self.registry.get(operation_id).guidance
        columns = tuple(
            dict.fromkeys(
                column for input_columns in guidance.required_columns for column in input_columns
            )
        )
        needs = ", ".join(columns) if columns else "no specific"
        if not guidance.prerequisite_operations:
            return f"Needs {needs} columns."
        prerequisite_titles = [
            self.registry.get(item).title if item in self.registry else item
            for item in guidance.prerequisite_operations
        ]
        return f"Needs {needs} columns; Run {' then '.join(prerequisite_titles)} first."

    def _add_palette_operation(self) -> None:
        selection = self.operation_list.selection()
        operation_id = self._operation_tree_ids.get(selection[0]) if selection else None
        if operation_id == "references.elemental_reservoirs":
            self.create_reference_table_wizard("bulk")
        elif operation_id == "adsorbate_workspace.gas_references":
            self.create_reference_table_wizard("gas")
        elif operation_id is not None:
            self.add_operation(operation_id)

    def fit_canvas(self) -> None:
        bounds = self._canvas_content_bounds
        if bounds is not None:
            width = max(1, self.canvas.winfo_width() - 80)
            height = max(1, self.canvas.winfo_height() - 80)
            content_width = max(1.0, float(bounds[2] - bounds[0]))
            content_height = max(1.0, float(bounds[3] - bounds[1]))
            self._set_canvas_zoom(
                max(
                    0.15,
                    min(
                        2.5, self._canvas_zoom * min(width / content_width, height / content_height)
                    ),
                )
            )
            bounds = self._canvas_content_bounds
        if bounds is not None:
            self.canvas.configure(
                scrollregion=(bounds[0] - 40, bounds[1] - 40, bounds[2] + 40, bounds[3] + 40)
            )
            self.canvas.xview_moveto(0.0)
            self.canvas.yview_moveto(0.0)

    def _canvas_layout_changed(self) -> None:
        """Switch presentation layouts without changing the workflow graph."""

        self._canvas_zoom = 1.0
        self.canvas_zoom_text.set("100%")
        self._redraw_canvas_trace()
        self.fit_canvas()
        self.status.set(f"Canvas layout: {self.canvas_layout_mode.get()}")

    def _networkx_canvas_positions(self) -> dict[str, tuple[float, float]]:
        """Return cached layered positions for the current graph topology."""

        cache_key: tuple[object, ...] = (
            tuple(self.graph.nodes),
            tuple(
                (edge.id, edge.source_nodes, edge.target_node) for edge in self.graph.edges.values()
            ),
        )
        if cache_key != self._layered_layout_cache_key:
            self._layered_layout_cache = layered_canvas_layout(self.graph).positions
            self._layered_layout_cache_key = cache_key
            self._layered_position_overrides = {
                node_id: point
                for node_id, point in self._layered_position_overrides.items()
                if node_id in self.graph.nodes
            }
        return self._layered_layout_cache

    def _redraw_canvas_trace(self) -> None:
        if not hasattr(self, "canvas"):
            return
        self._draw_trace(self.session.graph_trace(self.graph))

    def _canvas_xview(self, *args: object) -> None:
        self.canvas.xview(*args)

    def _canvas_yview(self, *args: object) -> None:
        self.canvas.yview(*args)

    @staticmethod
    def _wheel_steps(event: tk.Event[object]) -> int:
        try:
            number = int(getattr(event, "num", 0) or 0)
        except (TypeError, ValueError):
            number = 0
        if number == 4:
            return -1
        if number == 5:
            return 1
        try:
            delta = int(getattr(event, "delta", 0) or 0)
        except (TypeError, ValueError):
            delta = 0
        if delta == 0:
            return 0
        return -(delta // 120) if abs(delta) >= 120 else (-1 if delta > 0 else 1)

    def _register_scroll_route(
        self,
        widget: tk.Misc,
        horizontal_target: object | None,
        vertical_target: object | None,
        *,
        bind_direct: bool = True,
    ) -> None:
        """Route gestures from a widget or any of its children to scrollable views."""

        self._scroll_routes[str(widget)] = (horizontal_target, vertical_target)
        if not bind_direct:
            return
        widget.bind("<MouseWheel>", self._global_scroll_vertical)
        widget.bind("<Shift-MouseWheel>", self._global_scroll_horizontal)
        widget.bind("<Button-4>", self._global_scroll_vertical)
        widget.bind("<Button-5>", self._global_scroll_vertical)
        widget.bind("<Shift-Button-4>", self._global_scroll_horizontal)
        widget.bind("<Shift-Button-5>", self._global_scroll_horizontal)

    def _scroll_target_for_event(
        self, event: tk.Event[object], *, horizontal: bool
    ) -> tuple[str, object] | None:
        widget = getattr(event, "widget", None)
        while widget is not None:
            route = self._scroll_routes.get(str(widget))
            if route is not None:
                target = route[0 if horizontal else 1]
                if target is not None:
                    return str(widget), target
            widget = getattr(widget, "master", None)
        return None

    def _global_scroll_units(
        self,
        event: tk.Event[object],
        *,
        route_key: str,
        axis: str,
    ) -> int:
        if sys.platform != "darwin":
            return self._wheel_steps(event)
        try:
            number = int(getattr(event, "num", 0) or 0)
        except (TypeError, ValueError):
            number = 0
        if number in {4, 5}:
            return -1 if number == 4 else 1
        try:
            delta = float(getattr(event, "delta", 0) or 0)
        except (TypeError, ValueError):
            delta = 0.0
        if not delta:
            return 0
        key = (route_key, axis)
        self._scroll_remainders[key] = self._scroll_remainders.get(key, 0.0) - delta
        units = math.trunc(self._scroll_remainders[key])
        self._scroll_remainders[key] -= units
        return units

    def _global_scroll(self, event: tk.Event[object], *, horizontal: bool) -> str | None:
        resolved = self._scroll_target_for_event(event, horizontal=horizontal)
        if resolved is None:
            return None
        route_key, target = resolved
        axis = "x" if horizontal else "y"
        units = self._global_scroll_units(
            event,
            route_key=route_key,
            axis=axis,
        )
        if units:
            method = getattr(target, f"{axis}view_scroll")
            method(units, "units")
        return "break"

    def _global_scroll_vertical(self, event: tk.Event[object]) -> str | None:
        return self._global_scroll(event, horizontal=False)

    def _global_scroll_horizontal(self, event: tk.Event[object]) -> str | None:
        return self._global_scroll(event, horizontal=True)

    def _canvas_scroll_vertical(self, event: tk.Event[object]) -> str:
        if sys.platform == "darwin" and float(getattr(event, "delta", 0) or 0):
            self._canvas_scroll_pixels(0.0, -float(event.delta) * 2.0)
            return "break"
        steps = self._wheel_steps(event)
        if steps:
            self.canvas.yview_scroll(steps, "units")
        return "break"

    def _canvas_scroll_horizontal(self, event: tk.Event[object]) -> str:
        if sys.platform == "darwin" and float(getattr(event, "delta", 0) or 0):
            self._canvas_scroll_pixels(-float(event.delta) * 2.0, 0.0)
            return "break"
        steps = self._wheel_steps(event)
        if steps:
            self.canvas.xview_scroll(steps, "units")
        return "break"

    def _canvas_scroll_pixels(self, dx: float, dy: float) -> None:
        """Apply high-resolution trackpad deltas without rounding to wheel steps."""

        left, top, right, bottom = self._canvas_content_bounds
        left -= 40.0
        top -= 40.0
        right += 40.0
        bottom += 40.0
        width = max(1.0, right - left)
        height = max(1.0, bottom - top)
        target_x = self.canvas.canvasx(0) + float(dx)
        target_y = self.canvas.canvasy(0) + float(dy)
        self.canvas.xview_moveto(max(0.0, min(1.0, (target_x - left) / width)))
        self.canvas.yview_moveto(max(0.0, min(1.0, (target_y - top) / height)))

    def _canvas_pan_start(self, event: tk.Event[object]) -> str:
        self.canvas.scan_mark(int(event.x), int(event.y))
        return "break"

    def _canvas_pan_move(self, event: tk.Event[object]) -> str:
        self.canvas.scan_dragto(int(event.x), int(event.y), gain=1)
        return "break"

    def zoom_in(self) -> None:
        self._set_canvas_zoom(self._canvas_zoom * 1.15)

    def zoom_out(self) -> None:
        self._set_canvas_zoom(self._canvas_zoom / 1.15)

    def reset_canvas_zoom(self) -> None:
        self._set_canvas_zoom(1.0)

    def _set_canvas_zoom(self, value: float) -> None:
        previous_zoom = self._canvas_zoom
        viewport_center = (
            self.canvas.canvasx(self.canvas.winfo_width() / 2) / previous_zoom,
            self.canvas.canvasy(self.canvas.winfo_height() / 2) / previous_zoom,
        )
        self._canvas_zoom = max(0.15, min(2.5, float(value)))
        self.canvas_zoom_text.set(f"{self._canvas_zoom * 100:.0f}%")
        self._redraw_canvas_trace()
        self._center_canvas_on_graph_point(*viewport_center)

    def _center_canvas_on_graph_point(self, graph_x: float, graph_y: float) -> None:
        """Keep one unscaled graph point at the center of the current viewport."""

        left, top, right, bottom = self._canvas_content_bounds
        left -= 40.0
        top -= 40.0
        right += 40.0
        bottom += 40.0
        width = max(1.0, right - left)
        height = max(1.0, bottom - top)
        target_left = graph_x * self._canvas_zoom - self.canvas.winfo_width() / 2
        target_top = graph_y * self._canvas_zoom - self.canvas.winfo_height() / 2
        self.canvas.xview_moveto(max(0.0, min(1.0, (target_left - left) / width)))
        self.canvas.yview_moveto(max(0.0, min(1.0, (target_top - top) / height)))

    def _canvas_zoom_wheel(self, event: tk.Event[object]) -> str:
        delta = float(getattr(event, "delta", 0) or 0)
        if delta:
            units = delta / 120.0 if abs(delta) >= 120.0 else delta
            self._set_canvas_zoom(self._canvas_zoom * math.exp(0.08 * units))
            return "break"
        steps = self._wheel_steps(event)
        if steps:
            self._set_canvas_zoom(self._canvas_zoom * (1.15**-steps))
        return "break"

    def _canvas_magnify(self, event: tk.Event[object]) -> str:
        """Handle native Aqua/Tk pinch magnification when the runtime exposes it."""

        raw = next(
            (
                float(value)
                for name in ("magnification", "delta")
                if (value := getattr(event, name, 0))
            ),
            0.0,
        )
        if raw:
            self._set_canvas_zoom(self._canvas_zoom * math.exp(raw))
        return "break"

    def _collapse_inspector(self) -> None:
        if getattr(self, "_inspector_visible", False):
            self._upper_panes.forget(self.inspector)
            self._inspector_visible = False

    def _show_inspector_for(self, kind: str) -> None:
        if not self._inspector_visible:
            self._upper_panes.add(self.inspector, weight=1)
            self._inspector_visible = True
        for button in self._inspector_action_buttons:
            button.pack_forget()
        if kind == "node":
            node = self.graph.nodes.get(self.selected_node or "")
            producer = next(
                (
                    edge
                    for edge in self.graph.edges.values()
                    if edge.target_node == self.selected_node
                ),
                None,
            )
            buttons = (self.transform_selected_button,)
            if node is not None and node.is_root:
                buttons = (*buttons, self.create_atomic_frame_button)
            if producer is not None:
                buttons = (
                    *buttons,
                    self.run_until_button,
                    self.preview_operation_button,
                    self.edit_operation_button,
                    self.change_inputs_button,
                    self.delete_operation_button,
                )
            buttons = (*buttons, self.rename_selected_button)
            if self.selected_node is not None and self.frame_access.handle(self.selected_node):
                buttons = (
                    *buttons,
                    self.export_selected_button,
                    self.export_all_structures_button,
                    self.export_calculation_bundle_button,
                )
        elif kind == "edge":
            buttons = (
                self.run_until_button,
                self.preview_operation_button,
                self.edit_operation_button,
                self.change_inputs_button,
                self.delete_operation_button,
            )
        else:
            buttons = (self.open_saved_graph_button,)
        for position, button in enumerate(buttons):
            button.pack(fill="x", pady=(0 if position == 0 else 4, 0))

    def _canvas_background_clicked(self, _event: tk.Event[object]) -> None:
        current = self.canvas.find_withtag("current")
        if current:
            tags = self.canvas.gettags(current[0])
            if any(
                tag.startswith(("node:", "edge:", "view:"))
                for tag in tags
            ):
                return
        self.clear_canvas_selection()

    def clear_canvas_selection(self) -> None:
        """Clear canvas/list selection and contract the contextual inspector."""

        previous_node = self.selected_node
        previous_edge = self.selected_edge
        self.selected_node = None
        self.selected_edge = None
        self.node_list.selection_clear(0, "end")
        self.graph_list.selection_remove(*self.graph_list.selection())
        self.inspector_title.configure(text="Nothing selected")
        self._set_text(self.inspector_text, "")
        self._set_text(self.schema_text, "")
        self._set_text(self.history_text, "")
        self._set_text(self.networkx_text, "")
        self._clear_table()
        self._collapse_inspector()
        self._update_canvas_selection(previous_node, previous_edge)

    def _edge_canvas_color(self, edge_id: str) -> str:
        edge = self.graph.edges[edge_id]
        if (
            edge_id in self.executor.records
            or edge.target_node in self.executor.frames
            or edge.target_node in self._valid_cached_nodes
        ):
            return "#16803c"
        if all(
            source in self.executor.frames or source in self._valid_cached_nodes
            for source in edge.source_nodes
        ):
            return "#2563eb"
        return "#64748b"

    def _update_canvas_selection(
        self, previous_node: str | None, previous_edge: str | None
    ) -> None:
        """Restyle only changed vector items; never rebuild the canvas scene."""

        for node_id in {previous_node, self.selected_node} - {None}:
            for item in self.canvas.find_withtag(f"node-fill:{node_id}"):
                if self.canvas.type(item) == "rectangle":
                    self.canvas.itemconfigure(
                        item,
                        width=3 if node_id == self.selected_node else 2,
                    )
        for edge_id in {previous_edge, self.selected_edge} - {None}:
            selected = edge_id == self.selected_edge
            base_color = self._edge_canvas_color(edge_id)
            for item in self.canvas.find_withtag(f"edge:{edge_id}"):
                item_type = self.canvas.type(item)
                if item_type == "line":
                    self.canvas.itemconfigure(
                        item,
                        fill="#7c3aed" if selected else base_color,
                        width=5 if selected else 3,
                    )
                elif item_type == "rectangle":
                    self.canvas.itemconfigure(
                        item,
                        fill="#f5f3ff" if selected else "#ffffff",
                        outline="#7c3aed" if selected else base_color,
                        width=3 if selected else 2,
                    )
                elif item_type == "text":
                    self.canvas.itemconfigure(
                        item,
                        fill="#4c1d95" if selected else "#334155",
                    )

    def _node_drag_start(self, event: tk.Event[object], node_id: str) -> str:
        self.select_node(node_id)
        node = self.graph.nodes[node_id]
        if self.canvas_layout_mode.get() == CANVAS_LAYOUT_LAYERED:
            default_position = self._networkx_canvas_positions().get(
                node_id, (float(node.x), float(node.y))
            )
            self._layered_position_overrides.setdefault(node_id, default_position)
        if not node.x and not node.y:
            index = list(self.graph.nodes).index(node_id)
            positioned = replace(
                node,
                x=float(80 + (index % 5) * 230),
                y=float(70 + (index // 5) * 150),
            )
            self.graph = DataFrameGraph(
                nodes={**self.graph.nodes, node_id: positioned},
                edges=self.graph.edges,
                views=self.graph.views,
            )
        self._drag_node_id = node_id
        self._drag_last = (int(event.x), int(event.y))
        return "break"

    def _node_drag_move(self, event: tk.Event[object], node_id: str) -> str:
        if self._drag_node_id != node_id or self._drag_last is None:
            return "break"
        current = (int(event.x), int(event.y))
        dx = (current[0] - self._drag_last[0]) / self._canvas_zoom
        dy = (current[1] - self._drag_last[1]) / self._canvas_zoom
        node = self.graph.nodes[node_id]
        updated = replace(node, x=float(node.x) + dx, y=float(node.y) + dy)
        if self.canvas_layout_mode.get() == CANVAS_LAYOUT_LAYERED:
            x, y = self._layered_position_overrides.get(node_id, (float(node.x), float(node.y)))
            self._layered_position_overrides[node_id] = (x + dx, y + dy)
        self.graph = DataFrameGraph(
            nodes={**self.graph.nodes, node_id: updated},
            edges=self.graph.edges,
            views=self.graph.views,
        )
        self._drag_last = current
        self._draw_trace(self.session.graph_trace(self.graph))
        return "break"

    def _node_drag_end(self, _event: tk.Event[object], _node_id: str) -> str:
        self._drag_node_id = None
        self._drag_last = None
        return "break"

    def open_selected_view(self) -> None:
        selected = self.graph_list.selection()
        if selected:
            self.open_view(selected[0])
            return
        if self.selected_node and self.selected_node in self.graph.views:
            self.open_view(self.selected_node)
            return
        messagebox.showinfo(
            "Open saved graph", "Select a graph in the Graphs tab.", parent=self.root
        )

    def create_operating_conditions_view(self) -> None:
        """Collect every custom operating-condition input in one guided dialog."""

        available_nodes = tuple(
            node_id for node_id in self.graph.nodes if self.frame_access.handle(node_id) is not None
        )
        if not available_nodes:
            messagebox.showinfo(
                "Other operating conditions",
                "Materialize at least one DataFrame before creating this graph.",
                parent=self.root,
            )
            return
        initial_node = (
            self.selected_node if self.selected_node in available_nodes else available_nodes[0]
        )
        dialog = tk.Toplevel(self.root)
        dialog.title("Other operating conditions")
        dialog.geometry("920x900")
        dialog.transient(self.root)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=16)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        ttk.Label(
            body,
            text="Other operating conditions",
            font=("TkDefaultFont", 13, "bold"),
        ).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(
            body,
            text=(
                "Define a variable-temperature phase diagram. Column menus update "
                "when the source DataFrame changes. Hover over any field for help."
            ),
            wraplength=850,
            foreground="#475569",
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 12))

        source_node = tk.StringVar(value=initial_node)
        title = tk.StringVar(value="Other operating conditions")
        export_name = tk.StringVar(value="other_operating_conditions.pdf")
        expression = tk.StringVar()
        legend_label = tk.StringVar()
        color_column = tk.StringVar()
        clean_reference = tk.StringVar(value="clean reference")
        temperature_min = tk.StringVar(value="300")
        temperature_max = tk.StringVar(value="900")
        ratio_log_min = tk.StringVar(value="-8")
        ratio_log_max = tk.StringVar(value="8")
        source_ratio_symbol = tk.StringVar(value="p_N2_over_p_H2")
        ratio_numerator_label = tk.StringVar(value="N2")
        ratio_denominator_label = tk.StringVar(value="H2")
        displayed_ratio = tk.StringVar(value="source_ratio")
        legend_ncol = tk.IntVar(value=3)
        color_min = tk.StringVar(value="0")
        color_max = tk.StringVar(value="100")
        phase_colors = [tk.StringVar(value=value) for value in ("#0072B2", "#F0F0F0", "#D55E00")]
        figure_width = tk.StringVar(value="950")
        figure_height = tk.StringVar(value="620")
        explanation = tk.StringVar(
            value="Hover over a field to see what it controls and how it is stored."
        )
        help_bindings: list[_HoverHelp] = []
        valid_expression_columns: set[str] = set()
        valid_color_columns: set[str] = set()

        def field(
            row: int,
            label: str,
            widget: tk.Widget,
            help_text: str,
        ) -> None:
            label_widget = ttk.Label(body, text=label)
            label_widget.grid(row=row, column=0, sticky="w", pady=4, padx=(0, 10))
            widget.grid(row=row, column=1, sticky="ew", pady=4)
            marker = ttk.Label(body, text="?", foreground="#2563eb")
            marker.grid(row=row, column=2, sticky="w", padx=(8, 0))
            help_bindings.extend(
                (
                    _HoverHelp(label_widget, help_text, explanation),
                    _HoverHelp(widget, help_text, explanation),
                    _HoverHelp(marker, help_text, explanation),
                )
            )

        source_selector = ttk.Combobox(
            body, textvariable=source_node, values=available_nodes, state="readonly"
        )
        expression_selector = ttk.Combobox(body, textvariable=expression, state="readonly")
        legend_selector = ttk.Combobox(body, textvariable=legend_label, state="readonly")
        color_selector = ttk.Combobox(body, textvariable=color_column, state="readonly")
        field(
            2,
            "Graph title",
            ttk.Entry(body, textvariable=title),
            "Title stored with the saved graph and displayed above the rendered figure.",
        )
        field(
            3,
            "Export filename",
            ttk.Entry(body, textvariable=export_name),
            "Default filename used when graph PDFs are exported. The .pdf suffix is added if omitted.",
        )
        field(
            4,
            "Source DataFrame",
            source_selector,
            "Materialized workflow node containing the phase expressions and phase labels. Changing it refreshes all column menus below.",
        )
        field(
            5,
            "Phase-expression column",
            expression_selector,
            "SymPy-compatible column using one reference and unit; created upstream.",
        )
        field(
            6,
            "Phase-label column",
            legend_selector,
            "Column used to name phases in the legend, for example alloy_percent or Name.",
        )
        field(
            7,
            "Color column",
            color_selector,
            "Numeric column used to assign the phase colors. It may be the same as the phase-label column.",
        )
        field(
            8,
            "Clean-reference label",
            ttk.Entry(body, textvariable=clean_reference),
            "Label for the zero-energy clean reference phase inserted during phase-boundary evaluation.",
        )

        ranges = ttk.Frame(body)
        ttk.Label(ranges, text="T min").pack(side="left")
        ttk.Entry(ranges, textvariable=temperature_min, width=8).pack(side="left", padx=(4, 10))
        ttk.Label(ranges, text="T max").pack(side="left")
        ttk.Entry(ranges, textvariable=temperature_max, width=8).pack(side="left", padx=(4, 16))
        ttk.Label(ranges, text="log₁₀ ratio min").pack(side="left")
        ttk.Entry(ranges, textvariable=ratio_log_min, width=8).pack(side="left", padx=(4, 10))
        ttk.Label(ranges, text="max").pack(side="left")
        ttk.Entry(ranges, textvariable=ratio_log_max, width=8).pack(side="left", padx=(4, 0))
        field(
            9,
            "Calculation ranges",
            ranges,
            "Temperature bounds in kelvin and logarithmic pressure-ratio bounds. Each minimum must be lower than its maximum.",
        )
        field(
            10,
            "Pressure-ratio symbol",
            ttk.Entry(body, textvariable=source_ratio_symbol),
            "Exact symbol present in the selected phase expressions, for example p_N2_over_p_H2.",
        )
        field(
            11,
            "Numerator species label",
            ttk.Entry(body, textvariable=ratio_numerator_label),
            "Human-readable numerator shown on the pressure-ratio axis, for example N2 or NH3.",
        )
        field(
            12,
            "Denominator species label",
            ttk.Entry(body, textvariable=ratio_denominator_label),
            "Human-readable denominator shown on the pressure-ratio axis, for example H2 or N2.",
        )
        ratio_selector = ttk.Combobox(
            body,
            textvariable=displayed_ratio,
            values=("source_ratio", "inverse_ratio"),
            state="readonly",
        )
        field(
            13,
            "Displayed ratio",
            ratio_selector,
            "Choose source_ratio to display numerator/denominator or inverse_ratio to display its reciprocal.",
        )
        field(
            14,
            "Legend columns",
            ttk.Spinbox(body, from_=1, to=12, textvariable=legend_ncol),
            "Number of columns used to arrange phase names in the legend.",
        )
        color_range = ttk.Frame(body)
        ttk.Label(color_range, text="Minimum").pack(side="left")
        ttk.Entry(color_range, textvariable=color_min, width=9).pack(side="left", padx=(4, 14))
        ttk.Label(color_range, text="Maximum").pack(side="left")
        ttk.Entry(color_range, textvariable=color_max, width=9).pack(side="left", padx=(4, 0))
        field(
            15,
            "Color range",
            color_range,
            "Numeric values assigned to the first and final palette colors.",
        )
        palette = ttk.Frame(body)
        palette_buttons: list[tk.Button] = []
        for index, variable in enumerate(phase_colors):
            ttk.Label(palette, text=f"{index + 1}").pack(side="left")

            def choose_color(position: int = index) -> None:
                selected = colorchooser.askcolor(
                    color=phase_colors[position].get(),
                    parent=dialog,
                    title=f"Choose phase color {position + 1}",
                )[1]
                if selected:
                    phase_colors[position].set(selected)
                    palette_buttons[position].configure(background=selected)

            button = tk.Button(
                palette,
                width=4,
                background=variable.get(),
                command=choose_color,
            )
            button.pack(side="left", padx=(4, 14))
            palette_buttons.append(button)
        field(
            16,
            "Phase colors",
            palette,
            "Colors at the minimum, midpoint and maximum of the color range.",
        )
        size = ttk.Frame(body)
        ttk.Label(size, text="Width").pack(side="left")
        ttk.Entry(size, textvariable=figure_width, width=9).pack(side="left", padx=(4, 14))
        ttk.Label(size, text="Height").pack(side="left")
        ttk.Entry(size, textvariable=figure_height, width=9).pack(side="left", padx=(4, 0))
        field(
            17,
            "Figure size (px)",
            size,
            "Rendered width and height in pixels.",
        )

        def refresh_columns(_event: object | None = None) -> None:
            nonlocal valid_expression_columns, valid_color_columns
            handle = self.frame_access.handle(source_node.get())
            columns = tuple(column.name for column in handle.columns) if handle else ()
            symbolic = (
                tuple(
                    column.name
                    for column in handle.columns
                    if pd.api.types.is_object_dtype(column.dtype)
                    or pd.api.types.is_string_dtype(column.dtype)
                )
                if handle
                else ()
            )
            numeric = (
                tuple(
                    column.name
                    for column in handle.columns
                    if pd.api.types.is_numeric_dtype(column.dtype)
                )
                if handle
                else ()
            )
            valid_expression_columns = set(symbolic)
            valid_color_columns = set(numeric)
            expression_selector.configure(values=symbolic)
            legend_selector.configure(values=columns)
            color_selector.configure(values=numeric)
            preferred_expression = next(
                (
                    name
                    for name in (
                        *DEFAULT_PHASE_EXPRESSION_COLUMNS,
                        "phase_expression",
                        "free_energy_expression",
                    )
                    if name in symbolic
                ),
                symbolic[0] if symbolic else "",
            )
            expression.set(preferred_expression)
            legend_label.set(
                "alloy_percent"
                if "alloy_percent" in columns
                else "Name"
                if "Name" in columns
                else (columns[0] if columns else "")
            )
            color_column.set(
                "alloy_percent" if "alloy_percent" in numeric else (numeric[0] if numeric else "")
            )

        source_selector.bind("<<ComboboxSelected>>", refresh_columns, add=True)
        refresh_columns()
        help_box = ttk.LabelFrame(body, text="Field explanation", padding=10)
        help_box.grid(row=18, column=0, columnspan=3, sticky="ew", pady=(14, 8))
        ttk.Label(help_box, textvariable=explanation, wraplength=820, justify="left").pack(
            anchor="w"
        )

        def create() -> None:
            try:
                selected_node = source_node.get()
                handle = self.frame_access.handle(selected_node)
                available = {column.name for column in handle.columns} if handle else set()
                for label, value in (
                    ("phase-expression", expression.get()),
                    ("phase-label", legend_label.get()),
                    ("color", color_column.get()),
                ):
                    if value not in available:
                        raise ValueError(f"Choose a valid {label} column")
                if expression.get() not in valid_expression_columns:
                    raise ValueError(
                        "The phase-expression column must have an object or string dtype"
                    )
                if color_column.get() not in valid_color_columns:
                    raise ValueError("The color column must have a numeric dtype")
                temperature_bounds = (float(temperature_min.get()), float(temperature_max.get()))
                ratio_bounds = (float(ratio_log_min.get()), float(ratio_log_max.get()))
                if temperature_bounds[0] >= temperature_bounds[1]:
                    raise ValueError("Temperature minimum must be below maximum")
                if ratio_bounds[0] >= ratio_bounds[1]:
                    raise ValueError("Ratio minimum must be below maximum")
                if int(legend_ncol.get()) < 1:
                    raise ValueError("Legend columns must be at least one")
                color_bounds = (float(color_min.get()), float(color_max.get()))
                if not all(math.isfinite(value) for value in color_bounds):
                    raise ValueError("Color limits must be finite")
                if color_bounds[0] >= color_bounds[1]:
                    raise ValueError("Color minimum must be below color maximum")
                size_values = (float(figure_width.get()), float(figure_height.get()))
                if not all(math.isfinite(value) and value > 0 for value in size_values):
                    raise ValueError("Figure width and height must be positive")
                required_text = {
                    "title": title.get().strip(),
                    "export filename": export_name.get().strip(),
                    "clean-reference label": clean_reference.get().strip(),
                    "pressure-ratio symbol": source_ratio_symbol.get().strip(),
                    "numerator label": ratio_numerator_label.get().strip(),
                    "denominator label": ratio_denominator_label.get().strip(),
                }
                missing = [name for name, value in required_text.items() if not value]
                if missing:
                    raise ValueError("These fields must not be empty: " + ", ".join(missing))
                filename = required_text["export filename"]
                if not filename.lower().endswith(".pdf"):
                    filename += ".pdf"
                view_id = f"phase_operating_conditions_{uuid4().hex[:8]}"
                config = {
                    "node_id": selected_node,
                    "title": required_text["title"],
                    "export_name": filename,
                    "expression": expression.get(),
                    "legend_label": legend_label.get(),
                    "color_column": color_column.get(),
                    "color_min": color_bounds[0],
                    "color_max": color_bounds[1],
                    "colors": [variable.get() for variable in phase_colors],
                    "figure_width": size_values[0],
                    "figure_height": size_values[1],
                    "clean_reference": required_text["clean-reference label"],
                    "temperature_min": temperature_min.get(),
                    "temperature_max": temperature_max.get(),
                    "ratio_log_min": ratio_log_min.get(),
                    "ratio_log_max": ratio_log_max.get(),
                    "source_ratio_symbol": required_text["pressure-ratio symbol"],
                    "ratio_numerator_label": required_text["numerator label"],
                    "ratio_denominator_label": required_text["denominator label"],
                    "displayed_ratio": displayed_ratio.get(),
                    "legend_ncol": int(legend_ncol.get()),
                    "scientific_preset": "custom",
                    "font_sizes": {
                        "title": 12,
                        "plot_labels": 10,
                        "legend": 10,
                        "ticks": 10,
                        "axis_labels": 10,
                    },
                }
                view = ViewSpec(
                    view_id,
                    (selected_node,),
                    "phase_operating_conditions",
                    {"config_version": 1, "config": config},
                    required_text["title"],
                )
                candidate = DataFrameGraph(
                    nodes=self.graph.nodes,
                    edges=self.graph.edges,
                    views={**self.graph.views, view_id: view},
                )
                candidate.validate(self.registry)
            except (TypeError, ValueError) as exc:
                messagebox.showerror("Invalid operating conditions", str(exc), parent=dialog)
                return
            self.graph = candidate
            dialog.destroy()
            self.refresh()
            self.open_view(view_id)

        buttons = ttk.Frame(body)
        buttons.grid(row=19, column=0, columnspan=3, sticky="e", pady=(8, 0))
        ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side="left")
        create_button = ttk.Button(buttons, text="Create graph", command=create)
        create_button.pack(side="left", padx=(8, 0))
        self._last_operating_conditions_controls = {
            "window": dialog,
            "source_node": source_node,
            "source_selector": source_selector,
            "expression": expression,
            "expression_selector": expression_selector,
            "legend_label": legend_label,
            "legend_selector": legend_selector,
            "color_column": color_column,
            "color_selector": color_selector,
            "color_min": color_min,
            "color_max": color_max,
            "colors": phase_colors,
            "color_buttons": palette_buttons,
            "figure_width": figure_width,
            "figure_height": figure_height,
            "clean_reference": clean_reference,
            "temperature_min": temperature_min,
            "temperature_max": temperature_max,
            "ratio_log_min": ratio_log_min,
            "ratio_log_max": ratio_log_max,
            "source_ratio_symbol": source_ratio_symbol,
            "ratio_numerator_label": ratio_numerator_label,
            "ratio_denominator_label": ratio_denominator_label,
            "displayed_ratio": displayed_ratio,
            "legend_ncol": legend_ncol,
            "explanation": explanation,
            "create_button": create_button,
            "help_bindings": help_bindings,
        }

    def create_view(self, view_type: str) -> None:
        """Create a backend-rendered saved view from the selected DataFrame."""

        node_id = self.selected_node
        handle = self.frame_access.handle(node_id) if node_id is not None else None
        if node_id not in self.graph.nodes or handle is None:
            messagebox.showinfo(
                "Create graph",
                "Select a materialized DataFrame first.",
                parent=self.root,
            )
            return
        columns = tuple(column.name for column in handle.columns)
        numeric = tuple(
            column.name for column in handle.columns if pd.api.types.is_numeric_dtype(column.dtype)
        )
        node_name = self.graph.nodes[node_id].name
        titles = {
            "xy": f"X vs Y · {node_name}",
            "reaction_diagram": f"Reaction diagram · {node_name}",
            "reaction_profile": f"Reaction profile · {node_name}",
            "adsorbate_comparison": f"Adsorbate comparison · {node_name}",
            "value_per_category": f"Value per category · {node_name}",
            "adsorption_bump": f"Reaction-state rank · {node_name}",
            "adsorption_waterfall": f"Reaction-state changes · {node_name}",
            "dataframe_difference_waterfall": f"DataFrame difference · {node_name}",
            "phase_temperature": f"Methanol - Phase Diagram · {node_name}",
            "phase_fixed_temperature": f"Methanol - Phase diagram at T · {node_name}",
            "phase_operating_conditions": f"Other operating conditions · {node_name}",
        }
        if view_type not in titles:
            raise ValueError(f"Unsupported graph utility {view_type!r}")
        if view_type in {"xy", "reaction_diagram"} and len(numeric) < 2:
            messagebox.showinfo(
                "X vs Y plot",
                "The selected DataFrame needs at least two numerical columns.",
                parent=self.root,
            )
            return
        if view_type == "value_per_category" and not numeric:
            messagebox.showinfo(
                "Value per category",
                "The selected DataFrame needs at least one numerical value column.",
                parent=self.root,
            )
            return
        title = titles[view_type]
        config: dict[str, object] = {
            "node_id": node_id,
            "title": title,
            "font_sizes": {
                "title": 12,
                "plot_labels": 10,
                "legend": 10,
                "ticks": 10,
                "axis_labels": 10,
            },
        }
        if view_type in {"xy", "reaction_diagram"}:
            x_default = next(
                (candidate for candidate in DEFAULT_XY_X_COLUMNS if candidate in columns),
                DEFAULT_VIEW_COLUMNS["xy"]["x"],
            )
            y_default = DEFAULT_VIEW_COLUMNS["xy"]["y"]
            config["series"] = [
                {
                    "node_id": node_id,
                    "x": x_default if x_default in columns else numeric[-2],
                    "y": y_default if y_default in columns else numeric[-1],
                }
            ]
            if view_type == "xy":
                config["regression"] = "Linear regression"
            else:
                config.update(REACTION_DIAGRAM_VIEW_DEFAULTS)
                config["show_step_differences"] = (
                    str(config["difference_column"]) in columns
                )
        elif view_type in {"phase_temperature", "phase_operating_conditions"}:
            config.update(
                expression=(
                    DEFAULT_VIEW_COLUMNS["phase_temperature"]["expression"]
                    if DEFAULT_VIEW_COLUMNS["phase_temperature"]["expression"] in columns
                    else "Sympy_muO_phase_per_volume_eV"
                    if "Sympy_muO_phase_per_volume_eV" in columns
                    else ""
                ),
                legend_label="alloy_percent" if "alloy_percent" in columns else "Name",
                clean_reference="clean reference",
                temperature_min="400",
                temperature_max="800",
                ratio_log_min="-8",
                ratio_log_max="8",
                displayed_ratio=(
                    "h2_over_h2o" if view_type == "phase_temperature" else "source_ratio"
                ),
                legend_ncol=3,
                scientific_preset=("methanol" if view_type == "phase_temperature" else "custom"),
                source_ratio_symbol="p_H2_over_p_H2O",
                ratio_numerator_label="H2",
                ratio_denominator_label="H2O",
            )
        elif view_type == "phase_fixed_temperature":
            config.update(
                panels=[
                    {
                        "node_id": node_id,
                        "expression": (
                            DEFAULT_VIEW_COLUMNS["phase_fixed_temperature"]["expression"]
                            if DEFAULT_VIEW_COLUMNS["phase_fixed_temperature"]["expression"]
                            in columns
                            else "Sympy_muO_phase_per_volume_eV"
                            if "Sympy_muO_phase_per_volume_eV" in columns
                            else ""
                        ),
                        "label": "alloy_percent" if "alloy_percent" in columns else "Name",
                        "title": node_name,
                    }
                ],
                temperature="500",
                ratio_log_min="-8",
                ratio_log_max="8",
                conversion_one="1",
                conversion_two="10",
                color_column="alloy_percent",
                colors=["#0072B2", "#F0F0F0", "#D55E00"],
                figure_width=11.0,
                figure_height=7.6,
                scientific_preset="methanol",
            )
        elif view_type in {"adsorption_bump", "adsorption_waterfall"}:
            config.update(
                energy_column=(
                    DEFAULT_VIEW_COLUMNS[view_type]["energy"]
                    if DEFAULT_VIEW_COLUMNS[view_type]["energy"] in columns
                    else (numeric[-1] if numeric else "")
                ),
                state_order_column=(
                    "state_order" if "state_order" in columns else (numeric[0] if numeric else "")
                ),
                state_label_column=(
                    "reaction_state" if "reaction_state" in columns else columns[0]
                ),
                state_tick_label_column=(
                    "adsorbate"
                    if "adsorbate" in columns
                    else "reaction_state"
                    if "reaction_state" in columns
                    else columns[0]
                ),
                series_column=(
                    "surface_label"
                    if "surface_label" in columns
                    else DEFAULT_VIEW_COLUMNS[view_type]["series"]
                    if DEFAULT_VIEW_COLUMNS[view_type]["series"] in columns
                    else columns[0]
                ),
                label_column=(
                    "calculation_label"
                    if "calculation_label" in columns
                    else "Name"
                    if "Name" in columns
                    else columns[0]
                ),
                figure_width=1250 if view_type == "adsorption_bump" else 1300,
                figure_height=760 if view_type == "adsorption_bump" else 1500,
            )
            if view_type == "adsorption_bump":
                config.update(
                    rank_method="min",
                    lower_energy_is_better=True,
                    optimize_state_order=True,
                    state_order_algorithm="exact_dynamic_programming",
                    show_endpoint_labels=True,
                    x_axis_label="Prepared reaction state",
                    y_axis_label="Energy rank (1 = lowest)",
                    legend_title="Surface",
                )
            else:
                config.update(
                    subplot_columns=1,
                    shared_y_axis=True,
                    show_energy_labels=True,
                    y_axis_label="Reaction free energy / eV",
                )
        elif view_type in {"reaction_profile", "adsorbate_comparison"}:
            defaults = DEFAULT_VIEW_COLUMNS[view_type]
            config.update(
                energy_column=defaults["energy"],
                series_column=defaults["series"],
            )
            if view_type == "reaction_profile":
                config.update(
                    state_order_column=defaults["state_order"],
                    state_label_column=defaults["state_label"],
                )
        elif view_type == "value_per_category":
            defaults = DEFAULT_VIEW_COLUMNS[view_type]
            category = defaults["category"] if defaults["category"] in columns else columns[0]
            value = defaults["value"] if defaults["value"] in numeric else numeric[-1]
            config.update(
                category_column=category,
                value_column=value,
                x_axis_label=category,
                y_axis_label=value,
                bar_color="#4C78A8",
                bar_gap=0.2,
                figure_width=1000,
                figure_height=650,
            )
        elif view_type == "dataframe_difference_waterfall":
            value = "adsE" if "adsE" in numeric else numeric[-1] if numeric else ""
            merge = "reaction_state" if "reaction_state" in columns else columns[0]
            config.update(
                left_node_id=node_id,
                right_node_id=node_id,
                left_value_column=value,
                right_value_column=value,
                left_merge_column=merge,
                right_merge_column=merge,
                show_values=True,
                difference_label_position="outside",
                y_axis_label="Alloy − pure metal / eV",
                figure_width=1100,
                figure_height=700,
            )
        view_id = f"{view_type}_{uuid4().hex[:8]}"
        sources = (
            (node_id, node_id) if view_type == "dataframe_difference_waterfall" else (node_id,)
        )
        view = ViewSpec(view_id, sources, view_type, {"config": config}, title)
        candidate = DataFrameGraph(
            nodes=self.graph.nodes,
            edges=self.graph.edges,
            views={**self.graph.views, view_id: view},
        )
        candidate.validate(self.registry)
        self.graph = candidate
        self.refresh()
        self.open_view(view_id)

    def open_pie_chart(
        self,
        *,
        initial_node_id: str | None = None,
        initial_column_position: int | None = None,
    ) -> None:
        """Declare and open a value-count pie chart for the selected V2 node."""

        node_id = initial_node_id or self.selected_node
        handle = self.frame_access.handle(node_id) if node_id is not None else None
        if node_id not in self.graph.nodes or handle is None:
            messagebox.showinfo(
                "Pie chart",
                "Select a materialized DataFrame first.",
                parent=self.root,
            )
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("Create pie chart")
        dialog.transient(self.root)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=14)
        body.pack(fill="both", expand=True)
        columns = tuple(column.name for column in handle.columns)
        default_name = DEFAULT_VIEW_COLUMNS["pie"]["column"]
        default_position = (
            columns.index(default_name) if default_name in columns else len(columns) - 1
        )
        if initial_column_position is not None and columns:
            default_position = min(max(int(initial_column_position), 0), len(columns) - 1)
        column = tk.StringVar(value=columns[default_position] if columns else "")
        title = tk.StringVar(value=f"Pie chart · {column.get()}")
        top_n = tk.IntVar(value=12)
        include_missing = tk.BooleanVar(value=True)
        ttk.Label(body, text="Column").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Combobox(
            body,
            textvariable=column,
            values=columns,
            state="readonly",
            width=36,
        ).grid(row=0, column=1, sticky="ew", pady=4)
        ttk.Label(body, text="Title").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(body, textvariable=title).grid(row=1, column=1, sticky="ew", pady=4)
        ttk.Label(body, text="Maximum slices").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Spinbox(body, from_=2, to=100, textvariable=top_n, width=8).grid(
            row=2, column=1, sticky="w", pady=4
        )
        ttk.Checkbutton(body, text="Include missing values", variable=include_missing).grid(
            row=3, column=1, sticky="w", pady=4
        )
        body.columnconfigure(1, weight=1)

        def create() -> None:
            selected_column = column.get().strip()
            if selected_column not in columns:
                return
            view_id = f"pie_{uuid4().hex[:8]}"
            view = ViewSpec(
                view_id,
                (node_id,),
                "pie",
                {
                    "config": {
                        "node_id": node_id,
                        "column": selected_column,
                        "title": title.get().strip() or f"Frequency of {selected_column}",
                        "top_n": max(2, int(top_n.get())),
                        "include_missing": bool(include_missing.get()),
                        "font_sizes": {
                            "title": 12,
                            "plot_labels": 10,
                            "legend": 10,
                            "ticks": 10,
                            "axis_labels": 10,
                        },
                    }
                },
                title.get().strip() or f"Pie chart · {selected_column}",
            )
            candidate = DataFrameGraph(
                nodes=self.graph.nodes,
                edges=self.graph.edges,
                views={**self.graph.views, view_id: view},
            )
            candidate.validate(self.registry)
            self.graph = candidate
            dialog.destroy()
            self.refresh()
            self.open_view(view_id)

        buttons = ttk.Frame(body)
        buttons.grid(row=4, column=0, columnspan=2, sticky="e", pady=(12, 0))
        ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side="left")
        ttk.Button(buttons, text="Create pie chart", command=create).pack(side="left", padx=(8, 0))

    def _graph_list_selected(self, _event: object | None = None) -> None:
        selected = self.graph_list.selection()
        if selected:
            self._ensure_graph_gallery_preview(selected[0])

    def export_selected(self) -> None:
        if self.selected_node is None or not self.frame_access.has_frame(self.selected_node):
            messagebox.showinfo(
                "Export DataFrame", "Select a materialized DataFrame first.", parent=self.root
            )
            return
        selected = filedialog.asksaveasfilename(
            parent=self.root,
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv"), ("Parquet", "*.parquet")],
        )
        if not selected:
            return
        target = Path(selected).resolve()
        try:
            row_count = self.frame_access.export(self.selected_node, target)
        except Exception as exc:
            messagebox.showerror("Could not export DataFrame", str(exc), parent=self.root)
            return
        self.status.set(f"Exported {row_count:,} rows to {target.name}")

    def export_all_structures(self) -> None:
        """Configure rotations and export every ASE structure in the selected node."""

        node_id = self.selected_node
        if node_id is None or not self.frame_access.has_frame(node_id):
            messagebox.showinfo(
                "Export all structures",
                "Select a materialized DataFrame first.",
                parent=self.root,
            )
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("Export all structures")
        dialog.transient(self.root)
        dialog.resizable(False, False)
        body = ttk.Frame(dialog, padding=16)
        body.pack(fill="both", expand=True)
        ttk.Label(
            body,
            text=f"PNG images from {self.graph.nodes[node_id].name}",
            font=("TkDefaultFont", 11, "bold"),
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 10))
        rotations = {
            "X": tk.StringVar(value="0"),
            "Y": tk.StringVar(value="0"),
            "Z": tk.StringVar(value="0"),
        }
        for position, (axis, variable) in enumerate(rotations.items(), start=1):
            ttk.Label(body, text=f"{axis} rotation (degrees)").grid(
                row=position, column=0, sticky="w", pady=3
            )
            ttk.Entry(body, textvariable=variable, width=14).grid(
                row=position, column=1, sticky="w", pady=3
            )
        output_folder = tk.StringVar()
        ttk.Label(body, text="Output folder").grid(row=4, column=0, sticky="w", pady=(10, 3))
        ttk.Entry(body, textvariable=output_folder, width=48).grid(
            row=4, column=1, sticky="ew", pady=(10, 3)
        )

        def browse() -> None:
            selected = filedialog.askdirectory(
                parent=dialog, title="Choose structure image folder", mustexist=False
            )
            if selected:
                output_folder.set(selected)

        ttk.Button(body, text="Browse…", command=browse).grid(
            row=4, column=2, padx=(8, 0), pady=(10, 3)
        )
        note = tk.StringVar(value="Images use the ASE structure column and include the unit cell.")
        ttk.Label(body, textvariable=note, foreground="#475569").grid(
            row=5, column=0, columnspan=3, sticky="w", pady=(8, 4)
        )
        bar = ttk.Progressbar(body, mode="indeterminate", length=440)
        bar.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(4, 8))
        buttons = ttk.Frame(body)
        buttons.grid(row=7, column=0, columnspan=3, sticky="e")
        cancel_button = ttk.Button(buttons, text="Cancel", command=dialog.destroy)
        cancel_button.pack(side="left")

        def start_export() -> None:
            try:
                angles = {axis: float(variable.get()) for axis, variable in rotations.items()}
            except ValueError:
                messagebox.showerror(
                    "Invalid rotation", "X, Y and Z rotations must be numbers.", parent=dialog
                )
                return
            folder_text = output_folder.get().strip()
            if not folder_text:
                messagebox.showerror(
                    "Output folder", "Choose an output folder first.", parent=dialog
                )
                return
            target = Path(folder_text).expanduser().resolve()
            export_button.configure(state="disabled")
            cancel_button.configure(state="disabled")
            bar.start(10)
            note.set("Rendering PNG images…")
            worker = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="onepiece-structure-images"
            )
            future = worker.submit(
                self.frame_access.export_structure_images,
                node_id,
                target,
                rotation_x=angles["X"],
                rotation_y=angles["Y"],
                rotation_z=angles["Z"],
            )

            def finish() -> None:
                if not future.done():
                    self.root.after(75, finish)
                    return
                bar.stop()
                worker.shutdown(wait=False)
                try:
                    result = future.result()
                except Exception as exc:
                    export_button.configure(state="normal")
                    cancel_button.configure(state="normal")
                    note.set("Export failed.")
                    messagebox.showerror("Could not export structures", str(exc), parent=dialog)
                    return
                dialog.destroy()
                self.status.set(
                    f"Exported {result.image_count:,} structure PNG(s) to {target.name}; "
                    f"{result.missing_structure_count:,} missing, {result.failed_count:,} failed"
                )

            self.root.after(75, finish)

        export_button = ttk.Button(buttons, text="Export PNG images", command=start_export)
        export_button.pack(side="left", padx=(8, 0))
        body.columnconfigure(1, weight=1)

    def export_selected_calculation_bundle(self) -> None:
        """Export the selected node's table, VASP metadata, and structures."""

        node_id = self.selected_node
        if node_id is None or not self.frame_access.has_frame(node_id):
            messagebox.showinfo(
                "Export calculation bundle",
                "Select a materialized DataFrame first.",
                parent=self.root,
            )
            return
        selected = filedialog.askdirectory(
            parent=self.root,
            title="Choose calculation bundle folder",
            mustexist=False,
        )
        if not selected:
            return
        target = Path(selected).resolve()
        authority_node_id = next(
            (node.id for node in self.graph.nodes.values() if node.is_root), None
        )
        if authority_node_id is None:
            messagebox.showerror(
                "Could not export selected node",
                "The workspace has no root DataFrame for the pure-calculation lock.",
                parent=self.root,
            )
            return
        progress = tk.Toplevel(self.root)
        progress.title("Exporting calculation bundle")
        progress.transient(self.root)
        progress.resizable(False, False)
        body = ttk.Frame(progress, padding=16)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=f"Exporting {self.graph.nodes[node_id].name}").pack(anchor="w")
        ttk.Label(
            body,
            text="Reading INCAR, KPOINTS, frequencies, and writing structures…",
        ).pack(anchor="w", pady=(6, 10))
        bar = ttk.Progressbar(body, mode="indeterminate", length=420)
        bar.pack(fill="x")
        bar.start(10)
        progress.protocol("WM_DELETE_WINDOW", lambda: None)
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="onepiece-node-export")
        future = worker.submit(
            self.frame_access.export_calculation_bundle,
            node_id,
            target,
            authority_node_id,
        )

        def finish() -> None:
            if not future.done():
                self.root.after(75, finish)
                return
            bar.stop()
            progress.destroy()
            worker.shutdown(wait=False)
            try:
                result = future.result()
            except Exception as exc:
                messagebox.showerror(
                    "Could not export calculation bundle",
                    str(exc),
                    parent=self.root,
                )
                self.status.set(f"Calculation bundle export failed: {exc}")
                return
            self.status.set(
                f"Exported {result.row_count:,} pure rows and "
                f"{result.contcar_count:,} structures to {target.name}"
            )
            messagebox.showinfo(
                "Calculation bundle exported",
                f"Exported {result.row_count:,} pure rows and "
                f"{result.contcar_count:,} Name_CONTCAR files.\n"
                f"Excluded {result.excluded_non_pure_count:,} derived rows.\n\n{target}",
                parent=self.root,
            )

        self.root.after(75, finish)

    def export_view_base_data(self, view_id: str, *, parent: tk.Misc | None = None) -> None:
        """Export the pure calculation rows represented by one saved graph."""

        view = self.graph.views.get(view_id)
        dialog_parent = parent or self.root
        if view is None:
            messagebox.showerror(
                "Could not export base data",
                f"Unknown saved graph {view_id!r}.",
                parent=dialog_parent,
            )
            return
        producers = {edge.target_node: edge for edge in self.graph.edges.values()}
        frontier = list(view.source_nodes)
        authority_node_ids: list[str] = []
        visited: set[str] = set()
        while frontier:
            node_id = frontier.pop(0)
            if node_id in visited:
                continue
            visited.add(node_id)
            producer = producers.get(node_id)
            if producer is None:
                authority_node_ids.append(node_id)
            else:
                frontier.extend(producer.source_nodes)
        authority_node_ids = list(dict.fromkeys(authority_node_ids))
        if not authority_node_ids:
            messagebox.showerror(
                "Could not export base data",
                "The graph has no highest parent DataFrame for the pure-calculation lock.",
                parent=dialog_parent,
            )
            return
        selected = filedialog.askdirectory(
            parent=dialog_parent,
            title="Choose graph base-data folder",
            mustexist=False,
        )
        if not selected:
            return
        target = Path(selected).resolve()
        progress = tk.Toplevel(dialog_parent)
        progress.title("Exporting graph base data")
        progress.transient(dialog_parent)
        progress.resizable(False, False)
        body = ttk.Frame(progress, padding=16)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=f"Exporting {view.title or view.id}").pack(anchor="w")
        ttk.Label(
            body,
            text="Collecting source calculations and writing metadata and CONTCAR files…",
        ).pack(anchor="w", pady=(6, 10))
        bar = ttk.Progressbar(body, mode="indeterminate", length=440)
        bar.pack(fill="x")
        bar.start(10)
        progress.protocol("WM_DELETE_WINDOW", lambda: None)
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="onepiece-view-export")
        future = worker.submit(
            self.frame_access.export_graph_base_data,
            view.id,
            tuple(view.source_nodes),
            target,
            tuple(authority_node_ids),
        )

        def finish() -> None:
            nonlocal future
            if not future.done():
                self.root.after(75, finish)
                return
            bar.stop()
            try:
                result = future.result()
            except Exception as exc:
                from onepiece.node_export import ImpureCalculationRowsError

                if isinstance(exc, ImpureCalculationRowsError):
                    export_pure = messagebox.askyesno(
                        "Non-pure rows found",
                        f"{exc}\n\nExport the remaining pure calculation rows?",
                        parent=progress,
                    )
                    if export_pure:
                        bar.start(10)
                        future = worker.submit(
                            self.frame_access.export_graph_base_data,
                            view.id,
                            tuple(view.source_nodes),
                            target,
                            tuple(authority_node_ids),
                            allow_partial=True,
                        )
                        self.root.after(75, finish)
                        return
                    progress.destroy()
                    worker.shutdown(wait=False)
                    self.status.set(
                        f"Graph base-data export cancelled: {len(exc.rows):,} non-pure rows"
                    )
                    return
                progress.destroy()
                worker.shutdown(wait=False)
                messagebox.showerror("Could not export base data", str(exc), parent=dialog_parent)
                self.status.set(f"Graph base-data export failed: {exc}")
                return
            progress.destroy()
            worker.shutdown(wait=False)
            self.status.set(
                f"Exported {result.row_count:,} graph base rows and "
                f"{result.contcar_count:,} structures to {target.name}"
            )
            messagebox.showinfo(
                "Graph base data exported",
                f"Exported {result.row_count:,} pure calculation rows and "
                f"{result.contcar_count:,} Name_CONTCAR files.\n"
                f"Excluded {result.excluded_non_pure_count:,} derived rows.\n\n{target}",
                parent=dialog_parent,
            )

        self.root.after(75, finish)

    def rename_selected(self) -> None:
        if self.selected_node not in self.graph.nodes:
            return
        node = self.graph.nodes[self.selected_node]
        name = simpledialog.askstring(
            "Rename DataFrame",
            "DataFrame name:",
            initialvalue=node.name,
            parent=self.root,
        )
        if not name or not name.strip():
            return
        renamed = replace(node, name=name.strip())
        self.graph = DataFrameGraph(
            nodes={**self.graph.nodes, node.id: renamed},
            edges=self.graph.edges,
            views=self.graph.views,
        )
        self.refresh()
        self.status.set(f"Renamed DataFrame to {renamed.name}")

    def run_until_selected(self) -> None:
        if self.selected_node not in self.graph.nodes:
            messagebox.showinfo("Run until here", "Select a DataFrame first.", parent=self.root)
            return
        if not self.graph.upstream_edges(self.selected_node, self.registry):
            self.status.set("The selected DataFrame is a source; there is nothing to run")
            return
        self._start_run(export_views=False, target_node=self.selected_node)

    def run_all(self) -> None:
        self._start_run(export_views=False)

    def run_all_graphs(self) -> None:
        if self.project_path is None:
            messagebox.showerror(
                "Cannot export all graphs",
                "Save or open a workspace before exporting graph PDFs.",
                parent=self.root,
            )
            return
        images_directory = self.project_path.parent / "images"
        if not images_directory.is_dir():
            messagebox.showerror(
                "Images folder does not exist",
                f"The workspace images folder does not exist:\n{images_directory}",
                parent=self.root,
            )
            return
        self._start_run(export_views=True)

    def _start_run(self, *, export_views: bool, target_node: str | None = None) -> None:
        if self._run_thread is not None and self._run_thread.is_alive():
            return
        try:
            self.graph.validate(self.registry)
        except Exception as exc:
            messagebox.showerror("Cannot run graph", str(exc), parent=self.root)
            return
        if self.project_path is None:
            messagebox.showerror(
                "Save workspace before running",
                "Save the workspace first so every evaluated DataFrame can be checkpointed.",
                parent=self.root,
            )
            return
        # Graph edits may have changed lineage since project opening. Compute
        # the complete key set once; every node checkpoint reuses it.
        self._materialization_keys = materialization_keys(
            self.graph, self.registry, self._root_fingerprints
        )
        self.run_button.configure(state="disabled")
        self.run_graphs_button.configure(state="disabled")
        self._export_views_after_run = export_views
        self._run_target_node = target_node
        self._run_total = len(
            self.graph.upstream_edges(target_node, self.registry)
            if target_node is not None
            else self.graph.edges
        )
        self._run_label = (
            "Export all graphs"
            if export_views
            else "Run until here"
            if target_node is not None
            else "Run all"
        )
        self._run_finished = 0
        self.progress.set(0.0)
        self.progress_text.set(f"0/{self._run_total} operations")
        self.status.set("Loading root DataFrames…")
        if self._run_total > 1:
            self._open_run_progress(self._run_label, self._run_total)
        self._last_run_trace_refresh = time.monotonic()
        self._run_trace_dirty = False

        def worker() -> None:
            try:
                for node_id, node in self.graph.nodes.items():
                    if node.is_root and not self.session.is_in_memory(node_id):
                        self.executor.set_root(node_id, self.source_frames[node_id])
                retained_nodes = {
                    node_id for view in self.graph.views.values() for node_id in view.source_nodes
                }
                if self.selected_node in self.graph.nodes:
                    retained_nodes.add(self.selected_node)
                self.executor.execute_all(
                    self.graph,
                    target_node=target_node,
                    event_sink=lambda kind, value: self._run_events.put((kind, value)),
                    checkpoint_sink=self._checkpoint_node,
                    evict_consumed=True,
                    retain_nodes=retained_nodes,
                    materialization_keys=self._materialization_keys,
                    reusable_nodes=set(self._valid_cached_nodes),
                )
            except Exception as exc:
                self._run_events.put(("failed", exc))
            else:
                self._run_events.put(("complete", None))

        self._run_thread = threading.Thread(target=worker, name="onepiece-v2-run", daemon=True)
        self._run_thread.start()
        self.root.after(30, self._poll_run)

    def _open_run_progress(self, label: str, total_operations: int) -> None:
        if self._run_progress_window is not None:
            try:
                self._run_progress_window.destroy()
            except tk.TclError:
                pass
        window = tk.Toplevel(self.root)
        window.title(f"{label} progress")
        window.geometry("620x230")
        window.minsize(500, 210)
        window.transient(self.root)
        window.protocol("WM_DELETE_WINDOW", lambda: None)
        body = ttk.Frame(window, padding=18)
        body.pack(fill="both", expand=True)
        self._run_progress_heading = ttk.Label(
            body,
            text=f"Preparing {label}",
            font=("TkDefaultFont", 14, "bold"),
        )
        self._run_progress_heading.pack(anchor="w")
        ttk.Label(
            body,
            text=f"This run contains {total_operations} DataFrame operations.",
            foreground="#475569",
        ).pack(anchor="w", pady=(3, 14))
        ttk.Progressbar(
            body,
            variable=self.progress,
            maximum=100.0,
            mode="determinate",
        ).pack(fill="x", ipady=4)
        ttk.Label(body, textvariable=self.progress_text, anchor="w").pack(fill="x", pady=(8, 0))
        self._run_progress_current.set("Loading root DataFrames…")
        ttk.Label(
            body,
            textvariable=self._run_progress_current,
            anchor="w",
            wraplength=560,
        ).pack(fill="x", pady=(5, 0))
        self._run_progress_close_button = ttk.Button(
            body,
            text="Close",
            state="disabled",
            command=window.destroy,
        )
        self._run_progress_close_button.pack(anchor="e", pady=(14, 0))
        self._run_progress_window = window
        window.lift()

    def _finish_run_progress(self, *, failed: bool) -> None:
        window = self._run_progress_window
        if window is None:
            return
        try:
            if self._run_progress_heading is not None:
                self._run_progress_heading.configure(
                    text=(f"{self._run_label} failed" if failed else f"{self._run_label} complete")
                )
            if self._run_progress_close_button is not None:
                self._run_progress_close_button.configure(state="normal")
            window.protocol("WM_DELETE_WINDOW", window.destroy)
            window.lift()
        except tk.TclError:
            self._run_progress_window = None

    def _poll_run(self) -> None:
        finished = False
        failed = False
        while not self._run_events.empty():
            kind, value = self._run_events.get_nowait()
            if kind == "edge_started":
                operation_label = getattr(value, "label", "") or getattr(value, "operation_id", "")
                self.status.set(f"Running {operation_label}…")
                self._run_progress_current.set(f"Running: {operation_label}")
            elif kind == "edge_materialized":
                self._mark_edge_target_materialized(getattr(value, "edge_id", ""))
            elif kind == "edge_finished":
                self._run_finished += 1
                self.progress.set(
                    100.0 if not self._run_total else 100.0 * self._run_finished / self._run_total
                )
                self.progress_text.set(f"{self._run_finished}/{self._run_total} operations")
                self.status.set(f"Completed {getattr(value, 'operation_id', '')}")
                self._run_progress_current.set(f"Completed: {getattr(value, 'operation_id', '')}")
                self._run_trace_dirty = True
            elif kind == "edge_skipped":
                self._run_finished += 1
                self.progress.set(
                    100.0 if not self._run_total else 100.0 * self._run_finished / self._run_total
                )
                self.progress_text.set(f"{self._run_finished}/{self._run_total} operations")
                self._run_progress_current.set(
                    f"Reused cached result: {getattr(value, 'operation_id', '')}"
                )
                self._mark_edge_target_materialized(getattr(value, "edge_id", ""))
                self._run_trace_dirty = True
            elif kind == "failed":
                finished = True
                failed = True
                self._export_views_after_run = False
                messagebox.showerror("Graph execution failed", str(value), parent=self.root)
                self.status.set(f"Execution failed: {value}")
                self._run_progress_current.set(str(value))
            elif kind == "complete":
                finished = True
                self.progress.set(100.0)
                self.progress_text.set(f"{self._run_total}/{self._run_total} operations")
                if self._export_views_after_run:
                    self._export_views_after_run = False
                    exported = self._export_all_views_to_pdf()
                    if exported and self.project_path is not None:
                        self._save_project_to(self.project_path, include_materialized=True)
                    elif not exported:
                        failed = True
                else:
                    self.status.set(f"Run complete: {len(self.executor.records)} operations")
                    self._run_progress_current.set(f"Completed {self._run_finished} operations")
        if finished:
            self._finish_run_progress(failed=failed)
            self.refresh()
            completed_target = self._run_target_node
            self._run_target_node = None
            if not failed and completed_target in self.graph.nodes:
                self.select_node(completed_target)
            retained_nodes = {node_id for node_id, node in self.graph.nodes.items() if node.is_root}
            retained_nodes.update(
                node_id for view in self.graph.views.values() for node_id in view.source_nodes
            )
            if self.selected_node is not None:
                retained_nodes.add(self.selected_node)
            memory_mb = max(64, int(os.environ.get("ONEPIECE_FRAME_MEMORY_MB", "1024")))
            evicted = self.frame_access.enforce_memory_budget(
                memory_mb * 1024 * 1024,
                retained_nodes=retained_nodes,
            )
            if evicted:
                self.status.set(f"{self.status.get()} · evicted {len(evicted)} cached DataFrame(s)")
            self.run_button.configure(state="normal")
            self.run_graphs_button.configure(state="normal")
            self._run_thread = None
        else:
            now = time.monotonic()
            if self._run_trace_dirty and now - self._last_run_trace_refresh >= 0.5:
                self._redraw_canvas_trace()
                self._last_run_trace_refresh = now
                self._run_trace_dirty = False
            self.root.after(30, self._poll_run)

    def _mark_edge_target_materialized(self, edge_id: str) -> None:
        """Turn a just-published visible result node green without a full redraw."""

        edge = self.graph.edges.get(edge_id)
        if edge is None:
            return
        self.canvas.itemconfigure(f"node-fill:{edge.target_node}", fill="#dcfce7")

    def _export_all_views_to_pdf(self) -> bool:
        """Render every declared view and publish PDFs plus reusable PNG previews."""
        from matplotlib import pyplot as plt

        if self.project_path is None:
            return False
        images_directory = self.project_path.parent / "images"
        temporary_files: list[tuple[Path, Path]] = []
        exported_graphs: dict[str, tuple[str, str]] = {}
        figures: list[object] = []
        try:
            destinations: set[Path] = set()
            total_views = len(self.graph.views)
            for position, view in enumerate(self.graph.views.values(), start=1):
                self.status.set(
                    f"Rendering graph {position}/{total_views}: {view.title or view.id}"
                )
                self._run_progress_current.set(
                    f"Rendering graph {position}/{total_views}: {view.title or view.id}"
                )
                export_name = _validated_view_export_name(_view_export_name(view))
                destination = images_directory / Path(export_name).with_suffix(".pdf").name
                if destination in destinations:
                    raise ValueError(f"More than one saved graph exports to {destination.name!r}")
                destinations.add(destination)
                figure = self._figure_for_view(view.id)
                figures.append(figure)
                temporary = images_directory / f".{destination.name}.{uuid4().hex}.tmp"
                _save_rendered_figure(figure, temporary, file_format="pdf", tight=True)
                temporary_files.append((temporary, destination))
                preview_destination = destination.with_suffix(".preview.png")
                preview_temporary = images_directory / (
                    f".{preview_destination.name}.{uuid4().hex}.tmp"
                )
                _save_rendered_figure(
                    figure,
                    preview_temporary,
                    file_format="png",
                    dpi=100,
                    tight=True,
                )
                temporary_files.append((preview_temporary, preview_destination))
                exported_graphs[view.id] = (
                    str(destination.relative_to(self.project_path.parent)),
                    str(preview_destination.relative_to(self.project_path.parent)),
                )
                self._publish_graph_gallery_preview(view.id, figure)
                self.root.update_idletasks()
            for temporary, destination in temporary_files:
                os.replace(temporary, destination)
            self._last_exported_graphs = exported_graphs
            self._write_current_manifest()
        except Exception as exc:
            for temporary, _destination in temporary_files:
                temporary.unlink(missing_ok=True)
            messagebox.showerror("Could not export all graphs", str(exc), parent=self.root)
            self.status.set(f"Graph PDF export failed: {exc}")
            return False
        finally:
            for figure in figures:
                if not _is_plotly_figure(figure):
                    plt.close(figure)
        self.status.set(
            f"Export all graphs complete: saved {len(exported_graphs)} PDF(s) in {images_directory}"
        )
        return True

    def _figure_for_view(self, view_id: str) -> object:
        return self.session.renderer.render(self.graph, view_id)

    @staticmethod
    def _empty_view_figure(view: object) -> object:
        from matplotlib.figure import Figure

        figure = Figure(figsize=(9.5, 6.2), dpi=100)
        axis = figure.add_subplot(111)
        axis.set_axis_off()
        axis.text(
            0.5,
            0.5,
            "No eligible rows are available for this graph.",
            ha="center",
            va="center",
            fontsize=14,
            transform=axis.transAxes,
        )
        axis.set_title(str(getattr(view, "title", "") or getattr(view, "id", "")))
        return figure

    def _view_frame(
        self, view: object, configuration: dict[str, object]
    ) -> tuple[str, pd.DataFrame]:
        source_nodes = tuple(getattr(view, "source_nodes", ()))
        node_id = str(configuration.get("node_id", source_nodes[0] if source_nodes else ""))
        try:
            frame = self.session.frame_for_compute(node_id)
        except KeyError:
            raise ValueError(
                f"Saved graph {getattr(view, 'id', '')!r} needs unmaterialized node {node_id!r}"
            ) from None
        return node_id, frame

    def _reaction_profile_figure(self, view: object, configuration: dict[str, object]) -> object:
        from matplotlib.figure import Figure

        node_id, frame = self._view_frame(view, configuration)
        required = {"state_order", "reaction_state", "rxnE", "surface_ref_name"}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"Prepared reaction-profile DataFrame is missing columns: {missing}")
        title = str(configuration.get("title", self.graph.nodes[node_id].name))
        figure = Figure(figsize=(10, 6.5), dpi=100)
        axis = figure.add_subplot(111)
        label_column = "surface_label" if "surface_label" in frame else "surface_ref_name"
        for surface, rows in frame.groupby(label_column, sort=True, dropna=False):
            ordered = rows.sort_values(["state_order", "rxnE"])
            axis.plot(
                ordered["state_order"], ordered["rxnE"], marker="o", alpha=0.78, label=str(surface)
            )
        labels = (
            frame[["state_order", "reaction_state"]].drop_duplicates().sort_values("state_order")
        )
        axis.set_xticks(
            labels["state_order"].astype(float),
            labels["reaction_state"].astype(str),
            rotation=35,
            ha="right",
        )
        axis.set_xlabel("Prepared reaction state")
        axis.set_ylabel("Reaction free energy / eV")
        axis.set_title(title)
        axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
        axis.grid(True, alpha=0.25)
        if frame[label_column].nunique(dropna=False) <= 20:
            axis.legend(loc="best", fontsize=8)
        figure.tight_layout()
        return figure

    def _adsorbate_comparison_figure(
        self, view: object, configuration: dict[str, object]
    ) -> object:
        import numpy as np
        from matplotlib.figure import Figure

        node_id, frame = self._view_frame(view, configuration)
        required = {"surface_ref_name", "rxnE", "reaction_state", "state_order"}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(
                f"Prepared adsorbate-comparison DataFrame is missing columns: {missing}"
            )
        title = str(configuration.get("title", self.graph.nodes[node_id].name))
        label_column = "surface_label" if "surface_label" in frame else "surface_ref_name"
        display = frame.assign(
            _comparison_panel=frame["comparison_panel"]
            if "comparison_panel" in frame
            else "Prepared calculations",
            _calculation_label=frame["calculation_label"]
            if "calculation_label" in frame
            else frame[label_column],
        )
        panels = list(display.groupby("_comparison_panel", sort=True, dropna=False))
        column_count = min(2, max(1, len(panels)))
        row_count = max(1, (len(panels) + column_count - 1) // column_count)
        figure = Figure(figsize=(11.5, max(6.5, 3.4 * row_count)), dpi=100)
        axes = list(figure.subplots(row_count, column_count, squeeze=False).flat)
        for axis, (panel, rows) in zip(axes, panels, strict=False):
            ordered = rows.sort_values([label_column, "Name"], na_position="last")
            positions = np.arange(len(ordered), dtype=float)
            seen_surfaces: set[str] = set()
            for position, (_, calculation) in enumerate(ordered.iterrows()):
                surface = str(calculation[label_column])
                axis.bar(
                    position,
                    float(calculation["rxnE"]),
                    width=0.78,
                    alpha=0.82,
                    label=surface if surface not in seen_surfaces else "_nolegend_",
                )
                seen_surfaces.add(surface)
            axis.set_xticks(
                positions,
                ordered["_calculation_label"].astype(str),
                rotation=70,
                ha="right",
                fontsize=7,
            )
            axis.set_xlabel("Calculation")
            axis.set_ylabel("Reaction free energy / eV")
            axis.set_title(str(panel), fontsize=10)
            axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
            axis.grid(True, axis="y", alpha=0.25)
            if seen_surfaces:
                axis.legend(loc="best", fontsize=7)
        for axis in axes[len(panels) :]:
            axis.set_visible(False)
        figure.suptitle(title)
        figure.tight_layout(rect=(0, 0, 1, 0.98))
        return figure

    @staticmethod
    def _font_size(configuration: dict[str, object], name: str, default: int) -> float:
        values = configuration.get("font_sizes", {})
        return float(values.get(name, default)) if isinstance(values, dict) else float(default)

    def _phase_temperature_figure(self, view: object, configuration: dict[str, object]) -> object:
        import numpy as np

        node_id, source = self._view_frame(view, configuration)
        expression = str(configuration.get("expression", "phase_expression"))
        label_column = str(configuration.get("legend_label", "Name"))
        if expression not in source or label_column not in source:
            raise ValueError(
                f"Phase graph {getattr(view, 'id', '')!r} is missing {expression!r} or {label_column!r}"
            )
        frame = source.copy()
        clean_reference = str(configuration.get("clean_reference", "clean reference"))
        composition_element = (
            _composition_element_from_reference(clean_reference)
            if label_column == "alloy_percent"
            else None
        )
        if composition_element is None:
            frame["Name"] = frame[label_column].astype(str)
        else:
            frame["Name"] = frame[label_column].map(
                lambda value: _format_composition_phase_label(value, composition_element)
            )
            clean_reference = _format_composition_phase_label(clean_reference, composition_element)
        displayed_ratio = str(configuration.get("displayed_ratio", "h2_over_h2o"))
        displayed_bounds = (
            10.0 ** float(configuration.get("ratio_log_min", -8)),
            10.0 ** float(configuration.get("ratio_log_max", 8)),
        )
        ratio_bounds = (
            (1.0 / displayed_bounds[1], 1.0 / displayed_bounds[0])
            if displayed_ratio == "h2o_over_h2"
            else displayed_bounds
        )
        from matplotlib.figure import Figure

        figure = Figure(figsize=(9.5, 6.2), dpi=100)
        axis = figure.add_subplot(111)
        try:
            result = build_ordered_phase_boundaries(
                frame,
                expression_column=expression,
                clean_reference_label=clean_reference,
                ordering_temperature_k=500.0,
                ratio_bounds=ratio_bounds,
            )
            plot_ordered_phase_boundaries(
                result,
                temperature_values=np.linspace(
                    float(configuration.get("temperature_min", 400)),
                    float(configuration.get("temperature_max", 800)),
                    121,
                ),
                ax=axis,
                title=None,
                plot_label_fontsize=self._font_size(configuration, "plot_labels", 10),
                legend_fontsize=self._font_size(configuration, "legend", 10),
                legend_ncol=int(configuration.get("legend_ncol", 3)),
                tick_fontsize=self._font_size(configuration, "ticks", 10),
                axis_label_fontsize=self._font_size(configuration, "axis_labels", 10),
                displayed_ratio=displayed_ratio,
                colors=tuple(configuration.get("colors", ())) or None,
                color_column=str(configuration.get("color_column", "alloy_percent")),
            )
        except ValueError as exc:
            if "boundaries cross" not in str(exc):
                raise
            clean = {column: np.nan for column in frame.columns}
            clean.update({"Name": clean_reference, expression: 0})
            robust = build_h2_h2o_temperature_phase_diagram(
                pd.concat([pd.DataFrame([clean]), frame], ignore_index=True),
                expression_column=expression,
                source_ratio_symbol="p_H2_over_p_H2O",
                ratio_log10_bounds=(
                    float(np.log10(ratio_bounds[0])),
                    float(np.log10(ratio_bounds[1])),
                ),
                temperature_bounds_k=(
                    float(configuration.get("temperature_min", 400)),
                    float(configuration.get("temperature_max", 800)),
                ),
            )
            plot_h2_h2o_temperature_phase_diagram(
                robust,
                ax=axis,
                title=None,
                legend_ncol=int(configuration.get("legend_ncol", 3)),
                legend_fontsize=self._font_size(configuration, "legend", 10),
                colors=tuple(configuration.get("colors", ())) or None,
                color_column=str(configuration.get("color_column", "alloy_percent")),
            )
            axis.set_ylabel(
                r"$p(H_2O)/p(H_2)$" if displayed_ratio == "h2o_over_h2" else r"$p(H_2)/p(H_2O)$",
                fontsize=self._font_size(configuration, "axis_labels", 10),
            )
        return figure

    def _phase_fixed_temperature_figure(
        self, view: object, configuration: dict[str, object]
    ) -> object:
        raw_panels = configuration.get("panels", ())
        if not isinstance(raw_panels, list) or not raw_panels:
            raise ValueError(f"Fixed-temperature graph {getattr(view, 'id', '')!r} has no panels")
        panels: dict[str, object] = {}
        for position, raw_panel in enumerate(raw_panels, start=1):
            panel = dict(raw_panel)
            node_id = str(panel["node_id"])
            try:
                frame = self.session.frame_for_compute(node_id)
            except KeyError as exc:
                raise ValueError(
                    f"Fixed-temperature graph needs unmaterialized node {node_id!r}"
                ) from exc
            if frame.empty:
                continue
            label = str(panel.get("title", self.graph.nodes[node_id].name))
            if label in panels:
                label = f"{label} ({position})"
            panels[label] = build_fixed_temperature_phase_intervals(
                frame,
                expression_column=str(panel.get("expression", "phase_expression")),
                label_column=str(panel.get("label", "alloy_percent")),
                color_column=str(configuration.get("color_column", "alloy_percent")),
                temperature_k=float(configuration.get("temperature", 500)),
                displayed_ratio_bounds=(
                    10.0 ** float(configuration.get("ratio_log_min", -8)),
                    10.0 ** float(configuration.get("ratio_log_max", 0)),
                ),
                clean_reference_label="clean reference",
            )
        if not panels:
            return self._empty_view_figure(view)
        figure, _axes = plot_fixed_temperature_phase_diagram(
            panels,
            colors=tuple(configuration.get("colors", ("#0072B2", "#F0F0F0", "#D55E00"))),
            co2_conversion_percentages=(
                float(configuration.get("conversion_one", 1)),
                float(configuration.get("conversion_two", 10)),
            ),
            plot_label_fontsize=self._font_size(configuration, "plot_labels", 10),
            legend_fontsize=self._font_size(configuration, "legend", 10),
            tick_fontsize=self._font_size(configuration, "ticks", 10),
            axis_label_fontsize=self._font_size(configuration, "axis_labels", 10),
            invert_x_axis=bool(configuration.get("invert_x_axis", True)),
            figsize=(
                float(configuration.get("figure_width", 11.0)),
                float(configuration.get("figure_height", 7.6)),
            ),
            x_axis_label=str(configuration.get("x_axis_label", r"$p(H_2O)/p(H_2)$")),
            colorbar_label=str(configuration.get("colorbar_label", "alloy %")),
            phase_label_rotation=float(configuration.get("phase_label_rotation", 90.0)),
        )
        return figure

    def save_project(self) -> None:
        selected = filedialog.asksaveasfilename(
            parent=self.root,
            defaultextension=".onepiece-v2.json",
            filetypes=[("OnePiece V2", "*.json")],
        )
        if not selected:
            return
        self._save_project_to(Path(selected).resolve(), include_materialized=False)

    def _save_project_to(self, target: Path, *, include_materialized: bool = False) -> bool:
        """Atomically save roots and, only for Run all graphs, derived frames."""

        data_path = target.with_suffix(".h5")
        temporary_data = data_path.with_suffix(data_path.suffix + ".tmp")
        temporary_json = target.with_suffix(target.suffix + ".tmp")
        manifest_path = target.with_suffix(".materializations.txt")
        temporary_manifest = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        try:
            self.graph.validate(self.registry)
            roots: dict[str, pd.DataFrame] = {}
            for node_id, node in self.graph.nodes.items():
                if not node.is_root:
                    continue
                if self.session.is_in_memory(node_id):
                    roots[node_id] = self.session.frame_for_compute(node_id)
                else:
                    roots[node_id] = self.source_frames[node_id]
            snapshots = dict(roots)
            materialized_nodes = [
                node_id
                for node_id in self.graph.nodes
                if include_materialized
                and not self.graph.nodes[node_id].is_root
                and node_id in self._valid_cached_nodes
            ]
            root_fingerprints = {
                node_id: dataframe_snapshot_fingerprint(pd.DataFrame(frame))
                for node_id, frame in roots.items()
            }
            node_materialization_keys = materialization_keys(
                self.graph, self.registry, root_fingerprints
            )
            self._root_fingerprints = root_fingerprints
            self._materialization_keys = node_materialization_keys
            _write_snapshot_hdf(temporary_data, snapshots)
            payload = {
                "format": "onepiece-dataframe-workbench-v2",
                "nodes": [asdict(node) for node in self.graph.nodes.values()],
                "edges": [asdict(edge) for edge in self.graph.edges.values()],
                "views": [asdict(view) for view in self.graph.views.values()],
                "snapshot_nodes": list(roots),
                "materialized_nodes": materialized_nodes,
                "materialization_fingerprint": materialization_fingerprint(
                    self.graph, self.registry
                ),
                "root_fingerprints": root_fingerprints,
                "materialization_keys": (
                    node_materialization_keys if include_materialized else root_fingerprints
                ),
                "materialization_policy": (
                    "name_indexed_column_delta_cache_v1" if include_materialized else "roots_only"
                ),
                "data_file": data_path.name,
                "data_sha256": hashlib.sha256(temporary_data.read_bytes()).hexdigest(),
            }
            if include_materialized:
                payload["asset_manifest_file"] = manifest_path.name
                write_asset_manifest(
                    temporary_manifest,
                    data_file=data_path.name,
                    graph=self.graph,
                    node_keys=node_materialization_keys,
                    graph_files=self._last_exported_graphs,
                    saved_nodes=set(roots) | set(materialized_nodes),
                    dataframe_files={
                        node_id: str(path.relative_to(target.parent))
                        for node_id, path in self._node_delta_files.items()
                    },
                )
            temporary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(temporary_data, data_path)
            os.replace(temporary_json, target)
            if include_materialized:
                os.replace(temporary_manifest, manifest_path)
        except Exception as exc:
            temporary_data.unlink(missing_ok=True)
            temporary_json.unlink(missing_ok=True)
            temporary_manifest.unlink(missing_ok=True)
            messagebox.showerror("Could not save project", str(exc), parent=self.root)
            return False
        self.project_path = target
        self._update_window_title()
        self.status.set(f"Saved {target.name}")
        return True

    def refresh(self) -> None:
        if self.selected_edge not in self.graph.edges:
            self.selected_edge = None
        trace = self.session.graph_trace(self.graph)
        self._draw_trace(trace)
        self._refresh_node_list()
        self._refresh_graph_list()
        if self.selected_edge in self.graph.edges:
            self._show_inspector_for("edge")
            self._show_edge_details(self.selected_edge)
        elif self.selected_node in self.graph.nodes:
            self._show_inspector_for("node")
            self._show_node_details(self.selected_node)
        else:
            self._collapse_inspector()
        messages = list(getattr(self, "_migration_warnings", ()))
        messages.extend(f"[{issue.code}] {issue.message}" for issue in trace.issues)
        if not messages:
            messages.append(
                "Graph is valid. Every derived node has one registered DataFrame-operation producer."
            )
        self.issues.configure(state="normal")
        self.issues.delete("1.0", "end")
        self.issues.insert("1.0", "\n".join(messages))
        self.issues.configure(state="disabled")

    def _refresh_node_list(self) -> None:
        self._node_ids = list(self.graph.nodes)
        self.node_list.delete(0, "end")
        selected_index: int | None = None
        for index, node_id in enumerate(self._node_ids):
            node = self.graph.nodes[node_id]
            summary = self.frame_access.summary(node_id)
            marker = "●" if summary is not None else "○"
            shape = (
                f"{summary.row_count:,} × {summary.column_count}"
                if summary is not None
                else "pending"
            )
            self.node_list.insert("end", f"{marker} {node.name}  ·  {shape}")
            if node_id == self.selected_node:
                selected_index = index
        if selected_index is not None:
            self.node_list.selection_set(selected_index)
            self.node_list.see(selected_index)

    def _refresh_graph_list(self) -> None:
        self.graph_list.delete(*self.graph_list.get_children())
        self._graph_gallery_preview_labels.clear()
        for child in self.graph_gallery_content.winfo_children():
            child.destroy()
        if not self.graph.views:
            ttk.Label(
                self.graph_gallery_content,
                text="Saved graphs will appear here.",
                foreground="#64748b",
                padding=24,
            ).pack(anchor="center")
        ordered_views = sorted(
            self.graph.views.values(),
            key=lambda view: (
                view.view_type.replace("_", " ").casefold(),
                (view.title or view.id).casefold(),
            ),
        )
        sections: dict[str, ttk.Frame] = {}
        section_counts: dict[str, int] = {}
        for view in ordered_views:
            self.graph_list.insert(
                "",
                "end",
                iid=view.id,
                text=view.title or view.id,
                values=(view.view_type, ", ".join(view.source_nodes), _view_export_name(view)),
            )
            section_key = view.view_type.replace("_", " ").title()
            if section_key not in sections:
                section = ttk.Frame(self.graph_gallery_content)
                section.pack(fill="x", expand=True, pady=(0, 14))
                ttk.Label(
                    section,
                    text=section_key,
                    font=("TkDefaultFont", 11, "bold"),
                ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 6))
                tile_grid = ttk.Frame(section)
                tile_grid.grid(row=1, column=0, columnspan=3, sticky="ew")
                for column in range(3):
                    tile_grid.columnconfigure(column, weight=1, uniform="graph-tile")
                sections[section_key] = tile_grid
                section_counts[section_key] = 0
            tile_grid = sections[section_key]
            tile_index = section_counts[section_key]
            section_counts[section_key] += 1
            card = ttk.Frame(tile_grid, padding=8, relief="ridge")
            card.grid(
                row=tile_index // 3,
                column=tile_index % 3,
                sticky="nsew",
                padx=(0 if tile_index % 3 == 0 else 5, 5),
                pady=(0, 8),
            )
            ttk.Label(
                card,
                text=view.title or view.id,
                font=("TkDefaultFont", 10, "bold"),
                wraplength=275,
                justify="left",
            ).pack(anchor="w")
            ttk.Label(
                card,
                text=f"{len(view.source_nodes)} DataFrame source(s)",
                foreground="#475569",
            ).pack(anchor="w", pady=(2, 0))
            ttk.Label(
                card,
                text=_view_export_name(view),
                foreground="#475569",
                wraplength=275,
            ).pack(anchor="w", pady=(1, 5))
            preview = ttk.Label(
                card,
                image=self._graph_gallery_images.get(view.id),
                text=(
                    "Preview available — select this graph to load it"
                    if view.id in self._loaded_graph_files
                    and view.id not in self._graph_gallery_images
                    else (
                        "Graph not rendered yet"
                        if view.id not in self._graph_gallery_images
                        else ""
                    )
                ),
                anchor="center",
                foreground="#64748b",
                padding=4,
                wraplength=260,
            )
            preview.pack(fill="both", expand=True, pady=(0, 5))
            self._graph_gallery_preview_labels[view.id] = preview
            ttk.Button(
                card,
                text="Open",
                command=lambda view_id=view.id: self.open_view(view_id),
            ).pack(anchor="e")

    def _publish_graph_gallery_preview(
        self,
        view_id: str,
        figure: object,
        *,
        plotly_png: bytes | None = None,
    ) -> None:
        """Publish one completed Matplotlib or Plotly figure into the gallery."""
        from PIL import Image, ImageTk

        if plotly_png is not None:
            stream = io.BytesIO(plotly_png)
        else:
            stream = io.BytesIO()
            _save_rendered_figure(figure, stream, file_format="png", dpi=80, tight=True)
            stream.seek(0)
        with Image.open(stream) as source:
            preview = source.copy()
        preview.thumbnail((300, 170))
        image = ImageTk.PhotoImage(preview, master=self.root)
        self._graph_gallery_images[view_id] = image
        label = self._graph_gallery_preview_labels.get(view_id)
        if label is None or not label.winfo_exists():
            self._refresh_graph_list()
            label = self._graph_gallery_preview_labels.get(view_id)
        if label is not None and label.winfo_exists():
            label.configure(image=image, text="")

    @staticmethod
    def _set_text(widget: tk.Text, value: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", value)
        widget.configure(state="disabled")

    def _show_node_details(self, node_id: str) -> None:
        node = self.graph.nodes[node_id]
        handle = self.frame_access.handle(node_id)
        atomic_child = self._atomic_frame_child(node_id) if node.is_root else None
        if node.is_root:
            self.create_atomic_frame_button.configure(
                text="Open AtomicFrame" if atomic_child is not None else "Create AtomicFrame",
                state="normal" if handle is not None else "disabled",
            )
        self.inspector_title.configure(text=node.name)
        producer = next(
            (edge for edge in self.graph.edges.values() if edge.target_node == node_id), None
        )
        self.run_until_button.configure(state="normal" if producer is not None else "disabled")
        operation_state = "normal" if producer is not None else "disabled"
        self.preview_operation_button.configure(state=operation_state)
        self.edit_operation_button.configure(state=operation_state)
        self.change_inputs_button.configure(state=operation_state)
        self.delete_operation_button.configure(state=operation_state)
        self.export_selected_button.configure(state="normal" if handle is not None else "disabled")
        self.export_all_structures_button.configure(
            state="normal" if handle is not None else "disabled"
        )
        lines = [f"Node ID: {node_id}", f"Kind: {'root' if node.is_root else 'derived'}"]
        if handle is not None:
            lines.extend(
                [
                    f"Rows: {handle.row_count:,}",
                    f"Columns: {handle.column_count:,}",
                    f"Revision: {handle.revision_id}",
                ]
            )
        else:
            lines.append("State: not materialized")
        if producer is not None:
            lines.extend(
                [
                    "",
                    f"Producer: {producer.label or producer.operation_id}",
                    f"Operation: {producer.operation_id}",
                    f"Inputs: {', '.join(producer.source_nodes)}",
                    "",
                    "Parameters:",
                    json.dumps(producer.parameters, indent=2, default=str),
                ]
            )
        self._set_text(self.inspector_text, "\n".join(lines))
        self._show_networkx_node_info(node_id, "overview", select_tab=False)
        if handle is None:
            self._clear_table(selected_node_name=node.name)
            return
        self._populate_table(handle)
        schema_lines = [f"{column.name}\t{column.dtype}" for column in handle.columns]
        self._set_text(self.schema_text, "\n".join(schema_lines))
        history = []
        current = node_id
        producers = {edge.target_node: edge for edge in self.graph.edges.values()}
        while current in producers:
            edge = producers[current]
            record = self.executor.records.get(edge.id)
            suffix = (
                f" · {record.input_rows} → {record.output_rows} rows"
                if record is not None
                else " · restored cache"
            )
            history.append(f"{edge.label or edge.operation_id} [{edge.operation_id}]{suffix}")
            current = edge.source_nodes[0] if edge.source_nodes else ""
        if not history:
            history.append("Root DataFrame; no producing operation.")
        self._set_text(self.history_text, "\n".join(history))

    def _show_edge_details(self, edge_id: str) -> None:
        edge = self.graph.edges[edge_id]
        self.create_atomic_frame_button.pack_forget()
        record = self.executor.records.get(edge_id)
        self.inspector_title.configure(text=edge.label or edge.operation_id)
        for button in (
            self.run_until_button,
            self.preview_operation_button,
            self.edit_operation_button,
            self.change_inputs_button,
            self.delete_operation_button,
        ):
            button.configure(state="normal")
        target_handle = self.frame_access.handle(edge.target_node)
        self.export_selected_button.configure(
            state="normal" if target_handle is not None else "disabled"
        )
        self.export_all_structures_button.configure(
            state="normal" if target_handle is not None else "disabled"
        )
        lines = [
            f"Edge ID: {edge.id}",
            f"Operation: {edge.operation_id}",
            f"Inputs: {', '.join(edge.source_nodes)}",
            f"Output: {edge.target_node}",
        ]
        if record is not None:
            lines.extend(
                [
                    "",
                    f"Rows: {record.input_rows} → {record.output_rows}",
                ]
            )
        lines.extend(
            [
                "",
                "Parameters:",
                json.dumps(edge.parameters, indent=2, default=str),
                "",
                "Double-click the edge label to edit its label and parameters.",
            ]
        )
        self._set_text(self.inspector_text, "\n".join(lines))
        self._show_networkx_edge_info(edge_id, "overview", select_tab=False)

    def _show_networkx_node_info(
        self, node_id: str, command: str, *, select_tab: bool = True
    ) -> None:
        """Run one read-only NetworkX query for a workflow node."""

        import networkx as nx

        network = workflow_networkx_graph(self.graph)
        node = self.graph.nodes[node_id]
        predecessors = tuple(network.predecessors(node_id))
        successors = tuple(network.successors(node_id))
        commands: dict[str, tuple[str, object]] = {
            "overview": (
                "Node overview",
                {
                    "id": node_id,
                    "name": node.name,
                    "attributes": dict(network.nodes[node_id]),
                    "in_degree": network.in_degree(node_id),
                    "out_degree": network.out_degree(node_id),
                    "predecessors": predecessors,
                    "successors": successors,
                },
            ),
            "predecessors": ("Immediate predecessors", predecessors),
            "successors": ("Immediate successors", successors),
            "ancestors": ("All ancestors", tuple(nx.ancestors(network, node_id))),
            "descendants": ("All descendants", tuple(nx.descendants(network, node_id))),
            "incident_edges": (
                "Incident edges",
                {
                    "incoming": tuple(network.in_edges(node_id, data=True)),
                    "outgoing": tuple(network.out_edges(node_id, data=True)),
                },
            ),
            "shortest_paths": (
                "Shortest paths from roots",
                {
                    root: nx.shortest_path(network, root, node_id)
                    for root in network.nodes
                    if network.in_degree(root) == 0 and nx.has_path(network, root, node_id)
                },
            ),
            "topological_position": (
                "Topological position",
                tuple(nx.topological_sort(network)).index(node_id),
            ),
        }
        title, result = commands[command]
        self._set_text(
            self.networkx_text,
            f"{title}\nNode: {node.name} [{node_id}]\n\n{json.dumps(result, indent=2, default=str)}",
        )
        if select_tab:
            self.details_notebook.select(self.network_tab)

    def _show_networkx_edge_info(
        self, edge_id: str, command: str, *, select_tab: bool = True
    ) -> None:
        """Run one read-only NetworkX query for a workflow transformation edge."""

        import networkx as nx

        network = workflow_networkx_graph(self.graph)
        edge = self.graph.edges[edge_id]
        commands: dict[str, tuple[str, object]] = {
            "overview": (
                "Edge overview",
                {
                    "id": edge.id,
                    "label": edge.label,
                    "operation": edge.operation_id,
                    "sources": edge.source_nodes,
                    "target": edge.target_node,
                    "parameters": dict(edge.parameters),
                },
            ),
            "endpoints": (
                "Endpoint attributes",
                {
                    "sources": {
                        source: dict(network.nodes[source]) for source in edge.source_nodes
                    },
                    "target": dict(network.nodes[edge.target_node]),
                },
            ),
            "upstream": (
                "Upstream nodes",
                tuple(
                    sorted(
                        set(edge.source_nodes).union(
                            *(nx.ancestors(network, source) for source in edge.source_nodes)
                        )
                    )
                ),
            ),
            "downstream": (
                "Downstream nodes",
                tuple(sorted({edge.target_node, *nx.descendants(network, edge.target_node)})),
            ),
        }
        title, result = commands[command]
        self._set_text(
            self.networkx_text,
            f"{title}\nEdge: {edge.label or edge.operation_id} [{edge_id}]\n\n"
            f"{json.dumps(result, indent=2, default=str)}",
        )
        if select_tab:
            self.details_notebook.select(self.network_tab)

    def _show_node_networkx_menu(self, event: tk.Event[object], node_id: str) -> str:
        self.select_node(node_id)
        menu = tk.Menu(self.root, tearoff=False)
        for label, command in (
            ("Node overview", "overview"),
            ("Immediate predecessors", "predecessors"),
            ("Immediate successors", "successors"),
            ("All ancestors", "ancestors"),
            ("All descendants", "descendants"),
            ("Incident edges", "incident_edges"),
            ("Shortest paths from roots", "shortest_paths"),
            ("Topological position", "topological_position"),
        ):
            menu.add_command(
                label=label,
                command=lambda selected=command: self._show_networkx_node_info(node_id, selected),
            )
        menu.tk_popup(event.x_root, event.y_root)
        return "break"

    def _show_edge_networkx_menu(self, event: tk.Event[object], edge_id: str) -> str:
        self.select_edge(edge_id)
        menu = tk.Menu(self.root, tearoff=False)
        for label, command in (
            ("Edge overview", "overview"),
            ("Endpoint attributes", "endpoints"),
            ("Upstream nodes", "upstream"),
            ("Downstream nodes", "downstream"),
        ):
            menu.add_command(
                label=label,
                command=lambda selected=command: self._show_networkx_edge_info(edge_id, selected),
            )
        menu.tk_popup(event.x_root, event.y_root)
        return "break"

    def _atomic_frame_child(self, root_node_id: str) -> str | None:
        """Return the sole AtomicFrame child declared for one root, if any."""

        return next(
            (
                edge.target_node
                for edge in self.graph.edges.values()
                if edge.operation_id == "structures.atom_table"
                and edge.source_nodes == (root_node_id,)
            ),
            None,
        )

    def create_or_open_atomic_frame(self) -> None:
        """Create the one registered AtomicFrame child allowed for a root."""

        root_id = self.selected_node
        if root_id not in self.graph.nodes or not self.graph.nodes[root_id].is_root:
            messagebox.showinfo(
                "AtomicFrame",
                "Select a root Calculation Frame first.",
                parent=self.root,
            )
            return
        existing = self._atomic_frame_child(root_id)
        if existing is not None:
            self.select_node(existing)
            return
        handle = self.frame_access.handle(root_id)
        if handle is None:
            messagebox.showinfo(
                "AtomicFrame",
                "The selected root must be materialized first.",
                parent=self.root,
            )
            return
        columns = {column.name for column in handle.columns}
        if "struc" not in columns:
            messagebox.showerror(
                "AtomicFrame",
                "The selected root has no materialized ASE 'struc' column.",
                parent=self.root,
            )
            return
        source = self.session.frame_for_compute(root_id)
        has_structure = (
            source["struc"]
            .map(
                lambda value: (
                    hasattr(value, "get_chemical_symbols") and hasattr(value, "get_positions")
                )
            )
            .any()
        )
        if not bool(has_structure):
            messagebox.showerror(
                "AtomicFrame",
                "The 'struc' column does not contain any ASE structure objects.",
                parent=self.root,
            )
            return
        root_node = self.graph.nodes[root_id]
        root_position = list(self.graph.nodes).index(root_id)
        root_x = float(root_node.x if root_node.x else 80 + (root_position % 5) * 230)
        root_y = float(root_node.y if root_node.y else 70 + (root_position // 5) * 150)
        target_id = f"{root_id}__atomic_frame"
        suffix = 2
        while target_id in self.graph.nodes:
            target_id = f"{root_id}__atomic_frame_{suffix}"
            suffix += 1
        target = DataFrameNode(
            target_id,
            f"{root_node.name} · AtomicFrame",
            description=(
                "One row per atom from the root ASE struc objects and materialized "
                "ACF/Bader and magnetic-moment arrays."
            ),
            x=root_x,
            y=root_y + 150.0,
            display_columns=(
                "Name",
                "atom_index",
                "element",
                "atomic_charge_e",
                "atomic_magnetic_moment_muB",
            ),
        )
        edge_id = f"atomic_information_{root_id}"
        edge_suffix = 2
        while edge_id in self.graph.edges:
            edge_id = f"atomic_information_{root_id}_{edge_suffix}"
            edge_suffix += 1
        edge = DataFrameEdge(
            edge_id,
            (root_id,),
            target_id,
            "structures.atom_table",
            {"structure_column": "struc"},
            "Atomic information",
        )
        candidate = DataFrameGraph(
            nodes={**self.graph.nodes, target_id: target},
            edges={**self.graph.edges, edge_id: edge},
            views=self.graph.views,
        )
        candidate.validate(self.registry)
        self.graph = candidate
        self.selected_node = target_id
        self.selected_edge = None
        self.refresh()
        self.run_until_selected()

    def _clear_table(self, *, selected_node_name: str | None = None) -> None:
        self.frame_queries.cancel("table")
        if self._table_load_after is not None:
            self.root.after_cancel(self._table_load_after)
            self._table_load_after = None
        self._table_handle = None
        self._table_window_size = 0
        self._table_view_total_rows = 0
        self._active_table_cell = None
        self.table.delete(*self.table.get_children())
        self.table.configure(columns=())
        self.table_filter_button.configure(state="disabled")
        self.table_clear_view_button.configure(state="disabled")
        self.table_profile_button.configure(state="disabled")
        self.table_columns_button.configure(state="disabled")
        self.table_view_status.set(
            "Select a DataFrame"
            if selected_node_name is None
            else f"{selected_node_name} is not materialized"
        )
        self.table_y_scrollbar.set(0.0, 1.0)
        self.table_summary.configure(
            text=(
                "DataFrame is not materialized"
                if selected_node_name is None
                else f"{selected_node_name} is not materialized; run its producing operation"
            )
        )

    def _populate_table(self, handle: FrameHandle) -> None:
        self._table_handle = handle
        state = self._table_view_states.setdefault(handle.node_id, TableViewState())
        column_names = tuple(column.name for column in handle.columns)
        if state.sort_column not in column_names:
            state.sort_column = None
        if state.filter_column not in column_names:
            state.filter_column = None
            state.filter_text = ""
        self.table_filter_column_selector.configure(values=column_names)
        self.table_filter_column.set(
            state.filter_column or (column_names[0] if column_names else "")
        )
        self.table_filter_text.set(state.filter_text)
        self.table_filter_button.configure(state="normal")
        self.table_clear_view_button.configure(state="normal")
        self.table_profile_button.configure(state="normal")
        self.table_columns_button.configure(state="normal")
        self.table.delete(*self.table.get_children())
        if state.visible_columns is not None:
            visible = tuple(column for column in state.visible_columns if column in column_names)
            state.visible_columns = visible or None
        columns = state.visible_columns or column_names
        self.table.configure(columns=columns)
        for column in columns:
            self.table.heading(
                column,
                text=self._table_heading_text(column, state),
                command=lambda selected=column: self._toggle_table_sort(selected),
            )
            self.table.column(column, width=max(90, min(240, len(column) * 9)), stretch=False)
        self.table.delete(*self.table.get_children())
        self.table_summary.configure(
            text=(
                f"Schema loaded: {handle.row_count:,} rows · {handle.column_count:,} columns · "
                "table values load when visible"
            )
        )
        self._schedule_table_window(handle)

    def _table_tab_is_visible(self) -> bool:
        return hasattr(self, "details_notebook") and self.details_notebook.select() == str(
            self.table_tab
        )

    def _schedule_table_window(self, handle: FrameHandle | None = None) -> None:
        if handle is not None:
            self._table_handle = handle
        if self._table_handle is None or not self._table_tab_is_visible():
            return
        if self._table_load_after is not None:
            self.root.after_cancel(self._table_load_after)
        node_id = self._table_handle.node_id
        revision_id = self._table_handle.revision_id
        self._table_load_after = self.root.after_idle(
            lambda: self._finish_table_window_load(node_id, revision_id)
        )

    def _finish_table_window_load(self, node_id: str, revision_id: str) -> None:
        self._table_load_after = None
        handle = self._table_handle
        if (
            handle is None
            or handle.node_id != node_id
            or handle.revision_id != revision_id
            or not self._table_tab_is_visible()
        ):
            return
        self._render_table_window()

    def _details_tab_changed(self, _event: object | None = None) -> None:
        if self._table_tab_is_visible():
            self._schedule_table_window()

    def _visible_table_rows(self) -> int:
        row_height_value = ttk.Style(self.root).lookup("Treeview", "rowheight")
        try:
            row_height = max(1, int(row_height_value))
        except (TypeError, ValueError):
            row_height = 20
        height = self.table.winfo_height()
        if height <= 1:
            try:
                return max(1, int(self.table.cget("height")))
            except (TypeError, ValueError, tk.TclError):
                return 1
        return max(1, height // row_height - 1)

    def _render_table_window(self) -> None:
        handle = self._table_handle
        if handle is None:
            return
        current = self.frame_access.handle(handle.node_id)
        if current is None:
            self._clear_table()
            return
        if current.revision_id != handle.revision_id:
            handle = current
            self._table_handle = current
            self._active_table_view_state().row_start = 0
        state = self._active_table_view_state()
        window_size = min(self.frame_access.max_slice_rows, self._visible_table_rows())
        max_start = max(0, handle.row_count - window_size)
        state.row_start = max(0, min(state.row_start, max_start))
        sort_keys = (
            ((state.sort_column, state.sort_ascending),) if state.sort_column is not None else ()
        )
        contains_filter = (
            (state.filter_column, state.filter_text)
            if state.filter_column is not None and state.filter_text
            else None
        )
        request_id, future = self.frame_queries.submit_slice(
            "table",
            node_id=handle.node_id,
            revision_id=handle.revision_id,
            row_start=state.row_start,
            row_count=min(window_size, handle.row_count),
            sort_keys=sort_keys,
            contains_filter=contains_filter,
        )
        self.table_summary.configure(text="Loading visible rows…")
        self.root.after(
            10,
            lambda: self._poll_table_window(
                request_id, future, handle, window_size, sort_keys, contains_filter
            ),
        )

    def _poll_table_window(
        self,
        request_id: str,
        future: Future[FrameSlice],
        handle: FrameHandle,
        window_size: int,
        sort_keys: tuple[tuple[str, bool], ...],
        contains_filter: tuple[str, str] | None,
    ) -> None:
        if not self.frame_queries.is_current("table", request_id):
            return
        if not future.done():
            self.root.after(
                10,
                lambda: self._poll_table_window(
                    request_id, future, handle, window_size, sort_keys, contains_filter
                ),
            )
            return
        try:
            display = future.result()
        except Exception as exc:
            self.table_summary.configure(text=f"Could not load visible rows: {exc}")
            return
        current = self._table_handle
        if (
            current is None
            or current.node_id != handle.node_id
            or current.revision_id != handle.revision_id
        ):
            return
        state = self._active_table_view_state()
        filtered_max_start = max(0, display.total_rows - window_size)
        if state.row_start > filtered_max_start:
            state.row_start = filtered_max_start
            next_request, next_future = self.frame_queries.submit_slice(
                "table",
                node_id=handle.node_id,
                revision_id=handle.revision_id,
                row_start=state.row_start,
                row_count=min(window_size, handle.row_count),
                sort_keys=sort_keys,
                contains_filter=contains_filter,
            )
            self.root.after(
                10,
                lambda: self._poll_table_window(
                    next_request,
                    next_future,
                    handle,
                    window_size,
                    sort_keys,
                    contains_filter,
                ),
            )
            return
        self._publish_table_window(display, window_size)

    def _publish_table_window(self, display: FrameSlice, window_size: int) -> None:
        """Publish a completed revision-checked slice on the Tk thread."""

        self._table_window_size = window_size
        self._table_view_total_rows = display.total_rows
        self._active_table_cell = None
        self.table.delete(*self.table.get_children())
        visible_columns = tuple(map(str, self.table.cget("columns")))
        source_positions = {column: position for position, column in enumerate(display.columns)}
        for index, row in zip(display.index, display.values, strict=True):
            self.table.insert(
                "",
                "end",
                text=str(index),
                values=tuple(
                    self._display_value(row[source_positions[column]]) for column in visible_columns
                ),
            )
        if display.total_rows:
            self.table_y_scrollbar.set(
                display.row_start / display.total_rows,
                display.row_stop / display.total_rows,
            )
        else:
            self.table_y_scrollbar.set(0.0, 1.0)
        if display.total_rows:
            summary = (
                f"Showing rows {display.row_start + 1:,}–{display.row_stop:,} of "
                f"{display.total_rows:,}"
                + (
                    f" matching {display.source_total_rows:,} source rows"
                    if display.total_rows != display.source_total_rows
                    else ""
                )
                + f" · {len(visible_columns):,}/{len(display.columns):,} columns · view only"
            )
        else:
            summary = (
                f"Showing 0 of 0 matching {display.source_total_rows:,} source rows · "
                f"{len(visible_columns):,}/{len(display.columns):,} columns · view only"
            )
        self.table_summary.configure(text=summary)
        state = self._active_table_view_state()
        if state.filter_column is not None and state.filter_text:
            self.table_view_status.set(
                f"{display.total_rows:,} matches · {state.filter_column} contains "
                f"{state.filter_text!r}"
            )
            self.status.set(
                f"View filter applied: {display.total_rows:,} matching rows; "
                "workflow DataFrame unchanged"
            )
        else:
            self.table_view_status.set("No view filter")

    def _active_table_view_state(self) -> TableViewState:
        if self._table_handle is None:
            raise RuntimeError("No DataFrame table is active")
        return self._table_view_states.setdefault(self._table_handle.node_id, TableViewState())

    def _visible_table_tsv(self, items: tuple[str, ...] | None = None) -> str:
        columns = tuple(map(str, self.table.cget("columns")))
        rows = items if items is not None else self.table.get_children()
        output = io.StringIO()
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        for item in rows:
            writer.writerow(self.table.item(item, "values"))
        return output.getvalue()

    def _clipboard(self, value: str, message: str) -> str:
        self.root.clipboard_clear()
        self.root.clipboard_append(value)
        self.status.set(message)
        return "break"

    def _select_table_cell(self, event: tk.Event[object]) -> None:
        item = self.table.identify_row(event.y)
        token = self.table.identify_column(event.x)
        if not item or not token.startswith("#"):
            return
        try:
            position = int(token[1:]) - 1
        except ValueError:
            return
        self._active_table_cell = (item, position)

    def _show_table_context_menu(self, event: tk.Event[object]) -> str:
        region = self.table.identify_region(event.x, event.y)
        token = self.table.identify_column(event.x)
        try:
            position = int(token.removeprefix("#")) - 1
        except ValueError:
            return "break"
        columns = tuple(map(str, self.table.cget("columns")))
        if not 0 <= position < len(columns):
            return "break"
        column = columns[position]
        menu = tk.Menu(self.table, tearoff=False)
        if region == "heading":
            menu.add_command(
                label="Sort ascending",
                command=lambda: self._set_table_sort(column, True),
            )
            menu.add_command(
                label="Sort descending",
                command=lambda: self._set_table_sort(column, False),
            )
            menu.add_command(label="Reset sorting", command=self.reset_table_sort)
            menu.add_command(label="Fit column widths", command=self.auto_fit_columns)
            menu.add_separator()
            menu.add_command(
                label="Visualize value counts…",
                command=lambda: self.open_pie_chart(
                    initial_node_id=self.selected_node,
                    initial_column_position=position,
                ),
            )
            menu.add_command(
                label="Copy column name",
                command=lambda: self._clipboard(column, f"Copied column name: {column}"),
            )
            menu.add_command(
                label="Copy visible column values",
                command=lambda: self.copy_column(position),
            )
            menu.add_separator()
            menu.add_command(
                label="Explain this column",
                command=lambda: self.explain_column(column),
            )
            menu.add_command(
                label="Go to producing edge",
                command=lambda: self.go_to_producing_edge(column),
            )
        elif region in {"cell", "tree"}:
            item = self.table.identify_row(event.y)
            if not item:
                return "break"
            self.table.selection_set(item)
            self._active_table_cell = (item, position)
            menu.add_command(label="Copy cell", command=self.copy_selected_cell)
            menu.add_command(label="Copy row as dictionary", command=self.copy_row_as_dict)
            if "Path" in columns:
                menu.add_command(
                    label="Reveal calculation folder",
                    command=lambda: self.reveal_calculation_folder(item),
                )
            menu.add_command(
                label="Filter by this value",
                command=lambda: self.filter_by_selected_value(item, position),
            )
            menu.add_command(
                label="Visualize this column…",
                command=lambda: self.open_pie_chart(
                    initial_node_id=self.selected_node,
                    initial_column_position=position,
                ),
            )
        else:
            return "break"
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()
        return "break"

    def _set_table_sort(self, column: str, ascending: bool) -> None:
        if self._table_handle is None:
            return
        state = self._active_table_view_state()
        state.sort_column = column
        state.sort_ascending = bool(ascending)
        state.row_start = 0
        self._refresh_table_headings()
        self._render_table_window()

    def copy_column(self, position: int) -> str:
        columns = tuple(map(str, self.table.cget("columns")))
        if not 0 <= position < len(columns):
            return "break"
        output = io.StringIO()
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow([columns[position]])
        for item in self.table.get_children():
            values = self.table.item(item, "values")
            writer.writerow([values[position] if position < len(values) else ""])
        return self._clipboard(output.getvalue(), f"Copied visible values from {columns[position]}")

    def copy_row_as_dict(self) -> str:
        selected = self.table.selection()
        if not selected:
            return "break"
        columns = tuple(map(str, self.table.cget("columns")))
        values = self.table.item(selected[0], "values")
        payload = dict(zip(columns, values, strict=False))
        return self._clipboard(repr(payload), "Copied visible row as a Python dictionary")

    def filter_by_selected_value(self, item: str, position: int) -> None:
        columns = tuple(map(str, self.table.cget("columns")))
        values = self.table.item(item, "values")
        if not 0 <= position < len(columns) or position >= len(values):
            return
        self.table_filter_column.set(columns[position])
        self.table_filter_text.set(str(values[position]))
        self._apply_table_view_filter()

    def _producing_edge_for_column(
        self,
        node_id: str,
        column: str,
        visited: set[tuple[str, str]] | None = None,
    ) -> DataFrameEdge | None:
        visited = visited or set()
        marker = (node_id, column)
        if marker in visited:
            return None
        visited.add(marker)
        edge = next(
            (
                candidate
                for candidate in self.graph.edges.values()
                if candidate.target_node == node_id
            ),
            None,
        )
        if edge is None:
            return None
        record = self.executor.records.get(edge.id)
        if record is not None and column in {
            *record.added_columns,
            *record.modified_columns,
        }:
            return edge
        for source_id in edge.source_nodes:
            handle = self.frame_access.handle(source_id)
            if handle is not None and column in {item.name for item in handle.columns}:
                producer = self._producing_edge_for_column(source_id, column, visited)
                if producer is not None:
                    return producer
        return None

    def explain_column(self, column: str) -> None:
        if self._table_handle is None:
            return
        schema = {item.name: item.dtype for item in self._table_handle.columns}
        if column not in schema:
            return
        edge = self._producing_edge_for_column(self._table_handle.node_id, column)
        lines = [
            column,
            "=" * len(column),
            f"Data type: {schema[column]}",
            f"DataFrame: {self.graph.nodes[self._table_handle.node_id].name}",
            (
                f"Produced or last modified by {edge.label or edge.operation_id} "
                f"({edge.operation_id})."
                if edge is not None
                else "Source or inherited column; no producing operation is recorded."
            ),
        ]
        if edge is not None:
            lines.extend(("", "Parameters:", json.dumps(dict(edge.parameters), indent=2)))
        window = tk.Toplevel(self.root)
        window.title(f"Column explanation · {column}")
        window.geometry("700x430")
        window.transient(self.root)
        text = tk.Text(window, wrap="word", padx=14, pady=14)
        text.insert("1.0", "\n".join(lines))
        text.configure(state="disabled")
        text.pack(fill="both", expand=True)
        ttk.Button(window, text="Close", command=window.destroy).pack(anchor="e", padx=12, pady=10)
        self.status.set(f"Explained column {column}")

    def go_to_producing_edge(self, column: str) -> None:
        if self._table_handle is None:
            return
        edge = self._producing_edge_for_column(self._table_handle.node_id, column)
        if edge is None:
            messagebox.showinfo(
                "No producing edge",
                f"{column} is a source or inherited column.",
                parent=self.root,
            )
            return
        source = self.graph.nodes[edge.source_nodes[0]]
        target = self.graph.nodes[edge.target_node]
        self.workspace_tabs.select(0)
        self._center_canvas_on_graph_point(
            (source.x + 210.0 + target.x) / 2.0,
            (source.y + target.y + 88.0) / 2.0,
        )
        self.select_node(edge.target_node)
        self.status.set(f"Selected producing edge for {column}: {edge.label or edge.id}")

    def reveal_calculation_folder(self, item: str) -> None:
        columns = tuple(map(str, self.table.cget("columns")))
        if columns.count("Path") != 1:
            messagebox.showerror(
                "Cannot reveal calculation folder",
                "The visible table must expose exactly one canonical Path column.",
                parent=self.root,
            )
            return
        values = self.table.item(item, "values")
        position = columns.index("Path")
        if position >= len(values) or not str(values[position]).strip():
            messagebox.showerror(
                "Cannot reveal calculation folder",
                "The selected row has no canonical Path value.",
                parent=self.root,
            )
            return
        path = Path(str(values[position])).expanduser()
        if not path.is_dir():
            messagebox.showerror(
                "Calculation folder missing",
                f"Calculation folder does not exist:\n{path}",
                parent=self.root,
            )
            return
        command = (
            ["open", str(path)]
            if sys.platform == "darwin"
            else ["explorer", str(path)]
            if sys.platform.startswith("win")
            else ["xdg-open", str(path)]
        )
        try:
            subprocess.Popen(  # nosec B603
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            messagebox.showerror("Cannot reveal calculation folder", str(exc), parent=self.root)
            return
        self.status.set(f"Revealed calculation folder: {path}")

    def copy_selected_cell(self) -> str:
        active = self._active_table_cell
        if active is None:
            selected = self.table.selection()
            if not selected:
                return "break"
            active = (selected[0], 0)
        item, position = active
        values = self.table.item(item, "values")
        if not 0 <= position < len(values):
            return "break"
        return self._clipboard(str(values[position]), "Copied selected cell")

    def copy_selected_rows(self) -> str:
        selected = self.table.selection()
        if not selected:
            return "break"
        return self._clipboard(
            self._visible_table_tsv(tuple(selected)),
            f"Copied {len(selected)} visible row(s) as TSV",
        )

    def copy_visible_table(self) -> str:
        rows = self.table.get_children()
        if not rows:
            return "break"
        return self._clipboard(
            self._visible_table_tsv(), f"Copied {len(rows)} visible row(s) as TSV"
        )

    def select_all_rows(self) -> str:
        rows = self.table.get_children()
        self.table.selection_set(rows)
        self.status.set(f"Selected {len(rows)} visible row(s)")
        return "break"

    def reset_table_sort(self) -> None:
        if self._table_handle is None:
            return
        state = self._active_table_view_state()
        state.sort_column = None
        state.sort_ascending = True
        state.row_start = 0
        self._refresh_table_headings()
        self._render_table_window()
        self.status.set("Restored original table order; DataFrame unchanged")

    def auto_fit_columns(self) -> None:
        rows = self.table.get_children()[:100]
        for position, column in enumerate(self.table.cget("columns")):
            values = [str(self.table.item(item, "values")[position]) for item in rows]
            longest = max([len(str(column)), *(len(value) for value in values)], default=10)
            self.table.column(column, width=max(70, min(360, longest * 8 + 20)))
        self.status.set("Fitted column widths to visible values")

    def choose_visible_columns(self) -> None:
        if self._table_handle is None:
            return
        state = self._active_table_view_state()
        columns = tuple(column.name for column in self._table_handle.columns)
        selected = set(state.visible_columns or columns)
        dialog = tk.Toplevel(self.root)
        dialog.title("Choose table columns")
        dialog.geometry("480x560")
        dialog.transient(self.root)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=12)
        body.pack(fill="both", expand=True)
        ttk.Label(
            body,
            text=(
                "Choose one or more columns shown in the table. Click a column to "
                "toggle it; Command or Shift is not required. The workflow DataFrame "
                "is unchanged."
            ),
            wraplength=440,
        ).pack(anchor="w", pady=(0, 8))
        selection_frame = ttk.Frame(body)
        selection_frame.pack(fill="both", expand=True)
        selection_canvas = tk.Canvas(selection_frame, highlightthickness=0)
        selection_scrollbar = ttk.Scrollbar(
            selection_frame, orient="vertical", command=selection_canvas.yview
        )
        selection_canvas.configure(yscrollcommand=selection_scrollbar.set)
        selection_canvas.pack(side="left", fill="both", expand=True)
        selection_scrollbar.pack(side="right", fill="y")
        choices = ttk.Frame(selection_canvas)
        choices_window = selection_canvas.create_window((0, 0), window=choices, anchor="nw")
        column_variables = {column: tk.BooleanVar(value=column in selected) for column in columns}
        for column in columns:
            ttk.Checkbutton(
                choices,
                text=column,
                variable=column_variables[column],
            ).pack(fill="x", anchor="w", padx=4, pady=1)

        def resize_choices(_event: object) -> None:
            selection_canvas.configure(scrollregion=selection_canvas.bbox("all"))

        def resize_choice_width(event: tk.Event[object]) -> None:
            selection_canvas.itemconfigure(choices_window, width=event.width)

        choices.bind("<Configure>", resize_choices, add=True)
        selection_canvas.bind("<Configure>", resize_choice_width, add=True)

        def select_all() -> None:
            for variable in column_variables.values():
                variable.set(True)

        def select_none() -> None:
            for variable in column_variables.values():
                variable.set(False)

        def apply() -> None:
            visible = tuple(column for column in columns if column_variables[column].get())
            if not visible:
                messagebox.showinfo(
                    "Choose table columns",
                    "Keep at least one column selected.",
                    parent=dialog,
                )
                return
            state.visible_columns = None if visible == columns else visible
            dialog.destroy()
            self._populate_table(self._table_handle)
            self.status.set(
                f"Showing {len(visible):,} of {len(columns):,} columns; DataFrame unchanged"
            )

        buttons = ttk.Frame(body)
        buttons.pack(fill="x", pady=(10, 0))
        all_button = ttk.Button(buttons, text="All", command=select_all)
        all_button.pack(side="left")
        none_button = ttk.Button(buttons, text="None", command=select_none)
        none_button.pack(side="left", padx=(6, 0))
        ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side="right")
        apply_button = ttk.Button(buttons, text="Apply", command=apply)
        apply_button.pack(side="right", padx=6)
        self._last_visible_columns_dialog_controls = {
            "dialog": dialog,
            "column_variables": column_variables,
            "all_button": all_button,
            "none_button": none_button,
            "apply_button": apply_button,
        }

    def find_in_table(self) -> str:
        query = simpledialog.askstring(
            "Find in table",
            "Text or number to find in the visible table window:",
            initialvalue=self._find_text,
            parent=self.root,
        )
        if query is None:
            return "break"
        self._find_text = query
        needle = query.casefold()
        self._find_matches = [
            item
            for item in self.table.get_children()
            if any(needle in str(value).casefold() for value in self.table.item(item, "values"))
        ]
        self._find_cursor = -1
        return self.find_next()

    def find_next(self) -> str:
        if not self._find_matches:
            self.status.set(f"No visible rows match {self._find_text!r}")
            return "break"
        self._find_cursor = (self._find_cursor + 1) % len(self._find_matches)
        item = self._find_matches[self._find_cursor]
        self.table.selection_set(item)
        self.table.focus(item)
        self.table.see(item)
        self.status.set(
            f"Match {self._find_cursor + 1}/{len(self._find_matches)} for {self._find_text!r}"
        )
        return "break"

    def export_visible_table(self) -> None:
        rows = self.table.get_children()
        if not rows:
            messagebox.showinfo(
                "No visible table", "Select a materialized DataFrame first.", parent=self.root
            )
            return
        selected = filedialog.asksaveasfilename(
            parent=self.root,
            defaultextension=".tsv",
            filetypes=[("TSV", "*.tsv"), ("CSV", "*.csv")],
        )
        if not selected:
            return
        target = Path(selected).resolve()
        text = self._visible_table_tsv()
        if target.suffix.lower() == ".csv":
            reader = csv.reader(io.StringIO(text), delimiter="\t")
            output = io.StringIO()
            writer = csv.writer(output, lineterminator="\n")
            writer.writerows(reader)
            text = output.getvalue()
        target.write_text(text, encoding="utf-8")
        self.status.set(f"Exported {len(rows):,} visible rows to {target.name}")

    @staticmethod
    def _table_heading_text(column: str, state: TableViewState) -> str:
        if state.sort_column != column:
            return column
        return f"{column} {'▲' if state.sort_ascending else '▼'}"

    def _refresh_table_headings(self) -> None:
        if self._table_handle is None:
            return
        state = self._active_table_view_state()
        for column in (item.name for item in self._table_handle.columns):
            self.table.heading(
                column,
                text=self._table_heading_text(column, state),
                command=lambda selected=column: self._toggle_table_sort(selected),
            )

    def _toggle_table_sort(self, column: str) -> None:
        if self._table_handle is None:
            return
        state = self._active_table_view_state()
        if state.sort_column != column:
            state.sort_column = column
            state.sort_ascending = True
        elif state.sort_ascending:
            state.sort_ascending = False
        else:
            state.sort_column = None
            state.sort_ascending = True
        state.row_start = 0
        self._refresh_table_headings()
        self._render_table_window()

    def _apply_table_view_filter(self) -> str:
        if self._table_handle is None:
            self.status.set("Select a materialized DataFrame before applying a view filter")
            return "break"
        state = self._active_table_view_state()
        text = self.table_filter_text.get().strip()
        column = self.table_filter_column.get()
        state.filter_column = column if text and column else None
        state.filter_text = text
        state.row_start = 0
        try:
            self._render_table_window()
        except Exception as exc:
            self.status.set(f"Could not apply view filter: {exc}")
            messagebox.showerror("Could not apply view filter", str(exc), parent=self.root)
            return "break"
        if state.filter_column is None:
            self.status.set("View filter cleared; workflow DataFrame unchanged")
        else:
            self.status.set("Applying view filter; workflow DataFrame unchanged")
        return "break"

    def _clear_table_view_state(self) -> None:
        if self._table_handle is None:
            return
        node_id = self._table_handle.node_id
        self._table_view_states[node_id] = TableViewState()
        columns = tuple(column.name for column in self._table_handle.columns)
        self.table_filter_column.set(columns[0] if columns else "")
        self.table_filter_text.set("")
        self._refresh_table_headings()
        self._render_table_window()
        self.status.set("Table view cleared; workflow DataFrame unchanged")

    def _profile_table_column(self) -> None:
        if self._table_handle is None or (
            self._profile_thread is not None and self._profile_thread.is_alive()
        ):
            return
        node_id = self._table_handle.node_id
        column = self.table_filter_column.get()
        if not column:
            return
        self.table_profile_button.configure(state="disabled")
        self.table_view_status.set(f"Profiling {column}…")

        def worker() -> None:
            try:
                profile = self.frame_access.profile(node_id, column)
            except Exception as exc:
                self._profile_events.put(("failed", exc))
            else:
                self._profile_events.put(("complete", profile))

        self._profile_thread = threading.Thread(
            target=worker,
            name="onepiece-column-profile",
            daemon=True,
        )
        self._profile_thread.start()
        self.root.after(30, self._poll_column_profile)

    def _poll_column_profile(self) -> None:
        if self._profile_events.empty():
            self.root.after(30, self._poll_column_profile)
            return
        kind, value = self._profile_events.get_nowait()
        self._profile_thread = None
        self.table_profile_button.configure(
            state="normal" if self._table_handle is not None else "disabled"
        )
        if kind == "failed":
            self.table_view_status.set(f"Profile failed: {value}")
            return
        profile = value
        if (
            self._table_handle is None
            or self._table_handle.node_id != profile.node_id
            or self._table_handle.revision_id != profile.revision_id
        ):
            return
        text = (
            f"{profile.column}: {profile.unique_count:,} unique · {profile.missing_count:,} missing"
        )
        minimum = profile.minimum
        maximum = profile.maximum
        if minimum is not None or maximum is not None:
            text += f" · range {minimum}–{maximum}"
        self.table_view_status.set(text)

    def _table_yview(self, *args: object) -> None:
        handle = self._table_handle
        if handle is None or not args:
            return
        action = str(args[0])
        state = self._active_table_view_state()
        if action == "moveto" and len(args) >= 2:
            fraction = max(0.0, min(1.0, float(args[1])))
            state.row_start = round(fraction * self._table_view_total_rows)
        elif action == "scroll" and len(args) >= 3:
            amount = int(args[1])
            step = self._table_window_size if str(args[2]) == "pages" else 1
            state.row_start += amount * max(1, step)
        self._render_table_window()

    def _table_mousewheel(self, event: tk.Event[object]) -> str:
        if sys.platform == "darwin" and float(getattr(event, "delta", 0) or 0):
            self._table_scroll_remainder += -float(event.delta)
            rows = math.trunc(self._table_scroll_remainder)
            self._table_scroll_remainder -= rows
        else:
            rows = self._wheel_steps(event)
        if rows:
            self._active_table_view_state().row_start += rows
            self._render_table_window()
        return "break"

    def _table_horizontal_mousewheel(self, event: tk.Event[object]) -> str:
        """Scroll table columns without invoking lazy vertical row loading."""

        units = self._global_scroll_units(
            event,
            route_key=str(self.table),
            axis="x",
        )
        if units:
            self.table.xview_scroll(units, "units")
        return "break"

    def _table_scroll_pages(self, pages: int) -> str:
        self._active_table_view_state().row_start += int(pages) * max(1, self._table_window_size)
        self._render_table_window()
        return "break"

    def _table_move_to_row(self, row: int) -> str:
        self._active_table_view_state().row_start = int(row)
        self._render_table_window()
        return "break"

    def _table_move_to_end(self) -> str:
        if self._table_handle is not None:
            self._active_table_view_state().row_start = self._table_view_total_rows
            self._render_table_window()
        return "break"

    def _table_resized(self, _event: tk.Event[object]) -> None:
        if self._table_resize_after is not None:
            self.root.after_cancel(self._table_resize_after)
        self._table_resize_after = self.root.after(50, self._finish_table_resize)

    def _finish_table_resize(self) -> None:
        self._table_resize_after = None
        if self._table_handle is None or not self._table_tab_is_visible():
            return
        visible_rows = min(self.frame_access.max_slice_rows, self._visible_table_rows())
        if visible_rows != self._table_window_size:
            self._render_table_window()

    def _draw_trace(self, trace: GraphTrace) -> None:
        self.canvas.delete("all")
        zoom = self._canvas_zoom
        overview = zoom <= 0.30
        node_width = 210.0 * zoom
        node_height = 88.0 * zoom
        positions: dict[str, tuple[float, float]] = {}
        layered = self.canvas_layout_mode.get() == CANVAS_LAYOUT_LAYERED
        if layered:
            try:
                layout_positions = self._networkx_canvas_positions()
            except ValueError:
                # Validation diagnostics remain authoritative for invalid graphs.
                layout_positions = {}
            for index, node in enumerate(trace.nodes):
                point = self._layered_position_overrides.get(node.id)
                if point is None:
                    point = layout_positions.get(
                        node.id, (80 + (index % 5) * 330, 70 + (index // 5) * 125)
                    )
                positions[node.id] = (point[0] * zoom, point[1] * zoom)
        else:
            for index, node in enumerate(trace.nodes):
                model = self.graph.nodes[node.id]
                x = (model.x if model.x else 80 + (index % 5) * 230) * zoom
                y = (model.y if model.y else 70 + (index // 5) * 150) * zoom
                positions[node.id] = (x, y)

        view_positions: dict[str, tuple[float, float]] = {}
        default_view_x = (
            max((position[0] for position in positions.values()), default=0) + 260 * zoom
        )
        for index, view in enumerate(self.graph.views.values()):
            canvas_x = view.parameters.get("canvas_x")
            canvas_y = view.parameters.get("canvas_y")
            if (
                not layered
                and isinstance(canvas_x, (int, float))
                and isinstance(canvas_y, (int, float))
            ):
                view_positions[view.id] = (float(canvas_x) * zoom, float(canvas_y) * zoom)
            else:
                source_y = [
                    positions[node_id][1] for node_id in view.source_nodes if node_id in positions
                ]
                proposed_y = sum(source_y) / len(source_y) if source_y else (40 + index * 62) * zoom
                view_positions[view.id] = (default_view_x, proposed_y)
        all_right = [x + node_width for x, _y in positions.values()]
        all_bottom = [y + node_height for _x, y in positions.values()]
        all_right.extend(x + 190 * zoom for x, _y in view_positions.values())
        all_bottom.extend(y + 46 * zoom for _x, y in view_positions.values())
        self._canvas_content_bounds = (
            min((x for x, _y in (*positions.values(), *view_positions.values())), default=0.0),
            min((y for _x, y in (*positions.values(), *view_positions.values())), default=0.0),
            max(all_right, default=1200.0),
            max(all_bottom, default=700.0),
        )
        self.canvas.configure(
            scrollregion=(
                self._canvas_content_bounds[0] - 40,
                self._canvas_content_bounds[1] - 40,
                self._canvas_content_bounds[2] + 40,
                self._canvas_content_bounds[3] + 40,
            )
        )
        for edge in trace.edges:
            if edge.target_node not in positions:
                continue
            target_x, target_y = positions[edge.target_node]
            edge_tag = f"edge:{edge.id}"
            color = {"complete": "#16803c", "ready": "#2563eb"}.get(edge.status, "#64748b")
            selected = edge.id == self.selected_edge
            is_atomic_information = edge.operation_id == "structures.atom_table"
            for source_id in edge.source_nodes:
                if source_id not in positions:
                    continue
                source_x, source_y = positions[source_id]
                if is_atomic_information:
                    source_anchor_x = source_x + node_width / 2
                    source_anchor_y = source_y + node_height
                    target_anchor_x = target_x + node_width / 2
                    target_anchor_y = target_y
                else:
                    source_anchor_x = source_x + node_width
                    source_anchor_y = source_y + node_height / 2
                    target_anchor_x = target_x
                    target_anchor_y = target_y + node_height / 2
                line_points: tuple[float, ...]
                if layered and not is_atomic_information:
                    middle_x = (source_anchor_x + target_anchor_x) / 2.0
                    line_points = (
                        source_anchor_x,
                        source_anchor_y,
                        middle_x,
                        source_anchor_y,
                        middle_x,
                        target_anchor_y,
                        target_anchor_x,
                        target_anchor_y,
                    )
                else:
                    line_points = (
                        source_anchor_x,
                        source_anchor_y,
                        target_anchor_x,
                        target_anchor_y,
                    )
                self.canvas.create_line(
                    *line_points,
                    arrow="" if overview else "last",
                    smooth=not overview and layered and not is_atomic_information,
                    width=3 if selected and overview else 5 if selected else 1 if overview else 3,
                    activewidth=4 if overview else 7,
                    fill="#7c3aed" if selected else color,
                    activefill="#7c3aed",
                    tags=("edge", edge_tag),
                )
            primary = next(
                (positions[node_id] for node_id in edge.source_nodes if node_id in positions),
                None,
            )
            if primary is not None and (not layered or zoom >= 0.55 or selected):
                source_x, source_y = primary
                if is_atomic_information:
                    label_x = (source_x + target_x + node_width) / 2
                    label_y = (source_y + node_height + target_y) / 2
                    label_half_width = max(48.0, len(edge.label) * 4.4) * zoom
                else:
                    label_x = (source_x + node_width + target_x) / 2
                    label_y = (source_y + target_y + node_height) / 2
                    label_half_width = 92.0 * zoom
                label_half_height = 18.0 * zoom
                self.canvas.create_rectangle(
                    label_x - label_half_width,
                    label_y - label_half_height,
                    label_x + label_half_width,
                    label_y + label_half_height,
                    fill="#f5f3ff" if selected else "#ffffff",
                    outline="#7c3aed" if selected else color,
                    width=3 if selected else 2,
                    tags=("edge", edge_tag),
                )
                self.canvas.create_text(
                    label_x,
                    label_y,
                    text=edge.label,
                    width=174 * zoom,
                    fill="#4c1d95" if selected else "#334155",
                    font=("TkDefaultFont", max(7, round(8 * zoom)), "bold"),
                    tags=("edge", edge_tag),
                )
            if not overview:
                self.canvas.tag_bind(
                    edge_tag,
                    "<Button-1>",
                    lambda _event, edge_id=edge.id: self.select_edge(edge_id),
                )
                self.canvas.tag_bind(
                    edge_tag,
                    "<Double-Button-1>",
                    lambda _event, edge_id=edge.id: self._edit_edge_from_canvas(edge_id),
                )
                self.canvas.tag_bind(
                    edge_tag,
                    "<Enter>",
                    lambda _event: self.canvas.configure(cursor="hand2"),
                )
                self.canvas.tag_bind(
                    edge_tag,
                    "<Leave>",
                    lambda _event: self.canvas.configure(cursor=""),
                )
            self.canvas.tag_bind(
                edge_tag,
                "<Button-1>",
                lambda _event, edge_id=edge.id: self.select_edge(edge_id),
            )
            self.canvas.tag_bind(
                edge_tag,
                "<Button-3>",
                lambda event, edge_id=edge.id: self._show_edge_networkx_menu(event, edge_id),
            )
            self.canvas.tag_bind(
                edge_tag,
                "<Control-Button-1>",
                lambda event, edge_id=edge.id: self._show_edge_networkx_menu(event, edge_id),
            )

        for view in self.graph.views.values():
            view_x, view_y = view_positions[view.id]
            for source_id in view.source_nodes:
                if source_id not in positions:
                    continue
                source_x, source_y = positions[source_id]
                source_anchor_x = source_x + node_width
                source_anchor_y = source_y + node_height / 2
                view_anchor_y = view_y + 23 * zoom
                link_tag = f"view-link:{view.id}"
                self.canvas.create_line(
                    source_anchor_x,
                    source_anchor_y,
                    view_x,
                    view_anchor_y,
                    arrow="last",
                    dash=(6, 4),
                    width=2,
                    fill="#92400e",
                    tags=(link_tag, f"view-source:{source_id}"),
                )
                if not overview:
                    self.canvas.create_text(
                        (source_anchor_x + view_x) / 2,
                        (source_anchor_y + view_anchor_y) / 2 - 10 * zoom,
                        text="saved view",
                        fill="#92400e",
                        font=("TkDefaultFont", max(7, round(8 * zoom))),
                        tags=(link_tag,),
                    )

        producer_operations = {
            edge.target_node: edge.operation_id for edge in self.graph.edges.values()
        }
        executed_targets = {
            edge.target_node
            for edge_id, edge in self.graph.edges.items()
            if edge_id in self.executor.records
        }
        for node in trace.nodes:
            x, y = positions[node.id]
            is_atomic_frame = producer_operations.get(node.id) == "structures.atom_table"
            node_is_materialized = (
                node.materialized
                or node.id in self._valid_cached_nodes
                or node.id in executed_targets
            )
            fill = (
                "#dcfce7"
                if node_is_materialized
                else "#ede9fe"
                if is_atomic_frame
                else "#dbeafe"
                if node.is_root
                else "#ffffff"
            )
            node_tag = f"node:{node.id}"
            self.canvas.create_rectangle(
                x,
                y,
                x + node_width,
                y + node_height,
                fill=fill,
                outline="#334155",
                width=3 if node.id == self.selected_node else 2,
                tags=(node_tag, f"node-fill:{node.id}"),
            )
            if not overview or node.id == self.selected_node:
                self.canvas.create_text(
                    x + 10 * zoom,
                    y + 13 * zoom,
                    text=node.name,
                    anchor="nw",
                    width=190 * zoom,
                    font=("TkDefaultFont", max(7, round(10 * zoom)), "bold"),
                    tags=(node_tag,),
                )
            kind = "AtomicFrame" if is_atomic_frame else "root" if node.is_root else "derived"
            shape = (
                f"{node.rows} × {node.columns}"
                if node.materialized
                else "materialized · cached"
                if node_is_materialized
                else "not materialized"
            )
            if not overview and (not layered or zoom >= 0.5):
                self.canvas.create_text(
                    x + 10 * zoom,
                    y + 48 * zoom,
                    text=f"{kind} · {shape}",
                    anchor="nw",
                    fill="#475569",
                    font=("TkDefaultFont", max(7, round(9 * zoom))),
                    tags=(node_tag,),
                )
            self.canvas.tag_bind(
                f"node:{node.id}",
                "<ButtonPress-1>",
                lambda event, node_id=node.id: self._node_drag_start(event, node_id),
            )
            self.canvas.tag_bind(
                f"node:{node.id}",
                "<B1-Motion>",
                lambda event, node_id=node.id: self._node_drag_move(event, node_id),
            )
            self.canvas.tag_bind(
                f"node:{node.id}",
                "<ButtonRelease-1>",
                lambda event, node_id=node.id: self._node_drag_end(event, node_id),
            )
            self.canvas.tag_bind(
                f"node:{node.id}",
                "<Button-3>",
                lambda event, node_id=node.id: self._show_node_networkx_menu(event, node_id),
            )
            self.canvas.tag_bind(
                f"node:{node.id}",
                "<Control-Button-1>",
                lambda event, node_id=node.id: self._show_node_networkx_menu(event, node_id),
            )

        for view in self.graph.views.values():
            x, y = view_positions[view.id]
            view_tag = f"view:{view.id}"
            self.canvas.create_rectangle(
                x,
                y,
                x + 190 * zoom,
                y + 46 * zoom,
                fill="#fef3c7",
                outline="#92400e",
                tags=(view_tag,),
            )
            if not overview:
                self.canvas.create_text(
                    x + 8 * zoom,
                    y + 8 * zoom,
                    text=f"View: {view.title or view.id}",
                    anchor="nw",
                    width=174 * zoom,
                    font=("TkDefaultFont", max(7, round(9 * zoom))),
                    tags=(view_tag,),
                )
            self.canvas.tag_bind(
                view_tag,
                "<Button-1>",
                lambda _event, view_id=view.id: self.open_view(view_id),
            )

    def select_node(self, node_id: str) -> None:
        if node_id not in self.graph.nodes:
            raise KeyError(f"Unknown DataFrame node {node_id!r}")
        previous_node = self.selected_node
        previous_edge = self.selected_edge
        self.selected_edge = None
        self.selected_node = node_id
        node = self.graph.nodes[node_id]
        if not self.session.is_in_memory(node_id) and node.is_root:
            try:
                self.executor.set_root(node_id, self.source_frames[node_id])
            except KeyError:
                pass
        if (
            not self.session.is_in_memory(node_id)
            and node_id in self._valid_cached_nodes
            and self.frame_access.handle(node_id) is None
        ):
            try:
                self.executor.restore_frame(node_id, self._load_cached_frame(node_id))
            except Exception as exc:
                messagebox.showerror("Could not load cached DataFrame", str(exc), parent=self.root)
        self._show_inspector_for("node")
        self._show_node_details(node_id)
        self.details_notebook.select(self.table_tab)
        self._schedule_table_window()
        self._update_canvas_selection(previous_node, previous_edge)
        handle = self.frame_access.handle(node_id)
        if handle is None:
            self.status.set(
                f"Selected {self.graph.nodes[node_id].name}; DataFrame is not materialized"
            )
            return
        self.status.set(
            f"Selected {self.graph.nodes[node_id].name}: {handle.row_count:,} rows × "
            f"{handle.column_count:,} columns"
        )

    def select_edge(self, edge_id: str) -> None:
        """Select a transformation directly from its canvas line or label."""

        edge = self.graph.edges[edge_id]
        previous_node = self.selected_node
        previous_edge = self.selected_edge
        self.selected_edge = edge_id
        self.selected_node = edge.target_node
        self._show_inspector_for("edge")
        self._show_edge_details(edge_id)
        self._update_canvas_selection(previous_node, previous_edge)
        self.status.set(f"Selected transformation: {edge.label or edge.operation_id}")

    def _edit_edge_from_canvas(self, edge_id: str) -> None:
        self.select_edge(edge_id)
        self.edit_selected_operation()

    @staticmethod
    def _display_value(value: object) -> str:
        text = str(value)
        return text if len(text) <= 180 else text[:177] + "…"

    def open_view(self, view_id: str) -> tk.Toplevel:
        existing = self._open_view_windows.get(view_id)
        if existing is not None and existing.winfo_exists():
            existing.deiconify()
            existing.lift()
            existing.focus_force()
            return existing
        view = self.graph.views[view_id]
        if view.view_type == "pie" and not getattr(self, "use_tabbed_pie_editor", False):
            return self._open_pie_view_workbench_style(view_id)
        window = tk.Toplevel(self.root)
        self._open_view_windows[view_id] = window

        def forget_window(event: tk.Event[object]) -> None:
            if event.widget is window:
                self._open_view_windows.pop(view_id, None)
                self._view_controls_by_id.pop(view_id, None)

        window.bind("<Destroy>", forget_window, add=True)
        window.title(f"Saved view — {view.title or view.id}")
        window.geometry("1180x900")
        window.transient(self.root)
        dialog_body = ttk.Frame(window, padding=12)
        dialog_body.pack(fill="both", expand=True)
        settings_notebook = ttk.Notebook(dialog_body)
        settings_notebook.pack(fill="both", expand=True)
        setup_body = ttk.Frame(settings_notebook, padding=12)
        appearance_body = ttk.Frame(settings_notebook, padding=12)
        legend_body = ttk.Frame(settings_notebook, padding=12)
        preview_body = ttk.Frame(settings_notebook, padding=8)
        settings_notebook.add(setup_body, text="Setup")
        settings_notebook.add(appearance_body, text="Appearance")
        settings_notebook.add(legend_body, text="Legend")
        settings_notebook.add(preview_body, text="Preview & export")
        body = setup_body
        ttk.Label(body, text=view.title or view.id, font=("TkDefaultFont", 12, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w"
        )
        ttk.Label(body, text="View type").grid(row=1, column=0, sticky="w", pady=(12, 4))
        ttk.Label(body, text=view.view_type).grid(row=1, column=1, sticky="w", pady=(12, 4))
        ttk.Label(body, text="DataFrame sources").grid(row=2, column=0, sticky="nw", pady=4)
        ttk.Label(body, text=", ".join(view.source_nodes), wraplength=470).grid(
            row=2, column=1, sticky="w", pady=4
        )
        ttk.Label(body, text="PDF filename").grid(row=3, column=0, sticky="w", pady=4)
        export_name = tk.StringVar(value=_view_export_name(view))
        filename_entry = ttk.Entry(body, textvariable=export_name, width=54)
        filename_entry.grid(row=3, column=1, sticky="ew", pady=4)
        saved_config = view.parameters.get("config", {})
        if not isinstance(saved_config, dict):
            saved_config = {}
        source_node = tk.StringVar(
            value=str(
                saved_config.get("node_id", view.source_nodes[0] if view.source_nodes else "")
            )
        )
        title_text = tk.StringVar(value=str(saved_config.get("title", view.title or view.id)))
        expression = tk.StringVar(value=str(saved_config.get("expression", "phase_expression")))
        legend_label = tk.StringVar(value=str(saved_config.get("legend_label", "Name")))
        clean_reference = tk.StringVar(
            value=str(saved_config.get("clean_reference", "clean reference"))
        )
        temperature_min = tk.StringVar(value=str(saved_config.get("temperature_min", "400")))
        temperature_max = tk.StringVar(value=str(saved_config.get("temperature_max", "800")))
        ratio_log_min = tk.StringVar(value=str(saved_config.get("ratio_log_min", "-8")))
        ratio_log_max = tk.StringVar(value=str(saved_config.get("ratio_log_max", "8")))
        displayed_ratio = tk.StringVar(
            value=str(saved_config.get("displayed_ratio", "h2_over_h2o"))
        )
        scientific_preset = str(
            saved_config.get(
                "scientific_preset",
                "methanol"
                if view.view_type in {"phase_temperature", "phase_fixed_temperature"}
                else "custom",
            )
        )
        scientific_preset_selection = tk.StringVar(value=scientific_preset)
        view_help_bindings: list[_HoverHelp] = []
        hover_explanation = tk.StringVar(value="Hover over a parameter name for help.")
        source_ratio_symbol = tk.StringVar(
            value=str(saved_config.get("source_ratio_symbol", "p_H2_over_p_H2O"))
        )
        ratio_numerator_label = tk.StringVar(
            value=str(saved_config.get("ratio_numerator_label", "H2"))
        )
        ratio_denominator_label = tk.StringVar(
            value=str(saved_config.get("ratio_denominator_label", "H2O"))
        )
        temperature = tk.StringVar(value=str(saved_config.get("temperature", "500")))
        conversion_one = tk.StringVar(value=str(saved_config.get("conversion_one", "1")))
        conversion_two = tk.StringVar(value=str(saved_config.get("conversion_two", "10")))
        color_column = tk.StringVar(value=str(saved_config.get("color_column", "alloy_percent")))
        color_min = tk.StringVar(value=str(saved_config.get("color_min", "0")))
        color_max = tk.StringVar(value=str(saved_config.get("color_max", "100")))
        configured_colors = saved_config.get("colors", ["#0072B2", "#F0F0F0", "#D55E00"])
        if not isinstance(configured_colors, list) or len(configured_colors) != 3:
            configured_colors = ["#0072B2", "#F0F0F0", "#D55E00"]
        color_values = [tk.StringVar(value=str(value)) for value in configured_colors]
        color_buttons: list[tk.Button] = []
        default_figure_size = (
            ("950", "620")
            if view.view_type in {"phase_temperature", "phase_operating_conditions"}
            else ("8.8", "6.2")
            if view.view_type in {"xy", "reaction_diagram"}
            else ("10", "8")
        )
        figure_width = tk.StringVar(
            value=str(saved_config.get("figure_width", default_figure_size[0]))
        )
        figure_height = tk.StringVar(
            value=str(saved_config.get("figure_height", default_figure_size[1]))
        )
        font_defaults = {
            "title": 12,
            "plot_labels": 10,
            "legend": 10,
            "ticks": 10,
            "axis_labels": 10,
        }
        configured_fonts = saved_config.get("font_sizes", {})
        if not isinstance(configured_fonts, dict):
            configured_fonts = {}
        font_sizes = {
            name: tk.IntVar(value=int(configured_fonts.get(name, default)))
            for name, default in font_defaults.items()
        }
        invert_x_axis = tk.BooleanVar(
            value=bool(
                saved_config.get("invert_x_axis", True) if isinstance(saved_config, dict) else True
            )
        )
        legend_ncol = tk.IntVar(
            value=int(saved_config.get("legend_ncol", 3) if isinstance(saved_config, dict) else 3)
        )
        default_legend_location = (
            "lower center"
            if view.view_type in {"phase_temperature", "phase_operating_conditions"}
            else "center right"
            if view.view_type == "pie"
            else "upper center"
            if view.view_type == "reaction_diagram"
            else "best"
        )
        legend_show = tk.BooleanVar(value=bool(saved_config.get("legend_show", True)))
        legend_title = tk.StringVar(value=str(saved_config.get("legend_title", "")))
        legend_location = tk.StringVar(
            value=str(saved_config.get("legend_location", default_legend_location))
        )
        legend_orientation = tk.StringVar(
            value=str(saved_config.get("legend_orientation", "auto"))
        )
        legend_bbox_x = tk.StringVar(value=str(saved_config.get("legend_bbox_x", "")))
        legend_bbox_y = tk.StringVar(value=str(saved_config.get("legend_bbox_y", "")))
        legend_frameon = tk.BooleanVar(value=bool(saved_config.get("legend_frameon", True)))
        legend_fancybox = tk.BooleanVar(value=bool(saved_config.get("legend_fancybox", True)))
        legend_shadow = tk.BooleanVar(value=bool(saved_config.get("legend_shadow", False)))
        legend_numeric_defaults = {
            "framealpha": 0.8,
            "markerscale": 1.0,
            "labelspacing": 0.5,
            "columnspacing": 2.0,
            "handlelength": 2.0,
            "handletextpad": 0.8,
            "borderpad": 0.4,
            "borderaxespad": 0.5,
        }
        legend_numeric = {
            name: tk.DoubleVar(value=float(saved_config.get(f"legend_{name}", default)))
            for name, default in legend_numeric_defaults.items()
        }

        legend_body.columnconfigure(1, weight=1)
        ttk.Checkbutton(
            legend_body,
            text="Show legend",
            variable=legend_show,
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        ttk.Label(legend_body, text="Title").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Entry(legend_body, textvariable=legend_title).grid(
            row=1, column=1, sticky="ew", pady=3
        )
        layout_row = ttk.LabelFrame(legend_body, text="Layout", padding=8)
        layout_row.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 6))
        for column in range(6):
            layout_row.columnconfigure(column, weight=1 if column in {1, 3, 5} else 0)
        ttk.Label(layout_row, text="Columns").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(layout_row, from_=1, to=20, textvariable=legend_ncol, width=6).grid(
            row=0, column=1, sticky="w", padx=(5, 14)
        )
        ttk.Label(layout_row, text="Location").grid(row=0, column=2, sticky="w")
        ttk.Combobox(
            layout_row,
            textvariable=legend_location,
            values=(
                "best", "upper right", "upper left", "lower left", "lower right",
                "center left", "center right", "lower center", "upper center", "center",
            ),
            state="readonly",
            width=16,
        ).grid(row=0, column=3, sticky="ew", padx=(5, 14))
        ttk.Label(layout_row, text="Orientation").grid(row=0, column=4, sticky="w")
        ttk.Combobox(
            layout_row,
            textvariable=legend_orientation,
            values=("auto", "vertical", "horizontal"),
            state="readonly",
            width=12,
        ).grid(row=0, column=5, sticky="ew", padx=(5, 0))
        ttk.Label(layout_row, text="Anchor X").grid(row=1, column=0, sticky="w", pady=(7, 0))
        ttk.Entry(layout_row, textvariable=legend_bbox_x, width=9).grid(
            row=1, column=1, sticky="w", padx=(5, 14), pady=(7, 0)
        )
        ttk.Label(layout_row, text="Anchor Y").grid(row=1, column=2, sticky="w", pady=(7, 0))
        ttk.Entry(layout_row, textvariable=legend_bbox_y, width=9).grid(
            row=1, column=3, sticky="w", padx=(5, 14), pady=(7, 0)
        )
        ttk.Label(
            layout_row,
            text="Leave both anchors empty to use the selected location.",
            foreground="#475569",
        ).grid(row=1, column=4, columnspan=2, sticky="w", pady=(7, 0))

        frame_row = ttk.LabelFrame(legend_body, text="Frame", padding=8)
        frame_row.grid(row=3, column=0, columnspan=2, sticky="ew", pady=6)
        ttk.Checkbutton(frame_row, text="Frame", variable=legend_frameon).pack(side="left")
        ttk.Checkbutton(frame_row, text="Rounded", variable=legend_fancybox).pack(
            side="left", padx=(14, 0)
        )
        ttk.Checkbutton(frame_row, text="Shadow", variable=legend_shadow).pack(
            side="left", padx=(14, 0)
        )
        ttk.Label(frame_row, text="Opacity").pack(side="left", padx=(20, 5))
        ttk.Spinbox(
            frame_row,
            from_=0.0,
            to=1.0,
            increment=0.1,
            textvariable=legend_numeric["framealpha"],
            width=6,
        ).pack(side="left")

        spacing_row = ttk.LabelFrame(legend_body, text="Spacing and handles", padding=8)
        spacing_row.grid(row=4, column=0, columnspan=2, sticky="ew", pady=6)
        spacing_labels = {
            "markerscale": "Marker scale",
            "labelspacing": "Label spacing",
            "columnspacing": "Column spacing",
            "handlelength": "Handle length",
            "handletextpad": "Handle/text pad",
            "borderpad": "Border pad",
            "borderaxespad": "Axes border pad",
        }
        for position, (name, label) in enumerate(spacing_labels.items()):
            row, column = divmod(position, 3)
            field = ttk.Frame(spacing_row)
            field.grid(row=row, column=column, sticky="ew", padx=6, pady=3)
            ttk.Label(field, text=label).pack(side="left")
            ttk.Spinbox(
                field,
                from_=0.0,
                to=20.0,
                increment=0.1,
                textvariable=legend_numeric[name],
                width=7,
            ).pack(side="right", padx=(8, 0))
            spacing_row.columnconfigure(column, weight=1)
        x_axis_label = tk.StringVar(
            value=str(
                saved_config.get("x_axis_label", r"$p(H_2O)/p(H_2)$")
                if isinstance(saved_config, dict)
                else r"$p(H_2O)/p(H_2)$"
            )
        )
        colorbar_label = tk.StringVar(
            value=str(
                saved_config.get("colorbar_label", "alloy %")
                if isinstance(saved_config, dict)
                else "alloy %"
            )
        )
        phase_label_rotation = tk.DoubleVar(
            value=float(
                saved_config.get("phase_label_rotation", 90.0)
                if isinstance(saved_config, dict)
                else 90.0
            )
        )
        pie_column = tk.StringVar(value=str(saved_config.get("column", "")))
        pie_top_n = tk.IntVar(value=int(saved_config.get("top_n", 12)))
        pie_include_missing = tk.BooleanVar(value=bool(saved_config.get("include_missing", True)))
        category_column = tk.StringVar(value=str(saved_config.get("category_column", "facet")))
        category_value_column = tk.StringVar(value=str(saved_config.get("value_column", "E")))
        category_x_label = tk.StringVar(value=str(saved_config.get("x_axis_label", "")))
        category_y_label = tk.StringVar(value=str(saved_config.get("y_axis_label", "")))
        configured_horizontal_lines = saved_config.get("horizontal_lines", [])
        if not isinstance(configured_horizontal_lines, list):
            configured_horizontal_lines = []
        configured_horizontal_lines = [
            item for item in configured_horizontal_lines if isinstance(item, dict)
        ]
        configured_horizontal_line = (
            configured_horizontal_lines[0] if configured_horizontal_lines else {}
        )
        horizontal_line_enabled = tk.BooleanVar(value=bool(configured_horizontal_line))
        horizontal_line_y = tk.StringVar(value=str(configured_horizontal_line.get("y", "")))
        horizontal_line_label = tk.StringVar(value=str(configured_horizontal_line.get("label", "")))
        horizontal_line_font_size = tk.IntVar(
            value=int(
                configured_horizontal_line.get(
                    "label_font_size",
                    configured_fonts.get("plot_labels", font_defaults["plot_labels"]),
                )
            )
        )
        reaction_energy_column = tk.StringVar(value=str(saved_config.get("energy_column", "rxnE")))
        reaction_state_order_column = tk.StringVar(
            value=str(saved_config.get("state_order_column", "state_order"))
        )
        reaction_state_label_column = tk.StringVar(
            value=str(saved_config.get("state_label_column", "reaction_state"))
        )
        reaction_state_tick_label_column = tk.StringVar(
            value=str(
                saved_config.get(
                    "state_tick_label_column",
                    saved_config.get("state_label_column", "reaction_state"),
                )
            )
        )
        reaction_series_column = tk.StringVar(
            value=str(saved_config.get("series_column", "surface_label"))
        )
        reaction_row_label_column = tk.StringVar(
            value=str(saved_config.get("label_column", "calculation_label"))
        )
        reaction_rank_method = tk.StringVar(value=str(saved_config.get("rank_method", "min")))
        reaction_lower_is_better = tk.BooleanVar(
            value=bool(saved_config.get("lower_energy_is_better", True))
        )
        reaction_optimize_state_order = tk.BooleanVar(
            value=bool(saved_config.get("optimize_state_order", True))
        )
        reaction_state_order_algorithm = tk.StringVar(
            value=str(saved_config.get("state_order_algorithm", "exact_dynamic_programming"))
        )
        reaction_show_labels = tk.BooleanVar(
            value=bool(
                saved_config.get(
                    "show_endpoint_labels"
                    if view.view_type == "adsorption_bump"
                    else "show_energy_labels",
                    True,
                )
            )
        )
        reaction_subplot_columns = tk.IntVar(value=int(saved_config.get("subplot_columns", 1)))
        reaction_shared_y_axis = tk.BooleanVar(value=bool(saved_config.get("shared_y_axis", True)))
        difference_left_node = tk.StringVar(
            value=str(
                saved_config.get("left_node_id", view.source_nodes[0] if view.source_nodes else "")
            )
        )
        difference_right_node = tk.StringVar(
            value=str(
                saved_config.get(
                    "right_node_id", view.source_nodes[1] if len(view.source_nodes) > 1 else ""
                )
            )
        )
        difference_left_value = tk.StringVar(
            value=str(saved_config.get("left_value_column", "adsE"))
        )
        difference_right_value = tk.StringVar(
            value=str(saved_config.get("right_value_column", "adsE"))
        )
        difference_left_merge = tk.StringVar(
            value=str(saved_config.get("left_merge_column", "reaction_state"))
        )
        difference_right_merge = tk.StringVar(
            value=str(saved_config.get("right_merge_column", "reaction_state"))
        )
        difference_show_values = tk.BooleanVar(value=bool(saved_config.get("show_values", True)))
        difference_label_position = tk.StringVar(
            value=str(saved_config.get("difference_label_position", "outside"))
        )
        xy_regression = tk.StringVar(value=str(saved_config.get("regression", "Linear regression")))
        xy_regression_by_series = tk.BooleanVar(
            value=bool(saved_config.get("regression_by_series", False))
        )
        xy_standard_deviation_filter = tk.BooleanVar(
            value=bool(saved_config.get("standard_deviation_filter", False))
        )
        xy_standard_deviations = tk.IntVar(value=int(saved_config.get("standard_deviations", 3)))
        xy_x_axis_label = tk.StringVar(value=str(saved_config.get("x_axis_label", "")))
        xy_y_axis_label = tk.StringVar(value=str(saved_config.get("y_axis_label", "")))
        reaction_connect_levels = tk.BooleanVar(
            value=bool(saved_config.get("connect_levels", False))
        )
        reaction_show_step_differences = tk.BooleanVar(
            value=bool(saved_config.get("show_step_differences", False))
        )
        reaction_difference_column = tk.StringVar(
            value=str(saved_config.get("difference_column", ""))
        )
        xy_summary = tk.StringVar(value="")
        plot_preamble_text: tk.Text | None = None
        plot_postamble_text: tk.Text | None = None
        panels_text: tk.Text | None = None
        xy_series_rows: list[dict[str, object]] = []
        xy_series_frame: ttk.Frame | None = None
        xy_add_series_button: ttk.Button | None = None
        source_selector: ttk.Combobox | None = None
        pie_column_selector: ttk.Combobox | None = None
        reaction_column_selectors: list[ttk.Combobox] = []
        pie_count_table: ttk.Treeview | None = None
        pie_summary = tk.StringVar(value="")
        pie_detail_note = tk.StringVar(value="")
        default_panels = [
            {
                "node_id": node_id,
                "expression": "phase_expression",
                "label": "alloy_percent",
                "title": self.graph.nodes[node_id].name,
            }
            for node_id in view.source_nodes
        ]
        def schedule_live_render(*_args: object) -> None:
            note.set("Settings changed. Click Render view to update the preview.")

        note_row = 4
        if view.view_type in {
            "reaction_profile",
            "adsorbate_comparison",
            "value_per_category",
            "adsorption_bump",
            "adsorption_waterfall",
            "pie",
        }:
            ttk.Label(body, text="Source DataFrame").grid(row=4, column=0, sticky="w", pady=4)
            source_selector = ttk.Combobox(
                body, textvariable=source_node, values=tuple(self.graph.nodes), state="readonly"
            )
            source_selector.grid(row=4, column=1, sticky="ew", pady=4)
            ttk.Label(body, text="Plot title").grid(row=5, column=0, sticky="w", pady=4)
            ttk.Entry(body, textvariable=title_text).grid(row=5, column=1, sticky="ew", pady=4)
            note_row = 6
        if view.view_type == "value_per_category":
            handle = self.frame_access.handle(source_node.get())
            available = tuple(column.name for column in handle.columns) if handle else ()
            numeric_available = tuple(
                column.name
                for column in handle.columns
                if pd.api.types.is_numeric_dtype(column.dtype)
            ) if handle else ()
            ttk.Label(body, text="Category (x)").grid(row=6, column=0, sticky="w", pady=4)
            ttk.Combobox(
                body, textvariable=category_column, values=available, state="readonly"
            ).grid(row=6, column=1, sticky="ew", pady=4)
            ttk.Label(body, text="Bar height (y)").grid(row=7, column=0, sticky="w", pady=4)
            ttk.Combobox(
                body, textvariable=category_value_column,
                values=numeric_available, state="readonly",
            ).grid(row=7, column=1, sticky="ew", pady=4)
            ttk.Label(body, text="X-axis label").grid(row=8, column=0, sticky="w", pady=4)
            ttk.Entry(body, textvariable=category_x_label).grid(
                row=8, column=1, sticky="ew", pady=4
            )
            ttk.Label(body, text="Y-axis label").grid(row=9, column=0, sticky="w", pady=4)
            ttk.Entry(body, textvariable=category_y_label).grid(
                row=9, column=1, sticky="ew", pady=4
            )
            note_row = 10
        if view.view_type == "dataframe_difference_waterfall":
            ttk.Label(body, text="Plot title").grid(row=4, column=0, sticky="w", pady=4)
            ttk.Entry(body, textvariable=title_text).grid(row=4, column=1, sticky="ew", pady=4)
            comparison = ttk.Frame(body)
            comparison.grid(row=5, column=0, columnspan=2, sticky="ew", pady=4)

            def comparison_columns(node: str) -> tuple[str, ...]:
                handle = self.frame_access.handle(node)
                return tuple(column.name for column in handle.columns) if handle else ()

            selectors: dict[str, ttk.Combobox] = {}
            for row, (side, node_var, value_var, merge_var) in enumerate(
                (
                    (
                        "Alloy / left",
                        difference_left_node,
                        difference_left_value,
                        difference_left_merge,
                    ),
                    (
                        "Pure metal / right",
                        difference_right_node,
                        difference_right_value,
                        difference_right_merge,
                    ),
                )
            ):
                ttk.Label(comparison, text=side).grid(
                    row=row, column=0, sticky="w", padx=(0, 6), pady=2
                )
                node_box = ttk.Combobox(
                    comparison,
                    textvariable=node_var,
                    values=tuple(self.graph.nodes),
                    state="readonly",
                    width=27,
                )
                node_box.grid(row=row, column=1, sticky="ew", padx=(0, 10), pady=2)
                value_box = ttk.Combobox(
                    comparison,
                    textvariable=value_var,
                    values=comparison_columns(node_var.get()),
                    state="readonly",
                    width=20,
                )
                value_box.grid(row=row, column=2, sticky="ew", padx=(0, 10), pady=2)
                merge_box = ttk.Combobox(
                    comparison,
                    textvariable=merge_var,
                    values=comparison_columns(node_var.get()),
                    state="readonly",
                    width=20,
                )
                merge_box.grid(row=row, column=3, sticky="ew", pady=2)
                selectors[f"{row}_value"] = value_box
                selectors[f"{row}_merge"] = merge_box

                def refresh_columns(
                    _event: object,
                    *,
                    nv: tk.StringVar = node_var,
                    vb: ttk.Combobox = value_box,
                    mb: ttk.Combobox = merge_box,
                ) -> None:
                    available = comparison_columns(nv.get())
                    vb.configure(values=available)
                    mb.configure(values=available)

                node_box.bind("<<ComboboxSelected>>", refresh_columns, add=True)
            ttk.Label(comparison, text="Value column").grid(row=2, column=2, sticky="w")
            ttk.Label(comparison, text="Merge-on column").grid(row=2, column=3, sticky="w")
            ttk.Checkbutton(
                comparison,
                text="Show difference labels",
                variable=difference_show_values,
                command=schedule_live_render,
            ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))
            ttk.Label(comparison, text="Label position").grid(
                row=3, column=2, sticky="e", padx=(0, 6), pady=(6, 0)
            )
            difference_position_selector = ttk.Combobox(
                comparison,
                textvariable=difference_label_position,
                values=("outside", "inside", "auto", "none"),
                state="readonly",
                width=10,
            )
            difference_position_selector.grid(row=3, column=3, sticky="w", pady=(6, 0))
            difference_position_selector.bind("<<ComboboxSelected>>", schedule_live_render)
            note_row = 6
        if view.view_type in {"adsorption_bump", "adsorption_waterfall"}:
            handle = self.frame_access.handle(source_node.get())
            reaction_columns = tuple(column.name for column in handle.columns) if handle else ()
            column_grid = ttk.Frame(body)
            column_grid.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(4, 2))
            for position, (label, variable) in enumerate(
                (
                    ("Energy", reaction_energy_column),
                    ("State order", reaction_state_order_column),
                    ("State label", reaction_state_label_column),
                    ("X tick label", reaction_state_tick_label_column),
                    ("Surface series", reaction_series_column),
                    ("Row label", reaction_row_label_column),
                )
            ):
                row = position // 3
                column = (position % 3) * 2
                ttk.Label(column_grid, text=label).grid(
                    row=row, column=column, sticky="w", padx=(0, 4), pady=2
                )
                selector = ttk.Combobox(
                    column_grid,
                    textvariable=variable,
                    values=reaction_columns,
                    state="readonly",
                    width=20,
                )
                selector.grid(row=row, column=column + 1, sticky="ew", padx=(0, 12), pady=2)
                reaction_column_selectors.append(selector)
            options = ttk.Frame(body)
            options.grid(row=7, column=0, columnspan=2, sticky="w", pady=4)
            if view.view_type == "adsorption_bump":
                ttk.Label(options, text="Rank ties").pack(side="left")
                ttk.Combobox(
                    options,
                    textvariable=reaction_rank_method,
                    values=("min", "dense", "first", "average", "max"),
                    state="readonly",
                    width=9,
                ).pack(side="left", padx=(6, 14))
                ttk.Checkbutton(
                    options,
                    text="Lower energy is rank 1",
                    variable=reaction_lower_is_better,
                ).pack(side="left", padx=(0, 14))
                ttk.Checkbutton(
                    options,
                    text="Optimize adsorbate order",
                    variable=reaction_optimize_state_order,
                ).pack(side="left", padx=(0, 14))
                ttk.Combobox(
                    options,
                    textvariable=reaction_state_order_algorithm,
                    values=("exact_dynamic_programming", "networkx_approximate"),
                    state="readonly",
                    width=25,
                ).pack(side="left", padx=(0, 14))
                ttk.Checkbutton(
                    options,
                    text="Label line endpoints",
                    variable=reaction_show_labels,
                ).pack(side="left")
            else:
                ttk.Label(options, text="Subplot columns").pack(side="left")
                ttk.Spinbox(
                    options,
                    from_=1,
                    to=4,
                    textvariable=reaction_subplot_columns,
                    width=5,
                ).pack(side="left", padx=(6, 14))
                ttk.Checkbutton(
                    options,
                    text="Shared energy scale",
                    variable=reaction_shared_y_axis,
                ).pack(side="left", padx=(0, 14))
                ttk.Checkbutton(
                    options,
                    text="Show absolute energies",
                    variable=reaction_show_labels,
                ).pack(side="left")
            size_row = ttk.LabelFrame(appearance_body, text="Figure size", padding=(8, 4))
            size_row.pack(fill="x", pady=(0, 10))
            ttk.Label(size_row, text="Figure width (px)").pack(side="left")
            ttk.Entry(size_row, textvariable=figure_width, width=8).pack(side="left", padx=(6, 14))
            ttk.Label(size_row, text="Figure height (px)").pack(side="left")
            ttk.Entry(size_row, textvariable=figure_height, width=8).pack(side="left", padx=(6, 0))
            note_row = 9
        if view.view_type == "pie":
            handle = self.frame_access.handle(source_node.get())
            columns = tuple(column.name for column in handle.columns) if handle else ()
            if not pie_column.get() and columns:
                pie_column.set(columns[-1])
            pie_row = ttk.Frame(body)
            pie_row.grid(row=6, column=0, columnspan=2, sticky="ew", pady=4)
            ttk.Label(pie_row, text="Column").pack(side="left")
            pie_column_selector = ttk.Combobox(
                pie_row,
                textvariable=pie_column,
                values=columns,
                state="readonly",
                width=28,
            )
            pie_column_selector.pack(side="left", padx=(6, 14))
            ttk.Label(pie_row, text="Maximum slices").pack(side="left")
            ttk.Spinbox(pie_row, from_=2, to=100, textvariable=pie_top_n, width=7).pack(
                side="left", padx=(6, 14)
            )
            ttk.Checkbutton(
                pie_row,
                text="Include missing values",
                variable=pie_include_missing,
            ).pack(side="left")
            pie_details = ttk.Frame(body)
            pie_details.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(2, 4))
            ttk.Label(
                pie_details,
                textvariable=pie_summary,
                font=("TkDefaultFont", 10, "bold"),
            ).pack(anchor="w")
            pie_count_table = ttk.Treeview(
                pie_details,
                columns=("value", "count", "percentage"),
                show="headings",
                height=5,
            )
            for key, label, width in (
                ("value", "Value", 300),
                ("count", "Count", 90),
                ("percentage", "Percent", 90),
            ):
                pie_count_table.heading(key, text=label)
                pie_count_table.column(key, width=width, anchor="w" if key == "value" else "e")
            pie_count_table.pack(fill="x", expand=True, pady=(4, 2))
            ttk.Label(
                pie_details,
                textvariable=pie_detail_note,
                foreground="#475569",
                wraplength=780,
            ).pack(anchor="w")
            note_row = 8
        if view.view_type in {"xy", "reaction_diagram"}:
            ttk.Label(body, text="Plot title").grid(row=4, column=0, sticky="w", pady=4)
            ttk.Entry(body, textvariable=title_text).grid(row=4, column=1, sticky="ew", pady=4)
            xy_options = ttk.Frame(body)
            xy_options.grid(row=5, column=0, columnspan=2, sticky="ew", pady=4)
            if view.view_type == "xy":
                ttk.Label(xy_options, text="Regression").pack(side="left")
                xy_regression_selector = ttk.Combobox(
                    xy_options,
                    textvariable=xy_regression,
                    values=("Linear regression",),
                    state="readonly",
                    width=18,
                )
                xy_regression_selector.pack(side="left", padx=(6, 14))
                ttk.Checkbutton(
                    xy_options,
                    text="Fit every series separately",
                    variable=xy_regression_by_series,
                ).pack(side="left", padx=(0, 14))
                sigma_toggle = ttk.Checkbutton(
                    xy_options,
                    text="Exclude points beyond",
                    variable=xy_standard_deviation_filter,
                    command=schedule_live_render,
                )
                sigma_toggle.pack(side="left", padx=(0, 4))
                sigma_input = ttk.Spinbox(
                    xy_options,
                    from_=1,
                    to=100,
                    increment=1,
                    textvariable=xy_standard_deviations,
                    width=4,
                    command=schedule_live_render,
                )
                sigma_input.pack(side="left")
                sigma_label = ttk.Label(xy_options, text="standard deviations")
                sigma_label.pack(side="left", padx=(4, 14))
                view_help_bindings.extend(
                    (
                        _HoverHelp(
                            sigma_toggle,
                            "Exclude a point when its X or Y value lies beyond the selected σ limit.",
                            hover_explanation,
                        ),
                        _HoverHelp(
                            sigma_label,
                            "Integer distance from the pooled X/Y mean; default: 3σ.",
                            hover_explanation,
                        ),
                    )
                )
            else:
                ttk.Checkbutton(
                    xy_options,
                    text="Connect consecutive levels",
                    variable=reaction_connect_levels,
                    command=schedule_live_render,
                ).pack(side="left", padx=(0, 14))
                ttk.Checkbutton(
                    xy_options,
                    text="Label consecutive differences from column",
                    variable=reaction_show_step_differences,
                    command=schedule_live_render,
                ).pack(side="left", padx=(0, 4))
                ttk.Entry(
                    xy_options,
                    textvariable=reaction_difference_column,
                    width=30,
                ).pack(side="left", padx=(0, 14))
            ttk.Label(
                xy_options,
                textvariable=xy_summary,
                font=("TkDefaultFont", 10, "bold"),
            ).pack(side="left", fill="x", expand=True)
            ttk.Label(body, text="X/Y series").grid(row=6, column=0, sticky="nw", pady=4)
            xy_series_frame = ttk.Frame(body)
            xy_series_frame.grid(row=6, column=1, sticky="ew", pady=4)

            def numeric_columns(node_id: str) -> tuple[str, ...]:
                handle = self.frame_access.handle(node_id)
                if handle is None:
                    return ()
                return tuple(
                    column.name
                    for column in handle.columns
                    if pd.api.types.is_numeric_dtype(column.dtype)
                )

            def all_columns(node_id: str) -> tuple[str, ...]:
                handle = self.frame_access.handle(node_id)
                return tuple(column.name for column in handle.columns) if handle else ()

            unavailable_saved_sources: list[str] = []
            for node_id in view.source_nodes:
                if self.frame_access.handle(node_id) is not None:
                    continue
                try:
                    self.session.frame_for_compute(node_id)
                except (KeyError, ValueError):
                    unavailable_saved_sources.append(node_id)

            available_xy_nodes = tuple(
                node_id for node_id in self.graph.nodes if len(numeric_columns(node_id)) >= 2
            )

            def remove_xy_series(row: dict[str, object]) -> None:
                if len(xy_series_rows) <= 1:
                    return
                frame_widget = row["frame"]
                assert isinstance(frame_widget, ttk.Frame)
                frame_widget.destroy()
                xy_series_rows.remove(row)
                for position, current in enumerate(xy_series_rows, start=1):
                    label = current["label"]
                    assert isinstance(label, ttk.Label)
                    label.configure(text=f"Series {position}")
                if xy_add_series_button is not None:
                    xy_add_series_button.configure(state="normal")
                update_xy_remove_buttons()
                schedule_live_render()

            def update_xy_remove_buttons() -> None:
                state = "normal" if len(xy_series_rows) > 1 else "disabled"
                for current in xy_series_rows:
                    button = current.get("remove_button")
                    if isinstance(button, ttk.Button):
                        button.configure(state=state)

            def move_xy_series(row: dict[str, object], offset: int) -> None:
                position = xy_series_rows.index(row)
                target = position + offset
                if target < 0 or target >= len(xy_series_rows):
                    return
                xy_series_rows[position], xy_series_rows[target] = (
                    xy_series_rows[target],
                    xy_series_rows[position],
                )
                for index, current in enumerate(xy_series_rows, start=1):
                    current_label = current["label"]
                    current_frame = current["frame"]
                    assert isinstance(current_label, ttk.Label)
                    assert isinstance(current_frame, ttk.Frame)
                    current_label.configure(text=f"Series {index}")
                    current_frame.pack_forget()
                    current_frame.pack(fill="x")
                schedule_live_render()

            def add_xy_series(
                node_id: str | None = None,
                x_column: str | None = None,
                y_column: str | None = None,
                tick_column: str | None = None,
                regression_model: str | None = None,
                polynomial_order: int = 2,
                series_color: str | None = None,
            ) -> None:
                if xy_series_frame is None or len(xy_series_rows) >= 10:
                    return
                if node_id is not None and node_id not in available_xy_nodes:
                    return
                selected_node = node_id or available_xy_nodes[0]
                columns = numeric_columns(selected_node)
                selected_x = x_column if x_column in columns else columns[-2]
                selected_y = y_column if y_column in columns else columns[-1]
                row_frame = ttk.Frame(xy_series_frame, padding=(0, 2))
                row_frame.pack(fill="x")
                label = ttk.Label(row_frame, text=f"Series {len(xy_series_rows) + 1}")
                label.pack(side="left")
                node_variable = tk.StringVar(value=selected_node)
                x_variable = tk.StringVar(value=selected_x)
                y_variable = tk.StringVar(value=selected_y)
                available_labels = all_columns(selected_node)
                selected_tick = (
                    tick_column
                    if tick_column in available_labels
                    else "reaction_state"
                    if "reaction_state" in available_labels
                    else available_labels[0]
                )
                tick_variable = tk.StringVar(value=selected_tick)
                regression_text = tk.StringVar(value="Regression unavailable")
                series_regression = tk.StringVar(
                    value=(
                        regression_model
                        if regression_model in {"Linear regression", "Polynomial regression"}
                        else "Linear regression"
                    )
                )
                series_polynomial_order = tk.IntVar(value=polynomial_order)
                series_color_variable = tk.StringVar(value=series_color or "#0072B2")
                node_widget = ttk.Combobox(
                    row_frame,
                    textvariable=node_variable,
                    values=available_xy_nodes,
                    state="readonly",
                    width=24,
                )
                node_widget.pack(side="left", padx=(8, 8))
                ttk.Label(row_frame, text="X").pack(side="left")
                x_widget = ttk.Combobox(
                    row_frame,
                    textvariable=x_variable,
                    values=columns,
                    state="readonly",
                    width=18,
                )
                x_widget.pack(side="left", padx=(4, 8))
                ttk.Label(row_frame, text="Y").pack(side="left")
                y_widget = ttk.Combobox(
                    row_frame,
                    textvariable=y_variable,
                    values=columns,
                    state="readonly",
                    width=18,
                )
                y_widget.pack(side="left", padx=(4, 8))
                regression_widget: ttk.Combobox | None = None
                polynomial_order_widget: ttk.Spinbox | None = None
                if view.view_type == "xy":
                    regression_widget = ttk.Combobox(
                        row_frame,
                        textvariable=series_regression,
                        values=("Linear regression", "Polynomial regression"),
                        state="readonly",
                        width=20,
                    )
                    regression_widget.pack(side="left", padx=(0, 4))
                    polynomial_order_widget = ttk.Spinbox(
                        row_frame,
                        from_=2,
                        to=10,
                        increment=1,
                        textvariable=series_polynomial_order,
                        width=3,
                    )
                    polynomial_order_widget.pack(side="left", padx=(0, 8))
                    color_button = tk.Button(
                        row_frame,
                        text="Color",
                        width=6,
                        background=series_color_variable.get(),
                    )

                    def choose_series_color() -> None:
                        selected = colorchooser.askcolor(
                            color=series_color_variable.get(),
                            parent=window,
                            title="Choose series color",
                        )[1]
                        if selected:
                            series_color_variable.set(selected)
                            color_button.configure(background=selected)
                            schedule_live_render()

                    color_button.configure(command=choose_series_color)
                    color_button.pack(side="left", padx=(0, 8))
                tick_widget: ttk.Combobox | None = None
                if view.view_type == "reaction_diagram":
                    ttk.Label(row_frame, text="X tick labels").pack(side="left")
                    tick_widget = ttk.Combobox(
                        row_frame,
                        textvariable=tick_variable,
                        values=available_labels,
                        state="readonly",
                        width=18,
                    )
                    tick_widget.pack(side="left", padx=(4, 8))
                row: dict[str, object] = {
                    "frame": row_frame,
                    "label": label,
                    "node_selection": node_variable,
                    "x_selection": x_variable,
                    "y_selection": y_variable,
                    "node_selector": node_widget,
                    "x_selector": x_widget,
                    "y_selector": y_widget,
                    "tick_selection": tick_variable,
                    "tick_selector": tick_widget,
                    "regression_text": regression_text,
                    "series_regression": series_regression,
                    "series_polynomial_order": series_polynomial_order,
                    "regression_selector": regression_widget,
                    "polynomial_order_input": polynomial_order_widget,
                    "series_color": series_color_variable,
                    "color_button": color_button if view.view_type == "xy" else None,
                }
                ttk.Button(
                    row_frame,
                    text="↑",
                    width=2,
                    command=lambda: move_xy_series(row, -1),
                ).pack(side="left")
                ttk.Button(
                    row_frame,
                    text="↓",
                    width=2,
                    command=lambda: move_xy_series(row, 1),
                ).pack(side="left")
                remove_button = ttk.Button(
                    row_frame,
                    text="Remove",
                    command=lambda: remove_xy_series(row),
                )
                remove_button.pack(side="left")
                row["remove_button"] = remove_button
                ttk.Label(
                    row_frame,
                    textvariable=regression_text,
                    foreground="#475569",
                ).pack(side="left", padx=(10, 0), fill="x", expand=True)
                xy_series_rows.append(row)
                update_xy_remove_buttons()

                def refresh_xy_columns(_event: object | None = None) -> None:
                    next_columns = numeric_columns(node_variable.get())
                    next_labels = all_columns(node_variable.get())
                    x_widget.configure(values=next_columns)
                    y_widget.configure(values=next_columns)
                    if x_variable.get() not in next_columns:
                        x_variable.set(next_columns[-2])
                    if y_variable.get() not in next_columns:
                        y_variable.set(next_columns[-1])
                    if tick_widget is not None:
                        tick_widget.configure(values=next_labels)
                        if tick_variable.get() not in next_labels:
                            tick_variable.set(
                                "reaction_state"
                                if "reaction_state" in next_labels
                                else next_labels[0]
                            )
                    schedule_live_render()

                node_widget.bind("<<ComboboxSelected>>", refresh_xy_columns)
                x_widget.bind("<<ComboboxSelected>>", schedule_live_render)
                y_widget.bind("<<ComboboxSelected>>", schedule_live_render)
                if regression_widget is not None:
                    regression_widget.bind("<<ComboboxSelected>>", schedule_live_render)
                if polynomial_order_widget is not None:
                    polynomial_order_widget.bind("<<Increment>>", schedule_live_render)
                    polynomial_order_widget.bind("<<Decrement>>", schedule_live_render)
                if tick_widget is not None:
                    tick_widget.bind("<<ComboboxSelected>>", schedule_live_render)
                if len(xy_series_rows) >= 10 and xy_add_series_button is not None:
                    xy_add_series_button.configure(state="disabled")

            configured_series = saved_config.get("series", [])
            if unavailable_saved_sources:
                ttk.Label(
                    xy_series_frame,
                    text=(
                        "Saved DataFrame source(s) unavailable: "
                        + ", ".join(unavailable_saved_sources)
                    ),
                    foreground="#b91c1c",
                ).pack(anchor="w")
            if not available_xy_nodes:
                ttk.Label(
                    xy_series_frame,
                    text="No materialized DataFrame has two numerical columns.",
                    foreground="#b91c1c",
                ).pack(anchor="w")
            else:
                if isinstance(configured_series, list):
                    for item in configured_series[:10]:
                        if isinstance(item, dict):
                            add_xy_series(
                                str(item.get("node_id", "")),
                                str(item.get("x", "")),
                                str(item.get("y", "")),
                                str(item.get("tick_column", "")),
                                str(item.get("regression", "")),
                                int(item.get("polynomial_order", 2)),
                                str(item.get("color", "#0072B2")),
                            )
                if not xy_series_rows:
                    add_xy_series(source_node.get())

                def add_next_xy_series() -> None:
                    previous = xy_series_rows[-1]
                    node_variable = previous["node_selection"]
                    x_variable = previous["x_selection"]
                    y_variable = previous["y_selection"]
                    assert isinstance(node_variable, tk.StringVar)
                    assert isinstance(x_variable, tk.StringVar)
                    assert isinstance(y_variable, tk.StringVar)
                    columns = numeric_columns(node_variable.get())
                    y_position = columns.index(y_variable.get())
                    next_y = (
                        columns[y_position + 1]
                        if y_position < len(columns) - 1
                        else columns[y_position - 1]
                    )
                    add_xy_series(node_variable.get(), x_variable.get(), next_y)
                    schedule_live_render()

                xy_add_series_button = ttk.Button(
                    xy_series_frame,
                    text="Add y values",
                    command=add_next_xy_series,
                )
                xy_add_series_button.pack(anchor="w", pady=(4, 0))
            xy_axis_row = ttk.LabelFrame(appearance_body, text="Axes", padding=(8, 4))
            xy_axis_row.pack(fill="x", pady=(0, 10))
            ttk.Label(xy_axis_row, text="X-axis label").pack(side="left")
            ttk.Entry(xy_axis_row, textvariable=xy_x_axis_label, width=24).pack(
                side="left", padx=(6, 14)
            )
            ttk.Label(xy_axis_row, text="Y-axis label").pack(side="left")
            ttk.Entry(xy_axis_row, textvariable=xy_y_axis_label, width=24).pack(
                side="left", padx=(6, 0)
            )
            xy_size_row = ttk.LabelFrame(appearance_body, text="Figure size", padding=(8, 4))
            xy_size_row.pack(fill="x", pady=(0, 10))
            ttk.Label(xy_size_row, text="Figure width (in)").pack(side="left")
            ttk.Entry(xy_size_row, textvariable=figure_width, width=7).pack(
                side="left", padx=(6, 14)
            )
            ttk.Label(xy_size_row, text="Figure height (in)").pack(side="left")
            ttk.Entry(xy_size_row, textvariable=figure_height, width=7).pack(
                side="left", padx=(6, 0)
            )
            note_row = 9
        if view.view_type in {"phase_temperature", "phase_operating_conditions"}:
            scientific_state = "normal"
            selector_state = "readonly"
            source_row = ttk.Frame(body)
            source_row.grid(row=4, column=0, columnspan=2, sticky="ew", pady=4)
            ttk.Label(source_row, text="Source DataFrame").pack(side="left")
            ttk.Combobox(
                source_row,
                textvariable=source_node,
                values=tuple(self.graph.nodes),
                state=selector_state,
                width=30,
            ).pack(side="left", padx=(6, 14))
            ttk.Label(source_row, text="Expression").pack(side="left")
            ttk.Entry(source_row, textvariable=expression, width=25, state=scientific_state).pack(
                side="left", padx=(6, 14)
            )
            ttk.Label(source_row, text="Legend label column").pack(side="left")
            ttk.Entry(source_row, textvariable=legend_label, width=18, state=scientific_state).pack(
                side="left", padx=(6, 0)
            )
            reference_row = ttk.Frame(body)
            reference_row.grid(row=5, column=0, columnspan=2, sticky="ew", pady=4)
            ttk.Label(reference_row, text="Clean reference").pack(side="left")
            ttk.Entry(
                reference_row, textvariable=clean_reference, width=24, state=scientific_state
            ).pack(side="left", padx=(6, 14))
            ttk.Label(reference_row, text="Temperature K").pack(side="left")
            ttk.Entry(
                reference_row, textvariable=temperature_min, width=7, state=scientific_state
            ).pack(side="left", padx=(6, 2))
            ttk.Label(reference_row, text="to").pack(side="left")
            ttk.Entry(
                reference_row, textvariable=temperature_max, width=7, state=scientific_state
            ).pack(side="left", padx=(2, 14))
            ttk.Label(reference_row, text="log10 ratio").pack(side="left")
            ttk.Entry(
                reference_row, textvariable=ratio_log_min, width=7, state=scientific_state
            ).pack(side="left", padx=(6, 2))
            ttk.Label(reference_row, text="to").pack(side="left")
            ttk.Entry(
                reference_row, textvariable=ratio_log_max, width=7, state=scientific_state
            ).pack(side="left", padx=(2, 0))
            ratio_row = ttk.Frame(body)
            ratio_row.grid(row=6, column=0, columnspan=2, sticky="ew", pady=4)
            ttk.Label(ratio_row, text="Displayed ratio").pack(side="left")
            ratio_choices = (
                ("h2_over_h2o", "h2o_over_h2")
                if scientific_preset == "methanol"
                else ("source_ratio", "inverse_ratio")
            )
            ttk.Combobox(
                ratio_row,
                textvariable=displayed_ratio,
                values=ratio_choices,
                state=selector_state,
                width=16,
            ).pack(side="left", padx=(6, 14))
            ttk.Label(ratio_row, text="Legend columns").pack(side="left")
            ttk.Spinbox(ratio_row, from_=1, to=12, textvariable=legend_ncol, width=6).pack(
                side="left", padx=(6, 14)
            )
            ttk.Label(ratio_row, text="Scientific preset").pack(side="left")
            preset_selector = ttk.Combobox(
                ratio_row,
                textvariable=scientific_preset_selection,
                values=("methanol", "custom"),
                state="readonly",
                width=10,
            )
            preset_selector.pack(side="left", padx=(6, 8))

            def restore_methanol_defaults() -> None:
                source_ratio_symbol.set("p_H2_over_p_H2O")
                ratio_numerator_label.set("H2")
                ratio_denominator_label.set("H2O")
                displayed_ratio.set("h2_over_h2o")
                scientific_preset_selection.set("methanol")

            ttk.Button(
                ratio_row,
                text="Restore methanol defaults",
                command=restore_methanol_defaults,
            ).pack(side="left")
            operating_row = ttk.Frame(body)
            operating_row.grid(row=7, column=0, columnspan=2, sticky="ew", pady=4)
            ttk.Label(operating_row, text="Ratio symbol").pack(side="left")
            ttk.Entry(
                operating_row, textvariable=source_ratio_symbol, width=24, state=scientific_state
            ).pack(side="left", padx=(6, 14))
            ttk.Label(operating_row, text="Numerator label").pack(side="left")
            ttk.Entry(
                operating_row, textvariable=ratio_numerator_label, width=10, state=scientific_state
            ).pack(side="left", padx=(6, 14))
            ttk.Label(operating_row, text="Denominator label").pack(side="left")
            ttk.Entry(
                operating_row,
                textvariable=ratio_denominator_label,
                width=10,
                state=scientific_state,
            ).pack(side="left", padx=(6, 0))
            temperature_palette_row = ttk.LabelFrame(
                appearance_body, text="Phase colors", padding=(8, 4)
            )
            temperature_palette_row.pack(fill="x", pady=(0, 10))
            ttk.Label(temperature_palette_row, text="Color column").pack(side="left")
            ttk.Entry(temperature_palette_row, textvariable=color_column, width=18).pack(
                side="left", padx=(6, 14)
            )
            for index, variable in enumerate(color_values):
                ttk.Label(temperature_palette_row, text=f"Color {index + 1}").pack(side="left")

                def choose_temperature_color(position: int = index) -> None:
                    selected = colorchooser.askcolor(
                        color=color_values[position].get(),
                        parent=window,
                        title=f"Choose phase color {position + 1}",
                    )[1]
                    if selected:
                        color_values[position].set(selected)
                        color_buttons[position].configure(background=selected)

                button = tk.Button(
                    temperature_palette_row,
                    width=3,
                    background=variable.get(),
                    command=choose_temperature_color,
                )
                button.pack(side="left", padx=(4, 10))
                color_buttons.append(button)
            temperature_color_row = ttk.LabelFrame(
                appearance_body, text="Color range and figure size", padding=(8, 4)
            )
            temperature_color_row.pack(fill="x", pady=(0, 10))
            ttk.Label(temperature_color_row, text="Color minimum").pack(side="left")
            ttk.Entry(temperature_color_row, textvariable=color_min, width=8).pack(
                side="left", padx=(6, 14)
            )
            ttk.Label(temperature_color_row, text="Color maximum").pack(side="left")
            ttk.Entry(temperature_color_row, textvariable=color_max, width=8).pack(
                side="left", padx=(6, 14)
            )
            ttk.Label(temperature_color_row, text="Figure width").pack(side="left")
            ttk.Entry(temperature_color_row, textvariable=figure_width, width=7).pack(
                side="left", padx=(6, 14)
            )
            ttk.Label(temperature_color_row, text="Figure height").pack(side="left")
            ttk.Entry(temperature_color_row, textvariable=figure_height, width=7).pack(
                side="left", padx=(6, 0)
            )
            note_row = 10
        if view.view_type == "phase_fixed_temperature":
            ttk.Label(body, text="Panels (JSON: node_id, expression, label, title)").grid(
                row=4, column=0, sticky="nw", pady=4
            )
            panels_text = tk.Text(body, height=5, width=70, wrap="none")
            panels_text.grid(row=4, column=1, sticky="ew", pady=4)
            panels_text.insert(
                "1.0", json.dumps(saved_config.get("panels") or default_panels, indent=2)
            )
            if scientific_preset == "methanol":
                panels_text.configure(state="disabled")
            fixed_row = ttk.Frame(body)
            fixed_row.grid(row=5, column=0, columnspan=2, sticky="ew", pady=4)
            for label, variable in (
                ("Temperature K", temperature),
                ("log10 ratio min", ratio_log_min),
                ("max", ratio_log_max),
                ("Conversion 1", conversion_one),
                ("Conversion 2", conversion_two),
            ):
                ttk.Label(fixed_row, text=label).pack(side="left")
                ttk.Entry(fixed_row, textvariable=variable, width=7, state="disabled").pack(
                    side="left", padx=(4, 10)
                )
            color_row = ttk.LabelFrame(
                appearance_body, text="Phase colors and figure size", padding=(8, 4)
            )
            color_row.pack(fill="x", pady=(0, 10))
            ttk.Label(color_row, text="Color column").pack(side="left")
            ttk.Entry(color_row, textvariable=color_column, width=20).pack(
                side="left", padx=(4, 10)
            )

            def choose_color(index: int) -> None:
                selected = colorchooser.askcolor(
                    color=color_values[index].get(),
                    parent=window,
                    title=f"Choose phase color {index + 1}",
                )[1]
                if selected:
                    color_values[index].set(selected)
                    color_buttons[index].configure(background=selected)

            for index, variable in enumerate(color_values):
                ttk.Label(color_row, text=f"Color {index + 1}").pack(side="left")
                button = tk.Button(
                    color_row,
                    width=3,
                    background=variable.get(),
                    command=lambda position=index: choose_color(position),
                )
                button.pack(side="left", padx=(4, 10))
                color_buttons.append(button)
            ttk.Label(color_row, text="Figure W × H").pack(side="left")
            ttk.Entry(color_row, textvariable=figure_width, width=5).pack(side="left", padx=(4, 2))
            ttk.Entry(color_row, textvariable=figure_height, width=5).pack(side="left")
            ttk.Label(color_row, text="Color min/max").pack(side="left", padx=(14, 4))
            ttk.Entry(color_row, textvariable=color_min, width=6).pack(side="left")
            ttk.Entry(color_row, textvariable=color_max, width=6).pack(side="left", padx=(2, 0))
            ttk.Checkbutton(
                appearance_body,
                text="Invert x-axis (swap x limits)",
                variable=invert_x_axis,
            ).pack(anchor="w", pady=(0, 8))
            fixed_axes = ttk.LabelFrame(
                appearance_body, text="Axes and phase labels", padding=(8, 4)
            )
            fixed_axes.pack(fill="x", pady=(0, 10))
            ttk.Label(fixed_axes, text="X-axis label").grid(row=0, column=0, sticky="w", pady=4)
            ttk.Entry(fixed_axes, textvariable=x_axis_label, width=54).grid(
                row=0, column=1, sticky="ew", pady=4
            )
            ttk.Label(fixed_axes, text="Colorbar label").grid(row=1, column=0, sticky="w", pady=4)
            ttk.Entry(fixed_axes, textvariable=colorbar_label, width=54).grid(
                row=1, column=1, sticky="ew", pady=4
            )
            font_row = ttk.Frame(fixed_axes)
            font_row.grid(row=2, column=0, columnspan=2, sticky="ew", pady=4)
            ttk.Label(font_row, text="Phase-label rotation °").pack(side="left")
            ttk.Spinbox(
                font_row, from_=0, to=360, increment=15, textvariable=phase_label_rotation, width=7
            ).pack(side="left", padx=(4, 14))
            fixed_axes.columnconfigure(1, weight=1)
            note_row = 11
        if view.view_type in {
            "phase_temperature",
            "phase_operating_conditions",
            "phase_fixed_temperature",
        }:
            phase_help = {
                "Source DataFrame": "Materialized node containing the phase rows.",
                "Expression": (
                    "SymPy-compatible column using one reference and unit; created upstream."
                ),
                "Legend label column": "Column used to name phases in the legend.",
                "Clean reference": "Label assigned to the inserted zero-energy reference.",
                "Temperature K": "Temperature range in kelvin.",
                "log10 ratio": "Log10 bounds of the pressure ratio.",
                "Displayed ratio": "Show the source pressure ratio or its reciprocal.",
                "Legend columns": "Number of columns used by the legend.",
                "Scientific preset": "Methanol defaults or a fully editable custom setup.",
                "Ratio symbol": "Exact pressure-ratio symbol present in the expressions.",
                "Numerator label": "Species shown above the ratio bar.",
                "Denominator label": "Species shown below the ratio bar.",
                "Color column": "Numeric column mapped onto the three-color scale.",
                "Color minimum": "Value assigned to the first color.",
                "Color maximum": "Value assigned to the final color.",
                "Color min/max": "Values assigned to the first and final colors.",
                "Color 1": "Color at the configured minimum.",
                "Color 2": "Color halfway between minimum and maximum.",
                "Color 3": "Color at the configured maximum.",
                "Figure width": "Rendered figure width.",
                "Figure height": "Rendered figure height.",
                "Figure W × H": "Rendered figure width and height.",
                "Panels (JSON: node_id, expression, label, title)": (
                    "Panel sources and their expression and label columns."
                ),
                "X-axis label": "Text displayed below the x-axis.",
                "Colorbar label": "Text describing the phase colors.",
                "Phase-label rotation °": "Rotation of labels inside phase bands.",
            }

            def bind_phase_help(parent: tk.Misc) -> None:
                for child in parent.winfo_children():
                    if isinstance(child, ttk.Label):
                        help_text = phase_help.get(str(child.cget("text")))
                        if help_text:
                            view_help_bindings.append(
                                _HoverHelp(child, help_text, hover_explanation)
                            )
                    bind_phase_help(child)

            bind_phase_help(body)
            bind_phase_help(appearance_body)
        horizontal_line_supported = view.view_type != "pie"
        horizontal_line_rows: list[dict[str, object]] = []
        live_traces_ready = False
        if horizontal_line_supported:
            line_frame = ttk.LabelFrame(
                appearance_body,
                text="Horizontal reference lines",
                padding=(8, 4),
            )
            line_frame.pack(fill="x", pady=(0, 10))
            line_rows_frame = ttk.Frame(line_frame)
            line_rows_frame.pack(fill="x", expand=True)

            def add_horizontal_line_row(
                declaration: dict[str, object] | None = None,
                *,
                first: bool = False,
            ) -> None:
                declaration = declaration or {}
                enabled = (
                    horizontal_line_enabled
                    if first
                    else tk.BooleanVar(value=bool(declaration) or not first)
                )
                y_value = (
                    horizontal_line_y
                    if first
                    else tk.StringVar(value=str(declaration.get("y", "")))
                )
                label = (
                    horizontal_line_label
                    if first
                    else tk.StringVar(value=str(declaration.get("label", "")))
                )
                font_size = (
                    horizontal_line_font_size
                    if first
                    else tk.IntVar(
                        value=int(
                            declaration.get(
                                "label_font_size",
                                configured_fonts.get("plot_labels", font_defaults["plot_labels"]),
                            )
                        )
                    )
                )
                row_frame = ttk.Frame(line_rows_frame)
                row_frame.pack(fill="x", expand=True, pady=2)
                ttk.Checkbutton(row_frame, text="Show line", variable=enabled).pack(side="left")
                ttk.Label(row_frame, text="Y value").pack(side="left", padx=(14, 4))
                ttk.Entry(row_frame, textvariable=y_value, width=10).pack(side="left")
                ttk.Label(row_frame, text="Label").pack(side="left", padx=(14, 4))
                ttk.Entry(row_frame, textvariable=label, width=28).pack(
                    side="left", fill="x", expand=True
                )
                ttk.Label(row_frame, text="Label font").pack(side="left", padx=(14, 0))
                font_value = ttk.Label(row_frame, text=f"{font_size.get()} pt", width=6)
                font_value.pack(side="right")

                def set_line_font(value: str) -> None:
                    point_size = max(1, min(40, round(float(value))))
                    if font_size.get() != point_size:
                        font_size.set(point_size)
                    font_value.configure(text=f"{point_size} pt")

                font_scale = ttk.Scale(
                    row_frame,
                    from_=1,
                    to=40,
                    variable=font_size,
                    command=set_line_font,
                    length=110,
                )
                font_scale.pack(side="right", padx=(4, 0))
                row: dict[str, object] = {
                    "frame": row_frame,
                    "enabled": enabled,
                    "y": y_value,
                    "label": label,
                    "font_size": font_size,
                    "font_scale": font_scale,
                }
                horizontal_line_rows.append(row)
                remove_button = ttk.Button(
                    row_frame,
                    text="Remove",
                    command=lambda: remove_horizontal_line_row(row),
                )
                remove_button.pack(side="right", padx=(8, 0))
                row["remove_button"] = remove_button
                if live_traces_ready:
                    for variable in (enabled, y_value, label, font_size):
                        variable.trace_add("write", schedule_live_render)
                    schedule_live_render()

            def remove_horizontal_line_row(row: dict[str, object]) -> None:
                if row not in horizontal_line_rows:
                    return
                horizontal_line_rows.remove(row)
                frame = row["frame"]
                assert isinstance(frame, ttk.Frame)
                frame.destroy()
                schedule_live_render()

            declarations = configured_horizontal_lines or [{}]
            for index, declaration in enumerate(declarations):
                add_horizontal_line_row(declaration, first=index == 0)
            horizontal_line_add_button = ttk.Button(
                line_frame,
                text="Add line",
                command=add_horizontal_line_row,
            )
            horizontal_line_add_button.pack(anchor="w", pady=(4, 0))
            note_row += 1
        font_frame = ttk.LabelFrame(appearance_body, text="Font sizes (pt)", padding=(8, 4))
        font_frame.pack(fill="x", pady=(0, 10))
        font_labels = {
            "title": "Title",
            "plot_labels": "Plot labels",
            "legend": "Legend",
            "ticks": "Ticks",
            "axis_labels": "Axis labels",
        }
        font_scales: dict[str, ttk.Scale] = {}
        for column, (name, variable) in enumerate(font_sizes.items()):
            control = ttk.Frame(font_frame)
            control.grid(row=0, column=column, sticky="ew", padx=4)
            ttk.Label(control, text=font_labels[name]).pack(anchor="w")
            value_label = ttk.Label(control, text=f"{variable.get()} pt", width=6)
            value_label.pack(side="right")

            def set_font(value: str, *, target=variable, label=value_label) -> None:
                point_size = max(1, min(40, round(float(value))))
                if target.get() != point_size:
                    target.set(point_size)
                label.configure(text=f"{point_size} pt")

            scale = ttk.Scale(
                control,
                from_=1,
                to=40,
                variable=variable,
                command=set_font,
                length=145,
            )
            scale.pack(side="left", fill="x", expand=True)
            font_scales[name] = scale
            font_frame.columnconfigure(column, weight=1)
        note_row += 1
        plotting_code_frame = ttk.LabelFrame(
            appearance_body,
            text="Restricted plotting code",
            padding=(8, 4),
        )
        plotting_code_frame.pack(fill="x", pady=(0, 10))
        ttk.Label(plotting_code_frame, text="Preamble").grid(
            row=0, column=0, sticky="nw", padx=(0, 6)
        )
        plot_preamble_text = tk.Text(plotting_code_frame, height=3, width=88, wrap="none")
        plot_preamble_text.grid(row=0, column=1, sticky="ew")
        plot_preamble_text.insert(
            "1.0",
            str(
                saved_config.get(
                    "plot_preamble",
                    "# Example: fig.update_layout(title='My plot')",
                )
            ),
        )
        ttk.Label(plotting_code_frame, text="Postamble").grid(
            row=1, column=0, sticky="nw", padx=(0, 6), pady=(4, 0)
        )
        plot_postamble_text = tk.Text(plotting_code_frame, height=4, width=88, wrap="none")
        plot_postamble_text.grid(row=1, column=1, sticky="ew", pady=(4, 0))
        plot_postamble_text.insert(
            "1.0",
            str(
                saved_config.get(
                    "plot_postamble",
                    "# Example: fig.add_annotation(x=0, y=0, text='label')",
                )
            ),
        )
        plotting_code_frame.columnconfigure(1, weight=1)
        ttk.Label(
            plotting_code_frame,
            text=(
                "Only whitelisted plotting calls and loops over annotations are accepted; "
                "imports and arbitrary Python are rejected."
            ),
            foreground="#475569",
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))
        note_row += 1
        note = tk.StringVar(
            value="The filename is stored with the view and used by saved-view generators."
        )
        ttk.Label(
            appearance_body,
            textvariable=note,
            foreground="#475569",
            wraplength=900,
        ).pack(fill="x", pady=(2, 4))
        body.columnconfigure(1, weight=1)

        def refresh_reaction_columns(*_args: object) -> None:
            if not reaction_column_selectors:
                return
            handle = self.frame_access.handle(source_node.get())
            values = tuple(column.name for column in handle.columns) if handle else ()
            for selector in reaction_column_selectors:
                selector.configure(values=values)

        def refresh_pie_columns(*_args: object) -> None:
            if view.view_type != "pie" or pie_column_selector is None:
                return
            handle = self.frame_access.handle(source_node.get())
            columns = tuple(column.name for column in handle.columns) if handle else ()
            pie_column_selector.configure(values=columns)
            if pie_column.get() not in columns:
                pie_column.set(columns[-1] if columns else "")

        def refresh_pie_details() -> None:
            if view.view_type != "pie" or pie_count_table is None:
                return
            pie_count_table.delete(*pie_count_table.get_children())
            node_id = source_node.get().strip()
            column = pie_column.get().strip()
            try:
                frame = self.session.frame_for_compute(node_id)
                position = tuple(map(str, frame.columns)).index(column)
                counts = column_value_counts(
                    frame,
                    position,
                    top_n=max(2, int(pie_top_n.get())),
                    include_missing=bool(pie_include_missing.get()),
                )
            except (KeyError, TypeError, ValueError, tk.TclError) as exc:
                pie_summary.set("")
                pie_detail_note.set(str(exc))
                return
            pie_summary.set(f"{len(frame):,} rows · {column}")
            for row in counts.itertuples(index=False):
                pie_count_table.insert(
                    "",
                    "end",
                    values=(
                        str(row.value)[:160],
                        int(row.count),
                        f"{row.percentage:.1f}%",
                    ),
                )
            try:
                unique_count = int(frame.iloc[:, position].nunique(dropna=False))
            except TypeError:
                unique_count = int(frame.iloc[:, position].map(str).nunique(dropna=False))
            pie_detail_note.set(
                "Every displayed row has a distinct value; a pie chart may not be informative."
                if unique_count == len(frame) and len(frame)
                else "Chart and counts are view-only; the DataFrame is unchanged."
            )

        def save_filename(*, show_errors: bool = True, refresh_ui: bool = True) -> bool:
            try:
                filename = _validated_view_export_name(export_name.get())
                for other in self.graph.views.values():
                    if other.id != view_id and _view_export_name(other) == filename:
                        raise ValueError(f"Another saved view already uses {filename!r}")
                current = self.graph.views[view_id]
                parameters = dict(current.parameters)
                config = parameters.get("config")
                updated_sources = current.source_nodes
                if isinstance(config, dict):
                    updated_config = {**config, "export_name": filename}
                    assert plot_preamble_text is not None and plot_postamble_text is not None
                    plot_preamble = plot_preamble_text.get("1.0", "end-1c")
                    plot_postamble = plot_postamble_text.get("1.0", "end-1c")
                    validate_plot_snippet(plot_preamble, backend="plotly")
                    validate_plot_snippet(plot_postamble, backend="plotly")
                    updated_config["plot_preamble"] = plot_preamble
                    updated_config["plot_postamble"] = plot_postamble
                    updated_config["title"] = title_text.get().strip()
                    updated_config["font_sizes"] = {
                        name: int(variable.get()) for name, variable in font_sizes.items()
                    }
                    if any(
                        value < 1 or value > 40 for value in updated_config["font_sizes"].values()
                    ):
                        raise ValueError("Font sizes must be between 1 and 40 pt")
                    legend_columns = int(legend_ncol.get())
                    if legend_columns < 1:
                        raise ValueError("Legend columns must be at least 1")
                    bbox_values = (legend_bbox_x.get().strip(), legend_bbox_y.get().strip())
                    if bool(bbox_values[0]) != bool(bbox_values[1]):
                        raise ValueError("Legend anchor X and Y must either both be filled or empty")
                    if bbox_values[0]:
                        if not all(math.isfinite(float(value)) for value in bbox_values):
                            raise ValueError("Legend anchors must be finite numbers")
                    numeric_legend = {
                        name: float(variable.get()) for name, variable in legend_numeric.items()
                    }
                    if not 0.0 <= numeric_legend["framealpha"] <= 1.0:
                        raise ValueError("Legend frame opacity must be between 0 and 1")
                    if any(value < 0 or not math.isfinite(value) for value in numeric_legend.values()):
                        raise ValueError("Legend spacing and handle values must be finite and nonnegative")
                    updated_config.update(
                        legend_show=bool(legend_show.get()),
                        legend_title=legend_title.get().strip(),
                        legend_ncol=legend_columns,
                        legend_location=legend_location.get(),
                        legend_orientation=legend_orientation.get(),
                        legend_bbox_x=bbox_values[0],
                        legend_bbox_y=bbox_values[1],
                        legend_frameon=bool(legend_frameon.get()),
                        legend_fancybox=bool(legend_fancybox.get()),
                        legend_shadow=bool(legend_shadow.get()),
                        **{
                            f"legend_{name}": value
                            for name, value in numeric_legend.items()
                        },
                    )
                    if horizontal_line_supported:
                        saved_horizontal_lines: list[dict[str, object]] = []
                        for position, row in enumerate(horizontal_line_rows, start=1):
                            enabled = row["enabled"]
                            y_variable = row["y"]
                            label_variable = row["label"]
                            font_variable = row["font_size"]
                            assert isinstance(enabled, tk.BooleanVar)
                            assert isinstance(y_variable, tk.StringVar)
                            assert isinstance(label_variable, tk.StringVar)
                            assert isinstance(font_variable, tk.IntVar)
                            if not enabled.get():
                                continue
                            y_value = float(y_variable.get())
                            label = label_variable.get().strip()
                            if not math.isfinite(y_value):
                                raise ValueError(
                                    f"Horizontal line {position} Y value must be finite"
                                )
                            if not label:
                                raise ValueError(
                                    f"Horizontal line {position} label must not be empty"
                                )
                            label_font_size = int(font_variable.get())
                            if label_font_size < 1 or label_font_size > 40:
                                raise ValueError(
                                    f"Horizontal line {position} label font must be "
                                    "between 1 and 40 pt"
                                )
                            saved_horizontal_lines.append(
                                {
                                    "y": y_value,
                                    "label": label,
                                    "label_font_size": label_font_size,
                                    "color": "#202020",
                                    "dash": "dash",
                                    "width": 1.2,
                                    "label_position": "top left",
                                }
                            )
                        if saved_horizontal_lines:
                            updated_config["horizontal_lines"] = saved_horizontal_lines
                        else:
                            updated_config.pop("horizontal_lines", None)
                    if current.view_type in {
                        "reaction_profile",
                        "adsorbate_comparison",
                        "value_per_category",
                        "adsorption_bump",
                        "adsorption_waterfall",
                        "pie",
                    }:
                        selected_source = source_node.get().strip()
                        if selected_source not in self.graph.nodes:
                            raise ValueError("Choose a valid source DataFrame")
                        updated_config["node_id"] = selected_source
                        updated_sources = (selected_source,)
                    if current.view_type == "value_per_category":
                        handle = self.frame_access.handle(selected_source)
                        available_columns = (
                            {column.name for column in handle.columns} if handle else set()
                        )
                        selected_category = category_column.get().strip()
                        selected_value = category_value_column.get().strip()
                        if selected_category not in available_columns:
                            raise ValueError("Choose a valid category column")
                        if selected_value not in available_columns:
                            raise ValueError("Choose a valid numeric value column")
                        updated_config.update(
                            category_column=selected_category,
                            value_column=selected_value,
                            x_axis_label=category_x_label.get().strip() or selected_category,
                            y_axis_label=category_y_label.get().strip() or selected_value,
                        )
                    if current.view_type in {
                        "adsorption_bump",
                        "adsorption_waterfall",
                    }:
                        handle = self.frame_access.handle(selected_source)
                        available_columns = (
                            {column.name for column in handle.columns} if handle else set()
                        )
                        selected_columns = {
                            "energy_column": reaction_energy_column.get().strip(),
                            "state_order_column": reaction_state_order_column.get().strip(),
                            "state_label_column": reaction_state_label_column.get().strip(),
                            "state_tick_label_column": reaction_state_tick_label_column.get().strip(),
                            "series_column": reaction_series_column.get().strip(),
                            "label_column": reaction_row_label_column.get().strip(),
                        }
                        invalid = [
                            value
                            for value in selected_columns.values()
                            if value not in available_columns
                        ]
                        if invalid:
                            raise ValueError(
                                "Choose valid reaction-plot columns: " + ", ".join(invalid)
                            )
                        width = int(float(figure_width.get()))
                        height = int(float(figure_height.get()))
                        if width < 500 or height < 400:
                            raise ValueError(
                                "Reaction plots need a width of at least 500 px "
                                "and a height of at least 400 px"
                            )
                        updated_config.update(
                            **selected_columns,
                            figure_width=width,
                            figure_height=height,
                        )
                        if current.view_type == "adsorption_bump":
                            rank_method = reaction_rank_method.get().strip()
                            if rank_method not in {
                                "min",
                                "dense",
                                "first",
                                "average",
                                "max",
                            }:
                                raise ValueError("Choose a valid rank-tie method")
                            order_algorithm = reaction_state_order_algorithm.get().strip()
                            if order_algorithm not in {
                                "exact_dynamic_programming",
                                "networkx_approximate",
                            }:
                                raise ValueError("Choose a valid adsorbate-order algorithm")
                            updated_config.update(
                                rank_method=rank_method,
                                lower_energy_is_better=bool(reaction_lower_is_better.get()),
                                optimize_state_order=bool(reaction_optimize_state_order.get()),
                                state_order_algorithm=order_algorithm,
                                show_endpoint_labels=bool(reaction_show_labels.get()),
                            )
                        else:
                            subplot_columns = int(reaction_subplot_columns.get())
                            if subplot_columns < 1 or subplot_columns > 4:
                                raise ValueError(
                                    "Waterfall subplot columns must be between 1 and 4"
                                )
                            updated_config.update(
                                subplot_columns=subplot_columns,
                                shared_y_axis=bool(reaction_shared_y_axis.get()),
                                show_energy_labels=bool(reaction_show_labels.get()),
                            )
                    if current.view_type == "dataframe_difference_waterfall":
                        left_node = difference_left_node.get().strip()
                        right_node = difference_right_node.get().strip()
                        if left_node not in self.graph.nodes or right_node not in self.graph.nodes:
                            raise ValueError("Choose two valid source DataFrames")
                        selections = (
                            (
                                left_node,
                                difference_left_value.get().strip(),
                                difference_left_merge.get().strip(),
                            ),
                            (
                                right_node,
                                difference_right_value.get().strip(),
                                difference_right_merge.get().strip(),
                            ),
                        )
                        for position, (node, value_column, merge_column) in enumerate(
                            selections, start=1
                        ):
                            handle = self.frame_access.handle(node)
                            available = (
                                {column.name for column in handle.columns} if handle else set()
                            )
                            missing = [
                                column
                                for column in (value_column, merge_column)
                                if column not in available
                            ]
                            if missing:
                                raise ValueError(
                                    f"Comparison source {position} is missing: {', '.join(missing)}"
                                )
                        updated_sources = (left_node, right_node)
                        if difference_label_position.get() not in {
                            "outside",
                            "inside",
                            "auto",
                            "none",
                        }:
                            raise ValueError("Choose a valid difference-label position")
                        updated_config.update(
                            left_node_id=left_node,
                            right_node_id=right_node,
                            left_value_column=selections[0][1],
                            right_value_column=selections[1][1],
                            left_merge_column=selections[0][2],
                            right_merge_column=selections[1][2],
                            show_values=bool(difference_show_values.get()),
                            difference_label_position=difference_label_position.get(),
                        )
                    if current.view_type == "pie":
                        handle = self.frame_access.handle(selected_source)
                        available_columns = (
                            {column.name for column in handle.columns} if handle else set()
                        )
                        selected_column = pie_column.get().strip()
                        if selected_column not in available_columns:
                            raise ValueError("Choose a valid pie-chart column")
                        maximum_slices = int(pie_top_n.get())
                        if maximum_slices < 2 or maximum_slices > 100:
                            raise ValueError("Maximum slices must be between 2 and 100")
                        updated_config.update(
                            column=selected_column,
                            top_n=maximum_slices,
                            include_missing=bool(pie_include_missing.get()),
                        )
                    if current.view_type in {"xy", "reaction_diagram"}:
                        if not xy_series_rows:
                            raise ValueError("At least one X/Y series is required")
                        series = []
                        saved_series = updated_config.get("series", [])
                        series_sources: list[str] = []
                        for index, row in enumerate(xy_series_rows, start=1):
                            node_variable = row["node_selection"]
                            x_variable = row["x_selection"]
                            y_variable = row["y_selection"]
                            tick_variable = row["tick_selection"]
                            series_regression_variable = row["series_regression"]
                            series_polynomial_order_variable = row["series_polynomial_order"]
                            series_color_variable = row["series_color"]
                            assert isinstance(node_variable, tk.StringVar)
                            assert isinstance(x_variable, tk.StringVar)
                            assert isinstance(y_variable, tk.StringVar)
                            assert isinstance(tick_variable, tk.StringVar)
                            assert isinstance(series_regression_variable, tk.StringVar)
                            assert isinstance(series_polynomial_order_variable, tk.IntVar)
                            assert isinstance(series_color_variable, tk.StringVar)
                            series_node = node_variable.get()
                            handle = self.frame_access.handle(series_node)
                            if series_node not in self.graph.nodes or handle is None:
                                raise ValueError(f"X/Y series {index} has an invalid node_id")
                            available = {column.name for column in handle.columns}
                            x_column = x_variable.get()
                            y_column = y_variable.get()
                            for axis_name, selected_column in (
                                ("x", x_column),
                                ("y", y_column),
                            ):
                                if selected_column not in available:
                                    raise ValueError(
                                        f"X/Y series {index} has an invalid {axis_name} column"
                                    )
                            saved = (
                                dict(saved_series[index - 1])
                                if isinstance(saved_series, list)
                                and index <= len(saved_series)
                                and isinstance(saved_series[index - 1], dict)
                                else {}
                            )
                            saved.update(node_id=series_node, x=x_column, y=y_column)
                            if current.view_type == "xy":
                                model = series_regression_variable.get()
                                if model not in {
                                    "Linear regression",
                                    "Polynomial regression",
                                }:
                                    raise ValueError(
                                        f"X/Y series {index} has an invalid regression model"
                                    )
                                order = int(series_polynomial_order_variable.get())
                                if order < 2:
                                    raise ValueError(
                                        "Polynomial regression order must be at least 2"
                                    )
                                saved["regression"] = model
                                saved["polynomial_order"] = order
                                saved["color"] = series_color_variable.get()
                            if current.view_type == "reaction_diagram":
                                tick_column = tick_variable.get()
                                if tick_column not in available:
                                    raise ValueError(
                                        f"Reaction-diagram series {index} has an invalid X tick-label column"
                                    )
                                saved["tick_column"] = tick_column
                                if (
                                    reaction_show_step_differences.get()
                                    and reaction_difference_column.get().strip() not in available
                                ):
                                    raise ValueError(
                                        f"Reaction-diagram series {index} is missing difference column "
                                        f"{reaction_difference_column.get().strip()!r}"
                                    )
                            series.append(saved)
                            series_sources.append(series_node)
                        updated_config["series"] = series
                        if current.view_type == "xy" and xy_regression.get() != "Linear regression":
                            raise ValueError("Choose a valid X/Y regression")
                        width = float(figure_width.get())
                        height = float(figure_height.get())
                        if width <= 0 or height <= 0:
                            raise ValueError("X/Y figure width and height must be positive")
                        updated_config.update(
                            x_axis_label=xy_x_axis_label.get().strip(),
                            y_axis_label=xy_y_axis_label.get().strip(),
                            figure_width=width,
                            figure_height=height,
                        )
                        if current.view_type == "xy":
                            standard_deviations = int(xy_standard_deviations.get())
                            if standard_deviations < 1:
                                raise ValueError(
                                    "Standard deviations must be an integer of at least 1"
                                )
                            updated_config.update(
                                regression=xy_regression.get(),
                                regression_by_series=bool(xy_regression_by_series.get()),
                                standard_deviation_filter=bool(xy_standard_deviation_filter.get()),
                                standard_deviations=standard_deviations,
                            )
                        else:
                            updated_config["level_half_width"] = 0.25
                            updated_config["connect_levels"] = bool(
                                reaction_connect_levels.get()
                            )
                            updated_config["show_step_differences"] = bool(
                                reaction_show_step_differences.get()
                            )
                            updated_config["difference_column"] = (
                                reaction_difference_column.get().strip()
                            )
                        updated_sources = tuple(dict.fromkeys(series_sources))
                    if current.view_type in {
                        "phase_temperature",
                        "phase_operating_conditions",
                    }:
                        selected_source = source_node.get().strip()
                        if selected_source not in self.graph.nodes:
                            raise ValueError("Choose a valid source DataFrame")
                        columns = int(legend_ncol.get())
                        if columns < 1:
                            raise ValueError("Legend columns must be at least 1")
                        temperature_bounds = (
                            float(temperature_min.get()),
                            float(temperature_max.get()),
                        )
                        ratio_bounds = (float(ratio_log_min.get()), float(ratio_log_max.get()))
                        if temperature_bounds[0] >= temperature_bounds[1]:
                            raise ValueError("Temperature minimum must be below maximum")
                        if ratio_bounds[0] >= ratio_bounds[1]:
                            raise ValueError("Ratio minimum must be below maximum")
                        updated_config.update(
                            node_id=selected_source,
                            expression=expression.get().strip(),
                            legend_label=legend_label.get().strip(),
                            clean_reference=clean_reference.get().strip(),
                            temperature_min=temperature_min.get().strip(),
                            temperature_max=temperature_max.get().strip(),
                            ratio_log_min=ratio_log_min.get().strip(),
                            ratio_log_max=ratio_log_max.get().strip(),
                            displayed_ratio=displayed_ratio.get(),
                            legend_ncol=columns,
                            scientific_preset=scientific_preset_selection.get(),
                            source_ratio_symbol=source_ratio_symbol.get().strip(),
                            ratio_numerator_label=ratio_numerator_label.get().strip(),
                            ratio_denominator_label=ratio_denominator_label.get().strip(),
                            color_column=color_column.get().strip(),
                            color_min=float(color_min.get()),
                            color_max=float(color_max.get()),
                            colors=[variable.get().strip() for variable in color_values],
                            figure_width=float(figure_width.get()),
                            figure_height=float(figure_height.get()),
                        )
                        if not all(
                            math.isfinite(updated_config[name])
                            for name in ("color_min", "color_max")
                        ):
                            raise ValueError("Color limits must be finite")
                        if updated_config["color_min"] >= updated_config["color_max"]:
                            raise ValueError("Color minimum must be below color maximum")
                        handle = self.frame_access.handle(selected_source)
                        available_columns = (
                            {column.name for column in handle.columns} if handle else set()
                        )
                        if updated_config["color_column"] not in available_columns:
                            raise ValueError("Choose a valid numeric color column")
                        if any(not color for color in updated_config["colors"]):
                            raise ValueError("All three phase colors must not be empty")
                        if (
                            updated_config["figure_width"] <= 0
                            or updated_config["figure_height"] <= 0
                        ):
                            raise ValueError("Figure width and height must be positive")
                        required_values = (
                            "expression",
                            "legend_label",
                            "source_ratio_symbol",
                            "ratio_numerator_label",
                            "ratio_denominator_label",
                        )
                        if any(not updated_config[name] for name in required_values):
                            raise ValueError(
                                "Expression, labels, and ratio symbol must not be empty"
                            )
                        updated_sources = (selected_source,)
                    if current.view_type == "phase_fixed_temperature":
                        assert panels_text is not None
                        panels = json.loads(panels_text.get("1.0", "end").strip() or "[]")
                        if not isinstance(panels, list) or not panels:
                            raise ValueError("At least one phase-diagram panel is required")
                        panel_sources: list[str] = []
                        for index, panel in enumerate(panels, start=1):
                            if not isinstance(panel, dict):
                                raise ValueError(f"Panel {index} must be a JSON object")
                            panel_node = str(panel.get("node_id", ""))
                            if panel_node not in self.graph.nodes:
                                raise ValueError(f"Panel {index} has an invalid node_id")
                            if not str(panel.get("expression", "")).strip():
                                raise ValueError(f"Panel {index} needs an expression column")
                            panel_sources.append(panel_node)
                        ratio_bounds = (float(ratio_log_min.get()), float(ratio_log_max.get()))
                        if ratio_bounds[0] >= ratio_bounds[1]:
                            raise ValueError("Ratio minimum must be below maximum")
                        updated_config["invert_x_axis"] = bool(invert_x_axis.get())
                        if not x_axis_label.get().strip():
                            raise ValueError("X-axis label must not be empty")
                        if not colorbar_label.get().strip():
                            raise ValueError("Colorbar label must not be empty")
                        updated_config["x_axis_label"] = x_axis_label.get().strip()
                        updated_config["colorbar_label"] = colorbar_label.get().strip()
                        updated_config["phase_label_rotation"] = float(phase_label_rotation.get())
                        updated_config.update(
                            panels=panels,
                            temperature=temperature.get().strip(),
                            ratio_log_min=ratio_log_min.get().strip(),
                            ratio_log_max=ratio_log_max.get().strip(),
                            conversion_one=conversion_one.get().strip(),
                            conversion_two=conversion_two.get().strip(),
                            color_column=color_column.get().strip(),
                            color_min=float(color_min.get()),
                            color_max=float(color_max.get()),
                            colors=[variable.get().strip() for variable in color_values],
                            figure_width=float(figure_width.get()),
                            figure_height=float(figure_height.get()),
                        )
                        float(temperature.get())
                        float(conversion_one.get())
                        float(conversion_two.get())
                        if not updated_config["color_column"] or any(
                            not color for color in updated_config["colors"]
                        ):
                            raise ValueError("Color column and all three colors must not be empty")
                        if not all(
                            math.isfinite(updated_config[name])
                            for name in ("color_min", "color_max")
                        ):
                            raise ValueError("Color limits must be finite")
                        if updated_config["color_min"] >= updated_config["color_max"]:
                            raise ValueError("Color minimum must be below color maximum")
                        if (
                            updated_config["figure_width"] <= 0
                            or updated_config["figure_height"] <= 0
                        ):
                            raise ValueError("Figure width and height must be positive")
                        updated_sources = tuple(dict.fromkeys(panel_sources))
                    parameters["config"] = updated_config
                else:
                    parameters["export_name"] = filename
                    if current.view_type == "phase_fixed_temperature":
                        parameters["invert_x_axis"] = bool(invert_x_axis.get())
                updated = replace(current, source_nodes=updated_sources, parameters=parameters)
                candidate = DataFrameGraph(
                    nodes=self.graph.nodes,
                    edges=self.graph.edges,
                    views={**self.graph.views, view_id: updated},
                )
                candidate.validate(self.registry)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                if show_errors:
                    messagebox.showerror("Invalid saved-view settings", str(exc), parent=window)
                return False
            self.graph = candidate
            export_name.set(filename)
            note.set(f"Saved view settings for {filename}")
            self.status.set(f"Updated saved view settings: {filename}")
            if refresh_ui:
                self.refresh()
            return True

        def render_view() -> None:
            if save_filename(refresh_ui=False):
                settings_notebook.select(preview_body)
                self._run_view_upstream_and_render(view_id, window, plot_host, render_button)

        buttons = ttk.Frame(dialog_body)
        buttons.pack(fill="x", pady=(10, 0))
        ttk.Button(buttons, text="Close", command=window.destroy).pack(side="left")
        export_base_data_button = ttk.Button(
            buttons,
            text="Export base data",
            command=lambda: self.export_view_base_data(view_id, parent=window),
        )
        export_base_data_button.pack(side="left", padx=(8, 0))
        save_button = ttk.Button(buttons, text="Save view settings", command=save_filename)
        save_button.pack(side="left", padx=(8, 0))
        render_button = ttk.Button(buttons, text="Render view", command=render_view)
        render_button.pack(side="left", padx=(8, 0))
        if view.view_type not in {
            "pie",
            "xy",
            "reaction_diagram",
            "reaction_profile",
            "adsorbate_comparison",
            "value_per_category",
            "adsorption_bump",
            "adsorption_waterfall",
            "waterfall",
            "dataframe_difference_waterfall",
            "paired_pathway_waterfall",
            "pathway_difference_waterfall",
            "phase_temperature",
            "phase_fixed_temperature",
            "phase_operating_conditions",
        }:
            render_button.configure(state="disabled")
            note.set(f"V2 does not yet have a renderer for {view.view_type!r}.")
        plot_host = ttk.Frame(preview_body, relief="sunken", padding=6)
        plot_host.pack(fill="both", expand=True)

        live_variables = (
            source_node,
            title_text,
            expression,
            legend_label,
            clean_reference,
            temperature_min,
            temperature_max,
            ratio_log_min,
            ratio_log_max,
            displayed_ratio,
            source_ratio_symbol,
            ratio_numerator_label,
            ratio_denominator_label,
            scientific_preset_selection,
            temperature,
            conversion_one,
            conversion_two,
            color_column,
            color_min,
            color_max,
            figure_width,
            figure_height,
            invert_x_axis,
            legend_ncol,
            legend_show,
            legend_title,
            legend_location,
            legend_orientation,
            legend_bbox_x,
            legend_bbox_y,
            legend_frameon,
            legend_fancybox,
            legend_shadow,
            *legend_numeric.values(),
            x_axis_label,
            colorbar_label,
            phase_label_rotation,
            pie_column,
            pie_top_n,
            pie_include_missing,
            reaction_energy_column,
            reaction_state_order_column,
            reaction_state_label_column,
            reaction_state_tick_label_column,
            reaction_series_column,
            reaction_row_label_column,
            reaction_rank_method,
            reaction_lower_is_better,
            reaction_optimize_state_order,
            reaction_state_order_algorithm,
            reaction_show_labels,
            reaction_subplot_columns,
            reaction_shared_y_axis,
            xy_regression,
            xy_regression_by_series,
            xy_standard_deviation_filter,
            xy_standard_deviations,
            xy_x_axis_label,
            xy_y_axis_label,
            *color_values,
            *font_sizes.values(),
            *(
                variable
                for row in horizontal_line_rows
                for variable in (
                    row["enabled"],
                    row["y"],
                    row["label"],
                    row["font_size"],
                )
            ),
        )
        for variable in live_variables:
            variable.trace_add("write", schedule_live_render)
        if view.view_type in {"phase_temperature", "phase_operating_conditions"}:

            def mark_scientific_preset_custom(*_args: object) -> None:
                if scientific_preset_selection.get() != "custom":
                    scientific_preset_selection.set("custom")

            for variable in (
                source_node,
                expression,
                legend_label,
                clean_reference,
                temperature_min,
                temperature_max,
                ratio_log_min,
                ratio_log_max,
                displayed_ratio,
                source_ratio_symbol,
                ratio_numerator_label,
                ratio_denominator_label,
            ):
                variable.trace_add("write", mark_scientific_preset_custom)
        live_traces_ready = True
        if source_selector is not None and view.view_type == "pie":
            source_selector.bind("<<ComboboxSelected>>", refresh_pie_columns, add=True)
        if source_selector is not None and view.view_type in {
            "adsorption_bump",
            "adsorption_waterfall",
        }:
            source_selector.bind("<<ComboboxSelected>>", refresh_reaction_columns, add=True)
        if panels_text is not None:

            def panels_changed(_event: object) -> None:
                if panels_text.edit_modified():
                    panels_text.edit_modified(False)
                    schedule_live_render()

            panels_text.bind("<<Modified>>", panels_changed, add=True)
            panels_text.edit_modified(False)
        for code_widget in (plot_preamble_text, plot_postamble_text):
            if code_widget is not None:
                code_widget.bind("<KeyRelease>", schedule_live_render, add=True)
        filename_entry.focus_set()
        refresh_pie_columns()
        refresh_reaction_columns()
        refresh_pie_details()
        self._last_view_controls = {
            "window": window,
            "settings_notebook": settings_notebook,
            "setup_tab": setup_body,
            "appearance_tab": appearance_body,
            "legend_tab": legend_body,
            "plot_preamble": plot_preamble_text,
            "plot_postamble": plot_postamble_text,
            "preview_tab": preview_body,
            "export_name": export_name,
            "invert_x_axis": invert_x_axis,
            "legend_ncol": legend_ncol,
            "legend_show": legend_show,
            "legend_title": legend_title,
            "legend_location": legend_location,
            "legend_orientation": legend_orientation,
            "legend_bbox_x": legend_bbox_x,
            "legend_bbox_y": legend_bbox_y,
            "legend_frameon": legend_frameon,
            "legend_fancybox": legend_fancybox,
            "legend_shadow": legend_shadow,
            "legend_numeric": legend_numeric,
            "x_axis_label": x_axis_label,
            "colorbar_label": colorbar_label,
            "phase_label_rotation": phase_label_rotation,
            "pie_column": pie_column,
            "pie_top_n": pie_top_n,
            "pie_include_missing": pie_include_missing,
            "pie_column_selector": pie_column_selector,
            "pie_count_table": pie_count_table,
            "pie_summary": pie_summary,
            "pie_detail_note": pie_detail_note,
            "horizontal_line_enabled": horizontal_line_enabled,
            "horizontal_line_y": horizontal_line_y,
            "horizontal_line_label": horizontal_line_label,
            "horizontal_line_font_size": horizontal_line_font_size,
            "horizontal_line_font_scale": (
                horizontal_line_rows[0]["font_scale"] if horizontal_line_supported else None
            ),
            "horizontal_line_rows": horizontal_line_rows,
            "horizontal_line_add_button": (
                horizontal_line_add_button if horizontal_line_supported else None
            ),
            "reaction_energy_column": reaction_energy_column,
            "reaction_state_order_column": reaction_state_order_column,
            "reaction_state_label_column": reaction_state_label_column,
            "reaction_state_tick_label_column": reaction_state_tick_label_column,
            "reaction_series_column": reaction_series_column,
            "reaction_row_label_column": reaction_row_label_column,
            "reaction_rank_method": reaction_rank_method,
            "reaction_lower_is_better": reaction_lower_is_better,
            "reaction_optimize_state_order": reaction_optimize_state_order,
            "reaction_state_order_algorithm": reaction_state_order_algorithm,
            "reaction_show_labels": reaction_show_labels,
            "reaction_subplot_columns": reaction_subplot_columns,
            "reaction_shared_y_axis": reaction_shared_y_axis,
            "source_node": source_node,
            "title": title_text,
            "expression": expression,
            "legend_label": legend_label,
            "clean_reference": clean_reference,
            "temperature_min": temperature_min,
            "temperature_max": temperature_max,
            "ratio_log_min": ratio_log_min,
            "ratio_log_max": ratio_log_max,
            "displayed_ratio": displayed_ratio,
            "scientific_preset": scientific_preset_selection.get(),
            "scientific_preset_selection": scientific_preset_selection,
            "scientific_controls_locked": False,
            "source_ratio_symbol": source_ratio_symbol,
            "ratio_numerator_label": ratio_numerator_label,
            "ratio_denominator_label": ratio_denominator_label,
            "temperature": temperature,
            "conversion_one": conversion_one,
            "conversion_two": conversion_two,
            "color_column": color_column,
            "color_min": color_min,
            "color_max": color_max,
            "colors": color_values,
            "color_buttons": color_buttons,
            "figure_width": figure_width,
            "figure_height": figure_height,
            "font_sizes": font_sizes,
            "font_scales": font_scales,
            "panels_text": panels_text,
            "xy_series_rows": xy_series_rows,
            "xy_add_series_button": xy_add_series_button,
            "xy_regression": xy_regression,
            "xy_regression_selector": (xy_regression_selector if view.view_type == "xy" else None),
            "xy_regression_by_series": xy_regression_by_series,
            "xy_standard_deviation_filter": xy_standard_deviation_filter,
            "xy_standard_deviations": xy_standard_deviations,
            "xy_x_axis_label": xy_x_axis_label,
            "xy_y_axis_label": xy_y_axis_label,
            "xy_summary": xy_summary,
            "save_button": save_button,
            "render_button": render_button,
            "export_base_data_button": export_base_data_button,
            "plot_host": plot_host,
            "note": note,
            "hover_help": view_help_bindings,
        }
        self._view_controls_by_id[view_id] = self._last_view_controls
        return window

    def _open_pie_view_workbench_style(self, view_id: str) -> tk.Toplevel:
        """Open the legacy Workbench pie layout using the V2 Plotly renderer."""

        view = self.graph.views[view_id]
        saved_config = dict(view.parameters.get("config", view.parameters))
        available_node_ids = [
            node_id
            for node_id in self.graph.nodes
            if (handle := self.frame_access.handle(node_id)) is not None
            and bool(handle.columns)
            and (self.session.is_in_memory(node_id) or node_id in self._valid_cached_nodes)
        ]
        if not available_node_ids:
            raise ValueError("No materialized DataFrame node is available for a pie chart")
        active_node_id = str(saved_config.get("node_id", ""))
        if active_node_id not in available_node_ids:
            active_node_id = available_node_ids[0]
        node_labels = {
            node_id: f"{self.graph.nodes[node_id].name}  [{node_id}]"
            for node_id in available_node_ids
        }
        label_to_node = {label: node_id for node_id, label in node_labels.items()}

        window = tk.Toplevel(self.root)
        self._open_view_windows[view_id] = window
        window.title("Pie chart — value counts")
        window.geometry("900x680")
        window.minsize(700, 520)
        window.transient(self.root)

        controls = ttk.Frame(window, padding=10)
        controls.pack(fill="x")
        ttk.Label(controls, text="Node:").grid(row=0, column=0, sticky="w")
        node_selection = tk.StringVar(value=node_labels[active_node_id])
        node_selector = ttk.Combobox(
            controls,
            textvariable=node_selection,
            values=[node_labels[node_id] for node_id in available_node_ids],
            state="readonly",
            width=38,
        )
        node_selector.grid(row=0, column=1, sticky="ew", padx=(4, 14))
        ttk.Label(controls, text="Column:").grid(row=0, column=2, sticky="w")
        column_selection = tk.StringVar()
        column_selector = ttk.Combobox(
            controls, textvariable=column_selection, state="readonly", width=28
        )
        column_selector.grid(row=0, column=3, sticky="ew", padx=(4, 14))
        ttk.Label(controls, text="Top values:").grid(row=0, column=4, sticky="w")
        top_n = tk.IntVar(value=int(saved_config.get("top_n", 10)))
        top_selector = ttk.Spinbox(controls, from_=2, to=30, textvariable=top_n, width=5)
        top_selector.grid(row=0, column=5, sticky="w", padx=(4, 10))
        include_missing = tk.BooleanVar(value=bool(saved_config.get("include_missing", True)))
        ttk.Checkbutton(controls, text="Include missing", variable=include_missing).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(8, 0)
        )
        summary = tk.StringVar()
        ttk.Label(controls, textvariable=summary, font=("TkDefaultFont", 10, "bold")).grid(
            row=1, column=2, columnspan=3, sticky="w", pady=(8, 0)
        )
        controls.columnconfigure(1, weight=1)
        controls.columnconfigure(3, weight=1)

        configured_fonts = saved_config.get("font_sizes", {})
        if not isinstance(configured_fonts, dict):
            configured_fonts = {}
        font_sizes = {
            name: tk.IntVar(value=int(configured_fonts.get(name, 10)))
            for name in ("plot_labels", "legend", "ticks", "axis_labels")
        }
        font_row = ttk.Frame(controls)
        font_row.grid(row=2, column=0, columnspan=6, sticky="w", pady=(8, 0))
        ttk.Label(font_row, text="Font sizes:").pack(side="left")
        for label, name in (
            ("Plot labels", "plot_labels"),
            ("Legend", "legend"),
            ("X/Y ticks", "ticks"),
            ("Axis labels", "axis_labels"),
        ):
            ttk.Label(font_row, text=f"{label}:").pack(side="left", padx=(10, 2))
            ttk.Spinbox(
                font_row,
                from_=5,
                to=72,
                textvariable=font_sizes[name],
                width=4,
            ).pack(side="left")

        content = ttk.Panedwindow(window, orient="horizontal")
        content.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        chart_frame = ttk.Frame(content)
        table_frame = ttk.Frame(content)
        content.add(chart_frame, weight=3)
        content.add(table_frame, weight=2)
        count_table = ttk.Treeview(
            table_frame,
            columns=("value", "count", "percentage"),
            show="headings",
        )
        count_table.heading("value", text="Value")
        count_table.heading("count", text="Count")
        count_table.heading("percentage", text="Percent")
        count_table.column("value", width=220)
        count_table.column("count", width=75, anchor="e")
        count_table.column("percentage", width=80, anchor="e")
        count_table.pack(fill="both", expand=True)
        note = ttk.Label(table_frame, text="", wraplength=340, justify="left")
        note.pack(fill="x", pady=(8, 0))

        def selected_node_id() -> str:
            return label_to_node[node_selection.get()]

        def selected_frame(node_id: str) -> pd.DataFrame:
            if not self.session.is_in_memory(node_id) and node_id in self._valid_cached_nodes:
                self.executor.restore_frame(node_id, self._load_cached_frame(node_id))
            return self.session.frame_for_compute(node_id)

        def save_settings(*, render: bool) -> bool:
            try:
                node_id = selected_node_id()
                frame = selected_frame(node_id)
                column_name = column_selection.get()
                if column_name not in frame.columns:
                    raise ValueError("Select a column to visualize")
                maximum = int(top_n.get())
                if not 2 <= maximum <= 30:
                    raise ValueError("Top values must be between 2 and 30")
                sizes = {name: int(variable.get()) for name, variable in font_sizes.items()}
                if any(not 5 <= value <= 72 for value in sizes.values()):
                    raise ValueError("Font sizes must be between 5 and 72")
                current = self.graph.views[view_id]
                parameters = dict(current.parameters)
                config = dict(parameters.get("config", parameters))
                config.update(
                    node_id=node_id,
                    column=column_name,
                    top_n=maximum,
                    include_missing=bool(include_missing.get()),
                    font_sizes={
                        **dict(config.get("font_sizes", {})),
                        **sizes,
                        "title": sizes["plot_labels"],
                    },
                    title="Frequency of values",
                )
                parameters["config"] = config
                updated = replace(current, source_nodes=(node_id,), parameters=parameters)
                candidate = DataFrameGraph(
                    nodes=self.graph.nodes,
                    edges=self.graph.edges,
                    views={**self.graph.views, view_id: updated},
                )
                candidate.validate(self.registry)
                self.graph = candidate
                column_position = tuple(map(str, frame.columns)).index(column_name)
                counts = column_value_counts(
                    frame,
                    column_position,
                    top_n=maximum,
                    include_missing=bool(include_missing.get()),
                )
            except (TypeError, ValueError, tk.TclError) as exc:
                note.configure(text=str(exc))
                return False
            window.title(f"Pie chart — {self.graph.nodes[node_id].name} — {column_name}")
            summary.set(f"{len(frame):,} rows · {column_name}")
            count_table.delete(*count_table.get_children())
            for row in counts.itertuples(index=False):
                count_table.insert(
                    "",
                    "end",
                    values=(
                        str(row.value)[:120],
                        int(row.count),
                        f"{row.percentage:.1f}%",
                    ),
                )
            try:
                unique_count = int(frame[column_name].nunique(dropna=False))
            except TypeError:
                unique_count = int(frame[column_name].map(str).nunique(dropna=False))
            note.configure(
                text=(
                    "Every displayed row has a distinct value; a pie chart may not be informative."
                    if unique_count == len(frame) and len(frame)
                    else "Chart is view-only; the DataFrame is unchanged."
                )
            )
            if render:
                try:
                    figure = self._figure_for_view(view_id)
                    plotly_png = _plotly_png_snapshot(figure)
                except Exception as exc:
                    note.configure(text=str(exc))
                    return False
                self._embed_figure_in_view_window(
                    window, chart_frame, figure, plotly_png=plotly_png
                )
                self._publish_graph_gallery_preview(view_id, figure, plotly_png=plotly_png)
            self.status.set("Updated node value-count chart; DataFrame unchanged")
            return True

        first_column_refresh = True

        def refresh_columns(*_args: object) -> None:
            nonlocal first_column_refresh
            node_id = selected_node_id()
            frame = selected_frame(node_id)
            columns = [str(column) for column in frame.columns]
            column_selector.configure(values=columns)
            configured = str(saved_config.get("column", ""))
            position = (
                columns.index(configured)
                if first_column_refresh and configured in columns
                else len(columns) - 1
            )
            first_column_refresh = False
            column_selector.current(max(0, position))
            save_settings(render=False)

        node_selector.bind("<<ComboboxSelected>>", refresh_columns)
        column_selector.bind("<<ComboboxSelected>>", lambda _event: save_settings(render=False))
        top_selector.configure(command=lambda: save_settings(render=False))
        include_missing.trace_add("write", lambda *_args: save_settings(render=False))
        render_button = ttk.Button(
            controls, text="Render view", command=lambda: save_settings(render=True)
        )
        render_button.grid(
            row=1, column=4, sticky="e", pady=(8, 0)
        )
        ttk.Button(controls, text="Close", command=window.destroy).grid(
            row=1, column=5, sticky="e", pady=(8, 0)
        )
        ttk.Button(
            controls,
            text="Save graph as node",
            command=lambda: save_settings(render=False),
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(8, 0))

        def forget_window(event: tk.Event[object]) -> None:
            if event.widget is window:
                self._open_view_windows.pop(view_id, None)
                self._view_controls_by_id.pop(view_id, None)

        window.bind("<Destroy>", forget_window, add=True)
        self._last_view_controls = {
            "window": window,
            "node_selector": node_selector,
            "column_selector": column_selector,
            "node_selection": node_selection,
            "column_selection": column_selection,
            "pie_column": column_selection,
            "pie_top_n": top_n,
            "pie_include_missing": include_missing,
            "pie_column_selector": column_selector,
            "pie_count_table": count_table,
            "pie_summary": summary,
            "pie_detail_note": note,
            "count_table": count_table,
            "summary": summary,
            "font_sizes": font_sizes,
            "top_selector": top_selector,
            "content": content,
            "chart_frame": chart_frame,
            "table_frame": table_frame,
            "redraw": lambda: save_settings(render=True),
            "render_button": render_button,
            "save_graph_node": lambda: save_settings(render=False),
            "plot_host": chart_frame,
        }
        self._view_controls_by_id[view_id] = self._last_view_controls
        refresh_columns()
        self.status.set("Opened node value-count chart; DataFrame unchanged")
        return window

    def _missing_upstream_edges(self, view_id: str) -> list[DataFrameEdge]:
        """Return missing producers for a view in topological execution order."""
        view = self.graph.views[view_id]
        producers = {edge.target_node: edge for edge in self.graph.edges.values()}
        needed_edges: set[str] = set()
        frontier = list(view.source_nodes)
        while frontier:
            node_id = frontier.pop()
            if self.session.is_in_memory(node_id) or node_id in self._valid_cached_nodes:
                continue
            edge = producers.get(node_id)
            if edge is None:
                continue
            if edge.id in needed_edges:
                continue
            needed_edges.add(edge.id)
            frontier.extend(edge.source_nodes)
        return [
            edge for edge in self.graph.topological_edges(self.registry) if edge.id in needed_edges
        ]

    def _run_view_upstream_and_render(
        self,
        view_id: str,
        window: tk.Toplevel,
        plot_host: ttk.Frame,
        render_button: ttk.Button,
    ) -> None:
        """Materialize missing view inputs, then render into the same window."""
        if self._view_run_thread is not None and self._view_run_thread.is_alive():
            return
        try:
            edges = self._missing_upstream_edges(view_id)
        except Exception as exc:
            messagebox.showerror("Could not prepare saved view", str(exc), parent=window)
            return
        if not edges:
            self._render_view(view_id, window=window, plot_host=plot_host)
            return
        render_button.configure(state="disabled")
        self.status.set(f"Calculating {len(edges)} upstream operation(s)…")
        events: queue.Queue[tuple[str, object]] = queue.Queue()

        def worker() -> None:
            try:
                for node_id, node in self.graph.nodes.items():
                    if node.is_root and not self.session.is_in_memory(node_id):
                        self.executor.set_root(node_id, self.source_frames[node_id])
                for edge in edges:
                    self.executor.execute_edge(
                        edge,
                        event_sink=lambda kind, value: events.put((kind, value)),
                        checkpoint_sink=self._checkpoint_node,
                    )
            except Exception as exc:
                events.put(("failed", exc))
            else:
                events.put(("complete", None))

        def poll() -> None:
            finished = False
            while not events.empty():
                kind, value = events.get_nowait()
                if kind == "edge_started":
                    self.status.set(
                        f"Calculating {getattr(value, 'label', '') or getattr(value, 'operation_id', '')}…"
                    )
                elif kind == "failed":
                    finished = True
                    messagebox.showerror("Could not render saved view", str(value), parent=window)
                    self.status.set(f"Graph preparation failed: {value}")
                elif kind == "complete":
                    finished = True
                    self.refresh()
                    self._render_view(view_id, window=window, plot_host=plot_host)
            if finished:
                render_button.configure(state="normal")
                self._view_run_thread = None
            else:
                self.root.after(30, poll)

        self._view_run_thread = threading.Thread(
            target=worker,
            name=f"onepiece-v2-view-{view_id}",
            daemon=True,
        )
        self._view_run_thread.start()
        self.root.after(30, poll)

    def _render_view(
        self,
        view_id: str,
        *,
        window: tk.Toplevel | None = None,
        plot_host: ttk.Frame | None = None,
        checkpoint: bool = False,
    ) -> None:
        view = self.graph.views[view_id]
        configuration = dict(view.parameters.get("config", view.parameters))
        node_id = str(
            configuration.get("node_id", view.source_nodes[0] if view.source_nodes else "")
        )
        configured_series = configuration.get("series", ())
        series_nodes = tuple(
            dict.fromkeys(
                str(series.get("node_id", ""))
                for series in configured_series
                if isinstance(series, dict) and str(series.get("node_id", ""))
            )
        ) if isinstance(configured_series, list) else ()
        required_nodes = (
            series_nodes
            if view.view_type in {"xy", "reaction_diagram"} and series_nodes
            else view.source_nodes or ((node_id,) if node_id else ())
        )
        for source_node in required_nodes:
            if (
                not self.session.is_in_memory(source_node)
                and source_node in self._valid_cached_nodes
            ):
                self.executor.restore_frame(source_node, self._load_cached_frame(source_node))
        missing_nodes = [
            source_node
            for source_node in required_nodes
            if not self.session.is_in_memory(source_node)
        ]
        if missing_nodes:
            messagebox.showinfo(
                "View is not ready",
                "Run the graph before opening this view. Missing source node(s): "
                + ", ".join(missing_nodes),
                parent=window or self.root,
            )
            return
        source_revisions = [
            (
                source_node,
                self.executor.frames[source_node].onepiece_meta.revision_id,
            )
            for source_node in view.source_nodes
            if source_node in self.executor.frames
        ]
        render_key = hashlib.sha256(
            json.dumps(
                {
                    "view_type": view.view_type,
                    "configuration": configuration,
                    "sources": source_revisions,
                },
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
        ).hexdigest()
        cache_hit = False
        try:
            cached = self._rendered_view_cache.get(view_id)
            if cached is not None and cached[0] == render_key:
                figure, plotly_png = cached[1], cached[2]
                cache_hit = True
            else:
                figure = self._figure_for_view(view_id)
                plotly_png = _plotly_png_snapshot(figure)
                self._rendered_view_cache[view_id] = (render_key, figure, plotly_png)
        except Exception as exc:
            messagebox.showerror(
                "Could not render saved view", str(exc), parent=window or self.root
            )
            return
        if (
            cache_hit
            and not checkpoint
            and window is not None
            and plot_host is not None
            and plot_host.winfo_children()
        ):
            if view.view_type in {"xy", "reaction_diagram"}:
                self._update_xy_view_feedback(view_id, figure)
            self.status.set(f"View is already current: {view.title or view.id}")
            return
        if checkpoint:
            self._checkpoint_graph(view_id, figure)
        if window is not None and plot_host is not None:
            self._embed_figure_in_view_window(window, plot_host, figure, plotly_png=plotly_png)
            if view.view_type in {"xy", "reaction_diagram"}:
                self._update_xy_view_feedback(view_id, figure)
        else:
            self._new_figure_window(view.title or view.id, figure, plotly_png=plotly_png)
        self.status.set(f"Rendered saved view: {view.title or view.id}")

    def _update_xy_view_feedback(self, view_id: str, figure: object) -> None:
        """Publish backend-produced X/Y statistics into the open settings window."""

        controls = self._view_controls_by_id.get(view_id)
        if controls is None:
            return
        summary = controls.get("xy_summary")
        if isinstance(summary, tk.StringVar):
            summary.set(str(getattr(figure, "_onepiece_xy_summary", "")))
        regression_values = list(getattr(figure, "_onepiece_xy_regressions", ()))
        rows = controls.get("xy_series_rows", ())
        if not isinstance(rows, list):
            return
        for position, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            variable = row.get("regression_text")
            if isinstance(variable, tk.StringVar):
                variable.set(
                    str(regression_values[position])
                    if position < len(regression_values)
                    else "Regression unavailable"
                )

    def _checkpoint_graph(self, view_id: str, figure: object) -> None:
        """Save a rendered graph immediately; its cache key is parameter-only."""

        if self.project_path is None:
            return
        images_directory = self.project_path.parent / "images"
        if not images_directory.is_dir():
            return
        view = self.graph.views[view_id]
        filename = _validated_view_export_name(_view_export_name(view))
        pdf_path = images_directory / filename
        preview_path = pdf_path.with_suffix(".preview.png")
        pdf_temporary = images_directory / f".{pdf_path.name}.{uuid4().hex}.tmp"
        preview_temporary = images_directory / f".{preview_path.name}.{uuid4().hex}.tmp"
        try:
            _save_rendered_figure(figure, pdf_temporary, file_format="pdf", tight=True)
            _save_rendered_figure(
                figure,
                preview_temporary,
                file_format="png",
                dpi=100,
                tight=True,
            )
            os.replace(pdf_temporary, pdf_path)
            os.replace(preview_temporary, preview_path)
        finally:
            pdf_temporary.unlink(missing_ok=True)
            preview_temporary.unlink(missing_ok=True)
        files = (
            str(pdf_path.relative_to(self.project_path.parent)),
            str(preview_path.relative_to(self.project_path.parent)),
        )
        self._last_exported_graphs[view_id] = files
        self._loaded_graph_files[view_id] = (pdf_path, preview_path)
        self._write_current_manifest()

    def _embed_figure_in_view_window(
        self,
        window: tk.Toplevel,
        plot_host: ttk.Frame,
        figure: object,
        *,
        plotly_png: bytes | None = None,
    ) -> None:
        """Replace the unified saved-view window's plot with one figure."""
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        for existing in tuple(self._view_canvases):
            try:
                widget = existing.get_tk_widget()
                belongs_to_host = widget.master is plot_host
                still_exists = bool(widget.winfo_exists())
            except tk.TclError:
                belongs_to_host = True
                still_exists = False
            if belongs_to_host or not still_exists:
                self._view_canvases.remove(existing)
        for child in plot_host.winfo_children():
            child.destroy()
        display_figure = _matplotlib_display_figure(figure, plotly_png=plotly_png)
        canvas = FigureCanvasTkAgg(display_figure, master=plot_host)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw_idle()
        if plotly_png is None:
            toolbar = NavigationToolbar2Tk(canvas, plot_host, pack_toolbar=False)
            toolbar.update()
            toolbar.pack(fill="x")

            def zoom_native(event: tk.Event[object]) -> str:
                factor = 0.88 if event.delta > 0 else 1 / 0.88
                for axis in display_figure.axes:
                    left, right = axis.get_xlim()
                    center_x = (left + right) / 2.0
                    half_x = (right - left) * factor / 2.0
                    axis.set_xlim(center_x - half_x, center_x + half_x)
                    bottom, top = axis.get_ylim()
                    if axis.get_yscale() == "log" and bottom > 0 and top > 0:
                        center_log = (math.log10(bottom) + math.log10(top)) / 2.0
                        half_log = (math.log10(top) - math.log10(bottom)) * factor / 2.0
                        axis.set_ylim(
                            10 ** (center_log - half_log),
                            10 ** (center_log + half_log),
                        )
                    else:
                        center_y = (bottom + top) / 2.0
                        half_y = (top - bottom) * factor / 2.0
                        axis.set_ylim(center_y - half_y, center_y + half_y)
                canvas.draw_idle()
                return "break"

            canvas.get_tk_widget().bind("<Control-MouseWheel>", zoom_native, add=True)
            canvas.get_tk_widget().bind("<Command-MouseWheel>", zoom_native, add=True)
        self._view_canvases.append(canvas)
        export_controls = ttk.Frame(plot_host)
        export_controls.pack(fill="x", pady=(6, 0))
        pdf_button = ttk.Button(
            export_controls,
            text="Export PDF…",
            command=lambda: self._export_figure(window, figure, window.title(), file_format="pdf"),
        )
        pdf_button.pack(side="right")
        svg_button = ttk.Button(
            export_controls,
            text="Export SVG…",
            command=lambda: self._export_figure_svg(window, figure, window.title()),
        )
        svg_button.pack(side="right", padx=(0, 8))
        png_button = ttk.Button(
            export_controls,
            text="Export PNG…",
            command=lambda: self._export_figure(window, figure, window.title(), file_format="png"),
        )
        png_button.pack(side="right", padx=(0, 8))
        self._last_embedded_export_controls = {
            "export_pdf_button": pdf_button,
            "export_svg_button": svg_button,
            "export_png_button": png_button,
        }

    def _export_figure_svg(self, window: tk.Toplevel, figure: object, title: str) -> None:
        self._export_figure(window, figure, title, file_format="svg")

    def _export_figure(
        self,
        window: tk.Toplevel,
        figure: object,
        title: str,
        *,
        file_format: str,
    ) -> None:
        """Export the currently displayed Matplotlib figure without rerendering it."""
        if file_format not in {"pdf", "svg", "png"}:
            raise ValueError(f"Unsupported graph export format: {file_format}")
        stem = (
            "_".join(
                part
                for part in "".join(
                    character if character.isalnum() else " " for character in title
                ).split()
                if part
            )
            or "graph"
        )
        selected = filedialog.asksaveasfilename(
            parent=window,
            title=f"Export graph as {file_format.upper()}",
            defaultextension=f".{file_format}",
            initialfile=f"{stem}.{file_format}",
            filetypes={
                "pdf": [("Portable Document Format", "*.pdf")],
                "svg": [("Scalable Vector Graphics", "*.svg")],
                "png": [("Portable Network Graphics", "*.png")],
            }[file_format],
        )
        if not selected:
            return
        target = Path(selected).resolve()
        try:
            # Do not rerender, resize, or tight-crop: preserve the dimensions of
            # the figure currently attached to the visible Tk canvas.
            _save_rendered_figure(figure, target, file_format=file_format)
        except Exception as exc:
            messagebox.showerror(f"Could not export {file_format.upper()}", str(exc), parent=window)
            return
        self.status.set(f"Exported graph {file_format.upper()}: {target.name}")

    def _new_figure_window(
        self,
        title: str,
        figure: object,
        *,
        plotly_png: bytes | None = None,
    ) -> tk.Toplevel:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

        window = tk.Toplevel(self.root)
        window.title(title)
        window.geometry("1100x760")
        controls = ttk.Frame(window, padding=(10, 8, 10, 0))
        controls.pack(fill="x")

        export_pdf_button = ttk.Button(
            controls,
            text="Export PDF…",
            command=lambda: self._export_figure(window, figure, title, file_format="pdf"),
        )
        export_pdf_button.pack(side="right")
        export_button = ttk.Button(
            controls,
            text="Export SVG…",
            command=lambda: self._export_figure_svg(window, figure, title),
        )
        export_button.pack(side="right", padx=(0, 8))
        export_png_button = ttk.Button(
            controls,
            text="Export PNG…",
            command=lambda: self._export_figure(window, figure, title, file_format="png"),
        )
        export_png_button.pack(side="right", padx=(0, 8))
        display_figure = _matplotlib_display_figure(figure, plotly_png=plotly_png)
        canvas = FigureCanvasTkAgg(display_figure, master=window)
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)
        canvas.draw_idle()
        self._view_canvases.append(canvas)
        self._last_figure_controls = {
            "window": window,
            "canvas": canvas,
            "export_svg_button": export_button,
            "export_pdf_button": export_pdf_button,
            "export_png_button": export_png_button,
        }

        def cleanup(_event: tk.Event[object]) -> None:
            if _event.widget is window and canvas in self._view_canvases:
                self._view_canvases.remove(canvas)

        window.bind("<Destroy>", cleanup, add=True)
        return window

    def _open_reaction_profile(self, node_id: str, configuration: dict[str, object]) -> None:
        from matplotlib.figure import Figure

        frame = self.session.frame_for_compute(node_id)
        required = {"state_order", "reaction_state", "rxnE", "surface_ref_name"}
        missing = sorted(required - set(frame.columns))
        if missing:
            messagebox.showerror(
                "Could not open reaction profile",
                f"Prepared DataFrame is missing columns: {missing}",
                parent=self.root,
            )
            return
        title = str(configuration.get("title", self.graph.nodes[node_id].name))
        figure = Figure(figsize=(10, 6.5), dpi=100)
        axis = figure.add_subplot(111)
        label_column = "surface_label" if "surface_label" in frame else "surface_ref_name"
        for surface, rows in frame.groupby(label_column, sort=True, dropna=False):
            ordered = rows.sort_values(["state_order", "rxnE"])
            axis.plot(
                ordered["state_order"],
                ordered["rxnE"],
                marker="o",
                alpha=0.78,
                label=str(surface),
            )
        labels = (
            frame[["state_order", "reaction_state"]].drop_duplicates().sort_values("state_order")
        )
        axis.set_xticks(
            labels["state_order"].astype(float),
            labels["reaction_state"].astype(str),
            rotation=35,
            ha="right",
        )
        axis.set_xlabel("Prepared reaction state")
        axis.set_ylabel("Reaction free energy / eV")
        axis.set_title(title)
        axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
        axis.grid(True, alpha=0.25)
        if frame[label_column].nunique(dropna=False) <= 20:
            axis.legend(loc="best", fontsize=8)
        figure.tight_layout()
        self._new_figure_window(title, figure)

    def _open_adsorbate_comparison(self, node_id: str, configuration: dict[str, object]) -> None:
        import numpy as np
        from matplotlib.figure import Figure

        frame = self.session.frame_for_compute(node_id)
        required = {"surface_ref_name", "rxnE", "reaction_state", "state_order"}
        missing = sorted(required - set(frame.columns))
        if missing:
            messagebox.showerror(
                "Could not compare adsorbate",
                f"Prepared DataFrame is missing columns: {missing}",
                parent=self.root,
            )
            return
        title = str(configuration.get("title", self.graph.nodes[node_id].name))
        label_column = "surface_label" if "surface_label" in frame else "surface_ref_name"
        panel_values = (
            frame["comparison_panel"]
            if "comparison_panel" in frame
            else pd.Series("Prepared calculations", index=frame.index)
        )
        calculation_values = (
            frame["calculation_label"] if "calculation_label" in frame else frame[label_column]
        )
        display = frame.assign(
            _comparison_panel=panel_values,
            _calculation_label=calculation_values,
        )
        panels = list(display.groupby("_comparison_panel", sort=True, dropna=False))
        column_count = min(2, max(1, len(panels)))
        row_count = max(1, (len(panels) + column_count - 1) // column_count)
        figure = Figure(figsize=(11.5, max(6.5, 3.4 * row_count)), dpi=100)
        axes = list(figure.subplots(row_count, column_count, squeeze=False).flat)
        for axis, (panel, rows) in zip(axes, panels, strict=False):
            ordered = rows.sort_values([label_column, "Name"], na_position="last")
            positions = np.arange(len(ordered), dtype=float)
            seen_surfaces: set[str] = set()
            for position, (_, calculation) in enumerate(ordered.iterrows()):
                surface = str(calculation[label_column])
                legend_label = surface if surface not in seen_surfaces else "_nolegend_"
                seen_surfaces.add(surface)
                axis.bar(
                    position,
                    float(calculation["rxnE"]),
                    width=0.78,
                    alpha=0.82,
                    label=legend_label,
                )
            axis.set_xticks(
                positions,
                ordered["_calculation_label"].astype(str),
                rotation=70,
                ha="right",
                fontsize=7,
            )
            axis.set_xlabel("Calculation")
            axis.set_ylabel("Reaction free energy / eV")
            axis.set_title(str(panel), fontsize=10)
            axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
            axis.grid(True, axis="y", alpha=0.25)
            if seen_surfaces:
                axis.legend(loc="best", fontsize=7)
        for axis in axes[len(panels) :]:
            axis.set_visible(False)
        figure.suptitle(title)
        figure.tight_layout(rect=(0, 0, 1, 0.98))
        self._new_figure_window(title, figure)


def run_dataframe_workbench_v2(
    path: str | Path | None = None,
    *,
    root: tk.Tk | None = None,
    splash: object | None = None,
) -> int:
    root = root or tk.Tk()
    if splash is None:
        splash = TkStartupSplash(root, message="Loading DataFrame workbench…")
    try:
        DataFrameWorkbenchV2(root, path=path)
    except Exception:
        root.destroy()
        raise
    try:
        splash.close()  # type: ignore[attr-defined]
    except (AttributeError, tk.TclError):
        try:
            splash.destroy()  # type: ignore[attr-defined]
        except (AttributeError, tk.TclError):
            root.deiconify()
    activate_tk_window(root)
    root.mainloop()
    return 0
