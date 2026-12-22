"""Tkinter vNext: DataFrame nodes connected by transformation edges."""

from __future__ import annotations

import hashlib
import io
import json
import os
import queue
import subprocess  # nosec B404 - argv-only local folder reveal
import sys
import time
import tkinter as tk
import tkinter.font as tkfont
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from tkinter import colorchooser, filedialog, messagebox, simpledialog, ttk
from typing import Any

import numpy as np
import pandas as pd

from onepiece.adsorption.stoichiometry import DEFAULT_ADSORBATE_NATOMS
from onepiece.ase_analysis import LAYER_COUNT_DEFAULT_PARAMETERS
from onepiece.dataframe_graph import (
    DataFrameNode,
    OperationSummary,
    TransformationEdge,
    column_value_counts,
    execute_operation,
    graph_to_dict,
    operation_catalog,
)
from onepiece.dataframe_normalization import drop_all_missing_columns
from onepiece.dftdataframe_import import (
    crawl_ui_root_to_frame,
    drop_redundant_calculation_path_columns,
)
from onepiece.phase_diagrams import (
    build_fixed_temperature_phase_intervals,
    build_h2_h2o_temperature_phase_diagram,
    build_ordered_phase_boundaries,
    plot_fixed_temperature_phase_diagram,
    plot_h2_h2o_temperature_phase_diagram,
    plot_ordered_phase_boundaries,
)
from onepiece.regression import fit_linear_regression
from onepiece.sources import read_dataset_path
from onepiece_studio.branding import (
    TkStartupSplash,
    activate_tk_window,
    apply_tk_application_identity,
    apply_tk_window_icon,
)
from onepiece_studio.desktop_project import (
    LazySnapshotFrames,
    _write_snapshot_hdf,
)

NODE_W, NODE_H = 210, 88
CANVAS_W, CANVAS_H = 4000, 3000
MIN_CANVAS_ZOOM, MAX_CANVAS_ZOOM = 0.02, 2.5
PLOT_FONT_DEFAULTS = {
    "plot_labels": 10,
    "legend": 10,
    "ticks": 10,
    "axis_labels": 10,
}


def _new_plot_font_variables() -> dict[str, tk.IntVar]:
    return {
        name: tk.IntVar(value=value) for name, value in PLOT_FONT_DEFAULTS.items()
    }


def _add_plot_font_controls(
    parent: tk.Misc,
    variables: dict[str, tk.IntVar],
) -> None:
    labels = (
        ("Plot labels", "plot_labels"),
        ("Legend", "legend"),
        ("X/Y ticks", "ticks"),
        ("Axis labels", "axis_labels"),
    )
    ttk.Label(parent, text="Font sizes:").pack(side="left")
    for label, name in labels:
        ttk.Label(parent, text=f"{label}:").pack(side="left", padx=(10, 2))
        ttk.Spinbox(
            parent,
            from_=5,
            to=72,
            textvariable=variables[name],
            width=4,
        ).pack(side="left")


def _plot_font_size(variable: tk.IntVar, name: str) -> int:
    value = int(variable.get())
    if not 5 <= value <= 72:
        raise ValueError(f"{name} font size must be between 5 and 72")
    return value


DEFAULTS: dict[str, dict[str, Any]] = {
    "columns.calculate": {"expressions": {"new_column": "A + B"}},
    "rows.filter": {"expression": "A.notna()"},
    "rows.filter_gas_phases": {},
    "columns.select": {"keep": ["A", "B"]},
    "columns.rename": {"mapping": {"old": "new"}},
    "columns.astype": {"dtypes": {"A": "float64"}},
    "rows.sort": {"by": ["A"], "ascending": True},
    "index.set": {"columns": ["Name"], "drop": True},
    "index.reset": {"drop": False},
    "strings.extract": {"source": "Name", "target": "part", "separator": "/", "part": 0},
    "values.map": {"source": "A", "target": "A", "mapping": {}},
    "missing.fill": {"values": {"A": 0}},
    "rows.drop_duplicates": {"subset": ["Name"], "keep": "first"},
    "group.aggregate": {"by": ["group"], "aggregations": {"E": "mean"}},
    "frames.merge": {"how": "left", "on": ["Name"], "validate": "many_to_one"},
    "frames.concat": {"axis": 0, "ignore_index": True, "join": "outer"},
    "columns.explode": {"columns": ["values"], "ignore_index": True},
    "reshape.pivot": {"index": ["Name"], "columns": "kind", "values": "value"},
    "reshape.melt": {"id_vars": ["Name"], "value_vars": ["A", "B"]},
    "python.function": {"code": "def transform(df):\n    result = df.copy()\n    result['new_column'] = result['A'] + result['B']\n    return result\n"},
    "frame.validate": {"required_columns": ["Name"], "unique": []},
    "structures.layer_count": {
        **LAYER_COUNT_DEFAULT_PARAMETERS,
    },
    "structures.element_average_gcn": {
        "structure_column": "struc",
        "cutoff": 3.0,
        "cutoff_scale": 1.2,
        "skin": 0.0,
        "max_coordination": 12.0,
        "column_template": "average_{element}_GCN",
    },
    "charges.element_average_bader": {
        "structure_column": "struc",
        "population_column": "integrated_electron_populations",
        "source_column": "charge_source_used",
        "required_source": "acf",
        "valence_electrons": {
            "Al": 3.0,
            "C": 4.0,
            "Ca": 8.0,
            "Cu": 11.0,
            "Ga": 3.0,
            "H": 1.0,
            "K": 7.0,
            "Mg": 2.0,
            "N": 5.0,
            "Na": 1.0,
            "Ni": 10.0,
            "O": 6.0,
            "Zn": 12.0,
        },
        "column_template": "average_{element}_Bader_charge_e",
    },
    "magnetism.element_average": {
        "structure_column": "struc",
        "column_template": "average_{element}_magnetic_moment_muB",
    },
    "thermochemistry.adsorption_free_energy": {
        "energy_column": "E",
        "entropy_column": "S_vib",
        "output_column": "Free_G",
        "overwrite": False,
        "missing_entropy_policy": "nan",
    },
    "thermochemistry.gas_free_energy": {
        "energy_column": "E",
        "entropy_columns": ["S_trans", "S_rot", "S_vib"],
        "output_column": "Free_G",
        "overwrite": False,
        "missing_entropy_policy": "nan",
    },
    "energy.bulk_alloy_formation": {
        "energy_column": "E",
        "count_columns": {"Cu": "Cu", "Ni": "Ni", "Zn": "Zn", "Ga": "Ga"},
        "output_column": "formation_energy_per_atom_eV",
        "energy_basis": "electronic_E",
        "round_decimals": 3,
    },
    "energy.cluster_alloy_formation": {
        "host": "Cu",
        "modifier": "Zn",
        "energy_column": "E",
        "output_column": "cluster_alloy_formation_energy_eV",
        "energy_basis": "electronic_E",
        "round_decimals": 3,
    },
    "references.elemental_reservoirs": {
        "reference_names": {
            "Cu": "Cu-bulk-Cu32",
            "Ni": "Ni-bulk-spin-bulk-ISIF7-notcubic",
            "Zn": "Zn-bulk",
            "Ga": "Ga-bulk-nospin-fcc",
        },
        "energy_column": "E",
        "atom_count_column": "natoms",
        "energy_basis": "electronic_E",
    },
    "references.pure_cluster_candidates": {"hosts": ["Cu", "Ni"]},
    "references.elemental_energies": {
        "metals": ["Cu", "Ni", "Ga", "Zn"],
        "energy_column": "E",
        "name_column": "Name",
        "path_column": "Path",
        "atom_count_column": "natoms",
        "h2_name": "gasphases-H2",
        "h2o_name": "gasphases-H2O",
        "element_rules": {
            "Cu": {"operation": "divide_smallest_bulk", "element": "Cu", "divisor": 4},
            "Ni": {"operation": "divide_smallest_bulk", "element": "Ni", "divisor": 4},
            "Ga": {"operation": "divide_smallest_bulk", "element": "Ga", "divisor": 4},
            "Zn": {"operation": "divide_smallest_bulk", "element": "Zn", "divisor": 4},
            "H": {"operation": "divide_named", "name": "gasphases-H2", "divisor": 2},
            "O": {"operation": "subtract_named", "minuend": "gasphases-H2O", "subtrahend": "gasphases-H2"},
        },
    },
    "energy.bulk_alloy_free_energy": {
        "quantity_column": "Free_G",
        "count_columns": {"Cu": "Cu", "Ni": "Ni", "Zn": "Zn", "Ga": "Ga"},
        "output_column": "formation_free_energy_per_atom_eV",
    },
    "energy.reference_alloy_free_energy": {
        "quantity_column": "Free_G",
        "reference_name_column": "surface_reference_name",
        "count_columns": {"Cu": "Cu", "Ni": "Ni", "Zn": "Zn", "Ga": "Ga"},
        "modifier_columns": ["Zn", "Ga"],
        "output_column": "alloying_free_energy_eV_per_modifier",
    },
    "references.surface_names": {
        "name_column": "Name",
    },
    "references.oxide_reservoirs": {
        "reference_definitions": {
            "Zn": {"name": "ZnO-bulk", "modifier_atoms": 1, "oxygen_atoms": 1},
            "Ga": {
                "name": "Ga2O3-bulk-mp-886",
                "modifier_atoms": 2,
                "oxygen_atoms": 3,
            },
        },
        "energy_column": "E",
        "oxygen_column": "O",
        "energy_basis": "electronic_E",
    },
    "energy.surface_alloying_symbolic": {
        "name_column": "Name",
        "energy_column": "E",
        "reference_name_column": "surface_reference_name",
        "oxygen_symbol": "mu_O",
        "output_column": "surface_alloying_energy_symbolic_eV",
    },
    "expressions.evaluate_symbol": {
        "input_column": "Free_G",
        "symbol": "T",
        "value": 0.0,
        "output_column": "Free_G_T0",
        "round_decimals": 3,
    },
    "adsorption.natoms": {
        "adsorbate_column": "ads",
        "adsorbate_elements": ["C", "H", "O"],
        "adsorbate_natoms": DEFAULT_ADSORBATE_NATOMS,
        "reference_id_column": "surface_ref_row_id",
        "row_id_column": "workspace_row_id",
        "output_column": "adsN",
        "multiplicity_column": "nAds",
    },
}

MULTI_INPUT_COUNTS = {
    "frames.merge": (2, 2),
    "frames.concat": (2, None),
    "energy.bulk_alloy_formation": (2, 2),
    "energy.cluster_alloy_formation": (3, 3),
    "energy.surface_alloying_symbolic": (3, 3),
    "references.elemental_energies": (1, None),
    "energy.bulk_alloy_free_energy": (2, 2),
    "energy.reference_alloy_free_energy": (2, 3),
}

RECIPE_OPERATION_LABELS = {
    "references.elemental_energies": "Create elemental energy table",
    "references.elemental_reservoirs": "Select elemental bulk references",
    "references.pure_cluster_candidates": "Select pure cluster references",
    "references.surface_names": "Assign clean surface references from Name",
    "energy.bulk_alloy_formation": "Bulk alloy formation per atom",
    "energy.cluster_alloy_formation": "Cluster alloy formation",
    "references.oxide_reservoirs": "Select ZnO and Ga2O3 reservoirs",
    "energy.surface_alloying_symbolic": "Oxide-buffered surface alloying energy",
    "expressions.evaluate_symbol": "Evaluate a symbolic column",
}

COLUMN_EXPLANATIONS = {
    "Path": "Canonical calculation-directory path. This is the only filesystem path used by OnePiece.",
    "Name": "Stable calculation name assigned by the OnePiece crawl and DataFrame creation workflow.",
    "struc": "Materialized ASE Atoms object read for this calculation.",
    "E": "Total electronic energy reported by the calculation, normally in eV.",
    "G": "Gibbs/free energy including the correction scheme recorded by its producing operation.",
    "Free_G": (
        "Symbolic E - T*S free energy. Gas rows use translational, rotational, "
        "and vibrational entropy; adsorption rows use vibrational entropy only."
    ),
    "Formula": "Chemical formula derived from the materialized ASE structure.",
    "natoms": "Number of atoms in the materialized ASE structure.",
    "layer_count": (
        "Number of slab layers read from a matching cell-size label such as 3x3x4, "
        "with KneeLocator/KMeans used for inconsistent or unlabeled rows."
    ),
}


class DataFrameWorkbench:
    """A pandas-oriented workbench: select nodes, edit transformations on edges."""

    def __init__(
        self,
        root: tk.Tk,
        initial_path: str | Path | None = None,
        *,
        enable_column_pie_charts: bool | None = None,
    ) -> None:
        self.root = root
        apply_tk_application_identity(self.root)
        apply_tk_window_icon(self.root)
        self.root.geometry("1440x900")
        self.nodes: dict[str, DataFrameNode] = {}
        self.edges: dict[str, TransformationEdge] = {}
        self.frames: dict[str, pd.DataFrame] = {}
        self.summaries: dict[str, OperationSummary] = {}
        self.selected_node: str | None = None
        self.selected_edge: str | None = None
        self.project_path: Path | None = None
        self._counter = 0
        self._drag_source: str | None = None
        self._drag_line: int | None = None
        self._node_drag_start: tuple[float, float] | None = None
        self._node_drag_positions: dict[str, tuple[float, float]] = {}
        self._canvas_zoom = 1.0
        self.canvas_zoom_text = tk.StringVar(value="100%")
        self._trusted_python_edges: set[str] = set()
        self._table_frame: pd.DataFrame | None = None
        self._table_sort_position: int | None = None
        self._table_sort_ascending = True
        self._table_rendered_frame: pd.DataFrame | None = None
        self._active_cell: tuple[int, int] | None = None
        self._cell_overlay: tk.Label | None = None
        self._cell_tooltip: tk.Toplevel | None = None
        self._find_text = ""
        self._find_matches: list[tuple[int, int]] = []
        self._find_cursor = -1
        self._column_widths: dict[str, dict[str, int]] = {}
        self._fit_headers_on_next_render = False
        if enable_column_pie_charts is None:
            enable_column_pie_charts = os.environ.get(
                "ONEPIECE_DISABLE_COLUMN_PIE_CHARTS", ""
            ).strip().casefold() not in {"1", "true", "yes", "on"}
        self.column_pie_charts_enabled = tk.BooleanVar(
            value=bool(enable_column_pie_charts)
        )
        self._table_context_menu: tk.Menu | None = None
        self._column_chart_windows: list[tk.Toplevel] = []
        self._last_pie_chart_controls: dict[str, Any] | None = None
        self._xy_chart_windows: list[tk.Toplevel] = []
        self._last_xy_chart_controls: dict[str, Any] | None = None
        self._phase_diagram_windows: list[tk.Toplevel] = []
        self._last_phase_diagram_controls: dict[str, Any] | None = None
        self._last_fixed_temperature_controls: dict[str, Any] | None = None
        self._reaction_profile_windows: list[tk.Toplevel] = []
        self._last_reaction_profile_controls: dict[str, Any] | None = None
        self._adsorbate_comparison_windows: list[tk.Toplevel] = []
        self._last_adsorbate_comparison_controls: dict[str, Any] | None = None
        self._run_executor: ThreadPoolExecutor | None = None
        self._run_future: Future[Any] | None = None
        self._run_events: queue.Queue[tuple[Any, ...]] = queue.Queue()
        self._progress_window: tk.Toplevel | None = None
        self._progress_bar: ttk.Progressbar | None = None
        self._progress_heading: ttk.Label | None = None
        self._progress_close_button: ttk.Button | None = None
        self._progress_rows: ttk.Frame | None = None
        self._progress_row_widgets: dict[str, tuple[ttk.Frame, tk.StringVar]] = {}
        self._run_edge_fractions: dict[str, float] = {}
        self._run_completed_edges = 0
        self._run_edge_total = 0
        self._run_replace_summaries = True
        self._run_completion_label = "Run all"
        self._run_completion_callback: Any | None = None
        self._crawl_executor: ThreadPoolExecutor | None = None
        self._crawl_future: Future[pd.DataFrame] | None = None
        self._crawl_path: Path | None = None
        self.status = tk.StringVar(value="Open a DataFrame to begin")
        self.progress_text = tk.StringVar(value="Ready")
        self.progress_value = tk.DoubleVar(value=0.0)
        self._graph_gallery_images: dict[str, Any] = {}
        self._graph_gallery_cards: dict[str, ttk.Frame] = {}
        self._build()
        if initial_path:
            initial = Path(initial_path)
            if initial.name.endswith(".onepiece-workbench.json"):
                self.open_project_path(initial)
            else:
                self.open_data(initial)

    def _build(self) -> None:
        menu = tk.Menu(self.root)
        file_menu = tk.Menu(menu, tearoff=False)
        file_menu.add_command(label="Open DataFrame…", command=self.choose_data)
        file_menu.add_command(
            label="Crawl directory…", command=self.choose_crawl_directory
        )
        file_menu.add_command(label="Open project…", command=self.open_project)
        file_menu.add_separator()
        file_menu.add_command(label="Save project", command=self.save_project)
        file_menu.add_command(label="Save project as…", command=lambda: self.save_project(True))
        file_menu.add_command(label="Export selected DataFrame…", command=self.export_selected)
        file_menu.add_command(label="Export visible table…", command=self.export_visible_table)
        menu.add_cascade(label="File", menu=file_menu)
        self.file_menu = file_menu
        edit_menu = tk.Menu(menu, tearoff=False)
        edit_menu.add_command(label="Copy cell", command=self.copy_selected_cell, accelerator="⌘C")
        edit_menu.add_command(label="Copy selected rows", command=self.copy_selected_rows)
        edit_menu.add_command(label="Copy visible table", command=self.copy_visible_table)
        edit_menu.add_separator()
        edit_menu.add_command(label="Select all visible rows", command=self.select_all_rows, accelerator="⌘A")
        edit_menu.add_command(label="Find…", command=self.find_in_table, accelerator="⌘F")
        edit_menu.add_command(label="Find next", command=self.find_next, accelerator="⌘G")
        edit_menu.add_separator()
        edit_menu.add_command(label="Reset table sorting", command=self.reset_table_sort)
        menu.add_cascade(label="Edit", menu=edit_menu)
        view_menu = tk.Menu(menu, tearoff=False)
        view_menu.add_command(
            label="Pie chart…",
            state="normal" if self.column_pie_charts_enabled.get() else "disabled",
            command=self.open_pie_chart,
        )
        view_menu.add_command(label="X vs Y plot…", command=self.open_xy_plot)
        view_menu.add_command(
            label="Adsorbate reaction profile…",
            command=self.open_reaction_profile,
        )
        view_menu.add_command(
            label="Adsorbate across surfaces…",
            command=self.open_adsorbate_comparison,
        )
        view_menu.add_command(
            label="H2/H2O vs temperature phase diagram…",
            command=self.open_phase_diagram,
        )
        view_menu.add_command(
            label="Fixed Temperature phase diagram…",
            command=self.open_fixed_temperature_phase_diagram,
        )
        view_menu.add_separator()
        view_menu.add_checkbutton(
            label="Enable column pie charts",
            variable=self.column_pie_charts_enabled,
            command=self._column_pie_chart_preference_changed,
        )
        self.view_menu = view_menu
        menu.add_cascade(label="View", menu=view_menu)
        self.root.configure(menu=menu)

        toolbar = ttk.Frame(self.root, padding=(8, 7))
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Open DataFrame", command=self.choose_data).pack(side="left")
        ttk.Button(toolbar, text="Open project", command=self.open_project).pack(side="left", padx=5)
        ttk.Button(toolbar, text="Transform DataFrame…", command=self.choose_operation).pack(side="left", padx=(18, 5))
        ttk.Button(toolbar, text="Visible columns…", command=self.choose_visible_columns).pack(
            side="left", padx=5
        )
        recipes = ttk.Menubutton(toolbar, text="Templates")
        recipe_menu = tk.Menu(recipes, tearoff=False)
        recipe_menu.add_command(
            label="Adsorption-energy column template",
            command=lambda: self.add_recipe_template("adsorption_energy"),
        )
        recipe_menu.add_command(
            label="Alloy-formation column template",
            command=lambda: self.add_recipe_template("alloy_formation"),
        )
        recipe_menu.add_separator()
        recipe_menu.add_command(
            label="Slab layer-count column",
            command=lambda: self.add_transformation("structures.layer_count"),
        )
        recipe_menu.add_separator()
        recipe_menu.add_command(
            label="Select elemental bulk references",
            command=lambda: self.add_recipe_operation(
                "references.elemental_reservoirs"
            ),
        )
        recipe_menu.add_command(
            label="Select pure cluster references",
            command=lambda: self.add_recipe_operation(
                "references.pure_cluster_candidates"
            ),
        )
        recipe_menu.add_command(
            label="Assign clean surface references from Name",
            command=lambda: self.add_recipe_operation("references.surface_names"),
        )
        recipe_menu.add_command(
            label="Select ZnO and Ga2O3 reservoirs",
            command=lambda: self.add_recipe_operation("references.oxide_reservoirs"),
        )
        recipe_menu.add_command(
            label="Bulk alloy formation + references",
            command=lambda: self.add_recipe_operation(
                "energy.bulk_alloy_formation"
            ),
        )
        recipe_menu.add_command(
            label="Cluster alloy formation + references",
            command=lambda: self.add_recipe_operation(
                "energy.cluster_alloy_formation"
            ),
        )
        recipe_menu.add_command(
            label="Oxide-buffered surface alloying energy",
            command=lambda: self.add_recipe_operation(
                "energy.surface_alloying_symbolic"
            ),
        )
        recipe_menu.add_command(
            label="Evaluate symbolic column",
            command=lambda: self.add_recipe_operation(
                "expressions.evaluate_symbol"
            ),
        )
        recipes.configure(menu=recipe_menu)
        recipes.pack(side="left", padx=5)
        ttk.Button(toolbar, text="Preview", command=self.preview_selected_edge).pack(side="left")
        ttk.Button(toolbar, text="Apply transformation", command=self.apply_selected_edge).pack(side="left", padx=5)
        self.run_all_button = ttk.Button(toolbar, text="Run all", command=self.run_all)
        self.run_all_button.pack(side="left", padx=5)
        ttk.Button(toolbar, text="Save", command=self.save_project).pack(side="right")
        ttk.Button(toolbar, text="Export", command=self.export_selected).pack(
            side="right", padx=5
        )

        vertical = ttk.Panedwindow(self.root, orient="vertical")
        vertical.pack(fill="both", expand=True)
        upper = ttk.Panedwindow(vertical, orient="horizontal")
        vertical.add(upper, weight=3)
        lower = ttk.Frame(vertical)
        vertical.add(lower, weight=2)

        palette = ttk.Frame(upper, padding=8)
        upper.add(palette, weight=1)
        ttk.Label(palette, text="DataFrames", font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
        self.node_list = tk.Listbox(
            palette, exportselection=False, height=8, selectmode="extended"
        )
        self.node_list.pack(fill="x", pady=(5, 14))
        self.node_list.bind("<<ListboxSelect>>", self._list_select)
        ttk.Label(palette, text="Operations", font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
        self.operation_list = tk.Listbox(palette, exportselection=False)
        for kind, label in operation_catalog().items():
            self.operation_list.insert("end", f"{label}  ·  {kind}")
        self.operation_list.pack(fill="both", expand=True, pady=5)
        self.operation_list.bind("<Double-Button-1>", lambda _e: self.choose_operation())

        centre = ttk.Frame(upper)
        self.graph_panel = centre
        upper.add(centre, weight=5)
        self.workspace_tabs = ttk.Notebook(centre)
        self.workspace_tabs.pack(fill="both", expand=True)
        nodes_tab = ttk.Frame(self.workspace_tabs)
        graphs_tab = ttk.Frame(self.workspace_tabs)
        self.workspace_tabs.add(nodes_tab, text="Nodes")
        self.workspace_tabs.add(graphs_tab, text="Graphs")

        zoom_bar = ttk.Frame(nodes_tab, padding=(4, 2))
        zoom_bar.grid(row=0, column=0, columnspan=2, sticky="e")
        ttk.Button(zoom_bar, text="−", width=3, command=self.zoom_out).pack(side="left")
        ttk.Button(
            zoom_bar,
            textvariable=self.canvas_zoom_text,
            width=6,
            command=self.reset_canvas_zoom,
        ).pack(side="left", padx=3)
        ttk.Button(zoom_bar, text="+", width=3, command=self.zoom_in).pack(side="left")
        ttk.Button(
            zoom_bar, text="Fit", width=4, command=self.fit_canvas_to_nodes
        ).pack(side="left", padx=(4, 0))
        self.canvas = tk.Canvas(
            nodes_tab,
            bg="#f8fafc",
            scrollregion=(0, 0, CANVAS_W, CANVAS_H),
            highlightthickness=0,
        )
        xs = ttk.Scrollbar(nodes_tab, orient="horizontal", command=self.canvas.xview)
        ys = ttk.Scrollbar(nodes_tab, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=xs.set, yscrollcommand=ys.set)
        self.canvas.grid(row=1, column=0, sticky="nsew")
        ys.grid(row=1, column=1, sticky="ns")
        xs.grid(row=2, column=0, sticky="ew")
        nodes_tab.rowconfigure(1, weight=1)
        nodes_tab.columnconfigure(0, weight=1)
        self.canvas.bind("<ButtonPress-1>", self._canvas_click)
        self.canvas.bind("<B1-Motion>", self._canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._canvas_release)
        self.canvas.bind("<Double-Button-1>", self._canvas_double_click)
        self.canvas.bind("<MouseWheel>", self._canvas_scroll_vertical)
        self.canvas.bind("<Shift-MouseWheel>", self._canvas_scroll_horizontal)
        self.canvas.bind("<Button-4>", self._canvas_scroll_vertical)
        self.canvas.bind("<Button-5>", self._canvas_scroll_vertical)
        self.canvas.bind("<Shift-Button-4>", self._canvas_scroll_horizontal)
        self.canvas.bind("<Shift-Button-5>", self._canvas_scroll_horizontal)
        self.canvas.bind("<Control-MouseWheel>", self._canvas_zoom_wheel)
        self.canvas.bind("<Command-MouseWheel>", self._canvas_zoom_wheel)
        self.canvas.bind("<Control-Button-4>", self._canvas_zoom_wheel)
        self.canvas.bind("<Control-Button-5>", self._canvas_zoom_wheel)

        self.graph_gallery_canvas = tk.Canvas(
            graphs_tab,
            bg="#f8fafc",
            highlightthickness=0,
            yscrollincrement=32,
        )
        graph_scroll = ttk.Scrollbar(
            graphs_tab, orient="vertical", command=self.graph_gallery_canvas.yview
        )
        self.graph_gallery_canvas.configure(yscrollcommand=graph_scroll.set)
        self.graph_gallery_canvas.pack(side="left", fill="both", expand=True)
        graph_scroll.pack(side="right", fill="y")
        self.graph_gallery_content = ttk.Frame(
            self.graph_gallery_canvas, padding=(18, 14)
        )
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
        self._bind_graph_gallery_scrolling(self.graph_gallery_canvas)
        self._bind_graph_gallery_scrolling(self.graph_gallery_content)

        inspector = ttk.Frame(upper, padding=8)
        self.inspector_panel = inspector
        upper.add(inspector, weight=0)
        self.inspector_title = ttk.Label(inspector, text="Nothing selected", font=("TkDefaultFont", 12, "bold"))
        self.inspector_title.pack(anchor="w")
        self.inspector_help = ttk.Label(inspector, text="Select a DataFrame node or transformation edge.", wraplength=300, justify="left")
        self.inspector_help.pack(fill="x", pady=(4, 8))
        ttk.Label(inspector, text="Parameters (JSON)").pack(anchor="w")
        self.parameters = tk.Text(
            inspector,
            height=16,
            width=34,
            wrap="none",
            font=("Menlo", 11),
        )
        self.parameters.pack(fill="both", expand=True, pady=4)
        self.parameters.bind("<Button-3>", self._show_parameter_context_menu)
        self.parameters.bind("<Button-2>", self._show_parameter_context_menu)
        self.parameters.bind("<Control-Button-1>", self._show_parameter_context_menu)
        ttk.Button(inspector, text="Preview changes", command=self.preview_selected_edge).pack(fill="x")
        ttk.Button(inspector, text="Apply transformation", command=self.apply_selected_edge).pack(fill="x", pady=4)
        ttk.Button(
            inspector,
            text="Change input DataFrame(s)…",
            command=self.change_selected_edge_inputs,
        ).pack(fill="x", pady=4)
        ttk.Button(
            inspector,
            text="Delete transformation",
            command=self.delete_selected_edge,
        ).pack(fill="x", pady=4)
        ttk.Button(
            inspector,
            text="Recalculate until here",
            command=self.recalculate_until_here,
        ).pack(fill="x", pady=4)
        ttk.Button(
            inspector, text="Rename selected DataFrame", command=self.rename_selected
        ).pack(fill="x", pady=4)
        self.audit = tk.Text(
            inspector,
            height=8,
            width=34,
            state="disabled",
            wrap="word",
        )
        self.audit.pack(fill="x", pady=(8, 0))

        tabs = ttk.Notebook(lower)
        tabs.pack(fill="both", expand=True)
        table_tab = ttk.Frame(tabs)
        schema_tab = ttk.Frame(tabs)
        history_tab = ttk.Frame(tabs)
        tabs.add(table_tab, text="Table")
        tabs.add(schema_tab, text="Schema")
        tabs.add(history_tab, text="History")
        self.table = ttk.Treeview(table_tab, show="headings")
        ty = ttk.Scrollbar(table_tab, orient="vertical", command=self.table.yview)
        tx = ttk.Scrollbar(table_tab, orient="horizontal", command=self._scroll_table_x)
        self.table_xscrollbar = tx
        self.dtype_footer = tk.Canvas(
            table_tab,
            height=27,
            highlightthickness=1,
            highlightbackground="#cbd5e1",
            background="#f8fafc",
        )
        self.table.configure(
            yscrollcommand=ty.set, xscrollcommand=self._table_xscroll_changed
        )
        self.table.bind("<Button-3>", self._show_table_context_menu)
        self.table.bind("<Control-Button-1>", self._show_table_context_menu)
        self.table.bind("<Button-1>", self._select_table_cell, add=True)
        self.table.bind("<Double-Button-1>", self._table_cell_double_clicked)
        self.table.bind("<Motion>", self._show_cell_tooltip)
        self.table.bind("<Leave>", lambda _event: self._hide_cell_tooltip())
        self.table.bind("<Up>", lambda _event: self._move_active_cell(0, -1))
        self.table.bind("<Down>", lambda _event: self._move_active_cell(0, 1))
        self.table.bind("<Left>", lambda _event: self._move_active_cell(-1, 0))
        self.table.bind("<Right>", lambda _event: self._move_active_cell(1, 0))
        for sequence in ("<Command-c>", "<Control-c>"):
            self.table.bind(sequence, lambda _event: self.copy_selected_cell())
        for sequence in ("<Command-a>", "<Control-a>"):
            self.table.bind(sequence, lambda _event: self.select_all_rows())
        for sequence in ("<Command-f>", "<Control-f>"):
            self.root.bind(sequence, lambda _event: self.find_in_table())
        for sequence in ("<Command-g>", "<Control-g>"):
            self.root.bind(sequence, lambda _event: self.find_next())
        self.table.bind(
            "<ButtonRelease-1>",
            lambda _event: (self._remember_column_widths(), self._draw_dtype_footer()),
            add=True,
        )
        self.table.grid(row=0, column=0, sticky="nsew")
        ty.grid(row=0, column=1, sticky="ns")
        self.dtype_footer.grid(row=1, column=0, sticky="ew")
        tx.grid(row=2, column=0, sticky="ew")
        table_tab.rowconfigure(0, weight=1)
        table_tab.columnconfigure(0, weight=1)
        self.schema_text = tk.Text(schema_tab, state="disabled")
        self.schema_text.pack(fill="both", expand=True)
        self.history_text = tk.Text(history_tab, state="disabled")
        self.history_text.pack(fill="both", expand=True)
        self.status_line = ttk.Label(
            self.root,
            textvariable=self.status,
            anchor="w",
            padding=(8, 5),
            relief="sunken",
        )
        self.status_line.pack(side="bottom", fill="x")

    def choose_data(self) -> None:
        name = filedialog.askopenfilename(initialdir=str(Path.cwd()), filetypes=[("DataFrames", "*.csv *.tsv *.json *.parquet *.pq *.hdf *.h5"), ("All files", "*")])
        if name:
            self.open_data(Path(name))

    def choose_crawl_directory(self) -> None:
        """Choose a calculation root and crawl it with the Studio crawler."""
        name = filedialog.askdirectory(
            title="Choose calculation directory",
            initialdir=str(Path.cwd()),
            parent=self.root,
        )
        if name:
            self.crawl_directory(Path(name))

    def crawl_directory(self, path: Path) -> None:
        """Crawl *path* without blocking Tk's event loop."""
        if self._crawl_future is not None and not self._crawl_future.done():
            messagebox.showinfo(
                "Crawl already running",
                "Wait for the current directory crawl to finish.",
                parent=self.root,
            )
            return
        root = path.expanduser().resolve()
        if not root.is_dir():
            messagebox.showerror(
                "Could not crawl directory",
                f"Directory does not exist: {root}",
                parent=self.root,
            )
            return
        self._crawl_path = root
        self.status.set(f"Crawling {root}…")
        self.progress_text.set("Crawling calculation directory…")
        self.progress_value.set(0.0)
        self._crawl_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="onepiece-crawl"
        )
        self._crawl_future = self._crawl_executor.submit(crawl_ui_root_to_frame, root)
        self.root.after(100, self._poll_directory_crawl)

    def _poll_directory_crawl(self) -> None:
        future = self._crawl_future
        if future is None:
            return
        if not future.done():
            self.root.after(100, self._poll_directory_crawl)
            return
        path = self._crawl_path
        try:
            frame = future.result()
        except Exception as exc:
            self.status.set(f"Directory crawl failed: {exc}")
            self.progress_text.set("Crawl failed")
            messagebox.showerror("Could not crawl directory", str(exc), parent=self.root)
        else:
            if path is None:
                raise RuntimeError("Crawl finished without a source directory")
            self._add_source_frame(frame, name=path.name or str(path), source_path=path)
            self.status.set(
                f"Crawled {path}: {len(frame):,} rows × {len(frame.columns):,} columns"
            )
            self.progress_text.set(f"Crawl complete: {len(frame):,} calculations")
            self.progress_value.set(100.0)
        finally:
            if self._crawl_executor is not None:
                self._crawl_executor.shutdown(wait=False)
            self._crawl_executor = None
            self._crawl_future = None
            self._crawl_path = None

    def open_data(self, path: Path) -> None:
        try:
            frame = read_dataset_path(path)
            # Older materialized datasets may contain this redundant crawl
            # column. The calculation ``Path`` and materialized structures are
            # the authoritative data used by the workbench.
            frame = drop_redundant_calculation_path_columns(frame)
        except Exception as exc:
            messagebox.showerror("Could not open DataFrame", str(exc), parent=self.root)
            return
        self._add_source_frame(frame, name=path.name, source_path=path.resolve())
        self.status.set(f"Opened {path.name}: {len(frame):,} rows × {len(frame.columns):,} columns")

    def _add_source_frame(
        self, frame: pd.DataFrame, *, name: str, source_path: Path
    ) -> str:
        """Add a loaded or crawled frame as a new source node."""
        node_id = self._id("dataframe")
        node = DataFrameNode(
            node_id,
            name,
            80,
            100 + len(self.nodes) * 120,
            str(source_path),
            self._default_display_columns(frame),
        )
        self.nodes[node_id] = node
        self.frames[node_id] = frame
        self.select_node(node_id)
        self._refresh()
        return node_id

    def choose_operation(self) -> None:
        if not self.selected_node:
            messagebox.showinfo("Select a DataFrame", "Select the input DataFrame first.", parent=self.root)
            return
        if self._saved_graph_edge(self.selected_node) is not None:
            self.status.set("Saved graph nodes are views, not DataFrame inputs")
            return
        operation = None
        selection = self.operation_list.curselection()
        if selection:
            operation = list(operation_catalog())[int(selection[0])]
        if operation is None:
            dialog = tk.Toplevel(self.root)
            dialog.title("Transform DataFrame")
            dialog.geometry("520x540")
            ttk.Label(dialog, text="What should happen to this DataFrame?", font=("TkDefaultFont", 14, "bold"), padding=12).pack(anchor="w")
            listing = tk.Listbox(dialog, exportselection=False, font=("TkDefaultFont", 12))
            kinds = list(operation_catalog())
            for kind in kinds:
                listing.insert("end", operation_catalog()[kind])
            listing.pack(fill="both", expand=True, padx=12, pady=6)
            def add(_event: Any = None) -> None:
                choice = listing.curselection()
                if choice:
                    operation_kind = kinds[int(choice[0])]
                    sources = self._chosen_sources(operation_kind)
                    if sources == ():
                        return
                    dialog.destroy()
                    self.add_transformation(operation_kind, sources=sources)
            listing.bind("<Double-Button-1>", add)
            ttk.Button(dialog, text="Create transformation", command=add).pack(pady=12)
            dialog.transient(self.root)
            dialog.grab_set()
            return
        sources = self._chosen_sources(operation)
        if sources == ():
            return
        self.add_transformation(operation, sources=sources)

    def _chosen_sources(self, operation: str) -> tuple[str, ...] | None:
        """Use extended DataFrame-list selection for multi-input operations."""
        if operation not in MULTI_INPUT_COUNTS:
            return None
        selected = tuple(list(self.nodes)[int(index)] for index in self.node_list.curselection())
        minimum, maximum = MULTI_INPUT_COUNTS[operation]
        if len(selected) < minimum or (maximum is not None and len(selected) > maximum):
            if minimum == maximum:
                requirement = f"exactly {minimum} DataFrames"
            else:
                requirement = f"at least {minimum} DataFrames"
            messagebox.showinfo(
                "Choose input DataFrames",
                f"Select {requirement} in the left list (Shift/Cmd-click), then choose the operation.",
                parent=self.root,
            )
            return ()
        return selected

    def add_transformation(self, operation: str, *, parameters: dict[str, Any] | None = None, sources: tuple[str, ...] | None = None) -> str:
        sources = sources or ((self.selected_node,) if self.selected_node else ())
        if not sources:
            raise ValueError("Select an input DataFrame")
        source = self.nodes[sources[0]]
        edge_id = self._id("transform")
        target_id = self._id("dataframe")
        lane = 0
        x, y = source.x + 340, source.y
        occupied = {(round(n.x), round(n.y)) for n in self.nodes.values()}
        while (round(x), round(y)) in occupied:
            lane += 1
            y = source.y + lane * 130
        label = operation_catalog().get(operation) or RECIPE_OPERATION_LABELS[operation]
        self.nodes[target_id] = DataFrameNode(
            target_id,
            f"{label} result",
            x,
            y,
            display_columns=source.display_columns,
        )
        active_parameters = (
            dict(parameters)
            if parameters is not None
            else dict(DEFAULTS.get(operation, {}))
        )
        if operation in {
            "thermochemistry.adsorption_free_energy",
            "thermochemistry.gas_free_energy",
        }:
            output_column = str(active_parameters.get("output_column", "Free_G"))
            source_frame = self.frames.get(sources[0])
            if source_frame is not None and output_column in source_frame.columns:
                overwrite = messagebox.askyesno(
                    "Free_G already exists",
                    (
                        f"Column {output_column!r} already exists in "
                        f"{source.name!r}. Recalculate and overwrite it?"
                    ),
                    parent=self.root,
                )
                active_parameters["overwrite"] = bool(overwrite)
                if not overwrite:
                    self.nodes.pop(target_id, None)
                    self.status.set("Free-energy operation cancelled; existing Free_G kept")
                    self._refresh()
                    return ""
        if operation == "structures.layer_count" and parameters is None:
            columns = self.frames.get(sources[0], pd.DataFrame()).columns
            active_parameters["structure_column"] = next(
                (
                    column
                    for column in ("struc", "structure", "CONTCAR", "atoms", "Atoms")
                    if column in columns
                ),
                "struc",
            )
        self.edges[edge_id] = TransformationEdge(
            edge_id,
            tuple(sources),
            target_id,
            operation,
            active_parameters,
            label,
        )
        self.select_edge(edge_id)
        self.status.set("Transformation created — edit its parameters, preview, then apply")
        self._refresh()
        return edge_id

    def add_recipe_template(self, name: str) -> None:
        """Recipes are conveniences that expand to ordinary generic edges."""
        templates = {
            "adsorption_energy": {"expressions": {"adsorption_energy": "E_adsorbed - E_clean - n_adsorbate * @reference_energy"}, "variables": {"reference_energy": 0.0}},
            "alloy_formation": {"expressions": {"formation_energy": "E_total - n_A * @mu_A - n_B * @mu_B"}, "variables": {"mu_A": 0.0, "mu_B": 0.0}},
        }
        if name not in templates:
            raise KeyError(name)
        self.add_transformation("columns.calculate", parameters=templates[name])

    def add_recipe_operation(self, operation: str) -> None:
        """Create a scientific recipe edge without polluting generic operations."""
        sources = self._chosen_sources(operation)
        if sources == ():
            return
        self.add_transformation(operation, sources=sources)

    def preview_selected_edge(self) -> None:
        if not self.selected_edge:
            return
        try:
            edge = self._edge_from_editor()
            if not self._approve_python(edge):
                return
            inputs = [self.frames[node_id] for node_id in edge.source_nodes]
            frame, summary = self._execute_with_progress(edge, inputs, action="Previewing")
        except Exception as exc:
            self.status.set(f"Preview failed: {exc}")
            messagebox.showerror("Transformation preview failed", str(exc), parent=self.root)
            return
        target = self.nodes[edge.target_node]
        preview_columns = self._unique_columns(
            column
            for column in (*target.display_columns, *summary.added_columns)
            if column in frame.columns
        )
        preview_node = replace(target, display_columns=preview_columns)
        self._show_frame(self._visible_frame(preview_node, frame).head(100))
        self._show_audit(summary, preview=True)
        self.status.set(f"Preview: {len(frame):,} rows × {len(frame.columns):,} columns — not applied")
        self._finish_progress("Preview complete")

    def apply_selected_edge(self) -> None:
        if not self.selected_edge:
            return
        try:
            edge = self._edge_from_editor()
            if not self._approve_python(edge):
                return
            frame, summary = self._execute_with_progress(
                edge,
                [self.frames[n] for n in edge.source_nodes],
                action="Applying",
            )
        except Exception as exc:
            self.status.set(f"Transformation failed: {exc}")
            messagebox.showerror("Transformation failed", str(exc), parent=self.root)
            return
        self.edges[edge.id] = edge
        self.frames[edge.target_node] = frame
        self.summaries[edge.id] = summary
        target = self.nodes[edge.target_node]
        if edge.operation == "columns.select":
            display_columns = self._unique_columns(str(column) for column in frame.columns)
        else:
            display_columns = self._unique_columns(
                column
                for column in (*target.display_columns, *summary.added_columns)
                if column in frame.columns
            )
        self.nodes[target.id] = replace(target, display_columns=display_columns)
        self.select_node(edge.target_node)
        self.status.set(f"Applied {edge.label}: {summary.input_rows} → {summary.output_rows:,} rows")
        self._finish_progress("Transformation complete")
        self._refresh()

    def run_all(
        self,
        *,
        completion_callback: Any | None = None,
        graph_progress_callback: Any | None = None,
    ) -> None:
        produced_nodes = {edge.target_node for edge in self.edges.values()}
        roots = tuple(node_id for node_id in self.nodes if node_id not in produced_nodes)

        def transformations_finished(success: bool) -> None:
            if not success:
                if completion_callback is not None:
                    completion_callback(False)
                return
            self.render_all_saved_graphs(
                completion_callback=completion_callback,
                progress_callback=graph_progress_callback,
            )

        self._start_graph_run(
            dict(self.edges),
            roots,
            completion_label="Run all",
            replace_summaries=True,
            completion_callback=transformations_finished,
        )

    def _start_graph_run(
        self,
        edges: dict[str, TransformationEdge],
        roots: tuple[str, ...],
        *,
        completion_label: str,
        replace_summaries: bool,
        completion_callback: Any | None = None,
    ) -> None:
        if self._run_future is not None and not self._run_future.done():
            self.status.set("A recalculation is already in progress")
            return
        for edge in edges.values():
            if edge.operation == "view.saved_graph":
                self._graph_gallery_images.pop(edge.target_node, None)
        total_edges = len(edges)
        self._run_edge_total = total_edges
        self._run_replace_summaries = replace_summaries
        self._run_completion_label = completion_label
        self._run_completion_callback = completion_callback
        self.progress_value.set(0.0)
        self.progress_text.set(f"0/{total_edges} finished · loading source DataFrames")
        self._run_edge_fractions.clear()
        self._run_completed_edges = 0
        self.status.set(f"Preparing {completion_label}…")
        self.run_all_button.configure(state="disabled")
        self._open_run_progress(total_edges)
        self.root.update()
        while not self._run_events.empty():
            self._run_events.get_nowait()
        self.progress_text.set(f"0/{total_edges} finished · loading sources")
        self.status.set("Loading source DataFrames in background…")
        self.root.update_idletasks()
        self._run_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="onepiece-run-all-coordinator"
        )
        self._run_future = self._run_executor.submit(
            self._run_all_worker,
            edges,
            self.frames,
            roots,
            self._run_events,
        )
        self.root.after(25, self._poll_run_all)

    def _open_run_progress(self, total_edges: int) -> None:
        if self._progress_window is not None:
            try:
                self._progress_window.destroy()
            except tk.TclError:
                pass
        window = tk.Toplevel(self.root)
        window.title("Run All Progress")
        window.geometry("720x330")
        window.minsize(600, 260)
        window.transient(self.root)
        window.protocol("WM_DELETE_WINDOW", lambda: None)
        content = ttk.Frame(window, padding=18)
        content.pack(fill="both", expand=True)
        self._progress_heading = ttk.Label(
            content,
            text="Preparing transformations",
            font=("TkDefaultFont", 14, "bold"),
        )
        self._progress_heading.pack(anchor="w")
        ttk.Label(
            content,
            text=(
                f"This workspace contains {total_edges} transformation edges. "
                "Up to two independent transformations run together."
            ),
            foreground="#475569",
        ).pack(anchor="w", pady=(3, 12))
        self._progress_bar = ttk.Progressbar(
            content,
            variable=self.progress_value,
            maximum=100.0,
            mode="determinate",
        )
        self._progress_bar.pack(fill="x", pady=(0, 10), ipady=4)
        ttk.Label(
            content,
            textvariable=self.progress_text,
            anchor="w",
        ).pack(fill="x")
        ttk.Separator(content).pack(fill="x", pady=(12, 8))
        ttk.Label(
            content,
            text="Running transformations",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(anchor="w")
        self._progress_rows = ttk.Frame(content)
        self._progress_rows.pack(fill="both", expand=True, pady=(5, 0))
        self._progress_row_widgets.clear()
        self._progress_close_button = ttk.Button(
            content,
            text="Close",
            state="disabled",
            command=window.destroy,
        )
        self._progress_close_button.pack(anchor="e", pady=(12, 0))
        self._progress_window = window
        window.lift()
        window.focus_force()

    def _finish_run_progress(self, heading: str, *, failed: bool = False) -> None:
        if self._progress_window is None:
            return
        try:
            if self._progress_heading is not None:
                self._progress_heading.configure(text=heading)
            if self._progress_close_button is not None:
                self._progress_close_button.configure(state="normal")
            self._progress_window.protocol("WM_DELETE_WINDOW", self._progress_window.destroy)
            if not failed:
                self.progress_value.set(100.0)
            self._progress_window.lift()
        except tk.TclError:
            self._progress_window = None

    def _show_run_edge(self, edge_id: str, label: str, total: int) -> None:
        if self._progress_rows is None or edge_id in self._progress_row_widgets:
            return
        row = ttk.Frame(self._progress_rows)
        row.pack(fill="x", pady=2)
        text = tk.StringVar(value=f"{label} — 0/{total} rows")
        ttk.Label(row, textvariable=text, anchor="w").pack(
            side="left", fill="x", expand=True
        )
        ttk.Progressbar(
            row,
            variable=tk.DoubleVar(value=0.0),
            maximum=100.0,
            mode="indeterminate" if total == 0 else "determinate",
            length=150,
        ).pack(side="right", padx=(12, 0))
        self._progress_row_widgets[edge_id] = (row, text)

    def _update_run_edge(
        self, edge_id: str, label: str, processed: int, total: int
    ) -> None:
        widget = self._progress_row_widgets.get(edge_id)
        if widget is None:
            self._show_run_edge(edge_id, label, total)
            widget = self._progress_row_widgets.get(edge_id)
        if widget is None:
            return
        row, text = widget
        text.set(f"{label} — {processed}/{total} rows")
        children = row.winfo_children()
        if children and isinstance(children[-1], ttk.Progressbar):
            percentage = 100.0 if total == 0 else processed * 100.0 / total
            children[-1].configure(value=percentage)

    def _remove_run_edge(self, edge_id: str) -> None:
        widget = self._progress_row_widgets.pop(edge_id, None)
        if widget is not None:
            try:
                widget[0].destroy()
            except tk.TclError:
                pass
        self._run_edge_fractions.pop(edge_id, None)

    @staticmethod
    def _run_all_worker(
        edges: dict[str, TransformationEdge],
        frame_store: dict[str, pd.DataFrame],
        root_nodes: tuple[str, ...],
        events: queue.Queue[tuple[Any, ...]],
    ) -> tuple[dict[str, pd.DataFrame], dict[str, OperationSummary]]:
        frames: dict[str, pd.DataFrame] = {}
        total_roots = len(root_nodes)
        for position, node_id in enumerate(root_nodes, start=1):
            events.put(("source_loading", position, total_roots, node_id))
            try:
                frames[node_id] = drop_all_missing_columns(frame_store[node_id])
            except Exception as exc:
                raise ValueError(
                    f"Could not load source DataFrame {node_id!r}: {exc}"
                ) from exc
        events.put(("sources_loaded", total_roots))
        pending = dict(edges)
        summaries: dict[str, OperationSummary] = {}
        completed = 0
        total_edges = len(pending)
        started_at = time.monotonic()
        max_workers = max(1, min(2, total_edges, os.cpu_count() or 1))

        def execute_edge(
            edge: TransformationEdge, inputs: list[pd.DataFrame]
        ) -> tuple[pd.DataFrame, OperationSummary]:
            total_rows = len(inputs[0]) if inputs else 0
            events.put(("edge_started", edge.id, edge.label, total_rows))

            def progress(processed: int, total: int) -> None:
                events.put(
                    ("progress", edge.id, processed, total, edge.label, started_at)
                )

            return execute_operation(
                edge.operation,
                inputs,
                edge.parameters,
                progress_callback=progress,
            )

        try:
            from threadpoolctl import threadpool_limits

            thread_limit = threadpool_limits(limits=1)
        except ImportError:  # pragma: no cover - sklearn installs threadpoolctl
            thread_limit = nullcontext()

        running: dict[Future[Any], TransformationEdge] = {}
        with thread_limit, ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="onepiece-edge"
        ) as pool:
            while pending or running:
                for edge_id, edge in tuple(pending.items()):
                    if len(running) >= max_workers:
                        break
                    if not all(node_id in frames for node_id in edge.source_nodes):
                        continue
                    inputs = [frames[node_id] for node_id in edge.source_nodes]
                    running[pool.submit(execute_edge, edge, inputs)] = edge
                    del pending[edge_id]

                if not running:
                    raise ValueError("Graph has missing inputs or a cycle")

                finished, _ = wait(tuple(running), return_when=FIRST_COMPLETED)
                for future in finished:
                    edge = running.pop(future)
                    frame, summary = future.result()
                    frames[edge.target_node] = frame
                    summaries[edge.id] = summary
                    completed += 1
                    events.put(
                        (
                            "edge_done",
                            edge.id,
                            completed,
                            total_edges,
                            edge.label,
                            started_at,
                        )
                    )
        return frames, summaries

    def _poll_run_all(self) -> None:
        future = self._run_future
        if future is None:
            return
        while True:
            try:
                event = self._run_events.get_nowait()
            except queue.Empty:
                break
            if event[0] == "source_loading":
                _, position, total_roots, node_id = event
                self.progress_text.set(
                    f"Loading source DataFrame {position}/{total_roots}"
                )
                self.status.set(f"Loading source DataFrame {node_id}…")
                if self._progress_heading is not None:
                    self._progress_heading.configure(text="Loading source DataFrames")
            elif event[0] == "sources_loaded":
                self.progress_text.set(
                    f"0/{self._run_edge_total} finished · preparing transformations"
                )
            elif event[0] == "edge_started":
                _, edge_id, label, row_total = event
                self._run_edge_fractions[edge_id] = 0.0
                self._show_run_edge(edge_id, label, row_total)
            elif event[0] == "progress":
                _, edge_id, processed, row_total, label, started_at = event
                row_fraction = 1.0 if row_total == 0 else processed / row_total
                self._run_edge_fractions[edge_id] = row_fraction
                total_edges = self._run_edge_total
                overall = 100.0 if total_edges == 0 else (
                    self._run_completed_edges + sum(self._run_edge_fractions.values())
                ) * 100.0 / total_edges
                self.progress_value.set(overall)
                self.progress_text.set(
                    f"{self._run_completed_edges}/{total_edges} finished · "
                    f"{len(self._run_edge_fractions)} running"
                )
                self._update_run_edge(edge_id, label, processed, row_total)
                self.status.set(f"Running {label}…")
                if self._progress_heading is not None:
                    self._progress_heading.configure(
                        text=f"Running {len(self._run_edge_fractions)} transformations"
                    )
            elif event[0] == "edge_done":
                _, edge_id, completed, total_edges, label, started_at = event
                self._run_completed_edges = completed
                self._remove_run_edge(edge_id)
                self._show_graph_progress(
                    completed, total_edges, started_at=started_at
                )
                self.status.set(f"Finished {label}")
                if self._progress_heading is not None:
                    self._progress_heading.configure(
                        text=f"Completed {completed} of {total_edges} transformations"
                    )
        if not future.done():
            self.root.after(50, self._poll_run_all)
            return
        try:
            frames, summaries = future.result()
        except Exception as exc:
            self.status.set(f"{self._run_completion_label} failed: {exc}")
            self.progress_text.set(f"{self._run_completion_label} stopped")
            self._finish_run_progress(
                f"{self._run_completion_label} failed", failed=True
            )
            messagebox.showerror(
                f"{self._run_completion_label} failed", str(exc), parent=self.root
            )
            callback = self._run_completion_callback
            if callback is not None:
                callback(False)
        else:
            for node_id, frame in frames.items():
                self.frames[node_id] = frame
            if self._run_replace_summaries:
                self.summaries = summaries
            else:
                self.summaries.update(summaries)
            self._refresh()
            self.status.set(
                f"{self._run_completion_label}: ran {self._run_edge_total} transformations"
            )
            self._finish_progress(
                f"{self._run_edge_total}/{self._run_edge_total} transformations complete"
            )
            self._finish_run_progress(f"{self._run_completion_label} complete")
            callback = self._run_completion_callback
            if callback is not None:
                callback(True)
        finally:
            self.run_all_button.configure(state="normal")
            if self._run_executor is not None:
                self._run_executor.shutdown(wait=False)
            self._run_executor = None
            self._run_future = None
            self._run_completion_callback = None

    def _show_graph_progress(
        self,
        completed: int,
        total: int,
        *,
        started_at: float,
    ) -> None:
        percentage = 100.0 if total == 0 else completed * 100.0 / total
        text = f"{completed}/{total} finished"
        if 0 < completed < total:
            elapsed = max(time.monotonic() - started_at, 0.0)
            remaining_seconds = elapsed / completed * (total - completed)
            text += f" · about {self._format_duration(remaining_seconds)} left"
        self.progress_value.set(percentage)
        self.progress_text.set(text)
        self.root.update_idletasks()

    @staticmethod
    def _format_duration(seconds: float) -> str:
        total_seconds = max(int(round(seconds)), 0)
        minutes, seconds_part = divmod(total_seconds, 60)
        hours, minutes_part = divmod(minutes, 60)
        if hours:
            return f"{hours:d}:{minutes_part:02d}:{seconds_part:02d}"
        return f"{minutes_part:d}:{seconds_part:02d}"

    def _execute_with_progress(
        self,
        edge: TransformationEdge,
        inputs: list[pd.DataFrame],
        *,
        action: str,
        edge_progress: tuple[int, int] | None = None,
    ) -> tuple[pd.DataFrame, OperationSummary]:
        """Execute one edge while presenting truthful row-level progress."""
        last_percentage = -1

        def update(processed: int, total: int) -> None:
            nonlocal last_percentage
            percentage = 100 if total == 0 else int(processed * 100 / total)
            if processed not in (0, total) and percentage == last_percentage:
                return
            last_percentage = percentage
            prefix = ""
            if edge_progress is not None:
                completed, edge_total = edge_progress
                prefix = f"{completed}/{edge_total} finished · "
                overall = (
                    100.0
                    if edge_total == 0
                    else (completed + percentage / 100.0) * 100.0 / edge_total
                )
                self.progress_value.set(overall)
            else:
                self.progress_value.set(float(percentage))
            self.progress_text.set(
                f"{prefix}{edge.label} · {percentage}%"
            )
            self.status.set(f"{action} {edge.label}…")
            self.root.update_idletasks()

        return execute_operation(
            edge.operation,
            inputs,
            edge.parameters,
            progress_callback=update,
        )

    def _finish_progress(self, text: str) -> None:
        self.progress_value.set(100.0)
        self.progress_text.set(text)
        self.root.update_idletasks()

    def select_node(self, node_id: str) -> None:
        self.selected_node, self.selected_edge = node_id, None
        node = self.nodes[node_id]
        self.inspector_title.configure(text=node.name)
        saved_graph = self._saved_graph_edge(node_id)
        if saved_graph is not None:
            self.inspector_help.configure(
                text="Saved graph node\nClick the node to reopen its graph window."
            )
            self.parameters.delete("1.0", "end")
            self._redraw()
            self._open_saved_graph(saved_graph)
            return
        frame = self.frames.get(node_id)
        text = f"DataFrame node\n{len(frame):,} rows × {len(frame.columns):,} columns" if frame is not None else "Result not evaluated yet"
        self.inspector_help.configure(text=text)
        self.parameters.delete("1.0", "end")
        if frame is not None:
            self._fit_headers_on_next_render = True
            visible = self._visible_frame(node, frame)
            self._show_frame(visible)
            self._show_schema(visible)
        self._redraw()

    def select_edge(self, edge_id: str) -> None:
        self.selected_edge, self.selected_node = edge_id, None
        edge = self.edges[edge_id]
        self.inspector_title.configure(text=edge.label)
        columns = sorted(
            {
                str(column)
                for node_id in edge.source_nodes
                for column in self.frames.get(node_id, pd.DataFrame()).columns
            }
        )
        available = ", ".join(columns[:30]) + ("…" if len(columns) > 30 else "")
        self.inspector_help.configure(
            text=(
                f"Transformation edge · {edge.operation}\n"
                "Edit JSON, preview, then apply. Existing results remain unchanged "
                f"when preview fails.\n\nAvailable columns: {available or '(input not evaluated)'}"
            )
        )
        self.parameters.delete("1.0", "end")
        self.parameters.insert("1.0", json.dumps(edge.parameters, indent=2))
        if edge_id in self.summaries:
            self._show_audit(self.summaries[edge_id])
        self._redraw()

    def _edge_from_editor(self) -> TransformationEdge:
        assert self.selected_edge
        edge = self.edges[self.selected_edge]
        parameters = json.loads(self.parameters.get("1.0", "end").strip() or "{}")
        return replace(edge, parameters=parameters)

    def _show_parameter_context_menu(self, event: tk.Event[Any]) -> str:
        menu = tk.Menu(self.parameters, tearoff=False)
        menu.add_command(
            label="Cut", command=lambda: self.parameters.event_generate("<<Cut>>")
        )
        menu.add_command(
            label="Copy", command=lambda: self.parameters.event_generate("<<Copy>>")
        )
        menu.add_command(
            label="Paste", command=lambda: self.parameters.event_generate("<<Paste>>")
        )
        menu.add_command(
            label="Select All",
            command=lambda: (
                self.parameters.tag_add("sel", "1.0", "end-1c"),
                self.parameters.mark_set("insert", "1.0"),
            ),
        )
        menu.add_separator()

        autofill = tk.Menu(menu, tearoff=False)
        templates = self._parameter_autofill_templates()
        if templates:
            template_menu = tk.Menu(autofill, tearoff=False)
            for label, payload in templates:
                template_menu.add_command(
                    label=label,
                    command=lambda value=payload: self._replace_parameter_editor(value),
                )
            autofill.add_cascade(label="Operation template", menu=template_menu)

        columns = self._selected_edge_input_columns()
        if columns:
            quick_columns = tk.Menu(autofill, tearoff=False)
            preferred = (
                "Name",
                "Path",
                "struc",
                "E",
                "G",
                "Formula",
                "natoms",
                "Cu",
                "Ni",
                "Zn",
                "Ga",
                "O",
            )
            ordered = [column for column in preferred if column in columns]
            ordered.extend(column for column in columns if column not in ordered)
            for column in ordered[:16]:
                quick_columns.add_command(
                    label=column,
                    command=lambda value=column: self._insert_parameter_text(
                        json.dumps(value)
                    ),
                )
            autofill.add_cascade(label="Insert input column", menu=quick_columns)
            autofill.add_command(
                label="Choose input column…",
                command=self._choose_parameter_column,
            )

        symbols = tk.Menu(autofill, tearoff=False)
        for symbol in ("T", "mu_O"):
            symbols.add_command(
                label=symbol,
                command=lambda value=symbol: self._insert_parameter_text(
                    json.dumps(value)
                ),
            )
        autofill.add_cascade(label="Insert scientific symbol", menu=symbols)
        menu.add_cascade(label="Autofill", menu=autofill)
        self._parameter_context_menu = menu
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()
        return "break"

    def _selected_edge_input_columns(self) -> list[str]:
        if not self.selected_edge:
            return []
        edge = self.edges[self.selected_edge]
        return sorted(
            {
                str(column)
                for node_id in edge.source_nodes
                for column in self.frames.get(node_id, pd.DataFrame()).columns
            },
            key=str.casefold,
        )

    def _parameter_autofill_templates(self) -> list[tuple[str, dict[str, Any]]]:
        if not self.selected_edge:
            return []
        edge = self.edges[self.selected_edge]
        columns = self._selected_edge_input_columns()
        templates: list[tuple[str, dict[str, Any]]] = []
        if edge.operation in DEFAULTS:
            templates.append(("Recommended defaults", dict(DEFAULTS[edge.operation])))
        if edge.operation == "rows.filter":
            if "E" in columns:
                templates.append(("Rows with an energy", {"expression": "E.notna()"}))
            if "Path" in columns:
                templates.extend(
                    [
                        (
                            "Surface calculations",
                            {
                                "expression": (
                                    "Path.str.contains('/slabs/', case=False, regex=False) "
                                    "or Path.str.contains('/symmetricslab/', "
                                    "case=False, regex=False)"
                                )
                            },
                        ),
                        (
                            "Cluster calculations",
                            {
                                "expression": (
                                    "Path.str.contains('/cluster/', "
                                    "case=False, regex=False)"
                                )
                            },
                        ),
                    ]
                )
        elif edge.operation == "columns.calculate":
            numeric = self._selected_edge_numeric_columns()
            if len(numeric) >= 2:
                first, second = numeric[:2]
                templates.extend(
                    [
                        (
                            f"Add {first} + {second}",
                            {
                                "expressions": {
                                    "new_column": f"`{first}` + `{second}`"
                                }
                            },
                        ),
                        (
                            f"Subtract {second} from {first}",
                            {
                                "expressions": {
                                    "new_column": f"`{first}` - `{second}`"
                                }
                            },
                        ),
                    ]
                )
        elif edge.operation == "expressions.evaluate_symbol":
            templates.extend(
                [
                    (
                        "Evaluate Free_G at T = 0 K",
                        {
                            "input_column": "Free_G",
                            "symbol": "T",
                            "value": 0.0,
                            "output_column": "Free_G_T0",
                            "round_decimals": 3,
                        },
                    ),
                    (
                        "Evaluate T at 298.15 K",
                        {
                            "input_column": "G_symbolic",
                            "symbol": "T",
                            "value": 298.15,
                            "output_column": "G_298_15_K_eV",
                            "round_decimals": 3,
                        },
                    ),
                ]
            )
        return templates

    def _selected_edge_numeric_columns(self) -> list[str]:
        if not self.selected_edge:
            return []
        edge = self.edges[self.selected_edge]
        preferred = ("E", "G", "natoms", "Cu", "Ni", "Zn", "Ga", "O")
        numeric: list[str] = []
        for node_id in edge.source_nodes:
            frame = self.frames.get(node_id)
            if frame is None:
                continue
            numeric.extend(
                str(column)
                for column in frame.select_dtypes(include="number").columns
                if str(column) not in numeric
            )
        return [column for column in preferred if column in numeric] + [
            column for column in numeric if column not in preferred
        ]

    def _replace_parameter_editor(self, parameters: dict[str, Any]) -> None:
        self.parameters.delete("1.0", "end")
        self.parameters.insert("1.0", json.dumps(parameters, indent=2))
        self.status.set("Autofilled transformation parameters — preview before applying")

    def _insert_parameter_text(self, text: str) -> None:
        try:
            if self.parameters.tag_ranges("sel"):
                self.parameters.delete("sel.first", "sel.last")
            self.parameters.insert("insert", text)
        except tk.TclError:
            return
        self.parameters.focus_set()

    def _choose_parameter_column(self) -> None:
        columns = self._selected_edge_input_columns()
        if not columns:
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("Autofill input column")
        dialog.geometry("420x520")
        dialog.transient(self.root)
        ttk.Label(
            dialog,
            text="Insert a column name at the text cursor:",
            padding=10,
        ).pack(anchor="w")
        listing = tk.Listbox(dialog, exportselection=False)
        for column in columns:
            listing.insert("end", column)
        listing.pack(fill="both", expand=True, padx=10)

        def insert(_event: Any = None) -> None:
            selection = listing.curselection()
            if not selection:
                return
            self._insert_parameter_text(json.dumps(columns[int(selection[0])]))
            dialog.destroy()

        listing.bind("<Double-Button-1>", insert)
        ttk.Button(dialog, text="Insert column", command=insert).pack(
            anchor="e", padx=10, pady=10
        )
        listing.focus_set()

    def change_selected_edge_inputs(self) -> None:
        """Let the user reconnect an existing edge without recreating its result."""
        if not self.selected_edge:
            messagebox.showinfo(
                "Select a transformation",
                "Select the transformation edge whose input should change.",
                parent=self.root,
            )
            return
        edge = self.edges[self.selected_edge]
        dialog = tk.Toplevel(self.root)
        dialog.title("Change input DataFrame(s)")
        dialog.geometry("500x480")
        ttk.Label(
            dialog,
            text="Choose the input DataFrame(s) for this transformation.",
            padding=12,
        ).pack(anchor="w")
        multi = edge.operation in MULTI_INPUT_COUNTS
        listing = tk.Listbox(
            dialog,
            exportselection=False,
            selectmode="extended" if multi else "browse",
        )
        node_ids = list(self.nodes)
        for position, node_id in enumerate(node_ids):
            listing.insert("end", self.nodes[node_id].name)
            if node_id in edge.source_nodes:
                listing.selection_set(position)
        listing.pack(fill="both", expand=True, padx=12, pady=6)

        def update_inputs() -> None:
            selected = tuple(node_ids[int(index)] for index in listing.curselection())
            minimum, maximum = MULTI_INPUT_COUNTS.get(edge.operation, (1, 1))
            if len(selected) < minimum or (maximum is not None and len(selected) > maximum):
                messagebox.showinfo(
                    "Choose valid inputs",
                    "Choose the number of input DataFrames required by this operation.",
                    parent=dialog,
                )
                return
            if edge.target_node in selected or any(
                self._node_reaches(edge.target_node, source_id, ignore_edge=edge.id)
                for source_id in selected
            ):
                messagebox.showerror(
                    "Cyclic workflow",
                    "That input would make the DataFrame workflow cyclic.",
                    parent=dialog,
                )
                return
            self.edges[edge.id] = replace(edge, source_nodes=selected)
            self.summaries.pop(edge.id, None)
            dialog.destroy()
            self.select_edge(edge.id)
            self.status.set("Transformation inputs updated — preview or apply to refresh the result")
            self._refresh()

        controls = ttk.Frame(dialog, padding=12)
        controls.pack(fill="x")
        ttk.Button(controls, text="Cancel", command=dialog.destroy).pack(side="right")
        ttk.Button(controls, text="Update inputs", command=update_inputs).pack(
            side="right", padx=6
        )
        self._edge_input_dialog = dialog
        self._edge_input_list = listing
        dialog.transient(self.root)
        dialog.grab_set()

    def _node_reaches(
        self, start: str, destination: str, *, ignore_edge: str | None = None
    ) -> bool:
        """Return whether directed graph traversal reaches ``destination``."""
        pending = [start]
        visited: set[str] = set()
        while pending:
            node_id = pending.pop()
            if node_id == destination:
                return True
            if node_id in visited:
                continue
            visited.add(node_id)
            pending.extend(
                edge.target_node
                for edge in self.edges.values()
                if edge.id != ignore_edge and node_id in edge.source_nodes
            )
        return False

    def delete_selected_edge(self) -> None:
        """Delete an edge and its now-unused generated result node."""
        if not self.selected_edge:
            messagebox.showinfo(
                "Select a transformation",
                "Select the transformation edge to delete.",
                parent=self.root,
            )
            return
        edge = self.edges[self.selected_edge]
        outgoing = [
            candidate.id
            for candidate in self.edges.values()
            if candidate.id != edge.id and edge.target_node in candidate.source_nodes
        ]
        if outgoing:
            messagebox.showerror(
                "Result is still in use",
                "Reconnect or delete transformations that use this result before deleting it.",
                parent=self.root,
            )
            return
        if not messagebox.askyesno(
            "Delete transformation?",
            "Delete this transformation and its generated result DataFrame node?",
            parent=self.root,
        ):
            return
        self.edges.pop(edge.id)
        self.summaries.pop(edge.id, None)
        self.nodes.pop(edge.target_node, None)
        self.frames.pop(edge.target_node, None)
        self.selected_edge = None
        fallback = edge.source_nodes[0] if edge.source_nodes else None
        if fallback in self.nodes:
            self.select_node(fallback)
        else:
            self.selected_node = None
            self.inspector_title.configure(text="Nothing selected")
            self.parameters.delete("1.0", "end")
        self.status.set("Transformation and unused result DataFrame deleted")
        self._refresh()

    def _approve_python(self, edge: TransformationEdge) -> bool:
        if edge.operation != "python.function" or edge.id in self._trusted_python_edges:
            return True
        approved = messagebox.askyesno(
            "Run trusted Python code?",
            "This transformation executes Python from the project with your user permissions. "
            "Review the code and continue only when you trust it.",
            parent=self.root,
        )
        if approved:
            self._trusted_python_edges.add(edge.id)
        return approved

    def _canvas_click(self, event: tk.Event[Any]) -> None:
        display_x = self.canvas.canvasx(event.x)
        display_y = self.canvas.canvasy(event.y)
        x = display_x / self._canvas_zoom
        y = display_y / self._canvas_zoom
        items = self.canvas.find_overlapping(
            display_x, display_y, display_x, display_y
        )
        tags = self.canvas.gettags(items[-1]) if items else ()
        node = next((tag[5:] for tag in tags if tag.startswith("node:")), None)
        edge = next((tag[5:] for tag in tags if tag.startswith("edge:")), None)
        if node:
            self.select_node(node)
            data_node = self.nodes[node]
            if (
                x >= data_node.x + NODE_W - 20
                and self._saved_graph_edge(node) is None
            ):
                self._drag_source = node
                self._drag_line = self.canvas.create_line(
                    (data_node.x + NODE_W) * self._canvas_zoom,
                    (data_node.y + NODE_H / 2) * self._canvas_zoom,
                    display_x,
                    display_y,
                    arrow="last",
                    dash=(4, 3),
                    fill="#2563eb",
                    width=2,
                    tags=("drag-preview",),
                )
            else:
                moving = self._downstream_nodes(node)
                self._node_drag_start = (x, y)
                self._node_drag_positions = {
                    node_id: (self.nodes[node_id].x, self.nodes[node_id].y)
                    for node_id in moving
                }
                self.canvas.configure(cursor="fleur")
        elif edge:
            self.select_edge(edge)

    @staticmethod
    def _wheel_steps(event: tk.Event[Any]) -> int:
        """Normalize macOS, Windows, and X11 wheel events to canvas units."""
        try:
            button = int(getattr(event, "num", 0) or 0)
        except (TypeError, ValueError):
            button = 0
        if button == 4:
            return -1
        if button == 5:
            return 1
        try:
            delta = int(float(getattr(event, "delta", 0) or 0))
        except (TypeError, ValueError):
            delta = 0
        if delta == 0:
            return 0
        if abs(delta) >= 120:
            return -(delta // 120)
        return -1 if delta > 0 else 1

    def _canvas_scroll_vertical(self, event: tk.Event[Any]) -> str:
        steps = self._wheel_steps(event)
        if steps:
            self.canvas.yview_scroll(steps, "units")
        return "break"

    def _canvas_scroll_horizontal(self, event: tk.Event[Any]) -> str:
        steps = self._wheel_steps(event)
        if steps:
            self.canvas.xview_scroll(steps, "units")
        return "break"

    def _canvas_zoom_wheel(self, event: tk.Event[Any]) -> str:
        steps = self._wheel_steps(event)
        if steps < 0:
            self._set_canvas_zoom(self._canvas_zoom * 1.1, event.x, event.y)
        elif steps > 0:
            self._set_canvas_zoom(self._canvas_zoom / 1.1, event.x, event.y)
        return "break"

    def zoom_in(self) -> None:
        self._set_canvas_zoom(self._canvas_zoom * 1.2)

    def zoom_out(self) -> None:
        self._set_canvas_zoom(self._canvas_zoom / 1.2)

    def reset_canvas_zoom(self) -> None:
        self._set_canvas_zoom(1.0)

    def fit_canvas_to_nodes(self) -> None:
        """Zoom and scroll until the complete node-canvas region is visible."""
        self.canvas.update_idletasks()
        left, top, right, bottom = self._graph_canvas_region()
        logical_width = max(right - left, 1.0)
        logical_height = max(bottom - top, 1.0)
        available_width = max(self.canvas.winfo_width() - 12, 1)
        available_height = max(self.canvas.winfo_height() - 12, 1)
        zoom = min(
            available_width / logical_width,
            available_height / logical_height,
            MAX_CANVAS_ZOOM,
        )
        self._set_canvas_zoom(max(MIN_CANVAS_ZOOM, zoom))
        self.canvas.xview_moveto(0.0)
        self.canvas.yview_moveto(0.0)
        self.status.set(f"Fitted complete node canvas at {self._canvas_zoom * 100:.0f}%")

    def _set_canvas_zoom(
        self,
        zoom: float,
        screen_x: float | None = None,
        screen_y: float | None = None,
    ) -> None:
        """Zoom the graph while keeping the point under the cursor stationary."""
        zoom = max(MIN_CANVAS_ZOOM, min(MAX_CANVAS_ZOOM, float(zoom)))
        if abs(zoom - self._canvas_zoom) < 1e-9:
            return
        self.canvas.update_idletasks()
        if screen_x is None:
            screen_x = max(self.canvas.winfo_width(), 1) / 2
        if screen_y is None:
            screen_y = max(self.canvas.winfo_height(), 1) / 2
        logical_x = self.canvas.canvasx(screen_x) / self._canvas_zoom
        logical_y = self.canvas.canvasy(screen_y) / self._canvas_zoom
        self._canvas_zoom = zoom
        self.canvas_zoom_text.set(f"{zoom * 100:.0f}%")
        self._redraw()
        left, top, right, bottom = self._graph_canvas_region()
        region_width = (right - left) * zoom
        region_height = (bottom - top) * zoom
        self.canvas.xview_moveto(
            max(
                0.0,
                min(
                    1.0,
                    (logical_x * zoom - screen_x - left * zoom) / region_width,
                ),
            )
        )
        self.canvas.yview_moveto(
            max(
                0.0,
                min(
                    1.0,
                    (logical_y * zoom - screen_y - top * zoom) / region_height,
                ),
            )
        )
        self.status.set(f"Node canvas zoom: {zoom * 100:.0f}%")

    def _graph_canvas_region(self) -> tuple[float, float, float, float]:
        """Return a padded scroll region containing positive and negative nodes."""
        if not self.nodes:
            return 0.0, 0.0, float(CANVAS_W), float(CANVAS_H)
        padding = 240.0
        left = min(0.0, min(node.x for node in self.nodes.values()) - padding)
        top = min(0.0, min(node.y for node in self.nodes.values()) - padding)
        right = max(
            float(CANVAS_W),
            max(node.x + NODE_W for node in self.nodes.values()) + padding,
        )
        bottom = max(
            float(CANVAS_H),
            max(node.y + NODE_H for node in self.nodes.values()) + padding,
        )
        right = max(right, left + CANVAS_W)
        bottom = max(bottom, top + CANVAS_H)
        return left, top, right, bottom

    def _canvas_drag(self, event: tk.Event[Any]) -> None:
        if self._node_drag_start and self._node_drag_positions:
            x = self.canvas.canvasx(event.x) / self._canvas_zoom
            y = self.canvas.canvasy(event.y) / self._canvas_zoom
            dx = x - self._node_drag_start[0]
            dy = y - self._node_drag_start[1]
            for node_id, (start_x, start_y) in self._node_drag_positions.items():
                self.nodes[node_id] = replace(
                    self.nodes[node_id],
                    x=start_x + dx,
                    y=start_y + dy,
                )
            self._redraw()
            return
        if self._drag_source and self._drag_line:
            source = self.nodes[self._drag_source]
            self.canvas.coords(
                self._drag_line,
                (source.x + NODE_W) * self._canvas_zoom,
                (source.y + NODE_H / 2) * self._canvas_zoom,
                self.canvas.canvasx(event.x),
                self.canvas.canvasy(event.y),
            )

    def _canvas_release(self, _event: tk.Event[Any]) -> None:
        if self._node_drag_start:
            moved = len(self._node_drag_positions)
            self._node_drag_start = None
            self._node_drag_positions = {}
            self.canvas.configure(cursor="")
            self._redraw()
            self.status.set(f"Moved selected node and {max(0, moved - 1)} downstream node(s)")
            return
        if not self._drag_source:
            return
        source = self._drag_source
        self._drag_source = None
        if self._drag_line:
            self.canvas.delete(self._drag_line)
        self._drag_line = None
        self.select_node(source)
        self.choose_operation()

    def _downstream_nodes(self, node_id: str) -> set[str]:
        """Return a node and every result node transitively produced from it."""
        downstream = {node_id}
        frontier = [node_id]
        while frontier:
            source = frontier.pop()
            for edge in self.edges.values():
                if source not in edge.source_nodes or edge.target_node in downstream:
                    continue
                downstream.add(edge.target_node)
                frontier.append(edge.target_node)
        return downstream

    def _canvas_double_click(self, event: tk.Event[Any]) -> None:
        self._canvas_click(event)
        if self.selected_node and self._saved_graph_edge(self.selected_node) is None:
            self.choose_operation()

    def _list_select(self, _event: Any = None) -> None:
        selected = self.node_list.curselection()
        if len(selected) == 1:
            node_id = list(self.nodes)[int(selected[0])]
            self.select_node(node_id)
            self._center_graph_on_node(node_id)

    def _center_graph_on_node(self, node_id: str) -> None:
        """Center an existing node, including nodes at negative coordinates."""
        if node_id not in self.nodes:
            return
        self.canvas.update_idletasks()
        node = self.nodes[node_id]
        zoom = self._canvas_zoom
        width = max(self.canvas.winfo_width(), 1)
        height = max(self.canvas.winfo_height(), 1)
        left, top, right, bottom = self._graph_canvas_region()
        region_width = (right - left) * zoom
        region_height = (bottom - top) * zoom
        centre_x = (node.x + NODE_W / 2) * zoom
        centre_y = (node.y + NODE_H / 2) * zoom
        self.canvas.xview_moveto(
            max(0.0, min(1.0, (centre_x - width / 2 - left * zoom) / region_width))
        )
        self.canvas.yview_moveto(
            max(0.0, min(1.0, (centre_y - height / 2 - top * zoom) / region_height))
        )

    def _refresh(self) -> None:
        self.node_list.delete(0, "end")
        for node in self.nodes.values():
            shape = self._frame_shape(node.id)
            if self._saved_graph_edge(node.id) is not None:
                suffix = "  (saved graph)"
            else:
                suffix = (
                    f"  ({shape[0]:,} × {shape[1]:,})"
                    if shape is not None
                    else "  (not run)"
                )
            self.node_list.insert("end", node.name + suffix)
        self._redraw()
        self._refresh_graph_gallery()
        self._show_history()

    def _refresh_graph_gallery(self) -> None:
        """Rebuild the scrollable collection of saved graph nodes."""
        for child in self.graph_gallery_content.winfo_children():
            child.destroy()
        self._graph_gallery_cards.clear()
        saved = [
            (node, edge)
            for node in self.nodes.values()
            if (edge := self._saved_graph_edge(node.id)) is not None
        ]
        if not saved:
            ttk.Label(
                self.graph_gallery_content,
                text="Saved graphs will appear here.",
                foreground="#64748b",
                padding=24,
            ).pack(anchor="center")
            self._bind_graph_gallery_scrolling(self.graph_gallery_content)
            return
        for node, edge in saved:
            card = ttk.Frame(self.graph_gallery_content, padding=12, relief="ridge")
            card.pack(fill="x", expand=True, pady=(0, 14))
            self._graph_gallery_cards[node.id] = card
            ttk.Label(card, text=node.name, font=("TkDefaultFont", 12, "bold")).pack(
                anchor="w"
            )
            ttk.Label(
                card,
                text=str(edge.parameters.get("graph_type", "saved graph")).replace("_", " "),
                foreground="#64748b",
            ).pack(anchor="w", pady=(1, 8))
            image = self._graph_gallery_images.get(node.id)
            if image is None:
                placeholder = tk.Canvas(
                    card,
                    height=240,
                    bg="white",
                    highlightbackground="#cbd5e1",
                    highlightthickness=1,
                )
                placeholder.pack(fill="x", expand=True)
                placeholder.create_text(
                    12,
                    12,
                    anchor="nw",
                    text="Not calculated\n\nClick to calculate everything upstream until this graph.",
                    fill="#64748b",
                    font=("TkDefaultFont", 11),
                )
                placeholder.bind(
                    "<Button-1>", lambda _event, graph=node.id: self._calculate_gallery_graph(graph)
                )
                ttk.Button(
                    card,
                    text="Calculate and show graph",
                    command=lambda graph=node.id: self._calculate_gallery_graph(graph),
                ).pack(anchor="e", pady=(8, 0))
            else:
                label = ttk.Label(card, image=image, cursor="hand2")
                label.pack(anchor="center")
                label.bind(
                    "<Button-1>", lambda _event, saved_edge=edge: self._open_saved_graph(saved_edge)
                )
                ttk.Button(
                    card,
                    text="Open full graph",
                    command=lambda saved_edge=edge: self._open_saved_graph(saved_edge),
                ).pack(anchor="e", pady=(8, 0))
        self._bind_graph_gallery_scrolling(self.graph_gallery_content)

    def _bind_graph_gallery_scrolling(self, widget: tk.Misc) -> None:
        """Route wheel events over any gallery descendant to its outer canvas."""
        widget.bind("<MouseWheel>", self._scroll_graph_gallery)
        widget.bind("<Button-4>", self._scroll_graph_gallery)
        widget.bind("<Button-5>", self._scroll_graph_gallery)
        for child in widget.winfo_children():
            self._bind_graph_gallery_scrolling(child)

    def _scroll_graph_gallery(self, event: tk.Event[Any]) -> str:
        steps = self._wheel_steps(event)
        if steps:
            self.graph_gallery_canvas.yview_scroll(steps, "units")
        return "break"

    def _upstream_edges_for_node(self, node_id: str) -> dict[str, TransformationEdge]:
        selected: set[str] = set()
        frontier = [node_id]
        while frontier:
            target = frontier.pop()
            for edge in self.edges.values():
                if edge.target_node != target or edge.id in selected:
                    continue
                selected.add(edge.id)
                frontier.extend(edge.source_nodes)
        return {
            edge_id: edge for edge_id, edge in self.edges.items() if edge_id in selected
        }

    def _calculate_gallery_graph(self, node_id: str) -> None:
        """Evaluate one saved graph's dependency closure, then render its card."""
        edge = self._saved_graph_edge(node_id)
        if edge is None:
            return
        edges = self._upstream_edges_for_node(node_id)
        produced = {item.target_node for item in edges.values()}
        roots = tuple(
            dict.fromkeys(
                source
                for item in edges.values()
                for source in item.source_nodes
                if source not in produced
            )
        )
        self.status.set(f"Calculating graph: {self.nodes[node_id].name}")
        self._start_graph_run(
            edges,
            roots,
            completion_label=f"Calculate graph · {self.nodes[node_id].name}",
            replace_summaries=False,
            completion_callback=lambda success: (
                self._render_gallery_graph(node_id) if success else None
            ),
        )

    def render_all_saved_graphs(
        self,
        *,
        completion_callback: Any | None = None,
        progress_callback: Any | None = None,
    ) -> None:
        """Render every evaluated saved graph without blocking the Tk event loop."""
        graph_ids = [
            node.id
            for node in self.nodes.values()
            if self._saved_graph_edge(node.id) is not None and node.id in self.frames
        ]
        total = len(graph_ids)

        def render_next(position: int) -> None:
            if position >= total:
                self._refresh_graph_gallery()
                self.status.set(f"Run all: rendered {total} saved graphs")
                self.progress_text.set(f"Rendered {total}/{total} saved graphs")
                if self._progress_heading is not None:
                    self._progress_heading.configure(
                        text="Run all and graph rendering complete"
                    )
                if completion_callback is not None:
                    completion_callback(True)
                return
            node_id = graph_ids[position]
            name = self.nodes[node_id].name
            self.status.set(f"Rendering graph {position + 1}/{total}: {name}")
            self.progress_text.set(
                f"Rendering saved graph {position + 1}/{total}"
            )
            if self._progress_heading is not None:
                self._progress_heading.configure(
                    text=f"Rendering graph {position + 1} of {total}"
                )
            if progress_callback is not None:
                progress_callback(position + 1, total, name)
            self._render_gallery_graph(node_id, refresh_gallery=False)
            self.root.after(1, lambda: render_next(position + 1))

        if total == 0:
            if completion_callback is not None:
                completion_callback(True)
            return
        render_next(0)

    def _render_gallery_graph(
        self, node_id: str, *, refresh_gallery: bool = True
    ) -> None:
        """Render a saved graph once and retain a compact gallery preview."""
        edge = self._saved_graph_edge(node_id)
        if edge is None:
            return
        window = self._open_saved_graph(edge)
        if window is None:
            return
        window.withdraw()
        graph_type = str(edge.parameters.get("graph_type", ""))
        controls = {
            "pie": self._last_pie_chart_controls,
            "xy": self._last_xy_chart_controls,
            "phase_temperature": self._last_phase_diagram_controls,
            "phase_fixed_temperature": self._last_fixed_temperature_controls,
            "reaction_profile": self._last_reaction_profile_controls,
            "adsorbate_comparison": self._last_adsorbate_comparison_controls,
        }.get(graph_type)
        try:
            if not controls:
                raise ValueError("Graph did not expose a renderable figure")
            figure = controls.get("figure")
            if figure is None and controls.get("axis") is not None:
                figure = controls["axis"].figure
            if figure is None:
                raise ValueError("Graph did not expose a renderable figure")
            stream = io.BytesIO()
            figure.savefig(stream, format="png", dpi=80, bbox_inches="tight")
            stream.seek(0)
            from PIL import Image, ImageTk

            preview = Image.open(stream)
            preview.thumbnail((900, 520))
            self._graph_gallery_images[node_id] = ImageTk.PhotoImage(
                preview.copy(), master=self.root
            )
            self.status.set(f"Calculated graph: {self.nodes[node_id].name}")
        except Exception as exc:
            self.status.set(f"Could not render graph preview: {exc}")
            messagebox.showerror("Could not render graph preview", str(exc), parent=self.root)
        finally:
            window.destroy()
            if refresh_gallery:
                self._refresh_graph_gallery()

    def _redraw(self) -> None:
        self.canvas.delete("all")
        zoom = self._canvas_zoom
        left, top, right, bottom = self._graph_canvas_region()
        self.canvas.configure(
            scrollregion=(left * zoom, top * zoom, right * zoom, bottom * zoom)
        )
        node_w, node_h = NODE_W * zoom, NODE_H * zoom
        node_font = ("TkDefaultFont", max(7, round(10 * zoom)), "bold")
        detail_font = ("TkDefaultFont", max(7, round(9 * zoom)))
        for edge in self.edges.values():
            target = self.nodes[edge.target_node]
            color = (
                "#7c3aed"
                if edge.operation == "view.saved_graph"
                else "#16a34a"
                if edge.id in self.summaries
                else "#94a3b8"
            )
            width = 4 if edge.id == self.selected_edge else 2
            for source_id in edge.source_nodes:
                source = self.nodes[source_id]
                start_x = (source.x + NODE_W) * zoom
                start_y = (source.y + NODE_H / 2) * zoom
                end_x = target.x * zoom
                end_y = (target.y + NODE_H / 2) * zoom
                if source_id == edge.source_nodes[0]:
                    coordinates = (start_x, start_y, end_x, end_y)
                else:
                    route_x = (
                        (target.x - 30) * zoom
                        if target.x >= source.x
                        else (target.x + NODE_W + 30) * zoom
                    )
                    coordinates = (
                        start_x,
                        start_y,
                        route_x,
                        start_y,
                        route_x,
                        end_y,
                        end_x,
                        end_y,
                    )
                self.canvas.create_line(
                    *coordinates,
                    arrow="last",
                    width=max(1, width * zoom),
                    fill=color,
                    tags=("edge", f"edge:{edge.id}"),
                )
            source = self.nodes[edge.source_nodes[0]]
            mx, my = (source.x + NODE_W + target.x) / 2, (source.y + target.y + NODE_H) / 2
            self.canvas.create_rectangle((mx - 80) * zoom, (my - 17) * zoom, (mx + 80) * zoom, (my + 17) * zoom, fill="white", outline=color, tags=("edge", f"edge:{edge.id}"))
            self.canvas.create_text(mx * zoom, my * zoom, text=edge.label, width=150 * zoom, font=detail_font, tags=("edge", f"edge:{edge.id}"))
        for node in self.nodes.values():
            selected = node.id == self.selected_node
            saved_graph = self._saved_graph_edge(node.id) is not None
            fill = "#f5f3ff" if saved_graph else "#eff6ff" if selected else "white"
            outline = (
                "#6d28d9"
                if saved_graph
                else "#2563eb"
                if selected
                else "#16a34a"
                if node.id in self.frames
                else "#94a3b8"
            )
            tags = ("node", f"node:{node.id}")
            self.canvas.create_rectangle(node.x * zoom, node.y * zoom, node.x * zoom + node_w, node.y * zoom + node_h, fill=fill, outline=outline, width=max(1, (4 if selected else 2) * zoom), tags=tags)
            self.canvas.create_text((node.x + 10) * zoom, (node.y + 17) * zoom, anchor="w", text=node.name, width=(NODE_W - 38) * zoom, font=node_font, tags=tags)
            shape = self._frame_shape(node.id)
            if saved_graph:
                summary = "Saved graph · click to open"
            else:
                summary = (
                    f"{shape[0]:,} rows × {shape[1]:,} columns"
                    if shape is not None
                    else "Not evaluated"
                )
            self.canvas.create_text((node.x + 10) * zoom, (node.y + 51) * zoom, anchor="w", text=summary, fill="#475569", font=detail_font, tags=tags)
            if not saved_graph:
                self.canvas.create_oval((node.x + NODE_W - 10) * zoom, (node.y + NODE_H / 2 - 6) * zoom, (node.x + NODE_W + 2) * zoom, (node.y + NODE_H / 2 + 6) * zoom, fill="#2563eb", outline="white", tags=tags)

    def _frame_shape(self, node_id: str) -> tuple[int, int] | None:
        if isinstance(self.frames, LazySnapshotFrames):
            return self.frames.shape_for(node_id)
        frame = self.frames.get(node_id)
        return frame.shape if frame is not None else None

    def _show_frame(self, frame: pd.DataFrame) -> None:
        if frame.columns.duplicated().any():
            frame = frame.loc[:, ~frame.columns.duplicated(keep="last")]
        self._table_frame = frame.copy(deep=False)
        self._table_sort_position = None
        self._table_sort_ascending = True
        self._active_cell = None
        self._render_table_frame(frame)

    def _render_table_frame(self, frame: pd.DataFrame) -> None:
        fit_headers = self._fit_headers_on_next_render
        self._hide_cell_overlay()
        self._active_cell = None
        self.table.delete(*self.table.get_children())
        self._table_rendered_frame = frame.head(500).reset_index(drop=True)
        columns = [str(c) for c in frame.columns]
        self.table.configure(columns=columns)
        for position, column in enumerate(columns):
            marker = ""
            if position == self._table_sort_position:
                marker = " ▲" if self._table_sort_ascending else " ▼"
            self.table.heading(
                column,
                text=column + marker,
                command=lambda selected=position: self._sort_table_by_column(selected),
            )
            saved_width = self._column_widths.get(self.selected_node or "", {}).get(column)
            heading_font_name = ttk.Style(self.root).lookup("Treeview.Heading", "font")
            try:
                heading_font = tkfont.nametofont(
                    heading_font_name or "TkDefaultFont", root=self.root
                )
            except tk.TclError:
                heading_font = tkfont.Font(
                    root=self.root, font=heading_font_name or "TkDefaultFont"
                )
            header_width = heading_font.measure(column + marker) + 28
            self.table.column(
                column,
                width=(
                    header_width
                    if fit_headers
                    else max(int(saved_width or 0), header_width)
                ),
                stretch=False,
            )
        for row_position, values in enumerate(
            self._table_rendered_frame.itertuples(index=False, name=None)
        ):
            self.table.insert(
                "", "end", iid=f"row:{row_position}", values=[str(value)[:200] for value in values]
            )
        if fit_headers and self.selected_node:
            self._column_widths[self.selected_node] = {
                column: int(self.table.column(column, "width")) for column in columns
            }
        self._fit_headers_on_next_render = False
        self._draw_dtype_footer()

    def _table_xscroll_changed(self, first: str, last: str) -> None:
        """Keep the dtype footer aligned with the Treeview columns."""
        self.table_xscrollbar.set(first, last)
        self.dtype_footer.xview_moveto(float(first))

    def _scroll_table_x(self, *args: str) -> None:
        """Scroll the data rows and dtype footer as one visual table."""
        self.table.xview(*args)
        self.dtype_footer.xview(*args)

    def _draw_dtype_footer(self) -> None:
        """Draw a non-data final row containing each pandas column dtype."""
        footer = self.dtype_footer
        footer.delete("all")
        frame = self._table_rendered_frame
        if frame is None:
            footer.configure(scrollregion=(0, 0, 1, 27))
            return
        x = 0
        font = tkfont.nametofont("TkDefaultFont", root=self.root)
        for position, column in enumerate(frame.columns):
            name = str(column)
            width = int(self.table.column(name, "width"))
            footer.create_rectangle(
                x,
                0,
                x + width,
                27,
                fill="#f8fafc",
                outline="#cbd5e1",
            )
            footer.create_text(
                x + 6,
                13,
                text=str(frame.dtypes.iloc[position]),
                anchor="w",
                fill="#475569",
                font=font,
            )
            x += width
        footer.configure(scrollregion=(0, 0, max(x, 1), 27))
        try:
            footer.xview_moveto(self.table.xview()[0])
        except tk.TclError:
            pass

    def _sort_table_by_column(self, position: int) -> None:
        """Sort the visible table without mutating its backing DataFrame node."""
        if self._table_frame is None or not 0 <= position < len(self._table_frame.columns):
            return
        ascending = (
            not self._table_sort_ascending
            if self._table_sort_position == position
            else True
        )
        values = self._table_frame.iloc[:, position].reset_index(drop=True)
        numeric = pd.to_numeric(values, errors="coerce")
        non_missing = values.notna()
        if numeric.loc[non_missing].notna().all():
            sort_key = numeric
        else:
            sort_key = values.map(
                lambda value: "" if pd.isna(value) else str(value).casefold()
            )
        order = sort_key.sort_values(
            ascending=ascending,
            na_position="last",
            kind="mergesort",
        ).index
        self._table_sort_position = position
        self._table_sort_ascending = ascending
        self._render_table_frame(self._table_frame.iloc[order])
        direction = "ascending" if ascending else "descending"
        self.status.set(
            f"Table view sorted by {self._table_frame.columns[position]} ({direction}); "
            "DataFrame unchanged"
        )

    def _show_table_context_menu(self, event: tk.Event[Any]) -> str | None:
        region = self.table.identify_region(event.x, event.y)
        token = self.table.identify_column(event.x)
        try:
            position = int(token.removeprefix("#")) - 1
        except ValueError:
            return None
        if self._table_frame is None or not 0 <= position < len(self._table_frame.columns):
            return None
        if region == "cell":
            self._select_table_cell(event)
            menu = tk.Menu(self.table, tearoff=False)
            menu.add_command(label="Copy cell", command=self.copy_selected_cell)
            menu.add_command(label="Copy row", command=self.copy_selected_rows)
            menu.add_command(label="Copy row as Python dictionary", command=self.copy_row_as_dict)
            menu.add_command(label="Copy column", command=lambda: self.copy_column(position))
            menu.add_command(label="Copy visible table", command=self.copy_visible_table)
            menu.add_separator()
            menu.add_command(label="Keep only this value", command=self.filter_by_selected_value)
            menu.add_command(
                label="Exclude this value",
                command=lambda: self.filter_by_selected_value(exclude=True),
            )
            menu.add_separator()
            menu.add_command(
                label="Reveal calculation folder",
                command=lambda: self.reveal_calculation_folder(self._active_cell[0])
                if self._active_cell is not None
                else None,
            )
            menu.add_command(
                label="Explain this column",
                command=lambda: self.explain_column(position),
            )
            menu.add_command(
                label="Go to producing edge",
                command=lambda: self.go_to_producing_edge(position),
            )
            menu.add_command(
                label="Recalculate until here",
                command=self.recalculate_until_here,
            )
            self._popup_table_menu(menu, event)
            return "break"
        if region != "heading":
            return None
        chart_position = position
        if self.selected_node in self.frames:
            clicked_name = str(self._table_frame.columns[position])
            chart_position = next(
                (
                    index
                    for index, column in enumerate(self.frames[self.selected_node].columns)
                    if str(column) == clicked_name
                ),
                position,
            )
        menu = tk.Menu(self.table, tearoff=False)
        menu.add_command(
            label="Sort ascending",
            command=lambda: self._sort_table_by_column_direction(position, True),
        )
        menu.add_command(
            label="Sort descending",
            command=lambda: self._sort_table_by_column_direction(position, False),
        )
        menu.add_command(label="Reset sorting", command=self.reset_table_sort)
        menu.add_command(label="Fit column widths", command=self.auto_fit_columns)
        menu.add_separator()
        menu.add_command(
            label="Visualize value counts…",
            state="normal" if self.column_pie_charts_enabled.get() else "disabled",
            command=lambda: self.open_pie_chart(
                initial_node_id=self.selected_node,
                initial_column_position=chart_position,
            ),
        )
        menu.add_command(
            label="Copy column name",
            command=lambda: self._copy_column_name(position),
        )
        menu.add_command(label="Copy column values", command=lambda: self.copy_column(position))
        menu.add_separator()
        menu.add_command(
            label="Explain this column",
            command=lambda: self.explain_column(position),
        )
        menu.add_command(
            label="Go to producing edge",
            command=lambda: self.go_to_producing_edge(position),
        )
        menu.add_command(
            label="Recalculate until here",
            command=self.recalculate_until_here,
        )
        self._table_context_menu = menu
        self._popup_table_menu(menu, event)
        return "break"

    @staticmethod
    def _popup_table_menu(menu: tk.Menu, event: tk.Event[Any]) -> None:
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def _sort_table_by_column_direction(self, position: int, ascending: bool) -> None:
        self._table_sort_position = position
        self._table_sort_ascending = not bool(ascending)
        self._sort_table_by_column(position)

    def _copy_column_name(self, position: int) -> None:
        if self._table_frame is None or not 0 <= position < len(self._table_frame.columns):
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(str(self._table_frame.columns[position]))
        self.status.set(f"Copied column name: {self._table_frame.columns[position]}")

    def reveal_calculation_folder(self, row: int) -> None:
        frame = self._table_rendered_frame
        if frame is None or not 0 <= row < len(frame):
            return
        matches = [index for index, name in enumerate(frame.columns) if str(name) == "Path"]
        if len(matches) != 1:
            message = (
                "This row does not expose exactly one canonical Path column. "
                "OnePiece never falls back to or infers another filesystem path."
            )
            self.status.set(f"Cannot reveal calculation folder: {message}")
            messagebox.showerror("Cannot reveal calculation folder", message, parent=self.root)
            return
        value = frame.iloc[row, matches[0]]
        if pd.isna(value) or not str(value).strip():
            message = "The selected row has no canonical Path value."
            self.status.set(f"Cannot reveal calculation folder: {message}")
            messagebox.showerror("Cannot reveal calculation folder", message, parent=self.root)
            return
        path = Path(str(value)).expanduser()
        if not path.is_dir():
            message = f"Calculation folder does not exist:\n{path}"
            self.status.set(f"Calculation folder missing: {path}")
            messagebox.showerror("Calculation folder missing", message, parent=self.root)
            return
        if sys.platform == "darwin":
            command = ["open", str(path)]
        elif sys.platform.startswith("win"):
            command = ["explorer", str(path)]
        else:
            command = ["xdg-open", str(path)]
        try:
            subprocess.Popen(  # nosec B603
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            messagebox.showerror(
                "Cannot reveal calculation folder", str(exc), parent=self.root
            )
            self.status.set(f"Cannot reveal calculation folder: {exc}")
            return
        self.status.set(f"Revealed calculation folder: {path}")

    def _producing_edge_for_column(
        self,
        node_id: str,
        column: str,
        visited: set[tuple[str, str]] | None = None,
    ) -> TransformationEdge | None:
        visited = visited or set()
        marker = (node_id, column)
        if marker in visited:
            return None
        visited.add(marker)
        incoming = [edge for edge in self.edges.values() if edge.target_node == node_id]
        for edge in incoming:
            summary = self.summaries.get(edge.id)
            if summary is not None:
                if column in summary.added_columns:
                    return edge
                row_or_layout_only = edge.operation in {
                    "rows.filter",
                    "rows.sort",
                    "rows.drop_duplicates",
                    "columns.select",
                    "index.set",
                    "index.reset",
                    "frame.validate",
                }
                if column in summary.modified_columns and not row_or_layout_only:
                    return edge
            for source_id in edge.source_nodes:
                source = self.frames.get(source_id)
                if source is not None and column in map(str, source.columns):
                    producing = self._producing_edge_for_column(
                        source_id, column, visited
                    )
                    if producing is not None:
                        return producing
        return None

    def explain_column(self, position: int) -> None:
        frame = self._table_rendered_frame
        if frame is None or not 0 <= position < len(frame.columns):
            return
        column = str(frame.columns[position])
        values = frame.iloc[:, position]
        edge = (
            self._producing_edge_for_column(self.selected_node, column)
            if self.selected_node
            else None
        )
        origin = (
            f"Produced or last modified by {edge.label!r} ({edge.operation})."
            if edge is not None
            else "Source or inherited column; no producing transformation is recorded."
        )
        examples = [repr(value)[:160] for value in values.dropna().head(3)]
        explanation = "\n".join(
            [
                column,
                "=" * len(column),
                COLUMN_EXPLANATIONS.get(
                    column,
                    "No canonical scientific definition is registered for this column.",
                ),
                "",
                f"Data type: {values.dtype}",
                f"Rows shown: {len(values):,}",
                f"Missing values: {int(values.isna().sum()):,}",
                f"Origin: {origin}",
                *(
                    [f"Parameters: {json.dumps(edge.parameters, default=str, sort_keys=True)}"]
                    if edge is not None
                    else []
                ),
                f"Examples: {', '.join(examples) if examples else '(none)'}",
            ]
        )
        window = tk.Toplevel(self.root)
        window.title(f"Column explanation — {column}")
        window.geometry("700x430")
        window.transient(self.root)
        text = tk.Text(window, wrap="word", padx=14, pady=14)
        text.insert("1.0", explanation)
        text.configure(state="disabled")
        text.pack(fill="both", expand=True)
        ttk.Button(window, text="Close", command=window.destroy).pack(
            anchor="e", padx=12, pady=10
        )
        window.lift()
        window.focus_force()
        self._last_column_explanation = explanation
        self.status.set(f"Explained column {column}")

    def go_to_producing_edge(self, position: int) -> None:
        frame = self._table_rendered_frame
        if frame is None or not 0 <= position < len(frame.columns) or not self.selected_node:
            return
        column = str(frame.columns[position])
        edge = self._producing_edge_for_column(self.selected_node, column)
        if edge is None:
            self.status.set(f"{column} is a source or inherited column")
            messagebox.showinfo(
                "No producing edge",
                f"{column} is a source or inherited column; no producing edge is recorded.",
                parent=self.root,
            )
            return
        self.select_edge(edge.id)
        source = self.nodes[edge.source_nodes[0]]
        target = self.nodes[edge.target_node]
        centre_x = (source.x + NODE_W + target.x) / 2
        centre_y = (source.y + target.y + NODE_H) / 2
        width = max(self.canvas.winfo_width(), 1)
        height = max(self.canvas.winfo_height(), 1)
        zoom = self._canvas_zoom
        left, top, right, bottom = self._graph_canvas_region()
        region_width = (right - left) * zoom
        region_height = (bottom - top) * zoom
        self.canvas.xview_moveto(
            max(
                0.0,
                min(
                    1.0,
                    (centre_x * zoom - width / 2 - left * zoom) / region_width,
                ),
            )
        )
        self.canvas.yview_moveto(
            max(
                0.0,
                min(
                    1.0,
                    (centre_y * zoom - height / 2 - top * zoom) / region_height,
                ),
            )
        )
        self._redraw()
        self.status.set(f"Selected producing edge for {column}: {edge.label}")

    def recalculate_until_here(self) -> None:
        if self.selected_edge:
            selected = {self.selected_edge}
            frontier = list(self.edges[self.selected_edge].source_nodes)
        elif self.selected_node:
            selected = set()
            frontier = [self.selected_node]
        else:
            messagebox.showinfo(
                "Choose a starting point",
                "Select a DataFrame node or transformation edge first.",
                parent=self.root,
            )
            return
        visited_nodes: set[str] = set()
        while frontier:
            node_id = frontier.pop(0)
            if node_id in visited_nodes:
                continue
            visited_nodes.add(node_id)
            for edge in self.edges.values():
                if edge.id in selected or edge.target_node != node_id:
                    continue
                selected.add(edge.id)
                frontier.extend(edge.source_nodes)
        if not selected:
            self.status.set("No upstream transformations to recalculate")
            messagebox.showinfo(
                "Nothing to recalculate",
                "The selected DataFrame is a source and has no upstream transformations.",
                parent=self.root,
            )
            return
        edges = {edge_id: self.edges[edge_id] for edge_id in self.edges if edge_id in selected}
        produced = {edge.target_node for edge in edges.values()}
        roots = tuple(
            dict.fromkeys(
                source_id
                for edge in edges.values()
                for source_id in edge.source_nodes
                if source_id not in produced
            )
        )
        self._start_graph_run(
            edges,
            roots,
            completion_label="Recalculate until here",
            replace_summaries=False,
        )

    def _select_table_cell(self, event: tk.Event[Any]) -> str | None:
        if self.table.identify_region(event.x, event.y) != "cell":
            return None
        row_token = self.table.identify_row(event.y)
        column_token = self.table.identify_column(event.x)
        try:
            row = int(row_token.removeprefix("row:"))
            column = int(column_token.removeprefix("#")) - 1
        except ValueError:
            return None
        self._set_active_cell(row, column)
        return None

    def _set_active_cell(self, row: int, column: int) -> None:
        frame = self._table_rendered_frame
        if frame is None or not (0 <= row < len(frame) and 0 <= column < len(frame.columns)):
            return
        self._active_cell = (row, column)
        item = f"row:{row}"
        self.table.selection_set(item)
        self.table.focus(item)
        self.table.see(item)
        bbox = self.table.bbox(item, f"#{column + 1}")
        if bbox:
            x, y, width, height = bbox
            if self._cell_overlay is None:
                self._cell_overlay = tk.Label(
                    self.table,
                    background="#dbeafe",
                    foreground="#1e3a8a",
                    relief="solid",
                    borderwidth=1,
                    anchor="w",
                    padx=3,
                )
                self._cell_overlay.bind(
                    "<Double-Button-1>",
                    lambda _event: self._open_active_structure_cell(),
                )
            value = frame.iloc[row, column]
            self._cell_overlay.configure(text=str(value)[:200])
            self._cell_overlay.place(x=x, y=y, width=width, height=height)
        self.status.set(
            f"Cell {frame.columns[column]} · row {row + 1}: {frame.iloc[row, column]}"
        )

    def _move_active_cell(self, dx: int, dy: int) -> str:
        frame = self._table_rendered_frame
        if frame is None or frame.empty or len(frame.columns) == 0:
            return "break"
        row, column = self._active_cell or (0, 0)
        self._set_active_cell(
            max(0, min(len(frame) - 1, row + dy)),
            max(0, min(len(frame.columns) - 1, column + dx)),
        )
        return "break"

    def _table_cell_double_clicked(self, event: tk.Event[Any]) -> str | None:
        if self.table.identify_region(event.x, event.y) != "cell":
            return None
        item = self.table.identify_row(event.y)
        token = self.table.identify_column(event.x)
        try:
            row = int(item.removeprefix("row:"))
            column = int(token.removeprefix("#")) - 1
        except ValueError:
            return None
        self._set_active_cell(row, column)
        return self._open_structure_cell(row, column)

    def _open_active_structure_cell(self) -> str:
        if self._active_cell is None:
            return "break"
        return self._open_structure_cell(*self._active_cell)

    def _open_structure_cell(self, row: int, column: int) -> str:
        frame = self._table_rendered_frame
        if frame is None or not (
            0 <= row < len(frame) and 0 <= column < len(frame.columns)
        ):
            return "break"
        column_name = str(frame.columns[column])
        if column_name != "struc":
            return "break"
        structure = frame.iloc[row, column]
        if structure.__class__.__name__ != "Atoms":
            message = (
                f"Row {row + 1} does not contain a readable ASE Atoms object "
                "in the struc column."
            )
            self.status.set(f"Structure unavailable: {message}")
            messagebox.showerror("Structure unavailable", message, parent=self.root)
            return "break"
        try:
            from ase.visualize import view

            view(structure)
        except Exception as exc:
            self.status.set(f"Structure viewer failed: {exc}")
            messagebox.showerror(
                "Could not open structure viewer", str(exc), parent=self.root
            )
            return "break"
        self.status.set(f"Opened structure from row {row + 1} in ASE")
        return "break"

    def _hide_cell_overlay(self) -> None:
        if self._cell_overlay is not None:
            self._cell_overlay.place_forget()

    def _clipboard(self, text: str, message: str) -> str:
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.status.set(message)
        return "break"

    def copy_selected_cell(self) -> str:
        frame = self._table_rendered_frame
        if frame is None or self._active_cell is None:
            return "break"
        row, column = self._active_cell
        return self._clipboard(str(frame.iloc[row, column]), "Copied selected cell")

    def copy_selected_rows(self) -> str:
        frame = self._table_rendered_frame
        if frame is None:
            return "break"
        positions = sorted(
            int(item.removeprefix("row:"))
            for item in self.table.selection()
            if item.startswith("row:")
        )
        if not positions and self._active_cell is not None:
            positions = [self._active_cell[0]]
        if not positions:
            return "break"
        text = frame.iloc[positions].to_csv(sep="\t", index=False)
        return self._clipboard(text, f"Copied {len(positions)} row(s) as TSV")

    def copy_row_as_dict(self) -> str:
        frame = self._table_rendered_frame
        if frame is None or self._active_cell is None:
            return "break"
        row = self._active_cell[0]
        return self._clipboard(
            repr(frame.iloc[row].to_dict()),
            f"Copied visible row {row + 1} as a Python dictionary",
        )

    def copy_column(self, position: int) -> str:
        frame = self._table_rendered_frame
        if frame is None or not 0 <= position < len(frame.columns):
            return "break"
        text = frame.iloc[:, [position]].to_csv(sep="\t", index=False)
        return self._clipboard(text, f"Copied column {frame.columns[position]}")

    def copy_visible_table(self) -> str:
        frame = self._table_rendered_frame
        if frame is None:
            return "break"
        return self._clipboard(
            frame.to_csv(sep="\t", index=False),
            f"Copied {len(frame)} visible row(s) as TSV",
        )

    def select_all_rows(self) -> str:
        self.table.selection_set(self.table.get_children())
        self.status.set(f"Selected {len(self.table.get_children())} visible row(s)")
        return "break"

    def reset_table_sort(self) -> None:
        if self._table_frame is None:
            return
        self._table_sort_position = None
        self._table_sort_ascending = True
        self._render_table_frame(self._table_frame)
        self.status.set("Restored original table order; DataFrame unchanged")

    def auto_fit_columns(self) -> None:
        frame = self._table_rendered_frame
        if frame is None:
            return
        for position, column in enumerate(frame.columns):
            sample = frame.iloc[:100, position].map(str)
            longest = max([len(str(column)), *(len(value) for value in sample)], default=10)
            self.table.column(str(column), width=max(70, min(360, longest * 8 + 20)))
        self._remember_column_widths()
        self.status.set("Fitted column widths to visible values")

    def find_in_table(self) -> str:
        query = simpledialog.askstring(
            "Find in table",
            "Text or number to find in the visible table:",
            initialvalue=self._find_text,
            parent=self.root,
        )
        if query is None:
            return "break"
        self._find_text = query
        self._find_matches = []
        self._find_cursor = -1
        frame = self._table_rendered_frame
        if frame is not None and query:
            needle = query.casefold()
            for row in range(len(frame)):
                for column in range(len(frame.columns)):
                    if needle in str(frame.iloc[row, column]).casefold():
                        self._find_matches.append((row, column))
        return self.find_next()

    def find_next(self) -> str:
        if not self._find_matches:
            self.status.set(f"No visible cells match {self._find_text!r}")
            return "break"
        self._find_cursor = (self._find_cursor + 1) % len(self._find_matches)
        self._set_active_cell(*self._find_matches[self._find_cursor])
        self.status.set(
            f"Match {self._find_cursor + 1}/{len(self._find_matches)} for {self._find_text!r}"
        )
        return "break"

    def filter_by_selected_value(self, *, exclude: bool = False) -> None:
        frame = self._table_rendered_frame
        if frame is None or self._active_cell is None or not self.selected_node:
            return
        row, column = self._active_cell
        column_name = str(frame.columns[column])
        value = frame.iloc[row, column]
        if hasattr(value, "item") and callable(value.item):
            try:
                value = value.item()
            except (TypeError, ValueError):
                pass
        quoted = f"`{column_name.replace('`', '')}`"
        missing = value is None or value is pd.NA or (
            isinstance(value, float) and pd.isna(value)
        )
        if missing:
            expression = f"{quoted}.notna()" if exclude else f"{quoted}.isna()"
        else:
            operator = "!=" if exclude else "=="
            expression = f"{quoted} {operator} {value!r}"
        edge_id = self.add_transformation(
            "rows.filter", parameters={"expression": expression}
        )
        self.status.set(f"Created filter edge {edge_id}: {expression}")

    def _show_cell_tooltip(self, event: tk.Event[Any]) -> None:
        if self.table.identify_region(event.x, event.y) != "cell":
            self._hide_cell_tooltip()
            return
        item = self.table.identify_row(event.y)
        token = self.table.identify_column(event.x)
        try:
            row = int(item.removeprefix("row:"))
            column = int(token.removeprefix("#")) - 1
        except ValueError:
            return
        frame = self._table_rendered_frame
        if frame is None or not (0 <= row < len(frame) and 0 <= column < len(frame.columns)):
            return
        text = str(frame.iloc[row, column])
        if len(text) <= 40:
            self._hide_cell_tooltip()
            return
        if self._cell_tooltip is None:
            self._cell_tooltip = tk.Toplevel(self.root)
            self._cell_tooltip.wm_overrideredirect(True)
            self._cell_tooltip_label = tk.Label(
                self._cell_tooltip,
                text="",
                background="#fffde7",
                relief="solid",
                borderwidth=1,
                wraplength=600,
                justify="left",
                padx=5,
                pady=3,
            )
            self._cell_tooltip_label.pack()
        self._cell_tooltip_label.configure(text=text)
        self._cell_tooltip.geometry(f"+{event.x_root + 12}+{event.y_root + 12}")
        self._cell_tooltip.deiconify()

    def _hide_cell_tooltip(self) -> None:
        if self._cell_tooltip is not None:
            self._cell_tooltip.withdraw()

    def _remember_column_widths(self) -> None:
        if not self.selected_node or self._table_rendered_frame is None:
            return
        self._column_widths[self.selected_node] = {
            str(column): int(self.table.column(str(column), "width"))
            for column in self._table_rendered_frame.columns
        }

    def _column_pie_chart_preference_changed(self) -> None:
        enabled = self.column_pie_charts_enabled.get()
        self.view_menu.entryconfigure(0, state="normal" if enabled else "disabled")
        if not enabled:
            for window in tuple(self._column_chart_windows):
                try:
                    window.destroy()
                except tk.TclError:
                    pass
            self._column_chart_windows.clear()
        self.status.set(
            "Column pie charts enabled" if enabled else "Column pie charts disabled"
        )

    def _saved_graph_edge(self, node_id: str) -> TransformationEdge | None:
        return next(
            (
                edge
                for edge in self.edges.values()
                if edge.target_node == node_id and edge.operation == "view.saved_graph"
            ),
            None,
        )

    def _dataframe_node_ids(self) -> list[str]:
        return [
            node_id
            for node_id in self.nodes
            if node_id in self.frames and self._saved_graph_edge(node_id) is None
        ]

    def _save_graph_node(
        self,
        *,
        graph_type: str,
        source_nodes: list[str],
        config: dict[str, Any],
        suggested_name: str,
    ) -> str:
        unique_sources = tuple(dict.fromkeys(source_nodes))
        missing = [node_id for node_id in unique_sources if node_id not in self.nodes]
        if not unique_sources or missing:
            raise ValueError(f"Saved graph has invalid source nodes: {missing}")
        node_id = self._id("graph")
        edge_id = self._id("saved_graph")
        rightmost = max(self.nodes[source].x for source in unique_sources)
        average_y = sum(self.nodes[source].y for source in unique_sources) / len(
            unique_sources
        )
        x = rightmost + 440.0
        y = average_y
        occupied = {(round(node.x), round(node.y)) for node in self.nodes.values()}
        while (round(x), round(y)) in occupied:
            y += NODE_H + 28.0
        self.nodes[node_id] = DataFrameNode(
            node_id,
            suggested_name,
            x,
            y,
            f"Saved {graph_type} view from {len(unique_sources)} DataFrame node(s)",
        )
        self.edges[edge_id] = TransformationEdge(
            edge_id,
            unique_sources,
            node_id,
            "view.saved_graph",
            {
                "graph_type": graph_type,
                "config_version": 1,
                "config": config,
            },
            "Saved graph",
        )
        self._refresh()
        self._center_graph_on_node(node_id)
        self.status.set(f"Saved graph as node: {suggested_name}")
        return node_id

    def _open_saved_graph(self, edge: TransformationEdge) -> tk.Toplevel | None:
        missing_sources = [
            node_id for node_id in edge.source_nodes if node_id not in self.frames
        ]
        if missing_sources:
            messagebox.showinfo(
                "Graph inputs are not evaluated",
                "Run all or recalculate upstream before opening this saved graph.\n\n"
                f"Missing graph inputs: {', '.join(missing_sources)}",
                parent=self.root,
            )
            self.status.set("Saved graph inputs await recalculation")
            return None
        graph_type = str(edge.parameters.get("graph_type", ""))
        config = edge.parameters.get("config", {})
        if not isinstance(config, dict):
            messagebox.showerror(
                "Could not open saved graph",
                "The saved graph configuration is invalid.",
                parent=self.root,
            )
            return None
        window: tk.Toplevel | None
        if graph_type == "pie":
            window = self.open_pie_chart(saved_config=config)
        elif graph_type == "xy":
            window = self.open_xy_plot(saved_config=config)
        elif graph_type == "phase_temperature":
            window = self.open_phase_diagram(saved_config=config)
        elif graph_type == "phase_fixed_temperature":
            window = self.open_fixed_temperature_phase_diagram(saved_config=config)
        elif graph_type == "reaction_profile":
            window = self.open_reaction_profile(saved_config=config)
        elif graph_type == "adsorbate_comparison":
            window = self.open_adsorbate_comparison(saved_config=config)
        else:
            messagebox.showerror(
                "Could not open saved graph",
                f"Unknown saved graph type: {graph_type or 'missing'}",
                parent=self.root,
            )
            return None
        return window

    def open_column_value_counts(self, position: int) -> tk.Toplevel | None:
        """Compatibility shortcut for the table-heading context menu."""
        return self.open_pie_chart(
            initial_node_id=self.selected_node,
            initial_column_position=position,
        )

    def open_pie_chart(
        self,
        *,
        initial_node_id: str | None = None,
        initial_column_position: int | None = None,
        saved_config: dict[str, Any] | None = None,
    ) -> tk.Toplevel | None:
        """Open a node/column-selectable, view-only value-count pie chart."""
        saved_config = dict(saved_config or {})
        initial_node_id = str(saved_config.get("node_id", initial_node_id or "")) or None
        if not self.column_pie_charts_enabled.get():
            self.status.set("Column pie charts are disabled in the View menu")
            return None
        available_node_ids = [
            node_id
            for node_id in self._dataframe_node_ids()
            if len(self.frames[node_id].columns) > 0
        ]
        if not available_node_ids:
            self.status.set("No evaluated DataFrame node is available for a pie chart")
            return None
        try:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure
        except Exception as exc:
            messagebox.showerror(
                "Could not open chart", str(exc), parent=self.root
            )
            return None

        active_node_id = (
            initial_node_id
            if initial_node_id in available_node_ids
            else self.selected_node
            if self.selected_node in available_node_ids
            else available_node_ids[0]
        )
        node_labels = {
            node_id: f"{self.nodes[node_id].name}  [{node_id}]"
            for node_id in available_node_ids
        }
        label_to_node = {label: node_id for node_id, label in node_labels.items()}
        window = tk.Toplevel(self.root)
        window.title("Pie chart — value counts")
        window.geometry("900x680")
        window.minsize(700, 520)
        self._column_chart_windows.append(window)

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
            controls,
            textvariable=column_selection,
            state="readonly",
            width=28,
        )
        column_selector.grid(row=0, column=3, sticky="ew", padx=(4, 14))
        ttk.Label(controls, text="Top values:").grid(row=0, column=4, sticky="w")
        top_n = tk.IntVar(value=int(saved_config.get("top_n", 10)))
        top_selector = ttk.Spinbox(
            controls, from_=2, to=30, textvariable=top_n, width=5
        )
        top_selector.grid(row=0, column=5, sticky="w", padx=(4, 10))
        include_missing = tk.BooleanVar(
            value=bool(saved_config.get("include_missing", True))
        )
        ttk.Checkbutton(
            controls, text="Include missing", variable=include_missing
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))
        summary = tk.StringVar()
        ttk.Label(
            controls,
            textvariable=summary,
            font=("TkDefaultFont", 10, "bold"),
        ).grid(row=1, column=2, columnspan=3, sticky="w", pady=(8, 0))
        controls.columnconfigure(1, weight=1)
        controls.columnconfigure(3, weight=1)
        font_sizes = _new_plot_font_variables()
        for name, value in saved_config.get("font_sizes", {}).items():
            if name in font_sizes:
                font_sizes[name].set(int(value))
        font_row = ttk.Frame(controls)
        font_row.grid(row=2, column=0, columnspan=6, sticky="w", pady=(8, 0))
        _add_plot_font_controls(font_row, font_sizes)

        content = ttk.Panedwindow(window, orient="horizontal")
        content.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        chart_frame = ttk.Frame(content)
        table_frame = ttk.Frame(content)
        content.add(chart_frame, weight=3)
        content.add(table_frame, weight=2)
        figure = Figure(figsize=(6.2, 5.5), dpi=100)
        axis = figure.add_subplot(111)
        canvas = FigureCanvasTkAgg(figure, master=chart_frame)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        count_table = ttk.Treeview(
            table_frame, columns=("value", "count", "percentage"), show="headings"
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

        def selected_column_position() -> int:
            position = int(column_selector.current())
            if position < 0:
                raise ValueError("Select a column to visualize")
            return position

        def redraw(*_args: object) -> None:
            try:
                node_id = selected_node_id()
                frame = self.frames[node_id]
                position = selected_column_position()
                column_name = str(frame.columns[position])
                counts = column_value_counts(
                    frame,
                    position,
                    top_n=max(2, int(top_n.get())),
                    include_missing=include_missing.get(),
                )
                plot_label_size = _plot_font_size(
                    font_sizes["plot_labels"], "Plot labels"
                )
                legend_size = _plot_font_size(font_sizes["legend"], "Legend")
            except (ValueError, tk.TclError) as exc:
                note.configure(text=str(exc))
                return
            window.title(f"Pie chart — {self.nodes[node_id].name} — {column_name}")
            summary.set(f"{len(frame):,} rows · {column_name}")
            axis.clear()
            count_table.delete(*count_table.get_children())
            for row in counts.itertuples(index=False):
                count_table.insert(
                    "",
                    "end",
                    values=(str(row.value)[:120], int(row.count), f"{row.percentage:.1f}%"),
                )
            if counts.empty:
                axis.text(
                    0.5,
                    0.5,
                    "No values to visualize",
                    ha="center",
                    va="center",
                    fontsize=plot_label_size,
                )
                note.configure(text="No values remain with the current options.")
            else:
                wedges, _texts, _autotexts = axis.pie(
                    counts["count"],
                    autopct=lambda percent: f"{percent:.1f}%" if percent >= 2 else "",
                    startangle=90,
                    counterclock=False,
                    textprops={"fontsize": plot_label_size},
                )
                axis.legend(
                    wedges,
                    counts["value"],
                    title=column_name,
                    loc="center left",
                    bbox_to_anchor=(1.0, 0.5),
                    fontsize=legend_size,
                    title_fontsize=legend_size,
                )
                axis.set_title("Frequency of values", fontsize=plot_label_size)
                axis.axis("equal")
                try:
                    unique_count = int(frame.iloc[:, position].nunique(dropna=False))
                except TypeError:
                    unique_count = int(
                        frame.iloc[:, position].map(str).nunique(dropna=False)
                    )
                note.configure(
                    text=(
                        "Every displayed row has a distinct value; a pie chart may not be informative."
                        if unique_count == len(frame) and len(frame)
                        else "Chart is view-only; the DataFrame is unchanged."
                    )
                )
            figure.tight_layout()
            canvas.draw_idle()

        first_column_refresh = True

        def refresh_columns(*_args: object) -> None:
            nonlocal first_column_refresh
            node_id = selected_node_id()
            columns = [str(column) for column in self.frames[node_id].columns]
            column_selector.configure(values=columns)
            default_position = len(columns) - 1
            if (
                first_column_refresh
                and node_id == active_node_id
                and initial_column_position is not None
            ):
                default_position = min(max(int(initial_column_position), 0), len(columns) - 1)
            configured_column = str(saved_config.get("column", ""))
            if first_column_refresh and configured_column in columns:
                default_position = columns.index(configured_column)
            first_column_refresh = False
            column_selector.current(default_position)
            redraw()

        node_selector.bind("<<ComboboxSelected>>", refresh_columns)
        column_selector.bind("<<ComboboxSelected>>", redraw)
        top_selector.configure(command=redraw)
        include_missing.trace_add("write", redraw)
        ttk.Button(controls, text="Update", command=redraw).grid(
            row=1, column=4, sticky="e", pady=(8, 0)
        )
        ttk.Button(controls, text="Close", command=window.destroy).grid(
            row=1, column=5, sticky="e", pady=(8, 0)
        )

        def save_graph_node() -> None:
            node_id = selected_node_id()
            column = str(self.frames[node_id].columns[selected_column_position()])
            self._save_graph_node(
                graph_type="pie",
                source_nodes=[node_id],
                config={
                    "node_id": node_id,
                    "column": column,
                    "top_n": int(top_n.get()),
                    "include_missing": bool(include_missing.get()),
                    "font_sizes": {
                        name: int(variable.get())
                        for name, variable in font_sizes.items()
                    },
                },
                suggested_name=f"Pie chart · {column}",
            )

        ttk.Button(
            controls,
            text="Save graph as node",
            command=save_graph_node,
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(8, 0))

        def cleanup(_event: tk.Event[Any]) -> None:
            if _event.widget is window and window in self._column_chart_windows:
                self._column_chart_windows.remove(window)

        window.bind("<Destroy>", cleanup, add=True)
        self._last_pie_chart_controls = {
            "window": window,
            "node_selector": node_selector,
            "column_selector": column_selector,
            "node_selection": node_selection,
            "column_selection": column_selection,
            "summary": summary,
            "count_table": count_table,
            "axis": axis,
            "font_sizes": font_sizes,
            "redraw": redraw,
            "save_graph_node": save_graph_node,
            "top_n": top_n,
            "include_missing": include_missing,
        }
        refresh_columns()
        self.status.set("Opened node value-count chart; DataFrame unchanged")
        return window

    def open_xy_plot(
        self,
        *,
        initial_node_id: str | None = None,
        initial_x_column: str | None = None,
        initial_y_column: str | None = None,
        saved_config: dict[str, Any] | None = None,
    ) -> tk.Toplevel | None:
        """Open a view-only X/Y scatter plot with selectable regression."""
        saved_config = dict(saved_config or {})
        available_node_ids = [
            node_id
            for node_id in self._dataframe_node_ids()
            if len(self._regression_columns(self.frames[node_id])) >= 2
        ]
        if not available_node_ids:
            self.status.set(
                "No evaluated DataFrame node has two numerical columns for an X/Y plot"
            )
            return None
        try:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure
        except Exception as exc:
            messagebox.showerror("Could not open chart", str(exc), parent=self.root)
            return None

        configured_series = saved_config.get("series", [])
        configured_first_node = (
            str(configured_series[0].get("node_id"))
            if isinstance(configured_series, list)
            and configured_series
            and isinstance(configured_series[0], dict)
            else None
        )
        active_node_id = (
            configured_first_node
            if configured_first_node in available_node_ids
            else initial_node_id
            if initial_node_id in available_node_ids
            else self.selected_node
            if self.selected_node in available_node_ids
            else available_node_ids[0]
        )
        node_labels = {
            node_id: f"{self.nodes[node_id].name}  [{node_id}]"
            for node_id in available_node_ids
        }
        label_to_node = {label: node_id for node_id, label in node_labels.items()}
        window = tk.Toplevel(self.root)
        window.title("X vs Y plot")
        window.geometry("960x720")
        window.minsize(720, 540)
        self._xy_chart_windows.append(window)

        controls = ttk.Frame(window, padding=10)
        controls.pack(fill="x")
        header = ttk.Frame(controls)
        header.pack(fill="x")
        ttk.Label(header, text="Regression:").pack(side="left")
        regression_selection = tk.StringVar(
            value=str(saved_config.get("regression", "Linear regression"))
        )
        regression_selector = ttk.Combobox(
            header,
            textvariable=regression_selection,
            values=("Linear regression",),
            state="readonly",
            width=18,
        )
        regression_selector.current(0)
        regression_selector.pack(side="left", padx=(4, 14))
        summary = tk.StringVar()
        ttk.Label(
            header,
            textvariable=summary,
            font=("TkDefaultFont", 10, "bold"),
        ).pack(side="left", fill="x", expand=True)
        ttk.Button(header, text="Close", command=window.destroy).pack(side="right")
        font_sizes = _new_plot_font_variables()
        for name, value in saved_config.get("font_sizes", {}).items():
            if name in font_sizes:
                font_sizes[name].set(int(value))
        font_row = ttk.Frame(controls)
        font_row.pack(fill="x", pady=(8, 0))
        _add_plot_font_controls(font_row, font_sizes)
        series_frame = ttk.Frame(controls)
        series_frame.pack(fill="x", pady=(8, 0))
        series_rows: list[dict[str, Any]] = []

        figure = Figure(figsize=(8.8, 6.2), dpi=100)
        axis = figure.add_subplot(111)
        canvas = FigureCanvasTkAgg(figure, master=window)
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=(0, 10))

        def redraw(*_args: object) -> None:
            try:
                plot_label_size = _plot_font_size(
                    font_sizes["plot_labels"], "Plot labels"
                )
                legend_size = _plot_font_size(font_sizes["legend"], "Legend")
                tick_size = _plot_font_size(font_sizes["ticks"], "X/Y ticks")
                axis_label_size = _plot_font_size(
                    font_sizes["axis_labels"], "Axis labels"
                )
            except (ValueError, tk.TclError) as exc:
                summary.set(str(exc))
                return
            axis.clear()
            selected_series = [
                (
                    label_to_node[row["node_selection"].get()],
                    row["x_selection"].get(),
                    row["y_selection"].get(),
                )
                for row in series_rows
            ]
            if not selected_series or any(
                not x or not y for _node_id, x, y in selected_series
            ):
                summary.set("Choose both X and Y columns")
                canvas.draw_idle()
                return
            all_x: list[np.ndarray] = []
            all_y: list[np.ndarray] = []
            for index, (node_id, x_column, y_column) in enumerate(
                selected_series, start=1
            ):
                frame = self.frames[node_id]
                x_values = pd.to_numeric(frame[x_column], errors="coerce")
                y_values = pd.to_numeric(frame[y_column], errors="coerce")
                valid = x_values.notna() & y_values.notna()
                x = x_values.loc[valid].to_numpy(dtype=float)
                y = y_values.loc[valid].to_numpy(dtype=float)
                finite = np.isfinite(x) & np.isfinite(y)
                x = x[finite]
                y = y[finite]
                all_x.append(x)
                all_y.append(y)
                axis.scatter(
                    x,
                    y,
                    label=(
                        f"{index}: {self.nodes[node_id].name} · "
                        f"{y_column} vs {x_column}"
                    ),
                    alpha=0.8,
                )
            combined_x = np.concatenate(all_x) if all_x else np.asarray([])
            combined_y = np.concatenate(all_y) if all_y else np.asarray([])
            pair_title = (
                f"{self.nodes[selected_series[0][0]].name}: "
                f"{selected_series[0][2]} vs {selected_series[0][1]}"
                if len(selected_series) == 1
                else f"{len(selected_series)} selected X/Y series"
            )
            window.title("X vs Y plot")
            axis.set_xlabel(
                selected_series[0][1] if len(selected_series) == 1 else "X values",
                fontsize=axis_label_size,
            )
            axis.set_ylabel(
                selected_series[0][2] if len(selected_series) == 1 else "Y values",
                fontsize=axis_label_size,
            )
            axis.set_title(pair_title, fontsize=plot_label_size)
            axis.tick_params(axis="both", labelsize=tick_size)
            axis.grid(True, alpha=0.25)
            equation = "Regression unavailable"
            if len(combined_x) < 2:
                summary.set("Fewer than two finite X/Y pairs")
                axis.text(
                    0.5,
                    0.5,
                    "Not enough paired numerical values",
                    transform=axis.transAxes,
                    ha="center",
                    va="center",
                    fontsize=plot_label_size,
                )
            else:
                summary.set(
                    f"{len(combined_x):,} total points · {len(selected_series)} series"
                )
                if regression_selection.get() == "Linear regression":
                    if np.unique(combined_x).size < 2:
                        axis.text(
                            0.02,
                            0.03,
                            "Linear regression unavailable\nX is constant",
                            transform=axis.transAxes,
                            ha="left",
                            va="bottom",
                            fontsize=plot_label_size,
                        )
                    else:
                        regression = fit_linear_regression(combined_x, combined_y)
                        slope = regression.slope
                        intercept = regression.intercept
                        r_squared = regression.r_squared
                        line_x = np.array(
                            [float(np.min(combined_x)), float(np.max(combined_x))]
                        )
                        axis.plot(
                            line_x,
                            slope * line_x + intercept,
                            label="Linear regression",
                        )
                        sign = "+" if intercept >= 0 else "−"
                        equation = (
                            f"y = {slope:.3f}x {sign} {abs(intercept):.3f}  ·  "
                            f"R² = {r_squared:.3f}"
                        )
                        axis.text(
                            0.98,
                            0.03,
                            equation,
                            transform=axis.transAxes,
                            ha="right",
                            va="bottom",
                            fontsize=plot_label_size,
                            bbox={
                                "facecolor": "white",
                                "alpha": 0.8,
                                "edgecolor": "none",
                            },
                        )
            for row in series_rows:
                row["regression_text"].set(equation)
            if len(combined_x):
                axis.legend(loc="best", fontsize=legend_size)
            figure.subplots_adjust(left=0.1, right=0.97, bottom=0.1, top=0.92)
            canvas.draw_idle()

        first_refresh = True

        def add_series_row(
            node_id: str,
            x_column: str | None = None,
            y_column: str | None = None,
            *,
            redraw_after: bool = True,
        ) -> None:
            if len(series_rows) >= 10:
                return
            columns = self._regression_columns(self.frames[node_id])
            if len(columns) < 2:
                return
            if x_column not in columns:
                x_column = columns[-2]
            if y_column not in columns:
                y_column = columns[-1]
            row_frame = ttk.Frame(series_frame, padding=(0, 3))
            row_frame.pack(fill="x")
            node_line = ttk.Frame(row_frame)
            node_line.pack(fill="x")
            ttk.Label(node_line, text=f"Series {len(series_rows) + 1}  Node:").pack(
                side="left"
            )
            node_variable = tk.StringVar(value=node_labels[node_id])
            node_widget = ttk.Combobox(
                node_line,
                textvariable=node_variable,
                values=[node_labels[item] for item in available_node_ids],
                state="readonly",
                width=46,
            )
            node_widget.pack(side="left", padx=(4, 0))
            value_line = ttk.Frame(row_frame)
            value_line.pack(fill="x", pady=(2, 0))
            ttk.Label(value_line, text="X:").pack(side="left")
            x_variable = tk.StringVar(value=x_column)
            x_widget = ttk.Combobox(
                value_line,
                textvariable=x_variable,
                values=columns,
                state="readonly",
                width=22,
            )
            x_widget.pack(side="left", padx=(4, 12))
            ttk.Label(value_line, text="Y:").pack(side="left")
            y_variable = tk.StringVar(value=y_column)
            y_widget = ttk.Combobox(
                value_line,
                textvariable=y_variable,
                values=columns,
                state="readonly",
                width=22,
            )
            y_widget.pack(side="left", padx=(4, 12))
            regression_text = tk.StringVar()
            ttk.Label(value_line, textvariable=regression_text).pack(
                side="left", fill="x", expand=True
            )
            row = {
                "frame": row_frame,
                "node_selector": node_widget,
                "node_selection": node_variable,
                "x_selector": x_widget,
                "y_selector": y_widget,
                "x_selection": x_variable,
                "y_selection": y_variable,
                "regression_text": regression_text,
            }
            series_rows.append(row)
            node_widget.bind(
                "<<ComboboxSelected>>",
                lambda _event, selected=row: refresh_series_columns(selected),
            )
            x_widget.bind("<<ComboboxSelected>>", redraw)
            y_widget.bind("<<ComboboxSelected>>", redraw)
            if len(series_rows) >= 10:
                add_y_button.configure(state="disabled")
            if redraw_after:
                redraw()

        def add_next_series() -> None:
            if not series_rows or len(series_rows) >= 10:
                return
            previous = series_rows[-1]
            node_id = label_to_node[previous["node_selection"].get()]
            columns = self._regression_columns(self.frames[node_id])
            previous_x = previous["x_selection"].get()
            previous_y = previous["y_selection"].get()
            y_position = columns.index(previous_y)
            next_y = columns[y_position + 1] if y_position < len(columns) - 1 else columns[y_position - 1]
            add_series_row(node_id, previous_x, next_y)

        add_y_button = ttk.Button(
            controls,
            text="Add y values",
            command=add_next_series,
        )
        add_y_button.pack(anchor="w", pady=(6, 0))

        def refresh_series_columns(row: dict[str, Any]) -> None:
            node_id = label_to_node[row["node_selection"].get()]
            columns = self._regression_columns(self.frames[node_id])
            row["x_selector"].configure(values=columns)
            row["y_selector"].configure(values=columns)
            current_x = row["x_selection"].get()
            current_y = row["y_selection"].get()
            row["x_selection"].set(
                current_x if current_x in columns else columns[-2]
            )
            row["y_selection"].set(
                current_y if current_y in columns else columns[-1]
            )
            redraw()

        def add_initial_series() -> None:
            nonlocal first_refresh
            valid_configured = [
                item
                for item in configured_series
                if isinstance(item, dict)
                and item.get("node_id") in available_node_ids
            ]
            if valid_configured:
                for item in valid_configured[:10]:
                    add_series_row(
                        str(item["node_id"]),
                        str(item.get("x", "")),
                        str(item.get("y", "")),
                        redraw_after=False,
                    )
                first_refresh = False
                redraw()
                return
            columns = self._regression_columns(self.frames[active_node_id])
            x_position = max(0, len(columns) - 2)
            y_position = len(columns) - 1
            if first_refresh:
                if initial_x_column in columns:
                    x_position = columns.index(initial_x_column)
                if initial_y_column in columns:
                    y_position = columns.index(initial_y_column)
            first_refresh = False
            add_series_row(
                active_node_id,
                columns[x_position],
                columns[y_position],
                redraw_after=False,
            )
            redraw()

        regression_selector.bind("<<ComboboxSelected>>", redraw)

        def save_graph_node() -> None:
            series = [
                {
                    "node_id": label_to_node[row["node_selection"].get()],
                    "x": row["x_selection"].get(),
                    "y": row["y_selection"].get(),
                }
                for row in series_rows
            ]
            self._save_graph_node(
                graph_type="xy",
                source_nodes=[str(item["node_id"]) for item in series],
                config={
                    "series": series,
                    "regression": regression_selection.get(),
                    "font_sizes": {
                        name: int(variable.get())
                        for name, variable in font_sizes.items()
                    },
                },
                suggested_name="X vs Y plot",
            )

        ttk.Button(
            header,
            text="Save graph as node",
            command=save_graph_node,
        ).pack(side="right", padx=(0, 6))

        def cleanup(_event: tk.Event[Any]) -> None:
            if _event.widget is window and window in self._xy_chart_windows:
                self._xy_chart_windows.remove(window)

        window.bind("<Destroy>", cleanup, add=True)
        self._last_xy_chart_controls = {
            "window": window,
            "regression_selector": regression_selector,
            "summary": summary,
            "axis": axis,
            "series_rows": series_rows,
            "add_y_button": add_y_button,
            "font_sizes": font_sizes,
            "redraw": redraw,
            "save_graph_node": save_graph_node,
        }
        add_initial_series()
        for variable in font_sizes.values():
            variable.trace_add("write", redraw)
        self._last_xy_chart_controls["node_selector"] = series_rows[0][
            "node_selector"
        ]
        self._last_xy_chart_controls["x_selector"] = series_rows[0]["x_selector"]
        self._last_xy_chart_controls["y_selector"] = series_rows[0]["y_selector"]
        self.status.set("Opened X/Y regression plot; DataFrame unchanged")
        return window

    def open_reaction_profile(
        self,
        *,
        initial_node_id: str | None = None,
        saved_config: dict[str, Any] | None = None,
    ) -> tk.Toplevel | None:
        """Plot every prepared reaction-state row from one DataFrame unchanged."""
        config = dict(saved_config or {})
        node_id = str(config.get("node_id", initial_node_id or self.selected_node or ""))
        if node_id not in self.frames:
            self.status.set("Select an evaluated reaction-state DataFrame")
            return None
        frame = self.frames[node_id]
        required = {"state_order", "reaction_state", "rxnE", "surface_ref_name"}
        missing = sorted(required - set(frame.columns))
        if missing:
            messagebox.showerror("Could not open reaction profile", f"Missing prepared columns: {missing}", parent=self.root)
            return None
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure
        window = tk.Toplevel(self.root)
        window.title(str(config.get("title", self.nodes[node_id].name)))
        window.geometry("1080x760")
        self._reaction_profile_windows.append(window)
        header = ttk.Frame(window, padding=10)
        header.pack(fill="x")
        summary = tk.StringVar(value=f"{len(frame):,} prepared rows · no graph-time filtering")
        ttk.Label(header, textvariable=summary, font=("TkDefaultFont", 10, "bold")).pack(side="left")
        figure = Figure(figsize=(10, 6.5), dpi=100)
        axis = figure.add_subplot(111)
        label_column = (
            "surface_label" if "surface_label" in frame.columns else "surface_ref_name"
        )
        for surface, rows in frame.groupby(label_column, sort=True, dropna=False):
            ordered = rows.sort_values(["state_order", "rxnE"])
            axis.plot(ordered["state_order"], ordered["rxnE"], marker="o", alpha=0.78, label=str(surface))
        labels = frame[["state_order", "reaction_state"]].drop_duplicates().sort_values("state_order")
        axis.set_xticks(labels["state_order"].astype(float), labels["reaction_state"].astype(str), rotation=35, ha="right")
        axis.set_xlabel("Prepared reaction state")
        axis.set_ylabel("Reaction free energy / eV")
        axis.set_title(str(config.get("title", self.nodes[node_id].name)))
        axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
        axis.grid(True, alpha=0.25)
        if frame[label_column].nunique(dropna=False) <= 20:
            axis.legend(loc="best", fontsize=8)
        figure.tight_layout()
        canvas = FigureCanvasTkAgg(figure, master=window)
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=(0,10))
        canvas.draw_idle()
        def save_graph_node() -> None:
            self._save_graph_node(graph_type="reaction_profile", source_nodes=[node_id], config={"node_id": node_id, "title": axis.get_title()}, suggested_name=f"Reaction profile · {self.nodes[node_id].name}")
        ttk.Button(header, text="Save graph as node", command=save_graph_node).pack(side="right", padx=6)
        ttk.Button(header, text="Close", command=window.destroy).pack(side="right")
        self._last_reaction_profile_controls = {"window": window, "axis": axis, "canvas": canvas, "summary": summary, "save_graph_node": save_graph_node}
        self.status.set("Opened prepared reaction profile; DataFrame unchanged")
        return window

    def open_adsorbate_comparison(
        self,
        *,
        initial_node_id: str | None = None,
        saved_config: dict[str, Any] | None = None,
    ) -> tk.Toplevel | None:
        """Compare every prepared row for one adsorbate DataFrame across surfaces."""
        config = dict(saved_config or {})
        node_id = str(config.get("node_id", initial_node_id or self.selected_node or ""))
        if node_id not in self.frames:
            self.status.set("Select an evaluated adsorbate comparison DataFrame")
            return None
        frame = self.frames[node_id]
        required = {"surface_ref_name", "rxnE", "reaction_state", "state_order"}
        missing = sorted(required - set(frame.columns))
        if missing:
            messagebox.showerror("Could not compare adsorbate", f"Missing prepared columns: {missing}", parent=self.root)
            return None
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure
        window = tk.Toplevel(self.root)
        window.geometry("1100x760")
        title = str(config.get("title", self.nodes[node_id].name))
        window.title(title)
        self._adsorbate_comparison_windows.append(window)
        header = ttk.Frame(window, padding=10)
        header.pack(fill="x")
        summary = tk.StringVar(value=f"{len(frame):,} prepared rows · no graph-time filtering")
        ttk.Label(header, textvariable=summary, font=("TkDefaultFont", 10, "bold")).pack(side="left")
        label_column = (
            "surface_label" if "surface_label" in frame.columns else "surface_ref_name"
        )
        working = frame.assign(
            _comparison_panel=(
                frame["comparison_panel"]
                if "comparison_panel" in frame.columns
                else "Prepared calculations"
            ),
            _calculation_label=(
                frame["calculation_label"]
                if "calculation_label" in frame.columns
                else frame[label_column]
            ),
        )
        panels = list(working.groupby("_comparison_panel", sort=True, dropna=False))
        column_count = min(2, max(1, len(panels)))
        row_count = max(1, (len(panels) + column_count - 1) // column_count)
        figure = Figure(figsize=(11.5, max(6.5, 3.4 * row_count)), dpi=100)
        axes_grid = figure.subplots(row_count, column_count, squeeze=False)
        axes = list(axes_grid.flat)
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

        plot_container = ttk.Frame(window)
        plot_container.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        scroll_canvas = tk.Canvas(plot_container, highlightthickness=0)
        scrollbar = ttk.Scrollbar(
            plot_container, orient="vertical", command=scroll_canvas.yview
        )
        scroll_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        scroll_canvas.pack(side="left", fill="both", expand=True)
        plot_frame = ttk.Frame(scroll_canvas)
        plot_window = scroll_canvas.create_window((0, 0), window=plot_frame, anchor="nw")
        plot_frame.bind(
            "<Configure>",
            lambda _event: scroll_canvas.configure(
                scrollregion=scroll_canvas.bbox("all")
            ),
        )
        scroll_canvas.bind(
            "<Configure>",
            lambda event: scroll_canvas.itemconfigure(plot_window, width=event.width),
        )
        canvas = FigureCanvasTkAgg(figure, master=plot_frame)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw_idle()
        def save_graph_node() -> None:
            self._save_graph_node(graph_type="adsorbate_comparison", source_nodes=[node_id], config={"node_id": node_id, "title": title}, suggested_name=f"Surface comparison · {self.nodes[node_id].name}")
        ttk.Button(header, text="Save graph as node", command=save_graph_node).pack(side="right", padx=6)
        ttk.Button(header, text="Close", command=window.destroy).pack(side="right")
        self._last_adsorbate_comparison_controls = {"window": window, "axis": axes[0], "axes": axes[:len(panels)], "canvas": canvas, "summary": summary, "save_graph_node": save_graph_node}
        self.status.set("Opened prepared adsorbate comparison; DataFrame unchanged")
        return window

    def open_phase_diagram(
        self,
        *,
        initial_node_id: str | None = None,
        initial_expression_column: str | None = None,
        saved_config: dict[str, Any] | None = None,
    ) -> tk.Toplevel | None:
        """Open a filled p(H2)/p(H2O)-versus-temperature phase diagram."""
        saved_config = dict(saved_config or {})
        initial_node_id = str(saved_config.get("node_id", initial_node_id or "")) or None
        available_node_ids = [
            node_id
            for node_id in self._dataframe_node_ids()
            if not self.frames[node_id].empty
        ]
        if not available_node_ids:
            self.status.set("No evaluated DataFrame node is available for a phase diagram")
            return None
        try:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure
        except Exception as exc:
            messagebox.showerror("Could not open phase diagram", str(exc), parent=self.root)
            return None

        active_node_id = (
            initial_node_id
            if initial_node_id in available_node_ids
            else self.selected_node
            if self.selected_node in available_node_ids
            else available_node_ids[0]
        )
        node_labels = {
            node_id: f"{self.nodes[node_id].name}  [{node_id}]"
            for node_id in available_node_ids
        }
        label_to_node = {label: node_id for node_id, label in node_labels.items()}
        window = tk.Toplevel(self.root)
        window.title("H2/H2O vs temperature phase diagram")
        window.geometry("1040x760")
        window.minsize(780, 580)
        self._phase_diagram_windows.append(window)

        controls = ttk.Frame(window, padding=10)
        controls.pack(fill="x")
        node_selection = tk.StringVar(value=node_labels[active_node_id])
        expression_selection = tk.StringVar()
        legend_label_selection = tk.StringVar(value="Name")
        clean_reference_selection = tk.StringVar()
        temperature_min = tk.StringVar(value=str(saved_config.get("temperature_min", "400")))
        temperature_max = tk.StringVar(value=str(saved_config.get("temperature_max", "800")))
        ratio_log_min = tk.StringVar(value=str(saved_config.get("ratio_log_min", "-8")))
        ratio_log_max = tk.StringVar(value=str(saved_config.get("ratio_log_max", "8")))
        ratio_labels = {
            "p(H2)/p(H2O)": "h2_over_h2o",
            "p(H2O)/p(H2)": "h2o_over_h2",
        }
        configured_ratio = str(
            saved_config.get("displayed_ratio", "h2_over_h2o")
        )
        ratio_display_selection = tk.StringVar(
            value=next(
                (
                    label
                    for label, value in ratio_labels.items()
                    if value == configured_ratio
                ),
                "p(H2)/p(H2O)",
            )
        )
        font_sizes = _new_plot_font_variables()
        for name, value in saved_config.get("font_sizes", {}).items():
            if name in font_sizes:
                font_sizes[name].set(int(value))
        summary = tk.StringVar(value="Choose the phase expression and create the diagram")

        ttk.Label(controls, text="Node:").grid(row=0, column=0, sticky="w")
        node_selector = ttk.Combobox(
            controls,
            textvariable=node_selection,
            values=[node_labels[node_id] for node_id in available_node_ids],
            state="readonly",
            width=48,
        )
        node_selector.grid(row=0, column=1, columnspan=5, sticky="ew", padx=(4, 10))
        ttk.Label(controls, text="Expression:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        expression_selector = ttk.Combobox(
            controls, textvariable=expression_selection, state="readonly", width=40
        )
        expression_selector.grid(row=1, column=1, columnspan=5, sticky="ew", padx=(4, 0), pady=(6, 0))

        ttk.Label(controls, text="Legend labels:").grid(row=2, column=0, sticky="w", pady=(6, 0))
        legend_label_selector = ttk.Combobox(
            controls, textvariable=legend_label_selection, state="readonly", width=28
        )
        legend_label_selector.grid(row=2, column=1, columnspan=2, sticky="ew", padx=(4, 10), pady=(6, 0))
        ttk.Label(controls, text="Clean reference:").grid(row=2, column=3, sticky="w", pady=(6, 0))
        clean_reference_selector = ttk.Combobox(
            controls, textvariable=clean_reference_selection, state="readonly", width=38
        )
        clean_reference_selector.grid(row=2, column=4, columnspan=2, sticky="ew", padx=(4, 0), pady=(6, 0))

        range_row = ttk.Frame(controls)
        range_row.grid(row=3, column=0, columnspan=6, sticky="ew", pady=(8, 0))
        ttk.Label(range_row, text="Temperature (K):").pack(side="left")
        ttk.Entry(range_row, textvariable=temperature_min, width=7).pack(side="left", padx=(4, 2))
        ttk.Label(range_row, text="to").pack(side="left")
        ttk.Entry(range_row, textvariable=temperature_max, width=7).pack(side="left", padx=(2, 14))
        ttk.Label(range_row, text="log10[p(H2)/p(H2O)]:").pack(side="left")
        ttk.Entry(range_row, textvariable=ratio_log_min, width=7).pack(side="left", padx=(4, 2))
        ttk.Label(range_row, text="to").pack(side="left")
        ttk.Entry(range_row, textvariable=ratio_log_max, width=7).pack(side="left", padx=(2, 14))
        ttk.Label(range_row, text="Display:").pack(side="left")
        ttk.Combobox(
            range_row,
            textvariable=ratio_display_selection,
            values=list(ratio_labels),
            state="readonly",
            width=16,
        ).pack(side="left", padx=(4, 10))

        font_row = ttk.Frame(controls)
        font_row.grid(row=4, column=0, columnspan=6, sticky="w", pady=(8, 0))
        _add_plot_font_controls(font_row, font_sizes)

        figure = Figure(figsize=(9.5, 6.2), dpi=100)
        axis = figure.add_subplot(111)
        canvas = FigureCanvasTkAgg(figure, master=window)
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=(0, 10))

        def selected_node_id() -> str:
            return label_to_node[node_selection.get()]

        def refresh_columns(*_args: object) -> None:
            frame = self.frames[selected_node_id()]
            columns = [str(column) for column in frame.columns]
            expression_selector.configure(values=columns)
            phase_source = "phase_expression"
            preferred = (
                phase_source
                if phase_source in columns
                else initial_expression_column
                if initial_expression_column in columns
                else next(
                    (
                        column
                        for column in (
                            "phase_expression_eV_per_A2",
                            "h2_h2o_phase_expression",
                        )
                        if column in columns
                    ),
                    columns[-1],
                )
            )
            expression_selection.set(preferred)
            legend_label_selector.configure(values=columns)
            legend_label_selection.set("Name" if "Name" in columns else columns[0])
            if "surface_reference_name" in frame.columns:
                clean_references = sorted(
                    {
                        str(value)
                        for value in frame["surface_reference_name"].dropna()
                        if str(value).strip()
                    }
                )
            else:
                clean_references = ["clean reference"]
            clean_reference_selector.configure(values=clean_references)
            clean_reference_selection.set(
                clean_references[0] if clean_references else ""
            )
            summary.set("Choose the phase expression and create the diagram")

        def redraw() -> None:
            try:
                node_id = selected_node_id()
                frame = self.frames[node_id]
                expression_column = expression_selection.get()
                clean_reference = clean_reference_selection.get()
                label_column = legend_label_selection.get()
                if label_column not in frame.columns:
                    raise ValueError(f"Legend-label column is missing: {label_column}")
                frame = frame.copy()
                frame["Name"] = frame[label_column].astype(str)
                displayed_ratio_bounds = (
                    10.0 ** float(ratio_log_min.get()),
                    10.0 ** float(ratio_log_max.get()),
                )
                displayed_ratio = ratio_labels[ratio_display_selection.get()]
                ratio_bounds = (
                    (
                        1.0 / displayed_ratio_bounds[1],
                        1.0 / displayed_ratio_bounds[0],
                    )
                    if displayed_ratio == "h2o_over_h2"
                    else displayed_ratio_bounds
                )
                plot_label_size = _plot_font_size(
                    font_sizes["plot_labels"], "Plot labels"
                )
                legend_size = _plot_font_size(font_sizes["legend"], "Legend")
                tick_size = _plot_font_size(font_sizes["ticks"], "X/Y ticks")
                axis_label_size = _plot_font_size(
                    font_sizes["axis_labels"], "Axis labels"
                )
                axis.clear()
                try:
                    result = build_ordered_phase_boundaries(
                        frame,
                        expression_column=expression_column,
                        clean_reference_label=clean_reference or "clean reference",
                        ordering_temperature_k=500.0,
                        ratio_bounds=ratio_bounds,
                    )
                    plot_ordered_phase_boundaries(
                        result,
                        temperature_values=np.linspace(
                            float(temperature_min.get()),
                            float(temperature_max.get()),
                            121,
                        ),
                        ax=axis,
                        title=self.nodes[node_id].name,
                        plot_label_fontsize=plot_label_size,
                        legend_fontsize=legend_size,
                        tick_fontsize=tick_size,
                        axis_label_fontsize=axis_label_size,
                        displayed_ratio=displayed_ratio,
                    )
                    summary_text = (
                        f"{len(frame):,} candidate functions · "
                        f"{len(result.phase_order):,} ordered stable phases · "
                        f"{len(result.boundaries):,} adjacent boundaries"
                    )
                except ValueError as exc:
                    if "boundaries cross" not in str(exc):
                        raise
                    clean = {column: np.nan for column in frame.columns}
                    clean["Name"] = clean_reference or "clean reference"
                    clean[expression_column] = 0
                    robust_frame = pd.concat(
                        [pd.DataFrame([clean]), frame], ignore_index=True
                    )
                    robust = build_h2_h2o_temperature_phase_diagram(
                        robust_frame,
                        expression_column=expression_column,
                        source_ratio_symbol="p_H2_over_p_H2O",
                        ratio_log10_bounds=(
                            float(np.log10(ratio_bounds[0])),
                            float(np.log10(ratio_bounds[1])),
                        ),
                        temperature_bounds_k=(
                            float(temperature_min.get()),
                            float(temperature_max.get()),
                        ),
                    )
                    plot_h2_h2o_temperature_phase_diagram(
                        robust,
                        ax=axis,
                        title=self.nodes[node_id].name,
                    )
                    axis.set_ylabel(
                        r"$p(H_2O)/p(H_2)$"
                        if displayed_ratio == "h2o_over_h2"
                        else r"$p(H_2)/p(H_2O)$",
                        fontsize=axis_label_size,
                    )
                    axis.set_xlabel("Temperature (K)", fontsize=axis_label_size)
                    axis.set_title(self.nodes[node_id].name, fontsize=plot_label_size)
                    axis.tick_params(axis="both", labelsize=tick_size)
                    legend = axis.get_legend()
                    if legend is not None:
                        for text in legend.get_texts():
                            text.set_fontsize(legend_size)
                    summary_text = (
                        f"{len(frame):,} candidate functions · robust lower envelope"
                    )
                figure.subplots_adjust(left=0.1, right=0.97, bottom=0.1, top=0.92)
                canvas.draw_idle()
                summary.set(summary_text)
                self.status.set(
                    "Created H2/H2O vs temperature phase diagram; DataFrame unchanged"
                )
                save_graph_button.configure(state="normal")
            except Exception as exc:
                summary.set(f"Could not create diagram: {exc}")
                messagebox.showerror(
                    "Could not create phase diagram", str(exc), parent=window
                )

        ttk.Button(range_row, text="Create diagram", command=redraw).pack(side="left")

        def save_graph_node() -> None:
            node_id = selected_node_id()
            self._save_graph_node(
                graph_type="phase_temperature",
                source_nodes=[node_id],
                config={
                    "node_id": node_id,
                    "expression": expression_selection.get(),
                    "legend_label": legend_label_selection.get(),
                    "clean_reference": clean_reference_selection.get(),
                    "temperature_min": temperature_min.get(),
                    "temperature_max": temperature_max.get(),
                    "ratio_log_min": ratio_log_min.get(),
                    "ratio_log_max": ratio_log_max.get(),
                    "displayed_ratio": ratio_labels[
                        ratio_display_selection.get()
                    ],
                    "font_sizes": {
                        name: int(variable.get())
                        for name, variable in font_sizes.items()
                    },
                },
                suggested_name=f"Phase diagram · {self.nodes[node_id].name}",
            )

        save_graph_button = ttk.Button(
            range_row,
            text="Save graph as node",
            command=save_graph_node,
            state="disabled",
        )
        save_graph_button.pack(side="left", padx=6)
        ttk.Button(range_row, text="Close", command=window.destroy).pack(side="right")
        ttk.Label(controls, textvariable=summary).grid(
            row=5, column=0, columnspan=6, sticky="w", pady=(6, 0)
        )
        for column in range(6):
            controls.columnconfigure(column, weight=1 if column in {1, 2, 4, 5} else 0)
        node_selector.bind("<<ComboboxSelected>>", refresh_columns)

        def cleanup(event: tk.Event[Any]) -> None:
            if event.widget is window and window in self._phase_diagram_windows:
                self._phase_diagram_windows.remove(window)

        window.bind("<Destroy>", cleanup, add=True)
        self._last_phase_diagram_controls = {
            "window": window,
            "node_selector": node_selector,
            "expression_selector": expression_selector,
            "legend_label_selector": legend_label_selector,
            "clean_reference_selector": clean_reference_selector,
            "node_selection": node_selection,
            "expression_selection": expression_selection,
            "legend_label_selection": legend_label_selection,
            "clean_reference_selection": clean_reference_selection,
            "ratio_display_selection": ratio_display_selection,
            "temperature_min": temperature_min,
            "temperature_max": temperature_max,
            "ratio_log_min": ratio_log_min,
            "ratio_log_max": ratio_log_max,
            "summary": summary,
            "axis": axis,
            "redraw": redraw,
            "font_sizes": font_sizes,
            "save_graph_node": save_graph_node,
        }
        refresh_columns()
        if saved_config:
            expression = str(saved_config.get("expression", ""))
            legend_label = str(saved_config.get("legend_label", ""))
            clean_reference = str(saved_config.get("clean_reference", ""))
            if expression in expression_selector["values"]:
                expression_selection.set(expression)
            if legend_label in legend_label_selector["values"]:
                legend_label_selection.set(legend_label)
            if clean_reference in clean_reference_selector["values"]:
                clean_reference_selection.set(clean_reference)
            redraw()
        return window


    def open_fixed_temperature_phase_diagram(
        self,
        *,
        initial_node_id: str | None = None,
        saved_config: dict[str, Any] | None = None,
    ) -> tk.Toplevel | None:
        """Open a Chapter 3-style stacked phase diagram at fixed temperature."""
        saved_config = dict(saved_config or {})
        configured_panels = saved_config.get("panels", [])
        configured_first_node = (
            str(configured_panels[0].get("node_id"))
            if isinstance(configured_panels, list)
            and configured_panels
            and isinstance(configured_panels[0], dict)
            else None
        )
        available = [
            node_id
            for node_id in self._dataframe_node_ids()
            if not self.frames[node_id].empty
        ]
        if not available:
            self.status.set("No evaluated DataFrame node is available for a phase diagram")
            return None
        try:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure
        except Exception as exc:
            messagebox.showerror(
                "Could not open fixed-temperature phase diagram", str(exc), parent=self.root
            )
            return None

        active = (
            configured_first_node
            if configured_first_node in available
            else initial_node_id
            if initial_node_id in available
            else self.selected_node
            if self.selected_node in available
            else available[0]
        )
        labels = {
            node_id: f"{self.nodes[node_id].name}  [{node_id}]" for node_id in available
        }
        label_to_node = {label: node_id for node_id, label in labels.items()}
        window = tk.Toplevel(self.root)
        window.title("Fixed Temperature phase diagram")
        window.geometry("1120x820")
        window.minsize(860, 620)
        self._phase_diagram_windows.append(window)

        controls = ttk.Frame(window, padding=10)
        controls.pack(fill="x")
        panel_rows = ttk.Frame(controls)
        panel_rows.grid(row=0, column=0, columnspan=8, sticky="ew")
        temperature = tk.StringVar(value=str(saved_config.get("temperature", "500")))
        ratio_log_min = tk.StringVar(value=str(saved_config.get("ratio_log_min", "-8")))
        ratio_log_max = tk.StringVar(value=str(saved_config.get("ratio_log_max", "0")))
        conversion_one = tk.StringVar(value=str(saved_config.get("conversion_one", "1")))
        conversion_two = tk.StringVar(value=str(saved_config.get("conversion_two", "10")))
        color_column = tk.StringVar(value=str(saved_config.get("color_column", "alloy_percent")))
        configured_colors = saved_config.get("colors", [])
        colors = (
            [str(color) for color in configured_colors]
            if isinstance(configured_colors, list) and len(configured_colors) == 3
            else ["#0072B2", "#F0F0F0", "#D55E00"]
        )
        font_sizes = _new_plot_font_variables()
        for name, value in saved_config.get("font_sizes", {}).items():
            if name in font_sizes:
                font_sizes[name].set(int(value))
        summary = tk.StringVar(value="Choose one or more nodes and create the diagram")
        rows: list[dict[str, Any]] = []

        def preferred(columns: list[str], requested: str, fallbacks: tuple[str, ...]) -> str:
            if requested in columns:
                return requested
            return next((column for column in fallbacks if column in columns), columns[-1])

        def refresh_row(row: dict[str, Any]) -> None:
            node_id = label_to_node[row["node_value"].get()]
            columns = [str(column) for column in self.frames[node_id].columns]
            row["expression"].configure(values=columns)
            row["expression_value"].set(
                preferred(
                    columns,
                    row["expression_value"].get(),
                    (
                        "phase_expression",
                        "phase_expression_eV_per_A2",
                        "surface_alloying_free_energy_symbolic_eV_per_A2",
                        "surface_alloying_energy_eV_per_A2",
                    ),
                )
            )
            row["label"].configure(values=columns)
            row["label_value"].set(
                preferred(
                    columns,
                    row["label_value"].get(),
                    ("alloy_percent", "Monolayer_alloy", "Name"),
                )
            )
            first_columns = [str(column) for column in self.frames[label_to_node[rows[0]["node_value"].get()]].columns]
            color_selector.configure(values=first_columns)
            color_column.set(
                preferred(first_columns, color_column.get(), ("alloy_percent", "Monolayer_alloy"))
            )

        def add_panel(node_id: str | None = None) -> None:
            if len(rows) >= 10:
                return
            chosen = node_id if node_id in available else active
            line = ttk.Frame(panel_rows)
            line.pack(fill="x", pady=2)
            node_value = tk.StringVar(value=labels[chosen])
            expression_value = tk.StringVar()
            label_value = tk.StringVar()
            ttk.Label(line, text=f"Panel {len(rows) + 1}:", width=8).pack(side="left")
            node_selector = ttk.Combobox(
                line, textvariable=node_value, values=list(labels.values()),
                state="readonly", width=40,
            )
            node_selector.pack(side="left", padx=(0, 5))
            expression_selector = ttk.Combobox(
                line, textvariable=expression_value, state="readonly", width=34
            )
            expression_selector.pack(side="left", padx=5)
            label_selector = ttk.Combobox(
                line, textvariable=label_value, state="readonly", width=20
            )
            label_selector.pack(side="left", padx=5)
            row = {
                "frame": line,
                "node": node_selector,
                "node_value": node_value,
                "expression": expression_selector,
                "expression_value": expression_value,
                "label": label_selector,
                "label_value": label_value,
            }
            rows.append(row)
            node_selector.bind("<<ComboboxSelected>>", lambda _event, item=row: refresh_row(item))
            refresh_row(row)
            add_button.configure(state="disabled" if len(rows) >= 10 else "normal")

        options = ttk.Frame(controls)
        options.grid(row=1, column=0, columnspan=8, sticky="ew", pady=(8, 0))
        ttk.Label(options, text="Temperature (K):").pack(side="left")
        ttk.Entry(options, textvariable=temperature, width=7).pack(side="left", padx=(4, 12))
        ttk.Label(options, text="log10[p(H2O)/p(H2)]:").pack(side="left")
        ttk.Entry(options, textvariable=ratio_log_min, width=7).pack(side="left", padx=(4, 2))
        ttk.Label(options, text="to").pack(side="left")
        ttk.Entry(options, textvariable=ratio_log_max, width=7).pack(side="left", padx=(2, 12))
        ttk.Label(options, text="CO2 conversion lines (%):").pack(side="left")
        ttk.Entry(options, textvariable=conversion_one, width=6).pack(side="left", padx=(4, 2))
        ttk.Entry(options, textvariable=conversion_two, width=6).pack(side="left", padx=2)

        color_row = ttk.Frame(controls)
        color_row.grid(row=2, column=0, columnspan=8, sticky="ew", pady=(8, 0))
        ttk.Label(color_row, text="Color values:").pack(side="left")
        color_selector = ttk.Combobox(
            color_row, textvariable=color_column, state="readonly", width=28
        )
        color_selector.pack(side="left", padx=(4, 12))
        color_buttons: list[tk.Button] = []

        def choose_color(index: int) -> None:
            selected = colorchooser.askcolor(colors[index], parent=window)[1]
            if selected:
                colors[index] = selected
                color_buttons[index].configure(background=selected)

        for index, name in enumerate(("Low", "Middle", "High")):
            ttk.Label(color_row, text=f"{name}:").pack(side="left", padx=(5, 2))
            button = tk.Button(
                color_row, width=3, background=colors[index],
                command=lambda position=index: choose_color(position),
            )
            button.pack(side="left")
            color_buttons.append(button)

        font_row = ttk.Frame(controls)
        font_row.grid(row=3, column=0, columnspan=8, sticky="w", pady=(8, 0))
        _add_plot_font_controls(font_row, font_sizes)

        figure = Figure(figsize=(10.5, 6.6), dpi=100)
        figure_frame = ttk.Frame(window)
        figure_frame.pack(fill="both", expand=True, padx=10, pady=(4, 10))
        canvas = FigureCanvasTkAgg(figure, master=figure_frame)
        canvas.get_tk_widget().pack(fill="both", expand=True)

        def redraw() -> None:
            nonlocal figure, canvas
            try:
                panels: dict[str, Any] = {}
                for position, row in enumerate(rows, start=1):
                    node_id = label_to_node[row["node_value"].get()]
                    frame = self.frames[node_id]
                    panel_name = self.nodes[node_id].name
                    if panel_name in panels:
                        panel_name = f"{panel_name} ({position})"
                    panels[panel_name] = build_fixed_temperature_phase_intervals(
                        frame,
                        expression_column=row["expression_value"].get(),
                        label_column=row["label_value"].get(),
                        color_column=color_column.get(),
                        temperature_k=float(temperature.get()),
                        displayed_ratio_bounds=(
                            10.0 ** float(ratio_log_min.get()),
                            10.0 ** float(ratio_log_max.get()),
                        ),
                        clean_reference_label="clean reference",
                    )
                updated_figure, _ = plot_fixed_temperature_phase_diagram(
                    panels,
                    colors=tuple(colors),
                    co2_conversion_percentages=(
                        float(conversion_one.get()), float(conversion_two.get())
                    ),
                    plot_label_fontsize=_plot_font_size(
                        font_sizes["plot_labels"], "Plot labels"
                    ),
                    legend_fontsize=_plot_font_size(
                        font_sizes["legend"], "Legend"
                    ),
                    tick_fontsize=_plot_font_size(
                        font_sizes["ticks"], "X/Y ticks"
                    ),
                    axis_label_fontsize=_plot_font_size(
                        font_sizes["axis_labels"], "Axis labels"
                    ),
                )
                from matplotlib import pyplot as plt
                canvas.get_tk_widget().destroy()
                plt.close(figure)
                figure = updated_figure
                canvas = FigureCanvasTkAgg(figure, master=figure_frame)
                canvas.get_tk_widget().pack(fill="both", expand=True)
                canvas.draw_idle()
                if self._last_fixed_temperature_controls is not None:
                    self._last_fixed_temperature_controls["figure"] = figure
                summary.set(
                    f"{len(panels)} panel(s) · {float(temperature.get()):g} K · "
                    f"shared {color_column.get()} colormap"
                )
                self.status.set("Created fixed-temperature phase diagram; DataFrames unchanged")
                save_graph_button.configure(state="normal")
            except Exception as exc:
                summary.set(f"Could not create diagram: {exc}")
                messagebox.showerror(
                    "Could not create fixed-temperature phase diagram", str(exc), parent=window
                )

        actions = ttk.Frame(controls)
        actions.grid(row=4, column=0, columnspan=8, sticky="ew", pady=(8, 0))
        add_button = ttk.Button(actions, text="Add node", command=add_panel)
        add_button.pack(side="left")

        def save_graph_node() -> None:
            panels = [
                {
                    "node_id": label_to_node[row["node_value"].get()],
                    "expression": row["expression_value"].get(),
                    "label": row["label_value"].get(),
                }
                for row in rows
            ]
            self._save_graph_node(
                graph_type="phase_fixed_temperature",
                source_nodes=[str(panel["node_id"]) for panel in panels],
                config={
                    "panels": panels,
                    "temperature": temperature.get(),
                    "ratio_log_min": ratio_log_min.get(),
                    "ratio_log_max": ratio_log_max.get(),
                    "conversion_one": conversion_one.get(),
                    "conversion_two": conversion_two.get(),
                    "color_column": color_column.get(),
                    "colors": list(colors),
                    "font_sizes": {
                        name: int(variable.get())
                        for name, variable in font_sizes.items()
                    },
                },
                suggested_name=f"Fixed-T phase diagram · {temperature.get()} K",
            )

        save_graph_button = ttk.Button(
            actions,
            text="Save graph as node",
            command=save_graph_node,
            state="disabled",
        )
        save_graph_button.pack(side="left", padx=6)
        ttk.Button(actions, text="Create diagram", command=redraw).pack(side="left", padx=6)
        ttk.Button(actions, text="Close", command=window.destroy).pack(side="right")
        ttk.Label(controls, textvariable=summary).grid(
            row=5, column=0, columnspan=8, sticky="w", pady=(6, 0)
        )
        valid_panels = [
            panel
            for panel in configured_panels
            if isinstance(panel, dict) and panel.get("node_id") in available
        ]
        if valid_panels:
            for panel in valid_panels[:10]:
                add_panel(str(panel["node_id"]))
                row = rows[-1]
                expression = str(panel.get("expression", ""))
                label = str(panel.get("label", ""))
                if expression in row["expression"]["values"]:
                    row["expression_value"].set(expression)
                if label in row["label"]["values"]:
                    row["label_value"].set(label)
        else:
            add_panel(active)

        def cleanup(event: tk.Event[Any]) -> None:
            if event.widget is window and window in self._phase_diagram_windows:
                self._phase_diagram_windows.remove(window)

        window.bind("<Destroy>", cleanup, add=True)
        self._last_fixed_temperature_controls = {
            "window": window,
            "rows": rows,
            "add_node": add_panel,
            "add_button": add_button,
            "temperature": temperature,
            "ratio_log_min": ratio_log_min,
            "ratio_log_max": ratio_log_max,
            "conversion_one": conversion_one,
            "conversion_two": conversion_two,
            "color_column": color_column,
            "colors": colors,
            "color_buttons": color_buttons,
            "font_sizes": font_sizes,
            "summary": summary,
            "redraw": redraw,
            "save_graph_node": save_graph_node,
        }
        if saved_config:
            redraw()
        return window

    @staticmethod
    def _regression_columns(frame: pd.DataFrame) -> list[str]:
        """Return columns containing at least two finite numerical values."""
        columns: list[str] = []
        for column in frame.select_dtypes(include="number").columns:
            values = pd.to_numeric(frame[column], errors="coerce")
            finite_count = int(np.isfinite(values.to_numpy(dtype=float)).sum())
            if finite_count >= 2:
                columns.append(str(column))
        return columns

    def _show_schema(self, frame: pd.DataFrame) -> None:
        lines = [f"Rows: {len(frame):,}\nColumns: {len(frame.columns):,}\nIndex: {frame.index.names}\n"]
        for column in frame.columns:
            lines.append(f"{column}: {frame[column].dtype} · missing {int(frame[column].isna().sum()):,}")
        self._set_text(self.schema_text, "\n".join(lines))

    def _show_audit(self, summary: OperationSummary, preview: bool = False) -> None:
        text = ("PREVIEW — not applied\n" if preview else "APPLIED\n") + f"Input rows: {summary.input_rows}\nOutput rows: {summary.output_rows:,}\nAdded: {list(summary.added_columns)}\nRemoved: {list(summary.removed_columns)}\nModified: {list(summary.modified_columns)}"
        self._set_text(self.audit, text)

    def _show_history(self) -> None:
        lines = []
        for edge in self.edges.values():
            summary = self.summaries.get(edge.id)
            state = f"{summary.input_rows} → {summary.output_rows}" if summary else "not evaluated"
            lines.append(f"{edge.label} [{edge.operation}] · {state}")
        self._set_text(self.history_text, "\n".join(lines))

    def rename_selected(self) -> None:
        if not self.selected_node:
            return
        node = self.nodes[self.selected_node]
        name = simpledialog.askstring(
            "Rename DataFrame", "DataFrame name:", initialvalue=node.name, parent=self.root
        )
        if name and name.strip():
            self.nodes[node.id] = replace(node, name=name.strip())
            self.select_node(node.id)
            self._refresh()

    def choose_visible_columns(self) -> None:
        if not self.selected_node or self.selected_node not in self.frames:
            return
        node = self.nodes[self.selected_node]
        frame = self.frames[node.id]
        dialog = tk.Toplevel(self.root)
        dialog.title("Visible columns")
        dialog.geometry("520x620")
        ttk.Label(
            dialog,
            text="Choose columns shown for this node. This does not delete stored data.",
            wraplength=480,
            padding=10,
        ).pack(anchor="w")
        listing = tk.Listbox(dialog, selectmode="multiple", exportselection=False)
        listing.pack(fill="both", expand=True, padx=10)
        selected = set(node.display_columns or self._default_display_columns(frame))
        for index, column in enumerate(frame.columns):
            listing.insert("end", str(column))
            if str(column) in selected:
                listing.selection_set(index)

        def apply() -> None:
            columns = tuple(str(frame.columns[int(index)]) for index in listing.curselection())
            self.nodes[node.id] = replace(node, display_columns=columns)
            dialog.destroy()
            self.select_node(node.id)
            self._refresh()

        buttons = ttk.Frame(dialog, padding=10)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Show selected", command=apply).pack(side="right")
        ttk.Button(
            buttons,
            text="Show all",
            command=lambda: (
                self.nodes.__setitem__(
                    node.id,
                    replace(node, display_columns=tuple(str(c) for c in frame.columns)),
                ),
                dialog.destroy(),
                self.select_node(node.id),
                self._refresh(),
            ),
        ).pack(side="right", padx=6)
        dialog.transient(self.root)
        dialog.grab_set()

    @staticmethod
    def _default_display_columns(frame: pd.DataFrame) -> tuple[str, ...]:
        preferred = (
            "Name",
            "Formula",
            "E",
            "fmax",
            "natoms",
            "Cu",
            "Ni",
            "Zn",
            "Ga",
            "O",
            "H",
            "C",
            "N",
            "evaluation_status",
            "evaluation_filter_reasons",
            "Path",
            "struc",
        )
        chosen = tuple(column for column in preferred if column in frame.columns)
        return chosen or tuple(str(column) for column in frame.columns[:20])

    @staticmethod
    def _visible_frame(node: DataFrameNode, frame: pd.DataFrame) -> pd.DataFrame:
        columns = DataFrameWorkbench._unique_columns(
            column for column in node.display_columns if column in frame.columns
        )
        return frame.loc[:, columns] if columns else frame

    @staticmethod
    def _unique_columns(columns: Any) -> tuple[str, ...]:
        """Return column labels once, preserving their current display order."""
        return tuple(dict.fromkeys(str(column) for column in columns))

    def export_selected(self) -> None:
        if not self.selected_node or self.selected_node not in self.frames:
            messagebox.showinfo(
                "Select a result", "Select an evaluated DataFrame first.", parent=self.root
            )
            return
        name = filedialog.asksaveasfilename(
            initialdir=str(Path.cwd()),
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv"), ("Parquet", "*.parquet"), ("JSON", "*.json")],
        )
        if not name:
            return
        target = Path(name)
        frame = self.frames[self.selected_node]
        if target.suffix.lower() == ".parquet":
            frame.to_parquet(target, index=False)
        elif target.suffix.lower() == ".json":
            frame.to_json(target, orient="table", indent=2)
        else:
            frame.to_csv(target, index=False)
        self.status.set(f"Exported {len(frame):,} rows to {target.name}")

    def export_visible_table(self) -> None:
        frame = self._table_rendered_frame
        if frame is None:
            messagebox.showinfo(
                "No visible table", "Select an evaluated DataFrame first.", parent=self.root
            )
            return
        name = filedialog.asksaveasfilename(
            initialdir=str(Path.cwd()),
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv"), ("TSV", "*.tsv"), ("JSON", "*.json")],
        )
        if not name:
            return
        target = Path(name)
        if target.suffix.lower() == ".json":
            frame.to_json(target, orient="table", indent=2)
        elif target.suffix.lower() == ".tsv":
            frame.to_csv(target, sep="\t", index=False)
        else:
            frame.to_csv(target, index=False)
        self.status.set(f"Exported {len(frame):,} visible rows to {target.name}")

    @staticmethod
    def _set_text(widget: tk.Text, value: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", value)
        widget.configure(state="disabled")

    def save_project(self, save_as: bool = False) -> None:
        target = self.project_path
        if target is None or save_as:
            name = filedialog.asksaveasfilename(initialdir=str(Path.cwd()), defaultextension=".onepiece-workbench.json", filetypes=[("OnePiece Workbench", "*.json")])
            if not name:
                return
            target = Path(name).resolve()
        data_path = target.with_suffix(".h5")
        payload = graph_to_dict(self.nodes, self.edges)
        produced_nodes = {edge.target_node for edge in self.edges.values()}
        root_nodes = tuple(node_id for node_id in self.nodes if node_id not in produced_nodes)
        missing_roots = [node_id for node_id in root_nodes if node_id not in self.frames]
        if missing_roots:
            messagebox.showerror(
                "Could not save project",
                f"Source DataFrames are missing: {missing_roots}",
                parent=self.root,
            )
            return
        if self.selected_node in self.nodes:
            payload["selected_node"] = self.selected_node
        payload["data_file"] = data_path.name
        payload["snapshot_nodes"] = list(root_nodes)
        payload["materialization_policy"] = "roots_only_run_all"
        payload["view_preferences"] = {"column_widths": self._column_widths}
        _write_snapshot_hdf(
            data_path,
            {node_id: self.frames[node_id] for node_id in root_nodes},
        )
        payload["data_sha256"] = hashlib.sha256(data_path.read_bytes()).hexdigest()
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self.project_path = target
        self.status.set(f"Saved {target.name} and {data_path.name}")

    def open_project(self) -> None:
        name = filedialog.askopenfilename(initialdir=str(Path.cwd()), filetypes=[("OnePiece Workbench", "*.json")])
        if not name:
            return
        self.open_project_path(Path(name))

    def open_project_path(self, path: Path) -> None:
        """Open a workbench project selected in the UI or supplied by the CLI."""
        path = path.expanduser().resolve()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("format") != "onepiece-dataframe-workbench-v1":
                raise ValueError("Not a OnePiece DataFrame Workbench project")
            data_path = path.parent / payload["data_file"]
            if hashlib.sha256(data_path.read_bytes()).hexdigest() != payload["data_sha256"]:
                raise ValueError("Project HDF checksum mismatch")
            nodes = {
                item["id"]: DataFrameNode(
                    **{
                        **item,
                        "display_columns": self._unique_columns(
                            item.get("display_columns", ())
                        ),
                    }
                )
                for item in payload["nodes"]
            }
            edges = {item["id"]: TransformationEdge(**{**item, "source_nodes": tuple(item["source_nodes"])}) for item in payload["edges"]}
            saved_nodes = tuple(payload.get("snapshot_nodes", ())) or tuple(nodes)
            unknown_saved_nodes = sorted(set(saved_nodes) - set(nodes))
            if unknown_saved_nodes:
                raise ValueError(
                    f"Project HDF declares unknown nodes: {unknown_saved_nodes}"
                )
            frames = LazySnapshotFrames(data_path, saved_nodes)
            view_preferences = payload.get("view_preferences", {})
            column_widths = view_preferences.get("column_widths", {})
            if not isinstance(column_widths, dict):
                column_widths = {}
        except Exception as exc:
            messagebox.showerror("Could not open project", str(exc), parent=self.root)
            return
        self.nodes, self.edges, self.frames = nodes, edges, frames
        self._graph_gallery_images.clear()
        self._column_widths = {
            str(node_id): {
                str(column): int(width)
                for column, width in widths.items()
                if isinstance(width, (int, float))
            }
            for node_id, widths in column_widths.items()
            if isinstance(widths, dict)
        }
        self.summaries.clear()
        self._trusted_python_edges.clear()
        self._counter = max(
            (
                int(identifier.rsplit("_", 1)[-1])
                for identifier in (*nodes, *edges)
                if identifier.rsplit("_", 1)[-1].isdigit()
            ),
            default=0,
        )
        self.project_path = path
        initial_node = str(payload.get("selected_node", ""))
        if initial_node not in frames:
            initial_node = next(iter(frames), next(iter(nodes)))
        self.select_node(initial_node)
        self._refresh()
        self.root.after_idle(lambda: self._center_graph_on_node(initial_node))
        pending = len(nodes) - len(frames)
        self.status.set(
            f"Opened {path.name}: {len(frames)} source DataFrame(s) loaded; "
            f"{pending} derived DataFrame(s) await Run all"
        )

    def _id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}_{self._counter}"


def run_dataframe_workbench(
    path: str | None = None,
    *,
    root: Any | None = None,
    splash: Any | None = None,
    run_all_on_startup: bool = False,
) -> int:
    if root is None:
        root = tk.Tk()
    if splash is None:
        splash = TkStartupSplash(root, message="Loading DataFrame workbench…")
    try:
        app = DataFrameWorkbench(root, path)
    except Exception:
        root.destroy()
        raise

    revealed = False

    def reveal_workbench(_succeeded: bool = True) -> None:
        nonlocal revealed
        if revealed:
            return
        revealed = True
        if app._progress_window is not None:
            try:
                app._progress_window.destroy()
            except tk.TclError:
                pass
            app._progress_window = None
        splash.close()
        activate_tk_window(root)

    is_workspace = bool(
        path and Path(path).name.endswith(".onepiece-workbench.json")
    )
    if run_all_on_startup and is_workspace and app.edges:
        if hasattr(splash, "set_message"):
            splash.set_message(
                f"Running {len(app.edges)} workspace transformations…"
            )
        def show_graph_progress(position: int, total: int, name: str) -> None:
            if hasattr(splash, "set_message"):
                splash.set_message(
                    f"Rendering graph {position}/{total}: {name}"
                )

        app.run_all(
            completion_callback=reveal_workbench,
            graph_progress_callback=show_graph_progress,
        )
    else:
        reveal_workbench()
    root.mainloop()
    return 0
