from __future__ import annotations

import json
import queue
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from onepiece.atomic_tables import (
    aggregate_atomic_properties,
    build_atomic_table,
    compare_atomic_reference,
    derive_atomic_properties,
)
from onepiece.nodes import (
    ADSORPTION_ENERGY_EXAMPLE,
    SURFACE_REFERENCE_EXAMPLE,
    GraphEdge,
    GraphNode,
    NodeGraph,
    builtin_node_registry,
    execute_graph,
    preview_python_transform,
    python_code_sha256,
)
from onepiece.nodes.specs import NodeResult
from onepiece.row_identity import ROW_UID_COLUMN
from onepiece_studio.branding import (
    TkStartupSplash,
    activate_tk_window,
    apply_tk_application_identity,
    apply_tk_window_icon,
)
from onepiece_studio.desktop_project import (
    DesktopProject,
    SourceDescriptor,
    load_desktop_project,
    load_project_frames,
    load_project_managed_tables,
    load_source_frame,
    save_desktop_project,
)

NODE_WIDTH = 190
NODE_HEIGHT = 76
PAGE_SIZE = 100


class DesktopApp:
    def __init__(
        self, root: Any, *, initial_path: str | None = None, initial_key: str = "df"
    ) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.ttk = ttk
        self.root = root
        apply_tk_application_identity(self.root)
        apply_tk_window_icon(self.root)
        self.root.geometry("1400x850")
        self.root.minsize(1050, 650)

        self.registry = builtin_node_registry()
        self.nodes: dict[str, GraphNode] = {}
        self.edges: list[GraphEdge] = []
        self.sources: dict[str, SourceDescriptor] = {}
        self.source_frames: dict[str, pd.DataFrame] = {}
        self.node_results: dict[str, NodeResult] = {}
        self.managed_tables: dict[str, pd.DataFrame] = {}
        self.managed_table_kinds: dict[str, str] = {}
        self.operation_history: list[dict[str, Any]] = []
        self.selected_node_id: str | None = None
        self.current_project_path: Path | None = None
        self._workspace_dirty = False
        self.current_table: pd.DataFrame | None = None
        self.current_page = 0
        self._drag_state: tuple[str, float, float] | None = None
        self._parameter_vars: dict[str, Any] = {}
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="onepiece-studio")
        self._worker_events: queue.Queue[tuple[int, str, Any]] = queue.Queue()
        self._active_future: Future[Any] | None = None
        self._execution_generation = 0
        self._trusted_python_hashes: set[str] = set()
        self._output_by_node: dict[str, str] = {}
        self._python_editor: Any | None = None
        self._python_code_text: Any | None = None
        self._python_preview_text: Any | None = None
        self._column_editor: Any | None = None
        self._column_output_var: Any | None = None
        self._column_expression_var: Any | None = None
        self._column_preview_text: Any | None = None
        self._column_source_node_id: str | None = None
        self._project_dialog: Any | None = None
        self._project_path_var: Any | None = None
        self._project_list: Any | None = None
        self._project_items: list[Path] = []
        self._table_row_positions: dict[str, int] = {}
        self.status_var = tk.StringVar(value="Ready")
        self.output_var = tk.StringVar(value="")
        self.page_var = tk.StringVar(value="No result")

        self._build_menu()
        self._build_layout()
        self._bind_shortcuts()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(100, self._poll_worker)

        if initial_path:
            self.root.after(10, lambda: self.open_dataset(Path(initial_path), key=initial_key))

    def _build_menu(self) -> None:
        from tkinter import Menu

        menu = Menu(self.root)
        file_menu = Menu(menu, tearoff=False)
        file_menu.add_command(
            label="Open dataset…", command=self.choose_dataset, accelerator="Ctrl+O"
        )
        file_menu.add_command(
            label="Crawl calculation folder…", command=self.choose_calculation_folder
        )
        file_menu.add_command(
            label="Crawl folder with charge summaries…",
            command=lambda: self.choose_calculation_folder(include_charge_summary=True),
        )
        file_menu.add_command(
            label="Crawl folder with DOS summaries…",
            command=lambda: self.choose_calculation_folder(include_dos_summary=True),
        )
        file_menu.add_command(
            label="Open project…", command=self.open_project, accelerator="Ctrl+Shift+O"
        )
        file_menu.add_command(label="Save project", command=self.save_project, accelerator="Ctrl+S")
        file_menu.add_command(
            label="Save project as…", command=lambda: self.save_project(save_as=True)
        )
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.close)
        menu.add_cascade(label="File", menu=file_menu)

        graph_menu = Menu(menu, tearoff=False)
        graph_menu.add_command(
            label="Add filter", command=lambda: self.add_transform("table.filter_split")
        )
        graph_menu.add_command(
            label="Add select columns", command=lambda: self.add_transform("table.select_columns")
        )
        graph_menu.add_command(
            label="Add formula", command=lambda: self.add_transform("table.formula")
        )
        graph_menu.add_command(
            label="Chapter 3 phase inputs",
            command=lambda: self.add_transform("workflow.oxide_buffered_inputs"),
        )
        graph_menu.add_command(
            label="Classify and enrich",
            command=lambda: self.add_transform("workflow.classify_enrich"),
        )
        graph_menu.add_command(
            label="Rename columns", command=lambda: self.add_transform("table.rename_columns")
        )
        graph_menu.add_separator()
        graph_menu.add_command(
            label="ASE descriptors", command=lambda: self.add_transform("descriptor.ase_basic")
        )
        graph_menu.add_command(
            label="Energy expression",
            command=lambda: self.add_transform("energy.linear_combination"),
        )
        graph_menu.add_command(
            label="Formation energy", command=lambda: self.add_transform("energy.formation")
        )
        graph_menu.add_command(
            label="Reaction energy", command=lambda: self.add_transform("energy.reaction")
        )
        graph_menu.add_command(
            label="Free-energy correction", command=lambda: self.add_transform("thermo.gibbs")
        )
        graph_menu.add_command(
            label="Adsorption + reservoirs",
            command=lambda: self.add_reservoir_recipe("energy.adsorption"),
        )
        graph_menu.add_command(
            label="Alloy formation + reservoirs",
            command=lambda: self.add_reservoir_recipe("energy.alloy_formation"),
        )
        graph_menu.add_command(
            label="Surface-alloy formation + reservoirs",
            command=lambda: self.add_reservoir_recipe("energy.surface_alloy"),
        )
        graph_menu.add_separator()
        graph_menu.add_command(label="Run graph", command=self.run_graph, accelerator="F5")
        graph_menu.add_command(label="Validate graph", command=self.validate_current_graph)
        graph_menu.add_command(label="Delete selected node", command=self.delete_selected_node)
        menu.add_cascade(label="Graph", menu=graph_menu)

        self.root.configure(menu=menu)

    def _build_layout(self) -> None:
        tk = self.tk
        ttk = self.ttk

        toolbar = ttk.Frame(self.root, padding=(6, 4))
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Open data", command=self.choose_dataset).pack(side="left")
        ttk.Button(toolbar, text="Open project", command=self.open_project).pack(
            side="left", padx=(4, 0)
        )
        ttk.Button(toolbar, text="Crawl folder", command=self.choose_calculation_folder).pack(
            side="left", padx=(4, 0)
        )
        self.run_button = ttk.Button(toolbar, text="Run graph", command=self.run_graph)
        self.run_button.pack(side="left", padx=(10, 0))
        ttk.Button(toolbar, text="Save", command=self.save_project).pack(side="left", padx=(6, 0))
        ttk.Label(toolbar, textvariable=self.status_var).pack(side="right")

        action_toolbar = ttk.Frame(self.root, padding=(6, 0, 6, 4))
        action_toolbar.pack(fill="x")
        ttk.Button(
            action_toolbar, text="+ Filter", command=lambda: self.add_transform("table.filter_split")
        ).pack(side="left")
        ttk.Button(
            action_toolbar, text="+ Columns", command=lambda: self.add_transform("table.select_columns")
        ).pack(side="left")
        ttk.Button(
            action_toolbar, text="+ Formula", command=lambda: self.add_transform("table.formula")
        ).pack(side="left")
        ttk.Button(
            action_toolbar, text="+ Column", command=self.open_column_operation_editor
        ).pack(side="left")
        ttk.Button(
            action_toolbar,
            text="+ Python",
            command=lambda: self.add_transform("table.python_transform", open_editor=True),
        ).pack(side="left")
        ttk.Button(
            action_toolbar,
            text="+ Phase inputs",
            command=lambda: self.add_transform("workflow.oxide_buffered_inputs"),
        ).pack(side="left")
        ttk.Button(
            action_toolbar,
            text="+ Classify",
            command=lambda: self.add_transform("workflow.classify_enrich"),
        ).pack(side="left")
        ttk.Button(
            action_toolbar, text="+ Rename", command=lambda: self.add_transform("table.rename_columns")
        ).pack(side="left")
        ttk.Button(
            action_toolbar, text="+ ASE", command=lambda: self.add_transform("descriptor.ase_basic")
        ).pack(side="left")
        ttk.Button(
            action_toolbar,
            text="+ Energy",
            command=lambda: self.add_transform("energy.linear_combination"),
        ).pack(side="left")
        ttk.Button(
            action_toolbar, text="+ Formation", command=lambda: self.add_transform("energy.formation")
        ).pack(side="left")
        ttk.Button(
            action_toolbar, text="+ Reaction", command=lambda: self.add_transform("energy.reaction")
        ).pack(side="left")
        ttk.Button(
            action_toolbar, text="+ Free G", command=lambda: self.add_transform("thermo.gibbs")
        ).pack(side="left")
        ttk.Button(
            action_toolbar,
            text="+ Adsorption",
            command=lambda: self.add_reservoir_recipe("energy.adsorption"),
        ).pack(side="left")
        ttk.Button(
            action_toolbar,
            text="+ Alloy",
            command=lambda: self.add_reservoir_recipe("energy.alloy_formation"),
        ).pack(side="left")
        ttk.Button(
            action_toolbar,
            text="+ Surface alloy",
            command=lambda: self.add_reservoir_recipe("energy.surface_alloy"),
        ).pack(side="left")
        outer = ttk.PanedWindow(self.root, orient="vertical")
        outer.pack(fill="both", expand=True)
        work = ttk.PanedWindow(outer, orient="horizontal")
        outer.add(work, weight=1)

        left = ttk.Frame(work, padding=6)
        work.add(left, weight=1)
        ttk.Label(left, text="Nodes", font=("TkDefaultFont", 11, "bold")).pack(anchor="w")
        self.node_list = tk.Listbox(left, exportselection=False, height=16)
        self.node_list.pack(fill="both", expand=True, pady=(6, 4))
        for label, _kind in (
            ("Filter / split", "table.filter_split"),
            ("Select columns", "table.select_columns"),
            ("Formula", "table.formula"),
            ("Python transformation", "table.python_transform"),
            ("Chapter 3 phase inputs", "workflow.oxide_buffered_inputs"),
            ("Classify and enrich", "workflow.classify_enrich"),
            ("Rename columns", "table.rename_columns"),
            ("ASE descriptors", "descriptor.ase_basic"),
            ("Energy expression", "energy.linear_combination"),
            ("Formation energy", "energy.formation"),
        ):
            self.node_list.insert("end", label)
            self.node_list.itemconfig("end", foreground="#25364a")
            self.node_list.bind("<Double-Button-1>", self._add_list_selection)
        self._node_kinds = [
            "table.filter_split",
            "table.select_columns",
            "table.formula",
            "table.python_transform",
            "workflow.oxide_buffered_inputs",
            "workflow.classify_enrich",
            "table.rename_columns",
            "descriptor.ase_basic",
            "energy.linear_combination",
            "energy.formation",
        ]
        ttk.Button(left, text="Add selected node", command=self._add_list_selection).pack(fill="x")
        ttk.Label(
            left, text="Select a graph node before adding a transformation.", wraplength=190
        ).pack(anchor="w", pady=(8, 0))

        centre = ttk.Frame(work)
        work.add(centre, weight=5)
        self.canvas = tk.Canvas(
            centre, background="#f5f6f8", highlightthickness=0, scrollregion=(0, 0, 3000, 2000)
        )
        xscroll = ttk.Scrollbar(centre, orient="horizontal", command=self.canvas.xview)
        yscroll = ttk.Scrollbar(centre, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=xscroll.set, yscrollcommand=yscroll.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        centre.rowconfigure(0, weight=1)
        centre.columnconfigure(0, weight=1)
        self.canvas.bind("<Button-1>", self._canvas_click)
        self.canvas.bind("<Double-Button-1>", self._canvas_double_click)
        self.canvas.bind("<B1-Motion>", self._canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._canvas_release)

        right = ttk.Frame(work, padding=6)
        work.add(right, weight=2)
        ttk.Label(right, text="Inspector", font=("TkDefaultFont", 11, "bold")).pack(anchor="w")
        self.inspector_title = ttk.Label(right, text="No node selected")
        self.inspector_title.pack(anchor="w", pady=(5, 8))
        self.parameter_frame = ttk.LabelFrame(right, text="Parameters", padding=6)
        self.parameter_frame.pack(fill="x")
        self.contract_text = tk.Text(right, height=12, wrap="word", state="disabled")
        self.contract_text.pack(fill="both", expand=True, pady=(8, 0))
        self.apply_parameters_button = ttk.Button(
            right, text="Apply parameters", command=self.apply_parameters
        )
        self.apply_parameters_button.pack(fill="x", pady=(6, 0))
        ttk.Button(right, text="Show result", command=self.show_selected_result).pack(
            fill="x", pady=(4, 0)
        )

        results = ttk.Frame(outer)
        outer.add(results, weight=1)
        result_toolbar = ttk.Frame(results, padding=(6, 4))
        result_toolbar.pack(fill="x")
        ttk.Label(result_toolbar, text="Output:").pack(side="left")
        self.output_combo = ttk.Combobox(
            result_toolbar, textvariable=self.output_var, state="readonly", width=42
        )
        self.output_combo.pack(side="left", padx=4)
        self.output_combo.bind("<<ComboboxSelected>>", self._output_selected)
        ttk.Label(result_toolbar, text="Workspace table:").pack(side="left", padx=(12, 0))
        self.managed_table_var = tk.StringVar(value="")
        self.managed_table_combo = ttk.Combobox(
            result_toolbar,
            textvariable=self.managed_table_var,
            state="readonly",
            width=24,
        )
        self.managed_table_combo.pack(side="left", padx=4)
        self.managed_table_combo.bind(
            "<<ComboboxSelected>>", self._managed_table_selected
        )
        ttk.Button(result_toolbar, text="Previous", command=lambda: self.change_page(-1)).pack(
            side="right"
        )
        ttk.Button(result_toolbar, text="Next", command=lambda: self.change_page(1)).pack(
            side="right", padx=4
        )
        ttk.Label(result_toolbar, textvariable=self.page_var).pack(side="right", padx=8)
        ttk.Label(result_toolbar, text="Double-click a row to open struc in ASE").pack(
            side="right", padx=8
        )

        self.result_notebook = ttk.Notebook(results)
        self.result_notebook.pack(fill="both", expand=True)
        table_tab = ttk.Frame(self.result_notebook)
        log_tab = ttk.Frame(self.result_notebook)
        self.result_notebook.add(table_tab, text="Table")
        self.result_notebook.add(log_tab, text="Execution log")
        self.table = ttk.Treeview(table_tab, show="headings")
        table_y = ttk.Scrollbar(table_tab, orient="vertical", command=self.table.yview)
        table_x = ttk.Scrollbar(table_tab, orient="horizontal", command=self.table.xview)
        self.table.configure(yscrollcommand=table_y.set, xscrollcommand=table_x.set)
        self.table.bind("<Double-Button-1>", self._table_row_double_clicked)
        self.table.grid(row=0, column=0, sticky="nsew")
        table_y.grid(row=0, column=1, sticky="ns")
        table_x.grid(row=1, column=0, sticky="ew")
        table_tab.rowconfigure(0, weight=1)
        table_tab.columnconfigure(0, weight=1)
        self.log = tk.Text(log_tab, wrap="word", state="disabled")
        self.log.pack(fill="both", expand=True)

    def _bind_shortcuts(self) -> None:
        self.root.bind_all("<Control-o>", lambda _event: self.choose_dataset())
        self.root.bind_all("<Control-Shift-O>", lambda _event: self.open_project())
        self.root.bind_all("<Control-s>", lambda _event: self.save_project())
        self.root.bind_all("<F5>", lambda _event: self.run_graph())
        self.root.bind_all("<Delete>", lambda _event: self.delete_selected_node())

    def choose_dataset(self) -> None:
        from tkinter import filedialog, simpledialog

        filename = filedialog.askopenfilename(
            title="Open OnePiece dataset",
            parent=self.root,
            initialdir=str(Path.cwd()),
            filetypes=[
                ("HDF datasets", "*.hdf"),
                ("HDF5 datasets", "*.h5"),
                ("Parquet datasets", "*.parquet"),
                ("Parquet datasets", "*.pq"),
                ("JSON datasets", "*.json"),
                ("CSV datasets", "*.csv"),
                ("TSV datasets", "*.tsv"),
                ("All files", "*"),
            ],
        )
        if not filename:
            return
        key = "df"
        if Path(filename).suffix.lower() in {".hdf", ".h5"}:
            key = (
                simpledialog.askstring("HDF key", "HDF key:", initialvalue="df", parent=self.root)
                or "df"
            )
        self.open_dataset(Path(filename), key=key)

    def open_dataset(
        self,
        path: Path,
        *,
        key: str = "df",
        include_charge_summary: bool = False,
        include_dos_summary: bool = False,
    ) -> None:
        from tkinter import messagebox

        if not self._confirm_workspace_replacement():
            return
        try:
            descriptor = SourceDescriptor(
                node_id="source",
                path=str(path.expanduser().resolve()),
                key=key,
                dataset_id=path.stem,
            )
            frame = load_source_frame(
                descriptor,
                include_charge_summary=include_charge_summary,
                include_dos_summary=include_dos_summary,
            )
        except Exception as exc:
            messagebox.showerror("Could not open dataset", str(exc), parent=self.root)
            return
        self._invalidate_execution()
        self._close_workspace_editors()
        self.nodes.clear()
        self.edges.clear()
        self.sources.clear()
        self.source_frames.clear()
        self.managed_tables.clear()
        self.managed_table_kinds.clear()
        self.operation_history.clear()
        self._refresh_managed_table_selector()
        self.node_results.clear()
        source_node = GraphNode(
            id=descriptor.node_id,
            kind="source.dataframe",
            parameters={"dataset_id": descriptor.dataset_id},
            label=path.name,
            x=80,
            y=90,
        )
        self.nodes[source_node.id] = source_node
        self.sources[source_node.id] = descriptor
        self.source_frames[source_node.id] = frame
        self.selected_node_id = source_node.id
        self.current_project_path = None
        self._workspace_dirty = False
        self._redraw_graph()
        self._populate_inspector()
        self._append_log(f"Loaded {path}: {len(frame):,} rows, {len(frame.columns):,} columns")
        self.run_graph()

    def choose_calculation_folder(
        self,
        *,
        include_charge_summary: bool = False,
        include_dos_summary: bool = False,
    ) -> None:
        from tkinter import filedialog

        folder = filedialog.askdirectory(
            title="Choose calculation root",
            parent=self.root,
            initialdir=str(Path.cwd()),
        )
        if folder:
            self.open_dataset(
                Path(folder),
                include_charge_summary=include_charge_summary,
                include_dos_summary=include_dos_summary,
            )

    def add_transform(self, kind: str, *, open_editor: bool = False) -> None:
        from tkinter import messagebox

        if not self.selected_node_id:
            messagebox.showinfo(
                "Select an input",
                "Select the node that should feed the new node.",
                parent=self.root,
            )
            return
        source = self.nodes[self.selected_node_id]
        target_spec = self.registry.get(kind)
        source_port = self._preferred_output(source.kind)
        if not target_spec.inputs:
            messagebox.showerror(
                "Invalid node", "This node does not accept a table input.", parent=self.root
            )
            return
        node_id = self._next_node_id(kind.split(".")[-1])
        parameters = {parameter.name: parameter.default for parameter in target_spec.parameters}
        if kind == "table.filter_split":
            parameters.update({"column": "Name", "operator": "contains", "value": ""})
        elif kind == "table.select_columns":
            columns = self._available_columns(self.selected_node_id, source_port)
            parameters["columns"] = columns[: min(8, len(columns))]
        elif kind == "table.formula":
            parameters.update({"expression": "E", "new_column": "derived_value"})
        elif kind == "table.python_transform":
            parameters.update(
                {
                    "code": SURFACE_REFERENCE_EXAMPLE,
                    "label": "Python transform",
                    "execution_policy": "manual_trusted",
                    "approved_code_sha256": "",
                }
            )
        elif kind == "table.rename_columns":
            parameters["renames"] = {}
        elif kind == "descriptor.ase_basic":
            columns = self._available_columns(self.selected_node_id, source_port)
            parameters["structure_column"] = next(
                (
                    column
                    for column in ("struc", "structure", "CONTCAR", "atoms")
                    if column in columns
                ),
                columns[0] if columns else "",
            )
        elif kind == "energy.linear_combination":
            columns = self._available_columns(self.selected_node_id, source_port)
            energy = next((column for column in ("E", "energy") if column in columns), "")
            parameters.update({"terms": {energy: 1.0} if energy else {}, "constant": 0.0})
        elif kind == "energy.formation":
            columns = self._available_columns(self.selected_node_id, source_port)
            parameters.update(
                {
                    "energy_column": next(
                        (column for column in ("E", "energy") if column in columns), ""
                    ),
                    "count_columns": {},
                    "reference_energies": {},
                }
            )
        elif kind == "energy.reaction":
            columns = self._available_columns(self.selected_node_id, source_port)
            energy_columns = [
                column
                for column in columns
                if str(column).startswith(("E", "G"))
            ]
            parameters.update(
                {
                    "terms": {column: coefficient for column, coefficient in zip(energy_columns[:2], (-1.0, 1.0), strict=False)},
                    "reference_scheme": "declared",
                }
            )
        elif kind == "thermo.gibbs":
            columns = self._available_columns(self.selected_node_id, source_port)
            parameters["energy_column"] = next(
                (column for column in ("E", "energy") if column in columns),
                columns[0] if columns else "E",
            )
        node = GraphNode(
            id=node_id,
            kind=kind,
            parameters=parameters,
            label=kind.split(".")[-1].replace("_", " ").title(),
            x=source.x + 260,
            y=source.y,
        )
        self.nodes[node_id] = node
        self.edges.append(GraphEdge(source.id, source_port, node_id, target_spec.inputs[0].name))
        self._workspace_dirty = True
        self.select_node(node_id)
        self.status_var.set("Graph changed — run to update results")
        if kind == "table.python_transform" and open_editor:
            self.open_python_editor()

    def add_reservoir_recipe(self, kind: str) -> None:
        from tkinter import messagebox

        if not self.selected_node_id:
            messagebox.showinfo("Select calculations", "Select a calculation table first.", parent=self.root)
            return
        if kind not in {
            "energy.adsorption",
            "energy.alloy_formation",
            "energy.surface_alloy",
        }:
            raise ValueError(f"Unsupported reservoir recipe: {kind}")
        source = self.nodes[self.selected_node_id]
        source_port = self._preferred_output(source.kind)
        columns = self._available_columns(source.id, source_port)
        energy_column = next(
            (column for column in ("E", "G_adsorbate_T", "energy") if column in columns),
            columns[0] if columns else "",
        )
        reservoir_id = self._next_node_id("reservoirs")
        recipe_id = self._next_node_id(kind.split(".")[-1])
        # Keep complete recipes in distinct visual lanes.  Previously every
        # recipe was drawn at the same coordinates, so later nodes covered the
        # earlier ones and a user could not reliably select either node.
        recipe_x = source.x + 300
        recipe_y = source.y
        reservoir_x = source.x
        reservoir_y = source.y + 150
        while any(
            (
                abs(node.x - recipe_x) < NODE_WIDTH
                and abs(node.y - recipe_y) < NODE_HEIGHT
            )
            or (
                abs(node.x - reservoir_x) < NODE_WIDTH
                and abs(node.y - reservoir_y) < NODE_HEIGHT
            )
            for node in self.nodes.values()
            if node.id != source.id
        ):
            recipe_y += 190
            reservoir_y += 190
        reservoir = GraphNode(
            id=reservoir_id,
            kind="source.reservoirs",
            parameters={"values": {}, "energy_basis": "electronic_E", "unit": "eV"},
            label="Declared reservoirs",
            x=reservoir_x,
            y=reservoir_y,
        )
        if kind == "energy.adsorption":
            surface_column = next(
                (
                    column
                    for column in (
                        "surface_reference_energy",
                        "clean_surface_energy",
                        "E_surface",
                    )
                    if column in columns
                ),
                "",
            )
            parameters = {
                "energy_column": energy_column,
                "surface_reference_column": surface_column,
                "stoichiometry": {},
                "output_column": "adsorption_energy",
                "energy_basis": "electronic_E",
                "missing_reservoir_policy": "mark",
            }
            label = "Adsorption energy"
        elif kind == "energy.alloy_formation":
            parameters = {
                "energy_column": energy_column,
                "count_columns": {},
                "normalization": "per_atom",
                "modifier_species": "",
                "output_column": "alloy_formation_energy",
                "energy_basis": "electronic_E",
                "missing_reservoir_policy": "mark",
            }
            label = "Alloy formation"
        else:
            parameters = {
                "energy_column": energy_column,
                "name_column": "Name",
                "reference_name_column": "surface_reference_name",
                "count_columns": {name: name for name in ("Cu", "Ni", "Zn", "Ga")},
                "output_column": "surface_alloy_formation_energy",
                "energy_basis": "electronic_E",
                "missing_reservoir_policy": "mark",
            }
            label = "Surface-alloy formation"
        recipe = GraphNode(
            id=recipe_id,
            kind=kind,
            parameters=parameters,
            label=label,
            x=recipe_x,
            y=recipe_y,
        )
        self.nodes[reservoir_id] = reservoir
        self.nodes[recipe_id] = recipe
        self.edges.extend(
            (
                GraphEdge(source.id, source_port, recipe_id, "calculations"),
                GraphEdge(reservoir_id, "reservoirs", recipe_id, "reservoirs"),
            )
        )
        self.node_results.clear()
        self._workspace_dirty = True
        self.select_node(reservoir_id)
        self.status_var.set(
            "Reservoir recipe added — define reservoir values, then configure and run the recipe"
        )

    def _add_list_selection(self, _event: Any = None) -> None:
        from tkinter import messagebox

        selection = self.node_list.curselection()
        if selection:
            self.add_transform(self._node_kinds[int(selection[0])])
            return
        messagebox.showinfo(
            "Select a node type",
            "Select a node type from the list before adding it.",
            parent=self.root,
        )

    def open_column_operation_editor(self) -> None:
        from tkinter import messagebox

        if not self.selected_node_id:
            messagebox.showinfo(
                "Select an input",
                "Select the node whose DataFrame should receive the new column.",
                parent=self.root,
            )
            return
        if self._column_editor is not None and self._column_editor.winfo_exists():
            self._column_editor.lift()
            return
        self._column_source_node_id = self.selected_node_id
        frame = self._selected_output_frame()
        columns = list(frame.columns) if frame is not None else []
        editor = self.tk.Toplevel(self.root)
        self._column_editor = editor
        editor.title("Column operation")
        editor.geometry("720x500")
        editor.transient(self.root)

        content = self.ttk.Frame(editor, padding=10)
        content.pack(fill="both", expand=True)
        self._column_output_var = self.tk.StringVar(value="new_column")
        self._column_expression_var = self.tk.StringVar(value="A + B")
        self.ttk.Label(content, text="New column name").grid(row=0, column=0, sticky="w")
        self.ttk.Entry(content, textvariable=self._column_output_var, width=48).grid(
            row=0, column=1, sticky="ew", padx=(8, 0)
        )
        self.ttk.Label(content, text="Expression").grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.ttk.Entry(content, textvariable=self._column_expression_var, width=48).grid(
            row=1, column=1, sticky="ew", padx=(8, 0), pady=(8, 0)
        )
        self.ttk.Label(
            content,
            text="Address columns by name, for example: A + B",
        ).grid(row=2, column=1, sticky="w", padx=(8, 0), pady=(4, 0))
        self.ttk.Label(
            content,
            text="Available columns: " + (", ".join(map(str, columns)) or "none"),
            wraplength=650,
            justify="left",
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(10, 0))

        preview_frame = self.ttk.LabelFrame(content, text="Preview", padding=6)
        preview_frame.grid(row=4, column=0, columnspan=2, sticky="nsew", pady=(10, 0))
        self._column_preview_text = self.tk.Text(
            preview_frame, height=12, wrap="none", state="disabled", font=("TkFixedFont", 10)
        )
        self._column_preview_text.pack(fill="both", expand=True)

        buttons = self.ttk.Frame(content)
        buttons.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        self.ttk.Button(
            buttons, text="Preview 100 rows", command=self.preview_column_operation_editor
        ).pack(side="left")
        self.ttk.Button(
            buttons, text="Apply and run", command=self.apply_column_operation_editor
        ).pack(side="right")
        self.ttk.Button(buttons, text="Cancel", command=self._close_column_editor).pack(
            side="right", padx=6
        )
        content.columnconfigure(1, weight=1)
        content.rowconfigure(4, weight=1)
        editor.protocol("WM_DELETE_WINDOW", self._close_column_editor)
        editor.grab_set()

    def preview_column_operation_editor(self) -> None:
        from tkinter import messagebox

        frame = self._column_input_frame()
        if frame is None or self._column_output_var is None or self._column_expression_var is None:
            return
        output = self._column_output_var.get().strip()
        expression = self._column_expression_var.get().strip()
        try:
            spec = self.registry.get("table.formula")
            preview = spec.handler(
                {"table": frame.head(100).copy()},
                {"new_column": output, "expression": expression},
            ).outputs["table"]
        except Exception as exc:
            messagebox.showerror("Column preview failed", str(exc), parent=self._column_editor)
            return
        text = (
            f"New column: {output}\nExpression: {expression}\n"
            f"Rows previewed: {len(preview)}\n\n{preview.head(10).to_string()}"
        )
        self._column_preview_text.configure(state="normal")
        self._column_preview_text.delete("1.0", "end")
        self._column_preview_text.insert("1.0", text)
        self._column_preview_text.configure(state="disabled")

    def apply_column_operation_editor(self) -> None:
        from tkinter import messagebox

        frame = self._column_input_frame()
        if frame is None or self._column_output_var is None or self._column_expression_var is None:
            return
        output = self._column_output_var.get().strip()
        expression = self._column_expression_var.get().strip()
        try:
            spec = self.registry.get("table.formula")
            spec.validate_parameters({"new_column": output, "expression": expression})
            spec.handler(
                {"table": frame.head(100).copy()},
                {"new_column": output, "expression": expression},
            )
        except Exception as exc:
            messagebox.showerror("Invalid column operation", str(exc), parent=self._column_editor)
            return
        source_node_id = self._column_source_node_id
        self._close_column_editor()
        if source_node_id is None:
            return
        self.select_node(source_node_id)
        self.add_transform("table.formula")
        node_id = self.selected_node_id
        node = self.nodes[node_id]
        self.nodes[node_id] = replace(
            node,
            parameters={"new_column": output, "expression": expression},
            label=f"Column: {output}",
        )
        self.node_results.clear()
        self.select_node(node_id)
        self.run_graph()

    def _column_input_frame(self) -> pd.DataFrame | None:
        if self._column_source_node_id is None:
            return None
        result = self.node_results.get(self._column_source_node_id)
        if result is not None:
            port = self._output_by_node.get(
                self._column_source_node_id,
                self._preferred_output(self.nodes[self._column_source_node_id].kind),
            )
            value = result.outputs.get(port)
            if isinstance(value, pd.DataFrame):
                return value
        return self.source_frames.get(self._column_source_node_id)

    def _selected_output_frame(self) -> pd.DataFrame | None:
        if not self.selected_node_id:
            return None
        self._column_source_node_id = self.selected_node_id
        return self._column_input_frame()

    def _close_column_editor(self) -> None:
        if self._column_editor is not None and self._column_editor.winfo_exists():
            self._column_editor.destroy()
        self._column_editor = None
        self._column_output_var = None
        self._column_expression_var = None
        self._column_preview_text = None

    def insert_python_on_edge(self, edge_index: int) -> None:
        if edge_index < 0 or edge_index >= len(self.edges):
            return
        edge = self.edges.pop(edge_index)
        source = self.nodes[edge.source_node]
        target = self.nodes[edge.target_node]
        node_id = self._next_node_id("python_transform")
        node = GraphNode(
            id=node_id,
            kind="table.python_transform",
            parameters={
                "code": SURFACE_REFERENCE_EXAMPLE,
                "label": "Python transform",
                "execution_policy": "manual_trusted",
                "approved_code_sha256": "",
            },
            label="Python transform",
            x=(source.x + target.x) / 2,
            y=(source.y + target.y) / 2,
        )
        self.nodes[node_id] = node
        self.edges.extend(
            (
                GraphEdge(edge.source_node, edge.source_port, node_id, "table"),
                GraphEdge(node_id, "table", edge.target_node, edge.target_port),
            )
        )
        self.node_results.clear()
        self._workspace_dirty = True
        self.select_node(node_id)
        self.open_python_editor()

    def open_python_editor(self) -> None:
        if not self.selected_node_id:
            return
        node = self.nodes[self.selected_node_id]
        if node.kind != "table.python_transform":
            return
        if self._python_editor is not None and self._python_editor.winfo_exists():
            self._python_editor.lift()
            return
        editor = self.tk.Toplevel(self.root)
        self._python_editor = editor
        editor.title("Python DataFrame transformation")
        editor.geometry("900x720")
        editor.transient(self.root)

        header = self.ttk.Frame(editor, padding=10)
        header.pack(fill="x")
        self.ttk.Label(
            header,
            text="Input variable: df    Required output variable: result",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(anchor="w")
        input_frame = self._input_frame_for_node(node.id)
        columns = list(input_frame.columns) if input_frame is not None else []
        self.ttk.Label(
            header,
            text=(
                f"Input: {len(input_frame):,} rows × {len(columns)} columns\n"
                if input_frame is not None
                else "Input has not been executed yet.\n"
            )
            + "Columns: "
            + (", ".join(map(str, columns)) or "none available"),
            wraplength=850,
            justify="left",
        ).pack(anchor="w", pady=(5, 0))
        self.ttk.Label(
            header,
            text=(
                "Examples demonstrate Python syntax only. Folder and Name conventions are never "
                "assumed; inspect Preview output before applying."
            ),
            wraplength=850,
        ).pack(anchor="w", pady=(5, 0))

        examples = self.ttk.Frame(editor, padding=(10, 0))
        examples.pack(fill="x")
        self.ttk.Button(
            examples,
            text="Load surface-reference example",
            command=lambda: self._set_python_editor_code(SURFACE_REFERENCE_EXAMPLE),
        ).pack(side="left")
        self.ttk.Button(
            examples,
            text="Load adsorption-energy example",
            command=lambda: self._set_python_editor_code(ADSORPTION_ENERGY_EXAMPLE),
        ).pack(side="left", padx=6)

        code_frame = self.ttk.LabelFrame(editor, text="Transformation code", padding=6)
        code_frame.pack(fill="both", expand=True, padx=10, pady=8)
        code = self.tk.Text(code_frame, wrap="none", undo=True, font=("TkFixedFont", 11), height=18)
        code_y = self.ttk.Scrollbar(code_frame, orient="vertical", command=code.yview)
        code_x = self.ttk.Scrollbar(code_frame, orient="horizontal", command=code.xview)
        code.configure(yscrollcommand=code_y.set, xscrollcommand=code_x.set)
        code.grid(row=0, column=0, sticky="nsew")
        code_y.grid(row=0, column=1, sticky="ns")
        code_x.grid(row=1, column=0, sticky="ew")
        code_frame.rowconfigure(0, weight=1)
        code_frame.columnconfigure(0, weight=1)
        code.insert("1.0", str(node.parameters.get("code", SURFACE_REFERENCE_EXAMPLE)))
        self._python_code_text = code

        preview_frame = self.ttk.LabelFrame(editor, text="Preview and row accounting", padding=6)
        preview_frame.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        preview = self.tk.Text(preview_frame, height=8, wrap="word", state="disabled")
        preview.pack(fill="both", expand=True)
        self._python_preview_text = preview

        buttons = self.ttk.Frame(editor, padding=(10, 0, 10, 10))
        buttons.pack(fill="x")
        self.ttk.Button(buttons, text="Preview 100 rows", command=self.preview_python_editor).pack(
            side="left"
        )
        self.ttk.Button(buttons, text="Apply and run", command=self.apply_python_editor).pack(
            side="right"
        )
        self.ttk.Button(buttons, text="Cancel", command=editor.destroy).pack(
            side="right", padx=6
        )
        code.bind("<Control-Return>", lambda _event: self.preview_python_editor())
        editor.protocol("WM_DELETE_WINDOW", editor.destroy)
        editor.grab_set()

    def _set_python_editor_code(self, code: str) -> None:
        if self._python_code_text is None:
            return
        self._python_code_text.delete("1.0", "end")
        self._python_code_text.insert("1.0", code)

    def preview_python_editor(self) -> None:
        from tkinter import messagebox

        if not self.selected_node_id or self._python_code_text is None:
            return
        frame = self._input_frame_for_node(self.selected_node_id)
        if frame is None:
            messagebox.showerror(
                "Preview unavailable", "Run the upstream graph before previewing.", parent=self._python_editor
            )
            return
        code = self._python_code_text.get("1.0", "end-1c")
        try:
            preview = preview_python_transform(frame, code, row_limit=100)
        except Exception as exc:
            messagebox.showerror("Python preview failed", str(exc), parent=self._python_editor)
            return
        lines = [
            f"Input rows: {min(len(frame), 100)}",
            f"Output rows: {len(preview.result)}",
            f"Added columns: {preview.metadata.get('added_columns', [])}",
            f"Removed columns: {preview.metadata.get('removed_columns', [])}",
            f"Used columns: {preview.metadata.get('used_columns', [])}",
            f"Row identity preserved: {preview.metadata.get('row_identity_preserved')}",
            "",
            preview.result.head(8).to_string(),
        ]
        self._python_preview_text.configure(state="normal")
        self._python_preview_text.delete("1.0", "end")
        self._python_preview_text.insert("1.0", "\n".join(lines))
        self._python_preview_text.configure(state="disabled")

    def apply_python_editor(self) -> None:
        from tkinter import messagebox

        if not self.selected_node_id or self._python_code_text is None:
            return
        node = self.nodes[self.selected_node_id]
        code = self._python_code_text.get("1.0", "end-1c")
        try:
            code_hash = python_code_sha256(code)
            preview_python_transform(self._input_frame_for_node(node.id), code, row_limit=100)
        except Exception as exc:
            messagebox.showerror("Invalid Python transformation", str(exc), parent=self._python_editor)
            return
        old_hash = python_code_sha256(str(node.parameters.get("code", "")))
        self._trusted_python_hashes.discard(old_hash)
        parameters = dict(node.parameters) | {
            "code": code,
            "label": str(node.parameters.get("label", "Python transform")),
            "approved_code_sha256": "",
        }
        self.nodes[node.id] = replace(node, parameters=parameters, label=parameters["label"])
        self.node_results.clear()
        self._workspace_dirty = True
        self._python_editor.destroy()
        self._python_editor = None
        self._python_code_text = None
        self._python_preview_text = None
        self.select_node(node.id)
        self.status_var.set(f"Python code {code_hash[:12]} applied — approval required")
        self.run_graph()

    def _input_frame_for_node(self, node_id: str) -> pd.DataFrame | None:
        upstream = next((edge for edge in self.edges if edge.target_node == node_id), None)
        if upstream is None:
            return None
        result = self.node_results.get(upstream.source_node)
        if result is not None:
            value = result.outputs.get(upstream.source_port)
            return value if isinstance(value, pd.DataFrame) else None
        return self.source_frames.get(upstream.source_node)

    def apply_parameters(self) -> None:
        from tkinter import messagebox

        if not self.selected_node_id:
            return
        node = self.nodes[self.selected_node_id]
        spec = self.registry.get(node.kind)
        values: dict[str, Any] = {}
        try:
            for parameter in spec.parameters:
                raw = self._parameter_vars[parameter.name].get()
                if parameter.value_type == "columns":
                    values[parameter.name] = [
                        item.strip() for item in raw.split(",") if item.strip()
                    ]
                elif parameter.value_type == "json":
                    values[parameter.name] = json.loads(raw or "{}")
                elif parameter.value_type == "any":
                    values[parameter.name] = self._parse_scalar(raw)
                elif parameter.value_type in {"integer", "float"}:
                    values[parameter.name] = (
                        float(raw) if parameter.value_type == "float" else int(raw)
                    )
                else:
                    values[parameter.name] = raw
            spec.validate_parameters(values)
        except Exception as exc:
            messagebox.showerror("Invalid parameters", str(exc), parent=self.root)
            return
        self.nodes[node.id] = replace(node, parameters=values)
        self.node_results.clear()
        self._workspace_dirty = True
        self.status_var.set("Parameters applied — run to update results")
        self._redraw_graph()
        self._populate_inspector()

    def validate_current_graph(self) -> None:
        from tkinter import messagebox

        try:
            from onepiece.nodes import validate_graph

            order = validate_graph(self._graph(), self.registry)
        except Exception as exc:
            messagebox.showerror("Graph is invalid", str(exc), parent=self.root)
        else:
            messagebox.showinfo(
                "Graph is valid", "Execution order:\n" + " → ".join(order), parent=self.root
            )

    def run_graph(self) -> None:
        from tkinter import messagebox

        if self._active_future and not self._active_future.done():
            messagebox.showinfo(
                "Execution in progress",
                "Wait for the current graph execution to finish.",
                parent=self.root,
            )
            return
        try:
            python_nodes = [node for node in self.nodes.values() if node.kind == "table.python_transform"]
            untrusted = [
                node
                for node in python_nodes
                if python_code_sha256(str(node.parameters.get("code", "")))
                not in self._trusted_python_hashes
            ]
            if untrusted:
                labels = "\n".join(
                    f"• {node.label or node.id}: "
                    f"{python_code_sha256(str(node.parameters.get('code', '')))[:12]}"
                    for node in untrusted
                )
                approved = messagebox.askyesno(
                    "Trust Python transformations?",
                    "This project contains executable Python. Review it in the Python editor "
                    "before approving. It will run with your user permissions.\n\n" + labels,
                    parent=self.root,
                )
                if not approved:
                    self.status_var.set("Python execution awaiting approval")
                    return
                self._trusted_python_hashes.update(
                    python_code_sha256(str(node.parameters.get("code", "")))
                    for node in untrusted
                )
            execution_nodes = []
            for node in self.nodes.values():
                if node.kind == "table.python_transform":
                    code_hash = python_code_sha256(str(node.parameters.get("code", "")))
                    execution_nodes.append(
                        replace(
                            node,
                            parameters=dict(node.parameters) | {"approved_code_sha256": code_hash},
                        )
                    )
                else:
                    execution_nodes.append(node)
            graph = NodeGraph(nodes=tuple(execution_nodes), edges=tuple(self.edges))
            frames = {node_id: frame.copy() for node_id, frame in self.source_frames.items()}
        except Exception as exc:
            messagebox.showerror("Cannot run graph", str(exc), parent=self.root)
            return
        self.run_button.configure(state="disabled")
        self.status_var.set("Running graph…")
        self._append_log("Running graph")
        self._execution_generation += 1
        generation = self._execution_generation
        self._active_future = self._worker.submit(
            execute_graph, graph, self.registry, source_frames=frames
        )
        self._active_future.add_done_callback(
            lambda future, run_generation=generation: self._worker_done(
                run_generation, future
            )
        )

    def _worker_done(self, generation: int, future: Future[Any]) -> None:
        try:
            self._worker_events.put((generation, "result", future.result()))
        except Exception:
            self._worker_events.put((generation, "error", traceback.format_exc()))

    def _poll_worker(self) -> None:
        from tkinter import messagebox

        try:
            while True:
                generation, kind, payload = self._worker_events.get_nowait()
                if generation != self._execution_generation:
                    continue
                self.run_button.configure(state="normal")
                if kind == "result":
                    self.node_results = dict(payload.node_results)
                    self.status_var.set(f"Graph finished: {len(self.node_results)} nodes")
                    self._append_log(self.status_var.get())
                    self._redraw_graph()
                    self._populate_inspector()
                    self.show_selected_result()
                else:
                    self.status_var.set("Graph failed")
                    self._append_log(payload)
                    messagebox.showerror(
                        "Graph execution failed", payload.splitlines()[-1], parent=self.root
                    )
        except queue.Empty:
            pass
        self.root.after(100, self._poll_worker)

    def show_selected_result(self) -> None:
        if not self.selected_node_id:
            self.status_var.set("Select a graph node to show its result")
            return
        result = self.node_results.get(self.selected_node_id)
        if result is None and self.selected_node_id in self.source_frames:
            self.output_combo["values"] = ("table",)
            self.output_var.set("table")
            self.current_table = self.source_frames[self.selected_node_id]
            self.current_page = 0
            self._render_table()
            self.result_notebook.select(0)
            return
        if result is None:
            self.current_table = None
            self._render_table()
            return
        ports = [name for name, value in result.outputs.items() if isinstance(value, pd.DataFrame)]
        self.output_combo["values"] = ports
        if not ports:
            self.current_table = None
            self._render_table()
            return
        port = self._output_by_node.get(self.selected_node_id, self.output_var.get())
        if port not in ports:
            port = self._preferred_output(self.nodes[self.selected_node_id].kind)
            if port not in ports:
                port = ports[0]
            self.output_var.set(port)
        self._output_by_node[self.selected_node_id] = port
        self.current_table = result.outputs[port]
        self.current_page = 0
        self._render_table()
        self.result_notebook.select(0)

    def derive_atomic_table(self, *, read_charges: bool) -> None:
        from tkinter import messagebox, simpledialog

        frame = self.current_table
        if frame is None:
            messagebox.showinfo(
                "Select calculations",
                "Select a calculation table before deriving atomic data.",
                parent=self.root,
            )
            return
        columns = list(frame.columns)
        structure_default = next(
            (name for name in ("struc", "structure", "CONTCAR", "atoms") if name in columns),
            "",
        )
        structure_column = simpledialog.askstring(
            "Structure column",
            "Column containing ASE Atoms objects:",
            initialvalue=structure_default,
            parent=self.root,
        )
        if not structure_column:
            return
        path_default = next((name for name in ("Path", "path") if name in columns), "Path")
        try:
            if read_charges:
                path_column = simpledialog.askstring(
                    "Calculation path column",
                    "Column containing calculation folders:",
                    initialvalue=path_default,
                    parent=self.root,
                )
                if not path_column:
                    return
                result = derive_atomic_properties(
                    frame,
                    dataset_id=self._active_dataset_id(),
                    structure_column=structure_column,
                    calculation_path_column=path_column,
                )
            else:
                result = build_atomic_table(
                    frame,
                    dataset_id=self._active_dataset_id(),
                    structure_column=structure_column,
                )
        except Exception as exc:
            messagebox.showerror("Atomic derivation failed", str(exc), parent=self.root)
            return
        self.managed_tables["Calculations"] = result.tables["calculations"]
        self.managed_tables["Atoms"] = result.tables["atoms"]
        self.managed_table_kinds.update({"Calculations": "calculations", "Atoms": "atoms"})
        if result.diagnostics:
            self.managed_tables["Diagnostics"] = pd.DataFrame(
                [
                    {
                        "severity": item.severity,
                        "code": item.code,
                        "message": item.message,
                        "row_uid": item.row_uid,
                        "atom_index": item.atom_index,
                        "source_path": item.source_path,
                    }
                    for item in result.diagnostics
                ]
            )
            self.managed_table_kinds["Diagnostics"] = "diagnostics"
        self._refresh_managed_table_selector()
        self.managed_table_var.set("Atoms")
        self._managed_table_selected()
        self.status_var.set(
            f"Atomic table created: {len(result.tables['atoms']):,} atoms; "
            f"{len(result.diagnostics):,} diagnostics"
        )
        self._record_direct_operation(result.metadata, len(result.diagnostics))

    def _active_dataset_id(self) -> str:
        if self.selected_node_id and self.selected_node_id in self.nodes:
            value = self.nodes[self.selected_node_id].parameters.get("dataset_id")
            if value:
                return str(value)
        return "onepiece-workspace"

    def _refresh_managed_table_selector(self) -> None:
        if hasattr(self, "managed_table_combo"):
            self.managed_table_combo["values"] = tuple(self.managed_tables)

    def _managed_table_selected(self, _event: Any = None) -> None:
        name = self.managed_table_var.get()
        if name not in self.managed_tables:
            return
        self.current_table = self.managed_tables[name]
        self.current_page = 0
        self._render_table()
        self.result_notebook.select(0)

    def aggregate_atomic_table(self) -> None:
        from tkinter import messagebox

        atoms = self.managed_tables.get("Atoms")
        if atoms is None:
            messagebox.showinfo(
                "Atomic table required",
                "Build the atomic table first.",
                parent=self.root,
            )
            return
        try:
            summary = aggregate_atomic_properties(atoms)
        except Exception as exc:
            messagebox.showerror("Aggregation failed", str(exc), parent=self.root)
            return
        self.managed_tables["Atomic summary"] = summary
        self.managed_table_kinds["Atomic summary"] = "calculation_summary"
        self._refresh_managed_table_selector()
        self.managed_table_var.set("Atomic summary")
        self._managed_table_selected()
        self._record_direct_operation(
            {
                "operation": "aggregate_atomic_properties",
                "input_rows": len(atoms),
                "output_rows": len(summary),
            },
            0,
        )

    def compare_atomic_references(self) -> None:
        from tkinter import messagebox, simpledialog

        atoms = self.managed_tables.get("Atoms")
        if atoms is None:
            messagebox.showinfo(
                "Atomic table required",
                "Build the atomic table first.",
                parent=self.root,
            )
            return
        raw = simpledialog.askstring(
            "Atomic reference mapping",
            'JSON mapping from target row_uid to reference row_uid, for example:\n'
            '{"target-uid": "clean-surface-uid"}',
            initialvalue="{}",
            parent=self.root,
        )
        if raw is None:
            return
        try:
            mapping = json.loads(raw)
            if not isinstance(mapping, dict):
                raise TypeError("Reference mapping must be a JSON object")
            result = compare_atomic_reference(atoms, reference_by_row_uid=mapping)
        except Exception as exc:
            messagebox.showerror("Reference comparison failed", str(exc), parent=self.root)
            return
        self.managed_tables["Atoms"] = result.tables["atoms"]
        self._refresh_managed_table_selector()
        self.managed_table_var.set("Atoms")
        self._managed_table_selected()
        self.status_var.set(
            f"Atomic references applied: {len(mapping):,}; "
            f"{len(result.diagnostics):,} diagnostics"
        )
        self._record_direct_operation(result.metadata, len(result.diagnostics))

    def _record_direct_operation(
        self, metadata: dict[str, Any], diagnostic_count: int
    ) -> None:
        serializable = {
            key: value
            for key, value in metadata.items()
            if isinstance(value, (str, int, float, bool)) or value is None
        }
        self.operation_history.append(
            {
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "diagnostic_count": diagnostic_count,
                **serializable,
            }
        )
        self.managed_tables["Operations"] = pd.DataFrame(self.operation_history)
        self.managed_table_kinds["Operations"] = "operation_history"
        self._workspace_dirty = True
        self._refresh_managed_table_selector()

    def change_page(self, delta: int) -> None:
        if self.current_table is None:
            self.status_var.set("No table is available for paging")
            return
        pages = max(1, (len(self.current_table) + PAGE_SIZE - 1) // PAGE_SIZE)
        requested_page = self.current_page + delta
        self.current_page = min(max(requested_page, 0), pages - 1)
        if requested_page != self.current_page:
            self.status_var.set("Already at the first page" if delta < 0 else "Already at the last page")
        self._render_table()

    def _render_table(self) -> None:
        self.table.delete(*self.table.get_children())
        self._table_row_positions.clear()
        if self.current_table is None:
            self.table["columns"] = ()
            self.page_var.set("No result")
            return
        frame = self.current_table
        display_columns = ["[index]", *list(frame.columns[:40])]
        self.table["columns"] = display_columns
        for column in display_columns:
            self.table.heading(column, text=str(column))
            self.table.column(column, width=130, minwidth=70, stretch=True)
        start = self.current_page * PAGE_SIZE
        stop = min(start + PAGE_SIZE, len(frame))
        page = frame.iloc[start:stop]
        for offset, (index, row) in enumerate(page.iterrows()):
            item = self.table.insert(
                "",
                "end",
                values=[
                    self._display_value(index),
                    *[self._display_value(row[column]) for column in display_columns[1:]],
                ],
            )
            self._table_row_positions[item] = start + offset
        pages = max(1, (len(frame) + PAGE_SIZE - 1) // PAGE_SIZE)
        self.page_var.set(
            f"Page {self.current_page + 1}/{pages} · {len(frame):,} rows · "
            f"{len(frame.columns)} columns"
            + (" · showing first 40" if len(frame.columns) > 40 else "")
        )
        children = self.table.get_children()
        if children:
            self.table.selection_set(children[0])
            self.table.focus(children[0])

    @staticmethod
    def _structure_from_row(row: pd.Series) -> tuple[Any | None, str | None]:
        """Return the first ASE structure in a row without ever raising."""
        candidates = ("struc", "structure", "CONTCAR", "atoms", "Atoms")
        present = [column for column in candidates if column in row.index]
        if not present:
            return None, "No ASE structure column is available in this table."
        for column in present:
            value = row[column]
            try:
                from ase import Atoms

                if isinstance(value, Atoms):
                    return value, None
            except Exception as exc:
                return None, f"ASE could not be loaded: {exc}"
        return None, "The selected row does not contain a readable ASE Atoms object."

    def _table_row_double_clicked(self, event: Any = None) -> None:
        """Open the double-clicked row's materialized structure in ASE."""
        item = self.table.identify_row(event.y) if event is not None else ""
        selection = (item,) if item else self.table.selection()
        if not selection:
            return
        position = self._table_row_positions.get(selection[0])
        if position is not None:
            self.table.selection_set(selection[0])
            self.table.focus(selection[0])
            if self.managed_table_var.get() == "Atoms":
                self._show_atomic_parent_structure(position)
                return
            self.show_structure_for_position(position)

    def _show_atomic_parent_structure(self, position: int) -> None:
        if self.current_table is None or not 0 <= position < len(self.current_table):
            return
        atom_row = self.current_table.iloc[position]
        row_uid = str(atom_row.get("row_uid", ""))
        atom_index = int(atom_row.get("atom_index", -1))
        calculations = self.managed_tables.get("Calculations")
        if calculations is None or ROW_UID_COLUMN not in calculations.columns:
            return
        match = calculations.loc[calculations[ROW_UID_COLUMN].astype(str).eq(row_uid)]
        if match.empty:
            return
        atoms, error = self._structure_from_row(match.iloc[0])
        if atoms is None:
            self._show_structure_error(error)
            return
        self._open_ase_viewer(atoms)
        self.status_var.set(
            f"Opened {atom_row.get('calculation_name', row_uid)} · atom {atom_index} in ASE"
        )

    def show_structure_for_position(self, position: int) -> None:
        """Open the selected row's materialized ASE structure, or report a safe error."""
        if self.current_table is None or not 0 <= position < len(self.current_table):
            return
        atoms, error = self._structure_from_row(self.current_table.iloc[position])
        if atoms is None:
            self._show_structure_error(error)
            return
        try:
            self._open_ase_viewer(atoms)
        except Exception as exc:
            self._show_structure_error(str(exc))
            return
        self.status_var.set(f"Opened row {position + 1} in ASE")

    @staticmethod
    def _open_ase_viewer(atoms: Any) -> None:
        """Delegate structure display to ASE's viewer without modifying the object."""
        from ase.visualize import view

        view(atoms)

    def _show_structure_error(self, error: str | None) -> None:
        message = error or "Unknown structure error."
        self.status_var.set(f"Structure unavailable: {message}")
        try:
            from tkinter import messagebox

            messagebox.showerror("Structure unavailable", message, parent=self.root)
        except Exception:
            pass

    def _redraw_graph(self) -> None:
        self.canvas.delete("all")
        for edge_index, edge in enumerate(self.edges):
            if edge.source_node not in self.nodes or edge.target_node not in self.nodes:
                continue
            source = self.nodes[edge.source_node]
            target = self.nodes[edge.target_node]
            self.canvas.create_line(
                source.x + NODE_WIDTH,
                source.y + NODE_HEIGHT / 2,
                target.x,
                target.y + NODE_HEIGHT / 2,
                arrow="last",
                width=2,
                fill="#718096",
                tags=("edge", f"edge:{edge_index}"),
            )
            midpoint_x = (source.x + NODE_WIDTH + target.x) / 2
            midpoint_y = (source.y + target.y + NODE_HEIGHT) / 2
            if target.kind == "table.python_transform":
                self.canvas.create_text(
                    midpoint_x,
                    midpoint_y - 10,
                    text="Python",
                    fill="#6d28d9",
                    font=("TkDefaultFont", 8, "bold"),
                    tags=("edge", f"edge:{edge_index}"),
                )
        for node in self.nodes.values():
            selected = node.id == self.selected_node_id
            result = self.node_results.get(node.id)
            outline = "#2563eb" if selected else ("#248a3d" if result else "#6b7280")
            self.canvas.create_rectangle(
                node.x,
                node.y,
                node.x + NODE_WIDTH,
                node.y + NODE_HEIGHT,
                fill="#ffffff",
                outline=outline,
                width=3 if selected else 2,
                tags=("node", f"node:{node.id}"),
            )
            self.canvas.create_rectangle(
                node.x,
                node.y,
                node.x + NODE_WIDTH,
                node.y + 26,
                fill="#dbeafe" if node.kind == "source.dataframe" else "#e8edf3",
                outline=outline,
                tags=("node", f"node:{node.id}"),
            )
            self.canvas.create_text(
                node.x + 8,
                node.y + 13,
                anchor="w",
                text=node.label or node.kind,
                font=("TkDefaultFont", 9, "bold"),
                tags=("node", f"node:{node.id}"),
            )
            summary = node.kind
            if result:
                counts = [
                    f"{name}: {len(value):,}"
                    for name, value in result.outputs.items()
                    if isinstance(value, pd.DataFrame)
                ]
                summary = " · ".join(counts) or "complete"
            self.canvas.create_text(
                node.x + 8,
                node.y + 47,
                anchor="w",
                width=NODE_WIDTH - 16,
                text=summary,
                fill="#374151",
                tags=("node", f"node:{node.id}"),
            )
            self.canvas.tag_bind(
                f"node:{node.id}",
                "<Button-1>",
                lambda event, node_id=node.id: self._canvas_node_click(event, node_id),
            )
            self.canvas.tag_bind(
                f"node:{node.id}",
                "<Enter>",
                lambda _event: self.canvas.configure(cursor="hand2"),
            )
            self.canvas.tag_bind(
                f"node:{node.id}",
                "<Leave>",
                lambda _event: self.canvas.configure(cursor=""),
            )

    def _canvas_node_click(self, event: Any, node_id: str) -> str:
        """Select a drawn node and expose its parameters in the inspector."""
        node = self.nodes.get(node_id)
        if node is None:
            return "break"
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)
        self._drag_state = (node_id, canvas_x - node.x, canvas_y - node.y)
        self.select_node(node_id)
        return "break"

    def _canvas_click(self, event: Any) -> None:
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)
        node_id = self._node_at(canvas_x, canvas_y)
        if node_id:
            node = self.nodes[node_id]
            self._drag_state = (node_id, canvas_x - node.x, canvas_y - node.y)
            self.select_node(node_id)
        else:
            self._drag_state = None

    def _canvas_double_click(self, event: Any) -> None:
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)
        node_id = self._node_at(canvas_x, canvas_y)
        if node_id and self.nodes[node_id].kind == "table.python_transform":
            self.select_node(node_id)
            self.open_python_editor()
            return
        closest = self.canvas.find_closest(canvas_x, canvas_y)
        tags = self.canvas.gettags(closest[0]) if closest else ()
        edge_tag = next((tag for tag in tags if tag.startswith("edge:")), None)
        if edge_tag:
            self.insert_python_on_edge(int(edge_tag.split(":", 1)[1]))

    def select_node(self, node_id: str) -> None:
        if node_id not in self.nodes:
            return
        self.selected_node_id = node_id
        self._redraw_graph()
        self._populate_inspector()
        self.show_selected_result()

    def _output_selected(self, _event: Any = None) -> None:
        if self.selected_node_id:
            self._output_by_node[self.selected_node_id] = self.output_var.get()
        self.show_selected_result()

    def _canvas_drag(self, event: Any) -> None:
        if not self._drag_state:
            return
        node_id, offset_x, offset_y = self._drag_state
        node = self.nodes[node_id]
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)
        self.nodes[node_id] = replace(
            node, x=max(0, canvas_x - offset_x), y=max(0, canvas_y - offset_y)
        )
        self._redraw_graph()

    def _canvas_release(self, _event: Any) -> None:
        if self._drag_state is not None:
            self._workspace_dirty = True
        self._drag_state = None

    def _node_at(self, x: float, y: float) -> str | None:
        for node in reversed(list(self.nodes.values())):
            if node.x <= x <= node.x + NODE_WIDTH and node.y <= y <= node.y + NODE_HEIGHT:
                return node.id
        return None

    def _populate_inspector(self) -> None:
        for child in self.parameter_frame.winfo_children():
            child.destroy()
        self._parameter_vars.clear()
        if not self.selected_node_id:
            self.inspector_title.configure(text="No node selected")
            return
        node = self.nodes[self.selected_node_id]
        spec = self.registry.get(node.kind)
        self.inspector_title.configure(text=f"{node.label or node.id}\n{node.kind} v{spec.version}")
        for row, parameter in enumerate(spec.parameters):
            self.ttk.Label(self.parameter_frame, text=parameter.name).grid(
                row=row, column=0, sticky="nw", pady=2
            )
            value = node.parameters.get(parameter.name, parameter.default)
            if parameter.value_type == "json":
                value = json.dumps(value, sort_keys=True)
            elif isinstance(value, list | tuple):
                value = ", ".join(map(str, value))
            variable = self.tk.StringVar(value="" if value is None else str(value))
            self._parameter_vars[parameter.name] = variable
            if parameter.value_type == "python":
                entry = self.ttk.Button(
                    self.parameter_frame,
                    text="Edit Python code…",
                    command=self.open_python_editor,
                )
            elif parameter.value_type == "column":
                upstream = next((edge for edge in self.edges if edge.target_node == node.id), None)
                choices = (
                    self._available_columns(upstream.source_node, upstream.source_port)
                    if upstream
                    else []
                )
                entry = self.ttk.Combobox(
                    self.parameter_frame,
                    textvariable=variable,
                    values=choices,
                    width=26,
                )
            elif parameter.choices:
                entry = self.ttk.Combobox(
                    self.parameter_frame,
                    textvariable=variable,
                    values=parameter.choices,
                    state="readonly",
                    width=26,
                )
            else:
                entry = self.ttk.Entry(self.parameter_frame, textvariable=variable, width=28)
            entry.grid(row=row, column=1, sticky="ew", padx=(6, 0), pady=2)
        self.parameter_frame.columnconfigure(1, weight=1)
        lines = [
            "Inputs: " + (", ".join(port.name for port in spec.inputs) or "none"),
            "Outputs: " + ", ".join(port.name for port in spec.outputs),
        ]
        for contract in spec.table_contracts:
            lines.extend(["", f"Required roles — {contract.label}:"])
            for field in contract.fields:
                requirement = "required" if field.required else "optional"
                unit = f", {field.unit}" if field.unit else ""
                lines.append(f"  {field.name}: {field.value_type}{unit} ({requirement})")
        result = self.node_results.get(node.id)
        if result:
            lines.append("")
            lines.append("Operation metadata:")
            lines.extend(f"  {key}: {value}" for key, value in result.operation_metadata.items())
            if result.diagnostics:
                lines.append("")
                lines.append("Diagnostics:")
                lines.extend(f"  [{item.severity}] {item.message}" for item in result.diagnostics)
        self.contract_text.configure(state="normal")
        self.contract_text.delete("1.0", "end")
        self.contract_text.insert("1.0", "\n".join(lines))
        self.contract_text.configure(state="disabled")
        if result:
            ports = [
                name for name, value in result.outputs.items() if isinstance(value, pd.DataFrame)
            ]
            self.output_combo["values"] = ports
            if ports:
                self.output_var.set(ports[0])

    def delete_selected_node(self) -> None:
        if not self.selected_node_id or self.selected_node_id in self.sources:
            return
        node_id = self.selected_node_id
        self.nodes.pop(node_id, None)
        self.edges = [
            edge
            for edge in self.edges
            if edge.source_node != node_id and edge.target_node != node_id
        ]
        self.node_results.clear()
        self._workspace_dirty = True
        self.selected_node_id = next(iter(self.nodes), None)
        self._redraw_graph()
        self._populate_inspector()

    def save_project(self, *, save_as: bool = False) -> None:
        from tkinter import filedialog, messagebox

        target = self.current_project_path
        if target is None or save_as:
            filename = filedialog.asksaveasfilename(
                title="Save OnePiece Studio project",
                parent=self.root,
                initialdir=str(Path.cwd()),
                defaultextension=".onepiece.json",
                # Keep native macOS filters to one simple extension per entry.
                # Compound/multi-pattern filters can abort inside Tk's
                # setAllowedFileTypes implementation before Python can catch it.
                filetypes=[("OnePiece Studio project", "*.json"), ("All files", "*")],
            )
            if not filename:
                return
            target = Path(filename)
        try:
            save_desktop_project(
                DesktopProject(graph=self._graph(), sources=tuple(self.sources.values())),
                target,
                source_frames=self.source_frames,
                managed_tables=self.managed_tables,
                managed_table_kinds=self.managed_table_kinds,
            )
        except Exception as exc:
            messagebox.showerror("Could not save project", str(exc), parent=self.root)
            return
        self.current_project_path = target.resolve()
        self._workspace_dirty = False
        self.status_var.set(f"Saved {self.current_project_path.name}")

    def open_project(self) -> None:
        if self._project_dialog is not None and self._project_dialog.winfo_exists():
            self._project_dialog.lift()
            return
        dialog = self.tk.Toplevel(self.root)
        self._project_dialog = dialog
        dialog.title("Open OnePiece Studio project")
        dialog.geometry("760x520")
        dialog.transient(self.root)

        content = self.ttk.Frame(dialog, padding=10)
        content.pack(fill="both", expand=True)
        self._project_path_var = self.tk.StringVar(value=str(Path.cwd()))
        self.ttk.Label(content, text="Folder or project path").pack(anchor="w")
        path_row = self.ttk.Frame(content)
        path_row.pack(fill="x", pady=(4, 8))
        self.ttk.Entry(path_row, textvariable=self._project_path_var).pack(
            side="left", fill="x", expand=True
        )
        self.ttk.Button(
            path_row, text="Refresh", command=self._refresh_project_dialog
        ).pack(side="left", padx=(6, 0))

        self._project_list = self.tk.Listbox(content, exportselection=False)
        self._project_list.pack(fill="both", expand=True)
        self._project_list.bind("<Double-Button-1>", self._project_dialog_open_selected)

        buttons = self.ttk.Frame(content)
        buttons.pack(fill="x", pady=(8, 0))
        self.ttk.Button(buttons, text="Up", command=self._project_dialog_up).pack(side="left")
        self.ttk.Button(
            buttons, text="Cancel project open", command=self._close_project_dialog
        ).pack(side="right")
        self.ttk.Button(
            buttons, text="Open selected", command=self._project_dialog_open_selected
        ).pack(side="right", padx=(0, 6))
        dialog.protocol("WM_DELETE_WINDOW", self._close_project_dialog)
        dialog.grab_set()
        self._refresh_project_dialog()

    def _refresh_project_dialog(self) -> None:
        from tkinter import messagebox

        if self._project_path_var is None or self._project_list is None:
            return
        candidate = Path(self._project_path_var.get()).expanduser()
        if candidate.is_file():
            self._close_project_dialog()
            self._load_project_path(candidate.resolve())
            return
        if not candidate.is_dir():
            messagebox.showerror(
                "Folder not found", f"Project folder does not exist:\n{candidate}", parent=self._project_dialog
            )
            return
        directory = candidate.resolve()
        self._project_path_var.set(str(directory))
        directories = sorted(
            (path for path in directory.iterdir() if path.is_dir()),
            key=lambda path: path.name.lower(),
        )
        projects = sorted(
            directory.glob("*.onepiece.json"), key=lambda path: path.name.lower()
        )
        self._project_items = [*directories, *projects]
        self._project_list.delete(0, "end")
        for path in directories:
            self._project_list.insert("end", f"[Folder] {path.name}")
        for path in projects:
            self._project_list.insert("end", path.name)

    def _project_dialog_up(self) -> None:
        if self._project_path_var is None:
            return
        current = Path(self._project_path_var.get()).expanduser()
        self._project_path_var.set(str(current.parent))
        self._refresh_project_dialog()

    def _project_dialog_open_selected(self, _event: Any = None) -> None:
        if self._project_list is None or self._project_path_var is None:
            return
        selection = self._project_list.curselection()
        if not selection:
            candidate = Path(self._project_path_var.get()).expanduser()
            if candidate.is_file():
                self._close_project_dialog()
                self._load_project_path(candidate.resolve())
            return
        candidate = self._project_items[int(selection[0])]
        if candidate.is_dir():
            self._project_path_var.set(str(candidate))
            self._refresh_project_dialog()
            return
        self._close_project_dialog()
        self._load_project_path(candidate.resolve())

    def _close_project_dialog(self) -> None:
        if self._project_dialog is not None and self._project_dialog.winfo_exists():
            self._project_dialog.destroy()
        self._project_dialog = None
        self._project_path_var = None
        self._project_list = None
        self._project_items = []

    def _load_project_path(self, project_path: Path) -> None:
        from tkinter import messagebox

        try:
            project = load_desktop_project(project_path)
            frames = load_project_frames(project, project_path=project_path)
            managed_tables = load_project_managed_tables(
                project, project_path=project_path
            )
        except Exception as exc:
            messagebox.showerror("Could not open project", str(exc), parent=self.root)
            return
        if not self._confirm_workspace_replacement():
            return
        self._invalidate_execution()
        self._close_workspace_editors()
        self.nodes = project.graph.node_map()
        self.edges = list(project.graph.edges)
        self.sources = {source.node_id: source for source in project.sources}
        self.source_frames = frames
        self.managed_tables = managed_tables
        self.managed_table_kinds = {
            table.name: table.kind for table in project.managed_tables
        }
        operations = self.managed_tables.get("Operations")
        self.operation_history = (
            operations.to_dict(orient="records") if operations is not None else []
        )
        self._refresh_managed_table_selector()
        self.node_results.clear()
        self._trusted_python_hashes.clear()
        self.current_project_path = project_path
        self._workspace_dirty = False
        self.selected_node_id = next(iter(self.nodes), None)
        self._redraw_graph()
        self._populate_inspector()
        self.show_selected_result()
        if any(node.kind == "table.python_transform" for node in self.nodes.values()):
            self.status_var.set("Project opened — Python transformations require review and approval")
        else:
            self.run_graph()

    def _graph(self) -> NodeGraph:
        return NodeGraph(nodes=tuple(self.nodes.values()), edges=tuple(self.edges))

    def _confirm_workspace_replacement(self) -> bool:
        if not self._workspace_dirty:
            return True
        from tkinter import messagebox

        return bool(
            messagebox.askyesno(
                "Discard unsaved changes?",
                "The current workspace has unsaved changes. Discard them and continue?",
                parent=self.root,
                default="no",
            )
        )

    def _invalidate_execution(self) -> None:
        """Make queued results from the previous workspace impossible to apply."""
        self._execution_generation += 1
        if self._active_future is not None and not self._active_future.done():
            self._active_future.cancel()
        self._active_future = None
        if hasattr(self, "run_button"):
            self.run_button.configure(state="normal")

    def _close_workspace_editors(self) -> None:
        """Close editors whose node references belong to the previous workspace."""
        if self._python_editor is not None and self._python_editor.winfo_exists():
            self._python_editor.destroy()
        self._python_editor = None
        self._python_code_text = None
        self._python_preview_text = None
        self._close_column_editor()

    def _preferred_output(self, kind: str) -> str:
        if kind == "table.filter_split":
            return "selected"
        return self.registry.get(kind).outputs[0].name

    def _available_columns(self, node_id: str, port: str) -> list[str]:
        result = self.node_results.get(node_id)
        if result and isinstance(result.outputs.get(port), pd.DataFrame):
            return list(result.outputs[port].columns)
        if node_id in self.source_frames:
            return list(self.source_frames[node_id].columns)
        return []

    def _next_node_id(self, prefix: str) -> str:
        base = prefix.replace(".", "_")
        index = 1
        candidate = base
        while candidate in self.nodes:
            index += 1
            candidate = f"{base}_{index}"
        return candidate

    def _append_log(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text.rstrip() + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    @staticmethod
    def _display_value(value: Any) -> str:
        if value is None:
            return ""
        try:
            missing = pd.isna(value)
            if isinstance(missing, bool) and missing:
                return ""
        except (TypeError, ValueError):
            pass
        text = str(value)
        return text if len(text) <= 120 else text[:117] + "…"

    @staticmethod
    def _parse_scalar(value: str) -> Any:
        text = value.strip()
        if not text:
            return ""
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return value
        return parsed if isinstance(parsed, bool | int | float | str) or parsed is None else value

    def close(self) -> None:
        self._worker.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def run_desktop_app(*, path: str | None = None, key: str = "df") -> int:
    import tkinter as tk

    root = tk.Tk()
    splash = TkStartupSplash(root, message="Loading OnePiece Studio…")
    try:
        DesktopApp(root, initial_path=path, initial_key=key)
    except Exception:
        root.destroy()
        raise
    splash.close()
    activate_tk_window(root)
    root.mainloop()
    return 0
