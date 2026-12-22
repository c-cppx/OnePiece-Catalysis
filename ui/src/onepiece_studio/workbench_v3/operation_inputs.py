"""Compact, typed V3 operation-input dialogs."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable, Iterable, Mapping
from tkinter import messagebox, ttk
from typing import Any

from onepiece.alloy_models import ALLOY_COMPOSITION_MODEL_DEFAULTS
from onepiece.ase_analysis import LAYER_COUNT_DEFAULT_PARAMETERS


class AlloyCompositionModelInputDialog:
    """Typed editor for the metal-referenced composition model."""

    operation_id = "models.alloy_composition"

    def __init__(
        self,
        parent: tk.Misc,
        *,
        node_ids: Iterable[str],
        source_node: str,
        columns: Iterable[str] = (),
        parameters: Mapping[str, object] | None = None,
        target_node: str | None = None,
        target_name: str | None = None,
        edge_label: str | None = None,
        on_apply: Callable[[dict[str, object], dict[str, str]], None],
        editing: bool = False,
    ) -> None:
        self.window = tk.Toplevel(parent)
        self.window.title("Edit composition model" if editing else "Add composition model")
        self.window.transient(parent)
        self.window.grab_set()
        self._on_apply = on_apply
        values = {**ALLOY_COMPOSITION_MODEL_DEFAULTS, **dict(parameters or {})}
        self.meta = {
            "source": tk.StringVar(value=source_node),
            "target": tk.StringVar(value=target_node or "alloy_composition_model"),
            "name": tk.StringVar(value=target_name or "Alloy composition model"),
            "label": tk.StringVar(value=edge_label or "Fit metal-referenced composition model"),
        }
        body = ttk.Frame(self.window, padding=12)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        row = 0
        if not editing:
            row = self._row(body, row, "Input DataFrame", "source", tuple(node_ids), readonly=True)
            row = self._row(body, row, "Target node ID", "target")
            row = self._row(body, row, "Target name", "name")
        row = self._row(body, row, "Operation label", "label")
        column_values = tuple(map(str, columns))
        self.variables: dict[str, tk.StringVar] = {}
        fields = (
            ("Composition fraction", "composition_column", column_values),
            ("Metal-referenced energy", "target_column", column_values),
            ("Group columns (comma-separated)", "group_columns", ()),
            ("Eligible-row boolean", "eligibility_column", column_values),
            ("Prediction output", "prediction_column", ()),
            ("Residual output", "residual_column", ()),
            ("Intercept b0 output", "intercept_column", ()),
            ("Slope b1 output", "slope_column", ()),
            ("R² output", "r2_column", ()),
            ("Fit-row count output", "fit_row_count_column", ()),
        )
        for label, key, choices in fields:
            value = values[key]
            if key == "group_columns":
                value = ", ".join(map(str, value))
            variable = tk.StringVar(value=str(value))
            self.variables[key] = variable
            ttk.Label(body, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=3)
            widget = ttk.Combobox(body, textvariable=variable, values=choices) if choices else ttk.Entry(body, textvariable=variable)
            widget.grid(row=row, column=1, sticky="ew", pady=3)
            row += 1
        ttk.Label(
            body,
            text=("Fits ΔE/Nₘ = b₀ + b₁xₘ. The target must already use pure host and "
                  "modifier bulk-metal references."),
            foreground="#475569",
            wraplength=560,
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(8, 0))
        row += 1
        buttons = ttk.Frame(body)
        buttons.grid(row=row, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(buttons, text="Cancel", command=self.window.destroy).pack(side="left")
        self.apply_button = ttk.Button(buttons, text="Apply" if editing else "Add operation", command=self._apply)
        self.apply_button.pack(side="left", padx=(8, 0))

    def _row(self, parent, row, label, key, choices=(), readonly=False):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=3)
        widget = ttk.Combobox(parent, textvariable=self.meta[key], values=choices, state="readonly" if readonly else "normal") if choices else ttk.Entry(parent, textvariable=self.meta[key])
        widget.grid(row=row, column=1, sticky="ew", pady=3)
        return row + 1

    def parameters(self) -> dict[str, object]:
        result: dict[str, object] = {key: value.get().strip() for key, value in self.variables.items()}
        result["group_columns"] = [item.strip() for item in str(result["group_columns"]).split(",") if item.strip()]
        return result

    def _apply(self) -> None:
        try:
            parameters = self.parameters()
            required = [key for key, value in parameters.items() if key != "group_columns" and not str(value).strip()]
            if required:
                raise ValueError(f"These fields cannot be empty: {required}")
            metadata = {key: value.get().strip() for key, value in self.meta.items()}
            self._on_apply(parameters, metadata)
        except (tk.TclError, TypeError, ValueError) as exc:
            messagebox.showerror("Invalid composition-model parameters", str(exc), parent=self.window)
            return
        self.window.destroy()


class LayerCountInputDialog:
    """Tabbed parameter editor for ``structures.layer_count``."""

    operation_id = "structures.layer_count"

    def __init__(
        self,
        parent: tk.Misc,
        *,
        node_ids: Iterable[str],
        source_node: str,
        columns: Iterable[str] = (),
        parameters: Mapping[str, object] | None = None,
        target_node: str | None = None,
        target_name: str | None = None,
        edge_label: str | None = None,
        on_apply: Callable[[dict[str, object], dict[str, str]], None],
        editing: bool = False,
    ) -> None:
        self.window = tk.Toplevel(parent)
        self.window.title("Edit layer-count operation" if editing else "Add layer-count operation")
        self.window.transient(parent)
        self.window.grab_set()
        self._on_apply = on_apply
        self._editing = editing

        values = dict(LAYER_COUNT_DEFAULT_PARAMETERS)
        values.update(parameters or {})
        self.variables: dict[str, tk.Variable] = {}
        self.meta: dict[str, tk.StringVar] = {
            "source": tk.StringVar(value=source_node),
            "target": tk.StringVar(value=target_node or "layer_count_result"),
            "name": tk.StringVar(value=target_name or "Layer count"),
            "label": tk.StringVar(value=edge_label or "Count structure layers"),
        }

        body = ttk.Frame(self.window, padding=12)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)

        summary = ttk.Frame(body)
        summary.grid(row=0, column=0, sticky="ew")
        summary.columnconfigure(1, weight=1)
        row = 0
        if not editing:
            row = self._meta_row(summary, row, "Input DataFrame", "source", tuple(node_ids), True)
            row = self._meta_row(summary, row, "Target node ID", "target")
            row = self._meta_row(summary, row, "Target name", "name")
        row = self._meta_row(summary, row, "Operation label", "label")

        notebook = ttk.Notebook(body)
        notebook.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        body.rowconfigure(1, weight=1)
        self.notebook = notebook

        column_values = tuple(map(str, columns))
        columns_tab = self._tab(notebook, "Columns")
        self._column_field(columns_tab, 0, "Structure column", "structure_column", values, column_values)
        self._column_field(columns_tab, 1, "Output column", "output_column", values)
        self._column_field(columns_tab, 2, "Name column", "name_column", values, column_values)
        self._column_field(columns_tab, 3, "Path column", "path_column", values, column_values)
        self._column_field(columns_tab, 4, "Atom-count column", "atom_count_column", values, column_values)

        detection_tab = self._tab(notebook, "Layer detection")
        self._boolean_field(
            detection_tab,
            0,
            "Use layer count encoded in labels when available",
            "use_label_fast_path",
            values,
        )
        self._choice_field(detection_tab, 1, "Slab-normal axis", "axis", values, (0, 1, 2))
        self._number_field(detection_tab, 2, "Height tolerance", "tolerance", values, "Å")
        self._number_field(detection_tab, 3, "Minimum clusters", "min_clusters", values, integer=True)
        self._number_field(detection_tab, 4, "Maximum clusters", "max_clusters", values, integer=True)
        self._number_field(detection_tab, 5, "Knee sensitivity", "knee_sensitivity", values)

        algorithm_tab = self._tab(notebook, "Algorithm")
        self._choice_field(
            algorithm_tab, 0, "K-means initialization", "kmeans_init", values, ("k-means++", "random")
        )
        self._number_field(algorithm_tab, 1, "Initializations", "kmeans_n_init", values, integer=True)
        self._number_field(algorithm_tab, 2, "Maximum iterations", "kmeans_max_iter", values, integer=True)
        self._number_field(algorithm_tab, 3, "Random seed", "random_state", values, integer=True)
        self._choice_field(
            algorithm_tab, 4, "K-means algorithm", "kmeans_algorithm", values, ("lloyd", "elkan")
        )

        ttk.Label(
            body,
            text="The operation first checks labels when enabled, then uses atomic heights and clustering.",
            foreground="#475569",
            wraplength=580,
        ).grid(row=2, column=0, sticky="w", pady=(8, 0))

        buttons = ttk.Frame(body)
        buttons.grid(row=3, column=0, sticky="e", pady=(10, 0))
        ttk.Button(buttons, text="Cancel", command=self.window.destroy).pack(side="left")
        self.apply_button = ttk.Button(
            buttons, text="Apply" if editing else "Add operation", command=self._apply
        )
        self.apply_button.pack(side="left", padx=(8, 0))

    @staticmethod
    def _tab(notebook: ttk.Notebook, title: str) -> ttk.Frame:
        frame = ttk.Frame(notebook, padding=12)
        frame.columnconfigure(1, weight=1)
        notebook.add(frame, text=title)
        return frame

    def _meta_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        key: str,
        choices: tuple[str, ...] = (),
        readonly: bool = False,
    ) -> int:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=2)
        if choices:
            ttk.Combobox(
                parent,
                textvariable=self.meta[key],
                values=choices,
                state="readonly" if readonly else "normal",
            ).grid(row=row, column=1, sticky="ew", pady=2)
        else:
            ttk.Entry(parent, textvariable=self.meta[key]).grid(row=row, column=1, sticky="ew", pady=2)
        return row + 1

    def _column_field(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        key: str,
        values: Mapping[str, object],
        choices: tuple[str, ...] = (),
    ) -> None:
        variable = tk.StringVar(value=str(values[key]))
        self.variables[key] = variable
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=4)
        ttk.Combobox(parent, textvariable=variable, values=choices).grid(
            row=row, column=1, sticky="ew", pady=4
        )

    def _boolean_field(
        self, parent: ttk.Frame, row: int, label: str, key: str, values: Mapping[str, object]
    ) -> None:
        variable = tk.BooleanVar(value=bool(values[key]))
        self.variables[key] = variable
        ttk.Checkbutton(parent, text=label, variable=variable).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=4
        )

    def _number_field(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        key: str,
        values: Mapping[str, object],
        unit: str = "",
        *,
        integer: bool = False,
    ) -> None:
        variable: tk.Variable
        variable = tk.IntVar(value=int(values[key])) if integer else tk.DoubleVar(value=float(values[key]))
        self.variables[key] = variable
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=4)
        field = ttk.Frame(parent)
        field.grid(row=row, column=1, sticky="ew", pady=4)
        ttk.Entry(field, textvariable=variable, width=18).pack(side="left")
        if unit:
            ttk.Label(field, text=unit).pack(side="left", padx=(6, 0))

    def _choice_field(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        key: str,
        values: Mapping[str, object],
        choices: tuple[object, ...],
    ) -> None:
        variable = tk.StringVar(value=str(values[key]))
        self.variables[key] = variable
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=4)
        ttk.Combobox(
            parent, textvariable=variable, values=tuple(map(str, choices)), state="readonly"
        ).grid(row=row, column=1, sticky="ew", pady=4)

    def parameters(self) -> dict[str, object]:
        result: dict[str, Any] = {key: variable.get() for key, variable in self.variables.items()}
        result["axis"] = int(result["axis"])
        return result

    def _validate(self, parameters: Mapping[str, object]) -> None:
        for key in ("structure_column", "output_column", "name_column", "path_column", "atom_count_column"):
            if not str(parameters[key]).strip():
                raise ValueError(f"{key.replace('_', ' ').title()} cannot be empty")
        if float(parameters["tolerance"]) <= 0:
            raise ValueError("Height tolerance must be greater than zero")
        minimum = int(parameters["min_clusters"])
        maximum = int(parameters["max_clusters"])
        if minimum < 1 or maximum < minimum:
            raise ValueError("Cluster limits require 1 ≤ minimum ≤ maximum")
        if int(parameters["kmeans_n_init"]) < 1 or int(parameters["kmeans_max_iter"]) < 1:
            raise ValueError("K-means initializations and iterations must be positive")
        if float(parameters["knee_sensitivity"]) <= 0:
            raise ValueError("Knee sensitivity must be greater than zero")

    def _apply(self) -> None:
        try:
            parameters = self.parameters()
            self._validate(parameters)
            metadata = {key: value.get().strip() for key, value in self.meta.items()}
            self._on_apply(parameters, metadata)
        except (tk.TclError, TypeError, ValueError) as exc:
            messagebox.showerror("Invalid layer-count parameters", str(exc), parent=self.window)
            return
        self.window.destroy()
