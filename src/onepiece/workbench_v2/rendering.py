"""Backend-owned rendering of declared workflow views."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
import pandas as pd

from onepiece.dataframe_graph import column_value_counts
from onepiece.phase_diagrams import (
    build_fixed_temperature_phase_intervals,
    build_h2_h2o_temperature_phase_diagram,
)
from onepiece.regression import fit_linear_regression, fit_polynomial_regression

from .safe_plotting import apply_plot_snippet, validate_plot_snippet

if TYPE_CHECKING:
    from .graph import DataFrameGraph, ViewSpec
    from .session import WorkspaceSession


DEFAULT_VIEW_COLUMNS: dict[str, dict[str, str]] = {
    "pie": {"column": "Name"},
    "xy": {"x": "alloy_percent", "y": "G_alloy_500K_per_modi_eV"},
    "reaction_diagram": {"x": "state_order", "y": "G_reaction_500K_eV"},
    "reaction_profile": {
        "energy": "G_reaction_500K_eV",
        "state_order": "state_order",
        "state_label": "reaction_state",
        "series": "adsorbate_ref_name",
    },
    "adsorbate_comparison": {
        "energy": "G_reaction_500K_eV",
        "series": "adsorbate_ref_name",
    },
    "value_per_category": {"category": "facet", "value": "E"},
    "adsorption_bump": {
        "energy": "G_reaction_500K_eV",
        "state_order": "state_order",
        "state_label": "reaction_state",
        "series": "adsorbate_ref_name",
        "label": "calculation_label",
    },
    "adsorption_waterfall": {
        "energy": "G_reaction_500K_eV",
        "state_order": "state_order",
        "state_label": "reaction_state",
        "series": "adsorbate_ref_name",
        "label": "calculation_label",
    },
    "dataframe_difference_waterfall": {
        "merge_key": "reaction_state",
        "value": "adsE",
    },
    "phase_temperature": {
        "expression": "Sympy_muO_phase_per_Area_eV",
        "label": "alloy_percent",
    },
    "phase_fixed_temperature": {
        "expression": "Sympy_muO_phase_per_Area_eV",
        "label": "alloy_percent",
        "color": "alloy_percent",
    },
}

REACTION_DIAGRAM_VIEW_DEFAULTS: dict[str, object] = {
    "title": "",
    "level_half_width": 0.25,
    "connect_levels": True,
    "separate_coincident_levels": True,
    "show_step_differences": True,
    "difference_column": "next_step_free_energy_difference_eV",
    "difference_label_layout": "aligned_zero_bands",
    "difference_label_auto_x_values": [1, 2, 12],
    "plot_preamble": "# Example: fig.update_layout(title='Reaction diagram')",
    "plot_postamble": (
        "for annotation in annotations:\n"
        "    fig.add_annotation(**annotation)"
    ),
    "legend_ncol": 6,
    "legend_position": "top_center",
    "font_sizes": {
        "title": 18,
        "plot_labels": 11,
        "legend": 12,
        "ticks": 12,
        "axis_labels": 14,
    },
    "x_axis_label": "Requested intermediate",
    "y_axis_label": "Adsorption free energy per adsorbate / eV",
    "figure_width": 1300,
    "figure_height": 760,
}
DEFAULT_XY_X_COLUMNS: tuple[str, ...] = (
    "average_Ga_GCN",
    "average_Zn_GCN",
    "alloy_percent",
)
DEFAULT_PHASE_EXPRESSION_COLUMNS: tuple[str, ...] = (
    "Sympy_muO_phase_per_Area_eV",
    "Sympy_muO_phase_per_volume_eV",
)


def _numeric_plot_series(values: pd.Series) -> pd.Series:
    """Coerce ordinary and SymPy numeric scalars for plotting."""

    converted = pd.to_numeric(values, errors="coerce")
    missing = converted.isna() & values.notna()
    if missing.any():
        converted.loc[missing] = values.loc[missing].map(
            lambda value: _float_or_nan(value)
        )
    return converted


def _float_or_nan(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return float("nan")


def _networkx_bump_state_order(
    display: pd.DataFrame,
    *,
    state_order: str,
    series: str,
    rank_column: str,
) -> list[object]:
    """Approximate the open state path with minimum adjacent rank movement."""

    pivot = display.pivot(index=state_order, columns=series, values=rank_column)
    original = pivot.index.tolist()
    if len(original) < 3:
        return original
    missing_rank = float(display[series].nunique(dropna=False) + 1)
    vectors = pivot.fillna(missing_rank)
    graph = nx.complete_graph(original)
    for left, right in graph.edges:
        graph[left][right]["weight"] = float(
            (vectors.loc[left] - vectors.loc[right]).abs().sum()
        )
    path = list(
        nx.approximation.traveling_salesman_problem(
            graph,
            cycle=False,
            weight="weight",
        )
    )
    positions = {value: position for position, value in enumerate(original)}
    reversed_path = list(reversed(path))
    return min(path, reversed_path, key=lambda values: tuple(positions[value] for value in values))


def _exact_bump_state_order(
    display: pd.DataFrame,
    *,
    state_order: str,
    series: str,
    rank_column: str,
) -> list[object]:
    """Find the globally minimum open rank-movement path with Held--Karp DP."""

    pivot = display.pivot(index=state_order, columns=series, values=rank_column)
    states = pivot.index.tolist()
    count = len(states)
    if count < 3:
        return states
    missing_rank = float(display[series].nunique(dropna=False) + 1)
    vectors = pivot.fillna(missing_rank).to_numpy(dtype=float)
    costs = np.abs(vectors[:, None, :] - vectors[None, :, :]).sum(axis=2)
    # (visited mask, last state) -> (minimum total cost, predecessor)
    dynamic: dict[tuple[int, int], tuple[float, int]] = {
        (1 << state, state): (0.0, -1) for state in range(count)
    }
    for mask in range(1, 1 << count):
        for last in range(count):
            if not mask & (1 << last):
                continue
            previous_mask = mask ^ (1 << last)
            if previous_mask == 0:
                continue
            candidates = (
                (dynamic[(previous_mask, previous)][0] + float(costs[previous, last]), previous)
                for previous in range(count)
                if previous_mask & (1 << previous)
            )
            dynamic[(mask, last)] = min(candidates, key=lambda item: (item[0], item[1]))
    full_mask = (1 << count) - 1
    _, last = min(
        (dynamic[(full_mask, state)][0], state) for state in range(count)
    )
    path_indices: list[int] = []
    mask = full_mask
    while last >= 0:
        path_indices.append(last)
        _, previous = dynamic[(mask, last)]
        mask ^= 1 << last
        last = previous
    path_indices.reverse()
    reverse = list(reversed(path_indices))
    path_indices = min(path_indices, reverse)
    return [states[index] for index in path_indices]


def _composition_element(label: object) -> str | None:
    match = re.search(r"%\s*([A-Z][a-z]?)\s*$", str(label))
    return match.group(1) if match else None


def _composition_label(value: object, element: str) -> str:
    match = re.fullmatch(
        r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(?:%\s*[A-Z][a-z]?)?\s*", str(value)
    )
    if match is None:
        return str(value)
    number = float(match.group(1))
    return f"{number:.1f} % {element}" if math.isfinite(number) else str(value)


class ViewRenderService:
    """Create Plotly figures from graph declarations and backend frames."""

    def __init__(self, session: WorkspaceSession) -> None:
        self.session = session

    def render(self, graph: DataFrameGraph, view_id: str) -> object:
        view = graph.views[view_id]
        config = dict(view.parameters.get("config", view.parameters))
        if view.source_nodes and all(
            (summary := self.session.access.summary(node_id)) is not None
            and summary.row_count == 0
            for node_id in view.source_nodes
        ):
            return self._empty(view)
        renderers = {
            "pie": self._pie,
            "xy": self._xy,
            "reaction_diagram": self._reaction_diagram,
            "reaction_profile": self._reaction,
            "adsorbate_comparison": self._adsorbate,
            "value_per_category": self._value_per_category,
            "adsorption_bump": self._adsorption_bump,
            "adsorption_waterfall": self._adsorption_waterfall,
            "dataframe_difference_waterfall": self._dataframe_difference_waterfall,
            "waterfall": self._waterfall,
            "paired_pathway_waterfall": self._waterfall,
            "pathway_difference_waterfall": self._waterfall,
            "phase_temperature": self._phase_temperature,
            "phase_fixed_temperature": self._phase_fixed_temperature,
            "phase_operating_conditions": self._phase_temperature,
        }
        try:
            renderer = renderers[view.view_type]
        except KeyError as exc:
            raise ValueError(f"V2 does not have a renderer for {view.view_type!r}") from exc
        figure = renderer(graph, view, config)
        if figure.__class__.__module__.startswith("plotly."):
            preamble = str(config.get("plot_preamble", ""))
            postamble = str(config.get("plot_postamble", ""))
            validate_plot_snippet(preamble, backend="plotly")
            validate_plot_snippet(postamble, backend="plotly")
            pending_annotations = tuple(
                getattr(figure, "_onepiece_pending_annotations", ())
            )
            apply_plot_snippet(
                preamble,
                backend="plotly",
                fig=figure,
                annotations=pending_annotations,
            )
            self._apply_plotly_typography(figure, config)
            self._apply_horizontal_lines(figure, config)
            if postamble.strip():
                apply_plot_snippet(
                    postamble,
                    backend="plotly",
                    fig=figure,
                    annotations=pending_annotations,
                )
            else:
                for annotation in pending_annotations:
                    figure.add_annotation(**annotation)
            self._apply_plotly_legend(figure, config)
        elif view.view_type in {"phase_temperature", "phase_operating_conditions"}:
            self._apply_matplotlib_horizontal_lines(figure, config)
            self._apply_matplotlib_legend(figure, config)
        else:
            self._apply_matplotlib_legend(figure, config)
        return figure

    def _apply_plotly_legend(self, figure: object, config: dict[str, object]) -> None:
        """Apply the shared legend contract to a Plotly figure."""

        if "legend_show" not in config:
            return
        show = bool(config.get("legend_show", True))
        title = str(config.get("legend_title", ""))
        orientation = str(config.get("legend_orientation", "auto"))
        ncol = max(1, int(config.get("legend_ncol", 1)))
        settings: dict[str, object] = {
            "title": {"text": title},
            "font": {"size": self._font(config, "legend", 10)},
            "tracegroupgap": float(config.get("legend_labelspacing", 0.5)) * 10.0,
        }
        if orientation in {"horizontal", "vertical"}:
            settings["orientation"] = "h" if orientation == "horizontal" else "v"
        if orientation == "horizontal":
            settings.update(entrywidthmode="fraction", entrywidth=1.0 / ncol)
        location = str(config.get("legend_location", "auto"))
        positions = {
            "upper center": {"x": 0.5, "y": 1.02, "xanchor": "center", "yanchor": "bottom"},
            "lower center": {"x": 0.5, "y": -0.18, "xanchor": "center", "yanchor": "top"},
            "center right": {"x": 1.02, "y": 0.5, "xanchor": "left", "yanchor": "middle"},
            "upper right": {"x": 1.0, "y": 1.0, "xanchor": "right", "yanchor": "top"},
            "upper left": {"x": 0.0, "y": 1.0, "xanchor": "left", "yanchor": "top"},
            "lower right": {"x": 1.0, "y": 0.0, "xanchor": "right", "yanchor": "bottom"},
            "lower left": {"x": 0.0, "y": 0.0, "xanchor": "left", "yanchor": "bottom"},
        }
        settings.update(positions.get(location, {}))
        bbox_x = str(config.get("legend_bbox_x", "")).strip()
        bbox_y = str(config.get("legend_bbox_y", "")).strip()
        if bbox_x and bbox_y:
            settings.update(x=float(bbox_x), y=float(bbox_y))
        figure.update_layout(showlegend=show, legend=settings)

    def _apply_matplotlib_legend(self, figure: object, config: dict[str, object]) -> None:
        """Rebuild existing Matplotlib legends with the saved ``legend`` arguments."""

        if "legend_show" not in config or not hasattr(figure, "get_axes"):
            return
        show = bool(config.get("legend_show", True))
        for axis in figure.get_axes():
            legend = axis.get_legend()
            if legend is None:
                continue
            if not show:
                legend.set_visible(False)
                continue
            handles = list(getattr(legend, "legend_handles", ()))
            labels = [text.get_text() for text in legend.get_texts()]
            existing_title = legend.get_title().get_text()
            location = str(config.get("legend_location", "auto"))
            kwargs: dict[str, object] = {
                "ncol": max(1, int(config.get("legend_ncol", 1))),
                "title": str(config.get("legend_title", existing_title)),
                "frameon": bool(config.get("legend_frameon", True)),
                "fancybox": bool(config.get("legend_fancybox", True)),
                "shadow": bool(config.get("legend_shadow", False)),
                "framealpha": float(config.get("legend_framealpha", 0.8)),
                "markerscale": float(config.get("legend_markerscale", 1.0)),
                "labelspacing": float(config.get("legend_labelspacing", 0.5)),
                "columnspacing": float(config.get("legend_columnspacing", 2.0)),
                "handlelength": float(config.get("legend_handlelength", 2.0)),
                "handletextpad": float(config.get("legend_handletextpad", 0.8)),
                "borderpad": float(config.get("legend_borderpad", 0.4)),
                "borderaxespad": float(config.get("legend_borderaxespad", 0.5)),
                "fontsize": self._font(config, "legend", 10),
            }
            if location != "auto":
                kwargs["loc"] = location
            bbox_x = str(config.get("legend_bbox_x", "")).strip()
            bbox_y = str(config.get("legend_bbox_y", "")).strip()
            if bbox_x and bbox_y:
                kwargs["bbox_to_anchor"] = (float(bbox_x), float(bbox_y))
            legend.remove()
            axis.legend(handles, labels, **kwargs)

    def _apply_matplotlib_horizontal_lines(
        self, figure: object, config: dict[str, object]
    ) -> None:
        """Apply saved reference lines directly to native Matplotlib axes."""

        dash_styles = {"solid": "-", "dash": "--", "dot": ":", "dashdot": "-."}
        for position, raw in enumerate(config.get("horizontal_lines", ()), start=1):
            if not isinstance(raw, dict):
                raise ValueError(f"Horizontal line {position} must be an object")
            y_value = float(raw["y"])
            label = str(raw.get("label", "")).strip()
            if not math.isfinite(y_value) or not label:
                raise ValueError(
                    f"Horizontal line {position} needs a finite Y value and label"
                )
            color = str(raw.get("color", "#202020"))
            for axis in figure.axes:
                axis.axhline(
                    y_value,
                    color=color,
                    linewidth=float(raw.get("width", 1.2)),
                    linestyle=dash_styles.get(str(raw.get("dash", "dash")), "--"),
                    zorder=4,
                )
                axis.text(
                    0.01,
                    y_value,
                    label,
                    transform=axis.get_yaxis_transform(),
                    color=color,
                    fontsize=float(raw.get("label_font_size", 10)),
                    ha="left",
                    va="bottom",
                    zorder=5,
                )

    def _apply_horizontal_lines(
        self, figure: object, config: dict[str, object]
    ) -> None:
        """Apply declared user reference lines to every Cartesian subplot."""

        raw_lines = config.get("horizontal_lines", ())
        if raw_lines in (None, ()):
            return
        if not isinstance(raw_lines, list):
            raise ValueError("horizontal_lines must be a list of line declarations")
        for position, raw in enumerate(raw_lines, start=1):
            if not isinstance(raw, dict):
                raise ValueError(f"Horizontal line {position} must be an object")
            try:
                y_value = float(raw["y"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Horizontal line {position} needs a finite numeric y value"
                ) from exc
            if not math.isfinite(y_value):
                raise ValueError(
                    f"Horizontal line {position} needs a finite numeric y value"
                )
            label = str(raw.get("label", "")).strip()
            if not label:
                raise ValueError(f"Horizontal line {position} needs a text label")
            color = str(raw.get("color", "#202020"))
            dash = str(raw.get("dash", "dash"))
            width = float(raw.get("width", 1.2))
            if not math.isfinite(width) or width <= 0:
                raise ValueError(f"Horizontal line {position} width must be positive")
            label_font_size = float(
                raw.get(
                    "label_font_size",
                    dict(config.get("font_sizes", {})).get("plot_labels", 10),
                )
            )
            if not math.isfinite(label_font_size) or not 1 <= label_font_size <= 40:
                raise ValueError(
                    f"Horizontal line {position} label font must be between 1 and 40 pt"
                )
            figure.add_hline(
                y=y_value,
                line_color=color,
                line_dash=dash,
                line_width=width,
                annotation_text=label,
                annotation_font_size=label_font_size,
                annotation_position=str(raw.get("label_position", "top left")),
                row="all",
                col="all",
                exclude_empty_subplots=True,
            )

    def _waterfall(
        self, graph: DataFrameGraph, view: ViewSpec, config: dict[str, object]
    ) -> object:
        """Pass declared DataFrame columns directly to Plotly Waterfall traces."""

        import plotly.graph_objects as go

        traces = config.get("traces")
        if traces is None:
            traces = [{
                "node_id": node_id,
                "x_column": config.get("x_column", "waterfall_x"),
                "y_column": config.get("y_column", "waterfall_y"),
                "measure_column": config.get("measure_column", "waterfall_measure"),
                "trace_kwargs": config.get("trace_kwargs", {}),
            } for node_id in view.source_nodes]
        if not isinstance(traces, list) or not traces:
            raise ValueError("Waterfall config needs a non-empty traces list")
        figure = go.Figure()
        for declaration in traces:
            if not isinstance(declaration, dict):
                raise ValueError("Every waterfall trace declaration must be an object")
            node_id = str(declaration.get("node_id", ""))
            if node_id not in view.source_nodes:
                raise ValueError(f"Waterfall trace node {node_id!r} is not a view source")
            frame = self.session.frame_for_compute(node_id)
            x_column = str(declaration.get("x_column", "waterfall_x"))
            y_column = str(declaration.get("y_column", "waterfall_y"))
            measure_column = declaration.get("measure_column", "waterfall_measure")
            required = [x_column, y_column]
            if measure_column:
                required.append(str(measure_column))
            missing = [column for column in required if column not in frame]
            if missing:
                raise ValueError(f"Waterfall DataFrame is missing columns: {missing}")
            trace_kwargs = declaration.get("trace_kwargs", {})
            if not isinstance(trace_kwargs, dict):
                raise ValueError("waterfall trace_kwargs must be an object")
            kwargs = dict(trace_kwargs)
            kwargs["x"] = frame[x_column].tolist()
            kwargs["y"] = frame[y_column].tolist()
            if measure_column:
                kwargs["measure"] = frame[str(measure_column)].tolist()
            column_bindings = declaration.get(
                "column_bindings", config.get("column_bindings", {})
            )
            if not isinstance(column_bindings, dict):
                raise ValueError("waterfall column_bindings must be an object")
            for plotly_argument, column in column_bindings.items():
                if str(column) not in frame:
                    raise ValueError(f"Waterfall DataFrame is missing column: {column}")
                kwargs[str(plotly_argument)] = frame[str(column)].tolist()
            figure.add_trace(go.Waterfall(**kwargs))
        layout_kwargs = config.get("layout_kwargs", {})
        if not isinstance(layout_kwargs, dict):
            raise ValueError("waterfall layout_kwargs must be an object")
        figure.update_layout(**layout_kwargs)
        return figure

    def _dataframe_difference_waterfall(
        self, graph: DataFrameGraph, view: ViewSpec, config: dict[str, object]
    ) -> object:
        """Merge two frames transiently and plot left-minus-right values.

        The merged comparison frame exists only for this render.  It is never
        published to the executor or added to the workflow canvas.
        """

        import plotly.graph_objects as go

        if len(view.source_nodes) < 2:
            raise ValueError("DataFrame difference waterfall needs two source DataFrames")
        left_node = str(config.get("left_node_id", view.source_nodes[0]))
        right_node = str(config.get("right_node_id", view.source_nodes[1]))
        left = self.session.frame_for_compute(left_node).copy()
        right = self.session.frame_for_compute(right_node).copy()
        left_key = str(config.get("left_merge_column", config.get("merge_column", "reaction_state")))
        right_key = str(config.get("right_merge_column", config.get("merge_column", left_key)))
        left_value = str(config.get("left_value_column", "adsE"))
        right_value = str(config.get("right_value_column", "adsE"))
        for side, frame, key, value in (
            ("left", left, left_key, left_value),
            ("right", right, right_key, right_value),
        ):
            missing = [column for column in (key, value) if column not in frame]
            if missing:
                raise ValueError(f"{side.title()} comparison DataFrame is missing columns: {missing}")
        for side, frame in (("left", left), ("right", right)):
            filter_column = str(config.get(f"{side}_filter_column", ""))
            if filter_column:
                if filter_column not in frame:
                    raise ValueError(f"{side.title()} filter column {filter_column!r} is missing")
                frame.drop(
                    frame.index[
                        frame[filter_column].astype(str)
                        != str(config.get(f"{side}_filter_value", ""))
                    ],
                    inplace=True,
                )
        duplicate_policy = str(config.get("duplicate_policy", "minimum"))

        def comparison_rows(frame: pd.DataFrame, key: str, value: str) -> pd.DataFrame:
            columns = list(dict.fromkeys([key, value, *(
                column for column in ("fmax", "Name") if column in frame
            )]))
            prepared = frame[columns].copy()
            prepared[value] = pd.to_numeric(prepared[value], errors="coerce")
            prepared = prepared.dropna(subset=[key, value])
            if prepared[key].duplicated(keep=False).any():
                if duplicate_policy != "minimum":
                    raise ValueError(
                        "Difference waterfall merge keys must be unique after filtering"
                    )
                sort_columns = [value]
                if "fmax" in prepared:
                    prepared["fmax"] = pd.to_numeric(prepared["fmax"], errors="coerce")
                    sort_columns.append("fmax")
                if "Name" in prepared:
                    sort_columns.append("Name")
                prepared = prepared.sort_values(sort_columns, na_position="last", kind="mergesort")
                prepared = prepared.groupby(key, dropna=False, sort=False).head(1)
            return prepared[[key, value]]

        left_part = comparison_rows(left, left_key, left_value).rename(
            columns={left_key: "_merge_key", left_value: "_left_value"}
        )
        right_part = comparison_rows(right, right_key, right_value).rename(
            columns={right_key: "_merge_key", right_value: "_right_value"}
        )
        left_part = left_part.dropna(subset=["_merge_key", "_left_value"])
        right_part = right_part.dropna(subset=["_merge_key", "_right_value"])
        duplicate_left = left_part["_merge_key"].duplicated(keep=False)
        duplicate_right = right_part["_merge_key"].duplicated(keep=False)
        if duplicate_left.any() or duplicate_right.any():
            raise ValueError(
                "Difference waterfall merge keys must be unique after filtering; "
                "prepare or filter each source to one row per key"
            )
        comparison = left_part.merge(right_part, on="_merge_key", how="inner", validate="one_to_one")
        comparison["_left_value"] = pd.to_numeric(comparison["_left_value"], errors="coerce")
        comparison["_right_value"] = pd.to_numeric(comparison["_right_value"], errors="coerce")
        comparison = comparison.dropna(subset=["_left_value", "_right_value"])
        if comparison.empty:
            return self._empty(view)
        comparison["_difference"] = comparison["_left_value"] - comparison["_right_value"]
        order = config.get("category_order", ())
        if isinstance(order, (list, tuple)) and order:
            positions = {str(value): position for position, value in enumerate(order)}
            if bool(config.get("include_only_categories", False)):
                comparison = comparison.loc[
                    comparison["_merge_key"].astype(str).isin(positions)
                ].copy()
            comparison["_order"] = comparison["_merge_key"].astype(str).map(positions).fillna(len(positions))
            comparison = comparison.sort_values(["_order", "_merge_key"], kind="mergesort")
        else:
            comparison = comparison.sort_values("_merge_key", kind="mergesort")
        return_to_zero = config.get("return_to_zero", ())
        if isinstance(return_to_zero, str):
            return_to_zero = (return_to_zero,)
        if isinstance(return_to_zero, (list, tuple)):
            for target_key in return_to_zero:
                target = comparison["_merge_key"].astype(str).eq(str(target_key))
                if not target.any():
                    raise ValueError(
                        f"Return-to-zero step {str(target_key)!r} is missing from the DataFrame"
                    )
                preceding_sum = float(comparison.loc[~target, "_difference"].sum())
                comparison.loc[target, "_difference"] = -preceding_sum
        label_map = config.get("category_labels", {})
        if not isinstance(label_map, dict):
            label_map = {}
        labels = [
            str(label_map.get(str(value), value))
            for value in comparison["_merge_key"].astype(str)
        ]
        differences = comparison["_difference"].astype(float).tolist()
        custom = comparison[["_left_value", "_right_value", "_difference"]].to_numpy().tolist()
        total = float(sum(differences))
        show_total = bool(config.get("show_total", True))
        if show_total:
            custom.append([np.nan, np.nan, total])
        plot_labels = [*labels, "Total"] if show_total else labels
        plot_y = [*differences, 0.0] if show_total else differences
        plot_measure = [*('relative' for _ in differences), "total"] if show_total else [
            "relative" for _ in differences
        ]
        plot_text = (
            [*(f"{value:+.2f}" for value in differences), f"{total:+.2f}"]
            if show_total else [f"{value:+.2f}" for value in differences]
        ) if bool(config.get("show_values", True)) else None
        figure = go.Figure(
            go.Waterfall(
                name=str(config.get("series_name", "Alloy − pure metal")),
                x=plot_labels,
                y=plot_y,
                measure=plot_measure,
                customdata=custom,
                text=plot_text,
                textposition=(
                    str(config.get("difference_label_position", "outside"))
                    if plot_text is not None
                    else "none"
                ),
                connector={"line": {"color": "#64748b", "width": 1}},
                increasing={"marker": {"color": str(config.get("increasing_color", "#CC6F47"))}},
                decreasing={"marker": {"color": str(config.get("decreasing_color", "#5477C4"))}},
                totals={"marker": {"color": str(config.get("total_color", "#334155"))}},
                hovertemplate=(
                    "%{x}<br>Alloy: %{customdata[0]:+.3f} eV"
                    "<br>Pure metal: %{customdata[1]:+.3f} eV"
                    "<br>Plotted difference: %{customdata[2]:+.3f} eV<extra></extra>"
                ),
            )
        )
        figure.update_layout(
            title=str(config.get("title", view.title or "Alloy − pure metal")),
            xaxis_title=str(config.get("x_axis_label", left_key)),
            yaxis_title=str(config.get("y_axis_label", "Energy difference / eV")),
            waterfallgap=0.25,
            width=int(config.get("figure_width", 1100)),
            height=int(config.get("figure_height", 700)),
            template="plotly_white",
            showlegend=False,
        )
        figure.update_xaxes(categoryorder="array", categoryarray=plot_labels, tickangle=-35)
        return figure

    def _xy(
        self, graph: DataFrameGraph, view: ViewSpec, config: dict[str, object]
    ) -> object:
        import plotly.graph_objects as go

        raw_series = config.get("series", ())
        if not isinstance(raw_series, list) or not raw_series:
            node_id = str(config.get("node_id", view.source_nodes[0] if view.source_nodes else ""))
            frame = self.session.frame_for_compute(node_id)
            x_column = next(
                (name for name in DEFAULT_XY_X_COLUMNS if name in frame),
                DEFAULT_VIEW_COLUMNS["xy"]["x"],
            )
            raw_series = [
                {
                    "node_id": node_id,
                    "x": x_column,
                    "y": DEFAULT_VIEW_COLUMNS["xy"]["y"],
                }
            ]
        figure = go.Figure()
        combined_x: list[np.ndarray] = []
        combined_y: list[np.ndarray] = []
        labels: list[tuple[str, str]] = []
        series_values: list[tuple[np.ndarray, np.ndarray, str, object, str, int]] = []
        for position, raw in enumerate(raw_series, start=1):
            if not isinstance(raw, dict):
                raise ValueError(f"X/Y series {position} must be an object")
            node_id = str(raw.get("node_id", ""))
            frame = self.session.frame_for_compute(node_id)
            x_column = str(
                raw.get("x")
                or next(
                    (name for name in DEFAULT_XY_X_COLUMNS if name in frame),
                    DEFAULT_VIEW_COLUMNS["xy"]["x"],
                )
            )
            y_column = str(raw.get("y") or DEFAULT_VIEW_COLUMNS["xy"]["y"])
            missing = [name for name in (x_column, y_column) if name not in frame]
            if missing:
                raise ValueError(f"X/Y series {position} is missing columns: {missing}")
            x_values = _numeric_plot_series(frame[x_column])
            y_values = _numeric_plot_series(frame[y_column])
            valid = x_values.notna() & y_values.notna()
            x = x_values.loc[valid].to_numpy(dtype=float)
            y = y_values.loc[valid].to_numpy(dtype=float)
            finite = np.isfinite(x) & np.isfinite(y)
            x, y = x[finite], y[finite]
            labels.append((x_column, y_column))
            series_label = str(
                raw.get(
                    "label",
                    f"{position}: {graph.nodes[node_id].name} · {y_column} vs {x_column}",
                )
            )
            color = raw.get("color")
            series_values.append(
                (
                    x,
                    y,
                    series_label,
                    color,
                    str(raw.get("regression", "")),
                    int(raw.get("polynomial_order", 2)),
                )
            )

        excluded_points = 0
        sigma_filter_enabled = bool(config.get("standard_deviation_filter", False))
        sigma_threshold = int(config.get("standard_deviations", 3))
        if sigma_threshold < 1:
            raise ValueError("Standard-deviation threshold must be at least 1")
        if sigma_filter_enabled and series_values and any(
            len(values[0]) for values in series_values
        ):
            pooled_x = np.concatenate([values[0] for values in series_values])
            pooled_y = np.concatenate([values[1] for values in series_values])
            x_mean, y_mean = float(np.mean(pooled_x)), float(np.mean(pooled_y))
            x_std, y_std = float(np.std(pooled_x)), float(np.std(pooled_y))
            filtered: list[tuple[np.ndarray, np.ndarray, str, object, str, int]] = []
            for x, y, series_label, color, model, polynomial_order in series_values:
                keep_x = (
                    np.ones(len(x), dtype=bool)
                    if x_std == 0.0
                    else np.abs(x - x_mean) <= sigma_threshold * x_std
                )
                keep_y = (
                    np.ones(len(y), dtype=bool)
                    if y_std == 0.0
                    else np.abs(y - y_mean) <= sigma_threshold * y_std
                )
                keep = keep_x & keep_y
                excluded_points += int((~keep).sum())
                filtered.append(
                    (x[keep], y[keep], series_label, color, model, polynomial_order)
                )
            series_values = filtered

        for x, y, series_label, color, _model, _polynomial_order in series_values:
            combined_x.append(x)
            combined_y.append(y)
            marker = {"opacity": 0.8}
            if color:
                marker["color"] = color
            figure.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="markers",
                    name=series_label,
                    marker=marker,
                )
            )
        all_x = np.concatenate(combined_x) if combined_x else np.asarray([])
        all_y = np.concatenate(combined_y) if combined_y else np.asarray([])
        regression_feedback = ["Regression unavailable"] * len(series_values)
        regression_enabled = str(
            config.get("regression", "Linear regression")
        ) == "Linear regression"
        if regression_enabled and bool(config.get("regression_by_series", False)):
            regression_text: list[str] = []
            for index, (
                x,
                y,
                series_label,
                color,
                model,
                polynomial_order,
            ) in enumerate(series_values):
                if len(x) < 2 or np.unique(x).size < 2:
                    continue
                if model == "Polynomial regression":
                    regression = fit_polynomial_regression(
                        x, y, order=polynomial_order
                    )
                    line_x = np.linspace(float(np.min(x)), float(np.max(x)), 200)
                    figure.add_trace(
                        go.Scatter(
                            x=line_x,
                            y=np.polyval(regression.coefficients, line_x),
                            mode="lines",
                            line={"color": color, "dash": "dot"},
                            name=(
                                f"{series_label} order-{polynomial_order} fit "
                                f"(R² = {regression.r_squared:.3f})"
                            ),
                        )
                    )
                    feedback = (
                        f"order {polynomial_order} polynomial · "
                        f"R² = {regression.r_squared:.3f}"
                    )
                    regression_feedback[index] = feedback
                    regression_text.append(f"{series_label}: {feedback}")
                    continue
                regression = fit_linear_regression(x, y)
                line_x = np.asarray([float(np.min(x)), float(np.max(x))])
                figure.add_trace(go.Scatter(
                    x=line_x,
                    y=regression.slope * line_x + regression.intercept,
                    mode="lines",
                    line={"color": color, "dash": "dash"},
                    name=f"{series_label} fit (R² = {regression.r_squared:.3f})",
                ))
                sign = "+" if regression.intercept >= 0 else "−"
                feedback = (
                    f"y = {regression.slope:.3f}x {sign} "
                    f"{abs(regression.intercept):.3f} · R² = {regression.r_squared:.3f}"
                )
                regression_feedback[index] = feedback
                regression_text.append(f"{series_label}: {feedback}")
            if regression_text:
                figure.add_annotation(x=0.98, y=0.03, xref="paper", yref="paper", text="<br>".join(regression_text), showarrow=False, xanchor="right", yanchor="bottom")
        elif regression_enabled and len(all_x) >= 2 and np.unique(all_x).size >= 2:
            regression = fit_linear_regression(all_x, all_y)
            line_x = np.asarray([float(np.min(all_x)), float(np.max(all_x))])
            figure.add_trace(go.Scatter(x=line_x, y=regression.slope * line_x + regression.intercept, mode="lines", name="Linear regression"))
            sign = "+" if regression.intercept >= 0 else "−"
            equation = (
                f"y = {regression.slope:.3f}x {sign} "
                f"{abs(regression.intercept):.3f} · R² = {regression.r_squared:.3f}"
            )
            figure.add_annotation(x=0.98, y=0.03, xref="paper", yref="paper", text=equation, showarrow=False, xanchor="right", yanchor="bottom")
            regression_feedback = [equation] * len(series_values)
        width = float(config.get("figure_width", 880))
        height = float(config.get("figure_height", 620))
        if width < 20:
            width *= 100
        if height < 20:
            height *= 100
        figure.update_layout(
            title=str(config.get("title", view.title or view.id)),
            xaxis_title=str(config.get("x_axis_label") or (labels[0][0] if len(labels) == 1 else "X values")),
            yaxis_title=str(config.get("y_axis_label") or (labels[0][1] if len(labels) == 1 else "Y values")),
            width=int(width), height=int(height), paper_bgcolor="white", plot_bgcolor="white",
        )
        figure.update_xaxes(gridcolor="#E2E8F0")
        figure.update_yaxes(gridcolor="#E2E8F0")
        filter_summary = (
            f" · {excluded_points:,} excluded by {sigma_threshold}σ"
            if sigma_filter_enabled
            else ""
        )
        figure._onepiece_xy_summary = (  # type: ignore[attr-defined]
            f"{len(all_x):,} total points · {len(series_values)} "
            f"{'series' if len(series_values) != 1 else 'series'}{filter_summary}"
        )
        figure._onepiece_xy_regressions = regression_feedback  # type: ignore[attr-defined]
        figure._onepiece_xy_excluded_points = excluded_points  # type: ignore[attr-defined]
        return figure

    def _reaction_diagram(
        self, graph: DataFrameGraph, view: ViewSpec, config: dict[str, object]
    ) -> object:
        """Draw discrete reaction energies as horizontal levels.

        The series declaration deliberately matches the X/Y view contract so
        one diagram can combine columns from several DataFrame nodes.  Optional
        ``filter_column``/``filter_value`` entries let a saved view select one
        pathway from a shared long-form DataFrame without materialising extra
        workflow nodes.
        """

        import plotly.graph_objects as go

        raw_series = config.get("series", ())
        if not isinstance(raw_series, list) or not raw_series:
            node_id = str(config.get("node_id", view.source_nodes[0] if view.source_nodes else ""))
            raw_series = [{
                "node_id": node_id,
                "x": DEFAULT_VIEW_COLUMNS["reaction_diagram"]["x"],
                "y": DEFAULT_VIEW_COLUMNS["reaction_diagram"]["y"],
            }]
        half_width = float(config.get("level_half_width", 0.25))
        if not math.isfinite(half_width) or half_width <= 0:
            raise ValueError("Reaction-diagram level half-width must be positive")
        connect_levels = bool(config.get("connect_levels", False))
        show_step_differences = bool(config.get("show_step_differences", False))
        difference_column = str(config.get("difference_column", "")).strip()
        difference_label_layout = str(
            config.get("difference_label_layout", "largest_empty_gap")
        )
        if difference_label_layout not in {
            "largest_empty_gap",
            "five_series_zero_split",
            "aligned_zero_bands",
        }:
            raise ValueError(
                "Reaction-diagram difference-label layout must be "
                "'largest_empty_gap', 'five_series_zero_split', or 'aligned_zero_bands'"
            )
        auto_label_x_values = {
            float(value) for value in config.get("difference_label_auto_x_values", ())
        }
        if show_step_differences and not difference_column:
            raise ValueError(
                "Reaction-diagram difference labels require a materialized difference column"
            )

        figure = go.Figure()
        labels: list[tuple[str, str]] = []
        tick_labels_by_x: dict[float, str] = {}
        point_count = 0
        difference_labels: list[tuple[int, float, float, float, str]] = []
        finite_energies: list[float] = []
        energies_by_x: dict[float, list[float]] = {}
        level_records: list[tuple[int, float, float, str, str | None]] = []
        for position, raw in enumerate(raw_series, start=1):
            if not isinstance(raw, dict):
                raise ValueError(f"Reaction-diagram series {position} must be an object")
            node_id = str(raw.get("node_id", ""))
            frame = self.session.frame_for_compute(node_id)
            filter_column = raw.get("filter_column")
            if filter_column is not None:
                filter_column = str(filter_column)
                if filter_column not in frame:
                    raise ValueError(
                        f"Reaction-diagram series {position} is missing filter column "
                        f"{filter_column!r}"
                    )
                frame = frame.loc[frame[filter_column] == raw.get("filter_value")]
            x_column = str(raw.get("x") or DEFAULT_VIEW_COLUMNS["reaction_diagram"]["x"])
            y_column = str(raw.get("y") or DEFAULT_VIEW_COLUMNS["reaction_diagram"]["y"])
            missing = [name for name in (x_column, y_column) if name not in frame]
            if show_step_differences and difference_column not in frame:
                missing.append(difference_column)
            if missing:
                raise ValueError(f"Reaction-diagram series {position} is missing columns: {missing}")
            tick_column = raw.get("tick_column")
            if tick_column is not None and str(tick_column) not in frame:
                raise ValueError(
                    f"Reaction-diagram series {position} is missing tick-label column "
                    f"{tick_column!r}"
                )
            values = pd.DataFrame({
                "x": pd.to_numeric(frame[x_column], errors="coerce"),
                "y": pd.to_numeric(frame[y_column], errors="coerce"),
                "tick": (
                    frame[str(tick_column)].astype("string")
                    if tick_column is not None
                    else pd.Series(pd.NA, index=frame.index, dtype="string")
                ),
                "difference": (
                    pd.to_numeric(frame[difference_column], errors="coerce")
                    if show_step_differences
                    else pd.Series(np.nan, index=frame.index, dtype=float)
                ),
            })
            if tick_column is not None:
                tick_candidates = values.dropna(subset=["x", "tick"])
                for x_value, tick_label in tick_candidates[["x", "tick"]].itertuples(index=False, name=None):
                    previous = tick_labels_by_x.setdefault(float(x_value), str(tick_label))
                    if previous != str(tick_label):
                        raise ValueError(
                            f"Reaction coordinate {x_value:g} has conflicting tick labels "
                            f"{previous!r} and {str(tick_label)!r}"
                        )
            values = values.dropna(subset=["x", "y"])
            values = values.loc[np.isfinite(values["x"]) & np.isfinite(values["y"])]
            values = values.sort_values("x", kind="stable")
            finite_energies.extend(values["y"].astype(float).tolist())
            for x_value, y_value in values[["x", "y"]].itertuples(index=False, name=None):
                energies_by_x.setdefault(float(x_value), []).append(float(y_value))
            segment_x: list[float | None] = []
            segment_y: list[float | None] = []
            for x_value, y_value in values[["x", "y"]].itertuples(index=False, name=None):
                segment_x.extend((float(x_value) - half_width, float(x_value) + half_width, None))
                segment_y.extend((float(y_value), float(y_value), None))
            if connect_levels and len(values) > 1:
                coordinates = list(values[["x", "y"]].itertuples(index=False, name=None))
                for (left_x, left_y), (right_x, right_y) in zip(
                    coordinates, coordinates[1:], strict=False
                ):
                    segment_x.extend(
                        (float(left_x) + half_width, float(right_x) - half_width, None)
                    )
                    segment_y.extend((float(left_y), float(right_y), None))
            label = str(
                raw.get(
                    "label",
                    f"{position}: {graph.nodes[node_id].name} · {y_column} vs {x_column}",
                )
            )
            line: dict[str, object] = {"width": float(raw.get("line_width", 3))}
            if raw.get("color"):
                line["color"] = raw["color"]
            if raw.get("line_dash"):
                line["dash"] = raw["line_dash"]
            label_color = str(line.get("color", "#334155"))
            for x_value, y_value in values[["x", "y"]].itertuples(index=False, name=None):
                level_records.append(
                    (
                        position,
                        float(x_value),
                        float(y_value),
                        label_color,
                        str(line.get("dash")) if line.get("dash") else None,
                    )
                )
            if show_step_differences:
                for x_value, y_value, difference in values[["x", "y", "difference"]].itertuples(
                    index=False, name=None
                ):
                    if pd.notna(difference) and math.isfinite(float(difference)):
                        difference_labels.append(
                            (
                                position,
                                float(x_value),
                                float(y_value),
                                float(difference),
                                label_color,
                            )
                        )
            figure.add_trace(go.Scatter(
                x=segment_x,
                y=segment_y,
                mode="lines",
                name=label,
                line=line,
                connectgaps=False,
                hovertemplate=f"{label}<br>x=%{{x:.2f}}<br>energy=%{{y:.3f}} eV<extra></extra>",
            ))
            labels.append((x_column, y_column))
            point_count += len(values)

        if bool(config.get("separate_coincident_levels", False)):
            coincident: dict[
                tuple[float, float],
                list[tuple[int, float, float, str, str | None]],
            ] = {}
            for record in level_records:
                coincident.setdefault(
                    (round(record[1], 10), round(record[2], 10)), []
                ).append(record)
            for records in coincident.values():
                if len(records) < 2:
                    continue
                records.sort(key=lambda item: item[0])
                slot_width = (2.0 * half_width) / len(records)
                for slot, (_position, x_value, y_value, color, dash) in enumerate(records):
                    slot_left = x_value - half_width + slot * slot_width
                    padding = 0.08 * slot_width
                    overlay_line: dict[str, object] = {"color": color, "width": 5}
                    if dash:
                        overlay_line["dash"] = dash
                    figure.add_trace(
                        go.Scatter(
                            x=(slot_left + padding, slot_left + slot_width - padding),
                            y=(y_value, y_value),
                            mode="lines",
                            line=overlay_line,
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )

        width = float(config.get("figure_width", 880))
        height = float(config.get("figure_height", 620))
        if width < 20:
            width *= 100
        if height < 20:
            height *= 100
        legend_ncol = int(config.get("legend_ncol", 1))
        if legend_ncol < 1:
            raise ValueError("Reaction-diagram legend columns must be at least 1")
        legend_position = str(config.get("legend_position", "auto"))
        if legend_position not in {"auto", "bottom_center", "top_center"}:
            raise ValueError(
                "Reaction-diagram legend position must be 'auto', 'bottom_center', or 'top_center'"
            )
        legend_layout: dict[str, object] = {}
        if legend_position == "bottom_center":
            legend_layout.update(
                orientation="h",
                x=0.5,
                xanchor="center",
                y=-0.28,
                yanchor="top",
                entrywidth=1.0 / legend_ncol,
                entrywidthmode="fraction",
            )
        elif legend_position == "top_center":
            legend_layout.update(
                orientation="h",
                x=0.5,
                xanchor="center",
                y=1.02,
                yanchor="bottom",
                entrywidth=1.0 / legend_ncol,
                entrywidthmode="fraction",
            )
        figure.update_layout(
            title=str(config.get("title", view.title or view.id)),
            xaxis_title=str(config.get("x_axis_label") or (labels[0][0] if len(labels) == 1 else "Reaction coordinate")),
            yaxis_title=str(config.get("y_axis_label") or (labels[0][1] if len(labels) == 1 else "Energy / eV")),
            width=int(width), height=int(height), paper_bgcolor="white", plot_bgcolor="white",
            legend=legend_layout,
        )
        pending_annotations: list[dict[str, object]] = []
        if show_step_differences and finite_energies:
            energy_min = min(finite_energies)
            energy_max = max(finite_energies)
            energy_span = max(energy_max - energy_min, 1.0)
            label_spacing = max(0.055 * energy_span, 0.16)
            clearance = max(0.045 * energy_span, 0.14)
            lower_bound = energy_min - 0.08 * energy_span
            upper_bound = energy_max + 0.08 * energy_span
            labels_by_x: dict[float, list[tuple[int, float, float, float, str]]] = {}
            for item in difference_labels:
                labels_by_x.setdefault(item[1], []).append(item)
            for x_value, labels_at_x in labels_by_x.items():
                labels_at_x.sort(key=lambda item: (-item[2], item[0]))
                fixed_y: tuple[float, ...] | None = None
                if difference_label_layout == "five_series_zero_split" and len(labels_at_x) == 5:
                    fixed_y = (0.65, 0.35, -0.25, -0.50, -0.75)
                elif difference_label_layout == "aligned_zero_bands" and x_value not in auto_label_x_values:
                    if len(labels_at_x) == 6:
                        fixed_y = (0.75, 0.50, 0.25, -0.25, -0.50, -0.75)
                    elif len(labels_at_x) == 5:
                        fixed_y = (0.50, 0.25, -0.25, -0.50, -0.75)
                if fixed_y is not None:
                    for y_position, (_position, _x, _y, difference, color) in zip(
                        fixed_y, labels_at_x, strict=True
                    ):
                        pending_annotations.append(
                            {
                            "x": x_value,
                            "y": y_position,
                            "text": f"{difference:+.2f}",
                            "showarrow": False,
                            "font": {
                                "color": color,
                                "size": int(
                                    dict(config.get("font_sizes", {})).get(
                                        "plot_labels", 10
                                    )
                                ),
                            },
                            "xanchor": "center",
                            "yanchor": "middle",
                            }
                        )
                    continue
                occupied = sorted(set(energies_by_x.get(x_value, ())))
                boundaries = [lower_bound, *occupied, upper_bound]
                gaps = [
                    (left + clearance, right - clearance)
                    for left, right in zip(boundaries, boundaries[1:], strict=False)
                    if right - left > 2.0 * clearance
                ]
                required_span = label_spacing * max(0, len(labels_at_x) - 1)
                fitting = [gap for gap in gaps if gap[1] - gap[0] >= required_span]
                candidates = fitting or gaps
                if not candidates:
                    continue
                gap_low, gap_high = max(candidates, key=lambda gap: gap[1] - gap[0])
                available_span = gap_high - gap_low
                actual_spacing = (
                    min(label_spacing, available_span / (len(labels_at_x) - 1))
                    if len(labels_at_x) > 1
                    else 0.0
                )
                block_span = actual_spacing * max(0, len(labels_at_x) - 1)
                label_top = (gap_low + gap_high + block_span) / 2.0
                for offset, (_position, _x, _y, difference, color) in enumerate(labels_at_x):
                    pending_annotations.append(
                        {
                        "x": x_value,
                        "y": label_top - offset * actual_spacing,
                        "text": f"{difference:+.2f}",
                        "showarrow": False,
                        "font": {
                            "color": color,
                            "size": int(
                                dict(config.get("font_sizes", {})).get("plot_labels", 10)
                            ),
                        },
                        "xanchor": "center",
                        "yanchor": "middle",
                        }
                    )
        figure._onepiece_pending_annotations = pending_annotations  # type: ignore[attr-defined]
        tick_values: object = config.get("x_tick_values")
        tick_labels: object = config.get("x_tick_labels")
        if tick_labels_by_x:
            tick_values = sorted(tick_labels_by_x)
            tick_labels = [tick_labels_by_x[value] for value in tick_values]
        if isinstance(tick_values, list) and isinstance(tick_labels, list) and len(tick_values) == len(tick_labels):
            figure.update_xaxes(tickmode="array", tickvals=tick_values, ticktext=tick_labels)
        figure.update_xaxes(gridcolor="#E2E8F0")
        figure.update_yaxes(gridcolor="#E2E8F0")
        figure._onepiece_xy_summary = (  # type: ignore[attr-defined]
            f"{point_count:,} total levels · {len(raw_series)} series"
        )
        figure._onepiece_xy_regressions = [""] * len(raw_series)  # type: ignore[attr-defined]
        return figure

    def _adsorption_bump(
        self, graph: DataFrameGraph, view: ViewSpec, config: dict[str, object]
    ) -> object:
        """Rank comparable surfaces at each reaction state.

        A bump chart needs a repeated categorical axis.  Ranking unrelated
        single-adsorbate calculations against one global energy axis is not a
        bump chart and can mix incompatible slab geometries.  V2 therefore
        expects one geometry-safe reaction-profile DataFrame and ranks its
        surface series independently at every prepared reaction state.
        """

        import plotly.graph_objects as go

        node_id, frame = self._frame(graph, view, config)
        energy = str(config.get("energy_column", DEFAULT_VIEW_COLUMNS["adsorption_bump"]["energy"]))
        state_order = str(config.get("state_order_column", "state_order"))
        state_label = str(config.get("state_label_column", "reaction_state"))
        state_tick_label = str(config.get("state_tick_label_column", state_label))
        series = str(
            config.get(
                "series_column",
                DEFAULT_VIEW_COLUMNS["adsorption_bump"]["series"],
            )
        )
        row_label = str(
            config.get(
                "label_column",
                "calculation_label" if "calculation_label" in frame else "Name",
            )
        )
        required = {energy, state_order, state_label, state_tick_label, series}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"Reaction bump DataFrame is missing columns: {missing}")
        if row_label not in frame:
            row_label = series
        display = frame.copy()
        display[energy] = pd.to_numeric(display[energy], errors="coerce")
        display[state_order] = pd.to_numeric(display[state_order], errors="coerce")
        display = display.loc[
            display[energy].notna() & display[state_order].notna()
        ].copy()
        if display.empty:
            return self._empty(view)
        duplicates = display.duplicated([series, state_order], keep=False)
        if duplicates.any():
            examples = display.loc[duplicates, [series, state_label]].head(5)
            raise ValueError(
                "Reaction bump needs at most one row per surface and reaction state; "
                f"duplicate examples: {examples.to_dict('records')}"
            )
        rank_method = str(config.get("rank_method", "min"))
        if rank_method not in {"average", "min", "max", "first", "dense"}:
            raise ValueError(f"Unsupported bump rank method: {rank_method!r}")
        display["_reaction_energy_rank"] = display.groupby(state_order)[energy].rank(
            method=rank_method,
            ascending=bool(config.get("lower_energy_is_better", True)),
        )
        identity = next(
            (column for column in ("workspace_row_id", "source_row") if column in display),
            None,
        )
        if identity is None:
            display["_plot_row_identity"] = display.index.astype(str)
            identity = "_plot_row_identity"
        state_columns = list(dict.fromkeys((state_order, state_label, state_tick_label)))
        states = (
            display[state_columns]
            .sort_values(state_columns, kind="mergesort")
            .drop_duplicates(state_order)
        )
        optimize_state_order = bool(config.get("optimize_state_order", True))
        state_order_algorithm = str(
            config.get("state_order_algorithm", "exact_dynamic_programming")
        )
        if optimize_state_order:
            algorithms = {
                "exact_dynamic_programming": _exact_bump_state_order,
                "networkx_approximate": _networkx_bump_state_order,
            }
            if state_order_algorithm not in algorithms:
                raise ValueError(
                    f"Unsupported bump state-order algorithm: {state_order_algorithm!r}"
                )
            optimized_orders = algorithms[state_order_algorithm](
                display,
                state_order=state_order,
                series=series,
                rank_column="_reaction_energy_rank",
            )
            states = states.set_index(state_order).loc[optimized_orders].reset_index()
        orders = states[state_order].astype(float).tolist()
        labels = states[state_label].astype(str).tolist()
        tick_labels = states[state_tick_label].astype(str).tolist()
        label_by_order = dict(zip(orders, labels, strict=True))
        show_endpoint_labels = bool(config.get("show_endpoint_labels", True))
        figure = go.Figure()
        for surface, rows in display.groupby(series, sort=True, dropna=False):
            indexed = rows.set_index(state_order, drop=False)
            ranks: list[float | None] = []
            customdata: list[list[object]] = []
            text: list[str] = []
            available_positions: list[int] = []
            for position, order in enumerate(orders):
                if order not in indexed.index:
                    ranks.append(None)
                    customdata.append(["", "", "", label_by_order[order]])
                    text.append("")
                    continue
                row = indexed.loc[order]
                ranks.append(float(row["_reaction_energy_rank"]))
                customdata.append(
                    [
                        str(row[identity]),
                        float(row[energy]),
                        str(row[row_label]),
                        str(row[state_label]),
                    ]
                )
                text.append("")
                available_positions.append(position)
            if show_endpoint_labels and available_positions:
                text[available_positions[-1]] = str(surface)
            figure.add_trace(
                go.Scatter(
                    x=labels,
                    y=ranks,
                    mode="lines+markers+text" if show_endpoint_labels else "lines+markers",
                    name=str(surface),
                    connectgaps=False,
                    line={"width": 2.5},
                    marker={"size": 9},
                    text=text,
                    textfont={"size": self._font(config, "plot_labels", 11)},
                    textposition="middle right",
                    cliponaxis=False,
                    customdata=customdata,
                    hovertemplate=(
                        "%{customdata[3]}<br>%{customdata[2]}"
                        "<br>Reaction free energy: %{customdata[1]:+.3f} eV"
                        "<br>Rank: %{y}<extra>%{fullData.name}</extra>"
                    ),
                )
            )
        figure.update_layout(
            title={
                "text": str(config.get("title", graph.nodes[node_id].name)),
                "x": 0.01,
                "xanchor": "left",
            },
            width=int(config.get("figure_width", 1250)),
            height=int(config.get("figure_height", 760)),
            xaxis={
                "title": str(config.get("x_axis_label", "Prepared reaction state")),
                "categoryorder": "array",
                "categoryarray": labels,
                "tickmode": "array",
                "tickvals": labels,
                "ticktext": tick_labels,
                "tickangle": -35,
                "automargin": True,
            },
            yaxis={
                "title": str(config.get("y_axis_label", "Energy rank (1 = lowest)")),
                "autorange": "reversed",
                "dtick": 1,
            },
            hovermode="closest",
            paper_bgcolor="white",
            plot_bgcolor="white",
            margin={"l": 85, "r": 220, "t": 90, "b": 150},
            legend={"title": {"text": str(config.get("legend_title", "Surface"))}},
            font={"size": self._font(config, "ticks", 12)},
        )
        figure.update_layout(
            title_font={"size": self._font(config, "title", 18)},
            legend={
                "font": {"size": self._font(config, "legend", 12)},
                "title": {
                    "text": str(config.get("legend_title", "Surface")),
                    "font": {"size": self._font(config, "legend", 12)},
                },
            },
        )
        figure.update_xaxes(
            showgrid=True,
            gridcolor="#E2E8F0",
            title_font={"size": self._font(config, "axis_labels", 14)},
            tickfont={
                "size": int(
                    config.get("x_tick_font_size", self._font(config, "ticks", 12))
                )
            },
        )
        figure.update_yaxes(
            showgrid=True,
            gridcolor="#E2E8F0",
            title_font={"size": self._font(config, "axis_labels", 14)},
            tickfont={"size": self._font(config, "ticks", 12)},
        )
        figure._onepiece_bump_state_order_optimized = optimize_state_order  # type: ignore[attr-defined]
        figure._onepiece_bump_state_order_algorithm = state_order_algorithm  # type: ignore[attr-defined]
        return figure

    def _adsorption_waterfall(
        self, graph: DataFrameGraph, view: ViewSpec, config: dict[str, object]
    ) -> object:
        """Show reaction-state energy changes for each comparable surface.

        The first bar is the absolute energy of the first available state.
        Every following bar is ``E(state) - E(previous state)`` and the final
        total therefore lands on the last state's absolute energy.  This avoids
        the previous, invalid sum of independent adsorption calculations.
        """

        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        node_id, frame = self._frame(graph, view, config)
        energy = str(config.get("energy_column", DEFAULT_VIEW_COLUMNS["adsorption_waterfall"]["energy"]))
        state_order = str(config.get("state_order_column", "state_order"))
        state_label = str(config.get("state_label_column", "reaction_state"))
        series = str(
            config.get(
                "series_column",
                DEFAULT_VIEW_COLUMNS["adsorption_waterfall"]["series"],
            )
        )
        row_label = str(
            config.get(
                "label_column",
                "calculation_label" if "calculation_label" in frame else "Name",
            )
        )
        required = {energy, state_order, state_label, series}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"Reaction waterfall DataFrame is missing columns: {missing}")
        if row_label not in frame:
            row_label = series
        display = frame.copy()
        display[energy] = pd.to_numeric(display[energy], errors="coerce")
        display[state_order] = pd.to_numeric(display[state_order], errors="coerce")
        display = display.loc[
            display[energy].notna() & display[state_order].notna()
        ].copy()
        if display.empty:
            return self._empty(view)
        duplicates = display.duplicated([series, state_order], keep=False)
        if duplicates.any():
            examples = display.loc[duplicates, [series, state_label]].head(5)
            raise ValueError(
                "Reaction waterfall needs at most one row per surface and reaction state; "
                f"duplicate examples: {examples.to_dict('records')}"
            )
        identity = next(
            (column for column in ("workspace_row_id", "source_row") if column in display),
            None,
        )
        if identity is None:
            display["_plot_row_identity"] = display.index.astype(str)
            identity = "_plot_row_identity"
        surfaces = [str(value) for value in display[series].drop_duplicates().sort_values()]
        columns = max(1, min(int(config.get("subplot_columns", 2)), len(surfaces)))
        rows = max(1, math.ceil(len(surfaces) / columns))
        figure = make_subplots(
            rows=rows,
            cols=columns,
            subplot_titles=surfaces,
            shared_yaxes=bool(config.get("shared_y_axis", True)),
            horizontal_spacing=0.08,
            vertical_spacing=min(0.16, 0.28 / rows),
        )
        show_values = bool(config.get("show_energy_labels", True))
        for position, surface in enumerate(surfaces):
            panel = display.loc[display[series].astype(str).eq(surface)].sort_values(
                [state_order, state_label], kind="mergesort"
            )
            values = panel[energy].astype(float).to_numpy()
            changes = np.concatenate(([values[0]], np.diff(values)))
            labels = panel[state_label].astype(str).tolist()
            identities = panel[identity].astype(str).tolist()
            row_labels = panel[row_label].astype(str).tolist()
            customdata = [
                [row_id, absolute, change, calculation]
                for row_id, absolute, change, calculation in zip(
                    identities, values, changes, row_labels, strict=True
                )
            ]
            customdata.append(["", values[-1], 0.0, "Final available state"])
            subplot_row = position // columns + 1
            subplot_column = position % columns + 1
            figure.add_trace(
                go.Waterfall(
                    name=surface,
                    measure=["absolute", *(["relative"] * (len(values) - 1)), "total"],
                    x=[*labels, "Final"],
                    y=[*changes.tolist(), 0.0],
                    customdata=customdata,
                    text=(
                        [*(f"{value:+.2f}" for value in values), f"{values[-1]:+.2f}"]
                        if show_values
                        else None
                    ),
                    textposition="outside",
                    textfont={"size": self._font(config, "plot_labels", 11)},
                    connector={"line": {"color": "#64748b", "width": 1}},
                    increasing={"marker": {"color": "#CC6F47"}},
                    decreasing={"marker": {"color": "#5477C4"}},
                    totals={"marker": {"color": "#334155"}},
                    hovertemplate=(
                        "%{x}<br>%{customdata[3]}"
                        "<br>Reaction free energy: %{customdata[1]:+.3f} eV"
                        "<br>Change from previous available state: %{customdata[2]:+.3f} eV"
                        "<extra></extra>"
                    ),
                    showlegend=False,
                ),
                row=subplot_row,
                col=subplot_column,
            )
            figure.update_xaxes(
                tickangle=-40,
                automargin=True,
                categoryorder="array",
                categoryarray=[*labels, "Final"],
                row=subplot_row,
                col=subplot_column,
            )
            figure.update_yaxes(
                zeroline=True,
                zerolinecolor="#475569",
                gridcolor="#E2E8F0",
                row=subplot_row,
                col=subplot_column,
            )
        figure.update_layout(
            title={
                "text": str(config.get("title", graph.nodes[node_id].name)),
                "x": 0.01,
                "xanchor": "left",
            },
            width=int(config.get("figure_width", 1300)),
            height=int(config.get("figure_height", max(620, 420 * rows))),
            showlegend=False,
            paper_bgcolor="white",
            plot_bgcolor="white",
            margin={"l": 90, "r": 40, "t": 110, "b": 150},
            font={"size": self._font(config, "ticks", 12)},
        )
        figure.update_yaxes(
            title_text=str(config.get("y_axis_label", "Reaction free energy / eV")),
            title_font={"size": self._font(config, "axis_labels", 14)},
            tickfont={"size": self._font(config, "ticks", 12)},
        )
        figure.update_xaxes(tickfont={"size": self._font(config, "ticks", 12)})
        figure.update_layout(title_font={"size": self._font(config, "title", 18)})
        figure.update_annotations(font={"size": self._font(config, "plot_labels", 11)})
        return figure

    def _pie(
        self, graph: DataFrameGraph, view: ViewSpec, config: dict[str, object]
    ) -> object:
        import plotly.graph_objects as go

        node_id, frame = self._frame(graph, view, config)
        column = str(config.get("column", DEFAULT_VIEW_COLUMNS["pie"]["column"]))
        if column not in frame:
            raise ValueError(f"Pie-chart column {column!r} is not available")
        top_n = max(2, int(config.get("top_n", 12)))
        include_missing = bool(config.get("include_missing", True))
        column_position = tuple(map(str, frame.columns)).index(column)
        counts = column_value_counts(
            frame,
            column_position,
            top_n=top_n,
            include_missing=include_missing,
        )
        figure = go.Figure()
        if counts.empty:
            figure.add_annotation(
                x=0.5, y=0.5, xref="paper", yref="paper",
                text="No values to visualize", showarrow=False,
            )
        else:
            show_percent = bool(config.get("show_percent", True))
            percentages = pd.to_numeric(counts["percentage"], errors="coerce")
            slice_text = [
                f"{percentage:.1f}%" if show_percent and percentage >= 2.0 else ""
                for percentage in percentages
            ]
            matplotlib_colors = (
                "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
            )
            figure.add_trace(
                go.Pie(
                    labels=counts["value"].astype(str),
                    values=counts["count"].astype(int),
                    text=slice_text,
                    textinfo="text" if show_percent else "none",
                    textfont={"size": self._font(config, "plot_labels", 10)},
                    marker={
                        "colors": [
                            matplotlib_colors[index % len(matplotlib_colors)]
                            for index in range(len(counts))
                        ]
                    },
                    sort=False,
                    direction="clockwise",
                    rotation=90,
                    hovertemplate=f"{column}: %{{label}}<br>Rows: %{{value}}<extra></extra>",
                )
            )
        figure.update_layout(
            title=str(config.get("title", f"Frequency of {column}")),
            width=int(config.get("figure_width", 720)),
            height=int(config.get("figure_height", 580)),
            legend={
                "title": {"text": column},
                "font": {"size": self._font(config, "legend", 10)},
                "x": 1.0,
                "y": 0.5,
                "xanchor": "left",
                "yanchor": "middle",
            },
            font={"size": self._font(config, "ticks", 10)},
            paper_bgcolor="white",
            margin={"l": 20, "r": 150, "t": 60, "b": 20},
        )
        return figure

    @staticmethod
    def _empty(view: ViewSpec) -> object:
        import plotly.graph_objects as go

        figure = go.Figure()
        figure.add_annotation(
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            text="No eligible rows are available for this graph.",
            showarrow=False,
            font={"size": 14},
        )
        figure.update_layout(title=view.title or view.id, width=950, height=620)
        return figure

    def _frame(
        self, graph: DataFrameGraph, view: ViewSpec, config: dict[str, object]
    ) -> tuple[str, pd.DataFrame]:
        node_id = str(
            config.get("node_id", view.source_nodes[0] if view.source_nodes else "")
        )
        try:
            return node_id, self.session.frame_for_compute(node_id)
        except KeyError as exc:
            raise ValueError(
                f"Saved graph {view.id!r} needs unmaterialized node {node_id!r}"
            ) from exc

    @staticmethod
    def _font(config: dict[str, object], name: str, default: int) -> float:
        values = config.get("font_sizes", {})
        return float(values.get(name, default)) if isinstance(values, dict) else float(default)

    def _apply_typography(self, figure: object, config: dict[str, object]) -> None:
        """Apply the complete saved font contract to an existing figure."""

        title_size = self._font(config, "title", 12)
        plot_label_size = self._font(config, "plot_labels", 10)
        tick_size = self._font(config, "ticks", 10)
        axis_label_size = self._font(config, "axis_labels", 10)
        legend_size = self._font(config, "legend", 10)
        suptitle = getattr(figure, "_suptitle", None)
        if suptitle is not None:
            suptitle.set_fontsize(title_size)
        for axis in figure.get_axes():
            axis.title.set_fontsize(title_size)
            axis.xaxis.label.set_fontsize(axis_label_size)
            axis.yaxis.label.set_fontsize(axis_label_size)
            axis.tick_params(axis="both", labelsize=tick_size)
            for text in axis.texts:
                text.set_fontsize(plot_label_size)
            legend = axis.get_legend()
            if legend is not None:
                for text in legend.get_texts():
                    text.set_fontsize(legend_size)

    def _apply_plotly_typography(self, figure: object, config: dict[str, object]) -> None:
        """Apply the same saved font controls to every native Plotly view."""

        title_size = self._font(config, "title", 12)
        plot_label_size = self._font(config, "plot_labels", 10)
        tick_size = self._font(config, "ticks", 10)
        x_tick_size = int(config.get("x_tick_font_size", tick_size))
        y_tick_size = int(config.get("y_tick_font_size", tick_size))
        axis_label_size = self._font(config, "axis_labels", 10)
        legend_size = self._font(config, "legend", 10)
        figure.update_layout(
            title_font={"size": title_size},
            legend_font={"size": legend_size},
            font={"size": plot_label_size},
        )
        figure.update_xaxes(tickfont={"size": x_tick_size}, title_font={"size": axis_label_size})
        figure.update_yaxes(tickfont={"size": y_tick_size}, title_font={"size": axis_label_size})
        if figure.layout.annotations:
            for annotation in figure.layout.annotations:
                annotation.font.size = plot_label_size

    def _reaction(
        self, graph: DataFrameGraph, view: ViewSpec, config: dict[str, object]
    ) -> object:
        import plotly.graph_objects as go

        node_id, frame = self._frame(graph, view, config)
        energy = str(config.get("energy_column", DEFAULT_VIEW_COLUMNS["reaction_profile"]["energy"]))
        series = str(config.get("series_column", DEFAULT_VIEW_COLUMNS["reaction_profile"]["series"]))
        required = {"state_order", "reaction_state", energy, series}
        if missing := sorted(required - set(frame.columns)):
            raise ValueError(f"Prepared reaction-profile DataFrame is missing columns: {missing}")
        label = series
        figure = go.Figure()
        for surface, rows in frame.groupby(label, sort=True, dropna=False):
            ordered = rows.sort_values(["state_order", energy])
            figure.add_trace(go.Scatter(
                x=ordered["reaction_state"].astype(str),
                y=pd.to_numeric(ordered[energy], errors="coerce"),
                mode="lines+markers",
                name=str(surface),
                customdata=ordered.get("Name", ordered.index.astype(str)),
                hovertemplate="%{x}<br>%{customdata}<br>G: %{y:+.3f} eV<extra>%{fullData.name}</extra>",
            ))
        labels = frame[["state_order", "reaction_state"]].drop_duplicates().sort_values("state_order")
        figure.update_layout(
            title=str(config.get("title", graph.nodes[node_id].name)),
            width=int(config.get("figure_width", 1000)), height=int(config.get("figure_height", 650)),
            xaxis={"title": "Prepared reaction state", "categoryorder": "array", "categoryarray": labels["reaction_state"].astype(str).tolist()},
            yaxis={"title": "Reaction free energy / eV", "zeroline": True, "gridcolor": "#E2E8F0"},
            paper_bgcolor="white", plot_bgcolor="white",
        )
        return figure

    def _adsorbate(
        self, graph: DataFrameGraph, view: ViewSpec, config: dict[str, object]
    ) -> object:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        node_id, frame = self._frame(graph, view, config)
        energy = str(config.get("energy_column", DEFAULT_VIEW_COLUMNS["adsorbate_comparison"]["energy"]))
        series = str(config.get("series_column", DEFAULT_VIEW_COLUMNS["adsorbate_comparison"]["series"]))
        required = {series, energy, "reaction_state", "state_order"}
        if missing := sorted(required - set(frame.columns)):
            raise ValueError(f"Prepared adsorbate-comparison DataFrame is missing columns: {missing}")
        label = series
        display = frame.assign(
            _comparison_panel=frame["comparison_panel"] if "comparison_panel" in frame else "Prepared calculations",
            _calculation_label=frame["calculation_label"] if "calculation_label" in frame else frame[label],
        )
        panels = list(display.groupby("_comparison_panel", sort=True, dropna=False))
        columns = min(2, max(1, len(panels)))
        rows = max(1, (len(panels) + columns - 1) // columns)
        figure = make_subplots(rows=rows, cols=columns, subplot_titles=[str(panel) for panel, _ in panels])
        for panel_position, (_panel, values) in enumerate(panels):
            ordered = values.sort_values([label, "Name"], na_position="last")
            subplot_row = panel_position // columns + 1
            subplot_column = panel_position % columns + 1
            for surface, surface_rows in ordered.groupby(label, sort=True, dropna=False):
                figure.add_trace(go.Bar(
                    x=surface_rows["_calculation_label"].astype(str),
                    y=pd.to_numeric(surface_rows[energy], errors="coerce"),
                    name=str(surface),
                    legendgroup=str(surface),
                    showlegend=panel_position == 0,
                    customdata=surface_rows.get("Name", surface_rows.index.astype(str)),
                    hovertemplate="%{x}<br>%{customdata}<br>G: %{y:+.3f} eV<extra>%{fullData.name}</extra>",
                ), row=subplot_row, col=subplot_column)
        figure.update_layout(
            title=str(config.get("title", graph.nodes[node_id].name)),
            width=int(config.get("figure_width", 1150)),
            height=int(config.get("figure_height", max(650, 340 * rows))),
            barmode="group", paper_bgcolor="white", plot_bgcolor="white",
        )
        figure.update_xaxes(tickangle=-70, title_text="Calculation")
        figure.update_yaxes(title_text="Reaction free energy / eV", zeroline=True, gridcolor="#E2E8F0")
        return figure

    def _value_per_category(
        self, graph: DataFrameGraph, view: ViewSpec, config: dict[str, object]
    ) -> object:
        """Render one numeric DataFrame value as a bar for each category."""

        import plotly.graph_objects as go

        node_id, frame = self._frame(graph, view, config)
        category = str(
            config.get("category_column", DEFAULT_VIEW_COLUMNS["value_per_category"]["category"])
        )
        value = str(
            config.get("value_column", DEFAULT_VIEW_COLUMNS["value_per_category"]["value"])
        )
        missing = sorted({category, value} - set(frame.columns))
        if missing:
            raise ValueError(f"Value-per-category DataFrame is missing columns: {missing}")
        numeric = pd.to_numeric(frame[value], errors="coerce")
        valid = numeric.notna()
        display = frame.loc[valid].copy()
        display["_bar_value"] = numeric.loc[valid]
        figure = go.Figure(
            go.Bar(
                x=display[category].astype("string").fillna("Missing"),
                y=display["_bar_value"],
                customdata=display.get("Name", display.index.astype(str)),
                marker_color=str(config.get("bar_color", "#4C78A8")),
                hovertemplate=(
                    "%{x}<br>%{customdata}<br>%{y}<extra></extra>"
                ),
            )
        )
        figure.update_layout(
            title=str(config.get("title", graph.nodes[node_id].name)),
            width=int(config.get("figure_width", 1000)),
            height=int(config.get("figure_height", 650)),
            xaxis={"title": str(config.get("x_axis_label", category)), "type": "category"},
            yaxis={"title": str(config.get("y_axis_label", value)), "zeroline": True},
            bargap=float(config.get("bar_gap", 0.2)),
            paper_bgcolor="white",
            plot_bgcolor="white",
        )
        return figure

    def _phase_temperature(
        self, graph: DataFrameGraph, view: ViewSpec, config: dict[str, object]
    ) -> object:
        from matplotlib import pyplot as plt
        from matplotlib.colors import (
            BoundaryNorm,
            LinearSegmentedColormap,
            ListedColormap,
            Normalize,
            to_hex,
        )
        from matplotlib.patches import Patch

        _node_id, source = self._frame(graph, view, config)
        expression = str(
            config.get("expression")
            or next(
                (name for name in DEFAULT_PHASE_EXPRESSION_COLUMNS if name in source),
                DEFAULT_VIEW_COLUMNS["phase_temperature"]["expression"],
            )
        )
        label = str(config.get("legend_label", DEFAULT_VIEW_COLUMNS["phase_temperature"]["label"]))
        if expression not in source or label not in source:
            raise ValueError(f"Phase graph {view.id!r} is missing {expression!r} or {label!r}")
        frame = source.copy()
        status_column = f"{expression}_status"
        if status_column in frame:
            frame = frame.loc[frame[status_column].astype(str).str.casefold().eq("ok")].copy()
        frame = frame.loc[frame[expression].notna()].copy()
        # Snapshot decoding preserves SymPy objects, including their original
        # symbol assumptions. Reparse their text with the phase-diagram symbol
        # table so pressure-ratio symbols compare canonically by name.
        frame[expression] = frame[expression].map(str)
        clean = str(config.get("clean_reference", "clean reference"))
        element = _composition_element(clean) if label == "alloy_percent" else None
        frame["Name"] = frame[label].astype(str) if element is None else frame[label].map(lambda value: _composition_label(value, element))
        if element is not None:
            clean = _composition_label(clean, element)
        displayed_ratio = str(config.get("displayed_ratio", "h2_over_h2o"))
        source_ratio_symbol = str(
            config.get("source_ratio_symbol", "p_H2_over_p_H2O")
        )
        numerator_label = str(config.get("ratio_numerator_label", "H2"))
        denominator_label = str(config.get("ratio_denominator_label", "H2O"))
        displayed_bounds = (10.0 ** float(config.get("ratio_log_min", -8)), 10.0 ** float(config.get("ratio_log_max", 8)))
        ratio_bounds = (
            (1.0 / displayed_bounds[1], 1.0 / displayed_bounds[0])
            if displayed_ratio in {"h2o_over_h2", "inverse_ratio"}
            else displayed_bounds
        )
        row = {column: np.nan for column in frame.columns}
        row.update({"Name": clean, expression: 0})
        color_column = str(config.get("color_column", "alloy_percent"))
        clean_match = re.match(r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))", clean)
        if clean_match and color_column == label:
            row[color_column] = float(clean_match.group(1))
        robust = build_h2_h2o_temperature_phase_diagram(
            pd.concat([pd.DataFrame([row]), frame], ignore_index=True),
            expression_column=expression,
            source_ratio_symbol=source_ratio_symbol,
            ratio_log10_bounds=(float(np.log10(ratio_bounds[0])), float(np.log10(ratio_bounds[1]))),
            temperature_bounds_k=(float(config.get("temperature_min", 400)), float(config.get("temperature_max", 800))),
        )
        ratios = robust.ratio_values.copy()
        stable = robust.field.stable_index.copy()
        ratio_title = f"p({numerator_label})/p({denominator_label})"
        if displayed_ratio in {"h2o_over_h2", "inverse_ratio"}:
            ratios = (1.0 / ratios)[::-1]
            stable = stable[:, ::-1]
            ratio_title = f"p({denominator_label})/p({numerator_label})"
        configured_colors = config.get("colors", ())
        values = (
            pd.to_numeric(robust.candidates[color_column], errors="coerce").to_numpy(
                dtype=float
            )
            if color_column in robust.candidates
            else np.full(len(robust.candidates), np.nan)
        )
        if isinstance(configured_colors, (list, tuple)) and len(configured_colors) == 3:
            lower = float(config.get("color_min", 0.0))
            upper = float(config.get("color_max", 100.0))
            gradient = LinearSegmentedColormap.from_list(
                "OnePieceNativePhase", list(configured_colors)
            )
            normalization = Normalize(vmin=lower, vmax=upper, clip=True)
            colors = [
                to_hex(gradient(normalization(lower if not np.isfinite(value) else value)))
                for value in values
            ]
        else:
            palette = list(plt.get_cmap("tab20").colors)
            colors = [to_hex(palette[index % len(palette)]) for index in range(len(values))]
        figure, axis = plt.subplots(
            figsize=(
                float(config.get("figure_width", 950)) / 100.0,
                float(config.get("figure_height", 620)) / 100.0,
            ),
            dpi=100,
        )
        cmap = ListedColormap(colors)
        norm = BoundaryNorm(
            np.arange(-0.5, len(colors) + 0.5, 1.0), cmap.N
        )
        axis.pcolormesh(
            robust.temperature_values,
            ratios,
            stable.T,
            cmap=cmap,
            norm=norm,
            shading="nearest",
        )
        names = robust.candidates["Name"].astype(str).tolist()
        phase_ids = sorted(np.unique(stable).astype(int))
        axis.legend(
            handles=[
                Patch(facecolor=colors[phase_id], label=names[phase_id])
                for phase_id in phase_ids
            ],
            ncol=int(config.get("legend_ncol", 3)),
            fontsize=self._font(config, "legend", 10),
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            frameon=True,
        )
        axis.set_title(
            str(config.get("title", view.title or view.id)),
            fontsize=self._font(config, "title", 12),
        )
        axis.set_xlabel(
            "Temperature (K)", fontsize=self._font(config, "axis_labels", 10)
        )
        axis.set_ylabel(
            ratio_title, fontsize=self._font(config, "axis_labels", 10)
        )
        axis.set_yscale("log")
        axis.tick_params(labelsize=self._font(config, "ticks", 10))
        figure.tight_layout()
        return figure

    def _phase_fixed_temperature(
        self, graph: DataFrameGraph, view: ViewSpec, config: dict[str, object]
    ) -> object:
        raw_panels = config.get("panels", ())
        if not isinstance(raw_panels, list) or not raw_panels:
            raise ValueError(f"Fixed-temperature graph {view.id!r} has no panels")
        import plotly.graph_objects as go
        from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex
        from plotly.subplots import make_subplots

        panels: dict[str, object] = {}
        for position, raw_panel in enumerate(raw_panels, start=1):
            panel = dict(raw_panel)
            node_id = str(panel["node_id"])
            frame = self.session.frame_for_compute(node_id)
            if frame.empty:
                continue
            title = str(panel.get("title", graph.nodes[node_id].name))
            if title in panels:
                title = f"{title} ({position})"
            expression = str(
                panel.get("expression")
                or next(
                    (name for name in DEFAULT_PHASE_EXPRESSION_COLUMNS if name in frame),
                    DEFAULT_VIEW_COLUMNS["phase_fixed_temperature"]["expression"],
                )
            )
            panels[title] = build_fixed_temperature_phase_intervals(frame, expression_column=expression, label_column=str(panel.get("label", DEFAULT_VIEW_COLUMNS["phase_fixed_temperature"]["label"])), color_column=str(config.get("color_column", DEFAULT_VIEW_COLUMNS["phase_fixed_temperature"]["color"])), temperature_k=float(config.get("temperature", 500)), displayed_ratio_bounds=(10.0 ** float(config.get("ratio_log_min", -8)), 10.0 ** float(config.get("ratio_log_max", 0))), clean_reference_label=str(panel.get("clean_reference_label", "clean reference")), include_clean_reference=bool(panel.get("include_clean_reference", config.get("include_clean_reference", True))))
        if not panels:
            return self._empty(view)
        colors = tuple(config.get("colors", ("#0072B2", "#F0F0F0", "#D55E00")))
        if len(colors) != 3:
            raise ValueError("Exactly three phase colors are required")
        values = np.asarray([value for result in panels.values() for value in pd.to_numeric(result.intervals["color_value"], errors="coerce") if np.isfinite(value)], dtype=float)
        color_column = str(
            config.get("color_column", DEFAULT_VIEW_COLUMNS["phase_fixed_temperature"]["color"])
        )
        default_lower = 0.0 if color_column == "alloy_percent" else (
            float(values.min()) if values.size else 0.0
        )
        default_upper = 100.0 if color_column == "alloy_percent" else (
            float(values.max()) if values.size else 1.0
        )
        lower = float(config.get("color_min", default_lower))
        upper = float(config.get("color_max", default_upper))
        if lower > upper:
            raise ValueError("Phase color minimum must not exceed its maximum")
        if np.isclose(lower, upper):
            upper = lower + 1.0
        cmap = LinearSegmentedColormap.from_list("OnePiecePlotlyFixed", colors)
        norm = Normalize(vmin=lower, vmax=upper, clip=True)
        figure = make_subplots(rows=len(panels), cols=1, shared_xaxes=True, subplot_titles=list(panels))
        invert = bool(config.get("invert_x_axis", True))
        ratio_log_min = float(config.get("ratio_log_min", -8))
        ratio_log_max = float(config.get("ratio_log_max", 0))
        x_range = (
            [ratio_log_max, ratio_log_min]
            if invert
            else [ratio_log_min, ratio_log_max]
        )
        for row_index, result in enumerate(panels.values(), start=1):
            panel_norm = norm
            if color_column == "phase_cardinal":
                panel_values = pd.to_numeric(
                    result.intervals["color_value"], errors="coerce"
                ).dropna()
                if not panel_values.empty:
                    panel_lower = float(panel_values.min())
                    panel_upper = float(panel_values.max())
                    if np.isclose(panel_lower, panel_upper):
                        panel_upper = panel_lower + 1.0
                    panel_norm = Normalize(
                        vmin=panel_lower, vmax=panel_upper, clip=True
                    )
            for _, interval in result.intervals.iterrows():
                value = float(interval["color_value"]) if np.isfinite(interval["color_value"]) else lower
                left, right = float(interval["ratio_start"]), float(interval["ratio_end"])
                color = to_hex(cmap(panel_norm(value)))
                figure.add_trace(go.Scatter(x=[left, right, right, left, left], y=[0, 0, 1, 1, 0], fill="toself", mode="lines", line={"color": "#222222", "width": 0.7}, fillcolor=color, showlegend=False, hovertemplate=f"{interval['phase_label']}<br>%{{x:.3g}}<extra></extra>"), row=row_index, col=1)
                log_width = abs(math.log10(right) - math.log10(left))
                label = str(interval["phase_label"])
                if log_width >= max(0.22, 0.026 * len(label)):
                    figure.add_annotation(x=math.sqrt(left * right), y=0.5, text=label, textangle=float(config.get("phase_label_rotation", 90)), showarrow=False, font={"size": self._font(config, "plot_labels", 10)}, row=row_index, col=1)
            figure.update_yaxes(range=[0, 1], showticklabels=False, row=row_index, col=1)
            figure.update_xaxes(
                type="log",
                autorange=False,
                range=x_range,
                row=row_index,
                col=1,
            )
        width = float(config.get("figure_width", 1100))
        height = float(config.get("figure_height", 760))
        if width < 20:
            width *= 100
        if height < 20:
            height *= 100
        figure.update_xaxes(title_text=str(config.get("x_axis_label", "p(H2O)/p(H2)")), row=len(panels), col=1)
        figure.update_layout(title=str(config.get("title", view.title or view.id)), width=int(width), height=int(height), paper_bgcolor="white", plot_bgcolor="white", showlegend=False)
        return figure
