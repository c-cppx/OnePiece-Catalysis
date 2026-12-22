"""Render every saved figure from the Chapter 3 alloy workspace."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from onepiece_studio.desktop_project import LazySnapshotFrames

from onepiece.phase_diagrams import (
    build_fixed_temperature_phase_intervals,
    build_h2_h2o_temperature_phase_diagram,
    build_ordered_phase_boundaries,
    plot_fixed_temperature_phase_diagram,
    plot_h2_h2o_temperature_phase_diagram,
    plot_ordered_phase_boundaries,
)
from onepiece.workbench_v2 import (
    DataFrameExecutor,
    ViewSpec,
    graph_from_v2_payload,
    migrate_v1_graph,
    onepiece_operation_registry,
)


def _image_filename(view: ViewSpec) -> str:
    """Return a PNG preview name using the graph's explicitly chosen stem."""
    config = dict(view.parameters.get("config", {}))
    requested = str(
        config.get("export_name", view.parameters.get("export_name", ""))
    ).strip()
    if not requested:
        requested = f"{view.id}.png"
    if "/" in requested or "\\" in requested or requested in {".", ".."}:
        raise ValueError(f"Saved view {view.id!r} has an invalid export filename")
    if Path(requested).suffix and Path(requested).suffix.lower() not in {".png", ".pdf"}:
        raise ValueError(f"Saved view {view.id!r} must export to a .pdf filename")
    return str(Path(requested).with_suffix(".png"))


def _pdf_filename(view: ViewSpec) -> str:
    """Return the explicitly selected graph filename normalized to PDF."""

    return str(Path(_image_filename(view)).with_suffix(".pdf"))


def _draw_horizontal_lines(axis, config: dict[str, Any], *, fontsize: float) -> None:
    """Draw presentation-only reference lines declared by a saved graph."""
    dash_styles = {"solid": "-", "dash": "--", "dot": ":", "dashdot": "-."}
    for item in config.get("horizontal_lines", ()):
        if not isinstance(item, dict):
            raise ValueError("Each horizontal line must be a mapping")
        y_value = float(item["y"])
        label = str(item.get("label", "")).strip()
        if not np.isfinite(y_value) or not label:
            raise ValueError("Horizontal lines need a finite Y value and a label")
        color = str(item.get("color", "#202020"))
        axis.axhline(
            y_value,
            color=color,
            linewidth=float(item.get("width", 1.2)),
            linestyle=dash_styles.get(str(item.get("dash", "dash")), "--"),
            zorder=4,
        )
        axis.text(
            0.01,
            y_value,
            label,
            transform=axis.get_yaxis_transform(),
            color=color,
            fontsize=float(item.get("label_font_size", fontsize)),
            ha="left",
            va="bottom",
            zorder=5,
        )


def _render_temperature_view(
    view: ViewSpec,
    frames: dict[str, pd.DataFrame],
    node_names: dict[str, str],
):
    config = dict(view.parameters.get("config", {}))
    node_id = str(config["node_id"])
    frame = frames[node_id].copy()
    expression = str(config.get("expression", "phase_expression"))
    label_column = str(config.get("legend_label", "Name"))
    clean_reference = str(config.get("clean_reference", "clean reference"))
    frame["Name"] = frame[label_column].astype(str)
    displayed_ratio = str(config.get("displayed_ratio", "h2_over_h2o"))
    displayed_bounds = (
        10.0 ** float(config.get("ratio_log_min", -8)),
        10.0 ** float(config.get("ratio_log_max", 8)),
    )
    ratio_bounds = (
        (1.0 / displayed_bounds[1], 1.0 / displayed_bounds[0])
        if displayed_ratio == "h2o_over_h2"
        else displayed_bounds
    )
    temperature_values = np.linspace(
        float(config.get("temperature_min", 400)),
        float(config.get("temperature_max", 800)),
        121,
    )
    fonts = dict(config.get("font_sizes", {}))
    figure, axis = plt.subplots(
        figsize=(
            float(config.get("figure_width", 950)) / 100.0,
            float(config.get("figure_height", 620)) / 100.0,
        ),
        dpi=100,
    )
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
            temperature_values=temperature_values,
            ax=axis,
            title=None,
            plot_label_fontsize=float(fonts.get("plot_labels", 9)),
            legend_fontsize=float(fonts.get("legend", 9)),
            legend_ncol=int(config.get("legend_ncol", 3)),
            tick_fontsize=float(fonts.get("ticks", 9)),
            axis_label_fontsize=float(fonts.get("axis_labels", 11)),
            displayed_ratio=displayed_ratio,
            colors=tuple(config.get("colors", ())) or None,
            color_column=str(config.get("color_column", "alloy_percent")),
            color_min=float(config.get("color_min", 0.0)),
            color_max=float(config.get("color_max", 100.0)),
        )
    except ValueError as exc:
        if "boundaries cross" not in str(exc):
            plt.close(figure)
            raise
        clean = {column: np.nan for column in frame.columns}
        clean["Name"] = clean_reference
        clean[expression] = 0
        robust_frame = pd.concat([pd.DataFrame([clean]), frame], ignore_index=True)
        robust = build_h2_h2o_temperature_phase_diagram(
            robust_frame,
            expression_column=expression,
            source_ratio_symbol="p_H2_over_p_H2O",
            ratio_log10_bounds=(
                float(np.log10(ratio_bounds[0])),
                float(np.log10(ratio_bounds[1])),
            ),
            temperature_bounds_k=(
                float(temperature_values[0]),
                float(temperature_values[-1]),
            ),
        )
        plot_h2_h2o_temperature_phase_diagram(
            robust,
            ax=axis,
            title=None,
            legend_ncol=int(config.get("legend_ncol", 3)),
            legend_fontsize=float(fonts.get("legend", 9)),
            colors=tuple(config.get("colors", ())) or None,
            color_column=str(config.get("color_column", "alloy_percent")),
            color_min=float(config.get("color_min", 0.0)),
            color_max=float(config.get("color_max", 100.0)),
        )
        axis.set_ylabel(
            r"$p(H_2O)/p(H_2)$"
            if displayed_ratio == "h2o_over_h2"
            else r"$p(H_2)/p(H_2O)$",
            fontsize=float(fonts.get("axis_labels", 11)),
        )
        axis.set_xlabel("Temperature (K)", fontsize=float(fonts.get("axis_labels", 11)))
        axis.tick_params(axis="both", labelsize=float(fonts.get("ticks", 9)))
    _draw_horizontal_lines(
        axis, config, fontsize=float(fonts.get("plot_labels", 9))
    )
    return figure, [node_id]


def _render_fixed_temperature_view(
    view: ViewSpec,
    frames: dict[str, pd.DataFrame],
    node_names: dict[str, str],
):
    config = dict(view.parameters.get("config", {}))
    color_column = str(config.get("color_column", "alloy_percent"))
    panels: dict[str, Any] = {}
    source_nodes: list[str] = []
    for position, panel in enumerate(config.get("panels", ()), start=1):
        node_id = str(panel["node_id"])
        source_nodes.append(node_id)
        name = str(panel.get("title", node_names[node_id]))
        if name in panels:
            name = f"{name} ({position})"
        panels[name] = build_fixed_temperature_phase_intervals(
            frames[node_id],
            expression_column=str(panel.get("expression", "phase_expression")),
            label_column=str(panel.get("label", "Name")),
            color_column=color_column,
            temperature_k=float(config.get("temperature", 500)),
            displayed_ratio_bounds=(
                10.0 ** float(config.get("ratio_log_min", -8)),
                10.0 ** float(config.get("ratio_log_max", 0)),
            ),
            clean_reference_label=str(
                panel.get("clean_reference_label", "clean reference")
            ),
            include_clean_reference=bool(
                panel.get(
                    "include_clean_reference",
                    config.get("include_clean_reference", True),
                )
            ),
        )
    fonts = dict(config.get("font_sizes", {}))
    figure, _axes = plot_fixed_temperature_phase_diagram(
        panels,
        colors=tuple(config.get("colors", ("#0072B2", "#F0F0F0", "#D55E00"))),
        co2_conversion_percentages=(
            float(config.get("conversion_one", 1)),
            float(config.get("conversion_two", 10)),
        ),
        plot_label_fontsize=float(fonts.get("plot_labels", 9)),
        legend_fontsize=float(fonts.get("legend", 9)),
        tick_fontsize=float(fonts.get("ticks", 9)),
        axis_label_fontsize=float(fonts.get("axis_labels", 11)),
        invert_x_axis=bool(config.get("invert_x_axis", True)),
        figsize=(
            float(config.get("figure_width", 11.0)),
            float(config.get("figure_height", 7.6)),
        ),
        x_axis_label=str(config.get("x_axis_label", r"$p(H_2O)/p(H_2)$")),
        colorbar_label=str(config.get("colorbar_label", "alloy %")),
        phase_label_rotation=float(config.get("phase_label_rotation", 90.0)),
        color_min=float(config.get("color_min", 0.0)),
        color_max=float(config.get("color_max", 100.0)),
    )
    return figure, source_nodes


def _render_xy_view(view: ViewSpec, frames: dict[str, pd.DataFrame]):
    """Render a saved multi-series x-y view from its materialized frames."""

    config = dict(view.parameters.get("config", {}))
    figure, axis = plt.subplots(
        figsize=(
            float(config.get("figure_width", 8.0)),
            float(config.get("figure_height", 5.5)),
        ),
        dpi=100,
    )
    source_nodes: list[str] = []
    for series in config.get("series", ()):
        node_id = str(series["node_id"])
        source_nodes.append(node_id)
        x_column = str(series["x"])
        y_column = str(series["y"])
        frame = frames[node_id]
        x = pd.to_numeric(frame[x_column], errors="coerce")
        y = pd.to_numeric(frame[y_column], errors="coerce")
        valid = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
        axis.scatter(
            x.loc[valid],
            y.loc[valid],
            label=str(series.get("label", node_id)),
            color=str(series.get("color", "#0072B2")),
            s=float(series.get("marker_size", 48.0)),
            edgecolors="#202020",
            linewidths=0.5,
            alpha=0.9,
        )
    axis.set_title(str(config.get("title", view.title)))
    axis.set_xlabel(str(config.get("x_axis_label", "x")))
    axis.set_ylabel(str(config.get("y_axis_label", "y")))
    axis.grid(True, color="#D0D0D0", linewidth=0.6, alpha=0.7)
    axis.legend(title="Facet", frameon=False)
    figure.tight_layout()
    return figure, list(dict.fromkeys(source_nodes))


def export_saved_images(workspace: Path, output_dir: Path) -> list[Path]:
    payload = json.loads(workspace.read_text(encoding="utf-8"))
    data_path = workspace.parent / str(payload["data_file"])
    expected = str(payload.get("data_sha256", ""))
    actual = hashlib.sha256(data_path.read_bytes()).hexdigest()
    if expected and actual != expected:
        raise ValueError("Workspace HDF checksum mismatch")

    if payload.get("format") == "onepiece-dataframe-workbench-v2":
        graph = graph_from_v2_payload(payload)
        blocked_edges: tuple[str, ...] = ()
    else:
        migration = migrate_v1_graph(payload)
        graph = migration.graph
        blocked_edges = migration.blocked_edges
    registry = onepiece_operation_registry()
    graph.validate(registry)
    if blocked_edges:
        raise ValueError(f"Blocked workspace edges: {blocked_edges}")
    roots = LazySnapshotFrames(data_path, tuple(payload["snapshot_nodes"]))
    executor = DataFrameExecutor(registry)
    for node_id, node in graph.nodes.items():
        if node.is_root:
            executor.set_root(node_id, roots[node_id])
    executor.execute_all(graph)

    output_dir.mkdir(parents=True, exist_ok=True)
    node_names = {node_id: node.name for node_id, node in graph.nodes.items()}
    saved_views = [
        view
        for view in graph.views.values()
        if view.view_type in {"phase_temperature", "phase_fixed_temperature", "xy"}
    ]
    filenames = {view.id: _image_filename(view) for view in saved_views}
    if len(set(filenames.values())) != len(filenames):
        raise ValueError("Saved views produce duplicate image filenames")

    previous_manifest_path = output_dir / "manifest.json"
    if previous_manifest_path.exists():
        previous_manifest = json.loads(
            previous_manifest_path.read_text(encoding="utf-8")
        )
        previous_files = {
            str(row.get(key, ""))
            for row in previous_manifest.get("images", ())
            for key in ("file", "pdf_file")
            if row.get(key)
        }
        previous_files |= {
            str(Path(row["file"]).with_suffix(".pdf"))
            for row in previous_manifest.get("images", ())
            if row.get("file")
        }
        current_files = set(filenames.values()) | {
            str(Path(name).with_suffix(".pdf")) for name in filenames.values()
        }
        for stale_name in previous_files.difference(current_files):
            stale_path = output_dir / stale_name
            if stale_path.parent == output_dir and stale_path.suffix.lower() in {".png", ".pdf"}:
                stale_path.unlink(missing_ok=True)

    generated: list[Path] = []
    manifest_rows: list[dict[str, Any]] = []
    for view in saved_views:
        if view.view_type == "phase_temperature":
            figure, source_nodes = _render_temperature_view(
                view, executor.frames, node_names
            )
        elif view.view_type == "phase_fixed_temperature":
            figure, source_nodes = _render_fixed_temperature_view(
                view, executor.frames, node_names
            )
        elif view.view_type == "xy":
            figure, source_nodes = _render_xy_view(view, executor.frames)
        target = output_dir / filenames[view.id]
        pdf_target = output_dir / _pdf_filename(view)
        figure.savefig(target, dpi=200, bbox_inches="tight")
        figure.savefig(pdf_target, format="pdf", bbox_inches="tight")
        plt.close(figure)
        generated.append(target)
        manifest_rows.append(
            {
                "file": target.name,
                "pdf_file": pdf_target.name,
                "view_id": view.id,
                "view_type": view.view_type,
                "title": view.title,
                "source_nodes": source_nodes,
                "source_rows": {
                    node_id: len(executor.frames[node_id]) for node_id in source_nodes
                },
                "parameters": view.parameters,
            }
        )
    manifest = {
        "format": "onepiece-saved-view-export-v1",
        "workspace": str(workspace.resolve()),
        "workspace_sha256": hashlib.sha256(workspace.read_bytes()).hexdigest(),
        "data_file": str(data_path.resolve()),
        "data_sha256": actual,
        "generator": "scripts/export_alloy_workspace_images.py",
        "image_count": len(generated),
        "pdf_count": len(generated),
        "images": manifest_rows,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return generated


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "workspace",
        type=Path,
        nargs="?",
        default=Path(
            "workspaces/chapter3_four_alloys_oxide_references.onepiece-workbench.json"
        ),
    )
    parser.add_argument("--output", type=Path, default=Path("workspaces/images"))
    args = parser.parse_args()
    generated = export_saved_images(args.workspace.resolve(), args.output.resolve())
    print(f"Exported {len(generated)} images to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
