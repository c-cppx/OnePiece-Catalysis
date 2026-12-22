"""Export every declared adsorbate/reaction workspace graph and its manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from onepiece_studio.desktop_project import LazySnapshotFrames

from onepiece.workbench_v2 import (
    WorkspaceSession,
    graph_from_v2_payload,
    onepiece_operation_registry,
)

DEFAULT_WORKSPACE = Path("workspaces/adsorbate_reaction_free_energies.onepiece-v2.json")


def _export_name(view: Any) -> str:
    parameters = dict(view.parameters)
    config = parameters.get("config", {})
    name = str(config.get("export_name", f"{view.id}.pdf"))
    if "/" in name or "\\" in name:
        raise ValueError(f"View {view.id!r} has an unsafe export name: {name!r}")
    return Path(name).with_suffix(".pdf").name


def export_workspace(workspace: Path, output_directory: Path | None = None) -> dict[str, Any]:
    workspace = workspace.resolve()
    payload = json.loads(workspace.read_text(encoding="utf-8"))
    graph = graph_from_v2_payload(payload)
    data_path = workspace.parent / str(payload["data_file"])
    checksum = hashlib.sha256(data_path.read_bytes()).hexdigest()
    if checksum != payload["data_sha256"]:
        raise ValueError(f"Workspace HDF checksum mismatch: {data_path}")
    snapshots = LazySnapshotFrames(data_path, tuple(payload["materialized_nodes"]))
    session = WorkspaceSession(onepiece_operation_registry())
    output = (output_directory or workspace.parent / "images").resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "adsorbate_reaction_free_energies.graph_manifest.json"
    previous_files: set[str] = set()
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in previous.get("views", ()):
            if not isinstance(item, dict):
                continue
            for key in ("pdf", "preview_png", "interactive_html"):
                name = Path(str(item.get(key, ""))).name
                if name:
                    previous_files.add(name)

    rendered: list[tuple[Any, Any, Path, Path]] = []
    for view in graph.views.values():
        for node_id in view.source_nodes:
            if not session.is_in_memory(node_id):
                session.restore(node_id, snapshots[node_id])
        figure = session.renderer.render(graph, view.id)
        pdf = output / _export_name(view)
        preview = pdf.with_suffix(".preview.png")
        rendered.append((view, figure, pdf, preview))

    plotly_outputs: list[tuple[Any, Path, str]] = []
    manifest_views: list[dict[str, Any]] = []
    for view, figure, pdf, preview in rendered:
        if figure.__class__.__module__.startswith("plotly."):
            figure.write_html(pdf.with_suffix(".html"), include_plotlyjs="cdn")
            plotly_outputs.extend(((figure, pdf, "pdf"), (figure, preview, "png")))
        else:
            figure.savefig(pdf, format="pdf", bbox_inches="tight")
            figure.savefig(preview, format="png", dpi=100, bbox_inches="tight")
        frame = session.frame_for_compute(view.source_nodes[0])
        manifest_views.append(
            {
                "view_id": view.id,
                "view_type": view.view_type,
                "source_nodes": list(view.source_nodes),
                "source_rows": len(frame),
                "pdf": pdf.name,
                "preview_png": preview.name,
                "interactive_html": (
                    pdf.with_suffix(".html").name
                    if figure.__class__.__module__.startswith("plotly.")
                    else None
                ),
            }
        )

    plotly_static_export = "not_required"
    if plotly_outputs:
        try:
            import plotly.io as pio

            pio.write_images(
                [item[0] for item in plotly_outputs],
                [item[1] for item in plotly_outputs],
                format=[item[2] for item in plotly_outputs],
                width=[int(item[0].layout.width or 700) for item in plotly_outputs],
                height=[int(item[0].layout.height or 500) for item in plotly_outputs],
            )
            plotly_static_export = "kaleido_exact"
        except Exception as exc:
            plotly_static_export = f"matplotlib_preview; exact figure in HTML; Kaleido error: {exc}"
            for figure, target, format_name in plotly_outputs:
                _save_plotly_preview(figure, target, format_name)

    manifest = {
        "asset_group": "adsorbate_reaction_workspace_graphs",
        "workspace": str(workspace),
        "workspace_generator": payload.get("generator"),
        "data_file": data_path.name,
        "data_sha256": checksum,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "export_script": "scripts/export_adsorbate_reaction_workspace_graphs.py",
        "view_count": len(manifest_views),
        "plotly_static_export": plotly_static_export,
        "views": manifest_views,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    current_files = {
        str(item[key])
        for item in manifest_views
        for key in ("pdf", "preview_png", "interactive_html")
        if item.get(key)
    }
    for stale_name in sorted(previous_files - current_files):
        (output / stale_name).unlink(missing_ok=True)
    return {"views": len(manifest_views), "output": str(output), "manifest": str(manifest_path)}


def _save_plotly_preview(figure: Any, target: Path, format_name: str) -> None:
    """Write a deterministic static preview when Kaleido cannot start Chrome."""
    from matplotlib.figure import Figure

    preview = Figure(figsize=(9.5, 5.4), dpi=100)
    axis = preview.add_subplot(111)
    for position, trace in enumerate(figure.data):
        name = (
            "_nolegend_"
            if trace.showlegend is False
            else str(trace.name or f"series {position + 1}")
        )
        raw_x = () if trace.x is None else trace.x
        y = np.asarray(() if trace.y is None else trace.y, dtype=float)
        if trace.type == "waterfall":
            x = [str(value) for value in raw_x]
            absolute = 0.0
            measures = () if trace.measure is None else trace.measure
            positions = np.arange(len(x), dtype=float)
            for index, (measure, value) in enumerate(zip(measures, y, strict=False)):
                previous = absolute
                if measure == "absolute":
                    absolute = float(value)
                elif measure == "relative":
                    absolute += float(value)
                if measure == "total":
                    lower, height, color = min(0.0, absolute), abs(absolute), "#334155"
                else:
                    lower = min(previous, absolute) if measure == "relative" else min(0.0, absolute)
                    height = abs(absolute - previous) if measure == "relative" else abs(absolute)
                    color = "#CC6F47" if absolute >= previous else "#5477C4"
                axis.bar(index, height, bottom=lower, width=0.7, color=color, label=name if index == 0 else None)
                if index and measure != "total":
                    axis.hlines(previous, index - 0.65, index - 0.35, color="#64748b", linewidth=1)
            axis.set_xticks(positions, x)
        else:
            try:
                x_numeric = np.asarray(raw_x, dtype=float)
            except (TypeError, ValueError):
                x_numeric = None
            x = x_numeric if x_numeric is not None else [str(value) for value in raw_x]
            mode = str(getattr(trace, "mode", "") or "")
            if "markers" in mode and "lines" not in mode:
                axis.scatter(x, y, s=18, alpha=0.65, label=name)
            else:
                line_color = getattr(getattr(trace, "line", None), "color", None)
                plotly_dash = getattr(getattr(trace, "line", None), "dash", None)
                line_style = {
                    "dash": "--", "dot": ":", "dashdot": "-.", "solid": "-",
                }.get(str(plotly_dash), "-")
                axis.plot(
                    x,
                    y,
                    marker="o" if "markers" in mode else None,
                    linewidth=2,
                    color=line_color,
                    linestyle=line_style,
                    label=name,
                )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.grid(True, alpha=0.25)
    title_text = figure.layout.title.text
    axis.set_title("Reaction graph" if title_text is None else str(title_text))
    axis.set_xlabel(str(figure.layout.xaxis.title.text or ""))
    axis.set_ylabel(str(figure.layout.yaxis.title.text or ""))
    tick_values = figure.layout.xaxis.tickvals
    tick_labels = figure.layout.xaxis.ticktext
    if tick_values is not None and tick_labels is not None:
        axis.set_xticks(list(tick_values), [str(value) for value in tick_labels])
        axis.tick_params(axis="x", rotation=30)
    if any(trace.type == "waterfall" for trace in figure.data):
        axis.tick_params(axis="x", rotation=30)
    for annotation in figure.layout.annotations or ():
        if annotation.x is None or annotation.y is None or annotation.text is None:
            continue
        font = annotation.font
        axis.text(
            float(annotation.x),
            float(annotation.y),
            str(annotation.text),
            color=str(font.color or "#334155"),
            fontsize=float(font.size or 10),
            horizontalalignment="center",
            verticalalignment="center",
        )
    y_range = figure.layout.yaxis.range
    if y_range is not None and len(y_range) == 2:
        axis.set_ylim(float(y_range[0]), float(y_range[1]))
    if figure.data:
        legend = figure.layout.legend
        if str(legend.orientation or "") == "h" and float(legend.y or 0.0) < 0.0:
            entry_width = float(legend.entrywidth or 1.0)
            columns = max(1, round(1.0 / entry_width))
            axis.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.28),
                ncol=columns,
            )
        elif str(legend.orientation or "") == "h" and float(legend.y or 0.0) >= 1.0:
            entry_width = float(legend.entrywidth or 1.0)
            columns = max(1, round(1.0 / entry_width))
            axis.legend(
                loc="lower center",
                bbox_to_anchor=(0.5, 1.02),
                ncol=columns,
            )
        else:
            axis.legend(loc="best")
    preview.tight_layout()
    preview.savefig(target, format=format_name, dpi=100, bbox_inches="tight")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--output-directory", type=Path)
    args = parser.parse_args()
    print(export_workspace(args.workspace, args.output_directory))


if __name__ == "__main__":
    main()
