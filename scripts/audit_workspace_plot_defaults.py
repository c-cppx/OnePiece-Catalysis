"""Render every V2 workspace plot with saved and canonical column parameters."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from onepiece_studio.desktop_project import LazySnapshotFrames

from onepiece.workbench_v2 import (
    ViewSpec,
    WorkspaceSession,
    graph_from_v2_payload,
    onepiece_operation_registry,
)

WORKSPACES = (
    "alloys_v2.json",
    "chapter3_four_alloys_oxide_references.onepiece-v2.json",
    "adsorbate_reaction_free_energies.onepiece-v2.json",
    "ui_v2_operation_conformance.json",
)


def _column_default_config(view: ViewSpec) -> dict[str, object]:
    config = copy.deepcopy(dict(view.parameters.get("config", view.parameters)))
    if view.view_type == "pie":
        config.pop("column", None)
    elif view.view_type == "xy":
        for series in config.get("series", ()):  # preserve multi-node series declarations
            series.pop("x", None)
            series.pop("y", None)
    elif view.view_type in {"reaction_profile", "adsorbate_comparison"}:
        config.pop("energy_column", None)
        config.pop("series_column", None)
    elif view.view_type in {"adsorption_bump", "adsorption_waterfall"}:
        for key in (
            "energy_column",
            "state_order_column",
            "state_label_column",
            "series_column",
            "label_column",
        ):
            config.pop(key, None)
    elif view.view_type == "phase_temperature":
        config.pop("expression", None)
        config.pop("legend_label", None)
    elif view.view_type == "phase_fixed_temperature":
        config.pop("color_column", None)
        for panel in config.get("panels", ()):
            panel.pop("expression", None)
            panel.pop("label", None)
    return config


def audit_workspace(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    graph = graph_from_v2_payload(payload)
    hdf = path.parent / str(payload["data_file"])
    keys = tuple(dict.fromkeys((*payload.get("snapshot_nodes", ()), *payload.get("materialized_nodes", ()))))
    frames = LazySnapshotFrames(hdf, keys)
    needed = set()
    for view in graph.views.values():
        needed.update(view.source_nodes)
        config = dict(view.parameters.get("config", view.parameters))
        needed.update(str(series["node_id"]) for series in config.get("series", ()) if "node_id" in series)
        needed.update(str(panel["node_id"]) for panel in config.get("panels", ()) if "node_id" in panel)
    session = WorkspaceSession(onepiece_operation_registry())
    for node_id in sorted(needed):
        session.restore(node_id, frames[node_id])
    failures: list[dict[str, str]] = []
    for view in graph.views.values():
        try:
            saved = session.renderer.render(graph, view.id)
            if not saved.__class__.__module__.startswith("plotly."):
                raise TypeError(f"saved render returned {saved.__class__.__module__}.{saved.__class__.__name__}")
            original = graph.views[view.id]
            graph.views[view.id] = ViewSpec(
                view.id,
                view.source_nodes,
                view.view_type,
                {"config": _column_default_config(view)},
                view.title,
            )
            default = session.renderer.render(graph, view.id)
            graph.views[view.id] = original
            if not default.__class__.__module__.startswith("plotly."):
                raise TypeError(f"default render returned {default.__class__.__module__}.{default.__class__.__name__}")
        except Exception as exc:  # audit records every graph before returning failure
            failures.append({"view_id": view.id, "error": f"{type(exc).__name__}: {exc}"})
    session.close()
    return {"workspace": path.name, "views": len(graph.views), "failures": failures}


def main() -> int:
    root = Path(__file__).resolve().parents[1] / "workspaces"
    results = [audit_workspace(root / name) for name in WORKSPACES]
    print(json.dumps(results, indent=2))
    return int(any(result["failures"] for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
