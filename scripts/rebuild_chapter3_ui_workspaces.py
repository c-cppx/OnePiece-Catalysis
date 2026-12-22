"""Rebuild full-database Chapter 3 workspaces for OnePiece Studio."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from onepiece_studio.desktop_project import (
    DesktopProject,
    SourceDescriptor,
    save_desktop_project,
)

from onepiece.evaluation import evaluation_schema_fingerprint, read_evaluation_hdf
from onepiece.nodes import GraphEdge, GraphNode, NodeGraph

SYSTEMS = {
    "CuGa": ("Cu", "Ga", "Ga2O3-bulk-mp-886", {"Ga": 2, "O": 3}, True),
    "CuZn": ("Cu", "Zn", "ZnO-bulk", {"Zn": 1, "O": 1}, True),
    "NiGa": ("Ni", "Ga", "Ga2O3-bulk-mp-886", {"Ga": 2, "O": 3}, False),
    "NiZn": ("Ni", "Zn", "ZnO-bulk", {"Zn": 1, "O": 1}, False),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-hdf", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_path = args.evaluation_hdf.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = read_evaluation_hdf(source_path, key="df")
    descriptor = SourceDescriptor(
        node_id="source",
        path=str(source_path),
        key="df",
        dataset_id="chapter3_evaluation",
    )
    projects: dict[str, object] = {}
    for label, (host, modifier, oxide_name, formula, drop_plain) in SYSTEMS.items():
        node_id = f"{label.lower()}_phase_inputs"
        graph = NodeGraph(
            nodes=(
                GraphNode(
                    "source",
                    "source.dataframe",
                    {"dataset_id": "chapter3_evaluation"},
                    label="chapter3_evaluation.hdf — 4,979 rows",
                    x=80,
                    y=100,
                ),
                GraphNode(
                    node_id,
                    "workflow.oxide_buffered_inputs",
                    {
                        "label": label,
                        "host": host,
                        "modifier": modifier,
                        "oxide_name": oxide_name,
                        "oxide_formula_unit": formula,
                        "temperature_K": 500.0,
                        "fmax_threshold_eV_per_A": 0.05,
                        "dmu_O_grid_points": 301,
                        "facets": ["111", "100", "211", "110"],
                        "surface_curation": "strict",
                        "drop_plain_211_when_211_hk_exists": drop_plain,
                    },
                    label=f"{label} phase-input recipe",
                    x=420,
                    y=100,
                ),
            ),
            edges=(GraphEdge("source", "table", node_id, "table"),),
        )
        project_path = output_dir / f"chapter3_{label.lower()}_phase_inputs.onepiece.json"
        save_desktop_project(
            DesktopProject(graph=graph, sources=(descriptor,)),
            project_path,
            source_frames={"source": frame},
        )
        projects[label] = {
            "project": project_path.name,
            "snapshot": project_path.name.replace(".onepiece.json", ".onepiece.h5"),
            "host": host,
            "modifier": modifier,
            "oxide_name": oxide_name,
            "drop_plain_211_when_211_hk_exists": drop_plain,
        }
    manifest = {
        "schema_version": "onepiece.chapter3.ui_workspace_group.v1",
        "generator": "scripts/rebuild_chapter3_ui_workspaces.py",
        "source_hdf": str(source_path),
        "source_key": "df",
        "source_rows": int(len(frame)),
        "source_columns": int(len(frame.columns)),
        "source_schema_fingerprint": evaluation_schema_fingerprint(frame),
        "projects": projects,
    }
    (output_dir / "chapter3_workspace_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
