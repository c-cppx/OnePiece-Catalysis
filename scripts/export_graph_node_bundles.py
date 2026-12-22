"""Export one calculation-data bundle for every saved V2 graph."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from onepiece_studio.desktop_project import LazySnapshotFrames

from onepiece.node_export import (
    export_node_calculation_bundle,
    resolve_calculation_lineage,
)
from onepiece.workbench_v2 import graph_from_v2_payload


def _safe_directory_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._") or "graph"


def _view_directory_name(view: object) -> str:
    parameters = getattr(view, "parameters", {})
    config = parameters.get("config", {}) if isinstance(parameters, dict) else {}
    export_name = str(config.get("export_name", "")).strip()
    stem = Path(export_name).stem if export_name else str(getattr(view, "id", "graph"))
    if stem.endswith("_bulk_T"):
        stem = stem.removesuffix("_T")
    return _safe_directory_name(stem)


def export_graph_bundles(workspace: Path, output: Path) -> list[dict[str, object]]:
    """Export the exact direct input rows of each graph as one bundle."""

    workspace = workspace.resolve()
    output = output.resolve()
    payload = json.loads(workspace.read_text(encoding="utf-8"))
    data_path = workspace.parent / str(payload["data_file"])
    actual_data_sha256 = hashlib.sha256(data_path.read_bytes()).hexdigest()
    expected_data_sha256 = str(payload.get("data_sha256", ""))
    if expected_data_sha256 and actual_data_sha256 != expected_data_sha256:
        raise ValueError("Workspace HDF checksum mismatch")
    graph = graph_from_v2_payload(payload)
    source_ids = tuple(
        dict.fromkeys(
            [
                "all_data",
                "gas_phases",
                *(node_id for view in graph.views.values() for node_id in view.source_nodes),
            ]
        )
    )
    frames = LazySnapshotFrames(data_path, source_ids)
    authority = pd.DataFrame(frames["all_data"])
    output.mkdir(parents=True, exist_ok=True)
    previous_manifest_path = output / "manifest.json"
    previous_directories: set[str] = set()
    if previous_manifest_path.is_file():
        previous = json.loads(previous_manifest_path.read_text(encoding="utf-8"))
        previous_directories = {
            str(item["bundle_directory"])
            for key in ("graphs", "additional_nodes")
            for item in previous.get(key, ())
            if item.get("bundle_directory")
        }
    rows: list[dict[str, object]] = []

    for position, view in enumerate(graph.views.values(), start=1):
        pieces = []
        for source_node in view.source_nodes:
            piece = pd.DataFrame(frames[source_node]).copy()
            piece.insert(0, "graph_source_node", source_node)
            pieces.append(piece)
        combined = pd.concat(pieces, ignore_index=True, sort=False) if pieces else pd.DataFrame()
        combined = resolve_calculation_lineage(combined, authority)
        directory_name = _view_directory_name(view)
        result = export_node_calculation_bundle(
            combined,
            output / directory_name,
            node_id=f"graph:{view.id}",
            authority_frame=authority,
        )
        rows.append(
            {
                "position": position,
                "view_id": view.id,
                "view_type": view.view_type,
                "title": view.title,
                "source_nodes": list(view.source_nodes),
                "source_row_counts": {
                    node_id: len(frames[node_id]) for node_id in view.source_nodes
                },
                "bundle_directory": directory_name,
                **asdict(result),
            }
        )
        print(f"[{position}/{len(graph.views)}] {view.id}: {len(combined)} rows")

    additional_specs = (
        ("gas_phases", "gasphases", pd.DataFrame(frames["gas_phases"])),
    )
    additional_rows: list[dict[str, object]] = []
    for node_id, directory_name, frame in additional_specs:
        frame = resolve_calculation_lineage(frame, authority)
        result = export_node_calculation_bundle(
            frame,
            output / directory_name,
            node_id=node_id,
            authority_frame=authority,
        )
        additional_rows.append(
            {
                "node_id": node_id,
                "bundle_directory": directory_name,
                **asdict(result),
            }
        )
        print(f"[extra] {node_id}: {result.row_count} rows")

    current_directories = {
        *(str(row["bundle_directory"]) for row in rows),
        *(str(row["bundle_directory"]) for row in additional_rows),
    }
    for stale_name in previous_directories.difference(current_directories):
        stale = output / stale_name
        if stale.parent == output and stale.is_dir():
            shutil.rmtree(stale)
    for stale in output.iterdir():
        if not stale.is_dir() or stale.name in current_directories:
            continue
        stale_manifest = stale / "manifest.json"
        if not stale_manifest.is_file():
            legacy_files = {path.name for path in stale.iterdir() if path.is_file()}
            legacy_directories = [path for path in stale.iterdir() if path.is_dir()]
            if legacy_files == {"node_export.csv"} and all(
                path.name == "structures" for path in legacy_directories
            ):
                shutil.rmtree(stale)
            continue
        try:
            stale_payload = json.loads(stale_manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if stale_payload.get("format") == "onepiece-node-calculation-export-v1":
            shutil.rmtree(stale)

    manifest = {
        "format": "onepiece-graph-source-node-exports-v1",
        "workspace": str(workspace),
        "workspace_sha256": hashlib.sha256(workspace.read_bytes()).hexdigest(),
        "data_file": str(data_path),
        "data_sha256": actual_data_sha256,
        "graph_count": len(rows),
        "bundle_count": len(rows) + len(additional_rows),
        "policy": (
            "One bundle per graph. Multiple direct graph inputs are concatenated with "
            "the graph_source_node provenance column. Upstream transformation nodes are excluded."
        ),
        "graphs": rows,
        "additional_nodes": additional_rows,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = export_graph_bundles(args.workspace, args.output)
    print(f"Exported {len(rows)} graph bundles to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
