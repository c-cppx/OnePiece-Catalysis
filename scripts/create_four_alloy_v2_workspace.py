"""Generate a fully materialized strict V2 workspace from the Chapter 3 declaration."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from onepiece_studio.desktop_project import (
    LazySnapshotFrames,
    _write_snapshot_hdf,
    dataframe_snapshot_fingerprint,
)
from onepiece_studio.workbench_v3.phase_migration import migrate_phase_views_to_prepared_data

from onepiece.workbench_v2 import (
    DataFrameExecutor,
    materialization_fingerprint,
    materialization_keys,
    migrate_v1_graph,
    onepiece_operation_registry,
)


def generate_v2_workspace(source: Path, target: Path) -> dict[str, int]:
    """Migrate, validate, execute, and persist one V1 declaration as native V2."""

    source = source.resolve()
    target = target.resolve()
    original = json.loads(source.read_text(encoding="utf-8"))
    migration = migrate_v1_graph(original)
    if migration.blocked_edges:
        raise ValueError(
            "Cannot generate V2; replace blocked operations first: "
            f"{list(migration.blocked_edges)}"
        )
    graph = migrate_phase_views_to_prepared_data(migration.graph)
    registry = onepiece_operation_registry()
    graph.validate(registry)

    source_hdf = source.parent / str(original["data_file"])
    expected = str(original.get("data_sha256", ""))
    actual = hashlib.sha256(source_hdf.read_bytes()).hexdigest()
    if expected and expected != actual:
        raise ValueError("Source workspace HDF checksum mismatch")
    root_nodes = tuple(node.id for node in graph.nodes.values() if node.is_root)
    source_frames = LazySnapshotFrames(source_hdf, root_nodes)
    executor = DataFrameExecutor(registry)
    for node_id in root_nodes:
        executor.set_root(node_id, source_frames[node_id])
    active_edge = None

    def remember_edge(event: str, payload: object) -> None:
        nonlocal active_edge
        if event == "edge_started":
            active_edge = payload

    try:
        executor.execute_all(graph, event_sink=remember_edge)
    except Exception as exc:
        if active_edge is None:
            raise
        raise RuntimeError(
            f"Workspace generation failed at edge {active_edge.id!r} "
            f"({active_edge.operation_id}) targeting {active_edge.target_node!r}: {exc}"
        ) from exc

    target.parent.mkdir(parents=True, exist_ok=True)
    target_hdf = target.with_suffix(".h5")
    temporary_hdf = target_hdf.with_suffix(target_hdf.suffix + ".tmp")
    temporary_json = target.with_suffix(target.suffix + ".tmp")
    frames = {node_id: pd.DataFrame(frame) for node_id, frame in executor.frames.items()}
    root_fingerprints = {
        node_id: dataframe_snapshot_fingerprint(frames[node_id]) for node_id in root_nodes
    }
    node_materialization_keys = materialization_keys(graph, registry, root_fingerprints)
    _write_snapshot_hdf(temporary_hdf, frames)
    derived_nodes = [node_id for node_id in graph.nodes if node_id not in root_nodes]
    payload = {
        "format": "onepiece-dataframe-workbench-v2",
        "nodes": [asdict(node) for node in graph.nodes.values()],
        "edges": [asdict(edge) for edge in graph.edges.values()],
        "views": [asdict(view) for view in graph.views.values()],
        "snapshot_nodes": list(root_nodes),
        "materialized_nodes": derived_nodes,
        "materialization_fingerprint": materialization_fingerprint(graph, registry),
        "root_fingerprints": root_fingerprints,
        "materialization_keys": node_materialization_keys,
        "materialization_policy": "run_all_graphs_per_node_cache_v1",
        "data_file": target_hdf.name,
        "data_sha256": hashlib.sha256(temporary_hdf.read_bytes()).hexdigest(),
        "generator": "scripts/create_four_alloy_v2_workspace.py",
        "source_workspace": str(source),
        "source_workspace_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "migration_warnings": list(migration.warnings),
        "asset_summary": {
            "dataframe_nodes": len(graph.nodes),
            "operations": len(graph.edges),
            "saved_views": len(graph.views),
            "materialized_frames": len(frames),
        },
    }
    temporary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary_hdf.replace(target_hdf)
    temporary_json.replace(target)
    return {node_id: len(frame) for node_id, frame in frames.items()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "source",
        type=Path,
        nargs="?",
        default=Path("workspaces/chapter3_four_alloys_oxide_references.onepiece-workbench.json"),
    )
    parser.add_argument(
        "target",
        type=Path,
        nargs="?",
        default=Path("workspaces/chapter3_four_alloys_oxide_references.onepiece-v2.json"),
    )
    args = parser.parse_args()
    counts = generate_v2_workspace(args.source, args.target)
    print(f"Generated {len(counts)} materialized V2 DataFrames at {args.target.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
