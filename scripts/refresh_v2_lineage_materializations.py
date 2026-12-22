"""Rebuild a V2 workspace cache with hidden row-lineage metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
from onepiece_studio.desktop_project import (
    LazySnapshotFrames,
    _write_snapshot_hdf,
    dataframe_snapshot_fingerprint,
)

from onepiece.workbench_v2 import (
    DataFrameExecutor,
    graph_from_v2_payload,
    materialization_fingerprint,
    materialization_keys,
    onepiece_operation_registry,
    view_materialization_keys,
)


def refresh_workspace(path: Path) -> None:
    path = path.resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    graph = graph_from_v2_payload(payload)
    registry = onepiece_operation_registry()
    graph.validate(registry)
    data_path = path.parent / str(payload["data_file"])
    roots = tuple(node.id for node in graph.nodes.values() if node.is_root)
    source = LazySnapshotFrames(data_path, roots)
    executor = DataFrameExecutor(registry)
    for node_id in roots:
        executor.set_root(node_id, source[node_id])
    executor.execute_all(graph)
    frames = {node_id: pd.DataFrame(frame) for node_id, frame in executor.frames.items()}
    root_fingerprints = {
        node_id: dataframe_snapshot_fingerprint(frames[node_id]) for node_id in roots
    }
    keys = materialization_keys(graph, registry, root_fingerprints)
    temporary_hdf = data_path.with_suffix(data_path.suffix + ".lineage.tmp")
    temporary_json = path.with_suffix(path.suffix + ".lineage.tmp")
    _write_snapshot_hdf(temporary_hdf, frames)
    payload.update(
        {
            "snapshot_nodes": list(roots),
            "materialized_nodes": [node_id for node_id in graph.nodes if node_id not in roots],
            "materialization_fingerprint": materialization_fingerprint(graph, registry),
            "root_fingerprints": root_fingerprints,
            "materialization_keys": keys,
            "view_materialization_keys": view_materialization_keys(graph, keys),
            "data_sha256": hashlib.sha256(temporary_hdf.read_bytes()).hexdigest(),
        }
    )
    temporary_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_hdf, data_path)
    os.replace(temporary_json, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    args = parser.parse_args()
    refresh_workspace(args.workspace)


if __name__ == "__main__":
    main()
