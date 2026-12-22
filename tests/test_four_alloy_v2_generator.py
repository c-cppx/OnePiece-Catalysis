from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from onepiece.workbench_v2 import graph_from_v2_payload, onepiece_operation_registry
from onepiece_studio.desktop_project import LazySnapshotFrames, _write_snapshot_hdf
from scripts.create_four_alloy_v2_workspace import generate_v2_workspace


def test_v2_generator_materializes_and_persists_migrated_graph(tmp_path: Path) -> None:
    source_hdf = tmp_path / "source.h5"
    _write_snapshot_hdf(source_hdf, {"source": pd.DataFrame({"A": [1, 2]})})
    source = tmp_path / "source.json"
    source.write_text(
        json.dumps(
            {
                "format": "onepiece-dataframe-workbench-v1",
                "nodes": [
                    {"id": "source", "name": "Source"},
                    {"id": "result", "name": "Result"},
                    {"id": "graph", "name": "Graph"},
                ],
                "edges": [
                    {
                        "id": "calculate",
                        "source_nodes": ["source"],
                        "target_node": "result",
                        "operation": "columns.calculate",
                        "parameters": {"expressions": {"B": "A + 1"}},
                    },
                    {
                        "id": "saved",
                        "source_nodes": ["result"],
                        "target_node": "graph",
                        "operation": "view.saved_graph",
                        "parameters": {
                            "graph_type": "reaction_profile",
                            "config": {"export_name": "result.pdf"},
                        },
                    },
                ],
                "snapshot_nodes": ["source"],
                "data_file": source_hdf.name,
                "data_sha256": hashlib.sha256(source_hdf.read_bytes()).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    target = tmp_path / "result.onepiece-v2.json"

    counts = generate_v2_workspace(source, target)

    payload = json.loads(target.read_text(encoding="utf-8"))
    graph = graph_from_v2_payload(payload)
    graph.validate(onepiece_operation_registry())
    assert counts == {"source": 2, "result": 2}
    assert set(graph.nodes) == {"source", "result"}
    assert set(graph.views) == {"saved"}
    frames = LazySnapshotFrames(target.with_suffix(".h5"), ("source", "result"))
    assert frames["result"]["B"].tolist() == [2, 3]
