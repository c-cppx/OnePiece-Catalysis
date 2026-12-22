"""Re-run saved V2 workspaces and compare every node with its saved baseline."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from onepiece_studio.desktop_project import LazySnapshotFrames

from onepiece.row_identity import INTERNAL_ROW_COLUMNS
from onepiece.workbench_v2 import (
    DataFrameExecutor,
    graph_from_v2_payload,
    onepiece_operation_registry,
)

DEFAULT_WORKSPACES = (
    Path("workspaces/alloys_v2.json"),
    Path("workspaces/adsorbate_reaction_free_energies.onepiece-v2.json"),
)


@dataclass(frozen=True, slots=True)
class NodeComparison:
    workspace: str
    node_id: str
    identical: bool
    detail: str = ""


def _compare_frames(expected: pd.DataFrame, actual: pd.DataFrame) -> str:
    ignored = [
        column
        for column in INTERNAL_ROW_COLUMNS
        if column in expected.columns or column in actual.columns
    ]
    expected = expected.drop(columns=ignored, errors="ignore").reset_index(drop=True)
    actual = actual.drop(columns=ignored, errors="ignore").reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(
            expected,
            actual,
            check_dtype=False,
            check_exact=True,
            check_names=True,
            check_like=False,
        )
    except AssertionError as exc:
        return str(exc).splitlines()[0]
    return ""


def compare_workspace(path: Path) -> list[NodeComparison]:
    path = path.resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    graph = graph_from_v2_payload(payload)
    registry = onepiece_operation_registry()
    graph.validate(registry)
    node_ids = tuple(graph.nodes)
    roots = tuple(node.id for node in graph.nodes.values() if node.is_root)
    snapshots = LazySnapshotFrames(path.parent / str(payload["data_file"]), node_ids)
    executor = DataFrameExecutor(registry)
    for node_id in roots:
        executor.set_root(node_id, snapshots[node_id])
    executor.execute_all(graph)

    comparisons: list[NodeComparison] = []
    for node_id in node_ids:
        detail = _compare_frames(
            pd.DataFrame(snapshots[node_id]),
            pd.DataFrame(executor.frames[node_id]),
        )
        comparisons.append(
            NodeComparison(path.name, node_id, not detail, detail)
        )
    return comparisons


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("workspaces", nargs="*", type=Path, default=DEFAULT_WORKSPACES)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    comparisons = [
        comparison
        for workspace in args.workspaces
        for comparison in compare_workspace(workspace)
    ]
    comparison_lookup = {
        (item.workspace, item.node_id): item.identical for item in comparisons
    }
    first_differences: list[dict[str, object]] = []
    for workspace in args.workspaces:
        payload = json.loads(workspace.resolve().read_text(encoding="utf-8"))
        graph = graph_from_v2_payload(payload)
        workspace_name = workspace.name
        for edge in graph.edges.values():
            if comparison_lookup.get((workspace_name, edge.target_node), True):
                continue
            if all(
                comparison_lookup.get((workspace_name, source), True)
                for source in edge.source_nodes
            ):
                first_differences.append(
                    {
                        "workspace": workspace_name,
                        "node_id": edge.target_node,
                        "edge_id": edge.id,
                        "operation_id": edge.operation_id,
                    }
                )
    report = {
        "workspaces": [str(path) for path in args.workspaces],
        "node_count": len(comparisons),
        "identical_node_count": sum(item.identical for item in comparisons),
        "first_different_nodes": first_differences,
        "different_nodes": [asdict(item) for item in comparisons if not item.identical],
    }
    if args.report is not None:
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["node_count"] == report["identical_node_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
