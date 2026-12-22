"""Persistence adapters for strict V2 DataFrame workflow declarations."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .frame import INPUT_SCHEMA_ALIGNMENT_VERSION, ROW_LINEAGE_VERSION
from .graph import DataFrameEdge, DataFrameGraph, DataFrameNode, ViewSpec
from .operations import DataFrameOperationRegistry


def materialization_fingerprint(graph: DataFrameGraph, registry: DataFrameOperationRegistry) -> str:
    """Fingerprint graph semantics that determine cached derived frames."""

    declarations = []
    for edge in sorted(graph.edges.values(), key=lambda item: item.id):
        spec = registry.get(edge.operation_id)
        declarations.append(
            {
                "id": edge.id,
                "sources": edge.source_nodes,
                "target": edge.target_node,
                "operation": edge.operation_id,
                "implementation_version": spec.implementation_version,
                "row_lineage_version": ROW_LINEAGE_VERSION,
                "input_schema_alignment_version": (
                    INPUT_SCHEMA_ALIGNMENT_VERSION if len(edge.source_nodes) > 1 else None
                ),
                "parameters": edge.parameters,
            }
        )
    return hashlib.sha256(
        json.dumps(declarations, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def materialization_keys(
    graph: DataFrameGraph,
    registry: DataFrameOperationRegistry,
    root_fingerprints: Mapping[str, str],
) -> dict[str, str]:
    """Return content-addressed keys for roots and every derived node.

    A derived key depends only on its producing edge semantics and the keys of
    its direct inputs.  Changing one edge therefore invalidates that node and
    its descendants while preserving unrelated and upstream materializations.
    """

    keys = {
        node_id: str(root_fingerprints[node_id])
        for node_id, node in graph.nodes.items()
        if node.is_root and node_id in root_fingerprints
    }
    missing = [
        node_id
        for node_id, node in graph.nodes.items()
        if node.is_root and node_id not in keys
    ]
    if missing:
        raise ValueError(f"Root fingerprints are missing for: {missing}")
    for edge in graph.topological_edges(registry):
        spec = registry.get(edge.operation_id)
        keys[edge.target_node] = hashlib.sha256(
            json.dumps(
                {
                    "edge_id": edge.id,
                    "sources": edge.source_nodes,
                    "target": edge.target_node,
                    "operation": edge.operation_id,
                    "implementation_version": spec.implementation_version,
                    "row_lineage_version": ROW_LINEAGE_VERSION,
                    "input_schema_alignment_version": (
                        INPUT_SCHEMA_ALIGNMENT_VERSION
                        if len(edge.source_nodes) > 1
                        else None
                    ),
                    "parameters": edge.parameters,
                    "input_materialization_keys": [keys[source] for source in edge.source_nodes],
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
    return keys


def view_materialization_keys(
    graph: DataFrameGraph,
    node_keys: Mapping[str, str],
) -> dict[str, str]:
    """Return graph-cache keys from rendering parameters only."""

    result: dict[str, str] = {}
    for view in graph.views.values():
        result[view.id] = hashlib.sha256(
            json.dumps(
                {
                    "view_type": view.view_type,
                    "parameters": view.parameters,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
    return result


def write_asset_manifest(
    path: str | Path,
    *,
    data_file: str,
    graph: DataFrameGraph,
    node_keys: Mapping[str, str],
    graph_files: Mapping[str, tuple[str, str]],
    saved_nodes: set[str] | None = None,
    dataframe_files: Mapping[str, str] | None = None,
) -> None:
    """Write a deliberately simple tab-separated DataFrame/edge/graph cache index."""

    view_keys = view_materialization_keys(graph, node_keys)
    lines = ["# OnePiece materializations v1", "# kind\tid\tfile/target\tpreview\tkey"]
    for node_id in graph.nodes:
        if node_id in node_keys and (saved_nodes is None or node_id in saved_nodes):
            filename = (dataframe_files or {}).get(node_id, data_file)
            lines.append(f"dataframe\t{node_id}\t{filename}\t-\t{node_keys[node_id]}")
    for edge in graph.edges.values():
        lines.append(
            f"edge\t{edge.id}\t{edge.target_node}\t-\t{node_keys[edge.target_node]}"
        )
    for view_id, (pdf_file, preview_file) in graph_files.items():
        lines.append(
            f"graph\t{view_id}\t{pdf_file}\t{preview_file}\t{view_keys[view_id]}"
        )
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_asset_manifest(path: str | Path) -> dict[str, dict[str, tuple[str, ...]]]:
    """Read the simple materialization manifest, ignoring malformed lines."""

    result: dict[str, dict[str, tuple[str, ...]]] = {
        "dataframe": {},
        "edge": {},
        "graph": {},
    }
    manifest = Path(path)
    if not manifest.is_file():
        return result
    for raw_line in manifest.read_text(encoding="utf-8").splitlines():
        if not raw_line or raw_line.startswith("#"):
            continue
        fields = raw_line.split("\t")
        if len(fields) != 5 or fields[0] not in result:
            continue
        result[fields[0]][fields[1]] = tuple(fields[2:])
    return result


def graph_from_v2_payload(payload: Mapping[str, Any]) -> DataFrameGraph:
    """Build a strict graph from a V2 workspace JSON payload."""
    if payload.get("format") != "onepiece-dataframe-workbench-v2":
        raise ValueError("Not a OnePiece DataFrame Workbench V2 payload")

    nodes: dict[str, DataFrameNode] = {}
    for raw in payload.get("nodes", ()):
        item = dict(raw)
        node = DataFrameNode(
            id=str(item["id"]),
            name=str(item.get("name", item["id"])),
            is_root=bool(item.get("is_root", False)),
            description=str(item.get("description", "")),
            x=float(item.get("x", 0.0)),
            y=float(item.get("y", 0.0)),
            display_columns=tuple(map(str, item.get("display_columns", ()))),
        )
        nodes[node.id] = node

    edges: dict[str, DataFrameEdge] = {}
    for raw in payload.get("edges", ()):
        item = dict(raw)
        edge = DataFrameEdge(
            id=str(item["id"]),
            source_nodes=tuple(map(str, item.get("source_nodes", ()))),
            target_node=str(item["target_node"]),
            operation_id=str(item["operation_id"]),
            parameters=dict(item.get("parameters", {})),
            label=str(item.get("label", "")),
        )
        edges[edge.id] = edge

    views: dict[str, ViewSpec] = {}
    for raw in payload.get("views", ()):
        item = dict(raw)
        view = ViewSpec(
            id=str(item["id"]),
            source_nodes=tuple(map(str, item.get("source_nodes", ()))),
            view_type=str(item["view_type"]),
            parameters=dict(item.get("parameters", {})),
            title=str(item.get("title", "")),
        )
        views[view.id] = view

    return DataFrameGraph(nodes=nodes, edges=edges, views=views)
