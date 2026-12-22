"""Declare explicit phase-preparation nodes for legacy saved views."""

from __future__ import annotations

from dataclasses import replace

from onepiece.workbench_v2 import DataFrameEdge, DataFrameGraph, DataFrameNode


def _available_id(existing: set[str], preferred: str) -> str:
    candidate = preferred
    position = 2
    while candidate in existing:
        candidate = f"{preferred}_{position}"
        position += 1
    existing.add(candidate)
    return candidate


def migrate_phase_views_to_prepared_data(graph: DataFrameGraph) -> DataFrameGraph:
    """Return a graph where phase views consume registered preparation edges."""

    nodes = dict(graph.nodes)
    edges = dict(graph.edges)
    views = dict(graph.views)
    identifiers = set(nodes) | set(edges)
    changed = False
    for view_id, view in tuple(views.items()):
        config = dict(view.parameters.get("config", view.parameters))
        if bool(config.get("prepared_phase_data", False)):
            continue
        if view.view_type in {"phase_temperature", "phase_operating_conditions"}:
            if not view.source_nodes:
                continue
            source_id = str(config.get("node_id", view.source_nodes[0]))
            expression = str(config.get("expression", "phase_expression"))
            filtered_id = _available_id(identifiers, f"{view_id}__valid_candidates")
            filter_edge_id = _available_id(identifiers, f"{view_id}__select_valid_candidates")
            nodes[filtered_id] = DataFrameNode(
                id=filtered_id,
                name=f"Valid phase candidates · {view.title or view.id}",
                x=nodes[source_id].x + 180.0,
                y=nodes[source_id].y + 40.0,
            )
            edges[filter_edge_id] = DataFrameEdge(
                id=filter_edge_id,
                source_nodes=(source_id,),
                target_node=filtered_id,
                operation_id="phase_view.select_valid_candidates",
                parameters={"expression_column": expression},
            )
            node_id = _available_id(identifiers, f"{view_id}__prepared_regions")
            edge_id = _available_id(identifiers, f"{view_id}__prepare_regions")
            nodes[node_id] = DataFrameNode(
                id=node_id,
                name=f"Prepared regions · {view.title or view.id}",
                x=nodes[source_id].x + 360.0,
                y=nodes[source_id].y + 80.0,
            )
            edges[edge_id] = DataFrameEdge(
                id=edge_id,
                source_nodes=(filtered_id,),
                target_node=node_id,
                operation_id="phase_view.prepare_temperature_regions",
                parameters={
                    "expression_column": expression,
                    "label_column": str(config.get("legend_label", "Name")),
                    "color_column": str(config.get("color_column", "alloy_percent")),
                    "clean_reference_label": str(
                        config.get("clean_reference", "clean reference")
                    ),
                    "source_ratio_symbol": str(
                        config.get("source_ratio_symbol", "p_H2_over_p_H2O")
                    ),
                    "ratio_log10_bounds": [
                        float(config.get("ratio_log_min", -8.0)),
                        float(config.get("ratio_log_max", 8.0)),
                    ],
                    "temperature_bounds_k": [
                        float(config.get("temperature_min", 400.0)),
                        float(config.get("temperature_max", 800.0)),
                    ],
                },
            )
            config.update({"node_id": node_id, "prepared_phase_data": True})
            views[view_id] = replace(
                view,
                source_nodes=(node_id,),
                parameters={**view.parameters, "config": config},
            )
            changed = True
        elif view.view_type == "phase_fixed_temperature":
            raw_panels = config.get("panels", ())
            if not isinstance(raw_panels, list) or not raw_panels:
                continue
            prepared_nodes: list[str] = []
            prepared_panels: list[dict[str, object]] = []
            for position, raw_panel in enumerate(raw_panels, start=1):
                panel = dict(raw_panel)
                source_id = str(panel["node_id"])
                expression = str(panel.get("expression", "phase_expression"))
                filtered_id = _available_id(
                    identifiers, f"{view_id}__valid_candidates_{position}"
                )
                filter_edge_id = _available_id(
                    identifiers, f"{view_id}__select_valid_candidates_{position}"
                )
                nodes[filtered_id] = DataFrameNode(
                    id=filtered_id,
                    name=f"Valid phase candidates · {nodes[source_id].name}",
                    x=nodes[source_id].x + 180.0,
                    y=nodes[source_id].y + 40.0,
                )
                edges[filter_edge_id] = DataFrameEdge(
                    id=filter_edge_id,
                    source_nodes=(source_id,),
                    target_node=filtered_id,
                    operation_id="phase_view.select_valid_candidates",
                    parameters={"expression_column": expression},
                )
                node_id = _available_id(
                    identifiers, f"{view_id}__prepared_interval_{position}"
                )
                edge_id = _available_id(
                    identifiers, f"{view_id}__prepare_interval_{position}"
                )
                title = str(panel.get("title", nodes[source_id].name))
                nodes[node_id] = DataFrameNode(
                    id=node_id,
                    name=f"Prepared intervals · {title}",
                    x=nodes[source_id].x + 360.0,
                    y=nodes[source_id].y + 80.0,
                )
                edges[edge_id] = DataFrameEdge(
                    id=edge_id,
                    source_nodes=(filtered_id,),
                    target_node=node_id,
                    operation_id="phase_view.prepare_fixed_temperature_intervals",
                    parameters={
                        "expression_column": expression,
                        "label_column": str(panel.get("label", "alloy_percent")),
                        "color_column": str(config.get("color_column", "alloy_percent")),
                        "temperature_k": float(config.get("temperature", 500.0)),
                        "displayed_ratio_bounds": [
                            10.0 ** float(config.get("ratio_log_min", -8.0)),
                            10.0 ** float(config.get("ratio_log_max", 0.0)),
                        ],
                        "clean_reference_label": str(
                            panel.get("clean_reference_label", "clean reference")
                        ),
                        "include_clean_reference": bool(
                            panel.get(
                                "include_clean_reference",
                                config.get("include_clean_reference", True),
                            )
                        ),
                        "panel": title,
                    },
                )
                prepared_nodes.append(node_id)
                prepared_panels.append({**panel, "node_id": node_id})
            config.update({"panels": prepared_panels, "prepared_phase_data": True})
            views[view_id] = replace(
                view,
                source_nodes=tuple(prepared_nodes),
                parameters={**view.parameters, "config": config},
            )
            changed = True
    if not changed:
        return graph
    return DataFrameGraph(nodes=nodes, edges=edges, views=views)
