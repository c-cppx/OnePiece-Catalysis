"""Read-only conversion of V1 graph declarations to the strict V2 model."""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .graph import DataFrameEdge, DataFrameGraph, DataFrameNode, ViewSpec


@dataclass(frozen=True, slots=True)
class V1MigrationResult:
    graph: DataFrameGraph
    warnings: tuple[str, ...]
    blocked_edges: tuple[str, ...]


def migrate_v1_graph(payload: Mapping[str, Any]) -> V1MigrationResult:
    """Convert V1 JSON declarations without executing or modifying them."""

    if payload.get("format") != "onepiece-dataframe-workbench-v1":
        raise ValueError("Not a OnePiece DataFrame Workbench V1 payload")
    raw_nodes = list(payload.get("nodes", ()))
    raw_edges = list(payload.get("edges", ()))
    produced = {
        str(edge["target_node"])
        for edge in raw_edges
        if str(edge.get("operation")) != "view.saved_graph"
    }
    nodes: dict[str, DataFrameNode] = {}
    for item in raw_nodes:
        node_id = str(item["id"])
        nodes[node_id] = DataFrameNode(
            id=node_id,
            name=str(item.get("name", node_id)),
            is_root=node_id not in produced,
            description=str(item.get("description", "")),
            x=float(item.get("x", 0.0)),
            y=float(item.get("y", 0.0)),
            display_columns=tuple(map(str, item.get("display_columns", ()))),
        )

    edges: dict[str, DataFrameEdge] = {}
    views: dict[str, ViewSpec] = {}
    warnings: list[str] = []
    blocked: list[str] = []
    view_target_nodes: set[str] = set()
    for item in raw_edges:
        edge_id = str(item["id"])
        operation = str(item["operation"])
        sources = tuple(map(str, item.get("source_nodes", ())))
        target = str(item["target_node"])
        parameters = dict(item.get("parameters", {}))
        if operation == "view.saved_graph":
            views[edge_id] = ViewSpec(
                id=edge_id,
                source_nodes=sources,
                view_type=str(parameters.get("graph_type", "saved_graph")),
                parameters=parameters,
                title=str(item.get("label", "")),
            )
            view_target_nodes.add(target)
            continue
        if operation == "python.function":
            translated = _translate_known_python(edge_id, parameters)
            if translated is None:
                blocked.append(edge_id)
                warnings.append(
                    f"Python edge {edge_id!r} was imported disabled; replace it with a registered DataFrame operation"
                )
            else:
                operation, parameters = translated
                warnings.append(
                    f"Python edge {edge_id!r} was converted to registered operation {operation!r}"
                )
        edges[edge_id] = DataFrameEdge(
            id=edge_id,
            source_nodes=sources,
            target_node=target,
            operation_id=operation,
            parameters=parameters,
            label=str(item.get("label", "")),
        )

    # V1 created artificial target nodes for saved views. Remove them only when
    # they have no role in the DataFrame dependency graph.
    referenced_by_data = {
        node_id
        for edge in edges.values()
        for node_id in (*edge.source_nodes, edge.target_node)
    }
    for node_id in view_target_nodes - referenced_by_data:
        nodes.pop(node_id, None)
    return V1MigrationResult(
        graph=DataFrameGraph(nodes=nodes, edges=edges, views=views),
        warnings=tuple(warnings),
        blocked_edges=tuple(blocked),
    )


_KNOWN_WORKSPACE_FUNCTIONS = {
    "classify_adsorbate_rows": "adsorbate_workspace.classify",
    "apply_name_adsorbates": "adsorbate_workspace.name_adsorbates",
    "assign_clean_surface_ancestors": "adsorbate_workspace.assign_clean_ancestors",
    "add_strict_free_energies": "adsorbate_workspace.strict_free_energies",
    "annotate_reaction_eligibility": "adsorbate_workspace.reaction_eligibility",
    "eligible_reaction_rows": "adsorbate_workspace.eligible_rows",
    "excluded_reaction_rows": "adsorbate_workspace.excluded_rows",
    "strict_gas_reference_table": "adsorbate_workspace.gas_references",
    "reaction_state_candidates": "adsorbate_workspace.reaction_states",
    "add_alloy_comparison_metadata": "adsorbate_workspace.comparison_metadata",
    "select_representative_states": "adsorbate_workspace.representative_states",
    "product_relative_to_methanol": "adsorbate_workspace.product_relative_to_methanol",
    "prepare_alloy_comparison": "adsorbate_workspace.prepare_alloy_comparison",
    "prepare_adsorbate_calculation_bars": "adsorbate_workspace.prepare_adsorbate_bars",
}


def _translate_known_python(
    edge_id: str,
    parameters: Mapping[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    """Translate only the generated, one-call backend recipes used by V1.

    No code is executed. The AST must contain a transform function whose return
    value is one recognized backend call with literal keyword arguments.
    """

    code = parameters.get("code")
    if not isinstance(code, str):
        return None
    if edge_id == "calculate_surface_alloying_energy" and (
        "surface_alloying_energy_symbolic_eV_per_modifier" in code
        and "oxide_energy_eV_per_formula" in code
    ):
        return "energy.surface_alloying_symbolic", {}
    phase_match = re.fullmatch(
        r"calculate_phase_(score|geometry|functions)_([a-z]+)_(211|111|110|100)",
        edge_id,
    )
    if phase_match:
        kind, system, facet = phase_match.groups()
        modifier = "Zn" if system.endswith("zn") else "Ga"
        if kind in {"score", "geometry"}:
            return (
                "phase_workspace.selection_columns",
                {
                    "modifier": modifier,
                    "facet": facet,
                    "temperature_K": 550.15,
                    "coverage_decimals": 1,
                },
            )
        return (
            "phase_workspace.h2_h2o_expressions",
            {"modifier": modifier, "oxygen_per_modifier": 1.0},
        )
    try:
        module = ast.parse(code)
    except SyntaxError:
        return None
    functions = [node for node in module.body if isinstance(node, ast.FunctionDef)]
    if len(functions) != 1 or functions[0].name != "transform":
        return None
    returns = [node for node in functions[0].body if isinstance(node, ast.Return)]
    if len(returns) != 1 or not isinstance(returns[0].value, ast.Call):
        return None
    call = returns[0].value
    if not isinstance(call.func, ast.Name):
        return None
    operation_id = _KNOWN_WORKSPACE_FUNCTIONS.get(call.func.id)
    if operation_id is None:
        return None
    translated_parameters: dict[str, Any] = {}
    try:
        for keyword in call.keywords:
            if keyword.arg is None:
                return None
            translated_parameters[keyword.arg] = ast.literal_eval(keyword.value)
    except (ValueError, TypeError):
        return None
    return operation_id, translated_parameters
