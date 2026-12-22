"""Canonical column names for persisted OnePiece application workspaces."""

from __future__ import annotations

import re
from typing import Any

SELECTION_TEMPERATURE_K = 500.0
SELECTION_TEMPERATURE_TOKEN = "500K"


def _replace_tokens(value: Any, replacements: dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {
            _replace_tokens(key, replacements): _replace_tokens(item, replacements)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_replace_tokens(item, replacements) for item in value]
    if isinstance(value, tuple):
        return tuple(_replace_tokens(item, replacements) for item in value)
    if not isinstance(value, str):
        return value
    result = value
    for old, new in sorted(replacements.items(), key=lambda item: len(item[0]), reverse=True):
        result = re.sub(
            rf"(?<![A-Za-z0-9_]){re.escape(old)}(?![A-Za-z0-9_])",
            new,
            result,
        )
    return result


def _phase_column(*, scheme: str, per_area: bool) -> str:
    variable = "muO" if scheme == "oxide_buffered" else "T"
    normalization = "Area" if per_area else "volume"
    return f"Sympy_{variable}_phase_per_{normalization}_eV"


def canonicalize_alloy_workspace_columns(
    payload: dict[str, object], *, scheme: str
) -> None:
    """Rename persisted alloy-workspace columns without changing graph semantics."""

    if scheme not in {"oxide_buffered", "electronic_bulk"}:
        raise ValueError(f"Unknown alloy reference scheme: {scheme!r}")
    for edge in payload.get("edges", []):
        edge_id = str(edge.get("id", "")).lower()
        target = str(edge.get("target_node", "")).lower()
        per_area = not ("bulk" in edge_id or target.startswith("bulk_"))
        phase_column = _phase_column(scheme=scheme, per_area=per_area)
        replaced = _replace_tokens(
            edge,
            {
                "phase_expression_eV_per_A2": phase_column,
                "phase_expression_normalization": f"{phase_column}_normalization",
                "phase_expression_unit": f"{phase_column}_unit",
                "phase_expression": phase_column,
            },
        )
        edge.clear()
        edge.update(replaced)
        if edge.get("operation") == "references.surface_names":
            edge.setdefault("parameters", {})["output_column"] = "alloy_ref_name"
        if edge.get("operation") == "phase_workspace.assign_niga_surface_references":
            edge.setdefault("parameters", {})[
                "reference_name_column"
            ] = "alloy_ref_name"
        if edge.get("operation") == "energy.cluster_alloy_formation":
            edge.setdefault("parameters", {})[
                "reference_name_output_column"
            ] = "alloy_ref_name"
        if edge.get("operation") == "phase_workspace.selection_columns":
            parameters = edge.setdefault("parameters", {})
            parameters.update(
                temperature_K=SELECTION_TEMPERATURE_K,
                expression_column=(
                    f"Sympy_{'muO' if scheme == 'oxide_buffered' else 'T'}_"
                    "alloy_free_energy_per_Area_eV"
                ),
                score_column="G_phase_500K_per_Area_eV",
                geometry_status_column="phase_211_geometry_status",
                modifier_delta_column="phase_modifier_delta",
            )
        if edge.get("operation") == "phase_workspace.filter_surface_phase_rows":
            edge.setdefault("parameters", {})["expression_column"] = (
                f"Sympy_{'muO' if scheme == 'oxide_buffered' else 'T'}_"
                "alloy_free_energy_per_Area_eV"
            )
        if edge.get("operation") == "phase_workspace.h2_h2o_expressions":
            parameters = edge.setdefault("parameters", {})
            parameters.update(
                alloying_column=(
                    f"Sympy_{'muO' if scheme == 'oxide_buffered' else 'T'}_"
                    "alloy_free_energy_per_Area_eV"
                ),
                output_column=_phase_column(scheme=scheme, per_area=True),
                modifier_count_column="phase_modifier_delta",
            )
        if edge.get("operation") == "view.saved_graph":
            config = edge.setdefault("parameters", {}).get("config", {})
            if isinstance(config, dict):
                panels = config.get("panels", ())
                if isinstance(panels, list):
                    for panel in panels:
                        if isinstance(panel, dict) and "node_id" in panel:
                            panel["expression"] = _phase_column(
                                scheme=scheme,
                                per_area=not str(panel["node_id"]).startswith("bulk_"),
                            )
    for node in payload.get("nodes", []):
        node_id = str(node.get("id", "")).lower()
        phase_column = _phase_column(
            scheme=scheme, per_area=not node_id.startswith("bulk_")
        )
        replaced = _replace_tokens(
            node,
            {
                "phase_expression_eV_per_A2": phase_column,
                "phase_expression_normalization": f"{phase_column}_normalization",
                "phase_expression_unit": f"{phase_column}_unit",
                "phase_expression": phase_column,
            },
        )
        node.clear()
        node.update(replaced)
    for view in payload.get("views", []):
        source_nodes = tuple(map(str, view.get("source_nodes", ())))
        per_area = not source_nodes or not all(
            source.startswith("bulk_") for source in source_nodes
        )
        phase_column = _phase_column(scheme=scheme, per_area=per_area)
        replaced = _replace_tokens(
            view,
            {
                "phase_expression_eV_per_A2": phase_column,
                "phase_expression_normalization": f"{phase_column}_normalization",
                "phase_expression_unit": f"{phase_column}_unit",
                "phase_expression": phase_column,
            },
        )
        view.clear()
        view.update(replaced)

    variable = "muO" if scheme == "oxide_buffered" else "T"
    replacements = {
        "surface_alloying_energy_symbolic_eV_per_modifier": (
            "Sympy_muO_alloy_energy_per_modi_eV"
        ),
        "surface_alloying_energy_symbolic_eV_per_A2": (
            "Sympy_muO_alloy_energy_per_Area_eV"
        ),
        "surface_alloying_free_energy_symbolic_eV_per_modifier": (
            f"Sympy_{variable}_alloy_free_energy_per_modi_eV"
        ),
        "surface_alloying_free_energy_symbolic_eV_per_A2": (
            f"Sympy_{variable}_alloy_free_energy_per_Area_eV"
        ),
        "formation_free_energy_per_atom_eV": (
            f"Sympy_{variable}_form_per_atom_eV"
        ),
        "cluster_alloying_free_energy_eV_per_modifier": (
            f"Sympy_{variable}_alloy_free_energy_per_modi_eV"
        ),
        "cluster_alloying_free_energy_500K_eV_per_modifier": (
            "G_alloy_500K_per_modi_eV"
        ),
        "surface_alloying_free_energy_T0_eV_per_modifier": (
            "G_alloy_0K_per_modi_eV"
        ),
        "surface_reference_name": "alloy_ref_name",
        "cluster_reference_name": "alloy_ref_name",
        "adsorbate_reference_name": "adsorbate_ref_name",
        "__phase_selection_free_energy_eV_per_A2": (
            "G_phase_500K_per_Area_eV"
        ),
        "__phase_modifier_delta": "phase_modifier_delta",
        "__phase_211_geometry_status": "phase_211_geometry_status",
        "Free_G": "Sympy_T_free_energy_eV",
    }
    replaced_payload = _replace_tokens(payload, replacements)
    payload.clear()
    payload.update(replaced_payload)
    payload.setdefault("asset_metadata", {})["column_naming"] = {
        "sympy_prefixes": {
            "temperature_only": "Sympy_T_",
            "oxide_buffered": "Sympy_muO_",
        },
        "fixed_temperature_columns_include_temperature": True,
        "phase_selection_temperature_K": SELECTION_TEMPERATURE_K,
        "temperature_token": SELECTION_TEMPERATURE_TOKEN,
        "units_are_suffixes": True,
    }


def legacyize_alloy_workspace_columns(payload: dict[str, object]) -> None:
    """Restore legacy names so older transformation code can upgrade a workspace."""

    replacements = {
        "Sympy_muO_phase_per_Area_eV_unit": "phase_expression_unit",
        "Sympy_muO_phase_per_Area_eV_normalization": "phase_expression_normalization",
        "Sympy_muO_phase_per_volume_eV_unit": "phase_expression_unit",
        "Sympy_muO_phase_per_volume_eV_normalization": "phase_expression_normalization",
        "Sympy_T_phase_per_Area_eV_unit": "phase_expression_unit",
        "Sympy_T_phase_per_Area_eV_normalization": "phase_expression_normalization",
        "Sympy_T_phase_per_volume_eV_unit": "phase_expression_unit",
        "Sympy_T_phase_per_volume_eV_normalization": "phase_expression_normalization",
        "Sympy_muO_phase_per_Area_eV": "phase_expression",
        "Sympy_muO_phase_per_volume_eV": "phase_expression",
        "Sympy_T_phase_per_Area_eV": "phase_expression",
        "Sympy_T_phase_per_volume_eV": "phase_expression",
        "Sympy_muO_alloy_energy_per_modi_eV": (
            "surface_alloying_energy_symbolic_eV_per_modifier"
        ),
        "Sympy_muO_alloy_energy_per_Area_eV": (
            "surface_alloying_energy_symbolic_eV_per_A2"
        ),
        "Sympy_muO_alloy_free_energy_per_Area_eV": (
            "surface_alloying_free_energy_symbolic_eV_per_A2"
        ),
        "Sympy_T_alloy_free_energy_per_Area_eV": (
            "surface_alloying_free_energy_symbolic_eV_per_A2"
        ),
        "Sympy_muO_form_per_atom_eV": "formation_free_energy_per_atom_eV",
        "Sympy_T_form_per_atom_eV": "formation_free_energy_per_atom_eV",
        "G_alloy_500K_per_modi_eV": (
            "cluster_alloying_free_energy_500K_eV_per_modifier"
        ),
        "G_alloy_0K_per_modi_eV": (
            "surface_alloying_free_energy_T0_eV_per_modifier"
        ),
        "adsorbate_ref_name": "adsorbate_reference_name",
        "G_phase_500K_per_Area_eV": "__phase_selection_free_energy_eV_per_A2",
        "phase_modifier_delta": "__phase_modifier_delta",
        "phase_211_geometry_status": "__phase_211_geometry_status",
        "Sympy_T_free_energy_eV": "Free_G",
    }
    replaced_payload = _replace_tokens(payload, replacements)
    # The same canonical per-modifier name is used in separate surface/cluster
    # branches. Restore it by branch context rather than guessing globally.
    for edge in replaced_payload.get("edges", []):
        edge_id = str(edge.get("id", "")).lower()
        reference_name = (
            "cluster_reference_name" if "cluster" in edge_id else "surface_reference_name"
        )
        legacy = (
            "cluster_alloying_free_energy_eV_per_modifier"
            if "cluster" in edge_id
            else "surface_alloying_free_energy_symbolic_eV_per_modifier"
        )
        restored = _replace_tokens(
            edge,
            {
                "alloy_ref_name": reference_name,
                "Sympy_muO_alloy_free_energy_per_modi_eV": legacy,
                "Sympy_T_alloy_free_energy_per_modi_eV": legacy,
            },
        )
        edge.clear()
        edge.update(restored)
    for node in replaced_payload.get("nodes", []):
        node_id = str(node.get("id", "")).lower()
        reference_name = (
            "cluster_reference_name" if "cluster" in node_id else "surface_reference_name"
        )
        legacy = (
            "cluster_alloying_free_energy_eV_per_modifier"
            if "cluster" in node_id
            else "surface_alloying_free_energy_symbolic_eV_per_modifier"
        )
        restored = _replace_tokens(
            node,
            {
                "alloy_ref_name": reference_name,
                "Sympy_muO_alloy_free_energy_per_modi_eV": legacy,
                "Sympy_T_alloy_free_energy_per_modi_eV": legacy,
            },
        )
        node.clear()
        node.update(restored)
    replaced_payload = _replace_tokens(
        replaced_payload, {"alloy_ref_name": "surface_reference_name"}
    )
    payload.clear()
    payload.update(replaced_payload)
