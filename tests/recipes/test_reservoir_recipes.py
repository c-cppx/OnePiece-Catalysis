from __future__ import annotations

import pandas as pd
import pytest

from onepiece.nodes import (
    GraphEdge,
    GraphNode,
    NodeGraph,
    builtin_node_registry,
    execute_graph,
)


def _execute(
    kind: str,
    frame: pd.DataFrame,
    recipe_parameters: dict,
    reservoirs: dict,
    *,
    reservoir_basis: str = "electronic_E",
):
    graph = NodeGraph(
        nodes=(
            GraphNode("source", "source.dataframe", {"dataset_id": "test"}),
            GraphNode(
                "reservoirs",
                "source.reservoirs",
                {
                    "values": reservoirs,
                    "energy_basis": reservoir_basis,
                    "unit": "eV",
                },
            ),
            GraphNode("recipe", kind, recipe_parameters),
        ),
        edges=(
            GraphEdge("source", "table", "recipe", "calculations"),
            GraphEdge("reservoirs", "reservoirs", "recipe", "reservoirs"),
        ),
    )
    return execute_graph(
        graph, builtin_node_registry(), source_frames={"source": frame}
    )


def test_adsorption_energy_uses_declared_reservoir_node() -> None:
    result = _execute(
        "energy.adsorption",
        pd.DataFrame({"E_state": [-115.2], "E_clean": [-100.0], "n_CO": [1]}),
        {
            "energy_column": "E_state",
            "surface_reference_column": "E_clean",
            "stoichiometry": {"CO": "n_CO"},
            "output_column": "dE_ads",
            "energy_basis": "electronic_E",
            "missing_reservoir_policy": "mark",
        },
        {"CO": -14.0},
    )
    output = result.output("recipe", "table")
    assert output["dE_ads"].iloc[0] == pytest.approx(-1.2)
    assert output["dE_ads_status"].iloc[0] == "ok"
    assert result.node_results["recipe"].operation_metadata["reservoir_species"] == ["CO"]


def test_missing_adsorption_reservoir_marks_only_affected_rows() -> None:
    result = _execute(
        "energy.adsorption",
        pd.DataFrame(
            {"E": [-101.0, -102.0], "E_clean": [-100.0, -100.0], "n_X": [0, 1]}
        ),
        {
            "energy_column": "E",
            "surface_reference_column": "E_clean",
            "stoichiometry": {"X": "n_X"},
            "output_column": "dE",
            "energy_basis": "electronic_E",
            "missing_reservoir_policy": "mark",
        },
        {},
    )
    output = result.output("recipe", "table")
    assert output["dE_status"].tolist() == ["ok", "missing_reservoir"]
    assert output["dE"].iloc[0] == pytest.approx(-1.0)
    assert pd.isna(output["dE"].iloc[1])
    assert output["dE_missing_reservoirs"].tolist() == ["", "X"]
    assert {item.code for item in result.node_results["recipe"].diagnostics} == {
        "missing_reservoir"
    }


def test_alloy_formation_uses_declared_elemental_reservoirs() -> None:
    result = _execute(
        "energy.alloy_formation",
        pd.DataFrame({"total": [-20.0], "n_Cu": [2], "n_Ga": [1]}),
        {
            "energy_column": "total",
            "count_columns": {"Cu": "n_Cu", "Ga": "n_Ga"},
            "normalization": "per_atom",
            "modifier_species": "Ga",
            "output_column": "dE_form",
            "energy_basis": "electronic_E",
            "missing_reservoir_policy": "mark",
        },
        {"Cu": -6.0, "Ga": -4.0},
    )
    output = result.output("recipe", "table")
    assert output["dE_form"].iloc[0] == pytest.approx(-4.0 / 3.0)
    assert output["dE_form_status"].iloc[0] == "ok"


def test_missing_reservoir_can_be_promoted_to_hard_error() -> None:
    with pytest.raises(ValueError, match="missing reservoirs.*Ga"):
        _execute(
            "energy.alloy_formation",
            pd.DataFrame({"total": [-20.0], "n_Cu": [2], "n_Ga": [1]}),
            {
                "energy_column": "total",
                "count_columns": {"Cu": "n_Cu", "Ga": "n_Ga"},
                "normalization": "total",
                "modifier_species": "Ga",
                "output_column": "dE_form",
                "energy_basis": "electronic_E",
                "missing_reservoir_policy": "error",
            },
            {"Cu": -6.0},
        )


def test_incompatible_reservoir_energy_basis_is_not_silently_combined() -> None:
    result = _execute(
        "energy.adsorption",
        pd.DataFrame({"E": [-115.2], "E_surface": [-100.0]}),
        {
            "energy_column": "E",
            "surface_reference_column": "E_surface",
            "stoichiometry": {"CO": 1},
            "output_column": "dE",
            "energy_basis": "electronic_E",
            "missing_reservoir_policy": "mark",
        },
        {"CO": -14.0},
        reservoir_basis="gibbs_G_298K",
    )
    output = result.output("recipe", "table")
    assert pd.isna(output["dE"].iloc[0])
    assert output["dE_status"].iloc[0] == "incompatible_energy_basis"
    assert {item.code for item in result.node_results["recipe"].diagnostics} == {
        "incompatible_reservoir_energy_basis"
    }
