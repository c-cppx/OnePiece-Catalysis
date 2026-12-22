from __future__ import annotations

import pandas as pd
import pytest
import sympy as sp

from onepiece.nodes import (
    GraphEdge,
    GraphNode,
    NodeGraph,
    builtin_node_registry,
    execute_graph,
    recipe_catalog,
)


def test_reaction_energy_uses_declared_state_coefficients_and_metadata() -> None:
    frame = pd.DataFrame(
        {
            "E_reactant": [-10.0, -8.0],
            "E_product": [-11.5, -7.0],
        }
    )
    graph = NodeGraph(
        nodes=(
            GraphNode("source", "source.dataframe", {"dataset_id": "reaction"}),
            GraphNode(
                "reaction",
                "energy.reaction",
                {
                    "terms": {"E_product": 1.0, "E_reactant": -1.0},
                    "constant": 0.1,
                    "output_column": "delta_E",
                    "energy_basis": "electronic_E",
                    "reference_scheme": "same_surface_cell",
                },
            ),
        ),
        edges=(GraphEdge("source", "table", "reaction", "table"),),
    )

    execution = execute_graph(
        graph, builtin_node_registry(), source_frames={"source": frame}
    )
    output = execution.output("reaction", "table")
    metadata = execution.node_results["reaction"].operation_metadata

    assert output["delta_E"].tolist() == pytest.approx([-1.4, 1.1])
    assert output["delta_E_status"].eq("ok").all()
    assert metadata["energy_basis"] == "electronic_E"
    assert metadata["reference_scheme"] == "same_surface_cell"


def test_gibbs_recipe_materializes_symbolic_gas_and_adsorbate_alternatives() -> None:
    frame = pd.DataFrame(
        {
            "E": [-10.0],
            "E_ZPE": [0.2],
            "Cv_trans": [0.1],
            "Cv_rot": [0.05],
            "Cv_vib": [0.03],
            "S_trans": [0.001],
            "S_rot": [0.0005],
            "S_vib": [0.0002],
        }
    )
    graph = _single_table_recipe_graph(
        "thermo.gibbs",
        {
            "energy_column": "E",
            "thermo_model": "gas",
            "temperature": "",
            "output_column": "G_selected",
        },
    )
    execution = execute_graph(
        graph, builtin_node_registry(), source_frames={"source": frame}
    )
    output = execution.output("recipe", "table")

    assert {"G_gas_T", "G_adsorbate_T", "G_selected"}.issubset(output.columns)
    assert sp.Symbol("T", positive=True) in output.loc[0, "G_selected"].free_symbols
    assert output.loc[0, "G_selected"] == output.loc[0, "G_gas_T"]
    assert output.loc[0, "G_selected_status"] == "ok"


def test_gibbs_recipe_can_substitute_temperature_and_marks_missing_terms() -> None:
    frame = pd.DataFrame(
        {
            "E": [-10.0, -8.0],
            "E_ZPE": [0.2, 0.1],
            "Cv_vib": [0.03, None],
            "S_vib": [0.0002, 0.0001],
        }
    )
    graph = _single_table_recipe_graph(
        "thermo.gibbs",
        {
            "energy_column": "E",
            "thermo_model": "adsorbate",
            "temperature": 500.0,
            "output_column": "G_500K",
        },
    )
    execution = execute_graph(
        graph, builtin_node_registry(), source_frames={"source": frame}
    )
    output = execution.output("recipe", "table")

    assert output.loc[0, "G_500K"] == pytest.approx(-9.87)
    assert output.loc[0, "G_500K_status"] == "ok"
    assert pd.isna(output.loc[1, "G_500K"])
    assert output.loc[1, "G_500K_status"] == "missing_thermochemistry"
    assert execution.node_results["recipe"].diagnostics[0].code == "missing_thermochemistry"


def test_surface_alloy_formation_uses_signed_exchanges_and_declared_reservoirs() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["alloy", "clean"],
            "surface_reference_name": ["clean", "clean"],
            "E_alloy": [-102.0, -100.0],
            "Cu": [15, 16],
            "Ni": [0, 0],
            "Zn": [0, 0],
            "Ga": [1, 0],
        }
    )
    graph = _surface_alloy_graph(
        {
            "energy_column": "E_alloy",
            "name_column": "Name",
            "reference_name_column": "surface_reference_name",
            "count_columns": {name: name for name in ("Cu", "Ni", "Zn", "Ga")},
            "output_column": "surface_dE",
            "energy_basis": "electronic_E",
            "missing_reservoir_policy": "mark",
        },
        {"Ga": -4.0, "Cu": -6.0},
        frame,
    )
    output = graph.output("recipe", "table")

    assert output.loc[0, "surface_dE"] == pytest.approx(-4.0)
    added = set(output.columns) - set(frame.columns)
    assert added == {
        "__onepiece_row_uid__",
        "__onepiece_row_identity_status__",
        "surface_dE",
    }


def test_surface_alloy_missing_reservoir_is_visible_not_silently_zero() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["alloy", "clean"],
            "surface_reference_name": ["clean", "clean"],
            "E_alloy": [-102.0, -100.0],
            "Cu": [15, 16],
            "Ni": [0, 0],
            "Zn": [0, 0],
            "Ga": [1, 0],
        }
    )
    execution = _surface_alloy_graph(
        {
            "energy_column": "E_alloy",
            "name_column": "Name",
            "reference_name_column": "surface_reference_name",
            "count_columns": {name: name for name in ("Cu", "Ni", "Zn", "Ga")},
            "output_column": "surface_dE_A2",
            "energy_basis": "electronic_E",
            "missing_reservoir_policy": "mark",
        },
        {"Cu": -6.0},
        frame,
    )
    output = execution.output("recipe", "table")

    assert pd.isna(output.loc[0, "surface_dE_A2"])
    assert output.loc[1, "surface_dE_A2"] == pytest.approx(0.0)
    added = set(output.columns) - set(frame.columns)
    assert added == {
        "__onepiece_row_uid__",
        "__onepiece_row_identity_status__",
        "surface_dE_A2",
    }


def test_new_recipe_catalog_entries_are_executable_prototypes() -> None:
    catalog = {entry.kind: entry for entry in recipe_catalog()}
    registry = builtin_node_registry().as_mapping()
    for kind in ("energy.reaction", "thermo.gibbs", "energy.surface_alloy"):
        assert catalog[kind].stage == "prototype"
        assert kind in registry


def _single_table_recipe_graph(kind: str, parameters: dict) -> NodeGraph:
    return NodeGraph(
        nodes=(
            GraphNode("source", "source.dataframe", {"dataset_id": "test"}),
            GraphNode("recipe", kind, parameters),
        ),
        edges=(GraphEdge("source", "table", "recipe", "table"),),
    )


def _surface_alloy_graph(parameters: dict, reservoirs: dict, frame: pd.DataFrame):
    graph = NodeGraph(
        nodes=(
            GraphNode("source", "source.dataframe", {"dataset_id": "surface"}),
            GraphNode(
                "reservoirs",
                "source.reservoirs",
                {"values": reservoirs, "energy_basis": "electronic_E", "unit": "eV"},
            ),
            GraphNode("recipe", "energy.surface_alloy", parameters),
        ),
        edges=(
            GraphEdge("source", "table", "recipe", "calculations"),
            GraphEdge("reservoirs", "reservoirs", "recipe", "reservoirs"),
        ),
    )
    return execute_graph(
        graph, builtin_node_registry(), source_frames={"source": frame}
    )
