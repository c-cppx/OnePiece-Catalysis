from __future__ import annotations

import pandas as pd
import pytest
from ase import Atoms

from onepiece.nodes import (
    ADSORPTION_ENERGY_EXAMPLE,
    SURFACE_REFERENCE_EXAMPLE,
    GraphEdge,
    GraphNode,
    NodeGraph,
    builtin_node_registry,
    execute_graph,
    python_code_sha256,
    recipe_catalog,
    validate_graph,
)
from onepiece.row_identity import (
    ROW_IDENTITY_STATUS_COLUMN,
    ROW_UID_COLUMN,
    add_stable_row_identity,
)


def test_row_identity_is_stable_across_reordering_for_distinguishable_rows() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["same", "same"],
            "Path": ["/calc/a", "/calc/b"],
            "E": [1.0, 2.0],
        }
    )
    identified, report = add_stable_row_identity(frame, dataset_id="demo")
    reordered, _ = add_stable_row_identity(frame.iloc[::-1], dataset_id="demo")

    assert report.ambiguous_count == 0
    assert (
        identified.set_index("Path")[ROW_UID_COLUMN].to_dict()
        == reordered.set_index("Path")[ROW_UID_COLUMN].to_dict()
    )


def test_row_identity_marks_indistinguishable_duplicates_ambiguous() -> None:
    frame = pd.DataFrame({"Name": ["same", "same"], "Path": ["/calc/a", "/calc/a"]})

    identified, report = add_stable_row_identity(frame, dataset_id="demo")

    assert report.ambiguous_count == 2
    assert identified[ROW_UID_COLUMN].is_unique
    assert identified[ROW_IDENTITY_STATUS_COLUMN].eq("ambiguous_duplicate").all()


def test_graph_round_trip_and_topological_order() -> None:
    graph = _basic_graph()

    restored = NodeGraph.from_dict(graph.to_dict())

    assert restored == graph
    assert restored.topological_order() == ("source", "filter", "columns", "formula")


def test_graph_rejects_cycle() -> None:
    graph = NodeGraph(
        nodes=(
            GraphNode("a", "table.select_columns", {"columns": ["E"]}),
            GraphNode("b", "table.select_columns", {"columns": ["E"]}),
        ),
        edges=(
            GraphEdge("a", "table", "b", "table"),
            GraphEdge("b", "table", "a", "table"),
        ),
    )

    with pytest.raises(ValueError, match="acyclic"):
        graph.topological_order()


def test_graph_rejects_unknown_node_kind_and_missing_input() -> None:
    registry = builtin_node_registry()
    with pytest.raises(ValueError, match="Unknown node kind"):
        validate_graph(NodeGraph(nodes=(GraphNode("x", "missing.kind"),)), registry)
    with pytest.raises(ValueError, match="Required input"):
        validate_graph(
            NodeGraph(nodes=(GraphNode("x", "table.select_columns", {"columns": ["E"]}),)),
            registry,
        )


def test_execute_basic_graph_with_named_filter_outputs() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["a", "b", "c"],
            "Path": ["/calc/a", "/calc/b", "/calc/c"],
            "E": [1.0, 3.0, 5.0],
            "group": ["keep", "drop", "keep"],
        }
    )

    result = execute_graph(
        _basic_graph(),
        builtin_node_registry(),
        source_frames={"source": frame},
    )

    rejected = result.output("filter", "rejected")
    final = result.output("formula", "table")
    assert rejected["Name"].tolist() == ["b"]
    assert final["Name"].tolist() == ["a", "c"]
    assert final["double_E"].tolist() == [2.0, 10.0]
    assert ROW_UID_COLUMN in final
    assert result.node_results["filter"].operation_metadata["rejected_row_count"] == 1


def test_recipe_catalog_uses_semantic_roles_instead_of_fixed_columns() -> None:
    catalog = {entry.kind: entry for entry in recipe_catalog()}

    assert catalog["energy.alloy_formation"].stage == "prototype"
    adsorption_fields = catalog["energy.adsorption"].inputs[0].fields
    assert {field.name for field in adsorption_fields} >= {
        "energy",
        "structure",
        "surface_reference_energy",
        "adsorbate_stoichiometry",
    }
    assert all(not field.name.startswith("folder_") for field in adsorption_fields)
    charge_fields = catalog["descriptor.atomic_charge"].inputs[0].fields
    assert next(
        field for field in charge_fields if field.name == "charge_data"
    ).allowed_sources == (
        "column",
        "file_relative_to_calculation",
    )


def test_prototype_2_nodes_use_user_selected_columns() -> None:
    frame = pd.DataFrame(
        {
            "my_total": [-8.0, -10.0],
            "how_many_a": [1, 2],
            "how_many_b": [1, 1],
            "object_from_parser": [Atoms("CuGa"), Atoms("Cu2Ga")],
        }
    )
    graph = NodeGraph(
        nodes=(
            GraphNode("source", "source.dataframe", {"dataset_id": "arbitrary"}),
            GraphNode(
                "ase",
                "descriptor.ase_basic",
                {"structure_column": "object_from_parser"},
            ),
            GraphNode(
                "formation",
                "energy.formation",
                {
                    "energy_column": "my_total",
                    "count_columns": {"A": "how_many_a", "B": "how_many_b"},
                    "reference_energies": {"A": -3.0, "B": -2.0},
                    "normalization": "total",
                    "output_column": "chosen_result_name",
                },
            ),
        ),
        edges=(
            GraphEdge("source", "table", "ase", "table"),
            GraphEdge("ase", "table", "formation", "table"),
        ),
    )

    result = execute_graph(graph, builtin_node_registry(), source_frames={"source": frame})
    output = result.output("formation", "table")

    assert output["ase_formula"].tolist() == ["CuGa", "Cu2Ga"]
    assert output["chosen_result_name"].tolist() == [-3.0, -2.0]
    assert result.node_results["formation"].operation_metadata["used_columns"] == [
        "my_total",
        "how_many_a",
        "how_many_b",
    ]


def test_rename_and_linear_energy_nodes_reject_no_column_conventions() -> None:
    frame = pd.DataFrame({"strange-a": [10.0], "strange-b": [4.0]})
    graph = NodeGraph(
        nodes=(
            GraphNode("source", "source.dataframe", {"dataset_id": "arbitrary"}),
            GraphNode("rename", "table.rename_columns", {"renames": {"strange-a": "alpha"}}),
            GraphNode(
                "energy",
                "energy.linear_combination",
                {
                    "terms": {"alpha": 1.0, "strange-b": -2.0},
                    "constant": 0.5,
                    "output_column": "delta",
                },
            ),
        ),
        edges=(
            GraphEdge("source", "table", "rename", "table"),
            GraphEdge("rename", "table", "energy", "table"),
        ),
    )

    output = execute_graph(graph, builtin_node_registry(), source_frames={"source": frame}).output(
        "energy", "table"
    )

    assert "strange-a" not in output
    assert output.loc[0, "delta"] == 2.5


def _basic_graph() -> NodeGraph:
    return NodeGraph(
        nodes=(
            GraphNode("source", "source.dataframe", {"dataset_id": "demo"}),
            GraphNode(
                "filter",
                "table.filter_split",
                {"column": "group", "operator": "equals", "value": "keep"},
            ),
            GraphNode("columns", "table.select_columns", {"columns": ["Name", "E"]}),
            GraphNode(
                "formula",
                "table.formula",
                {"expression": "E * 2", "new_column": "double_E"},
            ),
        ),
        edges=(
            GraphEdge("source", "table", "filter", "table"),
            GraphEdge("filter", "selected", "columns", "table"),
            GraphEdge("columns", "table", "formula", "table"),
        ),
    )


def test_python_nodes_extract_surface_reference_and_calculate_adsorption_energy() -> None:
    surface_hash = python_code_sha256(SURFACE_REFERENCE_EXAMPLE)
    adsorption_hash = python_code_sha256(ADSORPTION_ENERGY_EXAMPLE)
    graph = NodeGraph(
        nodes=(
            GraphNode("source", "source.dataframe", {"dataset_id": "adsorption-demo"}),
            GraphNode(
                "surface_ref",
                "table.python_transform",
                {
                    "code": SURFACE_REFERENCE_EXAMPLE,
                    "label": "Extract surface reference",
                    "execution_policy": "manual_trusted",
                    "approved_code_sha256": surface_hash,
                },
            ),
            GraphNode(
                "adsorption",
                "table.python_transform",
                {
                    "code": ADSORPTION_ENERGY_EXAMPLE,
                    "label": "Adsorption energy",
                    "execution_policy": "manual_trusted",
                    "approved_code_sha256": adsorption_hash,
                },
            ),
        ),
        edges=(
            GraphEdge("source", "table", "surface_ref", "table"),
            GraphEdge("surface_ref", "table", "adsorption", "table"),
        ),
    )
    frame = pd.DataFrame(
        {
            "Name": ["Cu-211-CO", "Ni-111-CO"],
            "adsorbed_energy": [-115.2, -120.5],
            "surface_energy": [-100.0, -105.0],
            "gas_reference_energy": [-14.0, -14.0],
        }
    )

    execution = execute_graph(
        graph, builtin_node_registry(), source_frames={"source": frame}
    )
    result = execution.output("adsorption", "table")

    assert result["surface_ref"].tolist() == ["Cu-211", "Ni-111"]
    assert result["adsorption_energy"].tolist() == pytest.approx([-1.2, -1.5])
    metadata = execution.node_results["adsorption"].operation_metadata
    assert metadata["added_columns"] == ["adsorption_energy"]
    assert metadata["row_identity_preserved"] is True


def test_classify_enrich_node_uses_script_supplied_workflow_config() -> None:
    frame = pd.DataFrame(
        {
            "Name": [
                "custom-CuGa-slab-Xspecies",
                "custom-CuGa-clean",
                "custom-CuGa-bulk",
                "custom-gas",
            ],
            "Path": [
                "/project/CuGa/slabs/111/Xspecies/run",
                "/project/CuGa/slabs/211_hk/clean/run",
                "/project/CuGa/bulk/run",
                "/project/gasphases/H2/run",
            ],
            "relative_path": [
                "CuGa/slabs/111/Xspecies/run",
                "CuGa/slabs/211_hk/clean/run",
                "CuGa/bulk/run",
                "gasphases/H2/run",
            ],
            "structure": [Atoms("Cu2Ga"), Atoms("Cu3Ga"), Atoms("CuGa"), Atoms("H2")],
        }
    )
    graph = NodeGraph(
        nodes=(
            GraphNode("source", "source.dataframe", {"dataset_id": "configured"}),
            GraphNode(
                "classify",
                "workflow.classify_enrich",
                {
                    "workflow_config": {
                        "adsorbate_tokens": ["Xspecies"],
                        "systems": ["CuGa"],
                    }
                },
            ),
        ),
        edges=(GraphEdge("source", "table", "classify", "table"),),
    )

    execution = execute_graph(
        graph,
        builtin_node_registry(),
        source_frames={"source": frame},
    )
    result = execution.output("classify", "table")
    row = result.iloc[0]

    assert row["adsorbate"] == "Xspecies"
    assert row["record_kind"] == "adsorbed_surface"
    assert row["workflow_facet"] == "111"
    assert row["workflow_system"] == "CuGa"
    assert row["Cu"] == 2
    assert row["Ga"] == 1
    assert result["record_kind"].tolist() == [
        "adsorbed_surface",
        "surface",
        "bulk",
        "gas",
    ]
    assert result["workflow_facet"].tolist() == ["111", "211", "", ""]
    assert execution.node_results["classify"].operation_metadata["workflow_config"] == {
        "adsorbate_tokens": ["Xspecies"],
        "systems": ["CuGa"],
    }


def test_python_node_rejects_execution_without_matching_approval() -> None:
    graph = NodeGraph(
        nodes=(
            GraphNode("source", "source.dataframe", {"dataset_id": "demo"}),
            GraphNode(
                "python",
                "table.python_transform",
                {
                    "code": SURFACE_REFERENCE_EXAMPLE,
                    "label": "Python",
                    "execution_policy": "manual_trusted",
                    "approved_code_sha256": "",
                },
            ),
        ),
        edges=(GraphEdge("source", "table", "python", "table"),),
    )

    with pytest.raises(PermissionError, match="not been approved"):
        execute_graph(
            graph,
            builtin_node_registry(),
            source_frames={"source": pd.DataFrame({"Name": ["Cu-211-CO"]})},
        )
