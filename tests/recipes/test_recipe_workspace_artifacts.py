from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest
from onepiece_studio.desktop_project import (
    DesktopProject,
    SourceDescriptor,
    load_desktop_project,
    load_project_frames,
    save_desktop_project,
)

from onepiece.nodes import (
    GraphEdge,
    GraphNode,
    NodeGraph,
    builtin_node_registry,
    execute_graph,
)


@pytest.mark.parametrize(
    ("name", "graph", "frame", "result_node", "result_column", "expected"),
    (
        (
            "adsorption_energy",
            NodeGraph(
                nodes=(
                    GraphNode("source", "source.dataframe", {"dataset_id": "adsorption-demo"}),
                    GraphNode(
                        "reservoirs",
                        "source.reservoirs",
                        {
                            "values": {"CO": -14.0},
                            "energy_basis": "electronic_E",
                            "unit": "eV",
                        },
                        x=100,
                        y=260,
                    ),
                    GraphNode(
                        "adsorption",
                        "energy.adsorption",
                        {
                            "energy_column": "E_adsorbed",
                            "surface_reference_column": "E_clean",
                            "stoichiometry": {"CO": "n_CO"},
                            "output_column": "adsorption_energy",
                            "energy_basis": "electronic_E",
                            "missing_reservoir_policy": "mark",
                        },
                        x=420,
                        y=120,
                    ),
                ),
                edges=(
                    GraphEdge("source", "table", "adsorption", "calculations"),
                    GraphEdge("reservoirs", "reservoirs", "adsorption", "reservoirs"),
                ),
            ),
            pd.DataFrame(
                {
                    "Name": ["clean", "CO-1", "CO-2", "missing-reservoir"],
                    "E_adsorbed": [-100.0, -115.2, -129.0, -108.0],
                    "E_clean": [-100.0, -100.0, -100.0, -100.0],
                    "n_CO": [0, 1, 2, 1],
                }
            ),
            "adsorption",
            "adsorption_energy",
            (0.0, -1.2, -1.0, 6.0),
        ),
        (
            "alloy_formation",
            NodeGraph(
                nodes=(
                    GraphNode("source", "source.dataframe", {"dataset_id": "alloy-demo"}),
                    GraphNode(
                        "reservoirs",
                        "source.reservoirs",
                        {
                            "values": {"Cu": -6.0, "Ga": -4.0},
                            "energy_basis": "electronic_E",
                            "unit": "eV",
                        },
                        x=100,
                        y=260,
                    ),
                    GraphNode(
                        "alloy",
                        "energy.alloy_formation",
                        {
                            "energy_column": "E_alloy",
                            "count_columns": {"Cu": "n_Cu", "Ga": "n_Ga"},
                            "normalization": "per_atom",
                            "modifier_species": "Ga",
                            "output_column": "alloy_formation_energy",
                            "energy_basis": "electronic_E",
                            "missing_reservoir_policy": "mark",
                        },
                        x=420,
                        y=120,
                    ),
                ),
                edges=(
                    GraphEdge("source", "table", "alloy", "calculations"),
                    GraphEdge("reservoirs", "reservoirs", "alloy", "reservoirs"),
                ),
            ),
            pd.DataFrame(
                {
                    "Name": ["Cu", "Cu3Ga", "CuGa", "CuGa3", "Ga"],
                    "E_alloy": [-6.0, -23.0, -13.0, -19.0, -4.0],
                    "n_Cu": [1, 3, 1, 1, 0],
                    "n_Ga": [0, 1, 1, 3, 1],
                }
            ),
            "alloy",
            "alloy_formation_energy",
            (0.0, -0.25, -1.5, -0.25, 0.0),
        ),
        (
            "reaction_energy",
            NodeGraph(
                nodes=(
                    GraphNode("source", "source.dataframe", {"dataset_id": "reaction-demo"}),
                    GraphNode(
                        "reaction",
                        "energy.reaction",
                        {
                            "terms": {"E_product": 1.0, "E_reactant": -1.0},
                            "constant": 0.0,
                            "output_column": "reaction_energy",
                            "energy_basis": "electronic_E",
                            "reference_scheme": "same_surface_cell",
                        },
                        x=360,
                        y=100,
                    ),
                ),
                edges=(GraphEdge("source", "table", "reaction", "table"),),
            ),
            pd.DataFrame(
                {
                    "Name": ["facet-100", "facet-111", "facet-211", "incomplete"],
                    "E_reactant": [-10.0, -9.0, -12.0, float("nan")],
                    "E_product": [-11.5, -8.5, -12.25, -8.0],
                }
            ),
            "reaction",
            "reaction_energy",
            (-1.5, 0.5, -0.25, float("nan")),
        ),
        (
            "free_energy_correction",
            NodeGraph(
                nodes=(
                    GraphNode("source", "source.dataframe", {"dataset_id": "thermo-demo"}),
                    GraphNode(
                        "gibbs",
                        "thermo.gibbs",
                        {
                            "energy_column": "E",
                            "thermo_model": "adsorbate",
                            "temperature": 500.0,
                            "output_column": "G_500K",
                        },
                        x=360,
                        y=100,
                    ),
                ),
                edges=(GraphEdge("source", "table", "gibbs", "table"),),
            ),
            pd.DataFrame(
                {
                    "Name": ["ads-100", "ads-111", "ads-211", "missing-vibration-entropy"],
                    "E": [-10.0, -11.0, -12.0, -13.0],
                    "E_ZPE": [0.2, 0.1, 0.3, 0.2],
                    "Cv_trans": [0.1, 0.1, 0.1, 0.1],
                    "Cv_rot": [0.05, 0.05, 0.05, 0.05],
                    "Cv_vib": [0.03, 0.03, 0.03, 0.03],
                    "S_trans": [0.001, 0.001, 0.001, 0.001],
                    "S_rot": [0.0005, 0.0005, 0.0005, 0.0005],
                    "S_vib": [0.0002, 0.0002, 0.0002, float("nan")],
                }
            ),
            "gibbs",
            "G_500K",
            (-9.87, -10.97, -11.77, float("nan")),
        ),
        (
            "surface_alloy_formation",
            NodeGraph(
                nodes=(
                    GraphNode("source", "source.dataframe", {"dataset_id": "surface-demo"}),
                    GraphNode(
                        "reservoirs",
                        "source.reservoirs",
                        {
                            "values": {"Cu": -6.0, "Ga": -4.0},
                            "energy_basis": "electronic_E",
                            "unit": "eV",
                        },
                        x=100,
                        y=260,
                    ),
                    GraphNode(
                        "surface_alloy",
                        "energy.surface_alloy",
                        {
                            "energy_column": "E_alloy",
                            "name_column": "Name",
                            "reference_name_column": "surface_reference_name",
                            "count_columns": {"Cu": "Cu", "Ga": "Ga"},
                            "output_column": "surface_alloy_formation_energy",
                            "energy_basis": "electronic_E",
                            "missing_reservoir_policy": "mark",
                        },
                        x=420,
                        y=120,
                    ),
                ),
                edges=(
                    GraphEdge("source", "table", "surface_alloy", "calculations"),
                    GraphEdge("reservoirs", "reservoirs", "surface_alloy", "reservoirs"),
                ),
            ),
            pd.DataFrame(
                {
                    "Name": ["clean", "Ga-1", "Ga-2", "Ga-3"],
                    "surface_reference_name": ["clean"] * 4,
                    "E_alloy": [-100.0, -102.0, -105.0, -107.0],
                    "Cu": [16, 15, 14, 13],
                    "Ga": [0, 1, 2, 3],
                }
            ),
            "surface_alloy",
            "surface_alloy_formation_energy",
            (0.0, -4.0, -9.0, -13.0),
        ),
    ),
)
def test_recipe_workspace_is_saved_reopened_and_executable(
    tmp_path: Path,
    name: str,
    graph: NodeGraph,
    frame: pd.DataFrame,
    result_node: str,
    result_column: str,
    expected: tuple[float, ...],
) -> None:
    temporary_project = tmp_path / f"{name}.onepiece.json"
    _save_and_verify_workspace(
        temporary_project,
        graph=graph,
        frame=frame,
        result_node=result_node,
        result_column=result_column,
        expected=expected,
    )

    durable_root = os.environ.get("ONEPIECE_RECIPE_WORKSPACE_DIR", "").strip()
    if durable_root:
        durable_project = Path(durable_root).expanduser().resolve() / temporary_project.name
        durable_project.parent.mkdir(parents=True, exist_ok=True)
        _save_and_verify_workspace(
            durable_project,
            graph=graph,
            frame=frame,
            result_node=result_node,
            result_column=result_column,
            expected=expected,
        )


def _save_and_verify_workspace(
    project_path: Path,
    *,
    graph: NodeGraph,
    frame: pd.DataFrame,
    result_node: str,
    result_column: str,
    expected: tuple[float, ...],
) -> None:
    source = SourceDescriptor(
        node_id="source",
        path="embedded-test-data",
        dataset_id=str(graph.node_map()["source"].parameters["dataset_id"]),
    )
    save_desktop_project(
        DesktopProject(graph=graph, sources=(source,)),
        project_path,
        source_frames={"source": frame},
    )

    restored_project = load_desktop_project(project_path)
    restored_frames = load_project_frames(restored_project, project_path=project_path)
    execution = execute_graph(
        restored_project.graph,
        builtin_node_registry(),
        source_frames=restored_frames,
    )

    assert project_path.is_file()
    assert project_path.with_name(
        project_path.name.replace(".onepiece.json", ".onepiece.h5")
    ).is_file()
    actual = execution.output(result_node, "table")[result_column].to_numpy(dtype=float)
    assert len(actual) == len(frame) > 1
    assert actual == pytest.approx(expected, nan_ok=True)
    status_column = f"{result_column}_status"
    result = execution.output(result_node, "table")
    if status_column in result:
        assert len(result[status_column]) == len(frame)
    if result_column == "G_500K":
        assert result[status_column].tolist() == [
            "ok",
            "ok",
            "ok",
            "missing_thermochemistry",
        ]
