from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from onepiece import inventory_root_to_frame
from onepiece.nodes import GraphEdge, GraphNode, NodeGraph, builtin_node_registry, execute_graph


@pytest.mark.integration
@pytest.mark.scientific
def test_folder_to_ase_to_formation_energy_pipeline(tmp_path: Path) -> None:
    calculations = (
        ("host-reference", "Cu", -3.0),
        ("folder-names-have-no-meaning", "CuGa", -10.0),
        ("nested/alloy-two", "Cu2Ga", -14.0),
        ("nested/alloy-three", "CuGa2", -12.0),
        ("modifier-reference", "Ga", -2.0),
    )
    for relative_path, formula, energy in calculations:
        calculation = tmp_path / "root" / relative_path
        calculation.mkdir(parents=True)
        atoms = Atoms(formula, positions=np.arange(len(Atoms(formula)))[:, None] * [1.5, 0, 0])
        atoms.calc = SinglePointCalculator(
            atoms,
            energy=energy,
            forces=np.zeros((len(atoms), 3)),
        )
        write(calculation / "final.traj", atoms)

    crawled = inventory_root_to_frame(tmp_path / "root")
    graph = NodeGraph(
        nodes=(
            GraphNode("source", "source.dataframe", {"dataset_id": "crawl"}),
            GraphNode("ase", "descriptor.ase_basic", {"structure_column": "struc"}),
            GraphNode(
                "formation",
                "energy.formation",
                {
                    "energy_column": "E",
                    "count_columns": {"Cu": "ase_count_Cu", "Ga": "ase_count_Ga"},
                    "reference_energies": {"Cu": -3.0, "Ga": -2.0},
                    "normalization": "total",
                    "output_column": "formation_from_user_bindings",
                },
            ),
        ),
        edges=(
            GraphEdge("source", "table", "ase", "table"),
            GraphEdge("ase", "table", "formation", "table"),
        ),
    )

    result = execute_graph(
        graph,
        builtin_node_registry(),
        source_frames={"source": crawled},
    ).output("formation", "table")

    parsed = result.loc[result["parse_status"].eq("parsed")].sort_values("relative_path")
    assert len(parsed) == len(calculations)
    assert set(parsed["relative_path"]) == {item[0] for item in calculations}
    assert parsed.set_index("relative_path").loc[
        "folder-names-have-no-meaning", "formation_from_user_bindings"
    ] == pytest.approx(-5.0)
    assert parsed.set_index("relative_path")["formation_from_user_bindings"].to_dict() == pytest.approx(
        {
            "folder-names-have-no-meaning": -5.0,
            "host-reference": 0.0,
            "modifier-reference": 0.0,
            "nested/alloy-three": -5.0,
            "nested/alloy-two": -6.0,
        }
    )
