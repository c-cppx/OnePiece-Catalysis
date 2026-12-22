from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import sympy as sp
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import write
from onepiece_studio.desktop_project import (
    DesktopProject,
    LazySnapshotFrames,
    SourceDescriptor,
    _write_snapshot_hdf,
    dataframe_snapshot_fingerprint,
    load_desktop_project,
    load_project_frames,
    load_project_managed_tables,
    load_source_frame,
    node_delta_inventory,
    project_data_path,
    read_node_delta,
    save_desktop_project,
    write_node_delta,
)

from onepiece.nodes import GraphEdge, GraphNode, NodeGraph


def test_node_delta_references_root_columns_and_reconstructs_by_name(tmp_path: Path) -> None:
    root = pd.DataFrame(
        {"Name": ["path-a", "path-b"], "E": [1.0, 2.0], "Path": ["/a", "/b"]}
    )
    derived = root.loc[[1]].copy()
    derived["score"] = [4.5]
    cache = tmp_path / "workflow.node-cache"

    saved = write_node_delta(cache, "derived", derived, root, "node-key")
    payload = json.loads(saved.read_text(encoding="utf-8"))
    rebuilt = read_node_delta(saved, root)

    assert payload["names"] == ["path-b"]
    assert payload["root_columns"] == ["Name", "E", "Path"]
    assert set(payload["materialized_columns"]) == {"score"}
    assert rebuilt.index.tolist() == ["path-b"]
    assert rebuilt.to_dict("records") == [
        {"Name": "path-b", "E": 2.0, "Path": "/b", "score": 4.5}
    ]
    assert node_delta_inventory(cache)["derived"] == (saved, "node-key")


def test_lazy_snapshot_frames_decode_only_the_requested_node(tmp_path: Path) -> None:
    target = tmp_path / "lazy.h5"
    _write_snapshot_hdf(
        target,
        {
            "first": pd.DataFrame({"A": [1, 2]}),
            "second": pd.DataFrame({"B": [3, 4, 5]}),
        },
    )

    frames = LazySnapshotFrames(target, ("first", "second"))

    assert frames.loaded_keys == ()
    assert frames.shape_for("first") == (2, 1)
    assert frames.shape_for("second") == (3, 1)
    assert frames["first"]["A"].tolist() == [1, 2]
    assert frames.loaded_keys == ("first",)


def test_dataframe_snapshot_fingerprint_tracks_starting_dataframe_content() -> None:
    first = pd.DataFrame({"A": [1, 2]}, index=["x", "y"])
    same = first.copy(deep=True)
    changed_value = pd.DataFrame({"A": [1, 3]}, index=["x", "y"])
    changed_index = pd.DataFrame({"A": [1, 2]}, index=["x", "z"])

    assert dataframe_snapshot_fingerprint(first) == dataframe_snapshot_fingerprint(same)
    assert dataframe_snapshot_fingerprint(first) != dataframe_snapshot_fingerprint(changed_value)
    assert dataframe_snapshot_fingerprint(first) != dataframe_snapshot_fingerprint(changed_index)


def test_desktop_project_round_trip(tmp_path: Path) -> None:
    graph = NodeGraph(
        nodes=(
            GraphNode("source", "source.dataframe", {"dataset_id": "demo"}, x=10, y=20),
            GraphNode(
                "filter",
                "table.filter_split",
                {"column": "E", "operator": ">", "value": 0},
                x=250,
                y=20,
            ),
        ),
        edges=(GraphEdge("source", "table", "filter", "table"),),
    )
    project = DesktopProject(
        graph=graph,
        sources=(SourceDescriptor("source", "dataset.csv", dataset_id="demo"),),
    )
    target = tmp_path / "project.onepiece.json"

    frame = pd.DataFrame({"Name": ["a", "b"], "E": [1.0, 2.0]}).set_index("Name")
    saved = save_desktop_project(project, target, source_frames={"source": frame})
    loaded = load_desktop_project(saved)

    assert loaded.graph == project.graph
    assert loaded.sources[0].snapshot_key == "source_0000"
    assert loaded.data_file == "project.onepiece.h5"
    pd.testing.assert_frame_equal(
        load_project_frames(loaded, project_path=saved)["source"], frame
    )
    assert project_data_path(target).is_file()
    assert not target.with_suffix(target.suffix + ".tmp").exists()
    assert not project_data_path(target).with_suffix(".h5.tmp").exists()


def test_project_round_trip_preserves_managed_atomic_multiindex_table(
    tmp_path: Path,
) -> None:
    graph = NodeGraph(nodes=(GraphNode("source", "source.dataframe"),))
    project = DesktopProject(
        graph=graph,
        sources=(SourceDescriptor("source", "data.csv"),),
    )
    calculations = pd.DataFrame({"Name": ["calc"]})
    atoms = pd.DataFrame(
        {
            "row_uid": ["uid", "uid"],
            "atom_index": [0, 1],
            "element": ["H", "H"],
            "atomic_charge_e": [0.1, -0.1],
        }
    ).set_index(["row_uid", "atom_index"], drop=False)
    target = tmp_path / "managed.onepiece.json"

    save_desktop_project(
        project,
        target,
        source_frames={"source": calculations},
        managed_tables={"Atoms": atoms},
        managed_table_kinds={"Atoms": "atoms"},
    )
    loaded_project = load_desktop_project(target)
    restored = load_project_managed_tables(
        loaded_project, project_path=target
    )["Atoms"]

    pd.testing.assert_frame_equal(restored, atoms)
    assert loaded_project.managed_tables[0].kind == "atoms"


def test_project_hdf_safely_round_trips_ase_atoms_and_objects(tmp_path: Path) -> None:
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[5, 5, 5], pbc=True)
    atoms.info["index_keyed_metadata"] = {0: "first", 1: "second"}
    atoms.set_constraint(FixAtoms(indices=[0]))
    frame = pd.DataFrame(
        {
            "atoms": [atoms],
            "metadata": [{"charge": 0, "tags": ["gas", "reference"]}],
            "path": [Path("gas/H2")],
            "E": [-6.7],
        },
        index=pd.Index(["H2"], name="Name"),
    )
    graph = NodeGraph(nodes=(GraphNode("source", "source.dataframe"),))
    project = DesktopProject(graph=graph, sources=(SourceDescriptor("source", "old.csv"),))
    target = tmp_path / "safe.onepiece.json"

    save_desktop_project(project, target, source_frames={"source": frame})
    loaded_project = load_desktop_project(target)
    loaded = load_project_frames(loaded_project, project_path=target)["source"]

    assert loaded.loc["H2", "atoms"].get_chemical_formula() == "H2"
    assert loaded.loc["H2", "atoms"].info["index_keyed_metadata"] == {
        0: "first",
        1: "second",
    }
    assert loaded.loc["H2", "atoms"].constraints[0].get_indices().tolist() == [0]
    assert loaded.loc["H2", "metadata"] == {"charge": 0, "tags": ["gas", "reference"]}
    assert loaded.loc["H2", "path"] == Path("gas/H2")
    assert loaded.loc["H2", "E"] == -6.7
    assert not list(tmp_path.glob("*.pkl"))
    assert not list(tmp_path.glob("*.pickle"))


def test_project_hdf_safely_round_trips_symbolic_temperature_expression(
    tmp_path: Path,
) -> None:
    temperature = sp.Symbol("T", positive=True)
    frame = pd.DataFrame(
        {"G_gas_T": [sp.Float(-13.82) - sp.Float(0.0021) * temperature]},
        index=pd.Index(["CO"], name="Name"),
    )
    graph = NodeGraph(nodes=(GraphNode("source", "source.dataframe"),))
    project = DesktopProject(graph=graph, sources=(SourceDescriptor("source", "old.csv"),))
    target = tmp_path / "symbolic.onepiece.json"

    save_desktop_project(project, target, source_frames={"source": frame})
    restored = load_project_frames(
        load_desktop_project(target), project_path=target
    )["source"].loc["CO", "G_gas_T"]

    assert restored.free_symbols == {temperature}
    assert float(restored.subs(temperature, 500.0)) == pytest.approx(
        float(frame.loc["CO", "G_gas_T"].subs(temperature, 500.0))
    )
    assert not list(tmp_path.glob("*.pkl"))


def test_project_save_rejects_unsupported_objects_without_pickle_fallback(
    tmp_path: Path,
) -> None:
    frame = pd.DataFrame({"unsafe": [object()]})
    graph = NodeGraph(nodes=(GraphNode("source", "source.dataframe"),))
    project = DesktopProject(graph=graph, sources=(SourceDescriptor("source", "old.csv"),))
    target = tmp_path / "unsafe.onepiece.json"

    with pytest.raises(TypeError, match="No pickle fallback is permitted"):
        save_desktop_project(project, target, source_frames={"source": frame})

    assert not target.exists()
    assert not project_data_path(target).exists()


def test_project_open_detects_modified_hdf_snapshot(tmp_path: Path) -> None:
    frame = pd.DataFrame({"E": [1.0]})
    graph = NodeGraph(nodes=(GraphNode("source", "source.dataframe"),))
    project = DesktopProject(graph=graph, sources=(SourceDescriptor("source", "old.csv"),))
    target = tmp_path / "checksum.onepiece.json"
    save_desktop_project(project, target, source_frames={"source": frame})
    data_path = project_data_path(target)
    with data_path.open("ab") as handle:
        handle.write(b"changed")

    with pytest.raises(ValueError, match="checksum mismatch"):
        load_project_frames(load_desktop_project(target), project_path=target)


def test_load_csv_source_relative_to_project(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset.csv"
    pd.DataFrame({"Name": ["a", "b"], "E": [1.0, 2.0]}).to_csv(dataset, index=False)
    project_path = tmp_path / "project.onepiece.json"
    descriptor = SourceDescriptor("source", "dataset.csv", dataset_id="demo")

    loaded = load_source_frame(descriptor, project_path=project_path)

    assert loaded["Name"].tolist() == ["a", "b"]


def test_load_directory_source_uses_lossless_inventory(tmp_path: Path) -> None:
    root = tmp_path / "calculations"
    calculation = root / "anything" / "run"
    notes = root / "misc"
    calculation.mkdir(parents=True)
    notes.mkdir(parents=True)
    write(calculation / "POSCAR", Atoms("H", cell=[5, 5, 5], pbc=True), format="vasp")

    loaded = load_source_frame(SourceDescriptor("source", str(root), dataset_id="folder"))

    assert set(loaded["Path"]) == {
        str(root / "anything"),
        str(root / "anything" / "run"),
        str(root / "misc"),
    }
    assert loaded.loc[loaded["Path"].eq(str(calculation)), "parse_status"].iloc[0] == "parsed"
    assert "relative_path" not in loaded
    assert not [column for column in loaded if column.casefold().endswith("_path")]
