from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from ase import Atoms

from onepiece.dftdataframe_import import InputParameters
from onepiece.node_export import (
    ImpureCalculationRowsError,
    export_node_calculation_bundle,
    export_node_structure_images,
)


def _calculation(path: Path) -> None:
    path.mkdir(parents=True)
    (path / "INCAR").write_text(
        "ENCUT = 500\nGGA = BF\nLUSE_VDW = .TRUE.\nZAB_VDW = -1.8867\n",
        encoding="utf-8",
    )
    (path / "KPOINTS").write_text(
        "mesh\n0\nGamma\n4 5 1\n0 0 0\n", encoding="utf-8"
    )
    (path / "OUTCAR").write_text(
        "  1 f  = 3.000 THz 18.0 2PiTHz 100.0 cm-1 12.0 meV\n"
        "  2 f/i= 1.500 THz 9.0 2PiTHz 50.0 cm-1 6.0 meV\n",
        encoding="utf-8",
    )
    (path / "vib.xyz").write_text(
        "2\nMode #0, f = 50.0i cm^-1.\nGa 0 0 0 0 0 0\nNi 1 1 1 0 0 0\n"
        "2\nMode #1, f = 100.0 cm^-1.\nGa 0 0 0 0 0 0\nNi 1 1 1 0 0 0\n",
        encoding="utf-8",
    )


def test_input_parameters_reads_incar_from_path(tmp_path: Path) -> None:
    calculation = tmp_path / "calc"
    _calculation(calculation)

    parameters = InputParameters(pd.Series({"Path": str(calculation)}))

    assert parameters["ENCUT"] == 500.0
    assert parameters["GGA"] == "BF"
    assert parameters["ZAB_VDW"] == -1.8867


def test_node_bundle_exports_metadata_and_name_contcars(tmp_path: Path) -> None:
    calculation = tmp_path / "calc"
    _calculation(calculation)
    atoms = Atoms(
        "GaNi",
        positions=[(0.0, 0.0, 0.0), (1.8, 1.8, 1.8)],
        cell=[4.0, 4.0, 4.0],
        pbc=True,
    )
    frame = pd.DataFrame(
        {
            "Name": ["NiGa-test", "NiGa-test"],
            "Path": [str(calculation), str(calculation)],
            "E": [-10.0, -9.9],
            "struc": [atoms, atoms.copy()],
        }
    )

    result = export_node_calculation_bundle(frame, tmp_path / "export", node_id="node")
    exported = pd.read_csv(tmp_path / "export" / "node_export.csv", sep="\t")
    manifest = json.loads((tmp_path / "export" / "manifest.json").read_text())

    assert result.row_count == 2
    assert result.contcar_count == 2
    assert exported.columns.tolist() == [
        "Name",
        "E",
        "BEEF_vdW_value",
        "k_points",
        "cutoff_energy_eV",
        "vibrational_frequencies_cm1_raw",
        "CONTCAR",
    ]
    assert exported["cutoff_energy_eV"].tolist() == [500.0, 500.0]
    assert exported["E"].tolist() == [-10.0, -9.9]
    assert exported["BEEF_vdW_value"].tolist() == [-1.8867, -1.8867]
    assert exported["k_points"].tolist() == ["[4, 5, 1]"] * 2
    assert exported["vibrational_frequencies_cm1_raw"].tolist() == [
        '["50i", 100.0]'
    ] * 2
    assert (tmp_path / "export" / "structures" / "NiGa-test_CONTCAR").is_file()
    assert (tmp_path / "export" / "structures" / "NiGa-test__2_CONTCAR").is_file()
    assert manifest["input_reader"] == "onepiece.dftdataframe_import.InputParameters"


def test_empty_node_bundle_keeps_an_inspectable_table_schema(tmp_path: Path) -> None:
    frame = pd.DataFrame(columns=["Name", "Path", "struc"])

    export_node_calculation_bundle(frame, tmp_path / "empty", node_id="empty")
    exported = pd.read_csv(tmp_path / "empty" / "node_export.csv", sep="\t")

    assert exported.empty
    assert exported.columns.tolist() == [
        "Name",
        "E",
        "BEEF_vdW_value",
        "k_points",
        "cutoff_energy_eV",
        "CONTCAR",
    ]


def test_node_bundle_omits_frequency_column_without_vib_xyz(tmp_path: Path) -> None:
    calculation = tmp_path / "calc"
    calculation.mkdir()
    (calculation / "INCAR").write_text("ENCUT = 450\nZAB_VDW = -1.8867\n")
    atoms = Atoms("Cu", positions=[(0.0, 0.0, 0.0)], cell=[4.0, 4.0, 4.0], pbc=True)
    frame = pd.DataFrame(
        {"Name": ["Cu-test"], "Path": [str(calculation)], "struc": [atoms]}
    )

    export_node_calculation_bundle(frame, tmp_path / "export", node_id="node")
    exported = pd.read_csv(tmp_path / "export" / "node_export.csv", sep="\t")

    assert "vibrational_frequencies_cm1_raw" not in exported.columns


def test_node_bundle_lock_excludes_energy_not_present_in_root(tmp_path: Path) -> None:
    calculation = tmp_path / "calc"
    _calculation(calculation)
    atoms = Atoms("Cu", positions=[(0.0, 0.0, 0.0)], cell=[4.0, 4.0, 4.0], pbc=True)
    authority = pd.DataFrame(
        {
            "Name": ["Cu-raw"],
            "E": [-10.0],
            "Path": [str(calculation)],
            "struc": [atoms],
        }
    )
    selected = pd.DataFrame(
        {
            "Name": ["Cu-raw", "Cu-raw"],
            "E": [-10.0, -2.5],
            "Path": [str(calculation), str(calculation)],
            "struc": [atoms, atoms],
        }
    )

    result = export_node_calculation_bundle(
        selected,
        tmp_path / "export",
        node_id="derived",
        authority_frame=authority,
    )
    exported = pd.read_csv(tmp_path / "export" / "node_export.csv", sep="\t")

    assert result.source_row_count == 2
    assert result.row_count == 1
    assert result.excluded_non_pure_count == 1
    assert exported[["Name", "E"]].to_dict("records") == [
        {"Name": "Cu-raw", "E": -10.0}
    ]


def test_node_bundle_strict_lock_reports_non_pure_rows(tmp_path: Path) -> None:
    authority = pd.DataFrame({"Name": ["Cu-raw"], "E": [-10.0]})
    selected = pd.DataFrame(
        {
            "Name": ["Cu-raw", "Cu-derived"],
            "E": [-10.0, -2.5],
            "graph_source_node": ["facet", "energy_per_atom"],
        }
    )

    with pytest.raises(ImpureCalculationRowsError) as caught:
        export_node_calculation_bundle(
            selected,
            tmp_path / "strict",
            node_id="graph",
            authority_frame=authority,
            reject_non_pure=True,
        )

    assert caught.value.rows == (
        {
            "row": 2,
            "source_node": "energy_per_atom",
            "Name": "Cu-derived",
            "E": -2.5,
        },
    )
    assert "energy_per_atom:row 2" in str(caught.value)
    assert not (tmp_path / "strict" / "node_export.csv").exists()


def test_node_structure_images_export_all_ase_rows_with_unique_names(tmp_path: Path) -> None:
    atoms = Atoms("Cu2", positions=[(0, 0, 0), (1.8, 0, 0)], cell=[4, 4, 4], pbc=True)
    frame = pd.DataFrame(
        {"Name": ["same", "same", "missing"], "struc": [atoms, atoms.copy(), None]}
    )

    result = export_node_structure_images(
        frame, tmp_path / "images", rotation_x=10, rotation_y=20, rotation_z=30
    )

    assert result.image_count == 2
    assert result.missing_structure_count == 1
    assert result.failed_count == 0
    assert (tmp_path / "images" / "same.png").is_file()
    assert (tmp_path / "images" / "same_2.png").is_file()
