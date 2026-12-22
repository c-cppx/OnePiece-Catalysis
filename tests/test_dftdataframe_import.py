from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sympy as sp
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.calculators.vasp.vasp_auxiliary import VaspChargeDensity
from ase.constraints import FixAtoms
from ase.io import write

import onepiece.dftdataframe_import as import_mod
from onepiece.dftdataframe_import import (
    add_input_parameter_checks,
    crawl_root_to_frame,
    crawl_root_to_hdf,
    crawl_roots_to_evaluation_hdf,
    crawl_ui_root_to_frame,
    curate_evaluation_frame,
    enrich_electronic_summaries,
    inventory_root_to_frame,
    read_frequency_summary,
    read_relaxed_structure,
)
from onepiece.evaluation import read_evaluation_hdf, validate_evaluation_frame


def test_crawl_root_to_frame_builds_onepiece_dataframe_from_final_traj(tmp_path: Path) -> None:
    root = tmp_path / "calcs"
    calc_a = root / "row-a"
    calc_b = root / "row-b"
    calc_a.mkdir(parents=True)
    calc_b.mkdir(parents=True)

    _write_traj(
        calc_a / "final.traj",
        Atoms("Cu2", positions=[(0, 0, 0), (1.8, 0, 0)]),
        energy=-10.0,
        forces=np.array([[0.0, 0.0, 0.01], [0.0, 0.0, -0.01]], dtype=float),
    )


    _write_traj(
        calc_b / "final.traj",
        Atoms(
            "Cu4O", positions=[(0, 0, 0), (1.8, 0, 0), (0, 1.8, 0), (1.8, 1.8, 0), (0.9, 0.9, 1.2)]
        ),
        energy=-25.0,
        forces=np.array(
            [
                [0.0, 0.0, 0.02],
                [0.0, 0.0, -0.02],
                [0.0, 0.01, 0.0],
                [0.0, -0.01, 0.0],
                [0.0, 0.0, 0.03],
            ],
            dtype=float,
        ),
    )
    (calc_a / "out.txt").write_text(
        "\n".join(
            [
                "E_ZPE = 0.0100 eV",
                "S_vib = 0.1000 eV/K",
            ]
        )
    )
    (calc_b / "out.txt").write_text(
        "\n".join(
            [
                "E_ZPE = 0.0200 eV",
                "S_vib = 0.2000 eV/K",
            ]
        )
    )

    progress_events: list[tuple[int, int, str]] = []
    frame = crawl_root_to_frame(
        root,
        query="Cu == 2",
        verbose=True,
        progress_callback=lambda completed, total, path: progress_events.append(
            (completed, total, path)
        ),
    )

    assert frame["Name"].tolist() == ["row-a"]
    assert frame["Cu"].tolist() == [2.0]
    assert frame["Formula"].tolist() == ["Cu2"]
    assert np.isclose(frame.loc[frame.index[0], "E"], -10.0)
    assert np.isclose(frame.loc[frame.index[0], "fmax"], 0.01)
    assert frame["S_vib"].tolist() == [0.1]
    assert frame["E_ZPE"].tolist() == [0.01]
    assert frame["structure_source"].tolist() == ["final.traj"]
    assert frame["entropy_data_available"].tolist() == [True]
    assert frame["has_final_traj"].tolist() == [True]
    assert frame["has_outcar"].tolist() == [False]
    assert frame.index.name == "Name"
    assert frame.index.tolist() == ["row-a"]
    assert len(progress_events) == 2
    assert progress_events[0][0] == 1
    assert progress_events[-1][1] == 2


def test_ui_crawl_has_a_small_schema_and_electronic_data_is_opt_in(tmp_path: Path) -> None:
    calc = tmp_path / "calcs" / "Cu" / "run"
    calc.mkdir(parents=True)
    _write_traj(
        calc / "final.traj",
        Atoms("Cu2", cell=[5, 5, 5], pbc=True),
        energy=-2.0,
        forces=np.zeros((2, 3)),
    )
    (calc / "out.txt").write_text("complete\n")

    frame = crawl_ui_root_to_frame(tmp_path / "calcs")

    assert set(frame.columns) == {
        "Name",
        "Path",
        "parse_status",
        "parse_messages",
        "Formula",
        "E",
        "struc",
        "fmax",
        "timestamp",
        "human_time",
        "a",
        "b",
        "c",
        "gamma",
        "constraints",
        "folder_0",
        "folder_1",
        "Cu",
    }
    assert not any(column.startswith(("chgcar_", "doscar_")) for column in frame)
    assert "CONTCAR" not in frame
    assert "atomic_charges" not in frame


def test_ui_crawl_reports_rowwise_structure_progress(tmp_path: Path) -> None:
    for name in ("first", "second"):
        calc = tmp_path / "calcs" / name
        calc.mkdir(parents=True)
        _write_traj(
            calc / "final.traj",
            Atoms("Ni", cell=[4, 4, 4], pbc=True),
            energy=-1.0,
            forces=np.zeros((1, 3)),
        )
        (calc / "out.txt").write_text("complete\n")
    events: list[tuple[int, int, str]] = []

    frame = crawl_ui_root_to_frame(
        tmp_path / "calcs",
        progress_callback=lambda completed, total, current: events.append(
            (completed, total, current)
        ),
    )

    assert len(frame) == 2
    assert [event[:2] for event in events] == [(1, 2), (2, 2)]
    assert events[-1][2].endswith("second")


def test_ui_crawl_keeps_only_readable_final_or_relax_traj_with_out_txt(
    tmp_path: Path,
) -> None:
    root = tmp_path / "calcs"
    final = root / "final"
    relaxed = root / "relaxed"
    no_thermo = root / "no-thermo"
    unsupported = root / "unsupported"
    unreadable = root / "unreadable"
    for directory in (final, relaxed, no_thermo, unsupported, unreadable):
        directory.mkdir(parents=True)
    for directory in (final, relaxed, unsupported, unreadable):
        (directory / "out.txt").write_text("complete\n")
    _write_traj(
        final / "final.traj",
        Atoms("Ni"),
        energy=-1.0,
        forces=np.zeros((1, 3)),
    )
    _write_traj(
        relaxed / "relax.traj",
        Atoms("Zn"),
        energy=-2.0,
        forces=np.zeros((1, 3)),
    )
    _write_traj(
        no_thermo / "final.traj",
        Atoms("Cu"),
        energy=-3.0,
        forces=np.zeros((1, 3)),
    )
    write(
        unsupported / "POSCAR",
        Atoms("Ga", cell=[5, 5, 5], pbc=True),
        format="vasp",
    )
    (unreadable / "final.traj").write_text("not an ASE trajectory")

    frame = crawl_ui_root_to_frame(root)

    assert {Path(value).name for value in frame["Path"]} == {"final", "relaxed"}
    assert frame["parse_status"].eq("parsed").all()


def test_enrichment_does_not_recalculate_first_crawl_kpoint_cell_products() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["existing-row"],
            "Path": ["/already/materialized"],
            "a": [5.0],
            "b": [4.0],
            "c": [8.0],
            "input_kpoints_grid": [(4, 5, 1)],
        }
    )

    result = import_mod.enrich_crawled_frame(frame)

    assert "ka" not in result
    assert "kb" not in result
    assert "kc" not in result


def test_inventory_root_to_frame_keeps_every_folder_without_path_aliases(
    tmp_path: Path,
) -> None:
    root = tmp_path / "arbitrary"
    parsed = root / "words-have-no-schema" / "calculation-x"
    unparsed = root / "other" / "nested" / "notes-only"
    empty = root / "empty-folder"
    parsed.mkdir(parents=True)
    unparsed.mkdir(parents=True)
    empty.mkdir(parents=True)
    _write_traj(
        parsed / "final.traj",
        Atoms("Cu2", positions=[(0, 0, 0), (1.8, 0, 0)]),
        energy=-10.0,
        forces=np.zeros((2, 3), dtype=float),
    )
    (unparsed / "notes.txt").write_text("not a calculation", encoding="utf-8")

    frame = inventory_root_to_frame(root)

    relative = frame["Path"].map(lambda value: Path(value).relative_to(root).as_posix())
    assert set(relative) == {
        "empty-folder",
        "other",
        "other/nested",
        "other/nested/notes-only",
        "words-have-no-schema",
        "words-have-no-schema/calculation-x",
    }
    names_by_relative = dict(zip(relative, frame["Name"], strict=True))
    assert names_by_relative == {
        "empty-folder": "empty-folder",
        "other": "other",
        "other/nested": "other-nested",
        "other/nested/notes-only": "other-nested-notes-only",
        "words-have-no-schema": "words-have-no-schema",
        "words-have-no-schema/calculation-x": "words-have-no-schema-calculation-x",
    }
    assert [column for column in frame if column.startswith("folder_")] == [
        "folder_0",
        "folder_1",
        "folder_2",
    ]
    parsed_row = frame.loc[frame["Path"].eq(str(parsed))].iloc[0]
    assert parsed_row["parse_status"] == "parsed"
    assert parsed_row["folder_0"] == "words-have-no-schema"
    assert parsed_row["folder_1"] == "calculation-x"
    assert np.isclose(parsed_row["E"], -10.0)
    assert parsed_row["Cu"] == 2
    assert parsed_row["structure_formula"] == "Cu2"
    assert parsed_row["structure_elements"] == ("Cu",)
    assert bool(parsed_row["has_structure"])
    assert parsed_row["record_kind"] == "other"
    assert parsed_row["workflow_system"] == "Cu"
    assert parsed_row["leaf_folder"] == "calculation-x"
    unparsed_row = frame.loc[frame["Path"].eq(str(unparsed))].iloc[0]
    assert unparsed_row["parse_status"] == "unparsed"
    assert unparsed_row["files"] == ["notes.txt"]
    assert not bool(unparsed_row["has_structure"])
    assert unparsed_row["structure_elements"] == ()
    assert frame["source_root_id"].nunique() == 1
    assert "relative_path" not in frame
    assert "parent_relative_path" not in frame
    assert "root" not in frame


def test_inventory_materializes_script_style_path_and_structure_classification(
    tmp_path: Path,
) -> None:
    calculation = tmp_path / "root" / "Cu" / "slabs" / "211_hk" / "CO" / "run-1"
    calculation.mkdir(parents=True)
    atoms = Atoms(
        "Cu2CO",
        positions=[(0, 0, 0), (2, 0, 0), (1, 1, 2), (1, 1, 3)],
        cell=[6, 7, 15],
        pbc=[True, True, False],
    )
    _write_traj(
        calculation / "final.traj",
        atoms,
        energy=-12.0,
        forces=np.zeros((4, 3), dtype=float),
    )

    row = inventory_root_to_frame(tmp_path / "root").loc["Cu-slabs-211_hk-CO-run-1"]

    assert row["Path"] == str(calculation)
    assert [row[f"folder_{index}"] for index in range(5)] == [
        "Cu",
        "slabs",
        "211_hk",
        "CO",
        "run-1",
    ]
    assert row["adsorbate"] == "CO"
    assert row["record_kind"] == "adsorbed_surface"
    assert row["workflow_facet"] == "211"
    assert row["workflow_system"] == "C+Cu+O"
    assert row["Cu"] == 2
    assert row["C"] == 1
    assert row["O"] == 1
    assert row["surface_area_A2"] == pytest.approx(42.0)
    assert row["adsorbate_inference_source"] == "path_or_name"


def test_crawl_root_to_hdf_writes_output(tmp_path: Path) -> None:
    calc_dir = tmp_path / "calcs" / "row-a"
    calc_dir.mkdir(parents=True)
    _write_traj(
        calc_dir / "final.traj",
        Atoms("Cu2", positions=[(0, 0, 0), (1.8, 0, 0)]),
        energy=-10.0,
        forces=np.array([[0.0, 0.0, 0.01], [0.0, 0.0, -0.01]], dtype=float),
    )

    output = tmp_path / "crawled.hdf"
    returned = crawl_root_to_hdf(tmp_path / "calcs", output)

    assert returned == output
    loaded = pd.read_hdf(output, key="df")
    assert loaded["Cu"].tolist() == [2.0]
    assert loaded["Name"].tolist() == ["row-a"]


def test_crawl_roots_to_evaluation_hdf_filters_paths_and_keeps_leaf_rows(tmp_path: Path) -> None:
    root = tmp_path / "calcs"
    parent = root / "Ni" / "slabs" / "111" / "clean" / "3x3x4"
    leaf = parent / "relaxed"
    backup = root / "Ni" / "slabs" / "111" / "backup" / "3x3x4"
    test_dir = root / "Ni" / "slabs" / "111" / "test" / "3x3x4"
    convergence = root / "Ni" / "slabs" / "111" / "clean" / "convergence" / "kpoints"
    reference_parent = root / "Ga2O3" / "bulk" / "mp-886"
    reference_child = reference_parent / "CuGa2O3"
    parent.mkdir(parents=True)
    write(
        parent / "POSCAR",
        Atoms("Ni2", positions=[(0, 0, 0), (1.8, 0, 0)], cell=[4, 4, 8], pbc=True),
        format="vasp",
        vasp5=True,
        direct=True,
    )
    for calc_dir in (leaf, backup, test_dir, convergence, reference_parent, reference_child):
        calc_dir.mkdir(parents=True)
        _write_traj(
            calc_dir / "final.traj",
            Atoms("Ni2", positions=[(0, 0, 0), (1.8, 0, 0)]),
            energy=-10.0,
            forces=np.zeros((2, 3), dtype=float),
        )

    output = tmp_path / "chapter3_evaluation.hdf"
    returned = crawl_roots_to_evaluation_hdf(
        {"chapter3": root},
        output,
        read_electronic_files=False,
    )

    assert returned == output
    frame = pd.read_hdf(output, key="df")
    audit = pd.read_hdf(output, key="crawl_audit")
    manifest = pd.read_hdf(output, key="manifest")

    assert frame["Name"].tolist() == [
        "Ga2O3-bulk-mp-886",
        "Ga2O3-bulk-mp-886-CuGa2O3",
        "Ni-slabs-111-clean-3x3x4-relaxed",
    ]
    assert frame["crawl_label"].tolist() == ["chapter3", "chapter3", "chapter3"]
    assert frame["evaluation_status"].tolist() == ["included", "included", "included"]
    assert frame["source_hdf"].tolist() == [str(output), str(output), str(output)]
    assert frame["source_row"].tolist() == [0, 1, 2]
    assert frame["Ni"].tolist() == [2.0, 2.0, 2.0]
    assert audit["status"].value_counts().to_dict() == {"dropped": 4, "included": 3}
    assert audit["drop_reasons"].str.contains("nested_non_leaf", regex=False).any()
    assert audit["drop_reasons"].str.contains("path_contains:backup", regex=False).any()
    assert audit["drop_reasons"].str.contains("path_contains:test", regex=False).any()
    assert audit["drop_reasons"].str.contains("path_contains:convergence", regex=False).any()
    assert "onepiece.evaluation_hdf.v1" in manifest.loc[0, "manifest_json"]


def test_curate_evaluation_frame_filters_cached_crawl_without_opening_paths() -> None:
    frame = pd.DataFrame(
        {
            "Name": [
                "Ni-slabs-111-clean-3x3x4",
                "Ni-slabs-111-clean-3x3x4-relaxed",
                "Ni-slabs-111-backup-3x3x4",
                "Ni-slabs-100-clean-2x2x4",
                "Ni-slabs-100-clean-2x2x4-relaxed",
            ],
            "Formula": ["Ni2", "Ni2", "Ni2", "Ni2", "Ni2"],
            "E": [-10.0, -11.0, -9.0, np.nan, -8.0],
            "Path": [
                "/missing/root/Ni/slabs/111/clean/3x3x4",
                "/missing/root/Ni/slabs/111/clean/3x3x4/relaxed",
                "/missing/root/Ni/slabs/111/backup/3x3x4",
                "/missing/root/Ni/slabs/100/clean/2x2x4",
                "/missing/root/Ni/slabs/100/clean/2x2x4/relaxed",
            ],
            "relative_path": [
                "Ni/slabs/111/clean/3x3x4",
                "Ni/slabs/111/clean/3x3x4/relaxed",
                "Ni/slabs/111/backup/3x3x4",
                "Ni/slabs/100/clean/2x2x4",
                "Ni/slabs/100/clean/2x2x4/relaxed",
            ],
            "struc": [
                Atoms("Ni2", positions=[(0, 0, 0), (1.8, 0, 0)]),
                Atoms("Ni2", positions=[(0, 0, 0), (1.8, 0, 0)]),
                Atoms("Ni2", positions=[(0, 0, 0), (1.8, 0, 0)]),
                None,
                Atoms("Ni2", positions=[(0, 0, 0), (1.8, 0, 0)]),
            ],
        }
    )

    curated, audit = curate_evaluation_frame(
        frame,
        crawl_label="chapter3",
        output_hdf="/missing/output/chapter3_evaluation.hdf",
    )

    assert curated["Name"].tolist() == [
        "Ni-slabs-111-clean-3x3x4",
        "Ni-slabs-111-clean-3x3x4-relaxed",
        "Ni-slabs-100-clean-2x2x4-relaxed",
    ]
    assert curated["source_row"].tolist() == [0, 1, 4]
    assert curated["source_hdf"].tolist() == [
        "/missing/output/chapter3_evaluation.hdf",
        "/missing/output/chapter3_evaluation.hdf",
        "/missing/output/chapter3_evaluation.hdf",
    ]
    assert curated["crawl_label"].tolist() == ["chapter3", "chapter3", "chapter3"]
    assert curated["Ni"].tolist() == [2.0, 2.0, 2.0]
    assert audit["status"].value_counts().to_dict() == {"included": 3, "dropped": 2}
    assert audit["drop_reasons"].str.contains("nested_non_leaf", regex=False).any()
    assert audit["drop_reasons"].str.contains("path_contains:backup", regex=False).any()


def test_evaluation_hdf_is_self_contained_after_source_folders_disappear(tmp_path: Path) -> None:
    from onepiece.adsorption import assign_surface_references
    from onepiece.classification import add_workflow_classification
    from onepiece.phase_diagrams import clean_phase_candidates

    root = tmp_path / "calcs"
    calc_dir = root / "Ni" / "slabs" / "111" / "clean" / "3x3x4"
    calc_dir.mkdir(parents=True)
    _write_traj(
        calc_dir / "final.traj",
        Atoms("Ni2", positions=[(0, 0, 0), (1.8, 0, 0)]),
        energy=-10.0,
        forces=np.zeros((2, 3), dtype=float),
    )
    output = tmp_path / "chapter3_evaluation.hdf"
    crawl_roots_to_evaluation_hdf({"chapter3": root}, output, read_electronic_files=False)
    shutil.rmtree(root)

    frame = read_evaluation_hdf(
        output,
        capabilities=("base", "structures", "file_status", "thermochemistry"),
    )
    report = validate_evaluation_frame(
        frame,
        capabilities=("base", "structures", "file_status", "thermochemistry"),
    )
    classified = add_workflow_classification(frame)
    referenced = assign_surface_references(classified)
    phase_candidates = clean_phase_candidates(
        referenced,
        allowed_elements=("Ni",),
        rules={"element_count_columns": ("Ni",)},
    )

    assert report["status"].eq("ok").all()
    assert classified["record_kind"].tolist() == ["surface"]
    assert referenced["surface_ref_status"].tolist() == ["self"]
    assert phase_candidates["Name"].tolist() == ["Ni-slabs-111-clean-3x3x4"]


def test_crawl_root_to_frame_tolerates_missing_entropies_file(tmp_path: Path) -> None:
    calc_dir = tmp_path / "calcs" / "row-a"
    calc_dir.mkdir(parents=True)
    _write_traj(
        calc_dir / "final.traj",
        Atoms("Cu2", positions=[(0, 0, 0), (1.8, 0, 0)]),
        energy=-10.0,
        forces=np.array([[0.0, 0.0, 0.01], [0.0, 0.0, -0.01]], dtype=float),
    )

    frame = crawl_root_to_frame(tmp_path / "calcs")

    assert frame["Name"].tolist() == ["row-a"]
    assert frame["entropy_source_file"].tolist() == ["out.txt"]
    assert frame["entropy_data_available"].tolist() == [False]


def test_crawl_root_to_frame_reads_per_folder_out_txt_thermochemistry(tmp_path: Path) -> None:
    calc_dir = tmp_path / "calcs" / "row-a"
    calc_dir.mkdir(parents=True)
    _write_traj(
        calc_dir / "final.traj",
        Atoms("Cu2", positions=[(0, 0, 0), (1.8, 0, 0)]),
        energy=-10.0,
        forces=np.array([[0.0, 0.0, 0.01], [0.0, 0.0, -0.01]], dtype=float),
    )
    (calc_dir / "out.txt").write_text(
        "\n".join(
            [
                "E_ZPE                = 0.1200 eV",
                "Cv_trans (0 -> T)    = 0.0100 eV",
                "Cv_rot (0 -> T)      = 0.0200 eV",
                "Cv_vib (0 -> T)      = 0.0300 eV",
                "S_trans              = 0.0010 eV/K",
                "S_rot                = 0.0020 eV/K",
                "S_vib                = 0.0030 eV/K",
            ]
        )
    )

    frame = crawl_root_to_frame(tmp_path / "calcs")

    row = frame.iloc[0]
    assert bool(row["entropy_data_available"]) is True
    assert row["entropy_source_file"] == "out.txt"
    assert np.isclose(row["E_ZPE"], 0.12)
    assert np.isclose(row["Cv_trans"], 0.01)
    assert np.isclose(row["Cv_rot"], 0.02)
    assert np.isclose(row["Cv_vib"], 0.03)
    assert np.isclose(row["S_trans"], 0.001)
    assert np.isclose(row["S_rot"], 0.002)
    assert np.isclose(row["S_vib"], 0.003)
    assert {"G_gas_T", "G_adsorbate_T"}.issubset(frame.columns)
    temperature = sp.Symbol("T", positive=True)
    assert row["G_gas_T"].free_symbols == {temperature}
    assert row["G_adsorbate_T"].free_symbols == {temperature}


def test_crawl_root_to_frame_parses_ase_thermo_labels_without_using_label_numbers(
    tmp_path: Path,
) -> None:
    calc_dir = tmp_path / "calcs" / "row-a"
    calc_dir.mkdir(parents=True)
    _write_traj(
        calc_dir / "final.traj",
        Atoms("CO2", positions=[(0, 0, 0), (1.2, 0, 0), (-1.2, 0, 0)]),
        energy=-18.0,
        forces=np.zeros((3, 3), dtype=float),
    )
    (calc_dir / "out.txt").write_text(
        "\n".join(
            [
                "E_ZPE                  0.307 eV",
                "Cv_trans (0->T)        0.065 eV",
                "Cv_rot (0->T)          0.043 eV",
                "Cv_vib (0->T)          0.034 eV",
                "S_trans (1 bar)    0.0017288 eV/K        0.865 eV",
                "S_rot              0.0006733 eV/K        0.337 eV",
                "S_vib              0.0001016 eV/K        0.051 eV",
                "S (1 bar -> P)    -0.0000011 eV/K       -0.001 eV",
            ]
        )
    )

    frame = crawl_root_to_frame(tmp_path / "calcs", read_electronic_files=False)
    row = frame.iloc[0]

    assert np.isclose(row["Cv_trans"], 0.065)
    assert np.isclose(row["Cv_rot"], 0.043)
    assert np.isclose(row["Cv_vib"], 0.034)
    assert np.isclose(row["S_trans"], 0.0017288)
    assert np.isclose(row["S_rot"], 0.0006733)
    assert np.isclose(row["S_vib"], 0.0001016)
    assert np.isclose(row["Sbar"], -0.0000011)


def test_crawl_root_to_frame_reads_thermochemistry_during_base_crawl(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calc_dir = tmp_path / "calcs" / "row-a"
    calc_dir.mkdir(parents=True)
    _write_traj(
        calc_dir / "final.traj",
        Atoms("Cu2", positions=[(0, 0, 0), (1.8, 0, 0)]),
        energy=-10.0,
        forces=np.array([[0.0, 0.0, 0.01], [0.0, 0.0, -0.01]], dtype=float),
    )
    (calc_dir / "out.txt").write_text("S_vib = 0.0040 eV/K\n")

    monkeypatch.setattr(
        import_mod,
        "merge_entropies_file",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("entropy merge should not run")
        ),
    )

    frame = crawl_root_to_frame(tmp_path / "calcs", read_electronic_files=False)

    row = frame.iloc[0]
    assert bool(row["entropy_data_available"]) is True
    assert np.isclose(row["S_vib"], 0.004)


def test_crawl_root_to_frame_falls_back_to_contcar_when_final_traj_is_missing(
    tmp_path: Path,
) -> None:
    calc_dir = tmp_path / "calcs" / "row-a"
    calc_dir.mkdir(parents=True)
    atoms = Atoms("CuO", positions=[(0, 0, 0), (1.8, 0, 0.9)], cell=[5.0, 5.0, 8.0], pbc=True)
    write(calc_dir / "CONTCAR", atoms, format="vasp")

    frame = crawl_root_to_frame(tmp_path / "calcs")

    row = frame.iloc[0]
    assert row["Name"] == "row-a"
    assert row["Formula"] == "CuO"
    assert row["structure_source"] == "CONTCAR"
    assert bool(row["has_contcar"]) is True
    assert "contcar_path" not in frame.columns
    assert np.isclose(row["a"], 5.0)
    assert np.isclose(row["c"], 8.0)


def test_crawl_root_to_frame_adds_fixatoms_layer_summary_from_vasp_structure(
    tmp_path: Path,
) -> None:
    calc_dir = tmp_path / "calcs" / "row-a"
    calc_dir.mkdir(parents=True)
    atoms = Atoms(
        "Cu6",
        positions=[
            (0.0, 0.0, 0.0),
            (2.0, 0.0, 0.01),
            (0.0, 0.0, 1.8),
            (2.0, 0.0, 1.81),
            (0.0, 0.0, 3.6),
            (2.0, 0.0, 3.62),
        ],
        cell=[6.0, 6.0, 12.0],
        pbc=True,
    )
    atoms.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))
    write(calc_dir / "POSCAR", atoms, format="vasp", direct=True, vasp5=True, sort=False)

    frame = crawl_root_to_frame(tmp_path / "calcs", read_electronic_files=False)

    row = frame.iloc[0]
    assert row["structure_source"] == "POSCAR"
    assert row["fixed_atom_summary_source"] == "POSCAR"
    assert bool(row["has_fixatoms_constraint"]) is True
    assert bool(row["has_fixed_atoms"]) is True
    assert np.isclose(row["fixed_atom_count"], 4.0)
    assert np.isclose(row["unfixed_atom_count"], 2.0)
    assert np.isclose(row["fixed_atom_fraction"], 4.0 / 6.0)
    assert row["fixed_atom_indices"] == [0, 1, 2, 3]
    assert np.isclose(row["atomic_z_layer_count"], 3.0)
    assert row["atomic_z_layer_sizes"] == [2, 2, 2]
    assert np.isclose(row["fixed_z_layer_count"], 2.0)
    assert row["fixed_z_layer_indices_from_bottom"] == [0, 1]
    assert row["fixed_z_layer_atom_counts"] == [2, 2]
    assert np.isclose(row["bottom_fixed_z_layer_count"], 2.0)
    assert np.isclose(row["relaxed_z_layer_count"], 1.0)


def test_crawl_root_to_frame_overwrites_final_traj_values_from_outcar_when_energy_missing(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calc_dir = tmp_path / "calcs" / "row-a"
    calc_dir.mkdir(parents=True)
    (calc_dir / "final.traj").write_text("placeholder")
    (calc_dir / "OUTCAR").write_text("placeholder")

    final_atoms = Atoms("Cu2", positions=[(0, 0, 0), (1.8, 0, 0)], cell=[5.0, 5.0, 8.0], pbc=True)
    outcar_atoms = Atoms(
        "Cu3O",
        positions=[(0, 0, 0), (1.8, 0, 0), (0, 1.8, 0), (0.9, 0.9, 1.2)],
        cell=[6.0, 7.0, 9.0],
        pbc=True,
    )
    outcar_forces = np.array(
        [
            [0.0, 0.0, 0.01],
            [0.0, 0.0, -0.02],
            [0.0, 0.03, 0.0],
            [0.04, 0.0, 0.0],
        ],
        dtype=float,
    )

    def fake_read_structure(path: Path):
        if path.name == "final.traj":
            return final_atoms.copy()
        if path.name == "OUTCAR":
            atoms = outcar_atoms.copy()
            atoms.calc = SinglePointCalculator(atoms, energy=-30.0, forces=outcar_forces)
            return atoms
        return None

    monkeypatch.setattr(import_mod, "_read_structure", fake_read_structure)

    frame = crawl_root_to_frame(tmp_path / "calcs", read_electronic_files=False)
    row = frame.iloc[0]

    assert row["Formula"] == "Cu3O"
    assert row["structure_source_original"] == "final.traj"
    assert row["structure_source"] == "OUTCAR"
    assert "structure_file" not in frame.columns
    assert "structure_file_original" not in frame.columns
    assert bool(row["structure_source_overridden_by_outcar"]) is True
    assert np.isclose(row["E"], -30.0)
    assert np.isclose(row["fmax"], 0.04)
    assert np.isclose(row["a"], 6.0)
    assert np.isclose(row["b"], 7.0)
    assert np.isclose(row["c"], 9.0)
    assert row["Cu"] == 3.0
    assert row["O"] == 1.0


def test_crawl_root_to_frame_reads_chgcar_and_doscar_summaries(tmp_path: Path) -> None:
    calc_dir = tmp_path / "calcs" / "row-a"
    calc_dir.mkdir(parents=True)
    atoms = Atoms(
        "HeBe",
        positions=[[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]],
        cell=[[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        pbc=True,
    )
    _write_traj(
        calc_dir / "final.traj",
        atoms,
        energy=-10.0,
        forces=np.array([[0.0, 0.0, 0.01], [0.0, 0.0, -0.01]], dtype=float),
    )
    _write_chgcar(calc_dir / "CHGCAR", atoms, np.array([[[1.0]], [[3.0]]], dtype=float))
    _write_synthetic_doscar(calc_dir / "DOSCAR")

    frame = crawl_root_to_frame(tmp_path / "calcs")

    row = frame.iloc[0]
    assert bool(row["chgcar_read_ok"]) is True
    assert row["chgcar_grid_shape"] == (2, 1, 1)
    assert np.isclose(row["chgcar_voxel_volume"], 1.0)
    assert np.isclose(row["chgcar_total_integrated_electrons"], 4.0)
    assert bool(row["doscar_read_ok"]) is True
    assert np.isclose(row["doscar_natoms"], 2.0)
    assert bool(row["doscar_spin_polarized"]) is False
    assert np.isclose(row["doscar_efermi"], 0.0)
    assert np.isclose(row["doscar_energy_min"], -2.0)
    assert np.isclose(row["doscar_energy_max"], 2.0)
    assert np.isclose(row["doscar_total_dos_below_ef"], 2.0)


def test_enrich_electronic_summaries_runs_as_separate_parallel_stage(tmp_path: Path) -> None:
    calc_dir = tmp_path / "calcs" / "row-a"
    calc_dir.mkdir(parents=True)
    atoms = Atoms(
        "HeBe",
        positions=[[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]],
        cell=[[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        pbc=True,
    )
    _write_traj(
        calc_dir / "final.traj",
        atoms,
        energy=-10.0,
        forces=np.array([[0.0, 0.0, 0.01], [0.0, 0.0, -0.01]], dtype=float),
    )
    _write_chgcar(calc_dir / "CHGCAR", atoms, np.array([[[1.0]], [[3.0]]], dtype=float))
    _write_synthetic_doscar(calc_dir / "DOSCAR")

    base = crawl_root_to_frame(tmp_path / "calcs", read_electronic_files=False)
    assert "chgcar_read_ok" not in base.columns

    progress_events: list[tuple[int, int, str]] = []
    enriched = enrich_electronic_summaries(
        base,
        workers=2,
        progress_callback=lambda completed, total, path: progress_events.append(
            (completed, total, path)
        ),
    )

    row = enriched.iloc[0]
    assert bool(row["chgcar_read_ok"]) is True
    assert bool(row["doscar_read_ok"]) is True
    assert len(progress_events) == 1
    assert progress_events[0][0] == 1
    assert progress_events[0][1] == 1


def test_crawl_root_to_frame_reads_incar_and_kpoints_inputs_early(tmp_path: Path) -> None:
    calc_dir = tmp_path / "calcs" / "row-a"
    calc_dir.mkdir(parents=True)
    atoms = Atoms("Cu2", positions=[(0, 0, 0), (1.8, 0, 0)], cell=[5.0, 5.0, 8.0], pbc=True)
    _write_traj(
        calc_dir / "final.traj",
        atoms,
        energy=-10.0,
        forces=np.array([[0.0, 0.0, 0.01], [0.0, 0.0, -0.01]], dtype=float),
    )
    (calc_dir / "INCAR").write_text("ENCUT = 450\nISMEAR = 1\nSIGMA = 0.2\nPREC = Accurate\n")
    (calc_dir / "KPOINTS").write_text("kpoints\n0\nGamma\n4 4 1\n0 0 0\n")

    frame = crawl_root_to_frame(tmp_path / "calcs", read_electronic_files=False)

    row = frame.iloc[0]
    assert row["input_parameter_source"] == "INCAR"
    assert np.isclose(row["input_encut"], 450.0)
    assert np.isclose(row["input_ismear"], 1.0)
    assert np.isclose(row["input_sigma"], 0.2)
    assert row["input_prec"] == "Accurate"
    assert row["input_kpoints_mode"] == "gamma"
    assert row["input_kpoints_grid"] == (4, 4, 1)
    assert row["ka"] == pytest.approx(20.0)
    assert row["kb"] == pytest.approx(20.0)
    assert row["kc"] == pytest.approx(8.0)
    assert bool(row["input_kpoints_present"]) is True
    assert "kpoints_path" not in frame.columns
    assert not [column for column in frame if column.casefold().endswith("_path")]


def test_crawl_root_to_frame_reads_outcar_frequencies(tmp_path: Path) -> None:
    calc_dir = tmp_path / "calcs" / "row-a"
    calc_dir.mkdir(parents=True)
    atoms = Atoms("Cu2", positions=[(0, 0, 0), (1.8, 0, 0)], cell=[5.0, 5.0, 8.0], pbc=True)
    _write_traj(
        calc_dir / "final.traj",
        atoms,
        energy=-10.0,
        forces=np.array([[0.0, 0.0, 0.01], [0.0, 0.0, -0.01]], dtype=float),
    )
    (calc_dir / "OUTCAR").write_text(
        "\n".join(
            [
                "  1 f  =   3.000 THz   18.0 2PiTHz   100.0 cm-1   12.0 meV",
                "  2 f/i=   1.500 THz    9.0 2PiTHz    50.0 cm-1    6.0 meV",
            ]
        )
    )

    frame = crawl_root_to_frame(tmp_path / "calcs", read_electronic_files=False)
    row = frame.iloc[0]

    assert row["frequency_source_file"] == "OUTCAR"
    assert row["frequencies_cm1"] == [100.0, -50.0]
    assert row["frequencies_mev"] == [12.0, -6.0]
    assert np.isclose(row["frequency_count"], 2.0)
    assert np.isclose(row["imaginary_frequency_count"], 1.0)
    assert np.isclose(row["lowest_frequency_cm1"], -50.0)


def test_frequency_summary_falls_back_to_gout_after_empty_primary_files(
    tmp_path: Path,
) -> None:
    calc_dir = tmp_path / "calculation"
    calc_dir.mkdir()
    (calc_dir / "vib.out").write_text("no frequency table\n")
    (calc_dir / "out.txt").write_text("thermochemistry without modes\n")
    (calc_dir / "Gout.txt").write_text(
        "mode   meV   cm^-1\n"
        "-------------------\n"
        "1.  12.0  100.0\n"
        "2.   6.0   50.0\n"
    )

    summary = read_frequency_summary(calc_dir)

    assert summary["frequency_source_file"] == "Gout.txt"
    assert summary["frequencies_cm1"] == [100.0, 50.0]
    assert summary["frequencies_mev"] == [12.0, 6.0]


def test_frequency_summary_prefers_vib_out_over_gout(tmp_path: Path) -> None:
    calc_dir = tmp_path / "calculation"
    calc_dir.mkdir()
    table = "mode   meV   cm^-1\n-------------------\n1.  {mev}  {cm1}\n"
    (calc_dir / "vib.out").write_text(table.format(mev="1.0", cm1="8.0"))
    (calc_dir / "Gout.txt").write_text(table.format(mev="2.0", cm1="16.0"))

    summary = read_frequency_summary(calc_dir)

    assert summary["frequency_source_file"] == "vib.out"
    assert summary["frequencies_cm1"] == [8.0]


def test_historical_frequency_helper_uses_gout_fallback(tmp_path: Path) -> None:
    calc_dir = tmp_path / "calculation"
    calc_dir.mkdir()
    (calc_dir / "Gout.txt").write_text(
        "mode   meV   cm^-1\n-------------------\n1.  12.0  100.0\n"
    )
    frame = pd.DataFrame({"Path": [str(calc_dir)]})

    import_mod.Frequency(frame, sliced=slice(None), column="raw_frequencies")

    assert frame.at[0, "raw_frequencies"] == [100.0]


def test_crawl_root_to_frame_reuses_base_cache(tmp_path: Path, monkeypatch) -> None:
    calc_dir = tmp_path / "calcs" / "row-a"
    calc_dir.mkdir(parents=True)
    _write_traj(
        calc_dir / "final.traj",
        Atoms("Cu2", positions=[(0, 0, 0), (1.8, 0, 0)]),
        energy=-10.0,
        forces=np.array([[0.0, 0.0, 0.01], [0.0, 0.0, -0.01]], dtype=float),
    )
    cache_dir = tmp_path / "cache"

    first = crawl_root_to_frame(
        tmp_path / "calcs", read_electronic_files=False, cache_dir=cache_dir
    )
    assert first.index.tolist() == ["row-a"]

    monkeypatch.setattr(
        import_mod,
        "_read_structure",
        lambda _path: (_ for _ in ()).throw(AssertionError("cache miss")),
    )
    second = crawl_root_to_frame(
        tmp_path / "calcs", read_electronic_files=False, cache_dir=cache_dir
    )

    assert second.index.tolist() == ["row-a"]


def test_enrich_electronic_summaries_reuses_cache(tmp_path: Path, monkeypatch) -> None:
    calc_dir = tmp_path / "calcs" / "row-a"
    calc_dir.mkdir(parents=True)
    atoms = Atoms(
        "HeBe",
        positions=[[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]],
        cell=[[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        pbc=True,
    )
    _write_traj(
        calc_dir / "final.traj",
        atoms,
        energy=-10.0,
        forces=np.array([[0.0, 0.0, 0.01], [0.0, 0.0, -0.01]], dtype=float),
    )
    _write_chgcar(calc_dir / "CHGCAR", atoms, np.array([[[1.0]], [[3.0]]], dtype=float))
    _write_synthetic_doscar(calc_dir / "DOSCAR")

    base = crawl_root_to_frame(tmp_path / "calcs", read_electronic_files=False)
    cache_dir = tmp_path / "cache"
    enriched = enrich_electronic_summaries(base, cache_dir=cache_dir)
    assert bool(enriched.iloc[0]["chgcar_read_ok"]) is True

    monkeypatch.setattr(
        import_mod,
        "_electronic_summary_from_path",
        lambda _calc_dir, verbose=False: (_ for _ in ()).throw(
            AssertionError("electronic cache miss")
        ),
    )
    cached = enrich_electronic_summaries(base, cache_dir=cache_dir)
    assert bool(cached.iloc[0]["doscar_read_ok"]) is True


def test_add_input_parameter_checks_marks_dataset_reference_consistency() -> None:
    frame = pd.DataFrame(
        {
            "input_encut": [450.0, 450.0, 400.0],
            "input_kpoints_grid": [(4, 4, 1), (4, 4, 1), (3, 3, 1)],
        }
    )

    checked = add_input_parameter_checks(frame)

    assert np.isclose(checked.loc[0, "encut_reference_value"], 450.0)
    assert checked.loc[0, "kpoints_reference_grid"] == "(4, 4, 1)"
    assert bool(checked.loc[0, "input_settings_ok"]) is True
    assert bool(checked.loc[2, "input_settings_ok"]) is False


def test_read_relaxed_structure_materializes_final_atomic_magnetic_moments(
    tmp_path: Path,
) -> None:
    calc_dir = tmp_path / "calculation"
    calc_dir.mkdir()
    atoms = Atoms("NiZn", positions=[(0, 0, 0), (2.4, 0, 0)])
    atoms.set_initial_magnetic_moments([1.0, 0.0])
    atoms.calc = SinglePointCalculator(
        atoms,
        energy=-3.0,
        forces=np.zeros((2, 3)),
        magmoms=np.array([-0.42, 0.07]),
    )
    write(calc_dir / "final.traj", atoms)

    result = read_relaxed_structure(pd.Series({"Path": str(calc_dir)}))

    stored = result[1]
    assert np.allclose(stored.arrays["magmoms"], [-0.42, 0.07])
    assert np.allclose(stored.arrays["initial_magmoms"], [1.0, 0.0])


def _write_traj(path: Path, atoms: Atoms, *, energy: float, forces: np.ndarray) -> None:
    atoms = atoms.copy()
    atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces)
    write(path, atoms)


def _write_chgcar(path: Path, atoms: Atoms, density: np.ndarray) -> None:
    writer = VaspChargeDensity(None)
    writer.atoms = [atoms]
    writer.chg = [density]
    writer.write(path, format="chgcar")


def _write_synthetic_doscar(path: Path) -> None:
    lines = [
        "2   generated DOSCAR\n",
        "header line 2\n",
        "header line 3\n",
        "header line 4\n",
        "header line 5\n",
        "  2.000000 -2.000000 5 0.000000 0.000000\n",
    ]
    energies = [-2.0, -1.0, 0.0, 1.0, 2.0]
    total = [0.0, 1.0, 2.0, 1.0, 0.0]
    integrated = [0.0, 0.5, 2.0, 3.5, 4.0]
    for energy, dos_value, int_value in zip(energies, total, integrated, strict=False):
        lines.append(f"{energy:10.6f} {dos_value:10.6f} {int_value:10.6f}\n")

    atom_blocks = [
        {
            "s": [0.0, 0.0, 0.0, 0.0, 0.0],
            "p": [0.0, 0.0, 0.0, 0.0, 0.0],
            "d": [0.0, 1.0, 2.0, 1.0, 0.0],
        },
        {
            "s": [0.0, 0.0, 0.0, 0.0, 0.0],
            "p": [0.0, 0.0, 0.0, 0.0, 0.0],
            "d": [0.0, 0.5, 1.0, 0.5, 0.0],
        },
    ]
    for block in atom_blocks:
        lines.append("  2.000000 -2.000000 5 0.000000 0.000000\n")
        for idx, energy in enumerate(energies):
            lines.append(
                f"{energy:10.6f} {block['s'][idx]:10.6f} {block['p'][idx]:10.6f} {block['d'][idx]:10.6f}\n"
            )

    path.write_text("".join(lines))
