from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from ase.calculators.vasp.vasp_auxiliary import VaspChargeDensity

import onepiece.vasp as vasp_mod
from onepiece import (
    add_adsorbate_charge_descriptors,
    add_atomic_charge_descriptors,
    add_atomic_magnetic_moment_descriptors,
    add_atomic_reference_difference_descriptors,
    add_projected_dos_descriptors,
    apply_operation,
    atomic_charge_long_table,
    compute_atomic_charges,
    doscar_projected_long_table,
    integrate_atomic_electron_populations,
    integrate_projected_dos,
    integrate_total_dos,
    read_acf_dat,
    read_chgcar,
    read_doscar,
    read_vasp_valence_electrons,
)
from onepiece.vasp import (
    DoscarData,
    acf_coordinate_max_delta,
    apply_atomic_information_function,
    element_orbital_pdos_table,
    plot_element_orbital_pdos,
    read_legacy_dos_files,
)


def test_atomic_information_uses_final_moments_and_absolute_mean() -> None:
    atoms = Atoms(
        "Ni2Zn",
        positions=[(-2.4, 0, 0), (2.4, 0, 0), (0, 0, 0)],
        cell=(8, 8, 8),
        pbc=False,
    )
    atoms.set_initial_magnetic_moments([1.0, 1.0, 0.0])
    atoms.set_array("magmoms", np.array([-0.8, 0.2, 0.0]))

    result = apply_atomic_information_function(pd.DataFrame({"struc": [atoms]}))

    assert result.iloc[0][
        "average_absolute_Ni_magnetic_moment_with_Zn_neighbor_muB"
    ] == pytest.approx(0.5)


def test_atomic_information_does_not_use_initial_moments_as_final_moments() -> None:
    atoms = Atoms("NiZn", positions=[(0, 0, 0), (2.4, 0, 0)])
    atoms.set_initial_magnetic_moments([1.0, 0.0])

    result = apply_atomic_information_function(pd.DataFrame({"struc": [atoms]}))

    assert np.isnan(
        result.iloc[0][
            "average_absolute_Ni_magnetic_moment_with_Zn_neighbor_muB"
        ]
    )


def test_atomic_information_can_select_ni_atoms_with_ga_neighbours() -> None:
    atoms = Atoms(
        "Ni2Ga",
        positions=[(-2.4, 0, 0), (5.0, 0, 0), (0, 0, 0)],
        cell=(12, 8, 8),
        pbc=False,
    )
    atoms.set_array("magmoms", np.array([-0.7, 0.2, 0.0]))

    result = apply_atomic_information_function(
        pd.DataFrame({"struc": [atoms]}),
        function="average_absolute_ni_magnetic_moment_with_ga_neighbor",
        output_column="average_absolute_Ni_magnetic_moment_with_Ga_neighbor_muB",
    )

    assert result.iloc[0][
        "average_absolute_Ni_magnetic_moment_with_Ga_neighbor_muB"
    ] == pytest.approx(0.7)


def test_chgcar_atomic_population_and_charge_integration(tmp_path: Path) -> None:
    calc_dir = tmp_path / "calc"
    calc_dir.mkdir()
    atoms = Atoms(
        "HeBe",
        positions=[[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]],
        cell=[[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        pbc=True,
    )
    charge_density = np.array([[[1.0]], [[3.0]]], dtype=float)
    writer = VaspChargeDensity(None)
    writer.atoms = [atoms]
    writer.chg = [charge_density]
    writer.write(calc_dir / "CHGCAR", format="chgcar")
    (calc_dir / "POTCAR").write_text("ZVAL   =   2.000\nZVAL   =   4.000\n")

    chgcar = read_chgcar(calc_dir / "CHGCAR")
    populations = integrate_atomic_electron_populations(chgcar)
    reference = read_vasp_valence_electrons(calc_dir / "CHGCAR", atoms=chgcar.atoms)
    charges = compute_atomic_charges(chgcar, reference_electrons=reference)

    assert chgcar.grid_shape == (2, 1, 1)
    assert np.allclose(populations, [1.0, 3.0])
    assert np.allclose(reference, [2.0, 4.0])
    assert np.allclose(charges, [1.0, 1.0])


def test_add_atomic_charge_descriptors_uses_chgcar_and_potcar(tmp_path: Path) -> None:
    calc_dir = tmp_path / "calc"
    calc_dir.mkdir()
    atoms = Atoms(
        "HeBe",
        positions=[[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]],
        cell=[[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        pbc=True,
    )
    writer = VaspChargeDensity(None)
    writer.atoms = [atoms]
    writer.chg = [np.array([[[1.0]], [[3.0]]], dtype=float)]
    writer.write(calc_dir / "CHGCAR", format="chgcar")
    (calc_dir / "POTCAR").write_text("ZVAL   =   2.000\nZVAL   =   4.000\n")

    frame = pd.DataFrame({"Name": ["test"], "Path": [str(calc_dir)], "struc": [atoms]})
    enriched = add_atomic_charge_descriptors(frame)
    row = enriched.iloc[0]

    assert row["integrated_electron_populations"] == [1.0, 3.0]
    assert row["atomic_charges"] == [1.0, 1.0]
    assert np.isclose(row["average_He_charge"], 1.0)
    assert np.isclose(row["average_Be_charge"], 1.0)
    assert np.isclose(row["average_He_electron_population"], 1.0)
    assert np.isclose(row["average_Be_electron_population"], 3.0)


def test_read_acf_and_default_atomic_charge_descriptors_prefer_bader(tmp_path: Path) -> None:
    calc_dir = tmp_path / "acf_calc"
    calc_dir.mkdir()
    atoms = Atoms(
        "HeBe",
        positions=[[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]],
        cell=[[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        pbc=True,
    )
    _write_acf(calc_dir / "ACF.dat", atoms, [1.1, 2.9])
    (calc_dir / "POTCAR").write_text("ZVAL   =   2.000\nZVAL   =   4.000\n")

    acf = read_acf_dat(calc_dir / "ACF.dat")
    named_acf = read_acf_dat(calc_dir / "ACF.dat", calculation_name="acf_calc")
    assert np.allclose(acf["CHARGE"].to_numpy(dtype=float), [1.1, 2.9])
    assert named_acf.index.names == ["calculation_name", "atom_index"]
    assert named_acf.index.tolist()[0] == ("acf_calc", 1)

    frame = pd.DataFrame({"Name": ["test"], "Path": [str(calc_dir)], "struc": [atoms]})
    enriched = add_atomic_charge_descriptors(frame)
    row = enriched.iloc[0]

    assert row["charge_source_used"] == "acf"
    assert row["integrated_electron_populations"] == [1.1, 2.9]
    assert np.allclose(row["acf_coordinates_A"], atoms.get_positions())
    assert np.allclose(row["atomic_charges"], [0.9, 1.1])
    assert bool(row["charge_coordinate_match"]) is True
    assert np.isclose(row["charge_coordinate_max_delta_A"], 0.0)


def test_atomic_charge_descriptors_record_bad_chgcar_and_continue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calc_dir = tmp_path / "bad_chgcar"
    calc_dir.mkdir()
    (calc_dir / "CHGCAR").write_text("not a valid charge density\n", encoding="utf-8")
    atoms = Atoms("He", positions=[[0.0, 0.0, 0.0]])

    def raise_bad_chgcar(_path: object) -> object:
        raise IndexError("list index out of range")

    monkeypatch.setattr(vasp_mod, "read_chgcar", raise_bad_chgcar)
    row = add_atomic_charge_descriptors(
        pd.DataFrame({"Name": ["bad"], "Path": [str(calc_dir)], "struc": [atoms]}),
    ).iloc[0]

    assert row["charge_source_used"] is None
    assert row["integrated_electron_populations"] is None
    assert "IndexError: list index out of range" == row["charge_read_error"]


def test_read_vasp_valence_electrons_uses_outcar_summary_without_potcar(tmp_path: Path) -> None:
    calc_dir = tmp_path / "outcar_valence"
    calc_dir.mkdir()
    atoms = Atoms(
        ["Cu", "Cu", "Ga", "O", "C"],
        positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]],
    )
    _write_outcar_valence(calc_dir / "OUTCAR", [11.0, 3.0, 6.0, 4.0])

    reference = read_vasp_valence_electrons(calc_dir, atoms=atoms)

    assert np.allclose(reference, [11.0, 11.0, 3.0, 6.0, 4.0])


def test_acf_charge_descriptors_expand_outcar_valence_by_species_order(tmp_path: Path) -> None:
    calc_dir = tmp_path / "hcoo_outcar"
    calc_dir.mkdir()
    atoms = Atoms(
        ["C", "O", "O", "H"],
        positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 1.2, 0.0], [0.0, 0.0, 1.0]],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )
    _write_acf(calc_dir / "ACF.dat", atoms, [3.9, 6.1, 5.8, 1.0])
    _write_outcar_valence(calc_dir / "OUTCAR", [4.0, 6.0, 1.0])

    frame = pd.DataFrame({"Name": ["hcoo"], "Path": [str(calc_dir)], "struc": [atoms]})
    row = add_atomic_charge_descriptors(frame).iloc[0]

    assert row["charge_source_used"] == "acf"
    assert np.allclose(row["atomic_charges"], [0.1, -0.1, 0.2, 0.0])


def test_acf_coordinate_validation_uses_minimum_image(tmp_path: Path) -> None:
    calc_dir = tmp_path / "wrapped_acf_calc"
    calc_dir.mkdir()
    atoms = Atoms(
        "HeBe",
        positions=[[0.1, 0.5, 0.5], [9.8, 0.5, 0.5]],
        cell=[[10.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        pbc=True,
    )
    acf_atoms = atoms.copy()
    acf_atoms.set_positions([[10.1, 0.5, 0.5], [-0.2, 0.5, 0.5]])
    _write_acf(calc_dir / "ACF.dat", acf_atoms, [1.1, 2.9])
    (calc_dir / "POTCAR").write_text("ZVAL   =   2.000\nZVAL   =   4.000\n")

    acf = read_acf_dat(calc_dir / "ACF.dat")
    assert np.isclose(acf_coordinate_max_delta(acf, atoms, minimum_image=True), 0.0)
    assert np.isclose(acf_coordinate_max_delta(acf, atoms, minimum_image=False), 10.0)

    frame = pd.DataFrame({"Name": ["test"], "Path": [str(calc_dir)], "struc": [atoms]})
    row = add_atomic_charge_descriptors(frame).iloc[0]

    assert bool(row["charge_coordinate_match"]) is True
    assert row["charge_coordinate_validation_mode"] == "minimum_image"
    assert np.isclose(row["charge_coordinate_max_delta_A"], 0.0)
    assert np.isclose(row["charge_coordinate_max_delta_raw_A"], 10.0)


def test_read_vasp_valence_electrons_ignores_mismatched_species_metadata(tmp_path: Path) -> None:
    calc_dir = tmp_path / "bad_valence"
    calc_dir.mkdir()
    atoms = Atoms("HeBe")
    (calc_dir / "POTCAR").write_text("ZVAL   =   2.000\nZVAL   =   4.000\nZVAL   =   6.000\n")

    assert read_vasp_valence_electrons(calc_dir, atoms=atoms) is None


def test_doscar_reading_and_projected_dos_integration(tmp_path: Path) -> None:
    doscar_path = tmp_path / "DOSCAR"
    _write_synthetic_doscar(doscar_path)

    doscar = read_doscar(doscar_path)

    assert np.allclose(doscar.energies, [-2.0, -1.0, 0.0, 1.0, 2.0])
    assert np.isclose(integrate_total_dos(doscar, energy_window=(-1.0, 1.0)), 3.0)
    assert np.isclose(
        integrate_projected_dos(
            doscar,
            atom_indices=[0],
            orbitals=["d"],
            energy_window=(-1.0, 1.0),
        ),
        3.0,
    )


def test_add_projected_dos_descriptors_adds_dataframe_columns(tmp_path: Path) -> None:
    calc_dir = tmp_path / "calc"
    calc_dir.mkdir()
    doscar_path = calc_dir / "DOSCAR"
    _write_synthetic_doscar(doscar_path)
    atoms = Atoms("HeBe")
    frame = pd.DataFrame({"Name": ["test"], "Path": [str(calc_dir)], "struc": [atoms]})

    enriched = add_projected_dos_descriptors(
        frame,
        [
            {
                "column": "be_d_pdos_below_ef",
                "elements": ["Be"],
                "orbitals": ["d"],
                "energy_window": (-1.0, 1.0),
            }
        ],
    )

    assert np.isclose(enriched.loc["test", "be_d_pdos_below_ef"], 1.5)


def test_charge_descriptors_fail_without_materialized_columns_in_evaluation_mode() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["He-clean"],
            "Formula": ["He"],
            "E": [0.0],
            "Path": ["/does/not/exist"],
            "struc": [Atoms("He")],
        }
    )

    with pytest.raises(ValueError, match="evaluation mode.*atomic_charges"):
        add_atomic_reference_difference_descriptors(frame, evaluation_mode=True)


def test_projected_dos_descriptors_fail_without_materialized_columns_in_evaluation_mode() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["He-clean"],
            "Formula": ["He"],
            "E": [0.0],
            "Path": ["/does/not/exist"],
            "struc": [Atoms("He")],
        }
    )

    with pytest.raises(ValueError, match="evaluation mode.*he_s_pdos"):
        add_projected_dos_descriptors(
            frame,
            [{"column": "he_s_pdos", "elements": ["He"], "orbitals": ["s"]}],
            evaluation_mode=True,
        )


def test_projected_dos_descriptors_keep_materialized_columns_in_evaluation_mode() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["He-clean"],
            "Formula": ["He"],
            "E": [0.0],
            "Path": ["/does/not/exist"],
            "struc": [Atoms("He")],
            "he_s_pdos": [1.5],
        }
    )

    enriched = add_projected_dos_descriptors(
        frame,
        [{"column": "he_s_pdos", "elements": ["He"], "orbitals": ["s"]}],
        evaluation_mode=True,
    )

    assert enriched["he_s_pdos"].tolist() == [1.5]


def test_element_orbital_pdos_table_aggregates_compact_doscar(tmp_path: Path) -> None:
    doscar_path = tmp_path / "DOSCAR"
    _write_synthetic_doscar(doscar_path)
    atoms = Atoms("HeBe")

    table = element_orbital_pdos_table(doscar_path, atoms, normalization="per_atom")
    be_d = table.xs(("Be", "d"), level=("element", "orbital")).sort_index()

    assert table.index.names == ["element", "orbital", "energy_index"]
    assert np.allclose(be_d["pdos"].to_numpy(dtype=float), [0.0, 0.5, 1.0, 0.5, 0.0])
    assert set(table["orbital"]) == {"s", "p", "d"}


def test_element_orbital_pdos_table_aggregates_lorbit_components() -> None:
    energies = np.array([-1.0, 0.0, 1.0])
    site_dos = np.zeros((2, 10, 3), dtype=float)
    site_dos[:, 0, :] = energies
    site_dos[0, 2, :] = 1.0
    site_dos[0, 3, :] = 2.0
    site_dos[0, 4, :] = 3.0
    for column in [5, 6, 7, 8, 9]:
        site_dos[0, column, :] = 1.0
    data = DoscarData(
        energies=energies,
        total_dos=np.zeros((1, 3), dtype=float),
        integrated_total_dos=np.zeros((1, 3), dtype=float),
        site_dos=site_dos,
        efermi=0.0,
        source_path="synthetic/DOSCAR",
        orbital_columns={
            "s": 1,
            "py": 2,
            "pz": 3,
            "px": 4,
            "dxy": 5,
            "dyz": 6,
            "dz2": 7,
            "dxz": 8,
            "dx2": 9,
        },
    )

    table = element_orbital_pdos_table(data, Atoms("CuGa"), normalization="sum")

    cu_p = table.xs(("Cu", "p"), level=("element", "orbital")).sort_index()
    cu_d = table.xs(("Cu", "d"), level=("element", "orbital")).sort_index()

    assert np.allclose(cu_p["pdos"].to_numpy(dtype=float), [6.0, 6.0, 6.0])
    assert np.allclose(cu_d["pdos"].to_numpy(dtype=float), [5.0, 5.0, 5.0])
    assert np.isclose(
        integrate_projected_dos(data, atom_indices=[0], orbitals="d", energy_window=(-1.0, 1.0)),
        10.0,
    )


def test_legacy_dos_files_are_read_as_projected_dos(tmp_path: Path) -> None:
    atoms = Atoms("HeBe")
    _write_synthetic_legacy_dos(tmp_path, atoms)

    legacy = read_legacy_dos_files(tmp_path, atoms=atoms)
    table = element_orbital_pdos_table(legacy, atoms, normalization="sum")

    be_d = table.xs(("Be", "d"), level=("element", "orbital")).sort_index()
    he_p = table.xs(("He", "p"), level=("element", "orbital")).sort_index()

    assert legacy.source_path == str(tmp_path / "DOS0")
    assert legacy.natoms == 2
    assert legacy.spin_polarized is True
    assert np.allclose(be_d["pdos"].to_numpy(dtype=float), [0.0, 2.5, 5.0, 2.5, 0.0])
    assert np.allclose(he_p["pdos"].to_numpy(dtype=float), [0.0, 3.0, 6.0, 3.0, 0.0])
    assert np.isclose(
        integrate_projected_dos(legacy, atom_indices=[1], orbitals="d", energy_window=(-1.0, 1.0)),
        7.5,
    )


def test_signed_spin_element_pdos_keeps_up_positive_and_down_negative(tmp_path: Path) -> None:
    atoms = Atoms("HeBe")
    _write_synthetic_legacy_dos(tmp_path, atoms)

    legacy = read_legacy_dos_files(tmp_path, atoms=atoms)
    table = element_orbital_pdos_table(legacy, atoms, normalization="sum", spin="signed").reset_index(drop=True)
    be_d = table.loc[
        (table["element"] == "Be")
        & (table["orbital"] == "d")
    ].sort_values(["spin", "energy_eV"], kind="mergesort")
    up = be_d.loc[be_d["spin"] == "up"].sort_values("energy_eV")
    down = be_d.loc[be_d["spin"] == "down"].sort_values("energy_eV")

    assert set(be_d["spin"]) == {"up", "down"}
    assert np.allclose(up["pdos"].to_numpy(dtype=float), [0.0, 1.25, 2.5, 1.25, 0.0])
    assert np.allclose(down["pdos"].to_numpy(dtype=float), [0.0, -1.25, -2.5, -1.25, 0.0])
    assert np.allclose(up["spin_sign"].to_numpy(dtype=float), 1.0)
    assert np.allclose(down["spin_sign"].to_numpy(dtype=float), -1.0)


def test_signed_spin_element_pdos_plot_uses_negative_axis_for_down_spin(tmp_path: Path) -> None:
    atoms = Atoms("HeBe")
    _write_synthetic_legacy_dos(tmp_path, atoms)
    legacy = read_legacy_dos_files(tmp_path, atoms=atoms)
    output_path = tmp_path / "signed_pdos.png"

    fig, axes = plot_element_orbital_pdos(
        legacy,
        atoms=atoms,
        spin="signed",
        title="Synthetic Spin PDOS",
        save_path=output_path,
    )

    assert output_path.exists()
    assert len(axes) == 2
    assert axes[0].get_ylim()[0] < 0.0
    assert axes[1].get_ylim()[0] < 0.0
    labels = axes[1].get_legend_handles_labels()[1]
    assert "Total DOS up" in labels
    assert "Total DOS down" in labels
    fig.clear()


def test_legacy_nonspin_dos_files_are_read_as_projected_dos(tmp_path: Path) -> None:
    atoms = Atoms("CuGa")
    _write_synthetic_legacy_nonspin_dos(tmp_path, atoms)

    legacy = read_legacy_dos_files(tmp_path, atoms=atoms)
    table = element_orbital_pdos_table(legacy, atoms, normalization="sum")

    cu_p = table.xs(("Cu", "p"), level=("element", "orbital")).sort_index()
    ga_d = table.xs(("Ga", "d"), level=("element", "orbital")).sort_index()

    assert legacy.source_path == str(tmp_path / "DOS0")
    assert legacy.natoms == 2
    assert legacy.spin_polarized is False
    assert np.allclose(cu_p["pdos"].to_numpy(dtype=float), [0.0, 1.5, 3.0, 1.5, 0.0])
    assert np.allclose(ga_d["pdos"].to_numpy(dtype=float), [0.0, 1.25, 2.5, 1.25, 0.0])
    assert np.isclose(integrate_total_dos(legacy, energy_window=(-1.0, 1.0)), 3.0)
    assert np.isclose(
        integrate_projected_dos(legacy, atom_indices=[1], orbitals="d", energy_window=(-1.0, 1.0)),
        3.75,
    )


def test_legacy_nonspin_site_files_can_be_read_without_total_dos(tmp_path: Path) -> None:
    atoms = Atoms("CuGa")
    _write_synthetic_legacy_nonspin_dos(tmp_path, atoms)
    (tmp_path / "DOS0").unlink()

    legacy = read_legacy_dos_files(tmp_path, atoms=atoms, allow_missing_total=True)

    assert legacy.source_path == str(tmp_path / "DOS1")
    assert legacy.spin_polarized is False
    assert np.isclose(integrate_total_dos(legacy, energy_window=(-1.0, 1.0)), 8.25)
    assert np.isclose(
        integrate_projected_dos(legacy, atom_indices=[0], orbitals="p", energy_window=(-1.0, 1.0)),
        4.5,
    )


def test_plot_element_orbital_pdos_saves_figure(tmp_path: Path) -> None:
    doscar_path = tmp_path / "DOSCAR"
    output_path = tmp_path / "pdos.png"
    _write_synthetic_doscar(doscar_path)

    fig, axes = plot_element_orbital_pdos(
        doscar_path,
        atoms=Atoms("HeBe"),
        title="Synthetic PDOS",
        save_path=output_path,
    )

    assert output_path.exists()
    assert len(axes) == 2
    assert "Total DOS" in axes[1].get_legend_handles_labels()[1]
    fig.clear()

def test_atomic_charge_and_pdos_long_tables_use_calculation_name_multiindex(tmp_path: Path) -> None:
    calc_dir = tmp_path / "calc"
    calc_dir.mkdir()
    atoms = Atoms(
        "HeBe",
        positions=[[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]],
        cell=[[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        pbc=True,
    )
    writer = VaspChargeDensity(None)
    writer.atoms = [atoms]
    writer.chg = [np.array([[[1.0]], [[3.0]]], dtype=float)]
    writer.write(calc_dir / "CHGCAR", format="chgcar")
    (calc_dir / "POTCAR").write_text("ZVAL   =   2.000\nZVAL   =   4.000\n")
    _write_synthetic_doscar(calc_dir / "DOSCAR")

    enriched = add_atomic_charge_descriptors(pd.DataFrame({"Name": ["calc-a"], "Path": [str(calc_dir)], "struc": [atoms]}))
    charge_table = atomic_charge_long_table(enriched)
    pdos_table = doscar_projected_long_table(calc_dir / "DOSCAR", calculation_name="calc-a")

    assert charge_table.index.names == ["calculation_name", "atom_index"]
    assert charge_table.index.tolist()[0] == ("calc-a", 0)
    assert pdos_table.index.names == ["calculation_name", "atom_index", "orbital", "energy_index"]
    assert pdos_table.index.tolist()[0][0] == "calc-a"


def test_adsorbate_charge_descriptors_compare_surface_and_gas_references(tmp_path: Path) -> None:
    root = tmp_path / "charge_refs"
    clean_dir = root / "clean"
    gas_dir = root / "gas"
    ads_dir = root / "ads"
    clean_dir.mkdir(parents=True)
    gas_dir.mkdir(parents=True)
    ads_dir.mkdir(parents=True)

    clean_atoms = Atoms(
        "Cu2",
        positions=[[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]],
        cell=[[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        pbc=True,
    )
    gas_atoms = Atoms(
        "CO",
        positions=[[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]],
        cell=[[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        pbc=True,
    )
    ads_atoms = Atoms(
        "Cu2CO",
        positions=[[0.5, 0.5, 0.5], [1.5, 0.5, 0.5], [2.5, 0.5, 0.5], [3.5, 0.5, 0.5]],
        cell=[[4.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        pbc=True,
    )
    _write_chgcar(clean_dir / "CHGCAR", clean_atoms, np.array([[[11.0]], [[11.0]]], dtype=float))
    _write_chgcar(gas_dir / "CHGCAR", gas_atoms, np.array([[[4.0]], [[6.0]]], dtype=float))
    _write_chgcar(
        ads_dir / "CHGCAR",
        ads_atoms,
        np.array([[[10.9]], [[10.8]], [[4.2]], [[6.1]]], dtype=float),
    )
    (clean_dir / "POTCAR").write_text("ZVAL   =   11.000\n")
    (gas_dir / "POTCAR").write_text("ZVAL   =   4.000\nZVAL   =   6.000\n")
    (ads_dir / "POTCAR").write_text("ZVAL   =   11.000\nZVAL   =   4.000\nZVAL   =   6.000\n")
    _write_acf(clean_dir / "ACF.dat", clean_atoms, [11.0, 11.0])
    _write_acf(gas_dir / "ACF.dat", gas_atoms, [4.0, 6.0])
    _write_acf(ads_dir / "ACF.dat", ads_atoms, [10.9, 10.8, 4.2, 6.1])

    frame = pd.DataFrame(
        {
            "Name": ["Cu-211-clean", "gasphases-CO", "Cu-211-clean-CO-1"],
            "Formula": ["Cu2", "CO", "Cu2CO"],
            "Path": [str(clean_dir), str(gas_dir), str(ads_dir)],
            "struc": [clean_atoms, gas_atoms, ads_atoms],
            "E": [-10.0, -14.0, -25.0],
            "record_class": ["surface", "gas_reference", "adsorbate"],
        }
    )

    enriched = add_adsorbate_charge_descriptors(frame)
    row = enriched.loc[enriched["Name"] == "Cu-211-clean-CO-1"].iloc[0]

    assert row["adsorbate_reference_mode"] == "gas_phase"
    assert np.isclose(row["adsorbate_integrated_electrons"], 10.3)
    assert np.isclose(row["adsorbate_reference_integrated_electrons"], 10.0)
    assert np.isclose(row["adsorbate_integrated_electrons_delta_vs_ref"], 0.3)
    assert np.isclose(row["adsorbate_net_charge_e"], -0.3)
    assert np.isclose(row["adsorbate_charge_delta_vs_ref_e"], -0.3)
    assert np.isclose(row["surface_integrated_electrons_delta_vs_ref"], -0.3)
    assert np.isclose(row["surface_net_charge_delta_vs_ref_e"], 0.3)
    assert np.isclose(row["charge_balance_residual_e"], 0.0)

    workflow_row = apply_operation(
        frame,
        {
            "kind": "derive_vasp_charge_descriptors",
            "charge_source": "acf",
            "calculation_path_column": "Path",
            "structure_column": "struc",
        },
    ).loc[lambda data: data["Name"] == "Cu-211-clean-CO-1"].iloc[0]
    assert np.isclose(workflow_row["adsorbate_charge_delta_vs_ref_e"], -0.3)
    assert workflow_row["charge_source_used"] == "acf"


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


def _write_synthetic_legacy_dos(directory: Path, atoms: Atoms) -> None:
    energies = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=float)
    total_up = np.array([0.0, 1.0, 2.0, 1.0, 0.0], dtype=float)
    total_down = np.array([0.0, -0.5, -1.0, -0.5, 0.0], dtype=float)
    total_integrated = np.linspace(0.0, 1.0, energies.size)
    np.savetxt(
        directory / "DOS0",
        np.column_stack([energies, total_up, total_down, total_integrated, -total_integrated]),
        fmt="% .6f",
    )

    component_rows = [
        {
            "s": np.zeros_like(energies),
            "p": np.array([0.0, 0.5, 1.0, 0.5, 0.0], dtype=float),
            "d": np.zeros_like(energies),
        },
        {
            "s": np.zeros_like(energies),
            "p": np.zeros_like(energies),
            "d": np.array([0.0, 0.25, 0.5, 0.25, 0.0], dtype=float),
        },
    ]
    for atom_index, components in enumerate(component_rows[: len(atoms)], start=1):
        columns = [energies]
        columns.extend([components["s"], -components["s"]])
        for _ in range(3):
            columns.extend([components["p"], -components["p"]])
        for _ in range(5):
            columns.extend([components["d"], -components["d"]])
        np.savetxt(directory / f"DOS{atom_index}", np.column_stack(columns), fmt="% .6f")


def _write_synthetic_legacy_nonspin_dos(directory: Path, atoms: Atoms) -> None:
    energies = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=float)
    total = np.array([0.0, 1.0, 2.0, 1.0, 0.0], dtype=float)
    total_integrated = np.linspace(0.0, 1.0, energies.size)
    np.savetxt(
        directory / "DOS0",
        np.column_stack([energies, total, total_integrated]),
        fmt="% .6f",
    )

    component_rows = [
        {
            "s": np.zeros_like(energies),
            "p": np.array([0.0, 0.5, 1.0, 0.5, 0.0], dtype=float),
            "d": np.zeros_like(energies),
        },
        {
            "s": np.zeros_like(energies),
            "p": np.zeros_like(energies),
            "d": np.array([0.0, 0.25, 0.5, 0.25, 0.0], dtype=float),
        },
    ]
    for atom_index, components in enumerate(component_rows[: len(atoms)], start=1):
        columns = [energies, components["s"]]
        for _ in range(3):
            columns.append(components["p"])
        for _ in range(5):
            columns.append(components["d"])
        np.savetxt(directory / f"DOS{atom_index}", np.column_stack(columns), fmt="% .6f")


def _write_chgcar(path: Path, atoms: Atoms, density: np.ndarray) -> None:
    writer = VaspChargeDensity(None)
    writer.atoms = [atoms]
    writer.chg = [density]
    writer.write(path, format="chgcar")


def _write_acf(path: Path, atoms: Atoms, charges: list[float]) -> None:
    lines = [
        "    #         X           Y           Z        CHARGE     MIN DIST   ATOMIC VOL\n",
        " --------------------------------------------------------------------------------\n",
    ]
    for index, (position, charge) in enumerate(zip(atoms.get_positions(), charges, strict=False), start=1):
        lines.append(
            f"{index:5d} {position[0]:11.6f} {position[1]:11.6f} {position[2]:11.6f} "
            f"{charge:11.6f} {0.1:11.6f} {5.0:11.6f}\n"
        )
    lines.extend(
        [
            " --------------------------------------------------------------------------------\n",
            " VACUUM CHARGE:               0.0000\n",
            " VACUUM VOLUME:               0.0000\n",
            f" NUMBER OF ELECTRONS:        {sum(charges):11.6f}\n",
        ]
    )
    path.write_text("".join(lines))


def _write_outcar_valence(path: Path, species_values: list[float]) -> None:
    lines = []
    for value in species_values:
        lines.append(f"    POMASS =   10.000; ZVAL   =   {value:6.3f}    mass and valenz\n")
    lines.append("    ZVAL   = " + " ".join(f"{value:6.2f}" for value in species_values) + "\n")
    path.write_text("".join(lines))


def test_atomic_magnetic_moments_from_structure_and_reference_delta_vectors(tmp_path: Path) -> None:
    root = tmp_path / "mag_refs"
    clean_dir = root / "clean"
    gas_dir = root / "gas"
    ads_dir = root / "ads"
    clean_dir.mkdir(parents=True)
    gas_dir.mkdir(parents=True)
    ads_dir.mkdir(parents=True)

    clean_atoms = Atoms("Cu2", positions=[[0, 0, 0], [2, 0, 0]], cell=[6, 6, 6], pbc=True)
    gas_atoms = Atoms("CO", positions=[[0, 0, 0], [1.2, 0, 0]], cell=[6, 6, 6], pbc=True)
    ads_atoms = Atoms("Cu2CO", positions=[[0, 0, 0], [2, 0, 0], [0, 0, 2.5], [1.2, 0, 2.5]], cell=[8, 6, 8], pbc=True)

    clean_atoms.set_initial_magnetic_moments([0.0, 0.0])
    gas_atoms.set_initial_magnetic_moments([0.1, -0.1])
    ads_atoms.set_initial_magnetic_moments([0.0, 0.0, 0.2, -0.05])

    (clean_dir / "POTCAR").write_text("ZVAL   =   11.000\n")
    (gas_dir / "POTCAR").write_text("ZVAL   =   4.000\nZVAL   =   6.000\n")
    (ads_dir / "POTCAR").write_text("ZVAL   =   11.000\nZVAL   =   4.000\nZVAL   =   6.000\n")
    _write_acf(clean_dir / "ACF.dat", clean_atoms, [11.0, 11.0])
    _write_acf(gas_dir / "ACF.dat", gas_atoms, [4.0, 6.0])
    _write_acf(ads_dir / "ACF.dat", ads_atoms, [10.9, 10.8, 4.2, 6.1])

    frame = pd.DataFrame(
        {
            "Name": ["Cu-211-clean", "gasphases-CO", "Cu-211-clean-CO-1"],
            "Formula": ["Cu2", "CO", "Cu2CO"],
            "Path": [str(clean_dir), str(gas_dir), str(ads_dir)],
            "struc": [clean_atoms, gas_atoms, ads_atoms],
            "E": [-10.0, -14.0, -25.0],
            "record_class": ["surface", "gas_reference", "adsorbate"],
        }
    )

    magnetic = add_atomic_magnetic_moment_descriptors(frame)
    assert magnetic.iloc[0]["atomic_magnetic_moments"] == [0.0, 0.0]
    assert magnetic.iloc[1]["atomic_magnetic_moments"] == [0.1, -0.1]

    enriched = add_atomic_reference_difference_descriptors(frame)
    row = enriched.loc[enriched["Name"] == "Cu-211-clean-CO-1"].iloc[0]

    assert np.allclose(row["atomic_charge_delta_vs_valence_ref_e"], [0.1, 0.2, -0.2, -0.1])
    assert np.allclose(row["atomic_charge_delta_vs_surface_ref_e"][:2], [0.1, 0.2], equal_nan=True)
    assert np.isnan(row["atomic_charge_delta_vs_surface_ref_e"][2])
    assert np.allclose(row["atomic_charge_delta_vs_gas_ref_e"][2:], [-0.2, -0.1], equal_nan=True)
    assert np.allclose(row["atomic_magnetic_moment_delta_vs_surface_ref"][:2], [0.0, 0.0], equal_nan=True)
    assert np.allclose(row["atomic_magnetic_moment_delta_vs_gas_ref"][2:], [0.1, 0.05], equal_nan=True)

    long_table = atomic_charge_long_table(enriched)
    assert "atomic_magnetic_moment" in long_table.columns
