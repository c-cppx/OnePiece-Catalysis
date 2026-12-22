from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from onepiece.atomic_tables import (
    aggregate_atomic_properties,
    build_atomic_table,
    compare_atomic_reference,
)
from onepiece.row_identity import ROW_UID_COLUMN


def test_atomic_table_uses_stable_row_uid_and_zero_based_atom_index() -> None:
    first = Atoms("CuH", positions=[[0, 0, 0], [0, 0, 1]], cell=[5, 5, 5], pbc=True)
    first.set_constraint(FixAtoms(indices=[0]))
    first.set_tags([3, 7])
    first.arrays["magmoms"] = np.array([0.2, -0.1])
    second = Atoms("Ga", positions=[[1, 2, 3]], cell=[5, 5, 5], pbc=True)
    calculations = pd.DataFrame(
        {
            "Name": ["duplicate", "duplicate"],
            "relative_path": ["a/run", "b/run"],
            "struc": [first, second],
            "integrated_electron_populations": [[10.1, 0.8], [12.7]],
            "atomic_charges": [[0.9, 0.2], [0.3]],
        }
    )

    result = build_atomic_table(calculations, dataset_id="dataset")
    atoms = result.tables["atoms"]
    identified = result.tables["calculations"]

    assert atoms.index.names == ["row_uid", "atom_index"]
    assert atoms.index.is_unique
    assert len(atoms) == 3
    assert identified[ROW_UID_COLUMN].nunique() == 2
    first_uid = identified[ROW_UID_COLUMN].iloc[0]
    assert atoms.loc[(first_uid, 0), "element"] == "Cu"
    assert bool(atoms.loc[(first_uid, 0), "is_fixed"]) is True
    assert atoms.loc[(first_uid, 1), "tag"] == 7
    assert atoms.loc[(first_uid, 0), "atomic_magnetic_moment_muB"] == pytest.approx(0.2)
    assert atoms.loc[(first_uid, 0), "magnetic_moment_source"] == "ase_final_array"


def test_atomic_table_keeps_atoms_when_properties_are_missing() -> None:
    result = build_atomic_table(
        pd.DataFrame(
            {
                "Name": ["valid", "invalid"],
                "Path": ["/calc/valid", "/calc/invalid"],
                "struc": [Atoms("H2"), None],
            }
        ),
        dataset_id="dataset",
    )
    atoms = result.tables["atoms"]
    assert len(atoms) == 2
    assert atoms["atomic_charge_e"].isna().all()
    assert atoms["charge_status"].eq("unavailable").all()
    assert {item.code for item in result.diagnostics} == {"missing_structure"}


def test_atomic_table_records_array_length_mismatch_without_dropping_atoms() -> None:
    result = build_atomic_table(
        pd.DataFrame(
            {
                "Name": ["bad-array"],
                "struc": [Atoms("H2")],
                "atomic_charges": [[0.1]],
            }
        ),
        dataset_id="dataset",
    )
    atoms = result.tables["atoms"]
    assert len(atoms) == 2
    assert atoms["charge_status"].eq("unavailable").all()
    assert "charge length 1 != atom count 2" in atoms["charge_issue"].iloc[0]
    assert "atomic_charge_incomplete" in {item.code for item in result.diagnostics}


def test_atomic_aggregation_and_explicit_reference_comparison() -> None:
    calculations = pd.DataFrame(
        {
            ROW_UID_COLUMN: ["target", "reference"],
            "Name": ["target", "reference"],
            "struc": [Atoms("CuH"), Atoms("CuH")],
            "integrated_electron_populations": [[10.0, 1.0], [10.0, 1.0]],
            "atomic_charges": [[0.2, -0.2], [0.1, -0.1]],
            "atomic_magnetic_moments": [[0.3, 0.0], [0.1, 0.0]],
        }
    )
    atoms = build_atomic_table(calculations, dataset_id="dataset").tables["atoms"]
    summary = aggregate_atomic_properties(atoms)
    compared = compare_atomic_reference(
        atoms, reference_by_row_uid={"target": "reference"}
    ).tables["atoms"]

    assert summary.loc["target", "total_atomic_charge_e"] == pytest.approx(0.0)
    assert summary.loc["target", "total_magnetic_moment_muB"] == pytest.approx(0.3)
    assert compared.loc[("target", 0), "delta_atomic_charge_e"] == pytest.approx(0.1)
    assert compared.loc[("target", 0), "delta_atomic_magnetic_moment_muB"] == pytest.approx(0.2)
    assert compared.loc[("target", 0), "reference_match_status"] == "matched_by_index_and_element"


def test_reference_comparison_rejects_element_mismatch() -> None:
    calculations = pd.DataFrame(
        {
            ROW_UID_COLUMN: ["target", "reference"],
            "Name": ["target", "reference"],
            "struc": [Atoms("H"), Atoms("O")],
            "integrated_electron_populations": [[1.0], [6.0]],
            "atomic_charges": [[0.1], [0.2]],
        }
    )
    atoms = build_atomic_table(calculations, dataset_id="dataset").tables["atoms"]
    compared = compare_atomic_reference(
        atoms, reference_by_row_uid={"target": "reference"}
    ).tables["atoms"]
    assert compared.loc[("target", 0), "reference_match_status"] == "element_mismatch"
    assert pd.isna(compared.loc[("target", 0), "delta_atomic_charge_e"])


def test_initial_magnetic_moments_require_explicit_opt_in() -> None:
    atoms = Atoms("Fe")
    atoms.set_initial_magnetic_moments([2.2])
    calculations = pd.DataFrame({"Name": ["Fe"], "struc": [atoms]})

    default = build_atomic_table(calculations, dataset_id="dataset").tables["atoms"]
    opted_in = build_atomic_table(
        calculations,
        dataset_id="dataset",
        allow_initial_magnetic_moments=True,
    ).tables["atoms"]

    assert pd.isna(default["atomic_magnetic_moment_muB"].iloc[0])
    assert default["magnetic_status"].iloc[0] == "unavailable"
    assert opted_in["atomic_magnetic_moment_muB"].iloc[0] == pytest.approx(2.2)
    assert opted_in["magnetic_moment_source"].iloc[0] == "ase_initial_array"
