from __future__ import annotations

import pandas as pd
import pytest
import sympy as sp
from ase import Atoms
from ase.constraints import FixAtoms

from onepiece.phase_workspace import (
    add_h2_h2o_phase_expressions,
    add_phase_selection_columns,
    assign_niga_surface_references,
    filter_niga_reference_family,
    filter_surface_phase_rows,
    rebase_phase_expressions,
)


def test_phase_workspace_operations_are_dataframe_to_dataframe() -> None:
    temperature = sp.Symbol("T", real=True)
    structure = Atoms("Cu3Zn", cell=[[4, 0, 0], [0, 4, 0], [0, 0, 12]], pbc=True)
    source = pd.DataFrame(
        {
            "Path": ["/calc/slabs/111/3x1x4/run"],
            "struc": [structure],
            "Zn": [1],
            "Sympy_muO_alloy_free_energy_per_Area_eV": [
                sp.Float(0.2) + sp.Float(0.001) * temperature
            ],
        }
    )

    selected = add_phase_selection_columns(source, modifier="Zn", facet="111", temperature_K=500.0)
    expressed = add_h2_h2o_phase_expressions(selected, modifier="Zn")

    assert isinstance(selected, pd.DataFrame)
    assert selected.loc[0, "alloy_percent"] == pytest.approx(33.3)
    assert selected.loc[0, "G_phase_500K_per_Area_eV"] == pytest.approx(0.7)
    assert expressed.loc[0, "Sympy_muO_phase_per_Area_eV_unit"] == "eV/A^2"
    assert "p_H2_over_p_H2O" in str(expressed.loc[0, "Sympy_muO_phase_per_Area_eV"])
    assert list(source.columns) == [
        "Path",
        "struc",
        "Zn",
        "Sympy_muO_alloy_free_energy_per_Area_eV",
    ]


def test_surface_phase_filter_keeps_bulk_named_rows_only_when_requested() -> None:
    source = pd.DataFrame(
        {
            "Name": ["Ni-slabs-110-Ga-surface-2x2x6-8-bulk-a"],
            "Path": ["/calc/Ni/slabs/110/Ga-surface/2x2x6/8/bulk/a"],
            "struc": [Atoms("Ni24Ga8")],
            "Sympy_muO_alloy_free_energy_per_Area_eV": [sp.Float(-0.1)],
        }
    )

    assert filter_surface_phase_rows(source).empty
    kept = filter_surface_phase_rows(source, exclude_bulk_named=False)
    assert kept["Name"].tolist() == source["Name"].tolist()


def test_rebase_phase_expressions_preserves_elemental_symbols() -> None:
    mu_ga = sp.Symbol("mu_Ga")
    source = pd.DataFrame(
        {
            "Name": ["Ni", "Ni3Ga", "NiGa"],
            "Sympy_muO_phase_per_Area_eV": [sp.Integer(0), -2 - mu_ga, -1 - 2 * mu_ga],
        }
    )

    result = rebase_phase_expressions(source, reference_name="Ni3Ga")

    assert sp.simplify(result.loc[1, "Sympy_muO_phase_per_Area_eV"]) == 0
    assert sp.simplify(result.loc[2, "Sympy_muO_phase_per_Area_eV"] - (1 - mu_ga)) == 0
    assert result["phase_reference_name"].eq("Ni3Ga").all()
    assert "phase_reference_name" not in source


def test_pure_ni_clean_surface_is_negative_reference_against_matching_ni3ga() -> None:
    pure_ni = Atoms("Ni16", cell=[[4, 0, 0], [0, 4, 0], [0, 0, 12]], pbc=True)
    ni3ga = Atoms("Ni12Ga4", cell=[[4, 0, 0], [0, 4, 0], [0, 0, 12]], pbc=True)
    references = pd.DataFrame(
        {
            "Name": [
                "Ni-slabs-111-clean-2x2x4",
                "Ni3Ga-slabs-111-clean-2x2x4",
            ],
            "Path": [
                "/calc/Ni/slabs/111/clean/2x2x4",
                "/calc/Ni3Ga/slabs/111/clean/2x2x4",
            ],
            "struc": [pure_ni, ni3ga],
            "Ga": [0, 4],
            "alloy_percent": [0.0, 25.0],
            "alloy_ref_name": [
                "Ni-slabs-111-clean-2x2x4",
                "Ni3Ga-slabs-111-clean-2x2x4",
            ],
            "Sympy_muO_alloy_free_energy_per_Area_eV": [float("nan"), float("nan")],
        }
    )

    result = add_phase_selection_columns(
        references.iloc[[0]],
        reference_frame=references,
        modifier="Ga",
        facet="111",
        relative_to_surface_reference=True,
    )

    assert result.loc[0, "phase_modifier_delta"] == -4
    assert result.loc[0, "alloy_percent"] == 0.0
    assert result.loc[0, "G_phase_500K_per_Area_eV"] == 0.0

    ni3ga_result = add_phase_selection_columns(
        references.iloc[[1]],
        reference_frame=references,
        modifier="Ga",
        facet="111",
        relative_to_surface_reference=True,
    )
    assert ni3ga_result.loc[1, "phase_modifier_delta"] == 0
    assert ni3ga_result.loc[1, "alloy_percent"] == 25.0


def test_pure_ni_clean_surface_matches_ni3ga_facet_variant_by_cell() -> None:
    references = pd.DataFrame(
        {
            "Name": ["Ni-slabs-110-clean-1x2x6", "Ni3Ga-slabs-110a-clean-1x2x6"],
            "Path": ["/Ni/slabs/110/clean/1x2x6", "/Ni3Ga/slabs/110a/clean/1x2x6"],
            "struc": [Atoms("Ni12"), Atoms("Ni8Ga4")],
            "Ga": [0, 4],
            "alloy_percent": [0.0, 25.0],
            "alloy_ref_name": [
                "Ni-slabs-110-clean-1x2x6",
                "Ni3Ga-slabs-110a-clean-1x2x6",
            ],
            "Sympy_muO_alloy_free_energy_per_Area_eV": [float("nan"), float("nan")],
        }
    )

    result = add_phase_selection_columns(
        references.iloc[[0]],
        reference_frame=references,
        modifier="Ga",
        facet="110",
        relative_to_surface_reference=True,
    )

    assert result.loc[0, "phase_modifier_delta"] == -4
    assert result.loc[0, "alloy_percent"] == 0.0


def test_assign_niga_surface_references_maps_clean_ni_and_marks_missing() -> None:
    frame = pd.DataFrame(
        {
            "Name": [
                "Ni-slabs-111-clean-2x2x4",
                "Ni3Ga-slabs-111-clean-2x2x4",
                "Ni-slabs-111-clean-3x3x4",
            ],
            "alloy_ref_name": [
                "Ni-slabs-111-clean-2x2x4",
                "Ni3Ga-slabs-111-clean-2x2x4",
                "Ni-slabs-111-clean-3x3x4",
            ],
            "Ga": [0, 4, 0],
            "Path": ["/slabs/111/clean/a", "/slabs/111/clean/b", "/slabs/111/clean/c"],
        }
    )

    result = assign_niga_surface_references(frame)

    assert result.loc[0, "alloy_ref_name"] == "Ni3Ga-slabs-111-clean-2x2x4"
    assert result.loc[1, "alloy_ref_name"] == "Ni3Ga-slabs-111-clean-2x2x4"
    assert result.loc[2, "alloy_ref_name"] == "Ni3Ga-slabs-111-clean-3x3x4"


def test_assign_niga_surface_references_maps_bulk_named_ni_surface() -> None:
    frame = pd.DataFrame(
        {
            "Name": [
                "Ni-slabs-111-Ga-surface-2x2x4-4-bulk",
                "Ni3Ga-slabs-111-clean-2x2x4",
            ],
            "alloy_ref_name": [
                "Ni-slabs-111-clean-2x2x4",
                "Ni3Ga-slabs-111-clean-2x2x4",
            ],
            "Ga": [4, 4],
            "Path": ["/slabs/111/Ga-surface/2x2x4/4/bulk", "/slabs/111/clean/2x2x4"],
        }
    )

    result = assign_niga_surface_references(frame)

    assert result.loc[0, "alloy_ref_name"] == "Ni3Ga-slabs-111-clean-2x2x4"


def test_filter_niga_reference_family_uses_fixed_atom_composition() -> None:
    ni = Atoms("Ni4Ga")
    ni.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))
    ni3ga = Atoms("Ni3GaNi")
    ni3ga.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))
    unconstrained = Atoms("Ni3Ga")
    frame = pd.DataFrame(
        {"Name": ["misleading-Ni3Ga", "misleading-Ni", "none"], "struc": [ni, ni3ga, unconstrained]}
    )

    ni_result = filter_niga_reference_family(frame, family="Ni")
    ni3ga_result = filter_niga_reference_family(frame, family="Ni3Ga")

    assert ni_result["Name"].tolist() == ["misleading-Ni3Ga"]
    assert ni3ga_result["Name"].tolist() == ["misleading-Ni"]
