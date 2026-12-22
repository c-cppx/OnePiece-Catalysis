from __future__ import annotations

import pandas as pd
from ase.build import fcc211

from onepiece.oxide_buffered_assets import OxideBufferedSystem, build_oxide_buffered_input_assets
from onepiece.phase_diagrams import surface_alloy_comparability_rules_for_preset


def _evaluation_frame() -> pd.DataFrame:
    names = [
        "Cu-bulk",
        "Ga-bulk",
        "gasphases-H2-ispin-1-symmetry-2",
        "gasphases-H2O",
        "Ga2O3-bulk-mp-886",
        "CuGa-bulk",
        "Cu-211-clean",
        "Cu-211-Ga",
        "Cu-211_hk-clean",
        "Cu-211_hk-Ga1",
        "Cu-111-clean-CO",
    ]
    paths = [
        "/calc/Cu/bulk/Cu32",
        "/calc/Ga/bulk/Ga8",
        "/calc/gasphases/H2/ispin/1/symmetry/2",
        "/calc/gasphases/H2O",
        "/calc/Ga/oxide/Ga2O3-bulk-mp-886",
        "/calc/Cu/bulk/Cu3Ga1",
        "/calc/Cu/slabs/211/clean/3x3x4",
        "/calc/Cu/slabs/211/Ga-surface/3x3x4/1/a",
        "/calc/Cu/slabs/211_hk/clean/3x3x4",
        "/calc/Cu/slabs/211_hk/Ga1-surface/3x3x4/1/a",
        "/calc/Cu/slabs/111/clean/3x3x4/CO/1",
    ]
    frame = pd.DataFrame(
        {
            "Name": names,
            "Path": paths,
            "Formula": names,
            "E": [-20.0, -12.0, -7.0, -12.5, -90.0, -21.0, -40.0, -41.0, -40.1, -41.2, -50.0],
            "fmax": [0.005] * 11,
            "record_kind": ["bulk", "bulk", "gas", "gas", "bulk", "bulk", "surface", "surface", "surface", "surface", "adsorbed_surface"],
            "workflow_facet": ["", "", "", "", "", "", "211", "211", "211", "211", "111"],
            "input_kpoints_grid": [(6, 6, 1)] * 11,
            "a": [6.0] * 11,
            "b": [6.0] * 11,
            "gamma": [90.0] * 11,
            "has_outcar": [True] * 11,
            "has_contcar": [True] * 11,
            "Cu": [32, 0, 0, 0, 0, 3, 36, 35, 36, 35, 36],
            "Ga": [0, 8, 0, 0, 8, 1, 0, 1, 0, 1, 0],
            "O": [0, 0, 0, 1, 12, 0, 0, 0, 0, 0, 1],
            "H": [0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0],
            "C": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            "structure_modifier_count": [0, 0, 0, 0, 8, 1, 0, 1, 0, 1, 0],
            "modifier_top_layer_count": [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0],
            "surface_modifier_capacity_atoms": [0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3],
            "analysis_modifier_fraction": [0, 0, 0, 0, 0, 0.25, 0, 1 / 3, 0, 1 / 3, 0],
            "surface_coverage_basis": [""] * 6 + ["211 step-edge row"] * 4 + ["one exposed surface layer"],
            "surface_ref_status": [""] * 10 + ["matched"],
            "E_ZPE": [0.0] * 11,
            "Cv_trans": [0.0] * 11,
            "Cv_rot": [0.0] * 11,
            "Cv_vib": [0.0] * 11,
            "S_trans": [0.0] * 11,
            "S_rot": [0.0] * 11,
            "S_vib": [0.0] * 11,
        }
    )
    frame['struc'] = None
    for index in (6, 7, 8, 9):
        atoms = fcc211('Cu', size=(3, 3, 4), vacuum=6.0)
        if index in (7, 9):
            atoms[0].symbol = 'Ga'
        frame.at[index, 'struc'] = atoms
    return frame


def test_build_oxide_buffered_assets_is_hdf_only_and_prefers_211_hk() -> None:
    assets = build_oxide_buffered_input_assets(
        _evaluation_frame(),
        system=OxideBufferedSystem(
            label="CuGa",
            host="Cu",
            modifier="Ga",
            oxide_name="Ga2O3-bulk-mp-886",
            oxide_formula_unit={"Ga": 2, "O": 3},
        ),
        facets=("111", "211"),
    )

    surface_paths = assets.clean_surface_grand_potential_inputs["Path"].tolist()
    assert surface_paths == [
        "/calc/Cu/slabs/211_hk/clean/3x3x4",
        "/calc/Cu/slabs/211_hk/Ga1-surface/3x3x4/1/a",
    ]
    assert assets.metadata["evaluation_mode"] == "HDF-only"
    assert assets.metadata["included_211_plain_rows"] == 0
    assert assets.metadata["included_211_hk_rows"] == 2
    assert assets.metadata["excluded_211_plain_rows"] == 2
    assert assets.metadata["parameters"]["gibbs_column"] == "G_500K"
    assert assets.clean_surface_grand_potential_inputs["Area"].gt(0.0).all()
    assert len(assets.bulk_formation_inputs) == 3
    assert len(assets.reference_states) == 5
    assert len(assets.oxide_buffered_mu_scan) == 301


def test_build_oxide_buffered_assets_minimal_curation_keeps_plain_211() -> None:
    assets = build_oxide_buffered_input_assets(
        _evaluation_frame(),
        system=OxideBufferedSystem(
            label="CuGa",
            host="Cu",
            modifier="Ga",
            oxide_name="Ga2O3-bulk-mp-886",
            oxide_formula_unit={"Ga": 2, "O": 3},
        ),
        facets=("211",),
        comparability_rules=surface_alloy_comparability_rules_for_preset("minimal"),
    )

    surface_paths = assets.clean_surface_grand_potential_inputs["Path"].astype(str)
    assert surface_paths.str.contains("/slabs/211/", regex=False).sum() == 2
    assert surface_paths.str.contains("/slabs/211_hk/", regex=False).sum() == 2
    assert assets.metadata["included_211_plain_rows"] == 2
    assert assets.metadata["parameters"]["surface_comparability_rules"]["require_kpoints_metadata"] is False
    assert (
        assets.metadata["parameters"]["surface_comparability_rules"][
            "drop_unqualified_hkl_when_preferred_variant_present"
        ]
        is False
    )


def test_build_oxide_buffered_assets_materializes_211_hk_step_edge_coverage() -> None:
    frame = _evaluation_frame()
    is_211_hk_ga = frame["Path"].astype(str).str.contains("/slabs/211_hk/Ga", regex=False)
    frame.loc[is_211_hk_ga, "surface_coverage_basis"] = ""
    frame.loc[is_211_hk_ga, "surface_modifier_capacity_atoms"] = pd.NA
    frame.loc[is_211_hk_ga, "analysis_modifier_fraction"] = pd.NA
    frame.loc[is_211_hk_ga, "Monolayer_alloy"] = pd.NA

    assets = build_oxide_buffered_input_assets(
        frame,
        system=OxideBufferedSystem(
            label="CuGa",
            host="Cu",
            modifier="Ga",
            oxide_name="Ga2O3-bulk-mp-886",
            oxide_formula_unit={"Ga": 2, "O": 3},
        ),
        facets=("211",),
    )

    alloy = assets.clean_surface_grand_potential_inputs.loc[
        assets.clean_surface_grand_potential_inputs["Path"]
        .astype(str)
        .str.contains("/slabs/211_hk/Ga", regex=False)
    ].iloc[0]
    assert alloy["surface_coverage_basis"] == "211 step-edge row"
    assert alloy["surface_modifier_capacity_atoms"] == 3.0
    assert alloy["analysis_modifier_fraction"] == 1 / 3
    assert alloy["Monolayer_alloy"] == 1 / 3


def test_build_oxide_buffered_assets_fails_when_thermochemistry_is_not_materialized() -> None:
    frame = _evaluation_frame().drop(columns="S_vib")

    try:
        build_oxide_buffered_input_assets(
            frame,
            system=OxideBufferedSystem(
                label="CuGa",
                host="Cu",
                modifier="Ga",
                oxide_name="Ga2O3-bulk-mp-886",
                oxide_formula_unit={"Ga": 2, "O": 3},
            ),
        )
    except ValueError as exc:
        assert "cannot read original calculation folders" in str(exc)
        assert "S_vib" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("missing materialized G_500K should fail")


def test_gas_reference_requires_exact_stoichiometry() -> None:
    frame = _evaluation_frame()
    decoy = frame.loc[frame["Name"].eq("gasphases-H2-ispin-1-symmetry-2")].copy()
    decoy["Name"] = "gasphases-H2COO"
    decoy["Path"] = "/calc/gasphases/H2COO"
    decoy["Formula"] = "CH2O2"
    decoy["E"] = -100.0
    decoy["C"] = 1
    decoy["O"] = 2
    frame = pd.concat([frame, decoy], ignore_index=True)

    assets = build_oxide_buffered_input_assets(
        frame,
        system=OxideBufferedSystem(
            label="CuGa",
            host="Cu",
            modifier="Ga",
            oxide_name="Ga2O3-bulk-mp-886",
            oxide_formula_unit={"Ga": 2, "O": 3},
        ),
    )

    hydrogen = assets.reference_states.loc[
        assets.reference_states["reference_species"].eq("H2")
    ].iloc[0]
    assert hydrogen["Name"] == "gasphases-H2-ispin-1-symmetry-2"
    assert hydrogen["Formula"] != "CH2O2"


def test_gas_reference_prefers_canonical_top_level_over_project_local_duplicate() -> None:
    frame = _evaluation_frame()
    duplicate = frame.loc[frame["Name"].eq("gasphases-H2O")].copy()
    duplicate["Name"] = "project-gasphases-H2O"
    duplicate["Path"] = "/calc/NiO/bulk/example/gasphases/H2O"
    duplicate["E"] = -100.0
    duplicate["E_pot"] = -100.0
    frame = pd.concat([frame, duplicate], ignore_index=True)

    assets = build_oxide_buffered_input_assets(
        frame,
        system=OxideBufferedSystem(
            label="CuGa",
            host="Cu",
            modifier="Ga",
            oxide_name="Ga2O3-bulk-mp-886",
            oxide_formula_unit={"Ga": 2, "O": 3},
        ),
    )

    water = assets.reference_states.loc[
        assets.reference_states["reference_species"].eq("H2O")
    ].iloc[0]
    assert water["Name"] == "gasphases-H2O"
    assert water["Path"] == "/calc/gasphases/H2O"
