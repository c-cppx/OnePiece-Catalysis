import numpy as np
import pandas as pd
import pytest

from onepiece.adsorbate_workspace import (
    add_matched_oxygen_adsorbate_free_energy,
    add_alloy_comparison_metadata,
    add_pathway_gas_endpoints,
    add_referenced_adsorption_free_energy,
    add_strict_free_energies,
    annotate_reaction_eligibility,
    assign_clean_surface_ancestors,
    classify_adsorbate_rows,
    impute_adsorbate_thermochemistry,
    prepare_adsorbate_calculation_bars,
    prepare_alloy_adsorbate_bars,
    prepare_alloy_comparison,
    prepare_ordered_reaction_sequence,
    product_relative_to_methanol,
    select_lowest_adsorption_energy_per_adsorbate,
    select_lowest_adsorption_free_energy_per_adsorbate,
    strict_gas_reference_table,
)
from onepiece.adsorption.stoichiometry import (
    DEFAULT_ADSORBATE_NATOMS,
    add_adsorbate_natoms,
    extract_adsorbate_from_name,
)
from onepiece.reference_tables import GAS_REFERENCE_COLUMNS


def test_thermochemistry_imputation_is_scoped_audited_and_non_overwriting() -> None:
    frame = pd.DataFrame(
        {
            "surface_ref_name": ["target", "target", "other"],
            "ads": ["C", "CH", "C"],
            "E_ZPE": [np.nan, 0.4, np.nan],
            "Cv_vib": [np.nan, np.nan, np.nan],
            "S_vib": [np.nan, np.nan, np.nan],
            "entropy_data_available": [False, False, False],
        }
    )
    values = {
        adsorbate: {
            term: {"mean": mean, "std": 0.01, "n": 2}
            for term, mean in {"E_ZPE": 0.1, "Cv_vib": 0.2, "S_vib": 0.001}.items()
        }
        for adsorbate in ("C", "CH")
    }

    result = impute_adsorbate_thermochemistry(
        frame, surfaces=["target"], values=values, source_label="matched surfaces"
    )

    assert result.loc[0, ["E_ZPE", "Cv_vib", "S_vib"]].tolist() == [0.1, 0.2, 0.001]
    assert result.loc[1, "E_ZPE"] == 0.4
    assert result.loc[1, ["Cv_vib", "S_vib"]].tolist() == [0.2, 0.001]
    assert result.loc[2, ["E_ZPE", "Cv_vib", "S_vib"]].isna().all()
    assert result.loc[:1, "thermochemistry_imputation_status"].eq(
        "imputed_other_alloys_mean"
    ).all()
    assert result.loc[:1, "entropy_data_available"].all()
    assert result.loc[0, "E_ZPE_imputation_std"] == 0.01
    assert pd.isna(result.loc[1, "E_ZPE_imputation_std"])


def test_strict_gas_reference_table_uses_canonical_schema_and_selected_columns() -> None:
    frame = pd.DataFrame(
        {
            "calculation": ["gasphases-CO2"],
            "free": [-22.0],
            "thermo": ["ok"],
            "electronic": [-23.0],
            "source": ["/gas/CO2"],
            "row_key": ["gas:1"],
            "temp": [500.0],
        }
    )

    result = strict_gas_reference_table(
        frame,
        name_column="calculation",
        free_energy_column="free",
        thermochemistry_status_column="thermo",
        energy_column="electronic",
        path_column="source",
        row_id_column="row_key",
        temperature_column="temp",
    )

    assert tuple(result.columns) == GAS_REFERENCE_COLUMNS
    co2 = result.loc[result["gas_species"].eq("CO2")].iloc[0]
    assert co2["gas_reference_status"] == "ok"
    assert co2["gas_reference_G_eV"] == -22.0
    assert co2["gas_reference_row_id"] == "gas:1"


def test_selects_lowest_adsorption_energy_after_multiplicity_normalization() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["three", "one", "other-state"],
            "surface_ref_row_id": [1, 1, 1],
            "surface_ref_name": ["surface"] * 4,
            "reaction_state": ["HCOO*", "HCOO*", "CO*"],
            "state_order": [0, 0, 1],
            "adsorption_energy_per_adsorbate_eV": [-3.0, -2.0, -1.0],
            "nAds": [3, 1, 1],
            "fmax": [0.2, 0.1, 0.1],
        }
    )

    result = select_lowest_adsorption_energy_per_adsorbate(frame)

    hcoo = result.loc[result["reaction_state"].eq("HCOO*")].iloc[0]
    assert hcoo["Name"] == "three"
    assert hcoo["adsorption_energy_per_adsorbate_eV"] == pytest.approx(-3.0)
    assert hcoo["candidate_count"] == 2


def test_referenced_adsorption_free_energy_uses_strict_gibbs_values() -> None:
    frame = pd.DataFrame(
        {
            "strict_G_eV": [-10.0],
            "surface_ref_G_eV": [-20.0],
            "nAds": [2.0],
            "reaction_state": ["HCOO*"],
        }
    )
    gases = pd.DataFrame(
        {
            "gas_species": ["CO2", "H2", "H2O"],
            "gas_reference_status": ["ok", "ok", "ok"],
            "gas_reference_G_eV": [-5.0, -2.0, -3.0],
        }
    )

    result = add_referenced_adsorption_free_energy(frame, gases)

    assert result.loc[0, "adsorption_free_energy_per_adsorbate_eV"] == pytest.approx(11.0)
    assert result.loc[0, "referenced_adsorption_free_energy_total_eV"] == pytest.approx(22.0)


def test_selects_lowest_referenced_adsorption_free_energy() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["electronic-low", "free-low"],
            "surface_ref_row_id": [1, 1],
            "surface_ref_name": ["surface", "surface"],
            "reaction_state": ["HCOO*", "HCOO*"],
            "adsorption_free_energy_per_adsorbate_eV": [-0.3, -0.8],
            "nAds": [1, 1],
            "fmax": [0.01, 0.02],
        }
    )

    result = select_lowest_adsorption_free_energy_per_adsorbate(frame)

    assert result.iloc[0]["Name"] == "free-low"


def test_pathway_gas_endpoints_are_materialized_dataframe_rows() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["adsorbate"],
            "surface_ref_name": ["surface"],
            "reaction_state": ["HCOO*"],
            "adsorption_energy_per_adsorbate_eV": [-0.5],
        }
    )
    gases = pd.DataFrame(
        {
            "gas_species": ["CO2", "H2", "H2O", "CH3OH"],
            "gas_reference_status": ["ok"] * 4,
            "gas_reference_E_eV": [-18.0, -7.0, -12.0, -20.0],
        }
    )

    result = add_pathway_gas_endpoints(frame, gases)

    endpoints = result.loc[result["gas_endpoint_status"].eq("materialized")]
    assert endpoints["reaction_state"].tolist() == ["CO2_H2_start", "H3COH_H2O", "CO2_H2_return"]
    assert endpoints["adsorption_energy_per_adsorbate_eV"].tolist() == pytest.approx(
        [0.0, -20.0 - 12.0 + 18.0 + 21.0, 0.0]
    )


def thermal(name, path, formula, energy):
    return {
        "Name": name,
        "Path": path,
        "Formula": formula,
        "E": energy,
        "E_ZPE": 0.1,
        "Cv_trans": 0.01,
        "Cv_rot": 0.01,
        "Cv_vib": 0.02,
        "S_trans": 0.001,
        "S_rot": 0.001,
        "S_vib": 0.001,
        "entropy_data_available": True,
        "source_row": 0,
    }


def test_missing_entropy_is_excluded_with_reference_provenance():
    rows = [
        thermal("Cu-slabs-111-clean-2x2x4", "/calc/Cu/slabs/111/clean/2x2x4", "Cu16", -20),
        thermal(
            "Cu-slabs-111-clean-2x2x4-HCOO-1",
            "/calc/Cu/slabs/111/clean/2x2x4/HCOO/1",
            "CHCu16O2",
            -39,
        ),
    ]
    rows[1]["source_row"] = 1
    rows[1]["S_vib"] = np.nan
    rows[1]["entropy_data_available"] = False
    result = annotate_reaction_eligibility(
        add_strict_free_energies(
            assign_clean_surface_ancestors(classify_adsorbate_rows(pd.DataFrame(rows)))
        )
    )
    row = result.loc[result.record_kind.eq("adsorbed_surface")].iloc[0]
    assert row.surface_ref_name == "Cu-slabs-111-clean-2x2x4"
    assert row.reaction_eligibility == "excluded"
    assert "missing_adsorbate_thermochemistry" in row.eligibility_reasons


def test_product_comparisons_are_relative_to_methanol():
    values = {"CO2": -18.0, "H2": -7.0, "H2O": -12.0, "CH3OH": -27.0, "CO": -12.0, "CH4": -23.0}
    gases = pd.DataFrame(
        {
            "gas_species": list(values),
            "gas_reference_status": ["ok"] * 6,
            "gas_reference_G_eV": list(values.values()),
        }
    )
    result = product_relative_to_methanol(gases).set_index("product")
    assert result.loc["CO(g)", "relative_to_CH3OH_eV"] == 1.0
    assert result.loc["CH4(g)", "relative_to_CH3OH_eV"] == -1.0


def test_name_extraction_preserves_spectator_label_and_excludes_ci():
    frame = pd.DataFrame({"Name": ["Cu-slabs-111-clean-CO_H-1", "Cu-slabs-111-CI-00"]})
    result = extract_adsorbate_from_name(frame)
    assert result["ads"].iloc[0] == "CO_H"
    assert pd.isna(result["ads"].iloc[1])


def test_adsorbate_natoms_validates_ratio_and_multiplicity():
    frame = pd.DataFrame(
        {
            "workspace_row_id": ["ref", "one", "two", "bad"],
            "surface_ref_row_id": ["ref"] * 4,
            "ads": [np.nan, "CO", "CO", "CO"],
            "C": [0, 1, 2, 2],
            "H": [0, 0, 0, 1],
            "O": [0, 1, 2, 2],
        }
    )
    result = add_adsorbate_natoms(frame)
    assert result.loc[1, "adsN"] == DEFAULT_ADSORBATE_NATOMS["CO"] == 2
    assert result.loc[1, "nAds"] == 1
    assert result.loc[2, "nAds"] == 2
    assert pd.isna(result.loc[3, "nAds"])


def test_alloy_metadata_and_comparison_require_one_geometry() -> None:
    frame = pd.DataFrame(
        {
            "surface_ref_name": [
                "Cu-slabs-111-Ga-surface-3x3x4-3-a",
                "Ni-slabs-111-Zn-surface-3x3x4-3-a",
                "Cu-slabs-111-Ga-surface-4x4x4-8",
            ],
            "reaction_state": ["HCOO*"] * 3,
        }
    )
    result = add_alloy_comparison_metadata(frame)
    assert result.loc[0, "geometry_key"] == "111|3x3x4|surface"
    assert result.loc[0, "surface_label"] == "CuGa 33% Ga"
    assert result.loc[1, "surface_label"] == "NiZn 33% Zn"
    selected = prepare_alloy_comparison(
        result,
        surfaces=result.loc[:1, "surface_ref_name"].tolist(),
        reaction_state="HCOO*",
    )
    assert len(selected) == 2
    with np.testing.assert_raises_regex(ValueError, "geometrically different"):
        prepare_alloy_comparison(
            result,
            surfaces=result["surface_ref_name"].tolist(),
        )


def test_adsorbate_bar_table_keeps_only_comparable_states() -> None:
    frame = pd.DataFrame(
        {
            "surface_ref_name": ["a", "b", "a"],
            "surface_label": ["CuGa", "NiGa", "CuGa"],
            "geometry_key": ["111|3x3x4|surface"] * 3,
            "reaction_state": ["HCOO*", "HCOO*", "CH3O*"],
            "state_order": [2, 2, 8],
            "rxnE": [0.1, 0.2, 0.3],
        }
    )
    result = prepare_alloy_adsorbate_bars(frame, surfaces=["a", "b"])
    assert result["reaction_state"].tolist() == ["HCOO*", "HCOO*"]


def test_adsorbate_calculation_bars_keep_all_rows_and_split_surface_panels() -> None:
    rows = []
    for position in range(6):
        rows.append(
            {
                "Name": f"surface-{position}-HCOO-{position}",
                "surface_ref_name": f"surface-{position}",
                "surface_label": f"alloy-{position}",
                "geometry_key": "111|3x3x4|surface",
                "reaction_state": "HCOO*",
            }
        )
    result = prepare_adsorbate_calculation_bars(pd.DataFrame(rows), reaction_state="HCOO*")
    assert len(result) == 6
    assert result["comparison_panel"].nunique() == 2
    assert result.groupby("comparison_panel")["surface_ref_name"].nunique().max() == 4


def test_hco_is_a_balanced_recognized_reaction_state() -> None:
    frame = pd.DataFrame(
        {
            "record_kind": ["adsorbed_surface"],
            "adsorbate": ["HCO"],
            "surface_ref_status": ["ok"],
            "strict_thermochemistry_status": ["ok"],
            "surface_ref_G_eV": [-10.0],
            "strict_G_eV": [-12.0],
        }
    )

    result = annotate_reaction_eligibility(frame)

    assert result.loc[0, "reaction_state"] == "HCO* + H2O(g)"
    assert result.loc[0, "reaction_eligibility"] == "included"


def test_ordered_sequence_preserves_repeated_source_state_positions() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["hcoo", "h2co"],
            "surface_ref_name": ["surface", "surface"],
            "reaction_state": ["HCOO*", "H2CO* + H2O(g)"],
            "rxnE": [0.0, 0.2],
            "fmax": [0.01, 0.01],
        }
    )

    result = prepare_ordered_reaction_sequence(
        frame,
        surfaces=["surface"],
        sequence=[
            {"label": "HCOO", "source_state": "HCOO*"},
            {"label": "H2CO", "source_state": "H2CO* + H2O(g)"},
            {"label": "H2CO", "source_state": "H2CO* + H2O(g)"},
        ],
    )

    assert result["reaction_state"].tolist() == ["HCOO", "H2CO", "H2CO"]
    assert result["state_order"].tolist() == [0, 1, 2]
    assert result["reaction_sequence_occurrence"].tolist() == [1, 1, 2]


def test_ordered_sequence_adds_methane_product_only_after_complete_branch() -> None:
    states = [
        "C* + 2 H2O(g)",
        "CH* + 2 H2O(g)",
        "CH2* + 2 H2O(g)",
        "CH3* + 2 H2O(g)",
    ]
    frame = pd.DataFrame(
        {
            "Name": [f"state-{index}" for index in range(4)],
            "surface_ref_name": ["surface"] * 4,
            "reaction_state": states,
            "state_order": range(4),
            "rxnE": [0.0, 0.1, 0.2, 0.3],
            "fmax": [0.01] * 4,
        }
    )
    gases = pd.DataFrame(
        {
            "gas_species": ["CO2", "H2", "H2O", "CH4"],
            "gas_reference_status": ["ok"] * 4,
            "gas_reference_G_eV": [-18.0, -7.0, -12.0, -23.0],
        }
    )
    sequence = [
        *({"label": state.split("*")[0], "source_state": state} for state in states),
        {"label": "CH4(g)", "source_state": "CH4(g) + 2 H2O(g)", "requires": states},
    ]

    result = prepare_ordered_reaction_sequence(
        frame, surfaces=["surface"], sequence=sequence, gas_references=gases
    )

    assert result.iloc[-1]["reaction_sequence_status"] == "ok"
    assert result.iloc[-1]["rxnE"] == pytest.approx(-1.0)


def test_ordered_sequence_materializes_strict_gas_free_energy_endpoints() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["co"],
            "surface_ref_name": ["surface"],
            "reaction_state": ["CO* + H2O(g)"],
            "adsorption_free_energy_per_adsorbate_eV": [-0.4],
            "fmax": [0.01],
        }
    )
    gases = pd.DataFrame(
        {
            "gas_species": ["CO2", "H2", "H2O", "CH3OH"],
            "gas_reference_status": ["ok"] * 4,
            "gas_reference_G_eV": [-18.0, -7.0, -12.0, -24.0],
        }
    )

    result = prepare_ordered_reaction_sequence(
        frame,
        surfaces=["surface"],
        sequence=[
            {"label": "CO₂(g)+H₂(g)", "source_state": "CO2(g) + H2(g)"},
            {"label": "CO*", "source_state": "CO* + H2O(g)"},
            {"label": "H₃COH(g)", "source_state": "H3COH(g)"},
        ],
        gas_references=gases,
        energy_column="adsorption_free_energy_per_adsorbate_eV",
    )

    assert result["reaction_state"].tolist() == ["CO₂(g)+H₂(g)", "CO*", "H₃COH(g)"]
    assert result["adsorption_free_energy_per_adsorbate_eV"].tolist() == pytest.approx(
        [0.0, -0.4, 3.0]
    )
    assert result.loc[[0, 2], "gas_endpoint_status"].eq(
        "materialized_strict_G"
    ).all()


def test_plus_o_adds_one_or_two_same_surface_oxygen_free_energies() -> None:
    pathway = pd.DataFrame(
        {
            "surface_ref_name": ["surface"] * 4,
            "source_reaction_state": [
                "HCO* + H2O(g)",
                "C* + 2 H2O(g)",
                "H3COH(g)",
                "HCOO*",
            ],
            "reaction_state": ["HCO*", "C*", "H₃COH(g)", "HCOO*"],
            "adsorption_free_energy_per_adsorbate_eV": [-0.4, 0.2, -1.1, -0.8],
        }
    )
    oxygen = pd.DataFrame(
        {
            "surface_ref_name": ["surface"],
            "reaction_state": ["O*"],
            "adsorption_free_energy_per_adsorbate_eV": [0.7],
        }
    )

    result = add_matched_oxygen_adsorbate_free_energy(
        pathway,
        oxygen,
        states={
            "HCO* + H2O(g)": {"label": "HCO* + O*", "oxygen_multiplier": 1},
            "C* + 2 H2O(g)": {"label": "C* + 2 O*", "oxygen_multiplier": 2},
            "H3COH(g)": {
                "label": "H₃COH(g) + H₂O(g)",
                "oxygen_multiplier": 0,
            },
        },
    )

    assert result["reaction_state"].tolist() == [
        "HCO* + O*", "C* + 2 O*", "H₃COH(g) + H₂O(g)", "HCOO*"
    ]
    assert result["adsorption_free_energy_per_adsorbate_eV"].tolist() == pytest.approx(
        [0.3, 1.6, -1.1, -0.8]
    )
    assert result["plus_o_multiplier"].tolist() == [1, 2, 0, 0]
