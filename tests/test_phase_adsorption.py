from __future__ import annotations

import pandas as pd

from onepiece.phase_adsorption import (
    PhaseAdsorptionScreenConfig,
    build_phase_adsorption_screen,
)


def _screen_frame() -> pd.DataFrame:
    rows = []
    values = {
        "CuGa": {"OH": -0.7, "O": -1.0, "H": 0.1, "CO": -0.4, "HCOO": -0.8},
        "CuZn": {"OH": -0.5, "O": -0.8, "H": 0.0, "CO": -0.2, "HCOO": -0.6},
        "NiGa": {"OH": -1.2, "O": -1.5, "H": -0.3, "CO": -1.0, "HCOO": -0.7},
        "NiZn": {"OH": -0.9, "O": -1.1, "H": -0.2, "CO": -0.8, "HCOO": -0.5},
    }
    components = {
        "CuGa": ("Cu", "Ga"),
        "CuZn": ("Cu", "Zn"),
        "NiGa": ("Ni", "Ga"),
        "NiZn": ("Ni", "Zn"),
    }
    for system, (host, modifier) in components.items():
        for facet in ("111", "211"):
            for adsorbate, energy in values[system].items():
                row = {
                    "system": system,
                    "surface_index": facet,
                    "adsorbate": adsorbate,
                    "Name": f"{host}-{facet}-{modifier}-surface-{adsorbate}",
                    "Path": f"/calc/{host}/slabs/{facet}/{modifier}-surface/3x3x4/1/{adsorbate}",
                    "surface_ref_status": "ok",
                    "analysis_modifier_fraction": 1.0 / 3.0,
                    "surface_coverage_basis": (
                        "211 step-edge row" if facet == "211" else "one exposed surface layer"
                    ),
                    "surface_modifier_capacity_atoms": 3.0,
                    f"n_{adsorbate}_adsorbates": 1.0,
                    f"E_ads_{adsorbate}_eV": energy,
                }
                rows.append(row)
    return pd.DataFrame(rows)


def test_build_phase_adsorption_screen_compares_matched_alloys() -> None:
    result = build_phase_adsorption_screen(_screen_frame())

    assert len(result.included_rows) == 40
    assert len(result.cohort_summary) == 40
    assert result.alloy_comparison["comparison_status"].eq("complete_across_alloys").all()
    assert result.conclusions["evidence_status"].eq("qualitative_descriptor_evidence").all()
    assert len(result.barrier_priorities) == 40
    assert result.included_rows["screen_adsorbate_coverage_ML"].eq(1 / 3).all()
    assert result.cohort_summary["adsorbate_coverage_median_ML"].eq(1 / 3).all()

    co_111 = result.alloy_comparison[
        result.alloy_comparison["facet"].eq("111")
        & result.alloy_comparison["adsorbate"].eq("CO")
    ]
    assert co_111.iloc[0]["system"] == "NiGa"
    assert co_111.iloc[0]["binding_rank_strong_to_weak"] == 1


def test_screen_reports_outliers_and_missing_descriptor_evidence() -> None:
    frame = _screen_frame()
    mask = (
        frame["system"].eq("CuGa")
        & frame["surface_index"].eq("111")
        & frame["adsorbate"].eq("CO")
    )
    frame.loc[mask, "E_ads_CO_eV"] = -40.0

    result = build_phase_adsorption_screen(frame)

    excluded = result.audited_rows.loc[mask]
    assert excluded["screen_status"].eq("excluded").all()
    assert excluded["screen_exclusion_reasons"].str.contains(
        "adsorption_energy_outside_physical_screen"
    ).all()
    conclusion = result.conclusions.query("system == 'CuGa' and facet == '111'").iloc[0]
    assert conclusion["evidence_status"] == "insufficient_adsorption_evidence"
    assert "CO" in conclusion["missing_adsorbates"]


def test_screen_rejects_rows_outside_target_coverage() -> None:
    config = PhaseAdsorptionScreenConfig(coverage_tolerance=0.01)
    frame = _screen_frame()
    frame.loc[0, "analysis_modifier_fraction"] = 0.25

    result = build_phase_adsorption_screen(frame, config)

    assert result.audited_rows.iloc[0]["screen_status"] == "excluded"
    assert "outside_target_surface_coverage" in result.audited_rows.iloc[0][
        "screen_exclusion_reasons"
    ]


def test_screen_withholds_adsorbate_when_reference_scheme_fails_globally() -> None:
    frame = _screen_frame()
    frame.loc[frame["adsorbate"].eq("HCOO"), "E_ads_HCOO_eV"] = 20.0

    result = build_phase_adsorption_screen(frame)

    hcoo = result.audited_rows[result.audited_rows["adsorbate"].eq("HCOO")]
    assert hcoo["screen_status"].eq("excluded").all()
    assert hcoo["screen_exclusion_reasons"].str.contains(
        "adsorbate_reference_scheme_failed_global_range_gate"
    ).all()
    assert "HCOO" not in set(result.cohort_summary["adsorbate"])
