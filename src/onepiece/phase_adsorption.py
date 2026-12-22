"""Phase-aware adsorption screening for small mechanistic descriptor sets.

The functions in this module deliberately stop short of predicting catalytic
rates or product selectivities.  They audit and compare adsorption descriptors
on matched surface-alloy cohorts, then declare whether the evidence is complete
enough for a qualitative mechanistic interpretation and which barriers would be
needed for a kinetic model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from onepiece.phase_diagrams import materialize_surface_alloy_coverage_columns

DEFAULT_SCREEN_ADSORBATES = ("OH", "O", "H", "CO", "HCOO")
DEFAULT_ALLOY_COMPONENTS = {
    "CuGa": ("Cu", "Ga"),
    "CuZn": ("Cu", "Zn"),
    "NiGa": ("Ni", "Ga"),
    "NiZn": ("Ni", "Zn"),
}
DEFAULT_PHYSICAL_BOUNDS_EV = {
    "OH": (-4.0, 4.0),
    "O": (-4.0, 4.0),
    "H": (-3.0, 3.0),
    "CO": (-4.0, 4.0),
    "HCOO": (-4.0, 4.0),
}


@dataclass(frozen=True, slots=True)
class PhaseAdsorptionScreenConfig:
    """Configuration for a matched surface-alloy adsorption comparison."""

    alloy_components: Mapping[str, tuple[str, str]] = field(
        default_factory=lambda: dict(DEFAULT_ALLOY_COMPONENTS)
    )
    facets: tuple[str, ...] = ("111", "211")
    adsorbates: tuple[str, ...] = DEFAULT_SCREEN_ADSORBATES
    target_modifier_fraction: float = 1.0 / 3.0
    coverage_tolerance: float = 0.03
    minimum_replicates: int = 1
    global_outlier_fraction_limit: float = 0.5
    physical_bounds_eV: Mapping[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_PHYSICAL_BOUNDS_EV)
    )


@dataclass(frozen=True, slots=True)
class PhaseAdsorptionScreenResult:
    """Tables produced by :func:`build_phase_adsorption_screen`."""

    audited_rows: pd.DataFrame
    included_rows: pd.DataFrame
    cohort_summary: pd.DataFrame
    alloy_comparison: pd.DataFrame
    conclusions: pd.DataFrame
    barrier_priorities: pd.DataFrame
    row_accounting: pd.DataFrame


def build_phase_adsorption_screen(
    frame: pd.DataFrame,
    config: PhaseAdsorptionScreenConfig | None = None,
) -> PhaseAdsorptionScreenResult:
    """Audit and compare selected adsorbates on matched surface-alloy phases.

    Coverage is materialized from already stored row identity and element counts;
    calculation folders are never reopened.  For ``211`` surfaces the existing
    OnePiece step-edge-row convention is used.

    Energy columns are selected explicitly as ``E_ads_<adsorbate>_eV``.  Values
    outside the configured physical screening bounds are excluded and reported,
    not clipped.  The returned conclusions are qualitative evidence statements,
    never numerical activity or selectivity predictions.
    """
    active = config or PhaseAdsorptionScreenConfig()
    required = {"system", "adsorbate", "Name", "Path"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Phase adsorption screening requires columns: {missing}")

    materialized = _materialize_requested_coverages(frame, active)
    audited = _audit_rows(materialized, active)
    included = audited.loc[audited["screen_status"].eq("included")].copy()
    summary = _cohort_summary(included, active)
    comparison = _alloy_comparison(summary, active)
    conclusions = _conclusions(summary, active)
    priorities = _barrier_priorities(summary, active)
    accounting = _row_accounting(audited)
    return PhaseAdsorptionScreenResult(
        audited_rows=audited,
        included_rows=included,
        cohort_summary=summary,
        alloy_comparison=comparison,
        conclusions=conclusions,
        barrier_priorities=priorities,
        row_accounting=accounting,
    )


def _materialize_requested_coverages(
    frame: pd.DataFrame,
    config: PhaseAdsorptionScreenConfig,
) -> pd.DataFrame:
    pieces: list[pd.DataFrame] = []
    for system, (host, modifier) in config.alloy_components.items():
        for facet in config.facets:
            mask = frame["system"].astype(str).eq(str(system)) & _facet_series(frame).eq(str(facet))
            piece = frame.loc[mask].copy()
            if piece.empty:
                continue
            piece = materialize_surface_alloy_coverage_columns(
                piece,
                host=str(host),
                modifier=str(modifier),
                hkl=str(facet),
            )
            pieces.append(piece)
    if not pieces:
        return frame.iloc[0:0].copy()
    return pd.concat(pieces, axis=0).sort_index(kind="stable")


def _audit_rows(frame: pd.DataFrame, config: PhaseAdsorptionScreenConfig) -> pd.DataFrame:
    audited = frame.copy()
    audited["screen_facet"] = _facet_series(audited)
    audited["screen_target_modifier_fraction"] = float(config.target_modifier_fraction)
    audited["screen_coverage_distance"] = (
        pd.to_numeric(audited.get("analysis_modifier_fraction"), errors="coerce")
        - float(config.target_modifier_fraction)
    ).abs()
    audited["screen_energy_column"] = audited["adsorbate"].astype(str).map(
        lambda value: f"E_ads_{value}_eV"
    )
    audited["screen_energy_eV"] = [
        pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
        if column in audited.columns
        else np.nan
        for (_, row), column in zip(audited.iterrows(), audited["screen_energy_column"], strict=False)
    ]
    audited["screen_adsorbate_count"] = [
        _adsorbate_count(row, str(row.get("adsorbate", ""))) for _, row in audited.iterrows()
    ]
    audited["screen_surface_site_capacity"] = pd.to_numeric(
        audited.get("surface_modifier_capacity_atoms"), errors="coerce"
    )
    audited["screen_adsorbate_coverage_ML"] = (
        pd.to_numeric(audited["screen_adsorbate_count"], errors="coerce")
        / audited["screen_surface_site_capacity"].replace(0.0, np.nan)
    )
    failed_reference_schemes = _globally_failed_adsorbate_reference_schemes(audited, config)

    reasons: list[str] = []
    statuses: list[str] = []
    for _, row in audited.iterrows():
        row_reasons: list[str] = []
        adsorbate = str(row.get("adsorbate", ""))
        if adsorbate not in config.adsorbates:
            row_reasons.append("adsorbate_out_of_scope")
        coverage = pd.to_numeric(pd.Series([row.get("analysis_modifier_fraction")]), errors="coerce").iloc[0]
        if pd.isna(coverage):
            row_reasons.append("missing_materialized_surface_coverage")
        elif abs(float(coverage) - config.target_modifier_fraction) > config.coverage_tolerance:
            row_reasons.append("outside_target_surface_coverage")
        if str(row.get("surface_ref_status", "ok")) not in {"ok", "self"}:
            row_reasons.append("invalid_surface_reference")
        energy = pd.to_numeric(pd.Series([row.get("screen_energy_eV")]), errors="coerce").iloc[0]
        if pd.isna(energy):
            row_reasons.append("missing_adsorption_energy")
        elif adsorbate in config.physical_bounds_eV:
            low, high = config.physical_bounds_eV[adsorbate]
            if not float(low) <= float(energy) <= float(high):
                row_reasons.append("adsorption_energy_outside_physical_screen")
        if adsorbate in failed_reference_schemes:
            row_reasons.append("adsorbate_reference_scheme_failed_global_range_gate")
        adsorbate_coverage = pd.to_numeric(
            pd.Series([row.get("screen_adsorbate_coverage_ML")]), errors="coerce"
        ).iloc[0]
        if adsorbate in config.adsorbates and pd.isna(adsorbate_coverage):
            row_reasons.append("missing_adsorbate_coverage")
        reasons.append(";".join(row_reasons))
        statuses.append("included" if not row_reasons else "excluded")
    audited["screen_status"] = statuses
    audited["screen_exclusion_reasons"] = reasons
    return audited


def _globally_failed_adsorbate_reference_schemes(
    audited: pd.DataFrame,
    config: PhaseAdsorptionScreenConfig,
) -> set[str]:
    """Identify adsorbates whose matched-cohort energies are mostly implausible.

    A few outliers are row-level failures.  When more than half of the available
    matched-cohort values fail the physical range, the common reference scheme
    is considered suspect and every value for that adsorbate is withheld from
    cross-alloy interpretation.
    """
    failed: set[str] = set()
    in_coverage = audited["screen_coverage_distance"].le(config.coverage_tolerance)
    for adsorbate in config.adsorbates:
        values = pd.to_numeric(
            audited.loc[in_coverage & audited["adsorbate"].astype(str).eq(adsorbate), "screen_energy_eV"],
            errors="coerce",
        ).dropna()
        if values.empty or adsorbate not in config.physical_bounds_eV:
            continue
        low, high = config.physical_bounds_eV[adsorbate]
        outlier_fraction = float((~values.between(float(low), float(high))).mean())
        if outlier_fraction > config.global_outlier_fraction_limit:
            failed.add(adsorbate)
    return failed


def _cohort_summary(
    included: pd.DataFrame,
    config: PhaseAdsorptionScreenConfig,
) -> pd.DataFrame:
    columns = [
        "system",
        "facet",
        "adsorbate",
        "n_rows",
        "median_adsorption_eV",
        "min_adsorption_eV",
        "max_adsorption_eV",
        "coverage_median",
        "coverage_basis",
        "adsorbate_coverage_median_ML",
        "adsorbate_coverage_min_ML",
        "adsorbate_coverage_max_ML",
        "adsorbate_coverage_levels",
        "operating_coverage_tendency",
        "replicate_status",
    ]
    if included.empty:
        return pd.DataFrame(columns=columns)
    grouped = included.groupby(["system", "screen_facet", "adsorbate"], dropna=False)
    rows: list[dict[str, object]] = []
    for (system, facet, adsorbate), group in grouped:
        energies = pd.to_numeric(group["screen_energy_eV"], errors="coerce")
        coverages = pd.to_numeric(group["analysis_modifier_fraction"], errors="coerce")
        adsorbate_coverages = pd.to_numeric(
            group["screen_adsorbate_coverage_ML"], errors="coerce"
        )
        bases = sorted(
            value
            for value in group.get("surface_coverage_basis", pd.Series(dtype=object)).dropna().astype(str).unique()
            if value
        )
        rows.append(
            {
                "system": system,
                "facet": str(facet),
                "adsorbate": adsorbate,
                "n_rows": int(len(group)),
                "median_adsorption_eV": float(energies.median()),
                "min_adsorption_eV": float(energies.min()),
                "max_adsorption_eV": float(energies.max()),
                "coverage_median": float(coverages.median()),
                "coverage_basis": ";".join(bases),
                "adsorbate_coverage_median_ML": float(adsorbate_coverages.median()),
                "adsorbate_coverage_min_ML": float(adsorbate_coverages.min()),
                "adsorbate_coverage_max_ML": float(adsorbate_coverages.max()),
                "adsorbate_coverage_levels": ";".join(
                    f"{value:.6g}" for value in sorted(adsorbate_coverages.dropna().unique())
                ),
                "operating_coverage_tendency": _coverage_tendency(float(energies.median())),
                "replicate_status": (
                    "sufficient" if len(group) >= config.minimum_replicates else "insufficient"
                ),
            }
        )
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["facet", "adsorbate", "median_adsorption_eV", "system"]
    ).reset_index(drop=True)


def _alloy_comparison(
    summary: pd.DataFrame,
    config: PhaseAdsorptionScreenConfig,
) -> pd.DataFrame:
    if summary.empty:
        return summary.copy()
    compared = summary.copy()
    compared["binding_rank_strong_to_weak"] = compared.groupby(
        ["facet", "adsorbate"], dropna=False
    )["median_adsorption_eV"].rank(method="min", ascending=True)
    compared["systems_compared"] = compared.groupby(["facet", "adsorbate"], dropna=False)[
        "system"
    ].transform("nunique")
    compared["comparison_status"] = np.where(
        compared["systems_compared"].eq(len(config.alloy_components)),
        "complete_across_alloys",
        "partial_alloy_coverage",
    )
    return compared.sort_values(
        ["facet", "adsorbate", "binding_rank_strong_to_weak", "system"]
    ).reset_index(drop=True)


def _conclusions(
    summary: pd.DataFrame,
    config: PhaseAdsorptionScreenConfig,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for system in config.alloy_components:
        for facet in config.facets:
            cohort = summary[
                summary["system"].astype(str).eq(str(system))
                & summary["facet"].astype(str).eq(str(facet))
            ]
            present = set(cohort["adsorbate"].astype(str))
            missing = [adsorbate for adsorbate in config.adsorbates if adsorbate not in present]
            if missing:
                statement = (
                    "Insufficient evidence for a five-descriptor alloy conclusion; "
                    f"missing or invalid: {', '.join(missing)}."
                )
                status = "insufficient_adsorption_evidence"
            else:
                values = cohort.set_index("adsorbate")["median_adsorption_eV"]
                oxygen_mean = float(values.loc[["O", "OH"]].mean())
                h_abs = abs(float(values["H"]))
                co_vs_formate = float(values["CO"] - values["HCOO"])
                statement = (
                    f"Descriptor-only evidence: mean O/OH adsorption {oxygen_mean:.3f} eV, "
                    f"|H adsorption| {h_abs:.3f} eV, and CO-HCOO gap {co_vs_formate:.3f} eV. "
                    "These quantities can rank oxygen retention, hydrogen balance, and the "
                    "CO-versus-formate branch, but do not predict selectivity without barriers."
                )
                status = "qualitative_descriptor_evidence"
            rows.append(
                {
                    "system": system,
                    "facet": str(facet),
                    "target_modifier_fraction": config.target_modifier_fraction,
                    "evidence_status": status,
                    "available_adsorbates": ",".join(sorted(present)),
                    "missing_adsorbates": ",".join(missing),
                    "conclusion": statement,
                }
            )
    return pd.DataFrame(rows)


def _barrier_priorities(
    summary: pd.DataFrame,
    config: PhaseAdsorptionScreenConfig,
) -> pd.DataFrame:
    steps = (
        ("CO2_to_HCOO", "formate-path entry and H transfer"),
        ("HCOO_hydrogenation", "continued C-O-retaining hydrogenation"),
        ("CO_hydrogenation_or_desorption", "CO retention, RWGS escape, or methanation entry"),
        ("O_OH_removal", "oxygen poisoning and water formation"),
        ("H2_dissociation_and_H_transfer", "hydrogen supply to all downstream steps"),
    )
    rows: list[dict[str, object]] = []
    for system in config.alloy_components:
        for facet in config.facets:
            present = set(
                summary.loc[
                    summary["system"].astype(str).eq(str(system))
                    & summary["facet"].astype(str).eq(str(facet)),
                    "adsorbate",
                ].astype(str)
            )
            evidence_complete = set(config.adsorbates).issubset(present)
            for order, (step, purpose) in enumerate(steps, start=1):
                rows.append(
                    {
                        "system": system,
                        "facet": str(facet),
                        "priority": order,
                        "barrier_step": step,
                        "purpose": purpose,
                        "adsorption_evidence_status": (
                            "ready_for_barrier_prioritization"
                            if evidence_complete
                            else "repair_adsorption_evidence_first"
                        ),
                    }
                )
    return pd.DataFrame(rows)


def _row_accounting(audited: pd.DataFrame) -> pd.DataFrame:
    if audited.empty:
        return pd.DataFrame(columns=["screen_status", "screen_exclusion_reasons", "rows"])
    return (
        audited.groupby(["screen_status", "screen_exclusion_reasons"], dropna=False)
        .size()
        .reset_index(name="rows")
        .sort_values(["screen_status", "rows"], ascending=[True, False])
        .reset_index(drop=True)
    )


def _facet_series(frame: pd.DataFrame) -> pd.Series:
    if "surface_index" in frame.columns:
        return frame["surface_index"].astype(str)
    if "hkl" in frame.columns:
        return frame["hkl"].astype(str)
    return frame["Name"].astype(str).str.extract(r"(?:slabs-|surface-)(\d+)", expand=False).fillna("")


def _adsorbate_count(row: pd.Series, adsorbate: str) -> float:
    count = pd.to_numeric(
        pd.Series([row.get(f"n_{adsorbate}_adsorbates")]), errors="coerce"
    ).iloc[0]
    if pd.notna(count) and float(count) > 0.0:
        return float(count)
    fallback_column = {
        "CO": "delta_C",
        "HCOO": "delta_C",
        "O": "delta_O",
        "OH": "delta_O",
        "H": "delta_H",
    }.get(adsorbate)
    fallback = pd.to_numeric(
        pd.Series([row.get(fallback_column)]) if fallback_column else pd.Series([np.nan]),
        errors="coerce",
    ).iloc[0]
    return float(fallback) if pd.notna(fallback) and float(fallback) > 0.0 else np.nan


def _coverage_tendency(adsorption_energy_eV: float) -> str:
    """Return a conditional occupancy tendency, not an equilibrium coverage."""
    if not np.isfinite(adsorption_energy_eV):
        return "indeterminate"
    if adsorption_energy_eV <= -1.0:
        return "high_if_precursor_available"
    if adsorption_energy_eV < -0.2:
        return "moderate_to_high_if_precursor_available"
    if adsorption_energy_eV <= 0.2:
        return "condition_sensitive_intermediate"
    return "low_without_additional_chemical_potential_driving_force"
