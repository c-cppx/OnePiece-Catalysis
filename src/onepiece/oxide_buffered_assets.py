"""HDF-only materialization of oxide-buffered phase-input assets.

The functions in this module operate on an already materialized evaluation
DataFrame.  A ``Path`` value is used only to classify provenance; no function
opens a calculation directory or attempts to recover missing values.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from onepiece.classification import add_workflow_classification, positive_element_symbols
from onepiece.evaluation import require_materialized_columns
from onepiece.phase_diagrams import (
    SurfaceAlloyComparabilityRules,
    filter_comparable_surface_alloy_rows,
    materialize_surface_alloy_coverage_columns,
)
from onepiece.thermo import add_gibbs_free_energy, oxygen_reference_from_h2o_h2

DEFAULT_ELEMENT_COLUMNS = ("Cu", "Ni", "Zn", "Ga", "O", "H", "C", "N", "Mg", "Al", "Ca", "Na", "K")
DEFAULT_SURFACE_FACETS = ("111", "100", "211", "110")


@dataclass(frozen=True, slots=True)
class OxideBufferedSystem:
    """Scientific configuration for one host/modifier/oxide system."""

    label: str
    host: str
    modifier: str
    oxide_name: str
    oxide_formula_unit: Mapping[str, int]

    def to_mapping(self) -> dict[str, object]:
        return {
            "label": self.label,
            "host": self.host,
            "modifier": self.modifier,
            "oxide_name": self.oxide_name,
            "oxide_formula_unit": {str(key): int(value) for key, value in self.oxide_formula_unit.items()},
        }


@dataclass(slots=True)
class OxideBufferedInputAssets:
    """Tables and accounting produced by one HDF-only system materialization."""

    reference_states: pd.DataFrame
    oxide_buffered_mu_scan: pd.DataFrame
    bulk_formation_inputs: pd.DataFrame
    clean_surface_grand_potential_inputs: pd.DataFrame
    adsorption_grand_potential_inputs: pd.DataFrame
    exclusion_ledger: pd.DataFrame
    metadata: dict[str, object]

    def tables(self) -> dict[str, pd.DataFrame]:
        return {
            "reference_states": self.reference_states,
            "oxide_buffered_mu_scan": self.oxide_buffered_mu_scan,
            "bulk_formation_inputs": self.bulk_formation_inputs,
            "clean_surface_grand_potential_inputs": self.clean_surface_grand_potential_inputs,
            "adsorption_grand_potential_inputs": self.adsorption_grand_potential_inputs,
            "exclusion_ledger": self.exclusion_ledger,
        }


def build_oxide_buffered_input_assets(
    frame: pd.DataFrame,
    *,
    system: OxideBufferedSystem,
    temperature_K: float = 500.0,
    fmax_threshold_eV_per_A: float = 0.05,
    dmu_O_grid_points: int = 301,
    facets: Sequence[str] = DEFAULT_SURFACE_FACETS,
    comparability_rules: SurfaceAlloyComparabilityRules | Mapping[str, object] | None = None,
) -> OxideBufferedInputAssets:
    """Build oxide-buffered tables from a self-contained evaluation frame.

    The evaluation frame must provide all values used by the operation.  This
    function deliberately fails on missing columns instead of following
    provenance paths into raw calculation folders.
    """
    required = (
        "Name",
        "Path",
        "E",
        "fmax",
        system.host,
        system.modifier,
        "O",
        "H",
        "E_ZPE",
        "Cv_trans",
        "Cv_rot",
        "Cv_vib",
        "S_trans",
        "S_rot",
        "S_vib",
        "a",
        "b",
        "gamma",
    )
    require_materialized_columns(frame, required, operation="build_oxide_buffered_input_assets")
    if dmu_O_grid_points < 2:
        raise ValueError("dmu_O_grid_points must be at least 2")

    gibbs_column = _gibbs_column_name(temperature_K)
    source = _prepare_frame(frame, temperature_K=temperature_K, gibbs_column=gibbs_column)
    references, reference_values = _reference_bundle(
        source,
        system=system,
        temperature_K=temperature_K,
        gibbs_column=gibbs_column,
        fmax_threshold=fmax_threshold_eV_per_A,
    )
    bulk, bulk_audit = _select_bulk_rows(
        source,
        system=system,
        fmax_threshold=fmax_threshold_eV_per_A,
    )
    surface_rules = _surface_comparability_rules(comparability_rules, fmax_threshold_eV_per_A)
    surface, surface_audit = _select_surface_rows(
        source,
        system=system,
        facets=facets,
        fmax_threshold=fmax_threshold_eV_per_A,
        comparability_rules=surface_rules,
    )
    adsorption, adsorption_audit = _select_adsorption_rows(
        source,
        system=system,
        facets=facets,
        fmax_threshold=fmax_threshold_eV_per_A,
    )

    bulk = _decorate_energy_inputs(bulk, system=system, row_class="bulk", references=reference_values)
    surface = _decorate_energy_inputs(
        surface,
        system=system,
        row_class="clean_surface",
        references=reference_values,
    )
    adsorption = _decorate_energy_inputs(
        adsorption,
        system=system,
        row_class="adsorbed_surface",
        references=reference_values,
    )
    scan = _chemical_potential_scan(system, reference_values, points=dmu_O_grid_points)
    ledger = pd.concat([bulk_audit, surface_audit, adsorption_audit], ignore_index=True, sort=False)
    ledger = ledger.sort_values(["asset_table", "status", "Name", "Path"], kind="stable").reset_index(drop=True)

    included_counts = {
        "bulk_formation_inputs": int(len(bulk)),
        "clean_surface_grand_potential_inputs": int(len(surface)),
        "adsorption_grand_potential_inputs": int(len(adsorption)),
    }
    excluded_counts = {
        str(key): int(value)
        for key, value in ledger.loc[ledger["status"].eq("excluded")]
        .groupby("asset_table", dropna=False)
        .size()
        .items()
    }
    surface_paths = surface.get("Path", pd.Series(dtype=str)).fillna("").astype(str)
    surface_audit_paths = surface_audit.get("Path", pd.Series(dtype=str)).fillna("").astype(str)
    metadata: dict[str, object] = {
        "schema_version": "onepiece.oxide_buffered_inputs.v1",
        "evaluation_mode": "HDF-only",
        "path_column_policy": "provenance-only",
        "system": system.to_mapping(),
        "parameters": {
            "temperature_K": float(temperature_K),
            "fmax_threshold_eV_per_A": float(fmax_threshold_eV_per_A),
            "dmu_O_grid_points": int(dmu_O_grid_points),
            "facets": [str(value) for value in facets],
            "gibbs_column": gibbs_column,
            "surface_comparability_rules": surface_rules.to_mapping(),
            "preferred_hkl_variant_hkls": list(surface_rules.preferred_hkl_variant_hkls),
            "preferred_hkl_variant_suffix": surface_rules.preferred_hkl_variant_suffix,
            "211_coverage_basis": "211 step-edge row",
            "211_geometry_policy": "all modifier atoms exclusively in uppermost step-edge row; HDF coordinates required",
            "211_geometry_method": "uppermost_capacity_sites_along_surface_normal_v1",
        },
        "rows": {
            "input": int(len(source)),
            "references": int(len(references)),
            "oxide_buffered_mu_scan": int(len(scan)),
            **included_counts,
            "exclusion_ledger": int(len(ledger)),
        },
        "excluded_rows": excluded_counts,
        "included_211_hk_rows": int(surface_paths.str.contains("/slabs/211_hk/", regex=False).sum()),
        "included_211_plain_rows": int(surface_paths.str.contains("/slabs/211/", regex=False).sum()),
        "excluded_211_plain_rows": int(
            (
                surface_audit_paths.str.contains("/slabs/211/", regex=False)
                & surface_audit["status"].eq("excluded")
            ).sum()
        ),
        "columns": {
            "used": sorted(set(required) | {"record_kind", "workflow_facet"}),
            "added": sorted(set(_energy_input_added_columns(system)) | {gibbs_column}),
            "modified": [],
        },
        "references": reference_values,
    }
    if surface_rules.drop_unqualified_hkl_when_preferred_variant_present and metadata["included_211_plain_rows"]:
        raise ValueError(
            f"{system.label} surface asset contains superseded /slabs/211/ rows despite a preferred 211_hk family"
        )
    return OxideBufferedInputAssets(references, scan, bulk, surface, adsorption, ledger, metadata)


def _surface_comparability_rules(
    comparability_rules: SurfaceAlloyComparabilityRules | Mapping[str, object] | None,
    fmax_threshold_eV_per_A: float,
) -> SurfaceAlloyComparabilityRules:
    rules = SurfaceAlloyComparabilityRules.from_mapping(comparability_rules)
    return replace(rules, max_fmax=min(float(rules.max_fmax), float(fmax_threshold_eV_per_A)))


def _prepare_frame(frame: pd.DataFrame, *, temperature_K: float, gibbs_column: str) -> pd.DataFrame:
    result = frame.copy().reset_index(drop=True)
    result.attrs = {}
    if "record_kind" not in result.columns or "workflow_facet" not in result.columns:
        result = add_workflow_classification(result)
    for element in DEFAULT_ELEMENT_COLUMNS:
        if element not in result.columns:
            result[element] = 0.0
        result[element] = pd.to_numeric(result[element], errors="coerce").fillna(0.0)
    for column in ("E", "fmax"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    for column in ("a", "b", "gamma"):
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    result["Area"] = _surface_area_from_cell(result)
    if gibbs_column not in result.columns:
        result = add_gibbs_free_energy(
            result,
            temperature=float(temperature_K),
            output_column=gibbs_column,
            expression_column=None,
        )
    result[gibbs_column] = pd.to_numeric(result[gibbs_column], errors="coerce")
    return result


def _reference_bundle(
    frame: pd.DataFrame,
    *,
    system: OxideBufferedSystem,
    temperature_K: float,
    gibbs_column: str,
    fmax_threshold: float,
) -> tuple[pd.DataFrame, dict[str, object]]:
    host_ref = _lowest_elemental_bulk_reference(frame, system.host, fmax_threshold=fmax_threshold)
    modifier_ref = _lowest_elemental_bulk_reference(frame, system.modifier, fmax_threshold=fmax_threshold)
    h2_ref = _gas_reference(frame, "H2", gibbs_column=gibbs_column)
    h2o_ref = _gas_reference(frame, "H2O", gibbs_column=gibbs_column)
    oxide_ref = _named_reference(frame, system.oxide_name, fmax_threshold=fmax_threshold)
    oxide_multiplier = _oxide_formula_multiplier(oxide_ref, system.oxide_formula_unit)
    host_e = float(host_ref["E"]) / float(host_ref[system.host])
    modifier_e = float(modifier_ref["E"]) / float(modifier_ref[system.modifier])
    h2_g = _finite_value(h2_ref, gibbs_column, f"H2 G at {temperature_K:g} K")
    h2o_g = _finite_value(h2o_ref, gibbs_column, f"H2O G at {temperature_K:g} K")
    oxygen_g = oxygen_reference_from_h2o_h2({"H2": h2_g, "H2O": h2o_g})
    oxygen_e = float(h2o_ref["E"]) - float(h2_ref["E"])
    oxide_e_per_formula = float(oxide_ref["E"]) / oxide_multiplier
    oxide_formation = oxide_e_per_formula
    for element, count in system.oxide_formula_unit.items():
        if element == system.modifier:
            oxide_formation -= float(count) * modifier_e
        elif element == "O":
            oxide_formation -= float(count) * oxygen_g
        else:
            raise ValueError(f"Unsupported oxide element {element!r} for {system.label}")
    values: dict[str, object] = {
        "temperature_K": float(temperature_K),
        "host_bulk_eV_per_atom": host_e,
        "modifier_bulk_eV_per_atom": modifier_e,
        "H2_eV": float(h2_ref["E"]),
        "H2O_eV": float(h2o_ref["E"]),
        f"H2_{gibbs_column}_eV": h2_g,
        f"H2O_{gibbs_column}_eV": h2o_g,
        "O_reference_eV_per_atom": oxygen_e,
        f"O_reference_{gibbs_column}_eV_per_atom": oxygen_g,
        "O_reference_G_or_E_500K_eV_per_atom": oxygen_g,
        "O_reference_energy_basis": f"{gibbs_column}_H2O_minus_H2",
        "oxide_eV_total": float(oxide_ref["E"]),
        "oxide_formula_multiplier": oxide_multiplier,
        "oxide_eV_per_formula": oxide_e_per_formula,
        "oxide_formation_eV_per_formula": oxide_formation,
    }
    rows = pd.DataFrame(
        [
            _reference_row("host_bulk", system.host, host_ref, gibbs_column=gibbs_column),
            _reference_row("modifier_bulk", system.modifier, modifier_ref, gibbs_column=gibbs_column),
            _reference_row("oxygen_basis_gas", "H2", h2_ref, gibbs_column=gibbs_column),
            _reference_row("oxygen_basis_gas", "H2O", h2o_ref, gibbs_column=gibbs_column),
            _reference_row("modifier_oxide", system.oxide_name, oxide_ref, gibbs_column=gibbs_column),
        ]
    )
    return rows, values


def _lowest_elemental_bulk_reference(frame: pd.DataFrame, element: str, *, fmax_threshold: float) -> pd.Series:
    kinds = frame["record_kind"].astype(str).eq("bulk")
    allowed = frame.apply(lambda row: set(positive_element_symbols(row)) == {element}, axis=1)
    candidates = frame.loc[kinds & allowed & frame["E"].notna() & frame["fmax"].le(fmax_threshold)].copy()
    if candidates.empty:
        raise ValueError(f"Missing converged elemental bulk reference for {element}")
    candidates["__e_per_atom"] = candidates["E"] / candidates[element].replace(0, np.nan)
    return candidates.sort_values(["__e_per_atom", "Name", "Path"], kind="stable").iloc[0]


def _gas_reference(frame: pd.DataFrame, species: str, *, gibbs_column: str) -> pd.Series:
    target_counts = {
        "H2": {"H": 2.0},
        "H2O": {"H": 2.0, "O": 1.0},
    }
    if species not in target_counts:
        raise ValueError(f"Unsupported gas reference species: {species}")
    names = frame["Name"].fillna("").astype(str)
    formulas = frame.get("Formula", pd.Series("", index=frame.index)).fillna("").astype(str)
    paths = frame.get("Path", pd.Series("", index=frame.index)).fillna("").astype(str)
    exact_composition = frame.apply(
        lambda row: {
            element: float(row.get(element, 0.0) or 0.0)
            for element in DEFAULT_ELEMENT_COLUMNS
            if float(row.get(element, 0.0) or 0.0) > 0.0
        }
        == target_counts[species],
        axis=1,
    )
    candidates = frame.loc[
        frame["record_kind"].astype(str).eq("gas")
        & exact_composition
        & (
            names.eq(f"gasphases-{species}")
            | names.str.startswith(f"gasphases-{species}-")
            | paths.str.contains(f"/gasphases/{species}", regex=False)
            | formulas.eq(species)
        )
        & frame["E"].notna()
        & frame[gibbs_column].notna()
    ].copy()
    if candidates.empty:
        raise ValueError(f"Missing materialized gas reference with E and {gibbs_column}: {species}")
    candidate_names = candidates["Name"].fillna("").astype(str)
    candidate_paths = candidates["Path"].fillna("").astype(str).str.rstrip("/")
    canonical_suffix = f"/gasphases/{species}"
    candidates["__reference_priority"] = np.select(
        [
            candidate_names.eq(f"gasphases-{species}"),
            candidate_names.str.startswith(f"gasphases-{species}-")
            | candidate_paths.str.contains(f"{canonical_suffix}/", regex=False),
        ],
        [0, 1],
        default=2,
    )
    return candidates.sort_values(
        ["__reference_priority", gibbs_column, "Name", "Path"],
        kind="stable",
    ).iloc[0]


def _named_reference(frame: pd.DataFrame, name: str, *, fmax_threshold: float) -> pd.Series:
    candidates = frame.loc[
        frame["Name"].fillna("").astype(str).eq(name)
        & frame["E"].notna()
        & frame["fmax"].le(fmax_threshold)
    ].copy()
    if candidates.empty:
        raise ValueError(f"Missing converged materialized reference row: {name}")
    return candidates.sort_values(["E", "Name", "Path"], kind="stable").iloc[0]


def _select_bulk_rows(
    frame: pd.DataFrame,
    *,
    system: OxideBufferedSystem,
    fmax_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scope = frame["record_kind"].astype(str).eq("bulk")
    allowed = frame.apply(lambda row: set(positive_element_symbols(row)) <= {system.host, system.modifier}, axis=1)
    has_system = frame[system.host].gt(0) | frame[system.modifier].gt(0)
    quality = frame["E"].notna() & frame["fmax"].notna() & frame["fmax"].le(fmax_threshold)
    keep = scope & allowed & has_system & quality
    audit = _selection_audit(frame.loc[scope | (allowed & has_system)], keep, "bulk_formation_inputs")
    return frame.loc[keep].copy(), audit


def _select_surface_rows(
    frame: pd.DataFrame,
    *,
    system: OxideBufferedSystem,
    facets: Sequence[str],
    fmax_threshold: float,
    comparability_rules: SurfaceAlloyComparabilityRules | Mapping[str, object] | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = frame["Path"].fillna("").astype(str)
    kinds = frame["record_kind"].astype(str).eq("surface")
    facet_mask = frame["workflow_facet"].fillna("").astype(str).isin([str(value) for value in facets])
    system_path = paths.str.contains(f"/{system.host}/slabs/", regex=False)
    no_oxygen = frame["O"].abs().le(1e-12)
    surface_kind = paths.str.contains("/clean/", regex=False) | paths.str.contains(
        rf"/{system.modifier}\d*-surface/", regex=True
    )
    scope = kinds & facet_mask & system_path & no_oxygen & surface_kind
    scoped = frame.loc[scope].copy()
    rules = _surface_comparability_rules(comparability_rules, fmax_threshold)
    kept_parts: list[pd.DataFrame] = []
    audits: list[pd.DataFrame] = []
    for facet in facets:
        facet_rows = scoped.loc[scoped["workflow_facet"].fillna("").astype(str).eq(str(facet))].copy()
        if facet_rows.empty:
            continue
        facet_rows = materialize_surface_alloy_coverage_columns(
            facet_rows,
            host=system.host,
            modifier=system.modifier,
            hkl=str(facet),
            coverage_basis_column=rules.coverage_basis_column,
            step_edge_coverage_basis=rules.step_edge_coverage_basis,
        )
        kept, audit = filter_comparable_surface_alloy_rows(
            facet_rows,
            host=system.host,
            modifier=system.modifier,
            hkl=str(facet),
            rules=rules,
        )
        kept = kept.copy()
        kept.attrs = {}
        audit = audit.copy()
        audit.attrs = {}
        audit = audit.rename(columns={"drop_reasons": "reason"})
        audit["asset_table"] = "clean_surface_grand_potential_inputs"
        audit["status"] = audit["status"].map({"kept": "included", "dropped": "excluded"}).fillna(audit["status"])
        kept_parts.append(kept)
        audits.append(audit)
    kept = pd.concat(kept_parts, ignore_index=False, sort=False) if kept_parts else scoped.iloc[0:0].copy()
    audit = pd.concat(audits, ignore_index=True, sort=False) if audits else _empty_audit()
    return kept.reset_index(drop=True), audit


def _select_adsorption_rows(
    frame: pd.DataFrame,
    *,
    system: OxideBufferedSystem,
    facets: Sequence[str],
    fmax_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = frame["Path"].fillna("").astype(str)
    scope = (
        frame["record_kind"].astype(str).eq("adsorbed_surface")
        & paths.str.contains(f"/{system.host}/slabs/", regex=False)
        & frame["workflow_facet"].fillna("").astype(str).isin([str(value) for value in facets])
    )
    quality = frame["E"].notna() & frame["fmax"].notna() & frame["fmax"].le(fmax_threshold)
    if "surface_ref_status" in frame.columns:
        quality &= frame["surface_ref_status"].fillna("").astype(str).isin(("matched", "ok", "assigned"))
    keep = scope & quality
    audit = _selection_audit(frame.loc[scope], keep, "adsorption_grand_potential_inputs")
    return frame.loc[keep].copy(), audit


def _selection_audit(frame: pd.DataFrame, keep_mask: pd.Series, asset_table: str) -> pd.DataFrame:
    keep = keep_mask.reindex(frame.index, fill_value=False)
    rows = pd.DataFrame(
        {
            "row_index": frame.index,
            "Name": frame.get("Name", pd.Series("", index=frame.index)).fillna("").astype(str),
            "Path": frame.get("Path", pd.Series("", index=frame.index)).fillna("").astype(str),
            "asset_table": asset_table,
            "status": np.where(keep, "included", "excluded"),
            "reason": np.where(keep, "", "outside_system_scope_or_quality_gate"),
        }
    )
    return rows.reset_index(drop=True)


def _empty_audit() -> pd.DataFrame:
    return pd.DataFrame(columns=("row_index", "Name", "Path", "asset_table", "status", "reason"))


def _decorate_energy_inputs(
    frame: pd.DataFrame,
    *,
    system: OxideBufferedSystem,
    row_class: str,
    references: Mapping[str, object],
) -> pd.DataFrame:
    result = frame.copy()
    result["system"] = system.label
    result["workflow_class"] = row_class
    result["host"] = system.host
    result["modifier"] = system.modifier
    result["oxide_reference"] = system.oxide_name
    for column in (
        "host_bulk_eV_per_atom",
        "modifier_bulk_eV_per_atom",
        "O_reference_eV_per_atom",
        "O_reference_G_or_E_500K_eV_per_atom",
        "O_reference_energy_basis",
        "oxide_formation_eV_per_formula",
    ):
        result[column] = references[column]
    result["n_host"] = result[system.host]
    result["n_modifier"] = result[system.modifier]
    result["n_O"] = result["O"]
    result["n_host_modifier"] = result["n_host"] + result["n_modifier"]
    result["modifier_fraction"] = result["n_modifier"] / result["n_host_modifier"].replace(0, np.nan)
    result["energy_minus_elemental_refs_eV"] = (
        result["E"]
        - result["n_host"] * float(references["host_bulk_eV_per_atom"])
        - result["n_modifier"] * float(references["modifier_bulk_eV_per_atom"])
        - result["n_O"] * float(references["O_reference_G_or_E_500K_eV_per_atom"])
    )
    result["energy_minus_elemental_refs_per_host_modifier_atom_eV"] = (
        result["energy_minus_elemental_refs_eV"] / result["n_host_modifier"].replace(0, np.nan)
    )
    unit = system.oxide_formula_unit
    a_modifier = int(unit[system.modifier])
    b_oxygen = int(unit["O"])
    result[f"dmu_{system.modifier}_from_dmu_O_formula"] = (
        f"(dE_f({system.oxide_name}) - {b_oxygen} * dmu_O) / {a_modifier}"
    )
    return result.reset_index(drop=True)


def _surface_area_from_cell(frame: pd.DataFrame) -> pd.Series:
    existing = pd.to_numeric(
        frame["Area"] if "Area" in frame.columns else pd.Series(np.nan, index=frame.index),
        errors="coerce",
    )
    a = pd.to_numeric(frame.get("a", pd.Series(np.nan, index=frame.index)), errors="coerce")
    b = pd.to_numeric(frame.get("b", pd.Series(np.nan, index=frame.index)), errors="coerce")
    gamma = pd.to_numeric(frame.get("gamma", pd.Series(np.nan, index=frame.index)), errors="coerce")
    computed = a * b * np.sin(np.deg2rad(gamma))
    computed = computed.where(np.isfinite(computed) & computed.gt(0.0), np.nan)
    return existing.where(np.isfinite(existing) & existing.gt(0.0), computed)


def _chemical_potential_scan(
    system: OxideBufferedSystem,
    references: Mapping[str, object],
    *,
    points: int,
) -> pd.DataFrame:
    a_modifier = float(system.oxide_formula_unit[system.modifier])
    b_oxygen = float(system.oxide_formula_unit["O"])
    formation = float(references["oxide_formation_eV_per_formula"])
    dmu_o = np.linspace(formation / b_oxygen, 0.0, points)
    dmu_modifier = (formation - b_oxygen * dmu_o) / a_modifier
    return pd.DataFrame(
        {
            "dmu_O_eV": dmu_o,
            f"dmu_{system.modifier}_eV": dmu_modifier,
            "allowed": (dmu_o <= 0.0) & (dmu_modifier <= 1e-10),
            "metal_rich_boundary": np.isclose(dmu_modifier, 0.0),
            "oxygen_rich_boundary": np.isclose(dmu_o, 0.0),
            "constraint": (
                f"{int(a_modifier)} dmu_{system.modifier} + {int(b_oxygen)} dmu_O "
                f"= dE_f({system.oxide_name})"
            ),
        }
    )


def _reference_row(role: str, species: str, row: pd.Series, *, gibbs_column: str) -> dict[str, object]:
    return {
        "reference_role": role,
        "reference_species": species,
        "Name": row.get("Name"),
        "Formula": row.get("Formula"),
        "Path": row.get("Path"),
        "source_hdf": row.get("source_hdf"),
        "source_row": row.get("source_row"),
        "record_kind": row.get("record_kind"),
        "E": _safe_float(row.get("E")),
        gibbs_column: _safe_float(row.get(gibbs_column)),
        "fmax": _safe_float(row.get("fmax")),
            **{element: _safe_float(row.get(element, 0.0)) for element in DEFAULT_ELEMENT_COLUMNS},
    }


def _oxide_formula_multiplier(row: pd.Series, formula_unit: Mapping[str, int]) -> float:
    values = [float(row[element]) / int(count) for element, count in formula_unit.items()]
    if not values or not np.allclose(values, values[0]):
        raise ValueError(f"Oxide row {row.get('Name')} is inconsistent with {dict(formula_unit)}: {values}")
    return float(values[0])


def _finite_value(row: pd.Series, column: str, label: str) -> float:
    value = pd.to_numeric(row.get(column), errors="coerce")
    if pd.isna(value) or not np.isfinite(float(value)):
        raise ValueError(f"Missing materialized {label} in row {row.get('Name')}")
    return float(value)


def _safe_float(value: object) -> float | None:
    numeric = pd.to_numeric(value, errors="coerce")
    return float(numeric) if pd.notna(numeric) and np.isfinite(float(numeric)) else None


def _energy_input_added_columns(system: OxideBufferedSystem) -> list[str]:
    return [
        "system",
        "workflow_class",
        "host",
        "modifier",
        "oxide_reference",
        "Area",
        "n_host",
        "n_modifier",
        "n_O",
        "n_host_modifier",
        "modifier_fraction",
        "energy_minus_elemental_refs_eV",
        "energy_minus_elemental_refs_per_host_modifier_atom_eV",
        f"dmu_{system.modifier}_from_dmu_O_formula",
    ]


def _gibbs_column_name(temperature_K: float) -> str:
    rounded = round(float(temperature_K))
    if abs(float(temperature_K) - rounded) < 1e-9:
        return f"G_{int(rounded)}K"
    token = f"{float(temperature_K):g}".replace(".", "p")
    return f"G_{token}K"
