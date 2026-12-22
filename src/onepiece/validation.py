from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


Applicability = Callable[[pd.DataFrame], pd.Series]


@dataclass(frozen=True, slots=True)
class NumericBoundaryRule:
    rule_id: str
    lower: float | None = None
    upper: float | None = None
    integer_required: bool = False
    rationale: str = ""
    applicability: Applicability | None = None
    ignored: bool = False


def validate_numeric_boundaries(
    tables: Mapping[str, pd.DataFrame],
    rules: Mapping[tuple[str, str], NumericBoundaryRule],
    *,
    identity_columns: tuple[str, ...] = ("Name", "calculation_name", "atom_index", "adsorbate", "record_kind"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate selected numeric columns and return active and ignored violations."""
    active: list[dict[str, Any]] = []
    ignored: list[dict[str, Any]] = []
    for table_name, frame in tables.items():
        for (rule_table, column), rule in rules.items():
            if rule_table != table_name or column not in frame.columns:
                continue
            values = pd.to_numeric(frame[column], errors="coerce")
            if rule.applicability is not None:
                values = values.where(rule.applicability(frame))
            finite = values.notna() & np.isfinite(values)
            mask = pd.Series(False, index=frame.index)
            reason = pd.Series("", index=frame.index, dtype=object)
            if rule.lower is not None:
                low = finite & values.lt(rule.lower)
                mask |= low
                reason.loc[low] = "below_lower_bound"
            if rule.upper is not None:
                high = finite & values.gt(rule.upper)
                mask |= high
                reason.loc[high] = "above_upper_bound"
            if rule.integer_required:
                non_integer = finite & values.sub(values.round()).abs().gt(1e-9)
                mask |= non_integer
                reason.loc[non_integer] = reason.loc[non_integer].where(
                    reason.loc[non_integer].ne(""),
                    "not_integer",
                )
            target = ignored if rule.ignored else active
            for row_position in np.flatnonzero(mask.to_numpy()):
                row = frame.iloc[int(row_position)]
                target.append(
                    {
                        "table": table_name,
                        "row_index": int(row_position),
                        "row_label": _row_label(row, identity_columns),
                        "column": column,
                        "value": float(values.iloc[int(row_position)]),
                        "lower": rule.lower,
                        "upper": rule.upper,
                        "integer_required": rule.integer_required,
                        "violation_reason": reason.iloc[int(row_position)],
                        "rule_id": rule.rule_id,
                        "rationale": rule.rationale,
                    }
                )
    return pd.DataFrame(active), pd.DataFrame(ignored)


def summarize_violations(violations: pd.DataFrame) -> pd.DataFrame:
    if violations.empty:
        return pd.DataFrame(columns=["table", "column", "rule_id", "violation_count"])
    return (
        violations.groupby(["table", "column", "rule_id"], dropna=False)
        .size()
        .reset_index(name="violation_count")
        .sort_values(["violation_count", "table", "column"], ascending=[False, True, True])
    )


def build_atom_level_validation_report(
    *,
    atom_reference_map: pd.DataFrame | None = None,
    atom_reference_deltas: pd.DataFrame | None = None,
    atom_reference_delta_summary: pd.DataFrame | None = None,
    gas_reference_stats: pd.DataFrame | None = None,
    charge_balance_residuals: pd.DataFrame | None = None,
    top_n: int = 50,
    charge_balance_tolerance_e: float = 1e-6,
) -> dict[str, pd.DataFrame]:
    """Build ranked atom-level validation tables from atom-reference exports.

    The function is intentionally table-oriented: callers can pass the cached
    outputs from :mod:`onepiece.atom_tables` or equivalent CSV-loaded frames,
    and receive deterministic report tables suitable for writing as CSVs.
    """

    reports: dict[str, pd.DataFrame] = {}
    reports["largest_mapping_issues"] = largest_atom_mapping_issues(atom_reference_map, top_n=top_n)
    reports["largest_charge_deltas"] = largest_atom_charge_deltas(atom_reference_deltas, top_n=top_n)
    reports["gas_reference_coverage"] = gas_reference_coverage_report(gas_reference_stats)
    reports["duplicate_element_diagnostics"] = duplicate_element_diagnostics(gas_reference_stats)
    reports["charge_balance_residuals"] = charge_balance_residual_report(
        charge_balance_residuals
        if charge_balance_residuals is not None and not charge_balance_residuals.empty
        else atom_reference_delta_summary,
        top_n=top_n,
        tolerance_e=charge_balance_tolerance_e,
    )
    reports["atom_validation_summary"] = atom_validation_summary(reports)
    return reports


def largest_atom_mapping_issues(
    atom_reference_map: pd.DataFrame | None,
    *,
    top_n: int = 50,
) -> pd.DataFrame:
    """Return mapping issue groups ranked by affected atom count."""

    columns = [
        "mapping_status",
        "mapping_issue",
        "record_kind",
        "adsorbate",
        "reference_kind",
        "n_atoms_with_issue",
        "n_calculations",
        "example_calculation_name",
        "example_reference_name",
    ]
    if atom_reference_map is None or atom_reference_map.empty:
        return pd.DataFrame(columns=columns)

    frame = _reset_index_if_named(atom_reference_map)
    if "mapping_status" not in frame.columns:
        return pd.DataFrame(columns=columns)
    status = frame["mapping_status"].fillna("").astype(str)
    issue_rows = frame[status.ne("ok") & status.ne("")]
    if issue_rows.empty:
        return pd.DataFrame(columns=columns)

    group_columns = [column for column in ["mapping_status", "mapping_issue", "record_kind", "adsorbate", "reference_kind"] if column in issue_rows.columns]
    grouped = (
        issue_rows.groupby(group_columns, dropna=False)
        .agg(
            n_atoms_with_issue=("mapping_status", "size"),
            n_calculations=("calculation_name", "nunique") if "calculation_name" in issue_rows.columns else ("mapping_status", "size"),
            example_calculation_name=("calculation_name", "first") if "calculation_name" in issue_rows.columns else ("mapping_status", "first"),
            example_reference_name=("reference_name", "first") if "reference_name" in issue_rows.columns else ("mapping_status", "first"),
        )
        .reset_index()
    )
    return _ordered_columns(
        grouped.sort_values(["n_atoms_with_issue", *group_columns], ascending=[False, *([True] * len(group_columns))]).head(top_n),
        columns,
    )


def largest_atom_charge_deltas(
    atom_reference_deltas: pd.DataFrame | None,
    *,
    top_n: int = 50,
) -> pd.DataFrame:
    """Return per-atom charge deltas ranked by absolute magnitude."""

    columns = [
        "calculation_name",
        "atom_index",
        "element",
        "record_kind",
        "adsorbate",
        "surface_ref_name",
        "atom_role",
        "reference_kind",
        "reference_name",
        "mapping_status",
        "atomic_charge_e",
        "reference_atomic_charge_e",
        "delta_atomic_charge_vs_ref_e",
        "abs_delta_atomic_charge_vs_ref_e",
        "charge_quality_status",
        "charge_quality_issue",
    ]
    if atom_reference_deltas is None or atom_reference_deltas.empty:
        return pd.DataFrame(columns=columns)

    frame = _reset_index_if_named(atom_reference_deltas)
    if "delta_atomic_charge_vs_ref_e" not in frame.columns:
        return pd.DataFrame(columns=columns)
    prepared = frame.copy()
    prepared["delta_atomic_charge_vs_ref_e"] = pd.to_numeric(prepared["delta_atomic_charge_vs_ref_e"], errors="coerce")
    prepared = prepared[prepared["delta_atomic_charge_vs_ref_e"].notna() & np.isfinite(prepared["delta_atomic_charge_vs_ref_e"])]
    if prepared.empty:
        return pd.DataFrame(columns=columns)
    prepared["abs_delta_atomic_charge_vs_ref_e"] = prepared["delta_atomic_charge_vs_ref_e"].abs()
    prepared = prepared.sort_values(
        ["abs_delta_atomic_charge_vs_ref_e", "calculation_name", "atom_index"],
        ascending=[False, True, True],
    )
    return _ordered_columns(prepared.head(top_n), columns)


def gas_reference_coverage_report(gas_reference_stats: pd.DataFrame | None) -> pd.DataFrame:
    """Summarize gas-reference availability and element coverage by adsorbate."""

    columns = [
        "adsorbate",
        "gas_reference_name",
        "gas_reference_statuses",
        "covered_elements",
        "n_elements",
        "n_problem_elements",
        "n_duplicate_element_types",
        "max_atoms_per_element",
        "coverage_status",
    ]
    if gas_reference_stats is None or gas_reference_stats.empty:
        return pd.DataFrame(columns=columns)

    frame = _reset_index_if_named(gas_reference_stats)
    if "adsorbate" not in frame.columns:
        return pd.DataFrame(columns=columns)
    if "gas_reference_status" not in frame.columns:
        frame["gas_reference_status"] = ""
    if "n_gas_atoms_element" not in frame.columns:
        frame["n_gas_atoms_element"] = np.nan

    rows: list[dict[str, object]] = []
    for adsorbate, group in frame.groupby("adsorbate", dropna=False):
        statuses = sorted({str(value) for value in group["gas_reference_status"].dropna() if str(value)})
        n_atoms = pd.to_numeric(group["n_gas_atoms_element"], errors="coerce")
        problem_mask = group["gas_reference_status"].fillna("").astype(str).ne("ok")
        duplicate_mask = n_atoms.gt(1)
        rows.append(
            {
                "adsorbate": adsorbate,
                "gas_reference_name": _join_unique(group.get("gas_reference_name", pd.Series(dtype=object))),
                "gas_reference_statuses": "; ".join(statuses),
                "covered_elements": _join_unique(group.get("element", pd.Series(dtype=object))),
                "n_elements": int(group["element"].nunique()) if "element" in group.columns else int(len(group)),
                "n_problem_elements": int(problem_mask.sum()),
                "n_duplicate_element_types": int(duplicate_mask.sum()),
                "max_atoms_per_element": float(n_atoms.max()) if n_atoms.notna().any() else np.nan,
                "coverage_status": "ok" if not problem_mask.any() else "review",
            }
        )
    return pd.DataFrame(rows, columns=columns).sort_values(["coverage_status", "adsorbate"], ascending=[False, True])


def duplicate_element_diagnostics(gas_reference_stats: pd.DataFrame | None) -> pd.DataFrame:
    """Return gas-reference elements whose duplicate atoms are averaged."""

    columns = [
        "adsorbate",
        "element",
        "gas_reference_name",
        "n_gas_atoms_element",
        "gas_reference_status",
        "gas_atomic_charge_min_e",
        "gas_atomic_charge_max_e",
        "gas_atomic_charge_std_e",
        "gas_atomic_charge_range_e",
        "diagnostic",
    ]
    if gas_reference_stats is None or gas_reference_stats.empty:
        return pd.DataFrame(columns=columns)

    frame = _reset_index_if_named(gas_reference_stats)
    if "n_gas_atoms_element" not in frame.columns:
        return pd.DataFrame(columns=columns)
    prepared = frame.copy()
    prepared["n_gas_atoms_element"] = pd.to_numeric(prepared["n_gas_atoms_element"], errors="coerce")
    prepared = prepared[prepared["n_gas_atoms_element"].gt(1)]
    if prepared.empty:
        return pd.DataFrame(columns=columns)
    min_charge = pd.to_numeric(prepared.get("gas_atomic_charge_min_e"), errors="coerce")
    max_charge = pd.to_numeric(prepared.get("gas_atomic_charge_max_e"), errors="coerce")
    prepared["gas_atomic_charge_range_e"] = max_charge - min_charge
    prepared["diagnostic"] = np.where(
        prepared["gas_atomic_charge_range_e"].abs().gt(0.5),
        "duplicate_element_large_charge_spread",
        "duplicate_element_mean_reference",
    )
    prepared = prepared.sort_values(
        ["gas_atomic_charge_range_e", "adsorbate", "element"],
        ascending=[False, True, True],
    )
    return _ordered_columns(prepared, columns)


def charge_balance_residual_report(
    residual_source: pd.DataFrame | None,
    *,
    top_n: int = 50,
    tolerance_e: float = 1e-6,
) -> pd.DataFrame:
    """Return charge-balance residuals ranked by absolute residual."""

    output_columns = [
        "Name",
        "record_kind",
        "adsorbate",
        "surface_ref_name",
        "charge_quality_status",
        "charge_quality_issue",
        "adsorbate_charge_delta_sum_e",
        "surface_charge_delta_sum_e",
        "charge_delta_balance_residual_e",
        "absolute_charge_delta_balance_residual_e",
        "residual_status",
    ]
    if residual_source is None or residual_source.empty:
        return pd.DataFrame(columns=output_columns)

    frame = _reset_index_if_named(residual_source).copy()
    residual_column = _first_existing_column(
        frame,
        (
            "absolute_charge_delta_balance_residual_e",
            "charge_delta_balance_residual_e",
            "charge_balance_residual_e",
        ),
    )
    if residual_column is None:
        return pd.DataFrame(columns=output_columns)
    residuals = pd.to_numeric(frame[residual_column], errors="coerce")
    if residual_column.startswith("absolute_"):
        frame["absolute_charge_delta_balance_residual_e"] = residuals.abs()
        if "charge_delta_balance_residual_e" not in frame.columns:
            frame["charge_delta_balance_residual_e"] = np.nan
    else:
        canonical = "charge_delta_balance_residual_e"
        if residual_column == "charge_balance_residual_e":
            canonical = "charge_balance_residual_e"
        frame["charge_delta_balance_residual_e"] = residuals if canonical == "charge_delta_balance_residual_e" else frame.get("charge_delta_balance_residual_e", residuals)
        frame["absolute_charge_delta_balance_residual_e"] = residuals.abs()
    frame = frame[frame["absolute_charge_delta_balance_residual_e"].notna()]
    if frame.empty:
        return pd.DataFrame(columns=output_columns)
    frame["residual_status"] = np.where(
        frame["absolute_charge_delta_balance_residual_e"].gt(float(tolerance_e)),
        "review",
        "ok",
    )
    frame = frame.sort_values(
        ["absolute_charge_delta_balance_residual_e", "Name"],
        ascending=[False, True],
    ).head(top_n)
    return _ordered_columns(frame, output_columns)


def atom_validation_summary(report_tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarize report table sizes and review counts."""

    rows: list[dict[str, object]] = []
    for table_name, table in report_tables.items():
        frame = pd.DataFrame(table)
        review_count = 0
        if table_name == "largest_mapping_issues" and "n_atoms_with_issue" in frame.columns:
            review_count = int(pd.to_numeric(frame["n_atoms_with_issue"], errors="coerce").fillna(0).sum())
        elif table_name == "largest_charge_deltas":
            review_count = int(len(frame))
        elif "residual_status" in frame.columns:
            review_count = int(frame["residual_status"].fillna("").astype(str).eq("review").sum())
        elif "coverage_status" in frame.columns:
            review_count = int(frame["coverage_status"].fillna("").astype(str).ne("ok").sum())
        elif "diagnostic" in frame.columns:
            review_count = int(len(frame))
        rows.append(
            {
                "report_table": table_name,
                "rows": int(len(frame)),
                "review_count": review_count,
            }
        )
    return pd.DataFrame(rows, columns=["report_table", "rows", "review_count"])


def build_numeric_violation_followups(
    violations: pd.DataFrame,
    *,
    source_tables: Mapping[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Enrich numeric boundary violations with row context and audit guidance."""

    output_columns = [
        "table",
        "row_index",
        "Name",
        "column",
        "value",
        "violation_reason",
        "rule_id",
        "diagnosis",
        "recommended_action",
        "scope_decision",
        "Path",
        "record_kind",
        "adsorbate",
        "surface_ref_name",
        "fmax",
        "input_parameter_source",
        "input_parameters_json",
        "frequency_source_file",
        "frequencies_cm1",
        "entropy_source_file",
        "surface_ref_E",
        "delta_E_to_surface_eV",
    ]
    if violations.empty:
        return pd.DataFrame(columns=output_columns)

    source_tables = source_tables or {}
    rows: list[dict[str, object]] = []
    for _, violation in violations.iterrows():
        table_name = str(violation.get("table", ""))
        row_index = violation.get("row_index")
        row_context = _source_row_context(source_tables.get(table_name), row_index, _name_from_row_label(violation.get("row_label")))
        record = {column: row_context.get(column, np.nan) for column in output_columns}
        for column in ["table", "row_index", "column", "value", "violation_reason", "rule_id"]:
            record[column] = violation.get(column, record.get(column, np.nan))
        record["Name"] = row_context.get("Name", _name_from_row_label(violation.get("row_label")))
        guidance = _numeric_violation_guidance(record)
        record.update(guidance)
        rows.append(record)

    result = pd.DataFrame(rows)
    return _ordered_columns(result, output_columns)


def surface_oxide_reference_diagnostics(
    candidates: pd.DataFrame,
    *,
    exact_modifier_to_oxygen_ratio: float = 1.0,
) -> pd.DataFrame:
    """Summarize whether exact surface-oxide references are available by system."""

    columns = [
        "system",
        "host",
        "modifier",
        "candidate_count",
        "readable_candidate_count",
        "exact_candidate_count",
        "selected_candidate_path",
        "selected_status",
        "selected_exact_MO_stoichiometry",
        "selected_n_modifier",
        "selected_n_O",
        "selected_formation_eV_per_modifier",
        "selection_reason",
        "reference_resolution_status",
    ]
    if candidates.empty:
        return pd.DataFrame(columns=columns)

    frame = candidates.copy()
    for column in ["n_modifier", "n_O", "surface_reference_formation_eV_per_modifier"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "exact_MO_stoichiometry" not in frame.columns and {"n_modifier", "n_O"} <= set(frame.columns):
        ratio_ok = frame["n_modifier"].gt(0) & frame["n_O"].gt(0) & frame["n_O"].div(frame["n_modifier"]).sub(float(exact_modifier_to_oxygen_ratio)).abs().le(1e-12)
        frame["exact_MO_stoichiometry"] = ratio_ok
    rows: list[dict[str, object]] = []
    for system, group in frame.groupby("system", dropna=False):
        selected = group[group.get("selected", pd.Series(False, index=group.index)).astype(bool)]
        selected_row = selected.iloc[0] if not selected.empty else group.iloc[0]
        ok_mask = group.get("status", pd.Series("", index=group.index)).fillna("").astype(str).eq("ok")
        exact_mask = group.get("exact_MO_stoichiometry", pd.Series(False, index=group.index)).astype(bool)
        selected_exact = bool(selected_row.get("exact_MO_stoichiometry", False))
        if exact_mask.any():
            status = "exact_reference_available"
        elif ok_mask.any():
            status = "exact_reference_missing_fallback_selected" if bool(selected_row.get("selected", False)) else "exact_reference_missing_candidate_available"
        else:
            status = "no_readable_surface_oxide_reference"
        rows.append(
            {
                "system": system,
                "host": selected_row.get("host", ""),
                "modifier": selected_row.get("modifier", ""),
                "candidate_count": int(len(group)),
                "readable_candidate_count": int(ok_mask.sum()),
                "exact_candidate_count": int(exact_mask.sum()),
                "selected_candidate_path": selected_row.get("candidate_path", ""),
                "selected_status": selected_row.get("status", ""),
                "selected_exact_MO_stoichiometry": selected_exact,
                "selected_n_modifier": selected_row.get("n_modifier", np.nan),
                "selected_n_O": selected_row.get("n_O", np.nan),
                "selected_formation_eV_per_modifier": selected_row.get("surface_reference_formation_eV_per_modifier", np.nan),
                "selection_reason": selected_row.get("selection_reason", ""),
                "reference_resolution_status": status,
            }
        )
    return pd.DataFrame(rows, columns=columns).sort_values("system")


def build_stable_surface_pathway_join(
    stable_summaries: Mapping[str, pd.DataFrame] | pd.DataFrame,
    facet_profile_summaries: Mapping[str, pd.DataFrame] | pd.DataFrame,
    *,
    top_reaction_state_candidates: Mapping[str, pd.DataFrame] | pd.DataFrame | None = None,
    pathway_state_coverage: Mapping[str, pd.DataFrame] | pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Join stable phase summaries to CO2-to-methanol pathway evidence."""

    stable = _combine_system_frames(stable_summaries)
    profiles = _combine_system_frames(facet_profile_summaries)
    top_states = _combine_system_frames(top_reaction_state_candidates) if top_reaction_state_candidates is not None else pd.DataFrame()
    coverage = _combine_system_frames(pathway_state_coverage) if pathway_state_coverage is not None else pd.DataFrame()

    stable_summary = _stable_surface_summary(stable)
    profile_summary = _facet_profile_summary(profiles)
    top_summary = _top_reaction_summary(top_states)
    coverage_summary = _pathway_coverage_summary(coverage)

    joined = stable_summary.merge(profile_summary, on=["system", "surface_index"], how="outer")
    joined = joined.merge(top_summary, on=["system", "surface_index"], how="outer")
    joined = joined.merge(coverage_summary, on=["system", "surface_index"], how="outer")
    joined["evidence_join_status"] = np.select(
        [
            joined["dominant_stable_name"].notna() & joined["n_states"].notna(),
            joined["dominant_stable_name"].notna(),
            joined["n_states"].notna(),
        ],
        ["stable_surface_and_pathway", "stable_surface_only", "pathway_only"],
        default="missing",
    )
    sort_columns = [column for column in ["system", "surface_index"] if column in joined.columns]
    return joined.sort_values(sort_columns).reset_index(drop=True)


def _stable_surface_summary(stable: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "system",
        "surface_index",
        "stable_rows",
        "total_stable_percent",
        "oxygenated_stable_rows",
        "oxygenated_stable_percent",
        "dominant_stable_name",
        "dominant_stable_formula",
        "dominant_stable_percent",
        "dominant_T_min",
        "dominant_T_max",
        "dominant_x_min",
        "dominant_x_max",
        "dominant_min_energy",
    ]
    if stable.empty:
        return pd.DataFrame(columns=columns)
    frame = stable.copy()
    if "surface_index" not in frame.columns:
        frame["surface_index"] = frame.get("hkl", "").astype(str)
    frame["surface_index"] = frame["surface_index"].astype(str)
    rows: list[dict[str, object]] = []
    for keys, group in frame.groupby(["system", "surface_index"], dropna=False):
        system, surface_index = keys
        stable_percent = pd.to_numeric(group.get("stable_percent"), errors="coerce")
        dominant_index = stable_percent.fillna(-np.inf).idxmax() if stable_percent.notna().any() else group.index[0]
        dominant = group.loc[dominant_index]
        formulas = group.get("Formula", pd.Series("", index=group.index)).fillna("").astype(str)
        names = group.get("Name", pd.Series("", index=group.index)).fillna("").astype(str)
        oxygenated = formulas.str.contains("O", regex=False) | names.str.contains("O", regex=False)
        rows.append(
            {
                "system": system,
                "surface_index": surface_index,
                "stable_rows": int(len(group)),
                "total_stable_percent": float(stable_percent.sum(skipna=True)),
                "oxygenated_stable_rows": int(oxygenated.sum()),
                "oxygenated_stable_percent": float(stable_percent.where(oxygenated).sum(skipna=True)),
                "dominant_stable_name": dominant.get("Name", ""),
                "dominant_stable_formula": dominant.get("Formula", ""),
                "dominant_stable_percent": dominant.get("stable_percent", np.nan),
                "dominant_T_min": dominant.get("T_min", np.nan),
                "dominant_T_max": dominant.get("T_max", np.nan),
                "dominant_x_min": dominant.get("x_min", np.nan),
                "dominant_x_max": dominant.get("x_max", np.nan),
                "dominant_min_energy": dominant.get("min_energy", np.nan),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _facet_profile_summary(profiles: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "system",
        "surface_index",
        "n_states",
        "energy_span_eV",
        "max_state_energy_eV",
        "min_state_energy_eV",
        "has_CH3O_branch",
        "has_CO_branch",
    ]
    if profiles.empty:
        return pd.DataFrame(columns=columns)
    frame = profiles.copy()
    frame["surface_index"] = frame["surface_index"].astype(str)
    return _ordered_columns(frame, columns).drop_duplicates(["system", "surface_index"])


def _top_reaction_summary(top_states: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "system",
        "surface_index",
        "top_reaction_candidate_rows",
        "states_with_candidates",
        "min_CH3O_branch_eV",
        "min_CO_branch_eV",
        "min_reaction_energy_eV",
        "lowest_reaction_state",
        "lowest_reaction_name",
    ]
    if top_states.empty:
        return pd.DataFrame(columns=columns)
    frame = top_states.copy()
    if "surface_index" not in frame.columns or "reaction_energy_eV" not in frame.columns:
        return pd.DataFrame(columns=columns)
    frame["surface_index"] = frame["surface_index"].astype(str)
    frame["reaction_energy_eV"] = pd.to_numeric(frame["reaction_energy_eV"], errors="coerce")
    rows: list[dict[str, object]] = []
    for keys, group in frame.groupby(["system", "surface_index"], dropna=False):
        system, surface_index = keys
        energy = group["reaction_energy_eV"]
        min_index = energy.idxmin() if energy.notna().any() else group.index[0]
        lowest = group.loc[min_index]
        state_text = group.get("state", pd.Series("", index=group.index)).fillna("").astype(str)
        route_text = group.get("route_family", pd.Series("", index=group.index)).fillna("").astype(str)
        ch3o_mask = state_text.str.contains("CH3O", regex=False) | route_text.str.contains("methoxy", case=False, na=False)
        co_mask = state_text.str.contains("CO\\*", regex=True) | route_text.str.contains("CO branch", case=False, na=False)
        rows.append(
            {
                "system": system,
                "surface_index": surface_index,
                "top_reaction_candidate_rows": int(len(group)),
                "states_with_candidates": _join_unique(state_text),
                "min_CH3O_branch_eV": float(energy.where(ch3o_mask).min(skipna=True)) if energy.where(ch3o_mask).notna().any() else np.nan,
                "min_CO_branch_eV": float(energy.where(co_mask).min(skipna=True)) if energy.where(co_mask).notna().any() else np.nan,
                "min_reaction_energy_eV": float(energy.min(skipna=True)) if energy.notna().any() else np.nan,
                "lowest_reaction_state": lowest.get("state", ""),
                "lowest_reaction_name": lowest.get("Name", ""),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _pathway_coverage_summary(coverage: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "system",
        "surface_index",
        "covered_state_count",
        "pathway_state_count",
        "pathway_coverage_fraction",
    ]
    if coverage.empty:
        return pd.DataFrame(columns=columns)
    frame = coverage.copy()
    if "surface_index" not in frame.columns:
        return pd.DataFrame(columns=columns)
    if "system" not in frame.columns:
        frame["system"] = ""
    state_columns = [column for column in frame.columns if column not in {"system", "surface_index"}]
    for column in state_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0)
    frame["surface_index"] = frame["surface_index"].astype(str)
    frame["covered_state_count"] = frame[state_columns].gt(0).sum(axis=1) if state_columns else 0
    frame["pathway_state_count"] = len(state_columns)
    frame["pathway_coverage_fraction"] = (
        frame["covered_state_count"] / frame["pathway_state_count"] if state_columns else np.nan
    )
    return _ordered_columns(frame, columns).drop_duplicates(["system", "surface_index"])


def _row_label(row: pd.Series, identity_columns: tuple[str, ...]) -> str:
    parts = []
    for column in identity_columns:
        if column not in row.index:
            continue
        value = row.get(column)
        if _is_missing_scalar(value):
            continue
        text = str(value)
        if text:
            parts.append(f"{column}={text}")
    return "; ".join(parts)


def _is_missing_scalar(value: object) -> bool:
    if value is None:
        return True
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    if isinstance(missing, bool | np.bool_):
        return bool(missing)
    return False


def _reset_index_if_named(frame: pd.DataFrame) -> pd.DataFrame:
    if isinstance(frame.index, pd.MultiIndex) and any(name is not None for name in frame.index.names):
        return frame.reset_index()
    if frame.index.name is not None:
        return frame.reset_index()
    return frame.copy()


def _ordered_columns(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    result = frame.copy()
    for column in columns:
        if column not in result.columns:
            result[column] = np.nan
    return result.loc[:, list(columns)]


def _first_existing_column(frame: pd.DataFrame, columns: Sequence[str]) -> str | None:
    for column in columns:
        if column in frame.columns:
            return column
    return None


def _join_unique(values: Any) -> str:
    if not isinstance(values, pd.Series):
        values = pd.Series(values)
    clean = sorted({str(value) for value in values.dropna() if str(value)})
    return "; ".join(clean)


def _name_from_row_label(value: object) -> str:
    text = "" if value is None else str(value)
    match = re.search(r"(?:^|;\s*)Name=([^;]+)", text)
    return match.group(1) if match else ""


def _source_row_context(source: pd.DataFrame | None, row_index: object, name: str) -> dict[str, object]:
    if source is None or source.empty:
        return {"Name": name} if name else {}
    try:
        integer_index = int(row_index)
    except (TypeError, ValueError):
        integer_index = -1
    if 0 <= integer_index < len(source):
        row = source.iloc[integer_index]
        if not name or str(row.get("Name", "")) == name:
            return row.to_dict()
    if name and "Name" in source.columns:
        matches = source[source["Name"].astype(str).eq(name)]
        if not matches.empty:
            return matches.iloc[0].to_dict()
    return {"Name": name} if name else {}


def _numeric_violation_guidance(record: Mapping[str, object]) -> dict[str, str]:
    column = str(record.get("column", ""))
    name = str(record.get("Name", ""))
    if column == "input_ediff":
        return {
            "diagnosis": "Exported EDIFF is 10000.0 on test/sfc-forces rows; the rows are non-production convergence/force tests and fail ordinary convergence context.",
            "recommended_action": "Keep these rows outside thesis evidence tables, and only repair upstream INCAR parsing if the test calculations need to be retained.",
            "scope_decision": "exclude_test_calculation",
        }
    if column in {"highest_frequency_cm1", "co_stretch_candidate_cm1"}:
        return {
            "diagnosis": "A 5566.5 cm^-1 mode is outside the broad molecular/surface vibrational range for the mixed OH_CO slab.",
            "recommended_action": "Inspect the source frequency block before using the row for IR or thermochemistry; keep it flagged as a frequency outlier until manually confirmed.",
            "scope_decision": "manual_frequency_review",
        }
    if column == "S_rot":
        return {
            "diagnosis": "The CN gas row has a small negative rotational entropy, consistent with a thermochemistry parsing or numerical-sign artifact.",
            "recommended_action": "Reparse or manually validate the CN gas thermochemistry before allowing it as a strict positive-entropy reference.",
            "scope_decision": "manual_gas_thermo_review",
        }
    if column == "delta_E_to_surface_eV" or "XANES" in name:
        return {
            "diagnosis": "A XANES bulk descendant is being compared to a small bulk/surface reference, creating a cell-scale surface-relative energy that is not chemically comparable.",
            "recommended_action": "Classify XANES descendants outside surface-reference energy validation and keep them out of phase or adsorption candidate pools.",
            "scope_decision": "exclude_noncomparable_descendant",
        }
    return {
        "diagnosis": "Numeric boundary violation requires row-level review.",
        "recommended_action": "Inspect the source calculation and decide whether to fix parsing, exclude the row, or adjust the rule.",
        "scope_decision": "manual_review",
    }


def _combine_system_frames(frames: Mapping[str, pd.DataFrame] | pd.DataFrame | None) -> pd.DataFrame:
    if frames is None:
        return pd.DataFrame()
    if isinstance(frames, pd.DataFrame):
        return frames.copy()
    combined: list[pd.DataFrame] = []
    for system, frame in frames.items():
        if frame is None or frame.empty:
            continue
        prepared = frame.copy()
        if "system" not in prepared.columns:
            prepared["system"] = str(system)
        combined.append(prepared)
    if not combined:
        return pd.DataFrame()
    return pd.concat(combined, ignore_index=True, sort=False)
