"""Strict, provenance-rich tables for graph-ready adsorbate workspaces."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from onepiece.adsorption.formulas import formula_counts
from onepiece.adsorption.stoichiometry import add_adsorbate_natoms, extract_adsorbate_from_name
from onepiece.classification import add_workflow_classification
from onepiece.reference_tables import GAS_REFERENCE_COLUMNS, validate_reference_table
from onepiece.thermo import add_gibbs_free_energy

REACTION_STATES = (
    ("CO2*", ("CO2",), 1.0, 0.0, 0.0, "CO2 activation"),
    ("COOH*", ("COOH",), 1.0, 0.5, 0.0, "carboxyl"),
    ("HCOO*", ("HCOO",), 1.0, 0.5, 0.0, "formate"),
    ("HCOOH*", ("HCOOH", "HCOO_H"), 1.0, 1.0, 0.0, "formate"),
    ("HCO* + H2O(g)", ("HCO",), 1.0, 1.5, 1.0, "CO branch"),
    ("CO* + H2O(g)", ("CO",), 1.0, 1.0, 1.0, "CO branch"),
    ("H2COO*", ("H2COO",), 1.0, 1.0, 0.0, "C-O retained"),
    ("H2COOH*", ("H2COOH", "H2CO_OH"), 1.0, 1.5, 0.0, "C-O retained"),
    ("H2CO* + H2O(g)", ("H2CO",), 1.0, 2.0, 1.0, "formaldehyde"),
    ("CH3O* + H2O(g)", ("CH3O", "H3CO", "H2COH"), 1.0, 2.5, 1.0, "methoxy"),
    ("CH3OH* + H2O(g)", ("CH3OH", "H3COH"), 1.0, 3.0, 1.0, "methanol"),
    ("C* + 2 H2O(g)", ("C",), 1.0, 2.0, 2.0, "methane"),
    ("CH* + 2 H2O(g)", ("CH",), 1.0, 2.5, 2.0, "methane"),
    ("CH2* + 2 H2O(g)", ("CH2",), 1.0, 3.0, 2.0, "methane"),
    ("CH3* + 2 H2O(g)", ("CH3",), 1.0, 3.5, 2.0, "methane"),
)
GAS_SPECIES = ("CO2", "H2", "H2O", "CH3OH", "CO", "CH4")
SOLID_TERMS = ("E", "E_ZPE", "Cv_vib", "S_vib")
GAS_TERMS = ("E", "E_ZPE", "Cv_trans", "Cv_rot", "Cv_vib", "S_trans", "S_rot", "S_vib")
ADSORPTION_FREE_ENERGY_COLUMN = "adsorption_free_energy_per_adsorbate_eV"
ADSORPTION_FREE_ENERGY_REFERENCE = (
    "balanced pathway Gibbs energies at materialized temperature relative to CO2, H2, and H2O"
)


def prepare_complete_facet_bump_data(
    frame: pd.DataFrame,
    *,
    facet: str,
    systems: tuple[str, ...] | list[str] = ("Cu", "Ni", "CuGa", "CuZn", "NiGa", "NiZn"),
) -> pd.DataFrame:
    """Prepare one facet bump table using only mutually available states.

    Pure Cu and Ni calculations are pooled across all four-layer cell sizes.
    For each alloy, the surface-alloy percentage with the most calculations is
    selected; distinct-state coverage and then lower percentage break count
    ties. The lowest existing referenced free adsorption energy is retained for
    each system/state pair. Renderers receive this final table unchanged.
    """

    required = {
        "Name",
        "surface_ref_name",
        "reaction_state",
        "adsorbate",
        "fmax",
        ADSORPTION_FREE_ENERGY_COLUMN,
        "adsorption_free_energy_reference_scheme",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Facet bump preparation is missing columns: {missing}")
    schemes = frame["adsorption_free_energy_reference_scheme"].dropna().astype(str)
    unexpected = sorted(set(schemes).difference({ADSORPTION_FREE_ENERGY_REFERENCE}))
    if schemes.empty or unexpected:
        raise ValueError(
            "Facet bump preparation requires reference scheme "
            f"{ADSORPTION_FREE_ENERGY_REFERENCE!r}; found {sorted(set(schemes))!r}"
        )
    facet = str(facet)
    if facet not in {"100", "110", "111", "211"}:
        raise ValueError(f"Unsupported bump-chart facet: {facet!r}")

    result = pd.DataFrame(frame).copy()
    names = result["surface_ref_name"].astype(str)
    escaped_facet = re.escape(facet)
    pure_pattern = rf"^(Cu|Ni)-slabs-{escaped_facet}-clean-(\d+)x(\d+)x4$"
    alloy_pattern = (
        rf"^(Cu|Ni)-slabs-{escaped_facet}-(Ga|Zn)-surface-"
        rf"(\d+)x(\d+)x4-(\d+)(?:-|$)"
    )
    pure = names.str.extract(pure_pattern)
    alloy = names.str.extract(alloy_pattern)
    result["facet_bump_host"] = pure[0].fillna(alloy[0])
    result["facet_bump_modifier"] = alloy[1]
    result["facet_bump_n1"] = pd.to_numeric(pure[1].fillna(alloy[2]), errors="coerce")
    result["facet_bump_n2"] = pd.to_numeric(pure[2].fillna(alloy[3]), errors="coerce")
    result["facet_bump_modifier_count"] = pd.to_numeric(alloy[4], errors="coerce")
    result["facet_bump_system"] = result["facet_bump_host"].fillna("") + result[
        "facet_bump_modifier"
    ].fillna("")
    result["facet_bump_alloy_percent"] = (
        100.0
        * result["facet_bump_modifier_count"]
        / (result["facet_bump_n1"] * result["facet_bump_n2"])
    )
    systems = tuple(map(str, systems))
    allowed_systems = {"Cu", "Ni", "CuGa", "CuZn", "NiGa", "NiZn"}
    if not systems or len(set(systems)) != len(systems):
        raise ValueError("Facet bump systems must be a non-empty unique sequence")
    unsupported = sorted(set(systems).difference(allowed_systems))
    if unsupported:
        raise ValueError(f"Unsupported facet bump systems: {unsupported}")
    result = result.loc[
        result["facet_bump_system"].isin(systems)
        & ~names.str.contains("-bulk", case=False, regex=False, na=False)
    ].copy()
    result[ADSORPTION_FREE_ENERGY_COLUMN] = pd.to_numeric(
        result[ADSORPTION_FREE_ENERGY_COLUMN], errors="coerce"
    )
    result["fmax"] = pd.to_numeric(result["fmax"], errors="coerce")
    result = result.loc[result[ADSORPTION_FREE_ENERGY_COLUMN].notna()].copy()

    alloy_rows = result.loc[result["facet_bump_modifier"].notna()].copy()
    coverage = (
        alloy_rows.groupby(
            ["facet_bump_system", "facet_bump_alloy_percent"],
            as_index=False,
            dropna=False,
        )
        .agg(
            facet_bump_candidate_count=("Name", "size"),
            facet_bump_available_state_count=("reaction_state", "nunique"),
        )
        .sort_values(
            [
                "facet_bump_system",
                "facet_bump_candidate_count",
                "facet_bump_available_state_count",
                "facet_bump_alloy_percent",
            ],
            ascending=[True, False, False, True],
            kind="mergesort",
        )
        .drop_duplicates("facet_bump_system", keep="first")
    )
    selected_alloys = alloy_rows.merge(
        coverage,
        on=["facet_bump_system", "facet_bump_alloy_percent"],
        how="inner",
        validate="many_to_one",
    )
    pure_rows = result.loc[result["facet_bump_modifier"].isna()].copy()
    pure_counts = pure_rows.groupby("facet_bump_system", as_index=False).agg(
        facet_bump_candidate_count=("Name", "size"),
        facet_bump_available_state_count=("reaction_state", "nunique"),
    )
    pure_rows = pure_rows.merge(
        pure_counts, on="facet_bump_system", how="left", validate="many_to_one"
    )
    selected = pd.concat([pure_rows, selected_alloys], ignore_index=True, sort=False)
    present = set(selected["facet_bump_system"].dropna().astype(str))
    absent = sorted(set(systems).difference(present))
    if absent:
        raise ValueError(
            f"Facet {facet} cannot form the requested bump chart; missing systems: {absent}"
        )
    selected = (
        selected.sort_values(
            [
                "facet_bump_system",
                "reaction_state",
                ADSORPTION_FREE_ENERGY_COLUMN,
                "fmax",
                "Name",
            ],
            kind="mergesort",
            na_position="last",
        )
        .groupby(["facet_bump_system", "reaction_state"], sort=False, dropna=False)
        .head(1)
    )
    complete_states = (
        selected.groupby("reaction_state")["facet_bump_system"]
        .nunique()
        .loc[lambda values: values.eq(len(systems))]
        .index
    )
    selected = selected.loc[selected["reaction_state"].isin(complete_states)].copy()
    if selected.empty:
        raise ValueError(f"Facet {facet} has no adsorbate state shared by all six systems")
    order = {state[0]: position for position, state in enumerate(REACTION_STATES)}
    selected["state_order"] = selected["reaction_state"].map(order)
    selected["surface_label"] = selected["facet_bump_system"]
    alloy_mask = selected["facet_bump_modifier"].notna()
    selected.loc[alloy_mask, "surface_label"] = (
        selected.loc[alloy_mask, "facet_bump_system"]
        + " "
        + selected.loc[alloy_mask, "facet_bump_alloy_percent"].round(1).astype(str)
        + "% "
        + selected.loc[alloy_mask, "facet_bump_modifier"].astype(str)
    )
    return selected.sort_values(["state_order", "facet_bump_system"], kind="mergesort").reset_index(
        drop=True
    )


def add_alloy_comparison_metadata(frame: pd.DataFrame) -> pd.DataFrame:
    """Add concise labels and strict slab-geometry comparison keys."""
    result = frame.copy()
    metadata = result["surface_ref_name"].map(_alloy_surface_metadata)
    for column in (
        "hkl",
        "supercell",
        "alloy_type",
        "alloy_config",
        "modifier_pct",
        "geometry_key",
        "surface_label",
    ):
        result[column] = metadata.map(lambda values, key=column: values[key])
    result["calculation_label"] = result.apply(_calculation_label, axis=1)
    return result


def prepare_alloy_comparison(
    frame: pd.DataFrame,
    *,
    surfaces: list[str] | tuple[str, ...],
    reaction_state: str | None = None,
    maximum_surfaces: int = 4,
    allow_clean_surfaces: bool = False,
) -> pd.DataFrame:
    """Select one graph cohort and reject mixed slab geometries."""
    result = frame.loc[frame["surface_ref_name"].isin(list(surfaces))].copy()
    if reaction_state is not None:
        result = result.loc[result["reaction_state"].eq(reaction_state)].copy()
    surface_count = result["surface_ref_name"].nunique(dropna=False)
    if surface_count > int(maximum_surfaces):
        raise ValueError(
            f"Alloy comparisons allow at most {maximum_surfaces} surfaces; received {surface_count}"
        )
    geometry = result["geometry_key"].dropna().astype(str)
    if allow_clean_surfaces:
        geometry = geometry.map(
            lambda value: "|".join(value.split("|")[:2]) if len(value.split("|")) >= 2 else value
        )
    geometry_keys = geometry.unique()
    if len(geometry_keys) > 1:
        raise ValueError(
            "Alloy comparison mixes geometrically different slabs: "
            + ", ".join(map(str, geometry_keys))
        )
    return result


def prepare_alloy_adsorbate_bars(
    frame: pd.DataFrame,
    *,
    surfaces: list[str] | tuple[str, ...],
    maximum_surfaces: int = 4,
    minimum_surfaces_per_state: int = 2,
) -> pd.DataFrame:
    """Prepare one multi-intermediate bar table for a geometry cohort."""
    result = prepare_alloy_comparison(
        frame,
        surfaces=surfaces,
        maximum_surfaces=maximum_surfaces,
    )
    coverage = result.groupby("reaction_state")["surface_ref_name"].transform("nunique")
    return result.loc[coverage.ge(int(minimum_surfaces_per_state))].copy()


def prepare_adsorbate_calculation_bars(
    frame: pd.DataFrame,
    *,
    reaction_state: str,
    maximum_surfaces_per_panel: int = 4,
) -> pd.DataFrame:
    """Keep every valid calculation for one adsorbate in geometry-safe panels."""
    result = frame.loc[frame["reaction_state"].eq(reaction_state)].copy().reset_index(drop=True)
    result = result.sort_values(["geometry_key", "surface_label", "Name"], na_position="last")
    panel_values = pd.Series(index=result.index, dtype="object")
    for geometry_key, rows in result.groupby("geometry_key", sort=True, dropna=False):
        surfaces = sorted(rows["surface_ref_name"].astype(str).unique())
        batches = {
            surface: position // int(maximum_surfaces_per_panel) + 1
            for position, surface in enumerate(surfaces)
        }
        batch_count = max(batches.values(), default=1)
        for index, surface in rows["surface_ref_name"].astype(str).items():
            batch = batches[surface]
            suffix = f" · set {batch}/{batch_count}" if batch_count > 1 else ""
            panel_values.at[index] = f"{geometry_key}{suffix}"
    result["comparison_panel"] = panel_values
    panel_sizes = result.groupby("comparison_panel")["surface_ref_name"].nunique()
    if panel_sizes.gt(int(maximum_surfaces_per_panel)).any():
        raise ValueError("Adsorbate bar panel exceeds the surface comparison limit")
    return result


def _alloy_surface_metadata(name: object) -> dict[str, object]:
    text = str(name)
    facet_match = re.search(r"-slabs-([^-]+)-", text)
    cell_match = re.search(r"-(\d+x\d+x\d+)(?:-|$)", text)
    hkl = facet_match.group(1) if facet_match else "unknown"
    supercell = cell_match.group(1) if cell_match else "unknown"
    alloy_type = (
        "bulk"
        if "-bulk" in text
        else "clean"
        if "-clean-" in text
        else "surface"
        if "-surface-" in text
        else "other"
    )
    host = text.split("-", 1)[0]
    modifier = "Ga" if "-Ga-surface-" in text else "Zn" if "-Zn-surface-" in text else ""
    count_match = re.search(r"-surface-\d+x\d+x\d+-(\d+)(?:-(.*))?$", text)
    modifier_count = int(count_match.group(1)) if count_match and modifier else 0
    config = count_match.group(2) if count_match and count_match.group(2) else ""
    dimensions = [int(value) for value in supercell.split("x") if value.isdigit()]
    surface_sites = dimensions[0] * dimensions[1] if len(dimensions) == 3 else 0
    modifier_pct = 100.0 * modifier_count / surface_sites if modifier and surface_sites else np.nan
    percent = f"{modifier_pct:.0f}%" if pd.notna(modifier_pct) else ""
    label = f"{host}{modifier} {percent} {modifier}".strip() if modifier else text
    if config and config not in {"a"}:
        label += f" ({config})"
    geometry_key = f"{hkl}|{supercell}|{alloy_type}"
    return {
        "hkl": hkl,
        "supercell": supercell,
        "alloy_type": alloy_type,
        "alloy_config": config,
        "modifier_pct": modifier_pct,
        "geometry_key": geometry_key,
        "surface_label": label,
    }


def _calculation_label(row: pd.Series) -> str:
    name = str(row.get("Name", ""))
    reference = str(row.get("surface_ref_name", ""))
    suffix = name[len(reference) :].lstrip("-") if name.startswith(reference) else name
    return f"{row.get('surface_label', reference)} · {suffix}"


def classify_adsorbate_rows(frame: pd.DataFrame) -> pd.DataFrame:
    result = add_workflow_classification(frame)
    pathway_aliases = {alias for state in REACTION_STATES for alias in state[1]}
    ordered_aliases = sorted(pathway_aliases, key=len, reverse=True)
    alias_pattern = "|".join(re.escape(alias) for alias in ordered_aliases)
    matches = (
        result["Path"]
        .astype("string")
        .str.replace("\\", "/", regex=False)
        .str.extract(rf"(?:^|/)(?P<adsorbate>{alias_pattern})(?:/|$)", expand=True)["adsorbate"]
    )
    matched = matches.notna()
    result.loc[matched, "adsorbate"] = matches.loc[matched]
    result.loc[matched, "record_kind"] = "adsorbed_surface"
    source = result.get("source_row", pd.Series(range(len(result)), index=result.index))
    result["workspace_row_id"] = "source:" + pd.to_numeric(source, errors="raise").astype(
        "int64"
    ).astype(str)
    result["surface_id"] = (
        result["workflow_system"].astype(str) + " · " + result["workflow_facet"].astype(str)
    )
    return result


def assign_clean_surface_ancestors(frame: pd.DataFrame) -> pd.DataFrame:
    """Resolve each adsorbate to its unique nearest calculation ancestor."""
    result = frame.copy()
    surfaces = result.loc[
        result["record_kind"].eq("surface") & pd.to_numeric(result["E"], errors="coerce").notna()
    ].copy()
    surfaces["_normalized_path"] = surfaces["Path"].map(_path)
    by_path = {path: rows for path, rows in surfaces.groupby("_normalized_path") if path}
    output = []
    for _, row in result.iterrows():
        if row["record_kind"] == "surface":
            output.append((row["Name"], row["Path"], row["workspace_row_id"], "self", 1, "self"))
            continue
        if row["record_kind"] != "adsorbed_surface":
            output.append((np.nan, np.nan, np.nan, "not_applicable", 0, ""))
            continue
        path = _path(row["Path"])
        ancestors = [candidate for candidate in by_path if path.startswith(candidate + "/")]
        if not ancestors:
            output.append((np.nan, np.nan, np.nan, "missing", 0, "nearest_path_ancestor"))
            continue
        nearest = max(ancestors, key=len)
        matches = by_path[nearest]
        if len(matches) != 1:
            output.append(
                (np.nan, nearest, np.nan, "ambiguous", len(matches), "nearest_path_ancestor")
            )
            continue
        ref = matches.iloc[0]
        output.append(
            (ref["Name"], ref["Path"], ref["workspace_row_id"], "ok", 1, "nearest_path_ancestor")
        )
    columns = (
        "surface_ref_name",
        "surface_ref_Path",
        "surface_ref_row_id",
        "surface_ref_status",
        "surface_ref_candidate_count",
        "surface_ref_resolution",
    )
    for position, column in enumerate(columns):
        result[column] = [values[position] for values in output]
    reference_rows = result.drop_duplicates("workspace_row_id").set_index("workspace_row_id")
    if "input_parameters_json" in result.columns:
        result["surface_ref_input_parameters_json"] = result["surface_ref_row_id"].map(
            reference_rows["input_parameters_json"]
        )
    for element in ("C", "H", "O"):
        if element in result.columns:
            row_values = pd.to_numeric(result[element], errors="coerce")
        else:
            row_values = result["Formula"].map(
                lambda value, current=element: float(formula_counts(value).get(current, 0))
            )
        if element in reference_rows.columns:
            reference_element_values = reference_rows[element]
        else:
            reference_element_values = reference_rows["Formula"].map(
                lambda value, current=element: float(formula_counts(value).get(current, 0))
            )
        reference_values = result["surface_ref_row_id"].map(reference_element_values)
        result[f"delta_{element}"] = row_values - pd.to_numeric(reference_values, errors="coerce")
    return result


def apply_name_adsorbates(frame: pd.DataFrame) -> pd.DataFrame:
    """Extract exact Name tokens and make them the workspace adsorbate labels."""
    result = extract_adsorbate_from_name(frame)
    matched = result["ads"].notna()
    result.loc[matched, "adsorbate"] = result.loc[matched, "ads"]
    result.loc[matched, "record_kind"] = "adsorbed_surface"
    return result


def impute_adsorbate_thermochemistry(
    frame: pd.DataFrame,
    *,
    surfaces: tuple[str, ...] | list[str],
    values: dict[str, dict[str, dict[str, float]]],
    source_label: str,
) -> pd.DataFrame:
    """Fill missing adsorbate thermochemistry from an explicit audited table.

    Existing values are never overwritten. The operation is intentionally
    parameterized so the imputation table remains visible in workspace JSON.
    """

    required = {"surface_ref_name", "ads", "E_ZPE", "Cv_vib", "S_vib"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Thermochemistry imputation is missing columns: {missing}")
    if not surfaces or not values or not source_label.strip():
        raise ValueError("Thermochemistry imputation needs surfaces, values, and source_label")
    result = frame.copy()
    target = result["surface_ref_name"].isin(list(surfaces)) & result["ads"].isin(values)
    result["thermochemistry_imputation_status"] = "not_imputed"
    result["thermochemistry_imputation_source"] = pd.NA
    result["thermochemistry_imputation_n"] = pd.NA
    imputed_any = pd.Series(False, index=result.index)
    for adsorbate, terms in values.items():
        adsorbate_mask = target & result["ads"].eq(adsorbate)
        sample_counts: set[int] = set()
        for term in ("E_ZPE", "Cv_vib", "S_vib"):
            statistics = terms.get(term, {})
            if "mean" not in statistics or "std" not in statistics or "n" not in statistics:
                raise ValueError(
                    f"Thermochemistry imputation for {adsorbate!r}/{term!r} needs mean, std, and n"
                )
            mean = float(statistics["mean"])
            std = float(statistics["std"])
            count = int(statistics["n"])
            if not np.isfinite(mean) or not np.isfinite(std) or count < 2:
                raise ValueError(
                    f"Invalid thermochemistry statistics for {adsorbate!r}/{term!r}"
                )
            sample_counts.add(count)
            fill_mask = adsorbate_mask & pd.to_numeric(result[term], errors="coerce").isna()
            result.loc[fill_mask, term] = mean
            result.loc[fill_mask, f"{term}_imputation_std"] = std
            imputed_any |= fill_mask
        if len(sample_counts) != 1:
            raise ValueError(f"Inconsistent imputation sample counts for {adsorbate!r}")
        result.loc[adsorbate_mask & imputed_any, "thermochemistry_imputation_n"] = next(
            iter(sample_counts)
        )
    result.loc[imputed_any, "thermochemistry_imputation_status"] = "imputed_other_alloys_mean"
    result.loc[imputed_any, "thermochemistry_imputation_source"] = source_label
    if "entropy_data_available" in result:
        result.loc[imputed_any, "entropy_data_available"] = True
    return result


def add_strict_free_energies(frame: pd.DataFrame, *, temperature_K: float = 500.0) -> pd.DataFrame:
    result = add_gibbs_free_energy(
        frame, temperature=float(temperature_K), output_column="strict_G_eV", expression_column=None
    )
    result["thermochemistry_missing_terms"] = result.apply(_missing_terms, axis=1)
    entropy = result["entropy_data_available"].fillna(False).astype(bool)
    result["strict_thermochemistry_status"] = np.where(
        entropy & result["thermochemistry_missing_terms"].eq("") & result["strict_G_eV"].notna(),
        "ok",
        "invalid",
    )
    refs = (
        result.loc[
            result["record_kind"].eq("surface"),
            ["workspace_row_id", "E", "strict_G_eV", "strict_thermochemistry_status"],
        ]
        .drop_duplicates("workspace_row_id")
        .set_index("workspace_row_id")
    )
    result["surface_ref_E_eV"] = pd.to_numeric(
        result["surface_ref_row_id"].map(refs["E"]), errors="coerce"
    )
    result["electronic_adsorption_delta_E_eV"] = (
        pd.to_numeric(result["E"], errors="coerce") - result["surface_ref_E_eV"]
    )
    result = add_adsorbate_natoms(
        result,
        adsorbate_column="ads",
        output_column="electronic_adsorbate_natoms",
        multiplicity_column="electronic_adsorbate_count",
    )
    result["electronic_adsorption_delta_E_per_adsorbate_eV"] = (
        result["electronic_adsorption_delta_E_eV"] / result["electronic_adsorbate_count"]
    )
    result["surface_ref_G_eV"] = result["surface_ref_row_id"].map(refs["strict_G_eV"])
    missing_ref_g = result["surface_ref_G_eV"].isna()
    if missing_ref_g.any():
        fallback = pd.to_numeric(
            result.loc[missing_ref_g, "surface_ref_row_id"].map(refs["E"]),
            errors="coerce",
        )
        result.loc[missing_ref_g, "surface_ref_G_eV"] = fallback.to_numpy(dtype=float)
    result["surface_ref_thermochemistry_status"] = result["surface_ref_row_id"].map(
        refs["strict_thermochemistry_status"]
    )
    result["surface_ref_energy_basis"] = np.where(
        result["surface_ref_thermochemistry_status"].eq("ok"),
        "strict_G",
        np.where(result["surface_ref_G_eV"].notna(), "electronic_E_clean_slab", "missing"),
    )
    result["temperature_K"] = float(temperature_K)
    return result


def annotate_reaction_eligibility(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    aliases = {
        alias: (order, state) for order, state in enumerate(REACTION_STATES) for alias in state[1]
    }
    order_lookup = {alias: value[0] for alias, value in aliases.items()}
    state_lookup = {alias: value[1][0] for alias, value in aliases.items()}
    route_lookup = {alias: value[1][5] for alias, value in aliases.items()}
    labels = result["adsorbate"].astype("string")
    result["state_order"] = labels.map(order_lookup)
    result["reaction_state"] = labels.map(state_lookup)
    result["route_family"] = labels.map(route_lookup)
    reasons = pd.Series("", index=result.index, dtype=object)

    def append_reason(mask: pd.Series, reason: str | pd.Series) -> None:
        if not mask.any():
            return
        additions = (
            reason.astype(object)
            if isinstance(reason, pd.Series)
            else pd.Series(reason, index=result.index, dtype=object)
        )
        delimiter = pd.Series(np.where(reasons.ne(""), ";", ""), index=result.index, dtype=object)
        reasons.loc[mask] = (
            reasons.loc[mask].astype(object)
            + delimiter.loc[mask]
            + additions.loc[mask].astype(str).astype(object)
        ).to_numpy(dtype=object)

    append_reason(result["record_kind"].ne("adsorbed_surface"), "not_adsorbed_surface")
    append_reason(result["reaction_state"].isna(), "unrecognized_reaction_state")
    reference_invalid = result["surface_ref_status"].ne("ok")
    append_reason(
        reference_invalid,
        "surface_reference_" + result["surface_ref_status"].astype(str),
    )
    append_reason(
        result["strict_thermochemistry_status"].ne("ok"),
        "missing_adsorbate_thermochemistry",
    )
    append_reason(
        pd.to_numeric(result.get("surface_ref_G_eV"), errors="coerce").isna(),
        "missing_surface_reference_energy",
    )
    result["eligibility_reasons"] = reasons
    result["reaction_eligibility"] = np.where(
        result["eligibility_reasons"].eq(""), "included", "excluded"
    )
    result["adsE_tot"] = result["strict_G_eV"] - result["surface_ref_G_eV"]
    return result


def eligible_reaction_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[frame["reaction_eligibility"].eq("included")].copy()


def excluded_reaction_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[
        frame["record_kind"].eq("adsorbed_surface") & frame["reaction_eligibility"].eq("excluded")
    ].copy()


def strict_gas_reference_table(
    frame: pd.DataFrame,
    *,
    name_column: str = "Name",
    free_energy_column: str = "strict_G_eV",
    thermochemistry_status_column: str = "strict_thermochemistry_status",
    energy_column: str = "E",
    path_column: str = "Path",
    row_id_column: str = "workspace_row_id",
    temperature_column: str = "temperature_K",
) -> pd.DataFrame:
    rows = []
    for species in GAS_SPECIES:
        name = f"gasphases-{species}"
        matches = frame.loc[frame[name_column].astype(str).eq(name)]
        status = (
            "missing"
            if len(matches) == 0
            else "ambiguous"
            if len(matches) > 1
            else "ok"
            if matches.iloc[0][thermochemistry_status_column] == "ok"
            else "invalid_thermochemistry"
        )
        row = matches.iloc[0] if len(matches) == 1 else pd.Series(dtype=object)
        rows.append(
            {
                "gas_species": species,
                "gas_reference_name": name,
                "gas_reference_status": status,
                "gas_reference_candidate_count": len(matches),
                "gas_reference_G_eV": row.get(free_energy_column, np.nan),
                "gas_reference_E_eV": row.get(energy_column, np.nan),
                "gas_reference_Path": row.get(path_column, np.nan),
                "gas_reference_row_id": row.get(row_id_column, np.nan),
                "temperature_K": row.get(temperature_column, np.nan),
            }
        )
    return validate_reference_table(pd.DataFrame(rows, columns=GAS_REFERENCE_COLUMNS), kind="gas")


def reaction_state_candidates(frame: pd.DataFrame, gas_references: pd.DataFrame) -> pd.DataFrame:
    gases = gas_references.set_index("gas_species")
    required = ("CO2", "H2", "H2O", "CH3OH")
    if any(
        species not in gases.index or gases.loc[species, "gas_reference_status"] != "ok"
        for species in required
    ):
        raise ValueError("CO2, H2, H2O, and CH3OH require unique strict gas references")
    mu = gases["gas_reference_G_eV"].astype(float).to_dict()
    result = frame.copy()
    coefficients = pd.DataFrame(
        {
            "reaction_state": [state[0] for state in REACTION_STATES],
            "co2_coefficient": [state[2] for state in REACTION_STATES],
            "h2_coefficient": [state[3] for state in REACTION_STATES],
            "h2o_coefficient": [state[4] for state in REACTION_STATES],
        }
    )
    coefficient_lookup = coefficients.set_index("reaction_state")
    co2 = result["reaction_state"].map(coefficient_lookup["co2_coefficient"])
    h2 = result["reaction_state"].map(coefficient_lookup["h2_coefficient"])
    h2o = result["reaction_state"].map(coefficient_lookup["h2o_coefficient"])
    result["rxnE"] = (
        pd.to_numeric(result["adsE"], errors="coerce")
        + h2o * mu["H2O"]
        - co2 * mu["CO2"]
        - h2 * mu["H2"]
    )
    result["G_adsorption_500K_eV"] = result["adsE"]
    result["G_reaction_500K_eV"] = result["rxnE"]
    result["adsorbate_ref_name"] = result["surface_ref_name"]
    result["reaction_reference_zero"] = "CO2(g) + 3 H2(g) + *"
    result["reaction_reference_equation"] = "CO2(g) + 3 H2(g) + * -> CH3OH(g) + H2O(g) + *"
    return result


def select_representative_states(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    frame = frame.reset_index(drop=True)
    keys = ["surface_ref_row_id", "reaction_state"]
    counts = frame.groupby(keys, dropna=False).size().rename("candidate_count").reset_index()
    result = (
        frame.sort_values(["rxnE", "fmax", "Name"], na_position="last")
        .groupby(keys, dropna=False, sort=False)
        .head(1)
    )
    result = result.merge(counts, on=keys, validate="one_to_one")
    result["selection_rule"] = "minimum strict rxnE; then fmax; then Name"
    return result.sort_values(["surface_ref_name", "state_order"]).reset_index(drop=True)


def add_referenced_adsorption_energy(
    frame: pd.DataFrame, gas_references: pd.DataFrame
) -> pd.DataFrame:
    """Reference per-adsorbate slab energies to the declared pathway gases."""

    gases = gas_references.set_index("gas_species")
    required_gases = ("CO2", "H2", "H2O")
    if any(
        species not in gases.index or gases.loc[species, "gas_reference_status"] != "ok"
        for species in required_gases
    ):
        raise ValueError("Referenced adsorption energies require unique CO2, H2, and H2O gases")
    gas_e = gases["gas_reference_E_eV"].astype(float)
    result = frame.copy()
    count = pd.to_numeric(result.get("nAds"), errors="coerce")
    states = {state[0]: state for state in REACTION_STATES}
    slab_delta_per_adsorbate = (
        pd.to_numeric(result["E"], errors="coerce")
        - pd.to_numeric(result["surface_ref_E_eV"], errors="coerce")
    ) / count
    referenced: list[float] = []
    for delta, state_name in zip(slab_delta_per_adsorbate, result["reaction_state"], strict=False):
        state = states.get(str(state_name))
        if state is None or pd.isna(delta):
            referenced.append(np.nan)
            continue
        referenced.append(
            float(delta)
            + float(state[4]) * gas_e["H2O"]
            - float(state[2]) * gas_e["CO2"]
            - float(state[3]) * gas_e["H2"]
        )
    result["adsorption_energy_per_adsorbate_eV"] = referenced
    result["referenced_adsorption_energy_total_eV"] = (
        result["adsorption_energy_per_adsorbate_eV"] * count
    )
    result["adsorption_reference_scheme"] = (
        "balanced pathway electronic energies relative to CO2, H2, and H2O"
    )
    return result


def add_referenced_adsorption_free_energy(
    frame: pd.DataFrame, gas_references: pd.DataFrame
) -> pd.DataFrame:
    """Reference strict Gibbs adsorption energies to CO2/H2/H2O gases.

    The returned value is normalized by the adsorbate multiplicity and uses
    the same balanced pathway coefficients as the electronic-energy column.
    """

    gases = gas_references.set_index("gas_species")
    required_gases = ("CO2", "H2", "H2O")
    if any(
        species not in gases.index or gases.loc[species, "gas_reference_status"] != "ok"
        for species in required_gases
    ):
        raise ValueError(
            "Referenced adsorption free energies require unique CO2, H2, and H2O gases"
        )
    gas_g = gases["gas_reference_G_eV"].astype(float)
    result = frame.copy()
    count = pd.to_numeric(result.get("nAds"), errors="coerce")
    states = {state[0]: state for state in REACTION_STATES}
    slab_delta_per_adsorbate = (
        pd.to_numeric(result["strict_G_eV"], errors="coerce")
        - pd.to_numeric(result["surface_ref_G_eV"], errors="coerce")
    ) / count
    referenced: list[float] = []
    for delta, state_name in zip(slab_delta_per_adsorbate, result["reaction_state"], strict=False):
        state = states.get(str(state_name))
        if state is None or pd.isna(delta):
            referenced.append(np.nan)
            continue
        referenced.append(
            float(delta)
            + float(state[4]) * gas_g["H2O"]
            - float(state[2]) * gas_g["CO2"]
            - float(state[3]) * gas_g["H2"]
        )
    result["adsorption_free_energy_per_adsorbate_eV"] = referenced
    result["referenced_adsorption_free_energy_total_eV"] = (
        result["adsorption_free_energy_per_adsorbate_eV"] * count
    )
    result["adsorption_free_energy_reference_scheme"] = (
        "balanced pathway Gibbs energies at materialized temperature relative to CO2, H2, and H2O"
    )
    return result


def prepare_supplementary_adsorbate_free_energies(
    frame: pd.DataFrame,
    gas_references: pd.DataFrame,
    *,
    surfaces: tuple[str, ...] | list[str],
) -> pd.DataFrame:
    """Prepare H/O/OH/COOH free energies shared by declared surfaces."""

    required_columns = {
        "Name", "ads", "record_kind", "surface_ref_name", "surface_ref_status",
        "strict_thermochemistry_status", "strict_G_eV", "surface_ref_G_eV",
        "electronic_adsorbate_count", "fmax",
    }
    missing = sorted(required_columns.difference(frame.columns))
    if missing:
        raise ValueError(f"Supplementary adsorbates are missing columns: {missing}")
    gases = gas_references.set_index("gas_species")
    required_gases = ("CO2", "H2", "H2O")
    if any(
        species not in gases.index or gases.loc[species, "gas_reference_status"] != "ok"
        for species in required_gases
    ):
        raise ValueError("Supplementary adsorbates require strict CO2, H2, and H2O references")
    declarations = pd.DataFrame(
        [
            ("H", "H*", 0, 0.0, 0.5, 0.0),
            ("O", "O*", 1, 0.0, -1.0, -1.0),
            ("OH", "OH*", 2, 0.0, -0.5, -1.0),
            ("COOH", "COOH*", 3, 1.0, 0.5, 0.0),
        ],
        columns=["ads", "reaction_state", "state_order", "co2", "h2", "h2o"],
    )
    selected = frame.loc[
        frame["surface_ref_name"].isin(list(surfaces))
        & frame["ads"].isin(declarations["ads"])
        & frame["record_kind"].eq("adsorbed_surface")
        & frame["surface_ref_status"].eq("ok")
        & frame["strict_thermochemistry_status"].eq("ok")
    ].copy()
    selected = selected.merge(declarations, on="ads", how="inner", validate="many_to_one")
    count = pd.to_numeric(selected["electronic_adsorbate_count"], errors="coerce")
    delta = (
        pd.to_numeric(selected["strict_G_eV"], errors="coerce")
        - pd.to_numeric(selected["surface_ref_G_eV"], errors="coerce")
    ) / count
    gas_g = gases["gas_reference_G_eV"].astype(float)
    selected["adsorption_free_energy_per_adsorbate_eV"] = (
        delta
        + selected["h2o"] * gas_g["H2O"]
        - selected["co2"] * gas_g["CO2"]
        - selected["h2"] * gas_g["H2"]
    )
    selected["adsorption_free_energy_reference_scheme"] = (
        "balanced strict-G formation relative to CO2, H2, and H2O"
    )
    selected["adsorption_free_energy_reference_metadata"] = (
        selected["co2"].map("{:g}".format)
        + " CO2 + "
        + selected["h2"].map("{:g}".format)
        + " H2 + * -> "
        + selected["reaction_state"].astype("string")
        + " + "
        + selected["h2o"].map("{:g}".format)
        + " H2O"
    )
    selected = selected.loc[
        selected["adsorption_free_energy_per_adsorbate_eV"].notna()
        & count.gt(0)
    ]
    selected = (
        selected.sort_values(
            ["surface_ref_name", "state_order", "adsorption_free_energy_per_adsorbate_eV", "fmax", "Name"],
            na_position="last",
        )
        .groupby(["surface_ref_name", "ads"], sort=False, dropna=False)
        .head(1)
        .reset_index(drop=True)
    )
    counts = selected.groupby("ads")["surface_ref_name"].nunique()
    incomplete = sorted(set(declarations["ads"]) - set(counts[counts.eq(len(surfaces))].index))
    if incomplete:
        raise ValueError(
            "Supplementary adsorbates are not present on every declared surface: "
            + ", ".join(incomplete)
        )
    return add_alloy_comparison_metadata(selected)


def _select_lowest_per_adsorbate(
    frame: pd.DataFrame, *, energy_column: str, selection_label: str
) -> pd.DataFrame:
    required = {energy_column, "nAds", "surface_ref_row_id", "reaction_state"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Adsorption-energy selection is missing columns: {missing}")
    result = frame.copy().reset_index(drop=True)
    count = pd.to_numeric(result["nAds"], errors="coerce")
    result[energy_column] = pd.to_numeric(result[energy_column], errors="coerce")
    result = result.loc[count.gt(0) & result[energy_column].notna()].copy()
    keys = ["surface_ref_row_id", "reaction_state"]
    counts = result.groupby(keys, dropna=False).size().rename("candidate_count").reset_index()
    sort_columns = [energy_column]
    sort_columns.extend(column for column in ("fmax", "Name") if column in result)
    result = (
        result.sort_values(sort_columns, na_position="last")
        .groupby(keys, dropna=False, sort=False)
        .head(1)
        .merge(counts, on=keys, validate="one_to_one")
    )
    result["selection_rule"] = selection_label
    order = [column for column in ("surface_ref_name", "state_order") if column in result]
    return (
        result.sort_values(order).reset_index(drop=True) if order else result.reset_index(drop=True)
    )


def select_lowest_adsorption_energy_per_adsorbate(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize adsorption energy by multiplicity and select each minimum.

    Selection is performed independently for every clean-surface reference and
    reaction-state/adsorbate identity.  Invalid or non-positive multiplicities
    are excluded explicitly because an energy per adsorbate is undefined.
    """

    return _select_lowest_per_adsorbate(
        frame,
        energy_column="adsorption_energy_per_adsorbate_eV",
        selection_label=("minimum referenced adsorption energy / nAds; then fmax; then Name"),
    )


def select_lowest_adsorption_free_energy_per_adsorbate(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Select the minimum gas-referenced adsorption free energy per state."""

    return _select_lowest_per_adsorbate(
        frame,
        energy_column="adsorption_free_energy_per_adsorbate_eV",
        selection_label=("minimum referenced adsorption free energy / nAds; then fmax; then Name"),
    )


def add_pathway_gas_endpoints(frame: pd.DataFrame, gas_references: pd.DataFrame) -> pd.DataFrame:
    """Append CO2 and methanol gas endpoints for every represented surface."""

    gases = gas_references.set_index("gas_species")
    required = ("CO2", "H2", "H2O", "CH3OH")
    if any(
        species not in gases.index or gases.loc[species, "gas_reference_status"] != "ok"
        for species in required
    ):
        raise ValueError("Gas endpoints require unique CO2, H2, H2O, and CH3OH references")
    energy = gases["gas_reference_E_eV"].astype(float)
    methanol_formation = energy["CH3OH"] + energy["H2O"] - energy["CO2"] - 3.0 * energy["H2"]
    endpoints: list[pd.Series] = []
    for surface, rows in frame.groupby("surface_ref_name", sort=False, dropna=False):
        template = rows.iloc[0].copy()
        for state, value, source in (
            ("CO2_H2_start", 0.0, "gasphases-CO2;gasphases-H2"),
            ("H3COH_H2O", float(methanol_formation), "gasphases-CH3OH;gasphases-H2O"),
            ("CO2_H2_return", 0.0, "gasphases-CO2;gasphases-H2"),
        ):
            row = template.copy()
            row["Name"] = f"{surface}-{state}-endpoint"
            row["reaction_state"] = state
            row["adsorption_energy_per_adsorbate_eV"] = value
            row["referenced_adsorption_energy_total_eV"] = value
            row["nAds"] = np.nan
            row["gas_endpoint_source"] = source
            row["gas_endpoint_status"] = "materialized"
            row["surface_ref_name"] = surface
            endpoints.append(row)
    result = pd.concat([frame.copy(), pd.DataFrame(endpoints)], ignore_index=True)
    return result


def gas_pathway_reaction_energies(gas_references: pd.DataFrame) -> pd.DataFrame:
    """Return plot-ready gas reaction energies relative to CO2 and H2."""

    gases = gas_references.set_index("gas_species")
    required = ("CO2", "H2", "H2O", "CH3OH")
    if any(species not in gases.index for species in required):
        raise ValueError("Gas pathway requires CO2, H2, H2O, and CH3OH")
    energy = gases["gas_reference_E_eV"].astype(float)
    methanol = energy["CH3OH"] + energy["H2O"] - energy["CO2"] - 3 * energy["H2"]
    return pd.DataFrame(
        {
            "gas_state": ["CO2_H2", "H3COH_H2O"],
            "Reaction energy": [0.0, float(methanol)],
            "gas_source": ["CO2;H2", "CH3OH;H2O"],
        }
    )


def gas_pathway_free_energies(gas_references: pd.DataFrame) -> pd.DataFrame:
    """Return plot-ready gas Gibbs energies relative to CO2 and H2."""

    gases = gas_references.set_index("gas_species")
    required = ("CO2", "H2", "H2O", "CH3OH")
    if any(species not in gases.index for species in required):
        raise ValueError("Gas pathway requires CO2, H2, H2O, and CH3OH")
    energy = gases["gas_reference_G_eV"].astype(float)
    methanol = energy["CH3OH"] + energy["H2O"] - energy["CO2"] - 3 * energy["H2"]
    return pd.DataFrame(
        {
            "gas_state": ["CO2_H2", "H3COH_H2O"],
            "Reaction energy": [0.0, float(methanol)],
            "gas_source": ["CO2;H2", "CH3OH;H2O"],
            "energy_basis": ["strict_G", "strict_G"],
        }
    )


def prepare_surface_reaction_energy_path(
    frame: pd.DataFrame,
    *,
    surface_ref_name: str,
    energy_column: str = "adsorption_energy_per_adsorbate_eV",
) -> pd.DataFrame:
    """Prepare only the adsorbate rows consumed by pathway renderers."""

    declarations = (
        ("HCOO*", "HCOO"),
        ("H2COO*", "H2COO"),
        ("H2COOH*", "H2COOH"),
        ("H2CO* + H2O(g)", "H2CO + H2O"),
        ("CH3O* + H2O(g)", "CH3O + H2O"),
    )
    if energy_column not in frame:
        raise ValueError(f"Surface reaction path is missing energy column: {energy_column}")
    rows = frame.loc[frame["surface_ref_name"].astype(str).eq(str(surface_ref_name))]
    records = []
    for order, (state, label) in enumerate(declarations, start=1):
        matches = rows.loc[rows["reaction_state"].astype(str).eq(state)]
        if matches.empty:
            continue
        row = matches.sort_values(
            [energy_column, "fmax", "Name"],
            na_position="last",
        ).iloc[0]
        records.append(
            {
                "Adsorbate": label,
                "Reaction energy": float(row[energy_column]),
                "state_order": order,
                "surface_ref_name": surface_ref_name,
                "source_Name": row.get("Name"),
            }
        )
    return pd.DataFrame(records)


def prepare_ordered_reaction_sequence(
    frame: pd.DataFrame,
    *,
    surfaces: list[str] | tuple[str, ...],
    sequence: list[dict[str, object]] | tuple[dict[str, object], ...],
    gas_references: pd.DataFrame | None = None,
    energy_column: str = "rxnE",
) -> pd.DataFrame:
    """Select and relabel a declared reaction sequence for saved graph views.

    Repeated source states are allowed and become distinct x-axis positions.
    Missing surface/state pairs are retained as explicit rows with missing
    energies so a later audit can distinguish gaps from unrequested states.
    """

    required = {"surface_ref_name", "reaction_state", energy_column}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Ordered reaction sequence is missing columns: {missing}")
    if not sequence:
        raise ValueError("Ordered reaction sequence needs at least one state")
    selected = frame.loc[frame["surface_ref_name"].isin(list(surfaces))].copy()
    rows: list[pd.Series] = []
    for surface in surfaces:
        surface_rows = selected.loc[selected["surface_ref_name"].eq(surface)]
        sort_columns = [
            column for column in ("state_order", "Name") if column in surface_rows.columns
        ]
        ordered_surface_rows = (
            surface_rows.sort_values(sort_columns) if sort_columns else surface_rows
        )
        template = (
            ordered_surface_rows.iloc[0].copy()
            if not surface_rows.empty
            else pd.Series({column: None for column in frame.columns}, dtype=object)
        )
        for order, declaration in enumerate(sequence):
            source_state = str(declaration["source_state"])
            label = str(declaration.get("label", source_state))
            matches = surface_rows.loc[surface_rows["reaction_state"].eq(source_state)]
            gas_endpoint_states = {
                "CO2(g) + H2(g)": ("CO2", "H2"),
                "H3COH(g)": ("CO2", "H2", "H2O", "CH3OH"),
                "CH4(g) + 2 H2O(g)": ("CO2", "H2", "H2O", "CH4"),
            }
            if source_state in gas_endpoint_states and gas_references is not None:
                gases = gas_references.set_index("gas_species")
                required_gases = gas_endpoint_states[source_state]
                previous_required = tuple(str(value) for value in declaration.get("requires", ()))
                prior_states = {
                    str(row.get("source_reaction_state"))
                    for row in rows
                    if row.get("surface_ref_name") == surface
                    and row.get("reaction_sequence_status") == "ok"
                }
                gases_ok = all(
                    species in gases.index and gases.loc[species, "gas_reference_status"] == "ok"
                    for species in required_gases
                )
                if gases_ok and set(previous_required) <= prior_states:
                    mu = gases["gas_reference_G_eV"].astype(float)
                    row = (
                        ordered_surface_rows.iloc[0].copy()
                        if not surface_rows.empty
                        else pd.Series({column: None for column in frame.columns}, dtype=object)
                    )
                    if source_state == "CO2(g) + H2(g)":
                        value = 0.0
                        species = "CO2_H2"
                    elif source_state == "H3COH(g)":
                        value = mu["CH3OH"] + mu["H2O"] - mu["CO2"] - 3.0 * mu["H2"]
                        species = "CH3OH"
                    else:
                        value = mu["CH4"] + 2.0 * mu["H2O"] - mu["CO2"] - 4.0 * mu["H2"]
                        species = "CH4"
                    row["Name"] = f"gasphases-{species}"
                    row["calculation_label"] = label
                    row[energy_column] = float(value)
                    row["gas_endpoint_source"] = ";".join(required_gases)
                    row["gas_endpoint_status"] = "materialized_strict_G"
                    row["reaction_sequence_status"] = "ok"
                else:
                    row = template.copy()
                    row["Name"] = f"{surface}-missing-{label}"
                    row[energy_column] = np.nan
                    row["surface_ref_name"] = surface
                    row["reaction_sequence_status"] = "missing_prerequisite"
            elif matches.empty:
                row = template.copy()
                row["Name"] = f"{surface}-missing-{label}"
                row[energy_column] = np.nan
                row["surface_ref_name"] = surface
                row["reaction_sequence_status"] = "missing"
            else:
                row = (
                    matches.sort_values([energy_column, "fmax", "Name"], na_position="last")
                    .iloc[0]
                    .copy()
                )
                row["reaction_sequence_status"] = "ok"
            # Build a plain record because a row selected from an Arrow-backed
            # DataFrame can retain a single string dtype and reject the new
            # integer order even after a nominal Series cast.
            record = row.to_dict()
            record["source_reaction_state"] = source_state
            record["reaction_state"] = label
            record["state_order"] = int(order)
            record["reaction_sequence_occurrence"] = int(
                sum(
                    str(previous["source_state"]) == source_state
                    for previous in sequence[: order + 1]
                )
            )
            rows.append(pd.Series(record, dtype=object))
    result = pd.DataFrame(rows).reset_index(drop=True)
    return result


def add_matched_oxygen_adsorbate_free_energy(
    pathway: pd.DataFrame,
    oxygen_adsorbates: pd.DataFrame,
    *,
    states: dict[str, dict[str, object]],
    energy_column: str = "adsorption_free_energy_per_adsorbate_eV",
) -> pd.DataFrame:
    """Add the same-surface O* free energy to declared one-O adsorbate states.

    ``states`` maps each materialized ``source_reaction_state`` to a replacement
    ``label`` and an integer ``oxygen_multiplier``. Gas endpoints and every
    undeclared state remain unchanged. The operation fails unless exactly one
    finite O* value exists for every surface represented by a selected state.
    """

    pathway_required = {"surface_ref_name", "source_reaction_state", energy_column}
    oxygen_required = {"surface_ref_name", "reaction_state", energy_column}
    missing_pathway = sorted(pathway_required.difference(pathway.columns))
    missing_oxygen = sorted(oxygen_required.difference(oxygen_adsorbates.columns))
    if missing_pathway:
        raise ValueError(f"PlusO pathway is missing columns: {missing_pathway}")
    if missing_oxygen:
        raise ValueError(f"PlusO oxygen table is missing columns: {missing_oxygen}")
    if not states:
        raise ValueError("PlusO requires at least one declared adsorbate state")
    multipliers = {
        state: int(declaration["oxygen_multiplier"])
        for state, declaration in states.items()
    }
    labels = {state: str(declaration["label"]) for state, declaration in states.items()}
    if any(value not in (0, 1, 2) for value in multipliers.values()):
        raise ValueError("PlusO oxygen multipliers must be 0, 1, or 2")

    result = pathway.copy()
    selected = result["source_reaction_state"].isin(states)
    selected_surfaces = result.loc[selected, "surface_ref_name"].dropna().unique()
    oxygen = oxygen_adsorbates.loc[
        oxygen_adsorbates["reaction_state"].eq("O*")
        & oxygen_adsorbates["surface_ref_name"].isin(selected_surfaces),
        ["surface_ref_name", energy_column],
    ].copy()
    oxygen[energy_column] = pd.to_numeric(oxygen[energy_column], errors="coerce")
    oxygen = oxygen.loc[oxygen[energy_column].notna()]
    counts = oxygen.groupby("surface_ref_name", dropna=False).size()
    invalid = sorted(
        str(surface)
        for surface in selected_surfaces
        if int(counts.get(surface, 0)) != 1
    )
    if invalid:
        raise ValueError(
            "PlusO requires exactly one finite O* free energy for each surface: "
            + ", ".join(invalid)
        )
    oxygen = oxygen.rename(columns={energy_column: "plus_o_free_energy_eV"})
    result = result.merge(oxygen, on="surface_ref_name", how="left", validate="many_to_one")
    selected = result["source_reaction_state"].isin(states)
    result[energy_column] = pd.to_numeric(result[energy_column], errors="coerce")
    result["plus_o_multiplier"] = result["source_reaction_state"].map(multipliers).fillna(0).astype(int)
    result.loc[selected, energy_column] = (
        result.loc[selected, energy_column]
        + result.loc[selected, "plus_o_multiplier"]
        * result.loc[selected, "plus_o_free_energy_eV"]
    )
    result.loc[selected, "reaction_state"] = result.loc[
        selected, "source_reaction_state"
    ].map(labels)
    result["plus_o_applied"] = selected
    result["plus_o_reference_scheme"] = pd.NA
    oxygen_added = selected & result["plus_o_multiplier"].gt(0)
    result.loc[oxygen_added, "plus_o_reference_scheme"] = (
        "sum of existing same-reference adsorption free energies: adsorbate + O*"
    )
    result.loc[selected & result["plus_o_multiplier"].eq(0), "plus_o_reference_scheme"] = (
        "existing gas endpoint already includes H2O free energy; label normalized only"
    )
    return result


def product_relative_to_methanol(gas_references: pd.DataFrame) -> pd.DataFrame:
    gases = gas_references.set_index("gas_species")

    def value(name: str) -> float:
        return (
            float(gases.loc[name, "gas_reference_G_eV"])
            if name in gases.index and gases.loc[name, "gas_reference_status"] == "ok"
            else np.nan
        )

    ch3oh, h2, h2o, co, ch4 = (value(name) for name in ("CH3OH", "H2", "H2O", "CO", "CH4"))
    return pd.DataFrame(
        [
            {
                "product": "CH3OH(g)",
                "relative_to_CH3OH_eV": 0.0,
                "comparison_equation": "CH3OH(g) -> CH3OH(g)",
            },
            {
                "product": "CO(g)",
                "relative_to_CH3OH_eV": co + 2 * h2 - ch3oh,
                "comparison_equation": "CH3OH(g) -> CO(g) + 2 H2(g)",
            },
            {
                "product": "CH4(g)",
                "relative_to_CH3OH_eV": ch4 + h2o - ch3oh - h2,
                "comparison_equation": "CH3OH(g) + H2(g) -> CH4(g) + H2O(g)",
            },
        ]
    )


def _missing_terms(row: pd.Series) -> str:
    terms = GAS_TERMS if row["record_kind"] == "gas" else SOLID_TERMS
    return ";".join(
        column for column in terms if pd.isna(pd.to_numeric(row.get(column), errors="coerce"))
    )


def _path(value: object) -> str:
    return str(value or "").strip().replace("\\", "/").rstrip("/")
