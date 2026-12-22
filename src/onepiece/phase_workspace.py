"""Reusable DataFrame operations for surface phase-workspace preparation."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import sympy as sp

from onepiece.ase_analysis import fixed_atom_indices
from onepiece.step_edge import step_edge_occupancy


def filter_niga_reference_family(
    frame: pd.DataFrame,
    *,
    family: str,
    structure_column: str = "struc",
    host: str = "Ni",
    modifier: str = "Ga",
    ni3ga_modifier_fraction: float = 0.25,
    tolerance: float = 1e-8,
) -> pd.DataFrame:
    """Select Ni or Ni3Ga reference families from constrained-atom composition."""

    selected: list[bool] = []
    normalized_family = str(family).casefold()
    if normalized_family not in {"ni", "ni3ga"}:
        raise ValueError("family must be 'Ni' or 'Ni3Ga'")
    for atoms in frame.get(structure_column, pd.Series(index=frame.index, dtype=object)):
        indices = fixed_atom_indices(atoms) if hasattr(atoms, "get_chemical_symbols") else []
        if not indices:
            selected.append(False)
            continue
        symbols = [atoms[index].symbol for index in indices]
        allowed = all(symbol in {host, modifier} for symbol in symbols)
        ga_fraction = symbols.count(modifier) / len(symbols)
        if normalized_family == "ni":
            selected.append(allowed and all(symbol == host for symbol in symbols))
        else:
            selected.append(
                allowed
                and np.isclose(
                    ga_fraction,
                    float(ni3ga_modifier_fraction),
                    rtol=0.0,
                    atol=float(tolerance),
                )
            )
    return frame.loc[pd.Series(selected, index=frame.index)].copy()


def filter_surface_phase_rows(
    frame: pd.DataFrame,
    *,
    expression_column: str = "Sympy_muO_alloy_free_energy_per_Area_eV",
    structure_column: str = "struc",
    name_column: str = "Name",
    path_column: str = "Path",
    exclude_bulk_named: bool = True,
) -> pd.DataFrame:
    """Keep usable non-clean surface phase rows, tolerating an absent all-null column."""

    if expression_column not in frame.columns:
        return frame.iloc[0:0].copy()
    mask = frame[expression_column].notna()
    if structure_column in frame.columns:
        mask &= frame[structure_column].notna()
    if name_column in frame.columns:
        excluded_name_tokens = r"(?:backup|new)" if not exclude_bulk_named else r"(?:backup|bulk|new)"
        mask &= ~frame[name_column].astype("string").str.contains(
            rf"(?:^|[-_/]){excluded_name_tokens}(?:[-_/]|$)",
            case=False,
            regex=True,
            na=False,
        )
    if path_column in frame.columns:
        mask &= ~frame[path_column].astype("string").str.contains(
            "/clean/", case=False, regex=False, na=False
        )
    return frame.loc[mask].copy()


def assign_niga_surface_references(
    frame: pd.DataFrame,
    *,
    name_column: str = "Name",
    reference_name_column: str = "alloy_ref_name",
    modifier_column: str = "Ga",
    path_column: str = "Path",
) -> pd.DataFrame:
    """Reference selected Ni-host rows to compatible Ni3Ga clean slabs.

    Rows without a compatible materialized Ni3Ga slab receive the expected
    Ni3Ga reference name so downstream reference resolution reports
    ``missing_reference`` instead of incorrectly treating a zero raw Ga count
    as an invalid modifier count.
    """

    result = frame.copy()
    names = set(result[name_column].dropna().astype(str))
    ni3ga_clean = sorted(
        name for name in names if name.startswith("Ni3Ga-") and "-clean-" in name
    )
    for index, row in result.iterrows():
        name = str(row.get(name_column, ""))
        is_pure_ni_clean = (
            name.startswith("Ni-")
            and float(pd.to_numeric(pd.Series([row.get(modifier_column)]), errors="coerce").fillna(0).iloc[0]) == 0.0
            and "/clean/" in str(row.get(path_column, ""))
        )
        current_reference = str(row.get(reference_name_column, ""))
        if not (is_pure_ni_clean or current_reference.startswith("Ni-")):
            continue
        expected = current_reference.replace("Ni-", "Ni3Ga-", 1)
        selected = expected
        if expected not in names and "-clean-" in expected:
            prefix, cell = expected.split("-clean-", 1)
            family = prefix.rsplit("-", 1)[-1].rstrip("ab")
            compatible = [
                candidate
                for candidate in ni3ga_clean
                if candidate.startswith(f"Ni3Ga-slabs-{family}")
                and candidate.endswith(f"-clean-{cell}")
            ]
            if len(compatible) == 1:
                selected = compatible[0]
        result.at[index, reference_name_column] = selected
    return result


def add_phase_selection_columns(
    frame: pd.DataFrame,
    *,
    reference_frame: pd.DataFrame | None = None,
    modifier: str,
    facet: str,
    temperature_K: float = 500.0,
    path_column: str = "Path",
    structure_column: str = "struc",
    expression_column: str = "Sympy_muO_alloy_free_energy_per_Area_eV",
    coverage_column: str = "alloy_percent",
    coverage_decimals: int = 1,
    score_column: str = "G_phase_500K_per_Area_eV",
    geometry_status_column: str = "phase_211_geometry_status",
    relative_to_surface_reference: bool = False,
    reference_name_column: str = "alloy_ref_name",
    modifier_delta_column: str = "phase_modifier_delta",
) -> pd.DataFrame:
    """Add comparable coverage, selection score and optional 211 geometry status."""

    result = frame.copy()
    coverages: list[float] = []
    scores: list[float] = []
    geometry_statuses: list[str] = []
    stepped = str(facet) in {"211", "211_hk"}
    reference_counts: dict[str, float] = {}
    if relative_to_surface_reference:
        if reference_name_column not in result or "Name" not in result:
            raise KeyError(
                f"Relative phase coverage requires Name and {reference_name_column!r} columns"
            )
        lookup_frame = reference_frame if reference_frame is not None else result
        for _, reference_row in lookup_frame.iterrows():
            reference_counts[str(reference_row["Name"])] = float(reference_row[modifier])
    modifier_deltas: list[float] = []
    for _, row in result.iterrows():
        path = str(row[path_column])
        if stepped:
            match = re.search(r"/(?:o_)?(\d+)x\d+x\d+", path)
            capacity = int(match.group(1)) if match else 0
            geometry = step_edge_occupancy(
                row[structure_column], modifier=str(modifier), capacity=capacity
            )
            geometry_statuses.append(str(geometry["step_edge_geometry_status"]))
        else:
            match = re.search(r"/(?:o_)?(\d+)x(\d+)x\d+", path)
            capacity = int(match.group(1)) * int(match.group(2)) if match else 0
        absolute_count = float(row[modifier])
        count = absolute_count
        if relative_to_surface_reference:
            reference_count = reference_counts.get(str(row[reference_name_column]))
            if (
                reference_count is not None
                and reference_count == 0.0
                and str(row.get("Name", "")).startswith("Ni-")
                and "/clean/" in str(row.get(path_column, ""))
            ):
                ni3ga_reference = str(row[reference_name_column]).replace(
                    "Ni-", "Ni3Ga-", 1
                )
                reference_count = reference_counts.get(ni3ga_reference)
                if reference_count is None and "-clean-" in ni3ga_reference:
                    prefix, cell = ni3ga_reference.split("-clean-", 1)
                    facet_family = prefix.rsplit("-", 1)[-1]
                    compatible_counts = {
                        value
                        for name, value in reference_counts.items()
                        if name.startswith(
                            f"Ni3Ga-slabs-{facet_family.rstrip('ab')}"
                        )
                        and name.endswith(f"-clean-{cell}")
                    }
                    if len(compatible_counts) == 1:
                        reference_count = compatible_counts.pop()
            count = count - reference_count if reference_count is not None else float("nan")
        modifier_deltas.append(count)
        existing_coverage = pd.to_numeric(
            pd.Series([row.get(coverage_column)]), errors="coerce"
        ).iloc[0]
        if relative_to_surface_reference and np.isfinite(existing_coverage):
            # Reference-relative thermodynamics changes only the modifier delta.
            # The user-facing composition remains the absolute alloy percentage
            # already calculated against the corresponding elemental host slab.
            coverage = float(existing_coverage)
        else:
            coverage = 100.0 * absolute_count / capacity if capacity else float("nan")
        coverages.append(round(coverage, coverage_decimals))
        raw_expression = row.get(expression_column, np.nan)
        is_clean_reference = (
            pd.isna(raw_expression)
            and reference_name_column in row.index
            and "Name" in row.index
            and str(row["Name"]) == str(row[reference_name_column])
        )
        expression = sp.Integer(0) if is_clean_reference else sp.sympify(raw_expression)
        for symbol in tuple(expression.free_symbols):
            if str(symbol) == "T":
                expression = expression.subs(symbol, float(temperature_K))
        scores.append(float(expression))
    result[coverage_column] = coverages
    result[score_column] = scores
    result[modifier_delta_column] = modifier_deltas
    if stepped:
        result[geometry_status_column] = geometry_statuses
    return result


def add_h2_h2o_phase_expressions(
    frame: pd.DataFrame,
    *,
    modifier: str,
    oxygen_per_modifier: float = 1.0,
    structure_column: str = "struc",
    alloying_column: str = "Sympy_muO_alloy_free_energy_per_Area_eV",
    output_column: str = "Sympy_muO_phase_per_Area_eV",
    temperature_symbol: str = "T",
    pressure_ratio_symbol: str = "p_H2_over_p_H2O",
    modifier_count_column: str | None = None,
) -> pd.DataFrame:
    """Add symbolic H2/H2O phase expressions normalized by surface area."""

    result = frame.copy()
    temperature = sp.Symbol(str(temperature_symbol), real=True)
    ratio = sp.Symbol(str(pressure_ratio_symbol), positive=True)
    expressions: list[sp.Basic] = []
    for _, row in result.iterrows():
        structure = row[structure_column]
        area = float(np.linalg.norm(np.cross(structure.cell.array[0], structure.cell.array[1])))
        count = float(row[modifier_count_column or modifier])
        raw_alloying = row.get(alloying_column, np.nan)
        is_clean_reference = (
            pd.isna(raw_alloying)
            and "Name" in row.index
            and "alloy_ref_name" in row.index
            and str(row["Name"]) == str(row["alloy_ref_name"])
        )
        alloying = sp.Integer(0) if is_clean_reference else sp.sympify(raw_alloying)
        for symbol in tuple(alloying.free_symbols):
            if str(symbol) == str(temperature_symbol):
                alloying = alloying.subs(symbol, temperature)
        expressions.append(
            sp.simplify(
                alloying
                - float(oxygen_per_modifier)
                * count
                / area
                * 8.617333262145e-5
                * temperature
                * sp.log(ratio)
            )
        )
    result[output_column] = expressions
    result[f"{output_column}_unit"] = "eV/A^2"
    result[f"{output_column}_normalization"] = "area"
    return result


def add_ga_o_adsorption_phase_expressions(
    frame: pd.DataFrame,
    *,
    adsorption_energy_column: str = "adsorption_free_energy_500K_eV",
    ga_column: str = "Ga",
    oxygen_column: str = "O",
    area_column: str = "surface_area_A2",
    temperature_k: float | None = 500.0,
    temperature_symbol: str = "T",
    output_column: str = "Sympy_muO_phase_per_Area_eV",
    pressure_ratio_symbol: str = "p_H2_over_p_H2O",
) -> pd.DataFrame:
    """Add fixed-temperature Ga-O phase functions with separate Ga and O references.

    ``adsorption_energy_column`` already contains the 500 K adsorption free
    energy formed with an individual Ga reference derived from Ga2O3 and an
    individual O reference from H2O - H2.  Changing ``p(H2)/p(H2O)`` therefore
    changes only the chemical potential of the actual oxygen atoms in each
    Ga-O patch.  The pressure contribution is
    ``n_O * kB*T*log(p(H2)/p(H2O)) / area``; the Ga2O3 O/Ga ratio must not be
    applied a second time.
    """

    result = frame.copy()
    ratio = sp.Symbol(str(pressure_ratio_symbol), positive=True)
    energy = result[adsorption_energy_column]
    ga = pd.to_numeric(result[ga_column], errors="coerce")
    oxygen = pd.to_numeric(result[oxygen_column], errors="coerce")
    area = pd.to_numeric(result[area_column], errors="coerce")
    expressions: list[object] = []
    temperature = (
        sp.Float(float(temperature_k))
        if temperature_k is not None
        else sp.Symbol(str(temperature_symbol), positive=True)
    )
    for value, n_ga, n_o, surface_area in zip(energy, ga, oxygen, area, strict=True):
        try:
            symbolic_value = sp.sympify(value)
        except (TypeError, ValueError, sp.SympifyError):
            symbolic_value = sp.nan
        if (
            symbolic_value is sp.nan
            or not all(np.isfinite(item) for item in (n_ga, n_o, surface_area))
            or surface_area <= 0
        ):
            expressions.append(np.nan)
            continue
        expressions.append(
            symbolic_value / sp.Float(surface_area)
            + sp.Float(n_o / surface_area)
            * sp.Float(8.617333262145e-5)
            * temperature
            * sp.log(ratio)
        )
    result[output_column] = pd.Series(expressions, index=result.index, dtype=object)
    result[f"{output_column}_unit"] = "eV/A^2"
    result[f"{output_column}_normalization"] = "area"
    result[f"{output_column}_reference_scheme"] = (
        "symbolic_Ga_from_Ga2O3_and_O_from_H2O_minus_H2"
    )
    return result


def add_ga_o_phase_color_values(
    frame: pd.DataFrame,
    *,
    ga_column: str = "Ga",
    oxygen_column: str = "O",
    alloy_percent_column: str = "alloy_percent",
    output_column: str = "ga_o_color_value",
    limit: float = 6.0,
) -> pd.DataFrame:
    """Add a Cu-centered diverging color value for Cu-Ga and Ga-O phases.

    Pure Cu is zero. Oxygen-free Cu-Ga phases are positive and scale from
    zero to ``limit`` using Ga atomic percent. Every oxygen-containing phase
    is assigned ``-limit``, the negative counterpart of the 100% alloy value.
    This keeps Cu at the colormap midpoint and gives all Ga-O overlayers the
    same light-brown endpoint color.
    """

    if not np.isfinite(limit) or float(limit) <= 0.0:
        raise ValueError("limit must be finite and positive")
    result = frame.copy()
    def numeric_column(name: str) -> pd.Series:
        source = (
            result[name]
            if name in result.columns
            else pd.Series(0.0, index=result.index, dtype=float)
        )
        return pd.to_numeric(source, errors="coerce").fillna(0.0)

    ga = numeric_column(ga_column)
    oxygen = numeric_column(oxygen_column)
    alloy_percent = pd.to_numeric(
        (
            result[alloy_percent_column]
            if alloy_percent_column in result.columns
            else pd.Series(0.0, index=result.index, dtype=float)
        ),
        errors="coerce",
    ).fillna(0.0)
    values = pd.Series(0.0, index=result.index, dtype=float)
    oxygen_free_ga = oxygen.le(0.0) & ga.gt(0.0)
    values.loc[oxygen_free_ga] = (
        alloy_percent.loc[oxygen_free_ga].clip(lower=0.0, upper=100.0)
        * float(limit)
        / 100.0
    )
    oxygenated = oxygen.gt(0.0) & ga.gt(0.0)
    values.loc[oxygenated] = -float(limit)
    result[output_column] = values
    result[f"{output_column}_scheme"] = (
        "Cu=0; O-free CuGa=+6*alloy_percent/100; "
        "GaO=-6"
    )
    return result


def add_ga_surface_ratio_labels(
    frame: pd.DataFrame,
    *,
    name_column: str = "Name",
    ga_column: str = "Ga",
    output_column: str = "alloy_percent",
) -> pd.DataFrame:
    """Label Ga-O patches by Ga count per lateral slab-site count.

    The lateral site count is read from the first ``nx x ny x nz`` token in
    ``Name`` and calculated as ``nx * ny``. For example, 12 Ga atoms on a
    ``2x3x4`` slab are labeled ``2 Ga/Cu``.
    """

    required = [name_column, ga_column]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise KeyError(f"Missing Ga surface-ratio label columns: {missing}")
    result = frame.copy()
    dimensions = result[name_column].astype("string").str.extract(
        r"(?P<nx>\d+)x(?P<ny>\d+)x(?P<nz>\d+)", expand=True
    )
    nx = pd.to_numeric(dimensions["nx"], errors="coerce")
    ny = pd.to_numeric(dimensions["ny"], errors="coerce")
    ga = pd.to_numeric(result[ga_column], errors="coerce")
    lateral_sites = nx * ny
    ratio = (ga / lateral_sites.where(lateral_sites.gt(0.0))).round(2)
    result["Ga_per_surface_Cu"] = ratio
    result[output_column] = ratio.map(
        lambda value: f"{float(value):.2f} Ga/Cu" if np.isfinite(value) else pd.NA
    ).astype("string")
    return result


def rebase_phase_expressions(
    frame: pd.DataFrame,
    *,
    reference_name: str,
    name_column: str = "Name",
    expression_column: str = "Sympy_muO_phase_per_Area_eV",
    output_column: str = "Sympy_muO_phase_per_Area_eV",
) -> pd.DataFrame:
    """Rebase phase expressions to one exact materialized reference row.

    Elemental chemical potentials are already contained in the input
    expressions and are not changed. The operation only changes the zero of
    the phase comparison to the declared bulk or surface reference.
    """

    required = {name_column, expression_column}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"Missing phase-rebase columns: {missing}")
    matches = frame.loc[frame[name_column].astype(str).eq(str(reference_name))]
    if len(matches) != 1:
        raise ValueError(
            f"Phase reference {reference_name!r} must match exactly one row; found {len(matches)}"
        )
    reference = sp.sympify(matches.iloc[0][expression_column])
    result = frame.copy()
    expressions = result[expression_column]
    rebased = pd.Series(index=result.index, dtype=object)
    for expression in expressions.drop_duplicates():
        value = sp.simplify(sp.sympify(expression) - reference)
        rebased.loc[expressions.eq(expression)] = value
    result[output_column] = rebased
    result["phase_reference_name"] = str(reference_name)
    return result
