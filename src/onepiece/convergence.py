"""Convergence-test tables for OnePiece appendix workflows.

The helpers in this module are deliberately dataframe-oriented: notebook and
chapter scripts can load local calculation crawls, annotate convergence rows,
and build source-backed summaries without depending on a particular thesis
directory layout.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ase.io import read as read_ase_structure

from onepiece.ase_analysis import fixed_atom_summary, numberofclusters

STRICT_TOTAL_MEV_PER_ATOM = 1.0
LOOSE_TOTAL_MEV_PER_ATOM = 5.0
STRICT_DIFFERENCE_MEV = 20.0
LOOSE_DIFFERENCE_MEV = 50.0
DEFAULT_IGNORED_CONVERGENCE_TEST_KINDS = ("spin_state",)

_CONVERGENCE_NAME_SUFFIX_RE = re.compile(
    r"-convergence-"
    r"(?:kpoints?|cutoff|ecut|encut|reference|vacuum|slab_thickness|"
    r"adsorbate_coverage|relaxed_layers|smearing|spin_state|gas_reference|"
    r"bader_charge_grid|nodes)(?:-[^-]+)*$"
)
_INT_RE = re.compile(r"^-?\d+$")
_SLAB_SIZE_RE = re.compile(r"^(?P<prefix>o_)?(?P<a>\d+)x(?P<b>\d+)x(?P<layers>\d+)$")
_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*(?:\.\d+)?)")
_KNOWN_ADSORBATES = frozenset({"O", "OH", "CO", "CO2", "HCOO", "COOH", "CH3O", "CH3OH", "CH3", "CH2", "CH", "C", "H2O", "H2", "HCOOH"})
_BADER_GRID_ORDER = {"standard": 0.0, "addgrid": 1.0, "accurate_addgrid": 2.0}
_SPIN_STATE_ORDER = {"nonmag": 0.0, "ni_1muB": 1.0, "ni_2muB": 2.0, "ni_alternating": 3.0}
_FIXED_LAYER_TOLERANCE_A = 0.75
_ELEMENT_SYMBOLS = frozenset(
    {
        "H",
        "He",
        "Li",
        "Be",
        "B",
        "C",
        "N",
        "O",
        "F",
        "Ne",
        "Na",
        "Mg",
        "Al",
        "Si",
        "P",
        "S",
        "Cl",
        "Ar",
        "K",
        "Ca",
        "Sc",
        "Ti",
        "V",
        "Cr",
        "Mn",
        "Fe",
        "Co",
        "Ni",
        "Cu",
        "Zn",
        "Ga",
        "Ge",
        "As",
        "Se",
        "Br",
        "Kr",
        "Rb",
        "Sr",
        "Y",
        "Zr",
        "Nb",
        "Mo",
        "Tc",
        "Ru",
        "Rh",
        "Pd",
        "Ag",
        "Cd",
        "In",
        "Sn",
        "Sb",
        "Te",
        "I",
        "Xe",
        "Cs",
        "Ba",
        "La",
        "Ce",
        "Pr",
        "Nd",
        "Pm",
        "Sm",
        "Eu",
        "Gd",
        "Tb",
        "Dy",
        "Ho",
        "Er",
        "Tm",
        "Yb",
        "Lu",
        "Hf",
        "Ta",
        "W",
        "Re",
        "Os",
        "Ir",
        "Pt",
        "Au",
        "Hg",
        "Tl",
        "Pb",
        "Bi",
        "Po",
        "At",
        "Rn",
        "Fr",
        "Ra",
        "Ac",
        "Th",
        "Pa",
        "U",
        "Np",
        "Pu",
        "Am",
        "Cm",
        "Bk",
        "Cf",
        "Es",
        "Fm",
        "Md",
        "No",
        "Lr",
        "Rf",
        "Db",
        "Sg",
        "Bh",
        "Hs",
        "Mt",
        "Ds",
        "Rg",
        "Cn",
        "Nh",
        "Fl",
        "Mc",
        "Lv",
        "Ts",
        "Og",
    }
)


def drop_ignored_convergence_rows(
    frame: pd.DataFrame,
    *,
    ignored_test_kinds: tuple[str, ...] = DEFAULT_IGNORED_CONVERGENCE_TEST_KINDS,
    kind_columns: tuple[str, ...] = ("test_kind", "kind"),
    series_label_column: str = "series_label",
) -> pd.DataFrame:
    """Drop convergence checks intentionally excluded from appendix evidence."""
    if frame.empty:
        return frame.copy()
    ignored = {str(kind) for kind in ignored_test_kinds}
    data = frame.copy()
    for column in kind_columns:
        if column in data.columns:
            data = data[~data[column].astype(str).isin(ignored)].copy()
    if series_label_column in data.columns and ignored:
        ignored_pattern = "|".join(re.escape(kind) for kind in ignored)
        data = data[
            ~data[series_label_column].fillna("").astype(str).str.contains(ignored_pattern, regex=True)
        ].copy()
    return data


def annotate_convergence_rows(frame: pd.DataFrame, *, source_label: str = "convergence") -> pd.DataFrame:
    """Return normalized convergence rows from a local calculation dataframe.

    Parameters
    ----------
    frame:
        DataFrame with at least ``Path``, ``Name`` and ``E`` columns. Columns
        commonly emitted by the local crawler, such as ``parameters``,
        ``CONTCAR``, ``struc``, ``clean`` and ``adsorbate``, are used when
        available.
    source_label:
        Short label identifying the source table in generated reports.
    """

    if frame.empty:
        return _empty_rows()
    if "Path" not in frame.columns:
        raise ValueError("annotate_convergence_rows requires a Path column")

    rows = frame.copy()
    rows = rows[rows["Path"].astype(str).str.contains("/convergence/", case=False, na=False)].copy()
    if rows.empty:
        return _empty_rows()

    parsed = rows["Path"].astype(str).map(_parse_convergence_path).apply(pd.Series)
    rows = pd.concat([rows.reset_index(drop=True), parsed.reset_index(drop=True)], axis=1)
    path_metadata = rows["Path"].astype(str).map(_infer_convergence_metadata).apply(pd.Series)
    rows = _fill_missing_path_metadata(rows, path_metadata)
    rows["source_label"] = source_label
    rows["Name"] = rows.get("Name", pd.Series("", index=rows.index)).astype(str)
    rows["production_name"] = rows["Name"].map(production_name_from_convergence_name)
    rows["parameters_dict"] = rows.get("parameters", pd.Series(index=rows.index)).map(_as_mapping)
    rows["encut_eV"] = rows.apply(_encut_from_row, axis=1)
    rows["k_grid"] = rows.apply(_k_grid_from_row, axis=1)
    k_components = rows["k_grid"].map(_k_components_from_grid)
    rows[["k1", "k2", "k3"]] = pd.DataFrame(k_components.tolist(), index=rows.index)
    rows["k_metric"] = rows["k_grid"].map(_k_metric)
    cell_lengths = rows.apply(_cell_lengths_from_row, axis=1, result_type="expand")
    cell_lengths.columns = ["cell_a_A", "cell_b_A", "cell_c_A"]
    rows[["cell_a_A", "cell_b_A", "cell_c_A"]] = cell_lengths
    rows["a_over_k1_A"] = rows["cell_a_A"] / rows["k1"].where(rows["k1"].gt(0.0))
    rows["b_over_k2_A"] = rows["cell_b_A"] / rows["k2"].where(rows["k2"].gt(0.0))
    rows["c_over_k3_A"] = rows["cell_c_A"] / rows["k3"].where(rows["k3"].gt(0.0))
    rows["max_inplane_kpoint_spacing_A"] = rows[["a_over_k1_A", "b_over_k2_A"]].max(
        axis=1,
        skipna=True,
    )
    rows["natoms"] = rows.apply(_natoms_from_row, axis=1)
    fixed_metadata = rows.apply(_fixed_constraint_metadata_from_row, axis=1, result_type="expand")
    fixed_metadata = fixed_metadata.reset_index(drop=True)
    rows = rows.reset_index(drop=True)
    for column in fixed_metadata.columns:
        rows[column] = fixed_metadata[column]
    rows["base_series_variant"] = rows["series_variant"].astype(str)
    rows["base_series_id"] = rows.apply(_series_id_from_row, axis=1)
    rows = _split_mixed_fixed_atom_series(rows)
    rows["series_id"] = rows.apply(_series_id_from_row, axis=1)
    rows["series_label"] = rows["series_id"].map(_friendly_series_label)
    rows["E"] = pd.to_numeric(rows.get("E"), errors="coerce")
    rows["fmax"] = pd.to_numeric(rows.get("fmax"), errors="coerce")
    rows["Area"] = pd.to_numeric(rows.get("Area"), errors="coerce")
    rows["E_per_atom"] = rows["E"] / rows["natoms"].replace(0.0, np.nan)
    rows["E_per_area"] = rows["E"] / rows["Area"].replace(0.0, np.nan)
    rows["clean_bool"] = _bool_series(rows.get("clean", pd.Series(False, index=rows.index)))
    rows["adsorbate_bool"] = _bool_series(rows.get("adsorbate", pd.Series(False, index=rows.index)))
    rows["usable"] = (
        rows["E"].notna()
        & rows["parameter_value"].notna()
        & rows["natoms"].notna()
        & rows["natoms"].gt(0.0)
        & rows["E"].ne(0.0)
    )

    keep = [
        "source_label",
        "pre_convergence_path",
        "series_path",
        "test_kind",
        "series_variant",
        "base_series_variant",
        "parameter_value",
        "encut_eV",
        "k_grid",
        "k1",
        "k2",
        "k3",
        "k_metric",
        "cell_a_A",
        "cell_b_A",
        "cell_c_A",
        "a_over_k1_A",
        "b_over_k2_A",
        "c_over_k3_A",
        "max_inplane_kpoint_spacing_A",
        "series_id",
        "series_label",
        "base_series_id",
        "fixed_atom_branch",
        "fixed_atom_split_applied",
        "production_name",
        "Name",
        "Path",
        "Formula",
        "E",
        "E_per_atom",
        "E_per_area",
        "natoms",
        "fixed_atom_count",
        "fixed_layer_count",
        "fixed_atom_fraction",
        "fixed_atom_indices",
        "fixed_layer_indices_from_bottom",
        "fixed_layer_atom_counts",
        "bottom_fixed_layer_count",
        "relaxed_layer_count_from_constraints",
        "constraint_layer_count",
        "fixed_constraint_source",
        "fixed_layer_tolerance_A",
        "fmax",
        "Area",
        "clean_bool",
        "adsorbate_bool",
        "adsorbate_species",
        "adsorbate_ref",
        "Surface Alloy",
        "M",
        "MO",
        "Slab name",
        "Slab size",
        "hkl",
        "ML",
        "usable",
    ]
    for column in _element_count_columns(rows):
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
        keep.append(column)
    existing = [column for column in keep if column in rows.columns]
    existing = list(dict.fromkeys(existing))
    return rows[existing].reset_index(drop=True)


def combine_convergence_sources(
    *,
    surface_frame: pd.DataFrame | None = None,
    bulk_frame: pd.DataFrame | None = None,
    extra_frames: Mapping[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Normalize and concatenate surface and bulk convergence source tables."""

    frames: list[pd.DataFrame] = []
    if surface_frame is not None:
        frames.append(annotate_convergence_rows(surface_frame, source_label="surface_convergence"))
    if bulk_frame is not None:
        frames.append(annotate_convergence_rows(bulk_frame, source_label="bulk_convergence"))
    for label, frame in (extra_frames or {}).items():
        frames.append(annotate_convergence_rows(frame, source_label=label))
    if not frames:
        return _empty_rows()
    return pd.concat(frames, ignore_index=True, sort=False)


def summarize_total_energy_convergence(
    rows: pd.DataFrame,
    *,
    strict_mev_per_atom: float = STRICT_TOTAL_MEV_PER_ATOM,
    loose_mev_per_atom: float = LOOSE_TOTAL_MEV_PER_ATOM,
) -> pd.DataFrame:
    """Summarize raw total-energy convergence series."""

    if rows.empty:
        return _empty_total_summary()

    summaries: list[dict[str, Any]] = []
    usable = rows[rows["usable"].fillna(False)].copy()
    for series_id, group in usable.groupby("series_id", sort=True):
        ordered = _ordered_unique_parameters(group)
        if len(ordered) < 2:
            summaries.append(_insufficient_total_summary(series_id, group))
            continue
        last = ordered.iloc[-1]
        previous = ordered.iloc[-2]
        delta_cell = abs(float(last["E"]) - float(previous["E"])) * 1000.0
        delta_atom = abs(float(last["E_per_atom"]) - float(previous["E_per_atom"])) * 1000.0
        span_atom = (ordered["E_per_atom"].max() - ordered["E_per_atom"].min()) * 1000.0
        summaries.append(
            {
                "series_id": series_id,
                "series_label": last.get("series_label", series_id),
                "source_label": last.get("source_label", ""),
                "test_kind": last.get("test_kind", ""),
                "series_variant": last.get("series_variant", ""),
                "rows": int(len(group)),
                "usable_rows": int(len(ordered)),
                "parameter_min": _round_or_nan(ordered["parameter_value"].min(), 4),
                "previous_parameter": _round_or_nan(previous["parameter_value"], 4),
                "final_parameter": _round_or_nan(last["parameter_value"], 4),
                "final_k_grid": last.get("k_grid", ""),
                "final_k1": _round_or_nan(last.get("k1"), 4),
                "final_k2": _round_or_nan(last.get("k2"), 4),
                "final_k3": _round_or_nan(last.get("k3"), 4),
                "final_encut_eV": _round_or_nan(last.get("encut_eV"), 4),
                "final_cell_a_A": _round_or_nan(last.get("cell_a_A"), 6),
                "final_cell_b_A": _round_or_nan(last.get("cell_b_A"), 6),
                "final_cell_c_A": _round_or_nan(last.get("cell_c_A"), 6),
                "final_a_over_k1_A": _round_or_nan(last.get("a_over_k1_A"), 6),
                "final_b_over_k2_A": _round_or_nan(last.get("b_over_k2_A"), 6),
                "final_c_over_k3_A": _round_or_nan(last.get("c_over_k3_A"), 6),
                "final_max_inplane_kpoint_spacing_A": _round_or_nan(
                    last.get("max_inplane_kpoint_spacing_A"),
                    6,
                ),
                "final_E_eV": _round_or_nan(last.get("E"), 8),
                "final_E_per_atom_eV": _round_or_nan(last.get("E_per_atom"), 8),
                "delta_last_meV_per_cell": _round_or_nan(delta_cell, 4),
                "delta_last_meV_per_atom": _round_or_nan(delta_atom, 4),
                "energy_span_meV_per_atom": _round_or_nan(span_atom, 4),
                "strict_total_converged": bool(delta_atom <= strict_mev_per_atom),
                "loose_total_converged": bool(delta_atom <= loose_mev_per_atom),
                "status": _status(delta_atom, strict_mev_per_atom, loose_mev_per_atom),
                "Name": last.get("Name", ""),
                "Surface Alloy": last.get("Surface Alloy", ""),
                "M": last.get("M", ""),
                "MO": last.get("MO", ""),
                "hkl": last.get("hkl", ""),
                "Slab size": last.get("Slab size", ""),
                "Formula": last.get("Formula", ""),
            }
        )
    if not summaries:
        return _empty_total_summary()
    return pd.DataFrame(summaries).sort_values(
        ["test_kind", "status", "source_label", "series_label"], na_position="last"
    )


def build_adsorption_energy_convergence(
    rows: pd.DataFrame,
    *,
    adsorbate_reference_energies: Mapping[str, float] | pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build adsorption-energy convergence detail and summary tables.

    The reported value is ``E_adsorbed_slab - E_reference_slab`` at the same
    convergence parameter. When ``adsorbate_reference_energies`` is supplied,
    the matched adsorbate reference is also subtracted, yielding the same
    referenced adsorption-energy form used by chapter workflows. Constant
    adsorbate references do not affect final-step convergence deltas, but they
    make the reported final energies comparable to the chapter tables.
    """

    if rows.empty:
        return _empty_difference_detail(), _empty_difference_summary()

    adsorbate_refs = _coerce_reference_mapping(adsorbate_reference_energies)
    ads = rows[rows["adsorbate_bool"].fillna(False) & rows["usable"].fillna(False)].copy()
    refs = rows[(~rows["adsorbate_bool"].fillna(False)) & rows["usable"].fillna(False)].copy()
    if ads.empty or refs.empty:
        return _empty_difference_detail(), _empty_difference_summary()

    details: list[dict[str, Any]] = []
    for _, row in ads.iterrows():
        ref_name = row.get("adsorbate_ref")
        ref = _match_by_name_parameter(refs, ref_name, row)
        if ref is None:
            continue
        adsorbate_ref_eV, adsorbate_ref_key = _lookup_reference_energy(
            adsorbate_refs,
            row,
            keys=(
                "pre_convergence_path",
                "production_name",
                "adsorbate_species",
            ),
        )
        metric = float(row["E"]) - float(ref["E"])
        reference_note = "E_adsorbed_slab - E_reference_slab at the same convergence parameter."
        metric_name = "adsorption_slab_delta"
        if not math.isnan(adsorbate_ref_eV):
            metric -= adsorbate_ref_eV
            metric_name = "adsorption_energy"
            reference_note = (
                "E_adsorbed_slab - E_reference_slab - E_adsorbate_reference; "
                "slab and reference-surface rows are matched at the same convergence parameter."
            )
        details.append(
            _difference_row(
                row,
                ref,
                metric_name=metric_name,
                metric_eV=metric,
                reference_note=reference_note,
                extra={
                    "adsorbate_reference_eV": adsorbate_ref_eV,
                    "adsorbate_reference_key": adsorbate_ref_key,
                },
            )
        )
    detail = pd.DataFrame(details)
    return detail, summarize_energy_difference_convergence(detail)


def build_alloying_energy_convergence(
    rows: pd.DataFrame,
    *,
    element_references: Mapping[str, float] | pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build surface-alloying convergence detail and summary tables.

    The promoted slab is matched to the corresponding clean host slab at the
    same convergence parameter. If ``element_references`` are provided, the
    reported metric is ``E_promoted_slab - E_reference_surface_slab
    - sum(delta_n_i * E_i_ref)``. Without references, the function falls back
    to the raw slab difference, which is still useful for convergence-only
    audits but is not a fully referenced alloying energy.
    """

    if rows.empty:
        return _empty_difference_detail(), _empty_difference_summary()

    reference_map = _coerce_reference_mapping(element_references)
    promoted = rows[
        (~rows["clean_bool"].fillna(False))
        & (~rows["adsorbate_bool"].fillna(False))
        & rows["usable"].fillna(False)
    ].copy()
    refs = rows[rows["clean_bool"].fillna(False) & rows["usable"].fillna(False)].copy()
    if promoted.empty or refs.empty:
        return _empty_difference_detail(), _empty_difference_summary()

    details: list[dict[str, Any]] = []
    for _, row in promoted.iterrows():
        ref = _match_clean_surface_reference(refs, row)
        if ref is None:
            continue
        metric = float(row["E"]) - float(ref["E"])
        count_delta = _element_count_delta(row, ref)
        nonzero_delta = {
            element: delta for element, delta in count_delta.items() if not math.isclose(delta, 0.0, abs_tol=1e-9)
        }
        missing_references = sorted(element for element in nonzero_delta if element not in reference_map)
        stoichiometry_correction = np.nan
        metric_name = "alloying_slab_delta"
        reference_note = "E_promoted_slab - E_reference_surface_slab at the same convergence parameter."
        if reference_map:
            if not nonzero_delta or missing_references:
                continue
            stoichiometry_correction = sum(
                delta * reference_map[element] for element, delta in nonzero_delta.items()
            )
            metric -= stoichiometry_correction
            metric_name = "alloying_energy"
            reference_note = (
                "E_promoted_slab - E_reference_surface_slab - sum(delta_n_i * E_i_ref); "
                "reference surface is matched at the same convergence parameter."
            )
        details.append(
            _difference_row(
                row,
                ref,
                metric_name=metric_name,
                metric_eV=metric,
                reference_note=reference_note,
                extra={
                    "stoichiometry_correction_eV": stoichiometry_correction,
                    "element_count_delta": _format_count_delta(nonzero_delta),
                    "missing_element_references": ",".join(missing_references),
                },
            )
        )
    detail = pd.DataFrame(details)
    return detail, summarize_energy_difference_convergence(detail)


def element_references_from_workflow_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Extract host/modifier elemental reference energies from workflow rows.

    The thesis workflow tables carry ``host_bulk_eV_per_atom`` and
    ``modifier_bulk_eV_per_atom`` columns. This helper turns those row-level
    values into a unique element-reference table suitable for
    :func:`build_alloying_energy_convergence`.
    """

    required = {
        "host",
        "modifier",
        "host_bulk_eV_per_atom",
        "modifier_bulk_eV_per_atom",
    }
    if frame.empty or not required.issubset(frame.columns):
        return pd.DataFrame(columns=["element", "reference_eV_per_atom", "rows"])

    records: list[dict[str, Any]] = []
    for element_column, value_column in (
        ("host", "host_bulk_eV_per_atom"),
        ("modifier", "modifier_bulk_eV_per_atom"),
    ):
        values = frame[[element_column, value_column]].dropna()
        for _, row in values.iterrows():
            element = str(row[element_column]).strip()
            value = _float_or_nan(row[value_column])
            if element in _ELEMENT_SYMBOLS and not math.isnan(value):
                records.append({"element": element, "reference_eV_per_atom": value})
    if not records:
        return pd.DataFrame(columns=["element", "reference_eV_per_atom", "rows"])

    refs = pd.DataFrame(records)
    grouped: list[dict[str, Any]] = []
    for element, group in refs.groupby("element", sort=True):
        unique_values = sorted({round(float(value), 12) for value in group["reference_eV_per_atom"]})
        if len(unique_values) > 1:
            raise ValueError(f"Conflicting reference energies for {element}: {unique_values}")
        grouped.append(
            {
                "element": element,
                "reference_eV_per_atom": unique_values[0],
                "rows": int(len(group)),
            }
        )
    return pd.DataFrame(grouped)


def summarize_energy_difference_convergence(
    detail: pd.DataFrame,
    *,
    strict_mev: float = STRICT_DIFFERENCE_MEV,
    loose_mev: float = LOOSE_DIFFERENCE_MEV,
) -> pd.DataFrame:
    """Summarize convergence of derived energy-difference rows."""

    if detail.empty:
        return _empty_difference_summary()

    summaries: list[dict[str, Any]] = []
    for series_id, group in detail.groupby("metric_series_id", sort=True):
        ordered = _ordered_unique_parameters(group)
        if len(ordered) < 2:
            continue
        last = ordered.iloc[-1]
        previous = _previous_difference_row(ordered, last)
        delta = abs(float(last["metric_eV"]) - float(previous["metric_eV"])) * 1000.0
        span = (ordered["metric_eV"].max() - ordered["metric_eV"].min()) * 1000.0
        summaries.append(
            {
                "metric_series_id": series_id,
                "metric_name": last.get("metric_name", ""),
                "series_label": last.get("series_label", ""),
                "reference_series_label": last.get("reference_series_label", ""),
                "test_kind": last.get("test_kind", ""),
                "rows": int(len(group)),
                "usable_rows": int(len(ordered)),
                "parameter_min": _round_or_nan(ordered["parameter_value"].min(), 4),
                "previous_parameter": _round_or_nan(previous["parameter_value"], 4),
                "final_parameter": _round_or_nan(last["parameter_value"], 4),
                "final_k_grid": last.get("k_grid", ""),
                "final_k1": _round_or_nan(last.get("k1"), 4),
                "final_k2": _round_or_nan(last.get("k2"), 4),
                "final_k3": _round_or_nan(last.get("k3"), 4),
                "final_cell_a_A": _round_or_nan(last.get("cell_a_A"), 6),
                "final_cell_b_A": _round_or_nan(last.get("cell_b_A"), 6),
                "final_cell_c_A": _round_or_nan(last.get("cell_c_A"), 6),
                "final_a_over_k1_A": _round_or_nan(last.get("a_over_k1_A"), 6),
                "final_b_over_k2_A": _round_or_nan(last.get("b_over_k2_A"), 6),
                "final_c_over_k3_A": _round_or_nan(last.get("c_over_k3_A"), 6),
                "final_max_inplane_kpoint_spacing_A": _round_or_nan(
                    last.get("max_inplane_kpoint_spacing_A"),
                    6,
                ),
                "final_metric_eV": _round_or_nan(last["metric_eV"], 8),
                "delta_last_meV": _round_or_nan(delta, 4),
                "energy_span_meV": _round_or_nan(span, 4),
                "strict_difference_converged": bool(delta <= strict_mev),
                "loose_difference_converged": bool(delta <= loose_mev),
                "status": _status(delta, strict_mev, loose_mev),
                "Name": last.get("Name", ""),
                "reference_name": last.get("reference_name", ""),
                "adsorbate_species": last.get("adsorbate_species", ""),
                "Surface Alloy": last.get("Surface Alloy", ""),
                "M": last.get("M", ""),
                "MO": last.get("MO", ""),
                "hkl": last.get("hkl", ""),
                "Slab size": last.get("Slab size", ""),
                "reference_note": last.get("reference_note", ""),
            }
        )
    if not summaries:
        return _empty_difference_summary()
    return pd.DataFrame(summaries).sort_values(
        ["metric_name", "status", "series_label"], na_position="last"
    )


def build_convergence_inventory(rows: pd.DataFrame, *, raw_convergence_dirs: int | None = None) -> pd.DataFrame:
    """Return a compact inventory table for appendix front matter."""

    if rows.empty:
        return pd.DataFrame(
            [
                {
                    "scope": "all",
                    "rows": 0,
                    "series": 0,
                    "usable_rows": 0,
                    "raw_convergence_dirs": raw_convergence_dirs,
                }
            ]
        )
    grouped = (
        rows.groupby(["source_label", "test_kind"], dropna=False)
        .agg(
            rows=("Name", "size"),
            series=("series_id", "nunique"),
            usable_rows=("usable", "sum"),
        )
        .reset_index()
    )
    grouped.insert(0, "scope", grouped["source_label"] + ":" + grouped["test_kind"])
    grouped["raw_convergence_dirs"] = raw_convergence_dirs
    return grouped[["scope", "rows", "series", "usable_rows", "raw_convergence_dirs"]]


def count_raw_convergence_dirs(root: Path) -> int:
    """Count directories named ``convergence`` below ``root``."""

    if not root.exists():
        return 0
    return sum(1 for path in root.rglob("convergence") if path.is_dir())


def production_name_from_convergence_name(name: object) -> str:
    """Strip a convergence suffix from a crawler name."""

    return _CONVERGENCE_NAME_SUFFIX_RE.sub("", str(name or ""))


def _parse_convergence_path(path: str) -> dict[str, Any]:
    parts = Path(path).parts
    lowered = [part.lower() for part in parts]
    try:
        idx = lowered.index("convergence")
    except ValueError:
        return {
            "pre_convergence_path": path,
            "test_kind": "",
            "series_variant": "",
            "parameter_value": np.nan,
        }

    pre = str(Path(*parts[:idx])) if idx > 0 else ""
    after = list(parts[idx + 1 :])
    parsed = _parse_convergence_tokens(pre, after)
    return {
        "pre_convergence_path": pre,
        **parsed,
    }


def _last_numeric_token(tokens: list[str]) -> float:
    for token in reversed(tokens):
        values = _numeric_values_from_token(token)
        if values:
            value = values[-1]
            return int(value) if float(value).is_integer() else value
    return np.nan


def _is_number_token(token: object) -> bool:
    text = str(token)
    return bool(_INT_RE.match(text))


def _parse_convergence_tokens(pre: str, after: list[str]) -> dict[str, Any]:
    raw_kind = after[0].lower() if after else ""
    tail = after[1:]
    series_path = pre

    if raw_kind in {"kpoint", "kpoints"}:
        test_kind = "kpoints"
        parameter = _last_numeric_token(tail)
        variant_tokens = [
            token
            for token in tail
            if not (_is_number_token(token) and not pd.isna(parameter) and float(token) == float(parameter))
            and token.lower() not in {"convergence", "kpoint", "kpoints"}
        ]
        return _parsed_path(test_kind, "/".join(variant_tokens), parameter, series_path)

    if raw_kind in {"cutoff", "ecut", "encut"}:
        return _parsed_path("ecut", "", _last_numeric_token(tail), series_path)

    if raw_kind == "reference":
        label = tail[0] if tail else ""
        lower_label = label.lower()
        if lower_label.startswith(("ecut_", "encut_", "cutoff_")):
            return _parsed_path("reference_ecut", "reference", _first_numeric_value(label), series_path)
        if lower_label.startswith(("kpoints_", "kpoint_")):
            return _parsed_path("reference_kpoints", "reference", _first_numeric_value(label), series_path)
        return _parsed_path("reference", label, _first_numeric_value(label), series_path)

    if raw_kind == "vacuum":
        label = tail[0] if tail else ""
        return _parsed_path("vacuum", "", _first_numeric_value(label), series_path)

    if raw_kind == "gas_reference":
        label = tail[0] if tail else ""
        return _parsed_path("gas_reference_box", "", _first_numeric_value(label), series_path)

    if raw_kind == "slab_thickness":
        label = tail[0] if tail else ""
        parameter = _slab_layers_from_path(pre)
        series_path = _canonical_slab_thickness_series_path(pre)
        return _parsed_path("slab_thickness", label, parameter, series_path)

    if raw_kind == "adsorbate_coverage":
        label = tail[0] if tail else ""
        parameter = _slab_area_from_path(pre)
        series_path = _canonical_adsorbate_coverage_series_path(pre)
        return _parsed_path("adsorbate_coverage", label, parameter, series_path)

    if raw_kind == "relaxed_layers":
        label = tail[0] if tail else ""
        return _parsed_path("relaxed_layers", "bottom_layers", _first_numeric_value(label), series_path)

    if raw_kind == "smearing":
        label = tail[0] if tail else ""
        variant = "fermi" if label.lower().startswith("fermi") else "mp1" if label.lower().startswith("mp1") else label
        return _parsed_path("smearing", variant, _first_numeric_value(label), series_path)

    if raw_kind == "bader_charge_grid":
        label = tail[0] if tail else ""
        parameter = _BADER_GRID_ORDER.get(label, _first_numeric_value(label))
        return _parsed_path("bader_charge_grid", "charge_grid", parameter, series_path)

    if raw_kind == "spin_state":
        label = tail[0] if tail else ""
        parameter = _SPIN_STATE_ORDER.get(label, _first_numeric_value(label))
        return _parsed_path("spin_state", "magnetic_initialization", parameter, series_path)

    if raw_kind == "nodes":
        return _parsed_path("nodes", "", _last_numeric_token(tail), series_path)

    parameter = _last_numeric_token(after)
    return _parsed_path(raw_kind, "/".join(tail), parameter, series_path)


def _parsed_path(test_kind: str, series_variant: str, parameter: float, series_path: str) -> dict[str, Any]:
    return {
        "test_kind": test_kind,
        "series_variant": series_variant,
        "parameter_value": parameter,
        "series_path": series_path,
    }


def _series_id_from_row(row: pd.Series) -> str:
    return "|".join(
        [
            str(row.get("source_label", "")),
            str(row.get("series_path") or row.get("pre_convergence_path", "")),
            str(row.get("test_kind", "")),
            str(row.get("series_variant", "")),
        ]
    )


def _split_mixed_fixed_atom_series(rows: pd.DataFrame) -> pd.DataFrame:
    """Split convergence series when fixed atoms are a hidden changing variable."""

    if rows.empty or "fixed_atom_count" not in rows.columns:
        return rows
    result = rows.copy()
    result["fixed_atom_branch"] = ""
    result["fixed_atom_split_applied"] = False
    for _base_series_id, group in result.groupby("base_series_id", sort=False, dropna=False):
        test_kinds = set(group["test_kind"].dropna().astype(str))
        if test_kinds == {"relaxed_layers"}:
            continue
        fixed_counts = pd.to_numeric(group["fixed_atom_count"], errors="coerce").dropna()
        unique_counts = sorted({int(round(value)) for value in fixed_counts})
        if len(unique_counts) <= 1:
            continue
        for idx, value in pd.to_numeric(group["fixed_atom_count"], errors="coerce").items():
            if pd.isna(value):
                continue
            branch = f"fixed_atoms_{int(round(float(value)))}"
            base_variant = str(result.at[idx, "base_series_variant"] or "")
            result.at[idx, "fixed_atom_branch"] = branch
            result.at[idx, "series_variant"] = _append_series_variant_branch(base_variant, branch)
            result.at[idx, "fixed_atom_split_applied"] = True
    return result


def _append_series_variant_branch(series_variant: str, branch: str) -> str:
    if not branch:
        return series_variant
    if not series_variant or series_variant == "nan":
        return branch
    if series_variant.endswith(f"__{branch}") or series_variant == branch:
        return series_variant
    return f"{series_variant}__{branch}"


def _fixed_constraint_metadata_from_row(row: pd.Series) -> dict[str, Any]:
    core_metadata = _fixed_constraint_metadata_from_core_columns(row)
    if core_metadata["fixed_constraint_source"]:
        return core_metadata
    for column in ("CONTCAR", "struc"):
        if column not in row.index:
            continue
        metadata = _fixed_constraint_metadata_from_atoms(row.get(column), source=column)
        if metadata["fixed_constraint_source"]:
            return metadata
    return _fixed_constraint_metadata_from_vasp_path(row.get("Path"))


def _fixed_constraint_metadata_from_core_columns(row: pd.Series) -> dict[str, Any]:
    fixed_count = _numeric_row_value(row, "fixed_atom_count")
    fixed_layer_count = _numeric_row_value(row, "fixed_z_layer_count")
    if pd.isna(fixed_layer_count):
        fixed_layer_count = _numeric_row_value(row, "fixed_layer_count")
    if pd.isna(fixed_count) and pd.isna(fixed_layer_count):
        return _empty_fixed_constraint_metadata()

    source = str(row.get("fixed_atom_summary_source") or "core_fixed_atom_summary")
    fixed_layer_indices = _object_row_value(row, "fixed_z_layer_indices_from_bottom")
    if fixed_layer_indices is None:
        fixed_layer_indices = _object_row_value(row, "fixed_layer_indices_from_bottom")
    fixed_layer_atom_counts = _object_row_value(row, "fixed_z_layer_atom_counts")
    if fixed_layer_atom_counts is None:
        fixed_layer_atom_counts = _object_row_value(row, "fixed_layer_atom_counts")
    tolerance = _numeric_row_value(row, "atomic_z_layer_tolerance_A")
    return {
        "fixed_atom_count": fixed_count,
        "fixed_layer_count": fixed_layer_count,
        "fixed_atom_fraction": _numeric_row_value(row, "fixed_atom_fraction"),
        "fixed_atom_indices": _object_row_value(row, "fixed_atom_indices"),
        "fixed_layer_indices_from_bottom": fixed_layer_indices,
        "fixed_layer_atom_counts": fixed_layer_atom_counts,
        "bottom_fixed_layer_count": _numeric_row_value(row, "bottom_fixed_z_layer_count"),
        "relaxed_layer_count_from_constraints": _numeric_row_value(row, "relaxed_z_layer_count"),
        "constraint_layer_count": _numeric_row_value(row, "atomic_z_layer_count"),
        "fixed_constraint_source": source if pd.notna(fixed_count) and fixed_count > 0 else f"{source}_no_constraints",
        "fixed_layer_tolerance_A": tolerance if pd.notna(tolerance) else _FIXED_LAYER_TOLERANCE_A,
    }


def _fixed_constraint_metadata_from_summary(summary: Mapping[str, object], *, source: str) -> dict[str, Any]:
    fixed_count = _numeric_mapping_value(summary, "fixed_atom_count")
    fixed_layer_count = _numeric_mapping_value(summary, "fixed_z_layer_count")
    tolerance = _numeric_mapping_value(summary, "atomic_z_layer_tolerance_A")
    return {
        "fixed_atom_count": fixed_count,
        "fixed_layer_count": fixed_layer_count,
        "fixed_atom_fraction": _numeric_mapping_value(summary, "fixed_atom_fraction"),
        "fixed_atom_indices": summary.get("fixed_atom_indices"),
        "fixed_layer_indices_from_bottom": summary.get("fixed_z_layer_indices_from_bottom"),
        "fixed_layer_atom_counts": summary.get("fixed_z_layer_atom_counts"),
        "bottom_fixed_layer_count": _numeric_mapping_value(summary, "bottom_fixed_z_layer_count"),
        "relaxed_layer_count_from_constraints": _numeric_mapping_value(summary, "relaxed_z_layer_count"),
        "constraint_layer_count": _numeric_mapping_value(summary, "atomic_z_layer_count"),
        "fixed_constraint_source": source if pd.notna(fixed_count) and fixed_count > 0 else f"{source}_no_constraints",
        "fixed_layer_tolerance_A": tolerance if pd.notna(tolerance) else _FIXED_LAYER_TOLERANCE_A,
    }


def _numeric_row_value(row: pd.Series, column: str) -> float:
    if column not in row.index:
        return np.nan
    value = pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
    return float(value) if pd.notna(value) else np.nan


def _numeric_mapping_value(mapping: Mapping[str, object], key: str) -> float:
    if key not in mapping:
        return np.nan
    value = pd.to_numeric(pd.Series([mapping.get(key)]), errors="coerce").iloc[0]
    return float(value) if pd.notna(value) else np.nan


def _object_row_value(row: pd.Series, column: str) -> object | None:
    if column not in row.index:
        return None
    value = row.get(column)
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _empty_fixed_constraint_metadata(source: str = "") -> dict[str, Any]:
    return {
        "fixed_atom_count": np.nan,
        "fixed_layer_count": np.nan,
        "fixed_atom_fraction": np.nan,
        "fixed_atom_indices": None,
        "fixed_layer_indices_from_bottom": None,
        "fixed_layer_atom_counts": None,
        "bottom_fixed_layer_count": np.nan,
        "relaxed_layer_count_from_constraints": np.nan,
        "constraint_layer_count": np.nan,
        "fixed_constraint_source": source,
        "fixed_layer_tolerance_A": _FIXED_LAYER_TOLERANCE_A,
    }


def _fixed_constraint_metadata_from_atoms(value: object, *, source: str) -> dict[str, Any]:
    if value is None:
        return _empty_fixed_constraint_metadata()
    if not hasattr(value, "__len__"):
        return _empty_fixed_constraint_metadata()
    try:
        natoms = len(value)  # type: ignore[arg-type]
    except TypeError:
        return _empty_fixed_constraint_metadata()
    if natoms <= 0:
        return _empty_fixed_constraint_metadata()

    try:
        summary = fixed_atom_summary(value)  # type: ignore[arg-type]
    except Exception:
        summary = {}
    if summary:
        return _fixed_constraint_metadata_from_summary(summary, source=source)

    fixed_indices = _fixed_indices_from_atoms(value)
    z_values = _z_positions_from_atoms(value)
    inferred_fixed_layers = (
        numberofclusters(
            [
                z_values[index]
                for index in sorted(fixed_indices)
                if 0 <= index < len(z_values)
            ],
            tolerance=_FIXED_LAYER_TOLERANCE_A,
        )
        if z_values is not None
        else None
    )
    fixed_layers = (
        float(inferred_fixed_layers)
        if inferred_fixed_layers is not None
        else np.nan
    )
    return {
        "fixed_atom_count": float(len(fixed_indices)),
        "fixed_layer_count": fixed_layers,
        "fixed_atom_fraction": float(len(fixed_indices) / natoms) if natoms else np.nan,
        "fixed_atom_indices": sorted(fixed_indices),
        "fixed_layer_indices_from_bottom": None,
        "fixed_layer_atom_counts": None,
        "bottom_fixed_layer_count": np.nan,
        "relaxed_layer_count_from_constraints": np.nan,
        "constraint_layer_count": np.nan,
        "fixed_constraint_source": source if fixed_indices else f"{source}_no_constraints",
        "fixed_layer_tolerance_A": _FIXED_LAYER_TOLERANCE_A,
    }


def _fixed_indices_from_atoms(atoms: object) -> set[int]:
    constraints = getattr(atoms, "constraints", None)
    if constraints is None:
        return set()
    if not isinstance(constraints, (list, tuple)):
        constraints = [constraints]
    fixed: set[int] = set()
    for constraint in constraints:
        indices: object | None = None
        if hasattr(constraint, "get_indices"):
            try:
                indices = constraint.get_indices()
            except TypeError:
                indices = None
        if indices is None:
            indices = getattr(constraint, "indices", None)
        if indices is None:
            indices = getattr(constraint, "index", None)
        if indices is None:
            continue
        try:
            array = np.asarray(indices, dtype=int).reshape(-1)
        except (TypeError, ValueError):
            continue
        fixed.update(int(index) for index in array)
    return fixed


def _z_positions_from_atoms(atoms: object) -> list[float] | None:
    try:
        if hasattr(atoms, "get_positions"):
            positions = np.asarray(atoms.get_positions(), dtype=float)
        else:
            positions = np.asarray(atoms.positions, dtype=float)
    except (AttributeError, TypeError, ValueError):
        return None
    if positions.ndim != 2 or positions.shape[1] < 3:
        return None
    return [float(value) for value in positions[:, 2]]


def _fixed_constraint_metadata_from_vasp_path(path: object) -> dict[str, Any]:
    text = str(path or "")
    if not text:
        return _empty_fixed_constraint_metadata()
    base = Path(text)
    candidates = [base] if base.is_file() else [base / "CONTCAR", base / "POSCAR"]
    for candidate in candidates:
        try:
            if candidate.exists() and candidate.stat().st_size > 0:
                metadata = _fixed_constraint_metadata_from_poscar(candidate)
                if metadata["fixed_constraint_source"]:
                    return metadata
        except OSError:
            continue
    return _empty_fixed_constraint_metadata("missing_structure_file")


def _fixed_constraint_metadata_from_poscar(path: Path) -> dict[str, Any]:
    try:
        atoms = read_ase_structure(path)
    except Exception:
        return _empty_fixed_constraint_metadata("structure_read_error")
    try:
        summary = fixed_atom_summary(atoms)
    except Exception:
        return _empty_fixed_constraint_metadata("structure_parse_error")
    source = "poscar_fixatoms" if float(summary["fixed_atom_count"]) > 0 else "poscar_no_constraints"
    return _fixed_constraint_metadata_from_summary(summary, source=source)


def _parse_poscar_fixed_flags(lines: list[str]) -> tuple[list[float], set[int], bool] | None:
    if len(lines) < 8:
        return None
    try:
        scale = float(lines[1].split()[0])
        lattice = np.array([[float(value) for value in lines[i].split()[:3]] for i in range(2, 5)], dtype=float)
    except (IndexError, ValueError):
        return None
    if scale < 0:
        try:
            volume = abs(np.linalg.det(lattice))
        except np.linalg.LinAlgError:
            return None
        if volume <= 0:
            return None
        scale = (-scale / volume) ** (1.0 / 3.0)
    lattice = lattice * scale

    counts = _poscar_counts_from_line(lines[5])
    idx = 6
    if counts is None:
        if len(lines) < 9:
            return None
        counts = _poscar_counts_from_line(lines[6])
        idx = 7
    if counts is None:
        return None
    natoms = sum(counts)
    if natoms <= 0:
        return None

    selective = False
    if idx < len(lines) and lines[idx].strip().lower().startswith("s"):
        selective = True
        idx += 1
    if idx >= len(lines):
        return None
    direct = lines[idx].strip().lower().startswith("d")
    idx += 1
    atom_lines = lines[idx : idx + natoms]
    if len(atom_lines) < natoms:
        return None

    coords: list[list[float]] = []
    fixed_indices: set[int] = set()
    for atom_index, line in enumerate(atom_lines):
        tokens = line.split()
        if len(tokens) < 3:
            return None
        try:
            coords.append([float(tokens[0]), float(tokens[1]), float(tokens[2])])
        except ValueError:
            return None
        if selective and len(tokens) >= 6 and any(token.upper().startswith("F") for token in tokens[3:6]):
            fixed_indices.add(atom_index)
    coordinate_array = np.asarray(coords, dtype=float)
    cartesian = coordinate_array @ lattice if direct else coordinate_array * scale
    return [float(value) for value in cartesian[:, 2]], fixed_indices, selective


def _poscar_counts_from_line(line: str) -> list[int] | None:
    counts: list[int] = []
    for token in line.split():
        if not _INT_RE.match(token):
            return None
        counts.append(int(token))
    return counts or None


def _numeric_values_from_token(token: object) -> list[float]:
    text = str(token or "")
    if not text:
        return []
    normalized = re.sub(r"(?<=\d)p(?=\d)", ".", text)
    values: list[float] = []
    for match in re.finditer(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?", normalized):
        try:
            values.append(float(match.group(0)))
        except ValueError:
            continue
    return values


def _first_numeric_value(token: object) -> float:
    values = _numeric_values_from_token(token)
    if not values:
        return np.nan
    value = values[-1] if "sigma" in str(token).lower() else values[0]
    return int(value) if float(value).is_integer() else value


def _source_tokens_from_path(path: str) -> list[str]:
    parts = list(Path(path).parts)
    lowered = [part.lower() for part in parts]
    if "convergence" in lowered:
        parts = parts[: lowered.index("convergence")]
    if "Calculations" in parts:
        parts = parts[parts.index("Calculations") + 1 :]
    elif "calculations" in lowered:
        parts = parts[lowered.index("calculations") + 1 :]

    tokens = [part for part in parts if part not in {"/", ""}]

    for idx, token in enumerate(tokens):
        if token in {"gasphases"}:
            return tokens[idx:]
        if idx + 1 < len(tokens) and tokens[idx + 1] in {"slabs", "bulk", "cluster"}:
            return tokens[idx:]
    return tokens


def _slab_size_index(tokens: list[str]) -> int | None:
    for idx, token in enumerate(tokens):
        if _SLAB_SIZE_RE.match(str(token)):
            return idx
    return None


def _slab_layers_from_path(path: str) -> float:
    tokens = _source_tokens_from_path(path)
    idx = _slab_size_index(tokens)
    if idx is None:
        return np.nan
    match = _SLAB_SIZE_RE.match(tokens[idx])
    if not match:
        return np.nan
    return float(match.group("layers"))


def _slab_area_from_path(path: str) -> float:
    tokens = _source_tokens_from_path(path)
    idx = _slab_size_index(tokens)
    if idx is None:
        return np.nan
    match = _SLAB_SIZE_RE.match(tokens[idx])
    if not match:
        return np.nan
    return float(int(match.group("a")) * int(match.group("b")))


def _canonical_slab_thickness_series_path(path: str) -> str:
    return _canonicalized_source_path(path, slab_replacement="{layers}")


def _canonical_adsorbate_coverage_series_path(path: str) -> str:
    tokens = _source_tokens_from_path(path)
    idx = _slab_size_index(tokens)
    if idx is not None:
        tokens[idx] = "{coverage_cell}"
        for adsorbate_idx in range(idx + 1, len(tokens)):
            if tokens[adsorbate_idx] in _KNOWN_ADSORBATES:
                tokens = tokens[: adsorbate_idx + 1]
                break
    return "/".join(tokens)


def _canonicalized_source_path(path: str, *, slab_replacement: str) -> str:
    tokens = _source_tokens_from_path(path)
    idx = _slab_size_index(tokens)
    if idx is not None:
        match = _SLAB_SIZE_RE.match(tokens[idx])
        if match:
            tokens[idx] = f"{match.group('a')}x{match.group('b')}x{slab_replacement}"
    return "/".join(tokens)


def _infer_convergence_metadata(path: str) -> dict[str, Any]:
    tokens = _source_tokens_from_path(path)
    result: dict[str, Any] = {}
    if not tokens:
        return result

    if tokens[0] == "gasphases":
        if len(tokens) > 1:
            result["adsorbate_species"] = tokens[1]
        result["record_kind"] = "gas_reference"
        return result

    if len(tokens) >= 2 and tokens[1] == "bulk":
        result["M"] = tokens[0]
        result["record_kind"] = "bulk"
        return result

    if len(tokens) >= 5 and tokens[1] == "slabs":
        host = tokens[0]
        hkl = tokens[2]
        surface_token = tokens[3]
        slab_idx = _slab_size_index(tokens)
        modifier = "no Zn no Ga"
        clean = surface_token == "clean"
        if surface_token.endswith("-surface"):
            modifier = surface_token.removesuffix("-surface")
        result.update(
            {
                "M": host,
                "MO": modifier,
                "hkl": hkl,
                "clean": clean,
                "Surface Alloy": f"{host}-{hkl}-{'clean' if clean else modifier}",
                "record_kind": "clean_surface" if clean else "promoted_surface",
            }
        )
        if slab_idx is not None:
            result["Slab size"] = tokens[slab_idx]
            adsorbate = _adsorbate_from_tokens(tokens[slab_idx + 1 :])
            if adsorbate:
                result["adsorbate"] = True
                result["adsorbate_species"] = adsorbate
                result["record_kind"] = "adsorbed_surface"
                ads_idx = tokens.index(adsorbate, slab_idx + 1)
                result["adsorbate_ref"] = "-".join(tokens[:ads_idx])
            else:
                result["adsorbate"] = False
        return result

    return result


def _adsorbate_from_tokens(tokens: list[str]) -> str:
    for token in tokens:
        text = str(token)
        if text in _KNOWN_ADSORBATES:
            return text
    return ""


def _fill_missing_path_metadata(rows: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    if metadata.empty:
        return rows
    result = rows.copy()
    for column in metadata.columns:
        if column not in result.columns:
            result[column] = metadata[column]
            continue
        result[column] = result[column].where(~result[column].map(_is_missing_metadata_value), metadata[column])
    return result


def _is_missing_metadata_value(value: object) -> bool:
    if value is None or pd.isna(value):
        return True
    if isinstance(value, str):
        return value.strip() in {"", "nan", "None"}
    return False


def _as_mapping(value: object) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return {}
        if isinstance(parsed, Mapping):
            return parsed
    return {}


def _encut_from_row(row: pd.Series) -> float:
    params = row.get("parameters_dict") or {}
    if isinstance(params, Mapping) and params.get("encut") is not None:
        return _float_or_nan(params.get("encut"))
    if row.get("input_encut") is not None:
        value = _float_or_nan(row.get("input_encut"))
        if not math.isnan(value):
            return value
    if row.get("test_kind") in {"ecut", "reference_ecut"}:
        return _float_or_nan(row.get("parameter_value"))
    return np.nan


def _k_grid_from_row(row: pd.Series) -> str:
    params = row.get("parameters_dict") or {}
    kpts = params.get("kpts") if isinstance(params, Mapping) else None
    if isinstance(kpts, (list, tuple)) and len(kpts) >= 3:
        return "x".join(str(int(value)) for value in kpts[:3])
    input_kpts = row.get("input_kpoints_grid")
    if isinstance(input_kpts, (list, tuple)) and len(input_kpts) >= 3:
        return "x".join(str(int(value)) for value in input_kpts[:3])
    if row.get("test_kind") not in {"kpoints", "reference_kpoints"} or pd.isna(row.get("parameter_value")):
        return ""
    n = int(row.get("parameter_value"))
    variant = str(row.get("series_variant") or "")
    if variant.split("/")[0] == "a":
        return f"{n}x1x1"
    if variant.split("/")[0] == "b":
        return f"1x{n}x1"
    if variant.split("/")[0] == "c":
        return f"1x1x{n}"
    if variant.split("/")[0] == "ab":
        return f"{n}x{n}x1"
    source = str(row.get("source_label") or "")
    pre = str(row.get("pre_convergence_path") or "")
    is_surface = source.startswith("surface") or "/slabs/" in pre
    return f"{n}x{n}x{1 if is_surface else n}"


def _k_components_from_grid(k_grid: object) -> tuple[float, float, float]:
    text = str(k_grid or "")
    if not text:
        return (np.nan, np.nan, np.nan)
    try:
        values = [float(part) for part in text.split("x")[:3]]
    except ValueError:
        return (np.nan, np.nan, np.nan)
    if len(values) < 3:
        return (np.nan, np.nan, np.nan)
    return tuple(value if value > 0.0 else np.nan for value in values[:3])  # type: ignore[return-value]


def _k_metric(k_grid: object) -> float:
    text = str(k_grid or "")
    if not text:
        return np.nan
    try:
        values = [float(part) for part in text.split("x")]
    except ValueError:
        return np.nan
    if len(values) < 3:
        return np.nan
    in_plane = values[:2] if values[2] == 1 else values[:3]
    return float(min(in_plane))


def _cell_lengths_from_row(row: pd.Series) -> tuple[float, float, float]:
    for column in ("CONTCAR", "struc"):
        if column not in row.index:
            continue
        lengths = _cell_lengths(row.get(column))
        if any(not math.isnan(value) for value in lengths):
            return lengths
    return (np.nan, np.nan, np.nan)


def _cell_lengths(value: object) -> tuple[float, float, float]:
    if value is None:
        return (np.nan, np.nan, np.nan)
    try:
        if hasattr(value, "get_cell"):
            cell = value.get_cell()
        else:
            cell = getattr(value, "cell", None)
        if cell is None:
            return (np.nan, np.nan, np.nan)
        if hasattr(cell, "lengths"):
            raw_lengths = cell.lengths()
        else:
            cell_array = np.asarray(cell, dtype=float)
            if cell_array.ndim == 1:
                raw_lengths = cell_array
            else:
                raw_lengths = np.linalg.norm(cell_array, axis=1)
        lengths = np.asarray(raw_lengths, dtype=float).reshape(-1)
    except (AttributeError, TypeError, ValueError, np.linalg.LinAlgError):
        return (np.nan, np.nan, np.nan)
    if len(lengths) < 3:
        return (np.nan, np.nan, np.nan)
    return tuple(float(value) if value > 0.0 else np.nan for value in lengths[:3])  # type: ignore[return-value]


def _natoms_from_row(row: pd.Series) -> float:
    for column in ("natoms", "CONTCAR", "struc"):
        if column not in row.index:
            continue
        value = row.get(column)
        if column == "natoms":
            n = _float_or_nan(value)
            if not math.isnan(n):
                return n
        try:
            n = len(value)  # type: ignore[arg-type]
        except TypeError:
            continue
        if n > 0:
            return float(n)
    return np.nan


def _bool_series(series: pd.Series) -> pd.Series:
    if series.empty:
        return pd.Series(dtype=bool)
    if series.dtype == bool:
        return series.fillna(False)
    return series.map(_truthy).fillna(False).astype(bool)


def _truthy(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    return text in {"true", "1", "yes", "y"}


def _element_count_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if str(column) in _ELEMENT_SYMBOLS]


def _coerce_reference_mapping(
    references: Mapping[str, float] | pd.DataFrame | None,
) -> dict[str, float]:
    if references is None:
        return {}
    if isinstance(references, pd.DataFrame):
        if references.empty:
            return {}
        if {"element", "reference_eV_per_atom"}.issubset(references.columns):
            key_column = "element"
            value_column = "reference_eV_per_atom"
        elif {"key", "reference_eV"}.issubset(references.columns):
            key_column = "key"
            value_column = "reference_eV"
        elif {"adsorbate", "reference_eV"}.issubset(references.columns):
            key_column = "adsorbate"
            value_column = "reference_eV"
        else:
            return {}
        result: dict[str, float] = {}
        for _, row in references.iterrows():
            key = str(row[key_column]).strip()
            value = _float_or_nan(row[value_column])
            if key and not math.isnan(value):
                result[key] = value
        return result
    result = {}
    for key, value in references.items():
        number = _float_or_nan(value)
        if str(key).strip() and not math.isnan(number):
            result[str(key).strip()] = number
    return result


def _lookup_reference_energy(
    reference_map: Mapping[str, float],
    row: pd.Series,
    *,
    keys: tuple[str, ...],
) -> tuple[float, str]:
    if not reference_map:
        return np.nan, ""
    for key in keys:
        value = row.get(key)
        if value is None or pd.isna(value):
            continue
        text = str(value)
        if text in reference_map:
            return float(reference_map[text]), text
    return np.nan, ""


def _element_count_delta(row: pd.Series, ref: pd.Series) -> dict[str, float]:
    elements = sorted(
        {
            str(column)
            for column in set(row.index).union(set(ref.index))
            if str(column) in _ELEMENT_SYMBOLS
        }
    )
    delta: dict[str, float] = {}
    for element in elements:
        row_count = _element_count(row, element)
        ref_count = _element_count(ref, element)
        if not math.isnan(row_count) and not math.isnan(ref_count):
            delta[element] = row_count - ref_count
    return delta


def _element_count(row: pd.Series, element: str) -> float:
    if element in row.index:
        value = _float_or_nan(row.get(element))
        if not math.isnan(value):
            return value
    formula_counts = _parse_simple_formula(row.get("Formula"))
    if element in formula_counts:
        formula_total = sum(formula_counts.values())
        natoms = _float_or_nan(row.get("natoms"))
        if math.isnan(natoms) or math.isclose(formula_total, natoms, abs_tol=1e-6):
            return formula_counts[element]
    return 0.0


def _parse_simple_formula(formula: object) -> dict[str, float]:
    text = str(formula or "").strip()
    if not text or text == "0":
        return {}
    counts: dict[str, float] = {}
    matched = False
    for element, raw_count in _FORMULA_TOKEN_RE.findall(text):
        matched = True
        count = float(raw_count) if raw_count else 1.0
        counts[element] = counts.get(element, 0.0) + count
    if not matched:
        return {}
    return counts


def _format_count_delta(delta: Mapping[str, float]) -> str:
    parts = []
    for element, value in sorted(delta.items()):
        if math.isclose(value, round(value), abs_tol=1e-9):
            formatted = str(int(round(value)))
        else:
            formatted = f"{value:g}"
        parts.append(f"{element}:{formatted}")
    return ",".join(parts)


def _ordered_unique_parameters(group: pd.DataFrame) -> pd.DataFrame:
    ordered = group.copy()
    ordered["parameter_value"] = pd.to_numeric(ordered["parameter_value"], errors="coerce")
    ordered = ordered[ordered["parameter_value"].notna()].sort_values(
        ["parameter_value", "Name"], kind="mergesort"
    )
    return ordered.drop_duplicates("parameter_value", keep="last")


def _previous_difference_row(ordered: pd.DataFrame, final_row: pd.Series) -> pd.Series:
    """Return the row used for the final-step energy-difference comparison."""

    if len(ordered) < 2:
        return final_row
    if str(final_row.get("test_kind", "")).strip() != "slab_thickness":
        return ordered.iloc[-2]

    final_parameter = _float_or_nan(final_row.get("parameter_value"))
    if math.isnan(final_parameter):
        return ordered.iloc[-2]
    final_integer = round(final_parameter)
    if not math.isclose(final_parameter, final_integer, abs_tol=1e-9):
        return ordered.iloc[-2]

    previous_rows = ordered.iloc[:-1].copy()
    previous_parameters = pd.to_numeric(previous_rows["parameter_value"], errors="coerce")
    same_parity_mask = previous_parameters.map(
        lambda value: (
            pd.notna(value)
            and math.isclose(float(value), round(float(value)), abs_tol=1e-9)
            and int(round(float(value))) % 2 == int(final_integer) % 2
        )
    )
    same_parity = previous_rows[same_parity_mask]
    if same_parity.empty:
        return ordered.iloc[-2]
    return same_parity.iloc[-1]


def _match_by_name_parameter(refs: pd.DataFrame, ref_name: object, row: pd.Series) -> pd.Series | None:
    if ref_name is None or pd.isna(ref_name):
        return None
    candidates = refs[
        refs["production_name"].eq(str(ref_name))
        & refs["test_kind"].eq(row.get("test_kind"))
        & pd.to_numeric(refs["parameter_value"], errors="coerce").eq(
            _float_or_nan(row.get("parameter_value"))
        )
    ].copy()
    if candidates.empty:
        return None
    candidates["_same_variant"] = candidates["series_variant"].eq(row.get("series_variant"))
    candidates["_same_grid"] = candidates["k_grid"].eq(row.get("k_grid"))
    candidates = candidates.sort_values(
        ["_same_variant", "_same_grid", "source_label"],
        ascending=[False, False, True],
    )
    return candidates.iloc[0]


def _match_clean_surface_reference(refs: pd.DataFrame, row: pd.Series) -> pd.Series | None:
    candidates = refs[
        refs["M"].astype(str).eq(str(row.get("M")))
        & refs["hkl"].astype(str).eq(str(row.get("hkl")))
        & refs["Slab size"].astype(str).eq(str(row.get("Slab size")))
        & refs["test_kind"].eq(row.get("test_kind"))
        & pd.to_numeric(refs["parameter_value"], errors="coerce").eq(
            _float_or_nan(row.get("parameter_value"))
        )
    ].copy()
    if candidates.empty:
        return None
    candidates["_same_variant"] = candidates["series_variant"].eq(row.get("series_variant"))
    candidates["_same_grid"] = candidates["k_grid"].eq(row.get("k_grid"))
    candidates["_same_source"] = candidates["source_label"].eq(row.get("source_label"))
    candidates = candidates.sort_values(
        ["_same_variant", "_same_grid", "_same_source"],
        ascending=[False, False, False],
    )
    return candidates.iloc[0]


def _difference_row(
    row: pd.Series,
    ref: pd.Series,
    *,
    metric_name: str,
    metric_eV: float,
    reference_note: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    metric_series_id = "|".join(
        [
            metric_name,
            str(row.get("series_label") or row.get("production_name", "")),
            str(ref.get("series_label") or ref.get("production_name", "")),
            str(row.get("test_kind", "")),
            str(row.get("series_variant", "")),
        ]
    )
    result = {
        "metric_series_id": metric_series_id,
        "metric_name": metric_name,
        "source_label": row.get("source_label", ""),
        "pre_convergence_path": row.get("pre_convergence_path", ""),
        "test_kind": row.get("test_kind", ""),
        "series_variant": row.get("series_variant", ""),
        "parameter_value": row.get("parameter_value", np.nan),
        "encut_eV": row.get("encut_eV", np.nan),
        "k_grid": row.get("k_grid", ""),
        "k1": row.get("k1", np.nan),
        "k2": row.get("k2", np.nan),
        "k3": row.get("k3", np.nan),
        "cell_a_A": row.get("cell_a_A", np.nan),
        "cell_b_A": row.get("cell_b_A", np.nan),
        "cell_c_A": row.get("cell_c_A", np.nan),
        "a_over_k1_A": row.get("a_over_k1_A", np.nan),
        "b_over_k2_A": row.get("b_over_k2_A", np.nan),
        "c_over_k3_A": row.get("c_over_k3_A", np.nan),
        "max_inplane_kpoint_spacing_A": row.get("max_inplane_kpoint_spacing_A", np.nan),
        "reference_k_grid": ref.get("k_grid", ""),
        "reference_a_over_k1_A": ref.get("a_over_k1_A", np.nan),
        "reference_b_over_k2_A": ref.get("b_over_k2_A", np.nan),
        "reference_c_over_k3_A": ref.get("c_over_k3_A", np.nan),
        "metric_eV": metric_eV,
        "Name": row.get("Name", ""),
        "reference_name": ref.get("Name", ""),
        "series_label": row.get("series_label", ""),
        "reference_series_label": ref.get("series_label", ""),
        "Path": row.get("Path", ""),
        "reference_path": ref.get("Path", ""),
        "adsorbate_species": row.get("adsorbate_species", ""),
        "Surface Alloy": row.get("Surface Alloy", ""),
        "M": row.get("M", ""),
        "MO": row.get("MO", ""),
        "hkl": row.get("hkl", ""),
        "Slab size": row.get("Slab size", ""),
        "ML": row.get("ML", np.nan),
        "E_eV": row.get("E", np.nan),
        "reference_E_eV": ref.get("E", np.nan),
        "reference_note": reference_note,
    }
    result.update(extra or {})
    return result


def _friendly_series_label(series_id: object) -> str:
    text = str(series_id)
    for marker in ("/Calculations/", "/calculations/"):
        if marker in text:
            text = text.split(marker, 1)[1]
    home_prefix = f"{Path.home()}/"
    if text.startswith(home_prefix):
        text = f"~/{text[len(home_prefix):]}"
    return text


def _status(value: float, strict: float, loose: float) -> str:
    if pd.isna(value):
        return "insufficient"
    eps = 1e-9
    if value <= strict + eps:
        return "strict"
    if value <= loose + eps:
        return "loose"
    return "not_converged"


def _round_or_nan(value: object, ndigits: int) -> float:
    number = _float_or_nan(value)
    if math.isnan(number):
        return np.nan
    return round(number, ndigits)


def _float_or_nan(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _empty_rows() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "source_label",
            "pre_convergence_path",
            "series_path",
            "test_kind",
            "series_variant",
            "parameter_value",
            "encut_eV",
            "k_grid",
            "k1",
            "k2",
            "k3",
            "k_metric",
            "cell_a_A",
            "cell_b_A",
            "cell_c_A",
            "a_over_k1_A",
            "b_over_k2_A",
            "c_over_k3_A",
            "max_inplane_kpoint_spacing_A",
            "series_id",
            "series_label",
            "production_name",
            "Name",
            "Path",
            "Formula",
            "E",
            "E_per_atom",
            "E_per_area",
            "natoms",
            "fmax",
            "Area",
            "clean_bool",
            "adsorbate_bool",
            "usable",
        ]
    )


def _empty_total_summary() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "series_id",
            "series_label",
            "source_label",
            "test_kind",
            "rows",
            "usable_rows",
            "final_parameter",
            "final_k_grid",
            "final_k1",
            "final_k2",
            "final_k3",
            "final_cell_a_A",
            "final_cell_b_A",
            "final_cell_c_A",
            "final_a_over_k1_A",
            "final_b_over_k2_A",
            "final_c_over_k3_A",
            "final_max_inplane_kpoint_spacing_A",
            "delta_last_meV_per_atom",
            "energy_span_meV_per_atom",
            "status",
        ]
    )


def _insufficient_total_summary(series_id: str, group: pd.DataFrame) -> dict[str, Any]:
    first = group.iloc[0]
    return {
        "series_id": series_id,
        "series_label": first.get("series_label", series_id),
        "source_label": first.get("source_label", ""),
        "test_kind": first.get("test_kind", ""),
        "series_variant": first.get("series_variant", ""),
        "rows": int(len(group)),
        "usable_rows": int(len(group)),
        "parameter_min": _round_or_nan(group["parameter_value"].min(), 4),
        "previous_parameter": np.nan,
        "final_parameter": _round_or_nan(group["parameter_value"].max(), 4),
        "final_k_grid": first.get("k_grid", ""),
        "final_k1": _round_or_nan(first.get("k1"), 4),
        "final_k2": _round_or_nan(first.get("k2"), 4),
        "final_k3": _round_or_nan(first.get("k3"), 4),
        "final_encut_eV": _round_or_nan(first.get("encut_eV"), 4),
        "final_cell_a_A": _round_or_nan(first.get("cell_a_A"), 6),
        "final_cell_b_A": _round_or_nan(first.get("cell_b_A"), 6),
        "final_cell_c_A": _round_or_nan(first.get("cell_c_A"), 6),
        "final_a_over_k1_A": _round_or_nan(first.get("a_over_k1_A"), 6),
        "final_b_over_k2_A": _round_or_nan(first.get("b_over_k2_A"), 6),
        "final_c_over_k3_A": _round_or_nan(first.get("c_over_k3_A"), 6),
        "final_max_inplane_kpoint_spacing_A": _round_or_nan(
            first.get("max_inplane_kpoint_spacing_A"),
            6,
        ),
        "final_E_eV": _round_or_nan(first.get("E"), 8),
        "final_E_per_atom_eV": _round_or_nan(first.get("E_per_atom"), 8),
        "delta_last_meV_per_cell": np.nan,
        "delta_last_meV_per_atom": np.nan,
        "energy_span_meV_per_atom": np.nan,
        "strict_total_converged": False,
        "loose_total_converged": False,
        "status": "insufficient",
        "Name": first.get("Name", ""),
        "Surface Alloy": first.get("Surface Alloy", ""),
        "M": first.get("M", ""),
        "MO": first.get("MO", ""),
        "hkl": first.get("hkl", ""),
        "Slab size": first.get("Slab size", ""),
        "Formula": first.get("Formula", ""),
    }


def _empty_difference_detail() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "metric_series_id",
            "metric_name",
            "source_label",
            "pre_convergence_path",
            "test_kind",
            "series_variant",
            "parameter_value",
            "encut_eV",
            "k_grid",
            "k1",
            "k2",
            "k3",
            "cell_a_A",
            "cell_b_A",
            "cell_c_A",
            "a_over_k1_A",
            "b_over_k2_A",
            "c_over_k3_A",
            "max_inplane_kpoint_spacing_A",
            "reference_k_grid",
            "reference_a_over_k1_A",
            "reference_b_over_k2_A",
            "reference_c_over_k3_A",
            "metric_eV",
            "Name",
            "reference_name",
            "series_label",
            "reference_series_label",
            "Path",
            "reference_path",
            "adsorbate_species",
            "Surface Alloy",
            "M",
            "MO",
            "hkl",
            "Slab size",
            "ML",
            "E_eV",
            "reference_E_eV",
            "reference_note",
            "adsorbate_reference_eV",
            "adsorbate_reference_key",
            "stoichiometry_correction_eV",
            "element_count_delta",
            "missing_element_references",
        ]
    )


def _empty_difference_summary() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "metric_series_id",
            "metric_name",
            "series_label",
            "reference_series_label",
            "test_kind",
            "rows",
            "usable_rows",
            "final_parameter",
            "final_k_grid",
            "final_k1",
            "final_k2",
            "final_k3",
            "final_cell_a_A",
            "final_cell_b_A",
            "final_cell_c_A",
            "final_a_over_k1_A",
            "final_b_over_k2_A",
            "final_c_over_k3_A",
            "final_max_inplane_kpoint_spacing_A",
            "final_metric_eV",
            "delta_last_meV",
            "energy_span_meV",
            "status",
        ]
    )
