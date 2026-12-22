"""Adsorbate-label extraction and multiplicity validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

DEFAULT_ADSORBATE_COMPOSITIONS: dict[str, dict[str, int]] = {
    "C": {"C": 1}, "CH": {"C": 1, "H": 1}, "CH2": {"C": 1, "H": 2},
    "CH3": {"C": 1, "H": 3}, "CH4": {"C": 1, "H": 4},
    "CO": {"C": 1, "O": 1}, "CO2": {"C": 1, "O": 2},
    "COH": {"C": 1, "H": 1, "O": 1}, "COOH": {"C": 1, "H": 1, "O": 2},
    "HCO": {"C": 1, "H": 1, "O": 1}, "HCOH": {"C": 1, "H": 2, "O": 1},
    "HCOO": {"C": 1, "H": 1, "O": 2}, "HCOOH": {"C": 1, "H": 2, "O": 2},
    "HCOOH_trans": {"C": 1, "H": 2, "O": 2},
    "H2CO": {"C": 1, "H": 2, "O": 1}, "H2COH": {"C": 1, "H": 3, "O": 1},
    "H2COO": {"C": 1, "H": 2, "O": 2}, "H2COOH": {"C": 1, "H": 3, "O": 2},
    "CH3O": {"C": 1, "H": 3, "O": 1}, "OCH3": {"C": 1, "H": 3, "O": 1},
    "CH3OH": {"C": 1, "H": 4, "O": 1}, "H3COH": {"C": 1, "H": 4, "O": 1},
    "H2O": {"H": 2, "O": 1}, "H2Ocentered": {"H": 2, "O": 1},
    "H": {"H": 1}, "H2": {"H": 2}, "Hx2": {"H": 2}, "Hx4": {"H": 4},
    "O": {"O": 1}, "O2": {"O": 2}, "Ox2": {"O": 2}, "Ox3": {"O": 3},
    "Ox4": {"O": 4}, "Ox8": {"O": 8}, "OH": {"H": 1, "O": 1},
    "OHx2": {"H": 2, "O": 2}, "CN": {"C": 1}, "CNx2": {"C": 2},
    "H2NCO": {"C": 1, "H": 2, "O": 1},
    "HOCH2OH": {"C": 1, "H": 4, "O": 2},
    "OCH3OH": {"C": 1, "H": 4, "O": 2},
    "HOCHOH": {"C": 1, "H": 3, "O": 2},
    "HOC2HOH": {"C": 2, "H": 3, "O": 2},
    "OCOCH3": {"C": 2, "H": 3, "O": 2},
    "HCOOCH3": {"C": 2, "H": 4, "O": 2},
    "CO_H": {"C": 1, "H": 1, "O": 1}, "CO_O": {"C": 1, "O": 2},
    "CO_Ox2": {"C": 1, "O": 3}, "O_CO": {"C": 1, "O": 2},
    "Ox2_CO": {"C": 1, "O": 3}, "Ox4_CO": {"C": 1, "O": 5},
    "OH_CO": {"C": 1, "H": 1, "O": 2}, "OH_H": {"H": 2, "O": 1},
    "CH3O_H": {"C": 1, "H": 4, "O": 1},
    "HCOOH_H": {"C": 1, "H": 3, "O": 2},
    "H2CO_H": {"C": 1, "H": 3, "O": 1},
    "H2CO_OH": {"C": 1, "H": 3, "O": 2},
    "HCO_OH": {"C": 1, "H": 2, "O": 2}, "C_O": {"C": 1, "O": 1},
    "H2COOH_H": {"C": 1, "H": 4, "O": 2},
    "HCO_O": {"C": 1, "H": 1, "O": 2}, "HC_O": {"C": 1, "H": 1, "O": 1},
    "HCOO_H": {"C": 1, "H": 2, "O": 2},
    "HCOO_H2": {"C": 1, "H": 3, "O": 2},
    "H3CO_H": {"C": 1, "H": 4, "O": 1}, "HCO_H": {"C": 1, "H": 2, "O": 1},
    "HCOO_CO": {"C": 2, "H": 1, "O": 3},
    "H2C_O": {"C": 1, "H": 2, "O": 1}, "CH2_O": {"C": 1, "H": 2, "O": 1},
    "CH3_O": {"C": 1, "H": 3, "O": 1}, "CH_O": {"C": 1, "H": 1, "O": 1},
    "OHGaO": {"H": 1, "O": 2}, "OHAlO": {"H": 1, "O": 2},
}
DEFAULT_ADSORBATE_NATOMS = {
    label: sum(composition.values())
    for label, composition in DEFAULT_ADSORBATE_COMPOSITIONS.items()
}
DEFAULT_EXCLUDED_LABELS = ("CI", "Ovac", "H_min_distance")


def extract_adsorbate_from_name(
    frame: pd.DataFrame,
    *,
    name_column: str = "Name",
    output_column: str = "ads",
    adsorbate_natoms: Mapping[str, int] | None = None,
    excluded_labels: Sequence[str] = DEFAULT_EXCLUDED_LABELS,
) -> pd.DataFrame:
    """Extract the first exact hyphen-delimited adsorbate label from ``Name``."""
    result = frame.copy()
    labels = set(adsorbate_natoms or DEFAULT_ADSORBATE_NATOMS)
    excluded = set(map(str, excluded_labels))
    result[output_column] = result[name_column].astype(str).map(
        lambda name: next(
            (token for token in reversed(name.split("-")) if token in labels and token not in excluded),
            np.nan,
        )
    )
    return result


def add_adsorbate_natoms(
    frame: pd.DataFrame,
    *,
    adsorbate_column: str = "ads",
    adsorbate_elements: Sequence[str] = ("C", "H", "O"),
    adsorbate_natoms: Mapping[str, int] | None = None,
    compositions: Mapping[str, Mapping[str, int]] | None = None,
    reference_id_column: str = "surface_ref_row_id",
    row_id_column: str = "workspace_row_id",
    output_column: str = "adsN",
    multiplicity_column: str = "nAds",
) -> pd.DataFrame:
    """Add atoms per adsorbate and validated adsorbate multiplicity.

    ``adsN`` is the configured number of selected-element atoms in one labeled
    adsorbate. ``nAds`` is the common integer ratio between row-minus-reference
    element counts and the label composition. Any inconsistent ratio is NaN.
    """
    result = frame.copy()
    natoms = dict(adsorbate_natoms or DEFAULT_ADSORBATE_NATOMS)
    formulae = {key: dict(value) for key, value in (compositions or DEFAULT_ADSORBATE_COMPOSITIONS).items()}
    elements = tuple(map(str, adsorbate_elements))
    references = result.drop_duplicates(row_id_column).set_index(row_id_column)
    result[output_column] = result[adsorbate_column].map(natoms).astype(float)
    multiplicities: list[float] = []
    for _, row in result.iterrows():
        label = str(row.get(adsorbate_column, ""))
        composition = formulae.get(label)
        reference_id = row.get(reference_id_column)
        has_deltas = all(f"delta_{element}" in result.columns for element in elements)
        if composition is None or (not has_deltas and reference_id not in references.index):
            multiplicities.append(np.nan)
            continue
        if sum(int(composition.get(element, 0)) for element in elements) != natoms.get(label):
            multiplicities.append(np.nan)
            continue
        reference = references.loc[reference_id] if reference_id in references.index else pd.Series(dtype=float)
        ratios: list[float] = []
        valid = True
        for element in elements:
            delta_column = f"delta_{element}"
            delta = pd.to_numeric(row.get(delta_column), errors="coerce")
            if pd.isna(delta):
                delta = pd.to_numeric(row.get(element), errors="coerce") - pd.to_numeric(reference.get(element), errors="coerce")
            expected = int(composition.get(element, 0))
            if pd.isna(delta) or delta < 0 or (expected == 0 and not np.isclose(delta, 0.0)):
                valid = False
                break
            if expected:
                ratios.append(float(delta) / expected)
        if not valid or not ratios or not all(np.isclose(value, ratios[0]) for value in ratios):
            multiplicities.append(np.nan)
            continue
        count = ratios[0]
        multiplicities.append(float(round(count)) if count > 0 and np.isclose(count, round(count)) else np.nan)
    result[multiplicity_column] = multiplicities
    return result
