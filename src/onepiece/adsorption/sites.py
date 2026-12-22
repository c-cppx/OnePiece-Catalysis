"""ASE-native adsorption-site descriptors for DataFrame workflows."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from ase import Atoms
from ase.neighborlist import neighbor_list

DEFAULT_ADSORBATE_ELEMENTS = ("C", "H", "O")


def adsorption_site_from_structure(
    atoms: Atoms,
    *,
    cutoff_A: float = 2.2,
    adsorbate_elements: Iterable[str] = DEFAULT_ADSORBATE_ELEMENTS,
    metal_elements: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Return metal contacts within ``cutoff_A`` of adsorbate C/H/O atoms.

    The unique contacted metal atoms define atop (1), bridge (2), hollow (3),
    or ``N-fold`` sites. Distances use ASE minimum-image convention.
    """

    if not isinstance(atoms, Atoms):
        raise TypeError("atoms must be an ASE Atoms object")
    if not np.isfinite(float(cutoff_A)) or float(cutoff_A) <= 0:
        raise ValueError("cutoff_A must be a finite positive distance")
    adsorbate_set = {str(symbol) for symbol in adsorbate_elements}
    symbols = atoms.get_chemical_symbols()
    adsorbate_indices = [
        index for index, symbol in enumerate(symbols) if symbol in adsorbate_set
    ]
    declared_metals = (
        {str(symbol) for symbol in metal_elements}
        if metal_elements is not None
        else set(symbols) - adsorbate_set
    )
    metal_indices = [
        index for index, symbol in enumerate(symbols) if symbol in declared_metals
    ]
    adsorbate_index_set = set(adsorbate_indices)
    metal_index_set = set(metal_indices)
    contacts: dict[tuple[int, int], float] = {}
    if adsorbate_indices and metal_indices:
        first, second, distances = neighbor_list("ijd", atoms, float(cutoff_A))
        for left, right, distance in zip(first, second, distances, strict=True):
            left_i, right_i = int(left), int(right)
            if left_i in adsorbate_index_set and right_i in metal_index_set:
                key = (left_i, right_i)
                contacts[key] = min(float(distance), contacts.get(key, np.inf))
    contacted_metals = sorted({metal for _, metal in contacts})
    coordination = len(contacted_metals)
    site_type = {
        0: "unbound",
        1: "atop",
        2: "bridge",
        3: "hollow",
        4: "fourfold",
    }.get(coordination, f"{coordination}-fold")
    metal_symbols = [symbols[index] for index in contacted_metals]
    composition = "-".join(sorted(metal_symbols))
    site = site_type if not composition else f"{site_type} {composition}"
    ordered_contacts = sorted(
        (
            {
                "adsorbate_index": adsorbate,
                "adsorbate_element": symbols[adsorbate],
                "metal_index": metal,
                "metal_element": symbols[metal],
                "distance_A": distance,
            }
            for (adsorbate, metal), distance in contacts.items()
        ),
        key=lambda item: (item["distance_A"], item["adsorbate_index"], item["metal_index"]),
    )
    return {
        "adsorption_site": site,
        "adsorption_site_type": site_type,
        "adsorption_site_coordination": coordination,
        "adsorption_site_metals": composition,
        "adsorption_site_metal_indices": contacted_metals,
        "adsorption_site_adsorbate_indices": adsorbate_indices,
        "adsorption_site_contacts": ordered_contacts,
        "adsorption_site_min_distance_A": (
            min((item["distance_A"] for item in ordered_contacts), default=np.nan)
        ),
    }


def add_adsorption_site_columns(
    frame: pd.DataFrame,
    *,
    structure_column: str = "struc",
    cutoff_A: float = 2.2,
    adsorbate_elements: Iterable[str] = DEFAULT_ADSORBATE_ELEMENTS,
    metal_elements: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Add adsorption-site contact columns without mutating ``frame``."""

    if structure_column not in frame.columns:
        raise KeyError(f"Missing structure column: {structure_column}")
    result = frame.copy()
    rows: list[dict[str, Any]] = []
    for atoms in result[structure_column]:
        if isinstance(atoms, Atoms):
            rows.append(
                adsorption_site_from_structure(
                    atoms,
                    cutoff_A=cutoff_A,
                    adsorbate_elements=adsorbate_elements,
                    metal_elements=metal_elements,
                )
            )
        else:
            rows.append(
                {
                    "adsorption_site": pd.NA,
                    "adsorption_site_type": pd.NA,
                    "adsorption_site_coordination": pd.NA,
                    "adsorption_site_metals": pd.NA,
                    "adsorption_site_metal_indices": pd.NA,
                    "adsorption_site_adsorbate_indices": pd.NA,
                    "adsorption_site_contacts": pd.NA,
                    "adsorption_site_min_distance_A": np.nan,
                }
            )
    descriptors = pd.DataFrame(rows, index=result.index)
    for column in descriptors.columns:
        result[column] = descriptors[column]
    return result


def add_adsorption_site_average_bader_charge(
    frame: pd.DataFrame,
    *,
    site_indices_column: str = "adsorption_site_metal_indices",
    charge_column: str = "atomic_charges",
    source_column: str = "charge_source_used",
    required_source: str = "acf",
    output_column: str = "average_adsorption_site_metal_Bader_charge_e",
) -> pd.DataFrame:
    """Average materialized Bader charges over contacted site-metal atoms.

    The atom indices must originate from :func:`add_adsorption_site_columns`.
    Charges are consumed from the crawl/HDF and no calculation files are read.
    Rows without an ACF-derived charge vector or a valid contacted metal site
    receive ``NaN``.
    """

    missing = [
        column
        for column in (site_indices_column, charge_column)
        if column not in frame.columns
    ]
    if missing:
        raise KeyError(f"Missing adsorption-site Bader columns: {missing}")
    result = frame.copy()
    def normalized_array(value: object, dtype: type) -> list[object]:
        try:
            return np.asarray(value, dtype=dtype).reshape(-1).tolist()
        except (TypeError, ValueError):
            return []

    positions = pd.RangeIndex(len(result))
    sites = pd.DataFrame(
        {
            "_row_position": positions,
            "atom_index": result[site_indices_column].map(
                lambda value: normalized_array(value, int)
            ),
        }
    ).explode("atom_index")
    charges = pd.DataFrame(
        {
            "_row_position": positions,
            "charge": result[charge_column].map(
                lambda value: normalized_array(value, float)
            ),
        }
    ).explode("charge")
    charges["atom_index"] = charges.groupby("_row_position", sort=False).cumcount()
    selected = sites.merge(
        charges, on=["_row_position", "atom_index"], how="inner", validate="many_to_one"
    )
    selected["charge"] = pd.to_numeric(selected["charge"], errors="coerce")
    averages = selected.groupby("_row_position", sort=False)["charge"].mean()
    if source_column in result.columns:
        valid_source = (
            result[source_column]
            .astype("string")
            .str.strip()
            .str.casefold()
            .eq(required_source.casefold())
            .to_numpy()
        )
    else:
        valid_source = np.ones(len(result), dtype=bool)
    output = averages.reindex(positions).where(valid_source)
    result[output_column] = output.to_numpy(dtype=float)
    return result
