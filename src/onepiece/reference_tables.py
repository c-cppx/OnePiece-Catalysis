"""Canonical schemas for reusable gas and elemental bulk reference tables."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

BULK_REFERENCE_COLUMNS = (
    "species",
    "energy_eV_per_atom",
    "energy_basis",
    "reference_name",
    "reference_source_row",
)

GAS_REFERENCE_COLUMNS = (
    "gas_species",
    "gas_reference_name",
    "gas_reference_status",
    "gas_reference_candidate_count",
    "gas_reference_G_eV",
    "gas_reference_E_eV",
    "gas_reference_Path",
    "gas_reference_row_id",
    "temperature_K",
)


def empty_reference_table(kind: str) -> pd.DataFrame:
    """Return an empty table with the canonical reference schema."""
    if kind == "gas":
        return pd.DataFrame(columns=GAS_REFERENCE_COLUMNS)
    if kind == "bulk":
        return pd.DataFrame(columns=BULK_REFERENCE_COLUMNS)
    raise ValueError("Reference-table kind must be 'gas' or 'bulk'")


def validate_reference_table(frame: pd.DataFrame, *, kind: str) -> pd.DataFrame:
    """Validate and order a gas or bulk reference table without changing values."""
    expected: Sequence[str]
    if kind == "gas":
        expected = GAS_REFERENCE_COLUMNS
    elif kind == "bulk":
        expected = BULK_REFERENCE_COLUMNS
    else:
        raise ValueError("Reference-table kind must be 'gas' or 'bulk'")
    missing = [column for column in expected if column not in frame.columns]
    if missing:
        raise ValueError(f"{kind.title()} reference table is missing columns: {missing}")
    result = frame.loc[:, list(expected)].copy()
    if result[expected[0]].astype(str).duplicated().any():
        raise ValueError(f"{kind.title()} reference table requires one row per {expected[0]!r}")
    return result
