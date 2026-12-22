"""Shared normalization rules for DataFrames entering OnePiece workflows."""

from __future__ import annotations

import pandas as pd


def drop_all_missing_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a frame without columns whose values are all missing.

    ``pandas.DataFrame.dropna`` recognizes ``None``, ``pd.NA``, ``NaT`` and
    floating-point NaN values.  A shallow copy is returned when no columns need
    removal so workflow operations never receive their input object back as an
    output by accident.
    """

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")
    # An empty frame has no values from which to conclude that a declared
    # column is an all-missing data column.  Preserve its schema so downstream
    # registered operations can still validate and query an empty branch.
    if frame.empty:
        return frame.copy(deep=False)
    return frame.dropna(axis="columns", how="all").copy(deep=False)
