"""Bounded display projections for scientific Python objects."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def display_value(value: object, *, maximum_length: int = 500) -> Any:
    """Return a Parquet-safe scalar without serializing the authoritative object."""

    if value is None or value is pd.NA:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (bool, int, float, str, bytes, datetime, date)):
        return value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "get_chemical_formula") and hasattr(value, "__len__"):
        try:
            return f"{value.get_chemical_formula()} · {len(value)} atoms"
        except Exception:
            pass
    if isinstance(value, np.ndarray):
        return f"array{tuple(value.shape)} {value.dtype}"
    text = str(value)
    return text if len(text) <= maximum_length else text[: maximum_length - 1] + "…"


def display_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Project a scientific DataFrame into a safe, read-only display table."""

    result = pd.DataFrame(index=frame.index.copy())
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_object_dtype(series.dtype):
            projected = series.map(display_value)
            result[str(column)] = projected.map(
                lambda value: None if value is None else str(value)
            )
        else:
            result[str(column)] = series
    result.insert(0, "__onepiece_index__", frame.index.map(str))
    return result.reset_index(drop=True)
