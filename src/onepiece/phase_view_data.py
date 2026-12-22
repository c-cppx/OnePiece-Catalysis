"""Materialize graph-ready phase data before presentation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from onepiece.phase_diagrams import (
    build_fixed_temperature_phase_intervals,
    build_h2_h2o_temperature_phase_diagram,
)


def select_valid_phase_candidates(
    frame: pd.DataFrame,
    *,
    expression_column: str = "phase_expression",
) -> pd.DataFrame:
    """Explicitly select rows that contain a valid materialized phase expression."""

    if expression_column not in frame:
        raise KeyError(f"Missing phase expression column: {expression_column}")
    included = frame[expression_column].notna()
    status_column = f"{expression_column}_status"
    if status_column in frame:
        included &= frame[status_column].astype(str).str.casefold().eq("ok")
    result = frame.loc[included].copy()
    result.attrs["onepiece_filter_reason"] = (
        f"excluded rows with missing {expression_column!r} or non-ok {status_column!r}"
    )
    result.attrs["onepiece_excluded_row_count"] = int((~included).sum())
    return result


def prepare_temperature_phase_regions(
    frame: pd.DataFrame,
    *,
    expression_column: str = "phase_expression",
    label_column: str = "Name",
    color_column: str = "alloy_percent",
    clean_reference_label: str = "clean reference",
    source_ratio_symbol: str = "p_H2_over_p_H2O",
    ratio_log10_bounds: tuple[float, float] = (-8.0, 8.0),
    ratio_points: int = 241,
    temperature_bounds_k: tuple[float, float] = (400.0, 800.0),
    temperature_points: int = 161,
) -> pd.DataFrame:
    """Return a long-form phase-region table with explicit candidate validation."""

    required = [expression_column, label_column]
    missing = [column for column in required if column not in frame]
    if missing:
        raise KeyError(f"Missing temperature-phase columns: {missing}")
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "temperature_K",
                "p_H2_over_p_H2O",
                "log10_p_H2_over_p_H2O",
                "p_H2O_over_p_H2",
                "log10_p_H2O_over_p_H2",
                "stable_phase_id",
                "stable_row_index",
                "stable_phase",
                "stable_free_energy_eV",
                "phase_color_value",
                "phase_source_count",
                "phase_preparation_status",
            ]
        ).astype({"phase_preparation_status": "string"})
    status_column = f"{expression_column}_status"
    invalid = frame[expression_column].isna()
    if status_column in frame:
        invalid |= ~frame[status_column].astype(str).str.casefold().eq("ok")
    if invalid.any():
        identities = [str(value) for value in frame.index[invalid][:10]]
        raise ValueError(
            f"Temperature-phase preparation found {int(invalid.sum())} invalid candidate(s): "
            f"{identities}. Filter or repair them with an explicit upstream operation."
        )

    candidates = frame.copy()
    candidates[expression_column] = candidates[expression_column].map(str)
    candidates["Name"] = candidates[label_column].astype(str)
    clean = {column: np.nan for column in candidates.columns}
    clean.update(
        {
            expression_column: "0",
            "Name": str(clean_reference_label),
            label_column: str(clean_reference_label),
        }
    )
    if color_column in candidates:
        clean[color_column] = 0.0
    candidates = pd.concat([pd.DataFrame([clean]), candidates], ignore_index=True)
    result = build_h2_h2o_temperature_phase_diagram(
        candidates,
        expression_column=expression_column,
        source_ratio_symbol=source_ratio_symbol,
        ratio_log10_bounds=tuple(map(float, ratio_log10_bounds)),
        ratio_points=int(ratio_points),
        temperature_bounds_k=tuple(map(float, temperature_bounds_k)),
        temperature_points=int(temperature_points),
    )
    regions = result.region_table.copy()
    regions["p_H2O_over_p_H2"] = 1.0 / regions["p_H2_over_p_H2O"]
    regions["log10_p_H2O_over_p_H2"] = -regions["log10_p_H2_over_p_H2O"]
    regions["phase_color_value"] = regions["stable_phase_id"].astype(float)
    regions["phase_source_count"] = len(frame)
    regions["phase_preparation_status"] = "ok"
    return regions


def prepare_fixed_temperature_phase_intervals(
    frame: pd.DataFrame,
    *,
    expression_column: str = "phase_expression",
    label_column: str = "alloy_percent",
    color_column: str = "alloy_percent",
    temperature_k: float = 500.0,
    displayed_ratio_bounds: tuple[float, float] = (1e-8, 1.0),
    clean_reference_label: str = "clean reference",
    include_clean_reference: bool = True,
    panel: str = "Phase stability",
) -> pd.DataFrame:
    """Return stable fixed-temperature intervals as an inspectable DataFrame."""

    if frame.empty:
        return pd.DataFrame(
            columns=[
                "panel",
                "ratio_start",
                "ratio_end",
                "candidate_position",
                "phase_source_index",
                "phase_label",
                "color_value",
                "temperature_K",
                "color_column",
                "phase_source_count",
                "phase_preparation_status",
            ]
        ).astype({"phase_preparation_status": "string"})
    result = build_fixed_temperature_phase_intervals(
        frame,
        expression_column=expression_column,
        label_column=label_column,
        color_column=color_column,
        temperature_k=float(temperature_k),
        displayed_ratio_bounds=tuple(map(float, displayed_ratio_bounds)),
        clean_reference_label=str(clean_reference_label),
        include_clean_reference=bool(include_clean_reference),
    )
    intervals = result.intervals.copy()
    intervals.insert(0, "panel", str(panel))
    intervals["temperature_K"] = float(result.temperature_k)
    intervals["color_column"] = str(result.color_column)
    intervals["phase_source_count"] = len(frame)
    intervals["phase_preparation_status"] = "ok"
    return intervals
