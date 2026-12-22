"""Small, auditable regression models for alloy DataFrames."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

ALLOY_COMPOSITION_MODEL_DEFAULTS: dict[str, object] = {
    "composition_column": "alloy_fraction",
    "target_column": "surface_alloying_energy_eV_per_modifier",
    "group_columns": ["alloy_system", "alloy_facet"],
    "eligibility_column": "alloy_composition_model_eligible",
    "prediction_column": "composition_model_prediction_eV_per_modifier",
    "residual_column": "composition_model_residual_eV_per_modifier",
    "intercept_column": "composition_model_b0_eV_per_modifier",
    "slope_column": "composition_model_b1_eV_per_modifier_fraction",
    "r2_column": "composition_model_r2",
    "fit_row_count_column": "composition_model_fit_rows",
}


def fit_alloy_composition_model(
    frame: pd.DataFrame,
    *,
    composition_column: str = "alloy_fraction",
    target_column: str = "surface_alloying_energy_eV_per_modifier",
    group_columns: Sequence[str] = ("alloy_system", "alloy_facet"),
    eligibility_column: str = "alloy_composition_model_eligible",
    prediction_column: str = "composition_model_prediction_eV_per_modifier",
    residual_column: str = "composition_model_residual_eV_per_modifier",
    intercept_column: str = "composition_model_b0_eV_per_modifier",
    slope_column: str = "composition_model_b1_eV_per_modifier_fraction",
    r2_column: str = "composition_model_r2",
    fit_row_count_column: str = "composition_model_fit_rows",
) -> pd.DataFrame:
    """Fit ``target = b0 + b1 * composition`` within declared groups.

    Only finite composition/target pairs enter a fit. All input rows are
    preserved, and fitted parameters are repeated on their group rows so the
    resulting DataFrame remains directly inspectable and exportable.
    """

    groups = tuple(str(column) for column in group_columns if str(column))
    required = {composition_column, target_column, *groups}
    if eligibility_column:
        required.add(eligibility_column)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            "Alloy composition model is missing required columns: "
            f"{missing}. Expected metal-referenced target {target_column!r}."
        )
    outputs = {
        prediction_column,
        residual_column,
        intercept_column,
        slope_column,
        r2_column,
        fit_row_count_column,
    }
    if "" in outputs or len(outputs) != 6:
        raise ValueError("Composition-model output column names must be non-empty and unique")

    result = frame.copy()
    for column in outputs:
        result[column] = np.nan
    def numeric_values(series: pd.Series) -> pd.Series:
        # Symbolic phase workflows commonly materialize evaluated SymPy Float
        # objects. ``to_numeric`` treats those as opaque, while ``float`` is
        # their explicit numerical boundary.
        def convert(value: object) -> float:
            try:
                return float(value)
            except (TypeError, ValueError):
                return np.nan

        return series.map(convert).astype(float)

    x_all = numeric_values(result[composition_column])
    y_all = numeric_values(result[target_column])
    grouped = result.groupby(list(groups), dropna=False, sort=False) if groups else [((), result)]
    fit_summaries: list[dict[str, object]] = []
    for key, group in grouped:
        index = group.index
        finite = x_all.loc[index].notna() & y_all.loc[index].notna()
        if eligibility_column:
            finite &= result.loc[index, eligibility_column].fillna(False).astype(bool)
        fit_index = index[finite]
        if len(fit_index) < 2 or x_all.loc[fit_index].nunique() < 2:
            continue
        x = x_all.loc[fit_index].to_numpy(dtype=float)
        y = y_all.loc[fit_index].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x, y, 1)
        fitted = intercept + slope * x
        residual = y - fitted
        total = float(np.sum((y - np.mean(y)) ** 2))
        r_squared = float(1.0 - np.sum(residual**2) / total) if total > 0 else np.nan
        predictable = x_all.loc[index].notna()
        predictable_index = index[predictable]
        result.loc[predictable_index, prediction_column] = (
            intercept + slope * x_all.loc[predictable_index]
        )
        result.loc[fit_index, residual_column] = residual
        result.loc[index, intercept_column] = float(intercept)
        result.loc[index, slope_column] = float(slope)
        result.loc[index, r2_column] = r_squared
        result.loc[index, fit_row_count_column] = int(len(fit_index))
        key_values = key if isinstance(key, tuple) else (key,)
        fit_summaries.append(
            {
                **dict(zip(groups, key_values, strict=True)),
                "rows": int(len(fit_index)),
                "b0": float(intercept),
                "b1": float(slope),
                "r2": r_squared,
            }
        )

    result.attrs["onepiece_operation"] = {
        "operation": "models.alloy_composition",
        "input_rows": int(len(frame)),
        "output_rows": int(len(result)),
        "used_columns": [composition_column, target_column, *groups, eligibility_column],
        "added_columns": sorted(outputs),
        "reference_scheme": "pure host and modifier bulk metals",
        "fits": fit_summaries,
    }
    return result
