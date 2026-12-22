from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp
from ase import Atoms
from ase.data import atomic_numbers

from onepiece.adsorption.formulas import compile_adsorbate_pattern, formula_counts
from onepiece.thermo import FREE_ENERGY_EXPRESSION_COLUMN, add_free_energy_expressions

DEFAULT_PHASE_SYMBOLS = {
    "x": sp.Symbol("x", positive=True),
    "T": sp.Symbol("T", real=True),
    "kb": sp.Symbol("kb", positive=True),
    "pH2": sp.Symbol("pH2", positive=True),
    "pH2O": sp.Symbol("pH2O", positive=True),
    "pCO2": sp.Symbol("pCO2", positive=True),
    "pCO": sp.Symbol("pCO", positive=True),
    "log": sp.log,
    "ln": sp.log,
}
SURFACE_PHASE_EXPRESSION_UNIT = "eV/A^2"
TOTAL_PHASE_EXPRESSION_UNIT = "eV"
SURFACE_PHASE_EXPRESSION_NORMALIZATION = "area"
TOTAL_PHASE_EXPRESSION_NORMALIZATION = "none"
MAX_FLOAT_LOG = math.log(np.finfo(float).max)
DEFAULT_METHANOL_H2_PER_CO2 = 3.0

PLOT_TABLE_COLUMN_LABELS = {
    "phase_diagram_section": "Panel",
    "phase_diagram_label": "Panel",
    "panel": "Panel",
    "group": "Panel",
    "miller_index": "Facet",
    "label": "Phase",
    "phase_label": "Phase",
    "Name": "Phase",
    "calculation": "Calculation",
    "Formula": "Formula",
    "alloy_percent": "Alloy (%)",
    "modifier_percent": "Modifier (%)",
    "modifier_fraction": "Modifier",
    "Monolayer_alloy": "Coverage (ML)",
    "coverage": "Coverage (ML)",
    "n_M": "M",
    "n_MO": "MO",
    "n_O": "O",
    "energy_reference": "Reference",
    "reference_label": "Reference",
    "reference": "Reference",
    "formation_energy": "Gform (eV)",
    "formation_energy_eV": "Gform (eV)",
    "gform": "Gform (eV)",
    "gform_500K_eV": "Gform 500 K (eV)",
    "unit": "Unit",
    "crossing_value": "p(H2O)/p(H2)",
    "crossing_energy": "Gcross (eV)",
    "crossing_ln_value": "ln[p(H2O)/p(H2)]",
    "x_start": "x min",
    "x_end": "x max",
    "p_h2o_over_h2_range": "p(H2O)/p(H2) range",
    "co2_conversion_percent_range": "CO2 conv. (%)",
    "stable_fraction": "Stable fraction",
}

PHASE_CANDIDATE_PLOT_TABLE_COLUMNS = (
    "phase_diagram_section",
    "panel",
    "miller_index",
    "label",
    "phase_label",
    "Name",
    "Formula",
    "Monolayer_alloy",
    "coverage",
    "alloy_percent",
    "modifier_percent",
    "n_M",
    "n_MO",
    "n_O",
    "energy_reference",
    "reference_label",
    "gform_500K_eV",
    "formation_energy_eV",
    "formation_energy",
)

PHASE_TRANSITION_PLOT_TABLE_COLUMNS = (
    "phase_diagram_section",
    "panel",
    "miller_index",
    "left_name",
    "right_name",
    "left_label",
    "right_label",
    "crossing_value",
    "crossing_ln_value",
    "crossing_energy",
)

PHASE_FIELD_PLOT_TABLE_COLUMNS = (
    "phase_diagram_section",
    "phase_diagram_label",
    "group",
    "miller_index",
    "label",
    "phase_label",
    "Name",
    "Formula",
    "stable_fraction",
    "x_start",
    "x_end",
)

MULTIPHASE_CONTEXT_PLOT_TABLE_COLUMNS = (
    "panel",
    "label",
    "calculation",
    "n_M",
    "n_MO",
    "n_O",
    "gform",
    "unit",
    "co2_conversion_percent_range",
    "reference",
)


def h2o_h2_ratio_from_co2_conversion(
    conversion_fraction: object,
    *,
    h2_per_co2: float = DEFAULT_METHANOL_H2_PER_CO2,
) -> float | np.ndarray:
    """Return ``p(H2O)/p(H2)`` for CO2-to-methanol conversion.

    The convention assumes ideal-gas partial pressures and the methanol
    synthesis stoichiometry ``CO2 + 3 H2 -> CH3OH + H2O``. The feed is
    represented by ``h2_per_co2``; for the stoichiometric thesis condition this
    is ``3``.
    """
    conversion = np.asarray(conversion_fraction, dtype=float)
    h2_initial = float(h2_per_co2)
    if h2_initial <= 0.0:
        raise ValueError("h2_per_co2 must be positive.")
    h2_remaining = h2_initial - 3.0 * conversion
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = conversion / h2_remaining
    ratio = np.where((conversion >= 0.0) & (h2_remaining > 0.0), ratio, np.nan)
    if ratio.ndim == 0:
        return float(ratio)
    return ratio


def h2o_h2_ratio_from_co2_conversion_percent(
    conversion_percent: object,
    *,
    h2_per_co2: float = DEFAULT_METHANOL_H2_PER_CO2,
) -> float | np.ndarray:
    """Return ``p(H2O)/p(H2)`` from CO2 conversion percent."""
    return h2o_h2_ratio_from_co2_conversion(
        np.asarray(conversion_percent, dtype=float) / 100.0,
        h2_per_co2=h2_per_co2,
    )


def co2_conversion_percent_from_h2o_h2_ratio(
    h2o_h2_ratio: object,
    *,
    h2_per_co2: float = DEFAULT_METHANOL_H2_PER_CO2,
) -> float | np.ndarray:
    """Return CO2 conversion percent from ``p(H2O)/p(H2)``.

    This is the inverse of :func:`h2o_h2_ratio_from_co2_conversion_percent`
    for ideal methanol synthesis, ``CO2 + 3 H2 -> CH3OH + H2O``.
    """
    ratio = np.asarray(h2o_h2_ratio, dtype=float)
    h2_initial = float(h2_per_co2)
    if h2_initial <= 0.0:
        raise ValueError("h2_per_co2 must be positive.")
    with np.errstate(divide="ignore", invalid="ignore"):
        conversion_percent = 100.0 * h2_initial * ratio / (1.0 + 3.0 * ratio)
    conversion_percent = np.where(ratio >= 0.0, conversion_percent, np.nan)
    if conversion_percent.ndim == 0:
        return float(conversion_percent)
    return conversion_percent


def _first_present_columns(frame: pd.DataFrame, candidates: Sequence[str]) -> list[str]:
    """Select each semantic column once while preserving candidate priority."""
    selected: list[str] = []
    used_labels: set[str] = set()
    for column in candidates:
        if column not in frame.columns:
            continue
        output_label = PLOT_TABLE_COLUMN_LABELS.get(column, column)
        if output_label in used_labels:
            continue
        selected.append(column)
        used_labels.add(output_label)
    return selected


def prepare_plot_dataframe_for_latex(
    frame: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    column_labels: Mapping[str, str] | None = None,
    picture_column: str | None = "Structure",
    picture_value: object = "",
) -> pd.DataFrame:
    """Return a compact, LaTeX-ready view of the DataFrame used by a plot.

    The returned object remains an ordinary pandas DataFrame.  Plot-specific
    adapters choose the important source columns; callers can override that
    selection and the short display labels.  ``picture_column`` reserves a
    stable column for a later structure-thumbnail implementation.

    .. code-block:: python

       table = prepare_plot_dataframe_for_latex(frame, columns=("label", "formation_energy"))
    """
    table = frame.copy()
    selected = list(columns) if columns is not None else list(table.columns)
    missing = [column for column in selected if column not in table.columns]
    if missing:
        raise KeyError(f"Plot table columns are missing from the DataFrame: {missing}")
    table = table.loc[:, selected].copy()
    labels = dict(PLOT_TABLE_COLUMN_LABELS)
    if column_labels:
        labels.update(column_labels)
    table = table.rename(columns={column: labels.get(column, column) for column in selected})
    if picture_column:
        if picture_column in table.columns:
            raise ValueError(f"Picture column already exists: {picture_column}")
        table[picture_column] = picture_value
    return table.reset_index(drop=True)


def prepare_phase_candidate_plot_table(
    frame: pd.DataFrame,
    *,
    picture_column: str | None = "Structure",
) -> pd.DataFrame:
    """Prepare the candidate rows rendered as phase-energy lines or bands.

    .. code-block:: python

       table = prepare_phase_candidate_plot_table(candidates)
    """
    columns = _first_present_columns(frame, PHASE_CANDIDATE_PLOT_TABLE_COLUMNS)
    return prepare_plot_dataframe_for_latex(frame, columns=columns, picture_column=picture_column)


def prepare_phase_transition_plot_table(
    frame: pd.DataFrame,
    *,
    picture_column: str | None = "Structure",
) -> pd.DataFrame:
    """Prepare stable phase-transition crossings rendered in a diagram.

    .. code-block:: python

       table = prepare_phase_transition_plot_table(transitions)
    """
    columns = _first_present_columns(frame, PHASE_TRANSITION_PLOT_TABLE_COLUMNS)
    labels = {
        "left_name": "Phase 1",
        "right_name": "Phase 2",
        "left_label": "Value 1",
        "right_label": "Value 2",
    }
    return prepare_plot_dataframe_for_latex(
        frame,
        columns=columns,
        column_labels=labels,
        picture_column=picture_column,
    )


def prepare_phase_field_plot_table(
    frame: pd.DataFrame,
    *,
    picture_column: str | None = "Structure",
) -> pd.DataFrame:
    """Prepare the stable-phase summary rendered by a 2D phase field plot.

    .. code-block:: python

       table = prepare_phase_field_plot_table(stable_fields)
    """
    columns = _first_present_columns(frame, PHASE_FIELD_PLOT_TABLE_COLUMNS)
    return prepare_plot_dataframe_for_latex(frame, columns=columns, picture_column=picture_column)


def _table_value_is_present(value: object) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        return bool(value.strip()) and value.strip().lower() not in {"nan", "none"}
    return True


def _first_present_table_value(row: pd.Series, columns: Sequence[str]) -> object:
    for column in columns:
        if column not in row.index:
            continue
        value = row[column]
        if _table_value_is_present(value):
            return value
    return ""


def _path_tail_label(value: object, *, depth: int = 4) -> str:
    if not _table_value_is_present(value):
        return ""
    path = str(value).strip()
    if ": separated" in path:
        return ""
    parts = [part for part in Path(path).parts if part not in {"/", ""}]
    return "/".join(parts[-depth:]) if parts else path


def _compact_ratio_value(value: object) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(numeric) or numeric <= 0.0:
        return ""
    if numeric < 1e-2 or numeric >= 1e4:
        return f"{numeric:.2e}"
    return f"{numeric:.3g}"


def _compact_percent_value(value: object) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(numeric) or numeric < 0.0:
        return ""
    return f"{numeric:.3g}"


def _h2o_h2_range_label(row: pd.Series) -> str:
    value = _first_present_table_value(row, ("p_h2o_over_h2_range",))
    if _table_value_is_present(value):
        return str(value)
    start = _first_present_table_value(row, ("p_h2o_over_h2_start", "ratio_start"))
    end = _first_present_table_value(row, ("p_h2o_over_h2_end", "ratio_end"))
    start_label = _compact_ratio_value(start)
    end_label = _compact_ratio_value(end)
    if not start_label or not end_label:
        return ""
    start_numeric = float(start)
    end_numeric = float(end)
    low, high = sorted((start_numeric, end_numeric))
    return f"{_compact_ratio_value(low)}--{_compact_ratio_value(high)}"


def _co2_conversion_percent_range_label(row: pd.Series) -> str:
    existing = _first_present_table_value(
        row,
        ("co2_conversion_percent_range", "co2_conversion_range"),
    )
    if _table_value_is_present(existing):
        return str(existing)

    start = _first_present_table_value(
        row,
        ("co2_conversion_percent_start", "conversion_percent_start"),
    )
    end = _first_present_table_value(
        row,
        ("co2_conversion_percent_end", "conversion_percent_end"),
    )
    if not (_table_value_is_present(start) and _table_value_is_present(end)):
        ratio_start = _first_present_table_value(row, ("p_h2o_over_h2_start", "ratio_start"))
        ratio_end = _first_present_table_value(row, ("p_h2o_over_h2_end", "ratio_end"))
        if not (_table_value_is_present(ratio_start) and _table_value_is_present(ratio_end)):
            ln_start = _first_present_table_value(row, ("ln_h2_h2o_start",))
            ln_end = _first_present_table_value(row, ("ln_h2_h2o_end",))
            if not (_table_value_is_present(ln_start) and _table_value_is_present(ln_end)):
                return ""
            try:
                ratio_start = math.exp(-float(ln_start))
                ratio_end = math.exp(-float(ln_end))
            except (OverflowError, TypeError, ValueError):
                return ""
        start, end = co2_conversion_percent_from_h2o_h2_ratio([ratio_start, ratio_end])

    try:
        low, high = sorted((float(start), float(end)))
    except (TypeError, ValueError):
        return ""
    low_label = _compact_percent_value(low)
    high_label = _compact_percent_value(high)
    if not low_label or not high_label:
        return ""
    return f"{low_label}--{high_label}"


def summarize_phase_conversion_window(
    intervals: pd.DataFrame,
    *,
    window_percent: tuple[float, float] = (0.001, 20.0),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize mutually exclusive intervals within each source/system/panel.

    Source identity is mandatory: reservoirs, normalization and temperature
    must never be pooled. Recurrent phases retain every disjoint interval.
    Missing source coverage is reported, not extrapolated or renormalized.
    Paths are identifiers only; no calculation directories are accessed.
    """
    keys = ["source_interval_table", "system", "phase_set"]
    required = keys + ["phase_path", "ratio_start", "ratio_end"]
    if missing := sorted(set(required) - set(intervals)):
        raise ValueError(f"Interval table lacks {missing}")
    lower, upper = map(float, window_percent)
    if not 0 <= lower < upper < 100:
        raise ValueError("Conversion window must satisfy 0 <= lower < upper < 100")
    if intervals[required].isna().any().any():
        raise ValueError("Missing interval identity or bounds")
    summaries, audits = [], []
    for key, group in intervals.groupby(keys, sort=False):
        group = group.drop_duplicates(required).copy()
        starts = co2_conversion_percent_from_h2o_h2_ratio(group["ratio_start"].to_numpy(float))
        ends = co2_conversion_percent_from_h2o_h2_ratio(group["ratio_end"].to_numpy(float))
        if not (np.isfinite(starts).all() and np.isfinite(ends).all() and (ends >= starts).all()):
            raise ValueError(f"Invalid conversion interval bounds: {key}")
        group["_start"] = np.maximum(starts, lower)
        group["_end"] = np.minimum(ends, upper)
        active = group[group["_end"] > group["_start"]].sort_values("_start")
        cursor, covered = lower, 0.0
        for _, row in active.iterrows():
            if row["_start"] < cursor - 1e-9:
                raise ValueError(f"Overlapping stable intervals within {key}")
            cursor = row["_end"]
            covered += row["_end"] - row["_start"]
        share = 100 * covered / (upper - lower)
        audits.append({
            **dict(zip(keys, key, strict=True)), "input_interval_count": len(group),
            "covered_share_percent": share,
            "unassessed_share_percent": max(0.0, 100.0 - share),
            "co2_window_percent_start": lower, "co2_window_percent_end": upper,
            "overlap_count": 0,
        })
        for path, phase in group.groupby("phase_path", sort=False):
            ranges = [(float(row["_start"]), float(row["_end"]))
                      for _, row in phase.sort_values("_start").iterrows()
                      if row["_end"] > row["_start"]]
            width = sum(end - start for start, end in ranges)
            summaries.append({
                **dict(zip(keys, key, strict=True)), "phase_path": path,
                "co2_window_intervals_percent": ranges,
                "co2_window_conversion_start_percent": ranges[0][0] if ranges else np.nan,
                "co2_window_conversion_end_percent": ranges[-1][1] if ranges else np.nan,
                "co2_window_stable_width_percent_points": width,
                "co2_window_stable_share_percent": 100 * width / (upper - lower),
                "co2_window_percent_start": lower, "co2_window_percent_end": upper,
            })
    return pd.DataFrame(summaries), pd.DataFrame(audits)


def prepare_multiphase_context_table(
    intervals: pd.DataFrame,
    *,
    columns: Sequence[str] = MULTIPHASE_CONTEXT_PLOT_TABLE_COLUMNS,
    column_labels: Mapping[str, str] | None = None,
    panel_order: Sequence[str] = ("Bulk", "111", "100", "211", "110"),
) -> pd.DataFrame:
    """Return one LaTeX-ready row per calculation present in a multiphase plot.

    .. code-block:: python

       context = prepare_multiphase_context_table(intervals, candidates)

    ``intervals`` is the table usually written next to a multiphase diagram.
    A calculation can appear in more than one stable interval; repeated rows
    are compacted and their CO2-conversion ranges are joined. Existing
    materialized conversion ranges are preferred; otherwise they are derived
    from the ``p(H2O)/p(H2)`` bounds using stoichiometric methanol synthesis.
    The function does not reopen calculation folders.
    """
    labels = dict(PLOT_TABLE_COLUMN_LABELS)
    if column_labels:
        labels.update(column_labels)
    selected = list(columns)
    if intervals.empty:
        return pd.DataFrame(columns=[labels.get(column, column) for column in selected])

    prepared = intervals.copy()
    prepared["panel"] = prepared.apply(
        lambda row: _first_present_table_value(
            row,
            ("panel", "phase_set", "phase_diagram_section", "phase_diagram_label", "group"),
        ),
        axis=1,
    )
    prepared["label"] = prepared.apply(
        lambda row: _first_present_table_value(row, ("phase_plot_label", "label", "phase_label", "Name")),
        axis=1,
    )
    prepared["calculation"] = prepared.apply(
        lambda row: _first_present_table_value(row, ("phase_name", "Name"))
        or _path_tail_label(_first_present_table_value(row, ("phase_path", "Path")))
        or _first_present_table_value(row, ("phase_plot_label", "label")),
        axis=1,
    )
    prepared["reference"] = prepared.apply(
        lambda row: _first_present_table_value(
            row,
            (
                "modifier_reference_name",
                "modifier_reference_kind",
                "composite_reference",
                "energy_reference",
                "reference_label",
            ),
        ),
        axis=1,
    )
    prepared["unit"] = prepared.apply(
        lambda row: _first_present_table_value(
            row,
            ("stability_expression_unit", "phase_expression_unit", "gform_unit"),
        ),
        axis=1,
    )
    prepared["gform"] = prepared.apply(
        lambda row: _first_present_table_value(
            row,
            (
                "gform_plot_temperature_eV",
                "gform_500K_eV",
                "formation_energy_eV",
                "formation_energy",
            ),
        ),
        axis=1,
    )
    prepared["p_h2o_over_h2_range"] = prepared.apply(_h2o_h2_range_label, axis=1)
    prepared["co2_conversion_percent_range"] = prepared.apply(
        _co2_conversion_percent_range_label,
        axis=1,
    )
    prepared["__path_key"] = prepared.apply(
        lambda row: _first_present_table_value(row, ("phase_path", "Path")) or row["calculation"],
        axis=1,
    )
    panel_lookup = {str(panel): index for index, panel in enumerate(panel_order)}
    prepared["__panel_order"] = prepared["panel"].astype(str).map(panel_lookup).fillna(len(panel_lookup))
    if "phase_label" in prepared.columns:
        prepared["__phase_sort"] = pd.to_numeric(prepared["phase_label"], errors="coerce").fillna(np.inf)
    else:
        prepared["__phase_sort"] = np.inf
    prepared["__row_order"] = np.arange(len(prepared))

    group_columns = [column for column in ("system", "panel", "__path_key", "calculation", "label") if column in prepared]
    rows: list[dict[str, object]] = []
    for _, group in prepared.sort_values(["__panel_order", "__phase_sort", "__row_order"]).groupby(
        group_columns,
        dropna=False,
        sort=False,
    ):
        first = group.iloc[0].copy()
        conversion_ranges = [
            value
            for value in group["co2_conversion_percent_range"].fillna("").astype(str).tolist()
            if value
        ]
        first["co2_conversion_percent_range"] = "; ".join(dict.fromkeys(conversion_ranges))
        rows.append(first.to_dict())

    compact = pd.DataFrame(rows)
    for column in selected:
        if column not in compact.columns:
            compact[column] = ""
    table = compact.loc[:, selected].copy()
    return table.rename(columns={column: labels.get(column, column) for column in selected}).reset_index(drop=True)


def write_multiphase_context_latex_table(
    intervals: pd.DataFrame,
    output_path: str | Path,
    *,
    columns: Sequence[str] = MULTIPHASE_CONTEXT_PLOT_TABLE_COLUMNS,
    column_labels: Mapping[str, str] | None = None,
    font_size: str = r"\footnotesize",
    panel_order: Sequence[str] = ("Bulk", "111", "100", "211", "110"),
) -> Path:
    """Write the calculation-context table belonging below a multiphase plot.

    .. code-block:: python

       path = write_multiphase_context_latex_table(context, "context.tex")
    """
    table = prepare_multiphase_context_table(
        intervals,
        columns=columns,
        column_labels=column_labels,
        panel_order=panel_order,
    )
    return write_latex_dataframe_table(table, output_path, font_size=font_size)


def latex_float_format(value: float) -> str:
    """Compact numeric formatter for generated phase-diagram LaTeX tables."""
    if not np.isfinite(value):
        return ""
    magnitude = abs(value)
    if magnitude != 0 and (magnitude < 1e-2 or magnitude >= 1e4):
        return f"{value:.3e}"
    return f"{value:.3f}"


def latex_column_format_for_frame(frame: pd.DataFrame) -> str:
    alignments = ["r" if pd.api.types.is_numeric_dtype(frame[column]) else "l" for column in frame.columns]
    return "@{}" + "".join(alignments) + "@{}"


def constrain_latex_tabular_to_linewidth(tabular: str, *, font_size: str = r"\footnotesize") -> str:
    """Wrap a generated tabular so it cannot exceed the current line width."""
    return "\n".join(
        [
            r"\begingroup",
            font_size,
            r"\setlength{\tabcolsep}{3pt}",
            r"\renewcommand{\arraystretch}{1.05}",
            r"\noindent\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
            tabular.rstrip(),
            r"}",
            r"\endgroup",
            "",
        ]
    )


def latex_escape_table_value(value: object) -> str:
    """Escape plain text for generated LaTeX table cells."""
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def latex_table_cell(value: object, *, numeric: bool, integer: bool) -> str:
    """Format a single generated LaTeX table cell without pandas Styler."""
    if pd.isna(value):
        return ""
    if numeric:
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return latex_escape_table_value(value)
        if not np.isfinite(numeric_value):
            return ""
        if integer:
            return str(int(numeric_value))
        return latex_float_format(numeric_value)
    return latex_escape_table_value(value)


def dataframe_to_latex_tabular(frame: pd.DataFrame) -> str:
    """Render a compact tabular without depending on pandas' optional Styler stack."""
    column_format = latex_column_format_for_frame(frame)
    numeric_columns = {
        column: pd.api.types.is_numeric_dtype(frame[column])
        for column in frame.columns
    }
    integer_columns = {
        column: pd.api.types.is_integer_dtype(frame[column])
        for column in frame.columns
    }
    lines = [
        rf"\begin{{tabular}}{{{column_format}}}",
        r"\toprule",
        " & ".join(latex_escape_table_value(column) for column in frame.columns) + r" \\",
        r"\midrule",
    ]
    for _, row in frame.iterrows():
        cells = [
            latex_table_cell(
                row[column],
                numeric=numeric_columns[column],
                integer=integer_columns[column],
            )
            for column in frame.columns
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def write_latex_dataframe_table(
    frame: pd.DataFrame,
    output_path: str | Path,
    *,
    columns: Sequence[str] | None = None,
    column_labels: Mapping[str, str] | None = None,
    font_size: str = r"\footnotesize",
) -> Path:
    """Write an includable phase-diagram table fragment.

    The parent LaTeX document must load ``booktabs`` and ``graphicx``.  The
    fragment intentionally has no preamble or floating ``table`` environment,
    so it can be placed directly with ``\\input{...}``.

    .. code-block:: python

       write_latex_dataframe_table(table, "phase_table.tex")
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = frame.copy()
    if columns is not None:
        active_columns = [column for column in columns if column in table.columns]
        table = table.loc[:, active_columns]
    if column_labels:
        table = table.rename(columns={column: column_labels.get(column, column) for column in table.columns})
    tabular = dataframe_to_latex_tabular(table)
    path.write_text(constrain_latex_tabular_to_linewidth(tabular, font_size=font_size), encoding="utf-8")
    return path


@dataclass(frozen=True)
class PhaseScanResult:
    stable_frame: pd.DataFrame
    scan_table: pd.DataFrame


@dataclass(frozen=True)
class PhaseFieldResult:
    energy_grid: np.ndarray
    stable_index: np.ndarray
    stable_energy: np.ndarray


@dataclass(frozen=True)
class NamedPhaseFieldResult:
    frame: pd.DataFrame
    expression_column: str
    x_symbol: str
    x_values: np.ndarray
    t_symbol: str
    t_values: np.ndarray
    field: PhaseFieldResult
    stable_summary: pd.DataFrame


@dataclass(frozen=True)
class H2H2OTemperaturePhaseDiagramResult:
    """Oxide-buffered phase field on ``p(H2)/p(H2O)`` versus temperature."""

    candidates: pd.DataFrame
    region_table: pd.DataFrame
    stable_summary: pd.DataFrame
    ratio_values: np.ndarray
    temperature_values: np.ndarray
    field: PhaseFieldResult
    expression_column: str


@dataclass(frozen=True)
class OrderedPhaseBoundaryResult:
    """Adjacent stable phases and their non-crossing symbolic boundaries."""

    candidates: pd.DataFrame
    phase_order: pd.DataFrame
    boundaries: pd.DataFrame
    expression_column: str
    ratio_symbol: str
    temperature_symbol: str
    ordering_temperature_k: float
    ratio_bounds: tuple[float, float]


@dataclass(frozen=True)
class FixedTemperaturePhaseResult:
    """Stable phase intervals on a fixed-temperature H2O/H2 axis."""

    candidates: pd.DataFrame
    intervals: pd.DataFrame
    temperature_k: float
    ratio_values: np.ndarray
    expression_column: str
    label_column: str
    color_column: str


@dataclass(frozen=True)
class GroupedPhaseDiagramResult:
    groups: dict[str, NamedPhaseFieldResult]
    section_metadata: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass(frozen=True)
class PhaseDiagramSection:
    """Semantic phase-diagram section: bulk or a surface Miller-index family."""

    key: str
    family: str
    label: str
    miller_index: str = ""
    source_value: str = ""

    @property
    def is_bulk(self) -> bool:
        return self.family == "bulk"

    @property
    def is_surface(self) -> bool:
        return self.family == "surface"

    def to_mapping(self) -> dict[str, object]:
        return {
            "phase_diagram_section": self.key,
            "phase_diagram_family": self.family,
            "phase_diagram_label": self.label,
            "miller_index": self.miller_index,
            "source_value": self.source_value,
        }


NamePattern = str | re.Pattern[str]

DEFAULT_BULK_SECTION_VALUES = ("Bulk", "bulk")
_MILLER_LABEL_PREFIX_RE = re.compile(r"^(?:surface|facet|hkl)\s*[:=_-]?\s*", re.IGNORECASE)
_COMPACT_MILLER_RE = re.compile(r"^\(?\s*(\d{3})\s*\)?$")
_SEPARATED_MILLER_RE = re.compile(r"^\(?\s*(-?\d+)[,\s/]+(-?\d+)[,\s/]+(-?\d+)\s*\)?$")
_CELL_PATH_TOKEN_RE = re.compile(r"^\d+x\d+x\d+$", re.IGNORECASE)
_ELEMENT_COLUMN_RE = re.compile(r"^[A-Z][a-z]?$")
_SHORT_VARIANT_TOKEN_RE = re.compile(r"^[A-Za-z]$")
_STATUS_PATH_LABELS = {
    "metal_rich_violation": "invalid",
    "missing_candidate": "missing",
}


def normalize_miller_index(value: object) -> str:
    """Return the canonical Miller-index text for a surface facet.

    The common OnePiece surface labels are compact strings such as ``"111"``,
    ``"100"``, and ``"211"``. This helper also accepts integer values and
    separated triplets such as ``"(1, 1, 1)"`` so workflow code does not treat
    Miller-index surface panels as arbitrary labels.
    """
    if _is_missing_scalar(value):
        return ""
    if _is_sequence_triplet(value):
        return _compact_miller_components(value)

    if isinstance(value, int | np.integer) and not isinstance(value, bool):
        text = str(int(value))
    elif isinstance(value, float | np.floating) and float(value).is_integer():
        text = str(int(value))
    else:
        text = str(value).strip()

    if text.lower() in {"", "nan", "none", "bulk"}:
        return ""

    previous = None
    while previous != text:
        previous = text
        text = _MILLER_LABEL_PREFIX_RE.sub("", text).strip()

    compact_match = _COMPACT_MILLER_RE.fullmatch(text)
    if compact_match:
        return compact_match.group(1)

    separated_match = _SEPARATED_MILLER_RE.fullmatch(text)
    if separated_match:
        components = separated_match.groups()
        if all(re.fullmatch(r"\d", component) for component in components):
            return "".join(components)
        return " ".join(components)

    return ""


def is_miller_index(value: object) -> bool:
    """Return ``True`` when ``value`` can be interpreted as a Miller index."""
    return bool(normalize_miller_index(value))


def phase_diagram_section(
    value: object,
    *,
    bulk_values: Sequence[str] = DEFAULT_BULK_SECTION_VALUES,
) -> PhaseDiagramSection:
    """Classify a phase-diagram group as bulk, surface Miller index, or other."""
    source_value = "" if _is_missing_scalar(value) else str(value).strip()
    if _is_bulk_section_value(source_value, bulk_values):
        return PhaseDiagramSection(
            key="Bulk",
            family="bulk",
            label="Bulk",
            source_value=source_value,
        )

    miller_index = normalize_miller_index(value)
    if miller_index:
        return PhaseDiagramSection(
            key=miller_index,
            family="surface",
            label=f"surface {miller_index}",
            miller_index=miller_index,
            source_value=source_value,
        )

    label = source_value
    return PhaseDiagramSection(
        key=label,
        family="other",
        label=label,
        source_value=source_value,
    )


def label_is_modifier_oxide(label: object, *, modifier: str, oxygen: str = "O") -> bool:
    """Return whether a path label is only a modifier/oxygen formula."""
    counts = formula_counts(label)
    allowed = {str(modifier), str(oxygen)}
    return (
        counts.get(str(modifier), 0) > 0
        and counts.get(str(oxygen), 0) > 0
        and all(element in allowed for element in counts)
    )


def surface_oxide_reference_candidates_from_frame(
    frame: pd.DataFrame,
    *,
    system: str,
    host: str,
    modifier: str,
    host_mu_eV_per_atom: float,
    modifier_mu_eV_per_atom: float,
    oxygen_mu_eV_per_atom: float,
    oxygen: str = "O",
    path_column: str = "Path",
    name_column: str = "Name",
    energy_column: str = "E",
    source_label: str = "evaluation_hdf",
    clean_surface_kinds: Sequence[str] = ("clean",),
    require_matching_host_count: bool = True,
) -> pd.DataFrame:
    """Find surface modifier-oxide references from materialized DataFrame rows.

    ``Path`` is used only as provenance text for matching a candidate such as
    ``.../slabs/111/clean/4x4x4/ZnO/1`` to the materialized clean host slab at
    ``.../slabs/111/clean/4x4x4``. The helper never opens calculation folders.

    .. code-block:: python

       candidates = surface_oxide_reference_candidates_from_frame(
           frame, system="CuZn", host="Cu", modifier="Zn",
           host_mu_eV_per_atom=-3.7, modifier_mu_eV_per_atom=-1.3,
           oxygen_mu_eV_per_atom=-5.0,
       )
    """
    required = {path_column, energy_column}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise KeyError(f"Missing columns for surface oxide reference selection: {', '.join(missing)}")

    clean_by_path = _surface_clean_reference_rows_by_path(
        frame,
        host=host,
        modifier=modifier,
        oxygen=oxygen,
        path_column=path_column,
        energy_column=energy_column,
    )
    element_columns = tuple(column for column in frame.columns if _ELEMENT_COLUMN_RE.match(str(column)))
    clean_kinds = {str(value).lower() for value in clean_surface_kinds}
    rows: list[dict[str, object]] = []

    for row_index, row in frame.iterrows():
        path_text = str(row.get(path_column, "")).strip()
        context = _surface_oxide_path_context(path_text, modifier=modifier, oxygen=oxygen)
        if context is None:
            continue
        if clean_kinds and str(context["surface_kind"]).lower() not in clean_kinds:
            continue
        if not _row_contains_only_allowed_elements(
            row,
            allowed_elements=(host, modifier, oxygen),
            element_columns=element_columns,
        ):
            continue

        candidate_energy = _finite_row_float(row, energy_column)
        n_host = _row_element_count(row, host)
        n_modifier = _row_element_count(row, modifier)
        n_oxygen = _row_element_count(row, oxygen)
        clean_path = str(context["clean_slab_path"])
        clean_row = clean_by_path.get(clean_path)
        clean_energy = np.nan
        host_count_clean = np.nan
        status = "ok"
        issue = ""

        if clean_row is None:
            status = "missing_clean_surface"
            issue = "matching clean host surface row is absent from the evaluation frame"
        else:
            clean_energy = _finite_row_float(clean_row, energy_column)
            host_count_clean = _row_element_count(clean_row, host)
            if not np.isfinite(clean_energy):
                status = "missing_clean_energy"
                issue = "matching clean host surface row has no finite energy"
            elif require_matching_host_count and not np.isclose(n_host, host_count_clean):
                status = "host_count_mismatch"
                issue = (
                    "supported oxide candidate and clean host slab have different host counts "
                    f"({n_host:g} != {host_count_clean:g})"
                )
        if not np.isfinite(candidate_energy):
            status = "missing_energy"
            issue = _append_issue(issue, "candidate row has no finite energy")
        if not (n_modifier > 0 and n_oxygen > 0):
            status = "invalid_stoichiometry"
            issue = _append_issue(issue, "candidate must contain modifier and oxygen")

        formation = np.nan
        formation_per_modifier = np.nan
        if status == "ok":
            formation = (
                candidate_energy
                - clean_energy
                - (n_host - host_count_clean) * float(host_mu_eV_per_atom)
                - n_modifier * float(modifier_mu_eV_per_atom)
                - n_oxygen * float(oxygen_mu_eV_per_atom)
            )
            formation_per_modifier = formation / n_modifier

        rows.append(
            {
                "system": str(system),
                "host": str(host),
                "modifier": str(modifier),
                "facet": str(context["facet"]),
                "surface_kind": str(context["surface_kind"]),
                "slab_size": str(context["slab_size"]),
                "oxide_label": str(context["oxide_label"]),
                "candidate_path": path_text,
                "candidate_name": str(row.get(name_column, "")),
                "candidate_source": str(source_label),
                "evaluation_row": int(row_index) if isinstance(row_index, (int, np.integer)) else str(row_index),
                "clean_slab_path": clean_path,
                "candidate_E_eV": candidate_energy,
                "clean_slab_E_eV": clean_energy,
                "n_host_clean": host_count_clean,
                "n_host": n_host,
                "n_modifier": n_modifier,
                "n_O": n_oxygen,
                "host_bulk_mu_eV": float(host_mu_eV_per_atom),
                "modifier_bulk_mu_eV": float(modifier_mu_eV_per_atom),
                "oxygen_mu_reference_eV": float(oxygen_mu_eV_per_atom),
                "surface_reference_formation_eV": formation,
                "surface_reference_formation_eV_per_modifier": formation_per_modifier,
                "exact_MO_stoichiometry": bool(np.isclose(n_modifier, n_oxygen) and n_modifier > 0),
                "status": status,
                "issue": issue,
            }
        )

    columns = [
        "system",
        "host",
        "modifier",
        "facet",
        "surface_kind",
        "slab_size",
        "oxide_label",
        "candidate_path",
        "candidate_name",
        "candidate_source",
        "evaluation_row",
        "clean_slab_path",
        "candidate_E_eV",
        "clean_slab_E_eV",
        "n_host_clean",
        "n_host",
        "n_modifier",
        "n_O",
        "host_bulk_mu_eV",
        "modifier_bulk_mu_eV",
        "oxygen_mu_reference_eV",
        "surface_reference_formation_eV",
        "surface_reference_formation_eV_per_modifier",
        "exact_MO_stoichiometry",
        "status",
        "issue",
    ]
    return pd.DataFrame(rows, columns=columns)


def _surface_clean_reference_rows_by_path(
    frame: pd.DataFrame,
    *,
    host: str,
    modifier: str,
    oxygen: str,
    path_column: str,
    energy_column: str,
) -> dict[str, pd.Series]:
    clean_rows: list[tuple[str, pd.Series]] = []
    element_columns = tuple(column for column in frame.columns if _ELEMENT_COLUMN_RE.match(str(column)))
    for _, row in frame.iterrows():
        path_text = str(row.get(path_column, "")).strip()
        context = _surface_clean_path_context(path_text)
        if context is None or str(context["surface_kind"]).lower() != "clean":
            continue
        if not _row_contains_only_allowed_elements(row, allowed_elements=(host,), element_columns=element_columns):
            continue
        if _row_element_count(row, modifier) != 0 or _row_element_count(row, oxygen) != 0:
            continue
        clean_rows.append((path_text, row.copy()))

    selected: dict[str, pd.Series] = {}
    for path_text, row in clean_rows:
        current = selected.get(path_text)
        if current is None or _finite_row_float(row, energy_column) < _finite_row_float(current, energy_column):
            selected[path_text] = row
    return selected


def _surface_clean_path_context(path_text: str) -> dict[str, object] | None:
    parts = Path(path_text).parts
    if "slabs" not in parts:
        return None
    slabs_index = parts.index("slabs")
    if len(parts) <= slabs_index + 3:
        return None
    return {
        "facet": parts[slabs_index + 1],
        "surface_kind": parts[slabs_index + 2],
        "slab_size": parts[slabs_index + 3],
    }


def _surface_oxide_path_context(path_text: str, *, modifier: str, oxygen: str) -> dict[str, object] | None:
    parts = Path(path_text).parts
    if "slabs" not in parts:
        return None
    slabs_index = parts.index("slabs")
    if len(parts) <= slabs_index + 4:
        return None
    for oxide_index in range(slabs_index + 4, len(parts)):
        if not label_is_modifier_oxide(parts[oxide_index], modifier=modifier, oxygen=oxygen):
            continue
        return {
            "facet": parts[slabs_index + 1],
            "surface_kind": parts[slabs_index + 2],
            "slab_size": parts[slabs_index + 3],
            "oxide_label": parts[oxide_index],
            "clean_slab_path": Path(*parts[:oxide_index]),
        }
    return None


def _row_contains_only_allowed_elements(
    row: pd.Series,
    *,
    allowed_elements: Sequence[str],
    element_columns: Sequence[object],
) -> bool:
    allowed = {str(element) for element in allowed_elements}
    formula_elements = set(formula_counts(row.get("Formula", "")).keys())
    if formula_elements:
        return formula_elements.issubset(allowed)
    for column in element_columns:
        element = str(column)
        if element in allowed:
            continue
        if abs(_row_element_count(row, element)) > 1e-9:
            return False
    return True


def _row_element_count(row: pd.Series, element: str) -> float:
    if element in row.index:
        value = _finite_row_float(row, element)
        if np.isfinite(value):
            return value
    prefixed = f"n_{element}"
    if prefixed in row.index:
        value = _finite_row_float(row, prefixed)
        if np.isfinite(value):
            return value
    return float(formula_counts(row.get("Formula", "")).get(element, 0))


def _finite_row_float(row: pd.Series, column: str) -> float:
    value = pd.to_numeric(pd.Series([row.get(column, np.nan)]), errors="coerce").iloc[0]
    return float(value) if np.isfinite(value) else np.nan


def _append_issue(existing: str, issue: str) -> str:
    return f"{existing}; {issue}" if existing else issue


def annotate_phase_diagram_sections(
    frame: pd.DataFrame,
    *,
    source_column: str,
    section_key_column: str = "phase_diagram_section",
    family_column: str = "phase_diagram_family",
    label_column: str = "phase_diagram_label",
    miller_index_column: str = "miller_index",
    source_value_column: str = "phase_diagram_source",
    bulk_values: Sequence[str] = DEFAULT_BULK_SECTION_VALUES,
) -> pd.DataFrame:
    """Add explicit bulk/surface/Miller-index section metadata to a frame."""
    if source_column not in frame.columns:
        raise KeyError(f"Missing phase-diagram section source column: {source_column}")
    annotated = frame.copy()
    sections = [phase_diagram_section(value, bulk_values=bulk_values) for value in annotated[source_column]]
    annotated[section_key_column] = [section.key for section in sections]
    annotated[family_column] = [section.family for section in sections]
    annotated[label_column] = [section.label for section in sections]
    annotated[miller_index_column] = [section.miller_index for section in sections]
    annotated[source_value_column] = [section.source_value for section in sections]
    return annotated


def path_discriminator_labels(
    frame: pd.DataFrame,
    *,
    path_column: str = "Path",
    name_column: str = "Name",
    status_column: str | None = None,
    group_columns: Sequence[str] = (),
    max_length: int = 34,
) -> pd.Series:
    """Return compact labels from the first path level needed to distinguish rows.

    The helper removes common calculation-path prefixes before choosing labels.
    For example, paths or names equivalent to ``Cu/bulk/Cu9Ga`` and
    ``Cu/bulk/Cu6Ga`` are labeled ``Cu9Ga`` and ``Cu6Ga``.  If a first differing
    level is still ambiguous, subsequent path levels are appended until labels
    are unique within the requested group.
    """
    labels = pd.Series("", index=frame.index, dtype=object)
    if frame.empty:
        return labels

    if group_columns:
        groups = frame.groupby(list(group_columns), dropna=False, sort=False)
        iterable = ((None, group) for _, group in groups)
    else:
        iterable = ((None, frame),)

    for _, group in iterable:
        _assign_path_discriminator_group(
            group,
            labels,
            path_column=path_column,
            name_column=name_column,
            status_column=status_column,
            max_length=max_length,
        )
    return labels


def _assign_path_discriminator_group(
    group: pd.DataFrame,
    labels: pd.Series,
    *,
    path_column: str,
    name_column: str,
    status_column: str | None,
    max_length: int,
) -> None:
    key_by_index: dict[object, tuple[str, str]] = {}
    token_by_key: dict[tuple[str, str], list[str]] = {}
    for index, row in group.iterrows():
        status = _row_text(row, status_column) if status_column else ""
        if status in _STATUS_PATH_LABELS:
            labels.at[index] = _STATUS_PATH_LABELS[status]
            continue

        path = _row_text(row, path_column)
        name = _row_text(row, name_column)
        key = (path, name)
        key_by_index[index] = key
        if key in token_by_key:
            continue
        tokens = _calculation_path_tokens(path) or _calculation_name_tokens(name)
        if not tokens:
            tokens = [name or path]
        token_by_key[key] = tokens

    key_labels = _path_discriminator_label_map(token_by_key, max_length=max_length)
    for index, key in key_by_index.items():
        labels.at[index] = key_labels.get(key, "")


def _row_text(row: pd.Series, column: str | None) -> str:
    if column is None or column not in row:
        return ""
    value = row.get(column, "")
    if _is_missing_scalar(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"", "nan", "none"}:
        return ""
    return text


def _calculation_path_tokens(value: object) -> list[str]:
    if _is_missing_scalar(value):
        return []
    text = str(value).strip()
    if text.lower() in {"", "nan", "none"}:
        return []
    if text.startswith("separated:"):
        text = text.removeprefix("separated:")
    if "+" in text and "/" in text:
        tokens: list[str] = []
        for component in text.split("+"):
            component_tokens = _single_calculation_path_tokens(component)
            if not component_tokens:
                continue
            if tokens:
                tokens.append("+")
            tokens.extend(component_tokens)
        return tokens
    return _single_calculation_path_tokens(text)


def _single_calculation_path_tokens(value: object) -> list[str]:
    text = str(value).strip().replace("\\", "/")
    if not text:
        return []
    parts = [part for part in text.split("/") if part and part not in {".", "~"}]
    if not parts:
        return []
    for marker in ("Calculations", "calculations"):
        if marker in parts:
            parts = parts[parts.index(marker) + 1 :]
            break
    if len(parts) == 1:
        return _calculation_name_tokens(parts[0])
    return parts


def _calculation_name_tokens(value: object) -> list[str]:
    if _is_missing_scalar(value):
        return []
    text = str(value).strip()
    if text.lower() in {"", "nan", "none"}:
        return []
    raw = [part for part in re.split(r"[-/\\]+", text) if part]
    tokens: list[str] = []
    index = 0
    while index < len(raw):
        token = raw[index]
        if token == "mp" and index + 1 < len(raw) and raw[index + 1].isdigit():
            tokens.append(f"mp-{raw[index + 1]}")
            index += 2
            continue
        tokens.append(token)
        index += 1
    return tokens


def _path_discriminator_label_map(
    token_by_key: Mapping[tuple[str, str], Sequence[str]],
    *,
    max_length: int,
) -> dict[tuple[str, str], str]:
    if not token_by_key:
        return {}
    keys = list(token_by_key)
    token_lists = [list(token_by_key[key]) for key in keys]
    if len(keys) == 1:
        return {keys[0]: _compact_path_label(_default_path_label(token_lists[0]), max_length)}

    common_length = _common_prefix_length(token_lists)
    max_suffix_width = max(max(len(tokens) - common_length, 1) for tokens in token_lists)
    for width in range(1, max_suffix_width + 1):
        labels = {
            key: _label_from_suffix(tokens, common_length, width)
            for key, tokens in zip(keys, token_lists, strict=True)
        }
        compact_labels = {key: _compact_path_label(label, max_length) for key, label in labels.items()}
        if _labels_are_unique(compact_labels):
            return compact_labels

    labels = {
        key: _compact_path_label(_default_path_label(tokens), max_length)
        for key, tokens in zip(keys, token_lists, strict=True)
    }
    if _labels_are_unique(labels):
        return labels
    return {
        key: _compact_path_label_with_suffix(label, f"-{index + 1}", max_length)
        for index, (key, label) in enumerate(labels.items())
    }


def _common_prefix_length(token_lists: Sequence[Sequence[str]]) -> int:
    if not token_lists:
        return 0
    limit = min(len(tokens) for tokens in token_lists)
    prefix_length = 0
    for index in range(limit):
        value = token_lists[0][index]
        if any(tokens[index] != value for tokens in token_lists[1:]):
            break
        prefix_length += 1
    return prefix_length


def _label_from_suffix(tokens: Sequence[str], start: int, width: int) -> str:
    if start >= len(tokens):
        return _default_path_label(tokens)
    return _join_path_label_tokens(tokens[start : min(len(tokens), start + width)])


def _default_path_label(tokens: Sequence[str]) -> str:
    if not tokens:
        return ""
    if "+" in tokens:
        plus_index = list(tokens).index("+")
        left = tokens[max(0, plus_index - 1) : plus_index]
        right = tokens[plus_index + 1 :]
        return _join_path_label_tokens([*left, "+", *right])
    if len(tokens) >= 3 and _SHORT_VARIANT_TOKEN_RE.fullmatch(str(tokens[-1])):
        return _join_path_label_tokens(tokens[-3:])
    if len(tokens) >= 2 and _CELL_PATH_TOKEN_RE.fullmatch(str(tokens[-2])):
        return _join_path_label_tokens(tokens[-2:])
    return str(tokens[-1])


def _join_path_label_tokens(tokens: Sequence[str]) -> str:
    label = ""
    for token in tokens:
        text = str(token)
        if text == "+":
            label = f"{label}+"
            continue
        if label and not label.endswith("+"):
            label = f"{label}-"
        label = f"{label}{text}"
    return label


def _compact_path_label(label: str, max_length: int) -> str:
    if max_length <= 0 or len(label) <= max_length:
        return label
    return label[:max_length]


def _compact_path_label_with_suffix(label: str, suffix: str, max_length: int) -> str:
    if max_length <= 0:
        return f"{label}{suffix}"
    if len(suffix) >= max_length:
        return suffix[-max_length:]
    base = label[: max_length - len(suffix)]
    return f"{base}{suffix}"


def _labels_are_unique(labels: Mapping[object, str]) -> bool:
    values = list(labels.values())
    return len(values) == len(set(values))


@dataclass(frozen=True)
class PhaseCandidateValidationRules:
    """Configurable row filters for phase-diagram candidate tables."""

    name_column: str = "Name"
    path_column: str = "Path"
    adsorbate_column: str = "adsorbate"
    empty_adsorbate_values: tuple[str, ...] = ("", "nan", "none", "false")
    adsorbate_tokens: tuple[str, ...] = ()
    adsorbate_name_pattern: NamePattern | None = None
    adsorbate_name_search_after_pattern: NamePattern | None = None
    excluded_name_substrings: Mapping[str, Sequence[str]] = field(default_factory=dict)
    excluded_name_patterns: Mapping[str, Sequence[NamePattern]] = field(default_factory=dict)
    allowed_elements: tuple[str, ...] = ()
    element_count_columns: tuple[str, ...] = ()
    extra_element_reason: str = "extra_element_count"
    bulk_phase_sets: tuple[str, ...] = ("Bulk", "bulk")
    bulk_excluded_name_substrings: Mapping[str, Sequence[str]] = field(default_factory=dict)
    bulk_excluded_name_patterns: Mapping[str, Sequence[NamePattern]] = field(default_factory=dict)
    bulk_excluded_path_substrings: Mapping[str, Sequence[str]] = field(default_factory=dict)
    bulk_excluded_path_patterns: Mapping[str, Sequence[NamePattern]] = field(default_factory=dict)

    @classmethod
    def from_mapping(
        cls,
        values: PhaseCandidateValidationRules | Mapping[str, object] | None,
    ) -> PhaseCandidateValidationRules:
        """Build validation rules from a JSON/YAML-friendly mapping."""
        if values is None:
            values = {}
        elif isinstance(values, cls):
            return values
        elif hasattr(values, "to_mapping"):
            values = values.to_mapping()
        values = dict(values)
        return cls(
            name_column=str(values.get("name_column", "Name")),
            path_column=str(values.get("path_column", "Path")),
            adsorbate_column=str(values.get("adsorbate_column", "adsorbate")),
            empty_adsorbate_values=_tuple(values.get("empty_adsorbate_values", ("", "nan", "none", "false"))),
            adsorbate_tokens=_tuple(values.get("adsorbate_tokens", ())),
            adsorbate_name_pattern=_optional_pattern_text(values.get("adsorbate_name_pattern")),
            adsorbate_name_search_after_pattern=_optional_pattern_text(
                values.get("adsorbate_name_search_after_pattern")
            ),
            excluded_name_substrings=_string_sequence_mapping(values.get("excluded_name_substrings")),
            excluded_name_patterns=_string_sequence_mapping(values.get("excluded_name_patterns")),
            allowed_elements=_tuple(values.get("allowed_elements", ())),
            element_count_columns=_tuple(values.get("element_count_columns", ())),
            extra_element_reason=str(values.get("extra_element_reason", "extra_element_count")),
            bulk_phase_sets=_tuple(values.get("bulk_phase_sets", ("Bulk", "bulk"))),
            bulk_excluded_name_substrings=_string_sequence_mapping(values.get("bulk_excluded_name_substrings")),
            bulk_excluded_name_patterns=_string_sequence_mapping(values.get("bulk_excluded_name_patterns")),
            bulk_excluded_path_substrings=_string_sequence_mapping(values.get("bulk_excluded_path_substrings")),
            bulk_excluded_path_patterns=_string_sequence_mapping(values.get("bulk_excluded_path_patterns")),
        )

    def to_mapping(self) -> dict[str, object]:
        """Return a JSON/YAML-friendly representation of these rules."""
        return {
            "name_column": self.name_column,
            "path_column": self.path_column,
            "adsorbate_column": self.adsorbate_column,
            "empty_adsorbate_values": list(self.empty_adsorbate_values),
            "adsorbate_tokens": list(self.adsorbate_tokens),
            "adsorbate_name_pattern": _optional_pattern_text(self.adsorbate_name_pattern),
            "adsorbate_name_search_after_pattern": _optional_pattern_text(
                self.adsorbate_name_search_after_pattern
            ),
            "excluded_name_substrings": _string_sequence_mapping(self.excluded_name_substrings),
            "excluded_name_patterns": _pattern_sequence_mapping(self.excluded_name_patterns),
            "allowed_elements": list(self.allowed_elements),
            "element_count_columns": list(self.element_count_columns),
            "extra_element_reason": self.extra_element_reason,
            "bulk_phase_sets": list(self.bulk_phase_sets),
            "bulk_excluded_name_substrings": _string_sequence_mapping(self.bulk_excluded_name_substrings),
            "bulk_excluded_name_patterns": _pattern_sequence_mapping(self.bulk_excluded_name_patterns),
            "bulk_excluded_path_substrings": _string_sequence_mapping(self.bulk_excluded_path_substrings),
            "bulk_excluded_path_patterns": _pattern_sequence_mapping(self.bulk_excluded_path_patterns),
        }


def validate_phase_candidates(
    frame: pd.DataFrame,
    *,
    system: str = "",
    phase_set: str = "",
    allowed_elements: Sequence[str] = (),
    rules: PhaseCandidateValidationRules | Mapping[str, object] | None = None,
) -> pd.DataFrame:
    """Return a row-level audit for generic phase-candidate cleaning.

    Examples
    --------
    >>> import pandas as pd
    >>> from onepiece.phase_diagrams import PhaseCandidateValidationRules, validate_phase_candidates
    >>> rules = PhaseCandidateValidationRules(excluded_name_substrings={"backup_candidate": ("backup",)})
    >>> audit = validate_phase_candidates(
    ...     pd.DataFrame({"Name": ["M-clean", "M-clean-backup"], "M": [4, 4]}),
    ...     allowed_elements=("M",),
    ...     rules=rules,
    ... )
    >>> audit["status"].tolist()
    ['kept', 'dropped']
    """
    active_rules = _coerce_phase_candidate_rules(rules)
    audit = pd.DataFrame(index=frame.index)
    audit["system"] = system
    audit["phase_set"] = phase_set
    audit["Name"] = _string_column(frame, active_rules.name_column)
    audit["Path"] = _string_column(frame, active_rules.path_column)

    merged_allowed_elements = tuple(
        dict.fromkeys([*active_rules.allowed_elements, *(str(element) for element in allowed_elements)])
    )
    reasons = _phase_candidate_reason_masks(
        frame,
        rules=active_rules,
        phase_set=phase_set,
        allowed_elements=merged_allowed_elements,
    )

    reason_text: list[str] = []
    for row_index in frame.index:
        row_reasons = [reason for reason, mask in reasons.items() if bool(mask.loc[row_index])]
        reason_text.append(";".join(row_reasons))
    audit["drop_reasons"] = reason_text
    audit["status"] = np.where(audit["drop_reasons"].eq(""), "kept", "dropped")
    return audit.reset_index(drop=True)


def clean_phase_candidates(
    frame: pd.DataFrame,
    *,
    system: str = "",
    phase_set: str = "",
    allowed_elements: Sequence[str] = (),
    rules: PhaseCandidateValidationRules | Mapping[str, object] | None = None,
    audit_attr: str = "phase_input_cleaning_audit",
) -> pd.DataFrame:
    """Drop invalid phase candidates and attach the validation audit."""
    audit = validate_phase_candidates(
        frame,
        system=system,
        phase_set=phase_set,
        allowed_elements=allowed_elements,
        rules=rules,
    )
    kept_mask = audit["status"].eq("kept").to_numpy()
    cleaned = frame.loc[kept_mask].copy()
    cleaned.attrs[audit_attr] = audit
    return cleaned


@dataclass(frozen=True)
class SurfaceAlloyComparabilityRules:
    """Rules for keeping comparable clean and surface-alloy parent rows.

    .. code-block:: python

       rules = SurfaceAlloyComparabilityRules(max_fmax=0.02)
    """

    name_column: str = "Name"
    path_column: str = "Path"
    energy_column: str = "E"
    fmax_column: str = "fmax"
    kpoints_grid_column: str = "input_kpoints_grid"
    cell_a_column: str = "a"
    cell_b_column: str = "b"
    outcar_column: str = "has_outcar"
    contcar_column: str = "has_contcar"
    structure_columns: tuple[str, ...] = ("struc", "CONTCAR", "structure", "atoms")
    modifier_top_layer_count_column: str = "modifier_top_layer_count"
    modifier_count_column: str = "structure_modifier_count"
    surface_capacity_column: str = "surface_modifier_capacity_atoms"
    coverage_fraction_column: str = "analysis_modifier_fraction"
    coverage_basis_column: str = "surface_coverage_basis"
    step_edge_coverage_basis: str = "211 step-edge row"
    max_fmax: float = 0.01
    min_inplane_k_times_cell_A: float = 25.0
    max_coverage_fraction: float = 1.0
    require_same_size_clean_reference: bool = True
    require_at_least_clean_kpoint_density: bool = True
    require_top_layer_modifier: bool = True
    require_finite_energy: bool = True
    require_finite_fmax: bool = True
    require_kpoints_metadata: bool = True
    require_outcar: bool = True
    require_contcar: bool = True
    variant_token_pattern: str = r"^[a-z][a-z0-9_-]*$"
    excluded_variant_tokens: tuple[str, ...] = ("bulk",)
    preferred_hkl_variant_suffix: str = "hk"
    preferred_hkl_variant_hkls: tuple[str, ...] = ("211",)
    drop_unqualified_hkl_when_preferred_variant_present: bool = True

    @classmethod
    def from_mapping(
        cls,
        values: SurfaceAlloyComparabilityRules | Mapping[str, object] | None,
    ) -> SurfaceAlloyComparabilityRules:
        if values is None:
            values = {}
        elif isinstance(values, cls):
            return values
        values = dict(values)
        return cls(
            name_column=str(values.get("name_column", "Name")),
            path_column=str(values.get("path_column", "Path")),
            energy_column=str(values.get("energy_column", "E")),
            fmax_column=str(values.get("fmax_column", "fmax")),
            kpoints_grid_column=str(values.get("kpoints_grid_column", "input_kpoints_grid")),
            cell_a_column=str(values.get("cell_a_column", "a")),
            cell_b_column=str(values.get("cell_b_column", "b")),
            outcar_column=str(values.get("outcar_column", "has_outcar")),
            contcar_column=str(values.get("contcar_column", "has_contcar")),
            structure_columns=_tuple(values.get("structure_columns", ("struc", "CONTCAR", "structure", "atoms"))),
            modifier_top_layer_count_column=str(
                values.get("modifier_top_layer_count_column", "modifier_top_layer_count")
            ),
            modifier_count_column=str(values.get("modifier_count_column", "structure_modifier_count")),
            surface_capacity_column=str(values.get("surface_capacity_column", "surface_modifier_capacity_atoms")),
            coverage_fraction_column=str(values.get("coverage_fraction_column", "analysis_modifier_fraction")),
            coverage_basis_column=str(values.get("coverage_basis_column", "surface_coverage_basis")),
            step_edge_coverage_basis=str(values.get("step_edge_coverage_basis", "211 step-edge row")),
            max_fmax=float(values.get("max_fmax", 0.01)),
            min_inplane_k_times_cell_A=float(values.get("min_inplane_k_times_cell_A", 25.0)),
            max_coverage_fraction=float(values.get("max_coverage_fraction", 1.0)),
            require_same_size_clean_reference=bool(values.get("require_same_size_clean_reference", True)),
            require_at_least_clean_kpoint_density=bool(values.get("require_at_least_clean_kpoint_density", True)),
            require_top_layer_modifier=bool(values.get("require_top_layer_modifier", True)),
            require_finite_energy=bool(values.get("require_finite_energy", True)),
            require_finite_fmax=bool(values.get("require_finite_fmax", True)),
            require_kpoints_metadata=bool(values.get("require_kpoints_metadata", True)),
            require_outcar=bool(values.get("require_outcar", True)),
            require_contcar=bool(values.get("require_contcar", True)),
            variant_token_pattern=str(values.get("variant_token_pattern", r"^[a-z][a-z0-9_-]*$")),
            excluded_variant_tokens=_tuple(values.get("excluded_variant_tokens", ("bulk",))),
            preferred_hkl_variant_suffix=str(values.get("preferred_hkl_variant_suffix", "hk")),
            preferred_hkl_variant_hkls=_tuple(values.get("preferred_hkl_variant_hkls", ("211",))),
            drop_unqualified_hkl_when_preferred_variant_present=bool(
                values.get("drop_unqualified_hkl_when_preferred_variant_present", True)
            ),
        )

    def to_mapping(self) -> dict[str, object]:
        """Return a JSON-serializable mapping of the active comparability rules."""
        return asdict(self)


def surface_alloy_comparability_rules_for_preset(preset: str) -> SurfaceAlloyComparabilityRules:
    """Return named surface-alloy curation rules.

    .. code-block:: python

       rules = surface_alloy_comparability_rules_for_preset("strict")

    ``strict`` keeps the comparable-surface contract. ``minimal`` is intended
    for reproducing older notebook-style Chapter 3 candidate sets: it keeps
    materialized energy/force/file-status checks, composition scope, and max
    1 ML coverage, while dropping the later comparability gates for same-size
    clean references, k-point-density metadata, top-layer metadata, and
    automatic replacement of plain ``211`` rows by ``211_hk`` rows. Both
    presets require coordinate-verified exclusive top-step-row occupation for
    211 alloys; missing or ambiguous geometry cannot pass minimal curation.
    """
    normalized = str(preset).strip().lower()
    if normalized in {"", "strict", "default"}:
        return SurfaceAlloyComparabilityRules()
    if normalized in {"minimal", "historical", "notebook", "notebook_curated"}:
        return SurfaceAlloyComparabilityRules(
            min_inplane_k_times_cell_A=0.0,
            require_same_size_clean_reference=False,
            require_at_least_clean_kpoint_density=False,
            require_top_layer_modifier=False,
            require_kpoints_metadata=False,
            drop_unqualified_hkl_when_preferred_variant_present=False,
        )
    raise ValueError(f"Unknown surface-alloy comparability preset: {preset!r}")


def validate_comparable_surface_alloy_rows(
    frame: pd.DataFrame,
    *,
    host: str,
    modifier: str,
    hkl: str | int | None = None,
    clean_frame: pd.DataFrame | None = None,
    rules: SurfaceAlloyComparabilityRules | Mapping[str, object] | None = None,
) -> pd.DataFrame:
    """Return a row-level audit for comparable surface-alloy parent rows.

    Rows outside the requested ``host``/``modifier``/``hkl`` surface-alloy
    scope are marked ``passed_through`` and are not dropped by
    :func:`filter_comparable_surface_alloy_rows`. Rows inside the scope are
    dropped only with explicit reasons such as ``kpoint_density_too_low`` or
    ``adsorbate_or_descendant_path``.

    .. code-block:: python

       audit = validate_comparable_surface_alloy_rows(frame, host="Cu", modifier="Zn", hkl="111")
    """
    active_rules = SurfaceAlloyComparabilityRules.from_mapping(rules)
    host_text = str(host)
    modifier_text = str(modifier)
    hkl_text = "" if hkl is None else str(hkl)
    source = frame.copy()
    reference = source if clean_frame is None else pd.concat([source, clean_frame], ignore_index=False, sort=False)
    clean_by_key = _surface_clean_rows_by_key(
        reference,
        host=host_text,
        hkl=hkl_text,
        rules=active_rules,
    )
    preferred_variant_keys = _preferred_hkl_variant_keys(
        reference,
        host=host_text,
        hkl=hkl_text,
        rules=active_rules,
    )

    audit_rows: list[dict[str, object]] = []
    variant_pattern = re.compile(active_rules.variant_token_pattern)
    for index, row in source.iterrows():
        name = str(row.get(active_rules.name_column, ""))
        path_text = str(row.get(active_rules.path_column, ""))
        context = _surface_alloy_path_context(path_text)
        role = "out_of_scope"
        reasons: list[str] = []
        clean_path = ""
        clean_name = ""
        min_k_length = np.nan
        clean_min_k_length = np.nan

        if not _surface_alloy_context_in_scope(context, host=host_text, modifier=modifier_text, hkl=hkl_text):
            audit_rows.append(
                {
                    "row_index": index,
                    "Name": name,
                    "Path": path_text,
                    "hkl": "" if context is None else str(context.get("hkl", "")),
                    "hkl_raw": "" if context is None else str(context.get("hkl_raw", "")),
                    "hkl_variant": "" if context is None else str(context.get("hkl_variant", "")),
                    "surface_kind": "" if context is None else str(context.get("surface_kind", "")),
                    "size": "" if context is None else str(context.get("size", "")),
                    "role": role,
                    "status": "passed_through",
                    "drop_reasons": "",
                    "same_size_clean_path": clean_path,
                    "same_size_clean_name": clean_name,
                    "min_inplane_k_times_cell_A": min_k_length,
                    "clean_min_inplane_k_times_cell_A": clean_min_k_length,
                }
            )
            continue

        role = "clean_reference" if context["surface_kind"] == "clean" else "surface_alloy"
        if role == "surface_alloy":
            clean = clean_by_key.get((context["host"], context["hkl_raw"], context["size"]))
            if clean is None and active_rules.require_same_size_clean_reference:
                reasons.append("missing_same_size_clean_reference")
            elif clean is not None:
                clean_path = str(clean.get(active_rules.path_column, ""))
                clean_name = str(clean.get(active_rules.name_column, ""))
                clean_min_k_length = _minimum_inplane_k_times_cell(clean, rules=active_rules)
        else:
            clean_path = path_text
            clean_name = name

        if _surface_alloy_superseded_by_preferred_hkl_variant(
            context,
            preferred_variant_keys=preferred_variant_keys,
            rules=active_rules,
        ):
            reasons.append("superseded_by_preferred_hkl_variant")
        reasons.extend(_surface_alloy_hkl_variant_reasons(context, rules=active_rules))
        reasons.extend(_surface_alloy_path_reasons(context, role=role, variant_pattern=variant_pattern, rules=active_rules))
        reasons.extend(_surface_alloy_file_quality_reasons(row, rules=active_rules))
        reasons.extend(
            _surface_alloy_element_reasons(
                row,
                host=host_text,
                modifier=modifier_text,
                role=role,
                rules=active_rules,
            )
        )
        reasons.extend(
            _surface_alloy_coverage_reasons(
                row,
                modifier=modifier_text,
                hkl=str(context.get("hkl", "")),
                role=role,
                rules=active_rules,
            )
        )

        min_k_length = _minimum_inplane_k_times_cell(row, rules=active_rules)
        if not np.isfinite(min_k_length):
            if active_rules.require_kpoints_metadata:
                reasons.append("missing_kpoints_metadata")
        elif min_k_length < active_rules.min_inplane_k_times_cell_A:
            reasons.append("kpoint_density_too_low")
        if (
            role == "surface_alloy"
            and active_rules.require_at_least_clean_kpoint_density
            and np.isfinite(min_k_length)
            and np.isfinite(clean_min_k_length)
            and min_k_length + 1e-9 < clean_min_k_length
        ):
            reasons.append("kpoint_density_below_clean_reference")

        reason_text = ";".join(dict.fromkeys(reasons))
        audit_rows.append(
            {
                "row_index": index,
                "Name": name,
                "Path": path_text,
                "hkl": str(context.get("hkl", "")),
                "hkl_raw": str(context.get("hkl_raw", "")),
                "hkl_variant": str(context.get("hkl_variant", "")),
                "surface_kind": str(context.get("surface_kind", "")),
                "size": str(context.get("size", "")),
                "role": role,
                "status": "dropped" if reason_text else "kept",
                "drop_reasons": reason_text,
                "same_size_clean_path": clean_path,
                "same_size_clean_name": clean_name,
                "min_inplane_k_times_cell_A": min_k_length,
                "clean_min_inplane_k_times_cell_A": clean_min_k_length,
            }
        )
    return pd.DataFrame(audit_rows)


def filter_comparable_surface_alloy_rows(
    frame: pd.DataFrame,
    *,
    host: str,
    modifier: str,
    hkl: str | int | None = None,
    clean_frame: pd.DataFrame | None = None,
    rules: SurfaceAlloyComparabilityRules | Mapping[str, object] | None = None,
    audit_attr: str = "surface_alloy_comparability_audit",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep comparable surface-alloy rows and return ``(kept, audit)``.

    .. code-block:: python

       kept, audit = filter_comparable_surface_alloy_rows(frame, host="Cu", modifier="Zn")
    """
    audit = validate_comparable_surface_alloy_rows(
        frame,
        host=host,
        modifier=modifier,
        hkl=hkl,
        clean_frame=clean_frame,
        rules=rules,
    )
    kept_indices = audit.loc[audit["status"].ne("dropped"), "row_index"].tolist()
    kept = frame.loc[kept_indices].copy()
    kept.attrs[audit_attr] = audit
    return kept, audit


def materialize_surface_alloy_coverage_columns(
    frame: pd.DataFrame,
    *,
    host: str,
    modifier: str,
    hkl: str | int | None = None,
    coverage_basis_column: str = "surface_coverage_basis",
    step_edge_coverage_basis: str = "211 step-edge row",
    flat_surface_coverage_basis: str = "one exposed surface layer",
) -> pd.DataFrame:
    """Fill missing surface-alloy coverage columns from materialized row identity.

    The operation is HDF-only: it uses already materialized element counts plus
    the slab-size token recorded in the row identity.  For 211 surfaces the
    modifier coverage is normalized by the step-edge row length, not by all slab
    atoms or by the full exposed terrace.
    """
    if frame.empty:
        return frame.copy()
    result = frame.copy()

    hkl_filter = "" if hkl is None else str(hkl)
    for column in ('step_edge_geometry_status', 'step_edge_geometry_method',
                   'step_edge_top_atom_indices', 'step_edge_outside_modifier_indices'):
        if column in result:
            result[column] = result[column].astype(object)
    for index, row in result.iterrows():
        context = _surface_alloy_path_context(str(row.get("Path", "")))
        if not _surface_alloy_context_in_scope(context, host=str(host), modifier=str(modifier), hkl=hkl_filter):
            continue
        role = "clean_reference" if str(context.get("surface_kind", "")) == "clean" else "surface_alloy"
        context_hkl = str(context.get("hkl", ""))
        modifier_count = _finite_row_float(row, "structure_modifier_count")
        if not np.isfinite(modifier_count):
            modifier_count = _finite_row_float(row, str(modifier))
            if np.isfinite(modifier_count):
                result.at[index, "structure_modifier_count"] = modifier_count
        if role != "surface_alloy":
            capacity = _surface_modifier_capacity_from_size(context.get("size", ""), hkl=context_hkl)
            if np.isfinite(capacity) and not np.isfinite(_finite_row_float(row, "surface_modifier_capacity_atoms")):
                result.at[index, "surface_modifier_capacity_atoms"] = capacity
            if not np.isfinite(_finite_row_float(row, "analysis_modifier_fraction")):
                result.at[index, "analysis_modifier_fraction"] = 0.0
            if not np.isfinite(_finite_row_float(row, "Monolayer_alloy")):
                result.at[index, "Monolayer_alloy"] = 0.0
            if context_hkl == "211" and not str(row.get(coverage_basis_column, "") or "").strip():
                result.at[index, coverage_basis_column] = step_edge_coverage_basis
            continue

        capacity = _finite_row_float(row, "surface_modifier_capacity_atoms")
        if not np.isfinite(capacity):
            capacity = _surface_modifier_capacity_from_size(context.get("size", ""), hkl=context_hkl)
            if np.isfinite(capacity):
                result.at[index, "surface_modifier_capacity_atoms"] = capacity
        if context_hkl == "211":
            geometry = _surface_211_geometry(row, modifier=modifier)
            for column, value in geometry.items():
                result.at[index, column] = value
            result.at[index, "modifier_top_layer_count"] = geometry["step_edge_modifier_count"]
        if np.isfinite(modifier_count) and np.isfinite(capacity) and capacity > 0.0:
            coverage = modifier_count / capacity
            if not np.isfinite(_finite_row_float(row, "analysis_modifier_fraction")):
                result.at[index, "analysis_modifier_fraction"] = coverage
            if not np.isfinite(_finite_row_float(row, "Monolayer_alloy")):
                result.at[index, "Monolayer_alloy"] = coverage
        if not str(row.get(coverage_basis_column, "") or "").strip():
            result.at[index, coverage_basis_column] = (
                step_edge_coverage_basis
                if context_hkl == "211"
                else flat_surface_coverage_basis
            )
    result.attrs['surface_coverage_operation'] = {
        'operation': 'materialize_surface_alloy_coverage_columns',
        'input_rows': len(frame), 'output_rows': len(result), 'excluded_rows': 0,
        'used_columns': [c for c in ('Path', modifier, 'structure_modifier_count',
                                    'struc', 'CONTCAR', 'structure', 'atoms') if c in frame],
        'added_columns': sorted(set(result.columns) - set(frame.columns)),
        'modified_columns': [c for c in ('modifier_top_layer_count',) if c in frame],
        '211_geometry_policy': 'exclusive uppermost step-edge row; coordinate audit, not total-count inference',
    }
    return result


def _surface_alloy_path_context(path_text: str) -> dict[str, object] | None:
    parts = [part for part in Path(str(path_text)).parts if part not in {"/", ""}]
    if "slabs" not in parts:
        return None
    slabs_index = parts.index("slabs")
    if slabs_index < 1 or len(parts) <= slabs_index + 3:
        return None
    host = parts[slabs_index - 1]
    hkl_raw = str(parts[slabs_index + 1])
    hkl, hkl_variant = _split_surface_hkl_token(hkl_raw)
    surface_kind = parts[slabs_index + 2]
    size = parts[slabs_index + 3]
    tail = tuple(parts[slabs_index + 4 :])
    return {
        "host": str(host),
        "hkl": hkl,
        "hkl_raw": hkl_raw,
        "hkl_variant": hkl_variant,
        "surface_kind": str(surface_kind),
        "size": str(size),
        "tail": tail,
    }


def _step_edge_capacity_from_surface_size(size: object) -> float:
    match = re.fullmatch(r"(?:o_)?(?P<a>\d+)x(?P<b>\d+)x(?P<layers>\d+)(?:_[A-Za-z0-9_-]+)?", str(size))
    if not match:
        return float("nan")
    return float(match.group("a"))


def _surface_modifier_capacity_from_size(size: object, *, hkl: str) -> float:
    if str(hkl) == "211":
        return _step_edge_capacity_from_surface_size(size)
    match = re.fullmatch(r"(?:o_)?(?P<a>\d+)x(?P<b>\d+)x(?P<layers>\d+)(?:_[A-Za-z0-9_-]+)?", str(size))
    if not match:
        return float("nan")
    return float(match.group("a")) * float(match.group("b"))


def _split_surface_hkl_token(token: object) -> tuple[str, str]:
    text = str(token)
    match = re.fullmatch(r"(?P<hkl>[0-9]{3})(?:_(?P<variant>[A-Za-z0-9_-]+))?", text)
    if not match:
        return text, ""
    return match.group("hkl"), str(match.group("variant") or "")


def _surface_alloy_context_in_scope(
    context: Mapping[str, object] | None,
    *,
    host: str,
    modifier: str,
    hkl: str,
) -> bool:
    if context is None:
        return False
    if str(context.get("host", "")) != str(host):
        return False
    if hkl and str(context.get("hkl", "")) != str(hkl):
        return False
    surface_kind = str(context.get("surface_kind", ""))
    modifier_surface_pattern = rf"{re.escape(str(modifier))}[0-9]*-surface"
    return surface_kind == "clean" or re.fullmatch(modifier_surface_pattern, surface_kind) is not None


def _preferred_hkl_variant_keys(
    frame: pd.DataFrame,
    *,
    host: str,
    hkl: str,
    rules: SurfaceAlloyComparabilityRules,
) -> set[tuple[str, str]]:
    if not rules.drop_unqualified_hkl_when_preferred_variant_present:
        return set()
    preferred_hkls = {str(value) for value in rules.preferred_hkl_variant_hkls}
    suffix = str(rules.preferred_hkl_variant_suffix)
    keys: set[tuple[str, str]] = set()
    for _, row in frame.iterrows():
        context = _surface_alloy_path_context(str(row.get(rules.path_column, "")))
        if context is None:
            continue
        context_host = str(context.get("host", ""))
        context_hkl = str(context.get("hkl", ""))
        if context_host != str(host):
            continue
        if hkl and context_hkl != str(hkl):
            continue
        if context_hkl not in preferred_hkls:
            continue
        if str(context.get("hkl_variant", "")) == suffix:
            keys.add((context_host, context_hkl))
    return keys


def _surface_alloy_superseded_by_preferred_hkl_variant(
    context: Mapping[str, object],
    *,
    preferred_variant_keys: set[tuple[str, str]],
    rules: SurfaceAlloyComparabilityRules,
) -> bool:
    if not preferred_variant_keys:
        return False
    if not rules.drop_unqualified_hkl_when_preferred_variant_present:
        return False
    if str(context.get("hkl_variant", "")):
        return False
    key = (str(context.get("host", "")), str(context.get("hkl", "")))
    return key in preferred_variant_keys


def _surface_alloy_hkl_variant_reasons(
    context: Mapping[str, object],
    *,
    rules: SurfaceAlloyComparabilityRules,
) -> list[str]:
    variant = str(context.get("hkl_variant", ""))
    if not variant:
        return []
    if variant == str(rules.preferred_hkl_variant_suffix):
        return []
    return ["unsupported_hkl_variant"]


def _surface_clean_rows_by_key(
    frame: pd.DataFrame,
    *,
    host: str,
    hkl: str,
    rules: SurfaceAlloyComparabilityRules,
) -> dict[tuple[str, str, str], pd.Series]:
    clean_rows: list[tuple[tuple[str, str, str], pd.Series, float]] = []
    for _, row in frame.iterrows():
        context = _surface_alloy_path_context(str(row.get(rules.path_column, "")))
        if context is None or str(context.get("surface_kind", "")) != "clean":
            continue
        if str(context.get("host", "")) != str(host):
            continue
        if hkl and str(context.get("hkl", "")) != str(hkl):
            continue
        if not _row_contains_only_elements(row, allowed_elements=(host,), rules=rules):
            continue
        key = (str(context["host"]), str(context["hkl_raw"]), str(context["size"]))
        clean_rows.append((key, row.copy(), _minimum_inplane_k_times_cell(row, rules=rules)))
    clean_by_key: dict[tuple[str, str, str], pd.Series] = {}
    for key, row, _density in sorted(
        clean_rows,
        key=lambda item: (-_nan_to_negative_inf(item[2]), str(item[1].get(rules.name_column, ""))),
    ):
        if key not in clean_by_key:
            clean_by_key[key] = row
    return clean_by_key


def _surface_alloy_path_reasons(
    context: Mapping[str, object],
    *,
    role: str,
    variant_pattern: re.Pattern[str],
    rules: SurfaceAlloyComparabilityRules,
) -> list[str]:
    tail = tuple(str(value) for value in context.get("tail", ()))
    reasons: list[str] = []
    if role == "clean_reference":
        if tail:
            reasons.append("adsorbate_or_descendant_path")
        return reasons
    if len(tail) not in {1, 2}:
        reasons.append("adsorbate_or_descendant_path")
        return reasons
    if len(tail) == 2:
        variant = tail[1]
        if variant.lower() in set(rules.excluded_variant_tokens):
            reasons.append("not_surface_parent_variant")
        elif not variant_pattern.match(variant):
            reasons.append("adsorbate_or_descendant_path")
    return reasons


def _surface_alloy_file_quality_reasons(
    row: pd.Series,
    *,
    rules: SurfaceAlloyComparabilityRules,
) -> list[str]:
    reasons: list[str] = []
    energy = _finite_row_float(row, rules.energy_column)
    if rules.require_finite_energy and not np.isfinite(energy):
        reasons.append("missing_finite_energy")
    fmax = _finite_row_float(row, rules.fmax_column)
    if rules.require_finite_fmax and not np.isfinite(fmax):
        reasons.append("missing_finite_fmax")
    elif np.isfinite(fmax) and fmax > rules.max_fmax:
        reasons.append("fmax_above_threshold")
    if rules.require_outcar:
        reasons.extend(_boolean_file_status_reason(row, rules.outcar_column, reason="missing_outcar"))
    if rules.require_contcar:
        reasons.extend(_boolean_file_status_reason(row, rules.contcar_column, reason="missing_contcar"))
    return reasons


def _boolean_file_status_reason(row: pd.Series, column: str, *, reason: str) -> list[str]:
    if column not in row.index:
        return [f"missing_{column}_metadata"]
    value = row.get(column)
    if isinstance(value, str):
        ok = value.strip().lower() in {"true", "1", "yes"}
    else:
        ok = bool(value)
    return [] if ok else [reason]


def _surface_alloy_element_reasons(
    row: pd.Series,
    *,
    host: str,
    modifier: str,
    role: str,
    rules: SurfaceAlloyComparabilityRules,
) -> list[str]:
    allowed = (host,) if role == "clean_reference" else (host, modifier)
    reasons: list[str] = []
    if not _row_contains_only_elements(row, allowed_elements=allowed, rules=rules):
        reasons.append("extra_element_count")
    host_count = _element_count_from_row_or_structure(row, host, rules=rules)
    modifier_count = _element_count_from_row_or_structure(row, modifier, rules=rules)
    if role == "clean_reference":
        if not np.isfinite(host_count) or host_count <= 0:
            reasons.append("missing_host_count")
        if np.isfinite(modifier_count) and modifier_count > 1e-8:
            reasons.append("clean_reference_contains_modifier")
    else:
        if not np.isfinite(host_count) or host_count <= 0:
            reasons.append("missing_host_count")
        if not np.isfinite(modifier_count) or modifier_count <= 0:
            reasons.append("missing_modifier_count")
    return reasons


def _surface_alloy_coverage_reasons(
    row: pd.Series,
    *,
    modifier: str,
    hkl: str,
    role: str,
    rules: SurfaceAlloyComparabilityRules,
) -> list[str]:
    if role != "surface_alloy":
        return []
    reasons: list[str] = []
    modifier_count = _modifier_count_for_surface_scope(row, modifier=modifier, rules=rules)
    is_step_edge_surface = str(hkl) == "211"
    if is_step_edge_surface:
        coverage_basis = str(row.get(rules.coverage_basis_column, "")).strip()
        if coverage_basis != rules.step_edge_coverage_basis:
            reasons.append("missing_211_step_edge_coverage_basis")
        geometry = _surface_211_geometry(row, modifier=modifier, structure_columns=rules.structure_columns)
        status = geometry["step_edge_geometry_status"]
        if status != "valid":
            reasons.append(f"211_top_row_{status}")
    top_layer_count = _top_layer_modifier_count(row, modifier=modifier, rules=rules)
    if rules.require_top_layer_modifier and not is_step_edge_surface:
        if not (np.isfinite(modifier_count) and np.isfinite(top_layer_count)):
            reasons.append("missing_surface_layer_metadata")
        elif top_layer_count + 1e-8 < modifier_count:
            reasons.append("modifier_beyond_exposed_surface_layer")

    coverage = _finite_row_float(row, rules.coverage_fraction_column)
    if not np.isfinite(coverage):
        capacity = _finite_row_float(row, rules.surface_capacity_column)
        if np.isfinite(modifier_count) and np.isfinite(capacity) and capacity > 0:
            coverage = modifier_count / capacity
    if np.isfinite(coverage) and coverage > rules.max_coverage_fraction + 1e-8:
        reasons.append("coverage_above_max")
    return reasons


def _surface_211_geometry(
    row: pd.Series, *, modifier: str,
    structure_columns: Sequence[str] = ("struc", "CONTCAR", "structure", "atoms"),
) -> dict[str, object]:
    from onepiece.step_edge import step_edge_occupancy

    context = _surface_alloy_path_context(str(row.get("Path", ""))) or {}
    capacity = _step_edge_capacity_from_surface_size(context.get("size", ""))
    atoms = _primary_structure_from_row(row, structure_columns)
    return step_edge_occupancy(
        atoms, modifier=modifier, capacity=int(capacity) if np.isfinite(capacity) else 0,
    )


def _minimum_inplane_k_times_cell(
    row: pd.Series,
    *,
    rules: SurfaceAlloyComparabilityRules,
) -> float:
    grid = _parse_kpoint_grid(row.get(rules.kpoints_grid_column))
    a_value = _finite_row_float(row, rules.cell_a_column)
    b_value = _finite_row_float(row, rules.cell_b_column)
    if (not np.isfinite(a_value) or not np.isfinite(b_value)) and (
        atoms := _primary_structure_from_row(row, rules.structure_columns)
    ) is not None:
        try:
            cellpar = atoms.cell.cellpar()
            a_value = float(cellpar[0])
            b_value = float(cellpar[1])
        except Exception:
            pass
    if grid is None or not np.isfinite(a_value) or not np.isfinite(b_value):
        return float("nan")
    return float(min(grid[0] * a_value, grid[1] * b_value))


def _parse_kpoint_grid(value: object) -> tuple[int, int, int] | None:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, (tuple, list)):
        raw_parts = value
    else:
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none"}:
            return None
        for character in "(),[]":
            text = text.replace(character, " ")
        text = text.replace("x", " ").replace("X", " ").replace(",", " ")
        raw_parts = text.split()
    parts: list[int] = []
    for part in raw_parts:
        try:
            parts.append(int(float(part)))
        except (TypeError, ValueError):
            continue
    if len(parts) < 3:
        return None
    return int(parts[0]), int(parts[1]), int(parts[2])


def _row_contains_only_elements(
    row: pd.Series,
    *,
    allowed_elements: Sequence[str],
    rules: SurfaceAlloyComparabilityRules,
) -> bool:
    counts = _element_counts_from_row(row)
    allowed = {str(element) for element in allowed_elements}
    if counts:
        return all(element in allowed or abs(count) <= 1e-8 for element, count in counts.items())
    atoms = _primary_structure_from_row(row, rules.structure_columns)
    if atoms is None:
        return False
    try:
        return set(atoms.get_chemical_symbols()).issubset(allowed)
    except Exception:
        return False


def _element_count_from_row_or_structure(
    row: pd.Series,
    element: str,
    *,
    rules: SurfaceAlloyComparabilityRules,
) -> float:
    count = _row_element_count(row, element)
    if np.isfinite(count):
        return count
    atoms = _primary_structure_from_row(row, rules.structure_columns)
    if atoms is None:
        return float("nan")
    try:
        return float(atoms.get_chemical_symbols().count(str(element)))
    except Exception:
        return float("nan")


def _element_counts_from_row(row: pd.Series) -> dict[str, float]:
    counts: dict[str, float] = {}
    for column in row.index:
        if not isinstance(column, str) or column not in atomic_numbers:
            continue
        value = _finite_row_float(row, column)
        if np.isfinite(value):
            counts[column] = float(value)
    return counts


def _modifier_count_for_surface_scope(
    row: pd.Series,
    *,
    modifier: str,
    rules: SurfaceAlloyComparabilityRules,
) -> float:
    count = _finite_row_float(row, rules.modifier_count_column)
    if np.isfinite(count):
        return count
    return _element_count_from_row_or_structure(row, modifier, rules=rules)


def _top_layer_modifier_count(
    row: pd.Series,
    *,
    modifier: str,
    rules: SurfaceAlloyComparabilityRules,
) -> float:
    count = _finite_row_float(row, rules.modifier_top_layer_count_column)
    if np.isfinite(count):
        return count
    atoms = _primary_structure_from_row(row, rules.structure_columns)
    if atoms is None:
        return float("nan")
    try:
        symbols = np.asarray(atoms.get_chemical_symbols(), dtype=object)
        positions = np.asarray(atoms.get_positions(), dtype=float)
    except Exception:
        return float("nan")
    if symbols.size == 0 or positions.size == 0:
        return float("nan")
    top_z = float(np.nanmax(positions[:, 2]))
    modifier_mask = symbols == str(modifier)
    return float(np.count_nonzero(modifier_mask & ((top_z - positions[:, 2]) <= 0.75)))


def _primary_structure_from_row(row: pd.Series, columns: Sequence[str]) -> object | None:
    for column in columns:
        if column not in row.index:
            continue
        value = row.get(column)
        if isinstance(value, Atoms):
            return value
    return None


def _nan_to_negative_inf(value: float) -> float:
    return float(value) if np.isfinite(value) else float("-inf")


def default_phase_variables(**overrides: object) -> dict[str, object]:
    """Return a neutral default environment for symbolic phase expressions."""
    variables: dict[str, object] = {
        "x": 1.0,
        "pH2": 1.0,
        "pH2O": 1.0,
        "pCO2": 1.0,
        "pCO": 1.0,
        "T": 500.0,
        "kb": 8.617333262145e-5,
    }
    variables.update(overrides)
    return variables


def phase_symbol_locals(extra: Mapping[str, object] | None = None) -> dict[str, object]:
    locals_dict = dict(DEFAULT_PHASE_SYMBOLS)
    if extra:
        locals_dict.update(extra)
    return locals_dict


def _phase_candidate_reason_masks(
    frame: pd.DataFrame,
    *,
    rules: PhaseCandidateValidationRules,
    phase_set: str,
    allowed_elements: Sequence[str],
) -> dict[str, pd.Series]:
    names = _string_column(frame, rules.name_column)
    paths = _string_column(frame, rules.path_column)
    reasons: dict[str, pd.Series] = {
        "adsorbate_column": _nonempty_adsorbate_mask(frame, rules=rules),
        "adsorbate_name_marker": _adsorbate_name_marker_mask(names, rules=rules),
    }
    reasons.update(_substring_reason_masks(names, rules.excluded_name_substrings))
    reasons.update(_pattern_reason_masks(names, rules.excluded_name_patterns))
    reasons[rules.extra_element_reason] = _extra_element_count_mask(
        frame,
        allowed_elements=allowed_elements,
        element_count_columns=rules.element_count_columns,
    )
    if _is_bulk_phase_set(phase_set, rules.bulk_phase_sets):
        for source, mappings in (
            (names, rules.bulk_excluded_name_substrings),
            (paths, rules.bulk_excluded_path_substrings),
        ):
            for reason, mask in _substring_reason_masks(source, mappings).items():
                reasons[reason] = reasons.get(reason, pd.Series(False, index=frame.index)) | mask
        for source, mappings in (
            (names, rules.bulk_excluded_name_patterns),
            (paths, rules.bulk_excluded_path_patterns),
        ):
            for reason, mask in _pattern_reason_masks(source, mappings).items():
                reasons[reason] = reasons.get(reason, pd.Series(False, index=frame.index)) | mask
    return reasons


def _coerce_phase_candidate_rules(
    rules: PhaseCandidateValidationRules | Mapping[str, object] | None,
) -> PhaseCandidateValidationRules:
    if rules is None:
        return PhaseCandidateValidationRules()
    if isinstance(rules, PhaseCandidateValidationRules):
        return rules
    return PhaseCandidateValidationRules.from_mapping(rules)


def _string_column(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series("", index=frame.index, dtype=object)
    return frame[column].fillna("").astype(str)


def _nonempty_adsorbate_mask(frame: pd.DataFrame, *, rules: PhaseCandidateValidationRules) -> pd.Series:
    if rules.adsorbate_column not in frame.columns:
        return pd.Series(False, index=frame.index)
    empty_values = {value.lower() for value in rules.empty_adsorbate_values}
    adsorbates = frame[rules.adsorbate_column].fillna("").astype(str).str.strip().str.lower()
    return ~adsorbates.isin(empty_values)


def _adsorbate_name_marker_mask(names: pd.Series, *, rules: PhaseCandidateValidationRules) -> pd.Series:
    if rules.adsorbate_name_pattern is None and not rules.adsorbate_tokens:
        return pd.Series(False, index=names.index)
    pattern = (
        _compile_name_pattern(rules.adsorbate_name_pattern)
        if rules.adsorbate_name_pattern is not None
        else compile_adsorbate_pattern(tuple(rules.adsorbate_tokens))
    )
    anchor_pattern = _compile_name_pattern(rules.adsorbate_name_search_after_pattern)
    values = []
    for value in names:
        text = str(value)
        if anchor_pattern is not None:
            anchor = anchor_pattern.search(text)
            if anchor is None:
                values.append(False)
                continue
            text = text[anchor.end() :]
        values.append(bool(pattern.search(text)))
    return pd.Series(values, index=names.index)


def _substring_reason_masks(
    text: pd.Series,
    mappings: Mapping[str, Sequence[str]],
) -> dict[str, pd.Series]:
    masks: dict[str, pd.Series] = {}
    for reason, needles in mappings.items():
        mask = pd.Series(False, index=text.index)
        for needle in _as_sequence(needles):
            token = str(needle)
            if token:
                mask |= text.str.contains(token, case=False, regex=False, na=False)
        masks[str(reason)] = mask
    return masks


def _pattern_reason_masks(
    text: pd.Series,
    mappings: Mapping[str, Sequence[NamePattern]],
) -> dict[str, pd.Series]:
    masks: dict[str, pd.Series] = {}
    for reason, patterns in mappings.items():
        mask = pd.Series(False, index=text.index)
        for pattern_value in _as_sequence(patterns):
            pattern = _compile_name_pattern(pattern_value)
            if pattern is not None:
                mask |= text.map(lambda value, pattern=pattern: bool(pattern.search(str(value))))
        masks[str(reason)] = mask
    return masks


def _extra_element_count_mask(
    frame: pd.DataFrame,
    *,
    allowed_elements: Sequence[str],
    element_count_columns: Sequence[str],
) -> pd.Series:
    allowed = {str(element) for element in allowed_elements if str(element)}
    if not allowed:
        return pd.Series(False, index=frame.index)
    columns = tuple(element_count_columns) or _infer_element_count_columns(frame)
    mask = pd.Series(False, index=frame.index)
    for column in columns:
        column_name = str(column)
        if column_name not in frame.columns:
            continue
        element = _element_from_count_column(column_name)
        if not element or element in allowed:
            continue
        mask |= pd.to_numeric(frame[column_name], errors="coerce").fillna(0).ne(0)
    return mask


def _infer_element_count_columns(frame: pd.DataFrame) -> tuple[str, ...]:
    columns = []
    for column in frame.columns:
        column_name = str(column)
        if _element_from_count_column(column_name):
            columns.append(column_name)
    return tuple(columns)


def _element_from_count_column(column: str) -> str:
    if re.fullmatch(r"[A-Z][a-z]?", column):
        return column
    match = re.fullmatch(r"n_([A-Z][a-z]?)", column)
    return match.group(1) if match else ""


def _is_bulk_phase_set(phase_set: str, bulk_phase_sets: Sequence[str]) -> bool:
    target = str(phase_set).lower()
    return target in {str(value).lower() for value in bulk_phase_sets}


def _compile_name_pattern(pattern: NamePattern | None) -> re.Pattern[str] | None:
    if pattern is None:
        return None
    return re.compile(pattern, re.IGNORECASE) if isinstance(pattern, str) else pattern


def _as_sequence(values: object) -> tuple[object, ...]:
    if isinstance(values, str) or not isinstance(values, Sequence):
        return (values,)
    return tuple(values)


def _is_missing_scalar(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"", "nan", "none", "<na>"}
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _is_sequence_triplet(value: object) -> bool:
    if isinstance(value, str | bytes | Mapping):
        return False
    try:
        return len(value) == 3  # type: ignore[arg-type]
    except TypeError:
        return False


def _compact_miller_components(values: object) -> str:
    components: list[str] = []
    for component in values:  # type: ignore[union-attr]
        component_text = _miller_component_text(component)
        if component_text is None:
            return ""
        components.append(component_text)
    if all(re.fullmatch(r"\d", component) for component in components):
        return "".join(components)
    return " ".join(components)


def _miller_component_text(value: object) -> str | None:
    if _is_missing_scalar(value) or isinstance(value, bool):
        return None
    if isinstance(value, int | np.integer):
        return str(int(value))
    if isinstance(value, float | np.floating) and float(value).is_integer():
        return str(int(value))
    text = str(value).strip()
    if re.fullmatch(r"-?\d+", text):
        return str(int(text))
    try:
        number = float(text)
    except ValueError:
        return None
    if number.is_integer():
        return str(int(number))
    return None


def _is_bulk_section_value(value: object, bulk_values: Sequence[str]) -> bool:
    target = str(value).strip().lower()
    return target in {str(item).strip().lower() for item in bulk_values}


def _phase_diagram_section_metadata(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "phase_diagram_section",
        "phase_diagram_family",
        "phase_diagram_label",
        "miller_index",
        "source_values",
        "row_count",
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    rows: list[dict[str, object]] = []
    for section_key, subset in frame.groupby("phase_diagram_section", dropna=False, sort=False):
        first = subset.iloc[0]
        source_values = tuple(dict.fromkeys(subset["phase_diagram_source"].fillna("").astype(str).tolist()))
        rows.append(
            {
                "phase_diagram_section": str(section_key),
                "phase_diagram_family": str(first.get("phase_diagram_family", "")),
                "phase_diagram_label": str(first.get("phase_diagram_label", "")),
                "miller_index": str(first.get("miller_index", "")),
                "source_values": ";".join(value for value in source_values if value),
                "row_count": int(len(subset)),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _tuple(values: object) -> tuple[str, ...]:
    if isinstance(values, str):
        return (values,)
    if isinstance(values, Sequence):
        return tuple(str(value) for value in values)
    return ()


def _optional_pattern_text(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, re.Pattern):
        return value.pattern
    text = str(value)
    return text if text else None


def _string_sequence_mapping(values: object) -> dict[str, tuple[str, ...]]:
    if values is None:
        return {}
    try:
        items = dict(values).items()
    except (TypeError, ValueError):
        return {}
    return {str(key): _tuple(value) for key, value in items}


def _pattern_sequence_mapping(values: object) -> dict[str, tuple[str, ...]]:
    if values is None:
        return {}
    try:
        items = dict(values).items()
    except (TypeError, ValueError):
        return {}
    return {
        str(key): tuple(
            text
            for text in (_optional_pattern_text(item) for item in _as_sequence(value))
            if text is not None
        )
        for key, value in items
    }


def to_sympy_expression(value: object, *, locals_dict: Mapping[str, object] | None = None) -> sp.Basic:
    active_locals = phase_symbol_locals(locals_dict)
    if isinstance(value, sp.Basic):
        return _normalize_expression_symbols(value, active_locals)
    if value is None or pd.isna(value):
        return sp.nan
    if isinstance(value, int | float | np.integer | np.floating):
        return sp.Float(value)
    text = str(value).strip()
    if not text:
        return sp.nan
    return _normalize_expression_symbols(sp.sympify(text, locals=active_locals), active_locals)


def _normalize_expression_symbols(
    expression: sp.Basic,
    locals_dict: Mapping[str, object],
) -> sp.Basic:
    """Normalize symbols by name so shared free-energy expressions substitute cleanly."""
    replacements = {
        symbol: local_symbol
        for symbol in expression.free_symbols
        for local_symbol in (locals_dict.get(str(symbol)),)
        if isinstance(local_symbol, sp.Symbol) and symbol != local_symbol
    }
    return expression.xreplace(replacements) if replacements else expression


def substitute_variables(
    formula: object,
    *,
    variables: Mapping[str, object] | None,
    locals_dict: Mapping[str, object] | None = None,
) -> object:
    if variables is None:
        raise ValueError("variables must not be None.")
    expr = to_sympy_expression(formula, locals_dict=locals_dict)
    if expr is sp.nan:
        return expr
    try:
        active_locals = phase_symbol_locals(locals_dict)
        for key, value in variables.items():
            key_name = str(key)
            expr = expr.subs(sp.Symbol(key_name), value)
            expr = expr.subs(active_locals.get(key_name, sp.Symbol(key_name)), value)
        return expr
    except Exception:
        return expr


def evaluate_expression(
    expression: object,
    *,
    variable_symbol: str = "x",
    variable_values: Sequence[float] | np.ndarray,
    variables: Mapping[str, object] | None = None,
    locals_dict: Mapping[str, object] | None = None,
) -> np.ndarray:
    values = np.asarray(variable_values, dtype=float)
    expr = to_sympy_expression(expression, locals_dict=locals_dict)
    if variables:
        expr = substitute_variables(expr, variables=variables, locals_dict=locals_dict)
    if expr is sp.nan:
        return np.full(values.shape, np.nan, dtype=float)
    if isinstance(expr, int | float | np.integer | np.floating | sp.Float):
        return np.full(values.shape, float(expr), dtype=float)
    active_locals = phase_symbol_locals(locals_dict)
    symbol = active_locals.get(variable_symbol, sp.Symbol(variable_symbol))
    func = sp.lambdify(symbol, expr, modules=["numpy"])
    evaluated = func(values)
    if np.isscalar(evaluated):
        return np.full(values.shape, float(evaluated), dtype=float)
    return np.asarray(evaluated, dtype=float)


def stable_phase_scan(
    frame: pd.DataFrame,
    *,
    expression_column: str,
    variable_symbol: str = "x",
    variable_values: Sequence[float] | np.ndarray | None = None,
    variables: Mapping[str, object] | None = None,
    locals_dict: Mapping[str, object] | None = None,
    sort_by: str | None = None,
) -> PhaseScanResult:
    if variable_values is None:
        variable_values = np.logspace(-10, 10, 1000)
    ordered = frame.copy()
    if sort_by and sort_by in ordered.columns:
        ordered = ordered.sort_values(sort_by).copy()

    x_values = np.asarray(variable_values, dtype=float)
    scan = pd.DataFrame({variable_symbol: x_values})
    energy_columns: list[str] = []
    for index, row in ordered.iterrows():
        column_key = str(index)
        energy_columns.append(column_key)
        scan[column_key] = evaluate_expression(
            row.get(expression_column),
            variable_symbol=variable_symbol,
            variable_values=x_values,
            variables=variables,
            locals_dict=locals_dict,
        )

    scan["minimum"] = scan[energy_columns].min(axis=1)
    scan["phase_minimum"] = scan[energy_columns].idxmin(axis=1)
    stable_indices = [ordered.index[int(idx)] if str(idx).isdigit() else idx for idx in set(scan["phase_minimum"])]
    stable = ordered.loc[stable_indices].copy()
    if sort_by and sort_by in stable.columns:
        stable = stable.sort_values(sort_by).copy()
    return PhaseScanResult(stable_frame=stable, scan_table=scan)


def estimate_phase_scan_slopes(
    frame: pd.DataFrame,
    *,
    expression_column: str,
    temperature: float = 500.0,
    variable_symbol: str = "x",
    locals_dict: Mapping[str, object] | None = None,
) -> pd.Series:
    """Notebook-style symbolic slope estimate on a logarithmic x axis."""
    active_locals = phase_symbol_locals(locals_dict)
    x_symbol = active_locals.get(variable_symbol, sp.Symbol(variable_symbol))
    ex = sp.exp(x_symbol)
    slopes: dict[object, object] = {}
    for index, row in frame.iterrows():
        expr = to_sympy_expression(row.get(expression_column), locals_dict=locals_dict)
        if expr is sp.nan:
            slopes[index] = sp.nan
            continue
        try:
            shifted = substitute_variables(expr, variables={"T": temperature}, locals_dict=locals_dict).subs(x_symbol, ex)
            slopes[index] = sp.simplify(sp.diff(shifted, x_symbol))
        except Exception:
            slopes[index] = sp.nan
    return pd.Series(slopes, name="slope")


def estimate_pairwise_log_linear_crossings(
    frame: pd.DataFrame,
    *,
    expression_column: str,
    variable_symbol: str = "x",
    label_column: str | None = None,
    variable_low: float | None = None,
    variable_high: float | None = None,
    variables: Mapping[str, object] | None = None,
    locals_dict: Mapping[str, object] | None = None,
    name_column: str = "Name",
    log_linear_tolerance: float = 1e-9,
) -> pd.DataFrame:
    """Estimate pairwise crossings for phase lines that are affine in ``ln(x)``.

    This helper is intended for chemical-potential phase-line plots such as
    ``G`` versus ``p(H2O)/p(H2)`` where each candidate is a straight line in
    logarithmic x-axis coordinates. The returned table is diagnostic: it
    includes every finite pairwise crossing, not only lower-envelope stable
    phase transitions.
    """
    if expression_column not in frame.columns:
        raise KeyError(f"Missing phase-expression column: {expression_column}")

    lower = float(variable_low) if variable_low is not None else -math.inf
    upper = float(variable_high) if variable_high is not None else math.inf
    if lower <= 0.0 and np.isfinite(lower):
        raise ValueError("variable_low must be positive for logarithmic crossing detection.")
    if upper <= 0.0 and np.isfinite(upper):
        raise ValueError("variable_high must be positive for logarithmic crossing detection.")
    if lower > upper:
        lower, upper = upper, lower
    ln_lower = math.log(lower) if np.isfinite(lower) else -math.inf
    ln_upper = math.log(upper) if np.isfinite(upper) else math.inf

    models = _log_linear_phase_models(
        frame,
        expression_column=expression_column,
        variable_symbol=variable_symbol,
        label_column=label_column,
        variables=variables,
        locals_dict=locals_dict,
        name_column=name_column,
        log_linear_tolerance=log_linear_tolerance,
    )

    rows: list[dict[str, object]] = []
    for left_position, left in enumerate(models):
        for right in models[left_position + 1 :]:
            if label_column and _phase_labels_equal(left["label"], right["label"]):
                continue
            slope_delta = float(left["slope_per_ln_x"]) - float(right["slope_per_ln_x"])
            if abs(slope_delta) <= 1e-14:
                continue
            ln_value = (float(right["intercept_at_1"]) - float(left["intercept_at_1"])) / slope_delta
            if not np.isfinite(ln_value) or not (ln_lower <= ln_value <= ln_upper):
                continue
            if abs(float(ln_value)) > MAX_FLOAT_LOG:
                continue
            crossing_value = math.exp(float(ln_value))
            crossing_energy = float(left["intercept_at_1"]) + float(left["slope_per_ln_x"]) * float(ln_value)
            rows.append(
                {
                    "left_index": left["index"],
                    "right_index": right["index"],
                    "left_name": left["name"],
                    "right_name": right["name"],
                    "left_label": left["label"],
                    "right_label": right["label"],
                    "crossing_value": crossing_value,
                    "crossing_energy": crossing_energy,
                    "crossing_ln_value": float(ln_value),
                    "crossing_log10_value": float(ln_value) / math.log(10.0),
                    "left_intercept_at_1": left["intercept_at_1"],
                    "right_intercept_at_1": right["intercept_at_1"],
                    "left_slope_per_ln_x": left["slope_per_ln_x"],
                    "right_slope_per_ln_x": right["slope_per_ln_x"],
                    "left_log_linear_residual": left["log_linear_residual"],
                    "right_log_linear_residual": right["log_linear_residual"],
                }
            )
    return pd.DataFrame(rows).sort_values("crossing_value").reset_index(drop=True) if rows else pd.DataFrame(
        columns=[
            "left_index",
            "right_index",
            "left_name",
            "right_name",
            "left_label",
            "right_label",
            "crossing_value",
            "crossing_energy",
            "crossing_ln_value",
            "crossing_log10_value",
            "left_intercept_at_1",
            "right_intercept_at_1",
            "left_slope_per_ln_x",
            "right_slope_per_ln_x",
            "left_log_linear_residual",
            "right_log_linear_residual",
        ]
    )


def stable_log_linear_envelope_transitions(
    frame: pd.DataFrame,
    *,
    expression_column: str,
    variable_symbol: str = "x",
    label_column: str | None = None,
    variable_low: float | None = None,
    variable_high: float | None = None,
    variables: Mapping[str, object] | None = None,
    locals_dict: Mapping[str, object] | None = None,
    name_column: str = "Name",
    log_linear_tolerance: float = 1e-9,
) -> pd.DataFrame:
    """Return crossings where the lower-energy log-linear envelope changes."""
    models = _log_linear_phase_models(
        frame,
        expression_column=expression_column,
        variable_symbol=variable_symbol,
        label_column=label_column,
        variables=variables,
        locals_dict=locals_dict,
        name_column=name_column,
        log_linear_tolerance=log_linear_tolerance,
    )
    if not models:
        return _empty_log_linear_crossing_table(stable_only=True)

    pairwise = estimate_pairwise_log_linear_crossings(
        frame,
        expression_column=expression_column,
        variable_symbol=variable_symbol,
        # Stability belongs to calculation rows, not presentation labels.
        # Distinct structures at the same coverage may cross one another.
        label_column=None,
        variable_low=variable_low,
        variable_high=variable_high,
        variables=variables,
        locals_dict=locals_dict,
        name_column=name_column,
        log_linear_tolerance=log_linear_tolerance,
    )
    if pairwise.empty:
        return _empty_log_linear_crossing_table(stable_only=True)

    crossing_ln_values = sorted(pairwise["crossing_ln_value"].astype(float).unique())
    probe_values: list[float] = [crossing_ln_values[0] - 1.0]
    probe_values.extend(
        (left + right) / 2.0
        for left, right in zip(crossing_ln_values[:-1], crossing_ln_values[1:], strict=True)
        if right - left > 1e-10
    )
    probe_values.append(crossing_ln_values[-1] + 1.0)

    stable_models: list[dict[str, object]] = []
    for ln_value in probe_values:
        _, model = min(
            (
                (
                    float(model["intercept_at_1"]) + float(model["slope_per_ln_x"]) * ln_value,
                    model,
                )
                for model in models
            ),
            key=lambda item: item[0],
        )
        if not stable_models or stable_models[-1]["index"] != model["index"]:
            stable_models.append(model)

    rows: list[dict[str, object]] = []
    for transition_index, (left, right) in enumerate(zip(stable_models[:-1], stable_models[1:], strict=True), start=1):
        transition = _crossing_row_between_models(pairwise, left["index"], right["index"])
        if transition is None:
            slope_delta = float(left["slope_per_ln_x"]) - float(right["slope_per_ln_x"])
            if abs(slope_delta) <= 1e-14:
                continue
            ln_value = (float(right["intercept_at_1"]) - float(left["intercept_at_1"])) / slope_delta
            if abs(float(ln_value)) > MAX_FLOAT_LOG:
                continue
            crossing_value = math.exp(float(ln_value))
            crossing_energy = float(left["intercept_at_1"]) + float(left["slope_per_ln_x"]) * float(ln_value)
            transition = {
                "left_index": left["index"],
                "right_index": right["index"],
                "left_name": left["name"],
                "right_name": right["name"],
                "left_label": left["label"],
                "right_label": right["label"],
                "crossing_value": crossing_value,
                "crossing_energy": crossing_energy,
                "crossing_ln_value": float(ln_value),
                "crossing_log10_value": float(ln_value) / math.log(10.0),
                "left_intercept_at_1": left["intercept_at_1"],
                "right_intercept_at_1": right["intercept_at_1"],
                "left_slope_per_ln_x": left["slope_per_ln_x"],
                "right_slope_per_ln_x": right["slope_per_ln_x"],
                "left_log_linear_residual": left["log_linear_residual"],
                "right_log_linear_residual": right["log_linear_residual"],
            }
        row = dict(transition)
        row["left_index"] = left["index"]
        row["right_index"] = right["index"]
        row["left_name"] = left["name"]
        row["right_name"] = right["name"]
        row["left_label"] = left["label"]
        row["right_label"] = right["label"]
        row["left_intercept_at_1"] = left["intercept_at_1"]
        row["right_intercept_at_1"] = right["intercept_at_1"]
        row["left_slope_per_ln_x"] = left["slope_per_ln_x"]
        row["right_slope_per_ln_x"] = right["slope_per_ln_x"]
        row["left_log_linear_residual"] = left["log_linear_residual"]
        row["right_log_linear_residual"] = right["log_linear_residual"]
        row["stable_transition_index"] = transition_index
        rows.append(row)

    return pd.DataFrame(rows).sort_values("crossing_value").reset_index(drop=True) if rows else _empty_log_linear_crossing_table(stable_only=True)


def stable_log_linear_envelope_intervals(
    frame: pd.DataFrame,
    *,
    expression_column: str,
    variable_low: float,
    variable_high: float,
    variable_symbol: str = "x",
    label_column: str | None = None,
    variables: Mapping[str, object] | None = None,
    locals_dict: Mapping[str, object] | None = None,
    name_column: str = "Name",
    log_linear_tolerance: float = 1e-9,
    require_all_rows: bool = True,
) -> pd.DataFrame:
    """Return exact lower-envelope intervals clipped to finite positive bounds.

    Transition discovery is global and analytical. ``variable_low`` and
    ``variable_high`` only clip the returned display intervals; they do not
    restrict which lines participate in lower-envelope construction.
    """
    lower, upper = sorted((float(variable_low), float(variable_high)))
    if not (np.isfinite(lower) and np.isfinite(upper) and lower > 0.0):
        raise ValueError("variable_low and variable_high must be finite and positive")
    models = _log_linear_phase_models(
        frame,
        expression_column=expression_column,
        variable_symbol=variable_symbol,
        label_column=label_column,
        variables=variables,
        locals_dict=locals_dict,
        name_column=name_column,
        log_linear_tolerance=log_linear_tolerance,
    )
    model_indices = {model["index"] for model in models}
    invalid_indices = [index for index in frame.index if index not in model_indices]
    if require_all_rows and invalid_indices:
        raise ValueError(
            f"Rows are not finite log-linear functions of {variable_symbol!r}: {invalid_indices}"
        )
    if not models:
        return pd.DataFrame(
            columns=[
                "row_index",
                "name",
                "label",
                "variable_start",
                "variable_end",
                "ln_variable_start",
                "ln_variable_end",
                "intercept_at_1",
                "slope_per_ln_x",
                "log_linear_residual",
            ]
        )

    transitions = stable_log_linear_envelope_transitions(
        frame.loc[list(model_indices)],
        expression_column=expression_column,
        variable_symbol=variable_symbol,
        label_column=label_column,
        variables=variables,
        locals_dict=locals_dict,
        name_column=name_column,
        log_linear_tolerance=log_linear_tolerance,
    )
    ln_lower = math.log(lower)
    ln_upper = math.log(upper)
    internal = [] if transitions.empty else [
        float(value)
        for value in transitions["crossing_ln_value"]
        if ln_lower < float(value) < ln_upper
    ]
    boundaries = [ln_lower, *sorted(set(internal)), ln_upper]
    rows: list[dict[str, object]] = []
    for ln_start, ln_end in zip(boundaries[:-1], boundaries[1:], strict=True):
        probe = 0.5 * (ln_start + ln_end)
        _, stable = min(
            (
                (
                    float(model["intercept_at_1"]) + float(model["slope_per_ln_x"]) * probe,
                    model,
                )
                for model in models
            ),
            key=lambda item: item[0],
        )
        row = {
            "row_index": stable["index"],
            "name": stable["name"],
            "label": stable["label"],
            "variable_start": math.exp(ln_start),
            "variable_end": math.exp(ln_end),
            "ln_variable_start": ln_start,
            "ln_variable_end": ln_end,
            "intercept_at_1": stable["intercept_at_1"],
            "slope_per_ln_x": stable["slope_per_ln_x"],
            "log_linear_residual": stable["log_linear_residual"],
        }
        if rows and rows[-1]["row_index"] == row["row_index"]:
            rows[-1]["variable_end"] = row["variable_end"]
            rows[-1]["ln_variable_end"] = row["ln_variable_end"]
        else:
            rows.append(row)
    return pd.DataFrame(rows)


def log_axis_limits_from_transition_values(
    values: Sequence[float],
    *,
    fallback_limits: tuple[float, float],
    edge_fraction: float = 0.20,
    single_transition_log_span: float = 6.0,
) -> tuple[float, float]:
    """Return positive numeric axis limits padded in logarithmic coordinates.

    The returned tuple is ``(low, high)`` in data coordinates. For an inverted
    log axis, plot with ``set_xlim(high, low)``. With two or more values, the
    smallest and largest values sit at ``1 - edge_fraction`` and
    ``edge_fraction`` of the visible inverted log axis, respectively.
    """
    fallback_low, fallback_high = sorted(float(value) for value in fallback_limits)
    finite_logs = sorted(
        math.log(float(value))
        for value in values
        if np.isfinite(float(value)) and float(value) > 0.0
    )
    if not finite_logs:
        return fallback_low, fallback_high
    edge_fraction = max(0.0, min(float(edge_fraction), 0.45))
    if len(finite_logs) == 1 or np.isclose(finite_logs[0], finite_logs[-1]):
        center = finite_logs[0]
        half_span = float(single_transition_log_span) / 2.0
        return math.exp(center - half_span), math.exp(center + half_span)

    lowest = finite_logs[0]
    highest = finite_logs[-1]
    inner_fraction = max(1.0 - 2.0 * edge_fraction, 1e-12)
    padding = (highest - lowest) * edge_fraction / inner_fraction
    return math.exp(lowest - padding), math.exp(highest + padding)


def _phase_labels_equal(left: object, right: object) -> bool:
    left_numeric = pd.to_numeric(pd.Series([left]), errors="coerce").iloc[0]
    right_numeric = pd.to_numeric(pd.Series([right]), errors="coerce").iloc[0]
    if np.isfinite(left_numeric) and np.isfinite(right_numeric):
        return bool(np.isclose(float(left_numeric), float(right_numeric), atol=1e-9))
    return str(left) == str(right)


def _log_linear_phase_models(
    frame: pd.DataFrame,
    *,
    expression_column: str,
    variable_symbol: str,
    label_column: str | None,
    variables: Mapping[str, object] | None,
    locals_dict: Mapping[str, object] | None,
    name_column: str,
    log_linear_tolerance: float,
) -> list[dict[str, object]]:
    models: list[dict[str, object]] = []
    sample_values = np.array([1.0, math.sqrt(math.e), math.e], dtype=float)
    for row_index, row in frame.iterrows():
        values = evaluate_expression(
            row.get(expression_column),
            variable_symbol=variable_symbol,
            variable_values=sample_values,
            variables=variables,
            locals_dict=locals_dict,
        )
        values = np.asarray(values, dtype=float)
        if values.shape != sample_values.shape or not np.isfinite(values).all():
            continue
        intercept = float(values[0])
        slope = float(values[2] - values[0])
        midpoint_expected = intercept + 0.5 * slope
        residual = abs(float(values[1]) - midpoint_expected)
        scale = max(1.0, abs(intercept), abs(float(values[1])), abs(float(values[2])))
        if residual > float(log_linear_tolerance) * scale:
            continue
        models.append(
            {
                "index": row_index,
                "name": row.get(name_column, row_index),
                "label": row.get(label_column, np.nan) if label_column else np.nan,
                "intercept_at_1": intercept,
                "slope_per_ln_x": slope,
                "log_linear_residual": residual,
            }
        )
    return models


def _crossing_row_between_models(pairwise: pd.DataFrame, left_index: object, right_index: object) -> dict[str, object] | None:
    mask = (
        pairwise["left_index"].eq(left_index)
        & pairwise["right_index"].eq(right_index)
        | pairwise["left_index"].eq(right_index)
        & pairwise["right_index"].eq(left_index)
    )
    if not mask.any():
        return None
    return pairwise.loc[mask].iloc[0].to_dict()


def _empty_log_linear_crossing_table(*, stable_only: bool = False) -> pd.DataFrame:
    columns = [
        "left_index",
        "right_index",
        "left_name",
        "right_name",
        "left_label",
        "right_label",
        "crossing_value",
        "crossing_energy",
        "crossing_ln_value",
        "crossing_log10_value",
        "left_intercept_at_1",
        "right_intercept_at_1",
        "left_slope_per_ln_x",
        "right_slope_per_ln_x",
        "left_log_linear_residual",
        "right_log_linear_residual",
    ]
    if stable_only:
        columns.append("stable_transition_index")
    return pd.DataFrame(columns=columns)


def solve_phase_boundaries(
    stable_frame: pd.DataFrame,
    *,
    expression_column: str,
    solve_symbol: str = "x",
    sort_by: str | None = None,
    locals_dict: Mapping[str, object] | None = None,
) -> pd.DataFrame:
    ordered = stable_frame.copy()
    if sort_by and sort_by in ordered.columns:
        ordered = ordered.sort_values(sort_by).copy()
    active_locals = phase_symbol_locals(locals_dict)
    symbol = active_locals.get(solve_symbol, sp.Symbol(solve_symbol))

    rows: list[dict[str, object]] = []
    previous: pd.Series | None = None
    for _, current in ordered.iterrows():
        if previous is None:
            previous = current
            continue
        left_expr = to_sympy_expression(previous.get(expression_column), locals_dict=locals_dict)
        right_expr = to_sympy_expression(current.get(expression_column), locals_dict=locals_dict)
        delta = sp.simplify(left_expr - right_expr)
        solutions = sp.solve(delta, symbol)
        rows.append(
            {
                "left_name": previous.get("Name", previous.name),
                "right_name": current.get("Name", current.name),
                "left_index": previous.name,
                "right_index": current.name,
                "delta_expression": delta,
                "solutions": solutions,
            }
        )
        previous = current
    return pd.DataFrame(rows)


def build_surface_free_energy_expressions(
    frame: pd.DataFrame,
    *,
    base_column: str = "form_G",
    area_column: str = "Area",
    correction_map: Mapping[str, tuple[str, object]] | None = None,
    output_column: str = "phase_expression_per_area",
    normalize_by_area: bool = True,
    locals_dict: Mapping[str, object] | None = None,
) -> pd.DataFrame:
    """Build generic symbolic per-area phase expressions.

    `correction_map` maps a delta column to a pair of:
    - stored reference chemical-potential column name
    - target symbolic expression for the new chemical potential

    Example:
        {"delta_Ga": ("mu_Ga", mu_ga_expr)}
    """
    correction_map = correction_map or {}
    df = frame.copy()
    expressions: list[sp.Basic] = []

    for _, row in df.iterrows():
        base_expr = to_sympy_expression(row.get(base_column), locals_dict=locals_dict)
        if base_expr is sp.nan:
            expressions.append(sp.nan)
            continue
        expr = base_expr
        for delta_column, (reference_mu_column, target_mu_expr) in correction_map.items():
            delta_value = pd.to_numeric(pd.Series([row.get(delta_column)]), errors="coerce").fillna(0.0).iloc[0]
            reference_mu = pd.to_numeric(pd.Series([row.get(reference_mu_column)]), errors="coerce").fillna(0.0).iloc[0]
            if float(delta_value) == 0.0:
                continue
            expr = expr + float(delta_value) * (float(reference_mu) - to_sympy_expression(target_mu_expr, locals_dict=locals_dict))

        area_value = pd.to_numeric(pd.Series([row.get(area_column)]), errors="coerce").iloc[0]
        if normalize_by_area and pd.notna(area_value) and float(area_value) != 0.0:
            expr = sp.simplify(expr / float(area_value))
        expressions.append(expr)

    df[output_column] = expressions
    unit = SURFACE_PHASE_EXPRESSION_UNIT if normalize_by_area else TOTAL_PHASE_EXPRESSION_UNIT
    normalization = SURFACE_PHASE_EXPRESSION_NORMALIZATION if normalize_by_area else TOTAL_PHASE_EXPRESSION_NORMALIZATION
    df[f"{output_column}_unit"] = unit
    df[f"{output_column}_normalization"] = normalization
    if output_column == "phase_expression":
        df["phase_expression_unit"] = unit
        df["phase_expression_normalization"] = normalization
    return df


def normalize_phase_expressions_by_count(
    frame: pd.DataFrame,
    *,
    expression_column: str,
    count_column: str,
    output_column: str,
    unit: str,
    normalization: str = "count",
    allow_zero_reference: bool = True,
    locals_dict: Mapping[str, object] | None = None,
) -> pd.DataFrame:
    """Normalize symbolic phase expressions by a stoichiometric count column.

    Rows with a zero count can only be kept when the expression is exactly zero.
    This supports separated reservoir reference rows in per-modifier phase
    diagrams without assigning a fictitious finite formation energy.
    """
    if expression_column not in frame.columns:
        raise KeyError(f"Missing expression column: {expression_column}")
    if count_column not in frame.columns:
        raise KeyError(f"Missing count column: {count_column}")

    df = frame.copy()
    counts = pd.to_numeric(df[count_column], errors="coerce")
    normalized: list[sp.Basic] = []
    for row_index, row in df.iterrows():
        expression = to_sympy_expression(row.get(expression_column), locals_dict=locals_dict)
        count = counts.loc[row_index]
        if pd.notna(count) and float(count) > 0.0:
            normalized.append(sp.simplify(expression / float(count)))
            continue
        simplified = sp.simplify(expression) if expression is not sp.nan else sp.nan
        if allow_zero_reference and expression is not sp.nan and simplified.is_zero is True:
            normalized.append(sp.Integer(0))
            continue
        normalized.append(sp.nan)

    df[output_column] = normalized
    df[f"{output_column}_unit"] = unit
    df[f"{output_column}_normalization"] = normalization
    if output_column == "phase_expression":
        df["phase_expression_unit"] = unit
        df["phase_expression_normalization"] = normalization
    return df


def build_corrected_phase_expressions(
    frame: pd.DataFrame,
    *,
    energy_column: str | None = "form_G",
    normalized_energy_column: str | None = "form_G_per_Area",
    area_column: str = "Area",
    correction_map: Mapping[str, tuple[str, object]] | None = None,
    output_column: str = "phase_expression",
    free_energy_expression_column: str = FREE_ENERGY_EXPRESSION_COLUMN,
    prefer_free_energy_expression: bool = True,
    ensure_free_energy_expression: bool = False,
    divide_by_area: bool | None = None,
    locals_dict: Mapping[str, object] | None = None,
) -> pd.DataFrame:
    """Build generic corrected symbolic phase expressions.

    Parameters
    ----------
    frame
        Input dataframe containing energy and reference columns.
    energy_column
        Base total free-energy-like column, for example ``form_G``.
        If ``free_energy_expression`` is present, it is preferred by default as
        the symbolic base expression.
    normalized_energy_column
        Optional already-normalized column, for example ``form_G_per_Area``.
        When ``divide_by_area`` is not explicitly set, its presence disables
        area division because the values are already normalized.
    area_column
        Column used for area normalization when needed.
    correction_map
        Maps a delta column to ``(reference_mu_column, target_mu_expression)``.
        Example: ``{"delta_Ga": ("mu_Ga", "(Ga2O3 - 3*H2O + 3*H2)/2")}``
    output_column
        Name of the new symbolic expression column.
    divide_by_area
        If ``None``, infer from ``normalized_energy_column`` availability.
    """
    working = (
        add_free_energy_expressions(frame, output_column=free_energy_expression_column)
        if ensure_free_energy_expression and free_energy_expression_column not in frame.columns
        else frame
    )
    uses_free_energy_expression = bool(
        prefer_free_energy_expression
        and free_energy_expression_column
        and free_energy_expression_column in working.columns
    )

    if divide_by_area is None:
        divide_by_area = (
            True
            if uses_free_energy_expression
            else normalized_energy_column is None or normalized_energy_column not in working.columns
        )

    source_column = free_energy_expression_column if uses_free_energy_expression else energy_column
    if (
        not uses_free_energy_expression
        and not divide_by_area
        and normalized_energy_column
        and normalized_energy_column in working.columns
    ):
        source_column = normalized_energy_column
    if source_column is None:
        raise KeyError("No phase-diagram energy column was selected.")

    corrected = build_surface_free_energy_expressions(
        working,
        base_column=source_column,
        area_column=area_column,
        correction_map={} if uses_free_energy_expression else correction_map,
        output_column=output_column,
        normalize_by_area=divide_by_area,
        locals_dict=locals_dict,
    )
    corrected["phase_expression_source_column"] = source_column
    return corrected


def summarize_phase_field_stability(
    frame: pd.DataFrame,
    *,
    stable_index: np.ndarray,
    stable_energy: np.ndarray,
    x_values: Sequence[float] | np.ndarray,
    t_values: Sequence[float] | np.ndarray,
    group_label: str | None = None,
    x_label: str = "x",
    t_label: str = "T",
    name_column: str = "Name",
) -> pd.DataFrame:
    xx, tt = np.meshgrid(np.asarray(x_values, dtype=float), np.asarray(t_values, dtype=float), indexing="xy")
    records: list[dict[str, object]] = []
    for phase_id in np.unique(stable_index):
        mask = stable_index == phase_id
        row = frame.iloc[int(phase_id)]
        records.append(
            {
                "group": group_label,
                "phase_id": int(phase_id),
                "index": row.name,
                "Name": row.get(name_column, row.name),
                "Formula": row.get("Formula", ""),
                "stable_fraction": float(mask.mean()),
                "stable_percent": float(mask.mean() * 100.0),
                f"{t_label}_min": float(tt[mask].min()),
                f"{t_label}_max": float(tt[mask].max()),
                f"{x_label}_min": float(xx[mask].min()),
                f"{x_label}_max": float(xx[mask].max()),
                "min_energy": float(stable_energy[mask].min()),
            }
        )
    return pd.DataFrame(records).sort_values("stable_fraction", ascending=False).reset_index(drop=True)


def build_phase_field_grid(
    frame: pd.DataFrame,
    *,
    expression_column: str,
    x_symbol: str,
    x_values: Sequence[float] | np.ndarray,
    t_symbol: str = "T",
    t_values: Sequence[float] | np.ndarray = (),
    variables: Mapping[str, object] | None = None,
    locals_dict: Mapping[str, object] | None = None,
) -> PhaseFieldResult:
    x_grid = np.asarray(x_values, dtype=float)
    t_grid = np.asarray(t_values, dtype=float)
    xx, tt = np.meshgrid(x_grid, t_grid, indexing="xy")

    energy_surfaces: list[np.ndarray] = []
    active_locals = phase_symbol_locals(locals_dict)
    x_sym = active_locals.get(x_symbol, sp.Symbol(x_symbol))
    t_sym = active_locals.get(t_symbol, sp.Symbol(t_symbol))
    replacement_symbols = {
        active_locals.get(str(key), sp.Symbol(str(key))): value
        for key, value in (variables or {}).items()
        if str(key) not in {x_symbol, t_symbol}
    }

    for _, row in frame.iterrows():
        expr = to_sympy_expression(row.get(expression_column), locals_dict=locals_dict)
        if replacement_symbols:
            expr = expr.subs(replacement_symbols)
        func = sp.lambdify((t_sym, x_sym), expr, modules=["numpy"])
        values = func(tt, xx)
        if np.isscalar(values):
            values = np.full(xx.shape, float(values), dtype=float)
        energy_surfaces.append(np.asarray(values, dtype=float))

    energy_grid = np.stack(energy_surfaces, axis=0)
    stable_index = np.nanargmin(energy_grid, axis=0)
    stable_energy = np.nanmin(energy_grid, axis=0)
    return PhaseFieldResult(
        energy_grid=energy_grid,
        stable_index=stable_index,
        stable_energy=stable_energy,
    )


def build_fixed_temperature_phase_intervals(
    frame: pd.DataFrame,
    *,
    expression_column: str = "phase_expression",
    label_column: str = "Name",
    color_column: str = "alloy_percent",
    temperature_k: float = 500.0,
    displayed_ratio_bounds: tuple[float, float] = (1e-8, 1.0),
    ratio_points: int = 2000,
    ratio_symbol: str = "p_H2_over_p_H2O",
    temperature_symbol: str = "T",
    clean_reference_label: str = "clean reference",
    include_clean_reference: bool = True,
    locals_dict: Mapping[str, object] | None = None,
) -> FixedTemperaturePhaseResult:
    """Return stable intervals at one temperature on ``p(H2O)/p(H2)``.

    Input expressions use the OnePiece ``p_H2_over_p_H2O`` convention.  The
    displayed ratio is its reciprocal, matching the Chapter 3 fixed-temperature
    multiphase plots and the CO2-conversion guide convention.
    """
    cardinal_colors = color_column == "phase_cardinal"
    required = [expression_column, label_column]
    if not cardinal_colors:
        required.append(color_column)
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise KeyError(f"Missing fixed-temperature phase columns: {missing}")
    lower, upper = sorted(map(float, displayed_ratio_bounds))
    if not (np.isfinite(lower) and np.isfinite(upper) and lower > 0.0):
        raise ValueError("displayed_ratio_bounds must contain finite positive values")
    if int(ratio_points) < 2:
        raise ValueError("ratio_points must be at least 2")
    temperature_value = float(temperature_k)
    if not np.isfinite(temperature_value) or temperature_value <= 0.0:
        raise ValueError("temperature_k must be finite and positive")

    # Stable row identity can live in a string index in OnePiece frames.  The
    # envelope algorithm uses positional integer indices, including when the
    # optional clean reference is disabled.
    candidates = frame.copy().reset_index(drop=True)
    candidates.insert(0, "phase_source_index", list(frame.index))
    if include_clean_reference:
        clean = {column: np.nan for column in candidates.columns}
        clean["phase_source_index"] = "__clean_reference__"
        clean[label_column] = str(clean_reference_label)
        clean[color_column] = 0.0
        clean[expression_column] = sp.Integer(0)
        candidates = pd.concat([pd.DataFrame([clean]), candidates], ignore_index=True)

    displayed_ratios = np.logspace(
        math.log10(lower), math.log10(upper), int(ratio_points)
    )
    active_locals = phase_symbol_locals(locals_dict)
    input_ratio = sp.Symbol(ratio_symbol, positive=True)
    temperature = sp.Symbol(temperature_symbol, real=True)
    surfaces: list[np.ndarray] = []
    valid_positions: list[int] = []
    expressions: list[object] = []
    for position, row in candidates.iterrows():
        expression = to_sympy_expression(
            row.get(expression_column), locals_dict=active_locals
        )
        for symbol in tuple(expression.free_symbols):
            if str(symbol) == ratio_symbol:
                expression = expression.subs(symbol, input_ratio)
            elif str(symbol) == temperature_symbol:
                expression = expression.subs(symbol, temperature)
        expressions.append(sp.simplify(expression))
        fixed = expression.subs(temperature, temperature_value)
        unresolved = fixed.free_symbols - {input_ratio}
        if unresolved:
            raise ValueError(
                f"Phase {row.get(label_column, position)!r} has unresolved symbols: "
                f"{sorted(map(str, unresolved))}"
            )
        function = sp.lambdify(input_ratio, fixed, modules=["numpy"])
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            values = np.asarray(function(1.0 / displayed_ratios), dtype=float)
        if values.ndim == 0:
            values = np.full(displayed_ratios.shape, float(values))
        if values.shape != displayed_ratios.shape or not np.isfinite(values).any():
            continue
        surfaces.append(values)
        valid_positions.append(int(position))
    candidates[expression_column] = expressions
    if not surfaces:
        raise ValueError("No finite phase expressions are available")
    matrix = np.vstack(surfaces)
    finite_any = np.isfinite(matrix).any(axis=0)
    if not finite_any.all():
        raise ValueError("No finite phase energy is available over part of the ratio range")
    stable_local = np.nanargmin(matrix, axis=0)
    stable_positions = np.asarray(valid_positions, dtype=int)[stable_local]

    rows: list[dict[str, object]] = []
    start = 0
    for stop in range(1, len(displayed_ratios) + 1):
        if stop < len(displayed_ratios) and stable_positions[stop] == stable_positions[start]:
            continue
        position = int(stable_positions[start])
        row = candidates.iloc[position]
        label_value = row.get(label_column, position)
        numeric_label = pd.to_numeric(pd.Series([label_value]), errors="coerce").iloc[0]
        phase_label = str(label_value)
        if np.isfinite(numeric_label) and "percent" in label_column.casefold():
            phase_label = f"{float(numeric_label):g}%"
        rows.append(
            {
                "ratio_start": float(displayed_ratios[start]),
                "ratio_end": float(displayed_ratios[stop - 1]),
                "candidate_position": position,
                "phase_source_index": row.get("phase_source_index"),
                "phase_label": phase_label,
                "color_value": pd.to_numeric(
                    pd.Series([row.get(color_column)]), errors="coerce"
                ).iloc[0],
            }
        )
        start = stop
    intervals = pd.DataFrame(rows)
    if cardinal_colors:
        # The fixed-temperature plots use an inverted ratio axis, so their
        # visual left-to-right order is the reverse of the ascending ratio
        # scan used above.  Materialize that order as 1, 2, 3, ... for color.
        intervals["color_value"] = np.arange(len(intervals), 0, -1, dtype=float)
        candidates[color_column] = np.nan
        for interval in intervals.itertuples(index=False):
            candidates.loc[int(interval.candidate_position), color_column] = float(
                interval.color_value
            )
    return FixedTemperaturePhaseResult(
        candidates=candidates,
        intervals=intervals,
        temperature_k=temperature_value,
        ratio_values=displayed_ratios,
        expression_column=expression_column,
        label_column=label_column,
        color_column=color_column,
    )


def plot_fixed_temperature_phase_diagram(
    panels: Mapping[str, FixedTemperaturePhaseResult],
    *,
    colors: Sequence[str] = ("#0072B2", "#F0F0F0", "#D55E00"),
    co2_conversion_percentages: Sequence[float] = (1.0, 10.0),
    plot_label_fontsize: float = 9.0,
    legend_fontsize: float = 9.0,
    tick_fontsize: float = 9.0,
    axis_label_fontsize: float = 11.0,
    invert_x_axis: bool = True,
    figsize: tuple[float, float] | None = None,
    x_axis_label: str = r"$p(H_2O)/p(H_2)$",
    colorbar_label: str | None = None,
    phase_label_rotation: float = 90.0,
    color_min: float | None = None,
    color_max: float | None = None,
    ax: object | None = None,
) -> tuple[object, Sequence[object]]:
    """Plot Chapter 3-style stacked fixed-temperature phase bands."""
    from matplotlib import pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    if len(colors) != 3:
        raise ValueError("Exactly three colormap colors are required")
    if not panels:
        raise ValueError("At least one phase panel is required")
    if ax is not None and len(panels) != 1:
        raise ValueError("A supplied axis can only be used with one panel")
    if ax is None:
        figure, axes_array = plt.subplots(
            len(panels),
            1,
            figsize=figsize or (11.0, max(4.8, 1.52 * len(panels))),
            sharex=True,
        )
        axes = list(np.atleast_1d(axes_array))
    else:
        figure = ax.figure
        axes = [ax]
    cmap = LinearSegmentedColormap.from_list("OnePieceThreeColor", list(colors))
    color_values = np.asarray(
        [
            value
            for result in panels.values()
            for value in pd.to_numeric(result.intervals["color_value"], errors="coerce")
            if np.isfinite(value)
        ],
        dtype=float,
    )
    lower_color = (
        float(color_min)
        if color_min is not None
        else (0.0 if next(iter(panels.values())).color_column == "alloy_percent" else float(color_values.min()) if color_values.size else 0.0)
    )
    upper_color = (
        float(color_max)
        if color_max is not None
        else (100.0 if next(iter(panels.values())).color_column == "alloy_percent" else float(color_values.max()) if color_values.size else 1.0)
    )
    if lower_color > upper_color:
        raise ValueError("Phase color minimum must not exceed its maximum")
    if np.isclose(lower_color, upper_color):
        upper_color = lower_color + 1.0
    normalization = Normalize(vmin=lower_color, vmax=upper_color, clip=True)
    guide_ratios = np.asarray(
        h2o_h2_ratio_from_co2_conversion_percent(co2_conversion_percentages),
        dtype=float,
    )
    for axis, (panel_label, result) in zip(axes, panels.items(), strict=True):
        panel_normalization = normalization
        if result.color_column == "phase_cardinal":
            panel_values = pd.to_numeric(
                result.intervals["color_value"], errors="coerce"
            ).dropna()
            if not panel_values.empty:
                panel_lower = float(panel_values.min())
                panel_upper = float(panel_values.max())
                if np.isclose(panel_lower, panel_upper):
                    panel_upper = panel_lower + 1.0
                panel_normalization = Normalize(
                    vmin=panel_lower, vmax=panel_upper, clip=True
                )
        lower = float(result.ratio_values.min())
        upper = float(result.ratio_values.max())
        axis.set_xscale("log")
        axis.set_xlim((upper, lower) if invert_x_axis else (lower, upper))
        axis.set_ylim(0.0, 1.0)
        axis.set_yticks([])
        axis.set_ylabel(
            str(panel_label),
            rotation=0,
            ha="right",
            va="center",
            fontsize=axis_label_fontsize,
        )
        axis.tick_params(axis="both", labelsize=tick_fontsize)
        for _, interval in result.intervals.iterrows():
            value = float(interval["color_value"]) if np.isfinite(interval["color_value"]) else lower_color
            left = float(interval["ratio_start"])
            right = float(interval["ratio_end"])
            axis.fill_between(
                [left, right], 0.0, 1.0,
                color=cmap(panel_normalization(value)), edgecolor="#222222", linewidth=0.7,
            )
            log_width = abs(math.log10(right) - math.log10(left))
            label = str(interval["phase_label"])
            if log_width >= max(0.22, 0.026 * len(label)):
                axis.text(
                    math.sqrt(left * right), 0.5, label,
                    ha="center",
                    va="center",
                    rotation=float(phase_label_rotation),
                    fontsize=plot_label_fontsize,
                )
        for guide_index, (percentage, ratio) in enumerate(
            zip(co2_conversion_percentages, guide_ratios, strict=True)
        ):
            if np.isfinite(ratio) and lower <= ratio <= upper:
                axis.axvline(ratio, color="#202020", linestyle=(0, (2, 2)), linewidth=1.0)
                if axis is axes[0]:
                    axis.text(
                        ratio,
                        1.04 + 0.13 * guide_index,
                        f"{float(percentage):g}% CO2",
                        transform=axis.get_xaxis_transform(),
                        ha="center",
                        va="bottom",
                        fontsize=plot_label_fontsize,
                        clip_on=False,
                    )
    axes[-1].set_xlabel(str(x_axis_label), fontsize=axis_label_fontsize)
    colorbar = figure.colorbar(
        ScalarMappable(norm=normalization, cmap=cmap),
        ax=axes,
        fraction=0.025,
        pad=0.02,
    )
    colorbar.set_label(
        str(colorbar_label or next(iter(panels.values())).color_column),
        fontsize=legend_fontsize,
    )
    colorbar.ax.tick_params(labelsize=tick_fontsize)
    return figure, axes


def build_ordered_phase_boundaries(
    frame: pd.DataFrame,
    *,
    expression_column: str,
    clean_reference_label: str = "clean reference",
    ordering_temperature_k: float = 500.0,
    ratio_symbol: str = "p_H2_over_p_H2O",
    temperature_symbol: str = "T",
    ratio_bounds: tuple[float, float] = (1e-8, 1e8),
    name_column: str = "Name",
    locals_dict: Mapping[str, object] | None = None,
) -> OrderedPhaseBoundaryResult:
    """Find adjacent stable phases without constructing all pairwise crossings.

    The clean alloying reference is the zero function. Starting from that
    phase at the lower ratio bound, the algorithm finds only the next forward
    crossing from the currently stable phase. The resulting order is then used
    to solve symbolic boundary functions of temperature between adjacent phases.
    Boundaries are assumed not to cross over the requested temperature range.
    """
    if expression_column not in frame.columns:
        raise KeyError(f"Missing phase-expression column: {expression_column}")
    lower, upper = sorted(map(float, ratio_bounds))
    if not (np.isfinite(lower) and np.isfinite(upper) and lower > 0.0):
        raise ValueError("ratio_bounds must contain finite positive values")
    active_locals = phase_symbol_locals(locals_dict)
    ratio = sp.Symbol(ratio_symbol, positive=True)
    temperature = sp.Symbol(temperature_symbol, real=True)
    log_ratio = sp.Symbol("__log_phase_ratio", real=True)

    candidates = frame.copy()
    candidates.insert(0, "phase_source_index", list(frame.index))
    clean = {column: np.nan for column in candidates.columns}
    clean["phase_source_index"] = "__clean_reference__"
    clean[name_column] = str(clean_reference_label)
    clean[expression_column] = sp.Integer(0)
    candidates = pd.concat([pd.DataFrame([clean]), candidates], ignore_index=True)

    expressions: list[sp.Basic] = []
    models: list[dict[str, object]] = []
    fixed_temperature = float(ordering_temperature_k)
    for position, row in candidates.iterrows():
        expression = to_sympy_expression(
            row.get(expression_column), locals_dict=active_locals
        )
        for symbol in tuple(expression.free_symbols):
            if str(symbol) == ratio_symbol:
                expression = expression.subs(symbol, ratio)
            elif str(symbol) == temperature_symbol:
                expression = expression.subs(symbol, temperature)
        expressions.append(sp.simplify(expression))
        fixed = sp.expand(
            expression.subs(temperature, fixed_temperature).subs(
                ratio, sp.exp(log_ratio)
            )
        )
        slope = sp.simplify(sp.diff(fixed, log_ratio))
        if log_ratio in slope.free_symbols:
            raise ValueError(
                f"Phase row {row.get(name_column, position)!r} is not linear in log pressure ratio"
            )
        intercept = sp.simplify(fixed.subs(log_ratio, 0))
        unresolved = (slope.free_symbols | intercept.free_symbols) - {log_ratio}
        if unresolved:
            raise ValueError(
                f"Phase row {row.get(name_column, position)!r} has unresolved symbols: "
                f"{sorted(map(str, unresolved))}"
            )
        models.append(
            {
                "position": int(position),
                "name": str(row.get(name_column, position)),
                "slope": float(slope),
                "intercept": float(intercept),
            }
        )
    candidates[expression_column] = expressions

    fixed_candidates = candidates.copy()
    fixed_candidates[expression_column] = [
        expression.subs(temperature, fixed_temperature) for expression in expressions
    ]
    intervals = stable_log_linear_envelope_intervals(
        fixed_candidates,
        expression_column=expression_column,
        variable_low=lower,
        variable_high=upper,
        variable_symbol=ratio_symbol,
        name_column=name_column,
        require_all_rows=False,
    )
    ordered_positions = intervals["row_index"].astype(int).drop_duplicates().tolist()
    model_by_position = {int(model["position"]): model for model in models}
    ordered = [model_by_position[position] for position in ordered_positions]
    boundary_ln_values: list[float] = []
    for left, right in zip(ordered[:-1], ordered[1:], strict=True):
        slope_delta = float(left["slope"]) - float(right["slope"])
        boundary_ln_values.append(
            (float(right["intercept"]) - float(left["intercept"])) / slope_delta
        )

    boundary_rows: list[dict[str, object]] = []
    for boundary_order, (left, right, crossing) in enumerate(
        zip(ordered[:-1], ordered[1:], boundary_ln_values, strict=True), start=1
    ):
        left_expression = expressions[int(left["position"])]
        right_expression = expressions[int(right["position"])]
        delta = sp.expand(
            (left_expression - right_expression).subs(ratio, sp.exp(log_ratio))
        )
        coefficient = sp.simplify(sp.diff(delta, log_ratio))
        if log_ratio in coefficient.free_symbols:
            raise ValueError("Adjacent phase difference is not linear in log pressure ratio")
        constant = sp.simplify(delta.subs(log_ratio, 0))
        log_boundary = sp.simplify(-constant / coefficient)
        boundary_rows.append(
            {
                "boundary_order": boundary_order,
                "left_position": int(left["position"]),
                "right_position": int(right["position"]),
                "left_name": left["name"],
                "right_name": right["name"],
                "crossing_log_ratio_at_ordering_temperature": crossing,
                "crossing_ratio_at_ordering_temperature": (
                    math.exp(crossing)
                    if abs(crossing) <= MAX_FLOAT_LOG
                    else math.inf
                    if crossing > 0
                    else 0.0
                ),
                "log_ratio_expression": log_boundary,
                "ratio_expression": sp.exp(log_boundary),
            }
        )
    boundaries = pd.DataFrame(boundary_rows)
    phase_order = candidates.iloc[
        [int(model["position"]) for model in ordered]
    ].copy()
    phase_order.insert(0, "phase_order", range(len(phase_order)))
    return OrderedPhaseBoundaryResult(
        candidates=candidates,
        phase_order=phase_order.reset_index(drop=True),
        boundaries=boundaries,
        expression_column=expression_column,
        ratio_symbol=ratio_symbol,
        temperature_symbol=temperature_symbol,
        ordering_temperature_k=fixed_temperature,
        ratio_bounds=(lower, upper),
    )


def shared_phase_boundary_log10_bounds(
    frames: Sequence[pd.DataFrame],
    *,
    expression_column: str = "phase_expression",
    temperature_bounds_k: tuple[float, float] = (400.0, 800.0),
    temperature_points: int = 161,
    margin_decades: float = 1.0,
    maximum_abs_log10: float = 20.0,
) -> tuple[float, float]:
    """Return shared integer log bounds around all stable phase transitions.

    The returned lower bound is at least ``margin_decades`` below the first
    transition and the upper bound is at least that far above the last one.
    Empty frames, diagrams without a phase transition, and transitions outside
    ``±maximum_abs_log10`` are ignored.  The final limits are clipped to that
    same practical plotting window so a remote terminal transition cannot
    compress all experimentally useful phase regions.
    """

    temperatures = np.linspace(
        float(temperature_bounds_k[0]),
        float(temperature_bounds_k[1]),
        int(temperature_points),
    )
    temperature = sp.Symbol("T", real=True)
    log_values: list[float] = []
    for frame in frames:
        if frame.empty:
            continue
        result = build_ordered_phase_boundaries(
            frame,
            expression_column=expression_column,
            ratio_bounds=(1e-40, 1e40),
        )
        for expression in result.boundaries.get("ratio_expression", []):
            active = to_sympy_expression(expression)
            for symbol in tuple(active.free_symbols):
                if str(symbol) == result.temperature_symbol:
                    active = active.subs(symbol, temperature)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                values = np.asarray(
                    sp.lambdify(temperature, active, modules=["numpy"])(temperatures),
                    dtype=float,
                )
            if values.ndim == 0:
                values = np.full(temperatures.shape, float(values))
            valid = values[np.isfinite(values) & (values > 0.0)]
            if valid.size:
                log_values.extend(np.log10(valid).tolist())
    if not log_values:
        raise ValueError("No finite phase changes are available for shared log bounds")
    margin = float(margin_decades)
    if not np.isfinite(margin) or margin < 0.0:
        raise ValueError("margin_decades must be finite and non-negative")
    maximum = float(maximum_abs_log10)
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise ValueError("maximum_abs_log10 must be finite and positive")
    bounded = [value for value in log_values if -maximum <= value <= maximum]
    if not bounded:
        raise ValueError(
            "No finite phase changes are available inside the configured log window"
        )
    return (
        max(-maximum, float(math.floor(min(bounded) - margin))),
        min(maximum, float(math.ceil(max(bounded) + margin))),
    )


def _place_temperature_phase_legend(
    figure: object,
    axes: object,
    *,
    handles: Sequence[object],
    legend_ncol: int,
    legend_fontsize: float,
) -> None:
    """Reserve a full-width legend band above a square temperature plot."""

    columns = max(1, int(legend_ncol))
    rows = max(1, math.ceil(len(handles) / columns))
    width = float(figure.get_size_inches()[0])
    plot_size = max(3.2, min(5.2, width - 2.0))
    legend_height = 0.35 + rows * 0.42 * max(1.0, float(legend_fontsize) / 9.0)
    bottom_space = 1.15
    gap = 0.25
    height = max(
        float(figure.get_size_inches()[1]),
        bottom_space + plot_size + gap + legend_height + 0.2,
    )
    figure.set_size_inches(width, height, forward=True)
    axes_top = (bottom_space + plot_size) / height
    figure.subplots_adjust(
        left=0.17,
        right=0.97,
        bottom=bottom_space / height,
        top=axes_top,
    )
    axes.legend(
        handles=list(handles),
        loc="lower left",
        bbox_to_anchor=(0.19, axes_top + 0.02, 0.78, 0.0),
        bbox_transform=figure.transFigure,
        mode="expand",
        borderaxespad=0.0,
        ncol=columns,
        fontsize=legend_fontsize,
        frameon=True,
    )


def plot_ordered_phase_boundaries(
    result: OrderedPhaseBoundaryResult,
    *,
    temperature_values: Sequence[float] | np.ndarray,
    ax: object | None = None,
    title: str | None = None,
    name_column: str = "Name",
    plot_label_fontsize: float = 9.0,
    legend_fontsize: float = 9.0,
    legend_ncol: int = 1,
    tick_fontsize: float = 9.0,
    axis_label_fontsize: float = 11.0,
    displayed_ratio: str = "h2_over_h2o",
    colors: Sequence[str] | None = None,
    color_column: str = "alloy_percent",
    color_min: float | None = None,
    color_max: float | None = None,
) -> tuple[object, object]:
    """Plot filled regions separated only by the ordered adjacent boundaries."""
    from matplotlib import pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Patch

    temperatures = np.asarray(temperature_values, dtype=float)
    if temperatures.ndim != 1 or len(temperatures) < 2:
        raise ValueError("temperature_values must contain at least two values")
    if ax is None:
        figure, axes = plt.subplots(figsize=(6.4, 4.8))
    else:
        axes = ax
        figure = axes.figure
    temperature = sp.Symbol(result.temperature_symbol, real=True)
    lower, upper = result.ratio_bounds
    curves: list[np.ndarray] = []
    for expression in result.boundaries.get("ratio_expression", []):
        active = to_sympy_expression(expression)
        for symbol in tuple(active.free_symbols):
            if str(symbol) == result.temperature_symbol:
                active = active.subs(symbol, temperature)
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.asarray(
                sp.lambdify(temperature, active, modules=["numpy"])(temperatures),
                dtype=float,
            )
        if values.ndim == 0:
            values = np.full(temperatures.shape, float(values))
        curves.append(np.clip(values, lower, upper))
    if curves:
        matrix = np.vstack(curves)
        if np.any(np.diff(matrix, axis=0) < -1e-10):
            raise ValueError("Adjacent phase boundaries cross within the plotted temperature range")
    names = result.phase_order[name_column].astype(str).tolist()
    if displayed_ratio == "h2o_over_h2":
        curves = [1.0 / curve for curve in reversed(curves)]
        names = list(reversed(names))
        lower, upper = 1.0 / upper, 1.0 / lower
        ratio_label = r"$p(H_2O)/p(H_2)$"
    elif displayed_ratio == "h2_over_h2o":
        ratio_label = r"$p(H_2)/p(H_2O)$"
    else:
        raise ValueError(
            "displayed_ratio must be 'h2_over_h2o' or 'h2o_over_h2'"
        )
    if colors:
        if len(colors) != 3:
            raise ValueError("Exactly three phase-diagram colors are required")
        cmap = LinearSegmentedColormap.from_list("OnePieceElementColors", list(colors))
        if color_column in result.phase_order:
            values = pd.to_numeric(result.phase_order[color_column], errors="coerce").to_numpy(dtype=float)
        else:
            values = np.full(len(names), np.nan, dtype=float)
        if displayed_ratio == "h2o_over_h2":
            values = values[::-1]
        finite = values[np.isfinite(values)]
        lower_color = float(color_min) if color_min is not None else (
            0.0 if color_column == "alloy_percent" else float(finite.min()) if finite.size else 0.0
        )
        upper_color = float(color_max) if color_max is not None else (
            100.0 if color_column == "alloy_percent" else float(finite.max()) if finite.size else 1.0
        )
        if lower_color > upper_color:
            raise ValueError("Phase color minimum must not exceed its maximum")
        if np.isclose(lower_color, upper_color):
            upper_color = lower_color + 1.0
        normalization = Normalize(vmin=lower_color, vmax=upper_color, clip=True)
        palette = [cmap(normalization(lower_color if not np.isfinite(value) else value)) for value in values]
    else:
        palette = list(plt.get_cmap("tab20").colors)
    bounds = [np.full_like(temperatures, lower), *curves, np.full_like(temperatures, upper)]
    for index, name in enumerate(names):
        axes.fill_between(
            temperatures,
            bounds[index],
            bounds[index + 1],
            color=palette[index % len(palette)],
            label=name,
        )
    for curve in curves:
        axes.plot(temperatures, curve, color="black", linewidth=1.0)
    axes.set_yscale("log")
    axes.set_ylim(lower, upper)
    axes.set_xlabel("Temperature (K)", fontsize=axis_label_fontsize)
    axes.set_ylabel(ratio_label, fontsize=axis_label_fontsize)
    axes.tick_params(axis="both", labelsize=tick_fontsize)
    _place_temperature_phase_legend(
        figure,
        axes,
        handles=[
            Patch(facecolor=palette[index % len(palette)], label=name)
            for index, name in enumerate(names)
        ],
        legend_ncol=legend_ncol,
        legend_fontsize=legend_fontsize,
    )
    return figure, axes


def build_h2_h2o_temperature_phase_diagram(
    frame: pd.DataFrame,
    *,
    expression_column: str,
    pressure_coefficient_column: str | None = None,
    source_ratio_symbol: str = "x",
    ratio_symbol: str = "p_H2_over_p_H2O",
    ratio_values: Sequence[float] | np.ndarray | None = None,
    ratio_log10_bounds: tuple[float, float] = (-8.0, 8.0),
    ratio_points: int = 241,
    temperature_values: Sequence[float] | np.ndarray | None = None,
    temperature_bounds_k: tuple[float, float] = (400.0, 800.0),
    temperature_points: int = 161,
    temperature_symbol: str = "T",
    boltzmann_constant_ev_per_k: float = 8.617333262145e-5,
    output_expression_column: str = "h2_h2o_phase_expression",
    name_column: str = "Name",
    variables: Mapping[str, object] | None = None,
    locals_dict: Mapping[str, object] | None = None,
) -> H2H2OTemperaturePhaseDiagramResult:
    """Build a filled phase field for ``p(H2)/p(H2O)`` versus temperature.

    The function supports two explicit input conventions:

    * Existing OnePiece phase expressions may contain ``source_ratio_symbol``
      with the historical meaning ``p(H2O)/p(H2)``. It is replaced by the
      reciprocal of the displayed ``p(H2)/p(H2O)`` ratio.
    * Standard-pressure free energies may instead provide
      ``pressure_coefficient_column``. Each row is then corrected by
      ``coefficient * kB * T * log(p(H2)/p(H2O))``. For oxygen-free phases
      referenced to ZnO and Ga2O3, the per-modifier coefficients are ``-1``
      and ``-1.5``, respectively.

    A new long-form region table is returned; the calculation DataFrame is not
    modified. Stable phases are selected by the minimum free energy at every
    grid point.
    """
    if expression_column not in frame.columns:
        raise KeyError(f"Missing phase expression column: {expression_column}")
    if pressure_coefficient_column is not None and pressure_coefficient_column not in frame.columns:
        raise KeyError(f"Missing pressure coefficient column: {pressure_coefficient_column}")
    if frame.empty:
        raise ValueError("At least one phase candidate is required")
    if int(ratio_points) < 2 or int(temperature_points) < 2:
        raise ValueError("ratio_points and temperature_points must both be at least 2")

    if ratio_values is None:
        ratio_low, ratio_high = sorted(map(float, ratio_log10_bounds))
        ratios = np.logspace(ratio_low, ratio_high, int(ratio_points))
    else:
        ratios = np.asarray(ratio_values, dtype=float)
    if temperature_values is None:
        temperature_low, temperature_high = sorted(map(float, temperature_bounds_k))
        temperatures = np.linspace(temperature_low, temperature_high, int(temperature_points))
    else:
        temperatures = np.asarray(temperature_values, dtype=float)
    if ratios.ndim != 1 or len(ratios) < 2 or not np.all(np.isfinite(ratios)) or np.any(ratios <= 0):
        raise ValueError("ratio_values must contain at least two finite positive values")
    if temperatures.ndim != 1 or len(temperatures) < 2 or not np.all(np.isfinite(temperatures)):
        raise ValueError("temperature_values must contain at least two finite values")

    active_locals = phase_symbol_locals(locals_dict)
    source_ratio = active_locals.get(source_ratio_symbol, sp.Symbol(source_ratio_symbol, positive=True))
    displayed_ratio = sp.Symbol(ratio_symbol, positive=True)
    temperature = active_locals.get(temperature_symbol, sp.Symbol(temperature_symbol, real=True))
    candidates = frame.copy()
    expressions: list[sp.Basic] = []
    found_source_ratio = False
    for row_index, row in candidates.iterrows():
        expression = to_sympy_expression(row.get(expression_column), locals_dict=active_locals)
        if expression is sp.nan:
            raise ValueError(f"Phase candidate {row_index!r} has no finite symbolic expression")
        # HDF/JSON round-trips can preserve or recreate symbols with different
        # assumption sets. Canonicalize scientific variables by their declared
        # names before comparing or substituting them.
        for symbol in tuple(expression.free_symbols):
            if str(symbol) == source_ratio_symbol:
                expression = expression.subs(symbol, source_ratio)
            elif str(symbol) == temperature_symbol:
                expression = expression.subs(symbol, temperature)
        if source_ratio in expression.free_symbols:
            if pressure_coefficient_column is not None:
                raise ValueError(
                    "Do not provide pressure_coefficient_column when expressions already contain "
                    f"the {source_ratio_symbol!r} pressure-ratio symbol"
                )
            found_source_ratio = True
            expression = expression.subs(source_ratio, 1 / displayed_ratio)
        elif pressure_coefficient_column is not None:
            coefficient = pd.to_numeric(
                pd.Series([row.get(pressure_coefficient_column)]), errors="coerce"
            ).iloc[0]
            if pd.isna(coefficient):
                raise ValueError(
                    f"Phase candidate {row_index!r} has no numeric pressure coefficient in "
                    f"{pressure_coefficient_column!r}"
                )
            expression += (
                float(coefficient)
                * float(boltzmann_constant_ev_per_k)
                * temperature
                * sp.log(displayed_ratio)
            )
        expressions.append(sp.simplify(expression))
    if pressure_coefficient_column is None and not found_source_ratio:
        raise ValueError(
            f"No expression contains {source_ratio_symbol!r}; provide pressure_coefficient_column "
            "for standard-pressure free energies"
        )
    candidates[output_expression_column] = expressions

    field = build_phase_field_grid(
        candidates,
        expression_column=output_expression_column,
        x_symbol=ratio_symbol,
        x_values=ratios,
        t_symbol=temperature_symbol,
        t_values=temperatures,
        variables=variables,
        locals_dict={**active_locals, ratio_symbol: displayed_ratio},
    )
    summary = summarize_phase_field_stability(
        candidates,
        stable_index=field.stable_index,
        stable_energy=field.stable_energy,
        x_values=ratios,
        t_values=temperatures,
        x_label="p_H2_over_p_H2O",
        t_label="temperature_K",
        name_column=name_column,
    )
    tt, rr = np.meshgrid(temperatures, ratios, indexing="ij")
    flat_phase_ids = field.stable_index.ravel()
    candidate_indices = np.asarray(candidates.index, dtype=object)
    names = candidates.get(name_column, pd.Series(candidates.index, index=candidates.index)).astype(str).to_numpy()
    region_table = pd.DataFrame(
        {
            "temperature_K": tt.ravel(),
            "p_H2_over_p_H2O": rr.ravel(),
            "log10_p_H2_over_p_H2O": np.log10(rr.ravel()),
            "stable_phase_id": flat_phase_ids,
            "stable_row_index": candidate_indices[flat_phase_ids],
            "stable_phase": names[flat_phase_ids],
            "stable_free_energy_eV": field.stable_energy.ravel(),
        }
    )
    return H2H2OTemperaturePhaseDiagramResult(
        candidates=candidates,
        region_table=region_table,
        stable_summary=summary,
        ratio_values=ratios,
        temperature_values=temperatures,
        field=field,
        expression_column=output_expression_column,
    )


def prepare_surface_h2_h2o_phase_candidates(
    frame: pd.DataFrame,
    *,
    expression_per_modifier_column: str,
    modifier_count_column: str,
    oxygen_per_modifier: float,
    area_column: str = "surface_area_A2",
    structure_column: str = "struc",
    name_column: str = "Name",
    clean_reference_label: str = "clean reference",
    output_expression_column: str = "phase_expression_eV_per_A2",
    output_pressure_coefficient_column: str = "pressure_coefficient_per_A2",
) -> pd.DataFrame:
    """Prepare surface-alloy rows for an oxide-buffered H2/H2O phase plot.

    The input expression is an alloying free energy per modifier relative to the
    corresponding clean slab. It is converted to energy per surface area and a
    clean zero-energy reference row is prepended. No input DataFrame is modified.
    """
    required = {expression_per_modifier_column, modifier_count_column}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"Missing surface phase candidate columns: {missing}")
    if frame.empty:
        raise ValueError("At least one surface-alloy candidate is required")

    prepared = frame.copy()
    counts = pd.to_numeric(prepared[modifier_count_column], errors="coerce")
    if counts.isna().any():
        raise ValueError(
            f"Column {modifier_count_column!r} contains non-numeric modifier counts"
        )
    if area_column in prepared.columns:
        areas = pd.to_numeric(prepared[area_column], errors="coerce")
    else:
        areas = pd.Series(np.nan, index=prepared.index, dtype=float)
    if structure_column in prepared.columns:
        missing_area = areas.isna() | (areas <= 0)
        areas.loc[missing_area] = prepared.loc[missing_area, structure_column].map(
            lambda atoms: float(
                np.linalg.norm(
                    np.cross(atoms.cell.array[0], atoms.cell.array[1])
                )
            )
            if hasattr(atoms, "cell")
            else np.nan
        )
    if areas.isna().any() or (areas <= 0).any():
        bad = prepared.index[areas.isna() | (areas <= 0)].tolist()
        raise ValueError(f"Missing positive surface area for candidate rows: {bad}")

    prepared[area_column] = areas.astype(float)
    prepared[output_expression_column] = [
        sp.simplify(to_sympy_expression(expression) * float(count) / float(area))
        for expression, count, area in zip(
            prepared[expression_per_modifier_column], counts, areas, strict=True
        )
    ]
    prepared[output_pressure_coefficient_column] = (
        -float(oxygen_per_modifier) * counts / areas
    )
    clean = {column: np.nan for column in prepared.columns}
    clean[name_column] = str(clean_reference_label)
    clean[modifier_count_column] = 0.0
    clean[area_column] = np.nan
    clean[output_expression_column] = sp.Integer(0)
    clean[output_pressure_coefficient_column] = 0.0
    return pd.concat([pd.DataFrame([clean]), prepared], ignore_index=True)


def plot_h2_h2o_temperature_phase_diagram(
    result: H2H2OTemperaturePhaseDiagramResult,
    *,
    ax: object | None = None,
    title: str | None = None,
    colors: Sequence[str] | None = None,
    color_column: str = "alloy_percent",
    color_min: float | None = None,
    color_max: float | None = None,
    legend_ncol: int = 1,
    legend_fontsize: float = 9.0,
) -> tuple[object, object]:
    """Render filled stable-phase areas from a pressure-temperature result."""
    from matplotlib import pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
    from matplotlib.patches import Patch

    if ax is None:
        figure, axes = plt.subplots(figsize=(6.4, 4.8))
    else:
        axes = ax
        figure = axes.figure
    phase_ids = sorted(np.unique(result.field.stable_index).astype(int).tolist())
    if colors and len(colors) == 3:
        gradient = LinearSegmentedColormap.from_list("OnePieceElementColors", list(colors))
        if color_column in result.candidates:
            values = pd.to_numeric(result.candidates[color_column], errors="coerce").to_numpy(dtype=float)
        else:
            values = np.full(len(result.candidates), np.nan, dtype=float)
        finite = values[np.isfinite(values)]
        lower_color = float(color_min) if color_min is not None else (
            0.0 if color_column == "alloy_percent" else float(finite.min()) if finite.size else 0.0
        )
        upper_color = float(color_max) if color_max is not None else (
            100.0 if color_column == "alloy_percent" else float(finite.max()) if finite.size else 1.0
        )
        if lower_color > upper_color:
            raise ValueError("Phase color minimum must not exceed its maximum")
        if np.isclose(lower_color, upper_color):
            upper_color = lower_color + 1.0
        normalization = Normalize(vmin=lower_color, vmax=upper_color, clip=True)
        palette = [gradient(normalization(lower_color if not np.isfinite(value) else value)) for value in values]
    else:
        palette = list(colors or plt.get_cmap("tab20").colors)
    if len(palette) < len(result.candidates):
        repeats = math.ceil(len(result.candidates) / len(palette))
        palette = (palette * repeats)[: len(result.candidates)]
    cmap = ListedColormap(palette[: len(result.candidates)])
    temperatures, ratios = np.meshgrid(
        result.temperature_values,
        result.ratio_values,
        indexing="ij",
    )
    axes.pcolormesh(
        temperatures,
        ratios,
        result.field.stable_index,
        cmap=cmap,
        shading="nearest",
        vmin=-0.5,
        vmax=len(result.candidates) - 0.5,
    )
    axes.set_yscale("log")
    axes.set_xlabel("Temperature (K)")
    axes.set_ylabel(r"$p(H_2)/p(H_2O)$")
    labels = result.candidates.get(
        "Name", pd.Series(result.candidates.index, index=result.candidates.index)
    ).astype(str).to_numpy()
    _place_temperature_phase_legend(
        figure,
        axes,
        handles=[
            Patch(facecolor=palette[phase_id], label=labels[phase_id])
            for phase_id in phase_ids
        ],
        legend_ncol=legend_ncol,
        legend_fontsize=legend_fontsize,
    )
    return figure, axes


def chapter3_surface_phase_candidate_audit(
    frame: pd.DataFrame,
    *,
    host: str,
    modifier: str,
    hkl: str,
    expression_column: str = "surface_alloying_free_energy_symbolic_eV_per_modifier",
    name_column: str = "Name",
    structure_column: str = "struc",
    max_coverage_fraction: float = 1.0,
    selection_temperature_k: float = 550.15,
) -> pd.DataFrame:
    """Audit reusable Chapter 3 surface-phase candidate filters.

    The audit deliberately contains no calculation-specific name list. It
    removes incomplete rows, backup or bulk-like configurations, compositions
    outside the requested binary system, coverages above one monolayer, and
    invalid 211 step-edge geometries. Repeated geometries at one coverage are
    reduced to the lowest standard-pressure free energy per surface area.
    """
    required = {name_column, "Path", modifier, expression_column}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"Missing Chapter 3 phase-candidate columns: {missing}")
    audit = pd.DataFrame(index=frame.index)
    audit["row_index"] = frame.index
    audit["Name"] = frame[name_column].fillna("").astype(str)
    audit["Path"] = frame["Path"].fillna("").astype(str)
    audit["system"] = f"{host}{modifier}"
    audit["hkl"] = str(hkl)
    audit["coverage_fraction"] = np.nan
    audit["selection_free_energy_eV_per_A2"] = np.nan
    reasons: dict[object, list[str]] = {index: [] for index in frame.index}
    has_preferred_211_hk = bool(
        str(hkl) == "211"
        and frame["Path"].fillna("").astype(str).str.contains("/slabs/211_hk/", regex=False).any()
    )

    allowed = {str(host), str(modifier)}
    element_columns = set(atomic_numbers) & set(map(str, frame.columns))
    for index, row in frame.iterrows():
        name = str(row.get(name_column, ""))
        expression = to_sympy_expression(row.get(expression_column))
        atoms = row.get(structure_column)
        modifier_count = _finite_row_float(row, str(modifier))
        context = _surface_alloy_path_context(str(row.get("Path", "")))
        if expression is sp.nan:
            reasons[index].append("missing_alloying_free_energy")
        if not isinstance(atoms, Atoms):
            reasons[index].append("missing_structure")
        if re.search(r"(?:^|[-_/])backup(?:[-_/]|$)", name, flags=re.IGNORECASE):
            reasons[index].append("backup_configuration")
        if re.search(r"(?:^|[-_/])bulk(?:[-_/]|$)", name, flags=re.IGNORECASE):
            reasons[index].append("bulk_like_configuration")
        if re.search(r"(?:^|[-_/])new(?:[-_/]|$)", name, flags=re.IGNORECASE):
            reasons[index].append("new_variant_configuration")
        if (
            has_preferred_211_hk
            and str(host) == "Cu"
            and "/slabs/211/" in str(row.get("Path", ""))
        ):
            reasons[index].append("superseded_plain_211")
        for element in sorted(element_columns - allowed):
            value = _finite_row_float(row, element)
            if np.isfinite(value) and value > 1e-8:
                reasons[index].append("extra_element_count")
                break
        if context is None or str(context.get("host", "")) != str(host) or str(context.get("hkl", "")) != str(hkl):
            reasons[index].append("outside_surface_family")
            continue
        if (
            str(context.get("surface_kind", "")) == "clean"
            and np.isfinite(modifier_count)
            and modifier_count > 0
        ):
            reasons[index].append("modifier_adsorbate_on_clean_surface")
        capacity = _surface_modifier_capacity_from_size(context.get("size", ""), hkl=str(hkl))
        if not np.isfinite(modifier_count) or modifier_count <= 0:
            reasons[index].append("missing_modifier_count")
        elif not np.isfinite(capacity) or capacity <= 0:
            reasons[index].append("missing_surface_capacity")
        else:
            coverage = float(modifier_count / capacity)
            audit.at[index, "coverage_fraction"] = coverage
            if coverage > float(max_coverage_fraction) + 1e-9:
                reasons[index].append("coverage_above_one_monolayer")
        if str(hkl) == "211" and isinstance(atoms, Atoms):
            geometry = _surface_211_geometry(row, modifier=str(modifier), structure_columns=(structure_column,))
            if geometry["step_edge_geometry_status"] != "valid":
                reasons[index].append(f"211_top_row_{geometry['step_edge_geometry_status']}")
        if isinstance(atoms, Atoms) and expression is not sp.nan and np.isfinite(modifier_count):
            area = float(np.linalg.norm(np.cross(atoms.cell.array[0], atoms.cell.array[1])))
            if np.isfinite(area) and area > 0:
                try:
                    value = float(expression.subs(sp.Symbol("T", real=True), float(selection_temperature_k)))
                except (TypeError, ValueError):
                    value = float("nan")
                if np.isfinite(value):
                    audit.at[index, "selection_free_energy_eV_per_A2"] = value * modifier_count / area

    initially_kept = [index for index in frame.index if not reasons[index]]
    if initially_kept:
        eligible = audit.loc[initially_kept].copy()
        eligible["__coverage_key"] = eligible["coverage_fraction"].round(8)
        eligible["__score"] = pd.to_numeric(
            eligible["selection_free_energy_eV_per_A2"], errors="coerce"
        ).fillna(np.inf)
        selected = set(
            eligible.sort_values(["__coverage_key", "__score", "Name"])
            .groupby("__coverage_key", dropna=False, sort=False)
            .head(1)
            .index
        )
        for index in initially_kept:
            if index not in selected:
                reasons[index].append("higher_energy_duplicate_coverage")
    audit["drop_reasons"] = [";".join(reasons[index]) for index in frame.index]
    audit["status"] = np.where(audit["drop_reasons"].eq(""), "kept", "dropped")
    return audit.reset_index(drop=True)


def filter_chapter3_surface_phase_candidates(
    frame: pd.DataFrame,
    **parameters: object,
) -> pd.DataFrame:
    """Apply reason-based Chapter 3 filters and retain the input schema."""
    audit = chapter3_surface_phase_candidate_audit(frame, **parameters)
    kept_indices = audit.loc[audit["status"].eq("kept"), "row_index"].tolist()
    result = frame.loc[kept_indices].copy()
    modifier = str(parameters["modifier"])
    hkl = str(parameters["hkl"])
    for index in result.index:
        context = _surface_alloy_path_context(str(result.at[index, "Path"])) or {}
        capacity = _surface_modifier_capacity_from_size(context.get("size", ""), hkl=hkl)
        count = _finite_row_float(result.loc[index], modifier)
        if np.isfinite(capacity) and capacity > 0 and np.isfinite(count):
            result.at[index, "alloy_percent"] = 100.0 * count / capacity
    result.attrs["phase_candidate_audit"] = audit
    return result


def build_surface_phase_diagram(
    frame: pd.DataFrame,
    *,
    correction_map: Mapping[str, tuple[str, object]] | None = None,
    energy_column: str = "form_G",
    normalized_energy_column: str | None = "form_G_per_Area",
    area_column: str = "Area",
    expression_column: str = "phase_expression",
    x_symbol: str = "x",
    x_values: Sequence[float] | np.ndarray | None = None,
    t_symbol: str = "T",
    t_values: Sequence[float] | np.ndarray | None = None,
    variables: Mapping[str, object] | None = None,
    locals_dict: Mapping[str, object] | None = None,
    name_column: str = "Name",
) -> NamedPhaseFieldResult:
    if x_values is None:
        x_values = np.logspace(-10, 10, 1000)
    if t_values is None:
        t_values = np.array([default_phase_variables()["T"]], dtype=float)

    corrected = build_corrected_phase_expressions(
        frame,
        energy_column=energy_column,
        normalized_energy_column=normalized_energy_column,
        area_column=area_column,
        correction_map=correction_map,
        output_column=expression_column,
        locals_dict=locals_dict,
    )
    field = build_phase_field_grid(
        corrected,
        expression_column=expression_column,
        x_symbol=x_symbol,
        x_values=x_values,
        t_symbol=t_symbol,
        t_values=t_values,
        variables=variables,
        locals_dict=locals_dict,
    )
    summary = summarize_phase_field_stability(
        corrected,
        stable_index=field.stable_index,
        stable_energy=field.stable_energy,
        x_values=x_values,
        t_values=t_values,
        x_label=x_symbol,
        t_label=t_symbol,
        name_column=name_column,
    )
    return NamedPhaseFieldResult(
        frame=corrected,
        expression_column=expression_column,
        x_symbol=x_symbol,
        x_values=np.asarray(x_values, dtype=float),
        t_symbol=t_symbol,
        t_values=np.asarray(t_values, dtype=float),
        field=field,
        stable_summary=summary,
    )


def build_grouped_surface_phase_diagrams(
    frame: pd.DataFrame,
    *,
    group_column: str,
    correction_map: Mapping[str, tuple[str, object]] | None = None,
    energy_column: str = "form_G",
    normalized_energy_column: str | None = "form_G_per_Area",
    area_column: str = "Area",
    expression_column: str = "phase_expression",
    x_symbol: str = "x",
    x_values: Sequence[float] | np.ndarray | None = None,
    t_symbol: str = "T",
    t_values: Sequence[float] | np.ndarray | None = None,
    variables: Mapping[str, object] | None = None,
    locals_dict: Mapping[str, object] | None = None,
    name_column: str = "Name",
) -> GroupedPhaseDiagramResult:
    groups: dict[str, NamedPhaseFieldResult] = {}
    annotated = annotate_phase_diagram_sections(frame, source_column=group_column)
    metadata = _phase_diagram_section_metadata(annotated)
    for label, subset in annotated.groupby("phase_diagram_section", dropna=False, sort=False):
        section = phase_diagram_section(label)
        subset = subset.drop(columns=["phase_diagram_section"])
        result = build_surface_phase_diagram(
            subset.copy(),
            correction_map=correction_map,
            energy_column=energy_column,
            normalized_energy_column=normalized_energy_column,
            area_column=area_column,
            expression_column=expression_column,
            x_symbol=x_symbol,
            x_values=x_values,
            t_symbol=t_symbol,
            t_values=t_values,
            variables=variables,
            locals_dict=locals_dict,
            name_column=name_column,
        )
        stable_summary = result.stable_summary.copy()
        stable_summary["group"] = label
        stable_summary["phase_diagram_family"] = section.family
        stable_summary["phase_diagram_label"] = section.label
        stable_summary["miller_index"] = section.miller_index
        groups[label] = NamedPhaseFieldResult(
            frame=result.frame,
            expression_column=result.expression_column,
            x_symbol=result.x_symbol,
            x_values=result.x_values,
            t_symbol=result.t_symbol,
            t_values=result.t_values,
            field=result.field,
            stable_summary=stable_summary,
        )
    return GroupedPhaseDiagramResult(groups=groups, section_metadata=metadata)
