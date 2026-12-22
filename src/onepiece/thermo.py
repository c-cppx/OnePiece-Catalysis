from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp
from ase.data import chemical_symbols

from onepiece.adsorption.formulas import (
    atom_counts,
    formula_counts,
    primary_structure,
)

FREE_ENERGY_EXPRESSION_COLUMN = "free_energy_expression"
FREE_ENERGY_MISSING_TERMS_COLUMN = "free_energy_missing_terms"
FREE_ENERGY_SOURCE_COLUMN = "free_energy_source_column"
TEMPERATURE_SYMBOL = "T"
CHEMICAL_POTENTIAL_PREFIX = "mu_"
GAS_GIBBS_EXPRESSION_COLUMN = "G_gas_T"
ADSORBATE_GIBBS_EXPRESSION_COLUMN = "G_adsorbate_T"
GAS_GIBBS_MISSING_COLUMN = "G_gas_missing_terms"
ADSORBATE_GIBBS_MISSING_COLUMN = "G_adsorbate_missing_terms"

_ELEMENT_TOKEN_RE = re.compile(r"^[A-Za-z]{1,2}$")
_ELEMENT_COUNT_COLUMN_RE = re.compile(r"^n_([A-Za-z]{1,2})$")
_ELEMENT_SYMBOLS = frozenset(symbol for symbol in chemical_symbols if symbol)


def is_gas_phase_row(row: pd.Series) -> bool:
    """Heuristically identify gas-phase reference rows."""
    record_class = str(row.get("record_class", "")).strip().lower()
    if record_class in {"gas", "gas_reference", "gas-phase", "gas_phase"}:
        return True
    for column in ("Name", "Path", "path"):
        text = str(row.get(column, "")).lower()
        if "gasphases" in text or "/gas/" in text or "-gas-" in text:
            return True
    return False


def filter_gas_phases(frame: pd.DataFrame) -> pd.DataFrame:
    """Return only rows identified as gas-phase calculations.

    The operation changes no columns and preserves the source index.  It uses
    the same gas-phase classification as the thermochemistry backend.
    """
    return frame.loc[frame.apply(is_gas_phase_row, axis=1)].copy()


def add_adsorption_free_energy(
    frame: pd.DataFrame,
    *,
    energy_column: str = "E",
    entropy_column: str = "S_vib",
    output_column: str = "Free_G",
    overwrite: bool = False,
    missing_entropy_policy: str = "nan",
) -> pd.DataFrame:
    """Add symbolic adsorbate ``Free_G = E - T*S_vib``.

    Only ``output_column`` is added.  Missing or non-numeric input values
    produce ``NaN``; no missing entropy is silently treated as zero.
    """
    return _add_e_minus_ts(
        frame,
        energy_column=energy_column,
        entropy_columns=(entropy_column,),
        output_column=output_column,
        overwrite=overwrite,
        missing_entropy_policy=missing_entropy_policy,
    )


def add_gas_free_energy(
    frame: pd.DataFrame,
    *,
    energy_column: str = "E",
    entropy_columns: Sequence[str] = ("S_trans", "S_rot", "S_vib"),
    output_column: str = "Free_G",
    overwrite: bool = False,
    missing_entropy_policy: str = "nan",
) -> pd.DataFrame:
    """Add symbolic gas ``Free_G = E - T*(S_trans+S_rot+S_vib)``.

    Only ``output_column`` is added.  Missing or non-numeric input values
    produce ``NaN``; no missing entropy is silently treated as zero.
    """
    return _add_e_minus_ts(
        frame,
        energy_column=energy_column,
        entropy_columns=tuple(entropy_columns),
        output_column=output_column,
        overwrite=overwrite,
        missing_entropy_policy=missing_entropy_policy,
    )


def _add_e_minus_ts(
    frame: pd.DataFrame,
    *,
    energy_column: str,
    entropy_columns: Sequence[str],
    output_column: str,
    overwrite: bool,
    missing_entropy_policy: str,
) -> pd.DataFrame:
    if output_column in frame.columns and not overwrite:
        raise ValueError(
            f"Column {output_column!r} already exists. Set overwrite=true to replace it."
        )
    if missing_entropy_policy not in {"nan", "zero"}:
        raise ValueError("missing_entropy_policy must be 'nan' or 'zero'")
    if energy_column not in frame.columns:
        raise KeyError(f"Missing free-energy input columns: {[energy_column]}")
    missing_entropy_columns = [
        column for column in entropy_columns if column not in frame.columns
    ]
    if missing_entropy_columns and missing_entropy_policy != "zero":
        raise KeyError(
            f"Missing free-energy input columns: {missing_entropy_columns}"
        )
    numeric = {energy_column: pd.to_numeric(frame[energy_column], errors="coerce")}
    for column in entropy_columns:
        numeric[column] = (
            pd.to_numeric(frame[column], errors="coerce")
            if column in frame.columns
            else pd.Series(0.0, index=frame.index)
        )
    entropy_terms = (
        numeric[column].fillna(0.0)
        if missing_entropy_policy == "zero"
        else numeric[column]
        for column in entropy_columns
    )
    entropy = sum(
        entropy_terms,
        start=pd.Series(0.0, index=frame.index),
    )
    valid = numeric[energy_column].notna()
    if missing_entropy_policy == "nan":
        for column in entropy_columns:
            valid &= numeric[column].notna()
    temperature = sp.Symbol(TEMPERATURE_SYMBOL)
    expressions: list[object] = []
    for position in range(len(frame)):
        if not bool(valid.iloc[position]):
            expressions.append(np.nan)
            continue
        expressions.append(
            sp.Float(numeric[energy_column].iloc[position])
            - temperature * sp.Float(entropy.iloc[position])
        )
    result = frame.copy()
    result[output_column] = pd.Series(expressions, index=result.index, dtype=object)
    return result


def chemical_potential_symbol(
    element: str,
    *,
    prefix: str = CHEMICAL_POTENTIAL_PREFIX,
) -> sp.Symbol:
    """Return the canonical SymPy symbol for an elemental chemical potential."""
    symbol = _canonical_element_symbol(element)
    if not symbol:
        raise ValueError(f"Invalid element symbol for chemical potential: {element!r}")
    return sp.Symbol(f"{prefix}{symbol}")


def infer_free_energy_elements(
    frame: pd.DataFrame,
    *,
    structure_columns: tuple[str, ...] = ("struc", "CONTCAR", "structure", "atoms"),
    formula_column: str = "Formula",
) -> tuple[str, ...]:
    """Infer elements available for row-level free-energy expressions.

    Elements are discovered from explicit count columns such as ``Cu`` or
    ``n_Cu``, ASE structure columns, and simple formula strings.
    """
    elements: set[str] = set()
    for column in frame.columns:
        element = _element_from_count_column(str(column))
        if not element:
            continue
        if pd.api.types.is_numeric_dtype(frame[column]):
            elements.add(element)
            continue
        numeric = pd.to_numeric(frame[column], errors="coerce")
        if numeric.notna().any():
            elements.add(element)

    if formula_column in frame.columns:
        for value in frame[formula_column]:
            elements.update(
                element
                for raw_element in formula_counts(value)
                for element in (_canonical_element_symbol(raw_element),)
                if element
            )

    active_structure_columns = tuple(column for column in structure_columns if column in frame.columns)
    if active_structure_columns:
        for _, row in frame.iterrows():
            atoms = primary_structure(row, structure_columns=active_structure_columns)
            if atoms is not None:
                elements.update(atom_counts(atoms))

    return tuple(sorted(elements))


def row_free_energy_expression(
    row: pd.Series,
    *,
    energy_column: str | None = None,
    elements: Sequence[str] | None = None,
    structure_columns: tuple[str, ...] = ("struc", "CONTCAR", "structure", "atoms"),
    formula_column: str = "Formula",
    temperature_symbol: str = TEMPERATURE_SYMBOL,
    chemical_potential_prefix: str = CHEMICAL_POTENTIAL_PREFIX,
) -> tuple[sp.Basic, str, tuple[str, ...]]:
    """Build ``G_i(T, mu)`` for one row as a SymPy expression.

    The expression convention is the row free energy minus elemental chemical
    potentials: ``G_i(T) - sum(n_element * mu_element)``.  If ``energy_column``
    is not supplied, ``E`` is preferred over ``G`` so available entropy terms
    remain symbolic in ``T``.  Missing thermal terms are returned separately.
    """
    source_column = _select_free_energy_source_column(row, energy_column=energy_column)
    base_energy = _numeric_scalar(row.get(source_column))
    if source_column == "" or base_energy is None:
        return sp.nan, source_column, ("missing_energy",)

    expression: sp.Basic = sp.Float(base_energy)
    missing_terms: list[str] = []
    if source_column == "E":
        thermal_expression, thermal_missing = _thermal_free_energy_expression(
            row,
            temperature_symbol=temperature_symbol,
        )
        expression += thermal_expression
        missing_terms.extend(thermal_missing)

    active_elements = tuple(elements) if elements is not None else _row_elements(
        row,
        structure_columns=structure_columns,
        formula_column=formula_column,
    )
    for element in active_elements:
        count = _row_element_count(
            row,
            str(element),
            structure_columns=structure_columns,
            formula_column=formula_column,
        )
        if count == 0.0:
            continue
        expression -= sp.Float(count) * chemical_potential_symbol(
            str(element),
            prefix=chemical_potential_prefix,
        )

    return sp.simplify(expression), source_column, tuple(missing_terms)


def add_free_energy_expressions(
    frame: pd.DataFrame,
    *,
    energy_column: str | None = None,
    elements: Sequence[str] | None = None,
    structure_columns: tuple[str, ...] = ("struc", "CONTCAR", "structure", "atoms"),
    formula_column: str = "Formula",
    output_column: str = FREE_ENERGY_EXPRESSION_COLUMN,
    source_column: str | None = FREE_ENERGY_SOURCE_COLUMN,
    missing_terms_column: str | None = FREE_ENERGY_MISSING_TERMS_COLUMN,
    temperature_symbol: str = TEMPERATURE_SYMBOL,
    chemical_potential_prefix: str = CHEMICAL_POTENTIAL_PREFIX,
) -> pd.DataFrame:
    """Add a canonical SymPy free-energy expression to every row.

    The resulting object column can be evaluated by substituting ``T`` and
    elemental chemical potentials such as ``mu_Cu`` or ``mu_O``.
    """
    result = frame.copy()
    active_elements = tuple(elements) if elements is not None else infer_free_energy_elements(
        result,
        structure_columns=structure_columns,
        formula_column=formula_column,
    )
    expressions: list[sp.Basic] = []
    source_columns: list[str] = []
    missing_terms: list[str] = []
    for _, row in result.iterrows():
        expression, active_source_column, missing = row_free_energy_expression(
            row,
            energy_column=energy_column,
            elements=active_elements,
            structure_columns=structure_columns,
            formula_column=formula_column,
            temperature_symbol=temperature_symbol,
            chemical_potential_prefix=chemical_potential_prefix,
        )
        expressions.append(expression)
        source_columns.append(active_source_column)
        missing_terms.append(";".join(missing))

    result[output_column] = pd.Series(expressions, index=result.index, dtype=object)
    if source_column:
        result[source_column] = source_columns
    if missing_terms_column:
        result[missing_terms_column] = missing_terms
    return result


def evaluate_free_energy_expression(
    expression: object,
    *,
    chemical_potentials: Mapping[str, float] | None = None,
    temperature: float | None = None,
    substitutions: Mapping[str | sp.Symbol, object] | None = None,
    temperature_symbol: str = TEMPERATURE_SYMBOL,
    chemical_potential_prefix: str = CHEMICAL_POTENTIAL_PREFIX,
) -> float | sp.Basic:
    """Evaluate or partially substitute a row free-energy expression."""
    expr = _to_sympy_expression(expression)
    if expr is sp.nan:
        return np.nan

    replacement_map: dict[sp.Symbol, object] = {}
    if temperature is not None:
        replacement_map[sp.Symbol(temperature_symbol)] = float(temperature)
    for key, value in (chemical_potentials or {}).items():
        key_text = str(key)
        symbol = (
            sp.Symbol(key_text)
            if key_text.startswith(chemical_potential_prefix)
            else chemical_potential_symbol(key_text, prefix=chemical_potential_prefix)
        )
        replacement_map[symbol] = value
    for key, value in (substitutions or {}).items():
        symbol = key if isinstance(key, sp.Symbol) else sp.Symbol(str(key))
        replacement_map[symbol] = value

    evaluated = sp.simplify(expr.subs(replacement_map))
    if evaluated is sp.nan:
        return np.nan
    if getattr(evaluated, "free_symbols", set()):
        return evaluated
    try:
        return float(evaluated)
    except (TypeError, ValueError):
        return evaluated


def evaluate_free_energy_frame(
    frame: pd.DataFrame,
    *,
    chemical_potentials: Mapping[str, float] | None = None,
    temperature: float | None = None,
    substitutions: Mapping[str | sp.Symbol, object] | None = None,
    expression_column: str = FREE_ENERGY_EXPRESSION_COLUMN,
    output_column: str = "free_energy_value",
) -> pd.DataFrame:
    """Evaluate the canonical free-energy expression column for every row."""
    if expression_column not in frame.columns:
        raise KeyError(f"Missing free-energy expression column: {expression_column}")
    result = frame.copy()
    result[output_column] = [
        evaluate_free_energy_expression(
            expression,
            chemical_potentials=chemical_potentials,
            temperature=temperature,
            substitutions=substitutions,
        )
        for expression in result[expression_column]
    ]
    return result


def gas_free_energy(row: pd.Series, temperature: float, energy_column: str = "E") -> float:
    """Compute gas-phase Gibbs free energy for one row.

    Adds zero-point energy and translational, rotational, and vibrational
    heat-capacity terms, minus ``T * S`` from the matching entropy columns.
    Energies are in eV, entropies in eV/K, temperature in K.

    Examples
    --------
    >>> import pandas as pd
    >>> import onepiece
    >>> row = pd.Series({"E": -14.0, "E_ZPE": 0.1,
    ...                  "Cv_trans": 0.04, "Cv_rot": 0.03, "Cv_vib": 0.01,
    ...                  "S_trans": 0.0015, "S_rot": 0.0005, "S_vib": 0.0001})
    >>> round(onepiece.gas_free_energy(row, temperature=300.0), 2)
    -14.45
    """
    return (
        float(row[energy_column])
        + float(row["E_ZPE"])
        + float(row["Cv_trans"])
        + float(row["Cv_rot"])
        + float(row["Cv_vib"])
        - float(temperature) * (float(row["S_trans"]) + float(row["S_rot"]) + float(row["S_vib"]))
    )


def add_symbolic_gibbs_free_energy(
    frame: pd.DataFrame,
    *,
    energy_column: str = "E",
    gas_output_column: str = GAS_GIBBS_EXPRESSION_COLUMN,
    adsorbate_output_column: str = ADSORBATE_GIBBS_EXPRESSION_COLUMN,
    gas_missing_column: str = GAS_GIBBS_MISSING_COLUMN,
    adsorbate_missing_column: str = ADSORBATE_GIBBS_MISSING_COLUMN,
) -> pd.DataFrame:
    """Add gas-case and adsorbate-case symbolic ``G(T)`` columns.

    Both alternatives are materialized for every row so downstream recipes can
    choose the correct thermochemical model explicitly. Missing terms yield a
    missing expression and are recorded; they are never treated as zero.
    """
    result = frame.copy()
    temperature = sp.Symbol(TEMPERATURE_SYMBOL, positive=True)
    gas_additive = (energy_column, "E_ZPE", "Cv_trans", "Cv_rot", "Cv_vib")
    gas_entropy = ("S_trans", "S_rot", "S_vib")
    adsorbate_additive = (energy_column, "E_ZPE", "Cv_vib")
    adsorbate_entropy = ("S_vib",)

    gas_expressions, gas_missing = _symbolic_gibbs_columns(
        result,
        additive_columns=gas_additive,
        entropy_columns=gas_entropy,
        temperature=temperature,
    )
    adsorbate_expressions, adsorbate_missing = _symbolic_gibbs_columns(
        result,
        additive_columns=adsorbate_additive,
        entropy_columns=adsorbate_entropy,
        temperature=temperature,
    )

    result[gas_output_column] = pd.Series(gas_expressions, index=result.index, dtype=object)
    result[adsorbate_output_column] = pd.Series(
        adsorbate_expressions, index=result.index, dtype=object
    )
    result[gas_missing_column] = gas_missing
    result[adsorbate_missing_column] = adsorbate_missing
    return result


def _symbolic_gibbs_columns(
    frame: pd.DataFrame,
    *,
    additive_columns: Sequence[str],
    entropy_columns: Sequence[str],
    temperature: sp.Symbol,
) -> tuple[list[object], list[str]]:
    """Build linear Gibbs expressions without per-row SymPy simplification."""
    numeric = {
        column: pd.to_numeric(
            frame[column] if column in frame else pd.Series(np.nan, index=frame.index),
            errors="coerce",
        )
        for column in (*additive_columns, *entropy_columns)
    }
    additive = sum((numeric[column] for column in additive_columns), start=pd.Series(0.0, index=frame.index))
    entropy = sum((numeric[column] for column in entropy_columns), start=pd.Series(0.0, index=frame.index))
    missing = [
        ";".join(column for column in (*additive_columns, *entropy_columns) if pd.isna(numeric[column].iloc[position]))
        for position in range(len(frame))
    ]
    expressions = [
        np.nan
        if missing[position]
        else sp.Float(additive.iloc[position]) - temperature * sp.Float(entropy.iloc[position])
        for position in range(len(frame))
    ]
    return expressions, missing


def _symbolic_gibbs_expression(
    row: pd.Series,
    *,
    additive_columns: Sequence[str],
    entropy_columns: Sequence[str],
    temperature: sp.Symbol,
) -> tuple[object, tuple[str, ...]]:
    missing: list[str] = []
    additive = sp.Float(0.0)
    entropy = sp.Float(0.0)
    for column in additive_columns:
        value = _numeric_scalar(row.get(column))
        if value is None:
            missing.append(column)
        else:
            additive += sp.Float(value)
    for column in entropy_columns:
        value = _numeric_scalar(row.get(column))
        if value is None:
            missing.append(column)
        else:
            entropy += sp.Float(value)
    if missing:
        return np.nan, tuple(missing)
    return additive - temperature * entropy, ()


def adsorbate_free_energy(row: pd.Series, temperature: float, energy_column: str = "E") -> float:
    """Compute adsorbate or surface Gibbs free energy for one row.

    Like :func:`gas_free_energy` but in the harmonic limit: only zero-point
    energy and vibrational contributions, since translation and rotation are
    frustrated on the surface.

    Examples
    --------
    >>> import pandas as pd
    >>> import onepiece
    >>> row = pd.Series({"E": -120.0, "E_ZPE": 0.2, "Cv_vib": 0.05, "S_vib": 0.001})
    >>> round(onepiece.adsorbate_free_energy(row, temperature=300.0), 2)
    -120.05
    """
    return (
        float(row[energy_column])
        + float(row["E_ZPE"])
        + float(row["Cv_vib"])
        - float(temperature) * float(row["S_vib"])
    )


def add_gibbs_free_energy(
    frame: pd.DataFrame,
    temperature: float,
    *,
    energy_column: str = "E",
    output_column: str = "G",
    expression_column: str | None = FREE_ENERGY_EXPRESSION_COLUMN,
    expression_elements: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Add a Gibbs free-energy column using available thermochemistry data.

    Gas-phase rows use translational, rotational, and vibrational contributions.
    Adsorbate and surface rows use vibrational contributions only. Rows missing
    the required thermochemistry columns keep ``NaN`` in the output column. By
    default the returned frame also gets a symbolic ``free_energy_expression``
    column that can be evaluated with a new temperature and chemical potentials.

    Examples
    --------
    >>> import pandas as pd
    >>> import onepiece
    >>> frame = pd.DataFrame([{"Name": "Cu211-CO", "E": -120.0, "E_ZPE": 0.2,
    ...                        "Cv_vib": 0.05, "S_vib": 0.001}])
    >>> out = onepiece.add_gibbs_free_energy(frame, temperature=300.0)
    >>> round(float(out.loc[0, "G"]), 2)
    -120.05
    """
    df = frame.copy()
    df[output_column] = np.nan
    required_adsorbate = [energy_column, "E_ZPE", "Cv_vib", "S_vib"]
    required_gas = [energy_column, "E_ZPE", "Cv_trans", "Cv_rot", "Cv_vib", "S_trans", "S_rot", "S_vib"]

    def _coerce(value: Any) -> float:
        return float(pd.to_numeric(value, errors="coerce"))

    for index, row in df.iterrows():
        try:
            if is_gas_phase_row(row):
                if any(pd.isna(pd.to_numeric(row.get(column), errors="coerce")) for column in required_gas):
                    continue
                df.at[index, output_column] = gas_free_energy(row, temperature=temperature, energy_column=energy_column)
            else:
                if any(pd.isna(pd.to_numeric(row.get(column), errors="coerce")) for column in required_adsorbate):
                    continue
                df.at[index, output_column] = adsorbate_free_energy(row, temperature=temperature, energy_column=energy_column)
        except (KeyError, TypeError, ValueError):
            continue
    if expression_column:
        df = add_free_energy_expressions(
            df,
            energy_column=energy_column,
            elements=expression_elements,
            output_column=expression_column,
        )
    return df


def apply_gas_reference_corrections(
    gas_references_eV: Mapping[str, float],
    corrections_eV: Mapping[str, float] | None,
) -> dict[str, float]:
    """Return gas references after applying species-specific energy corrections.

    Corrections are additive in eV and are intended for manual reference
    conventions such as a known CO2 correction. The input mapping is not
    modified, so callers can store both raw and corrected references for
    provenance.

    Examples
    --------
    >>> refs = {"CO2": -19.2, "H2": -7.5}
    >>> apply_gas_reference_corrections(refs, {"CO2": 0.4})
    {'CO2': -18.8, 'H2': -7.5}
    """
    corrected = {str(species): float(value) for species, value in gas_references_eV.items()}
    for species, correction in (corrections_eV or {}).items():
        label = str(species)
        if label not in corrected:
            continue
        value = pd.to_numeric(correction, errors="coerce")
        if pd.isna(value):
            continue
        corrected[label] = float(corrected[label] + float(value))
    return corrected


def oxygen_reference_from_h2o_h2(gas_references_eV: Mapping[str, float]) -> float:
    """Return the oxygen chemical potential from H2O and H2 gas references.

    The convention is ``mu_O = G(H2O) - G(H2)``. It avoids using O2 directly
    and matches the elemental adsorption-energy convention used by OnePiece.

    Examples
    --------
    >>> oxygen_reference_from_h2o_h2({"H2O": -13.2, "H2": -7.5})
    -5.699999999999999
    """
    try:
        h2o = pd.to_numeric(gas_references_eV["H2O"], errors="coerce")
        h2 = pd.to_numeric(gas_references_eV["H2"], errors="coerce")
    except KeyError as exc:
        raise KeyError("H2O and H2 gas references are required for mu_O = G(H2O) - G(H2).") from exc
    if pd.isna(h2o) or pd.isna(h2):
        raise ValueError("H2O and H2 gas references must be finite for mu_O = G(H2O) - G(H2).")
    return float(h2o - h2)


def _select_free_energy_source_column(row: pd.Series, *, energy_column: str | None) -> str:
    if energy_column:
        return energy_column if energy_column in row.index else ""
    if "E" in row.index and _numeric_scalar(row.get("E")) is not None:
        return "E"
    if "G" in row.index and _numeric_scalar(row.get("G")) is not None:
        return "G"
    return ""


def _thermal_free_energy_expression(
    row: pd.Series,
    *,
    temperature_symbol: str,
) -> tuple[sp.Basic, tuple[str, ...]]:
    additive_columns = ["E_ZPE", "Cv_trans", "Cv_rot", "Cv_vib"] if is_gas_phase_row(row) else ["E_ZPE", "Cv_vib"]
    entropy_columns = ["S_trans", "S_rot", "S_vib"] if is_gas_phase_row(row) else ["S_vib"]
    expression: sp.Basic = sp.Float(0.0)
    missing_terms: list[str] = []
    for column in additive_columns:
        value = _numeric_scalar(row.get(column))
        if value is None:
            missing_terms.append(column)
            continue
        expression += sp.Float(value)

    entropy_sum: sp.Basic = sp.Float(0.0)
    for column in entropy_columns:
        value = _numeric_scalar(row.get(column))
        if value is None:
            missing_terms.append(column)
            continue
        entropy_sum += sp.Float(value)
    if entropy_sum != 0:
        expression -= sp.Symbol(temperature_symbol) * entropy_sum
    return expression, tuple(missing_terms)


def _row_elements(
    row: pd.Series,
    *,
    structure_columns: tuple[str, ...],
    formula_column: str,
) -> tuple[str, ...]:
    elements = {
        element
        for column in row.index
        for element in (_element_from_count_column(str(column)),)
        if element
    }
    atoms = primary_structure(row, structure_columns=structure_columns)
    if atoms is not None:
        elements.update(atom_counts(atoms))
    elements.update(
        element
        for raw_element in formula_counts(row.get(formula_column))
        for element in (_canonical_element_symbol(raw_element),)
        if element
    )
    return tuple(sorted(elements))


def _row_element_count(
    row: pd.Series,
    element: str,
    *,
    structure_columns: tuple[str, ...],
    formula_column: str,
) -> float:
    canonical = _canonical_element_symbol(element)
    if not canonical:
        return 0.0
    possible_columns = tuple(dict.fromkeys((canonical, f"n_{canonical}", element, f"n_{element}")))
    for column in possible_columns:
        if column in row.index:
            value = _numeric_scalar(row.get(column))
            if value is not None:
                return value
    atoms = primary_structure(row, structure_columns=structure_columns)
    if atoms is not None:
        return float(atom_counts(atoms).get(canonical, 0))
    return float(formula_counts(row.get(formula_column)).get(canonical, 0))


def _element_from_count_column(column: str) -> str:
    element = _canonical_element_symbol(column)
    if element:
        return element
    match = _ELEMENT_COUNT_COLUMN_RE.fullmatch(column)
    return _canonical_element_symbol(match.group(1)) if match else ""


def _canonical_element_symbol(value: object) -> str:
    text = str(value).strip()
    if not _ELEMENT_TOKEN_RE.fullmatch(text):
        return ""
    canonical = f"{text[0].upper()}{text[1:].lower()}"
    return canonical if canonical in _ELEMENT_SYMBOLS else ""


def _numeric_scalar(value: object) -> float | None:
    try:
        numeric = pd.to_numeric(value, errors="coerce")
    except (TypeError, ValueError):
        return None
    try:
        if pd.isna(numeric):
            return None
    except (TypeError, ValueError):
        return None
    return float(numeric)


def _to_sympy_expression(value: object) -> sp.Basic:
    if isinstance(value, sp.Basic):
        return value
    if value is None:
        return sp.nan
    try:
        if pd.isna(value):
            return sp.nan
    except (TypeError, ValueError):
        pass
    if isinstance(value, int | float | np.integer | np.floating):
        return sp.Float(value)
    text = str(value).strip()
    return sp.sympify(text) if text else sp.nan
