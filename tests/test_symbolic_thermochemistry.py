from __future__ import annotations

import pandas as pd
import pytest
import sympy as sp

from onepiece import thermo
from onepiece.nodes import execute_python_transform, python_code_sha256


def _symbolic_thermo_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Name": ["CO-reference"],
            "E": [-14.0],
            "E_ZPE": [0.10],
            "Cv_trans": [0.04],
            "Cv_rot": [0.03],
            "Cv_vib": [0.01],
            "S_trans": [0.0015],
            "S_rot": [0.0005],
            "S_vib": [0.0001],
        }
    )


def _add_symbolic_columns(frame: pd.DataFrame) -> pd.DataFrame:
    operation = getattr(thermo, "add_symbolic_gibbs_free_energy", None)
    assert operation is not None, (
        "onepiece.thermo.add_symbolic_gibbs_free_energy must create "
        "G_gas_T and G_adsorbate_T during initial reading"
    )
    return operation(frame)


def test_symbolic_gibbs_columns_use_canonical_temperature_symbol() -> None:
    result = _add_symbolic_columns(_symbolic_thermo_frame())
    temperature = sp.Symbol("T", positive=True)

    assert {"G_gas_T", "G_adsorbate_T"}.issubset(result.columns)
    assert result.loc[0, "G_gas_T"].free_symbols == {temperature}
    assert result.loc[0, "G_adsorbate_T"].free_symbols == {temperature}


def test_symbolic_gas_and_adsorbate_expressions_match_existing_numeric_functions() -> None:
    frame = _symbolic_thermo_frame()
    result = _add_symbolic_columns(frame)
    temperature = sp.Symbol("T", positive=True)
    row = frame.iloc[0]

    gas_at_500 = float(result.loc[0, "G_gas_T"].subs(temperature, 500.0))
    adsorbate_at_500 = float(result.loc[0, "G_adsorbate_T"].subs(temperature, 500.0))

    assert gas_at_500 == pytest.approx(thermo.gas_free_energy(row, 500.0))
    assert adsorbate_at_500 == pytest.approx(thermo.adsorbate_free_energy(row, 500.0))


def test_symbolic_columns_report_missing_terms_without_assuming_zero() -> None:
    frame = _symbolic_thermo_frame().drop(columns=["S_rot", "Cv_vib"])
    result = _add_symbolic_columns(frame)

    assert pd.isna(result.loc[0, "G_gas_T"])
    assert pd.isna(result.loc[0, "G_adsorbate_T"])
    assert result.loc[0, "G_gas_missing_terms"] == "Cv_vib;S_rot"
    assert result.loc[0, "G_adsorbate_missing_terms"] == "Cv_vib"


def test_python_transform_accepts_function_style_and_sympy_temperature_substitution() -> None:
    frame = _add_symbolic_columns(_symbolic_thermo_frame())
    code = '''def transform(df):
    result = df.copy()
    result["G_gas_500K"] = result["G_gas_T"].map(
        lambda expression: float(expression.subs(T, 500.0))
    )
    return result
'''

    transformed = execute_python_transform(
        frame,
        code,
        approved_code_sha256=python_code_sha256(code),
    ).result

    assert transformed.loc[0, "G_gas_500K"] == pytest.approx(
        thermo.gas_free_energy(frame.iloc[0], 500.0)
    )


def test_python_transform_function_must_return_dataframe() -> None:
    frame = _symbolic_thermo_frame()
    code = '''def transform(df):
    return 5
'''

    with pytest.raises(TypeError, match="DataFrame"):
        execute_python_transform(
            frame,
            code,
            approved_code_sha256=python_code_sha256(code),
        )
