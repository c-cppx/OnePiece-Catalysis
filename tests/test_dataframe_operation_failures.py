from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest
from ase import Atoms

from onepiece.nodes import builtin_node_registry
from onepiece.nodes.python_transform import python_code_sha256

BASE = pd.DataFrame(
    {
        "Name": ["a", "b", "c", "d"],
        "E": [-10.0, -11.0, np.nan, np.inf],
        "text": ["1", "bad", "", None],
        "n": [1, 2, 0, 1],
        "structure": [Atoms("H"), None, "not-atoms", Atoms("H2")],
    },
    index=[0, 0, 2, 3],
)


def _run(kind: str, inputs: dict[str, object], parameters: dict[str, object]):
    return builtin_node_registry().get(kind).handler(inputs, parameters)


@pytest.mark.parametrize(
    ("case", "kind", "inputs", "parameters", "error"),
    (
        ("missing filter column", "table.filter_split", {"table": BASE}, {"column": "missing", "operator": "equals", "value": 1}, KeyError),
        ("unsupported filter operator", "table.filter_split", {"table": BASE}, {"column": "E", "operator": "approximately", "value": 1}, ValueError),
        ("nonnumeric filter threshold", "table.filter_split", {"table": BASE}, {"column": "E", "operator": ">", "value": "not-a-number"}, ValueError),
        ("missing selected column", "table.select_columns", {"table": BASE}, {"columns": ["Name", "missing"]}, ValueError),
        ("missing rename source", "table.rename_columns", {"table": BASE}, {"renames": {"missing": "x"}}, ValueError),
        ("empty rename target", "table.rename_columns", {"table": BASE}, {"renames": {"E": ""}}, ValueError),
        ("rename collision", "table.rename_columns", {"table": BASE}, {"renames": {"E": "Name"}}, ValueError),
        ("duplicate rename targets", "table.rename_columns", {"table": BASE}, {"renames": {"E": "x", "n": "x"}}, ValueError),
        ("empty formula", "table.formula", {"table": BASE}, {"expression": "", "new_column": "x"}, ValueError),
        ("unknown formula column", "table.formula", {"table": BASE}, {"expression": "missing + 1", "new_column": "x"}, Exception),
        ("formula syntax", "table.formula", {"table": BASE}, {"expression": "E +", "new_column": "x"}, Exception),
        ("missing ASE column", "descriptor.ase_basic", {"table": BASE}, {"structure_column": "atoms"}, ValueError),
        ("empty energy terms", "energy.linear_combination", {"table": BASE}, {"terms": {}, "constant": 0.0, "output_column": "x"}, ValueError),
        ("missing energy term", "energy.linear_combination", {"table": BASE}, {"terms": {"missing": 1}, "constant": 0.0, "output_column": "x"}, ValueError),
        ("nonnumeric energy term", "energy.linear_combination", {"table": BASE.assign(text=["bad"] * len(BASE))}, {"terms": {"text": 1}, "constant": 0.0, "output_column": "x"}, ValueError),
        ("formation species mismatch", "energy.formation", {"table": BASE}, {"energy_column": "E", "count_columns": {"H": "n"}, "reference_energies": {"O": -1}, "normalization": "total", "output_column": "x"}, ValueError),
        ("empty reaction terms", "energy.reaction", {"table": BASE}, {"terms": {}, "constant": 0.0, "output_column": "x", "energy_basis": "electronic_E", "reference_scheme": "declared"}, ValueError),
        ("missing Gibbs energy", "thermo.gibbs", {"table": BASE}, {"energy_column": "missing", "thermo_model": "adsorbate", "temperature": 500, "output_column": "G"}, ValueError),
        ("wrong input type", "table.select_columns", {"table": [1, 2]}, {"columns": ["Name"]}, TypeError),
        ("Python empty", "table.python_transform", {"table": BASE}, {"code": "", "label": "x", "execution_policy": "manual_trusted", "approved_code_sha256": ""}, ValueError),
        ("Python import", "table.python_transform", {"table": BASE}, {"code": "import os\nresult = df", "label": "x", "execution_policy": "manual_trusted", "approved_code_sha256": ""}, ValueError),
        ("Python unapproved", "table.python_transform", {"table": BASE}, {"code": "result = df.copy()", "label": "x", "execution_policy": "manual_trusted", "approved_code_sha256": ""}, PermissionError),
        ("Python wrong result", "table.python_transform", {"table": BASE}, {"code": "result = 5", "label": "x", "execution_policy": "manual_trusted", "approved_code_sha256": python_code_sha256("result = 5")}, TypeError),
    ),
)
def test_dataframe_operation_failure_matrix(
    case: str,
    kind: str,
    inputs: dict[str, object],
    parameters: dict[str, object],
    error: type[BaseException],
) -> None:
    started = time.monotonic()
    with pytest.raises(error):
        _run(kind, inputs, parameters)
    assert time.monotonic() - started < 2.0, case


def test_empty_mixed_and_duplicate_index_frames_do_not_hang_supported_operations() -> None:
    empty = BASE.iloc[0:0]
    selected = _run(
        "table.filter_split",
        {"table": empty},
        {"column": "E", "operator": "is empty", "value": None},
    )
    assert selected.outputs["selected"].empty
    assert selected.outputs["rejected"].empty

    ase_result = _run(
        "descriptor.ase_basic",
        {"table": BASE},
        {"structure_column": "structure"},
    )
    assert len(ase_result.outputs["table"]) == len(BASE)
    assert ase_result.operation_metadata["invalid_structure_rows"] == 2

    formula = _run(
        "table.formula",
        {"table": BASE},
        {"expression": "E / n", "new_column": "per_atom"},
    ).outputs["table"]
    assert len(formula) == len(BASE)
    assert np.isinf(formula.iloc[2]["per_atom"]) or pd.isna(formula.iloc[2]["per_atom"])


def test_vectorized_formula_remains_responsive_for_ui_sized_dataframe() -> None:
    rows = 100_000
    frame = pd.DataFrame(
        {
            "Name": [f"row-{index}" for index in range(rows)],
            "E": np.linspace(-100.0, 0.0, rows),
            "reference": np.linspace(-99.0, 1.0, rows),
        }
    )
    started = time.monotonic()
    result = _run(
        "table.formula",
        {"table": frame},
        {"expression": "E - reference", "new_column": "delta_E"},
    ).outputs["table"]
    elapsed = time.monotonic() - started

    assert len(result) == rows
    assert result["delta_E"].to_numpy() == pytest.approx(np.full(rows, -1.0))
    assert elapsed < 5.0
