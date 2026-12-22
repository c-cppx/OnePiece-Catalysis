from __future__ import annotations

import numpy as np
import pandas as pd

from onepiece.storage import load_dataset, resolve_storage_config, save_dataset
from onepiece.thermo import (
    FREE_ENERGY_EXPRESSION_COLUMN,
    FREE_ENERGY_MISSING_TERMS_COLUMN,
    FREE_ENERGY_SOURCE_COLUMN,
    add_free_energy_expressions,
    add_gibbs_free_energy,
    chemical_potential_symbol,
    evaluate_free_energy_expression,
    evaluate_free_energy_frame,
    infer_free_energy_elements,
)
from onepiece.workflows import apply_operation


def test_add_free_energy_expressions_builds_symbolic_row_equations() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["gasphases-H2", "Cu4Ga"],
            "Formula": ["H2", "Cu4Ga"],
            "record_class": ["gas_reference", "surface"],
            "E": [-6.0, -18.5],
            "E_ZPE": [0.5, 0.2],
            "Cv_trans": [0.1, np.nan],
            "Cv_rot": [0.2, np.nan],
            "Cv_vib": [0.3, 0.4],
            "S_trans": [0.01, np.nan],
            "S_rot": [0.02, np.nan],
            "S_vib": [0.03, 0.01],
        }
    )

    result = add_free_energy_expressions(frame)

    gas_expression = result.loc[0, FREE_ENERGY_EXPRESSION_COLUMN]
    surface_expression = result.loc[1, FREE_ENERGY_EXPRESSION_COLUMN]
    assert {str(symbol) for symbol in gas_expression.free_symbols} == {"T", "mu_H"}
    assert {str(symbol) for symbol in surface_expression.free_symbols} == {"T", "mu_Cu", "mu_Ga"}
    assert result.loc[0, FREE_ENERGY_SOURCE_COLUMN] == "E"
    assert result.loc[0, FREE_ENERGY_MISSING_TERMS_COLUMN] == ""
    assert np.isclose(
        evaluate_free_energy_expression(
            gas_expression,
            temperature=100.0,
            chemical_potentials={"H": -3.0},
        ),
        -4.9,
    )
    assert np.isclose(
        evaluate_free_energy_expression(
            surface_expression,
            temperature=100.0,
            chemical_potentials={"Cu": -2.0, "Ga": -3.0},
        ),
        -7.9,
    )


def test_free_energy_expression_infers_counts_without_treating_energy_as_element() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["ZnO"],
            "E": [-5.0],
            "n_Zn": [1.0],
            "O": [1.0],
        }
    )

    result = add_free_energy_expressions(frame, energy_column="E")
    expression = result.loc[0, FREE_ENERGY_EXPRESSION_COLUMN]

    assert infer_free_energy_elements(frame) == ("O", "Zn")
    assert {str(symbol) for symbol in expression.free_symbols} == {"mu_O", "mu_Zn"}
    assert result.loc[0, FREE_ENERGY_MISSING_TERMS_COLUMN] == "E_ZPE;Cv_vib;S_vib"
    assert np.isclose(
        evaluate_free_energy_expression(
            expression,
            temperature=500.0,
            chemical_potentials={"O": -2.0, "Zn": -1.0},
        ),
        -2.0,
    )


def test_free_energy_expression_prefers_e_over_g_but_can_use_g_when_e_is_missing() -> None:
    frame = pd.DataFrame({"Name": ["Cu2O"], "Formula": ["Cu2O"], "G": [-4.0]})

    result = add_free_energy_expressions(frame)
    expression = result.loc[0, FREE_ENERGY_EXPRESSION_COLUMN]

    assert result.loc[0, FREE_ENERGY_SOURCE_COLUMN] == "G"
    assert {str(symbol) for symbol in expression.free_symbols} == {"mu_Cu", "mu_O"}
    assert np.isclose(
        evaluate_free_energy_expression(
            expression,
            temperature=500.0,
            chemical_potentials={"Cu": -1.0, "O": -2.0},
        ),
        0.0,
    )


def test_evaluate_free_energy_expression_accepts_string_and_mu_prefixed_keys() -> None:
    value = evaluate_free_energy_expression(
        "1 - 2*mu_H - T",
        temperature=10.0,
        chemical_potentials={"mu_H": -3.0},
    )

    assert np.isclose(value, -3.0)
    assert str(chemical_potential_symbol("zn")) == "mu_Zn"


def test_evaluate_free_energy_frame_adds_numeric_values() -> None:
    frame = add_free_energy_expressions(
        pd.DataFrame({"Name": ["Cu"], "Formula": ["Cu"], "E": [-2.0]}),
        missing_terms_column=None,
    )

    result = evaluate_free_energy_frame(
        frame,
        temperature=300.0,
        chemical_potentials={"Cu": -1.5},
        output_column="grand_free_energy",
    )

    assert np.isclose(result.loc[0, "grand_free_energy"], -0.5)


def test_add_gibbs_free_energy_adds_symbolic_expression_column_by_default() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["Cu"],
            "Formula": ["Cu"],
            "E": [-2.0],
            "E_ZPE": [0.1],
            "Cv_vib": [0.2],
            "S_vib": [0.001],
        }
    )

    result = add_gibbs_free_energy(frame, temperature=300.0)

    assert np.isclose(result.loc[0, "G"], -2.0 + 0.1 + 0.2 - 0.3)
    assert FREE_ENERGY_EXPRESSION_COLUMN in result.columns
    assert {str(symbol) for symbol in result.loc[0, FREE_ENERGY_EXPRESSION_COLUMN].free_symbols} == {
        "T",
        "mu_Cu",
    }


def test_free_energy_expression_round_trips_through_managed_storage(tmp_path) -> None:
    frame = add_free_energy_expressions(
        pd.DataFrame({"Name": ["ZnO"], "Formula": ["ZnO"], "E": [-5.0]})
    )
    config = resolve_storage_config(tmp_path)

    manifest_path = save_dataset(frame, dataset_id="free-energy-expressions", config=config)
    loaded, manifest = load_dataset(manifest_path.parent)

    assert manifest is not None
    assert FREE_ENERGY_EXPRESSION_COLUMN in manifest.object_columns
    expression = loaded.loc["ZnO", FREE_ENERGY_EXPRESSION_COLUMN]
    assert {str(symbol) for symbol in expression.free_symbols} == {"mu_O", "mu_Zn"}


def test_workflow_operation_derives_free_energy_expression_column() -> None:
    frame = pd.DataFrame({"Name": ["Cu2O"], "Formula": ["Cu2O"], "E": [-4.0]})

    result = apply_operation(
        frame,
        {
            "kind": "derive_free_energy_expressions",
            "energy_column": "E",
            "output_column": FREE_ENERGY_EXPRESSION_COLUMN,
        },
    )

    expression = result.loc[0, FREE_ENERGY_EXPRESSION_COLUMN]
    assert {str(symbol) for symbol in expression.free_symbols} == {"mu_Cu", "mu_O"}
    assert result.loc[0, FREE_ENERGY_SOURCE_COLUMN] == "E"
