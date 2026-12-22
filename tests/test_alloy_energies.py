from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import sympy as sp
from ase import Atoms

from onepiece.alloy_energies import (
    RESERVOIR_COLUMNS,
    add_bulk_alloy_formation_energy,
    add_bulk_alloy_formation_quantity,
    add_cluster_alloy_formation_energy,
    add_reference_alloy_formation_quantity,
    add_surface_alloying_energy_symbolic,
    add_surface_reference_columns,
    elemental_energy_row_from_smallest_bulk_and_gases,
    elemental_reservoir_table_from_rows,
    evaluate_symbolic_column,
    oxide_reservoir_table_from_rows,
    pure_cluster_reference_table,
    surface_reference_name_from_calculation_name,
)
from onepiece.reference_tables import BULK_REFERENCE_COLUMNS, validate_reference_table


def test_elemental_energy_row_uses_smallest_bulk_and_gas_conventions() -> None:
    rows = []
    for metal, specifications in {
        "Cu": [(4, -8.0, "z"), (1, -1.5, "a")],
        "Ni": [(2, -6.0, "a")],
        "Ga": [(4, -4.0, "a")],
        "Zn": [(2, -2.0, "a")],
    }.items():
        for natoms, energy, suffix in specifications:
            row = {
                "Name": f"{metal}-bulk-{suffix}",
                "Path": f"/calc/{metal}/bulk/{suffix}",
                "E": energy,
                "natoms": natoms,
                "Cu": 0,
                "Ni": 0,
                "Ga": 0,
                "Zn": 0,
            }
            row[metal] = natoms
            rows.append(row)
    rows.extend(
        [
            {
                "Name": "gasphases-H2",
                "Path": "/calc/gasphases/H2",
                "E": -8.0,
                "natoms": 2,
                "H": 2,
                "Free_G": sp.Float(-8) - sp.Symbol("T"),
            },
            {
                "Name": "gasphases-H2O",
                "Path": "/calc/gasphases/H2O",
                "E": -14.0,
                "natoms": 3,
                "H": 2,
                "O": 1,
                "Free_G": sp.Float(-14) - 2 * sp.Symbol("T"),
            },
        ]
    )

    result = elemental_energy_row_from_smallest_bulk_and_gases(pd.DataFrame(rows))

    assert result["Name"].tolist() == ["Cu", "Ni", "Ga", "Zn", "H", "O"]
    assert result.set_index("Name")["E"].to_dict() == {
        "Cu": -1.5,
        "Ni": -3.0,
        "Ga": -1.0,
        "Zn": -1.0,
        "H": -4.0,
        "O": -6.0,
    }
    assert "Path" not in result
    assert "source_row" not in result
    assert sp.simplify(result.set_index("Name").loc["H", "Free_G"] - (-4 - sp.Symbol("T") / 2)) == 0
    assert sp.simplify(result.set_index("Name").loc["O", "Free_G"] - (-6 - sp.Symbol("T"))) == 0
    assert result.attrs["elemental_energy_references"] == {
        "Cu": "Cu-bulk-a",
        "Ni": "Ni-bulk-a",
        "Ga": "Ga-bulk-a",
        "Zn": "Zn-bulk-a",
        "H": "gasphases-H2/2",
        "O": "gasphases-H2O-gasphases-H2",
    }


def _reservoirs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "species": ["Cu", "Ni", "Zn", "Ga"],
            "energy_eV_per_atom": [-1.0, -2.0, -0.5, -0.25],
            "energy_basis": ["electronic_E"] * 4,
            "reference_name": ["Cu-ref", "Ni-ref", "Zn-ref", "Ga-ref"],
        }
    )


def test_symbolic_alloy_free_energies_use_elemental_information_rows() -> None:
    temperature = sp.Symbol("T")
    elemental = pd.DataFrame(
        {
            "Name": ["Cu", "Zn"],
            "Free_G": [
                -2 - sp.Rational(1, 10) * temperature,
                -1 - sp.Rational(1, 5) * temperature,
            ],
        }
    )
    bulk = pd.DataFrame(
        {
            "Name": ["Cu3Zn"],
            "Free_G": [-8 - sp.Rational(3, 5) * temperature],
            "Cu": [3],
            "Ni": [0],
            "Zn": [1],
            "Ga": [0],
            "struc": [Atoms("Cu3Zn", cell=[2.0, 3.0, 4.0], pbc=True)],
        }
    )
    bulk_result = add_bulk_alloy_formation_quantity(
        bulk,
        elemental,
        per_volume_output_column="phase_expression",
        pressure_modifier_column="Zn",
        pressure_oxygen_per_modifier=1.0,
    )
    bulk_expression = bulk_result.loc[0, "formation_free_energy_per_atom_eV"]
    assert float(bulk_expression.subs(temperature, 100)) == pytest.approx(-2.75)
    bulk_density = bulk_result.loc[0, "phase_expression"]
    ratio = next(symbol for symbol in bulk_density.free_symbols if str(symbol) == "p_H2_over_p_H2O")
    phase_temperature = next(symbol for symbol in bulk_density.free_symbols if str(symbol) == "T")
    assert float(bulk_density.subs({phase_temperature: 100, ratio: 1})) == pytest.approx(
        -11.0 / 24.0
    )
    assert float(bulk_density.subs({phase_temperature: 100, ratio: sp.E})) == pytest.approx(
        -11.0 / 24.0 - 8.617333262145e-5 * 100 / 24.0
    )
    assert bulk_result.loc[0, "phase_expression_unit"] == "eV/A^3"
    assert bulk_result.loc[0, "phase_expression_normalization"] == "volume"

    references = pd.DataFrame(
        {
            "Name": ["Cu-ref"],
            "Free_G": [-8 - sp.Rational(2, 5) * temperature],
            "Cu": [4],
            "Ni": [0],
            "Zn": [0],
            "Ga": [0],
        }
    )
    alloy = bulk.assign(surface_reference_name="Cu-ref")
    alloy_result = add_reference_alloy_formation_quantity(
        alloy.assign(struc=[Atoms("Cu3Zn", cell=[2.0, 3.0, 10.0], pbc=True)]),
        references,
        elemental,
        per_area_output_column="alloying_free_energy_eV_per_A2",
        phase_expression_output_column="phase_expression",
    )
    alloy_expression = alloy_result.loc[0, "alloying_free_energy_eV_per_modifier"]
    assert float(alloy_expression.subs(temperature, 100)) == pytest.approx(-11.0)
    area_expression = alloy_result.loc[0, "alloying_free_energy_eV_per_A2"]
    assert float(area_expression.subs(temperature, 100)) == pytest.approx(-11.0 / 6.0)
    assert alloy_result.loc[0, "alloying_free_energy_eV_per_A2_unit"] == "eV/A^2"
    assert alloy_result.loc[0, "alloying_free_energy_eV_per_A2_normalization"] == "area"
    assert alloy_result.loc[0, "phase_expression"] == area_expression
    assert alloy_result.loc[0, "phase_expression_unit"] == "eV/A^2"


def test_reference_alloy_formation_accepts_negative_modifier_delta() -> None:
    elemental = pd.DataFrame(
        {
            "Name": ["Ni", "Ga"],
            "Free_G": [-1.0, -2.0],
        }
    )
    references = pd.DataFrame(
        {
            "Name": ["Ni3Ga-clean"],
            "Free_G": [-10.0],
            "Ni": [3],
            "Ga": [1],
        }
    )
    clean_ni = pd.DataFrame(
        {
            "Name": ["Ni-clean"],
            "surface_reference_name": ["Ni3Ga-clean"],
            "Free_G": [-3.0],
            "Ni": [3],
            "Ga": [0],
        }
    )

    result = add_reference_alloy_formation_quantity(
        clean_ni,
        references,
        elemental,
        modifier_columns=("Ga",),
    )

    assert result.loc[0, "alloying_free_energy_eV_per_modifier_status"] == "ok"
    assert float(result.loc[0, "alloying_free_energy_eV_per_modifier"]) == pytest.approx(-5.0)


def test_declared_elemental_reservoirs_retain_source_provenance() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["Cu-ref", "Zn-ref"],
            "E": [-4.0, -1.0],
            "natoms": [4, 2],
            "Cu": [4, 0],
            "Zn": [0, 2],
            "Path": ["/bulk/Cu", "/bulk/Zn"],
            "source_row": [10, 11],
        }
    )
    result = elemental_reservoir_table_from_rows(frame, {"Cu": "Cu-ref", "Zn": "Zn-ref"})

    assert result["energy_eV_per_atom"].tolist() == [-1.0, -0.5]
    assert result["reference_name"].tolist() == ["Cu-ref", "Zn-ref"]
    assert result["reference_source_row"].tolist() == [10, 11]
    assert tuple(result.columns) == BULK_REFERENCE_COLUMNS
    assert RESERVOIR_COLUMNS == BULK_REFERENCE_COLUMNS
    pd.testing.assert_frame_equal(result, validate_reference_table(result, kind="bulk"))


def test_bulk_formation_energy_per_atom_uses_declared_reference_names() -> None:
    frame = pd.DataFrame(
        {
            "E": [-3.5],
            "Cu": [2],
            "Ni": [0],
            "Zn": [1],
            "Ga": [0],
            "volume": [10.0],
        }
    )
    result = add_bulk_alloy_formation_energy(
        frame,
        _reservoirs(),
        per_volume_output_column="phase_expression",
    )

    assert result.loc[0, "formation_energy_per_atom_eV"] == -0.333
    assert result.loc[0, "formation_energy_per_atom_eV_status"] == "ok"
    assert "Cu=Cu-ref" in result.loc[0, "elemental_reference_names"]
    assert "Zn=Zn-ref" in result.loc[0, "elemental_reference_names"]
    assert result.loc[0, "phase_expression"] == pytest.approx(-0.1)
    assert result.loc[0, "phase_expression_unit"] == "eV/A^3"


def test_cluster_reference_is_matched_by_host_size_and_polarization() -> None:
    references = pd.DataFrame(
        {
            "Name": ["Cu147-nonpolarized", "Cu147-polarized", "Cu309-nonpolarized"],
            "E": [-100.0, -101.0, -220.0],
            "natoms": [147, 147, 309],
            "Cu": [147, 147, 309],
            "Ni": [0, 0, 0],
            "Zn": [0, 0, 0],
            "Ga": [0, 0, 0],
            "Path": [
                "/Cu/cluster/147/nonpolarized/clean",
                "/Cu/cluster/147/polarized/clean",
                "/Cu/cluster/309/nonpolarized/clean",
            ],
            "source_row": [1, 2, 3],
        }
    )
    target = pd.DataFrame(
        {
            "Name": ["Cu146Zn", "legacy-Cu146Zn"],
            "E": [-98.0, -98.0],
            "natoms": [147, 147],
            "Cu": [146, 146],
            "Ni": [0, 0],
            "Zn": [1, 1],
            "Ga": [0, 0],
            "Path": [
                "/Cu/cluster/147/nonpolarized/edge/Zn",
                "/Cu/cluster/100/Zn/1",
            ],
        }
    )
    result = add_cluster_alloy_formation_energy(
        target,
        pure_cluster_reference_table(references),
        _reservoirs(),
        host="Cu",
        modifier="Zn",
    )

    assert result.loc[0, "cluster_reference_name"] == "Cu147-nonpolarized"
    assert result.loc[0, "cluster_reference_status"] == "ok"
    assert np.isclose(result.loc[0, "cluster_alloy_formation_energy_eV"], 1.5)
    assert result.loc[1, "cluster_reference_status"] == "ambiguous_reference"
    assert np.isnan(result.loc[1, "cluster_alloy_formation_energy_eV"])


def test_cluster_final_energies_are_rounded_after_full_precision_calculation() -> None:
    references = pd.DataFrame(
        {
            "Name": ["Ni147-polarized"],
            "E": [-100.123456],
            "natoms": [147],
            "Cu": [0],
            "Ni": [147],
            "Zn": [0],
            "Ga": [0],
            "Path": ["/Ni/cluster/147/polarized/clean"],
        }
    )
    target = pd.DataFrame(
        {
            "Name": ["Ni146Zn"],
            "E": [-98.122856],
            "natoms": [147],
            "Cu": [0],
            "Ni": [146],
            "Zn": [1],
            "Ga": [0],
            "Path": ["/Ni/cluster/147/polarized/edge/Zn"],
        }
    )

    rounded = add_cluster_alloy_formation_energy(
        target,
        references,
        _reservoirs(),
        host="Ni",
        modifier="Zn",
    )
    full_precision = add_cluster_alloy_formation_energy(
        target,
        references,
        _reservoirs(),
        host="Ni",
        modifier="Zn",
        round_decimals=None,
    )

    assert np.isclose(full_precision.loc[0, "cluster_alloy_formation_energy_eV"], 0.5006)
    assert full_precision.loc[0, "cluster_alloy_formation_energy_eV"] != 0.501
    assert rounded.loc[0, "cluster_alloy_formation_energy_eV"] == 0.501
    assert rounded.loc[0, "cluster_alloy_formation_energy_eV_per_atom"] == 0.003
    assert rounded.loc[0, "cluster_reference_E_eV"] == -100.123456
    assert target.loc[0, "E"] == -98.122856


def test_surface_reference_name_is_rebuilt_from_structural_name_tokens() -> None:
    assert (
        surface_reference_name_from_calculation_name("Cu-slabs-111-Zn-surface-2x2x4-1")
        == "Cu-slabs-111-clean-2x2x4"
    )
    assert (
        surface_reference_name_from_calculation_name(
            "scripts-campaign-Cu-slabs-110-Ga-surface-o_3x3x8-2"
        )
        == "Cu-slabs-110-clean-3x3x8"
    )


def test_surface_reference_edge_adds_only_the_reference_name() -> None:
    frame = pd.DataFrame(
        {
            "Name": [
                "Cu-slabs-111-clean-2x2x4",
                "Cu-slabs-111-Zn-surface-2x2x4-1",
                "Cu-slabs-211_hk-Zn-surface-2x3x8-6-bulk-a",
                "Ni3Ga-symmetricslab-100-1x1x4-0",
            ],
            "E": [-10.0, -9.0, -8.0, -7.0],
            "Path": ["/clean", "/alloy", "/missing", "/unparsed"],
            "source_row": [1, 2, 3, 4],
        }
    )
    original_columns = list(frame.columns)
    result = add_surface_reference_columns(frame)

    assert list(result.columns) == [*original_columns, "surface_reference_name"]
    assert result.loc[0, "surface_reference_name"] == "Cu-slabs-111-clean-2x2x4"
    assert result.loc[1, "surface_reference_name"] == "Cu-slabs-111-clean-2x2x4"
    assert result.loc[2, "surface_reference_name"] == "Cu-slabs-211_hk-clean-2x3x8"
    assert result.loc[3, "surface_reference_name"] == ""


def test_oxide_reservoirs_are_normalized_to_formula_units() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["ZnO-bulk", "Ga2O3-bulk-mp-886"],
            "E": [-8.0, -80.0],
            "Zn": [2, 0],
            "Ga": [0, 8],
            "O": [2, 12],
            "Path": ["/ZnO", "/Ga2O3"],
            "source_row": [1, 2],
        }
    )
    result = oxide_reservoir_table_from_rows(
        frame,
        {
            "Zn": {"name": "ZnO-bulk", "modifier_atoms": 1, "oxygen_atoms": 1},
            "Ga": {
                "name": "Ga2O3-bulk-mp-886",
                "modifier_atoms": 2,
                "oxygen_atoms": 3,
            },
        },
    ).set_index("modifier")

    assert result.loc["Zn", "oxide_energy_eV_per_formula"] == -4.0
    assert result.loc["Ga", "oxide_energy_eV_per_formula"] == -20.0
    assert result.loc["Ga", "reference_source_row"] == 2


def test_surface_alloying_energy_is_symbolic_and_can_be_evaluated() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["CuZn-alloy", "NiGa-alloy", "Cu-clean", "Ni-clean"],
            "surface_reference_name": ["Cu-clean", "Ni-clean", "Cu-clean", "Ni-clean"],
            "E": [-9.0, -18.0, -10.0, -20.0],
            "Cu": [3, 0, 4, 0],
            "Ni": [0, 6, 0, 8],
            "Zn": [1, 0, 0, 0],
            "Ga": [0, 2, 0, 0],
        }
    )
    oxide_reservoirs = pd.DataFrame(
        {
            "modifier": ["Zn", "Ga"],
            "oxide_reference_name": ["ZnO-bulk", "Ga2O3-bulk-mp-886"],
            "oxide_energy_eV_per_formula": [-4.0, -20.0],
            "modifier_atoms_per_formula": [1.0, 2.0],
            "oxygen_atoms_per_formula": [1.0, 3.0],
            "energy_basis": ["electronic_E", "electronic_E"],
        }
    )
    result = add_surface_alloying_energy_symbolic(frame, _reservoirs(), oxide_reservoirs)

    zn_expression = result.loc[0, "surface_alloying_energy_symbolic_eV"]
    ga_expression = result.loc[1, "surface_alloying_energy_symbolic_eV"]
    assert {str(symbol) for symbol in zn_expression.free_symbols} == {"mu_O"}
    zn_mu_o = next(iter(zn_expression.free_symbols))
    ga_mu_o = next(iter(ga_expression.free_symbols))
    assert float(zn_expression.subs(zn_mu_o, 1.0)) == 5.0
    assert float(ga_expression.subs(ga_mu_o, 1.0)) == 21.0
    assert list(result.columns) == [
        *frame.columns,
        "surface_alloying_energy_symbolic_eV",
    ]

    evaluated = evaluate_symbolic_column(
        result,
        input_column="surface_alloying_energy_symbolic_eV",
        symbol="mu_O",
        value=1.0,
        output_column="surface_alloying_energy_mu_O_1_eV",
    )
    assert evaluated.loc[:1, "surface_alloying_energy_mu_O_1_eV"].tolist() == [
        5.0,
        21.0,
    ]
