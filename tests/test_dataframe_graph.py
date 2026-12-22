from __future__ import annotations

import pandas as pd
import pytest
import sympy as sp
from ase import Atoms

from onepiece.dataframe_graph import (
    column_value_counts,
    execute_operation,
    operation_catalog,
)


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {"Name": ["a/x", "b/y", "b/y"], "A": [1.0, 2.0, 2.0], "B": [10.0, 20.0, 20.0], "group": ["x", "y", "y"]}
    )


def test_catalog_is_domain_agnostic_and_complete() -> None:
    catalog = operation_catalog()
    assert len(catalog) >= 20
    assert "columns.calculate" in catalog
    assert "frames.merge" in catalog
    assert catalog["structures.element_average_gcn"] == (
        "Calculate average GCN by element"
    )
    assert catalog["charges.element_average_bader"] == (
        "Calculate average Bader charge by element"
    )
    assert catalog["magnetism.element_average"] == (
        "Calculate average magnetization by element"
    )
    assert catalog["rows.filter_gas_phases"] == "Filter gas phases"
    assert catalog["thermochemistry.adsorption_free_energy"] == (
        "Calculate adsorption free energy"
    )
    assert catalog["adsorption.natoms"] == "Count adsorbate atoms"
    assert catalog["thermochemistry.gas_free_energy"] == "Calculate gas free energy"
    assert catalog["phase.h2_h2o_temperature_regions"] == (
        "Create p(H2)/p(H2O) vs T phase regions"
    )


def test_phase_region_operation_returns_long_form_stable_grid() -> None:
    source = pd.DataFrame(
        {
            "Name": ["clean", "Zn alloy"],
            "Free_G": [sp.Integer(0), sp.Float(-0.1)],
            "coefficient": [0.0, -1.0],
        }
    )

    result, audit = execute_operation(
        "phase.h2_h2o_temperature_regions",
        [source],
        {
            "expression_column": "Free_G",
            "pressure_coefficient_column": "coefficient",
            "ratio_log10_bounds": [-4.0, 4.0],
            "ratio_points": 3,
            "temperature_bounds_k": [500.0, 600.0],
            "temperature_points": 2,
        },
    )

    assert len(result) == 6
    assert {"temperature_K", "p_H2_over_p_H2O", "stable_phase"}.issubset(result.columns)
    assert audit.input_rows == (2,)
    assert audit.output_rows == 6


def test_filter_gas_phases_changes_rows_but_adds_no_columns() -> None:
    source = pd.DataFrame(
        {
            "Name": ["gasphases-H2", "Cu-slabs-111-clean-2x2x4"],
            "Path": ["/calc/gasphases/H2", "/calc/slabs/111/clean"],
            "E": [-7.0, -20.0],
        }
    )

    result, audit = execute_operation("rows.filter_gas_phases", [source], {})

    assert result["Name"].tolist() == ["gasphases-H2"]
    assert tuple(result.columns) == tuple(source.columns)
    assert audit.output_rows == 1
    assert audit.added_columns == ()


def test_adsorption_and_gas_free_energy_add_only_free_g() -> None:
    adsorption = pd.DataFrame({"E": [-10.0], "S_vib": [0.002]})
    gas = pd.DataFrame(
        {
            "E": [-10.0],
            "S_trans": [0.001],
            "S_rot": [0.002],
            "S_vib": [0.003],
        }
    )

    adsorption_result, adsorption_audit = execute_operation(
        "thermochemistry.adsorption_free_energy", [adsorption], {}
    )
    gas_result, gas_audit = execute_operation(
        "thermochemistry.gas_free_energy", [gas], {}
    )

    import sympy as sp

    temperature = sp.Symbol("T")
    assert float(adsorption_result.loc[0, "Free_G"].subs(temperature, 100.0)) == pytest.approx(-10.2)
    assert float(gas_result.loc[0, "Free_G"].subs(temperature, 100.0)) == pytest.approx(-10.6)
    assert adsorption_audit.added_columns == ("Free_G",)
    assert gas_audit.added_columns == ("Free_G",)


@pytest.mark.parametrize(
    "operation",
    (
        "thermochemistry.adsorption_free_energy",
        "thermochemistry.gas_free_energy",
    ),
)
def test_free_energy_requires_explicit_overwrite(operation: str) -> None:
    frame = pd.DataFrame(
        {
            "E": [-1.0],
            "S_vib": [0.0],
            "S_trans": [0.0],
            "S_rot": [0.0],
            "Free_G": ["existing"],
        }
    )

    with pytest.raises(ValueError, match="already exists"):
        execute_operation(operation, [frame], {})

    result, audit = execute_operation(operation, [frame], {"overwrite": True})
    assert str(result.loc[0, "Free_G"]) == "-1.00000000000000"
    assert audit.added_columns == ()
    assert audit.modified_columns == ("Free_G",)


def test_solid_free_energy_can_explicitly_use_zero_for_missing_entropy() -> None:
    result, _audit = execute_operation(
        "thermochemistry.adsorption_free_energy",
        [pd.DataFrame({"E": [-3.0], "S_vib": [None]})],
        {"missing_entropy_policy": "zero"},
    )

    assert str(result.loc[0, "Free_G"]) == "-3.00000000000000"


def test_saved_graph_operation_is_a_provenance_passthrough() -> None:
    source = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})

    result, audit = execute_operation(
        "view.saved_graph",
        [source],
        {"graph_type": "xy", "config": {"series": []}},
    )

    pd.testing.assert_frame_equal(result, source)
    assert result is not source
    assert audit.added_columns == ()
    assert audit.modified_columns == ()


def test_elemental_information_uses_individual_rows_from_multiple_frames() -> None:
    temperature = sp.Symbol("T")
    solids = pd.DataFrame(
        {
            "Name": ["Cu-bulk-small"],
            "Path": ["/calc/Cu/bulk/small"],
            "E": [-8.0],
            "Free_G": [sp.Float(-8) - temperature],
            "natoms": [4],
            "Cu": [4],
            "label": ["discard me"],
            "struc": [Atoms("Cu4")],
        }
    )
    gases = pd.DataFrame(
        {
            "Name": ["gasphases-H2", "gasphases-H2O"],
            "Path": ["/calc/gasphases/H2", "/calc/gasphases/H2O"],
            "E": [-8.0, -14.0],
            "Free_G": [
                sp.Float(-8) - temperature,
                sp.Float(-14) - 2 * temperature,
            ],
            "natoms": [2, 3],
            "H": [2, 2],
            "O": [0, 1],
            "label": ["discard me", "discard me"],
        }
    )

    result, audit = execute_operation(
        "references.elemental_energies",
        [solids, gases],
        {
            "metals": ["Cu"],
            "element_rules": {
                "Cu": {
                    "operation": "divide_smallest_bulk",
                    "element": "Cu",
                    "divisor": 4,
                },
                "O": {
                    "operation": "subtract_named",
                    "minuend": "gasphases-H2O",
                    "subtrahend": "gasphases-H2",
                },
            },
        },
    )

    assert result["Name"].tolist() == ["Cu", "O"]
    assert set(result.columns) == {"Name", "E", "Free_G", "natoms", "Cu", "H", "O"}
    assert result.set_index("Name").loc["Cu", "E"] == pytest.approx(-2.0)
    assert result.set_index("Name").loc["O", "E"] == pytest.approx(-6.0)
    assert sp.simplify(result.set_index("Name").loc["O", "Free_G"] - (-6 - temperature)) == 0
    assert audit.input_rows == (1, 2)
    assert audit.output_rows == 2


def test_column_value_counts_groups_tail_and_preserves_dataframe() -> None:
    frame = pd.DataFrame(
        {
            "category": ["Cu", "Cu", "Ni", "Zn", "Ga", None],
            "unhashable": [[1, 2], [1, 2], {"site": "top"}, None, None, None],
        }
    )
    original = frame.copy(deep=True)

    counts = column_value_counts(frame, 0, top_n=3, include_missing=True)
    unhashable = column_value_counts(frame, 1, top_n=10, include_missing=True)

    assert counts["value"].tolist() == ["Cu", "Ni", "Other"]
    assert counts["count"].tolist() == [2, 1, 3]
    assert counts["percentage"].sum() == pytest.approx(100.0)
    assert unhashable.set_index("value").loc["Missing", "count"] == 3
    assert unhashable.set_index("value").loc["[1, 2]", "count"] == 2
    pd.testing.assert_frame_equal(frame, original)


def test_column_value_counts_can_exclude_missing_values() -> None:
    frame = pd.DataFrame({"category": ["Cu", None, "Cu", pd.NA]})

    counts = column_value_counts(frame, 0, include_missing=False)

    assert counts.to_dict("records") == [
        {"value": "Cu", "count": 2, "percentage": 100.0}
    ]


def test_calculate_columns_reports_dataframe_changes(frame: pd.DataFrame) -> None:
    result, audit = execute_operation(
        "columns.calculate", [frame], {"expressions": {"C": "A + B"}}
    )
    assert result["C"].tolist() == [11.0, 22.0, 22.0]
    assert audit.input_rows == (3,)
    assert audit.output_rows == 3
    assert audit.added_columns == ("C",)


def test_layer_count_operation_uses_selected_structure_and_output_columns() -> None:
    structures = pd.DataFrame(
        {
            "Name": ["Cu-111-2x2x4", "unreadable"],
            "Path": ["/tmp/Cu-111-2x2x4", "/tmp/unreadable"],
            "natoms": [16, 0],
            "object_from_parser": [
                Atoms(
                    "Cu16",
                    positions=[
                        (float(index), 0.0, z)
                        for z_values in (
                            [8.0] * 4,
                            [9.832299] * 4,
                            [11.660370, 11.660374, 11.660374, 11.660379],
                            [13.450322, 13.475480, 13.475480, 13.583860],
                        )
                        for index, z in enumerate(z_values)
                    ],
                ),
                None,
            ]
        }
    )

    result, audit = execute_operation(
        "structures.layer_count",
        [structures],
        {
            "structure_column": "object_from_parser",
            "output_column": "layers",
            "axis": 2,
            "tolerance": 0.75,
        },
    )

    assert result["layers"].iloc[0] == 4.0
    assert pd.isna(result["layers"].iloc[1])
    assert audit.added_columns == ("layers",)


def test_layer_count_operation_reports_row_progress() -> None:
    progress: list[tuple[int, int]] = []
    frame = pd.DataFrame(
        {
            "struc": [
                Atoms("Cu2", positions=[(0, 0, 0), (0, 0, 2)]),
                None,
                Atoms("Cu", positions=[(0, 0, 0)]),
            ]
        }
    )

    execute_operation(
        "structures.layer_count",
        [frame],
        {},
        progress_callback=lambda processed, total: progress.append((processed, total)),
    )

    assert progress == [(0, 3), (1, 3), (2, 3), (3, 3)]


def test_element_average_gcn_operation_adds_one_column_per_element() -> None:
    atoms = Atoms(
        "Cu2Zn",
        positions=[(0.0, 0.0, 0.0), (2.4, 0.0, 0.0), (1.2, 2.0, 0.0)],
    )
    frame = pd.DataFrame({"Name": ["alloy", "unreadable"], "struc": [atoms, None]})
    progress: list[tuple[int, int]] = []

    result, audit = execute_operation(
        "structures.element_average_gcn",
        [frame],
        {"structure_column": "struc", "cutoff": 3.0},
        progress_callback=lambda processed, total: progress.append((processed, total)),
    )

    assert audit.added_columns == ("average_Cu_GCN", "average_Zn_GCN")
    assert result.loc[0, "average_Cu_GCN"] == pytest.approx(1.0 / 3.0)
    assert result.loc[0, "average_Zn_GCN"] == pytest.approx(1.0 / 3.0)
    assert pd.isna(result.loc[1, "average_Cu_GCN"])
    assert pd.isna(result.loc[1, "average_Zn_GCN"])
    assert progress == [(0, 2), (1, 2), (2, 2), (2, 2)]


def test_element_average_bader_operation_uses_only_acf_populations() -> None:
    atoms = Atoms(
        "Cu2Zn",
        positions=[(0.0, 0.0, 0.0), (2.4, 0.0, 0.0), (1.2, 2.0, 0.0)],
    )
    frame = pd.DataFrame(
        {
            "struc": [atoms, atoms],
            "integrated_electron_populations": [
                [10.8, 11.2, 11.5],
                [10.0, 10.0, 10.0],
            ],
            "charge_source_used": ["acf", "chgcar"],
        }
    )

    result, audit = execute_operation(
        "charges.element_average_bader",
        [frame],
        {},
    )

    assert audit.added_columns == (
        "average_Cu_Bader_charge_e",
        "average_Zn_Bader_charge_e",
    )
    assert result.loc[0, "average_Cu_Bader_charge_e"] == pytest.approx(0.0)
    assert result.loc[0, "average_Zn_Bader_charge_e"] == pytest.approx(0.5)
    assert pd.isna(result.loc[1, "average_Cu_Bader_charge_e"])
    assert pd.isna(result.loc[1, "average_Zn_Bader_charge_e"])


def test_coordinate_matched_bader_operation_uses_nearest_ase_element() -> None:
    atoms = Atoms(
        "CuGa",
        positions=[(0.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
        cell=(8.0, 8.0, 8.0),
        pbc=True,
    )
    frame = pd.DataFrame(
        {
            "struc": [atoms],
            "acf_coordinates_A": [[[2.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
            "integrated_electron_populations": [[2.5, 10.8]],
            "charge_source_used": ["acf"],
        }
    )

    result, _ = execute_operation(
        "charges.element_average_bader_by_coordinates",
        [frame],
        {"valence_electrons": {"Cu": 11.0, "Ga": 3.0}},
    )

    assert result.loc[0, "average_Cu_Bader_charge_e"] == pytest.approx(0.2)
    assert result.loc[0, "average_Ga_Bader_charge_e"] == pytest.approx(0.5)
    assert result.loc[0, "bader_coordinate_max_delta_A"] == pytest.approx(0.0)


def test_element_average_magnetization_adds_only_present_elements() -> None:
    atoms = Atoms(
        "Ni2Ga",
        positions=[(0.0, 0.0, 0.0), (2.4, 0.0, 0.0), (1.2, 2.0, 0.0)],
    )
    atoms.set_initial_magnetic_moments([1.2, 0.8, 0.3])

    result, audit = execute_operation(
        "magnetism.element_average",
        [pd.DataFrame({"struc": [atoms]})],
        {},
    )

    assert audit.added_columns == (
        "average_Ga_magnetic_moment_muB",
        "average_Ni_magnetic_moment_muB",
    )
    assert result.loc[0, "average_Ni_magnetic_moment_muB"] == pytest.approx(1.0)
    assert result.loc[0, "average_Ga_magnetic_moment_muB"] == pytest.approx(0.3)


def test_layer_count_operation_forwards_manual_knee_and_kmeans_options() -> None:
    z_positions = [
        center + (0.0 if layer < 3 else (atom % (layer + 2)) * 0.0005)
        for layer, center in enumerate(
            [8.0, 10.11541, 12.23082, 14.33793, 16.447, 18.545]
        )
        for atom in range(16)
    ]
    z_positions[-1] += 0.179
    frame = pd.DataFrame(
        {
            "struc": [
                Atoms(
                    f"Cu{len(z_positions)}",
                    positions=[(float(index), 0.0, z) for index, z in enumerate(z_positions)],
                )
            ]
        }
    )

    result, _audit = execute_operation(
        "structures.layer_count",
        [frame],
        {
            "max_clusters": 12,
            "knee_sensitivity": 1.0,
            "kmeans_init": "random",
            "kmeans_n_init": 10,
            "kmeans_max_iter": 300,
            "random_state": 42,
            "kmeans_algorithm": "elkan",
        },
    )

    assert result["layer_count"].iloc[0] == 6.0


def test_filter_rename_extract_and_duplicates_are_generic(frame: pd.DataFrame) -> None:
    filtered, audit = execute_operation("rows.filter", [frame], {"expression": "A > 1"})
    assert len(filtered) == 2 and audit.output_rows == 2
    renamed, _ = execute_operation("columns.rename", [frame], {"mapping": {"A": "energy"}})
    assert "energy" in renamed
    extracted, _ = execute_operation(
        "strings.extract", [frame], {"source": "Name", "target": "suffix", "separator": "/", "part": 1}
    )
    assert extracted["suffix"].tolist() == ["x", "y", "y"]
    unique, _ = execute_operation("rows.drop_duplicates", [frame], {"subset": ["Name"]})
    assert len(unique) == 2


def test_merge_accepts_two_arbitrary_dataframes(frame: pd.DataFrame) -> None:
    references = pd.DataFrame({"group": ["x", "y"], "reference": [-1.0, -2.0]})
    result, audit = execute_operation(
        "frames.merge", [frame, references], {"on": ["group"], "validate": "many_to_one"}
    )
    assert result["reference"].tolist() == [-1.0, -2.0, -2.0]
    assert audit.input_rows == (3, 2)


def test_operation_results_silently_drop_columns_containing_only_missing_values() -> None:
    source = pd.DataFrame({"id": [1, 2], "empty": [pd.NA, float("nan")]})

    result, audit = execute_operation("columns.rename", [source], {"mapping": {}})

    assert list(result.columns) == ["id"]
    assert audit.removed_columns == ("empty",)


def test_concat_accepts_different_columns_and_keeps_the_outer_union() -> None:
    left = pd.DataFrame({"id": [1], "left_value": [10]})
    right = pd.DataFrame({"id": [2], "right_value": [20]})

    result, _ = execute_operation("frames.concat", [left, right], {})

    assert list(result.columns) == ["id", "left_value", "right_value"]
    assert result.loc[0, "left_value"] == 10
    assert result.loc[1, "right_value"] == 20


def test_zero_entropy_policy_accepts_column_removed_as_entirely_missing() -> None:
    source = pd.DataFrame({"E": [-1.0, -2.0]})

    result, _ = execute_operation(
        "thermochemistry.adsorption_free_energy",
        [source],
        {
            "entropy_column": "S_vib",
            "missing_entropy_policy": "zero",
        },
    )

    assert [float(value) for value in result["Free_G"]] == [-1.0, -2.0]


def test_python_function_requires_and_returns_dataframe(frame: pd.DataFrame) -> None:
    result, _ = execute_operation(
        "python.function",
        [frame],
        {"code": "def transform(df):\n    return df.assign(C=df['A'] + df['B'])"},
    )
    assert "C" in result
    with pytest.raises(ValueError, match="define transform"):
        execute_operation("python.function", [frame], {"code": "x = 1"})
