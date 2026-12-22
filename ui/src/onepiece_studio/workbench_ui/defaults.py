"""Default parameter declarations shared by Studio frontends."""

from __future__ import annotations

from onepiece.ase_analysis import LAYER_COUNT_DEFAULT_PARAMETERS
from onepiece.vasp import DEFAULT_VASP_VALENCE_ELECTRONS
from onepiece.workbench_v2 import operation_guidance

APPEND_SELECTED_ROW_DEFAULT_PARAMETERS = {
    "selector_column": "Name",
    "selector_value": "",
    "column_mapping": {},
    "literal_values": {},
    "position": "end",
}

COORDINATE_MATCHED_BADER_DEFAULT_PARAMETERS = {
    "structure_column": "struc",
    "coordinates_column": "acf_coordinates_A",
    "population_column": "integrated_electron_populations",
    "source_column": "charge_source_used",
    "required_source": "acf",
    "valence_electrons": dict(DEFAULT_VASP_VALENCE_ELECTRONS),
    "column_template": "average_{element}_Bader_charge_e",
}

MATERIALIZE_ACF_DEFAULT_PARAMETERS = {
    "path_column": "Path",
    "filename": "ACF.dat",
    "coordinates_column": "acf_coordinates_A",
    "population_column": "integrated_electron_populations",
    "source_column": "charge_source_used",
}


def operation_default_parameters(operation_id: str) -> dict[str, object]:
    defaults = dict(operation_guidance(operation_id).default_parameters)
    if operation_id == "atomic_information.apply_function":
        defaults.update(
            {
                "function": "average_absolute_ni_magnetic_moment_with_zn_neighbor",
                "output_column": "average_absolute_Ni_magnetic_moment_with_Zn_neighbor_muB",
                "structure_column": "struc",
                "neighbor_cutoff_A": 3.0,
            }
        )
    elif operation_id == "structures.layer_count":
        defaults.update(LAYER_COUNT_DEFAULT_PARAMETERS)
    elif operation_id == "rows.append_selected_row":
        defaults.update(APPEND_SELECTED_ROW_DEFAULT_PARAMETERS)
    elif operation_id == "charges.element_average_bader_by_coordinates":
        defaults.update(
            {
                **COORDINATE_MATCHED_BADER_DEFAULT_PARAMETERS,
                "valence_electrons": dict(DEFAULT_VASP_VALENCE_ELECTRONS),
            }
        )
    elif operation_id == "charges.materialize_acf":
        defaults.update(MATERIALIZE_ACF_DEFAULT_PARAMETERS)
    return defaults
