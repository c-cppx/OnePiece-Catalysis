import pandas as pd
import pytest
from ase import Atoms

from onepiece.adsorption.sites import (
    add_adsorption_site_average_bader_charge,
    add_adsorption_site_columns,
    adsorption_site_from_structure,
)
from onepiece.dataframe_graph import execute_operation


def test_adsorption_site_reports_unique_metal_contacts_below_cutoff() -> None:
    atoms = Atoms(
        symbols=["Cu", "Ga", "Cu", "C", "O", "H"],
        positions=[
            (0.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
            (6.0, 0.0, 0.0),
            (1.0, 0.0, 1.5),
            (1.0, 0.0, 2.5),
            (1.0, 0.0, 3.3),
        ],
    )

    result = adsorption_site_from_structure(
        atoms, cutoff_A=2.2, metal_elements=("Cu", "Ga")
    )

    assert result["adsorption_site"] == "bridge Cu-Ga"
    assert result["adsorption_site_type"] == "bridge"
    assert result["adsorption_site_coordination"] == 2
    assert result["adsorption_site_metal_indices"] == [0, 1]
    assert result["adsorption_site_adsorbate_indices"] == [3, 4, 5]
    assert result["adsorption_site_min_distance_A"] == pytest.approx(1.8027756)


def test_adsorption_site_dataframe_operation_preserves_missing_structures() -> None:
    atoms = Atoms("CuC", positions=[(0, 0, 0), (0, 0, 2.0)])
    source = pd.DataFrame({"Name": ["bound", "missing"], "struc": [atoms, None]})

    direct = add_adsorption_site_columns(source, metal_elements=("Cu",))
    operated, audit = execute_operation(
        "structures.adsorbate_site",
        [source],
        {"cutoff_A": 2.2, "metal_elements": ["Cu"]},
    )

    assert direct.loc[0, "adsorption_site"] == "atop Cu"
    assert pd.isna(direct.loc[1, "adsorption_site"])
    assert operated.loc[0, "adsorption_site"] == "atop Cu"
    assert "adsorption_site" in audit.added_columns


def test_adsorption_site_average_bader_uses_only_contacted_metal_atoms() -> None:
    frame = pd.DataFrame(
        {
            "adsorption_site_metal_indices": [[0, 2], [0], []],
            "atomic_charges": [[0.2, -0.4, 0.6], [0.9], [0.1]],
            "charge_source_used": ["acf", "chgcar", "acf"],
        }
    )

    result = add_adsorption_site_average_bader_charge(frame)

    column = "average_adsorption_site_metal_Bader_charge_e"
    assert result.loc[0, column] == pytest.approx(0.4)
    assert pd.isna(result.loc[1, column])
    assert pd.isna(result.loc[2, column])
