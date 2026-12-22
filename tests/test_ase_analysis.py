from __future__ import annotations

import numpy as np
import pandas as pd
from ase import Atoms
from ase.build import bulk, fcc111
from ase.constraints import FixAtoms

from onepiece import apply_operation
from onepiece.ase_analysis import (
    CoordinationEnvironment,
    D3plot,
    DoscarData,
    add_alloy_element_property_descriptors,
    add_alloy_pair_descriptors,
    add_ase_analysis_descriptors,
    add_atomic_layer_count,
    add_in_plane_alloy_symmetry,
    adsorbate_orientation_angle,
    adsorbate_surface_distance_summary,
    alloy_pair_descriptors,
    centeroflayer,
    classify_adsorption_site,
    compare_structures_rmsd,
    compute_d_band_center,
    compute_d_band_filling,
    coordination_environment,
    coordination_numbers,
    detect_adsorbate_desorption,
    detect_adsorbate_dissociation,
    detect_overlapping_atoms,
    detect_unphysical_bonds,
    element_pair_distances,
    fixed_atom_indices,
    fixed_atom_summary,
    generalized_coordination_numbers,
    get_GCN,
    identify_surface_atom_indices,
    in_plane_alloy_symmetry,
    layer_count_from_size_label,
    modifier_placement_signature,
    numberofclusters,
    plot_structure_value_3d,
    reaction_path_geometry_summary,
    slab_thickness,
    summarize_charge_transfer_by_layer,
    surface_reconstruction_metrics,
    vacuum_thickness,
)


def _two_layer_square_alloy(top_symbols: str) -> Atoms:
    positions = [
        (x, y, z)
        for z in (0.0, 2.0)
        for y in (0.0, 1.0)
        for x in (0.0, 1.0)
    ]
    return Atoms(
        "Cu4" + top_symbols,
        positions=positions,
        cell=[2.0, 2.0, 10.0],
        pbc=[True, True, False],
    )


def test_in_plane_alloy_symmetry_classifies_centered_square_overlayer() -> None:
    result = in_plane_alloy_symmetry(
        _two_layer_square_alloy("ZnCuCuZn"),
        host="Cu",
        modifier="Zn",
        facet="100",
        layers=2,
    )

    assert result["overlayer_coverage"] == 0.5
    assert result["overlayer_period_x"] == 2
    assert result["overlayer_period_y"] == 2
    assert result["overlayer_primitive_area"] == 2
    assert result["overlayer_classification"] == "c(2×2) / (√2×√2)R45°"


def test_add_in_plane_alloy_symmetry_preserves_rows_and_adds_columns() -> None:
    frame = pd.DataFrame(
        {"struc": [_two_layer_square_alloy("ZnCuCuCu")]}, index=["quarter"]
    )

    result = add_in_plane_alloy_symmetry(
        frame, host="Cu", modifier="Zn", facet="100", layers=2
    )

    assert result.index.tolist() == ["quarter"]
    assert result.loc["quarter", "overlayer_classification"] == "p(2×2)"
    assert result.loc["quarter", "overlayer_pattern"].count("M") == 1


def test_in_plane_alloy_symmetry_classifies_fcc111_sqrt3_overlayer() -> None:
    a1 = np.array([3.0, 0.0, 0.0])
    a2 = np.array([1.5, 3.0 * np.sqrt(3.0) / 2.0, 0.0])
    cell = np.array([a1, a2, [0.0, 0.0, 10.0]])
    positions = []
    symbols = []
    for z, top in ((0.0, False), (2.0, True)):
        for y in range(3):
            for x in range(3):
                positions.append((x / 3.0) * a1 + (y / 3.0) * a2 + [0.0, 0.0, z])
                symbols.append("Zn" if top and x == y else "Cu")
    atoms = Atoms(symbols, positions=positions, cell=cell, pbc=[True, True, False])

    result = in_plane_alloy_symmetry(
        atoms, host="Cu", modifier="Zn", facet="111", layers=2
    )

    assert result["overlayer_coverage"] == 1 / 3
    assert result["overlayer_primitive_area"] == 3
    assert result["overlayer_classification"] == "(√3×√3)R30°"
    assert result["overlayer_rotation_60"] is True
    assert result["overlayer_rotation_120"] is True
    assert result["overlayer_rotational_class"] == "hexagonal"
    assert result["overlayer_schoenflies"] == "C6v"


def test_in_plane_alloy_symmetry_idealizes_buckled_square_layer() -> None:
    atoms = _two_layer_square_alloy("ZnCuCuCu")
    atoms.positions[4:, :2] += np.array(
        [[0.12, -0.08], [-0.09, 0.06], [0.07, 0.11], [-0.11, -0.07]]
    )
    atoms.positions[4:, 2] += np.array([-0.22, 0.16, -0.08, 0.19])

    result = in_plane_alloy_symmetry(
        atoms, host="Cu", modifier="Zn", facet="100", layers=2
    )

    assert result["overlayer_pattern"].count("M") == 1
    assert result["overlayer_rotation_90"] is True
    assert result["overlayer_rotational_class"] == "fourfold"
    assert result["overlayer_schoenflies"] == "C4v"
    assert result["overlayer_idealization_rmsd"] > 0.0


def test_in_plane_alloy_symmetry_distinguishes_trigonal_from_hexagonal() -> None:
    a1 = np.array([3.0, 0.0, 0.0])
    a2 = np.array([1.5, 3.0 * np.sqrt(3.0) / 2.0, 0.0])
    positions = []
    symbols = []
    modifiers = {(0, 0), (1, 0), (0, 1)}
    distortions = np.array(
        [
            [0.04, -0.07], [-0.08, 0.03], [0.06, 0.08],
            [-0.05, -0.04], [0.09, -0.02], [-0.03, 0.06],
            [0.07, 0.01], [-0.06, -0.08], [0.02, 0.05],
        ]
    )
    for z, top in ((0.0, False), (2.0, True)):
        for y in range(3):
            for x in range(3):
                position = (x / 3.0) * a1 + (y / 3.0) * a2 + [0.0, 0.0, z]
                if top:
                    position[:2] += distortions[3 * y + x]
                    position[2] += 0.12 * ((x + 2 * y) % 3 - 1)
                positions.append(position)
                symbols.append("Zn" if top and (x, y) in modifiers else "Cu")
    atoms = Atoms(
        symbols,
        positions=positions,
        cell=[a1, a2, [0.0, 0.0, 10.0]],
        pbc=[True, True, False],
    )

    result = in_plane_alloy_symmetry(
        atoms, host="Cu", modifier="Zn", facet="111", layers=2
    )

    assert result["overlayer_rotation_60"] is False
    assert result["overlayer_rotation_120"] is True
    assert result["overlayer_rotational_class"] == "trigonal"
    assert result["overlayer_schoenflies"] == "C3v"
    assert result["overlayer_idealization_max_displacement"] > 0.0


def test_in_plane_alloy_symmetry_wrapper_reuses_size_label_layer_count() -> None:
    atoms = _two_layer_square_alloy("ZnCuCuZn")
    atoms.positions[4:, 2] += np.array([0.0, 0.1, 0.2, 0.3])
    frame = pd.DataFrame(
        {
            "Name": ["Cu-slabs-100-Zn-surface-2x2x2-2"],
            "Path": ["/calc/Cu/slabs/100/Zn-surface/2x2x2/2"],
            "natoms": [8],
            "struc": [atoms],
        }
    )

    result = add_in_plane_alloy_symmetry(
        frame, host="Cu", modifier="Zn", facet="100"
    )

    assert result.loc[0, "overlayer_top_layer_count"] == 4
    assert result.loc[0, "overlayer_classification"] == "c(2×2) / (√2×√2)R45°"


def test_in_plane_alloy_symmetry_derives_generalized_wood_notation() -> None:
    positions = []
    symbols = []
    for z, top in ((0.0, False), (2.0, True)):
        for y in range(4):
            for x in range(4):
                positions.append((float(x), float(y), z))
                symbols.append("Cu" if not top or x == y else "Ga")
    atoms = Atoms(
        symbols,
        positions=positions,
        cell=[4.0, 4.0, 10.0],
        pbc=[True, True, False],
    )

    result = in_plane_alloy_symmetry(
        atoms, host="Cu", modifier="Ga", facet="100", layers=2
    )

    assert result["overlayer_coverage"] == 0.75
    assert result["overlayer_wood_notation"] == "(√2×2√2)R45°"
    assert result["overlayer_classification"] == "(√2×2√2)R45°"


def test_in_plane_alloy_symmetry_classifies_centered_three_site_square_cell() -> None:
    positions = []
    symbols = []
    for z, top in ((0.0, False), (2.0, True)):
        for y in range(3):
            for x in range(3):
                positions.append((float(x), float(y), z))
                symbols.append("Ga" if top and x == y else "Cu")
    atoms = Atoms(
        symbols,
        positions=positions,
        cell=[3.0, 3.0, 10.0],
        pbc=[True, True, False],
    )

    result = in_plane_alloy_symmetry(
        atoms, host="Cu", modifier="Ga", facet="100", layers=2
    )

    assert result["overlayer_translation_matrix"] == "[[-1,-1],[1,-2]]"
    assert result["overlayer_wood_notation"] == "c(√2×3√2)R45°"
    assert result["overlayer_classification"] == "c(√2×3√2)R45°"


def test_in_plane_alloy_symmetry_normalizes_hexagonal_rotation_domain() -> None:
    positions = []
    symbols = []
    for z, top in ((0.0, False), (2.0, True)):
        for y in range(4):
            for x in range(4):
                positions.append((x + 0.5 * y, np.sqrt(3.0) * y / 2.0, z))
                symbols.append("Zn" if top and (x, y) in {(0, 0), (2, 2)} else "Cu")
    atoms = Atoms(
        symbols,
        positions=positions,
        cell=[[4.0, 0.0, 0.0], [2.0, 2.0 * np.sqrt(3.0), 0.0], [0, 0, 10]],
        pbc=[True, True, False],
    )

    result = in_plane_alloy_symmetry(
        atoms, host="Cu", modifier="Zn", facet="111", layers=2
    )

    assert result["overlayer_primitive_area"] == 8
    assert result["overlayer_wood_notation"] == "p(2×4)"


def test_size_label_layer_count_requires_unambiguous_atom_count_match() -> None:
    structure = Atoms("Cu16", positions=[(0.0, 0.0, float(index)) for index in range(16)])

    assert layer_count_from_size_label(
        name="Cu-slabs-111-Zn-surface-2x2x4-1",
        path="/calc/Cu/slabs/111/Zn-surface/2x2x4/1",
        atom_count=16,
        structure=structure,
    ) == 4
    assert layer_count_from_size_label(
        name="Cu-slabs-111-Zn-surface-2x2x4-1",
        path="/calc/Cu/slabs/111/Zn-surface/2x2x4/1",
        atom_count=17,
        structure=structure,
    ) is None
    assert layer_count_from_size_label(
        name="Cu-2x2x4",
        path="/conflicting/4x2x2",
        atom_count=16,
        structure=structure,
    ) is None


def test_atomic_layer_count_uses_label_fast_path_before_kneed(monkeypatch) -> None:
    structure = Atoms("Cu16", positions=[(0.0, 0.0, float(index)) for index in range(16)])
    frame = pd.DataFrame(
        {
            "Name": ["Cu-slabs-111-Zn-surface-2x2x4-1"],
            "Path": ["/calc/Cu/slabs/111/Zn-surface/2x2x4/1"],
            "natoms": [16],
            "struc": [structure],
        }
    )

    def unexpected_fallback(*_args, **_kwargs):
        raise AssertionError("KneeLocator fallback should not run")

    monkeypatch.setattr("onepiece.ase_analysis.centeroflayer", unexpected_fallback)
    result = add_atomic_layer_count(frame)

    assert result["layer_count"].tolist() == [4.0]


def _surface() -> Atoms:
    return Atoms(
        "Cu4",
        positions=[
            (0.0, 0.0, 0.0),
            (2.5, 0.0, 0.0),
            (0.0, 0.0, 2.0),
            (2.5, 2.5, 2.0),
        ],
        cell=[8.0, 8.0, 12.0],
        pbc=[False, False, False],
    )


def _adsorbed() -> Atoms:
    slab = _surface().copy()
    adsorbate = Atoms(
        "CO",
        positions=[
            (0.0, 0.0, 3.15),
            (0.0, 0.0, 4.30),
        ],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    return slab + adsorbate


def _cuzn_alloy() -> Atoms:
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 1, 1))
    atoms[0].symbol = "Zn"
    atoms[1].symbol = "Zn"
    return atoms


def test_layer_coordination_and_site_descriptors() -> None:
    slab = _surface()
    ads = _adsorbed()

    layers, layer_count, _centers = centeroflayer(slab, layers=2)
    assert layer_count == 2
    assert layers.tolist() == [0, 0, 1, 1]
    assert identify_surface_atom_indices(slab) == []
    assert np.isclose(slab_thickness(slab), 2.0)
    assert np.isclose(vacuum_thickness(slab), 10.0)

    coordination = coordination_numbers(slab)
    gcn = generalized_coordination_numbers(slab, max_coordination=4.0)
    assert coordination.shape == (4,)
    assert np.all(coordination >= 0)
    assert np.any(coordination > 0)
    assert np.all(gcn >= 0.0)

    distance_summary = adsorbate_surface_distance_summary(ads, slab)
    assert distance_summary["adsorbate_surface_bond_count"] >= 1.0
    assert distance_summary["min_adsorbate_surface_distance"] < 1.3
    assert classify_adsorption_site(ads, slab) == "unknown"
    assert np.isclose(adsorbate_orientation_angle(ads, slab), 0.0)


def test_add_atomic_layer_count_preserves_invalid_rows() -> None:
    frame = pd.DataFrame(
        {
            "custom_structure": [
                Atoms(
                    "Cu16",
                    positions=[
                        (float(index % 4), 0.0, z)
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
                "unreadable",
            ],
            "value": [1, 2, 3],
        }
    )

    result = add_atomic_layer_count(
        frame,
        structure_column="custom_structure",
        output_column="slab_layers",
        tolerance=0.75,
    )

    assert result["slab_layers"].iloc[0] == 4.0
    assert result["slab_layers"].iloc[1:].isna().all()
    assert result["value"].tolist() == [1, 2, 3]


def test_kneed_layer_count_uses_elbow_without_an_alternative_fallback() -> None:
    assert numberofclusters([0.0, 0.0, 2.0, 2.0]) is None
    slab = fcc111("Cu", size=(2, 2, 4), vacuum=8.0)
    assignments, layers, centers = centeroflayer(slab)
    assert layers == 0
    assert assignments.size == 0
    assert centers.shape == (0, 1)


def test_kneed_layer_count_does_not_override_elbow_with_zero_sse() -> None:
    positions = [
        8.0,
        8.0,
        8.0,
        8.0,
        9.832299,
        9.832299,
        9.832299,
        9.832299,
        11.660370,
        11.660374,
        11.660374,
        11.660379,
        13.450322,
        13.475480,
        13.475480,
        13.583860,
    ]

    assert numberofclusters(positions) == 4


def test_kneed_layer_count_accepts_a_wider_manual_cluster_scan() -> None:
    positions = [
        center + (0.0 if layer < 3 else (atom % (layer + 2)) * 0.0005)
        for layer, center in enumerate(
            [8.0, 10.11541, 12.23082, 14.33793, 16.447, 18.545]
        )
        for atom in range(16)
    ]
    positions[-1] += 0.179

    assert numberofclusters(positions, max_clusters=7) == 3
    assert numberofclusters(positions, max_clusters=12) == 6


def test_fixed_atom_summary_counts_fixatoms_by_z_layer() -> None:
    slab = Atoms(
        "Cu6",
        positions=[
            (0.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
            (0.0, 0.0, 1.8),
            (2.0, 0.0, 1.8),
            (0.0, 0.0, 3.6),
            (2.0, 0.0, 3.6),
        ],
        cell=[6.0, 6.0, 12.0],
        pbc=True,
    )
    slab.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))

    summary = fixed_atom_summary(slab)

    assert fixed_atom_indices(slab) == [0, 1, 2, 3]
    assert bool(summary["has_fixatoms_constraint"]) is True
    assert bool(summary["has_fixed_atoms"]) is True
    assert np.isclose(summary["fixed_atom_count"], 4.0)
    assert np.isclose(summary["fixed_atom_fraction"], 4.0 / 6.0)
    assert summary["fixed_atom_indices"] == [0, 1, 2, 3]
    assert np.isnan(summary["atomic_z_layer_count"])
    assert summary["atomic_z_layer_sizes"] == []
    assert np.isnan(summary["fixed_z_layer_count"])
    assert summary["fixed_z_layer_indices_from_bottom"] == []
    assert summary["fixed_z_layer_atom_counts"] == []
    assert np.isnan(summary["bottom_fixed_z_layer_count"])
    assert np.isnan(summary["relaxed_z_layer_count"])


def test_coordination_environment_reuses_packed_graph_for_large_clusters() -> None:
    cluster = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((3, 3, 3))
    cluster.pbc = False
    cluster.cell = cluster.cell * 1.5

    environment = coordination_environment(cluster)

    assert isinstance(environment, CoordinationEnvironment)
    assert environment.natoms == len(cluster)
    assert environment.indptr.shape == (len(cluster) + 1,)
    assert environment.indices.ndim == 1
    assert environment.coordination.shape == (len(cluster),)
    assert environment.indices.dtype == np.int32
    assert environment.coordination.dtype == np.int32

    coordination_from_environment = coordination_numbers(environment)
    coordination_from_atoms = coordination_numbers(cluster)
    gcn_from_environment = generalized_coordination_numbers(environment)
    gcn_from_atoms = generalized_coordination_numbers(cluster)

    np.testing.assert_allclose(coordination_from_environment, coordination_from_atoms)
    np.testing.assert_allclose(gcn_from_environment, gcn_from_atoms)
    assert np.isfinite(gcn_from_environment).all()
    assert float(np.mean(coordination_from_environment)) > 0.0


def test_explicit_first_shell_cutoff_keeps_fcc_gcn_below_twelve() -> None:
    cluster = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((3, 3, 3))
    cluster.pbc = False
    cluster.cell = cluster.cell * 1.5

    environment = coordination_environment(cluster, cutoff=3.0)
    coordination = coordination_numbers(environment)
    gcn = generalized_coordination_numbers(environment)

    assert np.nanmax(coordination) <= 12.0
    assert np.nanmax(gcn) <= 12.0
    assert np.nanmax(coordination) == 12.0


def test_alloy_pair_descriptors_compare_neighbor_definitions() -> None:
    atoms = _cuzn_alloy()
    distances = element_pair_distances(atoms, "Zn")

    descriptors = alloy_pair_descriptors(atoms, host="Cu", modifier="Zn")

    assert distances.shape == (1,)
    assert descriptors["structure_modifier_count"] == 2
    assert descriptors["modifier_modifier_pair_capacity"] == 1
    assert descriptors["modifier_modifier_pair_count_natural"] == 1
    assert descriptors["modifier_modifier_pair_count_host_nn"] == 1
    assert descriptors["modifier_modifier_pair_count_natural_valid"] is True
    assert np.isclose(descriptors["modifier_modifier_min_distance_A"], distances[0])
    assert np.isfinite(descriptors["host_nn_distance_cutoff_A"])
    assert np.isfinite(descriptors["modifier_replaced_site_gcn_mean"])
    assert descriptors["modifier_replaced_site_gcn_min"] <= descriptors["modifier_replaced_site_gcn_mean"]
    assert descriptors["modifier_replaced_site_gcn_mean"] <= descriptors["modifier_replaced_site_gcn_max"]


def test_modifier_replaced_site_gcn_tracks_surface_coordination() -> None:
    bulk_atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((3, 3, 3))
    bulk_atoms[len(bulk_atoms) // 2].symbol = "Zn"
    slab = fcc111("Cu", size=(3, 3, 4), a=3.6, vacuum=8.0, periodic=True)
    slab.positions[:, 2] += np.tile(np.linspace(-0.02, 0.02, 9), 4)
    top_index = int(np.argmax(slab.positions[:, 2]))
    slab[top_index].symbol = "Zn"

    bulk_descriptors = alloy_pair_descriptors(bulk_atoms, host="Cu", modifier="Zn")
    slab_descriptors = alloy_pair_descriptors(slab, host="Cu", modifier="Zn")

    assert np.isfinite(bulk_descriptors["modifier_replaced_site_gcn_mean"])
    assert np.isfinite(slab_descriptors["modifier_replaced_site_gcn_mean"])
    assert slab_descriptors["modifier_replaced_site_gcn_mean"] < bulk_descriptors["modifier_replaced_site_gcn_mean"]
    assert slab_descriptors["modifier_replaced_site_gcn_fraction_of_bulk"] < 1.0


def test_modifier_placement_signature_groups_equivalent_surface_sites() -> None:
    slab = fcc111("Cu", size=(3, 3, 4), a=3.6, vacuum=8.0, periodic=True)
    top_indices = np.flatnonzero(np.isclose(slab.positions[:, 2], np.max(slab.positions[:, 2])))
    slab.positions[:, 2] += np.tile(np.linspace(-0.02, 0.02, 9), 4)
    lower_index = int(np.argmin(slab.positions[:, 2]))
    left = slab.copy()
    right = slab.copy()
    lower = slab.copy()
    left[int(top_indices[0])].symbol = "Zn"
    right[int(top_indices[1])].symbol = "Zn"
    lower[lower_index].symbol = "Zn"

    assert modifier_placement_signature(left, modifier="Zn") == modifier_placement_signature(right, modifier="Zn")
    assert modifier_placement_signature(left, modifier="Zn") != modifier_placement_signature(lower, modifier="Zn")


def test_add_alloy_pair_descriptors_adds_sanity_flags() -> None:
    atoms = _cuzn_alloy()
    frame = pd.DataFrame(
        {
            "Name": ["CuZn"],
            "struc": [atoms],
            "Cu": [6],
            "Zn": [2],
            "E": [-10.0],
        }
    )

    enriched = add_alloy_pair_descriptors(frame, host="Cu", modifier="Zn")
    row = enriched.iloc[0]

    assert row["alloy_descriptor_status"] == "ok"
    assert row["alloy_descriptor_structure_column"] == "struc"
    assert bool(row["alloy_descriptor_modifier_count_matches_row"]) is True
    assert bool(row["alloy_descriptor_host_count_matches_row"]) is True
    assert bool(row["alloy_descriptor_pair_counts_valid"]) is True


def test_add_alloy_pair_descriptors_flags_count_mismatch() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["CuZn"],
            "struc": [_cuzn_alloy()],
            "Cu": [6],
            "Zn": [1],
        }
    )

    enriched = add_alloy_pair_descriptors(frame, host="Cu", modifier="Zn")

    assert enriched.iloc[0]["alloy_descriptor_status"] == "ok"
    assert bool(enriched.iloc[0]["alloy_descriptor_modifier_count_matches_row"]) is False


def test_add_alloy_element_property_descriptors_uses_modifier_fraction_basis() -> None:
    frame = pd.DataFrame(
        {
            "host": ["Cu"],
            "modifier": ["Zn"],
            "analysis_modifier_fraction": [0.25],
        }
    )
    properties = {
        "test_property": {
            "label": "test property",
            "values": {"Cu": 10.0, "Zn": 14.0},
        }
    }

    enriched = add_alloy_element_property_descriptors(frame, properties)
    row = enriched.iloc[0]

    assert np.isclose(row["test_property_host"], 10.0)
    assert np.isclose(row["test_property_modifier"], 14.0)
    assert np.isclose(row["test_property_modifier_minus_host"], 4.0)
    assert np.isclose(row["test_property_absolute_mismatch"], 4.0)
    assert np.isclose(row["test_property_average"], 11.0)


def test_structure_comparison_reconstruction_and_path_summary() -> None:
    slab = _surface()
    moved = slab.copy()
    moved.positions[2, 0] += 0.2
    ads = moved + Atoms("CO", positions=[(0.0, 0.0, 3.15), (0.0, 0.0, 4.30)], cell=slab.cell, pbc=slab.pbc)

    rmsd = compare_structures_rmsd(slab, moved)
    reconstruction = surface_reconstruction_metrics(ads, slab)
    path = reaction_path_geometry_summary([_adsorbed(), ads], surface_reference=slab)

    assert rmsd > 0.0
    assert reconstruction["surface_reconstruction_rmsd"] > 0.0
    assert reconstruction["surface_reconstruction_max_displacement"] >= reconstruction["surface_reconstruction_rmsd"]
    assert path["path_image_count"] == 2.0
    assert path["path_max_rmsd_from_initial"] > 0.0


def test_dissociation_desorption_and_qc_flags() -> None:
    slab = _surface()
    dissociated = slab + Atoms(
        "H2",
        positions=[(4.5, 4.5, 6.0), (6.5, 6.5, 6.0)],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    broken = Atoms("H2", positions=[(0.0, 0.0, 0.0), (0.1, 0.0, 0.0)], cell=[8.0, 8.0, 8.0], pbc=False)

    dissociation = detect_adsorbate_dissociation(dissociated, slab)
    assert dissociation["adsorbate_is_dissociated"] is True
    assert dissociation["adsorbate_fragment_count"] == 2.0
    assert detect_adsorbate_desorption(dissociated, slab) is True

    overlap = detect_overlapping_atoms(broken)
    unphysical = detect_unphysical_bonds(broken)
    assert overlap["has_overlapping_atoms"] is True
    assert unphysical["has_unphysical_bonds"] is True


def test_d_band_and_charge_layer_summaries() -> None:
    energies = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    signal = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
    site_dos = np.stack([signal, signal, signal, signal, signal], axis=0)[np.newaxis, :, :]
    doscar = DoscarData(
        energies=energies,
        total_dos=np.array([signal]),
        integrated_total_dos=np.array([np.cumsum(signal)]),
        site_dos=site_dos,
        efermi=0.0,
        source_path="synthetic",
        orbital_columns={"dxy": 0, "dyz": 1, "dz2": 2, "dxz": 3, "dx2": 4},
    )

    center = compute_d_band_center(doscar)
    filling = compute_d_band_filling(doscar)
    layer_summary = summarize_charge_transfer_by_layer(_surface(), [0.1, 0.2, -0.1, -0.2])

    assert np.isclose(center, 0.0)
    assert 0.0 < filling < 1.0
    assert np.isnan(layer_summary["top_layer_charge_sum_e"])
    assert np.isnan(layer_summary["bottom_layer_charge_sum_e"])


def test_dataframe_descriptor_workbench_and_workflow_operation() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["Cu-211-clean", "Cu-211-clean-CO-1"],
            "struc": [_surface(), _adsorbed()],
            "Path": ["/tmp/clean", "/tmp/ads"],
            "E": [-10.0, -12.5],
            "atomic_charges": [[0.0, 0.0, 0.0, 0.0], [0.1, 0.0, -0.1, 0.0, 0.3, -0.3]],
        }
    )

    result = add_ase_analysis_descriptors(frame)
    row = result.loc[result["Name"] == "Cu-211-clean-CO-1"].iloc[0]
    assert row["adsorption_site"] == "unknown"
    assert bool(row["adsorbate_desorbed"]) is False
    assert bool(row["adsorbate_is_dissociated"]) is False
    assert row["surface_reconstruction_rmsd"] >= 0.0
    assert np.isfinite(row["mean_coordination"])

    workflow = apply_operation(
        frame,
        {
            "kind": "derive_ase_analysis_descriptors",
            "structure_column": "struc",
            "calculation_path_column": "Path",
            "include_pdos": False,
        },
    )
    workflow_row = workflow.loc[workflow["Name"] == "Cu-211-clean-CO-1"].iloc[0]
    assert workflow_row["adsorption_site"] == "unknown"


def test_plot_structure_value_3d_returns_figure_for_gcn_values() -> None:
    cluster = bulk("Cu", "fcc", a=3.6, cubic=True)
    cluster.pbc = False
    values = generalized_coordination_numbers(cluster)

    fig, ax = plot_structure_value_3d(cluster, values, "GCN test")

    assert fig is not None
    assert ax.get_title() == "GCN test"


def test_legacy_d3plot_uses_fixed_gcn_colormap_scale() -> None:
    import matplotlib.pyplot as plt

    cluster = bulk("Cu", "fcc", a=3.6, cubic=True)
    cluster.pbc = False
    values = get_GCN(cluster)
    ticks = sorted(set(values))
    positions = cluster.get_positions()

    fig, ax = D3plot(
        positions[:, 0],
        positions[:, 1],
        positions[:, 2],
        values,
        "309 Atoms Particle",
        t=ticks,
        s=650,
    )

    colorbar_axis = fig.axes[-1]
    collection = ax.collections[0]
    assert fig is not None
    assert ax.get_title() == "309 Atoms Particle"
    assert collection.get_alpha() == 1
    assert collection._depthshade is False
    np.testing.assert_allclose(fig.get_size_inches(), [6.4, 4.8])
    np.testing.assert_allclose(ax.elev, 35.264389682754654)
    assert ax.azim == 45
    assert colorbar_axis.get_ylim() == (3.0, 12.0)
    np.testing.assert_allclose(colorbar_axis.get_yticks(), ticks)
    plt.close(fig)
