import numpy as np
import pandas as pd
from ase import Atoms

from onepiece.phase_diagrams import (
    filter_comparable_surface_alloy_rows,
    materialize_surface_alloy_coverage_columns,
    surface_alloy_comparability_rules_for_preset,
)
from onepiece.step_edge import step_edge_occupancy


def slab(outside=False):
    return Atoms('GaCuCuGa' if outside else 'GaGaCuCu',
                 positions=[[0, 0, 3], [1, 0, 2.9], [0, 1, 2], [1, 1, 1.9]],
                 cell=[3, 3, 8], pbc=[True, True, False])


def test_top_row_exclusive_and_rotation_invariant():
    for outside in (False, True):
        atoms = slab(outside)
        first = step_edge_occupancy(atoms, modifier='Ga', capacity=2)
        atoms.rotate(37, 'y', rotate_cell=True)
        rotated = step_edge_occupancy(atoms, modifier='Ga', capacity=2)
        assert first['step_edge_modifier_outside_count'] == int(outside)
        assert rotated['step_edge_geometry_status'] == first['step_edge_geometry_status']
        assert np.isclose(rotated['step_edge_row_gap_A'], first['step_edge_row_gap_A'])


def test_missing_and_ambiguous_are_not_valid():
    assert step_edge_occupancy(None, modifier='Ga', capacity=2)['step_edge_geometry_status'] == 'missing_structure'
    atoms = slab()
    atoms.positions[2, 2] = 2.9
    assert step_edge_occupancy(atoms, modifier='Ga', capacity=2)['step_edge_geometry_status'] == 'ambiguous_row_boundary'


def test_csv_empty_geometry_columns_can_be_reaudited_without_dtype_failure():
    frame = pd.DataFrame([dict(Path='/calc/Cu/slabs/211/Ga-surface/2x3x4/2',
                               Cu=2, Ga=2, struc=slab(),
                               step_edge_outside_modifier_indices=np.nan)])
    result = materialize_surface_alloy_coverage_columns(frame, host='Cu', modifier='Ga', hkl='211')
    assert result.loc[0, 'step_edge_outside_modifier_indices'] == ''
    assert result.loc[0, 'step_edge_geometry_status'] == 'valid'


def test_minimal_curation_cannot_bypass_geometry_or_trust_stale_counts():
    frame = pd.DataFrame([
        dict(Name=f'alloy-{i}', Path=f'/calc/Cu/slabs/211/Ga-surface/2x3x4/2/{variant}',
             E=-20, fmax=0.001, has_outcar=True, has_contcar=True, Cu=2, Ga=2,
             struc=atoms, structure_modifier_count=2, modifier_top_layer_count=2)
        for i, (variant, atoms) in enumerate([('a', slab()), ('b', slab(True)), ('c', None)])
    ])
    frame = materialize_surface_alloy_coverage_columns(frame, host='Cu', modifier='Ga', hkl='211')
    assert frame.loc[1, 'modifier_top_layer_count'] == 1
    assert np.isnan(frame.loc[2, 'modifier_top_layer_count'])
    kept, audit = filter_comparable_surface_alloy_rows(
        frame, host='Cu', modifier='Ga', hkl='211',
        rules=surface_alloy_comparability_rules_for_preset('minimal'))
    assert kept.Name.tolist() == ['alloy-0']
    assert '211_top_row_modifier_outside_top_row' in audit.iloc[1].drop_reasons
    assert '211_top_row_missing_structure' in audit.iloc[2].drop_reasons
