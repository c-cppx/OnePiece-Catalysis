"""Validate exclusive occupation of the uppermost row of an fcc(211) slab.

Only materialized ASE structures are inspected. The declared step-row capacity
is the first replication count of the project's 211 slab model. Heights are
projections on the surface normal, not Cartesian z, so rotated slabs work too.
"""
from __future__ import annotations

import numpy as np


def step_edge_occupancy(atoms, *, modifier: str, capacity: int,
                        minimum_row_gap_A: float = 0.1) -> dict[str, object]:
    """Count modifiers among the uppermost ``capacity`` sites.

An unresolved boundary (including ties) is a review case, never an inclusion.
This geometric restriction is independent of k-point or force convergence.
"""
    result: dict[str, object] = {
        "step_edge_geometry_status": "missing_structure",
        "step_edge_capacity": capacity,
        "step_edge_modifier_count": np.nan,
        "step_edge_modifier_outside_count": np.nan,
        "step_edge_row_gap_A": np.nan,
        "step_edge_top_atom_indices": "",
        "step_edge_outside_modifier_indices": "",
        "step_edge_geometry_method": "uppermost_capacity_sites_along_surface_normal_v1",
    }
    if atoms is None or not hasattr(atoms, "get_positions"):
        return result
    if capacity < 1 or capacity >= len(atoms):
        result["step_edge_geometry_status"] = "invalid_capacity"
        return result
    cell = np.asarray(atoms.cell, dtype=float)
    normal = np.cross(cell[0], cell[1])
    norm = np.linalg.norm(normal)
    if not np.isfinite(norm) or norm < 1e-10:
        result["step_edge_geometry_status"] = "invalid_surface_normal"
        return result
    normal /= norm
    if np.dot(normal, cell[2]) < 0:
        normal *= -1
    heights = np.asarray(atoms.positions, dtype=float) @ normal
    if not np.isfinite(heights).all():
        result["step_edge_geometry_status"] = "invalid_coordinates"
        return result
    order = np.argsort(-heights, kind="stable")
    top = order[:capacity]
    gap = float(heights[order[capacity - 1]] - heights[order[capacity]])
    modifier_mask = np.asarray(atoms.get_chemical_symbols()) == modifier
    top_mask = np.zeros(len(atoms), dtype=bool)
    top_mask[top] = True
    outside = np.flatnonzero(modifier_mask & ~top_mask)
    result.update({
        "step_edge_modifier_count": int(np.count_nonzero(modifier_mask & top_mask)),
        "step_edge_modifier_outside_count": len(outside),
        "step_edge_row_gap_A": gap,
        "step_edge_top_atom_indices": ",".join(map(str, top)),
        "step_edge_outside_modifier_indices": ",".join(map(str, outside)),
        "step_edge_geometry_status": (
            "ambiguous_row_boundary" if gap < minimum_row_gap_A else
            "modifier_outside_top_row" if len(outside) else "valid"
        ),
    })
    return result
