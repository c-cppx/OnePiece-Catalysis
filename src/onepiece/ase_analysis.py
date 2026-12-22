from __future__ import annotations

import hashlib
import json
import logging
import re
import warnings
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms
from ase.constraints import FixAtoms
from ase.data import atomic_numbers, covalent_radii
from ase.neighborlist import NeighborList, natural_cutoffs

from onepiece._compat import trapezoid
from onepiece.adsorption import assign_surface_references, primary_structure
from onepiece.evaluation import is_evaluation_frame, require_materialized_columns
from onepiece.frame_utils import ensure_name_index, row_name
from onepiece.vasp import (
    DoscarData,
    _as_array,
    adsorbate_atom_indices_from_structures,
    matched_surface_atom_indices_from_structures,
    read_doscar,
)
from onepiece.workflow_config import ProjectWorkflowConfig, coerce_project_workflow_config

SURFACE_NORMAL = np.array([0.0, 0.0, 1.0], dtype=float)
logger = logging.getLogger(__name__)

LAYER_COUNT_DEFAULT_PARAMETERS: dict[str, object] = {
    "structure_column": "struc",
    "output_column": "layer_count",
    "name_column": "Name",
    "path_column": "Path",
    "atom_count_column": "natoms",
    "use_label_fast_path": True,
    "axis": 2,
    "tolerance": 0.75,
    "min_clusters": 2,
    "max_clusters": 7,
    "knee_sensitivity": 1.0,
    "kmeans_init": "k-means++",
    "kmeans_n_init": 3,
    "kmeans_max_iter": 100,
    "random_state": 42,
    "kmeans_algorithm": "elkan",
}
OVERLAYER_CLASSIFICATION_BY_SIGNATURE: dict[
    tuple[str, int, int, int, bool], str
] = {
    ("100", 1, 1, 1, True): "p(1×1)",
    ("111", 1, 1, 1, True): "p(1×1)",
    ("100", 2, 2, 2, True): "c(2×2) / (√2×√2)R45°",
    ("100", 3, 3, 3, True): "c(√2×3√2)R45°",
    ("111", 3, 3, 3, True): "(√3×√3)R30°",
}
_CELL_SIZE_LABEL = re.compile(
    r"(?:^|[-_/])(?:o_)?(?P<a>\d+)x(?P<b>\d+)x(?P<layers>\d+)(?:[-_/]|$)",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class CoordinationEnvironment:
    """Packed coordination graph for efficient repeated local-environment calculations."""

    indptr: np.ndarray
    indices: np.ndarray
    coordination: np.ndarray
    cutoff_scale: float = 1.2
    cutoff: float | None = None
    skin: float = 0.0

    @property
    def natoms(self) -> int:
        return int(self.coordination.shape[0])

    def neighbors_of(self, atom_index: int) -> np.ndarray:
        index = int(atom_index)
        start = int(self.indptr[index])
        stop = int(self.indptr[index + 1])
        return self.indices[start:stop]

    def to_neighbor_graph(self) -> list[list[int]]:
        return [self.neighbors_of(atom_index).astype(int, copy=False).tolist() for atom_index in range(self.natoms)]

    def generalized_coordination_numbers(self, *, max_coordination: float = 12.0) -> np.ndarray:
        denominator = float(max(max_coordination, 1.0))
        gcn = np.zeros(self.natoms, dtype=float)
        if self.indices.size == 0:
            return gcn
        weights = self.coordination[self.indices].astype(float, copy=False)
        starts = self.indptr[:-1]
        nonempty = self.indptr[1:] > starts
        if np.any(nonempty):
            gcn[nonempty] = np.add.reduceat(weights, starts[nonempty]) / denominator
        return gcn


def coordination_environment(
    atoms: Atoms,
    *,
    cutoff_scale: float = 1.2,
    cutoff: float | None = None,
    skin: float = 0.0,
) -> CoordinationEnvironment:
    """Build a first-shell coordination graph for an ASE structure.

    ``cutoff`` is an explicit pair-distance cutoff in Angstrom. When it is not
    provided, ASE covalent-radii cutoffs scaled by ``cutoff_scale`` are used.
    ``skin`` defaults to zero because ASE's default neighbor-list skin can pull
    second-shell atoms into coordination and GCN calculations.
    """
    cutoff_value = None if cutoff is None else float(cutoff)
    if cutoff_value is not None and cutoff_value <= 0.0:
        raise ValueError("cutoff must be positive when provided.")
    skin_value = float(skin)
    if skin_value < 0.0:
        raise ValueError("skin must be non-negative.")

    if len(atoms) == 0:
        empty = np.zeros(0, dtype=np.int32)
        return CoordinationEnvironment(
            indptr=np.zeros(1, dtype=np.int32),
            indices=empty,
            coordination=empty,
            cutoff_scale=float(cutoff_scale),
            cutoff=cutoff_value,
            skin=skin_value,
        )

    if cutoff_value is None:
        cutoffs = natural_cutoffs(atoms, mult=cutoff_scale)
    else:
        cutoffs = np.full(len(atoms), cutoff_value / 2.0, dtype=float)
    neighbors = NeighborList(cutoffs, self_interaction=False, bothways=True, skin=skin_value)
    neighbors.update(atoms)

    flat_neighbors: list[np.ndarray] = []
    indptr = np.zeros(len(atoms) + 1, dtype=np.int32)
    coordination = np.zeros(len(atoms), dtype=np.int32)
    cursor = 0
    for atom_index in range(len(atoms)):
        indices, _ = neighbors.get_neighbors(atom_index)
        if len(indices):
            unique = np.unique(np.asarray(indices, dtype=np.int32))
            unique = unique[unique != atom_index]
        else:
            unique = np.zeros(0, dtype=np.int32)
        flat_neighbors.append(unique)
        coordination[atom_index] = np.int32(unique.size)
        cursor += int(unique.size)
        indptr[atom_index + 1] = np.int32(cursor)

    packed = np.concatenate(flat_neighbors).astype(np.int32, copy=False) if flat_neighbors else np.zeros(0, dtype=np.int32)
    return CoordinationEnvironment(
        indptr=indptr,
        indices=packed,
        coordination=coordination,
        cutoff_scale=float(cutoff_scale),
        cutoff=cutoff_value,
        skin=skin_value,
    )


def _coerce_coordination_environment(
    atoms_or_environment: Atoms | CoordinationEnvironment,
    *,
    cutoff_scale: float = 1.2,
    cutoff: float | None = None,
    skin: float = 0.0,
) -> CoordinationEnvironment:
    if isinstance(atoms_or_environment, CoordinationEnvironment):
        return atoms_or_environment
    return coordination_environment(atoms_or_environment, cutoff_scale=cutoff_scale, cutoff=cutoff, skin=skin)


def numberofclusters(
    positions: Sequence[float] | np.ndarray,
    *,
    tolerance: float = 0.75,
    min_clusters: int = 2,
    max_clusters: int = 7,
    knee_sensitivity: float = 1.0,
    kmeans_init: str = "k-means++",
    kmeans_n_init: int = 3,
    kmeans_max_iter: int = 100,
    random_state: int = 42,
    kmeans_algorithm: str = "elkan",
) -> int | None:
    """Infer a layer count exclusively from the ``KneeLocator`` elbow.

    ``KneeLocator`` is imported as ``Locator`` to retain the terminology of the
    original analysis function. ``tolerance`` remains accepted for API and
    saved-workspace compatibility but is not used to select or override the
    elbow. If kneed finds no elbow, no layer count is inferred.
    """
    from kneed import KneeLocator as Locator
    from sklearn.cluster import KMeans
    from sklearn.exceptions import ConvergenceWarning

    coordinates = np.asarray(positions, dtype=float).reshape(-1)
    coordinates = coordinates[np.isfinite(coordinates)]
    _ = tolerance
    if int(min_clusters) < 2:
        raise ValueError("min_clusters must be at least 2")
    if int(max_clusters) < int(min_clusters):
        raise ValueError("max_clusters must be greater than or equal to min_clusters")
    if float(knee_sensitivity) <= 0:
        raise ValueError("knee_sensitivity must be greater than zero")
    if int(kmeans_n_init) < 1:
        raise ValueError("kmeans_n_init must be at least 1")
    if int(kmeans_max_iter) < 1:
        raise ValueError("kmeans_max_iter must be at least 1")

    upper = min(
        int(max_clusters),
        int(coordinates.size),
        int(np.unique(coordinates).size),
    )
    candidates = list(range(int(min_clusters), upper + 1))
    if len(candidates) < 3:
        return None
    kmeans_kwargs = {
        "init": str(kmeans_init),
        "n_init": int(kmeans_n_init),
        "max_iter": int(kmeans_max_iter),
        "random_state": int(random_state),
    }
    sse: list[float] = []
    for clusters in candidates:
        model = KMeans(
            n_clusters=clusters,
            **kmeans_kwargs,
            algorithm=str(kmeans_algorithm),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(coordinates.reshape(-1, 1))
        sse.append(float(model.inertia_))

    located = Locator(
        candidates,
        sse,
        S=float(knee_sensitivity),
        curve="convex",
        direction="decreasing",
    ).elbow
    return int(located) if located is not None else None


def centeroflayer(
    struc: Atoms,
    layers: int | None = None,
    *,
    axis: int = 2,
    tolerance: float = 0.75,
    min_clusters: int = 2,
    max_clusters: int = 7,
    knee_sensitivity: float = 1.0,
    kmeans_init: str = "k-means++",
    kmeans_n_init: int = 3,
    kmeans_max_iter: int = 100,
    random_state: int = 42,
    kmeans_algorithm: str = "elkan",
) -> tuple[np.ndarray, int, np.ndarray]:
    """Return KMeans layer assignments, layer count, and sorted layer centers."""
    from sklearn.cluster import KMeans

    positions = np.asarray(struc.get_positions(), dtype=float)[:, int(axis)]
    inferred_layers = (
        numberofclusters(
            positions,
            tolerance=tolerance,
            min_clusters=min_clusters,
            max_clusters=max_clusters,
            knee_sensitivity=knee_sensitivity,
            kmeans_init=kmeans_init,
            kmeans_n_init=kmeans_n_init,
            kmeans_max_iter=kmeans_max_iter,
            random_state=random_state,
            kmeans_algorithm=kmeans_algorithm,
        )
        if layers is None
        else int(layers)
    )
    if inferred_layers is None:
        return np.array([], dtype=int), 0, np.empty((0, 1), dtype=float)
    active_layers = int(inferred_layers)
    if active_layers < 1:
        return np.array([], dtype=int), 0, np.empty((0, 1), dtype=float)
    if active_layers > len(positions):
        raise ValueError("Layer count cannot exceed the number of atoms")
    model = KMeans(
        init=str(kmeans_init),
        n_clusters=active_layers,
        n_init=int(kmeans_n_init),
        max_iter=int(kmeans_max_iter),
        random_state=int(random_state),
        algorithm=str(kmeans_algorithm) if active_layers > 1 else "lloyd",
    )
    model.fit(positions.reshape(-1, 1))
    centers = np.asarray(model.cluster_centers_, dtype=float)
    center_order = np.argsort(centers[:, 0])
    normalized_labels = np.empty_like(center_order)
    normalized_labels[center_order] = np.arange(active_layers)
    assignments = normalized_labels[np.asarray(model.labels_, dtype=int)]
    return assignments, active_layers, centers[center_order]


def _surface_grid_shape(atoms: Atoms, site_count: int) -> tuple[int, int]:
    """Infer substrate repetitions from top-layer count and in-plane cell lengths."""

    if site_count < 1:
        raise ValueError("The uppermost layer must contain at least one site")
    cell = np.asarray(atoms.cell.array, dtype=float)
    lengths = np.linalg.norm(cell[:2], axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0.0):
        raise ValueError("The ASE structure has invalid in-plane cell vectors")
    ratio = float(lengths[0] / lengths[1])
    candidates = [
        (first, site_count // first)
        for first in range(1, site_count + 1)
        if site_count % first == 0
    ]
    return min(
        candidates,
        key=lambda shape: (
            abs(np.log(ratio / (shape[0] / shape[1]))),
            abs(shape[0] - shape[1]),
            shape,
        ),
    )


def _idealized_surface_grid(
    scaled_xy: np.ndarray,
    symbols: np.ndarray,
    *,
    nx: int,
    ny: int,
    in_plane_cell: np.ndarray,
    host: str,
    modifier: str,
) -> tuple[np.ndarray, float, float]:
    """Assign a relaxed layer globally to a unique ideal periodic lattice.

    The assignment removes buckling and lateral relaxation before symmetry is
    evaluated.  Only the chemical identity placed on each ideal site survives.
    Candidate global origins are tested explicitly so the result is independent
    of where the periodic surface cell happens to start.
    """

    from scipy.optimize import linear_sum_assignment

    actual = np.asarray(scaled_xy, dtype=float)[:, :2] % 1.0
    ideal = np.array(
        [(x / nx, y / ny) for y in range(ny) for x in range(nx)], dtype=float
    )
    if len(actual) != len(ideal):
        raise ValueError("The uppermost layer does not fill the inferred ideal lattice")
    cell = np.asarray(in_plane_cell, dtype=float)[:2]
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for actual_index in range(len(actual)):
        for ideal_index in range(len(ideal)):
            origin = (actual[actual_index] - ideal[ideal_index]) % 1.0
            deltas = actual[:, None, :] - (ideal[None, :, :] + origin)
            deltas -= np.rint(deltas)
            cartesian = np.einsum("...i,ij->...j", deltas, cell)
            costs = np.einsum("...i,...i->...", cartesian, cartesian)
            rows, columns = linear_sum_assignment(costs)
            total = float(costs[rows, columns].sum())
            candidate = (total, rows, columns)
            if best is None or candidate[0] < best[0] - 1e-12:
                best = candidate
    if best is None:
        raise ValueError("Could not assign the uppermost layer to an ideal lattice")
    _, rows, columns = best
    assigned_squared = np.empty(len(actual), dtype=float)
    grid = np.full((ny, nx), "", dtype=object)
    origin = None
    # Re-evaluate the winning origin because only the assignment is retained.
    for actual_index in range(len(actual)):
        for ideal_index in range(len(ideal)):
            trial_origin = (actual[actual_index] - ideal[ideal_index]) % 1.0
            deltas = actual[:, None, :] - (ideal[None, :, :] + trial_origin)
            deltas -= np.rint(deltas)
            cartesian = np.einsum("...i,ij->...j", deltas, cell)
            costs = np.einsum("...i,...i->...", cartesian, cartesian)
            trial_rows, trial_columns = linear_sum_assignment(costs)
            if np.array_equal(trial_rows, rows) and np.array_equal(trial_columns, columns):
                if np.isclose(float(costs[trial_rows, trial_columns].sum()), best[0]):
                    origin = trial_origin
                    assigned_squared = costs[trial_rows, trial_columns]
                    break
        if origin is not None:
            break
    if origin is None:
        raise RuntimeError("Lost the winning ideal-lattice assignment")
    for atom_index, site_index in zip(rows, columns, strict=True):
        x = int(site_index % nx)
        y = int(site_index // nx)
        symbol = str(symbols[atom_index])
        grid[y, x] = "M" if symbol == modifier else "H"
    if np.any(grid == ""):
        raise ValueError("The idealized uppermost layer contains unassigned sites")
    rmsd = float(np.sqrt(np.mean(assigned_squared)))
    maximum = float(np.sqrt(np.max(assigned_squared)))
    return grid, rmsd, maximum


def _rotation_invariant(
    grid: np.ndarray, transform: Callable[[int, int], tuple[int, int]]
) -> bool:
    """Return whether a labelled periodic grid is invariant up to translation."""

    ny, nx = grid.shape
    for shift_x in range(nx):
        for shift_y in range(ny):
            transformed = np.full_like(grid, "")
            valid = True
            for y in range(ny):
                for x in range(nx):
                    rotated_x, rotated_y = transform(x, y)
                    target_x = (rotated_x + shift_x) % nx
                    target_y = (rotated_y + shift_y) % ny
                    if transformed[target_y, target_x]:
                        valid = False
                        break
                    transformed[target_y, target_x] = grid[y, x]
                if not valid:
                    break
            if valid and np.array_equal(transformed, grid):
                return True
    return False


def _rotational_symmetry(grid: np.ndarray, facet: str) -> dict[str, object]:
    """Test element-labelled rotations on an ideal square or triangular net."""

    rotation_180 = _rotation_invariant(grid, lambda x, y: (-x, -y))
    if facet == "100":
        rotation_90 = _rotation_invariant(grid, lambda x, y: (-y, x))
        mirror = any(
            _rotation_invariant(grid, transform)
            for transform in (
                lambda x, y: (x, -y),
                lambda x, y: (-x, y),
                lambda x, y: (y, x),
                lambda x, y: (-y, -x),
            )
        )
        rotational_class = (
            "fourfold" if rotation_90 else "twofold" if rotation_180 else "onefold"
        )
        schoenflies = (
            "C4v" if rotation_90 and mirror
            else "C4" if rotation_90
            else "C2v" if rotation_180 and mirror
            else "C2" if rotation_180
            else "Cs" if mirror
            else "C1"
        )
        return {
            "overlayer_rotation_60": False,
            "overlayer_rotation_90": rotation_90,
            "overlayer_rotation_120": False,
            "overlayer_rotation_180": rotation_180,
            "overlayer_has_mirror": mirror,
            "overlayer_rotational_class": rotational_class,
            "overlayer_schoenflies": schoenflies,
        }
    rotation_60 = _rotation_invariant(grid, lambda x, y: (-y, x + y))
    rotation_120 = _rotation_invariant(grid, lambda x, y: (-x - y, x))
    mirror = any(
        _rotation_invariant(grid, transform)
        for transform in (
            lambda x, y: (y, x),
            lambda x, y: (-x, x + y),
            lambda x, y: (-x - y, y),
            lambda x, y: (-y, -x),
            lambda x, y: (x, -x - y),
            lambda x, y: (x + y, -y),
        )
    )
    rotational_class = (
        "hexagonal" if rotation_60 else "trigonal" if rotation_120 else "lower"
    )
    schoenflies = (
        "C6v" if rotation_60 and mirror
        else "C6" if rotation_60
        else "C3v" if rotation_120 and mirror
        else "C3" if rotation_120
        else "C2v" if rotation_180 and mirror
        else "C2" if rotation_180
        else "Cs" if mirror
        else "C1"
    )
    return {
        "overlayer_rotation_60": rotation_60,
        "overlayer_rotation_90": False,
        "overlayer_rotation_120": rotation_120,
        "overlayer_rotation_180": rotation_180,
        "overlayer_has_mirror": mirror,
        "overlayer_rotational_class": rotational_class,
        "overlayer_schoenflies": schoenflies,
    }


def _translation_matrix(
    grid: np.ndarray, *, primitive_area: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    ny, nx = grid.shape

    def invariant(dx: int, dy: int) -> bool:
        return bool(np.array_equal(grid, np.roll(grid, shift=(dy, dx), axis=(0, 1))))

    vectors = [
        (dx, dy)
        for dx in range(-nx, nx + 1)
        for dy in range(-ny, ny + 1)
        if (dx or dy) and invariant(dx, dy)
    ]
    candidates: list[
        tuple[tuple[object, ...], tuple[tuple[int, int], tuple[int, int]]]
    ] = []
    for first in vectors:
        for second in vectors:
            determinant = first[0] * second[1] - first[1] * second[0]
            if abs(determinant) != primitive_area:
                continue
            oriented = (first, second) if determinant > 0 else (second, first)
            score = (
                sum(value * value for vector in oriented for value in vector),
                max(sum(value * value for value in vector) for vector in oriented),
                tuple(abs(value) for vector in oriented for value in vector),
                oriented,
            )
            candidates.append((score, oriented))
    if not candidates:
        raise ValueError("Could not determine a primitive in-plane translation matrix")
    return min(candidates, key=lambda item: item[0])[1]


def _radical_factor(value_squared: int) -> str:
    """Return a compact exact square-root factor for Wood notation."""

    if value_squared < 1:
        raise ValueError("Wood-notation vector lengths must be positive")
    outside = 1
    remainder = int(value_squared)
    factor = 2
    while factor * factor <= remainder:
        square = factor * factor
        while remainder % square == 0:
            outside *= factor
            remainder //= square
        factor += 1
    if remainder == 1:
        return str(outside)
    return f"{'' if outside == 1 else outside}√{remainder}"


def _generalized_wood_notation(
    grid: np.ndarray, *, facet: str, primitive_area: int
) -> str:
    """Derive Wood notation from any symmetry-compatible primitive basis."""

    ny, nx = grid.shape

    def invariant(dx: int, dy: int) -> bool:
        return bool(np.array_equal(grid, np.roll(grid, shift=(dy, dx), axis=(0, 1))))

    substrate_angle = 90.0 if facet == "100" else 60.0
    cosine = 0.0 if facet == "100" else 0.5
    sine = 1.0 if facet == "100" else float(np.sqrt(3.0) / 2.0)
    vectors = [
        (dx, dy)
        for dx in range(-nx, nx + 1)
        for dy in range(-ny, ny + 1)
        if (dx or dy) and invariant(dx, dy)
    ]
    compatible: list[tuple[tuple[object, ...], str]] = []
    for first in vectors:
        for second in vectors:
            determinant = first[0] * second[1] - first[1] * second[0]
            if determinant != primitive_area:
                continue
            first_cartesian = np.array(
                [first[0] + cosine * first[1], sine * first[1]], dtype=float
            )
            second_cartesian = np.array(
                [second[0] + cosine * second[1], sine * second[1]], dtype=float
            )
            first_length = float(np.linalg.norm(first_cartesian))
            second_length = float(np.linalg.norm(second_cartesian))
            angle = float(
                np.degrees(
                    np.arccos(
                        np.clip(
                            np.dot(first_cartesian, second_cartesian)
                            / (first_length * second_length),
                            -1.0,
                            1.0,
                        )
                    )
                )
            )
            if not np.isclose(angle, substrate_angle, atol=1e-7):
                continue
            rotation = float(
                np.degrees(np.arctan2(first_cartesian[1], first_cartesian[0]))
            )
            rotation = (rotation + 180.0) % 360.0 - 180.0
            rotational_period = 90.0 if facet == "100" else 60.0
            rotation = (
                (rotation + rotational_period / 2.0) % rotational_period
                - rotational_period / 2.0
            )
            first_squared = (
                first[0] ** 2 + first[1] ** 2
                if facet == "100"
                else first[0] ** 2 + first[0] * first[1] + first[1] ** 2
            )
            second_squared = (
                second[0] ** 2 + second[1] ** 2
                if facet == "100"
                else second[0] ** 2 + second[0] * second[1] + second[1] ** 2
            )
            first_factor = _radical_factor(first_squared)
            second_factor = _radical_factor(second_squared)
            rotation_magnitude = abs(rotation)
            rotation_text = (
                ""
                if np.isclose(rotation_magnitude, 0.0, atol=1e-7)
                else f"R{rotation_magnitude:g}°"
            )
            notation = (
                f"p({first_factor}×{second_factor})"
                if not rotation_text
                else f"({first_factor}×{second_factor}){rotation_text}"
            )
            score = (
                rotation_magnitude,
                first_squared + second_squared,
                max(first_squared, second_squared),
                first_squared,
                second_squared,
                first,
                second,
            )
            compatible.append((score, notation))
    return min(compatible, key=lambda item: item[0])[1] if compatible else ""


def in_plane_alloy_symmetry(
    atoms: Atoms,
    *,
    host: str,
    modifier: str,
    facet: str,
    layers: int | None = None,
    layer_axis: int = 2,
    layer_tolerance: float = 0.75,
) -> dict[str, object]:
    """Classify a substitutional alloy pattern on an fcc(100) or fcc(111) layer.

    The existing layer-count clustering assigns every atom to a z cluster. The
    cluster with the largest center is the exposed layer. Its wrapped fractional
    x/y coordinates are converted to a chemical occupancy grid, from which the
    complete translation subgroup and a primitive overlayer matrix are derived.
    """

    facet_value = str(facet).strip().replace("(", "").replace(")", "")
    if facet_value not in {"100", "111"}:
        raise ValueError("facet must be '100' or '111'")
    if not isinstance(atoms, Atoms):
        raise TypeError("atoms must be an ASE Atoms object")
    assignments, layer_count, centers = centeroflayer(
        atoms,
        layers=layers,
        axis=layer_axis,
        tolerance=layer_tolerance,
    )
    if not layer_count or assignments.size != len(atoms):
        raise ValueError("The layer clustering did not identify an uppermost layer")
    top_label = int(np.argmax(centers[:, 0]))
    top_indices = np.flatnonzero(assignments == top_label)
    nx, ny = _surface_grid_shape(atoms, len(top_indices))
    scaled = np.asarray(atoms.get_scaled_positions(wrap=True), dtype=float)[top_indices]
    symbols = np.asarray(atoms.get_chemical_symbols(), dtype=object)[top_indices]
    unexpected = sorted(set(map(str, symbols)).difference({str(host), str(modifier)}))
    if unexpected:
        raise ValueError(f"Uppermost layer contains unexpected elements: {unexpected}")
    grid, idealization_rmsd, idealization_maximum = _idealized_surface_grid(
        scaled[:, :2],
        symbols,
        nx=nx,
        ny=ny,
        in_plane_cell=np.asarray(atoms.cell.array, dtype=float)[:2],
        host=str(host),
        modifier=str(modifier),
    )
    rotational = _rotational_symmetry(grid, facet_value)

    translations = [
        (dx, dy)
        for dx in range(nx)
        for dy in range(ny)
        if np.array_equal(grid, np.roll(grid, shift=(dy, dx), axis=(0, 1)))
    ]
    period_x = next(
        shift for shift in range(1, nx + 1)
        if np.array_equal(grid, np.roll(grid, shift, axis=1))
    )
    period_y = next(
        shift for shift in range(1, ny + 1)
        if np.array_equal(grid, np.roll(grid, shift, axis=0))
    )
    primitive_area = int(nx * ny / len(translations))
    matrix = _translation_matrix(grid, primitive_area=primitive_area)
    has_mixed_translation = any(dx and dy for dx, dy in translations)
    signature = (
        facet_value,
        int(period_x),
        int(period_y),
        primitive_area,
        has_mixed_translation,
    )
    wood = OVERLAYER_CLASSIFICATION_BY_SIGNATURE.get(signature, "")
    if not wood and primitive_area == period_x * period_y:
        wood = f"p({period_x}×{period_y})"
    if not wood:
        wood = _generalized_wood_notation(
            grid, facet=facet_value, primitive_area=primitive_area
        )
    matrix_text = f"[[{matrix[0][0]},{matrix[0][1]}],[{matrix[1][0]},{matrix[1][1]}]]"
    return {
        "overlayer_facet": facet_value,
        "overlayer_top_layer_count": int(len(top_indices)),
        "overlayer_host_count": int(np.count_nonzero(symbols == str(host))),
        "overlayer_modifier_count": int(np.count_nonzero(symbols == str(modifier))),
        "overlayer_coverage": float(np.count_nonzero(symbols == str(modifier)) / len(symbols)),
        "overlayer_period_x": int(period_x),
        "overlayer_period_y": int(period_y),
        "overlayer_primitive_area": primitive_area,
        "overlayer_translation_matrix": matrix_text,
        "overlayer_wood_notation": wood,
        "overlayer_classification": wood or f"matrix {matrix_text}",
        "overlayer_pattern": "/".join("".join(row) for row in grid),
        "overlayer_idealization_rmsd": idealization_rmsd,
        "overlayer_idealization_max_displacement": idealization_maximum,
        "overlayer_status": "ok",
        **rotational,
    }


def add_in_plane_alloy_symmetry(
    frame: pd.DataFrame,
    *,
    host: str,
    modifier: str,
    facet: str,
    structure_column: str = "struc",
    layers: int | None = None,
    name_column: str = "Name",
    path_column: str = "Path",
    atom_count_column: str = "natoms",
    use_label_fast_path: bool = True,
    layer_axis: int = 2,
    layer_tolerance: float = 0.75,
) -> pd.DataFrame:
    """Add fcc(100)/(111) overlayer symmetry columns from ASE structures."""

    if structure_column not in frame:
        raise KeyError(f"Missing ASE structure column: {structure_column}")
    def classify(row: pd.Series) -> dict[str, object]:
        atoms = row[structure_column]
        active_layers = layers
        if active_layers is None and use_label_fast_path:
            active_layers = layer_count_from_size_label(
                name=row.get(name_column),
                path=row.get(path_column),
                atom_count=row.get(atom_count_column, len(atoms) if isinstance(atoms, Atoms) else np.nan),
                structure=atoms,
            )
        return in_plane_alloy_symmetry(
            atoms,
            host=host,
            modifier=modifier,
            facet=facet,
            layers=active_layers,
            layer_axis=layer_axis,
            layer_tolerance=layer_tolerance,
        )

    records = frame.apply(classify, axis=1)
    additions = pd.DataFrame(records.tolist(), index=frame.index)
    return frame.drop(columns=additions.columns, errors="ignore").join(additions)


def layer_count_from_size_label(
    *,
    name: object,
    path: object,
    atom_count: object,
    structure: object,
) -> int | None:
    """Return the declared z-cell count when its full cell size matches ``natoms``.

    Labels such as ``2x2x4`` and ``o_3x3x4`` encode the three repeated cell
    dimensions.  The label is accepted only when one unambiguous dimension
    triple is present, its product equals the materialized atom count, and the
    ASE structure has the same number of atoms.  Otherwise callers must use a
    geometry-based fallback.
    """

    if not isinstance(structure, Atoms):
        return None
    try:
        numeric_atom_count = float(atom_count)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(numeric_atom_count) or not numeric_atom_count.is_integer():
        return None
    total_atoms = int(numeric_atom_count)
    if total_atoms < 1 or len(structure) != total_atoms:
        return None
    candidates = {
        (int(match.group("a")), int(match.group("b")), int(match.group("layers")))
        for value in (name, path)
        if value is not None and not pd.isna(value)
        for match in _CELL_SIZE_LABEL.finditer(str(value))
        if int(match.group("a"))
        * int(match.group("b"))
        * int(match.group("layers"))
        == total_atoms
    }
    if len(candidates) != 1:
        return None
    return next(iter(candidates))[2]


def add_atomic_layer_count(
    frame: pd.DataFrame,
    *,
    structure_column: str = "struc",
    output_column: str = "layer_count",
    name_column: str = "Name",
    path_column: str = "Path",
    atom_count_column: str = "natoms",
    use_label_fast_path: bool = True,
    axis: int = 2,
    tolerance: float = 0.75,
    min_clusters: int = 2,
    max_clusters: int = 7,
    knee_sensitivity: float = 1.0,
    kmeans_init: str = "k-means++",
    kmeans_n_init: int = 3,
    kmeans_max_iter: int = 100,
    random_state: int = 42,
    kmeans_algorithm: str = "elkan",
    progress_callback: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Add the number of inferred atomic layers for each materialized structure.

    When the calculation name or path contains a cell-size label such as
    ``3x3x4``, the final dimension is accepted when the three dimensions match
    ``natoms`` and the materialized structure length. Ambiguous or inconsistent
    rows fall back to :func:`centeroflayer` and its KneeLocator/KMeans analysis.
    Rows without an ASE ``Atoms`` object are retained and receive ``NaN`` so one
    unreadable row cannot abort a complete DataFrame transformation.
    """
    if structure_column not in frame.columns:
        raise ValueError(f"Structure column not found: {structure_column}")
    if not output_column:
        raise ValueError("Output column must not be empty")
    if int(axis) not in (0, 1, 2):
        raise ValueError("Layer axis must be 0, 1, or 2")
    if float(tolerance) <= 0:
        raise ValueError("Layer tolerance must be greater than zero")

    result = frame.copy()

    def count_layers(row: pd.Series) -> float:
        value = row[str(structure_column)]
        if not isinstance(value, Atoms):
            return float("nan")
        if bool(use_label_fast_path):
            labeled_layers = layer_count_from_size_label(
                name=row.get(str(name_column)),
                path=row.get(str(path_column)),
                atom_count=row.get(str(atom_count_column)),
                structure=value,
            )
            if labeled_layers is not None:
                return float(labeled_layers)
        _assignments, layers, _centers = centeroflayer(
            value,
            axis=int(axis),
            tolerance=float(tolerance),
            min_clusters=int(min_clusters),
            max_clusters=int(max_clusters),
            knee_sensitivity=float(knee_sensitivity),
            kmeans_init=str(kmeans_init),
            kmeans_n_init=int(kmeans_n_init),
            kmeans_max_iter=int(kmeans_max_iter),
            random_state=int(random_state),
            kmeans_algorithm=str(kmeans_algorithm),
        )
        return float(layers) if layers else float("nan")

    total = len(result)
    values: list[float] = []
    for processed, (_index, row) in enumerate(result.iterrows(), start=1):
        values.append(count_layers(row))
        if progress_callback is not None:
            progress_callback(processed, total)
    result[str(output_column)] = values
    return result


def identify_surface_atom_indices(
    atoms: Atoms,
    *,
    axis: int = 2,
    top_layers: int = 1,
    tolerance: float = 0.75,
    bottom: bool = False,
) -> list[int]:
    if len(atoms) == 0:
        return []
    labels, _layer_count, _centers = centeroflayer(
        atoms, axis=axis, tolerance=tolerance
    )
    unique_layers = np.unique(labels)
    if unique_layers.size == 0:
        return []
    if bottom:
        chosen = set(int(value) for value in unique_layers[: max(1, int(top_layers))])
    else:
        chosen = set(int(value) for value in unique_layers[-max(1, int(top_layers)) :])
    return [int(index) for index, label in enumerate(labels) if int(label) in chosen]


def fixed_atom_indices(atoms: Atoms) -> list[int]:
    """Return atom indices fixed by ASE ``FixAtoms`` constraints.

    ASE's VASP reader converts fully fixed selective-dynamics atoms
    (``F F F``) into ``FixAtoms``. Keeping this helper in the core makes fixed
    slab constraints available to crawlers, convergence checks, and notebooks
    without reparsing POSCAR/CONTCAR files by hand.
    """
    fixed: set[int] = set()
    for constraint in getattr(atoms, "constraints", []) or []:
        class_name = constraint.__class__.__name__
        if not isinstance(constraint, FixAtoms) and not class_name.endswith("FixAtoms"):
            continue
        try:
            indices = constraint.get_indices()
        except Exception:
            indices = getattr(constraint, "index", [])
        for index in np.asarray(indices, dtype=int).reshape(-1):
            fixed.add(int(index))
    return sorted(index for index in fixed if 0 <= index < len(atoms))


def fixed_atom_summary(
    atoms: Atoms,
    *,
    axis: int = 2,
    tolerance: float = 0.75,
) -> dict[str, object]:
    """Summarize fixed atoms and fixed z-layers for slab-like structures.

    Layers are inferred with :func:`centeroflayer`, using KMeans and
    ``kneed.KneeLocator``.
    A layer is counted as fixed when it contains at least one atom constrained
    by ``FixAtoms``.
    """
    labels, _layer_count, _centers = centeroflayer(
        atoms, axis=axis, tolerance=tolerance
    )
    unique_layers = np.unique(labels) if labels.size else np.array([], dtype=int)
    layer_sizes = [int(np.sum(labels == layer)) for layer in unique_layers]

    fixed_indices = fixed_atom_indices(atoms)
    fixed_mask = np.zeros(len(atoms), dtype=bool)
    if fixed_indices:
        fixed_mask[np.asarray(fixed_indices, dtype=int)] = True

    fixed_layers: list[int] = []
    fixed_atom_counts_by_layer: list[int] = []
    for layer in unique_layers:
        layer_mask = labels == layer
        fixed_count = int(np.sum(fixed_mask & layer_mask))
        if fixed_count > 0:
            fixed_layers.append(int(layer))
            fixed_atom_counts_by_layer.append(fixed_count)

    fixed_layer_set = set(fixed_layers)
    bottom_fixed_layers = 0
    for layer in unique_layers:
        if int(layer) not in fixed_layer_set:
            break
        bottom_fixed_layers += 1

    fixatoms_constraint_count = sum(
        1
        for constraint in getattr(atoms, "constraints", []) or []
        if isinstance(constraint, FixAtoms) or constraint.__class__.__name__ == "FixAtoms"
    )
    fixed_atom_count = len(fixed_indices)
    layer_count = int(unique_layers.size)
    layer_count_value = float(layer_count) if labels.size else float("nan")
    fixed_layer_count_value = float(len(fixed_layers)) if labels.size else float("nan")
    bottom_fixed_layers_value = float(bottom_fixed_layers) if labels.size else float("nan")
    relaxed_layer_count_value = (
        float(max(layer_count - len(fixed_layers), 0))
        if labels.size
        else float("nan")
    )
    return {
        "fixatoms_constraint_count": float(fixatoms_constraint_count),
        "has_fixatoms_constraint": bool(fixatoms_constraint_count > 0),
        "has_fixed_atoms": bool(fixed_atom_count > 0),
        "fixed_atom_count": float(fixed_atom_count),
        "unfixed_atom_count": float(max(len(atoms) - fixed_atom_count, 0)),
        "fixed_atom_fraction": float(fixed_atom_count / len(atoms)) if len(atoms) else float("nan"),
        "fixed_atom_indices": fixed_indices,
        "atomic_z_layer_axis": float(axis),
        "atomic_z_layer_tolerance_A": float(tolerance),
        "atomic_z_layer_count": layer_count_value,
        "atomic_z_layer_sizes": layer_sizes,
        "fixed_z_layer_count": fixed_layer_count_value,
        "fixed_z_layer_indices_from_bottom": fixed_layers,
        "fixed_z_layer_atom_counts": fixed_atom_counts_by_layer,
        "bottom_fixed_z_layer_count": bottom_fixed_layers_value,
        "relaxed_z_layer_count": relaxed_layer_count_value,
    }


def slab_thickness(atoms: Atoms, *, axis: int = 2) -> float:
    positions = np.asarray(atoms.get_positions(), dtype=float)
    if positions.size == 0:
        return float("nan")
    return float(np.ptp(positions[:, axis]))


def vacuum_thickness(atoms: Atoms, *, axis: int = 2) -> float:
    if len(atoms) == 0:
        return float("nan")
    cell_vector = np.asarray(atoms.cell.array, dtype=float)[axis]
    cell_length = float(np.linalg.norm(cell_vector))
    if cell_length == 0.0:
        return float("nan")
    return float(max(cell_length - slab_thickness(atoms, axis=axis), 0.0))


def nearest_neighbor_distances(atoms: Atoms, *, mic: bool = True) -> np.ndarray:
    if len(atoms) <= 1:
        return np.full(len(atoms), np.nan, dtype=float)
    distances = np.asarray(atoms.get_all_distances(mic=mic), dtype=float)
    np.fill_diagonal(distances, np.inf)
    nearest = np.min(distances, axis=1)
    nearest[~np.isfinite(nearest)] = np.nan
    return nearest


def coordination_numbers(
    atoms_or_environment: Atoms | CoordinationEnvironment,
    *,
    cutoff_scale: float = 1.2,
    cutoff: float | None = None,
    skin: float = 0.0,
) -> np.ndarray:
    environment = _coerce_coordination_environment(
        atoms_or_environment,
        cutoff_scale=cutoff_scale,
        cutoff=cutoff,
        skin=skin,
    )
    return environment.coordination.astype(float, copy=True)


def generalized_coordination_numbers(
    atoms_or_environment: Atoms | CoordinationEnvironment,
    *,
    cutoff_scale: float = 1.2,
    cutoff: float | None = None,
    skin: float = 0.0,
    max_coordination: float = 12.0,
) -> np.ndarray:
    environment = _coerce_coordination_environment(
        atoms_or_environment,
        cutoff_scale=cutoff_scale,
        cutoff=cutoff,
        skin=skin,
    )
    return environment.generalized_coordination_numbers(max_coordination=max_coordination)


def add_element_average_gcn(
    frame: pd.DataFrame,
    *,
    structure_column: str = "struc",
    cutoff: float | None = 3.0,
    cutoff_scale: float = 1.2,
    skin: float = 0.0,
    max_coordination: float = 12.0,
    column_template: str = "average_{element}_GCN",
    progress_callback: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Add the mean generalized coordination number for every element.

    One output column is created for each chemical element found in the
    materialized ASE structures. A row receives ``NaN`` for elements absent
    from that structure and for an unreadable structure, so one bad row does
    not abort a complete DataFrame operation.
    """
    if structure_column not in frame.columns:
        raise ValueError(f"Structure column not found: {structure_column}")
    if cutoff is not None and float(cutoff) <= 0.0:
        raise ValueError("GCN cutoff must be positive when provided")
    if float(cutoff_scale) <= 0.0:
        raise ValueError("GCN cutoff scale must be positive")
    if float(skin) < 0.0:
        raise ValueError("GCN neighbor-list skin must be non-negative")
    if float(max_coordination) <= 0.0:
        raise ValueError("GCN maximum coordination must be positive")
    if "{element}" not in column_template:
        raise ValueError("GCN column template must contain '{element}'")

    result = frame.copy()
    row_values: list[dict[str, float]] = []
    elements: set[str] = set()
    total = len(result)
    for processed, atoms in enumerate(result[structure_column], start=1):
        averages: dict[str, float] = {}
        if isinstance(atoms, Atoms):
            gcn = get_GCN(
                atoms,
                cutoff_scale=float(cutoff_scale),
                cutoff=None if cutoff is None else float(cutoff),
                skin=float(skin),
                max_coordination=float(max_coordination),
            )
            symbols = np.asarray(atoms.get_chemical_symbols(), dtype=object)
            for element in sorted(set(map(str, symbols))):
                averages[element] = float(np.mean(gcn[symbols == element]))
                elements.add(element)
        row_values.append(averages)
        if progress_callback is not None:
            progress_callback(processed, total)

    for element in sorted(elements):
        column = column_template.format(element=element)
        result[column] = [values.get(element, float("nan")) for values in row_values]
    return result


def element_pair_distances(
    atoms: Atoms,
    left_element: str,
    right_element: str | None = None,
    *,
    mic: bool = True,
) -> np.ndarray:
    """Return unique pair distances between two element selections."""
    right = left_element if right_element is None else right_element
    symbols = np.asarray(atoms.get_chemical_symbols(), dtype=object)
    left_indices = np.flatnonzero(symbols == str(left_element))
    right_indices = np.flatnonzero(symbols == str(right))
    if left_indices.size == 0 or right_indices.size == 0:
        return np.asarray([], dtype=float)
    distances = np.asarray(atoms.get_all_distances(mic=mic), dtype=float)
    values: list[float] = []
    if str(left_element) == str(right):
        for left_offset, left_index in enumerate(left_indices[:-1]):
            for right_index in left_indices[left_offset + 1 :]:
                values.append(float(distances[int(left_index), int(right_index)]))
    else:
        for left_index in left_indices:
            for right_index in right_indices:
                values.append(float(distances[int(left_index), int(right_index)]))
    return np.asarray(values, dtype=float)


def modifier_placement_signature(
    atoms: Atoms,
    *,
    modifier: str,
    natural_cutoff_scale: float = 1.2,
    gcn_max_coordination: float = 12.0,
    layer_axis: int = 2,
    layer_tolerance: float = 0.75,
    distance_decimals: int = 3,
    gcn_decimals: int = 3,
) -> str:
    """Return a stable geometry signature for a modifier placement.

    The signature groups already calculated alloy structures into
    geometry-distinct placements at fixed coverage. It uses local invariants
    rather than absolute atom indices, so translated or relabeled equivalent
    placements collapse to the same key.
    """
    if atoms.__class__.__name__ != "Atoms":
        raise TypeError("atoms must be an ASE Atoms object.")
    symbols = np.asarray(atoms.get_chemical_symbols(), dtype=object)
    modifier_indices = np.flatnonzero(symbols == str(modifier)).astype(int, copy=False)
    layers, _layer_count, _centers = centeroflayer(
        atoms, axis=layer_axis, tolerance=layer_tolerance
    )
    top_layer = int(np.nanmax(layers)) if layers.size else -1
    modifier_layers = layers[modifier_indices] if modifier_indices.size and layers.size else np.asarray([], dtype=int)
    relative_layers = (
        sorted(int(top_layer - layer) for layer in modifier_layers)
        if modifier_layers.size and top_layer >= 0
        else []
    )
    environment = coordination_environment(atoms, cutoff_scale=natural_cutoff_scale, skin=0.0)
    gcn = environment.generalized_coordination_numbers(max_coordination=gcn_max_coordination)
    modifier_gcn = gcn[modifier_indices] if modifier_indices.size else np.asarray([], dtype=float)
    modifier_coordination = (
        environment.coordination[modifier_indices].astype(int, copy=False) if modifier_indices.size else np.asarray([], dtype=int)
    )
    modifier_pair_distances = element_pair_distances(atoms, modifier, mic=True)
    payload = {
        "count": int(modifier_indices.size),
        "modifier": str(modifier),
        "modifier_coordination": sorted(int(value) for value in modifier_coordination.tolist()),
        "modifier_gcn": _rounded_float_list(modifier_gcn, decimals=gcn_decimals),
        "modifier_pair_distances_A": _rounded_float_list(modifier_pair_distances, decimals=distance_decimals),
        "relative_layers_from_top": relative_layers,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def alloy_pair_descriptors(
    atoms: Atoms,
    *,
    host: str,
    modifier: str,
    natural_cutoff_scale: float = 1.2,
    distance_cutoff_scale: float = 1.15,
    gcn_max_coordination: float = 12.0,
    layer_axis: int = 2,
    layer_tolerance: float = 0.75,
) -> dict[str, float | int | bool | str]:
    """Describe modifier-modifier and modifier-host geometry in an alloy.

    Two first-neighbor definitions are reported. ``natural`` uses ASE
    covalent-radius cutoffs, while ``host-nn`` uses the same structure's median
    host-host nearest-neighbor distance multiplied by ``distance_cutoff_scale``.
    Comparing both definitions is useful because pair-interaction conclusions
    can be cutoff-sensitive.
    """
    if atoms.__class__.__name__ != "Atoms":
        raise TypeError("atoms must be an ASE Atoms object.")
    placement_signature = modifier_placement_signature(
        atoms,
        modifier=modifier,
        natural_cutoff_scale=natural_cutoff_scale,
        gcn_max_coordination=gcn_max_coordination,
        layer_axis=layer_axis,
        layer_tolerance=layer_tolerance,
    )
    symbols = np.asarray(atoms.get_chemical_symbols(), dtype=object)
    host_indices = np.flatnonzero(symbols == str(host)).astype(int, copy=False)
    modifier_indices = np.flatnonzero(symbols == str(modifier)).astype(int, copy=False)
    n_host = int(host_indices.size)
    n_modifier = int(modifier_indices.size)
    n_metal = int(n_host + n_modifier)

    modifier_distances = element_pair_distances(atoms, modifier, mic=True)
    modifier_host_distances = element_pair_distances(atoms, modifier, host, mic=True)
    modifier_nearest = _nearest_distances_between_indices(atoms, modifier_indices)
    host_nearest = _nearest_distances_between_indices(atoms, host_indices)
    host_nn_median = float(np.nanmedian(host_nearest)) if np.any(np.isfinite(host_nearest)) else float("nan")
    distance_cutoff = host_nn_median * float(distance_cutoff_scale) if np.isfinite(host_nn_median) else float("nan")

    environment = coordination_environment(atoms, cutoff_scale=natural_cutoff_scale, skin=0.0)
    generalized_coordination = environment.generalized_coordination_numbers(max_coordination=gcn_max_coordination)
    modifier_generalized_coordination = (
        generalized_coordination[modifier_indices] if modifier_indices.size else np.asarray([], dtype=float)
    )
    modifier_gcn_mean = _finite_mean(modifier_generalized_coordination)
    natural_modifier_pairs = _count_graph_pairs(environment, modifier_indices, modifier_indices)
    natural_modifier_host_pairs = _count_graph_pairs(environment, modifier_indices, host_indices)
    distance_modifier_pairs = _count_distance_pairs(modifier_distances, cutoff=distance_cutoff)
    distance_modifier_host_pairs = _count_distance_pairs(modifier_host_distances, cutoff=distance_cutoff)
    expected_modifier_pairs = int(n_modifier * max(n_modifier - 1, 0) // 2)
    expected_modifier_host_pairs = int(n_modifier * n_host)

    layers, _layer_count, _centers = centeroflayer(
        atoms, axis=layer_axis, tolerance=layer_tolerance
    )
    modifier_layers = layers[modifier_indices] if modifier_indices.size and layers.size else np.asarray([], dtype=int)
    top_layer = int(np.nanmax(layers)) if layers.size else -1
    modifier_top_layer_count = int(np.count_nonzero(modifier_layers == top_layer)) if modifier_layers.size else 0
    modifier_top_two_layer_count = (
        int(np.count_nonzero(modifier_layers >= top_layer - 1)) if modifier_layers.size and top_layer >= 0 else 0
    )
    modifier_layer_span = int(np.max(modifier_layers) - np.min(modifier_layers)) if modifier_layers.size else 0
    modifier_mean_layer_from_top = (
        float(top_layer - np.mean(modifier_layers)) if modifier_layers.size and top_layer >= 0 else float("nan")
    )
    positions = np.asarray(atoms.get_positions(), dtype=float)
    modifier_z_span = (
        float(np.max(positions[modifier_indices, layer_axis]) - np.min(positions[modifier_indices, layer_axis]))
        if modifier_indices.size
        else float("nan")
    )

    descriptor: dict[str, float | int | bool | str] = {
        "structure_atom_count": int(len(atoms)),
        "structure_host_count": n_host,
        "structure_modifier_count": n_modifier,
        "structure_modifier_fraction": float(n_modifier / n_metal) if n_metal else float("nan"),
        "modifier_modifier_pair_capacity": expected_modifier_pairs,
        "modifier_host_pair_capacity": expected_modifier_host_pairs,
        "modifier_modifier_min_distance_A": _finite_min(modifier_distances),
        "modifier_modifier_mean_distance_A": _finite_mean(modifier_distances),
        "modifier_modifier_nearest_mean_distance_A": _finite_mean(modifier_nearest),
        "modifier_host_min_distance_A": _finite_min(modifier_host_distances),
        "modifier_host_mean_distance_A": _finite_mean(modifier_host_distances),
        "host_host_nearest_median_distance_A": host_nn_median,
        "host_nn_distance_cutoff_A": distance_cutoff,
        "modifier_modifier_pair_count_natural": int(natural_modifier_pairs),
        "modifier_host_pair_count_natural": int(natural_modifier_host_pairs),
        "modifier_modifier_pair_count_host_nn": int(distance_modifier_pairs),
        "modifier_host_pair_count_host_nn": int(distance_modifier_host_pairs),
        "modifier_coordination_mean_natural": _mean_coordination_for_indices(environment, modifier_indices),
        "modifier_coordination_max_natural": _max_coordination_for_indices(environment, modifier_indices),
        "modifier_replaced_site_gcn_mean": modifier_gcn_mean,
        "modifier_replaced_site_gcn_min": _finite_min(modifier_generalized_coordination),
        "modifier_replaced_site_gcn_max": _finite_max(modifier_generalized_coordination),
        "modifier_replaced_site_gcn_std": _finite_std(modifier_generalized_coordination),
        "modifier_replaced_site_gcn_fraction_of_bulk": (
            float(modifier_gcn_mean / gcn_max_coordination)
            if np.isfinite(modifier_gcn_mean) and gcn_max_coordination > 0.0
            else float("nan")
        ),
        "modifier_replaced_site_gcn_deficit_from_bulk": (
            float(gcn_max_coordination - modifier_gcn_mean)
            if np.isfinite(modifier_gcn_mean) and gcn_max_coordination > 0.0
            else float("nan")
        ),
        "modifier_replaced_site_gcn_max_coordination": float(gcn_max_coordination),
        "modifier_placement_signature": placement_signature,
        "modifier_placement_hash": _stable_signature_hash(placement_signature),
        "modifier_top_layer_count": modifier_top_layer_count,
        "modifier_top_two_layer_count": modifier_top_two_layer_count,
        "modifier_layer_span": modifier_layer_span,
        "modifier_mean_layer_from_top": modifier_mean_layer_from_top,
        "modifier_z_span_A": modifier_z_span,
    }
    descriptor["modifier_modifier_pair_count_natural_valid"] = bool(natural_modifier_pairs <= expected_modifier_pairs)
    descriptor["modifier_modifier_pair_count_host_nn_valid"] = bool(distance_modifier_pairs <= expected_modifier_pairs)
    descriptor["modifier_host_pair_count_natural_valid"] = bool(natural_modifier_host_pairs <= expected_modifier_host_pairs)
    descriptor["modifier_host_pair_count_host_nn_valid"] = bool(distance_modifier_host_pairs <= expected_modifier_host_pairs)
    return descriptor


def add_alloy_pair_descriptors(
    frame: pd.DataFrame,
    *,
    host: str,
    modifier: str,
    structure_column: str = "struc",
    fallback_structure_columns: Sequence[str] = ("CONTCAR", "structure", "atoms"),
    host_count_column: str | None = None,
    modifier_count_column: str | None = None,
    natural_cutoff_scale: float = 1.2,
    distance_cutoff_scale: float = 1.15,
    gcn_max_coordination: float = 12.0,
    count_tolerance: float = 1e-6,
) -> pd.DataFrame:
    """Add alloy pair and layer descriptors from materialized ASE structures."""
    df = frame.copy()
    structure_columns = tuple(dict.fromkeys((structure_column, *fallback_structure_columns)))
    descriptor_defaults = alloy_pair_descriptors(Atoms(), host=host, modifier=modifier, gcn_max_coordination=gcn_max_coordination)
    for column, default in descriptor_defaults.items():
        if column not in df.columns:
            if isinstance(default, bool):
                df[column] = False
            elif isinstance(default, str):
                df[column] = ""
            else:
                df[column] = np.nan
    for column in (
        "alloy_descriptor_status",
        "alloy_descriptor_structure_column",
        "alloy_descriptor_modifier_count_matches_row",
        "alloy_descriptor_host_count_matches_row",
        "alloy_descriptor_pair_counts_valid",
    ):
        if column not in df.columns:
            df[column] = "" if column.endswith(("status", "column")) else False

    for index, row in df.iterrows():
        atoms = primary_structure(row, structure_columns=structure_columns)
        if atoms is None or atoms.__class__.__name__ != "Atoms":
            df.at[index, "alloy_descriptor_status"] = "missing_structure"
            continue
        try:
            descriptors = alloy_pair_descriptors(
                atoms,
                host=host,
                modifier=modifier,
                natural_cutoff_scale=natural_cutoff_scale,
                distance_cutoff_scale=distance_cutoff_scale,
                gcn_max_coordination=gcn_max_coordination,
            )
        except Exception as exc:  # pragma: no cover - defensive path for malformed third-party Atoms objects
            df.at[index, "alloy_descriptor_status"] = f"descriptor_error:{exc.__class__.__name__}"
            continue
        for column, value in descriptors.items():
            df.at[index, column] = value
        df.at[index, "alloy_descriptor_status"] = "ok"
        df.at[index, "alloy_descriptor_structure_column"] = _first_structure_column(row, structure_columns)
        df.at[index, "alloy_descriptor_modifier_count_matches_row"] = _count_matches(
            descriptors["structure_modifier_count"],
            row.get(modifier_count_column) if modifier_count_column else row.get(modifier),
            tolerance=count_tolerance,
        )
        df.at[index, "alloy_descriptor_host_count_matches_row"] = _count_matches(
            descriptors["structure_host_count"],
            row.get(host_count_column) if host_count_column else row.get(host),
            tolerance=count_tolerance,
        )
        df.at[index, "alloy_descriptor_pair_counts_valid"] = bool(
            descriptors["modifier_modifier_pair_count_natural_valid"]
            and descriptors["modifier_modifier_pair_count_host_nn_valid"]
            and descriptors["modifier_host_pair_count_natural_valid"]
            and descriptors["modifier_host_pair_count_host_nn_valid"]
        )
    return df


def add_alloy_element_property_descriptors(
    frame: pd.DataFrame,
    property_definitions: Mapping[str, Mapping[str, object] | Mapping[str, float]],
    *,
    host_column: str = "host",
    modifier_column: str = "modifier",
    modifier_fraction_column: str = "analysis_modifier_fraction",
) -> pd.DataFrame:
    """Add host/modifier property averages for alloy DataFrame rows.

    ``property_definitions`` is deliberately supplied by the caller so the core
    helper stays element-agnostic. Each entry may be either an element-to-value
    mapping or a metadata mapping with a ``"values"`` element-to-value mapping.
    For a property ``p`` the function writes:

    - ``p_host``
    - ``p_modifier``
    - ``p_modifier_minus_host``
    - ``p_absolute_mismatch``
    - ``p_average``

    The average uses the same composition or surface-coverage coordinate as the
    caller supplies through ``modifier_fraction_column``:
    ``host + x * (modifier - host)``.
    """
    out = frame.copy()
    missing = [
        column
        for column in (host_column, modifier_column, modifier_fraction_column)
        if column not in out.columns
    ]
    if missing:
        raise KeyError(f"Missing columns for alloy element-property descriptors: {missing}")
    modifier_fraction = pd.to_numeric(out[modifier_fraction_column], errors="coerce")
    for property_name, definition in property_definitions.items():
        values = _element_property_values(definition)
        host_value = out[host_column].astype(str).map(values).astype(float)
        modifier_value = out[modifier_column].astype(str).map(values).astype(float)
        delta = modifier_value - host_value
        prefix = str(property_name)
        out[f"{prefix}_host"] = host_value
        out[f"{prefix}_modifier"] = modifier_value
        out[f"{prefix}_modifier_minus_host"] = delta
        out[f"{prefix}_absolute_mismatch"] = delta.abs()
        out[f"{prefix}_average"] = host_value + modifier_fraction * delta
    return out


def _element_property_values(definition: Mapping[str, object] | Mapping[str, float]) -> dict[str, float]:
    raw_values = definition.get("values") if isinstance(definition, Mapping) else None
    if isinstance(raw_values, Mapping):
        source = raw_values
    else:
        source = definition
    return {str(element): float(value) for element, value in source.items()}


def _nearest_distances_between_indices(atoms: Atoms, indices: np.ndarray) -> np.ndarray:
    if indices.size < 2:
        return np.asarray([], dtype=float)
    distances = np.asarray(atoms.get_all_distances(mic=True), dtype=float)
    nearest: list[float] = []
    for index in indices:
        row = distances[int(index), indices]
        row = row[np.asarray(indices, dtype=int) != int(index)]
        finite = row[np.isfinite(row) & (row > 1e-12)]
        if finite.size:
            nearest.append(float(np.min(finite)))
    return np.asarray(nearest, dtype=float)


def _count_graph_pairs(environment: CoordinationEnvironment, left_indices: np.ndarray, right_indices: np.ndarray) -> int:
    if left_indices.size == 0 or right_indices.size == 0:
        return 0
    left = {int(value) for value in left_indices}
    right = {int(value) for value in right_indices}
    same = left == right
    count = 0
    for left_index in sorted(left):
        for neighbor in environment.neighbors_of(left_index):
            right_index = int(neighbor)
            if right_index not in right:
                continue
            if same and right_index <= left_index:
                continue
            count += 1
    return int(count)


def _count_distance_pairs(pair_distances: np.ndarray, *, cutoff: float) -> int:
    if not np.isfinite(cutoff) or pair_distances.size == 0:
        return 0
    finite = pair_distances[np.isfinite(pair_distances)]
    return int(np.count_nonzero(finite <= float(cutoff)))


def _mean_coordination_for_indices(environment: CoordinationEnvironment, indices: np.ndarray) -> float:
    if indices.size == 0:
        return float("nan")
    return float(np.mean(environment.coordination[indices]))


def _max_coordination_for_indices(environment: CoordinationEnvironment, indices: np.ndarray) -> float:
    if indices.size == 0:
        return float("nan")
    return float(np.max(environment.coordination[indices]))


def _finite_min(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.min(finite)) if finite.size else float("nan")


def _finite_mean(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.mean(finite)) if finite.size else float("nan")


def _finite_max(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.max(finite)) if finite.size else float("nan")


def _finite_std(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.std(finite)) if finite.size else float("nan")


def _rounded_float_list(values: np.ndarray, *, decimals: int) -> list[float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return []
    rounded = np.round(finite, int(decimals))
    return sorted(float(value) for value in rounded.tolist())


def _stable_signature_hash(signature: str) -> str:
    return hashlib.sha1(signature.encode("utf-8")).hexdigest()[:12]


def _first_structure_column(row: pd.Series, structure_columns: Sequence[str]) -> str:
    for column in structure_columns:
        if column in row.index and getattr(row.get(column), "__class__", type(None)).__name__ == "Atoms":
            return str(column)
    return ""


def _count_matches(left: object, right: object, *, tolerance: float = 1e-6) -> bool:
    try:
        left_value = float(left)
        right_value = float(right)
    except (TypeError, ValueError):
        return False
    if not np.isfinite(left_value) or not np.isfinite(right_value):
        return False
    return bool(abs(left_value - right_value) <= float(tolerance))


def get_GCN(
    atoms_or_row: Atoms | pd.Series | Mapping[str, object],
    *,
    cutoff: float | None = 3.0,
    structure_column: str = "struc",
    cutoff_scale: float = 1.2,
    skin: float = 0.0,
    max_coordination: float = 12.0,
) -> np.ndarray:
    """Return generalized coordination numbers using the legacy Tools.py name.

    .. code-block:: python

       values = get_GCN(atoms)
    """
    atoms = atoms_or_row
    if not isinstance(atoms_or_row, Atoms):
        atoms = atoms_or_row.get(structure_column)  # type: ignore[assignment, union-attr]
    if not isinstance(atoms, Atoms):
        raise ValueError(f"Expected an ASE Atoms object or row with column '{structure_column}'.")
    return generalized_coordination_numbers(
        atoms,
        cutoff_scale=cutoff_scale,
        cutoff=cutoff,
        skin=skin,
        max_coordination=max_coordination,
    )


def D3plot(
    x,
    y,
    z,
    values,
    title,
    elev: float = 35.264389682754654,
    azim: float = 45,
    s: float = 400,
    t=None,
    edgecolors=None,
):
    """Legacy Tools.py 3D scatter plot for GCN-colored structures.

    .. code-block:: python

       figure, axes = D3plot(x, y, z, gcn, "GCN")
    """
    try:
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required for 3D structure plots.") from exc

    plt.style.use("fast")

    x_data = np.asarray(x, dtype=float).reshape(-1)
    y_data = np.asarray(y, dtype=float).reshape(-1)
    z_data = np.asarray(z, dtype=float).reshape(-1)
    data = np.asarray(values, dtype=float).reshape(-1)
    if not (x_data.shape == y_data.shape == z_data.shape == data.shape):
        raise ValueError("x, y, z, and values must have the same length.")

    normalize = mcolors.Normalize(vmin=3, vmax=12)
    colormap = cm.nipy_spectral
    fig = plt.figure(figsize=(6.4, 4.8), dpi=100)
    ax = fig.add_subplot(projection="3d", title=title)
    ax.scatter(
        x_data,
        y_data,
        z_data,
        c=colormap(list(map(normalize, data))),
        s=s,
        alpha=1,
        edgecolors=edgecolors,
        depthshade=False,
    )
    ax.set_xlabel("a")
    ax.set_ylabel("b")
    ax.set_zlabel("c")
    ax.view_init(elev=elev, azim=azim)
    scalarmappable = cm.ScalarMappable(norm=normalize, cmap=colormap)
    scalarmappable.set_array(data)
    ax.axis("off")
    ax.set_aspect("equal")
    fig.colorbar(scalarmappable, ticks=t, ax=ax)
    plt.show()
    return fig, ax


def plot_structure_value_3d(
    atoms: Atoms,
    values: Sequence[float],
    title: str,
    *,
    elev: float = 20.0,
    azim: float = 120.0,
    size: float = 400.0,
    colorbar_ticks: Sequence[float] | None = None,
    colorbar_ticklabels: Sequence[str] | None = None,
    edgecolors: str | Sequence[str] | None = None,
    linewidths: float | Sequence[float] | None = None,
    alpha: float = 1.0,
    depthshade: bool = True,
    cmap: str = "nipy_spectral",
    vmin: float | None = None,
    vmax: float | None = None,
):
    """Plot per-atom scalar values on an ASE structure.

    Examples
    --------
    .. code-block:: python

       from ase.build import bulk
       from onepiece.ase_analysis import generalized_coordination_numbers, plot_structure_value_3d

       atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
       values = generalized_coordination_numbers(atoms)
       fig, ax = plot_structure_value_3d(atoms, values, "Cu GCN")
    """
    try:
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required for 3D structure plots.") from exc

    data = np.asarray(values, dtype=float).reshape(-1)
    if data.shape[0] != len(atoms):
        raise ValueError("values must have the same length as atoms.")
    if colorbar_ticklabels is not None and colorbar_ticks is None:
        raise ValueError("colorbar_ticklabels requires colorbar_ticks.")
    if colorbar_ticklabels is not None and len(colorbar_ticklabels) != len(colorbar_ticks):
        raise ValueError("colorbar_ticklabels must have the same length as colorbar_ticks.")

    positions = np.asarray(atoms.get_positions(), dtype=float)
    finite = np.isfinite(data)
    if not finite.any():
        raise ValueError("values does not contain any finite entries to plot.")

    lower = float(np.nanmin(data[finite])) if vmin is None else float(vmin)
    upper = float(np.nanmax(data[finite])) if vmax is None else float(vmax)
    if np.isclose(lower, upper):
        lower -= 0.5
        upper += 0.5
    normalize = mcolors.Normalize(vmin=lower, vmax=upper)
    colormap = plt.get_cmap(cmap)

    fig = plt.figure()
    ax = fig.add_subplot(projection="3d", title=title)
    ax.scatter(
        positions[finite, 0],
        positions[finite, 1],
        positions[finite, 2],
        c=colormap(normalize(data[finite])),
        s=size,
        alpha=alpha,
        edgecolors=edgecolors,
        linewidths=linewidths,
        depthshade=depthshade,
    )
    if (~finite).any():
        ax.scatter(
            positions[~finite, 0],
            positions[~finite, 1],
            positions[~finite, 2],
            c="#d9d9d9",
            s=size * 0.75,
            alpha=0.35,
            edgecolors=edgecolors,
            linewidths=linewidths,
            depthshade=depthshade,
        )

    ax.set_xlabel("a")
    ax.set_ylabel("b")
    ax.set_zlabel("c")
    ax.view_init(elev=elev, azim=azim)
    scalarmappable = cm.ScalarMappable(norm=normalize, cmap=colormap)
    scalarmappable.set_array(data[finite])
    ax.axis("off")
    ax.set_aspect("equal")
    colorbar = fig.colorbar(scalarmappable, ticks=colorbar_ticks, ax=ax)
    if colorbar_ticklabels is not None:
        colorbar.ax.set_yticklabels(list(colorbar_ticklabels))
    return fig, ax


def plot_row_metric_3d(
    row: pd.Series,
    value_column: str,
    *,
    structure_column: str = "struc",
    title: str | None = None,
    elev: float = 20.0,
    azim: float = 120.0,
    size: float = 400.0,
    colorbar_ticks: Sequence[float] | None = None,
    colorbar_ticklabels: Sequence[str] | None = None,
    edgecolors: str | Sequence[str] | None = None,
    linewidths: float | Sequence[float] | None = None,
    alpha: float = 1.0,
    depthshade: bool = True,
    cmap: str = "nipy_spectral",
    vmin: float | None = None,
    vmax: float | None = None,
):
    """Plot one row's atom-resolved metric on its stored structure.

    Examples
    --------
    .. code-block:: python

       fig, ax = plot_row_metric_3d(
           row,
           "atomic_charges",
           structure_column="CONTCAR",
       )
    """
    atoms = row.get(structure_column)
    if atoms is None or atoms.__class__.__name__ != "Atoms":
        raise ValueError(f"Row does not contain an ASE Atoms object in column '{structure_column}'.")
    values = _as_array(row.get(value_column))
    if values is None:
        raise ValueError(f"Row does not contain numeric values in column '{value_column}'.")
    resolved_title = title or f"{row_name(row)} | {value_column}"
    return plot_structure_value_3d(
        atoms,
        values,
        resolved_title,
        elev=elev,
        azim=azim,
        size=size,
        colorbar_ticks=colorbar_ticks,
        colorbar_ticklabels=colorbar_ticklabels,
        edgecolors=edgecolors,
        linewidths=linewidths,
        alpha=alpha,
        depthshade=depthshade,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )


def save_dataframe_metric_plots_3d(
    frame: pd.DataFrame,
    metric_columns: Sequence[str],
    *,
    output_dir: Path | str,
    structure_column: str = "struc",
    elev: float = 20.0,
    azim: float = 120.0,
    size: float = 400.0,
    edgecolors: str | Sequence[str] | None = None,
    linewidths: float | Sequence[float] | None = None,
    alpha: float = 1.0,
    depthshade: bool = True,
    cmap: str = "nipy_spectral",
) -> pd.DataFrame:
    """Save 3D atom-metric plots for every compatible row and metric.

    Examples
    --------
    .. code-block:: python

       saved = save_dataframe_metric_plots_3d(
           frame,
           ["atomic_charges", "atomic_magnetic_moments"],
           output_dir="plots/atom_metrics",
           structure_column="CONTCAR",
       )
       saved[["Name", "metric", "plot_path"]]
    """
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required for 3D structure plots.") from exc

    df = ensure_name_index(frame)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []

    for _, row in df.iterrows():
        atoms = row.get(structure_column)
        if atoms is None or atoms.__class__.__name__ != "Atoms":
            continue
        name = row_name(row)
        for metric in metric_columns:
            values = _as_array(row.get(metric))
            if values is None or values.shape[0] != len(atoms) or not np.isfinite(values).any():
                continue
            fig, _ = plot_structure_value_3d(
                atoms,
                values,
                f"{name} | {metric}",
                elev=elev,
                azim=azim,
                size=size,
                edgecolors=edgecolors,
                linewidths=linewidths,
                alpha=alpha,
                depthshade=depthshade,
                cmap=cmap,
            )
            filename = f"{_slugify(name)}__{_slugify(metric)}.png"
            output_path = destination / filename
            fig.savefig(output_path, dpi=200, bbox_inches="tight")
            plt.close(fig)
            records.append({"Name": name, "metric": metric, "plot_path": str(output_path)})

    return pd.DataFrame(records)


def map_atoms_by_species_and_position(reference_atoms: Atoms, target_atoms: Atoms) -> list[int]:
    if len(reference_atoms) == 0:
        return []
    target_positions = np.asarray(target_atoms.get_positions(), dtype=float)
    target_symbols = list(target_atoms.get_chemical_symbols())
    unmatched = set(range(len(target_atoms)))
    matched: list[int] = []
    for symbol, position in zip(reference_atoms.get_chemical_symbols(), reference_atoms.get_positions(), strict=False):
        candidates = [idx for idx in unmatched if target_symbols[idx] == symbol]
        if not candidates:
            return []
        distances = [float(np.linalg.norm(target_positions[idx] - position)) for idx in candidates]
        best = candidates[int(np.argmin(distances))]
        matched.append(best)
        unmatched.remove(best)
    return matched


def compare_structures_rmsd(reference_atoms: Atoms, target_atoms: Atoms) -> float:
    if len(reference_atoms) != len(target_atoms):
        raise ValueError("RMSD comparison requires structures with the same atom count.")
    mapping = map_atoms_by_species_and_position(reference_atoms, target_atoms)
    if len(mapping) != len(reference_atoms):
        return float("nan")
    reference_positions = np.asarray(reference_atoms.get_positions(), dtype=float)
    target_positions = np.asarray(target_atoms.get_positions(), dtype=float)[mapping]
    deltas = target_positions - reference_positions
    return float(np.sqrt(np.mean(np.sum(deltas**2, axis=1))))


def adsorbate_surface_distance_summary(
    total_atoms: Atoms,
    surface_atoms: Atoms,
    *,
    cutoff_scale: float = 1.25,
) -> dict[str, float]:
    adsorbate_indices = adsorbate_atom_indices_from_structures(total_atoms, surface_atoms)
    surface_indices = matched_surface_atom_indices_from_structures(total_atoms, surface_atoms)
    if not adsorbate_indices or not surface_indices:
        return {
            "adsorbate_surface_bond_count": 0.0,
            "min_adsorbate_surface_distance": float("nan"),
            "mean_adsorbate_surface_distance": float("nan"),
        }
    distances = np.asarray(total_atoms.get_all_distances(mic=True), dtype=float)
    symbols = total_atoms.get_chemical_symbols()
    close_pairs = 0
    pair_distances: list[float] = []
    for ads_index in adsorbate_indices:
        for surface_index in surface_indices:
            distance = float(distances[ads_index, surface_index])
            pair_distances.append(distance)
            threshold = cutoff_scale * (
                covalent_radii[atomic_numbers[symbols[ads_index]]]
                + covalent_radii[atomic_numbers[symbols[surface_index]]]
            )
            if distance <= threshold:
                close_pairs += 1
    return {
        "adsorbate_surface_bond_count": float(close_pairs),
        "min_adsorbate_surface_distance": float(np.min(pair_distances)) if pair_distances else float("nan"),
        "mean_adsorbate_surface_distance": float(np.mean(pair_distances)) if pair_distances else float("nan"),
    }


def classify_adsorption_site(
    total_atoms: Atoms,
    surface_atoms: Atoms,
    *,
    top_layers: int = 1,
    tolerance: float = 0.75,
    site_tolerance: float = 0.35,
    desorption_distance: float = 3.2,
) -> str:
    adsorbate_indices = adsorbate_atom_indices_from_structures(total_atoms, surface_atoms)
    if not adsorbate_indices:
        return "clean_surface"
    surface_mapping = map_atoms_by_species_and_position(surface_atoms, total_atoms)
    if not surface_mapping:
        return "unknown"
    top_surface_indices = identify_surface_atom_indices(surface_atoms, top_layers=top_layers, tolerance=tolerance)
    if not top_surface_indices:
        return "unknown"
    total_top_indices = [surface_mapping[index] for index in top_surface_indices if index < len(surface_mapping)]
    if not total_top_indices:
        return "unknown"

    positions = np.asarray(total_atoms.get_positions(), dtype=float)
    anchor_index = min(adsorbate_indices, key=lambda idx: float(positions[idx, 2]))
    anchor = positions[anchor_index]
    top_positions = positions[total_top_indices]
    distances = np.linalg.norm(top_positions - anchor, axis=1)
    min_distance = float(np.min(distances))
    if min_distance > float(desorption_distance):
        return "desorbed"
    nearby = int(np.sum(distances <= min_distance + float(site_tolerance)))
    if nearby <= 0:
        return "desorbed"
    if nearby == 1:
        return "top"
    if nearby == 2:
        return "bridge"
    if nearby == 3:
        return "hollow"
    return "defect_like"


def adsorbate_orientation_angle(total_atoms: Atoms, surface_atoms: Atoms) -> float:
    adsorbate_indices = adsorbate_atom_indices_from_structures(total_atoms, surface_atoms)
    if not adsorbate_indices:
        return float("nan")
    positions = np.asarray(total_atoms.get_positions(), dtype=float)[adsorbate_indices]
    if len(positions) == 1:
        return 0.0
    centered = positions - positions.mean(axis=0)
    _, _, vectors = np.linalg.svd(centered, full_matrices=False)
    axis_vector = vectors[0]
    cosine = abs(float(np.dot(axis_vector, SURFACE_NORMAL) / np.linalg.norm(axis_vector)))
    cosine = min(max(cosine, -1.0), 1.0)
    return float(np.degrees(np.arccos(cosine)))


def detect_adsorbate_dissociation(
    total_atoms: Atoms,
    surface_atoms: Atoms,
    *,
    cutoff_scale: float = 1.15,
) -> dict[str, float | bool]:
    adsorbate_indices = adsorbate_atom_indices_from_structures(total_atoms, surface_atoms)
    if len(adsorbate_indices) <= 1:
        return {"adsorbate_fragment_count": 1.0 if adsorbate_indices else 0.0, "adsorbate_is_dissociated": False}
    adsorbate = total_atoms[adsorbate_indices]
    graph = neighbor_graph(adsorbate, cutoff_scale=cutoff_scale)
    fragments = connected_component_count(graph)
    return {
        "adsorbate_fragment_count": float(fragments),
        "adsorbate_is_dissociated": bool(fragments > 1),
    }


def surface_reconstruction_metrics(total_atoms: Atoms, surface_atoms: Atoms) -> dict[str, float]:
    matched = matched_surface_atom_indices_from_structures(total_atoms, surface_atoms)
    if len(matched) != len(surface_atoms):
        return {
            "surface_reconstruction_rmsd": float("nan"),
            "surface_reconstruction_max_displacement": float("nan"),
        }
    total_positions = np.asarray(total_atoms.get_positions(), dtype=float)[matched]
    reference_positions = np.asarray(surface_atoms.get_positions(), dtype=float)
    displacements = np.linalg.norm(total_positions - reference_positions, axis=1)
    return {
        "surface_reconstruction_rmsd": float(np.sqrt(np.mean(displacements**2))),
        "surface_reconstruction_max_displacement": float(np.max(displacements)) if displacements.size else float("nan"),
    }


def reaction_path_geometry_summary(
    images: Sequence[Atoms],
    *,
    surface_reference: Atoms | None = None,
) -> dict[str, float]:
    if not images:
        return {
            "path_image_count": 0.0,
            "path_max_rmsd_from_initial": float("nan"),
            "path_max_step_rmsd": float("nan"),
            "path_max_adsorbate_height_change": float("nan"),
        }
    initial = images[0]
    initial_rmsd = []
    step_rmsd = []
    height_changes = []
    base_height = None
    if surface_reference is not None:
        summary = adsorbate_surface_distance_summary(initial, surface_reference)
        base_height = summary["min_adsorbate_surface_distance"]
    previous = initial
    for image in images:
        initial_rmsd.append(compare_structures_rmsd(initial, image))
        step_rmsd.append(compare_structures_rmsd(previous, image))
        previous = image
        if surface_reference is not None and base_height is not None:
            current = adsorbate_surface_distance_summary(image, surface_reference)
            if np.isfinite(current["min_adsorbate_surface_distance"]):
                height_changes.append(float(current["min_adsorbate_surface_distance"] - base_height))
    return {
        "path_image_count": float(len(images)),
        "path_max_rmsd_from_initial": float(np.nanmax(initial_rmsd)),
        "path_max_step_rmsd": float(np.nanmax(step_rmsd)),
        "path_max_adsorbate_height_change": float(np.nanmax(np.abs(height_changes))) if height_changes else float("nan"),
    }


def compute_d_band_center(
    doscar: DoscarData | Path | str,
    *,
    atom_indices: Sequence[int] | None = None,
    energy_window: tuple[float, float] = (-8.0, 2.0),
    spin: str = "sum",
) -> float:
    energies, signal = projected_dos_signal(doscar, atom_indices=atom_indices, orbital_selector="d", spin=spin)
    mask = _window_mask(energies, energy_window)
    if not mask.any():
        return float("nan")
    weights = signal[mask]
    norm = float(trapezoid(weights, energies[mask]))
    if abs(norm) < 1e-12:
        return float("nan")
    return float(trapezoid(energies[mask] * weights, energies[mask]) / norm)


def compute_d_band_filling(
    doscar: DoscarData | Path | str,
    *,
    atom_indices: Sequence[int] | None = None,
    energy_window: tuple[float, float] = (-8.0, 2.0),
    spin: str = "sum",
    normalize: bool = True,
) -> float:
    energies, signal = projected_dos_signal(doscar, atom_indices=atom_indices, orbital_selector="d", spin=spin)
    total_mask = _window_mask(energies, energy_window)
    occupied_mask = _window_mask(energies, (energy_window[0], min(energy_window[1], 0.0)))
    if not occupied_mask.any():
        return 0.0
    occupied = float(trapezoid(signal[occupied_mask], energies[occupied_mask]))
    if not normalize:
        return occupied
    total = float(trapezoid(signal[total_mask], energies[total_mask])) if total_mask.any() else 0.0
    if abs(total) < 1e-12:
        return float("nan")
    return float(occupied / total)


def summarize_charge_transfer_by_layer(
    atoms: Atoms,
    atomic_charges: Sequence[float],
    *,
    tolerance: float = 0.75,
) -> dict[str, float]:
    charges = np.asarray(atomic_charges, dtype=float)
    if charges.shape[0] != len(atoms):
        raise ValueError("atomic_charges must have the same length as atoms.")
    labels, _layer_count, _centers = centeroflayer(atoms, tolerance=tolerance)
    unique_layers = np.unique(labels)
    if unique_layers.size == 0:
        return {
            "top_layer_charge_sum_e": float("nan"),
            "bottom_layer_charge_sum_e": float("nan"),
            "layer_charge_span_e": float("nan"),
        }
    sums = {int(layer): float(charges[labels == layer].sum()) for layer in unique_layers}
    top = sums[int(unique_layers[-1])]
    bottom = sums[int(unique_layers[0])]
    return {
        "top_layer_charge_sum_e": top,
        "bottom_layer_charge_sum_e": bottom,
        "layer_charge_span_e": float(top - bottom),
    }


def detect_overlapping_atoms(atoms: Atoms, *, min_distance: float = 0.6) -> dict[str, float | bool]:
    distances = nearest_neighbor_distances(atoms)
    finite = distances[np.isfinite(distances)]
    minimum = float(np.min(finite)) if finite.size else float("nan")
    return {
        "min_interatomic_distance": minimum,
        "has_overlapping_atoms": bool(np.isfinite(minimum) and minimum < float(min_distance)),
    }


def detect_unphysical_bonds(atoms: Atoms, *, lower_scale: float = 0.55) -> dict[str, float | bool]:
    if len(atoms) <= 1:
        return {"min_bond_ratio": float("nan"), "has_unphysical_bonds": False}
    distances = np.asarray(atoms.get_all_distances(mic=True), dtype=float)
    symbols = atoms.get_chemical_symbols()
    ratios: list[float] = []
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            reference = covalent_radii[atomic_numbers[symbols[i]]] + covalent_radii[atomic_numbers[symbols[j]]]
            if reference <= 0.0:
                continue
            ratios.append(float(distances[i, j] / reference))
    minimum_ratio = float(np.min(ratios)) if ratios else float("nan")
    return {
        "min_bond_ratio": minimum_ratio,
        "has_unphysical_bonds": bool(np.isfinite(minimum_ratio) and minimum_ratio < float(lower_scale)),
    }


def detect_adsorbate_desorption(
    total_atoms: Atoms,
    surface_atoms: Atoms,
    *,
    max_distance: float = 3.2,
) -> bool:
    summary = adsorbate_surface_distance_summary(total_atoms, surface_atoms)
    minimum = summary["min_adsorbate_surface_distance"]
    return bool(np.isfinite(minimum) and minimum > float(max_distance))


def add_ase_analysis_descriptors(
    frame: pd.DataFrame,
    *,
    structure_column: str = "struc",
    include_pdos: bool = False,
    calculation_path_column: str = "Path",
    doscar_path_column: str = "",
    dos_filename: str = "DOSCAR",
    config: ProjectWorkflowConfig | Mapping[str, object] | None = None,
    evaluation_mode: bool | None = None,
) -> pd.DataFrame:
    active_evaluation_mode = is_evaluation_frame(frame) if evaluation_mode is None else bool(evaluation_mode)
    if include_pdos and active_evaluation_mode:
        require_materialized_columns(
            frame,
            ("metal_d_band_center_eV", "metal_d_band_filling"),
            operation="add_ase_analysis_descriptors(include_pdos=True)",
        )
        include_pdos = False
    workflow_config = coerce_project_workflow_config(config)
    df = assign_surface_references(
        frame.copy(),
        **workflow_config.reference_assignment_kwargs(),
    )
    df["primary_atoms"] = df.apply(
        lambda row: primary_structure(row, structure_columns=(structure_column, "CONTCAR", "structure", "atoms")),
        axis=1,
    )
    surface_rows = df.loc[
        df["Name"].astype(str).eq(df["surface_ref_name"].astype(str)) & df["primary_atoms"].notna(),
        ["Name", "primary_atoms"],
    ].drop_duplicates("Name")
    surface_map = surface_rows.set_index("Name")["primary_atoms"].to_dict()
    df["surface_ref_atoms"] = df["surface_ref_name"].map(surface_map)

    for column in (
        "layer_count",
        "slab_thickness",
        "vacuum_thickness",
        "mean_coordination",
        "min_coordination",
        "max_coordination",
        "mean_generalized_coordination",
        "adsorbate_surface_bond_count",
        "min_adsorbate_surface_distance",
        "mean_adsorbate_surface_distance",
        "adsorbate_tilt_deg",
        "adsorbate_fragment_count",
        "surface_reconstruction_rmsd",
        "surface_reconstruction_max_displacement",
        "min_interatomic_distance",
        "min_bond_ratio",
        "metal_d_band_center_eV",
        "metal_d_band_filling",
        "top_layer_charge_sum_e",
        "bottom_layer_charge_sum_e",
        "layer_charge_span_e",
    ):
        if column not in df.columns:
            df[column] = np.nan
    for column in ("atomic_coordination_numbers", "atomic_generalized_coordination_numbers"):
        if column not in df.columns:
            df[column] = None
    for column in ("adsorption_site",):
        if column not in df.columns:
            df[column] = ""
    for column in ("adsorbate_is_dissociated", "adsorbate_desorbed", "has_overlapping_atoms", "has_unphysical_bonds"):
        if column not in df.columns:
            df[column] = False

    for index, row in df.iterrows():
        atoms = row.get("primary_atoms")
        if atoms is None or atoms.__class__.__name__ != "Atoms":
            continue
        active_atoms = atoms
        surface_atoms = row.get("surface_ref_atoms")
        if surface_atoms is None or surface_atoms.__class__.__name__ != "Atoms":
            surface_atoms = active_atoms
        layers, _layer_count, _centers = centeroflayer(surface_atoms)
        df.at[index, "layer_count"] = float(np.unique(layers).size) if layers.size else np.nan
        df.at[index, "slab_thickness"] = slab_thickness(surface_atoms)
        df.at[index, "vacuum_thickness"] = vacuum_thickness(surface_atoms)

        environment = coordination_environment(active_atoms)
        coordination = coordination_numbers(environment)
        gcn = generalized_coordination_numbers(environment)
        df.at[index, "atomic_coordination_numbers"] = coordination.tolist() if coordination.size else None
        df.at[index, "atomic_generalized_coordination_numbers"] = gcn.tolist() if gcn.size else None
        if coordination.size:
            df.at[index, "mean_coordination"] = float(np.mean(coordination))
            df.at[index, "min_coordination"] = float(np.min(coordination))
            df.at[index, "max_coordination"] = float(np.max(coordination))
        if gcn.size:
            df.at[index, "mean_generalized_coordination"] = float(np.mean(gcn))
            symbols = np.asarray(active_atoms.get_chemical_symbols())
            for symbol in sorted(set(symbols)):
                symbol_values = gcn[symbols == symbol]
                df.at[index, f"average_{symbol}_GCN"] = float(np.mean(symbol_values))
                df.at[index, f"min_{symbol}_GCN"] = float(np.min(symbol_values))
                df.at[index, f"max_{symbol}_GCN"] = float(np.max(symbol_values))

        overlap = detect_overlapping_atoms(active_atoms)
        unphysical = detect_unphysical_bonds(active_atoms)
        df.at[index, "min_interatomic_distance"] = overlap["min_interatomic_distance"]
        df.at[index, "has_overlapping_atoms"] = overlap["has_overlapping_atoms"]
        df.at[index, "min_bond_ratio"] = unphysical["min_bond_ratio"]
        df.at[index, "has_unphysical_bonds"] = unphysical["has_unphysical_bonds"]

        adsorbate_indices = adsorbate_atom_indices_from_structures(active_atoms, surface_atoms)
        if adsorbate_indices:
            distance_summary = adsorbate_surface_distance_summary(active_atoms, surface_atoms)
            reconstruction = surface_reconstruction_metrics(active_atoms, surface_atoms)
            dissociation = detect_adsorbate_dissociation(active_atoms, surface_atoms)
            df.at[index, "adsorbate_surface_bond_count"] = distance_summary["adsorbate_surface_bond_count"]
            df.at[index, "min_adsorbate_surface_distance"] = distance_summary["min_adsorbate_surface_distance"]
            df.at[index, "mean_adsorbate_surface_distance"] = distance_summary["mean_adsorbate_surface_distance"]
            df.at[index, "adsorption_site"] = classify_adsorption_site(active_atoms, surface_atoms)
            df.at[index, "adsorbate_tilt_deg"] = adsorbate_orientation_angle(active_atoms, surface_atoms)
            df.at[index, "adsorbate_fragment_count"] = dissociation["adsorbate_fragment_count"]
            df.at[index, "adsorbate_is_dissociated"] = dissociation["adsorbate_is_dissociated"]
            df.at[index, "surface_reconstruction_rmsd"] = reconstruction["surface_reconstruction_rmsd"]
            df.at[index, "surface_reconstruction_max_displacement"] = reconstruction[
                "surface_reconstruction_max_displacement"
            ]
            df.at[index, "adsorbate_desorbed"] = detect_adsorbate_desorption(active_atoms, surface_atoms)

        charges = row.get("atomic_charges")
        if isinstance(charges, list | tuple | np.ndarray):
            charge_summary = summarize_charge_transfer_by_layer(active_atoms, charges)
            for key, value in charge_summary.items():
                df.at[index, key] = value

        if include_pdos:
            doscar_path = resolve_row_file_path(
                row,
                explicit_column=doscar_path_column,
                calculation_path_column=calculation_path_column,
                filename=dos_filename,
            )
            if doscar_path is not None and doscar_path.exists():
                try:
                    doscar = read_doscar(doscar_path)
                    surface_indices = matched_surface_atom_indices_from_structures(active_atoms, surface_atoms)
                    atom_indices = surface_indices or None
                    df.at[index, "metal_d_band_center_eV"] = compute_d_band_center(doscar, atom_indices=atom_indices)
                    df.at[index, "metal_d_band_filling"] = compute_d_band_filling(doscar, atom_indices=atom_indices)
                except Exception as exc:
                    logger.debug("Could not compute d-band descriptors for %s: %s", doscar_path, exc)

    return df


def neighbor_graph(
    atoms: Atoms,
    *,
    cutoff_scale: float = 1.2,
    cutoff: float | None = None,
    skin: float = 0.0,
) -> list[list[int]]:
    return coordination_environment(atoms, cutoff_scale=cutoff_scale, cutoff=cutoff, skin=skin).to_neighbor_graph()


def connected_component_count(graph: Sequence[Sequence[int]]) -> int:
    if not graph:
        return 0
    seen: set[int] = set()
    components = 0
    for start in range(len(graph)):
        if start in seen:
            continue
        components += 1
        queue: deque[int] = deque([start])
        seen.add(start)
        while queue:
            current = queue.popleft()
            for neighbor in graph[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
    return components


def projected_dos_signal(
    doscar: DoscarData | Path | str,
    *,
    atom_indices: Sequence[int] | None = None,
    orbital_selector: str = "d",
    spin: str = "sum",
) -> tuple[np.ndarray, np.ndarray]:
    data = read_doscar(doscar) if isinstance(doscar, Path | str) else doscar
    if data.site_dos.size == 0:
        raise ValueError("DOSCAR does not contain site-projected DOS blocks.")
    indices = np.arange(data.natoms, dtype=int) if atom_indices is None else np.asarray(atom_indices, dtype=int)
    orbital_names = [
        name for name in data.orbital_columns if name.startswith(orbital_selector)
    ]
    if not orbital_names:
        raise ValueError(f"No projected orbitals starting with '{orbital_selector}' are available.")
    if spin == "up":
        orbital_names = [name for name in orbital_names if name.endswith(("-up", "+"))]
    elif spin == "down":
        orbital_names = [name for name in orbital_names if name.endswith(("-down", "-"))]
    signal = np.zeros_like(data.energies, dtype=float)
    for atom_index in indices:
        for orbital in orbital_names:
            signal += data.site_dos[atom_index, data.orbital_columns[orbital], :]
    return data.energies.copy(), signal


def resolve_row_file_path(
    row: pd.Series,
    *,
    explicit_column: str,
    calculation_path_column: str,
    filename: str,
) -> Path | None:
    explicit_value = row.get(explicit_column)
    if explicit_value is not None and not pd.isna(explicit_value):
        return resolve_vasp_file(explicit_value, filename=filename)
    calculation_value = row.get(calculation_path_column)
    if calculation_value is None or pd.isna(calculation_value):
        return None
    return resolve_vasp_file(calculation_value, filename=filename)


def _slugify(value: object) -> str:
    text = str(value).strip()
    if not text:
        return "unnamed"
    return "".join(ch.lower() if ch.isalnum() else "-" for ch in text).strip("-")


def resolve_vasp_file(pathlike: Path | str, *, filename: str) -> Path:
    path = Path(pathlike)
    if path.is_dir():
        return path / filename
    if path.name.upper() == filename.upper():
        return path
    return path.parent / filename


def _window_mask(energies: np.ndarray, energy_window: tuple[float, float]) -> np.ndarray:
    emin, emax = energy_window
    return (energies >= float(emin)) & (energies <= float(emax))
