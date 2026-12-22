from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii

_COLORS = {"H": "#d9dde3", "C": "#59636e", "O": "#d86a6a", "Cu": "#c98a54", "Ni": "#7b9a87", "Ga": "#9a82b8", "Zn": "#789eb7"}


def prepare_adsorption_render_atoms(
    atoms: Atoms,
    adsorbate_indices: Iterable[int],
    *,
    min_visible_cell_length_A: float = 6.0,
) -> tuple[Atoms, list[int], tuple[int, int, int]]:
    """Wrap, repeat, and center a slab using the repository ``get_png`` rules.

    Short in-plane cells are doubled, the selected adsorbate copy is translated
    to the center of the repeated cell, and the structure is wrapped again.
    Periodic adsorbate copies introduced by repetition are removed so the image
    shows one centered adsorption event on a periodically repeated surface.
    """
    prepared = atoms.copy()
    adsorbate = sorted({int(index) for index in adsorbate_indices})
    if not adsorbate:
        raise ValueError("adsorbate_indices must contain at least one atom index.")
    try:
        prepared.wrap(eps=1e-9)
    except Exception:
        pass
    cell = np.asarray(prepared.cell.array, dtype=float)
    repeats = (
        2 if 0.0 < np.linalg.norm(cell[0]) < float(min_visible_cell_length_A) else 1,
        2 if 0.0 < np.linalg.norm(cell[1]) < float(min_visible_cell_length_A) else 1,
        1,
    )
    original_count = len(prepared)
    if repeats != (1, 1, 1):
        prepared = prepared.repeat(repeats)
        copies = [[index + tile * original_count for index in adsorbate] for tile in range(repeats[0] * repeats[1])]
        repeated_cell = np.asarray(prepared.cell.array, dtype=float)
        center = 0.5 * (repeated_cell[0] + repeated_cell[1])
        selected = min(copies, key=lambda indices: np.linalg.norm(prepared.positions[indices].mean(axis=0)[:2] - center[:2]))
        delete = sorted({index for indices in copies if indices != selected for index in indices}, reverse=True)
        for index in delete:
            del prepared[index]
        selected_set = set(selected)
        adsorbate = [index - sum(deleted < index for deleted in delete) for index in selected if index in selected_set]
    cell = np.asarray(prepared.cell.array, dtype=float)
    center_xy = 0.5 * (cell[0, :2] + cell[1, :2])
    target_xy = prepared.positions[adsorbate, :2].mean(axis=0)
    prepared.positions[:, :2] += center_xy - target_xy
    try:
        prepared.wrap(eps=1e-9)
    except Exception:
        pass
    return prepared, adsorbate, repeats


def _view_basis(view_direction: np.ndarray) -> np.ndarray:
    """Return screen-x, screen-y, and depth axes for a camera direction."""
    depth = np.asarray(view_direction, dtype=float)
    depth /= np.linalg.norm(depth)
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(depth, reference))) > 0.92:
        reference = np.array([0.0, 1.0, 0.0])
    screen_x = np.cross(reference, depth)
    screen_x /= np.linalg.norm(screen_x)
    screen_y = np.cross(depth, screen_x)
    return np.vstack([screen_x, screen_y, depth])


def _bond_oriented_views(
    atoms: Atoms,
    bonds: list[tuple[int, int, float]],
    adsorbate: set[int],
    *,
    count: int = 3,
) -> list[tuple[np.ndarray, tuple[int, int, float]]]:
    """Choose distinct bonds and camera vectors perpendicular to those bonds."""
    if not bonds:
        raise ValueError("At least one bond is required to orient adsorption views.")
    surface_bonds = [bond for bond in bonds if (bond[0] in adsorbate) != (bond[1] in adsorbate)]
    internal_bonds = [bond for bond in bonds if bond not in surface_bonds]
    candidates = surface_bonds + internal_bonds
    selected: list[tuple[int, int, float]] = []
    selected_vectors: list[np.ndarray] = []
    for bond in candidates:
        vector = np.asarray(atoms.get_distance(bond[0], bond[1], mic=True, vector=True), dtype=float)
        vector /= np.linalg.norm(vector)
        if not selected_vectors or all(abs(float(np.dot(vector, other))) < 0.88 for other in selected_vectors):
            selected.append(bond)
            selected_vectors.append(vector)
        if len(selected) == count:
            break
    for bond in candidates:
        if len(selected) == count:
            break
        if bond not in selected:
            selected.append(bond)
            vector = np.asarray(atoms.get_distance(bond[0], bond[1], mic=True, vector=True), dtype=float)
            selected_vectors.append(vector / np.linalg.norm(vector))
    while len(selected) < count:
        selected.append(selected[len(selected) % len(selected)])
        selected_vectors.append(selected_vectors[len(selected_vectors) % len(selected_vectors)])

    views: list[tuple[np.ndarray, tuple[int, int, float]]] = []
    fallback_xy = (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 1.0, 0.0]))
    for panel, (bond, vector) in enumerate(zip(selected, selected_vectors, strict=True)):
        normal = np.array([0.0, 0.0, 1.0])
        direction = normal - float(np.dot(normal, vector)) * vector
        if np.linalg.norm(direction) < 0.25:
            trial = fallback_xy[panel % len(fallback_xy)]
            direction = trial - float(np.dot(trial, vector)) * vector
        direction /= np.linalg.norm(direction)
        if direction[2] < 0:
            direction *= -1
        # A small bond-axis rotation distinguishes repeated views while
        # preserving exact perpendicularity to the labelled bond.
        if sum(item == bond for item in selected[: panel + 1]) > 1:
            trial = fallback_xy[panel % len(fallback_xy)]
            trial -= float(np.dot(trial, vector)) * vector
            if np.linalg.norm(trial) > 1e-8:
                direction = trial / np.linalg.norm(trial)
        views.append((_view_basis(direction), bond))
    return views


def adsorption_bonds(atoms: Atoms, adsorbate_indices: Iterable[int], *, bond_scale: float = 1.25) -> list[tuple[int, int, float]]:
    """Infer adsorbate-internal and adsorbate--surface bonds."""
    adsorbate = sorted({int(index) for index in adsorbate_indices})
    if not adsorbate:
        raise ValueError("adsorbate_indices must contain at least one atom index.")
    if adsorbate[0] < 0 or adsorbate[-1] >= len(atoms):
        raise IndexError("adsorbate index is outside the structure.")
    adsorbate_set = set(adsorbate)
    surface = [index for index in range(len(atoms)) if index not in adsorbate_set]
    symbols = atoms.get_chemical_symbols()
    bonds: dict[tuple[int, int], float] = {}

    def cutoff(first: int, second: int) -> float:
        return float(bond_scale) * (covalent_radii[atomic_numbers[symbols[first]]] + covalent_radii[atomic_numbers[symbols[second]]])

    for offset, first in enumerate(adsorbate):
        for second in adsorbate[offset + 1 :]:
            distance = float(atoms.get_distance(first, second, mic=True))
            if distance <= cutoff(first, second):
                bonds[(first, second)] = distance
    contacts: list[tuple[float, int, int]] = []
    for first in adsorbate:
        for second in surface:
            distance = float(atoms.get_distance(first, second, mic=True))
            contacts.append((distance, first, second))
            if distance <= cutoff(first, second):
                bonds[(first, second)] = distance
    if contacts and not any(first in adsorbate_set and second in surface for first, second in bonds):
        distance, first, second = min(contacts)
        bonds[(first, second)] = distance
    return [(first, second, distance) for (first, second), distance in sorted(bonds.items())]


def adsorption_neighbourhood_indices(
    atoms: Atoms,
    adsorbate_indices: Iterable[int],
    bonds: Iterable[tuple[int, int, float]],
    *,
    neighbour_scale: float = 1.25,
) -> list[int]:
    """Return adsorbate, active-site, and immediate-neighbour atom indices."""
    adsorbate = {int(index) for index in adsorbate_indices}
    active_sites = {
        second if first in adsorbate else first
        for first, second, _ in bonds
        if (first in adsorbate) != (second in adsorbate)
    }
    seeds = adsorbate | active_sites
    symbols = atoms.get_chemical_symbols()
    shown = set(seeds)
    for seed in seeds:
        seed_radius = covalent_radii[atomic_numbers[symbols[seed]]]
        for candidate in range(len(atoms)):
            if candidate == seed:
                continue
            candidate_radius = covalent_radii[atomic_numbers[symbols[candidate]]]
            cutoff = float(neighbour_scale) * (seed_radius + candidate_radius)
            if float(atoms.get_distance(seed, candidate, mic=True)) <= cutoff:
                shown.add(candidate)
    return sorted(shown)


def plot_adsorption_views(
    atoms: Atoms,
    adsorbate_indices: Iterable[int],
    *,
    top_surface_layers: int = 2,
    layer_tolerance_A: float = 0.75,
    bond_scale: float = 1.25,
    colors: Mapping[str, str] | None = None,
    prepare_periodic_cell: bool = True,
    min_visible_cell_length_A: float = 6.0,
):
    """Create three bond-oriented views, with one readable bond label per panel."""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_rgb
        from matplotlib.lines import Line2D
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required for adsorption views.") from exc
    adsorbate = sorted({int(index) for index in adsorbate_indices})
    if prepare_periodic_cell:
        atoms, adsorbate, _ = prepare_adsorption_render_atoms(
            atoms,
            adsorbate,
            min_visible_cell_length_A=min_visible_cell_length_A,
        )
    bonds = adsorption_bonds(atoms, adsorbate, bond_scale=bond_scale)
    adsorbate_set = set(adsorbate)
    views = _bond_oriented_views(atoms, bonds, adsorbate_set)
    positions = np.asarray(atoms.get_positions(), dtype=float)
    symbols = atoms.get_chemical_symbols()
    palette = {**_COLORS, **dict(colors or {})}
    shown = adsorption_neighbourhood_indices(atoms, adsorbate, bonds, neighbour_scale=bond_scale)
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from mpl_toolkits.mplot3d import proj3d

    fig, axes = plt.subplots(
        1,
        len(views),
        figsize=(5.7, 2.15),
        squeeze=False,
        subplot_kw={"projection": "3d"},
    )
    centered = positions - positions[adsorbate].mean(axis=0)
    for axis, (basis, labelled_bond) in zip(axes[0], views, strict=True):
        projected = centered @ basis.T
        radii = {index: float(covalent_radii[atomic_numbers[symbols[index]]]) for index in shown}
        angles = np.linspace(0.0, 2.0 * np.pi, 25)
        # Each atom is a radially shaded sphere sprite in the camera plane.
        # Every layer stays at the atom's physical depth, so mplot3d orders
        # overlapping atoms while the offset tonal layers create visible
        # curvature without changing the covalent-radius silhouette.
        for index in shown:
            radius = radii[index]
            base_rgb = np.asarray(to_rgb(palette.get(symbols[index], "#a8adb3")))
            dark_rgb = 0.62 * base_rgb
            outer = np.column_stack(
                (
                    projected[index, 0] + radius * np.cos(angles),
                    projected[index, 1] + radius * np.sin(angles),
                    np.full_like(angles, projected[index, 2]),
                )
            )
            silhouette = Poly3DCollection(
                [outer],
                facecolor=dark_rgb,
                edgecolor="#30363b",
                linewidth=0.55,
                alpha=1.0,
            )
            silhouette.set_sort_zpos(float(projected[index, 2]))
            axis.add_collection3d(silhouette)
            for layer in range(1, 8):
                fraction = layer / 8.0
                layer_radius = radius * (1.0 - 0.075 * layer)
                offset = radius * 0.055 * layer
                # Light comes from the upper left in every camera view.
                center_x = projected[index, 0] - 0.55 * offset
                center_y = projected[index, 1] + offset
                light_mix = 0.08 + 0.50 * fraction
                layer_rgb = (1.0 - light_mix) * base_rgb + light_mix * np.ones(3)
                vertices = np.column_stack(
                    (
                        center_x + layer_radius * np.cos(angles),
                        center_y + layer_radius * np.sin(angles),
                        np.full_like(angles, projected[index, 2] + 1e-5 * layer),
                    )
                )
                shading = Poly3DCollection([vertices], facecolor=layer_rgb, edgecolor="none", alpha=1.0)
                shading.set_sort_zpos(float(projected[index, 2] + 1e-5 * layer))
                axis.add_collection3d(shading)

        overlay_z = max(projected[index, 2] + radii[index] for index in shown) + 0.15
        x_min = min(projected[index, 0] - radii[index] for index in shown)
        x_max = max(projected[index, 0] + radii[index] for index in shown)
        y_min = min(projected[index, 1] - radii[index] for index in shown)
        y_max = max(projected[index, 1] + radii[index] for index in shown)
        span = max(x_max - x_min, y_max - y_min, 1.0)
        padding = 0.04 * span
        axis.set_xlim(x_min - padding, x_max + padding)
        axis.set_ylim(y_min - padding, y_max + padding)
        axis.set_zlim(min(projected[index, 2] - radii[index] for index in shown), overlay_z + 0.1)
        axis.set_box_aspect((x_max - x_min, y_max - y_min, 0.05 * span))
        axis.set_proj_type("ortho")
        axis.view_init(elev=90, azim=-90)
        axis.axis("off")

        # Project the bond endpoints once, then draw ordinary 2D artists after
        # the complete 3D scene.  Unlike Line3D, these overlays never enter
        # mplot3d's depth sorting and are therefore guaranteed to paint over
        # every atom collection.
        projection = axis.get_proj()
        for first, second, distance in bonds:
            x3 = [projected[first, 0], projected[second, 0]]
            y3 = [projected[first, 1], projected[second, 1]]
            x2, y2, _ = proj3d.proj_transform(x3, y3, [overlay_z, overlay_z], projection)
            line = Line2D(x2, y2, transform=axis.transData, color="#30363b", linewidth=1.0, alpha=1.0, zorder=10_000, clip_on=True)
            axis.add_artist(line)
            if (first, second, distance) == labelled_bond:
                axis.text2D(
                    float(np.mean(x2)),
                    float(np.mean(y2)),
                    rf"{distance:.1f} $\AA$",
                    transform=axis.transData,
                    fontsize=7.0,
                    color="#202428",
                    zorder=10_001,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 1.0, "pad": 0.35},
                )
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.005, top=0.995, wspace=0.01)
    return fig, axes[0]


def save_adsorption_views(atoms: Atoms, adsorbate_indices: Iterable[int], output_path: str | Path, *, dpi: int = 220, **plot_kwargs: object) -> Path:
    """Save :func:`plot_adsorption_views` as a tightly cropped image."""
    import matplotlib.pyplot as plt
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, _ = plot_adsorption_views(atoms, adsorbate_indices, **plot_kwargs)
    fig.savefig(path, dpi=int(dpi), bbox_inches="tight", pad_inches=0.01, transparent=False, facecolor="white")
    plt.close(fig)
    # Re-encode as a simple opaque image.  JPEG is useful when hundreds of
    # shaded panels are embedded in one pdfTeX document because it avoids the
    # decoder instability seen with complex gradient PNGs.
    try:
        from PIL import Image

        with Image.open(path) as image:
            rgb = image.convert("RGB")
            if path.suffix.lower() in {".jpg", ".jpeg"}:
                rgb.save(path, format="JPEG", quality=92, subsampling=0, optimize=False)
            else:
                rgb.save(path, format="PNG", compress_level=1)
    except ImportError:  # pragma: no cover - Matplotlib normally provides Pillow
        pass
    return path
