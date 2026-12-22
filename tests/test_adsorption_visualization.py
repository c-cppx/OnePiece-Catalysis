from __future__ import annotations

from pathlib import Path

import matplotlib
from matplotlib.lines import Line2D
from ase import Atoms

matplotlib.use("Agg")

from onepiece.adsorption.visualization import adsorption_bonds, adsorption_neighbourhood_indices, plot_adsorption_views, prepare_adsorption_render_atoms, save_adsorption_views


def _structure() -> Atoms:
    return Atoms("Cu4CO", positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [2.5, 2.5, 0], [0, 0, 1.85], [0, 0, 3.02]], cell=[5, 5, 12], pbc=[True, True, False])


def test_adsorption_bonds_contains_surface_contact_and_internal_bond() -> None:
    pairs = {(first, second) for first, second, _ in adsorption_bonds(_structure(), [4, 5])}
    assert (4, 5) in pairs
    assert any(first in {4, 5} and second in {0, 1, 2, 3} for first, second in pairs)


def test_adsorption_neighbourhood_excludes_distant_slab_atoms() -> None:
    atoms = _structure()
    atoms += Atoms("Cu", positions=[[4.9, 4.9, -4.0]])
    bonds = adsorption_bonds(atoms, [4, 5])
    shown = adsorption_neighbourhood_indices(atoms, [4, 5], bonds)
    assert {4, 5}.issubset(shown)
    assert 6 not in shown


def test_plot_adsorption_views_creates_three_axes() -> None:
    fig, axes = plot_adsorption_views(_structure(), [4, 5])
    assert len(axes) == 3
    assert all(axis.name == "3d" for axis in axes)
    assert all(not axis.axison for axis in axes)
    assert all(len(axis.texts) == 1 for axis in axes)
    assert all(len(axis.collections) >= 3 for axis in axes)
    assert all(sum(type(child) is Line2D and child.get_zorder() == 10_000 for child in axis.get_children()) >= 2 for axis in axes)
    fig.clear()


def test_prepare_adsorption_render_atoms_repeats_and_centers_short_cell() -> None:
    prepared, adsorbate, repeats = prepare_adsorption_render_atoms(_structure(), [4, 5])
    assert repeats == (2, 2, 1)
    assert len(prepared) == 4 * 4 + 2
    center_xy = 0.5 * (prepared.cell[0, :2] + prepared.cell[1, :2])
    assert abs(prepared.positions[adsorbate, :2].mean(axis=0) - center_xy).max() < 1e-8


def test_save_adsorption_views(tmp_path: Path) -> None:
    output = save_adsorption_views(_structure(), [4, 5], tmp_path / "site.png", dpi=80)
    assert output.is_file() and output.stat().st_size > 100
