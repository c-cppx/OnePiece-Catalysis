from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ase import Atoms
from ase.calculators.vasp.vasp_auxiliary import VaspChargeDensity, VaspDos
from ase.calculators.vasp.vasp_data import PDOS_orbital_names_and_DOSCAR_column

from onepiece._compat import trapezoid
from onepiece.adsorption import assign_surface_references, primary_structure
from onepiece.evaluation import is_evaluation_frame, require_materialized_columns
from onepiece.frame_utils import ensure_name_index, row_name
from onepiece.thermo import is_gas_phase_row
from onepiece.workflow_config import ProjectWorkflowConfig, coerce_project_workflow_config

DEFAULT_VASP_VALENCE_ELECTRONS: dict[str, float] = {
    "Al": 3.0,
    "C": 4.0,
    "Ca": 8.0,
    "Cu": 11.0,
    "Ga": 3.0,
    "H": 1.0,
    "K": 7.0,
    "Mg": 2.0,
    "N": 5.0,
    "Na": 1.0,
    "Ni": 10.0,
    "O": 6.0,
    "Zn": 12.0,
}


@dataclass(frozen=True, slots=True)
class ChgcarData:
    atoms: Atoms
    charge_density: np.ndarray
    voxel_volume: float
    source_path: str
    spin_density: np.ndarray | None = None

    @property
    def grid_shape(self) -> tuple[int, int, int]:
        return tuple(int(value) for value in self.charge_density.shape)


@dataclass(frozen=True, slots=True)
class DoscarData:
    energies: np.ndarray
    total_dos: np.ndarray
    integrated_total_dos: np.ndarray
    site_dos: np.ndarray
    efermi: float
    source_path: str
    orbital_columns: dict[str, int]

    @property
    def natoms(self) -> int:
        return int(self.site_dos.shape[0]) if self.site_dos.ndim == 3 else 0

    @property
    def spin_polarized(self) -> bool:
        return self.total_dos.shape[0] == 2


LEGACY_DOS_ORBITAL_COLUMNS: dict[str, int] = {
    "s-up": 1,
    "s-down": 2,
    "py-up": 3,
    "py-down": 4,
    "pz-up": 5,
    "pz-down": 6,
    "px-up": 7,
    "px-down": 8,
    "dxy-up": 9,
    "dxy-down": 10,
    "dyz-up": 11,
    "dyz-down": 12,
    "dz2-up": 13,
    "dz2-down": 14,
    "dxz-up": 15,
    "dxz-down": 16,
    "dx2-up": 17,
    "dx2-down": 18,
}

LEGACY_DOS_NONSPIN_ORBITAL_COLUMNS: dict[str, int] = {
    "s": 1,
    "py": 2,
    "pz": 3,
    "px": 4,
    "dxy": 5,
    "dyz": 6,
    "dz2": 7,
    "dxz": 8,
    "dx2": 9,
}


def read_acf_dat(path: Path | str, *, calculation_name: str | None = None) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    with Path(path).open(errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 7:
                continue
            if not parts[0].isdigit():
                continue
            rows.append(
                {
                    "atom_index": float(parts[0]),
                    "X": float(parts[1]),
                    "Y": float(parts[2]),
                    "Z": float(parts[3]),
                    "CHARGE": float(parts[4]),
                    "MIN DISTANCES": float(parts[5]),
                    "ATOMIC VOL": float(parts[6]),
                }
            )
    table = pd.DataFrame(
        rows,
        columns=["atom_index", "X", "Y", "Z", "CHARGE", "MIN DISTANCES", "ATOMIC VOL"],
    )
    if calculation_name:
        table.insert(0, "calculation_name", str(calculation_name))
        table["atom_index"] = table["atom_index"].astype(int)
        table = table.set_index(["calculation_name", "atom_index"], drop=False)
    return table


def read_chgcar(path: Path | str, *, image: int = -1) -> ChgcarData:
    charge = VaspChargeDensity(str(path))
    atoms = charge.atoms[image]
    density = np.array(charge.chg[image], copy=True)
    spin_density = None
    if charge.chgdiff:
        spin_density = np.array(charge.chgdiff[image], copy=True)
    voxel_volume = float(atoms.get_volume() / np.prod(density.shape))
    return ChgcarData(
        atoms=atoms,
        charge_density=density,
        voxel_volume=voxel_volume,
        source_path=str(path),
        spin_density=spin_density,
    )


def integrate_atomic_electron_populations(
    chgcar: ChgcarData | Path | str,
    *,
    atom_indices: Sequence[int] | None = None,
    chunk_size: int = 20_000,
) -> np.ndarray:
    data = read_chgcar(chgcar) if isinstance(chgcar, Path | str) else chgcar
    natoms = len(data.atoms)
    if natoms == 0:
        return np.array([], dtype=float)

    density = np.asarray(data.charge_density, dtype=float)
    grid_shape = density.shape
    flat_density = density.reshape(-1)
    scaled_positions = np.asarray(data.atoms.get_scaled_positions(wrap=False), dtype=float)
    cell = np.asarray(data.atoms.cell.array, dtype=float)
    electrons = np.zeros(natoms, dtype=float)

    for start in range(0, flat_density.size, chunk_size):
        stop = min(start + chunk_size, flat_density.size)
        flat_index = np.arange(start, stop)
        ix, iy, iz = np.unravel_index(flat_index, grid_shape)
        fractional = np.column_stack(
            (
                (ix + 0.5) / grid_shape[0],
                (iy + 0.5) / grid_shape[1],
                (iz + 0.5) / grid_shape[2],
            )
        )
        delta = fractional[:, None, :] - scaled_positions[None, :, :]
        delta -= np.rint(delta)
        cartesian = delta @ cell
        distances_sq = np.einsum("...i,...i->...", cartesian, cartesian)
        nearest = np.argmin(distances_sq, axis=1)
        weights = flat_density[start:stop] * data.voxel_volume
        electrons += np.bincount(nearest, weights=weights, minlength=natoms)

    if atom_indices is None:
        return electrons
    return electrons[np.asarray(atom_indices, dtype=int)]


def read_vasp_valence_electrons(
    source_path: Path | str,
    *,
    atoms: Atoms | None = None,
    potcar_name: str = "POTCAR",
    outcar_name: str = "OUTCAR",
) -> np.ndarray | None:
    path = Path(source_path)
    calculation_dir = path if path.is_dir() else path.parent
    atoms_obj = atoms

    potcar_path = calculation_dir / potcar_name
    if potcar_path.exists():
        species_values = _parse_species_valence_values(potcar_path)
        if species_values and atoms_obj is not None:
            try:
                return _expand_species_values(atoms_obj, species_values)
            except ValueError:
                pass

    outcar_path = calculation_dir / outcar_name
    if outcar_path.exists():
        species_values = _parse_species_valence_values(outcar_path)
        if species_values and atoms_obj is not None:
            try:
                return _expand_species_values(atoms_obj, species_values)
            except ValueError:
                pass

    return None


def compute_atomic_charges(
    chgcar: ChgcarData | Path | str | Sequence[float],
    *,
    reference_electrons: Sequence[float],
) -> np.ndarray:
    if isinstance(chgcar, np.ndarray | list | tuple):
        populations = np.asarray(chgcar, dtype=float)
    else:
        populations = integrate_atomic_electron_populations(chgcar)
    reference = np.asarray(reference_electrons, dtype=float)
    if reference.shape[0] != populations.shape[0]:
        raise ValueError("reference_electrons must match the number of atoms in the CHGCAR.")
    return reference - populations


def add_element_average_bader_charge(
    frame: pd.DataFrame,
    *,
    structure_column: str = "struc",
    population_column: str = "integrated_electron_populations",
    source_column: str = "charge_source_used",
    required_source: str = "acf",
    valence_electrons: Mapping[str, float] | None = None,
    column_template: str = "average_{element}_Bader_charge_e",
    progress_callback: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Add mean per-element net charges from materialized ACF populations.

    The operation is deliberately file-independent: it never opens POTCAR,
    OUTCAR, CHGCAR, or ACF.dat. The crawler must already have materialized the
    ACF ``CHARGE`` values in ``population_column``. Net atomic charge follows
    the OnePiece convention ``valence reference - electron population``.
    """
    if structure_column not in frame.columns:
        raise ValueError(f"Structure column not found: {structure_column}")
    if "{element}" not in column_template:
        raise ValueError("Bader-charge column template must contain '{element}'")

    references = dict(DEFAULT_VASP_VALENCE_ELECTRONS)
    if valence_electrons is not None:
        references.update(
            {str(element): float(value) for element, value in valence_electrons.items()}
        )
    result = frame.copy()
    elements: set[str] = set()
    atom_tables: list[pd.DataFrame] = []
    total = len(result)
    has_source = bool(source_column) and source_column in result.columns

    for processed, (_, row) in enumerate(result.iterrows(), start=1):
        atoms = row.get(structure_column)
        if isinstance(atoms, Atoms):
            symbols = np.asarray(atoms.get_chemical_symbols(), dtype=object)
            elements.update(map(str, symbols))
            source_matches = True
            if has_source:
                source = row.get(source_column)
                source_matches = (
                    isinstance(source, str)
                    and source.strip().casefold() == required_source.strip().casefold()
                )
            try:
                populations = np.asarray(row.get(population_column), dtype=float).reshape(-1)
            except (TypeError, ValueError):
                populations = np.asarray([], dtype=float)
            if source_matches and len(populations) == len(atoms):
                atom_tables.append(
                    pd.DataFrame(
                        {
                            "_row_position": processed - 1,
                            "element": symbols.astype(str),
                            "population": populations,
                        }
                    )
                )
        if progress_callback is not None:
            progress_callback(processed, total)

    averages = pd.DataFrame(index=pd.RangeIndex(total))
    if atom_tables:
        atoms = pd.concat(atom_tables, ignore_index=True)
        atoms["valence"] = atoms["element"].map(references)
        atoms["charge"] = atoms["valence"] - atoms["population"]
        averages = atoms.pivot_table(
            index="_row_position",
            columns="element",
            values="charge",
            aggfunc="mean",
            dropna=False,
        ).reindex(pd.RangeIndex(total))
    for element in sorted(elements):
        column = column_template.format(element=element)
        result[column] = (
            averages[element].to_numpy()
            if element in averages
            else np.full(total, np.nan)
        )
    return result


def structure_xyz_multiindex_table(
    frame: pd.DataFrame,
    *,
    structure_column: str = "struc",
) -> pd.DataFrame:
    """Flatten every ASE structure into one row/atom MultiIndex table."""

    records: list[dict[str, object]] = []
    for row_position, atoms in enumerate(frame.get(structure_column, ())):
        if not isinstance(atoms, Atoms):
            continue
        positions = np.asarray(atoms.get_positions(), dtype=float)
        for atom_index, (element, xyz) in enumerate(
            zip(atoms.get_chemical_symbols(), positions, strict=True)
        ):
            records.append(
                {
                    "row_position": row_position,
                    "structure_atom_index": atom_index,
                    "element": str(element),
                    "X": float(xyz[0]),
                    "Y": float(xyz[1]),
                    "Z": float(xyz[2]),
                }
            )
    columns = [
        "row_position",
        "structure_atom_index",
        "element",
        "X",
        "Y",
        "Z",
    ]
    table = pd.DataFrame.from_records(records, columns=columns)
    if table.empty:
        return table.set_index(["row_position", "structure_atom_index"])
    return table.set_index(["row_position", "structure_atom_index"], drop=False)


def bader_xyz_multiindex_table(
    frame: pd.DataFrame,
    *,
    coordinates_column: str = "acf_coordinates_A",
    population_column: str = "integrated_electron_populations",
) -> pd.DataFrame:
    """Flatten materialized ACF coordinates and populations into one table."""

    records: list[dict[str, float | int]] = []
    for row_position, (_, row) in enumerate(frame.iterrows()):
        coordinates = np.asarray(row[coordinates_column], dtype=float).reshape(-1, 3)
        populations = np.asarray(row[population_column], dtype=float).reshape(-1)
        for atom_index, (xyz, population) in enumerate(
            zip(coordinates, populations, strict=True)
        ):
            records.append(
                {
                    "row_position": row_position,
                    "bader_atom_index": atom_index,
                    "X": float(xyz[0]),
                    "Y": float(xyz[1]),
                    "Z": float(xyz[2]),
                    "population": float(population),
                }
            )
    columns = [
        "row_position",
        "bader_atom_index",
        "X",
        "Y",
        "Z",
        "population",
    ]
    table = pd.DataFrame.from_records(records, columns=columns)
    if table.empty:
        return table.set_index(["row_position", "bader_atom_index"])
    return table.set_index(["row_position", "bader_atom_index"], drop=False)


def materialize_acf_columns(
    frame: pd.DataFrame,
    *,
    path_column: str = "Path",
    filename: str = "ACF.dat",
    coordinates_column: str = "acf_coordinates_A",
    population_column: str = "integrated_electron_populations",
    source_column: str = "charge_source_used",
) -> pd.DataFrame:
    """Read ACF coordinates and populations as an explicit enrichment step."""

    result = frame.copy()
    tables = result[path_column].map(lambda value: read_acf_dat(Path(value) / filename))
    result[coordinates_column] = tables.map(
        lambda table: table[["X", "Y", "Z"]].to_numpy(dtype=float).tolist()
    )
    result[population_column] = tables.map(
        lambda table: table["CHARGE"].to_numpy(dtype=float).tolist()
    )
    result[source_column] = "acf"
    return result


def coordinate_matched_bader_table(
    frame: pd.DataFrame,
    *,
    structure_column: str = "struc",
    coordinates_column: str = "acf_coordinates_A",
    population_column: str = "integrated_electron_populations",
    minimum_image: bool = True,
) -> pd.DataFrame:
    """Assign each materialized ACF atom to its nearest ASE structure atom."""

    structures = structure_xyz_multiindex_table(
        frame, structure_column=structure_column
    )
    bader = bader_xyz_multiindex_table(
        frame,
        coordinates_column=coordinates_column,
        population_column=population_column,
    )
    matched: list[pd.DataFrame] = []
    for row_position in range(len(frame)):
        atoms = frame.iloc[int(row_position)].get(structure_column)
        structure_rows = structures.xs(row_position, level="row_position")
        bader_rows = bader.xs(row_position, level="row_position")
        atom_xyz = structure_rows[["X", "Y", "Z"]].to_numpy(dtype=float)
        bader_xyz = bader_rows[["X", "Y", "Z"]].to_numpy(dtype=float)
        delta = bader_xyz[:, None, :] - atom_xyz[None, :, :]
        if minimum_image and np.any(atoms.pbc):
            try:
                cell = np.asarray(atoms.cell.array, dtype=float)
                fractional = delta @ np.linalg.inv(cell)
                periodic = np.asarray(atoms.pbc, dtype=bool)
                fractional[..., periodic] -= np.round(fractional[..., periodic])
                delta = fractional @ cell
            except np.linalg.LinAlgError:
                raise
        distances = np.linalg.norm(delta, axis=2)
        nearest = np.argmin(distances, axis=1)
        nearest_distances = distances[np.arange(len(bader_rows)), nearest]
        table = bader_rows.reset_index(drop=True).copy()
        table["structure_atom_index"] = structure_rows.iloc[nearest][
            "structure_atom_index"
        ].to_numpy(dtype=int)
        table["element"] = structure_rows.iloc[nearest]["element"].to_numpy()
        table["match_distance_A"] = nearest_distances
        table["row_position"] = int(row_position)
        matched.append(table)
    columns = [
        "row_position",
        "bader_atom_index",
        "structure_atom_index",
        "element",
        "X",
        "Y",
        "Z",
        "population",
        "match_distance_A",
    ]
    if not matched:
        return pd.DataFrame(columns=columns).set_index(
            ["row_position", "bader_atom_index"]
        )
    result = pd.concat(matched, ignore_index=True)[columns]
    return result.set_index(["row_position", "bader_atom_index"], drop=False)


def add_coordinate_matched_element_average_bader_charge(
    frame: pd.DataFrame,
    *,
    structure_column: str = "struc",
    coordinates_column: str = "acf_coordinates_A",
    population_column: str = "integrated_electron_populations",
    source_column: str = "charge_source_used",
    required_source: str = "acf",
    valence_electrons: Mapping[str, float] | None = None,
    column_template: str = "average_{element}_Bader_charge_e",
    progress_callback: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Add element-average Bader charges after coordinate-based atom matching."""

    if "{element}" not in column_template:
        raise ValueError("Bader-charge column template must contain '{element}'")
    references = dict(DEFAULT_VASP_VALENCE_ELECTRONS)
    if valence_electrons is not None:
        references.update(
            {str(element): float(value) for element, value in valence_electrons.items()}
        )
    result = frame.copy()
    matched = coordinate_matched_bader_table(
        result,
        structure_column=structure_column,
        coordinates_column=coordinates_column,
        population_column=population_column,
    )
    if source_column and source_column in result:
        allowed_rows = result[source_column].astype("string").str.casefold().eq(
            required_source.casefold()
        )
        matched = matched[
            matched["row_position"].map(allowed_rows.reset_index(drop=True)).fillna(False)
        ]
    matched = matched.reset_index(drop=True)
    elements = sorted(
        {
            str(symbol)
            for atoms in result[structure_column]
            if isinstance(atoms, Atoms)
            for symbol in atoms.get_chemical_symbols()
        }
    )
    matched["valence"] = matched["element"].map(references)
    matched["charge"] = matched["valence"] - matched["population"]
    averages = matched.pivot_table(
        index="row_position", columns="element", values="charge", aggfunc="mean"
    ).reindex(pd.RangeIndex(len(result)))
    maximum_distance = matched.groupby("row_position")["match_distance_A"].max()
    result["bader_coordinate_max_delta_A"] = maximum_distance.reindex(
        pd.RangeIndex(len(result))
    ).to_numpy(dtype=float)
    for element in elements:
        column = column_template.format(element=element)
        result[column] = (
            averages[element].to_numpy()
            if element in averages
            else np.full(len(result), np.nan)
        )
    if progress_callback is not None:
        progress_callback(len(result), len(result))
    return result


def acf_coordinate_deltas(
    table: pd.DataFrame,
    atoms: Atoms,
    *,
    minimum_image: bool = True,
) -> np.ndarray:
    """Return per-atom ACF-to-structure coordinate deltas in Angstrom.

    When ``minimum_image`` is true, periodic axes are compared under the
    minimum-image convention. This avoids flagging equivalent wrapped positions
    as atom-order mismatches.
    """
    if len(table) != len(atoms):
        return np.asarray([float("inf")], dtype=float)
    acf_positions = table[["X", "Y", "Z"]].to_numpy(dtype=float)
    atom_positions = np.asarray(atoms.get_positions(), dtype=float)
    cartesian_delta = acf_positions - atom_positions
    if not minimum_image or not np.any(atoms.pbc):
        return np.linalg.norm(cartesian_delta, axis=1)

    try:
        cell = np.asarray(atoms.cell.array, dtype=float)
        inverse_cell = np.linalg.inv(cell)
    except np.linalg.LinAlgError:
        return np.linalg.norm(cartesian_delta, axis=1)

    fractional_delta = cartesian_delta @ inverse_cell
    pbc = np.asarray(atoms.pbc, dtype=bool)
    fractional_delta[:, pbc] -= np.round(fractional_delta[:, pbc])
    minimum_image_delta = fractional_delta @ cell
    return np.linalg.norm(minimum_image_delta, axis=1)


def acf_coordinate_max_delta(
    table: pd.DataFrame,
    atoms: Atoms,
    *,
    minimum_image: bool = True,
) -> float:
    """Return the maximum ACF-to-structure coordinate delta in Angstrom."""
    deltas = acf_coordinate_deltas(table, atoms, minimum_image=minimum_image)
    return float(np.max(deltas)) if len(deltas) else 0.0


def add_atomic_charge_descriptors(
    frame: pd.DataFrame,
    *,
    charge_source: str = "acf",
    acf_path_column: str = "",
    chgcar_path_column: str = "",
    calculation_path_column: str = "Path",
    structure_column: str = "struc",
    acf_filename: str = "ACF.dat",
    filename: str = "CHGCAR",
    compare_structure_coordinates: bool = True,
    evaluation_mode: bool | None = None,
) -> pd.DataFrame:
    df = ensure_name_index(frame)
    if _active_evaluation_mode(frame, evaluation_mode):
        require_materialized_columns(
            df,
            ("integrated_electron_populations", "atomic_charges", "charge_source_used"),
            operation="add_atomic_charge_descriptors",
        )
        return df
    if "integrated_electron_populations" not in df.columns:
        df["integrated_electron_populations"] = None
    if "acf_coordinates_A" not in df.columns:
        df["acf_coordinates_A"] = None
    if "atomic_charges" not in df.columns:
        df["atomic_charges"] = None
    if "total_integrated_electrons" not in df.columns:
        df["total_integrated_electrons"] = np.nan
    if "charge_source_used" not in df.columns:
        df["charge_source_used"] = None
    if "charge_coordinate_max_delta_A" not in df.columns:
        df["charge_coordinate_max_delta_A"] = np.nan
    if "charge_coordinate_max_delta_raw_A" not in df.columns:
        df["charge_coordinate_max_delta_raw_A"] = np.nan
    if "charge_coordinate_validation_mode" not in df.columns:
        df["charge_coordinate_validation_mode"] = None
    if "charge_coordinate_match" not in df.columns:
        df["charge_coordinate_match"] = None
    if "charge_read_error" not in df.columns:
        df["charge_read_error"] = None

    for index, row in df.iterrows():
        atoms = _row_atoms(row, structure_column)
        try:
            populations, source_used, source_atoms, source_path, source_coordinates, coordinate_delta, raw_coordinate_delta = _resolve_atomic_populations(
                row,
                charge_source=charge_source,
                acf_path_column=acf_path_column,
                chgcar_path_column=chgcar_path_column,
                calculation_path_column=calculation_path_column,
                structure_column=structure_column,
                acf_filename=acf_filename,
                chgcar_filename=filename,
                compare_structure_coordinates=compare_structure_coordinates,
            )
        except (OSError, RuntimeError, ValueError, IndexError, AttributeError) as exc:
            df.at[index, "charge_read_error"] = f"{type(exc).__name__}: {exc}"
            continue
        if populations is None:
            continue

        df.at[index, "integrated_electron_populations"] = populations.tolist()
        if source_used == "acf":
            df.at[index, "acf_coordinates_A"] = source_coordinates.tolist()
        df.at[index, "total_integrated_electrons"] = float(populations.sum())
        df.at[index, "charge_source_used"] = source_used
        if coordinate_delta is not None:
            df.at[index, "charge_coordinate_max_delta_A"] = coordinate_delta
            df.at[index, "charge_coordinate_max_delta_raw_A"] = raw_coordinate_delta
            df.at[index, "charge_coordinate_validation_mode"] = "minimum_image"
            df.at[index, "charge_coordinate_match"] = bool(coordinate_delta < 1e-3)

        if atoms is None:
            atoms = source_atoms
        if atoms is None:
            continue
        _write_per_element_statistics(
            df,
            index,
            atoms,
            populations,
            suffix="electron_population",
        )

        valence = read_vasp_valence_electrons(source_path, atoms=atoms) if source_path is not None else None
        if valence is None:
            continue
        charges = compute_atomic_charges(populations, reference_electrons=valence)
        df.at[index, "atomic_charges"] = charges.tolist()
        _write_per_element_statistics(df, index, atoms, charges, suffix="charge")

    return df


def atomic_magnetic_moments_from_atoms(atoms: Atoms | None) -> np.ndarray | None:
    if atoms is None or atoms.__class__.__name__ != "Atoms":
        return None
    arrays = getattr(atoms, "arrays", {})
    for key in ("magmoms", "initial_magmoms"):
        values = arrays.get(key)
        if values is not None:
            data = np.asarray(values, dtype=float).reshape(-1)
            if data.shape[0] == len(atoms):
                return data
    try:
        data = np.asarray(atoms.get_initial_magnetic_moments(), dtype=float).reshape(-1)
    except Exception:
        data = np.zeros(len(atoms), dtype=float)
    if data.shape[0] != len(atoms):
        data = np.zeros(len(atoms), dtype=float)
    return data


def final_atomic_magnetic_moments_from_atoms(
    atoms: Atoms | None,
) -> np.ndarray | None:
    """Return final per-atom moments without falling back to input moments."""

    if atoms is None or atoms.__class__.__name__ != "Atoms":
        return None
    values = getattr(atoms, "arrays", {}).get("magmoms")
    if values is not None:
        data = np.asarray(values, dtype=float).reshape(-1)
        return data if data.shape[0] == len(atoms) else None
    try:
        data = np.asarray(atoms.get_magnetic_moments(), dtype=float).reshape(-1)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None
    return data if data.shape[0] == len(atoms) else None


def add_element_average_magnetization(
    frame: pd.DataFrame,
    *,
    structure_column: str = "struc",
    column_template: str = "average_{element}_magnetic_moment_muB",
    progress_callback: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Add one mean atomic magnetic-moment column per present element."""
    if structure_column not in frame.columns:
        raise ValueError(f"Structure column not found: {structure_column}")
    if "{element}" not in column_template:
        raise ValueError("Magnetization column template must contain '{element}'")

    result = frame.copy()
    elements: set[str] = set()
    atom_tables: list[pd.DataFrame] = []
    total = len(result)
    for processed, atoms in enumerate(result[structure_column], start=1):
        if isinstance(atoms, Atoms):
            symbols = np.asarray(atoms.get_chemical_symbols(), dtype=object)
            elements.update(map(str, symbols))
            moments = atomic_magnetic_moments_from_atoms(atoms)
            if moments is not None and len(moments) == len(atoms):
                atom_tables.append(
                    pd.DataFrame(
                        {
                            "_row_position": processed - 1,
                            "element": symbols.astype(str),
                            "moment": moments,
                        }
                    )
                )
        if progress_callback is not None:
            progress_callback(processed, total)

    averages = pd.DataFrame(index=pd.RangeIndex(total))
    if atom_tables:
        atoms = pd.concat(atom_tables, ignore_index=True)
        averages = atoms.pivot_table(
            index="_row_position",
            columns="element",
            values="moment",
            aggfunc="mean",
            dropna=False,
        ).reindex(pd.RangeIndex(total))
    for element in sorted(elements):
        column = column_template.format(element=element)
        result[column] = (
            averages[element].to_numpy()
            if element in averages
            else np.full(total, np.nan)
        )
    return result


def apply_atomic_information_function(
    frame: pd.DataFrame,
    *,
    function: str = "average_absolute_ni_magnetic_moment_with_zn_neighbor",
    output_column: str = "average_absolute_Ni_magnetic_moment_with_Zn_neighbor_muB",
    structure_column: str = "struc",
    neighbor_cutoff_A: float = 3.0,
) -> pd.DataFrame:
    """Apply a registered atom-table reducer once per calculation row."""

    neighbour_element_by_function = {
        "average_absolute_ni_magnetic_moment_with_zn_neighbor": "Zn",
        "average_absolute_ni_magnetic_moment_with_ga_neighbor": "Ga",
    }
    if function not in neighbour_element_by_function:
        raise ValueError(f"Unknown atomic information function: {function}")
    neighbour_element = neighbour_element_by_function[function]
    from ase.neighborlist import neighbor_list

    result = frame.copy()
    values: list[float] = []
    for atoms in result[structure_column]:
        symbols = np.asarray(atoms.get_chemical_symbols(), dtype=object)
        positions = np.asarray(atoms.get_positions(), dtype=float)
        moments = final_atomic_magnetic_moments_from_atoms(atoms)
        if moments is None:
            values.append(float("nan"))
            continue
        atom_table = pd.DataFrame(
            {
                "element": symbols,
                "x": positions[:, 0],
                "y": positions[:, 1],
                "z": positions[:, 2],
                "charge": np.nan,
                "magnetic_moment": moments,
            }
        )
        source, target = neighbor_list("ij", atoms, float(neighbor_cutoff_A))
        neighbours = pd.Series([[] for _ in range(len(atoms))], dtype=object)
        for atom_index in range(len(atoms)):
            neighbours.iloc[atom_index] = target[source == atom_index].tolist()
        atom_table["neighbors"] = neighbours
        selected = atom_table.loc[
            atom_table["element"].eq("Ni")
            & atom_table["neighbors"].map(
                lambda indices, active_symbols=symbols: any(
                    active_symbols[index] == neighbour_element for index in indices
                )
            )
        ]
        values.append(
            float(selected["magnetic_moment"].abs().sum() / len(selected))
            if len(selected)
            else float("nan")
        )
    result[output_column] = values
    return result


def add_atomic_magnetic_moment_descriptors(
    frame: pd.DataFrame,
    *,
    structure_column: str = "struc",
) -> pd.DataFrame:
    """Add atom-resolved and per-element magnetic-moment descriptors.

    Examples
    --------
    .. code-block:: python

       enriched = add_atomic_magnetic_moment_descriptors(
           frame,
           structure_column="CONTCAR",
       )
       enriched[["atomic_magnetic_moments", "total_magnetic_moment"]]
    """
    df = ensure_name_index(frame)
    if "atomic_magnetic_moments" not in df.columns:
        df["atomic_magnetic_moments"] = None
    if "total_magnetic_moment" not in df.columns:
        df["total_magnetic_moment"] = np.nan

    for index, row in df.iterrows():
        atoms = _row_atoms(row, structure_column)
        moments = atomic_magnetic_moments_from_atoms(atoms)
        if moments is None:
            continue
        df.at[index, "atomic_magnetic_moments"] = moments.tolist()
        df.at[index, "total_magnetic_moment"] = float(moments.sum())
        _write_per_element_statistics(df, index, atoms, moments, suffix="magnetic_moment")

    return df


def add_adsorbate_charge_descriptors(
    frame: pd.DataFrame,
    *,
    charge_source: str = "acf",
    acf_path_column: str = "",
    chgcar_path_column: str = "",
    calculation_path_column: str = "Path",
    structure_column: str = "struc",
    acf_filename: str = "ACF.dat",
    filename: str = "CHGCAR",
    config: ProjectWorkflowConfig | Mapping[str, Any] | None = None,
    evaluation_mode: bool | None = None,
) -> pd.DataFrame:
    active_evaluation_mode = _active_evaluation_mode(frame, evaluation_mode)
    workflow_config = coerce_project_workflow_config(config)
    df = assign_surface_references(
        ensure_name_index(frame),
        **workflow_config.reference_assignment_kwargs(),
    )
    df = add_atomic_charge_descriptors(
        df,
        charge_source=charge_source,
        acf_path_column=acf_path_column,
        chgcar_path_column=chgcar_path_column,
        calculation_path_column=calculation_path_column,
        structure_column=structure_column,
        acf_filename=acf_filename,
        filename=filename,
        evaluation_mode=active_evaluation_mode,
    )
    df = add_atomic_magnetic_moment_descriptors(df, structure_column=structure_column)
    df["primary_atoms"] = df.apply(
        lambda row: primary_structure(row, structure_columns=(structure_column, "CONTCAR", "structure", "atoms")),
        axis=1,
    )
    surface_rows = df.loc[
        df["Name"].astype(str).eq(df["surface_ref_name"].astype(str)) & df["primary_atoms"].notna()
    ][["Name", "primary_atoms", "integrated_electron_populations", "atomic_charges", "atomic_magnetic_moments"]].drop_duplicates("Name")
    surface_atom_map = surface_rows.set_index("Name")["primary_atoms"].to_dict()
    surface_population_map = surface_rows.set_index("Name")["integrated_electron_populations"].to_dict()
    surface_charge_map = surface_rows.set_index("Name")["atomic_charges"].to_dict()

    gas_reference_map = _gas_phase_charge_references(df)
    gas_charge_reference_map = _gas_phase_atomic_array_references(df, "atomic_charges")
    gas_magnetic_moment_reference_map = _gas_phase_atomic_array_references(df, "atomic_magnetic_moments")
    surface_magnetic_moment_map = surface_rows.set_index("Name")["atomic_magnetic_moments"].to_dict()

    for column in (
        "adsorbate_atom_indices",
        "surface_atom_indices",
        "adsorbate_integrated_electrons",
        "surface_integrated_electrons",
        "surface_integrated_electrons_delta_vs_ref",
        "adsorbate_reference_integrated_electrons",
        "adsorbate_integrated_electrons_delta_vs_ref",
        "surface_reference_mode",
        "adsorbate_reference_mode",
    ):
        if column not in df.columns:
            df[column] = np.nan if "electrons" in column else None
    for column in (
        "adsorbate_net_charge_e",
        "surface_net_charge_e",
        "surface_net_charge_delta_vs_ref_e",
        "adsorbate_reference_charge_e",
        "adsorbate_charge_delta_vs_ref_e",
        "charge_balance_residual_e",
    ):
        if column not in df.columns:
            df[column] = np.nan
    for column in (
        "atomic_charge_delta_vs_surface_ref_e",
        "atomic_charge_delta_vs_gas_ref_e",
        "atomic_charge_delta_vs_valence_ref_e",
        "atomic_magnetic_moment_delta_vs_surface_ref",
        "atomic_magnetic_moment_delta_vs_gas_ref",
    ):
        if column not in df.columns:
            df[column] = None

    for index, row in df.iterrows():
        atoms = row.get("primary_atoms")
        surface_atoms = surface_atom_map.get(row.get("surface_ref_name"))
        populations = _as_array(row.get("integrated_electron_populations"))
        charges = _as_array(row.get("atomic_charges"))
        magnetic_moments = _as_array(row.get("atomic_magnetic_moments"))
        if atoms is None or surface_atoms is None or populations is None:
            continue
        natoms = len(atoms)

        surface_indices = matched_surface_atom_indices_from_structures(atoms, surface_atoms)
        if len(surface_indices) == len(atoms):
            continue
        adsorbate_indices = [i for i in range(len(atoms)) if i not in set(surface_indices)]

        df.at[index, "adsorbate_atom_indices"] = list(adsorbate_indices)
        df.at[index, "surface_atom_indices"] = list(surface_indices)

        adsorbate_integrated = float(populations[adsorbate_indices].sum())
        surface_integrated = float(populations[surface_indices].sum())
        df.at[index, "adsorbate_integrated_electrons"] = adsorbate_integrated
        df.at[index, "surface_integrated_electrons"] = surface_integrated

        surface_ref_populations = _as_array(surface_population_map.get(row.get("surface_ref_name")))
        if surface_ref_populations is not None:
            df.at[index, "surface_integrated_electrons_delta_vs_ref"] = (
                surface_integrated - float(surface_ref_populations.sum())
            )
            df.at[index, "surface_reference_mode"] = "surface_reference"

        if charges is not None:
            df.at[index, "atomic_charge_delta_vs_valence_ref_e"] = charges.tolist()
            adsorbate_net_charge = float(charges[adsorbate_indices].sum())
            surface_net_charge = float(charges[surface_indices].sum())
            df.at[index, "adsorbate_net_charge_e"] = adsorbate_net_charge
            df.at[index, "surface_net_charge_e"] = surface_net_charge

            surface_ref_charges = _as_array(surface_charge_map.get(row.get("surface_ref_name")))
            if surface_ref_charges is not None:
                df.at[index, "surface_net_charge_delta_vs_ref_e"] = (
                    surface_net_charge - float(surface_ref_charges.sum())
                )
                df.at[index, "atomic_charge_delta_vs_surface_ref_e"] = _aligned_reference_difference_vector(
                    charges,
                    surface_ref_charges,
                    natoms=natoms,
                    target_indices=surface_indices,
                )

        if magnetic_moments is not None:
            surface_ref_magnetic_moments = _as_array(surface_magnetic_moment_map.get(row.get("surface_ref_name")))
            if surface_ref_magnetic_moments is not None:
                df.at[index, "atomic_magnetic_moment_delta_vs_surface_ref"] = _aligned_reference_difference_vector(
                    magnetic_moments,
                    surface_ref_magnetic_moments,
                    natoms=natoms,
                    target_indices=surface_indices,
                )

        reference_mode = None
        reference_electrons = np.nan
        reference_charge = np.nan
        adsorbate_label = str(row.get("adsorbate", "")).strip()
        gas_reference = gas_reference_map.get(adsorbate_label)
        if gas_reference is not None:
            reference_mode = "gas_phase"
            reference_electrons = float(gas_reference.get("integrated_electrons", np.nan))
            reference_charge = float(gas_reference.get("net_charge", np.nan))
        elif not active_evaluation_mode:
            charge_path = _resolve_existing_charge_path(
                row,
                charge_source=charge_source,
                acf_path_column=acf_path_column,
                explicit_column=chgcar_path_column,
                calculation_path_column=calculation_path_column,
                acf_filename=acf_filename,
                filename=filename,
            )
            if charge_path is not None and charge_path.exists():
                valence = read_vasp_valence_electrons(charge_path, atoms=atoms)
                if valence is not None:
                    reference_mode = "valence"
                    reference_electrons = float(np.asarray(valence)[adsorbate_indices].sum())
                    reference_charge = 0.0

        gas_charge_reference = _as_array(gas_charge_reference_map.get(adsorbate_label))
        if charges is not None and gas_charge_reference is not None:
            df.at[index, "atomic_charge_delta_vs_gas_ref_e"] = _aligned_reference_difference_vector(
                charges,
                gas_charge_reference,
                natoms=natoms,
                target_indices=adsorbate_indices,
            )

        gas_magnetic_reference = _as_array(gas_magnetic_moment_reference_map.get(adsorbate_label))
        if magnetic_moments is not None and gas_magnetic_reference is not None:
            df.at[index, "atomic_magnetic_moment_delta_vs_gas_ref"] = _aligned_reference_difference_vector(
                magnetic_moments,
                gas_magnetic_reference,
                natoms=natoms,
                target_indices=adsorbate_indices,
            )

        if reference_mode is not None:
            df.at[index, "adsorbate_reference_mode"] = reference_mode
            df.at[index, "adsorbate_reference_integrated_electrons"] = reference_electrons
            df.at[index, "adsorbate_integrated_electrons_delta_vs_ref"] = (
                adsorbate_integrated - reference_electrons
            )
            if pd.notna(df.at[index, "adsorbate_net_charge_e"]):
                df.at[index, "adsorbate_reference_charge_e"] = reference_charge
                df.at[index, "adsorbate_charge_delta_vs_ref_e"] = (
                    float(df.at[index, "adsorbate_net_charge_e"]) - reference_charge
                )

        if pd.notna(df.at[index, "adsorbate_net_charge_e"]) and pd.notna(
            df.at[index, "surface_net_charge_delta_vs_ref_e"]
        ):
            df.at[index, "charge_balance_residual_e"] = (
                float(df.at[index, "adsorbate_net_charge_e"])
                + float(df.at[index, "surface_net_charge_delta_vs_ref_e"])
            )

    return df


def add_atomic_reference_difference_descriptors(
    frame: pd.DataFrame,
    *,
    charge_source: str = "acf",
    acf_path_column: str = "",
    chgcar_path_column: str = "",
    calculation_path_column: str = "Path",
    structure_column: str = "struc",
    acf_filename: str = "ACF.dat",
    filename: str = "CHGCAR",
    evaluation_mode: bool | None = None,
) -> pd.DataFrame:
    """Add adsorbate/surface charge differences relative to reference rows.

    Examples
    --------
    .. code-block:: python

       enriched = add_atomic_reference_difference_descriptors(
           frame,
           structure_column="CONTCAR",
           acf_path_column="acf_path",
       )
       enriched[["adsorbate_charge_delta_vs_ref_e", "charge_balance_residual_e"]]
    """
    return add_adsorbate_charge_descriptors(
        frame,
        charge_source=charge_source,
        acf_path_column=acf_path_column,
        chgcar_path_column=chgcar_path_column,
        calculation_path_column=calculation_path_column,
        structure_column=structure_column,
        acf_filename=acf_filename,
        filename=filename,
        evaluation_mode=evaluation_mode,
    )


def read_doscar(path: Path | str, *, shift_to_fermi: bool = True) -> DoscarData:
    path = Path(path)
    efermi = _read_doscar_fermi_level(path)
    raw = VaspDos(str(path), efermi=0.0)

    energies = np.array(raw.energy, copy=True)
    total_dos = np.asarray(raw.dos, dtype=float)
    total_dos = total_dos[np.newaxis, :] if total_dos.ndim == 1 else total_dos
    integrated = np.asarray(raw.integrated_dos, dtype=float)
    integrated = integrated[np.newaxis, :] if integrated.ndim == 1 else integrated

    site_dos = np.asarray(getattr(raw, "_site_dos", np.empty((0, 0, 0))), dtype=float)
    if site_dos.ndim != 3:
        site_dos = np.empty((0, 0, 0), dtype=float)

    if shift_to_fermi:
        energies = energies - efermi
        if site_dos.size:
            site_dos[:, 0, :] = site_dos[:, 0, :] - efermi

    orbital_columns = PDOS_orbital_names_and_DOSCAR_column.get(site_dos.shape[1], {}).copy()
    return DoscarData(
        energies=energies,
        total_dos=total_dos,
        integrated_total_dos=integrated,
        site_dos=site_dos,
        efermi=efermi,
        source_path=str(path),
        orbital_columns=orbital_columns,
    )


def read_legacy_dos_files(
    path: Path | str,
    *,
    atoms: Atoms | None = None,
    total_filename: str = "DOS0",
    site_prefix: str = "DOS",
    energy_shift: float = 0.0,
    allow_missing_total: bool = False,
) -> DoscarData:
    """Read legacy ``DOS0``/``DOS1``-style VASP PDOS files.

    Older OnePiece calculation folders often contain a compact total DOS file
    named ``DOS0`` plus one atom-projected file per atom named ``DOS1``,
    ``DOS2``, and so on. Those files are usually already Fermi-aligned by the
    post-processing script that produced them. ``energy_shift`` can be supplied
    when a dataset needs an additional constant shift.

    Spin-down channels in spin-resolved legacy files are written as negative
    values for plotting. The reader stores both spin channels as positive DOS
    values so existing ``spin="sum"``, ``"up"``, and ``"down"`` selectors
    behave like the DOSCAR reader. Some non-spin legacy folders contain only
    ``DOS1``... site files; set ``allow_missing_total=True`` to derive a
    projected total from those site files for workflows that only need PDOS.
    """
    source = Path(path)
    calculation_dir = source.parent if source.is_file() else source
    total_path = source if source.is_file() and source.name == total_filename else calculation_dir / total_filename
    site_paths = _legacy_site_dos_paths(
        calculation_dir,
        natoms=len(atoms) if atoms is not None else None,
        site_prefix=site_prefix,
    )
    if atoms is not None and len(site_paths) != len(atoms):
        raise ValueError(
            f"Found {len(site_paths)} legacy site-projected DOS files in {calculation_dir}; "
            f"expected {len(atoms)} for the supplied structure."
        )
    if not site_paths:
        raise ValueError(f"No legacy site-projected DOS files found in {calculation_dir}.")

    first_site_raw = _load_legacy_dos_table(site_paths[0], min_columns=10)
    if first_site_raw.shape[1] >= 19:
        orbital_columns = LEGACY_DOS_ORBITAL_COLUMNS.copy()
        site_column_count = 19
        spin_resolved = True
    elif first_site_raw.shape[1] >= 10:
        orbital_columns = LEGACY_DOS_NONSPIN_ORBITAL_COLUMNS.copy()
        site_column_count = 10
        spin_resolved = False
    else:
        raise ValueError(
            f"Legacy DOS file {site_paths[0]} has {first_site_raw.shape[1]} columns; "
            "expected either 10 non-spin or 19 spin-resolved columns."
        )

    total_raw = _load_legacy_dos_table(total_path, min_columns=3) if total_path.exists() else None
    if total_raw is not None:
        energies = np.asarray(total_raw[:, 0], dtype=float) - float(energy_shift)
    elif allow_missing_total:
        energies = np.asarray(first_site_raw[:, 0], dtype=float) - float(energy_shift)
    else:
        raise FileNotFoundError(f"Legacy total DOS file not found: {total_path}")

    if total_raw is None:
        total_dos = np.zeros((2 if spin_resolved else 1, energies.size), dtype=float)
        integrated_total_dos = np.zeros_like(total_dos)
    elif spin_resolved:
        total_dos = np.vstack(
            [
                np.asarray(total_raw[:, 1], dtype=float),
                _legacy_positive_down_channel(total_raw[:, 2]),
            ]
        )
        if total_raw.shape[1] >= 5:
            integrated_total_dos = np.vstack(
                [
                    np.asarray(total_raw[:, 3], dtype=float),
                    _legacy_positive_down_channel(total_raw[:, 4]),
                ]
            )
        else:
            integrated_total_dos = np.zeros_like(total_dos)
    else:
        total_dos = np.asarray(total_raw[:, 1], dtype=float)[np.newaxis, :]
        integrated_total_dos = (
            np.asarray(total_raw[:, 2], dtype=float)[np.newaxis, :]
            if total_raw.shape[1] >= 3
            else np.zeros_like(total_dos)
        )

    site_dos = np.zeros((len(site_paths), site_column_count, energies.size), dtype=float)
    for atom_index, site_path in enumerate(site_paths):
        site_raw = (
            first_site_raw
            if atom_index == 0
            else _load_legacy_dos_table(site_path, min_columns=site_column_count)
        )
        if site_raw.shape[0] != energies.size or not np.allclose(site_raw[:, 0] - float(energy_shift), energies):
            raise ValueError(f"Energy grid in {site_path} does not match {total_path}.")
        site_dos[atom_index, 0, :] = energies
        for column in range(1, site_column_count):
            values = np.asarray(site_raw[:, column], dtype=float)
            site_dos[atom_index, column, :] = (
                _legacy_positive_down_channel(values)
                if spin_resolved and column % 2 == 0
                else values
            )

    if total_raw is None:
        total_dos = _legacy_projected_total_dos(site_dos, spin_resolved=spin_resolved)
        integrated_total_dos = np.zeros_like(total_dos)

    return DoscarData(
        energies=energies,
        total_dos=total_dos,
        integrated_total_dos=integrated_total_dos,
        site_dos=site_dos,
        efermi=float(energy_shift),
        source_path=str(total_path if total_raw is not None else site_paths[0]),
        orbital_columns=orbital_columns,
    )


def integrate_total_dos(
    doscar: DoscarData | Path | str,
    *,
    energy_window: tuple[float, float] = (-np.inf, 0.0),
    spin: str = "sum",
) -> float:
    data = read_doscar(doscar) if isinstance(doscar, Path | str) else doscar
    values = _select_total_dos_channel(data.total_dos, spin)
    return _integrate_signal(data.energies, values, energy_window)


def integrate_projected_dos(
    doscar: DoscarData | Path | str,
    *,
    atom_indices: Sequence[int] | None = None,
    orbitals: str | Sequence[str] | None = None,
    energy_window: tuple[float, float] = (-np.inf, 0.0),
    spin: str = "sum",
) -> float:
    data = read_doscar(doscar) if isinstance(doscar, Path | str) else doscar
    if data.site_dos.size == 0:
        raise ValueError("DOSCAR does not contain site-projected DOS blocks.")

    selected_atoms = (
        np.arange(data.natoms, dtype=int)
        if atom_indices is None
        else np.asarray(atom_indices, dtype=int)
    )
    orbital_columns = _resolve_orbital_columns(data, orbitals=orbitals, spin=spin)
    signal = np.zeros_like(data.energies, dtype=float)
    for atom_index in selected_atoms:
        for orbital_column in orbital_columns:
            signal += data.site_dos[atom_index, orbital_column, :]
    return _integrate_signal(data.energies, signal, energy_window)


def add_projected_dos_descriptors(
    frame: pd.DataFrame,
    integrations: Sequence[dict[str, object]],
    *,
    doscar_path_column: str = "",
    calculation_path_column: str = "Path",
    structure_column: str = "struc",
    filename: str = "DOSCAR",
    evaluation_mode: bool | None = None,
) -> pd.DataFrame:
    df = ensure_name_index(frame)
    output_columns = tuple(str(spec["column"]) for spec in integrations)
    if _active_evaluation_mode(frame, evaluation_mode):
        require_materialized_columns(
            df,
            output_columns,
            operation="add_projected_dos_descriptors",
        )
        return df

    for spec in integrations:
        column = str(spec["column"])
        if column not in df.columns:
            df[column] = np.nan

    for index, row in df.iterrows():
        doscar_path = _resolve_row_file_path(
            row,
            explicit_column=doscar_path_column,
            calculation_path_column=calculation_path_column,
            filename=filename,
        )
        if doscar_path is None or not doscar_path.exists():
            continue

        doscar = read_doscar(doscar_path)
        atoms = _row_atoms(row, structure_column)

        for spec in integrations:
            atom_indices = spec.get("atom_indices")
            if atom_indices is None and spec.get("elements") is not None:
                if atoms is None:
                    raise ValueError(
                        f"Integration '{spec['column']}' selects elements but no structure is available."
                    )
                atom_indices = _atom_indices_for_elements(atoms, spec["elements"])

            energy_window = tuple(spec.get("energy_window", (-np.inf, 0.0)))
            df.at[index, str(spec["column"])] = float(
                integrate_projected_dos(
                    doscar,
                    atom_indices=atom_indices,
                    orbitals=spec.get("orbitals"),
                    energy_window=(float(energy_window[0]), float(energy_window[1])),
                    spin=str(spec.get("spin", "sum")),
                )
            )

    return df


def atomic_charge_long_table(
    frame: pd.DataFrame,
    *,
    structure_column: str = "struc",
) -> pd.DataFrame:
    """Expand atomic populations/charges into a MultiIndex table keyed by calculation name."""
    df = ensure_name_index(frame)
    rows: list[dict[str, object]] = []
    for _, row in df.iterrows():
        name = row_name(row)
        atoms = _row_atoms(row, structure_column)
        populations = _as_array(row.get("integrated_electron_populations"))
        charges = _as_array(row.get("atomic_charges"))
        magnetic_moments = _as_array(row.get("atomic_magnetic_moments"))
        if atoms is None or populations is None:
            continue
        positions = np.asarray(atoms.get_positions(), dtype=float)
        symbols = atoms.get_chemical_symbols()
        for atom_index, symbol in enumerate(symbols):
            rows.append(
                {
                    "calculation_name": name,
                    "atom_index": int(atom_index),
                    "element": symbol,
                    "x": float(positions[atom_index, 0]),
                    "y": float(positions[atom_index, 1]),
                    "z": float(positions[atom_index, 2]),
                    "integrated_electron_population": float(populations[atom_index]),
                    "atomic_charge": float(charges[atom_index]) if charges is not None and atom_index < len(charges) else np.nan,
                    "atomic_magnetic_moment": float(magnetic_moments[atom_index]) if magnetic_moments is not None and atom_index < len(magnetic_moments) else np.nan,
                }
            )
    table = pd.DataFrame(rows)
    if table.empty:
        return pd.DataFrame(
            columns=[
                "calculation_name",
                "atom_index",
                "element",
                "x",
                "y",
                "z",
                "integrated_electron_population",
                "atomic_charge",
                "atomic_magnetic_moment",
            ]
        ).set_index(["calculation_name", "atom_index"], drop=False)
    return table.set_index(["calculation_name", "atom_index"], drop=False)


def doscar_projected_long_table(
    doscar: DoscarData | Path | str,
    *,
    calculation_name: str,
) -> pd.DataFrame:
    """Return site-projected DOS as a long MultiIndex table with calculation name first."""
    data = read_doscar(doscar) if isinstance(doscar, Path | str) else doscar
    if data.site_dos.size == 0 or not data.orbital_columns:
        return pd.DataFrame(
            columns=["calculation_name", "atom_index", "orbital", "energy_index", "energy_eV", "pdos"]
        ).set_index(["calculation_name", "atom_index", "orbital", "energy_index"], drop=False)
    rows: list[dict[str, object]] = []
    for atom_index in range(data.natoms):
        for orbital, orbital_column in data.orbital_columns.items():
            signal = np.asarray(data.site_dos[atom_index, orbital_column, :], dtype=float)
            for energy_index, (energy, value) in enumerate(zip(data.energies, signal, strict=False)):
                rows.append(
                    {
                        "calculation_name": calculation_name,
                        "atom_index": int(atom_index),
                        "orbital": orbital,
                        "energy_index": int(energy_index),
                        "energy_eV": float(energy),
                        "pdos": float(value),
                    }
                )
    return pd.DataFrame(rows).set_index(["calculation_name", "atom_index", "orbital", "energy_index"], drop=False)


def element_orbital_pdos_table(
    doscar: DoscarData | Path | str,
    atoms: Atoms,
    *,
    orbitals: Sequence[str] = ("s", "p", "d"),
    spin: str = "sum",
    normalization: str = "per_atom",
) -> pd.DataFrame:
    """Aggregate site-projected DOS by element and orbital shell.

    The returned table is long-form and Fermi-aligned when ``doscar`` is read
    from disk through :func:`read_doscar`. Shell selectors such as ``"p"`` and
    ``"d"`` include component-resolved DOSCAR columns such as ``px/py/pz`` and
    ``dxy/dyz/dz2/dxz/dx2``. Use ``spin="signed"`` to return spin-up rows as
    positive PDOS and spin-down rows as negative PDOS.
    """
    data = read_doscar(doscar) if isinstance(doscar, Path | str) else doscar
    if data.site_dos.size == 0:
        raise ValueError("DOSCAR does not contain site-projected DOS blocks.")
    if len(atoms) != data.natoms:
        raise ValueError(
            f"Structure atom count ({len(atoms)}) does not match DOSCAR atom count ({data.natoms})."
        )

    normalization_mode = str(normalization).lower()
    if normalization_mode not in {"sum", "per_atom"}:
        raise ValueError("normalization must be 'sum' or 'per_atom'.")

    symbols = np.asarray(atoms.get_chemical_symbols())
    elements = list(dict.fromkeys(str(symbol) for symbol in symbols))
    orbital_requests = tuple(str(orbital).lower() for orbital in orbitals)
    rows: list[dict[str, object]] = []

    spin_components = _pdos_table_spin_components(data, spin)

    for element in elements:
        atom_indices = np.flatnonzero(symbols == element)
        if atom_indices.size == 0:
            continue
        for orbital in orbital_requests:
            for spin_label, column_spin, spin_sign in spin_components:
                orbital_columns = _orbital_columns_for_shell(data, orbital, spin=column_spin)
                if not orbital_columns:
                    continue
                signal = np.asarray(data.site_dos[np.ix_(atom_indices, orbital_columns)], dtype=float)
                pdos = signal.sum(axis=(0, 1)) * float(spin_sign)
                if normalization_mode == "per_atom":
                    pdos = pdos / float(atom_indices.size)
                for energy_index, (energy, value) in enumerate(zip(data.energies, pdos, strict=False)):
                    rows.append(
                        {
                            "element": element,
                            "orbital": orbital,
                            "energy_index": int(energy_index),
                            "energy_eV": float(energy),
                            "pdos": float(value),
                            "atom_count": int(atom_indices.size),
                            "spin": spin_label,
                            "spin_sign": float(spin_sign),
                            "normalization": normalization_mode,
                        }
                    )

    table = pd.DataFrame(
        rows,
        columns=[
            "element",
            "orbital",
            "energy_index",
            "energy_eV",
            "pdos",
            "atom_count",
            "spin",
            "spin_sign",
            "normalization",
        ],
    )
    if table.empty:
        return table.set_index(["element", "orbital", "energy_index"], drop=False)
    return table.set_index(["element", "orbital", "energy_index"], drop=False)


def plot_element_orbital_pdos(
    doscar: DoscarData | Path | str | pd.DataFrame,
    *,
    atoms: Atoms | None = None,
    orbitals: Sequence[str] = ("s", "p", "d"),
    spin: str = "sum",
    normalization: str = "sum",
    energy_window: tuple[float, float] | None = (-8.0, 4.0),
    include_total_dos: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    save_path: Path | str | None = None,
    dpi: int = 300,
) -> tuple[Any, np.ndarray]:
    """Plot element- and shell-resolved PDOS from a DOSCAR or PDOS table.

    The default design overlays all element/orbital traces in one Fermi-aligned
    panel and adds the total DOS when a raw DOSCAR is provided. With
    ``spin="signed"``, spin-up is plotted on the positive axis and spin-down on
    the negative axis.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_rgb
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError(
            "plot_element_orbital_pdos requires matplotlib. Install onepiece[dev], "
            "onepiece[studio], or onepiece[docs]."
        ) from exc

    data: DoscarData | None = None
    if isinstance(doscar, pd.DataFrame):
        table = doscar.copy()
    else:
        if atoms is None:
            raise ValueError("atoms must be provided when plotting directly from a DOSCAR.")
        data = read_doscar(doscar) if isinstance(doscar, Path | str) else doscar
        table = element_orbital_pdos_table(
            data,
            atoms,
            orbitals=orbitals,
            spin=spin,
            normalization=normalization,
        )
    if table.empty:
        raise ValueError("No element/orbital PDOS rows are available to plot.")

    required_columns = {"element", "orbital", "energy_eV", "pdos", "atom_count", "normalization"}
    missing_columns = required_columns - set(table.columns)
    if missing_columns:
        raise ValueError(f"PDOS table is missing required columns: {sorted(missing_columns)}")

    plot_table = table.reset_index(drop=True)
    if energy_window is not None:
        emin, emax = float(energy_window[0]), float(energy_window[1])
        plot_table = plot_table.loc[
            (plot_table["energy_eV"].astype(float) >= emin)
            & (plot_table["energy_eV"].astype(float) <= emax)
        ].copy()
    if plot_table.empty:
        raise ValueError("No PDOS rows remain inside the requested energy window.")

    elements = list(dict.fromkeys(plot_table["element"].astype(str)))
    requested_orbitals = [str(orbital).lower() for orbital in orbitals]
    present_orbitals = [
        orbital
        for orbital in requested_orbitals
        if orbital in set(plot_table["orbital"].astype(str))
    ]
    if not present_orbitals:
        present_orbitals = list(dict.fromkeys(plot_table["orbital"].astype(str)))

    base_palette = ("#245A88", "#B34B42", "#2C7A5B", "#765AA6", "#A66A2C", "#4F6575")
    orbital_styles = {
        "s": {"shade": 0.52, "linestyle": ":", "linewidth": 1.25, "alpha": 0.95},
        "p": {"shade": 0.26, "linestyle": "--", "linewidth": 1.45, "alpha": 0.95},
        "d": {"shade": 0.0, "linestyle": "-", "linewidth": 1.95, "alpha": 0.98},
    }

    def trace_color(element: str, orbital: str) -> tuple[float, float, float]:
        base = np.asarray(to_rgb(base_palette[elements.index(element) % len(base_palette)]))
        amount = float(orbital_styles.get(orbital, {"shade": 0.12})["shade"])
        return tuple(base * (1.0 - amount) + np.ones(3) * amount)

    if figsize is None:
        figsize = (7.2, 4.35)
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    figure_title_top = 0.91 if title else 0.98

    normalization_label = str(plot_table["normalization"].dropna().iloc[0])
    spin_request = str(spin).lower()
    signed_plot = bool(np.nanmin(plot_table["pdos"].to_numpy(dtype=float)) < 0.0)
    total_traces: list[tuple[np.ndarray, np.ndarray, str]] = []
    if include_total_dos and data is not None:
        total_energies = np.asarray(data.energies, dtype=float)
        if spin_request in {"signed", "split"} and data.spin_polarized:
            raw_total_traces = [
                (total_energies, np.asarray(data.total_dos[0], dtype=float), "Total DOS up"),
                (total_energies, -np.asarray(data.total_dos[1], dtype=float), "Total DOS down"),
            ]
        else:
            raw_total_traces = [
                (
                    total_energies,
                    _select_total_dos_channel(data.total_dos, spin).astype(float, copy=False),
                    "Total DOS",
                )
            ]
        if energy_window is not None:
            emin, emax = float(energy_window[0]), float(energy_window[1])
            total_mask = (total_energies >= emin) & (total_energies <= emax)
            for energies, values, label in raw_total_traces:
                total_traces.append((energies[total_mask], values[total_mask], label))
        else:
            total_traces = raw_total_traces
        total_traces = [
            (energies, values, label)
            for energies, values, label in total_traces
            if energies.size
        ]

    for element in elements:
        element_rows = plot_table.loc[plot_table["element"].astype(str) == element]
        for orbital in present_orbitals:
            orbital_rows = element_rows.loc[element_rows["orbital"].astype(str) == orbital]
            if orbital_rows.empty:
                continue
            spin_groups = (
                orbital_rows.groupby("spin", sort=False)
                if "spin" in orbital_rows.columns
                else [("", orbital_rows)]
            )
            for spin_label, trace in spin_groups:
                trace = trace.sort_values("energy_eV")
                style = orbital_styles.get(
                    orbital,
                    {"linestyle": "-", "linewidth": 1.45, "alpha": 0.92},
                )
                color = trace_color(element, orbital)
                spin_text = str(spin_label)
                label = f"{element} {orbital}"
                if signed_plot and spin_text == "down":
                    label = "_nolegend_"
                ax.plot(
                    trace["energy_eV"].to_numpy(dtype=float),
                    trace["pdos"].to_numpy(dtype=float),
                    color=color,
                    linewidth=float(style["linewidth"]),
                    linestyle=str(style["linestyle"]),
                    alpha=float(style["alpha"]),
                    label=label,
                    zorder=4 if orbital == "d" else 3,
                )

    ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.1, alpha=0.72, zorder=5)
    ax.axhline(0.0, color="#222222", linewidth=0.8, alpha=0.6, zorder=5)
    ax.grid(True, color="#D9DEE7", linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#A7B0BC")
    ax.spines["bottom"].set_color("#A7B0BC")
    ax.tick_params(axis="both", labelsize=8.5, colors="#30343B")

    total_ax = None
    if total_traces:
        total_ax = ax.twinx()
        total_ax.patch.set_alpha(0.0)
        total_ax.set_zorder(ax.get_zorder() - 1)
        ax.set_zorder(total_ax.get_zorder() + 1)
        ax.patch.set_visible(False)
        for _, (energies, values, label) in enumerate(total_traces):
            total_ax.plot(
                energies,
                values,
                color="#4B5563",
                linewidth=1.65,
                linestyle="--" if label.endswith("down") else "-",
                alpha=0.72,
                label=label,
                zorder=1,
            )
        total_ax.spines["top"].set_visible(False)
        total_ax.spines["left"].set_visible(False)
        total_ax.spines["right"].set_color("#7B8794")
        total_ax.tick_params(axis="y", labelsize=8.5, colors="#4A5563")
        total_ax.grid(False)
        total_ax.set_ylabel("Total DOS [states/eV]", fontsize=9.5, color="#4A5563")
        total_values = np.concatenate([values for _, values, _ in total_traces])
        if np.nanmin(total_values) < 0.0:
            total_limit = float(np.nanmax(np.abs(total_values)))
            total_ax.set_ylim(bottom=-max(total_limit * 1.12, 1.0e-9), top=max(total_limit * 1.12, 1.0e-9))
        else:
            total_max = float(np.nanmax(total_values))
            total_ax.set_ylim(bottom=0.0, top=max(total_max * 1.12, 1.0e-9))

    element_counts = (
        plot_table[["element", "atom_count"]]
        .drop_duplicates()
        .assign(atom_count=lambda frame: frame["atom_count"].astype(int))
    )
    count_text = "  |  ".join(
        f"{row.element} n={row.atom_count}" for row in element_counts.itertuples(index=False)
    )
    if signed_plot:
        count_text = f"{count_text}  |  spin up +, spin down -"
    ax.text(
        0.012,
        0.94,
        count_text,
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=8.8,
        color="#30343B",
    )

    y_values = plot_table["pdos"].to_numpy(dtype=float)
    if np.nanmin(y_values) < 0.0:
        ylimit = float(np.nanmax(np.abs(y_values)))
        ax.set_ylim(bottom=-max(ylimit * 1.12, 1.0e-9), top=max(ylimit * 1.12, 1.0e-9))
    else:
        ymax = float(np.nanmax(y_values))
        ax.set_ylim(bottom=0.0, top=max(ymax * 1.12, 1.0e-9))

    ylabel = "PDOS per atom [states/eV]" if normalization_label == "per_atom" else "PDOS [states/eV]"
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_xlabel("Energy relative to Fermi level [eV]", fontsize=9.5)
    handles, labels = ax.get_legend_handles_labels()
    if total_ax is not None:
        total_handles, total_labels = total_ax.get_legend_handles_labels()
        handles = [*total_handles, *handles]
        labels = [*total_labels, *labels]
    unique_legend = dict(zip(labels, handles, strict=False))
    if unique_legend:
        fig.legend(
            unique_legend.values(),
            unique_legend.keys(),
            loc="upper center",
            bbox_to_anchor=(0.5, figure_title_top),
            ncol=min(4, max(1, len(unique_legend))),
            frameon=False,
            fontsize=8.5,
            handlelength=2.2,
            columnspacing=0.9,
        )
    if title:
        fig.suptitle(title, x=0.5, y=0.985, fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(
        left=0.12,
        right=0.985,
        top=0.78 if title else 0.84,
        bottom=0.14,
    )

    if save_path is not None:
        destination = Path(save_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=dpi, bbox_inches="tight", pad_inches=0.04)
    returned_axes = [ax] if total_ax is None else [ax, total_ax]
    return fig, np.asarray(returned_axes, dtype=object)


def matched_surface_atom_indices_from_structures(total_atoms: object, surface_atoms: object) -> list[int]:
    if total_atoms.__class__.__name__ != "Atoms" or surface_atoms.__class__.__name__ != "Atoms":
        return []
    total_positions = np.asarray(total_atoms.get_positions(), dtype=float)
    total_symbols = list(total_atoms.get_chemical_symbols())
    surface_positions = np.asarray(surface_atoms.get_positions(), dtype=float)
    surface_symbols = list(surface_atoms.get_chemical_symbols())
    unmatched_total = set(range(len(total_symbols)))
    matched: list[int] = []
    for surface_symbol, surface_position in zip(surface_symbols, surface_positions, strict=False):
        candidates = [idx for idx in unmatched_total if total_symbols[idx] == surface_symbol]
        if not candidates:
            continue
        distances = [
            float(np.linalg.norm(total_positions[idx] - surface_position))
            for idx in candidates
        ]
        best = candidates[int(np.argmin(distances))]
        matched.append(best)
        unmatched_total.remove(best)
    return sorted(matched)


def adsorbate_atom_indices_from_structures(total_atoms: object, surface_atoms: object) -> list[int]:
    if total_atoms.__class__.__name__ != "Atoms" or surface_atoms.__class__.__name__ != "Atoms":
        return []
    matched = set(matched_surface_atom_indices_from_structures(total_atoms, surface_atoms))
    return [idx for idx in range(len(total_atoms)) if idx not in matched]


def _read_doscar_fermi_level(path: Path) -> float:
    with path.open() as handle:
        handle.readline()
        for _ in range(4):
            handle.readline()
        header = handle.readline().split()
    if len(header) < 4:
        raise ValueError(f"Could not parse DOSCAR header from {path}.")
    return float(header[3])


def _load_legacy_dos_table(path: Path, *, min_columns: int) -> np.ndarray:
    table = np.loadtxt(path, comments="#", ndmin=2)
    if table.ndim != 2 or table.shape[1] < min_columns:
        raise ValueError(
            f"Legacy DOS file {path} has {table.shape[1] if table.ndim == 2 else 0} "
            f"columns; expected at least {min_columns}."
        )
    return np.asarray(table, dtype=float)


def _legacy_positive_down_channel(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return np.where(values < 0.0, -values, values)


def _legacy_site_dos_paths(
    calculation_dir: Path,
    *,
    natoms: int | None,
    site_prefix: str,
) -> list[Path]:
    if natoms is not None:
        paths = [calculation_dir / f"{site_prefix}{atom_index}" for atom_index in range(1, int(natoms) + 1)]
        return [path for path in paths if path.exists()]

    pattern = re.compile(rf"^{re.escape(site_prefix)}([1-9][0-9]*)$")
    numbered_paths: list[tuple[int, Path]] = []
    for path in calculation_dir.glob(f"{site_prefix}*"):
        match = pattern.match(path.name)
        if match:
            numbered_paths.append((int(match.group(1)), path))
    return [path for _, path in sorted(numbered_paths)]


def _legacy_projected_total_dos(site_dos: np.ndarray, *, spin_resolved: bool) -> np.ndarray:
    if site_dos.ndim != 3 or site_dos.shape[1] <= 1:
        return np.empty((0, 0), dtype=float)
    if spin_resolved:
        up_columns = np.arange(1, site_dos.shape[1], 2, dtype=int)
        down_columns = np.arange(2, site_dos.shape[1], 2, dtype=int)
        return np.vstack(
            [
                site_dos[:, up_columns, :].sum(axis=(0, 1)),
                site_dos[:, down_columns, :].sum(axis=(0, 1)),
            ]
        )
    return site_dos[:, 1:, :].sum(axis=(0, 1))[np.newaxis, :]


def _select_total_dos_channel(total_dos: np.ndarray, spin: str) -> np.ndarray:
    if total_dos.ndim == 1 or total_dos.shape[0] == 1:
        return total_dos.reshape(-1)
    if spin in {"sum", "total"}:
        return total_dos.sum(axis=0)
    if spin == "up":
        return total_dos[0]
    if spin == "down":
        return total_dos[1]
    raise ValueError(f"Unsupported spin selector: {spin}")


def _pdos_table_spin_components(data: DoscarData, spin: str) -> list[tuple[str, str, float]]:
    spin_request = str(spin).lower()
    if spin_request in {"signed", "split"}:
        if data.spin_polarized:
            return [("up", "up", 1.0), ("down", "down", -1.0)]
        return [("sum", "sum", 1.0)]
    if spin_request in {"sum", "total", "up", "down"}:
        return [(spin_request, spin_request, 1.0)]
    raise ValueError(f"Unsupported spin selector: {spin}")


def _resolve_orbital_names(
    doscar: DoscarData,
    *,
    orbitals: str | Sequence[str] | None,
    spin: str,
) -> list[str]:
    if not doscar.orbital_columns:
        raise ValueError("No projected-orbital map is available for this DOSCAR.")

    requests = [orbitals] if isinstance(orbitals, str) else list(orbitals or doscar.orbital_columns)
    resolved: list[str] = []
    for request in requests:
        request_name = str(request).lower()
        if request_name in doscar.orbital_columns:
            resolved.append(request_name)
            continue

        if spin == "up":
            candidates = [f"{request_name}-up", f"{request_name}+"]
        elif spin == "down":
            candidates = [f"{request_name}-down", f"{request_name}-"]
        else:
            candidates = [
                request_name,
                f"{request_name}-up",
                f"{request_name}+",
                f"{request_name}-down",
                f"{request_name}-",
            ]
        matched = [candidate for candidate in candidates if candidate in doscar.orbital_columns]
        if not matched:
            raise ValueError(f"Unsupported orbital selector '{request_name}' for this DOSCAR.")
        resolved.extend(matched)
    return list(dict.fromkeys(resolved))


def _resolve_orbital_columns(
    doscar: DoscarData,
    *,
    orbitals: str | Sequence[str] | None,
    spin: str,
) -> list[int]:
    if not doscar.orbital_columns:
        raise ValueError("No projected-orbital map is available for this DOSCAR.")

    requests = [orbitals] if isinstance(orbitals, str) else list(orbitals or doscar.orbital_columns)
    resolved: list[int] = []
    seen_columns: set[int] = set()
    for request in requests:
        request_name = str(request).lower()
        columns: list[int] = []
        if request_name in doscar.orbital_columns and _orbital_spin_matches(request_name, spin=spin):
            columns = [int(doscar.orbital_columns[request_name])]
        if not columns:
            columns = _orbital_columns_for_shell(doscar, request_name, spin=spin)
        if not columns:
            raise ValueError(f"Unsupported orbital selector '{request_name}' for this DOSCAR.")
        for column in columns:
            column_index = int(column)
            if column_index in seen_columns:
                continue
            seen_columns.add(column_index)
            resolved.append(column_index)
    return resolved


def _orbital_columns_for_shell(doscar: DoscarData, orbital: str, *, spin: str) -> list[int]:
    if not doscar.orbital_columns:
        raise ValueError("No projected-orbital map is available for this DOSCAR.")

    shell = str(orbital).lower()
    scalar_components = {
        "s": {"s"},
        "p": {"p", "px", "py", "pz"},
        "d": {"d", "dxy", "dyz", "dz2", "dxz", "dx2"},
    }
    requested_components = scalar_components.get(shell, {shell})
    columns: list[int] = []
    seen_columns: set[int] = set()
    for orbital_name, column in sorted(doscar.orbital_columns.items(), key=lambda item: item[1]):
        if _orbital_base_name(orbital_name) not in requested_components:
            continue
        if not _orbital_spin_matches(orbital_name, spin=spin):
            continue
        column_index = int(column)
        if column_index in seen_columns:
            continue
        seen_columns.add(column_index)
        columns.append(column_index)
    return columns


def _orbital_base_name(orbital_name: str) -> str:
    name = str(orbital_name).lower()
    for suffix in ("-up", "-down", "+", "-"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _orbital_spin_matches(orbital_name: str, *, spin: str) -> bool:
    name = str(orbital_name).lower()
    spin_request = str(spin).lower()
    is_up = name.endswith("+") or name.endswith("-up")
    is_down = name.endswith("-") or name.endswith("-down")
    is_vector_component = name.endswith("-x") or name.endswith("-y") or name.endswith("-z")
    if is_vector_component:
        return False
    if spin_request in {"sum", "total"}:
        return True
    if spin_request == "up":
        return is_up or not is_down
    if spin_request == "down":
        return is_down or not is_up
    raise ValueError(f"Unsupported spin selector: {spin}")


def _integrate_signal(
    energies: np.ndarray,
    signal: np.ndarray,
    energy_window: tuple[float, float],
) -> float:
    emin, emax = energy_window
    mask = (energies >= float(emin)) & (energies <= float(emax))
    if not mask.any():
        return 0.0
    return float(trapezoid(signal[mask], energies[mask]))


def _active_evaluation_mode(frame: pd.DataFrame, evaluation_mode: bool | None) -> bool:
    if evaluation_mode is not None:
        return bool(evaluation_mode)
    return is_evaluation_frame(frame)


def _resolve_row_file_path(
    row: pd.Series,
    *,
    explicit_column: str,
    calculation_path_column: str,
    filename: str,
) -> Path | None:
    explicit_value = row.get(explicit_column)
    if explicit_value is not None and not pd.isna(explicit_value):
        return _resolve_vasp_file(explicit_value, filename=filename)

    calculation_value = row.get(calculation_path_column)
    if calculation_value is None or pd.isna(calculation_value):
        return None
    return _resolve_vasp_file(calculation_value, filename=filename)


def _resolve_existing_charge_path(
    row: pd.Series,
    *,
    charge_source: str,
    acf_path_column: str,
    explicit_column: str,
    calculation_path_column: str,
    acf_filename: str,
    filename: str,
) -> Path | None:
    if charge_source.lower() == "chgcar":
        path = _resolve_row_file_path(
            row,
            explicit_column=explicit_column,
            calculation_path_column=calculation_path_column,
            filename=filename,
        )
        return path if path is not None and path.exists() else None

    acf_path = _resolve_row_file_path(
        row,
        explicit_column=acf_path_column,
        calculation_path_column=calculation_path_column,
        filename=acf_filename,
    )
    if acf_path is not None and acf_path.exists():
        return acf_path
    chgcar_path = _resolve_row_file_path(
        row,
        explicit_column=explicit_column,
        calculation_path_column=calculation_path_column,
        filename=filename,
    )
    return chgcar_path if chgcar_path is not None and chgcar_path.exists() else None


def _resolve_vasp_file(pathlike: Path | str, *, filename: str) -> Path:
    path = Path(pathlike)
    if path.is_dir():
        return path / filename
    if path.name.upper() == filename.upper():
        return path
    return path.parent / filename


def _resolve_atomic_populations(
    row: pd.Series,
    *,
    charge_source: str,
    acf_path_column: str,
    chgcar_path_column: str,
    calculation_path_column: str,
    structure_column: str,
    acf_filename: str,
    chgcar_filename: str,
    compare_structure_coordinates: bool,
) -> tuple[
    np.ndarray | None,
    str | None,
    Atoms | None,
    Path | None,
    np.ndarray | None,
    float | None,
    float | None,
]:
    atoms = _row_atoms(row, structure_column)

    if charge_source.lower() != "chgcar":
        acf_path = _resolve_row_file_path(
            row,
            explicit_column=acf_path_column,
            calculation_path_column=calculation_path_column,
            filename=acf_filename,
        )
        if acf_path is not None and acf_path.exists():
            table = read_acf_dat(acf_path)
            if not table.empty:
                populations = table["CHARGE"].to_numpy(dtype=float)
                coordinate_delta = None
                raw_coordinate_delta = None
                if compare_structure_coordinates and atoms is not None:
                    coordinate_delta = _compare_acf_coordinates(table, atoms, minimum_image=True)
                    raw_coordinate_delta = _compare_acf_coordinates(table, atoms, minimum_image=False)
                coordinates = table[["X", "Y", "Z"]].to_numpy(dtype=float)
                return (
                    populations,
                    "acf",
                    atoms,
                    acf_path,
                    coordinates,
                    coordinate_delta,
                    raw_coordinate_delta,
                )

    chgcar_path = _resolve_row_file_path(
        row,
        explicit_column=chgcar_path_column,
        calculation_path_column=calculation_path_column,
        filename=chgcar_filename,
    )
    if chgcar_path is None or not chgcar_path.exists():
        return None, None, atoms, None, None, None, None
    chgcar = read_chgcar(chgcar_path)
    populations = integrate_atomic_electron_populations(chgcar)
    active_atoms = atoms or chgcar.atoms
    return populations, "chgcar", active_atoms, chgcar_path, None, None, None


def _compare_acf_coordinates(table: pd.DataFrame, atoms: Atoms, *, minimum_image: bool = True) -> float:
    return acf_coordinate_max_delta(table, atoms, minimum_image=minimum_image)


def _gas_phase_charge_references(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    references: dict[str, dict[str, float]] = {}
    for _, row in frame.iterrows():
        if not is_gas_phase_row(row):
            continue
        label = str(row.get("adsorbate", "")).strip()
        if not label:
            continue
        populations = _as_array(row.get("integrated_electron_populations"))
        if populations is None:
            continue
        charges = _as_array(row.get("atomic_charges"))
        references[label] = {
            "integrated_electrons": float(populations.sum()),
            "net_charge": float(charges.sum()) if charges is not None else 0.0,
        }
    return references


def _gas_phase_atomic_array_references(frame: pd.DataFrame, value_column: str) -> dict[str, np.ndarray]:
    references: dict[str, np.ndarray] = {}
    for _, row in frame.iterrows():
        if not is_gas_phase_row(row):
            continue
        label = str(row.get("adsorbate", "")).strip()
        if not label:
            continue
        values = _as_array(row.get(value_column))
        if values is None:
            continue
        references[label] = values
    return references


def _aligned_reference_difference_vector(
    values: np.ndarray | Sequence[float],
    reference: np.ndarray | Sequence[float],
    *,
    natoms: int,
    target_indices: Sequence[int] | None = None,
) -> list[float]:
    value_array = np.asarray(values, dtype=float)
    reference_array = np.asarray(reference, dtype=float)
    result = np.full(int(natoms), np.nan, dtype=float)
    if target_indices is None:
        count = min(value_array.shape[0], reference_array.shape[0], result.shape[0])
        if count > 0:
            result[:count] = value_array[:count] - reference_array[:count]
        return result.tolist()
    indices = np.asarray(list(target_indices), dtype=int)
    if indices.size == 0:
        return result.tolist()
    count = min(indices.shape[0], reference_array.shape[0])
    if count <= 0:
        return result.tolist()
    active = indices[:count]
    valid = active[(active >= 0) & (active < value_array.shape[0]) & (active < result.shape[0])]
    count = min(valid.shape[0], reference_array.shape[0])
    if count > 0:
        result[valid[:count]] = value_array[valid[:count]] - reference_array[:count]
    return result.tolist()


def _as_array(value: object) -> np.ndarray | None:
    if isinstance(value, np.ndarray):
        return value.astype(float, copy=False)
    if isinstance(value, list | tuple):
        return np.asarray(value, dtype=float)
    if value is None or pd.isna(value):
        return None
    return None


def _row_atoms(row: pd.Series, structure_column: str) -> Atoms | None:
    value = row.get(structure_column)
    return value if value.__class__.__name__ == "Atoms" else None


def _write_per_element_statistics(
    dataframe: pd.DataFrame,
    index: Any,
    atoms: Atoms,
    values: np.ndarray,
    *,
    suffix: str,
) -> None:
    symbols = np.asarray(atoms.get_chemical_symbols())
    for symbol in sorted(set(symbols)):
        element_values = values[symbols == symbol]
        dataframe.at[index, f"average_{symbol}_{suffix}"] = float(np.mean(element_values))
        dataframe.at[index, f"min_{symbol}_{suffix}"] = float(np.min(element_values))
        dataframe.at[index, f"max_{symbol}_{suffix}"] = float(np.max(element_values))


def _parse_species_valence_values(path: Path) -> list[float]:
    values: list[float] = []
    summary_values: list[float] = []
    zval_pattern = re.compile(r"ZVAL\s*=\s*(.*)")
    number_pattern = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?")
    prefer_summary_line = path.name.upper() == "OUTCAR"
    with path.open(errors="ignore") as handle:
        for line in handle:
            match = zval_pattern.search(line)
            if not match:
                continue
            parsed = [float(value) for value in number_pattern.findall(match.group(1))]
            if not parsed:
                continue
            if prefer_summary_line and line.strip().startswith("ZVAL"):
                summary_values = parsed
            else:
                values.extend(parsed)
    return summary_values or values


def _expand_species_values(atoms: Atoms, species_values: Sequence[float]) -> np.ndarray:
    species_order = list(dict.fromkeys(atoms.get_chemical_symbols()))
    if len(species_values) == len(atoms):
        return np.asarray(species_values, dtype=float)
    if len(species_values) != len(species_order):
        raise ValueError("Number of species valence values does not match the structure.")
    mapping = {symbol: float(value) for symbol, value in zip(species_order, species_values, strict=False)}
    return np.asarray([mapping[symbol] for symbol in atoms.get_chemical_symbols()], dtype=float)


def _atom_indices_for_elements(atoms: Atoms, elements: Iterable[str]) -> list[int]:
    wanted = {str(element) for element in elements}
    return [index for index, symbol in enumerate(atoms.get_chemical_symbols()) if symbol in wanted]
