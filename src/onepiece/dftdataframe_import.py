from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from pickle import UnpicklingError  # nosec B403
from time import ctime
from typing import Any

import numpy as np
import pandas as pd
from ase import Atoms
from ase.io import read

from onepiece._compat import trapezoid
from onepiece.adsorption import add_element_count_columns
from onepiece.ase_analysis import fixed_atom_summary
from onepiece.classification import add_workflow_classification
from onepiece.frame_utils import ensure_name_index
from onepiece.storage import cache_key_for_paths, read_cache_payload, write_cache_payload
from onepiece.thermo import add_symbolic_gibbs_free_energy
from onepiece.vasp import read_chgcar, read_doscar
from onepiece.workflow_config import ProjectWorkflowConfig, coerce_project_workflow_config

DEFAULT_THERMO_FILENAME = "out.txt"
DEFAULT_STRUCTURE_FALLBACKS = ("final.traj", "CONTCAR", "OUTCAR", "POSCAR")
DEFAULT_EVALUATION_EXCLUDE_SUBSTRINGS = ("backup", "test", "convergence")
BASE_CRAWL_CACHE_SCHEMA_VERSION = "base-v3-fixed-atom-summary"
THERMOCHEMISTRY_COLUMNS = [
    "modes_for_G",
    "Cv_at_T",
    "E_pot",
    "E_ZPE",
    "Cv_trans",
    "Cv_rot",
    "Cv_vib",
    "C_vtoC_p",
    "S_trans",
    "S_rot",
    "S_elec",
    "S_vib",
    "Sbar",
    "S",
]
FREQUENCY_OUTCAR_PATTERN = re.compile(
    r"f(?P<imaginary>/i)?\s*=\s*.*?(?P<cm1>[+-]?\d+(?:\.\d+)?)\s*cm-1.*?(?P<mev>[+-]?\d+(?:\.\d+)?)\s*meV",
    flags=re.IGNORECASE,
)
KNOWN_CALCULATION_FILES = {
    "final.traj": "final_traj",
    "OUTCAR": "outcar",
    "POSCAR": "poscar",
    "INCAR": "incar",
    "KPOINTS": "kpoints",
    "POTCAR": "potcar",
    "CHGCAR": "chgcar",
    "DOSCAR": "doscar",
    "ACF.dat": "acf",
    "vasprun.xml": "vasprun",
}

UI_CRAWL_CORE_COLUMNS = (
    "Name",
    "Path",
    "parse_status",
    "parse_messages",
    "Formula",
    "E",
    "struc",
    "fmax",
    "timestamp",
    "human_time",
    "a",
    "b",
    "c",
    "gamma",
    "constraints",
)


def crawl_root_to_frame(
    root: str | Path,
    *,
    calc_file: str = "final.traj",
    query: str | None = None,
    entropies_file: str | Path | None = None,
    thermo_filename: str | None = DEFAULT_THERMO_FILENAME,
    read_electronic_files: bool = True,
    electronic_workers: int | None = None,
    verbose: bool = False,
    progress_callback: Callable[[int, int, str], None] | None = None,
    cache_dir: str | Path | None = None,
    workflow_config: ProjectWorkflowConfig | Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Build a OnePiece dataframe from a calculation root.

    Parameters
    ----------
    root
        Root directory that contains many calculation subfolders.
    calc_file
        Preferred structure file to read first in each folder. If it is not
        present, OnePiece falls back to ``final.traj``, ``CONTCAR``,
        ``OUTCAR``, and ``POSCAR`` in that order.
    query
        Optional ``pandas.DataFrame.query(...)`` expression applied after the
        crawl and after derived columns have been added.
    entropies_file
        Backward-compatible alias for ``thermo_filename``. If given, only the
        basename is used and OnePiece looks for that file inside every
        calculation folder.
    thermo_filename
        Per-folder thermochemistry filename, usually ``"out.txt"``.
        Use ``None`` to disable thermo parsing entirely.
    read_electronic_files
        If ``True``, run the second-stage electronic enrichment and read
        ``CHGCAR`` and ``DOSCAR`` summaries. If ``False``, only the fast base
        crawl is performed.
    electronic_workers
        Number of worker threads for the electronic enrichment stage. ``None``
        lets OnePiece choose a sensible default based on task count and CPU
        availability.
    verbose
        If ``True``, print crawl/read failures for unreadable structure or
        electronic files.
    progress_callback
        Optional callback with signature ``(completed: int, total: int,
        current_path: str)``. It is used during the base crawl.

    Returns
    -------
    pandas.DataFrame
        A dataframe with structural metadata, element counts, optional
        thermochemistry, and optional electronic summaries.

    Examples
    --------
    .. code-block:: python

        from onepiece import crawl_root_to_frame

        frame = crawl_root_to_frame(
            "path/to/calculations",
            calc_file="final.traj",
            thermo_filename="out.txt",
            read_electronic_files=True,
            electronic_workers=8,
            query="Cu > 0 and E < -10",
        )
    """
    root_path = Path(root).expanduser()
    active_thermo_filename = _active_thermo_filename(
        entropies_file=entropies_file,
        thermo_filename=thermo_filename,
    )
    calc_dirs = crawl_calculation_directories(
        root_path,
        calc_file=calc_file,
        thermo_filename=active_thermo_filename,
    )
    frame = create_calculation_frame(
        root=root_path,
        paths=calc_dirs,
        calc_file=calc_file,
        thermo_filename=active_thermo_filename,
        read_electronic_files=False,
        verbose=verbose,
        progress_callback=progress_callback,
        cache_dir=cache_dir,
    )
    if read_electronic_files:
        frame = enrich_electronic_summaries(
            frame,
            workers=electronic_workers,
            verbose=verbose,
            cache_dir=cache_dir,
        )
    frame = enrich_crawled_frame(frame, config=workflow_config)
    if query:
        frame = frame.query(query)
    return ensure_name_index(frame)


def inventory_root_to_frame(
    root: str | Path,
    *,
    calc_file: str = "final.traj",
    thermo_filename: str | None = DEFAULT_THERMO_FILENAME,
    include_root: bool = False,
    workflow_config: ProjectWorkflowConfig | Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Inventory every folder below ``root`` and parse calculations where possible.

    Unlike :func:`crawl_root_to_frame`, this function is intentionally lossless:
    folders without a recognized or readable structure remain in the result.
    Directory names are preserved as neutral ``folder_0`` ... ``folder_n``
    columns and are never interpreted as scientific metadata.
    """

    root_path = Path(root).expanduser().resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"Calculation root does not exist: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"Calculation root is not a directory: {root_path}")

    directories = sorted(
        path.resolve()
        for path, _dirs, _files in _walk_with_followlinks(root_path)
        if include_root or path.resolve() != root_path
    )
    parsed = create_calculation_frame(
        root=root_path,
        paths=directories,
        calc_file=calc_file,
        thermo_filename=thermo_filename,
        read_electronic_files=False,
    )
    parsed_by_path: dict[str, dict[str, object]] = {}
    if not parsed.empty:
        for record in parsed.reset_index(drop=True).to_dict(orient="records"):
            parsed_by_path[str(Path(str(record["Path"])).resolve())] = record

    depth = max((len(path.relative_to(root_path).parts) for path in directories), default=0)
    records: list[dict[str, object]] = []
    for directory in directories:
        relative = directory.relative_to(root_path)
        parts = relative.parts
        inventory = _sorted_directory_files(directory)
        parsed_record = parsed_by_path.get(str(directory))
        record: dict[str, object] = {
            "Name": calculation_name_from_relative_path(relative),
            "Path": str(directory),
            "root": str(root_path),
            "source_root_id": _inventory_root_id(root_path),
            "relative_path": relative.as_posix(),
            "path_depth": len(parts),
            "leaf_folder": parts[-1] if parts else root_path.name,
            "files": inventory,
            "file_count": len(inventory),
            "parse_status": "parsed" if parsed_record is not None else "unparsed",
            "parse_messages": ""
            if parsed_record is not None
            else "No readable supported structure",
        }
        record.update(
            {
                f"folder_{index}": parts[index] if index < len(parts) else None
                for index in range(depth)
            }
        )
        if parsed_record is not None:
            record.update(parsed_record)
            # Keep the canonical crawl name. ``relative_path`` and folder_n
            # retain the lossless directory representation for UI filtering.
            record["Name"] = calculation_name_from_relative_path(relative)
            record["relative_path"] = relative.as_posix()
        records.append(record)
    return enrich_crawled_frame(pd.DataFrame(records), config=workflow_config)


def crawl_ui_root_to_frame(
    root: str | Path,
    *,
    calc_file: str = "final.traj",
    include_charge_summary: bool = False,
    include_dos_summary: bool = False,
    electronic_workers: int | None = None,
    verbose: bool = False,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> pd.DataFrame:
    """Return the deliberately small calculation table used by OnePiece Studio.

    The full crawler remains available for research ingestion.  Studio only
    materializes columns required by its current DataFrame operations.  Charge
    density and DOS summaries are explicit opt-ins; atom-grain tables are not
    part of a UI crawl and can be derived separately in Python when needed.
    """
    root_path = Path(root).expanduser().resolve()
    directories = sorted(
        path.resolve()
        for path, _dirs, files in _walk_with_followlinks(root_path)
        if path.resolve() != root_path
        and DEFAULT_THERMO_FILENAME in files
        and {"final.traj", "relax.traj"}.intersection(files)
    )
    depth = max(
        (len(path.relative_to(root_path).parts) for path in directories), default=0
    )
    frame = pd.DataFrame(
        [
            {
                "Name": calculation_name_from_relative_path(path.relative_to(root_path)),
                "Path": str(path),
                "relative_path": path.relative_to(root_path).as_posix(),
                **{
                    f"folder_{index}": (
                        path.relative_to(root_path).parts[index]
                        if index < len(path.relative_to(root_path).parts)
                        else None
                    )
                    for index in range(depth)
                },
            }
            for path in directories
        ]
    )
    output_columns = (
        "E",
        "struc",
        "fmax",
        "timestamp",
        "human_time",
        "a",
        "b",
        "c",
        "gamma",
        "Formula",
        "constraints",
    )
    if frame.empty:
        for column in output_columns:
            frame[column] = pd.Series(dtype=object)
    elif progress_callback is None:
        try:
            from tqdm.auto import tqdm
        except ImportError:
            values = frame.apply(
                read_relaxed_structure, args=[calc_file, verbose, True], axis=1
            )
        else:
            tqdm.pandas(desc="reading structures ")
            values = frame.progress_apply(
                read_relaxed_structure, args=[calc_file, verbose, True], axis=1
            )
        frame[list(output_columns)] = pd.DataFrame(values.tolist(), index=frame.index)
    else:
        total = len(frame)

        def read_with_progress(row: pd.Series) -> tuple[object, ...]:
            result = read_relaxed_structure(row, calc_file, verbose, True)
            progress_callback(int(row.name) + 1, total, str(row["Path"]))
            return result

        values = frame.apply(read_with_progress, axis=1)
        frame[list(output_columns)] = pd.DataFrame(values.tolist(), index=frame.index)
    frame = frame.loc[frame["struc"].map(lambda value: isinstance(value, Atoms))].copy()
    frame["parse_status"] = "parsed"
    frame["parse_messages"] = ""
    frame = enrich_crawled_frame(frame)
    materialized_elements: set[str] = set()
    if "struc" in frame:
        for structure in frame["struc"].dropna():
            if isinstance(structure, Atoms):
                materialized_elements.update(structure.get_chemical_symbols())
    element_columns = sorted(materialized_elements.intersection(frame.columns))
    folder_columns = sorted(
        (column for column in frame.columns if re.fullmatch(r"folder_\d+", str(column))),
        key=lambda value: int(str(value).split("_", 1)[1]),
    )
    selected = [
        column
        for column in (*UI_CRAWL_CORE_COLUMNS, *folder_columns, *element_columns)
        if column in frame.columns
    ]
    result = frame.loc[:, list(dict.fromkeys(selected))].copy()
    if include_charge_summary or include_dos_summary:
        result = enrich_electronic_summaries(
            result,
            workers=electronic_workers,
            include_charge_summary=include_charge_summary,
            include_dos_summary=include_dos_summary,
        )
    return ensure_name_index(result)


def read_relaxed_structure(
    row: pd.Series,
    calc_file: str = "final.traj",
    verbose: bool = False,
    ui_structure_only: bool = False,
) -> tuple[object, ...]:
    """Read one relaxed calculation row for the default Studio crawler."""

    calc_dir = _normalize_calculation_directory(Path(str(row["Path"])).expanduser())
    inventory = _sorted_directory_files(calc_dir)
    structure_path = (
        _resolve_ui_structure_file(calc_dir, inventory=inventory)
        if ui_structure_only
        else _resolve_structure_file(
            calc_dir,
            preferred_calc_file=calc_file,
            inventory=inventory,
        )
    )
    if structure_path is None:
        return (np.nan, None, np.nan, np.nan, None, np.nan, np.nan, np.nan, np.nan, None, [])
    atoms = _read_structure(structure_path)
    if atoms is None:
        if verbose:
            print(f"[onepiece crawl] skipping unreadable structure: {structure_path}")
        return (np.nan, None, np.nan, np.nan, None, np.nan, np.nan, np.nan, np.nan, None, [])
    atoms, _active_path, _overridden = _override_missing_energy_with_outcar(
        atoms,
        structure_path=structure_path,
        calc_dir=calc_dir,
    )
    timestamp = float(calc_dir.stat().st_mtime)
    stored_atoms = atoms.copy()
    try:
        final_magnetic_moments = np.asarray(
            atoms.get_magnetic_moments(), dtype=float
        ).reshape(-1)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        final_magnetic_moments = None
    if (
        final_magnetic_moments is not None
        and len(final_magnetic_moments) == len(stored_atoms)
    ):
        stored_atoms.set_array("magmoms", final_magnetic_moments)
    return (
        _safe_energy(atoms),
        stored_atoms,
        _safe_fmax(atoms),
        timestamp,
        ctime(timestamp),
        _safe_cell_parameter(atoms, 0),
        _safe_cell_parameter(atoms, 1),
        _safe_cell_parameter(atoms, 2),
        _safe_cell_parameter(atoms, 5),
        atoms.get_chemical_formula(),
        list(getattr(atoms, "constraints", [])),
    )


def enrich_crawled_frame(
    frame: pd.DataFrame,
    *,
    config: ProjectWorkflowConfig | Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Materialize path- and ASE-derived columns used by OnePiece workflows.

    The function is deliberately conservative: folder components are copied to
    neutral ``folder_N`` columns, while scientific labels such as adsorbate,
    facet, system, and record kind are explicitly marked as inferred.  Existing
    user columns are retained.  Rows without a readable ASE structure remain in
    the table with missing structure-derived values.
    """
    result = frame.copy()
    active_config = coerce_project_workflow_config(config)
    result = _add_lossless_path_columns(result)
    result = add_element_count_columns(result)
    result = _add_structure_summary_columns(result)
    result = add_workflow_classification(result, config=active_config)
    result["adsorbate_inference_source"] = result["adsorbate"].notna().map(
        {True: "path_or_name", False: "not_inferred"}
    )
    result["record_kind_inference_source"] = "path_name_composition"
    result["workflow_system_inference_source"] = "configured_system_or_composition"
    result["workflow_facet_inference_source"] = result["workflow_facet"].ne("").map(
        {True: "path_or_name", False: "not_inferred"}
    )
    result = drop_redundant_calculation_path_columns(result)
    return ensure_name_index(add_symbolic_gibbs_free_energy(result))


def drop_redundant_calculation_path_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep ``Path`` as the sole calculation-location column.

    Folder components and file-presence flags are data; aliases pointing to
    files below the same calculation directory are not. This also cleans old
    crawl HDF files when they are opened by newer OnePiece versions.
    """
    redundant = {
        str(column)
        for column in frame.columns
        if str(column) != "Path"
        and (
            str(column).casefold() in {"root", "relative_path", "parent_relative_path"}
            or str(column).casefold().endswith("_path")
            or str(column).casefold() in {"structure_file", "structure_file_original"}
        )
    }
    result = frame.drop(columns=sorted(redundant), errors="ignore").copy()
    for column in ("entropy_source_file", "frequency_source_file"):
        if column in result:
            result[column] = result[column].map(
                lambda value: Path(str(value)).name
                if value is not None and not pd.isna(value) and str(value)
                else value
            )
    return result


def _add_lossless_path_columns(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if result.empty:
        return result
    if "relative_path" in result:
        relative = result["relative_path"].fillna("").map(str)
    elif "Path" in result:
        relative = result["Path"].fillna("").map(str)
        result["relative_path"] = relative
    else:
        relative = pd.Series("", index=result.index, dtype=object)
        result["relative_path"] = relative
    parts = relative.map(lambda value: tuple(Path(value).parts) if value not in {"", "."} else ())
    depth = max((len(value) for value in parts), default=0)
    for index in range(depth):
        column = f"folder_{index}"
        values = parts.map(lambda value, index=index: value[index] if index < len(value) else None)
        if column not in result:
            result[column] = values
        else:
            result[column] = result[column].where(result[column].notna(), values)
    result["path_depth"] = parts.map(len)
    result["leaf_folder"] = parts.map(lambda value: value[-1] if value else "")
    result["parent_relative_path"] = parts.map(
        lambda value: Path(*value[:-1]).as_posix() if len(value) > 1 else ""
    )
    return result


def _add_structure_summary_columns(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    structure_columns = tuple(
        column for column in ("struc", "CONTCAR", "structure", "atoms") if column in result
    )

    def structure(row: pd.Series) -> Atoms | None:
        for column in structure_columns:
            value = row.get(column)
            if isinstance(value, Atoms):
                return value
        return None

    structures = result.apply(structure, axis=1)
    result["has_structure"] = structures.map(lambda atoms: isinstance(atoms, Atoms))
    result["structure_formula"] = structures.map(
        lambda atoms: atoms.get_chemical_formula() if isinstance(atoms, Atoms) else None
    )
    result["structure_elements"] = structures.map(
        lambda atoms: tuple(dict.fromkeys(atoms.get_chemical_symbols()))
        if isinstance(atoms, Atoms)
        else ()
    )
    result["structure_element_count"] = result["structure_elements"].map(len)
    result["pbc_x"] = structures.map(lambda atoms: bool(atoms.pbc[0]) if isinstance(atoms, Atoms) else False)
    result["pbc_y"] = structures.map(lambda atoms: bool(atoms.pbc[1]) if isinstance(atoms, Atoms) else False)
    result["pbc_z"] = structures.map(lambda atoms: bool(atoms.pbc[2]) if isinstance(atoms, Atoms) else False)
    result["surface_area_A2"] = structures.map(_ase_surface_area)
    return result


def _ase_surface_area(atoms: Atoms | None) -> float:
    if not isinstance(atoms, Atoms) or not bool(atoms.pbc[0] and atoms.pbc[1]):
        return float("nan")
    return float(np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1])))


def _inventory_root_id(root: Path) -> str:
    return sha256(str(root).encode("utf-8")).hexdigest()[:16]


def crawl_root_to_hdf(
    root: str | Path,
    output_hdf: str | Path,
    *,
    key: str = "df",
    calc_file: str = "final.traj",
    query: str | None = None,
    entropies_file: str | Path | None = None,
    thermo_filename: str | None = DEFAULT_THERMO_FILENAME,
    read_electronic_files: bool = True,
    electronic_workers: int | None = None,
    verbose: bool = False,
    progress_callback: Callable[[int, int, str], None] | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Crawl a calculation root and persist the resulting dataframe as HDF.

    Parameters
    ----------
    root
        Root directory that contains the calculation folders.
    output_hdf
        Destination HDF path to write.
    key
        HDF dataset key, usually ``"df"``.
    calc_file
        Preferred structure filename to read first.
    query
        Optional ``DataFrame.query(...)`` expression applied before writing.
    entropies_file
        Backward-compatible alias for ``thermo_filename``.
    thermo_filename
        Per-folder thermochemistry filename, usually ``"out.txt"``.
    read_electronic_files
        Whether to run the second-stage ``CHGCAR``/``DOSCAR`` enrichment before
        writing.
    electronic_workers
        Worker count for the parallel electronic enrichment stage.
    verbose
        Print crawl/read failures when ``True``.
    progress_callback
        Optional callback with signature ``(completed, total, current_path)``.

    Returns
    -------
    pathlib.Path
        The expanded output HDF path that was written.

    Examples
    --------
    .. code-block:: python

        from onepiece.dftdataframe_import import crawl_root_to_hdf

        output = crawl_root_to_hdf(
            "path/to/calculations",
            "path/to/created_frame.hdf",
            read_electronic_files=False,
        )
    """
    frame = crawl_root_to_frame(
        root,
        calc_file=calc_file,
        query=query,
        entropies_file=entropies_file,
        thermo_filename=thermo_filename,
        read_electronic_files=read_electronic_files,
        electronic_workers=electronic_workers,
        verbose=verbose,
        progress_callback=progress_callback,
        cache_dir=cache_dir,
    )
    output_path = Path(output_hdf).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_hdf(output_path, key=key, mode="w")
    return output_path


def crawl_roots_to_evaluation_hdf(
    roots: Mapping[str, str | Path] | Sequence[str | Path] | str | Path,
    output_hdf: str | Path,
    *,
    key: str = "df",
    calc_file: str = "final.traj",
    entropies_file: str | Path | None = None,
    thermo_filename: str | None = DEFAULT_THERMO_FILENAME,
    read_electronic_files: bool = True,
    electronic_workers: int | None = None,
    verbose: bool = False,
    progress_callback: Callable[[int, int, str], None] | None = None,
    cache_dir: str | Path | None = None,
    exclude_name_substrings: Sequence[str] = DEFAULT_EVALUATION_EXCLUDE_SUBSTRINGS,
    exclude_path_substrings: Sequence[str] = DEFAULT_EVALUATION_EXCLUDE_SUBSTRINGS,
    drop_non_leaf: bool = True,
) -> Path:
    """Crawl roots and write a self-contained evaluation HDF.

    The resulting HDF contains three keys:

    ``df``
        Included calculation rows with materialized structures and crawl-time
        summaries.
    ``crawl_audit``
        Candidate folder accounting, including rows dropped by name/path
        filters or non-leaf selection.
    ``manifest``
        A one-row table with a JSON manifest payload.

    .. code-block:: python

       crawl_roots_to_evaluation_hdf({"study": "calculations"}, "evaluation.hdf")
    """
    output_path = Path(output_hdf).expanduser()
    frame, audit, manifest = crawl_roots_to_evaluation_frame(
        roots,
        output_hdf=output_path,
        calc_file=calc_file,
        entropies_file=entropies_file,
        thermo_filename=thermo_filename,
        read_electronic_files=read_electronic_files,
        electronic_workers=electronic_workers,
        verbose=verbose,
        progress_callback=progress_callback,
        cache_dir=cache_dir,
        exclude_name_substrings=exclude_name_substrings,
        exclude_path_substrings=exclude_path_substrings,
        drop_non_leaf=drop_non_leaf,
    )
    manifest["hdf_key"] = key
    write_evaluation_hdf(frame, output_path, audit=audit, manifest=manifest, key=key)
    return output_path


def crawl_roots_to_evaluation_frame(
    roots: Mapping[str, str | Path] | Sequence[str | Path] | str | Path,
    *,
    output_hdf: str | Path | None = None,
    calc_file: str = "final.traj",
    entropies_file: str | Path | None = None,
    thermo_filename: str | None = DEFAULT_THERMO_FILENAME,
    read_electronic_files: bool = True,
    electronic_workers: int | None = None,
    verbose: bool = False,
    progress_callback: Callable[[int, int, str], None] | None = None,
    cache_dir: str | Path | None = None,
    exclude_name_substrings: Sequence[str] = DEFAULT_EVALUATION_EXCLUDE_SUBSTRINGS,
    exclude_path_substrings: Sequence[str] = DEFAULT_EVALUATION_EXCLUDE_SUBSTRINGS,
    drop_non_leaf: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Return an evaluation frame, crawl audit, and manifest payload."""
    active_thermo_filename = _active_thermo_filename(
        entropies_file=entropies_file,
        thermo_filename=thermo_filename,
    )
    root_items = _evaluation_root_items(roots)
    frames: list[pd.DataFrame] = []
    audits: list[pd.DataFrame] = []

    for crawl_label, root in root_items:
        root_path = Path(root).expanduser()
        audit = evaluation_crawl_directory_audit(
            root_path,
            crawl_label=crawl_label,
            calc_file=calc_file,
            thermo_filename=active_thermo_filename,
            exclude_name_substrings=exclude_name_substrings,
            exclude_path_substrings=exclude_path_substrings,
            drop_non_leaf=drop_non_leaf,
        )
        audits.append(audit)
        included_dirs = [
            Path(value) for value in audit.loc[audit["status"].eq("included"), "Path"].tolist()
        ]
        frame = create_calculation_frame(
            root=root_path,
            paths=included_dirs,
            calc_file=calc_file,
            thermo_filename=active_thermo_filename,
            read_electronic_files=read_electronic_files,
            electronic_workers=electronic_workers,
            verbose=verbose,
            progress_callback=progress_callback,
            cache_dir=cache_dir,
        )
        if not frame.empty:
            frame["crawl_label"] = crawl_label
            frame["evaluation_status"] = "included"
            frame["evaluation_filter_reasons"] = ""
            frames.append(frame)

    merged = (
        ensure_name_index(pd.concat(frames, ignore_index=True, sort=False))
        if frames
        else _empty_evaluation_frame()
    )
    if not merged.empty:
        merged = add_element_count_columns(merged, structure_column="struc")
    output_text = str(Path(output_hdf).expanduser()) if output_hdf is not None else ""
    merged["source_hdf"] = output_text
    merged["source_row"] = np.arange(len(merged), dtype=int)
    audit_frame = (
        pd.concat(audits, ignore_index=True, sort=False) if audits else _empty_crawl_audit()
    )
    manifest = _evaluation_manifest_payload(
        roots=root_items,
        output_hdf=output_text,
        key="df",
        frame=merged,
        audit=audit_frame,
        calc_file=calc_file,
        thermo_filename=active_thermo_filename,
        read_electronic_files=read_electronic_files,
        exclude_name_substrings=exclude_name_substrings,
        exclude_path_substrings=exclude_path_substrings,
        drop_non_leaf=drop_non_leaf,
    )
    return merged, audit_frame, manifest


def write_evaluation_hdf(
    frame: pd.DataFrame,
    output_hdf: str | Path,
    *,
    audit: pd.DataFrame | None = None,
    manifest: Mapping[str, object] | None = None,
    key: str = "df",
) -> Path:
    """Write an evaluation frame plus optional audit and manifest tables."""
    from onepiece.evaluation import evaluation_hdf_contract

    output_path = Path(output_hdf).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prepared = ensure_name_index(frame.copy())
    if (
        "source_hdf" not in prepared.columns
        or not prepared["source_hdf"].astype(str).str.len().any()
    ):
        prepared["source_hdf"] = str(output_path)
    if "source_row" not in prepared.columns:
        prepared["source_row"] = np.arange(len(prepared), dtype=int)
    prepared.to_hdf(output_path, key=key, mode="w")
    if audit is not None:
        audit.to_hdf(output_path, key="crawl_audit", mode="a")
    # PyTables may normalize object columns (for example, all-string object
    # columns become pandas string dtype). Contract the persisted schema that
    # evaluation readers will actually observe, not the pre-serialization one.
    persisted = pd.read_hdf(output_path, key=key)
    manifest_payload = dict(manifest or {})
    application_schema = manifest_payload.get("schema_version")
    contract = evaluation_hdf_contract(persisted, key=key)
    manifest_payload.update(contract)
    if application_schema not in (None, contract["schema_version"]):
        manifest_payload["application_schema_version"] = application_schema
    manifest_table = pd.DataFrame([{"manifest_json": json.dumps(manifest_payload, sort_keys=True)}])
    manifest_table.to_hdf(output_path, key="manifest", mode="a", format="fixed")
    return output_path


def curate_evaluation_frame(
    frame: pd.DataFrame,
    *,
    crawl_label: str | None = None,
    output_hdf: str | Path | None = None,
    source_hdf: str | Path | None = None,
    exclude_name_substrings: Sequence[str] = DEFAULT_EVALUATION_EXCLUDE_SUBSTRINGS,
    exclude_path_substrings: Sequence[str] = DEFAULT_EVALUATION_EXCLUDE_SUBSTRINGS,
    drop_non_leaf: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter a materialized crawl frame into an evaluation frame and audit.

    This helper is for crawl/enrichment outputs that are already loaded as a
    dataframe. It does not inspect the calculation folders; path text is used
    only for provenance, filtering, and leaf-folder accounting.
    """
    source = ensure_name_index(frame.copy())
    if crawl_label is not None:
        label = str(crawl_label)
    elif "crawl_label" in source.columns and not source.empty:
        label = str(source["crawl_label"].iloc[0] or "crawl")
    else:
        label = "crawl"
    output_text = str(Path(output_hdf).expanduser()) if output_hdf is not None else None
    source_text = str(Path(source_hdf).expanduser()) if source_hdf is not None else output_text
    audit_rows: list[dict[str, object]] = []

    for source_row, (_, row) in enumerate(source.iterrows()):
        relative_value = row.get("relative_path", "")
        path_value = row.get("Path", "")
        selection_path = _selection_path(relative_value, path_value)
        name = str(row.get("Name") or _make_name(selection_path))
        reasons = _evaluation_exclusion_reasons(
            name=name,
            path=selection_path,
            exclude_name_substrings=exclude_name_substrings,
            exclude_path_substrings=exclude_path_substrings,
        )
        audit_rows.append(
            {
                "crawl_label": label,
                "root": str(row.get("root", "")),
                "Name": name,
                "Path": str(path_value),
                "relative_path": str(relative_value),
                "source_row": int(source_row),
                "selection_path": selection_path.as_posix(),
                "status": "dropped" if reasons else "candidate",
                "drop_reasons": ";".join(reasons),
            }
        )

    audit = pd.DataFrame(
        audit_rows,
        columns=[*_empty_crawl_audit().columns, "selection_path"],
    )
    if audit.empty:
        return _empty_evaluation_frame(), audit.drop(columns=["selection_path"])

    if drop_non_leaf:
        candidate_items = [
            (index, Path(value))
            for index, value in audit.loc[audit["status"].eq("candidate"), "selection_path"].items()
        ]
        protected_indices = {
            index
            for index in audit.loc[audit["status"].eq("candidate")].index
            if _row_has_materialized_calculation_output(
                source.iloc[int(audit.at[index, "source_row"])]
            )
        }
        non_leaf_indices = _non_leaf_path_indices(
            candidate_items, protected_indices=protected_indices
        )
        if non_leaf_indices:
            mask = audit.index.isin(non_leaf_indices) & audit["status"].eq("candidate")
            audit.loc[mask, "status"] = "dropped"
            audit.loc[mask, "drop_reasons"] = audit.loc[mask, "drop_reasons"].map(
                lambda value: _append_reason(value, "nested_non_leaf")
            )

    audit.loc[audit["status"].eq("candidate"), "status"] = "included"
    included_positions = (
        audit.loc[audit["status"].eq("included"), "source_row"].astype(int).to_numpy()
    )
    curated = source.iloc[included_positions].copy()
    curated["crawl_label"] = label
    curated["evaluation_status"] = "included"
    curated["evaluation_filter_reasons"] = ""
    if source_text is not None or "source_hdf" not in curated.columns:
        curated["source_hdf"] = source_text or ""
    curated["source_row"] = included_positions
    if "struc" in curated.columns and not curated.empty:
        curated = add_element_count_columns(curated, structure_column="struc")
    curated = drop_redundant_calculation_path_columns(curated)
    audit = audit.drop(columns=["selection_path"], errors="ignore")
    return ensure_name_index(curated), audit


def evaluation_crawl_directory_audit(
    root: str | Path,
    *,
    crawl_label: str | None = None,
    calc_file: str = "final.traj",
    thermo_filename: str | None = DEFAULT_THERMO_FILENAME,
    exclude_name_substrings: Sequence[str] = DEFAULT_EVALUATION_EXCLUDE_SUBSTRINGS,
    exclude_path_substrings: Sequence[str] = DEFAULT_EVALUATION_EXCLUDE_SUBSTRINGS,
    drop_non_leaf: bool = True,
) -> pd.DataFrame:
    """Audit calculation folders before writing a HDF-only evaluation table."""
    root_path = Path(root).expanduser()
    label = str(crawl_label or root_path.name or "crawl")
    directories = crawl_calculation_directories(
        root_path,
        calc_file=calc_file,
        thermo_filename=thermo_filename,
    )
    rows: list[dict[str, object]] = []
    for source_row, calc_dir in enumerate(directories):
        relative_dir = (
            calc_dir.relative_to(root_path) if calc_dir.is_relative_to(root_path) else calc_dir
        )
        name = _make_name(relative_dir)
        reasons = _evaluation_exclusion_reasons(
            name=name,
            path=relative_dir,
            exclude_name_substrings=exclude_name_substrings,
            exclude_path_substrings=exclude_path_substrings,
        )
        rows.append(
            {
                "crawl_label": label,
                "root": str(root_path),
                "Name": name,
                "Path": str(calc_dir),
                "relative_path": relative_dir.as_posix()
                if hasattr(relative_dir, "as_posix")
                else str(relative_dir),
                "source_row": int(source_row),
                "status": "dropped" if reasons else "candidate",
                "drop_reasons": ";".join(reasons),
            }
        )

    audit = pd.DataFrame(rows, columns=_empty_crawl_audit().columns)
    if audit.empty:
        return audit

    if drop_non_leaf:
        candidate_items = [
            (index, Path(value))
            for index, value in audit.loc[audit["status"].eq("candidate"), "Path"].items()
        ]
        protected_indices = {
            index
            for index, path in audit.loc[audit["status"].eq("candidate"), "Path"].items()
            if _directory_has_materialized_calculation_output(Path(path))
        }
        non_leaf_indices = _non_leaf_path_indices(
            candidate_items, protected_indices=protected_indices
        )
        if non_leaf_indices:
            mask = audit.index.isin(non_leaf_indices) & audit["status"].eq("candidate")
            audit.loc[mask, "status"] = "dropped"
            audit.loc[mask, "drop_reasons"] = audit.loc[mask, "drop_reasons"].map(
                lambda value: _append_reason(value, "nested_non_leaf")
            )

    audit.loc[audit["status"].eq("candidate"), "status"] = "included"
    return audit


def _evaluation_root_items(
    roots: Mapping[str, str | Path] | Sequence[str | Path] | str | Path,
) -> list[tuple[str, Path]]:
    if isinstance(roots, str | Path):
        root = Path(roots).expanduser()
        return [(root.name or "crawl", root)]
    if isinstance(roots, Mapping):
        return [(str(label), Path(path).expanduser()) for label, path in roots.items()]
    items: list[tuple[str, Path]] = []
    for path in roots:
        root = Path(path).expanduser()
        items.append((root.name or "crawl", root))
    return items


def _empty_evaluation_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "crawl_label",
            "Name",
            "Formula",
            "Path",
            "E",
            "source_hdf",
            "source_row",
            "evaluation_status",
            "evaluation_filter_reasons",
        ]
    )


def _empty_crawl_audit() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "crawl_label",
            "Name",
            "Path",
            "source_row",
            "status",
            "drop_reasons",
        ]
    )


def _evaluation_manifest_payload(
    *,
    roots: Sequence[tuple[str, Path]],
    output_hdf: str,
    key: str,
    frame: pd.DataFrame,
    audit: pd.DataFrame,
    calc_file: str,
    thermo_filename: str | None,
    read_electronic_files: bool,
    exclude_name_substrings: Sequence[str],
    exclude_path_substrings: Sequence[str],
    drop_non_leaf: bool,
) -> dict[str, object]:
    status_counts = (
        audit["status"].value_counts(dropna=False).sort_index().astype(int).to_dict()
        if "status" in audit.columns
        else {}
    )
    return {
        "schema_version": "onepiece.evaluation_hdf.v1",
        "output_hdf": output_hdf,
        "hdf_key": key,
        "rows": int(len(frame)),
        "crawl_candidate_rows": int(len(audit)),
        "crawl_status_counts": {str(key): int(value) for key, value in status_counts.items()},
        "roots": [{"crawl_label": label, "root": str(root)} for label, root in roots],
        "filters": {
            "exclude_name_substrings": [str(value) for value in exclude_name_substrings],
            "exclude_path_substrings": [str(value) for value in exclude_path_substrings],
            "drop_non_leaf": bool(drop_non_leaf),
        },
        "crawl_settings": {
            "calc_file": str(calc_file),
            "thermo_filename": str(thermo_filename) if thermo_filename is not None else None,
            "read_electronic_files": bool(read_electronic_files),
        },
        "columns": [str(column) for column in frame.columns],
    }


def _evaluation_exclusion_reasons(
    *,
    name: str,
    path: Path,
    exclude_name_substrings: Sequence[str],
    exclude_path_substrings: Sequence[str],
) -> list[str]:
    reasons: list[str] = []
    name_lower = str(name).lower()
    path_lower = str(path).lower()
    for token in exclude_name_substrings:
        token_text = str(token).strip().lower()
        if token_text and token_text in name_lower:
            reasons.append(f"name_contains:{token_text}")
    for token in exclude_path_substrings:
        token_text = str(token).strip().lower()
        if token_text and token_text in path_lower:
            reasons.append(f"path_contains:{token_text}")
    return list(dict.fromkeys(reasons))


def _append_reason(existing: object, reason: str) -> str:
    current = str(existing or "").strip()
    if not current:
        return reason
    parts = [part for part in current.split(";") if part]
    if reason not in parts:
        parts.append(reason)
    return ";".join(parts)


def _non_leaf_path_indices(
    items: Sequence[tuple[object, Path]],
    *,
    protected_indices: set[object] | None = None,
) -> set[object]:
    """Return indices whose path has a deeper candidate path below it."""
    protected = protected_indices or set()
    normalized = sorted(
        (_normalized_path_text(path), index) for index, path in items if _normalized_path_text(path)
    )
    non_leaf: set[object] = set()
    total = len(normalized)
    for position, (path_text, index) in enumerate(normalized):
        next_position = position + 1
        while next_position < total and normalized[next_position][0] == path_text:
            next_position += 1
        if next_position >= total:
            continue
        if index in protected:
            continue
        if path_text == ".":
            non_leaf.add(index)
            continue
        child_prefix = f"{path_text}/"
        if normalized[next_position][0].startswith(child_prefix):
            non_leaf.add(index)
    return non_leaf


def _directory_has_materialized_calculation_output(path: Path) -> bool:
    """Return whether a crawl candidate is a calculation, not just a container."""
    return any((path / filename).exists() for filename in ("final.traj", "CONTCAR", "OUTCAR"))


def _row_has_materialized_calculation_output(row: pd.Series) -> bool:
    """Return whether a cached crawl row contains completed-output evidence."""
    for column in ("has_final_traj", "has_contcar", "has_outcar"):
        if column in row.index and bool(row.get(column)):
            return True
    source = str(row.get("structure_source", "") or "")
    if source in {"final.traj", "CONTCAR", "OUTCAR"}:
        return True
    energy = pd.to_numeric(row.get("E"), errors="coerce")
    return bool(pd.notna(energy) and np.isfinite(float(energy)))


def _normalized_path_text(path: Path) -> str:
    text = path.as_posix().strip()
    if not text:
        return "."
    return text.rstrip("/") or "/"


def _selection_path(relative_path: object, path: object) -> Path:
    relative_text = (
        "" if relative_path is None or pd.isna(relative_path) else str(relative_path).strip()
    )
    if relative_text and relative_text.lower() != "nan":
        return Path(relative_text)
    path_text = "" if path is None or pd.isna(path) else str(path).strip()
    if path_text:
        return Path(path_text)
    return Path(".")


def crawl_calculation_directories(
    root: str | Path,
    *,
    calc_file: str = "final.traj",
    thermo_filename: str | None = DEFAULT_THERMO_FILENAME,
) -> list[Path]:
    root_path = Path(root).expanduser()
    if not root_path.exists():
        raise FileNotFoundError(f"Calculation root does not exist: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"Calculation root is not a directory: {root_path}")

    markers = set(DEFAULT_STRUCTURE_FALLBACKS)
    markers.add(str(calc_file))
    markers.update(KNOWN_CALCULATION_FILES)
    if thermo_filename:
        markers.add(str(thermo_filename))

    calc_dirs: list[Path] = []
    for current_root, _, files in _walk_with_followlinks(root_path):
        if markers.intersection(files):
            calc_dirs.append(current_root)
    return sorted(set(calc_dirs))


def crawl_calculation_paths(root: str | Path, *, calc_file: str = "final.traj") -> list[Path]:
    root_path = Path(root).expanduser()
    if not root_path.exists():
        raise FileNotFoundError(f"Calculation root does not exist: {root_path}")
    directories = crawl_calculation_directories(
        root_path, calc_file=calc_file, thermo_filename=None
    )
    paths: list[Path] = []
    for directory in directories:
        structure_path = _resolve_structure_file(directory, preferred_calc_file=calc_file)
        if structure_path is not None:
            paths.append(structure_path)
    return paths


def create_calculation_frame(
    *,
    root: str | Path,
    paths: Iterable[str | Path],
    calc_file: str = "final.traj",
    thermo_filename: str | None = DEFAULT_THERMO_FILENAME,
    read_electronic_files: bool = True,
    electronic_workers: int | None = None,
    verbose: bool = False,
    progress_callback: Callable[[int, int, str], None] | None = None,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Create a dataframe from already identified calculation paths.

    Parameters
    ----------
    root
        Common root directory of the calculations.
    paths
        Iterable of calculation directories or structure file paths.
    calc_file
        Preferred structure filename to read first.
    thermo_filename
        Optional per-folder thermo filename. Use ``None`` to skip thermo path
        bookkeeping.
    read_electronic_files
        If ``True``, run ``enrich_electronic_summaries(...)`` on the resulting
        dataframe before returning it.
    electronic_workers
        Worker count for the electronic enrichment stage.
    verbose
        Print read failures when ``True``.
    progress_callback
        Optional callback with signature ``(completed, total, current_path)``.
    """
    root_path = Path(root).expanduser()
    raw_paths = [Path(value).expanduser() for value in paths]
    directories = [_normalize_calculation_directory(path) for path in raw_paths]

    records: list[dict[str, object]] = []
    total = len(directories)
    active_cache_dir = Path(cache_dir).expanduser() if cache_dir is not None else None
    for index, calc_dir in enumerate(directories, start=1):
        if progress_callback is not None:
            progress_callback(index, total, str(calc_dir))

        inventory = _sorted_directory_files(calc_dir)
        structure_path = _resolve_structure_file(
            calc_dir, preferred_calc_file=calc_file, inventory=inventory
        )
        if structure_path is None:
            if verbose:
                print(
                    f"[onepiece crawl] skipping folder without readable structure source: {calc_dir}"
                )
            continue

        base_cache_path = _base_cache_path(active_cache_dir, calc_dir)
        base_cache_key = _base_cache_key(calc_dir, structure_path, thermo_filename=thermo_filename)
        cached_record = _load_cached_record(base_cache_path, expected_key=base_cache_key)
        if cached_record is not None:
            records.append(cached_record)
            continue

        atoms = _read_structure(structure_path)
        if atoms is None:
            if verbose:
                print(f"[onepiece crawl] skipping unreadable structure: {structure_path}")
            continue
        original_structure_path = structure_path
        atoms, structure_path, outcar_override = _override_missing_energy_with_outcar(
            atoms,
            structure_path=structure_path,
            calc_dir=calc_dir,
        )
        loaded_contcar_atoms = _load_optional_structure(calc_dir / "CONTCAR")
        contcar_atoms = loaded_contcar_atoms or atoms.copy()
        constraint_summary, constraint_summary_source = _constraint_summary_for_row(
            atoms,
            structure_source=structure_path.name,
            contcar_atoms=loaded_contcar_atoms,
        )

        relative_dir = (
            calc_dir.relative_to(root_path) if calc_dir.is_relative_to(root_path) else calc_dir
        )
        name = _make_name(relative_dir)
        timestamp = float(calc_dir.stat().st_mtime)
        record = {
            "Name": name,
            "Formula": atoms.get_chemical_formula(),
            "Path": str(calc_dir),
            "root": str(root_path),
            "relative_path": relative_dir.as_posix()
            if hasattr(relative_dir, "as_posix")
            else str(relative_dir),
            "files": inventory,
            "calc_file": calc_file,
            "structure_source_original": original_structure_path.name,
            "structure_file_original": str(original_structure_path),
            "structure_source_overridden_by_outcar": outcar_override,
            "structure_source": structure_path.name,
            "structure_file": str(structure_path),
            "struc": atoms.copy(),
            "CONTCAR": contcar_atoms.copy(),
            "E": _safe_energy(atoms),
            "fmax": _safe_fmax(atoms),
            "timestamp": timestamp,
            "human_time": ctime(timestamp),
            "a": _safe_cell_parameter(atoms, 0),
            "b": _safe_cell_parameter(atoms, 1),
            "c": _safe_cell_parameter(atoms, 2),
            "alpha": _safe_cell_parameter(atoms, 3),
            "beta": _safe_cell_parameter(atoms, 4),
            "gamma": _safe_cell_parameter(atoms, 5),
            "volume": _safe_volume(atoms),
            "natoms": float(len(atoms)),
            "constraints": list(getattr(atoms, "constraints", [])),
            "fixed_atom_summary_source": constraint_summary_source,
        }
        record.update(constraint_summary)
        for filename, marker in KNOWN_CALCULATION_FILES.items():
            candidate = calc_dir / filename
            record[f"has_{marker}"] = bool(candidate.exists())
        # ``Path`` plus the materialized structure objects already preserve the
        # calculation provenance. A separate CONTCAR path is redundant.
        record["has_contcar"] = bool((calc_dir / "CONTCAR").exists())
        _update_record_with_input_summaries(
            record,
            atoms=atoms,
            structure_path=structure_path,
            calc_dir=calc_dir,
        )
        _update_record_with_frequency_summaries(record, calc_dir=calc_dir)

        _update_record_with_thermochemistry(
            record, calc_dir=calc_dir, thermo_filename=thermo_filename
        )
        if base_cache_path is not None:
            _write_cached_record(base_cache_path, cache_key=base_cache_key, record=record)
        records.append(record)

    frame = ensure_name_index(add_symbolic_gibbs_free_energy(pd.DataFrame(records)))
    if read_electronic_files:
        frame = enrich_electronic_summaries(
            frame,
            workers=electronic_workers,
            verbose=verbose,
            cache_dir=cache_dir,
        )
    return ensure_name_index(frame)


def add_input_parameter_checks(
    frame: pd.DataFrame,
    *,
    encut_column: str = "input_encut",
    kpoints_grid_column: str = "input_kpoints_grid",
) -> pd.DataFrame:
    """Annotate whether ENCUT and KPOINTS match the dominant dataset settings."""
    df = frame.copy()
    encut_series = pd.to_numeric(df.get(encut_column), errors="coerce")
    kpoints_series = df.get(kpoints_grid_column, pd.Series(index=df.index, dtype=object))

    encut_reference = _series_mode_scalar(encut_series.round(6))
    kpoints_reference = _series_mode_scalar(
        kpoints_series.astype(str).replace({"": np.nan, "None": np.nan})
    )

    df["encut_reference_value"] = encut_reference
    df["kpoints_reference_grid"] = kpoints_reference if pd.notna(kpoints_reference) else None
    df["encut_matches_reference"] = (
        encut_series.eq(encut_reference)
        if pd.notna(encut_reference)
        else pd.Series(False, index=df.index)
    )
    df["kpoints_matches_reference"] = (
        kpoints_series.astype(str).eq(str(kpoints_reference))
        if pd.notna(kpoints_reference)
        else pd.Series(False, index=df.index)
    )
    df["input_settings_ok"] = df["encut_matches_reference"].fillna(False) & df[
        "kpoints_matches_reference"
    ].fillna(False)
    return df


def enrich_electronic_summaries(
    frame: pd.DataFrame,
    *,
    path_column: str = "Path",
    workers: int | None = None,
    verbose: bool = False,
    progress_callback: Callable[[int, int, str], None] | None = None,
    cache_dir: str | Path | None = None,
    include_charge_summary: bool = True,
    include_dos_summary: bool = True,
) -> pd.DataFrame:
    """Add ``CHGCAR`` and ``DOSCAR`` summary columns in a separate parallel stage.

    Parameters
    ----------
    frame
        Input dataframe that must contain a calculation-path column.
    path_column
        Column holding the calculation folder paths. The default is ``"Path"``.
    workers
        Number of worker threads. ``None`` selects a default automatically.
    verbose
        Print read failures for problematic electronic files when ``True``.
    progress_callback
        Optional callback with signature ``(completed: int, total: int,
        current_path: str)``. This callback is used during the electronic
        enrichment stage, not during the base crawl.

    Returns
    -------
    pandas.DataFrame
        Copy of the input dataframe with electronic summary columns such as
        ``chgcar_read_ok``, ``chgcar_total_integrated_electrons``,
        ``doscar_read_ok``, and ``doscar_total_dos_below_ef``.

    Examples
    --------
    .. code-block:: python

        from onepiece import crawl_root_to_frame
        from onepiece.dftdataframe_import import enrich_electronic_summaries

        base = crawl_root_to_frame(
            "path/to/calculations",
            read_electronic_files=False,
        )
        enriched = enrich_electronic_summaries(base, workers=12)
    """
    if not include_charge_summary and not include_dos_summary:
        return ensure_name_index(frame)
    enriched = ensure_name_index(frame)
    if enriched.empty or path_column not in enriched.columns:
        return _ensure_electronic_summary_columns(
            enriched,
            include_charge_summary=include_charge_summary,
            include_dos_summary=include_dos_summary,
        )

    enriched = _ensure_electronic_summary_columns(
        enriched,
        include_charge_summary=include_charge_summary,
        include_dos_summary=include_dos_summary,
    )
    tasks: list[tuple[object, Path]] = []
    for index, value in enriched[path_column].items():
        if value is None or pd.isna(value):
            continue
        tasks.append((index, Path(value).expanduser()))
    if not tasks:
        return enriched
    active_cache_dir = Path(cache_dir).expanduser() if cache_dir is not None else None

    max_workers = _resolve_electronic_workers(workers, total_tasks=len(tasks))
    total = len(tasks)
    completed = 0
    if max_workers <= 1:
        for index, calc_dir in tasks:
            summary = _electronic_summary_with_cache(
                calc_dir,
                verbose=verbose,
                cache_dir=active_cache_dir,
                include_charge_summary=include_charge_summary,
                include_dos_summary=include_dos_summary,
            )
            for key, value in summary.items():
                enriched.at[index, key] = value
            completed += 1
            if progress_callback is not None:
                progress_callback(completed, total, str(calc_dir))
        return enriched

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(
                _electronic_summary_with_cache,
                calc_dir,
                verbose=verbose,
                cache_dir=active_cache_dir,
                include_charge_summary=include_charge_summary,
                include_dos_summary=include_dos_summary,
            ): (index, calc_dir)
            for index, calc_dir in tasks
        }
        for future in as_completed(future_map):
            index, calc_dir = future_map[future]
            summary = future.result()
            for key, value in summary.items():
                enriched.at[index, key] = value
            completed += 1
            if progress_callback is not None:
                progress_callback(completed, total, str(calc_dir))
    return ensure_name_index(enriched)


def merge_entropies_file(frame: pd.DataFrame, entropies_file: str | Path) -> pd.DataFrame:
    return _merge_per_folder_thermochemistry(frame, filename=Path(entropies_file).name)


def _merge_per_folder_thermochemistry(frame: pd.DataFrame, *, filename: str) -> pd.DataFrame:
    enriched = frame.copy()
    for column in THERMOCHEMISTRY_COLUMNS:
        if column not in enriched.columns:
            enriched[column] = None if column == "modes_for_G" else np.nan
    if "entropy_source_file" not in enriched.columns:
        enriched["entropy_source_file"] = enriched.get(
            "Path", pd.Series(index=enriched.index, dtype=object)
        ).apply(
            lambda value: str(Path(value).expanduser() / filename) if pd.notna(value) else filename
        )
    if "entropy_data_available" not in enriched.columns:
        enriched["entropy_data_available"] = False

    for index, row in enriched.iterrows():
        path_value = row.get("Path")
        if path_value is None or pd.isna(path_value):
            continue
        thermo_path = Path(path_value).expanduser() / filename
        enriched.at[index, "entropy_source_file"] = thermo_path.name
        if not thermo_path.exists():
            enriched.at[index, "entropy_data_available"] = False
            continue
        parsed = _parse_ase_thermo_output(thermo_path)
        if not parsed:
            enriched.at[index, "entropy_data_available"] = False
            continue
        for key, value in parsed.items():
            enriched.at[index, key] = value
        enriched.at[index, "entropy_data_available"] = True
    return enriched


def _update_record_with_thermochemistry(
    record: dict[str, object],
    *,
    calc_dir: Path,
    thermo_filename: str | None,
) -> None:
    for column in THERMOCHEMISTRY_COLUMNS:
        record[column] = None if column == "modes_for_G" else np.nan

    entropy_path = calc_dir / str(thermo_filename) if thermo_filename else None
    record["entropy_source_file"] = entropy_path.name if entropy_path is not None else None
    record["entropy_data_available"] = False
    if entropy_path is None or not entropy_path.exists():
        return

    parsed = _parse_ase_thermo_output(entropy_path)
    if not parsed:
        return
    record.update(parsed)
    record["entropy_data_available"] = True


def _parse_ase_thermo_output(path: Path) -> dict[str, Any]:
    text = path.read_text(errors="ignore")
    lines = text.splitlines()
    results: dict[str, Any] = {}

    mapping = {
        "cvatt": "Cv_at_T",
        "cvtat": "Cv_at_T",
        "epot": "E_pot",
        "ezpe": "E_ZPE",
        "cvtrans": "Cv_trans",
        "cvrot": "Cv_rot",
        "cvvib": "Cv_vib",
        "cvtocp": "C_vtoC_p",
        "strans": "S_trans",
        "srot": "S_rot",
        "selec": "S_elec",
        "svib": "S_vib",
        "s1bartop": "Sbar",
        "sbar": "Sbar",
    }

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if "=" in line:
            left, right = line.split("=", 1)
        elif ":" in line:
            left, right = line.split(":", 1)
        else:
            parts = line.split()
            if len(parts) < 2:
                continue
            left, right = parts[0], " ".join(parts[1:])
        normalized = _normalize_token(left)
        matched = mapping.get(normalized)
        if matched is None:
            compact_line = _normalize_token(line)
            matched = next(
                (column for token, column in mapping.items() if token in compact_line), None
            )
        if matched is None:
            if line.startswith("S ") and "1 bar -> P" in line:
                matched = "Sbar"
            elif line.startswith("S ") and "1 bar" not in line:
                matched = "S"
            else:
                continue
        value = _thermochemistry_float(right, matched)
        if value is not None:
            results[matched] = value

    modes = _parse_modes_for_g(lines)
    if modes:
        results["modes_for_G"] = modes

    return results


def _parse_modes_for_g(lines: list[str]) -> list[str]:
    header_index = next(
        (idx for idx, line in enumerate(lines) if line.strip() == "#    meV     cm^-1"), None
    )
    if header_index is None:
        header_index = next(
            (idx for idx, line in enumerate(lines) if "meV" in line and "cm^-1" in line), None
        )
    if header_index is None:
        return []

    modes: list[str] = []
    for raw_line in lines[header_index + 2 :]:
        line = raw_line.strip()
        if not line or line.startswith("-"):
            break
        parts = line.split()
        if len(parts) >= 3:
            modes.append(parts[2])
    return modes


def _active_thermo_filename(
    *,
    entropies_file: str | Path | None,
    thermo_filename: str | None,
) -> str | None:
    if entropies_file is not None:
        return Path(entropies_file).name
    if thermo_filename is None:
        return None
    text = str(thermo_filename).strip()
    return text or None


def _walk_with_followlinks(root: Path) -> Iterable[tuple[Path, list[str], list[str]]]:
    for current_root, folders, files in os.walk(root, followlinks=True):
        yield Path(current_root), folders, files


def _normalize_calculation_directory(path: Path) -> Path:
    return path if path.is_dir() else path.parent


def _resolve_structure_file(
    calc_dir: Path,
    *,
    preferred_calc_file: str,
    inventory: list[str] | None = None,
) -> Path | None:
    known_files = set(inventory or _sorted_directory_files(calc_dir))
    candidates = [str(preferred_calc_file), *DEFAULT_STRUCTURE_FALLBACKS]
    seen: set[str] = set()
    for candidate_name in candidates:
        if candidate_name in seen:
            continue
        seen.add(candidate_name)
        candidate = calc_dir / candidate_name
        if candidate_name in known_files and candidate.exists():
            return candidate
    return None


def _resolve_ui_structure_file(
    calc_dir: Path,
    *,
    inventory: list[str] | None = None,
) -> Path | None:
    """Resolve only completed Studio crawl structures, preferring final.traj."""

    known_files = set(inventory or _sorted_directory_files(calc_dir))
    if DEFAULT_THERMO_FILENAME not in known_files:
        return None
    for candidate_name in ("final.traj", "relax.traj"):
        candidate = calc_dir / candidate_name
        if candidate_name in known_files and candidate.is_file():
            return candidate
    return None


def _sorted_directory_files(path: Path) -> list[str]:
    try:
        with os.scandir(path) as entries:
            return sorted(entry.name for entry in entries if entry.is_file())
    except FileNotFoundError:
        return []


def calculation_name_from_relative_path(relative_dir: str | Path) -> str:
    """Return the canonical OnePiece calculation name for a relative path.

    The calculation crawl has historically represented path components with
    hyphens in ``Name`` while retaining the original path in
    ``relative_path``.  UI ingestion calls this same function so it cannot
    silently establish a second naming convention.
    """
    text = relative_dir.as_posix() if hasattr(relative_dir, "as_posix") else str(relative_dir)
    text = text.strip().strip("/")
    if not text:
        return "root"
    return text.replace("/", "-")


def _make_name(relative_dir: str | Path) -> str:
    """Backward-compatible internal alias for the canonical naming rule."""
    return calculation_name_from_relative_path(relative_dir)


def _read_structure(path: Path) -> Atoms | None:
    try:
        atoms = read(path, index=-1)
    except Exception:
        return None
    return atoms if atoms.__class__.__name__ == "Atoms" else None


def _load_optional_structure(path: Path) -> Atoms | None:
    if not path.exists():
        return None
    return _read_structure(path)


def _override_missing_energy_with_outcar(
    atoms: Atoms,
    *,
    structure_path: Path,
    calc_dir: Path,
) -> tuple[Atoms, Path, bool]:
    """Use OUTCAR as the active row source when the preferred file lacks energy."""
    if pd.notna(_safe_energy(atoms)) or structure_path.name == "OUTCAR":
        return atoms, structure_path, False
    outcar_path = calc_dir / "OUTCAR"
    if not outcar_path.exists():
        return atoms, structure_path, False
    outcar_atoms = _read_structure(outcar_path)
    if outcar_atoms is None or pd.isna(_safe_energy(outcar_atoms)):
        return atoms, structure_path, False
    return outcar_atoms, outcar_path, True


def _constraint_summary_for_row(
    atoms: Atoms,
    *,
    structure_source: str,
    contcar_atoms: Atoms | None,
) -> tuple[dict[str, object], str]:
    summary = fixed_atom_summary(atoms)
    summary_source = structure_source
    if float(summary["fixed_atom_count"]) > 0 or contcar_atoms is None:
        return summary, summary_source

    contcar_summary = fixed_atom_summary(contcar_atoms)
    if float(contcar_summary["fixed_atom_count"]) > 0:
        return contcar_summary, "CONTCAR"
    return summary, summary_source


def _normalize_token(text: str) -> str:
    return "".join(character for character in text.lower() if character.isalnum())


def _first_float(text: str) -> float | None:
    cleaned = text.replace("D", "E").replace("d", "e")
    number_chars: list[str] = []
    started = False
    for character in cleaned:
        if character.isdigit() or character in "+-.eE":
            number_chars.append(character)
            started = True
        elif started:
            break
    number_token = "".join(number_chars)
    if not number_token:
        return None
    try:
        return float(number_token)
    except ValueError:
        return None


def _thermochemistry_float(text: str, column: str) -> float | None:
    cleaned = text.replace("D", "E").replace("d", "e")
    if column.startswith("S"):
        match = re.search(r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*eV/K", cleaned)
        if match:
            return float(match.group(1))
    else:
        match = re.search(r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*eV\b", cleaned)
        if match:
            return float(match.group(1))
    return _first_float(text)


def _safe_energy(atoms: Atoms) -> float:
    try:
        return float(atoms.get_potential_energy())
    except Exception:
        return float("nan")


def _safe_fmax(atoms: Atoms) -> float:
    try:
        forces = np.asarray(atoms.get_forces(), dtype=float)
    except Exception:
        return float("nan")
    if forces.size == 0:
        return float("nan")
    return float(np.linalg.norm(forces, axis=1).max())


def _safe_cell_parameter(atoms: Atoms, index: int) -> float:
    try:
        return float(atoms.cell.cellpar()[index])
    except Exception:
        return float("nan")


def _safe_volume(atoms: Atoms) -> float:
    try:
        return float(atoms.get_volume())
    except Exception:
        return float("nan")


def _update_record_with_input_summaries(
    record: dict[str, object],
    *,
    atoms: Atoms,
    structure_path: Path,
    calc_dir: Path,
) -> None:
    structure_parameters = _extract_structure_input_parameters(atoms)
    incar_parameters = _parse_incar_file(calc_dir / "INCAR")
    active_parameters = structure_parameters or incar_parameters
    parameter_source = (
        structure_path.name if structure_parameters else ("INCAR" if incar_parameters else None)
    )
    kpoints = _parse_kpoints_file(calc_dir / "KPOINTS")
    kpoint_grid = tuple(kpoints["grid"]) if kpoints and kpoints.get("grid") else None
    cell_lengths = tuple(_safe_cell_parameter(atoms, index) for index in range(3))
    kpoint_cell_products = (
        tuple(float(kpoint_grid[index]) * cell_lengths[index] for index in range(3))
        if kpoint_grid is not None and len(kpoint_grid) >= 3
        else (np.nan, np.nan, np.nan)
    )

    record.update(
        {
            "input_parameter_source": parameter_source,
            "input_parameter_count": float(len(active_parameters)) if active_parameters else 0.0,
            "input_parameters_json": json.dumps(active_parameters, sort_keys=True)
            if active_parameters
            else None,
            "input_encut": _coerce_float_parameter(active_parameters.get("ENCUT"))
            if active_parameters
            else np.nan,
            "input_ismear": _coerce_float_parameter(active_parameters.get("ISMEAR"))
            if active_parameters
            else np.nan,
            "input_sigma": _coerce_float_parameter(active_parameters.get("SIGMA"))
            if active_parameters
            else np.nan,
            "input_ispin": _coerce_float_parameter(active_parameters.get("ISPIN"))
            if active_parameters
            else np.nan,
            "input_ediff": _coerce_float_parameter(active_parameters.get("EDIFF"))
            if active_parameters
            else np.nan,
            "input_prec": str(active_parameters.get("PREC"))
            if active_parameters and active_parameters.get("PREC") is not None
            else None,
            "input_gga": str(active_parameters.get("GGA"))
            if active_parameters and active_parameters.get("GGA") is not None
            else None,
            "input_kpoints_source": "KPOINTS" if kpoints else None,
            "input_kpoints_mode": kpoints.get("mode") if kpoints else None,
            "input_kpoints_grid": kpoint_grid,
            "input_kpoints_shift": tuple(kpoints["shift"])
            if kpoints and kpoints.get("shift")
            else None,
            "input_kpoints_present": bool(kpoints),
            "ka": kpoint_cell_products[0],
            "kb": kpoint_cell_products[1],
            "kc": kpoint_cell_products[2],
        }
    )


def _update_record_with_frequency_summaries(
    record: dict[str, object],
    *,
    calc_dir: Path,
) -> None:
    summary = _read_frequency_summary(calc_dir)
    record.update(summary)


def _extract_structure_input_parameters(atoms: Atoms) -> dict[str, object]:
    calc = getattr(atoms, "calc", None)
    if calc is None:
        return {}
    parameters = getattr(calc, "parameters", None)
    if isinstance(parameters, dict) and parameters:
        return {str(key).upper(): value for key, value in parameters.items()}
    if parameters is not None:
        try:
            as_dict = dict(parameters)
        except Exception:
            as_dict = {}
        if as_dict:
            return {str(key).upper(): value for key, value in as_dict.items()}
    try:
        calc_dict = calc.todict()
    except Exception:
        return {}
    candidate = calc_dict.get("parameters", calc_dict)
    if isinstance(candidate, dict):
        normalized = {
            str(key).upper(): value
            for key, value in candidate.items()
            if str(key).upper() != "RESULTS"
        }
        return normalized
    return {}


def _parse_incar_file(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    parameters: dict[str, object] = {}
    for raw_line in path.read_text(errors="ignore").splitlines():
        line = raw_line.split("#", 1)[0].split("!", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        normalized_key = str(key).strip().upper()
        parameters[normalized_key] = _parse_incar_value(value.strip())
    return parameters


def InputParameters(  # noqa: N802 - compatibility with the historical API
    row: Mapping[str, object] | pd.Series,
    filename: str = "struc",
) -> dict[str, object]:
    """Return VASP input parameters for a calculation row.

    Attached ASE calculator parameters are preferred when available.  For
    materialized evaluation frames, where calculators are intentionally
    detached, the function reads ``INCAR`` below the row's ``Path``.  The
    ``filename`` argument retains compatibility with the historical helper.
    """

    structure = row.get(filename)
    if isinstance(structure, Atoms):
        parameters = _extract_structure_input_parameters(structure)
        if parameters:
            return parameters
    path_value = row.get("Path")
    if path_value is None or pd.isna(path_value):
        return {}
    return _parse_incar_file(Path(str(path_value)).expanduser() / "INCAR")


def read_kpoints_parameters(path: str | Path) -> dict[str, object]:
    """Read a calculation folder's KPOINTS declaration."""

    return _parse_kpoints_file(Path(path).expanduser() / "KPOINTS")


def read_frequency_summary(path: str | Path) -> dict[str, object]:
    """Read all raw vibrational modes available in a calculation folder."""

    return _read_frequency_summary(Path(path).expanduser())


def _frequency_from_row(
    row: Mapping[str, object] | pd.Series,
    *,
    sliced: slice | None = None,
    xyzfile: str = "vib.xyz",
) -> list[float | complex]:
    """Read ASE ``vib.xyz`` mode labels for one calculation row."""

    path_value = row.get("Path")
    if path_value is None or pd.isna(path_value):
        return []
    path = Path(str(path_value)).expanduser() / xyzfile
    if not path.is_file():
        summary = _read_frequency_summary(path.parent)
        raw = summary.get("frequencies_cm1")
        if not isinstance(raw, list):
            return []
        frequencies = [
            complex(0.0, abs(float(value))) if float(value) < 0 else float(value)
            for value in raw
        ]
        frequencies.sort(key=lambda value: (float(np.real(value)), float(np.imag(value))))
        return frequencies[sliced or slice(None)]
    frequencies: list[float | complex] = []
    pattern = re.compile(
        r"Mode\s+#\d+,\s*f\s*=\s*(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+))(?P<imaginary>i?)\s+cm\^-1"
    )
    for line in path.read_text(errors="replace").splitlines():
        match = pattern.search(line)
        if match is None:
            continue
        value = float(match.group("value"))
        frequencies.append(complex(0.0, value) if match.group("imaginary") else value)
    frequencies.sort(key=lambda value: (float(np.real(value)), float(np.imag(value))))
    return frequencies[sliced or slice(None)]


def Frequency(  # noqa: N802 - compatibility with the historical API
    frame: pd.DataFrame,
    sliced: slice | None = None,
    xyzfile: str = "vib.xyz",
    column: str = "Frequency",
) -> None:
    """Add frequencies parsed from ``Path/vib.xyz`` to ``frame`` in place.

    This retains the historical public API.  Passing ``slice(None)`` exports
    every calculated mode; callers that want the old four-mode selection can
    pass ``slice(-1, -5, -1)`` explicitly.
    """

    active_slice = sliced if sliced is not None else slice(-1, -5, -1)
    frame[column] = frame.apply(
        lambda row: _frequency_from_row(row, sliced=active_slice, xyzfile=xyzfile),
        axis=1,
    )


def _parse_incar_value(text: str) -> object:
    stripped = text.strip()
    if not stripped:
        return ""
    parts = stripped.split()
    if len(parts) > 1:
        numeric_parts = [_coerce_float_parameter(part) for part in parts]
        if all(pd.notna(value) for value in numeric_parts):
            return [float(value) for value in numeric_parts]
        return stripped
    numeric = _coerce_float_parameter(stripped)
    if pd.notna(numeric):
        return float(numeric)
    return stripped


def _parse_kpoints_file(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    lines = [line.strip() for line in path.read_text(errors="ignore").splitlines() if line.strip()]
    if len(lines) < 4:
        return {}
    mode = lines[2].lower()
    grid_line = lines[3].split()
    shift_line = lines[4].split() if len(lines) > 4 else []
    grid = [int(float(value)) for value in grid_line[:3]] if len(grid_line) >= 3 else []
    shift = [float(value) for value in shift_line[:3]] if len(shift_line) >= 3 else []
    return {
        "mode": mode,
        "grid": grid,
        "shift": shift,
    }


def _coerce_float_parameter(value: object) -> float:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(numeric) if pd.notna(numeric) else float("nan")


def _series_mode_scalar(series: pd.Series) -> object:
    non_null = series.dropna()
    if non_null.empty:
        return np.nan
    mode = non_null.mode()
    if mode.empty:
        return np.nan
    return mode.iloc[0]


def _read_frequency_summary(calc_dir: Path) -> dict[str, object]:
    ase_frequency_paths = tuple(
        calc_dir / filename
        for filename in ("vib.out", DEFAULT_THERMO_FILENAME, "Gout.txt")
    )
    outcar_path = calc_dir / "OUTCAR"

    frequencies_cm1: list[float] = []
    frequencies_mev: list[float] = []
    source = None

    for frequency_path in ase_frequency_paths:
        if not frequency_path.exists():
            continue
        parsed = _parse_ase_frequency_modes(frequency_path)
        if parsed["frequencies_cm1"]:
            frequencies_cm1 = parsed["frequencies_cm1"]
            frequencies_mev = parsed["frequencies_mev"]
            source = frequency_path.name
            break

    if not frequencies_cm1 and outcar_path.exists():
        parsed = _parse_outcar_frequencies(outcar_path)
        if parsed["frequencies_cm1"]:
            frequencies_cm1 = parsed["frequencies_cm1"]
            frequencies_mev = parsed["frequencies_mev"]
            source = outcar_path.name

    imaginary = [value for value in frequencies_cm1 if value < 0]
    return {
        "frequency_source_file": source,
        "frequencies_cm1": frequencies_cm1 or None,
        "frequencies_mev": frequencies_mev or None,
        "frequency_count": float(len(frequencies_cm1)),
        "imaginary_frequency_count": float(len(imaginary)),
        "lowest_frequency_cm1": float(min(frequencies_cm1)) if frequencies_cm1 else np.nan,
        "highest_frequency_cm1": float(max(frequencies_cm1)) if frequencies_cm1 else np.nan,
    }


def _parse_ase_frequency_modes(path: Path) -> dict[str, list[float]]:
    lines = path.read_text(errors="ignore").splitlines()
    header_index = next(
        (idx for idx, line in enumerate(lines) if "meV" in line and "cm^-1" in line), None
    )
    if header_index is None:
        return {"frequencies_cm1": [], "frequencies_mev": []}

    frequencies_cm1: list[float] = []
    frequencies_mev: list[float] = []
    for raw_line in lines[header_index + 1 :]:
        line = raw_line.strip()
        if not line or line.startswith("-"):
            continue
        parts = line.split()
        if len(parts) < 3 or not parts[0].rstrip(".").isdigit():
            continue
        mev = _first_float(parts[1])
        cm1 = _first_float(parts[2])
        if mev is None or cm1 is None:
            continue
        frequencies_mev.append(float(mev))
        frequencies_cm1.append(float(cm1))
    return {"frequencies_cm1": frequencies_cm1, "frequencies_mev": frequencies_mev}


def _parse_outcar_frequencies(path: Path) -> dict[str, list[float]]:
    frequencies_cm1: list[float] = []
    frequencies_mev: list[float] = []
    for raw_line in path.read_text(errors="ignore").splitlines():
        if " cm-1" not in raw_line or " meV" not in raw_line or " f" not in raw_line:
            continue
        match = FREQUENCY_OUTCAR_PATTERN.search(raw_line)
        if not match:
            continue
        cm1 = float(match.group("cm1"))
        mev = float(match.group("mev"))
        if match.group("imaginary"):
            cm1 = -abs(cm1)
            mev = -abs(mev)
        frequencies_cm1.append(cm1)
        frequencies_mev.append(mev)
    return {"frequencies_cm1": frequencies_cm1, "frequencies_mev": frequencies_mev}


def _update_record_with_electronic_summaries(
    record: dict[str, object],
    *,
    calc_dir: Path,
    verbose: bool,
) -> None:
    record.update(_electronic_summary_from_path(calc_dir, verbose=verbose))


def _electronic_summary_with_cache(
    calc_dir: Path,
    *,
    verbose: bool,
    cache_dir: Path | None,
    include_charge_summary: bool = True,
    include_dos_summary: bool = True,
) -> dict[str, object]:
    cache_path = _electronic_cache_path(cache_dir, calc_dir)
    cache_key = (
        f"{_electronic_cache_key(calc_dir)}:charge={include_charge_summary}:dos={include_dos_summary}"
    )
    cached = _load_cached_record(cache_path, expected_key=cache_key)
    if cached is not None:
        return cached
    summary = _electronic_summary_from_path(
        calc_dir,
        verbose=verbose,
        include_charge_summary=include_charge_summary,
        include_dos_summary=include_dos_summary,
    )
    if cache_path is not None:
        _write_cached_record(cache_path, cache_key=cache_key, record=summary)
    return summary


def _ensure_electronic_summary_columns(
    frame: pd.DataFrame,
    *,
    include_charge_summary: bool = True,
    include_dos_summary: bool = True,
) -> pd.DataFrame:
    ensured = frame.copy()
    defaults = _default_electronic_summary_record()
    for column, default in defaults.items():
        if column.startswith("chgcar_") and not include_charge_summary:
            continue
        if column.startswith("doscar_") and not include_dos_summary:
            continue
        if column not in ensured.columns:
            ensured[column] = default
    return ensured


def _base_cache_path(cache_dir: Path | None, calc_dir: Path) -> Path | None:
    if cache_dir is None:
        return None
    digest = sha256(str(calc_dir).encode("utf-8")).hexdigest()
    return cache_dir / "base" / f"{digest}.pkl"


def _electronic_cache_path(cache_dir: Path | None, calc_dir: Path) -> Path | None:
    if cache_dir is None:
        return None
    digest = sha256(str(calc_dir).encode("utf-8")).hexdigest()
    return cache_dir / "electronic" / f"{digest}.pkl"


def _base_cache_key(calc_dir: Path, structure_path: Path, *, thermo_filename: str | None) -> str:
    parts = [
        structure_path,
        calc_dir / "CONTCAR",
        calc_dir / "INCAR",
        calc_dir / "KPOINTS",
        calc_dir / "OUTCAR",
    ]
    if thermo_filename:
        parts.append(calc_dir / thermo_filename)
    raw_key = f"{BASE_CRAWL_CACHE_SCHEMA_VERSION}:{cache_key_for_paths(*parts)}"
    return sha256(raw_key.encode("utf-8")).hexdigest()


def _electronic_cache_key(calc_dir: Path) -> str:
    return cache_key_for_paths(
        calc_dir / "CHGCAR",
        calc_dir / "DOSCAR",
        calc_dir / "POTCAR",
        calc_dir / "ACF.dat",
    )


def _load_cached_record(cache_path: Path | None, *, expected_key: str) -> dict[str, object] | None:
    if cache_path is None or not cache_path.exists():
        return None
    try:
        payload = read_cache_payload(cache_path)
    except (
        FileNotFoundError,
        EOFError,
        UnpicklingError,
        AttributeError,
        ModuleNotFoundError,
        ValueError,
    ):
        return None
    if not isinstance(payload, dict) or payload.get("cache_key") != expected_key:
        return None
    record = payload.get("record")
    return record.copy() if isinstance(record, dict) else None


def _write_cached_record(cache_path: Path, *, cache_key: str, record: dict[str, object]) -> None:
    write_cache_payload(cache_path, {"cache_key": cache_key, "record": record.copy()})


def _default_electronic_summary_record() -> dict[str, object]:
    return {
        "chgcar_read_ok": False,
        "chgcar_read_error": None,
        "chgcar_grid_shape": None,
        "chgcar_voxel_volume": np.nan,
        "chgcar_total_integrated_electrons": np.nan,
        "chgcar_spin_density_available": None,
        "chgcar_natoms": np.nan,
        "doscar_read_ok": False,
        "doscar_read_error": None,
        "doscar_natoms": np.nan,
        "doscar_spin_polarized": None,
        "doscar_efermi": np.nan,
        "doscar_energy_min": np.nan,
        "doscar_energy_max": np.nan,
        "doscar_points": np.nan,
        "doscar_total_dos_below_ef": np.nan,
        "doscar_integrated_states_below_ef": np.nan,
    }


def _resolve_electronic_workers(workers: int | None, *, total_tasks: int) -> int:
    if total_tasks <= 0:
        return 1
    if workers is not None:
        return max(1, min(int(workers), total_tasks))
    cpu_count = os.cpu_count() or 1
    suggested = min(32, max(4, cpu_count * 4))
    return min(suggested, total_tasks)


def _electronic_summary_from_path(
    calc_dir: Path,
    *,
    verbose: bool,
    include_charge_summary: bool = True,
    include_dos_summary: bool = True,
) -> dict[str, object]:
    summary = {
        key: value
        for key, value in _default_electronic_summary_record().items()
        if (include_charge_summary or not key.startswith("chgcar_"))
        and (include_dos_summary or not key.startswith("doscar_"))
    }

    chgcar_path = calc_dir / "CHGCAR"
    if include_charge_summary and chgcar_path.exists():
        try:
            chgcar = read_chgcar(chgcar_path)
        except Exception as exc:
            summary["chgcar_read_error"] = f"{type(exc).__name__}: {exc}"
            if verbose:
                print(f"[onepiece crawl] CHGCAR read failed for {chgcar_path}: {exc}")
        else:
            total_electrons = float(
                np.asarray(chgcar.charge_density, dtype=float).sum() * chgcar.voxel_volume
            )
            summary["chgcar_read_ok"] = True
            summary["chgcar_grid_shape"] = tuple(int(value) for value in chgcar.grid_shape)
            summary["chgcar_voxel_volume"] = float(chgcar.voxel_volume)
            summary["chgcar_total_integrated_electrons"] = total_electrons
            summary["chgcar_spin_density_available"] = bool(chgcar.spin_density is not None)
            summary["chgcar_natoms"] = float(len(chgcar.atoms))

    doscar_path = calc_dir / "DOSCAR"
    if include_dos_summary and doscar_path.exists():
        try:
            doscar = read_doscar(doscar_path)
        except Exception as exc:
            summary["doscar_read_error"] = f"{type(exc).__name__}: {exc}"
            if verbose:
                print(f"[onepiece crawl] DOSCAR read failed for {doscar_path}: {exc}")
        else:
            energies = np.asarray(doscar.energies, dtype=float)
            total_dos = np.asarray(doscar.total_dos, dtype=float)
            below_ef_mask = energies <= 0.0
            total_signal = total_dos.sum(axis=0) if total_dos.ndim > 1 else total_dos.reshape(-1)
            if below_ef_mask.any():
                total_below_ef = float(
                    trapezoid(total_signal[below_ef_mask], energies[below_ef_mask])
                )
                integrated_states_below_ef = float(
                    doscar.integrated_total_dos[..., below_ef_mask][:, -1].sum()
                )
            else:
                total_below_ef = 0.0
                integrated_states_below_ef = 0.0
            summary["doscar_read_ok"] = True
            summary["doscar_natoms"] = float(doscar.natoms)
            summary["doscar_spin_polarized"] = bool(doscar.spin_polarized)
            summary["doscar_efermi"] = float(doscar.efermi)
            summary["doscar_energy_min"] = float(energies.min()) if energies.size else np.nan
            summary["doscar_energy_max"] = float(energies.max()) if energies.size else np.nan
            summary["doscar_points"] = float(energies.size)
            summary["doscar_total_dos_below_ef"] = total_below_ef
            summary["doscar_integrated_states_below_ef"] = integrated_states_below_ef
    return summary
