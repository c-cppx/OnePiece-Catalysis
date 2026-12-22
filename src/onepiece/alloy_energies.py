"""Reference-explicit alloy energies for DataFrame workflows."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from numbers import Number

import numpy as np
import pandas as pd
import sympy as sp

from onepiece.reference_tables import BULK_REFERENCE_COLUMNS
from onepiece.row_identity import INTERNAL_ROW_COLUMNS, ROW_LINEAGE_COLUMN

RESERVOIR_COLUMNS = BULK_REFERENCE_COLUMNS
SURFACE_REFERENCE_COLUMNS = ("surface_reference_name",)
OXIDE_RESERVOIR_COLUMNS = (
    "modifier",
    "oxide_reference_name",
    "oxide_energy_eV_per_formula",
    "modifier_atoms_per_formula",
    "oxygen_atoms_per_formula",
    "energy_basis",
    "reference_source_row",
)
SURFACE_ALLOYING_COLUMNS = ("surface_alloying_energy_symbolic_eV",)
_SLAB_SIZE_RE = re.compile(r"(\d+x\d+x\d+)")
_SURFACE_NAME_RE = re.compile(
    r"^(?:.*-)?(?P<host>[^-]+)-slabs-(?P<facet>[^-]+)-.*?(?P<size>\d+x\d+x\d+)"
)


def elemental_reservoir_table_from_rows(
    frame: pd.DataFrame,
    reference_names: Mapping[str, str],
    *,
    energy_column: str = "E",
    atom_count_column: str = "natoms",
    name_column: str = "Name",
    source_row_column: str = "source_row",
    energy_basis: str = "electronic_E",
) -> pd.DataFrame:
    """Build a provenance-rich reservoir table from explicitly named rows."""
    rows: list[dict[str, object]] = []
    for species, reference_name in reference_names.items():
        matches = frame.loc[frame[name_column].astype(str).eq(str(reference_name))]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one {species} reservoir named {reference_name!r}; found {len(matches)}"
            )
        row = matches.iloc[0]
        energy = pd.to_numeric(pd.Series([row.get(energy_column)]), errors="coerce").iloc[0]
        count = pd.to_numeric(pd.Series([row.get(species)]), errors="coerce").iloc[0]
        natoms = pd.to_numeric(pd.Series([row.get(atom_count_column)]), errors="coerce").iloc[0]
        if not (np.isfinite(energy) and np.isfinite(count) and np.isfinite(natoms)):
            raise ValueError(f"Reservoir {reference_name!r} lacks finite energy or atom counts")
        if count <= 0 or not np.isclose(count, natoms):
            raise ValueError(f"Reservoir {reference_name!r} is not a pure {species} calculation")
        rows.append(
            {
                "species": str(species),
                "energy_eV_per_atom": float(energy) / float(count),
                "energy_basis": str(energy_basis),
                "reference_name": str(reference_name),
                "reference_source_row": row.get(source_row_column),
            }
        )
    return pd.DataFrame(rows, columns=RESERVOIR_COLUMNS)


def elemental_energy_row_from_smallest_bulk_and_gases(
    frame: pd.DataFrame,
    *,
    metals: Sequence[str] = ("Cu", "Ni", "Ga", "Zn"),
    energy_column: str = "E",
    name_column: str = "Name",
    path_column: str = "Path",
    atom_count_column: str = "natoms",
    h2_name: str = "gasphases-H2",
    h2o_name: str = "gasphases-H2O",
    element_rules: Mapping[str, Mapping[str, object]] | None = None,
) -> pd.DataFrame:
    """Return one arithmetic-compatible reference row per element.

    By default, metal references are the smallest pure bulk calculations and
    their complete arithmetic rows are divided by the selected row's count of
    that element. Hydrogen uses the
    complete ``H2`` row divided by two and oxygen uses ``H2O - H2``. Custom
    ``element_rules`` expose the same row selection and arithmetic to the UI.
    Only numeric and SymPy-valued source columns are retained; ``Name`` is the
    sole descriptive column and identifies the resulting element.
    """
    selected_references: dict[str, str] = {}
    rules: Mapping[str, Mapping[str, object]] = element_rules or {
        **{
            metal: {
                "operation": "divide_smallest_bulk",
                "element": metal,
            }
            for metal in metals
        },
        "H": {"operation": "divide_named", "name": h2_name, "divisor": 2.0},
        "O": {
            "operation": "subtract_named",
            "minuend": h2o_name,
            "subtrahend": h2_name,
        },
    }
    paths = frame.get(path_column, pd.Series("", index=frame.index)).astype(str)
    names = frame.get(name_column, pd.Series("", index=frame.index)).astype(str)
    smallest_bulk_rows: dict[str, pd.Series] = {}
    required_bulk_elements = tuple(
        dict.fromkeys(
            str(rule.get("element", element))
            for element, rule in rules.items()
            if str(rule.get("operation", "")) == "divide_smallest_bulk"
        )
    )
    for metal in required_bulk_elements:
        count = pd.to_numeric(frame.get(metal), errors="coerce").fillna(0.0)
        pure = count.gt(0.0)
        for other in metals:
            if other != metal and other in frame:
                pure &= pd.to_numeric(frame[other], errors="coerce").fillna(0.0).eq(0.0)
        pure &= paths.str.contains("/bulk", case=False, regex=False)
        pure &= ~paths.str.contains(
            "/slabs/|/symmetricslab/|/cluster/|/gasphases/", case=False, regex=True
        )
        candidates = frame.loc[pure].copy()
        if candidates.empty:
            raise ValueError(f"No pure bulk calculation found for {metal}")
        candidates["_reference_natoms"] = pd.to_numeric(
            candidates.get(atom_count_column), errors="coerce"
        )
        candidates["_reference_energy"] = pd.to_numeric(
            candidates.get(energy_column), errors="coerce"
        )
        candidates["_reference_count"] = pd.to_numeric(candidates.get(metal), errors="coerce")
        candidates["_reference_name"] = names.loc[candidates.index]
        candidates = candidates.loc[
            candidates[["_reference_natoms", "_reference_energy", "_reference_count"]]
            .notna()
            .all(axis=1)
            & candidates["_reference_count"].gt(0.0)
        ].sort_values(["_reference_natoms", "_reference_name"])
        if candidates.empty:
            raise ValueError(f"Pure bulk calculations for {metal} lack finite inputs")
        reference = candidates.iloc[0]
        selected_references[metal] = str(reference["_reference_name"])
        smallest_bulk_rows[metal] = frame.loc[reference.name]

    def exact_named_row(name: str) -> pd.Series:
        matches = frame.loc[names.eq(name)]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one reference named {name!r}; found {len(matches)}")
        row = matches.iloc[0]
        value = pd.to_numeric(row.get(energy_column), errors="coerce")
        if pd.isna(value):
            raise ValueError(f"Reference {name!r} lacks a finite {energy_column}")
        return row

    def arithmetic_column(column: object) -> bool:
        if (
            str(column) == "source_row"
            or str(column) in INTERNAL_ROW_COLUMNS
            or pd.api.types.is_bool_dtype(frame[column])
        ):
            return False
        values = frame[column].dropna()
        return bool(len(values)) and all(
            isinstance(value, (Number, sp.Basic)) and not isinstance(value, (bool, np.bool_))
            for value in values
        )

    arithmetic_columns = [column for column in frame.columns if arithmetic_column(column)]

    def divide(row: pd.Series, divisor: float) -> dict[object, object]:
        return {
            column: (np.nan if pd.isna(row[column]) else row[column] / divisor)
            for column in arithmetic_columns
        }

    def subtract(left: pd.Series, right: pd.Series) -> dict[object, object]:
        result: dict[object, object] = {}
        for column in arithmetic_columns:
            left_value = left[column]
            right_value = right[column]
            result[column] = (
                np.nan if pd.isna(left_value) or pd.isna(right_value) else left_value - right_value
            )
        return result

    derived_rows: dict[str, dict[object, object]] = {}
    derived_lineages: dict[str, tuple[str, ...]] = {}

    def row_lineage(row: pd.Series) -> tuple[str, ...]:
        value = row.get(ROW_LINEAGE_COLUMN, ())
        if isinstance(value, str):
            return (value,)
        if isinstance(value, (list, tuple, set, np.ndarray)):
            return tuple(dict.fromkeys(map(str, value)))
        return ()

    reference_rows: list[dict[object, object]] = []
    for element, rule in rules.items():
        operation = str(rule.get("operation", ""))
        if operation == "divide_smallest_bulk":
            source_element = str(rule.get("element", element))
            if source_element not in smallest_bulk_rows:
                raise ValueError(f"No smallest-bulk candidate was selected for {source_element}")
            source_row = smallest_bulk_rows[source_element]
            divisor_value = rule.get("divisor")
            divisor = (
                float(source_row.get(source_element, np.nan))
                if divisor_value is None
                else float(divisor_value)
            )
            if not np.isfinite(divisor):
                raise ValueError(
                    f"Smallest-bulk reference for {source_element} lacks a finite "
                    f"{source_element} atom count"
                )
            if divisor == 0:
                raise ValueError(f"Element rule for {element} has a zero divisor")
            values = divide(source_row, divisor)
            for column, fallback in dict(rule.get("fallback_columns", {})).items():
                if column in values and pd.isna(values[column]):
                    fallback_value = source_row.get(str(fallback), np.nan)
                    values[column] = (
                        np.nan
                        if pd.isna(fallback_value)
                        else fallback_value / divisor
                    )
            lineage = row_lineage(source_row)
            selected_references[element] = selected_references[source_element]
        elif operation == "divide_named":
            source_name = str(rule["name"])
            divisor = float(rule.get("divisor", 1.0))
            if divisor == 0:
                raise ValueError(f"Element rule for {element} has a zero divisor")
            source_row = exact_named_row(source_name)
            values = divide(source_row, divisor)
            lineage = row_lineage(source_row)
            selected_references[element] = f"{source_name}/{divisor:g}"
        elif operation == "subtract_named":
            minuend = str(rule["minuend"])
            subtrahend = str(rule["subtrahend"])
            left = exact_named_row(minuend)
            right = exact_named_row(subtrahend)
            values = subtract(left, right)
            lineage = tuple(dict.fromkeys((*row_lineage(left), *row_lineage(right))))
            selected_references[element] = f"{minuend}-{subtrahend}"
        elif operation == "oxide_minus_element":
            source_name = str(rule["name"])
            source_element = str(rule.get("element", element))
            subtract_element = str(rule.get("subtract_element", "O"))
            if subtract_element not in derived_rows:
                raise ValueError(
                    f"Element rule for {element} requires earlier row {subtract_element}"
                )
            source = exact_named_row(source_name)
            lineage = tuple(
                dict.fromkeys((*row_lineage(source), *derived_lineages.get(subtract_element, ())))
            )
            metal_count = float(source.get(source_element, 0.0))
            subtract_count = float(source.get(subtract_element, 0.0))
            if metal_count <= 0:
                raise ValueError(f"Reference {source_name!r} has no {source_element} atoms")
            values = {}
            fallback_columns = {
                str(column): str(fallback)
                for column, fallback in dict(rule.get("fallback_columns", {})).items()
            }
            for column in arithmetic_columns:
                source_value = source[column]
                if pd.isna(source_value) and str(column) in fallback_columns:
                    source_value = source.get(fallback_columns[str(column)], np.nan)
                elemental_value = derived_rows[subtract_element].get(column, np.nan)
                values[column] = (
                    np.nan
                    if pd.isna(source_value) or pd.isna(elemental_value)
                    else (source_value - sp.Float(subtract_count) * elemental_value)
                    / sp.Float(metal_count)
                )
            selected_references[element] = (
                f"({source_name}-{subtract_count:g}*{subtract_element})/{metal_count:g}"
            )
        else:
            raise ValueError(f"Unsupported elemental row operation {operation!r} for {element}")
        reference_rows.append({"Name": str(element), **values, ROW_LINEAGE_COLUMN: lineage})
        derived_rows[str(element)] = values
        derived_lineages[str(element)] = lineage

    result = pd.DataFrame(reference_rows, columns=["Name", *arithmetic_columns, ROW_LINEAGE_COLUMN])
    result.attrs["elemental_energy_references"] = selected_references
    return result


def pure_cluster_reference_table(
    frame: pd.DataFrame,
    *,
    hosts: Sequence[str] = ("Cu", "Ni"),
    allowed_elements: Sequence[str] = ("Cu", "Ni", "Zn", "Ga"),
) -> pd.DataFrame:
    """Return materialized pure-host cluster rows without choosing among them."""
    selected: list[pd.DataFrame] = []
    for host in hosts:
        mask = pd.to_numeric(frame[host], errors="coerce").fillna(0).gt(0)
        for element in allowed_elements:
            if element != host:
                mask &= pd.to_numeric(frame[element], errors="coerce").fillna(0).eq(0)
        selected.append(frame.loc[mask].copy())
    return pd.concat(selected, ignore_index=False) if selected else frame.iloc[0:0].copy()


def surface_reference_name_from_calculation_name(name: object) -> str | None:
    """Rebuild the clean-slab name encoded by a surface calculation name.

    The structural part is located relative to the final ``slabs`` token so
    prefixed campaign names remain supported. The first ``NxMxL`` token after
    the facet is used, including names such as ``surface-o_2x2x4``.
    """
    parts = str(name).split("-")
    slab_positions = [position for position, part in enumerate(parts) if part == "slabs"]
    if not slab_positions:
        return None
    slab_position = slab_positions[-1]
    if slab_position == 0 or slab_position + 1 >= len(parts):
        return None
    size = next(
        (
            match.group(1)
            for part in parts[slab_position + 2 :]
            if (match := _SLAB_SIZE_RE.search(part)) is not None
        ),
        None,
    )
    if size is None:
        return None
    host = parts[slab_position - 1]
    facet = parts[slab_position + 1]
    clean_variant = "o_" if f"-slabs-{facet}-clean-o_{size}" in str(name) else ""
    return f"{host}-slabs-{facet}-clean-{clean_variant}{size}"


def add_surface_reference_columns(
    frame: pd.DataFrame,
    *,
    name_column: str = "Name",
    output_column: str = "surface_reference_name",
) -> pd.DataFrame:
    """Attach only the expected clean-slab calculation name."""
    if name_column not in frame:
        raise KeyError(f"Missing surface calculation name column: {name_column}")
    result = frame.copy()
    parts = result[name_column].astype("string").str.extract(_SURFACE_NAME_RE)
    valid = parts.notna().all(axis=1)
    references = pd.Series("", index=result.index, dtype=object)
    references.loc[valid] = (
        parts.loc[valid, "host"]
        + "-slabs-"
        + parts.loc[valid, "facet"]
        + "-clean-"
        + parts.loc[valid, "size"]
    ).to_numpy()
    clean_o = (
        result[name_column]
        .astype("string")
        .str.contains(r"-slabs-[^-]+-clean-o_\d+x\d+x\d+", regex=True, na=False)
    )
    references.loc[valid & clean_o] = (
        parts.loc[valid & clean_o, "host"]
        + "-slabs-"
        + parts.loc[valid & clean_o, "facet"]
        + "-clean-o_"
        + parts.loc[valid & clean_o, "size"]
    ).to_numpy()
    references = references.astype("string").str.split("_edged", n=1).str[0].fillna("")
    result[output_column] = references
    return result


def oxide_reservoir_table_from_rows(
    frame: pd.DataFrame,
    reference_definitions: Mapping[str, Mapping[str, object]],
    *,
    name_column: str = "Name",
    energy_column: str = "E",
    oxygen_column: str = "O",
    source_row_column: str = "source_row",
    energy_basis: str = "electronic_E",
) -> pd.DataFrame:
    """Build exact ZnO/Ga2O3 reservoirs normalized per formula unit."""
    rows: list[dict[str, object]] = []
    for modifier, definition in reference_definitions.items():
        reference_name = str(definition["name"])
        modifier_per_formula = float(definition["modifier_atoms"])
        oxygen_per_formula = float(definition["oxygen_atoms"])
        matches = frame.loc[frame[name_column].astype(str).eq(reference_name)]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one {modifier} oxide reservoir named {reference_name!r}; "
                f"found {len(matches)}"
            )
        row = matches.iloc[0]
        energy = pd.to_numeric(pd.Series([row.get(energy_column)]), errors="coerce").iloc[0]
        modifier_count = pd.to_numeric(pd.Series([row.get(modifier)]), errors="coerce").iloc[0]
        oxygen_count = pd.to_numeric(pd.Series([row.get(oxygen_column)]), errors="coerce").iloc[0]
        if not all(np.isfinite(value) for value in (energy, modifier_count, oxygen_count)):
            raise ValueError(f"Oxide reservoir {reference_name!r} lacks finite inputs")
        formula_units = float(modifier_count) / modifier_per_formula
        if formula_units <= 0 or not np.isclose(
            float(oxygen_count), formula_units * oxygen_per_formula
        ):
            raise ValueError(
                f"Oxide reservoir {reference_name!r} does not match "
                f"{modifier_per_formula:g} {modifier} : {oxygen_per_formula:g} O"
            )
        rows.append(
            {
                "modifier": str(modifier),
                "oxide_reference_name": reference_name,
                "oxide_energy_eV_per_formula": float(energy) / formula_units,
                "modifier_atoms_per_formula": modifier_per_formula,
                "oxygen_atoms_per_formula": oxygen_per_formula,
                "energy_basis": str(energy_basis),
                "reference_source_row": row.get(source_row_column),
            }
        )
    return pd.DataFrame(rows, columns=OXIDE_RESERVOIR_COLUMNS)


def add_surface_alloying_energy_symbolic(
    frame: pd.DataFrame,
    elemental_reservoirs: pd.DataFrame,
    oxide_reservoirs: pd.DataFrame,
    *,
    name_column: str = "Name",
    energy_column: str = "E",
    reference_name_column: str = "surface_reference_name",
    oxygen_symbol: str = "mu_O",
    output_column: str = "surface_alloying_energy_symbolic_eV",
) -> pd.DataFrame:
    """Add the atom-balanced surface-alloying energy and no helper columns.

    For every Cu, Ni, Zn and Ga count the operation uses
    ``E - E_ref - sum((n - n_ref) * mu)``. Zn and Ga chemical potentials are
    supplied by their oxide reservoirs and may therefore contain ``mu_O``.
    """
    elemental_values, _names, elemental_basis = _reservoir_maps(elemental_reservoirs)
    oxide_lookup = {str(row["modifier"]): row for _, row in oxide_reservoirs.iterrows()}
    reference_lookup: dict[str, pd.Series] = {}
    for _, reference_row in frame.iterrows():
        reference_lookup.setdefault(str(reference_row.get(name_column, "")), reference_row)
    oxide_basis = set(oxide_reservoirs.get("energy_basis", pd.Series(dtype=str)).astype(str))
    basis_mismatch = bool(
        (elemental_basis and elemental_basis != {"electronic_E"})
        or (oxide_basis and oxide_basis != {"electronic_E"})
    )
    mu_o = sp.Symbol(str(oxygen_symbol))
    chemical_potentials: dict[str, object] = dict(elemental_values)
    for modifier, oxide in oxide_lookup.items():
        oxide_energy = _finite_float(oxide.get("oxide_energy_eV_per_formula"))
        modifier_atoms = _finite_float(oxide.get("modifier_atoms_per_formula"))
        oxygen_atoms = _finite_float(oxide.get("oxygen_atoms_per_formula"))
        if (
            all(np.isfinite(value) for value in (oxide_energy, modifier_atoms, oxygen_atoms))
            and modifier_atoms > 0
        ):
            chemical_potentials[modifier] = (
                sp.Float(oxide_energy) - sp.Float(oxygen_atoms) * mu_o
            ) / sp.Float(modifier_atoms)
    expressions: list[object] = []

    for _, row in frame.iterrows():
        expression: object = np.nan
        reference_name = str(row.get(reference_name_column, ""))
        reference_row = reference_lookup.get(reference_name)
        if reference_row is not None and not basis_mismatch:
            energy = _finite_float(row.get(energy_column))
            reference_energy = _finite_float(reference_row.get(energy_column))
            deltas = {
                element: _finite_float(row.get(element)) - _finite_float(reference_row.get(element))
                for element in ("Cu", "Ni", "Zn", "Ga")
            }
            required = {
                element
                for element, delta in deltas.items()
                if np.isfinite(delta) and not np.isclose(delta, 0.0)
            }
            if (
                np.isfinite(energy)
                and np.isfinite(reference_energy)
                and all(np.isfinite(delta) for delta in deltas.values())
                and required.issubset(chemical_potentials)
            ):
                expression = sp.Float(energy - reference_energy)
                for element, delta in deltas.items():
                    expression -= sp.Float(delta) * chemical_potentials.get(element, 0.0)
        expressions.append(expression)

    result = frame.copy()
    result[output_column] = expressions
    return result


def evaluate_symbolic_column(
    frame: pd.DataFrame,
    *,
    input_column: str,
    symbol: str,
    value: float,
    output_column: str,
    round_decimals: int | None = 3,
) -> pd.DataFrame:
    """Evaluate one named symbol and round only the final numerical result."""
    if input_column not in frame:
        raise KeyError(f"Missing symbolic input column: {input_column}")
    target = sp.Symbol(str(symbol))
    expressions = frame[input_column]
    evaluated = pd.Series(np.nan, index=frame.index, dtype=float)
    for index, expression in expressions.items():
        try:
            symbolic_expression = sp.sympify(expression)
            result = symbolic_expression.subs(target, float(value))
            numeric = float(result) if not result.free_symbols else np.nan
        except (TypeError, ValueError, sp.SympifyError):
            numeric = np.nan
        if np.isfinite(numeric) and round_decimals is not None:
            numeric = round(numeric, round_decimals)
        evaluated.loc[index] = numeric
    output = frame.copy()
    output[output_column] = evaluated.to_numpy()
    return output


def add_bulk_alloy_formation_energy(
    frame: pd.DataFrame,
    reservoirs: pd.DataFrame,
    *,
    energy_column: str = "E",
    count_columns: Mapping[str, str] | None = None,
    output_column: str = "formation_energy_per_atom_eV",
    per_volume_output_column: str | None = None,
    volume_column: str = "volume",
    structure_column: str = "struc",
    expected_energy_basis: str = "electronic_E",
    round_decimals: int | None = 3,
) -> pd.DataFrame:
    """Add formation energy per atom and optionally unrounded energy per volume."""
    counts = dict(count_columns or {name: name for name in ("Cu", "Ni", "Zn", "Ga")})
    values, names, basis = _reservoir_maps(reservoirs)
    result = frame.copy()
    energy = pd.to_numeric(result[energy_column], errors="coerce")
    total_atoms = pd.Series(0.0, index=result.index)
    reference_total = pd.Series(0.0, index=result.index)
    missing = pd.Series("", index=result.index, dtype=object)
    for species, column in counts.items():
        count = pd.to_numeric(result[column], errors="coerce")
        total_atoms += count.fillna(0.0)
        if species in values:
            reference_total += count * values[species]
        else:
            affected = count.fillna(0.0).ne(0.0)
            missing.loc[affected] = missing.loc[affected].map(
                lambda current, item=species: ";".join(filter(None, (current, item)))
            )
    status = pd.Series("ok", index=result.index, dtype=object)
    status.loc[missing.ne("")] = "missing_reservoir"
    if basis and basis != {expected_energy_basis}:
        status[:] = "incompatible_energy_basis"
    total_formation = energy - reference_total
    value = total_formation / total_atoms.where(total_atoms.ne(0.0))
    status.loc[value.isna() & status.eq("ok")] = "invalid_input"
    value.loc[status.ne("ok")] = np.nan
    result[output_column] = value.round(round_decimals) if round_decimals is not None else value
    result[f"{output_column}_status"] = status
    result[f"{output_column}_missing_reservoirs"] = missing
    if per_volume_output_column is not None:
        volumes = _bulk_cell_volumes(
            result,
            volume_column=volume_column,
            structure_column=structure_column,
        )
        per_volume = total_formation / volumes.where(volumes.gt(0.0))
        per_volume.loc[status.ne("ok")] = np.nan
        result[per_volume_output_column] = per_volume
        volume_status = status.copy()
        invalid_volume = (volumes.le(0.0) | volumes.isna()) & status.eq("ok")
        volume_status.loc[invalid_volume] = "invalid_cell_volume"
        result[f"{per_volume_output_column}_status"] = volume_status
        result[f"{per_volume_output_column}_unit"] = "eV/A^3"
        result[f"{per_volume_output_column}_normalization"] = "volume"
    result["elemental_reference_names"] = ";".join(
        f"{species}={names.get(species, '')}" for species in counts
    )
    return result


def add_cluster_alloy_formation_energy(
    frame: pd.DataFrame,
    cluster_references: pd.DataFrame,
    reservoirs: pd.DataFrame,
    *,
    host: str,
    modifier: str,
    energy_column: str = "E",
    output_column: str = "cluster_alloy_formation_energy_eV",
    expected_energy_basis: str = "electronic_E",
    round_decimals: int | None = 3,
    reference_name_output_column: str = "cluster_reference_name",
) -> pd.DataFrame:
    """Match exact pure-host clusters and add substitution energies.

    A unique match requires the same host, atom count and polarization marker.
    Rows whose path does not declare polarization are deliberately not guessed.
    """
    reservoir_values, reservoir_names, basis = _reservoir_maps(reservoirs)
    result = frame.copy()
    refs = pure_cluster_reference_table(cluster_references, hosts=(host,))
    missing_reservoir = host not in reservoir_values or modifier not in reservoir_values
    basis_mismatch = bool(basis and basis != {expected_energy_basis})
    reference_keys = pd.DataFrame(
        {
            "_cluster_natoms": pd.to_numeric(refs.get("natoms"), errors="coerce"),
            "_cluster_polarization": [
                _cluster_polarization(path, name)
                for path, name in zip(
                    refs.get("Path", pd.Series("", index=refs.index)),
                    refs.get("Name", pd.Series("", index=refs.index)),
                    strict=True,
                )
            ],
            "_reference_name": refs.get("Name", pd.Series("", index=refs.index)),
            "_reference_source_row": refs.get("source_row", pd.Series(np.nan, index=refs.index)),
            "_reference_energy": pd.to_numeric(refs.get(energy_column), errors="coerce"),
        }
    )
    reference_keys = reference_keys.loc[
        reference_keys["_cluster_natoms"].notna() & reference_keys["_cluster_polarization"].ne("")
    ]
    key_columns = ["_cluster_natoms", "_cluster_polarization"]
    reference_keys["_reference_candidate_count"] = reference_keys.groupby(
        key_columns, dropna=False
    )["_reference_name"].transform("size")
    reference_keys = reference_keys.drop_duplicates(key_columns, keep="first")

    working = pd.DataFrame(
        {
            "_row_position": np.arange(len(result)),
            "_cluster_natoms": pd.to_numeric(result.get("natoms"), errors="coerce"),
            "_cluster_polarization": [
                _cluster_polarization(path, name)
                for path, name in zip(
                    result.get("Path", pd.Series("", index=result.index)),
                    result.get("Name", pd.Series("", index=result.index)),
                    strict=True,
                )
            ],
            "_target_energy": pd.to_numeric(result.get(energy_column), errors="coerce"),
            "_modifier_count": pd.to_numeric(result.get(modifier), errors="coerce"),
        }
    ).merge(reference_keys, on=key_columns, how="left", validate="many_to_one")
    working = working.sort_values("_row_position")
    match_status = pd.Series("ok", index=working.index, dtype=object)
    match_status.loc[working["_cluster_polarization"].eq("")] = "ambiguous_reference"
    match_status.loc[
        working["_cluster_polarization"].ne("") & working["_reference_candidate_count"].isna()
    ] = "missing_reference"
    match_status.loc[working["_reference_candidate_count"].gt(1)] = "ambiguous_reference"
    unique_reference = match_status.eq("ok")
    result[reference_name_output_column] = (
        working["_reference_name"].where(unique_reference, "").to_numpy()
    )
    result["cluster_reference_source_row"] = (
        working["_reference_source_row"].where(unique_reference).to_numpy()
    )
    result["cluster_reference_E_eV"] = (
        working["_reference_energy"].where(unique_reference).to_numpy(dtype=float)
    )
    result["cluster_reference_status"] = match_status.to_numpy()

    energy_status = match_status.copy()
    if missing_reservoir:
        energy_status.loc[energy_status.eq("ok")] = "missing_reservoir"
    if basis_mismatch:
        energy_status.loc[energy_status.eq("ok")] = "incompatible_energy_basis"
    valid_inputs = (
        np.isfinite(working["_target_energy"])
        & np.isfinite(working["_reference_energy"])
        & np.isfinite(working["_modifier_count"])
        & working["_modifier_count"].gt(0)
    )
    energy_status.loc[energy_status.eq("ok") & ~valid_inputs] = "invalid_input"
    final_values = (
        working["_target_energy"]
        - working["_reference_energy"]
        - working["_modifier_count"]
        * (reservoir_values.get(modifier, np.nan) - reservoir_values.get(host, np.nan))
    ).where(energy_status.eq("ok"))
    final_per_atom = final_values / working["_cluster_natoms"].where(
        working["_cluster_natoms"].ne(0)
    )
    final_per_modifier = final_values / working["_modifier_count"].where(
        working["_modifier_count"].ne(0)
    )
    if round_decimals is not None:
        final_values = final_values.round(round_decimals)
        final_per_atom = final_per_atom.round(round_decimals)
        final_per_modifier = final_per_modifier.round(round_decimals)
    result[output_column] = final_values.to_numpy(dtype=float)
    result[f"{output_column}_per_atom"] = final_per_atom.to_numpy(dtype=float)
    result[f"{output_column}_per_modifier"] = final_per_modifier.to_numpy(dtype=float)
    result[f"{output_column}_status"] = energy_status.to_numpy()
    result["cluster_elemental_reference_names"] = (
        f"{host}={reservoir_names.get(host, '')};{modifier}={reservoir_names.get(modifier, '')}"
    )
    return result


def elemental_quantity_map(
    elemental_information: pd.DataFrame,
    *,
    quantity_column: str = "Free_G",
    name_column: str = "Name",
) -> dict[str, sp.Basic]:
    """Return unique symbolic elemental quantities from row-oriented data."""
    if name_column not in elemental_information or quantity_column not in elemental_information:
        raise KeyError(f"Elemental information requires {name_column!r} and {quantity_column!r}")
    result: dict[str, sp.Basic] = {}
    for name, group in elemental_information.groupby(name_column, sort=False, dropna=False):
        element = str(name)
        if len(group) != 1:
            raise ValueError(
                f"Expected one elemental-information row for {element}; found {len(group)}"
            )
        value = group.iloc[0][quantity_column]
        if not pd.isna(value):
            result[element] = sp.sympify(value)
    return result


def elemental_rows_to_reservoir_table(
    elemental_information: pd.DataFrame,
    *,
    quantity_column: str = "E",
    energy_basis: str = "electronic_E",
) -> pd.DataFrame:
    """Adapt row-oriented elemental information for legacy energy operations."""
    values = elemental_quantity_map(elemental_information, quantity_column=quantity_column)
    rows = []
    for element, value in values.items():
        if value.free_symbols:
            raise ValueError(
                f"Element {element} {quantity_column} remains symbolic and cannot "
                "be used by a numeric reservoir operation"
            )
        rows.append(
            {
                "species": element,
                "energy_eV_per_atom": float(value),
                "energy_basis": energy_basis,
                "reference_name": element,
                "reference_source_row": np.nan,
            }
        )
    return pd.DataFrame(rows, columns=RESERVOIR_COLUMNS)


def add_bulk_alloy_formation_quantity(
    frame: pd.DataFrame,
    elemental_information: pd.DataFrame,
    *,
    quantity_column: str = "Free_G",
    count_columns: Mapping[str, str] | None = None,
    output_column: str = "formation_free_energy_per_atom_eV",
    per_volume_output_column: str | None = None,
    volume_column: str = "volume",
    structure_column: str = "struc",
    pressure_modifier_column: str | None = None,
    pressure_oxygen_per_modifier: float | None = None,
    temperature_symbol: str = "T",
    pressure_ratio_symbol: str = "p_H2_over_p_H2O",
) -> pd.DataFrame:
    """Add symbolic formation quantity per atom and optionally per cell volume."""
    counts = dict(count_columns or {name: name for name in ("Cu", "Ni", "Zn", "Ga")})
    chemical_potentials = elemental_quantity_map(
        elemental_information, quantity_column=quantity_column
    )
    output = frame.copy()
    values: list[object] = []
    per_volume_values: list[object] = []
    statuses: list[str] = []
    for _, row in output.iterrows():
        value = row.get(quantity_column)
        if pd.isna(value):
            values.append(np.nan)
            per_volume_values.append(np.nan)
            statuses.append("invalid_input")
            continue
        expression = sp.sympify(value)
        total_atoms = 0.0
        missing: list[str] = []
        for element, column in counts.items():
            count = pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
            count = 0.0 if pd.isna(count) else float(count)
            total_atoms += count
            if count and element not in chemical_potentials:
                missing.append(element)
            elif count:
                expression -= sp.Float(count) * chemical_potentials[element]
        if missing:
            values.append(np.nan)
            per_volume_values.append(np.nan)
            statuses.append(f"missing_elemental_information:{','.join(missing)}")
        elif total_atoms <= 0:
            values.append(np.nan)
            per_volume_values.append(np.nan)
            statuses.append("invalid_atom_count")
        else:
            values.append(sp.simplify(expression / sp.Float(total_atoms)))
            volume = _bulk_cell_volume(
                row,
                volume_column=volume_column,
                structure_column=structure_column,
            )
            if np.isfinite(volume) and volume > 0.0:
                phase_expression = expression / sp.Float(volume)
                if pressure_oxygen_per_modifier is not None:
                    if not pressure_modifier_column:
                        raise ValueError(
                            "pressure_modifier_column is required with pressure_oxygen_per_modifier"
                        )
                    modifier_count = pd.to_numeric(
                        pd.Series([row.get(pressure_modifier_column)]),
                        errors="coerce",
                    ).iloc[0]
                    if pd.isna(modifier_count):
                        phase_expression = sp.nan
                    else:
                        temperature = sp.Symbol(temperature_symbol, real=True)
                        ratio = sp.Symbol(pressure_ratio_symbol, positive=True)
                        for symbol in tuple(phase_expression.free_symbols):
                            if str(symbol) == temperature_symbol:
                                phase_expression = phase_expression.subs(symbol, temperature)
                        phase_expression -= (
                            sp.Float(pressure_oxygen_per_modifier)
                            * sp.Float(modifier_count)
                            / sp.Float(volume)
                            * sp.Float(8.617333262145e-5)
                            * temperature
                            * sp.log(ratio)
                        )
                per_volume_values.append(sp.simplify(phase_expression))
            else:
                per_volume_values.append(np.nan)
            statuses.append("ok")
    output[output_column] = pd.Series(values, index=output.index, dtype=object)
    output[f"{output_column}_status"] = statuses
    if per_volume_output_column is not None:
        output[per_volume_output_column] = pd.Series(
            per_volume_values, index=output.index, dtype=object
        )
        output[f"{per_volume_output_column}_status"] = [
            "invalid_cell_volume" if status == "ok" and pd.isna(value) else status
            for status, value in zip(statuses, per_volume_values, strict=True)
        ]
        output[f"{per_volume_output_column}_unit"] = "eV/A^3"
        output[f"{per_volume_output_column}_normalization"] = "volume"
    return output


def _bulk_cell_volume(
    row: pd.Series,
    *,
    volume_column: str,
    structure_column: str,
) -> float:
    """Return a materialized volume, falling back to the ASE cell volume."""
    materialized = pd.to_numeric(pd.Series([row.get(volume_column)]), errors="coerce").iloc[0]
    if pd.notna(materialized) and float(materialized) > 0.0:
        return float(materialized)
    structure = row.get(structure_column)
    try:
        return float(structure.get_volume())
    except (AttributeError, TypeError, ValueError):
        return np.nan


def _bulk_cell_volumes(
    frame: pd.DataFrame,
    *,
    volume_column: str,
    structure_column: str,
) -> pd.Series:
    return frame.apply(
        _bulk_cell_volume,
        axis=1,
        volume_column=volume_column,
        structure_column=structure_column,
    ).astype(float)


def add_reference_alloy_formation_quantity(
    frame: pd.DataFrame,
    references: pd.DataFrame,
    elemental_information: pd.DataFrame,
    *,
    quantity_column: str = "Free_G",
    reference_name_column: str = "surface_reference_name",
    count_columns: Mapping[str, str] | None = None,
    modifier_columns: Sequence[str] = ("Zn", "Ga"),
    output_column: str = "alloying_free_energy_eV_per_modifier",
    total_output_column: str | None = None,
    per_area_output_column: str | None = None,
    phase_expression_output_column: str | None = None,
    structure_column: str = "struc",
) -> pd.DataFrame:
    """Add reference-delta alloying quantity per signed modifier delta.

    Modifier normalization uses ``count(row) - count(reference)``.  A negative
    delta is valid (for example, pure Ni compared with an Ni3Ga reference) and
    represents modifier removal; only a zero delta cannot be normalized per
    modifier.
    """
    counts = dict(count_columns or {name: name for name in ("Cu", "Ni", "Zn", "Ga")})
    chemical_potentials = elemental_quantity_map(
        elemental_information, quantity_column=quantity_column
    )
    reference_lookup: dict[str, list[pd.Series]] = {}
    for _, reference in references.iterrows():
        reference_lookup.setdefault(str(reference.get("Name")), []).append(reference)
    output = frame.copy()
    values: list[object] = []
    total_values: list[object] = []
    per_area_values: list[object] = []
    statuses: list[str] = []
    for _, row in output.iterrows():
        matches = reference_lookup.get(str(row.get(reference_name_column)), [])
        if len(matches) != 1:
            values.append(np.nan)
            total_values.append(np.nan)
            per_area_values.append(np.nan)
            statuses.append("missing_reference" if not matches else "ambiguous_reference")
            continue
        reference = matches[0]
        row_value = row.get(quantity_column)
        reference_value = reference.get(quantity_column)
        if pd.isna(row_value) or pd.isna(reference_value):
            values.append(np.nan)
            total_values.append(np.nan)
            per_area_values.append(np.nan)
            statuses.append("invalid_input")
            continue
        expression = sp.sympify(row_value) - sp.sympify(reference_value)
        missing: list[str] = []
        count_deltas: dict[str, float] = {}
        for element, column in counts.items():
            row_count = pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
            ref_count = pd.to_numeric(pd.Series([reference.get(column)]), errors="coerce").iloc[0]
            delta = (0.0 if pd.isna(row_count) else float(row_count)) - (
                0.0 if pd.isna(ref_count) else float(ref_count)
            )
            count_deltas[element] = delta
            if delta and element not in chemical_potentials:
                missing.append(element)
            elif delta:
                expression -= sp.Float(delta) * chemical_potentials[element]
        modifiers = sum(count_deltas.get(element, 0.0) for element in modifier_columns)
        if missing:
            values.append(np.nan)
            total_values.append(np.nan)
            per_area_values.append(np.nan)
            statuses.append(f"missing_elemental_information:{','.join(missing)}")
        elif not np.isfinite(modifiers) or modifiers == 0:
            values.append(np.nan)
            total_values.append(np.nan)
            per_area_values.append(np.nan)
            statuses.append("invalid_modifier_count")
        else:
            total_expression = sp.simplify(expression)
            total_values.append(
                total_expression
                if total_expression.free_symbols
                else float(total_expression)
            )
            values.append(sp.simplify(expression / sp.Float(modifiers)))
            if per_area_output_column is None:
                per_area_values.append(np.nan)
                statuses.append("ok")
                continue
            structure = row.get(structure_column)
            try:
                cell = np.asarray(structure.cell.array, dtype=float)
                area = float(np.linalg.norm(np.cross(cell[0], cell[1])))
            except (AttributeError, TypeError, ValueError, IndexError):
                area = np.nan
            if not np.isfinite(area) or area <= 0.0:
                per_area_values.append(np.nan)
                statuses.append("invalid_surface_area")
            else:
                per_area_values.append(sp.simplify(expression / sp.Float(area)))
                statuses.append("ok")
    output[output_column] = pd.Series(values, index=output.index, dtype=object)
    if total_output_column is not None:
        output[total_output_column] = pd.Series(
            total_values, index=output.index, dtype=object
        )
        output[f"{total_output_column}_status"] = statuses
    if per_area_output_column is not None:
        area_series = pd.Series(per_area_values, index=output.index, dtype=object)
        output[per_area_output_column] = area_series
        output[f"{per_area_output_column}_unit"] = "eV/A^2"
        output[f"{per_area_output_column}_normalization"] = "area"
        if phase_expression_output_column is not None:
            output[phase_expression_output_column] = area_series
            output[f"{phase_expression_output_column}_status"] = statuses
            output[f"{phase_expression_output_column}_unit"] = "eV/A^2"
            output[f"{phase_expression_output_column}_normalization"] = "area"
    output[f"{output_column}_status"] = statuses
    return output


def _reservoir_maps(
    reservoirs: pd.DataFrame,
) -> tuple[dict[str, float], dict[str, str], set[str]]:
    values: dict[str, float] = {}
    names: dict[str, str] = {}
    basis: set[str] = set()
    for _, row in reservoirs.iterrows():
        species = str(row.get("species", "")).strip()
        value = pd.to_numeric(pd.Series([row.get("energy_eV_per_atom")]), errors="coerce").iloc[0]
        if species and np.isfinite(value):
            if species in values:
                raise ValueError(f"Duplicate reservoir species: {species}")
            values[species] = float(value)
            names[species] = str(row.get("reference_name", ""))
        energy_basis = str(row.get("energy_basis", "")).strip()
        if energy_basis:
            basis.add(energy_basis)
    return values, names, basis


def _cluster_polarization(path: object, name: object) -> str:
    text = f"{path} {name}".casefold()
    if re.search(r"(?:^|[/_-])nonpolarized(?:$|[/_-])", text):
        return "nonpolarized"
    if re.search(r"(?:^|[/_-])polarized(?:$|[/_-])", text):
        return "polarized"
    return ""


def _finite_int(value: object) -> int | None:
    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return int(round(float(number))) if np.isfinite(number) else None


def _finite_float(value: object) -> float:
    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(number) if np.isfinite(number) else np.nan


def _positive_count(value: object) -> bool:
    number = _finite_float(value)
    return bool(np.isfinite(number) and number > 0)
