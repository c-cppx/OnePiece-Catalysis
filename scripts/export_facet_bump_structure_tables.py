"""Export ASE PNGs and LaTeX tables for the four consolidated bump charts."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from onepiece_studio.desktop_project import LazySnapshotFrames

from onepiece.node_export import export_node_structure_images

WORKSPACE = Path("workspaces/adsorbate_reaction_free_energies.onepiece-v2.json")
OUTPUT = Path("workspaces/images/adsorbates/facet_bump_structures")
FACETS = ("100", "110", "111", "211")
SYSTEM_ORDER = ("Cu", "CuGa", "CuZn", "Ni", "NiGa", "NiZn")
ENERGY_COLUMN = "adsorption_free_energy_per_adsorbate_eV"
REFERENCE_COLUMN = "adsorption_free_energy_reference_scheme"
EXPECTED_REFERENCE = (
    "balanced pathway Gibbs energies at materialized temperature relative to CO2, H2, and H2O"
)
STATE_LABELS = {
    "CO2*": r"CO$_2^*$",
    "COOH*": r"COOH$^*$",
    "HCOO*": r"HCOO$^*$",
    "HCOOH*": r"HCOOH$^*$",
    "HCO* + H2O(g)": r"HCO$^*$",
    "CO* + H2O(g)": r"CO$^*$",
    "H2COO*": r"H$_2$COO$^*$",
    "H2COOH*": r"H$_2$COOH$^*$",
    "H2CO* + H2O(g)": r"H$_2$CO$^*$",
    "CH3O* + H2O(g)": r"CH$_3$O$^*$",
    "CH3OH* + H2O(g)": r"CH$_3$OH$^*$",
    "C* + 2 H2O(g)": r"C$^*$",
    "CH* + 2 H2O(g)": r"CH$^*$",
    "CH2* + 2 H2O(g)": r"CH$_2^*$",
    "CH3* + 2 H2O(g)": r"CH$_3^*$",
}


def _safe(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._") or "row"


def _latex_escape(value: object) -> str:
    return str(value).replace("_", r"\_").replace("%", r"\%")


def _validate(frame: pd.DataFrame, node_id: str) -> pd.DataFrame:
    required = {
        "Name",
        "struc",
        "reaction_state",
        "state_order",
        "facet_bump_system",
        "surface_label",
        ENERGY_COLUMN,
        REFERENCE_COLUMN,
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(
            f"{node_id} cannot be exported: missing authoritative columns {missing}. "
            "The exporter never reconstructs scientific values."
        )
    schemes = frame[REFERENCE_COLUMN].dropna().astype(str)
    unexpected = sorted(set(schemes).difference({EXPECTED_REFERENCE}))
    if schemes.empty or unexpected:
        raise ValueError(
            f"{node_id} requires {REFERENCE_COLUMN!r}={EXPECTED_REFERENCE!r}; "
            f"found {sorted(set(schemes))!r}."
        )
    result = pd.DataFrame(frame).copy()
    result[ENERGY_COLUMN] = pd.to_numeric(result[ENERGY_COLUMN], errors="coerce")
    if result[ENERGY_COLUMN].isna().any():
        invalid = result.index[result[ENERGY_COLUMN].isna()].tolist()
        raise ValueError(f"{node_id} has non-finite plotted energies at rows {invalid[:20]}")
    counts = result.groupby("reaction_state")["facet_bump_system"].nunique()
    incomplete = counts.loc[~counts.eq(len(SYSTEM_ORDER))].to_dict()
    if incomplete:
        raise ValueError(f"{node_id} contains incomplete six-series states: {incomplete}")
    return result


def _table_frame(frame: pd.DataFrame, image_paths: pd.Series) -> pd.DataFrame:
    rows = frame.loc[:, ["facet_bump_system", "reaction_state", ENERGY_COLUMN]].copy()
    rows["image_path"] = image_paths.reindex(frame.index)
    rows["cell"] = (
        r"\shortstack{\includegraphics[width=1.20cm]{"
        + rows["image_path"].astype(str)
        + r"} \\ $\Delta G_{\mathrm{ads}}="
        + rows[ENERGY_COLUMN].map(lambda value: f"{float(value):+.2f}")
        + r"$ eV}"
    )
    table = rows.pivot(
        index="facet_bump_system", columns="reaction_state", values="cell"
    )
    state_order = (
        frame[["reaction_state", "state_order"]]
        .drop_duplicates()
        .sort_values("state_order", kind="mergesort")["reaction_state"]
        .tolist()
    )
    labels = (
        frame[["facet_bump_system", "surface_label"]]
        .drop_duplicates("facet_bump_system")
        .set_index("facet_bump_system")["surface_label"]
        .map(_latex_escape)
    )
    table = table.reindex(index=SYSTEM_ORDER, columns=state_order)
    return table.rename(index=labels.to_dict())


def _latex_table(frame: pd.DataFrame, facet: str, image_paths: pd.Series) -> str:
    table = (
        _table_frame(frame, image_paths)
        .rename(columns=STATE_LABELS)
        .rename_axis(index="Surface", columns=None)
    )
    tabular = table.to_latex(
        escape=False,
        na_rep="--",
        index_names=False,
        column_format="l" + "c" * len(table.columns),
    )
    first_header = f" & {table.columns[0]}"
    tabular = tabular.replace(first_header, f"Surface & {table.columns[0]}", 1)
    return "\n".join(
        (
            "% Required packages: graphicx, booktabs, pdflscape",
            r"\begin{landscape}",
            r"\begin{table}",
            r"\centering \setlength{\tabcolsep}{2pt}",
            r"\scriptsize",
            rf"\caption{{ASE-rendered structures used in the consolidated ({facet}) bump diagram.}}",
            rf"\label{{tab:facet-{facet}-bump-adsorbate-structures}}",
            tabular.rstrip(),
            r"\end{table}",
            r"\end{landscape}",
            "",
        )
    )


def build(workspace: Path, output: Path) -> Path:
    workspace = workspace.resolve()
    payload = json.loads(workspace.read_text(encoding="utf-8"))
    data = workspace.parent / str(payload["data_file"])
    snapshots = LazySnapshotFrames(data, tuple(payload["materialized_nodes"]))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    accounting: dict[str, object] = {}
    facet_files: list[Path] = []

    for facet in FACETS:
        node_id = f"facet_{facet}_complete_bump_data"
        frame = _validate(pd.DataFrame(snapshots[node_id]), node_id)
        facet_dir = output / facet
        image_paths = pd.Series(index=frame.index, dtype=object)
        image_count = missing = failed = 0
        for system in SYSTEM_ORDER:
            selected = frame.loc[frame["facet_bump_system"].astype(str).eq(system)]
            target = facet_dir / system
            result = export_node_structure_images(
                selected,
                target,
                rotation_x=0.0,
                rotation_y=0.0,
                rotation_z=0.0,
            )
            image_count += result.image_count
            missing += result.missing_structure_count
            failed += result.failed_count
            image_paths.loc[selected.index] = selected["Name"].map(
                lambda name, directory=target: (
                    directory / f"{_safe(name)}.png"
                ).resolve().as_posix()
            )
        absent_files = image_paths.loc[
            ~image_paths.map(lambda value: Path(str(value)).is_file())
        ].tolist()
        if absent_files or missing or failed:
            raise ValueError(
                f"Facet {facet} structure export was incomplete: absent={absent_files[:20]}, "
                f"missing_structure={missing}, failed={failed}"
            )
        table = facet_dir / f"facet_{facet}_bump_adsorbate_structures.tex"
        table.write_text(_latex_table(frame, facet, image_paths), encoding="utf-8")
        facet_files.append(table)
        accounting[facet] = {
            "source_node": node_id,
            "source_rows": int(len(frame)),
            "systems": int(frame["facet_bump_system"].nunique()),
            "shared_adsorbates": int(frame["reaction_state"].nunique()),
            "image_count": image_count,
            "latex_table": str(table.relative_to(output)),
            "alloy_percent_by_system": {
                str(system): float(value)
                for system, value in frame.groupby("facet_bump_system")[
                    "facet_bump_alloy_percent"
                ].first().dropna().items()
            },
        }

    master = output / "all_facet_bump_structure_tables.tex"
    preamble = "\n".join(
        (
            r"\documentclass[a4paper]{article}",
            r"\usepackage[margin=5mm]{geometry}",
            r"\usepackage{graphicx}",
            r"\usepackage{booktabs}",
            r"\usepackage{pdflscape}",
            r"\pagestyle{empty}",
            r"\begin{document}",
        )
    )
    inputs = "\n".join(rf"\input{{{path.resolve().as_posix()}}}" for path in facet_files)
    master.write_text(preamble + "\n" + inputs + "\n\\end{document}\n", encoding="utf-8")
    manifest = {
        "asset_group": "facet_bump_structure_tables",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": str(Path(__file__).resolve()),
        "workspace": str(workspace),
        "workspace_sha256": hashlib.sha256(workspace.read_bytes()).hexdigest(),
        "data_file": str(data),
        "source_mode": "materialized workspace HDF only; calculation paths were not opened",
        "selection_rule": "exact rows materialized for the four consolidated six-series bump charts",
        "value_column": ENERGY_COLUMN,
        "reference_metadata_column": REFERENCE_COLUMN,
        "expected_reference_scheme": EXPECTED_REFERENCE,
        "scientific_recomputation": False,
        "rotation_degrees": {"x": 0.0, "y": 0.0, "z": 0.0},
        "master_latex": master.name,
        "accounting": accounting,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return master


def main() -> None:
    print(build(WORKSPACE, OUTPUT))


if __name__ == "__main__":
    main()
