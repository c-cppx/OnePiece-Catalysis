"""Export ASE structure images and sideways LaTeX tables for non-111 cohorts."""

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
OUTPUT = Path("workspaces/images/adsorbates/structures_non111")
FREE_ENERGY_COLUMN = "adsorption_free_energy_per_adsorbate_eV"
REFERENCE_COLUMN = "adsorption_free_energy_reference_scheme"
EXPECTED_REFERENCE = (
    "balanced pathway Gibbs energies at materialized temperature relative to CO2, H2, and H2O"
)

COHORTS = {
    "100_2x2_surface_50": {
        "facet": "100",
        "title": r"(100), $2\times2\times4$, 50\% surface alloys",
    },
    "100_4x4_surface_50": {
        "facet": "100",
        "title": r"(100), $4\times4\times4$, 50\% surface alloys",
    },
    "110_2x3_zn_100": {
        "facet": "110",
        "title": r"(110), $2\times3\times4$, Zn-rich surfaces",
    },
    "110_2x2_niga_50": {
        "facet": "110",
        "title": r"(110), $2\times2\times4$, NiGa configurations",
    },
    "211_3x3_surface_11": {
        "facet": "211",
        "title": r"(211), $3\times3\times4$, 11\% surface alloys",
    },
    "211_3x3_zn_33": {
        "facet": "211",
        "title": r"(211), $3\times3\times4$, 33\% Zn surface alloys",
    },
    "211_4x3_ga_17": {
        "facet": "211",
        "title": r"(211), $4\times3\times4$, 17\% Ga surface alloys",
    },
}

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


def _surface_label(value: object) -> str:
    text = str(value)
    if text.startswith("Cu-slabs-"):
        return "Cu"
    if text.startswith("Ni-slabs-"):
        return "Ni"
    return text


def _state_order(frame: pd.DataFrame) -> tuple[str, ...]:
    ordered = (
        frame[["reaction_state", "bump_state_order"]]
        .dropna()
        .drop_duplicates()
        .sort_values("bump_state_order", kind="mergesort")
    )
    return tuple(ordered["reaction_state"].astype(str))


def _latex_table(
    *,
    cohort_id: str,
    title: str,
    state_order: tuple[str, ...],
    surface_order: tuple[str, ...],
    images: dict[str, dict[str, tuple[Path, float]]],
) -> str:
    columns = "l" + "c" * len(state_order)
    header = "Surface & " + " & ".join(
        STATE_LABELS.get(state, _latex_escape(state)) for state in state_order
    ) + " \\\\"
    rows: list[str] = []
    for surface in surface_order:
        cells = [
            (
                r"\shortstack{"
                rf"\includegraphics[width=1.20cm]{{{images[surface][state][0].as_posix()}}}"
                + r" \\ "
                + rf"$\Delta G_{{\mathrm{{ads}}}}={images[surface][state][1]:+.2f}$ eV"
                + "}"
                if state in images[surface]
                else r"--"
            )
            for state in state_order
        ]
        rows.append(
            _latex_escape(_surface_label(surface))
            + " & "
            + " & ".join(cells)
            + " "
            + r"\\"
        )
    return "\n".join(
        (
            "% Required packages: graphicx, booktabs, pdflscape",
            r"\begin{landscape}",
            r"\begin{table}",
            r"\centering \setlength{\tabcolsep}{2pt}",
            r"\scriptsize",
            rf"\caption{{Representative ASE-rendered adsorbate structures for {title}.}}",
            rf"\label{{tab:adsorbate-structures-{cohort_id.replace('_', '-')}}}",
            rf"\begin{{tabular}}{{{columns}}}",
            r"\toprule",
            header,
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            r"\end{landscape}",
            "",
        )
    )


def main() -> None:
    workspace = WORKSPACE.resolve()
    payload = json.loads(workspace.read_text(encoding="utf-8"))
    data = workspace.parent / str(payload["data_file"])
    snapshots = LazySnapshotFrames(data, tuple(payload["materialized_nodes"]))
    output = OUTPUT.resolve()
    output.mkdir(parents=True, exist_ok=True)
    accounting: dict[str, object] = {}
    facet_tables: dict[str, list[Path]] = {"100": [], "110": [], "211": []}

    for cohort_id, declaration in COHORTS.items():
        node_id = f"cohort_{cohort_id}_frozen_bump_order"
        frame = pd.DataFrame(snapshots[node_id]).copy()
        required = {FREE_ENERGY_COLUMN, REFERENCE_COLUMN}
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(
                f"{node_id} cannot be exported: missing authoritative column(s) "
                f"{missing}. Scientific values are never recomputed or substituted "
                "by exporters."
            )
        schemes = frame[REFERENCE_COLUMN].dropna().astype(str)
        unexpected = sorted(set(schemes).difference({EXPECTED_REFERENCE}))
        if schemes.empty or unexpected:
            raise ValueError(
                f"{node_id} cannot be exported: expected {REFERENCE_COLUMN!r} to be "
                f"{EXPECTED_REFERENCE!r}; found {sorted(set(schemes))!r}."
            )
        frame[FREE_ENERGY_COLUMN] = pd.to_numeric(
            frame[FREE_ENERGY_COLUMN], errors="coerce"
        )
        frame = frame.loc[frame[FREE_ENERGY_COLUMN].notna()].copy()
        state_order = _state_order(frame)
        surface_order = tuple(dict.fromkeys(frame["surface_label"].astype(str)))
        cohort_output = output / cohort_id
        images: dict[str, dict[str, tuple[Path, float]]] = {
            surface: {} for surface in surface_order
        }
        cohort_rows = cohort_images = missing_structures = failed = 0

        for surface in surface_order:
            selected = frame.loc[frame["surface_label"].astype(str).eq(surface)].copy()
            selected = selected.sort_values("bump_state_order", kind="mergesort")
            target = cohort_output / _safe(surface)
            result = export_node_structure_images(
                selected,
                target,
                rotation_x=0.0,
                rotation_y=0.0,
                rotation_z=0.0,
            )
            cohort_rows += result.row_count
            cohort_images += result.image_count
            missing_structures += result.missing_structure_count
            failed += result.failed_count
            for _, row in selected.iterrows():
                path = target / f"{_safe(row['Name'])}.png"
                free_energy = pd.to_numeric(row[FREE_ENERGY_COLUMN], errors="coerce")
                if path.is_file() and pd.notna(free_energy):
                    images[surface][str(row["reaction_state"])] = (
                        path,
                        float(free_energy),
                    )

        table = cohort_output / f"{cohort_id}_adsorbate_structures.tex"
        table.write_text(
            _latex_table(
                cohort_id=cohort_id,
                title=str(declaration["title"]),
                state_order=state_order,
                surface_order=surface_order,
                images=images,
            ),
            encoding="utf-8",
        )
        facet_tables[str(declaration["facet"])].append(table)
        accounting[cohort_id] = {
            "facet": declaration["facet"],
            "source_node": node_id,
            "surface_count": len(surface_order),
            "state_count": len(state_order),
            "source_rows": cohort_rows,
            "image_count": cohort_images,
            "missing_structure_count": missing_structures,
            "failed_count": failed,
            "missing_cells": {
                surface: [state for state in state_order if state not in images[surface]]
                for surface in surface_order
            },
            "latex_table": str(table.relative_to(output)),
        }

    facet_files: dict[str, str] = {}
    for facet, tables in facet_tables.items():
        facet_file = output / f"facet_{facet}_adsorbate_structures.tex"
        facet_file.write_text(
            "\n".join(
                rf"\input{{{table.resolve().as_posix()}}}" for table in tables
            )
            + "\n",
            encoding="utf-8",
        )
        facet_files[facet] = facet_file.name

    manifest = {
        "asset_group": "non111_adsorbate_structure_tables",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": "scripts/export_non111_adsorbate_structure_tables.py",
        "workspace": str(workspace),
        "workspace_sha256": hashlib.sha256(workspace.read_bytes()).hexdigest(),
        "data_file": str(data),
        "source_mode": "materialized HDF only; calculation Path values were not opened",
        "selection_rule": "plot cohort rows with finite authoritative referenced adsorption free energy, in frozen bump order",
        "value_column": FREE_ENERGY_COLUMN,
        "reference_metadata_column": REFERENCE_COLUMN,
        "expected_reference_scheme": EXPECTED_REFERENCE,
        "displayed_free_energy": "authoritative source column; no exporter recomputation or fallback",
        "rotation_degrees": {"x": 0.0, "y": 0.0, "z": 0.0},
        "facet_latex_files": facet_files,
        "accounting": accounting,
    }
    manifest_path = output / "non111_adsorbate_structure_tables.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "accounting": accounting}, indent=2))


if __name__ == "__main__":
    main()
