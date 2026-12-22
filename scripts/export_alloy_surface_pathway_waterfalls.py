"""Export one HCOO-to-H3CO waterfall per alloy surface and LaTeX tables."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from onepiece_studio.desktop_project import LazySnapshotFrames

WORKSPACE = Path("workspaces/adsorbate_reaction_free_energies.onepiece-v2.json")
OUTPUT = Path("workspaces/images/adsorbates/alloy_surface_waterfalls")
ENERGY_COLUMN = "adsorption_free_energy_per_adsorbate_eV"
METHANOL_PATHWAY = (
    ("HCOO*", r"HCOO$^*$"),
    ("H2COO*", r"H$_2$COO$^*$"),
    ("H2COOH*", r"H$_2$COOH$^*$"),
    ("H2CO* + H2O(g)", r"H$_2$CO$^*$"),
    ("CH3O* + H2O(g)", r"H$_3$CO$^*$"),
)
METHANE_PATHWAY = (
    ("HCOO*", r"HCOO$^*$"),
    ("HCO* + H2O(g)", r"HCO$^*$"),
    ("CO* + H2O(g)", r"CO$^*$"),
    ("C* + 2 H2O(g)", r"C$^*$"),
    ("CH* + 2 H2O(g)", r"CH$^*$"),
    ("CH2* + 2 H2O(g)", r"CH$_2^*$"),
    ("CH3* + 2 H2O(g)", r"CH$_3^*$"),
)
COHORTS = (
    "100_2x2_surface_50",
    "100_4x4_surface_50",
    "110_2x3_zn_100",
    "110_2x2_niga_50",
    "111_3x3_surface_33_a",
    "111_4x4_bulk_100_2",
    "111_3x3_cuga_33_configs",
    "211_3x3_surface_11",
    "211_3x3_zn_33",
    "211_4x3_ga_17",
)


def _safe(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._") or "surface"


def _latex_escape(value: object) -> str:
    return (
        str(value)
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("×", r"$\times$")
    )


def _facet(surface: str) -> str:
    match = re.search(r"-slabs-(100|110|111|211)-", surface)
    if match is None:
        raise ValueError(f"Cannot determine facet from surface reference: {surface}")
    return match.group(1)


def _surface_rows(
    snapshots: LazySnapshotFrames, pathway: tuple[tuple[str, str], ...]
) -> list[dict[str, object]]:
    surfaces: list[dict[str, object]] = []
    seen: set[str] = set()
    for cohort in COHORTS:
        frame = pd.DataFrame(snapshots[f"cohort_{cohort}"])
        frame = frame.loc[
            ~frame["surface_ref_name"].astype(str).str.contains("-clean-", regex=False)
        ].copy()
        for surface, rows in frame.groupby("surface_ref_name", sort=False):
            surface = str(surface)
            if surface in seen:
                continue
            seen.add(surface)
            energies: dict[str, float | None] = {}
            names: dict[str, str | None] = {}
            for state, _label in pathway:
                matches = rows.loc[rows["reaction_state"].astype(str).eq(state)].copy()
                matches[ENERGY_COLUMN] = pd.to_numeric(
                    matches[ENERGY_COLUMN], errors="coerce"
                )
                matches = matches.loc[matches[ENERGY_COLUMN].notna()].sort_values(
                    [ENERGY_COLUMN, "fmax", "Name"],
                    kind="mergesort",
                    na_position="last",
                )
                if matches.empty:
                    energies[state] = None
                    names[state] = None
                else:
                    energies[state] = float(matches.iloc[0][ENERGY_COLUMN])
                    names[state] = str(matches.iloc[0]["Name"])
            surfaces.append(
                {
                    "cohort": cohort,
                    "facet": _facet(surface),
                    "surface_ref_name": surface,
                    "surface_label": str(rows.iloc[0]["surface_label"]),
                    "energies": energies,
                    "calculation_names": names,
                }
            )
    return surfaces


def _render_waterfall(
    record: dict[str, object],
    output: Path,
    *,
    pathway: tuple[tuple[str, str], ...],
    x_axis_label: str,
) -> None:
    energies = dict(record["energies"])
    labels = [label for _state, label in pathway]
    values = [energies[state] for state, _label in pathway]
    figure, axis = plt.subplots(figsize=(8.2, 5.0), dpi=140)
    previous: float | None = None
    for index, value in enumerate(values):
        if value is None or not math.isfinite(float(value)):
            axis.bar(
                index,
                0.08,
                bottom=-0.04,
                width=0.66,
                facecolor="none",
                edgecolor="#94a3b8",
                hatch="///",
                linewidth=1.0,
            )
            axis.text(
                index,
                0.08,
                "missing",
                ha="center",
                va="bottom",
                color="#64748b",
                fontsize=8,
                rotation=90,
            )
            previous = None
            continue
        value = float(value)
        if previous is None:
            bottom = min(0.0, value)
            height = abs(value)
            color = "#475569"
        else:
            delta = value - previous
            bottom = min(previous, value)
            height = abs(delta)
            color = "#c2410c" if delta > 0 else "#2563eb"
            axis.hlines(previous, index - 1 + 0.33, index - 0.33, color="#64748b", lw=1)
        axis.bar(index, height, bottom=bottom, width=0.66, color=color, edgecolor="white")
        text_y = max(previous if previous is not None else 0.0, value) + 0.04
        axis.text(
            index,
            text_y,
            f"{value:+.2f} eV",
            ha="center",
            va="bottom",
            fontsize=8,
        )
        axis.hlines(value, index - 0.33, index + 0.33, color="#0f172a", lw=0.9)
        previous = value

    finite = [float(value) for value in values if value is not None]
    margin = max(0.25, (max(finite + [0.0]) - min(finite + [0.0])) * 0.18)
    axis.set_ylim(min(finite + [0.0]) - margin, max(finite + [0.0]) + margin)
    axis.set_xticks(range(len(labels)), labels)
    axis.set_ylabel("Adsorption free energy per adsorbate / eV")
    axis.set_xlabel(x_axis_label)
    axis.set_title(str(record["surface_label"]))
    axis.axhline(0.0, color="#0f172a", lw=0.8)
    axis.grid(axis="y", alpha=0.22)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(output.with_suffix(".png"), bbox_inches="tight")
    plt.close(figure)


def _facet_latex(
    facet: str,
    records: list[dict[str, object]],
    output: Path,
    *,
    sequence_slug: str,
    caption_path: str,
) -> str:
    chunks = [records[position : position + 6] for position in range(0, len(records), 6)]
    lines = ["% Required packages: graphicx, booktabs, rotating"]
    for page, chunk in enumerate(chunks, start=1):
        lines.extend(
            (
                r"\begin{sidewaystable}",
                r"\centering",
                rf"\caption{{{caption_path} for alloyed ({facet}) surfaces"
                + (rf" (part {page})" if len(chunks) > 1 else "")
                + ". Missing calculations are marked explicitly.}",
                rf"\label{{tab:alloy-{sequence_slug}-waterfalls-{facet}-{page}}}",
                r"\begin{tabular}{cc}",
                r"\toprule",
            )
        )
        for row_start in range(0, len(chunk), 2):
            pair = chunk[row_start : row_start + 2]
            cells = []
            for record in pair:
                png = Path(str(record["png"]))
                cells.append(
                    r"\shortstack{"
                    + _latex_escape(record["surface_label"])
                    + r" \\ \includegraphics[width=0.43\textheight]{"
                    + png.as_posix()
                    + "}}"
                )
            if len(cells) == 1:
                cells.append("")
            lines.append(" & ".join(cells) + " " + r"\\[0.8em]")
        lines.extend(
            (
                r"\bottomrule",
                r"\end{tabular}",
                r"\end{sidewaystable}",
                "",
            )
        )
    facet_file = output / (
        f"facet_{facet}_alloy_surface_waterfalls.tex"
        if sequence_slug == "methanol"
        else f"facet_{facet}_alloy_surface_{sequence_slug}_waterfalls.tex"
    )
    facet_file.write_text("\n".join(lines), encoding="utf-8")
    return facet_file.name


def _export_set(
    snapshots: LazySnapshotFrames,
    output: Path,
    *,
    pathway: tuple[tuple[str, str], ...],
    sequence_slug: str,
    x_axis_label: str,
    caption_path: str,
) -> tuple[list[dict[str, object]], dict[str, str], dict[str, list[dict[str, object]]]]:
    output.mkdir(parents=True, exist_ok=True)
    records = _surface_rows(snapshots, pathway)
    for record in records:
        stem = output / str(record["facet"]) / _safe(record["surface_ref_name"])
        _render_waterfall(
            record, stem, pathway=pathway, x_axis_label=x_axis_label
        )
        record["pdf"] = stem.with_suffix(".pdf").resolve()
        record["png"] = stem.with_suffix(".png").resolve()
        energies = dict(record["energies"])
        record["available_states"] = [state for state, _ in pathway if energies[state] is not None]
        record["missing_states"] = [state for state, _ in pathway if energies[state] is None]

    by_facet: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        by_facet[str(record["facet"])].append(record)
    facet_files = {
        facet: _facet_latex(
            facet,
            facet_records,
            output,
            sequence_slug=sequence_slug,
            caption_path=caption_path,
        )
        for facet, facet_records in sorted(by_facet.items())
    }
    return records, facet_files, by_facet


def main() -> None:
    workspace = WORKSPACE.resolve()
    payload = json.loads(workspace.read_text(encoding="utf-8"))
    data = workspace.parent / str(payload["data_file"])
    snapshots = LazySnapshotFrames(data, tuple(payload["materialized_nodes"]))
    output = OUTPUT.resolve()
    methanol_records, methanol_files, methanol_by_facet = _export_set(
        snapshots,
        output,
        pathway=METHANOL_PATHWAY,
        sequence_slug="methanol",
        x_axis_label="CO$_2$ hydrogenation pathway to methoxy",
        caption_path=r"CO$_2$-hydrogenation waterfalls from HCOO$^*$ to H$_3$CO$^*$",
    )
    methane_output = output / "methane"
    methane_records, methane_files, _methane_by_facet = _export_set(
        snapshots,
        methane_output,
        pathway=METHANE_PATHWAY,
        sequence_slug="methane",
        x_axis_label="CO$_2$ methanation pathway to CH$_3^*$",
        caption_path=(
            r"CO$_2$-methanation waterfalls from HCOO$^*$ through CH$_3^*$, "
            r"the final calculated surface intermediate before methane"
        ),
    )
    manifest = {
        "asset_group": "alloy_surface_pathway_waterfalls",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": "scripts/export_alloy_surface_pathway_waterfalls.py",
        "workspace": str(workspace),
        "workspace_sha256": hashlib.sha256(workspace.read_bytes()).hexdigest(),
        "data_file": str(data),
        "source_mode": "materialized HDF only; calculation Path values were not opened",
        "energy_column": ENERGY_COLUMN,
        "methanol_pathway": [state for state, _label in METHANOL_PATHWAY],
        "methane_pathway": [state for state, _label in METHANE_PATHWAY],
        "water_label_rule": "H2O reservoir terms remain in energies but are omitted from x-axis labels",
        "methane_endpoint_rule": "CH4 is not mixed into adsorption-energy waterfalls; CH3* is the last plotted surface intermediate",
        "missing_rule": "mark missing; restart next available state as an absolute level",
        "surface_count_per_set": len(methanol_records),
        "facet_counts": {facet: len(values) for facet, values in sorted(methanol_by_facet.items())},
        "methanol_facet_latex_files": methanol_files,
        "methane_facet_latex_files": methane_files,
        "methanol_surfaces": [
            {
                **{key: value for key, value in record.items() if key not in {"energies", "calculation_names"}},
                "energies": record["energies"],
                "calculation_names": record["calculation_names"],
                "pdf": str(record["pdf"]),
                "png": str(record["png"]),
            }
            for record in methanol_records
        ],
        "methane_surfaces": [
            {
                **{key: value for key, value in record.items() if key not in {"energies", "calculation_names"}},
                "energies": record["energies"],
                "calculation_names": record["calculation_names"],
                "pdf": str(record["pdf"]),
                "png": str(record["png"]),
            }
            for record in methane_records
        ],
    }
    manifest_path = output / "alloy_surface_pathway_waterfalls.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "surface_count_per_set": len(methanol_records),
                "facet_counts": manifest["facet_counts"],
                "methanol_facet_latex_files": methanol_files,
                "methane_facet_latex_files": methane_files,
                "manifest": str(manifest_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
