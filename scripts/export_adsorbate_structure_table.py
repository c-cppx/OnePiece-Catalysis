"""Export representative alloy adsorbate PNGs and a LaTeX overview table."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from onepiece_studio.desktop_project import LazySnapshotFrames

from onepiece.node_export import export_node_structure_images

WORKSPACE = Path("workspaces/adsorbate_reaction_free_energies.onepiece-v2.json")
OUTPUT = Path("workspaces/images/adsorbates/structures")
FREE_ENERGY_COLUMN = "adsorption_free_energy_per_adsorbate_eV"
REFERENCE_COLUMN = "adsorption_free_energy_reference_scheme"
EXPECTED_REFERENCE = (
    "balanced pathway Gibbs energies at materialized temperature relative to CO2, H2, and H2O"
)
SURFACES = {
    "Cu": "Cu-slabs-111-clean-3x3x4",
    "CuZn": "Cu-slabs-111-Zn-surface-3x3x4-3-a",
    "CuGa": "Cu-slabs-111-Ga-surface-3x3x4-3-a",
    "Ni": "Ni-slabs-111-clean-3x3x4",
    "NiZn": "Ni-slabs-111-Zn-surface-3x3x4-3-a",
    "NiGa": "Ni-slabs-111-Ga-surface-3x3x4-3-a",
}
STATE_ORDER = (
    "HCOO*",
    "H2COO*",
    "H2CO* + H2O(g)",
    "HCO* + H2O(g)",
    "CO* + H2O(g)",
    "CH3O* + H2O(g)",
    "C* + 2 H2O(g)",
    "CH* + 2 H2O(g)",
    "CH2* + 2 H2O(g)",
    "CH3* + 2 H2O(g)",
    "COOH*",
    "H2COOH*",
    "HCOOH*",
)
STATE_LABELS = {
    "HCOO*": r"HCOO$^*$",
    "H2COO*": r"H$_2$COO$^*$",
    "H2CO* + H2O(g)": r"H$_2$CO$^*$",
    "HCO* + H2O(g)": r"HCO$^*$",
    "CO* + H2O(g)": r"CO$^*$",
    "CH3O* + H2O(g)": r"CH$_3$O$^*$",
    "C* + 2 H2O(g)": r"C$^*$",
    "CH* + 2 H2O(g)": r"CH$^*$",
    "CH2* + 2 H2O(g)": r"CH$_2^*$",
    "CH3* + 2 H2O(g)": r"CH$_3^*$",
    "COOH*": r"COOH$^*$",
    "H2COOH*": r"H$_2$COOH$^*$",
    "HCOOH*": r"HCOOH$^*$",
}


def _representatives(frame: pd.DataFrame, surface: str) -> pd.DataFrame:
    selected = frame.loc[
        frame["surface_ref_name"].astype(str).eq(surface)
        & frame["reaction_state"].isin(STATE_ORDER)
        & pd.to_numeric(frame[FREE_ENERGY_COLUMN], errors="coerce").notna()
    ].copy()
    selected[FREE_ENERGY_COLUMN] = pd.to_numeric(
        selected[FREE_ENERGY_COLUMN], errors="coerce"
    )
    selected["fmax"] = pd.to_numeric(selected["fmax"], errors="coerce")
    return (
        selected.sort_values(
            [FREE_ENERGY_COLUMN, "fmax", "Name"],
            na_position="last",
            kind="mergesort",
        )
        .groupby("reaction_state", dropna=False, sort=False)
        .head(1)
    )


def _latex_table(images: dict[str, dict[str, tuple[str, float]]]) -> str:
    columns = "l" + "c" * len(STATE_ORDER)
    header = "Surface & " + " & ".join(STATE_LABELS[state] for state in STATE_ORDER) + r" \\"
    rows = []
    for label in SURFACES:
        cells = []
        for state in STATE_ORDER:
            item = images[label].get(state)
            cells.append(
                r"\shortstack{"
                + rf"\includegraphics[width=1.20cm]{{{(OUTPUT.resolve() / item[0]).as_posix()}}}"
                + r" \\ "
                + rf"$\Delta G_{{\mathrm{{ads}}}}={item[1]:+.2f}$ eV"
                + "}"
                if item
                else r"--"
            )
        rows.append(label + " & " + " & ".join(cells) + r" \\")
    return "\n".join(
        (
            "% Required packages: graphicx, booktabs, pdflscape",
            r"\begin{landscape}",
            r"\begin{table}",
            r"\centering \setlength{\tabcolsep}{2pt}",
            r"\scriptsize",
            r"\caption{Representative adsorbate structures on pure and 33\% alloyed (111) surfaces.}",
            r"\label{tab:adsorbate-structures-alloys}",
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
    source_node = "minimum_adsorption_energy_with_labels"
    frame = pd.DataFrame(snapshots[source_node])
    required = {FREE_ENERGY_COLUMN, REFERENCE_COLUMN}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(
            "Adsorbate structure export cannot continue: the source node is missing "
            f"authoritative column(s) {missing}. Scientific values are never recomputed "
            "or substituted by exporters."
        )
    schemes = frame[REFERENCE_COLUMN].dropna().astype(str)
    unexpected = sorted(set(schemes).difference({EXPECTED_REFERENCE}))
    if schemes.empty or unexpected:
        raise ValueError(
            "Adsorbate structure export cannot continue: expected reference metadata "
            f"{EXPECTED_REFERENCE!r} in {REFERENCE_COLUMN!r}; found "
            f"{sorted(set(schemes))!r}."
        )
    output = OUTPUT.resolve()
    output.mkdir(parents=True, exist_ok=True)
    images: dict[str, dict[str, tuple[str, float]]] = {}
    accounting: dict[str, object] = {}
    for label, surface in SURFACES.items():
        selected = _representatives(frame, surface)
        target = output / label
        result = export_node_structure_images(
            selected, target, rotation_x=0.0, rotation_y=0.0, rotation_z=0.0
        )
        images[label] = {}
        for _, row in selected.iterrows():
            value = pd.to_numeric(row[FREE_ENERGY_COLUMN], errors="coerce")
            if pd.notna(value):
                images[label][str(row["reaction_state"])] = (
                    f"{label}/{row['Name']}.png",
                    float(value),
                )
        accounting[label] = {
            "surface_ref_name": surface,
            "selected_rows": len(selected),
            "image_count": result.image_count,
            "missing_states": [state for state in STATE_ORDER if state not in images[label]],
        }
    table = output / "adsorbate_structures_table.tex"
    table.write_text(_latex_table(images), encoding="utf-8")
    facet_table = output.parent / "structures_non111" / "facet_111_adsorbate_structures.tex"
    facet_table.parent.mkdir(parents=True, exist_ok=True)
    facet_table.write_text(
        rf"\input{{{table.resolve().as_posix()}}}" + "\n",
        encoding="utf-8",
    )
    manifest = {
        "asset_group": "adsorbate_structure_table",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": "scripts/export_adsorbate_structure_table.py",
        "workspace": str(workspace),
        "workspace_sha256": hashlib.sha256(workspace.read_bytes()).hexdigest(),
        "data_file": str(data),
        "source_node": source_node,
        "value_column": FREE_ENERGY_COLUMN,
        "reference_metadata_column": REFERENCE_COLUMN,
        "expected_reference_scheme": EXPECTED_REFERENCE,
        "selection_rule": "minimum referenced adsorption free energy per adsorbate; then fmax; then Name",
        "displayed_free_energy": "authoritative source column; no exporter recomputation or fallback",
        "rotation_degrees": {"x": 0.0, "y": 0.0, "z": 0.0},
        "state_order": list(STATE_ORDER),
        "accounting": accounting,
        "latex_table": table.name,
        "facet_latex_file": str(facet_table),
    }
    (output / "adsorbate_structures_table.manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({"table": str(table), "accounting": accounting}, indent=2))


if __name__ == "__main__":
    main()
