"""Reproduce selectivity tables and bond-oriented adsorption geometry panels."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")

from onepiece.adsorption.visualization import save_adsorption_views
from onepiece.vasp import adsorbate_atom_indices_from_structures

DEFAULT_SOURCE = Path("/Users/dk2994/.codex/visualizations/2026/08/09/019fe711-4f8c-7b70-a020-2514140b9656/selectivity_thermodynamic_indicators")
DEFAULT_HDF = Path("/Users/dk2994/Desktop/git/OnePieceApplications/local/phd_thesis_figures/data/crawl_results/chapter3_evaluation.hdf")
DEFAULT_OUTPUT = Path("artifacts/selectivity_thermodynamic_indicators_with_geometries")
SYSTEMS = ("Cu", "CuGa", "CuZn", "Ni", "NiGa", "NiZn")

# Order exactly matches selectivity_indicator_tables.tex.
TABLES = (
    ("methane", "methane_H2CO_to_CH2_paired_surfaces.csv", "H2CO", "CH2"),
    ("methanol", "methanol_HCOO_to_H2COO_paired_surfaces.csv", "HCOO", "H2COO"),
    ("oxygen", "oxygen_O_to_OH_paired_surfaces.csv", "O", "OH"),
    ("formyl", "formyl_HCOO_to_HCO_paired_surfaces.csv", "HCOO", "HCO"),
    ("formate_to_CO", "formate_to_CO_paired_surfaces.csv", "HCOO", "CO"),
    ("carboxyl_to_CO", "carboxyl_to_CO_paired_surfaces.csv", "COOH", "CO"),
    ("H2COO_to_H2CO", "H2COO_to_H2CO_paired_surfaces.csv", "H2COO", "H2CO"),
    ("HCOOH_to_HCO", "HCOOH_to_HCO_paired_surfaces.csv", "HCOOH", "HCO"),
    ("H2COOH_to_H2CO", "H2COOH_to_H2CO_paired_surfaces.csv", "H2COOH", "H2CO"),
    ("CH3O_to_CH3", "CH3O_to_CH3_paired_surfaces.csv", "CH3O", "CH3"),
    ("H2COH_to_CH3", "H2COH_to_CH3_paired_surfaces.csv", "H2COH", "CH3"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def slug(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def as_atoms(value: object):
    return value if value.__class__.__name__ == "Atoms" else None


def first_row(frame: pd.DataFrame | pd.Series) -> pd.Series:
    return frame.iloc[0] if isinstance(frame, pd.DataFrame) else frame


def render_endpoint(
    calculation: str,
    surface_reference: str,
    output: Path,
    by_name: pd.DataFrame,
) -> tuple[str | None, str]:
    if calculation not in by_name.index or surface_reference not in by_name.index:
        return None, "name_not_in_hdf"
    ads_row = first_row(by_name.loc[calculation])
    clean_row = first_row(by_name.loc[surface_reference])
    atoms = as_atoms(ads_row.get("struc")) or as_atoms(ads_row.get("CONTCAR"))
    clean = as_atoms(clean_row.get("struc")) or as_atoms(clean_row.get("CONTCAR"))
    if atoms is None or clean is None:
        return None, "structure_missing"
    indices = adsorbate_atom_indices_from_structures(atoms, clean)
    if not indices:
        return None, "adsorbate_mapping_failed"
    save_adsorption_views(atoms, indices, output)
    return output.as_posix(), "ok"


def geometry_table(rows: pd.DataFrame, stem: str, initial: str, final: str) -> str:
    facets = [facet for facet in ("100", "110", "111", "211", "211_hk") if rows["facet"].astype(str).eq(facet).any()]
    width = {3: 0.205, 4: 0.16, 5: 0.125}.get(len(facets), 0.125)
    lookup = {
        (str(row.system_model), str(row.facet), str(row.endpoint)): row.image_path
        for row in rows.itertuples()
        if pd.notna(row.image_path) and str(row.image_path).strip()
    }
    lines = [
        r"\begin{table}[!htbp]", r"\centering", rf"\caption*{{Optimized geometries used for {stem.replace('_', ' ')}.}}",
        r"\scriptsize", r"\setlength{\tabcolsep}{1.5pt}", r"\renewcommand{\arraystretch}{1.0}",
        rf"\begin{{tabular}}{{l{'c' * len(facets)}}}", r"\toprule",
        "Surface & " + " & ".join(facet.replace("_", r"\_") for facet in facets) + r" \\", r"\midrule",
    ]
    for system in SYSTEMS:
        cells = []
        for facet in facets:
            panels = []
            for endpoint in (initial, final):
                image = lookup.get((system, facet, endpoint))
                panel = rf"\includegraphics[width={width}\textwidth]{{{image}}}" if image else "--"
                panels.append(rf"{endpoint}: {panel}")
            cells.append(r"\shortstack{" + panels[0] + r" \\ " + panels[1] + "}")
        lines.append(system + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", r"\clearpage", ""]
    return "\n".join(lines)


def build(source_dir: Path, evaluation_hdf: Path, output_dir: Path) -> Path:
    original_fragment = source_dir / "selectivity_indicator_tables_without_geometries.tex"
    source_tex = original_fragment if original_fragment.is_file() else source_dir / "selectivity_indicator_tables.tex"
    source_manifest = source_dir / "manifest.json"
    for path in (source_tex, source_manifest, evaluation_hdf):
        if not path.is_file():
            raise FileNotFoundError(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    canonical_tex = source_tex.read_text(encoding="utf-8")
    (output_dir / "selectivity_indicator_tables.tex").write_text(canonical_tex, encoding="utf-8")

    evaluation = pd.read_hdf(evaluation_hdf, "df")
    by_name = evaluation.set_index(evaluation["Name"].astype(str), drop=False)
    table_blocks = re.findall(r"\\begin\{table\}.*?\\end\{table\}", canonical_tex, flags=re.DOTALL)
    if len(table_blocks) != len(TABLES):
        raise ValueError(f"Expected {len(TABLES)} source tables, found {len(table_blocks)}.")

    audit_frames: list[pd.DataFrame] = []
    document_sections: list[str] = []
    for block, (stem, filename, initial, final) in zip(table_blocks, TABLES, strict=True):
        pair_path = source_dir / filename
        pairs = pd.read_csv(pair_path)
        records = []
        for pair in pairs.itertuples():
            for role, endpoint in (("initial", initial), ("final", final)):
                calculation = str(getattr(pair, f"{role}_calculation"))
                surface_reference = str(getattr(pair, f"{role}_surface_ref_name"))
                destination = image_dir / f"{stem}_{slug(pair.system_model)}_{slug(pair.facet)}_{slug(endpoint)}.jpg"
                rendered, status = render_endpoint(calculation, surface_reference, destination, by_name)
                records.append({
                    "table": stem, "system_model": pair.system_model, "facet": str(pair.facet),
                    "endpoint": endpoint, "role": role, "calculation": calculation,
                    "surface_ref_name": surface_reference, "image_path": None if rendered is None else destination.relative_to(output_dir).as_posix(),
                    "render_status": status,
                })
        audit = pd.DataFrame(records)
        audit.to_csv(output_dir / f"{stem}_geometry_selection_audit.csv", index=False)
        audit_frames.append(audit)
        document_sections.extend((block, geometry_table(audit, stem, initial, final)))

    full_audit = pd.concat(audit_frames, ignore_index=True)
    full_audit.to_csv(output_dir / "geometry_selection_audit.csv", index=False)
    preamble = r"""\documentclass[a4paper]{article}
\usepackage[margin=4mm]{geometry}
\usepackage{graphicx,booktabs,caption}
\usepackage[table]{xcolor}
\pagestyle{empty}
\begin{document}
\definecolor{SelectGreen}{HTML}{22C55E}
\definecolor{SelectRed}{HTML}{DC2626}
\definecolor{MissingCell}{HTML}{E5E7EB}
"""
    output_tex = output_dir / "selectivity_indicator_tables_with_geometries.tex"
    output_tex.write_text(preamble + "\n".join(document_sections) + "\n\\end{document}\n", encoding="utf-8")

    input_manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
    manifest = {
        "generator": str(Path(__file__).resolve()), "canonical_table_source": str(source_tex),
        "canonical_table_sha256": sha256(source_tex), "source_manifest": str(source_manifest),
        "source_manifest_sha256": sha256(source_manifest), "authoritative_evaluation_hdf": str(evaluation_hdf),
        "paired_surface_inputs": {stem: {"path": str(source_dir / filename), "sha256": sha256(source_dir / filename)} for stem, filename, _, _ in TABLES},
        "table_count": len(TABLES), "geometry_rows": int(len(full_audit)),
        "rendered_images": int(full_audit["render_status"].eq("ok").sum()),
        "render_rules": {"wrap_before_repeat": True, "minimum_visible_in_plane_cell_A": 6.0, "repeat_short_axes": 2, "center_on_selected_adsorbate": True, "wrap_after_centering": True, "visible_atoms": "adsorbate atoms, directly bonded surface active sites, and their immediate covalent-radius neighbours only", "neighbour_scale": 1.25, "views": "three bond-oriented orthographic mplot3d cameras; one perpendicular labelled bond per view", "atom_depth_ordering": "Matplotlib mplot3d depth sorting", "atom_shading": "eight-layer upper-left radial highlight with dark rim", "bond_layer": "true 2D overlay artists painted after the projected 3D scene", "alpha": 1.0, "atom_edges": "all atoms use the same dark outline as adsorbate and active-site atoms", "image_format": "opaque JPEG quality 92 for robust pdfTeX embedding"},
        "selection_rules": input_manifest,
    }
    bundled_script = output_dir / "build_adsorption_geometry_tables.py"
    bundled_script.write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
    manifest["bundled_generator"] = str(bundled_script)
    manifest["bundled_generator_sha256"] = sha256(bundled_script)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    readme = f"""# Selectivity indicator tables with adsorption geometries

This directory is reproduced from the canonical `selectivity_indicator_tables.tex` and the paired-surface CSVs listed in `manifest.json`. No adsorption endpoint is reselected: every image uses the exact `initial_calculation` or `final_calculation` declared by its paired-surface row.

The renderer wraps the slab, doubles in-plane cell vectors shorter than 6 Å, centers the selected adsorbate in the repeated cell, and wraps again. It displays only the adsorbate atoms, directly bonded surface active sites, and the immediate covalent-radius neighbours of those atoms. Each of the three views is an orthographic Matplotlib 3D projection oriented perpendicular to a distinct bond where possible. Matplotlib depth-sorts fully opaque, radially shaded atom spheres with a common dark outline; fully opaque bond lines are then drawn on a front overlay plane, and only the selected bond length is labelled.

## Reproduce

From the OnePiece repository:

```bash
MPLCONFIGDIR=/private/tmp/onepiece_mpl_cache PYTHONPATH=src .venv/bin/python scripts/build_adsorption_geometry_tables.py
cd {output_dir.as_posix()}
latexmk -pdf -interaction=nonstopmode -halt-on-error selectivity_indicator_tables_with_geometries.tex
```

Override paths with `--source-dir`, `--evaluation-hdf`, or `--output-dir`. Input hashes and all exact calculation names are recorded in `manifest.json` and `geometry_selection_audit.csv`.

The exact generator used for this bundle is also copied here as `build_adsorption_geometry_tables.py`. From the repository root it can be run with `PYTHONPATH=src .venv/bin/python artifacts/selectivity_thermodynamic_indicators_with_geometries/build_adsorption_geometry_tables.py --output-dir artifacts/selectivity_thermodynamic_indicators_with_geometries`.
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")
    return output_tex


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--evaluation-hdf", type=Path, default=DEFAULT_HDF)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(build(args.source_dir.resolve(), args.evaluation_hdf.resolve(), args.output_dir.resolve()))


if __name__ == "__main__":
    main()
