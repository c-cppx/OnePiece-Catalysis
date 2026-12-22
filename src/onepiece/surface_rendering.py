"""Blender-backed, dataframe-first surface structure rendering.

The package owns the rendering contract but does not own a Blender installation.
Callers pass the local Blender executable explicitly.  Structures are supplied
as materialized ASE :class:`~ase.Atoms` objects; calculation paths are provenance
only and are never reopened.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from ase import Atoms
from ase.io import write


@dataclass(frozen=True)
class BlenderSurfaceRenderConfig:
    """Fixed visual settings shared by every rendered surface.

    Orthographic projection makes ``camera_height_angstrom`` independent of
    image scale.  It is nevertheless fixed so lighting and saved ``.blend``
    scenes remain directly comparable.
    """

    camera_height_angstrom: float = 25.0
    orthographic_width_angstrom: float = 11.92
    resolution_px: int = 768
    image_aspect_ratio: float = 1.0
    repeat_margin: float = 2.0
    save_blend: bool = True
    background_rgba: tuple[float, float, float, float] = (0.035, 0.045, 0.065, 1.0)
    material_metallic: float | None = None
    material_roughness: float | None = None
    lighting_mode: str = "area"
    world_strength: float = 0.35

    def validate(self) -> None:
        if self.camera_height_angstrom <= 0:
            raise ValueError("camera_height_angstrom must be positive")
        if self.orthographic_width_angstrom <= 0:
            raise ValueError("orthographic_width_angstrom must be positive")
        if self.resolution_px <= 0:
            raise ValueError("resolution_px must be positive")
        if self.image_aspect_ratio <= 0:
            raise ValueError("image_aspect_ratio must be positive")
        if self.repeat_margin < 1.0:
            raise ValueError("repeat_margin must be at least 1.0")
        for name, value in (
            ("material_metallic", self.material_metallic),
            ("material_roughness", self.material_roughness),
        ):
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.lighting_mode not in {"area", "world", "studio_world"}:
            raise ValueError("lighting_mode must be 'area', 'world', or 'studio_world'")
        if self.world_strength < 0.0:
            raise ValueError("world_strength must be non-negative")


@dataclass(frozen=True)
class BlenderSurfaceRenderResult:
    """Paths and row accounting for one Blender render."""

    png_path: Path
    blend_path: Path | None
    structure_path: Path
    status: str
    source_atom_count: int
    configuration: BlenderSurfaceRenderConfig


def blender_surface_render_template(
    name: str = "default", *, facet: str | int | None = None
) -> BlenderSurfaceRenderConfig:
    """Return a named, facet-aware Blender surface-render configuration.

    ``surface_10x10`` doubles the default field of view for flat facets, which
    changes the established roughly five-by-five top view to roughly ten by
    ten surface atoms.  The stepped ``211`` view retains the default 11.92 Å
    short-axis field and uses a 3:5 portrait image aspect for roughly ten atoms
    along the vertical long axis and six along the horizontal short axis.
    """

    normalized = str(name).strip().lower().replace("-", "_")
    if normalized == "default":
        return BlenderSurfaceRenderConfig()
    if normalized != "surface_10x10":
        raise ValueError(f"Unknown Blender surface render template: {name}")
    facet_token = str(facet or "").strip().replace("(", "").replace(")", "")
    if facet_token in {"211", "211_hk"}:
        return BlenderSurfaceRenderConfig(
            orthographic_width_angstrom=11.92 * 5.0 / 3.0,
            image_aspect_ratio=3.0 / 5.0,
        )
    return BlenderSurfaceRenderConfig(orthographic_width_angstrom=23.84)


def _safe_filename(value: object, *, limit: int = 100) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip("-")
    return (cleaned or "surface")[:limit]


def _require_atoms(atoms: object) -> Atoms:
    if not isinstance(atoms, Atoms):
        raise TypeError(f"Expected an ase.Atoms object, got {type(atoms).__name__}")
    if len(atoms) == 0:
        raise ValueError("Cannot render an empty ase.Atoms object")
    if not atoms.cell.rank >= 2:
        raise ValueError("Surface rendering requires at least two periodic cell vectors")
    return atoms


def render_surface_with_blender(
    atoms: Atoms,
    output_png: str | Path,
    *,
    blender_executable: str | Path,
    config: BlenderSurfaceRenderConfig | None = None,
    overwrite: bool = False,
    working_directory: str | Path | None = None,
) -> BlenderSurfaceRenderResult:
    """Render one materialized surface structure with a caller-owned Blender.

    Parameters
    ----------
    atoms
        Materialized ASE structure.  No source path is opened.
    output_png
        Destination PNG.  A sibling ``.blend`` is written by default.
    blender_executable
        Local runtime path supplied by the application or user.  OnePiece does
        not define, discover, or bundle a Blender executable.
    """

    atoms = _require_atoms(atoms)
    selected = config or BlenderSurfaceRenderConfig()
    selected.validate()
    output = Path(output_png).expanduser().resolve()
    if output.suffix.lower() != ".png":
        raise ValueError(f"output_png must end in .png: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    structure_path = output.with_suffix(".extxyz")
    blend_path = output.with_suffix(".blend") if selected.save_blend else None
    if output.is_file() and not overwrite:
        return BlenderSurfaceRenderResult(
            png_path=output,
            blend_path=blend_path if blend_path and blend_path.is_file() else None,
            structure_path=structure_path,
            status="cached",
            source_atom_count=len(atoms),
            configuration=selected,
        )

    write(structure_path, atoms, format="extxyz")
    driver = Path(__file__).with_name("_blender_surface_driver.py")
    command = [
        str(Path(blender_executable).expanduser()),
        "--background",
        "--python",
        str(driver),
        "--",
        "--input",
        str(structure_path),
        "--output",
        str(output),
        "--camera-height",
        str(selected.camera_height_angstrom),
        "--ortho-width",
        str(selected.orthographic_width_angstrom),
        "--resolution",
        str(selected.resolution_px),
        "--image-aspect-ratio",
        str(selected.image_aspect_ratio),
        "--repeat-margin",
        str(selected.repeat_margin),
        "--background",
        *(str(value) for value in selected.background_rgba),
        "--lighting-mode",
        selected.lighting_mode,
        "--world-strength",
        str(selected.world_strength),
    ]
    if selected.material_metallic is not None:
        command.extend(("--material-metallic", str(selected.material_metallic)))
    if selected.material_roughness is not None:
        command.extend(("--material-roughness", str(selected.material_roughness)))
    if not selected.save_blend:
        command.append("--no-blend")
    subprocess.run(
        command,
        cwd=Path(working_directory).resolve() if working_directory else output.parent,
        check=True,
    )
    if not output.is_file():
        raise RuntimeError(f"Blender completed without writing the declared PNG: {output}")
    if selected.save_blend and (blend_path is None or not blend_path.is_file()):
        raise RuntimeError(f"Blender completed without writing the declared scene: {blend_path}")
    return BlenderSurfaceRenderResult(
        png_path=output,
        blend_path=blend_path,
        structure_path=structure_path,
        status="rendered",
        source_atom_count=len(atoms),
        configuration=selected,
    )


def render_surface_table_with_blender(
    frame: pd.DataFrame,
    output_dir: str | Path,
    *,
    blender_executable: str | Path,
    structure_column: str = "struc",
    name_column: str = "Name",
    path_column: str = "Path",
    metadata_columns: Sequence[str] = ("system", "phase_set", "phase_name", "phase_path"),
    config: BlenderSurfaceRenderConfig | None = None,
    overwrite: bool = False,
    manifest_name: str = "blender_surface_render_manifest.json",
) -> pd.DataFrame:
    """Render each unique materialized surface in a plot/table DataFrame.

    Duplicate source identities are rendered once.  The returned index retains
    one row per input row and records whether the structure was rendered,
    cached, duplicated, or missing.  Missing structures are reported rather
    than recovered from ``Path``.
    """

    required = {structure_column}
    if missing := sorted(required - set(frame.columns)):
        raise KeyError(f"Surface render table is missing columns: {missing}")
    selected = config or BlenderSurfaceRenderConfig()
    selected.validate()
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    seen: dict[str, BlenderSurfaceRenderResult] = {}
    records: list[dict[str, object]] = []
    for row_number, (_, row) in enumerate(frame.iterrows()):
        name = row.get(name_column, row.get("phase_name", f"surface-{row_number}"))
        provenance_path = row.get(path_column, row.get("phase_path", ""))
        identity = str(provenance_path).strip() or f"{name}:{row_number}"
        digest = hashlib.sha1(identity.encode("utf-8")).hexdigest()[:10]
        output = root / f"{_safe_filename(name)}_{digest}_top.png"
        atoms = row.get(structure_column)
        record: dict[str, object] = {
            "input_row": row_number,
            "calculation": name,
            "source_identity": identity,
            "structure_source": f"DataFrame::{structure_column}",
            "png_path": "",
            "blend_path": "",
            "status": "missing_structure",
        }
        for column in metadata_columns:
            if column in row.index:
                record[column] = row[column]
        if isinstance(atoms, Atoms):
            if identity in seen:
                result = seen[identity]
                record["status"] = "duplicate"
            else:
                result = render_surface_with_blender(
                    atoms,
                    output,
                    blender_executable=blender_executable,
                    config=selected,
                    overwrite=overwrite,
                )
                seen[identity] = result
                record["status"] = result.status
            record.update(
                {
                    "png_path": str(result.png_path),
                    "blend_path": str(result.blend_path or ""),
                    "source_atom_count": result.source_atom_count,
                }
            )
        records.append(record)

    index = pd.DataFrame(records)
    index_path = root / "blender_surface_render_index.csv"
    index.to_csv(index_path, index=False)
    status_counts = {str(key): int(value) for key, value in index["status"].value_counts().items()}
    manifest: dict[str, object] = {
        "schema_version": "onepiece.blender_surface_renders.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": "onepiece.surface_rendering.render_surface_table_with_blender",
        "evaluation_mode": "materialized-structures-only",
        "input_rows": int(len(frame)),
        "unique_render_identities": int(len(seen)),
        "status_counts": status_counts,
        "structure_column": structure_column,
        "path_column_policy": "provenance-only",
        "configuration": asdict(selected),
        "index_path": str(index_path),
    }
    (root / manifest_name).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    index.attrs["surface_render_manifest"] = manifest
    return index


__all__ = [
    "BlenderSurfaceRenderConfig",
    "BlenderSurfaceRenderResult",
    "blender_surface_render_template",
    "render_surface_table_with_blender",
    "render_surface_with_blender",
]
