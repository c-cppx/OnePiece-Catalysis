from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from ase.build import fcc111

from onepiece.surface_rendering import (
    BlenderSurfaceRenderConfig,
    blender_surface_render_template,
    render_surface_table_with_blender,
    render_surface_with_blender,
)


def test_surface_10x10_template_is_facet_aware() -> None:
    assert blender_surface_render_template("surface_10x10", facet="111").orthographic_width_angstrom == 23.84
    assert blender_surface_render_template("surface_10x10", facet="211").orthographic_width_angstrom == pytest.approx(11.92 * 5 / 3)
    assert blender_surface_render_template("surface-10x10", facet="211_hk").orthographic_width_angstrom == pytest.approx(11.92 * 5 / 3)
    assert blender_surface_render_template("surface_10x10", facet="111").image_aspect_ratio == 1.0
    assert blender_surface_render_template("surface_10x10", facet="211").image_aspect_ratio == pytest.approx(3 / 5)


def test_unknown_surface_render_template_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown Blender surface render template"):
        blender_surface_render_template("not-a-template")


def test_render_surface_requires_atoms(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="ase.Atoms"):
        render_surface_with_blender(object(), tmp_path / "bad.png", blender_executable="blender")


def test_render_surface_command_uses_explicit_runtime_and_fixed_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    atoms = fcc111("Cu", size=(2, 2, 3), vacuum=5.0)
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        output = Path(command[command.index("--output") + 1])
        output.write_bytes(b"png")
        output.with_suffix(".blend").write_bytes(b"blend")

    monkeypatch.setattr("onepiece.surface_rendering.subprocess.run", fake_run)
    result = render_surface_with_blender(
        atoms,
        tmp_path / "cu.png",
        blender_executable="/local/Blender",
    )
    assert calls[0][0] == "/local/Blender"
    assert calls[0][calls[0].index("--camera-height") + 1] == "25.0"
    assert calls[0][calls[0].index("--ortho-width") + 1] == "11.92"
    assert calls[0][calls[0].index("--image-aspect-ratio") + 1] == "1.0"
    assert result.status == "rendered"
    assert result.source_atom_count == 12


def test_render_surface_command_passes_material_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    atoms = fcc111("Cu", size=(2, 2, 3), vacuum=5.0)
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        output = Path(command[command.index("--output") + 1])
        output.write_bytes(b"png")
        output.with_suffix(".blend").write_bytes(b"blend")

    monkeypatch.setattr("onepiece.surface_rendering.subprocess.run", fake_run)
    render_surface_with_blender(
        atoms,
        tmp_path / "metal.png",
        blender_executable="/local/Blender",
        config=BlenderSurfaceRenderConfig(material_metallic=1.0, material_roughness=0.0),
    )
    command = calls[0]
    assert command[command.index("--material-metallic") + 1] == "1.0"
    assert command[command.index("--material-roughness") + 1] == "0.0"


def test_render_surface_command_passes_diffuse_world_lighting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    atoms = fcc111("Cu", size=(2, 2, 3), vacuum=5.0)
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        output = Path(command[command.index("--output") + 1])
        output.write_bytes(b"png")
        output.with_suffix(".blend").write_bytes(b"blend")

    monkeypatch.setattr("onepiece.surface_rendering.subprocess.run", fake_run)
    render_surface_with_blender(
        atoms,
        tmp_path / "diffuse.png",
        blender_executable="/local/Blender",
        config=BlenderSurfaceRenderConfig(lighting_mode="world", world_strength=0.8),
    )
    command = calls[0]
    assert command[command.index("--lighting-mode") + 1] == "world"
    assert command[command.index("--world-strength") + 1] == "0.8"


def test_studio_world_lighting_mode_is_valid() -> None:
    BlenderSurfaceRenderConfig(lighting_mode="studio_world").validate()


@pytest.mark.parametrize("field", ["material_metallic", "material_roughness"])
def test_render_surface_rejects_material_values_outside_unit_interval(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        BlenderSurfaceRenderConfig(**{field: 1.01}).validate()


def test_render_surface_table_deduplicates_and_reports_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    atoms = fcc111("Ni", size=(2, 2, 3), vacuum=5.0)
    calls = 0

    def fake_render(atoms, output_png, **kwargs):
        nonlocal calls
        calls += 1
        output = Path(output_png)
        output.write_bytes(b"png")
        blend = output.with_suffix(".blend")
        blend.write_bytes(b"blend")
        from onepiece.surface_rendering import BlenderSurfaceRenderResult

        return BlenderSurfaceRenderResult(
            output, blend, output.with_suffix(".extxyz"), "rendered", len(atoms), BlenderSurfaceRenderConfig()
        )

    monkeypatch.setattr("onepiece.surface_rendering.render_surface_with_blender", fake_render)
    frame = pd.DataFrame(
        {
            "Name": ["Ni-clean", "Ni-clean", "missing"],
            "Path": ["/provenance/Ni", "/provenance/Ni", "/provenance/missing"],
            "struc": [atoms, atoms.copy(), None],
            "system": ["NiGa", "NiZn", "NiGa"],
        }
    )
    index = render_surface_table_with_blender(
        frame, tmp_path / "images", blender_executable="blender"
    )
    assert calls == 1
    assert index["status"].tolist() == ["rendered", "duplicate", "missing_structure"]
    assert index.attrs["surface_render_manifest"]["input_rows"] == 3
    assert (tmp_path / "images/blender_surface_render_manifest.json").is_file()
