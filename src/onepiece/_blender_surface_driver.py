"""Internal standalone Blender/Batoms driver; use ``onepiece.surface_rendering``."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from ase.io import read
from bl_ext.user_default.batoms import Batoms
from bl_ext.user_default.batoms.base.object import BaseObject
from bl_ext.user_default.batoms.cell import Bcell
from bl_ext.user_default.batoms.utils.butils import object_mode


def arguments() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--camera-height", required=True, type=float)
    parser.add_argument("--ortho-width", required=True, type=float)
    parser.add_argument("--resolution", required=True, type=int)
    parser.add_argument("--image-aspect-ratio", required=True, type=float)
    parser.add_argument("--repeat-margin", required=True, type=float)
    parser.add_argument("--background", nargs=4, required=True, type=float)
    parser.add_argument("--material-metallic", type=float)
    parser.add_argument("--material-roughness", type=float)
    parser.add_argument(
        "--lighting-mode", choices=("area", "world", "studio_world"), default="area"
    )
    parser.add_argument("--world-strength", type=float, default=0.35)
    parser.add_argument("--no-blend", action="store_true")
    return parser.parse_args(argv)


def patch_batoms_positions() -> None:
    def set_positions_flat(self, positions):
        object_mode()
        values = np.asarray(positions, dtype=np.float64)
        if len(values) != len(self):
            raise ValueError(f"positions has wrong shape {len(values)} != {len(self)}")
        if len(self) == 0:
            return
        self.obj.data.vertices.foreach_set("co", values.reshape(-1))
        self.obj.data.update()
        bpy.context.view_layer.objects.active = self.obj
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.object.mode_set(mode="OBJECT")

    BaseObject.set_positions = set_positions_flat
    Batoms.set_positions = set_positions_flat
    Bcell.set_positions = set_positions_flat


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.materials, bpy.data.cameras, bpy.data.lights):
        for block in list(datablocks):
            if block.users == 0:
                datablocks.remove(block)


def repeats(atoms, width: float, margin: float) -> tuple[int, int, int]:
    lengths = np.linalg.norm(np.asarray(atoms.cell.array[:2, :2]), axis=1)
    if np.any(lengths <= 0):
        raise ValueError("Surface cell has a zero-length in-plane vector")
    values = [max(2, int(math.ceil(margin * width / length))) for length in lengths]
    return values[0], values[1], 1


def configure_studio_world(world, args: argparse.Namespace) -> None:
    """Create a soft procedural environment for metallic studio reflections."""
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputWorld")
    environment = nodes.new("ShaderNodeBackground")
    environment.inputs["Strength"].default_value = args.world_strength
    camera_background = nodes.new("ShaderNodeBackground")
    camera_background.inputs["Color"].default_value = tuple(args.background)
    camera_background.inputs["Strength"].default_value = 0.8
    coordinates = nodes.new("ShaderNodeTexCoord")
    gradient = nodes.new("ShaderNodeTexGradient")
    gradient.gradient_type = "LINEAR"
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements.remove(ramp.color_ramp.elements[1])
    dark = ramp.color_ramp.elements[0]
    dark.position = 0.18
    dark.color = (0.035, 0.045, 0.065, 1.0)
    middle = ramp.color_ramp.elements.new(0.48)
    middle.color = (0.34, 0.37, 0.42, 1.0)
    bright = ramp.color_ramp.elements.new(0.72)
    bright.color = (0.92, 0.95, 1.0, 1.0)
    far = ramp.color_ramp.elements.new(0.9)
    far.color = (0.12, 0.14, 0.18, 1.0)
    light_path = nodes.new("ShaderNodeLightPath")
    mix = nodes.new("ShaderNodeMixShader")
    links.new(coordinates.outputs["Normal"], gradient.inputs["Vector"])
    links.new(gradient.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], environment.inputs["Color"])
    links.new(environment.outputs["Background"], mix.inputs[1])
    links.new(camera_background.outputs["Background"], mix.inputs[2])
    links.new(light_path.outputs["Is Camera Ray"], mix.inputs[0])
    links.new(mix.outputs["Shader"], output.inputs["Surface"])


def add_camera_and_lights(model, args: argparse.Namespace) -> None:
    positions = np.asarray(model.positions, dtype=float)
    center = 0.5 * (positions[:, :2].min(axis=0) + positions[:, :2].max(axis=0))
    top_z = float(positions[:, 2].max())
    camera_data = bpy.data.cameras.new("Surface_Z_Camera")
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = args.ortho_width
    camera = bpy.data.objects.new("Surface_Z_Camera", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    camera.location = (float(center[0]), float(center[1]), top_z + args.camera_height)
    camera.rotation_euler = (0.0, 0.0, 0.0)
    bpy.context.scene.camera = camera
    world = bpy.context.scene.world
    world.use_nodes = True
    if args.lighting_mode == "studio_world":
        configure_studio_world(world, args)
        return
    world.node_tree.nodes["Background"].inputs["Color"].default_value = tuple(args.background)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = args.world_strength
    if args.lighting_mode == "world":
        return
    for name, energy, size, offset in (
        ("Top_Area", 1300, 12.0, (-3.0, -4.0, 15.0)),
        ("Fill_Area", 700, 10.0, (5.0, 4.0, 9.0)),
    ):
        data = bpy.data.lights.new(name, type="AREA")
        data.energy = energy
        data.shape = "DISK"
        data.size = size
        light = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(light)
        light.location = (center[0] + offset[0], center[1] + offset[1], top_z + offset[2])


def set_material_surface_properties(*, metallic: float | None, roughness: float | None) -> int:
    """Override Principled BSDF surface properties on all Batoms materials."""
    changed = 0
    for material in bpy.data.materials:
        if not material.use_nodes or material.node_tree is None:
            continue
        for node in material.node_tree.nodes:
            if node.type != "BSDF_PRINCIPLED":
                continue
            if metallic is not None:
                node.inputs["Metallic"].default_value = metallic
            if roughness is not None:
                node.inputs["Roughness"].default_value = roughness
            changed += 1
    return changed


def main() -> None:
    args = arguments()
    patch_batoms_positions()
    clear_scene()
    atoms = read(args.input)
    model = Batoms("surface_render", from_ase=atoms)
    repeat = repeats(atoms, args.ortho_width, args.repeat_margin)
    model.repeat(repeat)
    changed_materials = set_material_surface_properties(
        metallic=args.material_metallic,
        roughness=args.material_roughness,
    )
    cell = bpy.data.objects.get("surface_render_cell")
    if cell is not None:
        cell.hide_render = True
    add_camera_and_lights(model, args)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    if args.image_aspect_ratio >= 1.0:
        scene.render.resolution_x = round(args.resolution * args.image_aspect_ratio)
        scene.render.resolution_y = args.resolution
    else:
        scene.render.resolution_x = args.resolution
        scene.render.resolution_y = round(args.resolution / args.image_aspect_ratio)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.filepath = str(output)
    scene.render.film_transparent = False
    scene.view_settings.look = "AgX - Medium High Contrast"
    if not args.no_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(output.with_suffix(".blend")))
    bpy.ops.render.render(write_still=True)
    print("ONEPIECE_BLENDER_SURFACE_RENDER_OK")
    print(f"source_atoms={len(atoms)} repeated_atoms={len(model)} repeat={repeat}")
    print(
        f"camera_height_A={args.camera_height} ortho_width_A={args.ortho_width} "
        f"image_aspect_ratio={args.image_aspect_ratio}"
    )
    print(
        f"material_metallic={args.material_metallic} "
        f"material_roughness={args.material_roughness} changed_materials={changed_materials}"
    )
    print(f"lighting_mode={args.lighting_mode} world_strength={args.world_strength}")
    print(f"png={output}")


if __name__ == "__main__":
    main()
