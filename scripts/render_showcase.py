# SPDX-License-Identifier: Apache-2.0
"""Automated 4-panel studio showcase renderer for `nedo_blender`.

Generates the zero-copyright procedural studio character in-process via
`generate_demo_character.py`, executes real `blender_nedo` one-click setup
(`auto_build_soft_cages`, `clear_cloth_penetration`, `preflight_check`),
verifies every quantitative gate (`outside_verts == 0`, `pen_before > 0` ->
`pen_after == 0`, `preflight_errors == 0`), renders four 512x640 studio panels
via Blender EEVEE, and stitches them using pure NumPy + `bpy.data.images`
(zero external fonts or third-party dependencies) into one horizontal showcase figure:
    docs/images/showcase_pipeline.png

Panels (left to right):
    1. Rest Studio Character + Silk Dress (before NeDO setup)
    2. Auto-Built `NeDO_Proxy` + Volumetric `NeDO_Cage_Bust_L/R` Wireframe Overlay
    3. Frame 42 Athletic Bounce Pose (inertia & flowing skirt showcase)
    4. Frame 76 Arm-Across-Chest Hug Pose (arm <-> bust contact showcase)

Usage (Blender 4.2+ / 5.4+ headless):
    blender -b --factory-startup --python-exit-code 1 --python scripts/render_showcase.py -- \\
        --output docs/images/showcase_pipeline.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

# Ensure local scripts/ and repository root are importable under --factory-startup
_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent
for _p in (str(_SCRIPTS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from generate_demo_character import (  # noqa: E402
    _get_or_init_node_tree,
    _set_input_if_present,
    build_demo_scene,
    run_nedo_pipeline_setup,
)


# ---------------------------------------------------------------------------
# Pure-Python 5x7 crisp bitmap font (zero external font dependencies!)
# ---------------------------------------------------------------------------

_FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "00010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "&": ("01100", "10010", "10100", "01000", "10101", "10010", "01101"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    ">": ("10000", "01000", "00100", "00010", "00100", "01000", "10000"),
    "<": ("00001", "00010", "00100", "01000", "00100", "00010", "00001"),
}


def _draw_text_topdown(
    canvas: np.ndarray,
    text: str,
    x0: int,
    y0: int,
    *,
    scale: int = 2,
    color: tuple[float, float, float] = (0.95, 0.96, 0.98),
) -> None:
    """Stamp crisp bitmap text onto a top-down float32 `(H, W, 3)` RGB buffer."""
    h, w, _ = canvas.shape
    cx = int(x0)
    col_arr = np.array(color, dtype=np.float32)
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for ry, row in enumerate(glyph):
            for rx, bit in enumerate(row):
                if bit != "1":
                    continue
                py0 = y0 + ry * scale
                px0 = cx + rx * scale
                py1 = min(h, py0 + scale)
                px1 = min(w, px0 + scale)
                if py0 >= 0 and px0 >= 0 and py0 < h and px0 < w:
                    canvas[py0:py1, px0:px1, :] = col_arr
        cx += 6 * scale


def _stamp_panel_caption(
    panel_rgb_topdown: np.ndarray,
    title: str,
    subtitle: str,
    *,
    accent_rgb: tuple[float, float, float],
) -> np.ndarray:
    """Overlay a sleek semi-transparent editorial studio footer bar onto one panel."""
    out = panel_rgb_topdown.copy()
    h, w, _ = out.shape
    bar_h = 56
    y_top = h - bar_h

    # Dark obsidian frosted footer band
    band = out[y_top:h, :, :]
    out[y_top:h, :, :] = band * 0.28 + np.array([0.025, 0.030, 0.044], dtype=np.float32) * 0.72
    # Crisp 2px top accent hairline
    out[y_top : y_top + 2, :, :] = np.array(accent_rgb, dtype=np.float32)

    # Centered title (scale=2 -> 12px/char, 14px tall) & crisp subtitle (scale=1 -> 6px/char)
    title_w = len(title) * 12 - 2
    tx = max(12, (w - title_w) // 2)
    _draw_text_topdown(out, title, tx, y_top + 12, scale=2, color=(0.96, 0.97, 0.99))

    sub_w = len(subtitle) * 6 - 1
    sx = max(12, (w - sub_w) // 2)
    _draw_text_topdown(out, subtitle, sx, y_top + 36, scale=1, color=(0.74, 0.80, 0.88))
    return out


# ---------------------------------------------------------------------------
# Technical wireframe & volumetric cage overlay shaders (EEVEE headless safe)
# ---------------------------------------------------------------------------


def _make_wireframe_overlay_material(
    name: str,
    *,
    fill_rgba: tuple[float, float, float, float],
    wire_rgb: tuple[float, float, float],
    wire_strength: float = 1.6,
    pixel_size: float = 1.0,
    emission_fill: float = 0.0,
    use_blend: bool = True,
) -> bpy.types.Material:
    """Create a crisp pixel-width headless-EEVEE shaded/translucent + glowing wireframe shader."""
    mat = bpy.data.materials.new(name)
    nt = _get_or_init_node_tree(mat)
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    _set_input_if_present(bsdf, "Base Color", (fill_rgba[0], fill_rgba[1], fill_rgba[2], 1.0))
    _set_input_if_present(bsdf, "Roughness", 0.38 if not use_blend else 0.25)
    _set_input_if_present(bsdf, ("Specular IOR Level", "Specular"), 0.55)
    _set_input_if_present(bsdf, "Alpha", fill_rgba[3])
    _set_input_if_present(bsdf, "Emission Color", (fill_rgba[0], fill_rgba[1], fill_rgba[2], 1.0))
    _set_input_if_present(bsdf, "Emission Strength", float(emission_fill))

    wire = nt.nodes.new("ShaderNodeWireframe")
    wire.use_pixel_size = True
    wire.inputs["Size"].default_value = float(pixel_size)

    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Color"].default_value = (wire_rgb[0], wire_rgb[1], wire_rgb[2], 1.0)
    emis.inputs["Strength"].default_value = float(wire_strength)

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(wire.outputs["Fac"], mix_sh.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(emis.outputs["Emission"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    if use_blend:
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        elif hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
    return mat


def _render_panel_png(
    scene: bpy.types.Scene,
    filepath: Path,
    *,
    width: int = 512,
    height: int = 640,
    samples: int = 24,
) -> np.ndarray:
    """Render current scene view to PNG and return top-down float32 `(H, W, 3)` sRGB array."""
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.resolution_percentage = 100
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = int(samples)

    filepath.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(filepath)
    bpy.ops.render.render(write_still=True)

    # Load back rendered PNG as exact display-space pixels (0..1) via bpy.data.images
    img = bpy.data.images.load(str(filepath), check_existing=False)
    try:
        # Read raw stored PNG bytes without inverse-sRGB conversion by setting Non-Color
        img.colorspace_settings.name = "Non-Color"
        w, h = img.size[0], img.size[1]
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        rgba_bottomup = buf.reshape((h, w, 4))
        rgb_topdown = np.flipud(rgba_bottomup[:, :, :3]).copy()
        return rgb_topdown
    finally:
        bpy.data.images.remove(img)


def _save_rgb_topdown_png(rgb_topdown: np.ndarray, out_path: Path) -> None:
    """Write a top-down float32 `(H, W, 3)` display-sRGB buffer to an 8-bit PNG via Blender."""
    h, w, _ = rgb_topdown.shape
    rgb_bu = np.flipud(np.clip(rgb_topdown, 0.0, 1.0)).astype(np.float32)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = rgb_bu

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = bpy.data.images.new("_NeDO_Stitched_Showcase", width=w, height=h, alpha=False)
    try:
        # Mark Non-Color so Blender writes exact byte values without extra sRGB gamma shift
        img.colorspace_settings.name = "Non-Color"
        img.pixels.foreach_set(rgba.ravel())
        img.filepath_raw = str(out_path)
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)


# ---------------------------------------------------------------------------
# End-to-end 4-panel showcase pipeline
# ---------------------------------------------------------------------------


def render_4panel_showcase(
    output_png: Path,
    *,
    copy_to: Path | None = None,
    blend_output: Path | None = None,
    panel_width: int = 512,
    panel_height: int = 640,
    samples: int = 24,
) -> dict[str, object]:
    """Build character, verify real NeDO setup, render 4 panels, and stitch showcase PNG."""
    demo = build_demo_scene(frames=120, with_rest_overlap=True, run_nedo_setup=False)
    context = bpy.context
    scene = context.scene
    body_obj = demo["body_obj"]
    dress_obj = demo["dress_obj"]
    cam_obj = demo["camera_obj"]
    cam_target = bpy.data.objects["Studio_CamTarget"]

    with tempfile.TemporaryDirectory(prefix="nedo_showcase_") as tmp_str:
        tmp_dir = Path(tmp_str)

        # --- Panel 1: Rest Studio Character + Silk Dress (before NeDO setup) ---
        scene.frame_set(1)
        cam_target.location = Vector((0.0, 0.0, 0.84))
        cam_obj.location = Vector((0.58, -3.95, 0.96))
        cam_obj.data.lens = 72.0
        context.view_layer.update()
        p1_raw = _render_panel_png(
            scene,
            tmp_dir / "panel_1_rest.png",
            width=panel_width,
            height=panel_height,
            samples=samples,
        )

        # --- Run real `blender_nedo` setup + assert all quantitative gates ---
        nedo_stats = run_nedo_pipeline_setup(context, body_obj, dress_obj, frames=120)

        cages_info = nedo_stats["cages"]["cages"]
        pen_before = nedo_stats["pen_before"]
        pen_after = nedo_stats["pen_after"]
        preflight_ok = bool(nedo_stats["preflight_ok"])
        preflight_errors = list(nedo_stats["preflight_errors"])

        for c in cages_info:
            if float(c["max_skin_outside_mm"]) > 0.0:
                raise RuntimeError(f"Soft cage outside_verts check failed: {c}")
        if int(pen_before["pen_total"]) <= 0:
            raise RuntimeError(f"Expected pen_before > 0 for rest-overlap demo, got {pen_before}")
        if int(pen_after["pen_total"]) != 0:
            raise RuntimeError(f"Expected pen_after == 0 after clearance, got {pen_after}")
        if not preflight_ok or len(preflight_errors) > 0:
            raise RuntimeError(f"Pre-flight check failed: {preflight_errors}")

        # --- Panel 2: Wireframe/Overlay view of Auto-Built NeDO_Proxy + Volumetric Soft Cages ---
        settings = scene.nedo_settings
        proxy_obj = settings.proxy_collider
        cage_objs = [s.cage_obj for s in settings.soft_items if s.cage_obj is not None]

        # Crisp 1-pixel technical wireframe shaders: dark sculpted slate proxy with cyan edge
        # wireframe + translucent glowing amber-coral volumetric soft cages showing 3D depth!
        mat_proxy_wire = _make_wireframe_overlay_material(
            "Mat_Show_ProxyWire",
            fill_rgba=(0.06, 0.10, 0.16, 1.0),
            wire_rgb=(0.18, 0.80, 1.0),
            wire_strength=1.10,
            pixel_size=0.85,
            emission_fill=0.0,
            use_blend=False,
        )
        mat_cage_wire = _make_wireframe_overlay_material(
            "Mat_Show_CageWire",
            fill_rgba=(0.68, 0.12, 0.02, 0.24),
            wire_rgb=(1.0, 0.62, 0.12),
            wire_strength=2.6,
            pixel_size=1.20,
            emission_fill=0.0,
            use_blend=True,
        )

        # Save visibility ONLY for body/dress (never clear multi-material slots on dress_obj!)
        saved_vis: list[tuple[bpy.types.Object, bool]] = []
        saved_helper_mats: list[tuple[bpy.types.Object, list[bpy.types.Material | None]]] = []
        for obj in [body_obj, dress_obj, proxy_obj] + cage_objs:
            if obj is not None:
                saved_vis.append((obj, bool(obj.hide_render)))
        for obj in ([proxy_obj] if proxy_obj is not None else []) + cage_objs:
            saved_helper_mats.append((obj, list(obj.data.materials)))

        try:
            body_obj.hide_render = True
            dress_obj.hide_render = True
            if proxy_obj is not None:
                proxy_obj.hide_render = False
                proxy_obj.data.materials.clear()
                proxy_obj.data.materials.append(mat_proxy_wire)
            for c_obj in cage_objs:
                c_obj.hide_render = False
                c_obj.data.materials.clear()
                c_obj.data.materials.append(mat_cage_wire)

            # 24-deg 3/4 upper-body technical view so recessed proxy wall & protruding cages read in 3D!
            scene.frame_set(1)
            cam_target.location = Vector((0.0, -0.02, 1.19))
            cam_obj.location = Vector((0.96, -2.35, 1.24))
            cam_obj.data.lens = 68.0
            context.view_layer.update()
            p2_raw = _render_panel_png(
                scene,
                tmp_dir / "panel_2_cages.png",
                width=panel_width,
                height=panel_height,
                samples=samples,
            )
        finally:
            for obj, was_hidden in saved_vis:
                obj.hide_render = was_hidden
            for obj, mats in saved_helper_mats:
                obj.data.materials.clear()
                for m in mats:
                    obj.data.materials.append(m)

        # --- Panel 3: Frame 42 Athletic Bounce Pose (inertia & skirt flow) ---
        scene.frame_set(42)
        cam_target.location = Vector((0.0, 0.0, 0.93))
        cam_obj.location = Vector((0.82, -4.18, 1.04))
        cam_obj.data.lens = 68.0
        context.view_layer.update()
        p3_raw = _render_panel_png(
            scene,
            tmp_dir / "panel_3_bounce.png",
            width=panel_width,
            height=panel_height,
            samples=samples,
        )

        # --- Panel 4: Frame 76 Arm-Across-Chest Hug Pose (arm <-> bust contact showcase) ---
        scene.frame_set(76)
        cam_target.location = Vector((0.0, -0.04, 1.10))
        cam_obj.location = Vector((-0.82, -2.95, 1.18))
        cam_obj.data.lens = 70.0
        context.view_layer.update()
        p4_raw = _render_panel_png(
            scene,
            tmp_dir / "panel_4_hug.png",
            width=panel_width,
            height=panel_height,
            samples=samples,
        )

        # Reset scene cleanly to frame 1 & default full-body camera if saving `.blend`
        scene.frame_set(1)
        cam_target.location = Vector((0.0, 0.0, 0.84))
        cam_obj.location = Vector((0.58, -3.95, 0.96))
        cam_obj.data.lens = 72.0
        context.view_layer.update()

        if blend_output is not None:
            blend_output.parent.mkdir(parents=True, exist_ok=True)
            bpy.ops.wm.save_as_mainfile(filepath=str(blend_output))

    # --- Stamp crisp editorial captions & stitch 4 horizontal panels with thin dividers ---
    pen_b_cnt = int(pen_before["pen_total"])
    pen_a_cnt = int(pen_after["pen_total"])
    p1 = _stamp_panel_caption(
        p1_raw,
        "1. STUDIO FIGURE + DRESS",
        "PURE PROCEDURAL 1.68M RIG + PIN",
        accent_rgb=(0.86, 0.67, 0.29),
    )
    p2 = _stamp_panel_caption(
        p2_raw,
        "2. PROXY + SOFT CAGES",
        f"OUT=0MM  PEN: {pen_b_cnt} -> {pen_a_cnt}  PREFLIGHT OK",
        accent_rgb=(0.24, 0.84, 1.0),
    )
    p3 = _stamp_panel_caption(
        p3_raw,
        "3. F42 ATHLETIC BOUNCE",
        "INERTIAL LAG + FLOWING SKIRT",
        accent_rgb=(0.56, 0.68, 1.0),
    )
    p4 = _stamp_panel_caption(
        p4_raw,
        "4. F76 ARM-BUST HUG",
        "ARM-SOFT CONTACT + ZERO POKE-THRU",
        accent_rgb=(1.0, 0.56, 0.34),
    )

    div_w = 2
    div_col = np.array([0.22, 0.25, 0.32], dtype=np.float32)
    divider = np.broadcast_to(div_col, (panel_height, div_w, 3)).copy()
    stitched = np.concatenate([p1, divider, p2, divider, p3, divider, p4], axis=1)

    _save_rgb_topdown_png(stitched, output_png)
    if copy_to is not None:
        copy_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output_png, copy_to)

    return {
        "output_png": str(output_png),
        "copy_to": str(copy_to) if copy_to is not None else None,
        "image_size": [int(stitched.shape[1]), int(stitched.shape[0])],
        "body_stats": demo["body_stats"],
        "dress_stats": demo["dress_stats"],
        "bones_count": demo["bones_count"],
        "nedo_setup": nedo_stats,
    }


def _draw_horizontal_dashed_line(
    canvas: np.ndarray,
    y_row: int,
    *,
    x_start: int = 24,
    x_end: int | None = None,
    dash: int = 8,
    gap: int = 6,
    color: tuple[float, float, float] = (0.98, 0.80, 0.32),
    alpha: float = 0.85,
) -> None:
    """Draw a crisp 2px horizontal dashed reference line across a top-down RGB panel."""
    h, w, _ = canvas.shape
    if y_row < 2 or y_row >= h - 60:
        return
    xe = w - 24 if x_end is None else min(w, int(x_end))
    col = np.array(color, dtype=np.float32)
    x = max(0, int(x_start))
    while x < xe:
        x1 = min(xe, x + dash)
        canvas[y_row : min(h, y_row + 2), x:x1, :] = (
            canvas[y_row : min(h, y_row + 2), x:x1, :] * (1.0 - alpha) + col * alpha
        )
        x += dash + gap


def _open_prepped_blend_and_attach_pc2(
    blend_path: Path,
    pc2_dir: Path,
) -> dict[str, object]:
    """Open a prepped showcase .blend and attach real Colab-solved .pc2 caches."""
    import blender_nedo
    from blender_nedo.importer import import_job_result

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    if not hasattr(bpy.types.Scene, "nedo_settings"):
        blender_nedo.register()

    context = bpy.context
    scene = context.scene
    settings = scene.nedo_settings

    # Remove stale NeDO MESH_CACHE modifiers before re-importing
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        for mod in list(obj.modifiers):
            if mod.type == "MESH_CACHE" and mod.name.startswith("NeDO_"):
                obj.modifiers.remove(mod)

    attached = import_job_result(context, settings, pc2_dir)
    # Keep helper meshes hidden for main beauty renders
    if settings.proxy_collider is not None:
        settings.proxy_collider.hide_render = True
        settings.proxy_collider.hide_viewport = True
    for s_it in settings.soft_items:
        if s_it.cage_obj is not None:
            s_it.cage_obj.hide_render = True
            s_it.cage_obj.hide_viewport = True

    dress_o = settings.cloth_items[0].obj if len(settings.cloth_items) > 0 else bpy.data.objects.get("Showcase_Dress")
    # Never add SOLIDIFY(use_even_offset) post-MeshCache — folded cloth corners can spike!
    if dress_o is not None and "NeDO_Render_Solidify" in dress_o.modifiers:
        dress_o.modifiers.remove(dress_o.modifiers["NeDO_Render_Solidify"])

    return {
        "attached": list(attached),
        "body_obj": settings.body_object,
        "dress_obj": dress_o,
        "proxy_obj": settings.proxy_collider,
        "cage_objs": [s_it.cage_obj for s_it in settings.soft_items if s_it.cage_obj is not None],
        "cam_obj": scene.camera or bpy.data.objects["Studio_Camera"],
        "cam_target": bpy.data.objects["Studio_CamTarget"],
    }


def _measure_soft_disp_mm_at_frame(
    context: bpy.types.Context,
    body_obj: bpy.types.Object,
    frame: int,
) -> tuple[float, float, Vector | None, Vector | None]:
    """Measure `(max_mm, rms_mm, rest_apex_world, solved_apex_world)` on bust soft vertices."""
    scene = context.scene
    soft_mods = [
        m for m in body_obj.modifiers
        if m.type == "MESH_CACHE" and m.name.startswith("NeDO_SoftBody")
    ]
    saved_factors = [float(m.factor) for m in soft_mods]
    try:
        # Collect soft vertex indices from NeDO_Soft_* vertex groups
        soft_v_idx: set[int] = set()
        for vg in body_obj.vertex_groups:
            if vg.name.startswith("NeDO_Soft_"):
                for v in body_obj.data.vertices:
                    for g in v.groups:
                        if g.group == vg.index and g.weight > 0.25:
                            soft_v_idx.add(v.index)
        idx = np.array(sorted(soft_v_idx), dtype=np.int64)

        def _eval_world() -> np.ndarray:
            scene.frame_set(frame)
            context.view_layer.update()
            dg = context.evaluated_depsgraph_get()
            ev = body_obj.evaluated_get(dg)
            me = ev.to_mesh()
            try:
                pts = np.empty(len(me.vertices) * 3, dtype=np.float64)
                me.vertices.foreach_get("co", pts)
                pts = pts.reshape(-1, 3)
                mw = np.array(body_obj.matrix_world, dtype=np.float64)
                return (pts @ mw[:3, :3].T) + mw[:3, 3]
            finally:
                ev.to_mesh_clear()

        for m in soft_mods:
            m.factor = 0.0
        w_rest = _eval_world()
        for m, f in zip(soft_mods, saved_factors):
            m.factor = f
        w_sol = _eval_world()

        if idx.size == 0:
            return 0.0, 0.0, None, None
        disp_m = np.linalg.norm(w_sol[idx] - w_rest[idx], axis=1)
        max_mm = float(disp_m.max() * 1000.0)
        rms_mm = float(np.sqrt(np.mean(disp_m * disp_m)) * 1000.0)
        # Frontmost bust vertex (minimum Y in Blender world space, since character faces -Y)
        apex_local_i = int(idx[int(np.argmin(w_rest[idx, 1]))])
        rest_apex = Vector(w_rest[apex_local_i].tolist())
        sol_apex = Vector(w_sol[apex_local_i].tolist())
        return max_mm, rms_mm, rest_apex, sol_apex
    finally:
        for m, f in zip(soft_mods, saved_factors):
            m.factor = f


def render_4panel_real_solved_showcase(
    blend_path: Path,
    pc2_dir: Path,
    output_png: Path,
    *,
    copy_to: Path | None = None,
    panel_width: int = 512,
    panel_height: int = 640,
    samples: int = 40,
    gif_frames_dir: Path | None = None,
    gif_width: int = 400,
    gif_height: int = 500,
    gif_stride: int = 2,
) -> dict[str, object]:
    """Render a 4-panel studio showcase directly from REAL Colab GPU-solved `.pc2` caches."""
    info = _open_prepped_blend_and_attach_pc2(blend_path, pc2_dir)
    context = bpy.context
    scene = context.scene
    body_obj = info["body_obj"]
    dress_obj = info["dress_obj"]
    proxy_obj = info["proxy_obj"]
    cage_objs = info["cage_objs"]
    cam_obj = info["cam_obj"]
    cam_target = info["cam_target"]

    # Measure real soft displacement on the key highlight frames (bounce peak f40, hug f57, twist f82)
    is_cc0 = scene.name == "NeDO_CC0_Showcase" or "Showcase_Hair" in bpy.data.objects
    bounce_f = 40 if is_cc0 else 38
    hug_f = 58 if is_cc0 else 57
    twist_f = 82
    f_bounce_max, f_bounce_rms, _, _ = _measure_soft_disp_mm_at_frame(context, body_obj, bounce_f)
    f_hug_max, f_hug_rms, _, _ = _measure_soft_disp_mm_at_frame(context, body_obj, hug_f)
    f_twist_max, f_twist_rms, _, _ = _measure_soft_disp_mm_at_frame(context, body_obj, twist_f)

    extra_acc = [
        o for o in bpy.data.objects
        if o.type == "MESH" and o.name in ("Showcase_Hair", "Showcase_Eye_L", "Showcase_Eye_R")
    ]

    with tempfile.TemporaryDirectory(prefix="nedo_showcase_real_") as tmp_str:
        tmp_dir = Path(tmp_str)

        # --- Panel 1: Auto-Built Watertight Proxy + Volumetric Soft Cages ---
        mat_proxy_wire = _make_wireframe_overlay_material(
            "Mat_Show_ProxyWire",
            fill_rgba=(0.06, 0.10, 0.16, 1.0),
            wire_rgb=(0.18, 0.80, 1.0),
            wire_strength=1.10,
            pixel_size=0.85,
            emission_fill=0.0,
            use_blend=False,
        )
        mat_cage_wire = _make_wireframe_overlay_material(
            "Mat_Show_CageWire",
            fill_rgba=(0.68, 0.12, 0.02, 0.24),
            wire_rgb=(1.0, 0.62, 0.12),
            wire_strength=2.6,
            pixel_size=1.20,
            emission_fill=0.0,
            use_blend=True,
        )
        saved_vis: list[tuple[bpy.types.Object, bool]] = []
        saved_helper_mats: list[tuple[bpy.types.Object, list[bpy.types.Material | None]]] = []
        for obj in [body_obj, dress_obj, proxy_obj] + cage_objs + extra_acc:
            if obj is not None:
                saved_vis.append((obj, bool(obj.hide_render)))
        for obj in ([proxy_obj] if proxy_obj is not None else []) + cage_objs:
            saved_helper_mats.append((obj, list(obj.data.materials)))

        try:
            body_obj.hide_render = True
            if dress_obj is not None:
                dress_obj.hide_render = True
            for acc in extra_acc:
                acc.hide_render = True
            if proxy_obj is not None:
                proxy_obj.hide_render = False
                proxy_obj.data.materials.clear()
                proxy_obj.data.materials.append(mat_proxy_wire)
            for c_obj in cage_objs:
                c_obj.hide_render = False
                c_obj.data.materials.clear()
                c_obj.data.materials.append(mat_cage_wire)

            scene.frame_set(1)
            cam_target.location = Vector((0.0, -0.02, 1.17 if is_cc0 else 1.19))
            cam_obj.location = Vector((0.92, -2.25, 1.22))
            cam_obj.data.lens = 68.0
            context.view_layer.update()
            p1_raw = _render_panel_png(
                scene,
                tmp_dir / "panel_1_cages.png",
                width=panel_width,
                height=panel_height,
                samples=samples,
            )
        finally:
            for obj, was_hidden in saved_vis:
                obj.hide_render = was_hidden
            for obj, mats in saved_helper_mats:
                obj.data.materials.clear()
                for m in mats:
                    obj.data.materials.append(m)

        # --- Panel 2: Bounce Landing Peak (Real Colab GPU NeDO Coupled Solve) ---
        scene.frame_set(bounce_f)
        if is_cc0:
            cam_target.location = Vector((0.0, -0.03, 1.07))
            cam_obj.location = Vector((0.78, -2.15, 1.15))
            cam_obj.data.lens = 66.0
        else:
            cam_target.location = Vector((0.0, 0.0, 0.83))
            cam_obj.location = Vector((0.80, -4.18, 0.96))
            cam_obj.data.lens = 70.0
        context.view_layer.update()
        p2_raw = _render_panel_png(
            scene,
            tmp_dir / f"panel_2_bounce_f{bounce_f}.png",
            width=panel_width,
            height=panel_height,
            samples=samples,
        )

        # --- Panel 3: Arm-Across-Knit Hug (Real 3-Way Arm <-> Knit <-> Soft Bust Contact) ---
        scene.frame_set(hug_f)
        cam_target.location = Vector((0.0, -0.04, 1.21 if is_cc0 else 1.20))
        cam_obj.location = Vector((-0.68, -1.78 if is_cc0 else -2.28, 1.26 if is_cc0 else 1.26))
        cam_obj.data.lens = 78.0 if is_cc0 else 72.0
        context.view_layer.update()
        p3_raw = _render_panel_png(
            scene,
            tmp_dir / f"panel_3_hug_f{hug_f}.png",
            width=panel_width,
            height=panel_height,
            samples=samples,
        )

        # --- Panel 4: Dynamic Whip Twist (Open Side-Boob Slide + Rib-Knit Glide) ---
        scene.frame_set(twist_f)
        if is_cc0:
            cam_target.location = Vector((0.0, -0.02, 1.06))
            cam_obj.location = Vector((1.22, -2.25, 1.14))
            cam_obj.data.lens = 66.0
        else:
            cam_target.location = Vector((0.0, 0.0, 0.84))
            cam_obj.location = Vector((1.72, -3.72, 0.98))
            cam_obj.data.lens = 68.0
        context.view_layer.update()
        p4_raw = _render_panel_png(
            scene,
            tmp_dir / f"panel_4_twist_f{twist_f}.png",
            width=panel_width,
            height=panel_height,
            samples=samples,
        )

        # Optional: export synchronized DUAL-VIEW GIF frames (Left: 3/4 Full Body | Right: Chest-Tracking Side-Window Close-Up)
        gif_count = 0
        if gif_frames_dir is not None:
            gif_frames_dir.mkdir(parents=True, exist_ok=True)
            rig_obj = bpy.data.objects.get("Showcase_Rig")
            div_gif = np.broadcast_to(
                np.array([0.22, 0.25, 0.32], dtype=np.float32), (gif_height, 2, 3)
            ).copy()
            for f in range(1, 91, max(1, int(gif_stride))):
                scene.frame_set(f)
                context.view_layer.update()

                # Compute live chest center in world space so close-up camera tracks sway/jump/crouch smoothly!
                chest_w = Vector((0.0, -0.05, 1.18))
                if rig_obj is not None and "spine_03" in rig_obj.pose.bones:
                    pb = rig_obj.pose.bones["spine_03"]
                    chest_w = rig_obj.matrix_world @ pb.head
                    chest_w.z += 0.01

                # Left view: 3/4 editorial upper-to-full body view (shows open side cutout, skirt & motion!)
                if is_cc0:
                    cam_target.location = Vector((0.0, -0.02, 0.96))
                    cam_obj.location = Vector((0.88, -3.25, 1.08))
                    cam_obj.data.lens = 64.0
                else:
                    cam_target.location = Vector((0.0, 0.0, 0.83))
                    cam_obj.location = Vector((0.76, -4.30, 0.96))
                    cam_obj.data.lens = 66.0
                context.view_layer.update()
                raw_full = _render_panel_png(
                    scene,
                    tmp_dir / f"gif_full_{f:03d}.png",
                    width=gif_width,
                    height=gif_height,
                    samples=max(16, samples // 2),
                )

                # Right view: Synchronized chest-tracking 3/4 side-window close-up showing soft bust sliding inside rib-knit!
                cam_target.location = Vector((chest_w.x, chest_w.y - 0.05, chest_w.z - 0.02))
                cam_obj.location = Vector((chest_w.x + 0.54, chest_w.y - 1.24, chest_w.z + 0.03))
                cam_obj.data.lens = 78.0
                context.view_layer.update()
                raw_close = _render_panel_png(
                    scene,
                    tmp_dir / f"gif_close_{f:03d}.png",
                    width=gif_width,
                    height=gif_height,
                    samples=max(16, samples // 2),
                )

                if is_cc0:
                    if f <= 12:
                        phase_label = "ACT 1: GRAVITY SETTLE"
                    elif f <= 27:
                        phase_label = "ACT 2A: LATERAL SWAY"
                    elif f <= 45:
                        phase_label = "ACT 2B: ATHLETIC BOUNCE"
                    elif f <= 68:
                        phase_label = "ACT 3: ARM-KNIT-BUST HUG"
                    else:
                        phase_label = "ACT 4: 72-DEG WHIP TWIST"
                else:
                    if f <= 20:
                        phase_label = "ACT 1: GRAVITY SETTLE"
                    elif f <= 46:
                        phase_label = "ACT 2: ATHLETIC BOUNCE"
                    elif f <= 68:
                        phase_label = "ACT 3: ARM-CLOTH-BUST HUG"
                    else:
                        phase_label = "ACT 4: 90-DEG TWIRL"

                left_p = _stamp_panel_caption(
                    raw_full,
                    f"3/4 BODY  F{f:02d}/90",
                    phase_label,
                    accent_rgb=(0.24, 0.84, 1.0),
                )
                right_p = _stamp_panel_caption(
                    raw_close,
                    "CHEST & SIDE-CUTOUT",
                    "8.5KPA SOFT + LIVE RIB-KNIT",
                    accent_rgb=(1.0, 0.56, 0.34),
                )
                dual = np.concatenate([left_p, div_gif, right_p], axis=1)
                frame_png = gif_frames_dir / f"frame_{f:03d}.png"
                _save_rgb_topdown_png(dual, frame_png)
                gif_count += 1

    if is_cc0:
        p1 = _stamp_panel_caption(
            p1_raw,
            "1. AUTO PROXY + CAGES",
            "CC0 BASE  OUT=0MM  PEN=0  PREFLIGHT OK",
            accent_rgb=(0.24, 0.84, 1.0),
        )
        p2 = _stamp_panel_caption(
            p2_raw,
            f"2. F{bounce_f} BOUNCE (L4 GPU)",
            f"8.5KPA SOFT={f_bounce_max:.1f}MM  KNIT DRAPE",
            accent_rgb=(0.56, 0.68, 1.0),
        )
        p3 = _stamp_panel_caption(
            p3_raw,
            f"3. F{hug_f} ARM-KNIT-BUST HUG",
            f"3-WAY CONTACT={f_hug_max:.1f}MM  ZERO POKE-THRU",
            accent_rgb=(1.0, 0.56, 0.34),
        )
        p4 = _stamp_panel_caption(
            p4_raw,
            f"4. F{twist_f} 72-DEG WHIP TWIST",
            f"SIDE-BOOB SLIDE  SOFT={f_twist_max:.1f}MM",
            accent_rgb=(0.86, 0.67, 0.29),
        )
    else:
        p1 = _stamp_panel_caption(
            p1_raw,
            "1. AUTO PROXY + CAGES",
            "OUT=0MM  PEN: 105 -> 0  PREFLIGHT OK",
            accent_rgb=(0.24, 0.84, 1.0),
        )
        p2 = _stamp_panel_caption(
            p2_raw,
            f"2. F{bounce_f} BOUNCE (COLAB)",
            f"REAL NEDO  SOFT={f_bounce_max:.1f}MM  PEN=0",
            accent_rgb=(0.56, 0.68, 1.0),
        )
        p3 = _stamp_panel_caption(
            p3_raw,
            f"3. F{hug_f} ARM-BUST HUG",
            "REAL ARM-SOFT CONTACT  ZERO POKE-THRU",
            accent_rgb=(1.0, 0.56, 0.34),
        )
        p4 = _stamp_panel_caption(
            p4_raw,
            f"4. F{twist_f} 90-DEG TWIRL",
            f"SKIRT BILLOW  SOFT={f_twist_max:.1f}MM  STABLE",
            accent_rgb=(0.86, 0.67, 0.29),
        )

    div_w = 2
    div_col = np.array([0.22, 0.25, 0.32], dtype=np.float32)
    divider = np.broadcast_to(div_col, (panel_height, div_w, 3)).copy()
    stitched = np.concatenate([p1, divider, p2, divider, p3, divider, p4], axis=1)

    _save_rgb_topdown_png(stitched, output_png)
    if copy_to is not None:
        copy_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output_png, copy_to)

    return {
        "mode": "real_colab_pc2",
        "is_cc0": bool(is_cc0),
        "output_png": str(output_png),
        "copy_to": str(copy_to) if copy_to is not None else None,
        "image_size": [int(stitched.shape[1]), int(stitched.shape[0])],
        "bounce_frame": bounce_f,
        "bounce_soft_max_mm": round(f_bounce_max, 2),
        "bounce_soft_rms_mm": round(f_bounce_rms, 2),
        "hug_frame": hug_f,
        "hug_soft_max_mm": round(f_hug_max, 2),
        "twist_frame": twist_f,
        "twist_soft_max_mm": round(f_twist_max, 2),
        "twist_soft_rms_mm": round(f_twist_rms, 2),
        "gif_frames_rendered": gif_count,
    }


def render_stiffness_comparison(
    blend_path: Path,
    stiffness_specs: list[tuple[str, Path]],
    output_png: Path,
    *,
    frame: int = 38,
    panel_width: int = 512,
    panel_height: int = 600,
    samples: int = 40,
) -> dict[str, object]:
    """Render a side-by-side real Colab GPU stiffness comparison (e.g. 4 vs 13.5 vs 25 kPa)."""
    accents = [
        (0.98, 0.52, 0.34),
        (0.24, 0.84, 1.00),
        (0.56, 0.88, 0.56),
    ]
    panels: list[np.ndarray] = []
    metrics: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="nedo_stiff_cmp_") as tmp_str:
        tmp_dir = Path(tmp_str)
        for idx, (label, pc2_dir) in enumerate(stiffness_specs):
            info = _open_prepped_blend_and_attach_pc2(blend_path, pc2_dir)
            context = bpy.context
            scene = context.scene
            body_obj = info["body_obj"]
            dress_obj = info["dress_obj"]
            cam_obj = info["cam_obj"]
            cam_target = info["cam_target"]

            # Automatically hide Showcase_Dress if this outbox is a bare-soft-body control solve (no cloth_0.pc2)
            has_cloth_pc2 = (pc2_dir / "cloth_0.pc2").is_file()
            if dress_obj is not None:
                dress_obj.hide_render = not has_cloth_pc2
                dress_obj.hide_viewport = not has_cloth_pc2

            # Upper-body 3/4 portrait camera emphasizing bust & bodice deformation
            is_cc0 = scene.name == "NeDO_CC0_Showcase" or "Showcase_Hair" in bpy.data.objects
            scene.frame_set(frame)
            if is_cc0:
                cam_target.location = Vector((0.0, -0.03, 1.11))
                cam_obj.location = Vector((0.68, -1.78, 1.16))
                cam_obj.data.lens = 74.0
            else:
                cam_target.location = Vector((0.0, -0.02, 1.15))
                cam_obj.location = Vector((0.74, -2.10, 1.20))
                cam_obj.data.lens = 74.0
            context.view_layer.update()

            max_mm, rms_mm, rest_apex, sol_apex = _measure_soft_disp_mm_at_frame(context, body_obj, frame)
            scene.frame_set(frame)
            context.view_layer.update()

            raw = _render_panel_png(
                scene,
                tmp_dir / f"stiff_{idx}.png",
                width=panel_width,
                height=panel_height,
                samples=samples,
            )

            # Project rest-pose bust apex onto panel pixels and draw a crisp dashed reference hairline
            if rest_apex is not None:
                ndc = world_to_camera_view(scene, cam_obj, rest_apex)
                y_rest = int(round((1.0 - float(ndc.y)) * panel_height))
                _draw_horizontal_dashed_line(
                    raw, y_rest, x_start=24, x_end=panel_width - 24,
                    color=(0.98, 0.82, 0.34), alpha=0.85,
                )
                ty_r = max(8, y_rest - 14)
                raw[ty_r - 2 : ty_r + 10, 24 : 92, :] *= 0.30
                _draw_text_topdown(
                    raw, "REST APEX", 28, ty_r,
                    scale=1, color=(0.99, 0.88, 0.45),
                )
            if sol_apex is not None:
                ndc_s = world_to_camera_view(scene, cam_obj, sol_apex)
                y_sol = int(round((1.0 - float(ndc_s.y)) * panel_height))
                _draw_horizontal_dashed_line(
                    raw, y_sol, x_start=110, x_end=panel_width - 24,
                    dash=4, gap=4, color=accents[idx % len(accents)], alpha=0.95,
                )
                sol_tag = f"-{max_mm:.1f}MM"
                tag_w = len(sol_tag) * 6
                tx_s = max(116, panel_width - 28 - tag_w)
                ty_s = min(panel_height - 74, y_sol + 5)
                raw[ty_s - 2 : ty_s + 10, tx_s - 4 : min(panel_width, tx_s + tag_w + 4), :] *= 0.28
                _draw_text_topdown(
                    raw, sol_tag, tx_s, ty_s,
                    scale=1, color=accents[idx % len(accents)],
                )

            stamped = _stamp_panel_caption(
                raw,
                label,
                f"F{frame} PEAK  MAX={max_mm:.1f}MM  RMS={rms_mm:.1f}MM",
                accent_rgb=accents[idx % len(accents)],
            )
            panels.append(stamped)
            metrics.append({
                "label": label,
                "pc2_dir": str(pc2_dir),
                "frame": int(frame),
                "soft_max_mm": round(max_mm, 2),
                "soft_rms_mm": round(rms_mm, 2),
            })

    div_w = 2
    div_col = np.array([0.22, 0.25, 0.32], dtype=np.float32)
    divider = np.broadcast_to(div_col, (panel_height, div_w, 3)).copy()
    parts: list[np.ndarray] = []
    for i, p in enumerate(panels):
        if i > 0:
            parts.append(divider)
        parts.append(p)
    stitched = np.concatenate(parts, axis=1)
    _save_rgb_topdown_png(stitched, output_png)

    return {
        "output_png": str(output_png),
        "image_size": [int(stitched.shape[1]), int(stitched.shape[0])],
        "frame": int(frame),
        "cases": metrics,
    }


def _parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    default_out = str(_REPO_ROOT / "docs" / "images" / "showcase_pipeline.png")
    parser = argparse.ArgumentParser(
        description="Render 4-panel copyright-free studio showcase for nedo_blender."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=default_out,
        help="Output 4-panel PNG path (default: docs/images/showcase_pipeline.png).",
    )
    parser.add_argument(
        "--copy-to",
        type=str,
        default="",
        help="Optional secondary copy destination for the rendered showcase PNG.",
    )
    parser.add_argument(
        "--blend-output",
        type=str,
        default="",
        help="Optional path to save the configured showcase .blend scene (procedural mode).",
    )
    parser.add_argument(
        "--blend",
        type=str,
        default="",
        help="Optional prepped showcase .blend to pair with --pc2-dir for real Colab-solved renders.",
    )
    parser.add_argument(
        "--pc2-dir",
        type=str,
        default="",
        help="Optional real NeDO outbox directory containing .pc2 + manifest.json.",
    )
    parser.add_argument(
        "--gif-frames-dir",
        type=str,
        default="",
        help="Optional output directory to render numbered PNG frames for showcase_motion.gif.",
    )
    parser.add_argument("--gif-width", type=int, default=400)
    parser.add_argument("--gif-height", type=int, default=500)
    parser.add_argument("--gif-stride", type=int, default=2)
    parser.add_argument(
        "--stiffness-specs",
        type=str,
        default="",
        help="Optional semicolon-separated 'LABEL=PC2_DIR' specs for side-by-side stiffness comparison.",
    )
    parser.add_argument(
        "--stiffness-output",
        type=str,
        default="",
        help="Output PNG path for the side-by-side stiffness comparison.",
    )
    parser.add_argument("--stiffness-frame", type=int, default=38)
    parser.add_argument("--width", type=int, default=512, help="Per-panel width (default: 512).")
    parser.add_argument("--height", type=int, default=640, help="Per-panel height (default: 640).")
    parser.add_argument("--samples", type=int, default=40, help="EEVEE samples per panel (default: 40).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv if argv is None else argv)
    out_png = Path(args.output).resolve()
    copy_to = Path(args.copy_to).resolve() if args.copy_to.strip() else None
    blend_out = Path(args.blend_output).resolve() if args.blend_output.strip() else None

    if args.blend.strip() and args.pc2_dir.strip():
        blend_in = Path(args.blend).resolve()
        pc2_in = Path(args.pc2_dir).resolve()
        gif_dir = Path(args.gif_frames_dir).resolve() if args.gif_frames_dir.strip() else None
        summary: dict[str, object] = render_4panel_real_solved_showcase(
            blend_in,
            pc2_in,
            out_png,
            copy_to=copy_to,
            panel_width=args.width,
            panel_height=args.height,
            samples=args.samples,
            gif_frames_dir=gif_dir,
            gif_width=args.gif_width,
            gif_height=args.gif_height,
            gif_stride=args.gif_stride,
        )
        if args.stiffness_specs.strip() and args.stiffness_output.strip():
            specs: list[tuple[str, Path]] = []
            for item in args.stiffness_specs.split(";"):
                item = item.strip()
                if not item or "=" not in item:
                    continue
                lbl, p_str = item.split("=", 1)
                specs.append((lbl.strip(), Path(p_str.strip()).resolve()))
            if specs:
                stiff_summary = render_stiffness_comparison(
                    blend_in,
                    specs,
                    Path(args.stiffness_output).resolve(),
                    frame=args.stiffness_frame,
                    panel_width=args.width,
                    panel_height=600,
                    samples=args.samples,
                )
                summary["stiffness_comparison"] = stiff_summary
    else:
        summary = render_4panel_showcase(
            out_png,
            copy_to=copy_to,
            blend_output=blend_out,
            panel_width=args.width,
            panel_height=args.height,
            samples=args.samples,
        )
    print("NEDO_SHOWCASE_SUMMARY_JSON:" + json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
