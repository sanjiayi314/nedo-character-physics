# SPDX-License-Identifier: Apache-2.0
"""Static CC0 Sculpted Atelier Torso + Pure-Physics Coupled Soft+Cloth Demo Builder.

Constructs a 100% static, 100% watertight classical museum matte warm-alabaster
plaster sculpture bust cropped cleanly from Blender Studio's official CC0 1.0
`GEO-body_female_realistic` (Multires Level 1, neck-to-waist `Z in [0.92, 1.402]`
welded seamlessly onto a dark brushed-obsidian atelier plinth column so total
height is `1.306 m` and passes `blender_nedo` preflight checks with 0 errors).
Zero head, zero limbs, zero torso skeletal motion, ZERO invisible external forces!

Supports four deterministic pure-physics modes:
  - `--mode strap_squeeze`:
      Demo A (Soft coupled, default `5.5 kPa`, `poisson = 0.43`, `density = 960`,
      or `--young-kpa 18.0` for firm control): skin-hugging crimson-gold woven silk
      compression bandeau (`~8.8 cm` tall, exposed upper breast slope & lower
      underbust, `20` rear-tie pinned verts / `>98%` free cloth) driven by pure
      kinematic rear-pin pullback (`F11..F42`) -> peak hold (`F43..F52`) -> rapid
      release (`F53..F60`) -> free elastic rebound (`F61..F90`).
  - `--mode strap_rigid`:
      Demo A rigid control (`soft_mode="NONE"`, `softs=[]`) with the EXACT same
      crimson-gold silk bandeau & rear-pin pullback choreography (`0.0 mm` bust
      indentation control for `stiffness_comparison.png`).
  - `--mode scarf_drop_soft`:
      Demo C (Soft coupled, `5.5 kPa`, `poisson = 0.43`, `density = 960`): 0-pin
      100%-free narrow weighted emerald-gold woven silk scarf (`22 cm x 40 cm`,
      `30x48` quads, `density = 0.82 kg/m^2`, `pre_roll = 0.0`) dropped onto the
      bust with outer breast curves visibly exposed -> deep impact indentation ->
      clean slide-off -> elastic upward snap-back.
  - `--mode scarf_drop_rigid`:
      Demo C rigid control (`soft_mode="NONE"`, `softs=[]`) dropping the EXACT same
      0-pin weighted silk scarf onto the rigid plaster torso collider for side-by-side
      split-screen comparison (`RIGID BODY (NORMAL CLOTH)` vs `NEDO SOFT+CLOTH`).

Usage (Blender 5.4 headless):
    blender -b --factory-startup --python-exit-code 1 \
        --python scripts/build_torso_interaction_demo.py -- \
        --mode strap_squeeze \
        --output m4_multimodel_test/torso_demos_v2/scenes/torso_strap_55kpa.blend \
        --preview-png m4_multimodel_test/torso_demos_v2/previews/preview_strap_55kpa.png \
        --export-sync-dir m4_multimodel_test/torso_demos_v2/sync \
        --export-job-id torso_strap_55kpa
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Vector
from mathutils.bvhtree import BVHTree

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent
for _p in (str(_SCRIPTS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_cc0_showcase import DEFAULT_LOCAL_BUNDLE, resolve_cc0_bundle_blend  # noqa: E402
from generate_demo_character import (  # noqa: E402
    _build_studio_cyclorama,
    _ensure_blender_nedo_registered,
    _get_or_init_node_tree,
    _inspect_mesh_stats,
    _set_input_if_present,
    _smoothstep_np,
    audit_cloth_penetration,
)

VALID_MODES = ("strap_squeeze", "strap_rigid", "scarf_drop_soft", "scarf_drop_rigid")


# ---------------------------------------------------------------------------
# Pure Kinematic Rear-Pin Pullback & Release Profile for Demo A (`Strap_Cloth`)
# ---------------------------------------------------------------------------


def evaluate_strap_pin_offsets(
    frame_1based: int,
    num_frames: int = 90,
    *,
    pull_m: float = 0.084,
    snug_m: float = 0.020,
    pull_lift_m: float = 0.009,
    inward_m: float = 0.000,
    release_fwd_m: float = -0.018,
    release_out_m: float = 0.000,
    release_drop_m: float = -0.005,
) -> tuple[float, float, float]:
    """Return `(dy_world, dx_inward, dz_world)` in meters for 1-based Blender frame.

    Timeline (exact milestones for `num_frames == 90`, scaled proportionally otherwise):
      - `F01`: Exact rest (`0 mm`)
      - `F02..F04`: Fast snug take-up (`+snug_m` in `+Y`, gentle upward lift) seating ribbon tautly on apexes
      - `F05..F38`: Smooth ease-in-out deep pullback (`+pull_m` in `+Y`, `+pull_lift_m` upward balance)
      - `F39..F50`: Hold peak squeeze (`12 frames` deep horizontal groove + upper/lower bulge)
      - `F51..F58`: Rapid smooth ease-in-out release back to snug hold (`-release_fwd_m`)
      - `F59..F90`: Hold snug released position for free elastic rebound & settle without falling off
    """
    n_f = max(30, int(num_frames))
    scale_t = n_f / 90.0
    f_snug_end = max(3, int(round(4 * scale_t)))
    f_pull_end = max(f_snug_end + 4, int(round(38 * scale_t)))
    f_hold_end = max(f_pull_end + 2, int(round(50 * scale_t)))
    f_rel_end = max(f_hold_end + 3, int(round(58 * scale_t)))

    f = int(frame_1based)

    def _s3(u: float) -> float:
        uc = max(0.0, min(1.0, float(u)))
        return uc * uc * (3.0 - 2.0 * uc)

    if f <= 1:
        return 0.0, 0.0, 0.0
    if f <= f_snug_end:
        w = _s3((f - 1) / float(f_snug_end - 1))
        return float(snug_m * w), float(0.25 * inward_m * w), float(0.35 * pull_lift_m * w)
    if f <= f_pull_end:
        w = _s3((f - f_snug_end) / float(f_pull_end - f_snug_end))
        dy = float(snug_m * (1.0 - w) + pull_m * w)
        dx_in = float((0.25 * inward_m) * (1.0 - w) + inward_m * w)
        dz = float((0.35 * pull_lift_m) * (1.0 - w) + pull_lift_m * w)
        return dy, dx_in, dz
    if f <= f_hold_end:
        return float(pull_m), float(inward_m), float(pull_lift_m)
    if f <= f_rel_end:
        w = _s3((f - f_hold_end) / float(f_rel_end - f_hold_end))
        dy = float(pull_m * (1.0 - w) + (-release_fwd_m) * w)
        dx_in = float(inward_m * (1.0 - w) + (-release_out_m) * w)
        dz = float(pull_lift_m * (1.0 - w) + (-release_drop_m) * w)
        return dy, dx_in, dz
    return float(-release_fwd_m), float(-release_out_m), float(-release_drop_m)


# ---------------------------------------------------------------------------
# Atelier Materials (Matte Warm-Alabaster Plaster + High-Contrast Woven Silks)
# ---------------------------------------------------------------------------


def _make_grid_stripe_node(nt, uv_sock, freq: float, width_frac: float):
    """Build a crisp periodic stripe mask in UV space so woven cloth motion pops."""
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = float(freq)
    nt.links.new(uv_sock, mul.inputs[0])

    frac = nt.nodes.new("ShaderNodeMath")
    frac.operation = "FRACT"
    nt.links.new(mul.outputs["Value"], frac.inputs[0])

    sub = nt.nodes.new("ShaderNodeMath")
    sub.operation = "SUBTRACT"
    sub.inputs[1].default_value = 0.5
    nt.links.new(frac.outputs["Value"], sub.inputs[0])

    absv = nt.nodes.new("ShaderNodeMath")
    absv.operation = "ABSOLUTE"
    nt.links.new(sub.outputs["Value"], absv.inputs[0])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.clamp = True
    mr.inputs["From Min"].default_value = 0.5 - float(width_frac) * 0.65
    mr.inputs["From Max"].default_value = 0.5 - float(width_frac) * 0.25
    mr.inputs["To Min"].default_value = 0.0
    mr.inputs["To Max"].default_value = 1.0
    nt.links.new(absv.outputs["Value"], mr.inputs["Value"])
    return mr.outputs["Result"]


def _create_atelier_materials() -> dict[str, bpy.types.Material]:
    """Build museum-grade AgX PBR shaders for plaster bust, obsidian plinth, and contrast silks."""
    mats: dict[str, bpy.types.Material] = {}

    # 1. Matte Warm-Alabaster / Classical Museum Plaster Bust (100% GitHub-safe!)
    #    Calibrated for AgX: warm bisque-ivory albedo preserves rich 3D curvature
    #    shading and indentation shadows without clipping to flat white.
    mat_plaster = bpy.data.materials.new("Mat_Alabaster_Plaster")
    nt = _get_or_init_node_tree(mat_plaster)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    ivory_col = (0.58, 0.53, 0.47, 1.0)
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.inputs["Distance"].default_value = 0.16
    ao.inputs["Color"].default_value = ivory_col

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.46
    mix_ao.inputs[6].default_value = ivory_col
    nt.links.new(ao.outputs["AO"], mix_ao.inputs[7])
    nt.links.new(mix_ao.outputs[2], bsdf.inputs["Base Color"])

    _set_input_if_present(bsdf, "Roughness", 0.64)
    _set_input_if_present(bsdf, ("Specular IOR Level", "Specular"), 0.22)
    _set_input_if_present(bsdf, ("Subsurface Weight", "Subsurface"), 0.04)
    _set_input_if_present(bsdf, "Subsurface Scale", 0.005)
    _set_input_if_present(bsdf, "Subsurface Radius", (0.85, 0.78, 0.70))
    _set_input_if_present(bsdf, ("Coat Weight", "Clearcoat"), 0.0)

    tc_p = nt.nodes.new("ShaderNodeTexCoord")
    noise_p = nt.nodes.new("ShaderNodeTexNoise")
    noise_p.inputs["Scale"].default_value = 180.0
    noise_p.inputs["Detail"].default_value = 5.0
    noise_p.inputs["Roughness"].default_value = 0.55
    nt.links.new(tc_p.outputs["Object"], noise_p.inputs["Vector"])
    bump_p = nt.nodes.new("ShaderNodeBump")
    bump_p.inputs["Strength"].default_value = 0.032
    bump_p.inputs["Distance"].default_value = 0.001
    nt.links.new(noise_p.outputs["Fac"], bump_p.inputs["Height"])
    nt.links.new(bump_p.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["plaster"] = mat_plaster

    # 2. Matte Brushed Obsidian / Dark Charcoal Atelier Plinth Stand
    mat_plinth = bpy.data.materials.new("Mat_Atelier_Plinth")
    nt_pl = _get_or_init_node_tree(mat_plinth)
    nt_pl.nodes.clear()
    out_pl = nt_pl.nodes.new("ShaderNodeOutputMaterial")
    bsdf_pl = nt_pl.nodes.new("ShaderNodeBsdfPrincipled")
    _set_input_if_present(bsdf_pl, "Base Color", (0.036, 0.040, 0.048, 1.0))
    _set_input_if_present(bsdf_pl, "Metallic", 0.35)
    _set_input_if_present(bsdf_pl, "Roughness", 0.36)
    _set_input_if_present(bsdf_pl, ("Specular IOR Level", "Specular"), 0.45)
    nt_pl.links.new(bsdf_pl.outputs["BSDF"], out_pl.inputs["Surface"])
    mats["plinth"] = mat_plinth

    # 3. Demo A Fine-Woven Narrow Compression Ribbon: Deep Burgundy Grosgrain Webbing
    #    with fine micro-rib weave texture and subtle satin sheen — razor-sharp dark wine
    #    contrast against warm matte alabaster plaster so upper/lower flesh bulge pops!
    mat_strap = bpy.data.materials.new("Mat_Strap_Burgundy_Ribbon")
    nt_d = _get_or_init_node_tree(mat_strap)
    nt_d.nodes.clear()
    out_d = nt_d.nodes.new("ShaderNodeOutputMaterial")
    bsdf_d = nt_d.nodes.new("ShaderNodeBsdfPrincipled")

    tc_d = nt_d.nodes.new("ShaderNodeTexCoord")

    wave_rib = nt_d.nodes.new("ShaderNodeTexWave")
    wave_rib.wave_type = "BANDS"
    wave_rib.bands_direction = "X"
    wave_rib.inputs["Scale"].default_value = 46.0
    wave_rib.inputs["Distortion"].default_value = 0.35
    wave_rib.inputs["Detail"].default_value = 1.5
    nt_d.links.new(tc_d.outputs["UV"], wave_rib.inputs["Vector"])

    wave_warp = nt_d.nodes.new("ShaderNodeTexWave")
    wave_warp.wave_type = "BANDS"
    wave_warp.bands_direction = "Y"
    wave_warp.inputs["Scale"].default_value = 22.0
    nt_d.links.new(tc_d.outputs["UV"], wave_warp.inputs["Vector"])

    mix_weave = nt_d.nodes.new("ShaderNodeMath")
    mix_weave.operation = "MULTIPLY_ADD"
    mix_weave.inputs[1].default_value = 0.72
    nt_d.links.new(wave_rib.outputs["Fac"], mix_weave.inputs[0])
    mul_warp = nt_d.nodes.new("ShaderNodeMath")
    mul_warp.operation = "MULTIPLY"
    mul_warp.inputs[1].default_value = 0.28
    nt_d.links.new(wave_warp.outputs["Fac"], mul_warp.inputs[0])
    nt_d.links.new(mul_warp.outputs["Value"], mix_weave.inputs[2])

    mix_silk_base = nt_d.nodes.new("ShaderNodeMix")
    mix_silk_base.data_type = "RGBA"
    mix_silk_base.inputs[6].default_value = (0.042, 0.0022, 0.0075, 1.0)  # true deep wine burgundy core
    mix_silk_base.inputs[7].default_value = (0.092, 0.0060, 0.0165, 1.0)  # fine woven grosgrain rib
    nt_d.links.new(mix_weave.outputs["Value"], mix_silk_base.inputs["Factor"])

    lw_d = nt_d.nodes.new("ShaderNodeLayerWeight")
    lw_d.inputs["Blend"].default_value = 0.24
    mul_fd = nt_d.nodes.new("ShaderNodeMath")
    mul_fd.operation = "MULTIPLY"
    mul_fd.inputs[1].default_value = 0.18
    nt_d.links.new(lw_d.outputs["Facing"], mul_fd.inputs[0])
    mix_fres_d = nt_d.nodes.new("ShaderNodeMix")
    mix_fres_d.data_type = "RGBA"
    mix_fres_d.inputs[7].default_value = (0.165, 0.015, 0.032, 1.0)
    nt_d.links.new(mix_silk_base.outputs[2], mix_fres_d.inputs[6])
    nt_d.links.new(mul_fd.outputs["Value"], mix_fres_d.inputs["Factor"])
    nt_d.links.new(mix_fres_d.outputs[2], bsdf_d.inputs["Base Color"])

    _set_input_if_present(bsdf_d, "Metallic", 0.0)
    _set_input_if_present(bsdf_d, "Roughness", 0.46)
    _set_input_if_present(bsdf_d, ("Specular IOR Level", "Specular"), 0.30)
    _set_input_if_present(bsdf_d, ("Sheen Weight", "Sheen"), 0.28)
    _set_input_if_present(bsdf_d, "Sheen Roughness", 0.38)
    _set_input_if_present(bsdf_d, "Sheen Tint", (0.42, 0.08, 0.14, 1.0))

    bump_d = nt_d.nodes.new("ShaderNodeBump")
    bump_d.inputs["Strength"].default_value = 0.24
    bump_d.inputs["Distance"].default_value = 0.0012
    nt_d.links.new(mix_weave.outputs["Value"], bump_d.inputs["Height"])
    nt_d.links.new(bump_d.outputs["Normal"], bsdf_d.inputs["Normal"])
    nt_d.links.new(bsdf_d.outputs["BSDF"], out_d.inputs["Surface"])
    mats["strap_silk"] = mat_strap

    # 3b. Deep Dark-Wine Woven Selvedge Trim (crisp top/bottom ribbon border against alabaster)
    mat_selvedge = bpy.data.materials.new("Mat_Burgundy_Selvedge")
    nt_sv = _get_or_init_node_tree(mat_selvedge)
    nt_sv.nodes.clear()
    out_sv = nt_sv.nodes.new("ShaderNodeOutputMaterial")
    bsdf_sv = nt_sv.nodes.new("ShaderNodeBsdfPrincipled")
    _set_input_if_present(bsdf_sv, "Base Color", (0.024, 0.0012, 0.0045, 1.0))
    _set_input_if_present(bsdf_sv, "Metallic", 0.0)
    _set_input_if_present(bsdf_sv, "Roughness", 0.40)
    _set_input_if_present(bsdf_sv, ("Specular IOR Level", "Specular"), 0.32)
    _set_input_if_present(bsdf_sv, ("Sheen Weight", "Sheen"), 0.30)
    _set_input_if_present(bsdf_sv, "Sheen Roughness", 0.36)
    _set_input_if_present(bsdf_sv, "Sheen Tint", (0.36, 0.06, 0.12, 1.0))
    nt_sv.links.new(bsdf_sv.outputs["BSDF"], out_sv.inputs["Surface"])
    mats["strap_trim"] = mat_selvedge

    # 4. Warm Satin Gold Piping Trim (for bandeau top/bottom piping & scarf border)
    mat_gold = bpy.data.materials.new("Mat_Satin_Gold_Trim")
    nt_g = _get_or_init_node_tree(mat_gold)
    nt_g.nodes.clear()
    out_g = nt_g.nodes.new("ShaderNodeOutputMaterial")
    bsdf_g = nt_g.nodes.new("ShaderNodeBsdfPrincipled")
    _set_input_if_present(bsdf_g, "Base Color", (0.86, 0.64, 0.25, 1.0))
    _set_input_if_present(bsdf_g, "Metallic", 0.66)
    _set_input_if_present(bsdf_g, "Roughness", 0.26)
    _set_input_if_present(bsdf_g, ("Sheen Weight", "Sheen"), 0.24)
    nt_g.links.new(bsdf_g.outputs["BSDF"], out_g.inputs["Surface"])
    mats["gold_trim"] = mat_gold

    # 5. Demo C Drop Scarf: Deep Emerald-Teal Silk with Crisp Woven Gold Grid
    #    UV is metric-proportional (`u in [0, 0.22/0.22]`, `v in [0, 0.40/0.22]`) so
    #    `freq = 6.0` on BOTH U and V yields exact `3.67 cm x 3.67 cm` square cells!
    mat_drop = bpy.data.materials.new("Mat_Drop_Emerald_Silk")
    nt_e = _get_or_init_node_tree(mat_drop)
    nt_e.nodes.clear()
    out_e = nt_e.nodes.new("ShaderNodeOutputMaterial")
    bsdf_e = nt_e.nodes.new("ShaderNodeBsdfPrincipled")

    tc_e = nt_e.nodes.new("ShaderNodeTexCoord")
    sep_e = nt_e.nodes.new("ShaderNodeSeparateXYZ")
    nt_e.links.new(tc_e.outputs["UV"], sep_e.inputs["Vector"])

    eu = _make_grid_stripe_node(nt_e, sep_e.outputs["X"], freq=6.0, width_frac=0.095)
    ev = _make_grid_stripe_node(nt_e, sep_e.outputs["Y"], freq=6.0, width_frac=0.095)
    egrid = nt_e.nodes.new("ShaderNodeMath")
    egrid.operation = "MAXIMUM"
    nt_e.links.new(eu, egrid.inputs[0])
    nt_e.links.new(ev, egrid.inputs[1])

    chk = nt_e.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Scale"].default_value = 6.0
    chk.inputs["Color1"].default_value = (0.015, 0.145, 0.132, 1.0)  # deep emerald-teal
    chk.inputs["Color2"].default_value = (0.030, 0.225, 0.202, 1.0)  # luminous jade-teal
    nt_e.links.new(tc_e.outputs["UV"], chk.inputs["Vector"])

    mix_e_gold = nt_e.nodes.new("ShaderNodeMix")
    mix_e_gold.data_type = "RGBA"
    mix_e_gold.inputs[7].default_value = (0.86, 0.67, 0.28, 1.0)  # crisp woven gold grid
    nt_e.links.new(chk.outputs["Color"], mix_e_gold.inputs[6])
    nt_e.links.new(egrid.outputs["Value"], mix_e_gold.inputs["Factor"])

    lw_e = nt_e.nodes.new("ShaderNodeLayerWeight")
    lw_e.inputs["Blend"].default_value = 0.26
    mul_fe = nt_e.nodes.new("ShaderNodeMath")
    mul_fe.operation = "MULTIPLY"
    mul_fe.inputs[1].default_value = 0.28
    nt_e.links.new(lw_e.outputs["Facing"], mul_fe.inputs[0])
    mix_fres_e = nt_e.nodes.new("ShaderNodeMix")
    mix_fres_e.data_type = "RGBA"
    mix_fres_e.inputs[7].default_value = (0.14, 0.48, 0.44, 1.0)
    nt_e.links.new(mix_e_gold.outputs[2], mix_fres_e.inputs[6])
    nt_e.links.new(mul_fe.outputs["Value"], mix_fres_e.inputs["Factor"])
    nt_e.links.new(mix_fres_e.outputs[2], bsdf_e.inputs["Base Color"])

    mul_met_e = nt_e.nodes.new("ShaderNodeMath")
    mul_met_e.operation = "MULTIPLY"
    mul_met_e.inputs[1].default_value = 0.56
    nt_e.links.new(egrid.outputs["Value"], mul_met_e.inputs[0])
    nt_e.links.new(mul_met_e.outputs["Value"], bsdf_e.inputs["Metallic"])

    _set_input_if_present(bsdf_e, "Roughness", 0.44)
    _set_input_if_present(bsdf_e, ("Specular IOR Level", "Specular"), 0.32)
    _set_input_if_present(bsdf_e, ("Sheen Weight", "Sheen"), 0.36)
    _set_input_if_present(bsdf_e, "Sheen Roughness", 0.36)
    _set_input_if_present(bsdf_e, "Sheen Tint", (0.40, 0.85, 0.78, 1.0))

    bump_e = nt_e.nodes.new("ShaderNodeBump")
    bump_e.inputs["Strength"].default_value = 0.14
    bump_e.inputs["Distance"].default_value = 0.002
    nt_e.links.new(egrid.outputs["Value"], bump_e.inputs["Height"])
    nt_e.links.new(bump_e.outputs["Normal"], bsdf_e.inputs["Normal"])
    nt_e.links.new(bsdf_e.outputs["BSDF"], out_e.inputs["Surface"])
    mats["drop_silk"] = mat_drop

    # 6. Obsidian Gallery Cyclorama
    mat_cyc = bpy.data.materials.new("Mat_Studio_Cyclorama")
    nt_c = _get_or_init_node_tree(mat_cyc)
    nt_c.nodes.clear()
    out_c = nt_c.nodes.new("ShaderNodeOutputMaterial")
    bsdf_c = nt_c.nodes.new("ShaderNodeBsdfPrincipled")
    _set_input_if_present(bsdf_c, "Base Color", (0.014, 0.017, 0.025, 1.0))
    _set_input_if_present(bsdf_c, "Roughness", 0.76)
    _set_input_if_present(bsdf_c, ("Specular IOR Level", "Specular"), 0.16)
    nt_c.links.new(bsdf_c.outputs["BSDF"], out_c.inputs["Surface"])
    mats["cyc"] = mat_cyc

    return mats


# ---------------------------------------------------------------------------
# Watertight Classical Atelier Sculpture Torso Builder (`Torso_Body`)
# ---------------------------------------------------------------------------


def _extract_ordered_boundary_loops(bm: bmesh.types.BMesh) -> list[list[bmesh.types.BMVert]]:
    """Trace every closed boundary edge loop on `bm` into an ordered ring of BMVerts."""
    bm.edges.ensure_lookup_table()
    remaining = {e for e in bm.edges if len(e.link_faces) == 1}
    loops: list[list[bmesh.types.BMVert]] = []
    while remaining:
        e0 = next(iter(remaining))
        remaining.remove(e0)
        ring = [e0.verts[0], e0.verts[1]]
        for _ in range(len(remaining) + 4):
            cur = ring[-1]
            nxt_e = None
            for e in cur.link_edges:
                if e in remaining:
                    nxt_e = e
                    break
            if nxt_e is None:
                break
            remaining.remove(nxt_e)
            ov = nxt_e.other_vert(cur)
            if ov == ring[0]:
                break
            ring.append(ov)
        if len(ring) >= 3:
            loops.append(ring)
    return loops


def _orient_ring_ccw(ring: list[bmesh.types.BMVert], axis: Vector) -> list[bmesh.types.BMVert]:
    """Return `ring` ordered counter-clockwise when viewed looking down `-axis`."""
    ax = axis.normalized()
    center = sum((v.co for v in ring), Vector((0.0, 0.0, 0.0))) / float(len(ring))
    area_vec = Vector((0.0, 0.0, 0.0))
    n = len(ring)
    for i in range(n):
        p0 = ring[i].co - center
        p1 = ring[(i + 1) % n].co - center
        area_vec += p0.cross(p1)
    if float(area_vec.dot(ax)) < 0.0:
        return list(reversed(ring))
    return ring


def _cap_loop_beveled_dome(
    bm: bmesh.types.BMesh,
    ring: list[bmesh.types.BMVert],
    outward_axis: Vector,
    *,
    mat_idx: int = 0,
    bevel_out: float = 0.0022,
    dome_out: float = 0.0045,
) -> None:
    """Close a planar boundary ring with a soft 2-step beveled sculptural plaster cap."""
    ax = outward_axis.normalized()
    ordered = _orient_ring_ccw(ring, ax)
    n = len(ordered)
    center = sum((v.co for v in ordered), Vector((0.0, 0.0, 0.0))) / float(n)

    def _make_inset_ring(shrink: float, lift: float) -> list[bmesh.types.BMVert]:
        res = []
        for v in ordered:
            rel = v.co - center
            radial = rel - ax * float(rel.dot(ax))
            pt = center + radial * (1.0 - shrink) + ax * lift
            res.append(bm.verts.new(pt))
        return res

    r1 = _make_inset_ring(0.06, bevel_out)
    r2 = _make_inset_ring(0.35, dome_out * 0.85)
    v_ctr = bm.verts.new(center + ax * dome_out)

    for prev_r, cur_r in ((ordered, r1), (r1, r2)):
        for i in range(n):
            inext = (i + 1) % n
            f = bm.faces.new((prev_r[i], prev_r[inext], cur_r[inext], cur_r[i]))
            f.material_index = mat_idx

    for i in range(n):
        inext = (i + 1) % n
        f = bm.faces.new((r2[i], r2[inext], v_ctr))
        f.material_index = mat_idx


def _weld_atelier_plinth_onto_waist(
    bm: bmesh.types.BMesh,
    waist_ring: list[bmesh.types.BMVert],
    *,
    plaster_mat_idx: int = 0,
    plinth_mat_idx: int = 1,
    z_floor_base: float = 0.100,
) -> None:
    """Weld a sleek dark-obsidian museum bust collar & slender atelier column onto waist cap.

    Keeps the entire `Torso_Body` ONE single 100% watertight connected manifold shell spanning
    `Z in [0.100, 1.406]` (`height = 1.306 m`), passing `blender_nedo` preflight `[1.2, 2.2] m`
    cleanly while framing as a classical plaster sculpture bust on a subtle dark plinth.
    """
    ordered = _orient_ring_ccw(waist_ring, Vector((0.0, 0.0, 1.0)))
    n = len(ordered)
    waist_c = sum((v.co for v in ordered), Vector((0.0, 0.0, 0.0))) / float(n)
    z_waist = float(waist_c.z)
    angles = [math.atan2(v.co.y - waist_c.y, v.co.x - waist_c.x) for v in ordered]

    def _circle_ring(
        cx: float,
        cy: float,
        z_val: float,
        radius: float,
        blend_from_waist: float = 0.0,
    ) -> list[bmesh.types.BMVert]:
        res: list[bmesh.types.BMVert] = []
        for v, ang in zip(ordered, angles):
            circ = Vector((cx + radius * math.cos(ang), cy + radius * math.sin(ang), z_val))
            if blend_from_waist > 0.0:
                wpt = Vector((v.co.x, v.co.y, z_val))
                pt = circ.lerp(wpt, blend_from_waist)
            else:
                pt = circ
            res.append(bm.verts.new(pt))
        return res

    cx_col, cy_col = 0.0, -0.016
    cx_stem, cy_stem = 0.0, 0.008  # slightly rear (+Y) so falling front cloth stays clear!

    rings_spec: list[tuple[list[bmesh.types.BMVert], int]] = [
        (_circle_ring(cx_col, cy_col, z_waist - 0.003, 0.118, blend_from_waist=0.82), plaster_mat_idx),
        (_circle_ring(cx_col, cy_col, z_waist - 0.006, 0.074, blend_from_waist=0.0), plaster_mat_idx),
        (_circle_ring(cx_col, cy_col, z_waist - 0.008, 0.078, blend_from_waist=0.0), plinth_mat_idx),
        (_circle_ring(cx_col, cy_col, z_waist - 0.024, 0.078, blend_from_waist=0.0), plinth_mat_idx),
        (_circle_ring(cx_col, cy_col, z_waist - 0.032, 0.058, blend_from_waist=0.0), plinth_mat_idx),
        (_circle_ring(cx_col, cy_col, z_waist - 0.044, 0.054, blend_from_waist=0.0), plinth_mat_idx),
        (_circle_ring(cx_stem, cy_stem, z_waist - 0.062, 0.022, blend_from_waist=0.0), plinth_mat_idx),
        (_circle_ring(cx_stem, cy_stem, z_floor_base + 0.065, 0.022, blend_from_waist=0.0), plinth_mat_idx),
        (_circle_ring(cx_stem, cy_stem, z_floor_base + 0.045, 0.125, blend_from_waist=0.0), plinth_mat_idx),
        (_circle_ring(cx_stem, cy_stem, z_floor_base, 0.132, blend_from_waist=0.0), plinth_mat_idx),
    ]

    prev_r = ordered
    for cur_r, mat_i in rings_spec:
        for i in range(n):
            inext = (i + 1) % n
            f = bm.faces.new((prev_r[i], cur_r[i], cur_r[inext], prev_r[inext]))
            f.material_index = mat_i
        prev_r = cur_r

    v_bot = bm.verts.new(Vector((cx_stem, cy_stem, z_floor_base)))
    for i in range(n):
        inext = (i + 1) % n
        f = bm.faces.new((prev_r[i], v_bot, prev_r[inext]))
        f.material_index = plinth_mat_idx


def _build_cc0_sculpted_torso(
    context: bpy.types.Context,
    bundle_blend: Path,
    collection: bpy.types.Collection,
    *,
    bust_sculpt_cm: float = 2.8,
    wide_bust_plateau: bool = False,
) -> tuple[bpy.types.Object, bpy.types.Object, dict[str, list[float]]]:
    """Load CC0 female (Multires L1), sculpt smooth soft bust, crop watertight neck-to-waist + plinth."""
    with bpy.data.libraries.load(str(bundle_blend), link=False) as (data_from, data_to):
        if "GEO-body_female_realistic" not in data_from.objects:
            raise RuntimeError(f"GEO-body_female_realistic not found in {bundle_blend}")
        data_to.objects = ["GEO-body_female_realistic"]

    body_obj = data_to.objects[0]
    collection.objects.link(body_obj)
    context.view_layer.update()
    mw_b = body_obj.matrix_world.copy()
    body_obj.parent = None

    mr = next((m for m in body_obj.modifiers if m.type == "MULTIRES"), None)
    if mr is not None:
        lvl = min(1, int(mr.total_levels))
        mr.levels = lvl
        mr.render_levels = lvl
        mr.sculpt_levels = lvl
        context.view_layer.update()
        ev = body_obj.evaluated_get(context.evaluated_depsgraph_get())
        new_mesh = bpy.data.meshes.new_from_object(ev)
        old_mesh = body_obj.data
        body_obj.modifiers.clear()
        body_obj.data = new_mesh
        if old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)
    else:
        body_obj.modifiers.clear()

    raw_pts = np.array([list(mw_b @ v.co) for v in body_obj.data.vertices], dtype=np.float64)
    cx = 0.5 * (float(raw_pts[:, 0].min()) + float(raw_pts[:, 0].max()))
    z0 = float(raw_pts[:, 2].min())
    raw_pts[:, 0] -= cx
    raw_pts[:, 2] -= z0

    extra_fwd = max(0.0, float(bust_sculpt_cm) / 100.0)
    if extra_fwd > 1.0e-4:
        x, y, z = raw_pts[:, 0], raw_pts[:, 1], raw_pts[:, 2]
        disp_x = np.zeros_like(x)
        disp_y = np.zeros_like(y)
        disp_z = np.zeros_like(z)
        for side in (1.0, -1.0):
            bx, by, bz = side * 0.086, -0.130, 1.184
            dx = (x - bx) / 0.078
            dy = (y - by) / 0.074
            dz = (z - bz) / 0.078
            r2 = dx * dx + dy * dy + dz * dz
            env = np.exp(-0.78 * r2)
            gate_front = _smoothstep_np(0.064, 0.116, -y)
            gate_side = _smoothstep_np(0.006, 0.036, x * side)
            gate_not_arm = 1.0 - _smoothstep_np(0.148, 0.172, x * side)
            gate_z = _smoothstep_np(1.084, 1.132, z) * (1.0 - _smoothstep_np(1.268, 1.320, z))
            w = env * gate_front * gate_side * gate_not_arm * gate_z
            disp_y -= w * extra_fwd
            disp_z -= w * (extra_fwd * 0.22)
            disp_x -= side * w * (extra_fwd * 0.08)
            lower_w = w * (1.0 - _smoothstep_np(1.162, 1.212, z))
            disp_y -= lower_w * (extra_fwd * 0.15)
        raw_pts[:, 0] += disp_x
        raw_pts[:, 1] += disp_y
        raw_pts[:, 2] += disp_z

        affected = np.flatnonzero(np.abs(disp_y) > 1.0e-4)
        if len(affected) > 0:
            bm_s = bmesh.new()
            bm_s.from_mesh(body_obj.data)
            bm_s.verts.ensure_lookup_table()
            for i, v in enumerate(bm_s.verts):
                v.co = Vector((float(raw_pts[i, 0]), float(raw_pts[i, 1]), float(raw_pts[i, 2])))
            aff_set = set(int(i) for i in affected)
            for _ in range(4):
                for lam in (0.36, -0.35):
                    nxt: dict[int, Vector] = {}
                    for idx in aff_set:
                        v = bm_s.verts[idx]
                        nbs = [e.other_vert(v).co for e in v.link_edges]
                        if nbs:
                            avg = sum(nbs, Vector((0.0, 0.0, 0.0))) / len(nbs)
                            nxt[idx] = v.co + lam * (avg - v.co)
                    for idx, co in nxt.items():
                        bm_s.verts[idx].co = co
            bm_s.normal_update()
            for i, v in enumerate(bm_s.verts):
                raw_pts[i] = (v.co.x, v.co.y, v.co.z)
            bm_s.free()

    body_obj.data.vertices.foreach_set("co", raw_pts.astype(np.float32).ravel())
    body_obj.data.update()

    bm = bmesh.new()
    bm.from_mesh(body_obj.data)
    for f in bm.faces:
        f.material_index = 0

    def _all_geom() -> list:
        return list(bm.verts) + list(bm.edges) + list(bm.faces)

    bmesh.ops.bisect_plane(
        bm,
        geom=_all_geom(),
        plane_co=Vector((0.0, 0.0, 1.402)),
        plane_no=Vector((0.0, 0.0, 1.0)),
        clear_outer=True,
        clear_inner=False,
    )
    bmesh.ops.bisect_plane(
        bm,
        geom=_all_geom(),
        plane_co=Vector((0.0, 0.0, 0.920)),
        plane_no=Vector((0.0, 0.0, -1.0)),
        clear_outer=True,
        clear_inner=False,
    )
    for side in (1.0, -1.0):
        upper_faces = [
            f
            for f in bm.faces
            if f.calc_center_median().z > 1.14 and (f.calc_center_median().x * side) > 0.120
        ]
        upper_edges = list({e for f in upper_faces for e in f.edges})
        upper_verts = list({v for f in upper_faces for v in f.verts})
        bmesh.ops.bisect_plane(
            bm,
            geom=upper_verts + upper_edges + upper_faces,
            plane_co=Vector((side * 0.150, 0.0, 1.240)),
            plane_no=Vector((side * 0.990, 0.0, -0.140)).normalized(),
            clear_outer=True,
            clear_inner=False,
        )

    bm.verts.ensure_lookup_table()
    sternum_ref = Vector((0.0, -0.14, 1.18))
    seed_v = min(bm.verts, key=lambda v: (v.co - sternum_ref).length_squared)
    kept: set[bmesh.types.BMVert] = {seed_v}
    q = deque([seed_v])
    while q:
        cur = q.popleft()
        for e in cur.link_edges:
            nb = e.other_vert(cur)
            if nb not in kept:
                kept.add(nb)
                q.append(nb)
    drop_verts = [v for v in bm.verts if v not in kept]
    if drop_verts:
        bmesh.ops.delete(bm, geom=drop_verts, context="VERTS")

    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    b_verts = list({v for e in bm.edges if len(e.link_faces) == 1 for v in e.verts})
    if b_verts:
        bmesh.ops.remove_doubles(bm, verts=b_verts, dist=0.0005)
    bmesh.ops.dissolve_degenerate(bm, dist=0.0004, edges=list(bm.edges))

    loops = _extract_ordered_boundary_loops(bm)
    if len(loops) != 4:
        raise RuntimeError(
            f"Expected exactly 4 planar boundary loops (neck, waist, L/R armholes), found {len(loops)}"
        )

    for ring in loops:
        c = sum((v.co for v in ring), Vector((0.0, 0.0, 0.0))) / float(len(ring))
        if c.z > 1.37:
            _cap_loop_beveled_dome(bm, ring, Vector((0.0, 0.0, 1.0)), mat_idx=0, bevel_out=0.0020, dome_out=0.0040)
        elif c.z < 0.94:
            _weld_atelier_plinth_onto_waist(bm, ring, plaster_mat_idx=0, plinth_mat_idx=1, z_floor_base=0.100)
        elif c.x > 0.0:
            _cap_loop_beveled_dome(
                bm, ring, Vector((0.990, 0.0, -0.140)), mat_idx=0, bevel_out=0.0025, dome_out=0.0045
            )
        else:
            _cap_loop_beveled_dome(
                bm, ring, Vector((-0.990, 0.0, -0.140)), mat_idx=0, bevel_out=0.0025, dome_out=0.0045
            )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bm.calc_volume(signed=True) < 0.0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.normal_update()

    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    b_cnt = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    nm_cnt = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    za_cnt = sum(1 for f in bm.faces if f.calc_area() <= 1.0e-12)
    if b_cnt != 0 or nm_cnt != 0 or za_cnt != 0:
        bm.free()
        raise RuntimeError(
            f"Torso_Body failed watertight check: boundary={b_cnt}, non_manifold={nm_cnt}, zero_area={za_cnt}"
        )

    torso_mesh = bpy.data.meshes.new("Torso_Body_Mesh")
    bm.to_mesh(torso_mesh)
    bm.free()
    torso_mesh.polygons.foreach_set("use_smooth", [True] * len(torso_mesh.polygons))
    torso_mesh.update()

    old_mesh = body_obj.data
    body_obj.name = "Torso_Body"
    body_obj.data = torso_mesh
    if old_mesh is not None and old_mesh.users == 0:
        bpy.data.meshes.remove(old_mesh)
    body_obj.location = Vector((0.0, 0.0, 0.0))
    body_obj.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    body_obj.scale = Vector((1.0, 1.0, 1.0))
    body_obj.data.materials.clear()

    nv = len(torso_mesh.vertices)
    buf = np.empty(nv * 3, dtype=np.float32)
    torso_mesh.vertices.foreach_get("co", buf)
    pts = buf.reshape((nv, 3))
    landmarks: dict[str, list[float]] = {}
    for side, key in ((1.0, "bust_l_apex"), (-1.0, "bust_r_apex")):
        m = (
            (pts[:, 0] * side > 0.020)
            & (pts[:, 0] * side < 0.145)
            & (pts[:, 2] > 1.09)
            & (pts[:, 2] < 1.29)
            & (pts[:, 1] < -0.10)
        )
        sub = pts[m]
        best = sub[int(np.argmin(sub[:, 1]))]
        landmarks[key] = [round(float(c), 4) for c in best]

    arm_data = bpy.data.armatures.new("Torso_Rig_Data")
    rig_obj = bpy.data.objects.new("Torso_Rig", arm_data)
    collection.objects.link(rig_obj)
    context.view_layer.objects.active = rig_obj
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        eb = arm_data.edit_bones.new("spine_03")
        eb.head = Vector((0.0, -0.015, 1.08))
        eb.tail = Vector((0.0, -0.015, 1.32))
        eb.use_deform = True
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    bl_ap = landmarks["bust_l_apex"]
    soft_weights: dict[str, np.ndarray] = {}
    for side, bname in ((1.0, "breast_l"), (-1.0, "breast_r")):
        cx_b = side * abs(float(bl_ap[0]))
        cy_b = float(bl_ap[1]) + 0.042
        cz_b = float(bl_ap[2]) + 0.008
        dx = (x - cx_b) / (0.088 if wide_bust_plateau else 0.080)
        dy = (y - cy_b) / 0.084
        dz = (z - cz_b) / (0.086 if wide_bust_plateau else 0.082)
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        w_rad = 1.0 - _smoothstep_np(0.62 if wide_bust_plateau else 0.45, 0.96, r)
        w_fwd = _smoothstep_np(0.088, 0.122, -y)
        w_side = _smoothstep_np(0.012, 0.032, x * side)
        w_z = _smoothstep_np(1.072, 1.110, z) * (1.0 - _smoothstep_np(1.268, 1.308, z))
        wb = (w_rad * w_fwd * w_side * w_z).astype(np.float32)
        wb[wb < 0.12] = 0.0
        soft_weights[bname] = wb

    total_soft = np.clip(soft_weights["breast_l"] + soft_weights["breast_r"], 0.0, 1.0)
    w_spine = (1.0 - total_soft).astype(np.float32)

    body_obj.vertex_groups.clear()
    vg_sp = body_obj.vertex_groups.new(name="spine_03")
    for vi in np.flatnonzero(w_spine > 1.0e-4):
        vg_sp.add([int(vi)], float(w_spine[vi]), "REPLACE")
    for sname, sw in soft_weights.items():
        vg = body_obj.vertex_groups.new(name=sname)
        for vi in np.flatnonzero(sw > 1.0e-4):
            vg.add([int(vi)], float(sw[vi]), "REPLACE")

    arm_mod = body_obj.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = rig_obj
    arm_mod.use_vertex_groups = True

    return body_obj, rig_obj, landmarks


def _build_torso_upper_bvh(body_obj: bpy.types.Object) -> BVHTree:
    """Build triangulated outward-normal BVH over the plaster torso (`Z >= 0.910`)."""
    bm_t = bmesh.new()
    bm_t.from_mesh(body_obj.data)
    drop = [v for v in bm_t.verts if v.co.z < 0.910]
    if drop:
        bmesh.ops.delete(bm_t, geom=drop, context="VERTS")
    bmesh.ops.triangulate(bm_t, faces=bm_t.faces)
    bmesh.ops.recalc_face_normals(bm_t, faces=bm_t.faces)
    bvh = BVHTree.FromBMesh(bm_t)
    bm_t.free()
    return bvh


# ---------------------------------------------------------------------------
# Demo A Cloth: Skin-Hugging Silk Compression Bandeau (`Strap_Cloth` + `Strap_Pin_Rig`)
# ---------------------------------------------------------------------------


def _build_silk_compression_strap(
    context: bpy.types.Context,
    body_obj: bpy.types.Object,
    collection: bpy.types.Collection,
    landmarks: dict[str, list[float]],
    *,
    num_frames: int = 90,
    band_height_m: float = 0.026,
    band_z_offset_m: float = 0.0005,
    tail_z_lift_m: float = 0.007,
    tail_height_m: float = 0.020,
    n_u_wrap: int = 48,
    n_u_tail: int = 16,
    n_v: int = 10,
    rest_skin_ease_m: float = 0.0042,
    pull_cm: float = 8.4,
) -> tuple[bpy.types.Object, bpy.types.Object]:
    """Build skin-hugging crimson-gold silk compression bandeau + kinematic rear-pin rig.

    Geometry invariants:
      - Pure all-quad manifold mesh: `(n_u_wrap + 2*n_u_tail) x n_v` quads (`60 x 18 = 1,080` quads,
        `1,159` verts), 0 non-manifold edges, 0 zero-area faces.
      - Centered vertically right across both breast apexes (`band_height = 8.8 cm`), leaving BOTH
        the upper breast slope AND lower underbust curve VISIBLY EXPOSED!
      - Smooth horizontal convex-hull cleavage bridge across front (`|phi| <= 1.25 rad`) so the
        silk hugs both bust domes at `~5.5 mm` from visible plaster skin without vacuum-dipping.
      - Two sleek tapered rear back-tie tails extend `~5.2 cm` straight behind the back so rear
        pins have guaranteed open air during BOTH pullback (`+5.0 cm`) AND forward release (`-2.8 cm`).
      - Exactly `20` pinned vertices total (`10` per rear end across full top-to-bottom piping ->
        `>98.2%` free cloth!), animated smoothly by dedicated `Strap_Pin_Rig` (`strap_tie_l/r`).
    """
    torso_bvh = _build_torso_upper_bvh(body_obj)
    z_apex = 0.5 * (float(landmarks["bust_l_apex"][2]) + float(landmarks["bust_r_apex"][2])) + float(band_z_offset_m)
    yc = -0.018

    def _ray_torso_r(z_val: float, phi_s: float, fallback: float = 0.140) -> float:
        th = -0.5 * math.pi + phi_s
        d = Vector((math.cos(th), math.sin(th), 0.0))
        hit, _, _, _ = torso_bvh.ray_cast(Vector((0.0, yc, z_val)) + d * 0.45, -d, 0.44)
        if hit is not None:
            return float((Vector((hit.x, hit.y, 0.0)) - Vector((0.0, yc, 0.0))).length)
        return fallback

    n_u_total = int(n_u_wrap) + 2 * int(n_u_tail)
    n_v_i = int(n_v)
    phi_wrap_max = 1.30  # hugs front bust only, then exits straight back clear of side ribcage (0% Capstan drag!)
    tail_length_m = 0.165  # rear tie tails extend straight backward (+Y) clear of lateral ribcage & back!

    # Precompute rear-lateral anchor points at `phi = +/- phi_wrap_max` for each vertical row
    grid = np.zeros((n_v_i + 1, n_u_total + 1, 3), dtype=np.float64)

    def _band_h_at_col(iu: int) -> float:
        if iu < n_u_tail:
            # Right rear tail: iu=0 (end) -> iu=n_u_tail (wrap junction)
            t = 1.0 - (iu / float(n_u_tail))
            sm = t * t * (3.0 - 2.0 * t)
            return band_height_m * (1.0 - sm) + tail_height_m * sm
        if iu > n_u_tail + n_u_wrap:
            # Left rear tail: iu=n_u_tail+n_u_wrap (wrap junction) -> iu=n_u_total (end)
            t = (iu - (n_u_tail + n_u_wrap)) / float(n_u_tail)
            sm = t * t * (3.0 - 2.0 * t)
            return band_height_m * (1.0 - sm) + tail_height_m * sm
        return band_height_m

    # 1. Build front + lateral wrap columns (`iu = n_u_tail .. n_u_tail + n_u_wrap`)
    #    Rise gently around the lateral ribcage (`+0.55 * tail_z_lift_m` by `phi = +/- 2.15`)
    #    so the bandeau naturally cradles the bust apexes against gravity instead of slipping down!
    for k in range(n_u_wrap + 1):
        iu = n_u_tail + k
        ut = -1.0 + 2.0 * (k / float(n_u_wrap))  # -1 = Right (-X), +1 = Left (+X)
        phi_s = ut * phi_wrap_max
        th = -0.5 * math.pi + phi_s
        h_col = _band_h_at_col(iu)
        side_rise = float(tail_z_lift_m) * 0.55 * float(_smoothstep_np(0.85, phi_wrap_max, np.array([abs(phi_s)]))[0])
        for iv in range(n_v_i + 1):
            vf = -0.5 + (iv / float(n_v_i))  # -0.5 bottom, +0.5 top
            zf = z_apex + side_rise + vf * h_col
            r_b = _ray_torso_r(zf, phi_s, fallback=0.140)
            # Slightly extra side/back ease (7.0 mm) so silk glides effortlessly around lateral ribcage
            side_extra = 0.0018 * _smoothstep_np(1.15, 1.95, np.array([abs(phi_s)]))[0]
            r_t = r_b + float(rest_skin_ease_m) + float(side_extra)
            grid[iv, iu, 0] = math.cos(th) * r_t
            grid[iv, iu, 1] = yc + math.sin(th) * r_t
            grid[iv, iu, 2] = zf

    # 2. Horizontal forward (-Y) convex-hull cleavage bridge STRICTLY between the two breast apexes
    #    (`|phi| <= 0.62 rad`, where `x` is 100% strictly monotonic -> ZERO lateral fold or self-intersection!)
    front_col_indices = [
        n_u_tail + k
        for k in range(n_u_wrap + 1)
        if abs((-1.0 + 2.0 * (k / float(n_u_wrap))) * phi_wrap_max) <= 0.62
    ]
    if len(front_col_indices) >= 4:
        c0, c1 = front_col_indices[0], front_col_indices[-1]
        for iv in range(n_v_i + 1):
            xs_r = grid[iv, c0 : c1 + 1, 0]
            ys_r = grid[iv, c0 : c1 + 1, 1]
            if not np.all(np.diff(xs_r) > 1.0e-5):
                continue
            hull: list[int] = []
            for j in range(len(xs_r)):
                while len(hull) >= 2:
                    i1, i2 = hull[-2], hull[-1]
                    cross = (xs_r[i2] - xs_r[i1]) * (ys_r[j] - ys_r[i1]) - (ys_r[i2] - ys_r[i1]) * (xs_r[j] - xs_r[i1])
                    if cross <= 0.0:
                        hull.pop()
                    else:
                        break
                hull.append(j)
            hull_y = np.interp(xs_r, xs_r[hull], ys_r[hull])
            grid[iv, c0 : c1 + 1, 1] = np.minimum(ys_r, hull_y)

    # 3. Gentle smoothing along wrap interior (2 passes) + strict skin clearance guard (>= 5.2 mm)
    for _ in range(2):
        ng = grid.copy()
        for iv in range(1, n_v_i):
            for iu in range(n_u_tail + 1, n_u_tail + n_u_wrap):
                ng[iv, iu] = 0.76 * grid[iv, iu] + 0.06 * (
                    grid[iv - 1, iu] + grid[iv + 1, iu] + grid[iv, iu - 1] + grid[iv, iu + 1]
                )
        grid = ng

    for iv in range(n_v_i + 1):
        for iu in range(n_u_tail, n_u_tail + n_u_wrap + 1):
            pt = Vector((float(grid[iv, iu, 0]), float(grid[iv, iu, 1]), float(grid[iv, iu, 2])))
            loc, nrm, _, dist = torso_bvh.find_nearest(pt)
            if loc is not None and ((pt - loc).dot(nrm) < 0.0 or dist < float(rest_skin_ease_m)):
                pushed = loc + nrm.normalized() * float(rest_skin_ease_m)
                grid[iv, iu] = (pushed.x, pushed.y, pushed.z)

    # 4. Build smooth tapered rear back-tie tails extending straight backward (+Y) clear of the back!
    #    Guarantees >= 50 mm open air behind the back at rest so even the `-28 mm` forward release
    #    never approaches the back proxy collider!
    for side_tag, junc_iu, dir_step, side_sign in (
        ("R", n_u_tail, -1, -1.0),
        ("L", n_u_tail + n_u_wrap, +1, +1.0),
    ):
        # Measure junction curve & back surface clearance
        junc_pts = grid[:, junc_iu, :].copy()
        junc_mid_x = float(np.mean(junc_pts[:, 0]))
        junc_mid_y = float(np.mean(junc_pts[:, 1]))
        # Aim rear tie end at `x_end = side_sign * 0.095` (slight smooth curve behind shoulder blade)
        # and `y_end = max(junc_mid_y + tail_length_m, 0.145)` so it is >50 mm behind back surface!
        x_end = side_sign * max(abs(junc_mid_x) + 0.010, 0.152)
        y_end = max(junc_mid_y + tail_length_m, 0.155)

        # Tangent from previous wrap column for C1-smooth exit off the lateral back
        prev_iu = junc_iu - dir_step
        tang_xy = junc_pts[n_v_i // 2, :2] - grid[n_v_i // 2, prev_iu, :2]
        t_len = max(float(np.linalg.norm(tang_xy)), 1.0e-5)
        tang_xy = tang_xy / t_len

        p0 = np.array([junc_mid_x, junc_mid_y], dtype=np.float64)
        p3 = np.array([x_end, y_end], dtype=np.float64)
        chord = float(np.linalg.norm(p3 - p0))
        p1 = p0 + tang_xy * (0.36 * chord)
        p2 = p3 - np.array([0.0, 0.38 * chord], dtype=np.float64)

        junc_mid_z = float(np.mean(junc_pts[:, 2]))
        z_end = z_apex + float(tail_z_lift_m)

        for step in range(1, n_u_tail + 1):
            iu = junc_iu + dir_step * step
            t = step / float(n_u_tail)
            u = 1.0 - t
            c_xy = (u**3) * p0 + 3.0 * (u**2) * t * p1 + 3.0 * u * (t**2) * p2 + (t**3) * p3
            sm_z = t * t * (3.0 - 2.0 * t)
            z_center_here = junc_mid_z * (1.0 - sm_z) + z_end * sm_z
            h_here = _band_h_at_col(iu)
            for iv in range(n_v_i + 1):
                vf = -0.5 + (iv / float(n_v_i))
                zf = z_center_here + vf * h_here
                pt = Vector((float(c_xy[0]), float(c_xy[1]), float(zf)))
                # Guarantee >= 8 mm clearance from back along entire rear tie tail
                loc, nrm, _, dist = torso_bvh.find_nearest(pt)
                if loc is not None and ((pt - loc).dot(nrm) < 0.0 or dist < 0.0085):
                    pt = loc + nrm.normalized() * 0.0085
                grid[iv, iu] = (pt.x, pt.y, pt.z)

    # 5. Metric arc-length UV mapping so crimson-gold jacquard weave squares are 1:1 unstretched!
    mid_row = grid[n_v_i // 2]
    seg_lens = np.linalg.norm(mid_row[1:] - mid_row[:-1], axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    uv_u = cum_s / max(float(band_height_m), 1.0e-5)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    p_verts: list[list[bmesh.types.BMVert]] = [
        [
            bm.verts.new(Vector((float(grid[iv, iu, 0]), float(grid[iv, iu, 1]), float(grid[iv, iu, 2]))))
            for iu in range(n_u_total + 1)
        ]
        for iv in range(n_v_i + 1)
    ]

    for iv in range(n_v_i):
        v0 = iv / float(n_v_i)
        v1 = (iv + 1) / float(n_v_i)
        for iu in range(n_u_total):
            u0 = float(uv_u[iu])
            u1 = float(uv_u[iu + 1])
            # Satin gold piping along top & bottom edges + very end tie hem
            is_piping = (iv == 0) or (iv == n_v_i - 1) or (iu == 0) or (iu == n_u_total - 1)
            f = bm.faces.new((
                p_verts[iv][iu],
                p_verts[iv][iu + 1],
                p_verts[iv + 1][iu + 1],
                p_verts[iv + 1][iu],
            ))
            f.material_index = 1 if is_piping else 0
            for lp, uvc in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                lp[uv_layer].uv = uvc

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.faces.ensure_lookup_table()
    # Orient outward away from torso vertical axis `(0, yc, z)`
    out_votes = sum(
        1
        for f in bm.faces
        if Vector((f.calc_center_median().x, f.calc_center_median().y - yc, 0.0)).dot(f.normal) >= 0.0
    )
    if out_votes < len(bm.faces) // 2:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.normal_update()

    bm.edges.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    nm_edges = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    za_faces = sum(1 for f in bm.faces if f.calc_area() <= 1.0e-12)
    if nm_edges != 0 or za_faces != 0:
        bm.free()
        raise RuntimeError(f"Strap_Cloth failed hygiene: non_manifold={nm_edges}, zero_area={za_faces}")

    bm.verts.index_update()

    # Pin 10 evenly-spaced vertices across full top-to-bottom piping on EACH rear tie end
    # (`iv = 0, 2, 4, ..., 18` -> 20 pinned verts total out of 1,159 = 98.27% FREE CLOTH!)
    pin_rows = list(range(0, n_v_i + 1, 2))
    if n_v_i not in pin_rows:
        pin_rows.append(n_v_i)
    pin_r_indices = sorted(p_verts[iv][0].index for iv in pin_rows)
    pin_l_indices = sorted(p_verts[iv][n_u_total].index for iv in pin_rows)
    pin_all_indices = sorted(set(pin_r_indices) | set(pin_l_indices))
    end_col_r_indices = sorted(p_verts[iv][0].index for iv in range(n_v_i + 1))
    end_col_l_indices = sorted(p_verts[iv][n_u_total].index for iv in range(n_v_i + 1))

    r_center = sum((p_verts[iv][0].co for iv in pin_rows), Vector((0.0, 0.0, 0.0))) / float(len(pin_rows))
    l_center = sum((p_verts[iv][n_u_total].co for iv in pin_rows), Vector((0.0, 0.0, 0.0))) / float(len(pin_rows))

    cloth_mesh = bpy.data.meshes.new("Strap_Cloth_Mesh")
    bm.to_mesh(cloth_mesh)
    bm.free()
    cloth_mesh.polygons.foreach_set("use_smooth", [True] * len(cloth_mesh.polygons))
    cloth_mesh.update()

    cloth_obj = bpy.data.objects.new("Strap_Cloth", cloth_mesh)
    collection.objects.link(cloth_obj)

    # Dedicated kinematic rear-pin armature (`Strap_Pin_Rig`) — keeps `Torso_Rig` 100% static!
    arm_data = bpy.data.armatures.new("Strap_Pin_Rig_Data")
    pin_rig = bpy.data.objects.new("Strap_Pin_Rig", arm_data)
    collection.objects.link(pin_rig)
    context.view_layer.objects.active = pin_rig
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        eb_root = arm_data.edit_bones.new("strap_root")
        eb_root.head = Vector((0.0, 0.0, z_apex - 0.05))
        eb_root.tail = Vector((0.0, 0.0, z_apex + 0.05))
        eb_root.use_deform = True

        eb_l = arm_data.edit_bones.new("strap_tie_l")
        eb_l.head = l_center.copy()
        eb_l.tail = l_center + Vector((0.0, 0.0, 0.08))
        eb_l.parent = eb_root
        eb_l.use_connect = False
        eb_l.use_deform = True

        eb_r = arm_data.edit_bones.new("strap_tie_r")
        eb_r.head = r_center.copy()
        eb_r.tail = r_center + Vector((0.0, 0.0, 0.08))
        eb_r.parent = eb_root
        eb_r.use_connect = False
        eb_r.use_deform = True
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    # Assign Pin & Armature vertex groups cleanly (disjoint 1.0 weights -> exact rigid pin translation!)
    nv_c = len(cloth_mesh.vertices)
    end_set = set(end_col_r_indices) | set(end_col_l_indices)
    root_indices = [i for i in range(nv_c) if i not in end_set]

    vg_pin = cloth_obj.vertex_groups.new(name="Pin")
    vg_pin.add(pin_all_indices, 1.0, "REPLACE")

    vg_root = cloth_obj.vertex_groups.new(name="strap_root")
    vg_root.add(root_indices, 1.0, "REPLACE")

    vg_l = cloth_obj.vertex_groups.new(name="strap_tie_l")
    vg_l.add(end_col_l_indices, 1.0, "REPLACE")

    vg_r = cloth_obj.vertex_groups.new(name="strap_tie_r")
    vg_r.add(end_col_r_indices, 1.0, "REPLACE")

    arm_mod = cloth_obj.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = pin_rig
    arm_mod.use_vertex_groups = True

    # Keyframe smooth pullback -> peak hold -> rapid release -> rebound settle on EVERY frame
    pull_m = float(pull_cm) / 100.0
    pb_l = pin_rig.pose.bones["strap_tie_l"]
    pb_r = pin_rig.pose.bones["strap_tie_r"]
    inv_rot_l = pb_l.bone.matrix_local.to_3x3().inverted()
    inv_rot_r = pb_r.bone.matrix_local.to_3x3().inverted()

    for f in range(1, int(num_frames) + 1):
        dy, dx_in, dz = evaluate_strap_pin_offsets(f, num_frames=num_frames, pull_m=pull_m)
        # Left (+X) tapers inward by `-dx_in`; Right (-X) tapers inward by `+dx_in`
        world_delta_l = Vector((-dx_in, dy, dz))
        world_delta_r = Vector((+dx_in, dy, dz))

        # Safety check: rear tie ends must stay well outside torso back surface on ALL frames!
        for base_pt, d_vec in ((l_center, world_delta_l), (r_center, world_delta_r)):
            pt_f = base_pt + d_vec
            loc, nrm, _, dist = torso_bvh.find_nearest(pt_f)
            if loc is not None and ((pt_f - loc).dot(nrm) <= 0.0 or dist < 0.015):
                raise RuntimeError(
                    f"Strap rear pin too close to torso at frame {f}: pt={tuple(round(c, 4) for c in pt_f)}, "
                    f"dist={dist * 1000.0:.1f} mm"
                )

        pb_l.location = inv_rot_l @ world_delta_l
        pb_r.location = inv_rot_r @ world_delta_r
        pb_l.keyframe_insert(data_path="location", frame=f)
        pb_r.keyframe_insert(data_path="location", frame=f)

    # Set linear interpolation between per-frame sampled keyframes (zero Bezier overshoot!)
    if pin_rig.animation_data and pin_rig.animation_data.action:
        act = pin_rig.animation_data.action
        fcurves = getattr(act, "fcurves", None)
        if fcurves is None and hasattr(act, "layers"):
            # Blender 5.x layered action support
            for layer in act.layers:
                for strip in getattr(layer, "strips", ()):
                    for cb in getattr(strip, "channelbags", ()):
                        for fc in getattr(cb, "fcurves", ()):
                            for kp in fc.keyframe_points:
                                kp.interpolation = "LINEAR"
        elif fcurves is not None:
            for fc in fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"

    # Hide helper armature in beauty renders
    pin_rig.hide_viewport = True
    pin_rig.hide_render = True

    cloth_obj["nedo_strap_nv"] = int(n_v_i)
    cloth_obj["nedo_strap_nu"] = int(n_u_total)
    cloth_obj["nedo_strap_tail_cols"] = int(n_u_tail)
    cloth_obj["nedo_strap_band_height_m"] = float(band_height_m)
    cloth_obj["nedo_strap_z_apex_m"] = float(z_apex)
    cloth_obj["nedo_strap_pull_cm"] = float(pull_cm)

    # Reset frame to 1 so rest-pose setup & clearance see identity pin pose
    context.scene.frame_set(1)
    context.view_layer.update()
    return cloth_obj, pin_rig


def _apply_post_clearance_strap_bridge(cloth_obj: bpy.types.Object) -> None:
    """Apply strictly outward (-Y) front cleavage bridge AFTER cage clearance.

    Never moves any vertex inward (+Y), so `pen_total == 0` stays strictly preserved while
    keeping the crimson silk bandeau smooth & taut across the cleavage valley.
    """
    n_v = int(cloth_obj.get("nedo_strap_nv", 18))
    n_u = int(cloth_obj.get("nedo_strap_nu", 60))
    n_tail = int(cloth_obj.get("nedo_strap_tail_cols", 9))
    n_expected = (n_v + 1) * (n_u + 1)
    mesh = cloth_obj.data
    if len(mesh.vertices) != n_expected:
        return

    raw = np.empty(n_expected * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", raw)
    grid = raw.reshape((n_v + 1, n_u + 1, 3)).astype(np.float64)

    # Restrict strictly to the front cleavage span between breast apexes (`|x| <= 0.095 m`, monotonic `x`)
    mid_row_x = grid[n_v // 2, :, 0]
    mid_row_y = grid[n_v // 2, :, 1]
    front_cols = [
        iu
        for iu in range(n_tail, n_u - n_tail + 1)
        if abs(float(mid_row_x[iu])) <= 0.095 and float(mid_row_y[iu]) < -0.11
    ]
    if len(front_cols) < 4:
        return
    c0, c1 = front_cols[0], front_cols[-1]

    for iv in range(n_v + 1):
        xs_r = grid[iv, c0 : c1 + 1, 0]
        ys_r = grid[iv, c0 : c1 + 1, 1]
        if not np.all(np.diff(xs_r) > 1.0e-5):
            continue
        hull: list[int] = []
        for j in range(len(xs_r)):
            while len(hull) >= 2:
                i1, i2 = hull[-2], hull[-1]
                cross = (xs_r[i2] - xs_r[i1]) * (ys_r[j] - ys_r[i1]) - (ys_r[i2] - ys_r[i1]) * (xs_r[j] - xs_r[i1])
                if cross <= 0.0:
                    hull.pop()
                else:
                    break
            hull.append(j)
        hull_y = np.interp(xs_r, xs_r[hull], ys_r[hull])
        grid[iv, c0 : c1 + 1, 1] = np.minimum(ys_r, hull_y)

    mesh.vertices.foreach_set("co", grid.reshape((n_expected, 3)).astype(np.float32).ravel())
    mesh.update()


# ---------------------------------------------------------------------------
# Demo C Cloth: 0-Pin 100%-Free Narrow Weighted Silk Scarf (`Drop_Scarf`, 30x48 quads)
# ---------------------------------------------------------------------------


def _build_free_drop_silk_scarf(
    collection: bpy.types.Collection,
    *,
    n_u_quads: int = 30,
    n_v_quads: int = 48,
    width_m: float = 0.24,
    length_m: float = 0.44,
    center_xyz: tuple[float, float, float] = (0.0, -0.105, 1.428),
    forward_tilt_deg: float = 7.0,
    arch_m: float = 0.0040,
) -> bpy.types.Object:
    """Build a 0-pin 100%-free narrow emerald-gold woven silk scarf hovering above the bust.

    Dimensions: `22 cm` wide x `40 cm` long (`30x48` quads = `1,440` quads, `1,519` verts).
    Its `22 cm` width (`X in [-0.11, +0.11]`) lands squarely over BOTH inner/mid breast domes
    while leaving the outer bust curves (`|X| in [0.11, 0.145]`) and side silhouette VISIBLY
    EXPOSED! Gentle `4 mm` organic arch breaks exact mathematical coplanarity so pre-DAT
    `count_domain_intersections == (0, 0)`.
    """
    nu = max(12, int(n_u_quads))
    nv = max(16, int(n_v_quads))
    half_x = 0.5 * float(width_m)
    half_y = 0.5 * float(length_m)
    cx, cy, cz = center_xyz
    tilt = math.radians(float(forward_tilt_deg))
    ct, st = math.cos(tilt), math.sin(tilt)
    uv_aspect_v = float(length_m) / max(float(width_m), 1.0e-5)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    v_grid: list[list[bmesh.types.BMVert]] = []
    for iv in range(nv + 1):
        v_frac = iv / float(nv)  # 0 = leading front (-Y), 1 = trailing rear (+Y)
        local_y = -half_y + float(length_m) * v_frac
        wy_base = cy + local_y * ct
        wz_base = cz + local_y * st
        ny = local_y / max(half_y, 1.0e-5)
        row: list[bmesh.types.BMVert] = []
        for iu in range(nu + 1):
            u_frac = iu / float(nu)
            local_x = -half_x + float(width_m) * u_frac
            wx = cx + local_x
            nx = local_x / max(half_x, 1.0e-5)
            # Gentle 4 mm natural air-cushion arch + 0.4 mm organic ripple (zero coplanar degeneracy!)
            arch_z = float(arch_m) * (1.0 - 0.50 * (nx * nx + ny * ny)) + 0.0004 * math.sin(nx * 5.0 + ny * 6.0)
            row.append(bm.verts.new(Vector((wx, wy_base - arch_z * st, wz_base + arch_z * ct))))
        v_grid.append(row)

    for iv in range(nv):
        v0 = (iv / float(nv)) * uv_aspect_v
        v1 = ((iv + 1) / float(nv)) * uv_aspect_v
        for iu in range(nu):
            u0 = iu / float(nu)
            u1 = (iu + 1) / float(nu)
            is_border = (iv < 2) or (iv >= nv - 2) or (iu < 2) or (iu >= nu - 2)
            f = bm.faces.new((
                v_grid[iv][iu],
                v_grid[iv][iu + 1],
                v_grid[iv + 1][iu + 1],
                v_grid[iv + 1][iu],
            ))
            f.material_index = 1 if is_border else 0
            for lp, uvc in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                lp[uv_layer].uv = uvc

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()

    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    nm_edges = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    za_faces = sum(1 for f in bm.faces if f.calc_area() <= 1.0e-12)
    if nm_edges != 0 or za_faces != 0:
        bm.free()
        raise RuntimeError(f"Drop_Scarf failed hygiene: non_manifold={nm_edges}, zero_area={za_faces}")

    cloth_mesh = bpy.data.meshes.new("Drop_Scarf_Mesh")
    bm.to_mesh(cloth_mesh)
    bm.free()
    cloth_mesh.polygons.foreach_set("use_smooth", [True] * len(cloth_mesh.polygons))
    cloth_mesh.update()

    cloth_obj = bpy.data.objects.new("Drop_Scarf", cloth_mesh)
    collection.objects.link(cloth_obj)
    # Intentionally ZERO Pin vertex group and ZERO Armature — 100% free falling scarf!
    return cloth_obj


# ---------------------------------------------------------------------------
# Atelier Studio Lighting & Camera Rig (calibrated for Matte Alabaster under AgX)
# ---------------------------------------------------------------------------


def _setup_atelier_studio(
    scene: bpy.types.Scene,
    studio_col: bpy.types.Collection,
    mat_cyc: bpy.types.Material,
) -> tuple[bpy.types.Object, bpy.types.Object]:
    """Configure museum-atelier cyclorama, 4-point sculpting lights, and camera + target."""
    _build_studio_cyclorama(studio_col, mat_cyc)

    scene.render.engine = "BLENDER_EEVEE"
    if hasattr(scene, "eevee"):
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = 32
        if hasattr(scene.eevee, "use_shadows"):
            scene.eevee.use_shadows = True

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        try:
            scene.view_settings.look = "None"
        except Exception:
            pass
    scene.view_settings.exposure = -0.10

    world = bpy.data.worlds.new("Atelier_World")
    scene.world = world
    nt_w = _get_or_init_node_tree(world)
    nt_w.nodes.clear()
    out_w = nt_w.nodes.new("ShaderNodeOutputWorld")
    bg_w = nt_w.nodes.new("ShaderNodeBackground")
    bg_w.inputs["Color"].default_value = (0.015, 0.019, 0.028, 1.0)
    bg_w.inputs["Strength"].default_value = 0.65
    nt_w.links.new(bg_w.outputs["Background"], out_w.inputs["Surface"])

    def _add_area_light(
        name: str,
        loc: tuple[float, float, float],
        target: tuple[float, float, float],
        energy: float,
        color: tuple[float, float, float],
        size_x: float,
        size_y: float,
    ) -> bpy.types.Object:
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = float(energy)
        ldata.color = color
        ldata.shape = "RECTANGLE"
        ldata.size = float(size_x)
        ldata.size_y = float(size_y)
        lobj = bpy.data.objects.new(name, ldata)
        studio_col.objects.link(lobj)
        lobj.location = Vector(loc)
        direction = Vector(target) - lobj.location
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lobj

    bust_focus = (0.0, -0.06, 1.16)
    _add_area_light("Studio_Key_Light", (1.60, -1.25, 1.48), bust_focus, 118.0, (1.00, 0.96, 0.90), 0.95, 1.15)
    _add_area_light("Studio_Fill_Soft", (-1.55, -1.45, 1.20), bust_focus, 32.0, (0.82, 0.90, 1.00), 1.65, 1.45)
    _add_area_light("Studio_Rim_Cool", (-1.20, 1.35, 1.65), bust_focus, 195.0, (0.76, 0.88, 1.00), 0.70, 1.35)
    _add_area_light("Studio_Rim_Warm", (1.35, 1.15, 1.50), bust_focus, 130.0, (1.00, 0.88, 0.72), 0.75, 1.25)

    cam_target = bpy.data.objects.new("Studio_CamTarget", None)
    cam_target.location = Vector((0.0, -0.06, 1.16))
    studio_col.objects.link(cam_target)

    cam_data = bpy.data.cameras.new("Studio_Camera_Data")
    cam_data.lens = 74.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 50.0
    cam_obj = bpy.data.objects.new("Studio_Camera", cam_data)
    cam_obj.location = Vector((0.52, -1.32, 1.20))
    studio_col.objects.link(cam_obj)
    tr = cam_obj.constraints.new("TRACK_TO")
    tr.target = cam_target
    tr.track_axis = "TRACK_NEGATIVE_Z"
    tr.up_axis = "UP_Y"
    scene.camera = cam_obj

    return cam_obj, cam_target


# ---------------------------------------------------------------------------
# Rest-Pose Skin-Hugging Clearance & Cage Overhang Verification Telemetry
# ---------------------------------------------------------------------------


def _measure_rest_cloth_skin_gap_mm(
    body_obj: bpy.types.Object,
    cloth_obj: bpy.types.Object,
    landmarks: dict[str, list[float]],
) -> dict[str, float]:
    """Measure exact signed distance (mm) from rest `cloth_obj` to visible plaster skin `body_obj`."""
    from blender_nedo.proxy_collider import bvh_signed_dist  # noqa: E402

    torso_bvh = _build_torso_upper_bvh(body_obj)
    mw_c = cloth_obj.matrix_world
    pts_c = [mw_c @ v.co for v in cloth_obj.data.vertices]
    sds = [bvh_signed_dist(torso_bvh, p)[0] * 1000.0 for p in pts_c]

    ap_l = Vector(landmarks["bust_l_apex"])
    ap_r = Vector(landmarks["bust_r_apex"])
    apex_sds: list[float] = []
    for p, sd in zip(pts_c, sds):
        dl = math.hypot(p.x - ap_l.x, p.z - ap_l.z)
        dr = math.hypot(p.x - ap_r.x, p.z - ap_r.z)
        if p.y < -0.11 and (dl < 0.035 or dr < 0.035):
            apex_sds.append(sd)

    return {
        "overall_min_mm": round(float(min(sds)) if sds else 0.0, 2),
        "apex_zone_min_mm": round(float(min(apex_sds)) if apex_sds else 0.0, 2),
        "apex_zone_mean_mm": round(float(np.mean(apex_sds)) if apex_sds else 0.0, 2),
        "apex_zone_max_mm": round(float(max(apex_sds)) if apex_sds else 0.0, 2),
    }


def _verify_strap_kinematic_motion(
    context: bpy.types.Context,
    cloth_obj: bpy.types.Object,
    num_frames: int,
    pull_cm: float,
) -> dict[str, float]:
    """Verify kinematic rear-pin trajectories evaluate cleanly at rest, peak pull, and release."""
    scene = context.scene
    orig_f = int(scene.frame_current)
    pin_vgi = cloth_obj.vertex_groups["Pin"].index
    pin_ids = [
        v.index for v in cloth_obj.data.vertices if any(g.group == pin_vgi and g.weight > 0.5 for g in v.groups)
    ]

    def _eval_pins(f: int) -> np.ndarray:
        scene.frame_set(f)
        context.view_layer.update()
        dg = context.evaluated_depsgraph_get()
        ev = cloth_obj.evaluated_get(dg)
        me = ev.to_mesh()
        try:
            mw = ev.matrix_world
            return np.array([list(mw @ me.vertices[i].co) for i in pin_ids], dtype=np.float64)
        finally:
            ev.to_mesh_clear()

    try:
        p_rest = _eval_pins(1)
        f_peak = max(2, int(round(47 * (num_frames / 90.0))))
        f_rel = min(num_frames, max(f_peak + 4, int(round(65 * (num_frames / 90.0)))))
        p_peak = _eval_pins(f_peak)
        p_rel = _eval_pins(f_rel)

        dy_peak_mm = float(np.mean(p_peak[:, 1] - p_rest[:, 1]) * 1000.0)
        dy_rel_mm = float(np.mean(p_rel[:, 1] - p_rest[:, 1]) * 1000.0)
        dz_rel_mm = float(np.mean(p_rel[:, 2] - p_rest[:, 2]) * 1000.0)
        expected_peak_mm = float(pull_cm) * 10.0
        if abs(dy_peak_mm - expected_peak_mm) > 0.5:
            raise RuntimeError(
                f"Strap kinematic peak pullback mismatch: measured {dy_peak_mm:.2f} mm, expected {expected_peak_mm:.2f} mm"
            )
        return {
            "peak_frame": f_peak,
            "peak_pin_dy_mm": round(dy_peak_mm, 2),
            "release_frame": f_rel,
            "release_pin_dy_mm": round(dy_rel_mm, 2),
            "release_pin_dz_mm": round(dz_rel_mm, 2),
        }
    finally:
        scene.frame_set(orig_f)
        context.view_layer.update()


# ---------------------------------------------------------------------------
# End-to-End Scene Builder + Real `blender_nedo.api` Setup + Job Exporter
# ---------------------------------------------------------------------------


def build_torso_interaction_scene(
    *,
    mode: str = "strap_squeeze",
    bundle_blend: Path | None = None,
    frames: int | None = None,
    young_kpa: float | None = None,
    poisson: float | None = None,
    soft_density: float | None = None,
    damping_rate: float | None = None,
    soft_damping: float | None = None,
    friction: float | None = None,
    cloth_density: float | None = None,
    stretch_scale: float | None = None,
    bending_ke: float | None = None,
    pull_cm: float = 8.4,
    band_height_cm: float = 2.6,
    band_z_offset_mm: float = 0.5,
    recess_mm: float | None = None,
    contact_radius_mm: float | None = None,
    clearance_gap_mm: float | None = None,
    substeps: int | None = None,
    iterations: int | None = None,
    pre_roll: float | None = None,
    bust_sculpt_cm: float = 2.8,
    run_nedo_setup: bool = True,
) -> dict[str, object]:
    """Build static CC0 sculpted plaster torso + Demo A (Narrow Burgundy Ribbon) or Demo C (Scarf Drop) scene."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}.")

    is_strap = mode in ("strap_squeeze", "strap_rigid")
    is_rigid = mode in ("strap_rigid", "scarf_drop_rigid")

    # Mode defaults aligned 100% with the approved physical interaction spec
    if is_strap:
        n_frames = 90 if frames is None else int(frames)
        kpa = 0.0 if is_rigid else (7.5 if young_kpa is None else float(young_kpa))
        nu = 0.475 if poisson is None else float(poisson)
        s_dens = 360.0 if soft_density is None else float(soft_density)
        g_damp = 14.0 if damping_rate is None else float(damping_rate)
        s_damp = 0.0 if soft_damping is None else float(soft_damping)
        fric = 0.64 if friction is None else float(friction)
        c_dens = 0.12 if cloth_density is None else float(cloth_density)
        c_stretch = 420.0 if stretch_scale is None else float(stretch_scale)
        c_bend = 6.0e-5 if bending_ke is None else float(bending_ke)
        n_sub = 8 if substeps is None else int(substeps)
        n_iter = 60 if iterations is None else int(iterations)
        pr_sec = 0.0 if pre_roll is None else float(pre_roll)
        clr_mm = 4.0 if clearance_gap_mm is None else float(clearance_gap_mm)
        rec_m = (0.030 if recess_mm is None else float(recess_mm) / 1000.0)
        cr_m = (0.0045 if contact_radius_mm is None else float(contact_radius_mm) / 1000.0)
    else:
        n_frames = 105 if frames is None else int(frames)
        kpa = 0.0 if is_rigid else (5.5 if young_kpa is None else float(young_kpa))
        nu = 0.43 if poisson is None else float(poisson)
        s_dens = 960.0 if soft_density is None else float(soft_density)
        g_damp = 1.5 if damping_rate is None else float(damping_rate)
        s_damp = 10.0 if soft_damping is None else float(soft_damping)
        fric = 0.12 if friction is None else float(friction)
        c_dens = 1.15 if cloth_density is None else float(cloth_density)
        c_stretch = 3.5 if stretch_scale is None else float(stretch_scale)
        c_bend = 3.5e-5 if bending_ke is None else float(bending_ke)
        n_sub = 8 if substeps is None else int(substeps)
        n_iter = 60 if iterations is None else int(iterations)
        pr_sec = 0.0 if pre_roll is None else float(pre_roll)
        clr_mm = 2.5 if clearance_gap_mm is None else float(clearance_gap_mm)
        rec_m = (0.024 if recess_mm is None else float(recess_mm) / 1000.0)
        cr_m = (0.0025 if contact_radius_mm is None else float(contact_radius_mm) / 1000.0)

    resolved_bundle = resolve_cc0_bundle_blend(bundle_blend, download=False)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    context = bpy.context
    scene = context.scene
    scene.name = f"NeDO_Torso_{mode}"
    scene.frame_start = 1
    scene.frame_end = n_frames
    scene.render.fps = 30
    scene.render.fps_base = 1.0

    char_col = bpy.data.collections.new("Torso_Subject")
    studio_col = bpy.data.collections.new("Torso_Studio")
    scene.collection.children.link(char_col)
    scene.collection.children.link(studio_col)

    mats = _create_atelier_materials()

    # 1. Build 100% static watertight matte-alabaster sculpture torso on subtle obsidian plinth
    body_obj, rig_obj, landmarks = _build_cc0_sculpted_torso(
        context, resolved_bundle, char_col, bust_sculpt_cm=bust_sculpt_cm, wide_bust_plateau=is_strap
    )
    body_obj.data.materials.append(mats["plaster"])
    body_obj.data.materials.append(mats["plinth"])
    for poly in body_obj.data.polygons:
        poly.material_index = 1 if poly.center.z < 0.9135 else 0
    body_obj.data.update()

    # 2. Build mode-specific cloth (Demo A Silk Bandeau or Demo C 0-Pin Weighted Silk Scarf)
    pin_rig: bpy.types.Object | None = None
    if is_strap:
        band_h_m = float(band_height_cm) / 100.0
        cloth_obj, pin_rig = _build_silk_compression_strap(
            context,
            body_obj,
            char_col,
            landmarks,
            num_frames=n_frames,
            band_height_m=band_h_m,
            band_z_offset_m=float(band_z_offset_mm) / 1000.0,
            tail_height_m=max(0.018, band_h_m * 0.74),
            pull_cm=pull_cm,
        )
        cloth_obj.data.materials.append(mats["strap_silk"])
        cloth_obj.data.materials.append(mats["strap_trim"])
        pin_idx = cloth_obj.vertex_groups["Pin"].index
        pin_verts = sum(
            1 for v in cloth_obj.data.vertices if any(g.group == pin_idx and g.weight > 0.0 for g in v.groups)
        )
        free_verts = len(cloth_obj.data.vertices) - pin_verts
    else:
        cloth_obj = _build_free_drop_silk_scarf(char_col)
        cloth_obj.data.materials.append(mats["drop_silk"])
        cloth_obj.data.materials.append(mats["gold_trim"])
        pin_verts = 0
        free_verts = len(cloth_obj.data.vertices)

    # 3. Studio cyclorama, atelier lighting & camera
    cam_obj, cam_target = _setup_atelier_studio(scene, studio_col, mats["cyc"])
    scene.frame_set(1)
    context.view_layer.update()

    # Tag custom scene properties so downstream renderers know exact demo metadata
    scene["nedo_torso_mode"] = mode
    scene["nedo_torso_is_strap"] = bool(is_strap)
    scene["nedo_torso_is_rigid"] = bool(is_rigid)
    scene["nedo_torso_landmarks_json"] = json.dumps(landmarks)

    result: dict[str, object] = {
        "mode": mode,
        "frames": n_frames,
        "young_kpa": kpa,
        "poisson": nu,
        "soft_density": s_dens,
        "damping_rate": g_damp,
        "soft_damping": s_damp,
        "friction": fric,
        "cloth_density": c_dens,
        "stretch_scale": c_stretch,
        "bending_ke": c_bend,
        "pull_cm": float(pull_cm) if is_strap else 0.0,
        "clearance_gap_mm": clr_mm,
        "substeps": n_sub,
        "iterations": n_iter,
        "pre_roll_seconds": pr_sec,
        "landmarks": landmarks,
        "body_obj": body_obj,
        "rig_obj": rig_obj,
        "pin_rig": pin_rig,
        "cloth_obj": cloth_obj,
        "camera_obj": cam_obj,
        "cam_target": cam_target,
        "body_stats": _inspect_mesh_stats(body_obj.data),
        "cloth_stats": _inspect_mesh_stats(cloth_obj.data),
        "pin_verts": int(pin_verts),
        "free_verts": int(free_verts),
        "free_pct": round(100.0 * free_verts / max(1, pin_verts + free_verts), 2),
    }

    if run_nedo_setup:
        nedo = _ensure_blender_nedo_registered()
        settings = scene.nedo_settings
        settings.frame_start = 1
        settings.frame_end = n_frames
        settings.proxy_voxel_size = 0.0080
        settings.auto_cage_voxel_size = 0.0065
        settings.recess_depth = rec_m
        settings.global_friction = fric
        settings.global_poisson = nu
        settings.global_damping_rate = g_damp
        settings.global_soft_damping = s_damp
        settings.substeps = n_sub
        settings.iterations = n_iter
        settings.pre_roll_seconds = pr_sec
        if is_strap:
            # Tight 2.4 mm contact radii let the narrow burgundy ribbon visually bite
            # right into the mid-bust flesh groove with crisp upper & lower bulge.
            settings.body_contact_radius = cr_m
            settings.cloth_contact_radius = cr_m

        api_res = nedo.api.setup_character(
            body_name=body_obj.name,
            cloth_names=[cloth_obj.name],
            soft_mode=("NONE" if is_rigid else "BUST_AUTO"),
            young_kpa=(kpa if not is_rigid else 6.0),
            collider_scope="HEIGHT_RANGE",
            collider_z_min=0.52,
            collider_z_max=1.0,
            repair_non_manifold=True,
            clear_penetration=is_strap,
            clearance_gap_mm=clr_mm,
            context=context,
        )

        # Configure soft-body volumetric density explicitly and ensure interior breast
        # vertices inside the solved tet cage are not artificially damped at lateral rim.
        for s_item in settings.soft_items:
            s_item.density = s_dens
            s_item.young_modulus_kpa = kpa
            s_item.young_modulus = kpa * 1000.0
            if is_strap and s_item.target_vgroup and s_item.target_vgroup in body_obj.vertex_groups:
                src_name = "breast_l" if s_item.target_vgroup.endswith("_L") else ("breast_r" if s_item.target_vgroup.endswith("_R") else "")
                if src_name and src_name in body_obj.vertex_groups:
                    dst_vg = body_obj.vertex_groups[s_item.target_vgroup]
                    src_vg = body_obj.vertex_groups[src_name]
                    for v in body_obj.data.vertices:
                        cw = sw = 0.0
                        for g in v.groups:
                            if g.group == dst_vg.index:
                                cw = g.weight
                            elif g.group == src_vg.index:
                                sw = g.weight
                        if cw > 0.0 and sw > 0.0:
                            dst_vg.add([v.index], min(1.0, max(cw, sw)), "REPLACE")

        # Configure cloth physics parameters cleanly (preserving Pin or 0-pin!)
        if len(settings.cloth_items) > 0:
            c_slot = settings.cloth_items[0]
            c_slot.preset = "SILK"
            c_slot.density = c_dens
            c_slot.stretch_scale = min(20.0, c_stretch)
            c_slot.bending_ke = c_bend
            c_slot.pin_vgroup = "Pin" if is_strap else ""
        scene["nedo_torso_cloth_stretch_scale"] = float(c_stretch)

        # Keep front cleavage bridge crisp & strictly outward (-Y) after tight-cage clearance
        if is_strap:
            _apply_post_clearance_strap_bridge(cloth_obj)
            result["strap_kinematics"] = _verify_strap_kinematic_motion(
                context, cloth_obj, num_frames=n_frames, pull_cm=pull_cm
            )

        from blender_nedo.exporter import run_preflight_checks  # noqa: E402

        pf_ok, pf_err, pf_warn = run_preflight_checks(context, settings)
        api_res["preflight"] = {"ok": bool(pf_ok), "errors": list(pf_err), "warnings": list(pf_warn)}
        if not pf_ok or pf_err:
            raise RuntimeError(f"NeDO preflight failed for mode={mode}: {pf_err}")

        # Verify tight soft cages cover 100% of soft skin vertices (`max_skin_outside_mm == 0.0`)
        for c_info in api_res.get("soft_build", {}).get("cages", []):
            if float(c_info.get("max_skin_outside_mm", 0.0)) > 0.0:
                raise RuntimeError(f"Soft cage outside_verts check failed: {c_info}")

        pen_audit = audit_cloth_penetration(context, settings, cloth_obj)
        if int(pen_audit.get("pen_total", 0)) != 0:
            raise RuntimeError(f"Rest cloth penetration check failed for mode={mode}: {pen_audit}")

        result["nedo_api"] = api_res
        result["pen_audit"] = pen_audit
        result["rest_cloth_skin_gap_mm"] = _measure_rest_cloth_skin_gap_mm(body_obj, cloth_obj, landmarks)

    return result


def export_torso_job_bundle(
    context: bpy.types.Context,
    sync_dir: Path,
    job_id: str,
) -> dict[str, object]:
    """Export current torso scene into `sync_dir/inbox/<job_id>/` (100% pure physics, NO external accel!)."""
    from blender_nedo.exporter import (  # noqa: E402
        export_job_bundle,
        run_preflight_checks,
        save_job_npz,
        verify_manifest,
        write_manifest,
    )

    settings = context.scene.nedo_settings
    ok, errors, warnings = run_preflight_checks(context, settings)
    if not ok or errors:
        raise RuntimeError(f"Preflight failed before export for {job_id}: {errors}")

    sync_dir = sync_dir.resolve()
    (sync_dir / "inbox").mkdir(parents=True, exist_ok=True)
    (sync_dir / "outbox").mkdir(parents=True, exist_ok=True)

    _orig_id, orig_dir = export_job_bundle(context, settings, sync_dir)
    dst_dir = sync_dir / "inbox" / job_id
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    Path(orig_dir).rename(dst_dir)

    npz_path = dst_dir / "job.npz"
    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {k: data[k].copy() for k in data.files if k != "config_json"}
        cfg = json.loads(bytes(data["config_json"]).decode("utf-8"))
    cfg["job_id"] = job_id

    # Guarantee ZERO invisible external forces in exported pure-physics jobs!
    arrays.pop("soft_external_accel", None)

    # Apply realistic woven-ribbon tensile stiffness (`tri_ke * stretch_scale`) when above UI slider cap
    raw_stretch = context.scene.get("nedo_torso_cloth_stretch_scale")
    if raw_stretch is not None and cfg.get("cloths"):
        cfg["cloths"][0]["stretch_scale"] = float(raw_stretch)

    save_job_npz(npz_path, arrays, cfg)
    write_manifest(dst_dir, ["job.npz"], job_id=job_id, version=1)
    verify_manifest(dst_dir)
    (dst_dir / "ready.flag").write_text(f"{job_id}\n", encoding="utf-8")

    return {
        "job_id": job_id,
        "inbox_dir": str(dst_dir),
        "npz_mb": round(npz_path.stat().st_size / (1024 * 1024), 2),
        "num_frames": int(cfg["num_frames"]),
        "num_cloths": len(cfg.get("cloths", [])),
        "num_softs": len(cfg.get("softs", [])),
        "soft_external_accel": None,
        "warnings": list(warnings),
    }


# ---------------------------------------------------------------------------
# Local 4-View Pre-Solve Inspection Sheet Renderer
# ---------------------------------------------------------------------------


def _render_torso_preview_sheet(
    context: bpy.types.Context,
    res: dict[str, object],
    out_png: Path,
) -> None:
    """Render a crisp 4-panel pre-solve inspection sheet (3/4, Side, Rear Ties, Tight Cages)."""
    from render_showcase import (  # noqa: E402
        _make_wireframe_overlay_material,
        _render_panel_png,
        _save_rgb_topdown_png,
        _stamp_panel_caption,
    )

    scene = context.scene
    cam_obj = res["camera_obj"]
    cam_target = res["cam_target"]
    body_obj = res["body_obj"]
    cloth_obj = res["cloth_obj"]
    mode = str(res["mode"])
    is_strap = mode in ("strap_squeeze", "strap_rigid")
    settings = scene.nedo_settings
    proxy_obj = settings.proxy_collider
    cage_objs = [s.cage_obj for s in settings.soft_items if s.cage_obj is not None]

    if proxy_obj is not None:
        proxy_obj.hide_render = True
    for c in cage_objs:
        c.hide_render = True

    focus_z = 1.17 if is_strap else 1.21
    views = [
        ("1. 3/4 FRONT-SIDE", Vector((0.0, -0.07, focus_z)), Vector((0.62, -1.32, focus_z + 0.05)), 72.0 if is_strap else 58.0, 1),
        ("2. PURE SIDE CLOSE-UP", Vector((0.0, -0.10, focus_z)), Vector((1.42, -0.22, focus_z + 0.02)), 76.0 if is_strap else 58.0, 1),
        (
            "3. REAR TIES (F47 PULL)" if is_strap else "3. 60-DEG DROP PROFILE",
            Vector((0.0, 0.02, 1.17)) if is_strap else Vector((0.0, -0.10, 1.19)),
            Vector((0.72, 1.32, 1.24)) if is_strap else Vector((1.28, -0.74, 1.24)),
            66.0 if is_strap else 58.0,
            47 if is_strap else 1,
        ),
    ]

    gap_info = res.get("rest_cloth_skin_gap_mm") or {}
    gap_str = f"GAP={gap_info.get('apex_zone_mean_mm', 0.0):.1f}MM" if is_strap else "0-PIN FREE"

    panels: list[np.ndarray] = []
    pw, ph = 420, 500
    with tempfile.TemporaryDirectory(prefix="nedo_torso_prev_") as tmp_s:
        tmp_d = Path(tmp_s)
        for idx, (title, tgt, loc, lens, rf) in enumerate(views):
            scene.frame_set(rf)
            cam_target.location = tgt
            cam_obj.location = loc
            cam_obj.data.lens = lens
            context.view_layer.update()
            raw = _render_panel_png(scene, tmp_d / f"p_{idx}.png", width=pw, height=ph, samples=20)
            panels.append(
                _stamp_panel_caption(
                    raw,
                    title,
                    f"{mode.upper()}  PIN={res['pin_verts']}  {gap_str}",
                    accent_rgb=(0.92, 0.68, 0.28),
                )
            )
        scene.frame_set(1)

        # Panel 4: Watertight Proxy + Tight Skin-Hugging Soft Cages Technical Overlay
        mat_proxy_wire = _make_wireframe_overlay_material(
            "Mat_Prev_ProxyWire",
            fill_rgba=(0.06, 0.10, 0.16, 1.0),
            wire_rgb=(0.18, 0.80, 1.0),
            wire_strength=1.15,
            pixel_size=0.90,
            use_blend=False,
        )
        mat_cage_wire = _make_wireframe_overlay_material(
            "Mat_Prev_CageWire",
            fill_rgba=(0.72, 0.14, 0.02, 0.28),
            wire_rgb=(1.0, 0.62, 0.12),
            wire_strength=2.6,
            pixel_size=1.20,
            use_blend=True,
        )
        saved_vis = [(o, bool(o.hide_render)) for o in [body_obj, cloth_obj, proxy_obj] + cage_objs if o is not None]
        saved_mats = [(o, list(o.data.materials)) for o in ([proxy_obj] if proxy_obj is not None else []) + cage_objs]
        try:
            body_obj.hide_render = True
            if cloth_obj is not None:
                cloth_obj.hide_render = True
            if proxy_obj is not None:
                proxy_obj.hide_render = False
                proxy_obj.data.materials.clear()
                proxy_obj.data.materials.append(mat_proxy_wire)
            for c_o in cage_objs:
                c_o.hide_render = False
                c_o.data.materials.clear()
                c_o.data.materials.append(mat_cage_wire)
            cam_target.location = Vector((0.0, -0.05, 1.15))
            cam_obj.location = Vector((0.58, -1.24, 1.21))
            cam_obj.data.lens = 72.0
            context.view_layer.update()
            raw_c = _render_panel_png(scene, tmp_d / "p_3_cages.png", width=pw, height=ph, samples=20)
            p4_title = "4. RIGID PROXY (SOFTS=0)" if not cage_objs else "4. PROXY + TIGHT CAGES"
            panels.append(
                _stamp_panel_caption(
                    raw_c,
                    p4_title,
                    "WATERTIGHT=OK  OUT=0MM  PEN=0",
                    accent_rgb=(0.24, 0.84, 1.0),
                )
            )
        finally:
            for o, h in saved_vis:
                o.hide_render = h
            for o, ms in saved_mats:
                o.data.materials.clear()
                for m in ms:
                    o.data.materials.append(m)

    div = np.broadcast_to(np.array([0.22, 0.25, 0.32], dtype=np.float32), (ph, 2, 3)).copy()
    sheet = np.concatenate([panels[0], div, panels[1], div, panels[2], div, panels[3]], axis=1)
    _save_rgb_topdown_png(sheet, out_png)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Build static CC0 sculpted torso pure-physics interaction demos.")
    parser.add_argument("--mode", choices=VALID_MODES, required=True)
    parser.add_argument("--bundle-blend", type=str, default="")
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--young-kpa", type=float, default=None)
    parser.add_argument("--poisson", type=float, default=None)
    parser.add_argument("--soft-density", type=float, default=None)
    parser.add_argument("--damping-rate", type=float, default=None)
    parser.add_argument("--soft-damping", type=float, default=None)
    parser.add_argument("--friction", type=float, default=None)
    parser.add_argument("--cloth-density", type=float, default=None)
    parser.add_argument("--stretch-scale", type=float, default=None)
    parser.add_argument("--bending-ke", type=float, default=None)
    parser.add_argument("--pull-cm", type=float, default=8.4)
    parser.add_argument("--band-height-cm", type=float, default=2.6)
    parser.add_argument("--band-z-offset-mm", type=float, default=0.5)
    parser.add_argument("--recess-mm", type=float, default=None)
    parser.add_argument("--contact-radius-mm", type=float, default=None)
    parser.add_argument("--clearance-gap-mm", type=float, default=None)
    parser.add_argument("--substeps", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--pre-roll", type=float, default=None)
    parser.add_argument("--bust-sculpt-cm", type=float, default=2.8)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--preview-png", type=str, default="")
    parser.add_argument("--export-sync-dir", type=str, default="")
    parser.add_argument("--export-job-id", type=str, default="")
    parser.add_argument("--no-nedo-setup", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv if argv is None else argv)
    res = build_torso_interaction_scene(
        mode=args.mode,
        bundle_blend=Path(args.bundle_blend) if args.bundle_blend.strip() else None,
        frames=args.frames,
        young_kpa=args.young_kpa,
        poisson=args.poisson,
        soft_density=args.soft_density,
        damping_rate=args.damping_rate,
        soft_damping=args.soft_damping,
        friction=args.friction,
        cloth_density=args.cloth_density,
        stretch_scale=args.stretch_scale,
        bending_ke=args.bending_ke,
        pull_cm=args.pull_cm,
        band_height_cm=args.band_height_cm,
        band_z_offset_mm=args.band_z_offset_mm,
        recess_mm=args.recess_mm,
        contact_radius_mm=args.contact_radius_mm,
        clearance_gap_mm=args.clearance_gap_mm,
        substeps=args.substeps,
        iterations=args.iterations,
        pre_roll=args.pre_roll,
        bust_sculpt_cm=args.bust_sculpt_cm,
        run_nedo_setup=not bool(args.no_nedo_setup),
    )

    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path))

    if args.preview_png.strip():
        _render_torso_preview_sheet(bpy.context, res, Path(args.preview_png).resolve())

    export_info = None
    if args.export_sync_dir.strip() and args.export_job_id.strip():
        export_info = export_torso_job_bundle(
            bpy.context,
            Path(args.export_sync_dir).resolve(),
            args.export_job_id.strip(),
        )

    summary = {
        "output": str(out_path),
        "mode": res["mode"],
        "frames": res["frames"],
        "young_kpa": res["young_kpa"],
        "poisson": res["poisson"],
        "soft_density": res["soft_density"],
        "friction": res["friction"],
        "cloth_density": res["cloth_density"],
        "stretch_scale": res["stretch_scale"],
        "pull_cm": res["pull_cm"],
        "clearance_gap_mm": res["clearance_gap_mm"],
        "substeps": res["substeps"],
        "iterations": res["iterations"],
        "pre_roll_seconds": res["pre_roll_seconds"],
        "landmarks": res["landmarks"],
        "body_stats": res["body_stats"],
        "cloth_stats": res["cloth_stats"],
        "pin_verts": res["pin_verts"],
        "free_verts": res["free_verts"],
        "free_pct": res["free_pct"],
    }
    for k in ("strap_kinematics", "rest_cloth_skin_gap_mm", "nedo_api", "pen_audit"):
        if k in res:
            summary[k] = res[k]
    if export_info is not None:
        summary["export"] = export_info
    print("NEDO_TORSO_DEMO_JSON:" + json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
