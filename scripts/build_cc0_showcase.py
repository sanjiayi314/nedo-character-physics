# SPDX-License-Identifier: Apache-2.0
"""CC0 Realistic Female + Sliding Backless Turtleneck Sweater Showcase Builder.

Loads Blender Studio's official CC0 1.0 Public Domain human base mesh
(`GEO-body_female_realistic` at Multires level 1 + `.eye.L`/`.eye.R` from
`human-base-meshes-bundle-v1.4.1.zip`), rigs it with a clean 24-bone humanoid
deform skeleton, tailors a boundary-conforming all-quad **Backless Turtleneck
Rib-Knit Sweater** (or optional silk halter **Duduo**) engineered specifically
to demonstrate genuine two-way Soft-Body <-> Cloth sliding interaction:
- Smooth curved open back & open side-boob cutouts (zero stair-stepping!)
- Free hanging front drape curtain bridging smoothly across the cleavage & underbust
- Low sliding friction (`0.05`) + supple `4.5 kPa` soft tissue + 90-frame
  sway / bounce / arm-hug / torso-twist choreography
- Runs `blender_nedo.api.setup_character` end-to-end with zero preflight errors.

Usage (Blender 4.2+ / 5.4+ headless):
    blender -b --factory-startup --python-exit-code 1 --python scripts/build_cc0_showcase.py -- \
        --output m4_multimodel_test/cc0_sweater_showcase.blend
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
import urllib.request
import zipfile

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

from generate_demo_character import (  # noqa: E402
    _apply_world_bone_rot,
    _build_studio_cyclorama,
    _ensure_blender_nedo_registered,
    _get_or_init_node_tree,
    _inspect_mesh_stats,
    _key_all_bones,
    _point_to_segment_dist_np,
    _reset_pose,
    _set_input_if_present,
    _setup_studio_lighting_and_camera,
    _smooth_weight_matrix,
    _smoothstep_np,
    _solve_2bone_ik_world,
    audit_cloth_penetration,
)

CC0_BUNDLE_URL = (
    "https://download.blender.org/demo/asset-bundles/human-base-meshes/"
    "human-base-meshes-bundle-v1.4.1.zip"
)
DEFAULT_LOCAL_BUNDLE = (
    _REPO_ROOT
    / "m4_multimodel_test"
    / "cc0_base"
    / "extracted"
    / "human-base-meshes-bundle-v1.4.1"
    / "human_base_meshes_bundle.blend"
)


# ---------------------------------------------------------------------------
# Exact 24-bone anatomical rig matched to recentered `GEO-body_female_realistic`
# ---------------------------------------------------------------------------

_CC0_BONE_SPECS: list[tuple[str, str | None, tuple[float, float, float], tuple[float, float, float]]] = [
    ("pelvis", None, (0.0, 0.000, 0.855), (0.0, 0.000, 0.960)),
    ("spine_01", "pelvis", (0.0, 0.000, 0.960), (0.0, -0.014, 1.068)),
    ("spine_02", "spine_01", (0.0, -0.014, 1.068), (0.0, -0.016, 1.186)),
    ("spine_03", "spine_02", (0.0, -0.016, 1.186), (0.0, -0.012, 1.335)),
    ("neck_01", "spine_03", (0.0, -0.012, 1.335), (0.0, -0.025, 1.430)),
    ("head", "neck_01", (0.0, -0.025, 1.430), (0.0, -0.045, 1.630)),
    # Arms aligned strictly along measured A-pose centerline
    ("clavicle_l", "spine_03", (0.025, -0.018, 1.300), (0.158, 0.002, 1.272)),
    ("upperarm_l", "clavicle_l", (0.158, 0.002, 1.272), (0.268, 0.018, 1.020)),
    ("lowerarm_l", "upperarm_l", (0.268, 0.018, 1.020), (0.356, -0.058, 0.822)),
    ("hand_l", "lowerarm_l", (0.356, -0.058, 0.822), (0.415, -0.082, 0.722)),
    ("clavicle_r", "spine_03", (-0.025, -0.018, 1.300), (-0.158, 0.002, 1.272)),
    ("upperarm_r", "clavicle_r", (-0.158, 0.002, 1.272), (-0.268, 0.018, 1.020)),
    ("lowerarm_r", "upperarm_r", (-0.268, 0.018, 1.020), (-0.356, -0.058, 0.822)),
    ("hand_r", "lowerarm_r", (-0.356, -0.058, 0.822), (-0.415, -0.082, 0.722)),
    # Legs aligned along measured thigh/knee/ankle/foot centerline
    ("thigh_l", "pelvis", (0.104, -0.016, 0.860), (0.109, 0.007, 0.455)),
    ("calf_l", "thigh_l", (0.109, 0.007, 0.455), (0.123, 0.031, 0.082)),
    ("foot_l", "calf_l", (0.123, 0.031, 0.082), (0.155, -0.105, 0.020)),
    ("thigh_r", "pelvis", (-0.104, -0.016, 0.860), (-0.109, 0.007, 0.455)),
    ("calf_r", "thigh_r", (-0.109, 0.007, 0.455), (-0.123, 0.031, 0.082)),
    ("foot_r", "calf_r", (-0.123, 0.031, 0.082), (-0.155, -0.105, 0.020)),
    # Anatomical soft-tissue reference bones
    ("breast_l", "spine_03", (0.082, -0.102, 1.192), (0.086, -0.190, 1.176)),
    ("breast_r", "spine_03", (-0.082, -0.102, 1.192), (-0.086, -0.190, 1.176)),
    ("glute_l", "pelvis", (0.084, 0.020, 0.855), (0.088, 0.115, 0.850)),
    ("glute_r", "pelvis", (-0.084, 0.020, 0.855), (-0.088, 0.115, 0.850)),
]

_STRUCTURAL_BONES: tuple[str, ...] = tuple(
    name for name, _, _, _ in _CC0_BONE_SPECS if not name.startswith(("breast_", "glute_"))
)


# ---------------------------------------------------------------------------
# Bundle resolution & CC0 mesh loading (Multires level 1 -> 42k silky sculpt)
# ---------------------------------------------------------------------------


def resolve_cc0_bundle_blend(bundle_path: Path | None = None, *, download: bool = False) -> Path:
    """Locate (or optionally download) Blender Studio's CC0 human base meshes `.blend`."""
    candidates: list[Path] = []
    if bundle_path is not None:
        candidates.append(bundle_path.resolve())
    candidates.append(DEFAULT_LOCAL_BUNDLE)

    for c in candidates:
        if c.is_file():
            return c

    if not download:
        raise FileNotFoundError(
            f"CC0 human base mesh bundle not found at {candidates[0]}. "
            f"Pass --download to fetch official Blender Studio CC0 bundle from {CC0_BUNDLE_URL} "
            "or pass --bundle-blend <path>."
        )

    cache_root = _REPO_ROOT / "m4_multimodel_test" / "cc0_base"
    cache_root.mkdir(parents=True, exist_ok=True)
    zip_path = cache_root / "human-base-meshes-bundle-v1.4.1.zip"
    if not zip_path.is_file():
        print(f"[cc0] Downloading official Blender Studio CC0 bundle -> {zip_path}", flush=True)
        urllib.request.urlretrieve(CC0_BUNDLE_URL, str(zip_path))

    extract_dir = cache_root / "extracted"
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    for found in extract_dir.rglob("human_base_meshes_bundle.blend"):
        return found.resolve()
    raise FileNotFoundError(f"human_base_meshes_bundle.blend not found after extracting {zip_path}")


def _append_cc0_female(
    context: bpy.types.Context,
    bundle_blend: Path,
    collection: bpy.types.Collection,
    *,
    multires_level: int = 1,
    bust_sculpt_cm: float = 2.8,
) -> tuple[bpy.types.Object, list[bpy.types.Object], dict[str, list[float]]]:
    """Append `GEO-body_female_realistic` + eyes, bake Multires level 1, recenter, and sculpt natural soft volume."""
    target_names = [
        "GEO-body_female_realistic",
        "GEO-body_female_realistic.eye.L",
        "GEO-body_female_realistic.eye.R",
    ]
    with bpy.data.libraries.load(str(bundle_blend), link=False) as (data_from, data_to):
        data_to.objects = [n for n in target_names if n in data_from.objects]

    body_obj = None
    eye_objs: list[bpy.types.Object] = []
    for obj in data_to.objects:
        if obj is None:
            continue
        collection.objects.link(obj)
        if obj.name.startswith("GEO-body_female_realistic.eye"):
            eye_objs.append(obj)
        elif obj.name.startswith("GEO-body_female_realistic"):
            body_obj = obj

    if body_obj is None:
        raise RuntimeError(f"Failed to append GEO-body_female_realistic from {bundle_blend}")

    # Capture true world matrices (including parent transforms!) BEFORE unparenting or clearing modifiers
    context.view_layer.update()
    mw_b = body_obj.matrix_world.copy()
    eye_mws: dict[int, object] = {id(eo): eo.matrix_world.copy() for eo in eye_objs}
    body_obj.parent = None
    for eo in eye_objs:
        eo.parent = None
        eo.delta_location = Vector((0.0, 0.0, 0.0))
        eo.delta_rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
        eo.delta_scale = Vector((1.0, 1.0, 1.0))

    # Bake official Blender Studio Multires sculpt at requested level (level 1 = 42,342 silky quads,
    # giving ~200+ soft-body vertices per breast; level 0 = 10,582 verts for lightweight WebGL export)
    mr = next((m for m in body_obj.modifiers if m.type == "MULTIRES"), None)
    if mr is not None and int(multires_level) > 0:
        lvl = max(0, min(int(multires_level), int(mr.total_levels)))
        mr.levels = lvl
        mr.render_levels = lvl
        mr.sculpt_levels = lvl
        context.view_layer.update()
        dg = context.evaluated_depsgraph_get()
        ev = body_obj.evaluated_get(dg)
        new_mesh = bpy.data.meshes.new_from_object(ev)
        old_mesh = body_obj.data
        body_obj.modifiers.clear()
        body_obj.data = new_mesh
        if old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)
    else:
        body_obj.modifiers.clear()

    for eo in eye_objs:
        eo.modifiers.clear()

    # Bake pre-captured object world transform into vertex coordinates and recenter (X=0, Z_min=0)
    raw_pts = np.array([list(mw_b @ v.co) for v in body_obj.data.vertices], dtype=np.float64)
    cx = 0.5 * (float(raw_pts[:, 0].min()) + float(raw_pts[:, 0].max()))
    z0 = float(raw_pts[:, 2].min())
    shift = Vector((-cx, 0.0, -z0))
    raw_pts[:, 0] -= cx
    raw_pts[:, 2] -= z0

    # Broad, natural anatomical teardrop bust fullness (silky smooth over 42k mesh)
    extra_fwd = max(0.0, float(bust_sculpt_cm) / 100.0)
    if extra_fwd > 1.0e-4:
        x = raw_pts[:, 0]
        y = raw_pts[:, 1]
        z = raw_pts[:, 2]
        disp_x = np.zeros_like(x)
        disp_y = np.zeros_like(y)
        disp_z = np.zeros_like(z)
        for side in (1.0, -1.0):
            bx = side * 0.086
            by = -0.130
            bz = 1.184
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
            for _ in range(3):
                for lam in (0.35, -0.36):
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

    body_obj.name = "Showcase_Body"
    body_obj.data.name = "Showcase_Body_Mesh"
    body_obj.location = Vector((0.0, 0.0, 0.0))
    body_obj.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    body_obj.scale = Vector((1.0, 1.0, 1.0))
    body_obj.data.vertices.foreach_set("co", raw_pts.astype(np.float32).ravel())
    body_obj.data.polygons.foreach_set("use_smooth", [True] * len(body_obj.data.polygons))
    body_obj.data.materials.clear()
    body_obj.data.update()

    for eo in eye_objs:
        mw_e = eye_mws[id(eo)]
        epts = np.array([list((mw_e @ v.co) + shift) for v in eo.data.vertices], dtype=np.float32)
        eo.location = Vector((0.0, 0.0, 0.0))
        eo.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
        eo.scale = Vector((1.0, 1.0, 1.0))
        eo.data.vertices.foreach_set("co", epts.ravel())
        eo.data.polygons.foreach_set("use_smooth", [True] * len(eo.data.polygons))
        eo.data.materials.clear()
        eo.data.update()
        eo.name = "Showcase_Eye_L" if ".L" in eo.name else "Showcase_Eye_R"

    landmarks: dict[str, list[float]] = {}
    for side, key in ((1.0, "bust_l_apex"), (-1.0, "bust_r_apex")):
        m = (
            (raw_pts[:, 0] * side > 0.020)
            & (raw_pts[:, 0] * side < 0.145)
            & (raw_pts[:, 2] > 1.09)
            & (raw_pts[:, 2] < 1.29)
            & (raw_pts[:, 1] < -0.10)
        )
        sub = raw_pts[m]
        best = sub[int(np.argmin(sub[:, 1]))]
        landmarks[key] = [round(float(c), 4) for c in best]

    return body_obj, eye_objs, landmarks


# ---------------------------------------------------------------------------
# Soft Layered Editorial Studio Updo Hair (`Showcase_Hair`)
# ---------------------------------------------------------------------------


def _build_editorial_hair(
    body_obj: bpy.types.Object,
    rig_obj: bpy.types.Object,
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    """Build soft volumetric center-parted hair + textured updo bun (matte silky, never swim-cap!)."""
    bm_b = bmesh.new()
    bm_b.from_mesh(body_obj.data)
    bmesh.ops.triangulate(bm_b, faces=bm_b.faces)
    bvh = BVHTree.FromBMesh(bm_b)
    bm_b.free()

    head_c = Vector((0.0, -0.056, 1.535))
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # 1. Fuller layered scalp shell with natural center-parted curtain bangs sweeping past temples
    n_u = 48
    n_v = 22
    v_grid: list[list[bmesh.types.BMVert]] = []
    for iv in range(n_v):
        t = iv / float(n_v - 1)
        ring: list[bmesh.types.BMVert] = []
        for iu in range(n_u):
            az = 2.0 * math.pi * (iu / float(n_u))  # 0=+X, pi/2=+Y(back), -pi/2=-Y(front)
            ca = math.cos(az)
            sa = math.sin(az)
            front_fac = max(0.0, -sa)
            back_fac = max(0.0, sa)
            side_fac = abs(ca)
            # Sleek pulled-back editorial updo hairline (tight at temples/sides, zero mushroom puff!)
            curtain_sweep = 0.08 * math.exp(-(((abs(ca) - 0.48) / 0.25) ** 2)) * front_fac
            part_notch = -0.06 * math.exp(-((ca / 0.14) ** 2)) * front_fac
            theta_max = (
                math.radians(64.0) * (front_fac ** 1.4)
                + math.radians(84.0) * (side_fac ** 1.6)
                + math.radians(114.0) * (back_fac ** 1.3)
            ) / max(front_fac ** 1.4 + side_fac ** 1.6 + back_fac ** 1.3, 1.0e-6) + curtain_sweep + part_notch

            theta = max(0.04, t * theta_max)
            d = Vector((math.sin(theta) * ca, math.sin(theta) * sa, math.cos(theta))).normalized()
            hit, _, _, _ = bvh.ray_cast(head_c + d * 0.25, -d, 0.24)
            # Sleek pulled-back crown loft (6..11 mm, smooth swept strands, zero helmet bulge)
            center_part_groove = -0.0025 * math.exp(-((ca / 0.12) ** 2)) * (1.0 - back_fac * 0.7)
            strands = (
                0.0014 * math.sin(az * 22.0 + t * 1.8)
                + 0.0008 * math.cos(az * 37.0 - t * 2.5)
            ) * math.sin(t * math.pi)
            vol = 0.0065 + 0.0045 * math.sin(t * math.pi * 0.85) + center_part_groove + strands
            if hit is not None:
                pt = hit + d * max(0.0025, vol)
            else:
                pt = head_c + d * (0.105 + max(0.0025, vol))
            if t > 0.84 and hit is not None:
                blend = (t - 0.84) / 0.16
                pt = pt.lerp(hit + d * 0.0020, blend * 0.75)
            ring.append(bm.verts.new(pt))
        v_grid.append(ring)

    hit_top, _, _, _ = bvh.ray_cast(head_c + Vector((0.0, 0.0, 0.25)), Vector((0.0, 0.0, -1.0)), 0.24)
    v_crown = bm.verts.new((hit_top if hit_top else head_c + Vector((0, 0, 0.11))) + Vector((0, 0, 0.017)))
    for iu in range(n_u):
        iun = (iu + 1) % n_u
        f = bm.faces.new((v_crown, v_grid[0][iu], v_grid[0][iun]))
        for lp in f.loops:
            lp[uv_layer].uv = (iu / float(n_u), 0.0)
    for iv in range(n_v - 1):
        v0, v1 = iv / float(n_v - 1), (iv + 1) / float(n_v - 1)
        for iu in range(n_u):
            iun = (iu + 1) % n_u
            u0, u1 = iu / float(n_u), (iu + 1) / float(n_u)
            f = bm.faces.new((v_grid[iv][iu], v_grid[iv + 1][iu], v_grid[iv + 1][iun], v_grid[iv][iun]))
            for lp, uv_c in zip(f.loops, ((u0, v0), (u0, v1), (u1, v1), (u1, v0))):
                lp[uv_layer].uv = uv_c

    # 2. Sculpted twisted high-fashion chignon bun (high on crown so open back & turtleneck stay unobstructed!)
    bun_c = Vector((0.0, 0.048, 1.565))
    b_u, b_v = 32, 16
    b_rings: list[list[bmesh.types.BMVert]] = []
    for iv in range(1, b_v):
        phi = -0.5 * math.pi + math.pi * (iv / float(b_v))
        cp, sp = math.cos(phi), math.sin(phi)
        r_ring: list[bmesh.types.BMVert] = []
        for iu in range(b_u):
            th = 2.0 * math.pi * (iu / float(b_u))
            swirl = 1.0 + 0.075 * math.sin(th * 5.0 + phi * 5.0) + 0.03 * math.cos(th * 11.0)
            pt = bun_c + Vector((
                0.062 * cp * math.cos(th) * swirl,
                0.052 * cp * math.sin(th) * swirl,
                0.055 * sp * swirl,
            ))
            r_ring.append(bm.verts.new(pt))
        b_rings.append(r_ring)
    vb_bot = bm.verts.new(bun_c + Vector((0, 0, -0.054)))
    vb_top = bm.verts.new(bun_c + Vector((0, 0, 0.054)))
    for iv in range(len(b_rings) - 1):
        v0, v1 = iv / float(len(b_rings)), (iv + 1) / float(len(b_rings))
        for iu in range(b_u):
            iun = (iu + 1) % b_u
            u0, u1 = iu / float(b_u), (iu + 1) / float(b_u)
            f = bm.faces.new((b_rings[iv][iu], b_rings[iv][iun], b_rings[iv + 1][iun], b_rings[iv + 1][iu]))
            for lp, uv_c in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                lp[uv_layer].uv = uv_c
    for iu in range(b_u):
        iun = (iu + 1) % b_u
        bm.faces.new((b_rings[0][iun], b_rings[0][iu], vb_bot))
        bm.faces.new((b_rings[-1][iu], b_rings[-1][iun], vb_top))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Showcase_Hair_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()

    hair_obj = bpy.data.objects.new("Showcase_Hair", mesh)
    collection.objects.link(hair_obj)
    vg = hair_obj.vertex_groups.new(name="head")
    vg.add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    arm = hair_obj.modifiers.new("Armature", "ARMATURE")
    arm.object = rig_obj
    arm.use_vertex_groups = True
    return hair_obj


# ---------------------------------------------------------------------------
# Rig creation & smooth anatomical LBS skinning
# ---------------------------------------------------------------------------


def _create_cc0_rig(context: bpy.types.Context, collection: bpy.types.Collection) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new("Showcase_Rig_Data")
    rig_obj = bpy.data.objects.new("Showcase_Rig", arm_data)
    collection.objects.link(rig_obj)

    context.view_layer.objects.active = rig_obj
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        ebones = arm_data.edit_bones
        created: dict[str, bpy.types.EditBone] = {}
        for name, parent_name, head, tail in _CC0_BONE_SPECS:
            eb = ebones.new(name)
            eb.head = Vector(head)
            eb.tail = Vector(tail)
            eb.use_deform = True
            created[name] = eb
        for name, parent_name, _h, _t in _CC0_BONE_SPECS:
            if parent_name is not None:
                created[name].parent = created[parent_name]
                created[name].use_connect = False
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    for pb in rig_obj.pose.bones:
        pb.rotation_mode = "XYZ"
    return rig_obj


def _skin_cc0_body(
    body_obj: bpy.types.Object,
    eye_objs: list[bpy.types.Object],
    rig_obj: bpy.types.Object,
    landmarks: dict[str, list[float]],
) -> None:
    """Compute smooth LBS weights (no bicep/elbow pinch!) + rich full-dome `breast_l/r` & `glute_l/r`."""
    mesh = body_obj.data
    nv = len(mesh.vertices)
    raw = np.empty(nv * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", raw)
    pts = raw.reshape((nv, 3))
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

    bone_ends: dict[str, tuple[np.ndarray, np.ndarray]] = {
        name: (np.array(h, dtype=np.float32), np.array(t, dtype=np.float32))
        for name, _p, h, t in _CC0_BONE_SPECS
    }

    # Exact diagonal armpit-to-wrist mask (starts cleanly inside shoulder crease so upper arm never pinches!)
    arm_x_thresh = 0.150 + np.maximum(0.0, 1.24 - z) * 0.24
    arm_l_mask = (x > arm_x_thresh) & (z > 0.64) & (z < 1.38)
    arm_r_mask = (-x > arm_x_thresh) & (z > 0.64) & (z < 1.38)

    b_idx = {name: i for i, name in enumerate(_STRUCTURAL_BONES)}
    nb = len(_STRUCTURAL_BONES)
    w_struct = np.zeros((nv, nb), dtype=np.float32)

    sigmas: dict[str, float] = {
        "pelvis": 0.090,
        "spine_01": 0.076,
        "spine_02": 0.082,
        "spine_03": 0.098,
        "neck_01": 0.050,
        "head": 0.086,
        "clavicle_l": 0.064,
        "clavicle_r": 0.064,
        "upperarm_l": 0.064,
        "upperarm_r": 0.064,
        "lowerarm_l": 0.056,
        "lowerarm_r": 0.056,
        "hand_l": 0.048,
        "hand_r": 0.048,
        "thigh_l": 0.082,
        "thigh_r": 0.082,
        "calf_l": 0.066,
        "calf_r": 0.066,
        "foot_l": 0.058,
        "foot_r": 0.058,
    }

    for name in _STRUCTURAL_BONES:
        a, b = bone_ends[name]
        dist = _point_to_segment_dist_np(pts, a, b)
        val = np.exp(-0.5 * (dist / sigmas[name]) ** 2).astype(np.float32)

        if name in ("upperarm_l", "lowerarm_l", "hand_l"):
            gate = _smoothstep_np(-0.022, 0.022, x - arm_x_thresh) * _smoothstep_np(0.62, 0.70, z)
            if name in ("lowerarm_l", "hand_l"):
                gate *= 1.0 - _smoothstep_np(1.04, 1.15, z)
            val *= gate
        elif name in ("upperarm_r", "lowerarm_r", "hand_r"):
            gate = _smoothstep_np(-0.022, 0.022, -x - arm_x_thresh) * _smoothstep_np(0.62, 0.70, z)
            if name in ("lowerarm_r", "hand_r"):
                gate *= 1.0 - _smoothstep_np(1.04, 1.15, z)
            val *= gate
        elif name == "clavicle_l":
            val *= _smoothstep_np(0.02, 0.07, x) * _smoothstep_np(1.20, 1.29, z)
        elif name == "clavicle_r":
            val *= _smoothstep_np(0.02, 0.07, -x) * _smoothstep_np(1.20, 1.29, z)
        elif name in ("thigh_l", "calf_l", "foot_l"):
            val *= _smoothstep_np(-0.015, 0.025, x) * (1.0 - arm_l_mask.astype(np.float32))
            if name in ("calf_l", "foot_l"):
                val *= 1.0 - _smoothstep_np(0.45, 0.54, z)
        elif name in ("thigh_r", "calf_r", "foot_r"):
            val *= _smoothstep_np(-0.015, 0.025, -x) * (1.0 - arm_r_mask.astype(np.float32))
            if name in ("calf_r", "foot_r"):
                val *= 1.0 - _smoothstep_np(0.45, 0.54, z)
        elif name in ("pelvis", "spine_01", "spine_02", "spine_03"):
            arm_excl = np.where((arm_l_mask | arm_r_mask) & (z < 1.22), 0.0, 1.0).astype(np.float32)
            val *= arm_excl
            if name == "pelvis":
                val *= _smoothstep_np(0.72, 0.82, z)
            elif name == "spine_03":
                val *= 1.0 - _smoothstep_np(1.38, 1.44, z)
        elif name == "head":
            val *= _smoothstep_np(1.41, 1.47, z)
        elif name == "neck_01":
            val *= _smoothstep_np(1.31, 1.37, z) * (1.0 - _smoothstep_np(1.46, 1.52, z))

        w_struct[:, b_idx[name]] = val

    row_sums = w_struct.sum(axis=1)
    for vi in np.flatnonzero(row_sums < 1.0e-6):
        pt = pts[vi : vi + 1]
        best_b = min(
            _STRUCTURAL_BONES,
            key=lambda nm: float(_point_to_segment_dist_np(pt, *bone_ends[nm])[0]),
        )
        w_struct[vi, b_idx[best_b]] = 1.0

    w_struct = np.power(np.maximum(w_struct, 0.0), 1.50)
    w_struct /= np.maximum(w_struct.sum(axis=1, keepdims=True), 1.0e-8)
    w_struct = _smooth_weight_matrix(mesh, w_struct, iterations=8, alpha=0.45)

    # Lock entire cranium/face/eyelids (z > 1.475) 100% rigidly to `head` so eyes never clip eyelids on head tilt!
    head_rigid = z > 1.475
    w_struct[head_rigid, :] = 0.0
    w_struct[head_rigid, b_idx["head"]] = 1.0

    # Full-dome anatomical soft-tissue vertex groups (`breast_l`, `breast_r`, `glute_l`, `glute_r`)
    bl_ap = landmarks.get("bust_l_apex", [0.086, -0.186, 1.176])
    soft_weights: dict[str, np.ndarray] = {}
    for side, bname in ((1.0, "breast_l"), (-1.0, "breast_r")):
        cx = side * abs(float(bl_ap[0]))
        cy = float(bl_ap[1]) + 0.042
        cz = float(bl_ap[2]) + 0.008
        dx = (x - cx) / 0.080
        dy = (y - cy) / 0.084
        dz = (z - cz) / 0.082
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        w_rad = 1.0 - _smoothstep_np(0.26, 1.06, r)
        w_fwd = _smoothstep_np(0.076, 0.114, -y)
        w_side = _smoothstep_np(0.008, 0.028, x * side)
        w_not_arm = 1.0 - _smoothstep_np(0.148, 0.170, x * side)
        wb = (w_rad * w_fwd * w_side * w_not_arm).astype(np.float32)
        wb[wb < 0.005] = 0.0
        soft_weights[bname] = wb

    for side, gname in ((1.0, "glute_l"), (-1.0, "glute_r")):
        cx, cy, cz = side * 0.086, 0.086, 0.855
        dx = (x - cx) / 0.084
        dy = (y - cy) / 0.068
        dz = (z - cz) / 0.092
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        w_rad = 1.0 - _smoothstep_np(0.30, 1.05, r)
        w_back = _smoothstep_np(0.048, 0.084, y)
        w_side = _smoothstep_np(0.008, 0.024, x * side)
        wg = (w_rad * w_back * w_side).astype(np.float32)
        wg[wg < 0.005] = 0.0
        soft_weights[gname] = wg

    total_soft = np.clip(
        soft_weights["breast_l"]
        + soft_weights["breast_r"]
        + soft_weights["glute_l"]
        + soft_weights["glute_r"],
        0.0,
        1.0,
    )
    w_struct *= (1.0 - total_soft)[:, None]

    body_obj.vertex_groups.clear()
    for col, name in enumerate(_STRUCTURAL_BONES):
        vg = body_obj.vertex_groups.new(name=name)
        col_w = w_struct[:, col]
        for vi in np.flatnonzero(col_w > 1.0e-4):
            vg.add([int(vi)], float(col_w[vi]), "REPLACE")
    for sname, sw in soft_weights.items():
        vg = body_obj.vertex_groups.new(name=sname)
        for vi in np.flatnonzero(sw > 1.0e-4):
            vg.add([int(vi)], float(sw[vi]), "REPLACE")

    arm_mod = body_obj.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = rig_obj
    arm_mod.use_vertex_groups = True

    for eo in eye_objs:
        eo.vertex_groups.clear()
        vg_h = eo.vertex_groups.new(name="head")
        vg_h.add(list(range(len(eo.data.vertices))), 1.0, "REPLACE")
        am = eo.modifiers.new("Armature", "ARMATURE")
        am.object = rig_obj
        am.use_vertex_groups = True


# ---------------------------------------------------------------------------
# Boundary-Conforming Backless Turtleneck Rib-Knit Sweater (`Showcase_Dress`)
# ---------------------------------------------------------------------------


def _build_backless_turtleneck_sweater(
    body_obj: bpy.types.Object,
    rig_obj: bpy.types.Object,
    collection: bpy.types.Collection,
    landmarks: dict[str, list[float]],
    *,
    garment_style: str = "sweater",
) -> bpy.types.Object:
    """Build a couture boundary-conforming, 100% pure-quad, 0-non-manifold Backless Turtleneck Sweater.

    ZERO stair-stepping! Front panel columns map continuously onto `[-phi_lim(z), +phi_lim(z)]`,
    seamlessly welded along `iz_hip` and `iz_collar` to closed 360-deg hip skirt and neck collar rings.
    The front chest drape forms a TRUE loose hanging knit curtain (flat/gentle convex bridge across
    cleavage + hanging vertical drape down to waist/hips) so soft breasts visibly slide, bounce,
    and tent inside the sweater with low friction!
    """
    bm_torso = bmesh.new()
    bm_torso.from_mesh(body_obj.data)
    bm_torso.verts.ensure_lookup_table()
    del_verts = [
        v for v in bm_torso.verts
        if abs(v.co.x) > (0.152 + max(0.0, 1.24 - v.co.z) * 0.24) and 0.60 < v.co.z < 1.36
    ]
    if del_verts:
        bmesh.ops.delete(bm_torso, geom=del_verts, context="VERTS")
    bmesh.ops.triangulate(bm_torso, faces=bm_torso.faces)
    bmesh.ops.recalc_face_normals(bm_torso, faces=bm_torso.faces)
    torso_bvh = BVHTree.FromBMesh(bm_torso)
    bm_torso.free()

    # Grid layout:
    # - `n_front = 34` quads across front arc `[-phi_lim(z), +phi_lim(z)]` (35 vertex columns: 0..34)
    # - `n_back = 30` quads across back arc `[+phi_lim(z), 2*pi - phi_lim(z)]` (29 interior back columns)
    # Total closed ring = 64 quads! Open-back rows simply omit the 30 back quads -> razor-smooth curves!
    n_front = 34
    n_back = 30
    n_ring = n_front + n_back  # 64

    z_hem = 0.655 if garment_style == "sweater" else 0.900
    z_hip_top = 0.875
    z_collar_bot = 1.374  # Clean neck base (zero trapezius flange, clear of chin!)
    z_collar_top = 1.416 if garment_style == "sweater" else 1.400

    n_z_skirt = 11   # rows 0..10 (row 10 = z_hip_top)
    n_z_chest = 28   # rows 10..38 (row 38 = z_collar_bot)
    n_z_collar = 6   # rows 38..44 (row 44 = z_collar_top)
    zs_sk = np.linspace(z_hem, z_hip_top, n_z_skirt, endpoint=False)
    zs_ch = np.linspace(z_hip_top, z_collar_bot, n_z_chest, endpoint=False)
    zs_co = np.linspace(z_collar_bot, z_collar_top, n_z_collar + 1)
    zs = np.concatenate([zs_sk, zs_ch, zs_co])
    n_z = len(zs)  # 45
    iz_hip = n_z_skirt
    iz_collar = n_z_skirt + n_z_chest

    def _torso_yc(z_val: float) -> float:
        if z_val >= 1.35:
            return -0.024
        if z_val >= 1.12:
            t = (z_val - 1.12) / 0.23
            return -0.018 * (1.0 - t) + (-0.024) * t
        if z_val >= 0.86:
            t = (z_val - 0.86) / 0.26
            return -0.004 * (1.0 - t) + (-0.018) * t
        return -0.004

    def _phi_lim(z_val: float) -> float:
        """Wide-shoulder sleeveless open-back sweater curve (0 = dead front -Y).

        Widens to `1.28 rad` (`|X| ~ 13.5 cm`) at the collarbone/shoulder yoke (`Z ~ 1.30..1.34`)
        and `1.20 rad` (`|X| ~ 17.5 cm`) at the hip band (`Z = 0.875`), carving a sleek open
        side-boob window (`0.94 rad`) across mid-bust while guaranteeing the suspended front
        knit curtain stays wide and flat across BOTH breasts (never collapses into cleavage!).
        """
        if z_val >= z_collar_bot:
            return 1.05
        if z_val <= z_hip_top:
            return 1.20
        t_up = (z_val - z_hip_top) / max(z_collar_bot - z_hip_top, 1.0e-5)
        if t_up >= 0.86:
            # Top neck join (Z in 1.305..1.374): smoothly steps from wide shoulder yoke into neck collar
            s = (t_up - 0.86) / 0.14
            s_sm = s * s * (3.0 - 2.0 * s)
            return 1.28 * (1.0 - s_sm) + 1.05 * s_sm
        if t_up >= 0.62:
            # Side-boob window curving gracefully outward up to wide front shoulder straps
            s = (t_up - 0.62) / 0.24
            s_sm = s * s * (3.0 - 2.0 * s)
            return 0.94 * (1.0 - s_sm) + 1.28 * s_sm
        if t_up >= 0.25:
            s = (t_up - 0.25) / 0.37
            s_sm = s * s * (3.0 - 2.0 * s)
            return 0.98 * (1.0 - s_sm) + 0.94 * s_sm
        s = t_up / 0.25
        s_sm = s * s * (3.0 - 2.0 * s)
        return 1.20 * (1.0 - s_sm) + 0.98 * s_sm

    # Pre-measure smooth hip cross-section at `z_hip_top` (`0.875 m`) so skirt below crotch NEVER hits leg gap!
    yc_hip = _torso_yc(z_hip_top)
    hip_angles = np.linspace(-math.pi, math.pi, 128, endpoint=False)
    hip_radii = np.zeros(128, dtype=np.float64)
    for k, a in enumerate(hip_angles):
        th = -0.5 * math.pi + float(a)
        d = Vector((math.cos(th), math.sin(th), 0.0))
        hit, _, _, _ = torso_bvh.ray_cast(Vector((0.0, yc_hip, z_hip_top)) + d * 0.45, -d, 0.44)
        hip_radii[k] = (
            (Vector((hit.x, hit.y, 0.0)) - Vector((0.0, yc_hip, 0.0))).length
            if hit is not None
            else 0.160
        )
    # Smooth hip ring radius circularly (5 passes) -> buttery symmetrical A-line skirt!
    for _ in range(5):
        hip_radii = 0.25 * np.roll(hip_radii, -1) + 0.50 * hip_radii + 0.25 * np.roll(hip_radii, 1)

    def _sample_hip_r(phi_s: float) -> float:
        # Wrap phi_s to [-pi, pi)
        p = ((phi_s + math.pi) % (2.0 * math.pi)) - math.pi
        u = ((p + math.pi) / (2.0 * math.pi)) * 128.0
        i0 = int(math.floor(u)) % 128
        i1 = (i0 + 1) % 128
        f = u - math.floor(u)
        return float(hip_radii[i0] * (1.0 - f) + hip_radii[i1] * f)

    # Sample body radius for every `(iz, col)` where:
    # - `col = 0..n_front` spans `phi_s in [-phi_lim(z), +phi_lim(z)]` (front panel, smooth curved edges!)
    # - `col = n_front+1..n_ring-1` spans back arc `( +phi_lim(z) .. 2*pi - phi_lim(z) )`
    grid = np.zeros((n_z, n_ring, 3), dtype=np.float64)
    col_phis = np.zeros((n_z, n_ring), dtype=np.float64)

    for iz, z_cur in enumerate(zs):
        zf = float(z_cur)
        yc = _torso_yc(zf)
        pl = _phi_lim(zf)

        # Build exact angular coordinates for all `n_ring` columns on this row
        front_phis = np.linspace(-pl, pl, n_front + 1)
        back_phis = np.linspace(pl, 2.0 * math.pi - pl, n_back + 1)[1:-1]
        row_phis = np.concatenate([front_phis, back_phis])
        assert len(row_phis) == n_ring
        col_phis[iz] = row_phis

        for j in range(n_ring):
            phi_s = float(row_phis[j])
            th = -0.5 * math.pi + phi_s
            ct, st = math.cos(th), math.sin(th)
            d = Vector((ct, st, 0.0))

            if iz < iz_hip:
                # Pure smooth A-line mini-skirt projected from hip ring (generous thigh freedom!)
                r_hip = _sample_hip_r(phi_s)
                flare_t = (z_hip_top - zf) / max(z_hip_top - z_hem, 1.0e-5)
                r_target = r_hip + 0.0150 + 0.038 * (flare_t ** 1.20)
                # Ensure clearance against outer thighs/glutes
                hit, _, _, _ = torso_bvh.ray_cast(Vector((0.0, yc, zf)) + d * 0.45, -d, 0.44)
                if hit is not None:
                    r_actual = (Vector((hit.x, hit.y, 0.0)) - Vector((0.0, yc, 0.0))).length
                    r_target = max(r_target, r_actual + 0.012)
            else:
                hit, _, _, _ = torso_bvh.ray_cast(Vector((0.0, yc, zf)) + d * 0.45, -d, 0.44)
                if hit is not None:
                    r_body = (Vector((hit.x, hit.y, 0.0)) - Vector((0.0, yc, 0.0))).length
                else:
                    r_body = 0.058 if zf >= z_collar_bot else 0.145
                ease = 0.0080 if zf >= z_collar_bot else 0.0115
                r_target = r_body + ease
                # Smoothly taper collar neck cylinder (`iz >= iz_collar + 1`) while keeping shoulder seam (`iz == iz_collar`) wide!
                if iz >= iz_collar + 1:
                    r_target = min(r_target, 0.072)
                elif iz == iz_collar and abs(phi_s) > 1.25:
                    # Back of neck base stays snug on nape (zero rear trapezius flare)
                    r_target = min(r_target, 0.082)

            grid[iz, j, 0] = ct * r_target
            grid[iz, j, 1] = yc + st * r_target
            grid[iz, j, 2] = zf

    # --- ANALYTICAL HANGING-CURTAIN ENVELOPE (TRUE loose Virgin-Killer drape, ZERO vacuum shrink-wrap!) ---
    # 1. Exact horizontal convex bridge across the cleavage between the left & right bust envelopes:
    #    for every chest row `iz`, compute the forward (-Y) upper convex hull across `j = 0..n_front`
    #    and blend 88% hull + 12% contour so the knit spans gracefully across BOTH breasts!
    for iz in range(iz_hip, iz_collar):
        xs_row = grid[iz, : n_front + 1, 0]
        ys_row = grid[iz, : n_front + 1, 1]
        # Compute exact lower hull in Y (since -Y is forward!) via Andrew's monotone chain
        hull_idx: list[int] = []
        for j in range(n_front + 1):
            while len(hull_idx) >= 2:
                i1, i2 = hull_idx[-2], hull_idx[-1]
                # Cross product (x2-x1)*(y-y1) - (y2-y1)*(x-x1) <= 0 means i2 is behind chord -> pop!
                cross = (xs_row[i2] - xs_row[i1]) * (ys_row[j] - ys_row[i1]) - (ys_row[i2] - ys_row[i1]) * (xs_row[j] - xs_row[i1])
                if cross <= 0.0:
                    hull_idx.pop()
                else:
                    break
            hull_idx.append(j)
        # Piecewise-linear interpolate the forward hull across all front columns
        hull_y = np.interp(xs_row, xs_row[hull_idx], ys_row[hull_idx])
        grid[iz, : n_front + 1, 1] = np.minimum(
            ys_row, 0.14 * ys_row + 0.86 * hull_y
        )

    # 2. Exact vertical hanging curtain drape from the bust peak down to the hip band!
    #    Connects each column's forward-most bust peak straight down to `iz_hip` (blended 84% straight
    #    hanging curtain + 16% contour) -> genuine loose hanging sweater pocket below the breasts!
    for j in range(n_front + 1):
        col_y = grid[iz_hip:iz_collar, j, 1]
        col_z = grid[iz_hip:iz_collar, j, 2]
        apex_rel = int(np.argmin(col_y))  # forward-most bust point on this vertical knit rib
        if apex_rel >= 2:
            z0, y0 = float(col_z[0]), float(col_y[0])
            za, ya = float(col_z[apex_rel]), float(col_y[apex_rel])
            for k in range(1, apex_rel):
                t = (float(col_z[k]) - z0) / max(za - z0, 1.0e-5)
                # Subtle natural concave catenary sag between bust peak & hip band
                chord_y = y0 * (1.0 - t) + ya * t + 0.004 * math.sin(t * math.pi)
                if chord_y < grid[iz_hip + k, j, 1]:
                    grid[iz_hip + k, j, 1] = 0.16 * grid[iz_hip + k, j, 1] + 0.84 * chord_y

    # 3. Gentle smoothing on front panel & collar transition so quads stay regular and clean
    for _ in range(4):
        ng = grid.copy()
        for iz in range(1, n_z - 1):
            is_open_row = iz_hip < iz < iz_collar
            j_end = n_front + 1 if is_open_row else n_ring
            for j in range(j_end):
                if is_open_row and (j == 0 or j == n_front):
                    # Smooth border along vertical curve only
                    ng[iz, j] = 0.60 * grid[iz, j] + 0.20 * grid[iz - 1, j] + 0.20 * grid[iz + 1, j]
                else:
                    jp = (j + 1) % n_ring
                    jm = (j - 1) % n_ring
                    avg = 0.25 * (grid[iz - 1, j] + grid[iz + 1, j] + grid[iz, jp] + grid[iz, jm])
                    ng[iz, j] = 0.72 * grid[iz, j] + 0.28 * avg
        grid = ng

    # 4. Strict rest skin-clearance guard against torso BVH (>= 8.5 mm collar, >= 9.5 mm body)
    for iz in range(n_z):
        j_end = n_front + 1 if (iz_hip < iz < iz_collar) else n_ring
        for j in range(j_end):
            pt = Vector((float(grid[iz, j, 0]), float(grid[iz, j, 1]), float(grid[iz, j, 2])))
            loc, nrm, _, dist = torso_bvh.find_nearest(pt)
            if loc is None:
                continue
            min_gap = 0.0080 if iz >= iz_collar else 0.0095
            if (pt - loc).dot(nrm) < 0.0 or dist < min_gap:
                pushed = loc + nrm.normalized() * min_gap
                grid[iz, j] = (pushed.x, pushed.y, pushed.z)

    # 5. Build clean pure-quad BMesh with ZERO stair-stepping and ZERO non-manifold edges!
    bm = bmesh.new()
    vert_map: dict[tuple[int, int], bmesh.types.BMVert] = {}

    def _v(iz_i: int, j_i: int) -> bmesh.types.BMVert:
        key = (iz_i, j_i % n_ring)
        v = vert_map.get(key)
        if v is None:
            pt = grid[key[0], key[1]]
            v = bm.verts.new(Vector((float(pt[0]), float(pt[1]), float(pt[2]))))
            vert_map[key] = v
        return v

    uv_layer = bm.loops.layers.uv.new("UVMap")
    for iz in range(n_z - 1):
        is_open_band = iz_hip <= iz < iz_collar
        v0_uv = iz / float(n_z - 1)
        v1_uv = (iz + 1) / float(n_z - 1)

        # Front quads (`j = 0 .. n_front - 1`) exist on ALL rows!
        for j in range(n_front):
            # Subtle champagne piping ONLY on bottom hem (iz=0), top collar rim (iz=n_z-2),
            # and the razor-smooth outer side-cutout edge (`j == 0` or `j == n_front - 1` in open band)!
            is_side_border = is_open_band and (j == 0 or j == n_front - 1)
            is_trim = (iz == 0) or (iz == n_z - 2) or is_side_border
            mat_idx = 1 if is_trim else 0

            # Use true physical arc-angle U so vertical knit ribs run straight & parallel down the chest!
            u00 = (float(col_phis[iz, j]) + math.pi) / (2.0 * math.pi)
            u10 = (float(col_phis[iz, j + 1]) + math.pi) / (2.0 * math.pi)
            u11 = (float(col_phis[iz + 1, j + 1]) + math.pi) / (2.0 * math.pi)
            u01 = (float(col_phis[iz + 1, j]) + math.pi) / (2.0 * math.pi)
            f = bm.faces.new((_v(iz, j), _v(iz, j + 1), _v(iz + 1, j + 1), _v(iz + 1, j)))
            f.material_index = mat_idx
            for lp, uv_c in zip(f.loops, ((u00, v0_uv), (u10, v0_uv), (u11, v1_uv), (u01, v1_uv))):
                lp[uv_layer].uv = uv_c

        # Back quads (`j = n_front .. n_ring - 1`) exist ONLY on closed collar & closed mini-skirt!
        include_back = (iz >= iz_collar) or (
            iz < iz_hip and (garment_style == "sweater" or iz >= iz_hip - 2)
        )
        if include_back:
            for j in range(n_front, n_ring):
                jn = (j + 1) % n_ring
                is_trim = (iz == 0) or (iz == n_z - 2) or (iz == iz_hip - 1)
                mat_idx = 1 if is_trim else 0
                u00 = j / float(n_ring)
                u10 = (j + 1) / float(n_ring)
                f = bm.faces.new((_v(iz, j), _v(iz, jn), _v(iz + 1, jn), _v(iz + 1, j)))
                f.material_index = mat_idx
                for lp, uv_c in zip(f.loops, ((u00, v0_uv), (u10, v0_uv), (u10, v1_uv), (u00, v1_uv))):
                    lp[uv_layer].uv = uv_c

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.faces.ensure_lookup_table()
    out_votes = sum(
        1 for f in bm.faces
        if Vector((f.calc_center_median().x, f.calc_center_median().y - _torso_yc(f.calc_center_median().z), 0.0)).dot(f.normal) >= 0.0
    )
    if out_votes < len(bm.faces) // 2:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.normal_update()

    cloth_mesh = bpy.data.meshes.new("Showcase_Dress_Mesh")
    bm.to_mesh(cloth_mesh)
    bm.free()
    cloth_mesh.polygons.foreach_set("use_smooth", [True] * len(cloth_mesh.polygons))
    cloth_mesh.update()

    cloth_obj = bpy.data.objects.new("Showcase_Dress", cloth_mesh)
    collection.objects.link(cloth_obj)

    # Strict binary `Pin` (Wide 4-Corner Suspension -> IMPOSSIBLE to collapse into cleavage!):
    # - Top suspension: mock-turtleneck collar (`Z >= z_collar_bot - 0.004`) PLUS wide collarbone/shoulder
    #   straps (`Z >= 1.296` & `|X| >= 0.095` -> locks top span at `+-13.5 cm` OUTSIDE both bust peaks!).
    # - Bottom suspension: fitted hip waistband (`z_hip_top - 0.042 <= Z <= z_hip_top + 0.006` along rear
    #   and lateral hip corners `Y >= -0.055 or |X| >= 0.095` -> locks bottom span at `+-17.5 cm`!).
    # - 100% FREE LIVE CLOTH (0.0): the ENTIRE chest drape over both breasts (`Z in [0.89, 1.295]`),
    #   cleavage bridge, curved side-boob windows, front belly, AND flared mini-skirt (`Z < 0.833`)!
    nv = len(cloth_mesh.vertices)
    raw = np.empty(nv * 3, dtype=np.float32)
    cloth_mesh.vertices.foreach_get("co", raw)
    cpts = raw.reshape((nv, 3))
    cx_a, cy_a, cz_a = cpts[:, 0], cpts[:, 1], cpts[:, 2]

    in_collar = cz_a >= (z_collar_bot - 0.004)
    in_shoulder_cap = (cz_a >= 1.296) & (np.abs(cx_a) >= 0.092)
    in_hip_band = (
        (cz_a >= (z_hip_top - 0.042))
        & (cz_a <= (z_hip_top + 0.006))
        & ((cy_a >= -0.055) | (np.abs(cx_a) >= 0.095))
    )
    pin_mask = in_collar | in_shoulder_cap | in_hip_band

    vg_pin = cloth_obj.vertex_groups.new(name="Pin")
    for vi in np.flatnonzero(pin_mask):
        vg_pin.add([int(vi)], 1.0, "REPLACE")

    # Clean rig skinning
    cloth_bones = ("pelvis", "spine_01", "spine_02", "spine_03", "neck_01", "thigh_l", "thigh_r")
    bone_ends = {
        name: (np.array(h, dtype=np.float32), np.array(t, dtype=np.float32))
        for name, _p, h, t in _CC0_BONE_SPECS
        if name in cloth_bones
    }
    w_c = np.zeros((nv, len(cloth_bones)), dtype=np.float32)
    c_sigmas = {
        "pelvis": 0.115,
        "spine_01": 0.088,
        "spine_02": 0.095,
        "spine_03": 0.110,
        "neck_01": 0.068,
        "thigh_l": 0.130,
        "thigh_r": 0.130,
    }
    for col, bname in enumerate(cloth_bones):
        a, b = bone_ends[bname]
        dist = _point_to_segment_dist_np(cpts, a, b)
        val = np.exp(-0.5 * (dist / c_sigmas[bname]) ** 2).astype(np.float32)
        if bname == "thigh_l":
            val *= _smoothstep_np(-0.04, 0.06, cx_a) * (1.0 - _smoothstep_np(0.80, 0.90, cz_a)) * 0.55
        elif bname == "thigh_r":
            val *= _smoothstep_np(-0.04, 0.06, -cx_a) * (1.0 - _smoothstep_np(0.80, 0.90, cz_a)) * 0.55
        elif bname == "pelvis":
            val *= 1.0 - _smoothstep_np(0.98, 1.10, cz_a)
        elif bname == "neck_01":
            val *= _smoothstep_np(1.33, 1.38, cz_a)
        elif bname == "spine_03":
            val *= _smoothstep_np(1.10, 1.20, cz_a) * (1.0 - _smoothstep_np(1.38, 1.43, cz_a))
        w_c[:, col] = val

    w_c = np.power(np.maximum(w_c, 0.0), 1.4)
    rs = w_c.sum(axis=1, keepdims=True)
    w_c = np.where(rs > 1.0e-6, w_c / np.maximum(rs, 1.0e-8), np.eye(1, len(cloth_bones), dtype=np.float32))
    w_c = _smooth_weight_matrix(cloth_mesh, w_c, iterations=4, alpha=0.45)

    for col, bname in enumerate(cloth_bones):
        vg = cloth_obj.vertex_groups.new(name=bname)
        col_w = w_c[:, col]
        for vi in np.flatnonzero(col_w > 1.0e-4):
            vg.add([int(vi)], float(col_w[vi]), "REPLACE")

    arm_mod = cloth_obj.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = rig_obj
    arm_mod.use_vertex_groups = True
    return cloth_obj


# ---------------------------------------------------------------------------
# Calibrated Editorial AgX PBR Shaders (Warm Natural Skin, Deep Wine Rib-Knit)
# ---------------------------------------------------------------------------


def _create_cc0_materials() -> dict[str, bpy.types.Material]:
    mats: dict[str, bpy.types.Material] = {}

    # 1. Warm Lifelike Peaches-and-Cream Studio Skin PBR (calibrated for AgX — never chalky white!)
    mat_skin = bpy.data.materials.new("Mat_CC0_Skin")
    nt = _get_or_init_node_tree(mat_skin)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    skin_col = (0.56, 0.35, 0.25, 1.0)
    _set_input_if_present(bsdf, "Roughness", 0.46)
    _set_input_if_present(bsdf, ("Specular IOR Level", "Specular"), 0.36)
    _set_input_if_present(bsdf, ("Subsurface Weight", "Subsurface"), 0.16)
    _set_input_if_present(bsdf, "Subsurface Scale", 0.010)
    _set_input_if_present(bsdf, "Subsurface Radius", (1.0, 0.38, 0.22))
    _set_input_if_present(bsdf, ("Coat Weight", "Clearcoat"), 0.02)
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 12
    ao.inputs["Distance"].default_value = 0.12
    ao.inputs["Color"].default_value = skin_col
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.28
    mix_ao.inputs[6].default_value = skin_col
    nt.links.new(ao.outputs["AO"], mix_ao.inputs[7])
    nt.links.new(mix_ao.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["skin"] = mat_skin

    # 2. Deep Luxury Burgundy-Wine Cashmere Vertical Rib-Knit PBR (rich contrast against warm skin!)
    mat_knit = bpy.data.materials.new("Mat_CC0_RibKnit_Burgundy")
    nt_k = _get_or_init_node_tree(mat_knit)
    nt_k.nodes.clear()
    out_k = nt_k.nodes.new("ShaderNodeOutputMaterial")
    bsdf_k = nt_k.nodes.new("ShaderNodeBsdfPrincipled")

    tc = nt_k.nodes.new("ShaderNodeTexCoord")
    wave_v = nt_k.nodes.new("ShaderNodeTexWave")
    wave_v.wave_type = "BANDS"
    wave_v.bands_direction = "X"
    wave_v.wave_profile = "SIN"
    wave_v.inputs["Scale"].default_value = 48.0
    nt_k.links.new(tc.outputs["UV"], wave_v.inputs["Vector"])

    wave_h = nt_k.nodes.new("ShaderNodeTexWave")
    wave_h.wave_type = "BANDS"
    wave_h.bands_direction = "Y"
    wave_h.inputs["Scale"].default_value = 115.0
    nt_k.links.new(tc.outputs["UV"], wave_h.inputs["Vector"])

    lw = nt_k.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.30

    mix_rib = nt_k.nodes.new("ShaderNodeMix")
    mix_rib.data_type = "RGBA"
    mix_rib.inputs[6].default_value = (0.042, 0.004, 0.011, 1.0)  # deep velvet wine groove
    mix_rib.inputs[7].default_value = (0.165, 0.020, 0.036, 1.0)  # rich burgundy rib crest
    nt_k.links.new(wave_v.outputs["Fac"], mix_rib.inputs["Factor"])

    mix_fres = nt_k.nodes.new("ShaderNodeMix")
    mix_fres.data_type = "RGBA"
    mix_fres.inputs[7].default_value = (0.340, 0.068, 0.105, 1.0)  # subtle garnet rim sheen
    nt_k.links.new(mix_rib.outputs[2], mix_fres.inputs[6])
    mul_f = nt_k.nodes.new("ShaderNodeMath")
    mul_f.operation = "MULTIPLY"
    mul_f.inputs[1].default_value = 0.36
    nt_k.links.new(lw.outputs["Facing"], mul_f.inputs[0])
    nt_k.links.new(mul_f.outputs["Value"], mix_fres.inputs["Factor"])
    nt_k.links.new(mix_fres.outputs[2], bsdf_k.inputs["Base Color"])

    _set_input_if_present(bsdf_k, "Roughness", 0.62)
    _set_input_if_present(bsdf_k, ("Specular IOR Level", "Specular"), 0.32)
    _set_input_if_present(bsdf_k, ("Sheen Weight", "Sheen"), 0.26)
    _set_input_if_present(bsdf_k, "Sheen Roughness", 0.48)
    _set_input_if_present(bsdf_k, "Sheen Tint", (0.52, 0.14, 0.20, 1.0))

    mix_h = nt_k.nodes.new("ShaderNodeMath")
    mix_h.operation = "MULTIPLY_ADD"
    mix_h.inputs[1].default_value = 0.78
    nt_k.links.new(wave_v.outputs["Fac"], mix_h.inputs[0])
    mul_st = nt_k.nodes.new("ShaderNodeMath")
    mul_st.operation = "MULTIPLY"
    mul_st.inputs[1].default_value = 0.22
    nt_k.links.new(wave_h.outputs["Fac"], mul_st.inputs[0])
    nt_k.links.new(mul_st.outputs["Value"], mix_h.inputs[2])

    bump_k = nt_k.nodes.new("ShaderNodeBump")
    bump_k.inputs["Strength"].default_value = 0.32
    bump_k.inputs["Distance"].default_value = 0.004
    nt_k.links.new(mix_h.outputs["Value"], bump_k.inputs["Height"])
    nt_k.links.new(bump_k.outputs["Normal"], bsdf_k.inputs["Normal"])
    nt_k.links.new(bsdf_k.outputs["BSDF"], out_k.inputs["Surface"])
    mats["knit"] = mat_knit

    # 3. Warm Brushed Champagne-Gold Piping Trim along curved open cutouts & hem
    mat_trim = bpy.data.materials.new("Mat_CC0_Champagne_Piping")
    nt_t = _get_or_init_node_tree(mat_trim)
    nt_t.nodes.clear()
    out_t = nt_t.nodes.new("ShaderNodeOutputMaterial")
    bsdf_t = nt_t.nodes.new("ShaderNodeBsdfPrincipled")
    _set_input_if_present(bsdf_t, "Base Color", (0.76, 0.56, 0.30, 1.0))
    _set_input_if_present(bsdf_t, "Metallic", 0.58)
    _set_input_if_present(bsdf_t, "Roughness", 0.32)
    nt_t.links.new(bsdf_t.outputs["BSDF"], out_t.inputs["Surface"])
    mats["trim"] = mat_trim

    # 4. Soft Natural Espresso Hair PBR (matte silky strand bump, ZERO glossy plastic swim-cap coat!)
    mat_hair = bpy.data.materials.new("Mat_CC0_Hair")
    nt_h = _get_or_init_node_tree(mat_hair)
    nt_h.nodes.clear()
    out_h = nt_h.nodes.new("ShaderNodeOutputMaterial")
    bsdf_h = nt_h.nodes.new("ShaderNodeBsdfPrincipled")
    _set_input_if_present(bsdf_h, "Base Color", (0.032, 0.019, 0.014, 1.0))
    _set_input_if_present(bsdf_h, "Roughness", 0.56)
    _set_input_if_present(bsdf_h, ("Specular IOR Level", "Specular"), 0.32)
    _set_input_if_present(bsdf_h, ("Sheen Weight", "Sheen"), 0.35)
    _set_input_if_present(bsdf_h, "Sheen Roughness", 0.45)
    _set_input_if_present(bsdf_h, "Sheen Tint", (0.28, 0.18, 0.14, 1.0))
    _set_input_if_present(bsdf_h, ("Coat Weight", "Clearcoat"), 0.0)
    tc_h = nt_h.nodes.new("ShaderNodeTexCoord")
    w_hair = nt_h.nodes.new("ShaderNodeTexWave")
    w_hair.wave_type = "BANDS"
    w_hair.bands_direction = "X"
    w_hair.inputs["Scale"].default_value = 72.0
    w_hair.inputs["Distortion"].default_value = 3.5
    nt_h.links.new(tc_h.outputs["UV"], w_hair.inputs["Vector"])
    b_hair = nt_h.nodes.new("ShaderNodeBump")
    b_hair.inputs["Strength"].default_value = 0.25
    b_hair.inputs["Distance"].default_value = 0.003
    nt_h.links.new(w_hair.outputs["Fac"], b_hair.inputs["Height"])
    nt_h.links.new(b_hair.outputs["Normal"], bsdf_h.inputs["Normal"])
    nt_h.links.new(bsdf_h.outputs["BSDF"], out_h.inputs["Surface"])
    mats["hair"] = mat_hair

    # 5. Subtle Realistic Eyes PBR
    mat_eye = bpy.data.materials.new("Mat_CC0_Eye")
    nt_e = _get_or_init_node_tree(mat_eye)
    nt_e.nodes.clear()
    out_e = nt_e.nodes.new("ShaderNodeOutputMaterial")
    bsdf_e = nt_e.nodes.new("ShaderNodeBsdfPrincipled")
    _set_input_if_present(bsdf_e, "Base Color", (0.045, 0.032, 0.026, 1.0))
    _set_input_if_present(bsdf_e, "Roughness", 0.16)
    _set_input_if_present(bsdf_e, ("Coat Weight", "Clearcoat"), 0.35)
    nt_e.links.new(bsdf_e.outputs["BSDF"], out_e.inputs["Surface"])
    mats["eye"] = mat_eye

    # 6. Obsidian Gallery Cyclorama
    mat_cyc = bpy.data.materials.new("Mat_Studio_Cyclorama")
    nt_c = _get_or_init_node_tree(mat_cyc)
    nt_c.nodes.clear()
    out_c = nt_c.nodes.new("ShaderNodeOutputMaterial")
    bsdf_c = nt_c.nodes.new("ShaderNodeBsdfPrincipled")
    _set_input_if_present(bsdf_c, "Base Color", (0.015, 0.018, 0.026, 1.0))
    _set_input_if_present(bsdf_c, "Roughness", 0.74)
    _set_input_if_present(bsdf_c, ("Specular IOR Level", "Specular"), 0.18)
    nt_c.links.new(bsdf_c.outputs["BSDF"], out_c.inputs["Surface"])
    mats["cyc"] = mat_cyc

    return mats


# ---------------------------------------------------------------------------
# 90-Frame Sliding-Interaction Choreography (`Showcase_Action`)
# ---------------------------------------------------------------------------


def _create_sliding_animation(
    scene: bpy.types.Scene,
    rig_obj: bpy.types.Object,
    landmarks: dict[str, list[float]],
    *,
    total_frames: int = 90,
) -> bpy.types.Action:
    """90-frame (30 fps) graceful choreography maximizing soft-breast sliding inside the hanging knit."""
    context = bpy.context
    n_f = max(24, int(total_frames))
    scene.frame_start = 1
    scene.frame_end = n_f
    scene.render.fps = 30
    scene.render.fps_base = 1.0

    action = bpy.data.actions.new("Showcase_Action")
    rig_obj.animation_data_create()
    rig_obj.animation_data.action = action

    scale_t = n_f / 90.0

    def _f(base: int) -> int:
        if base <= 1:
            return 1
        return max(1, min(n_f, int(round(1 + (base - 1) * scale_t))))

    bl_ap = landmarks.get("bust_l_apex", [0.086, -0.186, 1.176])
    bust_y = float(bl_ap[1])
    bust_z = float(bl_ap[2])

    ank_l = Vector((0.123, 0.031, 0.082))
    ank_r = Vector((-0.123, 0.031, 0.082))

    # --- Act 1 (f1..11): Clean rest -> subtle breathing settle ---
    _reset_pose(rig_obj)
    _key_all_bones(rig_obj, _f(1))

    _reset_pose(rig_obj)
    _apply_world_bone_rot(context, rig_obj, "pelvis", 0.0, 1.5, 1.5, world_dloc=(0.0, 0.0, -0.005))
    _apply_world_bone_rot(context, rig_obj, "spine_02", -1.5, -1.0, 0.0)
    _apply_world_bone_rot(context, rig_obj, "head", 1.5, -1.5, -1.5)
    _key_all_bones(rig_obj, _f(11))

    # --- Act 2A (f13..28): Snappy Lateral Hip & Chest Sway (breasts slide L <-> R inside knit!) ---
    _reset_pose(rig_obj)
    _apply_world_bone_rot(context, rig_obj, "pelvis", 0.0, 5.5, -7.0, world_dloc=(0.055, 0.0, -0.014))
    _apply_world_bone_rot(context, rig_obj, "spine_01", 0.0, -4.5, -4.0)
    _apply_world_bone_rot(context, rig_obj, "spine_02", -2.0, -5.0, -3.0)
    _apply_world_bone_rot(context, rig_obj, "spine_03", -1.5, -3.5, -2.0)
    _apply_world_bone_rot(context, rig_obj, "head", 2.0, 6.0, 10.0)
    _solve_2bone_ik_world(context, rig_obj, "thigh_l", "calf_l", ank_l, Vector((0.15, -1.0, 0.0)),
                          hand_name="foot_l", hand_dir_world=Vector((0.2, -1.0, -0.2)))
    _solve_2bone_ik_world(context, rig_obj, "thigh_r", "calf_r", ank_r, Vector((-0.15, -1.0, 0.0)),
                          hand_name="foot_r", hand_dir_world=Vector((-0.2, -1.0, -0.2)))
    _solve_2bone_ik_world(context, rig_obj, "upperarm_l", "lowerarm_l",
                          Vector((0.40, -0.05, 0.84)), Vector((0.60, 0.65, -0.35)),
                          hand_name="hand_l", hand_dir_world=Vector((0.35, -0.20, -0.90)))
    _solve_2bone_ik_world(context, rig_obj, "upperarm_r", "lowerarm_r",
                          Vector((-0.34, -0.09, 0.86)), Vector((-0.60, 0.65, -0.35)),
                          hand_name="hand_r", hand_dir_world=Vector((-0.30, -0.20, -0.92)))
    _key_all_bones(rig_obj, _f(17))

    _reset_pose(rig_obj)
    _apply_world_bone_rot(context, rig_obj, "pelvis", 0.0, -5.5, 7.0, world_dloc=(-0.055, 0.0, -0.014))
    _apply_world_bone_rot(context, rig_obj, "spine_01", 0.0, 4.5, 4.0)
    _apply_world_bone_rot(context, rig_obj, "spine_02", -2.0, 5.0, 3.0)
    _apply_world_bone_rot(context, rig_obj, "spine_03", -1.5, 3.5, 2.0)
    _apply_world_bone_rot(context, rig_obj, "head", 2.0, -6.0, -10.0)
    _solve_2bone_ik_world(context, rig_obj, "thigh_l", "calf_l", ank_l, Vector((0.15, -1.0, 0.0)),
                          hand_name="foot_l", hand_dir_world=Vector((0.2, -1.0, -0.2)))
    _solve_2bone_ik_world(context, rig_obj, "thigh_r", "calf_r", ank_r, Vector((-0.15, -1.0, 0.0)),
                          hand_name="foot_r", hand_dir_world=Vector((-0.2, -1.0, -0.2)))
    _solve_2bone_ik_world(context, rig_obj, "upperarm_l", "lowerarm_l",
                          Vector((0.34, -0.09, 0.86)), Vector((0.60, 0.65, -0.35)),
                          hand_name="hand_l", hand_dir_world=Vector((0.30, -0.20, -0.92)))
    _solve_2bone_ik_world(context, rig_obj, "upperarm_r", "lowerarm_r",
                          Vector((-0.40, -0.05, 0.84)), Vector((-0.60, 0.65, -0.35)),
                          hand_name="hand_r", hand_dir_world=Vector((-0.35, -0.20, -0.90)))
    _key_all_bones(rig_obj, _f(23))

    # --- Act 2B (f28..45): Smooth Athletic Crouch -> Hop (+9.5 cm) -> Landing Bounce Peak (f40!) ---
    _reset_pose(rig_obj)
    _apply_world_bone_rot(context, rig_obj, "pelvis", 6.0, 0.0, 0.0, world_dloc=(0.0, 0.014, -0.075))
    _apply_world_bone_rot(context, rig_obj, "spine_01", 3.0, 0.0, 0.0)
    _apply_world_bone_rot(context, rig_obj, "spine_02", 2.0, 0.0, 0.0)
    _apply_world_bone_rot(context, rig_obj, "head", -7.5, 0.0, 0.0)
    _solve_2bone_ik_world(context, rig_obj, "thigh_l", "calf_l", ank_l, Vector((0.18, -1.0, 0.0)),
                          hand_name="foot_l", hand_dir_world=Vector((0.2, -1.0, -0.18)))
    _solve_2bone_ik_world(context, rig_obj, "thigh_r", "calf_r", ank_r, Vector((-0.18, -1.0, 0.0)),
                          hand_name="foot_r", hand_dir_world=Vector((-0.2, -1.0, -0.18)))
    _solve_2bone_ik_world(context, rig_obj, "upperarm_l", "lowerarm_l",
                          Vector((0.37, 0.05, 0.80)), Vector((0.60, 0.72, -0.25)),
                          hand_name="hand_l", hand_dir_world=Vector((0.28, 0.15, -0.95)))
    _solve_2bone_ik_world(context, rig_obj, "upperarm_r", "lowerarm_r",
                          Vector((-0.37, 0.05, 0.80)), Vector((-0.60, 0.72, -0.25)),
                          hand_name="hand_r", hand_dir_world=Vector((-0.28, 0.15, -0.95)))
    _key_all_bones(rig_obj, _f(29))

    # f35: Graceful energetic hop (+9.5 cm over 6 frames -> realistic fluid upward float!)
    _reset_pose(rig_obj)
    _apply_world_bone_rot(context, rig_obj, "pelvis", -3.5, 2.0, 4.0, world_dloc=(0.0, -0.010, 0.095))
    _apply_world_bone_rot(context, rig_obj, "spine_01", -2.5, -1.2, 2.0)
    _apply_world_bone_rot(context, rig_obj, "spine_02", -2.5, -1.0, 1.5)
    _apply_world_bone_rot(context, rig_obj, "head", 5.0, -2.0, -5.0)
    _apply_world_bone_rot(context, rig_obj, "clavicle_l", 0.0, -5.0, 0.0)
    _apply_world_bone_rot(context, rig_obj, "clavicle_r", 0.0, 5.0, 0.0)
    _solve_2bone_ik_world(context, rig_obj, "thigh_l", "calf_l",
                          Vector((0.140, 0.105, 0.240)), Vector((0.22, -1.0, 0.12)),
                          hand_name="foot_l", hand_dir_world=Vector((0.10, -0.35, -0.92)))
    _solve_2bone_ik_world(context, rig_obj, "thigh_r", "calf_r",
                          Vector((-0.130, 0.135, 0.195)), Vector((-0.18, -1.0, 0.0)),
                          hand_name="foot_r", hand_dir_world=Vector((-0.08, -0.28, -0.95)))
    _solve_2bone_ik_world(context, rig_obj, "upperarm_l", "lowerarm_l",
                          Vector((0.46, -0.09, 1.08)), Vector((0.55, 0.60, -0.45)),
                          hand_name="hand_l", hand_dir_world=Vector((0.80, -0.30, 0.12)))
    _solve_2bone_ik_world(context, rig_obj, "upperarm_r", "lowerarm_r",
                          Vector((-0.44, -0.07, 1.05)), Vector((-0.55, 0.60, -0.45)),
                          hand_name="hand_r", hand_dir_world=Vector((-0.82, -0.28, 0.10)))
    _key_all_bones(rig_obj, _f(35))

    # f41: Soft athletic landing cushion (-6.5 cm) -> lush natural bounce peak!
    _reset_pose(rig_obj)
    _apply_world_bone_rot(context, rig_obj, "pelvis", 4.5, 0.0, 0.0, world_dloc=(0.0, 0.012, -0.065))
    _apply_world_bone_rot(context, rig_obj, "spine_01", 2.0, 0.0, 0.0)
    _apply_world_bone_rot(context, rig_obj, "spine_02", 1.5, 0.0, 0.0)
    _apply_world_bone_rot(context, rig_obj, "head", -4.5, 0.0, 0.0)
    _solve_2bone_ik_world(context, rig_obj, "thigh_l", "calf_l", ank_l, Vector((0.16, -1.0, 0.0)),
                          hand_name="foot_l", hand_dir_world=Vector((0.2, -1.0, -0.18)))
    _solve_2bone_ik_world(context, rig_obj, "thigh_r", "calf_r", ank_r, Vector((-0.16, -1.0, 0.0)),
                          hand_name="foot_r", hand_dir_world=Vector((-0.2, -1.0, -0.18)))
    _solve_2bone_ik_world(context, rig_obj, "upperarm_l", "lowerarm_l",
                          Vector((0.40, -0.07, 0.79)), Vector((0.55, 0.70, -0.35)),
                          hand_name="hand_l", hand_dir_world=Vector((0.42, -0.25, -0.86)))
    _solve_2bone_ik_world(context, rig_obj, "upperarm_r", "lowerarm_r",
                          Vector((-0.40, -0.07, 0.79)), Vector((-0.55, 0.70, -0.35)),
                          hand_name="hand_r", hand_dir_world=Vector((-0.42, -0.25, -0.86)))
    _key_all_bones(rig_obj, _f(41))

    _reset_pose(rig_obj)
    _key_all_bones(rig_obj, _f(46))

    # --- Act 3 (f46..68): 3-Way Arm-Across-Chest Hug (Arm <-> Hanging Rib-Knit <-> Soft Breasts!) ---
    _reset_pose(rig_obj)
    _apply_world_bone_rot(context, rig_obj, "spine_02", 1.5, 0.0, 0.0)
    _solve_2bone_ik_world(context, rig_obj, "upperarm_l", "lowerarm_l",
                          Vector((0.18, bust_y - 0.11, bust_z - 0.02)), Vector((0.75, 0.15, -0.60)),
                          hand_name="hand_l", hand_dir_world=Vector((-0.65, -0.40, 0.25)))
    _solve_2bone_ik_world(context, rig_obj, "upperarm_r", "lowerarm_r",
                          Vector((-0.18, bust_y - 0.12, bust_z + 0.03)), Vector((-0.75, 0.15, -0.60)),
                          hand_name="hand_r", hand_dir_world=Vector((0.65, -0.40, 0.25)))
    _key_all_bones(rig_obj, _f(51))

    def _apply_hug_pose() -> None:
        _reset_pose(rig_obj)
        _apply_world_bone_rot(context, rig_obj, "pelvis", 0.0, -2.0, -4.0, world_dloc=(0.0, 0.0, -0.005))
        _apply_world_bone_rot(context, rig_obj, "spine_01", 1.5, 1.5, 2.0)
        _apply_world_bone_rot(context, rig_obj, "spine_02", 2.0, 1.0, 2.0)
        _apply_world_bone_rot(context, rig_obj, "spine_03", 1.5, 1.0, 2.0)
        _apply_world_bone_rot(context, rig_obj, "neck_01", -2.5, 2.5, 2.5)
        _apply_world_bone_rot(context, rig_obj, "head", -3.0, 5.0, 4.0)
        _apply_world_bone_rot(context, rig_obj, "clavicle_l", 0.0, 0.0, -10.0)
        _apply_world_bone_rot(context, rig_obj, "clavicle_r", 0.0, 0.0, 10.0)
        _solve_2bone_ik_world(
            context, rig_obj, "upperarm_l", "lowerarm_l",
            Vector((-0.078, bust_y - 0.015, bust_z - 0.012)),
            Vector((0.80, -0.22, -0.58)),
            hand_name="hand_l", hand_dir_world=Vector((-0.82, 0.35, 0.14)),
        )
        _solve_2bone_ik_world(
            context, rig_obj, "upperarm_r", "lowerarm_r",
            Vector((0.084, bust_y - 0.025, bust_z + 0.026)),
            Vector((-0.80, -0.24, -0.54)),
            hand_name="hand_r", hand_dir_world=Vector((0.82, 0.32, 0.18)),
        )

    _apply_hug_pose()
    _key_all_bones(rig_obj, _f(56))
    _apply_hug_pose()
    _key_all_bones(rig_obj, _f(61))

    _reset_pose(rig_obj)
    _key_all_bones(rig_obj, _f(68))

    # --- Act 4 (f69..90): Rapid 72-Deg Whip Twist (graceful trailing dancer arms, zero robot bend!) ---
    _reset_pose(rig_obj)
    _apply_world_bone_rot(context, rig_obj, "pelvis", 0.0, 4.0, -14.0, world_dloc=(0.028, 0.0, -0.010))
    _apply_world_bone_rot(context, rig_obj, "spine_01", 0.0, -2.5, -8.0)
    _apply_world_bone_rot(context, rig_obj, "spine_02", 0.0, -2.0, -6.0)
    _solve_2bone_ik_world(context, rig_obj, "upperarm_l", "lowerarm_l",
                          Vector((0.39, -0.14, 0.86)), Vector((0.60, 0.55, -0.55)),
                          hand_name="hand_l", hand_dir_world=Vector((0.40, -0.35, -0.84)))
    _solve_2bone_ik_world(context, rig_obj, "upperarm_r", "lowerarm_r",
                          Vector((-0.34, 0.02, 0.86)), Vector((-0.60, 0.55, -0.55)),
                          hand_name="hand_r", hand_dir_world=Vector((-0.35, 0.25, -0.90)))
    _key_all_bones(rig_obj, _f(74))

    # f81: Rapid +72 deg whip twist (compute arm targets smoothly relative to rotated torso yaw!)
    _reset_pose(rig_obj)
    _apply_world_bone_rot(context, rig_obj, "pelvis", 0.0, -3.0, 32.0, world_dloc=(-0.020, 0.0, 0.010))
    _apply_world_bone_rot(context, rig_obj, "spine_01", -2.0, 1.8, 13.0)
    _apply_world_bone_rot(context, rig_obj, "spine_02", -2.0, 1.8, 14.0)
    _apply_world_bone_rot(context, rig_obj, "spine_03", -1.5, 1.2, 12.0)
    _apply_world_bone_rot(context, rig_obj, "neck_01", 0.0, 0.0, -12.0)
    _apply_world_bone_rot(context, rig_obj, "head", 3.0, 2.5, -18.0)
    # Rotate gentle trailing A-pose hands by +65 deg around Z so shoulders/elbows stay 100% organic!
    r_yaw = Euler((0.0, 0.0, math.radians(64.0)), "XYZ").to_matrix()
    l_hand_w = r_yaw @ Vector((0.42, 0.04, 0.0)) + Vector((-0.02, 0.0, 0.90))
    r_hand_w = r_yaw @ Vector((-0.42, -0.06, 0.0)) + Vector((-0.02, 0.0, 0.92))
    _solve_2bone_ik_world(context, rig_obj, "upperarm_l", "lowerarm_l",
                          l_hand_w, r_yaw @ Vector((0.50, 0.72, -0.45)),
                          hand_name="hand_l", hand_dir_world=r_yaw @ Vector((0.52, -0.15, -0.84)))
    _solve_2bone_ik_world(context, rig_obj, "upperarm_r", "lowerarm_r",
                          r_hand_w, r_yaw @ Vector((-0.50, 0.72, -0.45)),
                          hand_name="hand_r", hand_dir_world=r_yaw @ Vector((-0.52, -0.15, -0.84)))
    _key_all_bones(rig_obj, _f(81))

    _reset_pose(rig_obj)
    _key_all_bones(rig_obj, _f(90))

    fcurves = getattr(action, "fcurves", None)
    if fcurves is None and hasattr(action, "layers"):
        fcurves = []
        for layer in action.layers:
            for strip in layer.strips:
                for bag in getattr(strip, "channelbags", ()):
                    fcurves.extend(bag.fcurves)
    if fcurves:
        for fc in fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"

    scene.frame_set(1)
    context.view_layer.update()
    return action


# ---------------------------------------------------------------------------
# End-to-end CC0 Showcase Scene Builder + Real `blender_nedo.api` Setup
# ---------------------------------------------------------------------------


def build_cc0_showcase_scene(
    *,
    bundle_blend: Path | None = None,
    download: bool = False,
    garment_style: str = "sweater",
    multires_level: int = 1,
    frames: int = 90,
    young_kpa: float = 8.5,
    friction: float = 0.12,
    bust_sculpt_cm: float = 2.8,
    run_nedo_setup: bool = True,
) -> dict[str, object]:
    """Build complete CC0 realistic female + sliding backless turtleneck sweater scene."""
    resolved_bundle = resolve_cc0_bundle_blend(bundle_blend, download=download)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    context = bpy.context
    scene = context.scene
    scene.name = "NeDO_CC0_Showcase"

    char_col = bpy.data.collections.new("Showcase_Character")
    studio_col = bpy.data.collections.new("Showcase_Studio")
    scene.collection.children.link(char_col)
    scene.collection.children.link(studio_col)

    mats = _create_cc0_materials()

    # 1. Load CC0 realistic female (Multires level 1 = 42,342 silky quads) + eyes
    body_obj, eye_objs, landmarks = _append_cc0_female(
        context, resolved_bundle, char_col,
        multires_level=multires_level,
        bust_sculpt_cm=bust_sculpt_cm,
    )
    body_obj.data.materials.append(mats["skin"])
    for eo in eye_objs:
        eo.data.materials.append(mats["eye"])

    # 2. Build 24-bone anatomical rig & skin body/eyes/hair
    rig_obj = _create_cc0_rig(context, char_col)
    _skin_cc0_body(body_obj, eye_objs, rig_obj, landmarks)
    hair_obj = _build_editorial_hair(body_obj, rig_obj, char_col)
    hair_obj.data.materials.append(mats["hair"])

    # 3. Tailor couture boundary-conforming Backless Turtleneck Rib-Knit Sweater
    dress_obj = _build_backless_turtleneck_sweater(
        body_obj, rig_obj, char_col, landmarks, garment_style=garment_style
    )
    dress_obj.data.materials.append(mats["knit"])
    dress_obj.data.materials.append(mats["trim"])

    # 4. Choreograph 90-frame sliding/bounce/arm-hug/twist animation
    action = _create_sliding_animation(scene, rig_obj, landmarks, total_frames=frames)

    # 5. Studio cyclorama & balanced editorial lighting (warm skin + rich burgundy knit under AgX!)
    _build_studio_cyclorama(studio_col, mats["cyc"])
    cam_obj = _setup_studio_lighting_and_camera(scene, studio_col)
    if "Studio_Key_Light" in bpy.data.objects:
        bpy.data.objects["Studio_Key_Light"].data.energy = 175.0
    if "Studio_Fill_Soft" in bpy.data.objects:
        bpy.data.objects["Studio_Fill_Soft"].data.energy = 58.0
    if "Studio_Rim_Cool" in bpy.data.objects:
        bpy.data.objects["Studio_Rim_Cool"].data.energy = 280.0
    if "Studio_Rim_Warm" in bpy.data.objects:
        bpy.data.objects["Studio_Rim_Warm"].data.energy = 140.0
    scene.view_settings.exposure = -0.05

    scene.frame_set(1)
    context.view_layer.update()

    pin_idx = dress_obj.vertex_groups["Pin"].index
    n_pin = sum(1 for v in dress_obj.data.vertices if any(g.group == pin_idx and g.weight > 0.0 for g in v.groups))

    result: dict[str, object] = {
        "bundle_blend": str(resolved_bundle),
        "garment_style": garment_style,
        "multires_level": int(multires_level),
        "frames": int(frames),
        "landmarks": landmarks,
        "body_obj": body_obj,
        "rig_obj": rig_obj,
        "dress_obj": dress_obj,
        "hair_obj": hair_obj,
        "eye_objs": eye_objs,
        "camera_obj": cam_obj,
        "action": action,
        "body_stats": _inspect_mesh_stats(body_obj.data),
        "dress_stats": _inspect_mesh_stats(dress_obj.data),
        "pin_verts": int(n_pin),
        "free_verts": int(len(dress_obj.data.vertices) - n_pin),
    }

    if run_nedo_setup:
        nedo = _ensure_blender_nedo_registered()
        settings = scene.nedo_settings
        settings.frame_start = 1
        settings.frame_end = int(frames)
        settings.proxy_voxel_size = 0.009
        settings.global_friction = float(friction)
        settings.substeps = 4
        settings.iterations = 80
        settings.pre_roll_seconds = 0.25

        api_res = nedo.api.setup_character(
            body_name=body_obj.name,
            cloth_names=[dress_obj.name],
            soft_mode="BUST_AUTO",
            young_kpa=float(young_kpa),
            collider_scope="FULL_BODY",
            repair_non_manifold=True,
            clear_penetration=True,
            clearance_gap_mm=7.5,
            context=context,
        )
        if len(settings.cloth_items) > 0:
            c_slot = settings.cloth_items[0]
            c_slot.preset = "COTTON"
            c_slot.density = 0.14
            c_slot.stretch_scale = 1.15
            c_slot.bending_ke = 8.0e-5
            c_slot.pin_vgroup = "Pin"

        pen_audit = audit_cloth_penetration(context, settings, dress_obj)
        result["nedo_api"] = api_res
        result["pen_audit"] = pen_audit

    return result


def _render_preview_sheet(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    out_png: Path,
    landmarks: dict[str, list[float]],
) -> None:
    """Render a quick 6-view local EEVEE inspection sheet."""
    from render_showcase import _render_panel_png, _save_rgb_topdown_png, _stamp_panel_caption  # noqa: E402

    cam_target = bpy.data.objects["Studio_CamTarget"]
    bl_ap = landmarks.get("bust_l_apex", [0.086, -0.186, 1.176])
    bz = float(bl_ap[2])

    views = [
        (1,  "1. REST 3/4 SIDE", Vector((0.0, -0.02, 1.05)), Vector((0.95, -2.15, 1.15)), 66.0),
        (1,  "2. REST OPEN BACK", Vector((0.0, 0.0, 1.08)), Vector((0.65, 2.25, 1.18)), 66.0),
        (17, "3. F17 LATERAL SWAY", Vector((0.04, -0.04, bz)), Vector((0.62, -1.65, bz + 0.05)), 74.0),
        (39, "4. F39 BOUNCE LAND", Vector((0.0, -0.03, bz - 0.08)), Vector((0.72, -1.85, bz - 0.02)), 70.0),
        (58, "5. F58 ARM-KNIT HUG", Vector((0.0, -0.05, bz)), Vector((-0.68, -1.70, bz + 0.05)), 74.0),
        (81, "6. F81 72-DEG TWIST", Vector((0.0, -0.02, 1.04)), Vector((1.25, -2.05, 1.12)), 64.0),
    ]
    panels: list[np.ndarray] = []
    with tempfile.TemporaryDirectory(prefix="nedo_cc0_prev_") as tmp_s:
        tmp_d = Path(tmp_s)
        for idx, (frame, title, tgt, loc, lens) in enumerate(views):
            scene.frame_set(frame)
            cam_target.location = tgt
            cam_obj.location = loc
            cam_obj.data.lens = lens
            bpy.context.view_layer.update()
            raw = _render_panel_png(scene, tmp_d / f"p_{idx}.png", width=360, height=440, samples=16)
            panels.append(_stamp_panel_caption(raw, title, "PRE-SOLVE RIG & CUT CHECK", accent_rgb=(0.95, 0.56, 0.36)))

    row1 = np.concatenate(panels[:3], axis=1)
    row2 = np.concatenate(panels[3:], axis=1)
    sheet = np.concatenate([row1, row2], axis=0)
    _save_rgb_topdown_png(sheet, out_png)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Build CC0 realistic female + backless sweater NeDO showcase.")
    parser.add_argument("--bundle-blend", type=str, default="")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--garment", choices=("sweater", "duduo"), default="sweater")
    parser.add_argument("--multires-level", type=int, default=1)
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--young-kpa", type=float, default=8.5)
    parser.add_argument("--friction", type=float, default=0.12)
    parser.add_argument("--bust-sculpt-cm", type=float, default=2.8)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--preview-png", type=str, default="")
    parser.add_argument("--no-nedo-setup", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv if argv is None else argv)
    res = build_cc0_showcase_scene(
        bundle_blend=Path(args.bundle_blend) if args.bundle_blend.strip() else None,
        download=bool(args.download),
        garment_style=args.garment,
        multires_level=args.multires_level,
        frames=args.frames,
        young_kpa=args.young_kpa,
        friction=args.friction,
        bust_sculpt_cm=args.bust_sculpt_cm,
        run_nedo_setup=not bool(args.no_nedo_setup),
    )

    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path))

    if args.preview_png.strip():
        _render_preview_sheet(
            bpy.context.scene,
            res["camera_obj"],
            Path(args.preview_png).resolve(),
            res["landmarks"],
        )

    summary = {
        "output": str(out_path),
        "garment_style": res["garment_style"],
        "multires_level": res["multires_level"],
        "frames": res["frames"],
        "landmarks": res["landmarks"],
        "body_stats": res["body_stats"],
        "dress_stats": res["dress_stats"],
        "pin_verts": res["pin_verts"],
        "free_verts": res["free_verts"],
    }
    if "nedo_api" in res:
        summary["nedo_api"] = res["nedo_api"]
    if "pen_audit" in res:
        summary["pen_audit"] = res["pen_audit"]
    print("NEDO_CC0_SUMMARY_JSON:" + json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
