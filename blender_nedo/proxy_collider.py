# SPDX-License-Identifier: Apache-2.0
"""Watertight proxy collider generation via Voxel Remesh + Surface Deform / Armature fallback.

v0.2.0 adds:
- Shared geometry/BVH helpers (`ensure_outward_normals`, `bvh_is_inside`, `bvh_signed_dist`,
  `eval_bind_mesh_with_shapekeys`, `transfer_all_vgroups_bind_pose`).
- Fold-free `MONOTONIC_REMESH` recess mode (proven in M3): monotonically flattens protruding
  soft regions back onto the anatomical wall plane, runs a clean second Voxel Remesh + light
  smooth to erase overhang creases (`0` back-facing pocket tris), re-transfers ALL vertex
  groups (`ALL -> NAME`), and optionally strips soft-bone weights onto the rigid anchor bone.
"""

from __future__ import annotations

import json
from typing import Iterable

import bmesh
import bpy
import numpy as np
from mathutils import Vector, kdtree
from mathutils.bvhtree import BVHTree


TOPOLOGY_CHANGING_MODIFIER_TYPES: frozenset[str] = frozenset(
    {
        "SOLIDIFY",
        "SUBSURF",
        "MULTIRES",
        "NODES",
        "BOOLEAN",
        "SKIN",
        "SCREW",
        "WIREFRAME",
        "BUILD",
        "BEVEL",
        "DECIMATE",
        "REMESH",
        "MIRROR",
        "WELD",
        "EDGE_SPLIT",
        "ARRAY",
        "MASK",
    }
)


def ensure_object_mode(
    context: bpy.types.Context | None,
    objs: Iterable[bpy.types.Object | None],
) -> list[bpy.types.Object]:
    """Ensure every object in `objs` is in OBJECT mode (safe even if another object is active)."""
    ctx = context if context is not None else getattr(bpy, "context", None)
    if ctx is None:
        return []
    switched: list[bpy.types.Object] = []
    seen: set[int] = set()
    for obj in objs:
        if obj is None:
            continue
        try:
            ptr = obj.as_pointer()
        except Exception:
            ptr = id(obj)
        if ptr in seen:
            continue
        seen.add(ptr)
        if getattr(obj, "mode", "OBJECT") == "OBJECT":
            continue
        try:
            with ctx.temp_override(
                object=obj,
                active_object=obj,
                selected_objects=[obj],
                selected_editable_objects=[obj],
            ):
                bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass
        if getattr(obj, "mode", "OBJECT") != "OBJECT":
            view_layer = getattr(ctx, "view_layer", None)
            if view_layer is not None:
                prev_active = view_layer.objects.active
                prev_hide_vp = bool(getattr(obj, "hide_viewport", False))
                try:
                    if prev_hide_vp:
                        obj.hide_viewport = False
                    view_layer.objects.active = obj
                    bpy.ops.object.mode_set(mode="OBJECT")
                except Exception:
                    pass
                finally:
                    if prev_hide_vp:
                        obj.hide_viewport = True
                    try:
                        view_layer.objects.active = prev_active
                    except Exception:
                        pass
        if getattr(obj, "mode", "OBJECT") == "OBJECT":
            switched.append(obj)
    return switched

_RAY_DIRS: tuple[Vector, ...] = (
    Vector((1.0, 0.37139068, 0.21821789)).normalized(),
    Vector((-0.41239305, 1.0, 0.31622777)).normalized(),
    Vector((0.27472113, -0.53452248, 1.0)).normalized(),
)


def smoothstep_scalar(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1.0e-8)))
    return t * t * (3.0 - 2.0 * t)


def ensure_outward_normals(bm: bmesh.types.BMesh) -> None:
    """Guarantee closed-mesh face normals point strictly outward (positive signed volume)."""
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bm.calc_volume(signed=True) < 0.0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.normal_update()


def bvh_is_inside(bvh: BVHTree, pt: Vector) -> bool:
    """Topology-robust 3-ray odd-even parity inside test for closed watertight meshes."""
    votes = 0
    pt_scale = max(abs(float(pt.x)), abs(float(pt.y)), abs(float(pt.z)), 1.0)
    eps0 = max(1.0e-5, pt_scale * 2.0e-5)
    for d in _RAY_DIRS:
        hits = 0
        origin = pt + d * eps0
        for _ in range(32):
            loc, _nrm, _idx, _dist = bvh.ray_cast(origin, d)
            if loc is None:
                break
            hits += 1
            loc_scale = max(abs(float(loc.x)), abs(float(loc.y)), abs(float(loc.z)), 1.0)
            origin = loc + d * max(1.0e-5, loc_scale * 2.0e-5)
        if (hits % 2) == 1:
            votes += 1
    return votes >= 2


def bvh_signed_dist(bvh: BVHTree, pt: Vector) -> tuple[float, Vector, Vector]:
    """Exact signed distance (negative inside, positive outside) + closest loc & outward dir."""
    loc, normal, _idx, dist = bvh.find_nearest(pt)
    if loc is None:
        return 1.0, pt, Vector((0.0, -1.0, 0.0))
    inside = bvh_is_inside(bvh, pt)
    if inside:
        push_dir = normal.normalized() if normal.length > 1.0e-8 else (loc - pt).normalized()
        return -float(dist), loc, push_dir
    out_vec = pt - loc
    push_dir = out_vec.normalized() if out_vec.length > 1.0e-8 else normal.normalized()
    return float(dist), loc, push_dir


def _tri_barycentric_min(pt: Vector, v0: Vector, v1: Vector, v2: Vector) -> float:
    """Return min(u, v, w) barycentric weight of `pt` on triangle (v0, v1, v2), or -1.0 if degenerate."""
    e0 = v1 - v0
    e1 = v2 - v0
    e2 = pt - v0
    d00 = float(e0.dot(e0))
    d01 = float(e0.dot(e1))
    d11 = float(e1.dot(e1))
    denom = d00 * d11 - d01 * d01
    if denom <= 1.0e-18:
        return -1.0
    d20 = float(e2.dot(e0))
    d21 = float(e2.dot(e1))
    inv_denom = 1.0 / denom
    v = (d11 * d20 - d01 * d21) * inv_denom
    w = (d00 * d21 - d01 * d20) * inv_denom
    u = 1.0 - v - w
    return min(u, v, w)


def bvh_signed_dist_fast(
    bvh: BVHTree,
    pt: Vector,
    *,
    face_verts: list[tuple[Vector, Vector, Vector]] | None = None,
) -> tuple[float, Vector, Vector]:
    """Fast signed distance using nearest-point normal dot sign, with exact 3-ray crease fallback.

    When `face_verts` (indexed by triangle `idx` from `BVHTree.FromBMesh`) is provided, any
    closest point lying on or near a triangle edge/vertex (`min(u, v, w) < 1e-3`) falls back
    to 3-ray odd-even parity (`bvh_is_inside`), preventing crease false-sign on sharp grooves
    and convex ridges.
    """
    loc, normal, idx, dist = bvh.find_nearest(pt)
    if loc is None:
        return 1.0, pt, Vector((0.0, -1.0, 0.0))
    out_vec = pt - loc
    out_len = out_vec.length
    nrm_len = normal.length
    nrm = normal / nrm_len if nrm_len > 1.0e-8 else Vector((0.0, 0.0, 0.0))

    on_crease = False
    if face_verts is not None:
        if idx is None or idx < 0 or idx >= len(face_verts):
            on_crease = True
        else:
            tri = face_verts[idx]
            if len(tri) != 3 or _tri_barycentric_min(loc, tri[0], tri[1], tri[2]) < 1.0e-3:
                on_crease = True

    if on_crease or out_len <= 1.0e-8 or nrm_len <= 1.0e-8:
        inside = bvh_is_inside(bvh, pt)
    else:
        out_dir = out_vec / out_len
        dot_val = float(out_dir.dot(nrm))
        if dist < 0.05 and abs(dot_val) < 0.55:
            inside = bvh_is_inside(bvh, pt)
        else:
            inside = dot_val < 0.0
    if inside:
        if out_len > 1.0e-8 and (on_crease or nrm_len <= 1.0e-8 or float(out_vec.dot(nrm)) > 0.0):
            push_dir = -out_vec / out_len
        elif nrm_len > 1.0e-8:
            push_dir = nrm
        else:
            push_dir = Vector((0.0, -1.0, 0.0))
        return -float(dist), loc, push_dir
    push_dir = (
        (out_vec / out_len)
        if out_len > 1.0e-8
        else (nrm if nrm_len > 1.0e-8 else Vector((0.0, -1.0, 0.0)))
    )
    return float(dist), loc, push_dir


def world_space_axes_and_scale(obj: bpy.types.Object) -> tuple[float, Vector, Vector]:
    """Return `(world_scale, up_local, world_rot_inv_z)` from `obj.matrix_world`.

    - `world_scale`: mean absolute axis scale (clamped >= 1e-4) for converting world metric
      distances into local mesh units (`local = metric / world_scale`).
    - `up_local`: normalized local height-functional direction `(M_3x3^T @ world_Z)` so world-Z
      projections remain exact even under non-uniform scale or shear.
    - `world_rot_inv_z`: normalized world +Z rotated into local space via pure inverse rotation.
    """
    mw = obj.matrix_world
    scale_vec = mw.to_scale()
    world_scale = max(1.0e-4, sum(abs(float(s)) for s in scale_vec) / 3.0)
    up_raw = mw.to_3x3().transposed() @ Vector((0.0, 0.0, 1.0))
    up_local = up_raw.normalized() if up_raw.length > 1.0e-8 else Vector((0.0, 0.0, 1.0))
    rot_inv_z_raw = mw.to_quaternion().inverted() @ Vector((0.0, 0.0, 1.0))
    world_rot_inv_z = (
        rot_inv_z_raw.normalized() if rot_inv_z_raw.length > 1.0e-8 else Vector((0.0, 0.0, 1.0))
    )
    return world_scale, up_local, world_rot_inv_z


def check_voxel_budget(
    mesh: bpy.types.Mesh,
    local_voxel_size: float,
    max_voxels: int = 40_000_000,
) -> None:
    """Guard against OOM/hang when a tiny local_voxel_size is applied to a large local-unit mesh."""
    vox = float(local_voxel_size)
    if vox <= 0.0:
        raise ValueError(f"local_voxel_size must be positive, got {local_voxel_size}.")
    if mesh is None or len(mesh.vertices) == 0:
        return
    n_verts = len(mesh.vertices)
    coords = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    pts = coords.reshape((n_verts, 3))
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    dx = float(hi[0] - lo[0])
    dy = float(hi[1] - lo[1])
    dz = float(hi[2] - lo[2])
    est_voxels = max(1.0, dx / vox) * max(1.0, dy / vox) * max(1.0, dz / vox)
    if est_voxels > float(max_voxels):
        raise ValueError(
            f"Voxel Remesh budget exceeded for mesh '{mesh.name}': "
            f"estimated {est_voxels:,.0f} voxels > max_voxels={max_voxels:,} "
            f"(local AABB=({dx:.3f}, {dy:.3f}, {dz:.3f}), local_voxel_size={vox:.5f}). "
            "Check object scale (e.g. cm-unit FBX/UE scale) or increase voxel_size."
        )


def disable_export_modifiers(
    objects: list[bpy.types.Object],
) -> tuple[list[tuple[bpy.types.Modifier, bool, bool]], list[tuple[object, bool]]]:
    """Disable NeDO_*_Cache and post-ARMATURE topology modifiers; return restore tokens.

    Also mutes any animation drivers targeting those modifiers' `show_viewport` /
    `show_render` properties so `scene.frame_set()` cannot silently re-enable them.
    Shared by proxy_collider.py (during capture & bind) and exporter.py (during frame
    evaluation) so target polygon topology is identical across bind and export.
    """
    saved_mods: list[tuple[bpy.types.Modifier, bool, bool]] = []
    saved_drivers: list[tuple[object, bool]] = []
    seen_ptrs: set[int] = set()
    for obj in objects:
        if obj is None or obj.type != "MESH":
            continue
        ptr = obj.as_pointer()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)

        last_armature_idx = -1
        for idx, mod in enumerate(obj.modifiers):
            if mod.type == "ARMATURE":
                last_armature_idx = idx

        disabled_names: set[str] = set()
        for idx, mod in enumerate(obj.modifiers):
            is_nedo_cache = mod.type == "MESH_CACHE" and mod.name.startswith("NeDO_")
            is_topo_after_armature = (
                mod.type in TOPOLOGY_CHANGING_MODIFIER_TYPES and idx > last_armature_idx
            )
            if is_nedo_cache or is_topo_after_armature:
                saved_mods.append((mod, bool(mod.show_viewport), bool(mod.show_render)))
                disabled_names.add(mod.name)
                mod.show_viewport = False
                mod.show_render = False

        if disabled_names and obj.animation_data is not None and obj.animation_data.drivers:
            for fcurve in obj.animation_data.drivers:
                dp = str(getattr(fcurve, "data_path", ""))
                for mname in disabled_names:
                    escaped_dq = mname.replace("\\", "\\\\").replace('"', '\\"')
                    escaped_sq = mname.replace("\\", "\\\\").replace("'", "\\'")
                    if (
                        f'modifiers["{escaped_dq}"].show_viewport' in dp
                        or f'modifiers["{escaped_dq}"].show_render' in dp
                        or f"modifiers['{escaped_sq}'].show_viewport" in dp
                        or f"modifiers['{escaped_sq}'].show_render" in dp
                    ):
                        saved_drivers.append((fcurve, bool(fcurve.mute)))
                        fcurve.mute = True
                        break
    return saved_mods, saved_drivers


def restore_modifiers(
    saved: tuple[list[tuple[bpy.types.Modifier, bool, bool]], list[tuple[object, bool]]]
    | list[tuple[bpy.types.Modifier, bool, bool]],
) -> None:
    """Restore modifier viewport/render flags and driver mute flags saved by disable_export_modifiers."""
    if isinstance(saved, tuple):
        saved_mods, saved_drivers = saved
    else:
        saved_mods, saved_drivers = saved, []
    for fcurve, prev_mute in saved_drivers:
        fcurve.mute = prev_mute
    for mod, sv, sr in saved_mods:
        mod.show_viewport = sv
        mod.show_render = sr


def inspect_mesh_manifold(mesh: bpy.types.Mesh) -> tuple[int, int, int]:
    """Return (boundary_edge_count, non_manifold_edge_count, face_count) for a Mesh."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        boundary = sum(1 for e in bm.edges if len(e.link_faces) == 1)
        non_manifold = sum(1 for e in bm.edges if len(e.link_faces) > 2)
        return boundary, non_manifold, len(bm.faces)
    finally:
        bm.free()


def _extract_vgroup_weights(obj: bpy.types.Object, vgroup_name: str, num_verts: int) -> np.ndarray:
    """Read vertex group weights from obj.data into float32[num_verts]."""
    weights = np.zeros(num_verts, dtype=np.float32)
    if not vgroup_name or vgroup_name not in obj.vertex_groups:
        return weights
    vg_idx = obj.vertex_groups[vgroup_name].index
    src_verts = obj.data.vertices
    limit = min(num_verts, len(src_verts))
    for i in range(limit):
        for g in src_verts[i].groups:
            if g.group == vg_idx:
                weights[i] = float(g.weight)
                break
    return weights


def eval_bind_mesh_with_shapekeys(
    context: bpy.types.Context,
    body_obj: bpy.types.Object,
    rest_frame: int | None = None,
) -> tuple[np.ndarray, bmesh.types.BMesh]:
    """Evaluate `body_obj` in local bind pose WITH active shape keys (ARMATURE & post-topo disabled)."""
    scene = getattr(context, "scene", None)
    orig_frame: int | None = None
    if rest_frame is not None and scene is not None:
        orig_frame = int(scene.frame_current)

    saved_ex = disable_export_modifiers([body_obj])
    saved_arms: list[tuple[bpy.types.Modifier, bool, bool]] = []
    for m in body_obj.modifiers:
        if m.type == "ARMATURE":
            saved_arms.append((m, bool(m.show_viewport), bool(m.show_render)))
            m.show_viewport = False
            m.show_render = False
    try:
        if rest_frame is not None and scene is not None:
            scene.frame_set(int(rest_frame))
            for m, _sv, _sr in saved_arms:
                m.show_viewport = False
                m.show_render = False
        context.view_layer.update()
        dg = context.evaluated_depsgraph_get()
        ev = body_obj.evaluated_get(dg)
        sk_mesh = ev.to_mesh()
        try:
            orig_nv = len(body_obj.data.vertices)
            eval_nv = len(sk_mesh.vertices)
            if eval_nv != orig_nv:
                raise RuntimeError(
                    f"Vertex count mismatch evaluating bind mesh on '{body_obj.name}': "
                    f"evaluated={eval_nv}, original={orig_nv}. "
                    "Move or apply topology-changing modifiers (e.g. MULTIRES, SUBSURF, NODES, BOOLEAN) "
                    "placed before ARMATURE."
                )
            coords = np.empty(eval_nv * 3, dtype=np.float32)
            sk_mesh.vertices.foreach_get("co", coords)
            coords = coords.reshape((-1, 3)).copy()
            bm = bmesh.new()
            bm.from_mesh(sk_mesh)
        finally:
            ev.to_mesh_clear()
    finally:
        for m, sv, sr in saved_arms:
            m.show_viewport = sv
            m.show_render = sr
        restore_modifiers(saved_ex)
        if orig_frame is not None and scene is not None:
            scene.frame_set(orig_frame)
        context.view_layer.update()
    return coords, bm


def transfer_all_vgroups_bind_pose(
    context: bpy.types.Context,
    src_obj: bpy.types.Object,
    dst_obj: bpy.types.Object,
) -> int:
    """Transfer ALL vertex groups (`ALL` -> `NAME`) from `src_obj` to `dst_obj` in bind pose."""
    saved_ex = disable_export_modifiers([src_obj, dst_obj])
    saved_src_arms: list[tuple[bpy.types.Modifier, bool, bool]] = []
    for m in src_obj.modifiers:
        if m.type == "ARMATURE":
            saved_src_arms.append((m, bool(m.show_viewport), bool(m.show_render)))
            m.show_viewport = False
            m.show_render = False

    dst_arm_specs: list[tuple[str, bpy.types.Object | None, bool, bool]] = []
    for m in list(dst_obj.modifiers):
        if m.type == "ARMATURE":
            dst_arm_specs.append(
                (m.name, m.object, bool(m.use_vertex_groups), bool(m.use_deform_preserve_volume))
            )
            dst_obj.modifiers.remove(m)

    try:
        dt = dst_obj.modifiers.new("NeDO_WeightTransfer", "DATA_TRANSFER")
        dt.object = src_obj
        dt.use_vert_data = True
        dt.data_types_verts = {"VGROUP_WEIGHTS"}
        dt.vert_mapping = "POLYINTERP_NEAREST"
        dt.layers_vgroup_select_src = "ALL"
        dt.layers_vgroup_select_dst = "NAME"
        dt.mix_mode = "REPLACE"
        dt.mix_factor = 1.0
        context.view_layer.update()
        with context.temp_override(
            object=dst_obj,
            active_object=dst_obj,
            selected_objects=[dst_obj],
            selected_editable_objects=[dst_obj],
        ):
            bpy.ops.object.datalayout_transfer(modifier=dt.name)
            bpy.ops.object.modifier_apply(modifier=dt.name)
    finally:
        for idx_a, (aname, aobj, use_vg, use_pv) in enumerate(dst_arm_specs):
            am = dst_obj.modifiers.new(aname, "ARMATURE")
            am.object = aobj
            am.use_vertex_groups = use_vg
            am.use_deform_preserve_volume = use_pv
            with context.temp_override(
                object=dst_obj,
                active_object=dst_obj,
                selected_objects=[dst_obj],
                selected_editable_objects=[dst_obj],
            ):
                bpy.ops.object.modifier_move_to_index(modifier=am.name, index=idx_a)
        for m, sv, sr in saved_src_arms:
            m.show_viewport = sv
            m.show_render = sr
        restore_modifiers(saved_ex)
        context.view_layer.update()

    return sum(1 for v in dst_obj.data.vertices if any(g.weight > 1.0e-4 for g in v.groups))


def _infer_outward_axis(
    mesh: bpy.types.Mesh,
    ref_coords: np.ndarray,
    ref_weights: np.ndarray,
    voxel_size: float,
    world_scale: float = 1.0,
    up_local: Vector | None = None,
    inv_rot: object | None = None,
) -> Vector:
    """Infer dominant outward normal axis of the recessed vertex group region."""
    inv_scale = 1.0 / max(float(world_scale), 1.0e-4)
    up_vec = (
        up_local.normalized()
        if up_local is not None and up_local.length > 1.0e-8
        else Vector((0.0, 0.0, 1.0))
    )
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        ensure_outward_normals(bm)

        kd = kdtree.KDTree(len(ref_coords))
        for idx, co in enumerate(ref_coords):
            kd.insert((float(co[0]), float(co[1]), float(co[2])), idx)
        kd.balance()
        radius = max(float(voxel_size) * 4.0, 0.025 * inv_scale)

        acc = Vector((0.0, 0.0, 0.0))
        for v in bm.verts:
            _co, idx, dist = kd.find(v.co)
            if dist <= radius and float(ref_weights[idx]) > 0.2:
                acc += v.normal * float(ref_weights[idx])
        # Project mostly to horizontal plane perpendicular to up_local
        horiz = acc - up_vec * acc.dot(up_vec)
        if horiz.length > 0.35 * max(acc.length, 1.0e-8):
            return horiz.normalized()
        if acc.length > 1.0e-8:
            return acc.normalized()
        if inv_rot is not None:
            fb_world = inv_rot @ Vector((0.0, -1.0, 0.0))
            if fb_world.length > 1.0e-8:
                fb_horiz = fb_world - up_vec * fb_world.dot(up_vec)
                if fb_horiz.length > 1.0e-6:
                    return fb_horiz.normalized()
                return fb_world.normalized()
        fallback = Vector((0.0, -1.0, 0.0))
        fallback = fallback - up_vec * fallback.dot(up_vec)
        if fallback.length <= 1.0e-6:
            fallback = Vector((0.0, 0.0, 1.0))
            fallback = fallback - up_vec * fallback.dot(up_vec)
        return fallback.normalized() if fallback.length > 1.0e-6 else Vector((0.0, -1.0, 0.0))
    finally:
        bm.free()


def _apply_inward_recess(
    proxy_mesh: bpy.types.Mesh,
    ref_coords: np.ndarray,
    ref_weights: np.ndarray,
    recess_depth: float,
    voxel_size: float,
    world_scale: float = 1.0,
) -> int:
    """Legacy radial-normal recess: displace proxy vertices inward along smooth normals."""
    if recess_depth <= 0.0 or len(ref_coords) == 0 or not np.any(ref_weights > 0.0):
        return 0

    inv_scale = 1.0 / max(float(world_scale), 1.0e-4)
    kd = kdtree.KDTree(len(ref_coords))
    for idx, co in enumerate(ref_coords):
        kd.insert((float(co[0]), float(co[1]), float(co[2])), idx)
    kd.balance()

    search_radius = max(float(voxel_size) * 4.0, 0.025 * inv_scale)
    dist_eps = 1.0e-6 * inv_scale

    bm = bmesh.new()
    try:
        bm.from_mesh(proxy_mesh)
        bm.verts.ensure_lookup_table()
        bm.normal_update()

        displaced = 0
        for v in bm.verts:
            neighbors = kd.find_n(v.co, 4)
            w_num = 0.0
            w_den = 0.0
            for _co, idx, dist in neighbors:
                if dist <= search_radius:
                    inv_d = 1.0 / (dist + dist_eps)
                    w_num += inv_d * float(ref_weights[idx])
                    w_den += inv_d
            if w_den <= 0.0:
                continue
            weight = w_num / w_den
            if weight > 1.0e-4:
                v.co = v.co - v.normal * (weight * float(recess_depth))
                displaced += 1

        bm.normal_update()
        bm.to_mesh(proxy_mesh)
        proxy_mesh.update()
        return displaced
    finally:
        bm.free()


def _apply_monotonic_recess_displacement(
    proxy_obj: bpy.types.Object,
    ref_coords: np.ndarray,
    ref_weights: np.ndarray,
    recess_depth: float,
    voxel_size: float,
    outward_dir: Vector | None = None,
    world_scale: float = 1.0,
    up_local: Vector | None = None,
) -> tuple[int, dict[str, object]]:
    """Apply a single monotonic ribcage/pelvis flattening pass without remeshing yet."""
    if recess_depth <= 0.0 or len(ref_coords) == 0 or not np.any(ref_weights > 0.05):
        return 0, {}

    inv_scale = 1.0 / max(float(world_scale), 1.0e-4)
    up_vec = (
        up_local.normalized()
        if up_local is not None and up_local.length > 1.0e-8
        else Vector((0.0, 0.0, 1.0))
    )
    inv_rot_3x3 = None
    mw = getattr(proxy_obj, "matrix_world", None)
    if mw is not None:
        try:
            inv_rot_3x3 = mw.inverted().to_3x3()
        except ValueError:
            inv_rot_3x3 = mw.inverted_safe().to_3x3()
    fdir = (
        outward_dir.normalized()
        if outward_dir is not None and outward_dir.length > 1.0e-8
        else _infer_outward_axis(
            proxy_obj.data,
            ref_coords,
            ref_weights,
            voxel_size,
            world_scale=world_scale,
            up_local=up_vec,
            inv_rot=inv_rot_3x3,
        )
    )
    lat_raw = up_vec.cross(fdir)
    if lat_raw.length <= 1.0e-6:
        alt = Vector((1.0, 0.0, 0.0)) if abs(up_vec.x) < 0.9 else Vector((0.0, 1.0, 0.0))
        lat_raw = up_vec.cross(alt)
    lateral_local = lat_raw.normalized()

    f_np = np.array([fdir.x, fdir.y, fdir.z], dtype=np.float32)
    up_np = np.array([up_vec.x, up_vec.y, up_vec.z], dtype=np.float32)
    lat_np = np.array([lateral_local.x, lateral_local.y, lateral_local.z], dtype=np.float32)

    active_mask = ref_weights >= 0.20
    if int(np.sum(active_mask)) < 8:
        active_mask = ref_weights > 0.05
    if not np.any(active_mask):
        return 0, {}

    lat_proj = ref_coords @ lat_np
    up_proj = ref_coords @ up_np
    front_proj = ref_coords @ f_np

    reg_lat = lat_proj[active_mask]
    reg_up = up_proj[active_mask]
    reg_fp = front_proj[active_mask]

    bx_min, bx_max = float(reg_lat.min()), float(reg_lat.max())
    bz_min, bz_max = float(reg_up.min()), float(reg_up.max())
    x_mid = 0.5 * (bx_min + bx_max)
    x_half = max(0.5 * (bx_max - bx_min), 0.03 * inv_scale)

    # Measure natural anatomical wall immediately below and above the protruding dome
    under_mask = (
        (np.abs(lat_proj - x_mid) <= x_half * 0.85)
        & (up_proj >= bz_min - 0.04 * inv_scale)
        & (up_proj < bz_min - 0.005 * inv_scale)
    )
    upper_mask = (
        (np.abs(lat_proj - x_mid) <= x_half * 0.85)
        & (up_proj > bz_max + 0.005 * inv_scale)
        & (up_proj <= bz_max + 0.04 * inv_scale)
    )
    base_lo = (
        float(np.percentile(front_proj[under_mask], 90.0))
        if np.any(under_mask)
        else float(np.percentile(reg_fp, 15.0))
    )
    base_hi = (
        float(np.percentile(front_proj[upper_mask], 90.0))
        if np.any(upper_mask)
        else float(np.percentile(reg_fp, 15.0))
    )
    # Clamp wall inset so thin synthetic test meshes never invert front-through-back:
    # cap inset relative to local torso front-to-back thickness along fdir.
    band_mask = (
        (np.abs(lat_proj - x_mid) <= x_half)
        & (up_proj >= bz_min)
        & (up_proj <= bz_max)
    )
    band_fp = front_proj[band_mask] if np.any(band_mask) else front_proj
    back_wall_fp = float(np.percentile(band_fp, 5.0))
    safe_floor = back_wall_fp + max(float(voxel_size) * 2.5, 0.025 * inv_scale)

    # Compute sloped target front plane inset by `recess_depth`.
    # When the upper border already slopes naturally inward (anatomical chest), a 0.60 upper factor
    # preserves natural sternum contour; on vertical/flat walls, apply full `recess_depth` evenly.
    upper_factor = 1.0 if base_hi >= (base_lo - 0.008 * inv_scale) else 0.60
    wall_lo = max(safe_floor, base_lo - float(recess_depth))
    wall_hi = max(safe_floor, base_hi - float(recess_depth) * upper_factor)

    def _target_fp_at_z(z_val: float) -> float:
        tz = max(0.0, min(1.0, (z_val - bz_min) / max(bz_max - bz_min, 1.0e-4 * inv_scale)))
        return wall_lo + (wall_hi - wall_lo) * tz

    kd = kdtree.KDTree(len(ref_coords))
    for idx, co in enumerate(ref_coords):
        kd.insert((float(co[0]), float(co[1]), float(co[2])), idx)
    kd.balance()
    search_radius = max(float(voxel_size) * 4.5, 0.03 * inv_scale)
    dist_eps = 1.0e-6 * inv_scale

    bm = bmesh.new()
    displaced = 0
    try:
        bm.from_mesh(proxy_obj.data)
        bm.verts.ensure_lookup_table()

        pad_x = 0.014 * inv_scale
        pad_x_in = 0.012 * inv_scale
        pad_z_lo = 0.022 * inv_scale
        pad_z_lo_in = 0.015 * inv_scale
        pad_z_hi = 0.014 * inv_scale
        pad_z_hi_in = 0.012 * inv_scale
        for v in bm.verts:
            co = v.co
            fp = float(co.dot(fdir))
            # Only affect vertices on the front half of the torso/pelvis relative to wall plane
            if fp < safe_floor:
                continue
            neighbors = kd.find_n(co, 4)
            w_num = 0.0
            w_den = 0.0
            for _rco, ridx, dist in neighbors:
                if dist <= search_radius:
                    inv_d = 1.0 / (dist + dist_eps)
                    w_num += inv_d * float(ref_weights[ridx])
                    w_den += inv_d
            w_vg = (w_num / w_den) if w_den > 0.0 else 0.0
            co_lat = float(co.dot(lateral_local))
            co_up = float(co.dot(up_vec))
            in_x = smoothstep_scalar(bx_min - pad_x, bx_min + pad_x_in, co_lat) * (
                1.0 - smoothstep_scalar(bx_max - pad_x_in, bx_max + pad_x, co_lat)
            )
            in_z = smoothstep_scalar(bz_min - pad_z_lo, bz_min + pad_z_lo_in, co_up) * (
                1.0 - smoothstep_scalar(bz_max - pad_z_hi_in, bz_max + pad_z_hi, co_up)
            )
            spatial_w = in_x * in_z
            blend = max(min(1.0, w_vg * 1.45), spatial_w)
            blend = blend * blend * (3.0 - 2.0 * blend)
            target_fp = _target_fp_at_z(co_up)
            if blend > 0.01 and fp > target_fp:
                v.co = co - fdir * ((fp - target_fp) * blend)
                displaced += 1

        ensure_outward_normals(bm)
        bm.to_mesh(proxy_obj.data)
        proxy_obj.data.update()
    finally:
        bm.free()

    if displaced == 0:
        return 0, {}

    info: dict[str, object] = {
        "outward_dir": [round(float(fdir.x), 6), round(float(fdir.y), 6), round(float(fdir.z), 6)],
        "up_dir": [round(float(up_vec.x), 6), round(float(up_vec.y), 6), round(float(up_vec.z), 6)],
        "lateral_dir": [
            round(float(lateral_local.x), 6),
            round(float(lateral_local.y), 6),
            round(float(lateral_local.z), 6),
        ],
        "wall_lo_hi": [round(wall_lo, 6), round(wall_hi, 6)],
        "z_lo_hi": [round(bz_min, 6), round(bz_max, 6)],
        "x_lo_hi": [round(bx_min, 6), round(bx_max, 6)],
        "displaced_verts": displaced,
    }
    return displaced, info


def _remesh_after_monotonic_recess(
    context: bpy.types.Context,
    proxy_obj: bpy.types.Object,
    *,
    voxel_size: float,
) -> None:
    """Run clean second Voxel Remesh + light smooth to erase overhang creases after recess."""
    check_voxel_budget(proxy_obj.data, float(voxel_size))
    rm2 = proxy_obj.modifiers.new("NeDO_CleanRecessRemesh", "REMESH")
    rm2.mode = "VOXEL"
    rm2.voxel_size = float(voxel_size)
    if hasattr(rm2, "use_smooth_shade"):
        rm2.use_smooth_shade = True

    sm2 = proxy_obj.modifiers.new("NeDO_CleanRecessSmooth", "SMOOTH")
    sm2.factor = 0.35
    sm2.iterations = 2

    clean_data: bpy.types.Mesh | None = None
    try:
        context.view_layer.update()
        dg2 = context.evaluated_depsgraph_get()
        ev2 = proxy_obj.evaluated_get(dg2)
        tmp_m2 = ev2.to_mesh()
        try:
            clean_data = bpy.data.meshes.new(f"{proxy_obj.name}_FoldFree")
            bm2 = bmesh.new()
            try:
                bm2.from_mesh(tmp_m2)
                ensure_outward_normals(bm2)
                bm2.to_mesh(clean_data)
            finally:
                bm2.free()
        finally:
            ev2.to_mesh_clear()
    except Exception:
        if clean_data is not None and clean_data.users == 0:
            bpy.data.meshes.remove(clean_data)
        raise
    finally:
        if sm2.name in proxy_obj.modifiers:
            proxy_obj.modifiers.remove(sm2)
        if rm2.name in proxy_obj.modifiers:
            proxy_obj.modifiers.remove(rm2)

    old_data = proxy_obj.data
    proxy_obj.data = clean_data
    if old_data is not None and old_data.users == 0:
        bpy.data.meshes.remove(old_data)

    if len(clean_data.polygons) > 0:
        clean_data.polygons.foreach_set("use_smooth", [True] * len(clean_data.polygons))
        clean_data.update()

    b2, nm2, fc2 = inspect_mesh_manifold(clean_data)
    if fc2 == 0 or b2 > 0 or nm2 > 0:
        raise RuntimeError(
            f"Fold-free recessed proxy '{proxy_obj.name}' is not watertight "
            f"(faces={fc2}, boundary_edges={b2}, non_manifold_edges={nm2})."
        )


def _apply_monotonic_recess_and_remesh(
    context: bpy.types.Context,
    proxy_obj: bpy.types.Object,
    ref_coords: np.ndarray,
    ref_weights: np.ndarray,
    recess_depth: float,
    voxel_size: float,
    outward_dir: Vector | None = None,
    world_scale: float = 1.0,
    up_local: Vector | None = None,
) -> tuple[int, dict[str, object]]:
    """Fold-free monotonic ribcage/pelvis flattening + second Voxel Remesh (M3 Lesson 1)."""
    displaced, info = _apply_monotonic_recess_displacement(
        proxy_obj,
        ref_coords=ref_coords,
        ref_weights=ref_weights,
        recess_depth=recess_depth,
        voxel_size=voxel_size,
        outward_dir=outward_dir,
        world_scale=world_scale,
        up_local=up_local,
    )
    if displaced == 0:
        return 0, {}
    _remesh_after_monotonic_recess(context, proxy_obj, voxel_size=voxel_size)
    return displaced, info


def _cap_boundary_loops_fan(bm: bmesh.types.BMesh) -> int:
    """Close open boundary edge loops cleanly using holes_fill -> triangle_fill -> closed fan fallback."""
    bm.edges.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    boundary_edges = [e for e in bm.edges if len(e.link_faces) == 1]
    if not boundary_edges:
        return 0

    faces_before = len(bm.faces)
    # 1. Prefer Blender's native holes_fill across all loop sizes, then beauty-triangulate
    #    the newly created cap n-gons so concave cross-sections never fold or break Surface Deform.
    try:
        res_hf = bmesh.ops.holes_fill(bm, edges=boundary_edges, sides=0)
        new_cap_faces = [
            f
            for f in (res_hf.get("faces") or ())
            if isinstance(f, bmesh.types.BMFace) and f.is_valid and len(f.verts) > 3
        ]
        if new_cap_faces:
            bmesh.ops.triangulate(
                bm, faces=new_cap_faces, quad_method="BEAUTY", ngon_method="BEAUTY"
            )
    except Exception:
        pass

    bm.edges.ensure_lookup_table()
    capped = 1 if len(bm.faces) > faces_before else 0

    # 2. Trace remaining oriented boundary loops (handles pinch/figure-8 vertices with >=4 boundary edges)
    remaining_edges = {e for e in bm.edges if len(e.link_faces) == 1}
    if remaining_edges:
        # Build oriented boundary half-edges: opposite to the adjacent face's winding direction
        outgoing: dict[bmesh.types.BMVert, list[tuple[bmesh.types.BMEdge, bmesh.types.BMVert]]] = {}
        edge_dir: dict[bmesh.types.BMEdge, tuple[bmesh.types.BMVert, bmesh.types.BMVert]] = {}
        for e in remaining_edges:
            f = e.link_faces[0]
            v0, v1 = e.verts[0], e.verts[1]
            src_v, dst_v = v0, v1
            for loop in f.loops:
                if loop.edge == e:
                    # Face traverses loop.vert -> loop.link_loop_next.vert; hole boundary runs reversed
                    src_v = loop.link_loop_next.vert
                    dst_v = loop.vert
                    break
            edge_dir[e] = (src_v, dst_v)
            outgoing.setdefault(src_v, []).append((e, dst_v))

        used_edges: set[bmesh.types.BMEdge] = set()
        for start_e in list(remaining_edges):
            if start_e in used_edges or len(start_e.link_faces) != 1:
                continue
            start_v, next_v = edge_dir[start_e]
            used_edges.add(start_e)
            loop_edges = [start_e]
            loop_verts = [start_v, next_v]
            closed = False

            max_steps = len(remaining_edges) + 2
            for _ in range(max_steps):
                cur_v = loop_verts[-1]
                if cur_v == start_v:
                    closed = True
                    loop_verts.pop()
                    break
                cands = [
                    (cand_e, cand_dst)
                    for cand_e, cand_dst in outgoing.get(cur_v, ())
                    if cand_e not in used_edges and len(cand_e.link_faces) == 1
                ]
                if not cands:
                    break
                if len(cands) == 1:
                    nxt_e, nxt_v = cands[0]
                else:
                    # Pinch/figure-8 vertex: pick outgoing edge closing the tightest local turn
                    prev_dir = cur_v.co - loop_verts[-2].co
                    prev_len = prev_dir.length
                    prev_u = prev_dir / prev_len if prev_len > 1.0e-8 else Vector((1.0, 0.0, 0.0))
                    best_score = -2.0
                    nxt_e, nxt_v = cands[0]
                    for ce, cv in cands:
                        step_v = cv.co - cur_v.co
                        slen = step_v.length
                        score = float(prev_u.dot(step_v / slen)) if slen > 1.0e-8 else -1.0
                        if cv == start_v:
                            score += 0.5
                        if score > best_score:
                            best_score = score
                            nxt_e, nxt_v = ce, cv
                used_edges.add(nxt_e)
                loop_edges.append(nxt_e)
                if nxt_v == start_v:
                    closed = True
                    break
                if nxt_v in loop_verts:
                    # Closed a sub-loop starting at a pinch vertex; slice strictly to the closed ring
                    sub_idx = loop_verts.index(nxt_v)
                    loop_verts = loop_verts[sub_idx:]
                    loop_edges = loop_edges[sub_idx:]
                    closed = True
                    break
                loop_verts.append(nxt_v)

            if not closed or len(loop_verts) < 3:
                continue

            # Prefer triangle_fill on the single closed loop before centroid-fan fallback
            filled = False
            try:
                res_tf = bmesh.ops.triangle_fill(
                    bm, use_beauty=True, use_dissolve=False, edges=loop_edges
                )
                if res_tf.get("geom"):
                    filled = all(len(e.link_faces) != 1 for e in loop_edges if e.is_valid)
            except Exception:
                filled = False

            if not filled:
                open_loop_edges = [e for e in loop_edges if e.is_valid and len(e.link_faces) == 1]
                if open_loop_edges:
                    center_co = sum((v.co for v in loop_verts), Vector((0.0, 0.0, 0.0))) / float(
                        len(loop_verts)
                    )
                    cv = bm.verts.new(center_co)
                    n_lv = len(loop_verts)
                    for i in range(n_lv):
                        v0 = loop_verts[i]
                        v1 = loop_verts[(i + 1) % n_lv]
                        if v0 == v1 or v0 == cv or v1 == cv:
                            continue
                        try:
                            bm.faces.new((v0, v1, cv))
                        except ValueError:
                            pass
            capped += 1

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()
    return capped


def _apply_collider_scope_crop(
    mesh: bpy.types.Mesh,
    body_obj: bpy.types.Object,
    ref_coords: np.ndarray,
    *,
    collider_scope: str = "FULL_BODY",
    collider_vgroup: str = "",
    collider_z_min: float = 0.0,
    collider_z_max: float = 1.0,
    up_local: Vector | None = None,
    world_scale: float = 1.0,
) -> dict[str, object]:
    """Crop `mesh` in-place to the requested collider scope and cap open cross-sections."""
    scope = str(collider_scope or "FULL_BODY").upper().strip()
    if scope == "FULL_BODY":
        return {"scope": "FULL_BODY", "cropped": False, "kept_faces": len(mesh.polygons)}

    nv = len(ref_coords)
    if nv == 0 or len(mesh.polygons) == 0:
        return {"scope": scope, "cropped": False, "kept_faces": 0}

    ws = max(1.0e-4, float(world_scale))
    inv_scale = 1.0 / ws
    up_vec = (
        np.array([float(up_local.x), float(up_local.y), float(up_local.z)], dtype=np.float64)
        if up_local is not None and up_local.length > 1.0e-8
        else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    )
    up_vec = up_vec / max(float(np.linalg.norm(up_vec)), 1.0e-8)
    z_proj = ref_coords.astype(np.float64) @ up_vec
    z_lo = float(z_proj.min())
    z_hi = float(z_proj.max())
    z_span = max(z_hi - z_lo, 1.0e-5)
    z_norm = (z_proj - z_lo) / z_span

    keep_vert = np.ones(nv, dtype=bool)
    if scope == "TORSO_AND_ARMS":
        # Pelvis/upper-thigh through shoulders & arms; drops lower legs/feet & head
        keep_vert = (z_norm >= 0.42) & (z_norm <= 0.87)
    elif scope == "HEIGHT_RANGE":
        lo_f = max(0.0, min(1.0, float(collider_z_min)))
        hi_f = max(0.0, min(1.0, float(collider_z_max)))
        if hi_f <= lo_f + 0.02:
            raise ValueError(
                f"Invalid HEIGHT_RANGE [{lo_f:.2f}, {hi_f:.2f}]: z_max must exceed z_min by > 0.02."
            )
        keep_vert = (z_norm >= lo_f) & (z_norm <= hi_f)
    elif scope == "INCLUDE_VGROUP":
        vg_name = str(collider_vgroup or "").strip()
        if not vg_name or vg_name not in body_obj.vertex_groups:
            raise ValueError(
                f"Collider INCLUDE_VGROUP '{vg_name}' not found on body '{body_obj.name}'."
            )
        w = _extract_vgroup_weights(body_obj, vg_name, nv)
        keep_vert = w >= 0.25
        if not np.any(keep_vert):
            raise ValueError(f"Collider INCLUDE_VGROUP '{vg_name}' has no vertices with weight >= 0.25.")
    elif scope == "EXCLUDE_VGROUP":
        vg_name = str(collider_vgroup or "").strip()
        if not vg_name or vg_name not in body_obj.vertex_groups:
            raise ValueError(
                f"Collider EXCLUDE_VGROUP '{vg_name}' not found on body '{body_obj.name}'."
            )
        w = _extract_vgroup_weights(body_obj, vg_name, nv)
        keep_vert = w < 0.50
        if not np.any(keep_vert):
            raise ValueError(f"Collider EXCLUDE_VGROUP '{vg_name}' excluded all vertices.")
    else:
        raise ValueError(f"Unsupported collider_scope: {collider_scope!r}")

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        del_faces = []
        for f in bm.faces:
            in_cnt = sum(1 for v in f.verts if v.index < nv and bool(keep_vert[v.index]))
            if scope == "EXCLUDE_VGROUP":
                # Delete any face touching an excluded vertex so no 1-ring fringe leaks
                if in_cnt < len(f.verts):
                    del_faces.append(f)
            else:
                if in_cnt == 0:
                    del_faces.append(f)

        if len(del_faces) >= len(bm.faces):
            raise ValueError(
                f"Collider scope '{scope}' removed all faces on '{body_obj.name}'. "
                "Widen the selection or height range."
            )
        if del_faces:
            bmesh.ops.delete(bm, geom=del_faces, context="FACES")
            loose_edges = [e for e in bm.edges if len(e.link_faces) == 0]
            if loose_edges:
                bmesh.ops.delete(bm, geom=loose_edges, context="EDGES")
            loose_verts = [v for v in bm.verts if len(v.link_faces) == 0]
            if loose_verts:
                bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")

            # Expand open thin-shell patches slightly if user selected a single-sided patch
            # so Voxel Remesh always sees a positive enclosed volume!
            bm.edges.ensure_lookup_table()
            capped = _cap_boundary_loops_fan(bm)
            ensure_outward_normals(bm)
            metric_vol = abs(float(bm.calc_volume(signed=True))) * (ws ** 3)
            if metric_vol < 1.0e-7:
                # Fallback: solidify open thin sheet inward using metric-scaled thickness
                orig_faces = list(bm.faces)
                bmesh.ops.solidify(bm, geom=orig_faces, thickness=0.012 * inv_scale)
                ensure_outward_normals(bm)

            bm.to_mesh(mesh)
            mesh.update()
            return {
                "scope": scope,
                "cropped": True,
                "kept_faces": len(mesh.polygons),
                "capped_loops": int(capped),
                "vgroup": str(collider_vgroup or ""),
                "z_range": [round(float(collider_z_min), 3), round(float(collider_z_max), 3)],
            }
        return {"scope": scope, "cropped": False, "kept_faces": len(mesh.polygons)}
    finally:
        bm.free()


def _compute_recess_offset_keep_zones(
    proxy_mesh: bpy.types.Mesh,
    body_obj: bpy.types.Object,
    ref_coords: np.ndarray,
    resolved_passes: list[dict[str, object]],
    *,
    local_voxel: float,
    world_scale: float,
    up_local: Vector,
    inv_rot_3x3: object | None = None,
) -> list[dict[str, object]]:
    """Compute front-side exclusion boxes for each recess pass so positive surface offsets never push into soft cages."""
    zones: list[dict[str, object]] = []
    if not resolved_passes or len(ref_coords) == 0:
        return zones

    inv_scale = 1.0 / max(float(world_scale), 1.0e-4)
    up_vec = (
        up_local.normalized()
        if up_local is not None and up_local.length > 1.0e-8
        else Vector((0.0, 0.0, 1.0))
    )
    up_np = np.array([up_vec.x, up_vec.y, up_vec.z], dtype=np.float32)

    for p_spec in resolved_passes:
        p_vg = str(p_spec["recess_vgroup"])
        p_weights = _extract_vgroup_weights(body_obj, p_vg, len(ref_coords))
        active = p_weights >= 0.20
        if int(np.sum(active)) < 8:
            active = p_weights > 0.05
        if not np.any(active):
            continue
        p_out = p_spec.get("outward_dir")
        fdir = (
            p_out.normalized()
            if isinstance(p_out, Vector) and p_out.length > 1.0e-8
            else _infer_outward_axis(
                proxy_mesh,
                ref_coords,
                p_weights,
                local_voxel,
                world_scale=world_scale,
                up_local=up_vec,
                inv_rot=inv_rot_3x3,
            )
        )
        lat_raw = up_vec.cross(fdir)
        if lat_raw.length <= 1.0e-6:
            alt = Vector((1.0, 0.0, 0.0)) if abs(up_vec.x) < 0.9 else Vector((0.0, 1.0, 0.0))
            lat_raw = up_vec.cross(alt)
        lat_vec = lat_raw.normalized()

        f_np = np.array([fdir.x, fdir.y, fdir.z], dtype=np.float32)
        lat_np = np.array([lat_vec.x, lat_vec.y, lat_vec.z], dtype=np.float32)
        lat_proj = ref_coords @ lat_np
        up_proj = ref_coords @ up_np
        front_proj = ref_coords @ f_np

        reg_lat = lat_proj[active]
        reg_up = up_proj[active]
        bx_min, bx_max = float(reg_lat.min()), float(reg_lat.max())
        bz_min, bz_max = float(reg_up.min()), float(reg_up.max())
        x_mid = 0.5 * (bx_min + bx_max)
        x_half = max(0.5 * (bx_max - bx_min), 0.03 * inv_scale)
        band = (np.abs(lat_proj - x_mid) <= x_half) & (up_proj >= bz_min) & (up_proj <= bz_max)
        band_fp = front_proj[band] if np.any(band) else front_proj
        mid_fp = float(np.percentile(band_fp, 45.0))
        zones.append(
            {
                "fdir": fdir,
                "lat_vec": lat_vec,
                "up_vec": up_vec,
                "bx_min": bx_min,
                "bx_max": bx_max,
                "bz_min": bz_min,
                "bz_max": bz_max,
                "mid_fp": mid_fp,
                "inv_scale": inv_scale,
            }
        )
    return zones


def _apply_surface_offset_local(
    mesh: bpy.types.Mesh,
    offset_local: float,
    *,
    min_thickness_local: float = 0.0,
    recess_exclude_zones: list[dict[str, object]] | None = None,
) -> None:
    """Shift watertight proxy vertices along smooth normals (with medial-axis inward clamp).

    When `offset_local > 0` and `recess_exclude_zones` are provided, positive outward expansion
    smoothly tapers to `0` across recessed soft-cage pockets and their immediate rim collars so
    the proxy offset never intrudes into or floats soft-body cages forward.
    """
    off = float(offset_local)
    if abs(off) <= 1.0e-6 or len(mesh.vertices) == 0:
        return
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        ensure_outward_normals(bm)
        bm.verts.ensure_lookup_table()
        bm.normal_update()

        if off < 0.0:
            # Clamp inward displacement per-vertex against the opposite wall so thin appendages
            # (e.g. fingers) never cross/invert before Voxel Remesh.
            bvh = BVHTree.FromBMesh(bm)
            req_in = -off
            eps = max(1.0e-5, min_thickness_local * 0.05)
            min_wall = max(0.0, float(min_thickness_local))
            new_cos: list[Vector] = []
            for v in bm.verts:
                if v.normal.length > 1.0e-8:
                    n = v.normal.normalized()
                    loc, _hn, _idx, hit_dist = bvh.ray_cast(v.co - n * eps, -n)
                    step = req_in
                    if loc is not None and hit_dist is not None:
                        safe_in = max(0.0, 0.42 * float(hit_dist) - 0.5 * min_wall)
                        step = min(req_in, safe_in)
                    new_cos.append(v.co - n * step)
                else:
                    new_cos.append(v.co.copy())
            for v, co in zip(bm.verts, new_cos):
                v.co = co
        else:
            zones = recess_exclude_zones or []
            for v in bm.verts:
                if v.normal.length <= 1.0e-8:
                    continue
                gain = 1.0
                if zones:
                    co = v.co
                    for z in zones:
                        fdir: Vector = z["fdir"]  # type: ignore[assignment]
                        lat_vec: Vector = z["lat_vec"]  # type: ignore[assignment]
                        up_vec: Vector = z["up_vec"]  # type: ignore[assignment]
                        inv_s = float(z["inv_scale"])
                        mid_fp = float(z["mid_fp"])
                        fp = float(co.dot(fdir))
                        if fp <= mid_fp:
                            continue
                        lat_c = float(co.dot(lat_vec))
                        up_c = float(co.dot(up_vec))
                        inner_pad = 0.024 * inv_s
                        outer_pad = 0.048 * inv_s
                        in_x = smoothstep_scalar(
                            float(z["bx_min"]) - outer_pad,
                            float(z["bx_min"]) - inner_pad,
                            lat_c,
                        ) * (
                            1.0
                            - smoothstep_scalar(
                                float(z["bx_max"]) + inner_pad,
                                float(z["bx_max"]) + outer_pad,
                                lat_c,
                            )
                        )
                        in_z = smoothstep_scalar(
                            float(z["bz_min"]) - outer_pad,
                            float(z["bz_min"]) - inner_pad,
                            up_c,
                        ) * (
                            1.0
                            - smoothstep_scalar(
                                float(z["bz_max"]) + inner_pad,
                                float(z["bz_max"]) + outer_pad,
                                up_c,
                            )
                        )
                        in_f = smoothstep_scalar(mid_fp, mid_fp + 0.025 * inv_s, fp)
                        mask_z = in_x * in_z * in_f
                        gain = min(gain, 1.0 - mask_z)
                        if gain <= 1.0e-4:
                            gain = 0.0
                            break
                if gain > 1.0e-4:
                    v.co += v.normal.normalized() * (off * gain)

        bm.normal_update()
        bm.to_mesh(mesh)
        mesh.update()
    finally:
        bm.free()


def _fill_open_boundaries_for_remesh(mesh: bpy.types.Mesh) -> None:
    """Close open boundary loops (e.g. MMD neck/wrist openings) before Voxel Remesh."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.edges.ensure_lookup_table()
        boundary_edges = [e for e in bm.edges if len(e.link_faces) == 1]
        if boundary_edges:
            _cap_boundary_loops_fan(bm)
            bm.to_mesh(mesh)
            mesh.update()
    finally:
        bm.free()


def _bake_voxel_remesh(
    context: bpy.types.Context,
    proxy_obj: bpy.types.Object,
    voxel_size: float,
    mesh_name: str,
) -> bpy.types.Mesh:
    """Apply Voxel Remesh via depsgraph bake and verify watertight outward-oriented result."""
    check_voxel_budget(proxy_obj.data, float(voxel_size))
    remesh_mod = proxy_obj.modifiers.new("NeDO_VoxelRemesh", "REMESH")
    remesh_mod.mode = "VOXEL"
    remesh_mod.voxel_size = float(voxel_size)
    if hasattr(remesh_mod, "use_smooth_shade"):
        remesh_mod.use_smooth_shade = True

    remeshed_data: bpy.types.Mesh | None = None
    try:
        context.view_layer.update()
        depsgraph = context.evaluated_depsgraph_get()
        eval_proxy = proxy_obj.evaluated_get(depsgraph)
        remeshed_tmp = eval_proxy.to_mesh()
        try:
            remeshed_data = bpy.data.meshes.new(mesh_name)
            bm_out = bmesh.new()
            try:
                bm_out.from_mesh(remeshed_tmp)
                ensure_outward_normals(bm_out)
                bm_out.to_mesh(remeshed_data)
            finally:
                bm_out.free()
        finally:
            eval_proxy.to_mesh_clear()
    except Exception:
        if remeshed_data is not None and remeshed_data.users == 0:
            bpy.data.meshes.remove(remeshed_data)
        raise
    finally:
        if remesh_mod.name in proxy_obj.modifiers:
            proxy_obj.modifiers.remove(remesh_mod)

    old_data = proxy_obj.data
    proxy_obj.data = remeshed_data
    if old_data is not None and old_data.users == 0:
        bpy.data.meshes.remove(old_data)

    if len(remeshed_data.polygons) > 0:
        remeshed_data.polygons.foreach_set("use_smooth", [True] * len(remeshed_data.polygons))
        remeshed_data.update()

    boundary_edges, non_manifold_edges, face_count = inspect_mesh_manifold(remeshed_data)
    if face_count == 0 or boundary_edges > 0 or non_manifold_edges > 0:
        raise RuntimeError(
            f"Generated proxy '{proxy_obj.name}' is not watertight "
            f"(faces={face_count}, boundary_edges={boundary_edges}, "
            f"non_manifold_edges={non_manifold_edges}). "
            f"Try adjusting proxy_voxel_size (local_voxel_size={voxel_size:.4f})."
        )
    return remeshed_data


def _strip_soft_bone_weights_on_recess(
    proxy_obj: bpy.types.Object,
    recess_vgroup: str,
    strip_bone_vgroups: Iterable[str],
    anchor_bone: str,
    region_box: tuple[float, float, float, float] | None = None,
    world_scale: float = 1.0,
    lateral_local: Vector | None = None,
    up_local: Vector | None = None,
    deform_bone_names: set[str] | None = None,
) -> int:
    """Reassign soft-bone weights inside the recessed pocket onto the rigid anchor bone.

    Non-bone selection masks (e.g. ``NeDO_Sel_*`` from ``BOUNDS`` / ``CUSTOM`` regions)
    are strictly excluded via ``deform_bone_names`` so selection weights are never
    converted into spurious bone weights on the proxy collider.
    """
    if deform_bone_names is None:
        inferred_bones: set[str] = set()
        for mod in proxy_obj.modifiers:
            if mod.type == "ARMATURE" and mod.object is not None and mod.object.type == "ARMATURE":
                inferred_bones.update(
                    b.name for b in mod.object.data.bones if getattr(b, "use_deform", True)
                )
        if inferred_bones:
            deform_bone_names = inferred_bones

    strip_ids = {
        proxy_obj.vertex_groups[n].index
        for n in strip_bone_vgroups
        if n
        and n in proxy_obj.vertex_groups
        and n != anchor_bone
        and (deform_bone_names is None or n in deform_bone_names)
    }
    if not strip_ids or not anchor_bone:
        return 0
    if deform_bone_names is not None and anchor_bone not in deform_bone_names:
        return 0
    if anchor_bone not in proxy_obj.vertex_groups:
        proxy_obj.vertex_groups.new(name=anchor_bone)
    anchor_idx = proxy_obj.vertex_groups[anchor_bone].index
    w_rec = _extract_vgroup_weights(proxy_obj, recess_vgroup, len(proxy_obj.data.vertices))

    inv_scale = 1.0 / max(float(world_scale), 1.0e-4)
    lat_vec = (
        lateral_local.normalized()
        if lateral_local is not None and lateral_local.length > 1.0e-8
        else Vector((1.0, 0.0, 0.0))
    )
    up_vec = (
        up_local.normalized()
        if up_local is not None and up_local.length > 1.0e-8
        else Vector((0.0, 0.0, 1.0))
    )
    pad_lat = 0.02 * inv_scale
    pad_up_lo = 0.025 * inv_scale
    pad_up_hi = 0.02 * inv_scale

    stripped = 0
    for i, v in enumerate(proxy_obj.data.vertices):
        in_box = False
        if region_box is not None:
            bx0, bx1, bz0, bz1 = region_box
            co_lat = float(v.co.dot(lat_vec))
            co_up = float(v.co.dot(up_vec))
            in_box = (bx0 - pad_lat <= co_lat <= bx1 + pad_lat) and (
                bz0 - pad_up_lo <= co_up <= bz1 + pad_up_hi
            )
        if w_rec[i] > 0.02 or in_box:
            removed_w = 0.0
            for g in list(v.groups):
                if g.group in strip_ids:
                    removed_w += float(g.weight)
                    proxy_obj.vertex_groups[g.group].remove([i])
            if removed_w > 0.0:
                proxy_obj.vertex_groups[anchor_idx].add([i], removed_w, "ADD")
                stripped += 1
    return stripped


def create_watertight_proxy(
    context: bpy.types.Context,
    body_obj: bpy.types.Object,
    voxel_size: float = 0.008,
    recess_vgroup: str = "",
    recess_depth: float = 0.024,
    rest_frame: int | None = None,
    *,
    recess_mode: str = "MONOTONIC_REMESH",
    outward_dir: Vector | None = None,
    strip_bone_vgroups: Iterable[str] | None = None,
    anchor_bone: str = "",
    prefer_armature_bind: bool = False,
    recess_passes: list[dict[str, object]] | None = None,
    collider_scope: str = "FULL_BODY",
    collider_vgroup: str = "",
    collider_z_min: float = 0.0,
    collider_z_max: float = 1.0,
    surface_offset_m: float = 0.0,
) -> bpy.types.Object:
    """Build a closed manifold proxy collider bound to `body_obj`.

    Steps:
    1. Evaluate `body_obj` at rest frame (with `NeDO_*` caches, post-ARMATURE topology
       modifiers, and their controlling drivers temporarily disabled).
    2. Cap open boundary loops, apply Voxel Remesh (`voxel_size`), verify closed manifold.
    3. Optionally apply one or more cumulative recess passes (`MONOTONIC_REMESH` fold-free
       default or `RADIAL_NORMAL`), e.g. both Bust (-Y) and Glutes (+Y) in one watertight proxy.
    4. Bind via `SURFACE_DEFORM`, automatically falling back to `DATA_TRANSFER(ALL -> NAME)`
       + `ARMATURE` when the source mesh contains non-manifold seams/concave n-gons or when
       `prefer_armature_bind=True` (with bind-pose rebuild if rest_frame differs from bind pose).
    """
    if body_obj is None or body_obj.type != "MESH":
        raise ValueError("body_obj must be a valid MESH object.")
    if voxel_size <= 0.0:
        raise ValueError(f"voxel_size must be positive, got {voxel_size}.")

    ensure_object_mode(context, [body_obj])

    resolved_passes: list[dict[str, object]] = []
    if recess_passes is not None:
        for p in recess_passes:
            p_vg = str(p.get("recess_vgroup", "") or "").strip()
            p_depth = float(p.get("recess_depth", recess_depth))
            if not p_vg or p_depth <= 0.0:
                continue
            if p_vg not in body_obj.vertex_groups:
                raise ValueError(
                    f"Recess vertex group '{p_vg}' not found on body '{body_obj.name}'."
                )
            p_out_raw = p.get("outward_dir")
            if isinstance(p_out_raw, Vector):
                p_out: Vector | None = p_out_raw.copy()
            elif isinstance(p_out_raw, (list, tuple)) and len(p_out_raw) == 3:
                p_out = Vector((float(p_out_raw[0]), float(p_out_raw[1]), float(p_out_raw[2])))
            else:
                p_out = None
            resolved_passes.append(
                {
                    "region_key": str(p.get("region_key", p_vg) or p_vg),
                    "recess_vgroup": p_vg,
                    "recess_depth": p_depth,
                    "outward_dir": p_out,
                    "strip_bone_vgroups": [str(x) for x in (p.get("strip_bone_vgroups") or [])],
                    "anchor_bone": str(p.get("anchor_bone", "") or ""),
                }
            )
    elif recess_vgroup and recess_depth > 0.0:
        if recess_vgroup not in body_obj.vertex_groups:
            raise ValueError(
                f"Recess vertex group '{recess_vgroup}' not found on body '{body_obj.name}'."
            )
        resolved_passes.append(
            {
                "region_key": "PRIMARY",
                "recess_vgroup": str(recess_vgroup),
                "recess_depth": float(recess_depth),
                "outward_dir": outward_dir.copy() if outward_dir is not None else None,
                "strip_bone_vgroups": [str(x) for x in (strip_bone_vgroups or [])],
                "anchor_bone": str(anchor_bone or ""),
            }
        )

    scene = context.scene
    orig_frame = scene.frame_current
    if rest_frame is None:
        settings = getattr(scene, "nedo_settings", None)
        rest_frame = int(settings.frame_start) if settings is not None else int(scene.frame_start)

    saved_mod_states = disable_export_modifiers([body_obj])
    proxy_obj: bpy.types.Object | None = None
    created_meshes: list[bpy.types.Mesh] = []
    proxy_name = f"{body_obj.name}_NeDO_Proxy"
    tmp_proxy_name = f"{proxy_name}__tmp"
    try:
        scene.frame_set(rest_frame)
        context.view_layer.update()
        world_scale, up_local, _ = world_space_axes_and_scale(body_obj)
        local_voxel = float(voxel_size) / world_scale
        local_recess = float(recess_depth) / world_scale

        depsgraph = context.evaluated_depsgraph_get()
        eval_body = body_obj.evaluated_get(depsgraph)
        eval_mesh = eval_body.to_mesh()
        try:
            nv_eval = len(eval_mesh.vertices)
            if nv_eval == 0 or len(eval_mesh.polygons) == 0:
                raise RuntimeError(
                    f"Body object '{body_obj.name}' has no geometry at frame {rest_frame}."
                )

            ref_coords = np.empty(nv_eval * 3, dtype=np.float32)
            eval_mesh.vertices.foreach_get("co", ref_coords)
            ref_coords = ref_coords.reshape((nv_eval, 3))

            base_mesh = bpy.data.meshes.new(f"{tmp_proxy_name}_Mesh")
            created_meshes.append(base_mesh)
            bm_src = bmesh.new()
            try:
                bm_src.from_mesh(eval_mesh)
                bm_src.to_mesh(base_mesh)
            finally:
                bm_src.free()
        finally:
            eval_body.to_mesh_clear()

        def _run_recess_passes(
            coords_for_recess: np.ndarray,
        ) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
            if not resolved_passes:
                return {}, {}
            last_info: dict[str, object] = {}
            per_region: dict[str, dict[str, object]] = {}
            total_disp = 0
            for p_spec in resolved_passes:
                p_vg = str(p_spec["recess_vgroup"])
                p_local_depth = float(p_spec["recess_depth"]) / world_scale
                p_weights = _extract_vgroup_weights(body_obj, p_vg, len(coords_for_recess))
                if recess_mode == "MONOTONIC_REMESH":
                    disp, info = _apply_monotonic_recess_displacement(
                        proxy_obj,
                        ref_coords=coords_for_recess,
                        ref_weights=p_weights,
                        recess_depth=p_local_depth,
                        voxel_size=local_voxel,
                        outward_dir=p_spec["outward_dir"],  # type: ignore[arg-type]
                        world_scale=world_scale,
                        up_local=up_local,
                    )
                    total_disp += disp
                    if info:
                        full_info = dict(info)
                        full_info["region_key"] = str(p_spec["region_key"])
                        full_info["recess_vgroup"] = p_vg
                        full_info["recess_depth"] = float(p_spec["recess_depth"])
                        full_info["strip_bone_vgroups"] = list(p_spec["strip_bone_vgroups"])  # type: ignore[arg-type]
                        full_info["anchor_bone"] = str(p_spec["anchor_bone"])
                        per_region[str(p_spec["region_key"])] = full_info
                        last_info = full_info
                else:
                    _apply_inward_recess(
                        proxy_obj.data,
                        ref_coords=coords_for_recess,
                        ref_weights=p_weights,
                        recess_depth=p_local_depth,
                        voxel_size=local_voxel,
                        world_scale=world_scale,
                    )
            if recess_mode == "MONOTONIC_REMESH" and total_disp > 0:
                _remesh_after_monotonic_recess(context, proxy_obj, voxel_size=local_voxel)
            return last_info, per_region

        scope_info = _apply_collider_scope_crop(
            base_mesh,
            body_obj,
            ref_coords,
            collider_scope=collider_scope,
            collider_vgroup=collider_vgroup,
            collider_z_min=collider_z_min,
            collider_z_max=collider_z_max,
            up_local=up_local,
            world_scale=world_scale,
        )
        _fill_open_boundaries_for_remesh(base_mesh)

        stale_tmp = bpy.data.objects.get(tmp_proxy_name)
        if stale_tmp is not None:
            stale_data = stale_tmp.data
            bpy.data.objects.remove(stale_tmp, do_unlink=True)
            if stale_data is not None and stale_data.users == 0:
                bpy.data.meshes.remove(stale_data)

        proxy_obj = bpy.data.objects.new(tmp_proxy_name, base_mesh)
        proxy_obj.matrix_world = body_obj.matrix_world.copy()

        target_col = body_obj.users_collection[0] if body_obj.users_collection else scene.collection
        target_col.objects.link(proxy_obj)

        local_offset = float(surface_offset_m) / world_scale
        _bake_voxel_remesh(context, proxy_obj, local_voxel, f"{tmp_proxy_name}_Watertight")
        if abs(local_offset) > 1.0e-6:
            # Apply surface offset and re-remesh BEFORE recess passes so level-set remeshing
            # eliminates self-intersections (cleavage/armpit/fingers) and recessed pocket walls stay exact.
            offset_excl = (
                _compute_recess_offset_keep_zones(
                    proxy_obj.data,
                    body_obj,
                    ref_coords,
                    resolved_passes,
                    local_voxel=local_voxel,
                    world_scale=world_scale,
                    up_local=up_local,
                )
                if local_offset > 0.0 and resolved_passes
                else None
            )
            _apply_surface_offset_local(
                proxy_obj.data,
                local_offset,
                min_thickness_local=local_voxel * 1.25,
                recess_exclude_zones=offset_excl,
            )
            _bake_voxel_remesh(
                context, proxy_obj, local_voxel, f"{tmp_proxy_name}_WatertightOffset"
            )

        recess_info, recess_regions_meta = _run_recess_passes(ref_coords)

        # Follow body_obj world transform
        ct_con = proxy_obj.constraints.new("COPY_TRANSFORMS")
        ct_con.name = "NeDO_CopyBodyTransforms"
        ct_con.target = body_obj

        arm_mods = [
            m
            for m in body_obj.modifiers
            if m.type == "ARMATURE" and m.object is not None and (m.show_viewport or m.show_render)
        ]

        sd_bound = False
        if not (prefer_armature_bind and arm_mods):
            sd_mod = proxy_obj.modifiers.new("NeDO_SurfaceDeform", "SURFACE_DEFORM")
            sd_mod.target = body_obj
            sd_mod.falloff = 4.0
            sd_mod.strength = 1.0
            context.view_layer.update()
            with context.temp_override(
                object=proxy_obj,
                active_object=proxy_obj,
                selected_objects=[proxy_obj],
                selected_editable_objects=[proxy_obj],
            ):
                result = bpy.ops.object.surfacedeform_bind(modifier=sd_mod.name)
            if "FINISHED" in result and sd_mod.is_bound:
                sd_bound = True
            else:
                proxy_obj.modifiers.remove(sd_mod)

        if not sd_bound:
            if not arm_mods:
                raise RuntimeError(
                    f"SURFACE_DEFORM bind failed for proxy '{proxy_obj.name}' -> target '{body_obj.name}', "
                    "and target body has no ARMATURE modifier for weight-transfer fallback. "
                    "Clean non-manifold edges/concave n-gons on the body mesh."
                )

            # Check if rest_frame pose differs from bind pose (with shape keys active, ARMATURE off).
            saved_arm_states: list[tuple[bpy.types.Modifier, bool, bool]] = []
            for am in arm_mods:
                saved_arm_states.append((am, bool(am.show_viewport), bool(am.show_render)))
                am.show_viewport = False
                am.show_render = False
            try:
                context.view_layer.update()
                dg_rest = context.evaluated_depsgraph_get()
                eval_b_rest = body_obj.evaluated_get(dg_rest)
                m_rest = eval_b_rest.to_mesh()
                try:
                    rest_b_coords = np.empty(len(m_rest.vertices) * 3, dtype=np.float32)
                    m_rest.vertices.foreach_get("co", rest_b_coords)
                    rest_b_coords = rest_b_coords.reshape((-1, 3))
                    pose_delta = (
                        float(np.linalg.norm(ref_coords - rest_b_coords, axis=1).max())
                        if rest_b_coords.shape == ref_coords.shape
                        else 0.0
                    )
                    if pose_delta > (1.0e-4 / world_scale):
                        base_rest = bpy.data.meshes.new(f"{tmp_proxy_name}_BindMesh")
                        created_meshes.append(base_rest)
                        bm_r = bmesh.new()
                        try:
                            bm_r.from_mesh(m_rest)
                            bm_r.to_mesh(base_rest)
                        finally:
                            bm_r.free()
                        _apply_collider_scope_crop(
                            base_rest,
                            body_obj,
                            rest_b_coords,
                            collider_scope=collider_scope,
                            collider_vgroup=collider_vgroup,
                            collider_z_min=collider_z_min,
                            collider_z_max=collider_z_max,
                            up_local=up_local,
                            world_scale=world_scale,
                        )
                        _fill_open_boundaries_for_remesh(base_rest)
                        old_d = proxy_obj.data
                        proxy_obj.data = base_rest
                        if old_d is not None and old_d.users == 0:
                            bpy.data.meshes.remove(old_d)
                        _bake_voxel_remesh(
                            context, proxy_obj, local_voxel, f"{tmp_proxy_name}_WatertightBind"
                        )
                        if abs(local_offset) > 1.0e-6:
                            offset_excl_bind = (
                                _compute_recess_offset_keep_zones(
                                    proxy_obj.data,
                                    body_obj,
                                    rest_b_coords,
                                    resolved_passes,
                                    local_voxel=local_voxel,
                                    world_scale=world_scale,
                                    up_local=up_local,
                                )
                                if local_offset > 0.0 and resolved_passes
                                else None
                            )
                            _apply_surface_offset_local(
                                proxy_obj.data,
                                local_offset,
                                min_thickness_local=local_voxel * 1.25,
                                recess_exclude_zones=offset_excl_bind,
                            )
                            _bake_voxel_remesh(
                                context,
                                proxy_obj,
                                local_voxel,
                                f"{tmp_proxy_name}_WatertightBindOffset",
                            )
                        if resolved_passes:
                            recess_info, recess_regions_meta = _run_recess_passes(rest_b_coords)
                finally:
                    eval_b_rest.to_mesh_clear()

                # Transfer ALL vertex groups (ALL -> NAME) in bind pose
                dt_bind = proxy_obj.modifiers.new("NeDO_WeightTransfer_Bind", "DATA_TRANSFER")
                dt_bind.object = body_obj
                dt_bind.use_vert_data = True
                dt_bind.data_types_verts = {"VGROUP_WEIGHTS"}
                dt_bind.vert_mapping = "POLYINTERP_NEAREST"
                dt_bind.layers_vgroup_select_src = "ALL"
                dt_bind.layers_vgroup_select_dst = "NAME"
                dt_bind.mix_mode = "REPLACE"
                dt_bind.mix_factor = 1.0
                context.view_layer.update()
                with context.temp_override(
                    object=proxy_obj,
                    active_object=proxy_obj,
                    selected_objects=[proxy_obj],
                    selected_editable_objects=[proxy_obj],
                ):
                    bpy.ops.object.datalayout_transfer(modifier=dt_bind.name)
                    bpy.ops.object.modifier_apply(modifier=dt_bind.name)
            finally:
                for am, sv, sr in saved_arm_states:
                    am.show_viewport = sv
                    am.show_render = sr

            weighted_verts = sum(
                1 for v in proxy_obj.data.vertices if any(g.weight > 1.0e-4 for g in v.groups)
            )
            if weighted_verts == 0:
                raise RuntimeError(
                    f"DATA_TRANSFER failed to transfer any vertex group weights from "
                    f"'{body_obj.name}' onto proxy '{proxy_obj.name}'."
                )

            # Strip soft-bone weights inside EVERY recessed pocket onto its rigid anchor bone
            strip_entries = (
                resolved_passes
                if resolved_passes
                else (
                    [
                        {
                            "region_key": "PRIMARY",
                            "recess_vgroup": recess_vgroup,
                            "strip_bone_vgroups": list(strip_bone_vgroups or []),
                            "anchor_bone": anchor_bone,
                        }
                    ]
                    if (strip_bone_vgroups and anchor_bone)
                    else []
                )
            )
            deform_bone_names: set[str] = set()
            for src_am in arm_mods:
                if src_am.object is not None and src_am.object.type == "ARMATURE":
                    deform_bone_names.update(
                        b.name for b in src_am.object.data.bones if getattr(b, "use_deform", True)
                    )
            for p_spec in strip_entries:
                p_strip = p_spec.get("strip_bone_vgroups") or []
                p_anchor = str(p_spec.get("anchor_bone", "") or "")
                p_vg = str(p_spec.get("recess_vgroup", "") or "")
                p_rkey = str(p_spec.get("region_key", "") or "")
                if not p_strip or not p_anchor:
                    continue
                p_info = recess_regions_meta.get(p_rkey, recess_info)
                rbox = None
                if "x_lo_hi" in p_info and "z_lo_hi" in p_info:
                    xl, xh = p_info["x_lo_hi"]  # type: ignore[misc]
                    zl, zh = p_info["z_lo_hi"]  # type: ignore[misc]
                    rbox = (float(xl), float(xh), float(zl), float(zh))
                recess_lateral: Vector | None = None
                if "lateral_dir" in p_info:
                    ld = p_info["lateral_dir"]  # type: ignore[misc]
                    recess_lateral = Vector((float(ld[0]), float(ld[1]), float(ld[2])))
                _strip_soft_bone_weights_on_recess(
                    proxy_obj,
                    recess_vgroup=p_vg,
                    strip_bone_vgroups=p_strip,  # type: ignore[arg-type]
                    anchor_bone=p_anchor,
                    region_box=rbox,
                    world_scale=world_scale,
                    lateral_local=recess_lateral,
                    up_local=up_local,
                    deform_bone_names=deform_bone_names or None,
                )

            for idx_am, src_am in enumerate(arm_mods):
                new_am = proxy_obj.modifiers.new(f"NeDO_Armature_{idx_am}", "ARMATURE")
                new_am.object = src_am.object
                new_am.use_vertex_groups = src_am.use_vertex_groups
                new_am.use_deform_preserve_volume = src_am.use_deform_preserve_volume
            context.view_layer.update()

        # Store recess metadata cleanly as custom properties for downstream auto-cage slicing
        if recess_info:
            proxy_obj["nedo_recess_wall_lo_hi"] = list(recess_info.get("wall_lo_hi", []))
            proxy_obj["nedo_recess_z_lo_hi"] = list(recess_info.get("z_lo_hi", []))
            proxy_obj["nedo_recess_outward_dir"] = list(recess_info.get("outward_dir", []))
            proxy_obj["nedo_recess_up_dir"] = [
                float(up_local.x),
                float(up_local.y),
                float(up_local.z),
            ]
        if recess_regions_meta:
            proxy_obj["nedo_recess_regions_json"] = json.dumps(
                recess_regions_meta, ensure_ascii=False, separators=(",", ":")
            )
        proxy_obj["nedo_collider_scope"] = str(collider_scope or "FULL_BODY").upper()
        proxy_obj["nedo_collider_meta_json"] = json.dumps(
            {
                "scope": str(collider_scope or "FULL_BODY").upper(),
                "collider_vgroup": str(collider_vgroup or ""),
                "z_range": [round(float(collider_z_min), 3), round(float(collider_z_max), 3)],
                "surface_offset_mm": round(float(surface_offset_m) * 1000.0, 2),
                "verts": len(proxy_obj.data.vertices),
                "faces": len(proxy_obj.data.polygons),
                "recess_regions": sorted(recess_regions_meta.keys()),
                "scope_crop": scope_info,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )

        proxy_obj.color = (0.16, 0.78, 1.0, 0.45)
        proxy_obj.display_type = "WIRE"
        proxy_obj.hide_render = True

        # Atomic replacement: only remove existing proxy after remesh, recess, and bind succeed.
        existing = bpy.data.objects.get(proxy_name)
        if existing is not None and existing != proxy_obj:
            old_data = existing.data
            bpy.data.objects.remove(existing, do_unlink=True)
            if old_data is not None and old_data.users == 0:
                bpy.data.meshes.remove(old_data)
        proxy_obj.name = proxy_name
        if proxy_obj.data is not None:
            proxy_obj.data.name = f"{proxy_name}_Watertight"
        return proxy_obj
    except Exception:
        if proxy_obj is not None:
            try:
                data = proxy_obj.data
                if proxy_obj.name in bpy.data.objects:
                    bpy.data.objects.remove(proxy_obj, do_unlink=True)
                if data is not None and data.name in bpy.data.meshes and data.users == 0:
                    bpy.data.meshes.remove(data)
            except ReferenceError:
                pass
        for mesh_ref in created_meshes:
            try:
                if mesh_ref is not None and mesh_ref.name in bpy.data.meshes and mesh_ref.users == 0:
                    bpy.data.meshes.remove(mesh_ref)
            except ReferenceError:
                pass
        raise
    finally:
        restore_modifiers(saved_mod_states)
        scene.frame_set(orig_frame)
