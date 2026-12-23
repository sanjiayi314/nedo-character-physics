# SPDX-License-Identifier: Apache-2.0
"""One-click anatomical Soft-Body Cage auto-builder and rest-pose cloth clearance hygiene.

Promotes the battle-tested M3 geometry pipeline directly into the Blender 5.4 extension:
1. Auto-detects Bust (L/R) or Glutes (L/R) vertex groups across UE4/Rigify/MMD/VRoid/CC4 rigs,
   or uses user-specified custom vertex group(s).
2. Evaluates `body_obj` in bind pose WITH active Shape Keys (Armature & post-topo disabled).
3. Builds plump, blunt-rim watertight soft-body cages (`min_interior_dihedral_deg >= 25 deg`,
   `sharp_edges_lt25 == 0`, zero sliver flaps for `wildmeshing 2.0.0`) with `Pin` back cap.
4. Computes compact metric attachment bands and a full-strength free-surface plateau for `NeDO_Soft_*` target
   vertex groups on `body_obj` (`max_skin_outside_mm == 0.0`).
5. Enforces rest-pose cloth penetration clearance against `proxy_collider` and all soft cages
   using vertex + triangle-centroid + edge-midpoint BVH signed distance + anti-fold relaxation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import inspect
import json
import math
import re
from typing import Iterable

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from .properties import _clamp_kpa
from .proxy_collider import (
    RECESS_MODE_FOOTPRINT,
    RECESS_MODE_RADIAL,
    WALL_RECESS_MODES,
    _cap_boundary_loops_fan,
    bvh_is_inside,
    bvh_signed_dist,
    bvh_signed_dist_fast as _proxy_bvh_signed_dist_fast,
    create_watertight_proxy,
    disable_export_modifiers,
    ensure_object_mode,
    ensure_outward_normals,
    eval_bind_mesh_with_shapekeys,
    inspect_mesh_manifold,
    restore_modifiers,
    smoothstep_scalar,
)


# Exclude helper/internal groups from anatomical matching (delimiter/CamelCase token match)
_EXCLUDE_VG_TOKENS = ("nedo_", "proxy", "recess", "cage", "collider", "pin", "cloth", "strap")
_EXCLUDE_VG_EXACT_TOKENS: frozenset[str] = frozenset(
    {
        "nedo",
        "proxy",
        "proxies",
        "recess",
        "recessed",
        "recessing",
        "cage",
        "cages",
        "caged",
        "collider",
        "colliders",
        "pin",
        "pins",
        "pinned",
        "pinning",
        "cloth",
        "cloths",
        "clothes",
        "clothing",
        "strap",
        "straps",
        "strapped",
        "strapless",
        "selection",
        "mask",
        "outline",
        "helper",
    }
)

_TOKEN_DELIM_RE = re.compile(r"[._\-\s:/]+")
_CAMEL_SPLIT_RE = re.compile(
    r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])"
)

_MAX_REMESH_VOXELS = 40_000_000

_BUST_KEYWORDS = (
    "breast",
    "bust",
    "boob",
    "pec",
    "胸",
    "乳",
    "おっぱい",
)

_GLUTE_KEYWORDS = (
    "butt",
    "buttock",
    "buttocks",
    "glute",
    "gluteus",
    "尻",
    "臀",
)

_BUST_SUBSTR_KEYWORDS = (
    "breast",
    "bust",
    "boob",
    "bnip",
    "nipple",
    "areola",
    "mune",
    "oppai",
    "胸",
    "乳",
    "おっぱい",
)
_GLUTE_EXACT_TOKENS: frozenset[str] = frozenset(
    {
        "butt",
        "buttock",
        "buttocks",
        "buttcheek",
        "buttcheeks",
        "siri",
        "shiri",
        "oshiri",
        "hipcheek",
        "hipcheeks",
    }
)
_GLUTE_CJK_KEYWORDS = ("尻", "臀")

_ABDOMEN_EXACT_TOKENS: frozenset[str] = frozenset(
    {
        "abdomen",
        "belly",
        "stomach",
        "tummy",
        "midriff",
        "hara",
        "onaka",
    }
)
_ABDOMEN_CJK_KEYWORDS = ("腹", "肚", "胃")

_THIGH_EXACT_TOKENS: frozenset[str] = frozenset(
    {
        "thigh",
        "thighs",
        "upleg",
        "upperleg",
        "femur",
        "quad",
        "quads",
        "hamstring",
        "futomomo",
    }
)
_THIGH_EXCLUDE_TOKENS: frozenset[str] = frozenset(
    {
        "calf",
        "shin",
        "knee",
        "ankle",
        "foot",
        "feet",
        "toe",
        "toes",
        "ik",
        "pole",
        "target",
        "ctrl",
        "mch",
        "org",
    }
)
_THIGH_CJK_KEYWORDS = ("大腿", "太もも")
_THIGH_CJK_EXCLUDES = ("足首", "足先", "ひざ", "膝", "ふくらはぎ", "小腿", "脚踝", "脚尖")

_ARM_EXACT_TOKENS: frozenset[str] = frozenset(
    {
        "upperarm",
        "bicep",
        "biceps",
        "tricep",
        "triceps",
        "humerus",
        "ninoude",
    }
)
_ARM_EXCLUDE_TOKENS: frozenset[str] = frozenset(
    {
        "fore",
        "forearm",
        "lower",
        "lowerarm",
        "elbow",
        "wrist",
        "hand",
        "finger",
        "thumb",
        "index",
        "middle",
        "ring",
        "pinky",
        "clavicle",
        "collar",
        "shoulder",
        "ik",
        "pole",
        "target",
        "ctrl",
        "mch",
        "org",
    }
)
_ARM_CJK_KEYWORDS = ("上臂", "二の腕")
_ARM_CJK_EXCLUDES = ("前腕", "小臂", "ひじ", "肘", "手首", "手", "指", "肩")

_LEFT_RE = re.compile(
    r"(?:^|[._\-\s])(?:l|left)(?:$|[._\-\s0-9])|(?:^|[._\-\s])j_sec_l_|左",
    re.IGNORECASE,
)
_RIGHT_RE = re.compile(
    r"(?:^|[._\-\s])(?:r|right)(?:$|[._\-\s0-9])|(?:^|[._\-\s])j_sec_r_|右",
    re.IGNORECASE,
)

# Secondary soft-tissue & fine-extremity bones that must NEVER serve as a rigid anchor
_SECONDARY_SOFT_ANCHOR_TOKENS = (
    "breast",
    "bust",
    "boob",
    "bnip",
    "nipple",
    "areola",
    "mune",
    "oppai",
    "butt",
    "glute",
    "siri",
    "shiri",
    "oshiri",
    "hair",
    "eye",
    "jaw",
    "finger",
    "thumb",
    "index",
    "middle",
    "ring",
    "pinky",
    "toe",
    "胸",
    "乳",
    "尻",
    "臀",
    "指",
    "髪",
)

# Bones that must NEVER be chosen as a rigid torso/pelvis anchor for bust/glute/abdomen cages
_BAD_ANCHOR_TOKENS = (
    "arm",
    "hand",
    "clavicle",
    "shoulder",
    "collar",
    "elbow",
    "wrist",
    "thigh",
    "calf",
    "shin",
    "foot",
    "head",
    "neck",
    "腕",
    "肩",
    "手",
    "足",
    "頭",
    "首",
) + _SECONDARY_SOFT_ANCHOR_TOKENS

_ABDOMEN_FALLBACK_ANCHORS = (
    "spine_01",
    "DEF-spine.001",
    "spine.001",
    "cf_j_spine01",
    "cf_j_waist01",
    "J_Bip_C_Spine",
    "mixamorig:Spine",
    "Spine",
    "spine",
    "腰",
    "上半身",
    "pelvis",
    "Pelvis",
    "hips",
    "Hips",
)

_BUST_FALLBACK_ANCHORS = (
    "spine_03",
    "DEF-spine.003",
    "spine.003",
    "cf_j_spine03",
    "cf_s_spine03",
    "J_Bip_C_UpperChest",
    "mixamorig:Spine2",
    "upper_chest",
    "UpperChest",
    "chest",
    "Chest",
    "J_Bip_C_Chest",
    "上半身2",
    "上半身",
    "spine_02",
    "DEF-spine.002",
    "cf_j_spine02",
    "mixamorig:Spine1",
    "spine2",
    "Spine2",
    "torso",
)

_GLUTE_FALLBACK_ANCHORS = (
    "pelvis",
    "Pelvis",
    "DEF-spine",
    "cf_j_hips",
    "cf_j_waist01",
    "cf_j_waist02",
    "J_Bip_C_Hips",
    "mixamorig:Hips",
    "hips",
    "Hips",
    "下半身",
    "hip",
    "Hip",
    "spine",
    "Spine",
    "Root",
    "root",
)


@dataclass
class SoftRegionSpec:
    """Resolved anatomical region ready for watertight cage construction."""

    label: str
    side: str  # "L", "R", or "SINGLE"
    source_vgroups: list[str]
    seed_weights: np.ndarray
    cage_name: str
    target_vgroup_name: str


def _smoothstep_arr(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1.0e-8), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def get_vgroup_weights(obj: bpy.types.Object, vg_name: str) -> np.ndarray:
    """Read vertex group weights from `obj.data` into float32[N]."""
    nv = len(obj.data.vertices)
    w = np.zeros(nv, dtype=np.float32)
    if not vg_name or vg_name not in obj.vertex_groups:
        return w
    idx = obj.vertex_groups[vg_name].index
    for i, v in enumerate(obj.data.vertices):
        for g in v.groups:
            if g.group == idx:
                w[i] = float(g.weight)
                break
    return w


def repair_undercut_normals(body_obj, target_groups: Iterable[str]) -> int:
    """Use Blender's dynamic split normals on soft patches with backwards shading.

    PC2 carries positions only. A baked custom loop normal can face into the
    surface even before the first simulation sample. Reset complete smooth
    fans (including the fixed rim), never just one corner of a fan. The live
    preview mesh inherits the same normal data when it copies the body.
    """
    mesh = body_obj.data
    if not mesh.has_custom_normals or mesh.users != 1 or not mesh.is_editable:
        return 0
    custom = mesh.attributes.get("custom_normal")
    if custom is None or custom.domain != "CORNER" or custom.data_type != "INT16_2D":
        return 0
    active = np.zeros(len(mesh.vertices), dtype=bool)
    for name in target_groups:
        active |= get_vgroup_weights(body_obj, name) > 0
    if not active.any():
        return 0
    n = len(mesh.loops)
    vertices = np.empty(n, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", vertices)
    sizes = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", sizes)
    faces = np.repeat(np.arange(len(sizes)), sizes)
    face_normals = np.empty((len(sizes), 3), dtype=np.float32)
    corner_normals = np.empty((n, 3), dtype=np.float32)
    mesh.polygons.foreach_get("normal", face_normals.ravel())
    mesh.corner_normals.foreach_get("vector", corner_normals.ravel())
    encoded = np.empty((n, 2), dtype=np.int16)
    custom.data.foreach_get("value", encoded.ravel())
    # Require a population of inverted custom normals, not an isolated
    # obtuse triangle or an ordinary artist-authored hard edge.
    dots = np.einsum("ij,ij->i", face_normals[faces], corner_normals)
    owned = active[vertices]
    custom_fan = encoded[:, 0] != 0
    if np.count_nonzero(owned & custom_fan & (dots < 0)) < max(3, .01 * owned.sum()):
        return 0
    adjacent = np.zeros(len(sizes), dtype=bool)
    adjacent[faces[owned]] = True
    active[vertices[adjacent[faces]]] = True
    reset = active[vertices] & np.any(encoded != 0, axis=1)
    # Keep an exact, mesh-local copy for recovery. Adding an attribute can
    # invalidate Blender RNA handles, so reacquire the layer before writing.
    backup = mesh.attributes.new("NeDO Original Split Normals", "INT16_2D", "CORNER")
    try:
        backup.data.foreach_set("value", encoded.ravel())
        updated = encoded.copy()
        updated[reset] = 0
        mesh.attributes["custom_normal"].data.foreach_set("value", updated.ravel())
        mesh.update()
    except Exception:
        mesh.attributes["custom_normal"].data.foreach_set("value", encoded.ravel())
        mesh.attributes.remove(backup)
        mesh.update()
        raise
    return int(reset.sum())


def set_vgroup_weights(
    obj: bpy.types.Object,
    vg_name: str,
    weights: np.ndarray,
    *,
    eps: float = 1.0e-4,
) -> bpy.types.VertexGroup:
    """Replace or create vertex group `vg_name` on `obj` with `weights` (> eps)."""
    if getattr(obj, "mode", "OBJECT") != "OBJECT":
        ensure_object_mode(None, [obj])
    if vg_name in obj.vertex_groups:
        obj.vertex_groups.remove(obj.vertex_groups[vg_name])
    vg = obj.vertex_groups.new(name=vg_name)
    for i, val in enumerate(weights):
        fv = float(val)
        if fv > eps:
            vg.add([int(i)], min(1.0, max(0.0, fv)), "REPLACE")
    return vg


def _classify_vg_side(name: str) -> str:
    """Classify a vertex group name as 'L', 'R', or 'NONE'."""
    low = name.lower()
    is_l = bool(_LEFT_RE.search(name)) or low.endswith("_l") or low.endswith(".l")
    is_r = bool(_RIGHT_RE.search(name)) or low.endswith("_r") or low.endswith(".r")
    if is_l and not is_r:
        return "L"
    if is_r and not is_l:
        return "R"
    return "NONE"


def _tokenize_name(name: str) -> list[str]:
    """Split a bone or vertex-group name on delimiters, CamelCase, and digit boundaries."""
    tokens: list[str] = []
    for chunk in _TOKEN_DELIM_RE.split(name):
        if not chunk:
            continue
        for sub in _CAMEL_SPLIT_RE.split(chunk):
            if sub:
                tokens.append(sub.lower())
    return tokens


def _is_excluded_vg(name: str) -> bool:
    low = name.lower()
    if low.startswith("nedo_") or "nedo_" in low:
        return True
    tokens = _tokenize_name(name)
    return any(tok in _EXCLUDE_VG_EXACT_TOKENS for tok in tokens)


def _matches_region_keywords(name: str, preset: str) -> bool:
    """Match anatomical region vertex-group names without false positives on facial/button groups."""
    low = name.lower()
    tokens = _tokenize_name(name)
    if preset == "BUST_AUTO":
        if any(kw in low for kw in _BUST_SUBSTR_KEYWORDS):
            return True
        return any(tok in ("pec", "pecs", "nip", "nips") or tok.startswith("pector") for tok in tokens)
    if preset == "GLUTES_AUTO":
        # Match whole token 'butt'/'buttock(s)', 'glute*' tokens, or CJK glute terms.
        # Never match facial 'cheek' or clothing 'button'.
        if any(kw in low for kw in _GLUTE_CJK_KEYWORDS):
            return True
        return any(tok in _GLUTE_EXACT_TOKENS or tok.startswith("glute") for tok in tokens)
    if preset == "ABDOMEN_AUTO":
        if any(kw in low for kw in _ABDOMEN_CJK_KEYWORDS):
            return True
        return any(tok in _ABDOMEN_EXACT_TOKENS or tok.startswith("abdom") for tok in tokens)
    if preset == "THIGHS_AUTO":
        if any(ex in low for ex in _THIGH_CJK_EXCLUDES) or any(t in _THIGH_EXCLUDE_TOKENS for t in tokens):
            return False
        if any(kw in low for kw in _THIGH_CJK_KEYWORDS):
            return True
        if name in ("左足", "右足") or low in ("左足d", "右足d"):
            return True
        if any(tok in _THIGH_EXACT_TOKENS for tok in tokens):
            return True
        return ("upper" in tokens or "up" in tokens) and "leg" in tokens
    if preset == "ARMS_AUTO":
        if any(ex in low for ex in _ARM_CJK_EXCLUDES) or any(t in _ARM_EXCLUDE_TOKENS for t in tokens):
            return False
        if any(kw in low for kw in _ARM_CJK_KEYWORDS):
            return True
        if name in ("左腕", "右腕"):
            return True
        if any(tok in _ARM_EXACT_TOKENS for tok in tokens):
            return True
        if ("upper" in tokens or "up" in tokens) and "arm" in tokens:
            return True
        # Mixamo (`mixamorig:LeftArm`), KKBP (`cf_j_arm00_L`), etc.
        if "arm" in tokens:
            return True
        return False
    return False


def _is_secondary_soft_vg(name: str) -> bool:
    """Return True if vertex group represents a dedicated secondary soft-tissue bone (bust/glutes)."""
    return _matches_region_keywords(name, "BUST_AUTO") or _matches_region_keywords(name, "GLUTES_AUTO")


def _world_scale_and_up_local(obj: bpy.types.Object) -> tuple[float, Vector]:
    """Return (average_world_scale, local_unit_vector_for_world_Z_up_height)."""
    mw = obj.matrix_world
    scale_vec = mw.to_scale()
    world_scale = max(1.0e-4, sum(abs(float(s)) for s in scale_vec) / 3.0)
    mat3 = mw.to_3x3()
    up_local = mat3.transposed() @ Vector((0.0, 0.0, 1.0))
    if up_local.length > 1.0e-8:
        up_local.normalize()
    else:
        up_local = Vector((0.0, 0.0, 1.0))
    return world_scale, up_local


def _check_voxel_budget(
    mesh: bpy.types.Mesh,
    voxel_size_local: float,
    max_voxels: int = _MAX_REMESH_VOXELS,
) -> int:
    """Estimate voxel remesh grid count from local AABB and raise ValueError above `max_voxels`."""
    if voxel_size_local <= 0.0:
        raise ValueError(f"voxel_size_local must be positive, got {voxel_size_local}.")
    nv = len(mesh.vertices)
    if nv == 0:
        return 0
    raw = np.empty(nv * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", raw)
    pts = raw.reshape((nv, 3))
    ext = pts.max(axis=0) - pts.min(axis=0)
    nx = max(1, int(math.ceil(float(ext[0]) / voxel_size_local)) + 2)
    ny = max(1, int(math.ceil(float(ext[1]) / voxel_size_local)) + 2)
    nz = max(1, int(math.ceil(float(ext[2]) / voxel_size_local)) + 2)
    est = nx * ny * nz
    if est > max_voxels:
        raise ValueError(
            f"Voxel remesh grid too large ({est:,} voxels > limit {max_voxels:,}; "
            f"local bbox={tuple(round(float(x), 3) for x in ext)}, "
            f"voxel_size_local={voxel_size_local:.5f}). Check object scale or increase voxel size."
        )
    return est


def _proxy_fast_sdf_supports_face_verts() -> bool:
    try:
        return "face_verts" in inspect.signature(_proxy_bvh_signed_dist_fast).parameters
    except (TypeError, ValueError):
        return False


_USE_PROXY_FAST_SDF: bool = _proxy_fast_sdf_supports_face_verts()


def _point_near_tri_edge_or_vert(
    loc: Vector,
    tri: tuple[Vector, Vector, Vector],
    *,
    eps: float = 1.0e-3,
) -> bool:
    """Return True if closest point `loc` sits on/near a triangle edge or vertex (crease Voronoi)."""
    a, b, c = tri
    v0 = b - a
    v1 = c - a
    v2 = loc - a
    d00 = float(v0.dot(v0))
    d01 = float(v0.dot(v1))
    d11 = float(v1.dot(v1))
    d20 = float(v2.dot(v0))
    d21 = float(v2.dot(v1))
    denom = d00 * d11 - d01 * d01
    if abs(denom) <= 1.0e-18:
        return True
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    return min(u, v, w) < eps


def _bvh_signed_dist_fast(
    bvh: BVHTree,
    pt: Vector,
    *,
    face_verts: list[tuple[Vector, Vector, Vector]] | None = None,
) -> tuple[float, Vector, Vector]:
    """Fast signed distance via nearest-point normal sign; exact 3-ray parity on crease edges/verts."""
    if _USE_PROXY_FAST_SDF:
        return _proxy_bvh_signed_dist_fast(bvh, pt, face_verts=face_verts)

    loc, normal, idx, dist = bvh.find_nearest(pt)
    if loc is None:
        return 1.0, pt, Vector((0.0, -1.0, 0.0))
    out_vec = pt - loc
    out_len = out_vec.length
    nrm_len = normal.length
    nrm_unit = (normal / nrm_len) if nrm_len > 1.0e-8 else Vector((0.0, -1.0, 0.0))
    if out_len <= 1.0e-8 or nrm_len <= 1.0e-8:
        inside = bvh_is_inside(bvh, pt)
        return (-float(dist) if inside else float(dist)), loc, nrm_unit

    out_dir = out_vec / out_len
    dot = float(out_dir.dot(nrm_unit))
    on_crease = (
        face_verts is not None
        and idx is not None
        and 0 <= idx < len(face_verts)
        and _point_near_tri_edge_or_vert(loc, face_verts[idx])
    )
    if on_crease or abs(dot) < 0.55:
        inside = bvh_is_inside(bvh, pt)
    else:
        inside = dot < 0.0

    if inside:
        push_dir = nrm_unit if nrm_len > 1.0e-8 else (-out_dir)
        return -float(dist), loc, push_dir
    push_dir = out_dir if out_len > 1.0e-8 else nrm_unit
    return float(dist), loc, push_dir


def _detect_bust_geometric_fallback(
    body_obj: bpy.types.Object,
    coords: np.ndarray,
    *,
    world_scale: float,
    up_local: Vector,
    lat_axis: Vector,
    lat_mid: float,
) -> list[SoftRegionSpec] | None:
    """Geometry-only anatomical bust detector for boneless meshes (e.g. plain Mixamo / sculpts).

    Locates anterior chest prominences inside normalized humanoid height `[0.64, 0.80]` and
    fits smooth radial left/right weight lobes separated across the sternum midline.
    """
    nv = len(coords)
    if nv < 200:
        return None

    up_np = np.array([up_local.x, up_local.y, up_local.z], dtype=np.float64)
    lat_np = np.array([lat_axis.x, lat_axis.y, lat_axis.z], dtype=np.float64)
    fwd_cand = np.cross(up_np, lat_np)
    fnorm = float(np.linalg.norm(fwd_cand))
    if fnorm < 1.0e-6:
        return None
    fwd_np = fwd_cand / fnorm  # In Blender Z-up X-right, up x lat = +Y (back), so -fwd is -Y (front)

    pts = coords.astype(np.float64)
    z_vals = pts @ up_np
    z_min = float(z_vals.min())
    height = float(z_vals.max() - z_min)
    height_m = height * world_scale
    if height_m < 0.25:
        return None

    z_norm = (z_vals - z_min) / max(height, 1.0e-6)
    lat_vals = (pts @ lat_np) - lat_mid
    # Determine anterior direction: compare peak protrusion in chest band on +fwd vs -fwd.
    # For cropped torso busts (0.25 <= height_m < 1.15), widen the vertical search window
    # instead of assuming full-body [0.65, 0.79] height normalization.
    if height_m >= 1.15:
        chest_band = (z_norm >= 0.65) & (z_norm <= 0.79) & (np.abs(lat_vals) <= 0.17 / world_scale)
        waist_band = (z_norm >= 0.57) & (z_norm <= 0.63) & (np.abs(lat_vals) <= 0.14 / world_scale)
    else:
        chest_band = (z_norm >= 0.18) & (z_norm <= 0.85) & (np.abs(lat_vals) <= 0.17 / world_scale)
        waist_band = (z_norm >= 0.06) & (z_norm <= 0.24) & (np.abs(lat_vals) <= 0.14 / world_scale)
    if int(np.sum(chest_band)) < 40:
        return None
    f_vals = pts @ fwd_np
    # Chest torso core center along fwd at waist/rib band
    f_center = (
        float(np.median(f_vals[waist_band]))
        if int(np.sum(waist_band)) >= 16
        else float(np.median(f_vals[chest_band]))
    )
    f_rel = f_vals - f_center

    pos_ext = float(np.percentile(f_rel[chest_band], 98))
    neg_ext = float(-np.percentile(f_rel[chest_band], 2))
    # Default Blender character faces -Y (neg_ext >= pos_ext); pick protruding anterior direction
    if neg_ext >= pos_ext:
        ant_vals = -f_rel
    else:
        ant_vals = f_rel

    # Require a clear anterior bust dome (> 4.5 cm forward of torso centerline)
    side_specs: list[SoftRegionSpec] = []
    min_lat = 0.015 / world_scale
    max_lat = 0.165 / world_scale
    dome_rad_m = 0.072
    dome_rad_local = dome_rad_m / world_scale

    for side, s_sign in (("L", 1.0), ("R", -1.0)):
        side_mask = (
            chest_band
            & (lat_vals * s_sign >= min_lat)
            & (lat_vals * s_sign <= max_lat)
            & (ant_vals > 0.045 / world_scale)
        )
        if int(np.sum(side_mask)) < 16:
            return None
        s_idx = np.flatnonzero(side_mask)
        # Peak anterior point on this side
        peak_i = int(s_idx[int(np.argmax(ant_vals[s_idx]))])
        peak_pt = pts[peak_i]
        peak_ant = float(ant_vals[peak_i])

        dists = np.linalg.norm(pts - peak_pt[None, :], axis=1)
        w = (1.0 - _smoothstep_arr(dome_rad_local * 0.25, dome_rad_local * 1.15, dists)).astype(np.float32)
        # Keep strictly anterior & separated at sternum midline
        ant_cut = peak_ant - (0.075 / world_scale)
        w *= _smoothstep_arr(ant_cut, ant_cut + 0.020 / world_scale, ant_vals).astype(np.float32)
        w *= _smoothstep_arr(0.002 / world_scale, 0.014 / world_scale, lat_vals * s_sign).astype(np.float32)
        w[w < 0.02] = 0.0
        if int(np.sum(w >= 0.12)) < 16:
            return None
        vg_name = f"NeDO_GeoSeed_Bust_{side}"
        set_vgroup_weights(body_obj, vg_name, w)
        side_specs.append(
            SoftRegionSpec(
                label=f"Bust_{side}",
                side=side,
                source_vgroups=[vg_name],
                seed_weights=w,
                cage_name=f"NeDO_Cage_Bust_{side}",
                target_vgroup_name=f"NeDO_Soft_Bust_{side}",
            )
        )
    return side_specs if len(side_specs) == 2 else None


def _detect_anterior_dir_np(
    pts: np.ndarray,
    *,
    world_scale: float,
    up_local: Vector,
    lat_axis: Vector,
    lat_mid: float,
) -> tuple[np.ndarray, float]:
    """Return unit local anterior (front-facing) vector and torso core offset along it."""
    up_np = np.array([up_local.x, up_local.y, up_local.z], dtype=np.float64)
    lat_np = np.array([lat_axis.x, lat_axis.y, lat_axis.z], dtype=np.float64)
    fwd_cand = np.cross(up_np, lat_np)
    fnorm = float(np.linalg.norm(fwd_cand))
    if fnorm < 1.0e-6:
        fwd_np = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        fwd_np = fwd_cand / fnorm  # Blender Z-up X-right: up x lat = +Y (back)

    z_vals = pts @ up_np
    z_min = float(z_vals.min())
    height = max(float(z_vals.max() - z_min), 1.0e-6)
    z_norm = (z_vals - z_min) / height
    lat_vals = (pts @ lat_np) - lat_mid
    if height * world_scale >= 1.15:
        chest_band = (z_norm >= 0.65) & (z_norm <= 0.79) & (np.abs(lat_vals) <= 0.17 / world_scale)
        waist_band = (z_norm >= 0.55) & (z_norm <= 0.63) & (np.abs(lat_vals) <= 0.15 / world_scale)
    else:
        chest_band = (z_norm >= 0.18) & (z_norm <= 0.85) & (np.abs(lat_vals) <= 0.17 / world_scale)
        waist_band = (z_norm >= 0.06) & (z_norm <= 0.30) & (np.abs(lat_vals) <= 0.15 / world_scale)

    f_vals = pts @ fwd_np
    ref_mask = waist_band if int(np.sum(waist_band)) >= 16 else (chest_band if int(np.sum(chest_band)) >= 16 else np.ones(len(pts), dtype=bool))
    f_center = float(np.median(f_vals[ref_mask]))
    if int(np.sum(chest_band)) >= 16:
        f_rel = f_vals[chest_band] - f_center
        pos_ext = float(np.percentile(f_rel, 98))
        neg_ext = float(-np.percentile(f_rel, 2))
        if neg_ext >= pos_ext:
            return -fwd_np, -f_center
        return fwd_np, f_center
    return -fwd_np, -f_center


def _detect_abdomen_geometric_fallback(
    body_obj: bpy.types.Object,
    coords: np.ndarray,
    *,
    world_scale: float,
    up_local: Vector,
    lat_axis: Vector,
    lat_mid: float,
) -> list[SoftRegionSpec] | None:
    """Geometry-only front abdomen (belly) detector for standard humanoid meshes."""
    nv = len(coords)
    if nv < 200:
        return None
    pts = coords.astype(np.float64)
    up_np = np.array([up_local.x, up_local.y, up_local.z], dtype=np.float64)
    lat_np = np.array([lat_axis.x, lat_axis.y, lat_axis.z], dtype=np.float64)
    z_vals = pts @ up_np
    z_min = float(z_vals.min())
    height = float(z_vals.max() - z_min)
    height_m = height * world_scale
    if height_m < 0.35:
        return None
    z_norm = (z_vals - z_min) / max(height, 1.0e-6)
    lat_vals = (pts @ lat_np) - lat_mid

    ant_np, ant_center = _detect_anterior_dir_np(
        pts, world_scale=world_scale, up_local=up_local, lat_axis=lat_axis, lat_mid=lat_mid
    )
    ant_vals = (pts @ ant_np) - ant_center

    if height_m >= 1.15:
        z_lo, z_hi = 0.52, 0.65
    else:
        z_lo, z_hi = 0.12, 0.45

    belly_band = (
        (z_norm >= z_lo)
        & (z_norm <= z_hi)
        & (np.abs(lat_vals) <= 0.145 / world_scale)
        & (ant_vals > 0.015 / world_scale)
    )
    if int(np.sum(belly_band)) < 16:
        return None

    b_idx = np.flatnonzero(belly_band)
    z_mid = float(np.median(z_vals[b_idx]))
    z_rad = max(0.055 / world_scale, 0.48 * float(z_vals[b_idx].max() - z_vals[b_idx].min()))
    lat_rad = max(0.085 / world_scale, 0.85 * float(np.percentile(np.abs(lat_vals[b_idx]), 92)))
    ant_peak = float(np.percentile(ant_vals[b_idx], 95))

    ellip = np.sqrt(
        ((z_vals - z_mid) / max(z_rad, 1.0e-5)) ** 2
        + (lat_vals / max(lat_rad, 1.0e-5)) ** 2
    )
    w = (1.0 - _smoothstep_arr(0.30, 1.05, ellip)).astype(np.float32)
    ant_cut = max(0.005 / world_scale, ant_peak - 0.075 / world_scale)
    w *= _smoothstep_arr(ant_cut, ant_cut + 0.025 / world_scale, ant_vals).astype(np.float32)
    w[w < 0.02] = 0.0
    if int(np.sum(w >= 0.12)) < 16:
        return None

    vg_name = "NeDO_GeoSeed_Abdomen"
    set_vgroup_weights(body_obj, vg_name, w)
    return [
        SoftRegionSpec(
            label="Abdomen",
            side="SINGLE",
            source_vgroups=[vg_name],
            seed_weights=w,
            cage_name="NeDO_Cage_Abdomen",
            target_vgroup_name="NeDO_Soft_Abdomen",
        )
    ]


def _extract_fleshy_limb_patch(
    coords: np.ndarray,
    raw_weights: np.ndarray,
    *,
    preset: str,
    side: str,
    world_scale: float,
    up_local: Vector,
    lat_axis: Vector,
    lat_mid: float,
) -> np.ndarray:
    """Filter a 360-degree cylindrical limb weight group to a directional fleshy cushion dome.

    Prevents full-cylinder wraparound so monotonic proxy recess and blunt-rimmed soft cage
    generation remain watertight and fold-free while preserving the limb bone shaft.
    """
    active = raw_weights >= 0.15
    if int(np.sum(active)) < 16:
        return raw_weights

    pts = coords.astype(np.float64)
    up_np = np.array([up_local.x, up_local.y, up_local.z], dtype=np.float64)
    lat_np = np.array([lat_axis.x, lat_axis.y, lat_axis.z], dtype=np.float64)
    ant_np, _ = _detect_anterior_dir_np(
        pts, world_scale=world_scale, up_local=up_local, lat_axis=lat_axis, lat_mid=lat_mid
    )
    side_sign = 1.0 if side == "L" else (-1.0 if side == "R" else 0.0)
    if preset == "THIGHS_AUTO":
        # Anterior-lateral fleshy thigh cushion (cleanly away from opposite thigh midline)
        out_dir = ant_np * 0.78 + (lat_np * side_sign) * 0.62
    else:
        # ARMS_AUTO: posterior-inferior tricep flesh cushion (cleanly away from ribcage)
        out_dir = (-ant_np) * 0.75 + (-up_np) * 0.66
    onorm = float(np.linalg.norm(out_dir))
    out_dir = (out_dir / onorm) if onorm > 1.0e-8 else ant_np

    idx = np.flatnonzero(active)
    sub_pts = pts[idx]
    center = sub_pts.mean(axis=0)
    centered = sub_pts - center[None, :]

    # Principal limb axis via SVD (aligned cleanly along thigh or upper-arm shaft)
    try:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        limb_axis = vt[0]
    except Exception:
        limb_axis = up_np if preset == "THIGHS_AUTO" else lat_np
    limb_axis = limb_axis / max(float(np.linalg.norm(limb_axis)), 1.0e-8)

    # Orthogonalize outward direction against the limb shaft axis
    out_perp = out_dir - limb_axis * float(np.dot(out_dir, limb_axis))
    op_norm = float(np.linalg.norm(out_perp))
    if op_norm > 1.0e-6:
        out_perp = out_perp / op_norm
    else:
        out_perp = out_dir

    # Restrict along limb shaft to mid-flesh band [0.14, 0.86] away from hip/knee or shoulder/elbow creases
    t_all = (pts - center[None, :]) @ limb_axis
    t_sub = t_all[idx]
    t_lo = float(np.percentile(t_sub, 4))
    t_hi = float(np.percentile(t_sub, 96))
    t_span = max(t_hi - t_lo, 1.0e-5)
    t_norm = (t_all - t_lo) / t_span

    axial_w = (
        _smoothstep_arr(0.10, 0.24, t_norm) * (1.0 - _smoothstep_arr(0.76, 0.90, t_norm))
    ).astype(np.float32)

    # Radial offset perpendicular to limb centerline along `out_perp`
    all_c = pts - center[None, :]
    radial_vec = all_c - np.outer(t_all, limb_axis)
    r_proj = radial_vec @ out_perp
    r_sub = r_proj[idx]
    r_med = float(np.median(r_sub))
    r_max = float(np.percentile(r_sub, 96))
    r_span = max(r_max - r_med, 0.015 / world_scale)

    # Keep the outward fleshy ~150-degree cap cleanly feathered to zero before centerline
    dir_w = _smoothstep_arr(r_med + 0.05 * r_span, r_med + 0.45 * r_span, r_proj).astype(np.float32)

    w_out = (raw_weights.astype(np.float32) * axial_w * dir_w).astype(np.float32)
    w_out[w_out < 0.02] = 0.0
    if int(np.sum(w_out >= 0.12)) < 16:
        # Relax threshold slightly for low-poly test limbs
        dir_w_relax = _smoothstep_arr(r_med - 0.10 * r_span, r_med + 0.28 * r_span, r_proj).astype(np.float32)
        w_out = (raw_weights.astype(np.float32) * axial_w * dir_w_relax).astype(np.float32)
        w_out[w_out < 0.02] = 0.0
    return w_out if int(np.sum(w_out >= 0.12)) >= 12 else raw_weights


def detect_anatomical_vgroups(
    body_obj: bpy.types.Object,
    region_preset: str,
    *,
    custom_vg_l: str = "",
    custom_vg_r: str = "",
    bind_coords: np.ndarray | None = None,
    allow_geometric_fallback: bool = False,
) -> list[SoftRegionSpec]:
    """Detect or resolve anatomical soft-body regions on `body_obj`.

    Supports:
    - `BUST_AUTO`: UE4/Rigify/MMD/VRoid/CC4 breast vertex groups (or geometric chest domes).
    - `GLUTES_AUTO`: glute/butt vertex groups (L/R merge or X=0 split).
    - `ABDOMEN_AUTO`: abdomen/belly vertex group or front-belly geometric detector.
    - `THIGHS_AUTO`: left/right thigh vertex groups filtered to fleshy anterior-lateral cushions.
    - `ARMS_AUTO`: left/right upper-arm vertex groups filtered to fleshy posterior tricep cushions.
    - `CUSTOM`: user-picked `custom_vg_l` (and optional `custom_vg_r`).
    """
    if body_obj is None or body_obj.type != "MESH":
        raise ValueError("body_obj must be a valid MESH object.")

    nv = len(body_obj.data.vertices)
    if bind_coords is None:
        raw = np.empty(nv * 3, dtype=np.float32)
        body_obj.data.vertices.foreach_get("co", raw)
        coords = raw.reshape((nv, 3))
    else:
        coords = bind_coords

    preset = str(region_preset or "BUST_AUTO").upper().strip()
    valid_presets = {"BUST_AUTO", "GLUTES_AUTO", "ABDOMEN_AUTO", "THIGHS_AUTO", "ARMS_AUTO", "CUSTOM"}
    if preset not in valid_presets:
        raise ValueError(
            f"Unsupported region_preset {region_preset!r}; "
            f"expected one of {sorted(valid_presets)}."
        )

    if preset == "CUSTOM":
        vg_l = (custom_vg_l or "").strip()
        vg_r = (custom_vg_r or "").strip()
        if not vg_l and not vg_r:
            raise ValueError(
                "Custom region selected: assign at least Custom Vertex Group (L / Primary)."
            )
        specs: list[SoftRegionSpec] = []
        if vg_l and vg_r:
            for side, vgn in (("L", vg_l), ("R", vg_r)):
                if vgn not in body_obj.vertex_groups:
                    raise ValueError(f"Vertex group '{vgn}' not found on '{body_obj.name}'.")
                w = get_vgroup_weights(body_obj, vgn)
                if int(np.sum(w >= 0.12)) < 12:
                    raise ValueError(
                        f"Vertex group '{vgn}' has too few weighted vertices ({int(np.sum(w >= 0.12))})."
                    )
                safe_tag = re.sub(r"[^A-Za-z0-9_]+", "_", vgn).strip("_") or side
                specs.append(
                    SoftRegionSpec(
                        label=safe_tag,
                        side=side,
                        source_vgroups=[vgn],
                        seed_weights=w,
                        cage_name=f"NeDO_Cage_{safe_tag}",
                        target_vgroup_name=f"NeDO_Soft_{safe_tag}",
                    )
                )
        else:
            vgn = vg_l or vg_r
            if vgn not in body_obj.vertex_groups:
                raise ValueError(f"Vertex group '{vgn}' not found on '{body_obj.name}'.")
            w = get_vgroup_weights(body_obj, vgn)
            if int(np.sum(w >= 0.12)) < 12:
                raise ValueError(
                    f"Vertex group '{vgn}' has too few weighted vertices ({int(np.sum(w >= 0.12))})."
                )
            safe_tag = re.sub(r"[^A-Za-z0-9_]+", "_", vgn).strip("_") or "Custom"
            specs.append(
                SoftRegionSpec(
                    label=safe_tag,
                    side="SINGLE",
                    source_vgroups=[vgn],
                    seed_weights=w,
                    cage_name=f"NeDO_Cage_{safe_tag}",
                    target_vgroup_name=f"NeDO_Soft_{safe_tag}",
                )
            )
        return specs

    prefix = {
        "BUST_AUTO": "Bust",
        "GLUTES_AUTO": "Glutes",
        "ABDOMEN_AUTO": "Abdomen",
        "THIGHS_AUTO": "Thigh",
        "ARMS_AUTO": "UpperArm",
    }[preset]
    world_scale, up_local = _world_scale_and_up_local(body_obj)
    up_np = np.array([up_local.x, up_local.y, up_local.z], dtype=np.float64)
    z_vals = coords.astype(np.float64) @ up_np
    z_min = float(z_vals.min()) if len(z_vals) > 0 else 0.0
    z_max = float(z_vals.max()) if len(z_vals) > 0 else 0.0
    height = z_max - z_min

    lat_cand = Vector((1.0, 0.0, 0.0)) - up_local * up_local.x
    if lat_cand.length <= 1.0e-4:
        lat_cand = Vector((0.0, 1.0, 0.0)) - up_local * up_local.y
    lat_axis = lat_cand.normalized()
    lat_vals = coords.astype(np.float64) @ np.array(
        [lat_axis.x, lat_axis.y, lat_axis.z], dtype=np.float64
    )
    lat_median = float(np.median(lat_vals)) if len(lat_vals) > 0 else 0.0
    lat_mid = lat_median if abs(lat_median) > (0.05 / world_scale) else 0.0
    side_thresh_local = 0.025 / world_scale

    left_vgs: list[str] = []
    right_vgs: list[str] = []
    neutral_vgs: list[str] = []

    for vg in body_obj.vertex_groups:
        name = vg.name
        if _is_excluded_vg(name):
            continue
        if not _matches_region_keywords(name, preset):
            continue
        w = get_vgroup_weights(body_obj, name)
        mask_active = w >= 0.12
        if int(np.sum(mask_active)) < 8:
            continue
        n_cmp = min(len(z_vals), len(w))
        if height * world_scale >= 1.15 and height > 1.0e-5 and n_cmp > 0:
            mask_z = mask_active[:n_cmp]
            if np.any(mask_z):
                w_sub = w[:n_cmp][mask_z].astype(np.float64)
                w_sum = float(w_sub.sum())
                if w_sum > 1.0e-8:
                    z_centroid = float(np.dot(w_sub, z_vals[:n_cmp][mask_z]) / w_sum)
                    if preset == "GLUTES_AUTO" and z_centroid > z_min + 0.65 * height:
                        continue
                    if preset == "BUST_AUTO" and z_centroid < z_min + 0.35 * height:
                        continue
                    if preset == "ABDOMEN_AUTO" and (
                        z_centroid < z_min + 0.42 * height or z_centroid > z_min + 0.72 * height
                    ):
                        continue
                    if preset == "THIGHS_AUTO" and (
                        z_centroid < z_min + 0.18 * height or z_centroid > z_min + 0.58 * height
                    ):
                        continue
                    if preset == "ARMS_AUTO" and z_centroid < z_min + 0.48 * height:
                        continue
        side = _classify_vg_side(name)
        if side == "L":
            left_vgs.append(name)
        elif side == "R":
            right_vgs.append(name)
        else:
            # Classify by weighted mean lateral offset if strongly on one side
            n_lat = min(len(lat_vals), len(w))
            mask = w[:n_lat] >= 0.15
            mean_lat = (
                float(np.mean(lat_vals[:n_lat][mask]) - lat_mid)
                if (n_lat > 0 and np.any(mask))
                else 0.0
            )
            if mean_lat > side_thresh_local:
                left_vgs.append(name)
            elif mean_lat < -side_thresh_local:
                right_vgs.append(name)
            else:
                neutral_vgs.append(name)

    specs = []
    if preset == "ABDOMEN_AUTO":
        abd_vgs = left_vgs + right_vgs + neutral_vgs
        if abd_vgs:
            w_all = np.zeros(nv, dtype=np.float32)
            for name in abd_vgs:
                w_all = np.clip(w_all + get_vgroup_weights(body_obj, name), 0.0, 1.0)
            if int(np.sum(w_all >= 0.12)) >= 12:
                return [
                    SoftRegionSpec(
                        label="Abdomen",
                        side="SINGLE",
                        source_vgroups=abd_vgs,
                        seed_weights=w_all,
                        cage_name="NeDO_Cage_Abdomen",
                        target_vgroup_name="NeDO_Soft_Abdomen",
                    )
                ]
        if allow_geometric_fallback:
            geo_abd = _detect_abdomen_geometric_fallback(
                body_obj,
                coords,
                world_scale=world_scale,
                up_local=up_local,
                lat_axis=lat_axis,
                lat_mid=lat_mid,
            )
            if geo_abd:
                return geo_abd
        raise ValueError(
            f"No abdomen vertex group or front belly band detected on '{body_obj.name}'. "
            "Select belly vertices in Edit Mode and use 'Build Soft Cage from Selection'."
        )

    is_limb_preset = preset in {"THIGHS_AUTO", "ARMS_AUTO"}
    if left_vgs or right_vgs:
        if left_vgs:
            wl = np.zeros(nv, dtype=np.float32)
            for name in left_vgs:
                wl = np.clip(wl + get_vgroup_weights(body_obj, name), 0.0, 1.0)
            if is_limb_preset:
                wl = _extract_fleshy_limb_patch(
                    coords,
                    wl,
                    preset=preset,
                    side="L",
                    world_scale=world_scale,
                    up_local=up_local,
                    lat_axis=lat_axis,
                    lat_mid=lat_mid,
                )
            specs.append(
                SoftRegionSpec(
                    label=f"{prefix}_L",
                    side="L",
                    source_vgroups=left_vgs,
                    seed_weights=wl,
                    cage_name=f"NeDO_Cage_{prefix}_L",
                    target_vgroup_name=f"NeDO_Soft_{prefix}_L",
                )
            )
        if right_vgs:
            wr = np.zeros(nv, dtype=np.float32)
            for name in right_vgs:
                wr = np.clip(wr + get_vgroup_weights(body_obj, name), 0.0, 1.0)
            if is_limb_preset:
                wr = _extract_fleshy_limb_patch(
                    coords,
                    wr,
                    preset=preset,
                    side="R",
                    world_scale=world_scale,
                    up_local=up_local,
                    lat_axis=lat_axis,
                    lat_mid=lat_mid,
                )
            specs.append(
                SoftRegionSpec(
                    label=f"{prefix}_R",
                    side="R",
                    source_vgroups=right_vgs,
                    seed_weights=wr,
                    cage_name=f"NeDO_Cage_{prefix}_R",
                    target_vgroup_name=f"NeDO_Soft_{prefix}_R",
                )
            )
        return specs

    if neutral_vgs:
        w_all = np.zeros(nv, dtype=np.float32)
        for name in neutral_vgs:
            w_all = np.clip(w_all + get_vgroup_weights(body_obj, name), 0.0, 1.0)
        n_lat = min(len(lat_vals), len(w_all))
        wl = np.zeros(nv, dtype=np.float32)
        wr = np.zeros(nv, dtype=np.float32)
        if n_lat > 0:
            wl[:n_lat] = np.where(lat_vals[:n_lat] >= lat_mid, w_all[:n_lat], 0.0).astype(
                np.float32
            )
            wr[:n_lat] = np.where(lat_vals[:n_lat] <= lat_mid, w_all[:n_lat], 0.0).astype(
                np.float32
            )
        if int(np.sum(wl >= 0.12)) >= 12 and int(np.sum(wr >= 0.12)) >= 12:
            return [
                SoftRegionSpec(
                    label=f"{prefix}_L",
                    side="L",
                    source_vgroups=list(neutral_vgs),
                    seed_weights=wl,
                    cage_name=f"NeDO_Cage_{prefix}_L",
                    target_vgroup_name=f"NeDO_Soft_{prefix}_L",
                ),
                SoftRegionSpec(
                    label=f"{prefix}_R",
                    side="R",
                    source_vgroups=list(neutral_vgs),
                    seed_weights=wr,
                    cage_name=f"NeDO_Cage_{prefix}_R",
                    target_vgroup_name=f"NeDO_Soft_{prefix}_R",
                ),
            ]
        return [
            SoftRegionSpec(
                label=prefix,
                side="SINGLE",
                source_vgroups=list(neutral_vgs),
                seed_weights=w_all,
                cage_name=f"NeDO_Cage_{prefix}",
                target_vgroup_name=f"NeDO_Soft_{prefix}",
            )
        ]

    if allow_geometric_fallback and preset == "BUST_AUTO":
        geo_specs = _detect_bust_geometric_fallback(
            body_obj,
            coords,
            world_scale=world_scale,
            up_local=up_local,
            lat_axis=lat_axis,
            lat_mid=lat_mid,
        )
        if geo_specs:
            return geo_specs

    raise ValueError(
        f"No {prefix.lower()} vertex groups auto-detected on '{body_obj.name}'. "
        "Select vertices in Edit Mode and use 'Build Soft Cage from Selection', "
        "or switch Region to 'Custom Vertex Group'."
    )


def _find_body_armature(body_obj: bpy.types.Object) -> bpy.types.Object | None:
    for mod in body_obj.modifiers:
        if mod.type == "ARMATURE" and mod.object is not None and (mod.show_viewport or mod.show_render):
            return mod.object
    return None


def detect_anchor_bone(
    body_obj: bpy.types.Object,
    region_preset: str,
    combined_seed: np.ndarray,
    exclude_vgs: Iterable[str],
) -> str:
    """Detect the rigid torso/pelvis bone supporting the soft region (never an arm or soft bone).

    Priority:
    1. Armature hierarchy parent of the detected soft bone(s) (e.g. `breast_l` -> `spine_03`).
    2. Highest-weight valid rigid bone across the soft region base & transition ring
       (`0.01 <= combined_seed <= 0.85`, plus 1-ring border), works for custom painted groups too.
    3. Canonical spine/chest or pelvis fallback names.
    """
    rig_obj = _find_body_armature(body_obj)
    if rig_obj is None or rig_obj.type != "ARMATURE":
        return ""

    preset_upper = str(region_preset or "BUST_AUTO").upper()
    torso_only_anchor = preset_upper in {"BUST_AUTO", "GLUTES_AUTO", "ABDOMEN_AUTO"}
    bones_map = rig_obj.data.bones
    bone_names = set(bones_map.keys())
    bone_names_by_lower = {bname.lower(): bname for bname in bone_names}
    body_vg_names = set(body_obj.vertex_groups.keys())
    excluded_list = list(exclude_vgs)
    # Only exclude secondary soft-tissue bones (bust/glutes) or explicit bust/glute source groups;
    # structural limb/spine bones (thighs, upper arms, custom selections) ARE valid anchors!
    skip_vgs_for_anchor = [
        str(n)
        for n in excluded_list
        if preset_upper in {"BUST_AUTO", "GLUTES_AUTO"} or _is_secondary_soft_vg(str(n))
    ]
    excluded_lower = {n.lower() for n in skip_vgs_for_anchor}
    bust_avoid = ("pelvis", "hip", "下半身", "root") if preset_upper == "BUST_AUTO" else ()
    banned_tokens = _BAD_ANCHOR_TOKENS if torso_only_anchor else _SECONDARY_SOFT_ANCHOR_TOKENS

    def _is_deform_bone(bname: str) -> bool:
        bone = bones_map.get(bname)
        return bone is not None and bool(getattr(bone, "use_deform", True))

    def _is_valid_anchor(
        vg_name: str,
        *,
        allow_lower_body: bool = False,
        require_body_vg: bool = True,
    ) -> bool:
        if not _is_deform_bone(vg_name):
            return False
        if require_body_vg and vg_name not in body_vg_names:
            return False
        low = vg_name.lower()
        if low in excluded_lower or _is_excluded_vg(vg_name):
            return False
        if any(tok in low for tok in banned_tokens):
            return False
        if not allow_lower_body and bust_avoid and any(tok in low for tok in bust_avoid):
            return False
        return True

    # For limb/custom/abdomen presets where a source VG itself is a valid structural deform bone
    # (e.g. `thigh_l`, `DEF-upper_arm.R`, `spine_01`), prefer the highest-weight structural bone
    # directly inside the region before walking parent hierarchies.
    if not preset_upper in {"BUST_AUTO", "GLUTES_AUTO"}:
        direct_cands = [
            str(n) for n in excluded_list if _is_valid_anchor(str(n), require_body_vg=True)
        ]
        if direct_cands:
            best_direct = max(
                direct_cands,
                key=lambda bname: float(
                    np.dot(
                        np.clip(combined_seed[: len(body_obj.data.vertices)], 0.0, 1.0),
                        get_vgroup_weights(body_obj, bname)[: len(combined_seed)],
                    )
                ),
            )
            return best_direct

    def _walk_parent_votes(*, require_body_vg: bool) -> dict[str, int]:
        votes: dict[str, int] = {}
        for src_name in skip_vgs_for_anchor:
            bone = bones_map.get(src_name)
            while bone is not None and bone.parent is not None:
                bone = bone.parent
                if _is_valid_anchor(bone.name, require_body_vg=require_body_vg):
                    votes[bone.name] = votes.get(bone.name, 0) + 1
                    break
                # Rigify ORG-/MCH- bones are non-deform; map to sibling DEF-<suffix> if valid
                b_upper = bone.name.upper()
                if b_upper.startswith("ORG-") or b_upper.startswith("MCH-"):
                    def_key = "def-" + bone.name[4:].lower()
                    def_cand = bone_names_by_lower.get(def_key, "")
                    if def_cand and _is_valid_anchor(def_cand, require_body_vg=require_body_vg):
                        votes[def_cand] = votes.get(def_cand, 0) + 1
                        break
        return votes

    # Tier 1a: Walk up Armature hierarchy for a deform bone weighted on `body_obj`
    parent_votes = _walk_parent_votes(require_body_vg=True)
    if parent_votes:
        return max(parent_votes.items(), key=lambda kv: kv[1])[0]

    # Tier 2: Vote by vertex weights across the soft region base & transition ring (deform only).
    # For abdomen/limbs/custom selections, include the interior patch too so the directly supporting
    # spine/thigh/arm bone wins cleanly.
    active = combined_seed >= 0.08
    n_seed = len(combined_seed)
    n_verts = len(body_obj.data.vertices)
    n_lim = min(n_seed, n_verts)
    hi_weight_cap = 0.85 if preset_upper in {"BUST_AUTO", "GLUTES_AUTO"} else 1.01
    sample_verts: set[int] = {
        i for i in range(n_lim) if 0.01 <= float(combined_seed[i]) <= hi_weight_cap
    }
    for e in body_obj.data.edges:
        u, v = int(e.vertices[0]), int(e.vertices[1])
        if u < n_lim and v < n_lim:
            if active[u] and not active[v]:
                sample_verts.add(v)
            elif active[v] and not active[u]:
                sample_verts.add(u)

    scores: dict[str, float] = {}
    vg_by_idx = {vg.index: vg.name for vg in body_obj.vertex_groups}
    for vi in sample_verts:
        for g in body_obj.data.vertices[vi].groups:
            name = vg_by_idx.get(g.group, "")
            if name and _is_valid_anchor(name, require_body_vg=True):
                scores[name] = scores.get(name, 0.0) + float(g.weight)

    if scores:
        return max(scores.items(), key=lambda kv: kv[1])[0]

    # Tier 1b: Hierarchy fallback when body has no painted ancestor weights (still deform-only!)
    parent_votes_deform = _walk_parent_votes(require_body_vg=False)
    if parent_votes_deform:
        return max(parent_votes_deform.items(), key=lambda kv: kv[1])[0]

    # Tier 3: Fallback canonical spine/pelvis deform bone list
    if preset_upper == "GLUTES_AUTO":
        fallbacks = _GLUTE_FALLBACK_ANCHORS
    elif preset_upper == "ABDOMEN_AUTO":
        fallbacks = _ABDOMEN_FALLBACK_ANCHORS
    else:
        fallbacks = _BUST_FALLBACK_ANCHORS
    for cand in fallbacks:
        if _is_deform_bone(cand) and cand in body_vg_names:
            return cand
    for cand in fallbacks:
        bname = bone_names_by_lower.get(cand.lower(), "")
        if bname and _is_deform_bone(bname) and bname in body_vg_names:
            return bname
    for cand in fallbacks:
        bname = bone_names_by_lower.get(cand.lower(), "")
        if bname and _is_deform_bone(bname):
            return bname
    # Last resort: any non-excluded deform bone present on body_obj
    for vg in body_obj.vertex_groups:
        if _is_valid_anchor(vg.name, allow_lower_body=True, require_body_vg=True):
            return vg.name
    for bname in bone_names:
        if _is_deform_bone(bname):
            return bname
    return next(iter(bone_names), "")


def _infer_region_outward_dir(
    bm_bind: bmesh.types.BMesh,
    seed_weights: np.ndarray,
    region_preset: str,
    *,
    body_obj: bpy.types.Object | None = None,
) -> Vector:
    """Infer outward normal vector for the soft region from shape-keyed bind geometry."""
    bm_bind.verts.ensure_lookup_table()
    bm_bind.normal_update()
    if body_obj is not None:
        _, up_local = _world_scale_and_up_local(body_obj)
        try:
            inv_rot: Matrix | None = body_obj.matrix_world.inverted().to_3x3()
        except ValueError:
            inv_rot = None
    else:
        up_local = Vector((0.0, 0.0, 1.0))
        inv_rot = None

    acc = Vector((0.0, 0.0, 0.0))
    limit = min(len(bm_bind.verts), len(seed_weights))
    for i in range(limit):
        w = float(seed_weights[i])
        if w >= 0.20:
            acc += bm_bind.verts[i].normal * w
    horiz = acc - up_local * acc.dot(up_local)
    if horiz.length > 0.35 * max(acc.length, 1.0e-8):
        return horiz.normalized()
    if acc.length > 1.0e-8:
        return acc.normalized()
    fb_world = (
        Vector((0.0, 1.0, 0.0))
        if str(region_preset).upper() == "GLUTES_AUTO"
        else Vector((0.0, -1.0, 0.0))
    )
    if inv_rot is not None:
        fb_local = inv_rot @ fb_world
        if fb_local.length > 1.0e-8:
            return fb_local.normalized()
    return fb_world


def audit_closed_surface_quality(
    mesh: bpy.types.Mesh,
    *,
    world_scale: float = 1.0,
) -> dict[str, float | int]:
    """Compute interior dihedral angles, min edge length, and min face area on a closed mesh."""
    ws = max(1.0e-4, float(world_scale))
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bmesh.ops.triangulate(bm, faces=bm.faces, quad_method="BEAUTY")
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        ensure_outward_normals(bm)

        edge_lens_mm = [e.calc_length() * ws * 1000.0 for e in bm.edges]
        face_areas_mm2 = [f.calc_area() * (ws * ws) * 1.0e6 for f in bm.faces]
        dihedrals_deg: list[float] = []
        for e in bm.edges:
            if len(e.link_faces) == 2:
                n0 = e.link_faces[0].normal
                n1 = e.link_faces[1].normal
                dot = max(-1.0, min(1.0, float(n0.dot(n1))))
                # 180 deg = flat, 90 deg = box corner, <25 deg = knife-edge sliver flap
                dihedrals_deg.append(180.0 - math.degrees(math.acos(dot)))
    finally:
        bm.free()

    dih_arr = np.asarray(dihedrals_deg, dtype=np.float64) if dihedrals_deg else np.array([180.0])
    return {
        "min_interior_dihedral_deg": round(float(dih_arr.min()), 2),
        "p01_interior_dihedral_deg": round(float(np.percentile(dih_arr, 1.0)), 2),
        "sharp_edges_lt25": int(np.sum(dih_arr < 25.0)),
        "min_edge_mm": round(float(min(edge_lens_mm)) if edge_lens_mm else 0.0, 3),
        "min_face_area_mm2": round(float(min(face_areas_mm2)) if face_areas_mm2 else 0.0, 3),
    }


def _build_proxy_bind_bvh(
    context: bpy.types.Context,
    proxy_obj: bpy.types.Object,
) -> BVHTree:
    """Build BVHTree of `proxy_obj` in local bind pose (matching `eval_bind_mesh_with_shapekeys`)."""
    bm = bmesh.new()
    try:
        bm.from_mesh(proxy_obj.data)
        ensure_outward_normals(bm)
        return BVHTree.FromBMesh(bm)
    finally:
        bm.free()


def _safe_remove_mesh(mesh: bpy.types.Mesh | None) -> None:
    """Remove an unreferenced Blender Mesh datablock without raising ReferenceError."""
    if mesh is None:
        return
    try:
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    except ReferenceError:
        pass


def _proxy_recess_mode(proxy_obj: bpy.types.Object | None) -> str:
    """Recess mode recorded on the proxy by `create_watertight_proxy` ('' for custom proxies)."""
    if proxy_obj is None:
        return ""
    try:
        return str(proxy_obj.get("nedo_recess_mode", "") or "")
    except (AttributeError, ReferenceError):
        return ""


# Pinned back-wall cage vertices must sit at least this far outside a radially recessed proxy
# (RADIAL_NORMAL rim feathering leaves proxy faces protruding in front of the flat cage back wall,
# which showed up as P0-3 max_pin_snap > 5 mm on protruding breast domes).
RADIAL_BACK_WALL_MIN_CLEARANCE_M = 0.0040


def _resolve_proxy_recess_wall(
    proxy_obj: bpy.types.Object,
    fdir: Vector,
    up_local: Vector,
) -> tuple[list[float] | None, list[float] | None, Vector]:
    """Resolve matching `(wall_lo_hi, z_lo_hi, recess_up)` for `fdir` from proxy metadata.

    Wall metadata is written by the wall-plane recess modes (`MONOTONIC_REMESH` and
    `FOOTPRINT_REMESH`); a `RADIAL_NORMAL` proxy has no flat wall, so stale wall properties are ignored.
    """
    recorded_mode = _proxy_recess_mode(proxy_obj)
    if recorded_mode == RECESS_MODE_RADIAL:
        return None, None, up_local
    fdir_n = fdir.normalized() if fdir.length > 1.0e-8 else Vector((0.0, -1.0, 0.0))

    raw_json = proxy_obj.get("nedo_recess_regions_json")
    if isinstance(raw_json, str) and raw_json.strip():
        try:
            regions_map = json.loads(raw_json)
        except Exception:
            regions_map = None
        if isinstance(regions_map, dict):
            best_dot = 0.65
            best_meta: dict[str, object] | None = None
            for meta in regions_map.values():
                if not isinstance(meta, dict):
                    continue
                od = meta.get("outward_dir")
                if not isinstance(od, (list, tuple)) or len(od) != 3:
                    continue
                ov = Vector((float(od[0]), float(od[1]), float(od[2])))
                if ov.length <= 1.0e-8:
                    continue
                d = float(ov.normalized().dot(fdir_n))
                if d > best_dot:
                    best_dot = d
                    best_meta = meta
            if best_meta is not None:
                wlh = best_meta.get("wall_lo_hi")
                zlh = best_meta.get("z_lo_hi")
                up_raw = best_meta.get("up_dir")
                if isinstance(up_raw, (list, tuple)) and len(up_raw) == 3:
                    uv = Vector((float(up_raw[0]), float(up_raw[1]), float(up_raw[2])))
                    rup = uv.normalized() if uv.length > 1.0e-8 else up_local
                else:
                    rup = up_local
                if (
                    isinstance(wlh, (list, tuple))
                    and len(wlh) == 2
                    and isinstance(zlh, (list, tuple))
                    and len(zlh) == 2
                ):
                    return [float(wlh[0]), float(wlh[1])], [float(zlh[0]), float(zlh[1])], rup

    # Legacy single-region properties (verify outward_dir alignment when recorded)
    legacy_out = proxy_obj.get("nedo_recess_outward_dir")
    if legacy_out is not None and len(legacy_out) == 3:
        lov = Vector((float(legacy_out[0]), float(legacy_out[1]), float(legacy_out[2])))
        if lov.length > 1.0e-8 and float(lov.normalized().dot(fdir_n)) <= 0.65:
            return None, None, up_local

    wall_lo_hi = proxy_obj.get("nedo_recess_wall_lo_hi")
    z_lo_hi = proxy_obj.get("nedo_recess_z_lo_hi")
    up_prop = proxy_obj.get("nedo_recess_up_dir")
    if up_prop is not None and len(up_prop) == 3:
        recess_up = Vector((float(up_prop[0]), float(up_prop[1]), float(up_prop[2])))
        recess_up = recess_up.normalized() if recess_up.length > 1.0e-8 else up_local
    else:
        recess_up = up_local
    if (
        wall_lo_hi is not None
        and z_lo_hi is not None
        and len(wall_lo_hi) == 2
        and len(z_lo_hi) == 2
    ):
        return [float(wall_lo_hi[0]), float(wall_lo_hi[1])], [float(z_lo_hi[0]), float(z_lo_hi[1])], recess_up
    return None, None, recess_up


def _pin_clearance_local(min_proxy_clearance_m, body_contact_radius, world_scale, proxy_mode):
    """Reserve the P0-3 offset and 0.3 mm of bind/evaluation tolerance."""
    required = max(float(min_proxy_clearance_m), float(body_contact_radius) + 0.0015 + 0.0003)
    if proxy_mode == RECESS_MODE_RADIAL:
        required = max(required, RADIAL_BACK_WALL_MIN_CLEARANCE_M)
    return required / world_scale


def _detect_symmetric_lr_pair(
    sk_coords: np.ndarray,
    regions: list[SoftRegionSpec],
    world_scale: float,
    up_local: Vector,
    shared_outward: Vector,
    per_region_outward: list[Vector],
) -> tuple[Vector, float] | None:
    """Return ``(mirror_axis, mirror_mid)`` when ``regions`` is a geometrically symmetric L/R pair."""
    if len(regions) != 2:
        return None
    sides = {str(r.side).upper() for r in regions}
    if sides != {"L", "R"}:
        return None

    fdir = shared_outward.normalized()
    mirror_axis = up_local.cross(fdir)
    if mirror_axis.length <= 1.0e-6:
        cand = Vector((1.0, 0.0, 0.0)) - up_local * up_local.x
        if cand.length <= 1.0e-4:
            cand = Vector((0.0, 1.0, 0.0)) - up_local * up_local.y
        mirror_axis = cand
    mirror_axis.normalize()

    axis_np = np.array([mirror_axis.x, mirror_axis.y, mirror_axis.z], dtype=np.float64)
    body_proj = sk_coords.astype(np.float64) @ axis_np
    body_med = float(np.median(body_proj)) if len(body_proj) > 0 else 0.0
    mirror_mid = body_med if abs(body_med) > (0.05 / world_scale) else 0.0

    # Ensure per-region outward directions are themselves mirror-symmetric across mirror_axis.
    if len(per_region_outward) == 2:
        o0 = per_region_outward[0].normalized()
        o1 = per_region_outward[1].normalized()
        o0_mir = (o0 - mirror_axis * (2.0 * float(o0.dot(mirror_axis)))).normalized()
        if float(o0_mir.dot(o1)) < 0.96:
            return None

    p0 = sk_coords[np.asarray(regions[0].seed_weights, dtype=np.float32) >= 0.15].astype(np.float64)
    p1 = sk_coords[np.asarray(regions[1].seed_weights, dtype=np.float32) >= 0.15].astype(np.float64)
    if len(p0) < 12 or len(p1) < 12:
        return None
    if abs(len(p0) - len(p1)) > max(6, int(0.08 * max(len(p0), len(p1)))):
        return None

    # Reflect p1 across mirror_axis = mirror_mid and verify exact point-cloud symmetry in world meters
    # (chunked pure-NumPy avoids both vertex-index subsampling bias and Blender-only KDTree imports).
    p1_proj = (p1 @ axis_np) - mirror_mid
    p1_mir = p1 - (2.0 * p1_proj[:, None]) * axis_np[None, :]
    chunk = 256
    d01 = np.empty(len(p0), dtype=np.float64)
    for s0 in range(0, len(p0), chunk):
        pts = p0[s0 : s0 + chunk]
        diff = pts[:, None, :] - p1_mir[None, :, :]
        d01[s0 : s0 + chunk] = (
            np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1)) * float(world_scale)
        )
    d10 = np.empty(len(p1_mir), dtype=np.float64)
    for s0 in range(0, len(p1_mir), chunk):
        pts = p1_mir[s0 : s0 + chunk]
        diff = pts[:, None, :] - p0[None, :, :]
        d10[s0 : s0 + chunk] = (
            np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1)) * float(world_scale)
        )

    mean_m = 0.5 * (float(d01.mean()) + float(d10.mean()))
    p95_m = max(float(np.percentile(d01, 95.0)), float(np.percentile(d10, 95.0)))
    if mean_m > 0.0025 or p95_m > 0.0050:
        return None
    return mirror_axis, mirror_mid


def _lower_overhang_allowance(points_m, normals, seed, outward, up, voxel_m):
    """Extra clearance below an undercut dome, in metres.

    A downward-facing surface returning towards the torso needs room behind
    its lowest point for the rounded back cap. Ignore nearly vertical rib
    surfaces and sparse outliers. The proxy still enforces its thickness floor.
    """
    height = points_m @ up
    front = points_m @ outward
    owned = seed >= 0.5
    if np.count_nonzero(owned) < 16:
        return 0.0
    span = np.ptp(height[owned])
    bottom = np.min(height[owned])
    low = owned & (height <= bottom + 0.35 * span)
    underside = low & (normals @ up < -0.25)
    returning = underside & (normals @ outward < -0.25)
    sole = underside & (height <= bottom + 0.06 * span)
    if np.count_nonzero(returning) < 6 or np.count_nonzero(sole) < 3:
        return 0.0
    run = np.median(front[sole]) - np.percentile(front[returning], 20)
    # Leave a shoulder for the beveled rim and limit extra travel on small cages.
    return float(np.clip(2.0 * run / 3.0, 0.0, min(2.5 * voxel_m, 0.20 * span)))


def _compact_target_weights(points_m, edges, eligible, pin_distance_m):
    """Static 8 mm root/perimeter bands; no attenuation on the outer free dome.

    A boundary lies halfway across an edge joining an eligible and an exterior
    sample. Geodesic distances follow the body topology, never a nearby fold.
    The two-hop coarse-sampling shoulder prevents an isolated full-scale jump.
    All distances are in metres; artist membership and pin exclusion are hard.
    """
    X=np.asarray(points_m,dtype=float); E=np.asarray(edges,dtype=np.intp).reshape(-1,2)
    valid=np.asarray(eligible,dtype=bool).copy(); pin=np.asarray(pin_distance_m,dtype=float)
    if (X.ndim!=2 or X.shape[1]!=3 or valid.shape!=(len(X),) or pin.shape!=(len(X),)
            or not np.isfinite(X).all() or np.any(np.isnan(pin)) or np.any(pin<0)
            or np.any(E<0) or np.any(E>=len(X))):
        raise ValueError("Invalid rest skin or pin distances.")
    valid &= pin>.002
    if not np.any(valid): return np.zeros(len(X),dtype=np.float32)
    a,b=E.T; length=np.linalg.norm(X[a]-X[b],axis=1)
    # Only the narrow band needs graph propagation.
    width=.008
    boundary=np.flatnonzero(valid[a]!=valid[b]); dist=np.full(len(X),np.inf)
    for j in boundary:
        v=a[j] if valid[a[j]] else b[j]
        dist[v]=min(dist[v],.5*length[j])
    todo=[(d,int(i)) for i,d in enumerate(dist) if d<width]
    heapq.heapify(todo)
    nbr={}
    for j in np.flatnonzero(valid[a]&valid[b]):
        x=int(a[j]); y=int(b[j]); h=length[j]
        nbr.setdefault(x,[]).append((y,h)); nbr.setdefault(y,[]).append((x,h))
    while todo:
        d,i=heapq.heappop(todo)
        if d!=dist[i]: continue
        for j,h in nbr.get(i,()):
            nd=d+h
            if nd<min(dist[j],width):
                dist[j]=nd; heapq.heappush(todo,(nd,j))
    w=np.minimum(np.clip(dist/width,0.,1.),np.clip((pin-.002)/width,0.,1.))
    w[~valid]=0.
    # On coarse surface sampling only, bridge zero to one in three edges or less.
    # This local envelope cannot diffuse into or erode a plateau.
    for _ in range(3):
        old=w.copy()
        np.minimum.at(w,a,old[b]+.4); np.minimum.at(w,b,old[a]+.4)
    return w.astype(np.float32)


def _metric_points(points, matrix_world, scene):
    m=np.asarray(matrix_world,dtype=float)
    scale=float(getattr(getattr(scene,"unit_settings",None),"scale_length",1.))
    if not math.isfinite(scale) or scale<=0.: raise ValueError("Invalid scene unit scale.")
    return (np.asarray(points,dtype=float)@m[:3,:3].T+m[:3,3])*scale


def _pin_distances(points, cage_vertices, polygons, pinned, active):
    """Metric distance to the actual curved pinned patch, not an axial plane."""
    result=np.full(len(points),np.inf)
    if not np.any(pinned): return result
    faces=[p for p in polygons if np.all(pinned[list(p)])]
    if not faces: faces=[p for p in polygons if np.count_nonzero(pinned[list(p)])>=2]
    ids=np.flatnonzero(active)
    if faces:
        tree=BVHTree.FromPolygons(cage_vertices.tolist(),faces)
        for i in ids:
            loc,_,_,d=tree.find_nearest(Vector(points[i]))
            if loc is None or not math.isfinite(float(d)):
                raise ValueError("Pinned cage patch could not be sampled.")
            result[i]=d
    else:
        p=cage_vertices[pinned]
        for start in range(0,len(ids),256):
            ix=ids[start:start+256]
            result[ix]=np.sqrt(np.sum((points[ix,None]-p[None])**2,axis=2).min(1))
    return result


def fitted_target_weights(context, body_obj, cage_obj, target_vgroup, *, rest_frame=None):
    """Calculate a replacement field for an existing fitted cage, without editing it.

    The original positive target set is an explicit ownership mask, not the new
    blend strength. A previously owned sample no longer inside the fitted cage,
    or inside its 2 mm backing exclusion, is never kept by this operation.
    The caller chooses whether to apply the array to that same target group.
    """
    if body_obj.type!="MESH" or cage_obj.type!="MESH" or target_vgroup not in body_obj.vertex_groups:
        raise ValueError("Expected an existing body, fitted cage and target group.")
    owned=get_vgroup_weights(body_obj,target_vgroup)>0.
    if not np.any(owned): raise ValueError("The fitted target group has no owned vertices.")
    pin=get_vgroup_weights(cage_obj,"Pin")>.5
    if not np.any(pin): raise ValueError("Fitted cage is missing its pinned backing.")
    scene=context.scene
    old,sub=scene.frame_current,scene.frame_subframe
    frame=int(rest_frame if rest_frame is not None else getattr(scene.nedo_settings,"frame_start",scene.frame_start))
    try:
        scene.frame_set(frame); context.view_layer.update()
        local,mesh=eval_bind_mesh_with_shapekeys(context,body_obj)
        try:
            edges=np.array([(e.verts[0].index,e.verts[1].index) for e in mesh.edges],dtype=np.intp)
            pts=_metric_points(local,body_obj.matrix_world,scene)
        finally: mesh.free()
        verts=_metric_points([v.co[:] for v in cage_obj.data.vertices],cage_obj.matrix_world,scene)
        faces=[tuple(p.vertices) for p in cage_obj.data.polygons]
        cage=BVHTree.FromPolygons(verts.tolist(),faces)
        for i in np.flatnonzero(owned):
            owned[i]=bvh_signed_dist(cage,Vector(pts[i]))[0]<0.
        dist=_pin_distances(pts,verts,faces,pin,owned)
        return _compact_target_weights(pts,edges,owned,dist)
    finally:
        scene.frame_set(old,subframe=sub); context.view_layer.update()


def build_soft_cage_from_weights(
    context: bpy.types.Context,
    body_obj: bpy.types.Object,
    proxy_obj: bpy.types.Object,
    proxy_bvh_bind: BVHTree,
    region: SoftRegionSpec,
    *,
    outward_dir: Vector,
    rig_obj: bpy.types.Object | None = None,
    anchor_bone: str = "",
    patch_thresh: float = 0.12,
    voxel_size: float = 0.010,
    front_inflate_m: float = 0.0028,
    rim_inflate_m: float = 0.0032,
    min_proxy_clearance_m: float = 0.0045,
    midline_gap_m: float = 0.0018,
    rest_frame: int | None = None,
    defer_commit: bool = False,
    deferred_target_out: dict[str, object] | None = None,
    mirror_source_cage: bpy.types.Object | None = None,
    mirror_plane_axis: Vector | None = None,
    mirror_plane_mid: float = 0.0,
) -> tuple[bpy.types.Object, dict[str, object]]:
    """Build a blunt-rim watertight soft-body cage + zero-cliff `NeDO_Soft_*` target vertex group."""
    scene = context.scene
    fdir = outward_dir.normalized()
    w_raw = np.asarray(region.seed_weights, dtype=np.float32)

    nedo_settings = getattr(scene, "nedo_settings", None)
    if rest_frame is None:
        target_frame = (
            int(nedo_settings.frame_start) if nedo_settings is not None else int(scene.frame_start)
        )
    else:
        target_frame = int(rest_frame)

    orig_frame = scene.frame_current
    need_frame_switch = orig_frame != target_frame
    if need_frame_switch:
        scene.frame_set(target_frame)
        context.view_layer.update()

    cage_obj: bpy.types.Object | None = None
    temp_meshes: list[bpy.types.Mesh] = []
    swapped = False
    bm_src: bmesh.types.BMesh | None = None
    bm_pre: bmesh.types.BMesh | None = None
    bm_f: bmesh.types.BMesh | None = None

    try:
        world_scale, up_local = _world_scale_and_up_local(body_obj)
        voxel_local = float(voxel_size) / world_scale
        front_inflate_local = float(front_inflate_m) / world_scale
        rim_inflate_local = float(rim_inflate_m) / world_scale
        proxy_mode = _proxy_recess_mode(proxy_obj)
        contact_radius = float(getattr(nedo_settings, "body_contact_radius", 0.002))
        min_proxy_clearance_local = _pin_clearance_local(
            min_proxy_clearance_m, contact_radius, world_scale, proxy_mode
        )
        midline_gap_local = float(midline_gap_m) / world_scale

        sk_coords, bm_src = eval_bind_mesh_with_shapekeys(context, body_obj)
        bm_src.verts.ensure_lookup_table()
        bm_src.faces.ensure_lookup_table()

        side_upper = region.side.upper()
        if side_upper == "L":
            side_sign = 1.0
        elif side_upper == "R":
            side_sign = -1.0
        else:
            side_sign = 0.0

        # Side axis orthogonal to both up_local and outward_dir (matches proxy_collider frame)
        side_axis = up_local.cross(fdir)
        if side_axis.length <= 1.0e-6:
            fallback_s = Vector((1.0, 0.0, 0.0)) - up_local * up_local.x
            if fallback_s.length <= 1.0e-4:
                fallback_s = Vector((0.0, 1.0, 0.0)) - up_local * up_local.y
            side_axis = fallback_s
        side_axis.normalize()

        side_np = np.array([side_axis.x, side_axis.y, side_axis.z], dtype=np.float64)
        body_side_projs = sk_coords.astype(np.float64) @ side_np
        body_side_med = float(np.median(body_side_projs)) if len(body_side_projs) > 0 else 0.0
        mid_side = body_side_med if abs(body_side_med) > (0.05 / world_scale) else 0.0

        # Orient side_sign to match actual weighted region side (handles glutes +Y & rotated rigs)
        if side_sign != 0.0:
            seed_mask = w_raw >= patch_thresh
            if np.any(seed_mask):
                w_seed = w_raw[seed_mask].astype(np.float64)
                w_seed_sum = float(w_seed.sum())
                if w_seed_sum > 1.0e-8:
                    reg_side_mean = float(np.dot(w_seed, body_side_projs[seed_mask]) / w_seed_sum)
                    if (reg_side_mean - mid_side) * side_sign < 0.0:
                        side_sign = -side_sign

        if side_sign != 0.0:
            side_margin_local = -0.002 / world_scale
            active_vids = {
                i
                for i in range(len(w_raw))
                if w_raw[i] >= patch_thresh
                and ((float(body_side_projs[i]) - mid_side) * side_sign) > side_margin_local
            }
        else:
            active_vids = {i for i in range(len(w_raw)) if w_raw[i] >= patch_thresh}

        if len(active_vids) < 12:
            raise RuntimeError(
                f"Too few vertices ({len(active_vids)}) in region '{region.label}' to build a soft cage."
            )

        body_neighbors: list[list[int]] = [[] for _ in range(len(sk_coords))]
        for e in bm_src.edges:
            u, v = e.verts[0].index, e.verts[1].index
            body_neighbors[u].append(v)
            body_neighbors[v].append(u)

        tmp_name = f"{region.cage_name}__tmp"
        stale_tmp = bpy.data.objects.get(tmp_name)
        if stale_tmp is not None:
            stale_data = stale_tmp.data
            bpy.data.objects.remove(stale_tmp, do_unlink=True)
            _safe_remove_mesh(stale_data)

        target_col = body_obj.users_collection[0] if body_obj.users_collection else scene.collection

        def _run_voxel_smooth(
            obj: bpy.types.Object, vox: float, sm_factor: float, sm_iters: int
        ) -> bmesh.types.BMesh:
            _check_voxel_budget(obj.data, float(vox))
            rm_m = obj.modifiers.new("NeDO_TempRemesh", "REMESH")
            rm_m.mode = "VOXEL"
            rm_m.voxel_size = float(vox)
            if hasattr(rm_m, "use_smooth_shade"):
                rm_m.use_smooth_shade = True
            sm_m = obj.modifiers.new("NeDO_TempSmooth", "SMOOTH")
            sm_m.factor = float(sm_factor)
            sm_m.iterations = int(sm_iters)
            try:
                context.view_layer.update()
                dg = context.evaluated_depsgraph_get()
                ev = obj.evaluated_get(dg)
                tmp_m = ev.to_mesh()
                bm_out = bmesh.new()
                try:
                    bm_out.from_mesh(tmp_m)
                except Exception:
                    bm_out.free()
                    raise
                finally:
                    ev.to_mesh_clear()
            finally:
                if sm_m.name in obj.modifiers:
                    obj.modifiers.remove(sm_m)
                if rm_m.name in obj.modifiers:
                    obj.modifiers.remove(rm_m)
            ensure_outward_normals(bm_out)
            return bm_out

        def _keep_largest_shell_and_triangulate(bm_shell: bmesh.types.BMesh) -> None:
            bm_shell.verts.ensure_lookup_table()
            bm_shell.verts.index_update()
            vis_s: set[int] = set()
            comps_s: list[list[bmesh.types.BMVert]] = []
            for vs in bm_shell.verts:
                if vs.index in vis_s:
                    continue
                comp_s: list[bmesh.types.BMVert] = []
                st_s = [vs]
                vis_s.add(vs.index)
                while st_s:
                    cur_s = st_s.pop()
                    comp_s.append(cur_s)
                    for es in cur_s.link_edges:
                        nbs = es.other_vert(cur_s)
                        if nbs.index not in vis_s:
                            vis_s.add(nbs.index)
                            st_s.append(nbs)
                comps_s.append(comp_s)
            if len(comps_s) > 1:
                comps_s.sort(key=len, reverse=True)
                bmesh.ops.delete(
                    bm_shell, geom=[v for c in comps_s[1:] for v in c], context="VERTS"
                )
            bmesh.ops.triangulate(bm_shell, faces=bm_shell.faces, quad_method="BEAUTY")
            ensure_outward_normals(bm_shell)

        if mirror_source_cage is not None and mirror_source_cage.type == "MESH":
            # Fast symmetric mirror-pair path: reflect the validated opposite-side cage across
            # the anatomical mirror plane, then flow through full R-side clearance, Pin, skinning,
            # and watertight/blunt-rim QA so L and R share identical silhouette and zero spikes.
            bm_src.free()
            bm_src = None
            m_axis = (
                mirror_plane_axis.normalized()
                if mirror_plane_axis is not None and mirror_plane_axis.length > 1.0e-6
                else side_axis
            )
            m_mid = float(mirror_plane_mid)
            src_to_body = body_obj.matrix_world.inverted() @ mirror_source_cage.matrix_world
            bm_f = bmesh.new()
            bm_f.from_mesh(mirror_source_cage.data)
            for v in bm_f.verts:
                co_b = src_to_body @ v.co
                v.co = co_b - m_axis * (2.0 * (float(co_b.dot(m_axis)) - m_mid))
            bmesh.ops.reverse_faces(bm_f, faces=bm_f.faces)
            _keep_largest_shell_and_triangulate(bm_f)
            sliced_mesh = bpy.data.meshes.new(f"{tmp_name}_Sliced")
            temp_meshes.append(sliced_mesh)
            bm_f.to_mesh(sliced_mesh)
            cage_obj = bpy.data.objects.new(tmp_name, sliced_mesh)
            cage_obj.matrix_world = body_obj.matrix_world.copy()
            target_col.objects.link(cage_obj)
        else:
            # 1. Extract largest connected surface patch & cap deeply behind wall plane
            keep_faces = [
                f for f in bm_src.faces if sum(1 for v in f.verts if v.index in active_vids) >= 2
            ]
            keep_set = set(keep_faces)
            drop_faces = [f for f in bm_src.faces if f not in keep_set]
            bmesh.ops.delete(bm_src, geom=drop_faces, context="FACES")
            orphans = [v for v in bm_src.verts if not v.link_faces]
            if orphans:
                bmesh.ops.delete(bm_src, geom=orphans, context="VERTS")

            bm_src.verts.ensure_lookup_table()
            visited: set[int] = set()
            comps: list[list[bmesh.types.BMVert]] = []
            for v in bm_src.verts:
                if v.index in visited:
                    continue
                comp: list[bmesh.types.BMVert] = []
                stack = [v]
                visited.add(v.index)
                while stack:
                    cur = stack.pop()
                    comp.append(cur)
                    for e in cur.link_edges:
                        nb = e.other_vert(cur)
                        if nb.index not in visited:
                            visited.add(nb.index)
                            stack.append(nb)
                comps.append(comp)
            comps.sort(key=len, reverse=True)
            if len(comps) > 1:
                bmesh.ops.delete(bm_src, geom=[v for c in comps[1:] for v in c], context="VERTS")

            bm_src.verts.ensure_lookup_table()
            bm_src.edges.ensure_lookup_table()
            boundary_edges = [e for e in bm_src.edges if len(e.link_faces) == 1]
            if boundary_edges:
                b_verts = list({v for e in boundary_edges for v in e.verts})
                b_fprojs = [v.co.dot(fdir) for v in b_verts]
                back_fp = float(np.percentile(b_fprojs, 10.0)) - (0.035 / world_scale)
                mean_co = sum((v.co for v in b_verts), Vector((0.0, 0.0, 0.0))) / len(b_verts)
                center_back = mean_co + fdir * (back_fp - mean_co.dot(fdir))
                v_center = bm_src.verts.new(center_back)
                for e in boundary_edges:
                    try:
                        bm_src.faces.new((e.verts[0], e.verts[1], v_center))
                    except ValueError:
                        pass
            ensure_outward_normals(bm_src)

            raw_mesh = bpy.data.meshes.new(f"{tmp_name}_Raw")
            temp_meshes.append(raw_mesh)
            bm_src.to_mesh(raw_mesh)
            bm_src.free()
            bm_src = None

            cage_obj = bpy.data.objects.new(tmp_name, raw_mesh)
            cage_obj.matrix_world = body_obj.matrix_world.copy()
            target_col.objects.link(cage_obj)

            # 2. Pre-remesh + smooth outward inflation into tight skin-hugging pre-solid
            pre_vox_local = max(0.004 / world_scale, voxel_local * 0.85)
            bm_pre = _run_voxel_smooth(cage_obj, vox=pre_vox_local, sm_factor=0.45, sm_iters=2)
            bm_pre.verts.ensure_lookup_table()
            fprojs = np.array([v.co.dot(fdir) for v in bm_pre.verts], dtype=np.float64)
            fp_min, fp_max = float(fprojs.min()), float(fprojs.max())
            fp_span = max(fp_max - fp_min, 1.0e-4 / world_scale)
            # Compensate extra voxel-smooth dome shrinkage ONLY when coarse voxels (> 6.5 mm) are requested
            vox_shrink_comp = max(0.0, float(voxel_size) - 0.0065) * 0.70 / world_scale
            for v in bm_pre.verts:
                front_t = float(np.clip((v.co.dot(fdir) - fp_min) / fp_span, 0.0, 1.0))
                inflate = (
                    rim_inflate_local
                    + (front_inflate_local - rim_inflate_local) * front_t
                    + vox_shrink_comp * (0.4 + 0.6 * front_t)
                )
                v.co += v.normal * inflate
            ensure_outward_normals(bm_pre)

            # 3. Clean solid planar bisections BEFORE final remesh (prevents knife-edge slivers!)
            wall_lo_hi, z_lo_hi, recess_up = _resolve_proxy_recess_wall(proxy_obj, fdir, up_local)
            pad_fwd_local = min_proxy_clearance_local + (0.0022 / world_scale)

            if (
                wall_lo_hi is not None
                and z_lo_hi is not None
                and len(wall_lo_hi) == 2
                and len(z_lo_hi) == 2
            ):
                rf_lo, rf_hi = float(wall_lo_hi[0]), float(wall_lo_hi[1])
                bz_lo, bz_hi = float(z_lo_hi[0]), float(z_lo_hi[1])
                slope = (rf_hi - rf_lo) / max(bz_hi - bz_lo, 1.0e-4 / world_scale)
                plane_no_raw = fdir - recess_up * slope
                plane_no = plane_no_raw.normalized()
                d_plane = (rf_lo + pad_fwd_local) - slope * bz_lo
                plane_co = plane_no_raw * (d_plane / max(plane_no_raw.length_squared, 1.0e-12))
                # Only bisect if enough solid remains in front of the plane
                max_pre_front = max(float((v.co - plane_co).dot(plane_no)) for v in bm_pre.verts)
                if max_pre_front > max(voxel_local * 1.5, 0.015 / world_scale):
                    geom_all = list(bm_pre.verts) + list(bm_pre.edges) + list(bm_pre.faces)
                    bmesh.ops.bisect_plane(
                        bm_pre,
                        geom=geom_all,
                        plane_co=plane_co,
                        plane_no=plane_no,
                        clear_inner=True,
                        clear_outer=False,
                    )
                    bm_pre.edges.ensure_lookup_table()
                    b_edges_cut = [e for e in bm_pre.edges if len(e.link_faces) == 1]
                    if b_edges_cut:
                        bmesh.ops.holes_fill(bm_pre, edges=b_edges_cut, sides=0)
                    ensure_outward_normals(bm_pre)
            else:
                # Fallback back-plane bisection for RADIAL_NORMAL, recess_depth=0.0, or custom proxies:
                # ray-cast behind region skin seeds into proxy_bvh_bind so the deep Step-1 (-35 mm) cap
                # is trimmed cleanly before conformal back carving.
                seed_mask_fb = w_raw >= 0.30
                if side_sign != 0.0:
                    seed_mask_fb &= ((body_side_projs - mid_side) * side_sign) > (-0.002 / world_scale)
                seed_ids_fb = np.flatnonzero(seed_mask_fb)
                if len(seed_ids_fb) == 0:
                    seed_ids_fb = np.array(sorted(active_vids), dtype=np.int64)
                ray_start_off = 0.04 / world_scale
                ray_max_dist = 0.25 / world_scale
                hit_fps: list[float] = []
                seed_fps: list[float] = []
                for si_fb in seed_ids_fb:
                    p_s = Vector(sk_coords[int(si_fb)])
                    seed_fps.append(float(p_s.dot(fdir)))
                    h_loc, _hn, _hi, _hd = proxy_bvh_bind.ray_cast(
                        p_s + fdir * ray_start_off, -fdir, ray_max_dist
                    )
                    if h_loc is not None:
                        hit_fps.append(float(h_loc.dot(fdir)))
                if hit_fps and seed_fps:
                    skin_max_fp_fb = max(seed_fps)
                    est_wall_fp = float(np.percentile(hit_fps, 20.0))
                    min_solid_depth = max(voxel_local * 2.2, 0.015 / world_scale)
                    cut_fp = min(est_wall_fp + pad_fwd_local, skin_max_fp_fb - min_solid_depth)
                    plane_co_fb = fdir * cut_fp
                    pre_signed_fb = [float((v.co - plane_co_fb).dot(fdir)) for v in bm_pre.verts]
                    max_pre_front = max(pre_signed_fb)
                    min_pre_front = min(pre_signed_fb)
                    if (
                        max_pre_front > max(voxel_local * 1.5, 0.015 / world_scale)
                        and min_pre_front < (-voxel_local * 0.5)
                    ):
                        geom_all = list(bm_pre.verts) + list(bm_pre.edges) + list(bm_pre.faces)
                        bmesh.ops.bisect_plane(
                            bm_pre,
                            geom=geom_all,
                            plane_co=plane_co_fb,
                            plane_no=fdir,
                            clear_inner=True,
                            clear_outer=False,
                        )
                        bm_pre.edges.ensure_lookup_table()
                        b_edges_cut = [e for e in bm_pre.edges if len(e.link_faces) == 1]
                        if b_edges_cut:
                            res_fill = bmesh.ops.holes_fill(bm_pre, edges=b_edges_cut, sides=0)
                            cap_faces = [
                                g for g in res_fill.get("geom", []) if isinstance(g, bmesh.types.BMFace)
                            ]
                            if cap_faces:
                                bmesh.ops.triangulate(bm_pre, faces=cap_faces, quad_method="BEAUTY")
                                long_cap_edges = [
                                    e
                                    for e in bm_pre.edges
                                    if e.calc_length() > voxel_local * 2.0
                                ]
                                if long_cap_edges:
                                    bmesh.ops.subdivide_edges(
                                        bm_pre,
                                        edges=long_cap_edges,
                                        cuts=2,
                                        use_grid_fill=False,
                                    )
                                    bmesh.ops.triangulate(
                                        bm_pre, faces=bm_pre.faces, quad_method="BEAUTY"
                                    )
                        ensure_outward_normals(bm_pre)

            if side_sign != 0.0 and midline_gap_m > 0.0:
                mid_no = side_axis * side_sign
                mid_co = side_axis * (
                    mid_side + side_sign * (midline_gap_local + (0.0004 / world_scale))
                )
                max_pre_side = max(float((v.co - mid_co).dot(mid_no)) for v in bm_pre.verts)
                if max_pre_side > max(voxel_local * 1.5, 0.012 / world_scale):
                    geom_all = list(bm_pre.verts) + list(bm_pre.edges) + list(bm_pre.faces)
                    bmesh.ops.bisect_plane(
                        bm_pre,
                        geom=geom_all,
                        plane_co=mid_co,
                        plane_no=mid_no,
                        clear_inner=True,
                        clear_outer=False,
                    )
                    bm_pre.edges.ensure_lookup_table()
                    b_edges_mid = [e for e in bm_pre.edges if len(e.link_faces) == 1]
                    if b_edges_mid:
                        bmesh.ops.holes_fill(bm_pre, edges=b_edges_mid, sides=0)
                    ensure_outward_normals(bm_pre)

            # 3b. Thickness-aware back-only conformal proxy clearance BEFORE final remesh:
            # Push thick back-cap vertices off the curved proxy wall (including curved RADIAL_NORMAL
            # pockets), and cleanly trim wafer-thin unrecessed outer skirts without destroying the cage
            # on shallow/zero-recess proxies, while locking the front dome strictly to the visible skin.
            bm_pre.verts.ensure_lookup_table()
            if len(bm_pre.verts) > 0:
                pre_fp_arr = np.array([v.co.dot(fdir) for v in bm_pre.verts], dtype=np.float64)
                pre_fp_min = float(pre_fp_arr.min())
                pre_fp_max = float(pre_fp_arr.max())
                pre_fp_span = max(pre_fp_max - pre_fp_min, 1.0e-4 / world_scale)
                pre_clear_local = min_proxy_clearance_local + max(
                    0.0024 / world_scale, voxel_local * 0.45
                )
                trim_clear_local = min_proxy_clearance_local + min(
                    0.0012 / world_scale, voxel_local * 0.14
                )
                med_limit_pre = mid_side + side_sign * (midline_gap_local + (0.0003 / world_scale))
                bm_pre.normal_update()

                # First pass: trim wafer-thin rear/rim fringes whose front wall sits inside trim_clear_local
                pre_bvh_chk = BVHTree.FromBMesh(bm_pre)
                min_wall_thick = max(voxel_local * 0.62, 0.0040 / world_scale)
                min_wall_thick_push = max(voxel_local * 0.60, 0.0038 / world_scale)
                ray_eps = max(1.0e-4, voxel_local * 0.12)
                front_verts_pre = [v for v in bm_pre.verts if float(v.normal.dot(fdir)) > 0.20]
                genuine_front_clear = sum(
                    1
                    for v in front_verts_pre
                    if bvh_signed_dist(proxy_bvh_bind, v.co)[0] >= (trim_clear_local + min_wall_thick)
                )
                thin_fringe: list[bmesh.types.BMVert] = []
                for v in bm_pre.verts:
                    front_frac = float(np.clip((v.co.dot(fdir) - pre_fp_min) / pre_fp_span, 0.0, 1.0))
                    ndot_v = float(v.normal.dot(fdir))
                    if front_frac >= 0.70 and ndot_v > 0.20:
                        continue
                    sd, _loc, pdir = bvh_signed_dist(proxy_bvh_bind, v.co)
                    if sd >= trim_clear_local:
                        continue
                    need = trim_clear_local - sd
                    if float(pdir.dot(fdir)) >= 0.35:
                        mdir = pdir
                    else:
                        cand_d = pdir + fdir * 0.85
                        mdir = cand_d.normalized() if cand_d.length > 1.0e-8 else fdir
                    if float(v.normal.dot(mdir)) > 0.30:
                        # Front-facing surface itself violates proxy clearance -> thin unrecessed fringe
                        thin_fringe.append(v)
                    else:
                        h_loc, _hn, _hi, h_dist = pre_bvh_chk.ray_cast(v.co + mdir * ray_eps, mdir)
                        if h_loc is None or (float(h_dist) + ray_eps) < (need + min_wall_thick):
                            thin_fringe.append(v)

                thin_set = set(thin_fringe)
                surv_verts_pre = [v for v in bm_pre.verts if v not in thin_set]
                surv_fp_span = (
                    (
                        max(float(v.co.dot(fdir)) for v in surv_verts_pre)
                        - min(float(v.co.dot(fdir)) for v in surv_verts_pre)
                    )
                    if len(surv_verts_pre) >= 36
                    else 0.0
                )
                min_keep_front = max(20, int(0.18 * max(len(front_verts_pre), 1)))
                if (
                    thin_fringe
                    and genuine_front_clear >= min_keep_front
                    and len(surv_verts_pre) >= max(36, int(0.25 * len(bm_pre.verts)))
                    and surv_fp_span >= max(voxel_local * 1.4, 0.009 / world_scale)
                ):
                    bmesh.ops.delete(bm_pre, geom=thin_fringe, context="VERTS")
                    # Prune isolated 1-face boundary teeth/peninsulas left by voxel-edge trimming.
                    for _ear_pass in range(3):
                        bm_pre.faces.ensure_lookup_table()
                        ear_faces = [
                            f
                            for f in bm_pre.faces
                            if sum(1 for e in f.edges if len(e.link_faces) == 1) >= 2
                        ]
                        if not ear_faces or len(bm_pre.faces) - len(ear_faces) < 24:
                            break
                        bmesh.ops.delete(bm_pre, geom=ear_faces, context="FACES")
                    loose_e = [e for e in bm_pre.edges if len(e.link_faces) == 0]
                    if loose_e:
                        bmesh.ops.delete(bm_pre, geom=loose_e, context="EDGES")
                    loose_v = [v for v in bm_pre.verts if len(v.link_faces) == 0]
                    if loose_v:
                        bmesh.ops.delete(bm_pre, geom=loose_v, context="VERTS")
                    bm_pre.verts.ensure_lookup_table()
                    bm_pre.verts.index_update()
                    vis_p: set[int] = set()
                    comps_p: list[list[bmesh.types.BMVert]] = []
                    for vp in bm_pre.verts:
                        if vp.index in vis_p:
                            continue
                        cp: list[bmesh.types.BMVert] = []
                        sp = [vp]
                        vis_p.add(vp.index)
                        while sp:
                            cur_p = sp.pop()
                            cp.append(cur_p)
                            for ep in cur_p.link_edges:
                                nbp = ep.other_vert(cur_p)
                                if nbp.index not in vis_p:
                                    vis_p.add(nbp.index)
                                    sp.append(nbp)
                        comps_p.append(cp)
                    if len(comps_p) > 1:
                        comps_p.sort(key=len, reverse=True)
                        bmesh.ops.delete(bm_pre, geom=[v for c in comps_p[1:] for v in c], context="VERTS")
                    _cap_boundary_loops_fan(bm_pre)
                    long_e_pre = [e for e in bm_pre.edges if e.calc_length() > voxel_local * 2.2]
                    if long_e_pre:
                        bmesh.ops.subdivide_edges(bm_pre, edges=long_e_pre, cuts=2, use_grid_fill=False)
                        bmesh.ops.triangulate(bm_pre, faces=bm_pre.faces, quad_method="BEAUTY")
                    ensure_outward_normals(bm_pre)
                    bm_pre.verts.ensure_lookup_table()
                    bm_pre.verts.index_update()

                # Conformal back-only push BEFORE final remesh, strictly thickness-clamped against the
                # opposing front wall so rear vertices never invert through the front dome.
                for _pre_it in range(10):
                    bm_pre.verts.ensure_lookup_table()
                    bm_pre.verts.index_update()
                    bm_pre.normal_update()
                    pre_bvh_it = BVHTree.FromBMesh(bm_pre)
                    moved_pre: set[int] = set()
                    max_step_pre = voxel_local * 0.75
                    for v in bm_pre.verts:
                        ndot_v = float(v.normal.dot(fdir))
                        if ndot_v > 0.20:
                            continue
                        sd, _loc, pdir = bvh_signed_dist(proxy_bvh_bind, v.co)
                        if sd < pre_clear_local:
                            if float(pdir.dot(fdir)) >= 0.35:
                                mdir = pdir
                            else:
                                cand_d = pdir + fdir * 0.85
                                mdir = cand_d.normalized() if cand_d.length > 1.0e-8 else fdir
                            h_loc, _hn, _hi, h_dist = pre_bvh_it.ray_cast(v.co + mdir * ray_eps, mdir)
                            if h_loc is None:
                                continue
                            avail = (float(h_dist) + ray_eps) - min_wall_thick_push
                            if avail <= 1.0e-5:
                                continue
                            back_w = 1.0 - smoothstep_scalar(-0.15, 0.20, ndot_v)
                            step = min(pre_clear_local - sd, avail, max_step_pre) * back_w
                            if step <= 1.0e-6:
                                continue
                            new_co = v.co + mdir * step
                            if side_sign != 0.0 and midline_gap_m > 0.0:
                                c_side = float(new_co.dot(side_axis))
                                if (c_side - med_limit_pre) * side_sign < 0.0:
                                    new_co += side_axis * (med_limit_pre - c_side)
                            v.co = new_co
                            moved_pre.add(v.index)
                    if not moved_pre:
                        break
                    bm_pre.verts.ensure_lookup_table()
                    old_pos = {vi: bm_pre.verts[vi].co.copy() for vi in moved_pre}
                    for vi in moved_pre:
                        v = bm_pre.verts[vi]
                        nbs = [e.other_vert(v) for e in v.link_edges]
                        if nbs:
                            avg = (
                                sum((old_pos.get(nb.index, nb.co) for nb in nbs), Vector((0.0, 0.0, 0.0)))
                                / float(len(nbs))
                            )
                            cand = old_pos[vi].lerp(avg, 0.35)
                            delta_c = cand - old_pos[vi]
                            if delta_c.length > 1.0e-6:
                                dc_dir = delta_c.normalized()
                                h_loc_s, _hn_s, _hi_s, h_dist_s = pre_bvh_it.ray_cast(
                                    old_pos[vi] + dc_dir * ray_eps, dc_dir
                                )
                                if h_loc_s is None or (float(h_dist_s) + ray_eps - delta_c.length) >= (
                                    min_wall_thick_push * 0.85
                                ):
                                    v.co = cand
                    bm_pre.normal_update()
                ensure_outward_normals(bm_pre)

            sliced_mesh = bpy.data.meshes.new(f"{tmp_name}_Sliced")
            temp_meshes.append(sliced_mesh)
            bm_pre.to_mesh(sliced_mesh)
            bm_pre.free()
            bm_pre = None
            cage_obj.data = sliced_mesh
            _safe_remove_mesh(raw_mesh)

            # 4. FINAL CLEAN VOXEL REMESH + SMOOTH + BEAUTY TRIANGULATION (ZERO rigid forward shift!)
            bm_f = _run_voxel_smooth(cage_obj, vox=voxel_local, sm_factor=0.50, sm_iters=4)
            _keep_largest_shell_and_triangulate(bm_f)

        rigid_shift_mm = 0.0
        target_clear_local = min_proxy_clearance_local + (0.0004 / world_scale)
        med_limit_post = (
            mid_side + side_sign * max(0.0012 / world_scale, midline_gap_local * 0.65)
        )
        # RADIAL_NORMAL has no flat wall to hide thin rear skirts behind, so it keeps the same 4.0 mm
        # wall floor as the pre-remesh pass (and never relaxes it while smoothing/polishing).
        radial_proxy = proxy_mode == RECESS_MODE_RADIAL
        if radial_proxy:
            min_cage_thick_post = min(0.0050 / world_scale, max(voxel_local * 0.62, 0.0040 / world_scale))
            thick_relax_guard = thick_relax_polish = 1.0
        else:
            min_cage_thick_post = min(0.0046 / world_scale, max(voxel_local * 0.55, 0.0036 / world_scale))
            thick_relax_guard, thick_relax_polish = 0.80, 0.75
        ray_eps_post = max(1.0e-4, voxel_local * 0.12)

        def _rear_only_clearance_guard(bm_target: bmesh.types.BMesh, max_iters: int = 6) -> float:
            """Thickness-clamped, cliff-free back-only proxy clearance guard (locks front dome)."""
            bm_target.verts.ensure_lookup_table()
            bm_target.verts.index_update()
            bm_target.normal_update()
            nv_t = len(bm_target.verts)
            if nv_t == 0:
                return 0.0
            f_fp_t = np.array([v.co.dot(fdir) for v in bm_target.verts], dtype=np.float64)
            fp_t_min = float(f_fp_t.min())
            fp_t_span = max(float(f_fp_t.max()) - fp_t_min, 1.0e-4 / world_scale)
            init_ndot_t = np.array([float(v.normal.dot(fdir)) for v in bm_target.verts], dtype=np.float64)
            orig_cos_t = [v.co.copy() for v in bm_target.verts]
            # 1.0 on strictly rear-facing back wall (ndot <= -0.15, including curved RADIAL_NORMAL),
            # smoothly tapering to 0.0 on the front dome (ndot >= 0.25) with zero step cliff.
            rear_mask_t = np.array(
                [
                    (1.0 - smoothstep_scalar(-0.15, 0.25, float(init_ndot_t[vi])))
                    * (
                        1.0
                        - smoothstep_scalar(
                            0.80,
                            0.92,
                            float(np.clip((f_fp_t[vi] - fp_t_min) / fp_t_span, 0.0, 1.0)),
                        )
                        if init_ndot_t[vi] > -0.25
                        else 1.0
                    )
                    for vi in range(nv_t)
                ],
                dtype=np.float64,
            )
            max_step_it = voxel_local * 0.45

            for _post_it in range(max_iters):
                bm_target.verts.ensure_lookup_table()
                bm_target.verts.index_update()
                bm_target.normal_update()
                bm_t_bvh = BVHTree.FromBMesh(bm_target)
                req_disp = [Vector((0.0, 0.0, 0.0)) for _ in range(nv_t)]
                viol_mask = np.zeros(nv_t, dtype=bool)
                for vi, v in enumerate(bm_target.verts):
                    rm_w = float(rear_mask_t[vi])
                    if rm_w <= 1.0e-3:
                        continue
                    sd, _loc, pdir = bvh_signed_dist(proxy_bvh_bind, v.co)
                    if sd < min_proxy_clearance_local:
                        if float(pdir.dot(fdir)) >= 0.35:
                            mdir = pdir
                        else:
                            cand_d = pdir + fdir * 0.85
                            mdir = cand_d.normalized() if cand_d.length > 1.0e-8 else fdir
                        h_loc, _hn, _hi, h_dist = bm_t_bvh.ray_cast(
                            v.co + mdir * ray_eps_post, mdir
                        )
                        if h_loc is None:
                            continue
                        avail = (float(h_dist) + ray_eps_post) - min_cage_thick_post
                        if avail <= 1.0e-5:
                            continue
                        need = min(target_clear_local - sd, avail, max_step_it) * rm_w
                        if need > 1.0e-6:
                            req_disp[vi] = mdir * need
                            viol_mask[vi] = True

                if not np.any(viol_mask):
                    break

                disp = [d.copy() for d in req_disp]
                for _diff_it in range(4):
                    next_disp = [d.copy() for d in disp]
                    for vi, v in enumerate(bm_target.verts):
                        rm_w = float(rear_mask_t[vi])
                        if rm_w <= 1.0e-3:
                            next_disp[vi] = Vector((0.0, 0.0, 0.0))
                            continue
                        nbs = [e.other_vert(v).index for e in v.link_edges]
                        if not nbs:
                            continue
                        avg_d = (
                            sum((disp[nb] for nb in nbs), Vector((0.0, 0.0, 0.0)))
                            / float(len(nbs))
                        )
                        blended = disp[vi].lerp(avg_d, 0.45) * rm_w
                        if viol_mask[vi] and rm_w >= 0.65:
                            if float(blended.dot(req_disp[vi])) < float(req_disp[vi].length_squared):
                                blended = req_disp[vi].copy()
                        next_disp[vi] = blended
                    disp = next_disp

                moved_any_it = False
                for vi, v in enumerate(bm_target.verts):
                    d_len = float(disp[vi].length)
                    if d_len > 1.0e-7:
                        d_dir = disp[vi] / d_len
                        h_loc_d, _hn_d, _hi_d, h_dist_d = bm_t_bvh.ray_cast(
                            v.co + d_dir * ray_eps_post, d_dir
                        )
                        if h_loc_d is not None:
                            avail_d = (float(h_dist_d) + ray_eps_post) - min_cage_thick_post
                            if avail_d <= 1.0e-6:
                                continue
                            if d_len > avail_d:
                                d_len = avail_d
                        cand_co = v.co + d_dir * d_len
                        if side_sign != 0.0 and midline_gap_m > 0.0:
                            c_side = float(cand_co.dot(side_axis))
                            if (c_side - med_limit_post) * side_sign < 0.0:
                                cand_co += side_axis * (med_limit_post - c_side)
                        v.co = cand_co
                        moved_any_it = True
                if not moved_any_it:
                    break

                # Gently relax displaced rear neighborhood + any sharp rear crease with tangential
                # projection onto the clearance iso-surface so creases unfold instead of freezing.
                for _sm_it in range(3):
                    bm_target.normal_update()
                    bm_sm_bvh = BVHTree.FromBMesh(bm_target)
                    sharp_rear_verts: set[int] = set()
                    for e in bm_target.edges:
                        if len(e.link_faces) == 2:
                            dot_e = max(
                                -1.0,
                                min(
                                    1.0,
                                    float(e.link_faces[0].normal.dot(e.link_faces[1].normal)),
                                ),
                            )
                            if (180.0 - math.degrees(math.acos(dot_e))) < 40.0:
                                for ev in e.verts:
                                    if rear_mask_t[ev.index] > 1.0e-3:
                                        sharp_rear_verts.add(ev.index)
                                        for ne in ev.link_edges:
                                            ov = ne.other_vert(ev)
                                            if rear_mask_t[ov.index] > 1.0e-3:
                                                sharp_rear_verts.add(ov.index)
                    cur_cos = [v.co.copy() for v in bm_target.verts]
                    for vi, v in enumerate(bm_target.verts):
                        rm_w = float(rear_mask_t[vi])
                        if rm_w <= 1.0e-3:
                            continue
                        is_sharp = vi in sharp_rear_verts
                        if (not is_sharp) and disp[vi].length <= 1.0e-7:
                            continue
                        nbs = [e.other_vert(v).index for e in v.link_edges]
                        if not nbs:
                            continue
                        avg_co = (
                            sum((cur_cos[nb] for nb in nbs), Vector((0.0, 0.0, 0.0)))
                            / float(len(nbs))
                        )
                        alpha = 0.50 if is_sharp else (0.30 * rm_w)
                        cand = cur_cos[vi].lerp(avg_co, alpha)
                        if side_sign != 0.0 and midline_gap_m > 0.0:
                            c_side = float(cand.dot(side_axis))
                            if (c_side - med_limit_post) * side_sign < 0.0:
                                cand += side_axis * (med_limit_post - c_side)
                        sd_old = bvh_signed_dist(proxy_bvh_bind, cur_cos[vi])[0]
                        sd_cand, _lc, pdir_c = bvh_signed_dist(proxy_bvh_bind, cand)
                        min_allow = min(min_proxy_clearance_local, sd_old)
                        if sd_cand < min_allow:
                            push_c = pdir_c if float(pdir_c.dot(fdir)) >= 0.25 else fdir
                            cand = cand + push_c * (min_allow - sd_cand + 1.0e-5 / world_scale)
                            sd_cand = bvh_signed_dist(proxy_bvh_bind, cand)[0]
                        if sd_cand >= min_allow - 1.0e-5 / world_scale:
                            delta_s = cand - cur_cos[vi]
                            dl_s = float(delta_s.length)
                            if dl_s > 1.0e-7:
                                hs_loc, _hs_n, _hs_i, hs_dist = bm_sm_bvh.ray_cast(
                                    cur_cos[vi] + (delta_s / dl_s) * ray_eps_post,
                                    delta_s / dl_s,
                                )
                                if (
                                    hs_loc is None
                                    or (float(hs_dist) + ray_eps_post - dl_s)
                                    >= min_cage_thick_post * thick_relax_guard
                                ):
                                    v.co = cand
                ensure_outward_normals(bm_target)

            return (
                max(
                    (
                        (bm_target.verts[vi].co - orig_cos_t[vi]).length
                        for vi in range(len(bm_target.verts))
                    ),
                    default=0.0,
                )
                * world_scale
                * 1000.0
            )

        back_adjust_mm = _rear_only_clearance_guard(bm_f, max_iters=10)

        # Iterative localized front-apex coverage guard: smooth voxel remesh can shrink sharp
        # protruding tips (e.g. 6-8 mm nipples). Apply a localized radial puff around ONLY
        # protruding apex seed vertices (0-op on smooth domes!).
        body_fp_all = sk_coords @ np.array([fdir.x, fdir.y, fdir.z], dtype=np.float32)

        def _apply_localized_apex_puff(bm_target: bmesh.types.BMesh) -> None:
            bm_target.verts.ensure_lookup_table()
            bm_target.verts.index_update()
            if len(bm_target.verts) == 0:
                return
            f_fp_pre = np.array([v.co.dot(fdir) for v in bm_target.verts], dtype=np.float64)
            fp_pin_est = float(np.percentile(f_fp_pre, 28.0))
            fp_front_cut = fp_pin_est + 0.35 * max(
                float(f_fp_pre.max() - fp_pin_est), 0.015 / world_scale
            )
            apex_mask = (w_raw >= 0.42) & (body_fp_all >= fp_front_cut)
            if side_sign != 0.0:
                apex_mask &= ((body_side_projs - mid_side) * side_sign) > (0.002 / world_scale)
            apex_ids = np.flatnonzero(apex_mask)
            if len(apex_ids) == 0:
                return

            min_req_apex = 0.0018 / world_scale
            settled_apex_depth = 0.00225 / world_scale
            target_apex_depth = 0.0027 / world_scale
            max_step_puff = 0.0026 / world_scale
            max_total_puff = 0.010 / world_scale
            r_inner = max(voxel_local * 0.85, 0.006 / world_scale)
            r_outer = max(voxel_local * 3.2, 0.022 / world_scale)
            med_limit = (
                mid_side + side_sign * max(0.0012 / world_scale, midline_gap_local * 0.65)
            )
            total_puff = np.zeros(len(bm_target.verts), dtype=np.float64)
            triggered_ids: set[int] = set()

            for puff_it in range(6):
                bm_target.verts.ensure_lookup_table()
                bm_target.verts.index_update()
                bm_t_bvh = BVHTree.FromBMesh(bm_target)
                protruding_seeds: list[tuple[Vector, float]] = []
                max_seed_fp = -1.0e18
                for ai in apex_ids:
                    ai_int = int(ai)
                    p_ai = Vector(sk_coords[ai_int])
                    sd_ai, loc_ai, pdir_ai = bvh_signed_dist(bm_t_bvh, p_ai)
                    # Only puff strictly front-facing protruding tips (e.g. nipples), NEVER
                    # laterally trimmed outer rim skirts from shallow/RADIAL_NORMAL carving.
                    if float(pdir_ai.dot(fdir)) < 0.55:
                        continue
                    if sd_ai > 0.0 and float((p_ai - loc_ai).dot(fdir)) < (-0.0005 / world_scale):
                        continue
                    depth_ai = float(-sd_ai)
                    thresh = settled_apex_depth if ai_int in triggered_ids else min_req_apex
                    if depth_ai < thresh:
                        triggered_ids.add(ai_int)
                        req_puff = min(max_step_puff, target_apex_depth - depth_ai)
                        if req_puff > 1.0e-6:
                            protruding_seeds.append((p_ai, req_puff))
                            sfp = float(p_ai.dot(fdir))
                            if sfp > max_seed_fp:
                                max_seed_fp = sfp
                if not protruding_seeds:
                    break

                max_puff_fp = max_seed_fp + target_apex_depth + (0.0004 / world_scale)
                bm_target.normal_update()
                moved_puff = False
                for vi, v in enumerate(bm_target.verts):
                    rem_cap = max_total_puff - float(total_puff[vi])
                    if rem_cap <= 1.0e-6:
                        continue
                    align = smoothstep_scalar(0.05, 0.40, float(v.normal.dot(fdir)))
                    if align <= 0.0:
                        continue
                    local_puff = 0.0
                    v_co = v.co
                    for p_seed, req_puff in protruding_seeds:
                        dist_s = (v_co - p_seed).length
                        if dist_s < r_outer:
                            w_rad = 1.0 - smoothstep_scalar(r_inner, r_outer, dist_s)
                            cand_puff = req_puff * w_rad
                            if cand_puff > local_puff:
                                local_puff = cand_puff
                    step = min(local_puff * align, rem_cap)
                    if step > 1.0e-6:
                        push_dir = v.normal * 0.65 + fdir * 0.35
                        push_dir = push_dir.normalized() if push_dir.length > 1.0e-8 else v.normal
                        cand_co = v_co + push_dir * step
                        cand_fp = float(cand_co.dot(fdir))
                        if cand_fp > max_puff_fp and float(v_co.dot(fdir)) < max_puff_fp:
                            cand_co -= fdir * (cand_fp - max_puff_fp)
                        if side_sign != 0.0 and midline_gap_m > 0.0:
                            c_side = float(cand_co.dot(side_axis))
                            if (c_side - med_limit) * side_sign < 0.0:
                                cand_co += side_axis * (med_limit - c_side)
                        eff_step = float((cand_co - v_co).length)
                        if eff_step > 1.0e-6:
                            v.co = cand_co
                            total_puff[vi] += eff_step
                            moved_puff = True
                if not moved_puff:
                    break
                ensure_outward_normals(bm_target)

        _apply_localized_apex_puff(bm_f)

        # Blunt-rim safety polish with tangential iso-surface projection so pinched rear edges
        # (e.g. coarse A-cup / tight skirts / curved glutes & thighs) unfold cleanly without
        # freezing or shrinking the front apex.
        def _polish_blunt_rim(
            bm_target: bmesh.types.BMesh,
            *,
            allow_front_seeds: bool = False,
            max_iters: int = 16,
        ) -> None:
            bm_target.verts.ensure_lookup_table()
            bm_target.verts.index_update()
            if len(bm_target.verts) == 0:
                return
            f_fp_chk = np.array([v.co.dot(fdir) for v in bm_target.verts], dtype=np.float64)
            fp_c_min = float(f_fp_chk.min())
            fp_c_span = max(float(f_fp_chk.max()) - fp_c_min, 1.0e-4 / world_scale)
            best_sharp = 10**9
            best_min_dih = -1.0
            best_cos: list[Vector] | None = None
            for _blunt_it in range(max_iters):
                bm_target.normal_update()
                sharp_seeds: set[int] = set()
                acute_seeds: set[int] = set()
                cur_sharp_lt25 = 0
                cur_min_dih = 180.0
                for e in bm_target.edges:
                    if len(e.link_faces) == 2:
                        dot_e = max(
                            -1.0,
                            min(1.0, float(e.link_faces[0].normal.dot(e.link_faces[1].normal))),
                        )
                        dih_deg = 180.0 - math.degrees(math.acos(dot_e))
                        if dih_deg < cur_min_dih:
                            cur_min_dih = dih_deg
                        if dih_deg < 25.0:
                            cur_sharp_lt25 += 1
                        if dih_deg < 34.0:
                            sharp_seeds.add(e.verts[0].index)
                            sharp_seeds.add(e.verts[1].index)
                            if dih_deg < 26.0:
                                acute_seeds.add(e.verts[0].index)
                                acute_seeds.add(e.verts[1].index)
                if (cur_sharp_lt25 < best_sharp) or (
                    cur_sharp_lt25 == best_sharp and cur_min_dih > best_min_dih
                ):
                    best_sharp = cur_sharp_lt25
                    best_min_dih = cur_min_dih
                    best_cos = [v.co.copy() for v in bm_target.verts]
                if not sharp_seeds or (cur_sharp_lt25 == 0 and cur_min_dih >= 29.0):
                    break
                relax_ring: set[int] = set(sharp_seeds)
                for _r in range(2):
                    nxt_ring: set[int] = set()
                    for vi in relax_ring:
                        v = bm_target.verts[vi]
                        for ne in v.link_edges:
                            nxt_ring.add(ne.other_vert(v).index)
                    relax_ring.update(nxt_ring)
                bm_p_bvh = BVHTree.FromBMesh(bm_target)
                cur_cos_b = [v.co.copy() for v in bm_target.verts]
                moved_any = False
                for vi in relax_ring:
                    v = bm_target.verts[vi]
                    ff_v = float(np.clip((v.co.dot(fdir) - fp_c_min) / fp_c_span, 0.0, 1.0))
                    is_acute = vi in acute_seeds
                    if (
                        ff_v >= 0.65
                        and float(v.normal.dot(fdir)) > 0.20
                        and not (allow_front_seeds and (vi in sharp_seeds))
                    ):
                        continue
                    nbs = [e.other_vert(v).index for e in v.link_edges]
                    if not nbs:
                        continue
                    avg_co = (
                        sum((cur_cos_b[nb] for nb in nbs), Vector((0.0, 0.0, 0.0)))
                        / float(len(nbs))
                    )
                    alpha = 0.42 if (allow_front_seeds and is_acute) else (0.38 if vi in sharp_seeds else 0.22)
                    cand = cur_cos_b[vi].lerp(avg_co, alpha)
                    if side_sign != 0.0 and midline_gap_m > 0.0:
                        c_side = float(cand.dot(side_axis))
                        if (c_side - med_limit_post) * side_sign < 0.0:
                            cand += side_axis * (med_limit_post - c_side)
                    sd_old = bvh_signed_dist(proxy_bvh_bind, cur_cos_b[vi])[0]
                    sd_cand, _lc, pdir_c = bvh_signed_dist(proxy_bvh_bind, cand)
                    min_allow = min(min_proxy_clearance_local, sd_old)
                    if sd_cand < min_allow:
                        push_c = pdir_c if float(pdir_c.dot(fdir)) >= 0.25 else fdir
                        cand = cand + push_c * (min_allow - sd_cand + 1.0e-5 / world_scale)
                        sd_cand = bvh_signed_dist(proxy_bvh_bind, cand)[0]
                    if sd_cand >= min_allow - 1.0e-5 / world_scale:
                        delta_b = cand - cur_cos_b[vi]
                        dl_b = float(delta_b.length)
                        if dl_b > 1.0e-7:
                            hb_loc, _hb_n, _hb_i, hb_dist = bm_p_bvh.ray_cast(
                                cur_cos_b[vi] + (delta_b / dl_b) * ray_eps_post,
                                delta_b / dl_b,
                            )
                            thick_req = (
                                min_cage_thick_post * (0.45 if (allow_front_seeds and is_acute) else thick_relax_polish)
                            )
                            if hb_loc is None or (float(hb_dist) + ray_eps_post - dl_b) >= thick_req:
                                v.co = cand
                                moved_any = True
                if not moved_any:
                    break
                ensure_outward_normals(bm_target)
            # Restore best non-regressing iterate if final step oscillated back down
            if best_cos is not None and len(best_cos) == len(bm_target.verts):
                bm_target.normal_update()
                end_sharp = 0
                end_min_dih = 180.0
                for e in bm_target.edges:
                    if len(e.link_faces) == 2:
                        dot_e = max(
                            -1.0,
                            min(1.0, float(e.link_faces[0].normal.dot(e.link_faces[1].normal))),
                        )
                        dih_deg = 180.0 - math.degrees(math.acos(dot_e))
                        if dih_deg < end_min_dih:
                            end_min_dih = dih_deg
                        if dih_deg < 25.0:
                            end_sharp += 1
                if (end_sharp > best_sharp) or (end_sharp == best_sharp and end_min_dih < best_min_dih):
                    for vi, co_b in enumerate(best_cos):
                        bm_target.verts[vi].co = co_b
                    ensure_outward_normals(bm_target)

        def _count_bm_defects(bm_chk_d: bmesh.types.BMesh) -> tuple[int, int]:
            bm_chk_d.verts.ensure_lookup_table()
            bm_chk_d.verts.index_update()
            bm_chk_d.faces.ensure_lookup_table()
            bm_chk_d.faces.index_update()
            bm_chk_d.normal_update()
            sharp_cnt = 0
            for e in bm_chk_d.edges:
                if len(e.link_faces) == 2:
                    dot_e = max(
                        -1.0,
                        min(1.0, float(e.link_faces[0].normal.dot(e.link_faces[1].normal))),
                    )
                    if (180.0 - math.degrees(math.acos(dot_e))) < 25.0:
                        sharp_cnt += 1
            bvh_d = BVHTree.FromBMesh(bm_chk_d)
            pairs_d = bvh_d.overlap(bvh_d)
            seen_d: set[tuple[int, int]] = set()
            si_cnt = 0
            for i_f, j_f in pairs_d:
                if i_f == j_f:
                    continue
                k_f = (i_f, j_f) if i_f < j_f else (j_f, i_f)
                if k_f in seen_d:
                    continue
                seen_d.add(k_f)
                vi_f = {v.index for v in bm_chk_d.faces[i_f].verts}
                vj_f = {v.index for v in bm_chk_d.faces[j_f].verts}
                if vi_f.isdisjoint(vj_f):
                    si_cnt += 1
            return sharp_cnt, si_cnt

        def _is_bm_watertight(bm_w: bmesh.types.BMesh) -> bool:
            if len(bm_w.faces) == 0:
                return False
            for e in bm_w.edges:
                if len(e.link_faces) != 2:
                    return False
            return True

        def _bm_min_dihedral_deg(bm_m: bmesh.types.BMesh) -> float:
            bm_m.normal_update()
            min_d = 180.0
            for e in bm_m.edges:
                if len(e.link_faces) == 2:
                    dot_e = max(
                        -1.0,
                        min(1.0, float(e.link_faces[0].normal.dot(e.link_faces[1].normal))),
                    )
                    d = 180.0 - math.degrees(math.acos(dot_e))
                    if d < min_d:
                        min_d = d
            return min_d

        def _repair_sliver_and_sharp_edges(bm_target: bmesh.types.BMesh, vox_ref: float) -> bool:
            """Manifold-safe local collapse & unfold for micro-slivers and <25 deg creases."""
            bm_work = bm_target.copy()
            changed = False
            short_thresh = max(0.035 * float(vox_ref), 1.5e-4 / world_scale)
            try:
                for _pass in range(6):
                    bm_work.verts.ensure_lookup_table()
                    bm_work.edges.ensure_lookup_table()
                    bm_work.faces.ensure_lookup_table()
                    bm_work.normal_update()

                    # Find shortest bad edges (micro-slivers or <25.5 deg folds)
                    bad_edges: list[tuple[float, bmesh.types.BMEdge]] = []
                    for e in bm_work.edges:
                        if len(e.link_faces) != 2:
                            continue
                        elen = float(e.calc_length())
                        dot_e = max(
                            -1.0,
                            min(1.0, float(e.link_faces[0].normal.dot(e.link_faces[1].normal))),
                        )
                        dih = 180.0 - math.degrees(math.acos(dot_e))
                        if elen < short_thresh or dih < 25.5:
                            bad_edges.append((elen, e))
                    if not bad_edges:
                        break
                    bad_edges.sort(key=lambda pair: pair[0])

                    collapsed_this_pass = False
                    for _elen, e in bad_edges:
                        if not e.is_valid or len(e.link_faces) != 2:
                            continue
                        v0, v1 = e.verts[0], e.verts[1]
                        if len(v0.link_edges) < 4 or len(v1.link_edges) < 4:
                            continue
                        n0 = {ne.other_vert(v0) for ne in v0.link_edges if ne != e}
                        n1 = {ne.other_vert(v1) for ne in v1.link_edges if ne != e}
                        # Closed-manifold link condition: exactly 2 shared neighbors (the 2 opposite verts)
                        if len(n0 & n1) != 2:
                            continue
                        mid = (v0.co + v1.co) * 0.5
                        if side_sign != 0.0 and midline_gap_m > 0.0:
                            c_side = float(mid.dot(side_axis))
                            if (c_side - med_limit_post) * side_sign < 0.0:
                                mid += side_axis * (med_limit_post - c_side)
                        sd_mid = bvh_signed_dist(proxy_bvh_bind, mid)[0]
                        sd_end = min(
                            bvh_signed_dist(proxy_bvh_bind, v0.co)[0],
                            bvh_signed_dist(proxy_bvh_bind, v1.co)[0],
                        )
                        if sd_mid < min(min_proxy_clearance_local, sd_end) - 2.0e-4 / world_scale:
                            continue
                        v0.co = mid
                        v1.co = mid
                        try:
                            bmesh.ops.collapse(bm_work, edges=[e], uvs=False)
                        except Exception:
                            continue
                        collapsed_this_pass = True
                        changed = True
                        break

                    if collapsed_this_pass:
                        bmesh.ops.triangulate(bm_work, faces=bm_work.faces, quad_method="BEAUTY")
                        ensure_outward_normals(bm_work)
                    else:
                        break

                if changed:
                    _polish_blunt_rim(bm_work, allow_front_seeds=True, max_iters=24)
                    ensure_outward_normals(bm_work)
                    if _is_bm_watertight(bm_work):
                        old_s, old_si = _count_bm_defects(bm_target)
                        new_s, new_si = _count_bm_defects(bm_work)
                        if (new_si <= old_si) and (
                            new_s < old_s
                            or (new_s == old_s and _bm_min_dihedral_deg(bm_work) >= _bm_min_dihedral_deg(bm_target))
                        ):
                            tmp_sync = bpy.data.meshes.new(f"{tmp_name}_SliverSync")
                            try:
                                bm_work.to_mesh(tmp_sync)
                                bm_target.clear()
                                bm_target.from_mesh(tmp_sync)
                                ensure_outward_normals(bm_target)
                                return True
                            finally:
                                _safe_remove_mesh(tmp_sync)
                return False
            finally:
                bm_work.free()

        # Pinned-base guarantee: a contiguous curved chest-wall backing patch (16%–22% of cage verts,
        # strictly back-facing toward the recessed proxy wall) becomes the `Pin` group and must sit
        # OUTSIDE the proxy collider (no proxy recess mode may silently accept a pinned vertex inside it).
        lift_r_in_local = max(voxel_local * 2.0, 2.0 * min_cage_thick_post, 0.008 / world_scale)
        lift_r_out_local = lift_r_in_local + max(voxel_local * 4.0, 0.016 / world_scale)

        def _pinned_vertex_ids(bm_target: bmesh.types.BMesh) -> np.ndarray:
            bm_target.verts.ensure_lookup_table()
            bm_target.verts.index_update()
            bm_target.normal_update()
            n_verts = len(bm_target.verts)
            if n_verts < 8:
                raise RuntimeError(
                    f"Cage '{region.cage_name}' has too few vertices ({n_verts}) to form a valid Pin patch."
                )

            ndot = np.empty(n_verts, dtype=np.float64)
            pdot = np.empty(n_verts, dtype=np.float64)
            sds = np.empty(n_verts, dtype=np.float64)
            fp = np.empty(n_verts, dtype=np.float64)
            coords = np.empty((n_verts, 3), dtype=np.float64)
            for vi, v in enumerate(bm_target.verts):
                co = v.co
                vn = v.normal
                sd_v, _loc_v, pdir_v = bvh_signed_dist(proxy_bvh_bind, co)
                ndot[vi] = float(vn.dot(fdir))
                pdot[vi] = float(vn.dot(pdir_v))
                sds[vi] = float(sd_v)
                fp[vi] = float(co.dot(fdir))
                coords[vi, 0] = float(co.x)
                coords[vi, 1] = float(co.y)
                coords[vi, 2] = float(co.z)

            finite_sds = np.isfinite(sds)
            sd_fallback = (
                float(np.max(sds[finite_sds])) + (0.05 / world_scale)
                if np.any(finite_sds)
                else (0.05 / world_scale)
            )
            sd_clean = np.where(finite_sds, sds, sd_fallback)
            # Clamp below at min_proxy_clearance_local so lifting pinned vertices to clearance
            # during _enforce_pinned_clearance does not oscillate pin membership.
            sd_eff = np.maximum(sd_clean, float(min_proxy_clearance_local))

            # Cap strictly below half the mesh even on small cages so we never pin all vertices
            hard_cap = max(4, min(n_verts - 4, n_verts // 2, int(round(0.22 * n_verts))))
            min_k = (
                min(hard_cap, max(12, int(0.14 * n_verts)))
                if n_verts >= 60
                else min(hard_cap, max(4, int(0.14 * n_verts)))
            )
            max_k = max(min_k, hard_cap)
            target_k = min(max_k, max(min_k, int(round(0.19 * n_verts))))

            def _largest_component(mask_arr: np.ndarray) -> list[int]:
                cand_set_loc = {int(i) for i in np.flatnonzero(mask_arr).tolist()}
                if not cand_set_loc:
                    return []
                visited_loc: set[int] = set()
                best_comp: list[int] = []
                best_key: tuple[int, float, int] = (0, 1.0e18, 10**9)
                for start_i in sorted(cand_set_loc):
                    if start_i in visited_loc:
                        continue
                    comp: list[int] = []
                    stack = [start_i]
                    visited_loc.add(start_i)
                    while stack:
                        cur_i = stack.pop()
                        comp.append(cur_i)
                        v_bm = bm_target.verts[cur_i]
                        for e in v_bm.link_edges:
                            nb_i = e.other_vert(v_bm).index
                            if nb_i in cand_set_loc and nb_i not in visited_loc:
                                visited_loc.add(nb_i)
                                stack.append(nb_i)
                    comp_min_sd = float(np.min(sd_eff[comp]))
                    comp_key = (-len(comp), round(comp_min_sd, 9), min(comp))
                    if not best_comp or comp_key < best_key:
                        best_comp = comp
                        best_key = comp_key
                return best_comp

            # Tiered back-facing (-fdir) + proxy-facing (-pdir) pools; NEVER pin exterior skin (ndot > 0.05)
            strict_need = max(min_k, int(math.ceil(0.12 * n_verts)))
            main_comp = _largest_component((ndot <= -0.15) & (pdot <= -0.15))
            if len(main_comp) < strict_need:
                comp_relax0 = _largest_component((ndot <= 0.0) & (pdot < 0.0))
                if len(comp_relax0) > len(main_comp):
                    main_comp = comp_relax0
            if len(main_comp) < min_k:
                comp_relax1 = _largest_component((ndot <= 0.05) & (pdot <= 0.0))
                if len(comp_relax1) > len(main_comp):
                    main_comp = comp_relax1
            if len(main_comp) < 4:
                raise RuntimeError(
                    f"Cage '{region.cage_name}': only {len(main_comp)} contiguous back-facing "
                    f"chest-wall vertices found (need >= 4); refusing to pin exterior skin."
                )

            cand_ids = np.array(sorted(main_comp), dtype=np.int64)

            # Normalize proximity to proxy wall, rear depth along outward_dir, and back-facing alignment
            sd_c = sd_eff[cand_ids]
            sd_lo = float(np.percentile(sd_c, 5.0))
            sd_hi = float(np.percentile(sd_c, 95.0))
            sd_span = max(sd_hi - sd_lo, 0.008 / world_scale)
            sd_norm = np.clip((sd_eff - sd_lo) / sd_span, 0.0, 2.0)

            fp_c = fp[cand_ids]
            fp_min = float(np.min(fp_c))
            fp_span = max(float(np.max(fp_c)) - fp_min, 0.012 / world_scale, 1.0e-6)
            fp_norm = np.clip((fp - fp_min) / fp_span, 0.0, 2.0)

            # Alignment: -1.0 -> 0.0 (squarely facing chest wall / proxy), 0.0 -> 1.0
            ndot_norm = np.clip(ndot + 1.0, 0.0, 2.0)
            pdot_norm = np.clip(pdot + 1.0, 0.0, 2.0)

            # Mild centering around the deep proxy-adjacent back-wall centroid so back caps
            # concentrate on the chest-wall backing rather than creeping onto lower/outer flanks.
            core_w = (
                np.exp(-0.6 * sd_norm[cand_ids])
                * np.exp(-2.0 * fp_norm[cand_ids])
                * np.maximum(0.05, -ndot[cand_ids])
                * np.maximum(0.05, -pdot[cand_ids])
            )
            w_sum = float(np.sum(core_w))
            if w_sum > 1.0e-12:
                c_back = np.sum(coords[cand_ids] * core_w[:, None], axis=0) / w_sum
            else:
                c_back = coords[cand_ids].mean(axis=0)
            r_dist = np.linalg.norm(coords - c_back[None, :], axis=1)
            r_scale = max(float(np.percentile(r_dist[cand_ids], 95.0)), 0.010 / world_scale)
            r_norm = np.clip(r_dist / r_scale, 0.0, 2.0)

            scores = (
                0.35 * sd_norm
                + 1.35 * fp_norm
                + 0.45 * ndot_norm
                + 0.45 * pdot_norm
                + 0.20 * r_norm
            )

            # Best-first contiguous growth strictly inside the largest back-facing component
            cand_set = set(main_comp)
            seed = min(
                main_comp,
                key=lambda i: (round(float(scores[i]), 9), round(float(fp[i]), 9), int(i)),
            )

            selected: set[int] = {int(seed)}
            heap: list[tuple[float, float, int]] = []
            pushed: set[int] = {int(seed)}

            def _push_neighbors(vi: int) -> None:
                v_bm = bm_target.verts[vi]
                for e in v_bm.link_edges:
                    nb = e.other_vert(v_bm).index
                    if nb in cand_set and nb not in pushed:
                        pushed.add(nb)
                        heapq.heappush(
                            heap,
                            (round(float(scores[nb]), 9), round(float(fp[nb]), 9), int(nb)),
                        )

            _push_neighbors(int(seed))
            while len(selected) < target_k and heap:
                _sc, _fp_v, vi = heapq.heappop(heap)
                if vi in selected:
                    continue
                selected.add(vi)
                _push_neighbors(vi)

            # Close isolated 1-vertex interior pin-holes completely surrounded by pinned neighbors
            if len(selected) < max_k:
                holes = [
                    v.index
                    for v in bm_target.verts
                    if v.index not in selected
                    and ndot[v.index] <= 0.05
                    and pdot[v.index] <= 0.0
                    and len(v.link_edges) > 0
                    and all(e.other_vert(v).index in selected for e in v.link_edges)
                ]
                for hi in holes:
                    if len(selected) >= max_k:
                        break
                    selected.add(int(hi))

            return np.array(sorted(selected), dtype=np.int64)

        def _pinned_clearances(bm_target: bmesh.types.BMesh, ids: np.ndarray) -> np.ndarray:
            return np.array(
                [bvh_signed_dist(proxy_bvh_bind, bm_target.verts[int(i)].co)[0] for i in ids],
                dtype=np.float64,
            )

        def _enforce_pinned_clearance(bm_target: bmesh.types.BMesh, max_iters: int = 12) -> None:
            """Lift the cage locally until every pinned vertex clears the proxy by the required distance.

            Each pinned vertex below ``min_proxy_clearance_local`` asks for a push of (required - sd)
            along the proxy outward normal. The push is applied to the WHOLE local patch (back wall and
            exterior wall alike) through a smooth distance falloff, so the wall thickness is unchanged by
            construction (the exterior wall is nudged outward together with the pins and never collapses
            below the thickness guard) and the surface stays free of creases.
            """
            for _ in range(max_iters):
                bm_target.verts.ensure_lookup_table()
                bm_target.verts.index_update()
                pin_pos, pin_push, pin_dir = [], [], []
                # A recessed rim can include free points that would fail
                # the solver's rest-contact check even after all pins clear.
                required = np.full(len(bm_target.verts), min_proxy_clearance_local)
                if not radial_proxy:
                    # Allow for differential armature deformation between the
                    # rigid cage and the skinned collider at the bind frame.
                    required.fill((contact_radius + 0.00035) / world_scale)
                    try:
                        required[_pinned_vertex_ids(bm_target)] = min_proxy_clearance_local
                    except RuntimeError:
                        required.fill(min_proxy_clearance_local)
                for vertex in bm_target.verts:
                    co = vertex.co
                    sd, _loc, pdir = bvh_signed_dist(proxy_bvh_bind, co)
                    clearance = required[vertex.index]
                    if sd < clearance:
                        pin_pos.append((co.x, co.y, co.z))
                        pin_push.append(clearance - sd + 0.00002 / world_scale)
                        pin_dir.append((pdir.x, pdir.y, pdir.z))
                if not pin_pos:
                    return
                p_pos = np.asarray(pin_pos, dtype=np.float64)
                p_push = np.asarray(pin_push, dtype=np.float64)
                p_dir = np.asarray(pin_dir, dtype=np.float64)
                all_pos = np.array([(v.co.x, v.co.y, v.co.z) for v in bm_target.verts], dtype=np.float64)
                dist = np.linalg.norm(all_pos[:, None, :] - p_pos[None, :, :], axis=2)  # (N, M)
                t = np.clip((dist - lift_r_in_local) / max(lift_r_out_local - lift_r_in_local, 1.0e-9), 0.0, 1.0)
                w = 1.0 - t * t * (3.0 - 2.0 * t)
                amp = w * p_push[None, :]
                mag = amp.max(axis=1)
                dir_sum = np.einsum("nm,mc->nc", amp, p_dir)
                dir_len = np.linalg.norm(dir_sum, axis=1)
                moving = np.flatnonzero((mag > 1.0e-7) & (dir_len > 1.0e-12))
                if len(moving) == 0:
                    return
                for vi in moving.tolist():
                    d = dir_sum[vi] / dir_len[vi] * mag[vi]
                    bm_target.verts[vi].co += Vector((float(d[0]), float(d[1]), float(d[2])))
                ensure_outward_normals(bm_target)

        def _verify_pinned_clearance(bm_target: bmesh.types.BMesh) -> np.ndarray:
            """Verify the actual final pin group against the full P0-3 clearance requirement."""
            ids = _pinned_vertex_ids(bm_target)
            sds = _pinned_clearances(bm_target, ids)
            bad = ~np.isfinite(sds) | (sds < min_proxy_clearance_local)
            if np.any(bad):
                raise RuntimeError(
                    f"Cage '{region.cage_name}': {int(bad.sum())} of {len(ids)} pinned vertices stay inside or "
                    f"closer than {min_proxy_clearance_local * world_scale * 1000.0:.2f} mm to the proxy collider "
                    f"(worst clearance {float(sds.min()) * world_scale * 1000.0:.2f} mm, required "
                    f"{min_proxy_clearance_local * world_scale * 1000.0:.2f} mm, proxy recess mode {proxy_mode}). "
                    "Reduce the recess depth, lower the cage voxel size or move the pin region."
                )
            mask = np.zeros(len(bm_target.verts), dtype=bool)
            mask[ids] = True
            return mask

        def _count_real_bm_self_intersections(bm_chk_si: bmesh.types.BMesh) -> int:
            """Count genuine non-adjacent triangle-triangle self-intersections (not AABB false positives)."""
            bm_chk_si.verts.ensure_lookup_table()
            bm_chk_si.verts.index_update()
            bm_chk_si.faces.ensure_lookup_table()
            if len(bm_chk_si.faces) == 0:
                return 0
            verts_np = np.array([(v.co.x, v.co.y, v.co.z) for v in bm_chk_si.verts], dtype=np.float64)
            tris_list = [
                (f.verts[0].index, f.verts[1].index, f.verts[2].index)
                for f in bm_chk_si.faces
                if len(f.verts) == 3
            ]
            if not tris_list:
                return 0
            from .deep_preflight import find_triangle_intersections  # noqa: PLC0415

            tris_np = np.asarray(tris_list, dtype=np.int64)
            return len(find_triangle_intersections(verts_np, tris_np, max_pairs=4))

        def _candidate_passes_all_qa(bm_cand: bmesh.types.BMesh) -> tuple[bool, np.ndarray]:
            if not _is_bm_watertight(bm_cand):
                return False, np.zeros(0, dtype=bool)
            if _bm_min_dihedral_deg(bm_cand) < 25.0:
                return False, np.zeros(0, dtype=bool)
            if _count_real_bm_self_intersections(bm_cand) > 0:
                return False, np.zeros(0, dtype=bool)
            try:
                return True, _verify_pinned_clearance(bm_cand)
            except RuntimeError:
                return False, np.zeros(0, dtype=bool)

        # Preserve a clean pre-repair baseline so bounded fallback remeshes never re-inflate.
        bm_pre_repair = bm_f.copy()
        pin_mask_final = np.zeros(0, dtype=bool)
        try:
            # Stage 0 (fast path — 0-op overhead on clean domes): polish + pinned clearance.
            _polish_blunt_rim(bm_f)
            _enforce_pinned_clearance(bm_f)
            _polish_blunt_rim(bm_f)
            _enforce_pinned_clearance(bm_f, max_iters=6)

            qa_ok, pin_mask_final = _candidate_passes_all_qa(bm_f)

            # Stage 1: local constrained unfold (including sharp front creases) + manifold sliver collapse.
            if not qa_ok:
                _polish_blunt_rim(bm_f, allow_front_seeds=True, max_iters=28)
                _repair_sliver_and_sharp_edges(bm_f, voxel_local)
                _enforce_pinned_clearance(bm_f, max_iters=8)
                _polish_blunt_rim(bm_f, allow_front_seeds=True, max_iters=16)
                _enforce_pinned_clearance(bm_f, max_iters=6)
                qa_ok, pin_mask_final = _candidate_passes_all_qa(bm_f)

            # Stages 2..6: bounded voxel remesh fallback ladder starting from preserved bm_pre_repair.
            # Never degrade a mirrored L/R pair into a coarse remesh; let the caller fall back to a
            # normal full-resolution independent build on the R side instead.
            if not qa_ok and mirror_source_cage is None:
                coarse_10mm_scale = max(1.55, (0.010 / world_scale) / max(voxel_local, 1e-6))
                remesh_ladder = (
                    (1.00, 0.50, 5),
                    (1.15, 0.55, 6),
                    (0.85, 0.50, 6),
                    (1.30, 0.55, 8),
                    (coarse_10mm_scale, 0.55, 6),
                )
                for r_scale, r_sm, r_iters in remesh_ladder:
                    repair_mesh = bpy.data.meshes.new(f"{tmp_name}_Repair")
                    temp_meshes.append(repair_mesh)
                    bm_cand: bmesh.types.BMesh | None = None
                    try:
                        bm_pre_repair.to_mesh(repair_mesh)
                        cage_obj.data = repair_mesh
                        vox_try = max(0.004 / world_scale, voxel_local * float(r_scale))
                        bm_cand = _run_voxel_smooth(
                            cage_obj, vox=vox_try, sm_factor=float(r_sm), sm_iters=int(r_iters)
                        )
                        _keep_largest_shell_and_triangulate(bm_cand)
                        _rear_only_clearance_guard(bm_cand, max_iters=3)
                        _apply_localized_apex_puff(bm_cand)
                        _polish_blunt_rim(bm_cand, allow_front_seeds=True, max_iters=24)
                        _repair_sliver_and_sharp_edges(bm_cand, vox_try)
                        _enforce_pinned_clearance(bm_cand)
                        _polish_blunt_rim(bm_cand, allow_front_seeds=True, max_iters=16)
                        _enforce_pinned_clearance(bm_cand, max_iters=6)
                        ensure_outward_normals(bm_cand)
                        cand_ok, cand_pm = _candidate_passes_all_qa(bm_cand)
                        if cand_ok:
                            bm_f.free()
                            bm_f = bm_cand
                            bm_cand = None
                            pin_mask_final = cand_pm
                            qa_ok = True
                            break
                    finally:
                        cage_obj.data = sliced_mesh
                        if bm_cand is not None:
                            bm_cand.free()
                        _safe_remove_mesh(repair_mesh)

            if not qa_ok:
                _verify_pinned_clearance(bm_f)
                raise RuntimeError(f"Cage '{region.cage_name}' failed blunt-rim QA or surface integrity checks.")
        finally:
            bm_pre_repair.free()

        pin_mask_final = _verify_pinned_clearance(bm_f)

        final_mesh = bpy.data.meshes.new(f"{region.cage_name}_Mesh__tmp")
        temp_meshes.append(final_mesh)
        bm_f.to_mesh(final_mesh)
        bm_f.free()
        bm_f = None

        cage_obj.data = final_mesh
        _safe_remove_mesh(sliced_mesh)

        if len(final_mesh.polygons) > 0:
            final_mesh.polygons.foreach_set("use_smooth", [True] * len(final_mesh.polygons))
            final_mesh.update()

        b_e, nm_e, f_c = inspect_mesh_manifold(final_mesh)
        if f_c == 0 or b_e > 0 or nm_e > 0:
            raise RuntimeError(
                f"Cage '{region.cage_name}' is not watertight "
                f"(faces={f_c}, boundary={b_e}, non_manifold={nm_e})."
            )

        surf_qa = audit_closed_surface_quality(final_mesh, world_scale=world_scale)
        if surf_qa["min_interior_dihedral_deg"] < 25.0 or surf_qa["sharp_edges_lt25"] > 0:
            raise RuntimeError(f"Cage '{region.cage_name}' failed blunt-rim QA: {surf_qa}")

        # Assign Pin group on curved chest-wall backing patch (exact set verified outside the proxy)
        final_fp = np.array([Vector(v.co).dot(fdir) for v in final_mesh.vertices], dtype=np.float64)
        pin_weights = pin_mask_final.astype(np.float32)
        set_vgroup_weights(cage_obj, "Pin", pin_weights)

        # Follow body world transform & bind cage rigidly to anchor_bone (if rigged)
        ct_con = cage_obj.constraints.new("COPY_TRANSFORMS")
        ct_con.name = "NeDO_CopyBodyTransforms"
        ct_con.target = body_obj

        if rig_obj is not None and anchor_bone:
            set_vgroup_weights(
                cage_obj, anchor_bone, np.ones(len(final_mesh.vertices), dtype=np.float32)
            )
            arm_mod = cage_obj.modifiers.new("NeDO_CageArmature", "ARMATURE")
            arm_mod.object = rig_obj
            arm_mod.use_vertex_groups = True

        cage_obj.color = (0.76, 0.42, 1.00, 0.90)
        cage_obj.display_type = "WIRE"
        cage_obj.hide_render = True
        cage_obj["nedo_outward_dir"] = [float(fdir.x), float(fdir.y), float(fdir.z)]

        # Atomic swap: remove previous cage ONLY AFTER watertight & blunt-rim QA have passed!
        # When called inside an outer CageBuildTransaction (defer_commit=True), keep staged under
        # its temporary name until EVERY cage in the transaction passes QA.
        if not defer_commit:
            existing = bpy.data.objects.get(region.cage_name)
            if existing is not None and existing != cage_obj:
                od = existing.data
                bpy.data.objects.remove(existing, do_unlink=True)
                _safe_remove_mesh(od)
            cage_obj.name = region.cage_name
            final_mesh.name = f"{region.cage_name}_Mesh"
            swapped = True

        # 5. Zero-cliff BFS + depth-inside-cage smooth skinning target vertex group on body_obj
        bm_chk = bmesh.new()
        try:
            bm_chk.from_mesh(final_mesh)
            ensure_outward_normals(bm_chk)
            cage_bvh = BVHTree.FromBMesh(bm_chk)
        finally:
            bm_chk.free()

        c_verts_np = np.array([list(v.co) for v in final_mesh.vertices], dtype=np.float64)
        c_pad_local = 0.005 / world_scale
        c_lo = c_verts_np.min(axis=0) - c_pad_local
        c_hi = c_verts_np.max(axis=0) + c_pad_local

        depth_inside = np.full(len(sk_coords), -1.0, dtype=np.float32)
        bbox_mask = (
            (sk_coords[:, 0] >= c_lo[0])
            & (sk_coords[:, 0] <= c_hi[0])
            & (sk_coords[:, 1] >= c_lo[1])
            & (sk_coords[:, 1] <= c_hi[1])
            & (sk_coords[:, 2] >= c_lo[2])
            & (sk_coords[:, 2] <= c_hi[2])
        )
        if side_sign != 0.0:
            bbox_mask &= ((body_side_projs - mid_side) * side_sign) > (0.001 / world_scale)

        cand_ids = np.flatnonzero(bbox_mask)
        for ci in cand_ids:
            sd, _, _ = bvh_signed_dist(cage_bvh, Vector(sk_coords[ci]))
            depth_inside[ci] = float(-sd)

        # The free outer skin naturally lies close to the enclosing dome. Depth
        # therefore selects INSIDE, but is not a blend factor over the whole breast.
        # Artist seed ownership and true <=2 mm pinned-backing exclusion stay hard.
        eligible=(depth_inside>0.) & (w_raw>.18)
        body_points=_metric_points(sk_coords,body_obj.matrix_world,scene)
        cage_points=_metric_points(c_verts_np,body_obj.matrix_world,scene)
        pin_bool=pin_weights>.5
        faces=[tuple(face.vertices) for face in final_mesh.polygons]
        pin_dist=_pin_distances(body_points,cage_points,faces,pin_bool,eligible)
        body_edges=np.asarray([(i,j) for i,nb in enumerate(body_neighbors) for j in nb if i<j],dtype=np.intp)
        w_smooth=_compact_target_weights(body_points,body_edges,eligible,pin_dist)
        active_cand=np.flatnonzero(w_smooth>0.).tolist()
        body_fp=sk_coords @ np.array([fdir.x,fdir.y,fdir.z],dtype=np.float32)

        if defer_commit and deferred_target_out is not None:
            deferred_target_out["target_vgroup_name"] = region.target_vgroup_name
            deferred_target_out["target_weights"] = w_smooth.copy()
            deferred_target_out["final_cage_name"] = region.cage_name
            deferred_target_out["final_mesh_name"] = f"{region.cage_name}_Mesh"
        else:
            set_vgroup_weights(body_obj, region.target_vgroup_name, w_smooth, eps=1.0e-4)

        max_edge_dw = 0.0
        for ci in active_cand:
            wi = float(w_smooth[ci])
            for nb in body_neighbors[ci]:
                dw = abs(wi - float(w_smooth[nb]))
                if dw > max_edge_dw:
                    max_edge_dw = dw

        tgt_ids = np.flatnonzero(w_smooth > 0.0)
        min_skin_depth_mm = (
            float(depth_inside[tgt_ids].min() * world_scale * 1000.0) if len(tgt_ids) > 0 else 0.0
        )
        max_skin_outside_mm = max(0.0, -min_skin_depth_mm)
        min_sd_proxy = min(
            bvh_signed_dist(proxy_bvh_bind, Vector(v.co))[0] for v in final_mesh.vertices
        )
        skin_overhang_mask = w_raw >= 0.25
        if side_sign != 0.0:
            skin_overhang_mask &= ((body_side_projs - mid_side) * side_sign) > (-0.002 / world_scale)
        if not np.any(skin_overhang_mask):
            skin_overhang_mask = w_raw >= patch_thresh
        skin_front_max_fp = (
            float(body_fp[skin_overhang_mask].max())
            if np.any(skin_overhang_mask)
            else float(final_fp.max())
        )
        front_overhang_mm = float((float(final_fp.max()) - skin_front_max_fp) * world_scale * 1000.0)

        stats: dict[str, object] = {
            "name": region.cage_name,
            "target_vgroup": region.target_vgroup_name,
            "source_vgroups": list(region.source_vgroups),
            "anchor_bone": anchor_bone,
            "verts": len(final_mesh.vertices),
            "faces": f_c,
            "pin_verts": int(pin_weights.sum()),
            "target_vgroup_verts": int(len(tgt_ids)),
            "target_peak_weight": round(float(w_smooth.max()), 3) if len(tgt_ids) > 0 else 0.0,
            "max_1ring_edge_dw": round(float(max_edge_dw), 4),
            "min_skin_depth_inside_mm": round(min_skin_depth_mm, 2),
            "max_skin_outside_mm": round(max_skin_outside_mm, 3),
            "min_proxy_clearance_mm": round(min_sd_proxy * world_scale * 1000.0, 2),
            "front_overhang_mm": round(front_overhang_mm, 2),
            "rigid_shift_mm": round(rigid_shift_mm, 2),
            "back_adjust_mm": round(back_adjust_mm, 2),
            "proxy_recess_mode": proxy_mode,
            "wall_recess": proxy_mode in WALL_RECESS_MODES,
            "footprint_recess": proxy_mode == RECESS_MODE_FOOTPRINT,
            **surf_qa,
        }
        return cage_obj, stats
    except Exception:
        if not swapped:
            if cage_obj is not None:
                try:
                    bpy.data.objects.remove(cage_obj, do_unlink=True)
                except ReferenceError:
                    pass
            for tm in temp_meshes:
                _safe_remove_mesh(tm)
        raise
    finally:
        if bm_src is not None:
            bm_src.free()
        if bm_pre is not None:
            bm_pre.free()
        if bm_f is not None:
            bm_f.free()
        if need_frame_switch:
            scene.frame_set(orig_frame)
            context.view_layer.update()


def build_soft_region_from_vertices(
    context: bpy.types.Context,
    settings,
    vert_indices: Iterable[int],
    *,
    region_name: str = "Custom",
    auto_split_lr: bool = True,
    feather_rings: int = 4,
    young_kpa: float | None = None,
) -> dict[str, object]:
    """Create feathered vertex group(s) from arbitrary vertex indices and build soft cage(s).

    Works identically for human Edit-Mode selections and headless AI agent index/bounds lists,
    including on boneless sculpted meshes. Automatically splits symmetric L/R selections along
    the anatomical midline when `auto_split_lr=True`.
    """
    body_obj = settings.body_object
    if body_obj is None or body_obj.type != "MESH":
        raise ValueError("Assign a Body Object first.")
    if isinstance(feather_rings, bool) or not isinstance(feather_rings, (int, np.integer)):
        raise ValueError(f"feather_rings must be an integer in [0, 16], got {feather_rings!r}.")
    max_r = int(feather_rings)
    if max_r < 0 or max_r > 16:
        raise ValueError(f"feather_rings must be in [0, 16], got {max_r}.")
    ensure_object_mode(context, [body_obj])

    nv = len(body_obj.data.vertices)
    sel_set = {int(i) for i in vert_indices if 0 <= int(i) < nv}
    if len(sel_set) < 12:
        raise ValueError(
            f"Selection has too few vertices ({len(sel_set)} < 12). Select a larger soft region on '{body_obj.name}'."
        )

    # Smooth multi-ring cosine BFS feathering + 3-pass topology Laplacian smoothing around the
    # selected patch so pure manual selections transition organically without a perimeter cliff.
    vert_neighbors: list[list[int]] = [[] for _ in range(nv)]
    bm = bmesh.new()
    try:
        bm.from_mesh(body_obj.data)
        bm.verts.ensure_lookup_table()
        for e in bm.edges:
            u, v = e.verts[0].index, e.verts[1].index
            vert_neighbors[u].append(v)
            vert_neighbors[v].append(u)

        ring_dist = np.full(nv, -1, dtype=np.int32)
        frontier: list[int] = []
        for idx in sel_set:
            ring_dist[idx] = 0
            frontier.append(idx)
        for step in range(1, max_r + 1):
            nxt: list[int] = []
            for vi in frontier:
                for oi in vert_neighbors[vi]:
                    if ring_dist[oi] == -1:
                        ring_dist[oi] = step
                        nxt.append(oi)
            frontier = nxt
            if not frontier:
                break
    finally:
        bm.free()

    w_full = np.zeros(nv, dtype=np.float32)
    core_mask = ring_dist == 0
    w_full[core_mask] = 1.0
    if max_r > 0:
        observed_r = int(ring_dist.max(initial=0))
        for step in range(1, min(max_r, observed_r) + 1):
            decay = 0.5 * (1.0 + math.cos(math.pi * float(step) / float(max_r + 1)))
            w_full[ring_dist == step] = float(decay * 0.85)

        active_smooth_ids = [int(i) for i in np.flatnonzero(ring_dist >= 0).tolist()]
        core_rim_mask = np.zeros(nv, dtype=bool)
        for vi in sel_set:
            if any(ring_dist[nb] != 0 for nb in vert_neighbors[vi]):
                core_rim_mask[vi] = True
        core_interior_mask = core_mask & (~core_rim_mask)

        for _ in range(3):
            w_next = w_full.copy()
            for vi in active_smooth_ids:
                if core_interior_mask[vi]:
                    w_next[vi] = 1.0
                    continue
                nbs = vert_neighbors[vi]
                if not nbs:
                    continue
                nb_mean = float(np.mean([w_full[nb] for nb in nbs]))
                w_next[vi] = 0.5 * float(w_full[vi]) + 0.5 * nb_mean
            w_next[core_interior_mask] = 1.0
            w_next[core_rim_mask] = np.maximum(w_next[core_rim_mask], 0.75)
            w_next[ring_dist < 0] = 0.0
            w_full = w_next

    safe_tag = re.sub(r"[^A-Za-z0-9_]+", "_", str(region_name or "Custom")).strip("_") or "Custom"
    sk_coords, bm_b = eval_bind_mesh_with_shapekeys(context, body_obj)
    bm_b.free()
    world_scale, up_local = _world_scale_and_up_local(body_obj)
    lat_cand = Vector((1.0, 0.0, 0.0)) - up_local * up_local.x
    if lat_cand.length <= 1.0e-4:
        lat_cand = Vector((0.0, 1.0, 0.0)) - up_local * up_local.y
    lat_axis = lat_cand.normalized()
    lat_vals = sk_coords.astype(np.float64) @ np.array([lat_axis.x, lat_axis.y, lat_axis.z], dtype=np.float64)
    lat_median = float(np.median(lat_vals)) if len(lat_vals) > 0 else 0.0
    lat_mid = lat_median if abs(lat_median) > (0.05 / world_scale) else 0.0
    lat_rel = lat_vals - lat_mid
    sel_arr = np.array(sorted(sel_set), dtype=np.int64)
    has_l = int(np.sum(lat_rel[sel_arr] > (0.008 / world_scale))) >= 12
    has_r = int(np.sum(lat_rel[sel_arr] < -(0.008 / world_scale))) >= 12

    prev_region = str(settings.auto_cage_region)
    prev_vg_l = str(settings.auto_cage_vgroup_l)
    prev_vg_r = str(settings.auto_cage_vgroup_r)
    try:
        if auto_split_lr and has_l and has_r:
            vg_l = f"NeDO_Sel_{safe_tag}_L"
            vg_r = f"NeDO_Sel_{safe_tag}_R"
            wl = np.where(lat_rel >= (0.0005 / world_scale), w_full, 0.0).astype(np.float32)
            wr = np.where(lat_rel <= -(0.0005 / world_scale), w_full, 0.0).astype(np.float32)
            set_vgroup_weights(body_obj, vg_l, wl)
            set_vgroup_weights(body_obj, vg_r, wr)
            settings.auto_cage_region = "CUSTOM"
            settings.auto_cage_vgroup_l = vg_l
            settings.auto_cage_vgroup_r = vg_r
        else:
            vg_s = f"NeDO_Sel_{safe_tag}"
            set_vgroup_weights(body_obj, vg_s, w_full)
            settings.auto_cage_region = "CUSTOM"
            settings.auto_cage_vgroup_l = vg_s
            settings.auto_cage_vgroup_r = ""

        if young_kpa is not None and hasattr(settings, "auto_cage_young_kpa"):
            settings.auto_cage_young_kpa = _clamp_kpa(float(young_kpa))

        res = auto_build_soft_cages(context, settings)
        res["selection_verts"] = len(sel_set)
        res["split_lr"] = bool(auto_split_lr and has_l and has_r)
        return res
    finally:
        settings.auto_cage_region = prev_region
        settings.auto_cage_vgroup_l = prev_vg_l
        settings.auto_cage_vgroup_r = prev_vg_r


class _CageBuildTransaction:
    """All-or-nothing transaction across single-region and multi-region (AUTO_ALL) soft-cage builds.

    Stages every newly built cage object, mesh, proxy replacement, target vertex-group weight array,
    and soft_items slot registration; commits ONLY after every cage in the build request passes
    watertight, blunt-rim, and pinned-clearance QA, and rolls back cleanly with zero leaked objects,
    meshes, or vertex-group mutations on any exception.
    """

    def __init__(self, context: bpy.types.Context, settings, body_obj: bpy.types.Object) -> None:
        self.context = context
        self.settings = settings
        self.body_obj = body_obj
        self._orig_recess_vgroup = str(getattr(settings, "recess_vgroup", "") or "")
        self._orig_proxy = getattr(settings, "proxy_collider", None)
        self._orig_proxy_name = self._orig_proxy.name if self._orig_proxy is not None else ""
        self._orig_proxy_mesh_name = (
            self._orig_proxy.data.name
            if (self._orig_proxy is not None and self._orig_proxy.data is not None)
            else ""
        )
        self._backup_proxy: bpy.types.Object | None = None
        self._created_proxies: list[bpy.types.Object] = []
        self._vgroup_snapshots: dict[str, np.ndarray | None] = {}
        self._staged_entries: list[dict[str, object]] = []
        self._committed = False

    def snapshot_vgroup(self, vg_name: str) -> None:
        if not vg_name or vg_name in self._vgroup_snapshots:
            return
        if vg_name in self.body_obj.vertex_groups:
            self._vgroup_snapshots[vg_name] = get_vgroup_weights(self.body_obj, vg_name).copy()
        else:
            self._vgroup_snapshots[vg_name] = None

    def staged_cage_names(self) -> set[str]:
        return {str(e["final_cage_name"]) for e in self._staged_entries}

    def prepare_proxy_rebuild(self) -> None:
        """Preserve any pre-existing proxy collider under a temporary backup name before rebuilding."""
        cur = getattr(self.settings, "proxy_collider", None)
        if cur is None:
            return
        if cur in self._created_proxies:
            # Intermediate proxy created earlier in this same transaction (e.g. AUTO_ALL bust -> glutes)
            return
        if self._backup_proxy is None and cur == self._orig_proxy:
            self._backup_proxy = cur
            try:
                cur.name = f"__nedo_tx_bak_{self._orig_proxy_name}"[:60]
                if cur.data is not None:
                    cur.data.name = f"__nedo_tx_bakm_{self._orig_proxy_mesh_name}"[:60]
            except ReferenceError:
                self._backup_proxy = None

    def register_new_proxy(self, proxy_obj: bpy.types.Object) -> None:
        # Remove any intermediate proxy built earlier in THIS same transaction (keep _backup_proxy intact)
        for prev in list(self._created_proxies):
            if prev != proxy_obj:
                try:
                    pm = prev.data
                    bpy.data.objects.remove(prev, do_unlink=True)
                    _safe_remove_mesh(pm)
                except ReferenceError:
                    pass
                self._created_proxies.remove(prev)
        if proxy_obj not in self._created_proxies:
            self._created_proxies.append(proxy_obj)
        try:
            proxy_obj.color = (0.20, 0.72, 0.92, 0.45)
        except (AttributeError, ReferenceError):
            pass

    def stage_cage(
        self,
        cage_obj: bpy.types.Object,
        *,
        final_cage_name: str,
        final_mesh_name: str,
        target_vgroup_name: str,
        target_weights: np.ndarray,
        cage_preset: str,
        auto_kpa: float | None,
        stats: dict[str, object],
    ) -> None:
        self.snapshot_vgroup(target_vgroup_name)
        # If an earlier step in this same transaction already staged the same final_cage_name, clean it up
        for i in range(len(self._staged_entries) - 1, -1, -1):
            if str(self._staged_entries[i]["final_cage_name"]) == final_cage_name:
                old_stage = self._staged_entries.pop(i)["cage_obj"]
                try:
                    od = old_stage.data  # type: ignore[union-attr]
                    bpy.data.objects.remove(old_stage, do_unlink=True)  # type: ignore[arg-type]
                    _safe_remove_mesh(od)
                except ReferenceError:
                    pass
        self._staged_entries.append(
            {
                "cage_obj": cage_obj,
                "final_cage_name": final_cage_name,
                "final_mesh_name": final_mesh_name,
                "target_vgroup_name": target_vgroup_name,
                "target_weights": target_weights,
                "cage_preset": cage_preset,
                "auto_kpa": auto_kpa,
                "stats": stats,
            }
        )

    def commit(self) -> None:
        if self._committed:
            return
        settings = self.settings
        body_obj = self.body_obj

        first_slot_idx: int | None = None
        bust_slot_idx: int | None = None
        for entry in self._staged_entries:
            cage_obj: bpy.types.Object = entry["cage_obj"]  # type: ignore[assignment]
            final_cage_name = str(entry["final_cage_name"])
            final_mesh_name = str(entry["final_mesh_name"])
            target_vg = str(entry["target_vgroup_name"])
            target_w: np.ndarray = entry["target_weights"]  # type: ignore[assignment]
            cage_preset = str(entry["cage_preset"])
            auto_kpa = entry["auto_kpa"]

            existing = bpy.data.objects.get(final_cage_name)
            if existing is not None and existing != cage_obj:
                od = existing.data
                bpy.data.objects.remove(existing, do_unlink=True)
                _safe_remove_mesh(od)
            cage_obj.name = final_cage_name
            if cage_obj.data is not None:
                cage_obj.data.name = final_mesh_name

            set_vgroup_weights(body_obj, target_vg, target_w, eps=1.0e-4)

            slot = None
            slot_idx = -1
            for idx, existing_slot in enumerate(settings.soft_items):
                if (
                    existing_slot.cage_obj == cage_obj
                    or (
                        existing_slot.target_body_obj == body_obj
                        and existing_slot.target_vgroup == target_vg
                    )
                ):
                    slot = existing_slot
                    slot_idx = idx
                    break
            if slot is None:
                slot = settings.soft_items.add()
                slot_idx = len(settings.soft_items) - 1

            if first_slot_idx is None:
                first_slot_idx = slot_idx
            if bust_slot_idx is None and (
                re.search(r"(?:^|[_\-\s])bust(?:$|[_\-\s])", final_cage_name, re.I)
                or re.search(r"(?:^|[_\-\s])bust(?:$|[_\-\s])", target_vg, re.I)
            ):
                bust_slot_idx = slot_idx

            slot.cage_obj = cage_obj
            slot.target_body_obj = body_obj
            slot.target_vgroup = target_vg
            slot.pin_vgroup = "Pin"
            slot.preset = cage_preset
            if cage_preset == "CUSTOM" and auto_kpa is not None:
                kpa_val = _clamp_kpa(float(auto_kpa))
                if hasattr(slot, "young_modulus_kpa"):
                    slot.young_modulus_kpa = kpa_val
                slot.young_modulus = kpa_val * 1000.0

        focus_idx = bust_slot_idx if bust_slot_idx is not None else first_slot_idx
        if focus_idx is not None:
            settings.soft_active_index = focus_idx

        undercuts = [str(entry["target_vgroup_name"]) for entry in self._staged_entries
                     if entry["cage_obj"].get("nedo_undercut")]
        if undercuts:
            repair_undercut_normals(body_obj, undercuts)

        # Remove replaced backup proxy ONLY after all cages & slots committed cleanly
        if self._backup_proxy is not None and self._created_proxies:
            try:
                old_pm = self._backup_proxy.data
                bpy.data.objects.remove(self._backup_proxy, do_unlink=True)
                _safe_remove_mesh(old_pm)
            except ReferenceError:
                pass
            self._backup_proxy = None

        self._committed = True

    def rollback(self) -> None:
        if self._committed:
            return
        settings = self.settings
        body_obj = self.body_obj

        # 1. Remove every staged cage object & its mesh created during this failed transaction
        for entry in self._staged_entries:
            cage_obj = entry["cage_obj"]
            try:
                od = cage_obj.data  # type: ignore[union-attr]
                bpy.data.objects.remove(cage_obj, do_unlink=True)  # type: ignore[arg-type]
                _safe_remove_mesh(od)
            except ReferenceError:
                pass
        self._staged_entries.clear()

        # 2. Remove any newly created proxy and restore original proxy identity & pointer
        for new_p in list(self._created_proxies):
            try:
                pm = new_p.data
                bpy.data.objects.remove(new_p, do_unlink=True)
                _safe_remove_mesh(pm)
            except ReferenceError:
                pass
        self._created_proxies.clear()

        if self._backup_proxy is not None:
            try:
                if self._orig_proxy_name:
                    self._backup_proxy.name = self._orig_proxy_name
                if self._backup_proxy.data is not None and self._orig_proxy_mesh_name:
                    self._backup_proxy.data.name = self._orig_proxy_mesh_name
                settings.proxy_collider = self._backup_proxy
            except ReferenceError:
                pass
            self._backup_proxy = None
        else:
            try:
                settings.proxy_collider = self._orig_proxy
            except ReferenceError:
                pass

        # 3. Restore all touched vertex groups on body_obj
        for vg_name, orig_weights in self._vgroup_snapshots.items():
            if orig_weights is None:
                vg = body_obj.vertex_groups.get(vg_name)
                if vg is not None:
                    body_obj.vertex_groups.remove(vg)
            else:
                set_vgroup_weights(body_obj, vg_name, orig_weights, eps=1.0e-5)

        settings.recess_vgroup = self._orig_recess_vgroup


def auto_build_soft_cages(
    context: bpy.types.Context,
    settings,
    *,
    _tx: _CageBuildTransaction | None = None,
) -> dict[str, object]:
    """One-click orchestrator: detect regions -> build fold-free proxy -> build cages & wire UI."""
    body_obj = settings.body_object
    if body_obj is None or body_obj.type != "MESH":
        raise ValueError("Assign a Body Object first.")
    ensure_object_mode(context, [body_obj, getattr(settings, "proxy_collider", None)])

    # One-click AUTO_ALL: build Bust (with boneless fallback) + Glutes if present, atomically!
    if str(settings.auto_cage_region).upper() == "AUTO_ALL":
        prev_region = str(settings.auto_cage_region)
        prev_rebuild = bool(settings.auto_cage_rebuild_proxy)
        outer_tx = _tx if _tx is not None else _CageBuildTransaction(context, settings, body_obj)
        owns_outer_tx = _tx is None
        combined_cages: list[dict[str, object]] = []
        built_regions: list[str] = []
        last_proxy = ""
        last_anchor = ""
        bust_err: ValueError | None = None
        try:
            try:
                settings.auto_cage_region = "BUST_AUTO"
                bust_res = auto_build_soft_cages(context, settings, _tx=outer_tx)
                combined_cages.extend(bust_res.get("cages", []))  # type: ignore[arg-type]
                built_regions.append("BUST_AUTO")
                last_proxy = str(bust_res.get("proxy") or bust_res.get("proxy_name") or "")
                last_anchor = str(bust_res.get("anchor_bone", ""))
            except ValueError as exc:
                bust_err = exc

            # Check if glute vertex groups exist; if so, add them cumulatively inside the SAME transaction!
            try:
                glute_specs = detect_anatomical_vgroups(
                    body_obj, "GLUTES_AUTO", allow_geometric_fallback=False
                )
            except ValueError:
                glute_specs = []
            if glute_specs:
                settings.auto_cage_region = "GLUTES_AUTO"
                settings.auto_cage_rebuild_proxy = False if built_regions else prev_rebuild
                glute_res = auto_build_soft_cages(context, settings, _tx=outer_tx)
                combined_cages.extend(glute_res.get("cages", []))  # type: ignore[arg-type]
                built_regions.append("GLUTES_AUTO")
                last_proxy = str(
                    glute_res.get("proxy") or glute_res.get("proxy_name") or last_proxy
                )
                if not last_anchor:
                    last_anchor = str(glute_res.get("anchor_bone", ""))
            elif bust_err is not None:
                raise bust_err

            if owns_outer_tx:
                outer_tx.commit()
                context.view_layer.update()
        except BaseException:
            if owns_outer_tx:
                outer_tx.rollback()
                context.view_layer.update()
            raise
        finally:
            settings.auto_cage_region = prev_region
            settings.auto_cage_rebuild_proxy = prev_rebuild
        return {
            "body": body_obj.name,
            "proxy": last_proxy,
            "proxy_name": last_proxy,
            "anchor_bone": last_anchor,
            "regions_built": built_regions,
            "cages": combined_cages,
        }

    scene = context.scene
    orig_frame = scene.frame_current
    rest_frame = int(settings.frame_start)
    need_frame_switch = orig_frame != rest_frame
    if need_frame_switch:
        scene.frame_set(rest_frame)
        context.view_layer.update()

    tx = _tx if _tx is not None else _CageBuildTransaction(context, settings, body_obj)
    owns_tx = _tx is None

    try:
        sk_coords, bm_bind = eval_bind_mesh_with_shapekeys(context, body_obj)
        try:
            region_preset = str(settings.auto_cage_region)
            preset_u = region_preset.upper().strip()
            regions = detect_anatomical_vgroups(
                body_obj,
                region_preset,
                custom_vg_l=str(settings.auto_cage_vgroup_l or ""),
                custom_vg_r=str(settings.auto_cage_vgroup_r or ""),
                bind_coords=sk_coords,
                allow_geometric_fallback=(preset_u in {"BUST_AUTO", "ABDOMEN_AUTO"}),
            )

            combined_seed = np.zeros(len(sk_coords), dtype=np.float32)
            all_source_vgs: list[str] = []
            for reg in regions:
                combined_seed = np.maximum(combined_seed, reg.seed_weights)
                all_source_vgs.extend(reg.source_vgroups)

            shared_outward = _infer_region_outward_dir(
                bm_bind, combined_seed, region_preset, body_obj=body_obj
            )
            lower_allowance = 0.0
            if preset_u == "BUST_AUTO":
                scale, up = _world_scale_and_up_local(body_obj)
                bm_bind.normal_update()
                lower_allowance = _lower_overhang_allowance(
                    sk_coords.astype(np.float64) * scale,
                    np.asarray([v.normal[:] for v in bm_bind.verts]),
                    combined_seed, np.asarray(shared_outward), np.asarray(up),
                    float(settings.auto_cage_voxel_size),
                )
            use_per_region_geometry = preset_u not in {"BUST_AUTO", "GLUTES_AUTO"}
            per_region_outward: list[Vector] = []
            for reg in regions:
                if use_per_region_geometry:
                    per_region_outward.append(
                        _infer_region_outward_dir(
                            bm_bind, reg.seed_weights, region_preset, body_obj=body_obj
                        )
                    )
                else:
                    per_region_outward.append(shared_outward)
        finally:
            bm_bind.free()

        rig_obj = _find_body_armature(body_obj)
        per_region_anchors: list[str] = []
        per_region_strip_vgs: list[list[str]] = []
        if use_per_region_geometry:
            for reg in regions:
                reg_anchor = detect_anchor_bone(
                    body_obj, region_preset, reg.seed_weights, reg.source_vgroups
                )
                per_region_anchors.append(reg_anchor)
                # Never strip structural limb/spine deform bones from the rigid proxy collider!
                per_region_strip_vgs.append(
                    [
                        vgn
                        for vgn in reg.source_vgroups
                        if vgn != reg_anchor and _is_secondary_soft_vg(vgn)
                    ]
                )
            anchor_bone = per_region_anchors[0] if per_region_anchors else ""
            outward_dir = per_region_outward[0] if per_region_outward else shared_outward
        else:
            anchor_bone = detect_anchor_bone(body_obj, region_preset, combined_seed, all_source_vgs)
            outward_dir = shared_outward
            per_region_anchors = [anchor_bone for _ in regions]
            per_region_strip_vgs = [list(all_source_vgs) for _ in regions]

        # Cumulative multi-region proxy recess: preserve previously recessed active regions
        # (e.g. Bust -Y + Glutes +Y + Abdomen + Thighs L/R) so adding new regions never un-recesses old ones!
        region_key = str(region_preset or "BUST_AUTO").upper()
        if region_key == "CUSTOM":
            custom_tag = re.sub(
                r"[^A-Za-z0-9_]+",
                "_",
                str(settings.auto_cage_vgroup_l or settings.auto_cage_vgroup_r or "Custom"),
            ).strip("_") or "Custom"
            region_key = f"CUSTOM_{custom_tag}"

        # Cap recess depth conservatively on slender limbs/abdomen so default deep bust settings
        # never collapse an upper-arm or thigh proxy shaft.
        eff_recess_depth = float(settings.recess_depth)
        if preset_u == "ARMS_AUTO":
            eff_recess_depth = min(eff_recess_depth, 0.015)
        elif preset_u == "THIGHS_AUTO":
            eff_recess_depth = min(eff_recess_depth, 0.022)
        elif preset_u == "ABDOMEN_AUTO":
            eff_recess_depth = min(eff_recess_depth, 0.020)

        new_pass_entries: list[dict[str, object]] = []
        new_pass_keys: set[str] = set()
        if use_per_region_geometry and len(regions) > 1:
            for reg, r_out, r_anc, r_strip in zip(
                regions, per_region_outward, per_region_anchors, per_region_strip_vgs
            ):
                side_tag = re.sub(r"[^A-Za-z0-9_]+", "_", reg.label).strip("_") or reg.side
                if preset_u == "CUSTOM":
                    p_key = f"CUSTOM_{side_tag}".upper()
                else:
                    p_key = f"{region_key}_{side_tag}".upper()
                raw_p_vg = f"NeDO_Recess_{p_key}"[:60]
                tx.snapshot_vgroup(raw_p_vg)
                vg_obj = set_vgroup_weights(body_obj, raw_p_vg, np.clip(reg.seed_weights, 0.0, 1.0))
                p_vg = str(vg_obj.name)
                new_pass_keys.add(p_key)
                new_pass_entries.append(
                    {
                        "region_key": p_key,
                        "recess_vgroup": p_vg,
                        "recess_depth": eff_recess_depth,
                        "outward_dir": r_out,
                        "strip_bone_vgroups": list(r_strip),
                        "anchor_bone": r_anc,
                    }
                )
        else:
            raw_region_vg = f"NeDO_Proxy_Recess_{region_key}"[:60]
            tx.snapshot_vgroup(raw_region_vg)
            vg_obj = set_vgroup_weights(body_obj, raw_region_vg, np.clip(combined_seed, 0.0, 1.0))
            region_recess_vg = str(vg_obj.name)
            new_pass_keys.add(region_key)
            combined_strip: list[str] = []
            for sv in per_region_strip_vgs:
                for n in sv:
                    if n not in combined_strip:
                        combined_strip.append(n)
            new_pass_entries.append(
                {
                    "region_key": region_key,
                    "recess_vgroup": region_recess_vg,
                    "recess_depth": eff_recess_depth,
                    "lower_allowance_m": lower_allowance,
                    "outward_dir": outward_dir,
                    "strip_bone_vgroups": combined_strip,
                    "anchor_bone": anchor_bone,
                }
            )

        # Load prior recessed regions on the existing proxy for this body (only active ones)
        prior_regions: dict[str, dict[str, object]] = {}
        existing_proxy = settings.proxy_collider
        if (
            existing_proxy is not None
            and existing_proxy.type == "MESH"
            and existing_proxy.name == f"{body_obj.name}_NeDO_Proxy"
        ):
            raw_rjson = existing_proxy.get("nedo_recess_regions_json")
            if isinstance(raw_rjson, str) and raw_rjson.strip():
                try:
                    parsed = json.loads(raw_rjson)
                except Exception:
                    parsed = None
                if isinstance(parsed, dict):
                    active_cage_names = {
                        it.cage_obj.name
                        for it in settings.soft_items
                        if it.cage_obj is not None and it.target_body_obj == body_obj
                    } | tx.staged_cage_names()
                    for rk, rmeta in parsed.items():
                        if not isinstance(rmeta, dict):
                            continue
                        pvg = str(rmeta.get("recess_vgroup", "") or "")
                        if not pvg or pvg not in body_obj.vertex_groups:
                            continue
                        # Keep prior region if it still has active cages (or if reusing proxy)
                        rk_u = str(rk).upper()
                        still_active = (
                            not settings.auto_cage_rebuild_proxy
                            or (rk_u == "BUST_AUTO" and any("bust" in n.lower() for n in active_cage_names))
                            or (rk_u == "GLUTES_AUTO" and any("glute" in n.lower() for n in active_cage_names))
                            or (rk_u.startswith("ABDOMEN_AUTO") and any("abdomen" in n.lower() for n in active_cage_names))
                            or (rk_u.startswith("THIGHS_AUTO") and any("thigh" in n.lower() for n in active_cage_names))
                            or (rk_u.startswith("ARMS_AUTO") and any("arm" in n.lower() for n in active_cage_names))
                            or (
                                rk_u.startswith("CUSTOM_")
                                and any(
                                    tok in n.lower()
                                    for n in active_cage_names
                                    for tok in (rk_u[7:].lower(), rk_u.rsplit("_", 1)[-1].lower())
                                    if len(tok) >= 3
                                )
                            )
                        )
                        if still_active:
                            prior_regions[str(rk)] = rmeta

        # Build merged recess_passes list + legacy union NeDO_Proxy_Recess vertex group
        recess_passes: list[dict[str, object]] = []
        combined_recess = np.clip(combined_seed, 0.0, 1.0).copy()
        for rk, rmeta in prior_regions.items():
            if rk in new_pass_keys:
                continue
            pvg = str(rmeta.get("recess_vgroup", ""))
            combined_recess = np.maximum(combined_recess, get_vgroup_weights(body_obj, pvg))
            recess_passes.append(
                {
                    "region_key": rk,
                    "recess_vgroup": pvg,
                    "recess_depth": float(rmeta.get("recess_depth", settings.recess_depth)),
                    "lower_allowance_m": float(rmeta.get("lower_allowance_m", 0.0)),
                    "outward_dir": rmeta.get("outward_dir"),
                    "strip_bone_vgroups": list(rmeta.get("strip_bone_vgroups") or []),
                    "anchor_bone": str(rmeta.get("anchor_bone", "") or ""),
                }
            )
        recess_passes.extend(new_pass_entries)

        recess_vg_name = "NeDO_Proxy_Recess"
        tx.snapshot_vgroup(recess_vg_name)
        set_vgroup_weights(body_obj, recess_vg_name, np.clip(combined_recess, 0.0, 1.0))
        settings.recess_vgroup = recess_vg_name

        # Build or rebuild fold-free proxy collider if requested, missing, or current region
        # is not yet recessed on the existing proxy (prevents floating 0-vert multi-region cages!).
        need_proxy_rebuild = bool(
            settings.auto_cage_rebuild_proxy
            or settings.proxy_collider is None
            or not new_pass_keys.issubset(set(prior_regions.keys()))
        )
        if need_proxy_rebuild:
            tx.prepare_proxy_rebuild()
            proxy_obj = create_watertight_proxy(
                context,
                body_obj,
                voxel_size=float(settings.proxy_voxel_size),
                recess_vgroup=recess_vg_name,
                recess_depth=float(settings.recess_depth),
                rest_frame=rest_frame,
                recess_mode=str(settings.recess_mode),
                outward_dir=outward_dir,
                strip_bone_vgroups=new_pass_entries[0]["strip_bone_vgroups"],  # type: ignore[arg-type]
                anchor_bone=anchor_bone,
                prefer_armature_bind=(rig_obj is not None),
                recess_passes=recess_passes,
                collider_scope=str(getattr(settings, "proxy_collider_scope", "FULL_BODY") or "FULL_BODY"),
                collider_vgroup=str(getattr(settings, "proxy_collider_vgroup", "") or ""),
                collider_z_min=float(getattr(settings, "proxy_z_min", 0.0)),
                collider_z_max=float(getattr(settings, "proxy_z_max", 1.0)),
                surface_offset_m=float(getattr(settings, "proxy_surface_offset_mm", 0.0)) / 1000.0,
            )
            tx.register_new_proxy(proxy_obj)
            settings.proxy_collider = proxy_obj
        else:
            proxy_obj = settings.proxy_collider

        proxy_bvh_bind = _build_proxy_bind_bvh(context, proxy_obj)

        min_proxy_clearance = max(
            0.0045,
            float(settings.body_contact_radius) + float(settings.cloth_contact_radius) + 0.0010,
        )
        cage_vox = float(settings.auto_cage_voxel_size)
        cage_preset = str(settings.auto_cage_preset)
        auto_kpa = getattr(settings, "auto_cage_young_kpa", None)

        world_scale_auto, up_local_auto = _world_scale_and_up_local(body_obj)
        sym_plane = _detect_symmetric_lr_pair(
            sk_coords,
            regions,
            world_scale_auto,
            up_local_auto,
            shared_outward,
            per_region_outward,
        )
        first_built_cage: bpy.types.Object | None = None
        built_reports: list[dict[str, object]] = []
        for reg_idx, (reg, reg_out, reg_anchor) in enumerate(
            zip(regions, per_region_outward, per_region_anchors)
        ):
            deferred_meta: dict[str, object] = {}
            use_mirror = bool(reg_idx == 1 and sym_plane is not None and first_built_cage is not None)
            try:
                if use_mirror:
                    try:
                        cage_obj, stats = build_soft_cage_from_weights(
                            context,
                            body_obj,
                            proxy_obj,
                            proxy_bvh_bind,
                            reg,
                            outward_dir=reg_out,
                            rig_obj=rig_obj,
                            anchor_bone=reg_anchor,
                            voxel_size=cage_vox,
                            min_proxy_clearance_m=min_proxy_clearance,
                            rest_frame=rest_frame,
                            defer_commit=True,
                            deferred_target_out=deferred_meta,
                            mirror_source_cage=first_built_cage,
                            mirror_plane_axis=sym_plane[0],
                            mirror_plane_mid=sym_plane[1],
                        )
                        stats["mirrored_from"] = str(regions[0].cage_name)
                    except RuntimeError:
                        # Mirror-pair QA failed (e.g. asymmetric proxy pocket on R); fall back cleanly.
                        deferred_meta.clear()
                        cage_obj, stats = build_soft_cage_from_weights(
                            context,
                            body_obj,
                            proxy_obj,
                            proxy_bvh_bind,
                            reg,
                            outward_dir=reg_out,
                            rig_obj=rig_obj,
                            anchor_bone=reg_anchor,
                            voxel_size=cage_vox,
                            min_proxy_clearance_m=min_proxy_clearance,
                            rest_frame=rest_frame,
                            defer_commit=True,
                            deferred_target_out=deferred_meta,
                        )
                else:
                    cage_obj, stats = build_soft_cage_from_weights(
                        context,
                        body_obj,
                        proxy_obj,
                        proxy_bvh_bind,
                        reg,
                        outward_dir=reg_out,
                        rig_obj=rig_obj,
                        anchor_bone=reg_anchor,
                        voxel_size=cage_vox,
                        min_proxy_clearance_m=min_proxy_clearance,
                        rest_frame=rest_frame,
                        defer_commit=True,
                        deferred_target_out=deferred_meta,
                    )
            except RuntimeError as exc:
                # Legacy saved .blend files with fine voxel_size (< 10 mm) can produce pinched
                # curved rear skirts on glutes/thighs; retry cleanly from scratch at 10.0 mm.
                if "blunt-rim QA" not in str(exc) or cage_vox >= 0.0098:
                    raise
                deferred_meta.clear()
                cage_obj, stats = build_soft_cage_from_weights(
                    context,
                    body_obj,
                    proxy_obj,
                    proxy_bvh_bind,
                    reg,
                    outward_dir=reg_out,
                    rig_obj=rig_obj,
                    anchor_bone=reg_anchor,
                    voxel_size=0.010,
                    min_proxy_clearance_m=min_proxy_clearance,
                    rest_frame=rest_frame,
                    defer_commit=True,
                    deferred_target_out=deferred_meta,
                )
                stats["voxel_fallback_m"] = 0.010
            if lower_allowance > 0.0:
                cage_obj["nedo_undercut"] = True
            if reg_idx == 0:
                first_built_cage = cage_obj
            tx.stage_cage(
                cage_obj,
                final_cage_name=str(deferred_meta.get("final_cage_name", reg.cage_name)),
                final_mesh_name=str(deferred_meta.get("final_mesh_name", f"{reg.cage_name}_Mesh")),
                target_vgroup_name=str(deferred_meta.get("target_vgroup_name", reg.target_vgroup_name)),
                target_weights=deferred_meta["target_weights"],  # type: ignore[arg-type]
                cage_preset=cage_preset,
                auto_kpa=float(auto_kpa) if auto_kpa is not None else None,
                stats=stats,
            )
            built_reports.append(stats)

        if owns_tx:
            tx.commit()
            context.view_layer.update()
        return {
            "proxy": proxy_obj.name,
            "proxy_name": proxy_obj.name,
            "anchor_bone": anchor_bone,
            "anchor_bones": {
                reg.cage_name: reg_anchor for reg, reg_anchor in zip(regions, per_region_anchors)
            },
            "outward_dir": [
                round(float(outward_dir.x), 3),
                round(float(outward_dir.y), 3),
                round(float(outward_dir.z), 3),
            ],
            "cages": built_reports,
        }
    except BaseException:
        if owns_tx:
            tx.rollback()
            context.view_layer.update()
        raise
    finally:
        if need_frame_switch:
            scene.frame_set(orig_frame)
            context.view_layer.update()


def _shape_key_id(kb) -> object:
    if hasattr(kb, "as_pointer"):
        return kb.as_pointer()
    name = getattr(kb, "name", None)
    if name is not None:
        return name
    return id(kb)


def _apply_local_vertex_deltas(cloth_obj: bpy.types.Object, deltas: dict[int, Vector]) -> None:
    """Apply local-space vertex offsets to mesh data, Basis, and relative/absolute shape keys."""
    if not deltas:
        return
    mesh = cloth_obj.data
    sk = getattr(mesh, "shape_keys", None)
    target_kb_datas = []
    if sk is not None and len(sk.key_blocks) > 0:
        basis = sk.key_blocks[0]
        if not getattr(sk, "use_relative", True):
            # Absolute shape keys interpolate directly between key_blocks along eval_time:
            # shift every key_block so the rest push survives regardless of eval_time.
            target_kb_datas = [kb.data for kb in sk.key_blocks]
        else:
            target_kb_datas.append(basis.data)
            # Shift every relative shape key anchored to Basis (directly or transitively)
            # so relative deltas `(kb.co - kb.relative_key.co)` stay invariant at all weights.
            shifted_ids = {_shape_key_id(basis)}
            changed = True
            while changed:
                changed = False
                for kb in sk.key_blocks[1:]:
                    kbid = _shape_key_id(kb)
                    if kbid in shifted_ids:
                        continue
                    rel = getattr(kb, "relative_key", None)
                    if rel is not None and (rel == basis or _shape_key_id(rel) in shifted_ids):
                        shifted_ids.add(kbid)
                        target_kb_datas.append(kb.data)
                        changed = True
    for vi, dv in deltas.items():
        mesh.vertices[vi].co += dv
        for kb_data in target_kb_datas:
            if vi < len(kb_data):
                kb_data[vi].co += dv
    mesh.update()


def _outward_prop_to_world(obj: bpy.types.Object | None, prop_name: str) -> Vector | None:
    if obj is None or obj.type != "MESH":
        return None
    out_prop = obj.get(prop_name)
    if out_prop is None or len(out_prop) != 3:
        return None
    local_out = Vector((float(out_prop[0]), float(out_prop[1]), float(out_prop[2])))
    if local_out.length <= 1.0e-8:
        return None
    world_out = obj.matrix_world.to_3x3() @ local_out
    horiz_out = Vector((world_out.x, world_out.y, 0.0))
    if horiz_out.length > 1.0e-6:
        return horiz_out.normalized()
    if world_out.length > 1.0e-8:
        return world_out.normalized()
    return None


def _resolve_bust_outward_world(
    settings,
    collider_obj: bpy.types.Object | None = None,
) -> Vector:
    """Derive world-space bust outward direction from per-cage metadata, then proxy, else -Y."""
    for prop in ("nedo_outward_dir", "nedo_recess_outward_dir"):
        resolved = _outward_prop_to_world(collider_obj, prop)
        if resolved is not None:
            return resolved
    proxy_obj = getattr(settings, "proxy_collider", None)
    resolved_proxy = _outward_prop_to_world(proxy_obj, "nedo_recess_outward_dir")
    if resolved_proxy is not None:
        return resolved_proxy
    return Vector((0.0, -1.0, 0.0))


def _adjust_bust_push_dir(
    pdir: Vector,
    bust_fwd_world: Vector,
    *,
    is_inside: bool = False,
) -> Vector:
    """Redirect steep vertical or backward-into-ribcage bust pushes outward along `bust_fwd_world`."""
    fwd_xy = Vector((bust_fwd_world.x, bust_fwd_world.y, 0.0))
    if fwd_xy.length > 1.0e-6:
        fwd_xy.normalize()
    else:
        fwd_xy = (
            bust_fwd_world.normalized()
            if bust_fwd_world.length > 1.0e-8
            else Vector((0.0, -1.0, 0.0))
        )

    p_horiz = Vector((pdir.x, pdir.y, 0.0))
    fwd_comp = float(p_horiz.dot(fwd_xy))
    if is_inside and fwd_comp < 0.25:
        side_vec = p_horiz - fwd_xy * fwd_comp
        adj = Vector((side_vec.x + fwd_xy.x * 0.85, side_vec.y + fwd_xy.y * 0.85, pdir.z * 0.25))
        return adj.normalized() if adj.length > 1.0e-8 else fwd_xy

    if pdir.z <= 0.45:
        return pdir
    side_vec = p_horiz - fwd_xy * fwd_comp
    new_horiz = side_vec + fwd_xy * max(fwd_comp, 0.65)
    adj = Vector((new_horiz.x, new_horiz.y, pdir.z * 0.25))
    return adj.normalized() if adj.length > 1.0e-8 else pdir


def _build_cloth_lbs_context(
    cloth_obj: bpy.types.Object,
) -> tuple[Matrix, Matrix, Matrix, Matrix, dict[int, Matrix]]:
    """Precompute linear-blend-skinning matrices for active ARMATURE modifier on `cloth_obj`."""
    cloth_world_rot = cloth_obj.matrix_world.to_3x3()
    try:
        inv_rot = cloth_obj.matrix_world.inverted().to_3x3()
    except ValueError:
        inv_rot = Matrix.Identity(3)

    identity3 = Matrix.Identity(3)
    arm_obj = None
    for mod in cloth_obj.modifiers:
        if (
            mod.type == "ARMATURE"
            and mod.object is not None
            and mod.object.type == "ARMATURE"
            and (mod.show_viewport or mod.show_render)
            and getattr(mod, "use_vertex_groups", True)
        ):
            arm_obj = mod.object
            break

    if arm_obj is None or arm_obj.pose is None or arm_obj.data is None:
        return inv_rot, cloth_world_rot, identity3, identity3, {}

    try:
        cloth_to_arm_rot = (arm_obj.matrix_world.inverted() @ cloth_obj.matrix_world).to_3x3()
        cloth_to_arm_rot_inv = cloth_to_arm_rot.inverted()
    except ValueError:
        return inv_rot, cloth_world_rot, identity3, identity3, {}

    bone_deform_mats: dict[int, Matrix] = {}
    pose_bones = arm_obj.pose.bones
    rest_bones = arm_obj.data.bones
    for vg in cloth_obj.vertex_groups:
        pb = pose_bones.get(vg.name)
        rb = rest_bones.get(vg.name)
        if pb is None or rb is None:
            continue
        if not getattr(rb, "use_deform", True):
            continue
        try:
            bone_deform_mats[vg.index] = (pb.matrix @ rb.matrix_local.inverted()).to_3x3()
        except ValueError:
            continue

    return inv_rot, cloth_world_rot, cloth_to_arm_rot, cloth_to_arm_rot_inv, bone_deform_mats


def enforce_cloth_rest_clearance(
    context: bpy.types.Context,
    settings,
    cloth_objects: list[bpy.types.Object],
    *,
    min_gap_m: float = 0.0025,
    max_iters: int = 6,
) -> dict[str, dict[str, object]]:
    """Push cloth garments outward at rest frame so vertices, centroids & edges clear all colliders."""
    if not cloth_objects:
        raise ValueError("No cloth objects provided for rest-pose clearance.")

    collider_specs: list[tuple[str, bpy.types.Object, float]] = []
    if settings.proxy_collider is not None and settings.proxy_collider.type == "MESH":
        collider_specs.append(("proxy", settings.proxy_collider, float(min_gap_m)))
    for s_item in settings.soft_items:
        if s_item.cage_obj is not None and s_item.cage_obj.type == "MESH":
            collider_specs.append((s_item.cage_obj.name, s_item.cage_obj, float(min_gap_m)))

    if not collider_specs:
        raise ValueError(
            "Assign or generate a Proxy Collider (or Soft-Body Cages) before clearing cloth penetration."
        )

    scene = context.scene
    orig_frame = scene.frame_current
    rest_frame = int(settings.frame_start)

    objs_to_san = list(cloth_objects) + [c[1] for c in collider_specs]
    ensure_object_mode(context, [*objs_to_san, getattr(settings, "body_object", None)])
    saved = disable_export_modifiers(objs_to_san)
    try:
        scene.frame_set(rest_frame)
        context.view_layer.update()
        dg = context.evaluated_depsgraph_get()

        # Tuple: (name, is_bust, bvh, req_gap, expanded_world_aabb, face_verts, bust_fwd_world)
        world_bvhs: list[
            tuple[
                str,
                bool,
                BVHTree,
                float,
                tuple[float, float, float, float, float, float],
                list[tuple[Vector, Vector, Vector]],
                Vector,
            ]
        ] = []
        for cname, cobj, req_gap in collider_specs:
            ev = cobj.evaluated_get(dg)
            m = ev.to_mesh()
            bm = bmesh.new()
            try:
                bm.from_mesh(m)
            finally:
                ev.to_mesh_clear()
            try:
                bm.transform(cobj.matrix_world)
                bmesh.ops.triangulate(bm, faces=bm.faces, quad_method="BEAUTY")
                ensure_outward_normals(bm)
                bm.faces.ensure_lookup_table()
                bm.faces.index_update()
                face_verts = [
                    (f.verts[0].co.copy(), f.verts[1].co.copy(), f.verts[2].co.copy())
                    for f in bm.faces
                    if len(f.verts) == 3
                ]
                if len(bm.verts) > 0:
                    xs = [v.co.x for v in bm.verts]
                    ys = [v.co.y for v in bm.verts]
                    zs = [v.co.z for v in bm.verts]
                    pad = float(req_gap) + 0.015
                    aabb = (
                        min(xs) - pad,
                        min(ys) - pad,
                        min(zs) - pad,
                        max(xs) + pad,
                        max(ys) + pad,
                        max(zs) + pad,
                    )
                else:
                    aabb = (1.0, 1.0, 1.0, -1.0, -1.0, -1.0)
                col_bust_fwd = _resolve_bust_outward_world(settings, cobj)
                world_bvhs.append(
                    (
                        cname,
                        "bust" in cname.lower(),
                        BVHTree.FromBMesh(bm),
                        float(req_gap),
                        aabb,
                        face_verts,
                        col_bust_fwd,
                    )
                )
            finally:
                bm.free()

        all_reports: dict[str, dict[str, object]] = {}
        for cloth_obj in cloth_objects:
            if cloth_obj is None or cloth_obj.type != "MESH":
                continue

            nv_c = len(cloth_obj.data.vertices)
            c_nbs: list[set[int]] = [set() for _ in range(nv_c)]
            for e in cloth_obj.data.edges:
                u, v = int(e.vertices[0]), int(e.vertices[1])
                c_nbs[u].add(v)
                c_nbs[v].add(u)

            cloth_tris: list[tuple[int, int, int]] = []
            for poly in cloth_obj.data.polygons:
                vids = list(poly.vertices)
                if len(vids) == 3:
                    cloth_tris.append((vids[0], vids[1], vids[2]))
                elif len(vids) >= 4:
                    for k in range(1, len(vids) - 1):
                        cloth_tris.append((vids[0], vids[k], vids[k + 1]))

            (
                inv_rot,
                cloth_world_rot,
                cloth_to_arm_rot,
                cloth_to_arm_rot_inv,
                bone_deform_mats,
            ) = _build_cloth_lbs_context(cloth_obj)
            vert_inv_cache: dict[int, Matrix] = {}

            def _get_vert_inv_world_3x3(vi: int) -> Matrix:
                cached = vert_inv_cache.get(vi)
                if cached is not None:
                    return cached
                if not bone_deform_mats or vi >= len(cloth_obj.data.vertices):
                    vert_inv_cache[vi] = inv_rot
                    return inv_rot
                w_sum = 0.0
                blended = Matrix(((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
                for g in cloth_obj.data.vertices[vi].groups:
                    bm3 = bone_deform_mats.get(g.group)
                    if bm3 is not None and g.weight > 0.0:
                        w = float(g.weight)
                        blended = blended + (bm3 * w)
                        w_sum += w
                if w_sum > 1.0e-4:
                    blended = blended * (1.0 / w_sum)
                    m_world_v = cloth_world_rot @ (
                        cloth_to_arm_rot_inv @ blended @ cloth_to_arm_rot
                    )
                    try:
                        inv_m = m_world_v.inverted()
                    except ValueError:
                        inv_m = inv_rot
                else:
                    inv_m = inv_rot
                vert_inv_cache[vi] = inv_m
                return inv_m

            pushed_verts: set[int] = set()

            for it in range(int(max_iters)):
                context.view_layer.update()
                dg = context.evaluated_depsgraph_get()
                ev_c = cloth_obj.evaluated_get(dg)
                m_c = ev_c.to_mesh()
                try:
                    cur_world = [cloth_obj.matrix_world @ v.co for v in m_c.vertices]
                finally:
                    ev_c.to_mesh_clear()

                vert_pushes: dict[int, Vector] = {}
                relax_gain = 0.65 if it < max(1, max_iters - 3) else 1.0

                for vi, wp in enumerate(cur_world):
                    wx, wy, wz = wp.x, wp.y, wp.z
                    push_vec = Vector((0.0, 0.0, 0.0))
                    for (
                        _cname,
                        is_bust,
                        cbvh,
                        req_gap,
                        (x0, y0, z0, x1, y1, z1),
                        c_fverts,
                        col_bust_fwd,
                    ) in world_bvhs:
                        if wx < x0 or wx > x1 or wy < y0 or wy > y1 or wz < z0 or wz > z1:
                            continue
                        sd, _loc, nrm = _bvh_signed_dist_fast(cbvh, wp, face_verts=c_fverts)
                        if sd < req_gap:
                            pdir = (
                                _adjust_bust_push_dir(nrm, col_bust_fwd, is_inside=(sd < 0.0))
                                if is_bust
                                else nrm
                            )
                            gap_pad = min(0.0015, max(0.0005, float(req_gap) * 0.35))
                            need = min(0.012, (req_gap + gap_pad) - sd) * relax_gain
                            push_vec += pdir * need
                    if push_vec.length > 1.0e-5:
                        vert_pushes[vi] = push_vec

                # Check triangle centroids and edge midpoints so convex corners never slice face interiors
                for a, b, c in cloth_tris:
                    pa, pb, pc = cur_world[a], cur_world[b], cur_world[c]
                    ax, ay, az = pa.x, pa.y, pa.z
                    bx, by, bz = pb.x, pb.y, pb.z
                    cx, cy, cz = pc.x, pc.y, pc.z
                    tx0 = ax if ax < bx else bx
                    if cx < tx0:
                        tx0 = cx
                    tx1 = ax if ax > bx else bx
                    if cx > tx1:
                        tx1 = cx
                    ty0 = ay if ay < by else by
                    if cy < ty0:
                        ty0 = cy
                    ty1 = ay if ay > by else by
                    if cy > ty1:
                        ty1 = cy
                    tz0 = az if az < bz else bz
                    if cz < tz0:
                        tz0 = cz
                    tz1 = az if az > bz else bz
                    if cz > tz1:
                        tz1 = cz

                    active_cols = [
                        col
                        for col in world_bvhs
                        if not (
                            tx1 < col[4][0]
                            or tx0 > col[4][3]
                            or ty1 < col[4][1]
                            or ty0 > col[4][4]
                            or tz1 < col[4][2]
                            or tz0 > col[4][5]
                        )
                    ]
                    if not active_cols:
                        continue

                    samples = (
                        ((pa + pb + pc) / 3.0, (a, b, c)),
                        (0.5 * (pa + pb), (a, b)),
                        (0.5 * (pb + pc), (b, c)),
                        (0.5 * (pc + pa), (c, a)),
                    )
                    for sp, target_vs in samples:
                        for (
                            _cname,
                            is_bust,
                            cbvh,
                            req_gap,
                            _aabb,
                            c_fverts,
                            col_bust_fwd,
                        ) in active_cols:
                            sd, _loc, nrm = _bvh_signed_dist_fast(cbvh, sp, face_verts=c_fverts)
                            if sd < req_gap:
                                pdir = (
                                    _adjust_bust_push_dir(nrm, col_bust_fwd, is_inside=(sd < 0.0))
                                    if is_bust
                                    else nrm
                                )
                                gap_pad = min(0.0015, max(0.0005, float(req_gap) * 0.35))
                                need = min(0.010, (req_gap + gap_pad) - sd) * relax_gain
                                pv = pdir * need
                                for tvi in target_vs:
                                    prev = vert_pushes.get(tvi)
                                    if prev is None or pv.length > prev.length:
                                        vert_pushes[tvi] = pv

                if not vert_pushes:
                    break

                local_deltas: dict[int, Vector] = {}
                for vi, push_vec in vert_pushes.items():
                    if push_vec.length > 0.014:
                        push_vec = push_vec.normalized() * 0.014
                    local_deltas[vi] = _get_vert_inv_world_3x3(vi) @ push_vec
                    pushed_verts.add(vi)
                _apply_local_vertex_deltas(cloth_obj, local_deltas)

                # Anti-fold Laplacian relaxation on pushed neighborhood during early iterations
                if it < max(0, max_iters - 3):
                    smooth_set = set(vert_pushes.keys())
                    for vi in list(vert_pushes.keys()):
                        smooth_set.update(c_nbs[vi])
                    old_cos = {vi: cloth_obj.data.vertices[vi].co.copy() for vi in smooth_set}
                    relax_deltas: dict[int, Vector] = {}
                    for vi in smooth_set:
                        nbs = c_nbs[vi]
                        if not nbs:
                            continue
                        avg = (
                            sum(
                                (
                                    old_cos[nb] if nb in old_cos else cloth_obj.data.vertices[nb].co
                                    for nb in nbs
                                ),
                                Vector((0.0, 0.0, 0.0)),
                            )
                            / len(nbs)
                        )
                        relax_deltas[vi] = old_cos[vi].lerp(avg, 0.22) - old_cos[vi]
                    _apply_local_vertex_deltas(cloth_obj, relax_deltas)

            # Final clearance audit (exact 3-ray parity for independent ground-truth verification)
            context.view_layer.update()
            dg = context.evaluated_depsgraph_get()
            ev_c = cloth_obj.evaluated_get(dg)
            m_c = ev_c.to_mesh()
            try:
                cur_world = [cloth_obj.matrix_world @ v.co for v in m_c.vertices]
            finally:
                ev_c.to_mesh_clear()

            per_cloth: dict[str, object] = {"pushed_verts": len(pushed_verts)}
            min_overall_mm = 1.0e9
            pen_total = 0
            for cname, _is_bust, cbvh, _req, _aabb, _fverts, _bout in world_bvhs:
                sds = [bvh_signed_dist(cbvh, wp)[0] * 1000.0 for wp in cur_world]
                mn = float(min(sds)) if sds else 0.0
                pc = int(sum(1 for x in sds if x < 0.0))
                min_overall_mm = min(min_overall_mm, mn)
                pen_total += pc
                per_cloth[cname] = {"min_mm": round(mn, 2), "pen_count": pc}
            per_cloth["min_overall_mm"] = round(min_overall_mm if min_overall_mm < 1.0e8 else 0.0, 2)
            per_cloth["pen_total"] = pen_total
            all_reports[cloth_obj.name] = per_cloth

        return all_reports
    finally:
        restore_modifiers(saved)
        scene.frame_set(orig_frame)
        context.view_layer.update()


def repair_cloth_non_manifold_edges(cloth_obj: bpy.types.Object) -> dict[str, int]:
    """Split cloth T-junction non-manifold edges (`len(link_faces) > 2`) cleanly.

    Preserves Vertex Groups, UVs, Materials, and all Shape Keys (relative or absolute)
    without requiring Edit Mode so real-world community jackets/collars/trims with stitched
    3+ face seam edges become 100% manifold for NeDO cloth bending hinges.
    """
    if cloth_obj is None or cloth_obj.type != "MESH":
        raise ValueError("cloth_obj must be a valid MESH object.")
    ensure_object_mode(None, [cloth_obj])

    mesh = cloth_obj.data
    verts_before = len(mesh.vertices)

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.edges.ensure_lookup_table()
        nm_before = sum(1 for e in bm.edges if len(e.link_faces) > 2)
        if nm_before == 0:
            return {
                "non_manifold_before": 0,
                "non_manifold_after": 0,
                "verts_added": 0,
            }

        # Preserve shape key metadata & layers before splitting
        sk_orig = getattr(mesh, "shape_keys", None)
        sk_use_relative = bool(getattr(sk_orig, "use_relative", True)) if sk_orig is not None else True
        sk_meta: list[dict[str, object]] = []
        if sk_orig is not None and len(sk_orig.key_blocks) > 0:
            for kb in sk_orig.key_blocks:
                rel = getattr(kb, "relative_key", None)
                sk_meta.append(
                    {
                        "name": str(kb.name),
                        "value": float(kb.value),
                        "slider_min": float(kb.slider_min),
                        "slider_max": float(kb.slider_max),
                        "mute": bool(kb.mute),
                        "vertex_group": str(getattr(kb, "vertex_group", "") or ""),
                        "relative_key_name": str(rel.name) if rel is not None else "",
                    }
                )

        # Iteratively split only edges with >2 incident faces (T-junction trim seams)
        for _ in range(4):
            bm.edges.ensure_lookup_table()
            nm_edges = [e for e in bm.edges if len(e.link_faces) > 2]
            if not nm_edges:
                break
            bmesh.ops.split_edges(bm, edges=nm_edges)

        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        nm_after = sum(1 for e in bm.edges if len(e.link_faces) > 2)

        # Capture split shape-key coordinates from bmesh shape layers before `to_mesh`
        sk_coords_by_name: dict[str, list[Vector]] = {}
        if sk_meta:
            for meta in sk_meta:
                kname = str(meta["name"])
                layer = bm.verts.layers.shape.get(kname)
                if layer is not None:
                    sk_coords_by_name[kname] = [v[layer].copy() for v in bm.verts]
                else:
                    sk_coords_by_name[kname] = [v.co.copy() for v in bm.verts]

        if sk_meta and getattr(mesh, "shape_keys", None) is not None:
            cloth_obj.shape_key_clear()

        bm.to_mesh(mesh)
        mesh.update()
    finally:
        bm.free()

    # Rebuild shape keys with exact split coordinates & metadata
    if sk_meta:
        created_kbs: dict[str, object] = {}
        for meta in sk_meta:
            kname = str(meta["name"])
            kb = cloth_obj.shape_key_add(name=kname, from_mix=False)
            coords = sk_coords_by_name.get(kname, [])
            if len(coords) == len(kb.data):
                flat = np.array([[c.x, c.y, c.z] for c in coords], dtype=np.float32).ravel()
                kb.data.foreach_set("co", flat)
            kb.slider_min = float(meta["slider_min"])
            kb.slider_max = float(meta["slider_max"])
            kb.value = float(meta["value"])
            kb.mute = bool(meta["mute"])
            if meta["vertex_group"]:
                kb.vertex_group = str(meta["vertex_group"])
            created_kbs[kname] = kb

        new_sk = getattr(mesh, "shape_keys", None)
        if new_sk is not None:
            new_sk.use_relative = sk_use_relative
            for meta in sk_meta:
                kname = str(meta["name"])
                rel_name = str(meta["relative_key_name"])
                kb = created_kbs.get(kname)
                rel_kb = created_kbs.get(rel_name)
                if kb is not None and rel_kb is not None:
                    kb.relative_key = rel_kb  # type: ignore[attr-defined]
        mesh.update()

    verts_after = len(mesh.vertices)
    return {
        "non_manifold_before": int(nm_before),
        "non_manifold_after": int(nm_after),
        "verts_added": int(max(0, verts_after - verts_before)),
    }


def _is_nearly_identity(mat: Matrix, tol: float = 1.0e-6) -> bool:
    for r in range(4):
        for c in range(4):
            target = 1.0 if r == c else 0.0
            if abs(float(mat[r][c]) - target) > tol:
                return False
    return True


def _eval_mesh_coords_readonly(obj: bpy.types.Object) -> np.ndarray:
    """Read local bind-pose vertex coordinates with active Shape Keys (strictly read-only)."""
    mesh = obj.data
    nv = len(mesh.vertices)
    if nv == 0:
        return np.zeros((0, 3), dtype=np.float64)

    sk = getattr(mesh, "shape_keys", None)
    if sk is None or not getattr(sk, "key_blocks", None):
        buf = np.empty(nv * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", buf)
        return buf.reshape((-1, 3)).astype(np.float64)

    def _kb_coords(kb) -> np.ndarray:
        arr = np.empty(nv * 3, dtype=np.float32)
        kb.data.foreach_get("co", arr)
        return arr.reshape((-1, 3)).astype(np.float64)

    kbs = list(sk.key_blocks)
    if not getattr(sk, "use_relative", True):
        raise ValueError("Absolute shape-key diagnostics are unsupported.")

    if getattr(obj, "show_only_shape_key", False):
        idx = int(getattr(obj, "active_shape_key_index", 0))
        if 0 <= idx < len(kbs):
            return _kb_coords(kbs[idx])
        return _kb_coords(kbs[0])

    basis_kb = getattr(sk, "reference_key", None) or kbs[0]
    coords = _kb_coords(basis_kb)
    kb_cache: dict[object, np.ndarray] = {_shape_key_id(basis_kb): coords.copy()}
    for kb in kbs:
        if kb == basis_kb or bool(getattr(kb, "mute", False)):
            continue
        val = float(getattr(kb, "value", 0.0))
        if abs(val) <= 1.0e-8:
            continue
        rel_kb = getattr(kb, "relative_key", None) or basis_kb
        rel_id = _shape_key_id(rel_kb)
        if rel_id not in kb_cache:
            kb_cache[rel_id] = _kb_coords(rel_kb)
        delta = _kb_coords(kb) - kb_cache[rel_id]
        vg_name = str(getattr(kb, "vertex_group", "") or "")
        if vg_name and vg_name in obj.vertex_groups:
            w_vg = get_vgroup_weights(obj, vg_name).astype(np.float64)
            delta *= w_vg[:, None]
        coords += val * delta
    return coords


def inspect_cage_geometry_diagnostics(
    body_obj: bpy.types.Object,
    cage_obj: bpy.types.Object,
    target_vgroup: str,
    *,
    partner_cage: bpy.types.Object | None = None,
) -> dict[str, object]:
    """Read-only quantitative geometry, Pin, skin-weight, and L/R symmetry diagnostics for a soft cage."""
    if body_obj is None or body_obj.type != "MESH":
        raise ValueError("body_obj must be a valid MESH object.")
    if cage_obj is None or cage_obj.type != "MESH":
        raise ValueError("cage_obj must be a valid MESH object.")
    if partner_cage is not None and partner_cage.type != "MESH":
        raise ValueError("partner_cage must be a valid MESH object or None.")

    world_scale, up_local = _world_scale_and_up_local(body_obj)
    cage_mesh = cage_obj.data
    body_mesh = body_obj.data

    b_e, nm_e, f_c = inspect_mesh_manifold(cage_mesh)
    watertight = bool(f_c > 0 and b_e == 0 and nm_e == 0)
    surf_qa = audit_closed_surface_quality(cage_mesh, world_scale=world_scale)
    min_dih_deg = float(surf_qa["min_interior_dihedral_deg"])

    body_inv = body_obj.matrix_world.inverted()
    cage_to_body = body_inv @ cage_obj.matrix_world
    cage_needs_xform = not _is_nearly_identity(cage_to_body)
    cage_rot_3x3 = cage_to_body.to_3x3()

    def _resolve_cage_outward(
        obj: bpy.types.Object,
        pts_body: np.ndarray,
        rot_3x3: Matrix,
        needs_xform: bool,
        pin_mask_bool: np.ndarray | None = None,
    ) -> Vector:
        raw = obj.get("nedo_outward_dir")
        if raw is not None:
            try:
                if len(raw) == 3:
                    v = Vector((float(raw[0]), float(raw[1]), float(raw[2])))
                    if all(math.isfinite(c) for c in v) and v.length > 1.0e-6:
                        v_body = (rot_3x3 @ v) if needs_xform else v
                        if all(math.isfinite(c) for c in v_body) and v_body.length > 1.0e-6:
                            return v_body.normalized()
            except (TypeError, ValueError):
                pass
        if (
            pin_mask_bool is not None
            and len(pts_body) == len(pin_mask_bool)
            and np.any(pin_mask_bool)
            and np.any(~pin_mask_bool)
        ):
            diff = pts_body[~pin_mask_bool].mean(axis=0) - pts_body[pin_mask_bool].mean(axis=0)
            dv = Vector((float(diff[0]), float(diff[1]), float(diff[2])))
            if all(math.isfinite(c) for c in dv) and dv.length > 1.0e-6:
                return dv.normalized()
        return Vector((0.0, -1.0, 0.0))

    bm_cage = bmesh.new()
    try:
        bm_cage.from_mesh(cage_mesh)
        bm_cage.verts.ensure_lookup_table()
        bm_cage.verts.index_update()
        if cage_needs_xform:
            for v in bm_cage.verts:
                v.co = cage_to_body @ v.co
        ensure_outward_normals(bm_cage)
        bm_cage.normal_update()

        n_verts = len(bm_cage.verts)
        cage_coords = np.array([(v.co.x, v.co.y, v.co.z) for v in bm_cage.verts], dtype=np.float64)
        pin_w = get_vgroup_weights(cage_obj, "Pin")
        if len(pin_w) != n_verts:
            pin_w = np.zeros(n_verts, dtype=np.float32)
        pin_bool = pin_w > 0.5
        pin_ids = [int(i) for i in np.flatnonzero(pin_bool).tolist()]
        pin_count = len(pin_ids)
        pin_fraction = round(float(pin_count) / float(max(1, n_verts)), 4)

        fdir_body = _resolve_cage_outward(
            cage_obj, cage_coords, cage_rot_3x3, cage_needs_xform, pin_bool
        )

        outer_front_pin_count = 0
        for vi in pin_ids:
            if float(bm_cage.verts[vi].normal.dot(fdir_body)) > 0.05:
                outer_front_pin_count += 1

        pin_set = set(pin_ids)
        visited: set[int] = set()
        pin_components = 0
        for start_i in pin_ids:
            if start_i in visited:
                continue
            pin_components += 1
            stack = [start_i]
            visited.add(start_i)
            while stack:
                cur_i = stack.pop()
                v_bm = bm_cage.verts[cur_i]
                for e in v_bm.link_edges:
                    nb_i = e.other_vert(v_bm).index
                    if nb_i in pin_set and nb_i not in visited:
                        visited.add(nb_i)
                        stack.append(nb_i)

        cage_bvh = BVHTree.FromBMesh(bm_cage)
    finally:
        bm_cage.free()

    body_coords = _eval_mesh_coords_readonly(body_obj)
    n_body = len(body_coords)
    vg_name = str(target_vgroup or "")
    if vg_name and vg_name in body_obj.vertex_groups:
        skin_w = get_vgroup_weights(body_obj, vg_name)
    else:
        skin_w = np.zeros(n_body, dtype=np.float32)

    active_ids = np.flatnonzero(skin_w > 0.0)
    active_skin_verts = int(len(active_ids))

    max_skin_outside_mm = 0.0
    if active_skin_verts > 0 and n_verts > 0 and f_c > 0:
        for vi in active_ids.tolist():
            sd, _, _ = bvh_signed_dist(cage_bvh, Vector(body_coords[vi]))
            if math.isfinite(sd) and sd > 0.0:
                out_mm = float(sd * world_scale * 1000.0)
                if out_mm > max_skin_outside_mm:
                    max_skin_outside_mm = out_mm

    max_1ring_weight_jump = 0.0
    if active_skin_verts > 0 and len(body_mesh.edges) > 0:
        n_edges = len(body_mesh.edges)
        edge_v = np.empty(n_edges * 2, dtype=np.int32)
        body_mesh.edges.foreach_get("vertices", edge_v)
        edge_v = edge_v.reshape((-1, 2))
        w0 = skin_w[edge_v[:, 0]]
        w1 = skin_w[edge_v[:, 1]]
        inc = (w0 > 0.0) | (w1 > 0.0)
        if np.any(inc):
            max_1ring_weight_jump = float(np.max(np.abs(w0[inc] - w1[inc])))

    fdir_np = np.array([fdir_body.x, fdir_body.y, fdir_body.z], dtype=np.float64)
    skin_weight_bands: list[dict[str, object]] = []
    if active_skin_verts > 0:
        act_fp = body_coords[active_ids] @ fdir_np
        act_w = skin_w[active_ids].astype(np.float64)
        fp_lo = float(np.min(act_fp))
        fp_hi = float(np.max(act_fp))
        span = fp_hi - fp_lo
        step = span / 5.0 if span > 1.0e-9 else 0.0
        for b in range(5):
            b_lo = fp_lo + b * step
            b_hi = fp_hi if b == 4 else (fp_lo + (b + 1) * step)
            if span <= 1.0e-9:
                mask = (
                    np.ones(active_skin_verts, dtype=bool)
                    if b == 0
                    else np.zeros(active_skin_verts, dtype=bool)
                )
            elif b < 4:
                mask = (act_fp >= b_lo) & (act_fp < b_hi)
            else:
                mask = (act_fp >= b_lo) & (act_fp <= b_hi)
            bw = act_w[mask]
            skin_weight_bands.append(
                {
                    "band": b,
                    "depth_range_mm": [
                        round((b_lo - fp_lo) * world_scale * 1000.0, 2),
                        round((b_hi - fp_lo) * world_scale * 1000.0, 2),
                    ],
                    "count": int(len(bw)),
                    "mean_weight": round(float(np.mean(bw)), 4) if len(bw) > 0 else 0.0,
                    "max_weight": round(float(np.max(bw)), 4) if len(bw) > 0 else 0.0,
                }
            )
    else:
        for b in range(5):
            skin_weight_bands.append(
                {
                    "band": b,
                    "depth_range_mm": [0.0, 0.0],
                    "count": 0,
                    "mean_weight": 0.0,
                    "max_weight": 0.0,
                }
            )

    result: dict[str, object] = {
        "cage_name": str(cage_obj.name),
        "verts": int(n_verts),
        "faces": int(f_c),
        "watertight": bool(watertight),
        "min_interior_dihedral_deg": round(min_dih_deg, 2),
        "pin_count": int(pin_count),
        "pin_fraction": float(pin_fraction),
        "outer_front_pin_count": int(outer_front_pin_count),
        "pin_connected_components": int(pin_components),
        "active_skin_verts": int(active_skin_verts),
        "max_skin_outside_mm": round(float(max_skin_outside_mm), 3),
        "max_1ring_weight_jump": round(float(max_1ring_weight_jump), 4),
        "skin_weight_bands": skin_weight_bands,
    }

    if partner_cage is not None:
        partner_to_body = body_inv @ partner_cage.matrix_world
        partner_needs_xform = not _is_nearly_identity(partner_to_body)
        partner_rot_3x3 = partner_to_body.to_3x3()
        bm_p = bmesh.new()
        try:
            bm_p.from_mesh(partner_cage.data)
            bm_p.verts.ensure_lookup_table()
            bm_p.verts.index_update()
            if partner_needs_xform:
                for v in bm_p.verts:
                    v.co = partner_to_body @ v.co
            ensure_outward_normals(bm_p)
            partner_coords = np.array([(v.co.x, v.co.y, v.co.z) for v in bm_p.verts], dtype=np.float64)
            partner_bvh = BVHTree.FromBMesh(bm_p)
        finally:
            bm_p.free()

        if len(cage_coords) > 0 and len(partner_coords) > 0:
            partner_pin_w = get_vgroup_weights(partner_cage, "Pin")
            partner_pin_bool = (
                (partner_pin_w > 0.5)
                if len(partner_pin_w) == len(partner_coords)
                else np.zeros(len(partner_coords), dtype=bool)
            )
            p_fdir_body = _resolve_cage_outward(
                partner_cage,
                partner_coords,
                partner_rot_3x3,
                partner_needs_xform,
                partner_pin_bool,
            )
            shared_fdir = fdir_body + p_fdir_body
            shared_fdir = shared_fdir.normalized() if shared_fdir.length > 1.0e-4 else fdir_body

            mirror_axis = up_local.cross(shared_fdir)
            if mirror_axis.length <= 1.0e-6:
                cand = Vector((1.0, 0.0, 0.0)) - up_local * up_local.x
                if cand.length <= 1.0e-4:
                    cand = Vector((0.0, 1.0, 0.0)) - up_local * up_local.y
                mirror_axis = cand
            mirror_axis.normalize()

            axis_np = np.array([mirror_axis.x, mirror_axis.y, mirror_axis.z], dtype=np.float64)
            body_proj = body_coords @ axis_np if len(body_coords) > 0 else np.zeros(0, dtype=np.float64)
            body_med = float(np.median(body_proj)) if len(body_proj) > 0 else 0.0
            mirror_mid = body_med if abs(body_med) > (0.05 / world_scale) else 0.0

            p_proj = (partner_coords @ axis_np) - mirror_mid
            partner_mir = partner_coords - (2.0 * p_proj[:, None]) * axis_np[None, :]

            chunk = 256
            d_ab = np.empty(len(cage_coords), dtype=np.float64)
            for s0 in range(0, len(cage_coords), chunk):
                pts = cage_coords[s0 : s0 + chunk]
                diff = pts[:, None, :] - partner_mir[None, :, :]
                d_ab[s0 : s0 + chunk] = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))
            d_ba = np.empty(len(partner_mir), dtype=np.float64)
            for s0 in range(0, len(partner_mir), chunk):
                pts = partner_mir[s0 : s0 + chunk]
                diff = pts[:, None, :] - cage_coords[None, :, :]
                d_ba[s0 : s0 + chunk] = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))

            sym_mean_mm: float | None = round(
                0.5 * (float(np.mean(d_ab)) + float(np.mean(d_ba))) * world_scale * 1000.0, 3
            )
            sym_max_mm: float | None = round(
                max(float(np.max(d_ab)), float(np.max(d_ba))) * world_scale * 1000.0, 3
            )

            p_b_e, p_nm_e, p_f_c = inspect_mesh_manifold(partner_cage.data)
            partner_watertight = bool(p_f_c > 0 and p_b_e == 0 and p_nm_e == 0)

            overlaps = cage_bvh.overlap(partner_bvh)
            min_gap_local = float("inf")
            for pt in cage_coords:
                sd, _, _ = bvh_signed_dist(partner_bvh, Vector(pt))
                if math.isfinite(sd) and sd < min_gap_local:
                    min_gap_local = float(sd)
            for pt in partner_coords:
                sd, _, _ = bvh_signed_dist(cage_bvh, Vector(pt))
                if math.isfinite(sd) and sd < min_gap_local:
                    min_gap_local = float(sd)
            inter_cage_intersecting = bool(overlaps) or (
                watertight
                and partner_watertight
                and math.isfinite(min_gap_local)
                and min_gap_local < 0.0
            )
            if math.isfinite(min_gap_local):
                raw_gap_mm = float(min_gap_local * world_scale * 1000.0)
                if inter_cage_intersecting:
                    raw_gap_mm = min(raw_gap_mm, 0.0)
                min_gap_mm: float | None = round(raw_gap_mm, 3)
            else:
                min_gap_mm = 0.0 if inter_cage_intersecting else None
        else:
            sym_mean_mm = None
            sym_max_mm = None
            min_gap_mm = None
            inter_cage_intersecting = False

        result["mirror_symmetry_mean_mm"] = sym_mean_mm
        result["mirror_symmetry_max_mm"] = sym_max_mm
        result["min_inter_cage_gap_mm"] = min_gap_mm
        result["inter_cage_intersecting"] = bool(inter_cage_intersecting)

    return result
