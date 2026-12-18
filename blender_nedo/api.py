# SPDX-License-Identifier: Apache-2.0
"""Deterministic, JSON-first public Python API for NeDO Character Physics.

Designed for both human scripting and external AI agents (Blender MCP, headless
Python runners, automated pipelines). Every function returns plain JSON-safe
dicts and updates `scene.nedo_settings.last_report_json`.

Quickstart:
    import blender_nedo as nedo  # or bl_ext.user_default.blender_nedo
    info = nedo.api.inspect_scene()
    res = nedo.api.setup_character(soft_mode="AUTO_ALL", young_kpa=6.0)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Iterable, Sequence

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .bake_exporter import export_baked_cache as _export_baked_cache_impl
from .exporter import _extract_vgroup_weights, run_preflight_checks, run_preflight_structured
from .properties import _clamp_kpa
from .proxy_collider import (
    create_watertight_proxy,
    disable_export_modifiers,
    ensure_object_mode,
    inspect_mesh_manifold,
    restore_modifiers,
    sync_rigid_cores_to_body_and_proxy,
)
from .soft_cage_builder import (
    auto_build_soft_cages,
    build_soft_region_from_vertices,
    detect_anatomical_vgroups,
    enforce_cloth_rest_clearance,
    repair_cloth_non_manifold_edges,
    set_vgroup_weights,
)


def _resolve_context(context: bpy.types.Context | None) -> bpy.types.Context:
    return context if context is not None else bpy.context


def _store_last_report(settings, payload: dict[str, object]) -> dict[str, object]:
    if hasattr(settings, "last_report_json"):
        try:
            settings.last_report_json = json.dumps(
                payload, ensure_ascii=False, separators=(",", ":")
            )
        except Exception:
            pass
    return payload


_PIN_ATTACHMENT_MODES = ("AUTO", "TRIANGLE", "RIGID_KABSCH")
_PIN_AXES_CHOICES = ("XYZ", "Z", "XY", "X", "Y")


def _json_safe(value):
    """Recursively convert numpy / pathlib values into plain JSON-serialisable Python objects."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _validated_gravity_scale(value: float) -> float:
    out = float(value)
    if not (math.isfinite(out) and 0.0 <= out <= 1.0):
        raise ValueError(f"gravity_scale must be finite and in [0, 1], got {value!r}.")
    return out


def _validated_pin_attachment_mode(value: str) -> str:
    out = str(value).strip().upper()
    if out not in _PIN_ATTACHMENT_MODES:
        raise ValueError(f"pin_attachment_mode must be one of {_PIN_ATTACHMENT_MODES}, got {value!r}.")
    return out


def _validated_pin_stiffness(value: float) -> float:
    out = float(value)
    if not (math.isfinite(out) and out >= 0.0):
        raise ValueError(f"pin_stiffness must be finite and >= 0, got {value!r}.")
    return out


def _validated_pin_axes(value: str) -> str:
    out = str(value).strip().upper()
    if out not in _PIN_AXES_CHOICES:
        raise ValueError(f"pin_axes must be one of {_PIN_AXES_CHOICES}, got {value!r}.")
    return out


def _world_z_span(obj: bpy.types.Object) -> tuple[float, float, float]:
    if obj.type != "MESH" or not obj.data or len(obj.data.vertices) == 0:
        return 0.0, 0.0, 0.0
    mw = obj.matrix_world
    zs = [(mw @ Vector(c)).z for c in obj.bound_box]
    z0, z1 = min(zs), max(zs)
    return float(z0), float(z1), float(z1 - z0)


def _detect_rig_convention(obj: bpy.types.Object) -> str:
    vg_names = [vg.name for vg in obj.vertex_groups]
    lows = [n.lower() for n in vg_names]
    if any(n.startswith("cf_j_") for n in lows):
        return "KKBP_KOIKATSU"
    if any(n.startswith("mixamorig:") for n in lows):
        return "MIXAMO"
    if any(n.startswith("j_bip_") for n in lows):
        return "VRM"
    if any(n.startswith("def-") or n.startswith("org-") for n in lows):
        return "RIGIFY"
    if any("胸" in n or "乳" in n or "腰" in n for n in vg_names):
        return "MMD"
    if any(n in ("spine_03", "pelvis", "breast_l") for n in lows):
        return "UE4_STANDARD"
    return "GENERIC_OR_BONELESS"


def _is_helper_mesh(obj: bpy.types.Object) -> bool:
    name = obj.name
    return (
        name.startswith(("NeDO_", "Studio_", "Showcase_Cyclorama"))
        or name.endswith(("_NeDO_Proxy", "_Watertight"))
    )


_CLOTH_WORDS = frozenset(
    {
        "dress",
        "skirt",
        "shirt",
        "jacket",
        "coat",
        "cloth",
        "outfit",
        "top",
        "pants",
        "trousers",
        "shorts",
        "cape",
        "vest",
        "bra",
        "bikini",
        "hoodie",
        "sweater",
        "blouse",
        "kimono",
        "robe",
        "apron",
        "scarf",
        "shawl",
        "tunic",
        "corset",
        "garment",
        "wear",
        "uniform",
        "swimsuit",
        "lingerie",
        "panties",
        "stockings",
        "socks",
        "duduo",
        "tube",
        "bandeau",
    }
)
_CLOTH_SUBSTRINGS = (
    "dress",
    "skirt",
    "shirt",
    "jacket",
    "cloth",
    "outfit",
    "pants",
    "trouser",
    "hoodie",
    "sweater",
    "blouse",
    "kimono",
    "bikini",
    "lingerie",
    "swimwear",
    "swimsuit",
    "underwear",
    "jumpsuit",
    "garment",
    "stockings",
    "corset",
    "bandeau",
    "duduo",
    "tanktop",
)
_CLOTH_CJK = (
    "衣",
    "裙",
    "裤",
    "衫",
    "外套",
    "披风",
    "围巾",
    "肚兜",
    "抹胸",
    "胸衣",
    "内衣",
    "服饰",
    "服装",
    "袖",
    "スカート",
    "ドレス",
    "シャツ",
    "ジャケット",
    "パンツ",
    "コート",
    "マント",
)
_BODY_WORDS = frozenset(
    {
        "body",
        "skin",
        "figure",
        "avatar",
        "base",
        "mannequin",
        "character",
        "torso",
        "human",
        "nude",
    }
)
_BODY_CJK = ("身体", "素体", "裸模", "人体", "躯干", "素體")
_IGNORE_CLOTH_WORDS = frozenset(
    {
        "hair",
        "eye",
        "eyes",
        "eyebrow",
        "eyebrows",
        "eyelash",
        "eyelashes",
        "lashes",
        "teeth",
        "tongue",
        "mouth",
        "nail",
        "nails",
        "shoe",
        "shoes",
        "boot",
        "boots",
        "hat",
        "glasses",
        "ring",
        "earring",
        "necklace",
        "weapon",
        "sword",
        "gun",
        "bag",
        "chair",
        "floor",
        "ground",
        "wall",
        "cube",
        "laptop",
        "desk",
        "table",
        "camera",
        "light",
        "prop",
        "stage",
    }
)
_IGNORE_CLOTH_CJK = (
    "头发",
    "发丝",
    "眼睛",
    "眼球",
    "眉毛",
    "睫毛",
    "牙齿",
    "舌头",
    "鞋",
    "靴",
    "帽",
    "眼镜",
    "武器",
    "背景",
    "地面",
    "地板",
    "舞台",
    "髪",
)


def _name_tokens(name: str) -> set[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name or ""))
    return set(re.findall(r"[a-z]+|[0-9]+", spaced.lower()))


def _build_world_bvh(obj: bpy.types.Object) -> BVHTree | None:
    if obj.type != "MESH" or obj.data is None or len(obj.data.polygons) == 0:
        return None
    mesh = obj.data
    mesh.calc_loop_triangles()
    if len(mesh.loop_triangles) == 0:
        return None
    mw = obj.matrix_world
    verts = [mw @ v.co for v in mesh.vertices]
    tris = [tuple(lt.vertices) for lt in mesh.loop_triangles]
    return BVHTree.FromPolygons(verts, tris)


def _surface_proximity_ratio(
    obj: bpy.types.Object,
    body_bvh: BVHTree | None,
    *,
    max_dist_m: float = 0.055,
    max_samples: int = 256,
) -> float:
    if body_bvh is None or obj.type != "MESH" or obj.data is None:
        return 0.0
    nv = len(obj.data.vertices)
    if nv == 0:
        return 0.0
    step = max(1, nv // max_samples)
    mw = obj.matrix_world
    hits = 0
    total = 0
    for idx in range(0, nv, step):
        pt = mw @ obj.data.vertices[idx].co
        _loc, _norm, _fidx, dist = body_bvh.find_nearest(pt)
        if dist is not None and dist <= max_dist_m:
            hits += 1
        total += 1
    return float(hits / total) if total > 0 else 0.0


def inspect_scene(context: bpy.types.Context | None = None) -> dict[str, object]:
    """Inspect active Blender scene and return a complete JSON-safe inventory."""
    ctx = _resolve_context(context)
    scene = ctx.scene
    settings = scene.nedo_settings

    raw_items: list[tuple[bpy.types.Object, dict[str, object], bool, bool, bool]] = []
    for obj in scene.objects:
        if obj.type != "MESH" or _is_helper_mesh(obj) or obj.data is None:
            continue
        nv = len(obj.data.vertices)
        nf = len(obj.data.polygons)
        if nv < 24 or nf == 0:
            continue
        b_edges, nm_edges, _ = inspect_mesh_manifold(obj.data)
        has_arm = any(m.type == "ARMATURE" and m.object is not None for m in obj.modifiers)
        z0, z1, height = _world_z_span(obj)
        tokens = _name_tokens(obj.name)
        low_name = obj.name.lower()
        is_cloth_name = (
            bool(tokens & _CLOTH_WORDS)
            or any(sub in low_name for sub in _CLOTH_SUBSTRINGS)
            or any(cjk in obj.name for cjk in _CLOTH_CJK)
        )
        is_body_name = bool(tokens & _BODY_WORDS) or any(cjk in obj.name for cjk in _BODY_CJK)
        is_ignored_cloth = bool(tokens & _IGNORE_CLOTH_WORDS) or any(
            cjk in obj.name for cjk in _IGNORE_CLOTH_CJK
        )
        entry = {
            "name": obj.name,
            "verts": nv,
            "faces": nf,
            "height_m": round(height, 3),
            "z_min_m": round(z0, 3),
            "z_max_m": round(z1, 3),
            "has_armature": has_arm,
            "rig_convention": _detect_rig_convention(obj),
            "boundary_edges": b_edges,
            "non_manifold_edges": nm_edges,
            "shape_keys": len(obj.data.shape_keys.key_blocks) if obj.data.shape_keys else 0,
            "has_pin_vgroup": "Pin" in obj.vertex_groups,
        }
        raw_items.append((obj, entry, is_cloth_name, is_body_name, is_ignored_cloth))

    # Pass 1: Identify primary body mesh before classifying garments via BVH proximity.
    primary_body: bpy.types.Object | None = (
        settings.body_object
        if (settings.body_object is not None and settings.body_object.type == "MESH")
        else None
    )
    if primary_body is None and raw_items:
        body_ranked = sorted(
            raw_items,
            key=lambda it: (
                1 if (it[3] and not it[2]) else 0,
                0 if (it[2] or it[4]) else 1,
                1 if (1.05 <= float(it[1]["height_m"]) <= 2.35) else 0,
                1 if it[1]["has_armature"] else 0,
                1 if int(it[1]["boundary_edges"]) == 0 else 0,
                int(it[1]["verts"]),
            ),
            reverse=True,
        )
        top_obj, _top_entry, top_is_cloth, _top_is_body, top_is_ignored = body_ranked[0]
        if not (top_is_cloth and not _top_is_body) and not top_is_ignored:
            primary_body = top_obj

    body_bvh = _build_world_bvh(primary_body) if primary_body is not None else None
    primary_height = _world_z_span(primary_body)[2] if primary_body is not None else 0.0
    primary_verts = len(primary_body.data.vertices) if (primary_body is not None and primary_body.data) else 0

    candidate_bodies: list[dict[str, object]] = []
    candidate_clothes: list[dict[str, object]] = []

    # Pass 2: Classify bodies vs garments using token rules + BVH surface proximity.
    for obj, entry, is_cloth_name, is_body_name, is_ignored_cloth in raw_items:
        if primary_body is not None and obj == primary_body:
            candidate_bodies.append(entry)
            continue
        if is_ignored_cloth and not is_cloth_name:
            continue
        if is_body_name and not is_cloth_name:
            candidate_bodies.append(entry)
            continue

        prox = _surface_proximity_ratio(obj, body_bvh) if body_bvh is not None else 0.0
        bvh_proximal = prox >= 0.75
        h_val = float(entry["height_m"])
        b_edges = int(entry["boundary_edges"])
        nv = int(entry["verts"])

        if primary_body is not None:
            is_likely_cloth = is_cloth_name or (
                bvh_proximal
                and (
                    b_edges > 0
                    or (
                        h_val <= max(1.35, primary_height * 0.92)
                        and (primary_verts == 0 or nv <= int(primary_verts * 1.5))
                    )
                )
            )
        else:
            is_likely_cloth = is_cloth_name or (b_edges > 0 and h_val < 1.35)

        if is_likely_cloth:
            candidate_clothes.append(entry)
        else:
            candidate_bodies.append(entry)

    # Sort bodies: prefer current active body / body-named / humanoid height / rigged / watertight
    candidate_bodies.sort(
        key=lambda e: (
            1 if (primary_body is not None and e["name"] == primary_body.name) else 0,
            1 if (1.05 <= float(e["height_m"]) <= 2.35) else 0,
            1 if e["has_armature"] else 0,
            1 if int(e["boundary_edges"]) == 0 else 0,
            int(e["verts"]),
        ),
        reverse=True,
    )
    candidate_clothes.sort(key=lambda e: int(e["verts"]), reverse=True)

    active_body = settings.body_object
    detected_soft_regions: list[str] = []
    if active_body is not None and active_body.type == "MESH":
        for preset in ("BUST_AUTO", "GLUTES_AUTO", "ABDOMEN_AUTO", "THIGHS_AUTO", "ARMS_AUTO"):
            try:
                regs = detect_anatomical_vgroups(
                    active_body, preset, allow_geometric_fallback=False
                )
                for r in regs:
                    detected_soft_regions.append(f"{r.label}({','.join(r.source_vgroups)})")
            except ValueError:
                pass

    proxy_info: dict[str, object] | None = None
    if settings.proxy_collider is not None and settings.proxy_collider.data is not None:
        pb, pnm, pfc = inspect_mesh_manifold(settings.proxy_collider.data)
        raw_meta = settings.proxy_collider.get("nedo_collider_meta_json")
        extra_meta = json.loads(raw_meta) if isinstance(raw_meta, str) and raw_meta.strip() else {}
        proxy_info = {
            "name": settings.proxy_collider.name,
            "verts": len(settings.proxy_collider.data.vertices),
            "faces": pfc,
            "watertight": (pb == 0 and pnm == 0 and pfc > 0),
            "scope": str(settings.proxy_collider.get("nedo_collider_scope", settings.proxy_collider_scope)),
            "meta": extra_meta,
        }

    soft_items = []
    for item in settings.soft_items:
        soft_items.append(
            {
                "cage": item.cage_obj.name if item.cage_obj else None,
                "target_body": item.target_body_obj.name if item.target_body_obj else None,
                "target_vgroup": str(item.target_vgroup or ""),
                "young_modulus_kpa": round(float(getattr(item, "young_modulus_kpa", item.young_modulus / 1000.0)), 2),
                "preset": str(item.preset),
            }
        )

    cloth_items = []
    for item in settings.cloth_items:
        c_obj = item.obj
        c_nm = inspect_mesh_manifold(c_obj.data)[1] if (c_obj and c_obj.data) else 0
        cloth_items.append(
            {
                "name": c_obj.name if c_obj else None,
                "preset": str(item.preset),
                "pin_vgroup": str(item.pin_vgroup or ""),
                "non_manifold_edges": c_nm,
            }
        )

    result: dict[str, object] = {
        "frame_range": [int(settings.frame_start), int(settings.frame_end)],
        "execution_mode": str(settings.execution_mode),
        "active_body": active_body.name if active_body else None,
        "detected_soft_regions": detected_soft_regions,
        "proxy": proxy_info,
        "soft_items": soft_items,
        "cloth_items": cloth_items,
        "candidate_bodies": candidate_bodies,
        "candidate_clothes": candidate_clothes,
    }
    _store_last_report(settings, {"op": "api.inspect_scene", "ok": True, **result})
    return result


def _select_verts_from_bounds(
    context: bpy.types.Context,
    body_obj: bpy.types.Object,
    bounds: dict[str, object],
) -> list[int]:
    """Resolve vertex indices on `body_obj` from posed `frame_start` world-space sphere or AABB bounds."""
    ensure_object_mode(context, [body_obj])
    scene = context.scene
    settings = getattr(scene, "nedo_settings", None)
    target_frame = int(settings.frame_start) if settings is not None else int(scene.frame_start)
    orig_frame = int(scene.frame_current)
    saved = disable_export_modifiers([body_obj])
    try:
        if orig_frame != target_frame:
            scene.frame_set(target_frame)
        context.view_layer.update()
        dg = context.evaluated_depsgraph_get()
        ev = body_obj.evaluated_get(dg)
        em = ev.to_mesh()
        try:
            nv = len(em.vertices)
            orig_nv = len(body_obj.data.vertices)
            if nv != orig_nv:
                raise RuntimeError(
                    f"Vertex count mismatch evaluating posed bounds on '{body_obj.name}': "
                    f"evaluated={nv}, original={orig_nv}. "
                    "Disable or apply pre-ARMATURE topology-changing modifiers."
                )
            raw = np.empty(nv * 3, dtype=np.float32)
            em.vertices.foreach_get("co", raw)
            local_pts = raw.reshape((nv, 3)).astype(np.float64)
            mw = np.array(ev.matrix_world, dtype=np.float64)
            w_pts = (local_pts @ mw[:3, :3].T) + mw[:3, 3]
        finally:
            ev.to_mesh_clear()
    finally:
        restore_modifiers(saved)
        if orig_frame != target_frame:
            scene.frame_set(orig_frame)
        context.view_layer.update()

    if "center" in bounds and "radius" in bounds:
        c = np.array([float(x) for x in bounds["center"]], dtype=np.float64)  # type: ignore[union-attr]
        r = float(bounds["radius"])
        mask = np.linalg.norm(w_pts - c[None, :], axis=1) <= r
        return [int(i) for i in np.flatnonzero(mask)]
    if "min" in bounds and "max" in bounds:
        lo = np.array([float(x) for x in bounds["min"]], dtype=np.float64)  # type: ignore[union-attr]
        hi = np.array([float(x) for x in bounds["max"]], dtype=np.float64)  # type: ignore[union-attr]
        mask = np.all((w_pts >= lo[None, :]) & (w_pts <= hi[None, :]), axis=1)
        return [int(i) for i in np.flatnonzero(mask)]
    raise ValueError(
        "bounds must specify either {'center': [x,y,z], 'radius': r} or {'min': [x,y,z], 'max': [x,y,z]}."
    )


def _read_edit_or_obj_selection(body_obj: bpy.types.Object) -> list[int]:
    """Read selected vertex indices cleanly whether `body_obj` is in EDIT or OBJECT mode."""
    import bmesh  # noqa: PLC0415

    if getattr(body_obj, "mode", "OBJECT") == "EDIT":
        bm = bmesh.from_edit_mesh(body_obj.data)
        bm.verts.ensure_lookup_table()
        return [v.index for v in bm.verts if v.select]
    return [v.index for v in body_obj.data.vertices if v.select]


def set_collider_range(
    scope: str = "FULL_BODY",
    *,
    vgroup: str = "",
    vert_indices: Sequence[int] | None = None,
    bounds: dict[str, object] | None = None,
    z_min: float | None = None,
    z_max: float | None = None,
    offset_mm: float | None = None,
    recess_vgroup: str | None = None,
    recess_depth_mm: float | None = None,
    rebuild: bool = True,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Programmatically configure (and optionally rebuild) the proxy collider scope & offset."""
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        body_obj = settings.body_object
        if body_obj is None or body_obj.type != "MESH":
            raise ValueError("Assign settings.body_object (or run setup_character) first.")
        ensure_object_mode(ctx, [body_obj])

        scope_u = str(scope or "FULL_BODY").upper().strip()
        valid_scopes = {"FULL_BODY", "TORSO_AND_ARMS", "INCLUDE_VGROUP", "EXCLUDE_VGROUP", "HEIGHT_RANGE"}
        if scope_u not in valid_scopes:
            raise ValueError(f"Unknown scope {scope!r}; expected one of {sorted(valid_scopes)}.")

        resolved_vg = str(vgroup or "").strip()
        if vert_indices is not None or bounds is not None:
            idxs = (
                [int(i) for i in vert_indices]
                if vert_indices is not None
                else _select_verts_from_bounds(ctx, body_obj, bounds or {})
            )
            if not idxs:
                raise ValueError("Collider range selection matched 0 vertices.")
            nv = len(body_obj.data.vertices)
            w = np.zeros(nv, dtype=np.float32)
            arr = np.array([i for i in idxs if 0 <= i < nv], dtype=np.int64)
            w[arr] = 1.0
            if not resolved_vg:
                resolved_vg = (
                    "NeDO_Collider_Exclude" if scope_u == "EXCLUDE_VGROUP" else "NeDO_Collider_Include"
                )
            set_vgroup_weights(body_obj, resolved_vg, w)
            if scope_u == "FULL_BODY":
                scope_u = "INCLUDE_VGROUP"

        settings.proxy_collider_scope = scope_u
        if resolved_vg:
            settings.proxy_collider_vgroup = resolved_vg
        elif scope_u == "FULL_BODY":
            settings.proxy_collider_vgroup = ""
        if z_min is not None:
            settings.proxy_z_min = float(z_min)
        if z_max is not None:
            settings.proxy_z_max = float(z_max)
        if offset_mm is not None:
            settings.proxy_surface_offset_mm = float(offset_mm)
        if recess_vgroup is not None:
            settings.recess_vgroup = str(recess_vgroup)
        if recess_depth_mm is not None:
            settings.recess_depth = max(0.0, float(recess_depth_mm) / 1000.0)

        proxy_meta: dict[str, object] = {}
        proxy_name = ""
        if rebuild:
            proxy_obj = create_watertight_proxy(
                ctx,
                body_obj,
                voxel_size=float(settings.proxy_voxel_size),
                recess_vgroup=str(settings.recess_vgroup or ""),
                recess_depth=float(settings.recess_depth),
                rest_frame=int(settings.frame_start),
                recess_mode=str(settings.recess_mode),
                collider_scope=str(settings.proxy_collider_scope),
                collider_vgroup=str(settings.proxy_collider_vgroup or ""),
                collider_z_min=float(settings.proxy_z_min),
                collider_z_max=float(settings.proxy_z_max),
                surface_offset_m=float(settings.proxy_surface_offset_mm) / 1000.0,
            )
            settings.proxy_collider = proxy_obj
            proxy_name = proxy_obj.name
            raw_meta = proxy_obj.get("nedo_collider_meta_json")
            if isinstance(raw_meta, str) and raw_meta.strip():
                proxy_meta = json.loads(raw_meta)

        return _store_last_report(
            settings,
            {
                "op": "api.set_collider_range",
                "ok": True,
                "scope": str(settings.proxy_collider_scope),
                "vgroup": str(settings.proxy_collider_vgroup),
                "z_range": [round(float(settings.proxy_z_min), 3), round(float(settings.proxy_z_max), 3)],
                "offset_mm": round(float(settings.proxy_surface_offset_mm), 2),
                "proxy": proxy_name,
                "meta": proxy_meta,
            },
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.set_collider_range", "ok": False, "error": str(exc)})
        raise


def build_soft_region(
    mode: str = "AUTO_ALL",
    *,
    vgroup_l: str = "",
    vgroup_r: str = "",
    vert_indices: Sequence[int] | None = None,
    bounds: dict[str, object] | None = None,
    region_name: str = "Custom",
    auto_split_lr: bool = True,
    young_kpa: float | None = None,
    gravity_scale: float | None = None,
    pin_attachment_mode: str | None = None,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Build soft-body cage(s) + cumulative recessed proxy via auto-detect, VGs, indices, or 3D bounds.

    ``gravity_scale`` (0.0-1.0, ``0.0`` = zero rest sag) and ``pin_attachment_mode``
    (``AUTO`` / ``TRIANGLE`` / ``RIGID_KABSCH``) are applied to every soft item built by this call.
    """
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        gravity_v = _validated_gravity_scale(gravity_scale) if gravity_scale is not None else None
        attach_v = _validated_pin_attachment_mode(pin_attachment_mode) if pin_attachment_mode is not None else None
        body_obj = settings.body_object
        if body_obj is None or body_obj.type != "MESH":
            raise ValueError("Assign settings.body_object first.")

        mode_u = str(mode or "AUTO_ALL").upper().strip()
        clamped_kpa: float | None = _clamp_kpa(float(young_kpa)) if young_kpa is not None else None
        if clamped_kpa is not None:
            settings.auto_cage_young_kpa = clamped_kpa

        if mode_u in {"VERTICES", "SELECTION", "BOUNDS"} or vert_indices is not None or bounds is not None:
            if vert_indices is not None:
                ensure_object_mode(ctx, [body_obj])
                idxs = [int(i) for i in vert_indices]
            elif bounds is not None:
                ensure_object_mode(ctx, [body_obj])
                idxs = _select_verts_from_bounds(ctx, body_obj, bounds)
            else:
                idxs = _read_edit_or_obj_selection(body_obj)
                ensure_object_mode(ctx, [body_obj])
            res = build_soft_region_from_vertices(
                ctx,
                settings,
                idxs,
                region_name=region_name,
                auto_split_lr=auto_split_lr,
                young_kpa=clamped_kpa,
            )
        else:
            ensure_object_mode(ctx, [body_obj])
            prev_reg = str(settings.auto_cage_region)
            prev_l = str(settings.auto_cage_vgroup_l)
            prev_r = str(settings.auto_cage_vgroup_r)
            try:
                if mode_u in {"VGROUPS", "CUSTOM"}:
                    settings.auto_cage_region = "CUSTOM"
                    settings.auto_cage_vgroup_l = str(vgroup_l or "")
                    settings.auto_cage_vgroup_r = str(vgroup_r or "")
                elif mode_u in {
                    "AUTO_ALL",
                    "BUST_AUTO",
                    "GLUTES_AUTO",
                    "ABDOMEN_AUTO",
                    "THIGHS_AUTO",
                    "ARMS_AUTO",
                }:
                    settings.auto_cage_region = mode_u
                else:
                    raise ValueError(
                        f"Unsupported build_soft_region mode {mode!r}; expected one of "
                        "'AUTO_ALL', 'BUST_AUTO', 'GLUTES_AUTO', 'ABDOMEN_AUTO', 'THIGHS_AUTO', "
                        "'ARMS_AUTO', 'CUSTOM', 'VGROUPS', 'VERTICES', 'SELECTION', 'BOUNDS'."
                    )
                res = auto_build_soft_cages(ctx, settings)
            finally:
                settings.auto_cage_region = prev_reg
                settings.auto_cage_vgroup_l = prev_l
                settings.auto_cage_vgroup_r = prev_r

        if clamped_kpa is not None or gravity_v is not None or attach_v is not None:
            built_names = {str(c.get("name", "")) for c in (res.get("cages") or []) if isinstance(c, dict)}
            for s_item in settings.soft_items:
                if not built_names or s_item.cage_obj is None or s_item.cage_obj.name not in built_names:
                    continue
                if clamped_kpa is not None:
                    s_item.young_modulus_kpa = clamped_kpa
                    s_item.young_modulus = clamped_kpa * 1000.0
                if gravity_v is not None:
                    s_item.gravity_scale = gravity_v
                if attach_v is not None:
                    s_item.pin_attachment_mode = attach_v

        if gravity_v is not None or attach_v is not None:
            res = {
                **res,
                "gravity_scale": gravity_v,
                "pin_attachment_mode": attach_v,
            }

        return _store_last_report(settings, {"op": "api.build_soft_region", "ok": True, **res})
    except Exception as exc:
        _store_last_report(settings, {"op": "api.build_soft_region", "ok": False, "error": str(exc)})
        raise


def setup_soft_region(mode: str = "AUTO_ALL", **kwargs) -> dict[str, object]:
    """Alias of :func:`build_soft_region` (e.g. ``setup_soft_region(mode="THIGHS_AUTO")``)."""
    return build_soft_region(mode=mode, **kwargs)


def _normalize_pin_release_frame(value: int | None) -> int:
    """Map ``None``/negative/zero to ``-1`` (never) and keep positive 1-based frames."""
    if value is None:
        return -1
    iv = int(value)
    return iv if iv >= 1 else -1


def add_cloth(
    cloth_name: str,
    *,
    pin_vgroup: str | None = None,
    pin_release_frame: int = -1,
    pin_stiffness: float | None = None,
    pin_axes: str | None = None,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Register one cloth mesh (appending to ``settings.cloth_items``).

    ``pin_vgroup`` defaults to ``"Pin"`` when such a vertex group exists. ``pin_release_frame``
    is a 1-based Blender frame (``-1`` = never release): the garment's Pin vertices follow the
    animation up to ``pin_release_frame - 1`` and are free from ``pin_release_frame`` on.
    ``pin_stiffness`` (``0`` = hard pin, ``> 0`` = compliant spring) and ``pin_axes``
    (``XYZ`` / ``Z`` / ``XY`` / ``X`` / ``Y``) configure compliant pins; ``None`` keeps the defaults.
    """
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        c_obj = bpy.data.objects.get(str(cloth_name))
        if c_obj is None or c_obj.type != "MESH":
            raise ValueError(f"Cloth mesh '{cloth_name}' not found.")
        stiffness_v = _validated_pin_stiffness(pin_stiffness) if pin_stiffness is not None else None
        axes_v = _validated_pin_axes(pin_axes) if pin_axes is not None else None
        existing_idx = next(
            (i for i, it in enumerate(settings.cloth_items) if it.obj == c_obj),
            None,
        )
        if existing_idx is not None:
            slot = settings.cloth_items[existing_idx]
            idx = existing_idx
            already_registered = True
        else:
            slot = settings.cloth_items.add()
            slot.obj = c_obj
            idx = len(settings.cloth_items) - 1
            already_registered = False
        if pin_vgroup is not None:
            slot.pin_vgroup = str(pin_vgroup)
        elif not slot.pin_vgroup and "Pin" in c_obj.vertex_groups:
            slot.pin_vgroup = "Pin"
        norm_rel = _normalize_pin_release_frame(pin_release_frame)
        if not already_registered or norm_rel >= 1:
            slot.pin_release_frame = norm_rel
        if stiffness_v is not None:
            slot.pin_stiffness = stiffness_v
        if axes_v is not None:
            slot.pin_axes = axes_v
        settings.cloth_active_index = idx
        return _store_last_report(
            settings,
            {
                "op": "api.add_cloth",
                "ok": True,
                "cloth": c_obj.name,
                "index": idx,
                "already_registered": already_registered,
                "pin_vgroup": str(slot.pin_vgroup),
                "pin_release_frame": int(slot.pin_release_frame),
                "pin_stiffness": float(slot.pin_stiffness),
                "pin_axes": str(slot.pin_axes),
            },
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.add_cloth", "ok": False, "error": str(exc)})
        raise


def configure_cloth(
    cloth_name: str,
    *,
    pin_vgroup: str | None = None,
    pin_release_frame: int | None = None,
    pin_stiffness: float | None = None,
    pin_axes: str | None = None,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Update an already-registered cloth item (only the arguments that are not ``None``)."""
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        stiffness_v = _validated_pin_stiffness(pin_stiffness) if pin_stiffness is not None else None
        axes_v = _validated_pin_axes(pin_axes) if pin_axes is not None else None
        slot = next(
            (it for it in settings.cloth_items if it.obj is not None and it.obj.name == str(cloth_name)),
            None,
        )
        if slot is None:
            raise ValueError(f"Cloth '{cloth_name}' is not registered; call add_cloth first.")
        if pin_vgroup is not None:
            slot.pin_vgroup = str(pin_vgroup)
        if pin_release_frame is not None:
            slot.pin_release_frame = _normalize_pin_release_frame(pin_release_frame)
        if stiffness_v is not None:
            slot.pin_stiffness = stiffness_v
        if axes_v is not None:
            slot.pin_axes = axes_v
        return _store_last_report(
            settings,
            {
                "op": "api.configure_cloth",
                "ok": True,
                "cloth": str(cloth_name),
                "pin_vgroup": str(slot.pin_vgroup),
                "pin_release_frame": int(slot.pin_release_frame),
                "pin_stiffness": float(slot.pin_stiffness),
                "pin_axes": str(slot.pin_axes),
            },
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.configure_cloth", "ok": False, "error": str(exc)})
        raise


def _find_cloth_index(settings, cloth: str | int | bpy.types.Object) -> int:
    """Resolve a cloth item index from an index, an object name or an object."""
    if isinstance(cloth, (int, np.integer)) and not isinstance(cloth, bool):
        idx = int(cloth)
        if not 0 <= idx < len(settings.cloth_items):
            raise ValueError(f"Cloth index {idx} is out of range (0..{len(settings.cloth_items) - 1}).")
        return idx
    name = cloth if isinstance(cloth, str) else getattr(cloth, "name", None)
    for idx, item in enumerate(settings.cloth_items):
        if item.obj is not None and item.obj.name == name:
            return idx
    raise ValueError(f"Cloth '{name}' is not registered; call add_cloth first.")


def add_cross_stitch(
    cloth_a: str | int | bpy.types.Object,
    cloth_b: str | int | bpy.types.Object,
    vgroup_a: str,
    vgroup_b: str,
    *,
    break_frame: int = -1,
    stiffness: float = 2000.0,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Stitch ``vgroup_a`` on one registered cloth to ``vgroup_b`` on another.

    ``cloth_a`` / ``cloth_b`` may be registered cloth object names, objects or indices into
    ``settings.cloth_items``. ``break_frame`` is a 1-based Blender frame (``-1`` keeps the stitch closed).
    Each vertex group must have the same nonzero count of positive-weight vertices.
    """
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        a = _find_cloth_index(settings, cloth_a)
        b = _find_cloth_index(settings, cloth_b)
        if a == b:
            raise ValueError("Cross-stitch needs two different cloths (use per-cloth seam groups for one cloth).")
        counts = []
        for idx, vg in ((a, str(vgroup_a)), (b, str(vgroup_b))):
            obj = settings.cloth_items[idx].obj
            if obj is None or obj.type != "MESH" or vg not in obj.vertex_groups:
                name = obj.name if obj is not None else f"#{idx}"
                raise ValueError(f"Vertex group '{vg}' does not exist on cloth '{name}'.")
            count = np.count_nonzero(_extract_vgroup_weights(obj, vg) > 0.0)
            if count == 0:
                raise ValueError(f"Vertex group '{vg}' on cloth '{obj.name}' is empty (0 positive-weight vertices).")
            counts.append(count)
        if counts[0] != counts[1]:
            raise ValueError(f"Cross-stitch vertex groups need equal positive-weight vertex counts (got {counts[0]} and {counts[1]}).")
        stiffness_v = float(stiffness)
        if not (math.isfinite(stiffness_v) and stiffness_v >= 1.0):
            raise ValueError(f"stiffness must be finite and >= 1, got {stiffness!r}.")
        brk = int(break_frame)
        item = settings.cross_stitch_items.add()
        item.cloth_a_index = a
        item.cloth_b_index = b
        item.vgroup_a = str(vgroup_a)
        item.vgroup_b = str(vgroup_b)
        item.break_frame = brk if brk >= 1 else -1
        item.stiffness = stiffness_v
        settings.cross_stitch_active_index = len(settings.cross_stitch_items) - 1
        return _store_last_report(
            settings,
            {
                "op": "api.add_cross_stitch",
                "ok": True,
                "index": len(settings.cross_stitch_items) - 1,
                "cloth_a": settings.cloth_items[a].obj.name,
                "cloth_b": settings.cloth_items[b].obj.name,
                "cloth_a_index": a,
                "cloth_b_index": b,
                "vgroup_a": item.vgroup_a,
                "vgroup_b": item.vgroup_b,
                "break_frame": int(item.break_frame),
                "stiffness": float(item.stiffness),
            },
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.add_cross_stitch", "ok": False, "error": str(exc)})
        raise


def sync_rigid_cores(
    *,
    margin_m: float = 0.018,
    smooth_iters: int = 5,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Lock every soft cage's rigid core to one bone on both the body and the proxy collider."""
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        body_obj = settings.body_object
        proxy_obj = settings.proxy_collider
        if body_obj is None or proxy_obj is None:
            raise ValueError("Assign settings.body_object and build the proxy collider first.")
        ensure_object_mode(ctx, [body_obj, proxy_obj])
        res = sync_rigid_cores_to_body_and_proxy(
            body_obj,
            proxy_obj,
            settings.soft_items,
            margin_m=float(margin_m),
            smooth_iters=int(smooth_iters),
        )
        return _store_last_report(settings, {"op": "api.sync_rigid_cores", "ok": True, **_json_safe(res)})
    except Exception as exc:
        _store_last_report(settings, {"op": "api.sync_rigid_cores", "ok": False, "error": str(exc)})
        raise


def sync_thin_garment(
    garment_obj: str | bpy.types.Object,
    out_pc2_path: str | Path,
    *,
    z_min: float | None = None,
    z_fade: float = 0.07,
    k: int = 8,
    side_split: bool = True,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Bake a thin garment that follows the body's imported soft cache and attach it as ``NeDO_*`` MESH_CACHE.

    Delegates to :func:`blender_nedo.garment_transfer.attach_thin_follower_pc2` using
    ``settings.body_object`` as the soft-body carrier.
    """
    from .garment_transfer import attach_thin_follower_pc2

    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        body_obj = settings.body_object
        if body_obj is None or body_obj.type != "MESH":
            raise ValueError("Assign settings.body_object first.")
        g_obj = garment_obj if not isinstance(garment_obj, str) else bpy.data.objects.get(garment_obj)
        if g_obj is None or g_obj.type != "MESH":
            raise ValueError(f"Garment mesh '{garment_obj if isinstance(garment_obj, str) else None}' not found.")
        info = attach_thin_follower_pc2(
            ctx.scene,
            body_obj,
            g_obj,
            out_pc2_path,
            context=ctx,
            z_min=z_min,
            z_fade=z_fade,
            k=k,
            side_split=side_split,
        )
        return _store_last_report(
            settings,
            {"op": "api.sync_thin_garment", "ok": True, "garment": g_obj.name, **_json_safe(info)},
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.sync_thin_garment", "ok": False, "error": str(exc)})
        raise


def setup_character(
    body_name: str | None = None,
    cloth_names: Iterable[str] | None = None,
    *,
    soft_mode: str | None = "AUTO_ALL",
    young_kpa: float = 6.0,
    collider_scope: str = "FULL_BODY",
    collider_vgroup: str = "",
    collider_vert_indices: Sequence[int] | None = None,
    collider_bounds: dict[str, object] | None = None,
    collider_z_min: float | None = None,
    collider_z_max: float | None = None,
    collider_offset_mm: float = 0.0,
    repair_non_manifold: bool = True,
    clear_penetration: bool = True,
    clearance_gap_mm: float = 2.5,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Single-call deterministic character setup for AI agents and automated pipelines."""
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        # 1. Validate body & cloth inputs atomically BEFORE mutating scene state
        if body_name:
            resolved_body = bpy.data.objects.get(str(body_name))
            if resolved_body is None or resolved_body.type != "MESH":
                raise ValueError(f"Body mesh '{body_name}' not found.")
        elif settings.body_object is not None and settings.body_object.type == "MESH":
            resolved_body = settings.body_object
        else:
            scene_info = inspect_scene(ctx)
            cands = scene_info.get("candidate_bodies") or []
            if not cands:
                raise ValueError("No suitable humanoid body mesh detected in scene.")
            resolved_body = bpy.data.objects[str(cands[0]["name"])]

        resolved_cloth_objs: list[bpy.types.Object] | None = None
        if cloth_names is not None:
            seen_cloth_ptrs: set[int] = set()
            resolved_cloth_objs = []
            for cname in cloth_names:
                c_obj = bpy.data.objects.get(str(cname))
                if c_obj is None or c_obj.type != "MESH":
                    raise ValueError(f"Cloth mesh '{cname}' not found.")
                if c_obj == resolved_body:
                    raise ValueError(f"Cloth mesh '{cname}' cannot be the same object as body '{resolved_body.name}'.")
                ptr = c_obj.as_pointer()
                if ptr not in seen_cloth_ptrs:
                    seen_cloth_ptrs.add(ptr)
                    resolved_cloth_objs.append(c_obj)

        settings.body_object = resolved_body
        body_obj = settings.body_object
        ensure_object_mode(ctx, [body_obj])

        soft_mode_u = "" if soft_mode is None else str(soft_mode).upper().strip()
        skip_soft = soft_mode_u in {"", "NONE"}
        if skip_soft:
            settings.soft_items.clear()
            settings.soft_active_index = 0
            settings.recess_vgroup = ""

        # 2. Configure collider scope (and build watertight proxy directly when soft_mode="NONE")
        col_res = set_collider_range(
            scope=collider_scope,
            vgroup=collider_vgroup,
            vert_indices=collider_vert_indices,
            bounds=collider_bounds,
            z_min=collider_z_min,
            z_max=collider_z_max,
            offset_mm=collider_offset_mm,
            rebuild=skip_soft,
            context=ctx,
        )

        # 3. Build soft cages & cumulative watertight recessed proxy (unless cloth-only soft_mode="NONE")
        if skip_soft:
            proxy_name = str(col_res.get("proxy", "") or "")
            soft_res: dict[str, object] = {
                "skipped": True,
                "mode": "NONE",
                "proxy": proxy_name,
                "proxy_name": proxy_name,
                "cages": [],
            }
        else:
            soft_res = build_soft_region(
                mode=soft_mode_u,
                young_kpa=young_kpa,
                context=ctx,
            )

        # 4. Register validated, deduplicated cloth meshes
        cloth_objs: list[bpy.types.Object] = []
        if resolved_cloth_objs is not None:
            settings.cloth_items.clear()
            settings.cross_stitch_items.clear()
            settings.cross_stitch_active_index = 0
            for c_obj in resolved_cloth_objs:
                slot = settings.cloth_items.add()
                slot.obj = c_obj
                if "Pin" in c_obj.vertex_groups:
                    slot.pin_vgroup = "Pin"
                cloth_objs.append(c_obj)
            settings.cloth_active_index = 0
        else:
            for slot in settings.cloth_items:
                if slot.obj is not None and slot.obj.type == "MESH":
                    cloth_objs.append(slot.obj)

        ensure_object_mode(ctx, cloth_objs)

        # 5. Repair non-manifold cloth seams & clear rest penetrations
        repair_reports: dict[str, object] = {}
        pen_reports: dict[str, object] = {}
        if cloth_objs:
            if repair_non_manifold:
                for c_obj in cloth_objs:
                    repair_reports[c_obj.name] = repair_cloth_non_manifold_edges(c_obj)
            if clear_penetration:
                settings.cloth_clearance_gap_mm = float(clearance_gap_mm)
                pen_reports = enforce_cloth_rest_clearance(
                    ctx,
                    settings,
                    cloth_objs,
                    min_gap_m=float(clearance_gap_mm) / 1000.0,
                    max_iters=10,
                )

        # 6. Pre-flight check
        ok, errors, warnings = run_preflight_checks(
            ctx, settings, deep=bool(getattr(settings, "deep_preflight", False))
        )
        settings.last_preflight_ok = bool(ok)
        settings.last_preflight_summary = (
            f"OK ({len(warnings)} warning(s))" if ok else f"FAILED ({len(errors)} error(s))"
        )

        return _store_last_report(
            settings,
            {
                "op": "api.setup_character",
                "ok": bool(ok),
                "body": body_obj.name,
                "proxy": settings.proxy_collider.name if settings.proxy_collider else None,
                "collider_scope": str(settings.proxy_collider_scope),
                "soft_build": soft_res,
                "cloth_repair": repair_reports,
                "cloth_clearance": pen_reports,
                "preflight": {"ok": bool(ok), "errors": list(errors), "warnings": list(warnings)},
            },
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.setup_character", "ok": False, "error": str(exc)})
        raise


def export_baked_cache(
    filepath: str,
    *,
    export_format: str = "ALEMBIC",
    frame_start: int | None = None,
    frame_end: int | None = None,
    include_uncached: bool = False,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Export baked NeDO character body & cloth caches to Alembic (.abc) or USD (.usd)."""
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        res = _export_baked_cache_impl(
            ctx,
            settings,
            filepath,
            export_format=export_format,
            frame_start=frame_start,
            frame_end=frame_end,
            include_uncached=include_uncached,
        )
        return _store_last_report(settings, {"op": "api.export_baked_cache", **res})
    except Exception as exc:
        _store_last_report(settings, {"op": "api.export_baked_cache", "ok": False, "error": str(exc)})
        raise


def auto_pin_cloth(
    cloth_name: str,
    *,
    garment_type: str = "TOP_STRAPS",
    expand_rings: int = 1,
    auto_bind_armature: bool = True,
    highlight: bool = True,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Automatically generate a garment pin vertex group and optionally bind unrigged cloth."""
    from .express_tools import auto_pin_garment  # noqa: PLC0415

    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        body_obj = settings.body_object
        c_obj = bpy.data.objects.get(str(cloth_name))
        if c_obj is None or c_obj.type != "MESH":
            raise ValueError(f"Cloth mesh '{cloth_name}' not found.")
        res = auto_pin_garment(
            ctx,
            body_obj,
            c_obj,
            garment_type=garment_type,
            expand_rings=int(expand_rings),
            auto_bind_armature=bool(auto_bind_armature),
            highlight=bool(highlight),
        )
        for slot in settings.cloth_items:
            if slot.obj == c_obj:
                slot.pin_vgroup = str(res.get("pin_vgroup", "") or "")
                slot.express_garment_type = str(res.get("garment_type", garment_type))
                slot.express_pin_expand = max(0, min(6, int(expand_rings)))
        return _store_last_report(settings, {"op": "api.auto_pin_cloth", **_json_safe(res)})
    except Exception as exc:
        _store_last_report(settings, {"op": "api.auto_pin_cloth", "ok": False, "error": str(exc)})
        raise


def apply_test_motion(
    *,
    preset: str = "BOUNCE",
    frame_start: int = 1,
    frame_end: int = 60,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Apply a universal object-level test motion to the character armature or body."""
    from .express_tools import apply_test_motion as _apply_test_motion  # noqa: PLC0415

    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        body_obj = settings.body_object
        if body_obj is None or body_obj.type != "MESH":
            raise ValueError("Assign settings.body_object first.")
        res = _apply_test_motion(
            ctx,
            body_obj,
            preset=preset,
            frame_start=int(frame_start),
            frame_end=int(frame_end),
        )
        settings.frame_start = int(frame_start)
        settings.frame_end = int(frame_end)
        return _store_last_report(settings, {"op": "api.apply_test_motion", **_json_safe(res)})
    except Exception as exc:
        _store_last_report(settings, {"op": "api.apply_test_motion", "ok": False, "error": str(exc)})
        raise


def clear_test_motion(*, context: bpy.types.Context | None = None) -> dict[str, object]:
    """Remove any NeDO test motion and restore the character's original rest transform."""
    from .express_tools import clear_test_motion as _clear_test_motion  # noqa: PLC0415

    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        body_obj = settings.body_object
        if body_obj is None or body_obj.type != "MESH":
            raise ValueError("Assign settings.body_object first.")
        res = _clear_test_motion(ctx, body_obj)
        return _store_last_report(settings, {"op": "api.clear_test_motion", **_json_safe(res)})
    except Exception as exc:
        _store_last_report(settings, {"op": "api.clear_test_motion", "ok": False, "error": str(exc)})
        raise


def fix_preflight_issue(
    code: str,
    *,
    target: str = "",
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Run an automated 1-click fix for a structured preflight issue code and re-check."""
    from .express_tools import run_preflight_fix_and_recheck  # noqa: PLC0415

    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        res = run_preflight_fix_and_recheck(ctx, settings, str(code), target=str(target or ""))
        return _store_last_report(
            settings,
            {
                "op": "api.fix_preflight_issue",
                "ok": bool(res.get("ok", False)),
                "fix": _json_safe(res.get("fix", {})),
                "preflight_ok": bool(res.get("preflight_ok", False)),
                "deep_rechecked": bool(res.get("deep_rechecked", False)),
                "issues": res.get("issues", []),
                **({"error": str(res["error"])} if res.get("error") else {}),
            },
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.fix_preflight_issue", "ok": False, "error": str(exc)})
        raise


def setup_preview_camera(
    *,
    framing: str = "FULL",
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Create or frame the non-destructive NeDO studio preview camera."""
    from .express_tools import setup_preview_camera as _setup_preview_camera  # noqa: PLC0415

    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        res = _setup_preview_camera(ctx, settings, framing=framing)
        return _store_last_report(settings, {"op": "api.setup_preview_camera", **_json_safe(res)})
    except Exception as exc:
        _store_last_report(settings, {"op": "api.setup_preview_camera", "ok": False, "error": str(exc)})
        raise


def render_preview_mp4(
    filepath: str,
    *,
    framing: str = "FULL",
    resolution_y: int = 720,
    frame_start: int | None = None,
    frame_end: int | None = None,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Render a fast Workbench H.264 preview MP4 of the active scene."""
    from .express_tools import render_preview_mp4 as _render_preview_mp4  # noqa: PLC0415

    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        res = _render_preview_mp4(
            ctx,
            settings,
            filepath,
            framing=framing,
            resolution_y=int(resolution_y),
            frame_start=frame_start,
            frame_end=frame_end,
        )
        return _store_last_report(settings, {"op": "api.render_preview_mp4", **_json_safe(res)})
    except Exception as exc:
        _store_last_report(settings, {"op": "api.render_preview_mp4", "ok": False, "error": str(exc)})
        raise


def inspect_cloth_suitability(
    cloth_name: str,
    *,
    max_pairs: int = 100,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Evaluate a cloth mesh's simulation suitability (triangles, loose islands, self-intersections)."""
    from .express_tools import inspect_cloth_candidate  # noqa: PLC0415

    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        c_obj = bpy.data.objects.get(str(cloth_name))
        if c_obj is None or c_obj.type != "MESH":
            raise ValueError(f"Cloth mesh '{cloth_name}' not found.")
        res = inspect_cloth_candidate(ctx, c_obj, max_pairs=int(max_pairs))
        return _store_last_report(settings, {"op": "api.inspect_cloth_suitability", "ok": True, **_json_safe(res)})
    except Exception as exc:
        _store_last_report(settings, {"op": "api.inspect_cloth_suitability", "ok": False, "error": str(exc)})
        raise


def split_cloth_parts(
    cloth_name: str,
    *,
    max_parts: int = 8,
    min_faces: int = 24,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Non-destructively split disconnected garment islands into clean candidate copies."""
    from .express_tools import split_cloth_loose_islands  # noqa: PLC0415

    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        c_obj = bpy.data.objects.get(str(cloth_name))
        if c_obj is None or c_obj.type != "MESH":
            raise ValueError(f"Cloth mesh '{cloth_name}' not found.")
        res = split_cloth_loose_islands(ctx, c_obj, max_parts=int(max_parts), min_faces=int(min_faces))
        return _store_last_report(settings, {"op": "api.split_cloth_parts", **_json_safe(res)})
    except Exception as exc:
        _store_last_report(settings, {"op": "api.split_cloth_parts", "ok": False, "error": str(exc)})
        raise


def get_last_report(context: bpy.types.Context | None = None) -> dict[str, object]:
    """Return the parsed JSON report from the most recent NeDO operator or API call."""
    ctx = _resolve_context(context)
    raw = str(getattr(ctx.scene.nedo_settings, "last_report_json", "") or "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except Exception:
        return {"raw": raw}
