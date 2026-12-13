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
from typing import Iterable, Sequence

import bpy
import numpy as np
from mathutils import Vector

from .bake_exporter import export_baked_cache as _export_baked_cache_impl
from .exporter import run_preflight_checks
from .properties import _clamp_kpa
from .proxy_collider import (
    create_watertight_proxy,
    disable_export_modifiers,
    ensure_object_mode,
    inspect_mesh_manifold,
    restore_modifiers,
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


def inspect_scene(context: bpy.types.Context | None = None) -> dict[str, object]:
    """Inspect active Blender scene and return a complete JSON-safe inventory."""
    ctx = _resolve_context(context)
    scene = ctx.scene
    settings = scene.nedo_settings

    candidate_bodies: list[dict[str, object]] = []
    candidate_clothes: list[dict[str, object]] = []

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
        low = obj.name.lower()

        is_likely_cloth = (
            any(tok in low for tok in ("dress", "skirt", "shirt", "jacket", "coat", "cloth", "outfit", "top", "pants", "cape"))
            or (b_edges > 0 and height < 1.35)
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
        if is_likely_cloth and not any(tok in low for tok in ("body", "skin", "figure", "avatar")):
            candidate_clothes.append(entry)
        else:
            candidate_bodies.append(entry)

    # Sort bodies: prefer humanoid height [1.1, 2.3], rigged, watertight, higher vert count
    candidate_bodies.sort(
        key=lambda e: (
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
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Build soft-body cage(s) + cumulative recessed proxy via auto-detect, VGs, indices, or 3D bounds."""
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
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

        if clamped_kpa is not None:
            built_names = {
                str(c.get("name", "")) for c in (res.get("cages") or []) if isinstance(c, dict)
            }
            for s_item in settings.soft_items:
                if s_item.cage_obj is not None and s_item.cage_obj.name in built_names:
                    s_item.young_modulus_kpa = clamped_kpa
                    s_item.young_modulus = clamped_kpa * 1000.0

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
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Register one cloth mesh (appending to ``settings.cloth_items``).

    ``pin_vgroup`` defaults to ``"Pin"`` when such a vertex group exists. ``pin_release_frame``
    is a 1-based Blender frame (``-1`` = never release): the garment's Pin vertices follow the
    animation up to ``pin_release_frame - 1`` and are free from ``pin_release_frame`` on.
    """
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        c_obj = bpy.data.objects.get(str(cloth_name))
        if c_obj is None or c_obj.type != "MESH":
            raise ValueError(f"Cloth mesh '{cloth_name}' not found.")
        slot = settings.cloth_items.add()
        slot.obj = c_obj
        if pin_vgroup is not None:
            slot.pin_vgroup = str(pin_vgroup)
        elif "Pin" in c_obj.vertex_groups:
            slot.pin_vgroup = "Pin"
        slot.pin_release_frame = _normalize_pin_release_frame(pin_release_frame)
        settings.cloth_active_index = len(settings.cloth_items) - 1
        return _store_last_report(
            settings,
            {
                "op": "api.add_cloth",
                "ok": True,
                "cloth": c_obj.name,
                "index": len(settings.cloth_items) - 1,
                "pin_vgroup": str(slot.pin_vgroup),
                "pin_release_frame": int(slot.pin_release_frame),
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
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Update an already-registered cloth item (only the arguments that are not ``None``)."""
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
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
        return _store_last_report(
            settings,
            {
                "op": "api.configure_cloth",
                "ok": True,
                "cloth": str(cloth_name),
                "pin_vgroup": str(slot.pin_vgroup),
                "pin_release_frame": int(slot.pin_release_frame),
            },
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.configure_cloth", "ok": False, "error": str(exc)})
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
        # 1. Resolve body object
        if body_name:
            body_obj = bpy.data.objects.get(str(body_name))
            if body_obj is None or body_obj.type != "MESH":
                raise ValueError(f"Body mesh '{body_name}' not found.")
            settings.body_object = body_obj
        elif settings.body_object is None:
            scene_info = inspect_scene(ctx)
            cands = scene_info.get("candidate_bodies") or []
            if not cands:
                raise ValueError("No suitable humanoid body mesh detected in scene.")
            settings.body_object = bpy.data.objects[str(cands[0]["name"])]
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

        # 4. Register cloth meshes
        cloth_objs: list[bpy.types.Object] = []
        if cloth_names is not None:
            settings.cloth_items.clear()
            for cname in cloth_names:
                c_obj = bpy.data.objects.get(str(cname))
                if c_obj is None or c_obj.type != "MESH":
                    raise ValueError(f"Cloth mesh '{cname}' not found.")
                slot = settings.cloth_items.add()
                slot.obj = c_obj
                if "Pin" in c_obj.vertex_groups:
                    slot.pin_vgroup = "Pin"
                cloth_objs.append(c_obj)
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
        ok, errors, warnings = run_preflight_checks(ctx, settings)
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
