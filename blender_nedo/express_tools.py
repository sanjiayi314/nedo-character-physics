# SPDX-License-Identifier: Apache-2.0
"""One-click Express Mode helpers for NeDO Character Physics.

Provides four self-contained tool groups compatible with Blender 4.2+ and 5.4
(both interactive 3D View and ``blender -b --factory-startup`` headless runs):
1. Garment Auto-Pin + safe sparse deform-weight binding + restorable pin preview.
2. Universal object-level test motions with Action/Slot/fake-user protection.
3. Safe 1-click preflight auto-fixes with stale-target and mirror guards.
4. Owned non-destructive studio preview camera & fast Workbench H.264 MP4 export.
"""

from __future__ import annotations

import inspect
import json
import logging
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid

import bmesh
import bpy
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
import numpy as np

from .exporter import (
    TOPOLOGY_CHANGING_MODIFIER_TYPES,
    amd_requires_per_cage,
    broadphase_component_filter_unsupported,
)
from .i18n import tr
from .proxy_collider import (
    create_watertight_proxy,
    disable_export_modifiers,
    ensure_object_mode,
    inspect_mesh_manifold,
    restore_modifiers,
)
from .soft_cage_builder import (
    enforce_cloth_rest_clearance,
    repair_cloth_non_manifold_edges,
    set_vgroup_weights,
)

_log = logging.getLogger(__name__)

PIN_VGROUP_DEFAULT = "NeDO_AutoPin"
PIN_PREVIEW_ATTR = "NeDO_PinPreview"
_PIN_PREVIEW_PREV_KEY = "nedo_pin_preview_prev_json"
_PIN_PREVIEW_OWNED_ATTR_KEY = "nedo_pin_preview_owned_attr"
_PIN_PREVIEW_MESH_TAG_KEY = "nedo_pin_preview_mesh_tag"
TEST_MOTION_ACTION = "NeDO_TestMotion"
TEST_MOTION_BACKUP_KEY = "nedo_test_motion_orig_json"
_TEST_ACTION_OWNER_KEY = "nedo_test_motion_owner"
_USER_ACTION_BACKUP_ID_KEY = "nedo_user_action_backup_id"
PREVIEW_CAMERA = "NeDO_Preview_Camera"
PREVIEW_STUDIO = "NeDO_Preview_Studio"
_OWNED_CAMERA_KEY = "nedo_owned_preview_camera"
DEEP_PREFLIGHT_ISSUE_CODES = frozenset(
    {
        "PROXY_DIVERGENCE",
        "CLOTH_PIN_STAB",
        "CLOTH_SELF_INTERSECT",
        "CLOTH_CAGE_INTERSECT",
        "AMD_BROADPHASE_EXCEEDED", "AMD_BROADPHASE_NEAR_LIMIT",
        "AMD_BROADPHASE_PENDING", "AMD_BROADPHASE_FAILED",
    }
)

_PIN_COLOR = (1.0, 0.35, 0.05, 1.0)
_FREE_COLOR = (0.85, 0.85, 0.88, 1.0)
_GARMENT_TYPES = ("TOP_STRAPS", "STRAPLESS", "SKIRT_WAIST", "FREE_SCARF")
_MAX_PIN_RATIO = 0.55
_MIN_PIN_VERTS = 4
_SCALE_CANDIDATES = (0.001, 0.01, 0.08, 0.1, 1.0, 10.0, 12.5, 100.0, 1000.0)
_HEIGHT_OK = (1.2, 2.2)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _require_mesh(obj: bpy.types.Object | None, label: str) -> bpy.types.Object:
    if obj is None or obj.type != "MESH" or obj.data is None:
        raise ValueError(f"{label} must be a valid MESH object.")
    return obj


def _active_armature_mod(obj: bpy.types.Object) -> bpy.types.Modifier | None:
    """First enabled ARMATURE modifier on ``obj`` pointing to an ARMATURE object."""
    for m in obj.modifiers:
        if m.type == "ARMATURE" and m.show_viewport and m.object is not None and m.object.type == "ARMATURE":
            return m
    return None


def _find_rig(obj: bpy.types.Object) -> bpy.types.Object | None:
    """Armature driving ``obj`` (via modifier, else via parent), or ``None``."""
    mod = _active_armature_mod(obj)
    if mod is not None:
        return mod.object
    return obj.parent if obj.parent is not None and obj.parent.type == "ARMATURE" else None


def _mesh_world_points(mesh: bpy.types.Mesh, matrix_world: Matrix) -> np.ndarray:
    n = len(mesh.vertices)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float64)
    co = np.empty(n * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    mw = np.array(matrix_world, dtype=np.float64)
    return co.reshape(n, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]


def _world_points(context: bpy.types.Context, obj: bpy.types.Object) -> np.ndarray:
    """Evaluated world-space vertex positions, float64[N, 3]."""
    eo = obj.evaluated_get(context.evaluated_depsgraph_get())
    me = eo.to_mesh()
    try:
        return _mesh_world_points(me, eo.matrix_world)
    finally:
        eo.to_mesh_clear()


def _snapshot(struct: object, names: tuple[str, ...]) -> tuple[object, dict[str, object]]:
    vals: dict[str, object] = {}
    for n in names:
        try:
            vals[n] = getattr(struct, n)
        except (AttributeError, TypeError):
            continue
    return struct, vals


def _restore(snap: tuple[object, dict[str, object]]) -> None:
    struct, vals = snap
    for n, v in vals.items():
        try:
            setattr(struct, n, v)
        except (AttributeError, TypeError, ValueError, RuntimeError):
            _log.debug("Could not restore %s", n)


def _move_modifier(context: bpy.types.Context, obj: bpy.types.Object, name: str, index: int) -> None:
    with context.temp_override(object=obj, active_object=obj, selected_objects=[obj]):
        bpy.ops.object.modifier_move_to_index(modifier=name, index=index)


def is_helper_visible(context: bpy.types.Context | None, obj: bpy.types.Object | None) -> bool:
    """Return True if a NeDO helper object is currently visible in the viewport."""
    if obj is None:
        return False
    try:
        if obj.hide_viewport:
            return False
        vl = getattr(context, "view_layer", None) if context is not None else None
        if vl is not None:
            return not obj.hide_get(view_layer=vl)
        return not obj.hide_get()
    except (AttributeError, RuntimeError, ReferenceError):
        return False


def hide_helper_keep_depsgraph(context: bpy.types.Context, obj: bpy.types.Object | None) -> None:
    """Visually hide a NeDO helper mesh using the Outliner Eye icon while keeping Depsgraph alive."""
    if obj is None:
        return
    try:
        obj.hide_viewport = False
        obj.hide_render = True
        vl = getattr(context, "view_layer", None)
        if vl is not None:
            obj.hide_set(True, view_layer=vl)
        else:
            obj.hide_set(True)
    except (AttributeError, RuntimeError, ReferenceError):
        pass
    invalidate_helper_overlay_cache()


def show_helper_wireframe(
    context: bpy.types.Context,
    obj: bpy.types.Object | None,
    *,
    role: str = "AUTO",
) -> None:
    """Show a NeDO helper mesh as non-renderable color-coded wireframe in the active view layer."""
    if obj is None:
        return
    try:
        obj.hide_viewport = False
        obj.hide_render = True
        obj.display_type = "WIRE"
        eff_role = str(role or "AUTO").upper()
        if eff_role == "AUTO":
            eff_role = "PROXY" if "proxy" in obj.name.lower() else "SOFT_CAGE"
        if eff_role == "SOFT_CAGE":
            obj.color = (0.76, 0.42, 1.00, 0.90)
        else:
            obj.show_in_front = False
            obj.color = _PROXY_WIRE_RGBA
        vl = getattr(context, "view_layer", None)
        if vl is not None:
            obj.hide_set(False, view_layer=vl)
        else:
            obj.hide_set(False)
    except (AttributeError, RuntimeError, ReferenceError):
        pass
    invalidate_helper_overlay_cache()


def _iter_settings_helpers(settings) -> list[tuple[bpy.types.Object, str]]:
    """Return deduplicated ``(obj, role)`` pairs for proxy collider and soft cages on ``settings``."""
    if settings is None:
        return []
    helpers: list[tuple[bpy.types.Object, str]] = []
    seen_names: set[str] = set()
    seen_objs: list[bpy.types.Object] = []

    def _add(obj: bpy.types.Object | None, role: str) -> None:
        if obj is None:
            return
        try:
            name = getattr(obj, "name", None)
        except ReferenceError:
            return
        if isinstance(name, str) and name:
            if name in seen_names:
                return
            seen_names.add(name)
        else:
            if any(existing is obj for existing in seen_objs):
                return
            seen_objs.append(obj)
        helpers.append((obj, role))

    _add(getattr(settings, "proxy_collider", None), "PROXY")
    for s_item in getattr(settings, "soft_items", ()) or ():
        _add(getattr(s_item, "cage_obj", None), "SOFT_CAGE")
    return helpers


def suspend_helpers_for_body_edit(context: bpy.types.Context, settings) -> int:
    """Temporarily hide visible helper meshes while editing the body, preserving the initial visibility snapshot."""
    from .live_preview import ensure_live_preview_stopped  # noqa: PLC0415

    lp_guard = ensure_live_preview_stopped(context, reason="suspend_helpers_for_body_edit")
    if not lp_guard.get("ok", False):
        err_detail = lp_guard.get("cleanup_errors") or lp_guard.get("error") or "unknown error"
        raise RuntimeError(f"Body edit blocked: failed to clean up Live Preview cleanly ({err_detail}).")
    if settings is None:
        return 0
    preserve_snapshot = bool(_EDIT_SUSPENDED_HELPER_NAMES)
    hidden = 0
    for obj, _role in _iter_settings_helpers(settings):
        if not is_helper_visible(context, obj):
            continue
        if not preserve_snapshot:
            try:
                name = getattr(obj, "name", "")
            except ReferenceError:
                continue
            if isinstance(name, str) and name:
                _EDIT_SUSPENDED_HELPER_NAMES.add(name)
        hide_helper_keep_depsgraph(context, obj)
        hidden += 1
    invalidate_helper_overlay_cache()
    return hidden


def restore_helpers_after_body_edit(context: bpy.types.Context, settings) -> int:
    """Restore helper meshes temporarily hidden by :func:`suspend_helpers_for_body_edit`."""
    names = list(_EDIT_SUSPENDED_HELPER_NAMES)
    _EDIT_SUSPENDED_HELPER_NAMES.clear()
    if not names:
        invalidate_helper_overlay_cache()
        return 0

    live_helpers: dict[str, tuple[bpy.types.Object, str]] = {}
    for obj, role in _iter_settings_helpers(settings):
        try:
            name = getattr(obj, "name", "")
        except ReferenceError:
            continue
        if isinstance(name, str) and name and name not in live_helpers:
            live_helpers[name] = (obj, role)

    restored = 0
    for name in names:
        entry = live_helpers.get(name)
        if entry is None:
            continue
        obj, role = entry
        show_helper_wireframe(context, obj, role=role)
        restored += 1

    invalidate_helper_overlay_cache()
    return restored


# ---------------------------------------------------------------------------
# Color-coded 3D Viewport GPU Overlay (Purple = Soft Cages, Cyan = Proxy)
# Works across Solid, Material Preview, and Wireframe without touching materials.
# ---------------------------------------------------------------------------

_HELPER_OVERLAY_HANDLE: object | None = None
_HELPER_OVERLAY_SUSPENDED: bool = False
_HELPER_OVERLAY_CACHE: dict[int, tuple[tuple[object, ...], object, object | None]] = {}
_HELPER_OVERLAY_HANDLERS_INSTALLED: bool = False
_EDIT_SUSPENDED_HELPER_NAMES: set[str] = set()

_SOFT_CAGE_FILL_RGBA = (0.60, 0.20, 1.00, 0.16)
_SOFT_CAGE_WIRE_RGBA = (0.76, 0.42, 1.00, 0.94)
_SOFT_CAGE_WIRE_OCCLUDED_RGBA = (0.76, 0.42, 1.00, 0.16)
_PROXY_FILL_RGBA = (0.04, 0.82, 1.0, 0.14)
_PROXY_WIRE_RGBA = (0.04, 0.92, 1.0, 0.96)
_PROXY_WIRE_OCCLUDED_RGBA = (0.06, 0.88, 1.0, 0.35)


def invalidate_helper_overlay_cache(*_args: object) -> None:
    """Clear cached GPU batches for the helper overlay (safe in headless mode)."""
    _HELPER_OVERLAY_CACHE.clear()


def _on_helper_overlay_load_pre(*_args: object) -> None:
    _HELPER_OVERLAY_CACHE.clear()
    _EDIT_SUSPENDED_HELPER_NAMES.clear()


def _on_helper_overlay_render_pre(*_args: object) -> None:
    global _HELPER_OVERLAY_SUSPENDED
    _HELPER_OVERLAY_SUSPENDED = True


def _on_helper_overlay_render_done(*_args: object) -> None:
    global _HELPER_OVERLAY_SUSPENDED
    _HELPER_OVERLAY_SUSPENDED = False


def _build_overlay_batches(
    obj: bpy.types.Object,
    dg: bpy.types.Depsgraph,
    shader,
    *,
    with_tris: bool,
) -> tuple[object, object | None]:
    from gpu_extras.batch import batch_for_shader  # noqa: PLC0415

    eo = obj.evaluated_get(dg)
    me = eo.to_mesh()
    try:
        n_v = len(me.vertices)
        if n_v == 0:
            return None, None
        co = np.empty(n_v * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        pts = co.reshape((n_v, 3))
        mw = np.array(eo.matrix_world, dtype=np.float32)
        world_pts = (pts @ mw[:3, :3].T + mw[:3, 3]).astype(np.float32, copy=False)

        n_e = len(me.edges)
        line_batch = None
        if n_e > 0:
            e_flat = np.empty(n_e * 2, dtype=np.int32)
            me.edges.foreach_get("vertices", e_flat)
            line_batch = batch_for_shader(
                shader,
                "LINES",
                {"pos": world_pts},
                indices=e_flat.reshape((n_e, 2)),
            )

        tri_batch = None
        if with_tris:
            me.calc_loop_triangles()
            n_t = len(me.loop_triangles)
            if n_t > 0:
                t_flat = np.empty(n_t * 3, dtype=np.int32)
                me.loop_triangles.foreach_get("vertices", t_flat)
                tri_batch = batch_for_shader(
                    shader,
                    "TRIS",
                    {"pos": world_pts},
                    indices=t_flat.reshape((n_t, 3)),
                )
        return line_batch, tri_batch
    finally:
        eo.to_mesh_clear()


def _draw_helper_overlay() -> None:
    if _HELPER_OVERLAY_SUSPENDED or bpy.app.background:
        return
    ctx = bpy.context
    scene = getattr(ctx, "scene", None)
    if scene is None:
        return
    settings = getattr(scene, "nedo_settings", None)
    if settings is None:
        return

    body_obj = getattr(settings, "body_object", None)
    if body_obj is not None:
        try:
            if getattr(body_obj, "mode", None) == "EDIT":
                return
        except ReferenceError:
            pass

    space = getattr(ctx, "space_data", None)
    overlay = getattr(space, "overlay", None)
    if overlay is not None and not getattr(overlay, "show_overlays", True):
        return

    visible_cages: list[bpy.types.Object] = []
    for s_item in getattr(settings, "soft_items", ()):
        cage = getattr(s_item, "cage_obj", None)
        if cage is not None and cage.type == "MESH" and is_helper_visible(ctx, cage):
            if cage not in visible_cages:
                visible_cages.append(cage)

    proxy = getattr(settings, "proxy_collider", None)
    show_proxy = (
        proxy is not None
        and proxy.type == "MESH"
        and is_helper_visible(ctx, proxy)
        and proxy not in visible_cages
    )

    if not visible_cages and not show_proxy:
        return

    try:
        import gpu  # noqa: PLC0415

        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        dg = ctx.evaluated_depsgraph_get()
        cur_frame = int(scene.frame_current)
        live_ptrs: set[int] = set()

        def _get_cached_batches(obj: bpy.types.Object, with_tris: bool):
            ptr = int(obj.as_pointer())
            live_ptrs.add(ptr)
            mw_key = tuple(round(float(v), 4) for row in obj.matrix_world for v in row)
            n_v = len(obj.data.vertices) if obj.data is not None else 0
            key = (ptr, int(obj.data.as_pointer()) if obj.data else 0, n_v, cur_frame, with_tris, mw_key)
            entry = _HELPER_OVERLAY_CACHE.get(ptr)
            if entry is not None and entry[0] == key:
                return entry[1], entry[2]
            lb, tb = _build_overlay_batches(obj, dg, shader, with_tris=with_tris)
            _HELPER_OVERLAY_CACHE[ptr] = (key, lb, tb)
            return lb, tb

        gpu.state.blend_set("ALPHA")
        gpu.state.depth_mask_set(False)
        shader.bind()

        def _draw_mesh(obj, fill, wire, occluded, width):
            lines, tris = _get_cached_batches(obj, with_tris=True)
            if lines is not None:
                gpu.state.depth_test_set("GREATER")
                gpu.state.line_width_set(1.2)
                shader.uniform_float("color", occluded)
                lines.draw(shader)
            gpu.state.depth_test_set("LESS_EQUAL")
            if tris is not None:
                shader.uniform_float("color", fill)
                tris.draw(shader)
            if lines is not None:
                gpu.state.line_width_set(width)
                shader.uniform_float("color", wire)
                lines.draw(shader)

        if show_proxy and proxy is not None:
            _draw_mesh(proxy, _PROXY_FILL_RGBA, _PROXY_WIRE_RGBA, _PROXY_WIRE_OCCLUDED_RGBA, 1.8)
        for cage in visible_cages:
            _draw_mesh(cage, _SOFT_CAGE_FILL_RGBA, _SOFT_CAGE_WIRE_RGBA, _SOFT_CAGE_WIRE_OCCLUDED_RGBA, 2.0)

        # Evict stale entries for hidden/deleted helpers
        if len(_HELPER_OVERLAY_CACHE) > len(live_ptrs) + 8:
            for k in list(_HELPER_OVERLAY_CACHE.keys()):
                if k not in live_ptrs:
                    _HELPER_OVERLAY_CACHE.pop(k, None)
    except Exception:
        pass
    finally:
        try:
            import gpu  # noqa: PLC0415

            gpu.state.line_width_set(1.0)
            gpu.state.depth_mask_set(True)
            gpu.state.depth_test_set("NONE")
            gpu.state.blend_set("NONE")
        except Exception:
            pass


def register_helper_overlay() -> None:
    """Install viewport-only GPU overlay & lifecycle hooks for color-coded helper visualization."""
    global _HELPER_OVERLAY_HANDLE, _HELPER_OVERLAY_HANDLERS_INSTALLED
    if not _HELPER_OVERLAY_HANDLERS_INSTALLED:
        for hlist, fn in (
            (bpy.app.handlers.render_pre, _on_helper_overlay_render_pre),
            (bpy.app.handlers.render_complete, _on_helper_overlay_render_done),
            (bpy.app.handlers.render_cancel, _on_helper_overlay_render_done),
            (bpy.app.handlers.load_pre, _on_helper_overlay_load_pre),
            (bpy.app.handlers.undo_post, invalidate_helper_overlay_cache),
        ):
            if fn not in hlist:
                hlist.append(fn)
        _HELPER_OVERLAY_HANDLERS_INSTALLED = True

    if _HELPER_OVERLAY_HANDLE is None and not bpy.app.background:
        try:
            _HELPER_OVERLAY_HANDLE = bpy.types.SpaceView3D.draw_handler_add(
                _draw_helper_overlay, (), "WINDOW", "POST_VIEW"
            )
        except Exception:
            _HELPER_OVERLAY_HANDLE = None


def unregister_helper_overlay() -> None:
    """Remove viewport-only GPU overlay & lifecycle hooks cleanly on add-on unload."""
    global _HELPER_OVERLAY_HANDLE, _HELPER_OVERLAY_HANDLERS_INSTALLED, _HELPER_OVERLAY_SUSPENDED
    if _HELPER_OVERLAY_HANDLE is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_HELPER_OVERLAY_HANDLE, "WINDOW")
        except Exception:
            pass
        _HELPER_OVERLAY_HANDLE = None
    for hlist, fn in (
        (bpy.app.handlers.render_pre, _on_helper_overlay_render_pre),
        (bpy.app.handlers.render_complete, _on_helper_overlay_render_done),
        (bpy.app.handlers.render_cancel, _on_helper_overlay_render_done),
        (bpy.app.handlers.load_pre, _on_helper_overlay_load_pre),
        (bpy.app.handlers.undo_post, invalidate_helper_overlay_cache),
    ):
        while fn in hlist:
            hlist.remove(fn)
    _HELPER_OVERLAY_HANDLERS_INSTALLED = False
    _HELPER_OVERLAY_SUSPENDED = False
    _HELPER_OVERLAY_CACHE.clear()
    _EDIT_SUSPENDED_HELPER_NAMES.clear()


def _eval_world_mesh_tris(
    context: bpy.types.Context, obj: bpy.types.Object
) -> tuple[np.ndarray, np.ndarray]:
    """Return evaluated world-space ``(verts[N,3] float64, tris[F,3] int64)``."""
    eo = obj.evaluated_get(context.evaluated_depsgraph_get())
    me = eo.to_mesh()
    try:
        pts = _mesh_world_points(me, eo.matrix_world)
        me.calc_loop_triangles()
        n_tri = len(me.loop_triangles)
        if n_tri == 0:
            return pts, np.zeros((0, 3), dtype=np.int64)
        flat = np.empty(n_tri * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("vertices", flat)
        return pts, flat.reshape((n_tri, 3)).astype(np.int64)
    finally:
        eo.to_mesh_clear()


def _signed_dist_to_closed_mesh(
    pts: np.ndarray, cage_verts: np.ndarray, cage_tris: np.ndarray
) -> np.ndarray:
    """Signed distance (meters, positive outside, negative inside) from ``pts`` to a closed mesh."""
    if len(pts) == 0 or len(cage_verts) == 0 or len(cage_tris) == 0:
        return np.full(len(pts), np.inf, dtype=np.float64)
    from .deep_preflight import winding_inside  # noqa: PLC0415

    bvh = BVHTree.FromPolygons(
        [tuple(p) for p in cage_verts.tolist()],
        cage_tris.tolist(),
        all_triangles=True,
    )
    dists = _body_distance(bvh, pts)
    inside = winding_inside(pts, cage_verts, cage_tris)
    dists[inside] = -dists[inside]
    return dists


def _count_loose_face_islands(mesh: bpy.types.Mesh) -> int:
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        visited = [False] * len(bm.faces)
        islands = 0
        for f in bm.faces:
            if visited[f.index]:
                continue
            islands += 1
            stack = [f]
            visited[f.index] = True
            while stack:
                cur = stack.pop()
                for e in cur.edges:
                    for nb in e.link_faces:
                        if not visited[nb.index]:
                            visited[nb.index] = True
                            stack.append(nb)
        return islands
    finally:
        bm.free()


def inspect_cloth_candidate(
    context: bpy.types.Context,
    cloth_obj: bpy.types.Object,
    *,
    max_pairs: int = 100,
) -> dict[str, object]:
    """Evaluate a cloth mesh's simulation suitability (triangle count, loose islands, rest self-intersections)."""
    _require_mesh(cloth_obj, "cloth_obj")
    from .deep_preflight import find_triangle_intersections  # noqa: PLC0415

    saved = disable_export_modifiers([cloth_obj])
    try:
        context.view_layer.update()
        pts, tris = _eval_world_mesh_tris(context, cloth_obj)
    finally:
        restore_modifiers(saved)

    n_tris = int(len(tris))
    _b_edges, nm_edges, _fc = inspect_mesh_manifold(cloth_obj.data)
    islands = _count_loose_face_islands(cloth_obj.data) if n_tris > 0 else 0
    cap = max(1, int(max_pairs))
    if n_tris > 0:
        pairs = find_triangle_intersections(pts, tris, max_pairs=cap)
        n_inter = int(len(pairs))
        capped = n_inter >= cap
    else:
        n_inter = 0
        capped = False

    if n_tris == 0 or n_inter > 0:
        suitability = "UNSUITABLE"
    elif n_tris > 15_000 or islands > 8 or nm_edges > 0:
        suitability = "CAUTION"
    else:
        suitability = "RECOMMENDED"

    from .garment_roles import classify_blender_garment
    from .api import _world_z_span
    scale = float(context.scene.unit_settings.scale_length)
    role = classify_blender_garment(
        cloth_obj, boundary_edges=_b_edges, height_m=float(_world_z_span(cloth_obj)[2]) * scale,
        self_intersections=n_inter,
    ) or {}
    return {
        **role, "name": cloth_obj.name,
        "tris": n_tris,
        "loose_islands": int(islands),
        "non_manifold_edges": int(nm_edges),
        "self_intersections": n_inter,
        "self_intersections_capped": bool(capped),
        "suitability": suitability,
    }


def split_cloth_loose_islands(
    context: bpy.types.Context,
    cloth_obj: bpy.types.Object,
    *,
    max_parts: int = 8,
    min_faces: int = 24,
) -> dict[str, object]:
    """Non-destructively split disconnected face islands of ``cloth_obj`` into clean candidate copies."""
    _require_mesh(cloth_obj, "cloth_obj")
    ensure_object_mode(context, [cloth_obj])

    bm = bmesh.new()
    try:
        bm.from_mesh(cloth_obj.data)
        bm.faces.ensure_lookup_table()
        visited = [False] * len(bm.faces)
        islands: list[tuple[float, list[int]]] = []
        for f in bm.faces:
            if visited[f.index]:
                continue
            comp: list[int] = []
            area = 0.0
            stack = [f]
            visited[f.index] = True
            while stack:
                cur = stack.pop()
                comp.append(cur.index)
                area += float(cur.calc_area())
                for e in cur.edges:
                    for nb in e.link_faces:
                        if not visited[nb.index]:
                            visited[nb.index] = True
                            stack.append(nb)
            if len(comp) >= int(min_faces):
                islands.append((area, comp))
    finally:
        bm.free()

    islands.sort(key=lambda item: item[0], reverse=True)
    if len(islands) <= 1:
        triage = inspect_cloth_candidate(context, cloth_obj)
        return {
            "ok": True,
            "source": cloth_obj.name,
            "island_count": len(islands),
            "created_parts": 0,
            "parts": [],
            "source_triage": triage,
        }

    target_coll = cloth_obj.users_collection[0] if cloth_obj.users_collection else context.scene.collection
    parts_info: list[dict[str, object]] = []

    for idx, (_area, keep_faces) in enumerate(islands[: max(1, int(max_parts))], start=1):
        keep_set = set(keep_faces)
        dup_mesh = cloth_obj.data.copy()
        part_name = f"{cloth_obj.name}_Part_{idx:02d}"
        dup_mesh.name = f"{part_name}_Mesh"

        bm_p = bmesh.new()
        try:
            bm_p.from_mesh(dup_mesh)
            bm_p.faces.ensure_lookup_table()
            del_faces = [f for f in bm_p.faces if f.index not in keep_set]
            if del_faces:
                bmesh.ops.delete(bm_p, geom=del_faces, context="FACES")
            loose_verts = [v for v in bm_p.verts if len(v.link_faces) == 0]
            if loose_verts:
                bmesh.ops.delete(bm_p, geom=loose_verts, context="VERTS")
            bm_p.to_mesh(dup_mesh)
        finally:
            bm_p.free()
        dup_mesh.update()

        # Copy object directly to preserve parent/parent_type/parent_bone/matrix_parent_inverse/VGs cleanly
        part_obj = cloth_obj.copy()
        part_obj.name = part_name
        part_obj.data = dup_mesh
        for mod in list(part_obj.modifiers):
            if mod.type != "ARMATURE":
                part_obj.modifiers.remove(mod)
        target_coll.objects.link(part_obj)
        context.view_layer.update()
        triage = inspect_cloth_candidate(context, part_obj, max_pairs=100)
        parts_info.append(triage)

    return {
        "ok": True,
        "source": cloth_obj.name,
        "island_count": len(islands),
        "created_parts": len(parts_info),
        "parts": parts_info,
    }


def _ensure_single_user_editable_mesh(obj: bpy.types.Object) -> None:
    """Reject library-linked meshes and detach shared Mesh datablocks before in-place geometry edits."""
    _require_mesh(obj, "mesh_obj")
    if getattr(obj.data, "library", None) is not None:
        raise ValueError(f"Mesh '{obj.name}' is library-linked and cannot be modified in place.")
    if int(getattr(obj.data, "users", 1)) > 1:
        obj.data = obj.data.copy()


def repair_residual_cloth_cage_intersections(
    context: bpy.types.Context,
    settings,
    cloth_objects: list[bpy.types.Object],
    *,
    max_iters: int = 6,
    max_step_m: float = 0.0025,
    max_total_offset_m: float = 0.012,
    target_clearance_m: float = 0.0015,
) -> dict[str, dict[str, object]]:
    """Locally push ONLY cloth triangles that still intersect soft cages using exact Gate-5 detection."""
    from .deep_preflight import find_triangle_intersections  # noqa: PLC0415

    cage_objs = [
        s.cage_obj for s in getattr(settings, "soft_items", ())
        if s.cage_obj is not None and s.cage_obj.type == "MESH"
    ]
    if not cloth_objects or not cage_objs:
        return {}

    scene = context.scene
    orig_frame = int(scene.frame_current)
    orig_subframe = float(getattr(scene, "frame_subframe", 0.0))
    rest_frame = int(settings.frame_start)
    all_objs = list(cloth_objects) + cage_objs
    ensure_object_mode(context, all_objs)
    saved = disable_export_modifiers(all_objs)
    reports: dict[str, dict[str, object]] = {}

    try:
        scene.frame_set(rest_frame)
        context.view_layer.update()

        cages_eval: list[tuple[np.ndarray, np.ndarray, BVHTree]] = []
        for cobj in cage_objs:
            cv, cf = _eval_world_mesh_tris(context, cobj)
            if len(cv) and len(cf):
                bvh = BVHTree.FromPolygons([tuple(p) for p in cv.tolist()], cf.tolist(), all_triangles=True)
                cages_eval.append((cv, cf, bvh))

        if not cages_eval:
            return {}

        manual_pin_map: dict[int, set[int]] = {}
        for slot in getattr(settings, "cloth_items", ()):
            if slot.obj is None or not slot.pin_vgroup or slot.pin_vgroup == PIN_VGROUP_DEFAULT:
                continue
            vg = slot.obj.vertex_groups.get(slot.pin_vgroup)
            if vg is None:
                continue
            pinned_set = {
                v.index for v in slot.obj.data.vertices
                if any(g.group == vg.index and g.weight > 1e-4 for g in v.groups)
            }
            manual_pin_map[slot.obj.as_pointer()] = pinned_set

        for cloth_obj in cloth_objects:
            if cloth_obj is None or cloth_obj.type != "MESH" or cloth_obj.data is None:
                continue
            nv = len(cloth_obj.data.vertices)
            if nv == 0:
                continue

            c_pts, c_tris = _eval_world_mesh_tris(context, cloth_obj)
            if len(c_pts) != nv or len(c_tris) == 0:
                reports[cloth_obj.name] = {"ok": True, "initial_intersections": 0, "residual_intersections": 0, "moved_verts": 0, "rolled_back": False}
                continue

            def _count_cage_hits(pts_w: np.ndarray) -> tuple[int, list[tuple[int, np.ndarray]]]:
                total = 0
                hits_per_cage: list[tuple[int, np.ndarray]] = []
                for j, (cv, cf, _bvh) in enumerate(cages_eval):
                    allv = np.concatenate([pts_w, cv])
                    pr = find_triangle_intersections(allv, c_tris, cf + len(pts_w))
                    if len(pr):
                        total += len(pr)
                        hits_per_cage.append((j, pr))
                return total, hits_per_cage

            init_hits, hits_list = _count_cage_hits(c_pts)
            if init_hits == 0:
                reports[cloth_obj.name] = {"ok": True, "initial_intersections": 0, "residual_intersections": 0, "moved_verts": 0, "rolled_back": False}
                continue

            _ensure_single_user_editable_mesh(cloth_obj)
            orig_local = np.empty(nv * 3, dtype=np.float32)
            cloth_obj.data.vertices.foreach_get("co", orig_local)
            orig_local = orig_local.reshape((nv, 3)).copy()

            init_cc = len(find_triangle_intersections(c_pts, c_tris, max_pairs=2000))
            adj, _loops, _med = _mesh_topology(cloth_obj.data)
            locked = manual_pin_map.get(cloth_obj.as_pointer(), set())
            inv_rot3 = np.array(cloth_obj.matrix_world.to_3x3().inverted(), dtype=np.float64)
            cum_offset = np.zeros(nv, dtype=np.float64)
            moved_set: set[int] = set()
            cur_hits = init_hits

            try:
                for _it in range(int(max_iters)):
                    if cur_hits == 0:
                        break
                    vert_disp = np.zeros((nv, 3), dtype=np.float64)
                    vert_weight = np.zeros((nv,), dtype=np.float64)

                    for j, pairs in hits_list:
                        cv, cf, bvh = cages_eval[j]
                        hit_faces = np.unique(pairs[:, 0])
                        primary_verts = set(int(v) for v in c_tris[hit_faces].ravel())
                        ring1_verts = {nb for v in primary_verts for nb in adj[v]} - primary_verts
                        query_verts = sorted((primary_verts | ring1_verts) - locked)
                        if not query_verts:
                            continue
                        q_arr = np.asarray(query_verts, dtype=np.int64)
                        sds = _signed_dist_to_closed_mesh(c_pts[q_arr], cv, cf)
                        for idx_local, vi in enumerate(query_verts):
                            gain = 1.0 if vi in primary_verts else 0.45
                            sd = float(sds[idx_local])
                            if vi not in primary_verts and sd >= target_clearance_m:
                                continue
                            loc, nrm, _fi, _d = bvh.find_nearest(Vector((float(c_pts[vi, 0]), float(c_pts[vi, 1]), float(c_pts[vi, 2]))))
                            if nrm is None or nrm.length < 1e-8:
                                continue
                            n_vec = np.array([nrm.x, nrm.y, nrm.z], dtype=np.float64)
                            n_vec /= np.linalg.norm(n_vec)
                            if sd < 0.0:
                                step = min(max_step_m, (-sd) + target_clearance_m)
                            else:
                                step = min(max_step_m, max(target_clearance_m - sd, 0.0012))
                            step *= gain
                            rem = max(0.0, max_total_offset_m - cum_offset[vi])
                            step = min(step, rem)
                            if step > 1e-6:
                                vert_disp[vi] += n_vec * step
                                vert_weight[vi] += 1.0

                    active_v = np.flatnonzero(vert_weight > 0.0)
                    if len(active_v) == 0:
                        break
                    step_w = vert_disp[active_v] / vert_weight[active_v, None]
                    step_norm = np.linalg.norm(step_w, axis=1)
                    cap_scale = np.minimum(1.0, max_step_m / np.maximum(step_norm, 1e-12))
                    step_w *= cap_scale[:, None]
                    cum_offset[active_v] += np.linalg.norm(step_w, axis=1)
                    moved_set.update(int(v) for v in active_v)

                    # Apply in local rest mesh space
                    cur_local = np.empty(nv * 3, dtype=np.float32)
                    cloth_obj.data.vertices.foreach_get("co", cur_local)
                    cur_local = cur_local.reshape((nv, 3)).astype(np.float64)
                    cur_local[active_v] += step_w @ inv_rot3.T
                    cloth_obj.data.vertices.foreach_set("co", cur_local.astype(np.float32).ravel())
                    cloth_obj.data.update()
                    context.view_layer.update()

                    c_pts, c_tris = _eval_world_mesh_tris(context, cloth_obj)
                    cur_hits, hits_list = _count_cage_hits(c_pts)

                # Roll back if repair introduced more cloth self-intersections or worsened cloth-cage intersections
                post_cc = len(find_triangle_intersections(c_pts, c_tris, max_pairs=2000))
                rolled_back = False
                if post_cc > init_cc or cur_hits > init_hits:
                    cloth_obj.data.vertices.foreach_set("co", orig_local.ravel())
                    cloth_obj.data.update()
                    context.view_layer.update()
                    cur_hits = init_hits
                    rolled_back = True
            except Exception:
                # P1-06: unconditionally restore original vertex coordinates if evaluation fails mid-repair
                cloth_obj.data.vertices.foreach_set("co", orig_local.ravel())
                cloth_obj.data.update()
                context.view_layer.update()
                raise

            reports[cloth_obj.name] = {
                "ok": (cur_hits == 0 and not rolled_back),
                "initial_intersections": int(init_hits),
                "residual_intersections": int(cur_hits),
                "moved_verts": 0 if rolled_back else len(moved_set),
                "rolled_back": rolled_back,
            }
    finally:
        restore_modifiers(saved)
        scene.frame_set(orig_frame, subframe=orig_subframe)
        context.view_layer.update()

    return reports


def prune_stabbing_auto_pins(
    context: bpy.types.Context,
    settings,
    cloth_obj: bpy.types.Object,
    *,
    vgroup_name: str = PIN_VGROUP_DEFAULT,
    max_samples: int = 12,
    depth_tol_m: float = 3.0e-4,
) -> dict[str, object]:
    """Remove any ``NeDO_AutoPin`` vertex that stabs into a soft cage across sampled animated frames."""
    if cloth_obj is None or cloth_obj.type != "MESH" or vgroup_name not in cloth_obj.vertex_groups:
        return {"ok": True, "pruned": 0, "remaining": 0}
    if vgroup_name != PIN_VGROUP_DEFAULT:
        # Never mutate user-defined manual pin vertex groups
        return {"ok": True, "pruned": 0, "remaining": -1, "skipped_manual": True}

    proxy = getattr(settings, "proxy_collider", None)
    cage_objs = [
        s.cage_obj for s in getattr(settings, "soft_items", ())
        if s.cage_obj is not None and s.cage_obj.type == "MESH"
    ]
    if proxy is None or not cage_objs:
        return {"ok": True, "pruned": 0, "remaining": -1}

    from .deep_preflight import (  # noqa: PLC0415
        _WINDING_BVH_MIN_TRIS,
        WindingIndex,
        _knn_idx,
        _min_dist,
        _sample_indices,
        kabsch,
        points_to_surface_distance,
        winding_inside,
    )
    from .exporter import _extract_vgroup_weights  # noqa: PLC0415

    w = _extract_vgroup_weights(cloth_obj, vgroup_name)
    pin_ids = np.flatnonzero(w > 0.0)
    if len(pin_ids) == 0:
        return {"ok": True, "pruned": 0, "remaining": 0}

    scene = context.scene
    f0, f1 = int(settings.frame_start), int(settings.frame_end)
    frames = f0 + _sample_indices(max(1, f1 - f0 + 1), max_samples)
    orig_frame = int(scene.frame_current)
    orig_subframe = float(getattr(scene, "frame_subframe", 0.0))
    all_objs = [proxy, cloth_obj, *cage_objs]
    saved = disable_export_modifiers(all_objs)

    offending: set[int] = set()
    try:
        scene.frame_set(f0)
        context.view_layer.update()
        proxy_rest, _ = _eval_world_mesh_tris(context, proxy)
        cages_rest = [_eval_world_mesh_tris(context, cobj) for cobj in cage_objs]

        proxy_samples: list[np.ndarray] = []
        cloth_samples: list[np.ndarray] = []
        for fr in frames:
            scene.frame_set(int(fr))
            context.view_layer.update()
            pv, _ = _eval_world_mesh_tris(context, proxy)
            cv, _ = _eval_world_mesh_tris(context, cloth_obj)
            proxy_samples.append(pv)
            cloth_samples.append(cv)

        for cv_rest, cf_rest in cages_rest:
            if len(cv_rest) == 0 or len(cf_rest) == 0:
                continue
            near = _min_dist(proxy_rest, cv_rest) <= 0.03
            track = np.flatnonzero(near)
            if len(track) < 3:
                track = _knn_idx(cv_rest.mean(axis=0, keepdims=True), proxy_rest, min(16, len(proxy_rest)))[0]
            src = proxy_rest[track]
            lo, hi = cv_rest.min(axis=0) - 0.02, cv_rest.max(axis=0) + 0.02
            w_index = None

            for p_fr, c_fr in zip(proxy_samples, cloth_samples):
                if len(c_fr) != len(w):
                    continue
                rot, c_s, c_d = kabsch(src, p_fr[track])
                local = (c_fr[pin_ids] - c_d) @ rot + c_s
                cand = np.all((local >= lo) & (local <= hi), axis=1)
                if not cand.any():
                    continue
                cand_idx = np.flatnonzero(cand)
                pts = local[cand_idx]
                if w_index is None and len(cf_rest) > _WINDING_BVH_MIN_TRIS:
                    w_index = WindingIndex(cv_rest, cf_rest)
                inside = winding_inside(pts, cv_rest, cf_rest, index=w_index)
                if not inside.any():
                    continue
                in_idx = cand_idx[inside]
                depths = points_to_surface_distance(local[in_idx], cv_rest, cf_rest)
                for loc_i, dep in zip(in_idx, depths):
                    if float(dep) > float(depth_tol_m):
                        offending.add(int(pin_ids[loc_i]))
    finally:
        restore_modifiers(saved)
        scene.frame_set(orig_frame, subframe=orig_subframe)
        context.view_layer.update()

    if offending:
        _ensure_single_user_editable_mesh(cloth_obj)
        new_w = w.copy()
        for vi in offending:
            new_w[vi] = 0.0
        set_vgroup_weights(cloth_obj, vgroup_name, new_w)
        if _get_verified_owned_preview_attr(cloth_obj) is not None:
            _write_pin_preview(cloth_obj, new_w > 0.0)
        rem = int(np.count_nonzero(new_w > 0.0))
        return {"ok": True, "pruned": len(offending), "remaining": rem}

    return {"ok": True, "pruned": 0, "remaining": int(len(pin_ids))}


# ---------------------------------------------------------------------------
# 1. Auto-pin for garments & safe sparse deform weight binding
# ---------------------------------------------------------------------------
def _get_verified_owned_preview_attr(cloth_obj: bpy.types.Object):
    """Return the color attribute ONLY when object metadata, mesh tag, type & domain all prove NeDO ownership."""
    raw = cloth_obj.get(_PIN_PREVIEW_OWNED_ATTR_KEY)
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        meta = json.loads(raw)
        attr_name = str(meta.get("attr_name", "") or "")
        token = str(meta.get("token", "") or "")
    except Exception:
        return None
    if not attr_name or not token:
        return None
    mesh_tag = str(cloth_obj.data.get(_PIN_PREVIEW_MESH_TAG_KEY, "") or "")
    if mesh_tag != f"{token}:{attr_name}":
        return None
    attr = cloth_obj.data.color_attributes.get(attr_name)
    if attr is None or attr.data_type != "BYTE_COLOR" or attr.domain != "POINT":
        return None
    return attr


def clear_pin_preview(cloth_obj: bpy.types.Object | None) -> bool:
    """Remove only a verified NeDO-owned pin preview color attribute; never mutate unowned/shared meshes."""
    if cloth_obj is None or cloth_obj.type != "MESH" or cloth_obj.data is None:
        return False
    owned_attr = _get_verified_owned_preview_attr(cloth_obj)
    removed = False
    if owned_attr is not None:
        _ensure_single_user_editable_mesh(cloth_obj)
        attrs = cloth_obj.data.color_attributes
        owned_attr = _get_verified_owned_preview_attr(cloth_obj)
        if owned_attr is not None:
            attrs.remove(owned_attr)
            removed = True
        if _PIN_PREVIEW_MESH_TAG_KEY in cloth_obj.data:
            del cloth_obj.data[_PIN_PREVIEW_MESH_TAG_KEY]
        # P1-03: restore prior active/render color selection ONLY inside verified single-user branch
        prev_raw = cloth_obj.get(_PIN_PREVIEW_PREV_KEY)
        if isinstance(prev_raw, str) and prev_raw.strip():
            try:
                prev = json.loads(prev_raw)
                prev_active = str(prev.get("active_name", "") or "")
                if prev_active and prev_active in attrs:
                    attrs.active_color = attrs[prev_active]
                prev_render_name = str(prev.get("render_name", "") or "")
                if prev_render_name and prev_render_name in attrs:
                    r_idx = list(attrs.keys()).index(prev_render_name)
                    attrs.render_color_index = r_idx
                else:
                    prev_render = prev.get("render_index")
                    if isinstance(prev_render, int) and 0 <= prev_render < len(attrs):
                        attrs.render_color_index = prev_render
            except Exception:
                pass
        if removed:
            cloth_obj.data.update()
    # Clean stale object-level metadata without touching shared Mesh data when ownership failed
    if _PIN_PREVIEW_OWNED_ATTR_KEY in cloth_obj:
        del cloth_obj[_PIN_PREVIEW_OWNED_ATTR_KEY]
    if _PIN_PREVIEW_PREV_KEY in cloth_obj:
        del cloth_obj[_PIN_PREVIEW_PREV_KEY]
    return removed


def _write_pin_preview(cloth_obj: bpy.types.Object, pinned: np.ndarray) -> None:
    """Orange = pinned, light gray = free; detaches shared meshes and never overwrites/deletes user attributes."""
    _ensure_single_user_editable_mesh(cloth_obj)
    attrs = cloth_obj.data.color_attributes
    attr = _get_verified_owned_preview_attr(cloth_obj)
    owned_name = attr.name if attr is not None else ""
    if _PIN_PREVIEW_PREV_KEY not in cloth_obj:
        active_attr = getattr(attrs, "active_color", None)
        active_name = (
            active_attr.name
            if (active_attr is not None and active_attr.name != owned_name)
            else ""
        )
        render_idx = getattr(attrs, "render_color_index", -1)
        render_name = ""
        if isinstance(render_idx, int) and 0 <= render_idx < len(attrs):
            rn = attrs[render_idx].name
            if rn != owned_name:
                render_name = rn
        cloth_obj[_PIN_PREVIEW_PREV_KEY] = json.dumps(
            {
                "active_name": active_name,
                "render_name": render_name,
                "render_index": int(render_idx) if isinstance(render_idx, int) else -1,
            }
        )

    if attr is None:
        token = uuid.uuid4().hex[:8]
        target_name = f"{PIN_PREVIEW_ATTR}_{token}"
        while target_name in attrs:
            token = uuid.uuid4().hex[:8]
            target_name = f"{PIN_PREVIEW_ATTR}_{token}"
        attr = attrs.new(target_name, "BYTE_COLOR", "POINT")
        cloth_obj[_PIN_PREVIEW_OWNED_ATTR_KEY] = json.dumps({"attr_name": attr.name, "token": token})
        cloth_obj.data[_PIN_PREVIEW_MESH_TAG_KEY] = f"{token}:{attr.name}"
    cols = np.tile(np.array(_FREE_COLOR, dtype=np.float32), (len(pinned), 1))
    cols[pinned] = _PIN_COLOR
    attr.data.foreach_set("color", cols.ravel())
    try:
        attrs.active_color = attr
    except (AttributeError, TypeError, ValueError):
        pass
    cloth_obj.data.update()


def _has_nonzero_deform_weights(obj: bpy.types.Object, deform_names: set[str]) -> bool:
    indices = {vg.index for vg in obj.vertex_groups if vg.name in deform_names}
    if not indices:
        return False
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group in indices and g.weight > 1.0e-4:
                return True
    return False


def _transfer_deform_weights_sparse(
    body: bpy.types.Object, cloth: bpy.types.Object, deform_names: set[str]
) -> bool:
    """Copy ONLY deform bone weights from nearest body vertices using O(nnz) sparse memory.

    Never touches non-bone vertex groups (such as ``Pin`` or ``Mask``) on ``cloth``.
    """
    bpts = _mesh_world_points(body.data, body.matrix_world)
    cpts = _mesh_world_points(cloth.data, cloth.matrix_world)
    if len(bpts) == 0 or len(cpts) == 0:
        return False

    body_vg_name = {vg.index: vg.name for vg in body.vertex_groups if vg.name in deform_names}
    if not body_vg_name:
        return False

    # Sparse per-body-vertex list of (bone_name, weight)
    body_sparse: list[list[tuple[str, float]]] = [[] for _ in range(len(bpts))]
    for v in body.data.vertices:
        items = [
            (body_vg_name[g.group], float(g.weight))
            for g in v.groups
            if g.group in body_vg_name and g.weight > 1.0e-4
        ]
        if items:
            body_sparse[v.index] = items

    from mathutils.kdtree import KDTree  # noqa: PLC0415

    tree = KDTree(len(bpts))
    for i, p in enumerate(bpts):
        tree.insert((float(p[0]), float(p[1]), float(p[2])), i)
    tree.balance()

    # Quantize weights to 1e-3 buckets so vg.add() batches indices efficiently
    per_bone_buckets: dict[str, dict[int, list[int]]] = {}
    for c_idx, p in enumerate(cpts):
        _co, b_idx, _dist = tree.find((float(p[0]), float(p[1]), float(p[2])))
        if b_idx is None or b_idx < 0:
            continue
        for bname, w in body_sparse[b_idx]:
            q = max(1, min(1000, int(round(w * 1000.0))))
            per_bone_buckets.setdefault(bname, {}).setdefault(q, []).append(c_idx)

    if not per_bone_buckets:
        return False

    for bname, buckets in per_bone_buckets.items():
        vg = cloth.vertex_groups.get(bname)
        if vg is None:
            vg = cloth.vertex_groups.new(name=bname)
        for q, v_indices in buckets.items():
            vg.add(v_indices, q / 1000.0, "REPLACE")
    return True


def ensure_cloth_armature_binding(
    context: bpy.types.Context, body_obj: bpy.types.Object, cloth_obj: bpy.types.Object
) -> bool:
    """Rig an unrigged garment to the body's armature without altering non-bone vertex groups.

    Skips garments already bound to the body's rig with nonzero deform weights, garments bound
    to a different user rig, and garments parented directly to a bone (avoids double deformation).
    """
    _require_mesh(body_obj, "body_obj")
    _require_mesh(cloth_obj, "cloth_obj")
    if len(cloth_obj.data.vertices) == 0:
        return False
    if cloth_obj.parent is not None and getattr(cloth_obj, "parent_type", "OBJECT") == "BONE":
        return False

    ensure_object_mode(context, [body_obj, cloth_obj])
    body_mod = _active_armature_mod(body_obj)
    if body_mod is None or body_mod.object is None:
        return False
    rig = body_mod.object
    deform = {b.name for b in rig.data.bones if b.use_deform}
    if not deform:
        deform = set(rig.data.bones.keys())

    # Respect any existing enabled Armature modifier pointing to a different user rig
    cloth_mod = _active_armature_mod(cloth_obj)
    if cloth_mod is not None and cloth_mod.object != rig:
        return False

    # P1-03: parent static unparented garments (no animation/constraints) to rig so Object-level test motions carry them!
    def _is_static_unparented(ob: bpy.types.Object) -> bool:
        if ob.parent is not None or len(ob.constraints) > 0:
            return False
        ad = ob.animation_data
        if ad is not None and (
            ad.action is not None
            or len(getattr(ad, "nla_tracks", ())) > 0
            or len(getattr(ad, "drivers", ())) > 0
        ):
            return False
        return True

    has_weights = _has_nonzero_deform_weights(cloth_obj, deform)
    needs_parent = _is_static_unparented(cloth_obj)
    if cloth_mod is not None and has_weights and not needs_parent:
        return False

    changed = False
    scene = context.scene
    settings = getattr(scene, "nedo_settings", None)
    orig_frame = int(scene.frame_current)
    orig_subframe = float(scene.frame_subframe)
    rest_frame = int(getattr(settings, "frame_start", scene.frame_start))
    switched_frame = (orig_frame != rest_frame) or (abs(orig_subframe) > 1e-6)
    try:
        # M2: evaluate weights and matrix_parent_inverse strictly at rest_frame so mid-animation binding never offsets cloth!
        if switched_frame:
            scene.frame_set(rest_frame, subframe=0.0)
            context.view_layer.update()

        if not has_weights:
            _ensure_single_user_editable_mesh(cloth_obj)
            if not _transfer_deform_weights_sparse(body_obj, cloth_obj, deform):
                return False
            changed = True

        if cloth_mod is None:
            # Reuse a disabled modifier pointing to the same rig if present instead of duplicating
            disabled_same = next(
                (m for m in cloth_obj.modifiers if m.type == "ARMATURE" and m.object == rig),
                None,
            )
            if disabled_same is not None:
                disabled_same.show_viewport = True
                disabled_same.show_render = True
            else:
                mod = cloth_obj.modifiers.new("NeDO_AutoArmature", "ARMATURE")
                mod.object = rig
                try:
                    _move_modifier(context, cloth_obj, mod.name, 0)
                except Exception:
                    _log.debug("Could not move Armature modifier to top of stack.")
            changed = True

        if needs_parent:
            world = cloth_obj.matrix_world.copy()
            cloth_obj.parent = rig
            cloth_obj.parent_type = "OBJECT"
            cloth_obj.matrix_parent_inverse = rig.matrix_world.inverted()
            cloth_obj.matrix_world = world
            context.view_layer.update()
            changed = True
    finally:
        if switched_frame:
            scene.frame_set(orig_frame, subframe=orig_subframe)
            context.view_layer.update()

    return changed


def _mesh_topology(mesh: bpy.types.Mesh) -> tuple[list[list[int]], list[np.ndarray], float]:
    """Vertex adjacency, connected boundary loops, and median edge length."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        adj: list[list[int]] = [[] for _ in bm.verts]
        badj: dict[int, list[int]] = {}
        lengths = []
        for e in bm.edges:
            a, b = e.verts[0].index, e.verts[1].index
            adj[a].append(b)
            adj[b].append(a)
            lengths.append(e.calc_length())
            if e.is_boundary:
                badj.setdefault(a, []).append(b)
                badj.setdefault(b, []).append(a)
    finally:
        bm.free()
    loops, seen = [], set()
    for start in badj:
        if start in seen:
            continue
        comp, stack = [], [start]
        seen.add(start)
        while stack:
            v = stack.pop()
            comp.append(v)
            for w in badj[v]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        loops.append(np.array(sorted(comp), dtype=np.int64))
    return adj, loops, float(np.median(lengths)) if lengths else 0.0


def _bone_landmarks(rig: bpy.types.Object | None) -> dict[str, float]:
    if rig is None or rig.pose is None:
        return {}
    buckets: dict[str, list[float]] = {"pelvis": [], "shoulder": [], "chest": []}
    for pb in rig.pose.bones:
        low = pb.name.lower()
        z = float((rig.matrix_world @ pb.head).z)
        if "pelvis" in low or "hips" in low or "\u4e0b\u534a\u8eab" in low:
            buckets["pelvis"].append(z)
        elif any(k in low for k in ("shoulder", "clavicle", "collar", "\u80a9")):
            buckets["shoulder"].append(z)
        elif any(k in low for k in ("spine_03", "spine03", "spine.003", "upperchest", "upper_chest")):
            buckets["chest"].append(z)
    return {k: float(np.mean(v)) for k, v in buckets.items() if v}


def _body_bvh(context: bpy.types.Context, body: bpy.types.Object) -> BVHTree | None:
    eo = body.evaluated_get(context.evaluated_depsgraph_get())
    me = eo.to_mesh()
    try:
        me.calc_loop_triangles()
        tris = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("vertices", tris)
        if len(tris) == 0:
            return None
        pts = _mesh_world_points(me, eo.matrix_world)
        return BVHTree.FromPolygons([tuple(p) for p in pts.tolist()], tris.reshape(-1, 3).tolist(), all_triangles=True)
    finally:
        eo.to_mesh_clear()


def _body_distance(bvh: BVHTree | None, pts: np.ndarray) -> np.ndarray:
    out = np.full(len(pts), np.inf)
    if bvh is None:
        return out
    for i, p in enumerate(pts):
        d = bvh.find_nearest(Vector((float(p[0]), float(p[1]), float(p[2]))))[3]
        if d is not None:
            out[i] = d
    return out


def _expand_rings(
    adj: list[list[int]],
    seed: np.ndarray,
    rings: int,
    cap: int,
    *,
    z: np.ndarray | None = None,
    eps: float = 0.0,
    allowed: np.ndarray | None = None,
) -> np.ndarray:
    mask = seed.copy()
    frontier, count = np.flatnonzero(mask).tolist(), int(mask.sum())
    for _ in range(max(0, rings)):
        new = {
            n
            for v in frontier
            for n in adj[v]
            if not mask[n] and (z is None or z[n] <= z[v] + eps) and (allowed is None or allowed[n])
        }
        if not new or count + len(new) > cap:
            break
        mask[list(new)] = True
        count += len(new)
        frontier = list(new)
    return mask


def _cap_by_height(mask: np.ndarray, z: np.ndarray, cap: int) -> np.ndarray:
    idx = np.flatnonzero(mask)
    if len(idx) <= cap:
        return mask
    out = np.zeros_like(mask)
    out[idx[np.argsort(-z[idx])[:cap]]] = True
    return out


def auto_pin_garment(
    context: bpy.types.Context,
    body_obj: bpy.types.Object,
    cloth_obj: bpy.types.Object,
    *,
    garment_type: str = "TOP_STRAPS",
    expand_rings: int = 1,
    auto_bind_armature: bool = True,
    highlight: bool = True,
    vgroup_name: str = PIN_VGROUP_DEFAULT,
    soft_cages: list[bpy.types.Object] | None = None,
    cage_buffer_m: float = 0.010,
) -> dict[str, object]:
    """Create a cage-aware pin vertex group on ``cloth_obj`` for the chosen garment type."""
    gtype = str(garment_type).strip().upper()
    if gtype not in _GARMENT_TYPES:
        raise ValueError(f"garment_type must be one of {_GARMENT_TYPES}, got {garment_type!r}.")
    _require_mesh(cloth_obj, "cloth_obj")
    n = len(cloth_obj.data.vertices)
    if n == 0:
        raise ValueError("cloth_obj has no vertices.")

    objs = [cloth_obj] + ([body_obj] if body_obj is not None and body_obj.type == "MESH" else [])
    ensure_object_mode(context, objs)

    if gtype == "FREE_SCARF":
        if vgroup_name in cloth_obj.vertex_groups:
            _ensure_single_user_editable_mesh(cloth_obj)
            cloth_obj.vertex_groups.remove(cloth_obj.vertex_groups[vgroup_name])
        clear_pin_preview(cloth_obj)
        return {
            "ok": True,
            "garment_type": "FREE_SCARF",
            "pin_vgroup": "",
            "pinned_verts": 0,
            "total_verts": int(n),
            "pinned_ratio": 0.0,
            "expand_rings": 0,
            "auto_bound_armature": False,
            "fallback_used": False,
            "cage_excluded_verts": 0,
        }

    _require_mesh(body_obj, "body_obj")
    rings = max(0, int(expand_rings))

    # Resolve active soft cages FIRST (read-only) so failing all-inside-cage checks never mutate mesh/rig!
    if soft_cages is None:
        settings = getattr(context.scene, "nedo_settings", None)
        soft_cages = [
            s.cage_obj for s in getattr(settings, "soft_items", ())
            if s.cage_obj is not None and s.cage_obj.type == "MESH"
        ]
    active_cages = [c for c in soft_cages if c is not None and c.type == "MESH" and c.data is not None]

    def _eval_cloth_and_safe_mask():
        saved_m = disable_export_modifiers([cloth_obj, body_obj, *active_cages])
        try:
            context.view_layer.update()
            p_w = _world_points(context, cloth_obj)
            if len(p_w) != n:
                p_w = _mesh_world_points(cloth_obj.data, cloth_obj.matrix_world)
            bz_w = _world_points(context, body_obj)[:, 2]
            if len(bz_w) == 0:
                raise ValueError(f"Body mesh '{body_obj.name}' has 0 vertices.")
            z0 = float(bz_w.min())
            bh_w = max(float(bz_w.max() - bz_w.min()), 1.0e-6)
            m_marks = _bone_landmarks(_find_rig(body_obj))
            m_bvh = _body_bvh(context, body_obj)
            min_sd = np.full(n, np.inf, dtype=np.float64)
            for cobj in active_cages:
                cv, cf = _eval_world_mesh_tris(context, cobj)
                if len(cv) and len(cf):
                    sd = _signed_dist_to_closed_mesh(p_w, cv, cf)
                    min_sd = np.minimum(min_sd, sd)
        finally:
            restore_modifiers(saved_m)
        sm = min_sd >= float(cage_buffer_m)
        if int(sm.sum()) < min(_MIN_PIN_VERTS, n):
            sm = min_sd >= 0.002
        return p_w, z0, bh_w, m_marks, m_bvh, sm

    # P1-04 Phase 1: strictly read-only safe-vertex pre-check BEFORE touching binding/mesh/modifiers!
    pts, zmin, bh, marks, bvh, safe_mask = _eval_cloth_and_safe_mask()
    if active_cages and not np.any(safe_mask):
        raise ValueError(
            f"No safe pin vertices outside active soft cages on '{cloth_obj.name}'; "
            "clear rest penetration or assign pins manually."
        )

    # M3 / M3-R1 / m1-R1: transactional Phase 2 — save local transform channels (never overwrite matrix_world!),
    # sparse VG weights, and existing owned preview color buffer for exact rollback on ANY failure!
    orig_mesh_data = cloth_obj.data
    orig_parent = cloth_obj.parent
    orig_parent_type = str(cloth_obj.parent_type)
    orig_parent_bone = str(cloth_obj.parent_bone)
    orig_mpi = cloth_obj.matrix_parent_inverse.copy()
    orig_loc = cloth_obj.location.copy()
    orig_scale = cloth_obj.scale.copy()
    orig_rot_mode = str(cloth_obj.rotation_mode)
    orig_rot_euler = cloth_obj.rotation_euler.copy()
    orig_rot_quat = cloth_obj.rotation_quaternion.copy()
    orig_rot_axis = tuple(cloth_obj.rotation_axis_angle)
    orig_mod_states = {m.name: (bool(m.show_viewport), bool(m.show_render)) for m in cloth_obj.modifiers}
    orig_vg_names = [vg.name for vg in cloth_obj.vertex_groups]
    orig_vg_index_to_name = {vg.index: vg.name for vg in cloth_obj.vertex_groups}
    orig_vg_weights: dict[str, list[tuple[int, float]]] = {name: [] for name in orig_vg_names}
    for v in orig_mesh_data.vertices:
        for g in v.groups:
            gname = orig_vg_index_to_name.get(g.group)
            if gname is not None:
                orig_vg_weights[gname].append((int(v.index), float(g.weight)))
    orig_color_names = set(orig_mesh_data.color_attributes.keys())
    orig_active_col = getattr(orig_mesh_data.color_attributes, "active_color", None)
    orig_active_col_name = orig_active_col.name if orig_active_col is not None else ""
    orig_render_col_idx = int(getattr(orig_mesh_data.color_attributes, "render_color_index", -1))
    orig_obj_owned_key = cloth_obj.get(_PIN_PREVIEW_OWNED_ATTR_KEY)
    orig_obj_prev_key = cloth_obj.get(_PIN_PREVIEW_PREV_KEY)
    orig_mesh_tag_key = orig_mesh_data.get(_PIN_PREVIEW_MESH_TAG_KEY)
    orig_preview_attr_name = ""
    orig_preview_colors: np.ndarray | None = None
    if highlight and int(getattr(orig_mesh_data, "users", 1)) == 1:
        existing_prev_attr = _get_verified_owned_preview_attr(cloth_obj)
        if existing_prev_attr is not None and len(existing_prev_attr.data) == n:
            orig_preview_attr_name = existing_prev_attr.name
            buf = np.empty(n * 4, dtype=np.float32)
            existing_prev_attr.data.foreach_get("color", buf)
            orig_preview_colors = buf

    def _rollback_bind() -> None:
        try:
            # M3-R1: ONLY restore parent & local transform channels when parent actually changed (never write matrix_world!)
            if cloth_obj.parent != orig_parent:
                cloth_obj.parent = orig_parent
                cloth_obj.parent_type = orig_parent_type
                if orig_parent_type == "BONE":
                    cloth_obj.parent_bone = orig_parent_bone
                cloth_obj.matrix_parent_inverse = orig_mpi
                cloth_obj.rotation_mode = orig_rot_mode
                cloth_obj.location = orig_loc
                cloth_obj.scale = orig_scale
                cloth_obj.rotation_euler = orig_rot_euler
                cloth_obj.rotation_quaternion = orig_rot_quat
                cloth_obj.rotation_axis_angle = orig_rot_axis
            for m in list(cloth_obj.modifiers):
                if m.name not in orig_mod_states:
                    cloth_obj.modifiers.remove(m)
                else:
                    m.show_viewport, m.show_render = orig_mod_states[m.name]
            if cloth_obj.data != orig_mesh_data:
                detached = cloth_obj.data
                cloth_obj.data = orig_mesh_data
                if detached is not None and detached.users == 0:
                    try:
                        bpy.data.meshes.remove(detached)
                    except Exception:
                        pass
            else:
                all_vi = list(range(len(orig_mesh_data.vertices)))
                for vg_name, pairs in orig_vg_weights.items():
                    vg = cloth_obj.vertex_groups.get(vg_name)
                    if vg is None:
                        vg = cloth_obj.vertex_groups.new(name=vg_name)
                    if all_vi:
                        vg.remove(all_vi)
                    for vi, wt in pairs:
                        vg.add([vi], wt, "REPLACE")
                attrs_r = orig_mesh_data.color_attributes
                for cname in list(attrs_r.keys()):
                    if cname not in orig_color_names:
                        attrs_r.remove(attrs_r[cname])
                if orig_preview_attr_name and orig_preview_colors is not None:
                    prev_a = attrs_r.get(orig_preview_attr_name)
                    if prev_a is not None and len(prev_a.data) == len(orig_preview_colors) // 4:
                        prev_a.data.foreach_set("color", orig_preview_colors)
                if orig_active_col_name and orig_active_col_name in attrs_r:
                    attrs_r.active_color = attrs_r[orig_active_col_name]
                if 0 <= orig_render_col_idx < len(attrs_r):
                    attrs_r.render_color_index = orig_render_col_idx
                if orig_mesh_tag_key is None:
                    if _PIN_PREVIEW_MESH_TAG_KEY in orig_mesh_data:
                        del orig_mesh_data[_PIN_PREVIEW_MESH_TAG_KEY]
                else:
                    orig_mesh_data[_PIN_PREVIEW_MESH_TAG_KEY] = orig_mesh_tag_key
                orig_mesh_data.update()
            for vg in list(cloth_obj.vertex_groups):
                if vg.name not in orig_vg_weights:
                    cloth_obj.vertex_groups.remove(vg)
            if orig_obj_owned_key is None:
                if _PIN_PREVIEW_OWNED_ATTR_KEY in cloth_obj:
                    del cloth_obj[_PIN_PREVIEW_OWNED_ATTR_KEY]
            else:
                cloth_obj[_PIN_PREVIEW_OWNED_ATTR_KEY] = orig_obj_owned_key
            if orig_obj_prev_key is None:
                if _PIN_PREVIEW_PREV_KEY in cloth_obj:
                    del cloth_obj[_PIN_PREVIEW_PREV_KEY]
            else:
                cloth_obj[_PIN_PREVIEW_PREV_KEY] = orig_obj_prev_key
            context.view_layer.update()
        except Exception as rb_exc:
            _log.warning("Auto-Pin rollback encountered secondary error on '%s': %s", cloth_obj.name, rb_exc)

    bound = False
    try:
        if auto_bind_armature:
            bound = bool(ensure_cloth_armature_binding(context, body_obj, cloth_obj))
        if bound:
            pts, zmin, bh, marks, bvh, safe_mask = _eval_cloth_and_safe_mask()
            if active_cages and not np.any(safe_mask):
                raise ValueError(
                    f"No safe pin vertices outside active soft cages on '{cloth_obj.name}' after armature binding; "
                    "clear rest penetration or assign pins manually."
                )
        z = pts[:, 2]
        cage_excluded = int(np.count_nonzero(~safe_mask))

        adj, loops, med_edge = _mesh_topology(cloth_obj.data)
        scale_est = float(np.cbrt(max(abs(cloth_obj.matrix_world.determinant()), 1.0e-9)))
        cap, eps = max(1, int(_MAX_PIN_RATIO * n)), 0.5 * med_edge * scale_est
        loop_z = [float(z[lp].mean()) for lp in loops]
        fallback = False

        def loop_seed(i: int) -> np.ndarray:
            m = np.zeros(n, dtype=bool)
            m[loops[i]] = True
            return m & safe_mask

        mask = np.zeros(n, dtype=bool)
        if gtype == "TOP_STRAPS":
            sh = marks.get("shoulder", marks["chest"] + 0.06 * bh if "chest" in marks else None)
            lo, hi = (sh - 0.04 * bh, sh + 0.06 * bh) if sh is not None else (zmin + 0.78 * bh, zmin + 0.95 * bh)
            idx = np.flatnonzero((z >= lo) & (z <= hi) & safe_mask)
            near = np.zeros(n, dtype=bool)
            if len(idx):
                near[idx] = _body_distance(bvh, pts[idx]) <= 0.018 + 0.002 * rings
            mask = _expand_rings(adj, _cap_by_height(near, z, cap), rings, cap, allowed=safe_mask)
        elif gtype == "STRAPLESS" and loops:
            span = max(float(z.max() - z.min()), 1.0e-6)
            seed = np.zeros(n, dtype=bool)
            for i, lz in enumerate(loop_z):
                if lz >= max(loop_z) - 0.05 * span:
                    seed |= loop_seed(i)
            cand_idx = np.flatnonzero((z >= max(loop_z) - 0.35 * span) & safe_mask)
            near = np.zeros(n, dtype=bool)
            if len(cand_idx):
                near[cand_idx] = _body_distance(bvh, pts[cand_idx]) <= 0.025
            use_near = int((seed & near).sum()) >= _MIN_PIN_VERTS
            mask = _expand_rings(
                adj,
                _cap_by_height(seed & near if use_near else seed, z, cap),
                rings,
                cap,
                z=z,
                eps=eps,
                allowed=(near & safe_mask) if use_near else safe_mask,
            )
        elif gtype == "SKIRT_WAIST" and loops:
            target_z = marks.get("pelvis", zmin + 0.55 * bh)
            best = int(np.argmin([abs(lz - target_z) for lz in loop_z]))
            if abs(loop_z[best] - target_z) > 0.2 * bh:
                best, fallback = int(np.argmax(loop_z)), True
            mask = _expand_rings(adj, _cap_by_height(loop_seed(best), z, cap), rings, cap, z=z, eps=eps, allowed=safe_mask)

        min_needed = min(_MIN_PIN_VERTS, cap)
        if int(mask.sum()) < min_needed:
            fallback = True
            if loops:
                best_lp = max(range(len(loops)), key=lambda i: (int(loop_seed(i).sum()) >= min_needed, loop_z[i]))
                mask = _expand_rings(
                    adj,
                    _cap_by_height(loop_seed(best_lp), z, cap),
                    rings,
                    cap,
                    z=z,
                    eps=eps,
                    allowed=safe_mask,
                )
            if int(mask.sum()) < min_needed:
                safe_idx = np.flatnonzero(safe_mask)
                if len(safe_idx) == 0:
                    raise ValueError(
                        f"No safe pin vertices outside active soft cages on '{cloth_obj.name}'; "
                        "clear rest penetration or assign pins manually."
                    )
                k = max(1, min(cap, len(safe_idx), max(min_needed, math.ceil(0.08 * n))))
                top_safe = safe_idx[np.argsort(-z[safe_idx])[:k]]
                mask = np.zeros(n, dtype=bool)
                mask[top_safe] = True

        mask = _cap_by_height(mask, z, cap)
        if active_cages:
            mask &= safe_mask
            if not np.any(mask):
                raise ValueError(
                    f"No safe pin vertices outside active soft cages on '{cloth_obj.name}'; "
                    "clear rest penetration or assign pins manually."
                )
        _ensure_single_user_editable_mesh(cloth_obj)
        set_vgroup_weights(cloth_obj, vgroup_name, mask.astype(np.float32))
        if highlight:
            _write_pin_preview(cloth_obj, mask)
    except Exception:
        _rollback_bind()
        raise
    pinned = int(mask.sum())
    return {
        "ok": True,
        "garment_type": gtype,
        "pin_vgroup": vgroup_name,
        "pinned_verts": pinned,
        "total_verts": int(n),
        "pinned_ratio": float(pinned / n),
        "expand_rings": int(rings),
        "auto_bound_armature": bool(bound),
        "fallback_used": bool(fallback),
        "cage_excluded_verts": cage_excluded,
    }


# ---------------------------------------------------------------------------
# 2. Universal object-level test motions (Action / Slot / Fake-User safe)
# ---------------------------------------------------------------------------
def _motion_target(body_obj: bpy.types.Object) -> bpy.types.Object:
    rig = _find_rig(body_obj)
    if rig is None:
        return body_obj
    while rig.parent is not None and rig.parent.type == "ARMATURE":
        rig = rig.parent
    return rig


def _smoothstep5(s: float) -> float:
    """C2-continuous quintic smoothstep (zero 1st & 2nd derivatives at s=0 and s=1)."""
    s = max(0.0, min(1.0, float(s)))
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


def _cos_ease(s: float) -> float:
    """C1-continuous raised-cosine ease (zero 1st derivative at s=0 and s=1)."""
    s = max(0.0, min(1.0, float(s)))
    return 0.5 * (1.0 - math.cos(math.pi * s))


def _motion_sample(preset: str, t: float, duration_s: float = 5.0) -> tuple[float, float, float, float]:
    t = max(0.0, min(1.0, float(t)))
    if t <= 0.0 or t >= 1.0:
        return 0.0, 0.0, 0.0, 0.0
    dur = max(1.0e-9, float(duration_s))

    if preset == "BOUNCE":
        # Duration-aware ballistic hop-land-settle cycles (ref: 3 cycles / 5.0 s -> T_cyc_ref = 5/3 s):
        # rest lead-in -> quick crouch (-0.026 m) -> 0.11 m hop -> ~1g parabolic free-fall ->
        # sharp ~1.3g C1-matched landing cushion (-0.028 m) -> smooth recovery -> stationary settle hold.
        # Scale amplitude by min(1, (T_cyc/T_cyc_ref)^2) when compressed so peak accel stays <= 1.5 g.
        t_cyc_ref = 5.0 / 3.0
        n_cycles = max(1, int(round(dur / t_cyc_ref)))
        scale_t = (dur / n_cycles) / t_cyc_ref
        amp_scale = min(1.0, scale_t * scale_t)
        u = (t * n_cycles) % 1.0
        u_c0, u_c1 = 0.03, 0.12
        u_apex = 0.28
        du_fall = 0.078
        u_touch = u_apex + du_fall  # 0.358
        du_land = du_fall * (0.058 / 0.080)  # 0.05655 -> exact C1 velocity match at u_touch
        u_bot = u_touch + du_land  # 0.41455
        u_rec = 0.56
        if u < u_c0:
            dz = 0.0
        elif u < u_c1:
            dz = -0.026 * _smoothstep5((u - u_c0) / (u_c1 - u_c0))
        elif u < u_apex:
            dz = -0.026 + 0.136 * _cos_ease((u - u_c1) / (u_apex - u_c1))
        elif u < u_touch:
            s = (u - u_apex) / du_fall
            dz = 0.110 - 0.080 * (s * s)
        elif u < u_bot:
            s = 1.0 - (u - u_touch) / du_land
            dz = -0.028 + 0.058 * (s * s)
        elif u < u_rec:
            dz = -0.028 * (1.0 - _smoothstep5((u - u_bot) / (u_rec - u_bot)))
        else:
            dz = 0.0
        return 0.0, dz * amp_scale, 0.0, 0.0

    if preset == "TWIST":
        # Duration-aware snappy C2 quintic torso twists (ref: 3 cycles / 5.0 s -> T_cyc_ref = 5/3 s):
        # snap to +36 deg + settle hold -> snap whip to -36 deg + settle hold -> smooth return to 0.
        # Produces ~0.85 g peak tangential chest accel (r=0.12 m) at 5.0 s and stays <= 0.9 g across fps/ranges.
        t_cyc_ref = 5.0 / 3.0
        n_cycles = max(1, int(round(dur / t_cyc_ref)))
        scale_t = (dur / n_cycles) / t_cyc_ref
        amp_scale = min(1.0, scale_t * scale_t)
        u = (t * n_cycles) % 1.0
        if u < 0.03:
            p = 0.0
        elif u < 0.17:
            p = _smoothstep5((u - 0.03) / 0.14)
        elif u < 0.35:
            p = 1.0
        elif u < 0.54:
            p = 1.0 - 2.0 * _smoothstep5((u - 0.35) / 0.19)
        elif u < 0.72:
            p = -1.0
        elif u < 0.87:
            p = -1.0 + _smoothstep5((u - 0.72) / 0.15)
        else:
            p = 0.0
        p *= amp_scale
        return 0.024 * p, 0.0, math.radians(3.0) * p, math.radians(36.0) * p

    # JOG: duration-aware rhythmic steps (ref: 12 steps / 5.0 s = 2.4 Hz; always even so 1.2 Hz sway
    # completes an integer number of left-right cycles), C2-windowed over 1 step at both boundaries.
    t_cyc_ref = 5.0 / 12.0
    n_steps = max(2, 2 * int(round(dur * 1.2)))
    scale_t = (dur / n_steps) / t_cyc_ref
    amp_scale = min(1.0, scale_t * scale_t)
    fade = 1.0 / float(n_steps)
    if t < fade:
        w = _smoothstep5(t / fade)
    elif t > 1.0 - fade:
        w = _smoothstep5((1.0 - t) / fade)
    else:
        w = 1.0
    ph = 2.0 * math.pi * n_steps * t
    ph_sway = math.pi * n_steps * t
    alpha = 0.10
    w_scaled = w * amp_scale
    dz = w_scaled * 0.043 * (math.sin(ph) + alpha * (math.cos(2.0 * ph) - 1.0))
    dx = w_scaled * 0.020 * math.sin(ph_sway)
    roll = w_scaled * math.radians(4.5) * math.sin(ph_sway)
    return dx, dz, roll, 0.0


def _iter_fcurves(action: bpy.types.Action):
    fcs = getattr(action, "fcurves", None)
    if fcs is not None:
        yield from fcs
        return
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                yield from bag.fcurves


def _owned_action_for_target(settings, target: bpy.types.Object) -> bpy.types.Action | None:
    if settings is None:
        return None
    if getattr(settings, "test_motion_target_obj", None) == target:
        return getattr(settings, "test_motion_owned_action", None)
    return None


def _is_exact_owned_test_action(
    act: bpy.types.Action | None,
    target: bpy.types.Object,
    settings,
) -> bool:
    """Strictly verify datablock identity against the persisted PointerProperty (copies are NEVER owned)."""
    if act is None:
        return False
    owned = _owned_action_for_target(settings, target)
    if owned is not None:
        return act == owned
    return False


def _unlink_exact_owned_test_action(
    target: bpy.types.Object,
    owned_act: bpy.types.Action | None,
) -> None:
    if owned_act is None:
        return
    ad = target.animation_data
    if ad is not None and ad.action == owned_act:
        ad.action = None
    if owned_act.users == 0:
        try:
            bpy.data.actions.remove(owned_act)
        except Exception:
            pass


def apply_test_motion(
    context: bpy.types.Context,
    body_obj: bpy.types.Object,
    *,
    preset: str = "BOUNCE",
    frame_start: int = 1,
    frame_end: int = 60,
) -> dict[str, object]:
    """Animate the character root at Object-transform level, protecting original Action & Slot via PointerProperty."""
    preset_u = str(preset).strip().upper()
    if preset_u not in ("BOUNCE", "TWIST", "JOG"):
        raise ValueError(f"Unknown test motion preset {preset!r}.")
    fs, fe = int(frame_start), int(frame_end)
    if fe <= fs:
        raise ValueError("frame_end must be greater than frame_start.")
    _require_mesh(body_obj, "body_obj")

    from .live_preview import ensure_live_preview_stopped  # noqa: PLC0415

    lp_guard = ensure_live_preview_stopped(context, reason="apply_test_motion")
    if not lp_guard.get("ok", False):
        err_detail = lp_guard.get("cleanup_errors") or lp_guard.get("error") or "unknown error"
        raise RuntimeError(f"Apply test motion blocked: failed to clean up Live Preview cleanly ({err_detail}).")

    target = _motion_target(body_obj)
    ensure_object_mode(context, [body_obj, target])
    scene = context.scene
    settings = getattr(scene, "nedo_settings", None)

    # P1-02: refuse BEFORE mutating any state if NLA Tweak Mode or readonly action blocks switching!
    ad_check = target.animation_data
    if ad_check is not None and (
        bool(getattr(ad_check, "use_tweak_mode", False))
        or bool(ad_check.is_property_readonly("action"))
    ):
        raise RuntimeError(
            f"Exit NLA Tweak Mode (or unlock animation action) on '{target.name}' before applying test motion."
        )

    # P1-01: enforce single active test motion per scene so switching characters never overwrites A's ownership!
    active_target = getattr(settings, "test_motion_target_obj", None) if settings is not None else None
    if active_target is not None and active_target != target:
        raise RuntimeError(
            f"Test motion is already active on '{active_target.name}'. "
            "Clear the existing test motion before switching characters."
        )

    prev_owned: bpy.types.Action | None = None
    first_backup_created = False
    prev_user_act: bpy.types.Action | None = None
    prev_user_fake = False
    prev_backup_raw = target.get(TEST_MOTION_BACKUP_KEY)
    prev_settings_target = getattr(settings, "test_motion_target_obj", None) if settings is not None else None
    prev_settings_orig = getattr(settings, "test_motion_orig_action", None) if settings is not None else None
    prev_settings_owned = getattr(settings, "test_motion_owned_action", None) if settings is not None else None
    orig_loc_snap = target.location.copy()
    orig_rot_mode_snap = str(target.rotation_mode)
    orig_rot_euler_snap = target.rotation_euler.copy()
    orig_rot_quat_snap = target.rotation_quaternion.copy()
    orig_rot_axis_snap = tuple(target.rotation_axis_angle)
    had_anim_data_before = target.animation_data is not None
    orig_ad_had_action = target.animation_data.action if target.animation_data is not None else None
    had_slot_api_apply = target.animation_data is not None and hasattr(target.animation_data, "action_slot")
    orig_ad_slot = getattr(target.animation_data, "action_slot", None) if had_slot_api_apply else None

    if TEST_MOTION_BACKUP_KEY in target:
        if settings is not None and active_target != target:
            raise RuntimeError(
                f"'{target.name}' carries a stale or duplicated test motion backup; refusing to overwrite."
            )
        ad_cur = target.animation_data
        cur_act = ad_cur.action if ad_cur is not None else None
        if cur_act is not None and not _is_exact_owned_test_action(cur_act, target, settings):
            raise RuntimeError(
                f"'{target.name}' is currently using non-NeDO or duplicated Action '{cur_act.name}'; "
                "refusing to overwrite user animation."
            )
        prev_owned = _owned_action_for_target(settings, target)
        orig = json.loads(str(target[TEST_MOTION_BACKUP_KEY]))
    else:
        ad = target.animation_data
        prev = ad.action if ad is not None else None
        is_user_action = prev is not None and not _is_exact_owned_test_action(prev, target, settings)
        prev_user_act = prev if is_user_action else None
        prev_user_fake = bool(prev.use_fake_user) if is_user_action else False
        prev_slot_id = ""
        prev_slot_handle: int | None = None
        if is_user_action and ad is not None and hasattr(ad, "action_slot") and ad.action_slot is not None:
            prev_slot_id = str(getattr(ad.action_slot, "identifier", "") or "")
            raw_handle = getattr(ad.action_slot, "handle", None)
            if isinstance(raw_handle, int):
                prev_slot_handle = int(raw_handle)
        rot_xyz = target.matrix_basis.to_3x3().normalized().to_euler("XYZ")
        orig = {
            "location": [float(v) for v in target.location],
            "rotation_mode": str(target.rotation_mode),
            "rotation_euler": [float(v) for v in target.rotation_euler],
            "rotation_quaternion": [float(v) for v in target.rotation_quaternion],
            "rotation_axis_angle": [float(v) for v in target.rotation_axis_angle],
            "base_euler_xyz": [float(rot_xyz.x), float(rot_xyz.y), float(rot_xyz.z)],
            "had_user_action": bool(is_user_action),
            "action": prev.name if is_user_action else "",
            "action_fake_user": prev_user_fake,
            "action_slot_identifier": prev_slot_id,
            "action_slot_handle": prev_slot_handle,
            "test_action": "",
            "scene_frame_start": int(scene.frame_start),
            "scene_frame_end": int(scene.frame_end),
            "scene_frame_current": int(scene.frame_current),
            "settings_frame_start": int(settings.frame_start) if settings is not None else int(scene.frame_start),
            "settings_frame_end": int(settings.frame_end) if settings is not None else int(scene.frame_end),
        }
        first_backup_created = True

    loc0 = Vector(orig["location"])
    rot0 = list(orig.get("base_euler_xyz", orig["rotation_euler"]))

    # P1-02: transactional Action creation, assignment & keyframing — roll back completely on any failure!
    action: bpy.types.Action | None = None
    try:
        if target.animation_data is None:
            target.animation_data_create()
        action = bpy.data.actions.new(f"{TEST_MOTION_ACTION}_{target.name}")
        action[_TEST_ACTION_OWNER_KEY] = target.name
        target.animation_data.action = action
        target.rotation_mode = "XYZ"

        span = fe - fs
        render_cfg = getattr(scene, "render", None)
        fps_num = float(getattr(render_cfg, "fps", 24) or 24)
        fps_base = float(getattr(render_cfg, "fps_base", 1.0) or 1.0)
        fps = fps_num / (fps_base if fps_base > 0.0 else 1.0)
        duration_s = span / max(fps, 1.0e-6)
        sample_fn = _motion_sample
        try:
            _sig_params = inspect.signature(sample_fn).parameters
            _dur_param = _sig_params.get("duration_s")
            _accepts_duration = (
                _dur_param is not None
                and _dur_param.kind
                in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            ) or any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in _sig_params.values()
            )
        except (TypeError, ValueError):
            _accepts_duration = False

        for f in range(fs, fe + 1):
            t_norm = (f - fs) / span
            if _accepts_duration:
                dx, dz, roll, yaw = sample_fn(preset_u, t_norm, duration_s=duration_s)
            else:
                dx, dz, roll, yaw = sample_fn(preset_u, t_norm)
            target.location = loc0 + Vector((dx, 0.0, dz))
            target.rotation_euler = (rot0[0], rot0[1] + roll, rot0[2] + yaw)
            if not target.keyframe_insert("location", frame=f) or not target.keyframe_insert("rotation_euler", frame=f):
                raise RuntimeError(f"Failed to insert test motion keyframe at frame {f}.")

        for fc in _iter_fcurves(action):
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"
            fc.update()

        # Commit backup metadata & pointers ONLY after Action + keyframes succeeded!
        if first_backup_created and prev_user_act is not None:
            prev_user_act.use_fake_user = True
        orig["test_action"] = action.name
        target[TEST_MOTION_BACKUP_KEY] = json.dumps(orig)
        if settings is not None:
            settings.test_motion_target_obj = target
            if first_backup_created:
                settings.test_motion_orig_action = prev_user_act
            settings.test_motion_owned_action = action
    except Exception:
        # Full transactional rollback so failed Apply leaves zero partial pointers, backups, or actions!
        if not had_anim_data_before and target.animation_data is not None:
            try:
                target.animation_data_clear()
            except Exception:
                pass
        elif target.animation_data is not None:
            try:
                target.animation_data.action = orig_ad_had_action
                if had_slot_api_apply and orig_ad_had_action is not None:
                    target.animation_data.action_slot = orig_ad_slot
            except Exception:
                pass
        target.rotation_mode = orig_rot_mode_snap
        target.location = orig_loc_snap
        target.rotation_euler = orig_rot_euler_snap
        target.rotation_quaternion = orig_rot_quat_snap
        target.rotation_axis_angle = orig_rot_axis_snap
        if first_backup_created and prev_user_act is not None:
            prev_user_act.use_fake_user = prev_user_fake
        if prev_backup_raw is None:
            if TEST_MOTION_BACKUP_KEY in target:
                del target[TEST_MOTION_BACKUP_KEY]
        else:
            target[TEST_MOTION_BACKUP_KEY] = prev_backup_raw
        if settings is not None:
            settings.test_motion_target_obj = prev_settings_target
            settings.test_motion_orig_action = prev_settings_orig
            settings.test_motion_owned_action = prev_settings_owned
        if action is not None and action.users == 0:
            try:
                bpy.data.actions.remove(action)
            except Exception:
                pass
        raise

    # Safe to clean up previous NeDO-owned test Action AFTER new one is committed
    if prev_owned is not None and prev_owned != action:
        _unlink_exact_owned_test_action(target, prev_owned)

    scene.frame_start, scene.frame_end = fs, fe
    try:
        scene.frame_set(fs)
    except RuntimeError:
        scene.frame_current = fs
    return {"ok": True, "target": target.name, "preset": preset_u, "action": action.name, "frame_range": [fs, fe]}


def _resolve_backed_up_action(
    settings,
    target: bpy.types.Object,
    backup_id: str,
) -> tuple[bpy.types.Action | None, str]:
    """P1-01: resolve original user Action STRICTLY via persisted PointerProperty (never match copied UUIDs!)."""
    if settings is not None and getattr(settings, "test_motion_target_obj", None) == target:
        ptr_act = getattr(settings, "test_motion_orig_action", None)
        if ptr_act is None:
            return None, "original_action_deleted"
        return ptr_act, "pointer"
    return None, "untracked_target"


def _restore_single_motion_target(context: bpy.types.Context, target: bpy.types.Object) -> tuple[bool, str]:
    raw = target.get(TEST_MOTION_BACKUP_KEY)
    if not isinstance(raw, str) or not raw.strip():
        return False, "no_backup"
    orig = json.loads(raw)
    scene = context.scene
    settings = getattr(scene, "nedo_settings", None)

    # M1: check NLA Tweak Mode / readonly action BEFORE mutating ownership pointers or transforms!
    ad_cur = target.animation_data
    if ad_cur is not None and (
        bool(getattr(ad_cur, "use_tweak_mode", False))
        or bool(ad_cur.is_property_readonly("action"))
    ):
        _log.warning(
            "Skipping Clear Test Motion on '%s': animation action is read-only or in NLA Tweak Mode.",
            target.name,
        )
        return False, "readonly_action_or_tweak_mode"

    cur_act = ad_cur.action if ad_cur is not None else None
    owned_act = _owned_action_for_target(settings, target)
    if cur_act is not None and (owned_act is None or cur_act != owned_act):
        _log.warning(
            "Skipping Clear Test Motion on '%s': currently using non-owned or duplicated Action '%s'.",
            target.name,
            cur_act.name,
        )
        return False, f"protected_user_action:{cur_act.name}"

    had_user_action = bool(orig.get("had_user_action", bool(orig.get("action", ""))))
    prev_name = str(orig.get("action", "") or "")
    prev_backup_id = str(orig.get("action_backup_id", "") or "")
    prev_act: bpy.types.Action | None = None
    match_slot = None
    if had_user_action:
        prev_act, resolve_status = _resolve_backed_up_action(settings, target, prev_backup_id)
        if prev_act is None:
            _log.warning(
                "Original Action '%s' for '%s' could not be unambiguously resolved (%s); keeping backup intact.",
                prev_name,
                target.name,
                resolve_status,
            )
            return False, f"unresolved_original_action:{resolve_status}:{prev_name}"
        # P1-02: verify original Action Slot by unique handle BEFORE unlinking test Action!
        slot_handle = orig.get("action_slot_handle")
        slot_id = str(orig.get("action_slot_identifier", "") or "")
        if hasattr(prev_act, "slots") and (slot_handle is not None or slot_id):
            if isinstance(slot_handle, int):
                match_slot = next(
                    (sl for sl in prev_act.slots if getattr(sl, "handle", None) == slot_handle),
                    None,
                )
                if match_slot is None:
                    _log.warning(
                        "Original Action Slot handle %s on '%s' no longer exists; keeping backup intact.",
                        slot_handle,
                        prev_act.name,
                    )
                    return False, f"missing_original_slot_handle:{slot_handle}"
            elif slot_id:
                match_slot = next(
                    (sl for sl in prev_act.slots if getattr(sl, "identifier", "") == slot_id),
                    None,
                )
                if match_slot is None:
                    return False, f"missing_original_slot:{slot_id}"

    # M1: transactional restore — keep owned_act pointer intact until action/slot/transform restore succeeds!
    snap_loc = target.location.copy()
    snap_rot_mode = str(target.rotation_mode)
    snap_rot_euler = target.rotation_euler.copy()
    snap_rot_quat = target.rotation_quaternion.copy()
    snap_rot_axis = tuple(target.rotation_axis_angle)
    had_slot_api = ad_cur is not None and hasattr(ad_cur, "action_slot")
    snap_cur_slot = ad_cur.action_slot if had_slot_api else None
    snap_prev_fake = bool(prev_act.use_fake_user) if prev_act is not None else False
    try:
        if prev_act is not None:
            if target.animation_data is None:
                target.animation_data_create()
            target.animation_data.action = prev_act
            if hasattr(target.animation_data, "action_slot"):
                if match_slot is not None:
                    target.animation_data.action_slot = match_slot
                elif orig.get("action_slot_handle") is None and not str(orig.get("action_slot_identifier", "") or ""):
                    target.animation_data.action_slot = None
            prev_act.use_fake_user = bool(orig.get("action_fake_user", False))
        elif target.animation_data is not None and target.animation_data.action == owned_act:
            target.animation_data.action = None

        orig_mode = str(orig.get("rotation_mode", target.rotation_mode))
        target.rotation_mode = orig_mode
        target.location = tuple(float(v) for v in orig["location"])
        if orig_mode == "QUATERNION" and "rotation_quaternion" in orig:
            target.rotation_quaternion = tuple(float(v) for v in orig["rotation_quaternion"])
        elif orig_mode == "AXIS_ANGLE" and "rotation_axis_angle" in orig:
            target.rotation_axis_angle = tuple(float(v) for v in orig["rotation_axis_angle"])
        else:
            target.rotation_euler = tuple(float(v) for v in orig["rotation_euler"])
    except Exception as exc:
        # Roll back to previous test-motion state without losing ownership pointers, slot (including None!), or fake_user!
        if prev_act is not None:
            try:
                prev_act.use_fake_user = snap_prev_fake
            except Exception:
                pass
        if target.animation_data is not None:
            try:
                target.animation_data.action = cur_act
                if had_slot_api and cur_act is not None:
                    target.animation_data.action_slot = snap_cur_slot
            except Exception:
                pass
        target.rotation_mode = snap_rot_mode
        target.location = snap_loc
        target.rotation_euler = snap_rot_euler
        target.rotation_quaternion = snap_rot_quat
        target.rotation_axis_angle = snap_rot_axis
        _log.warning("Clear Test Motion failed on '%s' (%s); preserved backup & ownership.", target.name, exc)
        return False, f"restore_failed:{exc}"

    # Commit: only clear pointers & remove owned_act AFTER restore succeeded!
    if settings is not None and getattr(settings, "test_motion_target_obj", None) == target:
        settings.test_motion_owned_action = None
        settings.test_motion_orig_action = None
        settings.test_motion_target_obj = None
    _unlink_exact_owned_test_action(target, owned_act)

    if "scene_frame_start" in orig and "scene_frame_end" in orig:
        scene.frame_start = int(orig["scene_frame_start"])
        scene.frame_end = int(orig["scene_frame_end"])
    if "scene_frame_current" in orig:
        try:
            scene.frame_set(int(orig["scene_frame_current"]))
        except RuntimeError:
            scene.frame_current = int(orig["scene_frame_current"])
    if settings is not None and "settings_frame_start" in orig and "settings_frame_end" in orig:
        settings.frame_start = int(orig["settings_frame_start"])
        settings.frame_end = int(orig["settings_frame_end"])

    del target[TEST_MOTION_BACKUP_KEY]
    return True, "restored"


def clear_test_motion(context: bpy.types.Context, body_obj: bpy.types.Object | None) -> dict[str, object]:
    """Remove the scene's tracked NeDO-owned test motion without ever touching duplicated character copies."""
    from .live_preview import ensure_live_preview_stopped  # noqa: PLC0415

    lp_guard = ensure_live_preview_stopped(context, reason="clear_test_motion")
    if not lp_guard.get("ok", False):
        err_detail = lp_guard.get("cleanup_errors") or lp_guard.get("error") or "unknown error"
        raise RuntimeError(f"Clear test motion blocked: failed to clean up Live Preview cleanly ({err_detail}).")
    settings = getattr(context.scene, "nedo_settings", None)
    active_target = getattr(settings, "test_motion_target_obj", None) if settings is not None else None
    candidates: list[bpy.types.Object] = []
    if active_target is not None:
        candidates.append(active_target)
    primary_name = active_target.name if active_target is not None else (
        _motion_target(body_obj).name if (body_obj is not None and body_obj.type == "MESH") else ""
    )

    cleared_names: list[str] = []
    skipped_reasons: dict[str, str] = {}
    for target in candidates:
        ok_t, reason = _restore_single_motion_target(context, target)
        if ok_t:
            cleared_names.append(target.name)
        elif reason != "no_backup":
            skipped_reasons[target.name] = reason

    context.view_layer.update()
    if not primary_name and cleared_names:
        primary_name = cleared_names[0]
    return {
        "ok": len(skipped_reasons) == 0,
        "target": primary_name,
        "cleared_targets": cleared_names,
        "skipped_targets": skipped_reasons,
        "restored": len(cleared_names) > 0,
    }


# ---------------------------------------------------------------------------
# 3. Safe auto-fixes
# ---------------------------------------------------------------------------
def _subtree_ptrs(obj: bpy.types.Object) -> set[int]:
    out = {obj.as_pointer()}
    stack = list(obj.children)
    while stack:
        cur = stack.pop()
        ptr = cur.as_pointer()
        if ptr not in out:
            out.add(ptr)
            stack.extend(cur.children)
    return out


def normalize_character_scale(
    context: bpy.types.Context, body_obj: bpy.types.Object, *, target_height_m: float = 1.65
) -> dict[str, object]:
    """Rescale character (body/rig + unparented registered clothes) safely without scaling unrelated scene roots."""
    _require_mesh(body_obj, "body_obj")
    ensure_object_mode(context, [body_obj])

    def height() -> float:
        zs = _world_points(context, body_obj)[:, 2]
        return float(zs.max() - zs.min()) if len(zs) else 0.0

    old_h = height()
    if old_h <= 1.0e-9:
        raise ValueError("body_obj has zero height; cannot normalize scale.")
    if _HEIGHT_OK[0] <= old_h <= _HEIGHT_OK[1]:
        factor = 1.0
    else:
        fits = [f for f in _SCALE_CANDIDATES if _HEIGHT_OK[0] <= old_h * f <= _HEIGHT_OK[1]]
        factor = min(fits, key=lambda f: abs(old_h * f - target_height_m)) if fits else target_height_m / old_h

    if factor != 1.0:
        settings = getattr(context.scene, "nedo_settings", None)
        rig = _find_rig(body_obj)
        char_objs: list[bpy.types.Object] = [o for o in (rig, body_obj) if o is not None]
        if settings is not None:
            for it in settings.cloth_items:
                if it.obj is not None:
                    char_objs.append(it.obj)
            if settings.proxy_collider is not None:
                char_objs.append(settings.proxy_collider)
            for st in settings.soft_items:
                if st.cage_obj is not None:
                    char_objs.append(st.cage_obj)
        allowed_ptrs = {o.as_pointer() for o in char_objs}
        # Expand allowed_ptrs to include children of rig/body
        if rig is not None:
            allowed_ptrs |= _subtree_ptrs(rig)
        allowed_ptrs |= _subtree_ptrs(body_obj)

        roots: dict[int, bpy.types.Object] = {}
        for o in char_objs:
            cur = o
            while cur.parent is not None and _subtree_ptrs(cur.parent).issubset(allowed_ptrs):
                cur = cur.parent
            roots[cur.as_pointer()] = cur

        # Remove any root that is already a descendant of another selected root
        final_roots: list[bpy.types.Object] = []
        root_ptrs = set(roots.keys())
        for ptr, r in roots.items():
            anc = r.parent
            covered = False
            while anc is not None:
                if anc.as_pointer() in root_ptrs:
                    covered = True
                    break
                anc = anc.parent
            if not covered:
                final_roots.append(r)

        scale_mat = Matrix.Scale(factor, 4)
        for r in final_roots:
            r.matrix_world = scale_mat @ r.matrix_world
        context.view_layer.update()

    return {"ok": True, "old_height": old_h, "new_height": height(), "scale_factor": float(factor)}


def move_pre_armature_topo_modifiers(context: bpy.types.Context, obj: bpy.types.Object) -> dict[str, object]:
    """Move safe topology-changing modifiers placed before ARMATURE to just after it.

    Refuses to auto-reorder MIRROR modifiers (which would mirror asymmetric poses incorrectly).
    """
    _require_mesh(obj, "obj")
    ensure_object_mode(context, [obj])
    arm_idx = [i for i, m in enumerate(obj.modifiers) if m.type == "ARMATURE" and m.object is not None]
    if not arm_idx:
        return {"ok": True, "moved": []}
    pre_mods = [
        m for m in list(obj.modifiers)[: arm_idx[-1]]
        if m.type in TOPOLOGY_CHANGING_MODIFIER_TYPES and (m.show_viewport or m.show_render)
    ]
    mirror_mods = [m.name for m in pre_mods if m.type == "MIRROR"]
    if mirror_mods:
        raise ValueError(
            f"MIRROR modifier(s) {mirror_mods} on '{obj.name}' cannot be safely moved after ARMATURE; "
            "apply MIRROR manually first."
        )
    names = [m.name for m in pre_mods]
    for name in reversed(names):
        last_arm = max(i for i, m in enumerate(obj.modifiers) if m.type == "ARMATURE" and m.object is not None)
        _move_modifier(context, obj, name, last_arm)
    return {"ok": True, "moved": names}


def _rebuild_proxy_only(context: bpy.types.Context, settings, body: bpy.types.Object | None) -> dict[str, object]:
    if body is None or body.type != "MESH":
        raise ValueError("Assign a Body Object first.")
    proxy = create_watertight_proxy(
        context,
        body,
        voxel_size=float(settings.proxy_voxel_size),
        recess_vgroup=str(settings.recess_vgroup or ""),
        recess_depth=float(settings.recess_depth),
        rest_frame=int(settings.frame_start),
        recess_mode=str(settings.recess_mode),
        collider_scope=str(getattr(settings, "proxy_collider_scope", "FULL_BODY") or "FULL_BODY"),
        collider_vgroup=str(getattr(settings, "proxy_collider_vgroup", "") or ""),
        collider_z_min=float(getattr(settings, "proxy_z_min", 0.0)),
        collider_z_max=float(getattr(settings, "proxy_z_max", 1.0)),
        surface_offset_m=float(getattr(settings, "proxy_surface_offset_mm", 0.0)) / 1000.0,
    )
    settings.proxy_collider = proxy
    return {"method": "create_watertight_proxy", "proxy": proxy.name}


def proxy_operator_options(op, context):
    """Explicit operator overrides win over per-cloth settings; validate before stopping preview."""
    from .api import _proxy_options
    from .operators import _is_op_prop_set
    args = _proxy_options(**{key:getattr(op, key) for key in (
        "strip_inner_shell", "sanitize_topology", "merge_distance_m", "auto_clearance_mm",
        "initial_overlap_exemption", "target_tris") if _is_op_prop_set(op, key)})
    if op.target_tris != 4500:
        args.update(_proxy_options(target_tris=op.target_tris))
    if getattr(op, "use_strict_rest_clearance", False):
        args["minimum_rest_clearance_mm"] = validate_strict_rest_clearance_mm(getattr(op, "minimum_rest_clearance_mm", 2.5))
    return {"context": context, **args}


def require_amd_overlap_compatible(inbox):
    """Re-audit the bounded A4 table before queuing the native exact-DAT guard."""
    from .deep_preflight import _load_job, _overlap_module, _bundle_overlap_rows
    cfg, arrays = _load_job(Path(inbox))
    if cfg.get("initial_overlap_exemption") is not True or "ignored_self_pairs" not in arrays:
        raise ValueError("Missing audited initial-overlap receipt; refusing AMD submission.")
    approved = _overlap_module().rows(cfg, arrays)
    if approved != _bundle_overlap_rows(arrays, cfg):
        raise ValueError("Invalid AMD initial-overlap receipt: exact rest/F0 geometry changed.")


def _clearance_repair_request(settings, code, target, requested):
    """An opt-in garment must never fall through to the old authored-mesh edit in batch repair."""
    code = str(code or "").strip().upper()
    if code == "CLOTH_CAGE_INTERSECT":
        matches = [slot for slot in getattr(settings, "cloth_items", ()) if getattr(slot, "obj", None)
                   and (not target or slot.obj.name == target)]
        prefs = [getattr(slot, "auto_clearance_mm", 0.0) for slot in matches]
        if requested is not None or any(value > 0.0 for value in prefs):
            return "CLOTH_PROXY_AUTO_CLEARANCE", requested if requested is not None else max(prefs)
    return code, requested


def preflight_proxy_refusal(context, settings, code, target="", *, allow_destructive=False, auto_clearance_mm=None):
    """Pure ownership check for UI/API entrypoints before stopping preview."""
    from .cloth_proxy import guard_owned_cloth_mutation, owned_proxy_state
    code, auto_clearance_mm = _clearance_repair_request(settings, code, target, auto_clearance_mm)
    if code == "CLOTH_PROXY_AUTO_CLEARANCE":
        from .api import _proxy_options
        mm = _proxy_options(auto_clearance_mm=auto_clearance_mm).get("auto_clearance_mm", 0.0)
        if mm <= 0.0:
            return {"ok": False, "error": "An explicit positive auto_clearance_mm is required."}
        items = [slot for slot in getattr(settings, "cloth_items", ()) if target and
                 getattr(getattr(slot, "obj", None), "name", None) == target]
        if len(items) != 1 or getattr(settings, "is_running", False):
            return {"ok": False, "error": "Select exactly one registered garment and stop the running job."}
        refusal = guard_owned_cloth_mutation(context, settings, targets=[items[0].obj])
        return {"ok": False, **refusal} if refusal else None
    if code == "CLOTH_SELF_INTERSECT":
        if allow_destructive is not True:
            return {"ok": False, "requires_confirmation": True,
                    "error": "Removing garment slots requires allow_destructive=True or UI confirmation."}
        if getattr(settings, "is_running", False):
            return {"ok": False, "error": "Finish or cancel the active solver before editing cloth slots."}
        if target:
            obj = context.scene.objects.get(str(target))
            matches = [i for i, slot in enumerate(settings.cloth_items) if obj is not None and slot.obj == obj]
            if len(matches) != 1:
                return {"ok": False, "error": "Target must be exactly one registered garment. Re-run preflight."}
            from .operators import _cloth_layout_guard
            refusal = guard_owned_cloth_mutation(context, settings, targets=[obj])
            if refusal:
                return {"ok": False, **refusal}
            msg = _cloth_layout_guard(context, settings, first_removed=matches[0])
            if msg:
                return {"ok": False, "error": msg, "recovery_op": "nedo.restore_cloth_sources"}
        return None
    if code == "CLOTH_PIN_STAB":
        slots = [slot for slot in settings.cloth_items if slot.obj is not None
                 and (not target or slot.obj.name == target)]
        if len(slots) != 1:
            return {"ok": False, "error": "Pin repair requires exactly one registered cloth item. Re-run preflight."}
    if not owned_proxy_state(context.scene):
        return None
    if code not in {"PRE_ARMATURE_TOPO_MOD", "CLOTH_NON_MANIFOLD", "CLOTH_UNRIGGED_PIN",
                    "CLOTH_CAGE_INTERSECT", "CLOTH_PIN_STAB"}:
        return None
    cloths = [it.obj for it in getattr(settings, "cloth_items", ()) if it.obj is not None]
    if target:
        obj = context.scene.objects.get(str(target))
        if obj is None:
            return {"ok": False, "error": f"Target {target!r} no longer exists in the active scene."}
        scope = [obj]
    else:
        scope = cloths
    refusal = guard_owned_cloth_mutation(context, settings, targets=scope,
        block_on_orphan_receipt=code != "PRE_ARMATURE_TOPO_MOD")
    if refusal:
        return {"ok": False, **refusal}
    return None


def apply_preflight_fix(context: bpy.types.Context, settings, code: str, target: str = "", *,
                        allow_destructive: bool = False, auto_clearance_mm=None) -> dict[str, object]:
    """Run the 1-click fix for a structured preflight issue ``code``. Refuses stale targets."""
    code_u, auto_clearance_mm = _clearance_repair_request(settings, code, target, auto_clearance_mm)
    scene = context.scene
    # P1-05: preserve exact Blender object-name whitespace (never .strip() object names!)
    target_str = str(target or "")
    target_obj: bpy.types.Object | None = None
    if target_str:
        target_obj = scene.objects.get(target_str)
        if target_obj is None:
            return {
                "ok": False,
                "code": code_u,
                "target": target_str,
                "error": f"Target '{target_str}' no longer exists in the active scene. Run Pre-Flight Check again.",
            }

    body = settings.body_object if settings is not None else None
    cloths = [it.obj for it in getattr(settings, "cloth_items", []) if it.obj is not None]
    soft_targets = [
        st.target_body_obj
        for st in getattr(settings, "soft_items", ())
        if getattr(st, "target_body_obj", None) is not None
    ]

    def _guard_proxy_mutation(scope_objs, *, block_on_orphan_receipt: bool = True) -> dict[str, object] | None:
        from .cloth_proxy import guard_owned_cloth_mutation  # noqa: PLC0415

        guard = guard_owned_cloth_mutation(
            context,
            settings,
            targets=scope_objs,
            block_on_orphan_receipt=block_on_orphan_receipt,
        )
        if not guard:
            return None
        return {
            "ok": False,
            "code": code_u,
            "target": target_str,
            "error": str(guard["error"]),
            "reason": guard["reason"],
            **({"recovery_op": guard["recovery_op"]} if guard.get("recovery_op") else {}),
            **({"affected_targets": guard["affected_targets"]} if guard.get("affected_targets") else {}),
        }

    try:
        if code_u == "CLOTH_PROXY_AUTO_CLEARANCE":
            refusal = preflight_proxy_refusal(context, settings, code_u, target_str, auto_clearance_mm=auto_clearance_mm)
            if refusal:
                return refusal
            from .api import build_cloth_sim_proxy
            return build_cloth_sim_proxy(target_str, auto_clearance_mm=auto_clearance_mm, context=context)
        if code_u == "BODY_SCALE_INVALID":
            if body is None or body.type != "MESH":
                raise ValueError("No body object available to normalize scale.")
            if target_obj is not None and target_obj != body:
                raise ValueError(
                    f"Body target changed ('{target_obj.name}' != '{body.name}'). Run Pre-Flight Check again."
                )
            res = normalize_character_scale(context, body)
        elif code_u == "PRE_ARMATURE_TOPO_MOD":
            allowed_topo = [o for o in [body, *cloths, *soft_targets] if o is not None and o.type == "MESH"]
            if target_obj is not None:
                if target_obj not in allowed_topo:
                    raise ValueError(
                        f"'{target_obj.name}' is not an active body or registered garment target. Run Pre-Flight Check again."
                    )
                blocked = _guard_proxy_mutation([target_obj], block_on_orphan_receipt=False)
                if blocked is not None:
                    return blocked
                res = move_pre_armature_topo_modifiers(context, target_obj)
            else:
                blocked = _guard_proxy_mutation(allowed_topo, block_on_orphan_receipt=False)
                if blocked is not None:
                    return blocked
                seen_p: set[int] = set()
                moved_all: list[str] = []
                for o in allowed_topo:
                    if o.as_pointer() in seen_p:
                        continue
                    seen_p.add(o.as_pointer())
                    moved_all.extend(move_pre_armature_topo_modifiers(context, o)["moved"])
                res = {"moved": moved_all}
        elif code_u == "CLOTH_NON_MANIFOLD":
            if not cloths:
                raise ValueError("No registered cloth objects to repair.")
            if target_obj is not None:
                if target_obj not in cloths:
                    raise ValueError(f"'{target_obj.name}' is not a registered cloth item.")
                blocked = _guard_proxy_mutation([target_obj])
                if blocked is not None:
                    return blocked
                _ensure_single_user_editable_mesh(target_obj)
                res = {"repaired": {target_obj.name: repair_cloth_non_manifold_edges(target_obj)}}
            else:
                blocked = _guard_proxy_mutation(cloths)
                if blocked is not None:
                    return blocked
                for o in cloths:
                    _ensure_single_user_editable_mesh(o)
                res = {"repaired": {o.name: repair_cloth_non_manifold_edges(o) for o in cloths}}
        elif code_u == "CLOTH_UNRIGGED_PIN":
            if body is None or not cloths:
                raise ValueError("Body and registered cloth objects are required.")
            cloth = target_obj if target_obj is not None else cloths[0]
            if cloth not in cloths:
                raise ValueError(f"'{cloth.name}' is not a registered cloth item.")
            blocked = _guard_proxy_mutation([cloth])
            if blocked is not None:
                return blocked
            bound = bool(ensure_cloth_armature_binding(context, body, cloth))
            if not bound:
                raise ValueError(f"Could not auto-bind '{cloth.name}' to '{body.name}' armature.")
            res = {"bound": bound}
        elif code_u in ("PROXY_MISSING", "PROXY_NOT_WATERTIGHT", "PROXY_UNBOUND", "PROXY_TARGET_MISMATCH"):
            res = _rebuild_proxy_only(context, settings, body)
        elif code_u == "FRAME_RANGE_INVALID":
            f0 = int(scene.frame_start)
            f1 = max(f0, int(scene.frame_end))
            settings.frame_start, settings.frame_end = f0, f1
            res = {"frame_range": [f0, f1]}
        elif code_u == "SOLVER_ITERATIONS_LOW":
            settings.iterations = 30
            res = {"iterations": 30}
        elif code_u == "CONTACT_RADIUS_INVALID":
            settings.body_contact_radius, settings.cloth_contact_radius = 0.002, 0.0015
            res = {"body_contact_radius": 0.002, "cloth_contact_radius": 0.0015}
        elif code_u == "AMD_REQUIRES_PER_CAGE":
            if not amd_requires_per_cage(context, settings):
                raise ValueError(tr(context, "fix_amd_per_cage_stale"))
            settings.normalization_mode = "PER_CAGE"
            res = {"normalization_mode": "PER_CAGE"}
        elif code_u == "BROADPHASE_COMPONENT_FILTER_UNSUPPORTED":
            if not broadphase_component_filter_unsupported(context, settings):
                raise ValueError(tr(context, "fix_disable_component_filter_stale"))
            settings.broadphase_component_filter = False
            res = {"broadphase_component_filter": False}
        elif code_u == "PROXY_DIVERGENCE":
            was_vp_hidden = bool(
                settings.proxy_collider is not None and getattr(settings.proxy_collider, "hide_viewport", False)
            )
            if settings.proxy_collider is not None:
                hide_helper_keep_depsgraph(context, settings.proxy_collider)
            for st in getattr(settings, "soft_items", ()):
                if st.cage_obj is not None:
                    hide_helper_keep_depsgraph(context, st.cage_obj)
            context.view_layer.update()
            if was_vp_hidden or body is None or body.type != "MESH":
                res = {"proxy_visibility_migrated": True}
            else:
                if str(getattr(settings, "recess_mode", "")) == "MONOTONIC_REMESH":
                    settings.recess_mode = "FOOTPRINT_REMESH"
                rebuilt = _rebuild_proxy_only(context, settings, body)
                if settings.proxy_collider is not None:
                    hide_helper_keep_depsgraph(context, settings.proxy_collider)
                context.view_layer.update()
                res = {"proxy_visibility_migrated": True, "rebuilt_proxy": rebuilt["proxy"]}
        elif code_u == "CLOTH_SELF_INTERSECT":
            refusal = preflight_proxy_refusal(context, settings, code_u, target_str,
                                               allow_destructive=allow_destructive)
            if refusal:
                return {"code": code_u, "target": target_str, **refusal}
            if target_obj is not None:
                from .operators import _remove_cloth_slot
                idx = next(i for i, slot in enumerate(settings.cloth_items) if slot.obj == target_obj)
                ns = len(settings.cross_stitch_items)
                _remove_cloth_slot(settings, idx)
                res = {"soft_only": False, "removed_cloth": target_str, "removed_clothes": 1,
                       "removed_cross_stitches": ns - len(settings.cross_stitch_items)}
            else:
                from .api import soft_body_only
                cleared = soft_body_only(context=context)
                res = {"soft_only": True, "removed_clothes": cleared["cleared_count"],
                       "restored_proxies": cleared.get("restored_proxies", [])}
        elif code_u == "CLOTH_CAGE_INTERSECT":
            if not cloths:
                raise ValueError("No registered cloth objects to push outward.")
            if target_obj is not None:
                if target_obj not in cloths:
                    raise ValueError(f"'{target_obj.name}' is not a registered cloth item.")
                scope_cloths = [target_obj]
            else:
                scope_cloths = list(cloths)
            blocked = _guard_proxy_mutation(scope_cloths)
            if blocked is not None:
                return blocked
            for cobj in scope_cloths:
                _ensure_single_user_editable_mesh(cobj)
            gap_m = max(0.004, float(getattr(settings, "cloth_clearance_gap_mm", 2.5)) / 1000.0)
            enforce_cloth_rest_clearance(context, settings, scope_cloths, min_gap_m=gap_m, max_iters=10)
            rep = repair_residual_cloth_cage_intersections(context, settings, scope_cloths)
            res = {"residual_repair": rep}
        elif code_u == "CLOTH_PIN_STAB":
            if body is None or not cloths:
                raise ValueError("Body and cloth objects are required to re-pin.")
            if target_obj is not None and target_obj not in cloths:
                raise ValueError(f"'{target_obj.name}' is not a registered cloth item.")
            scope_pin = [target_obj] if target_obj is not None else list(cloths)
            blocked = _guard_proxy_mutation(scope_pin)
            if blocked is not None:
                return blocked
            from .deep_preflight import is_compliant_pin_stiffness
            if sum(target_obj is None or c == target_obj for c in cloths) != 1:
                raise ValueError("Pin repair requires exactly one registered cloth item.")
            re_pinned = {}
            skipped_compliant: list[str] = []
            manual_pin_cloths: list[dict[str, str]] = []
            for slot in getattr(settings, "cloth_items", ()):
                cobj = slot.obj
                if cobj is None or cobj.type != "MESH":
                    continue
                if target_obj is not None and cobj != target_obj:
                    continue
                # Compliant spring pins (pin_stiffness > 0) are exempt from hard kinematic pin-stab.
                if is_compliant_pin_stiffness(getattr(slot, "pin_stiffness", 0.0)):
                    skipped_compliant.append(cobj.name)
                    continue
                # Never auto-pin intentionally unpinned garments or overwrite manual pin groups!
                if slot.pin_vgroup == PIN_VGROUP_DEFAULT:
                    p_res = auto_pin_garment(
                        context,
                        body,
                        cobj,
                        garment_type=str(slot.express_garment_type),
                        expand_rings=int(slot.express_pin_expand),
                        auto_bind_armature=True,
                        highlight=False,
                    )
                    slot.pin_vgroup = str(p_res.get("pin_vgroup", "") or "")
                    pr_res = prune_stabbing_auto_pins(context, settings, cobj)
                    re_pinned[cobj.name] = {"pinned": p_res["pinned_verts"], "pruned": pr_res["pruned"]}
                else:
                    manual_pin_cloths.append(
                        {"cloth": cobj.name, "pin_vgroup": str(getattr(slot, "pin_vgroup", "") or "")}
                    )
            if not re_pinned:
                if skipped_compliant and not manual_pin_cloths:
                    return {
                        "ok": True,
                        "code": code_u,
                        "target": target_str,
                        "re_pinned": {},
                        "skipped_compliant": skipped_compliant,
                        "message": (
                            "Skipped compliant-pin garment(s) (pin_stiffness > 0); "
                            "no hard kinematic pin modification needed."
                        ),
                    }
                return {
                    "ok": False,
                    "code": code_u,
                    "target": target_str,
                    "manual_only": True,
                    "manual_pin_cloths": manual_pin_cloths,
                    **({"skipped_compliant": skipped_compliant} if skipped_compliant else {}),
                    "suggestion": (
                        "Edit the manual pin vertex group to remove vertices inside soft cages, "
                        "switch to NeDO_AutoPin, or enable compliant pins (pin_stiffness > 0)."
                    ),
                    "error": (
                        "Manual pin vertex group is preserved and not auto-modified. "
                        "Adjust the manual pin group, switch to NeDO_AutoPin, or set pin_stiffness > 0."
                    ),
                }
            res = {
                "re_pinned": re_pinned,
                **({"skipped_compliant": skipped_compliant} if skipped_compliant else {}),
                **({"manual_pin_cloths": manual_pin_cloths} if manual_pin_cloths else {}),
            }
        else:
            return {"ok": False, "code": code_u, "error": f"No auto-fix available for {code_u}."}
    except Exception as exc:
        return {"ok": False, "code": code_u, "target": target_str, "error": str(exc)}
    return {"ok": True, "code": code_u, "target": target_str, **res}


def run_preflight_fix_and_recheck(
    context: bpy.types.Context,
    settings,
    code: str,
    *,
    target: str = "",
    allow_destructive: bool = False,
    auto_clearance_mm=None,
) -> dict[str, object]:
    """Shared auto-fix + re-check entry point (forces deep re-check when fixing deep issue codes)."""
    from .exporter import run_preflight_structured  # noqa: PLC0415

    code_u, auto_clearance_mm = _clearance_repair_request(settings, code, target, auto_clearance_mm)
    flags = {"allow_destructive": allow_destructive} if code_u == "CLOTH_SELF_INTERSECT" else {}
    if code_u == "CLOTH_PROXY_AUTO_CLEARANCE":
        flags["auto_clearance_mm"] = auto_clearance_mm
    fix_res = apply_preflight_fix(context, settings, code_u, target=str(target or ""), **flags)
    if not fix_res.get("ok", False):
        return {
            "ok": False,
            "fix": fix_res,
            "preflight_ok": bool(getattr(settings, "last_preflight_ok", False)),
            "issues": [],
            "error": str(fix_res.get("error", "Auto-fix failed")),
            **({"recovery_op": fix_res["recovery_op"]} if fix_res.get("recovery_op") else {}),
        }

    run_deep = (bool(getattr(settings, "deep_preflight", False)) or code_u == "CLOTH_PROXY_AUTO_CLEARANCE"
                or code_u in DEEP_PREFLIGHT_ISSUE_CODES)
    issues = run_preflight_structured(context, settings, deep=run_deep)
    n_err = sum(1 for it in issues if it.severity == "error")
    n_warn = sum(1 for it in issues if it.severity == "warning")
    ok = n_err == 0
    settings.last_preflight_ok = ok
    settings.last_preflight_summary = (
        f"OK ({n_warn} warning(s))" if ok else f"FAILED ({n_err} error(s), {n_warn} warning(s))"
    )
    settings.status_text = f"Pre-flight: {settings.last_preflight_summary}"
    return {
        "ok": True,
        "fix": fix_res,
        "preflight_ok": ok,
        "deep_rechecked": run_deep,
        "issues": [it.to_dict() for it in issues],
    }


# ---------------------------------------------------------------------------
# 4. Owned Studio Preview Camera & Fast Workbench MP4 Export
# ---------------------------------------------------------------------------
_FRAMING = {  # name: (z_lo, z_hi, margin, azimuth_deg, elevation_deg, lens_mm)
    "FULL": (0.0, 1.0, 1.15, 14.0, 5.0, 50.0),
    "UPPER": (0.42, 0.98, 1.10, 14.0, 4.0, 65.0),
    "CLOSEUP": (0.52, 0.88, 1.10, 18.0, 3.0, 85.0),
}


def _character_objects(settings) -> list[bpy.types.Object]:
    objs = [settings.body_object] + [it.obj for it in getattr(settings, "cloth_items", [])]
    return [o for o in objs if o is not None and o.type == "MESH"]


def _place(obj: bpy.types.Object, center: Vector, dist: float, azimuth_deg: float, elevation_deg: float) -> None:
    a, e = math.radians(azimuth_deg), math.radians(elevation_deg)
    obj.location = center + dist * Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    obj.rotation_mode = "XYZ"
    obj.rotation_euler = (center - obj.location).to_track_quat("-Z", "Y").to_euler()


def _find_or_create_owned_camera(scene: bpy.types.Scene, settings=None) -> bpy.types.Object:
    # P1-04: resolve preview camera strictly via persisted PointerProperty (never hijack duplicated user cameras!)
    if settings is not None:
        tracked = getattr(settings, "preview_camera_obj", None)
        if tracked is not None and tracked.type == "CAMERA" and tracked.name in scene.objects:
            return tracked
    cam_data = bpy.data.cameras.new(PREVIEW_CAMERA)
    cam_obj = bpy.data.objects.new(PREVIEW_CAMERA, cam_data)
    cam_obj[_OWNED_CAMERA_KEY] = True
    coll = next(
        (c for c in scene.collection.children if c.name == PREVIEW_STUDIO),
        None,
    )
    if coll is None:
        coll = bpy.data.collections.new(PREVIEW_STUDIO)
        scene.collection.children.link(coll)
    coll.objects.link(cam_obj)
    if settings is not None and hasattr(settings, "preview_camera_obj"):
        settings.preview_camera_obj = cam_obj
    return cam_obj


def _configure_camera_for_framing(
    context: bpy.types.Context,
    settings,
    cam_obj: bpy.types.Object,
    framing: str,
) -> str:
    key = str(framing).strip().upper()
    if key not in _FRAMING:
        raise ValueError(f"framing must be one of {tuple(_FRAMING)}, got {framing!r}.")
    objs = _character_objects(settings)
    if not objs:
        raise ValueError("Assign a Body Object first.")
    ensure_object_mode(context, objs)
    scene = context.scene
    z_lo_f, z_hi_f, margin, az, el, lens = _FRAMING[key]
    pts = np.concatenate([_world_points(context, o) for o in objs])
    if len(pts) == 0:
        raise ValueError("Character meshes have 0 vertices.")
    zmin = float(pts[:, 2].min())
    h = max(float(pts[:, 2].max()) - zmin, 1.0e-6)
    lo, hi = zmin + z_lo_f * h, zmin + z_hi_f * h
    sl = pts[(pts[:, 2] >= lo - 1e-9) & (pts[:, 2] <= hi + 1e-9)]
    bmin, bmax = (sl if len(sl) else pts).min(axis=0), (sl if len(sl) else pts).max(axis=0)
    center = Vector((float(bmin[0] + bmax[0]) / 2.0, float(bmin[1] + bmax[1]) / 2.0, (lo + hi) / 2.0))
    width = float(math.hypot(bmax[0] - bmin[0], bmax[1] - bmin[1]))

    # P1-04: protect shared or library-linked Camera datablocks before modifying lens/clip
    if getattr(cam_obj.data, "library", None) is not None:
        raise ValueError(f"Camera '{cam_obj.name}' uses library-linked data and cannot be modified.")
    if int(getattr(cam_obj.data, "users", 1)) > 1:
        cam_obj.data = cam_obj.data.copy()
    cam = cam_obj.data
    cam.type, cam.lens, cam.sensor_fit, cam.sensor_height = "PERSP", lens, "VERTICAL", 24.0
    tan_v = 12.0 / lens
    aspect = max(scene.render.resolution_x, 1) / max(scene.render.resolution_y, 1)
    dist = max((hi - lo) * margin / 2.0 / tan_v, width * margin / 2.0 / (tan_v * aspect)) + width / 2.0
    _place(cam_obj, center, dist, az, el)
    cam.clip_start, cam.clip_end = 0.05, max(100.0, dist * 10.0)
    return key


def setup_preview_camera(context: bpy.types.Context, settings, *, framing: str = "FULL") -> dict[str, object]:
    """Create/update the NeDO-owned preview camera without injecting permanent render lights."""
    scene = context.scene
    cam_obj = _find_or_create_owned_camera(scene, settings)
    key = _configure_camera_for_framing(context, settings, cam_obj, framing)
    scene.camera = cam_obj
    return {"ok": True, "camera": cam_obj.name, "framing": key}


def _is_helper(obj: bpy.types.Object, named: set[str]) -> bool:
    return obj.name in named or obj.name.startswith("NeDO_Cage_") or obj.name.endswith(("_NeDO_Proxy", "_Watertight"))


def _configure_ffmpeg(render: bpy.types.RenderSettings) -> None:
    img = render.image_settings
    if hasattr(img, "media_type"):
        img.media_type = "VIDEO"
    img.file_format = "FFMPEG"
    img.color_mode = "RGB"
    for attr, val in (
        ("format", "MPEG4"),
        ("codec", "H264"),
        ("constant_rate_factor", "MEDIUM"),
        ("ffmpeg_preset", "GOOD"),
        ("audio_codec", "NONE"),
    ):
        if hasattr(render.ffmpeg, attr):
            try:
                setattr(render.ffmpeg, attr, val)
            except (TypeError, ValueError):
                _log.debug("ffmpeg.%s=%s unsupported in this build", attr, val)


def _render_animation(context: bpy.types.Context, scene: bpy.types.Scene) -> set[str]:
    with context.temp_override(scene=scene):
        return set(bpy.ops.render.render(animation=True))


def render_preview_mp4(
    context: bpy.types.Context,
    settings,
    filepath: str | Path,
    *,
    framing: str = "FULL",
    resolution_y: int = 720,
    frame_start: int | None = None,
    frame_end: int | None = None,
    engine: str = "BLENDER_WORKBENCH",
    aspect: float = 16.0 / 9.0,
) -> dict[str, object]:
    """Render a fast Workbench preview MP4 and restore all scene render settings & helper visibility."""
    scene, r = context.scene, context.scene.render
    if settings is None or settings.body_object is None:
        raise ValueError("Assign a Body Object first.")
    from .live_preview import ensure_live_preview_stopped  # noqa: PLC0415

    lp_guard = ensure_live_preview_stopped(context, reason="render_preview_mp4")
    if not lp_guard.get("ok", False):
        err_detail = lp_guard.get("cleanup_errors") or lp_guard.get("error") or "unknown error"
        raise RuntimeError(f"Preview MP4 render blocked: failed to clean up Live Preview cleanly ({err_detail}).")
    raw_path = bpy.path.abspath(str(filepath))
    out_path = Path(raw_path).expanduser().resolve()
    if out_path.suffix.lower() != ".mp4":
        out_path = out_path.with_suffix(".mp4")

    default_fs = int(getattr(settings, "frame_start", scene.frame_start))
    default_fe = int(getattr(settings, "frame_end", scene.frame_end))
    fs = int(default_fs if frame_start is None else frame_start)
    fe = int(default_fe if frame_end is None else frame_end)
    if fe < fs:
        raise ValueError("frame_end must not be smaller than frame_start.")

    res_y = max(16, int(resolution_y)) // 2 * 2
    res_x = max(16, int(round(res_y * float(aspect) / 2.0))) * 2
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ensure_object_mode(context, _character_objects(settings))

    named = {settings.proxy_collider.name} if settings.proxy_collider is not None else set()
    named |= {it.cage_obj.name for it in settings.soft_items if it.cage_obj is not None}
    hidden: dict[bpy.types.Object, tuple[bool, bool, bool]] = {}
    for o in scene.objects:
        if _is_helper(o, named):
            try:
                hg = bool(o.hide_get(view_layer=context.view_layer))
            except Exception:
                hg = False
            hidden[o] = (bool(o.hide_render), bool(o.hide_viewport), hg)
    orig_frame = int(scene.frame_current)
    orig_subframe = float(scene.frame_subframe)
    orig_cam_before = scene.camera
    saved = [
        _snapshot(scene, ("camera", "frame_start", "frame_end", "frame_step")),
        _snapshot(
            r,
            (
                "engine",
                "resolution_x",
                "resolution_y",
                "resolution_percentage",
                "filepath",
                "film_transparent",
                "use_compositing",
                "use_sequencer",
                "use_file_extension",
            ),
        ),
        _snapshot(r.image_settings, ("media_type", "file_format", "color_mode", "color_depth")),
        _snapshot(r.ffmpeg, ("format", "codec", "constant_rate_factor", "ffmpeg_preset", "audio_codec")),
        _snapshot(scene.display.shading, ("light", "color_type")),
        _snapshot(scene.view_settings, ("view_transform",)),
    ]
    work = Path(tempfile.mkdtemp(prefix=".nedo_preview_", dir=str(out_path.parent)))
    temp_cam_obj: bpy.types.Object | None = None
    temp_cam_data: bpy.types.Camera | None = None
    saved_markers: list[tuple[object, bpy.types.Object]] = []
    try:
        for o in hidden:
            hide_helper_keep_depsgraph(context, o)
        # P1-05: temporarily unbind timeline camera markers so animation rendering stays on temp preview camera
        for mk in getattr(scene, "timeline_markers", ()):
            mk_cam = getattr(mk, "camera", None)
            if mk_cam is not None:
                saved_markers.append((mk, mk_cam))
                mk.camera = None
        try:
            r.engine = engine
        except TypeError:
            r.engine = "BLENDER_WORKBENCH"
        r.resolution_x, r.resolution_y, r.resolution_percentage = res_x, res_y, 100
        # P0-02: disable compositor so File Output nodes in user scenes NEVER overwrite production renders!
        r.film_transparent, r.use_compositing, r.use_sequencer, r.use_file_extension = False, False, False, True
        scene.display.shading.light, scene.display.shading.color_type = "STUDIO", "TEXTURE"
        scene.view_settings.view_transform = "Standard"
        scene.frame_start, scene.frame_end, scene.frame_step = fs, fe, 1

        # P1-09: render through an isolated temporary camera cleaned up unconditionally in finally
        temp_cam_data = bpy.data.cameras.new("_NeDO_TempPreviewCam")
        temp_cam_obj = bpy.data.objects.new("_NeDO_TempPreviewCam", temp_cam_data)
        scene.collection.objects.link(temp_cam_obj)
        _configure_camera_for_framing(context, settings, temp_cam_obj, framing)
        scene.camera = temp_cam_obj

        produced: Path | None = None
        cancelled = False
        try:
            _configure_ffmpeg(r)
            r.filepath = str(work / "preview")
            ret = _render_animation(context, scene)
            if "CANCELLED" in ret:
                cancelled = True
            elif "FINISHED" in ret:
                produced = next((p for p in sorted(work.glob("*.mp4")) if p.stat().st_size > 0), None)
        except Exception as exc:
            _log.info("Direct FFMPEG render failed (%s); falling back to PNG sequence + ffmpeg.", exc)

        if cancelled:
            raise RuntimeError("Preview MP4 render was cancelled by user.")

        if produced is None:
            exe = shutil.which("ffmpeg")
            if exe is None:
                raise RuntimeError("Blender's FFMPEG output failed and no `ffmpeg` executable was found.")
            if hasattr(r.image_settings, "media_type"):
                r.image_settings.media_type = "IMAGE"
            r.image_settings.file_format, r.image_settings.color_mode = "PNG", "RGB"
            r.filepath = str(work / "frame_")
            ret2 = _render_animation(context, scene)
            if "CANCELLED" in ret2:
                raise RuntimeError("Preview PNG render was cancelled by user.")
            pngs = sorted(
                work.glob("frame_*.png"),
                key=lambda p: (int(p.stem.rsplit("_", 1)[1]) if p.stem.rsplit("_", 1)[-1].lstrip("-").isdigit() else 0, p.name),
            )
            expected_frames = fe - fs + 1
            if len(pngs) < expected_frames:
                raise RuntimeError(f"Incomplete PNG render: expected {expected_frames} frames, got {len(pngs)}.")
            # Build concat list so arbitrary frame numbers (negative or >9999) encode cleanly
            fps = r.fps / max(r.fps_base, 1e-6)
            dur = 1.0 / max(fps, 1.0)
            concat_file = work / "frames.txt"
            concat_lines = []
            for p in pngs:
                escaped = p.as_posix().replace("'", "'\\''")
                concat_lines.append(f"file '{escaped}'\nduration {dur:.6f}\n")
            concat_lines.append(f"file '{pngs[-1].as_posix().replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'\n")
            concat_file.write_text("".join(concat_lines), encoding="utf-8")
            produced = work / "assembled.mp4"
            subprocess.run(
                [
                    exe,
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_file),
                    "-vsync",
                    "vfr",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "23",
                    str(produced),
                ],
                check=True,
                capture_output=True,
                timeout=600,
            )

        shutil.move(str(produced), str(out_path))
    finally:
        for o, (hide_render, hide_viewport, hide_eye) in hidden.items():
            try:
                o.hide_render = hide_render
                o.hide_viewport = hide_viewport
                o.hide_set(hide_eye, view_layer=context.view_layer)
            except (ReferenceError, RuntimeError):
                pass
        for snap in saved:
            _restore(snap)
        if temp_cam_obj is not None:
            try:
                bpy.data.objects.remove(temp_cam_obj, do_unlink=True)
            except Exception:
                pass
        if temp_cam_data is not None and temp_cam_data.users == 0:
            try:
                bpy.data.cameras.remove(temp_cam_data)
            except Exception:
                pass
        try:
            scene.frame_set(orig_frame, subframe=orig_subframe)
        except RuntimeError:
            scene.frame_current = orig_frame
        for mk, mk_cam in saved_markers:
            try:
                mk.camera = mk_cam
            except (ReferenceError, RuntimeError):
                pass
        # Re-assert exact original scene.camera after restoring frame & timeline markers
        try:
            scene.camera = orig_cam_before
        except (ReferenceError, RuntimeError):
            pass
        shutil.rmtree(work, ignore_errors=True)

    size = out_path.stat().st_size if out_path.exists() else 0
    if size <= 0:
        raise RuntimeError(f"MP4 export failed: {out_path} is missing or empty.")
    return {
        "ok": True,
        "filepath": str(out_path),
        "size_bytes": int(size),
        "frame_range": [fs, fe],
        "resolution": [res_x, res_y],
        "framing": str(framing).strip().upper(),
    }


def split_semicolon_names(raw: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in str(raw or "").split(";") if x.strip())


def parse_json_mapping(raw: str, field_name: str) -> dict | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except Exception as exc:
        raise ValueError(f"{field_name} must be valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{field_name} must be a JSON object mapping names to specs.")
    return parsed


def validate_strict_rest_clearance_mm(value) -> float:
    if isinstance(value, bool):
        raise ValueError("minimum_rest_clearance_mm must be a finite number >= 2.5.")
    try:
        mm = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("minimum_rest_clearance_mm must be a finite number >= 2.5.") from exc
    if not math.isfinite(mm) or mm < 2.5:
        raise ValueError("minimum_rest_clearance_mm must be >= 2.5.")
    return mm


def serialize_scene_follower_config(settings) -> dict[str, object]:
    """Serialize structured scene follower collections into operator-ready parameter values."""
    body_override = getattr(settings, "follower_body_override", None)
    body_name = body_override.name if body_override is not None else ""

    skin_names: list[str] = []
    for item in getattr(settings, "skin_conform_items", ()):
        obj = getattr(item, "obj", None)
        if obj is not None:
            skin_names.append(obj.name)

    rigids: dict[str, dict[str, str]] = {}
    for item in getattr(settings, "rigid_accessory_items", ()):
        obj = getattr(item, "obj", None)
        if obj is None:
            continue
        if obj.name in rigids:
            raise ValueError(f"Duplicate rigid accessory entry: '{obj.name}'.")
        raw_parent = str(getattr(item, "parent", "CLOTH") or "CLOTH").upper()
        spec: dict[str, str] = {"parent": "body" if raw_parent == "BODY" else "cloth"}
        vg = str(getattr(item, "anchor_vertex_group", "") or "").strip()
        if vg:
            spec["anchor_vertex_group"] = vg
        rigids[obj.name] = spec

    ties = list(split_semicolon_names(getattr(settings, "follower_soft_tie_names", "")))
    anchors: dict[str, list[dict[str, str]]] = {}
    for item in getattr(settings, "soft_tie_anchor_items", ()):
        tie_obj = getattr(item, "tie_obj", None)
        anchor_obj = getattr(item, "anchor_obj", None)
        if tie_obj is None and anchor_obj is None:
            continue
        if tie_obj is None or anchor_obj is None:
            raise ValueError("Each soft-tie anchor row requires both a Soft Tie mesh and an Anchor Object.")
        if tie_obj.name not in ties:
            ties.append(tie_obj.name)
        entry: dict[str, str] = {"object": anchor_obj.name}
        vg = str(getattr(item, "vertex_group", "") or "").strip()
        if vg:
            entry["vertex_group"] = vg
        anchors.setdefault(tie_obj.name, []).append(entry)

    poke_group = str(getattr(settings, "follower_anti_poke_group", "") or "").strip()
    clearance_mm = float(getattr(settings, "follower_clearance_mm", 1.5))
    local_smooth_iterations = (
        int(getattr(settings, "local_smooth_iterations", 0))
        if (bool(poke_group) and clearance_mm > 0.0)
        else 0
    )

    return {
        "body_name": body_name,
        "followers": str(getattr(settings, "follower_ring_names", "") or "").strip(),
        "soft_ties": ";".join(ties),
        "skin_conform_names": ";".join(skin_names),
        "rigid_accessories_json": json.dumps(rigids, ensure_ascii=False) if rigids else "",
        "soft_tie_anchors_json": json.dumps(anchors, ensure_ascii=False) if anchors else "",
        "poke_group": poke_group,
        "clearance_mm": clearance_mm,
        "local_smooth_iterations": local_smooth_iterations,
        "allow_visual_self_intersection": bool(getattr(settings, "follower_allow_visual_self_intersection", False)),
    }


def prepare_bind_cloth_followers_call(context, settings, target_cloth: str, op) -> tuple[tuple[str, ...], dict[str, object]]:
    """Parse and pre-validate bind_cloth_followers operator args before stopping Live Preview."""
    from . import cloth_proxy

    body_name = str(getattr(op, "body_name", "") or "").strip() or None
    rings = split_semicolon_names(getattr(op, "followers", ""))
    ties = split_semicolon_names(getattr(op, "soft_ties", ""))
    skins = split_semicolon_names(getattr(op, "skin_conform_names", ""))
    rigid_accessories = parse_json_mapping(getattr(op, "rigid_accessories_json", ""), "rigid_accessories_json")
    soft_tie_anchors = parse_json_mapping(getattr(op, "soft_tie_anchors_json", ""), "soft_tie_anchors_json")
    trim_method = str(getattr(op, "trim_method", "RING_PC2") or "RING_PC2").strip() or "RING_PC2"
    if trim_method.upper() != "RING_PC2":
        raise ValueError("Supported trim_method is RING_PC2.")
    raw_clearance = getattr(op, "clearance_mm", 1.5)
    if isinstance(raw_clearance, bool):
        raise ValueError("clearance_mm must be between 0 and 5 mm.")
    clearance = float(raw_clearance)
    if not math.isfinite(clearance) or not 0.0 <= clearance <= 5.0:
        raise ValueError("clearance_mm must be between 0 and 5 mm.")
    poke_group = str(getattr(op, "poke_group", "") or "").strip() or None
    raw_smooth = getattr(op, "local_smooth_iterations", 0)
    if type(raw_smooth) is not int or not 0 <= raw_smooth <= 1000:
        raise ValueError("local_smooth_iterations must be an integer in [0, 1000].")
    if raw_smooth > 0 and not (poke_group and clearance > 0.0):
        raise ValueError("Local smoothing requires a local anti-poke group and positive clearance.")
    _, _, norm_skins, norm_rigids, _ = cloth_proxy._normalize_frame_followers(
        rings, ties, skins, rigid_accessories
    )
    cloth_proxy._normalize_tie_anchors(soft_tie_anchors, ties, rings)
    if norm_skins or norm_rigids:
        cloth_proxy._prevalidate_frame_follower_objects(
            context, settings, target_cloth, body_name, norm_skins, norm_rigids
        )
    kwargs: dict[str, object] = {
        "context": context,
        "body_name": body_name,
        "anti_poke_group": poke_group,
        "anti_poke_through_mm": clearance,
        "trim_method": trim_method,
        "soft_tie_names": ties,
        "soft_tie_anchors": soft_tie_anchors,
        "local_smooth_iterations": raw_smooth,
        "allow_visual_self_intersection": bool(getattr(op, "allow_visual_self_intersection", False)),
    }
    if rigid_accessories is not None:
        kwargs["rigid_accessories"] = rigid_accessories
    if skins:
        kwargs["skin_conform_names"] = skins
    return rings, kwargs


def _resolve_scene_mesh(context, name: str):
    scene = getattr(context, "scene", None)
    scene_objs = getattr(scene, "objects", None) if scene is not None else None
    obj = scene_objs.get(name) if hasattr(scene_objs, "get") else None
    if obj is not None and getattr(obj, "type", None) == "MESH":
        return obj
    return None


def prefill_detected_followers_from_report(context, settings, *, open_panel: bool = True) -> tuple[str, str]:
    """Prefill structured follower lists from settings.last_report_json; returns (report_level, message)."""
    raw_report = str(getattr(settings, "last_report_json", "") or "").strip()
    if not raw_report:
        raise ValueError("No detection report found. Run Auto-Detect Character first.")
    try:
        report = json.loads(raw_report)
    except Exception as exc:
        raise ValueError(f"Could not parse detection report JSON: {exc}") from exc
    if not isinstance(report, dict):
        raise ValueError("Detection report is not a valid JSON object.")

    def rows(key):
        value = report.get(key, [])
        if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
            raise ValueError(f"Invalid detection report candidate list: {key}")
        return value

    skin_cands, rigid_cands, trim_cands, review_cands, follow_review = map(rows, (
        "skin_conform_candidates", "rigid_accessory_candidates", "follower_candidates",
        "attachment_review_candidates", "follow_review_candidates",
    ))
    def row_name(row):
        return str(row.get("name") or row.get("object_name") or "").strip()

    # Exclusions apply to the object, not just one occurrence in one list.
    all_rows = (*skin_cands, *rigid_cands, *trim_cands, *review_cands, *follow_review)
    dirty = {row_name(row) for row in all_rows if row.get("garment_role") == "EXCLUDED_DIRTY"}
    by_role = [{row_name(row) for row in group} for group in (skin_cands, rigid_cands, trim_cands)]
    conflicts = (by_role[0] & by_role[1]) | (by_role[0] & by_role[2]) | (by_role[1] & by_role[2])
    existing_skins = {
        it.obj.name for it in getattr(settings, "skin_conform_items", ()) if getattr(it, "obj", None) is not None
    }
    existing_rigids = {
        it.obj.name for it in getattr(settings, "rigid_accessory_items", ()) if getattr(it, "obj", None) is not None
    }
    existing_trims = list(split_semicolon_names(getattr(settings, "follower_ring_names", "")))
    existing_trim_set = set(existing_trims)

    added_skins = added_rigids = added_trims = 0
    dirty_names = sorted(dirty - {""})
    unverified_names = sorted({row_name(row) for row in all_rows if row.get("binding_verified") is False}
                              - dirty - {""})
    skip = dirty | conflicts | existing_skins | existing_rigids | existing_trim_set
    missing_names: list[str] = []

    for row in skin_cands:
        name = str(row.get("name") or row.get("object_name") or "").strip()
        if not name:
            continue
        if name in skip or name in existing_skins:
            continue
        obj = _resolve_scene_mesh(context, name)
        if obj is None:
            missing_names.append(name)
            continue
        slot = settings.skin_conform_items.add()
        slot.obj = obj
        existing_skins.add(name)
        added_skins += 1

    for row in rigid_cands:
        name = str(row.get("name") or row.get("object_name") or "").strip()
        if not name:
            continue
        if name in skip or name in existing_rigids:
            continue
        obj = _resolve_scene_mesh(context, name)
        if obj is None:
            missing_names.append(name)
            continue
        slot = settings.rigid_accessory_items.add()
        slot.obj = obj
        slot.parent = "BODY" if str(row.get("binding_domain") or "").lower() == "body" else "CLOTH"
        existing_rigids.add(name)
        added_rigids += 1

    for row in trim_cands:
        name = str(row.get("name") or row.get("object_name") or "").strip()
        if not name:
            continue
        if name in skip or name in existing_trim_set:
            continue
        if _resolve_scene_mesh(context, name) is None:
            missing_names.append(name)
            continue
        existing_trims.append(name)
        existing_trim_set.add(name)
        added_trims += 1

    if added_trims > 0:
        settings.follower_ring_names = ";".join(existing_trims)

    if open_panel and hasattr(settings, "show_cloth_follower_options"):
        settings.show_cloth_follower_options = True

    summary = f"skin={added_skins}, rigid={added_rigids}, trims={added_trims}"
    notes = []
    if dirty_names:
        notes.append(f"skipped EXCLUDED_DIRTY candidate(s): {', '.join(dirty_names)}")
    if conflicts:
        notes.append(f"skipped ambiguous role(s): {', '.join(sorted(conflicts))}")
    if unverified_names:
        notes.append(f"confirm parent/anchors for unverified candidate(s): {', '.join(unverified_names)}")
    if missing_names:
        notes.append(f"missing scene mesh(es): {', '.join(missing_names)}")
    if notes:
        return "WARNING", f"Prefilled followers ({summary}); " + "; ".join(notes) + "."
    return "INFO", f"Prefilled detected followers ({summary})."
