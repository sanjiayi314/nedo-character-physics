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
from .live_preview import ensure_live_preview_stopped
from .operators import _redact_secret_text, _sanitize_env_payload
from .properties import CLOTH_PRESETS, SOFT_PRESETS, _SOFT_KPA_MAX, _SOFT_KPA_MIN, _clamp_kpa, _opposite_side_name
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

__all__ = [
    "describe_capabilities",
    "apply_bake_preset",
    "restore_bake_preset",
    "measure_closeup",
    "detect_gpu_hardware",
    "install_managed_runtime",
    "cancel_managed_runtime_install",
    "get_managed_runtime_status",
    "inspect_scene",
    "smart_detect_scene", "build_cloth_sim_proxy", "bind_cloth_followers", "restore_cloth_sources",
    "set_collider_range",
    "build_soft_region",
    "setup_soft_region",
    "refine_soft_region",
    "enter_manual_selection",
    "exit_manual_selection",
    "set_helper_visibility",
    "configure_soft_item",
    "configure_solver",
    "add_cloth",
    "configure_cloth",
    "soft_body_only",
    "add_cross_stitch",
    "sync_rigid_cores",
    "sync_thin_garment",
    "setup_character",
    "run_preflight",
    "fix_preflight_issue",
    "fix_all_preflight_issues",
    "inspect_soft_cage_diagnostics",
    "export_baked_cache",
    "auto_pin_cloth",
    "apply_test_motion",
    "clear_test_motion",
    "setup_preview_camera",
    "render_preview_mp4",
    "inspect_cloth_suitability",
    "split_cloth_parts",
    "check_environment",
    "check_live_preview_env",
    "start_live_preview",
    "stop_live_preview",
    "reset_live_preview",
    "get_live_preview_status",
    "get_status",
    "get_last_report",
]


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
_PIN_MODES = ("OFF", "AUDIT", "CORRECT", "RIGID_KABSCH")
_CLOTH_PRESETS = ("COTTON", "SPANDEX", "SILK", "CUSTOM")
_TISSUE_PRESETS = ("UNIFORM", "NATURAL_SOFT", "ANATOMICAL_LAYERED", "ATHLETIC_FIRM")
_EXECUTION_MODES = ("GPUDOCK_DIRECT", "FOLDER_SYNC", "LOCAL_SOLVE")
_NORMALIZATION_MODES = ("DUAL_DOMAIN", "UNIFIED", "PER_CAGE")
_RECESS_MODES = ("MONOTONIC_REMESH", "RADIAL_NORMAL", "FOOTPRINT_REMESH")
_CLOSEUP_VOLUME_MODES = ("CAGE", "NODAL")
_MANUAL_SELECTION_PURPOSES = ("SOFT_REFINE", "SOFT_NEW", "COLLIDER")
_BODY_EDIT_PURPOSES = ("NONE", "SOFT_REFINE", "SOFT_NEW", "COLLIDER")
_BRUSH_MODES = ("ADD", "SUB")
_ENV_CHECK_TARGETS = ("ALL", "LOCAL_CUDA", "LIVE_PREVIEW", "GPUDOCK", "AMD_OPENCL")
_MATERIAL_RESTORE_ORDER = (
    "preset",
    "tissue_preset",
    "young_modulus_kpa",
    "young_modulus",
    "density",
    "tissue_surface_softness",
    "tissue_core_firmness",
    "tissue_upper_support",
    "gravity_scale",
    "pin_attachment_mode",
)

_SOLVER_DAMPING_MIN = 0.0
_SOLVER_DAMPING_MAX = 30.0
_SOLVER_POISSON_MIN = 0.05
_SOLVER_POISSON_MAX = 0.49
_SOLVER_SUBSTEPS_MIN = 1
_SOLVER_SUBSTEPS_MAX = 30
_SOLVER_ITERATIONS_MIN = 30
_SOLVER_ITERATIONS_MAX = 200
_PRE_ROLL_MIN = 0.0
_PRE_ROLL_MAX = 5.0
_FRICTION_MIN = 0.0
_FRICTION_MAX = 2.0
_CLEARANCE_GAP_MM_MIN = 0.5
_CLEARANCE_GAP_MM_MAX = 25.0
_CONTACT_RADIUS_MIN = 0.0002
_CONTACT_RADIUS_MAX = 0.02
_CLOTH_DENSITY_MIN = 0.01
_CLOTH_DENSITY_MAX = 5.0
_CLOTH_STRETCH_SCALE_MIN = 0.05
_CLOTH_STRETCH_SCALE_MAX = 1000.0
_CLOTH_BENDING_KE_MIN = 1.0e-7
_CLOTH_BENDING_KE_MAX = 1.0
_PIN_STIFFNESS_MIN = 0.0
_PIN_STIFFNESS_MAX = 1.0e6
_CLOTH_SHRINK_RATIO_MIN = 0.01
_CLOTH_SHRINK_RATIO_MAX = 1.0
_CLOTH_PRESET_RESTORE_ORDER = ("preset", "density", "stretch_scale", "bending_ke")
_BRUSH_RADIUS_MIN = 5
_BRUSH_RADIUS_MAX = 200
_BLENDER_MAXFRAME = 1_048_574
_FEATHER_RINGS_MIN = 0
_FEATHER_RINGS_MAX = 16
_BUILD_SOFT_REGION_MODES = (
    "AUTO_ALL",
    "BUST_AUTO",
    "GLUTES_AUTO",
    "ABDOMEN_AUTO",
    "THIGHS_AUTO",
    "ARMS_AUTO",
    "CUSTOM",
    "VGROUPS",
    "VERTICES",
    "VERT_INDICES",
    "SELECTION",
    "FROM_SELECTION",
    "BOUNDS",
)


def _addon_version() -> str:
    """Read plugin version from sibling blender_manifest.toml (fallback '0.9.0')."""
    manifest_path = Path(__file__).resolve().parent / "blender_manifest.toml"
    try:
        raw = manifest_path.read_text(encoding="utf-8")
        try:
            import tomllib  # noqa: PLC0415

            ver = str(tomllib.loads(raw).get("version", "") or "").strip()
            if ver:
                return ver
        except Exception:
            m = re.search(r'(?m)^\s*version\s*=\s*["\']([^"\']+)["\']', raw)
            if m:
                return m.group(1).strip()
    except OSError:
        pass
    return "0.9.0"


def _validated_enum(value: object, name: str, choices: Sequence[str]) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string in {tuple(choices)}, got {value!r}.")
    out = value.strip().upper()
    if out not in choices:
        raise ValueError(f"{name} must be one of {tuple(choices)}, got {value!r}.")
    return out


def _validated_int(
    value: object,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    out = int(value)
    if min_val is not None and out < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {out}.")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {out}.")
    return out


def _validated_float_range(
    value: object,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        if min_val is not None and max_val is not None:
            raise ValueError(f"{name} must be a finite number in [{min_val}, {max_val}], got {value!r}.")
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    out = float(value)
    if not math.isfinite(out):
        if min_val is not None and max_val is not None:
            raise ValueError(f"{name} must be finite and in [{min_val}, {max_val}], got {value!r}.")
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if min_val is not None and max_val is not None:
        if not (min_val <= out <= max_val):
            raise ValueError(f"{name} must be finite and in [{min_val}, {max_val}], got {value!r}.")
    else:
        if min_val is not None and out < min_val:
            raise ValueError(f"{name} must be finite and >= {min_val}, got {value!r}.")
        if max_val is not None and out > max_val:
            raise ValueError(f"{name} must be finite and <= {max_val}, got {value!r}.")
    return out


def _validated_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {value!r}.")
    return value


def _validated_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}.")
    return value


def _object_selected_flag(obj: object) -> bool | None:
    if obj is None:
        return None
    try:
        fn = getattr(obj, "select_get", None)
        if callable(fn):
            return bool(fn())
        if hasattr(obj, "selected") and isinstance(getattr(obj, "selected"), bool):
            return bool(getattr(obj, "selected"))
    except Exception:
        return None
    return None


def _snapshot_interaction_state(
    ctx: bpy.types.Context,
    body_obj: bpy.types.Object | None,
) -> dict[str, object]:
    """Snapshot full Blender active-object, object-selection, and interaction-mode state."""
    vl = getattr(ctx, "view_layer", None)
    vl_objs = getattr(vl, "objects", None) if vl is not None else None
    prev_active = getattr(vl_objs, "active", None) if vl_objs is not None else None
    prev_selected = list(getattr(ctx, "selected_objects", ()) or ())
    prev_ctx_mode = str(getattr(ctx, "mode", "OBJECT") or "OBJECT")
    prev_body_mode = str(getattr(body_obj, "mode", "OBJECT") or "OBJECT") if body_obj is not None else "OBJECT"
    prev_active_mode = (
        str(getattr(prev_active, "mode", "OBJECT") or "OBJECT")
        if prev_active is not None
        else prev_body_mode
    )
    return {
        "body_obj": body_obj,
        "prev_active_obj": prev_active,
        "prev_active_obj_mode": prev_active_mode,
        "prev_selected_objs": prev_selected,
        "prev_selected_ids": [_obj_identity(o) for o in prev_selected],
        "prev_selected_flags": [(_obj_identity(o), _object_selected_flag(o)) for o in prev_selected],
        "prev_body_selected": _object_selected_flag(body_obj),
        "prev_ctx_mode": prev_ctx_mode,
        "prev_body_mode": prev_body_mode,
    }


def _restore_interaction_state(
    ctx: bpy.types.Context,
    snap: dict[str, object],
    *,
    force: bool = False,
) -> bool:
    """Restore snapshotted Blender selection, active object, and interaction mode.

    Skips all mode/selection mutations when nothing changed (unless ``force=True``).
    Prefers ``prev_active_obj.mode`` (exact operator-compatible mode across all object types,
    including ``SCULPT_CURVES`` and ``EDIT_CURVES``) with fallback to ``_CONTEXT_MODE_TO_MODE_SET``.
    Never raises: returns ``False`` on any exception or incomplete post-state verification.
    """
    try:
        from .operators import _CONTEXT_MODE_TO_MODE_SET  # noqa: PLC0415

        body_obj = snap.get("body_obj")
        prev_active = snap.get("prev_active_obj")
        prev_active_mode = str(snap.get("prev_active_obj_mode", "OBJECT") or "OBJECT").strip().upper()
        prev_selected: list[object] = list(snap.get("prev_selected_objs") or ())  # type: ignore[arg-type]
        prev_selected_id_set: set[int] = set(snap.get("prev_selected_ids") or ())  # type: ignore[arg-type]
        prev_selected_flags: list[tuple[int, bool | None]] = list(snap.get("prev_selected_flags") or ())  # type: ignore[arg-type]
        prev_ctx_mode = str(snap.get("prev_ctx_mode", "OBJECT") or "OBJECT").strip().upper()
        prev_body_mode = str(snap.get("prev_body_mode", "OBJECT") or "OBJECT").strip().upper()
        prev_body_selected = snap.get("prev_body_selected")

        vl = getattr(ctx, "view_layer", None)
        vl_objs = getattr(vl, "objects", None) if vl is not None else None
        cur_active = getattr(vl_objs, "active", None) if vl_objs is not None else None
        cur_ctx_mode = str(getattr(ctx, "mode", "OBJECT") or "OBJECT").strip().upper()
        cur_body_mode = (
            str(getattr(body_obj, "mode", "OBJECT") or "OBJECT").strip().upper()
            if (body_obj is not None and _is_live_object(body_obj))
            else "OBJECT"
        )
        cur_active_mode = (
            str(getattr(cur_active, "mode", "OBJECT") or "OBJECT").strip().upper()
            if (cur_active is not None and _is_live_object(cur_active))
            else cur_body_mode
        )
        cur_selected = list(getattr(ctx, "selected_objects", ()) or ())
        cur_selected_id_set = {_obj_identity(o) for o in cur_selected if _is_live_object(o)}
        cur_body_selected = _object_selected_flag(body_obj)

        prev_active_live = _is_live_object(prev_active)
        cur_active_live = _is_live_object(cur_active)
        body_live = _is_live_object(body_obj)
        all_prev_selected_live = all(_is_live_object(o) for o in prev_selected)

        same_active = (
            (cur_active is None and prev_active is None)
            or (cur_active_live and prev_active_live and _obj_identity(cur_active) == _obj_identity(prev_active))
        )
        prev_flags_changed = any(
            (not _is_live_object(obj)) or (flag is not None and _object_selected_flag(obj) != flag)
            for obj, (_oid, flag) in zip(prev_selected, prev_selected_flags)
        )
        changed = (
            force
            or not same_active
            or (prev_active is not None and not prev_active_live)
            or (body_obj is not None and not body_live)
            or not all_prev_selected_live
            or cur_ctx_mode != prev_ctx_mode
            or cur_body_mode != prev_body_mode
            or cur_active_mode != prev_active_mode
            or cur_selected_id_set != prev_selected_id_set
            or prev_flags_changed
            or (prev_body_selected is not None and cur_body_selected != prev_body_selected)
        )
        if not changed:
            return True

        ok = True
        if (prev_active is not None and not prev_active_live) or (body_obj is not None and not body_live) or not all_prev_selected_live:
            ok = False

        # 1. Switch to OBJECT mode first so object selection & active object can always be restored cleanly
        if cur_ctx_mode != "OBJECT" or cur_body_mode != "OBJECT" or cur_active_mode != "OBJECT":
            try:
                ret_obj = bpy.ops.object.mode_set(mode="OBJECT")
                if not (isinstance(ret_obj, (set, frozenset)) and "FINISHED" in ret_obj):
                    ok = False
            except Exception:
                ok = False

        # 2. Restore object selection & active object in OBJECT mode
        has_sel_info = bool(prev_selected) or bool(cur_selected) or (prev_active is not None)
        if has_sel_info:
            for o in cur_selected:
                if _is_live_object(o) and hasattr(o, "select_set"):
                    try:
                        o.select_set(False)
                    except Exception:
                        ok = False
            if body_live and hasattr(body_obj, "select_set"):
                try:
                    body_obj.select_set(False)
                except Exception:
                    ok = False
            for o in prev_selected:
                if not _is_live_object(o):
                    ok = False
                    continue
                if hasattr(o, "select_set"):
                    try:
                        o.select_set(True)
                    except Exception:
                        ok = False
        if vl_objs is not None:
            try:
                if prev_active is None or prev_active_live:
                    vl_objs.active = prev_active
                else:
                    ok = False
            except Exception:
                ok = False

        # 3. Restore exact target mode — prefer prev_active_obj.mode (exact for ALL object types
        # including SCULPT_CURVES / EDIT_CURVES), falling back to _CONTEXT_MODE_TO_MODE_SET.
        ctx_mapped_mode = str(_CONTEXT_MODE_TO_MODE_SET.get(prev_ctx_mode, "OBJECT") or "OBJECT").strip().upper()
        if prev_active is not None:
            target_mode = prev_active_mode if prev_active_mode != "OBJECT" else ctx_mapped_mode
        else:
            target_mode = prev_body_mode if prev_body_mode != "OBJECT" else ctx_mapped_mode

        if target_mode != "OBJECT":
            if prev_active is None and body_live:
                if vl_objs is not None:
                    try:
                        vl_objs.active = body_obj
                    except Exception:
                        ok = False
                if hasattr(body_obj, "select_set"):
                    try:
                        body_obj.select_set(True)
                    except Exception:
                        ok = False
            try:
                ret = bpy.ops.object.mode_set(mode=target_mode)
                if not (isinstance(ret, (set, frozenset)) and "FINISHED" in ret):
                    ok = False
            except Exception:
                ok = False

        # 4. Complete post-state verification before returning True:
        # (a) active object matches BOTH populated (prev_active is not None) AND originally empty (prev_active is None)
        if vl_objs is not None:
            post_active = getattr(vl_objs, "active", None)
            if prev_active is None:
                if post_active is not None:
                    ok = False
            elif (
                not prev_active_live
                or not _is_live_object(post_active)
                or _obj_identity(post_active) != _obj_identity(prev_active)
            ):
                ok = False

        # (b) live restored selected-object identity set matches live prev_selected_objs
        live_prev_selected = [o for o in prev_selected if _is_live_object(o)]
        if len(live_prev_selected) != len(prev_selected):
            ok = False
        if hasattr(ctx, "selected_objects"):
            post_selected = list(getattr(ctx, "selected_objects", ()) or ())
            live_post_sel_ids = {_obj_identity(o) for o in post_selected if _is_live_object(o)}
            live_prev_sel_ids = {_obj_identity(o) for o in live_prev_selected}
            if live_post_sel_ids != live_prev_sel_ids:
                ok = False

        # (c) every live snapshotted object's selection flag matches its saved flag
        for obj, (_oid, saved_flag) in zip(prev_selected, prev_selected_flags):
            if not _is_live_object(obj):
                ok = False
                continue
            cur_flag = _object_selected_flag(obj)
            if saved_flag is not None and cur_flag != saved_flag:
                ok = False
            elif saved_flag is None and cur_flag is False:
                ok = False
        if body_live and prev_body_selected is not None:
            if _object_selected_flag(body_obj) != prev_body_selected:
                ok = False

        # (d) active object mode, live body_obj.mode (even when another object was active!), & context mode match
        if prev_active is not None:
            if not prev_active_live:
                ok = False
            else:
                post_active_mode = str(getattr(prev_active, "mode", target_mode) or target_mode).strip().upper()
                if post_active_mode != target_mode:
                    ok = False
        if body_obj is not None:
            if not body_live:
                ok = False
            else:
                post_body_mode = str(getattr(body_obj, "mode", prev_body_mode) or prev_body_mode).strip().upper()
                if post_body_mode != prev_body_mode:
                    ok = False

        if hasattr(ctx, "mode"):
            post_ctx_mode = str(getattr(ctx, "mode", "OBJECT") or "OBJECT").strip().upper()
            post_ctx_mapped = str(_CONTEXT_MODE_TO_MODE_SET.get(post_ctx_mode, post_ctx_mode) or "OBJECT").strip().upper()
            if post_ctx_mapped != target_mode and post_ctx_mode != target_mode:
                ok = False

        return ok
    except Exception:
        return False


def _snapshot_elem_select_list(elems) -> list[bool] | None:
    if elems is None:
        return None
    try:
        n = len(elems)
    except Exception:
        return None
    if n == 0:
        return []
    if hasattr(elems, "foreach_get"):
        buf = [False] * n
        try:
            elems.foreach_get("select", buf)
            return [bool(x) for x in buf]
        except Exception:
            pass
    try:
        return [bool(getattr(el, "select", False)) for el in elems]
    except Exception:
        return None


def _restore_elem_select_list(elems, saved: list[bool] | None) -> bool:
    if saved is None or elems is None:
        return False
    try:
        n = len(elems)
    except Exception:
        return False
    if n != len(saved):
        return False
    if n == 0:
        return True
    restored = False
    if hasattr(elems, "foreach_set"):
        try:
            elems.foreach_set("select", saved)
            restored = True
        except Exception:
            restored = False
    if not restored:
        try:
            for el, val in zip(elems, saved):
                el.select = bool(val)
            restored = True
        except Exception:
            return False
    return _snapshot_elem_select_list(elems) == saved


def _bm_elem_kind(elem: object, bm_types: object) -> str | None:
    vt = getattr(bm_types, "BMVert", None)
    et = getattr(bm_types, "BMEdge", None)
    ft = getattr(bm_types, "BMFace", None)
    if isinstance(vt, type) and isinstance(elem, vt):
        return "V"
    if isinstance(et, type) and isinstance(elem, et):
        return "E"
    if isinstance(ft, type) and isinstance(elem, ft):
        return "F"
    cname = type(elem).__name__.lower()
    if "vert" in cname:
        return "V"
    if "edge" in cname:
        return "E"
    if "face" in cname:
        return "F"
    return None


def _snapshot_body_mesh_selection(
    body_obj: bpy.types.Object | None,
) -> dict[str, object]:
    """Snapshot mesh selection state with explicit ``{"ok": bool, ...}`` status.

    NEVER falls back silently from an Edit-Mode BMesh snapshot failure to Object-Mode mesh data.
    """
    if not _is_live_object(body_obj):
        return {"ok": False}
    try:
        mesh = getattr(body_obj, "data", None)
        if mesh is None:
            return {"ok": False}
        if getattr(body_obj, "mode", "OBJECT") == "EDIT" and getattr(mesh, "is_editmode", False):
            import bmesh  # noqa: PLC0415

            bm = bmesh.from_edit_mesh(mesh)
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            if hasattr(bm.verts, "index_update"):
                bm.verts.index_update()
            if hasattr(bm.edges, "index_update"):
                bm.edges.index_update()
            if hasattr(bm.faces, "index_update"):
                bm.faces.index_update()
            act_face = getattr(bm.faces, "active", None)
            act_face_idx: int | None = None
            if act_face is not None:
                fi = int(act_face.index)
                if 0 <= fi < len(bm.faces):
                    act_face_idx = fi
            bm_types = getattr(bmesh, "types", None)
            sel_hist: list[tuple[str, int]] = []
            for elem in getattr(bm, "select_history", ()) or ():
                kind = _bm_elem_kind(elem, bm_types)
                if kind is None:
                    continue
                idx = int(elem.index)
                if idx >= 0:
                    sel_hist.append((kind, idx))
            return {
                "ok": True,
                "mode": "EDIT",
                "verts": [bool(v.select) for v in bm.verts],
                "edges": [bool(e.select) for e in bm.edges],
                "faces": [bool(f.select) for f in bm.faces],
                "active_face": act_face_idx,
                "select_history": sel_hist,
            }

        verts_coll = getattr(mesh, "vertices", None)
        v_sel = _snapshot_elem_select_list(verts_coll)
        if v_sel is None:
            return {"ok": False}
        has_edges = hasattr(mesh, "edges") and getattr(mesh, "edges", None) is not None
        e_sel = _snapshot_elem_select_list(mesh.edges) if has_edges else []
        if e_sel is None:
            return {"ok": False}
        has_polys = hasattr(mesh, "polygons") and getattr(mesh, "polygons", None) is not None
        p_sel = _snapshot_elem_select_list(mesh.polygons) if has_polys else []
        if p_sel is None:
            return {"ok": False}
        return {
            "ok": True,
            "mode": "OBJECT",
            "verts": v_sel,
            "edges": e_sel,
            "faces": p_sel,
            "has_edges": has_edges,
            "has_polys": has_polys,
            "active_face": None,
            "select_history": [],
        }
    except Exception:
        return {"ok": False}


def _restore_body_mesh_selection(
    body_obj: bpy.types.Object | None,
    snap: dict[str, object] | None,
) -> bool:
    if not isinstance(snap, dict) or not snap.get("ok", False):
        return False
    if not _is_live_object(body_obj):
        return False
    try:
        mesh = getattr(body_obj, "data", None)
        if mesh is None:
            return False
        v_sel = snap.get("verts")
        e_sel = snap.get("edges")
        p_sel = snap.get("faces")
        act_face_idx = snap.get("active_face")
        sel_hist = snap.get("select_history") or []
        if not isinstance(v_sel, list) or not isinstance(e_sel, list) or not isinstance(p_sel, list):
            return False
        if getattr(body_obj, "mode", "OBJECT") == "EDIT" and getattr(mesh, "is_editmode", False):
            import bmesh  # noqa: PLC0415

            ok = True
            bm = bmesh.from_edit_mesh(mesh)
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            if len(bm.verts) != len(v_sel):
                ok = False
            else:
                for v, val in zip(bm.verts, v_sel):
                    v.select = bool(val)
            if len(bm.edges) != len(e_sel):
                ok = False
            else:
                for e, val in zip(bm.edges, e_sel):
                    e.select = bool(val)
            if len(bm.faces) != len(p_sel):
                ok = False
            else:
                for f, val in zip(bm.faces, p_sel):
                    f.select = bool(val)
            if hasattr(bm.faces, "active"):
                try:
                    if act_face_idx is not None:
                        if isinstance(act_face_idx, int) and 0 <= act_face_idx < len(bm.faces):
                            bm.faces.active = bm.faces[act_face_idx]
                        else:
                            ok = False
                    else:
                        bm.faces.active = None
                except Exception:
                    ok = False
            elif act_face_idx is not None:
                ok = False
            hist = getattr(bm, "select_history", None)
            if hist is not None and hasattr(hist, "clear") and hasattr(hist, "add"):
                try:
                    hist.clear()
                    for kind, idx in sel_hist:
                        if kind == "V" and 0 <= idx < len(bm.verts):
                            hist.add(bm.verts[idx])
                        elif kind == "E" and 0 <= idx < len(bm.edges):
                            hist.add(bm.edges[idx])
                        elif kind == "F" and 0 <= idx < len(bm.faces):
                            hist.add(bm.faces[idx])
                        else:
                            ok = False
                except Exception:
                    ok = False
            elif sel_hist:
                ok = False
            try:
                bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
            except Exception:
                ok = False
            if not ok:
                return False
            post = _snapshot_body_mesh_selection(body_obj)
            return bool(post.get("ok", False)) and post == snap

        ok_p = _restore_elem_select_list(mesh.polygons, p_sel) if snap.get("has_polys", True) else True
        ok_e = _restore_elem_select_list(mesh.edges, e_sel) if snap.get("has_edges", True) else True
        ok_v = _restore_elem_select_list(getattr(mesh, "vertices", None), v_sel)
        ok_upd = True
        if hasattr(mesh, "update"):
            try:
                mesh.update()
            except Exception:
                ok_upd = False
        if not (ok_p and ok_e and ok_v and ok_upd):
            return False
        post = _snapshot_body_mesh_selection(body_obj)
        return (
            bool(post.get("ok", False))
            and post.get("verts") == v_sel
            and post.get("edges") == e_sel
            and post.get("faces") == p_sel
        )
    except Exception:
        return False


def _snapshot_slot_material_attrs(slot) -> dict[str, object]:
    """Capture all writable material/tissue attributes on a soft slot in forward dependency order."""
    snap: dict[str, object] = {}
    for attr in _MATERIAL_RESTORE_ORDER:
        if hasattr(slot, attr):
            snap[attr] = getattr(slot, attr)
    return snap


def _tag_view3d_redraw_safe() -> None:
    try:
        wm = getattr(bpy.context, "window_manager", None)
        if wm is None:
            return
        for win in getattr(wm, "windows", ()) or ():
            screen = getattr(win, "screen", None)
            if screen is None:
                continue
            for area in getattr(screen, "areas", ()) or ():
                if getattr(area, "type", "") == "VIEW_3D":
                    area.tag_redraw()
    except Exception:
        pass


def _is_live_object(obj: object) -> bool:
    if obj is None:
        return False
    try:
        return bool(getattr(obj, "name", None))
    except ReferenceError:
        return False


def _collect_helper_visibility(
    ctx: bpy.types.Context | None,
    settings,
) -> dict[str, object]:
    """Inspect current viewport visibility for soft cages and proxy collider."""
    from .express_tools import is_helper_visible  # noqa: PLC0415

    cages: list[bpy.types.Object] = []
    seen_ids: set[int] = set()
    for s_item in getattr(settings, "soft_items", ()) or ():
        cage = getattr(s_item, "cage_obj", None)
        if not _is_live_object(cage):
            continue
        try:
            key = int(cage.as_pointer())
        except Exception:
            key = id(cage)
        if key not in seen_ids:
            seen_ids.add(key)
            cages.append(cage)

    proxy_raw = getattr(settings, "proxy_collider", None)
    proxy_obj = proxy_raw if _is_live_object(proxy_raw) else None
    soft_visible = any(is_helper_visible(ctx, c) for c in cages)
    proxy_visible = is_helper_visible(ctx, proxy_obj) if proxy_obj is not None else False
    return {
        "soft_cages_visible": bool(soft_visible),
        "proxy_visible": bool(proxy_visible),
        "count_soft": len(cages),
        "has_proxy": proxy_obj is not None,
    }


def _collect_soft_families_for_status(settings) -> list[str]:
    """Return ordered unique anatomical soft-region family keys on active body_object."""
    from .operators import _iter_eligible_soft_items_for_body, _soft_region_family_key  # noqa: PLC0415

    body = getattr(settings, "body_object", None)
    families: list[str] = []
    seen: set[str] = set()
    for _idx, s_item in _iter_eligible_soft_items_for_body(settings, body):
        tvg = str(getattr(s_item, "target_vgroup", "") or "").strip()
        fam = _soft_region_family_key(tvg)
        low = fam.lower()
        if low not in seen:
            seen.add(low)
            families.append(fam)
    return families


def _parse_saved_preflight_issues(settings) -> list[dict[str, object]]:
    raw = str(getattr(settings, "last_preflight_issues_json", "") or "").strip()
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [it for it in parsed if isinstance(it, dict)]
    except Exception:
        pass
    return []


def apply_bake_preset(preset_name: str, *, context=None) -> dict[str, object]:
    """Apply the same preset transaction as the human sidebar; return its undo receipt."""
    from .bake_presets import apply_bake_preset as apply
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        result = apply(ctx, settings, preset_name)
    except Exception as exc:
        result = {"ok": False, "error": str(exc)}
    return _store_last_report(settings, {"op": "api.apply_bake_preset", **result})


def restore_bake_preset(receipt: dict, *, context=None) -> dict[str, object]:
    """Undo an explicit API apply using its receipt; reject unsafe or stale changes."""
    from .bake_presets import restore_bake_preset as restore
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        result = restore(ctx, settings, receipt)
    except Exception as exc:
        result = {"ok": False, "error": str(exc)}
    return _store_last_report(settings, {"op": "api.restore_bake_preset", **result})


def measure_closeup(*, rest_positions_m, positions_m, tet_indices, pin_indices,
                    pin_targets_m, load_frame_indices, release_frame_indices,
                    band_indices=None, lower_shoulder_indices=None,
                    upper_shoulder_indices=None, radial_unit_vectors=None,
                    surface_indices=None, axis_origin_m=None, axis_direction=None,
                    band_center_m=None, band_width_m=None, shoulder_width_m=None,
                    cloth_positions_m=None, cloth_triangles=None,
                    sample_source="user supplied", include_volume_audit=False, context=None) -> dict[str, object]:
    """Measure supplied source samples (meters), not a simulation or release verdict.

    Specify either fixed material cohorts or an axis, surface, and axial band.
    """
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        if (Path(__file__).resolve().parent / "_bundled_runtime" / "nedo_hybrid").is_dir():
            from ._bundled_runtime.nedo_hybrid import closeup_metrics
        else:
            from nedo_hybrid import closeup_metrics

        cohorts = dict(band_indices=band_indices, lower_shoulder_indices=lower_shoulder_indices,
                       upper_shoulder_indices=upper_shoulder_indices, radial_unit_vectors=radial_unit_vectors)
        automatic = dict(surface_indices=surface_indices, axis_origin_m=axis_origin_m,
                         axis_direction=axis_direction, band_center_m=band_center_m, band_width_m=band_width_m)
        if all(v is None for v in cohorts.values()):
            if any(v is None for v in automatic.values()):
                raise ValueError("Supply all axis/band inputs or all explicit material cohort inputs.")
            cohorts = closeup_metrics.select_material_cohorts(
                rest_positions_m=rest_positions_m, pin_indices=pin_indices,
                shoulder_width_m=shoulder_width_m, **automatic)
        elif any(v is None for v in cohorts.values()) or any(v is not None for v in automatic.values()) or shoulder_width_m is not None:
            raise ValueError("Specify exactly one complete material cohort input mode.")
        result = closeup_metrics.evaluate_closeup_metrics(
            rest_positions_m=rest_positions_m, positions_m=positions_m,
            tet_indices=tet_indices, pin_indices=pin_indices, pin_targets_m=pin_targets_m,
            **cohorts, load_frame_indices=load_frame_indices, release_frame_indices=release_frame_indices,
            cloth_positions_m=cloth_positions_m, cloth_triangles=cloth_triangles,
            sample_source=sample_source, include_volume_audit=include_volume_audit)
        # Evaluation completed; no physical acceptance is implied.
        result = {"ok": True, **result}
    except Exception as exc:
        result = {"ok": False, "error": str(exc)}
    return _store_last_report(settings, {"op": "api.measure_closeup", **result})


def _enum_keys_from_i18n(key: str, fallback: tuple[str, ...]) -> list[str]:
    try:
        from . import i18n  # noqa: PLC0415

        table = getattr(i18n, "_ENUMS_EN", None)
        if isinstance(table, dict) and key in table:
            return [str(item[0]) for item in table[key]]
    except Exception:
        pass
    return list(fallback)


_API_FUNCTION_CATALOG: dict[str, dict[str, object]] = {
    "apply_bake_preset": {
        "category": "offline bake",
        "purpose": "Explicitly apply an offline preset to scene controls; does not build geometry or start a bake.",
        "key_args": ["preset_name", "context"],
    },
    "restore_bake_preset": {
        "category": "offline bake",
        "purpose": "Restore the controlled fields using a successful apply receipt, with safety guards.",
        "key_args": ["receipt", "context"],
    },
    "measure_closeup": {
        "category": "diagnostics",
        "purpose": "Measure supplied sampled trajectories in meters, with explicit band, shoulder, pin and load/release samples; read-only and not a solver.",
        "key_args": ["rest_positions_m", "positions_m", "tet_indices", "pin_indices", "pin_targets_m", "load_frame_indices", "release_frame_indices", "band_indices", "lower_shoulder_indices", "upper_shoulder_indices", "radial_unit_vectors", "surface_indices", "axis_origin_m", "axis_direction", "band_center_m", "band_width_m", "shoulder_width_m", "cloth_positions_m", "cloth_triangles", "sample_source", "include_volume_audit", "context"],
    },
    "detect_gpu_hardware": {
        "category": "environment",
        "purpose": "Inspect local hardware, available uv, managed Python paths and backend recommendations; no downloads.",
        "key_args": ["base_dir", "context"],
    },
    "install_managed_runtime": {
        "category": "environment",
        "purpose": "Explicitly authorize isolated background installation; authorized=True is required, existing Python preference is preserved unless overwrite=True.",
        "key_args": ["profile", "install_root", "overwrite", "authorized", "lut_path", "context"],
    },
    "cancel_managed_runtime_install": {
        "category": "environment",
        "purpose": "Cancel only the active managed installation and clean its own incomplete state.",
        "key_args": ["context"],
    },
    "get_managed_runtime_status": {
        "category": "environment",
        "purpose": "Poll sanitized installation receipt and apply a verified path once on Blender's main thread.",
        "key_args": ["context"],
    },
    "describe_capabilities": {
        "category": "discovery",
        "purpose": "Return plugin version, all public API functions, valid enums, numeric bounds, and 4-step workflow.",
        "key_args": ["context"],
    },
    "smart_detect_scene": {"category": "scene", "purpose": "Classify garments and optionally add only SIM_CLOTH candidates.", "key_args": ["assign_clothes", "context"]},
    "build_cloth_sim_proxy": {"category": "cloth", "purpose": "Build a single-layer simulation proxy preserving pin identities; swap slots before submitting.", "key_args": ["cloth_name", "target_tris", "minimum_rest_clearance_mm", "strip_inner_shell", "sanitize_topology", "merge_distance_m", "auto_clearance_mm", "initial_overlap_exemption", "context"]},
    "bind_cloth_followers": {"category": "cloth", "purpose": "Bind the visual high garment, named ring trims or explicit body followers, without changing solver targets.", "key_args": ["proxy_or_cloth_name", "follower_names", "body_name", "anti_poke_through_mm", "anti_poke_group", "local_smooth_iterations", "trim_method", "soft_tie_names", "soft_tie_anchors", "allow_visual_self_intersection", "rigid_accessories", "skin_conform_names", "context"]},
    "restore_cloth_sources": {"category": "cloth", "purpose": "Restore source garments and remove owned visual bindings.", "key_args": ["context"]},
    "inspect_scene": {
        "category": "discovery",
        "purpose": "Inventory candidate bodies, garments, anatomical soft regions, proxy collider, and active items.",
        "key_args": ["context"],
    },
    "check_environment": {
        "category": "discovery",
        "purpose": "Non-destructively probe LOCAL_CUDA, LIVE_PREVIEW, GPUDOCK, AMD_OPENCL, or ALL runtimes.",
        "key_args": ["target", "context"],
    },
    "setup_character": {
        "category": "setup",
        "purpose": "One-call character setup: assign body, collider scope, soft cages, clothes, repair & clearance, preflight.",
        "key_args": ["body_name", "cloth_names", "soft_mode", "young_kpa", "tissue_preset", "collider_scope"],
    },
    "set_collider_range": {
        "category": "setup",
        "purpose": "Configure and optionally rebuild the watertight proxy collider scope, height bounds, offset, and recess.",
        "key_args": ["scope", "vgroup", "vert_indices", "bounds", "z_min", "z_max", "offset_mm", "rebuild"],
    },
    "build_soft_region": {
        "category": "soft_body",
        "purpose": "Build soft-body cage(s) + recessed proxy via auto-detect, VGs, vertex indices, selection, or 3D bounds.",
        "key_args": ["mode", "vgroup_l", "vgroup_r", "vert_indices", "bounds", "region_name", "young_kpa", "feather_rings"],
    },
    "setup_soft_region": {
        "category": "soft_body",
        "purpose": "Alias of build_soft_region.",
        "key_args": ["mode", "**kwargs"],
    },
    "refine_soft_region": {
        "category": "soft_body",
        "purpose": "Headless parity for refining an existing soft family: add/remove verts or bounds, mirror L/R, and rebuild cleanly.",
        "key_args": ["region_family", "add_vert_indices", "remove_vert_indices", "add_bounds", "remove_bounds", "mirror_lr", "rebuild", "young_kpa", "feather_rings"],
    },
    "enter_manual_selection": {
        "category": "manual_selection",
        "purpose": "Enter interactive body Edit-Mode selection for SOFT_REFINE, SOFT_NEW, or COLLIDER co-editing with brush settings.",
        "key_args": ["purpose", "region_family", "clear_selection", "brush_mode", "brush_radius"],
    },
    "exit_manual_selection": {
        "category": "manual_selection",
        "purpose": "Exit body Edit-Mode selection, optionally applying the selection to rebuild soft cages or collider.",
        "key_args": ["apply", "context"],
    },
    "set_helper_visibility": {
        "category": "viewport",
        "purpose": "Independently show or hide purple soft cages and cyan proxy collider without disabling depsgraph.",
        "key_args": ["soft_cages", "proxy", "context"],
    },
    "configure_soft_item": {
        "category": "soft_body",
        "purpose": "Update stiffness (kPa), density, gravity_scale, pin_attachment_mode, and layered tissue settings on one soft cage.",
        "key_args": ["soft", "young_kpa", "density", "gravity_scale", "pin_attachment_mode", "tissue_preset"],
    },
    "configure_solver": {
        "category": "solver",
        "purpose": "Strictly validate and atomically update scene-level solver, frame range, damping, friction, ground, clearance, contact, and advanced solver flags.",
        "key_args": [
            "execution_mode", "frame_start", "frame_end", "global_soft_damping", "global_poisson", "closeup_volume_bulk_pa",
            "closeup_volume_mode", "body_contact_surface_samples",
            "substeps", "iterations", "normalization_mode", "recess_mode", "soft_cache_influence",
            "draft_mode", "body_contact_radius", "cloth_contact_radius", "ground_enabled", "ground_z",
            "ground_friction", "stitch_stiffness", "pre_roll_seconds", "preroll_frames", "initial_overlap_exemption", "broadphase_pair_capacity", "broadphase_component_filter", "soft_pinch_recovery", "global_friction",
            "global_damping_rate", "use_post_release_friction", "post_release_friction",
            "post_release_frame", "cloth_clearance_gap_mm", "pin_mode", "relative_damping",
            "short_tet_contact_filter", "cage_diagnostics", "sparse_target_transfer",
            "fixed_baseline", "fixed_baseline_path", "live_preview_transport_normals",
            "keep_remote_runtime", "reuse_remote_runtime",
        ],
    },
    "add_cloth": {
        "category": "cloth",
        "purpose": "Register a garment mesh in settings.cloth_items with optional pin vertex group, release frame, and compliance.",
        "key_args": ["cloth_name", "pin_vgroup", "pin_release_frame", "pin_stiffness", "pin_axes"],
    },
    "configure_cloth": {
        "category": "cloth",
        "purpose": "Strictly validate and atomically update material preset/properties, pins, shrinkage, and seam settings on a registered cloth item.",
        "key_args": [
            "cloth_name", "pin_vgroup", "pin_release_frame", "pin_stiffness", "pin_axes",
            "preset", "density", "stretch_scale", "bending_ke", "shrink_ratio",
            "shrink_start_frame", "shrink_end_frame", "shrink_group",
            "seam_group_a", "seam_group_b", "seam_open_frame",
            "strip_inner_shell", "sanitize_topology", "merge_distance_m", "auto_clearance_mm", "target_tris",
        ],
    },
    "soft_body_only": {
        "category": "cloth",
        "purpose": "Non-destructively clear registered cloth_items (keeping garment meshes intact) for soft-body-only runs.",
        "key_args": ["context"],
    },
    "add_cross_stitch": {
        "category": "cloth",
        "purpose": "Stitch matching positive-weight vertex groups across two registered cloth meshes with optional break frame.",
        "key_args": ["cloth_a", "cloth_b", "vgroup_a", "vgroup_b", "break_frame", "stiffness"],
    },
    "auto_pin_cloth": {
        "category": "cloth",
        "purpose": "Auto-generate a garment Pin vertex group by garment category and optionally bind unrigged cloth to the rig.",
        "key_args": ["cloth_name", "garment_type", "expand_rings", "auto_bind_armature", "highlight"],
    },
    "inspect_cloth_suitability": {
        "category": "cloth",
        "purpose": "Audit garment triangle count, loose islands, and self-intersections before simulation.",
        "key_args": ["cloth_name", "max_pairs"],
    },
    "split_cloth_parts": {
        "category": "cloth",
        "purpose": "Non-destructively split disconnected garment islands into clean candidate meshes ranked by suitability.",
        "key_args": ["cloth_name", "max_parts", "min_faces"],
    },
    "sync_rigid_cores": {
        "category": "soft_body",
        "purpose": "Lock every soft cage's rigid core to one bone on both the body mesh and proxy collider.",
        "key_args": ["margin_m", "smooth_iters"],
    },
    "sync_thin_garment": {
        "category": "export",
        "purpose": "Bake a thin follower garment PC2 cache tracking the body's imported soft-body cache.",
        "key_args": ["garment_obj", "out_pc2_path", "z_min", "z_fade", "k", "side_split"],
    },
    "run_preflight": {
        "category": "validation",
        "purpose": "Run structured standard or deep pre-flight validation and return errors, warnings, and fixable issue codes.",
        "key_args": ["deep", "initial_overlap_exemption", "context"],
    },
    "fix_preflight_issue": {
        "category": "validation",
        "purpose": "Apply the automated 1-click fix for one preflight issue code + optional target and re-check.",
        "key_args": ["code", "target", "context", "allow_destructive", "auto_clearance_mm"],
    },
    "fix_all_preflight_issues": {
        "category": "validation",
        "purpose": "Iteratively apply automated fixes to all fixable preflight issues with strict cycle/retry protection.",
        "key_args": ["max_fixes", "context", "deep", "allow_destructive"],
    },
    "inspect_soft_cage_diagnostics": {
        "category": "validation",
        "purpose": "Return quantitative watertightness, front-pin, skin-weight jump, and L/R mirror symmetry metrics for soft cages.",
        "key_args": ["cage_name", "context"],
    },
    "apply_test_motion": {
        "category": "motion_preview",
        "purpose": "Apply a universal object-level BOUNCE, TWIST, or JOG test motion to the character rig or body.",
        "key_args": ["preset", "frame_start", "frame_end"],
    },
    "clear_test_motion": {
        "category": "motion_preview",
        "purpose": "Remove NeDO test motion and restore the character's original rest transform and action.",
        "key_args": ["context"],
    },
    "setup_preview_camera": {
        "category": "motion_preview",
        "purpose": "Create or reposition the owned NeDO studio preview camera (FULL, UPPER, CLOSEUP).",
        "key_args": ["framing", "context"],
    },
    "render_preview_mp4": {
        "category": "motion_preview",
        "purpose": "Render a fast Workbench H.264 preview MP4 with NeDO helper meshes hidden.",
        "key_args": ["filepath", "framing", "resolution_y", "frame_start", "frame_end"],
    },
    "export_baked_cache": {
        "category": "export",
        "purpose": "Export baked NeDO body & garment caches to Alembic (.abc) or USD (.usd/.usda/.usdc).",
        "key_args": ["filepath", "export_format", "frame_start", "frame_end", "include_uncached"],
    },
    "check_live_preview_env": {
        "category": "live_preview",
        "purpose": "Probe external Python + WebGPU adapter & shader compilation for M2 Live Preview.",
        "key_args": ["worker_python", "backend", "timeout_s"],
    },
    "start_live_preview": {
        "category": "live_preview",
        "purpose": "Start real-time interactive soft-body Live Viewport Preview on WebGPU (or mock fallback).",
        "key_args": ["worker_python", "backend", "start_modal"],
    },
    "stop_live_preview": {
        "category": "live_preview",
        "purpose": "Stop active Live Preview and restore the original character mesh cleanly with zero residue.",
        "key_args": ["reason", "context"],
    },
    "reset_live_preview": {
        "category": "live_preview",
        "purpose": "Reset active Live Preview simulation state to the current pose.",
        "key_args": ["wait_ack", "context"],
    },
    "get_live_preview_status": {
        "category": "live_preview",
        "purpose": "Return structured telemetry and state for the M2 Live Preview session.",
        "key_args": ["context"],
    },
    "get_status": {
        "category": "status",
        "purpose": "Return full scene/job status including body, proxy, soft items & families, cloth items, visibility, edit state, and preflight issues.",
        "key_args": ["context"],
    },
    "get_last_report": {
        "category": "status",
        "purpose": "Return parsed JSON report stored by the most recent NeDO API call or operator.",
        "key_args": ["context"],
    },
}


def describe_capabilities(*, context: bpy.types.Context | None = None) -> dict[str, object]:
    """Return a self-describing machine-readable catalog of NeDO API capabilities, enums, bounds, and workflow."""
    ctx = _resolve_context(context)
    scene = getattr(ctx, "scene", None) if ctx is not None else None
    settings = getattr(scene, "nedo_settings", None) if scene is not None else None
    try:
        enums: dict[str, list[str]] = {
            "auto_cage_region": _enum_keys_from_i18n(
                "auto_cage_region",
                ("BUST_AUTO", "AUTO_ALL", "GLUTES_AUTO", "ABDOMEN_AUTO", "THIGHS_AUTO", "ARMS_AUTO", "FROM_SELECTION", "CUSTOM"),
            ),
            "recess_mode": _enum_keys_from_i18n("recess_mode", _RECESS_MODES),
            "closeup_volume_mode": _enum_keys_from_i18n("closeup_volume_mode", _CLOSEUP_VOLUME_MODES),
            "soft_preset": _enum_keys_from_i18n(
                "soft_preset",
                ("FIRM_13KPA", "MEDIUM_8KPA", "SOFT_4KPA", "FIRM_15KPA", "CUSTOM", "SOFT_2KPA"),
            ),
            "auto_cage_preset": _enum_keys_from_i18n(
                "auto_cage_preset",
                ("FIRM_13KPA", "MEDIUM_8KPA", "SOFT_4KPA", "FIRM_15KPA", "CUSTOM", "SOFT_2KPA"),
            ),
            "tissue_preset": _enum_keys_from_i18n("tissue_preset", _TISSUE_PRESETS),
            "cloth_preset": _enum_keys_from_i18n("cloth_preset", _CLOTH_PRESETS),
            "express_garment_type": _enum_keys_from_i18n(
                "express_garment_type",
                ("TOP_STRAPS", "STRAPLESS", "SKIRT_WAIST", "FREE_SCARF"),
            ),
            "express_test_motion": _enum_keys_from_i18n("express_test_motion", ("BOUNCE", "TWIST", "JOG")),
            "express_camera_framing": _enum_keys_from_i18n("express_camera_framing", ("FULL", "UPPER", "CLOSEUP")),
            "proxy_collider_scope": _enum_keys_from_i18n(
                "proxy_collider_scope",
                ("FULL_BODY", "TORSO_AND_ARMS", "INCLUDE_VGROUP", "EXCLUDE_VGROUP", "HEIGHT_RANGE"),
            ),
            "bake_preset": ["STANDARD", "LONG_DANCE", "CLOSEUP_HIGH_PRECISION"],
            "managed_runtime_profile": _enum_keys_from_i18n("managed_runtime_profile", ("LIVE_PREVIEW", "LOCAL_CUDA", "LOCAL_AMD_OPENCL", "LOCAL_CPU")),
            "execution_mode": _enum_keys_from_i18n("execution_mode", _EXECUTION_MODES),
            "local_device": _enum_keys_from_i18n("local_device", ("AUTO", "CUDA", "CPU", "AMD_OPENCL")),
            "normalization_mode": _enum_keys_from_i18n("normalization_mode", _NORMALIZATION_MODES),
            "live_preview_backend": _enum_keys_from_i18n(
                "live_preview_backend",
                ("AUTO", "D3D12", "VULKAN", "METAL", "MOCK"),
            ),
            "pin_mode": _enum_keys_from_i18n("pin_mode", _PIN_MODES),
            "pin_attachment_mode": _enum_keys_from_i18n("pin_attachment_mode", _PIN_ATTACHMENT_MODES),
            "pin_axes": _enum_keys_from_i18n("pin_axes", _PIN_AXES_CHOICES),
            "build_soft_region_mode": list(_BUILD_SOFT_REGION_MODES),
            "body_edit_purpose": list(_BODY_EDIT_PURPOSES),
            "brush_mode": list(_BRUSH_MODES),
            "environment_targets": list(_ENV_CHECK_TARGETS),
        }
        bounds: dict[str, list[float | int | None]] = {
            "preroll_frames": [0, 30], "auto_clearance_mm": [0.0, 20.0],
            "broadphase_pair_capacity": [524288, 2097152],
            "merge_distance_m": [0.0, 0.001], "target_tris": [4, 2147483647],
            "kPa": [float(_SOFT_KPA_MIN), float(_SOFT_KPA_MAX)],
            "young_modulus_kpa": [float(_SOFT_KPA_MIN), float(_SOFT_KPA_MAX)],
            "damping": [float(_SOLVER_DAMPING_MIN), float(_SOLVER_DAMPING_MAX)],
            "global_soft_damping": [float(_SOLVER_DAMPING_MIN), float(_SOLVER_DAMPING_MAX)],
            "global_damping_rate": [float(_SOLVER_DAMPING_MIN), float(_SOLVER_DAMPING_MAX)],
            "poisson": [float(_SOLVER_POISSON_MIN), float(_SOLVER_POISSON_MAX)],
            "global_poisson": [float(_SOLVER_POISSON_MIN), float(_SOLVER_POISSON_MAX)],
            "closeup_volume_bulk_pa": [0.0, 1000000.0],
            "body_contact_surface_samples": [False, True],
            "density": [100.0, 5000.0],
            "cloth_density": [float(_CLOTH_DENSITY_MIN), float(_CLOTH_DENSITY_MAX)],
            "stretch_scale": [float(_CLOTH_STRETCH_SCALE_MIN), float(_CLOTH_STRETCH_SCALE_MAX)],
            "bending_ke": [float(_CLOTH_BENDING_KE_MIN), float(_CLOTH_BENDING_KE_MAX)],
            "pin_stiffness": [float(_PIN_STIFFNESS_MIN), float(_PIN_STIFFNESS_MAX)],
            "pin_release_frame": [-1, _BLENDER_MAXFRAME],
            "shrink_ratio": [float(_CLOTH_SHRINK_RATIO_MIN), float(_CLOTH_SHRINK_RATIO_MAX)],
            "shrink_start_frame": [0, _BLENDER_MAXFRAME],
            "shrink_end_frame": [0, _BLENDER_MAXFRAME],
            "seam_open_frame": [-1, _BLENDER_MAXFRAME],
            "gravity_scale": [0.0, 1.0],
            "tissue_factor": [0.0, 1.0],
            "substeps": [_SOLVER_SUBSTEPS_MIN, _SOLVER_SUBSTEPS_MAX],
            "iterations": [_SOLVER_ITERATIONS_MIN, _SOLVER_ITERATIONS_MAX],
            "pre_roll_seconds": [float(_PRE_ROLL_MIN), float(_PRE_ROLL_MAX)],
            "global_friction": [float(_FRICTION_MIN), float(_FRICTION_MAX)],
            "post_release_friction": [float(_FRICTION_MIN), float(_FRICTION_MAX)],
            "post_release_frame": [-1, _BLENDER_MAXFRAME],
            "ground_z": [None, None],
            "ground_friction": [0.0, None],
            "stitch_stiffness": [1.0, None],
            "cloth_clearance_gap_mm": [float(_CLEARANCE_GAP_MM_MIN), float(_CLEARANCE_GAP_MM_MAX)],
            "soft_cache_influence": [0.0, 1.0],
            "body_contact_radius": [_CONTACT_RADIUS_MIN, _CONTACT_RADIUS_MAX],
            "cloth_contact_radius": [_CONTACT_RADIUS_MIN, _CONTACT_RADIUS_MAX],
            "selection_brush_radius": [_BRUSH_RADIUS_MIN, _BRUSH_RADIUS_MAX],
            "feather_rings": [_FEATHER_RINGS_MIN, _FEATHER_RINGS_MAX],
            "proxy_surface_offset_mm": [-5.0, 10.0],
            "live_preview_transport_normals": [False, True],
            "frame_start": [0, _BLENDER_MAXFRAME],
            "frame_end": [1, _BLENDER_MAXFRAME],
        }
        workflow = [
            {
                "step": 1,
                "name": "Discover & Probe",
                "summary": "Inspect scene meshes, anatomical regions, and available solver/GPU runtimes.",
                "calls": ["describe_capabilities", "inspect_scene", "check_environment"],
            },
            {
                "step": 2,
                "name": "Setup & Refine",
                "summary": "Build soft cages and watertight proxy, optionally switch to soft-body-only, refine soft regions, and configure solver/stiffness.",
                "calls": [
                    "setup_character",
                    "soft_body_only",
                    "refine_soft_region",
                    "configure_soft_item",
                    "configure_solver",
                ],
            },
            {
                "step": 3,
                "name": "Validate & Diagnostics",
                "summary": "Verify cage geometry metrics quantitatively and resolve all auto-fixable pre-flight issues.",
                "calls": [
                    "inspect_soft_cage_diagnostics",
                    "run_preflight",
                    "fix_all_preflight_issues",
                    "apply_test_motion",
                ],
            },
            {
                "step": 4,
                "name": "Preview, Solve & Export",
                "summary": "Run Live Preview or full solve, inspect status/reports, render MP4 preview, and export Alembic/USD caches.",
                "calls": [
                    "start_live_preview",
                    "stop_live_preview",
                    "render_preview_mp4",
                    "export_baked_cache",
                    "get_status",
                    "get_last_report",
                ],
            },
        ]
        payload: dict[str, object] = {
            "op": "api.describe_capabilities",
            "ok": True,
            "addon_id": "blender_nedo",
            "version": _addon_version(),
            "functions": {k: dict(v) for k, v in _API_FUNCTION_CATALOG.items()},
            "enums": enums,
            "bounds": bounds,
            "workflow": workflow,
            "parameter_semantics": {"live_preview_transport_normals": {
                "type": "boolean", "default": False, "update": "cold",
                "scope": "Live Preview display normals only; no offline solve or PC2 change",
            }},
        }
        if settings is not None:
            return _store_last_report(settings, payload)
        return payload
    except Exception as exc:
        if settings is not None:
            _store_last_report(settings, {"op": "api.describe_capabilities", "ok": False, "error": str(exc)})
        raise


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
    return _validated_float_range(
        value,
        "pin_stiffness",
        min_val=_PIN_STIFFNESS_MIN,
        max_val=_PIN_STIFFNESS_MAX,
    )


def _validated_pin_axes(value: str) -> str:
    out = str(value).strip().upper()
    if out not in _PIN_AXES_CHOICES:
        raise ValueError(f"pin_axes must be one of {_PIN_AXES_CHOICES}, got {value!r}.")
    return out


def _validated_tissue_preset(value: str) -> str:
    out = str(value).strip().upper()
    if out not in _TISSUE_PRESETS:
        raise ValueError(f"tissue_preset must be one of {_TISSUE_PRESETS}, got {value!r}.")
    return out


def _validated_unit_factor(value: float, name: str) -> float:
    out = float(value)
    if not (math.isfinite(out) and 0.0 <= out <= 1.0):
        raise ValueError(f"{name} must be finite and in [0, 1], got {value!r}.")
    return out


def _validated_soft_density(value: float) -> float:
    out = float(value)
    if not (math.isfinite(out) and 100.0 <= out <= 5000.0):
        raise ValueError(f"density must be finite and in [100, 5000], got {value!r}.")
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
        isinstance(getattr(obj, "get", lambda k: None)("nedo_cloth_proxy_owner"), str)
        or name.startswith(("NeDO_", "_NeDO_LivePreview_", "Studio_", "Showcase_Cyclorama"))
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
        "brow",
        "brows",
        "eyelash",
        "eyelashes",
        "lash",
        "lashes",
        "eyeline",
        "eyeliner",
        "eyeshadow",
        "tear",
        "tears",
        "blush",
        "makeup",
        "pupil",
        "pupils",
        "iris",
        "cornea",
        "sclera",
        "lip",
        "lips",
        "teeth",
        "tooth",
        "gums",
        "jaw",
        "tongue",
        "mouth",
        "gag",
        "saliva",
        "sweat",
        "fang",
        "fangs",
        "whisker",
        "whiskers",
        "horn",
        "horns",
        "wing",
        "wings",
        "tail",
        "tails",
        "halo",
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
    "眼泪",
    "泪水",
    "泪滴",
    "眼线",
    "眼影",
    "腮红",
    "眉毛",
    "睫毛",
    "嘴唇",
    "牙齿",
    "舌头",
    "口水",
    "汗珠",
    "汗滴",
    "獠牙",
    "翅膀",
    "尾巴",
    "光环",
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


def _is_only_ring_ignored_cloth(name: str) -> bool:
    """Return True when ignore-word matching comes solely from 'ring' (rigid overlap)."""
    return (_name_tokens(name) & _IGNORE_CLOTH_WORDS == {"ring"}
            and not any(cjk in name for cjk in _IGNORE_CLOTH_CJK))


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
    try:
        return _inspect_scene_impl(ctx, scene, settings)
    except Exception as exc:
        _store_last_report(settings, {"op": "api.inspect_scene", "ok": False, "error": str(exc)})
        raise


def _guard_cloth_control_change(context, settings, targets, *, require_clean_scene=False):
    from .cloth_proxy import guard_owned_cloth_mutation
    refusal = guard_owned_cloth_mutation(
        context, settings, targets=targets, require_clean_scene=require_clean_scene
    )
    if refusal:
        raise ValueError(str(refusal["error"]))


def _require_live_preview_stopped_ok(action_label: str, guard: dict[str, object]) -> None:
    """Raise RuntimeError if ``ensure_live_preview_stopped`` failed cleanup postconditions."""
    if not guard.get("ok", False):
        err_detail = guard.get("cleanup_errors") or guard.get("error") or "unknown error"
        raise RuntimeError(f"{action_label} blocked: failed to clean up Live Preview cleanly ({err_detail}).")


def smart_detect_scene(*, assign_clothes=False, context=None):
    """Run the same smart detection/assignment as the UI and return its JSON report."""
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        assign_clothes = _validated_bool(assign_clothes, "assign_clothes")
        if assign_clothes:
            _guard_cloth_control_change(ctx, settings, None, require_clean_scene=True)
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.smart_detect_scene")
        _require_live_preview_stopped_ok("smart_detect_scene", lp_guard)
        with ctx.temp_override(scene=ctx.scene):
            outcome = bpy.ops.nedo.smart_detect_scene(assign_clothes=_validated_bool(assign_clothes, "assign_clothes"))
        result = get_last_report(context=ctx)
        if "FINISHED" not in outcome:
            raise ValueError(result.get("error", "Smart garment detection failed."))
        if isinstance(result, dict):
            result["live_preview_stopped"] = bool(lp_guard.get("was_active", False) or result.get("live_preview_stopped", False))
        return result
    except Exception as exc:
        _store_last_report(settings, {"op": "api.smart_detect_scene", "ok": False, "error": str(exc)})
        raise


_PROXY_DEFAULTS = dict(strip_inner_shell=False, sanitize_topology=False, merge_distance_m=1e-4,
                       auto_clearance_mm=0.0, target_tris=4500)


def _proxy_options(**options):
    validated = {}
    for name, val in options.items():
        if val is None:
            continue
        if name in {"strip_inner_shell", "sanitize_topology", "initial_overlap_exemption"}:
            validated[name] = _validated_bool(val, name)
        elif name == "target_tris":
            validated[name] = _validated_int(val, name, min_val=4, max_val=2147483647)
        elif name in {"merge_distance_m", "auto_clearance_mm"}:
            validated[name] = _validated_float_range(val, name, min_val=0.0,
                                                      max_val=0.001 if name == "merge_distance_m" else 20.0)
        else:
            raise ValueError(f"Unknown proxy option {name}")
    return validated


def build_cloth_sim_proxy(cloth_name, *, target_tris=None, minimum_rest_clearance_mm=None,
                          strip_inner_shell=None, sanitize_topology=None, merge_distance_m=None,
                          auto_clearance_mm=None, initial_overlap_exemption=None, context=None):
    """Build only the hidden proxy. Explicit options override registered per-garment settings."""
    from . import cloth_proxy
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        slot = next((item for item in getattr(settings, "cloth_items", ())
                     if getattr(getattr(item, "obj", None), "name", None) == cloth_name), None)
        prefs = {name: getattr(slot, name, default) for name, default in _PROXY_DEFAULTS.items()}
        # Blender stores RNA floats as float32: the valid upper endpoint 0.001
        # round-trips to 0.001000000047; do not treat that as user overshoot.
        if prefs["merge_distance_m"] == float(np.float32(0.001)):
            prefs["merge_distance_m"] = 0.001
        prefs.update(_proxy_options(target_tris=target_tris, strip_inner_shell=strip_inner_shell,
                                    sanitize_topology=sanitize_topology, merge_distance_m=merge_distance_m,
                                    auto_clearance_mm=auto_clearance_mm))
        opts = _proxy_options(**prefs)
        # Keep the original call path untouched when all preprocessing is disabled.
        opts = {key: val for key, val in opts.items()
                if key == "target_tris" or (val != _PROXY_DEFAULTS[key] and not
                   (key == "merge_distance_m" and np.float32(val) == np.float32(_PROXY_DEFAULTS[key])))}
        exemption = (getattr(settings, "initial_overlap_exemption", False) if initial_overlap_exemption is None
                     else _validated_bool(initial_overlap_exemption, "initial_overlap_exemption"))
        if exemption:
            opts["initial_overlap_exemption"] = True
        if minimum_rest_clearance_mm is not None:
            minimum_rest_clearance_mm = _validated_float_range(minimum_rest_clearance_mm, "minimum_rest_clearance_mm", min_val=2.5)
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.build_cloth_sim_proxy")
        _require_live_preview_stopped_ok("build_cloth_sim_proxy", lp_guard)
        if minimum_rest_clearance_mm is not None:
            opts["minimum_rest_clearance_mm"] = minimum_rest_clearance_mm
        result = cloth_proxy.build_cloth_sim_proxy(ctx, settings, cloth_name, **opts)
        return _store_last_report(
            settings,
            {"op": "api.build_cloth_sim_proxy", "ok": True, "live_preview_stopped": bool(lp_guard.get("was_active", False)), **result},
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.build_cloth_sim_proxy", "ok": False, "error": str(exc)})
        raise


def bind_cloth_followers(proxy_or_cloth_name, follower_names=(), *, body_name=None,
                         anti_poke_through_mm=1.5, anti_poke_group=None, trim_method="RING_PC2",
                         soft_tie_names=(), soft_tie_anchors=None, allow_visual_self_intersection=False,
                         local_smooth_iterations=0, rigid_accessories=None, skin_conform_names=(), context=None):
    """Bind visuals with optional tie anchors and local corrective smoothing.

    soft_tie_anchors maps tie names to [{object, vertex_group?}]. A positive
    local_smooth_iterations relaxes pin creases inside anti_poke_group before
    clearance and thickness. The original simulation pins remain unchanged.
    """
    from . import cloth_proxy
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        if rigid_accessories is not None or skin_conform_names != ():
            _, _, skins, rigids, _ = cloth_proxy._normalize_frame_followers(follower_names, soft_tie_names, skin_conform_names, rigid_accessories)
            cloth_proxy._prevalidate_frame_follower_objects(ctx, settings, proxy_or_cloth_name, body_name, skins, rigids)
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.bind_cloth_followers")
        _require_live_preview_stopped_ok("bind_cloth_followers", lp_guard)
        result = cloth_proxy.bind_cloth_followers(
            ctx, settings, proxy_or_cloth_name, follower_names, body_name=body_name,
            anti_poke_through_mm=anti_poke_through_mm, anti_poke_group=anti_poke_group,
            trim_method=trim_method, soft_tie_names=soft_tie_names, soft_tie_anchors=soft_tie_anchors,
            local_smooth_iterations=local_smooth_iterations,
            allow_visual_self_intersection=allow_visual_self_intersection,
            **({"rigid_accessories":rigid_accessories} if rigid_accessories is not None else {}),
            **({"skin_conform_names":skin_conform_names} if skin_conform_names else {}))
        return _store_last_report(
            settings,
            {"op": "api.bind_cloth_followers", "ok": True, "live_preview_stopped": bool(lp_guard.get("was_active", False)), **result},
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.bind_cloth_followers", "ok": False, "error": str(exc)})
        raise


def restore_cloth_sources(*, context=None):
    from .cloth_proxy import clear_owned_cloth_followers
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.restore_cloth_sources")
        _require_live_preview_stopped_ok("restore_cloth_sources", lp_guard)
        result = clear_owned_cloth_followers(ctx, settings)
        return _store_last_report(
            settings,
            {"op": "api.restore_cloth_sources", "ok": True, "live_preview_stopped": bool(lp_guard.get("was_active", False)), "result": result},
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.restore_cloth_sources", "ok": False, "error": str(exc)})
        raise


def _inspect_scene_impl(ctx: bpy.types.Context, scene, settings) -> dict[str, object]:

    from .garment_roles import authored_secondary_role, classify_scene_rows, garment_name_head, may_be_automatic_body
    raw_items: list[tuple[bpy.types.Object, dict[str, object], bool, bool, bool]] = []
    for obj in scene.objects:
        if obj.type != "MESH" or _is_helper_mesh(obj) or obj.data is None:
            continue
        nv = len(obj.data.vertices)
        nf = len(obj.data.polygons)
        head = garment_name_head(obj.name)
        authored_role = authored_secondary_role(obj)
        if (nv < 24 and not head and authored_role is None) or nf == 0:
            continue
        b_edges, nm_edges, _ = inspect_mesh_manifold(obj.data)
        has_arm = any(m.type == "ARMATURE" and m.object is not None for m in obj.modifiers)
        z0, z1, height = _world_z_span(obj)
        tokens = _name_tokens(obj.name)
        low_name = obj.name.lower()
        is_cloth_name = (
            head == "main"
            or bool(tokens & _CLOTH_WORDS)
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
        body_candidates = [it for it in raw_items if may_be_automatic_body(it[0])]
        if body_candidates:
            body_ranked = sorted(
                body_candidates,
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
        if authored_secondary_role(obj) is not None:
            continue
        if is_ignored_cloth and not is_cloth_name:
            continue
        if is_body_name and not is_cloth_name:
            if may_be_automatic_body(obj):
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
        elif may_be_automatic_body(obj):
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
                "tissue_preset": str(getattr(item, "tissue_preset", "UNIFORM")),
                "tissue_surface_softness": round(float(getattr(item, "tissue_surface_softness", 0.60)), 3),
                "tissue_core_firmness": round(float(getattr(item, "tissue_core_firmness", 0.55)), 3),
                "tissue_upper_support": round(float(getattr(item, "tissue_upper_support", 0.35)), 3),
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
        "closeup_volume_bulk_pa": float(getattr(settings, "closeup_volume_bulk_pa", 0.0)),
        "closeup_volume_mode": str(getattr(settings, "closeup_volume_mode", "CAGE")),
        "body_contact_surface_samples": bool(getattr(settings, "body_contact_surface_samples", False)),
        "active_body": active_body.name if active_body else None,
        "detected_soft_regions": detected_soft_regions,
        "proxy": proxy_info,
        "soft_items": soft_items,
        "cloth_items": cloth_items,
        "candidate_bodies": candidate_bodies,
        "candidate_clothes": candidate_clothes,
        **classify_scene_rows(raw_items, primary_body, candidate_clothes, context=ctx, settings=settings),
    }
    return _store_last_report(settings, {"op": "api.inspect_scene", "ok": True, **result})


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
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.set_collider_range")
        _require_live_preview_stopped_ok("set_collider_range", lp_guard)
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
                "live_preview_stopped": bool(lp_guard.get("was_active", False)),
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
    feather_rings: int | None = None,
    young_kpa: float | None = None,
    gravity_scale: float | None = None,
    pin_attachment_mode: str | None = None,
    tissue_preset: str | None = None,
    tissue_surface_softness: float | None = None,
    tissue_core_firmness: float | None = None,
    tissue_upper_support: float | None = None,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Build soft-body cage(s) + cumulative recessed proxy via auto-detect, VGs, indices, or 3D bounds.

    ``gravity_scale`` (0.0-1.0, ``0.0`` = zero rest sag), ``pin_attachment_mode``
    (``AUTO`` / ``TRIANGLE`` / ``RIGID_KABSCH``), and v0.7.0 ``tissue_*`` parameters are
    applied to every soft item built by this call.
    """
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    restore_warning: str | None = None
    try:
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.build_soft_region")
        _require_live_preview_stopped_ok("build_soft_region", lp_guard)
        # 1. Validate EVERY input strictly BEFORE mutating settings or scene mode
        auto_split_v = _validated_bool(auto_split_lr, "auto_split_lr")
        if not isinstance(region_name, str):
            raise ValueError(f"region_name must be a string, got {region_name!r}.")
        if not isinstance(vgroup_l, str):
            raise ValueError(f"vgroup_l must be a string, got {vgroup_l!r}.")
        if not isinstance(vgroup_r, str):
            raise ValueError(f"vgroup_r must be a string, got {vgroup_r!r}.")
        feather_v = (
            _validated_int(feather_rings, "feather_rings", min_val=_FEATHER_RINGS_MIN, max_val=_FEATHER_RINGS_MAX)
            if feather_rings is not None
            else None
        )
        gravity_v = _validated_gravity_scale(gravity_scale) if gravity_scale is not None else None
        attach_v = _validated_pin_attachment_mode(pin_attachment_mode) if pin_attachment_mode is not None else None
        tissue_preset_v = _validated_tissue_preset(tissue_preset) if tissue_preset is not None else None
        surf_v = (
            _validated_unit_factor(tissue_surface_softness, "tissue_surface_softness")
            if tissue_surface_softness is not None
            else None
        )
        core_v = (
            _validated_unit_factor(tissue_core_firmness, "tissue_core_firmness")
            if tissue_core_firmness is not None
            else None
        )
        upper_v = (
            _validated_unit_factor(tissue_upper_support, "tissue_upper_support")
            if tissue_upper_support is not None
            else None
        )
        mode_u = _validated_enum(
            "AUTO_ALL" if mode is None else mode,
            "mode",
            _BUILD_SOFT_REGION_MODES,
        )
        clamped_kpa: float | None = None
        if young_kpa is not None:
            if not _is_numeric_scalar(young_kpa) or not math.isfinite(float(young_kpa)):
                raise ValueError(f"young_kpa must be a finite number, got {young_kpa!r}.")
            clamped_kpa = _clamp_kpa(float(young_kpa))

        if vert_indices is not None and bounds is not None:
            raise ValueError("Specify either vert_indices or bounds, not both.")
        if mode_u == "BOUNDS" and bounds is None:
            raise ValueError("mode='BOUNDS' requires a non-None bounds specification.")
        if mode_u in {"VERTICES", "VERT_INDICES"} and vert_indices is None:
            raise ValueError(f"mode={mode_u!r} requires vert_indices.")

        body_obj = settings.body_object
        if body_obj is None or body_obj.type != "MESH" or body_obj.data is None:
            raise ValueError("Assign settings.body_object first.")

        vg_l_s = vgroup_l.strip()
        vg_r_s = vgroup_r.strip()
        if mode_u in {"VGROUPS", "CUSTOM"} and vert_indices is None and bounds is None:
            if not vg_l_s and not vg_r_s:
                raise ValueError(f"mode={mode_u!r} requires at least one vertex group (vgroup_l or vgroup_r).")
            body_vgs = getattr(body_obj, "vertex_groups", None)
            if body_vgs is not None:
                if vg_l_s and vg_l_s not in body_vgs:
                    raise ValueError(f"Vertex group '{vg_l_s}' not found on '{body_obj.name}'.")
                if vg_r_s and vg_r_s not in body_vgs:
                    raise ValueError(f"Vertex group '{vg_r_s}' not found on '{body_obj.name}'.")

        # Syntactic / non-negative validation BEFORE mode switch; upper-bound (< nv) is validated
        # AFTER flushing live Edit Mode BMesh edits to body_obj.data inside the rollback block.
        validated_idxs: list[int] | None = None
        if vert_indices is not None:
            if isinstance(vert_indices, (str, bytes)):
                raise ValueError(f"vert_indices must be a sequence of ints, got {vert_indices!r}.")
            validated_idxs = [
                _validated_int(i, "vert_indices element", min_val=0) for i in vert_indices
            ]
            if len(set(validated_idxs)) < 12:
                raise ValueError(
                    f"vert_indices must contain at least 12 distinct vertices (got {len(set(validated_idxs))})."
                )

        validated_bound: dict[str, object] | None = None
        if bounds is not None:
            validated_bound = _normalize_single_bound(bounds, "bounds")

        prev_cages = {
            s_item.cage_obj.name
            for s_item in settings.soft_items
            if s_item.cage_obj is not None
        }
        auto_tissue = str(getattr(settings, "auto_cage_tissue_preset", "UNIFORM") or "UNIFORM")

        prev_interaction = _snapshot_interaction_state(ctx, body_obj)
        has_auto_kpa = hasattr(settings, "auto_cage_young_kpa")
        prev_auto_kpa = float(settings.auto_cage_young_kpa) if has_auto_kpa else None

        try:
            if (
                mode_u in {"VERTICES", "VERT_INDICES", "SELECTION", "FROM_SELECTION", "BOUNDS"}
                or validated_idxs is not None
                or validated_bound is not None
            ):
                if validated_idxs is not None:
                    # P1-05: Flush live Edit Mode BMesh topology to body_obj.data BEFORE reading nv / upper-bound checks
                    ensure_object_mode(ctx, [body_obj])
                    nv = len(body_obj.data.vertices)
                    if nv == 0:
                        raise ValueError(f"Body mesh '{body_obj.name}' has 0 vertices.")
                    for vi in validated_idxs:
                        if vi >= nv:
                            raise ValueError(f"vert_indices element must be <= {nv - 1}, got {vi}.")
                    idxs = validated_idxs
                elif validated_bound is not None:
                    ensure_object_mode(ctx, [body_obj])
                    if len(body_obj.data.vertices) == 0:
                        raise ValueError(f"Body mesh '{body_obj.name}' has 0 vertices.")
                    idxs = _select_verts_from_bounds(ctx, body_obj, validated_bound)
                    if len(set(idxs)) < 12:
                        raise ValueError(
                            f"bounds matched too few distinct vertices ({len(set(idxs))} < 12) on '{body_obj.name}'."
                        )
                else:
                    idxs = _read_edit_or_obj_selection(body_obj)
                    if len(set(idxs)) < 12:
                        raise ValueError(
                            f"Selection has too few distinct vertices ({len(set(idxs))} < 12) on '{body_obj.name}'."
                        )
                    ensure_object_mode(ctx, [body_obj])

                if clamped_kpa is not None and has_auto_kpa:
                    settings.auto_cage_young_kpa = clamped_kpa
                build_kw: dict[str, object] = {
                    "region_name": region_name,
                    "auto_split_lr": auto_split_v,
                    "young_kpa": clamped_kpa,
                }
                if feather_v is not None:
                    build_kw["feather_rings"] = feather_v
                res = build_soft_region_from_vertices(
                    ctx,
                    settings,
                    idxs,
                    **build_kw,
                )
            else:
                ensure_object_mode(ctx, [body_obj])
                if clamped_kpa is not None and has_auto_kpa:
                    settings.auto_cage_young_kpa = clamped_kpa
                prev_reg = str(settings.auto_cage_region)
                prev_l = str(settings.auto_cage_vgroup_l)
                prev_r = str(settings.auto_cage_vgroup_r)
                inner_exc: BaseException | None = None
                try:
                    if mode_u in {"VGROUPS", "CUSTOM"}:
                        settings.auto_cage_region = "CUSTOM"
                        settings.auto_cage_vgroup_l = vg_l_s
                        settings.auto_cage_vgroup_r = vg_r_s
                    else:
                        settings.auto_cage_region = mode_u
                    res = auto_build_soft_cages(ctx, settings)
                except BaseException as exc:
                    inner_exc = exc
                    raise
                finally:
                    restore_err: Exception | None = None
                    for attr_name, prev_val in (
                        ("auto_cage_region", prev_reg),
                        ("auto_cage_vgroup_l", prev_l),
                        ("auto_cage_vgroup_r", prev_r),
                    ):
                        try:
                            setattr(settings, attr_name, prev_val)
                        except Exception as r_exc:
                            if restore_err is None:
                                restore_err = r_exc
                    if restore_err is not None:
                        if inner_exc is not None:
                            restore_warning = "Failed to restore auto_cage settings after build_soft_region error."
                        else:
                            raise restore_err

            built_names = {
                str(c.get("name", "")) for c in (res.get("cages") or []) if isinstance(c, dict) and c.get("name")
            }
            if built_names:
                from .properties import suspend_soft_mirror_sync  # noqa: PLC0415

                with suspend_soft_mirror_sync():
                    for s_item in settings.soft_items:
                        if s_item.cage_obj is None or s_item.cage_obj.name not in built_names:
                            continue
                        cname = s_item.cage_obj.name
                        if clamped_kpa is not None:
                            s_item.young_modulus_kpa = clamped_kpa
                            s_item.young_modulus = clamped_kpa * 1000.0
                        if gravity_v is not None:
                            s_item.gravity_scale = gravity_v
                        if attach_v is not None:
                            s_item.pin_attachment_mode = attach_v
                        if tissue_preset_v is not None:
                            s_item.tissue_preset = tissue_preset_v
                        elif cname not in prev_cages:
                            s_item.tissue_preset = auto_tissue
                        if surf_v is not None:
                            s_item.tissue_surface_softness = surf_v
                        if core_v is not None:
                            s_item.tissue_core_firmness = core_v
                        if upper_v is not None:
                            s_item.tissue_upper_support = upper_v
        except Exception:
            if prev_auto_kpa is not None and has_auto_kpa:
                try:
                    settings.auto_cage_young_kpa = prev_auto_kpa
                except Exception:
                    restore_warning = "Failed to restore prior Blender interaction state after build_soft_region error."
            if not _restore_interaction_state(ctx, prev_interaction):
                restore_warning = "Failed to restore prior Blender interaction state after build_soft_region error."
            raise

        extra_meta: dict[str, object] = {}
        if gravity_v is not None or attach_v is not None:
            extra_meta["gravity_scale"] = gravity_v
            extra_meta["pin_attachment_mode"] = attach_v
        if tissue_preset_v is not None:
            extra_meta["tissue_preset"] = tissue_preset_v
        if surf_v is not None:
            extra_meta["tissue_surface_softness"] = surf_v
        if core_v is not None:
            extra_meta["tissue_core_firmness"] = core_v
        if upper_v is not None:
            extra_meta["tissue_upper_support"] = upper_v
        if extra_meta:
            res = {**res, **extra_meta}

        return _store_last_report(
            settings,
            {"op": "api.build_soft_region", "ok": True, "live_preview_stopped": bool(lp_guard.get("was_active", False)), **res},
        )
    except Exception as exc:
        err_payload: dict[str, object] = {"op": "api.build_soft_region", "ok": False, "error": str(exc)}
        if restore_warning:
            err_payload["restore_warning"] = restore_warning
        _store_last_report(settings, err_payload)
        raise


def setup_soft_region(mode: str = "AUTO_ALL", **kwargs) -> dict[str, object]:
    """Alias of :func:`build_soft_region` (e.g. ``setup_soft_region(mode="THIGHS_AUTO")``)."""
    return build_soft_region(mode=mode, **kwargs)


def _is_numeric_scalar(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float, np.integer, np.floating))


def _normalize_single_bound(spec: object, label: str) -> dict[str, object]:
    """Normalize a single world-space bound spec into _select_verts_from_bounds dict form."""
    if isinstance(spec, dict):
        has_sphere = "center" in spec or "radius" in spec
        has_aabb = "min" in spec or "max" in spec
        if has_sphere and has_aabb:
            raise ValueError(
                f"{label} dict is ambiguous: specify either {{'center','radius'}} OR {{'min','max'}}, not both."
            )
        if "center" in spec and "radius" in spec:
            center = spec["center"]
            if not isinstance(center, (list, tuple, np.ndarray)) or len(center) != 3:
                raise ValueError(f"{label}['center'] must be a 3-number sequence, got {center!r}.")
            if not all(_is_numeric_scalar(x) and math.isfinite(float(x)) for x in center):
                raise ValueError(f"{label}['center'] must contain 3 finite numbers, got {center!r}.")
            coords = [float(x) for x in center]
            rad = spec["radius"]
            if not _is_numeric_scalar(rad) or not (math.isfinite(float(rad)) and float(rad) >= 0.0):
                raise ValueError(f"{label}['radius'] must be finite and >= 0, got {rad!r}.")
            return {"center": coords, "radius": float(rad)}
        if "min" in spec and "max" in spec:
            lo = spec["min"]
            hi = spec["max"]
            if (
                not isinstance(lo, (list, tuple, np.ndarray))
                or not isinstance(hi, (list, tuple, np.ndarray))
                or len(lo) != 3
                or len(hi) != 3
            ):
                raise ValueError(f"{label} 'min'/'max' must each be 3-number sequences.")
            if not (
                all(_is_numeric_scalar(x) and math.isfinite(float(x)) for x in lo)
                and all(_is_numeric_scalar(x) and math.isfinite(float(x)) for x in hi)
            ):
                raise ValueError(f"{label} 'min'/'max' values must be finite numbers.")
            lo_f = [float(x) for x in lo]
            hi_f = [float(x) for x in hi]
            if any(lo_f[i] > hi_f[i] for i in range(3)):
                raise ValueError(f"{label} requires min <= max on every axis, got min={lo_f}, max={hi_f}.")
            return {"min": lo_f, "max": hi_f}
        raise ValueError(
            f"{label} dict must specify either {{'center': [x,y,z], 'radius': r}} "
            "or {'min': [x,y,z], 'max': [x,y,z]}."
        )
    if isinstance(spec, (list, tuple, np.ndarray)) and len(spec) == 6 and all(_is_numeric_scalar(x) for x in spec):
        vals = [float(x) for x in spec]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"{label} contains non-finite numbers: {spec!r}.")
        xmin, xmax, ymin, ymax, zmin, zmax = vals
        if xmin > xmax or ymin > ymax or zmin > zmax:
            raise ValueError(
                f"{label} [xmin, xmax, ymin, ymax, zmin, zmax] requires min <= max on every axis, got {vals!r}."
            )
        return {"min": [xmin, ymin, zmin], "max": [xmax, ymax, zmax]}
    raise ValueError(
        f"{label} must be [xmin, xmax, ymin, ymax, zmin, zmax], a bounds dict, or a list of bounds; got {spec!r}."
    )


def _normalize_bounds_spec(bounds_spec: object, label: str) -> list[dict[str, object]]:
    """Validate and normalize one bound or a sequence of bounds into a list of bound dicts."""
    if bounds_spec is None:
        return []
    if isinstance(bounds_spec, (str, bytes)):
        raise ValueError(f"{label} cannot be a string/bytes, got {bounds_spec!r}.")
    if isinstance(bounds_spec, dict):
        return [_normalize_single_bound(bounds_spec, label)]
    if isinstance(bounds_spec, (list, tuple, np.ndarray)):
        if len(bounds_spec) == 0:
            return []
        if len(bounds_spec) == 6 and all(_is_numeric_scalar(x) for x in bounds_spec):
            return [_normalize_single_bound(bounds_spec, label)]
        return [_normalize_single_bound(item, f"{label}[{idx}]") for idx, item in enumerate(bounds_spec)]
    raise ValueError(f"{label} must be a bounds dict, 6-float AABB, or list of bounds; got {bounds_spec!r}.")


def _resolve_bounds_vertices(
    ctx: bpy.types.Context,
    body_obj: bpy.types.Object,
    normalized_bounds: Sequence[dict[str, object]],
) -> set[int]:
    """Resolve pre-validated bound dicts into a set of vertex indices on body_obj."""
    out: set[int] = set()
    for norm in normalized_bounds:
        out.update(_select_verts_from_bounds(ctx, body_obj, norm))
    return out


def _obj_identity(obj: object) -> int:
    try:
        ptr = obj.as_pointer()
        if isinstance(ptr, int) and not isinstance(ptr, bool):
            return ptr
    except Exception:
        pass
    return id(obj)


def _slot_side_key(cage_name: str, vgroup_name: str) -> str:
    """Return 'L', 'R', or '' from a soft cage or target vertex-group name."""
    for raw in (cage_name, vgroup_name):
        s = str(raw or "").strip()
        if not s:
            continue
        low = s.lower()
        if low.endswith(("_l", ".l", "-l", "_left", ".left", "-left")) or low.startswith(("l_", "l.", "left_", "left.")):
            return "L"
        if low.endswith(("_r", ".r", "-r", "_right", ".right", "-right")) or low.startswith(("r_", "r.", "right_", "right.")):
            return "R"
    return ""


def _read_mesh_local_coords(mesh: bpy.types.Mesh) -> np.ndarray:
    """Read local vertex coordinates from a Blender Mesh or lightweight mock into float64[N, 3]."""
    verts = mesh.vertices
    nv = len(verts)
    if nv == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if hasattr(verts, "foreach_get"):
        raw = np.empty(nv * 3, dtype=np.float32)
        verts.foreach_get("co", raw)
        return raw.reshape((nv, 3)).astype(np.float64)
    return np.asarray([tuple(v.co) for v in verts], dtype=np.float64).reshape((nv, 3))


def _estimate_median_edge_length(mesh: bpy.types.Mesh, coords: np.ndarray) -> float:
    """Estimate median mesh edge length in local space using pure NumPy."""
    edges = getattr(mesh, "edges", None)
    if edges is None:
        return 0.0
    ne = len(edges)
    if ne == 0:
        return 0.0
    if hasattr(edges, "foreach_get"):
        raw = np.empty(ne * 2, dtype=np.int32)
        edges.foreach_get("vertices", raw)
        pairs = raw.reshape((ne, 2))
    else:
        pairs = np.asarray([tuple(e.vertices) for e in edges], dtype=np.int64).reshape((ne, 2))
    if len(pairs) > 20000:
        step = max(1, len(pairs) // 20000)
        pairs = pairs[::step]
    valid = (pairs[:, 0] >= 0) & (pairs[:, 0] < len(coords)) & (pairs[:, 1] >= 0) & (pairs[:, 1] < len(coords))
    pairs = pairs[valid]
    if len(pairs) == 0:
        return 0.0
    lengths = np.linalg.norm(coords[pairs[:, 1]] - coords[pairs[:, 0]], axis=1)
    pos = lengths[lengths > 1.0e-9]
    return float(np.median(pos)) if len(pos) > 0 else 0.0


def _mirror_vert_indices_x(mesh: bpy.types.Mesh, selected: set[int]) -> set[int]:
    """Symmetrically extend selected vertex indices across the mesh's X midline in pure NumPy."""
    if not selected:
        return set()
    coords = _read_mesh_local_coords(mesh)
    nv = len(coords)
    if nv == 0:
        return set()

    x_vals = coords[:, 0]
    x_min = float(x_vals.min())
    x_max = float(x_vals.max())
    x_span = x_max - x_min
    x_center = 0.5 * (x_min + x_max)
    # Straddling meshes mirror across local X=0 (matching Blender's mesh.select_mirror);
    # purely off-center meshes fall back to their bounding-box X center.
    if x_min < 0.0 < x_max and (x_span <= 1.0e-6 or abs(x_center) <= 0.25 * x_span):
        x_mid = 0.0
    else:
        x_mid = x_center

    bbox_diag = float(np.linalg.norm(coords.max(axis=0) - coords.min(axis=0)))
    med_edge = _estimate_median_edge_length(mesh, coords)
    if med_edge > 0.0:
        tol = max(1.5 * med_edge, 1.0e-5)
    else:
        tol = max(0.02 * bbox_diag, 1.0e-4)

    sel_arr = np.asarray(sorted(i for i in selected if 0 <= i < nv), dtype=np.int64)
    if len(sel_arr) == 0:
        return set()

    queries = coords[sel_arr].copy()
    queries[:, 0] = 2.0 * x_mid - queries[:, 0]

    q_lo = queries.min(axis=0) - tol
    q_hi = queries.max(axis=0) + tol
    cand_idx = np.flatnonzero(np.all((coords >= q_lo[None, :]) & (coords <= q_hi[None, :]), axis=1))
    if len(cand_idx) == 0:
        return set(int(i) for i in sel_arr)

    cand_pts = coords[cand_idx]
    tol_sq = tol * tol
    mirrored = set(int(i) for i in sel_arr)
    chunk_size = 256
    for start in range(0, len(queries), chunk_size):
        q_chunk = queries[start : start + chunk_size]
        diff = q_chunk[:, None, :] - cand_pts[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        best_pos = np.argmin(d2, axis=1)
        best_d2 = d2[np.arange(len(q_chunk)), best_pos]
        hits = cand_idx[best_pos[best_d2 <= tol_sq]]
        mirrored.update(int(h) for h in hits)
    return mirrored


def _collect_surviving_scene_obj_ids(settings) -> tuple[set[int], list[object]]:
    """Collect all live object identities referenced by NeDO settings across ALL scenes.

    Covers ``soft_items[].cage_obj``, ``soft_items[].target_body_obj``, ``cloth_items[].obj``,
    ``proxy_collider``, and ``body_object``. Does NOT swallow collection errors so callers
    can skip destructive object deletion when reference inspection is incomplete.
    """
    refs: set[int] = set()
    scenes_list = list(getattr(bpy.data, "scenes", ()) or ())
    settings_to_scan = [settings]
    settings_id = _obj_identity(settings)
    for sc in scenes_list:
        sc_s = getattr(sc, "nedo_settings", None)
        if sc_s is not None and sc_s is not settings and _obj_identity(sc_s) != settings_id:
            settings_to_scan.append(sc_s)
    for st_obj in settings_to_scan:
        for it in getattr(st_obj, "soft_items", ()) or ():
            for attr_n in ("cage_obj", "target_body_obj"):
                co = getattr(it, attr_n, None)
                if _is_live_object(co):
                    refs.add(_obj_identity(co))
        for it in getattr(st_obj, "cloth_items", ()) or ():
            co = getattr(it, "obj", None)
            if _is_live_object(co):
                refs.add(_obj_identity(co))
        for attr_n in ("proxy_collider", "body_object", "test_motion_target_obj", "preview_camera_obj"):
            co = getattr(st_obj, attr_n, None)
            if _is_live_object(co):
                refs.add(_obj_identity(co))
    return refs, scenes_list


def _is_obj_linked_in_other_scene(
    obj: bpy.types.Object,
    current_scene: object,
    scenes_list: list[object],
) -> bool:
    """Return True if ``obj`` is linked into any scene other than ``current_scene``."""
    obj_id = _obj_identity(obj)
    obj_name = getattr(obj, "name", "")
    cur_scene_id = _obj_identity(current_scene) if current_scene is not None else None
    for sc in scenes_list:
        if sc is current_scene or (cur_scene_id is not None and _obj_identity(sc) == cur_scene_id):
            continue
        sc_objs = getattr(sc, "objects", None)
        if sc_objs is None:
            continue
        if isinstance(sc_objs, dict):
            if obj_name and obj_name in sc_objs and _obj_identity(sc_objs[obj_name]) == obj_id:
                return True
            if any(_obj_identity(o) == obj_id for o in sc_objs.values()):
                return True
        else:
            if obj_name and obj_name in sc_objs:
                linked = sc_objs[obj_name] if hasattr(sc_objs, "__getitem__") else None
                if linked is None or _obj_identity(linked) == obj_id:
                    return True
            if any(_obj_identity(o) == obj_id for o in sc_objs):
                return True
    return False


_MODIFIER_OBJ_REF_ATTRS: tuple[str, ...] = (
    "object",
    "target",
    "mirror_object",
    "offset_object",
    "origin",
    "curve",
    "start_cap",
    "end_cap",
    "aux_target",
    "object_from",
    "object_to",
    "camera",
    "target_object",
    "source",
    "pole_target",
    "subtarget_object",
)

_CONSTRAINT_OBJ_REF_ATTRS: tuple[str, ...] = (
    "target",
    "pole_target",
    "space_object",
    "object",
    "camera",
)


def _collect_scene_collections(scene: object) -> list[tuple[int, object]]:
    """Return ``[(col_id, col), ...]`` for ``scene.collection`` and all nested child collections."""
    cols: list[tuple[int, object]] = []
    seen_ids: set[int] = set()
    root = getattr(scene, "collection", None)
    if root is None:
        return cols
    stack = [root]
    while stack:
        col = stack.pop()
        cid = _obj_identity(col)
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        cols.append((cid, col))
        children = getattr(col, "children", None)
        if children is not None:
            for ch in children:
                if ch is not None:
                    stack.append(ch)
    return cols


def _collect_scene_collection_ids(scene: object) -> set[int]:
    """Return identities of ``scene.collection`` and all nested child collections."""
    return {cid for cid, _ in _collect_scene_collections(scene)}


def _collection_directly_contains_obj(col: object, target_obj: object, target_id: int) -> bool:
    """Return True if ``target_obj`` is directly linked into ``col.objects``."""
    objs = getattr(col, "objects", None)
    if objs is None:
        return False
    vals = objs.values() if isinstance(objs, dict) else objs
    return any(_matches_target_obj(o, target_obj, target_id) for o in vals)


def _drivers_reference_obj(datablock: object, target_obj: object, target_id: int) -> bool:
    """Return True if ``datablock.animation_data.drivers`` targets ``target_obj``."""
    anim = getattr(datablock, "animation_data", None)
    drivers = getattr(anim, "drivers", None) if anim is not None else None
    if drivers is None:
        return False
    for fc in drivers:
        drv = getattr(fc, "driver", None)
        for var in getattr(drv, "variables", ()) or ():
            for tgt in getattr(var, "targets", ()) or ():
                if _matches_target_obj(getattr(tgt, "id", None), target_obj, target_id):
                    return True
    return False


def _idprop_contains_obj(
    value: object,
    target_obj: object,
    target_id: int,
    _visited: set[int] | None = None,
) -> bool:
    """Return True if a Blender IDProperty value or nested container references ``target_obj``."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return False
    if _matches_target_obj(value, target_obj, target_id):
        return True
    if _visited is None:
        _visited = set()
    vid = id(value)
    if vid in _visited:
        return False
    if isinstance(value, dict):
        _visited.add(vid)
        return any(_idprop_contains_obj(v, target_obj, target_id, _visited) for v in value.values())
    if isinstance(value, (list, tuple, set, frozenset)):
        _visited.add(vid)
        return any(_idprop_contains_obj(v, target_obj, target_id, _visited) for v in value)
    if hasattr(value, "to_dict") and callable(value.to_dict) and hasattr(value, "items") and callable(value.items):
        _visited.add(vid)
        return any(_idprop_contains_obj(v, target_obj, target_id, _visited) for _, v in value.items())
    return False


def _datablock_custom_props_reference_obj(
    datablock: object,
    target_obj: object,
    target_id: int,
) -> bool:
    """Return True if ``datablock``'s custom IDProperties reference ``target_obj``."""
    keys_fn = getattr(datablock, "keys", None)
    if not callable(keys_fn):
        return False
    for k in list(keys_fn()):
        if _idprop_contains_obj(datablock[k], target_obj, target_id):
            return True
    return False


def _scene_non_collection_refs_obj(scene: object, target_obj: object, target_id: int) -> bool:
    """Return True if ``scene`` references ``target_obj`` outside collection object links."""
    if _matches_target_obj(getattr(scene, "camera", None), target_obj, target_id):
        return True
    for marker in getattr(scene, "timeline_markers", ()) or ():
        if _matches_target_obj(getattr(marker, "camera", None), target_obj, target_id):
            return True
    seq_ed = getattr(scene, "sequence_editor", None)
    if seq_ed is not None:
        for attr in ("strips_all", "sequences_all"):
            for stp in getattr(seq_ed, attr, ()) or ():
                if _matches_target_obj(getattr(stp, "scene_camera", None), target_obj, target_id):
                    return True
    if _drivers_reference_obj(scene, target_obj, target_id):
        return True
    if _datablock_custom_props_reference_obj(scene, target_obj, target_id):
        return True
    return False


def _lookup_user_map_entry(umap: dict, key_obj: object, key_id: int) -> tuple[bool, object]:
    """Return ``(found, users)`` from a ``bpy.data.user_map`` dict safely across RNA wrappers & stubs."""
    try:
        if key_obj in umap:
            return True, umap[key_obj]
    except TypeError:
        pass
    for k, v in umap.items():
        if _obj_identity(k) == key_id:
            return True, v
    return False, None


def _matches_target_obj(val: object, target_obj: object, target_id: int) -> bool:
    if val is None:
        return False
    if val is target_obj:
        return True
    return _is_live_object(val) and _obj_identity(val) == target_id


def _collection_contains_obj(col: object, target_obj: object, target_id: int) -> bool:
    """Return True if ``target_obj`` is linked into ``col`` or any nested child collection."""
    visited: set[int] = set()
    stack = [col]
    while stack:
        cur = stack.pop()
        if cur is None:
            continue
        cur_id = _obj_identity(cur)
        if cur_id in visited:
            continue
        visited.add(cur_id)
        objs = getattr(cur, "objects", None)
        if objs is not None:
            vals = objs.values() if isinstance(objs, dict) else objs
            for o in vals:
                if _matches_target_obj(o, target_obj, target_id):
                    return True
        children = getattr(cur, "children", None)
        if children is not None:
            for ch in children:
                if ch is not None:
                    stack.append(ch)
    return False


def _is_obj_referenced_by_objects_fallback(
    target_obj: bpy.types.Object,
    target_id: int,
    scenes_list: list[object],
) -> bool:
    """Fallback dependency scan when ``bpy.data.user_map`` is unavailable (e.g. unit-test stubs).

    Inspects every live object across ``bpy.data.objects`` and ``scenes_list`` for ``parent``,
    ``modifiers``, ``constraints``, ``instance_collection``, camera DOF, and drivers referencing
    ``target_obj``. Does NOT swallow errors so callers fail safe when inspection is incomplete.
    """
    seen_ids: set[int] = {target_id}
    all_objs: list[object] = []

    def _collect_from(coll: object) -> None:
        if coll is None:
            return
        vals = coll.values() if isinstance(coll, dict) else coll
        for o in vals:
            if not _is_live_object(o):
                continue
            oid = _obj_identity(o)
            if oid not in seen_ids:
                seen_ids.add(oid)
                all_objs.append(o)

    _collect_from(getattr(bpy.data, "objects", None))
    for sc in scenes_list:
        _collect_from(getattr(sc, "objects", None))

    for other in all_objs:
        if _matches_target_obj(getattr(other, "parent", None), target_obj, target_id):
            return True
        ic = getattr(other, "instance_collection", None)
        if ic is not None and _collection_contains_obj(ic, target_obj, target_id):
            return True
        mods = getattr(other, "modifiers", None)
        if mods is not None:
            for mod in mods:
                if mod is None:
                    continue
                for attr in _MODIFIER_OBJ_REF_ATTRS:
                    if _matches_target_obj(getattr(mod, attr, None), target_obj, target_id):
                        return True
                projs = getattr(mod, "projectors", None)
                if projs is not None:
                    for proj in projs:
                        if _matches_target_obj(getattr(proj, "object", None), target_obj, target_id):
                            return True
                if hasattr(mod, "__dict__"):
                    for val in vars(mod).values():
                        if _matches_target_obj(val, target_obj, target_id):
                            return True
        cons = getattr(other, "constraints", None)
        if cons is not None:
            for con in cons:
                if con is None:
                    continue
                for attr in _CONSTRAINT_OBJ_REF_ATTRS:
                    if _matches_target_obj(getattr(con, attr, None), target_obj, target_id):
                        return True
                targets = getattr(con, "targets", None)
                if targets is not None:
                    for t in targets:
                        if _matches_target_obj(getattr(t, "target", None), target_obj, target_id):
                            return True
                if hasattr(con, "__dict__"):
                    for val in vars(con).values():
                        if _matches_target_obj(val, target_obj, target_id):
                            return True
        o_data = getattr(other, "data", None)
        dof = getattr(o_data, "dof", None) if o_data is not None else None
        if dof is not None and _matches_target_obj(getattr(dof, "focus_object", None), target_obj, target_id):
            return True
        if _drivers_reference_obj(other, target_obj, target_id):
            return True
    return False


def _is_obj_safe_to_delete_globally(
    c_obj: bpy.types.Object,
    ctx: bpy.types.Context,
    settings,
    surviving_nedo_ids: set[int],
    scenes_list: list[object],
    *,
    warnings_out: list[str] | None = None,
) -> bool:
    """Return True ONLY when ``c_obj`` has zero surviving NeDO, other-scene, or datablock references.

    Explicitly checks ``ctx.scene`` drivers/camera/timeline_markers/sequencer/custom IDProperties,
    current-scene collections' custom IDProperties/drivers, and exact ``c_obj.users <= n_scene_col_links``
    refcount parity. Uses Blender's native ``bpy.data.user_map(subset=[c_obj])`` when available,
    failing CLOSED whenever a child collection is omitted from ``user_map`` or any unexpected user
    datablock exists. Falls back to scanning objects' ``parent`` / ``modifiers`` / ``constraints`` /
    ``instance_collection`` / drivers when ``user_map`` is unavailable in stubs. Fail-safe: ANY
    inspection exception records a warning into ``warnings_out`` and returns ``False``.
    """
    def _warn(msg: str) -> None:
        if warnings_out is not None and msg and msg not in warnings_out:
            warnings_out.append(msg)

    try:
        if not _is_live_object(c_obj):
            return False
        if bool(getattr(c_obj, "use_fake_user", False)):
            return False
        cid = _obj_identity(c_obj)
        if cid in surviving_nedo_ids:
            return False
        cur_scene = getattr(ctx, "scene", None)
        if _is_obj_linked_in_other_scene(c_obj, cur_scene, scenes_list):
            return False

        cur_scene_id = _obj_identity(cur_scene) if cur_scene is not None else None
        cur_scene_cols = _collect_scene_collections(cur_scene) if cur_scene is not None else []
        cur_scene_col_ids = {col_id for col_id, _ in cur_scene_cols}
        other_scene_col_ids: set[int] = set()
        for sc in scenes_list:
            if sc is cur_scene or (cur_scene_id is not None and _obj_identity(sc) == cur_scene_id):
                continue
            other_scene_col_ids.update(_collect_scene_collection_ids(sc))

        # P1-03: Never blindly trust ctx.scene or its collections as pure membership links!
        if cur_scene is not None and _scene_non_collection_refs_obj(cur_scene, c_obj, cid):
            return False

        n_scene_col_links = 0
        for _col_id, col in cur_scene_cols:
            if _datablock_custom_props_reference_obj(col, c_obj, cid) or _drivers_reference_obj(col, c_obj, cid):
                return False
            if _collection_directly_contains_obj(col, c_obj, cid):
                n_scene_col_links += 1

        # When ctx.scene has no .collection (minimal stub), count direct membership in ctx.scene.objects
        if cur_scene is not None and getattr(cur_scene, "collection", None) is None:
            sc_objs = getattr(cur_scene, "objects", None)
            if sc_objs is not None:
                vals = sc_objs.values() if isinstance(sc_objs, dict) else sc_objs
                if any(_matches_target_obj(o, c_obj, cid) for o in vals):
                    n_scene_col_links = 1

        # Verify total Blender datablock refcount does not exceed removable current-scene collection links
        raw_users = getattr(c_obj, "users", None)
        if isinstance(raw_users, int) and not isinstance(raw_users, bool) and raw_users > 0:
            if raw_users > n_scene_col_links:
                return False

        user_map_fn = getattr(bpy.data, "user_map", None)
        if callable(user_map_fn):
            umap = user_map_fn(subset=[c_obj])
            if not isinstance(umap, dict):
                _warn("Skipped deleting cage due to unexpected bpy.data.user_map return type.")
                return False
            found, users = _lookup_user_map_entry(umap, c_obj, cid)
            if not found:
                if len(umap) > 0 or int(getattr(c_obj, "users", 0) or 0) > 0:
                    _warn("Skipped deleting cage because bpy.data.user_map omitted target object.")
                    return False
                users = ()

            cur_master_col = getattr(cur_scene, "collection", None) if cur_scene is not None else None
            cur_master_col_id = _obj_identity(cur_master_col) if cur_master_col is not None else None

            # If cur_scene appears directly in user_map[c_obj] while c_obj is NOT directly in
            # cur_scene.collection.objects, cur_scene holds a non-collection reference to c_obj!
            if (
                cur_scene_id is not None
                and cur_master_col is not None
                and getattr(cur_master_col, "objects", None) is not None
                and not _collection_directly_contains_obj(cur_master_col, c_obj, cid)
            ):
                if any(u is not None and _obj_identity(u) == cur_scene_id for u in users):
                    return False

            queue = list(users)
            visited_ids: set[int] = {cid}
            while queue:
                u = queue.pop()
                if u is None:
                    continue
                uid = _obj_identity(u)
                if uid in visited_ids:
                    continue
                visited_ids.add(uid)
                if cur_scene_id is not None and uid == cur_scene_id:
                    continue
                if uid in cur_scene_col_ids and uid not in other_scene_col_ids:
                    if bool(getattr(u, "use_fake_user", False)):
                        return False
                    if cur_master_col_id is not None and uid == cur_master_col_id:
                        continue
                    col_umap = user_map_fn(subset=[u])
                    if not isinstance(col_umap, dict):
                        _warn("Skipped deleting cage due to unexpected collection user_map return type.")
                        return False
                    col_found, col_users = _lookup_user_map_entry(col_umap, u, uid)
                    if not col_found:
                        # P1-03: Fail CLOSED when a child collection is omitted from user_map!
                        _warn("Skipped deleting cage because bpy.data.user_map omitted child collection.")
                        return False
                    queue.extend(col_users)
                    continue
                # Any other datablock user (Object modifier/constraint/parent, Material, NodeTree, Action,
                # another Scene, orphan Collection, etc.) forbids global deletion!
                return False
            return True

        return not _is_obj_referenced_by_objects_fallback(c_obj, cid, scenes_list)
    except Exception:
        _warn("Skipped deleting cage due to incomplete datablock dependency inspection.")
        return False


def refine_soft_region(
    region_family: str = "",
    *,
    add_vert_indices: Sequence[int] | None = None,
    remove_vert_indices: Sequence[int] | None = None,
    add_bounds: dict[str, object] | Sequence[object] | None = None,
    remove_bounds: dict[str, object] | Sequence[object] | None = None,
    mirror_lr: bool = False,
    rebuild: bool = True,
    young_kpa: float | None = None,
    feather_rings: int = 4,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Headless LLM parity for refining an existing soft-body region family (add/remove/mirror/rebuild).

    Loads vertices (``weight >= 0.10``) from the target family's eligible ``target_vgroup``(s)
    on ``settings.body_object``, applies vertex-index and world-space bounds edits, optionally
    mirrors symmetrically across the body's X midline in pure NumPy, and rebuilds the cages
    while pruning superseded slots for the refined family and preserving all other families.
    """
    from .operators import (  # noqa: PLC0415
        _iter_eligible_soft_items_for_body,
        _soft_region_family_key,
    )

    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    restore_warnings: list[str] = []

    def _add_restore_warning(msg: str) -> None:
        if msg and msg not in restore_warnings:
            restore_warnings.append(msg)

    try:
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.refine_soft_region")
        _require_live_preview_stopped_ok("refine_soft_region", lp_guard)
        # 1. Strictly validate ALL inputs BEFORE mutating scene mode or settings
        if not isinstance(region_family, str):
            raise ValueError(f"region_family must be a string, got {region_family!r}.")
        mirror_v = _validated_bool(mirror_lr, "mirror_lr")
        rebuild_v = _validated_bool(rebuild, "rebuild")
        feather_v = _validated_int(
            feather_rings,
            "feather_rings",
            min_val=_FEATHER_RINGS_MIN,
            max_val=_FEATHER_RINGS_MAX,
        )
        clamped_kpa: float | None = None
        if young_kpa is not None:
            if not _is_numeric_scalar(young_kpa) or not math.isfinite(float(young_kpa)):
                raise ValueError(f"young_kpa must be a finite number, got {young_kpa!r}.")
            clamped_kpa = _clamp_kpa(float(young_kpa))

        body_obj = settings.body_object
        if body_obj is None or body_obj.type != "MESH" or body_obj.data is None:
            raise ValueError("Assign settings.body_object first.")

        # Syntactic / non-negative validation BEFORE mode switch; upper-bound (< nv) is validated
        # AFTER flushing live Edit Mode BMesh edits to body_obj.data inside the rollback block.
        add_idx_v: list[int] = []
        if add_vert_indices is not None:
            if isinstance(add_vert_indices, (str, bytes)):
                raise ValueError(f"add_vert_indices must be a sequence of ints, got {add_vert_indices!r}.")
            add_idx_v = [
                _validated_int(raw_idx, "add_vert_indices element", min_val=0)
                for raw_idx in add_vert_indices
            ]

        rem_idx_v: list[int] = []
        if remove_vert_indices is not None:
            if isinstance(remove_vert_indices, (str, bytes)):
                raise ValueError(f"remove_vert_indices must be a sequence of ints, got {remove_vert_indices!r}.")
            rem_idx_v = [
                _validated_int(raw_idx, "remove_vert_indices element", min_val=0)
                for raw_idx in remove_vert_indices
            ]

        add_bounds_norm = _normalize_bounds_spec(add_bounds, "add_bounds")
        rem_bounds_norm = _normalize_bounds_spec(remove_bounds, "remove_bounds")

        indexed_active = _iter_eligible_soft_items_for_body(settings, body_obj)
        if not indexed_active:
            raise ValueError(f"No eligible soft-body regions found on '{body_obj.name}' to refine.")

        req_family = region_family.strip()
        vg_names: list[str] = []
        matched_slots: list[tuple[int, object]] = []
        family_name = "Custom"
        if req_family:
            req_low = _soft_region_family_key(req_family).lower()
            for idx, s_item in indexed_active:
                tvg = str(getattr(s_item, "target_vgroup", "") or "").strip()
                fam = _soft_region_family_key(tvg)
                if fam.lower() == req_low:
                    if not matched_slots:
                        family_name = fam
                    matched_slots.append((idx, s_item))
                    if tvg not in vg_names:
                        vg_names.append(tvg)
            if not matched_slots:
                raise ValueError(f"No soft-body region matching '{req_family}' found on '{body_obj.name}'.")
        else:
            eligible_by_idx = dict(indexed_active)
            act_idx = int(getattr(settings, "soft_active_index", 0))
            _anchor_idx, anchor_item = (
                (act_idx, eligible_by_idx[act_idx]) if act_idx in eligible_by_idx else indexed_active[0]
            )
            anchor_tvg = str(getattr(anchor_item, "target_vgroup", "") or "").strip()
            family_name = _soft_region_family_key(anchor_tvg)
            family_low = family_name.lower()
            for idx, s_item in indexed_active:
                tvg = str(getattr(s_item, "target_vgroup", "") or "").strip()
                if _soft_region_family_key(tvg).lower() == family_low:
                    matched_slots.append((idx, s_item))
                    if tvg not in vg_names:
                        vg_names.append(tvg)

        family_low = family_name.lower()

        def _slot_belongs_to_family(s_item) -> bool:
            if getattr(s_item, "target_body_obj", None) not in (None, body_obj):
                return False
            tvg = str(getattr(s_item, "target_vgroup", "") or "").strip()
            return bool(tvg) and _soft_region_family_key(tvg).lower() == family_low

        prev_interaction = _snapshot_interaction_state(ctx, body_obj)
        has_auto_kpa = hasattr(settings, "auto_cage_young_kpa")
        prev_auto_kpa = float(settings.auto_cage_young_kpa) if has_auto_kpa else None

        cages: list[dict[str, object]] = []
        replaced_slots = 0
        build_started = False
        committed_deletions = False
        pre_build_count = 0
        pre_build_cage_ids: set[int] = set()
        pre_build_all_obj_ids: set[int] = set()
        pre_build_all_mesh_ids: set[int] = set()
        pre_build_cage_meshes: dict[int, tuple[bpy.types.Object, object]] = {}
        pre_build_slot_snapshots: list[dict[str, object]] = []
        built_names: set[str] = set()
        has_soft_active_idx = hasattr(settings, "soft_active_index")
        prev_soft_active_index = int(getattr(settings, "soft_active_index", 0)) if has_soft_active_idx else 0
        try:
            # P1-02: Flush live Edit Mode BMesh topology & deform-weight edits to body_obj.data
            # BEFORE reading vertex count, checking upper bounds, reading before_set, or resolving bounds.
            ensure_object_mode(ctx, [body_obj])

            nv = len(body_obj.data.vertices)
            if nv == 0:
                raise ValueError(f"Body mesh '{body_obj.name}' has 0 vertices.")
            for vi in add_idx_v:
                if vi >= nv:
                    raise ValueError(f"add_vert_indices element must be <= {nv - 1}, got {vi}.")
            for vi in rem_idx_v:
                if vi >= nv:
                    raise ValueError(f"remove_vert_indices element must be <= {nv - 1}, got {vi}.")

            # Collect existing vertices with weight >= 0.10 across the flushed target family's vertex groups
            vg_indices = {body_obj.vertex_groups[n].index for n in vg_names if n in body_obj.vertex_groups}
            before_set: set[int] = set()
            for v in body_obj.data.vertices:
                for g in v.groups:
                    if g.group in vg_indices and float(g.weight) >= 0.10:
                        before_set.add(int(v.index))
                        break
            if not before_set:
                raise ValueError(
                    f"Soft-body region '{family_name}' has no vertices with weight >= 0.10 on '{body_obj.name}'."
                )

            selected = set(before_set)
            if add_idx_v:
                selected.update(add_idx_v)
            if add_bounds_norm:
                selected |= _resolve_bounds_vertices(ctx, body_obj, add_bounds_norm)
            if rem_idx_v:
                selected.difference_update(rem_idx_v)
            if rem_bounds_norm:
                selected -= _resolve_bounds_vertices(ctx, body_obj, rem_bounds_norm)
            if mirror_v:
                selected = _mirror_vert_indices_x(body_obj.data, selected)
            if rebuild_v and len(selected) < 12:
                raise ValueError(
                    f"Refined selection for '{family_name}' has too few vertices ({len(selected)} < 12)."
                )

            before_verts = len(before_set)
            sorted_sel = sorted(selected)
            after_verts = len(sorted_sel)

            if rebuild_v:
                # P1-01 / P1-02: Snapshot ALL pre-build cage & mesh identities and slot material state BEFORE rebuilding
                mat_by_cage: dict[str, dict[str, object]] = {}
                mat_by_vg: dict[str, dict[str, object]] = {}
                mat_by_side: dict[str, dict[str, object]] = {}
                default_mat: dict[str, object] | None = None
                orig_matched_slot_indices: set[int] = set()
                orig_matched_fingerprints: set[tuple[int | None, int | None, str]] = set()
                orig_matched_old_cages: dict[int, bpy.types.Object] = {}

                pre_build_count = len(settings.soft_items)
                pre_build_cage_ids = set()
                pre_build_mesh_ids: set[int] = set()
                pre_build_cage_meshes = {}
                pre_build_slot_snapshots = []
                for s_item in settings.soft_items:
                    c_obj = getattr(s_item, "cage_obj", None)
                    pre_build_slot_snapshots.append(
                        {
                            "cage_obj": c_obj,
                            "has_cage_obj": hasattr(s_item, "cage_obj"),
                            "target_body_obj": getattr(s_item, "target_body_obj", None),
                            "has_target_body_obj": hasattr(s_item, "target_body_obj"),
                            "target_vgroup": str(getattr(s_item, "target_vgroup", "") or ""),
                            "has_target_vgroup": hasattr(s_item, "target_vgroup"),
                            "mat": _snapshot_slot_material_attrs(s_item),
                        }
                    )
                    if _is_live_object(c_obj):
                        cid = _obj_identity(c_obj)
                        pre_build_cage_ids.add(cid)
                        m_obj = getattr(c_obj, "data", None)
                        pre_build_cage_meshes[cid] = (c_obj, m_obj)
                        if m_obj is not None:
                            pre_build_mesh_ids.add(_obj_identity(m_obj))

                # P1-07b-3: Positively snapshot ALL pre-existing Blender objects & meshes across the .blend
                # so pre-commit rollback ONLY removes positively newly created soft cages & 0-user meshes.
                pre_build_all_obj_ids = set(pre_build_cage_ids)
                for o in getattr(bpy.data, "objects", ()) or ():
                    if _is_live_object(o):
                        pre_build_all_obj_ids.add(_obj_identity(o))
                for sc in getattr(bpy.data, "scenes", ()) or ():
                    sc_objs = getattr(sc, "objects", None)
                    if sc_objs is not None:
                        vals = sc_objs.values() if isinstance(sc_objs, dict) else sc_objs
                        for o in vals:
                            if _is_live_object(o):
                                pre_build_all_obj_ids.add(_obj_identity(o))
                pre_build_all_mesh_ids = set(pre_build_mesh_ids)
                for m in getattr(bpy.data, "meshes", ()) or ():
                    if m is not None:
                        pre_build_all_mesh_ids.add(_obj_identity(m))

                fallback_kpa = _clamp_kpa(float(getattr(settings, "auto_cage_young_kpa", 8.0)))
                for m_idx, s_item in matched_slots:
                    if not _slot_belongs_to_family(s_item):
                        continue
                    orig_matched_slot_indices.add(m_idx)
                    raw_kpa = getattr(s_item, "young_modulus_kpa", None)
                    if raw_kpa is None and hasattr(s_item, "young_modulus"):
                        raw_kpa = float(s_item.young_modulus) / 1000.0
                    slot_kpa = (
                        _clamp_kpa(float(raw_kpa))
                        if (raw_kpa is not None and _is_numeric_scalar(raw_kpa) and math.isfinite(float(raw_kpa)))
                        else fallback_kpa
                    )
                    raw_dens = getattr(s_item, "density", None)
                    slot_dens = (
                        float(raw_dens)
                        if (
                            raw_dens is not None
                            and _is_numeric_scalar(raw_dens)
                            and math.isfinite(float(raw_dens))
                            and 100.0 <= float(raw_dens) <= 5000.0
                        )
                        else None
                    )
                    raw_preset = getattr(s_item, "preset", None)
                    snap: dict[str, object] = {
                        "young_modulus_kpa": slot_kpa,
                        "density": slot_dens,
                        "preset": str(raw_preset) if isinstance(raw_preset, str) and raw_preset else None,
                        "tissue_preset": str(getattr(s_item, "tissue_preset", "UNIFORM") or "UNIFORM"),
                        "tissue_surface_softness": float(getattr(s_item, "tissue_surface_softness", 0.60)),
                        "tissue_core_firmness": float(getattr(s_item, "tissue_core_firmness", 0.55)),
                        "tissue_upper_support": float(getattr(s_item, "tissue_upper_support", 0.35)),
                        "gravity_scale": float(getattr(s_item, "gravity_scale", 1.0)),
                        "pin_attachment_mode": str(getattr(s_item, "pin_attachment_mode", "AUTO") or "AUTO"),
                    }
                    if default_mat is None:
                        default_mat = snap
                    c_obj = getattr(s_item, "cage_obj", None)
                    live = _is_live_object(c_obj)
                    c_id = _obj_identity(c_obj) if live else None
                    m_obj = getattr(c_obj, "data", None) if live else None
                    m_id = _obj_identity(m_obj) if m_obj is not None else None
                    cname = c_obj.name if live else ""
                    tvg = str(getattr(s_item, "target_vgroup", "") or "").strip()
                    orig_matched_fingerprints.add((c_id, m_id, tvg))
                    if live and c_id is not None:
                        orig_matched_old_cages[c_id] = c_obj
                        mat_by_cage[cname] = snap
                    if tvg:
                        mat_by_vg[tvg] = snap
                    side = _slot_side_key(cname, tvg)
                    if side and side not in mat_by_side:
                        mat_by_side[side] = snap

                build_kpa = clamped_kpa if clamped_kpa is not None else float(default_mat["young_modulus_kpa"])  # type: ignore[index]

                build_started = True
                summary = build_soft_region_from_vertices(
                    ctx,
                    settings,
                    sorted_sel,
                    region_name=family_name,
                    auto_split_lr=bool(getattr(settings, "selection_split_lr", True)),
                    feather_rings=feather_v,
                    young_kpa=build_kpa,
                )

                # P1-01: Verify true replacement provenance across pre_build_cage_ids & pre_build_mesh_ids
                # BEFORE modifying or deleting any old slot/cage.
                if not isinstance(summary, dict) or summary.get("ok") is False:
                    raise RuntimeError("Refinement builder did not commit new replacement cages.")
                raw_cages = summary.get("cages") or []
                cages = [c for c in raw_cages if isinstance(c, dict)]
                built_name_list = [
                    str(c.get("name", "")).strip() for c in cages if str(c.get("name", "")).strip()
                ]
                built_names = set(built_name_list)
                if (
                    not cages
                    or len(cages) != len(raw_cages)
                    or len(built_name_list) != len(cages)
                    or len(built_names) != len(cages)
                ):
                    raise RuntimeError("Refinement builder did not commit new replacement cages.")

                replacement_by_cage_id: dict[int, int] = {}
                replacement_by_name: dict[str, int] = {}
                duplicate_replacement_indices: set[int] = set()
                for idx, s_item in enumerate(settings.soft_items):
                    if not _slot_belongs_to_family(s_item):
                        continue
                    c_obj = getattr(s_item, "cage_obj", None)
                    if not _is_live_object(c_obj) or c_obj.name not in built_names:
                        continue
                    c_id = _obj_identity(c_obj)
                    m_obj = getattr(c_obj, "data", None)
                    m_id = _obj_identity(m_obj) if m_obj is not None else None
                    is_new_cage = c_id not in pre_build_cage_ids
                    is_new_mesh = (m_id is not None) and (m_id not in pre_build_mesh_ids)
                    if not (is_new_cage or is_new_mesh):
                        continue  # Unchanged (cage_obj, cage_obj.data) pair is NEVER a verified replacement!

                    if c_id in replacement_by_cage_id:
                        duplicate_replacement_indices.add(replacement_by_cage_id[c_id])
                    elif c_obj.name in replacement_by_name:
                        duplicate_replacement_indices.add(replacement_by_name[c_obj.name])
                    replacement_by_cage_id[c_id] = idx
                    replacement_by_name[c_obj.name] = idx

                if not replacement_by_cage_id or not built_names.issubset(set(replacement_by_name.keys())):
                    raise RuntimeError("Refinement builder did not commit new replacement cages.")

                # P1-07b: Restore auto_cage_young_kpa BEFORE material mutations or destructive slot/cage deletions
                # so an RNA error rolls back cleanly with ZERO old slots or cages deleted.
                if young_kpa is None and prev_auto_kpa is not None and has_auto_kpa:
                    settings.auto_cage_young_kpa = prev_auto_kpa

                kept_replacement_indices = sorted(set(replacement_by_cage_id.values()))
                kept_replacement_index_set = set(kept_replacement_indices)
                kept_replacement_slots = [settings.soft_items[i] for i in kept_replacement_indices]
                kept_replacement_cage_ids = set(replacement_by_cage_id.keys())

                # P1-02: Snapshot ALL material properties upfront BEFORE first assignment (using pre-build values
                # for reused slots by index), apply presets FIRST then custom scalars, and roll back in FORWARD
                # dependency order on any RNA error BEFORE deleting any old matched slots or cage objects.
                from .properties import suspend_soft_mirror_sync  # noqa: PLC0415

                upfront_rollback: list[tuple[object, dict[str, object]]] = []
                for r_idx, s_item in zip(kept_replacement_indices, kept_replacement_slots):
                    baseline = (
                        dict(pre_build_slot_snapshots[r_idx]["mat"])  # type: ignore[arg-type]
                        if r_idx < len(pre_build_slot_snapshots)
                        else _snapshot_slot_material_attrs(s_item)
                    )
                    upfront_rollback.append((s_item, baseline))

                try:
                    with suspend_soft_mirror_sync():
                        for s_item in kept_replacement_slots:
                            c_obj = s_item.cage_obj
                            cname = c_obj.name
                            tvg = str(getattr(s_item, "target_vgroup", "") or "").strip()
                            side = _slot_side_key(cname, tvg)
                            mat = (
                                mat_by_cage.get(cname)
                                or mat_by_vg.get(tvg)
                                or (mat_by_side.get(side) if side else None)
                                or default_mat
                            )
                            if mat is None:
                                continue
                            slot_kpa = clamped_kpa if clamped_kpa is not None else float(mat["young_modulus_kpa"])
                            desired: dict[str, object] = {}
                            orig_preset = mat.get("preset")
                            if isinstance(orig_preset, str) and orig_preset and hasattr(s_item, "preset"):
                                if clamped_kpa is None:
                                    desired["preset"] = orig_preset
                                else:
                                    p_info = SOFT_PRESETS.get(orig_preset)
                                    if p_info is not None and abs(clamped_kpa - p_info["young_modulus"] / 1000.0) <= 0.01:
                                        desired["preset"] = orig_preset
                                    else:
                                        desired["preset"] = "CUSTOM"
                            if hasattr(s_item, "tissue_preset"):
                                desired["tissue_preset"] = str(mat["tissue_preset"])
                            desired["young_modulus_kpa"] = slot_kpa
                            desired["young_modulus"] = slot_kpa * 1000.0
                            if mat.get("density") is not None and hasattr(s_item, "density"):
                                desired["density"] = float(mat["density"])
                            if hasattr(s_item, "tissue_surface_softness"):
                                desired["tissue_surface_softness"] = float(mat["tissue_surface_softness"])
                            if hasattr(s_item, "tissue_core_firmness"):
                                desired["tissue_core_firmness"] = float(mat["tissue_core_firmness"])
                            if hasattr(s_item, "tissue_upper_support"):
                                desired["tissue_upper_support"] = float(mat["tissue_upper_support"])
                            if hasattr(s_item, "gravity_scale"):
                                desired["gravity_scale"] = float(mat["gravity_scale"])
                            if hasattr(s_item, "pin_attachment_mode"):
                                desired["pin_attachment_mode"] = str(mat["pin_attachment_mode"])
                            # Apply in strict forward dependency order (presets FIRST, custom scalars AFTER)
                            for attr in _MATERIAL_RESTORE_ORDER:
                                if attr in desired:
                                    setattr(s_item, attr, desired[attr])
                except Exception:
                    # Roll back in FORWARD dependency order (preset/tissue_preset FIRST, then custom scalars)
                    with suspend_soft_mirror_sync():
                        for s_item, baseline in upfront_rollback:
                            for attr in _MATERIAL_RESTORE_ORDER:
                                if attr in baseline:
                                    try:
                                        setattr(s_item, attr, baseline[attr])
                                    except Exception:
                                        pass
                    raise

                # P1-01 + P2-01 + P1-07b-7: Remove ONLY original matched slots on body_obj + family_low
                # (tracked by stable pre-build index & fingerprint, never CollectionProperty pointer) plus
                # duplicate verified replacement slots.
                remove_indices: list[int] = []
                candidate_old_cages: dict[int, bpy.types.Object] = dict(orig_matched_old_cages)
                for idx, s_item in enumerate(settings.soft_items):
                    if idx in kept_replacement_index_set:
                        continue
                    if idx in duplicate_replacement_indices:
                        remove_indices.append(idx)
                        continue
                    if not _slot_belongs_to_family(s_item):
                        continue
                    c_obj = getattr(s_item, "cage_obj", None)
                    live = _is_live_object(c_obj)
                    c_id = _obj_identity(c_obj) if live else None
                    m_obj = getattr(c_obj, "data", None) if live else None
                    m_id = _obj_identity(m_obj) if m_obj is not None else None
                    tvg = str(getattr(s_item, "target_vgroup", "") or "").strip()
                    if idx in orig_matched_slot_indices or (c_id, m_id, tvg) in orig_matched_fingerprints:
                        remove_indices.append(idx)
                        if live and c_id is not None:
                            candidate_old_cages[c_id] = c_obj

                # P1-07b-4: Mark committed_deletions=True ONLY AFTER the 1st removal actually succeeds.
                # If the very 1st removal raises (removed_count == 0), re-raise to run full pre-commit rollback.
                # If a subsequent removal fails after partial deletion, record restore_warning on ok=True.
                removed_count = 0
                for idx in sorted(remove_indices, reverse=True):
                    try:
                        settings.soft_items.remove(idx)
                        removed_count += 1
                        committed_deletions = True
                    except Exception:
                        if not committed_deletions:
                            raise
                        _add_restore_warning("Partially removed superseded soft slots after committing refine_soft_region.")
                committed_deletions = True
                replaced_slots = removed_count

                # P1-01 + P1-07b-6a + P1-07b-6b: Delete an old cage ONLY after complete surviving-reference
                # AND native datablock dependency inspection (bpy.data.user_map / modifier+constraint+parent fallback)
                # succeeds across ALL scenes without error.
                try:
                    surviving_cage_ids, all_scenes = _collect_surviving_scene_obj_ids(settings)
                    protected_ids = surviving_cage_ids | kept_replacement_cage_ids
                    for cid, c_obj in candidate_old_cages.items():
                        if not _is_live_object(c_obj):
                            continue
                        if not _is_obj_safe_to_delete_globally(
                            c_obj,
                            ctx,
                            settings,
                            protected_ids,
                            all_scenes,
                            warnings_out=restore_warnings,
                        ):
                            continue
                        try:
                            od = c_obj.data
                            bpy.data.objects.remove(c_obj, do_unlink=True)
                            if (
                                od is not None
                                and getattr(od, "users", 0) == 0
                                and not getattr(od, "use_fake_user", False)
                            ):
                                bpy.data.meshes.remove(od)
                        except Exception:
                            _add_restore_warning("Failed to remove superseded cage object after committing refine_soft_region.")
                except Exception:
                    _add_restore_warning("Skipped superseded cage cleanup due to incomplete surviving-reference inspection.")

                try:
                    if len(settings.soft_items) > 0:
                        settings.soft_active_index = min(
                            max(0, int(getattr(settings, "soft_active_index", 0))),
                            len(settings.soft_items) - 1,
                        )
                    else:
                        settings.soft_active_index = 0
                except Exception:
                    _add_restore_warning("Failed to clamp soft_active_index after committing refine_soft_region.")
        except Exception:
            # P1-07b-5 + P1-07b-6a + P1-07b-7 + P2-07 + P2-08 + P2-09:
            # On ANY pre-commit failure (builder/provenance/kPa/material/1st-removal error),
            # restore swapped .data on pre-existing cages, capture newly created cages on reused slots,
            # restore cage_obj/target_vgroup/materials on every pre-existing slot i < pre_build_count,
            # remove ONLY the appended tail [pre_build_count:], restore soft_active_index, and delete
            # ONLY positively identified newly created soft cages after verified cross-scene reference inspection.
            if build_started and not committed_deletions:
                swapped_new_meshes: dict[int, object] = {}
                stray_cages: dict[int, bpy.types.Object] = {}
                for _cid, (c_obj, orig_mesh) in pre_build_cage_meshes.items():
                    try:
                        if _is_live_object(c_obj):
                            cur_mesh = getattr(c_obj, "data", None)
                            if cur_mesh is not orig_mesh:
                                if cur_mesh is not None and _obj_identity(cur_mesh) not in pre_build_all_mesh_ids:
                                    swapped_new_meshes[_obj_identity(cur_mesh)] = cur_mesh
                                c_obj.data = orig_mesh
                    except Exception:
                        _add_restore_warning("Failed to restore pre-build cage mesh data after refine_soft_region error.")

                # P1-07b-5 + P2-09: Capture newly created cages on reused slots BEFORE restoring original cage_obj,
                # then restore cage_obj, target_vgroup & forward-order materials on all pre-existing slots.
                try:
                    from .properties import suspend_soft_mirror_sync  # noqa: PLC0415

                    with suspend_soft_mirror_sync():
                        n_restore = min(pre_build_count, len(settings.soft_items))
                        for idx in range(n_restore):
                            s_item = settings.soft_items[idx]
                            snap = pre_build_slot_snapshots[idx]
                            if snap.get("has_cage_obj"):
                                try:
                                    cur_cage = getattr(s_item, "cage_obj", None)
                                    if _is_live_object(cur_cage):
                                        cur_cid = _obj_identity(cur_cage)
                                        if cur_cid not in pre_build_all_obj_ids:
                                            stray_cages[cur_cid] = cur_cage
                                except Exception:
                                    _add_restore_warning(f"Failed to inspect reused slot {idx} cage during rollback.")
                                try:
                                    s_item.cage_obj = snap["cage_obj"]
                                except Exception:
                                    _add_restore_warning(f"Failed to restore cage_obj on pre-build slot {idx}.")
                            if snap.get("has_target_body_obj"):
                                try:
                                    s_item.target_body_obj = snap["target_body_obj"]
                                except Exception:
                                    _add_restore_warning(f"Failed to restore target_body_obj on pre-build slot {idx}.")
                            if snap.get("has_target_vgroup"):
                                try:
                                    s_item.target_vgroup = str(snap["target_vgroup"])
                                except Exception:
                                    _add_restore_warning(f"Failed to restore target_vgroup on pre-build slot {idx}.")
                            mat_snap = snap.get("mat")
                            if isinstance(mat_snap, dict):
                                for attr in _MATERIAL_RESTORE_ORDER:
                                    if attr in mat_snap:
                                        try:
                                            setattr(s_item, attr, mat_snap[attr])
                                        except Exception:
                                            _add_restore_warning(f"Failed to restore {attr} on pre-build slot {idx}.")
                except Exception:
                    _add_restore_warning("Failed to restore pre-build slot attributes after refine_soft_region error.")

                # P1-07b-7: Remove ONLY the appended tail [pre_build_count:] (never delete original slots on realloc!)
                for idx in range(len(settings.soft_items) - 1, pre_build_count - 1, -1):
                    try:
                        s_item = settings.soft_items[idx]
                        c_obj = getattr(s_item, "cage_obj", None)
                        if _is_live_object(c_obj):
                            cid = _obj_identity(c_obj)
                            if cid not in pre_build_all_obj_ids:
                                stray_cages[cid] = c_obj
                        settings.soft_items.remove(idx)
                    except Exception:
                        _add_restore_warning("Failed to roll back newly appended replacement slot after refine_soft_region error.")

                # P1-07b-6: Also include newly created soft cages explicitly named in summary["cages"]
                # (NEVER sweep arbitrary unrelated objects like a newly rebuilt proxy_collider!).
                if built_names:
                    try:
                        data_objs = getattr(bpy.data, "objects", None)
                        for bname in built_names:
                            c_obj = None
                            if data_objs is not None and hasattr(data_objs, "get") and callable(data_objs.get):
                                cand = data_objs.get(bname)
                                if _is_live_object(cand) and getattr(cand, "name", "") == bname:
                                    c_obj = cand
                            if c_obj is None and data_objs is not None:
                                for cand in data_objs:
                                    if _is_live_object(cand) and getattr(cand, "name", "") == bname:
                                        c_obj = cand
                                        break
                            if _is_live_object(c_obj):
                                cid = _obj_identity(c_obj)
                                if cid not in pre_build_all_obj_ids:
                                    stray_cages[cid] = c_obj
                    except Exception:
                        _add_restore_warning("Failed to inspect built_names cages during pre-commit rollback.")

                if has_soft_active_idx:
                    try:
                        settings.soft_active_index = prev_soft_active_index
                    except Exception:
                        _add_restore_warning("Failed to restore soft_active_index after refine_soft_region error.")

                # P1-07b-6a + P1-07b-6b: Use shared surviving-reference & native datablock dependency inspection
                # across ALL scenes WITHOUT swallowing errors.
                if stray_cages:
                    ref_scan_ok = True
                    surviving_ids: set[int] = set()
                    all_sc_rb: list[object] = []
                    try:
                        surviving_ids, all_sc_rb = _collect_surviving_scene_obj_ids(settings)
                    except Exception:
                        ref_scan_ok = False
                        _add_restore_warning("Skipped deleting stray cages due to incomplete surviving-reference inspection.")

                    if ref_scan_ok:
                        protected_rb_ids = surviving_ids | pre_build_all_obj_ids
                        for cid, c_obj in stray_cages.items():
                            if not _is_live_object(c_obj):
                                continue
                            if not _is_obj_safe_to_delete_globally(
                                c_obj,
                                ctx,
                                settings,
                                protected_rb_ids,
                                all_sc_rb,
                                warnings_out=restore_warnings,
                            ):
                                continue
                            try:
                                od = getattr(c_obj, "data", None)
                                bpy.data.objects.remove(c_obj, do_unlink=True)
                                if od is not None and _obj_identity(od) not in pre_build_all_mesh_ids:
                                    swapped_new_meshes[_obj_identity(od)] = od
                            except Exception:
                                _add_restore_warning("Failed to remove newly created stray cage after refine_soft_region error.")

                # P2-07: Guard each newly created 0-user mesh check & removal individually
                for mid, m_obj in swapped_new_meshes.items():
                    if mid in pre_build_all_mesh_ids:
                        continue
                    try:
                        if getattr(m_obj, "users", 0) == 0 and not getattr(m_obj, "use_fake_user", False):
                            bpy.data.meshes.remove(m_obj)
                    except Exception:
                        _add_restore_warning("Failed to remove newly created orphan mesh after refine_soft_region error.")
            if prev_auto_kpa is not None and has_auto_kpa:
                try:
                    settings.auto_cage_young_kpa = prev_auto_kpa
                except Exception:
                    _add_restore_warning("Failed to restore auto_cage_young_kpa after refine_soft_region error.")
            if not _restore_interaction_state(ctx, prev_interaction):
                _add_restore_warning("Failed to restore prior Blender interaction state after refine_soft_region error.")
            raise

        if not rebuild_v:
            if not _restore_interaction_state(ctx, prev_interaction):
                _add_restore_warning("Failed to restore prior Blender interaction state after dry-run refinement.")
                raise RuntimeError("Failed to restore prior Blender interaction state after dry-run refinement.")

        payload: dict[str, object] = {
            "op": "api.refine_soft_region",
            "ok": True,
            "region_family": family_name,
            "source_vgroups": vg_names,
            "before_verts": before_verts,
            "after_verts": after_verts,
            "mirrored": mirror_v,
            "rebuilt": rebuild_v,
            "feather_rings": feather_v,
            "cages": _json_safe(cages),
            "replaced_slots": replaced_slots,
        }
        if not rebuild_v:
            payload["selected_vert_indices"] = sorted_sel
        if restore_warnings:
            payload["restore_warning"] = "; ".join(restore_warnings)
        payload["live_preview_stopped"] = bool(lp_guard.get("was_active", False))
        return _store_last_report(settings, payload)
    except Exception as exc:
        err_payload = {"op": "api.refine_soft_region", "ok": False, "error": str(exc)}
        if restore_warnings:
            err_payload["restore_warning"] = "; ".join(restore_warnings)
        _store_last_report(settings, err_payload)
        raise


def enter_manual_selection(
    purpose: str = "SOFT_REFINE",
    *,
    region_family: str = "",
    clear_selection: bool = False,
    brush_mode: str = "ADD",
    brush_radius: int = 35,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Enter interactive body Edit-Mode selection for human+LLM co-editing workflows."""
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    restore_warning: str | None = None
    try:
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.enter_manual_selection")
        _require_live_preview_stopped_ok("enter_manual_selection", lp_guard)
        purpose_u = _validated_enum(purpose, "purpose", _MANUAL_SELECTION_PURPOSES)
        brush_mode_u = _validated_enum(brush_mode, "brush_mode", _BRUSH_MODES)
        clear_v = _validated_bool(clear_selection, "clear_selection")
        radius_v = _validated_int(brush_radius, "brush_radius", min_val=_BRUSH_RADIUS_MIN, max_val=_BRUSH_RADIUS_MAX)

        body_obj = settings.body_object
        if body_obj is None or body_obj.type != "MESH":
            raise ValueError("Assign settings.body_object first.")

        # P1-04: Snapshot complete enclosing transaction state BEFORE any mutation or sub-operator
        # so failure in any step restores exact prior selection, active object, mode, body/helper
        # visibility, settings, and mesh selection regardless of prior body/context mode — while
        # avoiding unnecessary mode_set calls if an early failure never mutated mode/selection.
        from . import express_tools as _et  # noqa: PLC0415

        vl = getattr(ctx, "view_layer", None)
        prev_interaction = _snapshot_interaction_state(ctx, body_obj)
        prev_body_mode = str(prev_interaction["prev_body_mode"])
        ts_obj = getattr(ctx, "tool_settings", None)
        prev_mesh_select_mode = (
            tuple(ts_obj.mesh_select_mode)
            if (ts_obj is not None and hasattr(ts_obj, "mesh_select_mode"))
            else None
        )
        has_body_hide_vp = hasattr(body_obj, "hide_viewport")
        prev_body_hide_vp = bool(getattr(body_obj, "hide_viewport", False)) if has_body_hide_vp else None
        prev_body_hide_get: bool | None = None
        if callable(getattr(body_obj, "hide_get", None)):
            try:
                prev_body_hide_get = (
                    bool(body_obj.hide_get(view_layer=vl)) if vl is not None else bool(body_obj.hide_get())
                )
            except TypeError:
                try:
                    prev_body_hide_get = bool(body_obj.hide_get())
                except Exception:
                    prev_body_hide_get = None
            except Exception:
                prev_body_hide_get = None

        prev_suspended_helper_names = set(getattr(_et, "_EDIT_SUSPENDED_HELPER_NAMES", set()) or ())
        prev_helper_vis: list[tuple[bpy.types.Object, bool | None, bool | None, bool | None]] = []
        seen_helper_ids: set[int] = set()
        helper_candidates: list[bpy.types.Object] = []
        for s_item in getattr(settings, "soft_items", ()) or ():
            c_obj = getattr(s_item, "cage_obj", None)
            if _is_live_object(c_obj):
                helper_candidates.append(c_obj)
        proxy_raw = getattr(settings, "proxy_collider", None)
        if _is_live_object(proxy_raw):
            helper_candidates.append(proxy_raw)
        for h_obj in helper_candidates:
            hid = _obj_identity(h_obj)
            if hid in seen_helper_ids:
                continue
            seen_helper_ids.add(hid)
            h_vp = bool(getattr(h_obj, "hide_viewport", False)) if hasattr(h_obj, "hide_viewport") else None
            h_ren = bool(getattr(h_obj, "hide_render", False)) if hasattr(h_obj, "hide_render") else None
            h_get: bool | None = None
            if callable(getattr(h_obj, "hide_get", None)):
                try:
                    h_get = bool(h_obj.hide_get(view_layer=vl)) if vl is not None else bool(h_obj.hide_get())
                except TypeError:
                    try:
                        h_get = bool(h_obj.hide_get())
                    except Exception:
                        h_get = None
                except Exception:
                    h_get = None
            prev_helper_vis.append((h_obj, h_vp, h_ren, h_get))

        has_radius = hasattr(settings, "selection_brush_radius")
        prev_brush_radius = int(settings.selection_brush_radius) if has_radius else None
        has_purpose = hasattr(settings, "body_edit_purpose")
        prev_edit_purpose = str(getattr(settings, "body_edit_purpose", "NONE") or "NONE")
        has_reg_name = hasattr(settings, "selection_region_name")
        prev_region_name = str(getattr(settings, "selection_region_name", "Custom")) if has_reg_name else None
        has_soft_idx = hasattr(settings, "soft_active_index")
        prev_soft_idx = int(getattr(settings, "soft_active_index", 0)) if has_soft_idx else None
        prev_mesh_selection = _snapshot_body_mesh_selection(body_obj)
        if not prev_mesh_selection.get("ok", False):
            raise RuntimeError(f"Could not snapshot body mesh selection on '{body_obj.name}'.")
        entered_edit_session = False

        try:
            if has_radius:
                settings.selection_brush_radius = radius_v

            if purpose_u == "SOFT_REFINE":
                op_ret = bpy.ops.nedo.load_soft_selection(region_family=str(region_family or ""))
                if "FINISHED" not in op_ret:
                    rep = get_last_report(ctx)
                    err = str(rep.get("error") or f"Failed to load soft region '{region_family}' for editing.")
                    raise RuntimeError(err)
                entered_edit_session = True
                if clear_v:
                    clr_ret = bpy.ops.nedo.clear_body_selection()
                    if "FINISHED" not in clr_ret:
                        rep = get_last_report(ctx)
                        raise RuntimeError(str(rep.get("error") or "Failed to clear body selection."))
            else:
                if getattr(body_obj, "mode", "OBJECT") != "EDIT":
                    op_ret = bpy.ops.nedo.toggle_body_edit_mode(clear_selection=clear_v, purpose=purpose_u)
                    if "FINISHED" not in op_ret:
                        rep = get_last_report(ctx)
                        err = str(rep.get("error") or "Failed to enter body Edit Mode.")
                        raise RuntimeError(err)
                    entered_edit_session = True
                else:
                    if has_purpose:
                        settings.body_edit_purpose = purpose_u
                    if clear_v:
                        clr_ret = bpy.ops.nedo.clear_body_selection()
                        if "FINISHED" not in clr_ret:
                            rep = get_last_report(ctx)
                            raise RuntimeError(str(rep.get("error") or "Failed to clear body selection."))

            brush_ret = bpy.ops.nedo.set_selection_brush(mode=brush_mode_u)
            if "FINISHED" not in brush_ret:
                rep = get_last_report(ctx)
                err = str(rep.get("error") or f"Failed to set selection brush mode '{brush_mode_u}'.")
                raise RuntimeError(err)
        except Exception:
            restore_ok = True

            # 1. Restore settings properties (each guarded so one failure never aborts later stages)
            try:
                if has_radius and prev_brush_radius is not None:
                    settings.selection_brush_radius = prev_brush_radius
            except Exception:
                restore_ok = False
            try:
                if has_purpose:
                    settings.body_edit_purpose = prev_edit_purpose
            except Exception:
                restore_ok = False
            try:
                if has_reg_name and prev_region_name is not None:
                    settings.selection_region_name = prev_region_name
            except Exception:
                restore_ok = False
            try:
                if has_soft_idx and prev_soft_idx is not None:
                    settings.soft_active_index = prev_soft_idx
            except Exception:
                restore_ok = False

            # 2. If prior body mode was NOT EDIT, restore body mesh selection in Object Mode
            # (guarded against invalidated body_obj raising ReferenceError).
            if prev_body_mode.upper() != "EDIT":
                try:
                    if not _is_live_object(body_obj):
                        restore_ok = False
                    else:
                        if str(getattr(body_obj, "mode", "OBJECT") or "OBJECT").upper() == "EDIT":
                            ret_m = bpy.ops.object.mode_set(mode="OBJECT")
                            if not (isinstance(ret_m, (set, frozenset)) and "FINISHED" in ret_m):
                                restore_ok = False
                        if _snapshot_body_mesh_selection(body_obj) != prev_mesh_selection:
                            if not _restore_body_mesh_selection(body_obj, prev_mesh_selection):
                                restore_ok = False
                except Exception:
                    restore_ok = False

            # 3. Restore body visibility & exact per-helper visibility (guarded per object against ReferenceError)
            try:
                if not _is_live_object(body_obj):
                    restore_ok = False
                else:
                    if has_body_hide_vp and prev_body_hide_vp is not None:
                        if bool(getattr(body_obj, "hide_viewport", False)) != prev_body_hide_vp:
                            body_obj.hide_viewport = prev_body_hide_vp
                    if prev_body_hide_get is not None and callable(getattr(body_obj, "hide_set", None)):
                        try:
                            if vl is not None:
                                body_obj.hide_set(prev_body_hide_get, view_layer=vl)
                            else:
                                body_obj.hide_set(prev_body_hide_get)
                        except TypeError:
                            body_obj.hide_set(prev_body_hide_get)
            except Exception:
                restore_ok = False

            cur_suspended_names: set[str] = set()
            try:
                cur_suspended_names = set(getattr(_et, "_EDIT_SUSPENDED_HELPER_NAMES", set()) or ())
                if entered_edit_session or cur_suspended_names != prev_suspended_helper_names:
                    _et.restore_helpers_after_body_edit(ctx, settings)
            except Exception:
                restore_ok = False
            try:
                susp_set = getattr(_et, "_EDIT_SUSPENDED_HELPER_NAMES", None)
                if isinstance(susp_set, set):
                    susp_set.clear()
                    susp_set.update(prev_suspended_helper_names)
            except Exception:
                restore_ok = False

            for h_obj, h_vp, h_ren, h_get in prev_helper_vis:
                try:
                    if not _is_live_object(h_obj):
                        restore_ok = False
                        continue
                    if h_vp is not None and hasattr(h_obj, "hide_viewport"):
                        h_obj.hide_viewport = h_vp
                    if h_ren is not None and hasattr(h_obj, "hide_render"):
                        h_obj.hide_render = h_ren
                    if h_get is not None and callable(getattr(h_obj, "hide_set", None)):
                        try:
                            if vl is not None:
                                h_obj.hide_set(h_get, view_layer=vl)
                            else:
                                h_obj.hide_set(h_get)
                        except TypeError:
                            h_obj.hide_set(h_get)
                except Exception:
                    restore_ok = False

            if entered_edit_session or cur_suspended_names != prev_suspended_helper_names or prev_helper_vis:
                try:
                    _et.invalidate_helper_overlay_cache()
                except Exception:
                    restore_ok = False

            # 4. ALWAYS run _restore_interaction_state (never skipped even if body_obj / h_obj died above)
            try:
                if not _restore_interaction_state(ctx, prev_interaction):
                    restore_ok = False
            except Exception:
                restore_ok = False

            # 5. If prior body mode was EDIT, restore live Edit BMesh selection, faces.active & select_history
            if prev_body_mode.upper() == "EDIT":
                try:
                    if not _is_live_object(body_obj):
                        restore_ok = False
                    elif _snapshot_body_mesh_selection(body_obj) != prev_mesh_selection:
                        if not _restore_body_mesh_selection(body_obj, prev_mesh_selection):
                            restore_ok = False
                except Exception:
                    restore_ok = False

            # 6. Restore mesh_select_mode last (only if mutated)
            if prev_mesh_select_mode is not None and ts_obj is not None:
                try:
                    if hasattr(ts_obj, "mesh_select_mode") and tuple(ts_obj.mesh_select_mode) != prev_mesh_select_mode:
                        ts_obj.mesh_select_mode = prev_mesh_select_mode
                except Exception:
                    restore_ok = False

            if not restore_ok:
                restore_warning = "Failed to restore prior Blender interaction state after enter_manual_selection error."
            raise

        try:
            sel_count = len(_read_edit_or_obj_selection(body_obj))
        except Exception:
            sel_count = 0

        return _store_last_report(
            settings,
            {
                "op": "api.enter_manual_selection",
                "ok": True,
                "body": body_obj.name,
                "mode": str(getattr(body_obj, "mode", "EDIT")),
                "purpose": str(getattr(settings, "body_edit_purpose", purpose_u)),
                "region_family": str(getattr(settings, "selection_region_name", region_family) or ""),
                "brush_mode": brush_mode_u,
                "brush_radius": int(getattr(settings, "selection_brush_radius", radius_v)),
                "selected_verts": sel_count,
                "live_preview_stopped": bool(lp_guard.get("was_active", False)),
            },
        )
    except Exception as exc:
        err_payload = {"op": "api.enter_manual_selection", "ok": False, "error": str(exc)}
        if restore_warning:
            err_payload["restore_warning"] = restore_warning
        _store_last_report(settings, err_payload)
        raise


def exit_manual_selection(
    *,
    apply: bool = False,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Exit body Edit-Mode manual selection, optionally applying it to rebuild soft cages or collider."""
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.exit_manual_selection")
        _require_live_preview_stopped_ok("exit_manual_selection", lp_guard)
        apply_v = _validated_bool(apply, "apply")
        body_obj = settings.body_object
        prev_purpose = str(getattr(settings, "body_edit_purpose", "NONE") or "NONE")
        op_report: dict[str, object] = {}

        if apply_v:
            if prev_purpose == "COLLIDER":
                op_ret = bpy.ops.nedo.set_collider_from_selection(action="INCLUDE")
                fail_msg = "Failed to apply selection to proxy collider."
            else:
                op_ret = bpy.ops.nedo.build_soft_from_selection()
                fail_msg = "Failed to build soft cages from manual selection."
            op_report = get_last_report(ctx)
            if "FINISHED" not in op_ret:
                raise RuntimeError(str(op_report.get("error") or fail_msg))
        else:
            op_ret = bpy.ops.nedo.cancel_body_edit()
            op_report = get_last_report(ctx)
            if "FINISHED" not in op_ret:
                raise RuntimeError(str(op_report.get("error") or "Failed to exit body Edit Mode."))

        return _store_last_report(
            settings,
            {
                "op": "api.exit_manual_selection",
                "ok": True,
                "applied": apply_v,
                "previous_purpose": prev_purpose,
                "body": body_obj.name if body_obj is not None else None,
                "mode": str(getattr(body_obj, "mode", "OBJECT")) if body_obj is not None else "OBJECT",
                "purpose": str(getattr(settings, "body_edit_purpose", "NONE")),
                "result": _json_safe(op_report) if apply_v else {},
                "live_preview_stopped": bool(lp_guard.get("was_active", False)),
            },
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.exit_manual_selection", "ok": False, "error": str(exc)})
        raise


def set_helper_visibility(
    *,
    soft_cages: bool | None = None,
    proxy: bool | None = None,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Independently show or hide soft-body cages (purple) and proxy collider (cyan)."""
    from .express_tools import hide_helper_keep_depsgraph, show_helper_wireframe  # noqa: PLC0415

    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        soft_v = _validated_bool(soft_cages, "soft_cages") if soft_cages is not None else None
        proxy_v = _validated_bool(proxy, "proxy") if proxy is not None else None

        if soft_v is not None:
            seen_ids: set[int] = set()
            for s_item in getattr(settings, "soft_items", ()) or ():
                cage = getattr(s_item, "cage_obj", None)
                if not _is_live_object(cage):
                    continue
                try:
                    key = int(cage.as_pointer())
                except Exception:
                    key = id(cage)
                if key in seen_ids:
                    continue
                seen_ids.add(key)
                if soft_v:
                    show_helper_wireframe(ctx, cage, role="SOFT_CAGE")
                else:
                    hide_helper_keep_depsgraph(ctx, cage)

        proxy_raw = getattr(settings, "proxy_collider", None)
        proxy_obj = proxy_raw if _is_live_object(proxy_raw) else None
        if proxy_v is not None and proxy_obj is not None:
            if proxy_v:
                show_helper_wireframe(ctx, proxy_obj, role="PROXY")
            else:
                hide_helper_keep_depsgraph(ctx, proxy_obj)

        if soft_v is not None or proxy_v is not None:
            _tag_view3d_redraw_safe()

        vis = _collect_helper_visibility(ctx, settings)
        return _store_last_report(settings, {"op": "api.set_helper_visibility", "ok": True, **vis})
    except Exception as exc:
        _store_last_report(settings, {"op": "api.set_helper_visibility", "ok": False, "error": str(exc)})
        raise


def _find_soft_slot(settings, soft: str | int | bpy.types.Object):
    """Resolve a registered NedoSoftItem from an index, cage object, or cage object name."""
    if isinstance(soft, (int, np.integer)) and not isinstance(soft, bool):
        idx = int(soft)
        if not 0 <= idx < len(settings.soft_items):
            raise ValueError(f"Soft item index {idx} is out of range (0..{len(settings.soft_items) - 1}).")
        return idx, settings.soft_items[idx]
    name = soft if isinstance(soft, str) else getattr(soft, "name", None)
    for idx, item in enumerate(settings.soft_items):
        if item.cage_obj is not None and item.cage_obj.name == name:
            return idx, item
    raise ValueError(f"Soft item '{name}' is not registered; build soft cages first.")


def configure_soft_item(
    soft: str | int | bpy.types.Object,
    *,
    young_kpa: float | None = None,
    density: float | None = None,
    gravity_scale: float | None = None,
    pin_attachment_mode: str | None = None,
    tissue_preset: str | None = None,
    tissue_surface_softness: float | None = None,
    tissue_core_firmness: float | None = None,
    tissue_upper_support: float | None = None,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Update an already-registered soft-body item (only non-``None`` arguments are changed)."""
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        clamped_kpa: float | None = None
        if young_kpa is not None:
            raw_kpa = float(young_kpa)
            if not math.isfinite(raw_kpa):
                raise ValueError(f"young_kpa must be finite, got {young_kpa!r}.")
            clamped_kpa = _clamp_kpa(raw_kpa)
        density_v = _validated_soft_density(density) if density is not None else None
        gravity_v = _validated_gravity_scale(gravity_scale) if gravity_scale is not None else None
        attach_v = _validated_pin_attachment_mode(pin_attachment_mode) if pin_attachment_mode is not None else None
        tissue_preset_v = _validated_tissue_preset(tissue_preset) if tissue_preset is not None else None
        surf_v = (
            _validated_unit_factor(tissue_surface_softness, "tissue_surface_softness")
            if tissue_surface_softness is not None
            else None
        )
        core_v = (
            _validated_unit_factor(tissue_core_firmness, "tissue_core_firmness")
            if tissue_core_firmness is not None
            else None
        )
        upper_v = (
            _validated_unit_factor(tissue_upper_support, "tissue_upper_support")
            if tissue_upper_support is not None
            else None
        )

        idx, slot = _find_soft_slot(settings, soft)
        if attach_v is not None and attach_v != slot.pin_attachment_mode:
            lp_guard = ensure_live_preview_stopped(ctx, reason="api.configure_soft_item")
            _require_live_preview_stopped_ok("configure_soft_item", lp_guard)
            idx, slot = _find_soft_slot(settings, soft)
        if clamped_kpa is not None:
            slot.young_modulus_kpa = clamped_kpa
        if density_v is not None:
            slot.density = density_v
        if gravity_v is not None:
            slot.gravity_scale = gravity_v
        if attach_v is not None:
            slot.pin_attachment_mode = attach_v
        if tissue_preset_v is not None:
            slot.tissue_preset = tissue_preset_v
        if surf_v is not None:
            slot.tissue_surface_softness = surf_v
        if core_v is not None:
            slot.tissue_core_firmness = core_v
        if upper_v is not None:
            slot.tissue_upper_support = upper_v

        return _store_last_report(
            settings,
            {
                "op": "api.configure_soft_item",
                "ok": True,
                "index": idx,
                "cage": slot.cage_obj.name if slot.cage_obj else None,
                "young_modulus_kpa": round(float(slot.young_modulus_kpa), 3),
                "density": round(float(slot.density), 2),
                "gravity_scale": round(float(slot.gravity_scale), 3),
                "pin_attachment_mode": str(slot.pin_attachment_mode),
                "tissue_preset": str(slot.tissue_preset),
                "tissue_surface_softness": round(float(slot.tissue_surface_softness), 3),
                "tissue_core_firmness": round(float(slot.tissue_core_firmness), 3),
                "tissue_upper_support": round(float(slot.tissue_upper_support), 3),
            },
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.configure_soft_item", "ok": False, "error": str(exc)})
        raise


def configure_solver(
    *,
    execution_mode: str | None = None,
    frame_start: int | None = None,
    frame_end: int | None = None,
    global_soft_damping: float | None = None,
    global_poisson: float | None = None,
    closeup_volume_bulk_pa: float | None = None,
    closeup_volume_mode: str | None = None,
    body_contact_surface_samples: bool | None = None,
    substeps: int | None = None,
    iterations: int | None = None,
    normalization_mode: str | None = None,
    recess_mode: str | None = None,
    soft_cache_influence: float | None = None,
    draft_mode: bool | None = None,
    body_contact_radius: float | None = None,
    cloth_contact_radius: float | None = None,
    ground_enabled: bool | None = None,
    ground_z: float | None = None,
    ground_friction: float | None = None,
    stitch_stiffness: float | None = None,
    pre_roll_seconds: float | None = None,
    preroll_frames: int | None = None,
    initial_overlap_exemption: bool | None = None,
    broadphase_pair_capacity: int | None = None,
    broadphase_component_filter: bool | None = None,
    soft_pinch_recovery: bool | None = None,
    global_friction: float | None = None,
    global_damping_rate: float | None = None,
    use_post_release_friction: bool | None = None,
    post_release_friction: float | None = None,
    post_release_frame: int | None = None,
    cloth_clearance_gap_mm: float | None = None,
    pin_mode: str | None = None,
    relative_damping: bool | None = None,
    short_tet_contact_filter: bool | None = None,
    cage_diagnostics: bool | None = None,
    sparse_target_transfer: bool | None = None,
    fixed_baseline: bool | None = None,
    fixed_baseline_path: str | None = None,
    live_preview_transport_normals: bool | None = None,
    keep_remote_runtime: bool | None = None,
    reuse_remote_runtime: str | None = None,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Strictly validate and update scene-level solver settings atomically (all-or-nothing)."""
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        # 1. Validate EVERY passed parameter before mutating settings
        updates: list[tuple[str, object]] = []
        validated: dict[str, object] = {}
        for name, val, choices in (
            ("execution_mode", execution_mode, _EXECUTION_MODES),
            ("normalization_mode", normalization_mode, _NORMALIZATION_MODES),
            ("recess_mode", recess_mode, _RECESS_MODES),
            ("pin_mode", pin_mode, _PIN_MODES),
            ("closeup_volume_mode", closeup_volume_mode, _CLOSEUP_VOLUME_MODES),
        ):
            if val is not None:
                validated[name] = _validated_enum(val, name, choices)
        for name, val, lo, hi in (
            ("frame_start", frame_start, 0, _BLENDER_MAXFRAME),
            ("frame_end", frame_end, 1, _BLENDER_MAXFRAME),
            ("substeps", substeps, _SOLVER_SUBSTEPS_MIN, _SOLVER_SUBSTEPS_MAX),
            ("iterations", iterations, _SOLVER_ITERATIONS_MIN, _SOLVER_ITERATIONS_MAX),
            ("post_release_frame", post_release_frame, -1, _BLENDER_MAXFRAME),
            ("preroll_frames", preroll_frames, 0, 30),
            ("broadphase_pair_capacity", broadphase_pair_capacity, 524288, 2097152),
        ):
            if val is not None:
                validated[name] = _validated_int(val, name, min_val=lo, max_val=hi)
        eff_start = int(validated["frame_start"]) if "frame_start" in validated else int(settings.frame_start)
        eff_end = int(validated["frame_end"]) if "frame_end" in validated else int(settings.frame_end)
        if eff_end < eff_start:
            raise ValueError(f"frame_end ({eff_end}) must be >= frame_start ({eff_start}).")
        for name, val, lo, hi in (
            ("global_soft_damping", global_soft_damping, _SOLVER_DAMPING_MIN, _SOLVER_DAMPING_MAX),
            ("global_poisson", global_poisson, _SOLVER_POISSON_MIN, _SOLVER_POISSON_MAX),
            ("closeup_volume_bulk_pa", closeup_volume_bulk_pa, 0.0, 1000000.0),
            ("soft_cache_influence", soft_cache_influence, 0.0, 1.0),
            ("body_contact_radius", body_contact_radius, _CONTACT_RADIUS_MIN, _CONTACT_RADIUS_MAX),
            ("cloth_contact_radius", cloth_contact_radius, _CONTACT_RADIUS_MIN, _CONTACT_RADIUS_MAX),
            ("ground_z", ground_z, None, None),
            ("ground_friction", ground_friction, 0.0, None),
            ("stitch_stiffness", stitch_stiffness, 1.0, None),
            ("pre_roll_seconds", pre_roll_seconds, _PRE_ROLL_MIN, _PRE_ROLL_MAX),
            ("global_friction", global_friction, _FRICTION_MIN, _FRICTION_MAX),
            ("global_damping_rate", global_damping_rate, _SOLVER_DAMPING_MIN, _SOLVER_DAMPING_MAX),
            ("post_release_friction", post_release_friction, _FRICTION_MIN, _FRICTION_MAX),
            ("cloth_clearance_gap_mm", cloth_clearance_gap_mm, _CLEARANCE_GAP_MM_MIN, _CLEARANCE_GAP_MM_MAX),
        ):
            if val is not None:
                validated[name] = _validated_float_range(val, name, min_val=lo, max_val=hi)
        for name, val in (
            ("draft_mode", draft_mode),
            ("ground_enabled", ground_enabled),
            ("initial_overlap_exemption", initial_overlap_exemption),
            ("broadphase_component_filter", broadphase_component_filter),
            ("soft_pinch_recovery", soft_pinch_recovery),
            ("body_contact_surface_samples", body_contact_surface_samples),
            ("use_post_release_friction", use_post_release_friction),
            ("relative_damping", relative_damping),
            ("short_tet_contact_filter", short_tet_contact_filter),
            ("cage_diagnostics", cage_diagnostics),
            ("sparse_target_transfer", sparse_target_transfer),
            ("fixed_baseline", fixed_baseline),
            ("keep_remote_runtime", keep_remote_runtime),
            ("live_preview_transport_normals", live_preview_transport_normals),
        ):
            if val is not None:
                validated[name] = _validated_bool(val, name)
        if getattr(settings, "is_running", False) and any(
                k in validated and validated[k] != getattr(settings, k)
                for k in ("broadphase_pair_capacity", "broadphase_component_filter", "soft_pinch_recovery",
                          "closeup_volume_bulk_pa", "closeup_volume_mode", "body_contact_surface_samples")):
            raise ValueError("Cannot change offline safety controls during a solve.")
        # Warm runtime configuration only updates local scene preferences. It must
        # never create/release a GPU or change the handle of an in-flight job.
        if reuse_remote_runtime is not None:
            from .gpudock_client import normalize_saved_runtime
            raw = _validated_str(reuse_remote_runtime, "reuse_remote_runtime").strip()
            handle = normalize_saved_runtime(raw)
            if raw and not handle:
                raise ValueError("Invalid Colab runtime name.")
            validated["reuse_remote_runtime"] = handle
        warm_fields = {"keep_remote_runtime", "reuse_remote_runtime"}
        if getattr(settings, "is_running", False) and any(
                key in validated and validated[key] != getattr(settings, key) for key in warm_fields):
            raise ValueError("Cannot change saved runtime configuration during a solve.")
        if fixed_baseline_path is not None:
            validated["fixed_baseline_path"] = _validated_str(fixed_baseline_path, "fixed_baseline_path")

        # Only the values actually serialized in _capture_param_snapshots
        # qualify for live hot updates. A no-op does not stop a preview.
        hot_fields = {"global_soft_damping", "global_poisson"}
        changed = {k for k, v in validated.items() if getattr(settings, k) != v}
        lp_guard = {"was_active": False}
        if changed - hot_fields - warm_fields:
            lp_guard = ensure_live_preview_stopped(ctx, reason="api.configure_solver")
            _require_live_preview_stopped_ok("configure_solver", lp_guard)
            start = int(validated.get("frame_start", settings.frame_start))
            end = int(validated.get("frame_end", settings.frame_end))
            if end < start:
                raise ValueError("Frame range changed while stopping preview.")

        # 2. Apply validated values atomically with full rollback on any RNA assignment failure
        updates = list(validated.items())
        prev_snapshot: list[tuple[str, object]] = []
        try:
            for attr, val in updates:
                prev_snapshot.append((attr, getattr(settings, attr)))
                setattr(settings, attr, val)
        except Exception:
            for attr, old_val in reversed(prev_snapshot):
                try:
                    setattr(settings, attr, old_val)
                except Exception:
                    pass
            raise

        return _store_last_report(
            settings,
            {
                "op": "api.configure_solver",
                "ok": True,
                "live_preview_stopped": bool(lp_guard.get("was_active", False)),
                "execution_mode": str(settings.execution_mode),
                "frame_start": int(settings.frame_start),
                "frame_end": int(settings.frame_end),
                "global_soft_damping": round(float(settings.global_soft_damping), 4),
                "global_poisson": round(float(settings.global_poisson), 4),
                "closeup_volume_bulk_pa": float(getattr(settings, "closeup_volume_bulk_pa", 0.0)),
                "closeup_volume_mode": str(getattr(settings, "closeup_volume_mode", "CAGE")),
                "body_contact_surface_samples": bool(getattr(settings, "body_contact_surface_samples", False)),
                "substeps": int(settings.substeps),
                "iterations": int(settings.iterations),
                "normalization_mode": str(settings.normalization_mode),
                "recess_mode": str(settings.recess_mode),
                "soft_cache_influence": round(float(settings.soft_cache_influence), 4),
                "draft_mode": bool(settings.draft_mode),
                "body_contact_radius": round(float(settings.body_contact_radius), 6),
                "cloth_contact_radius": round(float(settings.cloth_contact_radius), 6),
                "ground_enabled": bool(getattr(settings, "ground_enabled", False)),
                "ground_z": round(float(getattr(settings, "ground_z", 0.0)), 6),
                "ground_friction": round(float(getattr(settings, "ground_friction", 0.6)), 4),
                "stitch_stiffness": round(float(getattr(settings, "stitch_stiffness", 1000.0)), 4),
                "preroll_frames": int(getattr(settings, "preroll_frames", 0)),
                "initial_overlap_exemption": bool(getattr(settings, "initial_overlap_exemption", False)),
                "broadphase_pair_capacity": int(getattr(settings, "broadphase_pair_capacity", 524288)),
                "broadphase_component_filter": bool(getattr(settings, "broadphase_component_filter", False)),
                "soft_pinch_recovery": bool(getattr(settings, "soft_pinch_recovery", False)),
                "pre_roll_seconds": round(float(getattr(settings, "pre_roll_seconds", 0.6)), 4),
                "global_friction": round(float(getattr(settings, "global_friction", 0.6)), 4),
                "global_damping_rate": round(float(getattr(settings, "global_damping_rate", 1.5)), 4),
                "use_post_release_friction": bool(getattr(settings, "use_post_release_friction", False)),
                "post_release_friction": round(float(getattr(settings, "post_release_friction", 0.18)), 4),
                "post_release_frame": int(getattr(settings, "post_release_frame", -1)),
                "cloth_clearance_gap_mm": round(float(getattr(settings, "cloth_clearance_gap_mm", 2.5)), 4),
                "pin_mode": str(getattr(settings, "pin_mode", "OFF")),
                "relative_damping": bool(getattr(settings, "relative_damping", False)),
                "short_tet_contact_filter": bool(getattr(settings, "short_tet_contact_filter", False)),
                "cage_diagnostics": bool(getattr(settings, "cage_diagnostics", False)),
                "sparse_target_transfer": bool(getattr(settings, "sparse_target_transfer", False)),
                "fixed_baseline": bool(getattr(settings, "fixed_baseline", False)),
                "fixed_baseline_path": str(getattr(settings, "fixed_baseline_path", "")),
                "live_preview_transport_normals": bool(getattr(settings, "live_preview_transport_normals", False)),
                "keep_remote_runtime": bool(getattr(settings, "keep_remote_runtime", False)),
                "reuse_remote_runtime": str(getattr(settings, "reuse_remote_runtime", "")),
            },
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.configure_solver", "ok": False, "error": str(exc)})
        raise


def _normalize_pin_release_frame(value: int | None) -> int:
    """Map ``None``/negative values to ``-1`` (never) and keep non-negative Blender frames (including ``0``)."""
    if value is None:
        return -1
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"pin_release_frame must be an integer, got {value!r}.")
    iv = int(value)
    return iv if iv >= 0 else -1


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
    is a non-negative Blender frame including ``0`` (``-1`` = never release): the garment's Pin
    vertices follow the animation up to ``pin_release_frame - 1`` and are free from
    ``pin_release_frame`` on.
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
        if pin_vgroup is not None:
            _validated_str(pin_vgroup, "pin_vgroup")
        norm_rel = _normalize_pin_release_frame(_validated_int(pin_release_frame, "pin_release_frame", min_val=-1, max_val=_BLENDER_MAXFRAME))
        changes_group = existing_idx is not None and pin_vgroup is not None and pin_vgroup != settings.cloth_items[existing_idx].pin_vgroup
        if existing_idx is None or changes_group:
            _guard_cloth_control_change(ctx, settings, [c_obj], require_clean_scene=existing_idx is None)
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.add_cloth")
        _require_live_preview_stopped_ok("add_cloth", lp_guard)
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
        if not already_registered or norm_rel >= 0:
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
                "live_preview_stopped": bool(lp_guard.get("was_active", False)),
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
    preset: str | None = None,
    density: float | None = None,
    stretch_scale: float | None = None,
    bending_ke: float | None = None,
    shrink_ratio: float | None = None,
    shrink_start_frame: int | None = None,
    shrink_end_frame: int | None = None,
    shrink_group: str | None = None,
    seam_group_a: str | None = None,
    seam_group_b: str | None = None,
    seam_open_frame: int | None = None,
    strip_inner_shell: bool | None = None,
    sanitize_topology: bool | None = None,
    merge_distance_m: float | None = None,
    auto_clearance_mm: float | None = None,
    target_tris: int | None = None,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Strictly validate and atomically update an already-registered cloth item (only non-``None`` args)."""
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        # 1. Validate EVERY passed parameter before mutating the slot
        vals = _proxy_options(strip_inner_shell=strip_inner_shell, sanitize_topology=sanitize_topology,
                              merge_distance_m=merge_distance_m, auto_clearance_mm=auto_clearance_mm,
                              target_tris=target_tris)
        if preset is not None:
            vals["preset"] = _validated_enum(preset, "preset", _CLOTH_PRESETS)
        if pin_axes is not None:
            vals["pin_axes"] = _validated_pin_axes(pin_axes)
        if pin_stiffness is not None:
            vals["pin_stiffness"] = _validated_pin_stiffness(pin_stiffness)
        for name, val, lo, hi in (
            ("density", density, _CLOTH_DENSITY_MIN, _CLOTH_DENSITY_MAX),
            ("stretch_scale", stretch_scale, _CLOTH_STRETCH_SCALE_MIN, _CLOTH_STRETCH_SCALE_MAX),
            ("bending_ke", bending_ke, _CLOTH_BENDING_KE_MIN, _CLOTH_BENDING_KE_MAX),
            ("shrink_ratio", shrink_ratio, _CLOTH_SHRINK_RATIO_MIN, _CLOTH_SHRINK_RATIO_MAX),
        ):
            if val is not None:
                vals[name] = _validated_float_range(val, name, min_val=lo, max_val=hi)
        if pin_release_frame is not None:
            vals["pin_release_frame"] = _normalize_pin_release_frame(
                _validated_int(pin_release_frame, "pin_release_frame", min_val=-1, max_val=_BLENDER_MAXFRAME)
            )
        for name, val, lo in (
            ("shrink_start_frame", shrink_start_frame, 0),
            ("shrink_end_frame", shrink_end_frame, 0),
            ("seam_open_frame", seam_open_frame, -1),
        ):
            if val is not None:
                vals[name] = _validated_int(val, name, min_val=lo, max_val=_BLENDER_MAXFRAME)
        for name, val in (
            ("pin_vgroup", pin_vgroup),
            ("shrink_group", shrink_group),
            ("seam_group_a", seam_group_a),
            ("seam_group_b", seam_group_b),
        ):
            if val is not None:
                vals[name] = _validated_str(val, name)

        slot = next(
            (it for it in settings.cloth_items if it.obj is not None and it.obj.name == str(cloth_name)),
            None,
        )
        if slot is None:
            raise ValueError(f"Cloth '{cloth_name}' is not registered; call add_cloth first.")

        if "shrink_start_frame" in vals or "shrink_end_frame" in vals:
            eff_s = int(vals.get("shrink_start_frame", getattr(slot, "shrink_start_frame", 1)))
            eff_e = int(vals.get("shrink_end_frame", getattr(slot, "shrink_end_frame", 37)))
            if eff_e < eff_s:
                raise ValueError(f"shrink_end_frame ({eff_e}) must be >= shrink_start_frame ({eff_s}).")

        group_fields = {"pin_vgroup", "shrink_group", "seam_group_a", "seam_group_b"}
        anchor_changed = any(k in vals and vals[k] != getattr(slot, k, "") for k in group_fields)
        if anchor_changed:
            _guard_cloth_control_change(ctx, settings, [slot.obj])

        lp_guard = ensure_live_preview_stopped(ctx, reason="api.configure_cloth")
        _require_live_preview_stopped_ok("configure_cloth", lp_guard)
        if not any(it.obj is not None and it.obj == slot.obj for it in settings.cloth_items):
            raise ValueError("Cloth registration changed while stopping preview.")
        if anchor_changed:
            _guard_cloth_control_change(ctx, settings, [slot.obj])
        # 2. Deterministic order: preset defaults first, then explicit overrides
        preset_defaults = CLOTH_PRESETS.get(str(vals["preset"])) if "preset" in vals else None
        if preset_defaults is not None:
            for k in ("density", "stretch_scale", "bending_ke"):
                vals.setdefault(k, float(preset_defaults[k]))
        order = (
            "preset", "density", "stretch_scale", "bending_ke",
            "pin_vgroup", "pin_release_frame", "pin_stiffness", "pin_axes",
            "shrink_ratio", "shrink_start_frame", "shrink_end_frame", "shrink_group",
            "seam_group_a", "seam_group_b", "seam_open_frame",
            "strip_inner_shell", "sanitize_topology", "merge_distance_m", "auto_clearance_mm", "target_tris",
        )
        updates = [(k, vals[k]) for k in order if k in vals]

        # 3. Atomic snapshot rollback (restore preset first so update callbacks cannot clobber overrides)
        _missing = object()
        prev_snapshot: dict[str, object] = {}
        try:
            for attr, val in updates:
                if attr == "preset":
                    for p_attr in _CLOTH_PRESET_RESTORE_ORDER:
                        prev_snapshot.setdefault(p_attr, getattr(slot, p_attr, _missing))
                else:
                    prev_snapshot.setdefault(attr, getattr(slot, attr, _missing))
                setattr(slot, attr, val)
        except Exception:
            restored: set[str] = set()
            for p_attr in _CLOTH_PRESET_RESTORE_ORDER:
                if p_attr in prev_snapshot:
                    restored.add(p_attr)
                    if prev_snapshot[p_attr] is not _missing:
                        try:
                            setattr(slot, p_attr, prev_snapshot[p_attr])
                        except Exception:
                            pass
            for attr, old_val in reversed(list(prev_snapshot.items())):
                if attr not in restored and old_val is not _missing:
                    try:
                        setattr(slot, attr, old_val)
                    except Exception:
                        pass
            raise

        return _store_last_report(
            settings,
            {
                "op": "api.configure_cloth",
                "ok": True,
                "cloth": str(cloth_name),
                "preset": str(getattr(slot, "preset", "COTTON")),
                "density": round(float(getattr(slot, "density", 0.18)), 6),
                "stretch_scale": round(float(getattr(slot, "stretch_scale", 1.0)), 6),
                "bending_ke": float(getattr(slot, "bending_ke", 2.0e-4)),
                "pin_vgroup": str(getattr(slot, "pin_vgroup", "")),
                "pin_release_frame": int(getattr(slot, "pin_release_frame", -1)),
                "pin_stiffness": float(getattr(slot, "pin_stiffness", 0.0)),
                "pin_axes": str(getattr(slot, "pin_axes", "XYZ")),
                "shrink_ratio": round(float(getattr(slot, "shrink_ratio", 1.0)), 6),
                "shrink_start_frame": int(getattr(slot, "shrink_start_frame", 1)),
                "shrink_end_frame": int(getattr(slot, "shrink_end_frame", 37)),
                "shrink_group": str(getattr(slot, "shrink_group", "")),
                "seam_group_a": str(getattr(slot, "seam_group_a", "")),
                "seam_group_b": str(getattr(slot, "seam_group_b", "")),
                "seam_open_frame": int(getattr(slot, "seam_open_frame", -1)),
                **{key: getattr(slot, key, default) for key, default in _PROXY_DEFAULTS.items()},
                "live_preview_stopped": bool(lp_guard.get("was_active", False)),
            },
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.configure_cloth", "ok": False, "error": str(exc)})
        raise


def soft_body_only(*, context: bpy.types.Context | None = None) -> dict[str, object]:
    """Clear registered cloth_items non-destructively (keeping scene garment meshes intact)."""
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.soft_body_only")
        _require_live_preview_stopped_ok("soft_body_only", lp_guard)
        cleared_count = len(settings.cloth_items)
        from .cloth_proxy import clear_owned_cloth_followers, owned_proxy_state
        if getattr(settings, "is_running", False):
            raise ValueError("Stop the active solve before switching to soft-only.")
        restored = clear_owned_cloth_followers(ctx, settings) if owned_proxy_state(ctx.scene) else []
        if owned_proxy_state(ctx.scene):
            raise ValueError("Cloth proxy restoration requires attention; original registrations retained.")
        settings.cloth_items.clear()
        if hasattr(settings, "cross_stitch_items"):
            settings.cross_stitch_items.clear()
        if hasattr(settings, "cloth_active_index"):
            settings.cloth_active_index = 0
        if hasattr(settings, "cross_stitch_active_index"):
            settings.cross_stitch_active_index = 0
        soft_count = len(getattr(settings, "soft_items", ()) or ())
        return _store_last_report(
            settings,
            {
                "op": "api.soft_body_only",
                "ok": True,
                "cleared_count": int(cleared_count),
                "soft_count": int(soft_count),
                "restored_proxies": restored,
                "live_preview_stopped": bool(lp_guard.get("was_active", False)),
            },
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.soft_body_only", "ok": False, "error": str(exc)})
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
    ``settings.cloth_items``. ``break_frame`` is a non-negative Blender frame including ``0``
    (``-1`` keeps the stitch closed).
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
        brk = _validated_int(break_frame, "break_frame", min_val=-1, max_val=_BLENDER_MAXFRAME)
        _guard_cloth_control_change(ctx, settings, [settings.cloth_items[a].obj, settings.cloth_items[b].obj])
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.add_cross_stitch")
        _require_live_preview_stopped_ok("add_cross_stitch", lp_guard)
        item = settings.cross_stitch_items.add()
        item.cloth_a_index = a
        item.cloth_b_index = b
        item.vgroup_a = str(vgroup_a)
        item.vgroup_b = str(vgroup_b)
        item.break_frame = brk if brk >= 0 else -1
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
                "live_preview_stopped": bool(lp_guard.get("was_active", False)),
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
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.sync_rigid_cores")
        _require_live_preview_stopped_ok("sync_rigid_cores", lp_guard)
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
        return _store_last_report(
            settings,
            {"op": "api.sync_rigid_cores", "ok": True, "live_preview_stopped": bool(lp_guard.get("was_active", False)), **_json_safe(res)},
        )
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
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.sync_thin_garment")
        _require_live_preview_stopped_ok("sync_thin_garment", lp_guard)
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
            {
                "op": "api.sync_thin_garment",
                "ok": True,
                "garment": g_obj.name,
                "live_preview_stopped": bool(lp_guard.get("was_active", False)),
                **_json_safe(info),
            },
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
    tissue_preset: str | None = None,
    tissue_surface_softness: float | None = None,
    tissue_core_firmness: float | None = None,
    tissue_upper_support: float | None = None,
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
        # 1. Validate body, cloth & tissue inputs atomically BEFORE mutating scene state
        tissue_preset_v = _validated_tissue_preset(tissue_preset) if tissue_preset is not None else None
        surf_v = (
            _validated_unit_factor(tissue_surface_softness, "tissue_surface_softness")
            if tissue_surface_softness is not None
            else None
        )
        core_v = (
            _validated_unit_factor(tissue_core_firmness, "tissue_core_firmness")
            if tissue_core_firmness is not None
            else None
        )
        upper_v = (
            _validated_unit_factor(tissue_upper_support, "tissue_upper_support")
            if tissue_upper_support is not None
            else None
        )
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

        from .cloth_proxy import owned_proxy_state
        if owned_proxy_state(ctx.scene):
            raise ValueError("Restore Cloth Sources (api.restore_cloth_sources) before rebuilding character setup.")
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.setup_character")
        _require_live_preview_stopped_ok("setup_character", lp_guard)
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
                tissue_preset=tissue_preset_v,
                tissue_surface_softness=surf_v,
                tissue_core_firmness=core_v,
                tissue_upper_support=upper_v,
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
                "live_preview_stopped": bool(lp_guard.get("was_active", False)),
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
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.export_baked_cache")
        _require_live_preview_stopped_ok("export_baked_cache", lp_guard)
        res = _export_baked_cache_impl(
            ctx,
            settings,
            filepath,
            export_format=export_format,
            frame_start=frame_start,
            frame_end=frame_end,
            include_uncached=include_uncached,
        )
        return _store_last_report(
            settings,
            {"op": "api.export_baked_cache", "live_preview_stopped": bool(lp_guard.get("was_active", False)), **res},
        )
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
    from .cloth_proxy import guard_owned_cloth_mutation  # noqa: PLC0415
    from .express_tools import auto_pin_garment  # noqa: PLC0415

    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    guard_refusal: dict[str, object] | None = None
    try:
        body_obj = settings.body_object
        c_obj = bpy.data.objects.get(str(cloth_name))
        if c_obj is None or c_obj.type != "MESH":
            raise ValueError(f"Cloth mesh '{cloth_name}' not found.")
        guard_refusal = guard_owned_cloth_mutation(
            ctx,
            settings,
            targets=[c_obj],
            require_clean_scene=True,
        )
        if guard_refusal:
            raise ValueError(str(guard_refusal["error"]))
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.auto_pin_cloth")
        _require_live_preview_stopped_ok("auto_pin_cloth", lp_guard)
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
        return _store_last_report(
            settings,
            {"op": "api.auto_pin_cloth", "live_preview_stopped": bool(lp_guard.get("was_active", False)), **_json_safe(res)},
        )
    except Exception as exc:
        report: dict[str, object] = {"op": "api.auto_pin_cloth", "ok": False, "error": str(exc)}
        if guard_refusal:
            report["reason"] = guard_refusal["reason"]
            if guard_refusal.get("recovery_op"):
                report["recovery_op"] = guard_refusal["recovery_op"]
            if guard_refusal.get("affected_targets"):
                report["affected_targets"] = guard_refusal["affected_targets"]
        _store_last_report(settings, report)
        raise


def apply_test_motion(
    preset: str = "BOUNCE",
    *,
    frame_start: int = 1,
    frame_end: int = 60,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Apply a universal object-level test motion to the character armature or body."""
    from .express_tools import apply_test_motion as _apply_test_motion  # noqa: PLC0415

    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.apply_test_motion")
        _require_live_preview_stopped_ok("apply_test_motion", lp_guard)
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
        return _store_last_report(
            settings,
            {"op": "api.apply_test_motion", "live_preview_stopped": bool(lp_guard.get("was_active", False)), **_json_safe(res)},
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.apply_test_motion", "ok": False, "error": str(exc)})
        raise


def clear_test_motion(*, context: bpy.types.Context | None = None) -> dict[str, object]:
    """Remove any NeDO test motion and restore the character's original rest transform."""
    from .express_tools import clear_test_motion as _clear_test_motion  # noqa: PLC0415

    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.clear_test_motion")
        _require_live_preview_stopped_ok("clear_test_motion", lp_guard)
        body_obj = settings.body_object
        if body_obj is None or body_obj.type != "MESH":
            raise ValueError("Assign settings.body_object first.")
        res = _clear_test_motion(ctx, body_obj)
        return _store_last_report(
            settings,
            {"op": "api.clear_test_motion", "live_preview_stopped": bool(lp_guard.get("was_active", False)), **_json_safe(res)},
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.clear_test_motion", "ok": False, "error": str(exc)})
        raise


def run_preflight(
    *,
    deep: bool = False,
    initial_overlap_exemption: bool | None = None,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Execute standard or deep pre-flight validation and return structured issues."""
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        deep_v = _validated_bool(deep, "deep")
        previous = getattr(settings, "initial_overlap_exemption", False)
        override = None if initial_overlap_exemption is None else _validated_bool(
            initial_overlap_exemption, "initial_overlap_exemption")
        deep_v = deep_v or bool(previous if override is None else override)
        has_deep_attr = hasattr(settings, "deep_preflight")
        prev_deep = bool(getattr(settings, "deep_preflight", False))
        try:
            if override is not None:
                settings.initial_overlap_exemption = override
            if has_deep_attr:
                settings.deep_preflight = deep_v
            issues = run_preflight_structured(ctx, settings, deep=deep_v)
        finally:
            if has_deep_attr:
                settings.deep_preflight = prev_deep
            if override is not None:
                settings.initial_overlap_exemption = previous

        issue_dicts = [it.to_dict() for it in issues]
        errors = [str(it.message) for it in issues if it.severity == "error"]
        warnings = [str(it.message) for it in issues if it.severity == "warning"]
        ok = len(errors) == 0
        summary = (
            f"OK ({len(warnings)} warning(s))"
            if ok
            else f"FAILED ({len(errors)} error(s), {len(warnings)} warning(s))"
        )
        if hasattr(settings, "last_preflight_ok"):
            settings.last_preflight_ok = ok
        if hasattr(settings, "last_preflight_summary"):
            settings.last_preflight_summary = summary
        if hasattr(settings, "status_text"):
            settings.status_text = f"Pre-flight: {summary}"

        return _store_last_report(
            settings,
            {
                "op": "api.run_preflight",
                "ok": bool(ok),
                "deep": deep_v,
                "metrics": getattr(issues, "metrics", {}),
                "pair_summary": getattr(issues, "metrics", {}).get("pair_summary", {}),
                "summary": summary,
                "errors": errors,
                "warnings": warnings,
                "issues": issue_dicts,
            },
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.run_preflight", "ok": False, "error": str(exc)})
        raise


def fix_preflight_issue(
    code: str,
    *,
    target: str = "",
    auto_clearance_mm: float | None = None,
    allow_destructive: bool = False,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Run an automated 1-click fix for a structured preflight issue code and re-check."""
    from .express_tools import run_preflight_fix_and_recheck, preflight_proxy_refusal  # noqa: PLC0415

    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        destructive_ok = _validated_bool(allow_destructive, "allow_destructive")
        flags = {"allow_destructive": destructive_ok} if str(code).strip().upper() == "CLOTH_SELF_INTERSECT" else {}
        if auto_clearance_mm is not None:
            if str(code).strip().upper() == "CLOTH_CAGE_INTERSECT":
                code = "CLOTH_PROXY_AUTO_CLEARANCE"
            if str(code).strip().upper() != "CLOTH_PROXY_AUTO_CLEARANCE":
                raise ValueError("auto_clearance_mm requires the explicit CLOTH_PROXY_AUTO_CLEARANCE repair.")
            flags["auto_clearance_mm"] = _proxy_options(auto_clearance_mm=auto_clearance_mm)["auto_clearance_mm"]
        refusal = preflight_proxy_refusal(ctx, settings, code, target, **flags)
        if refusal:
            return _store_last_report(settings, {"op": "api.fix_preflight_issue", **refusal})
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.fix_preflight_issue")
        _require_live_preview_stopped_ok("fix_preflight_issue", lp_guard)
        res = run_preflight_fix_and_recheck(ctx, settings, str(code), target=str(target or ""), **flags)
        return _store_last_report(
            settings,
            {
                "op": "api.fix_preflight_issue",
                "ok": bool(res.get("ok", False)),
                "fix": _json_safe(res.get("fix", {})),
                "preflight_ok": bool(res.get("preflight_ok", False)),
                "deep_rechecked": bool(res.get("deep_rechecked", False)),
                "issues": res.get("issues", []),
                "live_preview_stopped": bool(lp_guard.get("was_active", False)),
                **({"error": str(res["error"])} if res.get("error") else {}),
                **({"recovery_op": res["recovery_op"]} if res.get("recovery_op") else {}),
            },
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.fix_preflight_issue", "ok": False, "error": str(exc)})
        raise


_DESTRUCTIVE_FIX_CODES = frozenset({"CLOTH_SELF_INTERSECT"})


def _batch_preflight_depth(settings, deep: bool | None) -> bool:
    """Resolve depth before the first new run overwrites the previous issue snapshot."""
    if deep is not None:
        return _validated_bool(deep, "deep")
    if getattr(settings, "deep_preflight", False):
        return True
    from .express_tools import DEEP_PREFLIGHT_ISSUE_CODES

    raw = getattr(settings, "last_preflight_issues_json", "")
    if not raw:
        return False
    try:
        rows = json.loads(raw)
    except (TypeError, ValueError):
        return True  # A damaged non-empty snapshot cannot establish this was a shallow run.
    if not isinstance(rows, list):
        return True
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("code"), str):
            return True
        code = row["code"]
        if code in DEEP_PREFLIGHT_ISSUE_CODES or code.startswith("DEEP_PREFLIGHT_") or code == "DEEP_SKIPPED":
            return True
    return False


def fix_all_preflight_issues(
    *,
    max_fixes: int = 12,
    deep: bool | None = None,
    allow_destructive: bool = False,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Fix each (code, target) at most once; preserve prior deep checks and skip soft-only conversion by default."""
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        limit = _validated_int(max_fixes, "max_fixes", min_val=1)
        deep_flag = _batch_preflight_depth(settings, deep)
        destructive_ok = _validated_bool(allow_destructive, "allow_destructive")
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.fix_all_preflight_issues")
        _require_live_preview_stopped_ok("fix_all_preflight_issues", lp_guard)
        current_issues = [it.to_dict() for it in run_preflight_structured(ctx, settings, deep=deep_flag)]

        fixed: list[dict[str, object]] = []
        failed: list[dict[str, object]] = []
        skipped: dict[tuple[str, str], dict[str, str]] = {}
        attempted_pairs: set[tuple[str, str]] = set()

        while True:
            ordered = sorted(
                current_issues,
                key=lambda it: 0 if str(it.get("severity", "")) == "error" else 1,
            )
            next_pair: tuple[str, str] | None = None
            for it in ordered:
                code = str(it.get("code", "") or "").strip()
                target = str(it.get("target", "") or "")
                details = it.get("details") if isinstance(it.get("details"), dict) else {}
                pair = (code, target)
                if code and (
                    details.get("proxy_readonly")
                    or details.get("recovery_op") == "nedo.restore_cloth_sources"
                ):
                    skipped.setdefault(
                        pair,
                        {
                            "code": code,
                            "target": target,
                            "reason": "owned_cloth_proxy_readonly",
                            "recovery_op": "nedo.restore_cloth_sources",
                        },
                    )
                    continue
                if not (bool(it.get("can_auto_fix", False)) and code):
                    continue
                if not destructive_ok and (code in _DESTRUCTIVE_FIX_CODES or it.get("fix_label_key") in {"fix_soft_only", "fix_remove_cloth"}):
                    skipped.setdefault(pair, {"code": code, "target": target,
                                              "reason": "destructive_fix_requires_opt_in"})
                    continue
                if next_pair is None and pair not in attempted_pairs:
                    next_pair = pair
            if next_pair is None or len(attempted_pairs) >= limit:
                break

            code, target = next_pair
            attempted_pairs.add(next_pair)
            try:
                # The explicit one-click fixer also rechecks. Use the same depth there
                # without changing the user's persistent preference.
                has_pref = hasattr(settings, "deep_preflight")
                old_pref = getattr(settings, "deep_preflight", False)
                try:
                    if has_pref and old_pref != deep_flag:
                        settings.deep_preflight = deep_flag
                    flags = {"allow_destructive": destructive_ok} if code in _DESTRUCTIVE_FIX_CODES else {}
                    res = fix_preflight_issue(code, target=target, context=ctx, **flags)
                finally:
                    if has_pref and old_pref != deep_flag:
                        settings.deep_preflight = old_pref
            except Exception as exc:
                failed.append({"code": code, "target": target, "error": str(exc)})
                current_issues = [it.to_dict() for it in run_preflight_structured(ctx, settings, deep=deep_flag)]
                continue

            # Always refresh authoritative issues from the scene after EVERY attempted fix
            current_issues = [it.to_dict() for it in run_preflight_structured(ctx, settings, deep=deep_flag)]
            still_present = any(
                (str(it.get("code", "") or "").strip(), str(it.get("target", "") or "")) == next_pair
                for it in current_issues
            )

            if bool(res.get("ok", False)) and not still_present:
                fixed.append({"code": code, "target": target, "fix": _json_safe(res.get("fix", {}))})
            elif bool(res.get("ok", False)) and still_present:
                failed.append(
                    {
                        "code": code,
                        "target": target,
                        "error": "Issue persisted after auto-fix",
                        "fix": _json_safe(res.get("fix", {})),
                    }
                )
            else:
                failed.append(
                    {
                        "code": code,
                        "target": target,
                        "error": str(res.get("error") or "Auto-fix failed"),
                    }
                )

        remaining_issues = current_issues

        n_err = sum(1 for it in remaining_issues if str(it.get("severity", "")) == "error")
        n_warn = sum(1 for it in remaining_issues if str(it.get("severity", "")) == "warning")
        preflight_ok = n_err == 0
        summary = (
            f"OK ({n_warn} warning(s))"
            if preflight_ok
            else f"FAILED ({n_err} error(s), {n_warn} warning(s))"
        )
        if hasattr(settings, "last_preflight_ok"):
            settings.last_preflight_ok = preflight_ok
        if hasattr(settings, "last_preflight_summary"):
            settings.last_preflight_summary = summary
        if hasattr(settings, "status_text"):
            settings.status_text = f"Pre-flight: {summary}"

        overall_ok = bool(preflight_ok and len(failed) == 0)
        return _store_last_report(
            settings,
            {
                "op": "api.fix_all_preflight_issues",
                "ok": overall_ok,
                "preflight_ok": preflight_ok,
                "summary": summary,
                "effective_deep": deep_flag,
                "skipped": list(skipped.values()),
                "fixed": fixed,
                "failed": failed,
                "remaining_issues": remaining_issues,
                "live_preview_stopped": bool(lp_guard.get("was_active", False)),
            },
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.fix_all_preflight_issues", "ok": False, "error": str(exc)})
        raise


def inspect_soft_cage_diagnostics(
    cage_name: str | None = None,
    *,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Run quantitative geometry, pin, symmetry, and skin-weight diagnostics on soft cage(s)."""
    from . import soft_cage_builder  # noqa: PLC0415

    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        diag_fn = getattr(soft_cage_builder, "inspect_cage_geometry_diagnostics", None)
        if diag_fn is None:
            raise RuntimeError("soft_cage_builder.inspect_cage_geometry_diagnostics is unavailable.")

        slots = [
            s_item
            for s_item in (getattr(settings, "soft_items", ()) or ())
            if _is_live_object(getattr(s_item, "cage_obj", None))
        ]
        slots_by_name = {s_item.cage_obj.name: s_item for s_item in slots}

        def _body_ptr(obj: object) -> int | None:
            if obj is None:
                return None
            try:
                return int(obj.as_pointer())
            except Exception:
                return id(obj)

        def _find_partner(slot) -> bpy.types.Object | None:
            cname = slot.cage_obj.name
            tvg = str(getattr(slot, "target_vgroup", "") or "")
            t_body = getattr(slot, "target_body_obj", None) or getattr(settings, "body_object", None)
            t_ptr = _body_ptr(t_body)

            opp_cage = _opposite_side_name(cname)
            if opp_cage and opp_cage in slots_by_name and opp_cage != cname:
                cand = slots_by_name[opp_cage]
                c_body = getattr(cand, "target_body_obj", None) or getattr(settings, "body_object", None)
                if _body_ptr(c_body) == t_ptr:
                    return cand.cage_obj

            opp_vg = _opposite_side_name(tvg)
            if opp_vg and opp_vg != tvg:
                matches = [
                    other.cage_obj
                    for other in slots
                    if other is not slot
                    and str(getattr(other, "target_vgroup", "") or "") == opp_vg
                    and _body_ptr(getattr(other, "target_body_obj", None) or getattr(settings, "body_object", None))
                    == t_ptr
                ]
                if len(matches) == 1:
                    return matches[0]
            return None

        if cage_name is not None:
            req_name = cage_name if isinstance(cage_name, str) else getattr(cage_name, "name", None)
            if not isinstance(req_name, str) or not req_name.strip():
                raise ValueError(f"cage_name must be a non-empty string or object, got {cage_name!r}.")
            if req_name not in slots_by_name:
                raise ValueError(f"Soft cage '{req_name}' is not registered in settings.soft_items.")
            target_slots = [slots_by_name[req_name]]
        else:
            target_slots = slots

        cages_diag: list[dict[str, object]] = []
        for slot in target_slots:
            body_obj = getattr(slot, "target_body_obj", None) or getattr(settings, "body_object", None)
            if body_obj is None or getattr(body_obj, "type", None) != "MESH":
                raise ValueError(f"No valid target body mesh assigned for soft cage '{slot.cage_obj.name}'.")
            partner = _find_partner(slot)
            raw_diag = diag_fn(
                body_obj,
                slot.cage_obj,
                str(getattr(slot, "target_vgroup", "") or ""),
                partner_cage=partner,
            )
            diag_entry = _json_safe(raw_diag)
            if isinstance(diag_entry, dict):
                diag_entry.setdefault("cage_name", slot.cage_obj.name)
                diag_entry.setdefault("partner_cage", partner.name if partner is not None else None)
                cages_diag.append(diag_entry)

        sym_vals = [
            float(d["mirror_symmetry_max_mm"])
            for d in cages_diag
            if d.get("mirror_symmetry_max_mm") is not None
        ]
        summary: dict[str, object] = {
            "all_watertight": all(bool(d.get("watertight", False)) for d in cages_diag) if cages_diag else True,
            "max_outer_front_pin_count": max(
                (int(d.get("outer_front_pin_count", 0)) for d in cages_diag),
                default=0,
            ),
            "max_skin_outside_mm": max(
                (float(d.get("max_skin_outside_mm", 0.0)) for d in cages_diag),
                default=0.0,
            ),
            "max_1ring_weight_jump": max(
                (float(d.get("max_1ring_weight_jump", 0.0)) for d in cages_diag),
                default=0.0,
            ),
            "max_mirror_symmetry_mm": max(sym_vals) if sym_vals else None,
            "any_inter_cage_intersecting": any(bool(d.get("inter_cage_intersecting", False)) for d in cages_diag),
        }
        return _store_last_report(
            settings,
            {
                "op": "api.inspect_soft_cage_diagnostics",
                "ok": True,
                "count": len(cages_diag),
                "cages": cages_diag,
                "summary": summary,
            },
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.inspect_soft_cage_diagnostics", "ok": False, "error": str(exc)})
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
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.render_preview_mp4")
        _require_live_preview_stopped_ok("render_preview_mp4", lp_guard)
        res = _render_preview_mp4(
            ctx,
            settings,
            filepath,
            framing=framing,
            resolution_y=int(resolution_y),
            frame_start=frame_start,
            frame_end=frame_end,
        )
        return _store_last_report(
            settings,
            {"op": "api.render_preview_mp4", "live_preview_stopped": bool(lp_guard.get("was_active", False)), **_json_safe(res)},
        )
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
        lp_guard = ensure_live_preview_stopped(ctx, reason="api.split_cloth_parts")
        _require_live_preview_stopped_ok("split_cloth_parts", lp_guard)
        res = split_cloth_loose_islands(ctx, c_obj, max_parts=int(max_parts), min_faces=int(min_faces))
        return _store_last_report(
            settings,
            {"op": "api.split_cloth_parts", "live_preview_stopped": bool(lp_guard.get("was_active", False)), **_json_safe(res)},
        )
    except Exception as exc:
        _store_last_report(settings, {"op": "api.split_cloth_parts", "ok": False, "error": str(exc)})
        raise


def check_environment(
    *,
    target: str = "ALL",
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Non-destructively probe runtime environments without mutating paths or leaking secrets."""
    from .amd_opencl_client import opencl_status, selected_local_device  # noqa: PLC0415
    from .gpudock_client import (  # noqa: PLC0415
        check_gpudock_status,
        probe_local_env,
        resolve_gpudock_python,
        resolve_local_python,
        resolve_nedo_repo_dir,
    )
    from .properties import get_addon_preferences  # noqa: PLC0415

    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        target_u = _validated_enum(target, "target", _ENV_CHECK_TARGETS)
        targets_to_run = (
            ("LOCAL_CUDA", "LIVE_PREVIEW", "GPUDOCK", "AMD_OPENCL")
            if target_u == "ALL"
            else (target_u,)
        )

        results: dict[str, dict[str, object]] = {}
        for tname in targets_to_run:
            if tname == "LOCAL_CUDA":
                try:
                    py_exe = resolve_local_python(ctx)
                    ok_local, msg_local, info_local = probe_local_env(ctx)
                    safe_info = _sanitize_env_payload(info_local)
                    results[tname] = {
                        "ready": bool(ok_local),
                        "message": _redact_secret_text(str(msg_local or "")),
                        "python_found": bool(py_exe),
                        "solver_mode": _redact_secret_text(
                            str(info_local.get("solver_mode", "")) if isinstance(info_local, dict) else ""
                        ),
                        "cuda_available": bool(info_local.get("cuda_available", False)) if isinstance(info_local, dict) else False,
                        "gpu_name": _redact_secret_text(
                            str(info_local.get("gpu_name", "") or "") if isinstance(info_local, dict) else ""
                        ),
                        "full_gpu_nedo": bool(info_local.get("full_gpu_nedo", False)) if isinstance(info_local, dict) else False,
                        "info": safe_info,
                    }
                except Exception as exc:
                    redacted_err = _redact_secret_text(str(exc))
                    results[tname] = {"ready": False, "message": redacted_err, "error": redacted_err}
            elif tname == "LIVE_PREVIEW":
                try:
                    lp_res = check_live_preview_env(context=ctx)
                    safe_lp = _sanitize_env_payload(lp_res)
                    results[tname] = {
                        "ready": bool(lp_res.get("ok", False)),
                        "message": _redact_secret_text(str(lp_res.get("message") or lp_res.get("error") or "")),
                        "info": safe_lp,
                    }
                except Exception as exc:
                    redacted_err = _redact_secret_text(str(exc))
                    results[tname] = {"ready": False, "message": redacted_err, "error": redacted_err}
            elif tname == "GPUDOCK":
                try:
                    gp_py = resolve_gpudock_python(ctx)
                    repo_dir = resolve_nedo_repo_dir(ctx)
                    if not gp_py or not repo_dir:
                        missing_parts = []
                        if not gp_py:
                            missing_parts.append("gpudock python")
                        if not repo_dir:
                            missing_parts.append("nedo repo dir")
                        results[tname] = {
                            "ready": False,
                            "python_found": bool(gp_py),
                            "repo_found": bool(repo_dir),
                            "message": f"Missing {', '.join(missing_parts)}.",
                        }
                    else:
                        gd_raw = check_gpudock_status(ctx, timeout=15.0)
                        safe_gd = _sanitize_env_payload(gd_raw)
                        gd_ok = bool(gd_raw.get("ok", False)) if isinstance(gd_raw, dict) else False
                        gd_msg = _redact_secret_text(
                            str(gd_raw.get("message") or gd_raw.get("error") or "")
                            if isinstance(gd_raw, dict)
                            else ""
                        )
                        results[tname] = {
                            "ready": gd_ok,
                            "python_found": True,
                            "repo_found": True,
                            "message": gd_msg,
                            "info": safe_gd,
                        }
                except Exception as exc:
                    redacted_err = _redact_secret_text(str(exc))
                    results[tname] = {"ready": False, "message": redacted_err, "error": redacted_err}
            elif tname == "AMD_OPENCL":
                try:
                    prefs = get_addon_preferences(ctx)
                    ocl = opencl_status(prefs)
                    enabled = bool(getattr(prefs, "amd_opencl_enabled", False)) if prefs is not None else False
                    py_cfg = str(getattr(prefs, "amd_opencl_python_path", "") or "").strip() if prefs is not None else ""
                    json_cfg = str(getattr(prefs, "amd_opencl_config_path", "") or "").strip() if prefs is not None else ""
                    results[tname] = {
                        "ready": bool(ocl.ready),
                        "state": str(ocl.state),
                        "enabled": enabled,
                        "configured": bool(py_cfg and json_cfg),
                        "verified": bool(ocl.ready),
                        "selected_as_local_device": (
                            selected_local_device(prefs) == "AMD_OPENCL" if prefs is not None else False
                        ),
                        "message": _redact_secret_text(str(ocl.message or "")),
                    }
                except Exception as exc:
                    results[tname] = {
                        "ready": False,
                        "state": "error",
                        "enabled": False,
                        "configured": False,
                        "verified": False,
                        "message": _redact_secret_text(str(exc)),
                    }

        overall_ready = (
            bool(results[target_u].get("ready", False))
            if target_u != "ALL"
            else any(bool(v.get("ready", False)) for v in results.values())
        )
        sanitized_payload = _sanitize_env_payload(
            {
                "op": "api.check_environment",
                "ok": True,
                "target": target_u,
                "ready": overall_ready,
                "results": results,
            }
        )
        return _store_last_report(settings, sanitized_payload)  # type: ignore[arg-type]
    except Exception as exc:
        redacted_exc = _redact_secret_text(str(exc))
        _store_last_report(
            settings,
            {"op": "api.check_environment", "ok": False, "error": redacted_exc},
        )
        if redacted_exc != str(exc):
            raise type(exc)(redacted_exc) from None
        raise


def check_live_preview_env(
    *,
    worker_python: str | None = None,
    backend: str | None = None,
    timeout_s: float = 15.0,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Probe external Python + WebGPU adapter & shader compilation for M2 Live Preview."""
    from .live_preview import _require_main_thread, check_live_preview_environment  # noqa: PLC0415

    _require_main_thread("api.check_live_preview_env")
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        res = check_live_preview_environment(
            ctx,
            worker_python=worker_python,
            backend=backend,
            timeout_s=float(timeout_s),
        )
    except Exception as exc:
        err_msg = str(exc)
        res = {"ok": False, "error": err_msg, "reason": err_msg, "message": f"Live Preview check failed: {err_msg}"}
    if hasattr(settings, "live_preview_env_ready"):
        settings.live_preview_env_ready = bool(res.get("ok", False))
    if hasattr(settings, "live_preview_env_status"):
        settings.live_preview_env_status = str(res.get("message", "") or "")[:220]
    return _store_last_report(settings, {"op": "api.check_live_preview_env", **_json_safe(res)})


def start_live_preview(
    *,
    worker_python: str | None = None,
    backend: str | None = None,
    start_modal: bool = True,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Start M2 real-time interactive soft-body Live Viewport Preview."""
    from .live_preview import _require_main_thread, start_live_preview_session, stop_live_preview_session  # noqa: PLC0415

    _require_main_thread("api.start_live_preview")
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        res = start_live_preview_session(
            ctx,
            worker_python=worker_python,
            backend=backend,
        )
        if (
            start_modal
            and not bpy.app.background
            and ctx.window_manager is not None
            and ctx.window is not None
        ):
            try:
                modal_ret = bpy.ops.nedo.live_preview_modal("INVOKE_DEFAULT")
            except Exception as exc:
                stop_res = stop_live_preview_session(reason="modal_start_failed")
                cl_errs = stop_res.get("cleanup_errors") or []
                suffix = f" (cleanup_errors={cl_errs})" if cl_errs else ""
                raise RuntimeError(f"Failed to start Live Preview modal timer: {exc}{suffix}") from exc
            if "RUNNING_MODAL" not in modal_ret:
                stop_res = stop_live_preview_session(reason="modal_start_failed")
                cl_errs = stop_res.get("cleanup_errors") or []
                suffix = f" (cleanup_errors={cl_errs})" if cl_errs else ""
                raise RuntimeError(
                    f"Live Preview modal loop failed to enter RUNNING_MODAL ({sorted(modal_ret)}){suffix}."
                )
        return _store_last_report(settings, {"op": "api.start_live_preview", **_json_safe(res)})
    except Exception as exc:
        _store_last_report(settings, {"op": "api.start_live_preview", "ok": False, "error": str(exc)})
        raise


def stop_live_preview(
    *,
    reason: str = "api_stop",
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Stop active M2 Live Preview and restore original character mesh with zero residue."""
    from .live_preview import _require_main_thread, stop_live_preview_session  # noqa: PLC0415

    _require_main_thread("api.stop_live_preview")
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        res = stop_live_preview_session(reason=str(reason))
        return _store_last_report(settings, {"op": "api.stop_live_preview", **_json_safe(res)})
    except Exception as exc:
        _store_last_report(settings, {"op": "api.stop_live_preview", "ok": False, "error": str(exc)})
        raise


def reset_live_preview(
    *,
    wait_ack: bool = False,
    context: bpy.types.Context | None = None,
) -> dict[str, object]:
    """Reset active M2 Live Preview simulation state to the current pose."""
    from .live_preview import (  # noqa: PLC0415
        _require_main_thread,
        get_live_preview_status as _get_lp_status,
        reset_live_preview_session,
    )

    _require_main_thread("api.reset_live_preview")
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        ok = reset_live_preview_session(ctx, wait_ack=bool(wait_ack))
        status_info = _json_safe(_get_lp_status())
        payload: dict[str, object] = {"op": "api.reset_live_preview", "ok": bool(ok), "status": status_info}
        if not ok:
            payload["error"] = str(status_info.get("last_error") or "Live Preview reset failed.")
        return _store_last_report(settings, payload)
    except Exception as exc:
        _store_last_report(settings, {"op": "api.reset_live_preview", "ok": False, "error": str(exc)})
        raise


def get_live_preview_status(context: bpy.types.Context | None = None) -> dict[str, object]:
    """Return structured JSON telemetry and state for the M2 Live Preview session."""
    from .live_preview import _require_main_thread, get_live_preview_status as _get_lp_status  # noqa: PLC0415

    _require_main_thread("api.get_live_preview_status")
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        info = _get_lp_status()
        return _store_last_report(settings, {"op": "api.get_live_preview_status", "ok": True, **_json_safe(info)})
    except Exception as exc:
        _store_last_report(settings, {"op": "api.get_live_preview_status", "ok": False, "error": str(exc)})
        raise


def detect_gpu_hardware(*, base_dir=None, context=None) -> dict[str, object]:
    """Read local hardware and runtime recommendations without network access."""
    from .runtime_panel import detect_gpu_hardware as probe
    try:
        return {"op": "api.detect_gpu_hardware", "ok": True, **probe(base_dir=base_dir)}
    except Exception:
        return {"op": "api.detect_gpu_hardware", "ok": False, "error": "Hardware detection failed or root is invalid"}


def install_managed_runtime(profile, *, install_root=None, overwrite=False, authorized=False, lut_path=None, context=None) -> dict[str, object]:
    """Start isolated setup only with explicit authorization."""
    from .runtime_panel import install
    if authorized is not True:
        return {"op": "api.install_managed_runtime", "ok": False, "error": "Explicit authorized=True required"}
    try:
        result = install(profile, install_root=install_root, overwrite=overwrite, authorized=True, lut_path=lut_path)
        return {"op": "api.install_managed_runtime", "ok": result.get("state") not in {"failed", "cancelled", "rejected"}, **result}
    except Exception:
        return {"op": "api.install_managed_runtime", "ok": False, "state": "rejected", "error": "Managed installer request failed; verify parameters and main-thread context"}


def cancel_managed_runtime_install(*, context=None) -> dict[str, object]:
    """Cancel the currently owned installation."""
    from .runtime_panel import cancel
    try:
        return {"op": "api.cancel_managed_runtime_install", "ok": True, **cancel()}
    except Exception:
        return {"op": "api.cancel_managed_runtime_install", "ok": False, "error": "Cancellation request failed; use Blender main thread"}


def get_managed_runtime_status(*, context=None) -> dict[str, object]:
    """Poll sanitized progress and apply a verified path once; also usable headlessly."""
    from .runtime_panel import status
    try:
        return {"op": "api.get_managed_runtime_status", "ok": True, **status(_resolve_context(context))}
    except Exception:
        return {"op": "api.get_managed_runtime_status", "ok": False, "error": "Status request failed; use Blender main thread"}


def get_status(context: bpy.types.Context | None = None) -> dict[str, object]:
    """Return current NeDO job & scene soft/cloth/edit/visibility/preflight status."""
    ctx = _resolve_context(context)
    settings = ctx.scene.nedo_settings
    try:
        soft_items = [
            {
                "cage": item.cage_obj.name if item.cage_obj else None,
                "target_body": item.target_body_obj.name if item.target_body_obj else None,
                "target_vgroup": str(item.target_vgroup or ""),
                "preset": str(item.preset),
                "young_modulus_kpa": round(float(getattr(item, "young_modulus_kpa", item.young_modulus / 1000.0)), 2),
                "density": round(float(item.density), 2),
                "gravity_scale": round(float(getattr(item, "gravity_scale", 1.0)), 3),
                "pin_attachment_mode": str(getattr(item, "pin_attachment_mode", "AUTO")),
                "tissue_preset": str(getattr(item, "tissue_preset", "UNIFORM")),
                "tissue_surface_softness": round(float(getattr(item, "tissue_surface_softness", 0.60)), 3),
                "tissue_core_firmness": round(float(getattr(item, "tissue_core_firmness", 0.55)), 3),
                "tissue_upper_support": round(float(getattr(item, "tissue_upper_support", 0.35)), 3),
            }
            for item in (getattr(settings, "soft_items", ()) or ())
        ]
        cloth_items = [
            {
                "name": item.obj.name if getattr(item, "obj", None) is not None else None,
                "preset": str(getattr(item, "preset", "COTTON")),
                "pin_vgroup": str(getattr(item, "pin_vgroup", "") or ""),
                "garment_type": str(getattr(item, "express_garment_type", "TOP_STRAPS")),
            }
            for item in (getattr(settings, "cloth_items", ()) or ())
        ]
        body_raw = getattr(settings, "body_object", None)
        body_obj = body_raw if _is_live_object(body_raw) else None
        proxy_raw = getattr(settings, "proxy_collider", None)
        proxy_obj = proxy_raw if _is_live_object(proxy_raw) else None

        result: dict[str, object] = {
            "active_job_id": str(settings.active_job_id or ""),
            "status_text": str(settings.status_text or ""),
            "progress": round(float(settings.progress), 4),
            "is_running": bool(settings.is_running),
            "execution_mode": str(settings.execution_mode),
            "frame_range": [int(settings.frame_start), int(settings.frame_end)],
            "last_preflight_ok": bool(settings.last_preflight_ok),
            "last_preflight_summary": str(settings.last_preflight_summary or ""),
            "auto_cage_tissue_preset": str(getattr(settings, "auto_cage_tissue_preset", "UNIFORM")),
            "body_object": body_obj.name if body_obj is not None else None,
            "proxy_collider": proxy_obj.name if proxy_obj is not None else None,
            "soft_items": soft_items,
            "cloth_items": cloth_items,
            "soft_families": _collect_soft_families_for_status(settings),
            "body_edit_mode": bool(body_obj is not None and getattr(body_obj, "mode", "OBJECT") == "EDIT"),
            "body_edit_purpose": str(getattr(settings, "body_edit_purpose", "NONE") or "NONE"),
            "helper_visibility": _collect_helper_visibility(ctx, settings),
            "preflight_issues": _parse_saved_preflight_issues(settings),
        }
        from .importer import current_pinch_recovery
        result.update(broadphase_pair_capacity=int(getattr(settings, "broadphase_pair_capacity", 524288)),
                      broadphase_component_filter=bool(getattr(settings, "broadphase_component_filter", False)),
                      soft_pinch_recovery=bool(getattr(settings, "soft_pinch_recovery", False)),
                      pinch_recovery_receipt=current_pinch_recovery(settings))
        return _store_last_report(settings, {"op": "api.get_status", "ok": True, **result})
    except Exception as exc:
        _store_last_report(settings, {"op": "api.get_status", "ok": False, "error": str(exc)})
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
