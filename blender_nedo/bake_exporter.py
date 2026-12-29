# SPDX-License-Identifier: Apache-2.0
"""One-click Alembic (.abc) and USD (.usd/.usda/.usdc) export for baked NeDO meshes.

Exports the evaluated character body and cloth meshes carrying active `NeDO_*`
`MESH_CACHE` modifiers across `[settings.frame_start, settings.frame_end]` while
strictly excluding hidden helper soft cages and proxy colliders, ready for Unreal
Engine, Unity, Maya, or Houdini pipelines.
"""

from __future__ import annotations

from pathlib import Path
import re
import tempfile

import bpy

from .proxy_collider import ensure_object_mode


_USD_VALID_EXTS = (".usd", ".usda", ".usdc", ".usdz")


def _is_helper_mesh_object(obj: bpy.types.Object, settings) -> bool:
    """Return True if `obj` is a NeDO proxy collider or soft-body cage helper."""
    from .importer import _owned_sim_target
    if _owned_sim_target(obj) or obj == getattr(settings, "proxy_collider", None):
        return True
    for s_item in getattr(settings, "soft_items", ()):
        if obj == getattr(s_item, "cage_obj", None):
            return True
    name = str(getattr(obj, "name", "") or "")
    return name.startswith("NeDO_Cage_") or name.endswith(("_NeDO_Proxy", "_Watertight"))


def _has_active_nedo_cache(obj: bpy.types.Object) -> bool:
    for mod in getattr(obj, "modifiers", ()):
        if (
            mod.type == "MESH_CACHE"
            and mod.name.startswith("NeDO_")
            and (bool(mod.show_viewport) or bool(mod.show_render))
        ):
            return True
        if (mod.type == "SURFACE_DEFORM" and mod.name.startswith("NeDO_ClothFollow_")
                and getattr(mod, "is_bound", False)
                and (bool(mod.show_viewport) or bool(mod.show_render))):
            from .importer import _owned_sim_target
            driver = getattr(mod, "target", None)
            # A user Surface Deform or an unbaked proxy is not a simulation result.
            if _owned_sim_target(driver) and any(
                m.type == "MESH_CACHE" and m.name.startswith("NeDO_")
                and (bool(m.show_viewport) or bool(m.show_render))
                for m in getattr(driver, "modifiers", ())
            ):
                return True
    return False


def collect_baked_export_objects(
    context: bpy.types.Context,
    settings,
    *,
    include_uncached: bool = False,
) -> list[bpy.types.Object]:
    """Return ordered unique MESH objects to include in Alembic / USD baked export."""
    candidates: list[bpy.types.Object] = []
    seen_ids: set[int] = set()

    def _add(obj: bpy.types.Object | None) -> None:
        if obj is None or obj.type != "MESH" or obj.data is None:
            return
        if obj.name not in context.scene.objects:
            return
        if _is_helper_mesh_object(obj, settings):
            return
        try:
            key = obj.as_pointer()
        except Exception:
            key = id(obj)
        if key in seen_ids:
            return
        seen_ids.add(key)
        candidates.append(obj)

    _add(getattr(settings, "body_object", None))
    for s_item in getattr(settings, "soft_items", ()):
        _add(getattr(s_item, "target_body_obj", None))
    for c_item in getattr(settings, "cloth_items", ()):
        _add(getattr(c_item, "obj", None))
    for obj in context.scene.objects:
        if obj.type == "MESH" and _has_active_nedo_cache(obj):
            _add(obj)

    cached = [obj for obj in candidates if _has_active_nedo_cache(obj)]
    if include_uncached:
        return candidates
    return cached


def default_export_filepath(
    context: bpy.types.Context,
    settings,
    ext: str,
) -> str:
    """Build a friendly default export path next to the .blend file (or cache/temp dir)."""
    norm_ext = ext if ext.startswith(".") else f".{ext}"
    body = getattr(settings, "body_object", None)
    raw_stem = body.name if (body is not None and body.name) else "nedo_character"
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_stem).strip("_") or "nedo_character"
    filename = f"{stem}_nedo{norm_ext}"

    blend_path = str(getattr(bpy.data, "filepath", "") or "").strip()
    if blend_path:
        base_dir = Path(blend_path).resolve().parent
    else:
        raw_cache = str(getattr(settings, "cache_dir", "") or "").strip()
        if raw_cache and not raw_cache.startswith("//"):
            base_dir = Path(bpy.path.abspath(raw_cache)).resolve()
        else:
            base_dir = Path(tempfile.gettempdir())
    return str(base_dir / filename)


def _normalize_export_path(filepath: str | Path, export_format: str) -> Path:
    raw = str(filepath or "").strip()
    if not raw:
        raise ValueError("Export filepath cannot be empty.")
    resolved = Path(bpy.path.abspath(raw)).resolve()
    fmt = export_format.upper().strip()
    if fmt == "ALEMBIC":
        if resolved.suffix.lower() != ".abc":
            resolved = resolved.with_suffix(".abc")
    elif fmt == "USD":
        if resolved.suffix.lower() not in _USD_VALID_EXTS:
            resolved = resolved.with_suffix(".usd")
    else:
        raise ValueError(f"Unsupported export_format {export_format!r}; expected 'ALEMBIC' or 'USD'.")
    return resolved


def _filter_operator_kwargs(op_callable, desired: dict[str, object]) -> dict[str, object]:
    """Filter operator keyword arguments against live Blender RNA properties (4.2–5.4 safe)."""
    try:
        rna_props = {p.identifier for p in op_callable.get_rna_type().properties}
    except Exception:
        return dict(desired)
    return {k: v for k, v in desired.items() if k in rna_props}


def export_baked_cache(
    context: bpy.types.Context,
    settings,
    filepath: str | Path,
    *,
    export_format: str = "ALEMBIC",
    frame_start: int | None = None,
    frame_end: int | None = None,
    include_uncached: bool = False,
) -> dict[str, object]:
    """Export baked NeDO character body & garment meshes to Alembic (.abc) or USD (.usd).

    Temporarily isolates selection and scene frame range to the exported targets and
    restores all scene state unconditionally in `finally:`.
    """
    fmt = str(export_format or "ALEMBIC").upper().strip()
    out_path = _normalize_export_path(filepath, fmt)

    from .exporter import scene_scale_length  # noqa: PLC0415

    scale_length = scene_scale_length(context.scene)

    from .live_preview import ensure_live_preview_stopped  # noqa: PLC0415

    lp_guard = ensure_live_preview_stopped(context, reason="export_baked_cache")
    if not lp_guard.get("ok", False):
        err_detail = lp_guard.get("cleanup_errors") or lp_guard.get("error") or "unknown error"
        raise RuntimeError(f"Baked export blocked: failed to clean up Live Preview cleanly ({err_detail}).")

    targets = collect_baked_export_objects(context, settings, include_uncached=include_uncached)
    if not targets:
        raise ValueError(
            "No baked NeDO MESH_CACHE objects found in scene. "
            "Run Solve or Import first (or pass include_uncached=True via API)."
        )

    start = int(settings.frame_start if frame_start is None else frame_start)
    end = int(settings.frame_end if frame_end is None else frame_end)
    # Pre-roll derivatives have already discarded virtual samples. Even if the
    # scene settings changed since the solve, only bake the actual playback range.
    # Follow surface-deform targets as well as directly bound body/cloth meshes.
    from .importer import read_pc2_header
    cache_ranges = []
    for obj in targets:
        drivers = [obj] + [m.target for m in obj.modifiers if m.type == "SURFACE_DEFORM"
                           and m.name.startswith("NeDO_ClothFollow_") and m.target]
        for driver in drivers:
            for m in driver.modifiers:
                if (m.type == "MESH_CACHE" and m.name.startswith("NeDO_") and
                        (m.show_viewport or m.show_render)):
                    path = Path(bpy.path.abspath(m.filepath))
                    if re.fullmatch(r"preroll_playback_[0-9a-f]{32}", path.parent.name):
                        begin = int(m.frame_start)
                        cache_ranges.append((begin, begin + read_pc2_header(path)["num_samples"] - 1))
    if cache_ranges:
        first = max(r[0] for r in cache_ranges)
        last = min(r[1] for r in cache_ranges)
        start = first if frame_start is None else start
        end = last if frame_end is None else end
        if start < first or end > last:
            raise ValueError(f"Requested bake exceeds original pre-roll playback range {first}..{last}")
    if end < start:
        raise ValueError(f"Invalid export frame range: frame_end ({end}) < frame_start ({start}).")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ensure_object_mode(context, targets)

    scene = context.scene
    view_layer = context.view_layer
    orig_start = int(scene.frame_start)
    orig_end = int(scene.frame_end)
    orig_cur = int(scene.frame_current)
    orig_active = view_layer.objects.active
    orig_selected = [obj for obj in scene.objects if obj.select_get()]
    saved_vis: list[tuple[bpy.types.Object, bool, bool, bool]] = []

    try:
        for obj in scene.objects:
            if obj.select_get():
                obj.select_set(False)

        for obj in targets:
            was_hide_vp = bool(obj.hide_viewport)
            was_hide_sel = bool(obj.hide_select)
            try:
                was_hide_get = bool(obj.hide_get())
            except RuntimeError:
                was_hide_get = False
            saved_vis.append((obj, was_hide_vp, was_hide_sel, was_hide_get))
            obj.hide_viewport = False
            obj.hide_select = False
            try:
                obj.hide_set(False)
            except RuntimeError:
                pass
            obj.select_set(True)

        view_layer.objects.active = targets[0]
        scene.frame_start = start
        scene.frame_end = end
        scene.frame_set(start)
        view_layer.update()

        if fmt == "ALEMBIC":
            op = bpy.ops.wm.alembic_export
            desired: dict[str, object] = {
                "filepath": str(out_path),
                "check_existing": False,
                "start": start,
                "end": end,
                "selected": True,
                "uvs": True,
                "packuv": True,
                "normals": True,
                "vcolors": True,
                "face_sets": True,
                "apply_subdiv": False,
                "curves_as_mesh": False,
                "use_instancing": False,
                "as_background_job": False,
                "evaluation_mode": "RENDER",
                "init_scene_frame_range": False,
            }
        else:
            op = bpy.ops.wm.usd_export
            desired = {
                "filepath": str(out_path),
                "check_existing": False,
                "selected_objects_only": True,
                "export_animation": True,
                "export_hair": False,
                "export_uvmaps": True,
                "export_mesh_colors": True,
                "export_normals": True,
                "export_materials": True,
                "export_meshes": True,
                "export_lights": False,
                "export_cameras": False,
                "export_armatures": False,
                "export_shapekeys": False,
                "use_instancing": False,
                "evaluation_mode": "RENDER",
            }

        kwargs = _filter_operator_kwargs(op, desired)
        res = op(**kwargs)
        if "FINISHED" not in res:
            raise RuntimeError(f"Blender {fmt} export did not finish cleanly (result={res}).")
    finally:
        scene.frame_start = orig_start
        scene.frame_end = orig_end
        scene.frame_set(orig_cur)
        for obj, was_hide_vp, was_hide_sel, was_hide_get in saved_vis:
            try:
                obj.hide_viewport = was_hide_vp
                obj.hide_select = was_hide_sel
                obj.hide_set(was_hide_get)
            except RuntimeError:
                pass
        for obj in scene.objects:
            try:
                obj.select_set(False)
            except RuntimeError:
                pass
        for obj in orig_selected:
            if obj is not None and obj.name in scene.objects:
                try:
                    obj.select_set(True)
                except RuntimeError:
                    pass
        if orig_active is not None and orig_active.name in scene.objects:
            view_layer.objects.active = orig_active
        view_layer.update()

    if not out_path.is_file() or out_path.stat().st_size <= 0:
        raise RuntimeError(f"Expected non-empty {fmt} file was not written at '{out_path}'.")

    return {
        "ok": True,
        "format": fmt,
        "filepath": str(out_path),
        "size_bytes": int(out_path.stat().st_size),
        "frame_range": [start, end],
        "objects": [obj.name for obj in targets],
        "scale_length": scale_length,
    }
