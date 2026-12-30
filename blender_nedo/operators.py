# SPDX-License-Identifier: Apache-2.0
"""Blender 4.2+ / 5.x operators, Local/GPUDock solver lifecycles, and thread-safe job monitor."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import sys
import threading
import time

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from .amd_opencl_client import (
    BACKEND as AMD_OPENCL_BACKEND,
    DEVICE as AMD_OPENCL_DEVICE,
    DEVICE_LABEL as AMD_OPENCL_LABEL,
    DEVICE_NAME as AMD_OPENCL_NAME,
    RECEIPT_FILENAME as AMD_OPENCL_RECEIPT,
    OpenCLJob,
    begin_opencl_probe,
    invalidate_opencl_probe,
    opencl_probe_pending,
    require_ready_opencl,
    selected_local_device,
    spawn_opencl_subprocess,
    verified_opencl_manifest,
    verified_opencl_terminal,
    verified_worker_payload,
)
from .bake_exporter import (
    collect_baked_export_objects,
    default_export_filepath,
    export_baked_cache,
)
from .exporter import (
    amd_requires_per_cage,
    export_job_bundle,
    run_preflight_checks,
    run_preflight_structured,
    validate_job_id,
    verify_manifest,
)
from .express_tools import (
    apply_preflight_fix,
    apply_test_motion,
    auto_pin_garment,
    clear_pin_preview,
    clear_test_motion,
    ensure_cloth_armature_binding,
    hide_helper_keep_depsgraph,
    inspect_cloth_candidate,
    prune_stabbing_auto_pins,
    render_preview_mp4,
    repair_residual_cloth_cage_intersections,
    restore_helpers_after_body_edit,
    setup_preview_camera,
    show_helper_wireframe,
    split_cloth_loose_islands,
    suspend_helpers_for_body_edit,
)
from .gpudock_client import (
    check_gpudock_status,
    probe_local_env,
    _redact_secret_text,
    _sanitize_env_payload,
    _write_cancel_flag,
    sync_warm_receipt,
    read_unreleased_runtime,
    release_gpudock_runtimes,
    resolve_gpudock_python,
    resolve_gpudock_work_dir,
    resolve_local_work_dir,
    resolve_nedo_repo_dir,
    spawn_gpudock_bridge,
    spawn_local_solve_subprocess,
    spawn_release_runtime_detached,
)
from . import amd_rebind
from .i18n import tr
from .importer import clear_nedo_caches, import_job_result, rebind_verified_amd_caches
from .live_preview import (
    cancel_live_preview_env_check,
    check_live_preview_environment,
    clear_live_preview_probe_caches,
    ensure_live_preview_stopped,
    get_live_preview_session,
    is_live_preview_active,
    register_live_preview_persistent_handlers,
    reset_live_preview_session,
    start_live_preview_env_check_async,
    start_live_preview_session,
    start_live_preview_session_async,
    stop_live_preview_session,
    unregister_live_preview_persistent_handlers,
)
from .properties import (
    _clamp_kpa,
    amd_opencl_experimental_normalization_enabled,
    get_addon_preferences,
    resolve_sync_dir,
    suspend_soft_mirror_sync,
)
from .proxy_collider import (
    create_watertight_proxy,
    ensure_object_mode,
    sync_rigid_cores_to_body_and_proxy,
)
from .soft_cage_builder import (
    auto_build_soft_cages,
    build_soft_region_from_vertices,
    enforce_cloth_rest_clearance,
    repair_cloth_non_manifold_edges,
    set_vgroup_weights,
)


_CONTEXT_MODE_TO_MODE_SET: dict[str, str] = {
    "OBJECT": "OBJECT",
    "EDIT_MESH": "EDIT",
    "EDIT_CURVE": "EDIT",
    "EDIT_CURVES": "EDIT",
    "EDIT_SURFACE": "EDIT",
    "EDIT_TEXT": "EDIT",
    "EDIT_ARMATURE": "EDIT",
    "EDIT_METABALL": "EDIT",
    "EDIT_LATTICE": "EDIT",
    "EDIT_POINTCLOUD": "EDIT",
    "EDIT_GPENCIL": "EDIT_GPENCIL",
    "EDIT_GREASE_PENCIL": "EDIT",
    "POSE": "POSE",
    "SCULPT": "SCULPT",
    "SCULPT_CURVES": "SCULPT_CURVES",
    "SCULPT_GPENCIL": "SCULPT_GPENCIL",
    "SCULPT_GREASE_PENCIL": "SCULPT_GREASE_PENCIL",
    "PAINT_VERTEX": "VERTEX_PAINT",
    "PAINT_WEIGHT": "WEIGHT_PAINT",
    "PAINT_TEXTURE": "TEXTURE_PAINT",
    "PAINT_GPENCIL": "PAINT_GPENCIL",
    "PAINT_GREASE_PENCIL": "PAINT_GREASE_PENCIL",
    "WEIGHT_GPENCIL": "WEIGHT_GPENCIL",
    "WEIGHT_GREASE_PENCIL": "WEIGHT_GREASE_PENCIL",
    "VERTEX_GPENCIL": "VERTEX_GPENCIL",
    "VERTEX_GREASE_PENCIL": "VERTEX_GREASE_PENCIL",
    "PARTICLE": "PARTICLE_EDIT",
}


def _snapshot_elem_select(elems) -> list[bool]:
    """Snapshot boolean selection flags on a Blender mesh element collection (or test list)."""
    n = len(elems)
    if n == 0:
        return []
    if hasattr(elems, "foreach_get"):
        buf = [False] * n
        elems.foreach_get("select", buf)
        return buf
    return [bool(getattr(e, "select", False)) for e in elems]


def _snapshot_body_mesh_selection(
    body: bpy.types.Object,
) -> tuple[list[bool], list[bool], list[bool]] | None:
    """Snapshot (polys, edges, verts) selection booleans safely across Object and Edit modes."""
    mesh = getattr(body, "data", None)
    if mesh is None:
        return None
    try:
        if getattr(body, "mode", "OBJECT") == "EDIT" and getattr(mesh, "is_editmode", False) is True:
            import bmesh  # noqa: PLC0415

            bm = bmesh.from_edit_mesh(mesh)
            return (
                [bool(f.select) for f in bm.faces],
                [bool(e.select) for e in bm.edges],
                [bool(v.select) for v in bm.verts],
            )
        return (
            _snapshot_elem_select(mesh.polygons),
            _snapshot_elem_select(mesh.edges),
            _snapshot_elem_select(mesh.vertices),
        )
    except Exception:
        return None


def _restore_body_mesh_selection(
    body: bpy.types.Object,
    snapshot: tuple[list[bool], list[bool], list[bool]] | None,
) -> bool:
    """Best-effort restore of (polys, edges, verts) selection booleans across Object and Edit modes."""
    if snapshot is None:
        return False
    mesh = getattr(body, "data", None)
    if mesh is None:
        return False
    poly_sel, edge_sel, vert_sel = snapshot
    ok = True
    if getattr(body, "mode", "OBJECT") == "EDIT" and getattr(mesh, "is_editmode", False) is True:
        try:
            import bmesh  # noqa: PLC0415

            bm = bmesh.from_edit_mesh(mesh)
            if len(bm.faces) == len(poly_sel):
                for f, flag in zip(bm.faces, poly_sel):
                    f.select = bool(flag)
            else:
                ok = False
            if len(bm.edges) == len(edge_sel):
                for e, flag in zip(bm.edges, edge_sel):
                    e.select = bool(flag)
            else:
                ok = False
            if len(bm.verts) == len(vert_sel):
                for v, flag in zip(bm.verts, vert_sel):
                    v.select = bool(flag)
            else:
                ok = False
            bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
            return ok
        except Exception:
            return False
    try:
        if len(mesh.polygons) == len(poly_sel):
            mesh.polygons.foreach_set("select", poly_sel)
        else:
            ok = False
    except Exception:
        ok = False
    try:
        if len(mesh.edges) == len(edge_sel):
            mesh.edges.foreach_set("select", edge_sel)
        else:
            ok = False
    except Exception:
        ok = False
    try:
        if len(mesh.vertices) == len(vert_sel):
            mesh.vertices.foreach_set("select", vert_sel)
        else:
            ok = False
    except Exception:
        ok = False
    try:
        mesh.update()
    except Exception:
        ok = False
    return ok


def _restore_object_selection_and_mode(
    context: bpy.types.Context,
    body: bpy.types.Object,
    prev_selected: list[bpy.types.Object],
    prev_active: bpy.types.Object | None,
    prev_context_mode: str,
    prev_mesh_select_mode: tuple[bool, bool, bool] | None,
    *,
    force_object_mode: bool = False,
    prev_active_mode: str | None = None,
) -> bool:
    """Best-effort rollback of mode, active object, object selection, and mesh_select_mode.

    Returns ``True`` only when every attempted restoration step succeeded without error or cancellation.
    """
    ok = True
    try:
        if (
            force_object_mode
            or getattr(context, "mode", "OBJECT") != "OBJECT"
            or getattr(body, "mode", "OBJECT") != "OBJECT"
        ):
            ret = bpy.ops.object.mode_set(mode="OBJECT")
            if isinstance(ret, (set, frozenset)) and "FINISHED" not in ret:
                ok = False
    except Exception:
        ok = False
    try:
        selected_now = list(getattr(context, "selected_objects", ()) or ())
    except Exception:
        selected_now = []
        ok = False
    for o in selected_now:
        try:
            o.select_set(False)
        except Exception:
            ok = False
    try:
        body.select_set(False)
    except Exception:
        ok = False
    for o in prev_selected:
        try:
            o.select_set(True)
        except Exception:
            ok = False
    try:
        context.view_layer.objects.active = prev_active
    except Exception:
        ok = False
    active_mode_str = str(prev_active_mode or "").strip()
    if active_mode_str and active_mode_str != "OBJECT":
        target_mode = active_mode_str
    else:
        target_mode = _CONTEXT_MODE_TO_MODE_SET.get(prev_context_mode, "OBJECT")
    if target_mode != "OBJECT" and prev_active is not None:
        try:
            ret = bpy.ops.object.mode_set(mode=target_mode)
            if isinstance(ret, (set, frozenset)) and "FINISHED" not in ret:
                ok = False
        except Exception:
            ok = False
    if prev_mesh_select_mode is not None:
        try:
            ts = getattr(context, "tool_settings", None)
            if ts is not None and hasattr(ts, "mesh_select_mode"):
                ts.mesh_select_mode = prev_mesh_select_mode
        except Exception:
            ok = False
    return ok


_CLOTH_ITEM_PROPS: tuple[str, ...] = (
    "obj",
    "preset",
    "density",
    "stretch_scale",
    "bending_ke",
    "pin_vgroup",
    "pin_release_frame",
    "pin_stiffness",
    "pin_axes",
    "shrink_ratio",
    "shrink_start_frame",
    "shrink_end_frame",
    "shrink_group",
    "seam_group_a",
    "seam_group_b",
    "seam_open_frame",
    "express_garment_type",
    "express_pin_expand",
)

_CROSS_STITCH_ITEM_PROPS: tuple[str, ...] = (
    "cloth_a_index",
    "cloth_b_index",
    "vgroup_a",
    "vgroup_b",
    "break_frame",
    "stiffness",
)


def _snapshot_collection_items(
    collection,
    ordered_props: tuple[str, ...],
) -> list[list[tuple[str, object]]]:
    """Snapshot every writable RNA property on each item of a PropertyGroup collection."""
    snaps: list[list[tuple[str, object]]] = []
    for item in collection:
        names = list(ordered_props)
        bl_rna = getattr(item, "bl_rna", None)
        if bl_rna is not None and hasattr(bl_rna, "properties"):
            for prop in bl_rna.properties:
                ident = getattr(prop, "identifier", "")
                if ident and ident != "rna_type" and not getattr(prop, "is_readonly", False) and ident not in names:
                    names.append(ident)
        entry: list[tuple[str, object]] = []
        for prop_name in names:
            if hasattr(item, prop_name):
                entry.append((prop_name, getattr(item, prop_name)))
        snaps.append(entry)
    return snaps


def _restore_collection_items(
    collection,
    snaps: list[list[tuple[str, object]]],
) -> bool:
    """Rebuild a PropertyGroup collection from a prior ``_snapshot_collection_items`` snapshot.

    Returns ``True`` only when every collection operation and attribute restore succeeded.
    """
    ok = True
    try:
        collection.clear()
    except Exception:
        return False
    for entry in snaps:
        try:
            slot = collection.add()
        except Exception:
            ok = False
            continue
        for prop_name, val in entry:
            try:
                setattr(slot, prop_name, val)
            except Exception:
                ok = False
    return ok


def _store_report_json(settings, payload: dict[str, object]) -> None:
    """Persist structured JSON summary onto settings.last_report_json for AI agents & scripts."""
    if hasattr(settings, "last_report_json"):
        try:
            out = dict(payload)
            op_val = out.get("op")
            if isinstance(op_val, str) and "_OT_" in op_val:
                prefix, suffix = op_val.split("_OT_", 1)
                out["op"] = f"{prefix.lower()}.{suffix}"
            settings.last_report_json = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            pass


def _read_selected_vert_indices(body_obj: bpy.types.Object) -> list[int]:
    """Read selected vertex indices from `body_obj` cleanly across Object Mode and Edit Mode."""
    import bmesh  # noqa: PLC0415

    if body_obj.mode == "EDIT":
        bm = bmesh.from_edit_mesh(body_obj.data)
        bm.verts.ensure_lookup_table()
        return [v.index for v in bm.verts if v.select]
    return [v.index for v in body_obj.data.vertices if v.select]


# ---------------------------------------------------------------------------
# Module-level watcher state (worker thread NEVER touches bpy)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _AmdConsent:
    normalization_mode: str
    experimental_normalization: bool
    python_path: str
    config_path: str


@dataclass(frozen=True)
class _AmdLiveBinding:
    scene_pointer: int
    job_id: str
    cache_root: Path
    consent: _AmdConsent
    submission: dict


def _amd_consent_state(context, settings) -> _AmdConsent:
    prefs = get_addon_preferences(context)
    if (str(settings.execution_mode) != "LOCAL_SOLVE" or selected_local_device(prefs) != AMD_OPENCL_DEVICE
            or getattr(prefs, "amd_opencl_enabled", False) is not True):
        raise ValueError("The local AMD OpenCL opt-in was withdrawn or the execution mode changed.")
    norm_mode = str(getattr(settings, "normalization_mode", "DUAL_DOMAIN")).upper()
    if norm_mode not in {"PER_CAGE", "DUAL_DOMAIN", "UNIFIED"}:
        raise ValueError("The AMD normalization setting is invalid.")
    return _AmdConsent(
        norm_mode, amd_opencl_experimental_normalization_enabled(prefs),
        str(getattr(prefs, "amd_opencl_python_path", "") or "").strip(),
        str(getattr(prefs, "amd_opencl_config_path", "") or "").strip(),
    )


def _amd_scene_pointer(scene) -> int:
    pointer = int(scene.as_pointer())
    if pointer <= 0:
        raise ValueError("The original AMD scene is no longer open.")
    return pointer


def _seal_amd_live_binding(context, settings, inbox, outbox, scene_snapshot, consent, *,
                           scene_pointer=None, initial_cache_root=None):
    scene = context.scene
    current_pointer = _amd_scene_pointer(scene)
    if ((scene_pointer is not None and current_pointer != scene_pointer)
            or scene.nedo_settings != settings or _amd_consent_state(context, settings) != consent
            or amd_rebind.scene_targets(scene, settings) != scene_snapshot):
        raise ValueError("The original AMD scene or local consent changed during export.")
    cache_root = amd_rebind.lock_cache_root(settings, outbox)
    if initial_cache_root is not None and cache_root != initial_cache_root:
        raise ValueError("The original AMD cache destination changed during export.")
    submission = amd_rebind.capture_submission(scene_snapshot, Path(inbox))
    return _AmdLiveBinding(current_pointer, Path(inbox).name, cache_root, consent,
                           {**submission, "cache_root": str(cache_root)})


def _authorize_amd_live_binding(context, scene, settings, job, outbox, manifest_sha, binding):
    if (not isinstance(binding, _AmdLiveBinding) or binding.job_id != job.job_id
            or not settings.is_running or settings.active_job_id != job.job_id
            or context.scene != scene or _amd_scene_pointer(scene) != binding.scene_pointer
            or _amd_consent_state(context, settings) != binding.consent):
        raise ValueError("No unchanged, authorized AMD submission for the current scene and job.")
    expected_mode = binding.consent.normalization_mode.lower() if binding.consent.experimental_normalization else None
    if job.normalization_mode != expected_mode or amd_rebind.scene_targets(scene, settings) != binding.submission["scene"]:
        raise ValueError("The original AMD scene topology, slots, clock or optimizer mode changed during the solve.")
    if amd_rebind.lock_cache_root(settings, outbox) != binding.cache_root:
        raise ValueError("The original AMD cache destination changed during the solve.")
    amd_rebind.validate_live_completion(job, outbox, binding.submission, manifest_sha)
    return binding.cache_root


def _require_ordinary_outbox(outbox, scene, job_id):
    """Deny known AMD results to legacy imports; never infer native consent from a file."""
    reject = "AMD cache folders cannot self-authorize. Use the scene that recorded the verified live job."
    if amd_rebind.scene_claim(scene, job_id) or os.path.lexists(outbox / AMD_OPENCL_RECEIPT):
        raise ValueError(reject)
    for name in ("run_identity.json", "status.json"):
        path = outbox / name
        if not path.is_file():
            continue
        # This discriminator is not an alternate proof path. Do not follow a
        # redirected metadata leaf merely to decide whether it claims AMD.
        if path.resolve(strict=True) != path:
            raise ValueError("Result metadata does not reside in the original outbox.")
        try:
            with path.open("rb") as f:
                raw = f.read((1 << 20) + 1)
            if len(raw) > 1 << 20:
                raise ValueError("Result metadata exceeds the supported size.")
            payload = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue  # Legacy import validates its own result independently.
        if (isinstance(payload, dict) and
            (payload.get("mode") == "amd_opencl_native" or payload.get("backend") == AMD_OPENCL_BACKEND
             or (isinstance(payload.get("checkpoint"), dict)
                 and payload["checkpoint"].get("schema") == "nedo-amd-opencl-checkpoint-1"))):
            raise ValueError(reject)


class _JobWatcherState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.event_queue: queue.Queue[dict[str, object]] = queue.Queue()
        self.scene_name: str = ""
        self.job_id: str = ""
        self.execution_mode: str = ""
        self.submitted_reuse_runtime: str = ""
        self.work_dir: str = ""
        self.inbox_job_dir: Path | None = None
        self.outbox_job_dir: Path | None = None
        self.gpudock_py: str = ""
        self.bridge_py: str = ""
        self.bridge_proc: subprocess.Popen | None = None
        self.bridge_log_path: str = ""
        self.opencl_job: OpenCLJob | None = None
        self.amd_rebind_pending: _AmdLiveBinding | None = None


_WATCHER = _JobWatcherState()


def _try_spawn_detached_release(
    outbox_job_dir: Path | None,
    gpudock_py: str,
    bridge_py: str,
) -> bool:
    """Spawn detached `--release-runtime` for an active GPU eligible for automatic cleanup."""
    if outbox_job_dir is None:
        return False
    runtime_name = read_unreleased_runtime(outbox_job_dir)
    if not runtime_name:
        return False

    py_exe = (gpudock_py or "").strip() or resolve_gpudock_python(None)
    br_script = (bridge_py or "").strip()
    if not br_script:
        repo_dir = resolve_nedo_repo_dir(None)
        if repo_dir:
            br_script = str(Path(repo_dir) / "worker" / "gpudock_bridge.py")
    if not py_exe or not br_script:
        return False

    try:
        spawn_release_runtime_detached(py_exe, br_script, runtime_name)
        return True
    except Exception:
        return False


def _graceful_terminate_bridge(
    proc: subprocess.Popen | None,
    grace_seconds: float = 30.0,
    *,
    outbox_job_dir: Path | None = None,
    gpudock_py: str = "",
    bridge_py: str = "",
    always_check_unreleased: bool = False,
) -> None:
    """Allow cancel.flag to trigger clean Colab GPU teardown before force-stopping.

    Always inspects `outbox_job_dir/runtime.json` after waiting (even if `proc` exited cleanly,
    e.g. after a failed `delete_runtime` or `pending_create: true`), and launches a detached
    `--release-runtime --sweep-seconds` helper BEFORE calling `terminate()` / `kill()`.
    """
    if proc is not None and proc.poll() is None:
        try:
            proc.wait(timeout=max(0.0, float(grace_seconds)))
        except (subprocess.TimeoutExpired, Exception):
            pass

    still_alive = proc is not None and proc.poll() is None
    _try_spawn_detached_release(outbox_job_dir, gpudock_py, bridge_py)

    if not still_alive or proc is None:
        return

    try:
        proc.terminate()
        proc.wait(timeout=1.5 if always_check_unreleased else 5.0)
        return
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass


def _spawn_post_exit_release_check(
    proc: subprocess.Popen | None,
    outbox_job_dir: Path | None,
    gpudock_py: str,
    bridge_py: str,
) -> None:
    """If a bridge exited (or exits shortly) leaving an unreleased/pending runtime, spawn detached retry."""
    if outbox_job_dir is None:
        return
    if proc is None or proc.poll() is not None:
        _try_spawn_detached_release(outbox_job_dir, gpudock_py, bridge_py)
        return

    def _wait_and_check() -> None:
        try:
            proc.wait(timeout=30.0)
        except Exception:
            pass
        _try_spawn_detached_release(outbox_job_dir, gpudock_py, bridge_py)

    threading.Thread(
        target=_wait_and_check,
        name="nedo-bridge-postcheck",
        daemon=True,
    ).start()


def _graceful_terminate_local_proc(
    proc: subprocess.Popen | None,
    grace_seconds: float = 5.0,
) -> None:
    """Allow cancel.flag to stop a local solver cleanly before terminating its process group."""
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.wait(timeout=max(0.0, float(grace_seconds)))
        return
    except (subprocess.TimeoutExpired, Exception):
        pass

    if proc.poll() is not None:
        return

    try:
        if sys.platform != "win32":
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                proc.terminate()
        else:
            proc.terminate()
        proc.wait(timeout=2.5)
        return
    except Exception:
        pass

    try:
        if sys.platform != "win32":
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                proc.kill()
        else:
            proc.kill()
    except Exception:
        pass


def _watch_outbox_worker(
    outbox_job_dir_str: str,
    job_id: str,
    event_queue: "queue.Queue[dict[str, object]]",
    stop_event: threading.Event,
    poll_interval: float = 0.5,
    bridge_proc: subprocess.Popen | None = None,
    bridge_log_path: str = "",
    worker_label: str = "GPUDock bridge",
    opencl_job: OpenCLJob | None = None,
) -> None:
    """Background watcher thread: ONLY stdlib filesystem & Popen reads, NEVER touches bpy."""
    outbox_dir = Path(outbox_job_dir_str)
    status_path = outbox_dir / "status.json"
    done_flag = outbox_dir / "done.flag"
    last_signature: tuple[object, ...] | None = None
    done_seen_since: float | None = None
    proc_exit_seen_since: float | None = None
    manifest_grace_seconds = 30.0

    while not stop_event.is_set():
        try:
            if (os.path.lexists(status_path) if opencl_job is not None else status_path.is_file()):
                try:
                    if opencl_job is not None:
                        native_root = amd_rebind._dir(outbox_dir)
                        raw = amd_rebind._small(amd_rebind._file(native_root, "status.json"))
                        payload = amd_rebind._json(raw)
                    else:
                        raw = status_path.read_text(encoding="utf-8")
                        payload = json.loads(raw)
                except (OSError, json.JSONDecodeError):
                    payload = None

                if isinstance(payload, dict):
                    state = str(payload.get("state", "running"))
                    stage = str(payload.get("stage", "") or "")
                    progress = float(payload.get("progress", 0.0))
                    progress = max(0.0, min(1.0, progress))
                    message = str(payload.get("message", state))
                    if opencl_job is not None and state not in ("failed", "cancelled"):
                        progress = min(progress, 0.99)
                        if state == "done":
                            state, stage = "running", "verifying"
                        if verified_worker_payload(payload, opencl_job):
                            clean = message.removeprefix("[cpu] ").strip()
                            message = f"{AMD_OPENCL_LABEL} | {clean}"
                        else:
                            message = "AMD OpenCL Preview requested. Waiting for live worker verification."
                    frame = payload.get("frame")
                    total_frames = payload.get("total_frames")
                    sig = (state, stage, round(progress, 4), message, frame, total_frames)
                    if sig != last_signature:
                        last_signature = sig
                        display_state = stage if (state == "running" and stage) else state
                        event_queue.put(
                            {
                                "kind": "status",
                                "job_id": job_id,
                                "state": display_state,
                                "progress": progress,
                                "message": message,
                            }
                        )
                    if state == "failed":
                        event_queue.put(
                            {
                                "kind": "error",
                                "job_id": job_id,
                                "outbox_dir": str(outbox_dir),
                                "message": message or "NeDO worker reported failure.",
                                "error_code": str(payload.get("error_code") or ""),
                                "invalid_reuse_runtime": str(payload.get("invalid_reuse_runtime") or ""),
                                "reuse_runtime_usable": payload.get("reuse_runtime_usable"),
                                "pinch_recovery_receipt": (payload.get("pinch_recovery_receipt")
                                    if payload.get("job_id") == job_id and
                                    (opencl_job is None or verified_worker_payload(payload, opencl_job)) else None),
                            }
                        )
                        return
                    if state == "cancelled":
                        event_queue.put(
                            {
                                "kind": "cancelled",
                                "job_id": job_id,
                                "outbox_dir": str(outbox_dir),
                                "message": message or "Job cancelled by worker.",
                            }
                        )
                        return

            if (os.path.lexists(done_flag) if opencl_job is not None else done_flag.is_file()):
                if opencl_job is not None:
                    rc = bridge_proc.poll() if bridge_proc is not None else -1
                    if rc is None:
                        now = time.monotonic()
                        done_seen_since = now if done_seen_since is None else done_seen_since
                        if now - done_seen_since < manifest_grace_seconds:
                            stop_event.wait(poll_interval)
                            continue
                    if rc != 0:
                        event_queue.put({
                            "kind": "error", "job_id": job_id,
                            "message": "AMD OpenCL Preview worker did not exit successfully; caches not attached.",
                        })
                        return
                    native_root = amd_rebind._dir(outbox_dir)
                    amd_rebind._file(native_root, "done.flag")
                    amd_rebind._file(native_root, "status.json")
                    if not verified_opencl_terminal(native_root, opencl_job):
                        raise ValueError("AMD completion marker or status is invalid, or the job was cancelled.")
                    digest, manifest, _ = amd_rebind._manifest(native_root, job_id)
                    if not verified_opencl_manifest(manifest, native_root, opencl_job):
                        raise ValueError("Missing or mismatched AMD device receipt; caches not attached.")
                    event_queue.put({"kind": "done", "job_id": job_id, "outbox_dir": str(native_root),
                                     "backend": AMD_OPENCL_BACKEND, "opencl_manifest_sha256": digest,
                                     "opencl_manifest": manifest})
                    return
                # Guard against out-of-order cloud sync (done.flag arriving before .pc2):
                # verify manifest SHA-256 purely via stdlib before signaling main thread.
                try:
                    manifest = verify_manifest(outbox_dir)
                except ValueError as verify_exc:
                    now = time.monotonic()
                    if done_seen_since is None:
                        done_seen_since = now
                        event_queue.put(
                            {
                                "kind": "status",
                                "job_id": job_id,
                                "state": "syncing",
                                "progress": 0.99,
                                "message": "Waiting for synced files to pass SHA-256 verification...",
                            }
                        )
                    elif (now - done_seen_since) >= manifest_grace_seconds:
                        event_queue.put(
                            {
                                "kind": "error",
                                "job_id": job_id,
                                "message": f"Outbox manifest verification failed: {verify_exc}",
                            }
                        )
                        return
                else:
                    event_queue.put({"kind": "done", "job_id": job_id, "outbox_dir": str(outbox_dir)})
                    return

            # Detect unexpected solver/bridge subprocess termination so Blender never hangs
            if bridge_proc is not None:
                rc = bridge_proc.poll()
                if rc is not None:
                    now = time.monotonic()
                    if proc_exit_seen_since is None:
                        proc_exit_seen_since = now
                    elif (now - proc_exit_seen_since) >= 0.75:
                        log_hint = f" (log: {bridge_log_path})" if bridge_log_path else ""
                        event_queue.put(
                            {
                                "kind": "error",
                                "job_id": job_id,
                                "message": f"{worker_label} exited without done.flag (code={rc}){log_hint}",
                            }
                        )
                        return
        except Exception as exc:
            event_queue.put(
                {
                    "kind": "error",
                    "job_id": job_id,
                    "message": f"Watcher error: {exc}",
                }
            )
            return

        stop_event.wait(poll_interval)


def _tag_view3d_redraw() -> None:
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for window in wm.windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _poll_amd_opencl_probe() -> float | None:
    # No bpy work takes place inside the external-probe thread.
    _tag_view3d_redraw()
    return 0.25 if opencl_probe_pending() else None


def _sync_warm_receipt(settings, msg, kind):
    return sync_warm_receipt(_WATCHER, settings, msg, kind)


def _merge_report_json(settings, updates: dict[str, object]) -> None:
    """Merge fields into `settings.last_report_json` safely without clobbering prior context."""
    try:
        base = json.loads(settings.last_report_json or "{}")
        if not isinstance(base, dict):
            base = {}
    except (TypeError, ValueError, AttributeError):
        base = {}
    _store_report_json(settings, {**base, **updates})


def _poll_watcher_timer() -> float | None:
    """Main-thread timer callback draining watcher queue and triggering PC2 import."""
    with _WATCHER.lock:
        event_queue = _WATCHER.event_queue
        scene_name = _WATCHER.scene_name
        stop_event = _WATCHER.stop_event
        opencl_job = _WATCHER.opencl_job
        amd_rebind_pending = _WATCHER.amd_rebind_pending

    scene = bpy.data.scenes.get(scene_name) or getattr(bpy.context, "scene", None)
    settings = getattr(scene, "nedo_settings", None) if scene is not None else None

    keep_running = True
    while True:
        try:
            msg = event_queue.get_nowait()
        except queue.Empty:
            break

        # P1-6: Strictly discard any stale cross-job messages
        if str(msg.get("job_id", "")) != _WATCHER.job_id:
            continue

        kind = str(msg.get("kind", ""))
        if settings is None:
            if kind in ("done", "error", "cancelled"):
                keep_running = False
            continue

        if kind == "status":
            state = str(msg.get("state", "running"))
            text = str(msg.get("message", state))
            settings.status_text = f"[{state}] {text}"
            settings.progress = float(msg.get("progress", settings.progress))
        elif kind == "done":
            outbox_dir = Path(str(msg["outbox_dir"]))
            try:
                if opencl_job is not None:
                    proc = _WATCHER.bridge_proc
                    manifest = msg.get("opencl_manifest")
                    if (
                        msg.get("backend") != AMD_OPENCL_BACKEND
                        or outbox_dir != _WATCHER.outbox_job_dir
                        or proc is None or proc.poll() != 0
                        or not isinstance(manifest, dict)
                        or not amd_rebind._hex(msg.get("opencl_manifest_sha256"))
                    ):
                        raise ValueError("AMD OpenCL worker proof changed before cache binding.")
                    locked_cache = _authorize_amd_live_binding(
                        bpy.context, scene, settings, opencl_job, outbox_dir,
                        msg["opencl_manifest_sha256"], amd_rebind_pending,
                    )
                    attached = import_job_result(
                        bpy.context, settings, outbox_dir, expected_manifest_sha256=msg["opencl_manifest_sha256"],
                        expected_cache_root=locked_cache,
                    )
                else:
                    _require_ordinary_outbox(outbox_dir, scene, str(msg["job_id"]))
                    attached = import_job_result(bpy.context, settings, outbox_dir)
                settings.progress = 1.0
                if opencl_job is not None:
                    manual_rebind_ready = False
                    rebind_error = ""
                    try:
                        amd_rebind.record_completion(
                            bpy.context, settings, opencl_job, outbox_dir, msg["opencl_manifest_sha256"],
                            amd_rebind_pending.submission, child_exit=proc.poll(),
                        )
                        manual_rebind_ready = True
                    except Exception as exc:
                        # A successfully verified and attached job can still lack
                        # the local protected ticket; that never authorizes manual rebind.
                        rebind_error = (str(exc)[:220] if isinstance(exc, ValueError) else
                                        "Could not protect AMD rebind evidence in this Windows profile.")
                    settings.status_text = f"Done: {AMD_OPENCL_LABEL} | imported {len(attached)} cache(s)"
                    _store_report_json(settings, {
                        "op": "nedo.submit_solve", "ok": True, "job_id": str(msg["job_id"]),
                        "execution_mode": "LOCAL_SOLVE", "outbox_dir": str(outbox_dir),
                        "requested_backend": AMD_OPENCL_BACKEND, "backend": AMD_OPENCL_BACKEND,
                        "device_name": AMD_OPENCL_NAME, "gpu_verified": True,
                        "resident_dispatched": True, "fallback": False, "cache_count": len(attached),
                        "config_sha256": opencl_job.config_sha256,
                        "code_manifest_sha256": opencl_job.code_manifest_sha256,
                        "outbox_manifest_sha256": msg["opencl_manifest_sha256"],
                        "manual_amd_rebind_ready": manual_rebind_ready,
                        **({"manual_amd_rebind_error": rebind_error} if rebind_error else {}),
                        **({
                            "normalization_mode_requested": opencl_job.normalization_mode,
                            "normalization_mode": opencl_job.normalization_mode,
                        } if opencl_job.normalization_mode is not None else {}),
                    })
                else:
                    settings.status_text = f"Done: imported {len(attached)} cache(s)"
                    warm = _sync_warm_receipt(settings, msg, kind)
                    if warm:
                        if "kept_runtime_name" in warm:
                            settings.status_text += f" | Warm GPU kept: {warm['kept_runtime_name']}"
                        _merge_report_json(settings, {"op": "nedo.submit_solve", "ok": True,
                            "job_id": msg["job_id"], "outbox_dir": str(outbox_dir),
                            "cache_count": len(attached), **warm})
                # This is strictly downstream of all solver import / completion checks.
                from .importer import refresh_visual_followers
                visual = refresh_visual_followers(bpy.context, settings)
                if visual:
                    try:
                        rep = json.loads(settings.last_report_json or "{}")
                        _store_report_json(settings, {**rep, "visual_followers": visual})
                    except (TypeError, ValueError, AttributeError):
                        pass
            except Exception as exc:
                settings.status_text = f"Import failed: {exc}"
                if opencl_job is not None:
                    _store_report_json(settings, {
                        "op": "nedo.submit_solve", "ok": False, "job_id": opencl_job.job_id,
                        "requested_backend": AMD_OPENCL_BACKEND, "error": str(exc), "bound_caches": 0,
                    })
            settings.is_running = False
            stop_event.set()
            with _WATCHER.lock:
                done_proc = _WATCHER.bridge_proc
                done_outbox = _WATCHER.outbox_job_dir
                done_py = _WATCHER.gpudock_py
                done_br = _WATCHER.bridge_py
                done_mode = _WATCHER.execution_mode
                _WATCHER.amd_rebind_pending = None
                if done_proc is not None and done_proc.poll() is not None:
                    _WATCHER.bridge_proc = None
            if done_proc is not None and done_mode != "LOCAL_SOLVE":
                _spawn_post_exit_release_check(done_proc, done_outbox, done_py, done_br)
            keep_running = False
        elif kind == "error":
            from .importer import reported_pinch_failure
            reported_pinch_failure(settings, msg)
            err_msg = str(msg.get("message", "unknown error"))
            if opencl_job is not None:
                settings.status_text = f"Failed: {err_msg}"
                _store_report_json(settings, {
                    "op": "nedo.submit_solve", "ok": False, "job_id": opencl_job.job_id,
                    "requested_backend": AMD_OPENCL_BACKEND,
                    "error": err_msg, "bound_caches": 0,
                })
            else:
                settings.status_text = f"Failed: {err_msg}"
                warm = _sync_warm_receipt(settings, msg, kind)
                if warm:
                    reason = "unavailable" if warm.get("error_code") else "released"
                    settings.status_text += f" | Cleared {reason} warm runtime ({warm['cleared_reuse_runtime']})"
                    _merge_report_json(settings, {"ok": False, "job_id": msg["job_id"], **warm})
            settings.is_running = False
            stop_event.set()
            with _WATCHER.lock:
                err_proc = _WATCHER.bridge_proc
                err_outbox = _WATCHER.outbox_job_dir
                err_py = _WATCHER.gpudock_py
                err_br = _WATCHER.bridge_py
                err_mode = _WATCHER.execution_mode
                if err_proc is not None and err_proc.poll() is not None:
                    _WATCHER.bridge_proc = None
            if opencl_job is not None and err_proc is not None and err_proc.poll() is None:
                _write_cancel_flag(opencl_job.inbox)
                threading.Thread(target=_graceful_terminate_local_proc, args=(err_proc, 5.0),
                                 name="nedo-opencl-reaper", daemon=True).start()
            elif err_proc is not None and err_mode != "LOCAL_SOLVE":
                _spawn_post_exit_release_check(err_proc, err_outbox, err_py, err_br)
            keep_running = False
        elif kind == "cancelled":
            can_msg = str(msg.get("message", "") or "").strip()
            base_cancel = f"Cancelled: {can_msg}" if can_msg else "Cancelled"
            if opencl_job is not None:
                settings.status_text = base_cancel
                _store_report_json(settings, {
                    "op": "nedo.submit_solve", "ok": False, "job_id": opencl_job.job_id,
                    "requested_backend": AMD_OPENCL_BACKEND, "cancelled": True, "bound_caches": 0,
                })
            else:
                settings.status_text = base_cancel
                warm = _sync_warm_receipt(settings, msg, kind)
                if warm:
                    settings.status_text += " | Cleared released warm runtime"
                    _merge_report_json(settings, {"ok": False, "job_id": msg["job_id"], "cancelled": True, **warm})
            settings.is_running = False
            stop_event.set()
            with _WATCHER.lock:
                can_proc = _WATCHER.bridge_proc
                can_outbox = _WATCHER.outbox_job_dir
                can_py = _WATCHER.gpudock_py
                can_br = _WATCHER.bridge_py
                can_mode = _WATCHER.execution_mode
                if can_proc is not None and can_proc.poll() is not None:
                    _WATCHER.bridge_proc = None
            if can_proc is not None and can_mode != "LOCAL_SOLVE":
                _spawn_post_exit_release_check(can_proc, can_outbox, can_py, can_br)
            keep_running = False

    _tag_view3d_redraw()

    if not keep_running or stop_event.is_set() or _WATCHER.stop_event.is_set():
        return None
    return 0.25


def stop_active_watcher(*, terminate_bridge: bool = False, sync_wait: bool = False) -> None:
    """Stop any running background watcher thread, unregister timer, and optionally stop subprocess."""
    with _WATCHER.lock:
        _WATCHER.stop_event.set()
        if bpy.app.timers.is_registered(_poll_watcher_timer):
            bpy.app.timers.unregister(_poll_watcher_timer)
        thread = _WATCHER.thread
        _WATCHER.thread = None
        old_queue = _WATCHER.event_queue
        _WATCHER.event_queue = queue.Queue()
        proc = _WATCHER.bridge_proc
        exec_mode = _WATCHER.execution_mode
        inbox_job_dir = _WATCHER.inbox_job_dir
        outbox_job_dir = _WATCHER.outbox_job_dir
        gpudock_py = _WATCHER.gpudock_py
        bridge_py = _WATCHER.bridge_py
        if terminate_bridge:
            _WATCHER.bridge_proc = None
            _WATCHER.opencl_job = None
            _WATCHER.amd_rebind_pending = None
            _WATCHER.execution_mode = ""
            _WATCHER.inbox_job_dir = None
            _WATCHER.outbox_job_dir = None
            _WATCHER.gpudock_py = ""
            _WATCHER.bridge_py = ""
            _WATCHER.bridge_log_path = ""

    # 1. Always write cancel.flag FIRST on every bridge/local teardown path!
    if terminate_bridge and inbox_job_dir is not None:
        if proc is not None or (
            exec_mode != "LOCAL_SOLVE"
            and sync_wait
            and outbox_job_dir is not None
            and bool(read_unreleased_runtime(outbox_job_dir))
        ):
            _write_cancel_flag(inbox_job_dir)

    if thread is not None and thread.is_alive():
        thread.join(timeout=1.5)
    while True:
        try:
            old_queue.get_nowait()
        except queue.Empty:
            break

    if terminate_bridge:
        if exec_mode == "LOCAL_SOLVE":
            if proc is not None and proc.poll() is None:
                if sync_wait:
                    _graceful_terminate_local_proc(proc, grace_seconds=2.0)
                else:
                    reaper = threading.Thread(
                        target=_graceful_terminate_local_proc,
                        args=(proc, 5.0),
                        name="nedo-local-reaper",
                        daemon=True,
                    )
                    reaper.start()
        elif sync_wait:
            if (proc is not None and proc.poll() is None) or (outbox_job_dir is not None):
                _graceful_terminate_bridge(
                    proc,
                    grace_seconds=2.5,
                    outbox_job_dir=outbox_job_dir,
                    gpudock_py=gpudock_py,
                    bridge_py=bridge_py,
                    always_check_unreleased=True,
                )
        elif proc is not None and proc.poll() is None:
            # Non-blocking 30s background reaper: gives bridge time to delete Colab GPU cleanly,
            # falling back to detached --release-runtime BEFORE terminate/kill if still alive!
            reaper = threading.Thread(
                target=_graceful_terminate_bridge,
                args=(proc, 30.0),
                kwargs={
                    "outbox_job_dir": outbox_job_dir,
                    "gpudock_py": gpudock_py,
                    "bridge_py": bridge_py,
                    "always_check_unreleased": False,
                },
                name="nedo-bridge-reaper",
                daemon=True,
            )
            reaper.start()
        elif outbox_job_dir is not None:
            # Bridge already exited: still trigger detached sweep if runtime.json remained unreleased/pending.
            _try_spawn_detached_release(outbox_job_dir, gpudock_py, bridge_py)


def _start_job_watcher(
    scene_name: str,
    job_id: str,
    outbox_job_dir: Path,
    *,
    work_dir: str = "",
    inbox_job_dir: Path | None = None,
    bridge_proc: subprocess.Popen | None = None,
    bridge_log_path: str = "",
    gpudock_py: str = "",
    bridge_py: str = "",
    execution_mode: str = "",
    submitted_reuse_runtime: str = "",
    opencl_job: OpenCLJob | None = None,
    amd_rebind_pending: _AmdLiveBinding | None = None,
) -> None:
    if opencl_job is not None and (
        not isinstance(amd_rebind_pending, _AmdLiveBinding) or amd_rebind_pending.job_id != job_id
        or opencl_job.job_id != job_id or bridge_proc is None
    ):
        raise ValueError("The AMD watcher requires a sealed live submission and its owned child.")
    stop_active_watcher(terminate_bridge=True, sync_wait=False)

    resolved_outbox = Path(outbox_job_dir)
    resolved_inbox: Path | None = Path(inbox_job_dir) if inbox_job_dir is not None else None
    if resolved_inbox is None:
        if work_dir and job_id:
            resolved_inbox = Path(work_dir).resolve() / "inbox" / job_id
        elif resolved_outbox.parent.name == "outbox" and job_id:
            resolved_inbox = resolved_outbox.parent.parent / "inbox" / job_id

    resolved_gpudock_py = (gpudock_py or "").strip()
    resolved_bridge_py = (bridge_py or "").strip()
    if bridge_proc is not None and execution_mode != "LOCAL_SOLVE":
        proc_args = getattr(bridge_proc, "args", None)
        if isinstance(proc_args, (list, tuple)) and len(proc_args) >= 2:
            if not resolved_gpudock_py:
                resolved_gpudock_py = str(proc_args[0])
            if not resolved_bridge_py:
                resolved_bridge_py = str(proc_args[1])

    worker_label = (
        "AMD OpenCL Preview worker" if opencl_job is not None
        else ("Local solver" if execution_mode == "LOCAL_SOLVE" else "GPUDock bridge")
    )

    with _WATCHER.lock:
        # P1-6: Allocate a brand-new queue per job so an orphaned old thread can NEVER pollute it.
        new_queue: queue.Queue[dict[str, object]] = queue.Queue()
        new_stop_event = threading.Event()
        _WATCHER.stop_event = new_stop_event
        _WATCHER.event_queue = new_queue
        _WATCHER.scene_name = scene_name
        _WATCHER.job_id = job_id
        _WATCHER.execution_mode = execution_mode
        _WATCHER.submitted_reuse_runtime = submitted_reuse_runtime
        _WATCHER.work_dir = work_dir
        _WATCHER.inbox_job_dir = resolved_inbox
        _WATCHER.outbox_job_dir = resolved_outbox
        _WATCHER.gpudock_py = resolved_gpudock_py
        _WATCHER.bridge_py = resolved_bridge_py
        _WATCHER.bridge_proc = bridge_proc
        _WATCHER.bridge_log_path = bridge_log_path
        _WATCHER.opencl_job = opencl_job
        _WATCHER.amd_rebind_pending = amd_rebind_pending
        worker = threading.Thread(
            target=_watch_outbox_worker,
            args=(
                str(resolved_outbox),
                job_id,
                new_queue,
                new_stop_event,
                0.5,
                bridge_proc,
                bridge_log_path,
                worker_label,
                *((opencl_job,) if opencl_job is not None else ()),
            ),
            name=f"nedo-watcher-{job_id[:8]}",
            daemon=True,
        )
        _WATCHER.thread = worker
        worker.start()
        if not bpy.app.timers.is_registered(_poll_watcher_timer):
            bpy.app.timers.register(_poll_watcher_timer, first_interval=0.25, persistent=True)


@bpy.app.handlers.persistent
def _on_load_post(_dummy: object = None) -> None:
    """Recover FOLDER_SYNC watchers or cleanly reset stale running state after opening a .blend."""
    if is_live_preview_active():
        stop_live_preview_session(reason="load_post")
    invalidate_opencl_probe()
    stop_active_watcher(terminate_bridge=True, sync_wait=False)
    with _WATCHER.lock:
        _WATCHER.scene_name = ""
        _WATCHER.job_id = ""
        _WATCHER.execution_mode = ""
        _WATCHER.work_dir = ""

    ctx = getattr(bpy, "context", None)
    watcher_attached = False

    for scene in list(bpy.data.scenes):
        settings = getattr(scene, "nedo_settings", None)
        if settings is None or not getattr(settings, "is_running", False):
            continue

        mode = str(getattr(settings, "execution_mode", ""))
        job_id = str(getattr(settings, "active_job_id", "") or "").strip()

        if mode == "FOLDER_SYNC" and job_id and not watcher_attached:
            if amd_rebind.scene_claim(scene, job_id):
                settings.is_running = False
                settings.status_text = "AMD results can only be restored by verified rebind."
                continue
            work_dir = ""
            if ctx is not None:
                try:
                    work_dir = resolve_sync_dir(ctx, settings)
                except Exception:
                    work_dir = ""
            else:
                raw_sync = (getattr(settings, "sync_dir", "") or "").strip()
                if raw_sync:
                    work_dir = bpy.path.abspath(raw_sync)

            valid_id = False
            try:
                validate_job_id(job_id)
                valid_id = True
            except ValueError:
                valid_id = False

            if work_dir and valid_id:
                work_root = Path(work_dir).resolve()
                outbox_dir = work_root / "outbox" / job_id
                inbox_dir = work_root / "inbox" / job_id
                if outbox_dir.is_dir() or inbox_dir.is_dir():
                    status_state = ""
                    status_msg = ""
                    status_path = outbox_dir / "status.json"
                    if status_path.is_file():
                        try:
                            payload = json.loads(status_path.read_text(encoding="utf-8"))
                            if isinstance(payload, dict):
                                status_state = str(payload.get("state", "")).strip().lower()
                                status_msg = str(payload.get("message", "")).strip()
                        except (OSError, json.JSONDecodeError):
                            pass

                    if status_state == "failed":
                        settings.is_running = False
                        settings.status_text = (
                            f"Failed: {status_msg or 'Remote NeDO worker reported failure.'}"
                        )
                        continue
                    if status_state == "cancelled":
                        settings.is_running = False
                        settings.status_text = f"Cancelled: {status_msg}".strip(": ")
                        continue

                    settings.status_text = f"Resuming ({job_id[:8]})"
                    _start_job_watcher(
                        scene.name,
                        job_id,
                        outbox_dir,
                        work_dir=str(work_root),
                        inbox_job_dir=inbox_dir,
                        execution_mode="FOLDER_SYNC",
                    )
                    watcher_attached = True
                    continue

        settings.is_running = False
        settings.status_text = "Previous session ended — click Import or Solve"


def _resolve_active_work_dir(context: bpy.types.Context, settings) -> str:
    mode = str(getattr(settings, "execution_mode", ""))
    if mode == "GPUDOCK_DIRECT":
        if _WATCHER.work_dir and _WATCHER.execution_mode in ("", "GPUDOCK_DIRECT"):
            return _WATCHER.work_dir
        return resolve_gpudock_work_dir(context, settings)
    if mode == "LOCAL_SOLVE":
        if _WATCHER.work_dir and _WATCHER.execution_mode in ("", "LOCAL_SOLVE"):
            return _WATCHER.work_dir
        return resolve_local_work_dir(context, settings)
    return resolve_sync_dir(context, settings)


# ---------------------------------------------------------------------------
# Collection management operators
# ---------------------------------------------------------------------------


def _accept_live_preview_guard(
    op: bpy.types.Operator,
    settings,
    guard: dict[str, Any],
    action_label: str,
) -> bool:
    """Validate an ``ensure_live_preview_stopped`` result for a Blender Operator.

    Reports an error and stores a failure JSON report when cleanup failed; reports
    an INFO message when Live Preview was automatically stopped.
    """
    if not guard.get("ok", False):
        err_detail = guard.get("cleanup_errors") or guard.get("error") or "unknown error"
        err_msg = f"{action_label} blocked: failed to clean up Live Preview cleanly ({err_detail})."
        if settings is not None:
            _store_report_json(
                settings,
                {
                    "op": getattr(op, "bl_idname", ""),
                    "ok": False,
                    "error": err_msg,
                    "cleanup_errors": list(guard.get("cleanup_errors") or []),
                },
            )
        op.report({"ERROR"}, err_msg)
        return False
    if guard.get("was_active", False):
        op.report({"INFO"}, f"Stopped Live Preview before {action_label}.")
    return True


class NEDO_OT_cloth_add(bpy.types.Operator):
    bl_idname = "nedo.cloth_add"
    bl_label = "Add Cloth Item"
    bl_description = "Add a cloth garment slot to the NeDO simulation"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="cloth_add")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Add Cloth Item"):
            return {"CANCELLED"}
        item = settings.cloth_items.add()
        active = context.active_object
        if active is not None and active.type == "MESH":
            item.obj = active
        settings.cloth_active_index = len(settings.cloth_items) - 1
        _store_report_json(
            settings,
            {
                "op": self.bl_idname,
                "ok": True,
                "count": len(settings.cloth_items),
                "active_index": int(settings.cloth_active_index),
                "obj": item.obj.name if item.obj is not None else None,
            },
        )
        return {"FINISHED"}


def _cloth_layout_guard(context, settings, first_removed=None):
    """Return a recovery message instead of silently invalidating original slot indexes."""
    from .cloth_proxy import (
        allow_broken_proxy_slot_removal,
        assert_owned_solver_receipts,
        owned_proxy_state,
    )
    from .importer import _owned_sim_target
    if getattr(settings, "is_running", False):
        return "Finish or cancel the active solver before editing cloth slots."
    if not owned_proxy_state(context.scene):
        return ""
    recovery = "Use Restore garment sources before removing or reordering owned cloth slots."
    allowed, override = allow_broken_proxy_slot_removal(context.scene, settings, first_removed)
    if allowed:
        return ""
    if override:
        return override
    try:
        assert_owned_solver_receipts(context, settings)
    except (ValueError, TypeError, KeyError, RuntimeError, ReferenceError) as exc:
        return f"{recovery} {exc}"
    if first_removed is None or any(_owned_sim_target(slot.obj)
                                    for idx, slot in enumerate(settings.cloth_items) if idx >= first_removed):
        return recovery
    return ""


def _reject_if_owned_cloth_mutation(
    op: bpy.types.Operator,
    context: bpy.types.Context,
    settings,
    *,
    targets=None,
    require_clean_scene: bool = False,
) -> bool:
    """Cancel operator before mutating cloth if an owned simulation proxy is active."""
    from .cloth_proxy import guard_owned_cloth_mutation  # noqa: PLC0415

    guard = guard_owned_cloth_mutation(
        context,
        settings,
        targets=targets,
        require_clean_scene=require_clean_scene,
    )
    if not guard:
        return False
    err_msg = str(guard["error"])
    settings.status_text = err_msg
    report: dict[str, object] = {
        "op": getattr(op, "bl_idname", ""),
        "ok": False,
        "error": err_msg,
        "reason": guard["reason"],
    }
    if guard.get("recovery_op"):
        report["recovery_op"] = guard["recovery_op"]
    if guard.get("affected_targets"):
        report["affected_targets"] = guard["affected_targets"]
    _store_report_json(settings, report)
    op.report({"ERROR"}, err_msg)
    return True


def _remove_cloth_slot(settings, idx):
    """Remove one guarded slot, dropping or renumbering its stitch references."""
    settings.cloth_items.remove(idx)
    settings.cloth_active_index = max(0, min(idx, len(settings.cloth_items) - 1))
    stitches = settings.cross_stitch_items
    active_stitch = getattr(settings, "cross_stitch_active_index", 0)
    for stitch_idx in reversed(range(len(stitches))):
        stitch = stitches[stitch_idx]
        if idx in (stitch.cloth_a_index, stitch.cloth_b_index):
            stitches.remove(stitch_idx)
            if stitch_idx < active_stitch:
                active_stitch -= 1
            continue
        if stitch.cloth_a_index > idx:
            stitch.cloth_a_index -= 1
        if stitch.cloth_b_index > idx:
            stitch.cloth_b_index -= 1
    settings.cross_stitch_active_index = max(0, min(active_stitch, len(stitches) - 1))


class NEDO_OT_cloth_remove(bpy.types.Operator):
    bl_idname = "nedo.cloth_remove"
    bl_label = "Remove Cloth Item"
    bl_description = "Remove the selected cloth garment slot"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="cloth_remove")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Remove Cloth Item"):
            return {"CANCELLED"}
        idx = settings.cloth_active_index
        removed = False
        if 0 <= idx < len(settings.cloth_items):
            refusal = _cloth_layout_guard(context, settings, first_removed=idx)
            if refusal:
                settings.status_text = refusal
                _store_report_json(settings, {"op": self.bl_idname, "ok": False,
                                              "error": refusal, "recovery_op": "nedo.restore_cloth_sources"})
                self.report({"ERROR"}, refusal)
                return {"CANCELLED"}
            _remove_cloth_slot(settings, idx)
            removed = True
        _store_report_json(
            settings,
            {
                "op": self.bl_idname,
                "ok": True,
                "removed": removed,
                "count": len(settings.cloth_items),
                "active_index": int(settings.cloth_active_index),
            },
        )
        return {"FINISHED"}


class NEDO_OT_soft_add(bpy.types.Operator):
    bl_idname = "nedo.soft_add"
    bl_label = "Add Soft-Body Cage"
    bl_description = "Add a tetrahedral soft-body cage slot to the NeDO simulation"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="soft_add")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Add Soft-Body Cage"):
            return {"CANCELLED"}
        item = settings.soft_items.add()
        if settings.body_object is not None:
            item.target_body_obj = settings.body_object
        active = context.active_object
        if active is not None and active.type == "MESH" and active != settings.body_object:
            item.cage_obj = active
        settings.soft_active_index = len(settings.soft_items) - 1
        _store_report_json(
            settings,
            {
                "op": self.bl_idname,
                "ok": True,
                "count": len(settings.soft_items),
                "active_index": int(settings.soft_active_index),
                "cage": item.cage_obj.name if item.cage_obj is not None else None,
            },
        )
        return {"FINISHED"}


class NEDO_OT_soft_remove(bpy.types.Operator):
    bl_idname = "nedo.soft_remove"
    bl_label = "Remove Soft-Body Cage"
    bl_description = "Remove the selected soft-body cage slot"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="soft_remove")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Remove Soft-Body Cage"):
            return {"CANCELLED"}
        idx = settings.soft_active_index
        removed = False
        if 0 <= idx < len(settings.soft_items):
            settings.soft_items.remove(idx)
            settings.soft_active_index = max(0, min(idx, len(settings.soft_items) - 1))
            removed = True
        _store_report_json(
            settings,
            {
                "op": self.bl_idname,
                "ok": True,
                "removed": removed,
                "count": len(settings.soft_items),
                "active_index": int(settings.soft_active_index),
            },
        )
        return {"FINISHED"}


class NEDO_OT_cross_stitch_add(bpy.types.Operator):
    bl_idname = "nedo.cross_stitch_add"
    bl_label = "Add Cross-Cloth Stitch"
    bl_description = "Add a stitch line joining a vertex group on one garment to a vertex group on another"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        if _reject_if_owned_cloth_mutation(self, context, settings, require_clean_scene=True):
            return {"CANCELLED"}
        lp_guard = ensure_live_preview_stopped(context, reason="cross_stitch_add")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Add Cross-Cloth Stitch"):
            return {"CANCELLED"}
        n_cloth = len(settings.cloth_items)
        item = settings.cross_stitch_items.add()
        if n_cloth >= 2:
            active = max(0, min(int(settings.cloth_active_index), n_cloth - 1))
            item.cloth_a_index = active
            item.cloth_b_index = (active + 1) % n_cloth
        settings.cross_stitch_active_index = len(settings.cross_stitch_items) - 1
        _store_report_json(
            settings,
            {
                "op": self.bl_idname,
                "ok": True,
                "count": len(settings.cross_stitch_items),
                "active_index": int(settings.cross_stitch_active_index),
                "cloth_a_index": int(item.cloth_a_index),
                "cloth_b_index": int(item.cloth_b_index),
                "cloth_count": n_cloth,
            },
        )
        if n_cloth < 2:
            self.report({"WARNING"}, "Cross-cloth stitches need at least two garments in Cloth Garments.")
        return {"FINISHED"}


class NEDO_OT_cross_stitch_remove(bpy.types.Operator):
    bl_idname = "nedo.cross_stitch_remove"
    bl_label = "Remove Cross-Cloth Stitch"
    bl_description = "Remove the selected cross-cloth stitch"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="cross_stitch_remove")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Remove Cross-Cloth Stitch"):
            return {"CANCELLED"}
        idx = settings.cross_stitch_active_index
        removed = False
        if 0 <= idx < len(settings.cross_stitch_items):
            settings.cross_stitch_items.remove(idx)
            settings.cross_stitch_active_index = max(0, min(idx, len(settings.cross_stitch_items) - 1))
            removed = True
        _store_report_json(
            settings,
            {
                "op": self.bl_idname,
                "ok": True,
                "removed": removed,
                "count": len(settings.cross_stitch_items),
                "active_index": int(settings.cross_stitch_active_index),
            },
        )
        return {"FINISHED"}


class NEDO_OT_sync_rigid_cores(bpy.types.Operator):
    bl_idname = "nedo.sync_rigid_cores"
    bl_label = "Sync Rigid Cores"
    bl_description = (
        "Lock each soft cage's rigid core to one bone on both the render body and the proxy collider "
        "so triangle/rigid pins do not drift relative to the visible skin"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="sync_rigid_cores")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Sync Rigid Cores"):
            return {"CANCELLED"}
        body = settings.body_object
        proxy = settings.proxy_collider
        if body is None or proxy is None:
            msg = "Assign a Body Mesh and generate the Proxy Collider first."
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": msg})
            self.report({"ERROR"}, msg)
            return {"CANCELLED"}
        if len(settings.soft_items) == 0:
            msg = "No soft-body regions to sync."
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": msg})
            self.report({"ERROR"}, msg)
            return {"CANCELLED"}
        try:
            ensure_object_mode(context, [body, proxy])
            report = sync_rigid_cores_to_body_and_proxy(body, proxy, settings.soft_items)
        except Exception as exc:
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, f"Sync rigid cores failed: {exc}")
            return {"CANCELLED"}
        synced = len(report.get("items", []) or [])
        _store_report_json(settings, {"op": self.bl_idname, "ok": True, **report})
        self.report({"INFO"}, f"Synced rigid cores for {synced} soft region(s).")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# GPUDock direct Colab management operators
# ---------------------------------------------------------------------------


class NEDO_OT_sync_scene_frames(bpy.types.Operator):
    bl_idname = "nedo.sync_scene_frames"
    bl_label = "Sync Scene Frames"
    bl_description = "Copy the active scene timeline Start and End frames into NeDO Frame Start / End"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = context.scene
        settings = scene.nedo_settings
        start = max(0, int(scene.frame_start))
        end = max(max(1, start), int(scene.frame_end))
        settings.frame_start = start
        settings.frame_end = end
        _store_report_json(
            settings,
            {"op": self.bl_idname, "ok": True, "frame_start": start, "frame_end": end},
        )
        self.report({"INFO"}, f"Synced NeDO frame range to scene timeline ({start}..{end}).")
        return {"FINISHED"}


class NEDO_OT_check_local_env(bpy.types.Operator):
    bl_idname = "nedo.check_local_env"
    bl_label = "Check Local Environment"
    bl_description = "Inspect the chosen local device. AMD OpenCL Preview checks real hardware without submitting a solve"
    bl_options = {"REGISTER"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        prefs = get_addon_preferences(context)
        if selected_local_device(prefs) == AMD_OPENCL_DEVICE:
            op_id = getattr(self, "bl_idname", "nedo.check_local_env")
            try:
                with _WATCHER.lock:
                    proc = _WATCHER.bridge_proc
                if settings.is_running or (proc is not None and proc.poll() is None):
                    raise ValueError("Finish or cancel the current NeDO job before checking AMD OpenCL Preview.")
                status = begin_opencl_probe(prefs)
            except (OSError, RuntimeError, ValueError) as exc:
                safe_err = _redact_secret_text(str(exc))
                _store_report_json(
                    settings,
                    _sanitize_env_payload(
                        {"op": op_id, "ok": False, "device": AMD_OPENCL_DEVICE, "error": safe_err}
                    ),
                )
                self.report({"WARNING"}, safe_err)
                return {"CANCELLED"}
            if not bpy.app.timers.is_registered(_poll_amd_opencl_probe):
                bpy.app.timers.register(_poll_amd_opencl_probe, first_interval=0.1)
            safe_msg = _redact_secret_text(str(getattr(status, "message", "")))
            _store_report_json(
                settings,
                _sanitize_env_payload(
                    {
                        "op": op_id,
                        "ok": True,
                        "device": AMD_OPENCL_DEVICE,
                        "state": str(getattr(status, "state", "checking")),
                        "message": safe_msg,
                    }
                ),
            )
            self.report({"INFO"}, safe_msg)
            return {"FINISHED"}

        op_id = getattr(self, "bl_idname", "nedo.check_local_env")
        try:
            ok, msg, info = probe_local_env(context)
        except Exception as exc:
            safe_err = _redact_secret_text(str(exc))
            if hasattr(settings, "local_env_ready"):
                settings.local_env_ready = False
            if hasattr(settings, "local_status_text"):
                settings.local_status_text = safe_err[:220]
            _store_report_json(
                settings,
                _sanitize_env_payload({"op": op_id, "ok": False, "error": safe_err}),
            )
            self.report({"WARNING"}, f"Local Solve: {safe_err}")
            return {"CANCELLED"}
        safe_msg = _redact_secret_text(msg)
        if hasattr(settings, "local_env_ready"):
            settings.local_env_ready = bool(ok)
        if hasattr(settings, "local_status_text"):
            settings.local_status_text = safe_msg[:220]
        _store_report_json(
            settings,
            _sanitize_env_payload(
                {"op": op_id, "ok": bool(ok), "message": safe_msg, "info": info}
            ),
        )
        if ok:
            self.report({"INFO"}, f"Local Solve: {safe_msg}")
            return {"FINISHED"}
        self.report({"WARNING"}, f"Local Solve: {safe_msg}")
        return {"CANCELLED"}


class NEDO_OT_toggle_helpers(bpy.types.Operator):
    bl_idname = "nedo.toggle_helpers"
    bl_label = "Show/Hide Cages & Proxy"
    bl_description = "Toggle viewport visibility for the NeDO proxy collider and/or soft-body cages"
    bl_options = {"REGISTER", "UNDO"}

    target: EnumProperty(
        name="Helper Target",
        description="Which helper meshes to toggle (All, Soft Cages Only, or Proxy Collider Only)",
        items=[
            ("ALL", "All Helpers", "Toggle both soft-body cages and full-body proxy collider"),
            ("SOFT", "Soft Cages Only", "Toggle only orange soft-body cages"),
            ("PROXY", "Proxy Collider Only", "Toggle only cyan full-body proxy collider"),
        ],
        default="ALL",
        options={"HIDDEN", "SKIP_SAVE"},
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        helpers: list[tuple[bpy.types.Object, str]] = []
        target_mode = str(getattr(self, "target", "ALL") or "ALL").upper()

        proxy = getattr(settings, "proxy_collider", None)
        if target_mode in {"ALL", "PROXY"} and proxy is not None and proxy.name in bpy.data.objects:
            helpers.append((proxy, "PROXY"))
        if target_mode in {"ALL", "SOFT"}:
            seen = {o for o, _r in helpers}
            for s_item in settings.soft_items:
                cage = getattr(s_item, "cage_obj", None)
                if cage is not None and cage.name in bpy.data.objects and cage not in seen:
                    helpers.append((cage, "SOFT_CAGE"))
                    seen.add(cage)

        if not helpers:
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": False, "target": target_mode, "error": "No helper meshes to toggle."},
            )
            self.report({"INFO"}, "No NeDO proxy collider or soft-body cages to toggle.")
            return {"CANCELLED"}

        def _is_helper_visible(ob: bpy.types.Object) -> bool:
            if ob.hide_viewport:
                return False
            try:
                return not ob.hide_get(view_layer=context.view_layer)
            except RuntimeError:
                return True

        any_visible = any(_is_helper_visible(obj) for obj, _role in helpers)
        if any_visible:
            for obj, _role in helpers:
                hide_helper_keep_depsgraph(context, obj)
            self.report({"INFO"}, f"Hidden {len(helpers)} NeDO helper mesh(es) (Depsgraph active).")
        else:
            for obj, role in helpers:
                show_helper_wireframe(context, obj, role=role)
            self.report({"INFO"}, f"Shown {len(helpers)} NeDO helper mesh(es) ({target_mode.lower()}).")

        _store_report_json(
            settings,
            {
                "op": self.bl_idname,
                "ok": True,
                "target": target_mode,
                "hidden": bool(any_visible),
                "count": len(helpers),
                "helpers": [o.name for o, _r in helpers],
            },
        )
        _tag_view3d_redraw()
        return {"FINISHED"}


class NEDO_OT_check_gpudock(bpy.types.Operator):
    bl_idname = "nedo.check_gpudock"
    bl_label = "Check GPUDock"
    bl_description = "Check local gpudock-core auth, active Colab runtimes, and eligible GPUs"
    bl_options = {"REGISTER"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        info = check_gpudock_status(context)
        if info.get("ok"):
            msg = str(info.get("message", "GPUDock ready"))
            settings.gpudock_status_text = msg
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": True, "message": msg, "info": info},
            )
            self.report({"INFO"}, f"GPUDock: {msg}")
            return {"FINISHED"}
        err = str(info.get("error", "GPUDock check failed"))
        settings.gpudock_status_text = f"Error: {err[:120]}"
        _store_report_json(
            settings,
            {"op": self.bl_idname, "ok": False, "error": err, "info": info},
        )
        self.report({"WARNING"}, f"GPUDock check failed: {err}")
        return {"CANCELLED"}


class NEDO_OT_release_gpudock(bpy.types.Operator):
    bl_idname = "nedo.release_gpudock"
    bl_label = "Release GPU"
    bl_description = "Emergency teardown of all active Colab GPU runtimes to stop billing"
    bl_options = {"REGISTER"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        info = release_gpudock_runtimes(context)
        if info.get("ok"):
            msg = str(info.get("message", "Released Colab runtimes"))
            prev_reuse = str(getattr(settings, "reuse_remote_runtime", "") or "").strip()
            settings.reuse_remote_runtime = ""
            settings.gpudock_status_text = msg
            if (
                prev_reuse
                and not settings.is_running
                and "Warm GPU kept" in str(getattr(settings, "status_text", "") or "")
            ):
                settings.status_text = "Colab GPU released; saved warm runtime cleared"
            _store_report_json(
                settings,
                {
                    "op": self.bl_idname,
                    "ok": True,
                    "message": msg,
                    "cleared_reuse_runtime": prev_reuse,
                    "info": info,
                },
            )
            self.report({"INFO"}, f"GPUDock: {msg}")
            return {"FINISHED"}
        err = str(info.get("error", "Release failed"))
        settings.gpudock_status_text = f"Release failed: {err[:100]}"
        _store_report_json(
            settings,
            {"op": self.bl_idname, "ok": False, "error": err, "info": info},
        )
        self.report({"ERROR"}, f"GPUDock release failed: {err}")
        return {"CANCELLED"}


class NEDO_OT_clear_reuse_runtime(bpy.types.Operator):
    bl_idname = "nedo.clear_reuse_runtime"
    bl_label = "Clear Reuse Runtime"
    bl_description = "Forget the saved runtime name locally; this does not release the remote GPU"
    bl_options = {"REGISTER"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        if getattr(settings, "is_running", False):
            self.report({"WARNING"}, "Wait for the active solve before clearing its saved runtime.")
            return {"CANCELLED"}
        prev_reuse = str(getattr(settings, "reuse_remote_runtime", "") or "").strip()
        settings.reuse_remote_runtime = ""
        settings.gpudock_status_text = "Cleared saved warm runtime; next solve will allocate a fresh GPU"
        if (
            prev_reuse
            and not settings.is_running
            and "Warm GPU kept" in str(getattr(settings, "status_text", "") or "")
        ):
            settings.status_text = "Cleared saved warm runtime; next solve will allocate a fresh GPU"
        _store_report_json(
            settings,
            {
                "op": self.bl_idname,
                "ok": True,
                "cleared_reuse_runtime": prev_reuse,
            },
        )
        self.report({"INFO"}, "Cleared saved Colab warm runtime name.")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Geometry preparation operators (M3 one-click tools)
# ---------------------------------------------------------------------------


def _active_cloth_name(context, explicit):
    if explicit:
        return explicit
    st = context.scene.nedo_settings
    if 0 <= st.cloth_active_index < len(st.cloth_items):
        ob = st.cloth_items[st.cloth_active_index].obj
        if ob is not None:
            return ob.name
    raise ValueError("Select an active garment slot.")


def _is_op_prop_set(op, prop_name: str) -> bool:
    is_set = getattr(getattr(op, "properties", None), "is_property_set", None)
    try:
        return bool(is_set(prop_name)) if callable(is_set) else False
    except Exception:
        return False


def _follower_edit_poll(context) -> bool:
    st = getattr(getattr(context, "scene", None), "nedo_settings", None)
    return not bool(getattr(st, "is_running", False))


class NEDO_OT_build_cloth_sim_proxy(bpy.types.Operator):
    bl_idname = "nedo.build_cloth_sim_proxy"
    bl_label = "Build cloth simulation proxy"
    bl_options = {"REGISTER", "UNDO"}
    cloth_name: StringProperty(name="Source garment")
    target_tris: IntProperty(name="Target triangles", default=4500, min=4)
    strip_inner_shell: BoolProperty(default=False)
    sanitize_topology: BoolProperty(default=False)
    merge_distance_m: FloatProperty(default=1e-4, min=0, max=0.001, precision=6)
    auto_clearance_mm: FloatProperty(default=0, min=0, max=20)
    initial_overlap_exemption: BoolProperty(default=False)
    use_strict_rest_clearance: BoolProperty(name="Strict rest clearance", default=False, options={"SKIP_SAVE"})
    minimum_rest_clearance_mm: FloatProperty(
        name="Minimum rest clearance (mm)",
        default=2.5,
        min=2.5,
        options={"SKIP_SAVE"},
    )

    def invoke(self, context, event):
        st = context.scene.nedo_settings
        if not _is_op_prop_set(self, "use_strict_rest_clearance"):
            self.use_strict_rest_clearance = bool(getattr(st, "use_strict_rest_clearance", False))
        if not _is_op_prop_set(self, "minimum_rest_clearance_mm"):
            self.minimum_rest_clearance_mm = float(getattr(st, "minimum_rest_clearance_mm", 2.5))
        return self.execute(context)

    def execute(self, context):
        from .api import build_cloth_sim_proxy
        from .express_tools import proxy_operator_options
        settings = context.scene.nedo_settings
        try:
            target_cloth = _active_cloth_name(context, self.cloth_name)
            kwargs = proxy_operator_options(self, context)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        lp_guard = ensure_live_preview_stopped(context, reason="build_cloth_sim_proxy")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Build Cloth Simulation Proxy"):
            return {"CANCELLED"}
        try:
            res = build_cloth_sim_proxy(target_cloth, **kwargs)
            if not res.get("ok"):
                raise ValueError(res.get("error", "Proxy build failed."))
            for warning in res.get("warnings", ()):
                self.report({"WARNING"}, str(warning))
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class NEDO_OT_bind_cloth_followers(bpy.types.Operator):
    bl_idname = "nedo.bind_cloth_followers"
    bl_label = "Bind garment followers"
    bl_options = {"REGISTER", "UNDO"}
    cloth_name: StringProperty(name="Source or simulation proxy")
    body_name: StringProperty(name="Body mesh override", default="", options={"SKIP_SAVE"})
    followers: StringProperty(name="Ring trims (one name per semicolon)", options={"SKIP_SAVE"})
    soft_ties: StringProperty(name="Body-following ties (one name per semicolon)", options={"SKIP_SAVE"})
    skin_conform_names: StringProperty(
        name="Skin-conform garments (one name per semicolon)",
        default="",
        options={"SKIP_SAVE"},
    )
    rigid_accessories_json: StringProperty(name="Rigid accessories (JSON)", default="", options={"SKIP_SAVE"})
    soft_tie_anchors_json: StringProperty(name="Soft-tie anchors (JSON)", default="", options={"SKIP_SAVE"})
    poke_group: StringProperty(name="Local chest/neck protection group", options={"SKIP_SAVE"})
    clearance_mm: FloatProperty(name="Local clearance (mm)", default=1.5, min=0, max=5, options={"SKIP_SAVE"})
    local_smooth_iterations: IntProperty(
        name="Local smooth iterations",
        default=0,
        min=0,
        max=1000,
        options={"SKIP_SAVE"},
    )
    trim_method: StringProperty(name="Trim method", default="RING_PC2")
    allow_visual_self_intersection: BoolProperty(
        name="Allow reviewed visual self-intersections",
        default=False,
        options={"SKIP_SAVE"},
    )

    def invoke(self, context, event):
        from .express_tools import serialize_scene_follower_config
        try:
            synced = serialize_scene_follower_config(context.scene.nedo_settings)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        for prop_name, val in synced.items():
            if not _is_op_prop_set(self, prop_name):
                setattr(self, prop_name, val)
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        from .api import bind_cloth_followers
        from .express_tools import prepare_bind_cloth_followers_call
        settings = context.scene.nedo_settings
        try:
            target_cloth = _active_cloth_name(context, self.cloth_name)
            rings, kwargs = prepare_bind_cloth_followers_call(context, settings, target_cloth, self)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        lp_guard = ensure_live_preview_stopped(context, reason="bind_cloth_followers")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Bind Garment Followers"):
            return {"CANCELLED"}
        try:
            res = bind_cloth_followers(target_cloth, rings, **kwargs)
            if not res.get("ok"):
                raise ValueError(res.get("error", "Binding failed."))
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


def _edit_follower_list(op, context, items_attr: str, idx_attr: str, *, add: bool, bind_active_obj: bool = False):
    st = context.scene.nedo_settings
    if getattr(st, "is_running", False):
        op.report({"ERROR"}, tr(context, "err_solver_running_follower_edit"))
        return {"CANCELLED"}
    items = getattr(st, items_attr)
    if add:
        item = items.add()
        if bind_active_obj:
            active = getattr(context, "active_object", None)
            if active is not None and getattr(active, "type", None) == "MESH" and active != getattr(st, "body_object", None):
                item.obj = active
        setattr(st, idx_attr, len(items) - 1)
    else:
        idx = int(getattr(st, idx_attr, 0))
        if 0 <= idx < len(items):
            items.remove(idx)
            setattr(st, idx_attr, max(0, min(idx, len(items) - 1)))
    return {"FINISHED"}


class NEDO_OT_skin_conform_add(bpy.types.Operator):
    bl_idname = "nedo.skin_conform_add"
    bl_label = "Add Skin-Conform Garment"
    bl_options = {"REGISTER", "UNDO"}
    @classmethod
    def poll(cls, context): return _follower_edit_poll(context)
    def execute(self, context): return _edit_follower_list(self, context, "skin_conform_items", "skin_conform_active_index", add=True, bind_active_obj=True)


class NEDO_OT_skin_conform_remove(bpy.types.Operator):
    bl_idname = "nedo.skin_conform_remove"
    bl_label = "Remove Skin-Conform Garment"
    bl_options = {"REGISTER", "UNDO"}
    @classmethod
    def poll(cls, context): return _follower_edit_poll(context)
    def execute(self, context): return _edit_follower_list(self, context, "skin_conform_items", "skin_conform_active_index", add=False)


class NEDO_OT_rigid_accessory_add(bpy.types.Operator):
    bl_idname = "nedo.rigid_accessory_add"
    bl_label = "Add Rigid Accessory"
    bl_options = {"REGISTER", "UNDO"}
    @classmethod
    def poll(cls, context): return _follower_edit_poll(context)
    def execute(self, context): return _edit_follower_list(self, context, "rigid_accessory_items", "rigid_accessory_active_index", add=True, bind_active_obj=True)


class NEDO_OT_rigid_accessory_remove(bpy.types.Operator):
    bl_idname = "nedo.rigid_accessory_remove"
    bl_label = "Remove Rigid Accessory"
    bl_options = {"REGISTER", "UNDO"}
    @classmethod
    def poll(cls, context): return _follower_edit_poll(context)
    def execute(self, context): return _edit_follower_list(self, context, "rigid_accessory_items", "rigid_accessory_active_index", add=False)


class NEDO_OT_soft_tie_anchor_add(bpy.types.Operator):
    bl_idname = "nedo.soft_tie_anchor_add"
    bl_label = "Add Soft-Tie Anchor"
    bl_options = {"REGISTER", "UNDO"}
    @classmethod
    def poll(cls, context): return _follower_edit_poll(context)
    def execute(self, context): return _edit_follower_list(self, context, "soft_tie_anchor_items", "soft_tie_anchor_active_index", add=True)


class NEDO_OT_soft_tie_anchor_remove(bpy.types.Operator):
    bl_idname = "nedo.soft_tie_anchor_remove"
    bl_label = "Remove Soft-Tie Anchor"
    bl_options = {"REGISTER", "UNDO"}
    @classmethod
    def poll(cls, context): return _follower_edit_poll(context)
    def execute(self, context): return _edit_follower_list(self, context, "soft_tie_anchor_items", "soft_tie_anchor_active_index", add=False)


class NEDO_OT_prefill_detected_followers(bpy.types.Operator):
    bl_idname = "nedo.prefill_detected_followers"
    bl_label = "Load Detected Follower Candidates"
    bl_options = {"REGISTER", "UNDO"}
    open_panel: BoolProperty(name="Expand Follower Options", default=True)

    @classmethod
    def poll(cls, context):
        return _follower_edit_poll(context)

    def execute(self, context):
        from .express_tools import prefill_detected_followers_from_report
        settings = context.scene.nedo_settings
        if getattr(settings, "is_running", False):
            self.report({"ERROR"}, tr(context, "err_solver_running_follower_edit"))
            return {"CANCELLED"}
        try:
            level, msg = prefill_detected_followers_from_report(
                context, settings, open_panel=bool(getattr(self, "open_panel", True))
            )
            self.report({level}, msg)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}


class NEDO_OT_restore_cloth_sources(bpy.types.Operator):
    bl_idname = "nedo.restore_cloth_sources"
    bl_label = "Restore garment sources"
    bl_options = {"REGISTER", "UNDO"}
    def execute(self, context):
        from .api import restore_cloth_sources
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="restore_cloth_sources")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Restore Garment Sources"):
            return {"CANCELLED"}
        try:
            restore_cloth_sources(context=context)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc)); return {"CANCELLED"}


def _classified_with_triage(row, measured):
    """Keep group-aware nominal classification while adding measured intersections."""
    result = dict(row)
    diag = dict(row.get("diagnostics") or {})
    count = measured.get("self_intersections")
    diag["self_intersections"] = count
    result["diagnostics"] = diag
    if count and "rest_self_intersection" not in result.get("role_reasons", ()):
        result["role_reasons"] = [*result.get("role_reasons", ()), "rest_self_intersection"]
    if count and result["garment_role"] != "FIXED_KINEMATIC" and result["nominal_role"] in ("FOLLOWER_TRIM","RIGID_ACCESSORY","SKIN_CONFORM"):
        result["garment_role"] = "EXCLUDED_DIRTY"
    return result


class NEDO_OT_smart_detect_scene(bpy.types.Operator):
    bl_idname = "nedo.smart_detect_scene"
    bl_label = "Auto-Detect Character"
    bl_description = (
        "Inspect the scene to auto-pick the animated character Body Mesh, detect cloth garments "
        "and soft regions, and store a structured JSON report for humans and AI agents"
    )
    bl_options = {"REGISTER", "UNDO"}

    assign_clothes: BoolProperty(
        name="Auto-Add Detected Garments",
        description="Also populate Cloth Garments if empty",
        default=False,
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        from .api import inspect_scene  # noqa: PLC0415

        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="smart_detect_scene")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Auto-Detect Character"):
            return {"CANCELLED"}
        info = inspect_scene(context)
        body_cands = info.get("candidate_bodies") or []
        if settings.body_object is None and body_cands:
            best_name = str(body_cands[0]["name"])
            best_obj = bpy.data.objects.get(best_name)
            if best_obj is not None:
                settings.body_object = best_obj
                info = inspect_scene(context)
        from .garment_roles import partition_garments
        triage_list = []
        skipped_dirty = 0
        if self.assign_clothes:
            existing_ptrs = {it.obj.as_pointer() for it in settings.cloth_items if it.obj is not None}
            for slot in settings.cloth_items:
                proxy = slot.obj
                if proxy is not None and proxy.get("nedo_cloth_proxy_owner"):
                    source = proxy.get("nedo_cloth_proxy_source_ref")
                    if source is not None:
                        existing_ptrs.add(source.as_pointer())
            classified = []
            for row in info.get("classified_garments", ()):
                obj = context.scene.objects.get(row["name"])
                if obj is None or obj == settings.body_object:
                    continue
                try:
                    measured = inspect_cloth_candidate(context, obj, max_pairs=100)
                    updated = _classified_with_triage(row, measured)
                    triage_list.append({**measured, **updated})
                except Exception as exc:
                    measured = {"suitability": "UNSUITABLE", "error": str(exc)}
                    updated = {**row, "garment_role":"EXCLUDED_DIRTY", "error":str(exc)}
                    triage_list.append({**measured, **updated})
                classified.append(updated)
                if updated["garment_role"] != "SIM_CLOTH" or measured["suitability"] == "UNSUITABLE":
                    skipped_dirty += 1
                    continue
                if obj.as_pointer() in existing_ptrs:
                    continue
                slot = settings.cloth_items.add()
                slot.obj = obj
                if "Pin" in obj.vertex_groups: slot.pin_vgroup = "Pin"
                existing_ptrs.add(obj.as_pointer())
            if hasattr(settings, "last_cloth_triage_json"):
                settings.last_cloth_triage_json=json.dumps(triage_list,ensure_ascii=False,separators=(",",":"))
            info = {**inspect_scene(context), **partition_garments(classified)}

        _store_report_json(
            settings,
            {"op": self.bl_idname, "ok": True, "cloth_triage": triage_list, **info},
        )
        body_name = settings.body_object.name if settings.body_object is not None else "None"
        detected = info.get("detected_soft_regions") or []
        settings.status_text = f"Detected body={body_name}, soft={len(detected)}"
        if skipped_dirty > 0:
            self.report(
                {"WARNING"},
                f"Smart Detect: body={body_name}, excluded {skipped_dirty} reviewed, fixed, or non-sim garment part(s); see role diagnostics.",
            )
        else:
            self.report({"INFO"}, f"Smart Detect: body={body_name}, soft_regions={detected}")
        return {"FINISHED"}


_VALID_BODY_EDIT_PURPOSES = frozenset({"NONE", "SOFT_REFINE", "SOFT_NEW", "COLLIDER"})


def _find_view3d_override(context: bpy.types.Context) -> dict[str, object] | None:
    """Locate a VIEW_3D area/window/WINDOW-region dict suitable for ``context.temp_override``."""
    area = getattr(context, "area", None)
    win = getattr(context, "window", None)
    if area is not None and getattr(area, "type", "") == "VIEW_3D":
        view3d_area = area
    else:
        view3d_area = None
        screen = getattr(context, "screen", None)
        for cand in getattr(screen, "areas", ()) or ():
            if getattr(cand, "type", "") == "VIEW_3D":
                view3d_area = cand
                break
        if view3d_area is None:
            wm = getattr(context, "window_manager", None)
            for w in getattr(wm, "windows", ()) or ():
                scr = getattr(w, "screen", None)
                for cand in getattr(scr, "areas", ()) or ():
                    if getattr(cand, "type", "") == "VIEW_3D":
                        view3d_area = cand
                        win = w
                        break
                if view3d_area is not None:
                    break
    if view3d_area is None:
        return None
    override: dict[str, object] = {"area": view3d_area}
    if win is not None:
        override["window"] = win
    for reg in getattr(view3d_area, "regions", ()) or ():
        if getattr(reg, "type", "") == "WINDOW":
            override["region"] = reg
            break
    return override


def _set_view3d_tool_id(context: bpy.types.Context, tool_id: str) -> None:
    """Invoke ``wm.tool_set_by_id`` reliably even when triggered from the 3D View N-panel sidebar."""
    if bpy.app.background:
        return
    try:
        bpy.ops.wm.tool_set_by_id(name=tool_id, space_type="VIEW_3D")
    except Exception:
        try:
            bpy.ops.wm.tool_set_by_id(name=tool_id)
        except Exception:
            pass
    ws = getattr(context, "workspace", None)
    cur_id = ""
    if ws is not None:
        try:
            cur_tool = ws.tools.from_space_view3d_mode("EDIT_MESH")
            cur_id = str(getattr(cur_tool, "idname", "")) if cur_tool is not None else ""
        except Exception:
            cur_id = ""
    if cur_id == tool_id:
        return
    temp_override = getattr(context, "temp_override", None)
    override = _find_view3d_override(context)
    if callable(temp_override) and override is not None:
        try:
            with temp_override(**override):
                try:
                    bpy.ops.wm.tool_set_by_id(name=tool_id, space_type="VIEW_3D")
                except Exception:
                    bpy.ops.wm.tool_set_by_id(name=tool_id)
        except Exception:
            pass


def _restore_box_select_tool(context: bpy.types.Context) -> None:
    """Restore Box Select in GUI mode after leaving body Edit Mode."""
    if bpy.app.background:
        return
    if getattr(context, "space_data", None) is None and _find_view3d_override(context) is None:
        return
    try:
        bpy.ops.wm.tool_set_by_id(name="builtin.select_box", space_type="VIEW_3D")
        return
    except Exception:
        pass
    temp_override = getattr(context, "temp_override", None)
    override = _find_view3d_override(context)
    if callable(temp_override) and override is not None:
        try:
            with temp_override(**override):
                try:
                    bpy.ops.wm.tool_set_by_id(name="builtin.select_box", space_type="VIEW_3D")
                except Exception:
                    bpy.ops.wm.tool_set_by_id(name="builtin.select_box")
            return
        except Exception:
            pass
    try:
        bpy.ops.wm.tool_set_by_id(name="builtin.select_box")
    except Exception:
        pass


def _configure_circle_select_brush(
    context: bpy.types.Context,
    *,
    mode: str = "ADD",
    min_radius: int = 35,
) -> bool:
    """Activate Circle Select brush in additive (ADD) or eraser (SUB) mode safely."""
    if not bpy.app.background:
        _set_view3d_tool_id(context, "builtin.select_circle")
    ws = getattr(context, "workspace", None)
    if ws is None:
        return False
    try:
        tool = ws.tools.from_space_view3d_mode("EDIT_MESH", create=True)
        if tool is None:
            return False
        is_circle = str(getattr(tool, "idname", "")) == "builtin.select_circle"
        if not is_circle and not bpy.app.background:
            return False
        props = tool.operator_properties("view3d.select_circle")
        if mode in {"SET", "ADD", "SUB"}:
            props.mode = mode
        scene_obj = getattr(context, "scene", None)
        nedo_s = getattr(scene_obj, "nedo_settings", None)
        saved_r = int(getattr(nedo_s, "selection_brush_radius", 0) or 0)
        target_r = max(5, min(200, saved_r)) if saved_r > 0 else int(min_radius)
        if target_r > 0:
            if saved_r > 0 or int(getattr(props, "radius", 0)) < target_r:
                props.radius = int(target_r)
        return True
    except Exception:
        return False


def _soft_region_family_key(name: str) -> str:
    """Normalize a soft cage or vertex-group name to its anatomical family base (e.g. 'Bust')."""
    base = str(name or "").strip()
    for prefix in ("NeDO_Cage_", "NeDO_Soft_", "NeDO_Sel_"):
        if base.startswith(prefix):
            base = base[len(prefix):]
    for suffix in ("_L", "_R", ".L", ".R", "_l", "_r"):
        if base.endswith(suffix) and len(base) > len(suffix):
            base = base[: -len(suffix)]
            break
    return base.strip("_ ") or "Custom"


def _prune_superseded_soft_slots(
    settings,
    body_obj: bpy.types.Object,
    sel_idx: list[int],
    keep_cage_names: set[str],
) -> int:
    """Remove pre-existing soft cages heavily overlapped (>=35%) by a refined manual selection."""
    if not sel_idx or body_obj is None or body_obj.type != "MESH":
        return 0
    sel_set = set(int(i) for i in sel_idx)
    remove_indices: list[int] = []
    remove_objs: list[bpy.types.Object] = []
    for idx, s_item in enumerate(settings.soft_items):
        c_obj = getattr(s_item, "cage_obj", None)
        if c_obj is not None and c_obj.name in keep_cage_names:
            continue
        if getattr(s_item, "target_body_obj", None) not in (None, body_obj):
            continue
        tvg = str(getattr(s_item, "target_vgroup", "") or "").strip()
        if not tvg or tvg not in body_obj.vertex_groups:
            continue
        vg_idx = body_obj.vertex_groups[tvg].index
        slot_verts = 0
        overlap_verts = 0
        for v in body_obj.data.vertices:
            for g in v.groups:
                if g.group == vg_idx and g.weight >= 0.25:
                    slot_verts += 1
                    if v.index in sel_set:
                        overlap_verts += 1
                    break
        if slot_verts >= 12 and (overlap_verts / float(slot_verts)) >= 0.35:
            remove_indices.append(idx)
            if c_obj is not None:
                remove_objs.append(c_obj)
    for idx in reversed(remove_indices):
        settings.soft_items.remove(idx)
    for c_obj in remove_objs:
        try:
            od = c_obj.data
            bpy.data.objects.remove(c_obj, do_unlink=True)
            if od is not None and od.users == 0:
                bpy.data.meshes.remove(od)
        except Exception:
            pass
    if remove_indices and len(settings.soft_items) > 0:
        settings.soft_active_index = min(settings.soft_active_index, len(settings.soft_items) - 1)
    return len(remove_indices)


class NEDO_OT_set_selection_brush(bpy.types.Operator):
    bl_idname = "nedo.set_selection_brush"
    bl_label = "Set Selection Brush Mode"
    bl_description = "Switch Edit-Mode Circle Select brush between additive paint (ADD) and eraser (SUB)"
    bl_options = {"REGISTER"}

    mode: EnumProperty(
        name="Brush Mode",
        items=[
            ("ADD", "Paint (+)", "Add faces to selection on every stroke without clearing existing selection"),
            ("SUB", "Eraser (-)", "Erase faces from selection on every stroke"),
        ],
        default="ADD",
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        op_id = getattr(self, "bl_idname", "nedo.set_selection_brush")
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="set_selection_brush")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Selection Brush"):
            return {"CANCELLED"}
        body = settings.body_object
        if body is None or body.type != "MESH":
            _store_report_json(
                settings,
                {"op": op_id, "ok": False, "error": "Assign a Body Object first."},
            )
            self.report({"ERROR"}, "Assign a Body Object first.")
            return {"CANCELLED"}
        prev_context_mode = str(getattr(context, "mode", "OBJECT") or "OBJECT")
        prev_active = getattr(context.view_layer.objects, "active", None)
        prev_active_mode = str(getattr(prev_active, "mode", "") or "") if prev_active is not None else ""
        prev_selected = list(getattr(context, "selected_objects", ()) or ())
        ts_obj = getattr(context, "tool_settings", None)
        prev_mesh_select_mode = (
            tuple(ts_obj.mesh_select_mode)
            if (ts_obj is not None and hasattr(ts_obj, "mesh_select_mode"))
            else None
        )
        prev_mesh_sel = _snapshot_body_mesh_selection(body)
        if prev_mesh_sel is None:
            err_msg = f"Could not snapshot mesh selection on '{body.name}' before configuring selection brush."
            _store_report_json(
                settings,
                {
                    "op": op_id,
                    "ok": False,
                    "body": body.name,
                    "mode": str(self.mode),
                    "entered_edit": False,
                    "brush_configured": False,
                    "error": err_msg,
                },
            )
            self.report({"WARNING"}, err_msg)
            return {"CANCELLED"}
        entered_edit = False
        obj_selection_mutated = False
        mesh_mode_mutated = False
        helpers_suspended = False
        try:
            if body.mode != "EDIT":
                if context.mode != "OBJECT":
                    ret = bpy.ops.object.mode_set(mode="OBJECT")
                    if "FINISHED" not in ret:
                        raise RuntimeError(f"mode_set(OBJECT) returned {ret}")
                obj_selection_mutated = True
                for o in list(context.selected_objects):
                    if o != body:
                        o.select_set(False)
                body.select_set(True)
                context.view_layer.objects.active = body
                ret = bpy.ops.object.mode_set(mode="EDIT")
                if "FINISHED" not in ret:
                    raise RuntimeError(f"mode_set(EDIT) returned {ret}")
                entered_edit = True
            try:
                if ts_obj is not None:
                    mesh_mode_mutated = True
                    ts_obj.mesh_select_mode = (False, False, True)
            except Exception:
                pass
            brush_ok = _configure_circle_select_brush(context, mode=str(self.mode), min_radius=35)
            if not brush_ok:
                raise RuntimeError(
                    f"Could not configure Circle Select brush ({self.mode}) in active workspace."
                )
            if entered_edit:
                helpers_suspended = True
                suspend_helpers_for_body_edit(context, settings)
        except Exception as exc:
            restore_ok = True
            if entered_edit:
                try:
                    ret_obj = bpy.ops.object.mode_set(mode="OBJECT")
                    if isinstance(ret_obj, (set, frozenset)) and "FINISHED" not in ret_obj:
                        restore_ok = False
                except Exception:
                    restore_ok = False
                if mesh_mode_mutated and not _restore_body_mesh_selection(body, prev_mesh_sel):
                    restore_ok = False
                if not _restore_object_selection_and_mode(
                    context,
                    body,
                    prev_selected,
                    prev_active,
                    prev_context_mode,
                    prev_mesh_select_mode,
                    force_object_mode=False,
                    prev_active_mode=prev_active_mode,
                ):
                    restore_ok = False
            else:
                if prev_mesh_select_mode is not None and ts_obj is not None:
                    try:
                        ts_obj.mesh_select_mode = prev_mesh_select_mode
                    except Exception:
                        restore_ok = False
                if mesh_mode_mutated and not _restore_body_mesh_selection(body, prev_mesh_sel):
                    restore_ok = False
                if obj_selection_mutated or prev_context_mode != str(getattr(context, "mode", "OBJECT") or "OBJECT"):
                    if not _restore_object_selection_and_mode(
                        context,
                        body,
                        prev_selected,
                        prev_active,
                        prev_context_mode,
                        prev_mesh_select_mode,
                        force_object_mode=False,
                        prev_active_mode=prev_active_mode,
                    ):
                        restore_ok = False
            if helpers_suspended:
                try:
                    restore_helpers_after_body_edit(context, settings)
                except Exception:
                    restore_ok = False
            brush_err_payload: dict[str, object] = {
                "op": op_id,
                "ok": False,
                "body": body.name,
                "mode": str(self.mode),
                "entered_edit": False,
                "brush_configured": False,
                "error": str(exc),
            }
            if not restore_ok:
                brush_err_payload["restore_warning"] = (
                    "One or more prior viewport or selection states failed to restore cleanly."
                )
            _store_report_json(settings, brush_err_payload)
            self.report({"WARNING"}, f"Could not configure selection brush: {exc}")
            _tag_view3d_redraw()
            return {"CANCELLED"}
        _store_report_json(
            settings,
            {
                "op": op_id,
                "ok": True,
                "body": body.name,
                "mode": str(self.mode),
                "entered_edit": bool(entered_edit),
                "brush_configured": True,
            },
        )
        _tag_view3d_redraw()
        return {"FINISHED"}


class NEDO_OT_mirror_body_selection(bpy.types.Operator):
    bl_idname = "nedo.mirror_body_selection"
    bl_label = "Mirror Selection L/R"
    bl_description = "Symmetrically mirror the current Edit-Mode selection across the X midline (extend)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        op_id = getattr(self, "bl_idname", "nedo.mirror_body_selection")
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="mirror_body_selection")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Mirror Body Selection"):
            return {"CANCELLED"}
        body = settings.body_object
        if body is None or body.type != "MESH":
            _store_report_json(
                settings,
                {"op": op_id, "ok": False, "error": "Assign a Body Object first."},
            )
            self.report({"ERROR"}, "Assign a Body Object first.")
            return {"CANCELLED"}
        was_obj = body.mode != "EDIT"
        switched_to_edit = False
        try:
            if was_obj:
                if context.mode != "OBJECT":
                    ret = bpy.ops.object.mode_set(mode="OBJECT")
                    if "FINISHED" not in ret:
                        raise RuntimeError(f"mode_set(OBJECT) returned {ret}")
                for o in list(context.selected_objects):
                    if o != body:
                        o.select_set(False)
                body.select_set(True)
                context.view_layer.objects.active = body
                ret = bpy.ops.object.mode_set(mode="EDIT")
                if "FINISHED" not in ret:
                    raise RuntimeError(f"mode_set(EDIT) returned {ret}")
                switched_to_edit = True
            ret = bpy.ops.mesh.select_mirror(axis={"X"}, extend=True)
            if "FINISHED" not in ret:
                raise RuntimeError(f"mesh.select_mirror returned {ret}")
        except Exception as exc:
            restore_err = ""
            if switched_to_edit:
                try:
                    restore_ret = bpy.ops.object.mode_set(mode="OBJECT")
                    if "FINISHED" not in restore_ret:
                        restore_err = f" (and mode_set(OBJECT) restore returned {restore_ret})"
                except Exception as rest_exc:
                    restore_err = f" (and mode_set(OBJECT) restore failed: {rest_exc})"
            err_msg = f"{exc}{restore_err}"
            _store_report_json(
                settings,
                {"op": op_id, "ok": False, "body": body.name, "error": err_msg},
            )
            self.report({"WARNING"}, f"Mirror selection failed: {err_msg}")
            return {"CANCELLED"}
        if switched_to_edit:
            try:
                restore_ret = bpy.ops.object.mode_set(mode="OBJECT")
                if "FINISHED" not in restore_ret:
                    raise RuntimeError(f"mode_set(OBJECT) restore returned {restore_ret}")
            except Exception as exc:
                _store_report_json(
                    settings,
                    {"op": op_id, "ok": False, "body": body.name, "error": str(exc)},
                )
                self.report({"WARNING"}, f"Mirror selection mode restore failed: {exc}")
                return {"CANCELLED"}
        try:
            n_sel = len(_read_selected_vert_indices(body))
        except Exception:
            n_sel = 0
        _store_report_json(
            settings,
            {
                "op": op_id,
                "ok": True,
                "body": body.name,
                "axis": "X",
                "extend": True,
                "selected_verts": n_sel,
            },
        )
        return {"FINISHED"}


def _iter_eligible_soft_items_for_body(settings, body) -> list[tuple[int, object]]:
    """Return ``(index, s_item)`` slots owned by ``body`` with an existing target vertex group."""
    if body is None or (hasattr(body, "type") and body.type != "MESH"):
        return []
    vgroups = getattr(body, "vertex_groups", None)
    eligible: list[tuple[int, object]] = []
    for idx, s_item in enumerate(getattr(settings, "soft_items", ())):
        if getattr(s_item, "target_body_obj", None) not in (None, body):
            continue
        tvg = str(getattr(s_item, "target_vgroup", "") or "").strip()
        if not tvg:
            continue
        if vgroups is not None and tvg not in vgroups:
            continue
        eligible.append((idx, s_item))
    return eligible


class NEDO_OT_load_soft_selection(bpy.types.Operator):
    bl_idname = "nedo.load_soft_selection"
    bl_label = "Load Soft Region into Selection"
    bl_description = "Select current soft-body region vertices on Body Mesh and enter additive Paint Select for fine-tuning"
    bl_options = {"REGISTER", "UNDO"}

    region_family: StringProperty(
        name="Region Family",
        description="Optional anatomical region family to load (e.g. 'Bust', 'Glutes'); empty uses the active soft slot",
        default="",
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        op_id = getattr(self, "bl_idname", "nedo.load_soft_selection")
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="load_soft_selection")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Load Soft Selection"):
            return {"CANCELLED"}
        body = settings.body_object
        if body is None or body.type != "MESH" or body.data is None:
            _store_report_json(
                settings,
                {"op": op_id, "ok": False, "error": "Assign a Body Object first."},
            )
            self.report({"ERROR"}, "Assign a Body Object first.")
            return {"CANCELLED"}
        vg_names: list[str] = []
        family_name = "Bust"
        matched_idx: int | None = None
        indexed_active = _iter_eligible_soft_items_for_body(settings, body)
        req_family = str(getattr(self, "region_family", "") or "").strip()
        if req_family:
            req_key = _soft_region_family_key(req_family)
            req_low = req_key.lower()
            matched_indices: list[int] = []
            for idx, s_item in indexed_active:
                tvg = str(getattr(s_item, "target_vgroup", "") or "").strip()
                fam = _soft_region_family_key(tvg)
                if fam.lower() == req_low:
                    if not matched_indices:
                        family_name = fam
                    matched_indices.append(idx)
                    if tvg not in vg_names:
                        vg_names.append(tvg)
            if matched_indices:
                matched_idx = matched_indices[0]
            else:
                err_msg = f"No soft-body region matching '{req_family}' found to load."
                _store_report_json(
                    settings,
                    {"op": op_id, "ok": False, "body": body.name, "region_family": req_family, "error": err_msg},
                )
                self.report({"WARNING"}, err_msg)
                return {"CANCELLED"}
        elif indexed_active:
            eligible_by_idx = dict(indexed_active)
            act_idx = int(getattr(settings, "soft_active_index", 0))
            if act_idx in eligible_by_idx:
                anchor_idx, anchor_item = act_idx, eligible_by_idx[act_idx]
            else:
                anchor_idx, anchor_item = indexed_active[0]
            anchor_tvg = str(getattr(anchor_item, "target_vgroup", "") or "").strip()
            family_name = _soft_region_family_key(anchor_tvg)
            family_low = family_name.lower()
            matched_idx = anchor_idx
            for _idx, s_item in indexed_active:
                tvg = str(getattr(s_item, "target_vgroup", "") or "").strip()
                if _soft_region_family_key(tvg).lower() == family_low and tvg not in vg_names:
                    vg_names.append(tvg)
        if not vg_names:
            for vg in body.vertex_groups:
                low = vg.name.lower()
                if any(tok in low for tok in ("bust", "bnip", "breast", "oppai", "mune")):
                    vg_names.append(vg.name)
        if not vg_names:
            err_msg = "No existing soft-body vertex groups found to load."
            _store_report_json(
                settings,
                {"op": op_id, "ok": False, "body": body.name, "error": err_msg},
            )
            self.report({"WARNING"}, err_msg)
            return {"CANCELLED"}

        prev_active_idx = int(getattr(settings, "soft_active_index", 0))
        prev_region_name = getattr(settings, "selection_region_name", None)
        prev_purpose = getattr(settings, "body_edit_purpose", "NONE")
        prev_context_mode = str(getattr(context, "mode", "OBJECT") or "OBJECT")
        prev_body_mode = str(getattr(body, "mode", "OBJECT") or "OBJECT")
        prev_active = getattr(context.view_layer.objects, "active", None)
        prev_active_mode = str(getattr(prev_active, "mode", "") or "") if prev_active is not None else ""
        prev_selected = list(getattr(context, "selected_objects", ()) or ())
        prev_hide_viewport = bool(getattr(body, "hide_viewport", False))
        prev_hide_get: bool | None = None
        if hasattr(body, "hide_get") and callable(body.hide_get):
            try:
                prev_hide_get = bool(body.hide_get())
            except Exception:
                prev_hide_get = None
        ts_obj = getattr(context, "tool_settings", None)
        prev_mesh_select_mode = (
            tuple(ts_obj.mesh_select_mode)
            if (ts_obj is not None and hasattr(ts_obj, "mesh_select_mode"))
            else None
        )
        prev_mesh_sel = _snapshot_body_mesh_selection(body)
        if prev_mesh_sel is None:
            err_msg = f"Could not snapshot mesh selection on '{body.name}' before loading soft-body region."
            _store_report_json(
                settings,
                {
                    "op": op_id,
                    "ok": False,
                    "body": body.name,
                    "region_family": family_name,
                    "vgroups": vg_names,
                    "error": err_msg,
                },
            )
            self.report({"WARNING"}, err_msg)
            return {"CANCELLED"}
        prev_poly_sel, prev_edge_sel, prev_vert_sel = prev_mesh_sel
        mesh = body.data
        mesh_sel_mutated = False
        flushed_from_edit = False
        entered_edit = False
        try:
            if context.mode != "OBJECT":
                ret = bpy.ops.object.mode_set(mode="OBJECT")
                if isinstance(ret, (set, frozenset)) and "FINISHED" not in ret:
                    raise RuntimeError(f"mode_set(OBJECT) returned {ret}")
                flushed_from_edit = True
            if body.mode != "OBJECT":
                ensure_object_mode(context, [body])
                flushed_from_edit = True

            # Read synchronized mesh deform weights after Edit Mode (if any) flushed to body.data
            mesh = body.data
            vg_indices = {body.vertex_groups[n].index for n in vg_names if n in body.vertex_groups}
            sel_verts = [False] * len(mesh.vertices)
            for v in mesh.vertices:
                for g in v.groups:
                    if g.group in vg_indices and g.weight >= 0.10:
                        sel_verts[v.index] = True
                        break
            if not any(sel_verts):
                empty_restore_ok = True
                if flushed_from_edit:
                    try:
                        if not _restore_object_selection_and_mode(
                            context,
                            body,
                            prev_selected,
                            prev_active if prev_active is not None else (body if prev_body_mode == "EDIT" else None),
                            prev_context_mode if prev_context_mode != "OBJECT" else ("EDIT_MESH" if prev_body_mode == "EDIT" else "OBJECT"),
                            prev_mesh_select_mode,
                            force_object_mode=False,
                            prev_active_mode=prev_active_mode or (prev_body_mode if prev_active is None else ""),
                        ):
                            empty_restore_ok = False
                    except Exception:
                        empty_restore_ok = False
                err_msg = f"Soft-body region '{family_name}' has no vertices with weight >= 0.10 on '{body.name}'."
                empty_err_payload: dict[str, object] = {
                    "op": op_id,
                    "ok": False,
                    "body": body.name,
                    "region_family": family_name,
                    "vgroups": vg_names,
                    "error": err_msg,
                }
                if not empty_restore_ok:
                    empty_err_payload["restore_warning"] = (
                        "Failed to restore prior viewport selection or interaction mode cleanly."
                    )
                _store_report_json(settings, empty_err_payload)
                self.report({"WARNING"}, err_msg)
                return {"CANCELLED"}

            for o in list(context.selected_objects):
                if o != body:
                    o.select_set(False)
            body.hide_viewport = False
            try:
                body.hide_set(False)
            except RuntimeError:
                pass
            body.select_set(True)
            context.view_layer.objects.active = body

            mesh_sel_mutated = True
            if len(mesh.polygons):
                mesh.polygons.foreach_set("select", [False] * len(mesh.polygons))
            if len(mesh.edges):
                mesh.edges.foreach_set("select", [False] * len(mesh.edges))
            mesh.vertices.foreach_set("select", sel_verts)
            n_faces = 0
            for poly in mesh.polygons:
                if sum(1 for vi in poly.vertices if sel_verts[vi]) >= 2:
                    poly.select = True
                    n_faces += 1
            mesh.update()

            ret = bpy.ops.object.mode_set(mode="EDIT")
            if isinstance(ret, (set, frozenset)) and "FINISHED" not in ret:
                raise RuntimeError(f"mode_set(EDIT) returned {ret}")
            entered_edit = True
            try:
                if ts_obj is not None:
                    ts_obj.mesh_select_mode = (False, False, True)
            except Exception:
                pass
            if not _configure_circle_select_brush(context, mode="ADD", min_radius=35):
                raise RuntimeError("Could not configure Circle Select brush.")
            if matched_idx is not None:
                settings.soft_active_index = matched_idx
            if hasattr(settings, "selection_region_name"):
                settings.selection_region_name = family_name
            settings.body_edit_purpose = "SOFT_REFINE"
            suspend_helpers_for_body_edit(context, settings)
        except Exception as exc:
            restore_ok = True
            try:
                settings.soft_active_index = prev_active_idx
            except Exception:
                restore_ok = False
            if prev_region_name is not None and hasattr(settings, "selection_region_name"):
                try:
                    settings.selection_region_name = prev_region_name
                except Exception:
                    restore_ok = False
            try:
                settings.body_edit_purpose = prev_purpose
            except Exception:
                restore_ok = False
            if mesh_sel_mutated:
                try:
                    if (
                        entered_edit
                        or getattr(context, "mode", "OBJECT") != "OBJECT"
                        or getattr(body, "mode", "OBJECT") != "OBJECT"
                    ):
                        ret_obj = bpy.ops.object.mode_set(mode="OBJECT")
                        if isinstance(ret_obj, (set, frozenset)) and "FINISHED" not in ret_obj:
                            restore_ok = False
                except Exception:
                    restore_ok = False
                if prev_poly_sel is not None:
                    try:
                        if len(mesh.polygons) == len(prev_poly_sel):
                            mesh.polygons.foreach_set("select", prev_poly_sel)
                        else:
                            restore_ok = False
                    except Exception:
                        restore_ok = False
                else:
                    restore_ok = False
                if prev_edge_sel is not None:
                    try:
                        if len(mesh.edges) == len(prev_edge_sel):
                            mesh.edges.foreach_set("select", prev_edge_sel)
                        else:
                            restore_ok = False
                    except Exception:
                        restore_ok = False
                else:
                    restore_ok = False
                if prev_vert_sel is not None:
                    try:
                        if len(mesh.vertices) == len(prev_vert_sel):
                            mesh.vertices.foreach_set("select", prev_vert_sel)
                        else:
                            restore_ok = False
                    except Exception:
                        restore_ok = False
                else:
                    restore_ok = False
                try:
                    mesh.update()
                except Exception:
                    restore_ok = False
            try:
                body.hide_viewport = prev_hide_viewport
            except Exception:
                restore_ok = False
            if prev_hide_get is not None:
                try:
                    body.hide_set(prev_hide_get)
                except Exception:
                    restore_ok = False
            try:
                if not _restore_object_selection_and_mode(
                    context,
                    body,
                    prev_selected,
                    prev_active if prev_active is not None else (body if prev_body_mode == "EDIT" else None),
                    prev_context_mode if prev_context_mode != "OBJECT" else ("EDIT_MESH" if prev_body_mode == "EDIT" else "OBJECT"),
                    prev_mesh_select_mode,
                    force_object_mode=(entered_edit and not mesh_sel_mutated),
                    prev_active_mode=prev_active_mode or (prev_body_mode if prev_active is None else ""),
                ):
                    restore_ok = False
            except Exception:
                restore_ok = False
            try:
                restore_helpers_after_body_edit(context, settings)
            except Exception:
                restore_ok = False
            err_payload: dict[str, object] = {
                "op": op_id,
                "ok": False,
                "body": body.name,
                "region_family": family_name,
                "vgroups": vg_names,
                "error": str(exc),
            }
            if not restore_ok:
                err_payload["restore_warning"] = "One or more prior settings or viewport states failed to restore cleanly."
            _store_report_json(settings, err_payload)
            self.report({"ERROR"}, f"Could not load soft-body region '{family_name}': {exc}")
            return {"CANCELLED"}
        _tag_view3d_redraw()
        n_verts = int(sum(sel_verts))
        _store_report_json(
            settings,
            {
                "op": op_id,
                "ok": True,
                "body": body.name,
                "region_family": family_name,
                "vgroups": vg_names,
                "selected_verts": n_verts,
                "selected_faces": n_faces,
                "soft_active_index": int(getattr(settings, "soft_active_index", 0)),
            },
        )
        if len(mesh.polygons) > 0:
            self.report(
                {"INFO"},
                f"Loaded {family_name} ({n_faces} faces) into Paint Select — brush to add/erase directly.",
            )
        else:
            self.report(
                {"INFO"},
                f"Loaded {family_name} ({n_verts} vertices) into Paint Select — brush to add/erase directly.",
            )
        return {"FINISHED"}


class NEDO_OT_clear_body_selection(bpy.types.Operator):
    bl_idname = "nedo.clear_body_selection"
    bl_label = "Clear Body Selection"
    bl_description = "Deselect all vertices, edges and faces on the body mesh"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        op_id = getattr(self, "bl_idname", "nedo.clear_body_selection")
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="clear_body_selection")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Clear Body Selection"):
            return {"CANCELLED"}
        body = settings.body_object
        if body is None or body.type != "MESH" or body.data is None:
            _store_report_json(
                settings,
                {"op": op_id, "ok": False, "error": "Assign a Body Object first."},
            )
            self.report({"ERROR"}, "Assign a Body Object first.")
            return {"CANCELLED"}
        mesh = body.data
        is_edit = bool(mesh.is_editmode)
        try:
            if is_edit:
                import bmesh

                bm = bmesh.from_edit_mesh(mesh)
                for elements in (bm.faces, bm.edges, bm.verts):
                    for element in elements:
                        element.select = False
                bm.select_history.clear()
                bm.faces.active = None
                bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
            else:
                for elements in (mesh.polygons, mesh.edges, mesh.vertices):
                    if len(elements):
                        elements.foreach_set("select", [False] * len(elements))
                mesh.update()
        except Exception as exc:
            _store_report_json(
                settings,
                {"op": op_id, "ok": False, "body": body.name, "error": str(exc)},
            )
            self.report({"ERROR"}, f"Could not clear body selection: {exc}")
            return {"CANCELLED"}
        _store_report_json(
            settings,
            {"op": op_id, "ok": True, "body": body.name, "edit_mode": is_edit},
        )
        return {"FINISHED"}


class NEDO_OT_toggle_body_edit_mode(bpy.types.Operator):
    bl_idname = "nedo.toggle_body_edit_mode"
    bl_label = "Edit Body Selection"
    bl_description = "Switch Body Object between Object Mode and Edit Mode for direct manual range selection"
    bl_options = {"REGISTER", "UNDO"}

    clear_selection: BoolProperty(name="Clear Selection", default=False)
    purpose: StringProperty(name="Edit Purpose", default="")

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="toggle_body_edit_mode")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Body Edit Mode"):
            return {"CANCELLED"}
        body_obj = settings.body_object
        if body_obj is None or body_obj.type != "MESH":
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": False, "error": "Assign a Body Object first."},
            )
            self.report({"ERROR"}, "Assign a Body Object first.")
            return {"CANCELLED"}
        try:
            was_in_body_edit = body_obj.mode == "EDIT"
            body_obj.hide_viewport = False
            try:
                body_obj.hide_set(False)
            except RuntimeError:
                pass
            if was_in_body_edit:
                if context.mode != "OBJECT":
                    bpy.ops.object.mode_set(mode="OBJECT")
                if body_obj.mode != "OBJECT":
                    ensure_object_mode(context, [body_obj])
                settings.body_edit_purpose = "NONE"
                restore_helpers_after_body_edit(context, settings)
                _restore_box_select_tool(context)
            else:
                if context.mode != "OBJECT":
                    bpy.ops.object.mode_set(mode="OBJECT")
                # Isolate selection to body_obj so multi-object Edit Mode never happens.
                for obj in list(context.selected_objects):
                    if obj != body_obj:
                        obj.select_set(False)
                body_obj.select_set(True)
                context.view_layer.objects.active = body_obj
                bpy.ops.object.mode_set(mode="EDIT")
                try:
                    if hasattr(context, "tool_settings") and context.tool_settings is not None:
                        context.tool_settings.mesh_select_mode = (False, False, True)
                except Exception:
                    pass
                if self.clear_selection:
                    bpy.ops.mesh.select_all(action="DESELECT")
                _configure_circle_select_brush(context, mode="ADD", min_radius=35)
                purpose_val = str(self.purpose or "").strip().upper()
                if purpose_val in _VALID_BODY_EDIT_PURPOSES:
                    settings.body_edit_purpose = purpose_val
                suspend_helpers_for_body_edit(context, settings)
            _tag_view3d_redraw()
            _store_report_json(
                settings,
                {
                    "op": self.bl_idname,
                    "ok": True,
                    "body": body_obj.name,
                    "mode": str(body_obj.mode),
                    "purpose": str(settings.body_edit_purpose),
                },
            )
            return {"FINISHED"}
        except Exception as exc:
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, f"Could not toggle Edit Mode: {exc}")
            return {"CANCELLED"}


class NEDO_OT_cancel_body_edit(bpy.types.Operator):
    bl_idname = "nedo.cancel_body_edit"
    bl_label = "Cancel Body Edit"
    bl_description = "Exit body Edit Mode cleanly without modifying cages, proxy collider, or vertex groups"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="cancel_body_edit")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Cancel Body Edit"):
            return {"CANCELLED"}
        body_obj = settings.body_object
        try:
            if body_obj is not None and body_obj.type == "MESH":
                ensure_object_mode(context, [body_obj])
            elif context.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            settings.body_edit_purpose = "NONE"
            restore_helpers_after_body_edit(context, settings)
            _restore_box_select_tool(context)
            _tag_view3d_redraw()
            _store_report_json(
                settings,
                {
                    "op": self.bl_idname,
                    "ok": True,
                    "body": body_obj.name if body_obj is not None else "",
                    "mode": str(body_obj.mode) if body_obj is not None else str(context.mode),
                },
            )
            return {"FINISHED"}
        except Exception as exc:
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, f"Could not exit Edit Mode: {exc}")
            return {"CANCELLED"}


class NEDO_OT_set_collider_from_selection(bpy.types.Operator):
    bl_idname = "nedo.set_collider_from_selection"
    bl_label = "Set Collider Range from Selection"
    bl_description = (
        "Use selected vertices/faces on Body Object to define Collider Include, Exclude, or Recess range "
        "and immediately rebuild the watertight proxy collider"
    )
    bl_options = {"REGISTER", "UNDO"}

    action: EnumProperty(
        name="Action",
        items=[
            ("INCLUDE", "Include Only", "Restrict watertight proxy collider strictly to the selected region"),
            ("EXCLUDE", "Exclude Region", "Exclude the selected region from the proxy collider"),
            ("RECESS", "Recess Region", "Recess the proxy collider inward under the selected region"),
            ("CLEAR", "Reset Full Body", "Reset proxy collider scope back to Full Body"),
        ],
        default="INCLUDE",
    )

    rebuild_proxy: BoolProperty(
        name="Rebuild Proxy Immediately",
        default=True,
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        import numpy as np  # noqa: PLC0415

        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="set_collider_from_selection")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Set Collider From Selection"):
            return {"CANCELLED"}
        body_obj = settings.body_object
        if body_obj is None or body_obj.type != "MESH":
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": False, "action": str(self.action), "error": "Assign a Body Object first."},
            )
            self.report({"ERROR"}, "Assign a Body Object first.")
            return {"CANCELLED"}

        sel_idx: list[int] = []
        if self.action != "CLEAR":
            sel_idx = _read_selected_vert_indices(body_obj)
            if len(sel_idx) < 4:
                err_msg = (
                    f"Select at least 4 vertices/faces on '{body_obj.name}' first (got {len(sel_idx)})."
                )
                _store_report_json(
                    settings,
                    {
                        "op": self.bl_idname,
                        "ok": False,
                        "action": str(self.action),
                        "selected_verts": len(sel_idx),
                        "error": err_msg,
                    },
                )
                self.report({"ERROR"}, err_msg)
                return {"CANCELLED"}

        # Always exit Edit Mode on body_obj (including CLEAR and multi-active scenes) before mutating vgroups/proxy
        ensure_object_mode(context, [body_obj])
        settings.body_edit_purpose = "NONE"
        _restore_box_select_tool(context)

        nv = len(body_obj.data.vertices)
        w = np.zeros(nv, dtype=np.float32)
        if sel_idx:
            w[np.array(sel_idx, dtype=np.int64)] = 1.0

        if self.action == "INCLUDE":
            vg_name = "NeDO_Collider_Include"
            set_vgroup_weights(body_obj, vg_name, w)
            settings.proxy_collider_scope = "INCLUDE_VGROUP"
            settings.proxy_collider_vgroup = vg_name
        elif self.action == "EXCLUDE":
            vg_name = "NeDO_Collider_Exclude"
            set_vgroup_weights(body_obj, vg_name, w)
            settings.proxy_collider_scope = "EXCLUDE_VGROUP"
            settings.proxy_collider_vgroup = vg_name
        elif self.action == "RECESS":
            vg_name = "NeDO_Proxy_Recess_Manual"
            set_vgroup_weights(body_obj, vg_name, w)
            settings.recess_vgroup = vg_name
        else:
            settings.proxy_collider_scope = "FULL_BODY"
            settings.proxy_collider_vgroup = ""
            cur_recess = str(settings.recess_vgroup or "")
            if cur_recess == "NeDO_Proxy_Recess_Manual" or (
                cur_recess and cur_recess not in body_obj.vertex_groups
            ):
                settings.recess_vgroup = ""

        proxy_name = ""
        if self.rebuild_proxy:
            try:
                proxy_obj = create_watertight_proxy(
                    context,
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
                proxy_obj["nedo_source_body_name"] = body_obj.name
                proxy_obj["nedo_source_body_nverts"] = int(len(body_obj.data.vertices))
                settings.proxy_collider = proxy_obj
                proxy_name = proxy_obj.name
            except Exception as exc:
                restore_helpers_after_body_edit(context, settings)
                _tag_view3d_redraw()
                _store_report_json(
                    settings,
                    {
                        "op": self.bl_idname,
                        "ok": False,
                        "action": str(self.action),
                        "error": str(exc),
                    },
                )
                self.report({"ERROR"}, f"Collider range rebuild failed: {exc}")
                return {"CANCELLED"}

        restore_helpers_after_body_edit(context, settings)
        _tag_view3d_redraw()

        payload = {
            "op": self.bl_idname,
            "ok": True,
            "action": str(self.action),
            "selected_verts": len(sel_idx),
            "scope": str(settings.proxy_collider_scope),
            "vgroup": str(settings.proxy_collider_vgroup),
            "recess_vgroup": str(settings.recess_vgroup),
            "proxy": proxy_name,
        }
        _store_report_json(settings, payload)
        settings.status_text = f"Collider {self.action}: {settings.proxy_collider_scope} ({len(sel_idx)}v)"
        self.report({"INFO"}, f"Collider range updated ({self.action}, {len(sel_idx)}v -> {proxy_name or 'configured'}).")
        return {"FINISHED"}


def _apply_auto_cage_tissue_preset(settings, cages, prev_cages: set[str]) -> None:
    """Transfer ``settings.auto_cage_tissue_preset`` cleanly onto genuinely new soft items only.

    Suspends L/R mirror sync during initialization so creating a missing side cage (e.g. ``Bust.R``)
    never mirror-overwrites an existing opposite cage's (e.g. ``Bust.L``) manual tissue preset.
    """
    auto_tissue = str(getattr(settings, "auto_cage_tissue_preset", "UNIFORM") or "UNIFORM")
    built_names = {
        str(c.get("name", "")) for c in (cages or []) if isinstance(c, dict) and c.get("name")
    }
    if not built_names:
        return
    with suspend_soft_mirror_sync():
        for s_item in settings.soft_items:
            if s_item.cage_obj is None:
                continue
            cname = s_item.cage_obj.name
            if cname not in built_names or cname in prev_cages:
                continue
            s_item.tissue_preset = auto_tissue


class NEDO_OT_build_soft_from_selection(bpy.types.Operator):
    bl_idname = "nedo.build_soft_from_selection"
    bl_label = "Build Soft Cage from Selection"
    bl_description = (
        "Build smooth feathered soft-body cage(s) + cumulative recessed proxy directly from selected "
        "vertices/faces on Body Object (works on boneless meshes too)"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="build_soft_from_selection")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Build Soft Cage from Selection"):
            return {"CANCELLED"}
        body_obj = settings.body_object
        if body_obj is None or body_obj.type != "MESH":
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": False, "error": "Assign a Body Object first."},
            )
            self.report({"ERROR"}, "Assign a Body Object first.")
            return {"CANCELLED"}

        sel_idx = _read_selected_vert_indices(body_obj)
        if len(sel_idx) < 12:
            err_msg = (
                f"Select at least 12 vertices/faces on '{body_obj.name}' in Edit Mode first (got {len(sel_idx)})."
            )
            _store_report_json(
                settings,
                {
                    "op": self.bl_idname,
                    "ok": False,
                    "selected_verts": len(sel_idx),
                    "error": err_msg,
                },
            )
            self.report({"ERROR"}, err_msg)
            return {"CANCELLED"}

        ensure_object_mode(context, [body_obj])
        _restore_box_select_tool(context)

        auto_kpa = _clamp_kpa(float(getattr(settings, "auto_cage_young_kpa", 8.0)))
        prev_cages = {
            s_item.cage_obj.name
            for s_item in settings.soft_items
            if s_item.cage_obj is not None
        }
        try:
            summary = build_soft_region_from_vertices(
                context,
                settings,
                sel_idx,
                region_name=str(getattr(settings, "selection_region_name", "Custom") or "Custom"),
                auto_split_lr=bool(getattr(settings, "selection_split_lr", True)),
                young_kpa=auto_kpa,
            )
        except Exception as exc:
            settings.body_edit_purpose = "NONE"
            restore_helpers_after_body_edit(context, settings)
            _tag_view3d_redraw()
            settings.status_text = f"Selection cage failed: {exc}"
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, f"Build Soft Cage from Selection failed: {exc}")
            return {"CANCELLED"}

        cages = summary.get("cages", [])
        built_names = {str(c.get("name", "")) for c in cages if isinstance(c, dict)}
        _prune_superseded_soft_slots(settings, body_obj, sel_idx, built_names)
        with suspend_soft_mirror_sync():
            for s_item in settings.soft_items:
                if s_item.cage_obj is not None and s_item.cage_obj.name in built_names:
                    s_item.young_modulus_kpa = auto_kpa
                    s_item.young_modulus = auto_kpa * 1000.0
        _apply_auto_cage_tissue_preset(settings, cages, prev_cages)

        settings.body_edit_purpose = "NONE"
        restore_helpers_after_body_edit(context, settings)
        for s_item in settings.soft_items:
            if s_item.cage_obj is not None and s_item.cage_obj.name in built_names:
                show_helper_wireframe(context, s_item.cage_obj, role="SOFT_CAGE")
        _tag_view3d_redraw()

        _store_report_json(settings, {"op": self.bl_idname, "ok": True, **summary})
        settings.status_text = f"Built {len(cages)} selection cage(s)"
        self.report({"INFO"}, f"Built {len(cages)} soft cage(s) from {len(sel_idx)} selected vertices.")
        return {"FINISHED"}


class NEDO_OT_generate_proxy(bpy.types.Operator):
    bl_idname = "nedo.generate_proxy"
    bl_label = "Generate Proxy Collider"
    bl_description = (
        "Generate a watertight Voxel Remesh proxy collider from Body Object "
        "(respecting Collider Scope, Surface Offset, and fold-free monotonic recess)"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="generate_proxy")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Generate Proxy Collider"):
            return {"CANCELLED"}
        if settings.body_object is None:
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": False, "error": "Assign a Body Object first."},
            )
            self.report({"ERROR"}, "Assign a Body Object first.")
            return {"CANCELLED"}
        ensure_object_mode(context, [settings.body_object])
        try:
            proxy_obj = create_watertight_proxy(
                context,
                settings.body_object,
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
            proxy_obj["nedo_source_body_name"] = settings.body_object.name
            proxy_obj["nedo_source_body_nverts"] = int(len(settings.body_object.data.vertices))
            settings.proxy_collider = proxy_obj
            meta = json.loads(str(proxy_obj.get("nedo_collider_meta_json", "{}") or "{}"))
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": True, "proxy": proxy_obj.name, "meta": meta},
            )
            settings.status_text = f"Proxy created: {proxy_obj.name} ({len(proxy_obj.data.vertices)}v)"
            self.report({"INFO"}, f"Created watertight proxy collider '{proxy_obj.name}'.")
            return {"FINISHED"}
        except Exception as exc:
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, f"Proxy generation failed: {exc}")
            return {"CANCELLED"}


class NEDO_OT_auto_build_soft_cages(bpy.types.Operator):
    bl_idname = "nedo.auto_build_soft_cages"
    bl_label = "Auto-Build Soft Cages"
    bl_description = (
        "Auto-detect bust/glutes (or selection/custom) regions, build blunt-rim watertight cages, "
        "zero-cliff smooth skinning weights, and fold-free recessed proxy in one click"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="auto_build_soft_cages")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Auto-Build Soft Cages"):
            return {"CANCELLED"}
        if settings.body_object is None:
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": False, "error": "Assign a Body Object first."},
            )
            self.report({"ERROR"}, "Assign a Body Object first.")
            return {"CANCELLED"}

        if str(settings.auto_cage_region).upper() == "FROM_SELECTION":
            return bpy.ops.nedo.build_soft_from_selection()

        ensure_object_mode(context, [settings.body_object, settings.proxy_collider])

        prev_cages = {
            s_item.cage_obj.name
            for s_item in settings.soft_items
            if s_item.cage_obj is not None
        }
        try:
            summary = auto_build_soft_cages(context, settings)
        except Exception as exc:
            settings.status_text = f"Auto-build failed: {exc}"
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, f"Auto-Build Soft Cages failed: {exc}")
            return {"CANCELLED"}

        cages = summary.get("cages", [])
        built_names = {
            str(c.get("name", "")) for c in cages if isinstance(c, dict) and c.get("name")
        }
        auto_kpa = getattr(settings, "auto_cage_young_kpa", None)
        if auto_kpa is not None:
            kpa_val = _clamp_kpa(float(auto_kpa))
            pa_val = kpa_val * 1000.0
            with suspend_soft_mirror_sync():
                for s_item in settings.soft_items:
                    if s_item.cage_obj is not None and s_item.cage_obj.name in built_names:
                        if hasattr(s_item, "young_modulus_kpa"):
                            s_item.young_modulus_kpa = kpa_val
                        s_item.young_modulus = pa_val
        _apply_auto_cage_tissue_preset(settings, cages, prev_cages)
        for s_item in settings.soft_items:
            if s_item.cage_obj is not None and s_item.cage_obj.name in built_names:
                show_helper_wireframe(context, s_item.cage_obj, role="SOFT_CAGE")

        _store_report_json(settings, {"op": self.bl_idname, "ok": True, **summary})
        anchor = str(summary.get("anchor_bone", "") or "world")
        details = ", ".join(
            f"{c['name']}({c['verts']}v, ov={c.get('front_overhang_mm', 0.0)}mm, dih>={c['min_interior_dihedral_deg']}deg, out={c['max_skin_outside_mm']}mm)"
            for c in cages  # type: ignore[union-attr]
        )
        settings.status_text = f"Built {len(cages)} soft cage(s) [anchor: {anchor}]"
        self.report({"INFO"}, f"Auto-built {len(cages)} soft cage(s) (anchor={anchor}): {details}")
        return {"FINISHED"}


class NEDO_OT_clear_cloth_penetration(bpy.types.Operator):
    bl_idname = "nedo.clear_cloth_penetration"
    bl_label = "Clear Rest Penetration"
    bl_description = (
        "Push cloth garments gently outward at Frame Start to clear any initial penetration "
        "against Proxy Collider and Soft-Body Cages"
    )
    bl_options = {"REGISTER", "UNDO"}

    all_garments: BoolProperty(
        name="All Assigned Garments",
        description="Process every cloth garment in the Cloth Garments list (otherwise active item only)",
        default=True,
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        targets: list[bpy.types.Object] = []
        if self.all_garments:
            for item in settings.cloth_items:
                if item.obj is not None and item.obj.type == "MESH" and item.obj not in targets:
                    targets.append(item.obj)
        elif 0 <= settings.cloth_active_index < len(settings.cloth_items):
            obj = settings.cloth_items[settings.cloth_active_index].obj
            if obj is not None and obj.type == "MESH":
                targets.append(obj)

        if not targets:
            _store_report_json(
                settings,
                {
                    "op": self.bl_idname,
                    "ok": False,
                    "error": "Add and assign at least one Cloth Object first.",
                },
            )
            self.report({"ERROR"}, "Add and assign at least one Cloth Object first.")
            return {"CANCELLED"}

        if _reject_if_owned_cloth_mutation(self, context, settings, targets=targets):
            return {"CANCELLED"}
        lp_guard = ensure_live_preview_stopped(context, reason="clear_cloth_penetration")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Clear Cloth Penetration"):
            return {"CANCELLED"}

        ensure_object_mode(
            context,
            [
                *targets,
                settings.body_object,
                settings.proxy_collider,
                *(s.cage_obj for s in settings.soft_items),
            ],
        )

        min_gap_m = float(settings.cloth_clearance_gap_mm) / 1000.0
        try:
            reports = enforce_cloth_rest_clearance(
                context,
                settings,
                targets,
                min_gap_m=min_gap_m,
                max_iters=10,
            )
        except Exception as exc:
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, f"Clear Rest Penetration failed: {exc}")
            return {"CANCELLED"}

        total_pushed = sum(int(r.get("pushed_verts", 0)) for r in reports.values())
        total_pen = sum(int(r.get("pen_total", 0)) for r in reports.values())
        min_mm = min((float(r.get("min_overall_mm", 0.0)) for r in reports.values()), default=0.0)
        _store_report_json(
            settings,
            {
                "op": self.bl_idname,
                "ok": True,
                "pushed_verts": total_pushed,
                "pen_total": total_pen,
                "min_overall_mm": round(min_mm, 2),
                "reports": reports,
            },
        )
        settings.status_text = (
            f"Cloth clearance: pushed {total_pushed}v (min={min_mm:.1f}mm, pen={total_pen})"
        )
        self.report(
            {"INFO"},
            f"Cleared rest penetration on {len(reports)} garment(s): "
            f"pushed {total_pushed} verts, min gap={min_mm:.2f} mm, remaining penetrations={total_pen}.",
        )
        return {"FINISHED"}


class NEDO_OT_repair_cloth_manifold(bpy.types.Operator):
    bl_idname = "nedo.repair_cloth_manifold"
    bl_label = "Repair Non-Manifold Seams"
    bl_description = (
        "Split T-junction non-manifold cloth edges (>2 incident faces) cleanly while preserving "
        "UVs, Vertex Groups, and Shape Keys"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        targets: list[bpy.types.Object] = []
        for item in settings.cloth_items:
            if item.obj is not None and item.obj.type == "MESH" and item.obj not in targets:
                targets.append(item.obj)
        if not targets:
            _store_report_json(
                settings,
                {
                    "op": self.bl_idname,
                    "ok": False,
                    "error": "Add and assign at least one Cloth Object first.",
                },
            )
            self.report({"ERROR"}, "Add and assign at least one Cloth Object first.")
            return {"CANCELLED"}

        if _reject_if_owned_cloth_mutation(self, context, settings, targets=targets):
            return {"CANCELLED"}
        lp_guard = ensure_live_preview_stopped(context, reason="repair_cloth_manifold")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Repair Cloth Manifold"):
            return {"CANCELLED"}

        ensure_object_mode(context, targets)

        total_fixed = 0
        total_added = 0
        total_left = 0
        details: list[str] = []
        per_cloth: dict[str, dict[str, int]] = {}
        for c_obj in targets:
            try:
                res = repair_cloth_non_manifold_edges(c_obj)
            except Exception as exc:
                _store_report_json(
                    settings,
                    {"op": self.bl_idname, "ok": False, "cloth": c_obj.name, "error": str(exc)},
                )
                self.report({"ERROR"}, f"Repair failed on '{c_obj.name}': {exc}")
                return {"CANCELLED"}
            per_cloth[c_obj.name] = res
            before = int(res["non_manifold_before"])
            after = int(res["non_manifold_after"])
            added = int(res["verts_added"])
            total_fixed += max(0, before - after)
            total_added += added
            total_left += after
            if before > 0:
                details.append(f"{c_obj.name}: {before}->{after} (+{added}v)")

        _store_report_json(
            settings,
            {
                "op": self.bl_idname,
                "ok": total_left == 0,
                "repaired": total_fixed,
                "verts_added": total_added,
                "remaining": total_left,
                "reports": per_cloth,
            },
        )
        if total_fixed == 0 and total_left == 0:
            settings.status_text = "Cloth meshes already manifold"
            self.report({"INFO"}, "All assigned cloth meshes are already 100% manifold.")
            return {"FINISHED"}

        summary = "; ".join(details)
        settings.status_text = f"Repaired {total_fixed} seam edge(s) (+{total_added}v)"
        level = "WARNING" if total_left > 0 else "INFO"
        self.report({level}, f"Cloth seam repair: {summary}")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Core NeDO solve / import operators
# ---------------------------------------------------------------------------


class NEDO_OT_preflight_check(bpy.types.Operator):
    bl_idname = "nedo.preflight_check"
    bl_label = "Run Pre-Flight Check"
    bl_description = "Validate character scale, watertight proxy, cloth topology, and soft-body cages"
    bl_options = {"REGISTER"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        ok, errors, warnings = run_preflight_checks(context, settings, deep=bool(settings.deep_preflight))
        # The check already saved the structured rows. Never rerun an expensive deep check just for UI.
        try:
            issue_rows = json.loads(settings.last_preflight_issues_json or "[]")
        except (AttributeError, TypeError, ValueError):
            issue_rows = []
        settings.last_preflight_ok = ok
        _store_report_json(
            settings,
            {
                "op": self.bl_idname,
                "ok": bool(ok),
                "deep": bool(settings.deep_preflight),
                "errors": list(errors),
                "warnings": list(warnings),
                "issues": issue_rows,
            },
        )
        if ok:
            summary = f"OK ({len(warnings)} warning(s))"
            settings.last_preflight_summary = summary
            settings.status_text = f"Pre-flight: {summary}"
            for w in warnings:
                self.report({"WARNING"}, w)
            self.report({"INFO"}, f"NeDO Pre-Flight passed ({len(warnings)} warning(s)).")
            return {"FINISHED"}

        summary = f"FAILED ({len(errors)} error(s), {len(warnings)} warning(s))"
        settings.last_preflight_summary = summary
        settings.status_text = f"Pre-flight: {summary}"
        for w in warnings:
            self.report({"WARNING"}, w)
        for e in errors:
            self.report({"ERROR"}, e)
        return {"CANCELLED"}


class NEDO_OT_submit_solve(bpy.types.Operator):
    bl_idname = "nedo.submit_solve"
    bl_label = "Solve with NeDO"
    bl_description = (
        "Run pre-flight checks, export job bundle, and solve via Local GPU/CPU, "
        "Colab Direct (GPUDock), or Sync Folder non-blockingly"
    )
    bl_options = {"REGISTER"}

    mock_bridge: BoolProperty(
        name="Mock Bridge",
        description="Internal test flag: run gpudock_bridge.py / local_runner.py in offline mock mode",
        default=False,
        options={"HIDDEN", "SKIP_SAVE"},
    )

    mock_solve: BoolProperty(
        name="Mock Solve",
        description="Internal test flag: run local_runner.py with --mock-solve (zero torch/scipy requirement)",
        default=False,
        options={"HIDDEN", "SKIP_SAVE"},
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        from .exporter import cloth_proxy_receipt_issue
        ownership_issue = cloth_proxy_receipt_issue(context, settings)
        if ownership_issue is not None:
            # Refuse before stopping Live Preview, resolving backends or starting any worker.
            payload = [ownership_issue.to_dict()]
            settings.last_preflight_ok = False
            settings.last_preflight_summary = settings.status_text = ownership_issue.message
            settings.last_preflight_issues_json = json.dumps(payload, ensure_ascii=False)
            _store_report_json(settings, {"op": self.bl_idname, "ok": False,
                                          "error": ownership_issue.message, "issues": payload})
            self.report({"ERROR"}, ownership_issue.message)
            return {"CANCELLED"}
        lp_guard = ensure_live_preview_stopped(context, reason="submit_solve")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Offline Bake"):
            return {"CANCELLED"}
        mode = str(settings.execution_mode)
        is_direct = mode == "GPUDOCK_DIRECT"
        is_local = mode == "LOCAL_SOLVE"
        local_prefs = get_addon_preferences(context) if is_local else None
        is_amd = is_local and selected_local_device(local_prefs) == AMD_OPENCL_DEVICE
        opencl_runtime = None

        if is_direct:
            work_dir = resolve_gpudock_work_dir(context, settings)
        elif is_local:
            if is_amd:
                try:
                    if self.mock_solve or self.mock_bridge:
                        raise ValueError("AMD OpenCL Preview does not allow mock solving or fallback.")
                    with _WATCHER.lock:
                        proc = _WATCHER.bridge_proc
                    if settings.is_running or (proc is not None and proc.poll() is None):
                        raise ValueError("Finish or cancel the current NeDO job first.")
                    opencl_runtime = require_ready_opencl(local_prefs)
                    work_dir = resolve_local_work_dir(context, settings, require_local=True)
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                    settings.status_text = f"AMD OpenCL Preview blocked: {exc}"[:220]
                    _store_report_json(settings, {
                        "op": self.bl_idname, "ok": False, "execution_mode": mode,
                        "requested_backend": AMD_OPENCL_BACKEND, "error": str(exc),
                    })
                    self.report({"ERROR"}, str(exc))
                    return {"CANCELLED"}
            elif not (self.mock_solve or self.mock_bridge):
                env_ok, env_msg, env_info = probe_local_env(context, timeout=12.0)
                if hasattr(settings, "local_env_ready"):
                    settings.local_env_ready = bool(env_ok)
                if hasattr(settings, "local_status_text"):
                    settings.local_status_text = env_msg[:220]
                if not env_ok:
                    settings.status_text = f"Local CUDA unavailable: {env_msg}"[:220]
                    _store_report_json(
                        settings,
                        {
                            "op": self.bl_idname,
                            "ok": False,
                            "execution_mode": mode,
                            "error": env_msg,
                            "env": env_info,
                        },
                    )
                    self.report({"ERROR"}, env_msg)
                    return {"CANCELLED"}
            if not is_amd:
                work_dir = resolve_local_work_dir(context, settings)
        else:
            work_dir = resolve_sync_dir(context, settings)
            if not work_dir:
                err_msg = "Sync Folder is empty. Set it in the NeDO panel or Add-on Preferences."
                _store_report_json(
                    settings,
                    {"op": self.bl_idname, "ok": False, "execution_mode": mode, "error": err_msg},
                )
                self.report({"ERROR"}, err_msg)
                return {"CANCELLED"}

        ensure_object_mode(
            context,
            [
                settings.body_object,
                settings.proxy_collider,
                *(c.obj for c in settings.cloth_items),
                *(s.cage_obj for s in settings.soft_items),
                *(s.target_body_obj for s in settings.soft_items),
            ],
        )

        ok, errors, warnings = run_preflight_checks(
            context, settings, deep=is_amd or bool(getattr(settings, "deep_preflight", False) or getattr(settings, "initial_overlap_exemption", False))
        )
        settings.last_preflight_ok = ok
        for w in warnings:
            self.report({"WARNING"}, w)
        if not ok:
            settings.last_preflight_summary = f"FAILED ({len(errors)} error(s))"
            _store_report_json(
                settings,
                {
                    "op": self.bl_idname,
                    "ok": False,
                    "execution_mode": mode,
                    "errors": list(errors),
                    "warnings": list(warnings),
                },
            )
            for e in errors:
                self.report({"ERROR"}, e)
            return {"CANCELLED"}

        settings.last_preflight_summary = f"OK ({len(warnings)} warning(s))"
        amd_normalization_mode = None
        amd_rebind_pending = None
        submitted_amd_scene = None
        if is_amd:
            try:
                if getattr(settings, "sparse_target_transfer", False) and len(settings.soft_items):
                    raise ValueError("AMD cache binding requires ordinary PC2 target transfer. Turn off sparse target transfer.")
                submitted_amd_pointer = _amd_scene_pointer(context.scene)
                submitted_amd_scene = amd_rebind.scene_targets(context.scene, settings)
                submitted_amd_consent = _amd_consent_state(context, settings)
                # The exporter creates the UUID. The parent path is already
                # known, and the cache-root resolver does not depend on the leaf.
                work_root = Path(work_dir).resolve(strict=True)
                submitted_cache_root = amd_rebind.lock_cache_root(settings, work_root / "outbox" / ("0" * 32))
                if submitted_amd_consent.experimental_normalization:
                    amd_normalization_mode = submitted_amd_consent.normalization_mode
            except Exception as exc:
                settings.status_text = f"AMD submission blocked: {exc}"[:220]
                _store_report_json(settings, {"op": self.bl_idname, "ok": False, "execution_mode": mode,
                                              "requested_backend": AMD_OPENCL_BACKEND, "error": str(exc)})
                self.report({"ERROR"}, settings.status_text)
                return {"CANCELLED"}
        try:
            if amd_normalization_mode is None:
                job_id, inbox_job_dir = export_job_bundle(context, settings, work_dir)
            else:
                job_id, inbox_job_dir = export_job_bundle(
                    context, settings, work_dir, frozen_normalization_mode=amd_normalization_mode,
                )
        except Exception as exc:
            settings.status_text = f"Export failed: {exc}"
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": False, "execution_mode": mode, "error": str(exc)},
            )
            self.report({"ERROR"}, f"Export failed: {exc}")
            return {"CANCELLED"}

        outbox_job_dir = Path(work_dir).resolve() / "outbox" / job_id
        if is_amd:
            try:
                if getattr(settings, "initial_overlap_exemption", False) is True:
                    from .express_tools import require_amd_overlap_compatible
                    require_amd_overlap_compatible(inbox_job_dir)
                amd_rebind_pending = _seal_amd_live_binding(
                    context, settings, inbox_job_dir, outbox_job_dir, submitted_amd_scene,
                    submitted_amd_consent, scene_pointer=submitted_amd_pointer,
                    initial_cache_root=submitted_cache_root,
                )
            except Exception as exc:
                settings.status_text = f"AMD submission blocked: {exc}"[:220]
                _store_report_json(settings, {"op": self.bl_idname, "ok": False, "execution_mode": mode,
                                              "requested_backend": AMD_OPENCL_BACKEND, "job_id": job_id,
                                              "error": str(exc)})
                self.report({"ERROR"}, settings.status_text)
                return {"CANCELLED"}
        bridge_proc: subprocess.Popen | None = None
        bridge_log_str = ""
        opencl_job: OpenCLJob | None = None

        if is_direct:
            try:
                bridge_proc, log_path = spawn_gpudock_bridge(
                    context,
                    settings,
                    inbox_job_dir,
                    outbox_job_dir,
                    mock_bridge=bool(self.mock_bridge),
                    draft_mode=bool(settings.draft_mode),
                    keep_runtime=bool(settings.keep_remote_runtime),
                    reuse_runtime=str(settings.reuse_remote_runtime or ""),
                    max_reconnects=int(settings.max_reconnects),
                )
                bridge_log_str = str(log_path)
            except Exception as exc:
                settings.status_text = f"GPUDock launch failed: {exc}"
                _store_report_json(
                    settings,
                    {
                        "op": self.bl_idname,
                        "ok": False,
                        "execution_mode": mode,
                        "job_id": job_id,
                        "error": str(exc),
                    },
                )
                self.report({"ERROR"}, f"GPUDock launch failed: {exc}")
                return {"CANCELLED"}
        elif is_local:
            try:
                if is_amd:
                    amd_prefs = get_addon_preferences(context)
                    if _amd_consent_state(context, settings) != amd_rebind_pending.consent:
                        raise ValueError(tr(context, "amd_norm_changed_during_export"))
                    bridge_proc, log_path, opencl_job = spawn_opencl_subprocess(
                        opencl_runtime, amd_prefs, inbox_job_dir, outbox_job_dir,
                        normalization_mode=amd_normalization_mode,
                    )
                else:
                    bridge_proc, log_path = spawn_local_solve_subprocess(
                        context,
                        settings,
                        inbox_job_dir,
                        outbox_job_dir,
                        mock_solve=bool(self.mock_solve or self.mock_bridge),
                    )
                bridge_log_str = str(log_path)
            except Exception as exc:
                label = "AMD OpenCL Preview" if is_amd else "Local solve"
                settings.status_text = f"{label} launch failed: {exc}"
                _store_report_json(
                    settings,
                    {
                        "op": self.bl_idname,
                        "ok": False,
                        "execution_mode": mode,
                        "job_id": job_id,
                        "error": str(exc),
                        **({"requested_backend": AMD_OPENCL_BACKEND} if is_amd else {}),
                    },
                )
                self.report({"ERROR"}, f"{label} launch failed: {exc}")
                return {"CANCELLED"}

        settings.active_job_id = job_id
        settings.is_running = True
        settings.progress = 0.0
        if is_direct:
            settings.status_text = f"Colab Direct ({job_id[:8]})"
            mode_lbl = "GPUDock Direct Colab"
        elif is_amd:
            settings.status_text = f"AMD OpenCL Preview requested ({job_id[:8]}); verifying worker"
            mode_lbl = "AMD OpenCL Preview"
        elif is_local:
            settings.status_text = f"Local Solve ({job_id[:8]})"
            mode_lbl = "Local NVIDIA CUDA Direct"
        else:
            settings.status_text = f"Queued ({job_id[:8]})"
            mode_lbl = f"Sync Folder ({work_dir})"

        _start_job_watcher(
            context.scene.name,
            job_id,
            outbox_job_dir,
            work_dir=work_dir,
            inbox_job_dir=inbox_job_dir,
            bridge_proc=bridge_proc,
            bridge_log_path=bridge_log_str,
            execution_mode=mode,
            submitted_reuse_runtime=str(getattr(settings, "reuse_remote_runtime", "") or ""),
            **({"opencl_job": opencl_job} if opencl_job is not None else {}),
            **({"amd_rebind_pending": amd_rebind_pending} if amd_rebind_pending is not None else {}),
        )
        _store_report_json(
            settings,
            {
                "op": self.bl_idname,
                "ok": True,
                "job_id": job_id,
                "execution_mode": mode,
                "inbox_dir": str(inbox_job_dir),
                "outbox_dir": str(outbox_job_dir),
                "warnings": list(warnings),
                **({"requested_backend": AMD_OPENCL_BACKEND, "gpu_verified": False} if is_amd else {}),
            },
        )
        self.report({"INFO"}, f"Submitted NeDO job {job_id} via {mode_lbl}.")
        return {"FINISHED"}


class NEDO_OT_cancel_job(bpy.types.Operator):
    bl_idname = "nedo.cancel_job"
    bl_label = "Cancel Job"
    bl_description = (
        "Write cancel.flag, stop job monitor, and cleanly stop local solver or Colab GPU runtime"
    )
    bl_options = {"REGISTER"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        work_dir = _resolve_active_work_dir(context, settings)
        job_id = (settings.active_job_id or "").strip()

        # Write cancel.flag FIRST so local_runner.py / gpudock_bridge.py / folder_watcher detects it immediately!
        with _WATCHER.lock:
            watcher_inbox = _WATCHER.inbox_job_dir
            watcher_mode = _WATCHER.execution_mode
            opencl_job = _WATCHER.opencl_job
        if watcher_inbox is not None:
            _write_cancel_flag(watcher_inbox)

        if work_dir and job_id:
            try:
                validate_job_id(job_id)
                inbox_dir = Path(work_dir).resolve() / "inbox" / job_id
                if inbox_dir != watcher_inbox:
                    _write_cancel_flag(inbox_dir)
            except Exception as exc:
                self.report({"WARNING"}, f"Could not write cancel.flag: {exc}")

        stop_active_watcher(terminate_bridge=True, sync_wait=False)
        settings.is_running = False
        # Cancellation starts teardown, but does not prove the provider released this GPU.
        settings.status_text = "Cancelled"
        if opencl_job is not None:
            settings.status_text = "Cancelled: AMD OpenCL watcher stopped; no result attached"
            _store_report_json(settings, {
                "op": self.bl_idname, "ok": True, "job_id": opencl_job.job_id,
                "requested_backend": AMD_OPENCL_BACKEND, "cancel_requested": True, "bound_caches": 0,
            })
            self.report({"INFO"}, "AMD OpenCL cancellation requested; cache binding stopped.")
            return {"FINISHED"}
        report_payload: dict[str, object] = {"op": self.bl_idname, "ok": True, "job_id": job_id}
        _store_report_json(settings, report_payload)
        if watcher_mode == "LOCAL_SOLVE" or str(settings.execution_mode) == "LOCAL_SOLVE":
            self.report({"INFO"}, "Cancelled active NeDO local solve.")
        else:
            self.report({"INFO"}, "Cancelled active NeDO job (GPU teardown triggered if active).")
        return {"FINISHED"}


class NEDO_OT_import_result(bpy.types.Operator):
    bl_idname = "nedo.import_result"
    bl_label = "Import Result"
    bl_description = "Import ordinary result caches, or restore this scene's previously verified AMD caches"
    bl_options = {"REGISTER", "UNDO"}

    job_dir: StringProperty(
        name="Outbox Job Directory",
        description="Optional outbox for non-AMD results only; AMD restores the verified active scene job",
        subtype="DIR_PATH",
        default="",
    )

    verified_amd_rebind: BoolProperty(
        name="Rebind Previously Verified AMD Caches",
        description="Explicitly restore this scene's authenticated AMD cache without changing the active device",
        default=False,
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="import_result")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Import Result"):
            return {"CANCELLED"}
        explicit = (self.job_dir or "").strip()
        selected_device = selected_local_device(get_addon_preferences(context))
        if amd_rebind.use_verified_rebind(
            settings.execution_mode, selected_device,
            verified_request=bool(getattr(self, "verified_amd_rebind", False)),
        ):
            try:
                if explicit:
                    raise ValueError("AMD rebind uses only this scene's verified completed job. Do not choose an outbox folder.")
                proof = amd_rebind.authenticate_rebind(context, settings)
                restored = rebind_verified_amd_caches(context, settings, proof)
            except Exception as exc:
                detail = str(exc) if isinstance(exc, ValueError) else "The original locally verified AMD evidence or cache is unavailable."
                settings.status_text = f"AMD rebind refused: {detail}"
                _store_report_json(settings, {"op": self.bl_idname, "ok": False, "backend": AMD_OPENCL_BACKEND,
                                              "manual_amd_rebind": True, "error": detail, "bound_caches": 0})
                self.report({"ERROR"}, detail)
                return {"CANCELLED"}
            # Visual refresh is strictly downstream of the original verified rebind.
            # Never promote a display failure into a solver or evidence claim.
            from .importer import refresh_visual_followers
            visual = refresh_visual_followers(context, settings)
            settings.progress = 1.0
            settings.status_text = (f"Rebound {len(restored)} verified AMD cache(s)" if restored
                                    else "Verified AMD caches are already bound.")
            _store_report_json(settings, {"op": self.bl_idname, "ok": True, "job_id": proof.job_id,
                                          "backend": proof.backend, "manual_amd_rebind": True,
                                          "normalization_mode": proof.mode, "newly_bound_caches": len(restored),
                                          "verified_cache_count": len(proof.rows), "attached": list(restored),
                                          "visual_followers": visual, "worker_started": False})
            self.report({"INFO"}, settings.status_text)
            return {"FINISHED"}
        if explicit:
            outbox_dir = Path(bpy.path.abspath(explicit)).resolve()
        else:
            work_dir = _resolve_active_work_dir(context, settings)
            job_id = (settings.active_job_id or "").strip()
            if not work_dir or not job_id:
                err_msg = "Set Work/Sync Folder and Active Job ID (or pass job_dir)."
                _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": err_msg})
                self.report({"ERROR"}, err_msg)
                return {"CANCELLED"}
            try:
                validate_job_id(job_id)
            except ValueError as exc:
                _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            outbox_dir = Path(work_dir).resolve() / "outbox" / job_id

        try:
            _require_ordinary_outbox(outbox_dir, context.scene, outbox_dir.name)
            attached = import_job_result(context, settings, outbox_dir)
            from .importer import refresh_visual_followers
            visual = refresh_visual_followers(context, settings)
        except Exception as exc:
            settings.status_text = f"Import failed: {exc}"
            _store_report_json(
                settings,
                {
                    "op": self.bl_idname,
                    "ok": False,
                    "outbox_dir": str(outbox_dir),
                    "error": str(exc),
                },
            )
            self.report({"ERROR"}, f"Import failed: {exc}")
            return {"CANCELLED"}

        settings.is_running = False
        settings.progress = 1.0
        settings.status_text = f"Imported {len(attached)} cache(s)"
        _store_report_json(
            settings,
            {
                "op": self.bl_idname,
                "ok": True, "visual_followers": visual,
                "outbox_dir": str(outbox_dir),
                "attached": list(attached),
            },
        )
        self.report({"INFO"}, f"Imported {len(attached)} NeDO PC2 cache(s).")
        return {"FINISHED"}


class NEDO_OT_clear_caches(bpy.types.Operator):
    bl_idname = "nedo.clear_caches"
    bl_label = "Clear NeDO Caches"
    bl_description = "Remove all NeDO_* MESH_CACHE modifiers from scene cloth and soft-body meshes"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="clear_caches")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Clear NeDO Caches"):
            return {"CANCELLED"}
        try:
            removed = clear_nedo_caches(context, settings)
        except Exception as exc:
            settings.status_text = f"Cache cleanup failed: {exc}"
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, settings.status_text)
            return {"CANCELLED"}
        settings.status_text = "Cache cleanup completed."
        _store_report_json(settings, {"op": self.bl_idname, "ok": True, "removed": list(removed)})
        # The list can include an owned proxy restoration or a retained user's reference,
        # not just deleted cache modifiers. Do not report that count as deleted caches.
        self.report({"INFO"}, settings.status_text)
        return {"FINISHED"}


class NEDO_OT_export_alembic(bpy.types.Operator):
    bl_idname = "nedo.export_alembic"
    bl_label = "Export Baked Alembic (.abc)"
    bl_description = (
        "Export baked NeDO character body and cloth caches as an Alembic (.abc) geometry cache "
        "for Unreal Engine, Unity, Maya, or Houdini"
    )
    bl_options = {"REGISTER"}

    filepath: StringProperty(
        name="File Path",
        description="Output Alembic (.abc) path",
        subtype="FILE_PATH",
        default="",
    )
    filter_glob: StringProperty(default="*.abc", options={"HIDDEN"})
    include_uncached: BoolProperty(
        name="Include Uncached Meshes",
        description="Allow exporting configured body/cloth even before NeDO MESH_CACHE modifiers are attached",
        default=False,
        options={"SKIP_SAVE"},
    )

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        settings = context.scene.nedo_settings
        if not self.include_uncached and not collect_baked_export_objects(context, settings):
            msg = "No baked NeDO MESH_CACHE found — run Solve or Import before exporting Alembic."
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": msg})
            self.report({"ERROR"}, msg)
            return {"CANCELLED"}
        if not self.filepath:
            self.filepath = default_export_filepath(context, settings, ".abc")
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="export_alembic")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Export Alembic"):
            return {"CANCELLED"}
        target_path = self.filepath or default_export_filepath(context, settings, ".abc")
        try:
            res = export_baked_cache(
                context,
                settings,
                target_path,
                export_format="ALEMBIC",
                include_uncached=bool(self.include_uncached),
            )
        except Exception as exc:
            settings.status_text = f"Alembic export failed: {exc}"[:220]
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, f"Alembic export failed: {exc}")
            return {"CANCELLED"}

        out_name = Path(str(res["filepath"])).name
        settings.status_text = f"Exported Alembic: {out_name}"
        _store_report_json(settings, {"op": self.bl_idname, **res})
        self.report(
            {"INFO"},
            f"Exported Alembic ({len(res['objects'])} mesh(es), {int(res['size_bytes']):,} B): {res['filepath']}",
        )
        return {"FINISHED"}


class NEDO_OT_export_usd(bpy.types.Operator):
    bl_idname = "nedo.export_usd"
    bl_label = "Export Baked USD (.usd)"
    bl_description = (
        "Export baked NeDO character body and cloth caches as an animated USD (.usd) file "
        "for Unreal Engine, Unity, Maya, or Houdini"
    )
    bl_options = {"REGISTER"}

    filepath: StringProperty(
        name="File Path",
        description="Output USD (.usd / .usda / .usdc) path",
        subtype="FILE_PATH",
        default="",
    )
    filter_glob: StringProperty(default="*.usd;*.usda;*.usdc;*.usdz", options={"HIDDEN"})
    include_uncached: BoolProperty(
        name="Include Uncached Meshes",
        description="Allow exporting configured body/cloth even before NeDO MESH_CACHE modifiers are attached",
        default=False,
        options={"SKIP_SAVE"},
    )

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        settings = context.scene.nedo_settings
        if not self.include_uncached and not collect_baked_export_objects(context, settings):
            msg = "No baked NeDO MESH_CACHE found — run Solve or Import before exporting USD."
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": msg})
            self.report({"ERROR"}, msg)
            return {"CANCELLED"}
        if not self.filepath:
            self.filepath = default_export_filepath(context, settings, ".usd")
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="export_usd")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Export USD"):
            return {"CANCELLED"}
        target_path = self.filepath or default_export_filepath(context, settings, ".usd")
        try:
            res = export_baked_cache(
                context,
                settings,
                target_path,
                export_format="USD",
                include_uncached=bool(self.include_uncached),
            )
        except Exception as exc:
            settings.status_text = f"USD export failed: {exc}"[:220]
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, f"USD export failed: {exc}")
            return {"CANCELLED"}

        out_name = Path(str(res["filepath"])).name
        settings.status_text = f"Exported USD: {out_name}"
        _store_report_json(settings, {"op": self.bl_idname, **res})
        self.report(
            {"INFO"},
            f"Exported USD ({len(res['objects'])} mesh(es), {int(res['size_bytes']):,} B): {res['filepath']}",
        )
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Express Easy Mode & 1-Click Ergonomic Operators
# ---------------------------------------------------------------------------


class NEDO_OT_fix_preflight_issue(bpy.types.Operator):
    bl_idname = "nedo.fix_preflight_issue"
    bl_label = "Auto-Fix Issue"
    bl_description = "Automatically repair a detected pre-flight issue and re-run the check"
    bl_options = {"REGISTER", "UNDO"}

    code: StringProperty(name="Issue Code", default="")
    target: StringProperty(name="Target Object", default="")
    auto_clearance_mm: FloatProperty(name="Proxy clearance (mm)", default=0, min=0, max=20)

    allow_destructive: BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context, event):
        if self.code.strip().upper() == "CLOTH_SELF_INTERSECT":
            # Blender calls execute only after the user accepts this confirmation.
            self.allow_destructive = True
            return context.window_manager.invoke_confirm(self, event)
        return self.execute(context)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from .express_tools import run_preflight_fix_and_recheck, preflight_proxy_refusal  # noqa: PLC0415

        settings = context.scene.nedo_settings
        flags = {"auto_clearance_mm": self.auto_clearance_mm} if self.code == "CLOTH_PROXY_AUTO_CLEARANCE" else {}
        refusal = preflight_proxy_refusal(context, settings, self.code, self.target,
                                          allow_destructive=self.allow_destructive, **flags)
        if refusal:
            settings.status_text = str(refusal["error"])
            _store_report_json(settings, {"op": self.bl_idname, "code": self.code, **refusal})
            self.report({"ERROR"}, settings.status_text)
            return {"CANCELLED"}
        lp_guard = ensure_live_preview_stopped(context, reason="fix_preflight_issue")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Fix Pre-Flight Issue"):
            return {"CANCELLED"}
        try:
            res = run_preflight_fix_and_recheck(context, settings, self.code, target=self.target,
                                                allow_destructive=self.allow_destructive, **flags)
        except Exception as exc:
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": False, "code": self.code, "error": str(exc)},
            )
            self.report({"ERROR"}, f"Auto-fix failed ({self.code}): {exc}")
            return {"CANCELLED"}

        if not res.get("ok", False):
            err_msg = str(res.get("error", "Auto-fix failed"))
            if res.get("recovery_op"):
                settings.status_text = err_msg
            _store_report_json(
                settings,
                {
                    "op": self.bl_idname,
                    "ok": False,
                    "code": self.code,
                    "fix": res.get("fix"),
                    "error": err_msg,
                    **({"recovery_op": res["recovery_op"]} if res.get("recovery_op") else {}),
                },
            )
            self.report({"ERROR"}, f"Auto-fix failed ({self.code}): {err_msg}")
            return {"CANCELLED"}

        _store_report_json(
            settings,
            {
                "op": self.bl_idname,
                "ok": True,
                "fix": res["fix"],
                "preflight_ok": bool(res["preflight_ok"]),
                "deep_rechecked": bool(res.get("deep_rechecked", False)),
                "issues": res["issues"],
            },
        )
        self.report({"INFO"}, f"Auto-fixed {self.code} ({settings.last_preflight_summary}).")
        _tag_view3d_redraw()
        return {"FINISHED"}


class NEDO_OT_auto_pin_cloth(bpy.types.Operator):
    bl_idname = "nedo.auto_pin_cloth"
    bl_label = "Auto-Pin Garment"
    bl_description = "Automatically generate a garment pin vertex group and highlight pinned vertices in orange"
    bl_options = {"REGISTER", "UNDO"}

    expand_delta: IntProperty(
        name="Expand Delta",
        description="Adjust pin width rings (+1 = more pinned, -1 = less pinned, 0 = keep current)",
        default=0,
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        if not (0 <= settings.cloth_active_index < len(settings.cloth_items)):
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": False, "error": "Select a cloth garment first."},
            )
            self.report({"WARNING"}, "Select a cloth garment first.")
            return {"CANCELLED"}
        c_item = settings.cloth_items[settings.cloth_active_index]
        c_obj = c_item.obj
        if c_obj is None or c_obj.type != "MESH":
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": False, "error": "Active cloth item has no valid mesh assigned."},
            )
            self.report({"WARNING"}, "Active cloth item has no valid mesh assigned.")
            return {"CANCELLED"}

        if _reject_if_owned_cloth_mutation(self, context, settings, targets=[c_obj]):
            return {"CANCELLED"}
        lp_guard = ensure_live_preview_stopped(context, reason="auto_pin_cloth")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Auto-Pin Cloth"):
            return {"CANCELLED"}

        new_expand = max(0, min(6, int(c_item.express_pin_expand) + int(self.expand_delta)))

        try:
            res = auto_pin_garment(
                context,
                settings.body_object,
                c_obj,
                garment_type=str(c_item.express_garment_type),
                expand_rings=new_expand,
                auto_bind_armature=True,
                highlight=True,
            )
        except Exception as exc:
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, f"Auto-Pin failed: {exc}")
            return {"CANCELLED"}

        c_item.express_pin_expand = new_expand
        c_item.pin_vgroup = str(res.get("pin_vgroup", "") or "")
        _store_report_json(settings, {"op": self.bl_idname, **res})
        self.report(
            {"INFO"},
            f"Auto-Pin '{c_obj.name}': {res['pinned_verts']}/{res['total_verts']} verts pinned ({res['garment_type']}).",
        )
        _tag_view3d_redraw()
        return {"FINISHED"}


class NEDO_OT_clear_pin_preview(bpy.types.Operator):
    bl_idname = "nedo.clear_pin_preview"
    bl_label = "Hide Pin Preview"
    bl_description = "Remove the orange/gray pin preview color overlay from registered cloth garments"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        cleared = 0
        for c_item in settings.cloth_items:
            if clear_pin_preview(c_item.obj):
                cleared += 1
        _store_report_json(settings, {"op": self.bl_idname, "ok": True, "cleared": cleared})
        self.report({"INFO"}, f"Cleared pin preview on {cleared} garment(s).")
        _tag_view3d_redraw()
        return {"FINISHED"}


class NEDO_OT_apply_test_motion(bpy.types.Operator):
    bl_idname = "nedo.apply_test_motion"
    bl_label = "Add Test Motion"
    bl_description = "Apply a universal Bounce / Twist / Jog test animation to the character root"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="apply_test_motion")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Apply Test Motion"):
            return {"CANCELLED"}
        if settings.body_object is None or settings.body_object.type != "MESH":
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": False, "error": "Assign or auto-detect a Body Mesh first."},
            )
            self.report({"WARNING"}, "Assign or auto-detect a Body Mesh first.")
            return {"CANCELLED"}
        f0 = int(settings.frame_start)
        f1 = max(f0 + 59, int(settings.frame_end))
        try:
            res = apply_test_motion(
                context,
                settings.body_object,
                preset=str(settings.express_test_motion),
                frame_start=f0,
                frame_end=f1,
            )
        except Exception as exc:
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, f"Test motion failed: {exc}")
            return {"CANCELLED"}
        settings.frame_start = int(res["frame_range"][0])
        settings.frame_end = int(res["frame_range"][1])
        settings.status_text = f"Test motion: {res['preset']} ({f0}-{f1})"
        _store_report_json(settings, {"op": self.bl_idname, **res})
        self.report({"INFO"}, f"Applied {res['preset']} test motion to '{res['target']}'.")
        _tag_view3d_redraw()
        return {"FINISHED"}


class NEDO_OT_clear_test_motion(bpy.types.Operator):
    bl_idname = "nedo.clear_test_motion"
    bl_label = "Clear Test Motion"
    bl_description = "Remove the NeDO test motion and restore the character's original rest transform"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="clear_test_motion")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Clear Test Motion"):
            return {"CANCELLED"}
        try:
            res = clear_test_motion(context, settings.body_object)
        except Exception as exc:
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, f"Clear test motion failed: {exc}")
            return {"CANCELLED"}
        _store_report_json(settings, {"op": self.bl_idname, **res})
        skipped = res.get("skipped_targets") or {}
        if res.get("restored"):
            tgt = str(res.get("target") or "character")
            if skipped:
                self.report({"WARNING"}, f"Cleared test motion on '{tgt}', but protected: {skipped}")
            else:
                self.report({"INFO"}, f"Cleared test motion on '{tgt}'.")
        elif skipped:
            self.report({"WARNING"}, f"Protected user animation — did not overwrite: {skipped}")
            _tag_view3d_redraw()
            return {"CANCELLED"}
        else:
            self.report({"INFO"}, "No active NeDO test motion to clear.")
        _tag_view3d_redraw()
        return {"FINISHED"}


class NEDO_OT_express_prepare(bpy.types.Operator):
    bl_idname = "nedo.express_prepare"
    bl_label = "One-Click Prepare All"
    bl_description = (
        "Auto-detect character if needed, build soft cages & watertight proxy, auto-pin/bind clothes, "
        "repair seams, clear rest penetration, hide helper meshes, and run pre-flight check"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        from .api import inspect_scene  # noqa: PLC0415

        settings = context.scene.nedo_settings
        if _reject_if_owned_cloth_mutation(self, context, settings, require_clean_scene=True):
            return {"CANCELLED"}
        prev_region = str(getattr(settings, "auto_cage_region", ""))
        if prev_region == "CUSTOM":
            # A custom vertex-group name is meaningful only on the intended mesh.
            # Reject invalid authoring before stopping an effective live preview.
            body_obj = settings.body_object
            if body_obj is None or body_obj.type != "MESH":
                msg = tr(context, "custom_body_required")
                _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": msg})
                self.report({"ERROR"}, msg)
                return {"CANCELLED"}
            vg_l = str(getattr(settings, "auto_cage_vgroup_l", "") or "").strip()
            vg_r = str(getattr(settings, "auto_cage_vgroup_r", "") or "").strip()
            vgroups = getattr(body_obj, "vertex_groups", None)
            custom_err = ""
            if not vg_l and not vg_r:
                custom_err = (
                    "Custom region selected: assign at least one Custom Vertex Group "
                    "(L / Primary or R Optional) on the Body Mesh first."
                )
            else:
                missing_vgs = [
                    vgn
                    for vgn in (vg_l, vg_r)
                    if vgn and (vgroups is None or vgn not in vgroups)
                ]
                if missing_vgs:
                    missing_desc = ", ".join(f"'{v}'" for v in missing_vgs)
                    custom_err = (
                        f"Custom region vertex group(s) {missing_desc} not found on '{body_obj.name}'. "
                        "Select existing vertex group(s) on the Body Mesh first."
                    )
            if custom_err:
                _store_report_json(
                    settings,
                    {"op": self.bl_idname, "ok": False, "error": custom_err},
                )
                self.report({"ERROR"}, custom_err)
                return {"CANCELLED"}
        lp_guard = ensure_live_preview_stopped(context, reason="express_prepare")
        if not _accept_live_preview_guard(self, settings, lp_guard, "One-Click Prepare"):
            return {"CANCELLED"}

        # 1. Auto-detect body & recommended clothes if body is missing
        body_obj = settings.body_object
        if body_obj is None:
            info = inspect_scene(context)
            cands = info.get("candidate_bodies") or []
            if not cands:
                _store_report_json(
                    settings,
                    {"op": self.bl_idname, "ok": False, "error": "No character body mesh detected in the scene."},
                )
                self.report({"ERROR"}, "No character body mesh detected in the scene.")
                return {"CANCELLED"}
            body_obj = bpy.data.objects.get(str(cands[0]["name"]))
        if body_obj is None or body_obj.type != "MESH":
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": False, "error": "Assign a valid Body Mesh first."},
            )
            self.report({"ERROR"}, "Assign a valid Body Mesh first.")
            return {"CANCELLED"}

        if settings.body_object is None:
            settings.body_object = body_obj
        # A preconfigured or restricted context may not expose a scene inventory.
        # In that case prepare only its existing slots and do not invent candidates.
        can_inspect = getattr(context.scene, "objects", None) is not None
        detected = inspect_scene(context) if can_inspect else {}
        if can_inspect and len(settings.cloth_items) == 0:
            result = bpy.ops.nedo.smart_detect_scene(assign_clothes=True)
            if "FINISHED" not in result:
                self.report({"ERROR"}, "Garment classification failed.")
                return {"CANCELLED"}
            detected = json.loads(getattr(settings, "last_report_json", "") or "{}")

        sel_idx_before_obj = (
            _read_selected_vert_indices(body_obj) if prev_region == "FROM_SELECTION" else []
        )

        ensure_object_mode(context, [body_obj, *(c.obj for c in settings.cloth_items)])

        # 2. Build soft cages & proxy collider:
        # Prefer FOOTPRINT_REMESH for Bust-only Express (avoids sternum spillover),
        # while keeping MONOTONIC_REMESH for AUTO_ALL / Glutes / Thighs / Arms so curved
        # lower-body pockets get full recess depth and rich skin enclosure.
        soft_built = 0
        soft_fallback_reason = ""
        prev_rebuild = bool(settings.auto_cage_rebuild_proxy)
        prev_recess_mode = str(getattr(settings, "recess_mode", "MONOTONIC_REMESH"))
        if prev_recess_mode == "MONOTONIC_REMESH" and prev_region == "BUST_AUTO":
            settings.recess_mode = "FOOTPRINT_REMESH"
        effective_recess_mode = str(getattr(settings, "recess_mode", prev_recess_mode))
        prev_cages = {
            s_item.cage_obj.name
            for s_item in settings.soft_items
            if s_item.cage_obj is not None
        }
        try:
            settings.auto_cage_rebuild_proxy = True
            if prev_region == "FROM_SELECTION" and len(sel_idx_before_obj) >= 12:
                soft_res = build_soft_region_from_vertices(
                    context,
                    settings,
                    sel_idx_before_obj,
                    region_name=str(getattr(settings, "selection_region_name", "Custom") or "Custom"),
                    auto_split_lr=bool(getattr(settings, "selection_split_lr", True)),
                    young_kpa=_clamp_kpa(float(getattr(settings, "auto_cage_young_kpa", 8.0))),
                )
                built_sel_names = {
                    str(c.get("name", ""))
                    for c in (soft_res.get("cages") or [])
                    if isinstance(c, dict)
                }
                _prune_superseded_soft_slots(settings, body_obj, sel_idx_before_obj, built_sel_names)
            else:
                if prev_region == "FROM_SELECTION":
                    settings.auto_cage_region = "BUST_AUTO"
                soft_res = auto_build_soft_cages(context, settings)
            _apply_auto_cage_tissue_preset(settings, soft_res.get("cages"), prev_cages)
            soft_built = len(soft_res.get("cages") or [])
        except (ValueError, RuntimeError) as exc:
            if prev_region == "CUSTOM":
                err_msg = str(exc)
                _store_report_json(
                    settings,
                    {"op": self.bl_idname, "ok": False, "error": err_msg},
                )
                self.report({"ERROR"}, err_msg)
                return {"CANCELLED"}
            soft_fallback_reason = str(exc)
            self.report({"WARNING"}, f"Soft-cage auto-build skipped ({soft_fallback_reason}); using proxy collider only.")
            proxy_obj = create_watertight_proxy(
                context,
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
            proxy_obj["nedo_source_body_name"] = body_obj.name
            proxy_obj["nedo_source_body_nverts"] = int(len(body_obj.data.vertices))
            settings.proxy_collider = proxy_obj
        finally:
            settings.auto_cage_region = prev_region
            settings.auto_cage_rebuild_proxy = prev_rebuild
            if hasattr(settings, "recess_mode"):
                settings.recess_mode = prev_recess_mode

        # 2b. Only the legacy AMD gate may select PER_CAGE automatically.
        if amd_requires_per_cage(context, settings):
            settings.normalization_mode = "PER_CAGE"
            self.report({"INFO"}, "Switched Optimizer Mode to Per-Cage for AMD OpenCL multi-cage compatibility.")

        # 3. Triage registered garments first; skip self-intersecting outfits before clearance/pinning
        cloth_objs: list[bpy.types.Object] = []
        clean_cloth_slots: list[object] = []
        triage_results: list[dict[str, object]] = []
        unsuitable_names: list[str] = []
        per_cloth_errors: dict[str, str] = {}
        for c_item in settings.cloth_items:
            c_obj = c_item.obj
            if c_obj is None or c_obj.type != "MESH":
                continue
            cloth_objs.append(c_obj)
            try:
                triage = inspect_cloth_candidate(context, c_obj, max_pairs=100)
                triage_results.append(triage)
                if triage["suitability"] == "UNSUITABLE":
                    unsuitable_names.append(c_obj.name)
                    continue
                from .express_tools import _ensure_single_user_editable_mesh  # noqa: PLC0415

                _ensure_single_user_editable_mesh(c_obj)
                repair_cloth_non_manifold_edges(c_obj)
                ensure_cloth_armature_binding(context, body_obj, c_obj)
                clean_cloth_slots.append(c_item)
            except Exception as exc:
                per_cloth_errors[c_obj.name] = str(exc)

        if hasattr(settings, "last_cloth_triage_json") and triage_results:
            settings.last_cloth_triage_json = json.dumps(
                triage_results, ensure_ascii=False, separators=(",", ":")
            )

        clean_cloth_objs = [slot.obj for slot in clean_cloth_slots if slot.obj is not None]

        # 4. Clearance FIRST -> exact residual cloth-cage triangle repair -> THEN cage-aware Auto-Pin & prune!
        if clean_cloth_objs and settings.proxy_collider is not None:
            try:
                enforce_cloth_rest_clearance(
                    context,
                    settings,
                    clean_cloth_objs,
                    min_gap_m=float(settings.cloth_clearance_gap_mm) / 1000.0,
                    max_iters=10,
                )
            except Exception as exc:
                per_cloth_errors["__clearance__"] = str(exc)
            try:
                repair_residual_cloth_cage_intersections(context, settings, clean_cloth_objs)
            except Exception as exc:
                per_cloth_errors["__residual_cage_repair__"] = str(exc)

        for c_item in clean_cloth_slots:
            c_obj = c_item.obj
            if c_obj is None:
                continue
            try:
                if not c_item.pin_vgroup and str(c_item.express_garment_type) != "FREE_SCARF":
                    pin_res = auto_pin_garment(
                        context,
                        body_obj,
                        c_obj,
                        garment_type=str(c_item.express_garment_type),
                        expand_rings=int(c_item.express_pin_expand),
                        auto_bind_armature=True,
                        highlight=False,
                    )
                    c_item.pin_vgroup = str(pin_res.get("pin_vgroup", "") or "")
                if c_item.pin_vgroup == "NeDO_AutoPin":
                    prune_stabbing_auto_pins(context, settings, c_obj)
            except Exception as exc:
                per_cloth_errors[c_obj.name] = str(exc)

        # 5. Visually hide helpers with Outliner Eye icon (keeps Depsgraph alive during animation!)
        if settings.proxy_collider is not None:
            hide_helper_keep_depsgraph(context, settings.proxy_collider)
        for s_item in settings.soft_items:
            if s_item.cage_obj is not None:
                hide_helper_keep_depsgraph(context, s_item.cage_obj)

        # 6. Run structured deep pre-flight check (Gate 2 + Gate 4 + Gate 5) right inside Prepare!
        from .exporter import PreflightIssue  # noqa: PLC0415

        issues = run_preflight_structured(context, settings, deep=True)
        if per_cloth_errors:
            for err_k, err_v in per_cloth_errors.items():
                issues.append(
                    PreflightIssue(
                        code="EXPRESS_PREPARE_ERROR",
                        severity="error",
                        message=f"Preparation failed ({err_k}): {err_v}",
                        target="" if err_k.startswith("__") else err_k,
                    )
                )
            if hasattr(settings, "last_preflight_issues_json"):
                settings.last_preflight_issues_json = json.dumps(
                    [it.to_dict() for it in issues], ensure_ascii=False, separators=(",", ":")
                )
        n_err = sum(1 for it in issues if it.severity == "error")
        n_warn = sum(1 for it in issues if it.severity == "warning")
        ok = n_err == 0
        settings.last_preflight_ok = ok
        settings.last_preflight_summary = (
            f"OK ({n_warn} warning(s))" if ok else f"FAILED ({n_err} error(s), {n_warn} warning(s))"
        )
        settings.status_text = f"Pre-flight: {settings.last_preflight_summary}"
        _store_report_json(
            settings,
            {
                "op": self.bl_idname,
                "ok": ok,
                "recess_mode": effective_recess_mode,
                "soft_cages": soft_built,
                "soft_fallback_reason": soft_fallback_reason,
                "clothes": len(cloth_objs),
                "unsuitable_clothes": unsuitable_names,
                **{k:detected.get(k, []) for k in ("classified_garments","follower_candidates","follow_review_candidates","skin_conform_candidates","rigid_accessory_candidates","attachment_review_candidates")},
                "cloth_triage": triage_results,
                "per_cloth_errors": per_cloth_errors,
                "issues": [it.to_dict() for it in issues],
            },
        )
        if unsuitable_names:
            self.report(
                {"WARNING"},
                f"Self-intersecting garment(s) {unsuitable_names}: use 'Soft-Body Only' or 'Split Cloth Parts'.",
            )
        if per_cloth_errors:
            self.report({"WARNING"}, f"Some garments had preparation warnings: {per_cloth_errors}")
        self.report(
            {"INFO" if (ok and not per_cloth_errors) else "WARNING"},
            f"Prepared body '{body_obj.name}' ({soft_built} cage(s), {len(cloth_objs)} garment(s)) — {settings.last_preflight_summary}.",
        )
        _tag_view3d_redraw()
        return {"FINISHED"}


class NEDO_OT_express_soft_only(bpy.types.Operator):
    bl_idname = "nedo.express_soft_only"
    bl_label = "Soft-Body Only"
    bl_description = (
        "Disable cloth simulation (leaving original rigged garments visually intact) "
        "so soft-body physics can run immediately even when a game outfit has self-intersections"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        op_id = getattr(self, "bl_idname", "nedo.express_soft_only")
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="express_soft_only")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Soft-Body Only"):
            return {"CANCELLED"}
        refusal = _cloth_layout_guard(context, settings)
        if refusal:
            settings.status_text = refusal
            _store_report_json(settings, {"op": op_id, "ok": False, "error": refusal,
                                          "recovery_op": "nedo.restore_cloth_sources"})
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        cloth_snaps = _snapshot_collection_items(settings.cloth_items, _CLOTH_ITEM_PROPS)
        stitch_snaps = _snapshot_collection_items(settings.cross_stitch_items, _CROSS_STITCH_ITEM_PROPS)
        prev_cloth_idx = int(getattr(settings, "cloth_active_index", 0))
        prev_stitch_idx = int(getattr(settings, "cross_stitch_active_index", 0))
        removed = len(settings.cloth_items)
        settings.cloth_items.clear()
        settings.cross_stitch_items.clear()
        settings.cloth_active_index = 0
        settings.cross_stitch_active_index = 0
        try:
            issues = run_preflight_structured(context, settings, deep=True)
        except Exception as exc:
            restore_ok = True
            if not _restore_collection_items(settings.cloth_items, cloth_snaps):
                restore_ok = False
            if not _restore_collection_items(settings.cross_stitch_items, stitch_snaps):
                restore_ok = False
            try:
                settings.cloth_active_index = prev_cloth_idx
            except Exception:
                restore_ok = False
            try:
                settings.cross_stitch_active_index = prev_stitch_idx
            except Exception:
                restore_ok = False
            restored_clothes = len(settings.cloth_items)
            err_payload: dict[str, object] = {
                "op": op_id,
                "ok": False,
                "removed_clothes": max(0, removed - restored_clothes),
                "restored_clothes": restored_clothes,
                "error": str(exc),
            }
            if not restore_ok:
                err_payload["restore_warning"] = (
                    "One or more prior cloth or cross-stitch collection attributes failed to restore cleanly."
                )
            _store_report_json(settings, err_payload)
            self.report({"ERROR"}, f"Soft-Body Only pre-flight failed: {exc}")
            return {"CANCELLED"}
        n_err = sum(1 for it in issues if it.severity == "error")
        n_warn = sum(1 for it in issues if it.severity == "warning")
        ok = n_err == 0
        settings.last_preflight_ok = ok
        settings.last_preflight_summary = (
            f"OK ({n_warn} warning(s))" if ok else f"FAILED ({n_err} error(s), {n_warn} warning(s))"
        )
        settings.status_text = f"Pre-flight: {settings.last_preflight_summary}"
        _store_report_json(
            settings,
            {"op": op_id, "ok": ok, "removed_clothes": removed, "issues": [it.to_dict() for it in issues]},
        )
        self.report({"INFO"}, f"Soft-Body Only mode enabled ({removed} cloth slot(s) cleared, meshes kept intact).")
        _tag_view3d_redraw()
        return {"FINISHED"}


class NEDO_OT_split_cloth_islands(bpy.types.Operator):
    bl_idname = "nedo.split_cloth_islands"
    bl_label = "Split Cloth Parts"
    bl_description = (
        "Non-destructively duplicate and separate disconnected garment islands into clean candidate "
        "meshes sorted by area, evaluating which individual parts are self-intersection free"
    )
    bl_options = {"REGISTER", "UNDO"}

    target: bpy.props.StringProperty(
        name="Target Cloth",
        description="Optional exact cloth object name to split; falls back to active or flagged cloth when empty",
        default="",
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="split_cloth_islands")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Split Cloth Islands"):
            return {"CANCELLED"}
        c_obj: bpy.types.Object | None = None
        if self.target:
            c_obj = bpy.data.objects.get(self.target)
            if c_obj is None or c_obj.type != "MESH":
                err_msg = f"Target cloth '{self.target}' not found."
                _store_report_json(
                    settings,
                    {"op": self.bl_idname, "ok": False, "target": self.target, "error": err_msg},
                )
                self.report({"WARNING"}, err_msg)
                return {"CANCELLED"}
        if c_obj is None and 0 <= settings.cloth_active_index < len(settings.cloth_items):
            c_obj = settings.cloth_items[settings.cloth_active_index].obj
        if c_obj is None and getattr(settings, "last_cloth_triage_json", ""):
            try:
                triage = json.loads(settings.last_cloth_triage_json)
                if isinstance(triage, list) and triage:
                    c_obj = bpy.data.objects.get(str(triage[0].get("name", "")))
            except Exception:
                pass
        if c_obj is None or c_obj.type != "MESH":
            err_msg = "Select or detect a cloth garment to split first."
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": False, "error": err_msg},
            )
            self.report({"WARNING"}, err_msg)
            return {"CANCELLED"}
        try:
            res = split_cloth_loose_islands(context, c_obj, max_parts=8, min_faces=24)
        except Exception as exc:
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, f"Split Cloth Parts failed: {exc}")
            return {"CANCELLED"}

        parts = res.get("parts") or []
        clean_parts = [p for p in parts if p.get("suitability") == "RECOMMENDED"]
        if hasattr(settings, "last_cloth_triage_json") and parts:
            settings.last_cloth_triage_json = json.dumps(
                parts, ensure_ascii=False, separators=(",", ":")
            )
        _store_report_json(settings, {"op": self.bl_idname, **res})
        self.report(
            {"INFO"},
            f"Split '{c_obj.name}' into {len(parts)} part(s) ({len(clean_parts)} clean & recommended).",
        )
        _tag_view3d_redraw()
        return {"FINISHED"}


class NEDO_OT_setup_preview_camera(bpy.types.Operator):
    bl_idname = "nedo.setup_preview_camera"
    bl_label = "Frame Preview Camera"
    bl_description = "Position the dedicated NeDO Studio Preview Camera to frame the character cleanly"
    bl_options = {"REGISTER", "UNDO"}

    framing: StringProperty(name="Framing", default="")

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        chosen = (self.framing or str(settings.express_camera_framing) or "FULL").upper()
        if chosen in {"FULL", "UPPER", "CLOSEUP"}:
            settings.express_camera_framing = chosen
        try:
            res = setup_preview_camera(context, settings, framing=chosen)
        except Exception as exc:
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, f"Camera setup failed: {exc}")
            return {"CANCELLED"}
        _store_report_json(settings, {"op": self.bl_idname, **res})
        self.report({"INFO"}, f"Framed preview camera ({res['framing']}).")
        _tag_view3d_redraw()
        return {"FINISHED"}


class NEDO_OT_export_preview_mp4(bpy.types.Operator):
    bl_idname = "nedo.export_preview_mp4"
    bl_label = "Export Preview MP4"
    bl_description = "Render a fast Workbench H.264 preview video (.mp4) with NeDO helper meshes automatically hidden"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(
        name="File Path",
        description="Destination .mp4 preview video path",
        subtype="FILE_PATH",
        default="",
    )
    filter_glob: StringProperty(default="*.mp4", options={"HIDDEN"})
    filename_ext = ".mp4"

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        settings = context.scene.nedo_settings
        if not self.filepath:
            self.filepath = default_export_filepath(context, settings, ".mp4")
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        lp_guard = ensure_live_preview_stopped(context, reason="export_preview_mp4")
        if not _accept_live_preview_guard(self, settings, lp_guard, "Export Preview MP4"):
            return {"CANCELLED"}
        target_path = self.filepath or default_export_filepath(context, settings, ".mp4")
        try:
            res = render_preview_mp4(
                context,
                settings,
                target_path,
                framing=str(settings.express_camera_framing),
                frame_start=int(settings.frame_start),
                frame_end=int(settings.frame_end),
            )
        except Exception as exc:
            settings.status_text = f"MP4 export failed: {exc}"[:220]
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, f"MP4 export failed: {exc}")
            return {"CANCELLED"}

        out_name = Path(str(res["filepath"])).name
        settings.status_text = f"Exported MP4: {out_name}"
        _store_report_json(settings, {"op": self.bl_idname, **res})
        self.report(
            {"INFO"},
            f"Exported Preview MP4 ({int(res['size_bytes']):,} B): {res['filepath']}",
        )
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# M2 Live Viewport Preview operators (`tinyNeDO v2` on `wgpu`)
# ---------------------------------------------------------------------------


_LIVE_MODAL_STATE: dict[str, object] = {
    "active": False,
    "generation": 0,
    "timer": None,
    "app_timer": None,
    "wm": None,
}


def _cleanup_live_modal_timer(wm: bpy.types.WindowManager | None = None) -> None:
    app_timer = _LIVE_MODAL_STATE.get("app_timer")
    if app_timer is not None:
        try:
            if bpy.app.timers.is_registered(app_timer):
                bpy.app.timers.unregister(app_timer)
        except Exception:
            pass
    timer = _LIVE_MODAL_STATE.get("timer")
    target_wm = wm if wm is not None else _LIVE_MODAL_STATE.get("wm")
    if timer is not None and target_wm is not None:
        try:
            target_wm.event_timer_remove(timer)
        except Exception:
            pass
    _LIVE_MODAL_STATE["active"] = False
    _LIVE_MODAL_STATE["generation"] = 0
    _LIVE_MODAL_STATE["timer"] = None
    _LIVE_MODAL_STATE["app_timer"] = None
    _LIVE_MODAL_STATE["wm"] = None


def _make_live_preview_app_timer(expected_gen: int):
    """Create a generation-bound main-thread 60 Hz bpy.app.timers ticker (immune to foreign WM timers)."""

    def _live_preview_app_tick() -> float | None:
        session = get_live_preview_session()
        if not is_live_preview_active() or int(session.session_generation) != expected_gen:
            if int(_LIVE_MODAL_STATE.get("generation", 0) or 0) == expected_gen:
                _LIVE_MODAL_STATE["active"] = False
                _LIVE_MODAL_STATE["generation"] = 0
                _LIVE_MODAL_STATE["app_timer"] = None
            return None
        ctx = getattr(bpy, "context", None)
        if ctx is None:
            return 1.0 / 60.0
        session.tick(ctx)
        if not is_live_preview_active() or int(session.session_generation) != expected_gen:
            settings = getattr(getattr(ctx, "scene", None), "nedo_settings", None)
            if settings is not None and (session.last_error or session._last_cleanup_errors):
                _store_report_json(
                    settings,
                    {
                        "op": "nedo.live_preview_modal",
                        "ok": False,
                        "reason": session.stop_reason,
                        "error": session.last_error,
                        "cleanup_errors": list(session._last_cleanup_errors),
                    },
                )
            if int(_LIVE_MODAL_STATE.get("generation", 0) or 0) == expected_gen:
                _LIVE_MODAL_STATE["active"] = False
                _LIVE_MODAL_STATE["generation"] = 0
                _LIVE_MODAL_STATE["app_timer"] = None
            return None
        # Poll at 120 Hz while a worker frame is in flight so fast GPU results present within ~8 ms,
        # and settle to 60 Hz when idle to avoid unnecessary main-thread wakeups.
        in_flight = int(session.frames_received) < int(session.frames_sent)
        return (1.0 / 120.0) if in_flight else (1.0 / 60.0)

    return _live_preview_app_tick


class NEDO_OT_check_live_preview_env(bpy.types.Operator):
    bl_idname = "nedo.check_live_preview_env"
    bl_label = "Check Live Preview GPU"
    bl_description = "Verify external Python + wgpu GPU adapter and WGSL shader compilation for Live Preview"
    bl_options = {"REGISTER"}

    worker_python: StringProperty(
        name="Worker Python",
        description="Optional explicit Python executable override",
        default="",
        options={"HIDDEN", "SKIP_SAVE"},
    )
    backend: StringProperty(
        name="Backend",
        description="Optional graphics backend override (auto/d3d12/vulkan/metal/mock)",
        default="",
        options={"HIDDEN", "SKIP_SAVE"},
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        if not bpy.app.background:
            res = start_live_preview_env_check_async(
                context,
                worker_python=(self.worker_python or None),
                backend=(self.backend or None),
                op_name=self.bl_idname,
            )
            if res.get("already_running"):
                self.report({"INFO"}, "Live Preview GPU check is already running.")
                return {"CANCELLED"}
            if not res.get("ok", False):
                self.report({"WARNING"}, str(res.get("message") or "Live Preview unavailable"))
                return {"FINISHED"}
            self.report({"INFO"}, "Checking Live Preview GPU in background...")
            return {"FINISHED"}
        settings = context.scene.nedo_settings
        try:
            res = check_live_preview_environment(
                context,
                worker_python=(self.worker_python or None),
                backend=(self.backend or None),
            )
        except Exception as exc:
            err_msg = str(exc)
            res = {"ok": False, "error": err_msg, "reason": err_msg, "message": f"Live Preview check failed: {err_msg}"}
        ok = bool(res.get("ok", False))
        msg = str(res.get("message", "") or "")
        settings.live_preview_env_ready = ok
        settings.live_preview_env_status = msg[:220]
        _store_report_json(settings, {"op": self.bl_idname, **res})
        self.report({"INFO"} if ok else {"WARNING"}, msg or ("Live Preview Ready" if ok else "Live Preview unavailable"))
        _tag_view3d_redraw()
        return {"FINISHED"}


class NEDO_OT_live_preview_modal(bpy.types.Operator):
    bl_idname = "nedo.live_preview_modal"
    bl_label = "NeDO Live Preview Modal Loop"
    bl_description = "Main-thread 60 Hz non-blocking viewport refresh loop for NeDO Live Preview"
    bl_options = {"INTERNAL"}

    _timer: bpy.types.Timer | None = None
    _app_timer: object | None = None
    _generation: int = 0
    _wm: bpy.types.WindowManager | None = None

    def _remove_timer(self, context: bpy.types.Context | None = None) -> None:
        if self._app_timer is not None:
            try:
                if bpy.app.timers.is_registered(self._app_timer):
                    bpy.app.timers.unregister(self._app_timer)
            except Exception:
                pass
        wm = getattr(context, "window_manager", None) if context is not None else self._wm
        if self._timer is not None and wm is not None:
            try:
                wm.event_timer_remove(self._timer)
            except Exception:
                pass
        if _LIVE_MODAL_STATE.get("generation") == self._generation or (
            self._app_timer is not None and _LIVE_MODAL_STATE.get("app_timer") is self._app_timer
        ):
            _LIVE_MODAL_STATE["active"] = False
            _LIVE_MODAL_STATE["generation"] = 0
            _LIVE_MODAL_STATE["timer"] = None
            _LIVE_MODAL_STATE["app_timer"] = None
            _LIVE_MODAL_STATE["wm"] = None
        self._timer = None
        self._app_timer = None
        self._wm = None

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if not is_live_preview_active():
            return {"CANCELLED"}
        wm = context.window_manager
        if wm is None or context.window is None:
            return {"CANCELLED"}
        session = get_live_preview_session()
        cur_gen = int(session.session_generation)
        if bool(_LIVE_MODAL_STATE.get("active", False)) and int(_LIVE_MODAL_STATE.get("generation", 0) or 0) == cur_gen:
            return {"CANCELLED"}
        if _LIVE_MODAL_STATE.get("timer") is not None or _LIVE_MODAL_STATE.get("app_timer") is not None:
            _cleanup_live_modal_timer()

        # M05: Verify wm.modal_handler_add(self) returns True BEFORE registering timers or publishing active state!
        try:
            added = bool(wm.modal_handler_add(self))
        except Exception:
            _cleanup_live_modal_timer(wm)
            raise
        if not added:
            _cleanup_live_modal_timer(wm)
            return {"CANCELLED"}

        # Blender's bpy.types.Event does not expose .timer; drive 60 Hz ticks via a generation-bound bpy.app.timers
        # callback so foreign WM TIMER events can NEVER drive the live preview session.
        app_timer = _make_live_preview_app_timer(cur_gen)
        try:
            bpy.app.timers.register(app_timer, first_interval=1.0 / 60.0, persistent=False)
        except Exception:
            _cleanup_live_modal_timer(wm)
            raise

        self._timer = None
        self._app_timer = app_timer
        self._generation = cur_gen
        self._wm = wm
        _LIVE_MODAL_STATE["active"] = True
        _LIVE_MODAL_STATE["generation"] = cur_gen
        _LIVE_MODAL_STATE["timer"] = None
        _LIVE_MODAL_STATE["app_timer"] = app_timer
        _LIVE_MODAL_STATE["wm"] = wm
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        session = get_live_preview_session()
        if not is_live_preview_active() or int(session.session_generation) != self._generation:
            self._remove_timer(context)
            return {"FINISHED"}

        if event.type == "ESC" and event.value == "PRESS":
            self._remove_timer(context)
            stop_res = stop_live_preview_session(reason="esc")
            settings = getattr(getattr(context, "scene", None), "nedo_settings", None)
            if settings is not None:
                _store_report_json(settings, {"op": self.bl_idname, "trigger": "esc", **stop_res})
            if stop_res.get("ok", False):
                self.report({"INFO"}, "Stopped NeDO Live Preview (Esc).")
            else:
                self.report(
                    {"ERROR"},
                    f"Live Preview Esc stop had cleanup errors: {stop_res.get('cleanup_errors') or stop_res.get('error')}",
                )
            return {"FINISHED"}

        if event.type == "TIMER":
            ev_timer = getattr(event, "timer", None)
            if self._timer is None or ev_timer is None or ev_timer != self._timer:
                return {"PASS_THROUGH"}
            session.tick(context)
            if not is_live_preview_active() or int(session.session_generation) != self._generation:
                self._remove_timer(context)
                settings = getattr(getattr(context, "scene", None), "nedo_settings", None)
                if settings is not None and (session.last_error or session._last_cleanup_errors):
                    _store_report_json(
                        settings,
                        {
                            "op": self.bl_idname,
                            "ok": False,
                            "reason": session.stop_reason,
                            "error": session.last_error,
                            "cleanup_errors": list(session._last_cleanup_errors),
                        },
                    )
                if session.last_error:
                    self.report({"WARNING"}, f"Live Preview stopped: {session.last_error}")
                return {"FINISHED"}
            return {"PASS_THROUGH"}

        return {"PASS_THROUGH"}

    def cancel(self, context: bpy.types.Context) -> None:
        self._remove_timer(context)
        session = get_live_preview_session()
        if is_live_preview_active() and int(session.session_generation) == self._generation:
            stop_live_preview_session(reason="modal_cancelled")


class NEDO_OT_start_live_preview(bpy.types.Operator):
    bl_idname = "nedo.start_live_preview"
    bl_label = "Start Live Preview"
    bl_description = (
        "Start real-time interactive soft-body viewport preview (non-destructive temporary preview mesh, "
        "live kPa/damping/tissue updates, Esc or Stop to restore original mesh)"
    )
    bl_options = {"REGISTER"}

    worker_python: StringProperty(
        name="Worker Python",
        description="Optional explicit external Python executable",
        default="",
        options={"HIDDEN", "SKIP_SAVE"},
    )
    backend: StringProperty(
        name="Backend",
        description="Optional graphics backend override (auto/d3d12/vulkan/metal/mock)",
        default="",
        options={"HIDDEN", "SKIP_SAVE"},
    )
    start_modal: BoolProperty(
        name="Start Modal Timer",
        description="Launch main-thread 60 Hz modal timer when running in interactive Blender",
        default=True,
        options={"HIDDEN", "SKIP_SAVE"},
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        if settings.is_running:
            err_msg = "Cannot start Live Preview while an offline NeDO Bake job is running."
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": err_msg})
            self.report({"ERROR"}, err_msg)
            return {"CANCELLED"}
        if is_live_preview_active():
            _store_report_json(settings, {"op": self.bl_idname, "ok": True, "already_active": True})
            self.report({"INFO"}, "NeDO Live Preview is already active.")
            return {"FINISHED"}

        use_async = (
            self.start_modal
            and not bpy.app.background
            and context.window_manager is not None
            and context.window is not None
        )
        if use_async:
            op_id = self.bl_idname

            def _on_async_start_done(ok: bool, res: dict, ctx_now, st_now) -> None:
                if not ok:
                    err_msg = str(res.get("error") or "Live Preview failed to start.")
                    if st_now is not None:
                        st_now.live_preview_env_ready = False
                        low = err_msg.lower()
                        if "wgpu" in low and ("missing" in low or "no module" in low or "no python with" in low):
                            st_now.live_preview_env_status = (
                                "Live Preview unavailable: missing `wgpu` — set Live Preview Python in GPU Setup"
                            )[:220]
                        else:
                            st_now.live_preview_env_status = f"Live Preview unavailable: {err_msg}"[:220]
                        _store_report_json(st_now, {"op": op_id, "ok": False, "error": err_msg})
                    _tag_view3d_redraw()
                    return
                try:
                    modal_ret = bpy.ops.nedo.live_preview_modal("INVOKE_DEFAULT")
                except Exception as exc:
                    stop_res = stop_live_preview_session(reason="modal_start_failed")
                    if st_now is not None:
                        _store_report_json(
                            st_now,
                            {
                                "op": op_id,
                                "ok": False,
                                "error": f"Failed to launch Live Preview modal timer: {exc}",
                                "cleanup_errors": list(stop_res.get("cleanup_errors", [])),
                            },
                        )
                    _tag_view3d_redraw()
                    return
                if "RUNNING_MODAL" not in modal_ret:
                    stop_res = stop_live_preview_session(reason="modal_start_failed")
                    if st_now is not None:
                        _store_report_json(
                            st_now,
                            {
                                "op": op_id,
                                "ok": False,
                                "error": f"Live Preview modal loop rejected startup ({sorted(modal_ret)}).",
                                "cleanup_errors": list(stop_res.get("cleanup_errors", [])),
                            },
                        )
                    _tag_view3d_redraw()
                    return
                if st_now is not None:
                    st_now.live_preview_env_ready = True
                    adapter = str(res.get("adapter", "") or "")
                    backend_u = str(res.get("backend", "") or "").upper()
                    st_now.live_preview_env_status = f"Live Preview Ready: {adapter or 'GPU'} ({backend_u})"[:220]
                    _store_report_json(st_now, {"op": op_id, **res})
                _tag_view3d_redraw()

            try:
                prep_res = start_live_preview_session_async(
                    context,
                    worker_python=(self.worker_python or None),
                    backend=(self.backend or None),
                    on_complete=_on_async_start_done,
                )
            except Exception as exc:
                err_msg = str(exc)
                settings.live_preview_env_ready = False
                settings.live_preview_env_status = f"Live Preview unavailable: {err_msg}"[:220]
                _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": err_msg})
                self.report({"ERROR"}, f"Live Preview failed to start: {err_msg}")
                _tag_view3d_redraw()
                return {"CANCELLED"}
            _store_report_json(settings, {"op": self.bl_idname, **prep_res})
            self.report({"INFO"}, "Preparing Live Preview in background...")
            _tag_view3d_redraw()
            return {"FINISHED"}

        try:
            res = start_live_preview_session(
                context,
                worker_python=(self.worker_python or None),
                backend=(self.backend or None),
            )
        except Exception as exc:
            err_msg = str(exc)
            settings.live_preview_env_ready = False
            low = err_msg.lower()
            if "wgpu" in low and ("missing" in low or "no module" in low or "no python with" in low):
                settings.live_preview_env_status = (
                    "Live Preview unavailable: missing `wgpu` — set Live Preview Python in GPU Setup"
                )[:220]
            else:
                settings.live_preview_env_status = f"Live Preview unavailable: {err_msg}"[:220]
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": err_msg})
            self.report({"ERROR"}, f"Live Preview failed to start: {err_msg}")
            _tag_view3d_redraw()
            return {"CANCELLED"}

        if (
            self.start_modal
            and not bpy.app.background
            and context.window_manager is not None
            and context.window is not None
        ):
            try:
                modal_ret = bpy.ops.nedo.live_preview_modal("INVOKE_DEFAULT")
            except Exception as exc:
                stop_res = stop_live_preview_session(reason="modal_start_failed")
                err_msg = f"Failed to launch Live Preview modal timer: {exc}"
                _store_report_json(
                    settings,
                    {
                        "op": self.bl_idname,
                        "ok": False,
                        "error": err_msg,
                        "cleanup_errors": list(stop_res.get("cleanup_errors", [])),
                    },
                )
                self.report({"ERROR"}, err_msg)
                _tag_view3d_redraw()
                return {"CANCELLED"}
            if "RUNNING_MODAL" not in modal_ret:
                stop_res = stop_live_preview_session(reason="modal_start_failed")
                err_msg = f"Live Preview modal loop rejected startup ({sorted(modal_ret)})."
                _store_report_json(
                    settings,
                    {
                        "op": self.bl_idname,
                        "ok": False,
                        "error": err_msg,
                        "cleanup_errors": list(stop_res.get("cleanup_errors", [])),
                    },
                )
                self.report({"ERROR"}, err_msg)
                _tag_view3d_redraw()
                return {"CANCELLED"}

        settings.live_preview_env_ready = True
        adapter = str(res.get("adapter", "") or "")
        backend_u = str(res.get("backend", "") or "").upper()
        settings.live_preview_env_status = f"Live Preview Ready: {adapter or 'GPU'} ({backend_u})"[:220]
        _store_report_json(settings, {"op": self.bl_idname, **res})
        self.report(
            {"INFO"},
            f"Live Preview started ({backend_u}: {adapter or 'ready'}, {res['num_tets']} tets, {len(res['cages'])} cage(s)).",
        )
        _tag_view3d_redraw()
        return {"FINISHED"}


class NEDO_OT_stop_live_preview(bpy.types.Operator):
    bl_idname = "nedo.stop_live_preview"
    bl_label = "Stop Live Preview"
    bl_description = "Stop Live Viewport Preview and restore original character visibility & zero-pollution state"
    bl_options = {"REGISTER"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        try:
            _cleanup_live_modal_timer(context.window_manager)
            res = stop_live_preview_session(reason="stop_button")
        except Exception as exc:
            err_msg = str(exc)
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": err_msg})
            self.report({"ERROR"}, f"Stop Live Preview failed: {err_msg}")
            _tag_view3d_redraw()
            return {"CANCELLED"}
        _store_report_json(settings, {"op": self.bl_idname, **res})
        ok = bool(res.get("ok", False))
        if ok:
            self.report({"INFO"}, "Stopped NeDO Live Preview and restored original character mesh.")
        else:
            self.report({"WARNING"}, f"Live Preview stop reported cleanup issues: {res.get('cleanup_errors')}")
        _tag_view3d_redraw()
        return {"FINISHED"} if ok else {"CANCELLED"}


class NEDO_OT_reset_live_preview(bpy.types.Operator):
    bl_idname = "nedo.reset_live_preview"
    bl_label = "Reset Live Preview"
    bl_description = "Reset soft-body live preview velocities & deformation cleanly to the current character pose"
    bl_options = {"REGISTER"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        if not is_live_preview_active():
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": "Live Preview is not running."})
            self.report({"WARNING"}, "Live Preview is not running.")
            return {"CANCELLED"}
        try:
            ok = reset_live_preview_session(context, wait_ack=False)
        except Exception as exc:
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, f"Reset Live Preview failed: {exc}")
            _tag_view3d_redraw()
            return {"CANCELLED"}
        payload: dict[str, object] = {"op": self.bl_idname, "ok": bool(ok)}
        if not ok:
            payload["error"] = get_live_preview_session().last_error or "Reset failed."
        _store_report_json(settings, payload)
        self.report({"INFO"} if ok else {"WARNING"}, "Reset NeDO Live Preview state." if ok else "Reset failed.")
        _tag_view3d_redraw()
        return {"FINISHED"} if ok else {"CANCELLED"}


from .bake_preset_ops import NEDO_OT_apply_bake_preset, NEDO_OT_measure_closeup


_CLASSES = (
    NEDO_OT_apply_bake_preset,
    NEDO_OT_measure_closeup,
    NEDO_OT_cloth_add,
    NEDO_OT_cloth_remove,
    NEDO_OT_soft_add,
    NEDO_OT_soft_remove,
    NEDO_OT_cross_stitch_add,
    NEDO_OT_cross_stitch_remove,
    NEDO_OT_sync_scene_frames,
    NEDO_OT_check_local_env,
    NEDO_OT_toggle_helpers,
    NEDO_OT_check_gpudock,
    NEDO_OT_release_gpudock,
    NEDO_OT_clear_reuse_runtime,
    NEDO_OT_build_cloth_sim_proxy, NEDO_OT_bind_cloth_followers, NEDO_OT_restore_cloth_sources,
    NEDO_OT_skin_conform_add, NEDO_OT_skin_conform_remove,
    NEDO_OT_rigid_accessory_add, NEDO_OT_rigid_accessory_remove,
    NEDO_OT_soft_tie_anchor_add, NEDO_OT_soft_tie_anchor_remove,
    NEDO_OT_prefill_detected_followers,
    NEDO_OT_smart_detect_scene,
    NEDO_OT_set_selection_brush,
    NEDO_OT_mirror_body_selection,
    NEDO_OT_load_soft_selection,
    NEDO_OT_clear_body_selection,
    NEDO_OT_toggle_body_edit_mode,
    NEDO_OT_cancel_body_edit,
    NEDO_OT_set_collider_from_selection,
    NEDO_OT_build_soft_from_selection,
    NEDO_OT_generate_proxy,
    NEDO_OT_auto_build_soft_cages,
    NEDO_OT_sync_rigid_cores,
    NEDO_OT_clear_cloth_penetration,
    NEDO_OT_repair_cloth_manifold,
    NEDO_OT_preflight_check,
    NEDO_OT_submit_solve,
    NEDO_OT_cancel_job,
    NEDO_OT_import_result,
    NEDO_OT_clear_caches,
    NEDO_OT_export_alembic,
    NEDO_OT_export_usd,
    NEDO_OT_fix_preflight_issue,
    NEDO_OT_auto_pin_cloth,
    NEDO_OT_clear_pin_preview,
    NEDO_OT_apply_test_motion,
    NEDO_OT_clear_test_motion,
    NEDO_OT_express_prepare,
    NEDO_OT_express_soft_only,
    NEDO_OT_split_cloth_islands,
    NEDO_OT_setup_preview_camera,
    NEDO_OT_export_preview_mp4,
    NEDO_OT_check_live_preview_env,
    NEDO_OT_live_preview_modal,
    NEDO_OT_start_live_preview,
    NEDO_OT_stop_live_preview,
    NEDO_OT_reset_live_preview,
)


def register() -> None:
    for cls in _CLASSES:
        if not getattr(cls, "is_registered", False):
            bpy.utils.register_class(cls)
    if _on_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load_post)
    register_live_preview_persistent_handlers()


def unregister() -> None:
    cancel_live_preview_env_check()
    clear_live_preview_probe_caches()
    _cleanup_live_modal_timer()
    stop_live_preview_session(reason="unregister")
    unregister_live_preview_persistent_handlers()
    while _on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load_post)
    invalidate_opencl_probe()
    if bpy.app.timers.is_registered(_poll_amd_opencl_probe):
        bpy.app.timers.unregister(_poll_amd_opencl_probe)
    stop_active_watcher(terminate_bridge=True, sync_wait=True)
    for cls in reversed(_CLASSES):
        if getattr(cls, "is_registered", False) or hasattr(cls, "bl_rna"):
            try:
                bpy.utils.unregister_class(cls)
            except RuntimeError:
                pass
