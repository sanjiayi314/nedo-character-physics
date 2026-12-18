# SPDX-License-Identifier: Apache-2.0
"""Blender 4.2+ / 5.x operators, Local/GPUDock solver lifecycles, and thread-safe job monitor."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty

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
    setup_preview_camera,
    show_helper_wireframe,
    split_cloth_loose_islands,
)
from .gpudock_client import (
    check_gpudock_status,
    probe_local_env,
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
from .properties import (
    _clamp_kpa,
    amd_opencl_experimental_normalization_enabled,
    get_addon_preferences,
    resolve_sync_dir,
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


def _write_cancel_flag(inbox_job_dir: Path | None) -> bool:
    """Atomically write `<inbox_job_dir>/cancel.flag` so bridge/watcher tears down cleanly."""
    if inbox_job_dir is None:
        return False
    inbox_dir = Path(inbox_job_dir)
    if not inbox_dir.is_dir():
        return False

    cancel_flag = inbox_dir / "cancel.flag"
    payload = f"cancelled {time.time():.3f}\n"
    tmp_path = inbox_dir / f".cancel.flag.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, cancel_flag)
        return True
    except OSError:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        try:
            with open(cancel_flag, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            return True
        except OSError:
            return False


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
                                "message": message or "NeDO worker reported failure.",
                            }
                        )
                        return
                    if state == "cancelled":
                        event_queue.put(
                            {
                                "kind": "cancelled",
                                "job_id": job_id,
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
            settings.status_text = f"Failed: {msg.get('message', 'unknown error')}"
            if opencl_job is not None:
                _store_report_json(settings, {
                    "op": "nedo.submit_solve", "ok": False, "job_id": opencl_job.job_id,
                    "requested_backend": AMD_OPENCL_BACKEND,
                    "error": str(msg.get("message", "unknown error")), "bound_caches": 0,
                })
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
            settings.status_text = f"Cancelled: {msg.get('message', '')}".strip(": ")
            if opencl_job is not None:
                _store_report_json(settings, {
                    "op": "nedo.submit_solve", "ok": False, "job_id": opencl_job.job_id,
                    "requested_backend": AMD_OPENCL_BACKEND, "cancelled": True, "bound_caches": 0,
                })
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


class NEDO_OT_cloth_add(bpy.types.Operator):
    bl_idname = "nedo.cloth_add"
    bl_label = "Add Cloth Item"
    bl_description = "Add a cloth garment slot to the NeDO simulation"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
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


class NEDO_OT_cloth_remove(bpy.types.Operator):
    bl_idname = "nedo.cloth_remove"
    bl_label = "Remove Cloth Item"
    bl_description = "Remove the selected cloth garment slot"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        idx = settings.cloth_active_index
        removed = False
        if 0 <= idx < len(settings.cloth_items):
            settings.cloth_items.remove(idx)
            settings.cloth_active_index = max(0, min(idx, len(settings.cloth_items) - 1))
            stitches = settings.cross_stitch_items
            active_stitch = settings.cross_stitch_active_index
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
            try:
                with _WATCHER.lock:
                    proc = _WATCHER.bridge_proc
                if settings.is_running or (proc is not None and proc.poll() is None):
                    raise ValueError("Finish or cancel the current NeDO job before checking AMD OpenCL Preview.")
                status = begin_opencl_probe(prefs)
            except (OSError, RuntimeError, ValueError) as exc:
                self.report({"WARNING"}, str(exc))
                return {"CANCELLED"}
            if not bpy.app.timers.is_registered(_poll_amd_opencl_probe):
                bpy.app.timers.register(_poll_amd_opencl_probe, first_interval=0.1)
            self.report({"INFO"}, status.message)
            return {"FINISHED"}

        ok, msg, info = probe_local_env(context)
        if hasattr(settings, "local_env_ready"):
            settings.local_env_ready = bool(ok)
        if hasattr(settings, "local_status_text"):
            settings.local_status_text = msg[:220]
        _store_report_json(
            settings,
            {"op": self.bl_idname, "ok": bool(ok), "message": msg, "info": info},
        )
        if ok:
            self.report({"INFO"}, f"Local Solve: {msg}")
            return {"FINISHED"}
        self.report({"WARNING"}, f"Local Solve: {msg}")
        return {"CANCELLED"}


class NEDO_OT_toggle_helpers(bpy.types.Operator):
    bl_idname = "nedo.toggle_helpers"
    bl_label = "Show/Hide Cages & Proxy"
    bl_description = "Toggle viewport visibility for the NeDO proxy collider and all soft-body cages"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        helpers: list[bpy.types.Object] = []
        proxy = getattr(settings, "proxy_collider", None)
        if proxy is not None and proxy.name in bpy.data.objects:
            helpers.append(proxy)
        for s_item in settings.soft_items:
            cage = getattr(s_item, "cage_obj", None)
            if cage is not None and cage.name in bpy.data.objects and cage not in helpers:
                helpers.append(cage)

        if not helpers:
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": False, "error": "No helper meshes to toggle."},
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

        any_visible = any(_is_helper_visible(obj) for obj in helpers)
        if any_visible:
            for obj in helpers:
                hide_helper_keep_depsgraph(context, obj)
            self.report({"INFO"}, f"Hidden {len(helpers)} NeDO helper mesh(es) (Depsgraph active).")
        else:
            for obj in helpers:
                show_helper_wireframe(context, obj)
            self.report({"INFO"}, f"Shown {len(helpers)} NeDO helper mesh(es) (wireframe).")

        _store_report_json(
            settings,
            {
                "op": self.bl_idname,
                "ok": True,
                "hidden": bool(any_visible),
                "count": len(helpers),
                "helpers": [o.name for o in helpers],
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
            settings.gpudock_status_text = msg
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": True, "message": msg, "info": info},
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


# ---------------------------------------------------------------------------
# Geometry preparation operators (M3 one-click tools)
# ---------------------------------------------------------------------------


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
        info = inspect_scene(context)
        body_cands = info.get("candidate_bodies") or []
        if settings.body_object is None and body_cands:
            best_name = str(body_cands[0]["name"])
            best_obj = bpy.data.objects.get(best_name)
            if best_obj is not None:
                settings.body_object = best_obj
                info = inspect_scene(context)
        triage_list: list[dict[str, object]] = []
        skipped_dirty = 0
        if self.assign_clothes:
            existing_ptrs = {
                it.obj.as_pointer() for it in settings.cloth_items if it.obj is not None
            }
            added_any = False
            for c_meta in info.get("candidate_clothes") or []:
                c_obj = bpy.data.objects.get(str(c_meta["name"]))
                if c_obj is None or c_obj == settings.body_object:
                    continue
                try:
                    triage = inspect_cloth_candidate(context, c_obj, max_pairs=100)
                except Exception as exc:
                    triage = {
                        "name": c_obj.name,
                        "tris": 0,
                        "loose_islands": 0,
                        "non_manifold_edges": 0,
                        "self_intersections": 0,
                        "self_intersections_capped": False,
                        "suitability": "UNSUITABLE",
                        "error": str(exc),
                    }
                triage_list.append(triage)
                if triage["suitability"] == "UNSUITABLE":
                    skipped_dirty += 1
                    continue
                ptr = c_obj.as_pointer()
                if ptr in existing_ptrs:
                    continue
                existing_ptrs.add(ptr)
                slot = settings.cloth_items.add()
                slot.obj = c_obj
                if "Pin" in c_obj.vertex_groups:
                    slot.pin_vgroup = "Pin"
                added_any = True
            if hasattr(settings, "last_cloth_triage_json"):
                settings.last_cloth_triage_json = json.dumps(
                    triage_list, ensure_ascii=False, separators=(",", ":")
                )
            if added_any:
                info = inspect_scene(context)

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
                f"Smart Detect: body={body_name}, skipped {skipped_dirty} self-intersecting/heavy garment(s) (see suitability card).",
            )
        else:
            self.report({"INFO"}, f"Smart Detect: body={body_name}, soft_regions={detected}")
        return {"FINISHED"}


class NEDO_OT_toggle_body_edit_mode(bpy.types.Operator):
    bl_idname = "nedo.toggle_body_edit_mode"
    bl_label = "Edit Body Selection"
    bl_description = "Switch Body Object between Object Mode and Edit Mode for direct manual range selection"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        body_obj = settings.body_object
        if body_obj is None or body_obj.type != "MESH":
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": False, "error": "Assign a Body Object first."},
            )
            self.report({"ERROR"}, "Assign a Body Object first.")
            return {"CANCELLED"}
        try:
            body_obj.hide_viewport = False
            try:
                body_obj.hide_set(False)
            except RuntimeError:
                pass
            if context.view_layer.objects.active != body_obj:
                if context.mode != "OBJECT":
                    bpy.ops.object.mode_set(mode="OBJECT")
                for o in context.selected_objects:
                    o.select_set(False)
                body_obj.select_set(True)
                context.view_layer.objects.active = body_obj
            if body_obj.mode == "EDIT":
                bpy.ops.object.mode_set(mode="OBJECT")
            else:
                bpy.ops.object.mode_set(mode="EDIT")
            _store_report_json(
                settings,
                {
                    "op": self.bl_idname,
                    "ok": True,
                    "body": body_obj.name,
                    "mode": str(body_obj.mode),
                },
            )
            return {"FINISHED"}
        except Exception as exc:
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, f"Could not toggle Edit Mode: {exc}")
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
                settings.proxy_collider = proxy_obj
                proxy_name = proxy_obj.name
            except Exception as exc:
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

        auto_kpa = _clamp_kpa(float(getattr(settings, "auto_cage_young_kpa", 13.5)))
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
            settings.status_text = f"Selection cage failed: {exc}"
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, f"Build Soft Cage from Selection failed: {exc}")
            return {"CANCELLED"}

        cages = summary.get("cages", [])
        built_names = {str(c.get("name", "")) for c in cages if isinstance(c, dict)}
        for s_item in settings.soft_items:
            if s_item.cage_obj is not None and s_item.cage_obj.name in built_names:
                s_item.young_modulus_kpa = auto_kpa
                s_item.young_modulus = auto_kpa * 1000.0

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

        try:
            summary = auto_build_soft_cages(context, settings)
        except Exception as exc:
            settings.status_text = f"Auto-build failed: {exc}"
            _store_report_json(settings, {"op": self.bl_idname, "ok": False, "error": str(exc)})
            self.report({"ERROR"}, f"Auto-Build Soft Cages failed: {exc}")
            return {"CANCELLED"}

        cages = summary.get("cages", [])
        auto_kpa = getattr(settings, "auto_cage_young_kpa", None)
        if auto_kpa is not None:
            kpa_val = _clamp_kpa(float(auto_kpa))
            pa_val = kpa_val * 1000.0
            built_names = {
                str(c.get("name", "")) for c in cages if isinstance(c, dict) and c.get("name")
            }
            for s_item in settings.soft_items:
                if s_item.cage_obj is not None and s_item.cage_obj.name in built_names:
                    if hasattr(s_item, "young_modulus_kpa"):
                        s_item.young_modulus_kpa = kpa_val
                    s_item.young_modulus = pa_val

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
        issues = run_preflight_structured(context, settings, deep=bool(settings.deep_preflight))
        errors = [it.message for it in issues if it.severity == "error"]
        warnings = [it.message for it in issues if it.severity == "warning"]
        ok = len(errors) == 0
        settings.last_preflight_ok = ok
        _store_report_json(
            settings,
            {
                "op": self.bl_idname,
                "ok": bool(ok),
                "deep": bool(settings.deep_preflight),
                "errors": list(errors),
                "warnings": list(warnings),
                "issues": [it.to_dict() for it in issues],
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
            context, settings, deep=bool(getattr(settings, "deep_preflight", False))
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
        settings.status_text = "Cancelled"
        if opencl_job is not None:
            settings.status_text = "Cancelled: AMD OpenCL watcher stopped; no result attached"
            _store_report_json(settings, {
                "op": self.bl_idname, "ok": True, "job_id": opencl_job.job_id,
                "requested_backend": AMD_OPENCL_BACKEND, "cancel_requested": True, "bound_caches": 0,
            })
            self.report({"INFO"}, "AMD OpenCL cancellation requested; cache binding stopped.")
            return {"FINISHED"}
        _store_report_json(settings, {"op": self.bl_idname, "ok": True, "job_id": job_id})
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

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.nedo_settings
        explicit = (self.job_dir or "").strip()
        native_selected = (settings.execution_mode == "LOCAL_SOLVE" and
                           selected_local_device(get_addon_preferences(context)) == AMD_OPENCL_DEVICE)
        has_native_claim = amd_rebind.scene_claim(context.scene, getattr(settings, "active_job_id", "")) is not None
        if native_selected or has_native_claim:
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
            settings.progress = 1.0
            settings.status_text = (f"Rebound {len(restored)} verified AMD cache(s)" if restored
                                    else "Verified AMD caches are already bound.")
            _store_report_json(settings, {"op": self.bl_idname, "ok": True, "job_id": proof.job_id,
                                          "backend": proof.backend, "manual_amd_rebind": True,
                                          "normalization_mode": proof.mode, "newly_bound_caches": len(restored),
                                          "verified_cache_count": len(proof.rows), "attached": list(restored),
                                          "worker_started": False})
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
                "ok": True,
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
        removed = clear_nedo_caches(context, settings)
        settings.status_text = f"Cleared {len(removed)} cache(s)"
        _store_report_json(settings, {"op": self.bl_idname, "ok": True, "removed": list(removed)})
        self.report({"INFO"}, f"Removed {len(removed)} NeDO cache modifier(s).")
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

    def execute(self, context: bpy.types.Context) -> set[str]:
        from .express_tools import run_preflight_fix_and_recheck  # noqa: PLC0415

        settings = context.scene.nedo_settings
        try:
            res = run_preflight_fix_and_recheck(context, settings, self.code, target=self.target)
        except Exception as exc:
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": False, "code": self.code, "error": str(exc)},
            )
            self.report({"ERROR"}, f"Auto-fix failed ({self.code}): {exc}")
            return {"CANCELLED"}

        if not res.get("ok", False):
            err_msg = str(res.get("error", "Auto-fix failed"))
            _store_report_json(
                settings,
                {"op": self.bl_idname, "ok": False, "code": self.code, "fix": res.get("fix"), "error": err_msg},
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
            self.report({"WARNING"}, "Select a cloth garment first.")
            return {"CANCELLED"}
        c_item = settings.cloth_items[settings.cloth_active_index]
        c_obj = c_item.obj
        if c_obj is None or c_obj.type != "MESH":
            self.report({"WARNING"}, "Active cloth item has no valid mesh assigned.")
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
        if settings.body_object is None or settings.body_object.type != "MESH":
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

        # 1. Auto-detect body & recommended clothes if body is missing
        if settings.body_object is None:
            info = inspect_scene(context)
            cands = info.get("candidate_bodies") or []
            if not cands:
                self.report({"ERROR"}, "No character body mesh detected in the scene.")
                return {"CANCELLED"}
            settings.body_object = bpy.data.objects.get(str(cands[0]["name"]))
            if len(settings.cloth_items) == 0:
                info = inspect_scene(context)
                init_triage: list[dict[str, object]] = []
                for c_meta in info.get("candidate_clothes") or []:
                    c_obj = bpy.data.objects.get(str(c_meta["name"]))
                    if c_obj is None or c_obj == settings.body_object:
                        continue
                    triage = inspect_cloth_candidate(context, c_obj, max_pairs=100)
                    init_triage.append(triage)
                    if triage["suitability"] != "UNSUITABLE":
                        slot = settings.cloth_items.add()
                        slot.obj = c_obj
                        if "Pin" in c_obj.vertex_groups:
                            slot.pin_vgroup = "Pin"
                if hasattr(settings, "last_cloth_triage_json") and init_triage:
                    settings.last_cloth_triage_json = json.dumps(
                        init_triage, ensure_ascii=False, separators=(",", ":")
                    )

        body_obj = settings.body_object
        if body_obj is None or body_obj.type != "MESH":
            self.report({"ERROR"}, "Assign a valid Body Mesh first.")
            return {"CANCELLED"}

        ensure_object_mode(context, [body_obj, *(c.obj for c in settings.cloth_items)])

        # 2. Build soft cages & proxy collider (prefer FOOTPRINT_REMESH in Express to avoid sternum spillover)
        soft_built = 0
        soft_fallback_reason = ""
        prev_region = str(settings.auto_cage_region)
        prev_rebuild = bool(settings.auto_cage_rebuild_proxy)
        if str(getattr(settings, "recess_mode", "")) == "MONOTONIC_REMESH":
            settings.recess_mode = "FOOTPRINT_REMESH"
        try:
            if prev_region in {"FROM_SELECTION", "CUSTOM"}:
                settings.auto_cage_region = "BUST_AUTO"
            settings.auto_cage_rebuild_proxy = True
            soft_res = auto_build_soft_cages(context, settings)
            soft_built = len(soft_res.get("cages") or [])
        except (ValueError, RuntimeError) as exc:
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
            settings.proxy_collider = proxy_obj
        finally:
            settings.auto_cage_region = prev_region
            settings.auto_cage_rebuild_proxy = prev_rebuild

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
                "soft_cages": soft_built,
                "soft_fallback_reason": soft_fallback_reason,
                "clothes": len(cloth_objs),
                "unsuitable_clothes": unsuitable_names,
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
        settings = context.scene.nedo_settings
        removed = len(settings.cloth_items)
        settings.cloth_items.clear()
        settings.cross_stitch_items.clear()
        settings.cloth_active_index = 0
        settings.cross_stitch_active_index = 0
        issues = run_preflight_structured(context, settings, deep=True)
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
            {"op": self.bl_idname, "ok": ok, "removed_clothes": removed, "issues": [it.to_dict() for it in issues]},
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
        c_obj: bpy.types.Object | None = None
        if self.target:
            c_obj = bpy.data.objects.get(self.target)
            if c_obj is None or c_obj.type != "MESH":
                self.report({"WARNING"}, f"Target cloth '{self.target}' not found.")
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
            self.report({"WARNING"}, "Select or detect a cloth garment to split first.")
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


_CLASSES = (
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
    NEDO_OT_smart_detect_scene,
    NEDO_OT_toggle_body_edit_mode,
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
)


def register() -> None:
    for cls in _CLASSES:
        if not getattr(cls, "is_registered", False):
            bpy.utils.register_class(cls)
    if _on_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load_post)


def unregister() -> None:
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
