# SPDX-License-Identifier: Apache-2.0
"""M2 Live Viewport Preview controller for Blender 4.2+ / 5.4 (`tinyNeDO v2` on `wgpu`).

Runs strictly inside Blender's embedded Python (stdlib + ``bpy`` + ``mathutils`` +
``numpy`` + pure-NumPy ``nedo_hybrid.live_protocol``). Heavy tetrahedralization
(``nedo_hybrid.tet_builder.build_soft_body_tets``) and real-time GPU physics run in
isolated external worker Python subprocesses so Blender's embedded interpreter is
never polluted with ``scipy``, ``wgpu``, or ``torch``.

Architecture invariants:
- Explicit state machine: ``IDLE -> PREPARING -> RUNNING <-> PAUSED -> STOPPING -> IDLE``.
- At most one active ``LivePreviewSession`` per Blender process.
- Non-destructive viewport display via independent temporary preview object
  ``_NeDO_LivePreview_<body_name>`` (``hide_render=True``, 0 modifiers, preserved
  materials, shape keys stripped on the temp mesh copy only) while hiding the
  original body strictly with Eye-icon ``hide_set(True)`` (NEVER ``hide_viewport=True``)
  so Armature/Shape-Key Depsgraph evaluation stays 100% live.
- Blender 5.4 fast path: ``mesh.attributes["position"].data.foreach_get/set("vector")``
  with automatic fallback to ``mesh.vertices.foreach_get/set("co")`` for Blender 4.2.
- Zero-recursion ``depsgraph_update_post`` filtering (``_applying_preview`` guard +
  preview pointer identity filter); handlers ONLY set lightweight dirty flags.
- Bulletproof teardown on Stop, Esc, ``undo_pre`` (with one-shot ``undo_post`` sweep),
  ``load_pre``, ``render_pre``, ``unregister()``, source deletion, topology change,
  offline Bake start, or abrupt worker crash (``LiveWorkerCrashedError``).
"""

from __future__ import annotations

from dataclasses import dataclass
import getpass
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Mapping

import bpy
from mathutils import Matrix, Vector
import numpy as np

from .exporter import (
    _derive_spine_up_axis_nedo,
    _eval_object_world_nedo,
    _extract_vgroup_weights,
    _read_mesh_local_coords,
    _skin_patch_outward_axis_bl,
    _skin_patch_topology,
    bl_to_nedo,
    export_v070_soft_fields,
    nedo_to_bl,
)
from .capsule_anatomy import CAPSULE_SPECS, CapsuleAnatomy, fit_interior_segment
from .gpudock_client import resolve_nedo_repo_dir
from .live_preview_probe import (
    _COMBINED_IMPORT_PROBE_CODE,
    _PROBE_CACHE_LOCK,
    _PY_LAUNCHER_CACHE,
    _PY_LAUNCHER_CACHE_TTL_S,
    _PYTHON_PROBE_CACHE,
    _PYTHON_PROBE_CACHE_TTL_S,
    _PythonProbeResult,
    _PythonResolveSnapshot,
    _build_sanitized_subprocess_env,
    _candidate_worker_pythons_from_snapshot,
    _env_cache_fingerprint,
    _is_unc_path,
    _is_windows_store_stub,
    _probe_python_capabilities,
    _probe_python_imports as _default_probe_python_imports_impl,
    _resolve_live_preview_python_from_candidates as _resolve_from_candidates_impl,
    _resolve_py_launcher_exe as _resolve_py_launcher_exe_impl,
    _stat_file_stamp,
    _validate_python_executable as _validate_python_executable_impl,
    clear_live_preview_probe_caches,
)
from .properties import get_addon_preferences
from .proxy_collider import disable_export_modifiers, ensure_object_mode, restore_modifiers


# ---------------------------------------------------------------------------
# Constants & State Machine
# ---------------------------------------------------------------------------

STATE_IDLE = "IDLE"
STATE_PREPARING = "PREPARING"
STATE_RUNNING = "RUNNING"
STATE_PAUSED = "PAUSED"
STATE_STOPPING = "STOPPING"

# M5 is experimental and default-off. A complete target is admitted or
# rejected as one unit; never reduce its fan mask to satisfy time budgets.
M5_NORMAL_MAX_FANS = 1024
M5_NORMAL_SETUP_BUDGET_MS = 150.0
M5_NORMAL_DISPLAY_BUDGET_MS = 8.0

VALID_BACKENDS = ("auto", "d3d12", "vulkan", "metal", "mock")
PREVIEW_OBJ_PREFIX = "_NeDO_LivePreview_"
PREVIEW_MESH_PREFIX = "_NeDO_LivePreviewMesh_"
PREVIEW_OWNER_PROP = "_nedo_live_preview_owner"
PREVIEW_KIND_PROP = "_nedo_live_preview_kind"
PREVIEW_ORIG_NAME_PROP = "_nedo_live_preview_orig_name"
PREVIEW_RESTORE_PROP = "_nedo_live_preview_restore_json"
PREVIEW_BODY_PROP = "_nedo_live_preview_body"
PREVIEW_SCENE_PROP = "_nedo_live_preview_scene"
PREVIEW_SCENE_OBJ_REF_PROP = "_nedo_live_preview_obj_ref"
PREVIEW_SCENE_TOKEN_PROP = "_nedo_live_preview_scene_token"
_PREVIEW_ID_PROPS = (
    PREVIEW_OWNER_PROP,
    PREVIEW_KIND_PROP,
    PREVIEW_ORIG_NAME_PROP,
    PREVIEW_RESTORE_PROP,
    PREVIEW_BODY_PROP,
    PREVIEW_SCENE_PROP,
)
_MODEL_CACHE_SCHEMA = 2
_COORDS_CONVENTION = "nedo_yup_v1"
_TET_RETRY_POLICY = "tet_retry_v2"
_EXPECTED_PROTOCOL_VERSION = 1
_EXPECTED_LIVE_MODEL_SCHEMA_VERSION = 1


class _PreviewOwnershipViolationError(RuntimeError):
    """Raised when the preview datablock was tampered with or detached from session ownership."""


def _require_main_thread(op_name: str) -> None:
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError(f"NeDO Live Preview '{op_name}' must be called on Blender's main thread.")

# ---------------------------------------------------------------------------
# Runtime root, live_protocol import, and worker Python discovery
# ---------------------------------------------------------------------------


def _is_valid_live_runtime(root: Path) -> bool:
    return (
        (root / "nedo_hybrid" / "live_protocol.py").is_file()
        and (root / "worker" / "live_preview_worker.py").is_file()
    )


def resolve_live_runtime_root(context: bpy.types.Context | None = None) -> Path:
    """Locate the runtime root containing ``nedo_hybrid/live_protocol.py`` and ``worker/live_preview_worker.py``."""
    _require_main_thread("resolve_live_runtime_root")
    addon_dir = Path(__file__).resolve().parent
    candidates: list[Path] = [
        addon_dir / "_bundled_runtime",
        addon_dir.parent,
    ]
    repo_dir = resolve_nedo_repo_dir(context)
    if repo_dir:
        candidates.append(Path(repo_dir))

    for cand in candidates:
        try:
            if _is_valid_live_runtime(cand):
                return cand.resolve()
        except OSError:
            continue
    raise FileNotFoundError(
        "NeDO Live Preview runtime not found (missing nedo_hybrid/live_protocol.py or worker/live_preview_worker.py)."
    )


def _import_runtime_module(root: Path, module_name: str, rel_path: str | Path):
    """Lazily import a runtime module under ``root`` without mutating ``sys.path`` permanently."""
    resolved_root = Path(root).resolve()
    expected_file = (resolved_root / rel_path).resolve()

    existing = sys.modules.get(module_name)
    if existing is not None:
        existing_file = getattr(existing, "__file__", None)
        if existing_file:
            try:
                if Path(existing_file).resolve() == expected_file:
                    return existing
            except OSError:
                pass
        # A different runtime root was already imported in this process; fail loudly instead of mixing installations.
        raise RuntimeError(
            f"Loaded {module_name} does not match the active NeDO runtime root "
            f"({existing_file!r} vs {str(expected_file)!r}). Restart Blender to reload the runtime cleanly."
        )

    if not expected_file.is_file():
        raise FileNotFoundError(
            f"NeDO runtime module '{module_name}' not found at {expected_file}."
        )

    orig_sys_path = list(sys.path)
    root_str = str(resolved_root)
    try:
        sys.path.insert(0, root_str)
        mod = importlib.import_module(module_name)
    finally:
        sys.path[:] = orig_sys_path

    loaded_file = getattr(mod, "__file__", None)
    if not loaded_file:
        raise RuntimeError(f"Imported {module_name} has no __file__ attribute.")
    try:
        resolved_loaded = Path(loaded_file).resolve()
    except OSError as exc:
        raise RuntimeError(f"Failed to resolve loaded {module_name} path: {exc}") from exc
    if resolved_loaded != expected_file:
        raise RuntimeError(
            f"Imported {module_name} resolved outside active runtime ({resolved_loaded} != {expected_file})."
        )
    return mod


def _import_live_protocol(context: bpy.types.Context | None = None):
    """Lazily import pure-NumPy ``nedo_hybrid.live_protocol`` without mutating ``sys.path`` permanently."""
    root = resolve_live_runtime_root(context)
    lp = _import_runtime_module(root, "nedo_hybrid.live_protocol", Path("nedo_hybrid") / "live_protocol.py")
    _verify_live_protocol_compat(lp)
    return lp, root


def _import_skin_patch(runtime_root: Path):
    """Lazily import ``SkinPatch`` from ``runtime_root`` without relying on global ``sys.path`` state."""
    mod = _import_runtime_module(runtime_root, "nedo_hybrid.skin_transfer", Path("nedo_hybrid") / "skin_transfer.py")
    return mod.SkinPatch


def _verify_live_protocol_compat(lp: Any) -> None:
    proto_ver = getattr(lp, "PROTOCOL_VERSION", None)
    schema_ver = getattr(lp, "LIVE_MODEL_SCHEMA_VERSION", None)
    if proto_ver != _EXPECTED_PROTOCOL_VERSION or schema_ver != _EXPECTED_LIVE_MODEL_SCHEMA_VERSION:
        raise RuntimeError(
            f"Incompatible nedo_hybrid.live_protocol version "
            f"(PROTOCOL_VERSION={proto_ver!r}, LIVE_MODEL_SCHEMA_VERSION={schema_ver!r})."
        )


def _blender_binary_resolved() -> str:
    try:
        bp = getattr(bpy.app, "binary_path", "") or ""
        if bp:
            return str(Path(bp).resolve()).casefold()
    except OSError:
        pass
    return ""


def _validate_python_executable(
    raw_path: str | Path,
    *,
    allow_embedded_blender_python: bool = False,
    blender_bin: str | None = None,
) -> tuple[bool, str, str]:
    resolved_blender_bin = _blender_binary_resolved() if blender_bin is None else str(blender_bin)
    return _validate_python_executable_impl(
        raw_path,
        allow_embedded_blender_python=allow_embedded_blender_python,
        blender_bin=resolved_blender_bin,
    )


def _probe_python_imports(
    py_exe: str,
    *,
    require_wgpu: bool,
    env: Mapping[str, str],
    timeout_s: float = 6.0,
) -> tuple[bool, str]:
    return _default_probe_python_imports_impl(
        py_exe,
        require_wgpu=require_wgpu,
        env=env,
        timeout_s=timeout_s,
    )


_DEFAULT_PROBE_PYTHON_IMPORTS = _probe_python_imports


def _normalize_backend(raw: str | None, context: bpy.types.Context | None = None) -> str:
    if raw is not None and str(raw).strip():
        b = str(raw).strip().lower()
    else:
        prefs = get_addon_preferences(context)
        b = str(getattr(prefs, "live_preview_backend", "AUTO") or "AUTO").strip().lower()
    if b not in VALID_BACKENDS:
        raise ValueError(f"Unsupported live preview backend {raw!r}; expected one of {VALID_BACKENDS}.")
    return b


def _resolve_py_launcher_exe(
    py_launcher: Path,
    env: Mapping[str, str] | None = None,
    *,
    blender_bin: str | None = None,
) -> str:
    resolved_blender_bin = _blender_binary_resolved() if blender_bin is None else str(blender_bin)
    return _resolve_py_launcher_exe_impl(py_launcher, env=env, blender_bin=resolved_blender_bin)


def _snapshot_live_preview_python_config(
    context: bpy.types.Context | None = None,
    *,
    explicit_python: str | Path | None = None,
    backend: str | None = None,
    include_runtime: bool = False,
) -> _PythonResolveSnapshot:
    """Capture all ``bpy`` preferences and environment state on the main thread for thread-safe resolution."""
    _require_main_thread("_snapshot_live_preview_python_config")
    eff_backend = _normalize_backend(backend, context)
    prefs = get_addon_preferences(context)

    explicit_source: tuple[str, str] | None = None
    if explicit_python is not None and str(explicit_python).strip():
        explicit_source = ("explicit worker_python", bpy.path.abspath(str(explicit_python).strip()))
    elif prefs is not None and (getattr(prefs, "live_preview_python_path", "") or "").strip():
        pref_py = (getattr(prefs, "live_preview_python_path", "") or "").strip()
        explicit_source = ("AddonPreferences.live_preview_python_path", bpy.path.abspath(pref_py))
    elif os.environ.get("NEDO_LIVE_PYTHON", "").strip():
        explicit_source = ("NEDO_LIVE_PYTHON", os.environ.get("NEDO_LIVE_PYTHON", "").strip())

    pref_fallbacks: list[str] = []
    if prefs is not None:
        for attr in ("local_python_path", "amd_opencl_python_path", "gpudock_python_path"):
            pref_py = (getattr(prefs, attr, "") or "").strip()
            if pref_py:
                pref_fallbacks.append(bpy.path.abspath(pref_py))

    sanitized_env = _build_sanitized_subprocess_env()
    lp = None
    runtime_root = None
    try:
        lp, runtime_root = _import_live_protocol(context)
        sanitized_env = lp.build_isolated_worker_env(isolated=True)
    except Exception:
        if include_runtime:
            raise

    return _PythonResolveSnapshot(
        backend=eff_backend,
        explicit_source=explicit_source,
        pref_fallback_paths=tuple(pref_fallbacks),
        sanitized_env=dict(sanitized_env),
        blender_bin=_blender_binary_resolved(),
        runtime_root=runtime_root,
        lp=lp,
    )


def _candidate_worker_pythons(
    context: bpy.types.Context | None = None,
    *,
    explicit_python: str | Path | None = None,
    backend: str = "auto",
) -> list[str]:
    """Return ordered unique validated Python executable candidates for the external Live Preview worker."""
    snapshot = _snapshot_live_preview_python_config(
        context,
        explicit_python=explicit_python,
        backend=backend,
    )
    return _candidate_worker_pythons_from_snapshot(snapshot)


_DEFAULT_CANDIDATE_WORKER_PYTHONS = _candidate_worker_pythons


def _resolve_live_preview_python_from_candidates(
    cands: list[str],
    *,
    eff_backend: str,
    sanitized_env: Mapping[str, str],
    explicit_present: bool,
) -> str:
    override = _probe_python_imports if _probe_python_imports is not _DEFAULT_PROBE_PYTHON_IMPORTS else None
    return _resolve_from_candidates_impl(
        cands,
        eff_backend=eff_backend,
        sanitized_env=sanitized_env,
        explicit_present=explicit_present,
        probe_imports_override=override,
    )


def _resolve_live_preview_python_from_snapshot(snapshot: _PythonResolveSnapshot) -> str:
    """Thread-safe end-to-end Python resolution from a main-thread ``_PythonResolveSnapshot``."""
    cands = _candidate_worker_pythons_from_snapshot(snapshot)
    return _resolve_live_preview_python_from_candidates(
        cands,
        eff_backend=snapshot.backend,
        sanitized_env=snapshot.sanitized_env,
        explicit_present=(snapshot.explicit_source is not None),
    )


def resolve_live_preview_python(
    context: bpy.types.Context | None = None,
    *,
    explicit_python: str | Path | None = None,
    backend: str | None = None,
) -> str:
    """Resolve and verify the best Python executable for Live Preview."""
    _require_main_thread("resolve_live_preview_python")
    snapshot = _snapshot_live_preview_python_config(
        context,
        explicit_python=explicit_python,
        backend=backend,
    )
    if _candidate_worker_pythons is not _DEFAULT_CANDIDATE_WORKER_PYTHONS:
        cands = _candidate_worker_pythons(context, explicit_python=explicit_python, backend=snapshot.backend)
    else:
        cands = _candidate_worker_pythons_from_snapshot(snapshot)
    return _resolve_live_preview_python_from_candidates(
        cands,
        eff_backend=snapshot.backend,
        sanitized_env=snapshot.sanitized_env,
        explicit_present=(snapshot.explicit_source is not None),
    )


def _format_live_env_check_result(
    eff_backend: str,
    py_exe: str,
    worker_script: Path,
    info: Mapping[str, Any],
) -> dict[str, Any]:
    ok = bool(info.get("ok", False))
    adapter = str(info.get("adapter", "") or "")
    actual_backend = str(info.get("backend", eff_backend) or eff_backend).upper()
    reason = str(info.get("reason", "") or "")

    if ok:
        message = f"Live Preview Ready: {adapter or 'GPU'} ({actual_backend})"
    else:
        low = reason.lower()
        if "wgpu" in low and ("no module" in low or "unavailable" in low or "import" in low):
            message = (
                "Live Preview needs `wgpu` in the worker Python: run `pip install wgpu numpy scipy` "
                "(or set Live Preview Python in Add-on Preferences)."
            )
        else:
            message = f"Live Preview unavailable: {reason or 'probe failed'}"

    out = {
        **info,
        "ok": ok,
        "worker_python": py_exe,
        "worker_script": str(worker_script),
        "message": message,
    }
    if not ok:
        out["error"] = reason or message
    return out


def _format_live_env_check_error(raw_backend: str, exc: BaseException) -> dict[str, Any]:
    err_msg = str(exc)
    low = err_msg.lower()
    if "wgpu" in low and ("missing" in low or "no module" in low or "no python with" in low):
        msg = (
            "Live Preview unavailable: missing `wgpu` — install `pip install wgpu numpy scipy` "
            "and set Live Preview Python in Add-on Preferences."
        )
    else:
        msg = f"Live Preview unavailable: {err_msg}"
    return {
        "ok": False,
        "backend": raw_backend,
        "worker_python": "",
        "adapter": "",
        "reason": err_msg,
        "error": err_msg,
        "message": msg,
    }


def _run_live_env_check_from_snapshot(
    snapshot: _PythonResolveSnapshot,
    *,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Thread-safe env check worker (ZERO ``bpy`` access)."""
    eff_backend = snapshot.backend
    try:
        lp = snapshot.lp
        root = snapshot.runtime_root
        if lp is None or root is None:
            raise FileNotFoundError("NeDO Live Preview runtime not available.")
        py_exe = _resolve_live_preview_python_from_snapshot(snapshot)
        if not py_exe:
            hint = (
                "No valid external Python found for Live Preview. Set 'Live Preview Python' in Add-on Preferences "
                "or install Python with `pip install wgpu numpy scipy`."
            )
            return {
                "ok": False,
                "backend": eff_backend,
                "worker_python": "",
                "adapter": "",
                "reason": hint,
                "error": hint,
                "message": hint,
            }
        worker_script = root / "worker" / "live_preview_worker.py"
        info = lp.probe_worker_env(
            py_exe,
            worker_script=worker_script,
            backend=eff_backend,
            timeout_s=float(timeout_s),
            isolated_env=True,
        )
        return _format_live_env_check_result(eff_backend, py_exe, worker_script, info)
    except Exception as exc:
        return _format_live_env_check_error(eff_backend, exc)


def check_live_preview_environment(
    context: bpy.types.Context | None = None,
    *,
    worker_python: str | Path | None = None,
    backend: str | None = None,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Run ``probe_worker_env`` and return a consistent JSON-safe readiness dict."""
    raw_backend = str(backend or "").strip().lower() or "auto"
    try:
        _require_main_thread("check_live_preview_environment")
        eff_backend = _normalize_backend(backend, context)
        raw_backend = eff_backend
        lp, root = _import_live_protocol(context)
        py_exe = resolve_live_preview_python(context, explicit_python=worker_python, backend=eff_backend)
        if not py_exe:
            hint = (
                "No valid external Python found for Live Preview. Set 'Live Preview Python' in Add-on Preferences "
                "or install Python with `pip install wgpu numpy scipy`."
            )
            return {
                "ok": False,
                "backend": eff_backend,
                "worker_python": "",
                "adapter": "",
                "reason": hint,
                "error": hint,
                "message": hint,
            }

        worker_script = root / "worker" / "live_preview_worker.py"
        info = lp.probe_worker_env(
            py_exe,
            worker_script=worker_script,
            backend=eff_backend,
            timeout_s=float(timeout_s),
            isolated_env=True,
        )
        return _format_live_env_check_result(eff_backend, py_exe, worker_script, info)
    except Exception as exc:
        return _format_live_env_check_error(raw_backend, exc)


_ENV_CHECK_LOCK = threading.Lock()
_ENV_CHECK_STATE: dict[str, Any] = {
    "running": False,
    "generation": 0,
    "result": None,
    "timer": None,
    "scene_ptr": 0,
    "scene_name": "",
    "op_name": "nedo.check_live_preview_env",
}


def is_live_preview_env_check_running() -> bool:
    with _ENV_CHECK_LOCK:
        return bool(_ENV_CHECK_STATE["running"])


def cancel_live_preview_env_check() -> None:
    """Invalidate any in-flight async environment check and unregister its polling timer."""
    with _ENV_CHECK_LOCK:
        _ENV_CHECK_STATE["generation"] = int(_ENV_CHECK_STATE["generation"]) + 1
        _ENV_CHECK_STATE["running"] = False
        _ENV_CHECK_STATE["result"] = None
        timer_fn = _ENV_CHECK_STATE.get("timer")
        _ENV_CHECK_STATE["timer"] = None
    if timer_fn is not None:
        try:
            if bpy.app.timers.is_registered(timer_fn):
                bpy.app.timers.unregister(timer_fn)
        except Exception:
            pass


def start_live_preview_env_check_async(
    context: bpy.types.Context,
    *,
    worker_python: str | Path | None = None,
    backend: str | None = None,
    timeout_s: float = 15.0,
    op_name: str = "nedo.check_live_preview_env",
) -> dict[str, Any]:
    """Snapshot config on main thread and run environment probe in a daemon thread with timer polling."""
    _require_main_thread("start_live_preview_env_check_async")
    with _ENV_CHECK_LOCK:
        if _ENV_CHECK_STATE["running"]:
            return {"ok": True, "already_running": True}

    scene = getattr(context, "scene", None)
    settings = getattr(scene, "nedo_settings", None) if scene is not None else None
    scene_ptr = int(scene.as_pointer()) if scene is not None else 0
    scene_name = _safe_rna_name(scene, "") if scene is not None else ""

    try:
        snapshot = _snapshot_live_preview_python_config(
            context,
            explicit_python=worker_python,
            backend=backend,
            include_runtime=True,
        )
    except Exception as exc:
        raw_b = str(backend or "").strip().lower() or "auto"
        res = _format_live_env_check_error(raw_b, exc)
        if settings is not None:
            settings.live_preview_env_ready = False
            settings.live_preview_env_status = str(res.get("message", ""))[:220]
            try:
                settings.last_report_json = json.dumps({"op": op_name, **res}, ensure_ascii=False)
            except Exception:
                pass
        _tag_view3d_redraw()
        return {"ok": False, "started": False, **res}

    with _ENV_CHECK_LOCK:
        gen = int(_ENV_CHECK_STATE["generation"]) + 1
        _ENV_CHECK_STATE["generation"] = gen
        _ENV_CHECK_STATE["running"] = True
        _ENV_CHECK_STATE["result"] = None
        _ENV_CHECK_STATE["scene_ptr"] = scene_ptr
        _ENV_CHECK_STATE["scene_name"] = scene_name
        _ENV_CHECK_STATE["op_name"] = str(op_name)

    if settings is not None:
        settings.live_preview_env_status = "Checking Live Preview GPU..."
    _tag_view3d_redraw()

    def _worker() -> None:
        res = _run_live_env_check_from_snapshot(snapshot, timeout_s=float(timeout_s))
        with _ENV_CHECK_LOCK:
            if int(_ENV_CHECK_STATE["generation"]) == gen:
                _ENV_CHECK_STATE["result"] = res

    def _poll_env_check() -> float | None:
        with _ENV_CHECK_LOCK:
            if int(_ENV_CHECK_STATE["generation"]) != gen or not _ENV_CHECK_STATE["running"]:
                if _ENV_CHECK_STATE.get("timer") is _poll_env_check:
                    _ENV_CHECK_STATE["timer"] = None
                return None
            res = _ENV_CHECK_STATE.get("result")
            if res is None:
                return 0.1
            _ENV_CHECK_STATE["running"] = False
            _ENV_CHECK_STATE["result"] = None
            if _ENV_CHECK_STATE.get("timer") is _poll_env_check:
                _ENV_CHECK_STATE["timer"] = None
            sc_ptr = int(_ENV_CHECK_STATE.get("scene_ptr", 0))
            sc_name = str(_ENV_CHECK_STATE.get("scene_name", "") or "")
            recorded_op = str(_ENV_CHECK_STATE.get("op_name", "nedo.check_live_preview_env"))

        sc_now = _find_scene_by_ptr_or_name(sc_ptr, sc_name)
        st_now = getattr(sc_now, "nedo_settings", None) if sc_now is not None else None
        if st_now is not None:
            ok = bool(res.get("ok", False))
            msg = str(res.get("message", "") or "")
            try:
                st_now.live_preview_env_ready = ok
                st_now.live_preview_env_status = msg[:220]
                st_now.last_report_json = json.dumps({"op": recorded_op, **res}, ensure_ascii=False)
            except Exception:
                pass
        _tag_view3d_redraw()
        return None

    with _ENV_CHECK_LOCK:
        _ENV_CHECK_STATE["timer"] = _poll_env_check
    try:
        bpy.app.timers.register(_poll_env_check, first_interval=0.05, persistent=False)
    except Exception:
        cancel_live_preview_env_check()
        raise
    threading.Thread(target=_worker, name="nedo-live-env-check", daemon=True).start()
    return {"ok": True, "started": True, "generation": gen}


# ---------------------------------------------------------------------------
# Fast Blender 5.4 / 4.2 Mesh Position Helpers
# ---------------------------------------------------------------------------


def _read_mesh_positions_flat(mesh: bpy.types.Mesh, out_flat: np.ndarray) -> None:
    """Fast contiguous position read using Blender 5.4 ``attributes['position']`` with 4.2 fallback."""
    attrs = getattr(mesh, "attributes", None)
    pos_attr = attrs.get("position") if attrs is not None else None
    if pos_attr is not None and hasattr(pos_attr, "data"):
        try:
            pos_attr.data.foreach_get("vector", out_flat)
            return
        except Exception:
            pass
    mesh.vertices.foreach_get("co", out_flat)


def _write_mesh_positions_flat(mesh: bpy.types.Mesh, flat_coords: np.ndarray) -> None:
    """Fast contiguous position write using Blender 5.4 ``attributes['position']`` with 4.2 fallback."""
    attrs = getattr(mesh, "attributes", None)
    pos_attr = attrs.get("position") if attrs is not None else None
    if pos_attr is not None and hasattr(pos_attr, "data"):
        try:
            pos_attr.data.foreach_set("vector", flat_coords)
            mesh.update()
            return
        except Exception:
            pass
    mesh.vertices.foreach_set("co", flat_coords)
    mesh.update()


def _eval_mesh_world_bl(
    obj: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
    buf_flat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``obj`` via ``depsgraph`` and return ``(local_bl[N,3], world_bl[N,3])`` float32."""
    ev = obj.evaluated_get(depsgraph)
    n = buf_flat.size // 3
    if len(ev.data.vertices) == n:
        _read_mesh_positions_flat(ev.data, buf_flat)
    else:
        me = ev.to_mesh()
        try:
            if len(me.vertices) != n:
                raise RuntimeError(
                    f"Vertex count changed on '{obj.name}': expected {n}, got {len(me.vertices)}."
                )
            _read_mesh_positions_flat(me, buf_flat)
        finally:
            ev.to_mesh_clear()
    local_bl = buf_flat.reshape((n, 3))
    mw = np.array(ev.matrix_world, dtype=np.float64)
    if np.allclose(mw, np.eye(4), atol=1e-6):
        return local_bl, local_bl
    world_bl = (local_bl.astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]).astype(np.float32)
    return local_bl, world_bl


def _evaluate_attachment_targets_np(
    body_verts: np.ndarray,
    attachment_body_ids: np.ndarray,
    attachment_barycentric: np.ndarray,
    attachment_offsets: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy pin target evaluator matching ``nedo_hybrid.tet_builder.evaluate_attachment_targets``."""
    body = np.asarray(body_verts, dtype=np.float64)
    ids = np.asarray(attachment_body_ids, dtype=np.int64)
    bary = np.asarray(attachment_barycentric, dtype=np.float64)
    offsets = np.asarray(attachment_offsets, dtype=np.float64)
    if len(ids) == 0:
        return np.empty((0, 3), dtype=np.float32)

    tris = body[ids]  # (P, 3, 3)
    first = tris[:, 1] - tris[:, 0]
    first_n = np.maximum(np.linalg.norm(first, axis=-1, keepdims=True), 1e-12)
    first = first / first_n
    normal = np.cross(first, tris[:, 2] - tris[:, 0])
    normal_n = np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
    normal = normal / normal_n
    second = np.cross(normal, first)
    basis = np.stack((first, second, normal), axis=-1)
    base = np.sum(tris * bary[..., None], axis=1)
    shift = np.einsum("pij,pj->pi", basis, offsets)
    return np.ascontiguousarray(base + shift, dtype=np.float32)


# ---------------------------------------------------------------------------
# Simplified Body Capsule Colliders (Armature-driven or Boneless Fallback)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _TrackedCapsule:
    """Blender-space rest capsule collider bound to an armature bone or body root."""

    name: str
    bone_name: str  # "" => bound to body_obj.matrix_world
    p0_local: tuple[float, float, float]  # in bone local space (or body local space if bone_name == "")
    p1_local: tuple[float, float, float]
    p0_rest_bl: tuple[float, float, float]
    p1_rest_bl: tuple[float, float, float]
    radius: float
    end_bone_name: str = ""  # anatomical joint, when explicitly known
    joint_start_fraction: float = 0.0
    joint_end_fraction: float = 1.0


def _find_body_armature(body_obj: bpy.types.Object | None) -> bpy.types.Object | None:
    if body_obj is None:
        return None
    for mod in getattr(body_obj, "modifiers", ()) or ():
        if mod.type == "ARMATURE" and mod.object is not None and mod.object.type == "ARMATURE":
            return mod.object
    if body_obj.parent is not None and body_obj.parent.type == "ARMATURE":
        return body_obj.parent
    return None


def _point_segment_dists(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Euclidean distance from each point in ``pts (N, 3)`` to segment ``[a, b]``."""
    ab = b - a
    ab2 = float(np.dot(ab, ab))
    if ab2 <= 1e-12:
        return np.linalg.norm(pts - a[None, :], axis=1)
    t = np.clip(((pts - a[None, :]) @ ab) / ab2, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(pts - proj, axis=1)


def _auto_fit_body_capsules(
    body_obj: bpy.types.Object,
    arm_obj: bpy.types.Object | None,
    collider_world_bl: np.ndarray,
    all_cage_verts_bl: np.ndarray,
    *,
    depsgraph: bpy.types.Depsgraph | None = None,
    max_capsules: int = 10,
) -> list[_TrackedCapsule]:
    """Auto-fit 1..10 anatomical capsules at ``rest_frame`` evaluated pose with guaranteed rest clearance."""
    capsules: list[_TrackedCapsule] = []
    min_clearance = 0.004  # 4 mm rest clearance so cages never start embedded inside a capsule

    def _safe_radius(a_w: np.ndarray, b_w: np.ndarray, raw_r: float, r_min: float, r_max: float) -> float:
        r = max(r_min, min(r_max, float(raw_r)))
        if len(all_cage_verts_bl) > 0:
            d_cage = float(np.min(_point_segment_dists(all_cage_verts_bl, a_w, b_w)))
            r = min(r, d_cage - min_clearance)
        return float(r)

    # Thigh capsules previously used the same 30th-percentile radius as the
    # upper torso, even where the leg narrows near the knee. Fit against
    # actual evaluated BODY triangles (not visual hull/proxy vertices), and
    # retain the original separate 4 mm cage clearance contract.
    body_tree = None
    cage_tree = None
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree
    if arm_obj is not None and arm_obj.data is not None:
        body_eval = body_obj.evaluated_get(depsgraph) if depsgraph is not None else body_obj
        mesh = body_eval.to_mesh()
        try:
            if mesh is not None and len(mesh.vertices) and len(mesh.polygons):
                mesh.calc_loop_triangles()
                world = [body_eval.matrix_world @ v.co for v in mesh.vertices]
                faces = [tuple(t.vertices) for t in mesh.loop_triangles]
                if faces:
                    body_tree = BVHTree.FromPolygons(world, faces, all_triangles=True)
        finally:
            body_eval.to_mesh_clear()
        if len(all_cage_verts_bl):
            cage_tree = KDTree(len(all_cage_verts_bl))
            for i, point in enumerate(all_cage_verts_bl):
                cage_tree.insert(Vector(point), i)
            cage_tree.balance()

    if arm_obj is not None and arm_obj.data is not None:
        arm_eval = arm_obj.evaluated_get(depsgraph) if depsgraph is not None else arm_obj
        pose_bones_col = getattr(getattr(arm_eval, "pose", None), "bones", None)
        use_pose = bool(pose_bones_col is not None and len(pose_bones_col) > 0)
        anatomy = CapsuleAnatomy(arm_obj.data.bones)
        arm_mw = arm_eval.matrix_world.copy()

        for logical_name, r_min, r_max in CAPSULE_SPECS:
            if len(capsules) >= max_capsules:
                break
            rest_bone = anatomy.bone(logical_name)
            if rest_bone is None:
                continue
            end_bone, rest_delta = anatomy.axis(logical_name, rest_bone)
            matched_bone = pose_bones_col.get(rest_bone.name) if use_pose else rest_bone
            if matched_bone is None:
                continue

            joint_name = ""
            if use_pose:
                head_w = arm_mw @ matched_bone.head
                bone_world_mat = arm_mw @ matched_bone.matrix
                end_pose = pose_bones_col.get(end_bone.name) if end_bone is not None else None
                if end_pose is not None:
                    tail_w = arm_mw @ end_pose.head
                    joint_name = end_bone.name
                else:
                    try:
                        local_delta = rest_bone.matrix_local.to_3x3().inverted() @ Vector(rest_delta)
                    except ValueError:
                        continue
                    tail_w = head_w + bone_world_mat.to_3x3() @ local_delta
            else:
                head_w = arm_mw @ rest_bone.head_local
                tail_w = arm_mw @ (rest_bone.head_local + Vector(rest_delta))
                bone_world_mat = arm_mw @ rest_bone.matrix_local
                if end_bone is not None:
                    joint_name = end_bone.name

            a_w = np.array([head_w.x, head_w.y, head_w.z], dtype=np.float64)
            b_w = np.array([tail_w.x, tail_w.y, tail_w.z], dtype=np.float64)
            seg_len = float(np.linalg.norm(b_w - a_w))
            if not np.isfinite(seg_len) or seg_len < 0.02:
                continue

            # Inset capsule endpoints slightly so adjacent bone capsules don't bulge awkwardly
            inset = min(0.12 * seg_len, 0.015)
            dir_v = (b_w - a_w) / seg_len
            p0_w = a_w + dir_v * inset
            p1_w = b_w - dir_v * inset

            # Estimate radius from collider vertices near this bone segment
            raw_r = 0.5 * (r_min + r_max)
            if len(collider_world_bl) > 0:
                dists = _point_segment_dists(collider_world_bl, p0_w, p1_w)
                near = dists[dists <= r_max * 1.45]
                if len(near) >= 12:
                    raw_r = float(np.percentile(near, 30)) * 0.90

            if logical_name.startswith("thigh_"):
                if body_tree is None:
                    continue
                # Bound clearance throughout the full center line, not just
                # at its endpoints or from mean/percentile body vertices.
                line_len = float(np.linalg.norm(p1_w - p0_w))
                count = max(2, int(math.ceil(line_len / .0005)) + 1)
                samples = np.linspace(p0_w, p1_w, count)
                distances = []
                for point in samples:
                    q = Vector(point)
                    nearest, normal, _idx, distance = body_tree.find_nearest(q)
                    if nearest is None or normal is None or (q - nearest).dot(normal) > 1e-6:
                        distances.append(-math.inf)
                        continue
                    if cage_tree is not None:
                        _co, _i, cage_dist = cage_tree.find(q)
                        distance = min(distance, cage_dist)
                    distances.append(distance)
                chosen = fit_interior_segment(
                    distances, line_len / (count - 1),
                    max(r_min, min(r_max, raw_r)),
                    clearance=min_clearance, preferred_length=.70 * seg_len,
                )
                if chosen is None:
                    continue
                i0, i1, radius = chosen
                p0_w, p1_w = samples[i0], samples[i1]
                rad = min(radius, _safe_radius(p0_w, p1_w, radius, 0.0, r_max))
            else:
                rad = _safe_radius(p0_w, p1_w, raw_r, r_min, r_max)
            if rad < 0.015:
                continue

            # Express p0_w / p1_w in the evaluated bone's local frame so live evaluation matches 1:1
            try:
                bone_world_inv = bone_world_mat.inverted()
            except ValueError:
                continue
            p0_loc = bone_world_inv @ Vector((float(p0_w[0]), float(p0_w[1]), float(p0_w[2])))
            p1_loc = bone_world_inv @ Vector((float(p1_w[0]), float(p1_w[1]), float(p1_w[2])))
            capsules.append(
                _TrackedCapsule(
                    name=logical_name,
                    bone_name=matched_bone.name,
                    p0_local=(float(p0_loc.x), float(p0_loc.y), float(p0_loc.z)),
                    p1_local=(float(p1_loc.x), float(p1_loc.y), float(p1_loc.z)),
                    p0_rest_bl=(float(p0_w[0]), float(p0_w[1]), float(p0_w[2])),
                    p1_rest_bl=(float(p1_w[0]), float(p1_w[1]), float(p1_w[2])),
                    radius=rad,
                    end_bone_name=joint_name,
                    joint_start_fraction=float(np.dot(p0_w - a_w, dir_v) / seg_len),
                    joint_end_fraction=float(np.dot(p1_w - a_w, dir_v) / seg_len),
                )
            )

    # Boneless / fallback torso capsule behind soft cages
    if not capsules and len(collider_world_bl) > 0:
        bmin = collider_world_bl.min(axis=0)
        bmax = collider_world_bl.max(axis=0)
        span = bmax - bmin
        cx = float(0.5 * (bmin[0] + bmax[0]))
        cy = float(0.5 * (bmin[1] + bmax[1]))
        z0 = float(bmin[2] + 0.35 * span[2])
        z1 = float(bmin[2] + 0.80 * span[2])
        p0_w = np.array([cx, cy, z0], dtype=np.float64)
        p1_w = np.array([cx, cy, z1], dtype=np.float64)
        raw_r = float(0.32 * min(span[0], span[1]))
        rad = _safe_radius(p0_w, p1_w, raw_r, 0.03, 0.14)
        if rad >= 0.015:
            body_eval = body_obj.evaluated_get(depsgraph) if depsgraph is not None else body_obj
            body_mw_inv = body_eval.matrix_world.inverted()
            p0_loc = body_mw_inv @ Vector((float(p0_w[0]), float(p0_w[1]), float(p0_w[2])))
            p1_loc = body_mw_inv @ Vector((float(p1_w[0]), float(p1_w[1]), float(p1_w[2])))
            capsules.append(
                _TrackedCapsule(
                    name="torso_fallback",
                    bone_name="",
                    p0_local=(float(p0_loc.x), float(p0_loc.y), float(p0_loc.z)),
                    p1_local=(float(p1_loc.x), float(p1_loc.y), float(p1_loc.z)),
                    p0_rest_bl=(float(p0_w[0]), float(p0_w[1]), float(p0_w[2])),
                    p1_rest_bl=(float(p1_w[0]), float(p1_w[1]), float(p1_w[2])),
                    radius=rad,
                )
            )

    return capsules


def _evaluate_capsules_bl(
    tracked: list[_TrackedCapsule],
    body_obj: bpy.types.Object,
    arm_obj: bpy.types.Object | None,
    depsgraph: bpy.types.Depsgraph,
    prev_mids: np.ndarray | None,
    dt_eff: float,
    *,
    zero_velocity: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate animated capsules ``(K, 10) float32`` in Blender Z-up meters + midpoints ``(K, 3)``."""
    k = len(tracked)
    if k == 0:
        return np.empty((0, 10), dtype=np.float32), np.empty((0, 3), dtype=np.float64)

    arm_eval = arm_obj.evaluated_get(depsgraph) if arm_obj is not None else None
    pose_bones = getattr(getattr(arm_eval, "pose", None), "bones", None) if arm_eval is not None else None
    rest_bones = getattr(getattr(arm_eval, "data", None), "bones", None) if arm_eval is not None else None
    arm_mw = arm_eval.matrix_world if arm_eval is not None else None
    body_eval = body_obj.evaluated_get(depsgraph)
    body_mw = body_eval.matrix_world

    out = np.zeros((k, 10), dtype=np.float32)
    mids = np.zeros((k, 3), dtype=np.float64)
    inv_dt = 1.0 / max(float(dt_eff), 1e-4)

    for i, cap in enumerate(tracked):
        mat: Matrix
        if cap.bone_name and arm_mw is not None:
            pbone = pose_bones.get(cap.bone_name) if pose_bones is not None else None
            if pbone is not None:
                mat = arm_mw @ pbone.matrix
            else:
                rbone = rest_bones.get(cap.bone_name) if rest_bones is not None else None
                mat = (arm_mw @ rbone.matrix_local) if rbone is not None else arm_mw
        else:
            mat = body_mw
        p0 = mat @ Vector(cap.p0_local)
        p1 = mat @ Vector(cap.p1_local)
        # Follow the actual joint head under animated translation/stretch as
        # well as rotation; the fixed bone-local offsets remain a fallback.
        if cap.end_bone_name and arm_mw is not None and pose_bones is not None:
            start_bone = pose_bones.get(cap.bone_name)
            end_bone = pose_bones.get(cap.end_bone_name)
            if start_bone is not None and end_bone is not None:
                a = arm_mw @ start_bone.head
                b = arm_mw @ end_bone.head
                length = (b - a).length
                if math.isfinite(length) and length >= 0.02:
                    delta = b - a
                    p0 = a + delta * cap.joint_start_fraction
                    p1 = a + delta * cap.joint_end_fraction
        out[i, 0:3] = (float(p0.x), float(p0.y), float(p0.z))
        out[i, 3:6] = (float(p1.x), float(p1.y), float(p1.z))
        out[i, 6] = float(cap.radius)
        mid = np.array(
            [0.5 * (p0.x + p1.x), 0.5 * (p0.y + p1.y), 0.5 * (p0.z + p1.z)],
            dtype=np.float64,
        )
        mids[i] = mid
        if not zero_velocity and prev_mids is not None and i < len(prev_mids):
            vel = (mid - prev_mids[i]) * inv_dt
            speed = float(np.linalg.norm(vel))
            if speed > 8.0:
                vel = vel * (8.0 / speed)
            out[i, 7:10] = vel.astype(np.float32)

    return out, mids


# ---------------------------------------------------------------------------
# Shared Tet-Mesh Preparation & Warm Cache (zero scipy inside Blender!)
# ---------------------------------------------------------------------------


_PREPARE_WORKER_CODE = r"""
import json, sys
from pathlib import Path
import numpy as np

runtime_root, raw_npz_path, out_npz_path = sys.argv[1], sys.argv[2], sys.argv[3]
if runtime_root not in sys.path:
    sys.path.insert(0, runtime_root)

from nedo_hybrid.tet_builder import build_soft_body_tets
from nedo_hybrid.live_protocol import (
    MAX_LIVE_MODEL_NPZ_BYTES,
    CapsuleRestDef,
    PreparedLiveCage,
    build_prepared_live_model,
    save_live_model_npz,
)
from nedo_hybrid.safe_npz import (
    DEFAULT_LIVE_MODEL_MAX_MEMBERS,
    DEFAULT_MAX_META_JSON_BYTES,
    open_safe_npz,
)

with open_safe_npz(
    raw_npz_path,
    max_compressed_bytes=MAX_LIVE_MODEL_NPZ_BYTES,
    max_uncompressed_bytes=MAX_LIVE_MODEL_NPZ_BYTES,
    max_members=DEFAULT_LIVE_MODEL_MAX_MEMBERS,
    max_member_bytes={"meta_json": DEFAULT_MAX_META_JSON_BYTES},
) as data:
    meta_arr = np.asarray(data["meta_json"])
    if meta_arr.dtype != np.uint8 or meta_arr.ndim != 1:
        raise ValueError(
            f"'meta_json' must be a 1-D uint8 array, got dtype={meta_arr.dtype}, shape={meta_arr.shape}"
        )
    meta = json.loads(meta_arr.tobytes().decode("utf-8"))
    collider_verts = np.ascontiguousarray(data["collider_verts"], dtype=np.float32)
    collider_faces = np.ascontiguousarray(data["collider_faces"], dtype=np.int64)
    target_verts = np.ascontiguousarray(data["target_verts"], dtype=np.float32)

    cages = []
    for ci, c_meta in enumerate(meta["cages"]):
        cage_verts = np.ascontiguousarray(data[f"cage_{ci}_verts"], dtype=np.float32)
        cage_faces = np.ascontiguousarray(data[f"cage_{ci}_faces"], dtype=np.int64)
        pin_mask = np.ascontiguousarray(data[f"cage_{ci}_pin_mask"], dtype=bool)
        tgt_weights = np.ascontiguousarray(data[f"cage_{ci}_target_weights"], dtype=np.float32)
        tgt_mask = tgt_weights > 0.0
        min_off = float(c_meta.get("min_normal_offset", 0.0035))
        has_proxy = bool(meta.get("has_proxy_collider", True))

        tet_res = None
        last_exc = None
        attempts = [
            {"min_normal_offset": min_off, "max_pin_snap": 0.005, "strict_quality": True},
            {"min_normal_offset": min_off if has_proxy else 0.0, "max_pin_snap": 0.05, "strict_quality": True},
        ]
        for kw in attempts:
            try:
                tet_res = build_soft_body_tets(
                    cage_verts,
                    cage_faces,
                    pin_mask,
                    collider_verts,
                    collider_faces,
                    target_verts,
                    tgt_mask,
                    edge_length_r=float(c_meta.get("edge_length_r", 0.05)),
                    **kw,
                )
                break
            except Exception as exc:
                last_exc = exc
        if tet_res is None:
            raise RuntimeError(f"Tet build failed for cage {c_meta.get('name')!r}: {last_exc}")

        skin_body_ids = np.flatnonzero(tgt_mask).astype(np.int64)
        skin_blend = tgt_weights[skin_body_ids].astype(np.float32)
        up_seq = tuple(float(c) for c in c_meta.get("tissue_up_axis", (0.0, 1.0, 0.0)))
        cages.append(
            PreparedLiveCage(
                name=str(c_meta["name"]),
                vertices=tet_res.vertices,
                tets=tet_res.tets,
                pin_mask=tet_res.pin_mask,
                young_modulus_pa=float(c_meta["young_modulus_pa"]),
                poisson_ratio=float(c_meta["poisson_ratio"]),
                density=float(c_meta["density"]),
                soft_damping=float(c_meta["soft_damping"]),
                gravity_scale=float(c_meta["gravity_scale"]),
                tissue_preset=str(c_meta["tissue_preset"]),
                tissue_surface_softness=float(c_meta["tissue_surface_softness"]),
                tissue_core_firmness=float(c_meta["tissue_core_firmness"]),
                tissue_upper_support=float(c_meta["tissue_upper_support"]),
                tissue_up_axis=(up_seq[0], up_seq[1], up_seq[2]),
                boundary_faces=tet_res.boundary_faces,
                skin_tet_ids=tet_res.skin_tets,
                skin_weights=tet_res.skin_weights,
                skin_body_vert_indices=skin_body_ids,
                skin_blend_weights=skin_blend,
                attachment_body_ids=tet_res.attachment_body_ids,
                attachment_barycentric=tet_res.attachment_barycentric,
                attachment_offsets=tet_res.attachment_offsets,
            )
        )

    capsules_rest = [CapsuleRestDef.from_dict(c) for c in meta.get("capsules_rest", [])]
    model = build_prepared_live_model(
        cages,
        capsules_rest=capsules_rest,
        physics_dt=float(meta.get("physics_dt", 1.0 / 120.0)),
        substeps_per_frame=int(meta.get("substeps_per_frame", 2)),
        iterations=int(meta.get("iterations", 10)),
        max_capsules=max(16, len(capsules_rest)),
        from_blender_zup=False,
    )
    save_live_model_npz(out_npz_path, model)
    print(json.dumps({"ok": True, "num_verts": model.num_verts, "num_tets": model.num_tets, "num_pins": model.num_pins}))
"""


def _mesh_topology_fingerprint(mesh: bpy.types.Mesh) -> tuple[int, int, int, int]:
    """Fast O(1) structural mesh topology fingerprint."""
    return (
        int(len(mesh.vertices)),
        int(len(mesh.edges)),
        int(len(mesh.polygons)),
        int(len(mesh.loops)),
    )


def _mesh_connectivity_hash(mesh: bpy.types.Mesh) -> str:
    """Fast deterministic connectivity digest over edge endpoints, loop vertex indices & polygon loop totals."""
    h = hashlib.blake2b(digest_size=16)
    nv, ne, np_cnt, nl = _mesh_topology_fingerprint(mesh)
    h.update(struct.pack("<4Q", nv, ne, np_cnt, nl))
    if ne > 0:
        edge_v = np.empty(ne * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", edge_v)
        h.update(edge_v.tobytes())
    if nl > 0:
        loop_v = np.empty(nl, dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", loop_v)
        h.update(loop_v.tobytes())
    if np_cnt > 0:
        poly_t = np.empty(np_cnt, dtype=np.int32)
        mesh.polygons.foreach_get("loop_total", poly_t)
        h.update(poly_t.tobytes())
    return h.hexdigest()


def _runtime_builder_digest(runtime_root: Path) -> str:
    """Compute a content digest of runtime tet-builder & live asset manifest for cache isolation."""
    h = hashlib.sha256()
    rel_files = (
        "nedo_hybrid/tet_builder.py",
        "nedo_hybrid/live_protocol.py",
        "nedo_hybrid/live_assets/tiny_nedo_v2_w32.manifest.json",
    )
    for rel in rel_files:
        fp = runtime_root / rel
        h.update(rel.encode("ascii"))
        try:
            h.update(fp.read_bytes())
        except OSError:
            h.update(b"<missing>")
    return h.hexdigest()


def _resolve_live_cache_dir(context: bpy.types.Context, settings) -> Path:
    raw = (getattr(settings, "cache_dir", "") or "").strip()
    if raw and not (raw.startswith("//") and not bpy.data.filepath):
        try:
            root = Path(bpy.path.abspath(raw)).resolve() / "live_preview_cache"
            root.mkdir(parents=True, exist_ok=True)
            return root
        except OSError:
            pass
    try:
        user_raw = getpass.getuser()
    except Exception:
        user_raw = "user"
    user_hash = hashlib.sha256(user_raw.encode("utf-8", errors="replace")).hexdigest()[:12]
    root = Path(tempfile.gettempdir()) / f"nedo_live_preview_cache_{user_hash}"
    if root.exists() and root.is_symlink():
        raise RuntimeError(f"Refusing to use symlinked Live Preview cache directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        try:
            os.chmod(root, 0o700)
        except OSError:
            pass
    return root


def _hash_rest_inputs(
    collider_verts: np.ndarray,
    collider_faces: np.ndarray,
    target_verts: np.ndarray,
    cage_blobs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]],
    *,
    has_proxy_collider: bool,
    iterations: int,
    lame_shift: bool,
    runtime_digest: str,
) -> str:
    h = hashlib.sha256()
    header = (
        f"live_model_schema={_MODEL_CACHE_SCHEMA}|coords={_COORDS_CONVENTION}|"
        f"retry={_TET_RETRY_POLICY}|has_proxy={int(bool(has_proxy_collider))}|"
        f"iterations={int(iterations)}|lame_shift={int(bool(lame_shift))}|"
        f"runtime={runtime_digest}"
    )
    h.update(header.encode("ascii"))
    for arr in (collider_verts, collider_faces, target_verts):
        c = np.ascontiguousarray(arr)
        h.update(str((c.shape, str(c.dtype))).encode("ascii"))
        h.update(c.tobytes())
    h.update(struct.pack("<I", len(cage_blobs)))
    for cname, cv, cf, pm, tw, min_off, edge_r in cage_blobs:
        name_b = str(cname).encode("utf-8")
        h.update(struct.pack("<I", len(name_b)))
        h.update(name_b)
        for arr in (cv, cf, pm, tw):
            c = np.ascontiguousarray(arr)
            h.update(str((c.shape, str(c.dtype))).encode("ascii"))
            h.update(c.tobytes())
        h.update(struct.pack("<dd", float(min_off), float(edge_r)))
    return h.hexdigest()


def _validate_cached_live_model(
    cached: Any,
    *,
    expected_cage_names: list[str],
    n_target_verts: int,
    n_collider_verts: int,
) -> bool:
    """Strictly verify cached ``PreparedLiveModel`` topology and index bounds before reuse."""
    if cached is None or int(getattr(cached, "num_cages", -1)) != len(expected_cage_names):
        return False
    actual_names = [str(getattr(c, "name", "")) for c in getattr(cached, "cages", ())]
    if actual_names != expected_cage_names:
        return False
    for ci, cage in enumerate(cached.cages):
        v0, v1 = cached.cage_vert_slices[ci]
        n_v_cage = int(v1 - v0)
        if cage.skin_body_vert_indices is not None and len(cage.skin_body_vert_indices) > 0:
            s_ids = np.asarray(cage.skin_body_vert_indices, dtype=np.int64)
            if int(s_ids.min()) < 0 or int(s_ids.max()) >= int(n_target_verts):
                return False
            if cage.skin_tet_ids is None or len(cage.skin_tet_ids) != len(s_ids):
                return False
            t_ids = np.asarray(cage.skin_tet_ids, dtype=np.int64)
            if t_ids.ndim != 2 or t_ids.shape[1] != 4 or int(t_ids.min()) < 0 or int(t_ids.max()) >= n_v_cage:
                return False
        if cage.attachment_body_ids is not None and len(cage.attachment_body_ids) > 0:
            a_ids = np.asarray(cage.attachment_body_ids, dtype=np.int64)
            if a_ids.ndim != 2 or a_ids.shape[1] != 3 or int(a_ids.min()) < 0 or int(a_ids.max()) >= int(n_collider_verts):
                return False
    return True


def _atomic_publish_cache_file(src_npz: Path, dst_npz: Path, lp: Any) -> None:
    """Atomically publish validated ``src_npz`` into ``dst_npz`` via exclusive unique temp file."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY

    tmp_path: Path | None = None
    fd = -1
    created_tmp = False
    try:
        for _attempt in range(8):
            cand = dst_npz.parent / f"{dst_npz.stem}_{os.getpid()}_{secrets.token_hex(8)}.tmp.npz"
            try:
                fd = os.open(str(cand), flags, 0o600)
                tmp_path = cand
                created_tmp = True
                break
            except FileExistsError:
                continue
        if not created_tmp or tmp_path is None or fd < 0:
            raise OSError("Failed to allocate unique temporary cache filename after 8 attempts.")

        with os.fdopen(fd, "wb") as out_fh:
            fd = -1
            with open(src_npz, "rb") as in_fh:
                shutil.copyfileobj(in_fh, out_fh, length=1024 * 1024)
            out_fh.flush()
            try:
                os.fsync(out_fh.fileno())
            except OSError:
                pass
        # Validate readable NPZ before replacing canonical cache entry
        lp.load_live_model_npz(tmp_path)
        os.replace(tmp_path, dst_npz)
        created_tmp = False
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if created_tmp and tmp_path is not None:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass


@dataclass
class _SceneLiveBindings:
    body_obj: bpy.types.Object
    collider_obj: bpy.types.Object
    arm_obj: bpy.types.Object | None
    soft_item_indices: list[int]
    cage_obj_names: list[str]
    cage_bindings: list[tuple[int, str, int, int, tuple[int, int, int, int], str]]
    pin_attachment_modes: list[str]
    tracked_capsules: list[_TrackedCapsule]
    model: Any  # PreparedLiveModel
    model_cache_path: Path
    cache_hit: bool
    has_proxy_collider: bool
    body_topo_fp: tuple[int, int, int, int]
    body_conn_hash: str
    collider_topo_fp: tuple[int, int, int, int]
    collider_conn_hash: str
    skin_patches: tuple = ()


def _collect_valid_soft_items(settings) -> tuple[bpy.types.Object, list[tuple[int, Any]]]:
    """Identify primary target body and all valid soft_items strictly belonging to it."""
    configured_body = getattr(settings, "body_object", None)
    if configured_body is not None:
        if configured_body.type != "MESH" or configured_body.data is None or len(configured_body.data.vertices) == 0:
            raise ValueError(
                f"Configured Body Object '{getattr(configured_body, 'name', '')}' is not a valid non-empty MESH."
            )

    valid: list[tuple[int, Any]] = []
    for idx, item in enumerate(settings.soft_items):
        cage = getattr(item, "cage_obj", None)
        if cage is None or cage.type != "MESH" or cage.data is None or len(cage.data.vertices) < 4:
            continue
        tgt = getattr(item, "target_body_obj", None) or configured_body
        if tgt is None or tgt.type != "MESH" or tgt.data is None or len(tgt.data.vertices) == 0:
            continue
        valid.append((idx, item))

    if not valid:
        raise ValueError(
            "Live Preview requires at least one configured Soft-Body Cage "
            "(run 'One-Click Prepare All' or 'Auto-Build Soft Cages' first)."
        )

    if configured_body is not None:
        primary_body = configured_body
        filtered = [
            (idx, it)
            for idx, it in valid
            if (it.target_body_obj or primary_body) == primary_body
        ]
        if not filtered:
            raise ValueError(
                f"No valid Soft-Body Cage targets the configured Body Object '{primary_body.name}'. "
                "Assign matching soft cages or update Body Mesh first."
            )
        return primary_body, filtered

    primary_body = valid[0][1].target_body_obj
    filtered = [(idx, it) for idx, it in valid if it.target_body_obj == primary_body]
    return primary_body, filtered


def _world_aabb(obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray]:
    corners = np.array([obj.matrix_world @ Vector(c) for c in obj.bound_box], dtype=np.float64)
    return corners.min(axis=0), corners.max(axis=0)


def _resolve_verified_proxy_collider(
    settings,
    body_obj: bpy.types.Object,
    arm_obj: bpy.types.Object | None,
    soft_entries: list[tuple[int, Any]] | None = None,
) -> tuple[bpy.types.Object, bool]:
    """Resolve collider object with positive source-body provenance verification for ALL proxies."""
    proxy_obj = getattr(settings, "proxy_collider", None)
    if proxy_obj is None or proxy_obj.type != "MESH" or proxy_obj.data is None or len(proxy_obj.data.vertices) == 0:
        return body_obj, False
    if proxy_obj == body_obj:
        return body_obj, False

    # 1. Negative ownership checks: explicit conflicts always reject immediately
    if "nedo_source_body_name" in proxy_obj:
        src_body_name = str(proxy_obj.get("nedo_source_body_name", "") or "").strip()
        if src_body_name and src_body_name != body_obj.name:
            other_src = bpy.data.objects.get(src_body_name)
            if other_src is not None and other_src != body_obj and other_src.type == "MESH":
                raise ValueError(
                    f"Proxy collider '{proxy_obj.name}' was generated for '{src_body_name}', not '{body_obj.name}'."
                )
    if "nedo_source_body_nverts" in proxy_obj:
        try:
            src_nv = int(proxy_obj["nedo_source_body_nverts"])
            if src_nv > 0 and src_nv != len(body_obj.data.vertices):
                raise ValueError(
                    f"Proxy collider '{proxy_obj.name}' expects source body with {src_nv} verts, "
                    f"but '{body_obj.name}' has {len(body_obj.data.vertices)}."
                )
        except ValueError:
            raise
        except Exception:
            pass
    if "nedo_collider_coverage_nverts" in proxy_obj:
        try:
            cov_nv = int(proxy_obj["nedo_collider_coverage_nverts"])
            if cov_nv > 0 and cov_nv != len(body_obj.data.vertices):
                raise ValueError(
                    f"Proxy collider '{proxy_obj.name}' coverage metadata expects {cov_nv} body verts, "
                    f"but '{body_obj.name}' has {len(body_obj.data.vertices)}."
                )
        except ValueError:
            raise
        except Exception:
            pass

    for mod in getattr(proxy_obj, "modifiers", ()) or ():
        if mod.type == "SURFACE_DEFORM" and getattr(mod, "target", None) is not None and mod.target != body_obj:
            raise ValueError(
                f"Proxy collider '{proxy_obj.name}' is bound via Surface Deform to '{mod.target.name}', "
                f"not '{body_obj.name}'. Regenerate or reassign Proxy Collider for '{body_obj.name}'."
            )

    proxy_arm = _find_body_armature(proxy_obj)
    if arm_obj is not None and proxy_arm is not None and proxy_arm != arm_obj:
        raise ValueError(
            f"Proxy collider '{proxy_obj.name}' is rigged to '{proxy_arm.name}', "
            f"while Body Mesh '{body_obj.name}' uses '{arm_obj.name}'."
        )

    if proxy_obj.name.endswith("_NeDO_Proxy"):
        prefix = proxy_obj.name[: -len("_NeDO_Proxy")]
        if prefix and prefix != body_obj.name:
            other_body = bpy.data.objects.get(prefix)
            if other_body is not None and other_body != body_obj and other_body.type == "MESH":
                raise ValueError(
                    f"Proxy collider '{proxy_obj.name}' belongs to '{other_body.name}', not '{body_obj.name}'."
                )

    # 2. Positive provenance verification for EVERY proxy (including explicitly configured body_object!)
    same_arm = bool(arm_obj is not None and proxy_arm == arm_obj)
    same_sd = any(
        m.type == "SURFACE_DEFORM" and getattr(m, "target", None) == body_obj
        for m in (getattr(proxy_obj, "modifiers", ()) or ())
    )
    same_name = proxy_obj.name == f"{body_obj.name}_NeDO_Proxy"
    same_parent = bool(proxy_obj.parent == body_obj)
    explicit_source_match = (
        str(proxy_obj.get("nedo_source_body_name", "") or "").strip() == body_obj.name
        and (
            "nedo_source_body_nverts" not in proxy_obj
            or int(proxy_obj.get("nedo_source_body_nverts", 0) or 0) == len(body_obj.data.vertices)
        )
    )

    if same_arm or same_sd or same_name or same_parent or (explicit_source_match and arm_obj is None):
        return proxy_obj, True

    # For rigged bodies, an arbitrarily named proxy with NO shared armature, NO Surface Deform targeting body,
    # and NO parent/naming link cannot deform with the character — reject unconditionally!
    if arm_obj is not None:
        raise ValueError(
            f"Proxy collider '{proxy_obj.name}' has no verified binding to rigged Body Mesh '{body_obj.name}' "
            "(missing shared Armature, Surface Deform target, or matching proxy name). Regenerate Proxy Collider."
        )

    # Boneless custom proxy: require positive spatial overlap with body AND every soft cage!
    try:
        b_lo, b_hi = _world_aabb(body_obj)
        p_lo, p_hi = _world_aabb(proxy_obj)
        ov_lo = np.maximum(b_lo, p_lo)
        ov_hi = np.minimum(b_hi, p_hi)
        if np.any(ov_hi <= ov_lo):
            raise ValueError(
                f"Proxy collider '{proxy_obj.name}' does not spatially overlap Body Mesh '{body_obj.name}'."
            )
        if soft_entries:
            margin = 0.15
            for _idx, item in soft_entries:
                c_lo, c_hi = _world_aabb(item.cage_obj)
                if np.any((p_hi + margin) < c_lo) or np.any((p_lo - margin) > c_hi):
                    raise ValueError(
                        f"Proxy collider '{proxy_obj.name}' is spatially detached from soft cage '{item.cage_obj.name}'."
                    )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to verify proxy collider '{proxy_obj.name}' for '{body_obj.name}': {exc}") from exc

    return proxy_obj, True


def _read_soft_item_params_dict(settings, item, up_axis_nedo: tuple[float, float, float]) -> dict[str, Any]:
    return {
        "young_modulus_pa": float(getattr(item, "young_modulus", 5000.0)),
        "poisson_ratio": float(getattr(settings, "global_poisson", 0.42)),
        "density": float(getattr(item, "density", 960.0)),
        "soft_damping": float(getattr(settings, "global_soft_damping", 10.0)),
        "gravity_scale": float(getattr(item, "gravity_scale", 1.0)),
        "tissue_preset": str(getattr(item, "tissue_preset", "UNIFORM") or "UNIFORM").upper(),
        "tissue_surface_softness": float(getattr(item, "tissue_surface_softness", 0.60)),
        "tissue_core_firmness": float(getattr(item, "tissue_core_firmness", 0.55)),
        "tissue_upper_support": float(getattr(item, "tissue_upper_support", 0.35)),
        "tissue_up_axis": [float(c) for c in up_axis_nedo],
    }


def _safe_rna_name(obj: Any, fallback: str = "?") -> str:
    """Read an RNA datablock/modifier name safely even if the underlying Blender struct was invalidated."""
    try:
        return str(getattr(obj, "name", fallback) or fallback)
    except Exception:
        return fallback


def _capture_export_modifier_labels(saved: Any) -> tuple[list[str], list[str]]:
    """Pre-capture modifier and object diagnostic names while RNA references are guaranteed valid."""
    if not saved:
        return [], []
    if isinstance(saved, tuple):
        saved_mods = saved[0] if len(saved) >= 1 else []
        saved_hv = saved[2] if len(saved) >= 3 else []
    else:
        saved_mods, saved_hv = saved, []
    mod_names = [_safe_rna_name(entry[0], f"mod#{idx}") for idx, entry in enumerate(saved_mods or ())]
    obj_names = [_safe_rna_name(entry[0], f"obj#{idx}") for idx, entry in enumerate(saved_hv or ())]
    return mod_names, obj_names


def _resilient_restore_export_modifiers(
    saved: Any,
    *,
    mod_names: list[str] | None = None,
    obj_names: list[str] | None = None,
) -> list[str]:
    """Restore saved export modifiers/drivers/visibility, falling back to per-item isolation on error."""
    errors: list[str] = []
    if not saved:
        return errors
    try:
        restore_modifiers(saved)
        return errors
    except Exception as exc:
        errors.append(f"restore_modifiers: {exc}")

    # Best-effort per-item isolation so one broken RNA item never skips remaining restorations
    if isinstance(saved, tuple):
        saved_mods = saved[0] if len(saved) >= 1 else []
        saved_drivers = saved[1] if len(saved) >= 2 else []
        saved_hv = saved[2] if len(saved) >= 3 else []
    else:
        saved_mods, saved_drivers, saved_hv = saved, [], []
    for idx, (fcurve, prev_mute) in enumerate(saved_drivers or ()):
        try:
            fcurve.mute = prev_mute
        except Exception as exc2:
            errors.append(f"restore_driver(#{idx}): {exc2}")
    for idx, (mod, sv, sr) in enumerate(saved_mods or ()):
        label = (
            mod_names[idx]
            if mod_names is not None and idx < len(mod_names)
            else _safe_rna_name(mod, f"mod#{idx}")
        )
        try:
            mod.show_viewport = sv
            mod.show_render = sr
        except Exception as exc2:
            errors.append(f"restore_modifier({label}): {exc2}")
    for idx, (obj, prev_hv) in enumerate(saved_hv or ()):
        label = (
            obj_names[idx]
            if obj_names is not None and idx < len(obj_names)
            else _safe_rna_name(obj, f"obj#{idx}")
        )
        try:
            obj.hide_viewport = prev_hv
        except Exception as exc2:
            errors.append(f"restore_mod_hide_vp({label}): {exc2}")
    return errors


@dataclass
class _SceneLivePrepSnapshot:
    """Split main-thread scene snapshot + pure-NumPy background payload for model preparation."""

    body_ptr: int
    body_name: str
    body_mesh_ptr: int
    collider_ptr: int
    collider_name: str
    collider_mesh_ptr: int
    arm_ptr: int
    arm_name: str
    arm_data_ptr: int
    soft_item_indices: list[int]
    cage_obj_names: list[str]
    cage_bindings: list[tuple[int, str, int, int, tuple[int, int, int, int], str]]
    pin_attachment_modes: list[str]
    tracked_capsules: list[_TrackedCapsule]
    has_proxy_collider: bool
    body_topo_fp: tuple[int, int, int, int]
    body_conn_hash: str
    collider_topo_fp: tuple[int, int, int, int]
    collider_conn_hash: str
    skin_patches: tuple[Any, ...]
    # Pure-Python / NumPy background payload (ZERO bpy references)
    runtime_root: Path
    cache_path: Path
    cage_arrays: dict[str, np.ndarray]
    cage_metas: list[dict[str, Any]]
    updates_list: list[dict[str, Any]]
    capsules_rest_nedo: list[Any]
    physics_dt: float
    substeps_per_frame: int
    iterations: int
    n_target_verts: int
    n_collider_verts: int


def _snapshot_scene_live_model(
    context: bpy.types.Context,
    settings,
    *,
    runtime_root: Path,
    lp,
    failed_rollbacks_out: list[dict[str, Any]] | None = None,
) -> _SceneLivePrepSnapshot:
    """Stage A (main thread): extract rest cages/body/proxy & compute cache key cleanly."""
    _require_main_thread("_snapshot_scene_live_model")
    scene = context.scene
    view_layer = context.view_layer
    body_obj, soft_entries = _collect_valid_soft_items(settings)
    arm_obj = _find_body_armature(body_obj)
    collider_obj, has_proxy = _resolve_verified_proxy_collider(settings, body_obj, arm_obj, soft_entries)

    objs_to_sanitize: list[bpy.types.Object] = []
    seen_ptrs: set[int] = set()
    for candidate in (body_obj, collider_obj, *(it.cage_obj for _idx, it in soft_entries)):
        if candidate is None:
            continue
        ptr = int(candidate.as_pointer())
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            objs_to_sanitize.append(candidate)
    ensure_object_mode(context, objs_to_sanitize)

    orig_scene_ptr = int(scene.as_pointer())
    orig_scene_name = _safe_rna_name(scene, "Scene")
    orig_vl_ptr = int(view_layer.as_pointer()) if view_layer is not None else 0
    orig_vl_name = _safe_rna_name(view_layer, "") if view_layer is not None else ""
    orig_frame = int(scene.frame_current)
    orig_subframe = float(scene.frame_subframe)
    rest_frame = int(getattr(settings, "frame_start", orig_frame))

    # Temporarily ensure proxy/cages/body are depsgraph-live while sampling rest geometry (transactional try/finally!)
    saved_hide_vp: list[tuple[int, str, bpy.types.Object, bool, list[tuple[int, str, bool]]]] = []
    saved_mods: Any = []
    saved_mod_names: list[str] = []
    saved_mod_obj_names: list[str] = []
    caught_exc: BaseException | None = None
    try:
        for obj in objs_to_sanitize:
            if obj is not None and obj.hide_viewport:
                obj_name_snap = _safe_rna_name(obj)
                layer_hides: list[tuple[int, str, bool]] = []
                for vl in scene.view_layers:
                    if obj.name in vl.objects:
                        layer_hides.append((int(vl.as_pointer()), _safe_rna_name(vl), bool(obj.hide_get(view_layer=vl))))
                saved_hide_vp.append((int(obj.as_pointer()), obj_name_snap, obj, bool(obj.hide_viewport), layer_hides))
                obj.hide_viewport = False
                for vl_ptr, vl_name, _orig_h in layer_hides:
                    vl = _find_view_layer_by_ptr_or_name(scene, vl_ptr, vl_name)
                    if vl is not None and obj.name in vl.objects:
                        obj.hide_set(True, view_layer=vl)

        saved_mods = disable_export_modifiers(objs_to_sanitize)
        saved_mod_names, saved_mod_obj_names = _capture_export_modifier_labels(saved_mods)

        scene.frame_set(rest_frame)
        if view_layer is not None:
            view_layer.update()
        depsgraph = context.evaluated_depsgraph_get()

        collider_v0_nedo, _c_inv, collider_faces = _eval_object_world_nedo(
            collider_obj, depsgraph, require_orig_vert_count=False, extract_tris=True
        )
        assert collider_faces is not None
        undercuts = {i for i, item in soft_entries if item.cage_obj.get("nedo_undercut")}
        skin_patches = []
        target_v0_nedo, _t_inv, _t_faces = _eval_object_world_nedo(
            body_obj, depsgraph, require_orig_vert_count=True, extract_tris=bool(undercuts)
        )
        body_bind_local_bl = _read_mesh_local_coords(body_obj.data) if undercuts else None
        up_axis_list = _derive_spine_up_axis_nedo(body_obj, depsgraph=depsgraph)
        up_axis_nedo = (float(up_axis_list[0]), float(up_axis_list[1]), float(up_axis_list[2]))

        min_normal_offset = float(getattr(settings, "body_contact_radius", 0.002)) + 0.0015
        edge_length_r = 0.065
        cage_arrays: dict[str, np.ndarray] = {
            "collider_verts": collider_v0_nedo.astype(np.float32),
            "collider_faces": collider_faces.astype(np.int64),
            "target_verts": target_v0_nedo.astype(np.float32),
        }
        cage_metas: list[dict[str, Any]] = []
        hash_blobs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]] = []
        all_cage_bl_list: list[np.ndarray] = []
        soft_indices: list[int] = []
        cage_names: list[str] = []
        cage_bindings: list[tuple[int, str, int, int, tuple[int, int, int, int], str]] = []
        pin_modes: list[str] = []

        for ci, (s_idx, item) in enumerate(soft_entries):
            cage_obj = item.cage_obj
            cage_v0_nedo, _inv, cage_faces = _eval_object_world_nedo(
                cage_obj, depsgraph, require_orig_vert_count=True, extract_tris=True
            )
            assert cage_faces is not None
            pin_mask = _extract_vgroup_weights(cage_obj, str(item.pin_vgroup or "")) > 0.0
            if not np.any(pin_mask):
                raise ValueError(
                    f"Soft cage '{cage_obj.name}' pin vertex group '{item.pin_vgroup}' has 0 pinned vertices."
                )
            tgt_weights = _extract_vgroup_weights(body_obj, str(item.target_vgroup or ""))
            if not np.any(tgt_weights > 0.0):
                raise ValueError(
                    f"Target body '{body_obj.name}' vertex group '{item.target_vgroup}' has 0 weighted vertices."
                )

            v070 = export_v070_soft_fields(item, body_obj=body_obj, depsgraph=depsgraph)
            if s_idx in undercuts:
                # The preview interpolates in Blender coordinates. Use the
                # same rest-world patch and animated rim as the offline path.
                active = tgt_weights > 0
                faces, rim = _skin_patch_topology(_t_faces, active)
                if len(faces):
                    assert body_bind_local_bl is not None
                    SkinPatch = _import_skin_patch(runtime_root)
                    ids = np.concatenate([np.flatnonzero(active), rim])
                    axis = _skin_patch_outward_axis_bl(
                        cage_obj["nedo_outward_dir"],
                        body_bind_local_bl[active],
                        target_v0_nedo[active],
                        _t_inv,
                    )
                    patch = SkinPatch(faces, tgt_weights[active], nedo_to_bl(target_v0_nedo[ids]), axis)
                    skin_patches.append((ci, ids, patch))
            cage_arrays[f"cage_{ci}_verts"] = cage_v0_nedo.astype(np.float32)
            cage_arrays[f"cage_{ci}_faces"] = cage_faces.astype(np.int64)
            cage_arrays[f"cage_{ci}_pin_mask"] = pin_mask.astype(bool)
            cage_arrays[f"cage_{ci}_target_weights"] = tgt_weights.astype(np.float32)
            hash_blobs.append((cage_obj.name, cage_v0_nedo, cage_faces, pin_mask, tgt_weights, min_normal_offset, edge_length_r))
            all_cage_bl_list.append(nedo_to_bl(cage_v0_nedo).astype(np.float64))

            cage_metas.append(
                {
                    "name": cage_obj.name,
                    "young_modulus_pa": float(item.young_modulus),
                    "poisson_ratio": float(getattr(settings, "global_poisson", 0.42)),
                    "density": float(item.density),
                    "soft_damping": float(getattr(settings, "global_soft_damping", 10.0)),
                    "gravity_scale": float(getattr(item, "gravity_scale", 1.0)),
                    "tissue_preset": str(v070["tissue_preset"]),
                    "tissue_surface_softness": float(v070["tissue_surface_softness"]),
                    "tissue_core_firmness": float(v070["tissue_core_firmness"]),
                    "tissue_upper_support": float(v070["tissue_upper_support"]),
                    "tissue_up_axis": list(v070["tissue_up_axis"]),
                    "min_normal_offset": float(min_normal_offset),
                    "edge_length_r": float(edge_length_r),
                }
            )
            soft_indices.append(s_idx)
            cage_names.append(cage_obj.name)
            cage_bindings.append(
                (
                    s_idx,
                    cage_obj.name,
                    int(cage_obj.as_pointer()),
                    int(cage_obj.data.as_pointer()),
                    _mesh_topology_fingerprint(cage_obj.data),
                    _mesh_connectivity_hash(cage_obj.data),
                )
            )
            pin_modes.append(str(getattr(item, "pin_attachment_mode", "AUTO") or "AUTO").upper())

        collider_world_bl = nedo_to_bl(collider_v0_nedo).astype(np.float64)
        all_cage_verts_bl = (
            np.concatenate(all_cage_bl_list, axis=0) if all_cage_bl_list else np.empty((0, 3), dtype=np.float64)
        )
        tracked_caps = _auto_fit_body_capsules(
            body_obj,
            arm_obj,
            collider_world_bl,
            all_cage_verts_bl,
            depsgraph=depsgraph,
            max_capsules=10,
        )
        body_topo_fp = _mesh_topology_fingerprint(body_obj.data)
        body_conn_hash = _mesh_connectivity_hash(body_obj.data)
        collider_topo_fp = _mesh_topology_fingerprint(collider_obj.data)
        collider_conn_hash = _mesh_connectivity_hash(collider_obj.data)
    except BaseException as exc:
        caught_exc = exc
        raise
    finally:
        prep_rollback_errors: list[str] = []
        if saved_mods:
            mod_errs = _resilient_restore_export_modifiers(
                saved_mods,
                mod_names=saved_mod_names,
                obj_names=saved_mod_obj_names,
            )
            if mod_errs:
                prep_rollback_errors.extend(mod_errs)
                if failed_rollbacks_out is not None:
                    failed_rollbacks_out.append(
                        {
                            "kind": "mods",
                            "saved_mods": saved_mods,
                            "mod_names": list(saved_mod_names),
                            "obj_names": list(saved_mod_obj_names),
                        }
                    )
        sc_now: bpy.types.Scene | None = None
        try:
            sc_now = _find_scene_by_ptr_or_name(orig_scene_ptr, orig_scene_name)
        except Exception as exc:
            prep_rollback_errors.append(f"lookup_prep_scene({orig_scene_name}): {exc}")

        for obj_ptr, obj_name_snap, obj, orig_vp, layer_hides in reversed(saved_hide_vp):
            obj_failed = False
            target_obj: bpy.types.Object | None = None
            try:
                target_obj = _find_object_by_ptr_or_name(obj_ptr, obj_name_snap)
                if target_obj is None:
                    target_obj = obj
            except Exception as exc:
                obj_failed = True
                prep_rollback_errors.append(f"lookup_prep_visibility({obj_name_snap}): {exc}")

            if target_obj is not None:
                try:
                    target_obj.hide_viewport = orig_vp
                except Exception as exc:
                    obj_failed = True
                    prep_rollback_errors.append(f"restore_prep_hide_viewport({obj_name_snap}): {exc}")
            failed_layers: list[tuple[int, str, bool]] = []
            for vl_ptr, vl_name, orig_h in layer_hides:
                try:
                    vl = _find_view_layer_by_ptr_or_name(sc_now, vl_ptr, vl_name) if sc_now is not None else None
                    if vl is None or target_obj is None:
                        obj_failed = True
                        failed_layers.append((vl_ptr, vl_name, orig_h))
                        prep_rollback_errors.append(
                            f"restore_prep_layer_hide({obj_name_snap}, {vl_name}): target or view_layer missing"
                        )
                    else:
                        cur_obj_name = _safe_rna_name(target_obj, obj_name_snap)
                        if cur_obj_name in vl.objects:
                            target_obj.hide_set(orig_h, view_layer=vl)
                except Exception as exc:
                    obj_failed = True
                    failed_layers.append((vl_ptr, vl_name, orig_h))
                    prep_rollback_errors.append(
                        f"restore_prep_layer_hide({obj_name_snap}, {vl_name}): {exc}"
                    )
            if obj_failed and failed_rollbacks_out is not None:
                failed_rollbacks_out.append(
                    {
                        "kind": "vis",
                        "ptr": obj_ptr,
                        "name": obj_name_snap,
                        "hide_viewport": orig_vp,
                        "layer_hides": failed_layers or list(layer_hides),
                        "scene_ptr": orig_scene_ptr,
                        "scene_name": orig_scene_name,
                    }
                )
        try:
            if sc_now is None:
                raise RuntimeError(f"scene '{orig_scene_name}' (ptr={orig_scene_ptr}) missing")
            sc_now.frame_set(orig_frame, subframe=orig_subframe)
            if orig_vl_ptr:
                vl_now = _find_view_layer_by_ptr_or_name(sc_now, orig_vl_ptr, orig_vl_name)
                if vl_now is None:
                    raise RuntimeError(f"view_layer '{orig_vl_name}' (ptr={orig_vl_ptr}) missing")
                vl_now.update()
        except Exception as exc:
            prep_rollback_errors.append(f"restore_frame({orig_frame}): {exc}")
            if failed_rollbacks_out is not None:
                failed_rollbacks_out.append(
                    {
                        "kind": "frame",
                        "scene_ptr": orig_scene_ptr,
                        "scene_name": orig_scene_name,
                        "view_layer_ptr": orig_vl_ptr,
                        "view_layer_name": orig_vl_name,
                        "frame": orig_frame,
                        "subframe": orig_subframe,
                    }
                )
        if prep_rollback_errors:
            if caught_exc is None:
                raise RuntimeError(f"Live model preparation rollback errors: {'; '.join(prep_rollback_errors)}")
            if isinstance(caught_exc, Exception):
                raise RuntimeError(
                    f"{caught_exc} (preparation rollback errors: {'; '.join(prep_rollback_errors)})"
                ) from caught_exc

    # Bound neural dispatch cost on multi-region previews. Retain the 96 Hz
    # integration rate for pin interpolation during fast motion.
    iterations = 3 if len(soft_entries) >= 4 else 6
    lame_shift = True
    runtime_digest = _runtime_builder_digest(runtime_root)
    rest_hash = _hash_rest_inputs(
        collider_v0_nedo,
        collider_faces,
        target_v0_nedo,
        hash_blobs,
        has_proxy_collider=has_proxy,
        iterations=iterations,
        lame_shift=lame_shift,
        runtime_digest=runtime_digest,
    )
    cache_dir = _resolve_live_cache_dir(context, settings)
    cache_path = cache_dir / f"live_model_{rest_hash}.npz"

    capsules_rest_nedo = [
        lp.CapsuleRestDef(
            name=c.name,
            p0=tuple(float(v) for v in bl_to_nedo(np.asarray(c.p0_rest_bl, dtype=np.float32))),
            p1=tuple(float(v) for v in bl_to_nedo(np.asarray(c.p1_rest_bl, dtype=np.float32))),
            radius=float(c.radius),
            bone_name=c.bone_name,
        )
        for c in tracked_caps
    ]

    fps = max(1.0, float(scene.render.fps) / float(scene.render.fps_base or 1.0))
    physics_dt = 1.0 / 96.0
    substeps_per_frame = max(1, min(6, int(round((1.0 / fps) / physics_dt))))
    updates_list = [
        {"cage_index": ci, **_read_soft_item_params_dict(settings, soft_entries[ci][1], up_axis_nedo)}
        for ci in range(len(soft_entries))
    ]
    return _SceneLivePrepSnapshot(
        body_ptr=int(body_obj.as_pointer()),
        body_name=body_obj.name,
        body_mesh_ptr=int(body_obj.data.as_pointer()),
        collider_ptr=int(collider_obj.as_pointer()),
        collider_name=collider_obj.name,
        collider_mesh_ptr=int(collider_obj.data.as_pointer()),
        arm_ptr=int(arm_obj.as_pointer()) if arm_obj is not None else 0,
        arm_name=arm_obj.name if arm_obj is not None else "",
        arm_data_ptr=int(arm_obj.data.as_pointer()) if arm_obj is not None and arm_obj.data is not None else 0,
        soft_item_indices=soft_indices,
        cage_obj_names=cage_names,
        cage_bindings=cage_bindings,
        pin_attachment_modes=pin_modes,
        tracked_capsules=tracked_caps,
        has_proxy_collider=has_proxy,
        body_topo_fp=body_topo_fp,
        body_conn_hash=body_conn_hash,
        collider_topo_fp=collider_topo_fp,
        collider_conn_hash=collider_conn_hash,
        skin_patches=tuple(skin_patches),
        runtime_root=runtime_root,
        cache_path=cache_path,
        cage_arrays=cage_arrays,
        cage_metas=cage_metas,
        updates_list=updates_list,
        capsules_rest_nedo=capsules_rest_nedo,
        physics_dt=physics_dt,
        substeps_per_frame=substeps_per_frame,
        iterations=iterations,
        n_target_verts=len(target_v0_nedo),
        n_collider_verts=len(collider_v0_nedo),
    )


def _terminate_subprocess_cleanly(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=1.5)
                except Exception:
                    pass
    except Exception:
        pass


def _run_prepare_worker_subprocess(
    worker_python: str,
    runtime_root: Path,
    raw_npz: Path,
    out_npz: Path,
    *,
    env: Mapping[str, str],
    timeout_s: float = 120.0,
    cancel_event: threading.Event | None = None,
    proc_register: Any = None,
) -> tuple[int, str, str]:
    """Run ``_PREPARE_WORKER_CODE`` in a cancellable subprocess with UTF-8 decoding."""
    creationflags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)) if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        [worker_python, "-B", "-c", _PREPARE_WORKER_CODE, str(runtime_root), str(raw_npz), str(out_npz)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=dict(env),
        creationflags=creationflags,
    )
    if proc_register is not None:
        proc_register(proc)
    deadline = time.monotonic() + float(timeout_s)
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                _terminate_subprocess_cleanly(proc)
                raise RuntimeError("Live Preview startup was cancelled during preparation.")
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                _terminate_subprocess_cleanly(proc)
                raise subprocess.TimeoutExpired(proc.args, float(timeout_s))
            try:
                stdout_s, stderr_s = proc.communicate(timeout=min(0.05, rem))
                return int(proc.returncode or 0), stdout_s or "", stderr_s or ""
            except subprocess.TimeoutExpired:
                continue
    finally:
        if proc_register is not None:
            proc_register(None)
        if proc.poll() is None:
            _terminate_subprocess_cleanly(proc)


def _build_live_model_from_snapshot(
    snap: _SceneLivePrepSnapshot,
    *,
    worker_python: str,
    lp,
    cancel_event: threading.Event | None = None,
    proc_register: Any = None,
) -> tuple[Any, bool]:
    """Stage B (thread-safe, zero ``bpy``): hit warm cache or run ``_PREPARE_WORKER_CODE``."""
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Live Preview startup was cancelled during preparation.")

    cache_hit = False
    model = None
    if snap.cache_path.is_file():
        try:
            cached = lp.load_live_model_npz(snap.cache_path)
            if _validate_cached_live_model(
                cached,
                expected_cage_names=snap.cage_obj_names,
                n_target_verts=snap.n_target_verts,
                n_collider_verts=snap.n_collider_verts,
            ):
                lp.recompute_live_model_materials(cached, {"cages": snap.updates_list})
                cached.capsules_rest = list(snap.capsules_rest_nedo)
                cached.max_capsules = max(16, len(snap.capsules_rest_nedo))
                cached.physics_dt = snap.physics_dt
                cached.substeps_per_frame = snap.substeps_per_frame
                cached.iterations = snap.iterations
                model = cached
                cache_hit = True
        except Exception:
            model = None

    if model is None:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Live Preview startup was cancelled during preparation.")
        meta = {
            "schema_version": _MODEL_CACHE_SCHEMA,
            "has_proxy_collider": snap.has_proxy_collider,
            "physics_dt": snap.physics_dt,
            "substeps_per_frame": snap.substeps_per_frame,
            "iterations": snap.iterations,
            "cages": snap.cage_metas,
            "capsules_rest": [c.to_dict() for c in snap.capsules_rest_nedo],
        }
        arrays = dict(snap.cage_arrays)
        arrays["meta_json"] = np.frombuffer(
            json.dumps(meta, separators=(",", ":")).encode("utf-8"), dtype=np.uint8
        )
        tmp_dir = Path(tempfile.mkdtemp(prefix="nedo_live_prep_"))
        try:
            raw_npz = tmp_dir / "raw_rest.npz"
            out_npz = tmp_dir / "prepared_live_model.npz"
            with open(raw_npz, "wb") as fh:
                np.savez(fh, **arrays)

            rc, stdout_s, stderr_s = _run_prepare_worker_subprocess(
                worker_python,
                snap.runtime_root,
                raw_npz,
                out_npz,
                env=lp.build_isolated_worker_env(isolated=True),
                timeout_s=120.0,
                cancel_event=cancel_event,
                proc_register=proc_register,
            )
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Live Preview startup was cancelled during preparation.")
            if rc != 0 or not out_npz.is_file():
                err_tail = (stderr_s or stdout_s or "").strip()[-600:]
                raise RuntimeError(f"Live model preparation failed (rc={rc}): {err_tail}")

            model = lp.load_live_model_npz(out_npz)
            try:
                _atomic_publish_cache_file(out_npz, snap.cache_path, lp)
            except Exception:
                pass
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return model, cache_hit


def _materialize_bindings_from_snapshot(
    snap: _SceneLivePrepSnapshot,
    model: Any,
    cache_hit: bool,
) -> _SceneLiveBindings:
    """Resolve live Blender objects on main thread from a completed ``_SceneLivePrepSnapshot``."""
    _require_main_thread("_materialize_bindings_from_snapshot")
    body_obj = _find_object_by_ptr_or_name(snap.body_ptr, snap.body_name)
    if body_obj is None or body_obj.type != "MESH" or body_obj.data is None or int(body_obj.data.as_pointer()) != snap.body_mesh_ptr:
        raise RuntimeError(f"Source body '{snap.body_name}' changed or was deleted during preparation.")
    collider_obj = _find_object_by_ptr_or_name(snap.collider_ptr, snap.collider_name)
    if collider_obj is None or collider_obj.type != "MESH" or collider_obj.data is None or int(collider_obj.data.as_pointer()) != snap.collider_mesh_ptr:
        raise RuntimeError(f"Collider '{snap.collider_name}' changed or was deleted during preparation.")
    arm_obj = _find_object_by_ptr_or_name(snap.arm_ptr, snap.arm_name) if snap.arm_ptr else None
    if snap.arm_ptr and (arm_obj is None or arm_obj.data is None or int(arm_obj.data.as_pointer()) != snap.arm_data_ptr):
        raise RuntimeError(f"Armature '{snap.arm_name}' changed or was deleted during preparation.")
    return _SceneLiveBindings(
        body_obj=body_obj,
        collider_obj=collider_obj,
        arm_obj=arm_obj,
        soft_item_indices=snap.soft_item_indices,
        cage_obj_names=snap.cage_obj_names,
        cage_bindings=snap.cage_bindings,
        pin_attachment_modes=snap.pin_attachment_modes,
        tracked_capsules=snap.tracked_capsules,
        model=model,
        model_cache_path=snap.cache_path,
        cache_hit=cache_hit,
        has_proxy_collider=snap.has_proxy_collider,
        body_topo_fp=snap.body_topo_fp,
        body_conn_hash=snap.body_conn_hash,
        collider_topo_fp=snap.collider_topo_fp,
        collider_conn_hash=snap.collider_conn_hash,
        skin_patches=snap.skin_patches,
    )


def _prepare_scene_live_model(
    context: bpy.types.Context,
    settings,
    *,
    worker_python: str,
    runtime_root: Path,
    lp,
    failed_rollbacks_out: list[dict[str, Any]] | None = None,
) -> _SceneLiveBindings:
    """Extract rest cages/body/proxy in Blender, hit warm cache or tet-build in worker Python."""
    snap = _snapshot_scene_live_model(
        context,
        settings,
        runtime_root=runtime_root,
        lp=lp,
        failed_rollbacks_out=failed_rollbacks_out,
    )
    model, cache_hit = _build_live_model_from_snapshot(snap, worker_python=worker_python, lp=lp)
    return _materialize_bindings_from_snapshot(snap, model, cache_hit)


# ---------------------------------------------------------------------------
# Ownership Helpers, Persistent Reconciliation & LivePreviewSession
# ---------------------------------------------------------------------------


def _tag_view3d_redraw() -> None:
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for window in wm.windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            if area.type in ("VIEW_3D", "PREFERENCES"):
                area.tag_redraw()


def _is_owned_preview_id(datablock: Any, token: str, expected_kind: str) -> bool:
    if datablock is None or not token:
        return False
    try:
        return (
            PREVIEW_OWNER_PROP in datablock
            and str(datablock.get(PREVIEW_OWNER_PROP, "")) == token
            and str(datablock.get(PREVIEW_KIND_PROP, "")) == expected_kind
        )
    except Exception:
        return False


def _is_any_owned_preview_id(datablock: Any, expected_kind: str) -> bool:
    if datablock is None:
        return False
    try:
        owner = str(datablock.get(PREVIEW_OWNER_PROP, "") or "").strip()
        return bool(owner) and str(datablock.get(PREVIEW_KIND_PROP, "")) == expected_kind
    except Exception:
        return False


def _find_object_by_ptr_or_name(ptr: int, name: str = "") -> bpy.types.Object | None:
    """Resolve an active-session object strictly by RNA pointer (using name only as a fast hint)."""
    if ptr:
        if name:
            cand = bpy.data.objects.get(name)
            if cand is not None and int(cand.as_pointer()) == ptr:
                return cand
        for obj in bpy.data.objects:
            if int(obj.as_pointer()) == ptr:
                return obj
        return None
    return bpy.data.objects.get(name) if name else None


def _find_mesh_by_ptr_or_name(ptr: int, name: str = "") -> bpy.types.Mesh | None:
    """Resolve an active-session mesh strictly by RNA pointer (using name only as a fast hint)."""
    if ptr:
        if name:
            cand = bpy.data.meshes.get(name)
            if cand is not None and int(cand.as_pointer()) == ptr:
                return cand
        for me in bpy.data.meshes:
            if int(me.as_pointer()) == ptr:
                return me
        return None
    return bpy.data.meshes.get(name) if name else None


def _find_scene_by_ptr_or_name(ptr: int, name: str = "") -> bpy.types.Scene | None:
    if ptr:
        if name:
            cand = bpy.data.scenes.get(name)
            if cand is not None and int(cand.as_pointer()) == ptr:
                return cand
        for sc in bpy.data.scenes:
            if int(sc.as_pointer()) == ptr:
                return sc
        return None
    return bpy.data.scenes.get(name) if name else None


def _find_view_layer_by_ptr_or_name(
    scene: bpy.types.Scene | None,
    ptr: int,
    name: str = "",
) -> bpy.types.ViewLayer | None:
    if scene is None:
        return None
    if ptr:
        if name:
            cand = scene.view_layers.get(name)
            if cand is not None and int(cand.as_pointer()) == ptr:
                return cand
        for vl in scene.view_layers:
            if int(vl.as_pointer()) == ptr:
                return vl
        return None
    return scene.view_layers.get(name) if name else None


def _find_owned_preview_object(
    token: str,
    *,
    expected_ptr: int = 0,
    preferred_name: str = "",
) -> bpy.types.Object | None:
    if not token:
        return None
    if expected_ptr:
        cand = _find_object_by_ptr_or_name(expected_ptr, preferred_name)
        return cand if _is_owned_preview_id(cand, token, "object") else None
    if preferred_name:
        cand = bpy.data.objects.get(preferred_name)
        if _is_owned_preview_id(cand, token, "object"):
            return cand
    return None


def _find_owned_preview_mesh(
    token: str,
    *,
    expected_ptr: int = 0,
    preferred_name: str = "",
) -> bpy.types.Mesh | None:
    if not token:
        return None
    if expected_ptr:
        cand = _find_mesh_by_ptr_or_name(expected_ptr, preferred_name)
        return cand if _is_owned_preview_id(cand, token, "mesh") else None
    if preferred_name:
        cand = bpy.data.meshes.get(preferred_name)
        if _is_owned_preview_id(cand, token, "mesh"):
            return cand
    return None


def _strip_preview_owner_props(datablock: Any) -> None:
    """Remove session-ownership custom properties from a user-created duplicate datablock."""
    if datablock is None:
        return
    for prop in _PREVIEW_ID_PROPS:
        try:
            if prop in datablock:
                del datablock[prop]
        except Exception:
            pass


def _strip_duplicate_preview_tags(
    token: str,
    *,
    owned_obj_ptr: int = 0,
    owned_mesh_ptr: int = 0,
) -> int:
    """Strip inherited ownership tags from any user-duplicated copies carrying ``token``."""
    if not token:
        return 0
    stripped = 0
    for obj in list(bpy.data.objects):
        if _is_owned_preview_id(obj, token, "object"):
            try:
                ptr = int(obj.as_pointer())
            except Exception:
                ptr = 0
            if not owned_obj_ptr or ptr != owned_obj_ptr:
                _strip_preview_owner_props(obj)
                stripped += 1
    for me in list(bpy.data.meshes):
        if _is_owned_preview_id(me, token, "mesh"):
            try:
                ptr = int(me.as_pointer())
            except Exception:
                ptr = 0
            if not owned_mesh_ptr or ptr != owned_mesh_ptr:
                _strip_preview_owner_props(me)
                stripped += 1
    return stripped


def _unlink_session_collections_and_remove_obj(
    obj: bpy.types.Object,
    *,
    session_collection_ptrs: list[int] | set[int] | None = None,
    target_scene: bpy.types.Scene | None = None,
) -> tuple[bool, str]:
    """Unlink ``obj`` ONLY from verified session-owned links (pointer or owning scene master collection).

    NEVER unlinks ordinary named collections by name, and removes ``obj`` ONLY when ``obj.users == 0``.
    """
    allowed_ptrs = set(int(p) for p in session_collection_ptrs) if session_collection_ptrs is not None else None
    master_col = target_scene.collection if target_scene is not None else None
    obj_name_snap = _safe_rna_name(obj)
    try:
        for col in list(obj.users_collection):
            should_unlink = False
            if allowed_ptrs is not None:
                should_unlink = int(col.as_pointer()) in allowed_ptrs
            elif master_col is not None:
                should_unlink = col == master_col
            if should_unlink:
                col.objects.unlink(obj)
        if int(obj.users) == 0:
            bpy.data.objects.remove(obj)
            return True, ""
        return False, f"preview object '{obj_name_snap}' still has external references (users={obj.users}); preserved safely."
    except Exception as exc:
        return False, f"remove preview object '{obj_name_snap}': {exc}"


def _apply_restore_meta_dict(meta: Mapping[str, Any]) -> list[str]:
    """Restore body/proxy visibility (explicit view_layer) & muted MESH_CACHE modifiers from persisted metadata."""
    errors: list[str] = []
    sc_name = str(meta.get("scene_name", "") or "")
    scene = bpy.data.scenes.get(sc_name) if sc_name else None

    body_name = str(meta.get("body_name", "") or "")
    if body_name:
        b_obj = bpy.data.objects.get(body_name)
        if b_obj is not None:
            try:
                if "body_hide_viewport" in meta:
                    b_obj.hide_viewport = bool(meta["body_hide_viewport"])
                if "body_hide_render" in meta:
                    b_obj.hide_render = bool(meta["body_hide_render"])
                for entry in meta.get("body_layer_hides", []) or []:
                    vl_name = str(entry[-2]) if len(entry) >= 2 else ""
                    orig_h = bool(entry[-1]) if len(entry) >= 2 else False
                    vl = scene.view_layers.get(vl_name) if scene is not None else None
                    if vl is not None and b_obj.name in vl.objects:
                        b_obj.hide_set(orig_h, view_layer=vl)
                    elif scene is None:
                        for sc in bpy.data.scenes:
                            vl2 = sc.view_layers.get(vl_name)
                            if vl2 is not None and b_obj.name in vl2.objects:
                                b_obj.hide_set(orig_h, view_layer=vl2)
                                break
            except Exception as exc:
                errors.append(f"restore body visibility '{body_name}': {exc}")

            for m_name, orig_show in meta.get("soft_cache_mods", []) or []:
                mod = b_obj.modifiers.get(str(m_name))
                if mod is not None:
                    try:
                        mod.show_viewport = bool(orig_show)
                    except Exception as exc:
                        errors.append(f"restore modifier '{m_name}': {exc}")

    proxy_vis = meta.get("proxy_vis")
    if isinstance(proxy_vis, Mapping):
        px_name = str(proxy_vis.get("name", "") or "")
        px = bpy.data.objects.get(px_name) if px_name else None
        if px is not None:
            try:
                px.hide_viewport = bool(proxy_vis.get("hide_viewport", False))
                for entry in proxy_vis.get("layer_hides", []) or []:
                    vl_name = str(entry[-2]) if len(entry) >= 2 else ""
                    orig_h = bool(entry[-1]) if len(entry) >= 2 else False
                    vl = scene.view_layers.get(vl_name) if scene is not None else None
                    if vl is not None and px.name in vl.objects:
                        px.hide_set(orig_h, view_layer=vl)
            except Exception as exc:
                errors.append(f"restore proxy visibility '{px_name}': {exc}")

    return errors


def _parse_preview_restore_meta(obj: Any) -> dict[str, Any] | None:
    if obj is None:
        return None
    try:
        raw_meta = obj.get(PREVIEW_RESTORE_PROP, "")
        if not raw_meta:
            return None
        pm = json.loads(str(raw_meta))
        return pm if isinstance(pm, dict) else None
    except Exception:
        return None


def _meta_matches_scope(meta: Mapping[str, Any], expected_scene: str, expected_tok: str) -> bool:
    """Verify persisted restore metadata correlates strictly with ``(expected_scene, expected_tok)``."""
    m_tok = str(meta.get("owner_token", "") or "")
    m_sc = str(meta.get("scene_name", "") or "")
    return bool(expected_scene and expected_tok and m_sc == expected_scene and m_tok == expected_tok)


def _reconcile_persisted_preview_datablocks(
    scene: bpy.types.Scene | None = None,
    *,
    trigger: str = "reconcile",
) -> int:
    """Remove ONLY C-level ID*-verified session-owned preview datablocks resurrected by undo/redo/load.

    Security invariants (B1 & M01):
    - Deletion requires an exact persisted Scene ID* reference (`sc[PREVIEW_SCENE_OBJ_REF_PROP] == obj`),
      matching `sc[PREVIEW_SCENE_TOKEN_PROP] == tok`, exact `orig_name`, singleton token group, and
      unlinking ONLY `sc.collection` (immutable Scene master collection, NEVER ordinary collections by name).
    - Surviving user duplicates (including linked copies renamed to `_NeDO_LivePreview_*` after the
      original disappears) have no valid Scene ID* reference and are ALWAYS preserved safely.
    - Restoration metadata is accepted ONLY after verifying object ownership and `(scene_name, owner_token)`
      correlation, and collected ahead of the duplicate-group deletion veto so legitimate duplicate groups
      still restore body visibility safely.
    - One-shot `_last_undo_restore_meta` fallback is tracked and suppressed strictly by `(scene_name, owner_token)`
      (never suppressed by unrelated scenes or tokens) and consumed at most once.
    """
    if threading.current_thread() is not threading.main_thread():
        return 0
    if trigger in ("load_post", "redo_post"):
        _SESSION._last_undo_restore_meta = None
    if _SESSION.state != STATE_IDLE or _SESSION._pending_cleanup:
        try:
            _SESSION.stop(reason=trigger)
        except Exception:
            pass

    removed = 0
    removed_keys: set[tuple[str, str]] = set()
    collected_restore_keys: set[tuple[str, str]] = set()
    restore_metas: list[dict[str, Any]] = []
    reconcile_errors: list[str] = []
    active_scene_names: set[str] = {
        sc.name
        for sc in list(bpy.data.scenes)
        if bool(getattr(getattr(sc, "nedo_settings", None), "live_preview_active", False))
    }
    scene_tokens_before: dict[str, str] = {
        sc.name: str(sc.get(PREVIEW_SCENE_TOKEN_PROP, "") or "")
        for sc in list(bpy.data.scenes)
        if PREVIEW_SCENE_TOKEN_PROP in sc
    }

    # Index ownership-tagged objects & meshes by token for duplicate-group detection
    objs_by_token: dict[str, list[bpy.types.Object]] = {}
    for obj in list(bpy.data.objects):
        if _is_any_owned_preview_id(obj, "object"):
            tok = str(obj.get(PREVIEW_OWNER_PROP, ""))
            objs_by_token.setdefault(tok, []).append(obj)

    meshes_by_token: dict[str, list[bpy.types.Mesh]] = {}
    for me in list(bpy.data.meshes):
        if _is_any_owned_preview_id(me, "mesh"):
            tok = str(me.get(PREVIEW_OWNER_PROP, ""))
            meshes_by_token.setdefault(tok, []).append(me)

    verified_tokens: set[str] = set()
    rejected_obj_ptrs: set[int] = set()

    # Drive persistent cleanup strictly from persisted Scene ID* references (fail-closed B1!)
    for sc in list(bpy.data.scenes):
        sc_tok = str(sc.get(PREVIEW_SCENE_TOKEN_PROP, "") or "")
        has_ref_prop = PREVIEW_SCENE_OBJ_REF_PROP in sc
        ref_obj = sc.get(PREVIEW_SCENE_OBJ_REF_PROP) if has_ref_prop else None

        if not sc_tok and not has_ref_prop:
            continue

        if not isinstance(ref_obj, bpy.types.Object) or not sc_tok:
            # Original preview object already disappeared (ID* remapped to None) or metadata incomplete:
            # NEVER delete surviving unverified objects; clear stale None ref cleanly and report.
            if has_ref_prop and ref_obj is None:
                try:
                    del sc[PREVIEW_SCENE_OBJ_REF_PROP]
                except Exception:
                    pass
                if PREVIEW_SCENE_TOKEN_PROP in sc:
                    try:
                        del sc[PREVIEW_SCENE_TOKEN_PROP]
                    except Exception:
                        pass
                if sc_tok and sc_tok in objs_by_token:
                    reconcile_errors.append(
                        f"unverified surviving preview-tagged object(s) for token {sc_tok[:8]}... without live Scene ID* ref; preserved safely."
                    )
            continue

        # M01: Verify referenced object ownership AND restore metadata correlation BEFORE marking token verified
        # or accepting any restoration payload; record rejected object pointers so they can never re-enter below!
        if not _is_owned_preview_id(ref_obj, sc_tok, "object"):
            rejected_obj_ptrs.add(int(ref_obj.as_pointer()))
            reconcile_errors.append(
                f"preview object '{_safe_rna_name(ref_obj)}' ownership tag mismatch; preserved safely."
            )
            continue

        parsed_meta = _parse_preview_restore_meta(ref_obj)
        if parsed_meta is None or not _meta_matches_scope(parsed_meta, sc.name, sc_tok):
            rejected_obj_ptrs.add(int(ref_obj.as_pointer()))
            reconcile_errors.append(
                f"preview object '{_safe_rna_name(ref_obj)}' restore metadata missing or scene/token mismatch; skipped restore and deletion."
            )
            continue

        verified_tokens.add(sc_tok)
        sc_key = (sc.name, sc_tok)
        if sc_key not in collected_restore_keys:
            restore_metas.append(parsed_meta)
            collected_restore_keys.add(sc_key)

        group = objs_by_token.get(sc_tok, [])
        if len(group) > 1:
            reconcile_errors.append(
                f"ambiguous duplicate-token preview objects ({len(group)} objects for token {sc_tok[:8]}...); preserved safely."
            )
            continue

        orig_name = str(ref_obj.get(PREVIEW_ORIG_NAME_PROP, "") or "")
        expected_name = orig_name or (str(parsed_meta.get("preview_obj_name", "")) if parsed_meta else "")
        if not expected_name or ref_obj.name != expected_name:
            reconcile_errors.append(
                f"preview object '{_safe_rna_name(ref_obj)}' name differs from recorded provenance '{expected_name}'; preserved safely."
            )
            continue

        # Identify original mesh directly through the ID*-verified object BEFORE object removal
        expected_mesh_name = str(parsed_meta.get("preview_mesh_name", "")) if parsed_meta else ""
        verified_mesh: bpy.types.Mesh | None = None
        if isinstance(ref_obj.data, bpy.types.Mesh) and _is_owned_preview_id(ref_obj.data, sc_tok, "mesh"):
            me_cand = ref_obj.data
            me_orig = str(me_cand.get(PREVIEW_ORIG_NAME_PROP, "") or "") or expected_mesh_name
            mgroup = meshes_by_token.get(sc_tok, [])
            if len(mgroup) == 1 and me_orig and me_cand.name == me_orig:
                verified_mesh = me_cand
            else:
                reconcile_errors.append(
                    f"preview mesh '{_safe_rna_name(me_cand)}' provenance ambiguous for token {sc_tok[:8]}...; preserved safely."
                )
        elif expected_mesh_name and ref_obj.data is not None:
            reconcile_errors.append(
                f"preview object '{ref_obj.name}' mesh provenance mismatch; preserved safely."
            )
            continue

        # Release Scene ID* ref temporarily to test whether ref_obj has zero external users after master-col unlink
        try:
            del sc[PREVIEW_SCENE_OBJ_REF_PROP]
        except Exception as exc:
            reconcile_errors.append(f"release scene preview ref on '{sc.name}': {exc}")
            continue

        ok_rm, err_rm = _unlink_session_collections_and_remove_obj(
            ref_obj,
            target_scene=sc,
        )
        if ok_rm:
            removed += 1
            removed_keys.add((sc.name, sc_tok))
            if PREVIEW_SCENE_TOKEN_PROP in sc:
                try:
                    del sc[PREVIEW_SCENE_TOKEN_PROP]
                except Exception:
                    pass
            if verified_mesh is not None:
                if int(verified_mesh.users) == 0:
                    try:
                        bpy.data.meshes.remove(verified_mesh)
                        removed += 1
                    except Exception as exc:
                        reconcile_errors.append(f"remove preview mesh '{_safe_rna_name(verified_mesh)}': {exc}")
                else:
                    reconcile_errors.append(
                        f"preview mesh '{_safe_rna_name(verified_mesh)}' still has external users (users={verified_mesh.users}); preserved safely."
                    )
        else:
            # Preserve exact ID* ref on scene so future cleanup retry still has verified provenance
            try:
                sc[PREVIEW_SCENE_OBJ_REF_PROP] = ref_obj
            except Exception:
                pass
            if err_rm:
                reconcile_errors.append(err_rm)

    # Any tagged objects without a matching Scene ID* reference are NEVER deleted (fail closed!)
    for tok, group in objs_by_token.items():
        if tok in verified_tokens:
            continue
        if len(group) > 1:
            reconcile_errors.append(
                f"ambiguous duplicate-token preview objects ({len(group)} objects for token {tok[:8]}...) without Scene ID* ref; preserved safely."
            )
        # Safe visibility recovery for unverified tagged objects ONLY if their recorded (scene_name, owner_token)
        # strictly correlates with an active scene and has not already been collected.
        for obj in group:
            if int(obj.as_pointer()) in rejected_obj_ptrs:
                continue
            pm = _parse_preview_restore_meta(obj)
            if pm is None:
                continue
            pm_sc = str(pm.get("scene_name", "") or "")
            if not _meta_matches_scope(pm, pm_sc, tok):
                continue
            sc_tok_prev = scene_tokens_before.get(pm_sc, "")
            pm_key = (pm_sc, tok)
            if (
                pm_sc in active_scene_names
                and (not sc_tok_prev or sc_tok_prev == tok)
                and pm_key not in collected_restore_keys
            ):
                restore_metas.append(pm)
                collected_restore_keys.add(pm_key)
                break

    # M01: Consume _last_undo_restore_meta AT MOST ONCE on the initiating undo_post, tracked and suppressed
    # strictly by (scene_name, owner_token) — NEVER suppressed by unrelated Scene B metadata or triggered by unrelated tokens!
    if trigger == "undo_post":
        fallback_meta = _SESSION._last_undo_restore_meta
        _SESSION._last_undo_restore_meta = None
        if fallback_meta is not None:
            fb_tok = str(fallback_meta.get("owner_token", "") or "")
            fb_sc_name = str(fallback_meta.get("scene_name", "") or "")
            fb_key = (fb_sc_name, fb_tok)
            if fb_sc_name and fb_tok and fb_key not in collected_restore_keys:
                fb_sc_tok = scene_tokens_before.get(fb_sc_name, "")
                pair_matched = fb_key in removed_keys or fb_sc_tok == fb_tok
                scene_matched = fb_sc_name in active_scene_names and (not fb_sc_tok or fb_sc_tok == fb_tok)
                if pair_matched or scene_matched:
                    restore_metas.append(dict(fallback_meta))
                    collected_restore_keys.add(fb_key)

    for meta in restore_metas:
        reconcile_errors.extend(_apply_restore_meta_dict(meta))

    if reconcile_errors:
        _SESSION._last_cleanup_errors = list(reconcile_errors)

    if _SESSION.state == STATE_IDLE:
        for sc in list(bpy.data.scenes):
            st = getattr(sc, "nedo_settings", None)
            if st is None:
                continue
            if hasattr(st, "live_preview_active") and bool(st.live_preview_active):
                st.live_preview_active = False
            if hasattr(st, "live_preview_state") and str(st.live_preview_state) != STATE_IDLE:
                st.live_preview_state = STATE_IDLE

    if trigger == "undo_post" and (removed > 0 or _SESSION.undo_pre_triggered):
        _SESSION.undo_post_swept = True
    elif trigger == "redo_post" and removed > 0:
        _SESSION.redo_post_swept = True
    return removed


@bpy.app.handlers.persistent
def _on_persistent_undo_post(*args: Any) -> None:
    scene = args[0] if args and isinstance(args[0], bpy.types.Scene) else None
    _reconcile_persisted_preview_datablocks(scene, trigger="undo_post")


@bpy.app.handlers.persistent
def _on_persistent_redo_post(*args: Any) -> None:
    scene = args[0] if args and isinstance(args[0], bpy.types.Scene) else None
    _reconcile_persisted_preview_datablocks(scene, trigger="redo_post")


@bpy.app.handlers.persistent
def _on_persistent_load_post(*_args: Any) -> None:
    cancel_live_preview_env_check()
    _reconcile_persisted_preview_datablocks(None, trigger="load_post")


def register_live_preview_persistent_handlers() -> None:
    """Install addon-lifetime reconciliation handlers for repeated undo/redo/load safety."""
    if _on_persistent_undo_post not in bpy.app.handlers.undo_post:
        bpy.app.handlers.undo_post.append(_on_persistent_undo_post)
    if hasattr(bpy.app.handlers, "redo_post") and _on_persistent_redo_post not in bpy.app.handlers.redo_post:
        bpy.app.handlers.redo_post.append(_on_persistent_redo_post)
    if _on_persistent_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_persistent_load_post)


def unregister_live_preview_persistent_handlers() -> None:
    """Remove addon-lifetime reconciliation handlers cleanly on addon unregister."""
    cancel_live_preview_env_check()
    _SESSION._last_undo_restore_meta = None
    for hlist, fn in (
        (bpy.app.handlers.undo_post, _on_persistent_undo_post),
        (getattr(bpy.app.handlers, "redo_post", []), _on_persistent_redo_post),
        (bpy.app.handlers.load_post, _on_persistent_load_post),
    ):
        while fn in hlist:
            hlist.remove(fn)


class LivePreviewSession:
    """Active Blender Live Viewport Preview session with strict lifecycle & zero-pollution teardown.

    State machine: ``IDLE -> PREPARING -> RUNNING <-> PAUSED -> STOPPING -> IDLE``.
    """

    def __init__(self) -> None:
        self.state: str = STATE_IDLE
        self.session_generation: int = 0
        self._session_token: str = ""
        self._in_tick: bool = False
        self._preparing_guard: bool = False
        self._prep_lock = threading.Lock()
        self._prep_cancel_event: threading.Event | None = None
        self._prep_proc: subprocess.Popen | None = None
        self._prep_timer: Any = None
        self._prep_result: dict[str, Any] | None = None
        self._pending_cleanup: bool = False
        self._last_cleanup_errors: list[str] = []
        self._last_undo_restore_meta: dict[str, Any] | None = None

        self.stop_reason: str = ""
        self.last_error: str = ""
        self.backend_used: str = ""
        self.adapter_name: str = ""
        self.worker_python: str = ""
        self.cache_hit: bool = False

        # Scene & object bindings (validated via exact RNA pointers & topology/connectivity fingerprints)
        self.scene_name: str = ""
        self._scene_ptr: int = 0
        self._view_layer_name: str = ""
        self._configured_body_ptr: int = 0
        self._configured_proxy_ptr: int = 0
        self._soft_items_count: int = 0
        self._soft_items_signature: list[tuple[int, int, str, str]] = []
        self._pending_prep_restores: list[dict[str, Any]] = []
        self.body_name: str = ""
        self._body_obj_ptr: int = 0
        self._body_mesh_ptr: int = 0
        self._body_topo_fp: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._body_conn_hash: str = ""
        self.collider_name: str = ""
        self._collider_obj_ptr: int = 0
        self._collider_mesh_ptr: int = 0
        self._collider_topo_fp: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._collider_conn_hash: str = ""
        self.arm_name: str = ""
        self._arm_obj_ptr: int = 0
        self._arm_data_ptr: int = 0
        self.cage_names: list[str] = []
        self._cage_bindings: list[tuple[int, str, int, int, tuple[int, int, int, int], str]] = []
        self.soft_item_indices: list[int] = []
        self.pin_attachment_modes: list[str] = []
        self._last_global_pin_mode: str = "OFF"
        self._pending_pin_mode_reset: tuple[list[str], str] | None = None
        self.n_body_verts: int = 0
        self.n_collider_verts: int = 0

        # Temporary preview object & transactional restoration snapshots (None == not mutated)
        self.preview_obj_name: str = ""
        self.preview_mesh_name: str = ""
        self._preview_obj_ptr: int = 0
        self._preview_mesh_ptr: int = 0
        self._preview_conn_hash: str = ""
        self._preview_collection_names: list[str] = []
        self._preview_collection_ptrs: list[int] = []
        self._topology_check_needed: bool = False
        self._body_vis_snapshot: dict[str, Any] | None = None
        self._orig_proxy_vis: dict[str, Any] | None = None
        self._saved_soft_cache_mods: list[tuple[int, str, bool]] = []

        # Packed skinning & capsule data
        self._lp: Any = None
        self.model: Any = None
        self.client: Any = None
        self.shm_name: str = ""
        self._tracked_capsules: list[_TrackedCapsule] = []
        self._prev_capsule_mids: np.ndarray | None = None
        self._prev_capsules_nedo: np.ndarray | None = None
        self._owner_window_ptr: int = 0
        self._sample_frame: int | None = None
        self._sample_local_bl: np.ndarray | None = None
        self._sample_body_mw: Any = None
        self._pending_playback_present: bool = False
        self.last_tick_ms: float = 0.0

        self._packed_skin_body_ids: np.ndarray = np.empty(0, dtype=np.int64)
        self._packed_skin_tet_ids: np.ndarray = np.empty((0, 4), dtype=np.int64)
        self._packed_skin_weights: np.ndarray = np.empty((0, 4), dtype=np.float32)
        self._packed_skin_blend: np.ndarray = np.empty(0, dtype=np.float32)
        self._skin_patches = []
        self._skin_has_overlap: bool = False

        # Preallocated flat buffers for zero-churn main-thread updates
        self._body_buf_flat: np.ndarray = np.empty(0, dtype=np.float32)
        self._collider_buf_flat: np.ndarray = np.empty(0, dtype=np.float32)
        self._out_coords: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._last_cage_delta_bl: np.ndarray | None = None
        self._last_frame: Any = None

        # M5 optional viewport-only normal transport. No imports or scratch
        # allocations on the original default-off path.
        self._m5_adapter: Any = None
        self._m5_last_positions: np.ndarray | None = None
        self._m5_display_revision: int = 0
        self._m5_last_accepted_seq: int = -1
        self._m5_normals_diag: dict[str, Any] = {"state": "OFF"}

        # Clock, sequence barrier, dirty flags, & hot-parameter snapshots
        self.frame_dirty: bool = True
        self.pose_dirty: bool = True
        self._applying_preview: bool = False
        self._last_frame_index: int | None = None
        self._was_animation_playing: bool = False
        self._min_accepted_seq: int = 0
        self._last_pose_mono: float = 0.0
        self._sim_time: float = 0.0
        self._last_sent_pins_nedo: np.ndarray | None = None
        self._last_param_snapshots: list[tuple[Any, ...]] = []
        self._up_axis_nedo: tuple[float, float, float] = (0.0, 1.0, 0.0)
        self._fps_ema: float = 0.0
        self._last_present_mono: float = 0.0

        # Handler & diagnostic telemetry
        self._handlers_installed: bool = False
        self.dg_total_callbacks: int = 0
        self.dg_filtered_preview_self: int = 0
        self.dg_suppressed_reentrant: int = 0
        self.dg_source_triggers: int = 0
        self.fc_triggers: int = 0
        self.frames_sent: int = 0
        self.frames_received: int = 0
        self.hot_param_updates_sent: int = 0
        self.reset_jumps_sent: int = 0
        self.undo_pre_triggered: bool = False
        self.undo_post_swept: bool = False
        self.redo_post_swept: bool = False
        self.render_pre_triggered: bool = False
        self.save_pre_triggered: bool = False
        self.crash_detected: bool = False

    def _get_scene(self) -> bpy.types.Scene | None:
        return _find_scene_by_ptr_or_name(self._scene_ptr, self.scene_name)

    def _get_settings(self):
        sc = self._get_scene()
        return getattr(sc, "nedo_settings", None) if sc is not None else None

    def _get_body(self) -> bpy.types.Object | None:
        return _find_object_by_ptr_or_name(self._body_obj_ptr, self.body_name)

    def _get_collider(self) -> bpy.types.Object | None:
        return _find_object_by_ptr_or_name(self._collider_obj_ptr, self.collider_name)

    def _get_arm(self) -> bpy.types.Object | None:
        if not self._arm_obj_ptr and not self.arm_name:
            return None
        return _find_object_by_ptr_or_name(self._arm_obj_ptr, self.arm_name)

    def _get_preview_obj(self) -> bpy.types.Object | None:
        return _find_owned_preview_object(
            self._session_token,
            expected_ptr=self._preview_obj_ptr,
            preferred_name=self.preview_obj_name,
        )

    def _build_restore_meta(self) -> dict[str, Any]:
        body_now = self._get_body()
        scene_now = self._get_scene()
        meta: dict[str, Any] = {
            "owner_token": self._session_token,
            "scene_name": scene_now.name if scene_now is not None else self.scene_name,
            "body_name": body_now.name if body_now is not None else self.body_name,
            "preview_obj_name": self.preview_obj_name,
            "preview_mesh_name": self.preview_mesh_name,
            "linked_collections": list(self._preview_collection_names),
            "soft_cache_mods": [[str(m), bool(s)] for _ptr, m, s in self._saved_soft_cache_mods],
            "proxy_vis": None,
        }
        if self._orig_proxy_vis is not None:
            px_now = _find_object_by_ptr_or_name(int(self._orig_proxy_vis.get("ptr", 0)), str(self._orig_proxy_vis.get("name", "")))
            meta["proxy_vis"] = {
                "name": px_now.name if px_now is not None else str(self._orig_proxy_vis.get("name", "")),
                "hide_viewport": bool(self._orig_proxy_vis.get("hide_viewport", False)),
                "layer_hides": [
                    [str(entry[1]), bool(entry[2])] for entry in self._orig_proxy_vis.get("layer_hides", [])
                ],
            }
        if self._body_vis_snapshot is not None:
            meta["body_hide_viewport"] = bool(self._body_vis_snapshot["hide_viewport"])
            meta["body_hide_render"] = bool(self._body_vis_snapshot["hide_render"])
            meta["body_layer_hides"] = [
                [str(entry[1]), bool(entry[2])] for entry in self._body_vis_snapshot.get("layer_hides", [])
            ]
        return meta

    def _sync_scene_ui_props(
        self,
        *,
        status: str | None = None,
        fps: float | None = None,
        worker_ms: float | None = None,
        min_j: float | None = None,
        param_rev: int | None = None,
    ) -> None:
        try:
            settings = self._get_settings()
            if settings is None:
                return
            if hasattr(settings, "live_preview_active"):
                settings.live_preview_active = self.state in (STATE_PREPARING, STATE_RUNNING, STATE_PAUSED)
            if hasattr(settings, "live_preview_state"):
                settings.live_preview_state = self.state
            if status is not None and hasattr(settings, "live_preview_status"):
                settings.live_preview_status = str(status)[:220]
            if fps is not None and hasattr(settings, "live_preview_fps"):
                settings.live_preview_fps = float(max(0.0, fps))
            if worker_ms is not None and hasattr(settings, "live_preview_worker_ms"):
                settings.live_preview_worker_ms = float(max(0.0, worker_ms))
            if min_j is not None and hasattr(settings, "live_preview_min_j"):
                settings.live_preview_min_j = float(min_j) if math.isfinite(min_j) else 0.0
            if param_rev is not None and hasattr(settings, "live_preview_param_rev"):
                settings.live_preview_param_rev = int(max(0, param_rev))
        except Exception:
            pass

    # --- Lightweight App Handlers (NEVER block on GPU or mutate bpy.data during draw/eval!) ---

    def _on_frame_change_post(self, scene: bpy.types.Scene, _depsgraph: Any = None) -> None:
        if self._preparing_guard or self.state != STATE_RUNNING:
            return
        if self._scene_ptr and scene is not None and int(scene.as_pointer()) != self._scene_ptr:
            return
        self.fc_triggers += 1
        self.frame_dirty = True
        self.pose_dirty = True

    def _on_depsgraph_update_post(self, scene: bpy.types.Scene, depsgraph: bpy.types.Depsgraph) -> None:
        if self._preparing_guard or self.state != STATE_RUNNING:
            return
        if self._scene_ptr and scene is not None and int(scene.as_pointer()) != self._scene_ptr:
            return
        self.dg_total_callbacks += 1
        if self._applying_preview or self._in_tick:
            self.dg_suppressed_reentrant += 1
            return

        preview_obj = self._get_preview_obj()
        preview_mesh = preview_obj.data if preview_obj is not None else None
        ignored_ids = {obj for obj in (preview_obj, preview_mesh) if obj is not None}
        ignored_ptrs = {p for p in (self._preview_obj_ptr, self._preview_mesh_ptr) if p}
        for obj in ignored_ids:
            try:
                ignored_ptrs.add(int(obj.as_pointer()))
            except Exception:
                pass

        body_obj = self._get_body()
        collider_obj = self._get_collider()
        arm_obj = self._get_arm()
        tracked_sources = {
            obj
            for obj in (
                body_obj,
                (body_obj.data if body_obj is not None else None),
                collider_obj,
                (collider_obj.data if collider_obj is not None else None),
                arm_obj,
                (arm_obj.data if arm_obj is not None else None),
            )
            if obj is not None
        }
        for _s_idx, cname, cptr, _cmptr, _ctopo, _cconn in self._cage_bindings:
            cobj = _find_object_by_ptr_or_name(cptr, cname)
            if cobj is not None:
                tracked_sources.add(cobj)
                if cobj.data is not None:
                    tracked_sources.add(cobj.data)

        saw_preview_only = False
        saw_source = False
        for upd in depsgraph.updates:
            orig_id = getattr(upd.id, "original", upd.id)
            ptr = 0
            try:
                ptr = int(orig_id.as_pointer())
            except Exception:
                ptr = 0
            if orig_id in ignored_ids or (ptr and ptr in ignored_ptrs):
                saw_preview_only = True
                continue
            if orig_id in tracked_sources:
                saw_source = True

        if saw_source:
            self.dg_source_triggers += 1
            self.pose_dirty = True
            self._topology_check_needed = True
        elif saw_preview_only:
            self.dg_filtered_preview_self += 1
            self._topology_check_needed = True

    def _on_undo_pre(self, *_args: Any) -> None:
        self.undo_pre_triggered = True
        self._last_undo_restore_meta = self._build_restore_meta()
        # Ensure persistent undo_post/redo_post reconciliation is active even in isolated test imports
        register_live_preview_persistent_handlers()
        self.stop(reason="undo_pre")

    def _on_load_pre(self, *_args: Any) -> None:
        self._last_undo_restore_meta = None
        self.stop(reason="load_pre")

    def _on_save_pre(self, *_args: Any) -> None:
        self.save_pre_triggered = True
        self.stop(reason="save_pre")

    def _on_render_pre(self, *_args: Any) -> None:
        self.render_pre_triggered = True
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Cannot safely tear down NeDO Live Preview from a non-main render thread.")
        res = self.stop(reason="render_pre")
        if not res.get("ok", False):
            raise RuntimeError(f"NeDO Live Preview failed to clean up before render: {res.get('cleanup_errors')}")

    def _register_handlers(self) -> None:
        if self._handlers_installed:
            return
        register_live_preview_persistent_handlers()
        bpy.app.handlers.frame_change_post.append(self._on_frame_change_post)
        bpy.app.handlers.depsgraph_update_post.append(self._on_depsgraph_update_post)
        bpy.app.handlers.undo_pre.append(self._on_undo_pre)
        bpy.app.handlers.load_pre.append(self._on_load_pre)
        bpy.app.handlers.render_pre.append(self._on_render_pre)
        bpy.app.handlers.save_pre.append(self._on_save_pre)
        self._handlers_installed = True

    def _unregister_handlers(self) -> None:
        for hlist, fn in (
            (bpy.app.handlers.frame_change_post, self._on_frame_change_post),
            (bpy.app.handlers.depsgraph_update_post, self._on_depsgraph_update_post),
            (bpy.app.handlers.undo_pre, self._on_undo_pre),
            (bpy.app.handlers.load_pre, self._on_load_pre),
            (bpy.app.handlers.render_pre, self._on_render_pre),
            (bpy.app.handlers.save_pre, self._on_save_pre),
        ):
            while fn in hlist:
                hlist.remove(fn)
        self._handlers_installed = False

    # --- Skinning & Parameter Snapshot Helpers ---

    def _pack_skinning_maps(self) -> None:
        body_id_parts: list[np.ndarray] = []
        tet_id_parts: list[np.ndarray] = []
        w_parts: list[np.ndarray] = []
        blend_parts: list[np.ndarray] = []

        for ci, cage in enumerate(self.model.cages):
            if (
                cage.skin_tet_ids is None
                or cage.skin_weights is None
                or cage.skin_body_vert_indices is None
                or len(cage.skin_body_vert_indices) == 0
            ):
                continue
            v0, _v1 = self.model.cage_vert_slices[ci]
            body_ids = np.asarray(cage.skin_body_vert_indices, dtype=np.int64)
            tet_ids = np.asarray(cage.skin_tet_ids, dtype=np.int64) + int(v0)
            weights = np.asarray(cage.skin_weights, dtype=np.float32)
            if cage.skin_blend_weights is not None and len(cage.skin_blend_weights) == len(body_ids):
                blend = np.asarray(cage.skin_blend_weights, dtype=np.float32)
            else:
                blend = np.ones(len(body_ids), dtype=np.float32)
            body_id_parts.append(body_ids)
            tet_id_parts.append(tet_ids)
            w_parts.append(weights)
            blend_parts.append(blend)

        if body_id_parts:
            all_ids = np.ascontiguousarray(np.concatenate(body_id_parts, axis=0), dtype=np.int64)
            all_tets = np.ascontiguousarray(np.concatenate(tet_id_parts, axis=0), dtype=np.int64)
            all_w = np.ascontiguousarray(np.concatenate(w_parts, axis=0), dtype=np.float32)
            all_blend = np.ascontiguousarray(np.concatenate(blend_parts, axis=0), dtype=np.float32)
            unique_ids, _counts = np.unique(all_ids, return_counts=True)
            self._skin_has_overlap = bool(len(unique_ids) < len(all_ids))
            if self._skin_has_overlap:
                # Normalize overlapping blend weights so sum <= 1.0 per body vertex
                w_sum = np.zeros(self.n_body_verts, dtype=np.float32)
                np.add.at(w_sum, all_ids, all_blend)
                scale = np.where(w_sum[all_ids] > 1.0, 1.0 / np.maximum(w_sum[all_ids], 1e-6), 1.0)
                all_blend = (all_blend * scale).astype(np.float32)
            self._packed_skin_body_ids = all_ids
            self._packed_skin_tet_ids = all_tets
            self._packed_skin_weights = all_w
            self._packed_skin_blend = all_blend
        else:
            self._packed_skin_body_ids = np.empty(0, dtype=np.int64)
            self._packed_skin_tet_ids = np.empty((0, 4), dtype=np.int64)
            self._packed_skin_weights = np.empty((0, 4), dtype=np.float32)
            self._packed_skin_blend = np.empty(0, dtype=np.float32)
            self._skin_has_overlap = False

    @staticmethod
    def _snapshot_soft_items_signature(settings) -> list[tuple[int, int, str, str]]:
        return [
            (
                int(it.cage_obj.as_pointer()) if getattr(it, "cage_obj", None) is not None else 0,
                int(it.target_body_obj.as_pointer()) if getattr(it, "target_body_obj", None) is not None else 0,
                str(getattr(it, "pin_vgroup", "") or ""),
                str(getattr(it, "target_vgroup", "") or ""),
            )
            for it in settings.soft_items
        ]

    def _has_pin_mode_change(self, settings) -> bool:
        if settings is None:
            return False
        global_pin_mode = str(getattr(settings, "pin_mode", "OFF") or "OFF").upper()
        if global_pin_mode != self._last_global_pin_mode:
            return True
        for ci, s_idx in enumerate(self.soft_item_indices):
            if not (0 <= s_idx < len(settings.soft_items)):
                continue
            prev_mode = self.pin_attachment_modes[ci] if ci < len(self.pin_attachment_modes) else "AUTO"
            cur_mode = str(getattr(settings.soft_items[s_idx], "pin_attachment_mode", "AUTO") or "AUTO").upper()
            if cur_mode != prev_mode:
                return True
        return False

    _HOT_PARAM_SNAPSHOT_KEYS: tuple[str, ...] = (
        "young_modulus_pa",
        "density",
        "gravity_scale",
        "tissue_preset",
        "tissue_surface_softness",
        "tissue_core_firmness",
        "tissue_upper_support",
        "soft_damping",
        "poisson_ratio",
    )

    def _capture_param_snapshots(self, settings) -> list[tuple[Any, ...]]:
        snaps: list[tuple[Any, ...]] = []
        g_damp = round(float(getattr(settings, "global_soft_damping", 10.0)), 4)
        g_pois = round(float(getattr(settings, "global_poisson", 0.42)), 5)
        for s_idx in self.soft_item_indices:
            if not (0 <= s_idx < len(settings.soft_items)):
                snaps.append(())
                continue
            it = settings.soft_items[s_idx]
            snaps.append(
                (
                    round(float(getattr(it, "young_modulus", 5000.0)), 2),
                    round(float(getattr(it, "density", 960.0)), 2),
                    round(float(getattr(it, "gravity_scale", 1.0)), 4),
                    str(getattr(it, "tissue_preset", "UNIFORM") or "UNIFORM").upper(),
                    round(float(getattr(it, "tissue_surface_softness", 0.60)), 4),
                    round(float(getattr(it, "tissue_core_firmness", 0.55)), 4),
                    round(float(getattr(it, "tissue_upper_support", 0.35)), 4),
                    g_damp,
                    g_pois,
                )
            )
        return snaps

    def _sync_hot_params_if_changed(self, settings) -> bool:
        if self.client is None or settings is None:
            return False
        cur_snaps = self._capture_param_snapshots(settings)
        if cur_snaps == self._last_param_snapshots:
            return False

        patches: list[dict[str, Any]] = []
        for ci, s_idx in enumerate(self.soft_item_indices):
            if not (0 <= s_idx < len(settings.soft_items)):
                continue
            cur = cur_snaps[ci]
            prev = self._last_param_snapshots[ci] if ci < len(self._last_param_snapshots) else ()
            if cur == prev:
                continue
            it = settings.soft_items[s_idx]
            full_params = _read_soft_item_params_dict(settings, it, self._up_axis_nedo)
            p: dict[str, Any] = {"cage_index": ci}
            if len(prev) == len(cur) == len(self._HOT_PARAM_SNAPSHOT_KEYS):
                for key, cur_val, prev_val in zip(self._HOT_PARAM_SNAPSHOT_KEYS, cur, prev):
                    if cur_val != prev_val:
                        p[key] = full_params[key]
            else:
                for key in self._HOT_PARAM_SNAPSHOT_KEYS:
                    p[key] = full_params[key]
            if len(p) > 1:
                patches.append(p)

        if not patches:
            self._last_param_snapshots = cur_snaps
            return False

        self.client.update_params({"cages": patches}, wait_ack=False)
        self._last_param_snapshots = cur_snaps
        self.hot_param_updates_sent += 1
        self.pose_dirty = True
        self._sync_scene_ui_props(param_rev=self.hot_param_updates_sent)
        _tag_view3d_redraw()
        return True

    def _set_m5_normals_status(self, report: dict[str, Any]) -> None:
        self._m5_normals_diag = dict(report)
        settings = self._get_settings()
        if settings is not None and hasattr(settings, "live_preview_normals_status"):
            state = str(report.get("state", "OFF"))
            text = "M5 " + state
            if report.get("reason"):
                text += ": " + str(report["reason"])
            if report.get("elapsedMs") is not None:
                text += f" ({float(report['elapsedMs']):.2f} ms)"
            settings.live_preview_normals_status = text if state != "OFF" else ""

    def _init_m5_normals(self, body_obj, preview_obj, settings) -> None:
        if not bool(getattr(settings, "live_preview_transport_normals", False)):
            return
        started = time.perf_counter()
        try:
            from .preview_normal_adapter import PreviewNormalAdapter
            self._assert_safe_preview_write(body_obj, self._get_collider(), preview_obj)
            target = np.zeros(self.n_body_verts, dtype=bool)
            ids = self._packed_skin_body_ids[self._packed_skin_blend > 0]
            if len(ids) == 0 or np.any(ids < 0) or np.any(ids >= len(target)):
                raise ValueError("no valid positive skin-blend target")
            target[ids] = True
            def owned(mesh):
                self._assert_safe_preview_write(body_obj, self._get_collider(), preview_obj)
                return int(mesh.as_pointer()) == int(preview_obj.data.as_pointer())
            adapter = PreviewNormalAdapter(
                preview_obj.data, target, ownership_check=owned, enabled=True,
                max_target_fans=M5_NORMAL_MAX_FANS,
            )
            self._m5_adapter = adapter
            elapsed = (time.perf_counter()-started)*1000.0
            if elapsed > M5_NORMAL_SETUP_BUDGET_MS:
                self._disable_m5_normals(preview_obj.data, "full target setup budget exceeded",
                    {"setupMs": elapsed, "targetFans": adapter.target_fan_count,
                     "setupBudgetMs": M5_NORMAL_SETUP_BUDGET_MS})
                return
            self._set_m5_normals_status({"state": "WAITING_ACCEPTED_FRAME", "setupMs": elapsed,
                "targetFans": adapter.target_fan_count, "frameBudgetMs": M5_NORMAL_DISPLAY_BUDGET_MS})
        except _PreviewOwnershipViolationError:
            raise
        except Exception as exc:
            if self._m5_adapter is not None:
                self._disable_m5_normals(preview_obj.data, str(exc))
            else:
                self._set_m5_normals_status({"state": "LEGACY_FALLBACK", "reason": str(exc),
                    "setupMs": (time.perf_counter()-started)*1000.0})

    def _disable_m5_normals(self, mesh, reason, detail=None) -> None:
        adapter = self._m5_adapter
        report = dict(detail or {})
        if adapter is not None:
            # No stale prior transported normal is left on a new pose.
            # If exact full-target rollback fails, normal display cannot
            # safely continue; caller handles the existing stop lifecycle.
            adapter.restore_baseline(mesh)
            report["legacyEncodingRestored"] = True
            adapter.close()
        self._m5_adapter = None
        self._m5_last_positions = None
        report.update(state="LEGACY_FALLBACK", reason=str(reason))
        self._set_m5_normals_status(report)

    def _present_m5_normals(self, mesh) -> None:
        adapter = self._m5_adapter
        if adapter is None:
            return
        settings = self._get_settings()
        if settings is None or not bool(getattr(settings, "live_preview_transport_normals", False)):
            self._disable_m5_normals(mesh, "option disabled")
            return
        started = time.perf_counter()
        frame = self._last_frame
        accepted = int(frame.seq) if frame is not None else None
        if accepted is None or accepted < self._min_accepted_seq:
            if self._m5_last_positions is not None:
                adapter.restore_baseline(mesh)
                self._m5_last_positions = None
            self._set_m5_normals_status({"state": "WAITING_ACCEPTED_FRAME", "acceptedSolverSeq": None,
                "targetFans": adapter.target_fan_count, "legacyEncodingRestored": True})
            return
        if accepted < self._m5_last_accepted_seq:
            self._disable_m5_normals(mesh, "stale accepted solver sequence", {"acceptedSolverSeq": accepted})
            return
        self._m5_last_accepted_seq = accepted
        self._m5_display_revision += 1
        if self._m5_last_positions is not None and np.array_equal(self._out_coords,self._m5_last_positions):
            report = dict(self._m5_normals_diag)
            report.update(state="UNCHANGED_DISPLAY", displayRevision=self._m5_display_revision,
                          acceptedSolverSeq=accepted, sceneGenId=self.session_generation)
            self._set_m5_normals_status(report)
            return
        try:
            report = adapter.apply_display(mesh, display_revision=self._m5_display_revision,
                accepted_solver_seq=accepted, scene_gen_id=self.session_generation)
        except _PreviewOwnershipViolationError:
            raise
        except Exception as exc:
            self._disable_m5_normals(mesh, str(exc), {"acceptedSolverSeq": accepted,
                "displayRevision": self._m5_display_revision})
            return
        self._m5_last_positions = self._out_coords.copy()
        elapsed = (time.perf_counter()-started)*1000.0
        report["elapsedMs"] = elapsed
        report["frameBudgetMs"] = M5_NORMAL_DISPLAY_BUDGET_MS
        report["targetFans"] = adapter.target_fan_count
        if report.get("error"):
            self._disable_m5_normals(mesh, report["error"], report)
        elif elapsed > M5_NORMAL_DISPLAY_BUDGET_MS:
            self._disable_m5_normals(mesh, "full target display budget exceeded", report)
        else:
            report["state"] = ("PARTIAL_VALID_FANS" if report.get("applied") else "FANS_REJECTED") if report.get("failedFans") else "ACTIVE"
            self._set_m5_normals_status(report)

    def _release_runtime_buffers(self) -> None:
        self.model = None
        self._tracked_capsules = []
        self._prev_capsule_mids = None
        self._prev_capsules_nedo = None
        self._owner_window_ptr = 0
        self._sample_frame = None
        self._sample_local_bl = None
        self._sample_body_mw = None
        self._pending_playback_present = False
        self._packed_skin_body_ids = np.empty(0, dtype=np.int64)
        self._packed_skin_tet_ids = np.empty((0, 4), dtype=np.int64)
        self._packed_skin_weights = np.empty((0, 4), dtype=np.float32)
        self._packed_skin_blend = np.empty(0, dtype=np.float32)
        self._skin_patches = []
        self._skin_has_overlap = False
        self._body_buf_flat = np.empty(0, dtype=np.float32)
        self._collider_buf_flat = np.empty(0, dtype=np.float32)
        self._out_coords = np.empty((0, 3), dtype=np.float32)
        self._last_cage_delta_bl = None
        self._last_frame = None
        self._last_sent_pins_nedo = None
        self._last_param_snapshots = []
        self.shm_name = ""

    # --- Startup & Teardown ---

    def _cancel_async_prep(self) -> None:
        with self._prep_lock:
            ev = self._prep_cancel_event
            proc = self._prep_proc
            timer_fn = self._prep_timer
            self._prep_cancel_event = None
            self._prep_proc = None
            self._prep_timer = None
            self._prep_result = None
        if ev is not None:
            ev.set()
        if timer_fn is not None:
            try:
                if bpy.app.timers.is_registered(timer_fn):
                    bpy.app.timers.unregister(timer_fn)
            except Exception:
                pass
        if proc is not None:
            _terminate_subprocess_cleanly(proc)

    def _reset_for_start(self, context: bpy.types.Context) -> tuple[bpy.types.Scene, Any, int]:
        if self._pending_cleanup:
            retry = self.stop(reason="retry_cleanup_before_start")
            if not retry.get("ok", False):
                raise RuntimeError(f"Previous Live Preview cleanup is incomplete: {retry.get('cleanup_errors')}")
        if self.state != STATE_IDLE:
            raise RuntimeError(f"Live Preview is already active (state={self.state}). Stop it first.")

        scene = context.scene
        settings = scene.nedo_settings
        if bool(getattr(settings, "is_running", False)):
            raise RuntimeError("Cannot start Live Preview while an offline NeDO Bake job is running.")

        self.session_generation += 1
        my_gen = self.session_generation
        self._session_token = secrets.token_hex(16)
        self._last_undo_restore_meta = None
        self.state = STATE_PREPARING
        self.scene_name = scene.name
        self._scene_ptr = int(scene.as_pointer())
        self._view_layer_name = context.view_layer.name if context.view_layer is not None else ""

        # Reset all nullable per-start bindings & restoration snapshots BEFORE any mutation
        self._configured_body_ptr = int(settings.body_object.as_pointer()) if settings.body_object is not None else 0
        self._configured_proxy_ptr = int(settings.proxy_collider.as_pointer()) if settings.proxy_collider is not None else 0
        self._soft_items_count = len(settings.soft_items)
        self._soft_items_signature = self._snapshot_soft_items_signature(settings)
        self._pending_prep_restores = []
        self.body_name = ""
        self._body_obj_ptr = 0
        self._body_mesh_ptr = 0
        self._body_topo_fp = (0, 0, 0, 0)
        self._body_conn_hash = ""
        self.collider_name = ""
        self._collider_obj_ptr = 0
        self._collider_mesh_ptr = 0
        self._collider_topo_fp = (0, 0, 0, 0)
        self._collider_conn_hash = ""
        self.arm_name = ""
        self._arm_obj_ptr = 0
        self._arm_data_ptr = 0
        self.cage_names = []
        self._cage_bindings = []
        self.soft_item_indices = []
        self.pin_attachment_modes = []
        self._last_global_pin_mode = str(getattr(settings, "pin_mode", "OFF") or "OFF").upper()
        self._pending_pin_mode_reset = None
        self.preview_obj_name = ""
        self.preview_mesh_name = ""
        self._preview_obj_ptr = 0
        self._preview_mesh_ptr = 0
        self._preview_conn_hash = ""
        self._preview_collection_names = []
        self._preview_collection_ptrs = []
        self._topology_check_needed = False
        self._body_vis_snapshot = None
        self._orig_proxy_vis = None
        self._saved_soft_cache_mods = []
        self._m5_last_positions = None
        self._m5_display_revision = 0
        self._m5_last_accepted_seq = -1
        self._set_m5_normals_status({"state": "OFF"})
        self._min_accepted_seq = 0
        win0 = getattr(context, "window", None)
        try:
            self._owner_window_ptr = int(win0.as_pointer()) if win0 is not None else 0
        except Exception:
            self._owner_window_ptr = 0
        self._sample_frame = None
        self._sample_local_bl = None
        self._sample_body_mw = None
        self._pending_playback_present = False
        self._was_animation_playing = self._resolve_is_animation_playing(context)

        self.stop_reason = ""
        self.last_error = ""
        self.crash_detected = False
        self.undo_pre_triggered = False
        self.undo_post_swept = False
        self.redo_post_swept = False
        self.render_pre_triggered = False
        self.save_pre_triggered = False
        self.dg_total_callbacks = 0
        self.dg_filtered_preview_self = 0
        self.dg_suppressed_reentrant = 0
        self.dg_source_triggers = 0
        self.fc_triggers = 0
        self.frames_sent = 0
        self.frames_received = 0
        self.hot_param_updates_sent = 0
        self.reset_jumps_sent = 0
        self._sync_scene_ui_props(
            status="Preparing live preview...",
            fps=0.0,
            worker_ms=0.0,
            min_j=1.0,
            param_rev=0,
        )
        return scene, settings, my_gen

    def _finish_start_from_bindings(
        self,
        context: bpy.types.Context,
        scene: bpy.types.Scene,
        settings: Any,
        bindings: _SceneLiveBindings,
        *,
        lp: Any,
        runtime_root: Path,
        eff_backend: str,
        py_exe: str,
        my_gen: int,
    ) -> dict[str, Any]:
        """Stage C (main thread): spawn worker, mount preview mesh, hide body, transition to RUNNING."""
        def _assert_still_preparing() -> None:
            if self.state != STATE_PREPARING or self.session_generation != my_gen:
                raise RuntimeError("Live Preview startup was cancelled during preparation.")

        _assert_still_preparing()
        body_obj = bindings.body_obj
        collider_obj = bindings.collider_obj
        self.body_name = body_obj.name
        self._body_obj_ptr = int(body_obj.as_pointer())
        self._body_mesh_ptr = int(body_obj.data.as_pointer())
        self._body_topo_fp = bindings.body_topo_fp
        self._body_conn_hash = bindings.body_conn_hash
        self.collider_name = collider_obj.name
        self._collider_obj_ptr = int(collider_obj.as_pointer())
        self._collider_mesh_ptr = int(collider_obj.data.as_pointer())
        self._collider_topo_fp = bindings.collider_topo_fp
        self._collider_conn_hash = bindings.collider_conn_hash
        self.arm_name = bindings.arm_obj.name if bindings.arm_obj is not None else ""
        self._arm_obj_ptr = int(bindings.arm_obj.as_pointer()) if bindings.arm_obj is not None else 0
        self._arm_data_ptr = (
            int(bindings.arm_obj.data.as_pointer())
            if bindings.arm_obj is not None and bindings.arm_obj.data is not None
            else 0
        )
        self.cage_names = list(bindings.cage_obj_names)
        self._cage_bindings = list(bindings.cage_bindings)
        self.soft_item_indices = list(bindings.soft_item_indices)
        self.pin_attachment_modes = list(bindings.pin_attachment_modes)
        self._tracked_capsules = list(bindings.tracked_capsules)
        self._prev_capsule_mids = None
        self.model = bindings.model
        self.cache_hit = bindings.cache_hit
        self.n_body_verts = len(body_obj.data.vertices)
        self.n_collider_verts = len(collider_obj.data.vertices)
        self._up_axis_nedo = tuple(self.model.cages[0].tissue_up_axis) if self.model.cages else (0.0, 1.0, 0.0)

        self._body_buf_flat = np.empty(self.n_body_verts * 3, dtype=np.float32)
        self._collider_buf_flat = np.empty(self.n_collider_verts * 3, dtype=np.float32)
        self._out_coords = np.empty((self.n_body_verts, 3), dtype=np.float32)
        self._last_cage_delta_bl = None
        self._last_frame = None
        self._pack_skinning_maps()
        offset = 0
        patches = {ci: (ids, patch) for ci, ids, patch in getattr(bindings, "skin_patches", ())}
        for ci, cage in enumerate(self.model.cages):
            if cage.skin_body_vert_indices is None or cage.skin_tet_ids is None or cage.skin_weights is None:
                continue
            end = offset + len(cage.skin_body_vert_indices)
            if ci in patches:
                ids, patch = patches[ci]
                if not np.array_equal(ids[:len(patch.weights)], self._packed_skin_body_ids[offset:end]):
                    raise ValueError("Skin patch does not match prepared live model")
                self._skin_patches.append((slice(offset, end), ids, patch))
            offset = end

        # Spawn resident external GPU (or mock) worker via LivePreviewClient (assign BEFORE start() for rollback!)
        worker_script = runtime_root / "worker" / "live_preview_worker.py"
        client = lp.LivePreviewClient(
            self.model,
            worker_python=py_exe,
            worker_script=worker_script,
            backend=eff_backend,
            startup_timeout_s=25.0,
            isolated_env=True,
        )
        self.client = client
        init_info = client.start()
        _assert_still_preparing()
        self.shm_name = str(client.shm_name or "")
        self.backend_used = str(init_info.get("backend", eff_backend))
        self.adapter_name = str(init_info.get("adapter", ""))

        # Create independent ownership-tagged preview mesh & object WITHOUT touching any pre-existing user objects!
        preview_mesh = body_obj.data.copy()
        preview_mesh.name = f"{PREVIEW_MESH_PREFIX}{body_obj.name}"
        preview_mesh[PREVIEW_OWNER_PROP] = self._session_token
        preview_mesh[PREVIEW_KIND_PROP] = "mesh"
        preview_mesh[PREVIEW_ORIG_NAME_PROP] = preview_mesh.name
        self.preview_mesh_name = preview_mesh.name
        self._preview_mesh_ptr = int(preview_mesh.as_pointer())
        self._preview_conn_hash = _mesh_connectivity_hash(preview_mesh)
        if preview_mesh.shape_keys is not None:
            preview_mesh.shape_keys.animation_data_clear()

        preview_obj = bpy.data.objects.new(f"{PREVIEW_OBJ_PREFIX}{body_obj.name}", preview_mesh)
        preview_obj[PREVIEW_OWNER_PROP] = self._session_token
        preview_obj[PREVIEW_KIND_PROP] = "object"
        preview_obj[PREVIEW_ORIG_NAME_PROP] = preview_obj.name
        preview_obj[PREVIEW_BODY_PROP] = body_obj.name
        preview_obj[PREVIEW_SCENE_PROP] = scene.name
        self.preview_obj_name = preview_obj.name
        self._preview_obj_ptr = int(preview_obj.as_pointer())

        # Preserve object-linked material overrides without duplicating material datablocks
        for src_slot, dst_slot in zip(body_obj.material_slots, preview_obj.material_slots):
            if src_slot.link == "OBJECT":
                dst_slot.link = "OBJECT"
                dst_slot.material = src_slot.material

        # Strip shape keys ONLY on the temporary preview mesh so foreach_set is never overridden
        if preview_mesh.shape_keys is not None:
            for kb in list(preview_mesh.shape_keys.key_blocks)[::-1]:
                preview_obj.shape_key_remove(kb)

        preview_obj.hide_render = True
        preview_obj.hide_select = True
        preview_obj.matrix_world = body_obj.matrix_world.copy()

        # B1: Link preview_obj ONLY to the immutable Scene master collection (NEVER ordinary named user
        # collections) and anchor a C-level Scene ID* pointer so persistent reconcile can never mistake a
        # renamed user duplicate or replacement collection for session-owned data!
        scene.collection.objects.link(preview_obj)
        self._preview_collection_names = [scene.collection.name]
        self._preview_collection_ptrs = [int(scene.collection.as_pointer())]
        scene[PREVIEW_SCENE_OBJ_REF_PROP] = preview_obj
        scene[PREVIEW_SCENE_TOKEN_PROP] = self._session_token
        self._init_m5_normals(body_obj, preview_obj, settings)

        # Temporarily mute any existing baked NeDO_SoftBody* MESH_CACHE modifiers on body_obj
        self._saved_soft_cache_mods = []
        for mod in body_obj.modifiers:
            if mod.type == "MESH_CACHE" and mod.name.startswith("NeDO_SoftBody") and mod.show_viewport:
                self._saved_soft_cache_mods.append((int(mod.as_pointer()), mod.name, bool(mod.show_viewport)))
                mod.show_viewport = False

        # Ensure proxy_collider stays depsgraph-live via eye-icon if it was monitor-hidden (explicit view_layer ptr!)
        self._orig_proxy_vis = None
        if collider_obj != body_obj and collider_obj.hide_viewport:
            px_layers: list[tuple[int, str, bool]] = []
            for vl in scene.view_layers:
                if collider_obj.name in vl.objects:
                    px_layers.append((int(vl.as_pointer()), vl.name, bool(collider_obj.hide_get(view_layer=vl))))
            self._orig_proxy_vis = {
                "ptr": self._collider_obj_ptr,
                "name": collider_obj.name,
                "hide_viewport": bool(collider_obj.hide_viewport),
                "layer_hides": px_layers,
            }
            collider_obj.hide_viewport = False
            for vl_ptr, vl_name, _orig_h in px_layers:
                vl = _find_view_layer_by_ptr_or_name(scene, vl_ptr, vl_name)
                if vl is not None and collider_obj.name in vl.objects:
                    collider_obj.hide_set(True, view_layer=vl)

        # Capture original body visibility across all view layers (with RNA pointers!) BEFORE mutating!
        body_layers: list[tuple[int, str, bool]] = []
        for vl in scene.view_layers:
            if body_obj.name in vl.objects:
                body_layers.append((int(vl.as_pointer()), vl.name, bool(body_obj.hide_get(view_layer=vl))))
        self._body_vis_snapshot = {
            "ptr": self._body_obj_ptr,
            "name": body_obj.name,
            "hide_viewport": bool(body_obj.hide_viewport),
            "hide_render": bool(body_obj.hide_render),
            "layer_hides": body_layers,
        }
        # Persist restoration snapshot on owned preview object for undo/redo/load reconciliation
        preview_obj[PREVIEW_RESTORE_PROP] = json.dumps(self._build_restore_meta(), separators=(",", ":"))

        # Hide original body strictly via Eye-icon hide_set(True, view_layer=vl), NEVER hide_viewport=True!
        if body_obj.hide_viewport:
            body_obj.hide_viewport = False
        for vl_ptr, vl_name, _orig_h in body_layers:
            vl = _find_view_layer_by_ptr_or_name(scene, vl_ptr, vl_name)
            if vl is not None and body_obj.name in vl.objects:
                body_obj.hide_set(True, view_layer=vl)

        # Initialize clock & parameter snapshots
        self._last_frame_index = None
        self._last_pose_mono = time.perf_counter()
        self._last_present_mono = self._last_pose_mono
        self._sim_time = 0.0
        self._last_sent_pins_nedo = None
        self._fps_ema = 0.0
        self._last_param_snapshots = self._capture_param_snapshots(settings)
        self.frame_dirty = True
        self.pose_dirty = True

        self._register_handlers()
        self.state = STATE_RUNNING

        # Push initial pose immediately and REQUIRE ok=True, active=True, AND a confirmed pushed_seq! (M05)
        init_tick = self.tick(context, force_push=True)
        if (
            init_tick.get("ok") is not True
            or not init_tick.get("active")
            or init_tick.get("pushed_seq") is None
            or self.state != STATE_RUNNING
        ):
            raise RuntimeError(
                self.last_error
                or f"Initial live preview pose submission failed (reason={init_tick.get('reason', 'not_pushed')})."
            )

        status_msg = f"Live ({self.backend_used.upper()}): {self.adapter_name or 'ready'}"
        self._sync_scene_ui_props(status=status_msg)
        _tag_view3d_redraw()

        return {
            "ok": True,
            "state": self.state,
            "session_generation": int(self.session_generation),
            "backend": self.backend_used,
            "adapter": self.adapter_name,
            "worker_python": self.worker_python,
            "body": self.body_name,
            "preview_object": self.preview_obj_name,
            "cages": list(self.cage_names),
            "num_verts": int(self.model.num_verts),
            "num_tets": int(self.model.num_tets),
            "num_pins": int(self.model.num_pins),
            "num_capsules": len(self._tracked_capsules),
            "cache_hit": bool(self.cache_hit),
            "shm_name": self.shm_name,
        }

    def start(
        self,
        context: bpy.types.Context,
        *,
        worker_python: str | Path | None = None,
        backend: str | None = None,
    ) -> dict[str, Any]:
        """Transition ``IDLE -> PREPARING -> RUNNING`` transactionally."""
        _require_main_thread("start_live_preview")
        scene, settings, my_gen = self._reset_for_start(context)
        try:
            eff_backend = _normalize_backend(backend, context)
            lp, runtime_root = _import_live_protocol(context)
            self._lp = lp

            py_exe = resolve_live_preview_python(context, explicit_python=worker_python, backend=eff_backend)
            if not py_exe:
                raise RuntimeError(
                    "No valid external Python found for Live Preview. Set 'Live Preview Python' in Add-on Preferences "
                    "or install `wgpu numpy scipy`."
                )
            self.worker_python = py_exe

            # Prepare or load cached PreparedLiveModel (guarded against re-entrant handler triggers on frame_set!)
            failed_prep_rollbacks: list[dict[str, Any]] = []
            self._preparing_guard = True
            try:
                bindings = _prepare_scene_live_model(
                    context,
                    settings,
                    worker_python=py_exe,
                    runtime_root=runtime_root,
                    lp=lp,
                    failed_rollbacks_out=failed_prep_rollbacks,
                )
            finally:
                self._preparing_guard = False
                if failed_prep_rollbacks:
                    self._pending_prep_restores.extend(failed_prep_rollbacks)
            return self._finish_start_from_bindings(
                context,
                scene,
                settings,
                bindings,
                lp=lp,
                runtime_root=runtime_root,
                eff_backend=eff_backend,
                py_exe=py_exe,
                my_gen=my_gen,
            )
        except Exception as exc:
            self.last_error = str(exc)
            self.stop(reason="startup_error", error_message=str(exc))
            raise

    def start_async(
        self,
        context: bpy.types.Context,
        *,
        worker_python: str | Path | None = None,
        backend: str | None = None,
        on_complete: Any = None,
    ) -> dict[str, Any]:
        """Interactive non-blocking start: main-thread snapshot -> background resolve/prep -> timer mount."""
        _require_main_thread("start_live_preview_async")
        scene, settings, my_gen = self._reset_for_start(context)
        try:
            py_snapshot = _snapshot_live_preview_python_config(
                context,
                explicit_python=worker_python,
                backend=backend,
                include_runtime=True,
            )
            eff_backend = py_snapshot.backend
            lp = py_snapshot.lp
            runtime_root = py_snapshot.runtime_root
            assert lp is not None and runtime_root is not None
            self._lp = lp

            failed_prep_rollbacks: list[dict[str, Any]] = []
            self._preparing_guard = True
            try:
                prep_snap = _snapshot_scene_live_model(
                    context,
                    settings,
                    runtime_root=runtime_root,
                    lp=lp,
                    failed_rollbacks_out=failed_prep_rollbacks,
                )
            finally:
                self._preparing_guard = False
                if failed_prep_rollbacks:
                    self._pending_prep_restores.extend(failed_prep_rollbacks)

            # Register lifecycle handlers during STATE_PREPARING so load_pre / undo_pre / unregister cancel safely.
            self._register_handlers()
            cancel_ev = threading.Event()
            with self._prep_lock:
                self._prep_cancel_event = cancel_ev
                self._prep_proc = None
                self._prep_result = None

            def _register_proc(p: subprocess.Popen | None) -> None:
                with self._prep_lock:
                    if self._prep_cancel_event is cancel_ev:
                        self._prep_proc = p

            def _bg_prepare() -> None:
                try:
                    if cancel_ev.is_set():
                        return
                    py_exe = _resolve_live_preview_python_from_snapshot(py_snapshot)
                    if not py_exe:
                        raise RuntimeError(
                            "No valid external Python found for Live Preview. Set 'Live Preview Python' in Add-on Preferences "
                            "or install `wgpu numpy scipy`."
                        )
                    if cancel_ev.is_set():
                        return
                    model, cache_hit = _build_live_model_from_snapshot(
                        prep_snap,
                        worker_python=py_exe,
                        lp=lp,
                        cancel_event=cancel_ev,
                        proc_register=_register_proc,
                    )
                    if cancel_ev.is_set():
                        return
                    payload = {"ok": True, "py_exe": py_exe, "model": model, "cache_hit": cache_hit}
                except Exception as exc:
                    payload = {"ok": False, "error": str(exc)}
                with self._prep_lock:
                    if self._prep_cancel_event is cancel_ev and self.session_generation == my_gen:
                        self._prep_result = payload

            def _poll_async_prep() -> float | None:
                if self.state != STATE_PREPARING or self.session_generation != my_gen:
                    with self._prep_lock:
                        if self._prep_timer is _poll_async_prep:
                            self._prep_timer = None
                    return None
                ctx_now = getattr(bpy, "context", None)
                sc_now = self._get_scene()
                ctx_sc = getattr(ctx_now, "scene", None) if ctx_now is not None else None
                if sc_now is None or (ctx_sc is not None and int(ctx_sc.as_pointer()) != self._scene_ptr):
                    self.stop(reason="scene_switched", error_message="Active Blender scene changed during preparation.")
                    return None
                st_now = getattr(sc_now, "nedo_settings", None)
                if st_now is None or bool(getattr(st_now, "is_running", False)):
                    self.stop(reason="prep_aborted", error_message="Live Preview preparation aborted.")
                    return None

                with self._prep_lock:
                    res = self._prep_result
                    if res is None:
                        return 0.05
                    self._prep_result = None
                    if self._prep_timer is _poll_async_prep:
                        self._prep_timer = None
                    self._prep_cancel_event = None
                    self._prep_proc = None

                if not res.get("ok", False):
                    err_msg = str(res.get("error") or "Live Preview preparation failed.")
                    self.last_error = err_msg
                    self.stop(reason="startup_error", error_message=err_msg)
                    if on_complete is not None:
                        try:
                            on_complete(False, {"ok": False, "error": err_msg}, ctx_now, st_now)
                        except Exception:
                            pass
                    return None

                try:
                    if (
                        len(st_now.soft_items) != self._soft_items_count
                        or self._snapshot_soft_items_signature(st_now) != self._soft_items_signature
                    ):
                        raise RuntimeError("Soft-body cage list changed during preparation.")
                    py_exe = str(res["py_exe"])
                    self.worker_python = py_exe
                    bindings = _materialize_bindings_from_snapshot(prep_snap, res["model"], bool(res["cache_hit"]))
                    start_res = self._finish_start_from_bindings(
                        ctx_now,
                        sc_now,
                        st_now,
                        bindings,
                        lp=lp,
                        runtime_root=runtime_root,
                        eff_backend=eff_backend,
                        py_exe=py_exe,
                        my_gen=my_gen,
                    )
                    if on_complete is not None:
                        on_complete(True, start_res, ctx_now, st_now)
                except Exception as exc:
                    err_msg = str(exc)
                    self.last_error = err_msg
                    self.stop(reason="startup_error", error_message=err_msg)
                    if on_complete is not None:
                        try:
                            on_complete(False, {"ok": False, "error": err_msg}, ctx_now, st_now)
                        except Exception:
                            pass
                return None

            with self._prep_lock:
                self._prep_timer = _poll_async_prep
            bpy.app.timers.register(_poll_async_prep, first_interval=0.05, persistent=False)
            threading.Thread(target=_bg_prepare, name="nedo-live-prep", daemon=True).start()
            _tag_view3d_redraw()
            return {"ok": True, "state": STATE_PREPARING, "session_generation": int(my_gen), "async": True}
        except Exception as exc:
            self.last_error = str(exc)
            self.stop(reason="startup_error", error_message=str(exc))
            raise

    def pause(self) -> None:
        _require_main_thread("pause_live_preview")
        if self.state != STATE_RUNNING:
            return
        self.state = STATE_PAUSED
        if self.client is not None and self.client.is_alive():
            try:
                self.client.pause(wait_ack=False)
            except Exception:
                pass
        self._sync_scene_ui_props(status="Paused")
        _tag_view3d_redraw()

    def resume(self) -> None:
        _require_main_thread("resume_live_preview")
        if self.state != STATE_PAUSED:
            return
        self.state = STATE_RUNNING
        self._last_pose_mono = time.perf_counter()
        self.pose_dirty = True
        if self.client is not None and self.client.is_alive():
            try:
                self.client.resume(wait_ack=False)
            except Exception:
                pass
        self._sync_scene_ui_props(status=f"Live ({self.backend_used.upper()})")
        _tag_view3d_redraw()

    def reset(self, context: bpy.types.Context | None = None, *, wait_ack: bool = False) -> bool:
        """Reset live simulation cleanly to current frame's pose without stale deformation bleed."""
        _require_main_thread("reset_live_preview")
        if self.state not in (STATE_RUNNING, STATE_PAUSED) or self.client is None:
            return False
        ctx = context if context is not None else bpy.context
        self._topology_check_needed = True
        objs = self._validate_live_integrity(ctx)
        if objs is None:
            return False
        body_obj, preview_obj = objs
        try:
            pins_nedo, _modes_changed, new_pin_modes, new_global_pin_mode = self._sample_pin_targets_nedo(ctx)
            cur_client_seq = int(getattr(self.client, "_seq", 0))

            ok = bool(self.client.reset(pin_targets=pins_nedo, from_blender_zup=False, wait_ack=wait_ack))
            if not ok:
                # Minor #5: Preserve prior pin baseline, sequence barrier, cached delta & modes on reset failure!
                self.last_error = str(getattr(self.client, "last_error", "") or "Worker rejected live preview reset.")
                self._sync_scene_ui_props(status=f"Reset failed ({self.backend_used.upper()})")
                _tag_view3d_redraw()
                return False

            # Commit barrier, cached state, pin baseline & attachment modes ONLY after reset succeeds!
            self._last_cage_delta_bl = None
            self._last_frame = None
            self._prev_capsule_mids = None
            self._prev_capsules_nedo = None
            self._sample_frame = None
            self._sample_local_bl = None
            self._sample_body_mw = None
            self._pending_playback_present = False
            self._min_accepted_seq = max(self._min_accepted_seq, cur_client_seq + 1)
            self.pin_attachment_modes = list(new_pin_modes)
            self._last_global_pin_mode = str(new_global_pin_mode)
            self._pending_pin_mode_reset = None
            self._last_sent_pins_nedo = pins_nedo.copy()
            scene = self._get_scene() or ctx.scene
            self._last_frame_index = int(scene.frame_current)
            self._last_pose_mono = time.perf_counter()
            self.pose_dirty = True
            self.frame_dirty = True

            dg = ctx.evaluated_depsgraph_get()
            local_anim_bl, _ = _eval_mesh_world_bl(body_obj, dg, self._body_buf_flat)
            self._apply_preview_display(body_obj, preview_obj, dg, local_anim_bl)
            self._sync_scene_ui_props(status=f"Reset ({self.backend_used.upper()})")
            _tag_view3d_redraw()
            return True
        except _PreviewOwnershipViolationError as exc:
            self.stop(reason="preview_datablock_tampered", error_message=str(exc))
            return False
        except Exception as exc:
            self._handle_worker_failure(f"Reset failed: {exc}")
            return False

    def _sample_pin_targets_nedo(
        self,
        context: bpy.types.Context,
        *,
        pre_evaluated_body_world_bl: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool, list[str], str]:
        """Compute current animated pin target world coords ``(P, 3) float32`` in NeDO Y-up.

        Dynamically reads live per-cage ``pin_attachment_mode`` & scene ``pin_mode`` WITHOUT
        mutating committed mode snapshots until pose submission succeeds (Minor #5).
        """
        settings = self._get_settings()
        global_pin_mode = str(getattr(settings, "pin_mode", "OFF") or "OFF").upper() if settings is not None else "OFF"
        if self.model.num_pins == 0:
            return np.empty((0, 3), dtype=np.float32), False, list(self.pin_attachment_modes), global_pin_mode

        dg = context.evaluated_depsgraph_get()
        body_obj = self._get_body()
        collider_obj = self._get_collider()
        if collider_obj is None:
            raise RuntimeError(f"Collider object '{self.collider_name}' was deleted.")

        if collider_obj == body_obj and pre_evaluated_body_world_bl is not None:
            collider_world_nedo = bl_to_nedo(pre_evaluated_body_world_bl)
        else:
            _loc, col_world_bl = _eval_mesh_world_bl(collider_obj, dg, self._collider_buf_flat)
            collider_world_nedo = bl_to_nedo(col_world_bl)

        modes_changed = global_pin_mode != self._last_global_pin_mode
        new_pin_modes: list[str] = []
        parts: list[np.ndarray] = []

        for ci, cage in enumerate(self.model.cages):
            prev_mode = self.pin_attachment_modes[ci] if ci < len(self.pin_attachment_modes) else "AUTO"
            mode = prev_mode
            if settings is not None and ci < len(self.soft_item_indices):
                s_idx = self.soft_item_indices[ci]
                if 0 <= s_idx < len(settings.soft_items):
                    mode = str(getattr(settings.soft_items[s_idx], "pin_attachment_mode", "AUTO") or "AUTO").upper()
            if mode != prev_mode:
                modes_changed = True
            new_pin_modes.append(mode)

            p0, p1 = self.model.cage_pin_slices[ci]
            if p1 <= p0:
                continue
            if cage.attachment_body_ids is not None and len(cage.attachment_body_ids) == (p1 - p0):
                tgt = _evaluate_attachment_targets_np(
                    collider_world_nedo,
                    cage.attachment_body_ids,
                    cage.attachment_barycentric,
                    cage.attachment_offsets,
                )
            else:
                tgt = self.model.rest_positions[self.model.pin_indices[p0:p1]].copy()

            # Chest-wall pins default to rigid Kabsch tracking in Live Preview (AUTO / RIGID_KABSCH)
            # so non-rigid spine skinning on proxy_collider cannot invert all-pinned back-cap tets.
            use_kabsch = (mode != "TRIANGLE") or (global_pin_mode == "RIGID_KABSCH")
            if use_kabsch and len(tgt) >= 3:
                rest_p = self.model.rest_positions[self.model.pin_indices[p0:p1]].astype(np.float64)
                w_p = self.model.pin_weights[p0:p1]
                rot, c_rest, c_tgt = self._lp.fit_rigid_transform_np(rest_p, tgt, w_p)
                tgt = ((rest_p - c_rest[None, :]) @ rot.T + c_tgt[None, :]).astype(np.float32)
            parts.append(tgt)

        return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32), modes_changed, new_pin_modes, global_pin_mode

    def _assert_safe_preview_write(
        self,
        body_obj: bpy.types.Object | None,
        collider_obj: bpy.types.Object | None,
        preview_obj: bpy.types.Object | None,
    ) -> None:
        """Blocker B2 invariant: strictly verify preview ownership & datablock independence BEFORE writing."""
        if preview_obj is None or preview_obj.type != "MESH" or preview_obj.data is None:
            raise _PreviewOwnershipViolationError("Temporary preview object or mesh is missing.")
        if body_obj is None or body_obj.type != "MESH" or body_obj.data is None:
            raise _PreviewOwnershipViolationError("Source body object or mesh is missing.")
        if not self._preview_obj_ptr or int(preview_obj.as_pointer()) != self._preview_obj_ptr:
            raise _PreviewOwnershipViolationError("Preview object identity pointer mismatch.")
        if not self._preview_mesh_ptr or int(preview_obj.data.as_pointer()) != self._preview_mesh_ptr:
            raise _PreviewOwnershipViolationError("Preview mesh datablock was swapped or detached.")
        if not _is_owned_preview_id(preview_obj, self._session_token, "object"):
            raise _PreviewOwnershipViolationError("Preview object ownership token mismatch.")
        if not _is_owned_preview_id(preview_obj.data, self._session_token, "mesh"):
            raise _PreviewOwnershipViolationError("Preview mesh ownership token mismatch.")
        if preview_obj == body_obj or preview_obj.data == body_obj.data or (
            int(preview_obj.data.as_pointer()) == int(body_obj.data.as_pointer())
        ):
            raise _PreviewOwnershipViolationError("Refusing to write preview positions into original body mesh!")
        if collider_obj is not None and collider_obj.data is not None and (
            preview_obj == collider_obj
            or preview_obj.data == collider_obj.data
            or int(preview_obj.data.as_pointer()) == int(collider_obj.data.as_pointer())
        ):
            raise _PreviewOwnershipViolationError("Refusing to write preview positions into collider mesh!")
        if int(preview_obj.data.users) != 1:
            raise _PreviewOwnershipViolationError(
                f"Preview mesh datablock is shared (users={preview_obj.data.users}); aborting write to protect scene."
            )
        if len(preview_obj.data.vertices) != self.n_body_verts:
            raise _PreviewOwnershipViolationError(
                f"Preview mesh vertex count changed ({len(preview_obj.data.vertices)} != {self.n_body_verts})."
            )

    def _validate_live_integrity(
        self,
        context: bpy.types.Context | None = None,
    ) -> tuple[bpy.types.Object, bpy.types.Object] | None:
        """Verify active scene, configured bindings, body, preview, collider, armature, and all cages (M16-B)."""
        scene = self._get_scene()
        if scene is None:
            self.stop(reason="scene_deleted", error_message=f"Scene '{self.scene_name}' is no longer available.")
            return None
        ctx_scene = getattr(context, "scene", None) if context is not None else None
        if ctx_scene is not None and int(ctx_scene.as_pointer()) != self._scene_ptr:
            self.stop(reason="scene_switched", error_message="Active Blender scene changed — stopped Live Preview.")
            return None

        settings = getattr(scene, "nedo_settings", None)
        if settings is None:
            self.stop(reason="scene_deleted", error_message="Scene NeDO settings unavailable.")
            return None

        # Verify configured body_object, proxy_collider, and soft_items list size have not changed!
        cur_cfg_body_ptr = int(settings.body_object.as_pointer()) if settings.body_object is not None else 0
        if cur_cfg_body_ptr != self._configured_body_ptr:
            self.stop(reason="bindings_changed", error_message="Body Mesh setting changed — stopped Live Preview.")
            return None
        cur_cfg_proxy_ptr = int(settings.proxy_collider.as_pointer()) if settings.proxy_collider is not None else 0
        if cur_cfg_proxy_ptr != self._configured_proxy_ptr:
            self.stop(reason="bindings_changed", error_message="Proxy Collider setting changed — stopped Live Preview.")
            return None
        if len(settings.soft_items) != self._soft_items_count or (
            self._snapshot_soft_items_signature(settings) != self._soft_items_signature
        ):
            self.stop(reason="soft_items_changed", error_message="Soft-body cage list changed — stopped Live Preview.")
            return None

        body_obj = self._get_body()
        preview_obj = self._get_preview_obj()
        collider_obj = self._get_collider()
        if body_obj is None or body_obj.type != "MESH" or body_obj.data is None:
            self.stop(reason="source_deleted", error_message="Source body object was deleted.")
            return None
        if int(body_obj.as_pointer()) != self._body_obj_ptr or int(body_obj.data.as_pointer()) != self._body_mesh_ptr:
            self.stop(reason="source_replaced", error_message="Source body object or mesh was replaced.")
            return None
        if preview_obj is None or preview_obj.type != "MESH" or preview_obj.data is None:
            self.stop(reason="preview_deleted", error_message="Temporary preview object was deleted.")
            return None
        if collider_obj is None or collider_obj.type != "MESH" or collider_obj.data is None:
            self.stop(reason="collider_deleted", error_message="Collider object was deleted.")
            return None
        if int(collider_obj.as_pointer()) != self._collider_obj_ptr or int(collider_obj.data.as_pointer()) != self._collider_mesh_ptr:
            self.stop(reason="collider_replaced", error_message="Collider object or mesh was replaced.")
            return None

        # Verify effective body Armature binding & armature data pointer unchanged
        cur_arm = _find_body_armature(body_obj)
        cur_arm_ptr = int(cur_arm.as_pointer()) if cur_arm is not None else 0
        cur_arm_data_ptr = int(cur_arm.data.as_pointer()) if cur_arm is not None and cur_arm.data is not None else 0
        if cur_arm_ptr != self._arm_obj_ptr or cur_arm_data_ptr != self._arm_data_ptr:
            self.stop(reason="armature_changed", error_message="Body Armature binding changed — stopped Live Preview.")
            return None

        # Verify preview datablock ownership & independence (B2)
        try:
            self._assert_safe_preview_write(body_obj, collider_obj, preview_obj)
        except _PreviewOwnershipViolationError as exc:
            self.stop(reason="preview_datablock_tampered", error_message=str(exc))
            return None

        if _mesh_topology_fingerprint(body_obj.data) != self._body_topo_fp:
            self.stop(reason="topology_changed", error_message="Body mesh topology changed — stopped Live Preview.")
            return None
        if _mesh_topology_fingerprint(preview_obj.data) != self._body_topo_fp:
            self.stop(reason="topology_changed", error_message="Preview mesh topology changed — stopped Live Preview.")
            return None
        if _mesh_topology_fingerprint(collider_obj.data) != self._collider_topo_fp:
            self.stop(reason="topology_changed", error_message="Collider topology changed — stopped Live Preview.")
            return None

        check_conn = bool(self._topology_check_needed)
        if check_conn:
            if _mesh_connectivity_hash(body_obj.data) != self._body_conn_hash:
                self.stop(reason="topology_changed", error_message="Body mesh connectivity changed — stopped Live Preview.")
                return None
            if _mesh_connectivity_hash(preview_obj.data) != self._preview_conn_hash:
                self.stop(reason="topology_changed", error_message="Preview mesh connectivity changed — stopped Live Preview.")
                return None
            if _mesh_connectivity_hash(collider_obj.data) != self._collider_conn_hash:
                self.stop(reason="topology_changed", error_message="Collider connectivity changed — stopped Live Preview.")
                return None

        # Verify every bound cage still exists, points to same body, matches pointers & topology/connectivity
        for s_idx, cage_name, cage_ptr, cage_mesh_ptr, cage_topo, cage_conn in self._cage_bindings:
            if not (0 <= s_idx < len(settings.soft_items)):
                self.stop(reason="soft_items_changed", error_message="Soft-body item list changed — stopped Live Preview.")
                return None
            s_item = settings.soft_items[s_idx]
            tgt_b = getattr(s_item, "target_body_obj", None) or settings.body_object
            if tgt_b is None or int(tgt_b.as_pointer()) != self._body_obj_ptr:
                self.stop(reason="bindings_changed", error_message="Soft cage target body changed — stopped Live Preview.")
                return None
            c_obj = s_item.cage_obj
            if c_obj is None or c_obj.type != "MESH" or c_obj.data is None:
                self.stop(reason="cage_deleted", error_message=f"Soft cage '{cage_name}' was deleted or detached.")
                return None
            if int(c_obj.as_pointer()) != cage_ptr or int(c_obj.data.as_pointer()) != cage_mesh_ptr:
                self.stop(reason="cage_replaced", error_message=f"Soft cage '{cage_name}' object or mesh was replaced.")
                return None
            if _mesh_topology_fingerprint(c_obj.data) != cage_topo:
                self.stop(reason="topology_changed", error_message=f"Soft cage '{cage_name}' topology changed — stopped Live Preview.")
                return None
            if check_conn and _mesh_connectivity_hash(c_obj.data) != cage_conn:
                self.stop(reason="topology_changed", error_message=f"Soft cage '{cage_name}' connectivity changed — stopped Live Preview.")
                return None

        if check_conn:
            self._topology_check_needed = False
        return body_obj, preview_obj

    def _handle_worker_failure(self, message: str) -> None:
        self.crash_detected = True
        self.last_error = message
        self.stop(reason="worker_crash", error_message=message)

    def _resolve_is_animation_playing(self, context: bpy.types.Context | None) -> bool:
        """Resolve playback state reliably even from bpy.app.timers where context.screen can be None."""
        screen = getattr(context, "screen", None) if context is not None else None
        if screen is not None:
            return bool(getattr(screen, "is_animation_playing", False))
        wm = getattr(context, "window_manager", None) if context is not None else None
        if wm is None:
            wm = getattr(getattr(bpy, "context", None), "window_manager", None)
        if wm is None:
            return False
        scene = self._get_scene()
        fallback_playing = False
        for win in getattr(wm, "windows", ()):
            sc_w = getattr(win, "screen", None)
            if sc_w is None:
                continue
            win_scene = getattr(win, "scene", None)
            if scene is not None and win_scene is not None and win_scene != scene:
                continue
            try:
                w_ptr = int(win.as_pointer())
            except Exception:
                w_ptr = 0
            if self._owner_window_ptr and w_ptr == self._owner_window_ptr:
                return bool(getattr(sc_w, "is_animation_playing", False))
            if bool(getattr(sc_w, "is_animation_playing", False)):
                fallback_playing = True
        return fallback_playing

    def _apply_preview_display(
        self,
        body_obj: bpy.types.Object,
        preview_obj: bpy.types.Object,
        dg: bpy.types.Depsgraph | None,
        local_anim_bl: np.ndarray,
        *,
        body_mw: Any = None,
    ) -> None:
        """Blend latest soft-body cage delta onto ``local_anim_bl`` and safely write ONLY owned ``preview_obj``."""
        self._assert_safe_preview_write(body_obj, self._get_collider(), preview_obj)
        np.copyto(self._out_coords, local_anim_bl)
        if body_mw is None:
            assert dg is not None
            ev_body = body_obj.evaluated_get(dg)
            body_mw = ev_body.matrix_world

        if self._last_cage_delta_bl is not None and len(self._packed_skin_body_ids) > 0:
            delta_world = self._last_cage_delta_bl
            m3 = np.array(body_mw.to_3x3(), dtype=np.float64)
            inv_m3_f64: np.ndarray | None = None
            if np.allclose(m3, np.eye(3), atol=1e-6):
                delta_local = delta_world
            else:
                inv_m3_f64 = np.linalg.inv(m3)
                inv_m3 = inv_m3_f64.astype(np.float32)
                delta_local = (delta_world @ inv_m3.T).astype(np.float32, copy=False)

            skinned_delta = np.einsum(
                "ij,ijk->ik",
                self._packed_skin_weights,
                delta_local[self._packed_skin_tet_ids],
                optimize=False,
            )
            skinned_delta *= self._packed_skin_blend[:, None]
            for rows, ids, patch in self._skin_patches:
                if inv_m3_f64 is None:
                    skinned_delta[rows] = patch.transfer(local_anim_bl[ids], skinned_delta[rows])
                else:
                    world = local_anim_bl[ids] @ m3.T
                    limited = patch.transfer(world, skinned_delta[rows] @ m3.T)
                    skinned_delta[rows] = limited @ inv_m3_f64.T
            if self._skin_has_overlap:
                np.add.at(self._out_coords, self._packed_skin_body_ids, skinned_delta)
            else:
                self._out_coords[self._packed_skin_body_ids] += skinned_delta

        self._applying_preview = True
        try:
            # Final re-assertion immediately before writing mesh coordinates (Blocker B2)
            self._assert_safe_preview_write(body_obj, self._get_collider(), preview_obj)
            if preview_obj.matrix_world != body_mw:
                preview_obj.matrix_world = body_mw.copy()
            _write_mesh_positions_flat(preview_obj.data, self._out_coords.ravel())
            if getattr(self, "_m5_adapter", None) is not None:
                self._present_m5_normals(preview_obj.data)
        finally:
            self._applying_preview = False
        _tag_view3d_redraw()

    def tick(
        self,
        context: bpy.types.Context,
        *,
        force_push: bool = False,
        wait_frame: bool = False,
        wait_timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        """Single main-thread live preview tick (non-blocking by default for 60 Hz modal timer)."""
        _require_main_thread("tick_live_preview")
        if self._in_tick:
            is_act = self.state in (STATE_RUNNING, STATE_PAUSED)
            return {"ok": is_act, "active": is_act, "state": self.state, "reentrant_skipped": True}
        if self.state not in (STATE_RUNNING, STATE_PAUSED) or self.client is None or self._lp is None:
            return {"ok": False, "active": False, "state": self.state}

        self._in_tick = True
        try:
            objs = self._validate_live_integrity(context)
            if objs is None:
                return {"ok": False, "active": False, "state": self.state, "reason": self.stop_reason}
            body_obj, preview_obj = objs

            try:
                if not self.client.is_alive():
                    self._handle_worker_failure(self.client.last_error or "Live preview worker exited unexpectedly.")
                    return {"ok": False, "active": False, "state": self.state, "reason": "worker_crash"}

                if self.state == STATE_PAUSED:
                    # Keep checking socket EOF / worker liveness while paused without submitting poses
                    self.client.poll_latest_frame(as_blender_zup=True)
                    return {
                        "ok": True,
                        "active": True,
                        "state": STATE_PAUSED,
                        "got_new": False,
                        "pushed_seq": None,
                        "dt_mode": "PAUSED",
                        "params_changed": False,
                    }

                scene = self._get_scene()
                if scene is None:
                    self.stop(reason="scene_deleted", error_message=f"Scene '{self.scene_name}' unavailable.")
                    return {"ok": False, "active": False, "state": self.state, "reason": "scene_deleted"}
                settings = getattr(scene, "nedo_settings", None)
                now = time.perf_counter()

                # Track animation playback transport state reliably (even inside bpy.app.timers!)
                is_playing = self._resolve_is_animation_playing(context)
                if is_playing != self._was_animation_playing:
                    self._was_animation_playing = is_playing
                    self._last_pose_mono = now
                    self._pending_playback_present = False

                # 1. Hot-sync changed UI material / tissue parameters (zero device recreation)
                params_changed = self._sync_hot_params_if_changed(settings)

                # 2. Determine 3-clock semantics strictly without upward dt inflation or playback double-clock (M03)
                cur_frame = int(scene.frame_current)
                fps = max(1.0, float(scene.render.fps) / float(scene.render.fps_base or 1.0))
                raw_wall = max(0.0, now - self._last_pose_mono)

                if self._last_frame_index is None:
                    dt_mode = self._lp.DT_MODE_TIMELINE_STEP
                    dt_frame = 1.0 / fps
                    frame_moved = True
                else:
                    delta_f = cur_frame - self._last_frame_index
                    if delta_f < 0 or abs(delta_f) > 2:
                        dt_mode = self._lp.DT_MODE_RESET_JUMP
                        dt_frame = 1.0 / fps
                        frame_moved = True
                    elif delta_f > 0:
                        dt_mode = self._lp.DT_MODE_TIMELINE_STEP
                        dt_frame = float(delta_f) / fps
                        frame_moved = True
                    elif is_playing:
                        # Playback active & frame unchanged: NEVER advance simulation or fall back to 1/fps (M03)
                        dt_mode = self._lp.DT_MODE_TIMELINE_STEP
                        dt_frame = 0.0
                        frame_moved = False
                    else:
                        dt_mode = self._lp.DT_MODE_INTERACTIVE_CLOCK
                        dt_frame = min(1.0 / 20.0, raw_wall)
                        frame_moved = False

                pin_mode_needs_reset = (self._pending_pin_mode_reset is not None) or self._has_pin_mode_change(settings)
                if is_playing and not frame_moved:
                    # Strictly coalesce unchanged playback frames (even if force_push=True)
                    should_push = False
                elif dt_mode == self._lp.DT_MODE_INTERACTIVE_CLOCK:
                    if pin_mode_needs_reset:
                        # Attachment-mode switches become RESET_JUMP (zero wall-clock inflation)
                        should_push = True
                    elif dt_frame < (1.0 / 240.0):
                        # M03: Accumulate interactive wall time & defer until >= 1/240s regardless of force/wait
                        # so neither Blender nor the worker ever inflates sub-4.17ms ticks!
                        should_push = False
                    else:
                        should_push = bool(
                            force_push
                            or wait_frame
                            or self.frame_dirty
                            or self.pose_dirty
                            or params_changed
                            or (raw_wall >= (1.0 / 65.0))
                        )
                else:
                    should_push = True

                # 3. Poll finished frame non-blockingly, enforcing reset sequence barrier (M04)
                frame_res = self.client.poll_latest_frame(as_blender_zup=True)
                got_new = False
                if (
                    frame_res is not None
                    and int(frame_res.seq) >= self._min_accepted_seq
                    and dt_mode != self._lp.DT_MODE_RESET_JUMP
                ):
                    self._consume_frame(frame_res, now)
                    got_new = True

                # Defer depsgraph acquisition so idle playback poll ticks perform 0 Blender eval work
                dg: bpy.types.Depsgraph | None = None
                local_anim_bl: np.ndarray | None = None
                world_anim_bl: np.ndarray | None = None
                sampled_body_mw: Any = None
                pushed_seq: int | None = None

                if should_push:
                    dg = context.evaluated_depsgraph_get()
                    local_anim_bl, world_anim_bl = _eval_mesh_world_bl(body_obj, dg, self._body_buf_flat)
                    sampled_body_mw = body_obj.evaluated_get(dg).matrix_world.copy()
                    self._sample_frame = cur_frame
                    self._sample_local_bl = local_anim_bl.copy()
                    self._sample_body_mw = sampled_body_mw
                    pins_nedo, modes_changed, new_pin_modes, new_global_pin_mode = self._sample_pin_targets_nedo(
                        context,
                        pre_evaluated_body_world_bl=world_anim_bl,
                    )
                    if modes_changed or self._pending_pin_mode_reset is not None:
                        self._pending_pin_mode_reset = (list(new_pin_modes), str(new_global_pin_mode))
                        dt_mode = self._lp.DT_MODE_RESET_JUMP
                        dt_frame = 1.0 / fps

                    pin_step_m = 0.0
                    prev_pins_for_slew = self._last_sent_pins_nedo
                    if (
                        dt_mode == self._lp.DT_MODE_INTERACTIVE_CLOCK
                        and prev_pins_for_slew is not None
                        and len(pins_nedo) > 0
                        and pins_nedo.shape == prev_pins_for_slew.shape
                    ):
                        pin_step_m = float(np.max(np.linalg.norm(pins_nedo - prev_pins_for_slew, axis=1)))
                        if pin_step_m > 0.12:
                            dt_mode = self._lp.DT_MODE_RESET_JUMP
                            dt_frame = 1.0 / fps

                    if dt_mode == self._lp.DT_MODE_RESET_JUMP:
                        # M04: immediately discard stale deformation & raise sequence barrier BEFORE submit/display
                        self._last_cage_delta_bl = None
                        self._last_frame = None
                        self._prev_capsule_mids = None
                        self._prev_capsules_nedo = None
                        self._pending_playback_present = False
                        self._min_accepted_seq = max(self._min_accepted_seq, int(getattr(self.client, "_seq", 0)) + 1)

                    arm_obj = self._get_arm()
                    zero_vel = (dt_mode == self._lp.DT_MODE_RESET_JUMP) or (self._last_frame_index is None)
                    eff_cap_dt = dt_frame if dt_frame > 1e-6 else (1.0 / fps)
                    caps_bl, cap_mids = _evaluate_capsules_bl(
                        self._tracked_capsules,
                        body_obj,
                        arm_obj,
                        dg,
                        self._prev_capsule_mids,
                        eff_cap_dt,
                        zero_velocity=zero_vel,
                    )
                    caps_nedo = None
                    if len(caps_bl) > 0:
                        caps_nedo = caps_bl.copy()
                        caps_nedo[:, 0:3] = bl_to_nedo(caps_bl[:, 0:3])
                        caps_nedo[:, 3:6] = bl_to_nedo(caps_bl[:, 3:6])
                        caps_nedo[:, 7:10] = bl_to_nedo(caps_bl[:, 7:10])

                    prev_caps_for_slew = (
                        self._prev_capsules_nedo
                        if (
                            caps_nedo is not None
                            and self._prev_capsules_nedo is not None
                            and self._prev_capsules_nedo.shape == caps_nedo.shape
                        )
                        else None
                    )

                    # M03: Adaptive interactive substepping WITHOUT inflating physical dt_frame!
                    max_safe_sub_step = 0.005
                    max_micro_for_dt = max(1, int(math.floor(dt_frame * 240.0)))
                    if (
                        dt_mode == self._lp.DT_MODE_INTERACTIVE_CLOCK
                        and prev_pins_for_slew is not None
                        and pin_step_m > max_safe_sub_step
                        and dt_frame > 0.0
                        and (not wait_frame or max_micro_for_dt >= 2)
                    ):
                        if wait_frame:
                            n_micro = min(6, max_micro_for_dt, max(2, int(math.ceil(pin_step_m / max_safe_sub_step))))
                            dt_micro = float(dt_frame) / float(n_micro)
                            for ms_i in range(n_micro):
                                alpha = float(ms_i + 1) / float(n_micro)
                                sub_pins = (prev_pins_for_slew + alpha * (pins_nedo - prev_pins_for_slew)).astype(np.float32)
                                sub_caps = caps_nedo
                                if prev_caps_for_slew is not None and caps_nedo is not None:
                                    sub_caps = caps_nedo.copy()
                                    sub_caps[:, :7] = (
                                        prev_caps_for_slew[:, :7] + alpha * (caps_nedo[:, :7] - prev_caps_for_slew[:, :7])
                                    ).astype(np.float32)
                                next_sim_time = self._sim_time + dt_micro
                                seq_i = self.client.send_pose(
                                    sub_pins,
                                    frame_index=cur_frame,
                                    sim_time=next_sim_time,
                                    dt_frame=dt_micro,
                                    dt_mode=dt_mode,
                                    capsules=sub_caps,
                                    from_blender_zup=False,
                                )
                                if seq_i is None:
                                    break
                                pushed_seq = seq_i
                                self._sim_time = next_sim_time
                                self._last_sent_pins_nedo = sub_pins.copy()
                                self._prev_capsules_nedo = sub_caps.copy() if sub_caps is not None else None
                                self.frames_sent += 1
                                frame_res = self.client.wait_for_frame(
                                    min_seq=seq_i,
                                    timeout_s=wait_timeout_s,
                                    as_blender_zup=True,
                                )
                                if int(frame_res.seq) >= self._min_accepted_seq:
                                    self._consume_frame(frame_res, time.perf_counter())
                                    got_new = True
                            if pushed_seq is not None:
                                self._last_frame_index = cur_frame
                                self._last_pose_mono = now
                                self._prev_capsule_mids = cap_mids
                                self.frame_dirty = False
                                self.pose_dirty = False
                        else:
                            # Non-blocking 60 Hz modal: slew pin & capsule move synchronously at real wall dt_frame
                            phys_dt = max(float(self.model.physics_dt), 1e-4)
                            n_sub_avail = max(1, int(round(dt_frame / phys_dt)))
                            frac = min(1.0, (float(n_sub_avail) * max_safe_sub_step) / max(pin_step_m, 1e-9))
                            slewed_pins = (prev_pins_for_slew + frac * (pins_nedo - prev_pins_for_slew)).astype(np.float32)
                            slewed_caps = caps_nedo
                            if prev_caps_for_slew is not None and caps_nedo is not None:
                                slewed_caps = caps_nedo.copy()
                                slewed_caps[:, :7] = (
                                    prev_caps_for_slew[:, :7] + frac * (caps_nedo[:, :7] - prev_caps_for_slew[:, :7])
                                ).astype(np.float32)
                            next_sim_time = self._sim_time + float(dt_frame)
                            pushed_seq = self.client.send_pose(
                                slewed_pins,
                                frame_index=cur_frame,
                                sim_time=next_sim_time,
                                dt_frame=dt_frame,
                                dt_mode=dt_mode,
                                capsules=slewed_caps,
                                from_blender_zup=False,
                            )
                            if pushed_seq is not None:
                                self._sim_time = next_sim_time
                                self._last_frame_index = cur_frame
                                self._last_pose_mono = now
                                self._prev_capsule_mids = cap_mids
                                self._last_sent_pins_nedo = slewed_pins.copy()
                                self._prev_capsules_nedo = slewed_caps.copy() if slewed_caps is not None else None
                                self.frame_dirty = False
                                self.pose_dirty = frac < 0.999
                                self.frames_sent += 1
                    elif dt_mode == self._lp.DT_MODE_RESET_JUMP or dt_frame > 0.0:
                        next_sim_time = self._sim_time + float(dt_frame)
                        pushed_seq = self.client.send_pose(
                            pins_nedo,
                            frame_index=cur_frame,
                            sim_time=next_sim_time,
                            dt_frame=float(dt_frame),
                            dt_mode=dt_mode,
                            capsules=caps_nedo,
                            from_blender_zup=False,
                        )
                        if pushed_seq is not None:
                            self._sim_time = next_sim_time
                            self._last_frame_index = cur_frame
                            self._last_pose_mono = now
                            self._prev_capsule_mids = cap_mids
                            self._last_sent_pins_nedo = pins_nedo.copy()
                            self._prev_capsules_nedo = caps_nedo.copy() if caps_nedo is not None else None
                            self.frame_dirty = False
                            self.pose_dirty = False
                            self.frames_sent += 1
                            if dt_mode == self._lp.DT_MODE_RESET_JUMP:
                                self.reset_jumps_sent += 1
                                self._min_accepted_seq = max(self._min_accepted_seq, int(pushed_seq))
                                if self._pending_pin_mode_reset is not None:
                                    # Minor #5: Commit updated attachment modes ONLY after RESET_JUMP succeeds!
                                    self.pin_attachment_modes = list(self._pending_pin_mode_reset[0])
                                    self._last_global_pin_mode = str(self._pending_pin_mode_reset[1])
                                    self._pending_pin_mode_reset = None

                            if wait_frame:
                                frame_res = self.client.wait_for_frame(
                                    min_seq=pushed_seq,
                                    timeout_s=wait_timeout_s,
                                    as_blender_zup=True,
                                )
                                if int(frame_res.seq) >= self._min_accepted_seq:
                                    self._consume_frame(frame_res, time.perf_counter())
                                    got_new = True

                elif (
                    wait_frame
                    and not got_new
                    and self.frames_received < self.frames_sent
                    and int(getattr(self.client, "_seq", 0)) >= self._min_accepted_seq
                ):
                    # A previously pushed acceptable frame (e.g. startup init_tick) is still in flight;
                    # never wait for a sequence beyond client._seq (e.g. right after reset() raised the barrier).
                    pending_seq = int(getattr(self.client, "_seq", 0))
                    frame_res = self.client.wait_for_frame(
                        min_seq=pending_seq,
                        timeout_s=wait_timeout_s,
                        as_blender_zup=True,
                    )
                    if int(frame_res.seq) >= self._min_accepted_seq:
                        self._consume_frame(frame_res, time.perf_counter())
                        got_new = True

                # Avoid double-writing stale previous-frame deformation during smooth playback:
                # when a new animation frame was just pushed non-blockingly and the worker is fast,
                # defer 1 timer tick (~8ms) so the matched result writes once cleanly using cached pose.
                defer_stale_playback_write = bool(
                    is_playing
                    and should_push
                    and pushed_seq is not None
                    and not got_new
                    and not wait_frame
                    and not force_push
                    and dt_mode != self._lp.DT_MODE_RESET_JUMP
                    and self._last_frame is not None
                    and not self._pending_playback_present
                )
                if defer_stale_playback_write:
                    self._pending_playback_present = True
                else:
                    need_present = bool(
                        got_new
                        or should_push
                        or (self.pose_dirty and not is_playing)
                        or force_push
                    )
                    if need_present:
                        if local_anim_bl is None:
                            if (
                                self._sample_local_bl is not None
                                and self._sample_frame == cur_frame
                                and not self.pose_dirty
                            ):
                                local_anim_bl = self._sample_local_bl
                                sampled_body_mw = self._sample_body_mw
                            else:
                                if dg is None:
                                    dg = context.evaluated_depsgraph_get()
                                local_anim_bl, _ = _eval_mesh_world_bl(body_obj, dg, self._body_buf_flat)
                                sampled_body_mw = body_obj.evaluated_get(dg).matrix_world.copy()
                                self._sample_frame = cur_frame
                                self._sample_local_bl = local_anim_bl.copy()
                                self._sample_body_mw = sampled_body_mw
                        self._apply_preview_display(
                            body_obj,
                            preview_obj,
                            dg,
                            local_anim_bl,
                            body_mw=sampled_body_mw,
                        )
                        self._pending_playback_present = False
                self.last_tick_ms = (time.perf_counter() - now) * 1000.0
            except _PreviewOwnershipViolationError as exc:
                self.stop(reason="preview_datablock_tampered", error_message=str(exc))
                return {"ok": False, "active": False, "state": self.state, "reason": "preview_datablock_tampered"}
            except self._lp.LiveWorkerCrashedError as exc:
                self._handle_worker_failure(str(exc))
                return {"ok": False, "active": False, "state": self.state, "reason": "worker_crash"}
            except Exception as exc:
                self._handle_worker_failure(f"Live preview error: {exc}")
                return {"ok": False, "active": False, "state": self.state, "reason": "runtime_error"}

            return {
                "ok": True,
                "active": True,
                "state": self.state,
                "got_new": bool(got_new),
                "pushed_seq": pushed_seq,
                "dt_mode": dt_mode,
                "dt_frame": float(dt_frame),
                "params_changed": bool(params_changed),
            }
        finally:
            self._in_tick = False

    def _consume_frame(self, frame_res: Any, now: float) -> None:
        self._last_frame = frame_res
        self._last_cage_delta_bl = frame_res.cage_delta_bl().astype(np.float32, copy=False)
        self.frames_received += 1
        dt_disp = now - self._last_present_mono
        self._last_present_mono = now
        if 1e-4 < dt_disp < 2.0:
            inst_fps = 1.0 / dt_disp
            self._fps_ema = inst_fps if self._fps_ema <= 0.0 else (0.8 * self._fps_ema + 0.2 * inst_fps)
        status_str = (
            f"{self.backend_used.upper()} | {self._fps_ema:.0f} FPS | "
            f"{frame_res.worker_ms:.1f} ms | minJ {frame_res.min_j:.2f}"
        )
        if frame_res.inversion_recovered:
            status_str += " [recovered]"
        self._sync_scene_ui_props(
            status=status_str,
            fps=self._fps_ema,
            worker_ms=frame_res.worker_ms,
            min_j=frame_res.min_j,
            param_rev=self.hot_param_updates_sent,
        )
        _tag_view3d_redraw()

    def stop(self, *, reason: str = "STOP", error_message: str = "") -> dict[str, Any]:
        """Transactional idempotent teardown with ownership checks, explicit view_layer restore, and error collection."""
        _require_main_thread("stop_live_preview")
        if self.state == STATE_STOPPING:
            return {
                "ok": False,
                "state": STATE_STOPPING,
                "reason": "reentrant_stop",
                "cleanup_errors": ["stop() called re-entrantly while teardown is already in progress."],
            }
        if self.state == STATE_IDLE and not self._pending_cleanup:
            self._cancel_async_prep()
            return {"ok": True, "state": STATE_IDLE, "reason": self.stop_reason or reason, "cleanup_errors": []}

        was_preparing = self.state == STATE_PREPARING
        self.state = STATE_STOPPING
        if was_preparing:
            self.session_generation += 1
        self._cancel_async_prep()
        self.stop_reason = str(reason)
        if error_message:
            self.last_error = str(error_message)

        cleanup_errors: list[str] = []
        try:
            # 1. Immediately unregister session Blender handlers
            try:
                self._unregister_handlers()
            except Exception as exc:
                cleanup_errors.append(f"unregister handlers: {exc}")

            # 2. Stop worker client (closes TCP, terminates worker, unlinks OS SHM, cleans temp dir)
            client = self.client
            if client is not None:
                try:
                    client.stop(timeout_s=3.0)
                    self.client = None
                except Exception as exc:
                    cleanup_errors.append(f"stop worker client: {exc}")
                    if not client.is_alive():
                        self.client = None

            if self._m5_adapter is not None:
                try:
                    self._m5_adapter.close()
                    self._m5_adapter = None
                    self._m5_last_positions = None
                except Exception as exc:
                    cleanup_errors.append(f"M5 scratch cleanup: {exc}")

            # 3. Strip inherited ownership tags from any user duplicates, then remove ONLY pointer+token-verified
            # preview object & session-created links (Blocker B1!)
            scene = _find_scene_by_ptr_or_name(self._scene_ptr, self.scene_name)
            if self._session_token:
                _strip_duplicate_preview_tags(
                    self._session_token,
                    owned_obj_ptr=self._preview_obj_ptr,
                    owned_mesh_ptr=self._preview_mesh_ptr,
                )

            obj_cleaned = True
            if self._session_token and self._preview_obj_ptr:
                p_obj = _find_owned_preview_object(
                    self._session_token,
                    expected_ptr=self._preview_obj_ptr,
                    preferred_name=self.preview_obj_name,
                )
                if p_obj is not None:
                    had_scene_ref = bool(scene is not None and PREVIEW_SCENE_OBJ_REF_PROP in scene and scene.get(PREVIEW_SCENE_OBJ_REF_PROP) == p_obj)
                    if had_scene_ref and scene is not None:
                        try:
                            del scene[PREVIEW_SCENE_OBJ_REF_PROP]
                        except Exception:
                            pass
                    ok_rm, err_rm = _unlink_session_collections_and_remove_obj(
                        p_obj,
                        session_collection_ptrs=self._preview_collection_ptrs,
                        target_scene=scene,
                    )
                    if not ok_rm:
                        obj_cleaned = False
                        cleanup_errors.append(err_rm)
                        if had_scene_ref and scene is not None:
                            try:
                                scene[PREVIEW_SCENE_OBJ_REF_PROP] = p_obj
                            except Exception:
                                pass
                    elif _find_owned_preview_object(
                        self._session_token,
                        expected_ptr=self._preview_obj_ptr,
                        preferred_name=self.preview_obj_name,
                    ) is not None:
                        obj_cleaned = False
                        cleanup_errors.append("preview object remained in bpy.data.objects after removal.")
            if obj_cleaned:
                if scene is not None:
                    if PREVIEW_SCENE_OBJ_REF_PROP in scene:
                        try:
                            del scene[PREVIEW_SCENE_OBJ_REF_PROP]
                        except Exception:
                            pass
                    if PREVIEW_SCENE_TOKEN_PROP in scene:
                        try:
                            del scene[PREVIEW_SCENE_TOKEN_PROP]
                        except Exception:
                            pass
                self.preview_obj_name = ""
                self._preview_obj_ptr = 0
                self._preview_collection_names = []
                self._preview_collection_ptrs = []

            # 4. Remove ONLY pointer+token-verified preview mesh with users == 0 (Blocker B1/B2!)
            mesh_cleaned = True
            if self._session_token and self._preview_mesh_ptr:
                p_mesh = _find_owned_preview_mesh(
                    self._session_token,
                    expected_ptr=self._preview_mesh_ptr,
                    preferred_name=self.preview_mesh_name,
                )
                if p_mesh is not None:
                    if int(p_mesh.users) == 0:
                        try:
                            bpy.data.meshes.remove(p_mesh)
                        except Exception as exc:
                            mesh_cleaned = False
                            cleanup_errors.append(f"remove preview mesh '{p_mesh.name}': {exc}")
                        if mesh_cleaned and _find_owned_preview_mesh(
                            self._session_token,
                            expected_ptr=self._preview_mesh_ptr,
                            preferred_name=self.preview_mesh_name,
                        ) is not None:
                            mesh_cleaned = False
                            cleanup_errors.append("preview mesh remained in bpy.data.meshes after removal.")
                    else:
                        mesh_cleaned = False
                        cleanup_errors.append(
                            f"preview mesh '{p_mesh.name}' still has external users (users={p_mesh.users}); skipped forced removal."
                        )
            if mesh_cleaned:
                self.preview_mesh_name = ""
                self._preview_mesh_ptr = 0

            if obj_cleaned and mesh_cleaned:
                self._session_token = ""

            # 5. Restore original body visibility (pointer-resolved body, scene & view_layers!) & muted MESH_CACHE mods
            allow_missing_target = reason in ("source_deleted", "scene_deleted", "load_pre", "load_post", "undo_pre", "unregister")
            body_vis_cleaned = True
            if self._body_vis_snapshot is not None:
                snap = self._body_vis_snapshot
                b_obj = _find_object_by_ptr_or_name(int(snap.get("ptr", 0)), str(snap.get("name", "")))
                if b_obj is not None:
                    try:
                        b_obj.hide_viewport = bool(snap["hide_viewport"])
                        b_obj.hide_render = bool(snap["hide_render"])
                        for vl_ptr, vl_name, orig_h in snap.get("layer_hides", []):
                            vl = _find_view_layer_by_ptr_or_name(scene, int(vl_ptr), str(vl_name))
                            if vl is None:
                                if not allow_missing_target:
                                    body_vis_cleaned = False
                                    cleanup_errors.append(f"view_layer '{vl_name}' missing while restoring body '{b_obj.name}'.")
                                continue
                            if b_obj.name in vl.objects:
                                b_obj.hide_set(bool(orig_h), view_layer=vl)
                        # Verify visibility postconditions
                        if bool(b_obj.hide_viewport) != bool(snap["hide_viewport"]) or bool(b_obj.hide_render) != bool(snap["hide_render"]):
                            body_vis_cleaned = False
                            cleanup_errors.append(f"body visibility flags failed postcondition on '{b_obj.name}'.")
                        for vl_ptr, vl_name, orig_h in snap.get("layer_hides", []):
                            vl = _find_view_layer_by_ptr_or_name(scene, int(vl_ptr), str(vl_name))
                            if vl is not None and b_obj.name in vl.objects and bool(b_obj.hide_get(view_layer=vl)) != bool(orig_h):
                                body_vis_cleaned = False
                                cleanup_errors.append(f"body hide_get failed postcondition in view_layer '{vl.name}'.")
                    except Exception as exc:
                        body_vis_cleaned = False
                        cleanup_errors.append(f"restore body visibility '{b_obj.name}': {exc}")
                elif not allow_missing_target:
                    body_vis_cleaned = False
                    cleanup_errors.append(
                        f"original body object '{snap.get('name', '')}' (ptr={snap.get('ptr', 0)}) not found for visibility restore."
                    )
                if body_vis_cleaned:
                    self._body_vis_snapshot = None

            remaining_mods: list[tuple[int, str, bool]] = []
            if self._saved_soft_cache_mods:
                b_obj = _find_object_by_ptr_or_name(self._body_obj_ptr, self.body_name)
                if b_obj is not None:
                    for mod_ptr, mod_name, orig_show in self._saved_soft_cache_mods:
                        mod = None
                        if mod_ptr:
                            # M06/M11: Require exact RNA pointer match when pointer identity was recorded
                            # (never mutate a newly created replacement modifier that reused mod_name!).
                            for m_cand in b_obj.modifiers:
                                if int(m_cand.as_pointer()) == int(mod_ptr):
                                    mod = m_cand
                                    break
                        else:
                            mod = b_obj.modifiers.get(mod_name)
                        if mod is not None:
                            try:
                                mod.show_viewport = bool(orig_show)
                                if bool(mod.show_viewport) != bool(orig_show):
                                    remaining_mods.append((mod_ptr, mod_name, orig_show))
                                    cleanup_errors.append(f"modifier '{mod_name}' show_viewport failed postcondition.")
                            except Exception as exc:
                                remaining_mods.append((mod_ptr, mod_name, orig_show))
                                cleanup_errors.append(f"restore modifier '{mod_name}': {exc}")
                elif not allow_missing_target:
                    remaining_mods = list(self._saved_soft_cache_mods)
                    cleanup_errors.append(
                        f"original body object '{self.body_name}' not found to restore muted MESH_CACHE modifiers."
                    )
            self._saved_soft_cache_mods = remaining_mods

            # 6. Restore proxy collider visibility (pointer-resolved object & view_layers!) if temporarily altered
            proxy_cleaned = True
            if self._orig_proxy_vis is not None:
                px_snap = self._orig_proxy_vis
                px = _find_object_by_ptr_or_name(int(px_snap.get("ptr", 0)), str(px_snap.get("name", "")))
                if px is not None:
                    try:
                        px.hide_viewport = bool(px_snap["hide_viewport"])
                        for vl_ptr, vl_name, orig_h in px_snap.get("layer_hides", []):
                            vl = _find_view_layer_by_ptr_or_name(scene, int(vl_ptr), str(vl_name))
                            if vl is None:
                                if not allow_missing_target:
                                    proxy_cleaned = False
                                    cleanup_errors.append(
                                        f"view_layer '{vl_name}' missing while restoring proxy '{px.name}'."
                                    )
                                continue
                            if px.name in vl.objects:
                                px.hide_set(bool(orig_h), view_layer=vl)
                        if bool(px.hide_viewport) != bool(px_snap["hide_viewport"]):
                            proxy_cleaned = False
                            cleanup_errors.append(f"proxy visibility flag failed postcondition on '{px.name}'.")
                        for vl_ptr, vl_name, orig_h in px_snap.get("layer_hides", []):
                            vl = _find_view_layer_by_ptr_or_name(scene, int(vl_ptr), str(vl_name))
                            if vl is not None and px.name in vl.objects and bool(px.hide_get(view_layer=vl)) != bool(orig_h):
                                proxy_cleaned = False
                                cleanup_errors.append(f"proxy hide_get failed postcondition in view_layer '{vl.name}'.")
                    except Exception as exc:
                        proxy_cleaned = False
                        cleanup_errors.append(f"restore proxy visibility '{px.name}': {exc}")
                elif not allow_missing_target and reason != "collider_deleted":
                    proxy_cleaned = False
                    cleanup_errors.append(f"proxy collider '{px_snap.get('name', '')}' not found for visibility restore.")
                if proxy_cleaned:
                    self._orig_proxy_vis = None

            # 7. Retry any failed model-preparation rollback actions preserved from M02 startup rollback
            if self._pending_prep_restores:
                still_pending_prep: list[dict[str, Any]] = []
                for item in self._pending_prep_restores:
                    kind = str(item.get("kind", ""))
                    if kind == "mods":
                        m_errs = _resilient_restore_export_modifiers(
                            item.get("saved_mods"),
                            mod_names=item.get("mod_names"),
                            obj_names=item.get("obj_names"),
                        )
                        if m_errs:
                            still_pending_prep.append(item)
                            cleanup_errors.extend(m_errs)
                    elif kind == "vis":
                        item_name = str(item.get("name", "?") or "?")
                        sc_p = _find_scene_by_ptr_or_name(int(item.get("scene_ptr", 0)), str(item.get("scene_name", "")))
                        obj_p = _find_object_by_ptr_or_name(int(item.get("ptr", 0)), item_name)
                        if obj_p is None:
                            if not allow_missing_target:
                                still_pending_prep.append(item)
                                cleanup_errors.append(f"prep visibility restore target '{item_name}' missing.")
                        else:
                            vis_failed = False
                            try:
                                obj_p.hide_viewport = bool(item.get("hide_viewport", False))
                            except Exception as exc:
                                vis_failed = True
                                cleanup_errors.append(f"retry prep hide_viewport '{item_name}': {exc}")
                            failed_layers_retry: list[tuple[int, str, bool]] = []
                            for vl_ptr, vl_name, orig_h in item.get("layer_hides", []):
                                try:
                                    vl = _find_view_layer_by_ptr_or_name(sc_p, int(vl_ptr), str(vl_name))
                                    if vl is None:
                                        if not allow_missing_target:
                                            vis_failed = True
                                            failed_layers_retry.append((int(vl_ptr), str(vl_name), bool(orig_h)))
                                            cleanup_errors.append(
                                                f"retry prep visibility view_layer '{vl_name}' missing for '{item_name}'."
                                            )
                                    else:
                                        cur_name = _safe_rna_name(obj_p, item_name)
                                        if cur_name in vl.objects:
                                            obj_p.hide_set(bool(orig_h), view_layer=vl)
                                except Exception as exc:
                                    vis_failed = True
                                    failed_layers_retry.append((int(vl_ptr), str(vl_name), bool(orig_h)))
                                    cleanup_errors.append(f"retry prep layer hide '{item_name}' ({vl_name}): {exc}")
                            if vis_failed:
                                next_item = dict(item)
                                if failed_layers_retry:
                                    next_item["layer_hides"] = failed_layers_retry
                                still_pending_prep.append(next_item)
                    elif kind == "frame":
                        sc_name = str(item.get("scene_name", "") or "?")
                        sc_p = _find_scene_by_ptr_or_name(int(item.get("scene_ptr", 0)), sc_name)
                        if sc_p is None:
                            if not allow_missing_target:
                                still_pending_prep.append(item)
                                cleanup_errors.append(f"retry prep frame_set scene '{sc_name}' missing.")
                        else:
                            try:
                                sc_p.frame_set(int(item["frame"]), subframe=float(item.get("subframe", 0.0)))
                                vl_ptr = int(item.get("view_layer_ptr", 0))
                                vl_name = str(item.get("view_layer_name", "") or "")
                                if vl_ptr:
                                    vl_p = _find_view_layer_by_ptr_or_name(sc_p, vl_ptr, vl_name)
                                    if vl_p is None:
                                        if not allow_missing_target:
                                            raise RuntimeError(f"view_layer '{vl_name}' missing for frame update")
                                    else:
                                        vl_p.update()
                            except Exception as exc:
                                still_pending_prep.append(item)
                                cleanup_errors.append(f"retry prep frame_set({item.get('frame')}): {exc}")
                self._pending_prep_restores = still_pending_prep

            # Release large NumPy runtime buffers & clear shm_name (Minor #6)
            self._release_runtime_buffers()
            self._pending_cleanup = bool(cleanup_errors)
            self._last_cleanup_errors = list(cleanup_errors)
        finally:
            self.state = STATE_IDLE

        ok = len(cleanup_errors) == 0
        if not ok and not error_message:
            self.last_error = "; ".join(cleanup_errors)
        if self._m5_normals_diag.get("state") not in ("OFF", "LEGACY_FALLBACK"):
            self._set_m5_normals_status({**self._m5_normals_diag, "state": "STOPPED"})
        final_msg = error_message if error_message else (f"Stopped ({reason})" if ok else f"Cleanup error: {cleanup_errors[0]}")
        self._sync_scene_ui_props(status=final_msg, fps=0.0, worker_ms=0.0)
        _tag_view3d_redraw()

        out: dict[str, Any] = {
            "ok": ok,
            "state": self.state,
            "reason": self.stop_reason,
            "cleanup_errors": cleanup_errors,
            "frames_sent": self.frames_sent,
            "frames_received": self.frames_received,
            "hot_param_updates": self.hot_param_updates_sent,
            "reset_jumps": self.reset_jumps_sent,
            "dg_filtered_preview_self": self.dg_filtered_preview_self,
            "dg_source_triggers": self.dg_source_triggers,
        }
        if not ok:
            out["error"] = "; ".join(cleanup_errors)
        return out

    def status_dict(self) -> dict[str, Any]:
        lf = self._last_frame
        is_active = self.state in (STATE_PREPARING, STATE_RUNNING, STATE_PAUSED)
        return {
            "active": is_active,
            "state": self.state,
            "session_generation": int(self.session_generation),
            "pending_cleanup": bool(self._pending_cleanup),
            "cleanup_errors": list(self._last_cleanup_errors),
            "stop_reason": self.stop_reason,
            "last_error": self.last_error,
            "backend": self.backend_used,
            "adapter": self.adapter_name,
            "worker_python": self.worker_python,
            "body": self.body_name,
            "preview_object": self.preview_obj_name if is_active else "",
            "cages": list(self.cage_names),
            "cache_hit": bool(self.cache_hit),
            "shm_name": self.shm_name if is_active else "",
            "fps": round(float(self._fps_ema), 2),
            "worker_ms": round(float(lf.worker_ms), 3) if lf is not None else 0.0,
            "min_j": round(float(lf.min_j), 4) if lf is not None else 1.0,
            "inverted_tets": int(lf.inverted_tets) if lf is not None else 0,
            "param_rev": int(lf.param_rev) if lf is not None else 0,
            "frames_sent": int(self.frames_sent),
            "frames_received": int(self.frames_received),
            "hot_param_updates": int(self.hot_param_updates_sent),
            "m5_normals": dict(self._m5_normals_diag),
            "reset_jumps": int(self.reset_jumps_sent),
            "dg_total_callbacks": int(self.dg_total_callbacks),
            "dg_filtered_preview_self": int(self.dg_filtered_preview_self),
            "dg_suppressed_reentrant": int(self.dg_suppressed_reentrant),
            "dg_source_triggers": int(self.dg_source_triggers),
            "fc_triggers": int(self.fc_triggers),
            "undo_pre_triggered": bool(self.undo_pre_triggered),
            "undo_post_swept": bool(self.undo_post_swept),
            "redo_post_swept": bool(self.redo_post_swept),
            "render_pre_triggered": bool(self.render_pre_triggered),
            "save_pre_triggered": bool(self.save_pre_triggered),
            "crash_detected": bool(self.crash_detected),
        }


# ---------------------------------------------------------------------------
# Module-level singleton session accessors
# ---------------------------------------------------------------------------

_SESSION = LivePreviewSession()


def get_live_preview_session() -> LivePreviewSession:
    return _SESSION


def is_live_preview_active() -> bool:
    return _SESSION.state in (STATE_PREPARING, STATE_RUNNING, STATE_PAUSED)


def start_live_preview_session(
    context: bpy.types.Context,
    *,
    worker_python: str | Path | None = None,
    backend: str | None = None,
) -> dict[str, Any]:
    _require_main_thread("start_live_preview_session")
    return _SESSION.start(context, worker_python=worker_python, backend=backend)


def start_live_preview_session_async(
    context: bpy.types.Context,
    *,
    worker_python: str | Path | None = None,
    backend: str | None = None,
    on_complete: Any = None,
) -> dict[str, Any]:
    _require_main_thread("start_live_preview_session_async")
    return _SESSION.start_async(context, worker_python=worker_python, backend=backend, on_complete=on_complete)


def stop_live_preview_session(*, reason: str = "STOP") -> dict[str, Any]:
    _require_main_thread("stop_live_preview_session")
    return _SESSION.stop(reason=reason)


def ensure_live_preview_stopped(
    context: bpy.types.Context | None = None,
    reason: str = "workflow_guard",
    *,
    require_clean: bool = True,
) -> dict[str, Any]:
    """Unified main-thread lifecycle guard that cleanly stops Live Preview if active or pending cleanup.

    Fast-paths with zero side effects when Live Preview is inactive and clean.
    Returns a structured dict containing ``ok``, ``was_active``, ``cleanup_errors``, and ``reason``
    (plus ``error`` when ``ok`` is False).
    """
    _require_main_thread("ensure_live_preview_stopped")
    session = get_live_preview_session()
    ctx = context if context is not None else getattr(bpy, "context", None)
    scene = getattr(ctx, "scene", None) if ctx is not None else None
    settings = getattr(scene, "nedo_settings", None) if scene is not None else None

    session_active = bool(is_live_preview_active())
    flag_active = bool(getattr(settings, "live_preview_active", False)) if settings is not None else False
    pending_cleanup = bool(getattr(session, "_pending_cleanup", False))
    was_active = session_active or flag_active or pending_cleanup

    if not was_active:
        return {
            "ok": True,
            "was_active": False,
            "cleanup_errors": [],
            "reason": str(reason),
        }

    stop_res = stop_live_preview_session(reason=reason)
    cleanup_errors = [str(e) for e in (stop_res.get("cleanup_errors") or ())]
    stop_ok = bool(stop_res.get("ok", False))

    if stop_ok and settings is not None and bool(getattr(settings, "live_preview_active", False)):
        try:
            settings.live_preview_active = False
        except Exception as exc:
            cleanup_errors.append(f"clear settings.live_preview_active: {exc}")
            stop_ok = False

    still_active = bool(is_live_preview_active())
    still_pending = bool(getattr(session, "_pending_cleanup", False))
    still_flagged = bool(getattr(settings, "live_preview_active", False)) if settings is not None else False
    if stop_ok:
        if still_flagged:
            cleanup_errors.append("live preview scene flag remained active.")
        if still_active:
            cleanup_errors.append(f"live preview session remained active (state={getattr(session, 'state', '?')}).")
        if still_pending and not cleanup_errors:
            cleanup_errors.append("live preview session still has pending cleanup items.")

    if require_clean:
        ok = stop_ok and (not cleanup_errors) and (not still_active) and (not still_pending) and (not still_flagged)
    else:
        ok = not still_active and not still_flagged

    out: dict[str, Any] = {
        "ok": ok,
        "was_active": True,
        "cleanup_errors": cleanup_errors,
        "reason": str(reason),
    }
    if not ok:
        err_msg = str(stop_res.get("error") or "; ".join(cleanup_errors) or "unknown live preview cleanup error")
        out["error"] = err_msg
    return out


def reset_live_preview_session(context: bpy.types.Context | None = None, *, wait_ack: bool = False) -> bool:
    _require_main_thread("reset_live_preview_session")
    return _SESSION.reset(context, wait_ack=wait_ack)


def get_live_preview_status() -> dict[str, Any]:
    return _SESSION.status_dict()
