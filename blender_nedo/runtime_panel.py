# SPDX-License-Identifier: Apache-2.0
"""Blender-facing managed runtime operations. Import and draw never launch a process."""
from __future__ import annotations

import os
import threading
import textwrap
from typing import NamedTuple

import bpy

from .i18n import tr

_ACTIVE = frozenset({"queued", "installing", "checking", "cancelling"})
_UNSAVED_PATH_KEYS = frozenset({"managed_unsaved_root_path", "managed_unsaved_lut_path"})
_hardware = {}
_detecting = False
_timer_active = False
_enabled = False
_last_rejection = None
_preference_receipt = None


def _main_thread():
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Managed runtime Blender operations require the main thread")


class _UnsavedPreferencePath(ValueError):
    pass


class _ResolvedPreferencePath(NamedTuple):
    path: str | None
    unsaved_relative: bool = False


def _is_blend_saved() -> bool:
    data = getattr(bpy, "data", None)
    if data is None:
        return False
    is_saved = getattr(data, "is_saved", None)
    if isinstance(is_saved, bool):
        return is_saved
    filepath = getattr(data, "filepath", "")
    return isinstance(filepath, str) and bool(filepath.strip())


def _resolve_preference_path(
    raw_value: str | os.PathLike | None,
    *,
    expand: bool = True,
    unsaved_key: str | None = None,
) -> _ResolvedPreferencePath:
    """Resolve a Blender DIR_PATH preference on the main thread.

    Empty values resolve to ``(None, False)``. Blender ``//`` relative paths
    require a saved ``.blend`` file: when unsaved, raise
    ``_UnsavedPreferencePath(unsaved_key)`` if ``unsaved_key`` is given, or
    return ``(None, True)`` so callers show an actionable warning/error instead
    of sending an unanchored ``//`` path to background workers; when saved and
    ``expand=True``, expand via ``bpy.path.abspath()`` on the main thread and
    normalize with ``os.path.normpath()``. Non-``//`` values are returned
    trimmed as-is so backend validation rules remain intact.
    """
    _main_thread()
    if raw_value is None:
        return _ResolvedPreferencePath(None, False)
    if isinstance(raw_value, (str, os.PathLike)):
        raw = str(os.fspath(raw_value)).strip()
    else:
        raw = ""
    if not raw:
        return _ResolvedPreferencePath(None, False)
    if raw.startswith("//"):
        if not _is_blend_saved():
            if unsaved_key is not None:
                raise _UnsavedPreferencePath(unsaved_key)
            return _ResolvedPreferencePath(None, True)
        if not expand:
            return _ResolvedPreferencePath(None, False)
        expanded = str(bpy.path.abspath(raw) or "").strip()
        if not expanded:
            if unsaved_key is not None:
                raise _UnsavedPreferencePath(unsaved_key)
            return _ResolvedPreferencePath(None, True)
        return _ResolvedPreferencePath(os.path.normpath(expanded), False)
    return _ResolvedPreferencePath(raw, False)


def _reject_preference_path(operator, context, key):
    global _last_rejection
    message = tr(context, key)
    _last_rejection = {"ok": False, "state": "rejected", "reason": key, "message": message}
    operator.report({"ERROR"}, message)
    return {"CANCELLED"}


def _redraw():
    wm = getattr(bpy.context, "window_manager", None)
    for window in getattr(wm, "windows", ()):
        for area in getattr(getattr(window, "screen", None), "areas", ()):
            if area.type in {"PREFERENCES", "VIEW_3D"}:
                area.tag_redraw()


def _preferences(context=None):
    from .properties import get_addon_preferences
    return get_addon_preferences(context)


def _poll(context=None):
    """Only called on Blender's main thread; never perform network/process work."""
    global _preference_receipt
    _main_thread()
    from . import runtime_bootstrap
    result = dict(runtime_bootstrap.get_managed_runtime_status())
    if result.get("state") == "succeeded":
        prefs = _preferences(context)
        if prefs is not None:
            # A successful or preserved-path receipt is stable for this install;
            # later polls must not lose the original outcome by replacing it
            # with "already processed" from the core.
            if (_preference_receipt is None or not _preference_receipt.get("ok", False)
                    or _preference_receipt.get("install_id") != result.get("install_id")):
                _preference_receipt = runtime_bootstrap.apply_managed_runtime_result(prefs, dict(result))
            result["preferences"] = dict(_preference_receipt)
    return result


def _tick():
    global _timer_active
    if not _enabled:
        _timer_active = False
        return None
    try:
        state = _poll().get("state")
        _redraw()
        if _detecting or state in _ACTIVE:
            return 0.35
    except Exception:
        # Unregister naturally rather than touching unloaded RNA or spinning.
        _timer_active = False
        return None
    _timer_active = False
    return None


def _start_polling():
    global _timer_active
    if _enabled and not _timer_active and not bpy.app.background:
        bpy.app.timers.register(_tick, first_interval=0.15, persistent=True)
        _timer_active = True


def detect_gpu_hardware(*, base_dir=None):
    from .runtime_hardware import detect_gpu_hardware as probe
    return probe(base_dir=base_dir)


def install(profile, *, install_root=None, overwrite=False, authorized=False, lut_path=None):
    global _last_rejection
    _main_thread()
    from .runtime_bootstrap import install_managed_runtime
    if authorized is not True:
        return {"ok": False, "state": "rejected", "message": "Explicit authorization is required"}
    # Blender's own offline choice is an additional independent consent gate.
    if getattr(bpy.app, "online_access", True) is False:
        _last_rejection = {
            "ok": False, "state": "rejected", "reason": "ONLINE_ACCESS_DISABLED",
            "message": "Blender online access is disabled; no downloads were started.",
            "offline_guidance": [
                "Use reviewed offline uv, Python and wheels in a separate environment.",
                "Set the resulting verified interpreter path manually in NeDO Preferences.",
            ],
        }
        return dict(_last_rejection)
    result = install_managed_runtime(
        profile, install_root=install_root, overwrite=overwrite,
        authorized=True, lut_path=lut_path,
    )
    _last_rejection = dict(result) if result.get("state") == "rejected" else None
    if result.get("state") in _ACTIVE or result.get("state") == "succeeded":
        _start_polling()
    return result


def cancel():
    _main_thread()
    from .runtime_bootstrap import cancel_managed_runtime_install
    result = cancel_managed_runtime_install()
    _start_polling()
    return result


def status(context=None):
    return _poll(context)


def _detect_async(base_dir):
    global _hardware, _detecting
    try:
        _hardware = detect_gpu_hardware(base_dir=base_dir)
    except Exception:
        # Do not echo arbitrary subprocess stderr or environment values.
        _hardware = {"probe_failed": True}
    finally:
        _detecting = False


class NEDO_OT_detect_gpu_hardware(bpy.types.Operator):
    bl_idname = "nedo.detect_gpu_hardware"
    bl_label = "Detect local hardware"
    bl_description = "Inspect hardware and local runtime availability; no downloads"

    def execute(self, context):
        global _detecting, _last_rejection
        if _detecting:
            return {"CANCELLED"}
        prefs = _preferences(context)
        resolved_root = _resolve_preference_path(getattr(prefs, "managed_runtime_root", ""))
        if resolved_root.unsaved_relative:
            return _reject_preference_path(self, context, "managed_unsaved_root_path")
        if _last_rejection and _last_rejection.get("reason") == "managed_unsaved_root_path":
            _last_rejection = None
        _detecting = True
        threading.Thread(target=_detect_async, args=(resolved_root.path,), daemon=True).start()
        _start_polling()
        return {"FINISHED"}


class NEDO_OT_install_managed_runtime(bpy.types.Operator):
    bl_idname = "nedo.install_managed_runtime"
    bl_label = "Install managed runtime"
    bl_description = "With approval, download dependencies into a separate managed Python environment"

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        prefs = _preferences(context)
        if prefs is None:
            self.report({"ERROR"}, tr(context, "managed_no_preferences"))
            return {"CANCELLED"}
        profile = prefs.managed_runtime_profile
        resolved_root = _resolve_preference_path(getattr(prefs, "managed_runtime_root", ""))
        if resolved_root.unsaved_relative:
            return _reject_preference_path(self, context, "managed_unsaved_root_path")
        lut_path = None
        if profile == "LOCAL_AMD_OPENCL":
            resolved_lut = _resolve_preference_path(getattr(prefs, "managed_runtime_lut_path", ""))
            if resolved_lut.unsaved_relative:
                return _reject_preference_path(self, context, "managed_unsaved_lut_path")
            lut_path = resolved_lut.path
        try:
            result = install(
                profile,
                install_root=resolved_root.path,
                overwrite=prefs.managed_runtime_overwrite,
                authorized=True,
                lut_path=lut_path,
            )
        except Exception:
            self.report({"ERROR"}, tr(context, "managed_request_failed"))
            return {"CANCELLED"}
        if result.get("state") in {"failed", "cancelled", "rejected"} or result.get("ok") is False:
            message = tr(context, "managed_online_disabled") if result.get("reason") == "ONLINE_ACCESS_DISABLED" else str(result.get("message") or tr(context, "managed_request_failed"))
            self.report({"ERROR"}, message[:400])
            return {"CANCELLED"}
        return {"FINISHED"}


class NEDO_OT_cancel_managed_runtime_install(bpy.types.Operator):
    bl_idname = "nedo.cancel_managed_runtime_install"
    bl_label = "Cancel managed runtime install"

    def execute(self, context):
        cancel()
        return {"FINISHED"}


class NEDO_OT_get_managed_runtime_status(bpy.types.Operator):
    bl_idname = "nedo.get_managed_runtime_status"
    bl_label = "Refresh managed runtime status"

    def execute(self, context):
        status(context)
        _redraw()
        return {"FINISHED"}


def _lines(layout, value, *, width=46, limit=8, icon="NONE"):
    # Keep the sidebar compact; the complete sanitized diagnostic is in the API.
    lines = textwrap.wrap(str(value or ""), width=width)
    for idx, line in enumerate(lines[:limit]):
        if idx == 0 and icon != "NONE":
            layout.label(text=line, icon=icon)
        else:
            layout.label(text=line)


def draw_managed_runtime(layout, context, prefs):
    if prefs is None or not hasattr(prefs, "managed_runtime_profile"):
        return
    from .runtime_bootstrap import get_managed_runtime_status
    box = layout.box()
    box.label(text=tr(context, "managed_title"), icon="PREFERENCES")
    hardware = _hardware
    row = box.row()
    row.enabled = not _detecting
    row.operator("nedo.detect_gpu_hardware", text=tr(context, "managed_detect"), icon="VIEWZOOM")
    if _detecting:
        box.label(text=tr(context, "managed_detecting"))
    elif hardware.get("probe_failed"):
        box.label(text=tr(context, "managed_probe_failed"), icon="ERROR")
    elif hardware:
        for gpu in hardware.get("gpus", ()):
            _lines(box, gpu.get("name", ""))
        recommended = ", ".join(hardware.get("recommended_profiles", ()))
        _lines(box, tr(context, "managed_recommended") + ": " + recommended)
        _lines(box, tr(context, "managed_backend_hint") + ": " + ", ".join(hardware.get("recommended_backends", ())))
        if not hardware.get("uv_path"):
            _lines(box, tr(context, "managed_uv_missing"))
        for name, state in hardware.get("managed_runtimes", {}).items():
            if state.get("present"):
                box.label(text=name + ": " + tr(context, "managed_present"))
    else:
        _lines(box, tr(context, "managed_detect_hint"))

    current = get_managed_runtime_status()
    state = str(current.get("state", "idle"))
    active = state in _ACTIVE
    options = box.column()
    options.enabled = not active
    options.prop(prefs, "managed_runtime_profile", text=tr(context, "managed_profile"))
    options.prop(prefs, "managed_runtime_root", text=tr(context, "managed_root"))
    if _resolve_preference_path(getattr(prefs, "managed_runtime_root", ""), expand=False).unsaved_relative:
        _lines(options, tr(context, "managed_unsaved_root_path"), icon="ERROR")
    options.prop(prefs, "managed_runtime_overwrite", text=tr(context, "managed_overwrite"))
    if prefs.managed_runtime_profile == "LOCAL_AMD_OPENCL":
        options.prop(prefs, "managed_runtime_lut_path", text=tr(context, "managed_lut"))
        if _resolve_preference_path(getattr(prefs, "managed_runtime_lut_path", ""), expand=False).unsaved_relative:
            _lines(options, tr(context, "managed_unsaved_lut_path"), icon="ERROR")
    _lines(box, tr(context, "managed_confirm_hint"))
    if prefs.managed_runtime_profile != "LIVE_PREVIEW":
        _lines(box, tr(context, "managed_solver_hint"))
    if active:
        box.operator("nedo.cancel_managed_runtime_install", text=tr(context, "managed_cancel"), icon="X")
    else:
        install_row = box.row()
        install_row.operator_context = "INVOKE_DEFAULT"
        install_row.operator("nedo.install_managed_runtime", text=tr(context, "managed_install"), icon="IMPORT")
    box.operator("nedo.get_managed_runtime_status", text=tr(context, "managed_refresh"), icon="FILE_REFRESH")
    box.label(text=tr(context, "managed_state_" + state))
    if current.get("phase"):
        _lines(box, current["phase"], limit=2)
    if current.get("message"):
        _lines(box, current["message"], limit=4)
    if state == "succeeded" and _preference_receipt and _preference_receipt.get("install_id") == current.get("install_id"):
        if _preference_receipt.get("applied"):
            _lines(box, tr(context, "managed_preference_applied"))
        else:
            _lines(box, _preference_receipt.get("message", ""), limit=3)
    if current.get("log"):
        _lines(box, str(current["log"])[-400:], limit=5)
    if current.get("error_code") == "LIVE_PREVIEW_IPC_CHECK_FAILED":
        _lines(box, tr(context, "managed_ipc_failed"), limit=6)
    elif state == "failed":
        _lines(box, tr(context, "managed_offline_hint"))
    if _last_rejection:
        reason = _last_rejection.get("reason")
        if reason == "ONLINE_ACCESS_DISABLED":
            message = tr(context, "managed_online_disabled")
        elif reason in _UNSAVED_PATH_KEYS:
            message = tr(context, reason)
        else:
            message = _last_rejection.get("message", "")
        _lines(box, message)
        if reason == "ONLINE_ACCESS_DISABLED":
            _lines(box, tr(context, "managed_offline_hint"))


_CLASSES = (
    NEDO_OT_detect_gpu_hardware, NEDO_OT_install_managed_runtime,
    NEDO_OT_cancel_managed_runtime_install, NEDO_OT_get_managed_runtime_status,
)


def register():
    global _enabled
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    _enabled = True


def unregister():
    global _enabled, _timer_active
    _enabled = False
    # Disable polling first; never access freed RNA from the installer thread.
    if _timer_active and bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    _timer_active = False
    from .runtime_bootstrap import get_managed_runtime_status, cancel_managed_runtime_install
    if get_managed_runtime_status().get("state") in _ACTIVE:
        cancel_managed_runtime_install()
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
