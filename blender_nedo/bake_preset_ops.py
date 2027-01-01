# SPDX-License-Identifier: Apache-2.0
"""Thin Blender operators for offline bake presets and sampled diagnostics."""
from __future__ import annotations

import json
import os

import bpy
from bpy.props import EnumProperty, StringProperty


def _resolve_sample_filepath(filepath, context) -> str:
    """Resolve and validate sample JSON paths, including Blender '//' relative paths."""
    from .i18n import tr

    path = str(filepath or "").strip()
    if not path:
        raise ValueError(tr(context, "closeup_measure_empty_path"))
    if path.startswith("//"):
        if not bpy.data.is_saved:
            raise ValueError(tr(context, "closeup_measure_unsaved_path"))
        return os.path.normpath(bpy.path.abspath(path))
    return path


class NEDO_OT_apply_bake_preset(bpy.types.Operator):
    bl_idname = "nedo.apply_bake_preset"
    bl_label = "Apply Offline Bake Preset"
    bl_description = "Change only the preset controls; does not start a solve or alter geometry"
    bl_options = {"REGISTER", "UNDO"}

    preset_name: EnumProperty(items=(
        ("STANDARD", "Standard", "Restore standard bake settings"),
        ("LONG_DANCE", "Long Dance", "Opt-in offline long dance preparation and contact settings"),
        ("CLOSEUP_HIGH_PRECISION", "Closeup High Precision", "Offline closeup quality settings"),
    ))

    @classmethod
    def poll(cls, context):
        settings = getattr(getattr(context, "scene", None), "nedo_settings", None)
        return settings is not None and not settings.is_running

    def execute(self, context):
        from .api import apply_bake_preset
        from .i18n import tr
        result = apply_bake_preset(self.preset_name, context=context)
        if not result.get("ok"):
            self.report({"ERROR"}, str(result.get("error", "Preset refused")))
            return {"CANCELLED"}
        self.report({"INFO"}, tr(context, "bake_preset_applied"))
        return {"FINISHED"}


class NEDO_OT_measure_closeup(bpy.types.Operator):
    bl_idname = "nedo.measure_closeup"
    bl_label = "Measure Closeup Samples"
    bl_description = "Measure explicitly supplied JSON trajectory and geometry in meters; no simulation"
    filepath: StringProperty(name="Sample JSON", subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        from . import api
        from .i18n import tr
        settings = context.scene.nedo_settings
        try:
            filepath = _resolve_sample_filepath(self.filepath, context)
            # Bounded same-handle read: no unbounded file read or user-provided shape allocation.
            limit = 16 * 1024 * 1024
            with open(filepath, "rb") as handle:
                raw = handle.read(limit + 1)
            if len(raw) > limit:
                raise ValueError("Sample JSON exceeds 16 MiB; use API for larger samples.")
            payload = json.loads(raw)
            if not isinstance(payload, dict) or "context" in payload:
                raise ValueError("Sample JSON must be a measurement argument object.")
            result = api.measure_closeup(**payload, context=context)
        except Exception as exc:
            result = {"op": "api.measure_closeup", "ok": False, "error": str(exc)}
            api._store_last_report(settings, result)
        if not result.get("ok", False):
            self.report({"ERROR"}, str(result.get("error", "Measurement refused")))
            return {"CANCELLED"}
        self.report({"INFO"}, tr(context, "closeup_measure_done"))
        return {"FINISHED"}
