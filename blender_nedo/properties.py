# SPDX-License-Identifier: Apache-2.0
"""Scene properties and AddonPreferences for NeDO Hybrid Physics (v0.4.0)."""

from __future__ import annotations

from contextlib import contextmanager
import re

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from .amd_opencl_client import invalidate_opencl_probe
from .i18n import default_ui_language, get_enum_items, tr


CLOTH_PRESETS: dict[str, dict[str, float]] = {
    "SPANDEX": {"density": 0.22, "stretch_scale": 1.5, "bending_ke": 5.0e-5},
    "COTTON": {"density": 0.18, "stretch_scale": 1.0, "bending_ke": 2.0e-4},
    "SILK": {"density": 0.08, "stretch_scale": 0.8, "bending_ke": 3.0e-5},
}

SOFT_PRESETS: dict[str, dict[str, float]] = {
    "SOFT_2KPA": {"young_modulus": 2000.0, "density": 940.0},
    "SOFT_4KPA": {"young_modulus": 4000.0, "density": 950.0},
    "MEDIUM_8KPA": {"young_modulus": 8000.0, "density": 980.0},
    "FIRM_13KPA": {"young_modulus": 13500.0, "density": 960.0},
    "FIRM_15KPA": {"young_modulus": 15000.0, "density": 1020.0},
}

_SOFT_KPA_MIN = 1.0
_SOFT_KPA_MAX = 100.0
_SOFT_PA_MIN = _SOFT_KPA_MIN * 1000.0
_SOFT_PA_MAX = _SOFT_KPA_MAX * 1000.0
_TISSUE_DEFAULT_SURFACE_SOFTNESS = 0.60
_TISSUE_DEFAULT_CORE_FIRMNESS = 0.55
_TISSUE_DEFAULT_UPPER_SUPPORT = 0.35
_SYNCING_SOFT_PROPS: bool = False


@contextmanager
def suspend_soft_mirror_sync():
    """Temporarily suspend L/R soft-item mirror callbacks during programmatic cage initialization."""
    global _SYNCING_SOFT_PROPS
    previous = _SYNCING_SOFT_PROPS
    _SYNCING_SOFT_PROPS = True
    try:
        yield
    finally:
        _SYNCING_SOFT_PROPS = previous

_SIDE_TOKEN_RE = re.compile(
    r"(?:(?<=[^A-Za-z])|^)(left|right)(?![A-Za-z])"
    r"|(?:(?<=[^A-Za-z])|^)(LEFT|RIGHT)(?![A-Za-z])"
    r"|(?:(?<=[^A-Z])|^)(Left|Right)(?![a-z])"
    r"|(?<=[._\- ])([LRlr])(?=[._\- ]|$)"
    r"|^([LRlr])(?=[._\- ])"
)
_SIDE_SWAP: dict[str, str] = {
    "L": "R",
    "R": "L",
    "l": "r",
    "r": "l",
    "Left": "Right",
    "Right": "Left",
    "left": "right",
    "right": "left",
    "LEFT": "RIGHT",
    "RIGHT": "LEFT",
}


def _clamp_kpa(value: float) -> float:
    return max(_SOFT_KPA_MIN, min(_SOFT_KPA_MAX, float(value)))


def _opposite_side_name(name: str) -> str | None:
    """Return opposite L/R paired name if a side token is present, else None."""
    if not name:
        return None
    swapped = _SIDE_TOKEN_RE.sub(lambda m: _SIDE_SWAP[m.group(0)], name)
    return swapped if swapped != name else None


def _resolve_settings_for_soft_item(
    item: "NedoSoftItem",
    context: bpy.types.Context | None,
) -> "NedoSceneSettings | None":
    owner = getattr(item, "id_data", None)
    settings = getattr(owner, "nedo_settings", None)
    if settings is not None:
        return settings
    scene = getattr(context, "scene", None) if context is not None else getattr(bpy, "context", None)
    if scene is not None and not isinstance(scene, bpy.types.Scene):
        scene = getattr(scene, "scene", None)
    return getattr(scene, "nedo_settings", None) if scene is not None else None


def _obj_pointer(obj: bpy.types.Object | None) -> int | None:
    if obj is None:
        return None
    try:
        return int(obj.as_pointer())
    except Exception:
        return id(obj)


def _find_mirror_soft_items(
    item: "NedoSoftItem",
    context: bpy.types.Context | None,
) -> list["NedoSoftItem"]:
    """Return the unique paired opposite-side NedoSoftItem on the same target body when mirror sync is on."""
    settings = _resolve_settings_for_soft_item(item, context)
    if settings is None or not getattr(settings, "soft_mirror_sync", True):
        return []

    cage_name = item.cage_obj.name if item.cage_obj is not None else ""
    vg_name = str(item.target_vgroup or "")
    opp_cage = _opposite_side_name(cage_name)
    opp_vg = _opposite_side_name(vg_name)
    if opp_cage is None and opp_vg is None:
        return []

    try:
        self_ptr = item.as_pointer()
    except Exception:
        self_ptr = id(item)
    self_body_ptr = _obj_pointer(getattr(item, "target_body_obj", None))

    cage_matches: list["NedoSoftItem"] = []
    vg_matches: list["NedoSoftItem"] = []
    for other in settings.soft_items:
        try:
            other_ptr = other.as_pointer()
        except Exception:
            other_ptr = id(other)
        if other_ptr == self_ptr or other == item:
            continue
        if _obj_pointer(getattr(other, "target_body_obj", None)) != self_body_ptr:
            continue
        other_cage = other.cage_obj.name if other.cage_obj is not None else ""
        other_vg = str(other.target_vgroup or "")
        if opp_cage is not None and other_cage == opp_cage:
            cage_matches.append(other)
        if opp_vg is not None and other_vg == opp_vg:
            vg_matches.append(other)

    if cage_matches:
        return cage_matches if len(cage_matches) == 1 else []
    if vg_matches:
        return vg_matches if len(vg_matches) == 1 else []
    return []


def _poll_mesh_object(self, obj: bpy.types.Object) -> bool:
    return obj is not None and obj.type == "MESH"


def _on_cloth_preset_update(self: "NedoClothItem", context: bpy.types.Context) -> None:
    preset = CLOTH_PRESETS.get(self.preset)
    if preset is not None:
        self.density = preset["density"]
        self.stretch_scale = preset["stretch_scale"]
        self.bending_ke = preset["bending_ke"]


def _on_soft_preset_update(self: "NedoSoftItem", context: bpy.types.Context) -> None:
    global _SYNCING_SOFT_PROPS
    if _SYNCING_SOFT_PROPS:
        return
    _SYNCING_SOFT_PROPS = True
    try:
        preset = SOFT_PRESETS.get(self.preset)
        if preset is not None:
            pa = float(preset["young_modulus"])
            kpa = _clamp_kpa(pa / 1000.0)
            dens = float(preset["density"])
            self.young_modulus = pa
            self.young_modulus_kpa = kpa
            self.density = dens
            for twin in _find_mirror_soft_items(self, context):
                twin.preset = self.preset
                twin.young_modulus = pa
                twin.young_modulus_kpa = kpa
                twin.density = dens
        else:
            for twin in _find_mirror_soft_items(self, context):
                twin.preset = self.preset
    finally:
        _SYNCING_SOFT_PROPS = False


def _on_soft_kpa_update(self: "NedoSoftItem", context: bpy.types.Context) -> None:
    global _SYNCING_SOFT_PROPS
    if _SYNCING_SOFT_PROPS:
        return
    _SYNCING_SOFT_PROPS = True
    try:
        kpa = _clamp_kpa(self.young_modulus_kpa)
        pa = kpa * 1000.0
        self.young_modulus = pa
        cur_preset = SOFT_PRESETS.get(self.preset)
        if cur_preset is not None and abs(kpa - cur_preset["young_modulus"] / 1000.0) > 0.01:
            self.preset = "CUSTOM"
        for twin in _find_mirror_soft_items(self, context):
            twin.young_modulus_kpa = kpa
            twin.young_modulus = pa
            twin.preset = self.preset
    finally:
        _SYNCING_SOFT_PROPS = False


def _on_soft_young_modulus_update(self: "NedoSoftItem", context: bpy.types.Context) -> None:
    global _SYNCING_SOFT_PROPS
    if _SYNCING_SOFT_PROPS:
        return
    _SYNCING_SOFT_PROPS = True
    try:
        kpa = _clamp_kpa(float(self.young_modulus) / 1000.0)
        pa = kpa * 1000.0
        self.young_modulus = pa
        self.young_modulus_kpa = kpa
        cur_preset = SOFT_PRESETS.get(self.preset)
        if cur_preset is not None and abs(pa - cur_preset["young_modulus"]) > 10.0:
            self.preset = "CUSTOM"
        for twin in _find_mirror_soft_items(self, context):
            twin.young_modulus = pa
            twin.young_modulus_kpa = kpa
            twin.preset = self.preset
    finally:
        _SYNCING_SOFT_PROPS = False


def _on_soft_density_update(self: "NedoSoftItem", context: bpy.types.Context) -> None:
    global _SYNCING_SOFT_PROPS
    if _SYNCING_SOFT_PROPS:
        return
    _SYNCING_SOFT_PROPS = True
    try:
        dens = float(self.density)
        for twin in _find_mirror_soft_items(self, context):
            twin.density = dens
    finally:
        _SYNCING_SOFT_PROPS = False


def _on_soft_gravity_scale_update(self: "NedoSoftItem", context: bpy.types.Context) -> None:
    global _SYNCING_SOFT_PROPS
    if _SYNCING_SOFT_PROPS:
        return
    _SYNCING_SOFT_PROPS = True
    try:
        scale = float(self.gravity_scale)
        for twin in _find_mirror_soft_items(self, context):
            twin.gravity_scale = scale
    finally:
        _SYNCING_SOFT_PROPS = False


def _on_soft_tissue_preset_update(self: "NedoSoftItem", context: bpy.types.Context) -> None:
    global _SYNCING_SOFT_PROPS
    if _SYNCING_SOFT_PROPS:
        return
    _SYNCING_SOFT_PROPS = True
    try:
        preset = str(self.tissue_preset)
        for twin in _find_mirror_soft_items(self, context):
            twin.tissue_preset = preset
    finally:
        _SYNCING_SOFT_PROPS = False


def _on_soft_tissue_surface_softness_update(self: "NedoSoftItem", context: bpy.types.Context) -> None:
    global _SYNCING_SOFT_PROPS
    if _SYNCING_SOFT_PROPS:
        return
    _SYNCING_SOFT_PROPS = True
    try:
        val = float(self.tissue_surface_softness)
        for twin in _find_mirror_soft_items(self, context):
            twin.tissue_surface_softness = val
    finally:
        _SYNCING_SOFT_PROPS = False


def _on_soft_tissue_core_firmness_update(self: "NedoSoftItem", context: bpy.types.Context) -> None:
    global _SYNCING_SOFT_PROPS
    if _SYNCING_SOFT_PROPS:
        return
    _SYNCING_SOFT_PROPS = True
    try:
        val = float(self.tissue_core_firmness)
        for twin in _find_mirror_soft_items(self, context):
            twin.tissue_core_firmness = val
    finally:
        _SYNCING_SOFT_PROPS = False


def _on_soft_tissue_upper_support_update(self: "NedoSoftItem", context: bpy.types.Context) -> None:
    global _SYNCING_SOFT_PROPS
    if _SYNCING_SOFT_PROPS:
        return
    _SYNCING_SOFT_PROPS = True
    try:
        val = float(self.tissue_upper_support)
        for twin in _find_mirror_soft_items(self, context):
            twin.tissue_upper_support = val
    finally:
        _SYNCING_SOFT_PROPS = False


def _on_auto_cage_preset_update(self: "NedoSceneSettings", context: bpy.types.Context) -> None:
    global _SYNCING_SOFT_PROPS
    if _SYNCING_SOFT_PROPS:
        return
    _SYNCING_SOFT_PROPS = True
    try:
        preset = SOFT_PRESETS.get(self.auto_cage_preset)
        if preset is not None:
            self.auto_cage_young_kpa = _clamp_kpa(preset["young_modulus"] / 1000.0)
    finally:
        _SYNCING_SOFT_PROPS = False


def _on_auto_cage_kpa_update(self: "NedoSceneSettings", context: bpy.types.Context) -> None:
    global _SYNCING_SOFT_PROPS
    if _SYNCING_SOFT_PROPS:
        return
    _SYNCING_SOFT_PROPS = True
    try:
        kpa = float(self.auto_cage_young_kpa)
        cur_preset = SOFT_PRESETS.get(self.auto_cage_preset)
        if cur_preset is not None and abs(kpa - cur_preset["young_modulus"] / 1000.0) > 0.01:
            self.auto_cage_preset = "CUSTOM"
    finally:
        _SYNCING_SOFT_PROPS = False


def _on_soft_influence_update(self: "NedoSceneSettings", context: bpy.types.Context) -> None:
    factor = max(0.0, min(1.0, float(self.soft_cache_influence)))
    targets: list[bpy.types.Object] = []
    if self.body_object is not None:
        targets.append(self.body_object)
    for item in self.soft_items:
        if item.target_body_obj is not None:
            targets.append(item.target_body_obj)

    seen: set[int] = set()
    updated = False
    for obj in targets:
        try:
            ptr = obj.as_pointer()
        except Exception:
            ptr = id(obj)
        if ptr in seen:
            continue
        seen.add(ptr)
        obj_changed = False
        for mod in getattr(obj, "modifiers", ()):
            if mod.type == "MESH_CACHE" and mod.name.startswith("NeDO_SoftBody"):
                mod.factor = factor
                obj_changed = True
                updated = True
        if obj_changed:
            try:
                obj.update_tag()
            except Exception:
                pass

    if updated and context is not None:
        view_layer = getattr(context, "view_layer", None)
        if view_layer is not None:
            try:
                view_layer.update()
            except Exception:
                pass


def _on_body_object_update(self: "NedoSceneSettings", context: bpy.types.Context) -> None:
    """Clear stale body-specific vertex-group names when body_object changes."""
    body = self.body_object
    valid_vgs = (
        set(body.vertex_groups.keys()) if (body is not None and body.type == "MESH") else set()
    )
    if self.proxy_collider_vgroup and self.proxy_collider_vgroup not in valid_vgs:
        self.proxy_collider_vgroup = ""
        if self.proxy_collider_scope in {"INCLUDE_VGROUP", "EXCLUDE_VGROUP"}:
            self.proxy_collider_scope = "FULL_BODY"
    if self.recess_vgroup and self.recess_vgroup not in valid_vgs:
        self.recess_vgroup = ""
    if self.auto_cage_vgroup_l and self.auto_cage_vgroup_l not in valid_vgs:
        self.auto_cage_vgroup_l = ""
    if self.auto_cage_vgroup_r and self.auto_cage_vgroup_r not in valid_vgs:
        self.auto_cage_vgroup_r = ""


def _on_follower_anti_poke_update(self: "NedoSceneSettings", context: bpy.types.Context) -> None:
    """Reset local_smooth_iterations when anti-poke prerequisites are cleared or disabled."""
    poke_group = str(getattr(self, "follower_anti_poke_group", "") or "").strip()
    clearance_mm = float(getattr(self, "follower_clearance_mm", 0.0))
    if not (poke_group and clearance_mm > 0.0) and self.local_smooth_iterations != 0:
        self.local_smooth_iterations = 0


def _on_language_update(self: "NedoSceneSettings", context: bpy.types.Context) -> None:
    wm = getattr(context, "window_manager", None)
    if wm is None:
        return
    for window in wm.windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            if area.type in ("VIEW_3D", "PREFERENCES"):
                area.tag_redraw()


def _on_selection_brush_radius_update(self: "NedoSceneSettings", context: bpy.types.Context) -> None:
    ws = getattr(context, "workspace", None)
    if ws is None:
        return
    try:
        tool = ws.tools.from_space_view3d_mode("EDIT_MESH", create=True)
        if tool is not None:
            props = tool.operator_properties("view3d.select_circle")
            props.radius = max(5, min(200, int(self.selection_brush_radius)))
    except Exception:
        pass


# Dynamic bilingual EnumProperty item callbacks (returning immutable module-level tuples)
def _items_execution_mode(self, context):
    return get_enum_items("execution_mode", context)


def _items_local_device(self, context):
    return get_enum_items("local_device", context)


def _items_recess_mode(self, context):
    # Both locales and the default-locale fallback share the saved RNA enum order.
    return get_enum_items("recess_mode", context)


def _items_auto_cage_region(self, context):
    return get_enum_items("auto_cage_region", context)


def _items_proxy_collider_scope(self, context):
    return get_enum_items("proxy_collider_scope", context)


def _items_auto_cage_preset(self, context):
    return get_enum_items("auto_cage_preset", context)


def _items_soft_preset(self, context):
    return get_enum_items("soft_preset", context)


def _items_tissue_preset(self, context):
    return get_enum_items("tissue_preset", context)


def _items_cloth_preset(self, context):
    return get_enum_items("cloth_preset", context)


def _items_pin_mode(self, context):
    return get_enum_items("pin_mode", context)


def _items_pin_attachment_mode(self, context):
    return get_enum_items("pin_attachment_mode", context)


def _items_pin_axes(self, context):
    return get_enum_items("pin_axes", context)


def _items_normalization_mode(self, context):
    return get_enum_items("normalization_mode", context)


def _items_closeup_volume_mode(self, context):
    return get_enum_items("closeup_volume_mode", context)


def _items_ui_mode(self, context):
    return get_enum_items("ui_mode", context)


def _items_express_garment_type(self, context):
    return get_enum_items("express_garment_type", context)


def _items_express_test_motion(self, context):
    return get_enum_items("express_test_motion", context)


def _items_express_camera_framing(self, context):
    return get_enum_items("express_camera_framing", context)


def _items_live_preview_backend(self, context):
    return get_enum_items("live_preview_backend", context)


def _items_rigid_accessory_parent(self, context):
    return get_enum_items("rigid_accessory_parent", context)


def get_addon_preferences(context: bpy.types.Context | None = None) -> "NedoAddonPreferences | None":
    """Return NedoAddonPreferences safely for both extension and standalone imports."""
    ctx = context if context is not None else bpy.context
    if ctx is None or not hasattr(ctx, "preferences"):
        return None
    addons = ctx.preferences.addons
    addon = addons.get(__package__)
    if addon is None and "." in (__package__ or ""):
        addon = addons.get(__package__.rsplit(".", 1)[-1])
    if addon is None:
        return None
    return addon.preferences


def amd_opencl_experimental_normalization_enabled(prefs) -> bool:
    """An extra user-local opt-in, not a capability granted by a scene or job."""
    return (
        getattr(prefs, "amd_opencl_enabled", False) is True
        and getattr(prefs, "amd_opencl_experimental_normalization", False) is True
    )


def resolve_sync_dir(context: bpy.types.Context, settings: "NedoSceneSettings") -> str:
    """Resolve active sync directory from Scene settings, falling back to AddonPreferences."""
    raw = (settings.sync_dir or "").strip()
    if not raw:
        prefs = get_addon_preferences(context)
        if prefs is not None:
            raw = (prefs.default_sync_dir or "").strip()
    if not raw:
        return ""
    return bpy.path.abspath(raw)


def _invalidate_amd_opencl(self, context) -> None:
    invalidate_opencl_probe()


def _items_managed_runtime_profile(self, context):
    return get_enum_items("managed_runtime_profile", context)


class NedoAddonPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    default_sync_dir: StringProperty(
        name="Default Sync Directory",
        description="Default local or Google Drive sync directory for inbox/outbox NeDO jobs",
        subtype="DIR_PATH",
        default="",
    )

    gpudock_python_path: StringProperty(
        name="GPUDock Python",
        description=(
            "Optional path to the gpudock-core Python executable. "
            "Leave blank to auto-detect uv's gpudock-core installation."
        ),
        subtype="FILE_PATH",
        default="",
    )

    nedo_repo_dir: StringProperty(
        name="NeDO Repo Folder",
        description=(
            "Optional path to the local nedo_blender repository containing worker/gpudock_bridge.py. "
            "Leave blank to auto-detect."
        ),
        subtype="DIR_PATH",
        default="",
    )

    gpudock_gpu_order: StringProperty(
        name="Colab GPU Priority",
        description="Comma-separated Colab GPU fallback order (e.g. L4,A100,T4)",
        default="L4,A100,T4",
    )

    gpudock_retry_seconds: FloatProperty(
        name="Queue Retry (s)",
        description="Seconds between Colab GPU availability retries when GPUs are busy",
        default=30.0,
        min=5.0,
        max=300.0,
        precision=1,
    )

    gpudock_max_wait_minutes: FloatProperty(
        name="Max Queue Wait (min)",
        description="Maximum minutes to wait for a Colab GPU before aborting",
        default=15.0,
        min=1.0,
        max=120.0,
        precision=1,
    )

    gpudock_total_timeout_minutes: FloatProperty(
        name="Max Solve Timeout (min)",
        description="Maximum total minutes allowed for a single remote Colab solve before aborting",
        default=90.0,
        min=5.0,
        max=360.0,
        precision=1,
    )

    local_python_path: StringProperty(
        name="Local Python",
        description=(
            "Optional path to a local Python executable with NVIDIA CUDA PyTorch + NeDO installed. "
            "Leave blank to auto-detect."
        ),
        subtype="FILE_PATH",
        default="",
    )

    local_device: EnumProperty(
        name="Compute Device",
        description="Device for Local Solve; AUTO remains NVIDIA CUDA only",
        items=_items_local_device,
        default=0,  # AUTO
    )

    amd_opencl_enabled: BoolProperty(
        name="Enable AMD OpenCL Preview",
        description="Opt in to the experimental Windows RX 6650 XT worker; only trust reviewed local files",
        default=False,
        update=_invalidate_amd_opencl,
    )

    amd_opencl_experimental_normalization: BoolProperty(
        name="Allow Dual-Domain / Unified (Experimental)",
        description=(
            "Allow the selected optimizer mode on experimental AMD OpenCL only. "
            "Does not relax the hardware or other solver checks; no fallback"
        ),
        default=False,
        update=_invalidate_amd_opencl,
    )

    amd_opencl_python_path: StringProperty(
        name="AMD OpenCL Preview Python",
        description="Absolute path to the separate, reviewed AMD OpenCL Preview runtime's python.exe",
        subtype="FILE_PATH",
        default="",
        update=_invalidate_amd_opencl,
    )

    amd_opencl_config_path: StringProperty(
        name="AMD OpenCL Preview Runtime JSON",
        description="Absolute path to a reviewed local runtime JSON; do not use job or .blend files",
        subtype="FILE_PATH",
        default="",
        update=_invalidate_amd_opencl,
    )

    live_preview_python_path: StringProperty(
        name="Live Preview Python",
        description=(
            "Optional path to an external Python executable with `wgpu` + `numpy` + `scipy` installed "
            "for real-time viewport preview. Leave blank to auto-detect."
        ),
        subtype="FILE_PATH",
        default="",
    )

    live_preview_backend: EnumProperty(
        name="Live Preview Backend",
        description="WebGPU graphics backend for the resident Live Preview worker (Auto prefers D3D12 on Windows AMD)",
        items=_items_live_preview_backend,
        default=0,  # AUTO
    )

    api_token: StringProperty(
        name="API Token (M4 Reserved)",
        description=(
            "Reserved bearer token slot for M4 HTTP mode. Stored only in User Preferences, "
            "never saved inside .blend Scene properties."
        ),
        subtype="PASSWORD",
        default="",
    )

    managed_runtime_profile: EnumProperty(
        name="Managed runtime profile",
        items=_items_managed_runtime_profile,
        default=0,
    )
    managed_runtime_root: StringProperty(name="Managed runtime root", subtype="DIR_PATH", default="")
    managed_runtime_overwrite: BoolProperty(
        name="Replace existing Python preference after verification", default=False,
    )
    managed_runtime_lut_path: StringProperty(name="Reviewed AMD LUT path", subtype="DIR_PATH", default="")

    def draw(self, context: bpy.types.Context) -> None:
        from .runtime_panel import draw_managed_runtime
        layout = self.layout
        draw_managed_runtime(layout, context, self)

        box_local = layout.box()
        box_local.label(text=tr(context, "pref_local_box"), icon="DESKTOP")
        box_local.prop(self, "local_python_path", text=tr(context, "pref_local_py"))
        box_local.prop(self, "local_device", text=tr(context, "pref_local_device"))

        box_amd = layout.box()
        box_amd.label(text=tr(context, "pref_amd_box"), icon="INFO")
        box_amd.prop(self, "amd_opencl_enabled", text=tr(context, "pref_amd_enable"))
        if self.amd_opencl_enabled:
            if self.local_device != "AMD_OPENCL":
                box_amd.label(text=tr(context, "pref_amd_select_hint"), icon="ERROR")
            box_amd.prop(self, "amd_opencl_python_path", text=tr(context, "pref_amd_python"))
            box_amd.prop(self, "amd_opencl_config_path", text=tr(context, "pref_amd_config"))
            box_amd.prop(
                self, "amd_opencl_experimental_normalization",
                text=tr(context, "pref_amd_experimental_normalization"),
            )
            if self.amd_opencl_experimental_normalization:
                box_amd.label(text=tr(context, "pref_amd_experimental_normalization_hint"), icon="INFO")
            box_amd.label(text=tr(context, "pref_amd_trusted"), icon="INFO")

        box_gd = layout.box()
        box_gd.label(text=tr(context, "pref_gd_box"), icon="WORLD")
        box_gd.prop(self, "gpudock_python_path", text=tr(context, "pref_gd_py"))
        box_gd.prop(self, "nedo_repo_dir", text=tr(context, "pref_repo"))
        box_gd.prop(self, "gpudock_gpu_order", text=tr(context, "pref_gpu_order"))
        row = box_gd.row(align=True)
        row.prop(self, "gpudock_retry_seconds", text=tr(context, "pref_retry"))
        row.prop(self, "gpudock_max_wait_minutes", text=tr(context, "pref_wait"))
        box_gd.prop(self, "gpudock_total_timeout_minutes", text=tr(context, "pref_total_timeout"))

        box_sync = layout.box()
        box_sync.label(text=tr(context, "pref_sync_box"), icon="FILE_FOLDER")
        box_sync.prop(self, "default_sync_dir", text=tr(context, "pref_default_sync"))

        box_live = layout.box()
        box_live.label(text=tr(context, "pref_live_box"), icon="PLAY")
        box_live.prop(self, "live_preview_python_path", text=tr(context, "pref_live_py"))
        box_live.prop(self, "live_preview_backend", text=tr(context, "pref_live_backend"))
        box_live.operator("nedo.check_live_preview_env", text=tr(context, "btn_check_live_env"), icon="CHECKMARK")


class NedoClothItem(bpy.types.PropertyGroup):
    """Per-garment cloth settings (contact friction is configured globally)."""

    strip_inner_shell: BoolProperty(name="Strip matching inner shell", default=False)
    sanitize_topology: BoolProperty(name="Clean proxy topology", default=False)
    merge_distance_m: FloatProperty(name="Proxy weld distance (m)", default=0.0001, min=0.0, max=0.001, precision=6)
    auto_clearance_mm: FloatProperty(name="Proxy clearance (mm)", default=0.0, min=0.0, max=20.0)
    target_tris: IntProperty(name="Proxy triangle budget", default=4500, min=4)


    obj: PointerProperty(
        name="Cloth Object",
        description="Cloth mesh object to simulate",
        type=bpy.types.Object,
        poll=_poll_mesh_object,
    )

    preset: EnumProperty(
        name="Preset",
        description="Cloth material stiffness preset",
        items=_items_cloth_preset,
        default=0,  # COTTON
        update=_on_cloth_preset_update,
    )

    density: FloatProperty(
        name="Density (kg/m^2)",
        description="Areal cloth mass density",
        default=0.18,
        min=0.01,
        max=5.0,
        precision=3,
    )

    stretch_scale: FloatProperty(
        name="Stretch Scale",
        description="Per-garment membrane stretch stiffness multiplier applied after true-area mass (use 150-500 for inextensible woven ribbons/straps)",
        default=1.0,
        min=0.05,
        soft_max=20.0,
        max=1000.0,
        precision=3,
    )

    bending_ke: FloatProperty(
        name="Bending ke",
        description="Per-garment hinge bending stiffness",
        default=2.0e-4,
        min=1.0e-7,
        max=1.0,
        precision=6,
    )

    pin_vgroup: StringProperty(
        name="Pin Vertex Group",
        description="Optional vertex group on cloth object whose vertices follow animation",
        default="",
    )

    pin_release_frame: IntProperty(
        name="Pin Release Frame",
        description=(
            "Blender frame (0 or higher) at which this garment's Pin vertices are released to fall freely "
            "(-1 = keep pinned for the entire solve)"
        ),
        default=-1,
        min=-1,
    )

    pin_stiffness: FloatProperty(
        name="Pin Stiffness",
        description="0 = hard kinematic pin; > 0 = compliant spring pin (e.g. 500-5000)",
        default=0.0,
        min=0.0,
        max=1.0e6,
        precision=1,
    )

    pin_axes: EnumProperty(
        name="Pin Axes",
        description="Blender world axes constrained by compliant pins (Z = vertical guide rail, XY = horizontal plane)",
        items=_items_pin_axes,
        default=0,  # XYZ
    )

    shrink_ratio: FloatProperty(name="Final length ratio", default=1.0, min=0.01, max=1.0)
    shrink_start_frame: IntProperty(name="Contraction start", default=1)
    shrink_end_frame: IntProperty(name="Contraction end", default=37)
    shrink_group: StringProperty(name="Material U group", default="")
    seam_group_a: StringProperty(name="Seam A group", default="")
    seam_group_b: StringProperty(name="Seam B group", default="")
    seam_open_frame: IntProperty(name="Open seam (-1 keeps closed)", default=-1, min=-1)

    express_garment_type: EnumProperty(
        name="Garment Type",
        description="Garment category used by one-click Auto-Pin",
        items=_items_express_garment_type,
        default=0,  # TOP_STRAPS
    )

    express_pin_expand: IntProperty(
        name="Pin Band Width",
        description="Number of edge rings expanded from the auto-detected pin boundary (0-6)",
        default=1,
        min=0,
        max=6,
    )


class NedoSoftItem(bpy.types.PropertyGroup):
    """Per-region tetrahedral soft-body cage and target body skinning binding."""

    cage_obj: PointerProperty(
        name="Soft Cage",
        description="Closed manifold cage mesh enclosing the soft-body region",
        type=bpy.types.Object,
        poll=_poll_mesh_object,
    )

    target_body_obj: PointerProperty(
        name="Target Body",
        description="Animated character body mesh receiving MESH_CACHE via vertex group",
        type=bpy.types.Object,
        poll=_poll_mesh_object,
    )

    target_vgroup: StringProperty(
        name="Target Vertex Group",
        description="Vertex group on Target Body blended by NeDO_SoftBody_Cache",
        default="",
    )

    pin_vgroup: StringProperty(
        name="Pin Vertex Group",
        description="Vertex group on Soft Cage pinned to the moving proxy collider",
        default="",
    )

    preset: EnumProperty(
        name="Preset",
        description="Soft tissue stiffness preset",
        items=_items_soft_preset,
        default=0,  # FIRM_13KPA
        update=_on_soft_preset_update,
    )

    young_modulus_kpa: FloatProperty(
        name="Elasticity (kPa)",
        description="Tetrahedral Neo-Hookean soft-body elasticity in kPa (lower = softer, higher = firmer)",
        default=13.5,
        min=_SOFT_KPA_MIN,
        max=_SOFT_KPA_MAX,
        soft_min=1.0,
        soft_max=30.0,
        precision=1,
        step=20,
        update=_on_soft_kpa_update,
    )

    young_modulus: FloatProperty(
        name="Young's Modulus (Pa)",
        description="Tetrahedral Neo-Hookean Young's modulus in Pascals (1,000-100,000 Pa)",
        default=13500.0,
        min=_SOFT_PA_MIN,
        max=_SOFT_PA_MAX,
        precision=1,
        update=_on_soft_young_modulus_update,
    )

    density: FloatProperty(
        name="Density (kg/m^3)",
        description="Volumetric soft-body mass density",
        default=960.0,
        min=100.0,
        max=5000.0,
        precision=1,
        update=_on_soft_density_update,
    )

    gravity_scale: FloatProperty(
        name="Gravity Scale",
        description="Fraction of static gravity applied to this soft cage (0.0 = zero rest sag, 1.0 = full gravity)",
        default=1.0,
        min=0.0,
        max=1.0,
        precision=2,
        subtype="FACTOR",
        update=_on_soft_gravity_scale_update,
    )

    pin_attachment_mode: EnumProperty(
        name="Pin Attachment",
        description="How pinned tet vertices follow the moving proxy collider",
        items=_items_pin_attachment_mode,
        default=0,  # AUTO
    )

    tissue_preset: EnumProperty(
        name="Tissue Distribution",
        description="Spatial stiffness and density layering inside the soft cage (Uniform = v0.6 default)",
        items=_items_tissue_preset,
        default=0,  # UNIFORM (100% backward compatible for legacy .blend)
        update=_on_soft_tissue_preset_update,
    )

    tissue_surface_softness: FloatProperty(
        name="Surface Softness",
        description="Subcutaneous surface compliance strength for layered tissue presets (0.60 = preset neutral)",
        default=_TISSUE_DEFAULT_SURFACE_SOFTNESS,
        min=0.0,
        max=1.0,
        precision=2,
        subtype="FACTOR",
        update=_on_soft_tissue_surface_softness_update,
    )

    tissue_core_firmness: FloatProperty(
        name="Core Firmness",
        description="Inner core stiffness contrast for layered tissue presets (0.55 = preset neutral)",
        default=_TISSUE_DEFAULT_CORE_FIRMNESS,
        min=0.0,
        max=1.0,
        precision=2,
        subtype="FACTOR",
        update=_on_soft_tissue_core_firmness_update,
    )

    tissue_upper_support: FloatProperty(
        name="Upper Support",
        description="Upper suspension ligament support strength for layered tissue presets (0.35 = preset neutral)",
        default=_TISSUE_DEFAULT_UPPER_SUPPORT,
        min=0.0,
        max=1.0,
        precision=2,
        subtype="FACTOR",
        update=_on_soft_tissue_upper_support_update,
    )


class NedoCrossStitchItem(bpy.types.PropertyGroup):
    """One stitch line joining a vertex group on cloth A to a vertex group on cloth B."""

    cloth_a_index: IntProperty(name="Cloth A Index", default=0, min=0)
    cloth_b_index: IntProperty(name="Cloth B Index", default=1, min=0)
    vgroup_a: StringProperty(name="Cloth A VGroup", default="")
    vgroup_b: StringProperty(name="Cloth B VGroup", default="")
    break_frame: IntProperty(name="Break Frame (-1 keeps closed)", default=-1, min=-1)
    stiffness: FloatProperty(name="Stitch Stiffness", default=2000.0, min=1.0, max=1.0e6)


class NedoSkinConformItem(bpy.types.PropertyGroup):
    """One skin-conforming garment mesh (e.g. stocking/sock) bound to the body triangle frame."""

    obj: PointerProperty(
        name="Skin-Conform Mesh",
        description="Separate skin-conforming mesh (stocking, sock, or authored SKIN_CONFORM garment)",
        type=bpy.types.Object,
        poll=_poll_mesh_object,
    )


class NedoRigidAccessoryItem(bpy.types.PropertyGroup):
    """One rigid accessory mesh bound to either the main cloth or body triangle frame."""

    obj: PointerProperty(
        name="Rigid Accessory",
        description="Separate rigid accessory mesh (bell, brooch, clasp, button, collar ornament)",
        type=bpy.types.Object,
        poll=_poll_mesh_object,
    )
    parent: EnumProperty(
        name="Attach Parent",
        description="Target surface frame that carries this rigid accessory ('cloth' or 'body')",
        items=_items_rigid_accessory_parent,
        default=0,  # CLOTH
    )
    anchor_vertex_group: StringProperty(
        name="Anchor Vertex Group",
        description="Optional non-empty vertex group on the accessory defining its rigid anchor point",
        default="",
    )


class NedoSoftTieAnchorItem(bpy.types.PropertyGroup):
    """One explicit endpoint anchor binding a soft tie to an attachment mesh and optional vertex group."""

    tie_obj: PointerProperty(
        name="Soft Tie",
        description="Soft tie mesh whose endpoint attaches to the anchor mesh",
        type=bpy.types.Object,
        poll=_poll_mesh_object,
    )
    anchor_obj: PointerProperty(
        name="Anchor Mesh",
        description="Evaluated visual eyelet or attachment mesh (distinct from body and solver proxy)",
        type=bpy.types.Object,
        poll=_poll_mesh_object,
    )
    vertex_group: StringProperty(
        name="Anchor Vertex Group",
        description="Optional vertex group on the anchor mesh pinpointing the tie attachment",
        default="",
    )


class NedoSceneSettings(bpy.types.PropertyGroup):
    """Scene-level configuration for NeDO Hybrid Physics."""

    ui_language: EnumProperty(
        name="UI Language",
        description="Switch NeDO panel language between Chinese and English immediately",
        items=[
            ("ZH", "中文", "使用简体中文界面"),
            ("EN", "English", "Use English interface"),
        ],
        default=default_ui_language(),
        update=_on_language_update,
    )

    ui_mode: EnumProperty(
        name="Panel Mode",
        description="Switch between simplified Easy mode and full Pro mode",
        items=_items_ui_mode,
        default=0,  # EXPRESS
        update=_on_language_update,
    )

    express_test_motion: EnumProperty(
        name="Test Motion",
        description="Built-in object-level test animation preset for static characters",
        items=_items_express_test_motion,
        default=0,  # BOUNCE
    )

    express_camera_framing: EnumProperty(
        name="Camera Framing",
        description="Quick studio camera preset for preview and MP4 export",
        items=_items_express_camera_framing,
        default=0,  # FULL
    )

    show_advanced_setup: BoolProperty(
        name="Advanced Proxy & Cage Settings",
        description="Show low-level proxy voxel, recess, and manual cage binding parameters",
        default=False,
    )

    show_advanced_solver: BoolProperty(
        name="Advanced Solver & Cache Settings",
        description="Show low-level physics substeps, iterations, contact radii, and cache folder",
        default=False,
    )

    show_advanced_tissue: BoolProperty(
        name="Advanced Tissue",
        description="Show advanced layered tissue fine-tuning sliders (surface softness, core firmness, upper support)",
        default=False,
    )

    show_collider_scope_advanced: BoolProperty(
        name="Custom Collider Range",
        description="Expand advanced custom proxy collider range controls",
        default=False,
    )

    body_edit_purpose: EnumProperty(
        name="Body Edit Purpose",
        description="Current manual body Edit-Mode workflow intent",
        items=[
            ("NONE", "None", ""),
            ("SOFT_REFINE", "Refine Soft Region", ""),
            ("SOFT_NEW", "New Soft Region", ""),
            ("COLLIDER", "Collider Range", ""),
        ],
        default="NONE",
    )

    execution_mode: EnumProperty(
        name="Mode",
        description="How NeDO jobs are dispatched to a solver (defaults to Local GPU)",
        items=_items_execution_mode,
        default=2,  # LOCAL_SOLVE (preserves saved .blend enum indices 0/1/2)
    )

    gpudock_status_text: StringProperty(
        name="GPUDock Status",
        description="Last GPUDock connectivity check result",
        default="",
    )

    local_status_text: StringProperty(
        name="Local Environment Status",
        description="Last local Python / PyTorch / CUDA environment check result",
        default="",
    )

    local_env_ready: BoolProperty(
        name="Local Environment Ready",
        description="Structured readiness flag updated by local environment probe",
        default=False,
        options={"SKIP_SAVE"},
    )

    sync_dir: StringProperty(
        name="Sync Folder",
        description="Folder or Google Drive sync root containing inbox/ and outbox/",
        subtype="DIR_PATH",
        default="",
    )

    cache_dir: StringProperty(
        name="Cache Folder",
        description="Local directory where verified .pc2 caches are copied before attaching",
        subtype="DIR_PATH",
        default="//nedo_cache",
    )

    active_job_id: StringProperty(
        name="Active Job ID",
        description="UUID of the most recently submitted or monitored NeDO job",
        default="",
    )

    show_status_details: BoolProperty(name="Full Status", default=False, options={"SKIP_SAVE"})
    status_text: StringProperty(
        name="Status",
        description="Human-readable status of the current NeDO job",
        default="Idle",
    )

    progress: FloatProperty(
        name="Progress",
        description="Normalized simulation progress (0.0 to 1.0)",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )

    is_running: BoolProperty(
        name="Job Running",
        description="True while a background job watcher is active",
        default=False,
    )

    # M2 Live Viewport Preview runtime state (strictly SKIP_SAVE so .blend stays clean)
    live_preview_transport_normals: BoolProperty(
        name="Transport authored normals (experimental)",
        description="Opt-in viewport-only full-fan authored normal transport. Falls back to original split normals if CPU budget or integrity checks fail. PC2 is unaffected.",
        default=False,
        options={"SKIP_SAVE"},
    )

    live_preview_normals_status: StringProperty(
        name="Live normal transport status",
        description="Actual optional M5 normal transport result or legacy fallback reason",
        default="",
        options={"SKIP_SAVE"},
    )

    live_preview_active: BoolProperty(
        name="Live Preview Active",
        description="True while the real-time viewport preview session is running",
        default=False,
        options={"SKIP_SAVE"},
    )

    live_preview_state: StringProperty(
        name="Live Preview State",
        description="Current Live Preview state machine phase (IDLE/PREPARING/RUNNING/PAUSED/STOPPING)",
        default="IDLE",
        options={"SKIP_SAVE"},
    )

    live_preview_status: StringProperty(
        name="Live Preview Status",
        description="Compact runtime status and diagnostics for the active Live Preview session",
        default="",
        options={"SKIP_SAVE"},
    )

    live_preview_env_ready: BoolProperty(
        name="Live Preview GPU Ready",
        description="True when the last Live Preview GPU probe succeeded",
        default=False,
        options={"SKIP_SAVE"},
    )

    live_preview_env_status: StringProperty(
        name="Live Preview GPU Status",
        description="Last Live Preview environment probe summary",
        default="",
        options={"SKIP_SAVE"},
    )

    live_preview_fps: FloatProperty(
        name="Live Preview FPS",
        description="Measured Live Preview viewport update rate (frames per second)",
        default=0.0,
        min=0.0,
        options={"SKIP_SAVE"},
    )

    live_preview_worker_ms: FloatProperty(
        name="Live Preview Worker ms",
        description="Latest external GPU worker simulation latency in milliseconds",
        default=0.0,
        min=0.0,
        options={"SKIP_SAVE"},
    )

    live_preview_min_j: FloatProperty(
        name="Live Preview min J",
        description="Minimum tetrahedral Jacobian determinant reported by the latest Live Preview frame",
        default=1.0,
        options={"SKIP_SAVE"},
    )

    live_preview_param_rev: IntProperty(
        name="Live Preview Hot Sync Count",
        description="Number of live parameter hot-updates synced to the active GPU worker",
        default=0,
        min=0,
        options={"SKIP_SAVE"},
    )

    last_preflight_ok: BoolProperty(
        name="Pre-Flight Passed",
        description="Result of the last pre-flight validation check",
        default=False,
    )

    last_preflight_summary: StringProperty(
        name="Pre-Flight Summary",
        description="Summary of the last pre-flight validation check",
        default="",
    )

    last_preflight_issues_json: StringProperty(
        name="Pre-Flight Issues JSON",
        description="Structured pre-flight issues with optional one-click fix codes",
        default="",
        options={"SKIP_SAVE"},
    )

    last_cloth_triage_json: StringProperty(
        name="Cloth Suitability Triage JSON",
        description="Latest garment suitability inspection summary for Express Mode badges",
        default="",
        options={"SKIP_SAVE"},
    )

    # Body and watertight proxy collider
    body_object: PointerProperty(
        name="Body Object",
        description="Animated character body mesh used to generate the watertight proxy collider",
        type=bpy.types.Object,
        poll=_poll_mesh_object,
        update=_on_body_object_update,
    )

    proxy_collider: PointerProperty(
        name="Proxy Collider",
        description="Closed manifold proxy collider bound to the animated body",
        type=bpy.types.Object,
        poll=_poll_mesh_object,
    )

    proxy_voxel_size: FloatProperty(
        name="Proxy Voxel Size",
        description="Voxel Remesh resolution (meters) for the watertight proxy collider (0.008 m recommended)",
        default=0.008,
        min=0.001,
        max=0.05,
        precision=4,
        subtype="DISTANCE",
    )

    recess_mode: EnumProperty(
        name="Recess Mode",
        description="Algorithm used to recess the proxy collider beneath soft-body cages",
        items=_items_recess_mode,
        default=0,  # MONOTONIC_REMESH
    )

    recess_depth: FloatProperty(
        name="Recess Depth",
        description="Inward offset (meters) applied to the proxy collider under the soft-body recess region (0.024 m recommended)",
        default=0.024,
        min=0.0,
        max=0.1,
        soft_min=0.0,
        soft_max=0.045,
        precision=4,
        subtype="DISTANCE",
    )

    recess_vgroup: StringProperty(
        name="Recess Vertex Group",
        description="Optional vertex group on Body Object where the proxy collider is recessed inward",
        default="",
    )

    proxy_collider_scope: EnumProperty(
        name="Collider Scope",
        description="Which portion of Body Object is included in the watertight proxy collider",
        items=_items_proxy_collider_scope,
        default=0,  # FULL_BODY
    )

    proxy_collider_vgroup: StringProperty(
        name="Collider Scope Vertex Group",
        description="Vertex group used when Collider Scope is Include Selection/VG or Exclude Selection/VG",
        default="",
    )

    proxy_z_min: FloatProperty(
        name="Collider Height Min",
        description="Lower normalized body height bound (0.0 = feet, 1.0 = crown) for HEIGHT_RANGE scope",
        default=0.42,
        min=0.0,
        max=0.95,
        subtype="FACTOR",
        precision=2,
    )

    proxy_z_max: FloatProperty(
        name="Collider Height Max",
        description="Upper normalized body height bound (0.0 = feet, 1.0 = crown) for HEIGHT_RANGE scope",
        default=0.88,
        min=0.05,
        max=1.0,
        subtype="FACTOR",
        precision=2,
    )

    proxy_surface_offset_mm: FloatProperty(
        name="Collider Surface Offset (mm)",
        description="Fine-tune proxy collider outward/inward offset in millimeters (-5 to +10 mm)",
        default=0.0,
        min=-5.0,
        max=10.0,
        precision=1,
    )

    selection_region_name: StringProperty(
        name="Selection Region Name",
        description="Label for soft-body cage(s) built from Edit-Mode selection",
        default="Custom",
    )

    selection_split_lr: BoolProperty(
        name="Auto Split L/R",
        description="Automatically split a symmetric Edit-Mode selection crossing X=0 into L and R soft cages",
        default=True,
    )

    selection_brush_radius: IntProperty(
        name="Brush Radius",
        description="Circle Select paint/eraser brush radius in viewport pixels",
        default=35,
        min=5,
        max=200,
        update=_on_selection_brush_radius_update,
    )

    last_report_json: StringProperty(
        name="Last Report JSON",
        description="Structured JSON report written by the latest NeDO operator for AI agents and scripts",
        default="",
    )

    # One-click soft-body auto-builder settings
    auto_cage_region: EnumProperty(
        name="Auto Region",
        description="Anatomical region to auto-detect for soft-body cage generation",
        items=_items_auto_cage_region,
        default=0,  # BUST_AUTO
    )

    auto_cage_vgroup_l: StringProperty(
        name="Region VG (L / Primary)",
        description="Primary (or Left) custom vertex group on Body Object",
        default="",
    )

    auto_cage_vgroup_r: StringProperty(
        name="Region VG (R Optional)",
        description="Optional Right custom vertex group on Body Object",
        default="",
    )

    auto_cage_rebuild_proxy: BoolProperty(
        name="Rebuild Fold-Free Proxy",
        description="Automatically rebuild the recessed fold-free proxy collider and strip soft-bone weights",
        default=True,
    )

    auto_cage_voxel_size: FloatProperty(
        name="Cage Voxel Size",
        description="Watertight soft-body cage Voxel Remesh resolution (0.010 m recommended)",
        default=0.010,
        min=0.004,
        max=0.030,
        precision=4,
        subtype="DISTANCE",
    )

    auto_cage_preset: EnumProperty(
        name="Cage Stiffness",
        description="Default tissue stiffness preset assigned to auto-built soft cages",
        items=_items_auto_cage_preset,
        default=1,  # MEDIUM_8KPA
        update=_on_auto_cage_preset_update,
    )

    auto_cage_young_kpa: FloatProperty(
        name="Softness (kPa)",
        description="Default soft-body elasticity in kPa assigned to auto-built soft cages",
        min=_SOFT_KPA_MIN,
        max=_SOFT_KPA_MAX,
        soft_min=1.0,
        soft_max=30.0,
        default=8.0,
        precision=1,
        step=20,
        update=_on_auto_cage_kpa_update,
    )

    auto_cage_tissue_preset: EnumProperty(
        name="Tissue Distribution",
        description="Default spatial tissue distribution preset assigned to auto-built soft cages",
        items=_items_tissue_preset,
        default=0,  # UNIFORM
    )

    soft_mirror_sync: BoolProperty(
        name="Mirror L/R Changes",
        description="Automatically mirror softness, preset, and density edits between paired L/R soft regions",
        default=True,
    )

    soft_cache_influence: FloatProperty(
        name="Soft-Body Amplitude",
        description="Live non-destructive playback amplitude (0.0 to 1.0) for NeDO_SoftBody MESH_CACHE modifiers",
        min=0.0,
        max=1.0,
        default=1.0,
        subtype="FACTOR",
        update=_on_soft_influence_update,
    )

    # Cloth rest-pose penetration clearance settings
    cloth_clearance_gap_mm: FloatProperty(
        name="Clearance Gap (mm)",
        description="Minimum rest-pose separation (mm) enforced between cloth and proxy/soft cages (2.5 mm recommended)",
        default=2.5,
        min=0.5,
        max=25.0,
        precision=1,
    )

    # Proxy strict rest clearance & structured visual follower configuration
    show_cloth_follower_options: BoolProperty(
        name="Proxy & Follower Options",
        description="Show strict rest clearance, skin-conform, rigid accessory, soft-tie anchor, and local smoothing controls",
        default=False,
    )
    use_strict_rest_clearance: BoolProperty(
        name="Strict Rest Clearance",
        description="Require strict geometric rest-pose clearance (>= 2.5 mm) when building the cloth simulation proxy",
        default=False,
    )
    minimum_rest_clearance_mm: FloatProperty(
        name="Min Rest Clearance (mm)",
        description="Minimum certified rest-pose clearance (mm, >= 2.5) enforced when strict rest clearance is enabled",
        default=2.5,
        min=2.5,
        max=25.0,
        precision=2,
    )
    follower_body_override: PointerProperty(
        name="Follower Body Override",
        description="Optional body mesh override for follower binding (leave empty to use scene Body Object)",
        type=bpy.types.Object,
        poll=_poll_mesh_object,
    )
    follower_ring_names: StringProperty(
        name="Ring Trims",
        description="Semicolon-separated ring/piping trim object names to follow the main cloth",
        default="",
    )
    follower_soft_tie_names: StringProperty(
        name="Soft Ties",
        description="Semicolon-separated body-following soft tie object names",
        default="",
    )
    follower_anti_poke_group: StringProperty(
        name="Anti-Poke Vertex Group",
        description="Optional chest/neck protection vertex group on the source cloth mesh",
        default="",
        update=_on_follower_anti_poke_update,
    )
    follower_clearance_mm: FloatProperty(
        name="Local Clearance (mm)",
        description="Local anti-poke clearance (0 to 5 mm) for the protection vertex group",
        default=1.5,
        min=0.0,
        max=5.0,
        precision=2,
        update=_on_follower_anti_poke_update,
    )
    follower_allow_visual_self_intersection: BoolProperty(
        name="Allow Reviewed Visual Self-Intersections",
        description="Allow binding visual followers that have been manually reviewed for rest self-intersections",
        default=False,
    )
    local_smooth_iterations: IntProperty(
        name="Local Smooth Iterations",
        description="Corrective local smoothing iterations (0..1000) inside anti-poke group (requires anti-poke group and clearance > 0)",
        default=0,
        min=0,
        max=1000,
    )
    skin_conform_items: CollectionProperty(type=NedoSkinConformItem)
    skin_conform_active_index: IntProperty(name="Active Skin-Conform Index", default=0)
    rigid_accessory_items: CollectionProperty(type=NedoRigidAccessoryItem)
    rigid_accessory_active_index: IntProperty(name="Active Rigid Accessory Index", default=0)
    soft_tie_anchor_items: CollectionProperty(type=NedoSoftTieAnchorItem)
    soft_tie_anchor_active_index: IntProperty(name="Active Soft-Tie Anchor Index", default=0)

    # Garments and soft-body cages
    cloth_items: CollectionProperty(type=NedoClothItem)
    cloth_active_index: IntProperty(name="Active Cloth Index", default=0)

    soft_items: CollectionProperty(type=NedoSoftItem)
    soft_active_index: IntProperty(name="Active Soft Index", default=0)

    # Global solver settings
    frame_start: IntProperty(
        name="Frame Start",
        description="First Blender frame exported to NeDO",
        default=1,
        min=0,
    )

    frame_end: IntProperty(
        name="Frame End",
        description="Last Blender frame exported to NeDO (inclusive)",
        default=120,
        min=1,
    )

    substeps: IntProperty(
        name="Substeps",
        description="Physics substeps per frame",
        default=5,
        min=1,
        max=30,
    )

    preroll_frames: IntProperty(name="Dance pre-roll frames", default=0, min=0, max=30)
    initial_overlap_exemption: BoolProperty(name="Audit initial cloth overlaps", default=False)
    broadphase_pair_capacity: IntProperty(
        name="Broadphase pair capacity request",
        description="Offline broadphase cap request; subject to verified device and memory limits",
        min=524288, max=2097152, default=524288,
    )
    broadphase_component_filter: BoolProperty(
        name="Live component bounds filter (CPU / AMD OpenCL only)",
        description="Skip only provably disjoint live component bounds; never disable an interacting pair (CPU reference or AMD OpenCL backend only)",
        default=False,
    )
    soft_pinch_recovery: BoolProperty(
        name="Bounded local cloth pinch recovery",
        description="Opt in to bounded local recovery; invalid or globally unsafe states still fail",
        default=False,
    )
    pinch_recovery_json: StringProperty(
        name="Last verified pinch recovery receipt", default="", options={'HIDDEN'},
    )

    pre_roll_seconds: FloatProperty(
        name="Pre-Roll (s)",
        description="Static gravity settle duration at frame 0 before animation begins",
        default=0.6,
        min=0.0,
        max=5.0,
        precision=2,
    )

    iterations: IntProperty(
        name="Iterations",
        description="NeDO neural optimizer iterations per substep (requires >= 30 with DAT contact)",
        default=30,
        min=30,
        max=200,
    )

    sparse_target_transfer: BoolProperty(name="Sparse transfer (same computer)", default=False)
    fixed_baseline: BoolProperty(name="Reuse fixed mesh baseline", default=False)
    fixed_baseline_path: StringProperty(
        name="Previous fixed_baseline.zip", subtype="FILE_PATH", default="",
        description="Leave blank on the first run. Select a previous fixed_baseline.zip for a new GPU worker",
    )
    cage_diagnostics: BoolProperty(name="Per-cage diagnostic guard", default=False)
    relative_damping: BoolProperty(name="Rigid-frame soft damping", default=False)
    short_tet_contact_filter: BoolProperty(
        name="Filter short tet diagonals",
        default=False,
        description="Exclude sub-radius interior tet diagonals on the same soft cage from self-contact",
    )
    pin_mode: EnumProperty(name="Dynamic attachments", default=0, items=_items_pin_mode)
    stitch_stiffness: FloatProperty(name="Stitch stiffness", default=1000.0, min=1.0)
    cross_stitch_items: CollectionProperty(type=NedoCrossStitchItem)
    cross_stitch_active_index: IntProperty(name="Active Cross-Stitch Index", default=0)
    draft_mode: BoolProperty(
        name="Draft Preview Mode",
        description="Fast 3-4 min preview (caps substeps<=3, iterations<=24)",
        default=False,
    )
    deep_preflight: BoolProperty(
        name="Deep Local Pre-Flight",
        description="Run 5-gate local audit (divergence, base stretch, gravity sag, pin clearance, tet quality)",
        default=False,
    )
    use_post_release_friction: BoolProperty(
        name="Staged Post-Release Friction",
        description="Switch contact friction to a silkier value once seams/pins release",
        default=False,
    )
    post_release_friction: FloatProperty(
        name="Post-Release Friction",
        description="Contact friction applied from Post-Release Frame onward",
        default=0.18,
        min=0.0,
        max=2.0,
        precision=3,
    )
    post_release_frame: IntProperty(
        name="Post-Release Frame",
        description="Blender frame (0 or higher) for staged friction (-1 = auto earliest release/seam open)",
        default=-1,
        min=-1,
    )
    keep_remote_runtime: BoolProperty(
        name="Keep Colab Runtime Warm",
        description="Opt-in: keep Colab GPU runtime alive after successful solve for fast reuse",
        default=False,
    )
    reuse_remote_runtime: StringProperty(
        name="Reuse Runtime Name",
        description="Optional existing Colab runtime name/id to skip cold bootstrap",
        default="",
    )
    max_reconnects: IntProperty(
        name="WebSocket Reconnects",
        description="Automatic Colab reconnect attempts on transient WebSocket drop",
        default=5,
        min=0,
        max=20,
    )
    ground_enabled: BoolProperty(name="Ground contact", default=False)
    ground_z: FloatProperty(name="Ground Z", default=0.0, subtype="DISTANCE")
    ground_friction: FloatProperty(name="Ground friction", default=0.6, min=0.0)

    normalization_mode: EnumProperty(
        name="Optimizer Mode",
        description="Per-domain normalization avoids cloth gradients being drowned by soft-body mass",
        items=_items_normalization_mode,
        default=0,  # DUAL_DOMAIN
    )

    global_friction: FloatProperty(
        name="Global Friction",
        description="Global contact friction coefficient (upstream NeDO scalar)",
        default=0.6,
        min=0.0,
        max=2.0,
        precision=3,
    )

    global_poisson: FloatProperty(
        name="Global Poisson",
        description="Global tetrahedral Poisson ratio (upstream NeDO scalar)",
        default=0.42,
        min=0.05,
        max=0.49,
        precision=3,
    )

    closeup_volume_bulk_pa: FloatProperty(
        name="Offline volume bulk penalty (Pa)",
        description="Optional conservative per-cage volume energy for offline baking only (0 disables). High values require convergence and contact audit; not a live-preview force.",
        default=0.0,
        min=0.0,
        max=1000000.0,
        soft_max=250000.0,
        precision=0,
    )

    closeup_volume_mode: EnumProperty(
        name="Offline volume scope",
        description="Scope of the offline volume bulk penalty; only used when the penalty is above 0",
        items=_items_closeup_volume_mode,
        default=0,  # CAGE
    )

    body_contact_surface_samples: BoolProperty(
        name="Cloth face body contact",
        description=(
            "Offline baking only: also test cloth triangle edge midpoints and centroids against "
            "the rigid body collider. A penalty force, not a zero-intersection guarantee"
        ),
        default=False,
    )

    global_soft_damping: FloatProperty(
        name="Soft Damping",
        description=(
            "Ribcage-relative viscoelastic velocity damping for soft tissue only (1/s). "
            "0 = bouncy jelly, 5-8 = lively natural bounce, 10-14 = calmer settle, 20+ = ultra-calm (cloth unaffected)"
        ),
        default=6.0,
        min=0.0,
        max=30.0,
        soft_min=0.0,
        soft_max=20.0,
        step=50,
        precision=1,
    )

    global_damping_rate: FloatProperty(
        name="Global Damping",
        description=(
            "Per-substep velocity damping rate passed to NeDO PhysicsConfig.damping_rate (1/s) "
            "for both cloth and soft bodies (1-3 keeps cloth crisp without micro-buzz; 10-16 settles tight straps calmly)"
        ),
        default=1.5,
        min=0.0,
        max=30.0,
        soft_min=0.0,
        soft_max=20.0,
        step=50,
        precision=1,
    )

    body_contact_radius: FloatProperty(
        name="Body Contact Radius",
        description="Contact offset radius against the kinematic body proxy collider (meters)",
        default=0.002,
        min=0.0002,
        max=0.02,
        precision=4,
    )

    cloth_contact_radius: FloatProperty(
        name="Cloth Contact Radius",
        description="Contact radius for cloth-cloth and cloth-tet collision (meters)",
        default=0.0015,
        min=0.0002,
        max=0.02,
        precision=4,
    )

    # Persistent datablock pointers for Test Motion Action ownership & rename/duplicate-proof restore
    test_motion_target_obj: PointerProperty(
        name="Test Motion Target",
        type=bpy.types.Object,
        options={"HIDDEN"},
    )
    test_motion_orig_action: PointerProperty(
        name="Test Motion Original Action",
        type=bpy.types.Action,
        options={"HIDDEN"},
    )
    test_motion_owned_action: PointerProperty(
        name="Test Motion Owned Action",
        type=bpy.types.Action,
        options={"HIDDEN"},
    )
    preview_camera_obj: PointerProperty(
        name="Preview Camera Object",
        type=bpy.types.Object,
        options={"HIDDEN"},
    )


_CLASSES = (
    NedoAddonPreferences,
    NedoClothItem,
    NedoSoftItem,
    NedoCrossStitchItem,
    NedoSkinConformItem,
    NedoRigidAccessoryItem,
    NedoSoftTieAnchorItem,
    NedoSceneSettings,
)


def register() -> None:
    for cls in _CLASSES:
        if not getattr(cls, "is_registered", False):
            bpy.utils.register_class(cls)
    if not hasattr(bpy.types.Scene, "nedo_settings"):
        bpy.types.Scene.nedo_settings = PointerProperty(type=NedoSceneSettings)


def unregister() -> None:
    if hasattr(bpy.types.Scene, "nedo_settings"):
        try:
            del bpy.types.Scene.nedo_settings
        except Exception:
            pass
    for cls in reversed(_CLASSES):
        if getattr(cls, "is_registered", False) or hasattr(cls, "bl_rna"):
            try:
                bpy.utils.unregister_class(cls)
            except RuntimeError:
                pass
