# SPDX-License-Identifier: Apache-2.0
"""Human-friendly 4-step bilingual (ZH/EN) View3D N-Panel UI for NeDO Character Physics."""

from __future__ import annotations

import json
import unicodedata

import bpy

from .amd_opencl_client import DEVICE as AMD_OPENCL_DEVICE, opencl_status, selected_local_device
from .amd_rebind import scene_claim, use_verified_rebind
from .i18n import get_enum_items, localize_runtime_text, tr
from .properties import get_addon_preferences


def _draw_wrapped_label(layout, text: str, width: int = 38, icon: str = "NONE", *, context=None) -> None:
    """Wrap CJK, English and long unbroken diagnostic tokens in the narrow sidebar."""
    lines = []
    for paragraph in text.splitlines():
        rest = paragraph.strip()
        while rest:
            cells = 0
            split = 0
            soft_split = 0
            for i, char in enumerate(rest):
                wide = unicodedata.east_asian_width(char) in ("F", "W")
                cells += 2 if wide else 1
                if cells > width:
                    break
                if char in "（「《【":
                    if i > 0:
                        soft_split = i
                elif char.isspace() or char in "/,，。；、）":
                    soft_split = i + 1
                    split = i + 1
                elif wide:
                    split = i + 1
            else:
                lines.append(rest)
                break
            chosen = soft_split if soft_split >= i // 2 else split
            cut = chosen if chosen >= i // 2 and chosen else max(1, i)
            lines.append(rest[:cut].rstrip())
            rest = rest[cut:].lstrip()
    col = layout.column(align=True)
    settings = context.scene.nedo_settings if context is not None and len(lines) > 4 else None
    expanded = settings is None or settings.show_status_details
    for i, line in enumerate(lines if expanded else lines[:4]):
        col.label(text=line, icon=icon if i == 0 else "NONE")
    if settings is not None:
        col.prop(settings, "show_status_details", text=tr(context, "status_details"),
                 icon="TRIA_DOWN" if expanded else "TRIA_RIGHT", emboss=False)


def _preset_display_label(enum_key: str, value: str, context: bpy.types.Context) -> str:
    for ident, label, _desc in get_enum_items(enum_key, context):
        if ident == value:
            return label
    return value


def _parse_preflight_issues(settings) -> list[dict[str, object]]:
    raw = str(getattr(settings, "last_preflight_issues_json", "") or "").strip()
    if not raw:
        return []
    try:
        items = json.loads(raw)
    except Exception:
        return []
    if not isinstance(items, list):
        return []
    return [it for it in items if isinstance(it, dict)]


def _parse_cloth_triage(settings) -> list[dict[str, object]]:
    raw = str(getattr(settings, "last_cloth_triage_json", "") or "").strip()
    if not raw:
        return []
    try:
        items = json.loads(raw)
    except Exception:
        return []
    if not isinstance(items, list):
        return []
    return [it for it in items if isinstance(it, dict)]


def _draw_cloth_triage(
    layout: bpy.types.UILayout,
    context: bpy.types.Context,
    settings,
) -> None:
    items = _parse_cloth_triage(settings)
    if not items:
        return
    flagged = [it for it in items if it.get("suitability") in {"UNSUITABLE", "CAUTION"}]
    if not flagged:
        return
    box = layout.box()
    box.label(text=tr(context, "exp_triage_title"), icon="ERROR" if any(it.get("suitability") == "UNSUITABLE" for it in flagged) else "INFO")
    for it in flagged[:4]:
        suit = str(it.get("suitability", "CAUTION"))
        name = str(it.get("name", ""))
        tris = int(it.get("tris", 0))
        inter = int(it.get("self_intersections", 0))
        capped = bool(it.get("self_intersections_capped", False))
        inter_s = f">={inter}" if capped else str(inter)
        icon = "ERROR" if suit == "UNSUITABLE" else "INFO"
        item_row = box.row(align=True)
        if suit == "UNSUITABLE":
            item_row.label(text=f"{name}: {tris:,} tris, {inter_s} self-X", icon=icon)
        else:
            isl = int(it.get("loose_islands", 1))
            item_row.label(text=f"{name}: {tris:,} tris, {isl} parts", icon=icon)
        if name:
            sp_btn = item_row.operator("nedo.split_cloth_islands", text="", icon="MOD_EXPLODE")
            sp_btn.target = name
    act_row = box.row(align=True)
    act_row.operator("nedo.express_soft_only", text=tr(context, "btn_exp_soft_only"), icon="MOD_SOFT")
    split_op = act_row.operator("nedo.split_cloth_islands", text=tr(context, "btn_exp_split_cloth"), icon="MOD_EXPLODE")
    split_op.target = str(flagged[0].get("name", ""))


def _draw_preflight_issues(
    layout: bpy.types.UILayout,
    context: bpy.types.Context,
    settings,
) -> None:
    items = _parse_preflight_issues(settings)
    if not items:
        return

    # Sort errors, actual warnings, then advisory information.
    order = {"error":0, "warning":1, "info":2}
    ordered = sorted(items, key=lambda it: order.get(it.get("severity"), 1))
    deduped: list[dict[str, object]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for it in ordered:
        code_k = str(it.get("code", ""))
        target_k = str(it.get("target", ""))
        msg_k = str(it.get("message", "")) if code_k in {"SOLVER_SETTING_INVALID", "SOLVER_SETTING_WARNING", "DEEP_PREFLIGHT_ERROR", "DEEP_PREFLIGHT_WARNING"} else ""
        key = (code_k, target_k, msg_k)
        if key[0] and key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(it)
    if not deduped:
        return

    has_fixable = any(
        bool(it.get("can_auto_fix", False)) and str(it.get("code", "")) for it in deduped
    )
    has_errors = any(it.get("severity") == "error" for it in deduped)
    if has_fixable:
        header_key = "exp_issues_title"
    elif has_errors:
        header_key = "exp_issues_manual_title"
    else:
        header_key = "exp_warnings_title"

    box = layout.box()
    _draw_wrapped_label(
        box,
        tr(context, header_key),
        width=34,
        icon="ERROR" if has_errors else "INFO",
    )
    for issue in deduped[:6]:
        sev = str(issue.get("severity", "warning"))
        msg = str(issue.get("message", "") or "")
        code = str(issue.get("code", "") or "")
        target = str(issue.get("target", "") or "")
        can_fix = bool(issue.get("can_auto_fix", False))
        label_key = str(issue.get("fix_label_key", "") or "")
        code_key = f"issue_{code}" if code else ""
        short_title = tr(context, code_key) if code_key else ""
        if short_title == code_key or not short_title:
            short_title = msg
        display_text = f"{short_title} ({target})" if target else short_title
        if code == "CLOTH_INITIAL_OVERLAP":
            details = issue.get("details")
            count = details.get("count") if isinstance(details, dict) else None
            display_text = f"{short_title}: {count}" if type(count) is int else msg
        elif code.startswith("AMD_BROADPHASE_") or code == "CLOTH_SELF_INTERSECT":
            display_text = f"{short_title}: {msg}" if short_title != msg else msg
        issue_icon = "ERROR" if sev == "error" else "INFO"

        if can_fix and code:
            col_i = box.column(align=True)
            _draw_wrapped_label(col_i, display_text, width=34, icon=issue_icon)
            fix_lbl = tr(context, label_key) if label_key else tr(context, "btn_fix")
            row_btn = col_i.row(align=True)
            clearance = 0.0
            if code == "CLOTH_CAGE_INTERSECT" and target:
                matches = [slot for slot in getattr(settings, "cloth_items", ())
                           if getattr(getattr(slot, "obj", None), "name", None) == target]
                if len(matches) == 1:
                    clearance = getattr(matches[0], "auto_clearance_mm", 0.0)
            if clearance > 0:
                fix_lbl = tr(context, "clearance_proxy_recheck")
            op = row_btn.operator("nedo.fix_preflight_issue", text=fix_lbl, icon="TOOL_SETTINGS")
            op.code = "CLOTH_PROXY_AUTO_CLEARANCE" if clearance > 0 else code
            op.target = target
            if clearance > 0:
                op.auto_clearance_mm = clearance
        else:
            _draw_wrapped_label(box, display_text, width=34, icon=issue_icon)
            details = issue.get("details") if isinstance(issue.get("details"), dict) else {}
            if code == "CLOTH_PROXY_RECEIPT_MISMATCH" or details.get("recovery_op") == "nedo.restore_cloth_sources":
                if details.get("proxy_readonly"):
                    _draw_wrapped_label(box, tr(context, "hint_restore_proxy_before_fix"), width=34, icon="INFO")
                recovery = box.row(align=True)
                recovery.enabled = not settings.is_running
                recovery.operator("nedo.restore_cloth_sources", text=tr(context, "btn_restore_cloth_source"))
            if code == "AMD_BROADPHASE_EXCEEDED" and target and any(
                slot.obj is not None and slot.obj.name == target for slot in settings.cloth_items
            ):
                proxy_row = box.row(align=True)
                proxy_row.enabled = not settings.is_running
                op = proxy_row.operator("nedo.build_cloth_sim_proxy", text=tr(context, "btn_build_cloth_proxy"))
                op.cloth_name = target
    if len(deduped) > 6:
        box.label(text=f"+{len(deduped) - 6} ...", icon="INFO")


def _draw_advanced_tissue_controls(
    layout: bpy.types.UILayout,
    context: bpy.types.Context,
    settings,
    s_item,
) -> None:
    """Compact collapsible Advanced Tissue sliders (shown only for non-UNIFORM presets)."""
    if str(getattr(s_item, "tissue_preset", "UNIFORM")) == "UNIFORM":
        return
    adv_row = layout.row()
    adv_row.prop(
        settings,
        "show_advanced_tissue",
        text=tr(context, "adv_tissue"),
        icon="TRIA_DOWN" if settings.show_advanced_tissue else "TRIA_RIGHT",
        emboss=False,
    )
    if settings.show_advanced_tissue:
        adv_box = layout.box()
        col = adv_box.column(align=True)
        col.enabled = not settings.is_running
        col.prop(s_item, "tissue_surface_softness", text=tr(context, "tissue_surface_softness"), slider=True)
        col.prop(s_item, "tissue_core_firmness", text=tr(context, "tissue_core_firmness"), slider=True)
        col.prop(s_item, "tissue_upper_support", text=tr(context, "tissue_upper_support"), slider=True)


def _draw_live_preview_controls(
    layout: bpy.types.UILayout,
    context: bpy.types.Context,
    settings,
) -> None:
    """Compact bilingual M2 Live Viewport Preview controls for Express Card 2 and Pro Step 3."""
    lp_box = layout.box()
    lp_active = bool(getattr(settings, "live_preview_active", False))
    if not lp_active:
        if hasattr(settings, "live_preview_transport_normals"):
            normals_row = lp_box.row(align=True)
            normals_row.enabled = not settings.is_running
            normals_row.prop(settings, "live_preview_transport_normals", text=tr(context, "live_preview_transport_normals"))
        row = lp_box.row(align=True)
        row.scale_y = 1.15
        sub_start = row.row(align=True)
        sub_start.enabled = (not settings.is_running) and (len(settings.soft_items) > 0)
        sub_start.operator("nedo.start_live_preview", text=tr(context, "btn_live_start"), icon="PLAY")
        sub_chk = row.row(align=True)
        sub_chk.enabled = not settings.is_running
        sub_chk.operator("nedo.check_live_preview_env", text="", icon="CHECKMARK")
        if len(settings.soft_items) == 0:
            lp_box.label(text=tr(context, "live_preview_no_soft_hint"), icon="INFO")
        env_msg = str(getattr(settings, "live_preview_env_status", "") or "")
        if env_msg:
            env_ready = bool(getattr(settings, "live_preview_env_ready", False))
            env_row = lp_box.row(align=True)
            env_row.label(
                text=localize_runtime_text(context, env_msg),
                icon="CHECKMARK" if env_ready else "ERROR",
            )
            if not env_ready:
                op_lp_prefs = env_row.operator(
                    "preferences.addon_show",
                    text=tr(context, "btn_open_gpu_prefs"),
                    icon="PREFERENCES",
                )
                op_lp_prefs.module = __package__
    else:
        row = lp_box.row(align=True)
        row.scale_y = 1.15
        row.operator("nedo.stop_live_preview", text=tr(context, "btn_live_stop"), icon="PAUSE")
        row.operator("nedo.reset_live_preview", text=tr(context, "btn_live_reset"), icon="LOOP_BACK")
        status_msg = str(getattr(settings, "live_preview_status", "") or "")
        fps_v = float(getattr(settings, "live_preview_fps", 0.0))
        ms_v = float(getattr(settings, "live_preview_worker_ms", 0.0))
        min_j_v = float(getattr(settings, "live_preview_min_j", 1.0))
        param_rev_v = int(getattr(settings, "live_preview_param_rev", 0))
        if "|" in status_msg:
            backend_tag = status_msg.split("|", 1)[0].strip()
            line1 = f"{backend_tag} | {fps_v:.0f} FPS | {ms_v:.1f} ms"
        elif status_msg:
            line1 = status_msg
        else:
            line1 = f"{fps_v:.0f} FPS | {ms_v:.1f} ms"
        lp_box.label(text=line1, icon="INFO")
        line2 = f"minJ {min_j_v:.2f} | {tr(context, 'live_sync_lbl')} #{param_rev_v}"
        if "[recovered]" in status_msg:
            line2 += " [rec]"
        j_icon = "CHECKMARK" if min_j_v > 0.05 else ("ERROR" if min_j_v <= 0.0 else "INFO")
        lp_box.label(text=line2, icon=j_icon)
        lp_box.label(text=tr(context, "live_preview_auto_stop_hint"), icon="INFO")
        normals_status = str(getattr(settings, "live_preview_normals_status", "") or "")
        if normals_status:
            _draw_wrapped_label(lp_box, normals_status, width=34, icon="INFO", context=context)


def _count_selected_body_verts(body_obj: bpy.types.Object | None) -> int:
    """Fast read-only count of selected vertices on body_obj for manual selection UI feedback."""
    if body_obj is None or body_obj.type != "MESH" or body_obj.data is None:
        return 0
    mesh = body_obj.data
    try:
        if body_obj.mode == "EDIT" and bool(getattr(mesh, "is_editmode", False)):
            import bmesh  # noqa: PLC0415

            bm = bmesh.from_edit_mesh(mesh)
            return sum(1 for v in bm.verts if v.select)
        verts = getattr(mesh, "vertices", None)
        if verts is None:
            return 0
        return sum(1 for v in verts if v.select)
    except Exception:
        return 0


def _count_selected_body_faces(body_obj: bpy.types.Object | None) -> tuple[int, int]:
    """Fast read-only count of ``(selected_faces, total_faces)`` on ``body_obj``."""
    if body_obj is None or body_obj.type != "MESH" or body_obj.data is None:
        return (0, 0)
    mesh = body_obj.data
    try:
        if bool(getattr(mesh, "is_editmode", False)):
            import bmesh  # noqa: PLC0415

            bm = bmesh.from_edit_mesh(mesh)
            total = len(bm.faces)
            if total <= 0:
                return (0, 0)
            return (sum(1 for f in bm.faces if f.select), total)
        polys = getattr(mesh, "polygons", None)
        if polys is None:
            return (0, 0)
        total = len(polys)
        if total <= 0:
            return (0, 0)
        return (sum(1 for p in polys if p.select), total)
    except Exception:
        return (0, 0)


def _get_circle_brush_props(context: bpy.types.Context):
    """Return active Edit-Mode ``view3d.select_circle`` operator properties when Circle Select is active."""
    ws = getattr(context, "workspace", None)
    if ws is None:
        return None
    try:
        tool = ws.tools.from_space_view3d_mode("EDIT_MESH")
        if tool is not None and str(getattr(tool, "idname", "")) == "builtin.select_circle":
            return tool.operator_properties("view3d.select_circle")
    except Exception:
        pass
    return None


_FAMILY_I18N_KEYS: dict[str, str] = {
    "bust": "region_fam_bust",
    "glutes": "region_fam_glutes",
    "thigh": "region_fam_thigh",
    "upperarm": "region_fam_upperarm",
    "abdomen": "region_fam_abdomen",
}


def _collect_soft_families(settings) -> list[str]:
    """Return ordered unique anatomical family keys from body-eligible ``settings.soft_items``."""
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


def _localized_family_label(context: bpy.types.Context | None, family: str) -> str:
    """Return localized display name for an anatomical soft-region family, falling back to raw name."""
    raw = str(family or "").strip()
    key = _FAMILY_I18N_KEYS.get(raw.lower())
    if key is not None:
        return tr(context, key)
    return raw or "Custom"


def _draw_refine_soft_buttons(
    layout: bpy.types.UILayout,
    context: bpy.types.Context,
    settings,
) -> None:
    """Draw explicit per-family Refine buttons so multi-region scenes never load the wrong region."""
    body_obj = getattr(settings, "body_object", None)
    enabled = (body_obj is not None) and (not settings.is_running)
    families = _collect_soft_families(settings)
    if not families:
        return
    if len(families) == 1:
        fam = families[0]
        lbl = _localized_family_label(context, fam)
        ref_row = layout.row(align=True)
        ref_row.enabled = enabled
        op = ref_row.operator(
            "nedo.load_soft_selection",
            text=tr(context, "btn_refine_soft_one").format(region=lbl),
            icon="BRUSH_DATA",
        )
        if op is not None:
            op.region_family = fam
        return
    for start in range(0, len(families), 2):
        ref_row = layout.row(align=True)
        ref_row.enabled = enabled
        for fam in families[start : start + 2]:
            lbl = _localized_family_label(context, fam)
            op = ref_row.operator(
                "nedo.load_soft_selection",
                text=tr(context, "btn_refine_soft_multi").format(region=lbl),
                icon="BRUSH_DATA",
            )
            if op is not None:
                op.region_family = fam


def _draw_body_selection_toolbar(
    layout: bpy.types.UILayout,
    context: bpy.types.Context,
    settings,
) -> None:
    """Global Edit-Mode selection toolbar rendered whenever body_object is in Edit Mode."""
    body_obj = getattr(settings, "body_object", None)
    if body_obj is None or body_obj.mode != "EDIT":
        return

    tb_box = layout.box()
    purpose = str(getattr(settings, "body_edit_purpose", "NONE") or "NONE").upper()
    auto_reg = str(getattr(settings, "auto_cage_region", "") or "").upper()
    region_lbl = str(getattr(settings, "selection_region_name", "") or "Custom").strip() or "Custom"
    if purpose == "SOFT_REFINE":
        title_text = tr(context, "sel_toolbar_refine").format(
            region=_localized_family_label(context, region_lbl)
        )
    elif purpose == "SOFT_NEW":
        title_text = tr(context, "sel_toolbar_soft_new")
    elif purpose == "COLLIDER":
        title_text = tr(context, "sel_toolbar_collider")
    else:
        title_text = tr(context, "sel_toolbar_manual")
    tb_box.label(text=title_text, icon="BRUSH_DATA")
    if purpose == "SOFT_REFINE":
        _draw_wrapped_label(tb_box, tr(context, "sel_refine_orange_hint"), icon="INFO")

    sel_faces, total_faces = _count_selected_body_faces(body_obj)
    n_sel_verts = _count_selected_body_verts(body_obj)
    min_ready = 4 if purpose == "COLLIDER" else 12
    if total_faces > 0:
        is_ready = (n_sel_verts >= min_ready) if n_sel_verts > 0 else (sel_faces > 0)
        face_key = "sel_faces_ready" if (sel_faces > 0 and is_ready) else "sel_faces_need"
        tb_box.label(
            text=tr(context, face_key).format(n=sel_faces),
            icon="CHECKMARK" if (sel_faces > 0 and is_ready) else "INFO",
        )
    else:
        count_key = "sel_count_ready" if n_sel_verts >= min_ready else "sel_count_need"
        tb_box.label(
            text=tr(context, count_key).format(n=n_sel_verts),
            icon="CHECKMARK" if n_sel_verts >= min_ready else "INFO",
        )

    if total_faces > 0 and sel_faces >= max(1, int(0.95 * total_faces)):
        warn_box = tb_box.box()
        warn_box.alert = True
        _draw_wrapped_label(warn_box, tr(context, "sel_all_selected_warn"), icon="ERROR")

    circle_props = _get_circle_brush_props(context)
    cur_mode = str(getattr(circle_props, "mode", "") or "") if circle_props is not None else ""
    brush_row = tb_box.row(align=True)
    brush_row.enabled = not settings.is_running
    op_add = brush_row.operator(
        "nedo.set_selection_brush",
        text=tr(context, "btn_brush_add"),
        icon="ADD",
        depress=(circle_props is not None and cur_mode == "ADD"),
    )
    if op_add is not None:
        op_add.mode = "ADD"
    op_sub = brush_row.operator(
        "nedo.set_selection_brush",
        text=tr(context, "btn_brush_sub"),
        icon="REMOVE",
        depress=(circle_props is not None and cur_mode == "SUB"),
    )
    if op_sub is not None:
        op_sub.mode = "SUB"

    rad_row = tb_box.row(align=True)
    rad_row.enabled = not settings.is_running
    rad_row.prop(settings, "selection_brush_radius", text=tr(context, "sel_brush_radius"), slider=True)

    util_row = tb_box.row(align=True)
    util_row.enabled = not settings.is_running
    util_row.operator("nedo.clear_body_selection", text=tr(context, "btn_clear_selection"), icon="X")
    util_row.operator("nedo.mirror_body_selection", text=tr(context, "btn_mirror_sel"), icon="MOD_MIRROR")

    tb_box.label(text=tr(context, "sel_brush_shortcut_hint"), icon="INFO")

    is_soft_edit = purpose in {"SOFT_REFINE", "SOFT_NEW"} or (purpose != "COLLIDER" and auto_reg == "FROM_SELECTION")
    if is_soft_edit:
        tb_box.prop(settings, "selection_region_name", text=tr(context, "sel_region_name"))
        tb_box.prop(settings, "selection_split_lr", text=tr(context, "sel_split_lr"))

    act_row = tb_box.row(align=True)
    act_row.scale_y = 1.2
    act_row.enabled = not settings.is_running
    if purpose == "COLLIDER":
        act_row.operator(
            "nedo.cancel_body_edit",
            text=tr(context, "btn_cancel_edit"),
            icon="CANCEL",
        )
    elif is_soft_edit:
        sub_apply = act_row.row(align=True)
        sub_apply.enabled = n_sel_verts >= 12
        sub_apply.operator(
            "nedo.build_soft_from_selection",
            text=tr(context, "btn_apply_soft_sel"),
            icon="MOD_SOFT",
        )
        act_row.operator(
            "nedo.cancel_body_edit",
            text=tr(context, "btn_cancel_edit"),
            icon="CANCEL",
        )
    else:
        sub_apply = act_row.row(align=True)
        sub_apply.enabled = n_sel_verts >= 12
        sub_apply.operator(
            "nedo.build_soft_from_selection",
            text=tr(context, "btn_apply_soft_sel"),
            icon="MOD_SOFT",
        )
        act_row.operator(
            "nedo.cancel_body_edit",
            text=tr(context, "btn_exit_edit_plain"),
            icon="CANCEL",
        )


def _draw_manual_selection_guide(
    layout: bpy.types.UILayout,
    context: bpy.types.Context,
    settings,
    *,
    show_build_button: bool = True,
) -> None:
    """Clear step-by-step paint-selection guide shown whenever auto_cage_region == 'FROM_SELECTION'."""
    body_obj = getattr(settings, "body_object", None)
    in_body_edit = bool(body_obj is not None and body_obj.mode == "EDIT")
    if in_body_edit:
        _draw_body_selection_toolbar(layout, context, settings)
        return

    sel_box = layout.box()
    sel_box.label(text=tr(context, "sel_guide_1"), icon="BRUSH_DATA")
    sel_box.label(text=tr(context, "sel_guide_2"), icon="MOD_SOFT")

    n_sel = _count_selected_body_verts(body_obj)
    if body_obj is not None and body_obj.mode == "OBJECT" and n_sel > 0.4 * len(body_obj.data.vertices):
        _draw_wrapped_label(sel_box, tr(context, "sel_stale").format(n=n_sel), icon="INFO")
    else:
        count_key = "sel_count_ready" if n_sel >= 12 else "sel_count_need"
        sel_box.label(
            text=tr(context, count_key).format(n=n_sel),
            icon="CHECKMARK" if n_sel >= 12 else "INFO",
        )

    row_btn = sel_box.row(align=True)
    row_btn.enabled = body_obj is not None and not settings.is_running
    op = row_btn.operator(
        "nedo.toggle_body_edit_mode",
        text=tr(context, "btn_paint_select"),
        icon="BRUSH_DATA",
    )
    if op is not None:
        op.clear_selection = True
        op.purpose = "SOFT_NEW"
    if n_sel > 0:
        row_btn.operator("nedo.clear_body_selection", text=tr(context, "btn_clear_selection"), icon="X")

    if body_obj is not None and len(getattr(settings, "soft_items", ())) > 0:
        _draw_refine_soft_buttons(sel_box, context, settings)

    if show_build_button:
        sub_go = sel_box.row(align=True)
        sub_go.enabled = (n_sel >= 12) and not settings.is_running
        sub_go.operator(
            "nedo.build_soft_from_selection",
            text=tr(context, "btn_build_sel_soft"),
            icon="MOD_SOFT",
        )
    sel_box.prop(settings, "selection_region_name", text=tr(context, "sel_region_name"))
    sel_box.prop(settings, "selection_split_lr", text=tr(context, "sel_split_lr"))


def _draw_helper_visibility_row(
    layout: bpy.types.UILayout,
    context: bpy.types.Context,
    settings,
) -> None:
    """Split purple soft-cage vs cyan proxy-collider visibility toggles so users never confuse them."""
    from .express_tools import is_helper_visible  # noqa: PLC0415

    has_soft = any(
        getattr(it, "cage_obj", None) is not None for it in getattr(settings, "soft_items", ())
    )
    proxy = getattr(settings, "proxy_collider", None)
    has_proxy = proxy is not None
    soft_vis = any(
        is_helper_visible(context, getattr(it, "cage_obj", None))
        for it in getattr(settings, "soft_items", ())
    )
    proxy_vis = is_helper_visible(context, proxy)

    vis_row = layout.row(align=True)
    sub_s = vis_row.row(align=True)
    sub_s.enabled = has_soft
    op_s = sub_s.operator(
        "nedo.toggle_helpers",
        text=tr(context, "btn_toggle_soft_cages"),
        icon="HIDE_OFF" if soft_vis else "HIDE_ON",
    )
    op_s.target = "SOFT"

    sub_p = vis_row.row(align=True)
    sub_p.enabled = has_proxy
    op_p = sub_p.operator(
        "nedo.toggle_helpers",
        text=tr(context, "btn_toggle_proxy"),
        icon="HIDE_OFF" if proxy_vis else "HIDE_ON",
    )
    op_p.target = "PROXY"

    if soft_vis or proxy_vis:
        layout.label(text=tr(context, "helper_vis_legend"), icon="INFO")


def _draw_custom_vgroup_selectors(layout, context: bpy.types.Context, settings) -> None:
    """Draw custom vertex group selectors (L/Primary and optional R) with safe fallback."""
    body_obj = getattr(settings, "body_object", None)
    if body_obj is not None and getattr(body_obj, "type", None) == "MESH":
        layout.prop_search(
            settings,
            "auto_cage_vgroup_l",
            body_obj,
            "vertex_groups",
            text=tr(context, "vg_l"),
        )
        layout.prop_search(
            settings,
            "auto_cage_vgroup_r",
            body_obj,
            "vertex_groups",
            text=tr(context, "vg_r"),
        )
    else:
        layout.label(text=tr(context, "custom_body_required"), icon="INFO")
        fields = layout.column()
        fields.enabled = False
        fields.prop(settings, "auto_cage_vgroup_l", text=tr(context, "vg_l"))
        fields.prop(settings, "auto_cage_vgroup_r", text=tr(context, "vg_r"))


def _draw_express_panel(
    layout: bpy.types.UILayout,
    context: bpy.types.Context,
    settings,
    prefs,
) -> None:
    """Clean 4-card Express Mode panel designed for human beginners."""
    from .runtime_panel import draw_managed_runtime
    draw_managed_runtime(layout, context, prefs)
    # Card 1: Character & Test Motion
    card1 = layout.box()
    card1.label(text=tr(context, "exp_sec_1"), icon="OUTLINER_OB_ARMATURE")
    card1.prop(settings, "body_object", text=tr(context, "body_object"))
    det_row = card1.row()
    det_row.scale_y = 1.15
    op_det = det_row.operator(
        "nedo.smart_detect_scene",
        text=tr(context, "btn_exp_detect"),
        icon="VIEWZOOM",
    )
    op_det.assign_clothes = True

    mot_row = card1.row(align=True)
    mot_row.prop(settings, "express_test_motion", text="")
    mot_row.operator("nedo.apply_test_motion", text=tr(context, "btn_exp_motion"), icon="ACTION")
    mot_row.operator("nedo.clear_test_motion", text="", icon="X")

    # Card 2: Softness & Clothes
    card2 = layout.box()
    card2.label(text=tr(context, "exp_sec_2"), icon="MOD_CLOTH")
    _draw_cloth_proxy_tools(card2, context, settings)
    _draw_express_follower_banner(card2, context, settings)
    body_obj = getattr(settings, "body_object", None)
    in_body_edit = bool(body_obj is not None and body_obj.mode == "EDIT")
    soft_col = card2.column(align=True)
    soft_col.enabled = not settings.is_running
    soft_col.prop(settings, "auto_cage_region", text=tr(context, "auto_region"))
    if in_body_edit:
        _draw_body_selection_toolbar(soft_col, context, settings)
    elif settings.auto_cage_region == "FROM_SELECTION":
        _draw_manual_selection_guide(soft_col, context, settings, show_build_button=True)
    elif settings.auto_cage_region == "CUSTOM":
        _draw_custom_vgroup_selectors(soft_col, context, settings)
    if len(settings.soft_items) > 0:
        if len(settings.soft_items) > 1:
            soft_col.template_list(
                "NEDO_UL_soft_list",
                "",
                settings,
                "soft_items",
                settings,
                "soft_active_index",
                rows=2,
            )
        s_idx = max(0, min(int(settings.soft_active_index), len(settings.soft_items) - 1))
        s_item = settings.soft_items[s_idx]
        cage_lbl = s_item.cage_obj.name if s_item.cage_obj is not None else tr(context, "no_cage")
        if len(settings.soft_items) > 1:
            cage_lbl = f"{cage_lbl} ({s_idx + 1}/{len(settings.soft_items)})"
        soft_col.label(text=cage_lbl, icon="MOD_SOFT")
        soft_col.prop(s_item, "preset", text=tr(context, "soft_preset"))
        soft_col.prop(s_item, "young_modulus_kpa", text=tr(context, "soft_kpa_slider"), slider=True)
        soft_col.label(text=tr(context, "soft_kpa_hint"), icon="INFO")
        soft_col.prop(s_item, "tissue_preset", text=tr(context, "tissue_preset"))
        _draw_advanced_tissue_controls(soft_col, context, settings, s_item)
    else:
        soft_col.prop(settings, "auto_cage_preset", text=tr(context, "soft_stiffness"))
        soft_col.prop(settings, "auto_cage_young_kpa", text=tr(context, "soft_kpa_slider"), slider=True)
        soft_col.label(text=tr(context, "soft_kpa_hint"), icon="INFO")
        soft_col.prop(settings, "auto_cage_tissue_preset", text=tr(context, "tissue_preset"))
    soft_col.prop(settings, "global_soft_damping", text=tr(context, "soft_damping"), slider=True)

    card2.separator(factor=0.3)
    row_c = card2.row()
    row_c.template_list(
        "NEDO_UL_cloth_list",
        "",
        settings,
        "cloth_items",
        settings,
        "cloth_active_index",
        rows=2,
    )
    col_c = row_c.column(align=True)
    col_c.operator("nedo.cloth_add", icon="ADD", text="")
    col_c.operator("nedo.cloth_remove", icon="REMOVE", text="")

    if 0 <= settings.cloth_active_index < len(settings.cloth_items):
        c_item = settings.cloth_items[settings.cloth_active_index]
        sub_c = card2.column(align=True)
        sub_c.prop(c_item, "preset", text=tr(context, "cloth_preset"))
        sub_c.prop(c_item, "express_garment_type", text=tr(context, "exp_garment_type"))
        pin_row = sub_c.row(align=True)
        op_pin = pin_row.operator("nedo.auto_pin_cloth", text=tr(context, "btn_exp_autopin"), icon="PINNED")
        op_pin.expand_delta = 0
        sub_more = pin_row.row(align=True)
        sub_more.enabled = int(c_item.express_pin_expand) < 6
        op_more = sub_more.operator("nedo.auto_pin_cloth", text=tr(context, "btn_exp_pin_more"), icon="ADD")
        op_more.expand_delta = 1
        sub_less = pin_row.row(align=True)
        sub_less.enabled = int(c_item.express_pin_expand) > 0
        op_less = sub_less.operator("nedo.auto_pin_cloth", text=tr(context, "btn_exp_pin_less"), icon="REMOVE")
        op_less.expand_delta = -1
        sub_c.label(text=tr(context, "exp_pin_hint"), icon="INFO")
        sub_c.operator("nedo.clear_pin_preview", text=tr(context, "btn_exp_clear_pin_vis"), icon="HIDE_ON")

    _draw_cloth_triage(card2, context, settings)

    prep_row = card2.row(align=True)
    prep_row.scale_y = 1.25
    prep_row.operator("nedo.express_prepare", text=tr(context, "btn_exp_prepare"), icon="MOD_SOFT")
    if len(settings.soft_items) > 0 and not in_body_edit:
        _draw_refine_soft_buttons(card2, context, settings)
    _draw_helper_visibility_row(card2, context, settings)
    _draw_live_preview_controls(card2, context, settings)

    # Card 3: Check & Solve
    card3 = layout.box()
    card3.label(text=tr(context, "exp_sec_3"), icon="PLAY")
    row_fr = card3.row(align=True)
    row_fr.prop(settings, "frame_start", text=tr(context, "frame_start"))
    row_fr.prop(settings, "frame_end", text=tr(context, "frame_end"))
    row_fr.operator("nedo.sync_scene_frames", text="", icon="TIME")

    card3.prop(settings, "execution_mode", text=tr(context, "exec_mode"))
    amd_check = None
    if settings.execution_mode == "LOCAL_SOLVE":
        local_dev = selected_local_device(prefs)
        is_amd = local_dev == AMD_OPENCL_DEVICE
        dev_lbl = _preset_display_label("local_device", local_dev, context)
        dev_row = card3.row(align=True)
        dev_row.label(text=f"{tr(context, 'local_device_lbl')}: {dev_lbl}", icon="PREFERENCES")
        op_prefs = dev_row.operator("preferences.addon_show", text=tr(context, "btn_open_gpu_prefs"), icon="PREFERENCES")
        op_prefs.module = __package__
        row_loc = card3.row(align=True)
        if is_amd:
            amd_check = opencl_status(prefs)
            row_loc.enabled = not settings.is_running and amd_check.state not in {"disabled", "checking"}
        row_loc.operator(
            "nedo.check_local_env",
            text=tr(context, "btn_check_amd") if is_amd else tr(context, "btn_check_local"),
            icon="CHECKMARK",
        )
        if amd_check is not None:
            icon = "CHECKMARK" if amd_check.ready else (
                "ERROR" if amd_check.state in {"disabled", "unavailable"} else "INFO"
            )
            _draw_wrapped_label(card3, localize_runtime_text(context, amd_check.message), icon=icon, context=context)
            if amd_check.state == "unchecked":
                card3.label(text=tr(context, "amd_expired_hint"), icon="INFO")
        elif settings.local_status_text:
            is_ready = bool(settings.local_env_ready) or settings.local_status_text.startswith("CUDA NeDO Ready")
            card3.label(
                text=settings.local_status_text,
                icon="CHECKMARK" if is_ready else "ERROR",
            )
    elif settings.execution_mode == "GPUDOCK_DIRECT":
        row_gd = card3.row(align=True)
        row_gd.operator("nedo.check_gpudock", text=tr(context, "btn_check_gd"), icon="CHECKMARK")
        row_gd.operator("nedo.release_gpudock", text=tr(context, "btn_release_gd"), icon="CANCEL")
        if settings.gpudock_status_text:
            card3.label(text=localize_runtime_text(context, settings.gpudock_status_text), icon="INFO")

        warm_box = card3.box()
        warm_box.enabled = not settings.is_running
        warm_box.prop(settings, "keep_remote_runtime", text=tr(context, "keep_remote_runtime"))
        reuse_name = str(getattr(settings, "reuse_remote_runtime", "") or "").strip()
        if reuse_name:
            warm_row = warm_box.row(align=True)
            warm_row.label(text=f"{tr(context, 'colab_warm_ready')}: {reuse_name}", icon="INFO")
        reuse_row = warm_box.row(align=True)
        reuse_row.prop(settings, "reuse_remote_runtime", text=tr(context, "reuse_remote_runtime"))
        clr_reuse = reuse_row.row(align=True)
        clr_reuse.enabled = bool(reuse_name) and not settings.is_running
        clr_reuse.operator("nedo.clear_reuse_runtime", text=tr(context, "btn_clear_reuse_runtime"), icon="X")

        conn_row = warm_box.row()
        conn_row.prop(
            settings,
            "show_advanced_solver",
            text=tr(context, "colab_resilience_label"),
            icon="TRIA_DOWN" if settings.show_advanced_solver else "TRIA_RIGHT",
            emboss=False,
        )
        if settings.show_advanced_solver:
            warm_box.prop(settings, "max_reconnects", text=tr(context, "max_reconnects"))
    else:
        card3.prop(settings, "sync_dir", text=tr(context, "sync_dir"))

    _draw_bake_presets(card3, context, settings)
    card3.prop(settings, "draft_mode", text=tr(context, "draft_mode"))
    card3.operator("nedo.preflight_check", text=tr(context, "btn_preflight"), icon="CHECKMARK")

    if settings.last_preflight_summary:
        parsed_issues = _parse_preflight_issues(settings)
        if settings.last_preflight_ok and not parsed_issues:
            card3.label(text=tr(context, "exp_all_clear"), icon="CHECKMARK")
        else:
            pf_text = localize_runtime_text(context, settings.last_preflight_summary)
            card3.label(
                text=f"{tr(context, 'preflight_lbl')}: {pf_text}",
                icon="INFO" if settings.last_preflight_ok else "ERROR",
            )
    _draw_preflight_issues(card3, context, settings)

    row_go = card3.row(align=True)
    row_go.scale_y = 1.4
    sub_solve = row_go.row(align=True)
    sub_solve.enabled = not settings.is_running
    if settings.execution_mode == "GPUDOCK_DIRECT":
        solve_text = tr(context, "btn_solve_colab")
        solve_icon = "EXPORT"
    elif settings.execution_mode == "LOCAL_SOLVE":
        if amd_check is not None:
            sub_solve.enabled = not settings.is_running and amd_check.ready
        solve_text = tr(context, "btn_solve_amd") if amd_check is not None else tr(context, "btn_solve_local")
        solve_icon = "PLAY"
    else:
        solve_text = tr(context, "btn_solve_sync")
        solve_icon = "EXPORT"
    sub_solve.operator("nedo.submit_solve", text=solve_text, icon=solve_icon)
    if settings.is_running:
        row_go.operator("nedo.cancel_job", text=tr(context, "btn_cancel"), icon="CANCEL")

    status_disp = localize_runtime_text(context, settings.status_text)
    _draw_wrapped_label(card3, f"{tr(context, 'status_lbl')}: {status_disp}", context=context)
    _draw_pinch_receipt(card3, context, settings)
    if settings.is_running or settings.progress > 0.0:
        card3.prop(settings, "progress", text=tr(context, "progress_lbl"), slider=True)

    # Card 4: Preview & Export Video
    card4 = layout.box()
    card4.label(text=tr(context, "exp_sec_4"), icon="RENDER_ANIMATION")
    if len(settings.soft_items) > 0:
        card4.prop(settings, "soft_cache_influence", text=tr(context, "soft_amplitude"), slider=True)

    cam_row = card4.row(align=True)
    for ident in ("FULL", "UPPER", "CLOSEUP"):
        lbl = _preset_display_label("express_camera_framing", ident, context)
        op_cam = cam_row.operator("nedo.setup_preview_camera", text=lbl, icon="CAMERA_DATA")
        op_cam.framing = ident

    mp4_row = card4.row()
    mp4_row.scale_y = 1.3
    mp4_row.operator("nedo.export_preview_mp4", text=tr(context, "btn_exp_mp4"), icon="RENDER_ANIMATION")

    util_row = card4.row(align=True)
    util_row.operator("nedo.export_alembic", text="Alembic", icon="EXPORT")
    util_row.operator("nedo.export_usd", text="USD", icon="EXPORT")
    rebind = bool(scene_claim(context.scene, settings.active_job_id) and use_verified_rebind(settings.execution_mode, selected_local_device(prefs)))
    if amd_check is None or rebind:
        util_row.operator("nedo.import_result", text=tr(context, "btn_rebind_amd" if rebind else "btn_import"), icon="IMPORT")
    if not rebind and scene_claim(context.scene, settings.active_job_id):
        util_row.operator("nedo.import_result", text=tr(context, "btn_rebind_amd"), icon="IMPORT").verified_amd_rebind = True
    clr = util_row.row(align=True)
    clr.enabled = not settings.is_running
    clr.operator("nedo.clear_caches", text="", icon="TRASH")


def _draw_bake_presets(parent, context, settings):
    box = parent.box()
    box.label(text=tr(context, "bake_preset_title"))
    col = box.column(align=True)
    col.enabled = not settings.is_running
    for name in ("STANDARD", "LONG_DANCE", "CLOSEUP_HIGH_PRECISION"):
        op = col.operator("nedo.apply_bake_preset", text=tr(context, "bake_preset_" + name))
        op.preset_name = name
    box.label(text=tr(context, "bake_preset_hint"), icon="INFO")
    box.operator("nedo.measure_closeup", text=tr(context, "closeup_measure"), icon="FILE_FOLDER")
    try:
        receipt = json.loads(getattr(settings, "last_report_json", "") or "{}")
    except (ValueError, TypeError):
        receipt = {}
    if isinstance(receipt, dict) and receipt.get("op") == "api.measure_closeup":
        box.label(text=tr(context, "closeup_measure_done" if receipt.get("ok") else "closeup_measure_failed"),
                  icon="INFO" if receipt.get("ok") else "ERROR")
        if receipt.get("ok"):
            for key in ("band_indentation", "lower_shoulder_bulge", "upper_shoulder_bulge"):
                value = receipt.get(key, {}).get("peak_mm")
                if isinstance(value, (float, int)):
                    box.label(text=f"{tr(context, key)}: {value:.3f} mm")
            rebound = receipt.get("release_rebound") or {}
            if isinstance(rebound.get("percent"), (float, int)):
                box.label(text=f"{tr(context, 'release_rebound')}: {rebound['percent']:.2f}%")
            box.label(text=tr(context, "closeup_sampled_only"), icon="INFO")


def _draw_long_dance_controls(parent, context, settings):
    col = parent.column()
    col.enabled = not settings.is_running and not getattr(settings, "live_preview_active", False)
    col.prop(settings, "broadphase_pair_capacity", text=tr(context, "broadphase_pair_capacity"))
    preset = col.operator("wm.context_set_int", text=tr(context, "dense_dance_preset"))
    preset.data_path = "scene.nedo_settings.broadphase_pair_capacity"
    preset.value = 1048576
    mode = str(getattr(settings, "execution_mode", "") or "").strip().upper()
    local_dev = selected_local_device(get_addon_preferences(context))
    filter_enabled = bool(getattr(settings, "broadphase_component_filter", False))
    filter_unsupported = mode == "GPUDOCK_DIRECT" or (mode == "LOCAL_SOLVE" and local_dev != AMD_OPENCL_DEVICE)
    filter_row = col.row()
    filter_row.enabled = (not filter_unsupported) or filter_enabled
    filter_row.prop(settings, "broadphase_component_filter", text=tr(context, "broadphase_component_filter"))
    if filter_unsupported:
        col.label(
            text=tr(context, "hint_component_filter_cpu_amd_only"),
            icon="ERROR" if filter_enabled else "INFO",
        )
    elif mode == "FOLDER_SYNC" and filter_enabled:
        col.label(text=tr(context, "hint_component_filter_folder_sync"), icon="INFO")
    col.prop(settings, "soft_pinch_recovery", text=tr(context, "soft_pinch_recovery"))


def _draw_pinch_receipt(parent, context, settings):
    from .importer import current_pinch_recovery
    receipt = current_pinch_recovery(settings)
    if not receipt:
        return
    box = parent.box()
    count = len(receipt["frames"])
    depth = receipt["max_residual_penetration_mm"]
    box.label(text=f"{tr(context, 'pinch_receipt')}: {count} / {depth:.4f}", icon="ERROR" if count else "INFO")
    if receipt["global_fuse"]:
        box.label(text=tr(context, "pinch_fuse"), icon="ERROR")


def _draw_cloth_proxy_tools(parent, context, settings):
    from .cloth_proxy import owned_proxy_state
    if hasattr(settings, "preroll_frames"):
        dance = parent.box()
        dance.enabled = not settings.is_running and not getattr(settings, "live_preview_active", False)
        dance.label(text=tr(context, "dance_preprocessing"))
        line = dance.row(align=True)
        line.prop(settings, "preroll_frames", text=tr(context, "dance_preroll"))
        preset = line.operator("wm.context_set_int", text=tr(context, "dance_15"))
        preset.data_path = "scene.nedo_settings.preroll_frames"
        preset.value = 15
        dance.prop(settings, "initial_overlap_exemption", text=tr(context, "initial_overlap_exemption"))
        if hasattr(settings, "broadphase_pair_capacity"):
            _draw_long_dance_controls(dance, context, settings)
        idx = getattr(settings, "cloth_active_index", -1)
        if 0 <= idx < len(settings.cloth_items):
            slot = settings.cloth_items[idx]
            for key in ("strip_inner_shell", "sanitize_topology", "merge_distance_m", "target_tris", "auto_clearance_mm"):
                dance.prop(slot, key, text=tr(context, key))
            if slot.obj and slot.auto_clearance_mm > 0:
                op = dance.operator("nedo.fix_preflight_issue", text=tr(context, "clearance_proxy_recheck"))
                op.code, op.target, op.auto_clearance_mm = "CLOTH_PROXY_AUTO_CLEARANCE", slot.obj.name, slot.auto_clearance_mm
    row = parent.row(align=True)
    row.enabled = not settings.is_running
    build = row.row(align=True)
    build.enabled = bool(len(settings.cloth_items))
    build.operator("nedo.build_cloth_sim_proxy", text=tr(context, "btn_build_cloth_proxy"))
    build.operator("nedo.bind_cloth_followers", text=tr(context, "btn_bind_cloth_followers"))
    undo = parent.row(align=True)
    undo.enabled = not settings.is_running and owned_proxy_state(context.scene)
    undo.operator("nedo.restore_cloth_sources", text=tr(context, "btn_restore_cloth_source"))


def _extract_detected_follower_summary(settings) -> dict[str, int]:
    raw = str(getattr(settings, "last_report_json", "") or "").strip()
    if not raw:
        return {"skin": 0, "rigid": 0, "trim": 0, "review": 0}
    try:
        report = json.loads(raw)
    except Exception:
        return {"skin": 0, "rigid": 0, "trim": 0, "review": 0}
    if not isinstance(report, dict):
        return {"skin": 0, "rigid": 0, "trim": 0, "review": 0}
    def count(key):
        rows = report.get(key)
        return sum(isinstance(row, dict) for row in rows) if isinstance(rows, list) else 0
    return {
        "skin": count("skin_conform_candidates"), "rigid": count("rigid_accessory_candidates"),
        "trim": count("follower_candidates"),
        "review": count("attachment_review_candidates") + count("follow_review_candidates"),
    }


def _draw_cloth_follower_options(parent, context, settings) -> None:
    """Collapsible structured proxy clearance and visual follower configuration drawer."""
    toggle_row = parent.row()
    is_open = bool(getattr(settings, "show_cloth_follower_options", False))
    toggle_row.prop(
        settings,
        "show_cloth_follower_options",
        text=tr(context, "cloth_follower_drawer"),
        icon="TRIA_DOWN" if is_open else "TRIA_RIGHT",
        emboss=False,
    )
    if not is_open:
        return

    box = parent.box()
    box.enabled = not bool(getattr(settings, "is_running", False))

    # 1. Strict rest clearance (build_cloth_sim_proxy)
    box.prop(settings, "use_strict_rest_clearance", text=tr(context, "use_strict_rest_clearance"))
    if getattr(settings, "use_strict_rest_clearance", False):
        box.prop(settings, "minimum_rest_clearance_mm", text=tr(context, "minimum_rest_clearance_mm"))

    # 2. Candidate prefill from smart detect report
    summary = _extract_detected_follower_summary(settings)
    if summary["skin"] or summary["rigid"] or summary["trim"] or summary["review"]:
        box.label(
            text=tr(context, "exp_follower_banner_summary").format(
                skin=summary["skin"], rigid=summary["rigid"], trim=summary["trim"]
            ),
            icon="INFO",
        )
    prefill_row = box.row(align=True)
    prefill_row.operator(
        "nedo.prefill_detected_followers",
        text=tr(context, "btn_prefill_followers"),
        icon="IMPORT",
    )

    # 3. Follower body override
    box.prop(settings, "follower_body_override", text=tr(context, "follower_body_override"))

    # 4. Skin-conform garments list
    box.separator(factor=0.3)
    box.label(text=tr(context, "skin_conform_label"), icon="MOD_CLOTH")
    row_sk = box.row()
    row_sk.template_list(
        "NEDO_UL_skin_conform_list",
        "",
        settings,
        "skin_conform_items",
        settings,
        "skin_conform_active_index",
        rows=2,
    )
    col_sk = row_sk.column(align=True)
    col_sk.operator("nedo.skin_conform_add", icon="ADD", text="")
    col_sk.operator("nedo.skin_conform_remove", icon="REMOVE", text="")
    skin_items = getattr(settings, "skin_conform_items", ())
    sk_idx = int(getattr(settings, "skin_conform_active_index", 0))
    if 0 <= sk_idx < len(skin_items):
        box.prop(skin_items[sk_idx], "obj", text=tr(context, "skin_conform_obj"))

    # 5. Rigid accessories list
    box.separator(factor=0.3)
    box.label(text=tr(context, "rigid_accessory_label"), icon="SNAP_VOLUME")
    row_rg = box.row()
    row_rg.template_list(
        "NEDO_UL_rigid_accessory_list",
        "",
        settings,
        "rigid_accessory_items",
        settings,
        "rigid_accessory_active_index",
        rows=2,
    )
    col_rg = row_rg.column(align=True)
    col_rg.operator("nedo.rigid_accessory_add", icon="ADD", text="")
    col_rg.operator("nedo.rigid_accessory_remove", icon="REMOVE", text="")
    rigid_items = getattr(settings, "rigid_accessory_items", ())
    rg_idx = int(getattr(settings, "rigid_accessory_active_index", 0))
    if 0 <= rg_idx < len(rigid_items):
        sub_rg = box.column(align=True)
        sub_rg.prop(rigid_items[rg_idx], "obj", text=tr(context, "rigid_accessory_obj"))
        sub_rg.prop(rigid_items[rg_idx], "parent", text=tr(context, "rigid_accessory_parent"))
        if rigid_items[rg_idx].obj is not None and getattr(rigid_items[rg_idx].obj, "type", None) == "MESH":
            sub_rg.prop_search(
                rigid_items[rg_idx],
                "anchor_vertex_group",
                rigid_items[rg_idx].obj,
                "vertex_groups",
                text=tr(context, "rigid_accessory_anchor_vg"),
            )
        else:
            sub_rg.prop(rigid_items[rg_idx], "anchor_vertex_group", text=tr(context, "rigid_accessory_anchor_vg"))

    # 6. Ring trims, soft ties & soft-tie anchors
    box.separator(factor=0.3)
    box.prop(settings, "follower_ring_names", text=tr(context, "follower_ring_names"))
    box.prop(settings, "follower_soft_tie_names", text=tr(context, "follower_soft_tie_names"))
    box.label(text=tr(context, "soft_tie_anchor_label"), icon="PINNED")
    row_ta = box.row()
    row_ta.template_list(
        "NEDO_UL_soft_tie_anchor_list",
        "",
        settings,
        "soft_tie_anchor_items",
        settings,
        "soft_tie_anchor_active_index",
        rows=2,
    )
    col_ta = row_ta.column(align=True)
    col_ta.operator("nedo.soft_tie_anchor_add", icon="ADD", text="")
    col_ta.operator("nedo.soft_tie_anchor_remove", icon="REMOVE", text="")
    anchor_items = getattr(settings, "soft_tie_anchor_items", ())
    ta_idx = int(getattr(settings, "soft_tie_anchor_active_index", 0))
    if 0 <= ta_idx < len(anchor_items):
        sub_ta = box.column(align=True)
        sub_ta.prop(anchor_items[ta_idx], "tie_obj", text=tr(context, "soft_tie_obj"))
        sub_ta.prop(anchor_items[ta_idx], "anchor_obj", text=tr(context, "soft_tie_anchor_obj"))
        if anchor_items[ta_idx].anchor_obj is not None and getattr(anchor_items[ta_idx].anchor_obj, "type", None) == "MESH":
            sub_ta.prop_search(
                anchor_items[ta_idx],
                "vertex_group",
                anchor_items[ta_idx].anchor_obj,
                "vertex_groups",
                text=tr(context, "soft_tie_anchor_vg"),
            )
        else:
            sub_ta.prop(anchor_items[ta_idx], "vertex_group", text=tr(context, "soft_tie_anchor_vg"))

    # 7. Local anti-poke & corrective smoothing
    box.separator(factor=0.3)
    active_cloth_obj = None
    cloth_items = getattr(settings, "cloth_items", ())
    c_idx = int(getattr(settings, "cloth_active_index", 0))
    if 0 <= c_idx < len(cloth_items):
        active_cloth_obj = getattr(cloth_items[c_idx], "obj", None)
    if active_cloth_obj is not None and getattr(active_cloth_obj, "type", None) == "MESH":
        box.prop_search(
            settings,
            "follower_anti_poke_group",
            active_cloth_obj,
            "vertex_groups",
            text=tr(context, "follower_anti_poke_group"),
        )
    else:
        box.prop(settings, "follower_anti_poke_group", text=tr(context, "follower_anti_poke_group"))
    box.prop(settings, "follower_clearance_mm", text=tr(context, "follower_clearance_mm"))

    anti_poke_group = str(getattr(settings, "follower_anti_poke_group", "") or "").strip()
    clearance_mm = float(getattr(settings, "follower_clearance_mm", 0.0))
    smooth_enabled = bool(anti_poke_group) and clearance_mm > 0.0
    smooth_row = box.row(align=True)
    smooth_row.enabled = smooth_enabled
    smooth_row.prop(settings, "local_smooth_iterations", text=tr(context, "local_smooth_iterations"))
    if not smooth_enabled:
        box.label(text=tr(context, "local_smooth_req_hint"), icon="INFO")

    box.prop(
        settings,
        "follower_allow_visual_self_intersection",
        text=tr(context, "follower_allow_visual_self_intersection"),
    )


def _draw_express_follower_banner(parent, context, settings) -> None:
    """Compact Express Card 2 banner shown only when detected candidates or configured followers exist."""
    summary = _extract_detected_follower_summary(settings)
    has_candidates = bool(summary["skin"] or summary["rigid"] or summary["trim"] or summary["review"])
    has_configured = bool(
        len(getattr(settings, "skin_conform_items", ()))
        or len(getattr(settings, "rigid_accessory_items", ()))
        or len(getattr(settings, "soft_tie_anchor_items", ()))
        or getattr(settings, "show_cloth_follower_options", False)
    )
    if not has_candidates and not has_configured:
        return
    if has_candidates:
        banner = parent.box()
        banner.enabled = not bool(getattr(settings, "is_running", False))
        banner.label(text=tr(context, "exp_follower_banner_title"), icon="INFO")
        banner.label(
            text=tr(context, "exp_follower_banner_summary").format(
                skin=summary["skin"], rigid=summary["rigid"], trim=summary["trim"]
            )
        )
        if summary["review"] > 0:
            banner.label(
                text=tr(context, "exp_follower_review_hint").format(review=summary["review"]),
                icon="ERROR",
            )
        op = banner.operator(
            "nedo.prefill_detected_followers",
            text=tr(context, "btn_exp_prefill_followers"),
            icon="IMPORT",
        )
        if op is not None:
            op.open_panel = True
    if has_configured:
        _draw_cloth_follower_options(parent, context, settings)


class NEDO_UL_skin_conform_list(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index=0):
        name = item.obj.name if getattr(item, "obj", None) is not None else tr(context, "unassigned")
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            layout.label(text=name, icon="MOD_CLOTH")
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=name, icon="MOD_CLOTH")


class NEDO_UL_rigid_accessory_list(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index=0):
        name = item.obj.name if getattr(item, "obj", None) is not None else tr(context, "unassigned")
        parent_lbl = _preset_display_label("rigid_accessory_parent", getattr(item, "parent", "CLOTH"), context)
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            row.label(text=name, icon="SNAP_VOLUME")
            row.label(text=parent_lbl)
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=name, icon="SNAP_VOLUME")


class NEDO_UL_soft_tie_anchor_list(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index=0):
        tie_name = item.tie_obj.name if getattr(item, "tie_obj", None) is not None else tr(context, "unassigned")
        anchor_name = item.anchor_obj.name if getattr(item, "anchor_obj", None) is not None else tr(context, "unassigned")
        vg = str(getattr(item, "vertex_group", "") or "").strip()
        label = f"{tie_name} -> {anchor_name}" + (f" [{vg}]" if vg else "")
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            layout.label(text=label, icon="PINNED")
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=label, icon="PINNED")


class NEDO_UL_cloth_list(bpy.types.UIList):
    def draw_item(
        self,
        context: bpy.types.Context,
        layout: bpy.types.UILayout,
        data,
        item,
        icon: int,
        active_data,
        active_propname: str,
        index: int = 0,
    ) -> None:
        name = item.obj.name if item.obj is not None else tr(context, "unassigned")
        preset_lbl = _preset_display_label("cloth_preset", item.preset, context)
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            row.label(text=name, icon="MOD_CLOTH")
            row.label(text=preset_lbl)
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=name, icon="MOD_CLOTH")


class NEDO_UL_soft_list(bpy.types.UIList):
    def draw_item(
        self,
        context: bpy.types.Context,
        layout: bpy.types.UILayout,
        data,
        item,
        icon: int,
        active_data,
        active_propname: str,
        index: int = 0,
    ) -> None:
        cage = item.cage_obj.name if item.cage_obj is not None else tr(context, "no_cage")
        kpa_val = float(getattr(item, "young_modulus_kpa", item.young_modulus / 1000.0))
        kpa_lbl = f"{kpa_val:.1f} kPa"
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            split = layout.split(factor=0.68, align=True)
            split.label(text=cage, icon="MOD_SOFT")
            right = split.row(align=True)
            right.alignment = "RIGHT"
            right.label(text=kpa_lbl)
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=f"{cage} ({kpa_lbl})", icon="MOD_SOFT")


class NEDO_UL_cross_stitch_list(bpy.types.UIList):
    def draw_item(
        self,
        context: bpy.types.Context,
        layout: bpy.types.UILayout,
        data,
        item,
        icon: int,
        active_data,
        active_propname: str,
        index: int = 0,
    ) -> None:
        cloths = context.scene.nedo_settings.cloth_items

        def _cloth_name(idx: int) -> str:
            if 0 <= idx < len(cloths) and cloths[idx].obj is not None:
                return cloths[idx].obj.name
            return tr(context, "unassigned")

        label = f"{_cloth_name(item.cloth_a_index)} <-> {_cloth_name(item.cloth_b_index)}"
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            row.label(text=label, icon="LINKED")
            vg_text = f"{item.vgroup_a or '?'} / {item.vgroup_b or '?'}"
            row.label(text=vg_text)
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=label, icon="LINKED")


class NEDO_PT_main(bpy.types.Panel):
    bl_label = "NeDO Character Physics"
    bl_idname = "NEDO_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "NeDO Physics"

    def draw_header(self, context: bpy.types.Context) -> None:
        self.layout.label(text="", icon="PHYSICS")

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        settings = context.scene.nedo_settings
        prefs = get_addon_preferences(context)

        # Top bar: [ 简易 | 专业 ] mode switcher + [ 中文 | English ] language toggle
        top_row = layout.row(align=True)
        mode_sub = top_row.row(align=True)
        mode_sub.prop(settings, "ui_mode", expand=True)
        lang_sub = top_row.row(align=True)
        lang_sub.scale_x = 0.85
        lang_sub.prop(settings, "ui_language", expand=True)

        if settings.ui_mode == "EXPRESS":
            _draw_express_panel(layout, context, settings, prefs)
            return

        # ------------------------------------------------------------------
        # Step 1: Character Body, Collider Range & Soft-Body Auto-Builder
        # ------------------------------------------------------------------
        box1 = layout.box()
        box1.label(text=tr(context, "sec_1_title"), icon="OUTLINER_OB_ARMATURE")
        body_row = box1.row(align=True)
        body_row.prop(settings, "body_object", text=tr(context, "body_object"))
        body_row.operator(
            "nedo.smart_detect_scene",
            text="",
            icon="VIEWZOOM",
        )

        if settings.proxy_collider is not None:
            p_verts = len(settings.proxy_collider.data.vertices) if settings.proxy_collider.data else 0
            p_scope = str(settings.proxy_collider.get("nedo_collider_scope", settings.proxy_collider_scope))
            p_scope_lbl = _preset_display_label("proxy_collider_scope", p_scope, context)
            box1.label(
                text=f"{tr(context, 'proxy_ready')}: {settings.proxy_collider.name} ({p_verts:,}v · {p_scope_lbl})",
                icon="CHECKMARK",
            )
        else:
            box1.label(text=tr(context, "proxy_missing"), icon="INFO")

        body_obj = getattr(settings, "body_object", None)
        in_body_edit = bool(body_obj is not None and body_obj.mode == "EDIT")

        col_auto = box1.column(align=True)
        col_auto.prop(settings, "auto_cage_region", text=tr(context, "auto_region"))
        if in_body_edit:
            _draw_body_selection_toolbar(box1, context, settings)
        elif settings.auto_cage_region == "FROM_SELECTION":
            _draw_manual_selection_guide(col_auto, context, settings, show_build_button=False)
        elif settings.auto_cage_region == "CUSTOM":
            _draw_custom_vgroup_selectors(col_auto, context, settings)
        if len(settings.soft_items) == 0:
            col_preset = box1.column(align=True)
            col_preset.prop(settings, "auto_cage_preset", text=tr(context, "soft_stiffness"))
            col_preset.prop(
                settings,
                "auto_cage_young_kpa",
                text=tr(context, "soft_kpa_slider"),
                slider=True,
            )
            col_preset.label(text=tr(context, "soft_kpa_hint"), icon="INFO")
            tissue_auto_row = col_preset.row(align=True)
            tissue_auto_row.enabled = not settings.is_running
            tissue_auto_row.prop(settings, "auto_cage_tissue_preset", text=tr(context, "tissue_preset"))

        if not in_body_edit:
            btn_auto = box1.row()
            btn_auto.scale_y = 1.2
            if settings.auto_cage_region == "FROM_SELECTION":
                btn_auto.operator(
                    "nedo.build_soft_from_selection",
                    text=tr(context, "btn_build_sel_soft"),
                    icon="MOD_SOFT",
                )
            else:
                btn_auto.operator(
                    "nedo.auto_build_soft_cages",
                    text=tr(context, "btn_auto_build"),
                    icon="MOD_SOFT",
                )

        if len(settings.soft_items) > 0 and not in_body_edit:
            _draw_refine_soft_buttons(box1, context, settings)

        _draw_helper_visibility_row(box1, context, settings)

        # Active soft-body regions list (compact, human-readable)
        if len(settings.soft_items) > 0 or settings.show_advanced_setup:
            box1.label(text=tr(context, "soft_list_label"))
            row_s = box1.row()
            row_s.template_list(
                "NEDO_UL_soft_list",
                "",
                settings,
                "soft_items",
                settings,
                "soft_active_index",
                rows=2,
            )
            col_s = row_s.column(align=True)
            col_s.operator("nedo.soft_add", icon="ADD", text="")
            col_s.operator("nedo.soft_remove", icon="REMOVE", text="")

            if 0 <= settings.soft_active_index < len(settings.soft_items):
                s_item = settings.soft_items[settings.soft_active_index]
                sub_s = box1.column(align=True)
                sub_s.prop(s_item, "preset", text=tr(context, "soft_preset"))
                sub_s.prop(
                    s_item,
                    "young_modulus_kpa",
                    text=tr(context, "soft_kpa_slider"),
                    slider=True,
                )
                sub_s.label(text=tr(context, "soft_kpa_hint"), icon="INFO")
                tissue_s_row = sub_s.row(align=True)
                tissue_s_row.enabled = not settings.is_running
                tissue_s_row.prop(s_item, "tissue_preset", text=tr(context, "tissue_preset"))
                _draw_advanced_tissue_controls(sub_s, context, settings, s_item)
                sub_s.prop(
                    settings,
                    "global_soft_damping",
                    text=tr(context, "soft_damping"),
                    slider=True,
                )
                if len(settings.soft_items) >= 2:
                    sub_s.prop(settings, "soft_mirror_sync", text=tr(context, "soft_mirror_sync"))
                sub_s.prop(
                    s_item,
                    "gravity_scale",
                    text=tr(context, "soft_gravity_scale"),
                    slider=True,
                )
                if settings.show_advanced_setup or settings.show_advanced_solver:
                    sub_s.prop(s_item, "pin_attachment_mode", text=tr(context, "soft_pin_attachment"))
                if settings.show_advanced_setup:
                    sub_s.separator(factor=0.3)
                    sub_s.prop(s_item, "young_modulus", text=tr(context, "soft_young"))
                    sub_s.prop(s_item, "density", text=tr(context, "soft_density"))
                    sub_s.separator(factor=0.4)
                    sub_s.prop(s_item, "cage_obj", text=tr(context, "soft_cage"))
                    if s_item.cage_obj is not None and s_item.cage_obj.type == "MESH":
                        sub_s.prop_search(
                            s_item,
                            "pin_vgroup",
                            s_item.cage_obj,
                            "vertex_groups",
                            text=tr(context, "soft_pin"),
                        )
                    else:
                        sub_s.prop(s_item, "pin_vgroup", text=tr(context, "soft_pin"))
                    sub_s.prop(s_item, "target_body_obj", text=tr(context, "soft_target_body"))
                    if s_item.target_body_obj is not None and s_item.target_body_obj.type == "MESH":
                        sub_s.prop_search(
                            s_item,
                            "target_vgroup",
                            s_item.target_body_obj,
                            "vertex_groups",
                            text=tr(context, "soft_target_vg"),
                        )
                    else:
                        sub_s.prop(s_item, "target_vgroup", text=tr(context, "soft_target_vg"))
        else:
            box1.label(text=tr(context, "no_soft_hint"))

        # Collapsible Advanced: Custom Collider Range (collapsed by default; auto-expands for COLLIDER edit)
        edit_purpose = str(getattr(settings, "body_edit_purpose", "NONE") or "NONE").upper()
        collider_expanded = bool(getattr(settings, "show_collider_scope_advanced", False)) or (
            edit_purpose == "COLLIDER"
        )
        collider_hdr_text = tr(context, "collider_adv_title")
        if str(getattr(settings, "proxy_collider_scope", "FULL_BODY") or "FULL_BODY") != "FULL_BODY":
            collider_hdr_text = f"{collider_hdr_text} ({tr(context, 'collider_adv_custom_tag')})"
        col_adv_row = box1.row()
        col_adv_row.prop(
            settings,
            "show_collider_scope_advanced",
            text=collider_hdr_text,
            icon="TRIA_DOWN" if collider_expanded else "TRIA_RIGHT",
            emboss=False,
        )
        if collider_expanded:
            col_scope_box = box1.box()
            col_scope_box.prop(settings, "proxy_collider_scope", text=tr(context, "collider_scope"))
            if settings.proxy_collider_scope in {"INCLUDE_VGROUP", "EXCLUDE_VGROUP"}:
                if settings.body_object is not None and settings.body_object.type == "MESH":
                    col_scope_box.prop_search(
                        settings,
                        "proxy_collider_vgroup",
                        settings.body_object,
                        "vertex_groups",
                        text=tr(context, "collider_vg"),
                    )
                else:
                    col_scope_box.prop(settings, "proxy_collider_vgroup", text=tr(context, "collider_vg"))
            elif settings.proxy_collider_scope == "HEIGHT_RANGE":
                z_row = col_scope_box.row(align=True)
                z_row.prop(settings, "proxy_z_min", text=tr(context, "collider_z_min"), slider=True)
                z_row.prop(settings, "proxy_z_max", text=tr(context, "collider_z_max"), slider=True)

            col_scope_box.prop(
                settings,
                "proxy_surface_offset_mm",
                text=tr(context, "collider_offset_mm"),
                slider=True,
            )

            if not (in_body_edit and edit_purpose == "COLLIDER"):
                paint_row = col_scope_box.row(align=True)
                paint_row.enabled = (body_obj is not None) and (not settings.is_running)
                op_paint = paint_row.operator(
                    "nedo.toggle_body_edit_mode",
                    text=tr(context, "btn_collider_paint"),
                    icon="BRUSH_DATA",
                )
                if op_paint is not None:
                    op_paint.clear_selection = True
                    op_paint.purpose = "COLLIDER"

            n_sel_verts = _count_selected_body_verts(body_obj)
            has_collider_sel = (body_obj is not None) and (n_sel_verts >= 4) and (not settings.is_running)

            row_inc = col_scope_box.row(align=True)
            row_inc.enabled = has_collider_sel
            op_inc = row_inc.operator(
                "nedo.set_collider_from_selection",
                text=tr(context, "btn_sel_include"),
                icon="SELECT_SET",
            )
            if op_inc is not None:
                op_inc.action = "INCLUDE"

            row_exc = col_scope_box.row(align=True)
            row_exc.enabled = has_collider_sel
            op_exc = row_exc.operator(
                "nedo.set_collider_from_selection",
                text=tr(context, "btn_sel_exclude"),
                icon="SELECT_SUBTRACT",
            )
            if op_exc is not None:
                op_exc.action = "EXCLUDE"

            row_rec = col_scope_box.row(align=True)
            row_rec.enabled = has_collider_sel
            op_rec = row_rec.operator(
                "nedo.set_collider_from_selection",
                text=tr(context, "btn_sel_recess"),
                icon="MOD_SHRINKWRAP",
            )
            if op_rec is not None:
                op_rec.action = "RECESS"

            col_scope_box.separator(factor=0.3)
            row_clr = col_scope_box.row(align=True)
            row_clr.enabled = (body_obj is not None) and (not settings.is_running)
            op_clr = row_clr.operator(
                "nedo.set_collider_from_selection",
                text=tr(context, "btn_sel_clear"),
                icon="LOOP_BACK",
            )
            if op_clr is not None:
                op_clr.action = "CLEAR"

        # Collapsible Advanced Proxy & Cage Details (closed by default!)
        adv1_row = box1.row()
        adv1_row.prop(
            settings,
            "show_advanced_setup",
            text=tr(context, "adv_setup"),
            icon="TRIA_DOWN" if settings.show_advanced_setup else "TRIA_RIGHT",
            emboss=False,
        )
        if settings.show_advanced_setup:
            adv1 = box1.box()
            adv1.prop(settings, "proxy_collider", text=tr(context, "proxy_collider"))
            adv1.prop(settings, "proxy_voxel_size", text=tr(context, "proxy_voxel"))
            adv1.prop(settings, "recess_mode", text=tr(context, "recess_mode"))
            if settings.body_object is not None and settings.body_object.type == "MESH":
                adv1.prop_search(
                    settings,
                    "recess_vgroup",
                    settings.body_object,
                    "vertex_groups",
                    text=tr(context, "recess_vg"),
                )
            else:
                adv1.prop(settings, "recess_vgroup", text=tr(context, "recess_vg"))
            adv1.prop(settings, "recess_depth", text=tr(context, "recess_depth"))
            adv1.operator(
                "nedo.generate_proxy",
                text=tr(context, "btn_gen_proxy"),
                icon="MOD_REMESH",
            )
            row_sync = adv1.row()
            row_sync.enabled = (
                settings.body_object is not None
                and settings.proxy_collider is not None
                and len(settings.soft_items) > 0
            )
            row_sync.operator(
                "nedo.sync_rigid_cores",
                text=tr(context, "btn_sync_rigid_cores"),
                icon="BONE_DATA",
            )
            adv1.separator(factor=0.4)
            adv1.prop(settings, "auto_cage_voxel_size", text=tr(context, "cage_voxel"))
            adv1.prop(settings, "auto_cage_rebuild_proxy", text=tr(context, "rebuild_proxy"))

        # ------------------------------------------------------------------
        # Step 2: Cloth Garments
        # ------------------------------------------------------------------
        box2 = layout.box()
        box2.label(text=tr(context, "sec_2_title"), icon="MOD_CLOTH")
        _draw_cloth_proxy_tools(box2, context, settings)
        _draw_cloth_follower_options(box2, context, settings)
        row_c = box2.row()
        row_c.template_list(
            "NEDO_UL_cloth_list",
            "",
            settings,
            "cloth_items",
            settings,
            "cloth_active_index",
            rows=2,
        )
        col_c = row_c.column(align=True)
        col_c.operator("nedo.cloth_add", icon="ADD", text="")
        col_c.operator("nedo.cloth_remove", icon="REMOVE", text="")

        if 0 <= settings.cloth_active_index < len(settings.cloth_items):
            c_item = settings.cloth_items[settings.cloth_active_index]
            sub_c = box2.column(align=True)
            sub_c.prop(c_item, "obj", text=tr(context, "cloth_obj"))
            sub_c.prop(c_item, "preset", text=tr(context, "cloth_preset"))
            if c_item.obj is not None and c_item.obj.type == "MESH":
                sub_c.prop_search(
                    c_item,
                    "pin_vgroup",
                    c_item.obj,
                    "vertex_groups",
                    text=tr(context, "cloth_pin"),
                )
            else:
                sub_c.prop(c_item, "pin_vgroup", text=tr(context, "cloth_pin"))
            sub_c.prop(c_item, "express_garment_type", text=tr(context, "exp_garment_type"))
            pin_row = sub_c.row(align=True)
            op_pin = pin_row.operator("nedo.auto_pin_cloth", text=tr(context, "btn_exp_autopin"), icon="PINNED")
            op_pin.expand_delta = 0
            op_more = pin_row.operator("nedo.auto_pin_cloth", text=tr(context, "btn_exp_pin_more"), icon="ADD")
            op_more.expand_delta = 1
            op_less = pin_row.operator("nedo.auto_pin_cloth", text=tr(context, "btn_exp_pin_less"), icon="REMOVE")
            op_less.expand_delta = -1
            sub_c.prop(c_item, "pin_release_frame", text=tr(context, "cloth_pin_release"))
            sub_c.prop(c_item, "pin_stiffness", text=tr(context, "cloth_pin_stiffness"))
            if c_item.pin_stiffness > 0.0:
                sub_c.prop(c_item, "pin_axes", text=tr(context, "cloth_pin_axes"))

            # Show raw physics numbers only when Custom fabric or Advanced Solver is expanded
            if c_item.preset == "CUSTOM" or settings.show_advanced_solver:
                sub_c.separator(factor=0.3)
                sub_c.prop(c_item, "density", text=tr(context, "cloth_density"))
                sub_c.prop(c_item, "stretch_scale", text=tr(context, "cloth_stretch"))
                sub_c.prop(c_item, "bending_ke", text=tr(context, "cloth_bend"))
            if settings.show_advanced_solver:
                sub_c.prop(c_item, "shrink_ratio", text=tr(context, "shrink_ratio"))
                if c_item.shrink_ratio < 1.0:
                    for key in ("shrink_start_frame", "shrink_end_frame"):
                        sub_c.prop(c_item, key, text=tr(context, key))
                for key in ("shrink_group", "seam_group_a", "seam_group_b"):
                    if key == "shrink_group" and c_item.shrink_ratio >= 1.0:
                        continue
                    if c_item.obj is not None:
                        sub_c.prop_search(c_item, key, c_item.obj, "vertex_groups", text=tr(context, key))
                    else:
                        sub_c.prop(c_item, key, text=tr(context, key))
                if c_item.seam_group_a or c_item.seam_group_b:
                    sub_c.prop(c_item, "seam_open_frame", text=tr(context, "seam_open_frame"))
                    sub_c.prop(settings, "stitch_stiffness", text=tr(context, "stitch_stiffness"))

        btn_clr = box2.row(align=True)
        btn_clr.enabled = len(settings.cloth_items) > 0
        btn_clr.operator(
            "nedo.clear_cloth_penetration",
            text=tr(context, "btn_clear_pen"),
            icon="MOD_SMOOTH",
        )
        btn_clr.operator(
            "nedo.repair_cloth_manifold",
            text=tr(context, "btn_repair_cloth"),
            icon="MOD_EDGESPLIT",
        )

        # ------------------------------------------------------------------
        # Step 3: Frame Range & Cloud Compute
        # ------------------------------------------------------------------
        box3 = layout.box()
        box3.label(text=tr(context, "sec_3_title"), icon="WORLD")
        row_fr = box3.row(align=True)
        row_fr.prop(settings, "frame_start", text=tr(context, "frame_start"))
        row_fr.prop(settings, "frame_end", text=tr(context, "frame_end"))
        row_fr.operator("nedo.sync_scene_frames", text="", icon="TIME")

        box3.prop(settings, "execution_mode", text=tr(context, "exec_mode"))
        amd_check = None
        if settings.execution_mode == "GPUDOCK_DIRECT":
            row_gd = box3.row(align=True)
            row_gd.operator(
                "nedo.check_gpudock",
                text=tr(context, "btn_check_gd"),
                icon="CHECKMARK",
            )
            row_gd.operator(
                "nedo.release_gpudock",
                text=tr(context, "btn_release_gd"),
                icon="CANCEL",
            )
            if settings.gpudock_status_text:
                box3.label(text=settings.gpudock_status_text, icon="INFO")
        elif settings.execution_mode == "LOCAL_SOLVE":
            local_dev = selected_local_device(prefs)
            row_loc = box3.row(align=True)
            is_amd_opencl = local_dev == AMD_OPENCL_DEVICE
            if is_amd_opencl:
                amd_check = opencl_status(prefs)
                row_loc.enabled = not settings.is_running and amd_check.state not in {"disabled", "checking"}
            row_loc.operator(
                "nedo.check_local_env",
                text=tr(context, "btn_check_amd") if is_amd_opencl else tr(context, "btn_check_local"),
                icon="CHECKMARK",
            )
            dev_lbl = _preset_display_label("local_device", local_dev, context)
            box3.label(
                text=f"{tr(context, 'local_device_lbl')}: {dev_lbl} [{local_dev}]",
                icon="PREFERENCES",
            )
            if amd_check is not None:
                icon = "CHECKMARK" if amd_check.ready else (
                    "ERROR" if amd_check.state in {"disabled", "unavailable"} else "INFO"
                )
                _draw_wrapped_label(box3, localize_runtime_text(context, amd_check.message), icon=icon, context=context)
                box3.label(text=tr(context, "amd_opencl_hint"), icon="INFO")
            elif settings.local_status_text:
                is_ready = bool(settings.local_env_ready) or settings.local_status_text.startswith("CUDA NeDO Ready")
                box3.label(
                    text=settings.local_status_text,
                    icon="CHECKMARK" if is_ready else "ERROR",
                )
            elif local_dev == "CPU":
                box3.label(text=tr(context, "local_cuda_req_hint"), icon="ERROR")
        else:
            box3.prop(settings, "sync_dir", text=tr(context, "sync_dir"))

        _draw_bake_presets(box3, context, settings)
        box3.prop(settings, "draft_mode", text=tr(context, "draft_mode"))
        _draw_live_preview_controls(box3, context, settings)

        # Collapsible Advanced Solver & Cache Details (closed by default!)
        adv2_row = box3.row()
        adv2_row.prop(
            settings,
            "show_advanced_solver",
            text=tr(context, "adv_solver"),
            icon="TRIA_DOWN" if settings.show_advanced_solver else "TRIA_RIGHT",
            emboss=False,
        )
        if settings.show_advanced_solver:
            adv2 = box3.box()
            if settings.execution_mode == "GPUDOCK_DIRECT":
                gpu_order = (
                    getattr(prefs, "gpudock_gpu_order", "L4,A100,T4")
                    if prefs is not None
                    else "L4,A100,T4"
                )
                adv2.label(text=f"{tr(context, 'gpu_order_lbl')}: {gpu_order}", icon="PREFERENCES")
            adv2.prop(settings, "substeps", text=tr(context, "substeps"))
            adv2.prop(settings, "pre_roll_seconds", text=tr(context, "preroll"))
            adv2.prop(settings, "iterations", text=tr(context, "iterations"))
            if hasattr(settings, "broadphase_pair_capacity"):
                _draw_long_dance_controls(adv2, context, settings)
            adv2.prop(settings, "normalization_mode", text=tr(context, "opt_mode"))
            for key in ("fixed_baseline", "cage_diagnostics", "pin_mode", "relative_damping",
                        "short_tet_contact_filter", "sparse_target_transfer", "ground_enabled"):
                adv2.prop(settings, key, text=tr(context, key))
            if settings.fixed_baseline:
                adv2.prop(settings, "fixed_baseline_path", text=tr(context, "fixed_baseline_path"))
            if settings.ground_enabled:
                for key in ("ground_z", "ground_friction"):
                    adv2.prop(settings, key, text=tr(context, key))
            adv2.prop(settings, "global_friction", text=tr(context, "friction"))
            adv2.prop(settings, "global_poisson", text=tr(context, "poisson"))
            bulk = adv2.column()
            bulk.enabled = not settings.is_running
            bulk.prop(settings, "closeup_volume_bulk_pa", text=tr(context, "closeup_volume_bulk_pa"))
            bulk.label(text=tr(context, "closeup_volume_bulk_hint"), icon="INFO")
            scope = bulk.row()
            scope.enabled = settings.closeup_volume_bulk_pa > 0
            scope.prop(settings, "closeup_volume_mode", text=tr(context, "closeup_volume_mode"))
            bulk.prop(settings, "body_contact_surface_samples", text=tr(context, "body_contact_surface_samples"))
            adv2.prop(settings, "global_damping_rate", text=tr(context, "global_damping"))
            adv2.prop(settings, "body_contact_radius", text=tr(context, "body_rad"))
            adv2.prop(settings, "cloth_contact_radius", text=tr(context, "cloth_rad"))
            adv2.prop(settings, "cloth_clearance_gap_mm", text=tr(context, "clear_gap"))
            adv2.prop(settings, "cache_dir", text=tr(context, "cache_dir"))

            # v0.6.0: cross-cloth stitches
            adv2.separator(factor=0.4)
            adv2.label(text=tr(context, "cross_stitch_label"), icon="LINKED")
            if len(settings.cloth_items) < 2:
                adv2.label(text=tr(context, "cross_stitch_hint"), icon="INFO")
            row_x = adv2.row()
            row_x.template_list(
                "NEDO_UL_cross_stitch_list",
                "",
                settings,
                "cross_stitch_items",
                settings,
                "cross_stitch_active_index",
                rows=2,
            )
            col_x = row_x.column(align=True)
            col_x.operator("nedo.cross_stitch_add", icon="ADD", text="")
            col_x.operator("nedo.cross_stitch_remove", icon="REMOVE", text="")
            if 0 <= settings.cross_stitch_active_index < len(settings.cross_stitch_items):
                x_item = settings.cross_stitch_items[settings.cross_stitch_active_index]
                sub_x = adv2.column(align=True)
                sub_x.prop(x_item, "cloth_a_index", text=tr(context, "cross_stitch_cloth_a"))
                sub_x.prop(x_item, "cloth_b_index", text=tr(context, "cross_stitch_cloth_b"))
                for idx_attr, vg_attr, vg_key in (
                    ("cloth_a_index", "vgroup_a", "cross_stitch_vg_a"),
                    ("cloth_b_index", "vgroup_b", "cross_stitch_vg_b"),
                ):
                    cloth_idx = int(getattr(x_item, idx_attr))
                    cloth_obj = (
                        settings.cloth_items[cloth_idx].obj
                        if 0 <= cloth_idx < len(settings.cloth_items)
                        else None
                    )
                    if cloth_obj is not None and cloth_obj.type == "MESH":
                        sub_x.prop_search(
                            x_item,
                            vg_attr,
                            cloth_obj,
                            "vertex_groups",
                            text=tr(context, vg_key),
                        )
                    else:
                        sub_x.prop(x_item, vg_attr, text=tr(context, vg_key))
                sub_x.prop(x_item, "break_frame", text=tr(context, "cross_stitch_break"))
                sub_x.prop(x_item, "stiffness", text=tr(context, "cross_stitch_stiffness"))

            # v0.6.0: staged post-release friction
            adv2.separator(factor=0.4)
            adv2.prop(settings, "use_post_release_friction", text=tr(context, "use_post_release_friction"))
            if settings.use_post_release_friction:
                adv2.prop(settings, "post_release_friction", text=tr(context, "post_release_friction"))
                adv2.prop(settings, "post_release_frame", text=tr(context, "post_release_frame"))

            # v0.6.0: Colab resilience (only meaningful for GPUDock direct runs)
            if settings.execution_mode == "GPUDOCK_DIRECT":
                adv2.separator(factor=0.4)
                adv2.label(text=tr(context, "colab_resilience_label"), icon="WORLD")
                adv2.prop(settings, "max_reconnects", text=tr(context, "max_reconnects"))
                adv2.prop(settings, "keep_remote_runtime", text=tr(context, "keep_remote_runtime"))
                pro_reuse_row = adv2.row(align=True)
                pro_reuse_row.prop(settings, "reuse_remote_runtime", text=tr(context, "reuse_remote_runtime"))
                pro_clr = pro_reuse_row.row(align=True)
                pro_clr.enabled = bool(str(getattr(settings, "reuse_remote_runtime", "") or "").strip()) and not settings.is_running
                pro_clr.operator("nedo.clear_reuse_runtime", text="", icon="X")
        # ------------------------------------------------------------------
        # Step 4: Solve & Playback
        # ------------------------------------------------------------------
        box4 = layout.box()
        box4.label(text=tr(context, "sec_4_title"), icon="PLAY")

        row_go = box4.row(align=True)
        row_go.scale_y = 1.35
        sub_solve = row_go.row(align=True)
        sub_solve.enabled = not settings.is_running
        if settings.execution_mode == "GPUDOCK_DIRECT":
            solve_text = tr(context, "btn_solve_colab")
            solve_icon = "EXPORT"
        elif settings.execution_mode == "LOCAL_SOLVE":
            if amd_check is not None:
                sub_solve.enabled = not settings.is_running and amd_check.ready
            solve_text = tr(context, "btn_solve_amd") if amd_check is not None else tr(context, "btn_solve_local")
            solve_icon = "PLAY"
        else:
            solve_text = tr(context, "btn_solve_sync")
            solve_icon = "EXPORT"
        sub_solve.operator("nedo.submit_solve", text=solve_text, icon=solve_icon)
        if settings.is_running:
            row_go.operator("nedo.cancel_job", text=tr(context, "btn_cancel"), icon="CANCEL")

        box4.prop(settings, "deep_preflight", text=tr(context, "deep_preflight"))
        row_util = box4.row(align=True)
        row_util.operator("nedo.preflight_check", text=tr(context, "btn_preflight"), icon="CHECKMARK")
        rebind = bool(scene_claim(context.scene, settings.active_job_id) and use_verified_rebind(settings.execution_mode, selected_local_device(prefs)))
        if amd_check is None or rebind:
            row_util.operator("nedo.import_result", text=tr(context, "btn_rebind_amd" if rebind else "btn_import"), icon="IMPORT")
        else:
            box4.label(text=tr(context, "amd_opencl_autobind"), icon="INFO")
        if not rebind and scene_claim(context.scene, settings.active_job_id):
            row_util.operator("nedo.import_result", text=tr(context, "btn_rebind_amd"), icon="IMPORT").verified_amd_rebind = True
        clr = row_util.row(align=True)
        clr.enabled = not settings.is_running
        clr.operator("nedo.clear_caches", text=tr(context, "btn_clear_cache"), icon="TRASH")

        row_exp = box4.row(align=True)
        row_exp.operator("nedo.export_alembic", text=tr(context, "btn_export_abc"), icon="EXPORT")
        row_exp.operator("nedo.export_usd", text=tr(context, "btn_export_usd"), icon="EXPORT")
        box4.operator("nedo.export_preview_mp4", text=tr(context, "btn_exp_mp4"), icon="RENDER_ANIMATION")

        if len(settings.soft_items) > 0:
            box4.prop(
                settings,
                "soft_cache_influence",
                text=tr(context, "soft_amplitude"),
                slider=True,
            )

        if settings.last_preflight_summary:
            pf_icon = "INFO" if settings.last_preflight_ok else "ERROR"
            pf_text = localize_runtime_text(context, settings.last_preflight_summary)
            box4.label(
                text=f"{tr(context, 'preflight_lbl')}: {pf_text}",
                icon=pf_icon,
            )
        _draw_preflight_issues(box4, context, settings)
        if settings.active_job_id:
            box4.label(text=f"{tr(context, 'job_lbl')}: {settings.active_job_id[:16]}")
        status_disp = localize_runtime_text(context, settings.status_text)
        _draw_wrapped_label(box4, f"{tr(context, 'status_lbl')}: {status_disp}", context=context)
        _draw_pinch_receipt(box4, context, settings)
        if settings.is_running or settings.progress > 0.0:
            box4.prop(settings, "progress", text=tr(context, "progress_lbl"), slider=True)


_CLASSES = (
    NEDO_UL_cloth_list,
    NEDO_UL_soft_list,
    NEDO_UL_cross_stitch_list,
    NEDO_UL_skin_conform_list,
    NEDO_UL_rigid_accessory_list,
    NEDO_UL_soft_tie_anchor_list,
    NEDO_PT_main,
)


def register() -> None:
    for cls in _CLASSES:
        if not getattr(cls, "is_registered", False):
            bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(_CLASSES):
        if getattr(cls, "is_registered", False) or hasattr(cls, "bl_rna"):
            try:
                bpy.utils.unregister_class(cls)
            except RuntimeError:
                pass
