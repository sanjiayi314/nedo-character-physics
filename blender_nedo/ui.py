# SPDX-License-Identifier: Apache-2.0
"""Human-friendly 4-step bilingual (ZH/EN) View3D N-Panel UI for NeDO Character Physics."""

from __future__ import annotations

import bpy

from .amd_opencl_client import DEVICE as AMD_OPENCL_DEVICE, opencl_status, selected_local_device
from .i18n import get_enum_items, localize_runtime_text, tr
from .properties import get_addon_preferences


def _preset_display_label(enum_key: str, value: str, context: bpy.types.Context) -> str:
    for ident, label, _desc in get_enum_items(enum_key, context):
        if ident == value:
            return label
    return value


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

        # Top language toggle bar: [ 中文 | English ]
        lang_row = layout.row(align=True)
        lang_row.label(text=tr(context, "panel_title"))
        lang_sub = lang_row.row(align=True)
        lang_sub.scale_x = 0.85
        lang_sub.prop(settings, "ui_language", expand=True)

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

        # Collider Range (Auto & 1-Click Manual Selection)
        col_scope_box = box1.box()
        col_scope_box.label(text=tr(context, "collider_scope_box"), icon="MESH_ICOSPHERE")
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

        sel_row1 = col_scope_box.row(align=True)
        in_body_edit = bool(settings.body_object is not None and settings.body_object.mode == "EDIT")
        sel_row1.operator(
            "nedo.toggle_body_edit_mode",
            text=tr(context, "btn_exit_edit" if in_body_edit else "btn_edit_body"),
            icon="CHECKMARK" if in_body_edit else "EDITMODE_HLT",
        )
        op_inc = sel_row1.operator(
            "nedo.set_collider_from_selection",
            text=tr(context, "btn_sel_include"),
            icon="SELECT_SET",
        )
        op_inc.action = "INCLUDE"
        op_exc = sel_row1.operator(
            "nedo.set_collider_from_selection",
            text=tr(context, "btn_sel_exclude"),
            icon="SELECT_SUBTRACT",
        )
        op_exc.action = "EXCLUDE"

        sel_row2 = col_scope_box.row(align=True)
        op_rec = sel_row2.operator(
            "nedo.set_collider_from_selection",
            text=tr(context, "btn_sel_recess"),
            icon="MOD_SHRINKWRAP",
        )
        op_rec.action = "RECESS"
        op_clr = sel_row2.operator(
            "nedo.set_collider_from_selection",
            text=tr(context, "btn_sel_clear"),
            icon="LOOP_BACK",
        )
        op_clr.action = "CLEAR"

        col_auto = box1.column(align=True)
        col_auto.prop(settings, "auto_cage_region", text=tr(context, "auto_region"))
        if settings.auto_cage_region == "FROM_SELECTION":
            col_auto.prop(settings, "selection_region_name", text=tr(context, "sel_region_name"))
            col_auto.prop(settings, "selection_split_lr", text=tr(context, "sel_split_lr"))
        elif settings.auto_cage_region == "CUSTOM":
            if settings.body_object is not None and settings.body_object.type == "MESH":
                col_auto.prop_search(
                    settings,
                    "auto_cage_vgroup_l",
                    settings.body_object,
                    "vertex_groups",
                    text=tr(context, "vg_l"),
                )
                col_auto.prop_search(
                    settings,
                    "auto_cage_vgroup_r",
                    settings.body_object,
                    "vertex_groups",
                    text=tr(context, "vg_r"),
                )
            else:
                col_auto.prop(settings, "auto_cage_vgroup_l", text=tr(context, "vg_l"))
                col_auto.prop(settings, "auto_cage_vgroup_r", text=tr(context, "vg_r"))
        if len(settings.soft_items) == 0:
            col_auto.prop(settings, "auto_cage_preset", text=tr(context, "soft_stiffness"))
            col_auto.prop(
                settings,
                "auto_cage_young_kpa",
                text=tr(context, "soft_kpa_slider"),
                slider=True,
            )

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

        row_vis = box1.row()
        row_vis.enabled = (settings.proxy_collider is not None) or (len(settings.soft_items) > 0)
        row_vis.operator(
            "nedo.toggle_helpers",
            text=tr(context, "btn_toggle_helpers"),
            icon="HIDE_OFF",
        )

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
                box3.label(text=amd_check.message, icon=icon)
                box3.label(text=tr(context, "amd_opencl_hint"), icon="INFO")
            elif settings.local_status_text:
                is_ready = settings.local_status_text.startswith("CUDA NeDO Ready")
                box3.label(
                    text=settings.local_status_text,
                    icon="CHECKMARK" if is_ready else "ERROR",
                )
            elif local_dev == "CPU":
                box3.label(text=tr(context, "local_cuda_req_hint"), icon="ERROR")
        else:
            box3.prop(settings, "sync_dir", text=tr(context, "sync_dir"))

        box3.prop(settings, "draft_mode", text=tr(context, "draft_mode"))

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
                adv2.prop(settings, "reuse_remote_runtime", text=tr(context, "reuse_remote_runtime"))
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
        if amd_check is None:
            row_util.operator("nedo.import_result", text=tr(context, "btn_import"), icon="IMPORT")
        else:
            box4.label(text=tr(context, "amd_opencl_autobind"), icon="INFO")
        row_util.operator("nedo.clear_caches", text=tr(context, "btn_clear_cache"), icon="TRASH")

        row_exp = box4.row(align=True)
        row_exp.operator("nedo.export_alembic", text=tr(context, "btn_export_abc"), icon="EXPORT")
        row_exp.operator("nedo.export_usd", text=tr(context, "btn_export_usd"), icon="EXPORT")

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
        if settings.active_job_id:
            box4.label(text=f"{tr(context, 'job_lbl')}: {settings.active_job_id[:16]}")
        status_disp = localize_runtime_text(context, settings.status_text)
        box4.label(text=f"{tr(context, 'status_lbl')}: {status_disp}")
        if settings.is_running or settings.progress > 0.0:
            box4.prop(settings, "progress", text=tr(context, "progress_lbl"), slider=True)


_CLASSES = (
    NEDO_UL_cloth_list,
    NEDO_UL_soft_list,
    NEDO_UL_cross_stitch_list,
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
