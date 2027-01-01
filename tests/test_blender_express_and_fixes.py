# SPDX-License-Identifier: Apache-2.0
"""Blender 4.2+ / 5.4 headless verification for v0.6.1+ code fixes & Express Mode.

Run with:
    blender -b --factory-startup --python tests/test_blender_express_and_fixes.py
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
import tempfile

try:
    import bmesh
    import bpy
    from mathutils import Vector
except ImportError:
    import pytest

    pytest.importorskip("bpy")
    raise
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_addon():
    if "blender_nedo" in sys.modules:
        mod = sys.modules["blender_nedo"]
    else:
        mod = importlib.import_module("blender_nedo")
    if not hasattr(bpy.types.Scene, "nedo_settings"):
        mod.register()
    return mod


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 30
    scene.frame_set(1)


def _create_rigged_body(name: str = "Hero_Body", height: float = 1.65) -> tuple[bpy.types.Object, bpy.types.Object]:
    # Armature with Pelvis + Spine + Chest + Shoulder bones
    arm_data = bpy.data.armatures.new(f"{name}_RigData")
    arm_obj = bpy.data.objects.new(f"{name}_Rig", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    b_hips = arm_data.edit_bones.new("Hips")
    b_hips.head = (0.0, 0.0, height * 0.50)
    b_hips.tail = (0.0, 0.0, height * 0.62)
    b_chest = arm_data.edit_bones.new("UpperChest")
    b_chest.head = (0.0, 0.0, height * 0.62)
    b_chest.tail = (0.0, 0.0, height * 0.86)
    b_chest.parent = b_hips
    b_sh_l = arm_data.edit_bones.new("Shoulder_L")
    b_sh_l.head = (0.14, 0.0, height * 0.84)
    b_sh_l.tail = (0.24, 0.0, height * 0.84)
    b_sh_l.parent = b_chest
    bpy.ops.object.mode_set(mode="OBJECT")

    # Clean uniform-quad humanoid torso [0..height] (smooth UV-sphere ellipsoid + L/R bust domes)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=36, radius=1.0)
    for v in bm.verts:
        v.co.x *= 0.18
        v.co.y *= 0.12
        v.co.z = (v.co.z * 0.5 + 0.5) * height
    for v in bm.verts:
        if v.co.y < -0.075:
            for cx in (0.078, -0.078):
                d = float(np.hypot(v.co.x - cx, v.co.z - 1.24))
                if d < 0.072:
                    dome = float(np.cos(0.5 * np.pi * (d / 0.072))) ** 1.3
                    v.co.y -= 0.068 * dome
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    body = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(body)
    body.parent = arm_obj
    mod = body.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj

    vg_hips = body.vertex_groups.new(name="Hips")
    vg_chest = body.vertex_groups.new(name="UpperChest")
    for v in body.data.vertices:
        if v.co.z < height * 0.62:
            vg_hips.add([v.index], 1.0, "REPLACE")
        else:
            vg_chest.add([v.index], 1.0, "REPLACE")

    bpy.context.view_layer.update()
    return arm_obj, body


def _create_open_garment(
    name: str,
    *,
    z_min: float = 0.85,
    z_max: float = 1.42,
    radius: float = 0.175,
    offset_x: float = 0.0,
) -> bpy.types.Object:
    """Open cylinder shell (2 boundary loops: top & bottom) suitable for cloth."""
    bm = bmesh.new()
    rings = 10
    segs = 24
    ring_verts: list[list[bmesh.types.BMVert]] = []
    for r in range(rings + 1):
        z = z_min + (z_max - z_min) * (r / float(rings))
        row = []
        for s in range(segs):
            ang = 2.0 * np.pi * s / float(segs)
            row.append(bm.verts.new((offset_x + radius * np.cos(ang), radius * 0.78 * np.sin(ang), z)))
        ring_verts.append(row)
    for r in range(rings):
        for s in range(segs):
            s2 = (s + 1) % segs
            bm.faces.new((ring_verts[r][s], ring_verts[r][s2], ring_verts[r + 1][s2], ring_verts[r + 1][s]))
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def _add_non_manifold_fin(obj: bpy.types.Object) -> None:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.edges.ensure_lookup_table()
    interior = next(e for e in bm.edges if len(e.link_faces) == 2)
    v0, v1 = interior.verts[0], interior.verts[1]
    mid = (v0.co + v1.co) * 0.5 + Vector((0.02, 0.0, 0.0))
    v_tip = bm.verts.new(mid)
    bm.faces.new((v0, v1, v_tip))
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def main() -> None:
    _clear_scene()
    mod = _ensure_addon()
    api = importlib.import_module("blender_nedo.api")
    exporter = importlib.import_module("blender_nedo.exporter")
    express = importlib.import_module("blender_nedo.express_tools")

    ctx = bpy.context
    settings = ctx.scene.nedo_settings

    # 1. Verify Local GPU default & Express UI default
    assert settings.execution_mode == "LOCAL_SOLVE", f"Expected LOCAL_SOLVE, got {settings.execution_mode}"
    assert settings.ui_mode == "EXPRESS", f"Expected EXPRESS, got {settings.ui_mode}"
    print("[PASS] 1. Default execution_mode=LOCAL_SOLVE and ui_mode=EXPRESS")

    # 2. Verify improved inspect_scene (token boundary, CJK, BVH proximity, ignore props/hair)
    arm_obj, body_obj = _create_rigged_body("Hero_Body", height=1.65)
    cjk_cloth = _create_open_garment("丝绸肚兜", z_min=0.95, z_max=1.38, radius=0.205)
    unnamed_proximal = _create_open_garment("Mesh_001", z_min=0.55, z_max=0.95, radius=0.205)
    far_laptop = _create_open_garment("My_Laptop_Prop", z_min=0.70, z_max=1.00, radius=0.15, offset_x=2.5)
    hair_obj = _create_open_garment("Character_Hair", z_min=1.40, z_max=1.72, radius=0.16)
    tears_obj = _create_open_garment("Tears  xiaoyu", z_min=1.42, z_max=1.55, radius=0.17)
    blush_obj = _create_open_garment("Face_Blush_FX", z_min=1.42, z_max=1.52, radius=0.17)
    cjk_tears_obj = _create_open_garment("角色眼泪", z_min=1.42, z_max=1.55, radius=0.17)

    info = api.inspect_scene(ctx)
    body_names = [b["name"] for b in info["candidate_bodies"]]
    cloth_names = [c["name"] for c in info["candidate_clothes"]]
    assert body_names[0] == body_obj.name, f"Expected Hero_Body first, got {body_names}"
    assert cjk_cloth.name in cloth_names, f"CJK cloth missed: {cloth_names}"
    assert unnamed_proximal.name in cloth_names, f"BVH-proximal unnamed cloth missed: {cloth_names}"
    assert far_laptop.name not in cloth_names, f"Laptop false-positive as cloth: {cloth_names}"
    assert hair_obj.name not in cloth_names, f"Hair false-positive as cloth: {cloth_names}"
    assert tears_obj.name not in cloth_names, f"Tears FX false-positive as cloth: {cloth_names}"
    assert blush_obj.name not in cloth_names, f"Blush FX false-positive as cloth: {cloth_names}"
    assert cjk_tears_obj.name not in cloth_names, f"CJK tears FX false-positive as cloth: {cloth_names}"
    print(f"[PASS] 2. inspect_scene classification: bodies={body_names}, clothes={cloth_names}")

    # 3. Verify deduplication in add_cloth & smart_detect_scene, plus setup_character atomicity
    r1 = api.add_cloth(cjk_cloth.name, context=ctx)
    r2 = api.add_cloth(cjk_cloth.name, context=ctx)
    assert len(settings.cloth_items) == 1, f"Expected 1 cloth after duplicate add, got {len(settings.cloth_items)}"
    assert r1["already_registered"] is False and r2["already_registered"] is True

    bpy.ops.nedo.smart_detect_scene(assign_clothes=True)
    bpy.ops.nedo.smart_detect_scene(assign_clothes=True)
    cloth_slot_names = [it.obj.name for it in settings.cloth_items]
    assert len(cloth_slot_names) == len(set(cloth_slot_names)), f"Duplicate cloth slots: {cloth_slot_names}"

    # Atomic setup_character guard: bad cloth name must NOT wipe existing cloth_items
    prev_count = len(settings.cloth_items)
    try:
        api.setup_character(
            body_name=body_obj.name,
            cloth_names=[cjk_cloth.name, "NON_EXISTENT_CLOTH_XYZ"],
            soft_mode="NONE",
            context=ctx,
        )
        raise AssertionError("Expected ValueError on nonexistent cloth")
    except ValueError:
        pass
    assert len(settings.cloth_items) == prev_count, (
        f"setup_character was NOT atomic! cloth_items changed from {prev_count} to {len(settings.cloth_items)}"
    )
    print("[PASS] 3. add_cloth / smart_detect deduplication & setup_character atomicity")

    # 4. Auto-Pin (TOP_STRAPS, STRAPLESS, SKIRT_WAIST, FREE_SCARF) + unrigged binding + preview
    settings.body_object = body_obj
    for gtype in ("TOP_STRAPS", "STRAPLESS", "SKIRT_WAIST"):
        res = express.auto_pin_garment(ctx, body_obj, cjk_cloth, garment_type=gtype, expand_rings=1, highlight=True)
        assert res["ok"] is True
        assert 4 <= int(res["pinned_verts"]) <= int(res["total_verts"] * 0.60), f"Bad pin count for {gtype}: {res}"
        assert "NeDO_AutoPin" in cjk_cloth.vertex_groups
        assert any(k.startswith("NeDO_PinPreview") for k in cjk_cloth.data.color_attributes.keys())
    # Unrigged cloth should now be bound to Hero_Body_Rig with deform weights!
    assert any(m.type == "ARMATURE" and m.object == arm_obj for m in cjk_cloth.modifiers), "Auto-bind Armature failed"
    assert any(vg.name in ("Hips", "UpperChest") for vg in cjk_cloth.vertex_groups), "Weight transfer failed"

    # Test operator +More / -Less & clear preview & FREE_SCARF operator
    settings.cloth_active_index = 0
    settings.cloth_items[0].express_garment_type = "STRAPLESS"
    settings.cloth_items[0].express_pin_expand = 0
    assert bpy.ops.nedo.auto_pin_cloth(expand_delta=1) == {"FINISHED"}
    assert settings.cloth_items[0].express_pin_expand == 1
    assert bpy.ops.nedo.clear_pin_preview() == {"FINISHED"}
    assert not any(k.startswith("NeDO_PinPreview") for k in cjk_cloth.data.color_attributes.keys())

    settings.cloth_items[0].express_garment_type = "FREE_SCARF"
    assert bpy.ops.nedo.auto_pin_cloth(expand_delta=0) == {"FINISHED"}
    assert settings.cloth_items[0].pin_vgroup == ""

    # Verify non-bone vertex group 'Pin' on cloth is NOT overwritten by sparse weight transfer
    pin_vg = unnamed_proximal.vertex_groups.new(name="Pin")
    pin_vg.add([0, 1, 2], 0.75, "REPLACE")
    body_pin_vg = body_obj.vertex_groups.new(name="Pin")
    body_pin_vg.add([0], 1.0, "REPLACE")
    express.ensure_cloth_armature_binding(ctx, body_obj, unnamed_proximal)
    assert abs(pin_vg.weight(0) - 0.75) < 1e-4, "Existing cloth Pin group weight was overwritten!"
    # P1-03 & M2: Verify auto-bound static cloth follows BOUNCE/TWIST (<0.5mm evaluated mesh),
    # AND mid-animation (frame 8, +75mm jump) binding keeps BOTH rest frame 1 and moving frame 8 exact (<0.5mm)!
    mid_bind_cloth = _create_open_garment("MidAnim_Static_Cloth", z_min=0.95, z_max=1.35, radius=0.205)
    mid_rest_v0 = express._eval_world_mesh_tris(ctx, mid_bind_cloth)[0][0].copy()
    for mot_preset in ("BOUNCE", "TWIST"):
        express.apply_test_motion(ctx, body_obj, preset=mot_preset, frame_start=1, frame_end=30)
        ctx.scene.frame_set(1)
        ctx.view_layer.update()
        rig_m1 = arm_obj.matrix_world.copy()
        cloth_p1 = express._eval_world_mesh_tris(ctx, cjk_cloth)[0][0].copy()
        ctx.scene.frame_set(8)
        ctx.view_layer.update()
        if mot_preset == "BOUNCE":
            # Bind a fresh unparented static cloth while currently parked on moving frame 8!
            assert express.ensure_cloth_armature_binding(ctx, body_obj, mid_bind_cloth) is True
            assert int(ctx.scene.frame_current) == 8, "ensure_cloth_armature_binding did not restore current frame!"
        delta_rig = arm_obj.matrix_world @ rig_m1.inverted()
        expected_p8 = np.array(delta_rig @ Vector(cloth_p1.tolist()), dtype=np.float64)
        actual_p8 = express._eval_world_mesh_tris(ctx, cjk_cloth)[0][0]
        err_mm = float(np.linalg.norm(actual_p8 - expected_p8) * 1000.0)
        assert err_mm < 0.5, f"Auto-bound static cloth failed to follow {mot_preset} (err={err_mm:.2f} mm)!"
        if mot_preset == "BOUNCE":
            exp_mid_f8 = np.array(delta_rig @ Vector(mid_rest_v0.tolist()), dtype=np.float64)
            act_mid_f8 = express._eval_world_mesh_tris(ctx, mid_bind_cloth)[0][0]
            assert float(np.linalg.norm(act_mid_f8 - exp_mid_f8) * 1000.0) < 0.5, "Mid-anim bound cloth offset at frame 8!"
            ctx.scene.frame_set(1)
            ctx.view_layer.update()
            act_mid_f1 = express._eval_world_mesh_tris(ctx, mid_bind_cloth)[0][0]
            assert float(np.linalg.norm(act_mid_f1 - mid_rest_v0) * 1000.0) < 0.5, "Mid-anim bound cloth offset at frame 1!"
        express.clear_test_motion(ctx, body_obj)
    bpy.data.objects.remove(mid_bind_cloth, do_unlink=True)

    print("[PASS] 4. Auto-Pin (all 4 types + FREE_SCARF op), unrigged sparse binding + motion follow (<0.5mm), Pin preservation, preview")

    # 5. Universal Test Motions (BOUNCE / TWIST / JOG) + QUATERNION + Action save/reopen persistence
    # Create a user Action named "NeDO_TestMotion" and verify it is NEVER deleted!
    user_colliding_act = bpy.data.actions.new("NeDO_TestMotion")
    user_colliding_act.use_fake_user = True
    # Assign a real original Action + QUATERNION rotation mode on arm_obj
    arm_obj.rotation_mode = "QUATERNION"
    orig_quat = tuple(arm_obj.rotation_quaternion)
    orig_loc = tuple(arm_obj.location)
    arm_obj.animation_data_create()
    orig_user_act = bpy.data.actions.new("Hero_Walk_Original")
    arm_obj.animation_data.action = orig_user_act
    arm_obj.keyframe_insert("location", frame=1)
    orig_scene_f0, orig_scene_f1 = int(ctx.scene.frame_start), int(ctx.scene.frame_end)

    # P1-02: NLA Tweak Mode refusal must leave zero backup, pointers, fake-user changes, or stray actions!
    nla_track = arm_obj.animation_data.nla_tracks.new()
    nla_strip = nla_track.strips.new("WalkStrip", 1, orig_user_act)
    arm_obj.animation_data.action = None
    arm_obj.animation_data.use_tweak_mode = True
    n_actions_before = len(bpy.data.actions)
    orig_fu_before = bool(orig_user_act.use_fake_user)
    try:
        express.apply_test_motion(ctx, body_obj, preset="BOUNCE", frame_start=1, frame_end=30)
        raise AssertionError("Expected RuntimeError when applying test motion in NLA Tweak Mode!")
    except RuntimeError as exc:
        assert "NLA Tweak Mode" in str(exc) or "unlock" in str(exc)
    assert express.TEST_MOTION_BACKUP_KEY not in arm_obj, "Backup leaked on failed NLA Tweak Mode apply!"
    assert settings.test_motion_target_obj is None and settings.test_motion_owned_action is None
    assert len(bpy.data.actions) == n_actions_before, "Stray Action leaked on failed NLA Tweak Mode apply!"
    assert bool(orig_user_act.use_fake_user) == orig_fu_before
    arm_obj.animation_data.use_tweak_mode = False
    arm_obj.animation_data.nla_tracks.remove(nla_track)
    arm_obj.animation_data.action = orig_user_act

    for preset in ("BOUNCE", "TWIST", "JOG"):
        m_res = express.apply_test_motion(ctx, body_obj, preset=preset, frame_start=1, frame_end=30)
        assert m_res["ok"] is True and m_res["target"] == arm_obj.name
        max_moved = 0.0
        for probe_f in (4, 6, 8, 10, 12):
            ctx.scene.frame_set(probe_f)
            ctx.view_layer.update()
            moved = (Vector(arm_obj.location) - Vector(orig_loc)).length + (
                arm_obj.rotation_euler.to_quaternion().rotation_difference(arm_obj.matrix_basis.to_quaternion()).angle
                + abs(arm_obj.rotation_euler.z)
                + abs(arm_obj.rotation_euler.y)
            )
            max_moved = max(max_moved, moved)
        assert max_moved > 1e-3, f"Test motion {preset} did not move armature!"

    # Save & reopen .blend while test motion is active -> original user Action must survive!
    with tempfile.TemporaryDirectory(prefix="nedo_action_persist_") as act_tmp:
        blend_fp = Path(act_tmp) / "test_motion_persist.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_fp))
        bpy.ops.wm.open_mainfile(filepath=str(blend_fp))

    ctx = bpy.context
    settings = ctx.scene.nedo_settings
    arm_obj = bpy.data.objects["Hero_Body_Rig"]
    body_obj = bpy.data.objects["Hero_Body"]
    cjk_cloth = bpy.data.objects["丝绸肚兜"]
    unnamed_proximal = bpy.data.objects["Mesh_001"]
    assert "NeDO_TestMotion" in bpy.data.actions, "User's colliding NeDO_TestMotion action was deleted!"
    assert bpy.ops.nedo.clear_test_motion() == {"FINISHED"}
    assert arm_obj.rotation_mode == "QUATERNION", f"Expected QUATERNION restored, got {arm_obj.rotation_mode}"
    assert arm_obj.animation_data.action is not None and arm_obj.animation_data.action.name == "Hero_Walk_Original", (
        "Original user Action lost after save/reopen + clear_test_motion!"
    )
    assert int(ctx.scene.frame_start) == orig_scene_f0 and int(ctx.scene.frame_end) == orig_scene_f1
    # Calling clear_test_motion again when no motion is active must return FINISHED cleanly
    assert bpy.ops.nedo.clear_test_motion() == {"FINISHED"}
    print("[PASS] 5. Test Motions (BOUNCE/TWIST/JOG), QUATERNION, user Action save/reopen persistence & idempotent clear")

    # 6. Structured Preflight & 1-Click Auto-Fixes
    # Inject multiple realistic beginner issues:
    # (a) 10x scale mistake (scale rig; auto-bound clothes are now parented to rig!)
    arm_obj.scale = (10.0, 10.0, 10.0)
    # (b) SUBSURF before ARMATURE
    sub_mod = body_obj.modifiers.new(name="PreSubsurf", type="SUBSURF")
    with ctx.temp_override(object=body_obj, active_object=body_obj):
        bpy.ops.object.modifier_move_to_index(modifier=sub_mod.name, index=0)
    # (c) Non-manifold fin on cloth
    _add_non_manifold_fin(unnamed_proximal)
    # (d) Missing proxy + invalid frame range
    settings.proxy_collider = None
    settings.frame_start = 40
    settings.frame_end = 10
    ctx.view_layer.update()

    issues = exporter.run_preflight_structured(ctx, settings)
    codes = {it.code for it in issues}
    for expected in ("FRAME_RANGE_INVALID", "BODY_SCALE_INVALID", "PRE_ARMATURE_TOPO_MOD", "CLOTH_NON_MANIFOLD", "PROXY_MISSING"):
        assert expected in codes, f"Expected preflight code {expected}, got {sorted(codes)}"
    assert json.loads(settings.last_preflight_issues_json), "last_preflight_issues_json not populated"

    # Fix every issue via nedo.fix_preflight_issue!
    assert bpy.ops.nedo.fix_preflight_issue(code="FRAME_RANGE_INVALID", target="") == {"FINISHED"}
    assert bpy.ops.nedo.fix_preflight_issue(code="BODY_SCALE_INVALID", target=body_obj.name) == {"FINISHED"}
    assert bpy.ops.nedo.fix_preflight_issue(code="PRE_ARMATURE_TOPO_MOD", target=body_obj.name) == {"FINISHED"}
    assert bpy.ops.nedo.fix_preflight_issue(code="CLOTH_NON_MANIFOLD", target=unnamed_proximal.name) == {"FINISHED"}
    assert bpy.ops.nedo.fix_preflight_issue(code="PROXY_MISSING", target="") == {"FINISHED"}

    # Remove the extra SUBSURF after confirming it was reordered cleanly
    arm_idx = next(i for i, m in enumerate(body_obj.modifiers) if m.type == "ARMATURE")
    sub_idx = next(i for i, m in enumerate(body_obj.modifiers) if m.name == "PreSubsurf")
    assert sub_idx > arm_idx, f"PreSubsurf not moved after ARMATURE: sub={sub_idx}, arm={arm_idx}"
    body_obj.modifiers.remove(sub_mod)

    # Stale target refusal & MIRROR modifier refusal (report ERROR + CANCELLED -> RuntimeError in bpy.ops)
    for bad_call, expect_sub in (
        (lambda: bpy.ops.nedo.fix_preflight_issue(code="CLOTH_NON_MANIFOLD", target="Deleted_Cloth_999"), "no longer exists"),
    ):
        try:
            ret = bad_call()
            assert ret == {"CANCELLED"}, f"Expected CANCELLED, got {ret}"
        except RuntimeError as exc:
            assert expect_sub in str(exc), f"Unexpected error: {exc}"

    mir_mod = body_obj.modifiers.new(name="PreMirror", type="MIRROR")
    with ctx.temp_override(object=body_obj, active_object=body_obj):
        bpy.ops.object.modifier_move_to_index(modifier=mir_mod.name, index=0)
    try:
        ret = bpy.ops.nedo.fix_preflight_issue(code="PRE_ARMATURE_TOPO_MOD", target=body_obj.name)
        assert ret == {"CANCELLED"}, f"Expected CANCELLED for MIRROR, got {ret}"
    except RuntimeError as exc:
        assert "MIRROR" in str(exc), f"Unexpected MIRROR error: {exc}"
    body_obj.modifiers.remove(mir_mod)

    post_issues = exporter.run_preflight_structured(ctx, settings)
    post_errors = [it for it in post_issues if it.severity == "error"]
    assert not post_errors, f"Expected 0 errors after auto-fixes, got: {post_errors}"
    print("[PASS] 6. Structured preflight, 1-click auto-fixes, stale-target refusal & MIRROR guard")

    # 7. One-Click Express Prepare on real anatomical rigged studio figure (2 real bust cages + dress!)
    from scripts import generate_demo_character as gen_demo

    demo_res = gen_demo.build_demo_scene(
        frames=30,
        with_rest_overlap=False,
        run_nedo_setup=False,
    )
    if not hasattr(bpy.types.Scene, "nedo_settings"):
        importlib.import_module("blender_nedo").register()
    ctx = bpy.context
    settings = ctx.scene.nedo_settings
    body_obj = demo_res["body_obj"]
    cjk_cloth = demo_res["dress_obj"]
    settings.body_object = body_obj
    settings.frame_start, settings.frame_end = 1, 30
    settings.cloth_items.clear()
    c_slot = settings.cloth_items.add()
    c_slot.obj = cjk_cloth
    c_slot.pin_vgroup = ""
    c_slot.express_garment_type = "TOP_STRAPS"
    assert bpy.ops.nedo.express_prepare() == {"FINISHED"}
    assert len(settings.soft_items) >= 2, f"Expected >=2 soft cages from express_prepare, got {len(settings.soft_items)}"
    assert settings.last_preflight_ok is True, f"Clean express_prepare failed: {settings.last_preflight_summary} / {settings.last_preflight_issues_json}"
    assert settings.proxy_collider is not None
    assert settings.proxy_collider.hide_viewport is False, "proxy must NOT use hide_viewport=True (freezes Depsgraph!)"
    assert settings.proxy_collider.hide_get() is True, "proxy should be hidden via Eye icon (hide_set)"
    assert settings.cloth_items[0].pin_vgroup == "NeDO_AutoPin"

    # 7a. Verify cage-aware Auto-Pin keeps pins outside soft cages, refuses all-inside cages,
    #     protects user-owned NeDO_PinPreview color attr, AND residual repair detaches shared meshes & clears pokes!
    deep_mod = importlib.import_module("blender_nedo.deep_preflight")
    active_cages = [si.cage_obj for si in settings.soft_items if si.cage_obj is not None]
    vg_pin = cjk_cloth.vertex_groups.get("NeDO_AutoPin")
    assert vg_pin is not None
    cage_evals = []
    for cg in active_cages:
        cg_v, cg_f = express._eval_world_mesh_tris(ctx, cg)
        cage_evals.append((cg_v, cg_f))
    cl_v, _cl_f = express._eval_world_mesh_tris(ctx, cjk_cloth)
    pinned_indices = [
        i for i in range(len(cjk_cloth.data.vertices))
        if any(g.group == vg_pin.index and g.weight > 0.5 for g in cjk_cloth.data.vertices[i].groups)
    ]
    assert pinned_indices, "NeDO_AutoPin has no pinned vertices"
    for pi in pinned_indices:
        pt = cl_v[pi]
        for cg_v, cg_f in cage_evals:
            inside = deep_mod.winding_inside(pt.reshape(1, 3), cg_v, cg_f)[0]
            assert not inside, f"Pinned vertex {pi} lies inside a soft cage!"

    # P1-08: Pre-existing user color attribute named NeDO_PinPreview must NEVER be overwritten or deleted!
    express.clear_pin_preview(cjk_cloth)
    user_col_attr = cjk_cloth.data.color_attributes.new("NeDO_PinPreview", "FLOAT_COLOR", "CORNER")
    user_col_attr.data[0].color = (0.12, 0.34, 0.56, 1.0)
    express.auto_pin_garment(ctx, body_obj, cjk_cloth, garment_type="TOP_STRAPS", highlight=True, soft_cages=active_cages)
    assert "NeDO_PinPreview" in cjk_cloth.data.color_attributes
    assert cjk_cloth.data.color_attributes["NeDO_PinPreview"].data_type == "FLOAT_COLOR"
    assert abs(cjk_cloth.data.color_attributes["NeDO_PinPreview"].data[0].color[0] - 0.12) < 1e-3
    express.clear_pin_preview(cjk_cloth)
    assert "NeDO_PinPreview" in cjk_cloth.data.color_attributes, "User NeDO_PinPreview attribute was deleted!"
    cjk_cloth.data.color_attributes.remove(cjk_cloth.data.color_attributes["NeDO_PinPreview"])

    # P1-04 & P1-05: Unrigged cloth completely inside soft cage 0 must fail BEFORE mutating Mesh/mods/VGs/weights/colors!
    cage0_v, cage0_f = cage_evals[0]
    cage0_center = cage0_v.mean(axis=0)
    bm_in = bmesh.new()
    bmesh.ops.create_icosphere(bm_in, subdivisions=1, radius=0.008)
    for v in bm_in.verts:
        v.co += Vector(cage0_center.tolist())
    m_in = bpy.data.meshes.new("AllInsideCloth_Mesh")
    bm_in.to_mesh(m_in)
    bm_in.free()
    all_inside_cloth = bpy.data.objects.new("AllInsideCloth", m_in)
    ctx.scene.collection.objects.link(all_inside_cloth)
    vg_keep = all_inside_cloth.vertex_groups.new(name="NeDO_AutoPin")
    vg_keep.add([0], 1.0, "REPLACE")
    data_before = all_inside_cloth.data
    mods_before = list(all_inside_cloth.modifiers.keys())
    vgs_before = list(all_inside_cloth.vertex_groups.keys())
    cols_before = list(all_inside_cloth.data.color_attributes.keys())
    try:
        express.auto_pin_garment(ctx, body_obj, all_inside_cloth, soft_cages=active_cages, highlight=True)
        raise AssertionError("Expected ValueError when all cloth vertices lie inside a soft cage!")
    except ValueError as exc:
        assert "No safe pin vertices" in str(exc)
    assert all_inside_cloth.data == data_before, "Failed Auto-Pin mutated/detached Mesh datablock!"
    assert list(all_inside_cloth.modifiers.keys()) == mods_before, "Failed Auto-Pin added Armature modifier!"
    assert list(all_inside_cloth.vertex_groups.keys()) == vgs_before, "Failed Auto-Pin added deform vertex groups!"
    assert list(all_inside_cloth.data.color_attributes.keys()) == cols_before, "Failed Auto-Pin mutated color attrs!"
    assert all_inside_cloth.parent is None, "Failed Auto-Pin parented garment!"
    assert any(g.group == vg_keep.index and g.weight > 0.9 for g in all_inside_cloth.data.vertices[0].groups)
    bpy.data.objects.remove(all_inside_cloth, do_unlink=True)

    # M3 fault-injection 1: single-user cloth with pre-existing empty 'Hips' VG & existing 'NeDO_AutoPin' weight;
    # inject failure inside _write_pin_preview AFTER binding + pin rewrite -> BOTH 'Hips' (empty) and old 'NeDO_AutoPin' restored!
    m3_cloth = _create_open_garment("M3_Rollback_Cloth", z_min=0.95, z_max=1.38, radius=0.22)
    vg_m3_hips = m3_cloth.vertex_groups.new(name="Hips")  # intentionally empty pre-existing deform group!
    vg_m3_pin = m3_cloth.vertex_groups.new(name="NeDO_AutoPin")
    vg_m3_pin.add([0, 3], 0.42, "REPLACE")
    orig_m3_preview_fn = express._write_pin_preview
    def _boom_preview(_ob, _mask):
        raise RuntimeError("Injected _write_pin_preview failure")
    express._write_pin_preview = _boom_preview
    try:
        try:
            express.auto_pin_garment(ctx, body_obj, m3_cloth, soft_cages=active_cages, highlight=True)
            raise AssertionError("Expected injected RuntimeError in _write_pin_preview!")
        except RuntimeError as exc:
            assert "Injected _write_pin_preview failure" in str(exc)
    finally:
        express._write_pin_preview = orig_m3_preview_fn
    assert m3_cloth.parent is None and len(m3_cloth.modifiers) == 0, "M3 rollback did not undo parent/Armature modifier!"
    assert list(m3_cloth.vertex_groups.keys()) == ["Hips", "NeDO_AutoPin"], f"M3 rollback left extra VGs: {list(m3_cloth.vertex_groups.keys())}"
    hips_w = [g.weight for v in m3_cloth.data.vertices for g in v.groups if g.group == m3_cloth.vertex_groups["Hips"].index]
    assert len(hips_w) == 0, f"M3 rollback failed to clear pre-existing empty Hips VG: {hips_w[:5]}"
    pin_w = {v.index: g.weight for v in m3_cloth.data.vertices for g in v.groups if g.group == m3_cloth.vertex_groups["NeDO_AutoPin"].index}
    assert set(pin_w.keys()) == {0, 3} and abs(pin_w[0] - 0.42) < 1e-4 and abs(pin_w[3] - 0.42) < 1e-4, f"M3 rollback lost old NeDO_AutoPin weights: {pin_w}"
    assert express._PIN_PREVIEW_OWNED_ATTR_KEY not in m3_cloth and len(m3_cloth.data.color_attributes) == 0

    # M3 fault-injection 2: inject failure right after ensure_cloth_armature_binding (during post-bind _eval) -> zero weight/mod/parent leak!
    orig_bind_fn = express.ensure_cloth_armature_binding
    def _bind_then_fail_eval(c_ctx, b_ob, c_ob):
        res_b = orig_bind_fn(c_ctx, b_ob, c_ob)
        raise RuntimeError("Injected post-bind failure")
    express.ensure_cloth_armature_binding = _bind_then_fail_eval
    try:
        try:
            express.auto_pin_garment(ctx, body_obj, m3_cloth, soft_cages=active_cages, highlight=False)
            raise AssertionError("Expected injected post-bind RuntimeError!")
        except RuntimeError as exc:
            assert "Injected post-bind failure" in str(exc)
    finally:
        express.ensure_cloth_armature_binding = orig_bind_fn
    assert m3_cloth.parent is None and len(m3_cloth.modifiers) == 0
    hips_w2 = [g.weight for v in m3_cloth.data.vertices for g in v.groups if g.group == m3_cloth.vertex_groups["Hips"].index]
    assert len(hips_w2) == 0, "M3 post-bind failure left weights in pre-existing Hips VG!"
    # M3-R1 & m1-R1 fault-injection 3: constrained cloth (Copy Location + use_offset) + existing preview color buffer;
    # write new preview colors THEN fail -> local location, matrix_basis, evaluated matrix_world & old preview colors MUST stay intact!
    con_target = bpy.data.objects.new("Con_Offset_Target", None)
    con_target.location = (1.0, 0.0, 0.0)
    ctx.scene.collection.objects.link(con_target)
    con_cloth = _create_open_garment("Constrained_Rollback_Cloth", z_min=0.95, z_max=1.38, radius=0.22)
    con_cloth.location = (0.0, 0.0, 0.0)
    c_con = con_cloth.constraints.new(type="COPY_LOCATION")
    c_con.target = con_target
    c_con.use_offset = True
    ctx.view_layer.update()
    # First create an owned preview color buffer on con_cloth
    express.auto_pin_garment(ctx, body_obj, con_cloth, garment_type="STRAPLESS", expand_rings=0, soft_cages=active_cages, highlight=True)
    prev_attr_c = express._get_verified_owned_preview_attr(con_cloth)
    assert prev_attr_c is not None
    orig_col_buf = np.empty(len(con_cloth.data.vertices) * 4, dtype=np.float32)
    prev_attr_c.data.foreach_get("color", orig_col_buf)
    orig_loc_c = con_cloth.location.copy()
    orig_basis_c = con_cloth.matrix_basis.copy()
    orig_world_c = con_cloth.matrix_world.copy()
    mutated_flag = {"changed": False}
    def _write_then_fail_preview(ob, mask):
        orig_m3_preview_fn(ob, mask)
        mut_buf = np.empty(len(ob.data.vertices) * 4, dtype=np.float32)
        express._get_verified_owned_preview_attr(ob).data.foreach_get("color", mut_buf)
        if float(np.max(np.abs(mut_buf - orig_col_buf))) > 1e-3:
            mutated_flag["changed"] = True
        raise RuntimeError("Injected post-preview-write failure")
    express._write_pin_preview = _write_then_fail_preview
    try:
        try:
            express.auto_pin_garment(ctx, body_obj, con_cloth, garment_type="STRAPLESS", expand_rings=5, soft_cages=active_cages, highlight=True)
            raise AssertionError("Expected injected post-preview-write RuntimeError!")
        except RuntimeError as exc:
            assert "Injected post-preview-write failure" in str(exc)
    finally:
        express._write_pin_preview = orig_m3_preview_fn
    assert mutated_flag["changed"] is True, "m1-R1 test false-positive guard: preview colors did not change before fault!"
    ctx.view_layer.update()
    assert (con_cloth.location - orig_loc_c).length < 1e-6, f"M3-R1 corrupted constrained cloth local location: {con_cloth.location}"
    assert max(abs(a - b) for row_a, row_b in zip(con_cloth.matrix_basis, orig_basis_c) for a, b in zip(row_a, row_b)) < 1e-6
    assert max(abs(a - b) for row_a, row_b in zip(con_cloth.matrix_world, orig_world_c) for a, b in zip(row_a, row_b)) < 1e-6
    post_col_buf = np.empty(len(con_cloth.data.vertices) * 4, dtype=np.float32)
    express._get_verified_owned_preview_attr(con_cloth).data.foreach_get("color", post_col_buf)
    assert float(np.max(np.abs(post_col_buf - orig_col_buf))) < 1e-6, "m1-R1 did not restore existing preview color buffer!"
    bpy.data.objects.remove(con_cloth, do_unlink=True)
    bpy.data.objects.remove(con_target, do_unlink=True)
    bpy.data.objects.remove(m3_cloth, do_unlink=True)

    # P1-07 + residual repair: share mesh with Alt+D sibling, poke 1 vertex 3 mm inside cage 0 surface -> sibling untouched & 0 residual!
    sibling_obj = bpy.data.objects.new("SharedClothSibling", cjk_cloth.data)
    ctx.scene.collection.objects.link(sibling_obj)
    assert cjk_cloth.data.users >= 2
    from mathutils.bvhtree import BVHTree

    cage0_bvh = BVHTree.FromPolygons([tuple(p) for p in cage0_v.tolist()], cage0_f.tolist(), all_triangles=True)
    dists_to_c0 = np.linalg.norm(cl_v - cage0_center, axis=1)
    poke_idx = int(np.argmin(dists_to_c0))
    orig_poke_co = cjk_cloth.data.vertices[poke_idx].co.copy()
    p_world = Vector(cl_v[poke_idx].tolist())
    hit_loc, hit_nrm, _fi, _hd = cage0_bvh.find_nearest(p_world)
    inward_pt = hit_loc - hit_nrm.normalized() * 0.003
    cjk_cloth.data.vertices[poke_idx].co = cjk_cloth.matrix_world.inverted() @ inward_pt
    cjk_cloth.data.update()
    ctx.view_layer.update()
    sibling_before = sibling_obj.data.vertices[poke_idx].co.copy()
    reports = express.repair_residual_cloth_cage_intersections(ctx, settings, [cjk_cloth])
    rep_res = reports[cjk_cloth.name]
    assert rep_res["initial_intersections"] > 0, f"Injected poke did not create intersection: {rep_res}"
    assert rep_res["residual_intersections"] == 0, f"Residual cloth-cage repair did not clear poke: {rep_res}"
    assert cjk_cloth.data != sibling_obj.data, "Shared mesh was not detached to single-user before edit!"
    assert (sibling_obj.data.vertices[poke_idx].co - sibling_before).length < 1e-6, "Shared sibling mesh was mutated!"
    bpy.data.objects.remove(sibling_obj, do_unlink=True)
    # P1-06: Exception mid-residual-repair MUST roll back vertex coordinates cleanly!
    cjk_cloth.data.vertices[poke_idx].co = cjk_cloth.matrix_world.inverted() @ inward_pt
    cjk_cloth.data.update()
    ctx.view_layer.update()
    pre_err_coords = np.empty(len(cjk_cloth.data.vertices) * 3, dtype=np.float32)
    cjk_cloth.data.vertices.foreach_get("co", pre_err_coords)
    orig_eval_fn = express._eval_world_mesh_tris
    call_cnt = {"n": 0}
    def _boom_after_first_write(c_ctx, c_ob):
        call_cnt["n"] += 1
        if c_ob == cjk_cloth and call_cnt["n"] >= 4:
            raise RuntimeError("Injected mid-repair eval failure")
        return orig_eval_fn(c_ctx, c_ob)
    express._eval_world_mesh_tris = _boom_after_first_write
    try:
        try:
            express.repair_residual_cloth_cage_intersections(ctx, settings, [cjk_cloth])
            raise AssertionError("Expected injected RuntimeError during residual repair!")
        except RuntimeError as exc:
            assert "Injected mid-repair eval failure" in str(exc)
    finally:
        express._eval_world_mesh_tris = orig_eval_fn
    post_err_coords = np.empty(len(cjk_cloth.data.vertices) * 3, dtype=np.float32)
    cjk_cloth.data.vertices.foreach_get("co", post_err_coords)
    assert float(np.max(np.abs(post_err_coords - pre_err_coords))) < 1e-6, "Mid-repair exception did not roll back vertex coords!"

    cjk_cloth.data.vertices[poke_idx].co = orig_poke_co
    cjk_cloth.data.update()
    ctx.view_layer.update()

    # 7b. Permanent Body + BOUNCE regression + P0-01 user Action switch protection + P1-03 deep recheck!
    express.apply_test_motion(ctx, body_obj, preset="BOUNCE", frame_start=1, frame_end=60)
    settings.frame_start, settings.frame_end = 1, 60
    _de, _dw, dm_eye = deep_mod.run_deep_preflight_scene(ctx, settings, include_gravity_warnings=False)
    div_eye = dm_eye["proxy_divergence"]
    eye_drift = max(abs(f["p95_mm"] - div_eye["per_frame"][0]["p95_mm"]) for f in div_eye["per_frame"])
    assert div_eye["ok"] is True and div_eye["p95_mm"] < 3.5 and eye_drift < 0.5, f"Eye-hidden proxy diverged under BOUNCE: {div_eye}"
    # Even if a legacy .blend had hide_viewport=True, disable_export_modifiers keeps Depsgraph alive!
    settings.proxy_collider.hide_viewport = True
    _de2, _dw2, dm_legacy = deep_mod.run_deep_preflight_scene(ctx, settings, include_gravity_warnings=False)
    div_leg = dm_legacy["proxy_divergence"]
    leg_drift = max(abs(f["p95_mm"] - div_leg["per_frame"][0]["p95_mm"]) for f in div_leg["per_frame"])
    assert div_leg["ok"] is True and div_leg["p95_mm"] < 3.5 and leg_drift < 0.5, f"Legacy Monitor-hidden proxy diverged: {div_leg}"
    assert settings.proxy_collider.hide_viewport is True, "restore_modifiers did not restore original hide_viewport"
    # P1-03: fix_preflight_issue on deep code must force deep recheck even when settings.deep_preflight is False!
    settings.deep_preflight = False
    fix_rep = api.fix_preflight_issue("PROXY_DIVERGENCE", context=ctx)
    assert fix_rep["ok"] is True and fix_rep.get("deep_rechecked") is True
    assert settings.proxy_collider.hide_viewport is False

    # P0-01 (PointerProperty + duplicated Action protection):
    # 1. Duplicate the active NeDO test Action, rename it, assign it -> Clear MUST NOT delete or overwrite the duplicate!
    mt_target = express._motion_target(body_obj)
    saved_test_act = mt_target.animation_data.action
    dup_test_act = saved_test_act.copy()
    dup_test_act.name = "User_Edited_Copy_Of_TestMotion"
    mt_target.animation_data.action = dup_test_act
    clr_dup_prot = express.clear_test_motion(ctx, body_obj)
    assert clr_dup_prot["restored"] is False and clr_dup_prot["ok"] is False
    assert mt_target.animation_data.action == dup_test_act, "Duplicated test Action was clobbered!"
    assert dup_test_act.name in bpy.data.actions, "Duplicated test Action was deleted!"

    # 2. Switch to a brand new user Action B -> Clear MUST NOT clobber B!
    user_act_b = bpy.data.actions.new("User_New_Action_B")
    mt_target.animation_data.action = user_act_b
    clr_protected = express.clear_test_motion(ctx, body_obj)
    assert clr_protected["restored"] is False and clr_protected["ok"] is False
    assert mt_target.animation_data.action == user_act_b, "User Action B was overwritten by clear_test_motion!"

    # P1-01: Second character while test motion is active MUST be refused; duplicated character carrying backup MUST NOT be modified on Clear!
    _arm2, body2 = _create_rigged_body("Second_Char_Body", height=1.65)
    try:
        express.apply_test_motion(ctx, body2, preset="BOUNCE", frame_start=1, frame_end=30)
        raise AssertionError("Expected RuntimeError when applying test motion to a second character!")
    except RuntimeError as exc:
        assert "already active" in str(exc) or "Clear the existing" in str(exc)
    dup_char = mt_target.copy()
    dup_char.location = (3.5, 0.0, 0.0)
    if dup_char.animation_data is not None:
        dup_char.animation_data.action = None
    ctx.scene.collection.objects.link(dup_char)

    # P1-02: Multi-slot rename & old-name reuse -> handle restores exact original slot!
    mt_target.animation_data.action = saved_test_act
    orig_act_ref = settings.test_motion_orig_action
    dup_orig_act = None
    expected_slot = None
    if orig_act_ref is not None:
        dup_orig_act = orig_act_ref.copy()
        orig_act_ref.name = "Renamed_Original_Action"
        if hasattr(orig_act_ref, "slots") and len(orig_act_ref.slots) >= 1:
            expected_slot = orig_act_ref.slots[0]
            old_name = expected_slot.name_display
            expected_slot.name_display = "Renamed_Original_Slot"
            decoy_slot = orig_act_ref.slots.new(id_type="OBJECT", name=old_name)
            assert decoy_slot != expected_slot
    # M1: Clear under NLA Tweak Mode MUST refuse without losing ownership pointers, then succeed after exiting tweak mode!
    nla_tr_clr = mt_target.animation_data.nla_tracks.new()
    nla_tr_clr.strips.new("TestStrip", 1, saved_test_act)
    mt_target.animation_data.use_tweak_mode = True
    clr_tweak = express.clear_test_motion(ctx, body_obj)
    assert clr_tweak["ok"] is False and clr_tweak["restored"] is False
    assert settings.test_motion_owned_action == saved_test_act, "Failed Clear lost test_motion_owned_action pointer!"
    assert settings.test_motion_target_obj == mt_target, "Failed Clear lost test_motion_target_obj pointer!"
    mt_target.animation_data.use_tweak_mode = False
    mt_target.animation_data.nla_tracks.remove(nla_tr_clr)
    mt_target.animation_data.action = saved_test_act

    clr_ok = express.clear_test_motion(ctx, body_obj)
    assert clr_ok["ok"] is True and clr_ok["restored"] is True
    assert (dup_char.location - Vector((3.5, 0.0, 0.0))).length < 1e-6, "Clear modified duplicated character!"
    if orig_act_ref is not None:
        assert mt_target.animation_data.action == orig_act_ref, "PointerProperty did not restore exact renamed original Action!"
        if expected_slot is not None and hasattr(mt_target.animation_data, "action_slot"):
            assert mt_target.animation_data.action_slot == expected_slot, "Slot handle did not restore exact renamed slot!"

    # M4 + m1-R2 + m4: QUATERNION & AXIS_ANGLE mid-keyframe Apply rollback + explicit None action_slot restoration!
    from mathutils import Quaternion

    orig_sample_fn = express._motion_sample
    for rot_mode_case in ("QUATERNION", "AXIS_ANGLE"):
        rot_mesh = bpy.data.meshes.new(f"M4_RotMesh_{rot_mode_case}")
        rot_mesh.from_pydata([(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0)], [], [(0, 1, 2)])
        rot_mesh.update()
        rot_obj = bpy.data.objects.new(f"M4_RotObj_{rot_mode_case}", rot_mesh)
        ctx.scene.collection.objects.link(rot_obj)
        rot_obj.location = Vector((0.3, -0.4, 0.8))
        rot_obj.rotation_mode = rot_mode_case
        if rot_mode_case == "QUATERNION":
            rot_obj.rotation_quaternion = Quaternion((0.8, 0.3, -0.4, 0.33166248)).normalized()
        else:
            rot_obj.rotation_axis_angle = (0.95, 0.0, 0.6, 0.8)
        rot_obj.animation_data_create()
        none_slot_act = bpy.data.actions.new(f"M4_NoneSlotAct_{rot_mode_case}")
        rot_obj.animation_data.action = none_slot_act
        if hasattr(rot_obj.animation_data, "action_slot"):
            rot_obj.animation_data.action_slot = None
            assert rot_obj.animation_data.action_slot is None
        ctx.view_layer.update()
        exp_loc = rot_obj.location.copy()
        exp_euler = rot_obj.rotation_euler.copy()
        exp_quat = rot_obj.rotation_quaternion.copy()
        exp_axis = tuple(rot_obj.rotation_axis_angle)
        exp_basis = rot_obj.matrix_basis.copy()

        step_n = {"i": 0}
        def _nonzero_then_fail(_preset, _t):
            step_n["i"] += 1
            if step_n["i"] == 1:
                return (0.05, 0.04, 0.35, 0.55)
            raise RuntimeError("Injected mid-keyframe M4 failure")

        express._motion_sample = _nonzero_then_fail
        try:
            try:
                express.apply_test_motion(ctx, rot_obj, preset="TWIST", frame_start=1, frame_end=20)
                raise AssertionError(f"Expected M4 injected RuntimeError for {rot_mode_case}!")
            except RuntimeError as exc:
                assert "Injected mid-keyframe M4 failure" in str(exc)
        finally:
            express._motion_sample = orig_sample_fn

        ctx.view_layer.update()
        assert rot_obj.rotation_mode == rot_mode_case
        assert (rot_obj.location - exp_loc).length < 1e-6
        assert max(abs(a - b) for a, b in zip(rot_obj.rotation_euler, exp_euler)) < 1e-6
        assert max(abs(a - b) for a, b in zip(rot_obj.rotation_quaternion, exp_quat)) < 1e-6, (
            f"M4 corrupted rotation_quaternion on {rot_mode_case}: {rot_obj.rotation_quaternion} vs {exp_quat}"
        )
        assert max(abs(a - b) for a, b in zip(rot_obj.rotation_axis_angle, exp_axis)) < 1e-6, (
            f"M4 corrupted rotation_axis_angle on {rot_mode_case}: {tuple(rot_obj.rotation_axis_angle)} vs {exp_axis}"
        )
        assert max(abs(a - b) for r1, r2 in zip(rot_obj.matrix_basis, exp_basis) for a, b in zip(r1, r2)) < 1e-6
        assert rot_obj.animation_data.action == none_slot_act
        if hasattr(rot_obj.animation_data, "action_slot"):
            assert rot_obj.animation_data.action_slot is None, "m1-R2/m4: None action_slot was not faithfully restored!"
        assert settings.test_motion_target_obj is None
        assert settings.test_motion_orig_action is None
        assert settings.test_motion_owned_action is None
        bpy.data.objects.remove(rot_obj, do_unlink=True)
        bpy.data.actions.remove(none_slot_act)

    # P1-01: Deleted original Action A while copy B exists -> Clear MUST refuse & leave B and B.use_fake_user untouched!
    del_orig = bpy.data.actions.new("Temp_Orig_To_Delete")
    del_orig.use_fake_user = False
    saved_act_before_del = mt_target.animation_data.action
    mt_target.animation_data.action = del_orig
    express.apply_test_motion(ctx, body_obj, preset="TWIST", frame_start=1, frame_end=20)
    copy_b = del_orig.copy()
    copy_b.name = "Copy_B_Of_Deleted_Orig"
    copy_b.use_fake_user = True
    bpy.data.actions.remove(del_orig)
    clr_deleted = express.clear_test_motion(ctx, body_obj)
    assert clr_deleted["ok"] is False and clr_deleted["restored"] is False
    assert mt_target.animation_data.action != copy_b, "Clear restored copy B after original Action A was deleted!"
    assert copy_b.use_fake_user is True, "Copy B fake_user was modified!"
    # Clean up this sub-test cleanly
    settings.test_motion_owned_action = None
    settings.test_motion_orig_action = None
    settings.test_motion_target_obj = None
    if express.TEST_MOTION_BACKUP_KEY in mt_target:
        del mt_target[express.TEST_MOTION_BACKUP_KEY]
    mt_target.animation_data.action = saved_act_before_del
    bpy.data.actions.remove(copy_b)

    bpy.data.objects.remove(dup_char, do_unlink=True)
    bpy.data.objects.remove(body2, do_unlink=True)
    bpy.data.objects.remove(_arm2, do_unlink=True)
    bpy.data.actions.remove(user_act_b)
    bpy.data.actions.remove(dup_test_act)
    if dup_orig_act is not None:
        bpy.data.actions.remove(dup_orig_act)

    # P1-01 & P1-03: Standalone Alt+D auto_pin_garment & stale-preview clear MUST NOT mutate sibling mesh!
    alt_d_sibling = bpy.data.objects.new("AltD_Pin_Sibling", cjk_cloth.data)
    ctx.scene.collection.objects.link(alt_d_sibling)
    sib_attrs_before = list(alt_d_sibling.data.color_attributes.keys())
    express.auto_pin_garment(ctx, body_obj, cjk_cloth, garment_type="TOP_STRAPS", highlight=True, soft_cages=active_cages)
    assert cjk_cloth.data != alt_d_sibling.data, "Standalone auto_pin_garment failed to detach shared mesh!"
    assert list(alt_d_sibling.data.color_attributes.keys()) == sib_attrs_before, "Alt+D sibling color attributes mutated!"
    # P1-03: Invalidate preview attr, share mesh with Alt+D sibling, then clear_pin_preview -> sibling active_color untouched!
    stale_attr_name = json.loads(cjk_cloth[express._PIN_PREVIEW_OWNED_ATTR_KEY])["attr_name"]
    cjk_cloth.data.color_attributes.remove(cjk_cloth.data.color_attributes[stale_attr_name])
    user_ca = cjk_cloth.data.color_attributes.new("UserActiveCol", "BYTE_COLOR", "POINT")
    cjk_cloth.data.color_attributes.active_color = user_ca
    alt_d_stale = bpy.data.objects.new("AltD_Stale_Sibling", cjk_cloth.data)
    ctx.scene.collection.objects.link(alt_d_stale)
    express.clear_pin_preview(cjk_cloth)
    assert alt_d_stale.data.color_attributes.active_color == user_ca, "Stale clear_pin_preview mutated Alt+D sibling!"
    cjk_cloth.data.color_attributes.remove(user_ca)
    bpy.data.objects.remove(alt_d_stale, do_unlink=True)
    bpy.data.objects.remove(alt_d_sibling, do_unlink=True)

    # 7c. Dirty self-intersecting cloth triage, parent-safe Split Cloth Parts (P1-02 & P1-06), and Soft-Body Only fallback!
    bm_dirty = bmesh.new()
    # Island 1: clean open band (z in [0.55, 0.85], radius 0.24, 120 quad faces)
    rings_d, segs_d = 6, 20
    rows_d = []
    for r in range(rings_d + 1):
        z = 0.55 + 0.30 * (r / float(rings_d))
        rows_d.append([bm_dirty.verts.new((0.24 * np.cos(2 * np.pi * s / segs_d), 0.24 * np.sin(2 * np.pi * s / segs_d), z)) for s in range(segs_d)])
    for r in range(rings_d):
        for s in range(segs_d):
            s2 = (s + 1) % segs_d
            bm_dirty.faces.new((rows_d[r][s], rows_d[r][s2], rows_d[r + 1][s2], rows_d[r + 1][s]))
    # Island 2: ONE connected self-intersecting island (two 4x4 crossing grids bridged by a quad -> 33 faces >= min_faces=24)
    p1 = bmesh.ops.create_grid(bm_dirty, x_segments=4, y_segments=4, size=0.06)
    for v in p1["verts"]:
        v.co += Vector((0.35, 0.0, 0.70))
    p2 = bmesh.ops.create_grid(bm_dirty, x_segments=4, y_segments=4, size=0.06)
    for v in p2["verts"]:
        v.co = Vector((0.35, v.co.x, 0.70 + v.co.y))
    # Bridge one outer edge of p1 to one outer edge of p2 so both grids form a single topological island
    p1_edge = sorted(p1["verts"], key=lambda v: (v.co.x, v.co.y))[:2]
    p2_edge = sorted(p2["verts"], key=lambda v: (v.co.y, v.co.z))[:2]
    bm_dirty.faces.new((p1_edge[0], p1_edge[1], p2_edge[1], p2_edge[0]))
    m_dirty = bpy.data.meshes.new("Dirty_Outfit_Mesh")
    bm_dirty.to_mesh(m_dirty)
    bm_dirty.free()
    dirty_cloth = bpy.data.objects.new("Dirty_Outfit_Dress", m_dirty)
    # P1-06: give dirty_cloth a non-identity parent with identity MPI to test zero double-transform on split!
    parent_empty = bpy.data.objects.new("Dirty_Parent_Empty", None)
    parent_empty.location = (0.4, -0.2, 0.15)
    ctx.scene.collection.objects.link(parent_empty)
    ctx.scene.collection.objects.link(dirty_cloth)
    dirty_cloth.parent = parent_empty
    dirty_cloth.location = (0.05, 0.02, 0.0)
    ctx.view_layer.update()

    tri_res = api.inspect_cloth_suitability(dirty_cloth.name, context=ctx)
    assert tri_res["suitability"] == "UNSUITABLE" and int(tri_res["self_intersections"]) > 0
    assert int(tri_res["loose_islands"]) == 2, f"Expected exactly 2 loose islands, got {tri_res}"

    # Split non-destructively: 1 RECOMMENDED clean island + 1 UNSUITABLE crossing island, exact world coords preserved!
    orig_world_min = np.min([dirty_cloth.matrix_world @ v.co for v in dirty_cloth.data.vertices], axis=0)
    sp_res = api.split_cloth_parts(dirty_cloth.name, context=ctx)
    assert sp_res["created_parts"] == 2, f"Unexpected split result: {sp_res}"
    suits = sorted(p["suitability"] for p in sp_res["parts"])
    assert suits == ["RECOMMENDED", "UNSUITABLE"], f"Expected 1 clean + 1 dirty island, got {suits}"
    split_world_pts = []
    for p_info in sp_res["parts"]:
        p_ob = bpy.data.objects[p_info["name"]]
        assert p_ob.parent == parent_empty
        split_world_pts.extend([p_ob.matrix_world @ v.co for v in p_ob.data.vertices])
    split_world_min = np.min(split_world_pts, axis=0)
    assert float(np.max(np.abs(split_world_min - orig_world_min))) < 1e-4, (
        f"Split parts shifted in world space (double-transform bug!): {orig_world_min} vs {split_world_min}"
    )

    # P1-04: CLOTH_PIN_STAB must NOT auto-pin an unrelated 0-pin cloth when target is specified
    unpinned_cloth = bpy.data.objects[next(p["name"] for p in sp_res["parts"] if p["suitability"] == "RECOMMENDED")]
    unpinned_slot = settings.cloth_items.add()
    unpinned_slot.obj = unpinned_cloth
    unpinned_slot.pin_vgroup = ""
    stab_fix = api.fix_preflight_issue("CLOTH_PIN_STAB", target=cjk_cloth.name, context=ctx)
    assert stab_fix["ok"] is True
    assert unpinned_slot.pin_vgroup == "", "CLOTH_PIN_STAB mutated unrelated unpinned cloth!"

    # Soft-Body Only fallback clears cloth_items while keeping meshes untouched and preflight passing
    assert bpy.ops.nedo.express_soft_only() == {"FINISHED"}
    assert len(settings.cloth_items) == 0
    assert dirty_cloth.name in bpy.data.objects
    assert settings.last_preflight_ok is True

    # P1-03 & P1-05: Stale/unregistered target refusal when cloth_items is empty OR body switched!
    for stale_code in ("CLOTH_NON_MANIFOLD", "CLOTH_UNRIGGED_PIN", "CLOTH_CAGE_INTERSECT", "CLOTH_PIN_STAB"):
        stale_res = api.fix_preflight_issue(stale_code, target=cjk_cloth.name, context=ctx)
        assert stale_res["ok"] is False, f"Stale diagnostic {stale_code} unexpectedly succeeded on empty cloth_items: {stale_res}"
    stale_body_res = api.fix_preflight_issue("BODY_SCALE_INVALID", target=dirty_cloth.name, context=ctx)
    assert stale_body_res["ok"] is False, f"Stale BODY_SCALE_INVALID target unexpectedly succeeded: {stale_body_res}"
    stale_topo_res = api.fix_preflight_issue("PRE_ARMATURE_TOPO_MOD", target=dirty_cloth.name, context=ctx)
    assert stale_topo_res["ok"] is False, f"Stale PRE_ARMATURE_TOPO_MOD target unexpectedly succeeded: {stale_topo_res}"

    # 7d. P2-01: Full 5-case AMD OpenCL multi-cage preflight detection matrix + 1-click fix!
    amd_mod = importlib.import_module("blender_nedo.amd_opencl_client")
    orig_sel_dev = amd_mod.selected_local_device
    try:
        # Case 1: AMD + 2 cages + DUAL_DOMAIN -> MUST report AMD_REQUIRES_PER_CAGE
        amd_mod.selected_local_device = lambda _prefs: amd_mod.DEVICE
        settings.execution_mode = "LOCAL_SOLVE"
        settings.normalization_mode = "DUAL_DOMAIN"
        iss_amd_fail = exporter.run_preflight_structured(ctx, settings, deep=False)
        assert any(it.code == "AMD_REQUIRES_PER_CAGE" for it in iss_amd_fail), f"Missing AMD_REQUIRES_PER_CAGE: {iss_amd_fail}"
        # Case 2: 1-click fix -> PER_CAGE -> MUST pass check
        assert bpy.ops.nedo.fix_preflight_issue(code="AMD_REQUIRES_PER_CAGE") == {"FINISHED"}
        assert settings.normalization_mode == "PER_CAGE"
        iss_amd_ok = exporter.run_preflight_structured(ctx, settings, deep=False)
        assert not any(it.code == "AMD_REQUIRES_PER_CAGE" for it in iss_amd_ok)
        # Case 3: Colab mode + 2 cages + DUAL_DOMAIN -> MUST NOT trigger
        settings.normalization_mode = "DUAL_DOMAIN"
        settings.execution_mode = "GPUDOCK_DIRECT"
        iss_colab = exporter.run_preflight_structured(ctx, settings, deep=False)
        assert not any(it.code == "AMD_REQUIRES_PER_CAGE" for it in iss_colab)
        # Case 4: CUDA + 2 cages + DUAL_DOMAIN -> MUST NOT trigger
        settings.execution_mode = "LOCAL_SOLVE"
        amd_mod.selected_local_device = lambda _prefs: "CUDA"
        iss_cuda = exporter.run_preflight_structured(ctx, settings, deep=False)
        assert not any(it.code == "AMD_REQUIRES_PER_CAGE" for it in iss_cuda)
        # Case 5: AMD + 1 cage + DUAL_DOMAIN -> MUST NOT trigger
        amd_mod.selected_local_device = lambda _prefs: amd_mod.DEVICE
        saved_cage_1 = settings.soft_items[1].cage_obj
        saved_body_1 = settings.soft_items[1].target_body_obj
        saved_vg_1 = settings.soft_items[1].target_vgroup
        saved_pin_1 = settings.soft_items[1].pin_vgroup
        settings.soft_items.remove(1)
        iss_1cage = exporter.run_preflight_structured(ctx, settings, deep=False)
        assert not any(it.code == "AMD_REQUIRES_PER_CAGE" for it in iss_1cage)
        restored_s = settings.soft_items.add()
        restored_s.cage_obj = saved_cage_1
        restored_s.target_body_obj = saved_body_1
        restored_s.target_vgroup = saved_vg_1
        restored_s.pin_vgroup = saved_pin_1
    finally:
        amd_mod.selected_local_device = orig_sel_dev
        settings.execution_mode = "LOCAL_SOLVE"
        settings.normalization_mode = "PER_CAGE"

    # 7e. broadphase_component_filter backend compatibility matrix + 1-click fix
    try:
        settings.broadphase_component_filter = True
        # GPUDOCK_DIRECT -> blocking error + 1-click fix disables switch
        settings.execution_mode = "GPUDOCK_DIRECT"
        iss_filter_colab = exporter.run_preflight_structured(ctx, settings, deep=False)
        assert any(
            it.code == "BROADPHASE_COMPONENT_FILTER_UNSUPPORTED" and it.severity == "error"
            for it in iss_filter_colab
        ), f"Missing BROADPHASE_COMPONENT_FILTER_UNSUPPORTED on GPUDOCK_DIRECT: {iss_filter_colab}"
        assert bpy.ops.nedo.fix_preflight_issue(code="BROADPHASE_COMPONENT_FILTER_UNSUPPORTED") == {"FINISHED"}
        assert settings.broadphase_component_filter is False
        iss_filter_colab_ok = exporter.run_preflight_structured(ctx, settings, deep=False)
        assert not any(
            it.code in {"BROADPHASE_COMPONENT_FILTER_UNSUPPORTED", "BROADPHASE_COMPONENT_FILTER_CPU_AMD_ONLY"}
            for it in iss_filter_colab_ok
        )

        # LOCAL_SOLVE with AUTO/CUDA/CPU -> blocking error; AMD_OPENCL -> allowed
        settings.execution_mode = "LOCAL_SOLVE"
        for dev_name in ("AUTO", "CUDA", "CPU"):
            settings.broadphase_component_filter = True
            amd_mod.selected_local_device = (lambda _prefs, _d=dev_name: _d)
            iss_dev = exporter.run_preflight_structured(ctx, settings, deep=False)
            assert any(
                it.code == "BROADPHASE_COMPONENT_FILTER_UNSUPPORTED" and it.severity == "error"
                for it in iss_dev
            ), f"Missing BROADPHASE_COMPONENT_FILTER_UNSUPPORTED on LOCAL_SOLVE/{dev_name}: {iss_dev}"

        settings.broadphase_component_filter = True
        amd_mod.selected_local_device = lambda _prefs: amd_mod.DEVICE
        iss_amd_filter = exporter.run_preflight_structured(ctx, settings, deep=False)
        assert not any(
            it.code in {"BROADPHASE_COMPONENT_FILTER_UNSUPPORTED", "BROADPHASE_COMPONENT_FILTER_CPU_AMD_ONLY"}
            for it in iss_amd_filter
        )

        # FOLDER_SYNC -> non-blocking warning only
        settings.execution_mode = "FOLDER_SYNC"
        iss_sync_filter = exporter.run_preflight_structured(ctx, settings, deep=False)
        assert any(
            it.code == "BROADPHASE_COMPONENT_FILTER_CPU_AMD_ONLY" and it.severity == "warning"
            for it in iss_sync_filter
        ), f"Missing BROADPHASE_COMPONENT_FILTER_CPU_AMD_ONLY on FOLDER_SYNC: {iss_sync_filter}"
        assert not any(it.code == "BROADPHASE_COMPONENT_FILTER_UNSUPPORTED" for it in iss_sync_filter)
    finally:
        amd_mod.selected_local_device = orig_sel_dev
        settings.execution_mode = "LOCAL_SOLVE"
        settings.broadphase_component_filter = False

    print(f"[PASS] 7. V2 express_prepare ({len(settings.soft_items)} cages), BOUNCE proxy sync, Action/Pin/SharedMesh guards, parent-safe split, 5-case AMD matrix")

    # 8. Studio Preview Camera (must NOT hijack user object) & Fast MP4 Export (P0-02 compositor + P1-09 frame_step/temp cam)
    colliding_empty = bpy.data.objects.new("NeDO_Preview_Camera", None)
    ctx.scene.collection.objects.link(colliding_empty)
    colliding_empty.location = (9.0, 9.0, 9.0)
    for framing in ("FULL", "UPPER", "CLOSEUP"):
        assert bpy.ops.nedo.setup_preview_camera(framing=framing) == {"FINISHED"}
        assert ctx.scene.camera is not None and ctx.scene.camera.type == "CAMERA"
        assert ctx.scene.camera != colliding_empty
    assert (colliding_empty.location - Vector((9.0, 9.0, 9.0))).length < 1e-6, "User colliding object was moved!"

    # P1-04: Duplicated preview camera + deleted original MUST NOT hijack user copy; shared Camera data MUST detach!
    orig_owned_cam = ctx.scene.camera
    user_dup_cam = orig_owned_cam.copy()
    user_dup_cam.data = orig_owned_cam.data.copy()
    user_dup_cam.location = (5.0, 6.0, 7.0)
    user_dup_cam.data.lens = 35.0
    ctx.scene.collection.objects.link(user_dup_cam)
    bpy.data.objects.remove(orig_owned_cam, do_unlink=True)
    assert bpy.ops.nedo.setup_preview_camera(framing="CLOSEUP") == {"FINISHED"}
    assert ctx.scene.camera != user_dup_cam, "setup_preview_camera hijacked duplicated user camera!"
    assert (user_dup_cam.location - Vector((5.0, 6.0, 7.0))).length < 1e-6
    assert abs(user_dup_cam.data.lens - 35.0) < 1e-4
    # Share Camera datablock with a second user camera -> setup_preview_camera detaches instead of mutating shared lens!
    shared_cam_peer = bpy.data.objects.new("Shared_Cam_Peer", ctx.scene.camera.data)
    ctx.scene.collection.objects.link(shared_cam_peer)
    peer_lens_before = float(shared_cam_peer.data.lens)
    assert bpy.ops.nedo.setup_preview_camera(framing="FULL") == {"FINISHED"}
    assert ctx.scene.camera.data != shared_cam_peer.data, "Shared Camera datablock was not detached!"
    assert abs(float(shared_cam_peer.data.lens) - peer_lens_before) < 1e-4, "Shared Camera peer lens was mutated!"
    bpy.data.objects.remove(shared_cam_peer, do_unlink=True)
    bpy.data.objects.remove(user_dup_cam, do_unlink=True)

    orig_cam = ctx.scene.camera
    orig_engine = str(ctx.scene.render.engine)
    orig_res_y = int(ctx.scene.render.resolution_y)
    orig_format = str(ctx.scene.render.image_settings.file_format)
    ctx.scene.render.use_compositing = True
    ctx.scene.frame_step = 2
    # P1-05: Bind a timeline camera marker at frame 2 to a secondary camera; verify marker is isolated & restored!
    other_cam_data = bpy.data.cameras.new("Marker_Other_Cam")
    other_cam_obj = bpy.data.objects.new("Marker_Other_Cam", other_cam_data)
    ctx.scene.collection.objects.link(other_cam_obj)
    cam_marker = ctx.scene.timeline_markers.new("CamSwitch_F2", frame=2)
    cam_marker.camera = other_cam_obj
    ctx.scene.frame_set(1)
    ctx.scene.camera = orig_cam
    assert ctx.scene.camera == orig_cam
    with tempfile.TemporaryDirectory(prefix="nedo_mp4_test_") as tmp_dir:
        mp4_path = Path(tmp_dir) / "preview_test.mp4"
        mp4_res = express.render_preview_mp4(
            ctx,
            settings,
            mp4_path,
            framing="UPPER",
            resolution_y=360,
            frame_start=1,
            frame_end=3,
        )
        assert mp4_res["ok"] is True
        assert mp4_path.is_file() and mp4_path.stat().st_size > 1000, f"Invalid MP4 output: {mp4_res}"
        assert str(ctx.scene.render.engine) == orig_engine
        assert int(ctx.scene.render.resolution_y) == orig_res_y
        assert str(ctx.scene.render.image_settings.file_format) == orig_format
        assert ctx.scene.render.use_compositing is True, "use_compositing was not restored!"
        assert int(ctx.scene.frame_step) == 2, "frame_step was not restored!"
        assert ctx.scene.camera == orig_cam, "scene.camera was not restored!"
        assert cam_marker.camera == other_cam_obj, "Timeline camera marker binding was not restored!"
        assert not any(ob.name.startswith("_NeDO_TempPreviewCam") for ob in bpy.data.objects), "Temp camera leaked!"
        print(f"[PASS] 8. Studio camera & Workbench MP4 export ({mp4_path.stat().st_size:,} bytes) + compositor/step/markers/cam restored")

    # 9. v0.7.0 M1 Anatomical Tissue: defaults, L<->R mirror sync, auto_cage transfer, UI, export & E2E runner
    from types import SimpleNamespace
    from unittest import mock

    i18n_mod = importlib.import_module("blender_nedo.i18n")
    ui_mod = importlib.import_module("blender_nedo.ui")
    runner_mod = importlib.import_module("nedo_hybrid.runner")

    # 9a. Defaults & legacy enum order preservation
    assert settings.auto_cage_tissue_preset == "UNIFORM"
    assert settings.show_advanced_tissue is False
    assert [it[0] for it in i18n_mod.get_enum_items("tissue_preset", ctx)] == [
        "UNIFORM",
        "NATURAL_SOFT",
        "ANATOMICAL_LAYERED",
        "ATHLETIC_FIRM",
    ]
    assert [it[0] for it in i18n_mod.get_enum_items("execution_mode", ctx)] == [
        "GPUDOCK_DIRECT",
        "FOLDER_SYNC",
        "LOCAL_SOLVE",
    ]
    assert [it[0] for it in i18n_mod.get_enum_items("recess_mode", ctx)] == [
        "MONOTONIC_REMESH",
        "RADIAL_NORMAL",
        "FOOTPRINT_REMESH",
    ]
    assert [it[0] for it in i18n_mod.get_enum_items("ui_mode", ctx)] == ["EXPRESS", "EXPERT"]

    assert len(settings.soft_items) >= 2
    s0, s1 = settings.soft_items[0], settings.soft_items[1]
    assert s0.tissue_preset == "UNIFORM" and s1.tissue_preset == "UNIFORM"
    assert abs(float(s0.tissue_surface_softness) - 0.60) < 1e-6
    assert abs(float(s0.tissue_core_firmness) - 0.55) < 1e-6
    assert abs(float(s0.tissue_upper_support) - 0.35) < 1e-6

    # 9b. L<->R mirror sync of tissue_preset & 3 sliders (without clobbering sliders on preset switch)
    settings.soft_mirror_sync = True
    s0.tissue_preset = "ANATOMICAL_LAYERED"
    assert s1.tissue_preset == "ANATOMICAL_LAYERED", f"tissue_preset did not mirror: {s1.tissue_preset}"
    s0.tissue_surface_softness = 0.82
    s0.tissue_core_firmness = 0.71
    s0.tissue_upper_support = 0.48
    assert abs(float(s1.tissue_surface_softness) - 0.82) < 1e-5
    assert abs(float(s1.tissue_core_firmness) - 0.71) < 1e-5
    assert abs(float(s1.tissue_upper_support) - 0.48) < 1e-5
    s0.tissue_preset = "ATHLETIC_FIRM"
    assert s1.tissue_preset == "ATHLETIC_FIRM"
    assert abs(float(s0.tissue_surface_softness) - 0.82) < 1e-5, "Switching tissue_preset clobbered user sliders!"
    settings.soft_mirror_sync = False
    s1.tissue_preset = "NATURAL_SOFT"
    s1.tissue_surface_softness = 0.25
    assert s0.tissue_preset == "ATHLETIC_FIRM" and abs(float(s0.tissue_surface_softness) - 0.82) < 1e-5
    settings.soft_mirror_sync = True

    # 9c. API configure_soft_item, inspect_scene, get_status, and atomic validation
    cfg_res = api.configure_soft_item(
        0,
        tissue_preset="ANATOMICAL_LAYERED",
        tissue_surface_softness=0.68,
        tissue_core_firmness=0.62,
        tissue_upper_support=0.44,
        context=ctx,
    )
    assert cfg_res["ok"] is True and cfg_res["tissue_preset"] == "ANATOMICAL_LAYERED"
    assert s0.tissue_preset == "ANATOMICAL_LAYERED" and s1.tissue_preset == "ANATOMICAL_LAYERED"
    assert abs(float(s1.tissue_surface_softness) - 0.68) < 1e-5
    insp_t = api.inspect_scene(ctx)
    assert insp_t["soft_items"][0]["tissue_preset"] == "ANATOMICAL_LAYERED"
    assert abs(float(insp_t["soft_items"][0]["tissue_core_firmness"]) - 0.62) < 1e-3
    stat_t = api.get_status(ctx)
    assert stat_t["soft_items"][0]["tissue_preset"] == "ANATOMICAL_LAYERED"
    assert abs(float(stat_t["soft_items"][0]["tissue_upper_support"]) - 0.44) < 1e-3
    for bad_kw in ({"tissue_preset": "JELLO"}, {"tissue_surface_softness": 1.5}):
        try:
            api.configure_soft_item(0, context=ctx, **bad_kw)
            raise AssertionError(f"Expected ValueError for {bad_kw}")
        except ValueError:
            pass
    assert s0.tissue_preset == "ANATOMICAL_LAYERED" and abs(float(s0.tissue_surface_softness) - 0.68) < 1e-5

    # 9d. UI draw smoke across EXPRESS & EXPERT, ZH & EN, UNIFORM vs ANATOMICAL_LAYERED (+ collapsible sliders)
    class _LayoutRecorder:
        def __init__(
            self,
            props_seen: list[str],
            prop_enabled: dict[str, list[bool]] | None = None,
            labels_seen: list[str] | None = None,
            parent_enabled: bool = True,
        ):
            self._props_seen = props_seen
            self._prop_enabled = prop_enabled if prop_enabled is not None else {}
            self._labels_seen = labels_seen if labels_seen is not None else []
            self._parent_enabled = parent_enabled
            self.scale_x = 1.0
            self.scale_y = 1.0
            self.enabled = True
            self.alignment = "EXPAND"

        def _eff_enabled(self) -> bool:
            return bool(self._parent_enabled and self.enabled)

        def row(self, **_kw):
            return _LayoutRecorder(self._props_seen, self._prop_enabled, self._labels_seen, self._eff_enabled())

        def column(self, **_kw):
            return _LayoutRecorder(self._props_seen, self._prop_enabled, self._labels_seen, self._eff_enabled())

        def box(self):
            return _LayoutRecorder(self._props_seen, self._prop_enabled, self._labels_seen, self._eff_enabled())

        def split(self, **_kw):
            return _LayoutRecorder(self._props_seen, self._prop_enabled, self._labels_seen, self._eff_enabled())

        def prop(self, _data, prop_name: str, **_kw):
            name = str(prop_name)
            self._props_seen.append(name)
            self._prop_enabled.setdefault(name, []).append(self._eff_enabled())

        def prop_search(self, _data, prop_name: str, *_args, **_kw):
            name = str(prop_name)
            self._props_seen.append(name)
            self._prop_enabled.setdefault(name, []).append(self._eff_enabled())

        def label(self, **kw):
            txt = kw.get("text")
            if txt is not None:
                self._labels_seen.append(str(txt))

        def operator(self, *_args, **_kw):
            return mock.MagicMock()

        def separator(self, **_kw):
            pass

        def template_list(self, *_args, **_kw):
            pass

    settings.soft_active_index = 0
    for ui_mode in ("EXPRESS", "EXPERT"):
        settings.ui_mode = ui_mode
        for lang in ("ZH", "EN"):
            settings.ui_language = lang
            # Case A: UNIFORM -> no Advanced Tissue clutter
            s0.tissue_preset = "UNIFORM"
            settings.show_advanced_tissue = True
            seen_u: list[str] = []
            used_keys_u: list[str] = []
            with mock.patch.object(ui_mod, "tr", side_effect=lambda c, k: (used_keys_u.append(k), i18n_mod.tr(c, k))[1]):
                ui_mod.NEDO_PT_main.draw(SimpleNamespace(layout=_LayoutRecorder(seen_u)), ctx)
            assert "tissue_preset" in seen_u
            assert "show_advanced_tissue" not in seen_u
            assert "tissue_surface_softness" not in seen_u
            assert not (set(used_keys_u) - set(i18n_mod._STRINGS.keys()))

            # Case B: ANATOMICAL_LAYERED + show_advanced_tissue=False -> toggle visible, sliders collapsed
            s0.tissue_preset = "ANATOMICAL_LAYERED"
            settings.show_advanced_tissue = False
            seen_c: list[str] = []
            ui_mod.NEDO_PT_main.draw(SimpleNamespace(layout=_LayoutRecorder(seen_c)), ctx)
            assert "tissue_preset" in seen_c and "show_advanced_tissue" in seen_c
            assert "tissue_surface_softness" not in seen_c

            # Case C: ANATOMICAL_LAYERED + show_advanced_tissue=True -> all 3 sliders drawn
            settings.show_advanced_tissue = True
            seen_e: list[str] = []
            en_map_idle: dict[str, list[bool]] = {}
            labels_e: list[str] = []
            used_keys_e: list[str] = []
            with mock.patch.object(ui_mod, "tr", side_effect=lambda c, k: (used_keys_e.append(k), i18n_mod.tr(c, k))[1]):
                ui_mod.NEDO_PT_main.draw(SimpleNamespace(layout=_LayoutRecorder(seen_e, en_map_idle, labels_e)), ctx)
            for p_name in (
                "tissue_preset",
                "show_advanced_tissue",
                "tissue_surface_softness",
                "tissue_core_firmness",
                "tissue_upper_support",
            ):
                assert p_name in seen_e, f"Missing {p_name} in {ui_mode}/{lang}: {seen_e}"
            assert all(en_map_idle["tissue_preset"])
            assert all(en_map_idle["tissue_surface_softness"])
            if ui_mode == "EXPRESS":
                assert any(s0.cage_obj.name in lbl for lbl in labels_e), f"Active cage name missing in Express Card 2: {labels_e}"
            assert not (set(used_keys_e) - set(i18n_mod._STRINGS.keys()))

            # Case D: is_running=True disables tissue controls; out-of-range soft_active_index clamps cleanly in Express
            settings.is_running = True
            settings.soft_active_index = 99
            seen_run: list[str] = []
            en_map_run: dict[str, list[bool]] = {}
            labels_run: list[str] = []
            try:
                ui_mod.NEDO_PT_main.draw(SimpleNamespace(layout=_LayoutRecorder(seen_run, en_map_run, labels_run)), ctx)
            finally:
                settings.is_running = False
                settings.soft_active_index = 0
            if ui_mode == "EXPRESS":
                assert "tissue_preset" in seen_run and "auto_cage_tissue_preset" not in seen_run
                assert any(s1.cage_obj.name in lbl for lbl in labels_run), f"Clamped cage name missing: {labels_run}"
                assert en_map_run["tissue_preset"] == [False]
                assert en_map_run["tissue_surface_softness"] == [False]
                assert en_map_run["tissue_core_firmness"] == [False]
                assert en_map_run["tissue_upper_support"] == [False]
    settings.ui_mode = "EXPRESS"
    settings.ui_language = "EN"
    settings.show_advanced_tissue = False

    # 9e. auto_cage_tissue_preset transfer on auto_build_soft_cages, express_prepare, and api.setup_character
    settings.soft_items.clear()
    settings.auto_cage_tissue_preset = "NATURAL_SOFT"
    seen_empty: list[str] = []
    ui_mod.NEDO_PT_main.draw(SimpleNamespace(layout=_LayoutRecorder(seen_empty)), ctx)
    assert "auto_cage_tissue_preset" in seen_empty
    assert bpy.ops.nedo.auto_build_soft_cages() == {"FINISHED"}
    assert len(settings.soft_items) >= 2
    assert all(it.tissue_preset == "NATURAL_SOFT" for it in settings.soft_items)

    settings.soft_items.clear()
    settings.auto_cage_tissue_preset = "ANATOMICAL_LAYERED"
    assert bpy.ops.nedo.express_prepare() == {"FINISHED"}
    assert len(settings.soft_items) >= 2
    assert all(it.tissue_preset == "ANATOMICAL_LAYERED" for it in settings.soft_items)

    # Audit Major #2 regression: rebuilding existing cages MUST preserve manual UNIFORM even when auto_cage_tissue_preset == ANATOMICAL_LAYERED
    settings.soft_items[0].tissue_preset = "UNIFORM"
    assert all(it.tissue_preset == "UNIFORM" for it in settings.soft_items)
    assert settings.auto_cage_tissue_preset == "ANATOMICAL_LAYERED"
    assert bpy.ops.nedo.auto_build_soft_cages() == {"FINISHED"}
    assert all(it.tissue_preset == "UNIFORM" for it in settings.soft_items), (
        f"auto_build_soft_cages clobbered manual UNIFORM preset: {[it.tissue_preset for it in settings.soft_items]}"
    )
    assert bpy.ops.nedo.express_prepare() == {"FINISHED"}
    assert all(it.tissue_preset == "UNIFORM" for it in settings.soft_items), (
        f"express_prepare clobbered manual UNIFORM preset: {[it.tissue_preset for it in settings.soft_items]}"
    )
    api.build_soft_region(mode="BUST_AUTO", context=ctx)
    assert all(it.tissue_preset == "UNIFORM" for it in settings.soft_items), (
        f"api.build_soft_region() without explicit tissue_preset clobbered manual UNIFORM: {[it.tissue_preset for it in settings.soft_items]}"
    )

    # Audit Major #1 regression: multi-character identical-vgroup mirror isolation & ambiguous duplicate skip
    char_a = bpy.data.objects.new("CharA_Body", bpy.data.meshes.new("CharA_Mesh"))
    char_b = bpy.data.objects.new("CharB_Body", bpy.data.meshes.new("CharB_Mesh"))
    cage_a_l = bpy.data.objects.new("CharA_Bust_L", bpy.data.meshes.new("CharA_Bust_L_M"))
    cage_a_r = bpy.data.objects.new("CharA_Bust_R", bpy.data.meshes.new("CharA_Bust_R_M"))
    cage_b_l = bpy.data.objects.new("CharB_Bust_L", bpy.data.meshes.new("CharB_Bust_L_M"))
    cage_b_r = bpy.data.objects.new("CharB_Bust_R", bpy.data.meshes.new("CharB_Bust_R_M"))
    cage_b_r_dup = bpy.data.objects.new("CharB_Other_X", bpy.data.meshes.new("CharB_Other_X_M"))
    mc_objs = (char_a, char_b, cage_a_l, cage_a_r, cage_b_l, cage_b_r, cage_b_r_dup)
    for ob in mc_objs:
        ctx.scene.collection.objects.link(ob)
    base_count = len(settings.soft_items)
    settings.soft_mirror_sync = True
    try:
        for _ in range(4):
            settings.soft_items.add()
        ia_l = settings.soft_items[base_count + 0]
        ia_r = settings.soft_items[base_count + 1]
        ib_l = settings.soft_items[base_count + 2]
        ib_r = settings.soft_items[base_count + 3]
        ia_l.cage_obj, ia_l.target_body_obj, ia_l.target_vgroup = cage_a_l, char_a, "Bust.L"
        ia_r.cage_obj, ia_r.target_body_obj, ia_r.target_vgroup = cage_a_r, char_a, "Bust.R"
        ib_l.cage_obj, ib_l.target_body_obj, ib_l.target_vgroup = cage_b_l, char_b, "Bust.L"
        ib_r.cage_obj, ib_r.target_body_obj, ib_r.target_vgroup = cage_b_r, char_b, "Bust.R"
        ia_l.tissue_preset = "ATHLETIC_FIRM"
        ia_l.tissue_surface_softness = 0.22
        assert ia_r.tissue_preset == "ATHLETIC_FIRM" and abs(float(ia_r.tissue_surface_softness) - 0.22) < 1e-5
        assert ib_l.tissue_preset == "UNIFORM" and ib_r.tissue_preset == "UNIFORM", (
            f"Multi-character mirror leaked across bodies! B_L={ib_l.tissue_preset}, B_R={ib_r.tissue_preset}"
        )
        assert abs(float(ib_r.tissue_surface_softness) - 0.60) < 1e-5
        # Ambiguous duplicate vgroup match on same body (no cage-name opposite match) -> skipped cleanly
        settings.soft_items.add()
        ib_l = settings.soft_items[base_count + 2]
        ib_r = settings.soft_items[base_count + 3]
        ib_r_dup = settings.soft_items[base_count + 4]
        ib_l.cage_obj = None
        ib_r_dup.cage_obj, ib_r_dup.target_body_obj, ib_r_dup.target_vgroup = cage_b_r_dup, char_b, "Bust.R"
        ib_l.tissue_preset = "NATURAL_SOFT"
        assert ib_r.tissue_preset == "UNIFORM" and ib_r_dup.tissue_preset == "UNIFORM", (
            "Ambiguous duplicate opposite-side vgroup should be skipped!"
        )
    finally:
        while len(settings.soft_items) > base_count:
            settings.soft_items.remove(len(settings.soft_items) - 1)
        for ob in mc_objs:
            bpy.data.objects.remove(ob, do_unlink=True)

    # setup_character atomic validation & tissue kwargs passthrough
    prev_soft_n = len(settings.soft_items)
    try:
        api.setup_character(body_name=body_obj.name, cloth_names=[], soft_mode="BUST_AUTO", tissue_preset="INVALID", context=ctx)
        raise AssertionError("Expected ValueError on invalid setup_character tissue_preset")
    except ValueError:
        pass
    assert len(settings.soft_items) == prev_soft_n

    setup_t = api.setup_character(
        body_name=body_obj.name,
        cloth_names=[],
        soft_mode="BUST_AUTO",
        young_kpa=12.0,
        tissue_preset="ANATOMICAL_LAYERED",
        tissue_surface_softness=0.68,
        tissue_core_firmness=0.62,
        tissue_upper_support=0.44,
        context=ctx,
    )
    assert setup_t["ok"] is True
    assert all(it.tissue_preset == "ANATOMICAL_LAYERED" for it in settings.soft_items)
    assert all(abs(float(it.tissue_surface_softness) - 0.68) < 1e-5 for it in settings.soft_items)

    # 9f. export_v070_soft_fields: defaults, clamping, boneless fallback, and right-handed tilted spine bl_to_nedo
    bare_t = exporter.export_v070_soft_fields(SimpleNamespace(), body_obj=None)
    assert bare_t == {
        "tissue_preset": "UNIFORM",
        "tissue_surface_softness": 0.60,
        "tissue_core_firmness": 0.55,
        "tissue_upper_support": 0.35,
        "tissue_up_axis": [0.0, 1.0, 0.0],
    }
    clamped_t = exporter.export_v070_soft_fields(
        SimpleNamespace(tissue_preset="natural_soft", tissue_surface_softness=-0.2, tissue_core_firmness=1.8, tissue_upper_support=None)
    )
    assert clamped_t["tissue_preset"] == "NATURAL_SOFT"
    assert clamped_t["tissue_surface_softness"] == 0.0 and clamped_t["tissue_core_firmness"] == 1.0
    assert clamped_t["tissue_upper_support"] == 0.35

    tilt_arm_data = bpy.data.armatures.new("Tilt_RigData")
    tilt_arm = bpy.data.objects.new("Tilt_Rig", tilt_arm_data)
    ctx.scene.collection.objects.link(tilt_arm)
    ctx.view_layer.objects.active = tilt_arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = tilt_arm_data.edit_bones.new("spine_03")
    eb.head = (0.0, 0.0, 0.0)
    eb.tail = (0.0, -0.5, float(np.sqrt(3.0) / 2.0))  # 30 deg forward lean in Blender Z-up
    bpy.ops.object.mode_set(mode="OBJECT")
    tilt_mesh = bpy.data.meshes.new("Tilt_BodyMesh")
    tilt_body = bpy.data.objects.new("Tilt_Body", tilt_mesh)
    ctx.scene.collection.objects.link(tilt_body)
    tilt_mod = tilt_body.modifiers.new("Armature", "ARMATURE")
    tilt_mod.object = tilt_arm
    ctx.view_layer.update()
    tilt_fields = exporter.export_v070_soft_fields(SimpleNamespace(tissue_preset="ANATOMICAL_LAYERED"), body_obj=tilt_body)
    # Right-handed bl_to_nedo(0, -0.5, sqrt(3)/2) = (0, sqrt(3)/2, +0.5)
    expected_up = np.array([0.0, np.sqrt(3.0) / 2.0, 0.5], dtype=np.float64)
    actual_up = np.array(tilt_fields["tissue_up_axis"], dtype=np.float64)
    assert abs(float(np.linalg.norm(actual_up)) - 1.0) < 1e-6
    assert float(np.max(np.abs(actual_up - expected_up))) < 1e-5, f"Wrong right-handed up_axis: {actual_up} vs {expected_up}"

    # Audit Minor #5 regression: posed start-frame spine direction via evaluated depsgraph overrides rest pose!
    posed_arm_data = bpy.data.armatures.new("Posed_RigData")
    posed_arm = bpy.data.objects.new("Posed_Rig", posed_arm_data)
    ctx.scene.collection.objects.link(posed_arm)
    ctx.view_layer.objects.active = posed_arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb_p = posed_arm_data.edit_bones.new("spine_03")
    eb_p.head = (0.0, 0.0, 0.0)
    eb_p.tail = (0.0, 0.0, 1.0)  # Vertical rest pose (+Z in Blender -> +Y in NeDO)
    bpy.ops.object.mode_set(mode="OBJECT")
    posed_mesh = bpy.data.meshes.new("Posed_BodyMesh")
    posed_body = bpy.data.objects.new("Posed_Body", posed_mesh)
    ctx.scene.collection.objects.link(posed_body)
    posed_mod = posed_body.modifiers.new("Armature", "ARMATURE")
    posed_mod.object = posed_arm
    pbone = posed_arm.pose.bones["spine_03"]
    pbone.rotation_mode = "XYZ"
    # Keyframe frame 1 upright, frame 2 tilted 45 deg forward (local X +45 deg tilts +Z toward -Y in Blender)
    ctx.scene.frame_set(1)
    pbone.rotation_euler = (0.0, 0.0, 0.0)
    pbone.keyframe_insert("rotation_euler", frame=1)
    ctx.scene.frame_set(2)
    pbone.rotation_euler = (float(np.deg2rad(45.0)), 0.0, 0.0)
    pbone.keyframe_insert("rotation_euler", frame=2)
    ctx.scene.frame_set(2)
    ctx.view_layer.update()
    dg_f2 = ctx.evaluated_depsgraph_get()
    posed_fields = exporter.export_v070_soft_fields(
        SimpleNamespace(tissue_preset="ANATOMICAL_LAYERED"), body_obj=posed_body, depsgraph=dg_f2
    )
    ev_pbone = posed_arm.evaluated_get(dg_f2).pose.bones["spine_03"]
    ev_mw = posed_arm.evaluated_get(dg_f2).matrix_world
    ev_bl = np.array(ev_mw @ ev_pbone.tail - ev_mw @ ev_pbone.head, dtype=np.float32)
    exp_posed_up = exporter.bl_to_nedo(ev_bl).astype(np.float64)
    exp_posed_up /= float(np.linalg.norm(exp_posed_up))
    act_posed_up = np.array(posed_fields["tissue_up_axis"], dtype=np.float64)
    assert abs(float(act_posed_up[2])) > 0.5, f"Posed spine tilt was ignored (still upright rest): {act_posed_up}"
    assert float(np.max(np.abs(act_posed_up - exp_posed_up))) < 1e-5, f"Posed up_axis mismatch: {act_posed_up} vs {exp_posed_up}"
    ctx.scene.frame_set(1)
    bpy.data.objects.remove(posed_body, do_unlink=True)
    bpy.data.objects.remove(posed_arm, do_unlink=True)
    bpy.data.objects.remove(tilt_body, do_unlink=True)
    bpy.data.objects.remove(tilt_arm, do_unlink=True)

    # M15 (M1-Major-2 residual): initializing a newly built opposite-side cage (Bust.R) with auto_cage_tissue_preset
    # MUST NOT mirror-overwrite an existing opposite cage's (Bust.L) manual UNIFORM preset!
    ops_mod = importlib.import_module("blender_nedo.operators")
    assert len(settings.soft_items) >= 2
    orig_mirror_flag = bool(settings.soft_mirror_sync)
    orig_auto_tissue = str(settings.auto_cage_tissue_preset)
    try:
        settings.soft_mirror_sync = True
        settings.auto_cage_tissue_preset = "ANATOMICAL_LAYERED"
        # Manually set both to UNIFORM first, then simulate Bust.R being genuinely newly created while Bust.L existed
        settings.soft_items[0].tissue_preset = "UNIFORM"
        assert settings.soft_items[1].tissue_preset == "UNIFORM", "Deliberate user edit should still mirror!"
        cage_l_name = settings.soft_items[0].cage_obj.name
        cage_r_name = settings.soft_items[1].cage_obj.name
        ops_mod._apply_auto_cage_tissue_preset(
            settings,
            cages=[{"name": cage_r_name}],
            prev_cages={cage_l_name},
        )
        assert settings.soft_items[1].tissue_preset == "ANATOMICAL_LAYERED", "New Bust.R did not receive auto preset!"
        assert settings.soft_items[0].tissue_preset == "UNIFORM", (
            f"M15 regression: initializing Bust.R overwrote existing Bust.L preset to {settings.soft_items[0].tissue_preset!r}!"
        )
        # Also verify api.build_soft_region path (rebuilding missing Bust_R while Bust_L exists in prev_cages
        # MUST NOT mirror-overwrite Bust_L's manual UNIFORM preset, and mirror MUST still work on later user edits!)
        settings.soft_items.remove(1)
        assert len(settings.soft_items) == 1 and settings.soft_items[0].tissue_preset == "UNIFORM"
        prev_rebuild_proxy = bool(settings.auto_cage_rebuild_proxy)
        try:
            settings.auto_cage_rebuild_proxy = False
            r_res = api.build_soft_region(
                mode="BUST_AUTO",
                context=ctx,
            )
        finally:
            settings.auto_cage_rebuild_proxy = prev_rebuild_proxy
        assert r_res["ok"] is True and len(settings.soft_items) == 2
        l_item = next(it for it in settings.soft_items if it.cage_obj is not None and it.cage_obj.name.endswith("_L"))
        r_item = next(it for it in settings.soft_items if it.cage_obj is not None and it.cage_obj.name.endswith("_R"))
        assert r_item.tissue_preset == "ANATOMICAL_LAYERED"
        assert l_item.tissue_preset == "UNIFORM", (
            f"M15 api regression: build_soft_region for Bust.R overwrote Bust.L to {l_item.tissue_preset!r}!"
        )
        # Confirm deliberate user edit STILL mirrors normally after programmatic init finishes!
        r_item.tissue_preset = "ATHLETIC_FIRM"
        assert l_item.tissue_preset == "ATHLETIC_FIRM", "Normal user L/R mirror broke after suspend!"
    finally:
        settings.soft_mirror_sync = orig_mirror_flag
        settings.auto_cage_tissue_preset = orig_auto_tissue
        for it in settings.soft_items:
            it.tissue_preset = "ANATOMICAL_LAYERED"
            it.tissue_surface_softness = 0.68
            it.tissue_core_firmness = 0.62
            it.tissue_upper_support = 0.44

    # 9g. Full export_job_bundle() -> nedo_hybrid.runner.run_job_dir(..., mock_solve=True) E2E with ANATOMICAL_LAYERED
    settings.frame_start = 1
    settings.frame_end = 3
    with tempfile.TemporaryDirectory(prefix="nedo_m1_tissue_e2e_") as tissue_tmp:
        sync_root = Path(tissue_tmp)
        job_id, inbox_job_dir = exporter.export_job_bundle(ctx, settings, sync_root)
        with np.load(inbox_job_dir / "job.npz", allow_pickle=False) as npz:
            cfg_exported = json.loads(bytes(npz["config_json"].tolist()).decode("utf-8"))
        assert len(cfg_exported["softs"]) >= 2
        for s_cfg in cfg_exported["softs"]:
            assert s_cfg["tissue_preset"] == "ANATOMICAL_LAYERED"
            assert abs(float(s_cfg["tissue_surface_softness"]) - 0.68) < 1e-5
            assert abs(float(s_cfg["tissue_core_firmness"]) - 0.62) < 1e-5
            assert abs(float(s_cfg["tissue_upper_support"]) - 0.44) < 1e-5
            up_v = np.array(s_cfg["tissue_up_axis"], dtype=np.float64)
            assert up_v.shape == (3,) and abs(float(np.linalg.norm(up_v)) - 1.0) < 1e-6
            assert up_v[1] > 0.8, f"Expected upright NeDO +Y spine axis, got {up_v}"

        outbox_job_dir = sync_root / "outbox" / job_id
        runner_mod.run_job_dir(inbox_job_dir, outbox_job_dir, mock_solve=True)
        assert (outbox_job_dir / "done.flag").is_file()
        metrics = json.loads((outbox_job_dir / "metrics.json").read_text(encoding="utf-8"))
        tf_metrics = metrics.get("tissue_fields") or {}
        assert len(tf_metrics) == len(cfg_exported["softs"]), f"Missing tissue_fields in metrics: {metrics}"
        for idx_s, summary in tf_metrics.items():
            assert summary["preset"] == "ANATOMICAL_LAYERED", f"Bad preset for soft {idx_s}: {summary}"
            assert abs(float(summary["vol_mean_scale"]) - 1.0) < 1e-3, f"Volume mean not normalized: {summary}"
            assert float(summary["max_adj_ratio"]) <= 1.8001, f"Adjacent jump exceeded cap: {summary}"
            assert float(summary["min_scale"]) < float(summary["max_scale"]), f"Field not heterogeneous: {summary}"
            assert 920.0 <= float(summary["min_density"]) <= float(summary["max_density"]) <= 1060.0
    print("[PASS] 9. M1 Anatomical Tissue: defaults, L/R mirror, API, UI draw (ZH/EN), spine up_axis, export & runner E2E")

    print("ALL_EXPRESS_AND_FIXES_PASSED")


if __name__ == "__main__":
    main()
