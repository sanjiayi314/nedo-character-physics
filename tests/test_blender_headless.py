# SPDX-License-Identifier: Apache-2.0
"""Comprehensive headless Blender 5.4 integration test for blender_nedo + nedo_hybrid.

Run with or without --factory-startup:
    blender --background --factory-startup --python-exit-code 1 \
        --python tests/test_blender_headless.py
    blender --background --python-exit-code 1 \
        --python tests/test_blender_headless.py
"""

from __future__ import annotations

import importlib
import math
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import time
from types import SimpleNamespace

try:
    import bmesh
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
except ImportError:
    import pytest

    pytest.importorskip("bpy")
    raise
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _resolve_blender_nedo_package() -> tuple[object, bool]:
    """Return (package_module, already_registered_by_blender)."""
    already_registered = hasattr(bpy.types.Scene, "nedo_settings")
    if already_registered:
        for mod_name, mod in list(sys.modules.items()):
            if mod is not None and (
                mod_name == "blender_nedo" or mod_name.endswith(".blender_nedo")
            ):
                return mod, True
    import blender_nedo

    return blender_nedo, already_registered


def _write_dummy_pc2(path: Path, frames_xyz: np.ndarray) -> None:
    arr = np.ascontiguousarray(frames_xyz, dtype="<f4")
    t_cnt, n_pts, _ = arr.shape
    header = struct.pack("<12siiffi", b"POINTCACHE2\x00", 1, n_pts, 0.0, 1.0, t_cnt)
    with open(path, "wb") as f:
        f.write(header)
        f.write(arr.tobytes())


def _eval_local_and_world(obj: bpy.types.Object, frame: int) -> tuple[np.ndarray, np.ndarray]:
    bpy.context.scene.frame_set(frame)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    eval_mesh = eval_obj.to_mesh()
    try:
        nv = len(eval_mesh.vertices)
        buf = np.empty(nv * 3, dtype=np.float32)
        eval_mesh.vertices.foreach_get("co", buf)
        local = buf.reshape((nv, 3)).copy()
        mat = np.array(eval_obj.matrix_world, dtype=np.float64)
        world = (local.astype(np.float64) @ mat[:3, :3].T + mat[:3, 3]).astype(np.float32)
        return local, world
    finally:
        eval_obj.to_mesh_clear()


def _build_test_scene(tmp_dir: Path):
    """Build a 1.65m animated humanoid body (with post-Armature SOLIDIFY outline),
    soft cage, and cloth cape with SOLIDIFY + pre-existing bogus cache."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    scene = bpy.context.scene
    scene.render.fps = 30
    scene.render.fps_base = 1.0
    frame_start = 10
    frame_end = 15
    scene.frame_start = frame_start
    scene.frame_end = frame_end
    scene.frame_set(frame_start)

    # 1. Animated root Armature with Root + Chest bones (BOTH object transform AND pose animation)
    arm_data = bpy.data.armatures.new("Test_Armature")
    arm_obj = bpy.data.objects.new("Test_Armature", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    b_root = arm_data.edit_bones.new("Root")
    b_root.head = (0.0, 0.0, 0.0)
    b_root.tail = (0.0, 0.0, 0.90)
    b_chest = arm_data.edit_bones.new("Chest")
    b_chest.head = (0.0, 0.0, 0.90)
    b_chest.tail = (0.0, 0.0, 1.65)
    b_chest.parent = b_root
    bpy.ops.object.mode_set(mode="OBJECT")

    # Root object translation + rotation (tests matrix_world inverse roundtrip!)
    arm_obj.location = (0.0, 0.0, 0.0)
    arm_obj.rotation_euler = (0.0, 0.0, 0.0)
    arm_obj.keyframe_insert("location", frame=frame_start)
    arm_obj.keyframe_insert("rotation_euler", frame=frame_start)

    arm_obj.location = (0.35, -0.15, 0.08)
    arm_obj.rotation_euler = (0.0, 0.0, math.radians(25.0))
    arm_obj.keyframe_insert("location", frame=frame_end)
    arm_obj.keyframe_insert("rotation_euler", frame=frame_end)

    # Pose bone animation on Chest (tests armature deformation!)
    pb_chest = arm_obj.pose.bones["Chest"]
    pb_chest.rotation_mode = "XYZ"
    pb_chest.rotation_euler = (0.0, 0.0, 0.0)
    pb_chest.keyframe_insert("rotation_euler", frame=frame_start)
    pb_chest.rotation_euler = (math.radians(12.0), math.radians(-6.0), 0.0)
    pb_chest.keyframe_insert("rotation_euler", frame=frame_end)

    # 2. Manifold 1.65m Body mesh (0.36 x 0.24 x 1.65 m, Z in [0.0, 1.65])
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=10, use_grid_fill=True)
    for v in bm.verts:
        v.co.x *= 0.36
        v.co.y *= 0.24
        v.co.z = (v.co.z + 0.5) * 1.65
    body_mesh = bpy.data.meshes.new("Test_Body_Mesh")
    bm.to_mesh(body_mesh)
    bm.free()

    body_obj = bpy.data.objects.new("Test_Body", body_mesh)
    bpy.context.collection.objects.link(body_obj)
    body_obj.parent = arm_obj

    vg_root = body_obj.vertex_groups.new(name="Root")
    vg_chest = body_obj.vertex_groups.new(name="Chest")
    vg_soft = body_obj.vertex_groups.new(name="Soft_Chest")
    vg_recess = body_obj.vertex_groups.new(name="Recess_Chest")

    soft_indices: list[int] = []
    outside_indices: list[int] = []
    for idx, v in enumerate(body_mesh.vertices):
        if v.co.z < 0.85:
            vg_root.add([idx], 1.0, "REPLACE")
        elif v.co.z > 0.95:
            vg_chest.add([idx], 1.0, "REPLACE")
        else:
            t = (v.co.z - 0.85) / 0.10
            vg_root.add([idx], 1.0 - t, "REPLACE")
            vg_chest.add([idx], t, "REPLACE")

        # Broad recess region across the entire soft-cage footprint so Pin_Chest stays
        # >= 3.5 mm outside the recessed proxy wall across all cage vertices (P0-3).
        if v.co.y < -0.119 and abs(v.co.x) <= 0.15 and 0.94 <= v.co.z <= 1.46:
            vg_recess.add([idx], 1.0, "REPLACE")

        # Front chest soft patch at y = -0.12, |x| <= 0.075, z in [1.04, 1.36]
        if v.co.y < -0.119 and abs(v.co.x) <= 0.075 and 1.04 <= v.co.z <= 1.36:
            vg_soft.add([idx], 1.0, "REPLACE")
            soft_indices.append(idx)
        else:
            outside_indices.append(idx)

    assert len(soft_indices) >= 6, f"Expected >=6 soft vertices, got {len(soft_indices)}"
    assert len(outside_indices) >= 100, f"Expected >=100 outside vertices, got {len(outside_indices)}"

    # Add shape keys to test preflight shape-key warning
    body_obj.shape_key_add(name="Basis", from_mix=False)
    sk_smile = body_obj.shape_key_add(name="Smile", from_mix=False)
    sk_smile.value = 0.0

    arm_mod_body = body_obj.modifiers.new("Armature", "ARMATURE")
    arm_mod_body.object = arm_obj

    # P0-A regression: post-ARMATURE SOLIDIFY on body_obj (simulating mmd_tools outline!).
    # Both proxy_collider and exporter MUST disable it identically so SURFACE_DEFORM never breaks.
    body_solidify = body_obj.modifiers.new("Body_Solidify", "SOLIDIFY")
    body_solidify.thickness = 0.004
    body_solidify.show_viewport = True
    body_solidify.show_render = True

    # 3. Closed manifold Soft-Body Cage enclosing ALL Soft_Chest vertices with margin
    #    Front chest is at y=-0.120; recessed proxy chest is at y=-0.105 across |x|<=0.15, z in [0.94,1.46];
    #    cage spans y in [-0.170, -0.109] (back wall 4.0mm > 3.5mm outside recessed proxy!),
    #    x in [-0.10, 0.10], z in [1.00, 1.40].
    bm_cage = bmesh.new()
    bmesh.ops.create_cube(bm_cage, size=1.0)
    bmesh.ops.subdivide_edges(bm_cage, edges=list(bm_cage.edges), cuts=1, use_grid_fill=True)
    for v in bm_cage.verts:
        v.co.x = v.co.x * 0.20  # [-0.10, 0.10]
        v.co.y = -0.1395 + v.co.y * 0.061  # [-0.170, -0.109]
        v.co.z = 1.20 + v.co.z * 0.40  # [1.00, 1.40]
    cage_mesh = bpy.data.meshes.new("Test_Soft_Cage_Mesh")
    bm_cage.to_mesh(cage_mesh)
    bm_cage.free()

    cage_obj = bpy.data.objects.new("Test_Soft_Cage", cage_mesh)
    bpy.context.collection.objects.link(cage_obj)
    vg_pin_cage = cage_obj.vertex_groups.new(name="Pin_Chest")
    pin_cage_verts = [i for i, v in enumerate(cage_mesh.vertices) if v.co.y >= -0.110]
    assert len(pin_cage_verts) >= 4
    vg_pin_cage.add(pin_cage_verts, 1.0, "REPLACE")

    # 4. Cloth Cape draped behind torso + pre-existing NeDO_Cloth_Cache + SOLIDIFY (P1-7 test!)
    bm_cloth = bmesh.new()
    bmesh.ops.create_grid(bm_cloth, x_segments=5, y_segments=5, size=0.5)
    for v in bm_cloth.verts:
        gx = v.co.x
        gy = v.co.y
        v.co.x = gx * 0.40
        v.co.y = 0.165
        v.co.z = 1.075 + gy * 0.75
    cloth_mesh = bpy.data.meshes.new("Test_Cloth_Cape_Mesh")
    bm_cloth.to_mesh(cloth_mesh)
    bm_cloth.free()

    cloth_obj = bpy.data.objects.new("Test_Cloth_Cape", cloth_mesh)
    bpy.context.collection.objects.link(cloth_obj)
    cloth_obj.parent = arm_obj

    vg_cloth_chest = cloth_obj.vertex_groups.new(name="Chest")
    vg_cloth_chest.add(list(range(len(cloth_mesh.vertices))), 1.0, "REPLACE")
    vg_cloth_pin = cloth_obj.vertex_groups.new(name="Pin_Cape")
    pin_cloth_verts = [i for i, v in enumerate(cloth_mesh.vertices) if v.co.z >= 1.44]
    assert len(pin_cloth_verts) >= 2
    vg_cloth_pin.add(pin_cloth_verts, 1.0, "REPLACE")

    arm_mod_cloth = cloth_obj.modifiers.new("Armature", "ARMATURE")
    arm_mod_cloth.object = arm_obj

    # Pre-existing bogus NeDO_Cloth_Cache shifting Z by +5.0m (MUST be ignored on export!)
    num_frames = frame_end - frame_start + 1
    orig_cloth_co = np.array([tuple(v.co) for v in cloth_mesh.vertices], dtype=np.float32)
    bogus_frames = np.broadcast_to(orig_cloth_co[None, :, :], (num_frames, len(orig_cloth_co), 3)).copy()
    bogus_frames[:, :, 2] += 5.0
    bogus_pc2 = tmp_dir / "bogus_old_cloth.pc2"
    _write_dummy_pc2(bogus_pc2, bogus_frames)

    old_cache = cloth_obj.modifiers.new("NeDO_Cloth_Cache", "MESH_CACHE")
    old_cache.cache_format = "PC2"
    old_cache.filepath = str(bogus_pc2)
    old_cache.deform_mode = "OVERWRITE"
    old_cache.frame_start = float(frame_start)
    old_cache.show_viewport = True
    old_cache.show_render = True

    # Post-Armature SOLIDIFY modifier (doubles vertex count when active; MUST be disabled & restored!)
    solidify = cloth_obj.modifiers.new("Solidify", "SOLIDIFY")
    solidify.thickness = 0.01
    solidify.show_viewport = True
    solidify.show_render = True

    bpy.context.view_layer.update()
    return {
        "arm_obj": arm_obj,
        "body_obj": body_obj,
        "cage_obj": cage_obj,
        "cloth_obj": cloth_obj,
        "soft_indices": np.array(soft_indices, dtype=np.int64),
        "outside_indices": np.array(outside_indices, dtype=np.int64),
        "frame_start": frame_start,
        "frame_end": frame_end,
    }


def main() -> None:
    ext_pkg, already_registered = _resolve_blender_nedo_package()
    pkg_name = ext_pkg.__name__

    exporter_mod = importlib.import_module(f"{pkg_name}.exporter")
    importer_mod = importlib.import_module(f"{pkg_name}.importer")
    props_mod = importlib.import_module(f"{pkg_name}.properties")
    proxy_mod = importlib.import_module(f"{pkg_name}.proxy_collider")
    ops_mod = importlib.import_module(f"{pkg_name}.operators")
    gpudock_client_mod = importlib.import_module(f"{pkg_name}.gpudock_client")
    soft_builder_mod = importlib.import_module(f"{pkg_name}.soft_cage_builder")

    export_job_bundle = exporter_mod.export_job_bundle
    run_preflight_checks = exporter_mod.run_preflight_checks
    verify_manifest = exporter_mod.verify_manifest
    clear_nedo_caches = importer_mod.clear_nedo_caches
    import_job_result = importer_mod.import_job_result
    read_pc2 = importer_mod.read_pc2
    NedoAddonPreferences = props_mod.NedoAddonPreferences
    NedoClothItem = props_mod.NedoClothItem
    NedoSceneSettings = props_mod.NedoSceneSettings
    create_watertight_proxy = proxy_mod.create_watertight_proxy
    inspect_mesh_manifold = proxy_mod.inspect_mesh_manifold

    from nedo_hybrid.runner import run_job_dir

    # 1. Register blender_nedo cleanly if not already enabled by Blender's user_default repo
    if not already_registered:
        ext_pkg.register()

    try:
        scene = bpy.context.scene
        assert hasattr(scene, "nedo_settings"), "Scene.nedo_settings not registered!"
        settings = scene.nedo_settings

        # Verify P1-5: NO per-garment friction on NedoClothItem
        assert "friction" not in NedoClothItem.bl_rna.properties, (
            "P1-5 violation: NedoClothItem must NOT expose per-garment friction!"
        )
        # Verify security: api_token lives ONLY in AddonPreferences, NEVER in Scene
        assert "api_token" in NedoAddonPreferences.bl_rna.properties
        assert "api_token" not in NedoSceneSettings.bl_rna.properties
        assert "gpudock_gpu_order" in NedoAddonPreferences.bl_rna.properties
        assert settings.execution_mode == "LOCAL_SOLVE"
        assert settings.ui_mode == "EXPRESS"
        assert settings.recess_mode == "MONOTONIC_REMESH"
        assert settings.auto_cage_region == "BUST_AUTO"
        assert settings.auto_cage_preset == "MEDIUM_8KPA"
        assert settings.auto_cage_young_kpa == 8.0
        assert settings.show_advanced_setup is False
        assert settings.show_advanced_solver is False
        # Verify real-time ZH / EN UI language toggle & bilingual enum items
        i18n_mod = importlib.import_module(f"{pkg_name}.i18n")
        settings.ui_language = "ZH"
        assert i18n_mod.tr(bpy.context, "btn_auto_build") == "一键生成软体笼与碰撞体"
        assert i18n_mod.get_enum_items("auto_cage_region", bpy.context)[0][1].startswith("胸部")
        settings.ui_language = "EN"
        assert i18n_mod.tr(bpy.context, "btn_auto_build") == "Auto-Build Soft Cages & Proxy"
        assert i18n_mod.get_enum_items("auto_cage_region", bpy.context)[0][1].startswith("Bust")
        settings.ui_language = "ZH"
        assert settings.normalization_mode == "DUAL_DOMAIN"
        assert settings.iterations == 30
        # Verify P0-2 min=30 clamp on iterations
        settings.iterations = 10
        assert settings.iterations == 30, f"Expected min=30 clamp, got {settings.iterations}"
        assert settings.substeps == 5
        assert abs(settings.pre_roll_seconds - 0.6) < 1e-6
        assert abs(settings.global_friction - 0.6) < 1e-6
        assert abs(settings.global_poisson - 0.42) < 1e-6
        assert abs(settings.body_contact_radius - 0.002) < 1e-6
        assert abs(settings.cloth_contact_radius - 0.0015) < 1e-6
        print(
            f"[PASS] 1. Extension registration & property schema checks "
            f"(pkg={pkg_name}, pre_enabled={already_registered})"
        )

        with tempfile.TemporaryDirectory(prefix="nedo_headless_test_") as tmp_str:
            tmp_dir = Path(tmp_str)
            sync_dir = tmp_dir / "sync"
            cache_dir = tmp_dir / "local_cache"

            # 2. Build animated 1.65m test scene (including Body_Solidify on body_obj!)
            scene_objs = _build_test_scene(tmp_dir)
            arm_obj = scene_objs["arm_obj"]
            body_obj = scene_objs["body_obj"]
            cage_obj = scene_objs["cage_obj"]
            cloth_obj = scene_objs["cloth_obj"]
            soft_indices = scene_objs["soft_indices"]
            outside_indices = scene_objs["outside_indices"]
            frame_start = scene_objs["frame_start"]
            frame_end = scene_objs["frame_end"]
            num_frames = frame_end - frame_start + 1

            settings.sync_dir = str(sync_dir)
            settings.cache_dir = str(cache_dir)
            settings.frame_start = frame_start
            settings.frame_end = frame_end
            settings.body_object = body_obj
            settings.proxy_voxel_size = 0.025
            settings.recess_vgroup = "Recess_Chest"
            settings.recess_depth = 0.015

            settings.cloth_items.clear()
            c_item = settings.cloth_items.add()
            c_item.obj = cloth_obj
            c_item.preset = "SPANDEX"
            c_item.pin_vgroup = "Pin_Cape"

            settings.soft_items.clear()
            s_item = settings.soft_items.add()
            s_item.cage_obj = cage_obj
            s_item.target_body_obj = body_obj
            s_item.target_vgroup = "Soft_Chest"
            s_item.pin_vgroup = "Pin_Chest"
            s_item.preset = "SOFT_4KPA"

            # Record original uncached base body local coords (with Body_Solidify disabled)
            mid_frame = (frame_start + frame_end) // 2
            check_frames = [frame_start, mid_frame, frame_end]
            body_obj.modifiers["Body_Solidify"].show_viewport = False
            try:
                orig_body_local = {fr: _eval_local_and_world(body_obj, fr)[0] for fr in check_frames}
            finally:
                body_obj.modifiers["Body_Solidify"].show_viewport = True

            # 3. Watertight Proxy Collider creation WITH active Body_Solidify on body_obj (P0-A!)
            proxy_obj = create_watertight_proxy(
                bpy.context,
                body_obj,
                voxel_size=0.025,
                recess_vgroup="Recess_Chest",
                recess_depth=0.015,
                rest_frame=frame_start,
            )
            settings.proxy_collider = proxy_obj

            # Verify Body_Solidify was faithfully restored after proxy creation
            assert body_obj.modifiers["Body_Solidify"].show_viewport is True
            assert body_obj.modifiers["Body_Solidify"].show_render is True

            b_edges, nm_edges, f_cnt = inspect_mesh_manifold(proxy_obj.data)
            assert f_cnt > 0 and b_edges == 0 and nm_edges == 0, (
                f"Proxy not watertight: faces={f_cnt}, boundary={b_edges}, non_manifold={nm_edges}"
            )
            sd_mod = proxy_obj.modifiers.get("NeDO_SurfaceDeform")
            assert sd_mod is not None and sd_mod.is_bound, "Proxy SURFACE_DEFORM not bound!"
            print(
                f"[PASS] 2. Watertight proxy created with active Body_Solidify "
                f"(faces={f_cnt}, boundary=0, SURFACE_DEFORM bound)"
            )

            # 4. Pre-Flight checks (positive + all negative checks)
            ok, errors, warnings = run_preflight_checks(bpy.context, settings)
            assert ok and not errors, f"Expected preflight OK, got errors={errors}"
            assert any("shape keys" in w.lower() for w in warnings), (
                f"Expected shape-key warning, got {warnings}"
            )

            # Negative 4a: 12.5x MMD scale error
            arm_obj.scale = (12.5, 12.5, 12.5)
            bpy.context.view_layer.update()
            ok_bad_scale, errs_scale, _ = run_preflight_checks(bpy.context, settings)
            arm_obj.scale = (1.0, 1.0, 1.0)
            bpy.context.view_layer.update()
            assert not ok_bad_scale and any("mmd_tools" in e for e in errs_scale), (
                f"Expected MMD scale height failure, got ok={ok_bad_scale}, errors={errs_scale}"
            )

            # Negative 4b: iterations < 30 (P0-2 enforcement)
            low_iter_settings = SimpleNamespace(
                frame_start=settings.frame_start,
                frame_end=settings.frame_end,
                body_contact_radius=settings.body_contact_radius,
                cloth_contact_radius=settings.cloth_contact_radius,
                iterations=15,
                cloth_items=settings.cloth_items,
                soft_items=settings.soft_items,
                proxy_collider=settings.proxy_collider,
                body_object=settings.body_object,
            )
            ok_iter, errs_iter, _ = run_preflight_checks(bpy.context, low_iter_settings)
            assert not ok_iter and any("30" in e for e in errs_iter), (
                f"Expected iterations<30 error, got ok={ok_iter}, errors={errs_iter}"
            )

            # Negative 4c: unbound SURFACE_DEFORM on proxy collider (P0-A)
            extra_sd = proxy_obj.modifiers.new("Unbound_SD", "SURFACE_DEFORM")
            extra_sd.target = body_obj
            ok_sd, errs_sd, _ = run_preflight_checks(bpy.context, settings)
            proxy_obj.modifiers.remove(extra_sd)
            assert not ok_sd and any("unbound" in e.lower() for e in errs_sd), (
                f"Expected unbound SURFACE_DEFORM error, got ok={ok_sd}, errors={errs_sd}"
            )

            # Negative 4c-2: proxy SURFACE_DEFORM target != settings.body_object (P1-C)
            settings.body_object = cage_obj
            ok_sd_mismatch, errs_sd_mismatch, _ = run_preflight_checks(bpy.context, settings)
            settings.body_object = None
            ok_sd_none, errs_sd_none, _ = run_preflight_checks(bpy.context, settings)
            settings.body_object = body_obj
            assert not ok_sd_mismatch and any("!= Body Object" in e for e in errs_sd_mismatch), (
                f"Expected SURFACE_DEFORM target mismatch error, got {errs_sd_mismatch}"
            )
            assert not ok_sd_none and any("!= Body Object" in e for e in errs_sd_none), (
                f"Expected SURFACE_DEFORM missing Body Object error, got {errs_sd_none}"
            )

            # Negative 4d: topology-changing modifier placed BEFORE ARMATURE (P0-A)
            with bpy.context.temp_override(
                object=body_obj,
                active_object=body_obj,
                selected_objects=[body_obj],
                selected_editable_objects=[body_obj],
            ):
                bpy.ops.object.modifier_move_to_index(modifier="Body_Solidify", index=0)
            ok_pre_topo, errs_pre_topo, _ = run_preflight_checks(bpy.context, settings)
            with bpy.context.temp_override(
                object=body_obj,
                active_object=body_obj,
                selected_objects=[body_obj],
                selected_editable_objects=[body_obj],
            ):
                bpy.ops.object.modifier_move_to_index(
                    modifier="Body_Solidify", index=len(body_obj.modifiers) - 1
                )
            assert not ok_pre_topo and any("BEFORE ARMATURE" in e for e in errs_pre_topo), (
                f"Expected pre-ARMATURE topology error, got ok={ok_pre_topo}, errors={errs_pre_topo}"
            )

            # Negative 4e: non-manifold cloth edge
            bm_bad = bmesh.new()
            v0 = bm_bad.verts.new((0.0, 0.0, 0.0))
            v1 = bm_bad.verts.new((0.1, 0.0, 0.0))
            v2 = bm_bad.verts.new((0.05, 0.1, 0.0))
            v3 = bm_bad.verts.new((0.05, -0.1, 0.0))
            v4 = bm_bad.verts.new((0.05, 0.0, 0.1))
            bm_bad.faces.new((v0, v1, v2))
            bm_bad.faces.new((v1, v0, v3))
            bm_bad.faces.new((v0, v1, v4))
            bad_mesh = bpy.data.meshes.new("Bad_NM_Cloth_Mesh")
            bm_bad.to_mesh(bad_mesh)
            bm_bad.free()
            bad_obj = bpy.data.objects.new("Bad_NM_Cloth", bad_mesh)
            bpy.context.collection.objects.link(bad_obj)
            bad_slot = settings.cloth_items.add()
            bad_slot.obj = bad_obj
            ok_nm, errs_nm, _ = run_preflight_checks(bpy.context, settings)
            settings.cloth_items.remove(len(settings.cloth_items) - 1)
            bpy.data.objects.remove(bad_obj, do_unlink=True)
            bpy.data.meshes.remove(bad_mesh)
            assert not ok_nm and any("non-manifold" in e.lower() for e in errs_nm), (
                f"Expected non-manifold cloth failure, got ok={ok_nm}, errors={errs_nm}"
            )
            print(f"[PASS] 3. Pre-flight positive & 5 negative checks passed (warnings={len(warnings)})")

            # 5. First Export Job Bundle (with Body_Solidify + cloth Solidify + bogus old cache!)
            job_id_1, inbox_dir_1 = export_job_bundle(bpy.context, settings, sync_dir)
            assert (inbox_dir_1 / "job.npz").is_file()
            assert (inbox_dir_1 / "manifest.json").is_file()
            assert (inbox_dir_1 / "ready.flag").is_file()
            verify_manifest(inbox_dir_1)

            # Verify SOLIDIFY and NeDO_Cloth_Cache visibility states were restored after export
            assert body_obj.modifiers["Body_Solidify"].show_viewport is True
            assert body_obj.modifiers["Body_Solidify"].show_render is True
            assert cloth_obj.modifiers["Solidify"].show_viewport is True
            assert cloth_obj.modifiers["Solidify"].show_render is True
            assert cloth_obj.modifiers["NeDO_Cloth_Cache"].show_viewport is True
            assert cloth_obj.modifiers["NeDO_Cloth_Cache"].show_render is True

            # Verify job.npz strictly loads with allow_pickle=False & matches uncached vertex count/pos
            with np.load(inbox_dir_1 / "job.npz", allow_pickle=False) as npz_1:
                assert "config_json" in npz_1.files
                assert "body_frames" in npz_1.files
                assert "cloth_0_rest" in npz_1.files
                assert "cloth_0_frames" in npz_1.files
                assert "cloth_0_inv_world" in npz_1.files
                assert "soft_0_cage_rest" in npz_1.files
                assert "soft_0_target_frames" in npz_1.files
                assert "soft_0_target_weights" in npz_1.files
                assert "soft_0_target_inv_world" in npz_1.files

                body_frames_exp1 = np.array(npz_1["body_frames"], copy=True)
                cloth_frames_exp1 = np.array(npz_1["cloth_0_frames"], copy=True)
                soft_target_exp1 = np.array(npz_1["soft_0_target_frames"], copy=True)

                assert cloth_frames_exp1.shape == (num_frames, len(cloth_obj.data.vertices), 3), (
                    f"Cloth vert count corrupted (SOLIDIFY leaked?): {cloth_frames_exp1.shape}"
                )
                assert soft_target_exp1.shape == (num_frames, len(body_obj.data.vertices), 3), (
                    f"Body vert count corrupted (Body_Solidify leaked?): {soft_target_exp1.shape}"
                )

                # P0-A regression assertion: exported body_frames MUST animate & track body_obj
                # (would freeze static if Body_Solidify broke SURFACE_DEFORM during export!)
                proxy_motion = float(
                    np.linalg.norm(body_frames_exp1[-1].mean(axis=0) - body_frames_exp1[0].mean(axis=0))
                )
                proxy_body_end_err = float(
                    np.linalg.norm(body_frames_exp1[-1].mean(axis=0) - soft_target_exp1[-1].mean(axis=0))
                )
                assert proxy_motion > 0.30, (
                    f"P0-A failure: exported body_frames froze static! motion={proxy_motion:.4f} m"
                )
                assert proxy_body_end_err < 0.025, (
                    f"P0-A failure: exported proxy drifted from animated body: {proxy_body_end_err:.4f} m"
                )

                # NeDO Y corresponds to Blender Z: bogus cache was +5.0m; real cape is in [0.7, 1.5]m
                max_nedo_y = float(cloth_frames_exp1[0, :, 1].max())
                assert max_nedo_y < 2.0, (
                    f"Pre-existing NeDO_Cloth_Cache leaked into export! max Y={max_nedo_y:.3f}"
                )
            print(
                f"[PASS] 4. Job export #1 verified (job_id={job_id_1[:8]}, "
                f"proxy_motion={proxy_motion:.3f}m, proxy_err={proxy_body_end_err:.4f}m, "
                f"Body_Solidify + Cloth Solidify + old cache isolated)"
            )

            # 6. Run real nedo_hybrid.runner.run_job_dir(..., mock_solve=True)
            outbox_dir_1 = sync_dir / "outbox" / job_id_1
            run_job_dir(inbox_dir_1, outbox_dir_1, mock_solve=True)
            assert (outbox_dir_1 / "done.flag").is_file(), "runner did not write done.flag"
            assert (outbox_dir_1 / "manifest.json").is_file(), "runner did not write manifest.json"
            assert (outbox_dir_1 / "cloth_0.pc2").is_file(), "runner did not write cloth_0.pc2"
            assert (outbox_dir_1 / "soft_0_body.pc2").is_file(), "runner did not write soft_0_body.pc2"
            print("[PASS] 5. nedo_hybrid.runner mock_solve produced verified outbox caches")

            # 7. Tamper rejection test (1-byte corruption MUST fail verify_manifest on local staging)
            tamper_dir = tmp_dir / "tampered_outbox"
            shutil.copytree(outbox_dir_1, tamper_dir)
            tampered_pc2 = tamper_dir / "cloth_0.pc2"
            raw_bytes = bytearray(tampered_pc2.read_bytes())
            raw_bytes[-1] ^= 0xFF
            tampered_pc2.write_bytes(bytes(raw_bytes))
            tamper_rejected = False
            try:
                import_job_result(bpy.context, settings, tamper_dir)
            except ValueError as exc:
                tamper_rejected = "SHA-256" in str(exc) or "mismatch" in str(exc).lower()
            assert tamper_rejected, "import_job_result failed to reject SHA-256 tampered PC2!"
            print("[PASS] 6. Manifest SHA-256 tamper rejection verified (TOCTOU-free local staging)")

            # 8. Add a stale NeDO_SoftBody_99_Cache to verify importer clears stale caches before re-attaching
            stale_mod = body_obj.modifiers.new("NeDO_SoftBody_99_Cache", "MESH_CACHE")
            stale_mod.show_viewport = False

            attached = import_job_result(bpy.context, settings, outbox_dir_1)
            assert len(attached) == 2, f"Expected 2 attached caches, got {attached}"
            assert body_obj.modifiers.get("NeDO_SoftBody_99_Cache") is None, (
                "Stale NeDO_SoftBody_99_Cache was not cleared during import!"
            )

            mc_cloth = cloth_obj.modifiers.get("NeDO_Cloth_Cache")
            mc_soft = body_obj.modifiers.get("NeDO_SoftBody_Cache")
            assert mc_cloth is not None and mc_cloth.type == "MESH_CACHE"
            assert mc_soft is not None and mc_soft.type == "MESH_CACHE"

            # Verify exact Blender 5.4 MESH_CACHE properties on both modifiers
            for mod in (mc_cloth, mc_soft):
                assert mod.cache_format == "PC2"
                assert mod.deform_mode == "OVERWRITE"
                assert mod.interpolation == "LINEAR"
                assert mod.time_mode == "FRAME"
                assert mod.play_mode == "SCENE"
                assert mod.forward_axis == "POS_Y"
                assert mod.up_axis == "POS_Z"
                assert tuple(mod.flip_axis) == (False, False, False)
                assert abs(mod.frame_start - float(frame_start)) < 1e-6
                assert abs(mod.frame_scale - 1.0) < 1e-6

            assert mc_soft.vertex_group == "Soft_Chest"
            assert abs(mc_soft.factor - 1.0) < 1e-6

            # Verify modifier ordering:
            # - NeDO_SoftBody_Cache strictly AFTER Armature and BEFORE Body_Solidify
            body_mod_names = [m.name for m in body_obj.modifiers]
            assert body_mod_names.index("Armature") < body_mod_names.index("NeDO_SoftBody_Cache"), (
                f"NeDO_SoftBody_Cache must be after Armature: {body_mod_names}"
            )
            assert body_mod_names.index("NeDO_SoftBody_Cache") < body_mod_names.index("Body_Solidify"), (
                f"NeDO_SoftBody_Cache must be before Body_Solidify: {body_mod_names}"
            )
            # - NeDO_Cloth_Cache BEFORE Solidify
            cloth_mod_names = [m.name for m in cloth_obj.modifiers]
            assert cloth_mod_names.index("NeDO_Cloth_Cache") < cloth_mod_names.index("Solidify"), (
                f"NeDO_Cloth_Cache must sit before Solidify: {cloth_mod_names}"
            )

            # Read PC2 ground truth
            _, cloth_pc2_frames = read_pc2(Path(mc_cloth.filepath))
            _, soft_pc2_frames = read_pc2(Path(mc_soft.filepath))

            # Verify SOLIDIFY still doubles vertex count on top of caches when enabled
            cloth_with_sol, _ = _eval_local_and_world(cloth_obj, mid_frame)
            assert len(cloth_with_sol) == 2 * len(cloth_obj.data.vertices), (
                f"Expected SOLIDIFY on top of cloth cache to double verts, got {len(cloth_with_sol)}"
            )
            body_with_sol, _ = _eval_local_and_world(body_obj, mid_frame)
            assert len(body_with_sol) == 2 * len(body_obj.data.vertices), (
                f"Expected Body_Solidify on top of soft cache to double verts, got {len(body_with_sol)}"
            )

            # Evaluate start, mid, end frames and check < 1e-5 accuracy + zero outside drift!
            max_cloth_err = 0.0
            max_soft_in_err = 0.0
            max_soft_out_drift = 0.0

            cloth_obj.modifiers["Solidify"].show_viewport = False
            body_obj.modifiers["Body_Solidify"].show_viewport = False
            try:
                for fr in check_frames:
                    sample_idx = fr - frame_start
                    ev_cloth, _ = _eval_local_and_world(cloth_obj, fr)
                    ev_body, _ = _eval_local_and_world(body_obj, fr)

                    c_err = float(np.max(np.abs(ev_cloth - cloth_pc2_frames[sample_idx])))
                    s_in_err = float(
                        np.max(
                            np.abs(
                                ev_body[soft_indices]
                                - soft_pc2_frames[sample_idx, soft_indices]
                            )
                        )
                    )
                    s_out_drift = float(
                        np.max(
                            np.abs(
                                ev_body[outside_indices]
                                - orig_body_local[fr][outside_indices]
                            )
                        )
                    )
                    max_cloth_err = max(max_cloth_err, c_err)
                    max_soft_in_err = max(max_soft_in_err, s_in_err)
                    max_soft_out_drift = max(max_soft_out_drift, s_out_drift)
            finally:
                cloth_obj.modifiers["Solidify"].show_viewport = True
                body_obj.modifiers["Body_Solidify"].show_viewport = True

            assert max_cloth_err < 1e-5, f"Cloth PC2 mismatch: {max_cloth_err:.3e}"
            assert max_soft_in_err < 1e-5, f"Soft-region PC2 mismatch: {max_soft_in_err:.3e}"
            assert max_soft_out_drift < 1e-5, (
                f"Non-soft body vertices drifted outside target_vgroup: {max_soft_out_drift:.3e}"
            )
            print(
                f"[PASS] 7. MESH_CACHE accuracy & stale-cache cleanup verified across frames {check_frames}: "
                f"cloth_err={max_cloth_err:.2e}, soft_in_err={max_soft_in_err:.2e}, "
                f"outside_vgroup_drift={max_soft_out_drift:.2e}"
            )

            # 9. Second export anti-feedback-loop check (now with active real caches + Body_Solidify!)
            job_id_2, inbox_dir_2 = export_job_bundle(bpy.context, settings, sync_dir)
            verify_manifest(inbox_dir_2)
            with np.load(inbox_dir_2 / "job.npz", allow_pickle=False) as npz_2:
                body_frames_exp2 = np.array(npz_2["body_frames"], copy=True)
                cloth_frames_exp2 = np.array(npz_2["cloth_0_frames"], copy=True)
                soft_target_exp2 = np.array(npz_2["soft_0_target_frames"], copy=True)

            proxy_reexport_diff = float(np.max(np.abs(body_frames_exp2 - body_frames_exp1)))
            cloth_reexport_diff = float(np.max(np.abs(cloth_frames_exp2 - cloth_frames_exp1)))
            body_reexport_diff = float(np.max(np.abs(soft_target_exp2 - soft_target_exp1)))
            assert proxy_reexport_diff < 1e-5, (
                f"Proxy feedback loop detected on re-export! diff={proxy_reexport_diff:.3e}"
            )
            assert cloth_reexport_diff < 1e-5, (
                f"Cloth feedback loop detected on re-export! diff={cloth_reexport_diff:.3e}"
            )
            assert body_reexport_diff < 1e-5, (
                f"Soft-body feedback loop detected on re-export! diff={body_reexport_diff:.3e}"
            )
            # Confirm caches and Body_Solidify remained enabled after re-export
            assert cloth_obj.modifiers["NeDO_Cloth_Cache"].show_viewport is True
            assert body_obj.modifiers["NeDO_SoftBody_Cache"].show_viewport is True
            assert body_obj.modifiers["Body_Solidify"].show_viewport is True
            print(
                f"[PASS] 8. Anti-feedback-loop re-export verified (job_id={job_id_2[:8]}, "
                f"proxy_diff={proxy_reexport_diff:.2e}, cloth_diff={cloth_reexport_diff:.2e}, "
                f"body_diff={body_reexport_diff:.2e})"
            )

            # 10. Operators & non-blocking background watcher + timer queue smoke test
            res_pf = bpy.ops.nedo.preflight_check()
            assert "FINISHED" in res_pf, f"nedo.preflight_check failed: {res_pf}"
            removed = clear_nedo_caches(bpy.context, settings)
            assert len(removed) == 2, f"Expected 2 cleared caches, got {removed}"
            assert cloth_obj.modifiers.get("NeDO_Cloth_Cache") is None
            assert body_obj.modifiers.get("NeDO_SoftBody_Cache") is None

            # Verify background watcher thread -> Queue -> main-thread timer -> auto-import
            settings.is_running = True
            settings.progress = 0.0
            ops_mod._start_job_watcher(bpy.context.scene.name, job_id_1, outbox_dir_1)
            deadline = time.monotonic() + 5.0
            while ops_mod._WATCHER.thread is not None and ops_mod._WATCHER.thread.is_alive():
                if time.monotonic() > deadline:
                    raise TimeoutError("Background watcher did not finish within 5s")
                time.sleep(0.05)
            timer_next = ops_mod._poll_watcher_timer()
            ops_mod.stop_active_watcher()
            assert timer_next is None, f"Expected timer to stop after done, got {timer_next}"
            assert settings.is_running is False
            assert abs(settings.progress - 1.0) < 1e-6
            assert cloth_obj.modifiers.get("NeDO_Cloth_Cache") is not None
            assert body_obj.modifiers.get("NeDO_SoftBody_Cache") is not None

            res_clr = bpy.ops.nedo.clear_caches()
            assert "FINISHED" in res_clr
            assert cloth_obj.modifiers.get("NeDO_Cloth_Cache") is None
            assert body_obj.modifiers.get("NeDO_SoftBody_Cache") is None
            print("[PASS] 9. Operators, background watcher queue, & clear_caches verified")

            # 11. v0.2.0: One-click Auto-Build Soft Cages + Fold-Free Proxy + Clear Rest Penetration
            #     + GPUDock Direct Colab (mock-bridge) end-to-end test!
            # Add protruding L/R bust domes + active shape key on a realistic-density torso mesh
            bm_auto = bmesh.new()
            bmesh.ops.create_cube(bm_auto, size=1.0)
            bmesh.ops.subdivide_edges(bm_auto, edges=list(bm_auto.edges), cuts=12, use_grid_fill=True)
            for v in bm_auto.verts:
                v.co.x *= 0.36
                v.co.y *= 0.24
                v.co.z = (v.co.z + 0.5) * 1.65
            # Refine front chest region so each breast dome has ~40 vertices (~1.5 cm grid)
            for _ in range(2):
                chest_edges = [
                    e
                    for e in bm_auto.edges
                    if any(v.co.y < -0.10 and 1.02 <= v.co.z <= 1.45 for v in e.verts)
                ]
                bmesh.ops.subdivide_edges(bm_auto, edges=chest_edges, cuts=1, use_grid_fill=True)
            for v in bm_auto.verts:
                # Protruding L/R bust domes on front (-Y)
                if v.co.y < -0.115:
                    for cx in (0.078, -0.078):
                        d = math.hypot(v.co.x - cx, v.co.z - 1.24)
                        if d < 0.072:
                            dome = math.cos(0.5 * math.pi * (d / 0.072)) ** 1.3
                            v.co.y -= 0.068 * dome
            auto_mesh = bpy.data.meshes.new("Auto_Body_Mesh")
            bm_auto.to_mesh(auto_mesh)
            bm_auto.free()

            auto_body = bpy.data.objects.new("Auto_Body", auto_mesh)
            bpy.context.collection.objects.link(auto_body)
            auto_body.parent = arm_obj
            vg_ar = auto_body.vertex_groups.new(name="Root")
            vg_ac = auto_body.vertex_groups.new(name="Chest")
            vg_bl = auto_body.vertex_groups.new(name="breast_l")
            vg_br = auto_body.vertex_groups.new(name="breast_r")
            for idx, v in enumerate(auto_mesh.vertices):
                if v.co.z < 0.90:
                    vg_ar.add([idx], 1.0, "REPLACE")
                else:
                    vg_ac.add([idx], 1.0, "REPLACE")
                if v.co.y < -0.115:
                    dl = math.hypot(v.co.x - 0.078, v.co.z - 1.24)
                    if dl < 0.072:
                        vg_bl.add([idx], max(0.0, 1.0 - dl / 0.072), "REPLACE")
                    dr = math.hypot(v.co.x + 0.078, v.co.z - 1.24)
                    if dr < 0.072:
                        vg_br.add([idx], max(0.0, 1.0 - dr / 0.072), "REPLACE")

            # Add an active Bust_Size shape key to prove shape keys are evaluated during auto-build!
            auto_body.shape_key_add(name="Basis", from_mix=False)
            sk_bust = auto_body.shape_key_add(name="Bust_Size", from_mix=False)
            for idx, v in enumerate(auto_mesh.vertices):
                if v.co.y < -0.125:
                    sk_bust.data[idx].co.y -= 0.008
            sk_bust.value = 1.0

            am_auto = auto_body.modifiers.new("Armature", "ARMATURE")
            am_auto.object = arm_obj

            # Add a front cloth top intentionally penetrating the right/left bust domes
            bm_top = bmesh.new()
            bmesh.ops.create_grid(bm_top, x_segments=8, y_segments=8, size=0.5)
            for v in bm_top.verts:
                gx, gy = v.co.x, v.co.y
                v.co.x = gx * 0.30
                v.co.y = -0.155  # Penetrates straight through the protruding bust cages!
                v.co.z = 1.24 + gy * 0.28
            top_mesh = bpy.data.meshes.new("Auto_Top_Mesh")
            bm_top.to_mesh(top_mesh)
            bm_top.free()
            auto_top = bpy.data.objects.new("Auto_Top", top_mesh)
            bpy.context.collection.objects.link(auto_top)
            auto_top.parent = arm_obj
            vg_tc = auto_top.vertex_groups.new(name="Chest")
            vg_tc.add(list(range(len(top_mesh.vertices))), 1.0, "REPLACE")
            vg_tp = auto_top.vertex_groups.new(name="Pin_Top")
            vg_tp.add([i for i, v in enumerate(top_mesh.vertices) if v.co.z >= 1.36], 1.0, "REPLACE")
            am_top = auto_top.modifiers.new("Armature", "ARMATURE")
            am_top.object = arm_obj

            settings.body_object = auto_body
            settings.proxy_collider = None
            settings.proxy_voxel_size = 0.012
            settings.recess_mode = "MONOTONIC_REMESH"
            settings.recess_depth = 0.018
            settings.auto_cage_region = "BUST_AUTO"
            settings.auto_cage_voxel_size = 0.012
            settings.auto_cage_preset = "FIRM_13KPA"
            settings.auto_cage_rebuild_proxy = True
            settings.soft_items.clear()
            settings.cloth_items.clear()
            tc_slot = settings.cloth_items.add()
            tc_slot.obj = auto_top
            tc_slot.preset = "SPANDEX"
            tc_slot.pin_vgroup = "Pin_Top"

            # One-click Auto-Build Soft Cages!
            res_auto = bpy.ops.nedo.auto_build_soft_cages()
            assert "FINISHED" in res_auto, f"auto_build_soft_cages failed: {res_auto}"
            assert settings.proxy_collider is not None
            assert len(settings.soft_items) == 2, f"Expected 2 bust cages, got {len(settings.soft_items)}"
            soft_builder_mod = importlib.import_module(f"{pkg_name}.soft_cage_builder")
            for si in settings.soft_items:
                assert si.cage_obj is not None
                assert si.target_body_obj == auto_body
                assert si.pin_vgroup == "Pin"
                assert abs(si.young_modulus - 13500.0) < 1e-3
                qa = soft_builder_mod.audit_closed_surface_quality(si.cage_obj.data)
                assert qa["min_interior_dihedral_deg"] >= 25.0 and qa["sharp_edges_lt25"] == 0, qa
                b_e, nm_e, f_c = inspect_mesh_manifold(si.cage_obj.data)
                assert f_c > 0 and b_e == 0 and nm_e == 0

            # One-click Clear Rest Penetration!
            settings.cloth_clearance_gap_mm = 5.5
            res_clr_pen = bpy.ops.nedo.clear_cloth_penetration()
            assert "FINISHED" in res_clr_pen, f"clear_cloth_penetration failed: {res_clr_pen}"
            assert "pen=0" in settings.status_text, f"Expected 0 remaining penetrations: {settings.status_text}"

            # Pre-flight AND export must pass cleanly on the auto-built scene!
            ok_auto_pf, errs_auto_pf, _ = run_preflight_checks(bpy.context, settings)
            assert ok_auto_pf, f"Auto-built scene failed pre-flight: {errs_auto_pf}"
            auto_job_id, auto_inbox = export_job_bundle(bpy.context, settings, tmp_dir / "auto_export")
            verify_manifest(auto_inbox)
            assert (auto_inbox / "job.npz").is_file()
            print(
                f"[PASS] 10. v0.2.0 Auto-Build Soft Cages + Clear Rest Penetration + Pre-Flight "
                f"+ Export verified (job={auto_job_id[:8]})"
            )

            # 11. GPUDOCK_DIRECT mode end-to-end via submit_solve(mock_bridge=True) with EMPTY sync_dir!
            #     (Uses convex Test_Soft_Cage so Blender's numpy-only fallback passes strict quality;
            #      real Colab GPU runs wildmeshing 2.0.0 on organic voxel cages.)
            settings.body_object = body_obj
            settings.proxy_collider = proxy_obj
            settings.cloth_items.clear()
            c_gd = settings.cloth_items.add()
            c_gd.obj = cloth_obj
            c_gd.preset = "SPANDEX"
            c_gd.pin_vgroup = "Pin_Cape"
            settings.soft_items.clear()
            s_gd = settings.soft_items.add()
            s_gd.cage_obj = cage_obj
            s_gd.target_body_obj = body_obj
            s_gd.target_vgroup = "Soft_Chest"
            s_gd.pin_vgroup = "Pin_Chest"
            s_gd.preset = "FIRM_13KPA"

            settings.execution_mode = "GPUDOCK_DIRECT"
            settings.sync_dir = ""
            settings.cache_dir = str(tmp_dir / "gd_cache")
            res_gd = bpy.ops.nedo.submit_solve(mock_bridge=True)
            assert "FINISHED" in res_gd, f"GPUDOCK_DIRECT submit_solve(mock_bridge=True) failed: {res_gd}"
            assert settings.is_running is True
            deadline_gd = time.monotonic() + 25.0
            while ops_mod._WATCHER.thread is not None and ops_mod._WATCHER.thread.is_alive():
                if time.monotonic() > deadline_gd:
                    raise TimeoutError("GPUDOCK_DIRECT mock-bridge watcher timed out after 25s")
                time.sleep(0.1)
            timer_gd = ops_mod._poll_watcher_timer()
            ops_mod.stop_active_watcher(terminate_bridge=True, sync_wait=True)
            assert timer_gd is None, f"Expected GPUDOCK_DIRECT timer completion, got {timer_gd}"
            assert settings.is_running is False, f"Status: {settings.status_text}"
            assert abs(settings.progress - 1.0) < 1e-6, f"Status: {settings.status_text}"
            assert cloth_obj.modifiers.get("NeDO_Cloth_Cache") is not None
            assert body_obj.modifiers.get("NeDO_SoftBody_Cache") is not None
            print(f"[PASS] 11. v0.2.0 GPUDOCK_DIRECT mock-bridge E2E verified ({settings.status_text})")

            # Cancel operator smoke check
            res_can = bpy.ops.nedo.cancel_job()
            assert "FINISHED" in res_can
            assert settings.is_running is False

            # ------------------------------------------------------------------
            # 12. P1-1: _is_excluded_vg & detect_anchor_bone Tier 1/2 (NOT fallback)
            # ------------------------------------------------------------------
            for spine_name in (
                "spine_03",
                "DEF-spine.003",
                "J_Bip_C_Spine",
                "CC_Base_Spine02",
                "Spine2",
            ):
                assert soft_builder_mod._is_excluded_vg(spine_name) is False, (
                    f"P1-1 regression: spine bone '{spine_name}' falsely excluded!"
                )
            for excl_name in ("Pin", "Pin_Chest", "pin", "NeDO_Soft_Bust_L", "cage_01"):
                assert soft_builder_mod._is_excluded_vg(excl_name) is True, (
                    f"P1-1 regression: helper group '{excl_name}' was NOT excluded!"
                )

            # Build a multi-rig-convention armature where UpperTorso (valid non-excluded ancestor)
            # sits above spine_03, DEF-spine.003, and J_Bip_C_Spine, plus Chest as a fallback decoy.
            # If any spine bone were excluded, Tier 1 would walk past it to UpperTorso, and Tier 2
            # would pick UpperTorso/Chest instead of the spine bone.
            sp_arm_data = bpy.data.armatures.new("Spine_Anchor_Arm")
            sp_arm_obj = bpy.data.objects.new("Spine_Anchor_Arm", sp_arm_data)
            bpy.context.collection.objects.link(sp_arm_obj)
            bpy.context.view_layer.objects.active = sp_arm_obj
            bpy.ops.object.mode_set(mode="EDIT")
            eb_root = sp_arm_data.edit_bones.new("Root")
            eb_root.head, eb_root.tail = (0.0, 0.0, 0.0), (0.0, 0.0, 0.5)
            eb_ut = sp_arm_data.edit_bones.new("UpperTorso")
            eb_ut.head, eb_ut.tail = (0.0, 0.0, 0.5), (0.0, 0.0, 0.9)
            eb_ut.parent = eb_root
            eb_chest_decoy = sp_arm_data.edit_bones.new("Chest")
            eb_chest_decoy.head, eb_chest_decoy.tail = (0.0, 0.0, 0.9), (0.0, 0.0, 1.3)
            eb_chest_decoy.parent = eb_ut

            for sp_bname, child_bname in (
                ("spine_03", "breast_ue_l"),
                ("DEF-spine.003", "DEF-breast.L"),
                ("J_Bip_C_Spine", "J_Sec_L_Bust1"),
            ):
                eb_sp = sp_arm_data.edit_bones.new(sp_bname)
                eb_sp.head, eb_sp.tail = (0.0, 0.0, 0.9), (0.0, 0.0, 1.35)
                eb_sp.parent = eb_ut
                eb_ch = sp_arm_data.edit_bones.new(child_bname)
                eb_ch.head, eb_ch.tail = (0.08, -0.12, 1.24), (0.08, -0.18, 1.24)
                eb_ch.parent = eb_sp
            bpy.ops.object.mode_set(mode="OBJECT")

            bm_sp = bmesh.new()
            bmesh.ops.create_cube(bm_sp, size=0.4)
            bmesh.ops.subdivide_edges(bm_sp, edges=list(bm_sp.edges), cuts=3, use_grid_fill=True)
            sp_mesh = bpy.data.meshes.new("Spine_Anchor_Mesh")
            bm_sp.to_mesh(sp_mesh)
            bm_sp.free()
            sp_body = bpy.data.objects.new("Spine_Anchor_Body", sp_mesh)
            bpy.context.collection.objects.link(sp_body)
            sp_am = sp_body.modifiers.new("Armature", "ARMATURE")
            sp_am.object = sp_arm_obj

            # Add Chest decoy vg so Tier 3 fallback would always pick Chest if Tier 1/2 failed
            vg_sp_chest = sp_body.vertex_groups.new(name="Chest")
            vg_sp_chest.add([0], 1.0, "REPLACE")
            empty_seed = np.zeros(len(sp_mesh.vertices), dtype=np.float32)

            # Tier 1 hierarchy resolution
            for expected_anchor, soft_bone in (
                ("spine_03", "breast_ue_l"),
                ("DEF-spine.003", "DEF-breast.L"),
                ("J_Bip_C_Spine", "J_Sec_L_Bust1"),
            ):
                got_t1 = soft_builder_mod.detect_anchor_bone(
                    sp_body, "BUST_AUTO", empty_seed, [soft_bone]
                )
                assert got_t1 == expected_anchor, (
                    f"Tier 1 anchor mismatch for {soft_bone}: expected {expected_anchor}, got {got_t1}"
                )

            # Tier 2 border-weight voting (soft vg has NO matching bone -> Tier 1 skipped;
            # UpperTorso gets low weight 0.15 on border while target spine bone gets 0.85,
            # so if spine bone were excluded Tier 2 would pick UpperTorso instead!)
            ring_seed = np.zeros(len(sp_mesh.vertices), dtype=np.float32)
            ring_seed[:12] = 0.50  # Transition ring [0.01, 0.85]
            vg_sp_ut = sp_body.vertex_groups.new(name="UpperTorso")
            vg_sp_ut.add(list(range(12)), 0.15, "REPLACE")
            for target_sp in ("spine_03", "DEF-spine.003", "J_Bip_C_Spine"):
                vg_t = sp_body.vertex_groups.new(name=target_sp)
                vg_t.add(list(range(12)), 0.85, "REPLACE")
                got_t2 = soft_builder_mod.detect_anchor_bone(
                    sp_body, "BUST_AUTO", ring_seed, ["Custom_Painted_Bust"]
                )
                sp_body.vertex_groups.remove(vg_t)
                assert got_t2 == target_sp, (
                    f"Tier 2 anchor mismatch: expected {target_sp}, got {got_t2}"
                )

            # P1-C: Rigify ORG/DEF deform-bone anchor resolution
            # Case A: DEF-breast.L -> ORG-breast.L(deform=False) -> ORG-spine.003(deform=False)
            #         must map sibling DEF-spine.003(deform=True), NEVER ORG-spine.003!
            # Case B: Unmapped ORG chain (no sibling DEF-*) must fall cleanly to Tier 2 deform bone.
            rigify_arm_data = bpy.data.armatures.new("Rigify_Deform_Arm")
            rigify_arm = bpy.data.objects.new("Rigify_Deform_Arm", rigify_arm_data)
            bpy.context.collection.objects.link(rigify_arm)
            bpy.context.view_layer.objects.active = rigify_arm
            bpy.ops.object.mode_set(mode="EDIT")
            rb_root = rigify_arm_data.edit_bones.new("root")
            rb_root.head, rb_root.tail = (0.0, 0.0, 0.0), (0.0, 0.0, 0.3)
            rb_root.use_deform = False

            rb_org_sp3 = rigify_arm_data.edit_bones.new("ORG-spine.003")
            rb_org_sp3.head, rb_org_sp3.tail = (0.0, 0.0, 0.9), (0.0, 0.0, 1.35)
            rb_org_sp3.parent = rb_root
            rb_org_sp3.use_deform = False

            rb_def_sp3 = rigify_arm_data.edit_bones.new("DEF-spine.003")
            rb_def_sp3.head, rb_def_sp3.tail = (0.0, 0.0, 0.9), (0.0, 0.0, 1.35)
            rb_def_sp3.parent = rb_org_sp3
            rb_def_sp3.use_deform = True

            rb_org_br = rigify_arm_data.edit_bones.new("ORG-breast.L")
            rb_org_br.head, rb_org_br.tail = (0.08, -0.12, 1.24), (0.08, -0.18, 1.24)
            rb_org_br.parent = rb_org_sp3
            rb_org_br.use_deform = False

            rb_def_br = rigify_arm_data.edit_bones.new("DEF-breast.L")
            rb_def_br.head, rb_def_br.tail = (0.08, -0.12, 1.24), (0.08, -0.18, 1.24)
            rb_def_br.parent = rb_org_br
            rb_def_br.use_deform = True

            rb_org_unmapped = rigify_arm_data.edit_bones.new("ORG-custom_torso")
            rb_org_unmapped.head, rb_org_unmapped.tail = (0.0, 0.0, 0.9), (0.0, 0.0, 1.3)
            rb_org_unmapped.parent = rb_root
            rb_org_unmapped.use_deform = False

            rb_org_cb = rigify_arm_data.edit_bones.new("ORG-custom_bust")
            rb_org_cb.head, rb_org_cb.tail = (0.08, -0.12, 1.24), (0.08, -0.18, 1.24)
            rb_org_cb.parent = rb_org_unmapped
            rb_org_cb.use_deform = False

            rb_def_cb = rigify_arm_data.edit_bones.new("DEF-custom_bust")
            rb_def_cb.head, rb_def_cb.tail = (0.08, -0.12, 1.24), (0.08, -0.18, 1.24)
            rb_def_cb.parent = rb_org_cb
            rb_def_cb.use_deform = True

            rb_def_rib = rigify_arm_data.edit_bones.new("DEF-ribcage")
            rb_def_rib.head, rb_def_rib.tail = (0.0, 0.0, 0.9), (0.0, 0.0, 1.3)
            rb_def_rib.parent = rb_root
            rb_def_rib.use_deform = True
            bpy.ops.object.mode_set(mode="OBJECT")

            bm_rg = bmesh.new()
            bmesh.ops.create_cube(bm_rg, size=0.4)
            bmesh.ops.subdivide_edges(bm_rg, edges=list(bm_rg.edges), cuts=3, use_grid_fill=True)
            rg_mesh = bpy.data.meshes.new("Rigify_Deform_Mesh")
            bm_rg.to_mesh(rg_mesh)
            bm_rg.free()
            rg_body = bpy.data.objects.new("Rigify_Deform_Body", rg_mesh)
            bpy.context.collection.objects.link(rg_body)
            rg_body.modifiers.new("Armature", "ARMATURE").object = rigify_arm
            rg_body.vertex_groups.new(name="DEF-spine.003").add([0], 1.0, "REPLACE")
            rg_body.vertex_groups.new(name="DEF-breast.L").add([1], 1.0, "REPLACE")
            rg_body.vertex_groups.new(name="DEF-custom_bust").add([2], 1.0, "REPLACE")
            vg_rg_rib = rg_body.vertex_groups.new(name="DEF-ribcage")
            vg_rg_rib.add(list(range(12)), 1.0, "REPLACE")

            rg_empty_seed = np.zeros(len(rg_mesh.vertices), dtype=np.float32)
            got_rigify_mapped = soft_builder_mod.detect_anchor_bone(
                rg_body, "BUST_AUTO", rg_empty_seed, ["DEF-breast.L"]
            )
            assert got_rigify_mapped == "DEF-spine.003", (
                f"P1-C failure: expected DEF-spine.003 (deform), got {got_rigify_mapped}"
            )
            assert rigify_arm.data.bones[got_rigify_mapped].use_deform is True

            rg_ring_seed = np.zeros(len(rg_mesh.vertices), dtype=np.float32)
            rg_ring_seed[:12] = 0.50
            got_rigify_unmapped = soft_builder_mod.detect_anchor_bone(
                rg_body, "BUST_AUTO", rg_ring_seed, ["DEF-custom_bust"]
            )
            assert got_rigify_unmapped == "DEF-ribcage", (
                f"P1-C failure: unmapped ORG chain should fall to Tier 2 DEF-ribcage, got {got_rigify_unmapped}"
            )
            assert rigify_arm.data.bones[got_rigify_unmapped].use_deform is True
            print(
                "[PASS] 12. P1-1/P1-C _is_excluded_vg & detect_anchor_bone Tier 1/2 + Rigify ORG->DEF "
                "(spine_03 / DEF-spine.003 / J_Bip_C_Spine / DEF-ribcage; Pin & ORG-* excluded)"
            )

            # ------------------------------------------------------------------
            # 13. P1-2: GLUTES_AUTO ignores Rigify facial cheek & button_l + Z outlier filter
            # ------------------------------------------------------------------
            for bad_glute in ("DEF-cheek.B.L", "cheek.T.R", "button_l", "button_r"):
                assert soft_builder_mod._matches_region_keywords(bad_glute, "GLUTES_AUTO") is False, (
                    f"P1-2 regression: '{bad_glute}' matched GLUTES_AUTO!"
                )
            for good_glute in ("glute_l", "butt_r", "DEF-buttock.L"):
                assert soft_builder_mod._matches_region_keywords(good_glute, "GLUTES_AUTO") is True

            bm_gl = bmesh.new()
            bmesh.ops.create_cube(bm_gl, size=1.0)
            bmesh.ops.subdivide_edges(bm_gl, edges=list(bm_gl.edges), cuts=10, use_grid_fill=True)
            for v in bm_gl.verts:
                v.co.x *= 0.36
                v.co.y *= 0.24
                v.co.z = (v.co.z + 0.5) * 1.65
            gl_mesh = bpy.data.meshes.new("Glute_Filter_Mesh")
            bm_gl.to_mesh(gl_mesh)
            bm_gl.free()
            gl_body = bpy.data.objects.new("Glute_Filter_Body", gl_mesh)
            bpy.context.collection.objects.link(gl_body)

            vg_cheek_l = gl_body.vertex_groups.new(name="DEF-cheek.B.L")
            vg_cheek_r = gl_body.vertex_groups.new(name="cheek.T.R")
            vg_btn_l = gl_body.vertex_groups.new(name="button_l")
            vg_high_glute = gl_body.vertex_groups.new(name="glute_upper_outlier_l")
            for idx, v in enumerate(gl_mesh.vertices):
                if v.co.z >= 1.42 and v.co.x > 0.0:
                    vg_cheek_l.add([idx], 1.0, "REPLACE")
                if v.co.z >= 1.42 and v.co.x < 0.0:
                    vg_cheek_r.add([idx], 1.0, "REPLACE")
                # button_l sits in the glute Z band so ONLY keyword filtering blocks it
                if 0.72 <= v.co.z <= 0.96 and v.co.x > 0.0:
                    vg_btn_l.add([idx], 1.0, "REPLACE")
                # glute_upper_outlier_l matches keyword so ONLY Z-height > 0.65*H rejects it
                if v.co.z >= 1.32 and v.co.x > 0.0:
                    vg_high_glute.add([idx], 1.0, "REPLACE")

            decoy_rejected = False
            try:
                soft_builder_mod.detect_anatomical_vgroups(gl_body, "GLUTES_AUTO")
            except ValueError:
                decoy_rejected = True
            assert decoy_rejected, (
                "P1-2 failure: GLUTES_AUTO accepted facial cheek / button_l / high-Z outlier!"
            )

            # Now add real lower-body glutes and confirm ONLY glute_l/glute_r are selected
            vg_gl_l = gl_body.vertex_groups.new(name="glute_l")
            vg_gl_r = gl_body.vertex_groups.new(name="glute_r")
            for idx, v in enumerate(gl_mesh.vertices):
                if v.co.y > 0.115 and 0.72 <= v.co.z <= 0.96:
                    if v.co.x > 0.01:
                        vg_gl_l.add([idx], 1.0, "REPLACE")
                    elif v.co.x < -0.01:
                        vg_gl_r.add([idx], 1.0, "REPLACE")

            gl_regions = soft_builder_mod.detect_anatomical_vgroups(gl_body, "GLUTES_AUTO")
            assert len(gl_regions) == 2, f"Expected 2 glute regions, got {gl_regions}"
            gl_sources = {vg for reg in gl_regions for vg in reg.source_vgroups}
            assert gl_sources == {"glute_l", "glute_r"}, f"Unexpected glute sources: {gl_sources}"
            print(
                "[PASS] 13. P1-2 GLUTES_AUTO ignored DEF-cheek.B.L / cheek.T.R / button_l "
                "& rejected upper-body Z outlier"
            )

            # ------------------------------------------------------------------
            # 14. P1-3: Local Y-up + cm-scale FBX body + check_voxel_budget guard
            # ------------------------------------------------------------------
            fbx_arm_data = bpy.data.armatures.new("FBX_CM_Arm")
            fbx_arm = bpy.data.objects.new("FBX_CM_Arm", fbx_arm_data)
            bpy.context.collection.objects.link(fbx_arm)
            bpy.context.view_layer.objects.active = fbx_arm
            bpy.ops.object.mode_set(mode="EDIT")
            fb_root = fbx_arm_data.edit_bones.new("Root")
            fb_root.head, fb_root.tail = (0.0, 0.0, 0.0), (0.0, 90.0, 0.0)
            fb_sp = fbx_arm_data.edit_bones.new("spine_03")
            fb_sp.head, fb_sp.tail = (0.0, 90.0, 0.0), (0.0, 165.0, 0.0)
            fb_sp.parent = fb_root
            fb_bl = fbx_arm_data.edit_bones.new("breast_l")
            fb_bl.head, fb_bl.tail = (7.8, 124.0, 12.0), (7.8, 124.0, 18.0)
            fb_bl.parent = fb_sp
            fb_br = fbx_arm_data.edit_bones.new("breast_r")
            fb_br.head, fb_br.tail = (-7.8, 124.0, 12.0), (-7.8, 124.0, 18.0)
            fb_br.parent = fb_sp
            bpy.ops.object.mode_set(mode="OBJECT")
            fbx_arm.scale = (0.01, 0.01, 0.01)
            fbx_arm.rotation_euler = (math.pi / 2.0, 0.0, 0.0)

            # Build local Y-up (Y in [0, 165] cm), front +Z (maps to world -Y under Rx(+pi/2))
            bm_fbx = bmesh.new()
            bmesh.ops.create_cube(bm_fbx, size=1.0)
            bmesh.ops.subdivide_edges(bm_fbx, edges=list(bm_fbx.edges), cuts=12, use_grid_fill=True)
            for v in bm_fbx.verts:
                v.co.x *= 36.0
                v.co.y = (v.co.y + 0.5) * 165.0
                v.co.z *= 24.0
            for _ in range(2):
                f_chest_edges = [
                    e
                    for e in bm_fbx.edges
                    if any(v.co.z > 10.0 and 102.0 <= v.co.y <= 145.0 for v in e.verts)
                ]
                bmesh.ops.subdivide_edges(bm_fbx, edges=f_chest_edges, cuts=1, use_grid_fill=True)
            for v in bm_fbx.verts:
                if v.co.z > 11.5:
                    for cx in (7.8, -7.8):
                        d = math.hypot(v.co.x - cx, v.co.y - 124.0)
                        if d < 7.2:
                            dome = math.cos(0.5 * math.pi * (d / 7.2)) ** 1.3
                            v.co.z += 6.8 * dome
            fbx_mesh = bpy.data.meshes.new("FBX_CM_Body_Mesh")
            bm_fbx.to_mesh(fbx_mesh)
            bm_fbx.free()

            fbx_body = bpy.data.objects.new("FBX_CM_Body", fbx_mesh)
            bpy.context.collection.objects.link(fbx_body)
            fbx_body.scale = (0.01, 0.01, 0.01)
            fbx_body.rotation_euler = (math.pi / 2.0, 0.0, 0.0)

            vg_fr = fbx_body.vertex_groups.new(name="Root")
            vg_fs = fbx_body.vertex_groups.new(name="spine_03")
            vg_fbl = fbx_body.vertex_groups.new(name="breast_l")
            vg_fbr = fbx_body.vertex_groups.new(name="breast_r")
            for idx, v in enumerate(fbx_mesh.vertices):
                if v.co.y < 90.0:
                    vg_fr.add([idx], 1.0, "REPLACE")
                else:
                    vg_fs.add([idx], 1.0, "REPLACE")
                if v.co.z > 11.5:
                    dl = math.hypot(v.co.x - 7.8, v.co.y - 124.0)
                    if dl < 7.2:
                        vg_fbl.add([idx], max(0.0, 1.0 - dl / 7.2), "REPLACE")
                    dr = math.hypot(v.co.x + 7.8, v.co.y - 124.0)
                    if dr < 7.2:
                        vg_fbr.add([idx], max(0.0, 1.0 - dr / 7.2), "REPLACE")

            fbx_am = fbx_body.modifiers.new("Armature", "ARMATURE")
            fbx_am.object = fbx_arm
            bpy.context.view_layer.update()

            # Verify check_voxel_budget rejects extreme local voxel counts cleanly
            budget_rejected = False
            try:
                proxy_mod.check_voxel_budget(fbx_mesh, 0.008)
            except ValueError as exc:
                budget_rejected = "budget exceeded" in str(exc).lower()
            assert budget_rejected, "check_voxel_budget failed to reject 0.008 local voxel on cm mesh!"

            cage_budget_rejected = False
            try:
                soft_builder_mod._check_voxel_budget(fbx_mesh, 0.008)
            except ValueError:
                cage_budget_rejected = True
            assert cage_budget_rejected, (
                "_check_voxel_budget failed to reject 0.008 local voxel on cm mesh!"
            )
            # Converted cm-unit voxel (1.2 cm = 0.012 m) passes cleanly
            proxy_mod.check_voxel_budget(fbx_mesh, 1.2)

            # Direct create_watertight_proxy on Y-up cm FBX body
            fbx_direct_proxy = create_watertight_proxy(
                bpy.context, fbx_body, voxel_size=0.015, rest_frame=frame_start
            )
            fb_be, fb_nm, fb_fc = inspect_mesh_manifold(fbx_direct_proxy.data)
            assert fb_fc > 0 and fb_be == 0 and fb_nm == 0, (
                f"FBX proxy not watertight: faces={fb_fc}, boundary={fb_be}, nm={fb_nm}"
            )

            # Full auto_build_soft_cages on Y-up cm FBX body
            settings.body_object = fbx_body
            settings.proxy_collider = None
            settings.proxy_voxel_size = 0.014
            settings.recess_mode = "MONOTONIC_REMESH"
            settings.recess_depth = 0.018
            settings.auto_cage_region = "BUST_AUTO"
            settings.auto_cage_voxel_size = 0.014
            settings.auto_cage_preset = "FIRM_13KPA"
            settings.auto_cage_rebuild_proxy = True
            settings.soft_items.clear()

            fbx_summary = soft_builder_mod.auto_build_soft_cages(bpy.context, settings)
            assert fbx_summary["anchor_bone"] == "spine_03", (
                f"Expected spine_03 anchor on FBX body, got {fbx_summary['anchor_bone']}"
            )
            fbx_cages = fbx_summary["cages"]
            assert len(fbx_cages) == 2, f"Expected 2 FBX bust cages, got {len(fbx_cages)}"
            for c_stat in fbx_cages:
                assert c_stat["min_interior_dihedral_deg"] >= 25.0, c_stat
                assert c_stat["sharp_edges_lt25"] == 0, c_stat
                assert c_stat["max_skin_outside_mm"] == 0.0, c_stat
                assert c_stat["target_vgroup_verts"] > 0, c_stat
            for si in settings.soft_items:
                c_be, c_nm, c_fc = inspect_mesh_manifold(si.cage_obj.data)
                assert c_fc > 0 and c_be == 0 and c_nm == 0
                c_qa = soft_builder_mod.audit_closed_surface_quality(
                    si.cage_obj.data, world_scale=0.01
                )
                assert c_qa["min_interior_dihedral_deg"] >= 25.0 and c_qa["sharp_edges_lt25"] == 0
            print(
                f"[PASS] 14. P1-3 Local Y-up cm-scale FBX body proxy + auto_build_soft_cages "
                f"(anchor={fbx_summary['anchor_bone']}, cages={len(fbx_cages)}, out=0.0mm) "
                f"& check_voxel_budget verified"
            )

            # ------------------------------------------------------------------
            # 15. P1-4 + P1-5: enforce_cloth_rest_clearance with relative Shape Keys
            #     (sk.value=1.0 -> toggle 0.0 stays pen==0) AND 90-deg posed Armature
            # ------------------------------------------------------------------
            # 15A: Active relative Shape Key on penetrating cloth
            bm_skc = bmesh.new()
            bmesh.ops.create_grid(bm_skc, x_segments=6, y_segments=6, size=0.5)
            for v in bm_skc.verts:
                gx, gy = v.co.x, v.co.y
                v.co.x = gx * 0.28
                v.co.y = -0.095  # Penetrates recessed proxy_obj front wall (y=-0.105) in Basis
                v.co.z = 1.24 + gy * 0.24
            skc_mesh = bpy.data.meshes.new("Cloth_RelSK_Mesh")
            bm_skc.to_mesh(skc_mesh)
            bm_skc.free()
            cloth_sk = bpy.data.objects.new("Cloth_RelSK", skc_mesh)
            bpy.context.collection.objects.link(cloth_sk)
            cloth_sk.parent = arm_obj
            vg_skc_ch = cloth_sk.vertex_groups.new(name="Chest")
            vg_skc_ch.add(list(range(len(skc_mesh.vertices))), 1.0, "REPLACE")
            am_skc = cloth_sk.modifiers.new("Armature", "ARMATURE")
            am_skc.object = arm_obj

            sk_basis = cloth_sk.shape_key_add(name="Basis", from_mix=False)
            sk_tight = cloth_sk.shape_key_add(name="Tight_Fit", from_mix=False)
            sk_mesh_sk = cloth_sk.data.shape_keys
            sk_mesh_sk.use_relative = True
            for i in range(len(skc_mesh.vertices)):
                # Tighter fit pushes cloth +6mm inward (+Y) and +3mm upward (+Z) at value=1.0
                sk_tight.data[i].co = sk_basis.data[i].co + Vector((0.0, 0.006, 0.003))
            sk_tight.value = 1.0
            rel_deltas_before = [
                (sk_tight.data[i].co - sk_basis.data[i].co).copy()
                for i in range(len(skc_mesh.vertices))
            ]

            sk_settings = SimpleNamespace(
                proxy_collider=proxy_obj,
                soft_items=[],
                frame_start=frame_start,
            )
            # Build world BVH of proxy_obj at frame_start for independent verification
            bpy.context.scene.frame_set(frame_start)
            bpy.context.view_layer.update()
            dg_sk = bpy.context.evaluated_depsgraph_get()
            ev_p_sk = proxy_obj.evaluated_get(dg_sk)
            m_p_sk = ev_p_sk.to_mesh()
            bm_p_sk = bmesh.new()
            try:
                bm_p_sk.from_mesh(m_p_sk)
            finally:
                ev_p_sk.to_mesh_clear()
            bm_p_sk.transform(proxy_obj.matrix_world)
            proxy_mod.ensure_outward_normals(bm_p_sk)
            bvh_p_sk = BVHTree.FromBMesh(bm_p_sk)
            bm_p_sk.free()

            def _count_world_pen(obj_eval: bpy.types.Object, bvh_col: BVHTree) -> int:
                bpy.context.view_layer.update()
                dg_cur = bpy.context.evaluated_depsgraph_get()
                ev_cur = obj_eval.evaluated_get(dg_cur)
                m_cur = ev_cur.to_mesh()
                try:
                    pts_w = [obj_eval.matrix_world @ v.co for v in m_cur.vertices]
                finally:
                    ev_cur.to_mesh_clear()
                return sum(1 for wp in pts_w if proxy_mod.bvh_signed_dist(bvh_col, wp)[0] < 0.0)

            assert _count_world_pen(cloth_sk, bvh_p_sk) > 0, "Expected initial cloth penetration!"
            rep_sk = soft_builder_mod.enforce_cloth_rest_clearance(
                bpy.context, sk_settings, [cloth_sk], min_gap_m=0.006, max_iters=6
            )
            assert rep_sk[cloth_sk.name]["pen_total"] == 0, f"SK=1.0 still penetrating: {rep_sk}"
            assert rep_sk[cloth_sk.name]["pushed_verts"] > 0
            # Independent exact bvh_signed_dist verification at sk.value=1.0!
            pen_at_1 = _count_world_pen(cloth_sk, bvh_p_sk)
            assert pen_at_1 == 0, f"Exact bvh_signed_dist found pen={pen_at_1} at sk.value=1.0!"

            # Relative shape key delta must remain invariant!
            max_rel_drift = max(
                ((sk_tight.data[i].co - sk_basis.data[i].co) - rel_deltas_before[i]).length
                for i in range(len(skc_mesh.vertices))
            )
            assert max_rel_drift < 1e-5, f"Relative SK delta drifted: {max_rel_drift:.3e}"

            # Toggle sk.value -> 0.0 AND 0.5: pen MUST remain 0 (exact bvh_signed_dist)!
            sk_tight.value = 0.0
            pen_at_0 = _count_world_pen(cloth_sk, bvh_p_sk)
            assert pen_at_0 == 0, f"P1-4 failure: toggling sk.value->0.0 re-introduced pen={pen_at_0}!"
            sk_tight.value = 0.5
            pen_at_05 = _count_world_pen(cloth_sk, bvh_p_sk)
            assert pen_at_05 == 0, f"P1-4 failure: sk.value=0.5 has pen={pen_at_05}!"

            # 15C: P1-D 40-deg concave V-groove & 40-deg convex ridge crease SDF probes
            def _make_prism_bvh(poly_xy: list[tuple[float, float]]):
                bm_p = bmesh.new()
                n_p = len(poly_xy)
                bot = [bm_p.verts.new((x, y, -0.20)) for x, y in poly_xy]
                top = [bm_p.verts.new((x, y, 0.20)) for x, y in poly_xy]
                bm_p.faces.new(list(reversed(bot)))
                bm_p.faces.new(top)
                for k in range(n_p):
                    kn = (k + 1) % n_p
                    bm_p.faces.new((bot[k], bot[kn], top[kn], top[k]))
                bmesh.ops.triangulate(bm_p, faces=bm_p.faces)
                proxy_mod.ensure_outward_normals(bm_p)
                bm_p.faces.index_update()
                assert all(len(e.link_faces) == 2 for e in bm_p.edges), "Prism must be watertight!"
                fverts = [tuple(v.co.copy() for v in f.verts) for f in bm_p.faces]
                bvh_p = BVHTree.FromBMesh(bm_p)
                bm_p.free()
                return bvh_p, fverts

            dx_40 = 0.15 * math.tan(math.radians(20.0))
            # 40-deg concave V-groove carved into +Y face (apex at (0.0, 0.05))
            bvh_vgroove, fv_vgroove = _make_prism_bvh(
                [
                    (-0.20, -0.20),
                    (0.20, -0.20),
                    (0.20, 0.20),
                    (dx_40, 0.20),
                    (0.0, 0.05),
                    (-dx_40, 0.20),
                    (-0.20, 0.20),
                ]
            )
            # 40-deg convex ridge pointing to (0.0, 0.20)
            bvh_ridge, fv_ridge = _make_prism_bvh(
                [
                    (-0.20, -0.20),
                    (0.20, -0.20),
                    (dx_40, 0.05),
                    (0.0, 0.20),
                    (-dx_40, 0.05),
                ]
            )

            vgroove_probes = [
                Vector((0.0, 0.047, 0.0)),      # inside solid below concave apex
                Vector((0.0025, 0.0485, 0.0)),  # inside solid right of apex (dot > +0.6 on opposite wall!)
                Vector((-0.0025, 0.0485, 0.0)), # inside solid left of apex
                Vector((0.0015, 0.0475, 0.0)),  # inside solid near apex
                Vector((0.0, 0.054, 0.0)),      # outside in air notch
                Vector((0.0, -0.205, 0.0)),     # outside flat face
            ]
            ridge_probes = [
                Vector((0.0, 0.203, 0.0)),      # outside above convex apex
                Vector((0.0025, 0.2015, 0.0)),  # outside right of apex (dot < -0.6 on opposite wall!)
                Vector((-0.0025, 0.2015, 0.0)), # outside left of apex
                Vector((0.0015, 0.2025, 0.0)),  # outside near apex
                Vector((0.0, 0.195, 0.0)),      # inside solid below ridge apex
                Vector((0.0, -0.195, 0.0)),     # inside flat face
            ]

            crease_hits = 0
            for label, bvh_chk, fverts_chk, pts_chk in (
                ("40deg_concave_vgroove", bvh_vgroove, fv_vgroove, vgroove_probes),
                ("40deg_convex_ridge", bvh_ridge, fv_ridge, ridge_probes),
            ):
                for pt in pts_chk:
                    sd_ex, loc_ex, _ = proxy_mod.bvh_signed_dist(bvh_chk, pt)
                    sd_f1, loc_f1, push_f1 = proxy_mod.bvh_signed_dist_fast(
                        bvh_chk, pt, face_verts=fverts_chk
                    )
                    sd_f2, loc_f2, push_f2 = soft_builder_mod._bvh_signed_dist_fast(
                        bvh_chk, pt, face_verts=fverts_chk
                    )
                    assert abs(sd_f1 - sd_ex) < 1e-6, (
                        f"P1-D {label} proxy fast mismatch at {pt}: fast={sd_f1:.6f}, exact={sd_ex:.6f}"
                    )
                    assert abs(sd_f2 - sd_ex) < 1e-6, (
                        f"P1-D {label} cage fast mismatch at {pt}: fast={sd_f2:.6f}, exact={sd_ex:.6f}"
                    )
                    if sd_ex < -1e-4:
                        # Inside escape push MUST point toward closest surface point, never deeper!
                        assert float(push_f1.dot(loc_f1 - pt)) > 0.0, (
                            f"P1-D {label} inverted inside push at {pt}: push={push_f1}, to_surf={loc_f1 - pt}"
                        )
                        assert float(push_f2.dot(loc_f2 - pt)) > 0.0
                    # Confirm probes actually hit crease edges (barycentric min < 1e-3)
                    loc_n, _, idx_n, _ = bvh_chk.find_nearest(pt)
                    if idx_n is not None and 0 <= idx_n < len(fverts_chk):
                        tri = fverts_chk[idx_n]
                        if proxy_mod._tri_barycentric_min(loc_n, tri[0], tri[1], tri[2]) < 1e-3:
                            crease_hits += 1
            assert crease_hits >= 4, f"Expected >=4 crease edge hits in probes, got {crease_hits}"

            # 15B: 90-degree posed Armature at frame_start (tests LBS inverse!)
            arm90_data = bpy.data.armatures.new("Posed90_Arm")
            arm90 = bpy.data.objects.new("Posed90_Arm", arm90_data)
            bpy.context.collection.objects.link(arm90)
            bpy.context.view_layer.objects.active = arm90
            bpy.ops.object.mode_set(mode="EDIT")
            b90_root = arm90_data.edit_bones.new("Root")
            b90_root.head, b90_root.tail = (0.0, 0.0, 0.0), (0.0, 0.0, 0.8)
            b90_chest = arm90_data.edit_bones.new("Chest")
            b90_chest.head, b90_chest.tail = (0.0, 0.0, 0.8), (0.0, 0.0, 1.5)
            b90_chest.parent = b90_root
            bpy.ops.object.mode_set(mode="OBJECT")

            pb90_chest = arm90.pose.bones["Chest"]
            pb90_chest.rotation_mode = "XYZ"
            pb90_chest.rotation_euler = (0.0, 0.0, math.radians(90.0))
            pb90_chest.keyframe_insert("rotation_euler", frame=frame_start)

            bm_col90 = bmesh.new()
            bmesh.ops.create_cube(bm_col90, size=1.0)
            bmesh.ops.subdivide_edges(bm_col90, edges=list(bm_col90.edges), cuts=4, use_grid_fill=True)
            for v in bm_col90.verts:
                v.co.x *= 0.30
                v.co.y *= 0.24
                v.co.z = 1.15 + v.co.z * 0.50
            col90_mesh = bpy.data.meshes.new("Posed90_Collider_Mesh")
            bm_col90.to_mesh(col90_mesh)
            bm_col90.free()
            col90 = bpy.data.objects.new("Posed90_Collider", col90_mesh)
            bpy.context.collection.objects.link(col90)
            col90.parent = arm90
            col90.vertex_groups.new(name="Chest").add(
                list(range(len(col90_mesh.vertices))), 1.0, "REPLACE"
            )
            col90.modifiers.new("Armature", "ARMATURE").object = arm90

            # Cloth grid placed 15mm inside bind front wall (y = -0.105 vs collider front y = -0.120).
            # At 90-deg Z pose, bind -Y maps to world +X; without LBS inverse, pushes go sideways!
            bm_cl90 = bmesh.new()
            bmesh.ops.create_grid(bm_cl90, x_segments=6, y_segments=6, size=0.5)
            for v in bm_cl90.verts:
                gx, gy = v.co.x, v.co.y
                v.co.x = gx * 0.22
                v.co.y = -0.105
                v.co.z = 1.15 + gy * 0.30
            cl90_mesh = bpy.data.meshes.new("Posed90_Cloth_Mesh")
            bm_cl90.to_mesh(cl90_mesh)
            bm_cl90.free()
            cl90 = bpy.data.objects.new("Posed90_Cloth", cl90_mesh)
            bpy.context.collection.objects.link(cl90)
            cl90.parent = arm90
            cl90.vertex_groups.new(name="Chest").add(
                list(range(len(cl90_mesh.vertices))), 1.0, "REPLACE"
            )
            cl90.modifiers.new("Armature", "ARMATURE").object = arm90

            bpy.context.scene.frame_set(frame_start)
            bpy.context.view_layer.update()
            dg90 = bpy.context.evaluated_depsgraph_get()
            ev_c90 = col90.evaluated_get(dg90)
            m_c90 = ev_c90.to_mesh()
            bm_b90 = bmesh.new()
            try:
                bm_b90.from_mesh(m_c90)
            finally:
                ev_c90.to_mesh_clear()
            bm_b90.transform(col90.matrix_world)
            proxy_mod.ensure_outward_normals(bm_b90)
            bvh90 = BVHTree.FromBMesh(bm_b90)
            bm_b90.free()

            assert _count_world_pen(cl90, bvh90) > 0, "Expected initial 90-deg posed penetration!"
            posed_settings = SimpleNamespace(
                proxy_collider=col90,
                soft_items=[],
                frame_start=frame_start,
            )
            rep90 = soft_builder_mod.enforce_cloth_rest_clearance(
                bpy.context, posed_settings, [cl90], min_gap_m=0.006, max_iters=6
            )
            assert rep90[cl90.name]["pen_total"] == 0, f"P1-5 90-deg pose failed: {rep90}"
            assert rep90[cl90.name]["pushed_verts"] > 0
            assert _count_world_pen(cl90, bvh90) == 0, "Independent world BVH check found pen > 0!"
            print(
                f"[PASS] 15. P1-4/P1-5/P1-D enforce_cloth_rest_clearance & 40-deg crease SDF verified "
                f"(RelSK 1.0/0.5/0.0 exact pen=0; 90-deg pose pen=0, min={rep90[cl90.name]['min_overall_mm']}mm; "
                f"crease_hits={crease_hits})"
            )

            # ------------------------------------------------------------------
            # 16. P1-6: Stale cross-job message dropped by _poll_watcher_timer
            # ------------------------------------------------------------------
            stale_test_outbox = tmp_dir / "active_job_outbox"
            stale_test_outbox.mkdir(parents=True, exist_ok=True)
            settings.active_job_id = "active_job_1234"
            settings.is_running = True
            settings.progress = 0.42
            settings.status_text = "[solving] active"
            ops_mod._start_job_watcher(bpy.context.scene.name, "active_job_1234", stale_test_outbox)
            try:
                ops_mod._WATCHER.event_queue.put(
                    {
                        "kind": "status",
                        "job_id": "stale_old",
                        "state": "solving",
                        "progress": 0.99,
                        "message": "stale status",
                    }
                )
                ops_mod._WATCHER.event_queue.put(
                    {
                        "kind": "error",
                        "job_id": "stale_old",
                        "message": "stale crash",
                    }
                )
                ops_mod._WATCHER.event_queue.put(
                    {
                        "kind": "done",
                        "job_id": "stale_old",
                        "outbox_dir": str(outbox_dir_1),
                    }
                )
                t_res = ops_mod._poll_watcher_timer()
                assert t_res == 0.25, f"Stale messages stopped active watcher timer: {t_res}"
                assert settings.is_running is True, "Stale message cleared active is_running!"
                assert abs(settings.progress - 0.42) < 1e-6, (
                    f"Stale message mutated progress: {settings.progress}"
                )
                assert settings.status_text == "[solving] active", (
                    f"Stale message mutated status_text: {settings.status_text}"
                )

                # Matching job_id message MUST still be processed cleanly
                ops_mod._WATCHER.event_queue.put(
                    {
                        "kind": "status",
                        "job_id": "active_job_1234",
                        "state": "solving",
                        "progress": 0.77,
                        "message": "active update",
                    }
                )
                t_res2 = ops_mod._poll_watcher_timer()
                assert t_res2 == 0.25
                assert abs(settings.progress - 0.77) < 1e-6
                assert "active update" in settings.status_text
            finally:
                ops_mod.stop_active_watcher()
                settings.is_running = False
            print("[PASS] 16. P1-6 stale cross-job message (job_id='stale_old') cleanly dropped")

            # ------------------------------------------------------------------
            # 17. P2: resolve_gpudock_work_dir ignores sync_dir & nedo.sync_scene_frames
            # ------------------------------------------------------------------
            ext_sync = tmp_dir / "external_drive_sync"
            iso_cache = tmp_dir / "isolated_local_cache"
            settings.sync_dir = str(ext_sync)
            settings.cache_dir = str(iso_cache)
            gd_work = Path(gpudock_client_mod.resolve_gpudock_work_dir(bpy.context, settings)).resolve()
            assert gd_work == (iso_cache / "_gpudock_work").resolve(), (
                f"Expected isolated cache work dir, got {gd_work}"
            )
            assert str(ext_sync.resolve()) not in str(gd_work), (
                f"resolve_gpudock_work_dir leaked settings.sync_dir: {gd_work}"
            )

            bpy.context.scene.frame_start = 24
            bpy.context.scene.frame_end = 180
            settings.frame_start = 1
            settings.frame_end = 120
            res_sync_fr = bpy.ops.nedo.sync_scene_frames()
            assert "FINISHED" in res_sync_fr, f"nedo.sync_scene_frames failed: {res_sync_fr}"
            assert settings.frame_start == 24 and settings.frame_end == 180, (
                f"Expected 24..180, got {settings.frame_start}..{settings.frame_end}"
            )
            print("[PASS] 17. P2 resolve_gpudock_work_dir isolation & nedo.sync_scene_frames verified")

            # ------------------------------------------------------------------
            # 18. P1-7: load_post .blend save/open recovery:
            #     18A: FOLDER_SYNC inbox-only job (before outbox exists) re-attaches watcher!
            #     18B: GPUDOCK_DIRECT resets is_running -> False while preserving ui_language='EN'!
            # ------------------------------------------------------------------
            assert ops_mod._on_load_post in bpy.app.handlers.load_post, (
                "_on_load_post handler not registered in bpy.app.handlers.load_post!"
            )

            # 18A: FOLDER_SYNC inbox-only job (no outbox/<job_id> dir yet)
            fs_sync_root = tmp_dir / "folder_sync_reload"
            fs_job_id = "foldersync_inbox_only_01"
            (fs_sync_root / "inbox" / fs_job_id).mkdir(parents=True, exist_ok=True)
            assert not (fs_sync_root / "outbox" / fs_job_id).exists()
            settings.execution_mode = "FOLDER_SYNC"
            settings.sync_dir = str(fs_sync_root)
            settings.active_job_id = fs_job_id
            settings.is_running = True
            settings.ui_language = "EN"

            fs_blend = tmp_dir / "reload_foldersync_inbox_only.blend"
            bpy.ops.wm.save_as_mainfile(filepath=str(fs_blend))
            assert fs_blend.is_file()

            bpy.ops.wm.open_mainfile(filepath=str(fs_blend))
            fs_reloaded = bpy.context.scene.nedo_settings
            try:
                assert fs_reloaded.is_running is True, (
                    f"FOLDER_SYNC inbox-only job should keep is_running=True, got status={fs_reloaded.status_text}"
                )
                assert "Resuming" in fs_reloaded.status_text, (
                    f"Expected Resuming status for FOLDER_SYNC, got {fs_reloaded.status_text}"
                )
                assert fs_reloaded.ui_language == "EN"
                assert ops_mod._WATCHER.job_id == fs_job_id, (
                    f"Expected watcher re-attached to {fs_job_id}, got {ops_mod._WATCHER.job_id}"
                )
                assert ops_mod._WATCHER.thread is not None and ops_mod._WATCHER.thread.is_alive(), (
                    "FOLDER_SYNC watcher thread did not start on load_post!"
                )
                assert bpy.app.timers.is_registered(ops_mod._poll_watcher_timer), (
                    "Persistent watcher timer not registered after FOLDER_SYNC load_post!"
                )
            finally:
                ops_mod.stop_active_watcher()

            # 18B: GPUDOCK_DIRECT resets is_running -> False & preserves ui_language='EN'
            fs_reloaded.execution_mode = "GPUDOCK_DIRECT"
            fs_reloaded.active_job_id = "saved_stale_job_01"
            fs_reloaded.is_running = True
            fs_reloaded.ui_language = "EN"

            saved_blend = tmp_dir / "reload_recovery_test.blend"
            bpy.ops.wm.save_as_mainfile(filepath=str(saved_blend))
            assert saved_blend.is_file()

            bpy.ops.wm.open_mainfile(filepath=str(saved_blend))
            reloaded_settings = bpy.context.scene.nedo_settings
            assert reloaded_settings.is_running is False, (
                f"P1-7 failure: is_running stayed True after .blend reload! status={reloaded_settings.status_text}"
            )
            assert reloaded_settings.ui_language == "EN", (
                f"Expected ui_language='EN' to persist across reload, got {reloaded_settings.ui_language}"
            )
            assert i18n_mod.tr(bpy.context, "btn_auto_build") == "Auto-Build Soft Cages & Proxy"
            assert "Previous session ended" in reloaded_settings.status_text, (
                f"Unexpected recovery status_text: {reloaded_settings.status_text}"
            )
            print(
                "[PASS] 18. P1-7 load_post .blend save/open recovery verified "
                "(FOLDER_SYNC inbox-only re-attached; GPUDOCK_DIRECT is_running->False, ui_language='EN')"
            )
    finally:
        if not already_registered:
            ext_pkg.unregister()
            # Second unregister call must be cleanly idempotent (no RuntimeError!)
            ext_pkg.unregister()
            print("[PASS] 19. Clean idempotent unregister completed")
        else:
            print("[PASS] 19. Pre-enabled user_default extension left intact cleanly")

    print("ALL HEADLESS BLENDER 5.4 INTEGRATION TESTS PASSED!")


if __name__ == "__main__":
    main()
