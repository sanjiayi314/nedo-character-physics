# SPDX-License-Identifier: Apache-2.0
"""Headless Blender 4.2+/5.x integration tests for nedo_blender v0.4.0.

Guards `bpy`/`bmesh` cleanly via `pytest.importorskip("bpy")` so plain `pytest`
skips this module without errors or warnings, while Blender runs it directly:

    blender --background --factory-startup --python-exit-code 1 \
        --python tests/test_blender_v030_headless.py
    blender --background --python-exit-code 1 \
        --python tests/test_blender_v030_headless.py
"""

from __future__ import annotations

try:
    import bmesh
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
except ImportError:
    import pytest

    pytest.importorskip("bpy")
    raise

import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _resolve_blender_nedo_package() -> tuple[object, bool]:
    """Return `(package_module, already_registered_by_blender)`."""
    already_registered = hasattr(bpy.types.Scene, "nedo_settings")
    if already_registered:
        for mod_name, mod in list(sys.modules.items()):
            if mod is not None and (
                mod_name == "blender_nedo" or mod_name.endswith(".blender_nedo")
            ):
                return mod, True
    import blender_nedo

    return blender_nedo, already_registered


def _eval_local_vertices(obj: bpy.types.Object, frame: int) -> np.ndarray:
    bpy.context.scene.frame_set(frame)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    mesh = ev.to_mesh()
    try:
        nv = len(mesh.vertices)
        buf = np.empty(nv * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", buf)
        return buf.reshape((nv, 3)).copy()
    finally:
        ev.to_mesh_clear()


def _extract_vgroup_weights(obj: bpy.types.Object, vg_name: str) -> np.ndarray:
    nv = len(obj.data.vertices)
    out = np.zeros(nv, dtype=np.float32)
    if not vg_name or vg_name not in obj.vertex_groups:
        return out
    idx = obj.vertex_groups[vg_name].index
    for i, v in enumerate(obj.data.vertices):
        for g in v.groups:
            if g.group == idx:
                out[i] = float(g.weight)
                break
    return out


def _measure_cloth_penetration(
    context: bpy.types.Context,
    settings,
    cloth_obj: bpy.types.Object,
    proxy_mod,
) -> tuple[int, float]:
    """Return `(pen_total, min_overall_mm)` for `cloth_obj` against proxy + soft cages at frame_start."""
    scene = context.scene
    orig_frame = scene.frame_current
    colliders: list[bpy.types.Object] = []
    if settings.proxy_collider is not None and settings.proxy_collider.type == "MESH":
        colliders.append(settings.proxy_collider)
    for s_item in settings.soft_items:
        if s_item.cage_obj is not None and s_item.cage_obj.type == "MESH":
            colliders.append(s_item.cage_obj)

    saved = proxy_mod.disable_export_modifiers([cloth_obj, *colliders])
    try:
        scene.frame_set(int(settings.frame_start))
        context.view_layer.update()
        dg = context.evaluated_depsgraph_get()

        ev_c = cloth_obj.evaluated_get(dg)
        m_c = ev_c.to_mesh()
        try:
            cloth_world = [cloth_obj.matrix_world @ v.co for v in m_c.vertices]
        finally:
            ev_c.to_mesh_clear()

        pen_total = 0
        min_overall_mm = 1.0e9
        for col in colliders:
            ev = col.evaluated_get(dg)
            m = ev.to_mesh()
            bm = bmesh.new()
            try:
                bm.from_mesh(m)
            finally:
                ev.to_mesh_clear()
            try:
                bm.transform(col.matrix_world)
                bmesh.ops.triangulate(bm, faces=bm.faces, quad_method="BEAUTY")
                proxy_mod.ensure_outward_normals(bm)
                bvh = BVHTree.FromBMesh(bm)
            finally:
                bm.free()

            for wp in cloth_world:
                sd_mm = proxy_mod.bvh_signed_dist(bvh, wp)[0] * 1000.0
                if sd_mm < 0.0:
                    pen_total += 1
                if sd_mm < min_overall_mm:
                    min_overall_mm = sd_mm
        return pen_total, (0.0 if min_overall_mm > 1.0e8 else float(min_overall_mm))
    finally:
        proxy_mod.restore_modifiers(saved)
        scene.frame_set(orig_frame)
        context.view_layer.update()


def _measure_max_skin_outside_mm(
    body_obj: bpy.types.Object,
    cage_obj: bpy.types.Object,
    target_vgroup: str,
    proxy_mod,
) -> float:
    """Measure maximum distance (mm) any `target_vgroup > 0` skin vertex sits outside `cage_obj`."""
    bm = bmesh.new()
    try:
        bm.from_mesh(cage_obj.data)
        proxy_mod.ensure_outward_normals(bm)
        bvh = BVHTree.FromBMesh(bm)
    finally:
        bm.free()

    weights = _extract_vgroup_weights(body_obj, target_vgroup)
    active = np.flatnonzero(weights > 0.0)
    assert len(active) > 0, f"No weighted vertices in target_vgroup={target_vgroup!r}"
    max_out_mm = 0.0
    for vi in active:
        sd_m, _, _ = proxy_mod.bvh_signed_dist(bvh, Vector(body_obj.data.vertices[int(vi)].co))
        if sd_m > 0.0:
            max_out_mm = max(max_out_mm, float(sd_m * 1000.0))
    return round(max_out_mm, 3)


def _create_dummy_cube(name: str) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=0.2)
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def _test_sliders_presets_mirror_and_env(
    pkg_name: str,
    props_mod,
    gd_mod,
) -> None:
    """Verify v0.3.0 bounded sliders, preset<->kPa sync, L<->R mirroring, and local env probe."""
    scene = bpy.context.scene
    settings = scene.nedo_settings

    # 1. Schema & standalone bundled-runtime check
    prefs_props = props_mod.NedoAddonPreferences.bl_rna.properties
    scene_props = props_mod.NedoSceneSettings.bl_rna.properties
    soft_props = props_mod.NedoSoftItem.bl_rna.properties

    assert "local_python_path" in prefs_props
    assert "local_device" in prefs_props
    assert "api_token" in prefs_props
    assert "local_status_text" in scene_props
    assert "auto_cage_young_kpa" in scene_props
    assert "soft_mirror_sync" in scene_props
    assert "soft_cache_influence" in scene_props
    assert "young_modulus_kpa" in soft_props
    assert abs(float(settings.recess_depth) - 0.024) < 1e-6, f"Expected recess_depth=0.024, got {settings.recess_depth}"
    assert abs(float(settings.auto_cage_voxel_size) - 0.0065) < 1e-6, (
        f"Expected auto_cage_voxel_size=0.0065, got {settings.auto_cage_voxel_size}"
    )
    assert abs(float(settings.cloth_clearance_gap_mm) - 2.5) < 1e-4, (
        f"Expected cloth_clearance_gap_mm=2.5, got {settings.cloth_clearance_gap_mm}"
    )

    i18n_mod = importlib.import_module(f"{pkg_name}.i18n")
    exec_ids = [item[0] for item in i18n_mod.get_enum_items("execution_mode", bpy.context)]
    assert exec_ids == ["GPUDOCK_DIRECT", "FOLDER_SYNC", "LOCAL_SOLVE"], f"Unexpected modes: {exec_ids}"
    settings.execution_mode = "LOCAL_SOLVE"
    assert settings.execution_mode == "LOCAL_SOLVE"
    settings.execution_mode = "GPUDOCK_DIRECT"

    if pkg_name.startswith("bl_ext."):
        prev_env = os.environ.pop("NEDO_REPO_DIR", None)
        try:
            resolved = Path(gd_mod.resolve_nedo_repo_dir(bpy.context))
            assert resolved.name == "_bundled_runtime", (
                f"Installed extension must resolve _bundled_runtime, got {resolved}"
            )
            assert (resolved / "worker" / "local_runner.py").is_file()
            assert (resolved / "nedo_hybrid" / "runner.py").is_file()
        finally:
            if prev_env is not None:
                os.environ["NEDO_REPO_DIR"] = prev_env
    print(f"[PASS] 1. v0.3.0 schema & standalone runtime check (pkg={pkg_name})")

    # 2. auto_cage_preset <-> auto_cage_young_kpa bidirectional sync
    settings.auto_cage_preset = "SOFT_4KPA"
    assert abs(settings.auto_cage_young_kpa - 4.0) < 1e-4
    settings.auto_cage_preset = "FIRM_15KPA"
    assert abs(settings.auto_cage_young_kpa - 15.0) < 1e-4
    settings.auto_cage_young_kpa = 6.5
    assert settings.auto_cage_preset == "CUSTOM"
    assert abs(settings.auto_cage_young_kpa - 6.5) < 1e-4
    # Clamping bounds [1.0, 100.0]
    settings.auto_cage_young_kpa = 0.05
    assert abs(settings.auto_cage_young_kpa - 1.0) < 1e-4
    settings.auto_cage_young_kpa = 999.0
    assert abs(settings.auto_cage_young_kpa - 100.0) < 1e-4
    settings.auto_cage_preset = "FIRM_13KPA"
    assert abs(settings.auto_cage_young_kpa - 13.5) < 1e-4

    # 3. NedoSoftItem bounded slider + preset <-> kPa + L<->R mirroring & isolation
    cage_l = _create_dummy_cube("NeDO_Cage_Bust_L")
    cage_r = _create_dummy_cube("NeDO_Cage_Bust_R")
    cage_other = _create_dummy_cube("NeDO_Cage_Glutes_L")

    settings.soft_items.clear()
    s_l = settings.soft_items.add()
    s_l.cage_obj = cage_l
    s_l.target_vgroup = "NeDO_Soft_Bust_L"
    s_r = settings.soft_items.add()
    s_r.cage_obj = cage_r
    s_r.target_vgroup = "NeDO_Soft_Bust_R"
    s_g = settings.soft_items.add()
    s_g.cage_obj = cage_other
    s_g.target_vgroup = "NeDO_Soft_Glutes_L"

    settings.soft_mirror_sync = True

    # Bounds clamping on young_modulus_kpa (1.0 .. 100.0)
    s_l.young_modulus_kpa = 0.2
    assert abs(s_l.young_modulus_kpa - 1.0) < 1e-4
    assert abs(s_l.young_modulus - 1000.0) < 1e-2
    assert abs(s_r.young_modulus_kpa - 1.0) < 1e-4
    assert abs(s_r.young_modulus - 1000.0) < 1e-2
    assert abs(s_g.young_modulus_kpa - 13.5) < 1e-4, "Non-twin glute cage must not mirror bust edits"

    s_l.young_modulus_kpa = 250.0
    assert abs(s_l.young_modulus_kpa - 100.0) < 1e-4
    assert abs(s_l.young_modulus - 100000.0) < 1e-1
    assert abs(s_r.young_modulus_kpa - 100.0) < 1e-4

    # Preset -> kPa + Pa + density mirror sync
    s_r.preset = "MEDIUM_8KPA"
    assert abs(s_r.young_modulus_kpa - 8.0) < 1e-4
    assert abs(s_r.young_modulus - 8000.0) < 1e-2
    assert abs(s_r.density - 980.0) < 1e-2
    assert s_l.preset == "MEDIUM_8KPA"
    assert abs(s_l.young_modulus_kpa - 8.0) < 1e-4
    assert abs(s_l.young_modulus - 8000.0) < 1e-2
    assert abs(s_l.density - 980.0) < 1e-2

    # Custom slider edit switches both twins to CUSTOM
    s_l.young_modulus_kpa = 11.4
    assert s_l.preset == "CUSTOM" and s_r.preset == "CUSTOM"
    assert abs(s_l.young_modulus - 11400.0) < 1e-1
    assert abs(s_r.young_modulus - 11400.0) < 1e-1

    # Density mirroring
    s_l.density = 1080.0
    assert abs(s_r.density - 1080.0) < 1e-2
    assert abs(s_g.density - 960.0) < 1e-2

    # Programmatic high/low Pa clamps BOTH young_modulus [1000, 100000] and young_modulus_kpa [1, 100] in strict sync
    s_l.young_modulus = 220000.0
    assert abs(s_l.young_modulus - 100000.0) < 1e-1
    assert abs(s_l.young_modulus_kpa - 100.0) < 1e-4
    assert abs(s_r.young_modulus - 100000.0) < 1e-1
    assert abs(s_r.young_modulus_kpa - 100.0) < 1e-4
    s_l.young_modulus = 500.0
    assert abs(s_l.young_modulus - 1000.0) < 1e-1
    assert abs(s_l.young_modulus_kpa - 1.0) < 1e-4
    assert abs(s_r.young_modulus - 1000.0) < 1e-1

    # Disable mirror sync -> independent L/R editing
    settings.soft_mirror_sync = False
    s_l.preset = "SOFT_4KPA"
    assert abs(s_l.young_modulus_kpa - 4.0) < 1e-4
    assert abs(s_r.young_modulus - 1000.0) < 1e-1
    settings.soft_mirror_sync = True

    print("[PASS] 2. Bounded kPa slider, preset<->kPa sync, and L<->R mirror sync verified")

    # 4. nedo.check_local_env operator & probe_local_env diagnostics (no silent mock fallback)
    ok_env, msg_env, info_env = gd_mod.probe_local_env(bpy.context)
    res_env = bpy.ops.nedo.check_local_env()
    assert settings.local_status_text, "local_status_text must be populated by nedo.check_local_env"
    assert info_env.get("python_resolved"), f"Expected resolved local python: {info_env}"
    if ok_env:
        assert "FINISHED" in res_env
        assert info_env.get("full_gpu_nedo") is True
    else:
        assert "CANCELLED" in res_env
        assert "Colab" in msg_env, f"Expected Colab Direct guidance when local CUDA/NeDO unavailable, got: {msg_env!r}"
    print(f"[PASS] 3. nedo.check_local_env verified (ok={ok_env}, msg={msg_env!r})")


def _test_showcase_character_local_solve_e2e(
    ext_pkg,
    pkg_name: str,
    exporter_mod,
    importer_mod,
    gd_mod,
    proxy_mod,
) -> None:
    """Full E2E pipeline on procedural showcase character via REAL `worker/local_runner.py`."""
    from scripts import generate_demo_character as gen_demo

    # 1. Generate copyright-free procedural showcase character (12 frames, with rest overlap)
    demo_res = gen_demo.build_demo_scene(
        frames=12,
        with_rest_overlap=True,
        run_nedo_setup=False,
    )
    # `build_demo_scene` calls `read_factory_settings(use_empty=True)`; ensure ext_pkg stays registered
    if not hasattr(bpy.types.Scene, "nedo_settings"):
        ext_pkg.register()

    body_obj = demo_res["body_obj"]
    dress_obj = demo_res["dress_obj"]
    body_stats = demo_res["body_stats"]
    dress_stats = demo_res["dress_stats"]

    assert body_stats["verts"] > 10_000
    assert body_stats["boundary_edges"] == 0
    assert body_stats["non_manifold_edges"] == 0
    assert dress_stats["verts"] > 1_000
    assert dress_stats["non_manifold_edges"] == 0
    print(
        f"[PASS] 4. Procedural showcase character generated "
        f"(body={body_stats['verts']}v watertight, dress={dress_stats['verts']}v)"
    )

    scene = bpy.context.scene
    settings = scene.nedo_settings
    settings.body_object = body_obj
    settings.frame_start = 1
    settings.frame_end = 12
    settings.auto_cage_region = "BUST_AUTO"
    settings.auto_cage_rebuild_proxy = True
    settings.auto_cage_young_kpa = 6.5  # custom kPa handoff test!
    assert settings.auto_cage_preset == "CUSTOM"
    settings.cloth_clearance_gap_mm = 2.5
    settings.substeps = 2
    settings.iterations = 30  # P0-2 minimum required by preflight
    settings.execution_mode = "LOCAL_SOLVE"

    settings.cloth_items.clear()
    c_item = settings.cloth_items.add()
    c_item.obj = dress_obj
    c_item.preset = "SILK"
    c_item.pin_vgroup = "Pin"
    settings.cloth_active_index = 0

    # 2. One-click Auto-Build Soft Cages + auto_cage_young_kpa handoff verification
    res_auto = bpy.ops.nedo.auto_build_soft_cages()
    assert "FINISHED" in res_auto, f"auto_build_soft_cages failed: {res_auto}"
    assert settings.proxy_collider is not None
    assert len(settings.soft_items) == 2, f"Expected 2 bust cages, got {len(settings.soft_items)}"

    auto_rep = json.loads(settings.last_report_json)
    assert len(auto_rep.get("cages", [])) == 2
    for c_stat in auto_rep["cages"]:
        assert float(c_stat["front_overhang_mm"]) <= 4.5, f"Cage front overhang too large: {c_stat}"
        assert float(c_stat["rigid_shift_mm"]) <= 0.1, f"Non-zero rigid shift: {c_stat}"
        assert float(c_stat["max_skin_outside_mm"]) == 0.0, f"Skin outside cage: {c_stat}"
        assert float(c_stat["min_proxy_clearance_mm"]) >= 4.0, f"Proxy clearance too small: {c_stat}"
        assert float(c_stat["min_interior_dihedral_deg"]) >= 25.0 and int(c_stat["sharp_edges_lt25"]) == 0, c_stat

    for s_item in settings.soft_items:
        assert s_item.cage_obj is not None
        assert abs(s_item.young_modulus_kpa - 6.5) < 1e-4, (
            f"auto_cage_young_kpa handoff failed on {s_item.cage_obj.name}: {s_item.young_modulus_kpa}"
        )
        assert abs(s_item.young_modulus - 6500.0) < 1e-1
        max_out_mm = _measure_max_skin_outside_mm(
            body_obj, s_item.cage_obj, s_item.target_vgroup, proxy_mod
        )
        assert max_out_mm == 0.0, (
            f"Expected max_skin_outside_mm == 0.0 on {s_item.cage_obj.name}, got {max_out_mm}"
        )
    print(
        f"[PASS] 5. Auto-Build Soft Cages verified (2 tight bust cages, "
        f"overhang={[c['front_overhang_mm'] for c in auto_rep['cages']]} mm, "
        f"rigid_shift={[c['rigid_shift_mm'] for c in auto_rep['cages']]} mm, "
        f"max_skin_outside_mm=0.0, auto_cage_young_kpa=6.5 kPa handoff)"
    )

    # 3. One-click helper mesh visibility toggle (`nedo.toggle_helpers`)
    helpers = [settings.proxy_collider] + [s.cage_obj for s in settings.soft_items if s.cage_obj is not None]
    assert all(not h.hide_viewport for h in helpers)
    res_hide = bpy.ops.nedo.toggle_helpers()
    assert "FINISHED" in res_hide
    assert all((not h.hide_viewport) and h.hide_get() and h.hide_render for h in helpers)
    res_show = bpy.ops.nedo.toggle_helpers()
    assert "FINISHED" in res_show
    assert all((not h.hide_viewport) and (not h.hide_get()) and h.hide_render and h.display_type == "WIRE" for h in helpers)
    print(f"[PASS] 6. nedo.toggle_helpers verified ({len(helpers)} helper meshes hide <-> wireframe show)")

    # 4. Cloth rest penetration before -> Clear Rest Penetration -> 0 penetration
    # Because tight skin-hugging cages only overhang ~2.7 mm beyond visible bust skin, the
    # +6.2 mm Showcase_Dress bodice clears them out of the box; indent the front bodice inward
    # by 8 mm if needed to exercise real cage-penetration clearance cleanly.
    pen_before, min_before_mm = _measure_cloth_penetration(bpy.context, settings, dress_obj, proxy_mod)
    if pen_before == 0:
        for v in dress_obj.data.vertices:
            if v.co.y < -0.08 and 1.14 <= v.co.z <= 1.29 and abs(v.co.x) <= 0.16:
                v.co.y += 0.008
        dress_obj.data.update()
        pen_before, min_before_mm = _measure_cloth_penetration(
            bpy.context, settings, dress_obj, proxy_mod
        )
    assert pen_before > 0, f"Expected initial rest overlap pen_before > 0, got {pen_before}"

    res_clear = bpy.ops.nedo.clear_cloth_penetration(all_garments=True)
    assert "FINISHED" in res_clear, f"clear_cloth_penetration failed: {res_clear}"

    pen_after, min_after_mm = _measure_cloth_penetration(bpy.context, settings, dress_obj, proxy_mod)
    assert pen_after == 0, f"Expected pen_after == 0, got {pen_after} (min={min_after_mm:.2f} mm)"
    print(
        f"[PASS] 7. Clear Rest Penetration verified: pen_before={pen_before} "
        f"(min={min_before_mm:.2f} mm) -> pen_after={pen_after} (min=+{min_after_mm:.2f} mm)"
    )

    # 5. Pre-Flight Check -> 0 errors
    ok_pf, errors_pf, warnings_pf = exporter_mod.run_preflight_checks(bpy.context, settings)
    assert ok_pf and len(errors_pf) == 0, f"Preflight errors: {errors_pf}"
    res_pf = bpy.ops.nedo.preflight_check()
    assert "FINISHED" in res_pf
    assert settings.last_preflight_ok is True
    print(f"[PASS] 8. Pre-Flight Check passed (errors=0, warnings={len(warnings_pf)})")

    # Record uncached animated mid-frame poses BEFORE solving/importing
    check_frame = 8
    orig_dress_mid = _eval_local_vertices(dress_obj, check_frame)
    orig_body_mid = _eval_local_vertices(body_obj, check_frame)
    soft_vg_masks = [
        _extract_vgroup_weights(body_obj, s.target_vgroup) > 0.5
        for s in settings.soft_items
    ]
    assert all(int(m.sum()) > 10 for m in soft_vg_masks)

    with tempfile.TemporaryDirectory(prefix="nedo_v030_e2e_") as tmp_str:
        tmp_dir = Path(tmp_str)
        work_dir = tmp_dir / "local_work"
        cache_dir = tmp_dir / "local_cache"
        settings.cache_dir = str(cache_dir)

        # 6. Export real job bundle
        job_id, inbox_job_dir = exporter_mod.export_job_bundle(bpy.context, settings, work_dir)
        assert (inbox_job_dir / "job.npz").is_file()
        assert (inbox_job_dir / "manifest.json").is_file()
        assert (inbox_job_dir / "ready.flag").is_file()
        exporter_mod.verify_manifest(inbox_job_dir)

        # Confirm exported job.npz carries 6500 Pa elasticity & substeps=2
        with np.load(inbox_job_dir / "job.npz", allow_pickle=False) as npz_data:
            cfg = json.loads(bytes(npz_data["config_json"].tolist()).decode("utf-8"))
        assert cfg["num_frames"] == 12
        assert cfg["solver"]["substeps"] == 2
        assert len(cfg["cloths"]) == 1
        assert len(cfg["softs"]) == 2
        assert all(abs(float(s["young_modulus"]) - 6500.0) < 1e-1 for s in cfg["softs"])

        # 7a. Verify `worker/local_runner.py --device auto` WITHOUT `--mock-solve` fails fast
        #     on non-CUDA / weights-missing hosts instead of silently returning fake mock output.
        repo_dir = gd_mod.resolve_nedo_repo_dir(bpy.context)
        assert repo_dir, "resolve_nedo_repo_dir() returned empty"
        runner_py = Path(repo_dir) / "worker" / "local_runner.py"
        assert runner_py.is_file(), f"Missing local_runner.py at {runner_py}"

        local_py = gd_mod.resolve_local_python(bpy.context)
        assert local_py, "resolve_local_python() returned empty"

        ok_local_gpu, _, _ = gd_mod.probe_local_env(bpy.context)
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        if not ok_local_gpu:
            guard_outbox = work_dir / "outbox" / f"{job_id}_guard"
            proc_guard = subprocess.run(
                [
                    local_py,
                    str(runner_py),
                    "--job-dir",
                    str(inbox_job_dir),
                    "--outbox-dir",
                    str(guard_outbox),
                    "--device",
                    "auto",
                ],
                cwd=repo_dir,
                capture_output=True,
                text=True,
                timeout=60,
                env=env,
            )
            assert proc_guard.returncode == 1, (
                f"Expected fail-fast rc=1 without CUDA/NeDO weights, got {proc_guard.returncode}"
            )
            assert not (guard_outbox / "done.flag").exists()
            guard_st = json.loads((guard_outbox / "status.json").read_text(encoding="utf-8"))
            assert guard_st["state"] == "failed" and "Colab Direct" in guard_st["message"]

        # 7b. Execute explicit `--mock-solve` (or real GPU when full local CUDA stack is installed)
        outbox_job_dir = work_dir / "outbox" / job_id
        t0 = time.monotonic()
        run_cmd = [
            local_py,
            str(runner_py),
            "--job-dir",
            str(inbox_job_dir),
            "--outbox-dir",
            str(outbox_job_dir),
            "--device",
            "auto" if ok_local_gpu else "cpu",
        ]
        if not ok_local_gpu:
            run_cmd.append("--mock-solve")
        proc = subprocess.run(
            run_cmd,
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=180,
            env=env,
        )
        elapsed = time.monotonic() - t0
        assert proc.returncode == 0, (
            f"local_runner.py failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

        # Verify outbox two-phase commit + SHA-256 manifest + real PyTorch verification
        assert (outbox_job_dir / "done.flag").is_file()
        assert (outbox_job_dir / "manifest.json").is_file()
        exporter_mod.verify_manifest(outbox_job_dir)

        status_data = json.loads((outbox_job_dir / "status.json").read_text(encoding="utf-8"))
        assert status_data["state"] == "done", f"Unexpected status: {status_data}"

        metrics_data = json.loads((outbox_job_dir / "metrics.json").read_text(encoding="utf-8"))
        assert metrics_data.get("torch_verified") is True or metrics_data.get("mode") == "gpu_nedo", (
            f"Expected real PyTorch verification in metrics.json, got: {metrics_data}"
        )

        for pc2_name, expected_nv in (
            ("cloth_0.pc2", len(dress_obj.data.vertices)),
            ("soft_0_body.pc2", len(body_obj.data.vertices)),
            ("soft_1_body.pc2", len(body_obj.data.vertices)),
        ):
            hdr, arr = importer_mod.read_pc2(outbox_job_dir / pc2_name)
            assert hdr["num_samples"] == 12
            assert hdr["num_points"] == expected_nv
            assert np.all(np.isfinite(arr))

        print(
            f"[PASS] 9. Real local_runner.py E2E solve succeeded in {elapsed:.2f}s "
            f"(runner={runner_py.parent.parent.name}, device={status_data.get('device')}, "
            f"torch_verified={metrics_data.get('torch_verified')}, "
            f"model_verts={metrics_data.get('model', {}).get('num_total_verts')})"
        )

        # 8. Import caches & verify non-zero deformation + live `soft_cache_influence` scaling
        settings.soft_cache_influence = 0.8
        attached = importer_mod.import_job_result(bpy.context, settings, outbox_job_dir)
        assert len(attached) == 3, f"Expected 3 attached caches, got {attached}"

        mc_cloth = dress_obj.modifiers.get("NeDO_Cloth_Cache")
        mc_soft0 = body_obj.modifiers.get("NeDO_SoftBody_Cache")
        mc_soft1 = body_obj.modifiers.get("NeDO_SoftBody_1_Cache")
        assert mc_cloth is not None and mc_soft0 is not None and mc_soft1 is not None
        assert abs(mc_cloth.factor - 1.0) < 1e-5
        assert abs(mc_soft0.factor - 0.8) < 1e-5
        assert abs(mc_soft1.factor - 0.8) < 1e-5

        # Live drag to 1.0 -> measure full cloth + soft-body L/R deformation
        settings.soft_cache_influence = 1.0
        assert abs(mc_soft0.factor - 1.0) < 1e-5
        assert abs(mc_soft1.factor - 1.0) < 1e-5
        assert abs(mc_cloth.factor - 1.0) < 1e-5

        eval_dress_10 = _eval_local_vertices(dress_obj, check_frame)
        eval_body_10 = _eval_local_vertices(body_obj, check_frame)
        assert np.all(np.isfinite(eval_dress_10)) and np.all(np.isfinite(eval_body_10))

        cloth_disp_mm = float(np.max(np.linalg.norm(eval_dress_10 - orig_dress_mid, axis=1)) * 1000.0)
        soft_disps_10 = [
            float(np.max(np.linalg.norm(eval_body_10[m] - orig_body_mid[m], axis=1)) * 1000.0)
            for m in soft_vg_masks
        ]
        assert cloth_disp_mm > 0.2, f"Expected non-zero cloth deformation, got {cloth_disp_mm:.4f} mm"
        assert all(d > 0.2 for d in soft_disps_10), (
            f"Expected non-zero soft-body L/R deformation, got {soft_disps_10} mm"
        )

        # Live drag to 0.5 -> verify exact linear 0.5x amplitude scaling on both soft modifiers!
        settings.soft_cache_influence = 0.5
        assert abs(mc_soft0.factor - 0.5) < 1e-5
        assert abs(mc_soft1.factor - 0.5) < 1e-5
        assert abs(mc_cloth.factor - 1.0) < 1e-5, "soft_cache_influence must NOT affect cloth cache"

        eval_body_05 = _eval_local_vertices(body_obj, check_frame)
        soft_disps_05 = [
            float(np.max(np.linalg.norm(eval_body_05[m] - orig_body_mid[m], axis=1)) * 1000.0)
            for m in soft_vg_masks
        ]
        for d10, d05 in zip(soft_disps_10, soft_disps_05):
            ratio = d05 / max(d10, 1e-9)
            assert abs(ratio - 0.5) < 0.05, f"Expected ~0.5x scaling, got {d05:.3f}/{d10:.3f} (ratio={ratio:.3f})"

        # Live drag to 0.0 -> body returns to exact uncached animated pose
        settings.soft_cache_influence = 0.0
        assert abs(mc_soft0.factor - 0.0) < 1e-5
        assert abs(mc_soft1.factor - 0.0) < 1e-5
        eval_body_00 = _eval_local_vertices(body_obj, check_frame)
        drift_00_mm = float(np.max(np.linalg.norm(eval_body_00 - orig_body_mid, axis=1)) * 1000.0)
        assert drift_00_mm < 0.01, f"Expected 0.0 drift at soft_cache_influence=0.0, got {drift_00_mm:.4f} mm"

        print(
            f"[PASS] 10. Verified non-zero deformation & live soft_cache_influence scaling: "
            f"cloth={cloth_disp_mm:.2f} mm, soft_L/R@1.0={[round(x, 2) for x in soft_disps_10]} mm, "
            f"soft_L/R@0.5={[round(x, 2) for x in soft_disps_05]} mm, drift@0.0={drift_00_mm:.4f} mm"
        )


def _test_v040_multimodel_hardening(ext_pkg, pkg_name: str, proxy_mod) -> None:
    """Verify Phase 2 / v0.4.0 hardening: KKBP keywords, multi-region Bust+Glutes recess, & SK-safe seam repair."""
    soft_mod = importlib.import_module(f"{pkg_name}.soft_cage_builder")
    from scripts import generate_demo_character as gen_demo

    # 1. KKBP / VRM / Romaji keyword & utility-mask exclusion checks
    for good_bust in ("cf_j_bust01_L", "cf_j_bnip02_R", "Nipple", "Nipple.001", "areola_l", "mune_r", "oppai_l"):
        assert soft_mod._matches_region_keywords(good_bust, "BUST_AUTO"), f"Expected BUST match: {good_bust}"
    for good_glute in ("cf_j_siri_L", "cf_j_siri_R", "shiri_l", "oshiri_r", "glute_l"):
        assert soft_mod._matches_region_keywords(good_glute, "GLUTES_AUTO"), f"Expected GLUTES match: {good_glute}"
    for bad_util in ("Breast Selection", "Nipple_Mask", "OH_Outline_VertexGroup", "Bust_Helper"):
        assert soft_mod._is_excluded_vg(bad_util), f"Expected excluded utility VG: {bad_util}"
    print("[PASS] 11. KKBP/VRM/Romaji keywords & utility-mask exclusion verified")

    # 2. Cumulative multi-region proxy recess (BUST_AUTO -> GLUTES_AUTO) + KKBP multi-bone summation
    demo_res = gen_demo.build_demo_scene(frames=12, with_rest_overlap=False, run_nedo_setup=False)
    if not hasattr(bpy.types.Scene, "nedo_settings"):
        ext_pkg.register()

    body_obj = demo_res["body_obj"]
    # Rename breast_l -> split cf_j_bust01_L (0.45) + cf_j_bust02_L (0.55) and glute -> cf_j_siri
    w_bl = _extract_vgroup_weights(body_obj, "breast_l")
    w_br = _extract_vgroup_weights(body_obj, "breast_r")
    body_obj.vertex_groups.remove(body_obj.vertex_groups["breast_l"])
    body_obj.vertex_groups.remove(body_obj.vertex_groups["breast_r"])
    soft_mod.set_vgroup_weights(body_obj, "cf_j_bust01_L", w_bl * 0.45)
    soft_mod.set_vgroup_weights(body_obj, "cf_j_bust02_L", w_bl * 0.55)
    soft_mod.set_vgroup_weights(body_obj, "cf_j_bust01_R", w_br * 0.45)
    soft_mod.set_vgroup_weights(body_obj, "cf_j_bust02_R", w_br * 0.55)
    body_obj.vertex_groups["glute_l"].name = "cf_j_siri_L"
    body_obj.vertex_groups["glute_r"].name = "cf_j_siri_R"

    settings = bpy.context.scene.nedo_settings
    settings.body_object = body_obj
    settings.soft_items.clear()
    settings.proxy_collider = None
    settings.auto_cage_region = "BUST_AUTO"
    settings.auto_cage_rebuild_proxy = True
    bust_res = soft_mod.auto_build_soft_cages(bpy.context, settings)
    bust_cages = [it.cage_obj for it in settings.soft_items if it.cage_obj is not None]
    assert len(bust_res["cages"]) == 2
    assert all(float(c["target_peak_weight"]) >= 0.95 for c in bust_res["cages"]), (
        f"Multi-bone chain summation failed: {bust_res['cages']}"
    )
    for bc in bust_res["cages"]:
        assert float(bc["front_overhang_mm"]) <= 4.5, f"Excessive bust front overhang: {bc}"
        assert float(bc["rigid_shift_mm"]) <= 0.1, f"Non-zero bust rigid shift: {bc}"
        assert float(bc["max_skin_outside_mm"]) == 0.0, f"Bust skin outside cage: {bc}"
        assert float(bc["min_proxy_clearance_mm"]) >= 4.0, f"Bust proxy clearance too small: {bc}"

    # Now add GLUTES_AUTO with auto_cage_rebuild_proxy=False -> MUST auto-recess BOTH Bust & Glutes!
    settings.auto_cage_region = "GLUTES_AUTO"
    settings.auto_cage_rebuild_proxy = False
    glute_res = soft_mod.auto_build_soft_cages(bpy.context, settings)
    assert len(glute_res["cages"]) == 2
    for gc in glute_res["cages"]:
        assert int(gc["target_vgroup_verts"]) >= 50, f"Floating/empty glute cage: {gc}"
        assert float(gc["front_overhang_mm"]) <= 4.5, f"Excessive glute front overhang: {gc}"
        assert float(gc["rigid_shift_mm"]) <= 0.1, f"Non-zero glute rigid shift: {gc}"
        assert float(gc["max_skin_outside_mm"]) == 0.0, f"Glute skin outside cage: {gc}"
        assert float(gc["min_proxy_clearance_mm"]) >= 4.0, f"Glute proxy clearance too small: {gc}"

    # Verify proxy still clears the original Bust cages cleanly (>= 4.0 mm)
    proxy_bvh = soft_mod._build_proxy_bind_bvh(bpy.context, settings.proxy_collider)
    min_bust_after_mm = min(
        proxy_mod.bvh_signed_dist(proxy_bvh, v.co)[0] * 1000.0
        for bc in bust_cages
        for v in bc.data.vertices
    )
    assert min_bust_after_mm >= 4.0, f"Adding glutes un-recessed bust! min_bust_after={min_bust_after_mm:.2f} mm"
    print(
        f"[PASS] 12. Multi-region Bust+Glutes recess & KKBP chain summation verified "
        f"(bust_peak={bust_res['cages'][0]['target_peak_weight']}, "
        f"glute_verts={glute_res['cages'][0]['target_vgroup_verts']}, "
        f"bust_clr_after={min_bust_after_mm:.2f} mm)"
    )

    # 3. Shape-Key-preserving non-manifold cloth seam repair (`nedo.repair_cloth_manifold`)
    bm = bmesh.new()
    v0 = bm.verts.new((0.0, 0.0, 0.0))
    v1 = bm.verts.new((0.1, 0.0, 0.0))
    v2 = bm.verts.new((0.05, 0.1, 0.0))
    v3 = bm.verts.new((0.05, -0.1, 0.0))
    v4 = bm.verts.new((0.05, 0.0, 0.1))
    bm.faces.new((v0, v1, v2))
    bm.faces.new((v1, v0, v3))
    bm.faces.new((v0, v1, v4))
    nm_mesh = bpy.data.meshes.new("NM_SK_Cloth_Mesh")
    bm.to_mesh(nm_mesh)
    bm.free()
    nm_obj = bpy.data.objects.new("NM_SK_Cloth", nm_mesh)
    bpy.context.collection.objects.link(nm_obj)
    nm_obj.shape_key_add(name="Basis", from_mix=False)
    sk1 = nm_obj.shape_key_add(name="Expand", from_mix=False)
    sk1.value = 0.75
    for p in sk1.data:
        p.co.z += 0.02
    sk2 = nm_obj.shape_key_add(name="Flare", from_mix=False)
    sk2.value = 0.40

    settings.cloth_items.clear()
    c_slot = settings.cloth_items.add()
    c_slot.obj = nm_obj
    res_rep = bpy.ops.nedo.repair_cloth_manifold()
    assert "FINISHED" in res_rep
    _, nm_after, _ = proxy_mod.inspect_mesh_manifold(nm_obj.data)
    assert nm_after == 0, f"Expected 0 non-manifold edges after repair, got {nm_after}"
    assert nm_obj.data.shape_keys is not None and len(nm_obj.data.shape_keys.key_blocks) == 3
    assert abs(nm_obj.data.shape_keys.key_blocks["Expand"].value - 0.75) < 1e-5
    assert abs(nm_obj.data.shape_keys.key_blocks["Flare"].value - 0.40) < 1e-5
    print("[PASS] 13. Shape-Key-preserving nedo.repair_cloth_manifold verified (1->0 nm edges, 3/3 SK kept)")


def _test_v040_collider_scope_selection_and_ai_api(ext_pkg, pkg_name: str, proxy_mod) -> None:
    """Checks 14-16: Collider scope cropping, boneless fallback & selection tools, and AI api."""
    api_mod = importlib.import_module(f"{pkg_name}.api")
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import generate_demo_character as demo_gen  # noqa: PLC0415

    demo_gen.build_demo_scene(frames=8, with_rest_overlap=True, run_nedo_setup=False)
    scene = bpy.context.scene
    settings = scene.nedo_settings
    body = bpy.data.objects["Showcase_Body"]
    dress = bpy.data.objects["Showcase_Dress"]

    # Check 14: Collider scope modes (TORSO_AND_ARMS, HEIGHT_RANGE, EXCLUDE_VGROUP + offset_mm)
    settings.body_object = body
    settings.proxy_voxel_size = 0.012
    full_res = api_mod.set_collider_range(scope="FULL_BODY", offset_mm=0.0, rebuild=True)
    full_verts = int(full_res["meta"]["verts"])
    pb, pnm, pfc = proxy_mod.inspect_mesh_manifold(settings.proxy_collider.data)
    assert pb == 0 and pnm == 0 and pfc > 0

    upper_res = api_mod.set_collider_range(scope="TORSO_AND_ARMS", offset_mm=1.0, rebuild=True)
    upper_verts = int(upper_res["meta"]["verts"])
    pb2, pnm2, pfc2 = proxy_mod.inspect_mesh_manifold(settings.proxy_collider.data)
    assert pb2 == 0 and pnm2 == 0 and pfc2 > 0
    assert upper_verts < full_verts, f"TORSO_AND_ARMS should crop vertices ({upper_verts} vs {full_verts})"

    hr_res = api_mod.set_collider_range(scope="HEIGHT_RANGE", z_min=0.45, z_max=0.85, rebuild=True)
    pb3, pnm3, pfc3 = proxy_mod.inspect_mesh_manifold(settings.proxy_collider.data)
    assert pb3 == 0 and pnm3 == 0 and pfc3 > 0 and hr_res["scope"] == "HEIGHT_RANGE"

    # Reset to FULL_BODY & test Edit-Mode / vertex selection collider include + exclude
    nv = len(body.data.vertices)
    raw = np.empty(nv * 3, dtype=np.float32)
    body.data.vertices.foreach_get("co", raw)
    pts = raw.reshape((nv, 3))
    head_idx = np.flatnonzero(pts[:, 2] > 1.46)
    for v in body.data.vertices:
        v.select = False
    for vi in head_idx:
        body.data.vertices[int(vi)].select = True
    r_exc = bpy.ops.nedo.set_collider_from_selection(action="EXCLUDE", rebuild_proxy=True)
    assert "FINISHED" in r_exc
    pb4, pnm4, pfc4 = proxy_mod.inspect_mesh_manifold(settings.proxy_collider.data)
    assert pb4 == 0 and pnm4 == 0 and pfc4 > 0
    assert settings.proxy_collider_scope == "EXCLUDE_VGROUP"
    r_clr = bpy.ops.nedo.set_collider_from_selection(action="CLEAR", rebuild_proxy=True)
    assert "FINISHED" in r_clr and settings.proxy_collider_scope == "FULL_BODY"
    print(
        f"[PASS] 14. Collider scope modes verified (FULL={full_verts}v, TORSO_AND_ARMS={upper_verts}v, "
        "HEIGHT_RANGE & EXCLUDE_VGROUP watertight=True)"
    )

    # Check 15: Boneless geometric bust fallback & manual selection soft-cage builder (auto L/R split)
    for bvg in ("breast_l", "breast_r"):
        if bvg in body.vertex_groups:
            body.vertex_groups.remove(body.vertex_groups[bvg])
    settings.soft_items.clear()
    settings.auto_cage_region = "BUST_AUTO"
    settings.auto_cage_rebuild_proxy = True
    r_geo = bpy.ops.nedo.auto_build_soft_cages()
    assert "FINISHED" in r_geo, "Geometric bust fallback failed on boneless body!"
    assert len(settings.soft_items) == 2
    last_rep = api_mod.get_last_report()
    assert last_rep.get("ok") is True and len(last_rep.get("cages", [])) == 2

    # Build a custom soft region purely from world-space 3D bounds via API (AI-friendly!)
    settings.soft_items.clear()
    b_res = api_mod.build_soft_region(
        mode="BOUNDS",
        bounds={"min": [-0.18, -0.22, 1.14], "max": [0.18, -0.05, 1.32]},
        region_name="AiChest",
        auto_split_lr=True,
        young_kpa=5.5,
    )
    assert b_res["ok"] is True and b_res["split_lr"] is True and len(b_res["cages"]) == 2
    assert all(float(c["max_skin_outside_mm"]) == 0.0 for c in b_res["cages"])
    print(
        f"[PASS] 15. Boneless geometric bust fallback + AI BOUNDS auto-split soft builder verified "
        f"(cages={len(b_res['cages'])}, out=0.0mm)"
    )

    # Check 16: Single-call AI setup_character(soft_mode='AUTO_ALL') + inspect_scene
    demo_gen.build_demo_scene(frames=8, with_rest_overlap=True, run_nedo_setup=False)
    settings = bpy.context.scene.nedo_settings
    settings.body_object = None
    settings.soft_items.clear()
    settings.cloth_items.clear()
    settings.proxy_collider = None
    r_smart = bpy.ops.nedo.smart_detect_scene(assign_clothes=True)
    assert "FINISHED" in r_smart and settings.body_object is not None and len(settings.cloth_items) >= 1

    setup_rep = api_mod.setup_character(
        soft_mode="AUTO_ALL",
        young_kpa=5.5,
        collider_scope="FULL_BODY",
        repair_non_manifold=True,
        clear_penetration=True,
    )
    assert setup_rep["ok"] is True, f"setup_character failed: {setup_rep}"
    assert setup_rep["body"] == "Showcase_Body"
    assert len(setup_rep["soft_build"]["cages"]) == 4, (
        f"Expected AUTO_ALL to build 4 cages (Bust L/R + Glutes L/R), got {len(setup_rep['soft_build']['cages'])}"
    )
    insp = api_mod.inspect_scene()
    assert insp["active_body"] == "Showcase_Body"
    assert insp["proxy"]["watertight"] is True
    assert len(insp["soft_items"]) == 4
    print(
        f"[PASS] 16. AI blender_nedo.api.setup_character(AUTO_ALL) & inspect_scene verified "
        f"(4 cages Bust+Glutes, proxy watertight, preflight OK)"
    )


def _count_non_adjacent_self_intersections(mesh: bpy.types.Mesh) -> int:
    """Count non-adjacent overlapping triangle pairs on `mesh` via BVHTree.overlap."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bmesh.ops.triangulate(bm, faces=bm.faces, quad_method="BEAUTY")
        bm.faces.ensure_lookup_table()
        bm.faces.index_update()
        bvh = BVHTree.FromBMesh(bm)
        pairs = bvh.overlap(bvh)
        seen: set[tuple[int, int]] = set()
        non_adj = 0
        for i, j in pairs:
            if i == j:
                continue
            key = (i, j) if i < j else (j, i)
            if key in seen:
                continue
            seen.add(key)
            vi = {v.index for v in bm.faces[i].verts}
            vj = {v.index for v in bm.faces[j].verts}
            if vi.isdisjoint(vj):
                non_adj += 1
        return non_adj
    finally:
        bm.free()


def _test_v040_review_regressions(
    ext_pkg,
    pkg_name: str,
    exporter_mod,
    importer_mod,
    proxy_mod,
) -> None:
    """Checks 17-22: Regression coverage for P0-1..P0-4, P1-1..P1-6, P2-2, and 0-pin free cloth."""
    api_mod = importlib.import_module(f"{pkg_name}.api")
    soft_mod = importlib.import_module(f"{pkg_name}.soft_cage_builder")
    i18n_mod = importlib.import_module(f"{pkg_name}.i18n")
    from nedo_hybrid.runner import run_job_dir

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import generate_demo_character as demo_gen  # noqa: PLC0415

    # ------------------------------------------------------------------
    # Check 17 (P0-1): MULTIRES / NODES / BOOLEAN topology-modifier guards
    # ------------------------------------------------------------------
    for mtype in ("MULTIRES", "NODES", "BOOLEAN", "SKIN", "SCREW", "WIREFRAME", "BUILD"):
        assert mtype in proxy_mod.TOPOLOGY_CHANGING_MODIFIER_TYPES, f"Missing {mtype}"

    demo_gen.build_demo_scene(frames=6, with_rest_overlap=False, run_nedo_setup=False)
    if not hasattr(bpy.types.Scene, "nedo_settings"):
        ext_pkg.register()
    scene = bpy.context.scene
    settings = scene.nedo_settings
    body = bpy.data.objects["Showcase_Body"]
    dress = bpy.data.objects["Showcase_Dress"]
    settings.body_object = body
    settings.frame_start = 1
    settings.frame_end = 6
    settings.proxy_voxel_size = 0.012
    settings.auto_cage_region = "BUST_AUTO"
    settings.auto_cage_rebuild_proxy = True

    # Add MULTIRES, NODES, BOOLEAN modifiers AFTER Armature on body
    mr_mod = body.modifiers.new("Test_Multires", "MULTIRES")
    with bpy.context.temp_override(
        object=body,
        active_object=body,
        selected_objects=[body],
        selected_editable_objects=[body],
    ):
        bpy.ops.object.multires_subdivide(modifier=mr_mod.name, mode="CATMULL_CLARK")
    mr_mod.levels = 1
    gn_mod = body.modifiers.new("Test_GeoNodes", "NODES")
    bool_mod = body.modifiers.new("Test_Bool", "BOOLEAN")

    # Move MULTIRES BEFORE Armature -> preflight MUST fail & eval_bind_mesh_with_shapekeys MUST raise
    with bpy.context.temp_override(
        object=body,
        active_object=body,
        selected_objects=[body],
        selected_editable_objects=[body],
    ):
        bpy.ops.object.modifier_move_to_index(modifier=mr_mod.name, index=0)

    # First ensure we have a proxy so only the pre-Armature check is tested cleanly
    body.modifiers["Test_Multires"].show_viewport = False
    body.modifiers["Test_Multires"].show_render = False
    r_pre_ok = bpy.ops.nedo.auto_build_soft_cages()
    assert "FINISHED" in r_pre_ok
    body.modifiers["Test_Multires"].show_viewport = True
    body.modifiers["Test_Multires"].show_render = True

    ok_pre_mr, errs_pre_mr, _ = exporter_mod.run_preflight_checks(bpy.context, settings)
    assert not ok_pre_mr and any("BEFORE ARMATURE" in e and "Test_Multires" in e for e in errs_pre_mr), (
        f"Expected pre-ARMATURE MULTIRES error, got ok={ok_pre_mr}, errors={errs_pre_mr}"
    )

    raised_mismatch = False
    try:
        proxy_mod.eval_bind_mesh_with_shapekeys(bpy.context, body)
    except RuntimeError as exc:
        raised_mismatch = "Vertex count mismatch" in str(exc)
    assert raised_mismatch, "eval_bind_mesh_with_shapekeys must raise RuntimeError on vert-count mismatch"

    # Also test NODES and BOOLEAN before Armature are caught by preflight
    for mod_name in (gn_mod.name, bool_mod.name):
        with bpy.context.temp_override(
            object=body,
            active_object=body,
            selected_objects=[body],
            selected_editable_objects=[body],
        ):
            bpy.ops.object.modifier_move_to_index(modifier=mod_name, index=0)
        ok_m, errs_m, _ = exporter_mod.run_preflight_checks(bpy.context, settings)
        assert not ok_m and any(mod_name in e and "BEFORE ARMATURE" in e for e in errs_m), (
            f"Expected pre-ARMATURE error for {mod_name}, got {errs_m}"
        )
        with bpy.context.temp_override(
            object=body,
            active_object=body,
            selected_objects=[body],
            selected_editable_objects=[body],
        ):
            bpy.ops.object.modifier_move_to_index(modifier=mod_name, index=len(body.modifiers) - 1)

    # Move MULTIRES back AFTER Armature -> preflight, auto_build, and export MUST all succeed cleanly!
    with bpy.context.temp_override(
        object=body,
        active_object=body,
        selected_objects=[body],
        selected_editable_objects=[body],
    ):
        bpy.ops.object.modifier_move_to_index(modifier=mr_mod.name, index=len(body.modifiers) - 1)

    ok_post_mr, errs_post_mr, _ = exporter_mod.run_preflight_checks(bpy.context, settings)
    assert ok_post_mr and not errs_post_mr, f"Post-ARMATURE MULTIRES should pass preflight: {errs_post_mr}"
    r_post_auto = bpy.ops.nedo.auto_build_soft_cages()
    assert "FINISHED" in r_post_auto
    with tempfile.TemporaryDirectory(prefix="nedo_p01_") as tmp_p01:
        _, inbox_p01 = exporter_mod.export_job_bundle(bpy.context, settings, Path(tmp_p01))
        with np.load(inbox_p01 / "job.npz", allow_pickle=False) as npz_p01:
            assert npz_p01["soft_0_target_frames"].shape[1] == len(body.data.vertices)
    # Remove extra test modifiers
    for m_rm in (mr_mod, gn_mod, bool_mod):
        body.modifiers.remove(m_rm)
    print("[PASS] 17. P0-1 MULTIRES / NODES / BOOLEAN preflight, bind guard & export verified")

    # ------------------------------------------------------------------
    # Check 18 (P0-2): Edit-Mode operator execution (including multi-active & cloth clearance)
    # ------------------------------------------------------------------
    demo_gen.build_demo_scene(frames=6, with_rest_overlap=True, run_nedo_setup=False)
    scene = bpy.context.scene
    settings = scene.nedo_settings
    body = bpy.data.objects["Showcase_Body"]
    dress = bpy.data.objects["Showcase_Dress"]
    settings.body_object = body
    settings.proxy_voxel_size = 0.012
    settings.frame_start = 1
    settings.frame_end = 6
    settings.cloth_items.clear()
    c_slot = settings.cloth_items.add()
    c_slot.obj = dress
    c_slot.pin_vgroup = "Pin"

    # Put body into Edit Mode, select torso vertices, then switch active_object to dress!
    bpy.context.view_layer.objects.active = body
    body.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bm_e = bmesh.from_edit_mesh(body.data)
    bm_e.verts.ensure_lookup_table()
    for v in bm_e.verts:
        v.select = bool(1.05 <= v.co.z <= 1.38 and v.co.y < -0.02)
    bmesh.update_edit_mesh(body.data)
    bpy.context.view_layer.objects.active = dress  # multi-active mismatch!
    assert body.mode == "EDIT" and bpy.context.active_object == dress

    # Sel->Include while body is in Edit Mode & dress is active
    r_inc_em = bpy.ops.nedo.set_collider_from_selection(action="INCLUDE", rebuild_proxy=True)
    assert "FINISHED" in r_inc_em and body.mode == "OBJECT"

    # Enter Edit Mode on body again -> Reset Full (action="CLEAR") MUST exit Edit Mode too!
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.mode_set(mode="EDIT")
    assert body.mode == "EDIT"
    r_clr_em = bpy.ops.nedo.set_collider_from_selection(action="CLEAR", rebuild_proxy=True)
    assert "FINISHED" in r_clr_em and body.mode == "OBJECT"

    # Enter Edit Mode on body again -> Auto-Build Soft Cages MUST succeed without VertexGroup.add crash!
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.mode_set(mode="EDIT")
    settings.auto_cage_region = "BUST_AUTO"
    settings.auto_cage_rebuild_proxy = True
    r_auto_em = bpy.ops.nedo.auto_build_soft_cages()
    assert "FINISHED" in r_auto_em and body.mode == "OBJECT"

    # Enter Edit Mode on dress -> Clear Cloth Penetration MUST exit Edit Mode and persist 0 penetrations!
    bpy.context.view_layer.objects.active = dress
    dress.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    assert dress.mode == "EDIT"
    r_pen_em = bpy.ops.nedo.clear_cloth_penetration(all_garments=True)
    assert "FINISHED" in r_pen_em and dress.mode == "OBJECT"
    pen_after_em, _ = _measure_cloth_penetration(bpy.context, settings, dress, proxy_mod)
    assert pen_after_em == 0, f"Edit-Mode cloth clearance lost edits: pen_after={pen_after_em}"

    # Non-manifold cloth in Edit Mode -> Repair Non-Manifold Seams MUST succeed without editmode to_mesh crash!
    bm_nm = bmesh.new()
    v0 = bm_nm.verts.new((0.0, 0.0, 0.0))
    v1 = bm_nm.verts.new((0.1, 0.0, 0.0))
    v2 = bm_nm.verts.new((0.05, 0.1, 0.0))
    v3 = bm_nm.verts.new((0.05, -0.1, 0.0))
    v4 = bm_nm.verts.new((0.05, 0.0, 0.1))
    bm_nm.faces.new((v0, v1, v2))
    bm_nm.faces.new((v1, v0, v3))
    bm_nm.faces.new((v0, v1, v4))
    nm_m = bpy.data.meshes.new("EditMode_NM_Mesh")
    bm_nm.to_mesh(nm_m)
    bm_nm.free()
    nm_o = bpy.data.objects.new("EditMode_NM", nm_m)
    bpy.context.collection.objects.link(nm_o)
    nm_slot = settings.cloth_items.add()
    nm_slot.obj = nm_o
    bpy.context.view_layer.objects.active = nm_o
    nm_o.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    assert nm_o.mode == "EDIT"
    r_rep_em = bpy.ops.nedo.repair_cloth_manifold()
    assert "FINISHED" in r_rep_em and nm_o.mode == "OBJECT"
    assert proxy_mod.inspect_mesh_manifold(nm_o.data)[1] == 0
    settings.cloth_items.remove(len(settings.cloth_items) - 1)
    bpy.data.objects.remove(nm_o, do_unlink=True)
    bpy.data.meshes.remove(nm_m)
    print("[PASS] 18. P0-2 Edit-Mode operator execution & persistent cloth clearance verified")

    # ------------------------------------------------------------------
    # Check 19 (P0-3): proxy_surface_offset_mm (+8.0 mm and -5.0 mm) 0 self-intersections & no cage float
    # ------------------------------------------------------------------
    demo_gen.build_demo_scene(frames=6, with_rest_overlap=False, run_nedo_setup=False)
    scene = bpy.context.scene
    settings = scene.nedo_settings
    body = bpy.data.objects["Showcase_Body"]
    settings.body_object = body
    settings.proxy_voxel_size = 0.008
    settings.auto_cage_region = "BUST_AUTO"
    settings.auto_cage_rebuild_proxy = True

    offset_shifts: dict[float, float] = {}
    for off_mm in (0.0, 8.0, -5.0):
        settings.soft_items.clear()
        settings.proxy_collider = None
        settings.proxy_surface_offset_mm = off_mm
        res_off = soft_mod.auto_build_soft_cages(bpy.context, settings)
        assert settings.proxy_collider is not None
        pb, pnm, pfc = proxy_mod.inspect_mesh_manifold(settings.proxy_collider.data)
        assert pb == 0 and pnm == 0 and pfc > 0, f"Offset {off_mm}mm proxy not watertight"
        si_pairs = _count_non_adjacent_self_intersections(settings.proxy_collider.data)
        assert si_pairs == 0, (
            f"P0-3 regression: proxy_surface_offset_mm={off_mm}mm produced {si_pairs} self-intersecting tri pairs!"
        )
        max_shift = max(float(c["rigid_shift_mm"]) for c in res_off["cages"])
        offset_shifts[off_mm] = max_shift
        for c_stat in res_off["cages"]:
            assert float(c_stat["front_overhang_mm"]) <= 4.5, f"Offset {off_mm}mm front overhang too large: {c_stat}"
            assert float(c_stat["rigid_shift_mm"]) <= 0.1, f"Offset {off_mm}mm rigid shift non-zero: {c_stat}"
            assert float(c_stat["max_skin_outside_mm"]) == 0.0, f"Offset {off_mm}mm skin outside: {c_stat}"
            assert int(c_stat["target_vgroup_verts"]) >= 50, f"Offset {off_mm}mm empty target VG: {c_stat}"
            assert float(c_stat["min_proxy_clearance_mm"]) >= 4.0, (
                f"Offset {off_mm}mm proxy clearance degraded: {c_stat}"
            )
    assert offset_shifts[8.0] <= offset_shifts[0.0] + 0.5, (
        f"P0-3 regression: +8mm shift ({offset_shifts[8.0]}mm) floated vs 0mm ({offset_shifts[0.0]}mm)"
    )
    assert offset_shifts[-5.0] <= offset_shifts[0.0] + 0.5, (
        f"P0-3 regression: -5mm shift ({offset_shifts[-5.0]}mm) floated vs 0mm ({offset_shifts[0.0]}mm)"
    )
    # Also verify non-recessed (cloth-only) proxy at +8.0 mm and -5.0 mm has 0 self-intersections
    for off_mm in (8.0, -5.0):
        px_only = proxy_mod.create_watertight_proxy(
            bpy.context,
            body,
            voxel_size=0.008,
            surface_offset_m=off_mm / 1000.0,
        )
        pb_o, pnm_o, pfc_o = proxy_mod.inspect_mesh_manifold(px_only.data)
        assert pb_o == 0 and pnm_o == 0 and pfc_o > 0
        si_only = _count_non_adjacent_self_intersections(px_only.data)
        assert si_only == 0, f"Cloth-only proxy at {off_mm}mm had {si_only} self-intersections"
    print(
        f"[PASS] 19. P0-3 proxy_surface_offset_mm (+8/-5 mm) verified: 0 self-intersections, "
        f"rigid_shifts={offset_shifts} mm"
    )

    # ------------------------------------------------------------------
    # Check 20 (P0-4): Cropped <1.2 m torso preflight + boneless bust fallback + extreme scale guard
    # ------------------------------------------------------------------
    demo_gen.build_demo_scene(frames=6, with_rest_overlap=False, run_nedo_setup=False)
    scene = bpy.context.scene
    settings = scene.nedo_settings
    full_body = bpy.data.objects["Showcase_Body"]
    # Build a cropped ~0.46 m boneless torso bust directly from Showcase_Body (Z in [0.92, 1.38], |X| <= 0.22)
    bm_t = bmesh.new()
    bm_t.from_mesh(full_body.data)
    for plane_co, plane_no in (
        (Vector((0.0, 0.0, 0.92)), Vector((0.0, 0.0, 1.0))),
        (Vector((0.0, 0.0, 1.38)), Vector((0.0, 0.0, -1.0))),
        (Vector((-0.22, 0.0, 1.15)), Vector((1.0, 0.0, 0.0))),
        (Vector((0.22, 0.0, 1.15)), Vector((-1.0, 0.0, 0.0))),
    ):
        geom_t = list(bm_t.verts) + list(bm_t.edges) + list(bm_t.faces)
        bmesh.ops.bisect_plane(
            bm_t, geom=geom_t, plane_co=plane_co, plane_no=plane_no, clear_inner=True, clear_outer=False
        )
    proxy_mod._cap_boundary_loops_fan(bm_t)
    bmesh.ops.triangulate(bm_t, faces=bm_t.faces, quad_method="BEAUTY", ngon_method="BEAUTY")
    proxy_mod.ensure_outward_normals(bm_t)
    torso_mesh = bpy.data.meshes.new("Cropped_Torso_Mesh")
    bm_t.to_mesh(torso_mesh)
    bm_t.free()
    torso_obj = bpy.data.objects.new("Cropped_Torso", torso_mesh)
    bpy.context.collection.objects.link(torso_obj)

    settings.body_object = torso_obj
    settings.proxy_collider = None
    settings.soft_items.clear()
    settings.cloth_items.clear()
    settings.proxy_voxel_size = 0.010
    settings.auto_cage_region = "BUST_AUTO"
    settings.auto_cage_rebuild_proxy = True
    torso_res = soft_mod.auto_build_soft_cages(bpy.context, settings)
    assert len(torso_res["cages"]) == 2, f"Expected 2 bust cages on boneless cropped torso, got {torso_res}"
    for tc in torso_res["cages"]:
        assert float(tc["front_overhang_mm"]) <= 4.5, f"Cropped torso front overhang too large: {tc}"
        assert float(tc["rigid_shift_mm"]) <= 0.1, f"Cropped torso rigid shift non-zero: {tc}"
        assert float(tc["max_skin_outside_mm"]) == 0.0, f"Cropped torso skin outside cage: {tc}"
        assert float(tc["min_proxy_clearance_mm"]) >= 4.0, f"Cropped torso proxy clearance too small: {tc}"

    ok_t, errs_t, warns_t = exporter_mod.run_preflight_checks(bpy.context, settings)
    assert ok_t and not errs_t, f"Cropped ~0.46 m torso must pass preflight: errors={errs_t}"
    assert any("outside standard full-body" in w for w in warns_t), f"Expected height warning, got {warns_t}"

    # Extreme unit errors (<0.20 m and >3.5 m) MUST still fail preflight!
    torso_obj.scale = (0.1, 0.1, 0.1)
    bpy.context.view_layer.update()
    ok_tiny, errs_tiny, _ = exporter_mod.run_preflight_checks(bpy.context, settings)
    assert not ok_tiny and any("outside valid" in e for e in errs_tiny)
    torso_obj.scale = (10.0, 10.0, 10.0)
    bpy.context.view_layer.update()
    ok_huge, errs_huge, _ = exporter_mod.run_preflight_checks(bpy.context, settings)
    assert not ok_huge and any("outside valid" in e for e in errs_huge)
    torso_obj.scale = (1.0, 1.0, 1.0)
    print(f"[PASS] 20. P0-4 cropped 0.46 m torso preflight warning + boneless bust fallback + extreme scale guard verified")

    # ------------------------------------------------------------------
    # Check 21 (P1-1, P1-2, P1-3, P1-4): AUTO_ALL, CUSTOM kPa, soft_mode=NONE, EXCLUDE_VGROUP,
    # stale VG cleanup, open-sheet cm scale, lat_mid, posed bounds, get_last_report
    # ------------------------------------------------------------------
    demo_gen.build_demo_scene(frames=6, with_rest_overlap=False, run_nedo_setup=False)
    scene = bpy.context.scene
    settings = scene.nedo_settings
    body = bpy.data.objects["Showcase_Body"]
    dress = bpy.data.objects["Showcase_Dress"]
    arm = bpy.data.objects["Showcase_Rig"]
    settings.body_object = body
    settings.proxy_voxel_size = 0.012
    settings.frame_start = 1
    settings.frame_end = 6

    # P1-1: CUSTOM kPa sync when calling api.build_soft_region(mode="BUST_AUTO") with young_kpa=None
    settings.auto_cage_young_kpa = 6.5
    assert settings.auto_cage_preset == "CUSTOM"
    b_cust = api_mod.build_soft_region(mode="BUST_AUTO")
    assert b_cust["proxy"] and b_cust["proxy"] == b_cust["proxy_name"]
    assert all(abs(it.young_modulus_kpa - 6.5) < 1e-4 and abs(it.young_modulus - 6500.0) < 1e-1 for it in settings.soft_items)

    # P1-4: passing young_kpa < 1.0 clamps BOTH young_modulus_kpa=1.0 and young_modulus=1000.0
    b_low = api_mod.build_soft_region(mode="BUST_AUTO", young_kpa=0.5)
    assert all(abs(it.young_modulus_kpa - 1.0) < 1e-4 and abs(it.young_modulus - 1000.0) < 1e-1 for it in settings.soft_items)

    # P1-1: AUTO_ALL returns non-empty "proxy" & works on bust-less character with glutes
    settings.soft_items.clear()
    r_all = api_mod.build_soft_region(mode="AUTO_ALL", young_kpa=7.0)
    assert r_all["proxy"] == r_all["proxy_name"] and bool(r_all["proxy"])

    # Create a bust-less cylinder body with ONLY glute_l/glute_r vertex groups -> AUTO_ALL must build glutes!
    bm_gl = bmesh.new()
    bmesh.ops.create_cube(bm_gl, size=1.0)
    bmesh.ops.subdivide_edges(bm_gl, edges=list(bm_gl.edges), cuts=10, use_grid_fill=True)
    for v in bm_gl.verts:
        v.co.x *= 0.34
        v.co.y *= 0.22
        v.co.z = (v.co.z + 0.5) * 1.65
        # Add protruding glutes on +Y around z in [0.75, 0.96]
        if v.co.y > 0.08 and 0.74 <= v.co.z <= 0.96:
            dx = abs(v.co.x) - 0.075
            dz = v.co.z - 0.85
            r2 = dx * dx + dz * dz
            if r2 < 0.012:
                v.co.y += 0.055 * (1.0 - r2 / 0.012)
    gl_mesh = bpy.data.meshes.new("Bustless_Glutes_Mesh")
    bm_gl.to_mesh(gl_mesh)
    bm_gl.free()
    gl_obj = bpy.data.objects.new("Bustless_Glutes", gl_mesh)
    bpy.context.collection.objects.link(gl_obj)
    vg_gl_l = gl_obj.vertex_groups.new(name="glute_l")
    vg_gl_r = gl_obj.vertex_groups.new(name="glute_r")
    for idx, v in enumerate(gl_mesh.vertices):
        if v.co.y > 0.105 and 0.74 <= v.co.z <= 0.96:
            if v.co.x > 0.005:
                vg_gl_l.add([idx], 1.0, "REPLACE")
            elif v.co.x < -0.005:
                vg_gl_r.add([idx], 1.0, "REPLACE")
    settings.body_object = gl_obj
    settings.soft_items.clear()
    settings.proxy_collider = None
    gl_all_res = api_mod.build_soft_region(mode="AUTO_ALL", young_kpa=8.0)
    assert gl_all_res["regions_built"] == ["GLUTES_AUTO"] and len(gl_all_res["cages"]) == 2
    assert gl_all_res["proxy"] and gl_all_res["proxy"] == gl_all_res["proxy_name"]

    # P1-2: unknown preset raises ValueError; soft_mode="NONE" works for cloth-only scenes
    bad_mode_raised = False
    try:
        soft_mod.detect_anatomical_vgroups(body, "TYPO_MODE")
    except ValueError:
        bad_mode_raised = True
    assert bad_mode_raised, "Unknown region_preset must raise ValueError"

    # P2-A: Stateful soft_mode="NONE" after an earlier soft build clears stale soft_items & recess_vgroup
    assert len(settings.soft_items) > 0
    settings.recess_vgroup = "NeDO_Proxy_Recess"
    none_rep = api_mod.setup_character(
        body_name="Showcase_Body",
        cloth_names=["Showcase_Dress"],
        soft_mode="NONE",
        collider_scope="TORSO_AND_ARMS",
    )
    assert none_rep["ok"] is True and none_rep["soft_build"]["skipped"] is True
    assert (
        len(settings.soft_items) == 0
        and settings.soft_active_index == 0
        and settings.recess_vgroup == ""
        and settings.proxy_collider is not None
    )

    # P1-3: EXCLUDE_VGROUP deletes faces touching excluded vertices (zero 1-ring fringe leak)
    bm_ex = bmesh.new()
    bmesh.ops.create_cube(bm_ex, size=1.0)
    bmesh.ops.subdivide_edges(bm_ex, edges=list(bm_ex.edges), cuts=6, use_grid_fill=True)
    ex_mesh = bpy.data.meshes.new("ExTest_Mesh")
    bm_ex.to_mesh(ex_mesh)
    bm_ex.free()
    ex_obj = bpy.data.objects.new("ExTest", ex_mesh)
    bpy.context.collection.objects.link(ex_obj)
    vg_ex = ex_obj.vertex_groups.new(name="ExTop")
    ex_vids = [i for i, v in enumerate(ex_mesh.vertices) if v.co.z > 0.25]
    vg_ex.add(ex_vids, 1.0, "REPLACE")
    ref_ex = np.array([tuple(v.co) for v in ex_mesh.vertices], dtype=np.float32)
    ex_mesh_copy = ex_mesh.copy()
    proxy_mod._apply_collider_scope_crop(
        ex_mesh_copy,
        ex_obj,
        ref_ex,
        collider_scope="EXCLUDE_VGROUP",
        collider_vgroup="ExTop",
        world_scale=1.0,
    )
    # No vertex remaining on the cropped mesh may sit above the excluded threshold z > 0.25
    max_kept_z = max(float(v.co.z) for v in ex_mesh_copy.vertices)
    assert max_kept_z <= 0.25 + 1e-4, f"P1-3 EXCLUDE_VGROUP leaked excluded fringe: max_z={max_kept_z:.4f}"
    bpy.data.meshes.remove(ex_mesh_copy)

    # P1-3: Open-sheet solidify fallback on 0.01-scale cm mesh produces watertight >0 faces
    bm_cm = bmesh.new()
    bmesh.ops.create_grid(bm_cm, x_segments=6, y_segments=6, size=20.0)  # 40 cm square in cm units
    cm_mesh = bpy.data.meshes.new("CM_Sheet_Mesh")
    bm_cm.to_mesh(cm_mesh)
    bm_cm.free()
    cm_obj = bpy.data.objects.new("CM_Sheet", cm_mesh)
    cm_obj.scale = (0.01, 0.01, 0.01)  # 0.40 m world square
    bpy.context.collection.objects.link(cm_obj)
    vg_cm = cm_obj.vertex_groups.new(name="KeepHalf")
    vg_cm.add([i for i, v in enumerate(cm_mesh.vertices) if v.co.x >= -5.0], 1.0, "REPLACE")
    bpy.context.view_layer.update()
    cm_proxy = proxy_mod.create_watertight_proxy(
        bpy.context,
        cm_obj,
        voxel_size=0.010,
        collider_scope="INCLUDE_VGROUP",
        collider_vgroup="KeepHalf",
    )
    pb_cm, pnm_cm, pfc_cm = proxy_mod.inspect_mesh_manifold(cm_proxy.data)
    assert pb_cm == 0 and pnm_cm == 0 and pfc_cm > 0, f"0.01-scale open-sheet proxy failed: {(pb_cm, pnm_cm, pfc_cm)}"
    bpy.data.objects.remove(cm_proxy, do_unlink=True)

    # P1-3: Reset Full clears NeDO_Proxy_Recess_Manual & changing body_object clears stale VGs
    settings.body_object = body
    settings.recess_vgroup = "NeDO_Proxy_Recess_Manual"
    r_reset = bpy.ops.nedo.set_collider_from_selection(action="CLEAR", rebuild_proxy=False)
    assert "FINISHED" in r_reset and settings.recess_vgroup == ""
    settings.proxy_collider_scope = "INCLUDE_VGROUP"
    settings.proxy_collider_vgroup = "NeDO_Collider_Include"
    settings.recess_vgroup = "NeDO_Proxy_Recess"
    settings.body_object = ex_obj  # ex_obj does NOT have those VGs!
    assert settings.proxy_collider_vgroup == "" and settings.proxy_collider_scope == "FULL_BODY"
    assert settings.recess_vgroup == ""

    # P1-2: _select_verts_from_bounds uses posed frame_start world space (ARMATURE active!)
    settings.body_object = body
    pb_pelvis = arm.pose.bones["pelvis"]
    orig_pb_loc = pb_pelvis.location.copy()
    pb_pelvis.location = (3.0, 0.0, 0.0)
    pb_pelvis.keyframe_insert("location", frame=1)
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    posed_idxs = api_mod._select_verts_from_bounds(
        bpy.context, body, {"min": [2.7, -0.3, 1.1], "max": [3.3, 0.2, 1.4]}
    )
    assert len(posed_idxs) > 50, f"_select_verts_from_bounds missed posed body at X=+3m (got {len(posed_idxs)})"
    pb_pelvis.location = orig_pb_loc
    pb_pelvis.keyframe_insert("location", frame=1)
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()

    # P1-2: build_soft_region_from_vertices splits L/R around lat_mid on off-center mesh
    off_mesh = body.data.copy()
    for v in off_mesh.vertices:
        v.co.x += 2.0
    off_mesh.update()
    off_obj = bpy.data.objects.new("OffCenter_Body", off_mesh)
    bpy.context.collection.objects.link(off_obj)
    settings.body_object = off_obj
    settings.soft_items.clear()
    settings.proxy_collider = None
    off_sel = [
        i for i, v in enumerate(off_mesh.vertices)
        if 1.82 <= v.co.x <= 2.18 and v.co.y <= -0.05 and 1.14 <= v.co.z <= 1.32
    ]
    off_res = soft_mod.build_soft_region_from_vertices(
        bpy.context, settings, off_sel, region_name="OffBust", auto_split_lr=True, young_kpa=6.0
    )
    assert off_res["split_lr"] is True and len(off_res["cages"]) == 2

    # P1-2: get_last_report() updates across inspect_scene + all operators (including failure paths)
    api_mod.inspect_scene()
    assert api_mod.get_last_report().get("op") == "api.inspect_scene"
    bpy.ops.nedo.sync_scene_frames()
    assert api_mod.get_last_report().get("op") == "nedo.sync_scene_frames"
    res_pf_ok = bpy.ops.nedo.preflight_check()
    assert "FINISHED" in res_pf_ok
    assert api_mod.get_last_report().get("op") == "nedo.preflight_check"
    assert api_mod.get_last_report().get("ok") is True
    settings.proxy_collider = None
    try:
        bpy.ops.nedo.preflight_check()
    except RuntimeError:
        pass
    rep_pf_fail = api_mod.get_last_report()
    assert rep_pf_fail.get("op") == "nedo.preflight_check" and rep_pf_fail.get("ok") is False
    bpy.ops.nedo.clear_caches()
    assert api_mod.get_last_report().get("op") == "nedo.clear_caches"
    print(
        "[PASS] 21. P1-1..P1-4 verified (AUTO_ALL, CUSTOM kPa, soft_mode=NONE, EXCLUDE_VGROUP, "
        "0.01-scale open-sheet, stale VG reset, posed bounds, lat_mid, get_last_report)"
    )

    # ------------------------------------------------------------------
    # Check 22 (P1-6 + 0-pin free cloth + pre_roll=0.0 + P2-2 i18n)
    # ------------------------------------------------------------------
    demo_gen.build_demo_scene(frames=8, with_rest_overlap=False, run_nedo_setup=False)
    scene = bpy.context.scene
    settings = scene.nedo_settings
    body = bpy.data.objects["Showcase_Body"]
    dress = bpy.data.objects["Showcase_Dress"]
    settings.body_object = body
    settings.frame_start = 2
    settings.frame_end = 7
    settings.pre_roll_seconds = 0.0
    settings.proxy_voxel_size = 0.012
    settings.auto_cage_region = "BUST_AUTO"
    settings.auto_cage_rebuild_proxy = True

    # Add CORRECTIVE_SMOOTH + SOLIDIFY after Armature on body
    cs_mod = body.modifiers.new("CorrectiveSmooth", "CORRECTIVE_SMOOTH")
    cs_mod.iterations = 3
    sol_mod = body.modifiers.new("Body_Solidify", "SOLIDIFY")
    sol_mod.thickness = 0.002

    assert "FINISHED" in bpy.ops.nedo.auto_build_soft_cages()

    # 0-pin free cloth (pin_vgroup = "", pre_roll_seconds = 0.0)
    settings.cloth_items.clear()
    c_free = settings.cloth_items.add()
    c_free.obj = dress
    c_free.pin_vgroup = ""
    c_free.preset = "SILK"

    ok_free, errs_free, _ = exporter_mod.run_preflight_checks(bpy.context, settings)
    assert ok_free and not errs_free, f"0-pin free cloth failed preflight: {errs_free}"

    with tempfile.TemporaryDirectory(prefix="nedo_p16_0pin_") as tmp_p16:
        wdir = Path(tmp_p16) / "work"
        cdir = Path(tmp_p16) / "cache"
        settings.cache_dir = str(cdir)
        jid, in_dir = exporter_mod.export_job_bundle(bpy.context, settings, wdir)
        with np.load(in_dir / "job.npz", allow_pickle=False) as z:
            cfg_free = json.loads(bytes(z["config_json"].tolist()).decode("utf-8"))
            assert int(z["cloth_0_pin_mask"].sum()) == 0
            assert abs(float(cfg_free["solver"]["pre_roll_seconds"])) < 1e-6
            assert int(cfg_free["frame_start"]) == 2

        out_dir = wdir / "outbox" / jid
        run_job_dir(in_dir, out_dir, mock_solve=True)

        # Mutate settings.frame_start BEFORE importing to verify zero frame_start drift (P1-6)!
        settings.frame_start = 42
        attached = importer_mod.import_job_result(bpy.context, settings, out_dir)
        assert len(attached) == 3

        # Verify MESH_CACHE.frame_start stayed at exported 2.0 (NOT drifted to 42.0!)
        mc_c = dress.modifiers["NeDO_Cloth_Cache"]
        mc_s0 = body.modifiers["NeDO_SoftBody_Cache"]
        mc_s1 = body.modifiers["NeDO_SoftBody_1_Cache"]
        assert abs(mc_c.frame_start - 2.0) < 1e-5, f"Cloth frame_start drifted: {mc_c.frame_start}"
        assert abs(mc_s0.frame_start - 2.0) < 1e-5, f"Soft0 frame_start drifted: {mc_s0.frame_start}"
        assert abs(mc_s1.frame_start - 2.0) < 1e-5, f"Soft1 frame_start drifted: {mc_s1.frame_start}"

        # Verify modifier order: Armature < CorrectiveSmooth < NeDO_SoftBody_Cache < NeDO_SoftBody_1_Cache < Body_Solidify
        b_names = [m.name for m in body.modifiers]
        assert b_names.index("CorrectiveSmooth") < b_names.index("NeDO_SoftBody_Cache"), (
            f"P1-6 regression: NeDO_SoftBody_Cache must sit AFTER CorrectiveSmooth: {b_names}"
        )
        assert b_names.index("NeDO_SoftBody_1_Cache") < b_names.index("Body_Solidify"), (
            f"NeDO_SoftBody_1_Cache must sit BEFORE Body_Solidify: {b_names}"
        )

    # P2-2: i18n runtime localization & removed dead keys
    assert "pref_m4_box" not in i18n_mod._STRINGS and "pref_api_token" not in i18n_mod._STRINGS
    settings.ui_language = "ZH"
    assert i18n_mod.localize_runtime_text(bpy.context, "Idle") == "空闲"
    assert "通过" in i18n_mod.localize_runtime_text(bpy.context, "Pre-flight: OK (1 warning(s))")
    settings.ui_language = "EN"
    assert i18n_mod.localize_runtime_text(bpy.context, "Idle") == "Idle"
    print(
        "[PASS] 22. P1-6 (CORRECTIVE_SMOOTH placement + frame_start preservation), "
        "0-pin free cloth + pre_roll=0.0, and P2-2 i18n verified"
    )

    # ------------------------------------------------------------------
    # Check 23: Tight-cage edge cases (sharp 7 mm protruding nipples, recess_depth=0.0,
    # RADIAL_NORMAL 15/24 mm, coarse A-cup) — 0 self-intersections, blunt rims, tight overhang
    # ------------------------------------------------------------------

    # 23a: Sharp protruding 7 mm nipples (r = 9 mm) at breast peaks
    demo_gen.build_demo_scene(frames=4, with_rest_overlap=False, run_nedo_setup=False)
    scene = bpy.context.scene
    settings = scene.nedo_settings
    body_nip = bpy.data.objects["Showcase_Body"]
    nip_peak_ids: list[int] = []
    for vg_name in ("breast_l", "breast_r"):
        w_b = soft_mod.get_vgroup_weights(body_nip, vg_name)
        b_ids = np.flatnonzero(w_b >= 0.4)
        ys_b = np.array([body_nip.data.vertices[int(i)].co.y for i in b_ids])
        peak_vi = int(b_ids[int(np.argmin(ys_b))])
        nip_peak_ids.append(peak_vi)
        peak_co = body_nip.data.vertices[peak_vi].co.copy()
        for v in body_nip.data.vertices:
            d_n = math.hypot(v.co.x - peak_co.x, v.co.z - peak_co.z)
            if d_n < 0.009 and v.co.y < -0.05:
                v.co.y -= 0.007 * (math.cos(0.5 * math.pi * (d_n / 0.009)) ** 1.5)
    body_nip.data.update()
    settings.body_object = body_nip
    settings.proxy_collider = None
    settings.soft_items.clear()
    settings.auto_cage_region = "BUST_AUTO"
    settings.auto_cage_rebuild_proxy = True
    nip_res = soft_mod.auto_build_soft_cages(bpy.context, settings)
    assert len(nip_res["cages"]) == 2
    for c_stat, peak_vi in zip(nip_res["cages"], nip_peak_ids):
        c_obj = bpy.data.objects[c_stat["name"]]
        assert _count_non_adjacent_self_intersections(c_obj.data) == 0, f"Nipple cage self-isect: {c_stat}"
        bm_n = bmesh.new()
        try:
            bm_n.from_mesh(c_obj.data)
            proxy_mod.ensure_outward_normals(bm_n)
            cbvh_n = BVHTree.FromBMesh(bm_n)
        finally:
            bm_n.free()
        apex_depth_mm = -proxy_mod.bvh_signed_dist(cbvh_n, body_nip.data.vertices[peak_vi].co)[0] * 1000.0
        apex_w = float(soft_mod.get_vgroup_weights(body_nip, c_stat["target_vgroup"])[peak_vi])
        assert apex_depth_mm >= 1.8, f"Nipple apex too shallow ({apex_depth_mm:.2f} mm): {c_stat}"
        assert apex_w >= 0.85, f"Nipple apex weight cratered ({apex_w:.3f}): {c_stat}"
        assert float(c_stat["front_overhang_mm"]) <= 4.0, f"Nipple overhang bloated: {c_stat}"
        assert float(c_stat["rigid_shift_mm"]) <= 0.1
        assert int(c_stat["sharp_edges_lt25"]) == 0 and float(c_stat["min_interior_dihedral_deg"]) >= 25.0

    # 23b: MONOTONIC_REMESH recess_depth=0.0 & RADIAL_NORMAL recess_depth=15/24 mm
    for rec_mode, rec_d, req_clr in (
        ("MONOTONIC_REMESH", 0.0, None),
        ("RADIAL_NORMAL", 0.015, 4.0),
        ("RADIAL_NORMAL", 0.024, 4.0),
    ):
        demo_gen.build_demo_scene(frames=4, with_rest_overlap=False, run_nedo_setup=False)
        scene = bpy.context.scene
        settings = scene.nedo_settings
        body_rm = bpy.data.objects["Showcase_Body"]
        settings.body_object = body_rm
        settings.proxy_collider = None
        settings.soft_items.clear()
        settings.recess_mode = rec_mode
        settings.recess_depth = rec_d
        settings.auto_cage_region = "BUST_AUTO"
        settings.auto_cage_rebuild_proxy = True
        rm_res = soft_mod.auto_build_soft_cages(bpy.context, settings)
        assert len(rm_res["cages"]) == 2
        for c_stat in rm_res["cages"]:
            c_obj = bpy.data.objects[c_stat["name"]]
            cb, cnm, cfc = proxy_mod.inspect_mesh_manifold(c_obj.data)
            assert cb == 0 and cnm == 0 and cfc > 0, f"{rec_mode}/{rec_d} not watertight: {(cb, cnm, cfc)}"
            assert _count_non_adjacent_self_intersections(c_obj.data) == 0, f"{rec_mode}/{rec_d} self-isect"
            assert int(c_stat["sharp_edges_lt25"]) == 0 and float(c_stat["min_interior_dihedral_deg"]) >= 25.0
            assert float(c_stat["rigid_shift_mm"]) <= 0.1
            assert float(c_stat["front_overhang_mm"]) <= 4.5
            if req_clr is not None:
                assert float(c_stat["min_proxy_clearance_mm"]) >= req_clr, (
                    f"{rec_mode}/{rec_d} clearance too small: {c_stat}"
                )

    # 23c: Coarse A-cup (proj=20 mm, icosphere subdiv=5, default recess_depth=0.024)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not hasattr(bpy.types.Scene, "nedo_settings"):
        ext_pkg.register()
    bm_ac = bmesh.new()
    bmesh.ops.create_icosphere(bm_ac, subdivisions=5, radius=1.0)
    for v in bm_ac.verts:
        v.co.x *= 0.17
        v.co.y *= 0.11
        v.co.z = (v.co.z + 1.0) * 0.82
        if v.co.y < -0.04:
            for cx_a in (0.072, -0.072):
                d_a = math.hypot(v.co.x - cx_a, v.co.z - 1.20)
                if d_a < 0.062:
                    v.co.y -= 0.020 * (math.cos(0.5 * math.pi * (d_a / 0.062)) ** 1.4)
    ac_mesh = bpy.data.meshes.new("ACup_Test_Mesh")
    bm_ac.to_mesh(ac_mesh)
    bm_ac.free()
    ac_body = bpy.data.objects.new("ACup_Test_Body", ac_mesh)
    bpy.context.collection.objects.link(ac_body)
    vg_al = ac_body.vertex_groups.new(name="breast_l")
    vg_ar = ac_body.vertex_groups.new(name="breast_r")
    for idx_a, v in enumerate(ac_mesh.vertices):
        if v.co.y < -0.04:
            dl_a = math.hypot(v.co.x - 0.072, v.co.z - 1.20)
            if dl_a < 0.062:
                vg_al.add([idx_a], max(0.0, 1.0 - dl_a / 0.062), "REPLACE")
            dr_a = math.hypot(v.co.x + 0.072, v.co.z - 1.20)
            if dr_a < 0.062:
                vg_ar.add([idx_a], max(0.0, 1.0 - dr_a / 0.062), "REPLACE")
    settings = bpy.context.scene.nedo_settings
    settings.body_object = ac_body
    settings.proxy_collider = None
    settings.soft_items.clear()
    settings.auto_cage_region = "BUST_AUTO"
    settings.auto_cage_rebuild_proxy = True
    ac_res = soft_mod.auto_build_soft_cages(bpy.context, settings)
    assert len(ac_res["cages"]) == 2
    for c_stat in ac_res["cages"]:
        c_obj = bpy.data.objects[c_stat["name"]]
        assert _count_non_adjacent_self_intersections(c_obj.data) == 0
        assert int(c_stat["sharp_edges_lt25"]) == 0 and float(c_stat["min_interior_dihedral_deg"]) >= 25.0
        assert float(c_stat["min_proxy_clearance_mm"]) >= 4.0
        assert float(c_stat["front_overhang_mm"]) <= 4.0
        assert float(c_stat["rigid_shift_mm"]) <= 0.1
    print(
        "[PASS] 23. Tight-cage edge cases verified (7 mm sharp tips, recess_depth=0.0, "
        "RADIAL_NORMAL 15/24 mm, coarse A-cup: 0 self-isects, >=25 deg, tight overhang)"
    )


def main() -> None:
    ext_pkg, already_registered = _resolve_blender_nedo_package()
    pkg_name = ext_pkg.__name__

    exporter_mod = importlib.import_module(f"{pkg_name}.exporter")
    importer_mod = importlib.import_module(f"{pkg_name}.importer")
    props_mod = importlib.import_module(f"{pkg_name}.properties")
    proxy_mod = importlib.import_module(f"{pkg_name}.proxy_collider")
    gd_mod = importlib.import_module(f"{pkg_name}.gpudock_client")

    if not already_registered:
        ext_pkg.register()

    try:
        _test_sliders_presets_mirror_and_env(pkg_name, props_mod, gd_mod)
        _test_showcase_character_local_solve_e2e(
            ext_pkg,
            pkg_name,
            exporter_mod,
            importer_mod,
            gd_mod,
            proxy_mod,
        )
        _test_v040_multimodel_hardening(ext_pkg, pkg_name, proxy_mod)
        _test_v040_collider_scope_selection_and_ai_api(ext_pkg, pkg_name, proxy_mod)
        _test_v040_review_regressions(ext_pkg, pkg_name, exporter_mod, importer_mod, proxy_mod)
        print(f"ALL 23 V0.4.0 HEADLESS BLENDER INTEGRATION CHECKS PASSED! (pkg={pkg_name})")
    finally:
        if not already_registered and hasattr(bpy.types.Scene, "nedo_settings"):
            ext_pkg.unregister()


if __name__ == "__main__":
    main()
