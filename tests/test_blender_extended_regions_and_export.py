# SPDX-License-Identifier: Apache-2.0
"""Blender 4.2+ / 5.4 headless verification for extended soft regions & Alembic/USD export.

Run with:
    blender -b --factory-startup --python-exit-code 1 \
        --python tests/test_blender_extended_regions_and_export.py

Verifies:
1. Local solve pre-submit guard blocks silent mock fallback when CUDA/NeDO weights are absent.
2. Extended soft-body regions on a full rigged humanoid (`generate_demo_character.py`):
   - `ABDOMEN_AUTO` (geometric front belly -> watertight cage anchored to lower spine/pelvis)
   - `THIGHS_AUTO` (L & R cages anchored independently to `thigh_l` and `thigh_r`, proxy keeps limb weights)
   - `ARMS_AUTO` (L & R cages anchored independently to `upperarm_l` and `upperarm_r`, proxy keeps arm weights)
   - `FROM_SELECTION` across L & R thighs (`auto_split_lr=True` -> L anchored to `thigh_l`, R anchored to `thigh_r`)
   - Cumulative multi-region proxy recess preservation across Bust -> Abdomen -> Thighs
3. One-click Alembic (`.abc`) and USD (`.usd`) baked cache export (`nedo.export_alembic`,
   `nedo.export_usd`, and `api.export_baked_cache`), including:
   - Guard rejecting export before caches exist
   - Valid non-empty `.abc` and `.usd` files written synchronously
   - Re-import check confirming ONLY baked body + dress are exported (ZERO proxy/cage helpers)
   - Full restoration of scene frame range and selection after export.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

try:
    import bpy
except ModuleNotFoundError:
    import pytest

    pytest.skip("Blender bpy runtime required", allow_module_level=True)

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_addon_registered():
    import blender_nedo

    blender_nedo.register()
    return blender_nedo


def _test_local_solve_submit_guard() -> None:
    from blender_nedo import gpudock_client

    ok_gpu, _, _ = gpudock_client.probe_local_env(bpy.context)
    if ok_gpu:
        print("[SKIP] Local GPU NeDO stack is fully installed; skipping non-CUDA block check.")
        return

    settings = bpy.context.scene.nedo_settings
    settings.execution_mode = "LOCAL_SOLVE"
    try:
        res = bpy.ops.nedo.submit_solve()
        assert "CANCELLED" in res, f"Expected CANCELLED without CUDA/NeDO stack, got {res}"
    except RuntimeError as exc:
        assert "Colab" in str(exc), f"Expected Colab guidance in RuntimeError: {exc}"
    rep = json.loads(settings.last_report_json)
    assert rep["ok"] is False
    assert "Colab" in str(rep.get("error", "")), f"Expected Colab guidance in error: {rep}"
    print("[PASS] 1. nedo.submit_solve blocks silent local mock fallback cleanly")


def _test_extended_soft_regions() -> tuple[bpy.types.Object, bpy.types.Object]:
    from blender_nedo import api, soft_cage_builder
    from scripts import generate_demo_character as gen_demo

    demo_res = gen_demo.build_demo_scene(
        frames=8,
        with_rest_overlap=False,
        run_nedo_setup=False,
    )
    if not hasattr(bpy.types.Scene, "nedo_settings"):
        _ensure_addon_registered()
    body_obj = demo_res["body_obj"]
    dress_obj = demo_res["dress_obj"]
    settings = bpy.context.scene.nedo_settings
    settings.body_object = body_obj
    settings.frame_start = 1
    settings.frame_end = 8
    settings.proxy_voxel_size = 0.011
    settings.auto_cage_voxel_size = 0.009

    # 2a. inspect_scene detects Bust, Glutes, Thighs, and Upper Arms
    inv = api.inspect_scene(bpy.context)
    det = list(inv.get("detected_soft_regions", []))
    assert any("Thigh_L" in s for s in det), f"Thigh_L not detected in inspect_scene: {det}"
    assert any("Thigh_R" in s for s in det), f"Thigh_R not detected in inspect_scene: {det}"
    assert any("UpperArm_L" in s for s in det), f"UpperArm_L not detected in inspect_scene: {det}"
    assert any("UpperArm_R" in s for s in det), f"UpperArm_R not detected in inspect_scene: {det}"

    # 2b. ABDOMEN_AUTO (front belly geometric detector)
    res_abd = api.build_soft_region("ABDOMEN_AUTO", young_kpa=9.0, context=bpy.context)
    assert res_abd["ok"] is True
    abd_cages = res_abd["cages"]
    assert len(abd_cages) == 1, f"Expected 1 abdomen cage, got {abd_cages}"
    abd_c = abd_cages[0]
    assert abd_c["name"] == "NeDO_Cage_Abdomen"
    assert abd_c["anchor_bone"] in {"spine_01", "spine_02", "pelvis"}, f"Bad abdomen anchor: {abd_c}"
    assert abd_c["sharp_edges_lt25"] == 0
    assert abd_c["min_proxy_clearance_mm"] >= 3.5, f"Abdomen cage too close to proxy: {abd_c}"
    print(f"[PASS] 2a. ABDOMEN_AUTO cage built (anchor={abd_c['anchor_bone']}, verts={abd_c['verts']})")

    # 2c. THIGHS_AUTO (independent L/R thigh bone anchoring + proxy keeps thigh weights)
    res_th = api.build_soft_region("THIGHS_AUTO", young_kpa=11.0, context=bpy.context)
    assert res_th["ok"] is True
    th_by_name = {c["name"]: c for c in res_th["cages"]}
    assert set(th_by_name.keys()) == {"NeDO_Cage_Thigh_L", "NeDO_Cage_Thigh_R"}, th_by_name.keys()
    assert th_by_name["NeDO_Cage_Thigh_L"]["anchor_bone"] == "thigh_l", th_by_name["NeDO_Cage_Thigh_L"]
    assert th_by_name["NeDO_Cage_Thigh_R"]["anchor_bone"] == "thigh_r", th_by_name["NeDO_Cage_Thigh_R"]
    proxy_obj = settings.proxy_collider
    assert proxy_obj is not None
    w_proxy_tl = soft_cage_builder.get_vgroup_weights(proxy_obj, "thigh_l")
    w_proxy_tr = soft_cage_builder.get_vgroup_weights(proxy_obj, "thigh_r")
    assert float(w_proxy_tl.max()) > 0.5, "thigh_l bone weight must NOT be stripped from rigid proxy!"
    assert float(w_proxy_tr.max()) > 0.5, "thigh_r bone weight must NOT be stripped from rigid proxy!"
    print(
        f"[PASS] 2b. THIGHS_AUTO built with independent anchors "
        f"(L={th_by_name['NeDO_Cage_Thigh_L']['anchor_bone']}, R={th_by_name['NeDO_Cage_Thigh_R']['anchor_bone']})"
    )

    # 2d. ARMS_AUTO (independent L/R upper-arm bone anchoring + proxy keeps arm weights)
    res_arm = api.build_soft_region("ARMS_AUTO", young_kpa=12.0, context=bpy.context)
    assert res_arm["ok"] is True
    arm_by_name = {c["name"]: c for c in res_arm["cages"]}
    assert set(arm_by_name.keys()) == {"NeDO_Cage_UpperArm_L", "NeDO_Cage_UpperArm_R"}, arm_by_name.keys()
    assert arm_by_name["NeDO_Cage_UpperArm_L"]["anchor_bone"] == "upperarm_l", arm_by_name["NeDO_Cage_UpperArm_L"]
    assert arm_by_name["NeDO_Cage_UpperArm_R"]["anchor_bone"] == "upperarm_r", arm_by_name["NeDO_Cage_UpperArm_R"]
    proxy_obj = settings.proxy_collider
    w_proxy_al = soft_cage_builder.get_vgroup_weights(proxy_obj, "upperarm_l")
    w_proxy_ar = soft_cage_builder.get_vgroup_weights(proxy_obj, "upperarm_r")
    assert float(w_proxy_al.max()) > 0.5, "upperarm_l bone weight must NOT be stripped from rigid proxy!"
    assert float(w_proxy_ar.max()) > 0.5, "upperarm_r bone weight must NOT be stripped from rigid proxy!"
    print(
        f"[PASS] 2c. ARMS_AUTO built with independent anchors "
        f"(L={arm_by_name['NeDO_Cage_UpperArm_L']['anchor_bone']}, R={arm_by_name['NeDO_Cage_UpperArm_R']['anchor_bone']})"
    )

    # 2e. FROM_SELECTION across BOTH thighs -> auto L/R split with per-side thigh_l / thigh_r anchors
    w_tl = soft_cage_builder.get_vgroup_weights(body_obj, "thigh_l")
    w_tr = soft_cage_builder.get_vgroup_weights(body_obj, "thigh_r")
    nv = len(body_obj.data.vertices)
    raw = np.empty(nv * 3, dtype=np.float32)
    body_obj.data.vertices.foreach_get("co", raw)
    pts = raw.reshape((nv, 3))
    # Front-outer mid-thigh selection on both legs
    sel_mask = (
        ((w_tl >= 0.45) | (w_tr >= 0.45))
        & (pts[:, 2] >= 0.58)
        & (pts[:, 2] <= 0.78)
        & (pts[:, 1] <= -0.02)
    )
    sel_verts = [int(i) for i in np.flatnonzero(sel_mask)]
    assert len(sel_verts) >= 40, f"Expected >=40 front thigh verts, got {len(sel_verts)}"
    res_sel = api.build_soft_region(
        "VERTICES",
        vert_indices=sel_verts,
        region_name="QuadPatch",
        auto_split_lr=True,
        young_kpa=10.0,
        context=bpy.context,
    )
    assert res_sel["ok"] is True and res_sel["split_lr"] is True
    sel_anchors = {c["name"]: c["anchor_bone"] for c in res_sel["cages"]}
    assert any(a == "thigh_l" for a in sel_anchors.values()), f"Missing thigh_l anchor: {sel_anchors}"
    assert any(a == "thigh_r" for a in sel_anchors.values()), f"Missing thigh_r anchor: {sel_anchors}"
    print(f"[PASS] 2d. FROM_SELECTION split L/R with independent limb anchors: {sel_anchors}")

    # Verify cumulative recess metadata retained previous active regions
    recess_meta = json.loads(str(settings.proxy_collider.get("nedo_recess_regions_json") or "{}"))
    assert any(k.startswith("ABDOMEN_AUTO") for k in recess_meta), f"Abdomen lost from cumulative recess: {recess_meta.keys()}"
    assert any(k.startswith("THIGHS_AUTO") for k in recess_meta), f"Thighs lost from cumulative recess: {recess_meta.keys()}"
    assert any(k.startswith("ARMS_AUTO") for k in recess_meta), f"Arms lost from cumulative recess: {recess_meta.keys()}"
    print(f"[PASS] 2e. Cumulative multi-region recess preserved ({len(recess_meta)} active recess passes)")

    return body_obj, dress_obj


def _test_alembic_and_usd_export(body_obj: bpy.types.Object, dress_obj: bpy.types.Object) -> None:
    from blender_nedo import api, exporter, importer
    from nedo_hybrid.runner import run_job_dir

    settings = bpy.context.scene.nedo_settings
    # Reset soft items to Bust for a fast 5-frame bake + Alembic/USD export test
    settings.soft_items.clear()
    settings.cloth_items.clear()
    settings.frame_start = 1
    settings.frame_end = 5
    settings.substeps = 2
    api.setup_character(
        body_name=body_obj.name,
        cloth_names=[dress_obj.name],
        soft_mode="BUST_AUTO",
        young_kpa=8.0,
        clear_penetration=True,
        context=bpy.context,
    )

    with tempfile.TemporaryDirectory(prefix="nedo_export_test_", ignore_cleanup_errors=True) as td:
        tmp = Path(td)

        # 3a. Guard rejects export before any NeDO MESH_CACHE is attached
        try:
            res_empty = bpy.ops.nedo.export_alembic(filepath=str(tmp / "should_fail.abc"))
            assert "CANCELLED" in res_empty, f"Expected CANCELLED before caches attached, got {res_empty}"
        except RuntimeError as exc:
            assert "MESH_CACHE" in str(exc) or "Alembic" in str(exc), f"Unexpected error: {exc}"
        assert not (tmp / "should_fail.abc").exists()

        # 3b. Run offline mock_solve to generate real verified .pc2 caches and bind MESH_CACHE
        job_id, inbox_dir = exporter.export_job_bundle(bpy.context, settings, str(tmp / "work"))
        outbox_dir = tmp / "work" / "outbox" / job_id
        run_job_dir(inbox_dir, outbox_dir, mock_solve=True)
        attached = importer.import_job_result(bpy.context, settings, outbox_dir)
        assert len(attached) >= 2, f"Expected >=2 attached caches, got {attached}"

        # Set a distinct scene frame range & selection to verify restoration after export
        bpy.context.scene.frame_start = 10
        bpy.context.scene.frame_end = 99
        for o in bpy.context.scene.objects:
            o.select_set(False)
        body_obj.select_set(True)
        bpy.context.view_layer.objects.active = body_obj

        # 3c. Export Alembic (.abc) via Blender operator
        abc_path = tmp / "character_baked.abc"
        res_abc = bpy.ops.nedo.export_alembic(filepath=str(abc_path))
        assert "FINISHED" in res_abc, f"Alembic export failed: {res_abc}"
        assert abc_path.is_file() and abc_path.stat().st_size > 1000
        rep_abc = api.get_last_report(bpy.context)
        assert rep_abc["ok"] is True and rep_abc["format"] == "ALEMBIC"
        assert set(rep_abc["objects"]) == {body_obj.name, dress_obj.name}, rep_abc
        assert bpy.context.scene.frame_start == 10 and bpy.context.scene.frame_end == 99

        # 3d. Export USD (.usd) via Blender operator & API
        usd_path = tmp / "character_baked.usd"
        res_usd = bpy.ops.nedo.export_usd(filepath=str(usd_path))
        assert "FINISHED" in res_usd, f"USD export failed: {res_usd}"
        assert usd_path.is_file() and usd_path.stat().st_size > 1000
        rep_usd = api.get_last_report(bpy.context)
        assert rep_usd["ok"] is True and rep_usd["format"] == "USD"
        assert set(rep_usd["objects"]) == {body_obj.name, dress_obj.name}, rep_usd
        assert bpy.context.scene.frame_start == 10 and bpy.context.scene.frame_end == 99

        usd_api_path = tmp / "character_api.usda"
        rep_api = api.export_baked_cache(str(usd_api_path), export_format="USD", context=bpy.context)
        assert rep_api["ok"] is True and usd_api_path.is_file() and usd_api_path.stat().st_size > 500

        # 3e. Re-import exported Alembic & USD into clean scenes and verify zero helper leaks
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.wm.alembic_import(filepath=str(abc_path))
        abc_meshes = {o.name for o in bpy.context.scene.objects if o.type == "MESH"}
        assert len(abc_meshes) == 2, f"Expected 2 meshes in imported Alembic, got {abc_meshes}"
        assert not any("NeDO_Cage" in n or "Proxy" in n for n in abc_meshes), abc_meshes

        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.wm.usd_import(filepath=str(usd_path))
        usd_meshes = {o.name for o in bpy.context.scene.objects if o.type == "MESH"}
        assert len(usd_meshes) == 2, f"Expected 2 meshes in imported USD, got {usd_meshes}"
        assert not any("NeDO_Cage" in n or "Proxy" in n for n in usd_meshes), usd_meshes
        # Release USD stage file handle before temp directory cleanup on Windows
        bpy.ops.wm.read_factory_settings(use_empty=True)

        print(
            f"[PASS] 3. Alembic ({abc_path.stat().st_size:,} B) & USD ({usd_path.stat().st_size:,} B) "
            f"export + clean re-import verified (zero helper mesh leaks)"
        )


def main() -> None:
    _ensure_addon_registered()
    _test_local_solve_submit_guard()
    body_obj, dress_obj = _test_extended_soft_regions()
    _test_alembic_and_usd_export(body_obj, dress_obj)
    print("ALL_EXTENDED_TESTS_PASSED")


if __name__ == "__main__":
    main()
