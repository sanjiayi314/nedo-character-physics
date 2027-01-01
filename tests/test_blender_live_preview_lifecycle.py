# SPDX-License-Identifier: Apache-2.0
"""Blender 5.4 headless lifecycle, hot-update, UI, and zero-pollution tests for M2 Live Preview.

Runs with `--backend mock` always, and ALSO tests the real WebGPU worker (e.g. AMD RX 6650 XT
D3D12) whenever ``NEDO_LIVE_TEST_PYTHON`` is set in the environment pointing to a Python
interpreter with ``wgpu``, ``numpy``, and ``scipy`` installed.

Run under Blender 5.4:
    blender --background --factory-startup --python-exit-code 1 \
        --python tests/test_blender_live_preview_lifecycle.py
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from multiprocessing import shared_memory
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

try:
    import bpy
    from mathutils import Euler
except ImportError:
    import pytest

    pytest.importorskip("bpy")
    raise

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import generate_demo_character as demo_gen  # noqa: E402
from nedo_hybrid.live_protocol import open_shared_memory  # noqa: E402


# ---------------------------------------------------------------------------
# Fake UILayout recorder to execute real Panel.draw() & AddonPreferences.draw()
# ---------------------------------------------------------------------------


class _FakeOperatorProps:
    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)


class _FakeUILayout:
    def __init__(
        self,
        ops_log: list[str],
        props_log: list[str],
        labels_log: list[str],
        lists_log: list[str] | None = None,
        prop_enabled: dict[str, bool] | None = None,
        op_enabled: dict[str, bool] | None = None,
        parent_enabled: bool = True,
    ) -> None:
        self.ops_log = ops_log
        self.props_log = props_log
        self.labels_log = labels_log
        self.lists_log = lists_log if lists_log is not None else []
        self.prop_enabled = prop_enabled if prop_enabled is not None else {}
        self.op_enabled = op_enabled if op_enabled is not None else {}
        self._parent_enabled = bool(parent_enabled)
        self.enabled = True
        self.scale_x = 1.0
        self.scale_y = 1.0
        self.alignment = "EXPAND"

    def _effective_enabled(self) -> bool:
        return bool(self._parent_enabled and self.enabled)

    def _child(self) -> "_FakeUILayout":
        return _FakeUILayout(
            self.ops_log,
            self.props_log,
            self.labels_log,
            self.lists_log,
            self.prop_enabled,
            self.op_enabled,
            parent_enabled=self._effective_enabled(),
        )

    def box(self) -> "_FakeUILayout":
        return self._child()

    def row(self, align: bool = False) -> "_FakeUILayout":
        return self._child()

    def column(self, align: bool = False) -> "_FakeUILayout":
        return self._child()

    def split(self, factor: float = 0.5, align: bool = False) -> "_FakeUILayout":
        return self._child()

    def separator(self, factor: float = 1.0) -> None:
        pass

    def label(self, text: str = "", icon: str = "NONE") -> None:
        self.labels_log.append(str(text))

    def prop(self, data: Any, prop_name: str, **kwargs: Any) -> None:
        name = str(prop_name)
        self.props_log.append(name)
        self.prop_enabled[name] = self._effective_enabled()

    def prop_search(self, data: Any, prop_name: str, search_data: Any, search_prop: str, **kwargs: Any) -> None:
        name = str(prop_name)
        self.props_log.append(name)
        self.prop_enabled[name] = self._effective_enabled()

    def template_list(self, listtype_name: str, *args: Any, **kwargs: Any) -> None:
        self.lists_log.append(str(listtype_name))

    def operator(self, op_id: str, text: str = "", icon: str = "NONE") -> _FakeOperatorProps:
        name = str(op_id)
        self.ops_log.append(name)
        self.op_enabled[name] = self._effective_enabled()
        return _FakeOperatorProps()


# ---------------------------------------------------------------------------
# Scene Baseline Snapshot & Strict Zero-Pollution Assertions
# ---------------------------------------------------------------------------


@dataclass
class SceneBaseline:
    body_name: str
    body_hide_get: bool
    body_hide_viewport: bool
    body_hide_render: bool
    body_rest_verts: np.ndarray
    body_modifiers: list[tuple[str, str, str | None, bool]]
    body_shape_keys: list[tuple[str, float, np.ndarray]]
    body_materials: list[tuple[str, int]]
    object_names: list[str]
    mesh_names: list[str]
    handler_counts: dict[str, int]


def capture_baseline(body_obj: bpy.types.Object) -> SceneBaseline:
    nv = len(body_obj.data.vertices)
    buf = np.empty(nv * 3, dtype=np.float32)
    body_obj.data.vertices.foreach_get("co", buf)

    mods = [
        (
            m.name,
            m.type,
            (m.object.name if getattr(m, "object", None) is not None else None),
            bool(m.show_viewport),
        )
        for m in body_obj.modifiers
    ]
    sks: list[tuple[str, float, np.ndarray]] = []
    if body_obj.data.shape_keys is not None:
        for kb in body_obj.data.shape_keys.key_blocks:
            kbuf = np.empty(nv * 3, dtype=np.float32)
            kb.data.foreach_get("co", kbuf)
            sks.append((kb.name, float(kb.value), kbuf.copy()))

    mats = [(m.name, int(m.users)) for m in body_obj.data.materials if m is not None]
    return SceneBaseline(
        body_name=body_obj.name,
        body_hide_get=bool(body_obj.hide_get()),
        body_hide_viewport=bool(body_obj.hide_viewport),
        body_hide_render=bool(body_obj.hide_render),
        body_rest_verts=buf.copy(),
        body_modifiers=mods,
        body_shape_keys=sks,
        body_materials=mats,
        object_names=sorted(o.name for o in bpy.data.objects),
        mesh_names=sorted(m.name for m in bpy.data.meshes),
        handler_counts={
            "frame_change_post": len(bpy.app.handlers.frame_change_post),
            "depsgraph_update_post": len(bpy.app.handlers.depsgraph_update_post),
            "undo_pre": len(bpy.app.handlers.undo_pre),
            "undo_post": len(bpy.app.handlers.undo_post),
            "redo_post": len(getattr(bpy.app.handlers, "redo_post", [])),
            "load_pre": len(bpy.app.handlers.load_pre),
            "render_pre": len(bpy.app.handlers.render_pre),
            "save_pre": len(bpy.app.handlers.save_pre),
        },
    )


def assert_zero_pollution(baseline: SceneBaseline, label: str, *, shm_name: str | None = None) -> None:
    body_obj = bpy.data.objects.get(baseline.body_name)
    assert body_obj is not None, f"[{label}] Original body {baseline.body_name!r} missing!"
    assert bool(body_obj.hide_get()) == baseline.body_hide_get, (
        f"[{label}] body.hide_get() not restored: {body_obj.hide_get()} != {baseline.body_hide_get}"
    )
    assert bool(body_obj.hide_viewport) == baseline.body_hide_viewport, (
        f"[{label}] body.hide_viewport altered: {body_obj.hide_viewport} != {baseline.body_hide_viewport}"
    )
    assert bool(body_obj.hide_render) == baseline.body_hide_render, (
        f"[{label}] body.hide_render altered: {body_obj.hide_render} != {baseline.body_hide_render}"
    )

    nv = len(body_obj.data.vertices)
    assert nv * 3 == baseline.body_rest_verts.size, f"[{label}] Vertex count changed!"
    cur_buf = np.empty(nv * 3, dtype=np.float32)
    body_obj.data.vertices.foreach_get("co", cur_buf)
    assert np.array_equal(cur_buf, baseline.body_rest_verts), f"[{label}] Original body rest vertices modified!"

    cur_mods = [
        (
            m.name,
            m.type,
            (m.object.name if getattr(m, "object", None) is not None else None),
            bool(m.show_viewport),
        )
        for m in body_obj.modifiers
    ]
    assert cur_mods == baseline.body_modifiers, f"[{label}] Modifiers altered: {cur_mods} != {baseline.body_modifiers}"

    cur_sks: list[tuple[str, float, np.ndarray]] = []
    if body_obj.data.shape_keys is not None:
        for kb in body_obj.data.shape_keys.key_blocks:
            kbuf = np.empty(nv * 3, dtype=np.float32)
            kb.data.foreach_get("co", kbuf)
            cur_sks.append((kb.name, float(kb.value), kbuf))
    assert len(cur_sks) == len(baseline.body_shape_keys), (
        f"[{label}] Shape key count changed: {len(cur_sks)} != {len(baseline.body_shape_keys)}"
    )
    for (n1, v1, a1), (n0, v0, a0) in zip(cur_sks, baseline.body_shape_keys):
        assert n1 == n0 and abs(v1 - v0) < 1e-6 and np.array_equal(a1, a0), (
            f"[{label}] Shape key {n0!r} altered!"
        )

    cur_mats = [(m.name, int(m.users)) for m in body_obj.data.materials if m is not None]
    assert cur_mats == baseline.body_materials, f"[{label}] Materials/users altered: {cur_mats} != {baseline.body_materials}"

    cur_objs = sorted(o.name for o in bpy.data.objects)
    cur_meshes = sorted(m.name for m in bpy.data.meshes)
    assert cur_objs == baseline.object_names, f"[{label}] Orphan/missing objects: {cur_objs} != {baseline.object_names}"
    assert cur_meshes == baseline.mesh_names, f"[{label}] Orphan/missing meshes: {cur_meshes} != {baseline.mesh_names}"

    cur_handlers = {
        "frame_change_post": len(bpy.app.handlers.frame_change_post),
        "depsgraph_update_post": len(bpy.app.handlers.depsgraph_update_post),
        "undo_pre": len(bpy.app.handlers.undo_pre),
        "undo_post": len(bpy.app.handlers.undo_post),
        "redo_post": len(getattr(bpy.app.handlers, "redo_post", [])),
        "load_pre": len(bpy.app.handlers.load_pre),
        "render_pre": len(bpy.app.handlers.render_pre),
        "save_pre": len(bpy.app.handlers.save_pre),
    }
    assert cur_handlers == baseline.handler_counts, (
        f"[{label}] Leaked app handlers: {cur_handlers} != {baseline.handler_counts}"
    )

    if shm_name:
        leaked = False
        probe: shared_memory.SharedMemory | None = None
        try:
            probe = open_shared_memory(name=shm_name, create=False, track=False)
            leaked = True
        except FileNotFoundError:
            leaked = False
        finally:
            if probe is not None:
                try:
                    probe.close()
                except Exception:
                    pass
        assert not leaked, f"[{label}] SharedMemory segment {shm_name!r} leaked after teardown!"


# ---------------------------------------------------------------------------
# Addon / Scene Setup Helpers
# ---------------------------------------------------------------------------


def _ensure_addon():
    if "blender_nedo" in sys.modules:
        mod = sys.modules["blender_nedo"]
    else:
        mod = importlib.import_module("blender_nedo")
    if not hasattr(bpy.types.Scene, "nedo_settings"):
        mod.register()
    return mod


def _build_showcase_with_two_cages() -> tuple[bpy.types.Object, bpy.types.Object]:
    """Build 31,324-vert Showcase_Body + Showcase_Rig + real Bust_L/Bust_R cages & proxy."""
    demo_res = demo_gen.build_demo_scene(frames=120, with_rest_overlap=False, run_nedo_setup=False)
    body_obj = demo_res["body_obj"]
    rig_obj = demo_res["rig_obj"]
    assert isinstance(body_obj, bpy.types.Object) and isinstance(rig_obj, bpy.types.Object)
    assert len(body_obj.data.vertices) == 31324, f"Expected 31,324 verts, got {len(body_obj.data.vertices)}"

    # Add real Shape Keys to Showcase_Body to prove 100% Shape Key preservation!
    sk_basis = body_obj.shape_key_add(name="Basis", from_mix=False)
    sk_morph = body_obj.shape_key_add(name="LivePreview_Morph", from_mix=False)
    sk_morph.value = 0.15
    nv = len(body_obj.data.vertices)
    raw = np.empty(nv * 3, dtype=np.float32)
    sk_basis.data.foreach_get("co", raw)
    morph = raw.reshape((nv, 3)).copy()
    morph[:, 2] += 0.002
    sk_morph.data.foreach_set("co", morph.ravel())
    bpy.context.view_layer.update()

    api = importlib.import_module("blender_nedo.api")
    ctx = bpy.context
    settings = ctx.scene.nedo_settings
    settings.frame_start = 1
    settings.frame_end = 120

    res = api.setup_character(
        body_name=body_obj.name,
        soft_mode="BUST_AUTO",
        young_kpa=6.0,
        context=ctx,
    )
    assert res["ok"] is True, f"setup_character failed: {res}"
    assert len(settings.soft_items) == 2, f"Expected 2 bust cages (L+R), got {len(settings.soft_items)}"

    # Keep cages & proxy visually hidden via Eye icon (matching Express Prepare), NEVER hide_viewport!
    express = importlib.import_module("blender_nedo.express_tools")
    if settings.proxy_collider is not None:
        express.hide_helper_keep_depsgraph(ctx, settings.proxy_collider)
    for it in settings.soft_items:
        if it.cage_obj is not None:
            express.hide_helper_keep_depsgraph(ctx, it.cage_obj)
    ctx.scene.frame_set(1)
    ctx.view_layer.update()
    return body_obj, rig_obj


def _verify_bilingual_ui_draw(ctx: bpy.types.Context, settings) -> None:
    """Verify Express & Pro panels + AddonPreferences draw cleanly in ZH and EN (IDLE & RUNNING)."""
    ui_mod = importlib.import_module("blender_nedo.ui")
    props_mod = importlib.import_module("blender_nedo.properties")

    orig_mode = str(settings.ui_mode)
    orig_lang = str(settings.ui_language)
    orig_active = bool(settings.live_preview_active)
    orig_status = str(settings.live_preview_status)
    try:
        panel_inst = type("_PanelStub", (), {})()
        for active_flag in (False, True):
            settings.live_preview_active = active_flag
            settings.live_preview_status = "D3D12 | 60 FPS | 4.2 ms | minJ 0.85" if active_flag else ""
            for mode in ("EXPRESS", "EXPERT"):
                settings.ui_mode = mode
                for lang in ("ZH", "EN"):
                    settings.ui_language = lang
                    ops_log: list[str] = []
                    props_log: list[str] = []
                    labels_log: list[str] = []
                    lists_log: list[str] = []
                    prop_en: dict[str, bool] = {}
                    op_en: dict[str, bool] = {}
                    panel_inst.layout = _FakeUILayout(ops_log, props_log, labels_log, lists_log, prop_en, op_en)
                    ui_mod.NEDO_PT_main.draw(panel_inst, ctx)
                    if mode == "EXPRESS" and len(settings.soft_items) > 1:
                        assert "NEDO_UL_soft_list" in lists_log, "Minor #2: Express Card 2 missing cage selector list!"
                    if not active_flag:
                        assert "nedo.start_live_preview" in ops_log, f"Missing start btn in {mode}/{lang}"
                        assert "nedo.check_live_preview_env" in ops_log, f"Missing check btn in {mode}/{lang}"
                    else:
                        assert "nedo.stop_live_preview" in ops_log, f"Missing stop btn in {mode}/{lang}"
                        assert "nedo.reset_live_preview" in ops_log, f"Missing reset btn in {mode}/{lang}"

        # Minor #2: Express physics controls disabled when settings.is_running=True while Stop stays enabled!
        orig_running = bool(settings.is_running)
        try:
            settings.ui_mode = "EXPRESS"
            settings.is_running = True
            settings.live_preview_active = True
            ops_log, props_log, labels_log, lists_log, prop_en, op_en = [], [], [], [], {}, {}
            panel_inst.layout = _FakeUILayout(ops_log, props_log, labels_log, lists_log, prop_en, op_en)
            ui_mod.NEDO_PT_main.draw(panel_inst, ctx)
            for p_name in ("preset", "young_modulus_kpa", "tissue_preset", "global_soft_damping"):
                assert prop_en.get(p_name) is False, f"Express prop {p_name!r} must be disabled while is_running=True"
            assert op_en.get("nedo.stop_live_preview") is True, "Stop Live Preview must remain accessible!"
        finally:
            settings.is_running = orig_running

        # Also exercise AddonPreferences.draw() in ZH and EN
        class _PrefsStub:
            default_sync_dir = ""
            gpudock_python_path = ""
            nedo_repo_dir = ""
            gpudock_gpu_order = "L4,A100,T4"
            gpudock_retry_seconds = 30.0
            gpudock_max_wait_minutes = 15.0
            gpudock_total_timeout_minutes = 90.0
            local_python_path = ""
            local_device = "AUTO"
            amd_opencl_enabled = False
            amd_opencl_python_path = ""
            amd_opencl_config_path = ""
            live_preview_python_path = ""
            live_preview_backend = "AUTO"
            layout: Any = None

        prefs_stub = _PrefsStub()
        for lang in ("ZH", "EN"):
            settings.ui_language = lang
            ops_log, props_log, labels_log = [], [], []
            prefs_stub.layout = _FakeUILayout(ops_log, props_log, labels_log)
            props_mod.NedoAddonPreferences.draw(prefs_stub, ctx)
            assert "live_preview_python_path" in props_log
            assert "live_preview_backend" in props_log
            assert "nedo.check_live_preview_env" in ops_log
    finally:
        settings.ui_mode = orig_mode
        settings.ui_language = orig_lang
        settings.live_preview_active = orig_active
        settings.live_preview_status = orig_status


# ---------------------------------------------------------------------------
# Full Backend Lifecycle Verification (Runs for BOTH Mock and Real RX 6650 XT)
# ---------------------------------------------------------------------------


def _run_backend_lifecycle_suite(
    *,
    label: str,
    body_obj: bpy.types.Object,
    rig_obj: bpy.types.Object,
    worker_python: str | None,
    backend: str,
    expect_gpu: bool,
) -> dict[str, Any]:
    api = importlib.import_module("blender_nedo.api")
    lp_mod = importlib.import_module("blender_nedo.live_preview")
    ctx = bpy.context
    scene = ctx.scene
    settings = scene.nedo_settings

    # Ensure clean start frame & cache dir inside a temp folder so cold->warm cache test is deterministic
    tmp_cache = Path(tempfile.mkdtemp(prefix=f"nedo_lp_test_{label}_"))
    settings.cache_dir = str(tmp_cache)
    scene.frame_set(1)
    ctx.view_layer.update()

    # 1. Environment probe
    env_res = api.check_live_preview_env(worker_python=worker_python, backend=backend, context=ctx)
    assert env_res["ok"] is True, f"[{label}] check_live_preview_env failed: {env_res}"
    if expect_gpu:
        assert str(env_res["backend"]).lower() in ("d3d12", "vulkan", "metal"), (
            f"[{label}] Expected real GPU backend, got {env_res}"
        )
    print(f"[PASS] [{label}] 1. Env probe: {env_res['message']}")

    # 2. Offline bake mutual exclusion check
    settings.is_running = True
    blocked = False
    try:
        api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
    except RuntimeError:
        blocked = True
    finally:
        settings.is_running = False
    assert blocked, f"[{label}] Live Preview must refuse to start while settings.is_running is True"

    # Capture strict baseline snapshot
    baseline = capture_baseline(body_obj)

    # 3. Start Live Preview (cold start -> prepares 2 cages Bust_L + Bust_R via worker Python)
    t0 = time.perf_counter()
    start_res = api.start_live_preview(
        worker_python=worker_python,
        backend=backend,
        start_modal=False,
        context=ctx,
    )
    cold_start_s = time.perf_counter() - t0
    assert start_res["ok"] is True, f"[{label}] start_live_preview failed: {start_res}"
    assert start_res["state"] == "RUNNING"
    assert start_res["cache_hit"] is False
    assert len(start_res["cages"]) == 2
    assert start_res["num_tets"] > 100
    assert start_res["num_pins"] > 10
    assert start_res["num_capsules"] >= 4
    if expect_gpu:
        assert str(start_res["backend"]).lower() in ("d3d12", "vulkan", "metal")

    session = lp_mod.get_live_preview_session()
    shm_name_1 = str(start_res["shm_name"])
    preview_obj = bpy.data.objects.get(start_res["preview_object"])
    assert preview_obj is not None, f"[{label}] Preview object missing"
    assert preview_obj.name == f"_NeDO_LivePreview_{body_obj.name}"
    assert preview_obj.hide_render is True
    assert len(preview_obj.modifiers) == 0, "Preview object must have 0 modifiers"
    assert preview_obj.data.shape_keys is None, "Preview mesh copy must have shape keys stripped"
    assert [m.name for m in preview_obj.data.materials] == [m.name for m in body_obj.data.materials]
    assert body_obj.hide_get() is True, "Original body must be hidden via Eye-icon hide_set(True)"
    assert body_obj.hide_viewport is False, "NEVER set hide_viewport=True on original body!"
    assert settings.live_preview_active is True

    # 4. Step 30 animated frames on 31,324-vert Showcase_Body -> measure soft disp, non-soft error, timing & anti-recursion
    nv = len(body_obj.data.vertices)
    soft_vert_mask = np.zeros(nv, dtype=bool)
    soft_vert_mask[session._packed_skin_body_ids] = True
    non_soft_mask = ~soft_vert_mask
    assert int(soft_vert_mask.sum()) > 100
    assert int(non_soft_mask.sum()) > 25000

    max_soft_disp_mm = 0.0
    max_non_soft_err_m = 0.0
    min_j_overall = 10.0
    worker_ms_samples: list[float] = []
    main_tick_ms_samples: list[float] = []

    base_buf = np.empty(nv * 3, dtype=np.float32)
    prev_buf = np.empty(nv * 3, dtype=np.float32)

    for f in range(1, 31):
        scene.frame_set(f)
        ctx.view_layer.update()
        t_tick = time.perf_counter()
        tick_res = session.tick(ctx, wait_frame=True, wait_timeout_s=10.0)
        main_tick_ms_samples.append((time.perf_counter() - t_tick) * 1000.0)
        assert tick_res["active"] is True and tick_res["got_new"] is True, f"[{label}] Frame {f} failed: {tick_res}"

        dg = ctx.evaluated_depsgraph_get()
        ev_body = body_obj.evaluated_get(dg)
        lp_mod._read_mesh_positions_flat(ev_body.data, base_buf)
        lp_mod._read_mesh_positions_flat(preview_obj.data, prev_buf)
        base_pts = base_buf.reshape((nv, 3))
        prev_pts = prev_buf.reshape((nv, 3))
        diff = np.linalg.norm(prev_pts - base_pts, axis=1)

        soft_disp_mm = float(np.max(diff[soft_vert_mask])) * 1000.0
        non_soft_err_m = float(np.max(diff[non_soft_mask]))
        max_soft_disp_mm = max(max_soft_disp_mm, soft_disp_mm)
        max_non_soft_err_m = max(max_non_soft_err_m, non_soft_err_m)

        lf = session._last_frame
        assert lf is not None
        assert lf.inverted_tets == 0, f"[{label}] Frame {f} had inverted_tets={lf.inverted_tets}"
        assert lf.min_j > 0.0 and np.isfinite(lf.min_j), f"[{label}] Frame {f} bad min_j={lf.min_j}"
        min_j_overall = min(min_j_overall, float(lf.min_j))
        worker_ms_samples.append(float(lf.worker_ms))

    assert max_soft_disp_mm > 0.25, f"[{label}] Expected non-zero soft displacement, got {max_soft_disp_mm:.4f} mm"
    assert max_non_soft_err_m < 1e-6, f"[{label}] Non-soft vertices drifted by {max_non_soft_err_m:.3e} m!"

    # Verify depsgraph_update_post filters preview self-updates with ZERO recursive triggers!
    src_before = session.dg_source_triggers
    filt_before = session.dg_filtered_preview_self
    session.pose_dirty = False
    preview_obj.data.update()
    ctx.view_layer.update()
    assert session.dg_source_triggers == src_before, (
        f"[{label}] Preview self-update leaked into dg_source_triggers ({src_before} -> {session.dg_source_triggers})!"
    )
    assert session.pose_dirty is False, f"[{label}] Preview self-update falsely set pose_dirty=True!"
    assert session.dg_filtered_preview_self >= filt_before + 1, (
        f"[{label}] Expected preview self-update to be filtered ({filt_before} -> {session.dg_filtered_preview_self})"
    )
    print(
        f"[PASS] [{label}] 2. 30-frame animated 31,324v Showcase_Body (2 cages): "
        f"peak_soft={max_soft_disp_mm:.2f} mm, non_soft_err={max_non_soft_err_m:.1e} m, "
        f"min_J={min_j_overall:.3f}, worker_P50={np.percentile(worker_ms_samples, 50):.2f} ms, "
        f"dg_self_filtered={session.dg_filtered_preview_self}"
    )

    # 5. Live Hot Parameter Updates (kPa + damping + ANATOMICAL_LAYERED tissue) without device recreation!
    settings.soft_items[0].young_modulus_kpa = 3.5
    settings.global_soft_damping = 4.0
    settings.soft_items[0].tissue_preset = "ANATOMICAL_LAYERED"
    settings.soft_items[0].tissue_surface_softness = 0.80
    assert abs(settings.soft_items[1].young_modulus_kpa - 3.5) < 1e-4, "L/R mirror sync failed"
    assert settings.soft_items[1].tissue_preset == "ANATOMICAL_LAYERED", "L/R tissue mirror sync failed"

    for f in range(31, 36):
        scene.frame_set(f)
        ctx.view_layer.update()
        t_res = session.tick(ctx, wait_frame=True, wait_timeout_s=10.0)
        assert t_res["active"] is True and t_res["got_new"] is True
        assert session._last_frame.min_j > 0.0 and session._last_frame.inverted_tets == 0

    assert session.hot_param_updates_sent >= 1, f"[{label}] Expected hot_param_updates_sent >= 1"
    stats = session.client.get_stats()
    if expect_gpu:
        assert int(stats.get("device_creations", 1)) == 1, f"[{label}] GPUDevice recreated during hot update: {stats}"
    assert int(stats.get("param_rev", 0)) >= 1
    print(f"[PASS] [{label}] 3. Live hot-update (3.5 kPa + damping 4.0 + ANATOMICAL_LAYERED): param_rev={stats.get('param_rev')}, device_creations={stats.get('device_creations', 0)}")

    # 5b. Regression guard: non-tissue scalar slider drags send incremental diffs without tissue_up_axis
    recorded_patches: list[dict[str, Any]] = []
    orig_update_params = session.client.update_params

    def _spy_update_params(params: dict[str, Any], *args: Any, **kwargs: Any):
        recorded_patches.append(params)
        return orig_update_params(params, *args, **kwargs)

    session.client.update_params = _spy_update_params  # type: ignore[method-assign]
    try:
        settings.soft_items[0].young_modulus_kpa = 4.25
        settings.global_soft_damping = 6.5
        assert session._sync_hot_params_if_changed(settings) is True, (
            f"[{label}] Expected incremental hot-param sync to fire"
        )
    finally:
        session.client.update_params = orig_update_params  # type: ignore[method-assign]
    assert len(recorded_patches) == 1, f"[{label}] Expected 1 update_params call, got {recorded_patches}"
    for cage_patch in recorded_patches[0].get("cages", ()):
        assert "tissue_up_axis" not in cage_patch, f"[{label}] Static tissue_up_axis leaked into incremental patch: {cage_patch}"
        assert set(cage_patch.keys()) <= {"cage_index", "young_modulus_pa", "soft_damping"}, (
            f"[{label}] Unexpected unchanged keys in incremental patch: {cage_patch}"
        )
    print(f"[PASS] [{label}] 3b. Incremental hot-param diff omits tissue_up_axis and unchanged keys: {recorded_patches[0]}")

    # 6. RESET_JUMP on backward & large forward scrub + explicit Reset + INTERACTIVE_CLOCK bone drag
    scene.frame_set(5)
    ctx.view_layer.update()
    jump_back = session.tick(ctx, wait_frame=True, wait_timeout_s=10.0)
    assert jump_back["dt_mode"] == "RESET_JUMP", f"[{label}] Expected RESET_JUMP on backward scrub, got {jump_back}"
    assert session._last_frame.min_j > 0.0 and session._last_frame.inverted_tets == 0

    scene.frame_set(40)
    ctx.view_layer.update()
    jump_fwd = session.tick(ctx, wait_frame=True, wait_timeout_s=10.0)
    assert jump_fwd["dt_mode"] == "RESET_JUMP", f"[{label}] Expected RESET_JUMP on large forward jump, got {jump_fwd}"
    assert session.reset_jumps_sent >= 2

    rst_res = api.reset_live_preview(wait_ack=True, context=ctx)
    assert rst_res["ok"] is True
    # Regression guard: immediate post-reset tick(wait_frame=True) must never wait past client._seq!
    post_rst = session.tick(ctx, wait_frame=True, wait_timeout_s=2.0)
    assert post_rst["ok"] is True and post_rst["active"] is True, f"[{label}] Post-reset tick deadlocked: {post_rst}"

    # Interactive clock test (frame unchanged + bone drag)
    pb_spine = rig_obj.pose.bones.get("spine_03")
    assert pb_spine is not None
    orig_rot_mode = pb_spine.rotation_mode
    orig_quat = pb_spine.rotation_quaternion.copy()
    orig_euler = pb_spine.rotation_euler.copy()
    try:
        src_trig_pre = session.dg_source_triggers
        pb_spine.rotation_mode = "XYZ"
        pb_spine.rotation_euler = Euler((0.12, 0.0, 0.0), "XYZ")
        rig_obj.update_tag()
        ctx.view_layer.update()
        time.sleep(0.006)
        assert session.dg_source_triggers > src_trig_pre, f"[{label}] Pose bone drag did not trigger depsgraph source update"
        inter_res = session.tick(ctx, wait_frame=True, wait_timeout_s=10.0)
        assert inter_res["dt_mode"] == "INTERACTIVE_CLOCK", f"[{label}] Expected INTERACTIVE_CLOCK, got {inter_res}"
        assert session._last_frame.min_j > 0.0
    finally:
        pb_spine.rotation_euler = orig_euler
        pb_spine.rotation_quaternion = orig_quat
        pb_spine.rotation_mode = orig_rot_mode
        rig_obj.update_tag()
        ctx.view_layer.update()

    print(f"[PASS] [{label}] 4. RESET_JUMP ({session.reset_jumps_sent}x), explicit Reset, and INTERACTIVE_CLOCK bone drag OK")

    # 7. Clean STOP + zero-pollution check + warm cache verification
    stop_res = api.stop_live_preview(context=ctx)
    assert stop_res["ok"] is True and stop_res["state"] == "IDLE"
    assert settings.live_preview_active is False
    scene.frame_set(1)
    ctx.view_layer.update()
    assert_zero_pollution(baseline, f"{label}:STOP", shm_name=shm_name_1)

    t_warm = time.perf_counter()
    start_res_2 = api.start_live_preview(
        worker_python=worker_python,
        backend=backend,
        start_modal=False,
        context=ctx,
    )
    warm_start_s = time.perf_counter() - t_warm
    assert start_res_2["ok"] is True and start_res_2["cache_hit"] is True, (
        f"[{label}] Expected warm model cache hit on 2nd start: {start_res_2}"
    )
    shm_name_2 = str(start_res_2["shm_name"])
    print(f"[PASS] [{label}] 5. STOP zero-pollution + warm cache hit (cold={cold_start_s:.2f}s, warm={warm_start_s:.2f}s)")

    # 8. render_pre teardown (real Workbench 64x64 render)
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = 64
    scene.render.resolution_y = 64
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(tmp_cache / "render_pre_check.png")
    bpy.ops.render.render(write_still=True)
    assert session.render_pre_triggered is True, f"[{label}] render_pre did not trigger teardown"
    assert session.state == "IDLE" and settings.live_preview_active is False
    assert_zero_pollution(baseline, f"{label}:render_pre", shm_name=shm_name_2)
    print(f"[PASS] [{label}] 6. render_pre real Workbench render zero-pollution teardown OK")

    # 9. undo_pre teardown (clean zero-undo-pollution undo AND dirty multi-edit snapshot via undo_post sweep!)
    rig_name = rig_obj.name
    body_name = body_obj.name
    bpy.ops.ed.undo_push(message="live_preview_s0_baseline")
    rig_obj.location.x = 0.005
    bpy.ops.ed.undo_push(message="live_preview_s1_user_move")

    s_u1 = api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
    shm_u1 = str(s_u1["shm_name"])
    for f in range(1, 4):
        scene.frame_set(f)
        ctx.view_layer.update()
        session.tick(ctx, wait_frame=True, wait_timeout_s=10.0)
    res_u1 = bpy.ops.ed.undo()
    assert "FINISHED" in res_u1
    assert session.undo_pre_triggered is True and session.state == "IDLE"
    # Re-fetch Blender ID pointers invalidated by memfile undo
    scene = bpy.context.scene
    settings = scene.nedo_settings
    body_obj = bpy.data.objects[body_name]
    rig_obj = bpy.data.objects[rig_name]
    assert settings.live_preview_active is False
    assert abs(float(rig_obj.location.x)) < 1e-6, (
        f"[{label}] Live Preview polluted Undo stack (rig.x={rig_obj.location.x})"
    )
    scene.frame_set(1)
    ctx.view_layer.update()
    assert_zero_pollution(baseline, f"{label}:undo_pre_clean", shm_name=shm_u1)

    # Dirty multi-edit undo snapshot captured mid-preview (resurrects preview in S1 -> undo_post sweeps it!)
    bpy.ops.ed.undo_push(message="live_preview_dirty_s0")
    s_u2 = api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
    shm_u2 = str(s_u2["shm_name"])
    rig_obj.location.x = 0.01
    bpy.ops.ed.undo_push(message="live_preview_dirty_s1_with_preview")
    rig_obj.location.x = 0.02
    bpy.ops.ed.undo_push(message="live_preview_dirty_s2_with_preview")
    res_u2 = bpy.ops.ed.undo()
    assert "FINISHED" in res_u2
    assert session.undo_pre_triggered is True and session.undo_post_swept is True
    assert session.state == "IDLE"
    scene = bpy.context.scene
    settings = scene.nedo_settings
    body_obj = bpy.data.objects[body_name]
    rig_obj = bpy.data.objects[rig_name]
    assert settings.live_preview_active is False
    assert abs(float(rig_obj.location.x) - 0.01) < 1e-6
    rig_obj.location.x = 0.0
    ctx.view_layer.update()
    assert_zero_pollution(baseline, f"{label}:undo_pre_dirty", shm_name=shm_u2)
    print(f"[PASS] [{label}] 7. undo_pre (clean zero-undo-pollution + dirty undo_post sweep) teardown OK")

    # 10. Abrupt worker crash recovery (hard kill real worker PID -> tick detects crash -> 100% zero pollution & SHM release)
    s_cr = api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
    shm_cr = str(s_cr["shm_name"])
    assert session.client is not None and session.client._proc is not None
    real_worker_pid = int(session.client.worker_hello.get("pid") or session.client._proc.pid)
    if os.name == "nt":
        import ctypes  # noqa: PLC0415

        handle = ctypes.windll.kernel32.OpenProcess(1, False, real_worker_pid)
        if handle:
            try:
                ctypes.windll.kernel32.TerminateProcess(handle, 137)
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        else:
            session.client._proc.kill()
    else:
        import signal  # noqa: PLC0415

        os.kill(real_worker_pid, signal.SIGKILL)
    session.client._proc.wait(timeout=5.0)
    crash_tick = session.tick(ctx, force_push=True)
    assert crash_tick["active"] is False and crash_tick["reason"] == "worker_crash"
    assert session.crash_detected is True and session.state == "IDLE"
    assert settings.live_preview_active is False
    assert_zero_pollution(baseline, f"{label}:worker_crash", shm_name=shm_cr)
    print(f"[PASS] [{label}] 8. Abrupt worker crash recovery + zero leaked SHM/datablocks OK")

    # Restore settings defaults cleanly for next suite
    settings.soft_items[0].young_modulus_kpa = 6.0
    settings.soft_items[0].tissue_preset = "UNIFORM"
    settings.global_soft_damping = 10.0

    return {
        "label": label,
        "backend": str(start_res["backend"]),
        "adapter": str(start_res["adapter"]),
        "cold_start_s": round(cold_start_s, 3),
        "warm_start_s": round(warm_start_s, 3),
        "peak_soft_disp_mm": round(max_soft_disp_mm, 3),
        "non_soft_err_m": max_non_soft_err_m,
        "min_j_overall": round(min_j_overall, 4),
        "worker_p50_ms": round(float(np.percentile(worker_ms_samples, 50)), 3),
        "worker_p95_ms": round(float(np.percentile(worker_ms_samples, 95)), 3),
        "main_tick_p50_ms": round(float(np.percentile(main_tick_ms_samples, 50)), 3),
        "num_verts": int(start_res["num_verts"]),
        "num_tets": int(start_res["num_tets"]),
        "num_pins": int(start_res["num_pins"]),
        "num_capsules": int(start_res["num_capsules"]),
    }


def _run_audit_regression_suite(
    *,
    body_obj: bpy.types.Object,
    rig_obj: bpy.types.Object,
    worker_python: str | None,
    backend: str,
) -> None:
    """Targeted regression tests for v0.7.0 Astra audit findings (B1, B2, M01, M03, M04, M05, M06, M07, M14, M16, M20, Minors)."""
    import threading  # noqa: PLC0415
    from types import SimpleNamespace  # noqa: PLC0415

    api = importlib.import_module("blender_nedo.api")
    lp_mod = importlib.import_module("blender_nedo.live_preview")
    ctx = bpy.context
    scene = ctx.scene
    settings = scene.nedo_settings
    session = lp_mod.get_live_preview_session()
    body_name = body_obj.name
    rig_name = rig_obj.name

    tmp_reg = Path(tempfile.mkdtemp(prefix="nedo_lp_audit_reg_"))
    settings.cache_dir = str(tmp_reg)
    scene.frame_set(1)
    ctx.view_layer.update()

    # --- Minor #7: _import_live_protocol does not permanently mutate sys.path ---
    sys_path_before = list(sys.path)
    lp_imported, _rt = lp_mod._import_live_protocol(ctx)
    assert lp_imported is not None
    assert list(sys.path) == sys_path_before, "Minor #7: _import_live_protocol mutated sys.path permanently!"

    # --- M20: Invalid explicit worker_python / backend / off-main-thread checks ---
    bad_backend = api.check_live_preview_env(backend="bogus_backend_xyz", context=ctx)
    assert bad_backend["ok"] is False and bad_backend.get("error"), f"Minor #4 bad backend contract: {bad_backend}"

    bad_nonexist = api.check_live_preview_env(
        worker_python=str(tmp_reg / "does_not_exist_python.exe"),
        backend=backend,
        context=ctx,
    )
    assert bad_nonexist["ok"] is False and bad_nonexist.get("error"), f"M20 nonexistent explicit python: {bad_nonexist}"

    if bpy.app.binary_path:
        bad_blender_bin = api.check_live_preview_env(
            worker_python=bpy.app.binary_path,
            backend="mock",
            context=ctx,
        )
        assert bad_blender_bin["ok"] is False, f"M20 Blender GUI binary was accepted for mock: {bad_blender_bin}"

    dummy_file = tmp_reg / "fake_tool.txt"
    dummy_file.write_text("not python", encoding="utf-8")
    bad_dummy = api.check_live_preview_env(worker_python=str(dummy_file), backend="mock", context=ctx)
    assert bad_dummy["ok"] is False, f"M20 arbitrary file was accepted as Python: {bad_dummy}"

    thread_err: list[str] = []

    def _off_main():
        try:
            api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
        except RuntimeError as exc:
            thread_err.append(str(exc))

    th = threading.Thread(target=_off_main)
    th.start()
    th.join(timeout=5.0)
    assert thread_err and "main thread" in thread_err[0].lower(), f"M20-B api main-thread guard failed: {thread_err}"
    print("[PASS] [AUDIT] M20/Minor#4/#7: executable validation, JSON error contract, API main-thread guard & clean sys.path OK")

    # --- B1: Pre-existing user object & mesh named _NeDO_LivePreview_<body_name> MUST NEVER be deleted! ---
    user_mesh = bpy.data.meshes.new(f"_NeDO_LivePreviewMesh_{body_name}")
    user_mesh.from_pydata([(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0)], [], [(0, 1, 2)])
    user_mesh["user_sentinel"] = "KEEP_ME_MESH"
    user_obj = bpy.data.objects.new(f"_NeDO_LivePreview_{body_name}", user_mesh)
    user_obj["user_sentinel"] = "KEEP_ME_OBJ"
    scene.collection.objects.link(user_obj)

    # Also test Minor #3: object-linked material override on body_obj!
    obj_link_mat = bpy.data.materials.new("Audit_ObjectLinked_Mat")
    orig_slot0_link = body_obj.material_slots[0].link if len(body_obj.material_slots) > 0 else "DATA"
    orig_slot0_mat = body_obj.material_slots[0].material if len(body_obj.material_slots) > 0 else None
    if len(body_obj.material_slots) > 0:
        body_obj.material_slots[0].link = "OBJECT"
        body_obj.material_slots[0].material = obj_link_mat
    obj_mat_users_before = int(obj_link_mat.users)

    try:
        base_b1 = capture_baseline(body_obj)
        s_b1 = api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
        assert s_b1["ok"] is True
        owned_preview_name = str(s_b1["preview_object"])
        assert owned_preview_name != user_obj.name, "B1: Session collided with user's object name instead of keeping it safe!"
        owned_preview = bpy.data.objects[owned_preview_name]
        assert owned_preview.get(lp_mod.PREVIEW_OWNER_PROP), "B1: Owned preview object missing ownership tag!"
        assert owned_preview.data.get(lp_mod.PREVIEW_OWNER_PROP), "B1: Owned preview mesh missing ownership tag!"
        assert user_obj.name in bpy.data.objects and bpy.data.objects[user_obj.name].get("user_sentinel") == "KEEP_ME_OBJ"
        assert user_mesh.name in bpy.data.meshes and bpy.data.meshes[user_mesh.name].get("user_sentinel") == "KEEP_ME_MESH"

        # Minor #3 check: object-linked material copied without duplicating datablocks
        if len(body_obj.material_slots) > 0:
            assert owned_preview.material_slots[0].link == "OBJECT"
            assert owned_preview.material_slots[0].material == obj_link_mat

        # M14 check: warm cache file uses full 64-char SHA-256 hex
        cache_files = list((tmp_reg / "live_preview_cache").glob("live_model_*.npz"))
        assert cache_files and len(cache_files[0].stem) == len("live_model_") + 64, (
            f"M14: Expected 64-char SHA-256 cache filename, got {[p.name for p in cache_files]}"
        )

        # Stop & verify user object untouched, owned preview gone, buffers & shm_name cleared (Minor #6)
        st_b1 = api.stop_live_preview(context=ctx)
        assert st_b1["ok"] is True and st_b1.get("cleanup_errors") == []
        assert user_obj.name in bpy.data.objects and bpy.data.objects[user_obj.name].get("user_sentinel") == "KEEP_ME_OBJ"
        assert user_mesh.name in bpy.data.meshes and bpy.data.meshes[user_mesh.name].get("user_sentinel") == "KEEP_ME_MESH"
        assert owned_preview_name not in bpy.data.objects
        assert session.model is None and session.shm_name == "" and session.status_dict()["shm_name"] == ""
        assert int(obj_link_mat.users) == obj_mat_users_before, "Minor #3: Object-linked material user count leaked!"
        assert_zero_pollution(base_b1, "AUDIT:B1_user_collision_preserved")
    finally:
        if len(body_obj.material_slots) > 0:
            body_obj.material_slots[0].link = orig_slot0_link
            body_obj.material_slots[0].material = orig_slot0_mat
        if obj_link_mat.name in bpy.data.materials and obj_link_mat.users == 0:
            bpy.data.materials.remove(obj_link_mat)
        if user_obj.name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[user_obj.name], do_unlink=True)
        if user_mesh.name in bpy.data.meshes:
            bpy.data.meshes.remove(bpy.data.meshes[user_mesh.name])

    # --- B1 (duplicated preview object): user copy inherits ownership tags but MUST NEVER be deleted! ---
    s_dup = api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
    orig_prev = bpy.data.objects[str(s_dup["preview_object"])]
    dup_obj = orig_prev.copy()
    dup_mesh = orig_prev.data.copy()
    dup_obj.data = dup_mesh
    dup_obj["user_dup_sentinel"] = "KEEP_DUP"
    scene.collection.objects.link(dup_obj)
    dup_obj_name = dup_obj.name
    dup_mesh_name = dup_mesh.name
    assert dup_obj.get(lp_mod.PREVIEW_OWNER_PROP) == orig_prev.get(lp_mod.PREVIEW_OWNER_PROP), "Duplicate should inherit tag"
    try:
        st_dup = api.stop_live_preview(context=ctx)
        assert st_dup["ok"] is True
        assert str(s_dup["preview_object"]) not in bpy.data.objects, "Original owned preview was not removed"
        assert dup_obj_name in bpy.data.objects and bpy.data.objects[dup_obj_name].get("user_dup_sentinel") == "KEEP_DUP", (
            "B1 regression: stop() deleted user-duplicated preview object!"
        )
        assert dup_mesh_name in bpy.data.meshes, "B1 regression: stop() deleted user-duplicated preview mesh!"
        # Also verify persistent undo_post reconciliation leaves user duplicate completely intact!
        lp_mod._reconcile_persisted_preview_datablocks(scene, trigger="undo_post")
        assert dup_obj_name in bpy.data.objects and dup_mesh_name in bpy.data.meshes, (
            "B1 regression: persistent reconcile deleted user-duplicated preview object!"
        )
    finally:
        if dup_obj_name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[dup_obj_name], do_unlink=True)
        if dup_mesh_name in bpy.data.meshes:
            bpy.data.meshes.remove(bpy.data.meshes[dup_mesh_name])
    print("[PASS] [AUDIT] B1 + M14 + Minor#3/#6: user same-name & duplicated preview preserved, object-linked mat OK, buffers released")

    # --- B2: Reassigning preview_obj.data = body_obj.data MUST abort with ZERO corruption to body_obj ---
    base_b2 = capture_baseline(body_obj)
    s_b2 = api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
    shm_b2 = str(s_b2["shm_name"])
    scene.frame_set(4)
    ctx.view_layer.update()
    assert session.tick(ctx, wait_frame=True, wait_timeout_s=10.0)["active"] is True
    p_obj_b2 = bpy.data.objects[str(s_b2["preview_object"])]
    p_obj_b2.data = body_obj.data  # Malicious / accidental datablock swap!

    # Direct write-site guard check
    write_blocked = False
    try:
        dg_now = ctx.evaluated_depsgraph_get()
        loc_anim, _ = lp_mod._eval_mesh_world_bl(body_obj, dg_now, session._body_buf_flat)
        session._apply_preview_display(body_obj, p_obj_b2, dg_now, loc_anim)
    except lp_mod._PreviewOwnershipViolationError:
        write_blocked = True
    assert write_blocked, "B2: _apply_preview_display did not refuse writing into body_obj.data!"

    # Tick aborts cleanly & removes owned preview object + orphaned owned preview mesh without harming body_obj.data!
    tamper_res = session.tick(ctx, force_push=True)
    assert tamper_res["active"] is False and tamper_res["reason"] == "preview_datablock_tampered", tamper_res
    assert session.state == "IDLE" and settings.live_preview_active is False
    scene.frame_set(1)
    ctx.view_layer.update()
    assert_zero_pollution(base_b2, "AUDIT:B2_datablock_swap_zero_corruption", shm_name=shm_b2)
    print("[PASS] [AUDIT] B2: preview_obj.data = body_obj.data aborted with ZERO body mesh corruption & 0 orphans")

    # --- M01: save_pre cleanly stops preview BEFORE .blend serialization & repeated Undo/Redo sweeps owned preview ---
    base_m01 = capture_baseline(body_obj)
    s_save = api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
    shm_save = str(s_save["shm_name"])
    save_blend = tmp_reg / "m01_save_pre_clean.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(save_blend), copy=True)
    assert session.save_pre_triggered is True, "M01: save_pre handler did not stop Live Preview before save!"
    assert session.state == "IDLE" and settings.live_preview_active is False
    assert_zero_pollution(base_m01, "AUDIT:M01_save_pre", shm_name=shm_save)

    # Repeated Undo -> Redo into a mid-preview dirty snapshot: redo_post MUST sweep owned preview cleanly!
    bpy.ops.ed.undo_push(message="m01_redo_s0")
    s_rd = api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
    shm_rd = str(s_rd["shm_name"])
    rig_obj.location.x = 0.015
    bpy.ops.ed.undo_push(message="m01_redo_s1_mid_preview")
    bpy.ops.ed.undo()
    assert session.state == "IDLE"
    bpy.ops.ed.redo()
    # Re-fetch IDs after memfile undo/redo
    scene = bpy.context.scene
    settings = scene.nedo_settings
    body_obj = bpy.data.objects[body_name]
    rig_obj = bpy.data.objects[rig_name]
    assert not any(lp_mod.PREVIEW_OWNER_PROP in o for o in bpy.data.objects), "M01: redo resurrected owned preview object!"
    assert not any(lp_mod.PREVIEW_OWNER_PROP in m for m in bpy.data.meshes), "M01: redo resurrected owned preview mesh!"
    assert body_obj.hide_get() is False, "M01: body remained hidden after redo into mid-preview snapshot!"
    assert settings.live_preview_active is False
    assert session._last_undo_restore_meta is None, "M01: _last_undo_restore_meta was not consumed after undo_post!"
    rig_obj.location.x = 0.0
    ctx.view_layer.update()
    assert_zero_pollution(base_m01, "AUDIT:M01_redo_reconcile", shm_name=shm_rd)

    # M01 (2nd ordinary undo): intentionally user-hide body_obj -> ordinary undo MUST NOT clobber user visibility!
    bpy.ops.ed.undo_push(message="m01_user_hidden_s0")
    body_obj.hide_set(True)
    bpy.ops.ed.undo_push(message="m01_user_hidden_s1")
    rig_obj.location.x = 0.004
    bpy.ops.ed.undo_push(message="m01_user_hidden_s2")
    bpy.ops.ed.undo()
    scene = bpy.context.scene
    settings = scene.nedo_settings
    body_obj = bpy.data.objects[body_name]
    rig_obj = bpy.data.objects[rig_name]
    assert body_obj.hide_get() is True, "M01 regression: stale undo metadata overwrote user body visibility on 2nd undo!"
    body_obj.hide_set(False)
    rig_obj.location.x = 0.0
    ctx.view_layer.update()
    print("[PASS] [AUDIT] M01: save_pre stopped before .blend write, undo/redo clean, & _last_undo_restore_meta consumed once")

    # --- M03 (no double-clock during is_animation_playing) + M04 (zero stale delta on RESET_JUMP) + M05 (paused health) ---
    base_m03 = capture_baseline(body_obj)
    s_m03 = api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
    shm_m03 = str(s_m03["shm_name"])
    for f in range(1, 15):
        scene.frame_set(f)
        ctx.view_layer.update()
        assert session.tick(ctx, wait_frame=True, wait_timeout_s=10.0)["active"] is True

    # Simulate 60 Hz modal timer firing 3 times while animation playback is active on unchanged frame 14!
    playing_ctx = SimpleNamespace(
        scene=scene,
        screen=SimpleNamespace(is_animation_playing=True),
        evaluated_depsgraph_get=ctx.evaluated_depsgraph_get,
        view_layer=ctx.view_layer,
    )
    sent_before = session.frames_sent
    sim_t_before = session._sim_time
    for force_flag in (False, False, True):
        time.sleep(0.02)
        t_play = session.tick(playing_ctx, force_push=force_flag)
        assert t_play["active"] is True
        assert t_play["pushed_seq"] is None, f"M03: Playback injected extra pose on unchanged frame (force={force_flag}): {t_play}"
        assert t_play["dt_mode"] == "TIMELINE_STEP"
    assert session.frames_sent == sent_before, "M03: Double-clock fired during is_animation_playing!"
    assert abs(session._sim_time - sim_t_before) < 1e-12, "M03: sim_time advanced on unchanged playback frame!"

    # M04: Non-blocking RESET_JUMP clears _last_cage_delta_bl IMMEDIATELY so old deformation never bleeds onto new pose
    assert session._last_cage_delta_bl is not None and float(np.max(np.abs(session._last_cage_delta_bl))) > 1e-5
    scene.frame_set(1)
    ctx.view_layer.update()
    jump_nb = session.tick(ctx, wait_frame=False)
    assert jump_nb["active"] is True and jump_nb["dt_mode"] == "RESET_JUMP"
    assert session._last_cage_delta_bl is None, "M04: Stale _last_cage_delta_bl was NOT cleared on RESET_JUMP!"
    # Preview mesh immediately equals undeformed frame 1 body pose (< 1e-6 m)!
    dg1 = ctx.evaluated_depsgraph_get()
    nv = len(body_obj.data.vertices)
    b1_buf = np.empty(nv * 3, dtype=np.float32)
    p1_buf = np.empty(nv * 3, dtype=np.float32)
    lp_mod._read_mesh_positions_flat(body_obj.evaluated_get(dg1).data, b1_buf)
    lp_mod._read_mesh_positions_flat(bpy.data.objects[str(s_m03["preview_object"])].data, p1_buf)
    bleed_m = float(np.max(np.linalg.norm((p1_buf - b1_buf).reshape((nv, 3)), axis=1)))
    assert bleed_m < 1e-6, f"M04: Old-pose deformation bled onto new pose after RESET_JUMP ({bleed_m:.3e} m)!"

    # M05: Pause health check detects worker death even while PAUSED!
    session.pause()
    assert session.state == "PAUSED"
    p_tick = session.tick(ctx)
    assert p_tick["active"] is True and p_tick["state"] == "PAUSED" and p_tick["pushed_seq"] is None
    assert session.client is not None and session.client._proc is not None
    session.client._proc.kill()
    session.client._proc.wait(timeout=5.0)
    p_dead = session.tick(ctx)
    assert p_dead["active"] is False and p_dead["reason"] == "worker_crash", f"M05: PAUSED missed worker crash: {p_dead}"
    assert session.state == "IDLE"
    assert_zero_pollution(base_m03, "AUDIT:M03_M04_M05", shm_name=shm_m03)
    print("[PASS] [AUDIT] M03 + M04 + M05: no playback double-clock, zero RESET_JUMP bleed, PAUSED crash detection OK")

    # --- M06: Explicit view_layer restore when user switches active view layer mid-preview ---
    orig_vl = ctx.view_layer
    orig_vl_name = orig_vl.name
    vl2 = scene.view_layers.new(name="NeDO_Audit_SecondVL")
    try:
        assert body_obj.hide_get(view_layer=orig_vl) is False
        assert body_obj.hide_get(view_layer=vl2) is False
        s_vl = api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
        assert s_vl["ok"] is True
        assert body_obj.hide_get(view_layer=orig_vl) is True
        assert body_obj.hide_get(view_layer=vl2) is True
        if ctx.window is not None:
            ctx.window.view_layer = vl2
        st_vl = api.stop_live_preview(context=ctx)
        assert st_vl["ok"] is True
        assert body_obj.hide_get(view_layer=orig_vl) is False, "M06: body remained hidden in originating view_layer!"
        assert body_obj.hide_get(view_layer=vl2) is False, "M06: body remained hidden in second view_layer!"
    finally:
        if ctx.window is not None and orig_vl_name in scene.view_layers:
            ctx.window.view_layer = scene.view_layers[orig_vl_name]
        if "NeDO_Audit_SecondVL" in scene.view_layers:
            scene.view_layers.remove(scene.view_layers["NeDO_Audit_SecondVL"])
    print("[PASS] [AUDIT] M06: explicit view_layer hide & restore verified across multiple view layers")

    # --- M06 / M11: Renaming body_obj mid-preview STILL restores visibility via pointer identity! ---
    s_ren = api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
    assert s_ren["ok"] is True
    assert body_obj.hide_get() is True
    try:
        body_obj.name = f"{body_name}_Renamed_MidPreview"
        st_ren = api.stop_live_preview(context=ctx)
        assert st_ren["ok"] is True and st_ren.get("cleanup_errors") == [], f"M06/M11 rename stop failed: {st_ren}"
        assert body_obj.hide_get() is False, "M06/M11 regression: renamed body_obj remained permanently hidden!"
    finally:
        body_obj.name = body_name
    print("[PASS] [AUDIT] M06/M11: mid-preview body rename still restored visibility cleanly via RNA pointer")

    # --- M16-A & M16-B: Reject unverified proxy (even with body_object set), plus detect binding/cage append changes ---
    other_mesh = bpy.data.meshes.new("OtherChar_Mesh")
    other_mesh.from_pydata([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], [], [(0, 1, 2)])
    other_body = bpy.data.objects.new("OtherChar_Body", other_mesh)
    scene.collection.objects.link(other_body)

    foreign_proxy_mesh = bpy.data.meshes.new("Foreign_Proxy_Mesh")
    foreign_proxy_mesh.from_pydata([(5.0, 5.0, 0.0), (6.0, 5.0, 0.0), (5.0, 6.0, 0.0)], [], [(0, 1, 2)])
    foreign_proxy = bpy.data.objects.new("Foreign_Arbitrary_Proxy", foreign_proxy_mesh)
    scene.collection.objects.link(foreign_proxy)

    prev_body_setting = settings.body_object
    prev_proxy_setting = settings.proxy_collider
    try:
        settings.body_object = other_body
        mismatch_blocked = False
        try:
            api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
        except ValueError:
            mismatch_blocked = True
        assert mismatch_blocked, "M16: Startup silently switched body_object to another character instead of rejecting!"

        # M16-A: Explicitly set body_object = body_obj, but assign unrelated arbitrarily named proxy -> MUST reject!
        settings.body_object = prev_body_setting
        settings.proxy_collider = foreign_proxy
        foreign_blocked = False
        try:
            api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
        except ValueError:
            foreign_blocked = True
        assert foreign_blocked, "M16-A: Unverified arbitrary proxy accepted for explicitly configured rigged body!"
        settings.proxy_collider = prev_proxy_setting

        # M16-B (1): Changing settings.body_object mid-session triggers clean integrity stop!
        s_m16a = api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
        assert s_m16a["ok"] is True
        settings.body_object = other_body
        t_m16a = session.tick(ctx)
        assert t_m16a["active"] is False and t_m16a["reason"] == "bindings_changed", f"M16-B body_object change missed: {t_m16a}"
        settings.body_object = prev_body_setting

        # M16-B (2): Appending a new cage item mid-session triggers clean integrity stop!
        s_m16b = api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
        assert s_m16b["ok"] is True
        settings.soft_items.add()
        try:
            t_m16b = session.tick(ctx)
            assert t_m16b["active"] is False and t_m16b["reason"] == "soft_items_changed", (
                f"M16-B appended cage missed: {t_m16b}"
            )
        finally:
            settings.soft_items.remove(len(settings.soft_items) - 1)
    finally:
        settings.body_object = prev_body_setting
        settings.proxy_collider = prev_proxy_setting
        bpy.data.objects.remove(other_body, do_unlink=True)
        bpy.data.meshes.remove(other_mesh)
        bpy.data.objects.remove(foreign_proxy, do_unlink=True)
        bpy.data.meshes.remove(foreign_proxy_mesh)
    print("[PASS] [AUDIT] M16-A/B: body/proxy mismatch, unverified proxy, binding change, & cage append cleanly detected")

    # --- M20-A/B: Pre-exec UNC/WindowsApps py.exe validation + all public api.* off-main-thread guards ---
    if sys.platform == "win32":
        import subprocess as _subp  # noqa: PLC0415

        orig_check_out = _subp.check_output
        spawned: list[object] = []

        def _forbid_spawn(*args, **kwargs):
            spawned.append(args)
            raise AssertionError("M20-A: subprocess spawned before validating py.exe path!")

        _subp.check_output = _forbid_spawn  # type: ignore[assignment]
        try:
            assert lp_mod._resolve_py_launcher_exe(Path(r"\\evil-server\share\py.exe")) == ""
            assert lp_mod._resolve_py_launcher_exe(Path(r"C:\FakeHome\AppData\Local\Microsoft\WindowsApps\py.exe")) == ""
            assert not spawned, f"M20-A: unexpected subprocess calls: {spawned}"
        finally:
            _subp.check_output = orig_check_out  # type: ignore[assignment]

    for fn_name, call_fn in (
        ("check_live_preview_env", lambda: api.check_live_preview_env(context=None)),
        ("stop_live_preview", lambda: api.stop_live_preview(context=None)),
        ("reset_live_preview", lambda: api.reset_live_preview(context=None)),
        ("get_live_preview_status", lambda: api.get_live_preview_status(context=None)),
    ):
        errs_mt: list[str] = []

        def _run_off(cf=call_fn, out=errs_mt):
            try:
                cf()
            except RuntimeError as exc:
                out.append(str(exc))

        t_mt = threading.Thread(target=_run_off)
        t_mt.start()
        t_mt.join(timeout=5.0)
        assert errs_mt and "main thread" in errs_mt[0].lower(), f"M20-B {fn_name} missed main-thread guard: {errs_mt}"
    print("[PASS] [AUDIT] M20-A/B: UNC/WindowsApps py.exe pre-exec rejection + all api.* main-thread guards OK")

    # --- M03 (1ms interactive tick deferral) + Minor #5 (pin_attachment_mode committed only after send_pose succeeds) ---
    s_m03b = api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
    assert s_m03b["ok"] is True
    try:
        # 1ms interactive dirty tick MUST NOT inflate dt_frame to 8.33ms (defers cleanly until >= 1/240s!)
        session.pose_dirty = True
        sent_pre = session.frames_sent
        sim_pre = session._sim_time
        session._last_pose_mono = time.perf_counter() - 0.001
        t_1ms = session.tick(ctx, force_push=True)
        assert t_1ms["active"] is True and t_1ms["pushed_seq"] is None, f"M03: 1ms tick inflated dt instead of deferring: {t_1ms}"
        assert session.frames_sent == sent_pre and abs(session._sim_time - sim_pre) < 1e-12

        # Minor #5: Change pin_attachment_mode while send_pose() rejects (returns None) -> mode MUST NOT commit yet!
        orig_pin_mode = str(settings.soft_items[0].pin_attachment_mode)
        new_pin_mode = "TRIANGLE" if orig_pin_mode != "TRIANGLE" else "RIGID_KABSCH"
        orig_send = session.client.send_pose
        rejected_calls: list[str] = []

        def _reject_once(*args, **kwargs):
            rejected_calls.append(str(kwargs.get("dt_mode", "")))
            return None

        try:
            settings.soft_items[0].pin_attachment_mode = new_pin_mode
            session.client.send_pose = _reject_once
            t_rej = session.tick(ctx, force_push=True)
            assert t_rej["active"] is True and t_rej["pushed_seq"] is None
            assert rejected_calls == ["RESET_JUMP"], f"Minor #5 expected RESET_JUMP attempt, got {rejected_calls}"
            assert session.pin_attachment_modes[0] == orig_pin_mode, (
                "Minor #5 regression: pin_attachment_mode committed before send_pose succeeded!"
            )
            assert session._pending_pin_mode_reset is not None, "Minor #5: pending reset flag lost after rejected send_pose!"

            # Restore real send_pose -> next tick MUST still issue RESET_JUMP and commit new_pin_mode!
            session.client.send_pose = orig_send
            t_ok = session.tick(ctx, wait_frame=True, wait_timeout_s=10.0)
            assert t_ok["active"] is True and t_ok["dt_mode"] == "RESET_JUMP" and t_ok["pushed_seq"] is not None
            assert session.pin_attachment_modes[0] == new_pin_mode
            assert session._pending_pin_mode_reset is None
        finally:
            session.client.send_pose = orig_send
            settings.soft_items[0].pin_attachment_mode = orig_pin_mode
    finally:
        api.stop_live_preview(context=ctx)
    print("[PASS] [AUDIT] M03 (1ms deferral) + Minor #5 (attachment mode commit gated on send_pose success) OK")

    # --- B1 (ambiguous duplicate-token group + user collection preservation) + M11 (Bake gate) ---
    s_b1_col = api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
    p_col_obj = bpy.data.objects[str(s_b1_col["preview_object"])]
    extra_user_col = bpy.data.collections.new("Audit_User_KeepCol")
    scene.collection.children.link(extra_user_col)
    extra_user_col.objects.link(p_col_obj)
    try:
        # stop() MUST unlink ONLY session collections and preserve p_col_obj in extra_user_col with cleanup_errors!
        st_ext = api.stop_live_preview(context=ctx)
        assert st_ext["ok"] is False and len(st_ext.get("cleanup_errors", [])) >= 1, (
            f"B1/M11: Expected cleanup_errors when preview linked to user collection: {st_ext}"
        )
        assert p_col_obj.name in extra_user_col.objects, "B1: stop() unlinked preview object from user-owned collection!"
        assert session._pending_cleanup is True

        # M11 Bake gate MUST block offline Bake while _pending_cleanup is True!
        bake_blocked = False
        try:
            bake_ret = bpy.ops.nedo.submit_solve(mock_solve=True)
            bake_blocked = "CANCELLED" in bake_ret
        except RuntimeError as exc:
            bake_blocked = "Offline Bake blocked" in str(exc)
        assert bake_blocked, "M11: Offline Bake was NOT blocked during pending cleanup!"
        bake_rep = api.get_last_report(ctx)
        assert bake_rep.get("ok") is False and bake_rep.get("cleanup_errors"), f"M11 bad bake gate report: {bake_rep}"

        # Once user unlinks extra_user_col, retry stop() cleans up completely!
        extra_user_col.objects.unlink(p_col_obj)
        st_retry = api.stop_live_preview(context=ctx)
        assert st_retry["ok"] is True and st_retry.get("cleanup_errors") == [] and session._pending_cleanup is False
    finally:
        if extra_user_col.name in scene.collection.children:
            scene.collection.children.unlink(extra_user_col)
        if extra_user_col.name in bpy.data.collections:
            bpy.data.collections.remove(extra_user_col)

    # Ambiguous duplicate-token group in persistent reconcile MUST preserve BOTH objects safely
    amb_tok = "audit_ambiguous_tok_1234"
    amb_m1 = bpy.data.meshes.new("_NeDO_LivePreviewMesh_Amb1")
    amb_m2 = bpy.data.meshes.new("_NeDO_LivePreviewMesh_Amb2")
    amb_o1 = bpy.data.objects.new("_NeDO_LivePreview_AmbOrig", amb_m1)
    amb_o2 = bpy.data.objects.new("_NeDO_LivePreview_AmbOrig.001", amb_m2)
    for ao in (amb_o1, amb_o2):
        ao[lp_mod.PREVIEW_OWNER_PROP] = amb_tok
        ao[lp_mod.PREVIEW_KIND_PROP] = "object"
        ao[lp_mod.PREVIEW_ORIG_NAME_PROP] = "_NeDO_LivePreview_AmbOrig"
        scene.collection.objects.link(ao)
    try:
        lp_mod._reconcile_persisted_preview_datablocks(scene, trigger="undo_post")
        assert amb_o1.name in bpy.data.objects and amb_o2.name in bpy.data.objects, (
            "B1: Persistent reconcile deleted object from ambiguous duplicate-token group!"
        )
    finally:
        for ao in (amb_o1, amb_o2):
            if ao.name in bpy.data.objects:
                bpy.data.objects.remove(bpy.data.objects[ao.name], do_unlink=True)
        for am in (amb_m1, amb_m2):
            if am.name in bpy.data.meshes:
                bpy.data.meshes.remove(bpy.data.meshes[am.name])
    print("[PASS] [AUDIT] B1 (user-col & ambiguous duplicate-token preservation) + M11 (Bake gate) OK")

    # --- M07 (rest-bone fallback uses arm_eval.matrix_world @ bone.matrix_local, NOT body_mw) ---
    from mathutils import Matrix as _Mat  # noqa: PLC0415

    fake_rest_bone = SimpleNamespace(matrix_local=_Mat.Translation((0.0, 0.0, 1.25)))
    fake_arm = SimpleNamespace(
        evaluated_get=lambda _dg: SimpleNamespace(
            pose=None,
            data=SimpleNamespace(bones={"spine_03": fake_rest_bone}),
            matrix_world=_Mat.Translation((2.0, 0.0, 0.0)),
        )
    )
    fake_body = SimpleNamespace(
        evaluated_get=lambda _dg: SimpleNamespace(matrix_world=_Mat.Translation((-9.0, -9.0, -9.0)))
    )
    cap_test = lp_mod._TrackedCapsule(
        name="spine_03",
        bone_name="spine_03",
        p0_local=(0.0, 0.0, 0.0),
        p1_local=(0.0, 0.0, 0.1),
        p0_rest_bl=(2.0, 0.0, 1.25),
        p1_rest_bl=(2.0, 0.0, 1.35),
        radius=0.05,
    )
    caps_out, _mids = lp_mod._evaluate_capsules_bl([cap_test], fake_body, fake_arm, ctx.evaluated_depsgraph_get(), None, 1.0 / 30.0)
    assert np.allclose(caps_out[0, 0:3], [2.0, 0.0, 1.25], atol=1e-5), (
        f"M07 regression: rest-bone fallback used wrong transform: {caps_out[0, 0:3]}"
    )

    # --- M14 (O_EXCL FileExistsError MUST NOT unlink existing temp file!) ---
    m14_dir = tmp_reg / "m14_excl_test"
    m14_dir.mkdir(exist_ok=True)
    m14_src = m14_dir / "src.npz"
    m14_src.write_bytes(b"dummy")
    m14_dst = m14_dir / "dst.npz"
    orig_tok_hex = lp_mod.secrets.token_hex
    lp_mod.secrets.token_hex = lambda _n=8: "deadbeefdeadbeef"  # type: ignore[assignment]
    existing_tmp = m14_dir / f"dst_{os.getpid()}_deadbeefdeadbeef.tmp.npz"
    existing_tmp.write_bytes(b"EXISTING_PROTECTED")
    try:
        m14_raised = False
        try:
            lp_mod._atomic_publish_cache_file(m14_src, m14_dst, SimpleNamespace(load_live_model_npz=lambda _p: None))
        except OSError:
            m14_raised = True
        assert m14_raised, "M14: Expected OSError after 8 FileExistsError collisions"
        assert existing_tmp.is_file() and existing_tmp.read_bytes() == b"EXISTING_PROTECTED", (
            "M14 regression: O_EXCL collision unlinked pre-existing temp file!"
        )
    finally:
        lp_mod.secrets.token_hex = orig_tok_hex  # type: ignore[assignment]

    # --- M05 (modal ignores event.timer is None & rolls back cleanly when modal_handler_add returns False) ---
    ops_mod = importlib.import_module("blender_nedo.operators")
    tick_calls: list[int] = []
    fake_session = SimpleNamespace(session_generation=7, tick=lambda _c: tick_calls.append(1))
    orig_get_sess = ops_mod.get_live_preview_session
    orig_is_act = ops_mod.is_live_preview_active
    ops_mod.get_live_preview_session = lambda: fake_session
    ops_mod.is_live_preview_active = lambda: True
    try:
        dummy_op = SimpleNamespace(
            _timer="OWNED_TIMER_TOKEN",
            _app_timer=None,
            _generation=7,
            _wm=None,
            _remove_timer=lambda _c=None: None,
            report=lambda *_a, **_kw: None,
            bl_idname="nedo.live_preview_modal",
        )
        # event.timer is None -> MUST NOT tick!
        r_none = ops_mod.NEDO_OT_live_preview_modal.modal(
            dummy_op, ctx, SimpleNamespace(type="TIMER", value="NOTHING", timer=None)
        )
        assert r_none == {"PASS_THROUGH"} and len(tick_calls) == 0, "M05: modal ticked on event.timer is None!"
        # Foreign timer -> MUST NOT tick!
        r_foreign = ops_mod.NEDO_OT_live_preview_modal.modal(
            dummy_op, ctx, SimpleNamespace(type="TIMER", value="NOTHING", timer="FOREIGN_TIMER")
        )
        assert r_foreign == {"PASS_THROUGH"} and len(tick_calls) == 0, "M05: modal ticked on foreign timer!"
        # Owned timer -> ticks!
        r_owned = ops_mod.NEDO_OT_live_preview_modal.modal(
            dummy_op, ctx, SimpleNamespace(type="TIMER", value="NOTHING", timer="OWNED_TIMER_TOKEN")
        )
        assert r_owned == {"PASS_THROUGH"} and len(tick_calls) == 1, "M05: modal failed to tick on owned timer!"

        # invoke() rollback when wm.modal_handler_add returns False -> _LIVE_MODAL_STATE stays inactive!
        fake_wm = SimpleNamespace(modal_handler_add=lambda _op: False)
        fake_ctx = SimpleNamespace(window_manager=fake_wm, window=object())
        r_inv = ops_mod.NEDO_OT_live_preview_modal.invoke(dummy_op, fake_ctx, SimpleNamespace())
        assert r_inv == {"CANCELLED"} and ops_mod._LIVE_MODAL_STATE["active"] is False, (
            f"M05: invoke() published active modal state despite modal_handler_add=False: {ops_mod._LIVE_MODAL_STATE}"
        )
    finally:
        ops_mod.get_live_preview_session = orig_get_sess
        ops_mod.is_live_preview_active = orig_is_act
    print("[PASS] [AUDIT] M07 (rest-bone fallback) + M14 (O_EXCL collision safety) + M05 (modal timer & rollback) OK")

    # --- Final Audit-B Delta Regressions (B1 linked-dup rename, M06/M11 mod ptr, M16-B loose-edge, M20-A mixed UNC, Minor #5 reset=False) ---
    # (a) M20-A: Mixed-separator UNC (\/host\share, /\host\share) and device paths rejected BEFORE Path.is_file()!
    if sys.platform == "win32":
        orig_is_file = Path.is_file
        is_file_hits: list[str] = []

        def _guard_is_file(self_p: Path, *args, **kwargs):
            is_file_hits.append(str(self_p))
            return orig_is_file(self_p, *args, **kwargs)

        Path.is_file = _guard_is_file  # type: ignore[method-assign]
        try:
            for bad_unc in (
                r"\/evil-host\share\python.exe",
                r"/\evil-host\share\python.exe",
                r"\\.\pipe\python.exe",
                r"\\?\UNC\evil-host\share\python.exe",
            ):
                ok_u, _p_u, _e_u = lp_mod._validate_python_executable(bad_unc)
                assert ok_u is False, f"M20-A: accepted unsafe UNC/device path {bad_unc!r}"
            assert not is_file_hits, f"M20-A: Path.is_file() was reached before UNC rejection: {is_file_hits}"
        finally:
            Path.is_file = orig_is_file  # type: ignore[method-assign]

    # (b) M16-B: Loose-edge rewiring with identical (nv, ne, np, nl) counts changes _mesh_connectivity_hash!
    e_mesh_a = bpy.data.meshes.new("Audit_EdgeHash_A")
    e_mesh_b = bpy.data.meshes.new("Audit_EdgeHash_B")
    try:
        verts_4 = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
        e_mesh_a.from_pydata(verts_4, [(0, 1), (2, 3)], [])
        e_mesh_b.from_pydata(verts_4, [(0, 2), (1, 3)], [])
        assert lp_mod._mesh_topology_fingerprint(e_mesh_a) == lp_mod._mesh_topology_fingerprint(e_mesh_b)
        assert lp_mod._mesh_connectivity_hash(e_mesh_a) != lp_mod._mesh_connectivity_hash(e_mesh_b), (
            "M16-B regression: loose-edge rewiring produced identical connectivity hash!"
        )
    finally:
        bpy.data.meshes.remove(e_mesh_a)
        bpy.data.meshes.remove(e_mesh_b)

    # (c) Minor #5: reset() returning False MUST NOT commit _last_sent_pins_nedo, _min_accepted_seq, or cached delta!
    s_rst_fail = api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
    assert s_rst_fail["ok"] is True
    try:
        scene.frame_set(3)
        ctx.view_layer.update()
        assert session.tick(ctx, wait_frame=True, wait_timeout_s=10.0)["got_new"] is True
        pins_before = session._last_sent_pins_nedo.copy()
        seq_barrier_before = int(session._min_accepted_seq)
        delta_before = session._last_cage_delta_bl.copy()
        modes_before = list(session.pin_attachment_modes)

        orig_client_reset = session.client.reset
        session.client.reset = lambda **_kw: False  # type: ignore[assignment]
        orig_pm0 = str(settings.soft_items[0].pin_attachment_mode)
        alt_pm0 = "TRIANGLE" if orig_pm0 != "TRIANGLE" else "RIGID_KABSCH"
        try:
            settings.soft_items[0].pin_attachment_mode = alt_pm0
            scene.frame_set(12)
            ctx.view_layer.update()
            ok_r = session.reset(ctx, wait_ack=True)
            assert ok_r is False
            assert int(session._min_accepted_seq) == seq_barrier_before, "Minor #5: _min_accepted_seq mutated on reset=False!"
            assert session._last_cage_delta_bl is not None and np.array_equal(session._last_cage_delta_bl, delta_before), (
                "Minor #5: _last_cage_delta_bl cleared on reset=False!"
            )
            assert session._last_sent_pins_nedo is not None and np.array_equal(session._last_sent_pins_nedo, pins_before), (
                "Minor #5: _last_sent_pins_nedo overwritten on reset=False!"
            )
            assert list(session.pin_attachment_modes) == modes_before, "Minor #5: pin_attachment_modes committed on reset=False!"
        finally:
            session.client.reset = orig_client_reset  # type: ignore[assignment]
            settings.soft_items[0].pin_attachment_mode = orig_pm0
            scene.frame_set(1)
            ctx.view_layer.update()
    finally:
        api.stop_live_preview(context=ctx)

    # (d) B1: Linked duplicate (Alt+D) stripped of owner token on stop() AND fail-closed even without stop() if renamed!
    s_ldup = api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
    orig_ldup_name = str(s_ldup["preview_object"])
    orig_ldup = bpy.data.objects[orig_ldup_name]
    linked_dup = orig_ldup.copy()  # Shares orig_ldup.data (Alt+D) and inherits PREVIEW_OWNER_PROP!
    linked_dup["user_linked_sentinel"] = "KEEP_LINKED_DUP"
    scene.collection.objects.link(linked_dup)
    linked_dup_name = linked_dup.name
    try:
        # Case d1: stop() removes orig_ldup, strips owner tag from linked_dup, and preserves linked_dup + shared mesh!
        st_ldup = api.stop_live_preview(context=ctx)
        assert orig_ldup_name not in bpy.data.objects
        assert linked_dup_name in bpy.data.objects
        assert lp_mod.PREVIEW_OWNER_PROP not in bpy.data.objects[linked_dup_name], (
            "B1: stop() failed to strip PREVIEW_OWNER_PROP from surviving linked duplicate!"
        )
        # Rename surviving linked duplicate to exact original preview name -> reconcile MUST NEVER delete it!
        bpy.data.objects[linked_dup_name].name = orig_ldup_name
        lp_mod._reconcile_persisted_preview_datablocks(scene, trigger="undo_post")
        assert orig_ldup_name in bpy.data.objects and bpy.data.objects[orig_ldup_name].get("user_linked_sentinel") == "KEEP_LINKED_DUP", (
            "B1 regression: reconcile deleted renamed linked duplicate!"
        )
        # Clean up linked_dup + its mesh so _pending_cleanup clears cleanly
        ld_me = bpy.data.objects[orig_ldup_name].data
        bpy.data.objects.remove(bpy.data.objects[orig_ldup_name], do_unlink=True)
        if ld_me is not None and ld_me.name in bpy.data.meshes and ld_me.users == 0:
            bpy.data.meshes.remove(ld_me)
        st_ld_clean = api.stop_live_preview(context=ctx)
        assert st_ld_clean["ok"] is True

        # Case d2: Even WITHOUT stop() (simulated crash: original disappears -> Scene ID* ref becomes None,
        # linked duplicate STILL has PREVIEW_OWNER_PROP and is renamed to orig_name) -> reconcile FAILS CLOSED!
        s_crash_dup = api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
        c_orig_name = str(s_crash_dup["preview_object"])
        c_orig = bpy.data.objects[c_orig_name]
        c_dup = c_orig.copy()
        c_dup["crash_dup_sentinel"] = "KEEP_CRASH_DUP"
        scene.collection.objects.link(c_dup)
        # Remove original directly (simulating user deletion before reconcile) -> scene ID* ref becomes None!
        bpy.data.objects.remove(c_orig, do_unlink=True)
        c_dup.name = c_orig_name
        assert scene.get(lp_mod.PREVIEW_SCENE_OBJ_REF_PROP) is None
        assert lp_mod.PREVIEW_OWNER_PROP in c_dup
        # Stop session cleanly first (which won't delete c_dup), then re-tag c_dup to test raw persistent reconcile directly!
        saved_tok = str(c_dup.get(lp_mod.PREVIEW_OWNER_PROP, ""))
        saved_meta = str(c_dup.get(lp_mod.PREVIEW_RESTORE_PROP, ""))
        api.stop_live_preview(context=ctx)
        c_dup[lp_mod.PREVIEW_OWNER_PROP] = saved_tok
        c_dup[lp_mod.PREVIEW_KIND_PROP] = "object"
        c_dup[lp_mod.PREVIEW_ORIG_NAME_PROP] = c_orig_name
        c_dup[lp_mod.PREVIEW_RESTORE_PROP] = saved_meta
        lp_mod._reconcile_persisted_preview_datablocks(scene, trigger="load_post")
        assert c_orig_name in bpy.data.objects and bpy.data.objects[c_orig_name].get("crash_dup_sentinel") == "KEEP_CRASH_DUP", (
            "B1 regression: persistent reconcile deleted singleton renamed duplicate without Scene ID* ref!"
        )
    finally:
        for nm in (linked_dup_name, orig_ldup_name):
            if nm in bpy.data.objects and bpy.data.objects[nm].get("user_linked_sentinel") == "KEEP_LINKED_DUP":
                m_tmp = bpy.data.objects[nm].data
                bpy.data.objects.remove(bpy.data.objects[nm], do_unlink=True)
                if m_tmp is not None and m_tmp.name in bpy.data.meshes and m_tmp.users == 0:
                    bpy.data.meshes.remove(m_tmp)
        for ob_rem in list(bpy.data.objects):
            if ob_rem.get("crash_dup_sentinel") == "KEEP_CRASH_DUP":
                m_tmp = ob_rem.data
                bpy.data.objects.remove(ob_rem, do_unlink=True)
                if m_tmp is not None and m_tmp.name in bpy.data.meshes and m_tmp.users == 0:
                    bpy.data.meshes.remove(m_tmp)
        api.stop_live_preview(context=ctx)

    # (e) M06/M11: Replacement modifier reusing a deleted muted modifier's name MUST NOT inherit stale show_viewport!
    orig_mc = body_obj.modifiers.new(name="NeDO_SoftBody_AuditMod", type="MESH_CACHE")
    orig_mc.show_viewport = True
    try:
        s_mod = api.start_live_preview(worker_python=worker_python, backend=backend, start_modal=False, context=ctx)
        assert s_mod["ok"] is True
        assert orig_mc.show_viewport is False
        # Allocate replacement BEFORE removing orig_mc so C-heap freelist cannot ABA-reuse orig_mc's pointer,
        # then remove orig_mc and rename repl_mc to reuse the exact original name with show_viewport=False!
        orig_mc_ptr = int(orig_mc.as_pointer())
        repl_mc = body_obj.modifiers.new(name="NeDO_SoftBody_AuditMod_Repl", type="MESH_CACHE")
        repl_mc.show_viewport = False
        body_obj.modifiers.remove(orig_mc)
        orig_mc = None
        repl_mc.name = "NeDO_SoftBody_AuditMod"
        assert int(repl_mc.as_pointer()) != orig_mc_ptr
        st_mod = api.stop_live_preview(context=ctx)
        assert st_mod["ok"] is True
        assert repl_mc.show_viewport is False, (
            "M06/M11 regression: replacement modifier inherited stale show_viewport=True by name fallback!"
        )
    finally:
        if "NeDO_SoftBody_AuditMod" in body_obj.modifiers:
            body_obj.modifiers.remove(body_obj.modifiers["NeDO_SoftBody_AuditMod"])
    print("[PASS] [AUDIT] Final Delta: B1 (ID* ref & linked-dup rename), M06/M11 (strict mod ptr), M16-B (loose edges), M20-A (mixed UNC), Minor #5 (reset=False) OK")

    # --- M01 v3 Regressions: Scene A fallback alongside Scene B meta, mismatched ownership/token ref, duplicate-token vis recovery ---
    import json  # noqa: PLC0415

    # (1) Valid Scene A undo fallback alongside unrelated Scene B restoration metadata -> BOTH restore cleanly!
    sc_b = bpy.data.scenes.new("Audit_M01_SceneB")
    sc_b_name = sc_b.name
    m_b_body = bpy.data.meshes.new("Audit_M01_BodyB_Mesh")
    m_b_body_name = m_b_body.name
    o_b_body = bpy.data.objects.new("Audit_M01_BodyB", m_b_body)
    o_b_body_name = o_b_body.name
    sc_b.collection.objects.link(o_b_body)
    m_b_prev = bpy.data.meshes.new("_NeDO_LivePreviewMesh_AuditB")
    m_b_prev_name = m_b_prev.name
    o_b_prev = bpy.data.objects.new("_NeDO_LivePreview_AuditB", m_b_prev)
    o_b_prev_name = o_b_prev.name
    sc_b.collection.objects.link(o_b_prev)
    tok_a = "m01_tok_scene_a_1111"
    tok_b = "m01_tok_scene_b_2222"
    try:
        o_b_body.hide_set(True, view_layer=sc_b.view_layers[0])
        o_b_prev[lp_mod.PREVIEW_OWNER_PROP] = tok_b
        o_b_prev[lp_mod.PREVIEW_KIND_PROP] = "object"
        o_b_prev[lp_mod.PREVIEW_ORIG_NAME_PROP] = o_b_prev.name
        m_b_prev[lp_mod.PREVIEW_OWNER_PROP] = tok_b
        m_b_prev[lp_mod.PREVIEW_KIND_PROP] = "mesh"
        m_b_prev[lp_mod.PREVIEW_ORIG_NAME_PROP] = m_b_prev.name
        o_b_prev[lp_mod.PREVIEW_RESTORE_PROP] = json.dumps(
            {
                "owner_token": tok_b,
                "scene_name": sc_b.name,
                "body_name": o_b_body.name,
                "preview_obj_name": o_b_prev.name,
                "preview_mesh_name": m_b_prev.name,
                "body_hide_viewport": False,
                "body_hide_render": False,
                "body_layer_hides": [[sc_b.view_layers[0].name, False]],
                "soft_cache_mods": [],
            }
        )
        sc_b[lp_mod.PREVIEW_SCENE_OBJ_REF_PROP] = o_b_prev
        sc_b[lp_mod.PREVIEW_SCENE_TOKEN_PROP] = tok_b

        # Scene A has hidden body_obj, active flag + fallback_meta, and NO preview object
        body_obj.hide_set(True, view_layer=scene.view_layers[0])
        settings.live_preview_active = True
        session._last_undo_restore_meta = {
            "owner_token": tok_a,
            "scene_name": scene.name,
            "body_name": body_obj.name,
            "body_hide_viewport": False,
            "body_hide_render": False,
            "body_layer_hides": [[scene.view_layers[0].name, False]],
            "soft_cache_mods": [],
        }
        lp_mod._reconcile_persisted_preview_datablocks(scene, trigger="undo_post")
        assert o_b_body.hide_get(view_layer=sc_b.view_layers[0]) is False, "M01: Scene B metadata was not applied!"
        assert body_obj.hide_get(view_layer=scene.view_layers[0]) is False, (
            "M01 regression: Scene B restoration metadata suppressed valid Scene A undo fallback!"
        )
        assert session._last_undo_restore_meta is None

        # (2) Scene reference with mismatched object ownership OR mismatched restore token -> payload NEVER applied, obj preserved!
        m_bad = bpy.data.meshes.new("Audit_M01_Mismatch_Mesh")
        o_bad = bpy.data.objects.new("Audit_M01_Mismatch_Obj", m_bad)
        sc_b.collection.objects.link(o_bad)
        o_b_body.hide_set(True, view_layer=sc_b.view_layers[0])
        try:
            # Case 2a: Mismatched object ownership tag
            o_bad[lp_mod.PREVIEW_OWNER_PROP] = "wrong_owner_tok"
            o_bad[lp_mod.PREVIEW_KIND_PROP] = "object"
            o_bad[lp_mod.PREVIEW_RESTORE_PROP] = json.dumps(
                {
                    "owner_token": "expected_tok_2a",
                    "scene_name": sc_b.name,
                    "body_name": o_b_body.name,
                    "body_layer_hides": [[sc_b.view_layers[0].name, False]],
                }
            )
            sc_b[lp_mod.PREVIEW_SCENE_OBJ_REF_PROP] = o_bad
            sc_b[lp_mod.PREVIEW_SCENE_TOKEN_PROP] = "expected_tok_2a"
            lp_mod._reconcile_persisted_preview_datablocks(sc_b, trigger="undo_post")
            assert o_bad.name in bpy.data.objects, "M01: Deleted object with mismatched ownership tag!"
            assert o_b_body.hide_get(view_layer=sc_b.view_layers[0]) is True, (
                "M01 regression: Applied restore payload from object with mismatched ownership tag!"
            )

            # Case 2b: Matching object ownership tag, but mismatched restore metadata owner_token
            o_bad[lp_mod.PREVIEW_OWNER_PROP] = "expected_tok_2b"
            o_bad[lp_mod.PREVIEW_RESTORE_PROP] = json.dumps(
                {
                    "owner_token": "spoofed_meta_tok",
                    "scene_name": sc_b.name,
                    "body_name": o_b_body.name,
                    "body_layer_hides": [[sc_b.view_layers[0].name, False]],
                }
            )
            sc_b[lp_mod.PREVIEW_SCENE_TOKEN_PROP] = "expected_tok_2b"
            lp_mod._reconcile_persisted_preview_datablocks(sc_b, trigger="undo_post")
            assert o_bad.name in bpy.data.objects, "M01: Deleted object with mismatched restore metadata token!"
            assert o_b_body.hide_get(view_layer=sc_b.view_layers[0]) is True, (
                "M01 regression: Applied restore payload with mismatched owner_token!"
            )
        finally:
            if lp_mod.PREVIEW_SCENE_OBJ_REF_PROP in sc_b:
                del sc_b[lp_mod.PREVIEW_SCENE_OBJ_REF_PROP]
            if lp_mod.PREVIEW_SCENE_TOKEN_PROP in sc_b:
                del sc_b[lp_mod.PREVIEW_SCENE_TOKEN_PROP]
            if o_bad.name in bpy.data.objects:
                bpy.data.objects.remove(o_bad, do_unlink=True)
            if m_bad.name in bpy.data.meshes:
                bpy.data.meshes.remove(m_bad)

        # (3) Matching duplicate-token group restores body visibility cleanly WITHOUT deleting either object!
        tok_dup_vis = "m01_tok_dup_vis_3333"
        m_dv1 = bpy.data.meshes.new("_NeDO_LivePreviewMesh_DupVis1")
        o_dv1 = bpy.data.objects.new("_NeDO_LivePreview_DupVis", m_dv1)
        sc_b.collection.objects.link(o_dv1)
        o_dv1[lp_mod.PREVIEW_OWNER_PROP] = tok_dup_vis
        o_dv1[lp_mod.PREVIEW_KIND_PROP] = "object"
        o_dv1[lp_mod.PREVIEW_ORIG_NAME_PROP] = o_dv1.name
        o_dv1[lp_mod.PREVIEW_RESTORE_PROP] = json.dumps(
            {
                "owner_token": tok_dup_vis,
                "scene_name": sc_b.name,
                "body_name": o_b_body.name,
                "preview_obj_name": o_dv1.name,
                "preview_mesh_name": m_dv1.name,
                "body_hide_viewport": False,
                "body_hide_render": False,
                "body_layer_hides": [[sc_b.view_layers[0].name, False]],
                "soft_cache_mods": [],
            }
        )
        o_dv2 = o_dv1.copy()
        sc_b.collection.objects.link(o_dv2)
        sc_b[lp_mod.PREVIEW_SCENE_OBJ_REF_PROP] = o_dv1
        sc_b[lp_mod.PREVIEW_SCENE_TOKEN_PROP] = tok_dup_vis
        o_b_body.hide_set(True, view_layer=sc_b.view_layers[0])
        try:
            lp_mod._reconcile_persisted_preview_datablocks(sc_b, trigger="redo_post")
            assert o_dv1.name in bpy.data.objects and o_dv2.name in bpy.data.objects, (
                "M01/B1: Duplicate-token group deleted an object!"
            )
            assert o_b_body.hide_get(view_layer=sc_b.view_layers[0]) is False, (
                "M01 regression: Duplicate-token group failed to restore body visibility!"
            )
        finally:
            if lp_mod.PREVIEW_SCENE_OBJ_REF_PROP in sc_b:
                del sc_b[lp_mod.PREVIEW_SCENE_OBJ_REF_PROP]
            if lp_mod.PREVIEW_SCENE_TOKEN_PROP in sc_b:
                del sc_b[lp_mod.PREVIEW_SCENE_TOKEN_PROP]
            for od in (o_dv1, o_dv2):
                if od.name in bpy.data.objects:
                    bpy.data.objects.remove(od, do_unlink=True)
            if m_dv1.name in bpy.data.meshes:
                bpy.data.meshes.remove(m_dv1)
    finally:
        body_obj.hide_set(False, view_layer=scene.view_layers[0])
        settings.live_preview_active = False
        session._last_undo_restore_meta = None
        if o_b_prev_name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[o_b_prev_name], do_unlink=True)
        if m_b_prev_name in bpy.data.meshes:
            bpy.data.meshes.remove(bpy.data.meshes[m_b_prev_name])
        if o_b_body_name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[o_b_body_name], do_unlink=True)
        if m_b_body_name in bpy.data.meshes:
            bpy.data.meshes.remove(bpy.data.meshes[m_b_body_name])
        if sc_b_name in bpy.data.scenes:
            bpy.data.scenes.remove(bpy.data.scenes[sc_b_name])
    print("[PASS] [AUDIT] M01 v3: Scene A fallback w/ Scene B meta, mismatched ownership/token rejected, duplicate-token visibility recovered OK")


def _run_skipped_cages_warning_regression(*, body_obj: bpy.types.Object, backend: str = "mock") -> None:
    """Verify non-primary soft cages are reported in API, operator WARNING, and UI warning banner."""
    ctx = bpy.context
    scene = ctx.scene
    settings = scene.nedo_settings
    api = importlib.import_module("blender_nedo.api")
    lp_mod = importlib.import_module("blender_nedo.live_preview")
    ops_mod = importlib.import_module("blender_nedo.operators")
    ui_mod = importlib.import_module("blender_nedo.ui")

    # Create a secondary body mesh and 4 extra soft cages targeting it
    sec_mesh = bpy.data.meshes.new("NeDO_Test_SecondaryBody_Mesh")
    sec_mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    sec_mesh.update()
    sec_body = bpy.data.objects.new("NeDO_Test_SecondaryBody", sec_mesh)
    scene.collection.objects.link(sec_body)

    extra_cages: list[bpy.types.Object] = []
    extra_meshes: list[bpy.types.Mesh] = []
    orig_body_obj = settings.body_object
    orig_soft_count = len(settings.soft_items)
    try:
        for idx in range(4):
            cm = bpy.data.meshes.new(f"NeDO_Test_SecCage_{idx}_Mesh")
            cm.from_pydata([(0, 0, 0), (0.2, 0, 0), (0.2, 0.2, 0), (0, 0.2, 0.2)], [], [(0, 1, 2), (0, 1, 3), (1, 2, 3), (2, 0, 3)])
            cm.update()
            co = bpy.data.objects.new(f"NeDO_Test_SecCage_{idx}", cm)
            scene.collection.objects.link(co)
            extra_meshes.append(cm)
            extra_cages.append(co)

        # Case 1: settings.body_object is configured and 1 non-primary cage exists
        settings.body_object = body_obj
        extra_slot = settings.soft_items.add()
        extra_slot.cage_obj = extra_cages[0]
        extra_slot.target_body_obj = sec_body

        start_res = api.start_live_preview(backend=backend, start_modal=False, context=ctx)
        assert start_res["ok"] is True
        assert len(start_res["skipped_cages"]) == 1
        assert start_res["skipped_cages"][0]["cage_name"] == extra_cages[0].name
        assert start_res["skipped_cages"][0]["target_body_name"] == sec_body.name
        assert start_res["skipped_cages"][0]["slot_index"] == orig_soft_count
        assert len(start_res["warnings"]) == 1
        assert extra_cages[0].name in start_res["warnings"][0]
        assert sec_body.name in start_res["warnings"][0]
        assert settings.live_preview_warning == start_res["warnings"][0]

        status_res = api.get_live_preview_status(context=ctx)
        assert status_res["skipped_cages"] == start_res["skipped_cages"]
        assert status_res["warnings"] == start_res["warnings"]

        # Verify UI active panel renders live_preview_warning
        ops_l, props_l, labels_l = [], [], []
        ui_mod._draw_live_preview_controls(_FakeUILayout(ops_l, props_l, labels_l), ctx, settings)
        assert any(extra_cages[0].name in lbl for lbl in labels_l), f"UI missing warning banner: {labels_l}"

        # Stop clears warning and session lists
        api.stop_live_preview(reason="test_skipped_clear", context=ctx)
        assert settings.live_preview_warning == ""
        stopped_status = api.get_live_preview_status(context=ctx)
        assert stopped_status["skipped_cages"] == []
        assert stopped_status["warnings"] == []

        # Case 2: settings.body_object is None with multiple distinct target_body_obj cages (>3 skipped)
        settings.body_object = None
        for idx in range(1, 4):
            sl = settings.soft_items.add()
            sl.cage_obj = extra_cages[idx]
            sl.target_body_obj = sec_body

        # Exercise NEDO_OT_start_live_preview.execute directly to capture self.report level
        reports: list[tuple[set[str], str]] = []
        op_inst = object.__new__(ops_mod.NEDO_OT_start_live_preview)
        op_inst.bl_idname = "nedo.start_live_preview"
        op_inst.worker_python = ""
        op_inst.backend = backend
        op_inst.start_modal = False
        op_inst.report = lambda level, msg: reports.append((set(level), str(msg)))
        ret = ops_mod.NEDO_OT_start_live_preview.execute(op_inst, ctx)
        assert ret == {"FINISHED"}
        assert len(reports) == 1 and reports[0][0] == {"WARNING"}, f"Expected WARNING report, got {reports}"
        assert "4" in reports[0][1] and "+1 more" in reports[0][1]
        assert "+1 more" in settings.live_preview_warning
        st2 = api.get_live_preview_status(context=ctx)
        assert len(st2["skipped_cages"]) == 4
        api.stop_live_preview(reason="test_skipped_multi", context=ctx)
        assert settings.live_preview_warning == ""

        # Case 3: Restart with single-body setup clears any prior warning and reports INFO
        while len(settings.soft_items) > orig_soft_count:
            settings.soft_items.remove(len(settings.soft_items) - 1)
        settings.body_object = body_obj
        settings.live_preview_warning = "stale warning"
        reports.clear()
        ret = ops_mod.NEDO_OT_start_live_preview.execute(op_inst, ctx)
        assert ret == {"FINISHED"}
        assert len(reports) == 1 and reports[0][0] == {"INFO"}, f"Expected INFO report, got {reports}"
        assert settings.live_preview_warning == ""
        api.stop_live_preview(reason="test_clean_restart", context=ctx)

        # Case 4: Configured body_object with 0 matching cages still raises ValueError
        settings.body_object = sec_body
        raised = False
        try:
            lp_mod._collect_valid_soft_items(settings)
        except ValueError as exc:
            raised = sec_body.name in str(exc)
        assert raised, "Expected ValueError when configured body_object has no matching soft cages"
    finally:
        if lp_mod.is_live_preview_active():
            api.stop_live_preview(reason="test_skipped_cleanup", context=ctx)
        while len(settings.soft_items) > orig_soft_count:
            settings.soft_items.remove(len(settings.soft_items) - 1)
        settings.body_object = orig_body_obj
        settings.live_preview_warning = ""
        for co in extra_cages:
            if co.name in bpy.data.objects:
                bpy.data.objects.remove(co, do_unlink=True)
        for cm in extra_meshes:
            if cm.name in bpy.data.meshes:
                bpy.data.meshes.remove(cm)
        if sec_body.name in bpy.data.objects:
            bpy.data.objects.remove(sec_body, do_unlink=True)
        if sec_mesh.name in bpy.data.meshes:
            bpy.data.meshes.remove(sec_mesh)
    print("[PASS] 0c. Live Preview skipped non-primary cages reported via API, WARNING, UI banner, and cleared on stop/restart")


def main() -> None:
    _ensure_addon()
    body_obj, rig_obj = _build_showcase_with_two_cages()
    ctx = bpy.context
    settings = ctx.scene.nedo_settings

    # Verify bilingual ZH/EN UI draw in Express & Pro modes (IDLE & RUNNING) + AddonPreferences
    _verify_bilingual_ui_draw(ctx, settings)
    print("[PASS] 0. Bilingual ZH/EN UI draw verified for Express, Pro, and AddonPreferences (IDLE & RUNNING)")

    # Verify skipped non-primary soft cage warnings (API, operator WARNING, UI banner, clear on stop/restart)
    _run_skipped_cages_warning_regression(body_obj=body_obj, backend="mock")

    # Verify fast-fail (<1s, BEFORE tetrahedralization) when GPU worker Python lacks `wgpu`
    lp_mod = importlib.import_module("blender_nedo.live_preview")
    orig_probe = lp_mod._probe_python_imports
    orig_cands = lp_mod._candidate_worker_pythons
    orig_prep = lp_mod._prepare_scene_live_model
    prep_called = {"n": 0}

    def _fake_cands(_ctx=None, *, explicit_python=None, backend="auto"):
        return [sys.executable]

    def _fake_probe(_py_exe, *, require_wgpu, env, timeout_s=6.0):
        if require_wgpu:
            return False, "ModuleNotFoundError: No module named 'wgpu'"
        return True, ""

    def _guard_prep(*_args, **_kwargs):
        prep_called["n"] += 1
        raise AssertionError("Must fail fast BEFORE _prepare_scene_live_model when `wgpu` is missing!")

    lp_mod._candidate_worker_pythons = _fake_cands
    lp_mod._probe_python_imports = _fake_probe
    lp_mod._prepare_scene_live_model = _guard_prep
    try:
        chk = lp_mod.check_live_preview_environment(ctx, backend="auto")
        assert chk["ok"] is False and "wgpu" in chk["message"].lower(), f"Bad env check msg: {chk}"
        try:
            ret = bpy.ops.nedo.start_live_preview(backend="auto", start_modal=False)
            assert ret == {"CANCELLED"}, f"Expected CANCELLED when wgpu is missing, got {ret}"
        except RuntimeError as exc:
            assert "wgpu" in str(exc).lower(), f"Expected wgpu error message, got: {exc}"
        assert prep_called["n"] == 0, "Live Preview ran tetrahedralization before checking wgpu!"
        assert lp_mod.is_live_preview_active() is False
        assert settings.live_preview_env_ready is False
        assert "wgpu" in settings.live_preview_env_status.lower()
        # Verify UI renders GPU Setup shortcut next to the missing-wgpu error
        ops_l, props_l, labels_l = [], [], []
        ui_mod = importlib.import_module("blender_nedo.ui")
        ui_mod._draw_live_preview_controls(_FakeUILayout(ops_l, props_l, labels_l), ctx, settings)
        assert "preferences.addon_show" in ops_l, f"Missing GPU Setup shortcut on live preview error: {ops_l}"
    finally:
        lp_mod._candidate_worker_pythons = orig_cands
        lp_mod._probe_python_imports = orig_probe
        lp_mod._prepare_scene_live_model = orig_prep
        settings.live_preview_env_status = ""
    print("[PASS] 0b. Live Preview fails fast BEFORE tetrahedralization when `wgpu` is missing + renders GPU Setup button")

    # Run targeted v0.7.0 audit regression suite (B1, B2, M01, M03, M04, M05, M06, M14, M16, M20, Minors)
    _run_audit_regression_suite(
        body_obj=body_obj,
        rig_obj=rig_obj,
        worker_python=None,
        backend="mock",
    )

    # Re-fetch IDs cleanly after memfile undo/redo inside audit regression suite
    body_obj = bpy.data.objects["Showcase_Body"]
    rig_obj = bpy.data.objects["Showcase_Rig"]

    # Run full lifecycle suite with --backend mock
    mock_summary = _run_backend_lifecycle_suite(
        label="MOCK",
        body_obj=body_obj,
        rig_obj=rig_obj,
        worker_python=None,
        backend="mock",
        expect_gpu=False,
    )
    print(f"[SUMMARY] MOCK: {mock_summary}")

    # Run full lifecycle suite on REAL GPU when NEDO_LIVE_TEST_PYTHON is provided!
    gpu_py = os.environ.get("NEDO_LIVE_TEST_PYTHON", "").strip()
    if gpu_py and Path(gpu_py).is_file():
        # Re-fetch pointers after memfile undo in the MOCK suite
        body_obj = bpy.data.objects["Showcase_Body"]
        rig_obj = bpy.data.objects["Showcase_Rig"]
        gpu_summary = _run_backend_lifecycle_suite(
            label="REAL_GPU",
            body_obj=body_obj,
            rig_obj=rig_obj,
            worker_python=gpu_py,
            backend="auto",
            expect_gpu=True,
        )
        print(f"[SUMMARY] REAL_GPU: {gpu_summary}")
    else:
        print("[SKIP] REAL_GPU suite skipped (set NEDO_LIVE_TEST_PYTHON to run real WebGPU hardware test)")

    # Verify operator registration & unregister teardown safety
    lp_mod = importlib.import_module("blender_nedo.live_preview")
    assert lp_mod.is_live_preview_active() is False
    print("[ALL PASS] M2 Blender 5.4 Live Viewport Preview lifecycle & zero-pollution suite passed!")


if __name__ == "__main__":
    main()
