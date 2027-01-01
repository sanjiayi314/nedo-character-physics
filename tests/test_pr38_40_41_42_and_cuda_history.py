# SPDX-License-Identifier: Apache-2.0
"""PR maintenance regressions: real contracts with isolated Blender/worker boundaries."""
import importlib
import json
from pathlib import Path
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

from test_llm_api_parity import addon
from test_gpudock_bridge import _create_minimal_inbox_job, _make_fake_gpudock
from worker import local_runner, folder_watcher, gpudock_bridge
from nedo_hybrid import runner


def mod(addon, name):
    return importlib.import_module(f"{addon.__name__}.{name}")


def test_strict_clearance_checks_only_requested_source(addon, monkeypatch):
    cp, dp = mod(addon, "cloth_proxy"), mod(addon, "deep_preflight")
    source, low, target = [np.full((3, 3), n, dtype=float) for n in (1, 2, 3)]
    tri = np.array([[0, 1, 2]])
    obstacles = [(name, target, tri) for name in ("body", "rigid", "cage")]
    contacts = {"soft_cage_targets": {"cage"}}
    calls = []

    def gate(points, faces, vertices, triangles, *, minimum_m, require_closed):
        calls.append((points[0, 0], minimum_m, require_closed))
        return {"passed": points[0, 0] == 2}

    monkeypatch.setattr(dp, "exact_mesh_clearance_gate", gate)
    args = source, tri, low, tri, obstacles, contacts, 1., 2.5
    with pytest.raises(ValueError, match="source_base"):
        cp._strict_rest_clearance(*args)
    assert calls == [(1., .0025, False)]
    calls.clear()
    receipt = cp._strict_rest_clearance(*args, check_source_base=False)
    assert calls == [(2., .0025, False), (2., .0025, False), (2., .0025, True)]
    assert "source base left unmodified" in receipt["scope"]
    assert receipt["soft_cage_count"] == 1
    for target_receipt in receipt["targets"].values():
        assert "source_base" not in target_receipt and target_receipt["sim_proxy"]["passed"]
    monkeypatch.setattr(dp, "exact_mesh_clearance_gate", lambda *a, **kw: {"passed": False})
    with pytest.raises(ValueError, match="sim_proxy"):
        cp._strict_rest_clearance(*args, check_source_base=False)


@pytest.mark.parametrize("saved", [True, False])
@pytest.mark.parametrize("profile", ["LOCAL_AMD_OPENCL", "LOCAL_CPU"])
def test_runtime_preferences_paths(addon, monkeypatch, tmp_path, saved, profile):
    panel, bootstrap = mod(addon, "runtime_panel"), mod(addon, "runtime_bootstrap")
    panel.bpy.data.is_saved = saved
    calls = []
    def resolve(path):
        assert threading.current_thread() is threading.main_thread()
        calls.append(path)
        return str(tmp_path / path[2:])
    panel.bpy.path.abspath.side_effect = resolve
    panel.bpy.app.online_access = True
    prefs = NS(managed_runtime_profile=profile, managed_runtime_root="//env",
               managed_runtime_lut_path="//lut.bin", managed_runtime_overwrite=False)
    monkeypatch.setattr(panel, "_preferences", lambda *_: prefs)
    installed = []
    monkeypatch.setattr(bootstrap, "install_managed_runtime",
                        lambda p, **kw: installed.append((p, kw)) or {"state": "queued", "ok": True})
    monkeypatch.setattr(panel, "_start_polling", lambda: None)
    op = panel.NEDO_OT_install_managed_runtime()
    reported = []
    op.report = lambda kinds, message: reported.append((kinds, message))
    ctx = NS()
    localized = []
    monkeypatch.setattr(panel, "tr", lambda c, key: localized.append(key) or key)
    outcome = op.execute(ctx)
    if not saved:
        assert outcome == {"CANCELLED"} and not calls and not installed
        assert "managed_unsaved_root_path" in localized
        prefs.managed_runtime_root = str(tmp_path / "env")
        outcome = op.execute(ctx)
        if profile == "LOCAL_AMD_OPENCL":
            assert outcome == {"CANCELLED"} and not installed
            assert "managed_unsaved_lut_path" in localized
            return
    assert outcome == {"FINISHED"}
    assert len(installed) == 1 and installed[0][0] == profile
    assert Path(installed[0][1]["install_root"]) == tmp_path / "env"
    if profile == "LOCAL_AMD_OPENCL":
        assert Path(installed[0][1]["lut_path"]) == tmp_path / "lut.bin"
        assert calls == ["//env", "//lut.bin"]
    else:
        assert installed[0][1]["lut_path"] is None
        assert calls == (["//env"] if saved else [])


def test_runtime_resolution_rejects_worker_thread(addon, monkeypatch):
    panel = mod(addon, "runtime_panel")
    panel.bpy.data.is_saved = True
    panel.bpy.path.abspath.side_effect = AssertionError("worker touched bpy")
    errors = []
    def resolve():
        try:
            panel._resolve_preference_path("//env", unsaved_key="managed_unsaved_root_path")
        except Exception as exc:
            errors.append(exc)
    worker = threading.Thread(target=resolve)
    worker.start()
    worker.join(timeout=2)
    assert not worker.is_alive() and len(errors) == 1
    assert isinstance(errors[0], RuntimeError) and "main thread" in str(errors[0])

@pytest.mark.parametrize("k,fail", [(0, False), (2, False), (2, True)])
def test_deep_preflight_sample_schedule_restoration(addon, monkeypatch, k, fail):
    dp, ex, pr, pc = [mod(addon, n) for n in ("deep_preflight", "exporter", "preroll", "proxy_collider")]
    scene = NS(frame_current=77, frame_subframe=.25)
    def frame_set(frame, subframe=0.):
        scene.frame_current, scene.frame_subframe = frame, subframe
    scene.frame_set = frame_set
    phase = [None]
    class Ramp:
        def __init__(self, context):
            pass
        def open(self, objects):
            phase[0] = 0
            if fail:
                raise ValueError("bind failure")
        def set_sample(self, t, k):
            phase[0] = t
        def close(self):
            phase[0] = None
    monkeypatch.setattr(pr, "PoseRamp", Ramp)
    restored, positions = [], []
    monkeypatch.setattr(pc, "disable_export_modifiers", lambda objs: "saved")
    monkeypatch.setattr(pc, "restore_modifiers", restored.append)
    proxy = NS(name="proxy")
    cage = NS(name="cage")
    soft = NS(cage_obj=cage, target_body_obj=None, young_modulus=1000., density=1000.,
              pin_vgroup="pin", pin_attachment_mode="auto")
    cloths = [NS(obj=NS(name=f"cloth{i}", data=NS(vertices=range(6)), vertex_groups=[]),
                 pin_vgroup="", pin_release_frame=release, seam_open_frame=0,
                 seam_group_a="a", seam_group_b="b") for i, release in enumerate((None, 0, -1, 10, 11))]
    controls = mod(addon, "cloth_controls")
    monkeypatch.setattr(controls, "_weights",
                        lambda obj, group: np.eye(6)[0 if group == "a" else 3])
    monkeypatch.setattr(ex, "_extract_vgroup_weights", lambda *a: np.ones(3))
    monkeypatch.setattr(ex, "export_cross_stitches", lambda *a: [
        dict(cloth_a=0, cloth_b=1, pairs=[[0, 0]], break_frame=0)])
    monkeypatch.setattr(dp, "nearest_triangles", lambda *a: (None, np.array([0])))
    monkeypatch.setattr(dp, "audit_pinned_base_stretch", lambda *a, **kw: dict(errors=[], warnings=[]))
    monkeypatch.setattr(dp, "fast_cage_tet_quality", lambda *a: {"passed": True})
    monkeypatch.setattr(dp, "gravity_sag_warning", lambda *a: (0., None))
    captured = {}
    def pins(frames, masks, releases, proxy_frames, cages, *, frame_indices):
        captured.update(releases=releases, indices=frame_indices.tolist())
        return {"errors": []}
    def rest(*args, sewn_pairs, **kw):
        captured["sewn"] = [(a, b) for a, b, _ in sewn_pairs]
        return {"errors": []}
    monkeypatch.setattr(dp, "audit_cloth_pin_cage_clearance", pins)
    monkeypatch.setattr(dp, "audit_rest_intersections", rest)
    def evaluate(obj, dg, **kwargs):
        if obj is proxy:
            positions.append((scene.frame_current, phase[0]))
        if obj is proxy or obj is cage:
            return np.eye(3), None, np.array([[0, 1, 2]])
        return np.vstack([np.eye(3), np.eye(3)]), None, np.array([[0, 1, 2], [3, 4, 5]])
    monkeypatch.setattr(ex, "_eval_object_world_nedo", evaluate)
    settings = NS(frame_start=10, frame_end=12, preroll_frames=k, proxy_collider=proxy,
                  body_object=None, soft_items=[soft], cloth_items=cloths, cross_stitch_items=[1])
    ctx = NS(scene=scene, evaluated_depsgraph_get=lambda: None)
    errors, warnings, metrics = dp.run_deep_preflight_scene(ctx, settings, max_samples=6)
    assert restored == ["saved"] and phase[0] is None
    assert (scene.frame_current, scene.frame_subframe) == (77, .25)
    assert {"gravity_sag", "proxy_divergence", "pinned_base_stretch",
            "cloth_pin_cage_clearance", "rest_intersections"} <= metrics.keys()
    if fail:
        assert errors == ["bind failure"] and not positions
        assert all(m["skipped"] for m in metrics.values())
    else:
        assert not errors and not warnings
        assert positions == ([(10, 0), (10, 1)] if k else []) + [(10, None), (11, None), (12, None)]
        assert captured["releases"] == [None, k, None, k, k+1]
        assert captured["indices"] == list(range(3+k))
        assert captured["sewn"] == ([(0, 1)] + [(i, i) for i in range(5)] if k else [])


@pytest.mark.parametrize("k", [0, 3])
@pytest.mark.parametrize("frame_start", [0, 10])
def test_events_preserve_distinct_zero_semantics(addon, monkeypatch, k, frame_start):
    dp, ex, pr = [mod(addon, n) for n in ("deep_preflight", "exporter", "preroll")]
    releases = [ex.pin_release_frame_to_job(v, frame_start) for v in (None, 0, -1, frame_start, frame_start + 1)]
    assert releases == [None, 0, None, 0, 1]

    solver_fields = ex.export_v060_solver_fields(
        NS(use_post_release_friction=True, post_release_friction=0.15, post_release_frame=0),
        frame_start,
    )
    assert solver_fields["post_release_frame"] == 0

    cloth_a = NS(obj=NS(name="ClothA", vertex_groups=["edge"]))
    cloth_b = NS(obj=NS(name="ClothB", vertex_groups=["edge"]))
    monkeypatch.setattr(ex, "_extract_vgroup_weights", lambda *a: np.array([1.0, 0.0], dtype=np.float32))
    rest = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    stitch_settings = NS(
        cross_stitch_items=[
            NS(cloth_a_index=0, cloth_b_index=1, vgroup_a="edge", vgroup_b="edge", break_frame=0, stiffness=2000.0)
        ]
    )
    exported_stitches = ex.export_cross_stitches(
        stitch_settings, [cloth_a, cloth_b], {"cloth_0_rest": rest, "cloth_1_rest": rest}, frame_start
    )
    assert len(exported_stitches) == 1 and exported_stitches[0]["break_frame"] == 0

    config = dict(
        frame_start=frame_start,
        frame_end=frame_start + 2,
        solver=dict(solver_fields),
        cloths=[dict(pin_release_frame=r, seam_open_frame=0) for r in releases],
        cross_stitches=[dict(exported_stitches[0])],
    )
    pr.mark_timeline(config, k)
    assert [c["pin_release_frame"] for c in config["cloths"]] == [None, k, None, k, k + 1]
    assert all(c["seam_open_frame"] == k for c in config["cloths"])
    assert config["cross_stitches"][0]["break_frame"] == k
    assert config["solver"]["post_release_frame"] == k

    sewn = dp._cross_stitch_pairs_scene(stitch_settings, [cloth_a, cloth_b], [rest, rest], frame_start, k)
    assert bool(sewn) == bool(k)
    assert dp._frame_closed(config["cloths"][0]["seam_open_frame"], seam=True) == bool(k)
    assert dp._frame_closed(config["cross_stitches"][0]["break_frame"], seam=False) == bool(k)


def test_api_event_frames_preserve_zero_and_validate(addon, monkeypatch):
    from test_llm_api_parity import _SlotList, _make_cloth_slot, _make_ctx, _make_settings

    api = addon.api
    assert api._normalize_pin_release_frame(None) == -1
    assert api._normalize_pin_release_frame(-1) == -1
    assert api._normalize_pin_release_frame(0) == 0
    assert api._normalize_pin_release_frame(5) == 5
    for bad in (True, False, np.bool_(False)):
        with pytest.raises(ValueError, match="pin_release_frame"):
            api._normalize_pin_release_frame(bad)

    cloth_a = NS(name="ClothA", type="MESH", vertex_groups={"Pin": NS(index=0), "edge": NS(index=1)})
    cloth_b = NS(name="ClothB", type="MESH", vertex_groups={"Pin": NS(index=0), "edge": NS(index=1)})
    monkeypatch.setattr(api.bpy.data.objects, "get", lambda name: {"ClothA": cloth_a, "ClothB": cloth_b}.get(name))
    monkeypatch.setattr(api, "_guard_cloth_control_change", lambda *a, **kw: None)
    monkeypatch.setattr(api, "ensure_live_preview_stopped", lambda *a, **kw: {"ok": True, "was_active": False})
    monkeypatch.setattr(api, "_extract_vgroup_weights", lambda *a: np.array([1.0, 0.0], dtype=np.float32))

    class _ClothSlotList(_SlotList):
        def add(self):
            slot = _make_cloth_slot("")
            self.append(slot)
            return slot

    class _StitchSlotList(_SlotList):
        def add(self):
            item = NS(cloth_a_index=0, cloth_b_index=1, vgroup_a="", vgroup_b="", break_frame=-1, stiffness=2000.0)
            self.append(item)
            return item

    st = _make_settings(
        cloth_items=_ClothSlotList(),
        cloth_active_index=0,
        cross_stitch_items=_StitchSlotList(),
        cross_stitch_active_index=0,
    )
    ctx = _make_ctx(st)

    # New registration with pin_release_frame=0 preserves 0
    rep = api.add_cloth("ClothA", pin_release_frame=0, context=ctx)
    assert rep["ok"] is True and rep["pin_release_frame"] == 0
    assert st.cloth_items[0].pin_release_frame == 0

    # Re-registering with default -1 keeps existing value; explicit 0 overwrites existing positive value
    api.configure_cloth("ClothA", pin_release_frame=12, context=ctx)
    assert st.cloth_items[0].pin_release_frame == 12
    rep_keep = api.add_cloth("ClothA", context=ctx)
    assert rep_keep["already_registered"] is True and rep_keep["pin_release_frame"] == 12
    rep_zero = api.add_cloth("ClothA", pin_release_frame=0, context=ctx)
    assert rep_zero["already_registered"] is True and rep_zero["pin_release_frame"] == 0
    assert st.cloth_items[0].pin_release_frame == 0

    # configure_cloth preserves 0 and allows resetting to -1
    rep_cfg_neg = api.configure_cloth("ClothA", pin_release_frame=-1, context=ctx)
    assert rep_cfg_neg["pin_release_frame"] == -1
    rep_cfg_zero = api.configure_cloth("ClothA", pin_release_frame=0, context=ctx)
    assert rep_cfg_zero["pin_release_frame"] == 0
    assert st.cloth_items[0].pin_release_frame == 0

    # add_cross_stitch preserves break_frame=0 and validates integer/bool/range
    api.add_cloth("ClothB", context=ctx)
    rep_st = api.add_cross_stitch("ClothA", "ClothB", "edge", "edge", break_frame=0, context=ctx)
    assert rep_st["ok"] is True and rep_st["break_frame"] == 0
    assert st.cross_stitch_items[0].break_frame == 0
    rep_st_neg = api.add_cross_stitch("ClothA", "ClothB", "edge", "edge", break_frame=-1, context=ctx)
    assert rep_st_neg["ok"] is True and rep_st_neg["break_frame"] == -1
    for bad in (True, False, -2, 1.5):
        with pytest.raises(ValueError, match="break_frame"):
            api.add_cross_stitch("ClothA", "ClothB", "edge", "edge", break_frame=bad, context=ctx)


@pytest.mark.parametrize("receipt", [{"failed_frame": 7}, {}, ["invalid"], None])
def test_failed_status_receipt_end_to_end(tmp_path, monkeypatch, receipt):
    job = "job_receipt"
    inbox, out = _create_minimal_inbox_job(tmp_path, job)
    key = "pinch_recovery_receipt"
    def assert_receipt(path):
        status = json.loads((path / "status.json").read_text(encoding="utf-8"))
        assert status["state"] == "failed" and "pinch failure" in status["error"]
        assert not (path / "done.flag").exists()
        assert (key in status) == (type(receipt) is dict)
        if key in status:
            assert status[key] == receipt
    def solve(*args, **kw):
        exc = RuntimeError("pinch failure")
        exc.pinch_recovery_receipt = receipt
        raise exc
    monkeypatch.setattr(runner, "run_job_dir", solve)
    watcher = folder_watcher.FolderWatcher(tmp_path, mock_solve=True)
    assert watcher.process_job(job, inbox, once=True) == "failed"
    assert_receipt(watcher.outbox_dir / job)
    local = tmp_path / "local"
    assert local_runner.run_local_job(inbox, local, device="cpu", mock_solve=True) == 1
    assert_receipt(local)
    def remote(_kernel, _code, on_output, _idle, _total):
        payload = dict(job_id=job, state="failed", error="pinch failure", **{key: receipt})
        on_output("stdout", "__NEDO_STATUS__:" + json.dumps(payload) + "\n")
        on_output("stdout", "__NEDO_REMOTE_FAILED__:pinch failure\n")
        return NS(ok=False, error_text=lambda: "SystemExit: 1")
    gd, events = _make_fake_gpudock(tmp_path, job, on_solve_execute=remote)
    monkeypatch.setattr(gpudock_bridge, "_load_gpudock_core", lambda: gd)
    assert gpudock_bridge.run_solve_bridge(inbox_dir=inbox, outbox_dir=tmp_path / "bridge",
                                          repo_dir=Path(__file__).resolve().parents[1], gpu_order="L4") == 1
    assert_receipt(tmp_path / "bridge")
    assert events["deleted"] == events["created"]


@pytest.mark.parametrize("mode,n", [("unified", 1), ("dual_domain", 2), ("per_cage", 7)])
def test_cuda_history_compatibility(monkeypatch, mode, n):
    import torch
    from nedo_hybrid import hybrid_solver as hs
    from test_hybrid_model_cpu import _PureTorchLearnedOptimizer
    _, History = hs._get_state_and_history_cls()
    class Base:
        def ensure_history(self, positions, history, components=None):
            # Upstream graph defaults to one component.
            if history is not None and history.log_scale.shape[1] != (components or 1):
                raise ValueError("upstream graph component mismatch")
            return self.network.initial_history(positions[None]) if history is None else history
    class Solver(hs.HybridSolver, Base):
        pass
    solver = object.__new__(Solver)
    solver.is_dual_domain = mode == "dual_domain"
    solver.is_per_cage = mode == "per_cage"
    solver.normalization_mode = mode
    solver.domain_order = tuple(range(n))
    solver.network = _PureTorchLearnedOptimizer()
    positions = torch.zeros(5, 3)
    result = solver.ensure_history(positions, None)
    assert result.log_scale.shape == (1, n, 3)
    assert solver.ensure_history(positions, result) is result
    assert solver.ensure_history(positions, result, components=n) is result
    single = History(result.last_gradient, result.last_update, torch.tensor([[[1., 2., 3.]]]))
    expanded = solver.ensure_history(positions, single)
    assert expanded.log_scale.shape == (1, n, 3)
    assert torch.equal(expanded.log_scale, single.log_scale.expand(1, n, 3))
    assert expanded.last_gradient is single.last_gradient and expanded.last_update is single.last_update
    if n > 1:
        assert expanded.log_scale.is_contiguous()
        with pytest.raises(ValueError):
            solver.ensure_history(positions, result, components=1)
        for dims in [(1, n+1, 3), (n, 3), (2, n, 3), (1, n, 4)]:
            bad = History(single.last_gradient, single.last_update, torch.zeros(dims))
            with pytest.raises(ValueError):
                solver.ensure_history(positions, bad)
