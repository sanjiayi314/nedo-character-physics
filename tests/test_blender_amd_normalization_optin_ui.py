# SPDX-License-Identifier: Apache-2.0
"""Opt-in UI and export/receipt handoff; a fake bpy, never a hardware run."""

import ast
import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest


PKG = "_nedo_normalization_mocked_ui"
ADDON = Path(__file__).resolve().parents[1] / "blender_nedo"


@pytest.fixture
def addon(monkeypatch):
    pkg = ModuleType(PKG)
    pkg.__path__ = [str(ADDON)]
    monkeypatch.setitem(sys.modules, PKG, pkg)
    bpy = mock.MagicMock(name="bpy")
    bpy.types = SimpleNamespace(**{
        n: type(n, (), {}) for n in ("Operator", "PropertyGroup", "AddonPreferences", "UIList", "Panel")
    })
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    for n in ("bpy.props", "bmesh", "mathutils", "mathutils.bvhtree"):
        monkeypatch.setitem(sys.modules, n, mock.MagicMock(name=n))
    names = ("properties", "exporter", "operators", "express_tools", "amd_opencl_client")
    try:
        yield SimpleNamespace(bpy=bpy, **{n: importlib.import_module(f"{PKG}.{n}") for n in names})
    finally:
        for n in tuple(sys.modules):
            if n.startswith(PKG + "."):
                sys.modules.pop(n, None)


def _scene(*, experiment=False, amd=True, device="AMD_OPENCL", solve="LOCAL_SOLVE",
           norm="DUAL_DOMAIN", cages=2):
    prefs = SimpleNamespace(
        local_device=device, amd_opencl_enabled=amd,
        amd_opencl_experimental_normalization=experiment, layout=mock.MagicMock(),
    )
    settings = SimpleNamespace(
        ui_language="EN", execution_mode=solve, normalization_mode=norm,
        body_object=None, proxy_collider=None, cloth_items=[],
        soft_items=[SimpleNamespace(cage_obj=None, target_body_obj=None) for _ in range(cages)],
        frame_start=1, frame_end=2, body_contact_radius=.002, cloth_contact_radius=.0015,
        iterations=30, progress=0., is_running=False, status_text="", last_report_json="",
        draft_mode=False, keep_remote_runtime=False, reuse_remote_runtime="", max_reconnects=0,
    )
    ctx = SimpleNamespace(
        scene=SimpleNamespace(nedo_settings=settings, name="Mock", objects={}),
        preferences=SimpleNamespace(addons={PKG: SimpleNamespace(preferences=prefs)}),
    )
    ctx.scene.as_pointer = lambda: id(ctx.scene)
    return ctx, settings, prefs


def test_new_switch_is_preference_only_default_off(addon):
    source = ast.parse((ADDON / "properties.py").read_text(encoding="utf-8"))
    declarations = [
        (cls.name, n.annotation) for cls in source.body if isinstance(cls, ast.ClassDef)
        for n in cls.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
        and n.target.id == "amd_opencl_experimental_normalization"
    ]
    assert len(declarations) == 1 and declarations[0][0] == "NedoAddonPreferences"
    fields = {k.arg: k.value for k in declarations[0][1].keywords}
    assert ast.literal_eval(fields["default"]) is False
    assert fields["update"].id == "_invalidate_amd_opencl"
    cls = addon.properties.NedoAddonPreferences
    for preview in (False, True):
        ctx, _, prefs = _scene(amd=preview)
        cls.draw(prefs, ctx)
        fields_drawn = [c.args[1] for c in prefs.layout.box.return_value.prop.call_args_list]
        assert ("amd_opencl_experimental_normalization" in fields_drawn) is preview


@pytest.mark.parametrize("experiment,amd,device,solve,norm,cages,required", [
    (False, True, "AMD_OPENCL", "LOCAL_SOLVE", "DUAL_DOMAIN", 2, True),
    (False, True, "AMD_OPENCL", "LOCAL_SOLVE", "UNIFIED", 2, True),
    (True, True, "AMD_OPENCL", "LOCAL_SOLVE", "DUAL_DOMAIN", 2, False),
    (True, True, "AMD_OPENCL", "LOCAL_SOLVE", "UNIFIED", 2, False),
    (False, True, "AMD_OPENCL", "LOCAL_SOLVE", "PER_CAGE", 2, False),
    (False, True, "AMD_OPENCL", "LOCAL_SOLVE", "DUAL_DOMAIN", 1, False),
    (True, False, "AMD_OPENCL", "LOCAL_SOLVE", "UNIFIED", 2, True),
    ("True", True, "AMD_OPENCL", "LOCAL_SOLVE", "UNIFIED", 2, True),
    (True, True, "AMD_OPENCL", "GPUDOCK_DIRECT", "UNIFIED", 2, False),
    (True, True, "AUTO", "LOCAL_SOLVE", "DUAL_DOMAIN", 2, False),
    (True, True, "CPU", "LOCAL_SOLVE", "DUAL_DOMAIN", 2, False),
    (True, True, "CUDA", "LOCAL_SOLVE", "DUAL_DOMAIN", 2, False),
])
def test_actual_preflight_keeps_other_errors_and_refuses_stale_fix(
    addon, experiment, amd, device, solve, norm, cages, required,
):
    ctx, settings, _ = _scene(experiment=experiment, amd=amd, device=device, solve=solve, norm=norm, cages=cages)
    # Scene intentionally lacks geometry; this must still be separately gated.
    issues = addon.exporter.run_preflight_structured(ctx, settings)
    codes = {x.code for x in issues}
    assert {"PROXY_MISSING", "SOFT_CAGE_MISSING"} <= codes
    assert ("AMD_REQUIRES_PER_CAGE" in codes) is required
    assert settings.normalization_mode == norm
    out = addon.express_tools.apply_preflight_fix(ctx, settings, "AMD_REQUIRES_PER_CAGE")
    assert out["ok"] is required
    assert settings.normalization_mode == ("PER_CAGE" if required else norm)


def test_linux_platform_guard_disables_only_amd_without_runtime_or_gpu_start(addon, monkeypatch):
    ctx, _, prefs = _scene(amd=True, device="AMD_OPENCL")
    client = addon.amd_opencl_client
    # This is an off-platform logic test, not a Linux/Blender installation.
    monkeypatch.setattr(client, "sys", SimpleNamespace(platform="linux", maxsize=sys.maxsize))
    spawn = mock.Mock(side_effect=AssertionError("Unsupported AMD must not start a child"))
    monkeypatch.setattr(client, "subprocess", SimpleNamespace(Popen=spawn, run=spawn))
    prefs.amd_opencl_python_path = "/must-not-be-opened/python"
    prefs.amd_opencl_config_path = "/must-not-be-opened/runtime.json"
    state = client.opencl_status(prefs)
    assert state.state == "disabled" and not state.ready and "Windows x64" in state.message
    with pytest.raises(ValueError, match="Windows x64"):
        client.begin_opencl_probe(prefs)
    spawn.assert_not_called()
    prefs.local_device = "CPU"
    assert client.selected_local_device(prefs) == "CPU"
    assert ctx.scene.nedo_settings.execution_mode == "LOCAL_SOLVE"


def test_old_export_enum_values_are_not_overridden_or_relaxed(addon):
    _, settings, _ = _scene(norm="PER_CAGE")
    get_mode = addon.exporter._job_normalization_mode
    assert get_mode(settings) == "per_cage"
    assert get_mode(settings, "UNIFIED") == "unified"
    assert get_mode(settings, "DUAL_DOMAIN") == "dual_domain"
    with pytest.raises(ValueError, match="Unsupported optimizer mode"):
        get_mode(settings, " UNIFIED ")
    assert settings.normalization_mode == "PER_CAGE"


@pytest.mark.parametrize("norm,experiment,device,solve,change,route,selected", [
    ("DUAL_DOMAIN", True, "AMD_OPENCL", "LOCAL_SOLVE", "", "native", "DUAL_DOMAIN"),
    ("UNIFIED", True, "AMD_OPENCL", "LOCAL_SOLVE", "", "native", "UNIFIED"),
    ("UNIFIED", True, "AMD_OPENCL", "LOCAL_SOLVE", "scene_mode", None, "UNIFIED"),
    ("UNIFIED", True, "AMD_OPENCL", "LOCAL_SOLVE", "cache_path", None, "UNIFIED"),
    ("PER_CAGE", False, "AMD_OPENCL", "LOCAL_SOLVE", "", "native", None),
    ("UNIFIED", True, "AMD_OPENCL", "LOCAL_SOLVE", "opt_out", None, "UNIFIED"),
    ("DUAL_DOMAIN", True, "AMD_OPENCL", "LOCAL_SOLVE", "no_ready", None, None),
    ("DUAL_DOMAIN", True, "AUTO", "LOCAL_SOLVE", "", "legacy", None),
    ("DUAL_DOMAIN", True, "CPU", "LOCAL_SOLVE", "", "legacy", None),
    ("UNIFIED", True, "CUDA", "LOCAL_SOLVE", "", "legacy", None),
    ("UNIFIED", True, "AMD_OPENCL", "GPUDOCK_DIRECT", "", "colab", None),
])
def test_submit_freezes_enum_before_export_without_granting_other_paths(
    addon, monkeypatch, tmp_path, norm, experiment, device, solve, change, route, selected,
):
    ctx, settings, prefs = _scene(norm=norm, experiment=experiment, device=device, solve=solve)
    ops, client = addon.operators, addon.amd_opencl_client
    jid = "6" * 32
    inbox = tmp_path / "inbox" / jid
    settings.cache_dir = str(tmp_path / "cache")
    runtime = object()
    monkeypatch.setattr(addon.bpy.path, "abspath", lambda raw:raw)
    snap = {"fake_scene_indices": (0, 1)}
    monkeypatch.setattr(ops.amd_rebind, "scene_targets", mock.Mock(return_value=snap))
    capture = mock.Mock(return_value={"scene": snap, "inbox_manifest_sha256": "a"*64, "input_sha256": "b"*64})
    monkeypatch.setattr(ops.amd_rebind, "capture_submission", capture)

    def export(_ctx, scene_settings, _work_dir, **kwargs):
        if change == "scene_mode":
            scene_settings.normalization_mode = "PER_CAGE"  # simulate frame-handler change
        elif change == "opt_out":
            prefs.amd_opencl_experimental_normalization = False
        elif change == "cache_path":
            scene_settings.cache_dir = str(tmp_path / "different-cache")
        assert kwargs == ({"frozen_normalization_mode": selected} if selected is not None else {})
        assert addon.exporter._job_normalization_mode(scene_settings, **kwargs) == norm.lower()
        return jid, inbox

    def spawn_native(rt, current_prefs, job_in, job_out, *, normalization_mode):
        assert (rt, current_prefs, job_in, job_out) == (runtime, prefs, inbox, tmp_path / "outbox" / jid)
        assert normalization_mode == selected
        job = client.OpenCLJob(jid, "1" * 64, "2" * 64, "3" * 64, inbox,
                               selected.lower() if selected is not None else None)
        return mock.Mock(), tmp_path / "fake.log", job

    calls = {
        "native": mock.Mock(side_effect=spawn_native),
        "legacy": mock.Mock(return_value=(mock.Mock(), tmp_path / "fake.log")),
        "colab": mock.Mock(return_value=(mock.Mock(), tmp_path / "fake.log")),
    }
    ready = (mock.Mock(side_effect=ValueError("hardware gate")) if change == "no_ready"
             else mock.Mock(return_value=runtime))
    exported = mock.Mock(side_effect=export)
    by_name = {
        "ensure_object_mode": mock.Mock(),
        "require_ready_opencl": ready,
        "probe_local_env": mock.Mock(return_value=(True, "mock", {})),
        "resolve_local_work_dir": mock.Mock(return_value=str(tmp_path)),
        "resolve_gpudock_work_dir": mock.Mock(return_value=str(tmp_path)),
        "run_preflight_checks": mock.Mock(return_value=(True, [], [])),
        "export_job_bundle": exported,
        "spawn_opencl_subprocess": calls["native"],
        "spawn_local_solve_subprocess": calls["legacy"],
        "spawn_gpudock_bridge": calls["colab"],
        "_start_job_watcher": mock.Mock(),
    }
    for name, value in by_name.items():
        monkeypatch.setattr(ops, name, value)
    op = ops.NEDO_OT_submit_solve()
    op.report, op.mock_bridge, op.mock_solve = mock.Mock(), False, False
    assert op.execute(ctx) == ({"FINISHED"} if route else {"CANCELLED"})
    assert exported.call_count == (0 if change == "no_ready" else 1)
    assert {key: call.call_count for key, call in calls.items()} == {key: int(key == route) for key in calls}
    assert settings.normalization_mode == ("PER_CAGE" if change == "scene_mode" else norm)
    report = json.loads(settings.last_report_json)
    if route == "native":
        assert report["gpu_verified"] is False
        capture.assert_called_once_with(snap, inbox)
        pending = ops._start_job_watcher.call_args.kwargs["amd_rebind_pending"]
        assert pending.scene_pointer == ctx.scene.as_pointer() and pending.job_id == jid
        assert pending.submission["cache_root"] == str(tmp_path / "cache")
    else:
        assert not capture.called
    if route is None:
        assert not ops._start_job_watcher.called
    assert "normalization_mode" not in report  # Verified completion, not submission.


@pytest.mark.parametrize("requested,authentic", [
    (None, True), ("unified", True), ("dual_domain", True), ("unified", False),
])
def test_completion_report_uses_the_authenticated_live_mode_only(
    addon, monkeypatch, tmp_path, requested, authentic,
):
    ctx, settings, _ = _scene(experiment=requested is not None, norm=requested.upper() if requested else "PER_CAGE")
    ops, client = addon.operators, addon.amd_opencl_client
    jid = "4" * 32
    settings.active_job_id, settings.is_running = jid, True
    settings.cache_dir = str(tmp_path / "cache")
    blob = b"{}"
    outbox = tmp_path / "outbox" / jid
    outbox.mkdir(parents=True)
    (outbox / "manifest.json").write_bytes(blob)
    state = ops._WATCHER
    state.job_id, state.scene_name, state.execution_mode = jid, ctx.scene.name, "LOCAL_SOLVE"
    state.outbox_job_dir = outbox
    inbox = tmp_path / "inbox" / jid
    state.opencl_job = client.OpenCLJob(jid, "1" * 64, "2" * 64, "3" * 64, inbox, requested)
    state.bridge_proc = mock.Mock()
    state.bridge_proc.poll.return_value = 0
    state.event_queue.put({
        "kind": "done", "job_id": jid, "outbox_dir": str(outbox), "backend": client.BACKEND,
        "opencl_manifest": {}, "opencl_manifest_sha256": hashlib.sha256(blob).hexdigest(),
        "normalization_mode": "forged_event_text",
    })
    addon.bpy.data.scenes = {ctx.scene.name: ctx.scene}
    addon.bpy.context = ctx
    monkeypatch.setattr(addon.bpy.path, "abspath", lambda raw:raw)
    snap = {"fake_scene_indices": (0, 1)}
    monkeypatch.setattr(ops.amd_rebind, "scene_targets", mock.Mock(return_value=snap))
    monkeypatch.setattr(ops.amd_rebind, "capture_submission", mock.Mock(return_value={"scene": snap}))
    state.amd_rebind_pending = ops._seal_amd_live_binding(
        ctx, settings, inbox, outbox, snap, ops._amd_consent_state(ctx, settings),
    )
    validation = mock.Mock(side_effect=None if authentic else ValueError("unverified completion"))
    monkeypatch.setattr(ops.amd_rebind, "validate_live_completion", validation)
    record = mock.Mock()
    monkeypatch.setattr(ops.amd_rebind, "record_completion", record)
    importer = mock.Mock(return_value=[object()])
    monkeypatch.setattr(ops, "import_job_result", importer)
    monkeypatch.setattr(ops, "_tag_view3d_redraw", mock.Mock())
    assert ops._poll_watcher_timer() is None
    report = json.loads(settings.last_report_json)
    assert report["ok"] is authentic
    assert importer.call_count == record.call_count == int(authentic)
    validation.assert_called_once()
    if authentic:
        assert importer.call_args.kwargs["expected_cache_root"] == tmp_path / "cache"
        assert importer.call_args.kwargs["expected_manifest_sha256"] == hashlib.sha256(blob).hexdigest()
        assert report["manual_amd_rebind_ready"] is True
    mode_keys = {"normalization_mode", "normalization_mode_requested"}
    if authentic and requested is not None:
        assert {report[key] for key in mode_keys} == {requested}
        assert report["gpu_verified"] is True
    else:
        assert mode_keys.isdisjoint(report)
