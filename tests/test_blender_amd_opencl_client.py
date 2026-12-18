# SPDX-License-Identifier: Apache-2.0
"""Mocked Blender operator/command tests; import no actual GPU or bpy runtime."""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
from pathlib import Path
import queue
import sys
import threading
import types
from types import SimpleNamespace
from unittest import mock

import pytest

ADDON = Path(__file__).resolve().parents[1] / "blender_nedo"
PKG = "_nedo_amd_opencl_mocked_blender"


@pytest.fixture
def modules(monkeypatch):
    pkg = types.ModuleType(PKG)
    pkg.__path__ = [str(ADDON)]
    monkeypatch.setitem(sys.modules, PKG, pkg)
    bpy = mock.MagicMock(name="bpy")
    bpy.types = SimpleNamespace(**{
        name: type(name, (), {})
        for name in ("Operator", "PropertyGroup", "AddonPreferences", "UIList", "Panel")
    })
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    for name in ("bpy.props", "bmesh", "mathutils", "mathutils.bvhtree"):
        monkeypatch.setitem(sys.modules, name, mock.MagicMock(name=name))
    client = importlib.import_module(f"{PKG}.amd_opencl_client")
    ops = importlib.import_module(f"{PKG}.operators")
    local = importlib.import_module(f"{PKG}.gpudock_client")
    i18n = importlib.import_module(f"{PKG}.i18n")
    yield client, ops, local, i18n
    for name in tuple(sys.modules):
        if name.startswith(PKG + "."):
            sys.modules.pop(name, None)


@pytest.fixture
def configured(modules, monkeypatch, tmp_path):
    client, *_ = modules
    fake_python = tmp_path / "isolated Python" / "python.exe"
    fake_python.parent.mkdir()
    fake_python.write_bytes(b"not an executable; all child launches are mocked")
    config = tmp_path / "reviewed config.json"
    config.write_text('{"example":"reviewed in test only"}', encoding="utf-8")
    root = tmp_path / "source root"
    launcher = root / "worker" / "opencl_runner.py"
    launcher.parent.mkdir(parents=True)
    launcher.write_text("# fake launcher; no runtime initialization\n", encoding="utf-8")
    (root / "amd_opencl" / "runtime").mkdir(parents=True)
    (root / client._SOURCE_MANIFEST).write_text('{"mock":"source manifest"}', encoding="utf-8")
    monkeypatch.setattr(client, "_launcher", lambda: (root, launcher))
    monkeypatch.setattr(client, "_supported_platform", lambda: True)
    prefs = SimpleNamespace(
        local_device="AMD_OPENCL", amd_opencl_enabled=True,
        amd_opencl_python_path=str(fake_python), amd_opencl_config_path=str(config),
    )
    return prefs, client.resolve_opencl_runtime(prefs)


def _mock_check_commands(client, runtime, monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        assert cmd[:7] == runtime.command and cmd[1:4] == ["-I", "-S", "-B"]
        if "--validate-config" in cmd:
            data = {
                "schema": client.SCHEMA, "status": "configured_unverified",
                "config_verified": True, "gpu_verified": False,
                "ready_to_probe": True, "ready_to_solve": False,
            }
            assert "--probe" not in cmd
        else:
            assert "--probe" in cmd
            data = {
                "schema": client.SCHEMA, "status": "ready",
                "backend": client.BACKEND, "device_name": "AMD Radeon RX 6650 XT",
                "gpu_verified": True, "ready_to_solve": True, "fallback": False,
                "probe_nonce": cmd[cmd.index("--probe-nonce") + 1],
            }
            assert "--expect-config-sha256" not in cmd and "--job-dir" not in cmd
        data["config_sha256"] = runtime.config_sha256
        data["code_manifest_sha256"] = runtime.code_manifest_sha256
        return SimpleNamespace(returncode=0, stdout="initialization\n" + json.dumps(data) + "\n", stderr="")

    monkeypatch.setattr(client.subprocess, "run", fake_run)
    return calls


def _ready(client, runtime, monkeypatch):
    monkeypatch.setattr(client, "_PROBE_STATUS", client.OpenCLStatus(
        "ready", "Signed probe shape (mock)", runtime.choice, runtime, client.time.monotonic() + 60.0,
    ))


def test_old_enum_ids_and_defaults_remain_local_explicit(modules):
    _, _, _, i18n = modules
    for values in (i18n._ENUMS_EN, i18n._ENUMS_ZH):
        assert [entry[0] for entry in values["local_device"]] == ["AUTO", "CUDA", "CPU", "AMD_OPENCL"]
        assert [entry[0] for entry in values["execution_mode"]] == ["GPUDOCK_DIRECT", "FOLDER_SYNC", "LOCAL_SOLVE"]
    tree = ast.parse((ADDON / "properties.py").read_text(encoding="utf-8"))
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    selected = (
        ("NedoAddonPreferences", "local_device", 0),
        ("NedoAddonPreferences", "amd_opencl_enabled", False),
        ("NedoSceneSettings", "execution_mode", 2),
    )
    for owner, key, expected in selected:
        field = next(x for x in classes[owner].body if isinstance(x, ast.AnnAssign) and x.target.id == key)
        default_node = next(x for x in field.annotation.keywords if x.arg == "default")
        assert ast.literal_eval(default_node.value) == expected
    assert not any(
        isinstance(x, ast.AnnAssign) and x.target.id.startswith("amd_opencl_")
        for x in classes["NedoSceneSettings"].body
    )


def test_disabled_unsupported_or_relative_never_start_child(modules, configured, monkeypatch):
    client, *_ = modules
    prefs, _ = configured
    start = mock.Mock(side_effect=AssertionError("no child expected"))
    monkeypatch.setattr(client.subprocess, "run", start)
    monkeypatch.setenv("NEDO_AMD_OPENCL_CONFIG", prefs.amd_opencl_config_path)
    prefs.amd_opencl_enabled = False
    with pytest.raises(ValueError, match="is off"):
        client.begin_opencl_probe(prefs)
    prefs.amd_opencl_enabled = True
    monkeypatch.setattr(client, "_supported_platform", lambda: False)
    with pytest.raises(ValueError, match="Windows x64 only"):
        client.begin_opencl_probe(prefs)
    monkeypatch.setattr(client, "_supported_platform", lambda: True)
    for raw in ("//project_file.json", r"\\server\path\config.json", "relative.json"):
        prefs.amd_opencl_config_path = raw
        with pytest.raises(ValueError, match="absolute local"):
            client.resolve_opencl_runtime(prefs)
    prefs.amd_opencl_config_path = ""
    with pytest.raises(ValueError, match="reviewed AMD Python"):
        client.resolve_opencl_runtime(prefs)
    start.assert_not_called()


def test_cpu_config_check_never_initializes_gpu_and_explicit_probe_is_fresh(modules, configured, monkeypatch):
    client, *_ = modules
    prefs, runtime = configured
    calls = _mock_check_commands(client, runtime, monkeypatch)
    for name in ("NEDO_REPO_DIR", "PYTHONPATH", "WARP_CACHE_PATH", "OCL_ICD_VENDORS", "CUDA_PATH"):
        monkeypatch.setenv(name, "must-not-reach-AMD-child")
    assert not client.opencl_status(prefs).ready
    client.validate_opencl_config(runtime)
    assert len(calls) == 1 and "--probe" not in calls[0][0]
    assert not client.opencl_status(prefs).ready
    client.begin_opencl_probe(prefs)
    client._PROBE_THREAD.join(timeout=2)
    assert client.opencl_status(prefs).ready
    assert len(calls) == 3 and "--probe" in calls[-1][0]
    assert set(calls[-1][1]["env"]).isdisjoint(
        {"NEDO_REPO_DIR", "PYTHONPATH", "WARP_CACHE_PATH", "OCL_ICD_VENDORS", "CUDA_PATH"}
    )
    assert client.require_ready_opencl(prefs) == runtime
    assert len(calls) == 4 and "--validate-config" in calls[-1][0]
    runtime.config.write_text('{"changed":true}', encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        client.require_ready_opencl(prefs)
    assert not client.opencl_status(prefs).ready


def test_probe_nonce_and_expiry_are_checked(modules, configured, monkeypatch):
    client, *_ = modules
    prefs, runtime = configured
    monkeypatch.setattr(client, "_run_check", lambda *_: {
        "status": "ready", "config_sha256": runtime.config_sha256,
        "code_manifest_sha256": runtime.code_manifest_sha256,
        "probe_nonce": "b" * 64, "gpu_verified": True, "ready_to_solve": True, "fallback": False,
        "backend": client.BACKEND, "device_name": "AMD Radeon RX 6650 XT",
    })
    monkeypatch.setattr(client.secrets, "token_hex", lambda _: "c" * 64)
    with pytest.raises(ValueError, match="did not verify"):
        client._probe(runtime)
    monkeypatch.setattr(client, "_PROBE_STATUS", client.OpenCLStatus(
        "ready", "Expired successful probe shape (mock)", runtime.choice, runtime,
        client.time.monotonic() - 0.01,
    ))
    with pytest.raises(ValueError, match="Check AMD OpenCL Preview"):
        client.require_ready_opencl(prefs)


def test_spawn_is_nonce_bound_isolated_and_never_invokes_legacy_runner(modules, configured, monkeypatch, tmp_path):
    client, _, local, _ = modules
    prefs, runtime = configured
    job_id = "3" * 32
    inbox = tmp_path / "work" / "inbox" / job_id
    inbox.mkdir(parents=True)
    (inbox / "job.npz").touch()
    (inbox / "manifest.json").touch()
    outbox = tmp_path / "work" / "outbox" / job_id
    popen = mock.Mock(return_value=SimpleNamespace(pid=4111))
    monkeypatch.setattr(client.subprocess, "Popen", popen)
    proc, log, proof = client.spawn_opencl_subprocess(runtime, prefs, inbox, outbox)
    cmd = popen.call_args.args[0]
    assert proc.pid == 4111 and log.name == "amd_opencl.log"
    assert log.parent == tmp_path / "work" / "logs" / job_id and not list(outbox.iterdir())
    assert cmd[:7] == runtime.command and cmd[1:4] == ["-I", "-S", "-B"] and "--device" not in cmd and "--mock-solve" not in cmd
    flags = dict(zip(cmd[7::2], cmd[8::2]))
    assert flags == {
        "--job-dir": str(inbox), "--outbox-dir": str(outbox),
        "--launch-nonce": proof.nonce,
        "--expect-config-sha256": runtime.config_sha256,
    }
    assert len(proof.nonce) == 64 and proof.job_id == job_id
    monkeypatch.setattr(local, "get_addon_preferences", lambda _: prefs)
    monkeypatch.setattr(local, "resolve_nedo_repo_dir", mock.Mock(side_effect=AssertionError("old route called")))
    with pytest.raises(RuntimeError, match="not the legacy"):
        local.spawn_local_solve_subprocess(None, None, inbox, outbox, mock_solve=True)
    popen.assert_called_once()
    runtime.config.write_text('{"changed":true}', encoding="utf-8")
    with pytest.raises(ValueError, match="changed during export"):
        client.spawn_opencl_subprocess(runtime, prefs, inbox, outbox)
    popen.assert_called_once()


@pytest.mark.parametrize("device", ["AUTO", "CUDA", "CPU"])
def test_other_local_commands_still_use_legacy_runner(modules, monkeypatch, tmp_path, device):
    client, _, local, _ = modules
    root = tmp_path / "legacy"
    (root / "worker").mkdir(parents=True)
    (root / "worker" / "local_runner.py").write_text("# stub\n", encoding="utf-8")
    prefs = SimpleNamespace(local_device=device, amd_opencl_enabled=True, amd_opencl_config_path="untrusted")
    monkeypatch.setattr(local, "get_addon_preferences", lambda _: prefs)
    monkeypatch.setattr(local, "resolve_nedo_repo_dir", lambda _: str(root))
    monkeypatch.setattr(local, "resolve_local_python", lambda _: "legacy-python")
    popen = mock.Mock()
    monkeypatch.setattr(client.subprocess, "Popen", popen)
    local.spawn_local_solve_subprocess(None, None, tmp_path / "inbox", tmp_path / "outbox")
    cmd = popen.call_args.args[0]
    assert cmd[0] == "legacy-python" and cmd[1].endswith("local_runner.py")
    assert cmd[cmd.index("--device") + 1] == device.lower()
    assert "--config" not in cmd and "--probe" not in cmd


def _operator_context(settings):
    return SimpleNamespace(scene=SimpleNamespace(nedo_settings=settings, name="Mock Blender", as_pointer=lambda: 12345))


def _settings(mode="LOCAL_SOLVE"):
    return SimpleNamespace(
        execution_mode=mode, is_running=False, status_text="", local_status_text="NVIDIA stale",
        last_report_json="", body_object=None, proxy_collider=None, cloth_items=[], soft_items=[],
        draft_mode=False, keep_remote_runtime=False, reuse_remote_runtime="", max_reconnects=0,
        active_job_id="", cache_dir="", normalization_mode="DUAL_DOMAIN",
    )


def _submit(ops, settings, *, mock_solve=False):
    operator = ops.NEDO_OT_submit_solve()
    operator.report = mock.Mock()
    operator.mock_bridge = False
    operator.mock_solve = mock_solve
    return operator.execute(_operator_context(settings))


@pytest.mark.parametrize("blocked_by", ["opt_in", "not_checked", "mock", "config_sha"])
def test_amd_failures_stop_before_export_and_cannot_fall_back(modules, configured, monkeypatch, blocked_by):
    client, ops, _, _ = modules
    prefs, runtime = configured
    settings = _settings()
    monkeypatch.setattr(ops, "get_addon_preferences", lambda _: prefs)
    export = mock.Mock(side_effect=AssertionError("export is forbidden"))
    legacy = mock.Mock(side_effect=AssertionError("legacy is forbidden"))
    monkeypatch.setattr(ops, "export_job_bundle", export)
    monkeypatch.setattr(ops, "spawn_local_solve_subprocess", legacy)
    monkeypatch.setattr(ops, "resolve_local_work_dir", legacy)
    if blocked_by == "opt_in":
        prefs.amd_opencl_enabled = False
    if blocked_by == "config_sha":
        _ready(client, runtime, monkeypatch)
        runtime.config.write_text('{"changed before export":true}', encoding="utf-8")
    assert _submit(ops, settings, mock_solve=blocked_by == "mock") == {"CANCELLED"}
    report = json.loads(settings.last_report_json)
    assert report["requested_backend"] == client.BACKEND and report["ok"] is False
    assert settings.local_status_text == "NVIDIA stale"
    export.assert_not_called()
    legacy.assert_not_called()


@pytest.mark.parametrize("problem", [None, "missing_snapshot", "not_enrolled", "cache_changed", "consent_changed"])
def test_mocked_blender_submit_uses_native_watch_and_preserves_gpudock(modules, configured, monkeypatch, tmp_path, problem):
    client, ops, _, _ = modules
    prefs, runtime = configured
    _ready(client, runtime, monkeypatch)
    calls = _mock_check_commands(client, runtime, monkeypatch)
    monkeypatch.setattr(ops, "get_addon_preferences", lambda _: prefs)
    monkeypatch.setattr(ops, "ensure_object_mode", mock.Mock())
    monkeypatch.setattr(ops, "resolve_local_work_dir", lambda *_args, **_kwargs: str(tmp_path))
    monkeypatch.setattr(ops, "resolve_gpudock_work_dir", lambda *_: str(tmp_path))
    monkeypatch.setattr(ops, "run_preflight_checks", lambda *_args, **_kwargs: (True, [], []))
    job_id = "4" * 32
    inbox = tmp_path / "inbox" / job_id
    def export(_ctx, settings, _work_dir):
        if problem == "cache_changed":
            settings.cache_dir = str(tmp_path / "alternate")
        if problem == "consent_changed":
            prefs.amd_opencl_enabled = False
        return job_id, inbox
    exported = mock.Mock(side_effect=export)
    monkeypatch.setattr(ops, "export_job_bundle", exported)
    snapshot = mock.Mock(return_value={"scene": "neutral"})
    if problem == "missing_snapshot":
        snapshot.side_effect = ValueError("Scene no longer eligible")
    monkeypatch.setattr(ops.amd_rebind, "scene_targets", snapshot)
    enroll = mock.Mock(return_value={"scene": {"scene": "neutral"}})
    if problem == "not_enrolled":
        enroll.side_effect = ValueError("Input manifest cannot be enrolled")
    monkeypatch.setattr(ops.amd_rebind, "capture_submission", enroll)
    monkeypatch.setattr(ops.amd_rebind, "lock_cache_root",
                        lambda s, _o: Path(s.cache_dir) if s.cache_dir else tmp_path / "cache")
    proof = client.OpenCLJob(job_id, "3" * 64, runtime.config_sha256, runtime.code_manifest_sha256, inbox)
    native = mock.Mock(return_value=(mock.Mock(), tmp_path / "amd_opencl.log", proof))
    legacy = mock.Mock(side_effect=AssertionError("legacy solve called"))
    gd = mock.Mock(return_value=(mock.Mock(), tmp_path / "gpudock.log"))
    watch = mock.Mock()
    monkeypatch.setattr(ops, "spawn_opencl_subprocess", native)
    monkeypatch.setattr(ops, "spawn_local_solve_subprocess", legacy)
    monkeypatch.setattr(ops, "spawn_gpudock_bridge", gd)
    monkeypatch.setattr(ops, "_start_job_watcher", watch)
    settings = _settings()
    assert _submit(ops, settings) == ({"FINISHED"} if problem is None else {"CANCELLED"})
    if problem is not None:
        assert exported.call_count == (0 if problem == "missing_snapshot" else 1)
        native.assert_not_called()
        legacy.assert_not_called()
        watch.assert_not_called()
        assert json.loads(settings.last_report_json)["ok"] is False
        return
    assert native.call_args.args == (runtime, prefs, inbox, tmp_path / "outbox" / job_id)
    assert watch.call_args.kwargs["execution_mode"] == "LOCAL_SOLVE"
    assert watch.call_args.kwargs["opencl_job"] == proof
    bound = watch.call_args.kwargs["amd_rebind_pending"]
    assert bound.cache_root == tmp_path / "cache" and bound.job_id == job_id
    assert bound.submission["cache_root"] == str(tmp_path / "cache")
    assert "verifying worker" in settings.status_text
    assert json.loads(settings.last_report_json)["gpu_verified"] is False
    assert len(calls) == 1 and "--validate-config" in calls[0][0]
    assert _submit(ops, _settings("GPUDOCK_DIRECT")) == {"FINISHED"}
    assert watch.call_args.kwargs["execution_mode"] == "GPUDOCK_DIRECT"
    assert "opencl_job" not in watch.call_args.kwargs
    gd.assert_called_once()
    legacy.assert_not_called()



def _output(client, directory, job, problem=None):
    directory.mkdir(parents=True)
    official = {
        "schema": client.SCHEMA, "job_id": job.job_id, "launch_nonce": job.nonce,
        "config_sha256": job.config_sha256, "code_manifest_sha256": job.code_manifest_sha256,
        "status": "complete", "backend": client.BACKEND, "ready_to_solve": True,
        "device_name": client.DEVICE_NAME, "gpu_verified": True,
        "resident_dispatched": True, "fallback": False,
    }
    status = {**official, "state": "done", "stage": "done", "progress": 1.0,
              "message": "resident OpenCL step verified"}
    if problem == "wrong_status":
        status["stage"] = "solving"
    if problem == "wrong_progress":
        status["progress"] = True
    if problem == "cancelled":
        status["state"] = status["stage"] = "cancelled"
        job.inbox.mkdir(parents=True)
        (job.inbox / "cancel.flag").touch()
    (directory / "status.json").write_text(json.dumps(status), encoding="utf-8")

    receipt = dict(official)
    mutations = {
        "wrong_nonce": ("launch_nonce", "c" * 64), "wrong_job": ("job_id", "0" * 32),
        "cpu_fallback": ("fallback", True), "no_dispatch": ("resident_dispatched", False),
        "wrong_config": ("config_sha256", "e" * 64), "wrong_code": ("code_manifest_sha256", "e" * 64),
        "wrong_schema": ("schema", "wrong"), "not_ready": ("ready_to_solve", False),
        "wrong_card": ("device_name", "AMD Radeon RX 6700 XT (RX 6650 XT string)"),
        "not_complete": ("status", "ready"),
    }
    if problem in mutations:
        field, value = mutations[problem]
        receipt[field] = value
    payloads = {"cloth.pc2": b"pc2 fixture bytes"}
    if problem != "missing":
        text = json.dumps(receipt)
        if problem == "duplicate_key":
            text = '{"fallback":false,' + text[1:]
        payloads[client.RECEIPT_FILENAME] = text.encode("utf-8")
    entries = []
    for name, payload in payloads.items():
        (directory / name).write_bytes(payload)
        entries.append({"name": name, "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()})
    if problem == "wrong_hash":
        (directory / client.RECEIPT_FILENAME).write_bytes(b"changed after manifest")
    manifest = {"job_id": job.job_id, "version": 1, "files": entries}
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (directory / "done.flag").write_text("unrelated" if problem == "wrong_marker" else job.job_id, encoding="utf-8")
    return manifest


@pytest.mark.parametrize("problem", [
    None, "missing", "wrong_nonce", "cpu_fallback", "wrong_hash", "no_dispatch", "wrong_job", "nonzero_exit",
    "wrong_config", "wrong_code", "wrong_schema", "not_ready", "wrong_card", "not_complete", "duplicate_key",
    "wrong_status", "wrong_marker", "wrong_progress", "cancelled",
])
def test_opencl_watcher_requires_child_exit_and_bound_hash_checked_receipt(modules, tmp_path, problem):
    client, ops, _, _ = modules
    jid = "6" * 32
    directory = tmp_path / "outbox" / jid
    job = client.OpenCLJob(jid, "a" * 64, "b" * 64, "d" * 64, tmp_path / "inbox" / jid)
    _output(client, directory, job, problem)
    proc = mock.Mock()
    proc.poll.side_effect = [None, 1 if problem == "nonzero_exit" else 0]
    events = queue.Queue()
    ops._watch_outbox_worker(str(directory), jid, events, threading.Event(), 0, proc, "", "AMD OpenCL", job)
    emitted = list(events.queue)
    if problem == "cancelled":
        assert proc.poll.call_count == 0 and emitted[-1]["kind"] == "cancelled"
    else:
        assert client.DEVICE_LABEL in emitted[0]["message"] and emitted[0]["progress"] < 1
        assert proc.poll.call_count == 2
    if problem is None:
        assert emitted[-1]["kind"] == "done" and emitted[-1]["backend"] == client.BACKEND
    else:
        assert emitted[-1]["kind"] in {"error", "cancelled"} and not any(e["kind"] == "done" for e in emitted)


@pytest.mark.parametrize("late_change", [
    None, "cancel_after_done_queued", "manifest_after_done_queued", "unsigned_event", "lost_enrollment",
    "changed_scene", "changed_job", "changed_cache", "disabled_consent", "wrong_mode", "wrong_targets",
])
def test_main_thread_rechecks_before_auto_import_and_reports_actual_opencl(modules, monkeypatch, tmp_path, late_change):
    client, ops, _, _ = modules
    settings = _settings()
    settings.is_running = True
    settings.progress = 0.25
    context = _operator_context(settings)
    jid = "7" * 32
    settings.active_job_id = jid
    prefs = SimpleNamespace(local_device=client.DEVICE, amd_opencl_enabled=True)
    monkeypatch.setattr(ops, "get_addon_preferences", lambda _: prefs)
    scene_snapshot = {"object_order": [0, 1, 2]}
    monkeypatch.setattr(ops.amd_rebind, "scene_targets", lambda *_: scene_snapshot)
    cache = tmp_path / "cache"
    monkeypatch.setattr(ops.amd_rebind, "lock_cache_root", lambda s, _: Path(s.cache_dir) if s.cache_dir else cache)
    outbox = tmp_path / "outbox" / jid
    job = client.OpenCLJob(jid, "a" * 64, "b" * 64, "d" * 64, tmp_path / "inbox" / jid)
    _output(client, outbox, job)
    submission = {"scene": scene_snapshot, "cache_root": str(cache)}
    consent = ops._amd_consent_state(context, settings)
    watcher = ops._WATCHER
    watcher.scene_name = context.scene.name
    watcher.job_id = jid
    watcher.execution_mode = "LOCAL_SOLVE"
    watcher.opencl_job = job
    watcher.outbox_job_dir = outbox
    watcher.amd_rebind_pending = ops._AmdLiveBinding(12345, jid, cache, consent, submission)
    watcher.bridge_proc = mock.Mock()
    watcher.bridge_proc.poll.return_value = 0
    watcher.event_queue.put({"kind": "done", "job_id": "another job", "outbox_dir": str(outbox)})
    if late_change == "unsigned_event":
        watcher.event_queue.put({"kind": "done", "job_id": jid, "outbox_dir": str(outbox)})
    else:
        ops._watch_outbox_worker(str(outbox), jid, watcher.event_queue, threading.Event(), 0,
                                 watcher.bridge_proc, "", "AMD OpenCL", job)
    if late_change == "cancel_after_done_queued":
        job.inbox.mkdir(parents=True)
        (job.inbox / "cancel.flag").touch()
    if late_change == "manifest_after_done_queued":
        p = outbox / "manifest.json"
        p.write_bytes(p.read_bytes() + b" ")
    if late_change == "lost_enrollment":
        watcher.amd_rebind_pending = None
    elif late_change == "changed_scene":
        context.scene.as_pointer = lambda: 99888
    elif late_change == "changed_job":
        settings.active_job_id = "5" * 32
    elif late_change == "changed_cache":
        settings.cache_dir = str(tmp_path / "different")
    elif late_change == "disabled_consent":
        prefs.amd_opencl_enabled = False
    elif late_change == "wrong_mode":
        settings.normalization_mode = "UNIFIED"
    elif late_change == "wrong_targets":
        monkeypatch.setattr(ops.amd_rebind, "scene_targets", lambda *_: {"object_order": [2, 1, 0]})

    attach = mock.Mock(return_value=["first", "second", "third"])
    def stage_validate(j, out, p, expected_sha):
        assert j == job and out == outbox and p == submission
        if not client.verified_opencl_terminal(out, j):
            raise ValueError("Did not see a current complete result.")
        _, manifest, _ = ops.amd_rebind._manifest(out, jid, expected_sha)
        if not client.verified_opencl_manifest(manifest, out, j):
            raise ValueError("Did not see a verified manifest.")
    monkeypatch.setattr(ops.amd_rebind, "validate_live_completion", stage_validate)
    monkeypatch.setattr(ops.amd_rebind, "record_completion", mock.Mock())
    monkeypatch.setattr(ops.bpy.data.scenes, "get", lambda _: context.scene)
    monkeypatch.setattr(ops.bpy, "context", context)
    monkeypatch.setattr(ops, "import_job_result", attach)
    assert ops._poll_watcher_timer() is None and settings.is_running is False
    done = json.loads(settings.last_report_json)
    if late_change:
        attach.assert_not_called()
        assert settings.status_text.startswith("Import failed:") and done["ok"] is False
        assert done["bound_caches"] == 0
    else:
        attach.assert_called_once_with(
            context, settings, outbox, expected_cache_root=cache,
            expected_manifest_sha256=hashlib.sha256((outbox / "manifest.json").read_bytes()).hexdigest(),
        )
        assert settings.status_text == f"Done: {client.DEVICE_LABEL} | imported 3 cache(s)"
        assert settings.progress == 1.0 and done["ok"] is True
        assert done["backend"] == client.BACKEND and done["job_id"] == jid and done["cache_count"] == 3
        assert done["device_name"] == client.DEVICE_NAME
        assert done["gpu_verified"] is True and done["resident_dispatched"] is True and done["fallback"] is False
        assert done["code_manifest_sha256"] == job.code_manifest_sha256


def test_code_manifest_must_match_probe_and_known_source_before_export(modules, configured, monkeypatch):
    client, *_ = modules
    prefs, runtime = configured
    calls = _mock_check_commands(client, runtime, monkeypatch)
    _ready(client, runtime, monkeypatch)
    (runtime.root / client._SOURCE_MANIFEST).write_text('{"changed":true}', encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        client.require_ready_opencl(prefs)
    assert not client.opencl_status(prefs).ready and not calls


def test_explicit_check_operator_probes_without_export(modules, configured, monkeypatch):
    client, ops, *_ = modules
    prefs, runtime = configured
    calls = _mock_check_commands(client, runtime, monkeypatch)
    monkeypatch.setattr(ops, "get_addon_preferences", lambda _: prefs)
    monkeypatch.setattr(ops, "export_job_bundle", mock.Mock(side_effect=AssertionError("probe must not export")))
    operator = ops.NEDO_OT_check_local_env()
    operator.report = mock.Mock()
    assert operator.execute(_operator_context(_settings())) == {"FINISHED"}
    client._PROBE_THREAD.join(timeout=2)
    assert client.opencl_status(prefs).ready
    assert [next(v for v in call[0] if v in {"--validate-config", "--probe"}) for call in calls] == [
        "--validate-config", "--probe",
    ]
    ops.export_job_bundle.assert_not_called()

@pytest.mark.parametrize(("device", "has_native_receipt", "allowed"), [
    ("AMD_OPENCL", False, False), ("AUTO", True, False), ("AUTO", False, True),
])
def test_manual_import_cannot_bypass_native_watcher(modules, monkeypatch, tmp_path, device, has_native_receipt, allowed):
    client, ops, *_ = modules
    if has_native_receipt:
        (tmp_path / client.RECEIPT_FILENAME).touch()
    monkeypatch.setattr(ops, "get_addon_preferences", lambda _: SimpleNamespace(local_device=device))
    monkeypatch.setattr(ops.bpy.path, "abspath", lambda v: v)
    bind = mock.Mock(return_value=["test"])
    monkeypatch.setattr(ops, "import_job_result", bind)
    operator = ops.NEDO_OT_import_result()
    operator.report = mock.Mock()
    operator.job_dir = str(tmp_path)
    got = operator.execute(_operator_context(_settings()))
    assert got == ({"FINISHED"} if allowed else {"CANCELLED"})
    assert bind.call_count == int(allowed)


def test_installed_launcher_uses_only_bundle_and_has_no_developer_fallback(modules, monkeypatch, tmp_path):
    client, *_ = modules
    addon = tmp_path / "addons" / "blender_nedo"
    addon.mkdir(parents=True)
    monkeypatch.setattr(client, "__file__", str(addon / "amd_opencl_client.py"))
    with pytest.raises(ValueError, match="does not include"):
        client._launcher()
    bundled = addon / "_bundled_runtime"
    (bundled / "worker").mkdir(parents=True)
    launcher = bundled / "worker" / "opencl_runner.py"
    launcher.touch()
    assert client._launcher() == (bundled, launcher)
    assert "NEDO_REPO_DIR" not in client._worker_env()


def test_stdout_never_accepts_nonfinal_or_ambiguous_protocol_json(modules):
    client, *_ = modules
    j = json.dumps({"schema": client.SCHEMA})
    assert client._json_result("log" + chr(10) + j + chr(10)) == {"schema": client.SCHEMA}
    for raw in (j + chr(10) + "ignored", '{"schema":"old","schema":"' + client.SCHEMA + '"}', j[:-1]+',"value":NaN}'):
        with pytest.raises(ValueError):
            client._json_result(raw)

def test_unsigned_status_never_displays_an_amdgpu_success(modules, tmp_path):
    client, ops, *_ = modules
    jid = "8" * 32
    out = tmp_path / "outbox" / jid
    job = client.OpenCLJob(jid, "a" * 64, "b" * 64, "c" * 64, tmp_path / "inbox" / jid)
    _output(client, out, job, "missing")
    (out / "status.json").write_text(json.dumps({
        "job_id": jid, "state": "done", "stage": "done", "progress": 1.0,
        "device": "cpu", "gpu_verified": True, "message": "pretend accelerator",
    }), encoding="utf-8")
    proc = mock.Mock()
    proc.poll.return_value = 0
    events = queue.Queue()
    ops._watch_outbox_worker(str(out), jid, events, threading.Event(), 0, proc, "", "AMD OpenCL", job)
    update, final = list(events.queue)
    assert "Waiting for live worker verification" in update["message"] and update["progress"] < 1
    assert client.DEVICE_LABEL not in update["message"] and final["kind"] == "error"


@pytest.mark.parametrize("selected,enabled,ok", [
    (None, False, True), ("DUAL_DOMAIN", False, False),
    ("UNIFIED", True, True), ("PER_CAGE", True, True), ("bogus", True, False),
])
def test_amd_normalization_is_an_explicit_job_only_opt_in(
    modules, configured, monkeypatch, tmp_path, selected, enabled, ok,
):
    client, *_ = modules
    prefs, runtime = configured
    prefs.amd_opencl_experimental_normalization = enabled
    jid = "8" * 32
    inbox, outbox = (tmp_path / "lane" / name / jid for name in ("inbox", "outbox"))
    inbox.mkdir(parents=True)
    (inbox / "job.npz").touch()
    (inbox / "manifest.json").touch()
    spawn = mock.Mock()
    monkeypatch.setattr(client.subprocess, "Popen", spawn)
    if not ok:
        with pytest.raises(ValueError):
            client.spawn_opencl_subprocess(runtime, prefs, inbox, outbox, normalization_mode=selected)
        spawn.assert_not_called()
        assert not outbox.exists()
        return
    _, _, proof = client.spawn_opencl_subprocess(runtime, prefs, inbox, outbox, normalization_mode=selected)
    assert proof.normalization_mode == (selected.lower() if selected else None)
    command = spawn.call_args.args[0]
    assert ("--experimental-normalization-modes" in command) == (selected is not None)


@pytest.mark.parametrize("alter", [
    None, "wrongmode", "wrongorder", "wrongsize", "epochsize", "fallback", "transfer",
    "wait", "calls", "count", "wronglayoutdigest", "noepochs",
])
def test_amd_opt_in_requires_actual_requested_layout_before_automatic_bind(modules, tmp_path, alter):
    client, *_ = modules
    jid = "9" * 32
    bind = client.OpenCLJob(jid, "a" * 64, "b" * 64, "c" * 64, tmp_path / "inbox" / jid, "dual_domain")
    epoch = {
        "normalization_mode": "dual_domain", "optimizer_domain_order": ["cloth", "tet"],
        "optimizer_domain_sizes": [32, 16], "optimizer_layout_sha256": "6" * 64,
        "cpu_fallback": False, "solved_substeps": 1, "iterations": 30, "optimizer_calls": 30,
        "optimizer_accepted": 30,
        "device": {"cpu_fallback": False, "inner_wait": 0, "inner_transfer": 0, "inner_dispatch_count": 1500},
    }
    receipt = {
        "schema": client.SCHEMA, "job_id": jid, "launch_nonce": bind.nonce,
        "config_sha256": bind.config_sha256, "code_manifest_sha256": bind.code_manifest_sha256,
        "backend": client.BACKEND, "gpu_verified": True, "fallback": False,
        "ready_to_solve": True, "resident_dispatched": True, "device_name": client.DEVICE_NAME,
        "status": "complete", "normalization_mode": "dual_domain", "optimizer_domain_order": ["cloth", "tet"],
        "optimizer_domain_sizes": [32, 16], "substeps": 1, "iterations": 30, "epoch_count": 1, "epochs": [epoch],
    }
    if alter:
        switch = {
            "wrongmode": (receipt, "normalization_mode", "per_cage"),
            "wrongorder": (receipt, "optimizer_domain_order", ["tet", "cloth"]),
            "wrongsize": (receipt, "optimizer_domain_sizes", [41, 7]),
            "epochsize": (epoch, "optimizer_domain_sizes", [31, 17]),
            "fallback": (epoch["device"], "cpu_fallback", True),
            "transfer": (epoch["device"], "inner_transfer", 1),
            "wait": (epoch["device"], "inner_wait", 1),
            "calls": (epoch, "optimizer_accepted", 29),
            "count": (receipt, "epoch_count", 2),
            "wronglayoutdigest": (epoch, "optimizer_layout_sha256", "f"),
            "noepochs": (receipt, "epochs", []),
        }
        obj, key, value = switch[alter]
        obj[key] = value
    assert client.verified_worker_payload(receipt, bind, complete=True) is (alter is None)


@pytest.mark.parametrize(("leaf", "claim"), [
    ("run_identity.json", {"mode": "amd_opencl_native"}),
    ("status.json", {"state": "paused", "checkpoint": {"schema": "nedo-amd-opencl-checkpoint-1"}}),
])
def test_ordinary_import_does_not_attach_a_known_native_job(modules, monkeypatch, tmp_path, leaf, claim):
    _, ops, _, _ = modules
    ctx = _operator_context(_settings("FOLDER_SYNC"))
    result = tmp_path / "cache-result"
    result.mkdir()
    (result / leaf).write_text(json.dumps(claim), encoding="utf-8")
    monkeypatch.setattr(ops.bpy.path, "abspath", lambda p: p)
    monkeypatch.setattr(ops, "get_addon_preferences", lambda _: SimpleNamespace(local_device="AUTO"))
    attach = mock.Mock()
    monkeypatch.setattr(ops, "import_job_result", attach)
    op = ops.NEDO_OT_import_result()
    op.job_dir, op.report = str(result), mock.Mock()
    assert op.execute(ctx) == {"CANCELLED"}
    attach.assert_not_called()
