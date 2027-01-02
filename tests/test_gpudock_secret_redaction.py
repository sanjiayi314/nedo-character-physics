# SPDX-License-Identifier: Apache-2.0
"""Regression tests for shared secret redaction and 0o600 permissions in GPUDock bridge & client."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from test_gpudock_bridge import _create_minimal_inbox_job, _make_fake_gpudock
from worker import gpudock_bridge as bridge


_SECRET_MARKERS = (
    "DUMMY_BEARER_TOKEN_12345",
    "DUMMY_QUERY_TOKEN_67890",
    "DUMMY_USERINFO_PASS",
    "DUMMY_PROXY_TOKEN_XYZ",
)
_SECRET_ERROR_TEXT = (
    "HTTP 401 for https://user:DUMMY_USERINFO_PASS@colab.example/api?token=DUMMY_QUERY_TOKEN_67890 "
    "Authorization: Bearer DUMMY_BEARER_TOKEN_12345 "
    "X-Colab-Runtime-Proxy-Token: DUMMY_PROXY_TOKEN_XYZ"
)


def _assert_no_markers(*texts: str) -> None:
    for text in texts:
        for marker in _SECRET_MARKERS:
            assert marker not in text, f"Leaked secret marker {marker!r} in: {text!r}"


def _load_gpudock_client_headless(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load blender_nedo/gpudock_client.py without Blender by stubbing bpy and sibling imports."""
    repo_root = Path(__file__).resolve().parent.parent
    pkg_name = "_test_blender_nedo_priv"
    pkg = ModuleType(pkg_name)
    pkg.__path__ = [str(repo_root / "blender_nedo")]
    bpy_stub = ModuleType("bpy")
    bpy_stub.types = SimpleNamespace(Context=object)
    bpy_stub.data = SimpleNamespace(filepath="")
    bpy_stub.path = SimpleNamespace(abspath=lambda p: p)
    amd_stub = ModuleType(f"{pkg_name}.amd_opencl_client")
    amd_stub.DEVICE = "LOCAL_AMD_OPENCL"
    amd_stub.opencl_status = lambda *_a, **_kw: None
    amd_stub.selected_local_device = lambda *_a, **_kw: "CUDA"
    props_stub = ModuleType(f"{pkg_name}.properties")
    props_stub.get_addon_preferences = lambda *_a, **_kw: None

    monkeypatch.setitem(sys.modules, "bpy", bpy_stub)
    monkeypatch.setitem(sys.modules, pkg_name, pkg)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.amd_opencl_client", amd_stub)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.properties", props_stub)

    spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.gpudock_client",
        repo_root / "blender_nedo" / "gpudock_client.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.gpudock_client", mod)
    spec.loader.exec_module(mod)
    return mod


def test_bridge_and_client_share_exact_redactor(monkeypatch: pytest.MonkeyPatch) -> None:
    client_mod = _load_gpudock_client_headless(monkeypatch)
    assert client_mod._redact_secret_text is bridge._redact_secret_text
    assert client_mod._sanitize_json_structure is bridge._sanitize_json_structure


def test_write_bridge_status_redacts_secrets_preserves_benign_and_enforces_0600(tmp_path: Path) -> None:
    outbox = tmp_path / "outbox" / "job_sec_1"
    status_path = bridge.write_bridge_status(
        outbox,
        "job_sec_1",
        "failed",
        progress=0.0,
        message=f"Colab error: {_SECRET_ERROR_TEXT}",
        error=_SECRET_ERROR_TEXT,
        error_code="REUSE_RUNTIME_UNAVAILABLE",
        invalid_reuse_runtime="runtimes/warm-1",
        pinch_recovery_receipt={
            "frame": 12,
            "reason": f"proxy failed: {_SECRET_ERROR_TEXT}",
            "access_token": "DUMMY_BEARER_TOKEN_12345",
            "nested": {"proxy_token": "DUMMY_PROXY_TOKEN_XYZ", "note": "ok"},
        },
    )
    raw = status_path.read_text(encoding="utf-8")
    _assert_no_markers(raw)
    data = json.loads(raw)
    assert data["state"] == "failed"
    assert data["error_code"] == "REUSE_RUNTIME_UNAVAILABLE"
    assert data["invalid_reuse_runtime"] == "runtimes/warm-1"
    assert data["pinch_recovery_receipt"]["frame"] == 12
    assert "access_token" not in data["pinch_recovery_receipt"]
    assert data["pinch_recovery_receipt"]["[REDACTED]"] == "[REDACTED]"
    assert "proxy_token" not in data["pinch_recovery_receipt"]["nested"]
    assert data["pinch_recovery_receipt"]["nested"]["[REDACTED]"] == "[REDACTED]"
    assert data["pinch_recovery_receipt"]["nested"]["note"] == "ok"
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(status_path).st_mode) == 0o600

    # Benign diagnostics must remain completely intact.
    for benign in (
        "gpudock_core is not installed in this Python interpreter.",
        "CUDA out of memory while stepping frame 42",
        "HTTP 503 Service Unavailable after 3 retries",
        "Solve timed out after 3600s",
    ):
        benign_path = bridge.write_bridge_status(
            outbox,
            "job_sec_1",
            "failed",
            message=benign,
            error=benign,
        )
        benign_data = json.loads(benign_path.read_text(encoding="utf-8"))
        assert benign_data["message"] == benign
        assert benign_data["error"] == benign


def test_atomic_write_json_fallback_still_enforces_0600(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "status.json"
    monkeypatch.setattr(os, "replace", lambda _src, _dst: (_ for _ in ()).throw(OSError("cross-device")))
    bridge._atomic_write_json(target, {"ok": True})
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True}
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(target).st_mode) == 0o600


def test_write_runtime_record_redacts_release_error_and_enforces_0600(tmp_path: Path) -> None:
    outbox = tmp_path / "outbox" / "job_rt_1"
    runtime_path = bridge._write_runtime_record(
        outbox,
        runtime_name="runtimes/rt-123",
        runtime_id="rt-123",
        job_id="job_rt_1",
        released=False,
        created_at=1234.5,
        release_error=_SECRET_ERROR_TEXT,
    )
    raw = runtime_path.read_text(encoding="utf-8")
    _assert_no_markers(raw)
    data = json.loads(raw)
    assert data["runtime_name"] == "runtimes/rt-123"
    assert "[REDACTED]" in data["release_error"]
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(runtime_path).st_mode) == 0o600


def test_safe_delete_runtime_redacts_stderr_and_return_value(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(bridge.time, "sleep", lambda _s: None)

    class _FailingApi:
        def delete_runtime(self, _name: str, allow_missing: bool = True) -> None:
            raise RuntimeError(_SECRET_ERROR_TEXT)

    ok, err = bridge._safe_delete_runtime(_FailingApi(), "runtimes/rt-del")
    captured = capsys.readouterr()
    assert ok is False
    assert err is not None
    _assert_no_markers(err, captured.err, captured.out)
    assert "[REDACTED]" in err


def test_cli_commands_redact_secrets_in_json_stdout(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class _FailingApi:
        def list_runtimes(self):
            raise RuntimeError(_SECRET_ERROR_TEXT)

        def list_specs(self):
            return []

        def delete_runtime(self, _name: str, allow_missing: bool = True):
            raise RuntimeError(_SECRET_ERROR_TEXT)

        def close(self) -> None:
            pass

    gd = {
        "Authenticator": lambda: SimpleNamespace(headers={}),
        "ColabApi": lambda _h: _FailingApi(),
    }
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd)

    assert bridge.cmd_check() == 1
    check_out = capsys.readouterr().out
    _assert_no_markers(check_out)
    assert json.loads(check_out)["ok"] is False

    assert bridge.cmd_release_all() == 1
    rel_all_out = capsys.readouterr().out
    _assert_no_markers(rel_all_out)
    assert json.loads(rel_all_out)["ok"] is False

    assert bridge.cmd_release_runtime("runtimes/rt-9") == 1
    rel_one_out = capsys.readouterr().out
    _assert_no_markers(rel_one_out)
    assert json.loads(rel_one_out)["ok"] is False

    # Invalid runtime argument containing secrets must also be redacted.
    assert bridge.cmd_release_runtime(f"bad/{_SECRET_ERROR_TEXT}") == 1
    rel_bad_out = capsys.readouterr().out
    _assert_no_markers(rel_bad_out)
    assert json.loads(rel_bad_out)["ok"] is False


def test_run_solve_bridge_redacts_traceback_status_and_runtime_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    inbox, outbox = _create_minimal_inbox_job(tmp_path, "job_leak_solve")
    gd, _events = _make_fake_gpudock(tmp_path, "job_leak_solve")

    class _ExplodingApi(gd["ColabApi"]):
        def create_runtime(self, *_args, **_kwargs):
            raise RuntimeError(_SECRET_ERROR_TEXT)

        def delete_runtime(self, _name: str, allow_missing: bool = True) -> None:
            raise RuntimeError(_SECRET_ERROR_TEXT)

    gd["ColabApi"] = _ExplodingApi
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd)
    monkeypatch.setattr(bridge.time, "sleep", lambda _s: None)

    rc = bridge.run_solve_bridge(
        inbox_dir=inbox,
        outbox_dir=outbox,
        repo_dir=Path(__file__).resolve().parents[1],
        gpu_order="L4",
        retry_interval=0.0,
        max_wait_minutes=0.0,
        sweep_seconds=0.0,
    )
    captured = capsys.readouterr()
    assert rc == 1
    status_path = outbox / "status.json"
    runtime_path = outbox / "runtime.json"
    status_raw = status_path.read_text(encoding="utf-8")
    runtime_raw = runtime_path.read_text(encoding="utf-8")
    _assert_no_markers(status_raw, runtime_raw, captured.err, captured.out)
    assert "[REDACTED]" in captured.err
    assert json.loads(status_raw)["state"] == "failed"
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(status_path).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(runtime_path).st_mode) == 0o600


def test_client_open_private_log_enforces_0600(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client_mod = _load_gpudock_client_headless(monkeypatch)
    log_path = tmp_path / "bridge.log"
    with client_mod._open_private_log(log_path) as handle:
        handle.write("line 1\n")
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(log_path).st_mode) == 0o600
        # Even if a pre-existing log file had 0o644, reopening tightens it to 0o600.
        os.chmod(log_path, 0o644)
        with client_mod._open_private_log(log_path) as handle:
            handle.write("line 2\n")
        assert stat.S_IMODE(os.stat(log_path).st_mode) == 0o600


def test_real_cli_entry_redacts_all_markers_and_sets_0600(tmp_path: Path) -> None:
    """End-to-end CLI verification using a dummy gpudock_core raising 4 secret markers."""
    repo_root = Path(__file__).resolve().parent.parent
    inbox, outbox = _create_minimal_inbox_job(tmp_path, "job_cli_redact")

    fake_pkg = tmp_path / "fake_site" / "gpudock_core"
    fake_pkg.mkdir(parents=True)
    (fake_pkg / "__init__.py").write_text("", encoding="utf-8")
    (fake_pkg / "auth.py").write_text(
        "class Authenticator:\n"
        "    headers = {'Authorization': 'Bearer DUMMY_BEARER_TOKEN_12345'}\n",
        encoding="utf-8",
    )
    (fake_pkg / "colab_api.py").write_text(
        "class SpecKey:\n"
        "    def __init__(self, accelerator, shape):\n"
        "        self.accelerator = accelerator\n"
        "        self.shape = shape\n"
        "class ColabApi:\n"
        "    def __init__(self, headers):\n"
        "        self.headers = headers\n"
        "    def list_runtimes(self):\n"
        f"        raise RuntimeError({_SECRET_ERROR_TEXT!r})\n"
        "    def list_specs(self):\n"
        f"        raise RuntimeError({_SECRET_ERROR_TEXT!r})\n"
        "    def close(self):\n"
        "        pass\n",
        encoding="utf-8",
    )
    (fake_pkg / "files.py").write_text(
        "def upload(*a, **kw): pass\n"
        "def download(*a, **kw): pass\n",
        encoding="utf-8",
    )
    (fake_pkg / "jupyter.py").write_text(
        "class Kernel: pass\n"
        "class RuntimeConnection: pass\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(tmp_path / "fake_site") + (os.pathsep + existing_pp if existing_pp else "")

    bridge_py = str(repo_root / "worker" / "gpudock_bridge.py")

    solve_proc = subprocess.run(
        [
            sys.executable,
            bridge_py,
            "--inbox-dir",
            str(inbox),
            "--outbox-dir",
            str(outbox),
            "--repo-dir",
            str(repo_root),
            "--retry-interval",
            "0",
            "--max-wait-minutes",
            "0",
            "--sweep-seconds",
            "0",
        ],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert solve_proc.returncode == 1

    check_proc = subprocess.run(
        [sys.executable, bridge_py, "--check"],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert check_proc.returncode == 1

    status_path = outbox / "status.json"
    assert status_path.is_file()
    status_raw = status_path.read_text(encoding="utf-8")
    stderr_raw = solve_proc.stderr
    check_raw = check_proc.stdout

    _assert_no_markers(status_raw, stderr_raw, check_raw, solve_proc.stdout, check_proc.stderr)
    assert json.loads(status_raw)["state"] == "failed"
    assert json.loads(check_raw)["ok"] is False
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(status_path).st_mode) == 0o600
