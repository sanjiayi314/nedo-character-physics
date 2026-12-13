# SPDX-License-Identifier: Apache-2.0
"""Offline GPUDock failure handling. No credentials, external services or torch loads."""

import ast
import hashlib
import json
from pathlib import Path
import threading
from types import SimpleNamespace
import zipfile

import pytest

from test_gpudock_bridge import _create_minimal_inbox_job, _make_fake_gpudock
from worker import gpudock_bridge as bridge


@pytest.mark.parametrize("case", ["verified", "corrupt", "network_error", "empty", "timeout", "cancel"])
def test_diagnostics_before_teardown(tmp_path, monkeypatch, case):
    job = "job_instability"
    inbox, outbox = _create_minimal_inbox_job(tmp_path, job)
    remote = tmp_path / "remote"
    remote.mkdir()
    # Deliberately invalid checkpoint/zip contents: recovery must treat them as opaque.
    expected = {
        "first_failure.json": b'{"frame": 41}',
        "last_good.pt": b"raw last good",
        "first_bad.pt": b"raw first bad",
        "run_identity.json": b"{}",
        "cage_diagnostics.json": b"{}",
        "dynamic_pins.json": b"{}",
        "fixed_baseline.zip": b"opaque",
    }
    if case != "empty":
        for name, data in expected.items():
            (remote / name).write_bytes(data)
    for name in ("done.flag", "manifest.json", "status.json", "runtime.json", "cloth_0.pc2", "extra.pt"):
        (remote / name).write_bytes(b"must never be copied")
    archive = tmp_path / "failure.zip"
    recovered = outbox / "failure_diagnostics"
    order = []
    gate = threading.Event()
    completed = threading.Event()

    def on_delete(_runtime):
        order.append("release")
        if recovered.exists():
            order.append("verified before release")

    def failed(_kernel, _py_code, on_output, _idle, _timeout):
        event = "CANCELLED" if case == "cancel" else "FAILED"
        on_output("stdout", f"__NEDO_REMOTE_{event}__:cell inversion F41\n")
        return SimpleNamespace(ok=False, error_text=lambda: "SystemExit: 1")

    gd, events = _make_fake_gpudock(tmp_path, job, on_solve_execute=failed, on_delete_runtime=on_delete)

    class Kernel(gd["Kernel"]):
        def execute(self, py_code, on_output=None, **kwargs):
            if "_pack_failure_reports" not in py_code:
                return super().execute(py_code, on_output=on_output, **kwargs)
            order.append("package")
            script = ast.literal_eval(next(line.split(" = ", 1)[1] for line in py_code.splitlines()
                                           if line.startswith("_script = ")))
            assert f"/content/nedo_work/outbox/{job}" in script
            compile(script.split("python3 - <<'PY'\n")[1].split("\nPY")[0], "<failure>", "exec")
            digest = bridge._pack_failure_reports(remote, archive)
            if digest:
                on_output("stdout", f"__NEDO_FAILURE_SHA256__:{digest}\n")
            return SimpleNamespace(ok=True)

    def download(_conn, name, path, resume):
        assert name == f"content/nedo_failure_{job}.zip"
        assert resume is False
        order.append("download")
        if case == "network_error":
            raise OSError("simulated transfer failure")
        if case == "timeout":
            gate.wait(timeout=4)
        Path(path).write_bytes(archive.read_bytes() + (b"corrupt" if case == "corrupt" else b""))
        completed.set()

    gd.update(Kernel=Kernel, download=download)
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd)
    if case == "timeout":
        monkeypatch.setattr(bridge, "_FAILURE_TIMEOUT", 0.5)
    try:
        code = bridge.run_solve_bridge(inbox_dir=inbox, outbox_dir=outbox,
                                       repo_dir=Path(__file__).resolve().parents[1], gpu_order="L4")
    finally:
        gate.set()
    if case == "timeout":
        assert completed.wait(2)
    assert events["deleted"] == events["created"] and len(events["deleted"]) == 1
    assert json.loads((outbox / "runtime.json").read_text())["released"] is True
    status = json.loads((outbox / "status.json").read_text(encoding="utf-8"))
    assert not (outbox / "done.flag").exists()
    assert not (outbox / "manifest.json").exists()
    if case == "cancel":
        assert code == 0 and status["state"] == "cancelled"
        assert order == ["release"]
        return
    assert code == 1 and status["state"] == "failed"
    assert "cell inversion F41" in status["error"]
    if case == "verified":
        assert order == ["package", "download", "release", "verified before release"]
        assert {p.name: p.read_bytes() for p in recovered.iterdir()} == expected
    else:
        assert order == (["package", "release"] if case == "empty" else ["package", "download", "release"])
        assert not recovered.exists()


@pytest.mark.parametrize("extra", ["done.flag", "manifest.json", "report.pc2", "../last_good.pt", "misc.pt"])
def test_verified_digest_never_overrides_allowlist(tmp_path, extra):
    archive = tmp_path / "reports.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("first_failure.json", "{}")
        zf.writestr(extra, "blocked")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="diagnostic file list"):
        bridge._save_failure_reports(archive, digest, tmp_path, threading.Event())
    assert list(tmp_path.iterdir()) == [archive]
