# SPDX-License-Identifier: Apache-2.0
"""Local CLI routing and optional real CPU smoke test (same inputs as test_cpu_driver)."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from worker import local_runner


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def local_inputs(tmp_path, monkeypatch):
    inbox = tmp_path / "job"
    inbox.mkdir()
    checkout = tmp_path / "checkout"
    entry = checkout / "nedo" / "nn" / "network.py"
    entry.parent.mkdir(parents=True)
    entry.touch()
    weights = tmp_path / "network.pt"
    weights.write_bytes(b"routing test only")
    monkeypatch.setattr(local_runner, "_install_signal_handlers", lambda: None)
    monkeypatch.setattr(local_runner, "_discover_local_weights", lambda _: pytest.fail("implicit weights"))
    monkeypatch.setattr(local_runner, "_check_missing_packages", lambda _: [])
    return inbox, tmp_path / "out", checkout, weights


@pytest.mark.parametrize(("device", "failure", "expected"), [
    ("auto", "device", "--device cpu"),
    ("cuda", "device", "--device cpu"),
    ("cpu", "mock", "--mock-solve"),
    ("cpu", "omitted", "--weights"),
    ("cpu", "missing", "--weights"),
    ("cpu", "checkout", "checkout"),
    ("cpu", "submitted-code", "outside"),
    ("cpu", "submitted-weights", "outside"),
    ("cpu", "dependency", "warp"),
])
def test_invalid_cpu_request_fails_before_solving(local_inputs, monkeypatch, device, failure, expected):
    inbox, out, checkout, weights = local_inputs
    if failure == "checkout":
        checkout = weights.parent
    if failure == "submitted-code":
        checkout = checkout.rename(inbox / "source")
    if failure == "submitted-weights":
        weights = weights.rename(inbox / "weights.pt")
    if failure == "missing":
        weights = weights.with_name("absent.pt")
    if failure == "dependency":
        monkeypatch.setattr(local_runner, "_check_missing_packages", lambda pkgs: ["warp"] if "warp" in pkgs else [])
    args = ["--job-dir", str(inbox), "--outbox-dir", str(out), "--device", device,
            "--experimental-cpu-checkout", str(checkout)]
    if failure != "omitted":
        args += ["--weights", str(weights)]
    if failure == "mock":
        args.append("--mock-solve")
    assert local_runner.main(args) == 1
    status = _json(out / "status.json")
    assert (status["state"], status["stage"]) == ("failed", "preflight")
    assert expected in status["error"]
    assert not (out / "done.flag").exists()


def test_cpu_dispatch_never_implies_mock_or_cuda(local_inputs, monkeypatch):
    from nedo_hybrid import runner

    inbox, out, checkout, weights = local_inputs
    calls = []

    def solve(**kwargs):
        calls.append(kwargs)
        runner._write_status(out, "job", "done")
        return {"state": "done"}

    monkeypatch.setitem(sys.modules, "torch", object())  # No torch.cuda probe on this route.
    monkeypatch.setattr(runner, "run_job_dir", solve)
    original_status = runner._write_status
    assert local_runner.run_local_job(inbox, out, device="cpu", weights_path=weights,
                                      experimental_cpu_checkout=checkout) == 0
    assert len(calls) == 1
    assert calls[0]["mock_solve"] is False
    assert calls[0]["experimental_cpu_checkout"] == checkout.resolve()
    assert calls[0]["weights_path"] == weights.resolve()
    assert "experimental" in _json(out / "status.json")["device_name"]
    assert runner._write_status is original_status


@pytest.mark.parametrize(("device", "mock"), [("cpu", True), ("auto", False), ("cuda", False)])
def test_existing_routes_do_not_opt_into_cpu_from_environment(local_inputs, monkeypatch, device, mock):
    from nedo_hybrid import runner

    inbox, out, checkout, weights = local_inputs
    monkeypatch.setenv("NEDO_CPU_ROOT", str(checkout))
    monkeypatch.setenv("NEDO_CPU_WEIGHTS", str(weights))
    if not mock:
        cuda = SimpleNamespace(is_available=lambda: True, get_device_name=lambda _: "Test GPU")
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
        monkeypatch.setattr(local_runner.importlib.util, "find_spec", lambda _: object())
        monkeypatch.setattr(local_runner, "_discover_local_weights", lambda _: weights)
    calls = []

    def solve(**kwargs):
        calls.append(kwargs)
        return {"state": "done"}

    monkeypatch.setattr(runner, "run_job_dir", solve)
    assert local_runner.run_local_job(inbox, out, device=device, mock_solve=mock) == 0
    assert len(calls) == 1
    assert calls[0]["mock_solve"] is mock
    assert calls[0]["experimental_cpu_checkout"] is None
    assert calls[0]["weights_path"] == (None if mock else weights)


def test_early_cancel_skips_cpu_preflight(local_inputs):
    inbox, out, checkout, _ = local_inputs
    (inbox / "cancel.flag").touch()
    assert local_runner.run_local_job(inbox, out, device="cpu", experimental_cpu_checkout=checkout) == 0
    assert _json(out / "status.json")["state"] == "cancelled"
    assert not (out / "done.flag").exists()


@pytest.mark.skipif(not all(os.getenv(k) for k in ("NEDO_CPU_ROOT", "NEDO_CPU_WEIGHTS")),
                    reason="Requires a trusted NeDO source checkout and trained weights")
def test_real_cpu_cli_two_cloths_one_cage(tmp_path):
    import numpy as np
    from nedo_hybrid.manifest import verify_manifest
    from nedo_hybrid.pc2 import read_pc2
    from test_staged_pin_release import _build_two_cloth_job

    inbox, out = tmp_path / "cpu", tmp_path / "out"
    _build_two_cloth_job(inbox, job_id="cpu", release_frames=(2, 4), num_frames=6, substeps=1)
    checkout = Path(os.environ["NEDO_CPU_ROOT"]).resolve()
    weights = Path(os.environ["NEDO_CPU_WEIGHTS"]).resolve()
    result = subprocess.run(
        [sys.executable, str(Path(local_runner.__file__).resolve()),
         "--job-dir", str(inbox), "--outbox-dir", str(out), "--device", "cpu",
         "--experimental-cpu-checkout", str(checkout), "--weights", str(weights)],
        capture_output=True, text=True, errors="replace", cwd=tmp_path, timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (out / "done.flag").is_file()
    verify_manifest(out)
    status = _json(out / "status.json")
    assert (status["state"], status["device"]) == ("done", "cpu")
    identity, metrics = _json(out / "run_identity.json"), _json(out / "metrics.json")
    assert identity["mode"] == metrics["mode"] == "cpu_nedo_experimental"
    assert identity["weights_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
    assert metrics["pin_release_frames"] == {"Cloth0": 2, "Cloth1": 4}
    assert len(metrics["outputs"]) == 3
    for filename in metrics["outputs"]:
        _, frames = read_pc2(out / filename)
        assert len(frames) == 6 and np.isfinite(frames).all()
