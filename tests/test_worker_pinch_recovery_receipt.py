# SPDX-License-Identifier: Apache-2.0
"""Regression tests for propagating failure pinch_recovery_receipt across non-OpenCL workers."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nedo_hybrid import runner as nedo_runner
from nedo_hybrid.pinch_recovery import PinchRecoveryError
from test_gpudock_bridge import _create_minimal_inbox_job, _make_fake_gpudock
from worker import folder_watcher, gpudock_bridge as bridge, local_runner


REPO_ROOT = Path(__file__).resolve().parent.parent
BLENDER_PKG_DIR = REPO_ROOT / "blender_nedo"


class _DictSubclass(dict):
    """Non-exact dict subclass to verify strict `type(...) is dict` parity with opencl_runner."""


def _sample_fused_receipt() -> dict[str, object]:
    entry = {
        "frame": 11,
        "substep": 2,
        "reduced_pair_count": 3,
        "max_residual_penetration_mm": 0.18,
        "max_affected_residual_penetration_mm": 0.18,
        "max_other_cloth_residual_penetration_mm": 0.0,
        "max_step_displacement_mm": 0.04,
    }
    return {
        "frames": [11],
        "entries": [entry],
        "max_residual_penetration_mm": 0.18,
        "global_fuse": True,
        "policy": "soft_pinch_recovery_v1",
    }


def _read_status(outbox_dir: Path) -> dict[str, object]:
    return json.loads((outbox_dir / "status.json").read_text(encoding="utf-8"))


@pytest.fixture
def importer_mod(monkeypatch):
    """Load blender_nedo.importer with an isolated stubbed bpy environment."""
    pkg = types.ModuleType("_nedo_worker_receipt_test_pkg")
    pkg.__path__ = [str(BLENDER_PKG_DIR)]
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)

    bpy_mod = MagicMock(name="bpy")
    bpy_mod.types = SimpleNamespace(
        **{
            name: type(name, (), {})
            for name in ("Operator", "PropertyGroup", "AddonPreferences", "UIList", "Panel", "Scene", "Object", "Mesh")
        }
    )
    bpy_mod.app.background = True
    monkeypatch.setitem(sys.modules, "bpy", bpy_mod)
    for mod_name in ("bpy.props", "bmesh", "mathutils", "mathutils.bvhtree", "gpu"):
        monkeypatch.setitem(sys.modules, mod_name, MagicMock(name=mod_name))

    try:
        yield importlib.import_module(f"{pkg.__name__}.importer")
    finally:
        for name in list(sys.modules):
            if name.startswith(pkg.__name__ + "."):
                sys.modules.pop(name, None)


@pytest.mark.parametrize("bad_value", ["not-a-dict", ["list"], 42, True, _DictSubclass(frames=[1])])
def test_status_writers_defensively_ignore_non_dict_receipts(tmp_path: Path, bad_value: object) -> None:
    local_out = tmp_path / "local"
    local_out.mkdir()
    local_runner.write_local_status(
        local_out, "job_bad", "failed", error="boom", pinch_recovery_receipt=bad_value  # type: ignore[arg-type]
    )
    assert "pinch_recovery_receipt" not in _read_status(local_out)

    watcher_out = tmp_path / "watcher"
    watcher_out.mkdir()
    folder_watcher.write_status(
        watcher_out, "job_bad", "failed", error="boom", pinch_recovery_receipt=bad_value  # type: ignore[arg-type]
    )
    assert "pinch_recovery_receipt" not in _read_status(watcher_out)

    bridge_out = tmp_path / "bridge"
    bridge_out.mkdir()
    bridge.write_bridge_status(
        bridge_out, "job_bad", "failed", error="boom", pinch_recovery_receipt=bad_value  # type: ignore[arg-type]
    )
    assert "pinch_recovery_receipt" not in _read_status(bridge_out)


def test_local_runner_preserves_pinch_recovery_receipt_and_omits_on_plain_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, importer_mod
) -> None:
    receipt = _sample_fused_receipt()
    job_id = "job_local_pinch_01"
    inbox = tmp_path / "inbox" / job_id
    outbox = tmp_path / "outbox" / job_id
    inbox.mkdir(parents=True)

    monkeypatch.setattr(local_runner, "_install_signal_handlers", lambda: None)
    observed_wrapped_status: dict[str, object] = {}

    def _fake_run_job_dir(**kwargs):
        # Verify _wrapped_write_status forwards pinch_recovery_receipt instead of swallowing in **_extra.
        nedo_runner._write_status(
            kwargs["outbox_job_dir"],
            job_id,
            "failed",
            progress=0.0,
            message="PinchRecoveryError: global fuse",
            error="PinchRecoveryError: global fuse",
            pinch_recovery_receipt=receipt,
        )
        observed_wrapped_status.update(_read_status(kwargs["outbox_job_dir"]))
        raise PinchRecoveryError("global fuse triggered", receipt=receipt)

    monkeypatch.setattr(nedo_runner, "run_job_dir", _fake_run_job_dir)
    rc = local_runner.run_local_job(inbox, outbox, device="cpu", mock_solve=True)
    assert rc == 1
    assert observed_wrapped_status.get("pinch_recovery_receipt") == receipt

    final_status = _read_status(outbox)
    assert final_status["state"] == "failed"
    assert final_status["job_id"] == job_id
    assert final_status["pinch_recovery_receipt"] == receipt

    settings = SimpleNamespace(active_job_id=job_id, pinch_recovery_json="")
    importer_mod.reported_pinch_failure(settings, final_status)
    assert importer_mod.current_pinch_recovery(settings) == receipt

    # Plain error without receipt must not write pinch_recovery_receipt.
    plain_outbox = tmp_path / "outbox_plain" / job_id

    def _fake_plain_error(**_kwargs):
        raise RuntimeError("generic failure")

    monkeypatch.setattr(nedo_runner, "run_job_dir", _fake_plain_error)
    assert local_runner.run_local_job(inbox, plain_outbox, device="cpu", mock_solve=True) == 1
    plain_status = _read_status(plain_outbox)
    assert plain_status["state"] == "failed"
    assert "pinch_recovery_receipt" not in plain_status

    # Non-dict receipt attached to exception must be defensively ignored.
    bad_outbox = tmp_path / "outbox_bad" / job_id

    def _fake_bad_receipt_error(**_kwargs):
        err = RuntimeError("corrupt receipt")
        err.pinch_recovery_receipt = "not-a-dict"  # type: ignore[attr-defined]
        raise err

    monkeypatch.setattr(nedo_runner, "run_job_dir", _fake_bad_receipt_error)
    assert local_runner.run_local_job(inbox, bad_outbox, device="cpu", mock_solve=True) == 1
    bad_status = _read_status(bad_outbox)
    assert bad_status["state"] == "failed"
    assert "pinch_recovery_receipt" not in bad_status


def test_folder_watcher_preserves_pinch_recovery_receipt_and_omits_on_plain_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, importer_mod
) -> None:
    receipt = _sample_fused_receipt()
    job_id = "job_watcher_pinch_01"
    inbox, outbox = _create_minimal_inbox_job(tmp_path, job_id=job_id)
    watcher = folder_watcher.FolderWatcher(sync_dir=tmp_path, mock_solve=True)

    def _fake_run_job_dir(inbox_job_dir, outbox_job_dir, **_kwargs):
        nedo_runner._write_status(
            outbox_job_dir,
            job_id,
            "failed",
            progress=0.0,
            message="PinchRecoveryError: global fuse",
            error="PinchRecoveryError: global fuse",
            pinch_recovery_receipt=receipt,
        )
        raise PinchRecoveryError("global fuse triggered", receipt=receipt)

    monkeypatch.setattr(nedo_runner, "run_job_dir", _fake_run_job_dir)
    assert watcher.process_job(job_id, inbox) == "failed"

    final_status = _read_status(outbox)
    assert final_status["state"] == "failed"
    assert final_status["job_id"] == job_id
    assert final_status["pinch_recovery_receipt"] == receipt

    settings = SimpleNamespace(active_job_id=job_id, pinch_recovery_json="")
    importer_mod.reported_pinch_failure(settings, final_status)
    assert importer_mod.current_pinch_recovery(settings) == receipt

    # Plain error without receipt must not write pinch_recovery_receipt.
    plain_job_id = "job_watcher_plain_01"
    plain_inbox, plain_outbox = _create_minimal_inbox_job(tmp_path, job_id=plain_job_id)

    def _fake_plain_error(*_args, **_kwargs):
        raise RuntimeError("plain solver error")

    monkeypatch.setattr(nedo_runner, "run_job_dir", _fake_plain_error)
    assert watcher.process_job(plain_job_id, plain_inbox) == "failed"
    plain_status = _read_status(plain_outbox)
    assert plain_status["state"] == "failed"
    assert "pinch_recovery_receipt" not in plain_status

    # Non-dict receipt on exception must be defensively ignored.
    bad_job_id = "job_watcher_bad_01"
    bad_inbox, bad_outbox = _create_minimal_inbox_job(tmp_path, job_id=bad_job_id)

    def _fake_bad_receipt_error(*_args, **_kwargs):
        err = RuntimeError("bad receipt type")
        err.pinch_recovery_receipt = ["invalid"]  # type: ignore[attr-defined]
        raise err

    monkeypatch.setattr(nedo_runner, "run_job_dir", _fake_bad_receipt_error)
    assert watcher.process_job(bad_job_id, bad_inbox) == "failed"
    bad_status = _read_status(bad_outbox)
    assert bad_status["state"] == "failed"
    assert "pinch_recovery_receipt" not in bad_status


def test_gpudock_bridge_preserves_remote_pinch_recovery_receipt_across_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, importer_mod
) -> None:
    receipt = _sample_fused_receipt()
    job_id = "job_gpudock_pinch_01"
    inbox, outbox = _create_minimal_inbox_job(tmp_path, job_id=job_id)

    remote_status_payload = {
        "job_id": job_id,
        "state": "failed",
        "progress": 0.0,
        "message": "PinchRecoveryError: global fuse triggered",
        "error": "PinchRecoveryError: global fuse triggered",
        "frame": 11,
        "total_frames": 20,
        "pinch_recovery_receipt": receipt,
    }

    def _on_solve_execute(_kernel, _py_code, on_output, _idle, _timeout):
        on_output("stdout", "__NEDO_STATUS__:" + json.dumps(remote_status_payload, separators=(",", ":")) + "\n")
        on_output("stdout", "__NEDO_REMOTE_FAILED__:PinchRecoveryError: global fuse triggered\n")
        return SimpleNamespace(ok=False, error_text=lambda: "SystemExit: 1")

    gd, events = _make_fake_gpudock(tmp_path, job_id, on_solve_execute=_on_solve_execute)
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd)

    rc = bridge.run_solve_bridge(
        inbox_dir=inbox,
        outbox_dir=outbox,
        repo_dir=REPO_ROOT,
        gpu_order="L4",
    )
    assert rc == 1
    assert events["deleted"] == events["created"] and len(events["deleted"]) == 1
    assert json.loads((outbox / "runtime.json").read_text(encoding="utf-8"))["released"] is True

    final_status = _read_status(outbox)
    assert final_status["state"] == "failed"
    assert final_status["job_id"] == job_id
    assert "Colab GPU released" in str(final_status["message"])
    assert final_status["pinch_recovery_receipt"] == receipt
    assert not (outbox / "done.flag").exists()

    settings = SimpleNamespace(active_job_id=job_id, pinch_recovery_json="")
    importer_mod.reported_pinch_failure(settings, final_status)
    assert importer_mod.current_pinch_recovery(settings) == receipt


def test_gpudock_bridge_omits_receipt_on_plain_or_non_dict_remote_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for suffix, extra_payload in (("plain", {}), ("bad_receipt", {"pinch_recovery_receipt": "not-a-dict"})):
        job_id = f"job_gpudock_{suffix}_01"
        sub = tmp_path / suffix
        inbox, outbox = _create_minimal_inbox_job(sub, job_id=job_id)

        remote_status_payload = {
            "job_id": job_id,
            "state": "failed",
            "progress": 0.0,
            "message": "RuntimeError: remote boom",
            "error": "RuntimeError: remote boom",
            **extra_payload,
        }

        def _on_solve_execute(_kernel, _py_code, on_output, _idle, _timeout, payload=remote_status_payload):
            on_output("stdout", "__NEDO_STATUS__:" + json.dumps(payload, separators=(",", ":")) + "\n")
            on_output("stdout", "__NEDO_REMOTE_FAILED__:RuntimeError: remote boom\n")
            return SimpleNamespace(ok=False, error_text=lambda: "SystemExit: 1")

        gd, events = _make_fake_gpudock(sub, job_id, on_solve_execute=_on_solve_execute)
        monkeypatch.setattr(bridge, "_load_gpudock_core", lambda gd=gd: gd)

        rc = bridge.run_solve_bridge(
            inbox_dir=inbox,
            outbox_dir=outbox,
            repo_dir=REPO_ROOT,
            gpu_order="L4",
        )
        assert rc == 1
        assert events["deleted"] == events["created"] and len(events["deleted"]) == 1
        final_status = _read_status(outbox)
        assert final_status["state"] == "failed"
        assert "Colab GPU released" in str(final_status["message"])
        assert "pinch_recovery_receipt" not in final_status
