# SPDX-License-Identifier: Apache-2.0
"""Unit tests for auto-bypassing legacy checkpoint_dir on incompatible solver modes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nedo_hybrid import runner as nedo_runner
from nedo_hybrid.manifest import save_job_npz, write_manifest
from worker import folder_watcher, local_runner


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _create_job_bundle(
    job_dir: Path,
    job_id: str,
    *,
    ignored_self_pairs: np.ndarray | None = None,
    soft_pinch_recovery: bool | None = None,
    preroll_frames: int = 0,
) -> Path:
    """Create a valid, manifest-verified job bundle for checkpoint compatibility tests."""
    job_dir.mkdir(parents=True, exist_ok=True)
    body = np.zeros((2, 4, 3), dtype=np.float32)
    body_faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    cloth_verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.0, 0.2, 0.0],
            [0.5, 0.0, 0.0],
            [0.7, 0.0, 0.0],
            [0.5, 0.2, 0.0],
        ],
        dtype=np.float32,
    )
    cloth_faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    pin_mask = np.array([True, False, False, False, False, False], dtype=bool)
    inv_world = np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0)

    solver_cfg: dict[str, Any] = {
        "substeps": 1,
        "pre_roll_seconds": 0.0,
        "iterations": 5,
        "gravity": 9.81,
    }
    if soft_pinch_recovery is not None:
        solver_cfg["soft_pinch_recovery"] = soft_pinch_recovery

    cfg: dict[str, Any] = {
        "schema_version": 1,
        "job_id": job_id,
        "fps": 30.0,
        "frame_start": 1,
        "frame_end": 2,
        "num_frames": 2,
        "solver": solver_cfg,
        "body": {"object_name": "Body", "source_body_name": "Body"},
        "cloths": [
            {
                "index": 0,
                "name": "Cloth0",
                "output_pc2": "cloth_0.pc2",
                "density": 0.16,
                "stretch_scale": 0.9,
                "bending_ke": 1e-4,
                "num_vertices": 6,
                "num_faces": 2,
            }
        ],
        "softs": [],
    }
    if preroll_frames:
        cfg["preroll_frames"] = int(preroll_frames)
    if ignored_self_pairs is not None and len(ignored_self_pairs) > 0:
        cfg["initial_overlap_exemption"] = True
        cfg["initial_overlap_count"] = int(len(ignored_self_pairs))

    arrays: dict[str, np.ndarray] = {
        "body_frames": body,
        "body_faces": body_faces,
        "cloth_0_rest": cloth_verts,
        "cloth_0_frames": np.repeat(cloth_verts[None], 2, axis=0),
        "cloth_0_faces": cloth_faces,
        "cloth_0_pin_mask": pin_mask,
        "cloth_0_inv_world": inv_world,
    }
    if ignored_self_pairs is not None:
        arrays["ignored_self_pairs"] = np.asarray(ignored_self_pairs, dtype="<i4")

    save_job_npz(job_dir / "job.npz", arrays, cfg)
    write_manifest(job_dir, ["job.npz"], job_id=job_id, version=1)
    (job_dir / "ready.flag").write_text(f"{job_id}\n", encoding="utf-8")
    return job_dir


@pytest.mark.parametrize(
    ("case", "pairs", "pinch", "expected_reasons"),
    [
        ("overlap_only", np.array([[0, 0, 1]], dtype="<i4"), False, ["initial_overlap_exemption"]),
        ("pinch_only", None, True, ["soft_pinch_recovery"]),
        (
            "long_dance_both",
            np.array([[0, 0, 1]], dtype="<i4"),
            True,
            ["initial_overlap_exemption", "soft_pinch_recovery"],
        ),
    ],
)
def test_folder_watcher_bypasses_checkpoint_dir_for_incompatible_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: str,
    pairs: np.ndarray | None,
    pinch: bool,
    expected_reasons: list[str],
) -> None:
    sync_dir = tmp_path / "sync"
    ckpt_root = tmp_path / "checkpoints"
    job_id = f"job_{case}"
    inbox_job = _create_job_bundle(
        sync_dir / "inbox" / job_id,
        job_id,
        ignored_self_pairs=pairs,
        soft_pinch_recovery=pinch,
    )

    calls: list[dict[str, Any]] = []

    def fake_run_job_dir(inbox_dir, outbox_dir, **kwargs):
        calls.append({"inbox_dir": inbox_dir, "outbox_dir": outbox_dir, **kwargs})
        # Simulate runner overwriting status.json with its own terminal "done" payload.
        nedo_runner._write_status(
            Path(outbox_dir),
            job_id,
            "done",
            progress=1.0,
            message="Completed (0.05s)",
            frame=2,
            total_frames=2,
        )
        (Path(outbox_dir) / "done.flag").write_text(f"{job_id}\n", encoding="utf-8")
        return {"job_id": job_id, "state": "done"}

    monkeypatch.setattr(nedo_runner, "run_job_dir", fake_run_job_dir)
    watcher = folder_watcher.FolderWatcher(
        sync_dir=sync_dir,
        checkpoint_dir=ckpt_root,
        mock_solve=True,
    )
    watcher.ensure_dirs()
    outcome = watcher.process_job(job_id, inbox_job, once=True)

    assert outcome == "done"
    assert len(calls) == 1
    assert calls[0]["checkpoint_dir"] is None

    out_log = capsys.readouterr().out
    assert job_id in out_log
    assert "warning" in out_log.lower()
    for reason in expected_reasons:
        assert reason in out_log

    status = _read_json(sync_dir / "outbox" / job_id / "status.json")
    assert status["job_id"] == job_id
    assert status["state"] == "done"
    assert status["progress"] == 1.0
    assert status["checkpoint_bypassed"] is True
    assert status["checkpoint_bypass_reasons"] == expected_reasons
    assert "checkpoint_dir=None" in status["message"]
    for reason in expected_reasons:
        assert reason in status["message"]


@pytest.mark.parametrize(
    ("case", "pairs", "pinch", "preroll"),
    [
        ("standard", None, False, 0),
        ("preroll_only", None, False, 15),
        ("empty_overlap_table", np.empty((0, 3), dtype="<i4"), False, 0),
    ],
)
def test_folder_watcher_preserves_checkpoint_dir_for_standard_jobs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: str,
    pairs: np.ndarray | None,
    pinch: bool,
    preroll: int,
) -> None:
    sync_dir = tmp_path / "sync"
    ckpt_root = tmp_path / "checkpoints"
    job_id = f"job_{case}"
    inbox_job = _create_job_bundle(
        sync_dir / "inbox" / job_id,
        job_id,
        ignored_self_pairs=pairs,
        soft_pinch_recovery=pinch,
        preroll_frames=preroll,
    )

    calls: list[dict[str, Any]] = []

    def fake_run_job_dir(inbox_dir, outbox_dir, **kwargs):
        calls.append({"inbox_dir": inbox_dir, "outbox_dir": outbox_dir, **kwargs})
        nedo_runner._write_status(Path(outbox_dir), job_id, "done", progress=1.0, message="Completed")
        (Path(outbox_dir) / "done.flag").write_text(f"{job_id}\n", encoding="utf-8")
        return {"job_id": job_id, "state": "done"}

    monkeypatch.setattr(nedo_runner, "run_job_dir", fake_run_job_dir)
    watcher = folder_watcher.FolderWatcher(
        sync_dir=sync_dir,
        checkpoint_dir=ckpt_root,
        mock_solve=True,
    )
    watcher.ensure_dirs()
    outcome = watcher.process_job(job_id, inbox_job, once=True)

    assert outcome == "done"
    assert len(calls) == 1
    assert calls[0]["checkpoint_dir"] == (ckpt_root.resolve() / job_id)

    out_log = capsys.readouterr().out
    assert "checkpoint_dir=None" not in out_log

    status = _read_json(sync_dir / "outbox" / job_id / "status.json")
    assert status["state"] == "done"
    assert "checkpoint_bypassed" not in status


@pytest.mark.parametrize("ckpt_file", ["job_existing_state.pt", "job_existing_frames.npy", "job_existing_mesh_cache.npz"])
def test_folder_watcher_fails_safely_when_historical_checkpoint_exists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ckpt_file: str,
) -> None:
    sync_dir = tmp_path / "sync"
    ckpt_root = tmp_path / "checkpoints"
    job_id = "job_existing"
    inbox_job = _create_job_bundle(
        sync_dir / "inbox" / job_id,
        job_id,
        soft_pinch_recovery=True,
    )
    job_ckpt_dir = ckpt_root / job_id
    job_ckpt_dir.mkdir(parents=True, exist_ok=True)
    (job_ckpt_dir / ckpt_file).write_bytes(b"historical-checkpoint")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("run_job_dir must not be called when existing checkpoints conflict")

    monkeypatch.setattr(nedo_runner, "run_job_dir", fail_if_called)
    watcher = folder_watcher.FolderWatcher(
        sync_dir=sync_dir,
        checkpoint_dir=ckpt_root,
        mock_solve=True,
    )
    watcher.ensure_dirs()
    outcome = watcher.process_job(job_id, inbox_job, once=True)

    assert outcome == "failed"
    status = _read_json(sync_dir / "outbox" / job_id / "status.json")
    assert status["state"] == "failed"
    assert "--checkpoint-dir" in status["error"]
    assert ckpt_file in status["error"]
    assert "soft_pinch_recovery" in status["error"]
    assert not (sync_dir / "outbox" / job_id / "done.flag").exists()


def test_local_runner_bypasses_incompatible_job_and_preserves_stdout_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    job_id = "local_dance"
    inbox = _create_job_bundle(
        tmp_path / "inbox" / job_id,
        job_id,
        ignored_self_pairs=np.array([[0, 0, 1]], dtype="<i4"),
        soft_pinch_recovery=True,
    )
    outbox = tmp_path / "outbox" / job_id
    ckpt_dir = tmp_path / "shared_checkpoints"
    ckpt_dir.mkdir()
    # Another job's checkpoint in a shared batch directory must not block a new job.
    (ckpt_dir / "other_job_state.pt").write_bytes(b"other-job-ckpt")

    calls: list[dict[str, Any]] = []

    def fake_run_job_dir(**kwargs):
        calls.append(kwargs)
        nedo_runner._write_status(
            outbox,
            job_id,
            "done",
            progress=1.0,
            message="Completed (0.04s)",
            frame=2,
            total_frames=2,
        )
        return {"job_id": job_id, "state": "done", "outputs": ["cloth_0.pc2"]}

    monkeypatch.setattr(local_runner, "_install_signal_handlers", lambda: None)
    monkeypatch.setattr(nedo_runner, "run_job_dir", fake_run_job_dir)

    rc = local_runner.main([
        "--job-dir", str(inbox),
        "--outbox-dir", str(outbox),
        "--device", "cpu",
        "--mock-solve",
        "--checkpoint-dir", str(ckpt_dir),
    ])

    assert rc == 0
    assert len(calls) == 1
    assert calls[0]["checkpoint_dir"] is None

    captured = capsys.readouterr()
    stdout_payload = json.loads(captured.out)
    assert stdout_payload["job_id"] == job_id
    assert stdout_payload["state"] == "done"

    assert "WARNING" in captured.err
    assert job_id in captured.err
    assert "initial_overlap_exemption" in captured.err
    assert "soft_pinch_recovery" in captured.err

    status = _read_json(outbox / "status.json")
    assert status["state"] == "done"
    assert status["checkpoint_bypassed"] is True
    assert status["checkpoint_bypass_reasons"] == ["initial_overlap_exemption", "soft_pinch_recovery"]
    assert "checkpoint_dir=None" in status["message"]


def test_local_runner_fails_safely_when_job_checkpoint_exists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_id = "local_resume_conflict"
    inbox = _create_job_bundle(
        tmp_path / "inbox" / job_id,
        job_id,
        ignored_self_pairs=np.array([[0, 0, 1]], dtype="<i4"),
    )
    outbox = tmp_path / "outbox" / job_id
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    (ckpt_dir / f"{job_id}_state.pt").write_bytes(b"existing-state")

    def fail_if_called(**kwargs):
        raise AssertionError("run_job_dir must not be called when historical checkpoints exist")

    monkeypatch.setattr(local_runner, "_install_signal_handlers", lambda: None)
    monkeypatch.setattr(nedo_runner, "run_job_dir", fail_if_called)

    rc = local_runner.main([
        "--job-dir", str(inbox),
        "--outbox-dir", str(outbox),
        "--device", "cpu",
        "--mock-solve",
        "--checkpoint-dir", str(ckpt_dir),
    ])

    assert rc == 1
    status = _read_json(outbox / "status.json")
    assert status["state"] == "failed"
    assert "--checkpoint-dir" in status["error"]
    assert f"{job_id}_state.pt" in status["error"]
    assert "initial_overlap_exemption" in status["error"]
    assert not (outbox / "done.flag").exists()


def test_local_runner_preserves_checkpoint_dir_for_standard_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_id = "local_standard"
    inbox = _create_job_bundle(
        tmp_path / "inbox" / job_id,
        job_id,
        soft_pinch_recovery=False,
        preroll_frames=10,
    )
    outbox = tmp_path / "outbox" / job_id
    ckpt_dir = tmp_path / "checkpoints"

    calls: list[dict[str, Any]] = []

    def fake_run_job_dir(**kwargs):
        calls.append(kwargs)
        nedo_runner._write_status(outbox, job_id, "done", progress=1.0, message="Completed")
        return {"job_id": job_id, "state": "done", "outputs": ["cloth_0.pc2"]}

    monkeypatch.setattr(local_runner, "_install_signal_handlers", lambda: None)
    monkeypatch.setattr(nedo_runner, "run_job_dir", fake_run_job_dir)

    rc = local_runner.run_local_job(
        inbox,
        outbox,
        device="cpu",
        mock_solve=True,
        checkpoint_dir=ckpt_dir,
    )

    assert rc == 0
    assert len(calls) == 1
    assert calls[0]["checkpoint_dir"] == ckpt_dir.resolve()
    status = _read_json(outbox / "status.json")
    assert status["state"] == "done"
    assert "checkpoint_bypassed" not in status


@pytest.mark.parametrize(
    ("pairs", "pinch"),
    [
        (np.array([[0, 0, 1]], dtype="<i4"), False),
        (None, True),
    ],
)
def test_direct_run_job_dir_error_mentions_omitting_checkpoint_dir(
    tmp_path: Path,
    pairs: np.ndarray | None,
    pinch: bool,
) -> None:
    job_id = "direct_runner_job"
    inbox = _create_job_bundle(
        tmp_path / "inbox" / job_id,
        job_id,
        ignored_self_pairs=pairs,
        soft_pinch_recovery=pinch,
    )
    outbox = tmp_path / "outbox" / job_id
    ckpt_dir = tmp_path / "checkpoints"

    with pytest.raises(ValueError, match=r"Checkpoint/resume unsupported.*--checkpoint-dir"):
        nedo_runner.run_job_dir(
            inbox,
            outbox,
            mock_solve=False,
            checkpoint_dir=ckpt_dir,
        )
    assert not (outbox / "done.flag").exists()
