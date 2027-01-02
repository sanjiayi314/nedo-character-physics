"""Unit and regression tests for incremental chunked frame checkpoints in nedo_hybrid.runner."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nedo_hybrid import baseline, hybrid_solver as hs, runner
from nedo_hybrid.hybrid_model import Material, PhysicsConfig, TetMaterial
from nedo_hybrid.manifest import load_job_npz, save_job_npz, verify_manifest, write_manifest
from nedo_hybrid.runner import run_job_dir
from nedo_hybrid.tet_builder import evaluate_attachment_targets
from test_hybrid_model_cpu import _PureTorchLearnedOptimizer
from test_staged_pin_release import _build_two_cloth_job


def _install_cpu_runner_stub(monkeypatch, tmp_path: Path) -> Path:
    """Install minimal CPU stubs for CUDA-only upstream nedo modules and return stub weights path."""
    class Base:
        def __init__(self, model, network, body_faces, *, config, prescribe_pins):
            self.model = model
            self.network = network
            self.pin_indices = model.pinned.nonzero().flatten()
            self.has_pins = bool(len(self.pin_indices))
            self.dat = self.body_query = self.detector = None
            self._fused_cache = None
            self.iteration_graph = None
            self.energy = SimpleNamespace(has_cloth_elasticity=False)
            self.inference_network()

        def prepare(self, state, control):
            pass

        def step_many(self, state, controls, *, compute_last_energy=False):
            for ctrl in controls:
                dx, state.history = self.inference_network()(
                    gradient=state.positions[None],
                    history=state.history,
                    pinned=self.model.pinned,
                )
                x = state.positions + dx[0]
                x[self.pin_indices] = ctrl.pin_targets
                state.previous_velocity = state.velocity
                state.velocity = (x - state.positions) / self.model.config.dt
                state.positions = x
                state.frame += 1
            return {}

    class Solver(hs.HybridSolver, Base):
        pass

    monkeypatch.setattr(hs, "_bind_upstream_solver", lambda cls: Solver)
    monkeypatch.setitem(sys.modules, "nedo.config", SimpleNamespace(
        Material=Material,
        PhysicsConfig=PhysicsConfig,
        TetMaterial=TetMaterial,
        SolverConfig=hs._CpuSolverConfig,
        resolve_device=lambda: torch.device("cpu"),
        load_checkpoint=lambda path: torch.load(path, weights_only=True),
        inference_weights=lambda w: w,
    ))
    monkeypatch.setitem(sys.modules, "nedo.nn.network", SimpleNamespace(
        LearnedOptimizer=_PureTorchLearnedOptimizer,
        MeshGraph=hs._CpuMeshGraph,
    ))
    monkeypatch.setitem(sys.modules, "nedo.scene", SimpleNamespace(
        attachment_targets=lambda *args: torch.from_numpy(
            evaluate_attachment_targets(*(a.numpy() for a in args))
        ),
    ))
    monkeypatch.setitem(sys.modules, "nedo.state", SimpleNamespace(
        State=hs._CpuState,
        History=hs._CpuHistory,
        Control=lambda a, b, p, t: SimpleNamespace(
            body_current=a, body_next=b, pin_targets=p, attachment_targets=t
        ),
    ))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        net = _PureTorchLearnedOptimizer().eval()
    weights = tmp_path / "stub_weights.pt"
    torch.save({"config": {"network": {}}, "network": net.state_dict()}, weights)
    return weights


def _build_job(inbox: Path, job_id: str, num_frames: int) -> None:
    _build_two_cloth_job(
        inbox,
        job_id=job_id,
        release_frames=None,
        num_frames=num_frames,
        substeps=1,
        pre_roll_seconds=0.0,
    )
    config, arrays = load_job_npz(inbox / "job.npz")
    config["solver"].update(normalization_mode="per_cage", fixed_baseline=True)
    save_job_npz(inbox / "job.npz", arrays, config)
    write_manifest(inbox, ["job.npz"], job_id=job_id, version=1)


def test_chunked_checkpoint_multi_pause_resume_matches_continuous_and_appends_only(monkeypatch, tmp_path: Path):
    """Multi-chunk save, pause_after, orphan tolerance, append-only resume, and cleanup."""
    weights = _install_cpu_runner_stub(monkeypatch, tmp_path)
    inbox = tmp_path / "inbox" / "chunked_job"
    _build_job(inbox, job_id="chunked_job", num_frames=25)

    continuous_out = tmp_path / "continuous"
    resumed_out = tmp_path / "resumed"
    ckpt_dir = tmp_path / "checkpoints"

    saved_chunk_paths: list[str] = []
    real_atomic_save = runner._atomic_save_npy

    def spy_atomic_save(path: Path, array: np.ndarray) -> None:
        saved_chunk_paths.append(path.name)
        real_atomic_save(path, array)

    monkeypatch.setattr(runner, "_atomic_save_npy", spy_atomic_save)

    # Continuous solve without checkpointing as reference.
    assert run_job_dir(inbox, continuous_out, weights_path=weights, mock_solve=False)["state"] == "done"
    verify_manifest(continuous_out)

    # Pause 1 at frame 6 (before first stride=10).
    saved_chunk_paths.clear()
    res1 = run_job_dir(
        inbox, resumed_out, weights_path=weights, mock_solve=False,
        checkpoint_dir=ckpt_dir, pause_after=6,
    )
    assert res1["state"] == "paused"
    assert not (resumed_out / "done.flag").exists()
    assert not (ckpt_dir / "chunked_job_frames.npy").exists()
    assert saved_chunk_paths == ["chunk_000000_000006.npy"]

    state_path = ckpt_dir / "chunked_job_state.pt"
    chunks_dir = ckpt_dir / "chunked_job_frames_chunks"
    raw1 = torch.load(state_path, map_location="cpu", weights_only=True)
    assert raw1["schema_version"] == 1
    assert raw1["frame_index"] == 6
    meta1 = raw1["metadata"]
    assert meta1["frames_format"] == "chunked_v1"
    assert meta1["frames_shape"][0] == 25
    assert [(c["start"], c["end"], c["filename"]) for c in meta1["frames_chunks"]] == [
        (0, 6, "chunk_000000_000006.npy"),
    ]
    chunk0_bytes = (chunks_dir / "chunk_000000_000006.npy").read_bytes()

    # Drop an unreferenced orphan chunk file (simulating crash between chunk save and state.pt save).
    orphan_path = chunks_dir / "chunk_000006_000010_orphan.npy"
    orphan_path.write_bytes(b"not a valid npy file")

    # Pause 2 at frame 14 (crosses ckpt_stride=10 and pauses at 14).
    saved_chunk_paths.clear()
    res2 = run_job_dir(
        inbox, resumed_out, weights_path=weights, mock_solve=False,
        checkpoint_dir=ckpt_dir, pause_after=14,
    )
    assert res2["state"] == "paused"
    # Earlier chunk [0, 6) must NOT be rewritten.
    assert saved_chunk_paths == ["chunk_000006_000010.npy", "chunk_000010_000014.npy"]
    assert (chunks_dir / "chunk_000000_000006.npy").read_bytes() == chunk0_bytes

    raw2 = torch.load(state_path, map_location="cpu", weights_only=True)
    assert raw2["frame_index"] == 14
    assert [(c["start"], c["end"], c["filename"]) for c in raw2["metadata"]["frames_chunks"]] == [
        (0, 6, "chunk_000000_000006.npy"),
        (6, 10, "chunk_000006_000010.npy"),
        (10, 14, "chunk_000010_000014.npy"),
    ]

    # Resume to completion (frames 14..25 -> chunks [14, 20) and [20, 25)).
    saved_chunk_paths.clear()
    res3 = run_job_dir(
        inbox, resumed_out, weights_path=weights, mock_solve=False,
        checkpoint_dir=ckpt_dir,
    )
    assert res3["state"] == "done"
    assert (resumed_out / "done.flag").is_file()
    verify_manifest(resumed_out)
    assert saved_chunk_paths == ["chunk_000014_000020.npy", "chunk_000020_000025.npy"]
    # Cleanup after done.flag removes state.pt and chunks directory.
    assert not state_path.exists()
    assert not chunks_dir.exists()

    # Outputs must be bit-for-bit identical to continuous solve.
    for pc2 in sorted(p.name for p in continuous_out.glob("*.pc2")):
        assert (resumed_out / pc2).read_bytes() == (continuous_out / pc2).read_bytes()


def test_chunked_checkpoint_rejects_corruption_deletion_and_tampering(monkeypatch, tmp_path: Path):
    """Corrupted, missing, or tampered chunk files/manifests must raise ValueError on resume."""
    weights = _install_cpu_runner_stub(monkeypatch, tmp_path)
    inbox = tmp_path / "inbox" / "tamper_job"
    _build_job(inbox, job_id="tamper_job", num_frames=16)

    outbox = tmp_path / "outbox"
    ckpt_dir = tmp_path / "checkpoints"
    assert run_job_dir(
        inbox, outbox, weights_path=weights, mock_solve=False,
        checkpoint_dir=ckpt_dir, pause_after=12,
    )["state"] == "paused"

    state_path = ckpt_dir / "tamper_job_state.pt"
    chunks_dir = ckpt_dir / "tamper_job_frames_chunks"
    good_state = state_path.read_bytes()
    chunk0_path = chunks_dir / "chunk_000000_000010.npy"
    chunk1_path = chunks_dir / "chunk_000010_000012.npy"
    good_chunk0 = chunk0_path.read_bytes()
    good_chunk1 = chunk1_path.read_bytes()

    def restore_good() -> None:
        state_path.write_bytes(good_state)
        chunk0_path.write_bytes(good_chunk0)
        chunk1_path.write_bytes(good_chunk1)

    # 1. Corrupted float data in a chunk file.
    arr = np.load(chunk0_path, allow_pickle=False)
    arr[0, 0, 0] += 1e-3
    np.save(chunk0_path, arr, allow_pickle=False)
    with pytest.raises(ValueError, match="Incompatible checkpoint.*SHA-256"):
        run_job_dir(inbox, outbox, weights_path=weights, mock_solve=False, checkpoint_dir=ckpt_dir)
    restore_good()

    # 2. Non-finite value in a chunk file (even with updated sha256).
    arr = np.load(chunk1_path, allow_pickle=False)
    arr[0, 0, 0] = np.nan
    np.save(chunk1_path, arr, allow_pickle=False)
    raw = torch.load(state_path, map_location="cpu", weights_only=True)
    raw["metadata"]["frames_chunks"][1]["sha256"] = baseline.array_digest(arr)
    torch.save(raw, state_path)
    with pytest.raises(ValueError, match="Incompatible checkpoint.*non-finite"):
        run_job_dir(inbox, outbox, weights_path=weights, mock_solve=False, checkpoint_dir=ckpt_dir)
    restore_good()

    # 3. Missing chunk file.
    chunk0_path.unlink()
    with pytest.raises(ValueError, match="Incompatible checkpoint.*Missing checkpoint chunk"):
        run_job_dir(inbox, outbox, weights_path=weights, mock_solve=False, checkpoint_dir=ckpt_dir)
    restore_good()

    # 4. Tampered chunk range: gap [0, 9), [10, 12).
    raw = torch.load(state_path, map_location="cpu", weights_only=True)
    raw["metadata"]["frames_chunks"][0]["end"] = 9
    torch.save(raw, state_path)
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        run_job_dir(inbox, outbox, weights_path=weights, mock_solve=False, checkpoint_dir=ckpt_dir)
    restore_good()

    # 5. Tampered chunk range: overlap [0, 10), [9, 12).
    raw = torch.load(state_path, map_location="cpu", weights_only=True)
    raw["metadata"]["frames_chunks"][1]["start"] = 9
    torch.save(raw, state_path)
    with pytest.raises(ValueError, match="Incompatible checkpoint.*not contiguous"):
        run_job_dir(inbox, outbox, weights_path=weights, mock_solve=False, checkpoint_dir=ckpt_dir)
    restore_good()

    # 6. Tampered chunk range: truncated manifest [0, 10) for frame_index=12.
    raw = torch.load(state_path, map_location="cpu", weights_only=True)
    raw["metadata"]["frames_chunks"] = raw["metadata"]["frames_chunks"][:1]
    torch.save(raw, state_path)
    with pytest.raises(ValueError, match="Incompatible checkpoint.*cover"):
        run_job_dir(inbox, outbox, weights_path=weights, mock_solve=False, checkpoint_dir=ckpt_dir)
    restore_good()

    # 7. Path traversal in chunk filename.
    raw = torch.load(state_path, map_location="cpu", weights_only=True)
    raw["metadata"]["frames_chunks"][0]["filename"] = "../tamper_job_state.pt"
    torch.save(raw, state_path)
    with pytest.raises(ValueError, match="Incompatible checkpoint.*Invalid checkpoint chunk filename"):
        run_job_dir(inbox, outbox, weights_path=weights, mock_solve=False, checkpoint_dir=ckpt_dir)
    restore_good()

    # 8. Unknown frames_format.
    raw = torch.load(state_path, map_location="cpu", weights_only=True)
    raw["metadata"]["frames_format"] = "chunked_v999"
    torch.save(raw, state_path)
    with pytest.raises(ValueError, match="Incompatible checkpoint.*Unsupported checkpoint frames_format"):
        run_job_dir(inbox, outbox, weights_path=weights, mock_solve=False, checkpoint_dir=ckpt_dir)
    restore_good()

    # 9. Valid checkpoint still resumes cleanly after restoring.
    assert run_job_dir(
        inbox, outbox, weights_path=weights, mock_solve=False, checkpoint_dir=ckpt_dir
    )["state"] == "done"


def test_legacy_single_file_checkpoint_resumes_cleanly(monkeypatch, tmp_path: Path):
    """Legacy checkpoints ({job_id}_frames.npy + frames_sha256, no frames_format) resume cleanly."""
    weights = _install_cpu_runner_stub(monkeypatch, tmp_path)
    inbox = tmp_path / "inbox" / "legacy_job"
    _build_job(inbox, job_id="legacy_job", num_frames=22)

    continuous_out = tmp_path / "continuous"
    resumed_out = tmp_path / "resumed"
    ckpt_dir = tmp_path / "checkpoints"

    assert run_job_dir(inbox, continuous_out, weights_path=weights, mock_solve=False)["state"] == "done"

    # Pause at frame 6 using current runner, then convert the saved checkpoint into legacy format.
    assert run_job_dir(
        inbox, resumed_out, weights_path=weights, mock_solve=False,
        checkpoint_dir=ckpt_dir, pause_after=6,
    )["state"] == "paused"

    state_path = ckpt_dir / "legacy_job_state.pt"
    chunks_dir = ckpt_dir / "legacy_job_frames_chunks"
    legacy_frames_path = ckpt_dir / "legacy_job_frames.npy"

    raw = torch.load(state_path, map_location="cpu", weights_only=True)
    meta = raw["metadata"]
    full_shape = tuple(meta["frames_shape"])
    legacy_frames = np.zeros(full_shape, dtype=np.float32)
    for entry in meta["frames_chunks"]:
        chunk = np.load(chunks_dir / entry["filename"], allow_pickle=False)
        legacy_frames[entry["start"]:entry["end"]] = chunk

    np.save(legacy_frames_path, legacy_frames, allow_pickle=False)
    del meta["frames_format"]
    del meta["frames_shape"]
    del meta["frames_chunks"]
    meta["frames_sha256"] = baseline.array_digest(legacy_frames[:6])
    torch.save(raw, state_path)
    shutil.rmtree(chunks_dir)

    # Corrupted legacy frames must still be rejected.
    good_legacy = legacy_frames_path.read_bytes()
    bad_frames = legacy_frames.copy()
    bad_frames[0, 0, 0] += 0.1
    np.save(legacy_frames_path, bad_frames, allow_pickle=False)
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        run_job_dir(inbox, resumed_out, weights_path=weights, mock_solve=False, checkpoint_dir=ckpt_dir)
    legacy_frames_path.write_bytes(good_legacy)

    # Resume legacy checkpoint, pause again at frame 14 (transitions cleanly to chunked_v1),
    # then resume again to completion.
    assert run_job_dir(
        inbox, resumed_out, weights_path=weights, mock_solve=False,
        checkpoint_dir=ckpt_dir, pause_after=14,
    )["state"] == "paused"
    upgraded = torch.load(state_path, map_location="cpu", weights_only=True)
    assert upgraded["metadata"]["frames_format"] == "chunked_v1"
    assert upgraded["metadata"]["frames_chunks"][0]["start"] == 0
    assert upgraded["metadata"]["frames_chunks"][-1]["end"] == 14

    assert run_job_dir(
        inbox, resumed_out, weights_path=weights, mock_solve=False,
        checkpoint_dir=ckpt_dir,
    )["state"] == "done"

    for pc2 in sorted(p.name for p in continuous_out.glob("*.pc2")):
        assert (resumed_out / pc2).read_bytes() == (continuous_out / pc2).read_bytes()


def test_checkpoint_io_and_hash_bytes_scale_linearly_with_num_frames(monkeypatch, tmp_path: Path):
    """Regression test: total checkpoint write bytes and hashed bytes scale O(T) (300 vs 100 <= 3.5x)."""
    weights = _install_cpu_runner_stub(monkeypatch, tmp_path)

    real_atomic_save = runner._atomic_save_npy
    real_array_digest = baseline.array_digest

    def measure(num_frames: int) -> tuple[int, int]:
        inbox = tmp_path / f"inbox_{num_frames}" / f"scale_{num_frames}"
        outbox = tmp_path / f"outbox_{num_frames}"
        ckpt_dir = tmp_path / f"ckpt_{num_frames}"
        _build_job(inbox, job_id=f"scale_{num_frames}", num_frames=num_frames)

        written_bytes = 0
        hashed_bytes = 0

        def counting_save(path: Path, array: np.ndarray) -> None:
            nonlocal written_bytes
            written_bytes += int(array.nbytes)
            real_atomic_save(path, array)

        def counting_digest(*arrays):
            nonlocal hashed_bytes
            for a in arrays:
                arr = np.asarray(a)
                # Count frame-buffer digests (3D float32 arrays of shape (T_chunk, N_total, 3)).
                if arr.ndim == 3 and arr.dtype == np.float32 and arr.shape[-1] == 3:
                    hashed_bytes += int(arr.nbytes)
            return real_array_digest(*arrays)

        monkeypatch.setattr(runner, "_atomic_save_npy", counting_save)
        monkeypatch.setattr(baseline, "array_digest", counting_digest)

        res = run_job_dir(
            inbox, outbox, weights_path=weights, mock_solve=False,
            checkpoint_dir=ckpt_dir,
        )
        assert res["state"] == "done"
        return written_bytes, hashed_bytes

    written_100, hashed_100 = measure(100)
    written_300, hashed_300 = measure(300)

    assert written_100 > 0 and hashed_100 > 0
    write_ratio = written_300 / written_100
    hash_ratio = hashed_300 / hashed_100

    assert write_ratio <= 3.5, f"Checkpoint write bytes scaled super-linearly: {write_ratio:.2f}x"
    assert hash_ratio <= 3.5, f"Checkpoint hash bytes scaled super-linearly: {hash_ratio:.2f}x"
    # Verify exact 3.0x linear scaling for 300 vs 100 frames at ckpt_stride=10.
    assert write_ratio == pytest.approx(3.0, rel=1e-6)
    assert hash_ratio == pytest.approx(3.0, rel=1e-6)
