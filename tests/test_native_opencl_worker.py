# SPDX-License-Identifier: Apache-2.0
"""Native OpenCL worker protocol tests. All hardware/backend work is stubbed."""
from pathlib import Path
from types import ModuleType, SimpleNamespace
import builtins
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "worker" / "opencl_runner.py"
NONCE = "ab" * 32
BAD_SHA = "cd" * 32
JOB = "10" * 16


def _sha(path, *, lf=False):
    data = path.read_bytes()
    return hashlib.sha256(data.replace(b"\r\n", b"\n") if lf else data).hexdigest()


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _json(path):
    return json.loads(path.read_bytes())


def _save(path, data):
    return _write(path, json.dumps(data, sort_keys=True).encode("utf-8"))


def _load_module(path, name, monkeypatch):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, m)
    spec.loader.exec_module(m)
    assert Path(m.__file__).resolve() == path
    return m


def _never(*args, **kwargs):
    pytest.fail("Unexpected hardware, CPU inference or legacy backend call")


def _platform(**overrides):
    settings = dict(platform="win32", version_info=(3, 12, 5),
                    getwindowsversion=lambda: SimpleNamespace(build=19045),
                    flags=SimpleNamespace(isolated=True, no_site=True), dont_write_bytecode=True)
    return SimpleNamespace(**(settings | overrides))


@pytest.fixture
def worker(monkeypatch):
    m = _load_module(SOURCE, "_native_opencl_protocol_worker", monkeypatch)
    original_import = builtins.__import__
    denied = {"arena", "opencl_resident_fp32", "torch", "warp", "triton", "bpy", "winreg"}

    def guard(name, *a, **kw):
        if name.split(".", 1)[0] in denied:
            pytest.fail(f"CPU protocol test attempted to import {name}")
        return original_import(name, *a, **kw)

    # Restricted only for this test; no dependency/OS library is installed.
    monkeypatch.setattr(builtins, "__import__", guard)
    monkeypatch.setattr(m, "sys", _platform())
    monkeypatch.setattr(m.C, "WinDLL", _never, raising=False)
    monkeypatch.setattr(m.C, "CDLL", _never)
    monkeypatch.setattr(m, "physical", _never)
    monkeypatch.setattr(m, "host", _never)
    monkeypatch.setattr(m, "modules", _never)
    if os.name != "nt":
        # Simulate only the platform path precondition. Exercise actual file
        # existence, no redirection, config grammar, and hashing in worker.
        def local_path(path, *, directory=False):
            m.require(isinstance(path, str) and "\0" not in path, "Invalid runtime path")
            p = Path(path)
            m.require(p.is_absolute(), "A local absolute path is required")
            p = p.resolve(strict=True)
            m.require(p.is_dir() if directory else p.is_file(), "Invalid runtime path type")
            return p
        monkeypatch.setattr(m, "explicit", local_path)
    return m


@pytest.fixture
def local_config(worker, tmp_path, monkeypatch):
    # Tiny stand-ins only: no proprietary library/checkpoint is touched.
    upstream = (tmp_path / "external_upstream").resolve()
    upstream_paths = ("config.py", "nn/network.py")
    for n in upstream_paths:
        _write(upstream / "nedo" / n, b"# independent fixture\n")
    sources = (tmp_path / "packaged_runtime").resolve()
    rels = sorted(_json(ROOT / "amd_opencl/runtime/source_manifest.json")["files"])
    for rel in rels:
        _write(sources / rel, b"# protocol test data\n")
    metadata = _save(sources / "upstream_source.json", {
        "git_commit": worker.UPSTREAM,
        "files_sha256_lf": {n: _sha(upstream / "nedo" / n, lf=True) for n in upstream_paths},
    })
    # Package sources use the same exact inventory as production, independently hashed below.
    manifest = _save(sources / "source_manifest.json", {
        "schema": "nedo-opencl-runtime-sources-1",
        "files": {name: _sha(sources / name, lf=True) for name in rels},
    })
    monkeypatch.setattr(worker, "SOURCES", sources)
    monkeypatch.setattr(worker, "UPSTREAM_LOCK", _sha(metadata, lf=True))
    weights = _write(tmp_path / "external_checkpoint", b"pinned CPU test bytes")
    monkeypatch.setattr(worker, "WEIGHTS", _sha(weights))
    lut_dir = tmp_path / "external_tables"
    for name in worker.LUT:
        _write(lut_dir / name, ("fake table " + name).encode())
    monkeypatch.setattr(worker, "LUT", {n: _sha(lut_dir / n) for n in worker.LUT})
    warp_site = tmp_path / "external_packages"
    for name in worker.WARP_DLL:
        _write(warp_site / "warp/bin" / name, ("not a DLL: " + name).encode())
    monkeypatch.setattr(worker, "WARP_DLL", {n: _sha(warp_site / "warp/bin" / n) for n in worker.WARP_DLL})
    data = {
        "schema": "nedo-amd-opencl-config-1", "upstream_root": str(upstream),
        "weights": str(weights), "lut_dir": str(lut_dir), "warp_site": str(warp_site),
    }
    config = _save(tmp_path / "user_config.json", data)
    return SimpleNamespace(path=config, data=data, manifest=manifest, sources=sources, upstream=upstream,
                           weights=weights, lut_dir=lut_dir, warp_site=warp_site)


def _call(worker, monkeypatch, capsys, *argv):
    monkeypatch.setattr(sys, "argv", [str(SOURCE), *map(str, argv)])
    code = worker.main()
    out = capsys.readouterr().out.strip()
    return code, json.loads(out) if out else None


def test_explicit_config_only_binds_file_hashes_without_any_hardware(worker, local_config, monkeypatch, capsys):
    monkeypatch.setattr(worker, "proof", _never)
    monkeypatch.setattr(worker, "solution", _never)
    code, data = _call(worker, monkeypatch, capsys, "--config", local_config.path, "--validate-config")
    assert code == 0, data
    assert data == {
        "schema": worker.SCHEMA, "status": "configured_unverified",
        "config_verified": True, "gpu_verified": False, "ready_to_probe": True, "ready_to_solve": False,
        "requested_backend": worker.BACKEND, "config_sha256": _sha(local_config.path),
        "code_manifest_sha256": _sha(local_config.manifest),
    }


@pytest.mark.parametrize("reason", [
    "missing-config", "duplicate-config", "unknown-config", "missing-manifest", "missing-source",
    "changed-source", "wrong-lookup", "wrong-checkpoint", "wrong-host-library",
    "changed-upstream", "extra-upstream",
])
def test_config_failure_cannot_start_probe(worker, local_config, monkeypatch, capsys, reason):
    c = local_config
    if reason == "missing-config":
        c.path.unlink()
    elif reason == "duplicate-config":
        c.path.write_bytes(b'{"schema":"duplicate",' + c.path.read_bytes()[1:])
    elif reason == "unknown-config":
        _save(c.path, c.data | {"alt_hardware": "cpu"})
    elif reason == "missing-manifest":
        c.manifest.unlink()
    elif reason == "missing-source":
        (c.sources / "opencl_resident_fp32.py").unlink()
    elif reason == "changed-source":
        _write(c.sources / "opencl_resident_fp32.py", b"# changed relative to the manifest\n")
    elif reason == "wrong-lookup":
        _write(c.lut_dir / next(iter(worker.LUT)), b"changed")
    elif reason == "wrong-checkpoint":
        _write(c.weights, b"changed")
    elif reason == "wrong-host-library":
        _write(c.warp_site / "warp/bin" / next(iter(worker.WARP_DLL)), b"changed")
    elif reason == "changed-upstream":
        _write(c.upstream / "nedo/config.py", b"# changed\n")
    else:
        _write(c.upstream / "nedo/unreviewed.py", b"# extra\n")
    monkeypatch.setattr(worker, "proof", _never)
    code, data = _call(worker, monkeypatch, capsys, "--config", c.path, "--validate-config")
    expected = {
        "missing-config": "FileNotFoundError",
        "duplicate-config": "Duplicate configuration or manifest key",
        "unknown-config": "Unsupported native local configuration",
        "missing-manifest": "Missing or redirected pinned source",
        "missing-source": "Native source closure does not match its manifest",
        "changed-source": "Native source manifest mismatch",
        "wrong-lookup": "Unverified local lookup table",
        "wrong-checkpoint": "Unverified NeDO checkpoint",
        "wrong-host-library": "Unverified CPU-only Warp library",
        "changed-upstream": "Unverified NeDO source",
        "extra-upstream": "Unexpected NeDO source tree",
    }
    assert code == 2 and expected[reason] in data["error"]
    assert data["status"] == "failed" and data["ready_to_solve"] is False
    assert not data.get("gpu_verified")


@pytest.mark.parametrize("overrides", [
    {"platform": "linux"}, {"version_info": (3, 11, 9)},
    {"getwindowsversion": lambda: SimpleNamespace(build=22631)},
    {"flags": SimpleNamespace(isolated=False, no_site=True)},
    {"flags": SimpleNamespace(isolated=True, no_site=False)}, {"dont_write_bytecode": False},
])
def test_unqualified_runtime_is_rejected_before_config_io(worker, local_config, monkeypatch, capsys, overrides):
    monkeypatch.setattr(worker, "sys", _platform(**overrides))
    monkeypatch.setattr(worker, "explicit", _never)
    monkeypatch.setattr(worker, "proof", _never)
    code, data = _call(worker, monkeypatch, capsys, "--config", local_config.path, "--validate-config")
    assert code == 2 and "isolated CPython" in data["error"]


@pytest.mark.parametrize("nonce", [None, "", "a" * 63, "A" * 64, "x" * 64, "0" * 64])
def test_invalid_probe_nonce_fails_before_physical_lookup(worker, local_config, monkeypatch, capsys, nonce):
    # Actual proof entry point, including its nonce gate. Physical IO is armed to fail the test.
    opts = ["--probe-nonce", nonce] if nonce is not None else []
    code, data = _call(worker, monkeypatch, capsys, "--config", local_config.path, "--probe", *opts)
    assert code == 2 and "Invalid hardware challenge" in data["error"]
    assert data["ready_to_solve"] is False


def test_probe_requires_verified_host_and_echoes_challenge(worker, local_config, monkeypatch, capsys):
    evidence = {"adapter": {"pci": "0000:00:00.0"}, "challenge_words": [37]}
    checked = []
    monkeypatch.setattr(worker, "proof", lambda cfg, nonce: (checked.append(nonce) or object(), evidence))
    identity = {"warp_devices": ["cpu"], "torch_cuda": False}
    monkeypatch.setattr(worker, "host", lambda cfg, cache: identity)
    code, data = _call(worker, monkeypatch, capsys, "--config", local_config.path, "--probe", "--probe-nonce", NONCE)
    assert code == 0 and checked == [NONCE]
    assert data["probe_nonce"] == NONCE and data["hardware_evidence"] == evidence
    assert data["host_evidence"] == identity
    assert data["ready_to_solve"] is True and data["gpu_verified"] is True and data["fallback"] is False
    assert data["backend"] == worker.BACKEND
    assert data["config_sha256"] == _sha(local_config.path)
    def bad_host(*_):
        raise RuntimeError("fixture CPU host rejected")
    monkeypatch.setattr(worker, "host", bad_host)
    code, data = _call(worker, monkeypatch, capsys, "--config", local_config.path, "--probe", "--probe-nonce", NONCE)
    assert code == 2 and not data["ready_to_solve"] and not data.get("gpu_verified")


def _make_job(path):
    from nedo_hybrid.coords import bl_to_nedo
    from nedo_hybrid.manifest import save_job_npz, write_manifest

    path.mkdir(parents=True)
    def frames(v):
        return bl_to_nedo(np.repeat(np.asarray(v, dtype=np.float32)[None], 2, axis=0))
    body = frames([[-.4, 0, 0], [.4, 0, 0], [.4, 0, 1.7], [-.4, 0, 1.7]])
    cloth = frames([[-.1, .15, .8], [.1, .15, .8], [.1, .15, 1.0], [-.1, .15, 1.0]])
    face = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    arrays = {
        "body_frames": body, "body_faces": face, "cloth_0_rest": cloth[0],
        "cloth_0_frames": cloth, "cloth_0_faces": face,
        "cloth_0_pin_mask": np.array([False, False, True, True]),
        "cloth_0_inv_world": np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0),
    }
    save_job_npz(path / "job.npz", arrays, {
        "schema_version": 1, "job_id": path.name, "num_frames": 2, "fps": 30.,
        "solver": {}, "cloths": [{"index": 0, "name": "fixture", "output_pc2": "cloth_0.pc2"}],
        "softs": [],
    })
    write_manifest(path, ["job.npz"], job_id=path.name, version=1)


def _solve_args(c, inbox, out, *, nonce=NONCE, digest=None):
    return ("--config", c.path, "--job-dir", inbox, "--outbox-dir", out,
            "--launch-nonce", nonce, "--expect-config-sha256", digest or _sha(c.path))


@pytest.mark.parametrize("problem", ["stale SHA", "nonce", "zero nonce", "outbox", "early cancel"])
def test_bad_or_cancelled_job_never_starts_hardware(worker, local_config, monkeypatch, capsys, tmp_path, problem):
    inbox = tmp_path / "in" / JOB
    out = tmp_path / "out" / JOB
    _make_job(inbox)
    out.mkdir(parents=True)
    if problem == "early cancel":
        (inbox / "cancel.flag").touch()
    if problem == "outbox":
        (out / "existing.txt").write_text("preserve")
    monkeypatch.setattr(worker, "proof", _never)
    args = _solve_args(local_config, inbox, out,
                       nonce={"nonce": "bad", "zero nonce": "0" * 64}.get(problem, NONCE),
                       digest=BAD_SHA if problem == "stale SHA" else None)
    code, data = _call(worker, monkeypatch, capsys, *args)
    assert not (out / "done.flag").exists()
    if problem == "early cancel":
        assert code == 0 and _json(out / "status.json")["state"] == "cancelled"
    else:
        assert code == 2 and data["ready_to_solve"] is False
        assert (out / "existing.txt").exists() == (problem == "outbox")


@pytest.mark.parametrize("outcome", [
    "success", "partial exception", "live cancel", "zero dispatch", "late close", "bad marker", "wrong bridge origin",
])
def test_real_outbox_commit_and_no_fallback_under_worker_entry(
        worker, local_config, capsys, monkeypatch, tmp_path, outcome):
    from nedo_hybrid import runner
    from nedo_hybrid.manifest import verify_manifest
    assert Path(runner.__file__).resolve() == ROOT / "nedo_hybrid/runner.py"
    client = _load_module(ROOT / "blender_nedo/amd_opencl_client.py", "_opencl_protocol_import_guard", monkeypatch)
    inbox = tmp_path / "in" / JOB
    out = tmp_path / "out" / JOB
    _make_job(inbox)
    out.mkdir(parents=True)
    steps = []
    identity = {"warp_devices": ["cpu"], "torch_cuda": False}
    evidence = {"challenge_words": [1, 2, 3]}
    adapter = object()

    def proof(cfg, nonce):
        assert nonce == NONCE and cfg["config_sha256"] == _sha(local_config.path)
        steps.append("probe")
        return adapter, evidence

    class FakeBridge:
        def __init__(self, table_dir, *, adapter, cancel_check):
            assert table_dir == local_config.lut_dir
            assert adapter is _adapter
            self.check_cancel = cancel_check
            steps.append("native bridge")

        def metrics(self):
            return {"substeps": 1, "iterations": 0 if outcome == "zero dispatch" else 2}

        def close(self):
            steps.append("close")
            if outcome == "late close" and (out / "done.flag").is_file():
                assert (out / "amd_opencl_receipt.json").is_file()
                raise RuntimeError("fixture late close error")

    _adapter = adapter
    mod = ModuleType("solver_bridge")
    if outcome == "wrong bridge origin":
        mod.__file__ = str(_write(tmp_path / "unreviewed.py", b"# not imported"))
    else:
        mod.__file__ = str(local_config.sources / "resident_host/solver_bridge.py")
    mod.OpenCLBridge = FakeBridge
    monkeypatch.setitem(sys.modules, "solver_bridge", mod)
    monkeypatch.setattr(worker, "proof", proof)
    monkeypatch.setattr(worker, "host", lambda cfg, cache: identity)
    monkeypatch.setattr(worker, "modules", lambda: [])

    def native_sim(config, body_frames, body_faces, cloths, softs, nc, nt, weight_path,
                   ckpt, outbox, job, cancel_flag, *, cpu_checkout, resident_backend, **kw):
        steps.append("native sim")
        assert job == JOB and weight_path == local_config.weights and cpu_checkout == local_config.upstream
        assert isinstance(resident_backend, FakeBridge)
        if outcome in {"partial exception", "live cancel"}:
            _write(out / "cloth_0.pc2", b"partial cache")
            _write(out / "frame_states/f00001.npz", b"partial trace")
            if outcome == "live cancel":
                cancel_flag.touch()
                resident_backend.check_cancel()
                pytest.fail("Running worker ignored cancellation")
            raise RuntimeError("fixture partial dispatch error")
        return cloths[0].sim_frames_init.copy(), {}

    monkeypatch.setattr(runner, "_run_neural_solve", native_sim)
    monkeypatch.setattr(runner, "_run_mock_solve", _never)
    original_manifest = runner.write_manifest

    def write_outbox_manifest(path, names, *, job_id, version):
        steps.append("manifest")
        assert path == out and job_id == JOB
        assert not (out / "done.flag").exists()
        assert "amd_opencl_receipt.json" in names and (out / "amd_opencl_receipt.json").is_file()
        return original_manifest(path, names, job_id=job_id, version=version)
    monkeypatch.setattr(runner, "write_manifest", write_outbox_manifest)
    if outcome == "bad marker":
        normal_runner = runner.run_job_dir
        def bad_marker(*args, **kw):
            result = normal_runner(*args, **kw)
            (out / "done.flag").write_text("different-job", encoding="utf-8")
            return result
        monkeypatch.setattr(runner, "run_job_dir", bad_marker)

    code, emitted = _call(worker, monkeypatch, capsys, *_solve_args(local_config, inbox, out))
    if outcome == "wrong bridge origin":
        assert steps == ["probe"] and code == 2
        assert "reviewed source: solver_bridge" in emitted["error"]
    else:
        assert steps.count("native sim") == 1 and "close" in steps, (steps, emitted)
    expected = client.OpenCLJob(JOB, NONCE, _sha(local_config.path), _sha(local_config.manifest), inbox)
    state = _json(out / "status.json")["state"]
    if outcome == "success":
        assert code == 0 and state == "done" and client.verified_opencl_terminal(out, expected)
        manifest = verify_manifest(out)
        assert client.verified_opencl_manifest(manifest, out, expected)
        proof_json = _json(out / "amd_opencl_receipt.json")
        assert proof_json["resident_dispatched"] is True and proof_json["fallback"] is False
        assert proof_json["job_id"] == JOB and proof_json["launch_nonce"] == NONCE
        assert proof_json["hardware_evidence"] == evidence and proof_json["host_evidence"] == identity
        assert (out / "cloth_0.pc2").is_file()
    else:
        assert code == (0 if outcome == "live cancel" else 2)
        assert state == ("cancelled" if outcome == "live cancel" else "failed")
        assert not client.verified_opencl_terminal(out, expected)
        assert not (out / ".native-worker-owner").exists()
        if outcome in {"partial exception", "live cancel"}:
            assert (out / "cloth_0.pc2").read_bytes() == b"partial cache"
            assert (out / "frame_states/f00001.npz").read_bytes() == b"partial trace"
        if outcome not in {"partial exception", "live cancel", "late close", "bad marker"}:
            assert {"status.json"} <= {p.name for p in out.iterdir()} <= {"status.json", "run_identity.json"}
        assert (inbox / "job.npz").is_file()
        if outcome != "live cancel":
            assert emitted["ready_to_solve"] is False
            if outcome == "late close":
                assert "fixture late close error" in emitted["error"]


def test_device_affine_preview_minimum_is_eight(monkeypatch):
    # Exercise the actual portable domain gate without importing any ICD.
    import importlib.util
    import sys
    from pathlib import Path

    import numpy as np
    import pytest

    path = (Path(__file__).resolve().parents[1] / "amd_opencl" / "runtime" /
            "resident_host" / "native_optimizer.py")
    spec = importlib.util.spec_from_file_location("native_qualified_opt_shape_test", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    prev_no_pyc = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prev_no_pyc

    def case(n):
        return module.OptSpec(
            np.arange(n, dtype="<i4"), np.zeros(n, dtype="<i4"),
            np.array([0, n], dtype="<i4"), np.arange(n + 1, dtype="<i4"),
            np.arange(n, dtype="<i4"), np.zeros(n, dtype="<i4"),
            tuple(np.zeros((k, c), dtype="<f4") for k, c in module.SHAPES),
            tuple(np.zeros(c, dtype="<f4") for k, c in module.SHAPES),
            np.ones((3, 96), dtype="<f4"), np.zeros((3, 96), dtype="<f4"),
            np.full(3, 1e-5, dtype="<f4"), -6.5,
        )

    assert case(8).validate().n == 8
    with pytest.raises(ValueError, match="at least eight"):
        case(7).validate()



def test_native_outbox_lease_rejects_swapped_directory_even_with_same_marker(worker, tmp_path):
    out = tmp_path / "outbox"
    out.mkdir()
    owner = out / ".native-worker-owner"
    owner.write_text(NONCE, encoding="ascii")
    original = worker._plain(out, directory=True)
    claim = worker._plain(owner, directory=False)
    assert worker._has_outbox_lease(out, owner, original, claim, NONCE)

    out.rename(tmp_path / "previous")
    out.mkdir()
    owner.write_text(NONCE, encoding="ascii")
    unrelated = out / "user-note.txt"
    unrelated.write_text("keep user data", encoding="utf-8")
    assert not worker._has_outbox_lease(out, owner, original, claim, NONCE)
    assert unrelated.read_text(encoding="utf-8") == "keep user data"


def _setup_checkpoint_inbox(inbox, job_npz_writer):
    inbox.mkdir(parents=True, exist_ok=True)
    job_npz = inbox / "job.npz"
    job_npz_writer(job_npz)
    _save(inbox / "manifest.json", {
        "job_id": inbox.name,
        "version": 1,
        "files": [{"name": "job.npz", "size": job_npz.stat().st_size, "sha256": _sha(job_npz)}],
    })
    (inbox / "ready.flag").write_text(inbox.name + "\n", encoding="utf-8")


def _patch_non_nt_drive(worker, monkeypatch):
    if os.name != "nt":
        real_path = Path

        class _PosixDrivePath(type(real_path())):
            @property
            def drive(self):
                return "C:"

            def __str__(self):
                s = real_path.__str__(self)
                while s.startswith(("C:", "/C:")):
                    s = s[3:] if s.startswith("/C:") else s[2:]
                return s

            def __fspath__(self):
                return str(self)

        monkeypatch.setattr(worker, "Path", _PosixDrivePath)


@pytest.mark.parametrize("forged_size", [100, 65536])
def test_checkpoint_options_rejects_forged_file_size_deflate_bomb_under_memory_cap(
    worker, tmp_path, monkeypatch, forged_size
):
    import struct
    import tracemalloc
    import zipfile

    _patch_non_nt_drive(worker, monkeypatch)
    inbox = (tmp_path / "in" / JOB).resolve()
    out = (tmp_path / "out" / JOB).resolve()
    out.mkdir(parents=True)

    def write_bomb(job_npz):
        with zipfile.ZipFile(job_npz, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            zf.writestr("config_json.npy", b"\x00" * (12 * 1024 * 1024))
        raw = bytearray(job_npz.read_bytes())
        struct.pack_into("<I", raw, raw.find(b"PK\x03\x04") + 22, forged_size)
        struct.pack_into("<I", raw, raw.find(b"PK\x01\x02") + 24, forged_size)
        job_npz.write_bytes(raw)

    _setup_checkpoint_inbox(inbox, write_bomb)
    args = SimpleNamespace(
        resume_checkpoint=None,
        checkpoint_out=str((tmp_path / "ckpt.npz").resolve()),
        expect_checkpoint_sha256=None,
        pause_after=1,
        acceptance_frame_state=False,
        experimental_normalization_modes=False,
    )

    tracemalloc.start()
    try:
        with pytest.raises((RuntimeError, ValueError)):
            worker._checkpoint_options(args, inbox, out)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 65536 + (4 << 20), f"Peak memory too high: {peak} bytes"


def test_checkpoint_options_accepts_stored_and_deflated_and_rejects_forged_zip_variants(
    worker, tmp_path, monkeypatch
):
    import io
    import struct
    import zipfile

    _patch_non_nt_drive(worker, monkeypatch)
    cfg = {"job_id": JOB, "schema_version": 1, "num_frames": 4}
    arr = np.frombuffer(json.dumps(cfg).encode("utf-8"), dtype=np.uint8)
    out = (tmp_path / "out" / JOB).resolve()
    out.mkdir(parents=True)
    args = SimpleNamespace(
        resume_checkpoint=None,
        checkpoint_out=str((tmp_path / "ckpt.npz").resolve()),
        expect_checkpoint_sha256=None,
        pause_after=2,
        acceptance_frame_state=False,
        experimental_normalization_modes=False,
    )

    # Valid ZIP_STORED
    inbox_stored = (tmp_path / "stored" / JOB).resolve()
    _setup_checkpoint_inbox(inbox_stored, lambda p: np.savez(p, config_json=arr))
    plan = worker._checkpoint_options(args, inbox_stored, out)
    assert plan is not None and plan.frames == 4 and plan.cut == 2

    # Valid ZIP_DEFLATED
    inbox_deflated = (tmp_path / "deflated" / JOB).resolve()
    _setup_checkpoint_inbox(inbox_deflated, lambda p: np.savez_compressed(p, config_json=arr))
    plan = worker._checkpoint_options(args, inbox_deflated, out)
    assert plan is not None and plan.frames == 4 and plan.cut == 2

    # Local vs central directory file_size mismatch
    inbox_mismatch = (tmp_path / "mismatch" / JOB).resolve()
    def write_mismatch(p):
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("config_json.npy", buf.getvalue())
        raw = bytearray(p.read_bytes())
        struct.pack_into("<I", raw, raw.find(b"PK\x01\x02") + 24, 10)
        p.write_bytes(raw)
    _setup_checkpoint_inbox(inbox_mismatch, write_mismatch)
    with pytest.raises((RuntimeError, ValueError)):
        worker._checkpoint_options(args, inbox_mismatch, out)

    # Encrypted member flag
    inbox_enc = (tmp_path / "encrypted" / JOB).resolve()
    def write_encrypted(p):
        np.savez_compressed(p, config_json=arr)
        raw = bytearray(p.read_bytes())
        raw[raw.find(b"PK\x03\x04") + 6] |= 1
        raw[raw.find(b"PK\x01\x02") + 8] |= 1
        p.write_bytes(raw)
    _setup_checkpoint_inbox(inbox_enc, write_encrypted)
    with pytest.raises((RuntimeError, ValueError)):
        worker._checkpoint_options(args, inbox_enc, out)

    # Unsupported compression method (BZIP2)
    inbox_bzip = (tmp_path / "bzip" / JOB).resolve()
    def write_bzip(p):
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_BZIP2) as zf:
            zf.writestr("config_json.npy", buf.getvalue())
    _setup_checkpoint_inbox(inbox_bzip, write_bzip)
    with pytest.raises((RuntimeError, ValueError)):
        worker._checkpoint_options(args, inbox_bzip, out)

