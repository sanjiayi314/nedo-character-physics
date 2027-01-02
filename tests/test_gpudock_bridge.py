# SPDX-License-Identifier: Apache-2.0
"""Unit tests for worker/gpudock_bridge.py (offline, zero Colab compute spend)."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import re
import stat
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import Any, Callable
import zipfile

import numpy as np
import pytest

from nedo_hybrid.manifest import save_job_npz, verify_manifest, write_manifest
from nedo_hybrid.pc2 import write_pc2
from worker import gpudock_bridge as bridge


@pytest.fixture(autouse=True)
def _reset_abort_event() -> Any:
    bridge._ABORT_EVENT.clear()
    yield
    bridge._ABORT_EVENT.clear()


def _create_minimal_inbox_job(root: Path, job_id: str = "job_test_001") -> tuple[Path, Path]:
    inbox_dir = root / "inbox" / job_id
    outbox_dir = root / "outbox" / job_id
    inbox_dir.mkdir(parents=True, exist_ok=True)

    # Minimal 2-frame single-cloth job compatible with nedo_hybrid.runner(..., mock_solve=True)
    body_verts = np.array(
        [
            [-0.2, 0.0, -0.2],
            [0.2, 0.0, -0.2],
            [0.2, 0.0, 0.2],
            [-0.2, 0.0, 0.2],
            [-0.2, 1.6, -0.2],
            [0.2, 1.6, -0.2],
            [0.2, 1.6, 0.2],
            [-0.2, 1.6, 0.2],
        ],
        dtype=np.float32,
    )
    body_faces = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1],
            [1, 5, 6], [1, 6, 2],
            [2, 6, 7], [2, 7, 3],
            [3, 7, 4], [3, 4, 0],
        ],
        dtype=np.int32,
    )
    cloth_rest = np.array(
        [
            [-0.1, 1.2, 0.25],
            [0.1, 1.2, 0.25],
            [0.1, 0.9, 0.25],
            [-0.1, 0.9, 0.25],
        ],
        dtype=np.float32,
    )
    cloth_faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    eye4 = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], 2, axis=0)
    config = {
        "job_id": job_id,
        "schema_version": 1,
        "fps": 30.0,
        "frame_start": 1,
        "frame_end": 2,
        "num_frames": 2,
        "solver": {
            "substeps": 5,
            "iterations": 30,
            "pre_roll_seconds": 0.0,
            "normalization_mode": "dual_domain",
            "global_friction": 0.6,
            "global_poisson": 0.42,
            "body_contact_radius": 0.002,
            "cloth_contact_radius": 0.0015,
        },
        "cloths": [
            {
                "index": 0,
                "name": "TestCloth",
                "output_pc2": "cloth_0.pc2",
                "density": 0.18,
                "stretch_scale": 1.0,
                "bending_ke": 2.0e-4,
            }
        ],
        "soft_bodies": [],
    }
    save_job_npz(
        inbox_dir / "job.npz",
        config=config,
        arrays={
            "body_faces": body_faces,
            "body_frames": np.repeat(body_verts[None, :, :], 2, axis=0),
            "cloth_0_rest": cloth_rest,
            "cloth_0_faces": cloth_faces,
            "cloth_0_frames": np.repeat(cloth_rest[None, :, :], 2, axis=0),
            "cloth_0_pin_mask": np.array([1, 1, 0, 0], dtype=np.uint8),
            "cloth_0_inv_world": eye4,
        },
    )
    write_manifest(inbox_dir, ["job.npz"], job_id=job_id)
    (inbox_dir / "ready.flag").write_text("ready\n", encoding="utf-8")
    return inbox_dir, outbox_dir


def test_bridge_module_is_pure_stdlib_on_colab_path() -> None:
    """Importing worker.gpudock_bridge must NOT import numpy or nedo_hybrid."""
    repo_root = Path(__file__).resolve().parent.parent
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(repo_root)!r}); "
        "import worker.gpudock_bridge as b; "
        "assert 'numpy' not in sys.modules, 'numpy imported!'; "
        "assert 'nedo_hybrid' not in sys.modules, 'nedo_hybrid imported!'; "
        "print('PURE_STDLIB_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "PURE_STDLIB_OK" in proc.stdout


def test_parse_gpu_order_strips_highmem() -> None:
    parsed = bridge._parse_gpu_order("L4, A100:HIGHMEM, t4:SHAPE_STANDARD")
    assert parsed == [
        ("L4", "SHAPE_STANDARD"),
        ("A100", "SHAPE_STANDARD"),
        ("T4", "SHAPE_STANDARD"),
    ]


def test_safe_extract_outbox_zip_blocks_zip_slip_and_skips_done_flag(tmp_path: Path) -> None:
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("cloth_0.pc2", b"abc")
        zf.writestr("done.flag", b"premature")

    out_dir = tmp_path / "out_good"
    extracted = bridge._safe_extract_outbox_zip(good_zip, out_dir)
    assert "cloth_0.pc2" in extracted
    assert (out_dir / "cloth_0.pc2").is_file()
    # done.flag MUST never be extracted ahead of local SHA-256 verification
    assert not (out_dir / "done.flag").exists()

    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", b"evil")
    with pytest.raises(ValueError, match="Unsafe path"):
        bridge._safe_extract_outbox_zip(bad_zip, tmp_path / "out_bad")


def test_safe_extract_outbox_zip_rejects_deflated_decompression_bomb(tmp_path: Path) -> None:
    bomb_zip = tmp_path / "bomb.zip"
    payload_size = 16 * 1024 * 1024
    with zipfile.ZipFile(bomb_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr("blob.bin", b"\x00" * payload_size)

    out_dir = tmp_path / "out_bomb"
    with pytest.raises(ValueError, match="ZIP_STORED"):
        bridge._safe_extract_outbox_zip(bomb_zip, out_dir)
    assert not out_dir.exists()


def test_safe_extract_outbox_zip_enforces_entry_limit_including_dirs_and_done_flag(tmp_path: Path) -> None:
    many_zip = tmp_path / "many.zip"
    with zipfile.ZipFile(many_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("sub/", b"")
        zf.writestr("sub/a.pc2", b"123")
        zf.writestr("done.flag", b"ok")

    out_dir = tmp_path / "out_many"
    with pytest.raises(ValueError, match="max_entries"):
        bridge._safe_extract_outbox_zip(many_zip, out_dir, max_entries=2)
    assert not out_dir.exists()

    extracted = bridge._safe_extract_outbox_zip(many_zip, out_dir, max_entries=3)
    assert extracted == ["sub/a.pc2"]
    assert (out_dir / "sub" / "a.pc2").read_bytes() == b"123"
    assert not (out_dir / "done.flag").exists()


def test_safe_extract_outbox_zip_rejects_duplicate_and_symlink_entries(tmp_path: Path) -> None:
    dup_zip = tmp_path / "dup.zip"
    with zipfile.ZipFile(dup_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("sub/cloth.pc2", b"first")
        zf.writestr("sub\\cloth.pc2", b"second")
    with pytest.raises(ValueError, match="Duplicate entry"):
        bridge._safe_extract_outbox_zip(dup_zip, tmp_path / "out_dup")

    norm_dup_zip = tmp_path / "norm_dup.zip"
    with zipfile.ZipFile(norm_dup_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("cloth.pc2", b"first")
        zf.writestr("./cloth.pc2", b"second")
    with pytest.raises(ValueError, match="Duplicate entry"):
        bridge._safe_extract_outbox_zip(norm_dup_zip, tmp_path / "out_norm_dup")

    symlink_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(symlink_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        info = zipfile.ZipInfo("link.pc2")
        info.compress_type = zipfile.ZIP_STORED
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, b"/etc/passwd")
    with pytest.raises(ValueError, match="Symlink entry"):
        bridge._safe_extract_outbox_zip(symlink_zip, tmp_path / "out_symlink")


def test_safe_extract_outbox_zip_enforces_max_total_bytes_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    big_zip = tmp_path / "big.zip"
    with zipfile.ZipFile(big_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("a.pc2", b"123456")
        zf.writestr("b.pc2", b"789012")
        zf.writestr("manifest.json", b"{}")

    out_over = tmp_path / "out_over"
    with pytest.raises(ValueError, match="max_total_bytes"):
        bridge._safe_extract_outbox_zip(big_zip, out_over, max_total_bytes=10)
    assert not out_over.exists()

    # Exact byte budget succeeds for multi-file ZIP_STORED outbox
    out_ok = tmp_path / "out_ok"
    extracted = bridge._safe_extract_outbox_zip(big_zip, out_ok, max_total_bytes=14)
    assert extracted == ["a.pc2", "b.pc2", "manifest.json"]
    assert (out_ok / "a.pc2").read_bytes() == b"123456"
    assert (out_ok / "b.pc2").read_bytes() == b"789012"
    assert (out_ok / "manifest.json").read_bytes() == b"{}"

    # Simulate forged header / stream overrun on the second file: must abort and leave no staged leftovers
    out_stream = tmp_path / "out_stream"
    out_stream.mkdir()
    preexisting = out_stream / "runtime.json"
    preexisting.write_text('{"id":"keep"}', encoding="utf-8")

    orig_open = zipfile.ZipFile.open

    def _forged_open(self: zipfile.ZipFile, name: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if isinstance(name, zipfile.ZipInfo) and name.filename == "b.pc2":
            return io.BytesIO(b"X" * 32)
        return orig_open(self, name, mode, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", _forged_open)
    with pytest.raises(ValueError, match="exceeded declared size"):
        bridge._safe_extract_outbox_zip(big_zip, out_stream, max_total_bytes=1024)

    # Pre-existing runtime.json is untouched; no partial files or staging dirs remain
    assert sorted(p.name for p in out_stream.iterdir()) == ["runtime.json"]


def test_pack_repo_zip_strict_whitelist(tmp_path: Path) -> None:
    fake_repo = tmp_path / "fake_repo"
    for rel in (
        "nedo_hybrid/__init__.py",
        "nedo_hybrid/runner.py",
        "nedo_hybrid/__pycache__/runner.cpython-314.pyc",
        "nedo_hybrid/stale.pyo",
        "worker/__init__.py",
        "worker/gpudock_bridge.py",
        "worker/requirements-extra.txt",
        "worker/__pycache__/gpudock_bridge.cpython-314.pyc",
        "pyproject.toml",
        "tests/test_huge.py",
        "notebooks/colab_demo.ipynb",
        "dist/blender_nedo.zip",
        "m2_character_test/scene.blend",
        "m3_community_test/demo.mp4",
        "blender_nedo/ui.py",
        "README.md",
    ):
        fp = fake_repo / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(f"# {rel}\n", encoding="utf-8")

    out_zip = tmp_path / "repo.zip"
    count = bridge._pack_repo_zip(fake_repo, out_zip)
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())

    expected = {
        "nedo_hybrid/__init__.py",
        "nedo_hybrid/runner.py",
        "worker/__init__.py",
        "worker/gpudock_bridge.py",
        "worker/requirements-extra.txt",
        "pyproject.toml",
    }
    assert names == expected
    assert count == len(expected)

    # Also verify against the real nedo_blender repository root
    real_repo = Path(__file__).resolve().parent.parent
    real_zip = tmp_path / "real_repo.zip"
    bridge._pack_repo_zip(real_repo, real_zip)
    with zipfile.ZipFile(real_zip, "r") as zf:
        real_names = set(zf.namelist())
    assert "nedo_hybrid/runner.py" in real_names
    assert "worker/folder_watcher.py" in real_names
    assert "worker/gpudock_bridge.py" in real_names
    assert "pyproject.toml" in real_names
    for name in real_names:
        assert (
            name == "pyproject.toml"
            or name.startswith("nedo_hybrid/")
            or name.startswith("worker/")
        ), f"Unexpected non-whitelisted path packed: {name}"
        assert "__pycache__" not in name
        assert not name.endswith((".pyc", ".pyo"))


def test_mock_bridge_happy_path_and_cancel(tmp_path: Path) -> None:
    inbox_dir, outbox_dir = _create_minimal_inbox_job(tmp_path, "job_mock_ok")
    rc = bridge.run_solve_bridge(
        inbox_dir=inbox_dir,
        outbox_dir=outbox_dir,
        repo_dir=Path(__file__).resolve().parent.parent,
        mock_bridge=True,
    )
    assert rc == 0
    assert (outbox_dir / "done.flag").is_file()
    assert (outbox_dir / "cloth_0.pc2").is_file()
    verify_manifest(outbox_dir)

    # Pre-cancelled job exits 0 and writes cancelled status without done.flag
    inbox_c, outbox_c = _create_minimal_inbox_job(tmp_path, "job_mock_cancel")
    (inbox_c / "cancel.flag").write_text("cancel\n", encoding="utf-8")
    rc_c = bridge.run_solve_bridge(
        inbox_dir=inbox_c,
        outbox_dir=outbox_c,
        repo_dir=Path(__file__).resolve().parent.parent,
        mock_bridge=True,
    )
    assert rc_c == 0
    assert not (outbox_c / "done.flag").exists()
    st = json.loads((outbox_c / "status.json").read_text(encoding="utf-8"))
    assert st["state"] == "cancelled"


def _make_fake_gpudock(
    tmp_path: Path,
    job_id: str,
    *,
    fail_on_solve: bool = False,
    on_create_runtime: Callable[[Any, str | None], Any] | None = None,
    on_delete_runtime: Callable[[str], None] | None = None,
    on_solve_execute: Callable[[Any, str, Any, float | None, float | None], Any] | None = None,
    on_upload: Callable[[str], None] | None = None,
    on_download: Callable[[str], None] | None = None,
):
    """Build a realistic fake gpudock_core dict matching REAL ColabApi/RuntimeConnection/Kernel APIs."""
    state_lock = threading.Lock()
    active_runtimes: set[str] = {"runtimes/rt-existing-1"}
    events: dict[str, Any] = {
        "created": [],
        "created_ids": [],
        "deleted": [],
        "deleted_live": [],
        "active_runtimes": active_runtimes,
        "uploads": [],
        "downloads": [],
        "closed": [],
        "interrupted": [],
        "kernel_closed": [],
        "solve_scripts": [],
        "solve_total_timeouts": [],
    }

    # Prepare valid fake outbox zip that gd_download will copy locally
    fake_remote_stage = tmp_path / f"remote_stage_{job_id}"
    fake_remote_stage.mkdir(parents=True, exist_ok=True)
    pc2_path = fake_remote_stage / "cloth_0.pc2"
    write_pc2(pc2_path, np.zeros((2, 4, 3), dtype=np.float32))
    (fake_remote_stage / "metrics.json").write_text('{"ok": true}\n', encoding="utf-8")
    write_manifest(fake_remote_stage, ["cloth_0.pc2", "metrics.json"], job_id=job_id)
    fake_out_zip = tmp_path / f"remote_out_{job_id}.zip"
    with zipfile.ZipFile(fake_out_zip, "w") as zf:
        for fn in ("cloth_0.pc2", "metrics.json", "manifest.json"):
            zf.write(fake_remote_stage / fn, arcname=fn)

    class FakeApiError(RuntimeError):
        def __init__(self, message: str, *, status: str = "", http_status: int | None = None):
            super().__init__(message)
            self.status = status
            self.http_status = http_status

    class FakeSpecKey:
        def __init__(self, variant: str, accelerator: str, shape: str):
            self.variant = variant
            self.accelerator = accelerator
            self.shape = shape
            self.label = accelerator

    class FakeApi:
        def __init__(self, _headers):
            pass

        def list_runtimes(self):
            with state_lock:
                names = sorted(active_runtimes)
            return [SimpleNamespace(name=n, spec=SimpleNamespace(label="L4")) for n in names]

        def list_specs(self):
            return [
                SimpleNamespace(key=FakeSpecKey("VARIANT_GPU", "L4", "SHAPE_STANDARD"), eligible=True),
                SimpleNamespace(key=FakeSpecKey("VARIANT_GPU", "T4", "SHAPE_STANDARD"), eligible=True),
            ]

        def create_runtime(self, spec, *, runtime_id: str | None = None, **_kwargs):
            with state_lock:
                events["created_ids"].append(runtime_id)
            if on_create_runtime is not None:
                rt = on_create_runtime(spec, runtime_id)
                with state_lock:
                    events["created"].append(rt.name)
                    active_runtimes.add(rt.name)
                return rt
            rt_name = (
                f"runtimes/{runtime_id}"
                if runtime_id
                else f"runtimes/rt-{spec.accelerator.lower()}-fake"
            )
            with state_lock:
                events["created"].append(rt_name)
                active_runtimes.add(rt_name)
            return SimpleNamespace(
                name=rt_name,
                connection=SimpleNamespace(url="https://fake-colab.local", token="tok"),
                spec=spec,
            )

        def get_runtime(self, name):
            norm = name if name.startswith("runtimes/") else f"runtimes/{name}"
            with state_lock:
                exists = norm in active_runtimes
            if not exists:
                raise FakeApiError(f"Runtime {norm} not found", status="NOT_FOUND", http_status=404)
            return SimpleNamespace(
                name=norm,
                connection=SimpleNamespace(url="https://fake-colab.local", token="tok"),
            )

        def delete_runtime(self, name, *, allow_missing: bool = True):
            assert isinstance(allow_missing, bool)
            if on_delete_runtime is not None:
                on_delete_runtime(name)
            norm = name if name.startswith("runtimes/") else f"runtimes/{name}"
            with state_lock:
                events["deleted"].append(name)
                if norm in active_runtimes:
                    active_runtimes.discard(norm)
                    events["deleted_live"].append(name)

        def close(self):
            events["closed"].append("api")

    class FakeConn:
        """Matches real gpudock_core.jupyter.RuntimeConnection (has interrupt(kernel_id) and close())."""

        def __init__(self, *args, **kwargs):
            pass

        def create_session(self, name: str = "nedo"):
            return "sess-1", "kern-1"

        def interrupt(self, kernel_id: str) -> None:
            events["interrupted"].append(kernel_id)

        def close(self) -> None:
            events["closed"].append("conn")

    class FakeKernel:
        """Matches real gpudock_core.jupyter.Kernel (has close(), NO interrupt())."""

        def __init__(self, conn: FakeConn, kernel_id: str):
            self.conn = conn
            self.kernel_id = kernel_id
            self.closed_event = threading.Event()

        def close(self) -> None:
            if not self.closed_event.is_set():
                events["kernel_closed"].append(self.kernel_id)
                self.closed_event.set()

        def __enter__(self) -> FakeKernel:
            return self

        def __exit__(self, *exc: object) -> bool:
            self.close()
            return False

        def execute(
            self,
            py_code: str,
            on_output: Any = None,
            idle_timeout: float | None = 60,
            total_timeout: float | None = 600,
        ):
            if "folder_watcher" in py_code:
                events["solve_scripts"].append(py_code)
                events["solve_total_timeouts"].append(total_timeout)
                if on_solve_execute is not None:
                    return on_solve_execute(self, py_code, on_output, idle_timeout, total_timeout)
                if fail_on_solve:
                    return SimpleNamespace(ok=False, error_text=lambda: "CUDA OOM simulated")
                if on_output is not None:
                    on_output(
                        "stdout",
                        '__NEDO_STATUS__:{"state":"solving","progress":0.5,"frame":1,"total_frames":2,"message":"Frame 1/2"}\n',
                    )
                    on_output("stdout", "__NEDO_HEARTBEAT__:15s\n")
            return SimpleNamespace(ok=True, error_text=lambda: "")

    # Guard against regression back to fake Kernel.interrupt()
    assert not hasattr(FakeKernel, "interrupt"), "Real gpudock_core.Kernel has NO interrupt() method!"
    assert hasattr(FakeKernel, "close")
    assert hasattr(FakeConn, "interrupt")

    def fake_upload(_conn, local_path, remote_path, *, chunk_size):
        assert chunk_size == 8 * 1024 * 1024
        events["uploads"].append(str(remote_path))
        if on_upload is not None:
            on_upload(str(remote_path))
        return SimpleNamespace(bytes=Path(local_path).stat().st_size, seconds=0.01)

    def fake_download(_conn, remote_path, local_path, resume=False):
        events["downloads"].append(str(remote_path))
        if on_download is not None:
            on_download(str(remote_path))
        Path(local_path).write_bytes(fake_out_zip.read_bytes())
        return SimpleNamespace(bytes=fake_out_zip.stat().st_size, seconds=0.01)

    gd = {
        "Authenticator": lambda: SimpleNamespace(headers={"Authorization": "Bearer fake"}),
        "ColabApi": FakeApi,
        "SpecKey": FakeSpecKey,
        "upload": fake_upload,
        "download": fake_download,
        "Kernel": FakeKernel,
        "RuntimeConnection": FakeConn,
    }
    return gd, events


def test_check_and_release_all_with_mocked_gpudock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gd, events = _make_fake_gpudock(tmp_path, "job_chk")
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd)

    assert bridge.cmd_check() == 0
    out_chk = json.loads(capsys.readouterr().out)
    assert out_chk["ok"] is True
    assert out_chk["authenticated"] is True
    assert "L4" in out_chk["eligible_gpus"]

    assert bridge.cmd_release_all() == 0
    out_rel = json.loads(capsys.readouterr().out)
    assert out_rel["ok"] is True
    assert out_rel["count"] == 1
    assert "runtimes/rt-existing-1" in events["deleted"]


def test_cli_release_runtime_deletes_only_named_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gd, events = _make_fake_gpudock(tmp_path, "job_rel_single")
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd)

    # Full resource name
    rc1 = bridge.main(["--release-runtime", "runtimes/nedo-target-001"])
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["ok"] is True
    assert out1["runtime_name"] == "runtimes/nedo-target-001"
    assert out1["deleted"] == ["runtimes/nedo-target-001"]
    assert events["deleted"] == ["runtimes/nedo-target-001"]
    assert "runtimes/rt-existing-1" not in events["deleted"]

    # Bare runtime_id is normalized to runtimes/<id>
    rc2 = bridge.main(["--release-runtime", "nedo-short-002"])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["ok"] is True
    assert out2["runtime_name"] == "runtimes/nedo-short-002"
    assert events["deleted"] == ["runtimes/nedo-target-001", "runtimes/nedo-short-002"]

    # Unsafe runtime name rejected without calling API
    rc3 = bridge.main(["--release-runtime", "../escape"])
    assert rc3 == 1
    out3 = json.loads(capsys.readouterr().out)
    assert out3["ok"] is False
    assert len(events["deleted"]) == 2


def test_real_bridge_happy_path_always_deletes_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inbox_dir, outbox_dir = _create_minimal_inbox_job(tmp_path, "job_colab_ok")
    status_before_delete: list[dict[str, Any]] = []
    done_existed_before_delete: list[bool] = []

    def _inspect_before_delete(_name: str) -> None:
        status_before_delete.append(json.loads((outbox_dir / "status.json").read_text(encoding="utf-8")))
        done_existed_before_delete.append((outbox_dir / "done.flag").exists())

    gd, events = _make_fake_gpudock(
        tmp_path, "job_colab_ok", on_delete_runtime=_inspect_before_delete
    )
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd)

    rc = bridge.run_solve_bridge(
        inbox_dir=inbox_dir,
        outbox_dir=outbox_dir,
        repo_dir=Path(__file__).resolve().parent.parent,
        gpu_order="L4,T4",
        mock_bridge=False,
    )
    assert rc == 0
    assert len(events["created"]) == 1
    rt_name = events["created"][0]
    assert rt_name.startswith("runtimes/nedo-")
    assert events["deleted"] == [rt_name], "Colab runtime MUST be released in finally!"

    # Must NEVER claim GPU released or commit done.flag before delete_runtime finishes!
    assert len(status_before_delete) == 1
    assert "Colab GPU released" not in status_before_delete[0]["message"]
    assert done_existed_before_delete == [False]

    rt_record = json.loads((outbox_dir / "runtime.json").read_text(encoding="utf-8"))
    assert rt_record["runtime_name"] == rt_name
    assert rt_record["job_id"] == "job_colab_ok"
    assert rt_record["released"] is True

    st = json.loads((outbox_dir / "status.json").read_text(encoding="utf-8"))
    assert st["state"] == "done"
    assert "Colab GPU released" in st["message"]
    assert (outbox_dir / "done.flag").is_file()
    verify_manifest(outbox_dir)


def test_real_bridge_error_still_deletes_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inbox_dir, outbox_dir = _create_minimal_inbox_job(tmp_path, "job_colab_err")
    gd, events = _make_fake_gpudock(tmp_path, "job_colab_err", fail_on_solve=True)
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd)

    rc = bridge.run_solve_bridge(
        inbox_dir=inbox_dir,
        outbox_dir=outbox_dir,
        repo_dir=Path(__file__).resolve().parent.parent,
        gpu_order="L4",
        mock_bridge=False,
    )
    assert rc == 1
    assert len(events["created"]) == 1
    assert events["deleted"] == events["created"], "Colab runtime MUST be released on failure!"
    assert not (outbox_dir / "done.flag").exists()
    st = json.loads((outbox_dir / "status.json").read_text(encoding="utf-8"))
    assert st["state"] == "failed"
    assert "CUDA OOM" in st["message"]
    rt_record = json.loads((outbox_dir / "runtime.json").read_text(encoding="utf-8"))
    assert rt_record["released"] is True


def test_blocking_kernel_execute_cancelled_via_flag_calls_interrupt_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prove watchdog calls REAL conn.interrupt(kernel_id) + k.close() and yields state='cancelled'."""
    inbox_dir, outbox_dir = _create_minimal_inbox_job(tmp_path, "job_cancel_ws")
    cancel_flag = inbox_dir / "cancel.flag"
    exec_started = threading.Event()
    status_during_delete: list[dict[str, Any]] = []

    def _blocking_execute(kernel, _py_code, _on_output, _idle_timeout, _total_timeout):
        exec_started.set()
        # Block just like real websockets ws.recv() until watchdog calls k.close()!
        unblocked = kernel.closed_event.wait(timeout=10.0)
        assert unblocked, "Watchdog failed to call k.close() to unblock ws.recv!"
        raise RuntimeError("Simulated ConnectionClosed after k.close()")

    def _inspect_delete(_name: str) -> None:
        status_during_delete.append(json.loads((outbox_dir / "status.json").read_text(encoding="utf-8")))

    gd, events = _make_fake_gpudock(
        tmp_path,
        "job_cancel_ws",
        on_solve_execute=_blocking_execute,
        on_delete_runtime=_inspect_delete,
    )
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd)

    def _trigger_cancel() -> None:
        assert exec_started.wait(timeout=5.0)
        cancel_flag.write_text("cancel\n", encoding="utf-8")

    canceller = threading.Thread(target=_trigger_cancel, daemon=True)
    canceller.start()
    try:
        rc = bridge.run_solve_bridge(
            inbox_dir=inbox_dir,
            outbox_dir=outbox_dir,
            repo_dir=Path(__file__).resolve().parent.parent,
            gpu_order="L4",
            mock_bridge=False,
        )
    finally:
        canceller.join(timeout=5.0)

    assert rc == 0
    assert events["interrupted"] == ["kern-1"], "Watchdog MUST call conn.interrupt(kernel_id)!"
    assert "kern-1" in events["kernel_closed"], "Watchdog MUST call k.close() to unblock ws.recv!"
    assert len(events["created"]) == 1
    assert events["deleted"] == events["created"], "Colab runtime MUST be released on cancel!"

    # Before delete_runtime finishes, status.json MUST NOT claim "Colab GPU released"
    assert len(status_during_delete) == 1
    assert "Colab GPU released" not in status_during_delete[0]["message"]

    assert not (outbox_dir / "done.flag").exists()
    st = json.loads((outbox_dir / "status.json").read_text(encoding="utf-8"))
    assert st["state"] == "cancelled", f"Expected cancelled, got {st}"
    assert "Colab GPU released" in st["message"]
    rt_record = json.loads((outbox_dir / "runtime.json").read_text(encoding="utf-8"))
    assert rt_record["released"] is True


def test_blocking_create_runtime_cancelled_via_flag_sweeps_late_materialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prove mid-create cancel catches a runtime that materializes AFTER the first delete_runtime."""
    inbox_dir, outbox_dir = _create_minimal_inbox_job(tmp_path, "job_cancel_create")
    cancel_flag = inbox_dir / "cancel.flag"
    create_started = threading.Event()
    first_delete_seen = threading.Event()
    pre_create_snapshots: list[dict[str, Any]] = []
    during_first_delete_rt_records: list[dict[str, Any]] = []
    captured_ids: list[str] = []

    def _blocking_create(spec, runtime_id: str | None):
        assert runtime_id is not None and runtime_id.startswith("nedo-")
        captured_ids.append(runtime_id)
        # runtime.json MUST ALREADY exist on disk BEFORE create_runtime runs!
        rt_json_path = outbox_dir / "runtime.json"
        assert rt_json_path.is_file(), "runtime.json was not written before create_runtime!"
        pre_create_snapshots.append(json.loads(rt_json_path.read_text(encoding="utf-8")))
        create_started.set()
        # Simulate the real race: backend finishes provisioning AFTER the first delete_runtime already returned 404!
        assert first_delete_seen.wait(timeout=10.0), "Initial defensive delete_runtime never ran!"
        return SimpleNamespace(
            name=f"runtimes/{runtime_id}",
            connection=SimpleNamespace(url="https://fake-colab.local", token="tok"),
            spec=spec,
        )

    def _on_delete(_name: str) -> None:
        if not first_delete_seen.is_set():
            during_first_delete_rt_records.append(
                json.loads((outbox_dir / "runtime.json").read_text(encoding="utf-8"))
            )
            first_delete_seen.set()

    gd, events = _make_fake_gpudock(
        tmp_path,
        "job_cancel_create",
        on_create_runtime=_blocking_create,
        on_delete_runtime=_on_delete,
    )
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd)

    def _trigger_cancel() -> None:
        assert create_started.wait(timeout=5.0)
        cancel_flag.write_text("cancel\n", encoding="utf-8")

    canceller = threading.Thread(target=_trigger_cancel, daemon=True)
    canceller.start()
    try:
        rc = bridge.run_solve_bridge(
            inbox_dir=inbox_dir,
            outbox_dir=outbox_dir,
            repo_dir=Path(__file__).resolve().parent.parent,
            gpu_order="L4",
            sweep_seconds=3.0,
            mock_bridge=False,
        )
    finally:
        first_delete_seen.set()
        canceller.join(timeout=5.0)

    assert rc == 0
    assert len(captured_ids) == 1
    expected_name = f"runtimes/{captured_ids[0]}"

    # Pre-create snapshot must record pending_create=True, released=False
    assert len(pre_create_snapshots) == 1
    snap = pre_create_snapshots[0]
    assert snap["runtime_name"] == expected_name
    assert snap["runtime_id"] == captured_ids[0]
    assert snap["job_id"] == "job_cancel_create"
    assert snap["released"] is False
    assert snap["pending_create"] is True
    assert isinstance(snap["created_at"], float)

    # During first (miss) delete while create is still in-flight, runtime.json MUST remain pending_create=True, released=False
    assert len(during_first_delete_rt_records) == 1
    assert during_first_delete_rt_records[0]["released"] is False
    assert during_first_delete_rt_records[0]["pending_create"] is True

    # Sweep MUST have called delete_runtime again AFTER late materialization and killed the live runtime!
    assert len(events["deleted"]) >= 2
    assert events["deleted_live"] == [expected_name], "Post-create sweep MUST delete the late-arriving runtime!"
    assert expected_name not in events["active_runtimes"], "Late-arriving runtime leaked!"
    assert not (outbox_dir / "done.flag").exists()

    final_rt = json.loads((outbox_dir / "runtime.json").read_text(encoding="utf-8"))
    assert final_rt["runtime_name"] == expected_name
    assert final_rt["released"] is True
    assert final_rt["pending_create"] is False

    st = json.loads((outbox_dir / "status.json").read_text(encoding="utf-8"))
    assert st["state"] == "cancelled"
    assert "Colab GPU released" in st["message"]


def test_blocking_create_runtime_sweep_expiry_keeps_pending_create_unreleased(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If create_runtime never finishes before sweep_seconds expires, MUST NOT mark released=True."""
    inbox_dir, outbox_dir = _create_minimal_inbox_job(tmp_path, "job_cancel_pending_exp")
    cancel_flag = inbox_dir / "cancel.flag"
    create_started = threading.Event()
    unblock_create = threading.Event()

    def _never_finishing_create(spec, runtime_id: str | None):
        create_started.set()
        unblock_create.wait(timeout=10.0)
        return SimpleNamespace(
            name=f"runtimes/{runtime_id}",
            connection=SimpleNamespace(url="https://fake-colab.local", token="tok"),
            spec=spec,
        )

    gd, _events = _make_fake_gpudock(
        tmp_path, "job_cancel_pending_exp", on_create_runtime=_never_finishing_create
    )
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd)

    def _trigger_cancel() -> None:
        assert create_started.wait(timeout=5.0)
        cancel_flag.write_text("cancel\n", encoding="utf-8")

    canceller = threading.Thread(target=_trigger_cancel, daemon=True)
    canceller.start()
    try:
        rc = bridge.run_solve_bridge(
            inbox_dir=inbox_dir,
            outbox_dir=outbox_dir,
            repo_dir=Path(__file__).resolve().parent.parent,
            gpu_order="L4",
            sweep_seconds=0.35,
            mock_bridge=False,
        )
    finally:
        unblock_create.set()
        canceller.join(timeout=5.0)

    assert rc == 0
    final_rt = json.loads((outbox_dir / "runtime.json").read_text(encoding="utf-8"))
    assert final_rt["released"] is False
    assert final_rt["pending_create"] is True
    assert "still pending" in final_rt.get("release_error", "")

    st = json.loads((outbox_dir / "status.json").read_text(encoding="utf-8"))
    assert st["state"] == "cancelled"
    assert "Colab GPU released" not in st["message"]
    assert "still pending" in st["message"]


def test_create_runtime_invalid_argument_fallback_without_runtime_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-B: If backend rejects client runtime_id with INVALID_ARGUMENT, retry SAME GPU without runtime_id."""
    inbox_dir, outbox_dir = _create_minimal_inbox_job(tmp_path, "job_invalid_arg_fb")

    class _InvalidArgErr(RuntimeError):
        status = "INVALID_ARGUMENT"

    def _reject_custom_id_then_accept(spec, runtime_id: str | None):
        if runtime_id is not None:
            raise _InvalidArgErr(f"client runtimeId {runtime_id!r} not accepted")
        return SimpleNamespace(
            name="runtimes/colab-assigned-777",
            connection=SimpleNamespace(url="https://fake-colab.local", token="tok"),
            spec=spec,
        )

    gd, events = _make_fake_gpudock(
        tmp_path, "job_invalid_arg_fb", on_create_runtime=_reject_custom_id_then_accept
    )
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd)

    rc = bridge.run_solve_bridge(
        inbox_dir=inbox_dir,
        outbox_dir=outbox_dir,
        repo_dir=Path(__file__).resolve().parent.parent,
        gpu_order="L4",
        mock_bridge=False,
    )
    assert rc == 0
    # First attempt sent client runtime_id, second retried the SAME GPU without runtime_id
    assert len(events["created_ids"]) == 2
    assert events["created_ids"][0] is not None and events["created_ids"][0].startswith("nedo-")
    assert events["created_ids"][1] is None
    assert events["created"] == ["runtimes/colab-assigned-777"]
    assert events["deleted_live"] == ["runtimes/colab-assigned-777"]
    assert "runtimes/colab-assigned-777" not in events["active_runtimes"]

    rt_record = json.loads((outbox_dir / "runtime.json").read_text(encoding="utf-8"))
    assert rt_record["runtime_name"] == "runtimes/colab-assigned-777"
    assert rt_record["released"] is True
    assert rt_record["pending_create"] is False
    assert (outbox_dir / "done.flag").is_file()
    verify_manifest(outbox_dir)


def test_cli_release_runtime_sweep_catches_late_appearing_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Prove `--release-runtime <name> --sweep-seconds <t>` catches and deletes a late-appearing runtime."""
    target = "runtimes/nedo-late-999"
    first_delete_seen = threading.Event()

    def _on_delete(name: str) -> None:
        if name == target and not first_delete_seen.is_set():
            first_delete_seen.set()

    gd, events = _make_fake_gpudock(tmp_path, "job_sweep_cli", on_delete_runtime=_on_delete)
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd)

    def _materialize_late() -> None:
        assert first_delete_seen.wait(timeout=5.0)
        # Runtime materializes AFTER the initial delete_runtime(allow_missing=True) returned!
        events["active_runtimes"].add(target)

    mat_thread = threading.Thread(target=_materialize_late, daemon=True)
    mat_thread.start()
    try:
        rc = bridge.main(["--release-runtime", target, "--sweep-seconds", "1.5"])
    finally:
        mat_thread.join(timeout=5.0)

    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["runtime_name"] == target
    assert out["caught_late"] is True
    assert out["delete_calls"] >= 2
    assert out["sweep_seconds"] == pytest.approx(1.5)
    assert events["deleted_live"] == [target]
    assert target not in events["active_runtimes"]
    # Existing unrelated runtime must NOT be touched
    assert "runtimes/rt-existing-1" in events["active_runtimes"]


def test_create_runtime_different_name_and_post_create_error_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Server returns a different rt.name than pre-generated runtime_id
    inbox1, outbox1 = _create_minimal_inbox_job(tmp_path, "job_diff_rtname")

    def _different_name_create(spec, _runtime_id):
        return SimpleNamespace(
            name="runtimes/server-assigned-999",
            connection=SimpleNamespace(url="https://fake-colab.local", token="tok"),
            spec=spec,
        )

    gd1, events1 = _make_fake_gpudock(
        tmp_path, "job_diff_rtname", on_create_runtime=_different_name_create
    )
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd1)
    rc1 = bridge.run_solve_bridge(
        inbox_dir=inbox1,
        outbox_dir=outbox1,
        repo_dir=Path(__file__).resolve().parent.parent,
        gpu_order="L4",
        mock_bridge=False,
    )
    assert rc1 == 0
    assert events1["deleted"] == ["runtimes/server-assigned-999"]
    rt1 = json.loads((outbox1 / "runtime.json").read_text(encoding="utf-8"))
    assert rt1["runtime_name"] == "runtimes/server-assigned-999"
    assert rt1["released"] is True
    assert rt1["pending_create"] is False

    # 2. create_runtime raises uncertain error after POST -> sweep runs and keeps pending_create=True if never seen live
    inbox2, outbox2 = _create_minimal_inbox_job(tmp_path, "job_post_create_err")

    def _failing_post_create(_spec, _runtime_id):
        raise RuntimeError("wait_operation timed out after POST")

    gd2, events2 = _make_fake_gpudock(
        tmp_path, "job_post_create_err", on_create_runtime=_failing_post_create
    )
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd2)
    rc2 = bridge.run_solve_bridge(
        inbox_dir=inbox2,
        outbox_dir=outbox2,
        repo_dir=Path(__file__).resolve().parent.parent,
        gpu_order="L4",
        retry_interval=0.0,
        sweep_seconds=0.25,
        mock_bridge=False,
    )
    assert rc2 == 1
    assert len(events2["created_ids"]) == 1
    expected_cleanup = f"runtimes/{events2['created_ids'][0]}"
    assert expected_cleanup in events2["deleted"]
    rt2 = json.loads((outbox2 / "runtime.json").read_text(encoding="utf-8"))
    assert rt2["runtime_name"] == expected_cleanup
    assert rt2["released"] is False
    assert rt2["pending_create"] is True


def test_bootstrap_script_includes_heartbeat_with_cleanup_trap() -> None:
    """P2: _BOOTSTRAP_SH emits periodic heartbeats and traps EXIT to kill the heartbeat cleanly."""
    assert "[bootstrap] heartbeat" in bridge._BOOTSTRAP_SH
    assert "sleep 30" in bridge._BOOTSTRAP_SH
    assert "trap " in bridge._BOOTSTRAP_SH
    assert "EXIT" in bridge._BOOTSTRAP_SH


def test_delete_runtime_failure_records_unreleased_and_does_not_claim_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inbox_dir, outbox_dir = _create_minimal_inbox_job(tmp_path, "job_del_fail")
    monkeypatch.setattr(bridge.time, "sleep", lambda _s: None)

    def _fail_delete(_name: str) -> None:
        raise RuntimeError("503 Service Unavailable")

    gd, _events = _make_fake_gpudock(tmp_path, "job_del_fail", on_delete_runtime=_fail_delete)
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd)

    rc = bridge.run_solve_bridge(
        inbox_dir=inbox_dir,
        outbox_dir=outbox_dir,
        repo_dir=Path(__file__).resolve().parent.parent,
        gpu_order="L4",
        mock_bridge=False,
    )
    assert rc == 0
    rt_record = json.loads((outbox_dir / "runtime.json").read_text(encoding="utf-8"))
    assert rt_record["released"] is False
    assert "503 Service Unavailable" in rt_record["release_error"]

    st = json.loads((outbox_dir / "status.json").read_text(encoding="utf-8"))
    assert "Colab GPU released" not in st["message"]
    assert "release failed" in st["message"]


def test_remote_folder_watcher_failure_surfaces_real_error_in_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prove remote folder_watcher failure message is surfaced cleanly (not 'without manifest.json')."""
    inbox_dir, outbox_dir = _create_minimal_inbox_job(tmp_path, "job_remote_fail")
    real_err = "Non-manifold soft cage: 14 open edges detected"

    def _remote_fail_exec(_kernel, _py_code, on_output, _idle_timeout, _total_timeout):
        if on_output is not None:
            on_output(
                "stdout",
                "__NEDO_STATUS__:"
                + json.dumps(
                    {
                        "job_id": "job_remote_fail",
                        "state": "failed",
                        "progress": 0.0,
                        "message": real_err,
                        "error": real_err,
                    }
                )
                + "\n",
            )
            on_output("stdout", f"__NEDO_REMOTE_FAILED__:{real_err}\n")
        return SimpleNamespace(ok=False, error_text=lambda: "SystemExit: 1")

    gd, events = _make_fake_gpudock(
        tmp_path, "job_remote_fail", on_solve_execute=_remote_fail_exec
    )
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd)

    rc = bridge.run_solve_bridge(
        inbox_dir=inbox_dir,
        outbox_dir=outbox_dir,
        repo_dir=Path(__file__).resolve().parent.parent,
        gpu_order="L4",
        mock_bridge=False,
    )
    assert rc == 1
    assert events["deleted"] == events["created"]
    assert not (outbox_dir / "done.flag").exists()

    st = json.loads((outbox_dir / "status.json").read_text(encoding="utf-8"))
    assert st["state"] == "failed"
    assert real_err in st["message"]
    assert real_err in st["error"]
    assert "without manifest.json" not in st["message"]

    # Also verify remote cancelled passthrough (__NEDO_REMOTE_CANCELLED__ -> state='cancelled', rc=0)
    inbox_rc, outbox_rc = _create_minimal_inbox_job(tmp_path, "job_remote_cancel")

    def _remote_cancel_exec(_kernel, _py_code, on_output, _idle_timeout, _total_timeout):
        if on_output is not None:
            on_output("stdout", "__NEDO_REMOTE_CANCELLED__:Cancelled on worker\n")
        return SimpleNamespace(ok=False, error_text=lambda: "SystemExit: 2")

    gd_rc, events_rc = _make_fake_gpudock(
        tmp_path, "job_remote_cancel", on_solve_execute=_remote_cancel_exec
    )
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd_rc)
    rc_cancel = bridge.run_solve_bridge(
        inbox_dir=inbox_rc,
        outbox_dir=outbox_rc,
        repo_dir=Path(__file__).resolve().parent.parent,
        gpu_order="L4",
        mock_bridge=False,
    )
    assert rc_cancel == 0
    assert events_rc["deleted"] == events_rc["created"]
    assert not (outbox_rc / "done.flag").exists()
    st_rc = json.loads((outbox_rc / "status.json").read_text(encoding="utf-8"))
    assert st_rc["state"] == "cancelled"
    assert "Cancelled on worker" in st_rc["message"]

    # Also verify generated solve_sh compiles cleanly and includes heartbeat + checkpoint fallback + status checks
    assert len(events["solve_scripts"]) == 1
    py_code = events["solve_scripts"][0]
    solve_sh = ""
    for ln in py_code.splitlines():
        if ln.startswith("_script = "):
            solve_sh = ast.literal_eval(ln[len("_script = ") :])
            break
    assert solve_sh, "Could not extract _script from solve py_code"
    m_emb = re.search(r"python3 - <<'PY'\n(.*?)\nPY", solve_sh, flags=re.DOTALL)
    assert m_emb is not None, "Could not locate embedded solve_sh Python script"
    embedded_py = m_emb.group(1)
    compile(embedded_py, "<solve_sh>", "exec")
    assert "threading.Thread" in embedded_py
    assert "__NEDO_HEARTBEAT__:" in embedded_py
    assert "__NEDO_STATUS__:" in embedded_py
    assert "__NEDO_REMOTE_FAILED__:" in embedded_py
    assert "__NEDO_REMOTE_CANCELLED__:" in embedded_py
    assert "2026-12-05.pt" in embedded_py
    assert '"*.pt"' in embedded_py or "'*.pt'" in embedded_py


def test_total_timeout_cli_flag_and_cancel_during_upload_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Verify --total-timeout CLI flag is forwarded to solve Kernel.execute
    inbox1, outbox1 = _create_minimal_inbox_job(tmp_path, "job_timeout_cli")
    gd1, events1 = _make_fake_gpudock(tmp_path, "job_timeout_cli")
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd1)
    rc1 = bridge.main(
        [
            "--inbox-dir",
            str(inbox1),
            "--outbox-dir",
            str(outbox1),
            "--repo-dir",
            str(Path(__file__).resolve().parent.parent),
            "--gpu-order",
            "L4",
            "--total-timeout",
            "7200",
        ]
    )
    assert rc1 == 0
    assert events1["solve_total_timeouts"] == [7200.0]

    # 2. Cancel arriving during upload aborts cleanly and deletes runtime
    inbox2, outbox2 = _create_minimal_inbox_job(tmp_path, "job_cancel_upload")

    def _cancel_on_first_upload(remote_path: str) -> None:
        if "nedo_blender.zip" in remote_path:
            (inbox2 / "cancel.flag").write_text("cancel\n", encoding="utf-8")

    gd2, events2 = _make_fake_gpudock(
        tmp_path, "job_cancel_upload", on_upload=_cancel_on_first_upload
    )
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd2)
    rc2 = bridge.run_solve_bridge(
        inbox_dir=inbox2,
        outbox_dir=outbox2,
        repo_dir=Path(__file__).resolve().parent.parent,
        gpu_order="L4",
        mock_bridge=False,
    )
    assert rc2 == 0
    assert events2["uploads"] == ["content/nedo_blender.zip"]
    assert events2["deleted"] == events2["created"]
    assert json.loads((outbox2 / "status.json").read_text(encoding="utf-8"))["state"] == "cancelled"

    # 3. Cancel arriving during download aborts before extracting/committing done.flag
    inbox3, outbox3 = _create_minimal_inbox_job(tmp_path, "job_cancel_download")

    def _cancel_on_download(_remote_path: str) -> None:
        (inbox3 / "cancel.flag").write_text("cancel\n", encoding="utf-8")

    gd3, events3 = _make_fake_gpudock(
        tmp_path, "job_cancel_download", on_download=_cancel_on_download
    )
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd3)
    rc3 = bridge.run_solve_bridge(
        inbox_dir=inbox3,
        outbox_dir=outbox3,
        repo_dir=Path(__file__).resolve().parent.parent,
        gpu_order="L4",
        mock_bridge=False,
    )
    assert rc3 == 0
    assert events3["deleted"] == events3["created"]
    assert not (outbox3 / "done.flag").exists()
    assert json.loads((outbox3 / "status.json").read_text(encoding="utf-8"))["state"] == "cancelled"
