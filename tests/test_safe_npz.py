# SPDX-License-Identifier: Apache-2.0
"""Security and regression tests for unified safe NPZ loading (CWE-409 defense)."""

from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import secrets
import socket
import stat
import struct
import subprocess
import sys
import tracemalloc
from types import ModuleType, SimpleNamespace
import warnings
import zipfile

import numpy as np
import pytest

from nedo_hybrid import live_protocol as lp
from nedo_hybrid.manifest import CONFIG_JSON_KEY, load_job_npz, save_job_npz
from nedo_hybrid.safe_npz import (
    DEFAULT_JOB_MAX_MEMBERS,
    DEFAULT_LIVE_MODEL_MAX_MEMBERS,
    DEFAULT_MAX_META_JSON_BYTES,
    open_safe_npz,
    validate_npz_archive,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKER_SCRIPT = REPO_ROOT / "worker" / "live_preview_worker.py"


def _make_deflate_bomb_npz(
    path: Path,
    *,
    member_name: str = "meta_json.npy",
    uncompressed_mib: int = 140,
) -> Path:
    """Create a ~140 KiB DEFLATE .npz whose single .npy member expands to ``uncompressed_mib`` MiB."""
    header_buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        header_buf,
        {
            "descr": "|u1",
            "fortran_order": False,
            "shape": (uncompressed_mib * 1024 * 1024,),
        },
    )
    chunk = b" " * (1024 * 1024)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        with zf.open(member_name, "w", force_zip64=True) as entry:
            entry.write(header_buf.getvalue())
            for _ in range(uncompressed_mib):
                entry.write(chunk)
    return path


def _patch_zip_declared_file_size(zip_path: Path, forged_size: int) -> None:
    """Patch local file header and central directory uncompressed size fields in a single-entry ZIP."""
    raw = bytearray(zip_path.read_bytes())

    # Local file header: signature PK\x03\x04, uncompressed_size at offset 22 (4 bytes LE)
    lfh = raw.find(b"PK\x03\x04")
    assert lfh == 0
    struct.pack_into("<I", raw, lfh + 22, forged_size)

    # Central directory header: signature PK\x01\x02, uncompressed_size at offset 24 (4 bytes LE)
    cdh = raw.find(b"PK\x01\x02")
    assert cdh > 0
    struct.pack_into("<I", raw, cdh + 24, forged_size)

    zip_path.write_bytes(bytes(raw))


def _make_forged_size_bomb_npz(
    path: Path,
    *,
    member_name: str = "meta_json.npy",
    header_shape: tuple[int, ...],
    payload_mib: int = 20,
    forged_file_size: int = 1024,
) -> Path:
    """Create a DEFLATE .npz whose ZIP headers lie about ``file_size`` (forged small value)."""
    header_buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        header_buf,
        {"descr": "|u1", "fortran_order": False, "shape": header_shape},
    )
    chunk = b" " * (1024 * 1024)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        with zf.open(member_name, "w", force_zip64=False) as entry:
            entry.write(header_buf.getvalue())
            for _ in range(payload_mib):
                entry.write(chunk)

    _patch_zip_declared_file_size(path, forged_file_size)
    return path


def test_load_live_model_npz_rejects_140mib_deflate_bomb_under_16mib(tmp_path: Path) -> None:
    """Acceptance test: 140 KiB DEFLATE -> 140 MiB meta_json.npy rejected with peak < 16 MiB."""
    bomb_path = _make_deflate_bomb_npz(tmp_path / "bomb_live_model.npz", member_name="meta_json.npy", uncompressed_mib=140)
    assert bomb_path.stat().st_size < 512 * 1024

    tracemalloc.start()
    try:
        with pytest.raises(lp.LiveProtocolValidationError):
            lp.load_live_model_npz(bomb_path)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 16 * 1024 * 1024, f"Peak traced memory too high: {peak / (1024 * 1024):.2f} MiB"


def test_worker_init_rejects_140mib_deflate_bomb_with_low_memory(tmp_path: Path) -> None:
    """live_preview_worker.py --backend mock INIT rejects 140 MiB bomb before decompression."""
    bomb_path = _make_deflate_bomb_npz(tmp_path / "worker_bomb.npz", member_name="meta_json.npy", uncompressed_mib=140)
    token = secrets.token_hex(16)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    srv.settimeout(15.0)

    env = os.environ.copy()
    env[lp.TOKEN_ENV_VAR] = token
    proc = subprocess.Popen(
        [
            sys.executable,
            str(WORKER_SCRIPT),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--shm-name",
            f"nedo_bomb_test_{secrets.token_hex(4)}",
            "--backend",
            "mock",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        conn, _ = srv.accept()
        conn.settimeout(15.0)
        try:
            with conn.makefile("r", encoding="utf-8", newline="\n") as rfile:
                hello_line = rfile.readline()
                assert hello_line, "Worker closed before HELLO"
                hello = json.loads(hello_line)
                assert hello["type"] == "HELLO"
                assert hello["token"] == token

                init_msg = {
                    "type": "INIT",
                    "req_id": 1,
                    "protocol_version": lp.CONTROL_PROTOCOL_VERSION,
                    "generation": 1,
                    "topology_hash": "0" * 64,
                    "model_npz_path": str(bomb_path),
                    "backend": "mock",
                }
                conn.sendall((json.dumps(init_msg) + "\n").encode("utf-8"))

                resp_line = rfile.readline()
                assert resp_line, "Worker closed without ERROR response"
                resp = json.loads(resp_line)
                assert resp["type"] == "ERROR", f"Expected ERROR response, got {resp}"

                # Check Linux VmHWM if available: must stay far below the 350 MiB regression baseline.
                status_path = Path(f"/proc/{proc.pid}/status")
                if status_path.is_file():
                    for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
                        if line.startswith("VmHWM:"):
                            hwm_kib = int(line.split()[1])
                            assert hwm_kib < 180 * 1024, f"Worker VmHWM too high: {hwm_kib / 1024:.1f} MiB"
                            break

                conn.sendall((json.dumps({"type": "STOP", "req_id": 2}) + "\n").encode("utf-8"))
        finally:
            conn.close()
    finally:
        srv.close()
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()


def test_job_npz_and_blender_callers_reject_deflate_bomb_under_16mib(tmp_path: Path) -> None:
    """load_job_npz, deep_preflight._load_job, importer._resolve_exported_frame_start, and _PREPARE_WORKER_CODE."""
    inbox_dir = tmp_path / "inbox" / "job_bomb"
    outbox_dir = tmp_path / "outbox" / "job_bomb"
    inbox_dir.mkdir(parents=True)
    outbox_dir.mkdir(parents=True)
    bomb_job = _make_deflate_bomb_npz(inbox_dir / "job.npz", member_name="config_json.npy", uncompressed_mib=140)

    # 1. nedo_hybrid.manifest.load_job_npz
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="max_member_bytes|max_uncompressed_bytes"):
            load_job_npz(bomb_job)
        _, peak_manifest = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_manifest < 16 * 1024 * 1024

    # 2 & 3. blender_nedo.deep_preflight._load_job and blender_nedo.importer._resolve_exported_frame_start
    # Load via a lightweight package stub so this test runs cleanly without Blender's bpy runtime.
    pkg_name = "_test_blender_nedo_pkg"
    pkg = ModuleType(pkg_name)
    pkg.__path__ = [str(REPO_ROOT / "blender_nedo")]
    class _FakeVector:
        def __init__(self, coords=(0.0, 0.0, 0.0)):
            self._coords = tuple(coords)

        def normalized(self):
            return self

    mathutils_mod = ModuleType("mathutils")
    mathutils_mod.Matrix = object
    mathutils_mod.Vector = _FakeVector
    mathutils_mod.kdtree = SimpleNamespace(KDTree=object)
    bvhtree_mod = ModuleType("mathutils.bvhtree")
    bvhtree_mod.BVHTree = object
    mathutils_mod.bvhtree = bvhtree_mod
    stub_mods = {
        "bpy": SimpleNamespace(types=SimpleNamespace(Context=object, Object=object)),
        "bmesh": SimpleNamespace(),
        "mathutils": mathutils_mod,
        "mathutils.bvhtree": bvhtree_mod,
    }
    saved_stubs = {k: sys.modules.get(k) for k in stub_mods}
    for k, stub in stub_mods.items():
        if k not in sys.modules:
            sys.modules[k] = stub
    sys.modules[pkg_name] = pkg
    try:
        deep_preflight = importlib.import_module(f"{pkg_name}.deep_preflight")
        importer = importlib.import_module(f"{pkg_name}.importer")

        tracemalloc.start()
        try:
            with pytest.raises(ValueError, match="max_member_bytes|max_uncompressed_bytes"):
                deep_preflight._load_job(inbox_dir)
            _, peak_dp = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak_dp < 16 * 1024 * 1024

        settings = SimpleNamespace(frame_start=42)
        tracemalloc.start()
        try:
            fs = importer._resolve_exported_frame_start(outbox_dir, {}, "job_bomb", settings)
            _, peak_imp = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert fs == 42.0
        assert peak_imp < 16 * 1024 * 1024

        # Verify legitimate job.npz still loads cleanly through both Blender callers
        good_inbox = tmp_path / "inbox" / "job_ok"
        good_outbox = tmp_path / "outbox" / "job_ok"
        good_inbox.mkdir(parents=True)
        good_outbox.mkdir(parents=True)
        save_job_npz(
            good_inbox / "job.npz",
            {"body_frames": np.zeros((2, 4, 3), dtype=np.float32)},
            {"frame_start": 17},
        )
        cfg_ok, arrs_ok = deep_preflight._load_job(good_inbox)
        assert cfg_ok == {"frame_start": 17}
        assert arrs_ok["body_frames"].shape == (2, 4, 3)
        assert importer._resolve_exported_frame_start(good_outbox, {}, "job_ok", settings) == 17.0
    finally:
        for mod_key in list(sys.modules):
            if mod_key == pkg_name or mod_key.startswith(f"{pkg_name}."):
                sys.modules.pop(mod_key, None)
        for k, prev in saved_stubs.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev

    # 4. blender_nedo.live_preview._PREPARE_WORKER_CODE
    lp_src = (REPO_ROOT / "blender_nedo" / "live_preview.py").read_text(encoding="utf-8")
    ns: dict[str, object] = {}
    start_idx = lp_src.index('_PREPARE_WORKER_CODE = r"""')
    end_idx = lp_src.index('"""\n', start_idx + 27) + 4
    exec(lp_src[start_idx:end_idx], ns)
    prepare_code = str(ns["_PREPARE_WORKER_CODE"])

    bomb_raw = _make_deflate_bomb_npz(tmp_path / "raw_rest_bomb.npz", member_name="meta_json.npy", uncompressed_mib=140)
    out_npz = tmp_path / "out_prepared.npz"
    proc = subprocess.run(
        [sys.executable, "-c", prepare_code, str(REPO_ROOT), str(bomb_raw), str(out_npz)],
        capture_output=True,
        text=True,
        timeout=30.0,
    )
    assert proc.returncode != 0
    assert not out_npz.exists()
    assert "max_member_bytes" in proc.stderr or "max_uncompressed_bytes" in proc.stderr


def test_validate_npz_archive_member_count_and_metadata_guards(tmp_path: Path) -> None:
    """Reject excessive member counts, duplicates, encryption, bad compression, symlinks, traversal, non-.npy."""
    # 1. Excessive member count
    many_path = tmp_path / "many.npz"
    tiny_npy = io.BytesIO()
    np.save(tiny_npy, np.zeros(1, dtype=np.uint8), allow_pickle=False)
    tiny_bytes = tiny_npy.getvalue()
    with zipfile.ZipFile(many_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for i in range(12):
            zf.writestr(f"a_{i}.npy", tiny_bytes)
    with pytest.raises(ValueError, match="max_members"):
        validate_npz_archive(
            many_path,
            max_compressed_bytes=10 * 1024 * 1024,
            max_uncompressed_bytes=10 * 1024 * 1024,
            max_members=10,
        )

    # 2. Duplicate member names
    dup_path = tmp_path / "dup.npz"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(dup_path, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("x.npy", tiny_bytes)
            zf.writestr("x.npy", tiny_bytes)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_npz_archive(
            dup_path,
            max_compressed_bytes=1024 * 1024,
            max_uncompressed_bytes=1024 * 1024,
            max_members=16,
        )

    # 3. Encrypted flag bit (flag_bits & 1)
    enc_path = tmp_path / "enc.npz"
    with zipfile.ZipFile(enc_path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("x.npy", tiny_bytes)
    raw_enc = bytearray(enc_path.read_bytes())
    cdh = raw_enc.find(b"PK\x01\x02")
    assert cdh > 0
    struct.pack_into("<H", raw_enc, 6, struct.unpack_from("<H", raw_enc, 6)[0] | 1)
    struct.pack_into("<H", raw_enc, cdh + 8, struct.unpack_from("<H", raw_enc, cdh + 8)[0] | 1)
    enc_path.write_bytes(bytes(raw_enc))
    with pytest.raises(ValueError, match="Encrypted"):
        validate_npz_archive(
            enc_path,
            max_compressed_bytes=1024 * 1024,
            max_uncompressed_bytes=1024 * 1024,
            max_members=16,
        )

    # 4. Non-regular file attribute (symlink)
    sym_path = tmp_path / "symlink.npz"
    with zipfile.ZipFile(sym_path, "w", compression=zipfile.ZIP_STORED) as zf:
        info = zipfile.ZipInfo("x.npy")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, tiny_bytes)
    with pytest.raises(ValueError, match="Non-regular"):
        validate_npz_archive(
            sym_path,
            max_compressed_bytes=1024 * 1024,
            max_uncompressed_bytes=1024 * 1024,
            max_members=16,
        )

    # 5. Path traversal & non-.npy member
    for bad_name, pattern in (
        ("../evil.npy", "Unsafe path component"),
        ("/abs.npy", "Unsafe NPZ member filename"),
        ("sub\\win.npy", "Backslashes"),
        ("C:/evil.npy", "drive-qualified|Unsafe"),
        ("readme.txt", "non-\\.npy"),
    ):
        bad_path = tmp_path / f"bad_{abs(hash(bad_name))}.npz"
        with zipfile.ZipFile(bad_path, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr(bad_name, tiny_bytes)
        # zipfile normalizes native Windows separators on write. Make the
        # archive's actual local and central names malicious so the original
        # rejection assertion exercises the same raw backslash on all OSes.
        if "\\" in bad_name:
            raw = bad_path.read_bytes()
            native_name = bad_name.replace("\\", "/").encode("ascii")
            malicious_name = bad_name.encode("ascii")
            if native_name in raw:
                assert raw.count(native_name) == 2
                bad_path.write_bytes(raw.replace(native_name, malicious_name))
        with pytest.raises(ValueError, match=pattern):
            validate_npz_archive(
                bad_path,
                max_compressed_bytes=1024 * 1024,
                max_uncompressed_bytes=1024 * 1024,
                max_members=16,
            )

    # 6. Unsupported compression method (BZIP2)
    bz2_path = tmp_path / "bz2.npz"
    try:
        with zipfile.ZipFile(bz2_path, "w", compression=zipfile.ZIP_BZIP2) as zf:
            zf.writestr("x.npy", tiny_bytes)
    except RuntimeError:
        pass
    else:
        with pytest.raises(ValueError, match="compression type"):
            validate_npz_archive(
                bz2_path,
                max_compressed_bytes=1024 * 1024,
                max_uncompressed_bytes=1024 * 1024,
                max_members=16,
            )

    # 7. Per-member cap on meta_json (5 MiB > 4 MiB default cap, even when total < 128 MiB)
    big_meta = _make_deflate_bomb_npz(tmp_path / "big_meta.npz", member_name="meta_json.npy", uncompressed_mib=5)
    with pytest.raises(lp.LiveProtocolValidationError, match="max_member_bytes"):
        lp.load_live_model_npz(big_meta)


def test_forged_zip_file_size_header_bypass_rejected_under_16mib(tmp_path: Path) -> None:
    """Defeat forged ZIP central directory file_size headers both before allocation and during streaming."""
    # Case A: forged file_size=1024, NPY header claims 20 MiB array
    forged_big_shape = _make_forged_size_bomb_npz(
        tmp_path / "forged_big_shape.npz",
        member_name="meta_json.npy",
        header_shape=(20 * 1024 * 1024,),
        payload_mib=20,
        forged_file_size=1024,
    )
    tracemalloc.start()
    try:
        with pytest.raises(lp.LiveProtocolValidationError):
            lp.load_live_model_npz(forged_big_shape)
        _, peak_a = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_a < 16 * 1024 * 1024

    # Case B: forged file_size=1024, NPY header claims small 16-byte array + 20 MiB trailing stream
    forged_trailing = _make_forged_size_bomb_npz(
        tmp_path / "forged_trailing.npz",
        member_name="meta_json.npy",
        header_shape=(16,),
        payload_mib=20,
        forged_file_size=1024,
    )
    tracemalloc.start()
    try:
        with pytest.raises(lp.LiveProtocolValidationError):
            lp.load_live_model_npz(forged_trailing)
        _, peak_b = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_b < 16 * 1024 * 1024


def test_oversized_npy_header_rejected(tmp_path: Path) -> None:
    """Reject NPY headers larger than max_header_size=4096."""
    # Construct a v2.0 NPY header with 5000 bytes of padding
    hdr_dict = b"{'descr': '|u1', 'fortran_order': False, 'shape': (1,), }"
    padded = hdr_dict + b" " * (5000 - len(hdr_dict) - 1) + b"\n"
    raw_npy = b"\x93NUMPY\x02\x00" + struct.pack("<I", len(padded)) + padded + b"\x00"

    npz_path = tmp_path / "huge_header.npz"
    with zipfile.ZipFile(npz_path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("a.npy", raw_npy)

    with open_safe_npz(
        npz_path,
        max_compressed_bytes=1024 * 1024,
        max_uncompressed_bytes=1024 * 1024,
        max_members=16,
    ) as z:
        with pytest.raises(ValueError, match="header"):
            _ = z["a"]


def test_blender_nedo_safe_npz_standalone_fallback(tmp_path: Path) -> None:
    """Verify blender_nedo.safe_npz works identically when nedo_hybrid is not importable."""
    bomb_path = _make_deflate_bomb_npz(tmp_path / "standalone_bomb.npz", member_name="config_json.npy", uncompressed_mib=140)
    valid_path = save_job_npz(
        tmp_path / "valid_job.npz",
        {"body_frames": np.zeros((2, 3, 3), dtype=np.float32)},
        {"frame_start": 10},
    )

    class _BlockNedoHybrid:
        def find_spec(self, fullname: str, path=None, target=None):
            if fullname == "nedo_hybrid" or fullname.startswith("nedo_hybrid."):
                raise ImportError("blocked for standalone test")
            return None

    blocker = _BlockNedoHybrid()
    saved_modules = {
        k: v for k, v in sys.modules.items() if k == "nedo_hybrid" or k.startswith("nedo_hybrid.")
    }
    for k in saved_modules:
        sys.modules.pop(k, None)
    sys.meta_path.insert(0, blocker)
    try:
        spec = importlib.util.spec_from_file_location(
            "_standalone_blender_safe_npz",
            REPO_ROOT / "blender_nedo" / "safe_npz.py",
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Rejects bomb under 16 MiB
        tracemalloc.start()
        try:
            with pytest.raises(ValueError):
                mod.open_safe_npz(
                    bomb_path,
                    max_compressed_bytes=2_000_000_000,
                    max_uncompressed_bytes=2_000_000_000,
                    max_members=DEFAULT_JOB_MAX_MEMBERS,
                    max_member_bytes={"config_json": DEFAULT_MAX_META_JSON_BYTES},
                )
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 16 * 1024 * 1024

        # Loads valid job cleanly
        with mod.open_safe_npz(
            valid_path,
            max_compressed_bytes=2_000_000_000,
            max_uncompressed_bytes=2_000_000_000,
            max_members=DEFAULT_JOB_MAX_MEMBERS,
            max_member_bytes={"config_json": DEFAULT_MAX_META_JSON_BYTES},
        ) as z:
            cfg = json.loads(np.asarray(z[CONFIG_JSON_KEY]).tobytes().decode("utf-8"))
            assert cfg == {"frame_start": 10}
            assert z["body_frames"].shape == (2, 3, 3)
    finally:
        sys.meta_path.remove(blocker)
        sys.modules.update(saved_modules)


def test_deep_preflight_standalone_import_without_package_or_nedo_hybrid(tmp_path: Path) -> None:
    """deep_preflight.py can be loaded standalone via spec_from_file_location without nedo_hybrid."""
    _make_deflate_bomb_npz(
        tmp_path / "job.npz",
        member_name=f"{CONFIG_JSON_KEY}.npy",
        uncompressed_mib=140,
    )

    class _BlockNedoHybrid:
        def find_spec(self, fullname: str, path=None, target=None):
            if fullname == "nedo_hybrid" or fullname.startswith("nedo_hybrid."):
                raise ImportError("blocked for standalone deep_preflight test")
            return None

    blocker = _BlockNedoHybrid()
    saved_modules = {
        k: v for k, v in sys.modules.items() if k == "nedo_hybrid" or k.startswith("nedo_hybrid.")
    }
    for k in saved_modules:
        sys.modules.pop(k, None)
    sys.meta_path.insert(0, blocker)
    try:
        spec = importlib.util.spec_from_file_location(
            "_standalone_deep_preflight_test",
            REPO_ROOT / "blender_nedo" / "deep_preflight.py",
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with pytest.raises(ValueError):
            mod._load_job(tmp_path)
    finally:
        sys.meta_path.remove(blocker)
        sys.modules.update(saved_modules)

