"""CPU unit tests for coordinates, PC2 cache I/O, SHA-256 manifests, and pickle-free NPZ."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

import nedo_hybrid
from nedo_hybrid.coords import (
    BL_TO_NEDO_MATRIX,
    NEDO_TO_BL_MATRIX,
    bl_to_nedo,
    local_to_world_frames,
    nedo_to_bl,
    nedo_world_to_bl_local_frames,
    world_to_local_frames,
)
from nedo_hybrid.manifest import (
    load_job_npz,
    save_job_npz,
    sha256_file,
    validate_safe_job_id,
    verify_manifest,
    write_manifest,
)
from nedo_hybrid.pc2 import PC2_HEADER_SIZE, PC2_MAGIC, read_pc2, write_pc2


def test_cpu_only_import_does_not_require_gpu_libs():
    """Importing nedo_hybrid must never eagerly pull in torch/warp/triton."""
    assert hasattr(nedo_hybrid, "bl_to_nedo")
    assert hasattr(nedo_hybrid, "write_pc2")
    assert hasattr(nedo_hybrid, "verify_manifest")
    assert hasattr(nedo_hybrid, "sanitize_cloth_mesh")
    assert hasattr(nedo_hybrid, "tetrahedralize_cage")
    # Exercise a fresh interpreter. Other tests may explicitly load the optional CPU backend.
    subprocess.run(
        [sys.executable, "-c", "import sys, nedo_hybrid; "
         "assert not {'warp', 'torch', 'triton'}.intersection(sys.modules)"],
        cwd=Path(__file__).resolve().parents[1], check=True,
    )
    with pytest.raises(AttributeError):
        getattr(nedo_hybrid, "nonexistent_symbol_xyz")


def test_pyproject_toml_valid_apache2():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert data["project"]["name"] == "nedo-character-physics"
    assert data["project"]["license"]["text"] == "Apache-2.0"
    assert "nedo_hybrid*" in data["tool"]["setuptools"]["packages"]["find"]["include"]
    assert "worker*" in data["tool"]["setuptools"]["packages"]["find"]["include"]


def test_coords_orthonormal_and_right_handed():
    np.testing.assert_allclose(BL_TO_NEDO_MATRIX.T @ BL_TO_NEDO_MATRIX, np.eye(3), atol=1e-15)
    np.testing.assert_allclose(BL_TO_NEDO_MATRIX @ NEDO_TO_BL_MATRIX, np.eye(3), atol=1e-15)
    assert np.isclose(np.linalg.det(BL_TO_NEDO_MATRIX), 1.0, atol=1e-15)
    assert np.isclose(np.linalg.det(NEDO_TO_BL_MATRIX), 1.0, atol=1e-15)

    # Blender gravity (0, 0, -9.81) -> NeDO gravity (0, -9.81, 0)
    g_bl = np.array([0.0, 0.0, -9.81], dtype=np.float64)
    g_nedo = bl_to_nedo(g_bl)
    np.testing.assert_allclose(g_nedo, np.array([0.0, -9.81, 0.0]), atol=1e-15)

    # Right-handedness: cross(R e_x, R e_y) == R e_z
    ex, ey, ez = bl_to_nedo(np.eye(3, dtype=np.float64))
    np.testing.assert_allclose(np.cross(ex, ey), ez, atol=1e-15)


@pytest.mark.parametrize("shape", [(3,), (17, 3), (5, 11, 3), (2, 3, 4, 3), (0, 3)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_coords_roundtrip_arbitrary_shapes(shape, dtype):
    rng = np.random.default_rng(42)
    pts = rng.normal(size=shape).astype(dtype)
    converted = bl_to_nedo(pts)
    assert converted.shape == pts.shape
    assert converted.dtype == dtype
    recovered = nedo_to_bl(converted)
    assert recovered.dtype == dtype
    np.testing.assert_allclose(recovered, pts, atol=1e-6 if dtype == np.float32 else 1e-15)

    # Matches explicit matrix formula (x, y, z) -> (x, z, -y)
    if pts.size > 0:
        expected = pts @ BL_TO_NEDO_MATRIX.T.astype(dtype)
        np.testing.assert_allclose(converted, expected, atol=1e-6)


def test_coords_preserves_signed_tet_volume():
    tet_bl = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    tet_nedo = bl_to_nedo(tet_bl)
    vol_bl = np.linalg.det(tet_bl[1:] - tet_bl[0]) / 6.0
    vol_nedo = np.linalg.det(tet_nedo[1:] - tet_nedo[0]) / 6.0
    assert np.isclose(vol_bl, vol_nedo, atol=1e-15)
    assert vol_nedo > 0.0


def test_world_local_frames_roundtrip():
    rng = np.random.default_rng(7)
    t_frames, n_verts = 6, 32
    local_pts = rng.normal(scale=0.5, size=(t_frames, n_verts, 3)).astype(np.float32)

    world_mats = np.zeros((t_frames, 4, 4), dtype=np.float64)
    inv_world_mats = np.zeros((t_frames, 4, 4), dtype=np.float64)
    for t in range(t_frames):
        # Random orthogonal rotation (det=+1) + non-uniform scale + translation
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        scale = np.diag([1.0 + 0.1 * t, 0.9, 1.1])
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = q @ scale
        m[:3, 3] = rng.uniform(-5.0, 5.0, size=3)
        world_mats[t] = m
        inv_world_mats[t] = np.linalg.inv(m)

    world_pts = local_to_world_frames(local_pts, world_mats)
    assert world_pts.dtype == np.float32
    assert world_pts.shape == (t_frames, n_verts, 3)

    recovered = world_to_local_frames(world_pts, inv_world_mats)
    assert recovered.dtype == np.float32
    np.testing.assert_allclose(recovered, local_pts, atol=1e-5)

    # Full NeDO world -> Blender local pipeline
    world_nedo = bl_to_nedo(world_pts)
    recovered_from_nedo = nedo_world_to_bl_local_frames(world_nedo, inv_world_mats)
    np.testing.assert_allclose(recovered_from_nedo, local_pts, atol=1e-5)


def test_coords_validation_errors():
    with pytest.raises(ValueError):
        bl_to_nedo(np.zeros((4, 2)))
    with pytest.raises(ValueError):
        world_to_local_frames(np.zeros((3, 5, 3)), np.eye(4)[None, :, :])
    bad = np.zeros((2, 4, 3), dtype=np.float32)
    bad[0, 1, 2] = np.nan
    with pytest.raises(ValueError):
        world_to_local_frames(bad, np.broadcast_to(np.eye(4), (2, 4, 4)))


def test_pc2_roundtrip_and_exact_binary_header(tmp_path: Path):
    rng = np.random.default_rng(123)
    frames = rng.normal(size=(7, 19, 3)).astype(np.float32)
    pc2_path = tmp_path / "cloth_0.pc2"

    written = write_pc2(pc2_path, frames, start_frame=0.0, sample_rate=1.0)
    assert written == pc2_path

    raw = pc2_path.read_bytes()
    assert len(raw) == PC2_HEADER_SIZE + 7 * 19 * 3 * 4
    magic, ver, n_pts, start_f, rate_f, n_samp = struct.unpack("<12siiffi", raw[:32])
    assert magic == PC2_MAGIC
    assert ver == 1
    assert n_pts == 19
    assert start_f == pytest.approx(0.0)
    assert rate_f == pytest.approx(1.0)
    assert n_samp == 7

    header, loaded = read_pc2(pc2_path)
    assert header == {
        "magic": "POINTCACHE2",
        "file_version": 1,
        "num_points": 19,
        "start_frame": 0.0,
        "sample_rate": 1.0,
        "num_samples": 7,
    }
    assert loaded.dtype == np.float32
    np.testing.assert_array_equal(loaded, frames)


def test_pc2_rejects_corrupt_and_invalid_inputs(tmp_path: Path):
    good_frames = np.ones((3, 4, 3), dtype=np.float32)
    p = write_pc2(tmp_path / "valid.pc2", good_frames)
    raw = bytearray(p.read_bytes())

    # 1. Bad magic
    bad_magic = tmp_path / "bad_magic.pc2"
    bm = bytearray(raw)
    bm[:12] = b"NOTACACHE2!\x00"
    bad_magic.write_bytes(bm)
    with pytest.raises(ValueError, match="magic"):
        read_pc2(bad_magic)

    # 2. Bad version
    bad_ver = tmp_path / "bad_ver.pc2"
    bv = bytearray(raw)
    struct.pack_into("<i", bv, 12, 2)
    bad_ver.write_bytes(bv)
    with pytest.raises(ValueError, match="fileVersion"):
        read_pc2(bad_ver)

    # 3. Truncated file
    trunc = tmp_path / "trunc.pc2"
    trunc.write_bytes(raw[:-4])
    with pytest.raises(ValueError, match="byte size mismatch"):
        read_pc2(trunc)

    # 4. Trailing extra bytes
    extra = tmp_path / "extra.pc2"
    extra.write_bytes(bytes(raw) + b"\x00\x00\x00\x00")
    with pytest.raises(ValueError, match="byte size mismatch"):
        read_pc2(extra)

    # 5. NaN injected into payload
    nan_pc2 = tmp_path / "nan.pc2"
    bn = bytearray(raw)
    struct.pack_into("<f", bn, 32, float("nan"))
    nan_pc2.write_bytes(bn)
    with pytest.raises(ValueError, match="NaN"):
        read_pc2(nan_pc2)

    # 6. Write validation: NaN, float64 overflow, wrong shape, bad rate
    bad_arr = good_frames.copy()
    bad_arr[1, 0, 2] = np.inf
    with pytest.raises(ValueError):
        write_pc2(tmp_path / "inf.pc2", bad_arr)
    with pytest.raises(ValueError):
        write_pc2(tmp_path / "overflow.pc2", np.full((2, 2, 3), 1e100, dtype=np.float64))
    with pytest.raises(ValueError):
        write_pc2(tmp_path / "shape.pc2", np.zeros((4, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        write_pc2(tmp_path / "rate.pc2", good_frames, sample_rate=0.0)


def test_manifest_roundtrip_and_tamper_detection(tmp_path: Path):
    f1 = tmp_path / "job.npz"
    f2 = tmp_path / "metrics.json"
    f1.write_bytes(b"binary-payload-1234567890")
    f2.write_text('{"ok": true}\n', encoding="utf-8")

    expected_sha = hashlib.sha256(b"binary-payload-1234567890").hexdigest()
    assert sha256_file(f1) == expected_sha

    m_path = write_manifest(tmp_path, ["job.npz", "metrics.json"], job_id="job_abc-123")
    assert m_path == tmp_path / "manifest.json"

    verified = verify_manifest(tmp_path)
    assert verified["job_id"] == "job_abc-123"
    assert verified["version"] == 1
    assert len(verified["files"]) == 2
    assert verified["files"][0]["sha256"] == expected_sha

    # Tamper same size (1-byte flip) -> SHA-256 mismatch
    f1.write_bytes(b"binary-payload-1234567891")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_manifest(tmp_path)

    # Tamper size -> size mismatch
    f1.write_bytes(b"short")
    with pytest.raises(ValueError, match="Size mismatch"):
        verify_manifest(tmp_path)

    # Delete listed file -> missing file ValueError
    f1.unlink()
    with pytest.raises(ValueError, match="missing"):
        verify_manifest(tmp_path)


@pytest.mark.parametrize(
    "bad_name",
    [
        "../outside.txt",
        "sub/../../outside.txt",
        "/etc/passwd",
        "C:/Windows/win.ini",
        r"sub\file.pc2",
        "./job.npz",
        "",
    ],
)
def test_manifest_rejects_path_traversal(tmp_path: Path, bad_name: str):
    (tmp_path / "dummy.bin").write_bytes(b"abc")
    with pytest.raises(ValueError):
        write_manifest(tmp_path, [bad_name], job_id="job_1")

    # Also verify tampered manifest.json on disk is rejected
    fake_manifest = {
        "job_id": "job_1",
        "version": 1,
        "files": [{"name": bad_name, "size": 3, "sha256": "0" * 64}],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(fake_manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        verify_manifest(tmp_path)


def test_validate_safe_job_id():
    assert validate_safe_job_id("job_01-abc.v2") == "job_01-abc.v2"
    for bad in ("", ".", "..", "../escape", "a/b", r"a\b", "bad id"):
        with pytest.raises(ValueError):
            validate_safe_job_id(bad)


def test_job_npz_pickle_free_roundtrip_and_limits(tmp_path: Path):
    cfg = {
        "schema_version": 1,
        "job_id": "job_zh_测试",
        "fps": 30.0,
        "cloths": [{"name": "连衣裙", "density": 0.22}],
    }
    arrs = {
        "body_frames": np.arange(24, dtype=np.float32).reshape(2, 4, 3),
        "body_faces": np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
        "cloth_0_pin_mask": np.array([True, False, False, True], dtype=bool),
    }
    npz_path = save_job_npz(tmp_path / "job.npz", arrs, cfg)

    # Confirm raw NPZ loads cleanly with allow_pickle=False and uint8 config_json
    with np.load(npz_path, allow_pickle=False) as raw:
        assert raw["config_json"].dtype == np.uint8
        assert raw["config_json"].ndim == 1

    loaded_cfg, loaded_arrs = load_job_npz(npz_path)
    assert loaded_cfg == cfg
    assert set(loaded_arrs.keys()) == set(arrs.keys())
    for k, v in arrs.items():
        np.testing.assert_array_equal(loaded_arrs[k], v)

    # Enforce max_bytes cap
    with pytest.raises(ValueError, match="max_bytes"):
        load_job_npz(npz_path, max_bytes=32)

    # Reject object arrays on save
    with pytest.raises(ValueError, match="Object-dtype"):
        save_job_npz(
            tmp_path / "bad_obj.npz",
            {"evil": np.array([{"a": 1}], dtype=object)},
            cfg,
        )

    # Reject externally pickled NPZ on load (allow_pickle=False)
    pickled = tmp_path / "pickled.npz"
    np.savez(
        pickled,
        config_json=np.frombuffer(b"{}", dtype=np.uint8),
        evil=np.array([{"a": 1}], dtype=object),
    )
    with pytest.raises(ValueError):
        load_job_npz(pickled)
