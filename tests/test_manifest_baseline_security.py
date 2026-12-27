"""Security regression tests for load_job_npz NPY header prechecks and PortableBaseline streaming."""

from __future__ import annotations

import io
import struct
import tracemalloc
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pytest

import nedo_hybrid.baseline as baseline
from nedo_hybrid.manifest import load_job_npz, save_job_npz


def _npy_bytes(arr: np.ndarray, *, version: tuple[int, int] | None = None) -> bytes:
    buf = io.BytesIO()
    np.lib.format.write_array(buf, arr, version=version, allow_pickle=False)
    return buf.getvalue()


def _valid_config_npy(payload: bytes = b"{}") -> bytes:
    return _npy_bytes(np.frombuffer(payload, dtype=np.uint8).copy())


def _patch_zip_uncompressed_size(raw: bytes, old_size: int, new_size: int) -> bytes:
    patched = bytearray(raw)
    old_le = struct.pack("<I", old_size)
    new_le = struct.pack("<I", new_size)
    idx = 0
    count = 0
    while True:
        pos = patched.find(old_le, idx)
        if pos == -1:
            break
        patched[pos : pos + 4] = new_le
        count += 1
        idx = pos + 4
    assert count >= 2, f"Expected to patch local & central headers, patched {count}"
    return bytes(patched)


def _patch_zip_flag_bits_encrypted(raw: bytes) -> bytes:
    patched = bytearray(raw)
    # Local file header general purpose bit flag is at offset 6..8.
    local_flags = struct.unpack_from("<H", patched, 6)[0] | 1
    struct.pack_into("<H", patched, 6, local_flags)
    # Central directory header signature PK\x01\x02; flags at +8..+10.
    cd_pos = patched.find(b"PK\x01\x02")
    assert cd_pos != -1
    cd_flags = struct.unpack_from("<H", patched, cd_pos + 8)[0] | 1
    struct.pack_into("<H", patched, cd_pos + 8, cd_flags)
    return bytes(patched)


def test_load_job_npz_rejects_truncated_huge_config_json_header_low_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    npz_path = tmp_path / "huge_cfg_header.npz"
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        buf,
        {"descr": "|u1", "fortran_order": False, "shape": (5_000_000,)},
    )
    with zipfile.ZipFile(npz_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("config_json.npy", buf.getvalue())

    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("np.load must not be called"))

    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="payload size mismatch|max_bytes"):
            load_job_npz(npz_path, max_bytes=4096)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 512_000, f"Unexpectedly high peak allocation: {peak} bytes"


def test_load_job_npz_rejects_truncated_huge_array_header_low_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    npz_path = tmp_path / "huge_array_header.npz"
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        buf,
        {"descr": "<f4", "fortran_order": False, "shape": (2_000_000,)},
    )
    with zipfile.ZipFile(npz_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("config_json.npy", _valid_config_npy())
        zf.writestr("a.npy", buf.getvalue())

    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("np.load must not be called"))

    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="payload size mismatch|max_bytes"):
            load_job_npz(npz_path, max_bytes=4096)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 512_000, f"Unexpectedly high peak allocation: {peak} bytes"


def test_load_job_npz_rejects_oversized_npy_headers_v1_and_v2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("np.load must not be called"))

    # v1.0 header > 4096 bytes
    v1_path = tmp_path / "oversized_v1.npz"
    padded_header = b"{'descr': '|u1', 'fortran_order': False, 'shape': (0,)} " + (b" " * 5000) + b"\n"
    v1_npy = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(padded_header)) + padded_header
    with zipfile.ZipFile(v1_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("config_json.npy", _valid_config_npy())
        zf.writestr("a.npy", v1_npy)

    with pytest.raises(ValueError, match="max_header_size"):
        load_job_npz(v1_path, max_bytes=100_000)

    # v2.0 header declaring a 10 MB header length (must fail before reading header bytes)
    v2_path = tmp_path / "oversized_v2.npz"
    v2_npy = b"\x93NUMPY\x02\x00" + struct.pack("<I", 10_000_000)
    with zipfile.ZipFile(v2_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("config_json.npy", _valid_config_npy())
        zf.writestr("a.npy", v2_npy)

    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="max_header_size"):
            load_job_npz(v2_path, max_bytes=100_000)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 512_000, f"Unexpectedly high peak allocation: {peak} bytes"


def test_load_job_npz_rejects_duplicate_encrypted_and_unsupported_compression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("np.load must not be called"))

    # Duplicate member names
    dup_path = tmp_path / "dup.npz"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(dup_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("config_json.npy", _valid_config_npy())
            zf.writestr("a.npy", _npy_bytes(np.zeros((2,), dtype=np.float32)))
            zf.writestr("a.npy", _npy_bytes(np.ones((2,), dtype=np.float32)))
    with pytest.raises(ValueError, match="Duplicate"):
        load_job_npz(dup_path)

    # Encrypted flag_bits & 1
    enc_path = tmp_path / "encrypted.npz"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("config_json.npy", _valid_config_npy())
    enc_path.write_bytes(_patch_zip_flag_bits_encrypted(buf.getvalue()))
    with pytest.raises(ValueError, match="Encrypted"):
        load_job_npz(enc_path)

    # Unsupported compression type (BZIP2)
    bz2_path = tmp_path / "bzip2.npz"
    with zipfile.ZipFile(bz2_path, "w", compression=zipfile.ZIP_BZIP2) as zf:
        zf.writestr("config_json.npy", _valid_config_npy())
    with pytest.raises(ValueError, match="compression"):
        load_job_npz(bz2_path)


def test_load_job_npz_rejects_object_dtype_and_negative_shape_before_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("np.load must not be called"))

    # Structured dtype containing object field
    obj_path = tmp_path / "structured_object.npz"
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        buf,
        {"descr": [("x", "|O")], "fortran_order": False, "shape": (0,)},
    )
    with zipfile.ZipFile(obj_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("config_json.npy", _valid_config_npy())
        zf.writestr("evil.npy", buf.getvalue())
    with pytest.raises(ValueError, match="object-dtype"):
        load_job_npz(obj_path)

    # Negative shape dimension
    neg_path = tmp_path / "neg_shape.npz"
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        buf,
        {"descr": "<f4", "fortran_order": False, "shape": (-1, 3)},
    )
    with zipfile.ZipFile(neg_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("config_json.npy", _valid_config_npy())
        zf.writestr("neg.npy", buf.getvalue())
    with pytest.raises(ValueError, match="Invalid NPY shape"):
        load_job_npz(neg_path)


def test_load_job_npz_supports_v1_v2_v3_scalar_and_empty_arrays(tmp_path: Path) -> None:
    npz_path = tmp_path / "edge_cases.npz"
    scalar = np.array(3.25, dtype=np.float32)
    empty = np.zeros((0, 3), dtype=np.float32)
    v2_arr = np.arange(6, dtype=np.int32).reshape(2, 3)
    v3_dtype = np.dtype([("温度", "<f4")])
    v3_arr = np.array([(36.5,), (37.0,)], dtype=v3_dtype)

    v3_raw = _npy_bytes(v3_arr, version=(3, 0))
    assert v3_raw[:8] == b"\x93NUMPY\x03\x00"

    with zipfile.ZipFile(npz_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("config_json.npy", _valid_config_npy(b'{"ok":true}'))
        zf.writestr("scalar.npy", _npy_bytes(scalar, version=(1, 0)))
        zf.writestr("empty.npy", _npy_bytes(empty, version=(1, 0)))
        zf.writestr("v2_arr.npy", _npy_bytes(v2_arr, version=(2, 0)))
        zf.writestr("v3_arr.npy", v3_raw)

    cfg, arrs = load_job_npz(npz_path)
    assert cfg == {"ok": True}
    assert arrs["scalar"].shape == ()
    assert float(arrs["scalar"]) == pytest.approx(3.25)
    assert arrs["empty"].shape == (0, 3)
    np.testing.assert_array_equal(arrs["v2_arr"], v2_arr)
    np.testing.assert_array_equal(arrs["v3_arr"], v3_arr)


def test_portable_baseline_rejects_encrypted_and_unsupported_compression(tmp_path: Path) -> None:
    member_name = ("a" * 64) + ".mesh.npz"

    # Encrypted member
    enc_zip = tmp_path / "encrypted_baseline.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr(member_name, b"payload")
    enc_zip.write_bytes(_patch_zip_flag_bits_encrypted(buf.getvalue()))
    with pytest.raises(ValueError, match="Invalid fixed baseline"):
        baseline.PortableBaseline(tmp_path / "root1", tmp_path / "out1", enc_zip)

    # Unsupported compression type (BZIP2)
    bz2_zip = tmp_path / "bzip2_baseline.zip"
    with zipfile.ZipFile(bz2_zip, "w", compression=zipfile.ZIP_BZIP2) as zf:
        zf.writestr(member_name, b"payload")
    with pytest.raises(ValueError, match="Invalid fixed baseline"):
        baseline.PortableBaseline(tmp_path / "root2", tmp_path / "out2", bz2_zip)


def test_portable_baseline_rejects_forged_file_size_and_cleans_temp_files(
    tmp_path: Path,
) -> None:
    member_name = ("b" * 64) + ".mesh.npz"
    real_payload = b"X" * 200_000
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(member_name, real_payload)

    forged_zip = tmp_path / "forged_baseline.zip"
    forged_zip.write_bytes(_patch_zip_uncompressed_size(buf.getvalue(), len(real_payload), 128))

    pb = baseline.PortableBaseline(tmp_path / "root", tmp_path / "out", forged_zip)
    with pytest.raises(ValueError):
        pb.require(member_name)

    # No partial or temporary files may remain in the baseline root directory.
    assert list(pb.root.iterdir()) == []


def test_portable_baseline_enforces_streaming_cap_and_cleans_temp_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member_a = ("c" * 64) + ".mesh.npz"
    member_b = ("d" * 64) + ".order.npz"

    # Build a valid baseline archive with two 80 KiB members (160 KiB total).
    src_zip = tmp_path / "baseline.zip"
    with zipfile.ZipFile(src_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(member_a, b"A" * 80_000)
        zf.writestr(member_b, b"B" * 80_000)

    pb = baseline.PortableBaseline(tmp_path / "root", tmp_path / "out", src_zip)
    # Lower total limit after __init__ to verify streaming enforcement in require().
    monkeypatch.setattr(baseline, "_MAX_BASELINE_TOTAL_BYTES", 100_000)

    pb.require(member_a)
    assert (pb.root / member_a).is_file()
    assert (pb.root / member_a).stat().st_size == 80_000

    # Extracting member_b (80_000 bytes) would exceed 100_000 total bytes.
    with pytest.raises(ValueError, match="exceeds allowed decompressed size"):
        pb.require(member_b)

    # Only member_a should exist; no half-written temp file for member_b.
    assert [p.name for p in pb.root.iterdir()] == [member_a]


def test_portable_baseline_valid_extract_reverify_and_tamper_detection(tmp_path: Path) -> None:
    member_name = ("e" * 64) + ".order.npz"
    sample_npz = save_job_npz(tmp_path / "sample.npz", {"x": np.arange(16, dtype=np.int32)}, {"v": 1})
    src_zip = tmp_path / "valid_baseline.zip"
    with zipfile.ZipFile(src_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(sample_npz, member_name)

    pb = baseline.PortableBaseline(tmp_path / "root", tmp_path / "out", src_zip)
    pb.require(member_name)
    extracted = pb.root / member_name
    assert extracted.is_file()

    # Re-requiring an existing matching file succeeds cleanly.
    pb.require(member_name)

    # Tampering with the extracted file is detected on subsequent require().
    extracted.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Imported baseline mismatch"):
        pb.require(member_name)
