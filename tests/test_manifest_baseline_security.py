"""Defensive regressions for job header preflight and lazy portable baselines."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
import warnings
import zipfile

import numpy as np
import pytest

import nedo_hybrid.baseline as baseline
from nedo_hybrid.manifest import load_job_npz, save_job_npz


def _npy_bytes(arr, *, version=None):
    buf = io.BytesIO()
    np.lib.format.write_array(buf, arr, version=version, allow_pickle=False)
    return buf.getvalue()


def _valid_config_npy(payload=b"{}"):
    return _npy_bytes(np.frombuffer(payload, dtype=np.uint8))


def _zip(path, pairs, method=zipfile.ZIP_DEFLATED):
    with zipfile.ZipFile(path, "w", compression=method) as archive:
        for name, payload in pairs:
            archive.writestr(name, payload)
    return path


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

@pytest.mark.parametrize("invalid", ["config_dtype", "config_rank", "short", "extra", "large_header", "object"])
def test_all_headers_before_any_numpy_array_allocation(tmp_path, monkeypatch, invalid):
    cfg = _valid_config_npy()
    body = _npy_bytes(np.array([1., 2.], dtype="<f4"))
    if invalid == "config_dtype":
        cfg = _npy_bytes(np.array([123, 125], dtype=np.uint16))
    elif invalid == "config_rank":
        cfg = _npy_bytes(np.array([[123, 125]], dtype=np.uint8))
    elif invalid == "short":
        body = body[:-1]
    elif invalid == "extra":
        body += b" "
    elif invalid == "large_header":
        # Ordinary structured data with long field metadata, not a large array.
        body = _npy_bytes(np.empty(0, dtype=[("label" + "x"*4100, "i1")]), version=(2, 0))
    else:
        h = io.BytesIO()
        np.lib.format.write_array_header_1_0(h, dict(descr="|O", fortran_order=False, shape=(0,)))
        body = h.getvalue()
    source = _zip(tmp_path/"job.npz", [("config_json.npy", cfg), ("last.npy", body)])
    monkeypatch.setattr(np.lib.format, "read_array",
                        lambda *a, **k: pytest.fail("allocated before all headers passed"))
    with pytest.raises(ValueError):
        load_job_npz(source)


def test_job_duplicate_and_baseline_codec_reject(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        src = _zip(tmp_path/"duplicate.npz", [("config_json.npy", _valid_config_npy())]*2)
    with pytest.raises(ValueError, match="Duplicate"):
        load_job_npz(src)
    name = "e"*64 + ".order.npz"
    src = _zip(tmp_path/"bzip.zip", [(name, b"sample")], zipfile.ZIP_BZIP2)
    with pytest.raises(ValueError, match="Invalid fixed baseline archive"):
        baseline.PortableBaseline(tmp_path/"r", tmp_path/"o", src)


def test_baseline_budget_covers_all_unique_members_and_can_reverify(tmp_path, monkeypatch):
    names = ["a"*64 + ".mesh.npz", "b"*64 + ".order.npz"]
    src = _zip(tmp_path/"outer.zip", [(name, b"sample") for name in names])
    monkeypatch.setattr(baseline, "_MAX_BASELINE_TOTAL_BYTES", 11)
    with pytest.raises(ValueError):
        baseline.PortableBaseline(tmp_path/"r", tmp_path/"o", src)
    assert not (tmp_path/"r").exists()
    monkeypatch.setattr(baseline, "_MAX_BASELINE_TOTAL_BYTES", 12)
    pb = baseline.PortableBaseline(tmp_path/"r", tmp_path/"o", src)
    for name in [*names, names[0]]:
        pb.require(name)
        assert (pb.root/name).read_bytes() == b"sample"


def test_same_verified_source_and_replacement_rejection(tmp_path):
    name = "c"*64 + ".mesh.npz"
    src = _zip(tmp_path/"bundle.zip", [(name,b"original")])
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="incompatible fixed"):
        baseline.PortableBaseline(tmp_path/"r", tmp_path/"o", src, expected_sha256="0"*64)
    pb = baseline.PortableBaseline(tmp_path/"r", tmp_path/"o", src, expected_sha256=digest)
    assert pb.root.name == digest
    other = _zip(tmp_path/"different.zip", [(name,b"replaced")])
    other.replace(src)
    with pytest.raises(ValueError, match="changed"):
        pb.require(name)
    assert list(pb.root.iterdir()) == []


def test_replace_failure_leaves_no_partial_cache_entry(tmp_path, monkeypatch):
    name = "d"*64 + ".order.npz"
    pb = baseline.PortableBaseline(tmp_path/"r", tmp_path/"o",
                                   _zip(tmp_path/"good.zip", [(name, b"valid")]))
    def fail_publication(*args):
        raise OSError("cannot publish")
    monkeypatch.setattr(baseline, "_publish_new_cache_file", fail_publication)
    with pytest.raises(OSError, match="cannot publish"):
        pb.require(name)
    assert list(pb.root.iterdir()) == []

@pytest.mark.parametrize("winner", [b"original", b"other"])
def test_concurrent_cache_publish_never_overwrites_winner(tmp_path, monkeypatch, winner):
    name = "f"*64 + ".mesh.npz"
    pb = baseline.PortableBaseline(tmp_path/"r", tmp_path/"o",
                                   _zip(tmp_path/"bundle.zip", [(name, b"original")]))
    publish = baseline._publish_new_cache_file
    def publish_after_competitor(tmp, destination):
        destination.write_bytes(winner)
        publish(tmp, destination)
    monkeypatch.setattr(baseline, "_publish_new_cache_file", publish_after_competitor)
    if winner == b"original":
        pb.require(name)
    else:
        with pytest.raises(ValueError, match="Imported baseline mismatch"):
            pb.require(name)
    assert list(pb.root.iterdir()) == [pb.root/name]
    assert (pb.root/name).read_bytes() == winner
