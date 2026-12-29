"""Header, time, and event contracts. Actual animated armature coverage uses Blender."""
import importlib.util
import struct
from pathlib import Path
import pytest

PATH = Path(__file__).resolve().parents[1] / "blender_nedo" / "preroll.py"
spec = importlib.util.spec_from_file_location("dance_preroll_contract", PATH)
pr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pr)


@pytest.mark.parametrize("bad", [True, -1, 31, 3.7, "4"])
def test_bad_preroll_count(bad):
    with pytest.raises(ValueError):
        pr.count(bad)


def test_legacy_identity_and_shift_all_event_kinds():
    import copy
    c = dict(frame_start=12, frame_end=18, solver=dict(post_release_frame=0),
             cloths=[dict(pin_release_frame=None, seam_open_frame=0,
                          shrink_start_frame=-3, shrink_end_frame=2)],
             cross_stitches=[dict(break_frame=4)])
    orig = copy.deepcopy(c)
    pr.mark_timeline(c, 0)
    assert c == orig and pr.timeline(c) is None
    pr.mark_timeline(c, 6)
    assert pr.timeline(c) == (6, 12, 18)
    assert c["frame_start"] == 6
    assert c["solver"]["post_release_frame"] == 6
    assert c["cloths"] == [dict(pin_release_frame=None, seam_open_frame=6,
                                shrink_start_frame=3, shrink_end_frame=8)]
    assert c["cross_stitches"] == [dict(break_frame=10)]
    for bad in [dict(c, num_frames=99), dict(c, frame_start=12), dict(c, preroll_frames=True)]:
        with pytest.raises(ValueError):
            pr.timeline(bad)


def test_crop_byte_exact_and_raw_immutable(tmp_path):
    h = struct.Struct("<12siiffi")
    n, t, k = 7, 11, 8
    src = tmp_path / "immutable.pc2"
    dst = tmp_path / "trim.pc2"
    payload = bytes(i % 251 for i in range(t*n*12))
    raw = h.pack(b"POINTCACHE2\0", 1, n, 0., 1., t) + payload
    src.write_bytes(raw)
    pr.crop_pc2(src, dst, (k, 50, 52))
    assert src.read_bytes() == raw
    assert dst.read_bytes() == h.pack(b"POINTCACHE2\0", 1, n, 0., 1., t-k) + payload[k*n*12:]
    with pytest.raises(FileExistsError):
        pr.crop_pc2(src, dst, (k, 50, 52))
    with pytest.raises(ValueError):
        pr.crop_pc2(src, tmp_path/"bad.pc2", (k, 49, 52))
