# SPDX-License-Identifier: Apache-2.0
"""Run the last test under Blender with -b --factory-startup --python-exit-code 1 -P."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import double_ring_demo as demo


def test_double_ring_geometry():
    for xyz, triangles in demo.arm_geometry():
        faces = np.asarray(triangles)
        edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
        _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        assert np.all(counts == 2)
        a, b, c = np.asarray(xyz)[faces].transpose(1, 0, 2)
        assert np.einsum("ij,ij->", a, np.cross(b, c)) > 0
    red, blue = [np.asarray(demo.band(k)[0]) for k in range(2)]
    assert red[:, 2].min() - blue[:, 2].max() > 2 * demo.CONTACT
    for xyz in (red, blue):
        gap = np.linalg.norm(xyz[:demo.ROWS] - xyz[-demo.ROWS:], axis=1)
        assert np.allclose(gap, demo.SEAM)
        assert len(np.unique(xyz, axis=0)) == len(xyz)


def _measurement_fixture():
    """Small numerical perturbations test cutoffs in memory. No files or solver output."""
    cases = {}
    for case in demo.CASES:
        points = [demo.band(0)[0], demo.band(1)[0], demo.arm_geometry()[0][0]]
        red, blue, tissue = [np.repeat(np.asarray(p)[None], demo.END + 1, axis=0) for p in points]
        if case != "held":
            red[demo.RED:, :demo.ROWS, 0] += 0.006
            blue[demo.BLUE:, :demo.ROWS, 0] += 0.006
        tissue[demo.HOLD:demo.RED, :, :2] *= 0.95
        cases[case] = [red, blue, tissue]
    return cases


def test_second_ring_requires_an_independent_response_above_noise():
    cases = _measurement_fixture()
    assert not demo.measure(cases)["passed"]
    blue = cases["coupled"][1]
    blue[demo.RED + 3, :, :2] *= 1.01
    stats = demo.measure(cases)
    assert stats["passed"] and stats["peak_blender_frame"] == demo.RED + 4
    cases["held"][1][demo.RED + 3, :, :2] *= 1.01
    assert not demo.measure(cases)["passed"]
    blue[demo.RED + 3, :, :2] *= 1.02
    blue[demo.HOLD + 2, :, :2] *= 1.03
    assert not demo.measure(cases)["passed"]


def test_direct_contact_and_failed_seams_are_not_evidence():
    import pytest
    cases = _measurement_fixture()
    cases["coupled"][0][demo.RED + 1, :, 2] -= demo.SPACING
    with pytest.raises(ValueError, match="contact"):
        demo.measure(cases)
    cases = _measurement_fixture()
    cases["coupled"][0][:] = cases["held"][0]
    with pytest.raises(ValueError, match="failed to open"):
        demo.measure(cases)
    cases = _measurement_fixture()
    cases["held"][1][:] = cases["coupled"][1]
    with pytest.raises(ValueError, match="stay closed"):
        demo.measure(cases)


def test_refuse_mock_or_stale_results_before_playback(tmp_path):
    import json
    import pytest

    case = "rigid"
    folder = tmp_path / "outbox" / case
    folder.mkdir(parents=True)
    job = tmp_path / "inbox" / case / "job.npz"
    job.parent.mkdir(parents=True)
    job.touch()
    (folder / "done.flag").touch()
    # Empty PC2s verify that rejection happens before reading any geometry.
    for name in ("cloth_0.pc2", "cloth_1.pc2"):
        (folder / name).touch()
    (folder / "run_identity.json").write_text(json.dumps({"input_sha256": "stale"}))
    for mode, reason in (("mock", "real NeDO"), ("gpu_nedo", "Stale output")):
        payload = {"job_id": case, "mode": mode, "num_frames": demo.END + 1, "fps": demo.FPS}
        (folder / "metrics.json").write_text(json.dumps(payload))
        demo.write_manifest(folder, ["cloth_0.pc2", "cloth_1.pc2", "run_identity.json", "metrics.json"], case)
        with pytest.raises(ValueError, match=reason):
            demo._load_result(folder, case, {})


def test_blender_export():
    if "bpy" not in sys.modules:
        import pytest
        pytest.skip("Run explicitly with Blender in background mode")
    import bpy
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "study"
        demo.build(root)
        jobs = demo.verify_inputs(root / "inbox")
        for case in demo.CASES:
            assert (root / f"{case}.blend").is_file()
            assert (root / "inbox" / case / "ready.flag").is_file()
        cfg, arrays = jobs["coupled"]
        assert cfg["cloths"][0]["seam_open_frame"] == 54
        assert cfg["cloths"][1]["seam_open_frame"] == 84
        assert not arrays["cloth_1_pin_mask"].any()
        bpy.ops.wm.open_mainfile(filepath=str(root / "coupled.blend"))
        scene = bpy.context.scene
        assert scene.nedo_settings.fixed_baseline
        assert len(scene.nedo_settings.soft_items) == 1
        assert not any(o.animation_data for o in scene.objects)
        assert all(c.obj.data.shape_keys is None for c in scene.nedo_settings.cloth_items)
        bpy.ops.wm.read_factory_settings(use_empty=True)


if __name__ == "__main__":
    import bpy
    test_blender_export()
    print("DOUBLE_RING_EXPORT_OK")

