# SPDX-License-Identifier: Apache-2.0
"""Run blender --background --factory-startup --python-exit-code 1 --python tests/test_blender_sparse_transfer.py."""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np

try:
    import bpy
except ImportError:
    import pytest
    pytest.importorskip("bpy")

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import blender_nedo
from blender_nedo import exporter, importer, operators, sparse_transport
from blender_nedo.proxy_collider import create_watertight_proxy
from nedo_hybrid import runner
from nedo_hybrid.manifest import load_job_npz
from nedo_hybrid.sparse_transport import validate_sparse_targets
from test_blender_headless import _build_test_scene, _eval_local_and_world


def _expect_bad(fn, fragment):
    try:
        fn()
    except ValueError as exc:
        assert fragment in str(exc), str(exc)
    else:
        raise AssertionError(f"Expected {fragment}")


def _scene(folder):
    objs = _build_test_scene(folder)
    body = objs["body_obj"]
    s = bpy.context.scene.nedo_settings
    s.frame_start, s.frame_end = objs["frame_start"], objs["frame_end"]
    s.sync_dir, s.cache_dir = str(folder / "sync"), str(folder / "cache")
    s.body_object = body
    cloth = s.cloth_items.add()
    cloth.obj = objs["cloth_obj"]
    cloth.pin_vgroup = "Pin_Cape"
    s.proxy_collider = create_watertight_proxy(
        bpy.context, body, voxel_size=0.025, recess_vgroup="Recess_Chest",
        recess_depth=0.015, rest_frame=s.frame_start,
    )
    ids = objs["soft_indices"].tolist()
    for j in range(6):
        group = body.vertex_groups.new(name=f"Blend{j}")
        group.add(ids[j % 2:len(ids) - (j % 3)], 0.4 + j * 0.1, "REPLACE")
    second = body.copy()
    second.data = body.data.copy()
    bpy.context.collection.objects.link(second)
    second.name = "SecondTarget"
    second.scale = (1.02, 1.0, 1.0)
    return objs


def _compare(folder, objs, groups, reopen=False):
    s = bpy.context.scene.nedo_settings
    s.fixed_baseline = len(groups) == 6
    s.soft_items.clear()
    body = objs["body_obj"]
    other = bpy.data.objects["SecondTarget"]
    targets = [body, other]
    for j, target_id in enumerate(groups):
        region = s.soft_items.add()
        region.cage_obj = objs["cage_obj"]
        region.target_body_obj = targets[target_id]
        region.target_vgroup = f"Blend{j}"
        region.pin_vgroup = "Pin_Chest"
    bpy.context.scene.frame_set(s.frame_start + 2)
    assert not s.sparse_target_transfer
    full_id, full_in = exporter.export_job_bundle(bpy.context, s, s.sync_dir)
    full_out = folder / "sync" / "outbox" / full_id
    full_cfg, full_arr = load_job_npz(full_in / "job.npz")
    assert "sparse_targets" not in full_cfg
    assert all(not k.endswith("_indices") for k in full_arr)
    original_solve = runner._run_mock_solve
    replay = []

    def record(*args, **kwargs):
        result = original_solve(*args, **kwargs)
        replay.append(result)
        return result

    with patch.object(runner, "_run_mock_solve", record):
        runner.run_job_dir(full_in, full_out, mock_solve=True)
    assert replay
    importer.import_job_result(bpy.context, s, full_out)
    exporter.verify_manifest(Path(s.cache_dir) / full_id)
    world_full = {
        (obj.name, f): _eval_local_and_world(obj, f)[1]
        for obj in targets[:max(groups)+1] for f in range(s.frame_start, s.frame_end+1)
    }

    s.sparse_target_transfer = True
    if s.fixed_baseline:
        s.fixed_baseline_path = str(full_out / "fixed_baseline.zip")
    sparse_id, sparse_in = exporter.export_job_bundle(bpy.context, s, s.sync_dir)
    if s.fixed_baseline:
        assert (sparse_in / "fixed_baseline.zip").is_file()
    s.fixed_baseline_path = ""
    sparse_out = folder / "sync" / "outbox" / sparse_id
    cfg, arr = load_job_npz(sparse_in / "job.npz")
    assert cfg["solver"] == full_cfg["solver"]
    for key in full_arr:
        if "_target_" not in key:
            np.testing.assert_array_equal(arr[key], full_arr[key])
    desc = cfg["sparse_targets"]["targets"]
    for ref, target in desc.items():
        ids = arr[f"soft_{ref}_target_indices"]
        active = np.logical_or.reduce([full_arr[f"soft_{j}_target_weights"] > 0 for j in target["slots"]])
        np.testing.assert_array_equal(ids, np.flatnonzero(active))
        key = f"soft_{ref}_target_frames"
        np.testing.assert_array_equal(arr[key], full_arr[key][:, ids])
        assert 0 < len(ids) < target["full_count"]
    bad = dict(arr)
    bad["soft_0_target_indices"] = arr["soft_0_target_indices"][::-1]
    _expect_bad(lambda: validate_sparse_targets(cfg, bad), "indices")
    assert (sparse_in / "job.npz").stat().st_size < (full_in / "job.npz").stat().st_size
    # Same simulation vertices isolate transport from solver/tetrahedralizer variability.
    with ExitStack() as stack:
        stack.enter_context(patch.object(runner, "_run_mock_solve", return_value=replay[0]))
        if s.fixed_baseline:
            stack.enter_context(patch.object(runner, "build_soft_body_tets",
                                             side_effect=AssertionError("Unexpected remeshing")))
        runner.run_job_dir(sparse_in, sparse_out, mock_solve=True)
    original_manifest = exporter.verify_manifest(sparse_out)
    if reopen:
        path = str(folder / "reopen.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
        bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
        s = bpy.context.scene.nedo_settings
    s.sparse_target_transfer = False
    start = s.frame_start
    s.frame_start = start - 3
    importer.import_job_result(bpy.context, s, sparse_out)
    s.frame_start = start
    peak = 0.0
    for (name, f), expected in world_full.items():
        current = _eval_local_and_world(bpy.data.objects[name], f)[1]
        peak = max(peak, float(np.linalg.norm(current - expected, axis=1).max()))
    assert peak <= 1e-5, peak
    for ref, target in desc.items():
        obj = bpy.data.objects[target["name"]]
        mods = [m for m in obj.modifiers if m.type == "MESH_CACHE"]
        combined = len(target["slots"]) >= 3
        assert len(mods) == (1 if combined else len(target["slots"]))
        for mod, j in zip(mods, target["slots"]):
            assert mod.frame_start == start
            assert mod.vertex_group == ("" if combined else f"Blend{j}")
            path = Path(mod.filepath)
            exporter.verify_manifest(path.parent)
            for report in importer.RESULT_REPORTS:
                if (sparse_out / report).is_file():
                    assert (path.parent / report).read_bytes() == (sparse_out / report).read_bytes()
            _, result = importer.read_pc2(path)
            _, expected = importer.read_pc2(full_out / path.name)
            np.testing.assert_array_equal(expected, result)
    assert original_manifest == exporter.verify_manifest(sparse_out)

    old_paths = [m.filepath for m in s.body_object.modifiers if m.type == "MESH_CACHE"]
    baseline = sparse_transport.baseline_root() / sparse_id / "0.local"
    original = baseline.read_bytes()
    baseline.write_bytes(b"broken")
    _expect_bad(lambda: importer.import_job_result(bpy.context, s, sparse_out), "Restore")
    baseline.unlink()
    _expect_bad(lambda: importer.import_job_result(bpy.context, s, sparse_out), "resubmit")
    baseline.write_bytes(original)
    idx_path = baseline.with_suffix(".indices")
    original_ids = idx_path.read_bytes()
    idx_path.write_bytes(original_ids[::-1])
    _expect_bad(lambda: importer.import_job_result(bpy.context, s, sparse_out), "index mismatch")
    idx_path.write_bytes(original_ids)
    vg = s.soft_items[0].target_vgroup
    s.soft_items[0].target_vgroup = "Blend3"
    _expect_bad(lambda: importer.import_job_result(bpy.context, s, sparse_out), "assignment")
    s.soft_items[0].target_vgroup = vg
    assert old_paths == [m.filepath for m in s.body_object.modifiers if m.type == "MESH_CACHE"]
    if len(groups) == 1:
        _offline_bridge(s)
    print(f"[PASS] {len(groups)} cages, {len(desc)} target(s), reopen={reopen}, "
          f"max world error {1000 * peak:g} mm, PC2 exact")


def _offline_bridge(s):
    """Exercise the public submit operator, off-process worker, watcher and auto-attachment."""
    s.sparse_target_transfer = True
    s.execution_mode = "GPUDOCK_DIRECT"
    try:
        assert "FINISHED" in bpy.ops.nedo.submit_solve(mock_bridge=True)
        deadline = time.monotonic() + 45
        while operators._WATCHER.thread is not None and operators._WATCHER.thread.is_alive():
            if time.monotonic() > deadline:
                raise TimeoutError("Offline GPUDock watcher timed out")
            time.sleep(0.1)
        assert operators._poll_watcher_timer() is None
        assert not s.is_running and s.progress == 1, s.status_text
        cache = Path(s.body_object.modifiers["NeDO_SoftBody_Cache"].filepath)
        metrics = json.loads((cache.parent / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["expanded_from_sparse"]["job_id"] == s.active_job_id
        assert importer.read_pc2_header(cache)["num_points"] == len(s.body_object.data.vertices)
        print("[PASS] sparse GPUDock Direct offline submit and auto-attachment")
    finally:
        operators.stop_active_watcher(terminate_bridge=True, sync_wait=True)
        s.sparse_target_transfer = False


def main():
    blender_nedo.register()
    try:
        with tempfile.TemporaryDirectory(prefix="nedo_sparse_") as tmp:
            folder = Path(tmp)
            with patch.object(sparse_transport, "baseline_root", return_value=folder / "baselines"):
                objs = _scene(folder)
                for groups in ([0], [0, 0], [0] * 6, [0, 1, 0, 1, 0, 0]):
                    _compare(folder, objs, groups, reopen=(1 in groups))
    finally:
        blender_nedo.unregister()


if __name__ == "__main__":
    main()
