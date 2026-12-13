"""Original-order reductions, failure snapshots and portable fixed mesh replay."""
from __future__ import annotations

from types import SimpleNamespace
import json
import shutil
import zipfile

import numpy as np
import pytest
import torch

from nedo_hybrid import baseline, runner
from nedo_hybrid.hybrid_solver import _CpuHistory, _CpuState
from nedo_hybrid.manifest import load_job_npz, save_job_npz, verify_manifest, write_manifest
from nedo_hybrid.stability import CageMonitor


def _fixture(tmp_path, cfg=None):
    rest = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]], dtype=np.float32)
    tr = SimpleNamespace(vertices=rest, tets=np.array([[0,1,2,3]]),
                         boundary_faces=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]]),
                         pin_mask=np.array([True,False,False,False]))
    softs = [SimpleNamespace(index=k, cage_name=f"cage{k}", vert_slice=slice(i*4, i*4+4), tet_result=tr)
             for i, k in enumerate([4,17])]
    perm = torch.tensor([4,3,7,2,1,6,5,0])
    inv = torch.argsort(perm)
    x = torch.from_numpy(np.concatenate([rest, rest+2]))[perm]
    history = _CpuHistory(torch.zeros(1,8,3), torch.zeros(1,8,3), torch.zeros(1,2,3))
    state = _CpuState(positions=x, velocity=torch.zeros_like(x), history=history)
    pin_ids = inv[[4,0]]
    pins = x[pin_ids].clone()
    contact = SimpleNamespace(collision_points=x[:, None, :].clone(), collision_normals=torch.zeros(8,1,3))
    contact.collision_normals[:,0,1] = 1.
    contact.collision_points[inv[6],0,1] += .002
    solver = SimpleNamespace(pin_indices=pin_ids, domain_order=("cage:4","cage:17"),
                             body_query=SimpleNamespace(query=lambda *args: contact))
    monitor = CageMonitor({"frame_start":10, "solver":cfg or {}}, softs, 0, "cpu", tmp_path, "test", .01)
    monitor.start(state)
    return monitor, state, inv, lambda n: monitor.observe(solver, state, inv, None, pins, n, 1)


def test_monitor_reduction_and_inversion(tmp_path):
    m, state, inv, step = _fixture(tmp_path)
    state.history.last_gradient[0,inv[6]] = 3.
    state.history.last_update[0,inv[5],0] = .01
    state.history.last_gradient[0,inv[4]] = 1e9  # pinned
    step(1)
    a, b = m.data["frames"][0]["samples"][0]["cages"]
    assert a["gradient_rms"] == a["penetration_mm"] == 0
    assert b["min_signed_volume_ratio"] == 1 and b["gradient_rms"] == pytest.approx(np.sqrt(3.0))
    assert b["penetration_mm"] == pytest.approx(2., abs=.001)
    assert b["penetration_vertex"] == b["peak_gradient_vertex"] == 2
    assert b["peak_update_vertex"] == 1 and b["update_p99_mm"] == pytest.approx(9.8)
    assert b["adjacent_tets"] == [0] and m.data["duration_s"]["17"] == .01
    before = state.positions.clone()
    state.positions[inv[7],2] = 1.5
    with pytest.raises(FloatingPointError, match="cage 17"):
        step(2)
    report = json.loads((tmp_path / "first_failure.json").read_text())
    assert report["frame"] == 12 and report["cages"][1]["inversions"] == 1
    assert torch.equal(torch.load(tmp_path / "last_good.pt", weights_only=True)["positions"], before)
    assert torch.equal(torch.load(tmp_path / "first_bad.pt", weights_only=True)["positions"], state.positions)
    assert not (tmp_path / "done.flag").exists()


def test_nonfinite_and_divergence(tmp_path):
    monitor, state, inv, step = _fixture(tmp_path)
    state.velocity[inv[3],1] = float("nan")
    with pytest.raises(FloatingPointError, match="non-finite"):
        step(1)
    assert json.loads((tmp_path / "first_failure.json").read_text())["affected_cages"] == [4]
    monitor, state, inv, step = _fixture(tmp_path / "growth", {"divergence_substeps": 2})
    state.positions[inv[3],2] = 4.
    step(1)
    state.positions[inv[3],2] = 5.
    with pytest.raises(FloatingPointError, match="sustained"):
        step(2)


def test_six_volumes_stay_positive_in_float64_on_flat_tets():
    from nedo_hybrid.stability import _six_volumes

    # Corner tets whose apex lies a float32 rounding error above the plane
    # z = x + y. The exact volume is fz - fx - fy, positive for round-up cases.
    n = 20000
    xy = torch.rand(n, 2, generator=torch.Generator().manual_seed(0))
    fz = (xy[:, 0].double() + xy[:, 1].double()).float()
    exact = fz.double() - xy[:, 0].double() - xy[:, 1].double()
    base = torch.tensor([[0., 0., 0.], [1., 0., 1.], [0., 1., 1.]]).expand(n, 3, 3)
    x = torch.cat((base, torch.stack((xy[:, 0], xy[:, 1], fz), dim=1)[:, None]), dim=1).reshape(-1, 3)
    tets = torch.arange(4 * n).reshape(n, 4)

    a, b, c, d = x[tets].unbind(1)
    legacy = (torch.linalg.cross(b - a, c - a) * (d - a)).sum(-1)
    flat = (exact > 0) & (legacy <= 0)
    assert flat.any(), "fixture must contain tets that float32 collapses"

    volumes = _six_volumes(x, tets)
    assert volumes.dtype == torch.float64
    assert (volumes[flat] > 0).all()
    torch.testing.assert_close(volumes, exact)


def test_monitor_distinguishes_kinematic_pinned_base_fold_from_solver_inversion(tmp_path):
    # Two-tet cage: tet 0 has 3 pinned vertices (0,1,2) + 1 free apex (3);
    # tet 1 has 1 pinned vertex (3 is free, 4/5/6 free).
    rest = np.array([
        [0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
        [0., 0., 2.], [1., 0., 1.], [0., 1., 1.],
    ], dtype=np.float32)
    tets = np.array([[0, 1, 2, 3], [3, 5, 6, 4]], dtype=np.int64)
    bf = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3],
                   [3, 6, 5], [3, 5, 4], [5, 6, 4], [6, 3, 4]], dtype=np.int64)
    pin_mask = np.array([True, True, True, False, False, False, False])
    tr = SimpleNamespace(vertices=rest, tets=tets, boundary_faces=bf, pin_mask=pin_mask)
    soft = SimpleNamespace(index=3, cage_name="glute_r", vert_slice=slice(0, 7), tet_result=tr)
    inv = torch.arange(7)
    x = torch.from_numpy(rest.copy())
    state = _CpuState(positions=x, velocity=torch.zeros_like(x),
                      history=_CpuHistory(torch.zeros(1, 7, 3), torch.zeros(1, 7, 3), torch.zeros(1, 1, 3)))
    solver = SimpleNamespace(pin_indices=torch.tensor([0, 1, 2]), domain_order=("cage:3",), body_query=None)
    monitor = CageMonitor({"frame_start": 1, "solver": {}}, [soft], 0, "cpu", tmp_path, "test", .01)
    monitor.start(state)

    # 1. Free apex crossing a STATIONARY healthy 3-pinned base MUST still abort!
    state.positions[3, 2] = -0.5
    with pytest.raises(FloatingPointError, match="cage 3"):
        monitor.observe(solver, state, inv, None, state.positions[:3], 1, 1)

    # 2. Rig-flipped 3-pinned base triangle (normal inverted) is logged as kinematic without aborting.
    x2 = torch.from_numpy(rest.copy())
    state2 = _CpuState(positions=x2, velocity=torch.zeros_like(x2),
                       history=_CpuHistory(torch.zeros(1, 7, 3), torch.zeros(1, 7, 3), torch.zeros(1, 1, 3)))
    monitor2 = CageMonitor({"frame_start": 1, "solver": {}}, [soft], 0, "cpu", tmp_path / "m2", "test", .01)
    monitor2.start(state2)
    state2.positions[1], state2.positions[2] = state2.positions[2].clone(), state2.positions[1].clone()
    monitor2.observe(solver, state2, inv, None, state2.positions[:3], 1, 1)
    row = monitor2.data["frames"][-1]["samples"][-1]["cages"][0]
    assert row["inversions"] == 0 and row["pinned_base_inversions"] == 1
    assert row["min_signed_volume_ratio"] == pytest.approx(1.0)

    # 3. A base collapse/flip while tet volume stays positive must NOT exempt a later free-apex inversion.
    x3 = torch.from_numpy(rest.copy())
    state3 = _CpuState(positions=x3, velocity=torch.zeros_like(x3),
                       history=_CpuHistory(torch.zeros(1, 7, 3), torch.zeros(1, 7, 3), torch.zeros(1, 1, 3)))
    monitor3 = CageMonitor({"frame_start": 1, "solver": {}}, [soft], 0, "cpu", tmp_path / "m3", "test", .01)
    monitor3.start(state3)
    # Shrink pinned base below 25% area while keeping apex above it (positive volume).
    state3.positions[1] = torch.tensor([0.2, 0., 0.])
    state3.positions[2] = torch.tensor([0., 0.2, 0.])
    monitor3.observe(solver, state3, inv, None, state3.positions[:3], 1, 1)
    # Restore healthy stationary base, then let free apex cross it -> MUST hard-abort!
    state3.positions[1] = torch.tensor([1., 0., 0.])
    state3.positions[2] = torch.tensor([0., 1., 0.])
    state3.positions[3, 2] = -0.5
    with pytest.raises(FloatingPointError, match="cage 3"):
        monitor3.observe(solver, state3, inv, None, state3.positions[:3], 2, 1)

    # 4. Flipping the solver-controlled tet 1 still aborts immediately.
    state2.positions[4, 2] = 0.5
    with pytest.raises(FloatingPointError, match="cage 3"):
        monitor2.observe(solver, state2, inv, None, state2.positions[:3], 2, 1)


def test_portable_mesh_replay_and_input_mismatch(monkeypatch, tmp_path):
    from test_staged_pin_release import _build_two_cloth_job
    inbox, out, copy = tmp_path / "in" / "job", tmp_path / "out" / "job", tmp_path / "replay"
    _build_two_cloth_job(inbox, job_id="job", release_frames=(2,4))
    config, arrays = load_job_npz(inbox / "job.npz")
    config["solver"]["fixed_baseline"] = True
    save_job_npz(inbox / "job.npz", arrays, config)
    write_manifest(inbox, ["job.npz"], job_id="job")
    runner.run_job_dir(inbox, out, mock_solve=True, checkpoint_dir=tmp_path / "first")
    package = inbox / "fixed_baseline.zip"
    shutil.copyfile(out / package.name, package)
    config["fixed_baseline_sha256"] = baseline.sha256_file(package)
    config["solver"]["soft_damping"] = 1.0

    def replay(dest):
        save_job_npz(inbox / "job.npz", arrays, config)
        write_manifest(inbox, ["job.npz", package.name], job_id="job")
        return runner.run_job_dir(inbox, dest, mock_solve=True, checkpoint_dir=tmp_path / "other")

    monkeypatch.setattr(runner, "build_soft_body_tets", lambda *a, **k: pytest.fail("Unexpected remesh"))
    assert replay(copy)["state"] == "done"
    assert package.name in {m["name"] for m in verify_manifest(copy)["files"]}
    assert (
        json.loads((out / "run_identity.json").read_text())["mesh_sha256"] ==
        json.loads((copy / "run_identity.json").read_text())["mesh_sha256"])
    arrays["soft_0_cage_rest"][0,0] += .001
    with pytest.raises(ValueError, match="does not match"):
        replay(tmp_path / "bad")
    assert not (tmp_path / "bad" / "done.flag").exists()
    with zipfile.ZipFile(package, "w") as f:
        f.writestr("extra.bin", b"other")
    with pytest.raises(ValueError, match="Invalid fixed"):
        baseline.PortableBaseline(tmp_path, tmp_path, package)
