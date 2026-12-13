# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nedo_hybrid import dynamic_pins as dyn
from nedo_hybrid.relative_damping import RelativeDamping, rigid_velocity
from nedo_hybrid.sanitizer import _query_closest_mesh_numpy


def _gap_job(gaps=(.003, .0018, .003), z=.004, mode="correct"):
    # An opposing fold approaches the supporting face. The support triangle
    # itself never changes, so support-only tests miss the clearance loss.
    plane = np.array([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]]) * .02
    frames = np.array([np.vstack((plane, plane + [0, 0, z + gap])) for gap in gaps], np.float32)
    faces = np.array([[0, 1, 2], [3, 5, 4]])
    config = {"frame_start": 15, "solver": {"body_contact_radius": .002, "pin_mode": mode, "substeps": 2}}
    tr = SimpleNamespace(
        attachment_body_ids=faces[:1],
        attachment_barycentric=np.array([[.25, .25, .5]]),
        attachment_offsets=np.array([[0., 0., z]]),
    )
    return config, [SimpleNamespace(index=7, cage_name="arm", tet_result=tr)], frames, faces


def test_dynamic_audit_does_not_change_targets_and_legacy_skips(tmp_path):
    args = _gap_job(mode="off")
    assert dyn.prepare_pin_motion(*args, tmp_path, "cpu") is None
    assert not (tmp_path / "dynamic_pins.json").exists()
    args[0]["solver"]["pin_mode"] = "audit"
    assert dyn.prepare_pin_motion(*args, tmp_path, "cpu") is None
    report = json.loads((tmp_path / "dynamic_pins.json").read_text("utf-8"))
    frame = report["frames"][1]
    assert frame["frame"] == 16
    row = frame["cages"]["7"]
    assert row["support_face"] == 0 and row["nearest_face"] == 1
    assert row["min_gap_m"] == pytest.approx(.0018)
    assert row["conflict_samples"] == 1 and row["max_correction_m"] == 0


def test_correct_substep_hysteresis_and_replay(tmp_path):
    args = _gap_job()
    before = args[2].copy()
    motion = dyn.prepare_pin_motion(*args, tmp_path, "cpu")
    assert motion.targets(0, 0, 0)[0, 2].item() == pytest.approx(.004)
    assert motion.targets(0, 1, .5)[0, 2].item() == pytest.approx(.004)
    assert motion.targets(0, 1, 1.)[0, 2].item() == pytest.approx(.0038)
    assert motion.targets(0, 2, .5)[0, 2].item() == pytest.approx(.0039)
    replay = dyn.prepare_pin_motion(*args, tmp_path, "cpu")
    assert torch.equal(motion.samples, replay.samples)
    np.testing.assert_array_equal(args[2], before)


@pytest.mark.parametrize("bad", ["flip", "degenerate", "limit", "recheck", "penetration"])
def test_reject_unsafe_corrections(tmp_path, bad):
    gap = {"limit": .0013, "recheck": .0018, "penetration": -.0002}.get(bad, .003)
    args = _gap_job(gaps=(.003, gap), z=.00205 if bad == "recheck" else .004)
    args[0]["solver"]["substeps"] = 1
    if bad == "flip":
        args[2][1, [1, 2]] = args[2][1, [2, 1]]
    if bad == "degenerate":
        args[2][1, 1] = args[2][1, 0]
    with pytest.raises(ValueError, match="frame 16, substep 1, cage 7, pin 0") as exc:
        dyn.prepare_pin_motion(*args, tmp_path, "cpu")
    err = json.loads((tmp_path / "dynamic_pins.json").read_text("utf-8"))["error"]
    assert err == str(exc.value)
    if bad == "recheck":
        assert "after correction" in err


@pytest.mark.parametrize("gaps,exceeded,previous,target", [
    # A gradual approach can exhaust the absolute cap without exceeding slew.
    ((.003, .0016, .0012, .0009), ["hard_cap"], .00084, .00204),
    ((.003, .0013), ["slew"], 0., .002),
    ((.003, .0009), ["hard_cap", "slew"], 0., .002),
])
def test_correction_limit_diagnostics(tmp_path, gaps, exceeded, previous, target):
    args = _gap_job(gaps=gaps)
    args[0]["solver"]["substeps"] = 1
    frame = 15 + len(gaps) - 1
    with pytest.raises(ValueError, match=f"Attachment correction exceeds clearance or slew limit: frame {frame}, "
                                         "substep 1, cage 7, pin 0, support face 0, proxy face 1") as exc:
        dyn.prepare_pin_motion(*args, tmp_path, "cpu")
    report = json.loads((tmp_path / "dynamic_pins.json").read_text("utf-8"))
    failure = report["failure"]
    assert report["error"] == str(exc.value)
    assert report["error"].endswith(f"(exceeded: {', '.join(exceeded)})")
    assert failure["exceeded_limits"] == exceeded
    assert failure["gap_m"] == pytest.approx(gaps[-1])
    assert failure["clearance_m"] == report["clearance_m"] == .002
    assert failure["raw_deficit_m"] == pytest.approx(.002 - gaps[-1])
    assert failure["target_clearance_m"] == pytest.approx(target)
    assert failure["previous_correction_m"] == pytest.approx(previous)
    assert failure["proposed_correction_m"] == pytest.approx(target - gaps[-1])
    assert failure["correction_delta_m"] == pytest.approx(target - gaps[-1] - previous)
    assert failure["hard_cap_m"] == .001
    assert failure["slew_limit_m"] == .0005


def test_proxy_export_audit_indices():
    module = Path(__file__).resolve().parents[1] / "blender_nedo" / "proxy_motion.py"
    spec = importlib.util.spec_from_file_location("proxy_motion", module)
    proxy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(proxy)
    _, _, frames, faces = _gap_job()
    frames[1, 1] = frames[1, 0]
    rows = proxy.audit_proxy_motion(frames, faces, 15)["frames"]
    assert rows[1]["frame"] == 16 and rows[1]["min_area_face"] == 0
    assert rows[1]["degenerate_count"] == rows[1]["small_area_count"] == 1
    assert rows[1]["max_displacement_m"] == pytest.approx(.04)
    frames[1, 1, 0] = np.nan
    with pytest.raises(ValueError, match="frame 16"):
        proxy.audit_proxy_motion(frames, faces, 15)


@pytest.mark.parametrize("fallback", [False, True])
def test_nearest_surface_matches_exact_full_mesh(monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(dyn, "cKDTree", None)
    rng = np.random.default_rng(437)
    verts = rng.normal(size=(192, 3, 3)) * .02 + rng.normal(size=(192, 1, 3))
    verts[-1] *= 10.
    faces = np.arange(3 * len(verts)).reshape(-1, 3)
    x = verts[:30].mean(1) + rng.normal(size=(30, 3)) * .05
    norms = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
    norms /= np.linalg.norm(norms, axis=1)[:, None]
    upper = np.linalg.norm(x - verts[:30].mean(1), axis=1)
    d, _, nearest, _ = dyn._surface(x, verts, norms, upper)
    _, exact, _, dist = _query_closest_mesh_numpy(x, verts.reshape(-1, 3), faces)
    np.testing.assert_allclose(np.abs(d), dist)
    np.testing.assert_array_equal(nearest, exact)


def _damping_fixture():
    anchors = torch.tensor([[0., 0., 0.], [.1, 0., 0.], [0., .11, 0.], [0., 0., .09]])
    positions = torch.cat((torch.zeros((1, 3)), anchors, torch.tensor([[.03, -.02, .12]])))
    tr = SimpleNamespace(pin_mask=[True] * 4 + [False], attachment_body_ids=np.arange(12).reshape(4, 3))
    soft = SimpleNamespace(vert_slice=slice(0, 5), tet_result=tr)
    perm = torch.tensor([0, 2, 5, 3, 4, 1])
    return soft, positions[perm], perm


@pytest.mark.parametrize("omega", [[0., 0., 0.], [2., -3., 5.]])
@pytest.mark.parametrize("mirror", [-1., 1.])
@pytest.mark.parametrize("rate", [0., 8.])
def test_translation_rotation_mirror_preserve_inertia_without_double_drag(omega, mirror, rate):
    soft, positions, perm = _damping_fixture()
    dt = .005
    damping = RelativeDamping.build([soft], 1, perm, dt, rate)
    vel = torch.tensor([.4, .03, -.25]) + torch.linalg.cross(torch.tensor(omega).expand_as(positions), positions)
    positions[:, 0] *= mirror
    vel[:, 0] *= mirror
    state = SimpleNamespace(positions=positions, velocity=vel, previous_velocity=vel.clone())
    inertial = positions + dt * math.exp(-12. * dt) * vel
    gravity = torch.tensor([0., -9.81 * dt ** 2, 0.])
    target = inertial + gravity
    before = inertial.clone()
    damping.apply(state, inertial, target)
    mask = perm == 5
    torch.testing.assert_close(inertial[mask], (positions + dt * vel)[mask], atol=1e-8, rtol=0.)
    torch.testing.assert_close(inertial[~mask], before[~mask], atol=0., rtol=0.)
    torch.testing.assert_close(target, inertial + gravity)
    assert torch.equal(state.velocity, state.previous_velocity)


def test_sudden_stop_retains_damped_rebound_and_aliased_target():
    soft, positions, perm = _damping_fixture()
    dt = .005
    damping = RelativeDamping.build([soft], 1, perm, dt, 8.)
    vel = torch.zeros_like(positions)
    vel[perm == 5, 0] = 1.
    state = SimpleNamespace(positions=positions, velocity=vel, previous_velocity=torch.ones_like(vel))
    for _ in range(4):
        inertial = positions.clone()
        damping.apply(state, inertial, inertial)
        state.velocity = (inertial - positions) / dt
    assert state.velocity[perm == 5, 0].item() == pytest.approx(math.exp(-8. * dt * 4), abs=2e-6)


def test_rank_loss_translation_and_trusted_skeleton():
    pts = torch.zeros(3, 3)
    v = torch.tensor([[1., 0., 0.]]).expand_as(pts)
    queries = torch.tensor([[.1, 0., 0.]])
    w = torch.ones(3, 1)
    torch.testing.assert_close(rigid_velocity(pts, v, queries, w), v[:1])
    ref = rigid_velocity(pts, v, queries, w, bone_omega=torch.tensor([0., 0., 2.]))
    torch.testing.assert_close(ref, torch.tensor([[1., .2, 0.]]))


def test_rank_loss_uses_previous_pose_when_observable():
    old = torch.tensor([[1., 0., 0.], [-1., 1., 0.], [0., -1., 0.]])
    omega = torch.tensor([0., 0., 2.])
    previous = torch.linalg.cross(omega.expand_as(old), old)
    q = torch.tensor([[.1, 0., 0.]])
    result = rigid_velocity(torch.zeros_like(old), -old, q, torch.ones(3, 1),
                            previous=previous, dt=1.)
    torch.testing.assert_close(result, torch.tensor([[0., .2, 0.]]))


def test_slender_32_to_1_anchor_strip_preserves_observable_rigid_rotation():
    # Planar 32:1 strip along X (det / scale^3 << 1e-3): rotation about Y & Z must survive.
    pts = torch.tensor([[-0.16, -0.005, 0.], [0.16, -0.005, 0.],
                        [-0.16,  0.005, 0.], [0.16,  0.005, 0.]], dtype=torch.float32)
    omega = torch.tensor([0., 1.5, -2.0], dtype=torch.float32)
    u = torch.tensor([0.3, -0.2, 0.1], dtype=torch.float32)
    vel = u + torch.linalg.cross(omega.expand_as(pts), pts)
    queries = torch.tensor([[0.05, 0.0, 0.08], [-0.04, 0.0, -0.06]], dtype=torch.float32)
    expected = u + torch.linalg.cross(omega.expand_as(queries), queries)
    actual = rigid_velocity(pts, vel, queries, torch.ones(len(pts), 1))
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)


def test_closed_fold_normal_disagreement_is_not_a_false_penetration():
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    tri = xyz[[[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    normal[0] *= -1
    pts = np.array([[.2, .2, -.01], [.2, .2, .001]])
    d, _, hit, uncertain = dyn._surface(pts, tri, normal, np.array([.02, .02]), closed=True,
                                       clearance=.002)
    np.testing.assert_array_equal(hit, [0, 0])
    np.testing.assert_allclose(d, [.01, -.001])
    assert uncertain.all()


def test_clear_correct_mode_uses_unchanged_upstream_path(tmp_path):
    args = _gap_job(gaps=(.003, .004))
    assert dyn.prepare_pin_motion(*args, tmp_path, "cpu") is None


def test_prediction_hook_updates_preallocated_targets_in_place():
    from nedo_hybrid.hybrid_solver import HybridSolver

    class Upstream:
        def predict(self, state, control, *, inertial_out=None, target_out=None):
            inertial_out.copy_(state.positions + .002 * state.velocity)
            target_out.copy_(inertial_out)
            return inertial_out, target_out

    class Bound(HybridSolver, Upstream):
        pass

    soft, x, perm = _damping_fixture()
    solver = object.__new__(Bound)
    solver.model = SimpleNamespace(config=SimpleNamespace(dt=.005))
    solver.iteration_graph = object()
    solver.enable_relative_damping([soft], 1, perm, 20.)
    assert solver.iteration_graph is None
    v = torch.ones_like(x)
    state = SimpleNamespace(positions=x, velocity=v)
    a, b = torch.empty_like(x), torch.empty_like(x)
    inertia, target = solver.predict(state, None, inertial_out=a, target_out=b)
    assert inertia is a and target is b
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a[perm == 5], (x + .005 * v)[perm == 5])
    torch.testing.assert_close(a[perm != 5], (x + .002 * v)[perm != 5])
