# SPDX-License-Identifier: Apache-2.0
"""CPU verification of the v0.6.0 solver physics and job contract."""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nedo_hybrid import baseline, hybrid_model
from nedo_hybrid.cloth_controls import ClothControls, CompliantPinEnergy, _stitch_filters, parse_compliant_pin
from nedo_hybrid.dynamic_pins import parse_pin_attachment_mode, prepare_pin_motion
from nedo_hybrid.hybrid_model import HybridModelBuilder, TetMaterial, reorder_hybrid
from nedo_hybrid.hybrid_solver import HybridSolver, default_hybrid_solver_config, validate_hybrid_solver_config
from nedo_hybrid.manifest import load_job_npz, save_job_npz, verify_manifest, write_manifest
from nedo_hybrid.pc2 import read_pc2
from nedo_hybrid.runner import (
    _build_cloth_pin_trajs, _build_hybrid_bundle_torch, _enable_soft_gravity, _prepare_job_meshes,
    run_job_dir,
)
from nedo_hybrid.soft_gravity import SoftGravityCompensationEnergy, parse_gravity_scale
from test_staged_pin_release import _build_two_cloth_job


def _rotation_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rigid_job(mode="rigid_kabsch", attachment="auto"):
    support = np.array([[-.02, -.02, 0.], [.02, -.02, 0.], [.02, .02, 0.], [-.02, .02, 0.]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    bary = np.array([[.75, .15, .1], [.1, .6, .3], [.2, .1, .7], [.25, .15, .6]])
    # Repeated pins on one triangle must not change the fit weights.
    ids = faces[[0, 0, 0, 1]]
    offsets = np.array([[0., 0., .003], [0., 0., .006], [0., 0., .004], [0., 0., .008]])
    rest_pins = (bary[:, :, None] * support[ids]).sum(1) + offsets
    tet = SimpleNamespace(vertices=rest_pins, pin_mask=np.ones(len(ids), bool), attachment_body_ids=ids,
                          attachment_barycentric=bary, attachment_offsets=offsets)
    shear = np.array([[2.6, .65, 0], [.65, 2.6, 0], [0, 0, 1]])
    theta = 2 * np.pi / 3
    shift = np.array([.01, .09, -.02])
    posed = support @ shear @ _rotation_x(theta).T + shift
    frames = np.stack([support, posed])
    config = {"frame_start": 32, "solver": {"pin_mode": mode, "substeps": 4},
              "softs": [{"index": 7, "pin_attachment_mode": attachment}]}
    return config, [SimpleNamespace(index=7, cage_name="arm", tet_result=tet)], frames, faces, theta, shift


@pytest.mark.parametrize("mode,attachment", [
    ("rigid_kabsch", "auto"), ("rigid_kabsch", None), ("off", "rigid_kabsch"),
])
def test_rigid_pin_motion_stretch_slerp_and_report(tmp_path, mode, attachment):
    config, softs, frames, faces, theta, shift = _rigid_job(mode, attachment)
    assert np.linalg.norm(frames[1, 1] - frames[1, 0]) / np.linalg.norm(frames[0, 1] - frames[0, 0]) > 2.5
    motion = prepare_pin_motion(config, softs, frames, faces, tmp_path, "cpu")
    replay = prepare_pin_motion(config, softs, frames, faces, tmp_path, "cpu")
    assert torch.equal(motion.samples, replay.samples)
    rest = motion.targets(0, 0, 0.0).numpy()
    lengths = np.linalg.norm(rest[:, None] - rest, axis=-1)
    for alpha in (0., .25, .375, .5, .75, 1.):
        actual = motion.targets(0, 1, alpha).numpy()
        np.testing.assert_allclose(actual, rest @ _rotation_x(theta * alpha).T + shift * alpha, atol=1e-8)
        np.testing.assert_allclose(np.linalg.norm(actual[:, None] - actual, axis=-1), lengths, atol=1e-8)
    report = json.loads((tmp_path / "dynamic_pins.json").read_text())
    assert report["mode"] == mode and report["substeps"] == 4
    for frame in report["frames"]:
        cage = frame["cages"]["7"]
        assert cage["pin_attachment_mode"] == "rigid_kabsch"
        assert cage["max_base_stretch"] == 1.0
        assert np.isfinite(cage["min_gap_m"])
    cage = report["frames"][1]["cages"]["7"]
    assert report["frames"][1]["frame"] == 33 and cage["rigid_fit_rms_mm"] > 10.


def test_rigid_midpoint_is_invariant_under_world_translation(tmp_path):
    support = np.array([[-.01, -.01, 0.], [.02, -.01, 0.], [-.01, .02, 0.]])
    faces = np.array([[0, 1, 2]])
    bary = np.array([[.5, .3, .2], [.25, .5, .25]])
    offsets = np.array([[0., 0., .003], [0., 0., .006]])
    rest = bary @ support + offsets
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    config = {"solver": {"pin_mode": "rigid_kabsch", "substeps": 2}, "softs": [{"index": 0}]}
    midpoints = []
    for center in (np.zeros(3), np.array([1., 0., 0.])):
        frames = np.stack((support, support @ rotation.T)) + center
        tet = SimpleNamespace(vertices=rest + center, pin_mask=np.ones(len(rest), bool),
                              attachment_body_ids=np.repeat(faces, len(rest), axis=0),
                              attachment_barycentric=bary, attachment_offsets=offsets)
        motion = prepare_pin_motion(config, [SimpleNamespace(index=0, cage_name="support", tet_result=tet)],
                                    frames, faces, tmp_path, None)
        midpoints.append(motion.targets(0, 1, .5) - center)
        np.testing.assert_allclose(motion.targets(0, 1, 1.) - center, rest @ rotation.T, atol=1e-6, rtol=0)
    assert np.linalg.norm(midpoints[0] - midpoints[1], axis=1).max() < 1e-6


def test_rank_deficient_proxy_keeps_previous_rotation_and_tracks_centroid(tmp_path):
    config, softs, frames, faces, theta, _ = _rigid_job()
    center = np.array([.15, .08, .04])
    frames = np.concatenate((frames, np.broadcast_to(center, (1, 4, 3))))
    motion = prepare_pin_motion(config, softs, frames, faces, tmp_path, "cpu")
    rest = softs[0].tet_result.vertices
    np.testing.assert_allclose(motion.targets(0, 2, 1.), rest @ _rotation_x(theta).T + center, atol=1e-8)


@pytest.mark.parametrize("mode", ["off", "audit", "rigid_kabsch"])
def test_cage_override_keeps_other_triangle_cages_on_legacy_targets(tmp_path, mode):
    config, softs, frames, faces, _, _ = _rigid_job(mode, "rigid_kabsch")
    config["softs"].append({"index": 8, "pin_attachment_mode": "triangle"})
    softs.append(SimpleNamespace(index=8, cage_name="legacy", tet_result=softs[0].tet_result))
    motion = prepare_pin_motion(config, softs, frames, faces, tmp_path, "cpu")
    assert motion.targets(0, 1, 1.) is not None
    assert motion.targets(1, 1, 1.) is None
    if mode != "rigid_kabsch":
        config["softs"][0]["pin_attachment_mode"] = "auto"
        assert prepare_pin_motion(config, softs, frames, faces, tmp_path, "cpu") is None


class _Energy:
    has_cloth_elasticity = True

    def __init__(self, model=None, force_y=None):
        self.model = model
        self.force_y = force_y

    def evaluate(self, x, *args, **kwargs):
        gravity = x.new_zeros(()) if self.force_y is None else (self.force_y * x[:, 1]).sum()
        return gravity, {"gravity": gravity}

    def gradient(self, x, *args, **kwargs):
        grad = torch.zeros_like(x)
        if self.force_y is not None:
            grad[:, 1] = self.force_y
        return grad


def _finite_difference(energy, x):
    result = torch.empty_like(x)
    for i, j in np.ndindex(*x.shape):
        dx = torch.zeros_like(x)
        dx[i, j] = 1e-6
        result[i, j] = (energy.evaluate(x + dx)[0] - energy.evaluate(x - dx)[0]) / 2e-6
    return result


@pytest.mark.parametrize("scale", [0., .5, 1.])
def test_soft_gravity_compensation_energy_gradient_and_output_buffer(scale):
    x = torch.arange(15, dtype=torch.float64).reshape(5, 3) / 8
    forces = torch.tensor([2., 4., 8., 16., 32.], dtype=torch.float32)
    free = torch.tensor([2, 4])
    base = _Energy(force_y=forces)
    energy = SoftGravityCompensationEnergy(base, free, (1 - scale) * forces[free], {11: scale})
    expected = base.gradient(x)
    expected[free, 1] *= scale
    value, terms = energy.evaluate(x)
    torch.testing.assert_close(value, (expected * x).sum())
    torch.testing.assert_close(terms["soft_gravity_compensation"], -((1 - scale) * forces[free] * x[free, 1]).sum())
    out = torch.empty_like(x)
    assert energy.gradient(x, out=out) is out
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(out, _finite_difference(energy, x))
    assert energy.has_cloth_elasticity and HybridSolver._base_physical_energy(SimpleNamespace(energy=energy)) is base


def test_soft_gravity_binds_only_free_reordered_tets_and_skips_unit_scales():
    mass = torch.tensor([1., 2., 3., 4., 5., 6., 7.])
    model = SimpleNamespace(vertex_mass=mass, pinned=torch.tensor([0, 0, 0, 1, 0, 0, 1], dtype=torch.bool),
                            config=SimpleNamespace(gravity=10.))
    perm = torch.tensor([1, 0, 4, 2, 6, 5, 3])
    softs = [SimpleNamespace(index=11, gravity_scale=.5, vert_slice=slice(0, 2)),
             SimpleNamespace(index=21, gravity_scale=0., vert_slice=slice(2, 4)),
             SimpleNamespace(index=52, gravity_scale=1., vert_slice=slice(4, 5))]
    base = _Energy(model, mass * 10.)
    solver = SimpleNamespace(energy=base, model=model, iteration_graph=object())
    _enable_soft_gravity(solver, softs, 2, perm)
    assert solver.energy.free_indices.tolist() == [2, 5]
    torch.testing.assert_close(solver.energy.comp_force_y, torch.tensor([30., 60.]))
    assert solver.energy.scale_by_cage == {11: .5, 21: 0., 52: 1.}
    assert solver.iteration_graph is None
    solver.energy, solver.iteration_graph = base, object()
    for cage in softs:
        cage.gravity_scale = 1.
    _enable_soft_gravity(solver, softs, 2, perm)
    assert solver.energy is base and solver.iteration_graph is not None


@pytest.mark.parametrize("value", [-.1, 1.01, np.inf, np.nan])
def test_invalid_soft_gravity(value):
    with pytest.raises(ValueError, match="gravity_scale"):
        parse_gravity_scale(value)


class _Detector:
    def __init__(self, model, config):
        self.model = model


class _Solver:
    def __init__(self, model):
        self.model = model
        self.config = default_hybrid_solver_config()
        self.energy = _Energy(model)
        self.detector = _Detector(model, self.config)
        self.iteration_graph = object()
        self.dat = SimpleNamespace()

    def attach_stitch_energy(self, indices, ratios, stiffness, ids, attachment_stiffness):
        self.energy = SimpleNamespace(base=self.energy, indices=indices, stiffness=stiffness,
                                      gradient=self.energy.gradient)


def _cloth_job(tmp_path, *, cloth_options=None, solver_options=None):
    a = np.array([[9, 9, 9], [0, 1, 0], [1, 1, 0], [0, 1, 1], [0, 1, 0]], np.float32)
    b = np.array([[0, 1, 0], [-1, 1, 0], [0, 1, 1]], np.float32)
    config = {"num_frames": 5, "cloths": [{"index": 7, **(cloth_options or {})}, {"index": 12}],
              "solver": solver_options or {}}
    arrays = {"body_frames": np.empty((5, 0, 3)), "body_faces": np.empty((0, 3), dtype=np.int32)}
    for index, rest, face, pin in [(7, a, [4, 2, 3], 1), (12, b, [0, 2, 1], None)]:
        prefix = f"cloth_{index}"
        frames = np.repeat(rest[None], 5, axis=0)
        frames[1:] += np.arange(1, 5)[:, None, None] * np.array([.1, .2, .3])
        arrays.update({f"{prefix}_rest": rest, f"{prefix}_frames": frames,
                       f"{prefix}_faces": [face], f"{prefix}_pin_mask": np.arange(len(rest)) == pin,
                       f"{prefix}_inv_world": np.repeat(np.eye(4)[None], 5, axis=0)})
    prepared = _prepare_job_meshes(config, arrays, tmp_path, None)
    bundle, _ = _build_hybrid_bundle_torch(*prepared, "cpu")
    _, inverse = reorder_hybrid(bundle)
    solver = _Solver(HybridModelBuilder(bundle).build())
    state = SimpleNamespace(positions=bundle.initial_positions, collision_snapshot=object())
    return config, prepared[0], solver, inverse, state


def _id(cloths, inverse, cloth, original):
    c = cloths[cloth]
    return inverse[c.vert_slice.start + c.sanitize.sim_to_orig[original]]


def test_cross_cloth_stitches_map_welded_indices_and_restore_contact(tmp_path):
    config, cloths, solver, inverse, state = _cloth_job(tmp_path)
    config["cross_stitches"] = [dict(cloth_a=0, cloth_b=1, pairs=[[1, 0], [3, 2]], break_frame=3, stiffness=2400.)]
    controls = ClothControls(config, cloths)
    a, b = _id(cloths, inverse, 0, 1), _id(cloths, inverse, 1, 0)
    assert cloths[0].sanitize.sim_to_orig[1] == cloths[0].sanitize.sim_to_orig[4]
    faces = solver.model.faces.clone()
    checked = controls.initial_contact_faces(state.positions, faces, inverse)
    assert not (checked == b).any() and (faces == b).any()
    base = solver.energy
    controls.bind(solver, inverse)
    assert solver.energy.stiffness == 2400.
    assert [int(a), int(b), int(b)] in solver.energy.indices.tolist()
    hit = (faces == b).any(1).nonzero().flatten()[0]
    key = a * len(faces) + hit
    assert key in solver.detector.model.vertex_triangle_filter
    controls.before_step(state, 2, 1.)
    assert solver.energy.base is base
    before = state.positions.clone()
    solver.iteration_graph = object()
    controls.before_step(state, 3, .25)
    assert solver.energy is base and solver.iteration_graph is None and state.collision_snapshot is None
    assert key not in solver.detector.model.vertex_triangle_filter
    assert torch.equal(state.positions, before)
    config["cross_stitches"][0]["break_frame"] = 0
    assert torch.equal(ClothControls(config, cloths).initial_contact_faces(before, faces, inverse), faces)


def test_stitches_stay_outermost_and_use_maximum_active_stiffness(tmp_path):
    config, cloths, solver, inverse, state = _cloth_job(
        tmp_path, cloth_options={"pin_stiffness": 400., "pin_axes": "Z"},
        solver_options={"ground_enabled": True},
    )
    base = solver.energy
    gravity = SoftGravityCompensationEnergy(base, torch.empty(0, dtype=torch.long), torch.empty(0), {})
    solver.energy = gravity
    config["cross_stitches"] = [dict(cloth_a=0, cloth_b=1, pairs=[[1, 0]], break_frame=2, stiffness=2400.),
                                dict(cloth_a=0, cloth_b=1, pairs=[[3, 2]], break_frame=-1)]
    controls = ClothControls(config, cloths)
    controls.bind(solver, inverse)
    assert solver.energy.stiffness == 2400. and len(solver.energy.indices) == 2
    assert controls.stitch_metrics() == {"effective_stitch_stiffness": 2400., "mixed_stitch_stiffness": True}
    assert solver.energy.base.base.base is gravity
    assert HybridSolver._base_physical_energy(solver) is base
    controls.before_step(state, 2, .25)
    assert solver.energy.stiffness == 1000. and len(solver.energy.indices) == 1
    assert controls.stitch_metrics() == {"effective_stitch_stiffness": 1000., "mixed_stitch_stiffness": False}


def test_stitch_filters_accept_unsorted_vertex_triangle_keys(tmp_path, monkeypatch):
    _, cloths, solver, inverse, _ = _cloth_job(tmp_path)
    pairs = torch.stack([_id(cloths, inverse, 0, 1), _id(cloths, inverse, 1, 0)]).reshape(1, 2)
    expected = _stitch_filters(solver.model, pairs, 2)
    contact_filter_keys = hybrid_model.contact_filter_keys

    def unsorted_keys(*args):
        vt, ee = contact_filter_keys(*args)
        assert len(vt.unique()) > 1
        return vt.sort(descending=True).values, ee

    monkeypatch.setattr(hybrid_model, "contact_filter_keys", unsorted_keys)
    actual = _stitch_filters(solver.model, pairs, 2)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


@pytest.mark.parametrize("patch,message", [
    ({"cloth_a": -1}, "cloth index"), ({"cloth_b": 12}, "cloth index"),
    ({"cloth_b": 0}, "different cloths"), ({"pairs": [[-1, 1]]}, "out of range"),
    ({"pairs": [[1, 3]]}, "out of range"), ({"pairs": [[0, 1]]}, "orphaned"),
    ({"pairs": [[1., 1]]}, "integer vertex pairs"), ({"break_frame": 1.5}, "integer frame"),
    ({"stiffness": np.inf}, "stiffness"),
])
def test_cross_stitch_invalid_input(tmp_path, patch, message):
    config, cloths, *_ = _cloth_job(tmp_path)
    config["cross_stitches"] = [{**dict(cloth_a=0, cloth_b=1, pairs=[[1, 0]]), **patch}]
    with pytest.raises(ValueError, match=message):
        ClothControls(config, cloths)


def test_post_release_friction_inference_graph_transition_and_resume(tmp_path):
    config, cloths, solver, inverse, state = _cloth_job(
        tmp_path, cloth_options={"pin_release_frame": 4}, solver_options={"post_release_friction": .12}
    )
    config["cross_stitches"] = [dict(cloth_a=0, cloth_b=1, pairs=[[1, 0]], break_frame=2)]
    controls = ClothControls(config, cloths)
    controls.bind(solver, inverse)
    assert controls.metrics() == {"post_release_friction_applied": False, "post_release_frame": 2,
                                  "effective_stitch_stiffness": 1000., "mixed_stitch_stiffness": False}
    controls.before_step(state, 1, 1.)
    assert solver.model.material.friction == .6
    controls.before_step(state, 2, .25)
    assert solver.model.material.friction == solver.model.material.cloth_friction == .12
    assert controls.metrics()["post_release_friction_applied"] and solver.iteration_graph is None
    solver.iteration_graph = graph = object()
    controls.before_step(state, 2, .5)
    assert solver.iteration_graph is graph
    resumed = _Solver(replace(solver.model, material=replace(solver.model.material, friction=.6)))
    controls.bind(resumed, inverse, frame=3)
    assert resumed.model.material.friction == .12 and controls.metrics()["post_release_friction_applied"]
    config["solver"]["post_release_frame"] = 4
    assert ClothControls(config, cloths).post_release_frame == 4


@pytest.mark.parametrize("split_model", [False, True])
def test_contact_friction_keeps_cloth_and_tet_materials_in_sync(tmp_path, split_model):
    _, _, solver, _, _ = _cloth_job(tmp_path)
    solver.model.tet_material = TetMaterial(friction=.6, young_modulus=450.)
    if split_model:
        solver.energy.model = replace(solver.model)
    HybridSolver.set_contact_friction(solver, .2)
    assert solver.model.material.friction == solver.model.tet_material.friction == .2
    assert solver.model.material.cloth_friction == solver.model.tet_material.cloth_friction == .2
    assert solver.model.tet_material.young_modulus == 450.
    assert solver.energy.model.material is solver.model.material
    assert solver.energy.model.tet_material is solver.model.tet_material
    assert solver.iteration_graph is None


@pytest.mark.parametrize("value", [-.1, np.inf, np.nan])
def test_invalid_post_release_friction(value):
    with pytest.raises(ValueError, match="post_release_friction"):
        ClothControls({"solver": {"post_release_friction": value}}, [])


@pytest.mark.parametrize("axes,locked", [("Z", [1]), ("XY", [0, 2]), ("XYZ", [0, 1, 2])])
def test_compliant_pins_energy_gradient_substep_targets_and_release(tmp_path, axes, locked):
    config, cloths, solver, inverse, state = _cloth_job(
        tmp_path, cloth_options={"pin_stiffness": 2400., "pin_axes": axes, "pin_release_frame": 3},
    )
    controls = ClothControls(config, cloths)
    controls.bind(solver, inverse)
    assert not solver.model.pinned.any()
    assert all(traj.shape[1] == 0 for traj in _build_cloth_pin_trajs(cloths, 5, "cpu"))
    pin = _id(cloths, inverse, 0, 1)
    energy = solver.energy
    assert isinstance(energy, CompliantPinEnergy) and energy.indices.tolist() == [int(pin)]
    controls.before_step(state, 2, .25)
    target = state.positions[pin] + torch.tensor([.1, .2, .3]) * 1.25
    torch.testing.assert_close(energy.targets[0], target)
    x = state.positions.double().clone()
    x[pin] = target + torch.tensor([.3, .4, .5])
    delta = x[pin] - energy.targets[0]
    expected = torch.zeros_like(x)
    expected[pin, locked] = 2400. * delta[locked]
    value, terms = energy.evaluate(x)
    torch.testing.assert_close(value, .5 * 2400. * delta[locked].square().sum())
    torch.testing.assert_close(value, terms["compliant_pins"])
    torch.testing.assert_close(energy.gradient(x), expected)
    torch.testing.assert_close(energy.gradient(x), _finite_difference(energy, x))
    controls.before_step(state, 3, .25)
    assert energy.evaluate(x)[0] == 0. and not energy.gradient(x).any()


@pytest.mark.parametrize("item", [{"pin_stiffness": -1.}, {"pin_stiffness": np.nan},
                                 {"pin_axes": ""}, {"pin_axes": "ZZ"}, {"pin_axes": "W"}])
def test_invalid_compliant_pin_config(item):
    with pytest.raises(ValueError, match="pin_"):
        parse_compliant_pin(item)


def test_draft_validation_preserves_production_guard():
    with pytest.raises(ValueError, match="iterations >= 30"):
        default_hybrid_solver_config(iterations=24)
    with pytest.raises(ValueError, match="iterations >= 18"):
        default_hybrid_solver_config(iterations=17, allow_draft=True)
    cfg = default_hybrid_solver_config(iterations=18, allow_draft=True)
    validate_hybrid_solver_config(replace(cfg, cuda_graph=False))
    with pytest.raises(ValueError, match="dat=True"):
        validate_hybrid_solver_config(replace(cfg, dat=False))


def test_v060_optional_fields_accept_explicit_null_in_job(tmp_path):
    inbox = tmp_path / "null-options"
    _build_two_cloth_job(inbox, job_id=inbox.name, release_frames=None, num_frames=3)
    config, arrays = load_job_npz(inbox / "job.npz")
    config["cloths"][0].update(pin_stiffness=None, pin_axes=None)
    config["softs"][0].update(gravity_scale=None, pin_attachment_mode=None)
    config["solver"].update(post_release_friction=None, post_release_frame=None, draft_mode=None)
    config["cross_stitches"] = None
    save_job_npz(inbox / "job.npz", arrays, config)
    write_manifest(inbox, ["job.npz"], job_id=inbox.name)
    outbox = tmp_path / "result"
    assert run_job_dir(inbox, outbox, mock_solve=True)["state"] == "done"
    assert parse_compliant_pin(config["cloths"][0]) == (0.0, (True, True, True))
    assert parse_gravity_scale(None) == 1.0
    assert parse_pin_attachment_mode(None) == "auto"
    metrics = json.loads((outbox / "metrics.json").read_text())
    assert metrics["soft_gravity_scales"] == {"0": 1.0}
    assert "post_release_frame" not in metrics


@pytest.mark.parametrize("release_frame", [None, 3])
def test_negative_post_release_frame_infers_earliest_event(tmp_path, release_frame):
    config, cloths, _, _, _ = _cloth_job(
        tmp_path, cloth_options={"pin_release_frame": release_frame},
        solver_options={"post_release_friction": .12, "post_release_frame": -1},
    )
    assert ClothControls(config, cloths).post_release_frame == release_frame


def test_fixed_baseline_orders_hard_and_compliant_pins_separately(tmp_path):
    inbox = tmp_path / "baseline-job"
    _build_two_cloth_job(inbox, job_id=inbox.name, release_frames=None, num_frames=5)
    config, arrays = load_job_npz(inbox / "job.npz")
    config["solver"]["fixed_baseline"] = True
    checkpoints = tmp_path / "checkpoints"

    def run(stiffness, outbox):
        config["cloths"][0]["pin_stiffness"] = stiffness
        save_job_npz(inbox / "job.npz", arrays, config)
        write_manifest(inbox, ["job.npz"], job_id=inbox.name)
        assert run_job_dir(inbox, outbox, mock_solve=True, checkpoint_dir=checkpoints)["state"] == "done"
        return json.loads((outbox / "run_identity.json").read_text())["mesh_sha256"]

    digest = run(0., tmp_path / "hard")
    assert run(500., tmp_path / "compliant") == digest
    root = checkpoints / "baselines"
    orders = [root / f"{baseline.signature([digest, released])}.order.npz" for released in ([], [0])]
    hard, compliant = (load_job_npz(path)[1] for path in orders)
    assert len(hard["pin_slots"]) > len(compliant["pin_slots"])


def test_mock_solve_all_v060_features(tmp_path):
    inbox = tmp_path / "v060-all-physics"
    job_id = inbox.name
    _build_two_cloth_job(inbox, job_id=job_id, release_frames=(4, None), num_frames=6)
    config, arrays = load_job_npz(inbox / "job.npz")
    config["solver"].update(draft_mode=True, substeps=8, iterations=55,
                            pin_mode="off", post_release_friction=.2)
    config["softs"][0].update(gravity_scale=0., pin_attachment_mode="rigid_kabsch")
    config["cloths"][0].update(pin_stiffness=1400., pin_axes="Z")
    config["cross_stitches"] = [dict(cloth_a=0, cloth_b=1, pairs=[[0, 0]], stiffness=2400., break_frame=3)]
    save_job_npz(inbox / "job.npz", arrays, config)
    write_manifest(inbox, ["job.npz"], job_id=job_id, version=1)
    outbox = tmp_path / "result"
    result = run_job_dir(inbox, outbox, mock_solve=True)
    assert result["state"] == "done"
    metrics = json.loads((outbox / "metrics.json").read_text())
    assert metrics["draft_mode"] and metrics["substeps"] == 3 and metrics["iterations"] == 24
    assert metrics["soft_gravity_scales"] == {"0": 0.}
    assert metrics["post_release_frame"] == 3 and metrics["post_release_friction_applied"]
    assert metrics["pin_release_frames"] == {"Cloth0": 4}
    files = {item["name"] for item in verify_manifest(outbox)["files"]}
    assert {"cloth_0.pc2", "cloth_1.pc2", "soft_0_body.pc2", "dynamic_pins.json"} <= files
    pin_report = json.loads((outbox / "dynamic_pins.json").read_text())
    assert pin_report["substeps"] == 3
    assert pin_report["frames"][-1]["cages"]["0"]["max_base_stretch"] == 1.
    _, cloth_a = read_pc2(outbox / "cloth_0.pc2")
    _, cloth_b = read_pc2(outbox / "cloth_1.pc2")
    assert np.linalg.norm(cloth_a[2, 0] - cloth_b[2, 0]) < np.linalg.norm(cloth_a[3, 0] - cloth_b[3, 0])
    _, soft = read_pc2(outbox / "soft_0_body.pc2")
    np.testing.assert_array_equal(soft, np.broadcast_to(soft[0], soft.shape))
