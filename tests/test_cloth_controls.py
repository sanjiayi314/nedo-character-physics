# SPDX-License-Identifier: Apache-2.0
"""Control integration through the real garment sanitizer, bundle and Morton ordering."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nedo_hybrid.cloth_controls import ClothControls, ground_friction, ground_project, sanitize_garment
from nedo_hybrid.hybrid_model import HybridModelBuilder, reorder_hybrid
from nedo_hybrid.hybrid_solver import default_hybrid_solver_config
from nedo_hybrid.runner import _prepare_job_meshes, _build_hybrid_bundle_torch


class _Detector:
    def __init__(self, model, config):
        self.model = model


class _Solver:
    """Isolate stitch installation and DAT calls without importing CUDA."""
    def __init__(self, model):
        self.model = model
        self.config = default_hybrid_solver_config()
        self.detector = _Detector(model, self.config)
        self.energy = object()
        self.dat = SimpleNamespace(project=lambda snapshot, proposed, current, **kw: proposed)
        self.iteration_graph = object()

    def attach_stitch_energy(self, indices, ratios, stiffness, attachment_ids, attachment_stiffness):
        assert not ratios.any() and not len(attachment_ids) and stiffness > 0
        self.energy = SimpleNamespace(indices=indices, base=self.energy)


def _ring():
    angles = np.linspace(0., 2 * np.pi - 0.002, 9)
    rest = np.array([[.1*np.cos(a), y, .1*np.sin(a)] for a in angles for y in (0., .02)], np.float32)
    faces = np.array([tri for i in range(0, 16, 2) for tri in ((i,i+2,i+3),(i,i+3,i+1))], np.int32)
    return rest, faces


def _setup(tmp_path, count=1, **options):
    config = {"cloths": [], "num_frames": 8, "solver": options}
    arrays = {"body_frames": np.zeros((8, 0, 3)), "body_faces": np.empty((0, 3), dtype=np.int32)}
    for k in range(count):
        rest, faces = _ring()
        rest[:, 1] += k * .1 + .5
        arrays[f"cloth_{k}_rest"] = rest
        arrays[f"cloth_{k}_faces"] = faces
        arrays[f"cloth_{k}_frames"] = np.repeat(rest[None], 8, axis=0)
        arrays[f"cloth_{k}_pin_mask"] = np.zeros(len(rest), bool)
        arrays[f"cloth_{k}_inv_world"] = np.repeat(np.eye(4)[None], 8, axis=0)
        arrays[f"cloth_{k}_u"] = np.repeat(np.linspace(0., 1., 9), 2)
        config["cloths"].append(dict(index=k, shrink_ratio=.8, shrink_start_frame=0,
                                     shrink_end_frame=2, seam_pairs=[[0,16],[1,17]], seam_open_frame=3+k))
    prepared = _prepare_job_meshes(config, arrays, tmp_path, None)
    cloths = prepared[0]
    bundle, _ = _build_hybrid_bundle_torch(*prepared, torch.device("cpu"))
    _, inverse = reorder_hybrid(bundle)
    solver = _Solver(HybridModelBuilder(bundle).build())
    state = SimpleNamespace(positions=bundle.initial_positions, velocity=bundle.initial_positions * 2,
                            collision_snapshot=object())
    return config, cloths, solver, inverse, state


def test_swept_separation_is_conservative_when_axial_projection_overlaps():
    from nedo_hybrid.cloth_controls import _triangle_gap_lower_bound
    a = torch.tensor([[0., 0., 0.], [.01, .01, 0.], [.01, .01, .01]])
    x = torch.cat((a, a + torch.tensor([.05, .0, .0])))
    faces = (torch.tensor([[0,1,2]]), torch.tensor([[3,4,5]]))
    bound = _triangle_gap_lower_bound(x, faces, x)
    assert float(bound) == pytest.approx(.04)
    # Frame endpoints are clear, but the triangles cross half-way.
    assert float(_triangle_gap_lower_bound(x, faces, x.roll(3, 0))) == 0


def test_repeated_seam_endpoints_survive_weld_but_unrelated_duplicates_do_not():
    rest, faces = _ring()
    rest[-2:] = rest[:2]
    rest = np.vstack([rest, rest[3]])
    faces[0, 2] = 18
    mesh = sanitize_garment(rest, faces, {"seam_pairs": [[0,16],[1,17]]})
    assert mesh.duplicate_verts_welded == 1
    assert mesh.sim_to_orig[18] == mesh.sim_to_orig[3]
    assert mesh.sim_to_orig[0] != mesh.sim_to_orig[16]
    with pytest.raises(ValueError, match="Split"):
        sanitize_garment(rest, faces, {"seam_pairs": [[0,2]]})
    for bad in ([[0,0]], [[0,99]], [[1,2],[1,3]], [[0.5,1]]):
        with pytest.raises(ValueError):
            sanitize_garment(rest, faces, {"seam_pairs": bad})


def test_substep_shrink_changes_only_material_length_and_keeps_warp_pointer(tmp_path):
    cfg, cloths, solver, inverse, state = _setup(tmp_path)
    model = solver.model
    initial, mass = model.dm_inverse.clone(), model.vertex_mass.clone()
    pointer = model.dm_inverse.data_ptr()
    controls = ClothControls(cfg, cloths)
    controls.bind(solver, inverse)
    assert torch.equal(initial, model.dm_inverse)
    for f, alpha, ratio in [(1,.5,.95), (2,1,.8), (6,1,.8), (1,1,.9)]:
        controls.before_step(state, f, alpha)
        form = torch.linalg.inv(model.dm_inverse) @ initial
        singular = torch.linalg.svdvals(form)
        torch.testing.assert_close(singular, singular.new_tensor([1., ratio]).expand_as(singular))
        assert torch.equal(mass, model.vertex_mass)
        assert pointer == model.dm_inverse.data_ptr()
    cloths[0].material_u[:] = 0
    with pytest.raises(ValueError, match="material coordinate"):
        ClothControls(cfg, cloths).bind(solver, inverse)


def test_preflight_only_coalesces_exactly_coincident_active_seam(tmp_path):
    from nedo_hybrid.hybrid_solver import count_domain_intersections

    config, cloths, solver, inverse, state = _setup(tmp_path)
    controls = ClothControls(config, cloths)
    faces = solver.model.faces.clone()
    assert torch.equal(controls.initial_contact_faces(state.positions, faces, inverse), faces)
    mapping = cloths[0].sanitize.sim_to_orig
    a, b = inverse[torch.as_tensor(mapping[[[0,1],[16,17]]], dtype=torch.long)]
    state.positions[b] = state.positions[a]
    checked = controls.initial_contact_faces(state.positions, faces, inverse)
    assert not torch.equal(checked, faces)
    assert count_domain_intersections(state.positions, checked, np.empty((0, 3))) == (0, 0)
    assert torch.equal(solver.model.faces, faces)
    config["cloths"][0]["seam_open_frame"] = 0
    opened = ClothControls(config, cloths)
    assert torch.equal(opened.initial_contact_faces(state.positions, faces, inverse), faces)


def test_detach_stages_reenable_contact_and_do_not_move_vertices(tmp_path):
    cfg, cloths, solver, inverse, state = _setup(tmp_path, 2, measure_cloth_gap=True)
    initial = solver.energy
    x, v = state.positions.clone(), state.velocity.clone()
    controls = ClothControls(cfg, cloths)
    controls.bind(solver, inverse)
    assert len(solver.energy.indices) == 4
    model = solver.model
    a, b = inverse[torch.as_tensor(cloths[0].sanitize.sim_to_orig[[0, 16]], dtype=torch.long)]
    face = (model.faces == b).any(dim=1).nonzero().flatten()[0]
    key = a * len(model.faces) + face
    assert key in solver.detector.model.vertex_triangle_filter
    assert key not in model.vertex_triangle_filter
    solver.iteration_graph = object()
    controls.before_step(state, 3, .25)
    assert len(solver.energy.indices) == 2 and state.collision_snapshot is None
    assert key not in solver.detector.model.vertex_triangle_filter
    assert solver.iteration_graph is None
    controls.after_step(state)
    state.collision_snapshot = marker = object()
    controls.before_step(state, 3, 1.)
    assert state.collision_snapshot is marker
    controls.before_step(state, 4, .25)
    assert solver.energy is initial and solver.detector.model is model
    assert torch.equal(state.positions, x) and torch.equal(state.velocity, v)
    assert controls.metrics()["min_intercloth_y_gap_m"] == pytest.approx(.08)
    assert controls.metrics()["min_intercloth_gap_bound_m"] == pytest.approx(.08)
    # Resume after both seams opened. No event counter or pose reset is needed.
    cfg2, cloths2, solver2, inverse2, state2 = _setup(tmp_path, 2, measure_cloth_gap=True)
    resumed = ClothControls(cfg2, cloths2)
    assert resumed.metadata == controls.metadata
    resumed.bind(solver2, inverse2)
    resumed.restore(controls.checkpoint(), resume_frame=2, substeps=1)
    assert controls.metrics() == resumed.metrics()
    with pytest.raises(ValueError, match="gap checkpoint"):
        resumed.restore(controls.checkpoint(), resume_frame=4, substeps=2)
    resumed.before_step(state2, 6, .5)
    assert solver2.detector.model is solver2.model
    assert torch.equal(solver2.model.dm_inverse, model.dm_inverse)
    cfg2["cloths"][0]["seam_open_frame"] = 5
    assert ClothControls(cfg2, cloths2).metadata != controls.metadata


def test_no_controls_leave_old_solver_and_checkpoint_untouched(tmp_path):
    cfg, cloths, solver, inverse, state = _setup(tmp_path)
    cfg["cloths"] = [{}]
    control = ClothControls(cfg, cloths)
    original = solver.__dict__.copy()
    dm = solver.model.dm_inverse.clone()
    control.bind(solver, inverse)
    control.before_step(state, 2, .5)
    assert not control.active and not control.metadata and not control.metrics()
    assert solver.__dict__ == original and torch.equal(dm, solver.model.dm_inverse)


def test_ground_is_y_up_and_clips_before_dat_even_at_high_speed(tmp_path):
    cfg, cloths, solver, inverse, state = _setup(tmp_path, ground_enabled=True, ground_z=.1)
    controls = ClothControls(cfg, cloths)
    controls.bind(solver, inverse)
    trial = state.positions.clone()
    trial[:, 1] -= 10
    projected = solver.dat.project(None, trial, state.positions)
    assert projected[:, 1].min().item() == pytest.approx(.1 + solver.model.config.cloth_contact_radius)
    assert torch.equal(projected[:, [0,2]], trial[:, [0,2]])
    assert not solver.config.cuda_graph
    # Pins and the contiguous tet domain are not clamped.
    mask = torch.tensor([True, False])
    z = ground_project(trial, mask, .1)
    assert torch.equal(z[1:], trial[1:]) and z[0, 1] == pytest.approx(.1)


def test_ground_sliding_friction_gradient_cap_and_no_air_drag():
    dt, gravity, mu = .01, 9.81, .5
    x = torch.tensor([[0.,0.,0.], [0.,.1,0.], [0.,0.,0.]], dtype=torch.double)
    mass = torch.tensor([.2,.3,.4], dtype=torch.double)
    free = torch.tensor([True, True, False])
    moving = (x + torch.tensor([.002, 0., .003])).requires_grad_()
    value, gradient = ground_friction(moving, x, x, mass, free, 0., mu, dt, gravity, .01)
    torch.testing.assert_close(torch.autograd.grad(value, moving)[0], gradient)
    assert gradient[0].norm().item() == pytest.approx(mu * gravity * mass[0].item())
    assert not gradient[1:].any()
    _, resting = ground_friction(x, x, x, mass, free, 0., mu, dt, gravity, .01)
    assert torch.isfinite(resting).all() and not resting.any()


def test_ground_energy_preserves_midair_internal_forces_and_clamps_floor_contact():
    from nedo_hybrid.cloth_controls import _GroundEnergy

    # Vertices 0,1 are 1.0 m in mid-air with equal-and-opposite stiff elastic forces (+200, -200).
    # Vertex 2 rests on the floor (y=level) with downward load (+5.0) -> must clamp to 0.0.
    # Vertex 3 rests on the floor (y=level) with upward pull (-3.0) -> must stay -3.0.
    # Vertex 4 is pinned on the floor with downward load (+5.0) -> must stay +5.0.
    level = 0.0085
    raw_grad = torch.tensor([
        [0.0,  200.0, 0.0],
        [0.0, -200.0, 0.0],
        [0.0,    5.0, 0.0],
        [0.0,   -3.0, 0.0],
        [0.0,    5.0, 0.0],
    ], dtype=torch.float32)
    base = SimpleNamespace(gradient=lambda *a, **k: raw_grad.clone())
    model = SimpleNamespace(
        vertex_mass=torch.full((5,), 1e-5, dtype=torch.float32),
        config=SimpleNamespace(dt=1.0 / 180.0, gravity=9.81, friction_eps=0.01),
    )
    free = torch.tensor([True, True, True, True, False])
    energy = _GroundEnergy(base, model, free, level, mu=0.6)
    pos = torch.tensor([
        [0.0, 1.00, 0.0],
        [0.0, 1.01, 0.0],
        [0.0, level, 0.0],
        [0.0, level, 0.0],
        [0.0, level, 0.0],
    ], dtype=torch.float32)
    g = energy.gradient(pos, pos, pos)
    # Mid-air stiff pair obeys Newton's 3rd law exactly (no upward rocket thrust!).
    assert g[0, 1].item() == pytest.approx(200.0)
    assert g[1, 1].item() == pytest.approx(-200.0)
    assert (g[0, 1] + g[1, 1]).item() == pytest.approx(0.0)
    # Floor-contact KKT complementarity:
    assert g[2, 1].item() == pytest.approx(0.0)
    assert g[3, 1].item() == pytest.approx(-3.0)
    assert g[4, 1].item() == pytest.approx(5.0)


def test_ground_with_timed_seam_forwards_base_attributes_through_stitch_wrapper(tmp_path):
    from nedo_hybrid.cloth_controls import _GroundComplementarity, _GroundEnergy

    cfg, cloths, solver, inverse, state = _setup(tmp_path, ground_enabled=True, ground_z=.1)
    solver.energy = SimpleNamespace(custom_flag=7)
    controls = ClothControls(cfg, cloths)
    controls.bind(solver, inverse)
    # Seams are closed at bind: KKT complementarity sits outermost over StitchEnergy -> _GroundEnergy.
    assert isinstance(solver.energy, _GroundComplementarity)
    stitch = solver.energy.base
    assert isinstance(stitch.base, _GroundEnergy) and not stitch.base.apply_kkt
    assert torch.equal(solver.energy.indices, stitch.indices)
    assert stitch.base.custom_flag == 7
    physical = solver.energy
    while hasattr(physical, "base"):
        physical = physical.base
    assert physical.custom_flag == 7
    for bad in ("not_an_attribute", "value_and_gradient", "hessian_diag"):
        with pytest.raises(AttributeError):
            getattr(stitch.base, bad)
        with pytest.raises(AttributeError):
            getattr(solver.energy, bad)
    # Opening the seam restores the bare ground wrapper with internal KKT re-enabled.
    controls.before_step(state, 4, 1.)
    assert isinstance(solver.energy, _GroundEnergy) and solver.energy.apply_kkt and solver.energy.custom_flag == 7


def test_ground_complementarity_projects_assembled_base_plus_stitch_gradient():
    from nedo_hybrid.cloth_controls import _GroundComplementarity, _GroundEnergy

    # On floor (y=level): base=+10 N, stitch=-2 N -> net +8 N downward -> KKT must project to 0 N (not -2 N!).
    # On floor (y=level): base=+10 N, stitch=-15 N -> net -5 N upward -> KKT must preserve -5 N liftoff.
    level = 0.0085
    base_grad = torch.tensor([[0.0, 10.0, 0.0], [0.0, 10.0, 0.0]], dtype=torch.float32)
    stitch_grad = torch.tensor([[0.0, -2.0, 0.0], [0.0, -15.0, 0.0]], dtype=torch.float32)
    base = SimpleNamespace(gradient=lambda *a, **k: base_grad.clone())
    model = SimpleNamespace(
        vertex_mass=torch.full((2,), 1e-4, dtype=torch.float32),
        config=SimpleNamespace(dt=1.0 / 180.0, gravity=9.81, friction_eps=0.01),
    )
    free = torch.tensor([True, True])
    inner = _GroundEnergy(base, model, free, level, mu=0.6, apply_kkt=False)
    stitched = SimpleNamespace(base=inner, gradient=lambda *a, **k: inner.gradient(*a, **k) + stitch_grad)
    outer = _GroundComplementarity(stitched, free, level)
    pos = torch.tensor([[0.0, level, 0.0], [0.0, level, 0.0]], dtype=torch.float32)
    g = outer.gradient(pos, pos, pos)
    assert g[0, 1].item() == pytest.approx(0.0)
    assert g[1, 1].item() == pytest.approx(-5.0)


def test_ground_dat_rejects_unwrapped_project_variants(tmp_path):
    from nedo_hybrid.cloth_controls import _GroundDAT

    calls = []
    dat = SimpleNamespace(project=lambda *a, **k: calls.append(a) or a[1],
                          project_batch=lambda *a, **k: calls.append("batch"), gamma=.85)
    wrapped = _GroundDAT(dat, torch.tensor([True]), .1)
    with pytest.raises(AttributeError, match="project_batch"):
        wrapped.project_batch
    assert not hasattr(wrapped, "project_other")
    assert wrapped.gamma == .85
    proposed = torch.tensor([[0., -1., 0.]])
    wrapped.project(None, proposed, proposed)
    assert calls[0][1][0, 1].item() == pytest.approx(.1)


def test_initial_ground_check_rejects_free_vertices_below_floor(tmp_path):
    cfg, cloths, solver, inverse, _ = _setup(tmp_path, ground_enabled=True, ground_z=1.)
    nc = len(solver.model.rest)
    low = float(solver.model.rest[:nc, 1].min())
    with pytest.raises(ValueError, match="below the ground"):
        ClothControls(cfg, cloths).bind(solver, inverse, check_initial_ground=True)
    # Actual posed/transferred positions take precedence over model.rest.
    cfg, cloths, solver, inverse, _ = _setup(tmp_path, ground_enabled=True, ground_z=0.1)
    posed_low = solver.model.rest.clone()
    posed_low[:, 1] = 0.05
    with pytest.raises(ValueError, match="below the ground"):
        ClothControls(cfg, cloths).bind(solver, inverse, positions=posed_low)
    posed_high = solver.model.rest.clone()
    posed_high[:, 1] = 2.0
    cfg, cloths, solver, inverse, _ = _setup(tmp_path, ground_enabled=True, ground_z=1.)
    ClothControls(cfg, cloths).bind(solver, inverse, positions=posed_high)
    # Without positions/check_initial_ground, bind does not run the check.
    cfg, cloths, solver, inverse, _ = _setup(tmp_path, ground_enabled=True, ground_z=1.)
    ClothControls(cfg, cloths).bind(solver, inverse)
    # Strict float32 ULP epsilon (1e-6): 5e-7 below level passes, 5e-5 below level fails.
    radius = solver.model.config.cloth_contact_radius
    cfg, cloths, solver, inverse, _ = _setup(tmp_path, ground_enabled=True, ground_z=low + 5e-7 - radius)
    ClothControls(cfg, cloths).bind(solver, inverse, check_initial_ground=True)
    cfg, cloths, solver, inverse, _ = _setup(tmp_path, ground_enabled=True, ground_z=low + 5e-5 - radius)
    with pytest.raises(ValueError, match="below the ground"):
        ClothControls(cfg, cloths).bind(solver, inverse, check_initial_ground=True)
    # Pinned vertices are exempt.
    cfg, cloths, solver, inverse, _ = _setup(tmp_path, ground_enabled=True, ground_z=1.)
    solver.model.pinned[:] = True
    ClothControls(cfg, cloths).bind(solver, inverse, check_initial_ground=True)


def test_triangle_gap_bound_is_infinite_for_empty_face_sets():
    from nedo_hybrid.cloth_controls import _triangle_gap_lower_bound

    x = torch.rand(6, 3)
    empty = torch.empty((0, 3), dtype=torch.long)
    full = torch.tensor([[0, 1, 2]])
    for faces in ((empty, full), (full, empty), (empty, empty)):
        for previous in (None, x):
            assert float(_triangle_gap_lower_bound(x, faces, previous)) == float("inf")


@pytest.fixture(scope="module")
def cloth_runtime():
    """Optional, same local weights and NeDO checkout as test_cpu_reference.py."""
    import os
    from nedo_hybrid.cpu_reference import CpuRuntime

    root, weights = os.getenv("NEDO_CPU_ROOT"), os.getenv("NEDO_CPU_WEIGHTS")
    if not root or not weights:
        pytest.skip("Provide NEDO_CPU_ROOT and NEDO_CPU_WEIGHTS for CPU cloth tests")
    return CpuRuntime(root, weights)


def test_real_cpu_opening_against_held_seam(cloth_runtime, tmp_path):
    from dataclasses import replace
    from nedo_hybrid.cpu_reference import CpuReferenceSolver

    def gaps(opening):
        cfg, cloths, stub, inverse, _ = _setup(tmp_path)
        cfg["cloths"][0].update(seam_open_frame=opening, shrink_end_frame=4, shrink_ratio=.92)
        model = stub.model
        model.config = replace(model.config, gravity=0.)
        solver = CpuReferenceSolver(cloth_runtime, model)
        state = solver.make_initial_state()
        drive = ClothControls(cfg, cloths)
        drive.bind(solver, inverse)
        empty = torch.empty((0, 3))
        control = cloth_runtime.state.Control(empty, empty, empty)
        mapping = cloths[0].sanitize.sim_to_orig
        a, b = inverse[torch.as_tensor(mapping[[[0, 1], [16, 17]]], dtype=torch.long)]
        result = []
        for f in range(1, 14):
            drive.before_step(state, f, 1.)
            terms = solver.step(state, control, compute_energy=True)
            assert ("stitch" in terms) == (opening is None or f < opening)
            result.append((state.positions[a] - state.positions[b]).norm(dim=1).mean().item())
        return np.asarray(result)

    opened, held = gaps(5), gaps(None)
    np.testing.assert_allclose(opened[:4], held[:4], atol=1e-6)
    print(f"Final CPU seam gap: open={opened[-1]*1000:.5f} mm, held={held[-1]*1000:.5f} mm")
    assert max(held) < .0002 and opened[-1] > .003


def test_real_cpu_ground_sliding_and_two_layer_impact(cloth_runtime):
    from nedo_hybrid.cpu_reference import CpuReferenceSolver
    from nedo_hybrid.hybrid_model import HybridModelBundle, PhysicsConfig

    def run(mu, speed, fall, layers):
        corners = ((-.012, -.012), (.012, -.012), (.012, .012), (-.012, .012))
        x = np.array([(sx, .003 + layer * .003, sz) for layer in range(layers)
                      for sx, sz in corners], dtype=np.float32)
        faces = np.array([[a + offset, b + offset, c + offset] for offset in range(0, len(x), 4)
                          for a, b, c in ((0, 1, 2), (2, 3, 0))])
        mesh = sanitize_garment(x, faces, {})
        garment = SimpleNamespace(vert_slice=slice(0, len(x)), index=0, sanitize=mesh)
        bundle = HybridModelBundle(torch.tensor(mesh.vertices), torch.tensor(mesh.faces),
                                   torch.empty((0, 3)), torch.empty((0, 4)))
        model = HybridModelBuilder(bundle).build(config=PhysicsConfig(dt=1/300))
        solver = CpuReferenceSolver(cloth_runtime, model)
        state = solver.make_initial_state()
        state.velocity[:, 0] = speed
        state.velocity[:, 1] = -fall
        opts = {"ground_enabled": True, "ground_friction": mu}
        controls = ClothControls({"cloths": [{}], "solver": opts}, [garment])
        controls.bind(solver, torch.arange(len(x)))
        empty = torch.empty((0, 3))
        control = cloth_runtime.state.Control(empty, empty, empty)
        min_gap = float("inf")
        for f in range(1, 36):
            controls.before_step(state, f, 1.)
            solver.step(state, control)
            y = state.positions[:, 1]
            assert y.min().item() >= model.config.cloth_contact_radius - 1e-7
            if layers == 2:
                min_gap = min(min_gap, (y[4:].min() - y[:4].max()).item())
        assert y.min().item() < model.config.cloth_contact_radius + 1e-5
        return state.velocity[:, 0].mean().item(), min_gap

    slide, _ = run(.6, .1, 0., 1)
    smooth, _ = run(0., .1, 0., 1)
    _, gap = run(.6, 0., 2., 2)
    print(f"Ground at 35 substeps: friction={slide:.6f} m/s, smooth={smooth:.6f} m/s, min gap={gap*1e3:.4f} mm")
    assert abs(slide) < .01
    assert abs(smooth - .1) < .01
    assert gap > .001


def _load_blender_module_headless(name: str):
    """Import ``blender_nedo.<name>`` headlessly by temporarily stubbing bpy/bmesh/mathutils."""
    import importlib
    import sys
    import types
    from pathlib import Path
    from unittest import mock

    pkg_dir = Path(__file__).resolve().parent.parent / "blender_nedo"
    stub_names = ["bpy", "bmesh", "mathutils", "mathutils.bvhtree"]
    touched = stub_names + ["blender_nedo"]
    saved = {n: sys.modules.get(n) for n in touched}
    saved.update({n: m for n, m in sys.modules.items() if n.startswith("blender_nedo.")})
    try:
        for n in stub_names:
            sys.modules[n] = mock.MagicMock(name=n)
        pkg = types.ModuleType("blender_nedo")
        pkg.__path__ = [str(pkg_dir)]
        sys.modules["blender_nedo"] = pkg
        return importlib.import_module(f"blender_nedo.{name}")
    finally:
        for n in list(sys.modules):
            if n.startswith("blender_nedo."):
                del sys.modules[n]
        for n, m in saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m


def _mock_seam_cloth_obj():
    """Minimal Blender-like cloth mesh stub with two disjoint 2-vertex seam groups."""
    groups = {"A": SimpleNamespace(index=0), "B": SimpleNamespace(index=1)}
    verts = []
    for idx in range(18):
        v_groups = []
        if idx in (0, 1):
            v_groups.append(SimpleNamespace(group=0, weight=1.0))
        if idx in (16, 17):
            v_groups.append(SimpleNamespace(group=1, weight=1.0))
        verts.append(SimpleNamespace(groups=v_groups))
    return SimpleNamespace(name="RingCloth", vertex_groups=groups, data=SimpleNamespace(vertices=verts))


def test_export_cloth_controls_frame_zero_seam_semantics():
    bl_cc = _load_blender_module_headless("cloth_controls")
    rest, _ = _ring()
    obj = _mock_seam_cloth_obj()
    arrays = {"cloth_0_rest": rest}

    # frame_start=0 and seam_open_frame=0 with valid vertex groups exports seam_open_frame=0.
    item_open_zero = SimpleNamespace(seam_group_a="A", seam_group_b="B", seam_open_frame=0)
    exported = bl_cc.export_cloth_controls(item_open_zero, obj, 0, arrays, frame_start=0, num_frames=8)
    assert exported["seam_pairs"] == [[0, 16], [1, 17]]
    assert exported["seam_open_frame"] == 0

    # frame_start > 0 with seam_open_frame=0 clamps relative open frame to 0.
    exported_clamped = bl_cc.export_cloth_controls(item_open_zero, obj, 0, arrays, frame_start=5, num_frames=8)
    assert exported_clamped["seam_open_frame"] == 0

    # seam_open_frame=0 without seam vertex groups must fail instead of silently skipping.
    item_missing_groups = SimpleNamespace(seam_group_a="", seam_group_b="", seam_open_frame=0)
    with pytest.raises(ValueError, match="vertex group"):
        bl_cc.export_cloth_controls(item_missing_groups, obj, 0, arrays, frame_start=0, num_frames=8)

    # seam_open_frame=-1 with valid groups keeps seam closed (None).
    item_held = SimpleNamespace(seam_group_a="A", seam_group_b="B", seam_open_frame=-1)
    exported_held = bl_cc.export_cloth_controls(item_held, obj, 0, arrays, frame_start=0, num_frames=8)
    assert exported_held["seam_pairs"] == [[0, 16], [1, 17]]
    assert exported_held["seam_open_frame"] is None

    # seam_open_frame=-1 with no groups exports nothing.
    item_none = SimpleNamespace(seam_group_a="", seam_group_b="", seam_open_frame=-1)
    assert bl_cc.export_cloth_controls(item_none, obj, 0, arrays, frame_start=0, num_frames=8) == {}


def test_pairs_rejects_seam_open_frame_zero_without_seam_pairs():
    from nedo_hybrid.cloth_controls import _pairs as hybrid_pairs

    bl_sanitize = _load_blender_module_headless("_amd_budget_sanitize")
    for pairs_fn in (hybrid_pairs, bl_sanitize._pairs):
        for item in (
            {"seam_open_frame": 0},
            {"seam_open_frame": 0, "seam_pairs": []},
            {"seam_open_frame": 0, "seam_pairs": None},
            {"seam_open_frame": 3},
        ):
            with pytest.raises(ValueError, match="seam_open_frame requires pre-split seam_pairs"):
                pairs_fn(item, 18)

        for item in (
            {},
            {"seam_open_frame": -1},
            {"seam_open_frame": None},
        ):
            out = pairs_fn(item, 18)
            assert out.shape == (0, 2)

        for bad in (False, True, 0.5, "0", -2):
            for seam in ([], [[0, 1]]):
                with pytest.raises(ValueError, match="seam_open_frame"):
                    pairs_fn({"seam_open_frame": bad, "seam_pairs": seam}, 18)


def test_export_solver_controls_and_v060_preflight_reject_nonpositive_stitch_stiffness():
    bl_cc = _load_blender_module_headless("cloth_controls")
    bl_exporter = _load_blender_module_headless("exporter")

    # No seam configured -> stitch_stiffness is omitted and preflight accepts 0.0.
    no_seam = SimpleNamespace(
        cloth_items=[SimpleNamespace(seam_group_a="", seam_group_b="", seam_open_frame=-1)],
        soft_items=[],
        cross_stitch_items=[],
        stitch_stiffness=0.0,
    )
    assert bl_cc.export_solver_controls(no_seam) == {}
    errors, warnings = [], []
    bl_exporter._check_v060_settings(no_seam, errors, warnings)
    assert not errors

    # Any seam indicator (group A, group B, or seam_open_frame >= 0 including 0) requires stitch_stiffness > 0.
    seam_cases = [
        SimpleNamespace(seam_group_a="A", seam_group_b="", seam_open_frame=-1),
        SimpleNamespace(seam_group_a="", seam_group_b="B", seam_open_frame=-1),
        SimpleNamespace(seam_group_a="", seam_group_b="", seam_open_frame=0),
        SimpleNamespace(seam_group_a="A", seam_group_b="B", seam_open_frame=0),
    ]
    for cloth_item in seam_cases:
        for bad_k in (0.0, 0.5, -10.0, float("nan"), float("inf")):
            settings = SimpleNamespace(
                cloth_items=[cloth_item],
                soft_items=[],
                cross_stitch_items=[],
                stitch_stiffness=bad_k,
            )
            with pytest.raises(ValueError, match="Stitch stiffness"):
                bl_cc.export_solver_controls(settings)
            errors, warnings = [], []
            bl_exporter._check_v060_settings(settings, errors, warnings)
            assert any("stitch_stiffness" in err for err in errors), (cloth_item, bad_k, errors)

        good_settings = SimpleNamespace(
            cloth_items=[cloth_item],
            soft_items=[],
            cross_stitch_items=[],
            stitch_stiffness=1500.0,
        )
        assert bl_cc.export_solver_controls(good_settings) == {"stitch_stiffness": 1500.0}
        errors, warnings = [], []
        bl_exporter._check_v060_settings(good_settings, errors, warnings)
        assert not errors


def test_amd_broadphase_preflight_treats_seam_open_frame_zero_as_active():
    import importlib
    import sys
    import types
    from pathlib import Path
    from unittest import mock

    pkg_dir = Path(__file__).resolve().parent.parent / "blender_nedo"
    stub_names = ["bpy", "bmesh", "mathutils", "mathutils.bvhtree"]
    touched = stub_names + ["blender_nedo"]
    saved = {n: sys.modules.get(n) for n in touched}
    saved.update({n: m for n, m in sys.modules.items() if n.startswith("blender_nedo.")})
    try:
        for n in stub_names:
            sys.modules[n] = mock.MagicMock(name=n)
        pkg = types.ModuleType("blender_nedo")
        pkg.__path__ = [str(pkg_dir)]
        sys.modules["blender_nedo"] = pkg
        preflight = importlib.import_module("blender_nedo.amd_broadphase_preflight")
        exporter = importlib.import_module("blender_nedo.exporter")
        proxy_collider = importlib.import_module("blender_nedo.proxy_collider")

        rest, faces = _ring()
        obj = _mock_seam_cloth_obj()
        scene = SimpleNamespace(frame_current=0, frame_subframe=0.0, frame_set=lambda *a, **k: None)
        context = SimpleNamespace(
            scene=scene,
            view_layer=SimpleNamespace(update=lambda: None),
            evaluated_depsgraph_get=lambda: object(),
        )
        with (
            mock.patch.object(exporter, "_eval_object_world_nedo", return_value=(rest, None, faces)),
            mock.patch.object(proxy_collider, "disable_export_modifiers", return_value=[]),
            mock.patch.object(proxy_collider, "restore_modifiers", return_value=None),
        ):
            # seam_open_frame=0 without vertex groups must raise ValueError instead of skipping.
            settings_missing = SimpleNamespace(
                cloth_items=[SimpleNamespace(obj=obj, seam_group_a="", seam_group_b="", seam_open_frame=0)],
                soft_items=[],
                proxy_collider=None,
                body_object=None,
                frame_start=0,
            )
            with pytest.raises(ValueError, match="vertex group"):
                preflight._scene_snapshot(context, settings_missing)

            # seam_open_frame=0 with valid vertex groups extracts seam sides.
            settings_valid = SimpleNamespace(
                cloth_items=[SimpleNamespace(obj=obj, seam_group_a="A", seam_group_b="B", seam_open_frame=0)],
                soft_items=[],
                proxy_collider=None,
                body_object=None,
                frame_start=0,
            )
            parts, _ = preflight._scene_snapshot(context, settings_valid)
            assert len(parts) == 1
            _, _, _, spec = parts[0]
            assert len(spec) == 2
            assert spec[0].tolist() == [0, 1] and spec[1].tolist() == [16, 17]
    finally:
        for n in list(sys.modules):
            if n.startswith("blender_nedo."):
                del sys.modules[n]
        for n, m in saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m


def test_properties_stitch_stiffness_min_bound_contract():
    import ast
    from pathlib import Path

    props_path = Path(__file__).resolve().parent.parent / "blender_nedo" / "properties.py"
    tree = ast.parse(props_path.read_text(encoding="utf-8"))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in ("NedoSceneSettings", "NedoCrossStitchItem"):
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    if (node.name, stmt.target.id) in (
                        ("NedoSceneSettings", "stitch_stiffness"),
                        ("NedoCrossStitchItem", "stiffness"),
                    ):
                        assert isinstance(stmt.annotation, ast.Call)
                        kw = {k.arg: ast.literal_eval(k.value) for k in stmt.annotation.keywords if k.arg}
                        found[(node.name, stmt.target.id)] = kw
    assert found[("NedoSceneSettings", "stitch_stiffness")]["min"] == 1.0
    assert found[("NedoCrossStitchItem", "stiffness")]["min"] == 1.0


@pytest.mark.parametrize(
    ("set_flag", "enable_initial"),
    [
        (True, True),
        (True, False),
        (False, True),
    ],
)
def test_sync_seams_preserves_cpu_detector_component_filter(tmp_path, set_flag, enable_initial):
    from nedo_hybrid.broadphase_budget import component_labels
    from nedo_hybrid.cpu_reference import CpuDetector

    cfg, cloths, solver, inverse, state = _setup(tmp_path, count=2)
    solver.detector = CpuDetector(solver.model, solver.config)
    if set_flag:
        solver.broadphase_component_filter = True
    if enable_initial:
        solver.detector.enable_component_filter()
    expected_labels = component_labels(
        len(solver.model.rest), solver.model.faces.numpy(), solver.model.edges.numpy()
    )

    def assert_filtered_matches_unfiltered(detector):
        assert isinstance(detector, CpuDetector)
        assert detector.component_labels is not None
        assert np.array_equal(detector.component_labels, expected_labels)
        unfiltered = CpuDetector(detector.model, detector.config)
        assert unfiltered.component_labels is None
        for radius in (0.05, 0.15):
            got = detector.detect(state.positions, radius)
            ref = unfiltered.detect(state.positions, radius)
            assert torch.equal(got.vertex_ids, ref.vertex_ids)
            assert torch.equal(got.face_ids, ref.face_ids)
            assert torch.equal(got.edge_a, ref.edge_a)
            assert torch.equal(got.edge_b, ref.edge_b)

    controls = ClothControls(cfg, cloths)
    initial_detector = solver.detector
    controls.bind(solver, inverse)
    assert solver.detector is not initial_detector
    assert_filtered_matches_unfiltered(solver.detector)

    # Partial seam opening (ring 0 opens at frame 3, ring 1 stays closed).
    bound_detector = solver.detector
    controls.before_step(state, 3, 0.25)
    assert solver.detector is not bound_detector
    assert_filtered_matches_unfiltered(solver.detector)

    # Full seam opening (ring 1 opens at frame 4).
    partial_detector = solver.detector
    controls.before_step(state, 4, 0.25)
    assert solver.detector is not partial_detector
    assert solver.detector.model is solver.model
    assert_filtered_matches_unfiltered(solver.detector)


def test_sync_seams_keeps_cpu_detector_component_filter_disabled_when_off(tmp_path):
    from nedo_hybrid.cpu_reference import CpuDetector

    cfg, cloths, solver, inverse, state = _setup(tmp_path, count=2)
    solver.broadphase_component_filter = False
    solver.detector = CpuDetector(solver.model, solver.config)
    assert solver.detector.component_labels is None

    controls = ClothControls(cfg, cloths)
    controls.bind(solver, inverse)
    assert solver.detector.component_labels is None
    controls.before_step(state, 3, 0.25)
    assert solver.detector.component_labels is None
    controls.before_step(state, 4, 0.25)
    assert solver.detector.component_labels is None

