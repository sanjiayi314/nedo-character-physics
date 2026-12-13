"""CPU reference checks.

The detector tests run with torch alone. The integration tests need
NEDO_CPU_ROOT pointing to a trusted NeDO checkout (50b39c7), NEDO_CPU_WEIGHTS
pointing to checkpoints/2026-12-05.pt, warp-lang 1.18, trimesh and PyYAML.
Use OMP_NUM_THREADS=1 for the small graphs in these tests. For the exported
fixture, set NEDO_CPU_RING_JOB to the coupled job.npz. On a CUDA host with the
same revision installed, NEDO_CPU_COMPARE_CUDA=1 also runs the ring on the
production solver and prints matched metrics and deltas.
"""

import os
import time

import pytest

torch = pytest.importorskip("torch")

from nedo_hybrid.cpu_reference import CpuDetector, CpuReferenceSolver, CpuRuntime
from nedo_hybrid.hybrid_model import (
    HybridModelBuilder, HybridModelBundle, Material, PhysicsConfig, TetMaterial,
)
from nedo_hybrid.hybrid_solver import (
    count_domain_intersections, default_hybrid_solver_config, load_checkpoint, save_checkpoint,
)


def _model(*, cloth=True, cages=1, gravity=0.0, gap=0.0005):
    triangle = [[-.03, .02, -.02], [0., .02, .04], [.03, .02, -.02]]
    cage = [[-.012, 0., -.012], [0., 0., .012], [.012, 0., -.012], [0., .02 - gap, 0.]]
    points = [[x + i * .2, y, z] for i in range(cages) for x, y, z in cage]
    cells = [[4 * i + j for j in range(4)] for i in range(cages)]
    pins = ([False] * 3 if cloth else []) + [True, True, True, False] * cages
    bundle = HybridModelBundle(
        torch.tensor(triangle if cloth else []), torch.tensor([[0, 1, 2]] if cloth else []),
        torch.tensor(points), torch.tensor(cells), pin_mask=torch.tensor(pins),
        tet_cage_ids=torch.arange(cages).repeat_interleave(4),
    )
    return HybridModelBuilder(bundle).build(
        config=PhysicsConfig(gravity=gravity), tet_material=TetMaterial(young_modulus=15000.),
    )


def test_detector_keeps_near_pairs_and_excludes_incident_and_distant_primitives():
    model = _model(cages=2)
    detector = CpuDetector(model, default_hybrid_solver_config(cuda_graph=False))
    pairs = detector.detect(model.rest, .02)
    assert pairs.vertex_ids.dtype == pairs.face_ids.dtype == torch.int32
    assert pairs.edge_a.dtype == pairs.edge_b.dtype == torch.int32
    assert (6, 0) in set(zip(pairs.vertex_ids.tolist(), pairs.face_ids.tolist()))
    assert len(pairs.edge_a) > 0
    assert (pairs.edge_a < pairs.edge_b).all()
    assert (pairs.edge_a < 3).all() and (pairs.edge_b >= 3).all()
    assert (model.edges[pairs.edge_b] < 7).all()
    assert (pairs.vertex_ids < 7).all() and (model.faces[pairs.face_ids] < 7).all()
    assert not (model.faces[pairs.face_ids] == pairs.vertex_ids[:, None]).any()
    assert len(set(zip(pairs.edge_a.tolist(), pairs.edge_b.tolist()))) == len(pairs.edge_a)
    with pytest.raises(ValueError, match="CUDA Graph"):
        detector.detect(model.rest, .02, capture=True)
    with pytest.raises(ValueError, match="positions"):
        detector.detect(model.rest * float("nan"), .02)


def test_blocked_aabb_matches_dense_reference_across_blocks():
    from nedo_hybrid.cpu_reference import _pairs

    generator = torch.Generator().manual_seed(192)
    lo = torch.rand((1049, 3), generator=generator)
    hi = lo + .08 * torch.rand(lo.shape, generator=generator)
    ids = torch.arange(len(lo))
    keys = torch.arange(0, len(lo) ** 2, 13)
    radius = .02
    dense = ((lo[:, None] - radius <= hi) & (hi[:, None] + radius >= lo)).all(-1)
    dense.view(-1)[keys] = False
    for triangle in (True, False):
        selected = ids if triangle else ids[::2]
        mask = dense.triu(diagonal=1) if triangle else dense[selected]
        ia, ib = mask.nonzero(as_tuple=True)
        i, j = _pairs(lo, hi, lo, hi, selected, keys, radius, triangular=triangle)
        assert torch.equal(i.long(), selected[ia])
        assert torch.equal(j.long(), ib)


def test_detector_only_uses_tet_boundary_and_keeps_full_global_indices():
    verts = torch.tensor([[0., 0., 0.], [.04, 0., 0.], [0., .04, 0.], [0., 0., .04], [.01, .01, .01]])
    cells = torch.tensor([[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]])
    cloth = torch.tensor([[-.01, -.01, -.001], [.06, -.01, -.001], [-.01, .06, -.001]])
    model = HybridModelBuilder(HybridModelBundle(cloth, torch.tensor([[0, 1, 2]]), verts, cells)).build()
    pairs = CpuDetector(model, default_hybrid_solver_config(cuda_graph=False)).detect(model.rest, .02)
    assert set(pairs.vertex_ids[pairs.face_ids == 0].tolist()) == {3, 4, 5}


@pytest.fixture(scope="module")
def runtime():
    checkout, weights = os.getenv("NEDO_CPU_ROOT"), os.getenv("NEDO_CPU_WEIGHTS")
    if not (checkout and weights):
        pytest.skip("Set NEDO_CPU_ROOT and NEDO_CPU_WEIGHTS for actual NeDO CPU inference")
    return CpuRuntime(checkout, weights)


def _control(solver, positions=None):
    empty = torch.empty((0, 3))
    x = solver.model.rest if positions is None else positions
    return solver.runtime.state.Control(empty, empty, x[solver.model.pinned])


def test_cloth_free_fall_and_dat_rejects_swept_crossing(runtime):
    model = _model(cages=0, gravity=9.81)
    solver = CpuReferenceSolver(runtime, model)
    assert not solver.config.cuda_graph and not solver.optimizer.is_fused
    state = solver.make_initial_state()
    solver.step(state, _control(solver))
    assert state.positions[:, 1].mean() < model.rest[:, 1].mean()
    assert state.frame == 1
    model = _model()
    solver = CpuReferenceSolver(runtime, model)
    target = model.rest.clone()
    target[6, 1] += .004
    clipped = solver.dat.project(solver.detect(model.rest), target, model.rest).positions
    assert model.rest[6, 1] < clipped[6, 1] < model.rest[0, 1]


def test_real_contact_moves_both_domains_and_restart_is_exact(runtime, tmp_path):
    model = _model()
    solver = CpuReferenceSolver(runtime, model)
    state = solver.make_initial_state()
    control = _control(solver)
    terms = solver.step(state, control, compute_energy=True)
    assert terms["cloth_contact"] > 0
    assert state.positions[:3, 1].mean() > model.rest[:3, 1].mean()
    assert state.positions[6, 1] < model.rest[6, 1]
    assert torch.equal(state.positions[model.pinned], model.rest[model.pinned])
    metadata = {"domains": solver.domain_order}
    path = save_checkpoint(tmp_path / "cpu.pt", state, frame_index=state.frame, metadata=metadata)
    restored = load_checkpoint(path, device="cpu", expected_metadata=metadata,
                               expected_num_verts=7, expected_log_scale_domains=2)["state"]
    other = CpuReferenceSolver(runtime, model)
    for _ in range(3):
        solver.step(state, control)
        other.step(restored, control)
    assert torch.equal(state.positions, restored.positions)
    assert torch.equal(state.velocity, restored.velocity)
    assert torch.equal(state.history.log_scale, restored.history.log_scale)


def test_compressed_cage_rebounds_and_is_insensitive_to_a_distant_cage(runtime):
    result = []
    for cages in (1, 2):
        model = _model(cloth=False, cages=cages)
        solver = CpuReferenceSolver(runtime, model)
        state = solver.make_initial_state()
        state.positions[3, 1] -= .002
        if cages == 2:
            state.positions[7, 1] -= .007
        solver.step(state, _control(solver))
        assert state.velocity[3, 1] > 0
        result.append(state.positions[:4].clone())
    torch.testing.assert_close(*result, rtol=1e-5, atol=1e-7)


def _ring_model(device="cpu"):
    # Square arm surrogate. Two layers of six tets meet at the free middle
    # section. Top and bottom rings of tet vertices remain fixed.
    def ring(r, y):
        return [[-r, y, -r], [-r, y, r], [r, y, r], [r, y, -r]]

    arm = torch.tensor([v for y in (-.012, 0., .012) for v in ring(.01, y)])
    tets = []
    for start in (0, 4):
        around = [1, 2, 3, 7, 4, 5]
        for a, b in zip(around, around[1:] + around[:1]):
            indices = [start, start + a, start + b, start + 6]
            verts = arm[indices]
            if torch.linalg.det(verts[1:] - verts[:1]) < 0:
                indices[1], indices[2] = indices[2], indices[1]
            tets.append(indices)
    cloth = torch.tensor(ring(.011, -.004) + ring(.011, .004))
    faces = []
    for i in range(4):
        j = (i + 1) % 4
        faces.extend([[i, j, i + 4], [i + 4, j, j + 4]])
    bundle = HybridModelBundle(
        cloth.to(device), torch.tensor(faces), arm, torch.tensor(tets),
        pin_mask=torch.tensor([False] * 8 + [True] * 4 + [False] * 4 + [True] * 4),
        tet_cage_ids=torch.zeros(12, dtype=torch.long),
    )
    return HybridModelBuilder(bundle).build(
        config=PhysicsConfig(gravity=0., damping_rate=5., dt=1/500),
        cloth_material=Material(edge_ke=0.), tet_material=TetMaterial(young_modulus=12000.),
    )


def _ring_result(solver, control):
    model = solver.model
    state = solver.make_initial_state()
    baseline = model.rest[12:16, ::2].abs().mean().item()
    indent = []
    volumes = []
    start = time.perf_counter()
    for _ in range(15):
        solver.step(state, control, compute_energy=False)
        x = state.positions
        indent.append(1000 * (baseline - x[12:16, ::2].abs().mean().item()))
        cells = x[model.tets].double()
        volumes.append(float((torch.linalg.det(cells[:, 1:] - cells[:, :1]) / (6 * model.tet_volume)).min()))
        assert count_domain_intersections(x, model.faces[:8], model.faces[8:]) == (0, 0)
    peak = max(indent)
    recovery = peak - min(indent[indent.index(peak):])
    elapsed = time.perf_counter() - start
    assert peak > .001 and recovery > .001
    assert min(volumes) > 0
    # The band receives the reaction force as the middle section compresses.
    assert state.positions[:8, ::2].abs().mean() > model.rest[:8, ::2].abs().mean()
    return dict(peak_mm=peak, rebound_mm=recovery, min_volume_ratio=min(volumes),
                intersections=0, elapsed_s=elapsed)


def test_closed_ring_indent_and_rebound(runtime):
    solver = CpuReferenceSolver(runtime, _ring_model())
    cpu = _ring_result(solver, _control(solver))
    print("ring CPU", cpu)
    if os.getenv("NEDO_CPU_COMPARE_CUDA") != "1":
        return
    if not torch.cuda.is_available():
        pytest.fail("NEDO_CPU_COMPARE_CUDA=1 requires CUDA and the upstream NeDO package")
    from nedo.nn.network import LearnedOptimizer
    from nedo.state import Control
    from nedo_hybrid.hybrid_solver import HybridSolver

    gpu_model = _ring_model("cuda")
    net = runtime.network
    network = LearnedOptimizer(width=net.width, depth=net.depth, initial_scale=net.initial_scale)
    network.load_state_dict(net.state_dict())
    empty = gpu_model.rest.new_empty((0, 3))
    cuda_solver = HybridSolver(
        gpu_model, network.cuda().eval(), empty.long(),
        config=default_hybrid_solver_config(cuda_graph=False, reuse_contacts=False),
        normalization_mode="per_cage",
    )
    gpu = _ring_result(cuda_solver, Control(empty, empty, gpu_model.rest[gpu_model.pinned]))
    print("ring CUDA", gpu, "CPU minus CUDA", {k: cpu[k] - gpu[k] for k in cpu})


def test_narrow_and_full_lists_match_bitwise_through_large_motion(runtime):
    model = _ring_model()
    small = CpuReferenceSolver(runtime, model)
    full = CpuReferenceSolver(runtime, model, narrow_pairs=False)
    x = model.rest
    narrow_pairs = small.detect(x, motion_budget=.0005).contacts
    full_pairs = full.detect(x).contacts
    assert len(narrow_pairs.edge_a) < len(full_pairs.edge_a)
    sa, sb = small.make_initial_state(), full.make_initial_state()
    control = _control(small)
    for i in range(5):
        if i == 2:
            # This substep exceeds the local budget and must use full DAT.
            sa.velocity[:8, 1] = sb.velocity[:8, 1] = 1.0
        small.step(sa, control)
        full.step(sb, control)
        assert torch.equal(sa.positions, sb.positions)
        assert torch.equal(sa.history.last_gradient, sb.history.last_gradient)
        assert torch.equal(sa.history.log_scale, sb.history.log_scale)


def test_ground_and_timed_stitch_share_eager_path(runtime):
    from types import SimpleNamespace
    import numpy as np
    from nedo_hybrid.cloth_controls import ClothControls, sanitize_garment

    item = dict(seam_pairs=[[1, 3]], seam_open_frame=2, shrink_ratio=.95, shrink_end_frame=3)
    x = np.array([[-.03, .003, -.01], [-.001, .003, 0], [-.03, .003, .01],
                  [.001, .003, 0], [.03, .003, -.01], [.03, .003, .01]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    mesh = sanitize_garment(x, faces, item)
    garment = SimpleNamespace(vert_slice=slice(0, len(x)), index=0, material_u=x[:, 0], sanitize=mesh)
    bundle = HybridModelBundle(torch.tensor(mesh.vertices), torch.tensor(mesh.faces),
                               torch.empty((0, 3)), torch.empty((0, 4)))
    model = HybridModelBuilder(bundle).build()
    solver = CpuReferenceSolver(runtime, model)
    state = solver.make_initial_state()
    state.velocity[:, 1] = -1.5
    state.velocity[:, 0] = .05
    controls = ClothControls({"cloths": [item], "solver": {"ground_enabled": True}}, [garment])
    controls.bind(solver, torch.arange(len(x)))
    initial_dm = model.dm_inverse.clone()
    for frame in (1, 2, 3):
        before = state.positions.clone()
        controls.before_step(state, frame, 1.)
        assert torch.equal(before, state.positions)
        terms = solver.step(state, _control(solver), compute_energy=True)
        assert ("stitch" in terms) == (frame == 1)
        assert "ground_friction" in terms
        assert state.positions[:, 1].min().item() >= model.config.cloth_contact_radius - 1e-7
    assert not torch.equal(initial_dm, model.dm_inverse)


def test_exported_static_ring_job(runtime, tmp_path):
    """The actual coupled Blender export uses the same runner as other jobs."""
    import json
    from pathlib import Path
    import numpy as np
    from nedo_hybrid.manifest import load_job_npz
    from nedo_hybrid.runner import run_job_dir

    if not os.getenv("NEDO_CPU_RING_JOB"):
        pytest.skip("Set NEDO_CPU_RING_JOB to the exported coupled job.npz")
    job = Path(os.environ["NEDO_CPU_RING_JOB"])
    cfg, arrays = load_job_npz(job)
    assert len(cfg["softs"]) == 1 and len(cfg["cloths"]) == 2
    assert cfg["solver"]["pre_roll_seconds"] == 0
    assert np.array_equal(arrays["body_frames"][0], arrays["body_frames"][1])
    steps = cfg["solver"]["substeps"]

    def advance(name, stop):
        out = tmp_path / name / "outbox"
        ck = tmp_path / name / "checkpoints"
        result = run_job_dir(
            job.parent, out, weights_path=Path(os.environ["NEDO_CPU_WEIGHTS"]),
            checkpoint_dir=ck, pause_after=stop,
            experimental_cpu_checkout=Path(os.environ["NEDO_CPU_ROOT"]),
        )
        assert result["state"] == "paused" and not (out / "done.flag").exists()
        assert not list(out.glob("*.pc2"))
        assert json.loads((out / "run_identity.json").read_text())["mode"] == "cpu_nedo_experimental"
        saved = load_checkpoint(ck / "coupled_state.pt", expected_log_scale_domains=2)
        assert saved["frame_index"] == stop
        assert saved["metadata"]["cloth_gap_samples"] == (stop - 1) * steps
        assert saved["metadata"]["cloth_gap_bound_m"] > .003
        return np.load(ck / "coupled_frames.npy", allow_pickle=False)[:stop]

    first = advance("resume", 2)
    resumed = advance("resume", 3)
    continuous = advance("continuous", 3)
    assert np.array_equal(first, resumed[:2])
    assert np.array_equal(resumed, continuous)
