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


def test_pairs_empty_and_zero_overlap_inputs():
    from nedo_hybrid.cpu_reference import _pairs

    empty_boxes = torch.empty((0, 3), dtype=torch.float32)
    boxes = torch.tensor([[0., 0., 0.], [1., 1., 1.]], dtype=torch.float32)
    far_boxes = boxes + 10.0
    empty_ids = torch.empty(0, dtype=torch.long)
    ids = torch.arange(len(boxes))
    empty_keys = torch.empty(0, dtype=torch.long)

    for triangular in (False, True):
        for a_lo, a_hi, b_lo, b_hi, q_ids in (
            (boxes, boxes, boxes, boxes, empty_ids),
            (boxes, boxes, empty_boxes, empty_boxes, ids),
            (empty_boxes, empty_boxes, empty_boxes, empty_boxes, empty_ids),
            (boxes, boxes, far_boxes, far_boxes, ids),
        ):
            i, j = _pairs(a_lo, a_hi, b_lo, b_hi, q_ids, empty_keys, 0.02, triangular=triangular)
            assert i.dtype == j.dtype == torch.int32
            assert len(i) == len(j) == 0


def test_pairs_degenerate_coplanar_boxes_match_dense_reference():
    from nedo_hybrid.cpu_reference import _pairs

    generator = torch.Generator().manual_seed(404)
    n = 128
    base_lo = torch.rand((n, 3), generator=generator)
    base_hi = base_lo + 0.06 * torch.rand((n, 3), generator=generator)
    ids = torch.arange(n)
    keys = torch.arange(0, n * n, 17)
    radius = 0.02

    # 1-axis zero span (planar), 2-axis zero span (collinear), 3-axis zero span (point)
    for zero_axes in ((2,), (0, 2), (0, 1, 2)):
        lo = base_lo.clone()
        hi = base_hi.clone()
        for ax in zero_axes:
            lo[:, ax] = 0.25
            hi[:, ax] = 0.25
        dense = ((lo[:, None] - radius <= hi) & (hi[:, None] + radius >= lo)).all(-1)
        dense.view(-1)[keys] = False
        for triangular in (False, True):
            selected = ids if triangular else ids[::3]
            mask = dense.triu(diagonal=1) if triangular else dense[selected]
            ia, ib = mask.nonzero(as_tuple=True)
            i, j = _pairs(lo, hi, lo, hi, selected, keys, radius, triangular=triangular)
            assert i.dtype == j.dtype == torch.int32
            assert torch.equal(i.long(), selected[ia])
            assert torch.equal(j.long(), ib)


def test_pairs_unsorted_ids_match_dense_reference_order():
    from nedo_hybrid.cpu_reference import _pairs

    generator = torch.Generator().manual_seed(777)
    n = 150
    lo = torch.rand((n, 3), generator=generator)
    hi = lo + 0.07 * torch.rand((n, 3), generator=generator)
    keys = torch.arange(0, n * n, 11)
    radius = 0.02
    dense = ((lo[:, None] - radius <= hi) & (hi[:, None] + radius >= lo)).all(-1)
    dense.view(-1)[keys] = False

    # Unsorted with duplicates (non-triangular) and unsorted permutation (triangular)
    unsorted_dup = torch.tensor([120, 5, 88, 5, 0, 149, 42, 17], dtype=torch.long)
    mask = dense[unsorted_dup]
    ia, ib = mask.nonzero(as_tuple=True)
    i, j = _pairs(lo, hi, lo, hi, unsorted_dup, keys, radius, triangular=False)
    assert i.dtype == j.dtype == torch.int32
    assert torch.equal(i.long(), unsorted_dup[ia])
    assert torch.equal(j.long(), ib)

    perm = torch.randperm(n, generator=generator)[:40]
    tri_mask = dense[perm] & (perm[:, None] < torch.arange(n)[None, :])
    ia, ib = tri_mask.nonzero(as_tuple=True)
    i, j = _pairs(lo, hi, lo, hi, perm, keys, radius, triangular=True)
    assert i.dtype == j.dtype == torch.int32
    assert torch.equal(i.long(), perm[ia])
    assert torch.equal(j.long(), ib)


def test_pairs_single_query_exceeding_batch_cap():
    from nedo_hybrid.cpu_reference import _PAIR_BATCH_CAP, _pairs

    n = _PAIR_BATCH_CAP + 4096
    # Spread along x (ax0) so sweep axis is x, while y (ax1) separates most boxes.
    other_lo = torch.zeros((n, 3), dtype=torch.float32)
    other_lo[:, 0] = torch.linspace(0.0, 10.0, n)
    other_lo[:, 1] = 50.0
    # Place a few targets near y=0 across both the first and second sub-batches.
    hits = torch.tensor([10, 500, _PAIR_BATCH_CAP - 1, _PAIR_BATCH_CAP, _PAIR_BATCH_CAP + 123, n - 1])
    other_lo[hits, 1] = 0.0
    other_hi = other_lo + 0.01

    # Query covers all x in [0, 10] via large margin so active interval length == n > _PAIR_BATCH_CAP.
    q_lo = torch.full((101, 3), 50.0, dtype=torch.float32)
    q_lo[[0, 100]] = torch.tensor([5.0, 0.0, 0.0], dtype=torch.float32)
    q_hi = q_lo + 0.01
    ids = torch.tensor([0, 100], dtype=torch.long)
    # Exclude (0, 500) and (100, _PAIR_BATCH_CAP) using int64 keys (n * 100 > 5e7).
    keys = torch.tensor([0 * n + 500, 100 * n + _PAIR_BATCH_CAP], dtype=torch.long)
    radius = 6.0

    # Because radius=6.0 also covers y in [-6, 6] (not 50.0), only `hits` match on y.
    i, j = _pairs(q_lo, q_hi, other_lo, other_hi, ids, keys, radius, triangular=False)
    assert i.dtype == j.dtype == torch.int32
    expected_0 = hits[hits != 500]
    expected_100 = hits[hits != _PAIR_BATCH_CAP]
    expected_i = torch.cat([torch.zeros_like(expected_0), torch.full_like(expected_100, 100)])
    expected_j = torch.cat([expected_0, expected_100])
    assert torch.equal(i.long(), expected_i)
    assert torch.equal(j.long(), expected_j)

    # Also check triangular=True with row_id=100 filtering out hits <= 100.
    i_tri, j_tri = _pairs(q_lo, q_hi, other_lo, other_hi, ids, keys, radius, triangular=True)
    assert i_tri.dtype == j_tri.dtype == torch.int32
    exp_tri_0 = expected_0[expected_0 > 0]
    exp_tri_100 = expected_100[expected_100 > 100]
    assert torch.equal(i_tri.long(), torch.cat([torch.zeros_like(exp_tri_0), torch.full_like(exp_tri_100, 100)]))
    assert torch.equal(j_tri.long(), torch.cat([exp_tri_0, exp_tri_100]))


def test_pairs_sparse_cloth_grid_matches_dense_reference():
    from nedo_hybrid.cpu_reference import _pairs

    side = 20
    xs = torch.linspace(0.0, 1.0, side)
    ys = torch.linspace(0.0, 1.0, side)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    gz = 0.005 * torch.sin(6.0 * gx) * torch.cos(6.0 * gy)
    verts = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], dim=-1)
    faces = []
    edges_set = set()
    for r in range(side - 1):
        for c in range(side - 1):
            v00 = r * side + c
            v10 = (r + 1) * side + c
            v01 = r * side + (c + 1)
            v11 = (r + 1) * side + (c + 1)
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])
            for a, b in ((v00, v10), (v10, v11), (v11, v00), (v11, v01), (v01, v00)):
                edges_set.add((min(a, b), max(a, b)))
    faces_t = torch.tensor(faces, dtype=torch.long)
    edges_t = torch.tensor(sorted(edges_set), dtype=torch.long)
    face_lo, face_hi = verts[faces_t].amin(1), verts[faces_t].amax(1)
    edge_lo, edge_hi = verts[edges_t].amin(1), verts[edges_t].amax(1)
    radius = 0.02
    empty_keys = torch.empty(0, dtype=torch.long)

    vt_dense = ((verts[:, None] - radius <= face_hi) & (verts[:, None] + radius >= face_lo)).all(-1)
    vt_ia, vt_ib = vt_dense.nonzero(as_tuple=True)
    vt_i, vt_j = _pairs(verts, verts, face_lo, face_hi, torch.arange(len(verts)), empty_keys, radius)
    assert torch.equal(vt_i.long(), vt_ia)
    assert torch.equal(vt_j.long(), vt_ib)

    ee_dense = ((edge_lo[:, None] - radius <= edge_hi) & (edge_hi[:, None] + radius >= edge_lo)).all(-1)
    ee_ia, ee_ib = ee_dense.triu(diagonal=1).nonzero(as_tuple=True)
    ee_i, ee_j = _pairs(
        edge_lo, edge_hi, edge_lo, edge_hi, torch.arange(len(edges_t)), empty_keys, radius, triangular=True,
    )
    assert torch.equal(ee_i.long(), ee_ia)
    assert torch.equal(ee_j.long(), ee_ib)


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
        if saved["metadata"].get("frames_format") == "chunked_v1":
            chunks_dir = ck / "coupled_frames_chunks"
            return np.concatenate(
                [np.load(chunks_dir / c["filename"], allow_pickle=False) for c in saved["metadata"]["frames_chunks"]],
                axis=0,
            )[:stop]
        return np.load(ck / "coupled_frames.npy", allow_pickle=False)[:stop]

    first = advance("resume", 2)
    resumed = advance("resume", 3)
    continuous = advance("continuous", 3)
    assert np.array_equal(first, resumed[:2])
    assert np.array_equal(resumed, continuous)


def test_v090_cpu_sweep_invalid_geometry_fails_closed():
    from nedo_hybrid.cpu_reference import _pairs
    lo=torch.zeros((3,3),dtype=torch.float32);hi=lo+1
    ids=torch.arange(3,dtype=torch.int64);keys=torch.empty(0,dtype=torch.int64)
    bad=lo.clone();bad[0,0]=float("nan")
    for args in [(bad,hi,lo,hi,ids,keys,.1),(lo,hi,hi,lo,ids,keys,.1),
                 (lo,hi,lo,hi,torch.tensor([3]),keys,.1),(lo,hi,lo,hi,ids,keys,float("inf")),
                 (lo,hi,lo,hi,ids,torch.tensor([2,1]),.1)]:
        with pytest.raises(ValueError): _pairs(*args)
