"""Optimizer isolation on CPU and optional upstream contact and graph checks on CUDA."""

from dataclasses import replace
import json
import os
import sys
from types import SimpleNamespace

import pytest
import torch

from nedo_hybrid import hybrid_solver as hs
from nedo_hybrid.hybrid_model import HybridModelBundle, HybridModelBuilder, reorder_hybrid
from test_hybrid_model_cpu import _PureTorchLearnedOptimizer


def _mesh(cages=(23, 4), cloth=True):
    # Disjoint tets separated along X. Their vertices interleave along a Morton curve.
    tet = torch.cat((torch.zeros(1, 3), torch.eye(3)))
    vertices = [tet + torch.tensor([1.25 * i, 0., 0.]) for i in range(len(cages))]
    pins = torch.zeros(len(cages) * 4 + 3 * int(cloth), dtype=torch.bool)
    if cloth:
        pins[0] = True
    pins[3 * int(cloth)::4] = True
    return HybridModelBundle(
        cloth_rest=tet[:3] + 5 if cloth else torch.empty((0, 3)),
        cloth_faces=torch.tensor([[0, 1, 2]]) if cloth else torch.empty((0, 3), dtype=torch.long),
        tet_rest=torch.cat(vertices) if vertices else torch.empty((0, 3)),
        tets=torch.arange(len(cages) * 4).reshape(-1, 4),
        tet_cage_ids=torch.tensor(cages, dtype=torch.long).repeat_interleave(4) if cages else None,
        pin_mask=pins,
    )


@pytest.fixture
def make_solver(monkeypatch):
    # Supply just the upstream constructor, exercising the real HybridSolver methods.
    class Base:
        def __init__(self, model, network, body_faces, *, config, prescribe_pins):
            self.model = model
            self.network = network
            self.pin_indices = model.pinned.nonzero().flatten()
            self.has_pins = bool(len(self.pin_indices))
            self.dat = self.body_query = self.detector = None
            self._fused_cache = None
            self.iteration_graph = None
            self.energy = SimpleNamespace(has_cloth_elasticity=False)
            self.inference_network()

        def prepare(self, state, control):
            pass

        def step_many(self, state, controls, *, compute_last_energy=False):
            # Synthetic steps for runner integration. Exercise optimizer memory
            # and pin targets without claiming to reproduce contact on CPU.
            for ctrl in controls:
                dx, state.history = self.inference_network()(
                    gradient=state.positions[None], history=state.history, pinned=self.model.pinned,
                )
                x = state.positions + dx[0]
                x[self.pin_indices] = ctrl.pin_targets
                state.previous_velocity = state.velocity
                state.velocity = (x - state.positions) / self.model.config.dt
                state.positions = x
                state.frame += 1
            return {}

    class Solver(hs.HybridSolver, Base):
        pass

    monkeypatch.setattr(hs, "_bind_upstream_solver", lambda cls: Solver)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        net = _PureTorchLearnedOptimizer().eval()

    def build(bundle, network=None):
        model, info = HybridModelBuilder(bundle).build_with_info()
        if network is None:
            network = net
        return hs.HybridSolver(model, network, torch.empty(0, 3), normalization_mode="per_cage", domain_info=info)

    return build


@pytest.mark.parametrize("cloth,trained", [(False, False), (True, False), (True, True)])
@torch.no_grad()
def test_morton_isolation_against_independent_network(make_solver, cloth, trained):
    network = None
    cages = (23, 4)
    if trained:
        from nedo_hybrid.cpu_reference import CpuRuntime

        root, weights = os.getenv("NEDO_CPU_ROOT"), os.getenv("NEDO_CPU_WEIGHTS")
        if not (root and weights):
            pytest.skip("Set NEDO_CPU_ROOT and NEDO_CPU_WEIGHTS for trained optimizer isolation")
        network = CpuRuntime.load_network(root, weights)
        cages = (23, 4, 8, 1, 3, 0)
    mesh = _mesh(cages=cages, cloth=cloth)
    old = mesh.clone()
    nc = mesh.num_cloth_verts
    perm, inv = reorder_hybrid(mesh)
    assert torch.equal(mesh.tet_cage_ids, old.tet_cage_ids[perm[nc:] - nc])
    assert torch.count_nonzero(mesh.tet_cage_ids.diff()) > 1
    solver = make_solver(mesh, network)
    assert solver.domain_order == (("cloth",) if cloth else ()) + tuple(f"cage:{i}" for i in sorted(cages))
    state = solver.make_initial_state()
    assert state.history.log_scale.shape == (1, len(cages) + int(cloth), 3)

    # Independent physical graph for cage 23, in its original order.
    idx = inv[nc:nc + 4]
    graph = hs._build_domain_graph(torch.combinations(torch.arange(4)), 4, mesh.device)
    single_history = solver.network.initial_history(old.tet_rest[:4][None])
    optimizer = solver.inference_network()
    assert optimizer.network is solver.network
    generator = torch.Generator().manual_seed(516)
    for _ in range(30 if trained else 3):
        grad = torch.randn(state.positions[None].shape, generator=generator)
        grad[:, inv[nc + 4:nc + 8]] *= 1.e15
        step, state.history = optimizer(gradient=grad, history=state.history, pinned=mesh.pin_mask)
        expected, single_history = hs._SafeScaleOptimizer(solver.network)(
            gradient=grad[:, idx], history=single_history, pinned=mesh.pin_mask[idx], graph=graph,
        )
        assert expected.abs().max() > 0
        torch.testing.assert_close(step[:, idx], expected, rtol=1e-5, atol=1e-10)
        torch.testing.assert_close(state.history.last_update[:, idx], expected, rtol=1e-5, atol=1e-10)
        torch.testing.assert_close(state.history.last_gradient[:, idx], single_history.last_gradient)
        torch.testing.assert_close(state.history.log_scale[:, -1:], single_history.log_scale)
        assert state.history.log_scale.min() >= hs.SAFE_MIN_LOG_SCALE
        assert state.history.log_scale.max() <= hs.SAFE_MAX_LOG_SCALE


@pytest.mark.parametrize("cages,cloth", [((2,), False), ((), True), ((9, 3, 2, 11, 8, 0), True)])
def test_history_shape_and_network_cache(make_solver, cages, cloth):
    solver = make_solver(_mesh(cages, cloth))
    state = solver.make_initial_state()
    assert state.history.log_scale.shape == (1, len(cages) + int(cloth), 3)
    solver.prepare(state, None)
    old = solver.inference_network()
    solver.iteration_graph = object()
    assert solver.inference_network() is old
    with torch.no_grad():
        next(solver.network.parameters()).add_(1)
    assert solver.inference_network() is not old
    assert solver.iteration_graph is None
    state.history.log_scale = torch.zeros(1, len(cages) + int(cloth) + 1, 3)
    with pytest.raises(ValueError, match="log_scale"):
        solver.prepare(state, None)


@torch.no_grad()
def test_resume_and_pin_release_preserve_unaffected_history(make_solver, tmp_path):
    original = _mesh()
    old = original.clone()
    _, inv = reorder_hybrid(old)
    before = make_solver(old)
    before_state = before.make_initial_state()
    gradient = torch.arange(old.num_total_verts * 3).float().reshape(1, -1, 3)
    _, before_state.history = before.inference_network()(
        gradient=gradient, history=before_state.history, pinned=old.pin_mask,
    )
    path = tmp_path / "checkpoint.pt"
    before.save_checkpoint(path, before_state, frame_index=12)
    before.iteration_graph = SimpleNamespace(resident=1, snapshot_source=1)
    resumed = before.load_checkpoint(path)["state"]
    assert before.iteration_graph.resident is None
    assert before.iteration_graph.snapshot_source is None
    for state in (resumed, before_state):
        _, state.history = before.inference_network()(
            gradient=gradient, history=state.history, pinned=old.pin_mask,
        )
    assert torch.equal(resumed.history.last_update, before_state.history.last_update)
    assert torch.equal(resumed.history.log_scale, before_state.history.log_scale)

    original.pin_mask[0] = False
    after = make_solver(original)
    carried = hs.transfer_state_to_new_ordering(
        after, resumed, inv, torch.arange(len(inv)), old_solver=before,
    )
    assert torch.equal(carried.positions, original.rest)
    assert torch.equal(carried.history.log_scale[:, 1:], resumed.history.log_scale[:, 1:])
    assert not carried.history.last_gradient[:, :3].any()
    assert not carried.history.last_update[:, :3].any()
    for key in ("last_update", "last_gradient"):
        assert torch.equal(getattr(carried.history, key)[:, 3:], getattr(resumed.history, key)[:, inv[3:]])

    for cages, mismatch in [((23, 7), "domain_order"), ((4, 23), "cage_map")]:
        swapped = _mesh(cages)
        reorder_hybrid(swapped)
        with pytest.raises(ValueError, match=mismatch):
            make_solver(swapped).load_checkpoint(path)

    resumed.history.log_scale[0, 0, 0] = float("nan")
    before.save_checkpoint(path, resumed, frame_index=13)
    with pytest.raises(ValueError, match="log_scale must contain finite"):
        before.load_checkpoint(path)
    resumed.history.log_scale[0, 0, 0] = -10.
    resumed.history.last_update = resumed.history.last_update[:, :-1]
    before.save_checkpoint(path, resumed, frame_index=13)
    with pytest.raises(ValueError, match="last_update"):
        before.load_checkpoint(path)


def test_runner_preserves_sparse_cage_identifiers(make_solver):
    from nedo_hybrid.runner import _build_hybrid_bundle_torch

    mesh = _mesh(cloth=False)
    softs = []
    for pos, cage_id in enumerate((23, 4)):
        span = slice(pos * 4, (pos + 1) * 4)
        tet_result = SimpleNamespace(
            vertices=mesh.tet_rest[span].numpy(),
            tets=mesh.tets[:1].numpy(),
            pin_mask=mesh.pin_mask[span].numpy(),
        )
        softs.append(SimpleNamespace(index=cage_id, vert_slice=span, tet_result=tet_result,
                                     density=1000., young_modulus=6000.))
    bundle, _ = _build_hybrid_bundle_torch([], softs, 0, 8, "cpu")
    assert torch.equal(bundle.tet_cage_ids, mesh.tet_cage_ids)
    reorder_hybrid(bundle)
    assert make_solver(bundle).domain_order == ("cage:4", "cage:23")


def test_runner_resume_between_releases_matches_continuous(make_solver, monkeypatch, tmp_path):
    """Exercise real runner, meshing, monitor, checkpoints and PC2 with a CPU solver stub."""
    from nedo_hybrid.hybrid_model import Material, PhysicsConfig, TetMaterial
    from nedo_hybrid.manifest import load_job_npz, save_job_npz, verify_manifest, write_manifest
    from nedo_hybrid.pc2 import read_pc2
    from nedo_hybrid.runner import run_job_dir
    from nedo_hybrid.tet_builder import evaluate_attachment_targets
    from test_staged_pin_release import _build_two_cloth_job

    # Only the CUDA-only upstream entry points are substituted. The staged fixture
    # provides two garments released at animation indices 4 and 8 and one soft cage.
    monkeypatch.setitem(sys.modules, "nedo.config", SimpleNamespace(
        Material=Material, PhysicsConfig=PhysicsConfig, TetMaterial=TetMaterial,
        SolverConfig=hs._CpuSolverConfig, resolve_device=lambda: torch.device("cpu"),
        load_checkpoint=lambda path: torch.load(path, weights_only=True), inference_weights=lambda w: w,
    ))
    monkeypatch.setitem(sys.modules, "nedo.nn.network", SimpleNamespace(
        LearnedOptimizer=_PureTorchLearnedOptimizer, MeshGraph=hs._CpuMeshGraph,
    ))
    monkeypatch.setitem(sys.modules, "nedo.scene", SimpleNamespace(
        attachment_targets=lambda *args: torch.from_numpy(evaluate_attachment_targets(*(a.numpy() for a in args))),
    ))
    monkeypatch.setitem(sys.modules, "nedo.state", SimpleNamespace(
        State=hs._CpuState, History=hs._CpuHistory,
        Control=lambda a, b, p, t: SimpleNamespace(body_current=a, body_next=b, pin_targets=p, attachment_targets=t),
    ))
    weights = tmp_path / "stub.pt"
    net = make_solver(_mesh()).network
    torch.save({"config": {"network": {}}, "network": net.state_dict()}, weights)
    inbox = tmp_path / "inbox" / "staged"
    checkpoint = tmp_path / "checkpoints"
    _build_two_cloth_job(inbox, job_id="staged", release_frames=(4, 8))
    config, arrays = load_job_npz(inbox / "job.npz")
    config["solver"].update(normalization_mode="per_cage", fixed_baseline=True, cage_diagnostics=True)
    save_job_npz(inbox / "job.npz", arrays, config)
    write_manifest(inbox, ["job.npz"], job_id="staged", version=1)

    def run(folder, pause=None):
        return run_job_dir(inbox, folder, weights_path=weights, mock_solve=False,
                           checkpoint_dir=checkpoint, pause_after=pause)

    full = tmp_path / "continuous"
    replay = tmp_path / "resumed"
    assert run(full)["state"] == "done"
    assert run(replay, 6)["state"] == "paused"
    assert not (replay / "done.flag").exists()
    path = checkpoint / "staged_state.pt"
    good_state = path.read_bytes()
    paused = torch.load(path, weights_only=True)
    assert paused["frame_index"] == 6
    assert paused["metadata"]["released_cloths"] == [0]
    assert paused["metadata"]["optimizer_domain_order"] == ["cloth", "cage:0"]
    assert len(paused["metadata"]["monitor"]["frames"]) == 6
    assert paused["history"]["last_update"].abs().max() > 0

    # A stale event epoch must not silently start over.
    paused["metadata"]["released_cloths"] = []
    torch.save(paused, path)
    with pytest.raises(ValueError, match="Incompatible checkpoint.*released_cloths"):
        run(replay)
    assert not (replay / "done.flag").exists()
    path.write_bytes(good_state)

    # Change only the persisted cage geometry, retaining the original input keys.
    mesh_file, = (checkpoint / "baselines").glob("*.mesh.npz")
    good_mesh = mesh_file.read_bytes()
    meta, arrays = load_job_npz(mesh_file)
    arrays["soft_0_vertices"][0, 0] += .001
    save_job_npz(mesh_file, arrays, meta)
    with pytest.raises(ValueError, match="[Bb]aseline"):
        run(replay)
    assert path.read_bytes() == good_state
    assert not (replay / "done.flag").exists()
    mesh_file.write_bytes(good_mesh)

    assert run(replay)["state"] == "done"
    verify_manifest(replay)
    for name in ("cloth_0.pc2", "cloth_1.pc2", "soft_0_body.pc2"):
        assert (full / name).read_bytes() == (replay / name).read_bytes()
        _, frames = read_pc2(replay / name)
        assert (frames[-1] != frames[0]).any()
    diagnostics = json.loads((replay / "cage_diagnostics.json").read_text(encoding="utf-8"))
    assert diagnostics == json.loads((full / "cage_diagnostics.json").read_text(encoding="utf-8"))
    assert [row["frame"] for row in diagnostics["frames"]] == list(range(1, 13))
    assert [len(row["samples"]) for row in diagnostics["frames"]] == [1] + [2] * 11


def test_reject_invalid_cages_and_graph(make_solver):
    mesh = _mesh()
    with pytest.raises(ValueError, match="integer"):
        replace(mesh, tet_cage_ids=mesh.tet_cage_ids.float())
    with pytest.raises(ValueError, match="nonnegative"):
        replace(mesh, tet_cage_ids=-mesh.tet_cage_ids)
    with pytest.raises(ValueError, match="multiple cages"):
        replace(mesh, tet_cage_ids=mesh.tet_cage_ids.roll(1))
    with pytest.raises(ValueError, match="requires a stable"):
        make_solver(replace(mesh, tet_cage_ids=None))
    solver = make_solver(mesh)
    bad = replace(solver.domain_info, tet_graph_edges=torch.tensor([[3, 7]]))
    with pytest.raises(ValueError, match="multiple cages"):
        hs.PerCageOptimizer(solver.network, bad)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="Requires CUDA")
@torch.no_grad()
def test_cuda_joint_contact_and_fused_graph_replay():
    """Check the shared physical gradient before testing fused inference in isolation."""
    nedo = pytest.importorskip("nedo")
    # The first cage has its bottom face in the XY plane. A triangle lies 1 mm
    # below its interior, inside the 2 mm contact radius. The other cage is clear.
    cpu = _mesh()
    mesh = replace(
        cpu, tet_rest=cpu.tet_rest * 0.1,
        cloth_rest=torch.tensor([[.012, .012, -.001], [.037, .012, -.001], [.012, .037, -.001]], device="cuda"),
        pin_mask=torch.zeros_like(cpu.pin_mask),
    )
    _, inv = reorder_hybrid(mesh)
    model, info = HybridModelBuilder(mesh).build_with_info(config=nedo.PhysicsConfig(gravity=0.0))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(284)
        net = nedo.LearnedOptimizer().eval()
        # Avoid a trivially zero test with an untrained direction head.
        for head in (net.direction_head, net.scale_head):
            torch.nn.init.normal_(head[-1].weight, std=.05)
    solver = hs.HybridSolver(
        model, net.cuda(), torch.empty(0, 3, dtype=torch.long, device="cuda"),
        config=hs.default_hybrid_solver_config(cuda_graph=False), normalization_mode="per_cage", domain_info=info,
    )
    x = model.rest
    pairs = solver.detect(x).contacts
    gradient = solver.energy.gradient(x, x, x, cloth_pairs=pairs)
    contact = (gradient - solver.energy.gradient(x, x, x, cloth_pairs=None))[inv]
    reaction = contact[:3].sum(dim=0)
    assert reaction.abs().max() > 0
    torch.testing.assert_close(contact[3:7].sum(dim=0), -reaction, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(contact[7:], torch.zeros_like(contact[7:]), atol=1e-6, rtol=0)

    opt = solver.inference_network()
    assert opt.is_fused
    inputs = dict(gradient=gradient[None], pinned=model.pinned, history=solver.initial_history(x[None]))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            expected, hist = opt(**inputs)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured, captured_hist = opt(**inputs)
    graph.replay()
    torch.testing.assert_close(captured, expected)
    torch.testing.assert_close(captured_hist.log_scale, hist.log_scale)
    gradient[inv[7:]] = 1.e8
    graph.replay()
    torch.testing.assert_close(captured[:, inv[:7]], expected[:, inv[:7]])
    torch.testing.assert_close(captured_hist.last_gradient[0, inv[7:]], gradient[inv[7:]])
