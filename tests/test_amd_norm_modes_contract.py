"""Independent CPU / no-device checks for the AMD normalization contract.

Ordinary checks require NumPy; true CPU physics additionally requires explicit
NEDO_NORM_CPU_CONFIG and the existing isolated CPython 3.12.5 worker runtime.
No test in this file launches OpenCL, probes a GPU, or reports a GPU receipt.
The actual device and whole-job parity lanes must be run separately.
"""
from dataclasses import replace
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODES = ("per_cage", "dual_domain", "unified")
I, F = np.dtype("<i4"), np.dtype("<f4")


def _load_local(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    assert Path(module.__file__).resolve() == path
    return module


@pytest.fixture(scope="module")
def native_opt():
    # Imports array-only OptSpec; no Arena or backend.
    return _load_local(ROOT / "amd_opencl/runtime/resident_host/native_optimizer.py", "_norm_qc_host_spec")


def _synthetic_spec(native, sizes, free_counts):
    n = sum(sizes)
    offsets = np.array([0, *np.cumsum(sizes)], dtype=I)
    groups = np.repeat(np.arange(len(sizes), dtype=I), sizes)
    pins = np.ones(n, dtype=I)
    for a, nf in zip(offsets, free_counts):
        pins[a:a+nf] = 0
    return native.OptSpec(
        np.arange(n, dtype=I), groups, offsets, np.arange(n+1, dtype=I),
        np.arange(n, dtype=I), pins,
        tuple(np.zeros((a, b), dtype=F) for a, b in native.SHAPES),
        tuple(np.zeros((b,), dtype=F) for a, b in native.SHAPES),
        np.ones((3, 96), dtype=F), np.zeros((3, 96), dtype=F),
        np.full(3, 1e-5, dtype=F), -7.,
    )


@pytest.mark.parametrize("tiny_total", range(1, 8))
def test_native_total_domain_below_eight_is_rejected_even_if_model_is_large(native_opt, tiny_total):
    bad = _synthetic_spec(native_opt, (17, tiny_total, 13), (12, tiny_total, 2))
    assert bad.n > 8
    with pytest.raises(ValueError, match="at least eight points"):
        bad.validate()  # No device call or accidental selection of unified/per_cage.


@pytest.mark.parametrize("n_free", range(8))
def test_eight_total_with_zero_to_seven_free_is_not_the_tiny_domain_guard(native_opt, n_free):
    spec = _synthetic_spec(native_opt, (8, 11), (n_free, 1))
    assert spec.validate() is spec
    assert int(np.count_nonzero(spec.pins[:8] == 0)) == n_free


def test_native_rejects_empty_duplicate_wrong_partition_or_csr_edge(native_opt):
    good = _synthetic_spec(native_opt, (8, 9), (4, 6))
    assert good.validate() is good
    for bad in (
        replace(good, ids=np.empty(0,dtype=I), off=np.array([0],dtype=I)),
        replace(good, off=np.array([0, 8, 8, 17], dtype=I)),
        replace(good, ids=np.zeros_like(good.ids)),
        replace(good, group=np.zeros_like(good.group)),
        replace(good, src=np.roll(good.src, 8)),  # Valid indices but cross-group.
    ):
        with pytest.raises(ValueError):
            bad.validate()


@pytest.mark.parametrize(("job", "cpu", "cages", "opt_in", "requested", "effective"), [
    ({}, False, 2, False, None, "dual_domain"),
    ({"normalization_mode": "unified"}, False, 2, False, "unified", "unified"),
    ({}, True, 1, False, None, "per_cage"),
    ({}, True, 1, True, None, "per_cage"),
    ({"normalization_mode": "dual_domain"}, True, 1, False, "dual_domain", "per_cage"),
    ({"normalization_mode": "dual_domain"}, True, 2, True, "dual_domain", "dual_domain"),
    ({"normalization_mode": "unified"}, True, 0, True, "unified", "unified"),
    ({"normalization_mode": "per_cage"}, True, 2, False, "per_cage", "per_cage"),
])
def test_normalization_explicit_lane_and_legacy_defaults(job, cpu, cages, opt_in, requested, effective):
    from nedo_hybrid.runner import _select_normalization_mode
    stable = dict(job)
    result = _select_normalization_mode(job, cpu_host=cpu, cage_count=cages, experimental_modes=opt_in)
    assert (result.requested, result.effective) == (requested, effective)
    assert result.metadata() == {
        "normalization_mode_requested": requested, "normalization_mode": effective,
    }
    assert job == stable  # Never rewrite the signed manifest.


def test_unsupported_normalization_does_not_accept_implicit_fallback_or_fake_receipt():
    from nedo_hybrid.runner import (
        _select_normalization_mode, _require_native_normalization, _check_native_normalization_receipt,
    )
    for mode, cages in (("dual_domain", 2), ("unified", 0)):
        with pytest.raises(ValueError, match="CPU comparison"):
            _select_normalization_mode({"normalization_mode": mode}, cpu_host=True, cage_count=cages)
        with pytest.raises(ValueError, match="not advertised"):
            _require_native_normalization(SimpleNamespace(supported_normalization_modes=("per_cage",)), mode)
    for mode in (True, None, "DUAL_DOMAIN", "canonical"):
        with pytest.raises(ValueError, match="normalization_mode"):
            _select_normalization_mode({"normalization_mode": mode}, cpu_host=True, cage_count=2, experimental_modes=True)
    slots = {"optimizer_domain_order": ["cloth", "tet"], "optimizer_domain_sizes": [13, 25]}
    expected = {"normalization_mode": "dual_domain", **slots}
    for bad in (
        {}, {**expected, "normalization_mode": "per_cage"},
        {**expected, "optimizer_domain_order": ["tet", "cloth"]},
        {**expected, "optimizer_domain_sizes": [25, 13]},
        {**expected, "optimizer_domain_sizes": [13.0, 25.0]},
    ):
        with pytest.raises(ValueError, match="attest|solved"):
            _check_native_normalization_receipt(bad, "dual_domain", slots)
    _check_native_normalization_receipt(expected, "dual_domain", slots)  # Shape only; not a hardware test.
    _check_native_normalization_receipt({}, "per_cage", {})  # old receipt ABI


@pytest.fixture(scope="module")
def proven_cpu(tmp_path_factory):
    value = os.getenv("NEDO_NORM_CPU_CONFIG")
    if not value:
        pytest.skip("Explicit isolated CPU-only NEDO_NORM_CPU_CONFIG was not supplied")
    # This path intentionally uses the real worker's CPU-only host validation.
    # Never call worker.proof(), ready(), solution(), OpenCL or torch.cuda.
    from worker import opencl_runner as worker
    cfg_path = Path(value).resolve(strict=True)
    cfg = worker.config(str(cfg_path))
    cache = tmp_path_factory.mktemp("norm-qc-warp")
    ident = worker.host(cfg, cache)
    assert ident["warp_devices"] == ["cpu"] and ident["torch_cuda"] is False
    import torch
    from nedo_hybrid.cpu_reference import CpuRuntime
    assert torch.version.cuda is None and torch.version.hip is None
    rt = CpuRuntime(cfg["upstream_root"], cfg["weights"])
    return SimpleNamespace(rt=rt, torch=torch, identity=ident)


def _layout_model(Q, cloth_n, sizes, *, release_first=False):
    """Independently constructed nondegenerate interior tets and stable interleaved IDs."""
    torch = Q.torch
    from nedo_hybrid.hybrid_model import HybridModelBuilder, HybridModelBundle, PhysicsConfig
    if cloth_n:
        k = np.arange(cloth_n-1) * 2.*math.pi/(cloth_n-1)
        cloth = np.vstack(([0., .085, 0.], np.column_stack((.018*np.cos(k), .085+0.*k, .018*np.sin(k)))))
        faces = [[0, j, 1+j%(cloth_n-1)] for j in range(1, cloth_n)]
    else:
        cloth, faces = np.empty((0, 3)), []
    all_points, all_cids, all_cells, spans = [], [], [], []
    for k, n in enumerate(sizes):
        v = np.vstack((np.zeros((1, 3)), .024 * np.eye(3))) + [k*.14, 0., 0.]
        cells = [[0, 1, 2, 3]]
        # Add interior points to the largest extant cell so size does not
        # collapse after repeated subdivision of a single tiny cell.
        for mark in range(4, n):
            areas = [abs(np.linalg.det(v[c][1:] - v[c][:1])) for c in cells]
            old = cells.pop(int(np.argmax(areas)))
            v = np.vstack((v, v[old].mean(0)))
            for j in range(4):
                new = old.copy()
                new[j] = mark
                cells.append(new)
        start = len(all_points)
        spans.append(list(range(start, start+n)))
        all_points.extend(v)
        all_cids.extend([23 if k==0 else 7]*n)
        all_cells.extend([[start+i for i in c] for c in cells])
    # Interleave cage vertices; physical tet indices follow the same exact permutation.
    order = [v[j] for j in range(max(sizes, default=0)) for v in spans if j < len(v)]
    cells = np.argsort(order)[np.array(all_cells, dtype="i8").reshape(-1, 4)] if order else np.empty((0, 4), dtype="i8")
    verts = np.array(all_points, dtype="f4").reshape(-1, 3)[order]
    cage_ids = torch.tensor(np.asarray(all_cids, dtype="i8")[order], dtype=torch.long) if order else None
    pins = torch.zeros(cloth_n+len(verts), dtype=torch.bool)
    pins[::5] = True
    if release_first:
        pins[0] = False
    model = HybridModelBuilder(HybridModelBundle(
        torch.tensor(cloth, dtype=torch.float32), torch.tensor(faces, dtype=torch.long).reshape(-1, 3),
        torch.tensor(verts, dtype=torch.float32), torch.tensor(cells, dtype=torch.long),
        pin_mask=pins, tet_cage_ids=cage_ids,
    )).build(config=PhysicsConfig(gravity=0., dt=1/500))
    return model


def _solver(Q, model, mode, backend=None):
    from nedo_hybrid.cpu_reference import CpuReferenceSolver
    cfg = Q.rt.config.SolverConfig(dat=True, cuda_graph=False, reuse_contacts=False, iterations=30)
    return CpuReferenceSolver(Q.rt, model, config=cfg, resident_backend=backend, normalization_mode=mode)


def _partition(model, mode):
    """Independent mode membership from actual global IDs; no solver adapter fields."""
    info = model.hybrid_info
    n, nc = len(model.rest), info.num_cloth_verts
    if mode == "per_cage":
        groups = {"cloth": list(range(nc))} if nc else {}
        cages = {}  # Stable numeric cage IDs including non-contiguous IDs.
        if n > nc:
            for v, tag in enumerate(info.tet_cage_ids.tolist(), nc):
                cages.setdefault(tag, []).append(v)
        groups.update((f"cage:{j}", cages[j]) for j in sorted(cages))
        return groups
    if mode == "dual_domain" and 0 < nc < n:
        return {"cloth": list(range(nc)), "tet": list(range(nc, n))}
    return {"unified": list(range(n))}


def _literal_csr(model, ids):
    # Preserve edge input order independently: first original direction of
    # each edge, then its reverse, then one self-edge for each original node.
    graph_edges = model.graph_edges if model.graph_edges is not None else model.edges
    to_local = {v: i for i, v in enumerate(ids)}
    local = [(to_local[a], to_local[b]) for a, b in graph_edges.tolist()
             if a in to_local and b in to_local]
    rows = [[] for _ in ids]
    for u, v in local:
        rows[v].append(u)
    for u, v in local:
        rows[u].append(v)
    for i in range(len(ids)):
        rows[i].append(i)
    return np.array([0, *np.cumsum([len(a) for a in rows])], dtype=I), np.array(
        [v for row in rows for v in row], dtype=I)


def _words(a, b):
    x = np.asarray(a.detach().cpu().contiguous() if hasattr(a, "detach") else a)
    y = np.asarray(b.detach().cpu().contiguous() if hasattr(b, "detach") else b)
    assert x.dtype == y.dtype and x.shape == y.shape
    assert x.tobytes() == y.tobytes(), f"mismatching FP32 words: {np.count_nonzero(x != y)} differing values"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(("ncloth", "sizes"), [(13, (9, 16)), (13, ()), (0, (9, 16))])
def test_real_host_group_geometry_and_fp32_optimizer_against_independent_upstream(proven_cpu, native_opt,
                                                                                 mode, ncloth, sizes):
    Q = proven_cpu
    torch = Q.torch
    from nedo_hybrid.runner import _cpu_normalization_slots
    m = _layout_model(Q, ncloth, sizes)
    s = _solver(Q, m, mode)
    plan = _partition(m, mode)
    spec = native_opt.OptSpec.from_cpu_optimizer(s.optimizer, m.pinned, -7.)
    assert s.normalization_mode == mode and list(s.domain_order) == list(plan)
    assert _cpu_normalization_slots(s, mode) == {
        "optimizer_domain_order": list(plan), "optimizer_domain_sizes": list(map(len, plan.values())),
    }
    assert s.make_initial_state().history.log_scale.shape == (1, len(plan), 3)
    assert spec.ids.tolist() == [v for q in plan.values() for v in q]
    assert np.diff(spec.off).tolist() == list(map(len, plan.values()))
    _words(spec.pins, m.pinned.to(torch.int32))

    n = len(m.rest)
    history = Q.rt.state.History(
        torch.linspace(.9, -.2, n*3).reshape(1, n, 3),
        torch.linspace(-9e-5, 2e-5, n*3).reshape(1, n, 3),
        torch.linspace(-11.4, -6.2, len(plan)*3).reshape(1, -1, 3),
    )
    g = torch.linspace(-.56, .417, n*3).reshape(1, n, 3)
    if n > ncloth:
        g[:, ncloth:] *= 61.
    g[:, m.pinned] = 2.**40  # Active pinned outlier control.
    with torch.no_grad():
        update, h = s.optimizer(gradient=g, history=history, pinned=m.pinned)
    target_u = torch.empty_like(update)
    target_g = torch.empty_like(g)
    ng = sys.modules[type(Q.rt.network).__module__]

    for k, (name, ids) in enumerate(plan.items()):
        a, b = spec.off[k:k+2]
        row, csr = _literal_csr(m, ids)
        np.testing.assert_array_equal(spec.row[a:b+1] - spec.row[a], row, err_msg=name)
        np.testing.assert_array_equal(spec.src[spec.row[a]:spec.row[b]] - a, csr, err_msg=name)
        graph = ng.MeshGraph(torch.tensor(csr, dtype=torch.long), torch.tensor(row, dtype=torch.long))
        x = torch.tensor(ids, dtype=torch.long)
        prev = Q.rt.state.History(
            history.last_gradient[:, x].contiguous(), history.last_update[:, x].contiguous(),
            history.log_scale[:, k:k+1].clamp(-11., -6.5).contiguous(),
        )
        with torch.no_grad():
            u, z = Q.rt.network(gradient=g[:, x].contiguous(), history=prev, pinned=m.pinned[x], graph=graph)
        clamped = z.log_scale.clamp(-11., -6.5)
        target_u[:, x] = u * torch.exp(clamped - z.log_scale)
        target_g[:, x] = z.last_gradient
        _words(h.log_scale[:, k:k+1], clamped)
    _words(update, target_u)
    _words(h.last_update, target_u)
    _words(h.last_gradient, target_g)
    assert not h.last_gradient[:, m.pinned].count_nonzero()


@pytest.mark.parametrize("n_free", range(8))
def test_official_cpu_free_rms_masks_pinned_outlier_and_uses_free_count(proven_cpu, n_free):
    torch = proven_cpu.torch
    rt = proven_cpu.rt
    ng = sys.modules[type(rt.network).__module__]
    pins = torch.arange(8) >= n_free
    u = torch.full((1, 8, 3), 2.)
    u[:, pins] = 2.**80
    history = rt.network.initial_history(torch.zeros_like(u))
    feats, raw = ng.node_features(gradient=u, history=history, pinned=pins)
    assert raw[:, pins].count_nonzero() == 0
    assert feats[:, pins].count_nonzero() == 0
    assert torch.isfinite(feats).all()
    ref = 2. if n_free else torch.finfo(torch.float32).tiny
    assert ng.free_rms(raw, pins).item() == ref


def _two_ring_model(Q, *, far=False, return_bundle=False):
    """Two independently closed 8+12 rings, .18m apart, unequal gaps/density/stiffness."""
    torch = Q.torch
    from nedo_hybrid.hybrid_model import HybridModelBuilder, HybridModelBundle, Material, PhysicsConfig, TetMaterial

    def points(r, y, c):
        return [[c-r, y, -r], [c-r, y, r], [c+r, y, r], [c+r, y, -r]]

    cloth, faces, cage, cells, cp, tp, stiffness, tags = [], [], [], [], [], [], [], []
    for group, (c, tag, gap, scale) in enumerate(((0., 23, .0007, 1.), (.18, 7, .00118, 1.45))):
        base = len(cloth)
        r = .01+gap + (.035 if far else 0.)
        cloth.extend(points(r, -.004, c) + points(r, .004, c))
        cp.extend([False]*8)
        for i in range(4):
            j = (i+1)%4
            faces.extend([[base+i, base+j, base+i+4], [base+i+4, base+j, base+j+4]])
        start = len(cage)
        cage.extend(p for y in (-.012, 0., .012) for p in points(.01, y, c))
        tp.extend([True]*4 + [False]*4 + [True]*4)
        tags.extend([tag]*12)
        for layer in (start, start+4):
            around = [1, 2, 3, 7, 4, 5]
            for a, b in zip(around, around[1:] + around[:1]):
                ix = [layer, layer+a, layer+b, layer+6]
                v = np.array([cage[i] for i in ix])
                if np.linalg.det(v[1:]-v[:1]) < 0:
                    ix[1], ix[2] = ix[2], ix[1]
                cells.append(ix)
                stiffness.append(scale)
    b = HybridModelBundle(torch.tensor(cloth), torch.tensor(faces), torch.tensor(cage), torch.tensor(cells),
        pin_mask=torch.tensor(cp + tp), tet_cage_ids=torch.tensor(tags),
        tet_stiffness_scale=torch.tensor(stiffness))
    model = HybridModelBuilder(b).build(config=PhysicsConfig(gravity=0., damping_rate=5., dt=1/500),
        cloth_material=Material(edge_ke=0.), tet_material=TetMaterial(young_modulus=12000.))
    return (model,b) if return_bundle else model


def _t_control(Q, model):
    t = Q.torch
    x = model.rest
    return Q.rt.state.Control(t.empty((0, 3)), t.empty((0, 3)), x[model.pinned])


def _record_cut(s, state):
    def a(t):
        return t.detach().cpu().contiguous().numpy().copy()
    return {"position": a(state.positions), "velocity": a(state.velocity),
        "previous_velocity": (a(state.previous_velocity) if state.previous_velocity is not None
                              else a(state.velocity)*np.float32(0)),
        "history_gradient": a(state.history.last_gradient), "history_update": a(state.history.last_update),
        "log_scale": a(state.history.log_scale), "dat_fraction": a(s.dat._fractions)}


def _sealed_evidence(mode, Q, s, bundle, accepted, delta, signs):
    value = os.getenv("NEDO_NORM_EVIDENCE_DIR")
    if not value:
        return
    p = Path(value).resolve()
    safe = (ROOT / "qa_norm_contact").resolve(strict=True)
    assert p.parent == safe and p.name.isalnum(), "Isolated owned evidence directory required"
    p.mkdir(exist_ok=True)
    source_keys = ("cloth_rest", "cloth_faces", "tet_rest", "tets", "pin_mask", "tet_cage_ids", "tet_stiffness_scale")
    src = {name: getattr(bundle, name).detach().contiguous().cpu().numpy() for name in source_keys}
    meta = {
        "schema": "two_ring_direct_cpu_joint_contact_fixture_1",
        "fixture_kind": "synthetic_two_disjoint_closed_rings_16cloth_24tet_2true_cages",
        "not_a_worker_job_or_gpu_receipt": True,
        "original_coordinate_unit": "m", "cage_ids": [23, 7], "cage_centers_x_m": [0., .18],
        "nominal_gaps_m": [.0007, .00118], "tet_stiffness_multiplier": [1., 1.45],
        "dt_s": .002, "gravity_m_s2": 0., "damping_rate": 5., "cloth_edge_ke": 0.,
        "model_young_modulus": 12000., "substep_iterations": int(s.config.iterations),
        "query_radius": s.config.query_radius, "dat_gamma": s.config.dat_gamma,
        "initial": "rest and exact zero velocity", "control": "fixed rest pins, no body, no attachments",
    }
    f = p/"fixture_inputs.npz"
    if f.exists():
        with np.load(f, allow_pickle=False) as got:
            assert set(got.files) == set(src)
            for k, a in src.items():
                _words(a, got[k])
        assert json.loads((p/"fixture_contract.json").read_bytes()) == meta
    else:
        with f.open("xb") as stream:
            np.savez_compressed(stream, **src)
        with (p/"fixture_contract.json").open("x", encoding="ascii") as stream:
            json.dump(meta, stream, indent=2, allow_nan=False)
            stream.write("\n")
    def sha(path):
        with path.open("rb") as fd:
            return hashlib.file_digest(fd, "sha256").hexdigest()
    arrays = {f"f{i:03d}_{k}": v for i, row in enumerate(accepted) for k, v in row.items()}
    arrays["first_mixed_contact_force_gradient_only"] = delta.detach().contiguous().numpy()
    trace = p/(mode + "_actual_cpu_states.npz")
    with trace.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    m = s.model
    xx = np.stack([t["position"] for t in accepted])
    radial = {}
    for g, center in enumerate((0., .18)):
        def r(begin, end):
            return np.abs(xx[:, begin:end][:,:,[0,2]].astype("f8") - [center, 0.]).mean((1,2))
        cloth = r(8*g, 8*(g+1))
        cage = r(16+12*g+4, 16+12*g+8)
        radial[str(g)] = {
            "cloth_outward_movement_mm": ((cloth-cloth[0])*1000).tolist(),
            "cage_inward_movement_mm": ((cage[0]-cage)*1000).tolist(),
            "rest_pose_signed_outward_reaction_cloth_and_tet": signs[g],
        }
    out = {
        "schema": "actual_two_ring_mode_matched_cpu_development_witness_1",
        "normalization_mode": mode, "domain_order": list(s.domain_order),
        "domain_sizes": [len(v[0]) for v in s.optimizer.domains],
        "cpu_only_host_identity": Q.identity,
        "same_initial_fixture_arrays_sha256": sha(f), "fixture_contract_sha256": sha(p/"fixture_contract.json"),
        "producer_test_source_sha256": sha(Path(__file__)),
        "exact_cpu_state_archive_sha256": sha(trace), "num_noninitial_actual_substeps": len(accepted)-1,
        "applied_real_cage_force_and_cloth_contact": True,
        "one_run_and_same_mode_real_resume_bitwise": True,
        "positive_tet_and_no_triangle_cross_at_checked_frames": True,
        "per_cage_motion": radial, "worker_cli_or_gpu_test_running_or_passed": False,
    }
    with (p/(mode+"_CPU_receipt.json")).open("x", encoding="ascii") as stream:
        json.dump(out, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _cross_contact_only(s, x, adjacent):
    from nedo_hybrid.cpu_reference import CpuPairs
    pairs = s.detect(x).contacts
    if not adjacent:
        # Keep all cloth self pairs and tet self pairs; remove only actual
        # mixed cloth-tet pairs. This is an independent diagnostic subtraction
        # at a frozen input, never a production contact setting.
        m = s.model
        nc = m.hybrid_info.num_cloth_verts
        fv = m.faces[pairs.face_ids.long(), 0]
        ev_a = m.edges[pairs.edge_a.long(), 0]
        ev_b = m.edges[pairs.edge_b.long(), 0]
        vt = (pairs.vertex_ids < nc) == (fv < nc)
        ee = (ev_a < nc) == (ev_b < nc)
        pairs = CpuPairs(pairs.vertex_ids[vt], pairs.face_ids[vt], pairs.edge_a[ee], pairs.edge_b[ee])
    return s.energy.gradient(x, x, x, None, cloth_pairs=pairs).clone()


@pytest.mark.parametrize("mode", MODES)
def test_real_two_cage_reciprocity_and_exact_resume(proven_cpu, mode, tmp_path):
    from nedo_hybrid.hybrid_solver import count_domain_intersections
    Q = proven_cpu
    torch = Q.torch
    m, bundle = _two_ring_model(Q, return_bundle=True)
    s = _solver(Q, m, mode)
    # Same raw pose, same masses, same joint force, only the measured positive
    # mixed pairs removed for the counterfactual gradient query.
    rest = m.rest
    delta = _cross_contact_only(s, rest, True) - _cross_contact_only(s, rest, False)
    signs = []
    for k, center in enumerate((0., .18)):
        fabric = slice(k*8, (k+1)*8)
        free_cage = slice(16+k*12+4, 16+k*12+8)
        radial = rest[:, (0, 2)] - torch.tensor([center, 0.])
        response = (-delta[:, (0, 2)] * radial).sum(1)
        assert response[fabric].sum() > 0.  # cloth receives outward reaction
        assert response[free_cage].sum() < 0.  # and both cages receive inward reaction
        signs.append([float(response[fabric].sum()), float(response[free_cage].sum())])

    state = s.make_initial_state()
    control = _t_control(Q, m)
    evidence = [_record_cut(s,state)]
    for _ in range(2):
        s.step(state, control)
        evidence.append(_record_cut(s,state))
    target = s.save_checkpoint(tmp_path / "restore.pt", state, frame_index=2)
    other = _solver(Q, m, mode)
    restored = other.load_checkpoint(target)["state"]
    for _ in range(3):
        s.step(state, control)
        other.step(restored, control)
        evidence.append(_record_cut(s,state))
        for q in ("positions", "velocity", "previous_velocity"):
            _words(getattr(state, q), getattr(restored, q))
        for q in ("last_gradient", "last_update", "log_scale"):
            _words(getattr(state.history, q), getattr(restored.history, q))
        _words(s.dat._fractions, other.dat._fractions)
        _words(state.positions[m.pinned], rest[m.pinned])
        verts = state.positions[m.tets].double()
        assert torch.linalg.det(verts[:, 1:] - verts[:, :1]).min() > 0
        nf = m.hybrid_info.num_cloth_faces
        assert count_domain_intersections(state.positions, m.faces[:nf], m.faces[nf:]) == (0, 0)

    for wrong in set(MODES)-{mode}:
        with pytest.raises(ValueError, match="normalization_mode"):
            _solver(Q, m, wrong).load_checkpoint(target)
    _sealed_evidence(mode,Q,s,bundle,evidence,delta,signs)


def test_real_two_cage_far_gap_negative_and_resident_refusal_no_fallback(proven_cpu):
    Q = proven_cpu
    m = _two_ring_model(Q, far=True)
    s = _solver(Q, m, "dual_domain")
    _words(_cross_contact_only(s, m.rest, True), _cross_contact_only(s, m.rest, False))
    calls = []
    class Refusal:
        def substep(self, *args, **kwargs):
            calls.append("refused")
            raise RuntimeError("deliberate independent resident refusal")
    bad = _solver(Q, m, "dual_domain", Refusal())
    def forbidden(*args, **kwargs):
        pytest.fail("Resident failure caused unexpected CPU solve/fallback")
    bad.detect = forbidden
    state = bad.make_initial_state()
    x, v, h = state.positions.clone(), state.velocity.clone(), state.history
    with pytest.raises(RuntimeError, match="resident refusal"):
        bad.step(state, _t_control(Q, m))
    assert calls == ["refused"] and state.frame == 0 and state.history is h
    _words(state.positions, x)
    _words(state.velocity, v)


@pytest.mark.parametrize("mode", MODES)
def test_pin_release_preserves_old_reset_semantics(proven_cpu, mode):
    Q = proven_cpu
    torch = Q.torch
    from nedo_hybrid.hybrid_solver import transfer_state_to_new_ordering
    m_before = _layout_model(Q, 13, (9, 16))
    m_after = _layout_model(Q, 13, (9, 16), release_first=True)
    a, b = _solver(Q, m_before, mode), _solver(Q, m_after, mode)
    state = a.make_initial_state()
    state.frame = 4
    state.history.last_gradient.fill_(.23)
    state.history.last_update.fill_(.001)
    state.history.log_scale.fill_(-8.)
    state.previous_velocity = torch.ones_like(state.velocity)
    reindex = torch.arange(len(m_before.rest), dtype=torch.long)
    before_reset = state.history
    got = transfer_state_to_new_ordering(b, state, reindex, reindex, old_solver=a)
    reference = b.make_initial_state()
    assert got.frame == state.frame
    _words(got.positions, state.positions)
    _words(got.velocity, state.velocity)
    _words(got.previous_velocity, state.previous_velocity)
    preserved = torch.arange(13, len(got.positions)) if mode == "per_cage" else torch.empty(0, dtype=torch.long)
    for attr in ("last_gradient", "last_update"):
        truth = getattr(reference.history, attr).clone()
        truth[:, preserved] = getattr(before_reset, attr)[:, preserved]
        _words(getattr(got.history, attr), truth)
    scales = reference.history.log_scale.clone()
    if mode == "per_cage":
        scales[:, 1:] = before_reset.log_scale[:, 1:]
    _words(got.history.log_scale, scales)


def test_same_one_slot_shape_does_not_allow_cross_mode_resume(proven_cpu, tmp_path):
    Q = proven_cpu
    m = _layout_model(Q, 13, ())
    d, u = _solver(Q, m, "dual_domain"), _solver(Q, m, "unified")
    old = d.make_initial_state()
    assert old.history.log_scale.shape == u.make_initial_state().history.log_scale.shape == (1, 1, 3)
    p = d.save_checkpoint(tmp_path / "dual-cloth.pt", old, frame_index=0)
    with pytest.raises(ValueError, match="normalization_mode"):
        u.load_checkpoint(p)
