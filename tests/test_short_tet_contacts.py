"""Offline safety checks for optional short, interior tet-diagonal exclusions."""
import dataclasses
import itertools

import numpy as np
import pytest
import torch

import nedo_hybrid.hybrid_model as hm
from nedo_hybrid.cloth_controls import ClothControls, _stitch_filters
from nedo_hybrid.cpu_reference import CpuDetector
from nedo_hybrid.hybrid_solver import default_hybrid_solver_config


def _fixture(shape=(1, 1, 3), mixed=False, labelled=True):
    """Kuhn-split grid: each cube has one solid diagonal absent on the skin."""
    xyz = np.indices(np.array(shape) + 1).reshape(3, -1).T
    ids = np.arange(len(xyz)).reshape(np.array(shape) + 1)
    cells = []
    for base in np.ndindex(shape):
        for order in itertools.permutations(range(3)):
            path = [np.array(base)]
            for axis in order:
                step = path[-1].copy()
                step[axis] += 1
                path.append(step)
            pts = np.array(path)
            if np.linalg.det(pts[1:] - pts[0]) < 0:
                pts[[1, 2]] = pts[[2, 1]]
            cells.append(ids[tuple(pts.T)])
    cells = np.array(cells)
    labels = np.zeros(len(xyz), dtype=np.int64)
    cloth, faces = [], []
    if mixed:
        cloth = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]]
        faces = [[0, 1, 2], [3, 4, 5]]
        # Even coincident copies in different cages must remain contact candidates.
        cells = np.vstack((cells, cells + len(xyz)))
        xyz = np.vstack((xyz, xyz))
        labels = np.r_[labels, labels + 1]
    bundle = hm.HybridModelBundle(
        torch.tensor(cloth) * .001, torch.tensor(faces),
        torch.tensor(xyz) * .001, torch.tensor(cells),
        tet_cage_ids=torch.from_numpy(labels) if labelled else None,
    )
    return hm.HybridModelBuilder(bundle)


def _build(builder, radius=.0018, enabled=True, rings=2):
    return builder.build(config=hm.PhysicsConfig(cloth_contact_radius=radius),
                         filter_rings=rings, short_tet_contact_filter=enabled)


def _keys(model):
    return model.vertex_triangle_filter, model.edge_edge_filter


def _delta(before, after):
    for old, new in zip(_keys(before), _keys(after)):
        assert new.dtype == torch.long and (new[1:] > new[:-1]).all()
        assert torch.isin(old, new).all()
        yield new[~torch.isin(new, old)]


def _detect(model, x):
    detector = CpuDetector(model, default_hybrid_solver_config(cuda_graph=False))
    pairs = detector.detect(x, .02)
    return (set(zip(pairs.vertex_ids.tolist(), pairs.face_ids.tolist())),
            set(zip(pairs.edge_a.tolist(), pairs.edge_b.tolist())))


def test_opt_in_exact_sparse_local_delta_and_cache_isolation():
    builder = _fixture()
    base = builder.build(config=hm.PhysicsConfig(cloth_contact_radius=.0018))
    model = _build(builder)
    vt, ee = _delta(base, model)
    assert (len(vt), len(ee)) == (8, 44)
    nf, ne = len(model.faces), len(model.edges)
    assert torch.equal((ee % ne * ne + ee // ne).sort().values, ee)
    assert (ee // ne != ee % ne).all()
    rows = [(int(q // nf), sorted(model.faces[q % nf].tolist())) for q in vt]
    assert (13, [1, 2, 10]) in rows
    assert (1, [8, 12, 13]) in rows
    for key in ("rest", "edges", "faces", "tets", "graph_edges", "vertex_mass", "pinned"):
        assert torch.equal(getattr(base, key), getattr(model, key))
    # The same builder must not reuse an active radius or enabled state.
    for other in (_build(builder, enabled=False), _build(builder, radius=0), _build(builder, radius=.001)):
        assert all(torch.equal(a, b) for a, b in zip(_keys(base), _keys(other)))
    assert all(torch.equal(a, b) for a, b in zip(_keys(_build(builder, rings=1)),
                                                _keys(_build(builder, rings=1, enabled=False))))


def test_detector_preserves_cross_domain_and_nonlocal_fold_pairs():
    builder = _fixture(mixed=True)
    base, model = _build(builder, enabled=False), _build(builder)
    vt, ee = _delta(base, model)
    assert (len(vt), len(ee)) == (16, 88)
    labels = torch.cat((torch.full((6,), -1), builder.bundle.tet_cage_ids))
    nf, ne = len(model.faces), len(model.edges)
    vt_ids = torch.cat(((vt // nf)[:, None], model.faces[vt % nf]), dim=1)
    ee_ids = torch.cat((model.edges[ee // ne], model.edges[ee % ne]), dim=1)
    for ids in (vt_ids, ee_ids):
        assert (labels[ids] >= 0).all()
        assert (labels[ids] == labels[ids[:, :1]]).all()

    # Simulate a nonlocal fold: opposite ends of a single cage approach.
    x = model.rest.clone()
    x[6] = x[6 + 15] + torch.tensor([.0001, 0., 0.])
    old_vt, old_ee = _detect(base, x)
    new_vt, new_ee = _detect(model, x)
    assert old_vt - new_vt == {(int(q // nf), int(q % nf)) for q in vt}
    assert old_ee - new_ee == {(int(q // ne), int(q % ne)) for q in ee if q // ne < q % ne}
    assert new_vt <= old_vt and new_ee <= old_ee
    assert (6, 0) in new_vt  # cloth against cage
    for target in (6 + 15, 6 + 16):
        assert any(i == 6 and target in model.faces[j] for i, j in new_vt)
    assert any(labels[model.edges[i, 0]] != labels[model.edges[j, 0]] for i, j in new_ee)


def test_seam_rebuild_keeps_extra_keys_and_original_filters():
    builder = _fixture(mixed=True)
    base, model = _build(builder, enabled=False), _build(builder)
    seam = torch.tensor([[0, 3]])
    for seam_keys, original, extra in zip(_stitch_filters(model, seam, 2),
                                         _stitch_filters(base, seam, 2), _delta(base, model)):
        assert torch.equal(seam_keys, torch.cat((original, extra)).unique(sorted=True))
    # The seam opening restores this untouched base model.
    assert all(torch.equal(a, b) for a, b in zip(_keys(model), _keys(_build(builder))))


def test_seam_keys_survive_model_replace_when_solver_carries_them():
    builder = _fixture(mixed=True)
    base, model = _build(builder, enabled=False), _build(builder)
    extra = model._short_tet_keys
    assert extra is not None
    seam = torch.tensor([[0, 3]])
    expected = tuple(torch.cat((old, more)).unique(sorted=True)
                     for old, more in zip(_stitch_filters(base, seam, 2), extra))

    # dataclasses.replace() (and Model.to()) drop dynamic attributes.
    stripped = dataclasses.replace(model)
    assert getattr(stripped, "_short_tet_keys", None) is None
    plain = _stitch_filters(stripped, seam, 2)
    explicit = _stitch_filters(stripped, seam, 2, short_tet_keys=extra)
    assert not all(torch.equal(a, b) for a, b in zip(plain, expected))
    assert all(torch.equal(a, b) for a, b in zip(explicit, expected))
    # The attribute is still honoured when the model itself carries it.
    assert all(torch.equal(a, b) for a, b in zip(_stitch_filters(model, seam, 2), expected))

    class Detector:
        def __init__(self, model, config):
            self.model = model

    class Solver:
        def __init__(self, replaced, keys):
            self.model, self.short_tet_keys = replaced, keys
            self.config = default_hybrid_solver_config(cuda_graph=False)
            self.detector = Detector(replaced, self.config)
            self.energy = object()
            self.iteration_graph = object()

        def attach_stitch_energy(self, *args):
            pass

    def sync(solver):
        controls = ClothControls.__new__(ClothControls)
        controls._solver, controls._base, controls._closed = solver, solver.energy, ()
        controls._ordered_groups = [(seam, None)]
        controls.stiffness = 1000.
        controls._sync_seams(None, 0)
        return _keys(solver.detector.model)

    assert all(torch.equal(a, b) for a, b in zip(sync(Solver(stripped, extra)), expected))
    # Without the solver copy the stripped model has lost the exclusions.
    assert not all(torch.equal(a, b) for a, b in zip(sync(Solver(stripped, None)), expected))


def test_interior_vertex_is_never_a_surface_query_and_sparse_budget_fails_closed(monkeypatch):
    builder = _fixture((2, 2, 2))
    model = _build(builder)
    rows = model.vertex_triangle_filter // len(model.faces)
    surface = model.faces.unique()
    assert len(surface) < len(model.rest)
    assert torch.isin(rows, surface).all()
    monkeypatch.setattr(hm, "_MAX_SHORT_TET_KEYS", 1)
    with pytest.raises(ValueError, match="sparse key budget"):
        _build(builder)
    _build(builder, enabled=False)


def test_invalid_option_missing_cage_mapping_and_nonfinite_radius_rejected():
    with pytest.raises(ValueError, match="boolean"):
        _build(_fixture(), enabled="false")
    with pytest.raises(ValueError, match="tet_cage_ids"):
        _build(_fixture(labelled=False))
    for invalid in (float("nan"), float("inf"), -1.):
        with pytest.raises(ValueError, match="cloth_contact_radius"):
            _build(_fixture(), radius=invalid)


def test_morton_order_and_surface_row_compaction_preserve_physical_pairs():
    """Decode added keys back to original IDs after SurfaceDetector's VT remap."""
    def physical_delta(builder, perm):
        model = _build(builder)
        vt, ee = _delta(_build(builder, enabled=False), model)
        surface = model.faces.unique()
        local = torch.full((len(model.rest),), -1, dtype=torch.long)
        local[surface] = torch.arange(len(surface))
        nf, ne = len(model.faces), len(model.edges)
        compact = local[vt // nf] * nf + vt % nf
        assert (compact >= 0).all() and (compact[1:] > compact[:-1]).all()
        faces = perm[surface[local[model.faces]]]
        edges = perm[surface[local[model.edges]]]
        vt_pairs = {(int(perm[surface[q // nf]]), tuple(sorted(faces[q % nf].tolist()))) for q in compact}
        ee_pairs = {(tuple(sorted(edges[q // ne].tolist())), tuple(sorted(edges[q % ne].tolist()))) for q in ee}
        return vt_pairs, ee_pairs

    before = _fixture((2, 2, 2), mixed=True)
    after = _fixture((2, 2, 2), mixed=True)
    perm, inv = hm.reorder_hybrid(after.bundle)
    identity = torch.arange(len(perm))
    assert torch.equal(perm[inv], identity)
    assert not torch.equal(perm, identity)
    assert physical_delta(before, identity) == physical_delta(after, perm)


def test_domain_info_persists_short_tet_keys_and_exact_added_counts():
    builder = _fixture(mixed=True)
    base, base_info = builder.build_with_info(config=hm.PhysicsConfig(cloth_contact_radius=.0018),
                                              short_tet_contact_filter=False)
    model, info = builder.build_with_info(config=hm.PhysicsConfig(cloth_contact_radius=.0018),
                                          short_tet_contact_filter=True)
    assert base_info.short_tet_keys is None and base_info.short_tet_added_counts == (0, 0)
    assert info.short_tet_keys is not None
    vt_delta, ee_delta = _delta(base, model)
    assert info.short_tet_added_counts == (len(vt_delta), len(ee_delta))
    # Even if dataclasses.replace(model) strips _short_tet_keys before solver construction,
    # domain_info still carries them and builder cache stays unpolluted.
    _, again_info = builder.build_with_info(config=hm.PhysicsConfig(cloth_contact_radius=.0018),
                                            short_tet_contact_filter=False)
    assert again_info.short_tet_keys is None and again_info.short_tet_added_counts == (0, 0)
