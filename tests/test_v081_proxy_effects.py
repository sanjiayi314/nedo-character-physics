# SPDX-License-Identifier: Apache-2.0
"""CPU-only ring topology and cross-section rigidity regressions."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

module = Path(__file__).resolve().parents[1] / "blender_nedo" / "cloth_proxy_effects.py"
spec = importlib.util.spec_from_file_location("_proxy_effects_test", module)
fx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fx)


class _Array:
    def __init__(self, x):
        self.x = np.asarray(x, dtype=np.int32)

    def __len__(self):
        return len(self.x)

    def foreach_get(self, key, out):
        out[:] = self.x.ravel()


def _tube(nr=5, k=6, *, permutation=None, axial_fan=False, split_loop=False):
    ids = np.arange(nr*k) if permutation is None else np.asarray(permutation)
    edges = []
    for r in range(nr):
        for t in range(k):
            step = (t+1) % k
            if split_loop and r == 0:
                step = (t//3)*3 + (t+1)%3
            edges.append([ids[r*k+t], ids[r*k+step]])
            if r+1 < nr:
                s = 0 if r == 0 and axial_fan else t
                edges.append([ids[r*k+s], ids[(r+1)*k+t]])
    attrs = {}
    if permutation is not None:
        label = np.empty(nr*k, dtype=np.int32)
        label[ids] = np.repeat(np.arange(nr),k)
        attrs["nedo_ring_id"] = SimpleNamespace(domain="POINT", data_type="INT", data=_Array(label))
    poly = SimpleNamespace(vertices=ids[[0,1,k+1,k]])
    return SimpleNamespace(vertices=range(nr*k), polygons=[poly], edges=_Array(edges), attributes=attrs)


@pytest.mark.parametrize("shuffle", [False, True])
def test_verified_tube_mapping(shuffle):
    perm = np.random.default_rng(313).permutation(30) if shuffle else np.arange(30)
    mesh = _tube(permutation=perm if shuffle else None)
    rings, edges, inverse = fx._ring_map(mesh)
    assert rings.shape == (5,6)
    assert np.array_equal(inverse[perm], np.repeat(np.arange(5),6))
    assert np.array_equal(np.sort(rings.ravel()),np.arange(30))
    assert edges.shape == (5*6 + 4*6,2)


def test_disconnected_cycles_are_not_a_ring():
    with pytest.raises(ValueError):
        fx._ring_map(_tube(split_loop=True))


def test_axial_edge_count_alone_does_not_prove_a_tube():
    # Six links exist, but all leave the same point on the first ring.
    with pytest.raises(ValueError):
        fx._ring_map(_tube(axial_fan=True))


def _active_centerline_fixture():
    spec = importlib.util.spec_from_file_location("_rc_effects", module.with_name("ring_centerline.py"))
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    X, ring, inv, edges, _, _ = _mixed_length_tube()
    A = np.array([[-.01,-.01,0],[.02,-.01,0],[-.01,.02,0],[.02,.02,0.]])
    faces = np.array([[0,1,2],[2,1,3]])
    bind = rc.bind_centerline(A, faces, X, ring, edges, np.zeros(len(ring), dtype=int))
    return rc, A, X, ring, bind


def test_rigid_driver_motion_reproduced_at_every_trim_vertex():
    rc, A, X, _, bind = _active_centerline_fixture()
    co, si = np.cos(.43), np.sin(.43)
    R = np.array([[co,-si,0],[si,co,0],[0,0,1]])
    got = rc.solve_centerline(bind, A@R+[.1,-.2,.13])
    np.testing.assert_allclose(got, X@R+[.1,-.2,.13], rtol=0, atol=1e-12)


def test_deforming_support_preserves_each_circumference():
    rc, A, X, ring, bind = _active_centerline_fixture()
    B=A.copy(); B[0] += [.001,.003,-.002]
    got = rc.solve_centerline(bind,B)
    def pairwise(P):
        z=P[ring]
        return np.linalg.norm(z[:,:,None]-z[:,None,:],axis=3)
    np.testing.assert_allclose(pairwise(got),pairwise(X),rtol=0,atol=1e-12)


def test_collinear_support_rejected():
    rc, A, _, _, bind = _active_centerline_fixture()
    A[:,1:] = 0.
    with pytest.raises(ValueError):
        rc.solve_centerline(bind,A)


def _mixed_length_tube():
    # Two physically separate short-axial chains, joined by one long segment.
    rings, edges, inv = fx._ring_map(_tube(nr=5, k=6))
    axial = np.array([0., .00045, .0009, .0055, .00595])
    angle = np.arange(6) * (2*np.pi/6)
    rest = np.column_stack((np.repeat(axial, 6),
                            np.tile(.0002*np.cos(angle), 5),
                            np.tile(.0002*np.sin(angle), 5)))
    el = np.linalg.norm(rest[edges[:, 1]]-rest[edges[:, 0]], axis=1)
    return rest, rings, inv, edges, el, el <= .001


def test_material_fit_reproduces_full_3d_rigid_motion():
    rc,A,X,ring,bind = _active_centerline_fixture()
    Q = np.array([[0.,0.,1.], [1.,0.,0.], [0.,1.,0.]])
    Y = rc.solve_centerline(bind,A@Q+[.15,-.22,.07])
    expected = X@Q+[.15,-.22,.07]
    np.testing.assert_allclose(Y,expected,rtol=0,atol=1e-12)
    _,_,st = _qc_fixture()
    fx._require_ring_qc(fx._ring_qc(Y,expected[ring].mean(1),st,self_pairs=set(),rest_pairs=set()))


def test_short_axial_links_checked_on_both_sides_of_long_connection():
    _, _, X, _, bind = _active_centerline_fixture()
    length = np.linalg.norm(X[bind.v]-X[bind.u],axis=1)
    assert np.any(length>.001) and np.any(length<=.001)
    np.testing.assert_array_equal(bind.lower,np.where(length<=.001,.8,.5))
    np.testing.assert_array_equal(bind.upper,np.where(length<=.001,1.25,2.))


@pytest.mark.parametrize("factor",[.4,2.2])
def test_long_edges_cannot_absorb_the_short_edge_distortion(factor):
    X, ring, st = _qc_fixture(); Y=X.copy()
    gap=X[ring[3,0],0]-X[ring[2,0],0]
    Y[ring[3:]] += [gap*(factor-1.),0.,0.]
    r=fx._ring_qc(Y,Y[ring].mean(1),st,self_pairs=set(),rest_pairs=set())
    np.testing.assert_allclose(r['short_ratio'],1.,rtol=0,atol=1e-11)
    with pytest.raises(ValueError,match="all"):
        fx._require_ring_qc(r)


@pytest.mark.parametrize("only_one",[False,True])
def test_material_detachment_is_rejected_even_with_perfect_edge_ratios(only_one):
    X, ring, st = _qc_fixture()
    Q=X[ring].mean(1).copy()
    if only_one: Q[-1,1]+=.0011
    else: Q[:,1]+=.00065
    r=fx._ring_qc(X,Q,st,self_pairs=set(),rest_pairs=set())
    assert (r["center_max_mm"]>1.) == only_one
    with pytest.raises(ValueError,match="center P95/max"):
        fx._require_ring_qc(r)


def _qc_fixture():
    X, ring, inv, edge, _, _ = _mixed_length_tube()
    faces = []
    for i in range(len(ring)-1):
        for j in range(ring.shape[1]):
            k = (j+1) % ring.shape[1]
            a, b, c, d = ring[i,j], ring[i,k], ring[i+1,j], ring[i+1,k]
            faces.extend([[a, b, c], [b, d, c]])
    return X, ring, fx._ring_qc_input(X, ring, edge, inv, np.array(faces), 1.)


def test_independent_ring_scorer_accepts_full_proper_rigid_motion():
    X, ring, st = _qc_fixture()
    a = .73
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.]])
    Y = X @ rz + [.07, .02, -.08]
    row = fx._ring_qc(Y, X[ring].mean(1) @ rz + [.07, .02, -.08], st, self_pairs=set(), rest_pairs=set())
    fx._require_ring_qc(row)
    assert row['rigid_fit_max_mm'] < 1.e-10 and row['flipped_faces'] == 0


def test_center_qc_tracks_one_anchor_per_section_not_per_vertex():
    X, ring, st = _qc_fixture()
    target = X[ring].mean(1)
    target[2, 0] += .0013
    row = fx._ring_qc(X, target, st, self_pairs=set(), rest_pairs=set())
    assert row['worst_ring'] == 2 and row['center_max_mm'] == pytest.approx(1.3)
    with pytest.raises(ValueError, match='center P95/max'):
        fx._require_ring_qc(row)


def test_no_one_for_one_substitution_of_reviewed_rest_intersection():
    X, ring, st = _qc_fixture()
    row = fx._ring_qc(X, X[ring].mean(1), st, self_pairs={(9, 11)}, rest_pairs={(9, 10)})
    assert row['self_pairs'] == row['rest_self_pairs'] == 1
    assert row['first_new_pair'] == [9, 11]
    with pytest.raises(ValueError, match='new self pairs 1'):
        fx._require_ring_qc(row)


def test_linearly_interpolated_tube_collapse_is_invisible_at_endpoints():
    X, ring, st = _qc_fixture()
    halfturn = X * [1., -1., -1.]
    for Y in (X, halfturn):
        fx._require_ring_qc(fx._ring_qc(Y, Y[ring].mean(1), st, self_pairs=set(), rest_pairs=set()))
    assert fx._interframe_minima(X, halfturn, st)[2] < 1.e-12


def test_healthy_center_and_rigid_sections_do_not_excuse_flipped_axial_faces():
    X, ring, st = _qc_fixture()
    Y = X.copy()
    Y[ring[1], 0] = -.00045
    row = fx._ring_qc(Y, Y[ring].mean(1), st, self_pairs=set(), rest_pairs=set())
    assert row['rigid_fit_max_mm'] < 1.e-12 and row['flipped_faces'] > 0
    with pytest.raises(ValueError, match='flips'):
        fx._require_ring_qc(row)


def test_scoring_anchor_reference_depends_on_high_sheet_not_fitted_trim():
    A = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0]])
    a = .7
    R = np.array([[np.cos(a), 0, np.sin(a)],[0, 1, 0],[-np.sin(a), 0, np.cos(a)]])
    B = A @ R + [3, 2, 1]
    binding = dict(anchor_tri=np.array([[0, 1, 2]]), bary=np.array([[.3, .3, .4]]),
                   offset=np.array([[.01, .02, .03]]), patch_ids=np.array([[0, 1, 2]]),
                   patch_weights=np.array([[.5, .3, .2]]))
    rest = np.array([[.31, .42, .03]])
    np.testing.assert_allclose(fx._anchor_centers(A, B, binding), rest @ R + [3, 2, 1], atol=1.e-14)


def test_real_skin_constraint_translates_only_rings_of_unreviewed_cut(monkeypatch):
    X, ring, st = _qc_fixture()
    # A tiny skin facet with outward +Z; its transverse witness selects two rings.
    skin = np.array([[-1.,-1.,0.], [1.,-1.,0.], [0.,1.,0.]])
    triangles = np.array([[ring[1, 4], ring[1, 5], ring[2, 4]]])
    faces = np.array([[0, 1, 2]])
    inv = np.repeat(np.arange(len(ring)), ring.shape[1])
    monkeypatch.setattr(fx, '_skin_cuts', lambda *args: np.array([[0, 0]], dtype=int))
    def correct(allowed):
        return fx._skin_correction(X, triangles, inv, len(ring), skin, faces, 1., None, allowed)
    z = correct(set())
    assert np.all(z[[0, 3, 4]] == 0.) and np.all(z[:, :2] == 0.)
    assert np.all(z[[1,2], 2] > .00017)
    assert not np.any(correct({(0, 0)}))


def test_skin_transverse_id_is_not_confused_with_a_cloth_seam():
    original = ({(1, 2)}, np.array([.4, .3, -.04, .4]))
    updated = ({(2, 2)}, np.array([.4, .3, -.07, .4]))
    row = fx._skin_quality(updated, original, 3)
    assert row['new_skin_transverse_pairs'] == 1
    assert row['new_skin_depth_max_mm'] == pytest.approx(.03)
    assert row['center_skin_depth_max_mm'] == 0.

