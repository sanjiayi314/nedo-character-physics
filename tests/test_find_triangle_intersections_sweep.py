# SPDX-License-Identifier: Apache-2.0
"""Equivalence, edge-case, tiling, and non-degradation tests for find_triangle_intersections."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import statistics
import time

import numpy as np
import pytest

_DP_PATH = Path(__file__).resolve().parents[1] / "blender_nedo" / "deep_preflight.py"
_DP_SPEC = importlib.util.spec_from_file_location("_deep_preflight_sweep_test", _DP_PATH)
assert _DP_SPEC is not None and _DP_SPEC.loader is not None
dp = importlib.util.module_from_spec(_DP_SPEC)
_DP_SPEC.loader.exec_module(dp)


def _scalar_reference_find_triangle_intersections(
    verts: np.ndarray,
    faces_a: np.ndarray,
    faces_b: np.ndarray | None = None,
    *,
    eps: float = 1.0e-9,
    sewn_pairs: np.ndarray | None = None,
    chunk: int = 200_000,
) -> np.ndarray:
    """Previous scalar X-sweep oracle used to verify 100% pair-for-pair equivalence."""
    v = np.asarray(verts, dtype=np.float64)
    fa = np.asarray(faces_a, dtype=np.int64).reshape(-1, 3)
    same = faces_b is None
    fb = fa if same else np.asarray(faces_b, dtype=np.int64).reshape(-1, 3)
    if len(fa) == 0 or len(fb) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    sp = dp._pair_table(sewn_pairs, len(v), len(v))
    sp = sp[(v[sp[:, 0]] == v[sp[:, 1]]).all(axis=1)]
    v = v - v.mean(axis=0)
    rep = np.arange(len(v), dtype=np.int64)
    if len(sp):
        def root(i):
            while rep[i] != i:
                rep[i] = rep[rep[i]]
                i = rep[i]
            return i

        for i, j in sp:
            ri, rj = root(i), root(j)
            if ri != rj:
                rep[rj] = ri
        for i in np.unique(sp):
            rep[i] = root(i)
    ta, tb = v[fa], v[fb]
    lo_a, hi_a, lo_b, hi_b = ta.min(axis=1), ta.max(axis=1), tb.min(axis=1), tb.max(axis=1)
    order = np.argsort(lo_b[:, 0], kind="stable")
    lo_bs, hi_bs, lo_bx = lo_b[order], hi_b[order], lo_b[order][:, 0]
    max_w = float((hi_b[:, 0] - lo_b[:, 0]).max())
    order_a = order if same else np.argsort(lo_a[:, 0], kind="stable")
    pa_list: list[np.ndarray] = []
    pb_list: list[np.ndarray] = []
    for pos_a, ia in enumerate(order_a):
        start = int(np.searchsorted(lo_bx, lo_a[ia, 0] - max_w - eps, side="left"))
        end = int(np.searchsorted(lo_bx, hi_a[ia, 0] + eps, side="right"))
        if same:
            start = max(start, pos_a + 1)
        if start >= end:
            continue
        sl = slice(start, end)
        ok = (
            (hi_bs[sl, 0] >= lo_a[ia, 0] - eps)
            & (lo_bs[sl, 1] <= hi_a[ia, 1] + eps)
            & (hi_bs[sl, 1] >= lo_a[ia, 1] - eps)
            & (lo_bs[sl, 2] <= hi_a[ia, 2] + eps)
            & (hi_bs[sl, 2] >= lo_a[ia, 2] - eps)
        )
        hit = np.flatnonzero(ok)
        if len(hit):
            pa_list.append(np.full(len(hit), ia, dtype=np.int64))
            pb_list.append(order[start + hit])
    if not pa_list:
        return np.zeros((0, 2), dtype=np.int64)
    pa, pb = np.concatenate(pa_list), np.concatenate(pb_list)
    ra, rb = rep[fa[pa]], rep[fb[pb]]
    share = (ra[:, :, None] == rb[:, None, :]).any(axis=(1, 2))
    pa, pb = pa[~share], pb[~share]
    hits: list[np.ndarray] = []
    for s in range(0, len(pa), chunk):
        sel = dp.triangle_pairs_intersect(ta[pa[s : s + chunk]], tb[pb[s : s + chunk]], eps)
        if sel.any():
            hits.append(np.stack([pa[s : s + chunk][sel], pb[s : s + chunk][sel]], axis=1))
    if not hits:
        return np.zeros((0, 2), dtype=np.int64)
    out = np.concatenate(hits)
    if same:
        out = np.sort(out, axis=1)
    return out[np.lexsort((out[:, 1], out[:, 0]))]


def _make_grid(n: int, plane: str = "xy", offset=(0.0, 0.0, 0.0), wave: bool = False):
    xs = np.linspace(0.0, 1.0, n)
    ys = np.linspace(0.0, 1.0, n)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    gz = 0.05 * np.sin(2.0 * np.pi * gx.ravel()) * np.cos(2.0 * np.pi * gy.ravel()) if wave else np.zeros(n * n)
    if plane == "xy":
        verts = np.column_stack([gx.ravel(), gy.ravel(), gz])
    elif plane == "yz":
        verts = np.column_stack([gz, gx.ravel(), gy.ravel()])
    elif plane == "xz":
        verts = np.column_stack([gx.ravel(), gz, gy.ravel()])
    else:
        raise ValueError(plane)
    verts = verts + np.asarray(offset, dtype=np.float64)
    idx = np.arange(n * n, dtype=np.int64).reshape(n, n)
    f1 = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:]], axis=-1).reshape(-1, 3)
    f2 = np.stack([idx[:-1, :-1], idx[1:, 1:], idx[:-1, 1:]], axis=-1).reshape(-1, 3)
    return verts, np.concatenate([f1, f2], axis=0)


@pytest.mark.parametrize("seed", [0, 3, 17, 42])
@pytest.mark.parametrize("scale", [(1.0, 0.3, 0.1), (0.05, 2.0, 0.2), (0.05, 0.1, 3.0)])
@pytest.mark.parametrize("cross", [False, True])
def test_random_triangle_soup_matches_scalar_oracle(seed, scale, cross):
    rng = np.random.default_rng(seed)
    na, nb = 55, 45
    if cross:
        v = rng.uniform(-1.0, 1.0, size=((na + nb) * 3, 3)) * np.asarray(scale)
        fa = np.arange(na * 3, dtype=np.int64).reshape(na, 3)
        fb = np.arange(na * 3, (na + nb) * 3, dtype=np.int64).reshape(nb, 3)
    else:
        v = rng.uniform(-1.0, 1.0, size=(na * 3, 3)) * np.asarray(scale)
        fa = np.arange(na * 3, dtype=np.int64).reshape(na, 3)
        fb = None

    expected = _scalar_reference_find_triangle_intersections(v, fa, fb)
    actual = dp.find_triangle_intersections(v, fa, fb)
    assert actual.dtype == np.int64
    assert actual.ndim == 2 and actual.shape[1] == 2
    assert np.array_equal(actual, expected)


@pytest.mark.parametrize("eps", [0.0, 1.0e-12, 1.0e-9, 1.0e-4, 1.0e-2])
def test_eps_boundaries_coplanar_touching_and_degenerate(eps):
    # Mix of crossing, coplanar overlapping, vertex-touching, edge-touching, and degenerate tris
    verts = np.array(
        [
            # 0: base XY triangle
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
            # 1: crossing triangle
            [0.2, 0.2, -0.5], [0.2, 0.2, 0.5], [0.8, 0.2, 0.0],
            # 2: coplanar overlapping
            [0.1, 0.1, 0.0], [0.9, 0.1, 0.0], [0.1, 0.9, 0.0],
            # 3: corner touching at z = 0
            [0.2, 0.2, 0.0], [0.2, 0.2, 0.5], [0.8, 0.2, 0.5],
            # 4: separated by 5e-5 in z (crosses eps threshold at 1e-4)
            [0.1, 0.1, 5.0e-5], [0.9, 0.1, 5.0e-5], [0.1, 0.9, 5.0e-5],
            # 5: degenerate zero-area triangle
            [0.2, 0.2, 0.0], [0.5, 0.2, 0.0], [0.8, 0.2, 0.0],
            # 6: YZ vertical crossing triangle
            [0.2, 0.0, -0.3], [0.2, 0.8, 0.3], [0.2, 0.4, -0.3],
        ],
        dtype=np.float64,
    )
    faces = np.arange(len(verts), dtype=np.int64).reshape(-1, 3)
    expected = _scalar_reference_find_triangle_intersections(verts, faces, eps=eps)
    actual = dp.find_triangle_intersections(verts, faces, eps=eps)
    assert np.array_equal(actual, expected)


def test_wide_triangle_in_target_and_self_matches_oracle():
    va, fa = _make_grid(12, "xy", offset=(0.0, 0.0, 0.0))
    vb, fb = _make_grid(12, "xy", offset=(0.01, 0.01, 0.0))
    v_ab = np.vstack([va, vb])
    fb_off = fb + len(va)
    # Add 2 wide triangles spanning the full domain and piercing A
    wide_v = np.array(
        [
            [0.0, 0.5, -0.2], [1.0, 0.5, -0.2], [0.5, 0.5, 0.2],
            [0.0, 0.2, 0.0], [1.0, 0.2, 0.0], [0.5, 0.8, 0.0],
        ],
        dtype=np.float64,
    )
    v_all = np.vstack([v_ab, wide_v])
    wide_f = np.array(
        [
            [len(v_ab), len(v_ab) + 1, len(v_ab) + 2],
            [len(v_ab) + 3, len(v_ab) + 4, len(v_ab) + 5],
        ],
        dtype=np.int64,
    )
    fb_wide = np.vstack([fb_off, wide_f])

    expected_cross = _scalar_reference_find_triangle_intersections(v_all, fa, fb_wide)
    actual_cross = dp.find_triangle_intersections(v_all, fa, fb_wide)
    assert len(actual_cross) > 0
    assert np.array_equal(actual_cross, expected_cross)

    # Also test self-intersection with wide triangles
    f_self = np.vstack([fa, wide_f])
    expected_self = _scalar_reference_find_triangle_intersections(v_all, f_self)
    actual_self = dp.find_triangle_intersections(v_all, f_self)
    assert len(actual_self) > 0
    assert np.array_equal(actual_self, expected_self)


def test_vertical_yz_and_xz_planes_with_intersections_and_x_outlier():
    for plane in ("yz", "xz"):
        v, f = _make_grid(14, plane)
        # Add a piercing triangle through the middle of the plane
        if plane == "yz":
            pierce = np.array([[-0.3, 0.4, 0.4], [0.3, 0.4, 0.4], [0.0, 0.6, 0.6]])
            # Also add an X-wide outlier triangle to verify center-variance axis selection
            outlier = np.array([[-5.0, 0.5, 0.5], [5.0, 0.5, 0.5], [0.0, 0.51, 0.5]])
        else:
            pierce = np.array([[0.4, -0.3, 0.4], [0.4, 0.3, 0.4], [0.6, 0.0, 0.6]])
            outlier = np.array([[0.5, -5.0, 0.5], [0.5, 5.0, 0.5], [0.51, 0.0, 0.5]])
        v_all = np.vstack([v, pierce, outlier])
        f_extra = np.array(
            [[len(v), len(v) + 1, len(v) + 2], [len(v) + 3, len(v) + 4, len(v) + 5]],
            dtype=np.int64,
        )
        f_all = np.vstack([f, f_extra])
        ta = v_all[f_all]
        axis, d1, _d2 = dp._select_sweep_axes(ta.min(axis=1), ta.max(axis=1))
        if plane == "yz":
            assert axis in (1, 2) and d1 in (1, 2)
        else:
            assert axis in (0, 2) and d1 in (0, 2)
        expected = _scalar_reference_find_triangle_intersections(v_all, f_all)
        actual = dp.find_triangle_intersections(v_all, f_all)
        assert len(actual) > 0
        assert np.array_equal(actual, expected)


def test_dense_overlap_tiling_and_column_chunking(monkeypatch):
    """Force tiny tile/batch caps on a densely overlapping soup to exercise every tiling path."""
    rng = np.random.default_rng(123)
    # 40 triangles all concentrated in the same tiny unit cube -> heavy AABB overlap
    v = rng.uniform(0.0, 0.2, size=(120, 3))
    fa = np.arange(60, dtype=np.int64).reshape(20, 3)
    fb = np.arange(60, 120, dtype=np.int64).reshape(20, 3)
    f_all = np.arange(120, dtype=np.int64).reshape(40, 3)

    expected_self = _scalar_reference_find_triangle_intersections(v, f_all)
    expected_cross = _scalar_reference_find_triangle_intersections(v, fa, fb)

    # Monkeypatch tiny caps to force multiple row blocks AND column chunking inside tiles
    orig_sweep = dp._sweep_aabb_pairs

    def _tiny_cap_sweep(lo_a, hi_a, lo_b, hi_b, eps, *, same):
        return orig_sweep(lo_a, hi_a, lo_b, hi_b, eps, same=same, block_size=3, pair_batch_cap=16)

    monkeypatch.setattr(dp, "_sweep_aabb_pairs", _tiny_cap_sweep)
    assert np.array_equal(dp.find_triangle_intersections(v, f_all, chunk=7), expected_self)
    assert np.array_equal(dp.find_triangle_intersections(v, fa, fb, chunk=5), expected_cross)


def test_max_pairs_early_stop_and_validity(monkeypatch):
    rng = np.random.default_rng(77)
    # 120 triangles spread along X with many intersections across tiles
    n = 120
    centers = np.column_stack([np.linspace(0.0, 5.0, n), np.zeros(n), np.zeros(n)])
    offsets = rng.uniform(-0.25, 0.25, size=(n, 3, 3))
    v = (centers[:, None, :] + offsets).reshape(-1, 3)
    f = np.arange(n * 3, dtype=np.int64).reshape(n, 3)

    full = dp.find_triangle_intersections(v, f)
    assert len(full) >= 10
    full_set = {tuple(row) for row in full.tolist()}

    # Count tiles yielded when max_pairs=1 vs full scan with small block_size
    orig_sweep = dp._sweep_aabb_pairs
    yielded_full = 0
    yielded_early = 0

    def _counting_sweep(counter_name):
        def _wrapped(lo_a, hi_a, lo_b, hi_b, eps, *, same):
            nonlocal yielded_full, yielded_early
            for batch in orig_sweep(lo_a, hi_a, lo_b, hi_b, eps, same=same, block_size=8, pair_batch_cap=256):
                if counter_name == "full":
                    yielded_full += 1
                else:
                    yielded_early += 1
                yield batch

        return _wrapped

    monkeypatch.setattr(dp, "_sweep_aabb_pairs", _counting_sweep("full"))
    dp.find_triangle_intersections(v, f)

    monkeypatch.setattr(dp, "_sweep_aabb_pairs", _counting_sweep("early"))
    one = dp.find_triangle_intersections(v, f, max_pairs=1)
    assert one.shape == (1, 2) and one.dtype == np.int64
    assert one[0, 0] < one[0, 1]
    assert tuple(one[0].tolist()) in full_set
    assert yielded_early < yielded_full

    five = dp.find_triangle_intersections(v, f, max_pairs=5)
    assert five.shape == (5, 2) and five.dtype == np.int64
    assert np.all(five[:, 0] < five[:, 1])
    assert {tuple(row) for row in five.tolist()}.issubset(full_set)


def test_sewn_pairs_transitive_closure_and_immutability():
    # Two crossing triangles linked via a 5-hop coincident weld chain + one non-coincident pair
    v = np.array(
        [
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
            [0.2, 0.2, -0.5], [0.2, 0.2, 0.5], [0.8, 0.2, 0.0],
            # Extra coincident copies of vertex 0 and vertex 3
            [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    # Make vertex 3 coincident with vertex 0 so weld chain applies
    v[3] = v[0]
    fa = np.array([[0, 1, 2]], dtype=np.int64)
    fb = np.array([[3, 4, 5]], dtype=np.int64)
    sewn = np.array([[0, 6], [6, 7], [7, 8], [8, 3]], dtype=np.int64)

    v_orig, fa_orig, fb_orig, sewn_orig = v.copy(), fa.copy(), fb.copy(), sewn.copy()
    assert len(dp.find_triangle_intersections(v, fa, fb, sewn_pairs=sewn)) == 0
    assert np.array_equal(v, v_orig)
    assert np.array_equal(fa, fa_orig)
    assert np.array_equal(fb, fb_orig)
    assert np.array_equal(sewn, sewn_orig)


def test_empty_and_single_triangle_contracts():
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    empty_f = np.zeros((0, 3), dtype=np.int64)
    one_f = np.array([[0, 1, 2]], dtype=np.int64)
    for res in (
        dp.find_triangle_intersections(v, empty_f),
        dp.find_triangle_intersections(v, one_f, empty_f),
        dp.find_triangle_intersections(v, empty_f, one_f),
        dp.find_triangle_intersections(v, one_f),
    ):
        assert res.shape == (0, 2)
        assert res.dtype == np.int64


def test_solver_count_domain_intersections_parity():
    count_domain_intersections = pytest.importorskip("nedo_hybrid.hybrid_solver").count_domain_intersections
    for seed in (1, 2, 9):
        rng = np.random.default_rng(seed)
        v = rng.uniform(-1.0, 1.0, size=(120, 3))
        f = np.arange(120, dtype=np.int64).reshape(40, 3)
        mine = len(dp.find_triangle_intersections(v, f))
        _ct, solver_cc = count_domain_intersections(v, f, np.zeros((0, 3), dtype=np.int64))
        assert mine == solver_cc


def test_no_wide_triangle_or_yz_axis_regression():
    """Verify wide target triangle and Y-Z vertical orientation do not cause quadratic blowup."""
    def _median_ms(fn):
        fn()
        samples = []
        for _ in range(3):
            t0 = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(samples)

    va, fa = _make_grid(40, "xy", offset=(0.0, 0.0, 0.0))
    vb, fb = _make_grid(40, "xy", offset=(0.005, 0.005, 0.05))
    v_ab = np.vstack([va, vb])
    fb_off = fb + len(va)
    wide_v = np.array([[0.0, 0.5, 0.05], [1.0, 0.5, 0.05], [0.5, 0.55, 0.05]])
    v_wide = np.vstack([v_ab, wide_v])
    fb_wide = np.vstack([fb_off, np.array([[len(v_ab), len(v_ab) + 1, len(v_ab) + 2]], dtype=np.int64)])

    t_clean = _median_ms(lambda: dp.find_triangle_intersections(v_ab, fa, fb_off))
    t_wide = _median_ms(lambda: dp.find_triangle_intersections(v_wide, fa, fb_wide))
    assert t_wide < max(t_clean * 1.5, t_clean + 10.0), (t_clean, t_wide)

    v_xy, f_xy = _make_grid(40, "xy", wave=True)
    v_yz, f_yz = _make_grid(40, "yz", wave=True)
    t_xy = _median_ms(lambda: dp.find_triangle_intersections(v_xy, f_xy))
    t_yz = _median_ms(lambda: dp.find_triangle_intersections(v_yz, f_yz))
    assert t_yz < max(t_xy * 1.5, t_xy + 10.0), (t_xy, t_yz)


def test_max_candidates_budget_enforced():
    # 10 coincident triangles -> C(10, 2) = 45 AABB-overlapping candidate pairs.
    tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    v = np.tile(tri, (10, 1))
    f = np.arange(30, dtype=np.int64).reshape(10, 3)

    res = dp.find_triangle_intersections(v, f, max_candidates=45)
    assert len(res) == 45

    with pytest.raises(ValueError, match="candidate budget exceeded"):
        dp.find_triangle_intersections(v, f, max_candidates=44)


def test_certify_separation_passthrough():
    p = np.array(
        [
            [0.0036311184521764517, 0.0, 0.004776502959430218],
            [0.010795872658491135, 0.008999999612569809, -0.000670174602419138],
            [0.0036311184521764517, 0.008999999612569809, 0.004776502959430218],
            [0.010795872658491135, 0.0, -0.000670174602419138],
            [0.017960626631975174, 0.0, -0.006116852164268494],
            [0.017960626631975174, 0.008999999612569809, -0.006116852164268494],
        ],
        dtype=np.float32,
    ).astype(np.float64)
    f = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    assert dp.find_triangle_intersections(p, f, certify_separation=False).tolist() == [[0, 1]]
    assert dp.find_triangle_intersections(p, f, certify_separation=True).shape == (0, 2)

