# SPDX-License-Identifier: Apache-2.0
"""Parity, float32 boundary, and non-quadratic performance tests for broadphase_budget."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

import nedo_hybrid.broadphase_budget as bb
from nedo_hybrid.broadphase_budget import (
    BroadphaseBudgetReport,
    count_broadphase_candidates,
    estimate_amd_broadphase_margin,
)


def _naive_all_pairs_reference(
    positions: np.ndarray,
    faces: np.ndarray,
    edges: np.ndarray,
    vt_filter: np.ndarray,
    ee_filter: np.ndarray,
    margin: float,
    *,
    domain_info: SimpleNamespace | None = None,
) -> BroadphaseBudgetReport:
    """Independent unoptimized float32 all-pairs oracle matching ordered_broadphase.cl."""
    x = np.ascontiguousarray(positions, dtype=np.float32)
    f = np.ascontiguousarray(faces, dtype=np.int64)
    e = np.ascontiguousarray(edges, dtype=np.int64)
    vt_excl = set(int(k) for k in np.asarray(vt_filter, dtype=np.int64).reshape(-1))
    ee_excl = set(int(k) for k in np.asarray(ee_filter, dtype=np.int64).reshape(-1))

    nf = len(f)
    ne = len(e)
    surf = np.unique(f).astype(np.int64) if nf > 0 else np.empty(0, dtype=np.int64)
    ns = len(surf)
    m = np.float32(margin)

    edge_is_cloth = np.zeros(ne, dtype=bool)
    edge_cage = np.full(ne, -1, dtype=np.int64)
    if domain_info is not None and ne > 0:
        nc_v = int(getattr(domain_info, "num_cloth_verts", 0))
        nce = int(getattr(domain_info, "num_cloth_edges", 0))
        edge_is_cloth[: min(nce, ne)] = True
        tet_cages_raw = getattr(domain_info, "tet_cage_ids", None)
        if tet_cages_raw is not None:
            tet_cages = np.asarray(tet_cages_raw, dtype=np.int64).reshape(-1)
            for ei in range(min(nce, ne), ne):
                v_local = int(e[ei, 0]) - nc_v
                if 0 <= v_local < len(tet_cages):
                    edge_cage[ei] = tet_cages[v_local]

    ee_total = 0
    ee_same_cage = 0
    ee_inter_cage = 0
    ee_cloth_cage = 0
    ee_cloth_cloth = 0
    if ne > 1:
        e_pts = x[e]
        e_lo = np.minimum(e_pts[:, 0, :], e_pts[:, 1, :])
        e_hi = np.maximum(e_pts[:, 0, :], e_pts[:, 1, :])
        for r in range(ne - 1):
            lo = e_lo[r] - m
            hi = e_hi[r] + m
            c_lo = e_lo[r + 1 :]
            c_hi = e_hi[r + 1 :]
            ov = (
                (lo[0] <= c_hi[:, 0])
                & (hi[0] >= c_lo[:, 0])
                & (lo[1] <= c_hi[:, 1])
                & (hi[1] >= c_lo[:, 1])
                & (lo[2] <= c_hi[:, 2])
                & (hi[2] >= c_lo[:, 2])
            )
            for off in np.flatnonzero(ov):
                c = r + 1 + int(off)
                if r * ne + c in ee_excl:
                    continue
                ee_total += 1
                rc = bool(edge_is_cloth[r])
                cc = bool(edge_is_cloth[c])
                if rc and cc:
                    ee_cloth_cloth += 1
                elif rc != cc:
                    ee_cloth_cage += 1
                else:
                    if edge_cage[r] == edge_cage[c] and edge_cage[r] >= 0:
                        ee_same_cage += 1
                    else:
                        ee_inter_cage += 1

    vt_total = 0
    if ns > 0 and nf > 0:
        f_pts = x[f]
        f_lo = f_pts.min(axis=1)
        f_hi = f_pts.max(axis=1)
        for v in surf:
            v_int = int(v)
            lo = x[v_int] - m
            hi = x[v_int] + m
            ov = (
                (lo[0] <= f_hi[:, 0])
                & (hi[0] >= f_lo[:, 0])
                & (lo[1] <= f_hi[:, 1])
                & (hi[1] >= f_lo[:, 1])
                & (lo[2] <= f_hi[:, 2])
                & (hi[2] >= f_lo[:, 2])
            )
            for fi in np.flatnonzero(ov):
                if v_int * nf + int(fi) not in vt_excl:
                    vt_total += 1

    return BroadphaseBudgetReport(
        vt_total=vt_total,
        ee_total=ee_total,
        ee_same_cage=ee_same_cage,
        ee_inter_cage=ee_inter_cage,
        ee_cloth_cage=ee_cloth_cage,
        ee_cloth_cloth=ee_cloth_cloth,
        num_surface_verts=ns,
        num_faces=nf,
        num_edges=ne,
        margin=float(margin),
    )


def _make_grid_3d(n: int, extent: float = 0.6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    i, j = np.indices((n + 1, n + 1))
    u = i.ravel() / n
    v = j.ravel() / n
    x = u * extent
    y = v * extent
    z = 0.05 * np.sin(2.0 * math.pi * u) * np.cos(2.0 * math.pi * v)
    pos = np.column_stack((x, y, z)).astype(np.float32)

    a = np.arange((n + 1) * (n + 1), dtype=np.int64).reshape(n + 1, n + 1)
    f1 = np.stack((a[:-1, :-1], a[1:, :-1], a[1:, 1:]), axis=-1).reshape(-1, 3)
    f2 = np.stack((a[:-1, :-1], a[1:, 1:], a[:-1, 1:]), axis=-1).reshape(-1, 3)
    faces = np.concatenate((f1, f2), axis=0)

    all_e = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0)
    edges = np.unique(np.sort(all_e, axis=1), axis=0)
    return pos, faces, edges


def _assert_reports_equal(actual: BroadphaseBudgetReport, expected: BroadphaseBudgetReport) -> None:
    assert actual.vt_total == expected.vt_total
    assert actual.ee_total == expected.ee_total
    assert actual.ee_same_cage == expected.ee_same_cage
    assert actual.ee_inter_cage == expected.ee_inter_cage
    assert actual.ee_cloth_cage == expected.ee_cloth_cage
    assert actual.ee_cloth_cloth == expected.ee_cloth_cloth
    assert actual.num_surface_verts == expected.num_surface_verts
    assert actual.num_faces == expected.num_faces
    assert actual.num_edges == expected.num_edges
    assert actual.margin == expected.margin


@pytest.mark.parametrize("seed", [0, 7, 42])
@pytest.mark.parametrize("use_exclusions", [False, True])
@pytest.mark.parametrize("axis_scale", [(1.0, 0.2, 0.05), (0.1, 2.0, 0.3), (0.05, 0.1, 3.0)])
def test_random_meshes_and_domains_match_naive_reference(seed, use_exclusions, axis_scale):
    rng = np.random.default_rng(seed)
    nv_cloth = 24
    nv_tet = 36
    nv = nv_cloth + nv_tet
    pos = (rng.uniform(-0.2, 0.2, size=(nv, 3)) * np.asarray(axis_scale)).astype(np.float32)

    faces_cloth = rng.integers(0, nv_cloth, size=(28, 3), dtype=np.int64)
    faces_tet = rng.integers(nv_cloth, nv, size=(42, 3), dtype=np.int64)
    faces = np.concatenate((faces_cloth, faces_tet), axis=0)

    e_cloth = np.unique(
        np.sort(
            np.concatenate(
                (faces_cloth[:, [0, 1]], faces_cloth[:, [1, 2]], faces_cloth[:, [2, 0]]),
                axis=0,
            ),
            axis=1,
        ),
        axis=0,
    )
    e_tet = np.unique(
        np.sort(
            np.concatenate(
                (faces_tet[:, [0, 1]], faces_tet[:, [1, 2]], faces_tet[:, [2, 0]]),
                axis=0,
            ),
            axis=1,
        ),
        axis=0,
    )
    edges = np.concatenate((e_cloth, e_tet), axis=0)
    nf, ne = len(faces), len(edges)

    if use_exclusions:
        # Include unsorted keys and duplicates to verify sorting & deduplication behavior
        vt_v = rng.integers(0, nv, size=120, dtype=np.int64)
        vt_f = rng.integers(0, nf, size=120, dtype=np.int64)
        vt_filter = vt_v * nf + vt_f
        ee_a = rng.integers(0, ne, size=200, dtype=np.int64)
        ee_b = rng.integers(0, ne, size=200, dtype=np.int64)
        ee_filter = np.minimum(ee_a, ee_b) * ne + np.maximum(ee_a, ee_b)
    else:
        vt_filter = np.empty(0, dtype=np.int64)
        ee_filter = np.empty(0, dtype=np.int64)

    tet_cage_ids = np.repeat(np.array([0, 1, 2], dtype=np.int64), nv_tet // 3)
    domain_info = SimpleNamespace(
        num_cloth_verts=nv_cloth,
        num_cloth_edges=len(e_cloth),
        tet_cage_ids=tet_cage_ids,
    )

    for margin in (0.015, 0.05):
        ref = _naive_all_pairs_reference(pos, faces, edges, vt_filter, ee_filter, margin, domain_info=domain_info)
        got = count_broadphase_candidates(pos, faces, edges, vt_filter, ee_filter, margin, domain_info=domain_info)
        _assert_reports_equal(got, ref)


def test_degenerate_coincident_triangles_and_zero_span():
    # All vertices collapsed to a single coordinate: zero span on all 3 axes.
    pos = np.full((12, 3), 0.25, dtype=np.float32)
    faces = np.arange(12, dtype=np.int64).reshape(4, 3)
    edges = np.unique(
        np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0), axis=1),
        axis=0,
    )
    domain_info = SimpleNamespace(
        num_cloth_verts=6,
        num_cloth_edges=6,
        tet_cage_ids=np.array([0, 0, 0, 1, 1, 1], dtype=np.int64),
    )

    for vt_f, ee_f in (
        (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)),
        (np.array([0, 5, 19], dtype=np.int64), np.array([1, 2, 13, 65], dtype=np.int64)),
    ):
        ref = _naive_all_pairs_reference(pos, faces, edges, vt_f, ee_f, 0.01, domain_info=domain_info)
        got = count_broadphase_candidates(pos, faces, edges, vt_f, ee_f, 0.01, domain_info=domain_info)
        _assert_reports_equal(got, ref)
        if len(vt_f) == 0:
            assert got.vt_total == 12 * 4
            assert got.ee_total == len(edges) * (len(edges) - 1) // 2


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_float32_1ulp_asymmetric_boundary_all_axes(axis):
    # Construct points at exact float32 +/- 1 ULP around base + margin to verify
    # asymmetric expansion (only row r is expanded by +/- m, column c is unexpanded).
    margin = 0.01
    m32 = np.float32(margin)
    base = np.float32(0.1)
    upper = np.float32(base + m32)
    upper_plus_1ulp = np.nextafter(upper, np.float32(np.inf))
    upper_minus_1ulp = np.nextafter(upper, np.float32(-np.inf))
    lower = np.float32(base - m32)
    lower_minus_1ulp = np.nextafter(lower, np.float32(-np.inf))
    lower_plus_1ulp = np.nextafter(lower, np.float32(np.inf))

    coords = [
        base,
        upper_minus_1ulp,
        upper,
        upper_plus_1ulp,
        lower_minus_1ulp,
        lower,
        lower_plus_1ulp,
    ]
    # Build 3 vertices per coordinate to form triangles and edges on the target axis
    pts = []
    for idx, val in enumerate(coords):
        p0 = np.zeros(3, dtype=np.float32)
        p1 = np.zeros(3, dtype=np.float32)
        p2 = np.zeros(3, dtype=np.float32)
        p0[axis] = val
        p1[axis] = val
        p2[axis] = val
        other = (axis + 1) % 3
        p1[other] = np.float32(0.0001 * (idx + 1))
        p2[(axis + 2) % 3] = np.float32(0.0001 * (idx + 1))
        pts.extend((p0, p1, p2))

    pos = np.asarray(pts, dtype=np.float32)
    faces = np.arange(len(pos), dtype=np.int64).reshape(-1, 3)
    edges = np.unique(
        np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0), axis=1),
        axis=0,
    )
    vt_f = np.empty(0, dtype=np.int64)
    ee_f = np.empty(0, dtype=np.int64)

    # Test both forward and reversed edge orderings (asymmetric float32 r < c!)
    for e_arr in (edges, edges[::-1].copy()):
        ref = _naive_all_pairs_reference(pos, faces, e_arr, vt_f, ee_f, margin)
        got = count_broadphase_candidates(pos, faces, e_arr, vt_f, ee_f, margin)
        _assert_reports_equal(got, ref)


def test_wide_interval_fallback_matches_reference(monkeypatch):
    # Force w0 > _PAIR_BATCH_CAP so the single-query chunked fallback path executes
    # for both EE and VT, with and without exclusions.
    monkeypatch.setattr(bb, "_PAIR_BATCH_CAP", 16)
    pos, faces, edges = _make_grid_3d(6, extent=0.04)
    nf, ne = len(faces), len(edges)
    rng = np.random.default_rng(123)
    vt_f = rng.integers(0, len(pos) * nf, size=80, dtype=np.int64)
    ee_f = rng.integers(0, ne * ne, size=150, dtype=np.int64)
    domain_info = SimpleNamespace(
        num_cloth_verts=20,
        num_cloth_edges=len(edges) // 2,
        tet_cage_ids=np.arange(len(pos) - 20, dtype=np.int64) % 2,
    )

    ref = _naive_all_pairs_reference(pos, faces, edges, vt_f, ee_f, 0.05, domain_info=domain_info)
    got = count_broadphase_candidates(pos, faces, edges, vt_f, ee_f, 0.05, domain_info=domain_info)
    _assert_reports_equal(got, ref)
    assert got.ee_total > 0 and got.vt_total > 0


def test_empty_meshes_and_invalid_margin_validation():
    pos = np.zeros((3, 3), dtype=np.float32)
    empty_f = np.empty((0, 3), dtype=np.int64)
    one_e = np.array([[0, 1]], dtype=np.int64)
    empty_k = np.empty(0, dtype=np.int64)

    rep = count_broadphase_candidates(pos, empty_f, one_e, empty_k, empty_k, 0.01, block_size=64)
    assert rep.vt_total == 0
    assert rep.ee_total == 0
    assert rep.num_surface_verts == 0
    assert rep.num_faces == 0
    assert rep.num_edges == 1

    for bad_margin in (0.0, -0.01, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="margin"):
            count_broadphase_candidates(pos, empty_f, one_e, empty_k, empty_k, bad_margin)


def test_margin_underflow_fails_closed_and_positive_float32_remains_valid():
    p = np.zeros((1, 3), dtype=np.float32)
    f, e = [[0, 0, 0]], [[0, 0], [0, 0]]
    # Existing host check accepted positive Python numbers subsequently packed
    # as zero; the locked OpenCL kernel explicitly rejects zero margin.
    with pytest.raises(ValueError, match="margin.*positive.*float32"):
        count_broadphase_candidates(p, f, e, [], [], 1e-50)
    with pytest.raises(ValueError, match="margin.*float32"):
        count_broadphase_candidates(p, f, e, [], [], 1e39)
    m = float(np.nextafter(np.float32(0), np.float32(1)))
    rep = count_broadphase_candidates(p, f, e, [], [], m)
    assert rep.vt_total == rep.ee_total == 1


@pytest.mark.parametrize("faces, edges", [
    ([[-1, 0, 0]], [[0, 0]]),
    ([[1, 0, 0]], [[0, 0]]),
    ([[0, 0, 0]], [[-1, 0]]),
    ([[0, 0, 0]], [[0, 1]]),
    ([[0, 0]], [[0, 0]]),
    ([[0, 0, 0]], [[0, 0, 0]]),
    ([[0.25, 0., 0.]], [[0, 0]]),
    ([[0, 0, 0]], [[0, np.nan]]),
    (np.array([[0.25, 0, 0]], dtype=object), [[0, 0]]),
    ([[0, 0, 0]], [[0, 0+1j]]),
    ([[False, False, False]], [[0, 0]]),
])
def test_invalid_topology_cannot_produce_a_trusted_budget(faces, edges):
    with pytest.raises(ValueError, match="faces|edges"):
        count_broadphase_candidates(np.zeros((1, 3)), faces, edges, [], [], 0.01)


def test_empty_and_integral_float_topologies_remain_compatible():
    a = count_broadphase_candidates([], [], [], [], [], 0.01)
    b = count_broadphase_candidates(np.empty((0, 3)), np.empty((0, 3)),
                                    np.empty((0, 2)), [], [], 0.01)
    assert a == b and a.vt_total == a.ee_total == 0
    p = np.zeros((1, 3))
    assert count_broadphase_candidates(p, [[0., 0., 0.]], [[0., 0.]], [], [], 0.01) == \
        count_broadphase_candidates(p, [[0, 0, 0]], [[0, 0]], [], [], 0.01)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_bounds_fail_closed(invalid):
    p = np.array([[0, 0, 0], [1, 2, invalid], [0, 1, 0]], dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        count_broadphase_candidates(p, [[0, 1, 2]], [[0, 1], [1, 2]], [], [], 0.01)


def test_sparse_mesh_skips_quadratic_grid(monkeypatch):
    # Count actual prefilter tiles independent of machine speed and CI load.
    pos, faces, edges = _make_grid_3d(48)
    seen = []
    orig = bb.np.nonzero

    def nonzero(a):
        if np.ndim(a) == 2:
            seen.append(a.size)
        return orig(a)

    monkeypatch.setattr(bb.np, "nonzero", nonzero)
    rep = count_broadphase_candidates(pos, faces, edges, [], [], 0.01, block_size=32)
    assert rep.vt_total > 0 and rep.ee_total > 0
    assert seen and max(seen) <= bb._PAIR_BATCH_CAP
    assert sum(seen) < 0.2 * (len(pos) * len(faces) + len(edges) ** 2)


def test_long_interval_crosses_nested_short_ones():
    # Sorting low endpoints alone would miss the long interval ending far to the right.
    rng = np.random.default_rng(19)
    lo = rng.integers(-8, 8, size=(64, 3)).astype(np.float32)
    hi = lo + rng.integers(0, 4, size=lo.shape)
    lo[0] = [-9, -9, -9]
    hi[0] = [20, 20, 20]
    for block in (1, 7, 100):
        result = list(bb._sweep_overlaps(lo, hi, lo, hi, np.arange(len(lo)), [], block))
        pairs = [(int(r), int(c)) for ri, ci in result for r, c in zip(ri, ci)]
        exact = set(zip(*np.nonzero(np.all((lo[:, None] <= hi) & (hi[:, None] >= lo), axis=2))))
        assert len(pairs) == len(set(pairs))
        assert set(pairs) == exact
