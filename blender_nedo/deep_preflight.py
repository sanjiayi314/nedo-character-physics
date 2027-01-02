# SPDX-License-Identifier: Apache-2.0
"""Deep local pre-flight auditor (v0.6.0): five gates that catch bad jobs before a GPU run.

Every check is pure NumPy (SciPy is used when importable) so it can be unit-tested and run on an
exported ``inbox/<job_id>/`` bundle without Blender. ``run_deep_preflight_scene`` is the
Blender-side adapter that samples keyframes from the live scene and feeds the same checks.

Gates
-----
1. ``estimate_gravity_sag_mm``: analytical overhang sag of every soft cage.
2. ``audit_proxy_body_divergence``: proxy surface vs. render body on non-soft vertices.
3. ``audit_pinned_base_stretch``: edge stretch / flips of the proxy triangles pinned to each cage.
4. ``audit_cloth_pin_cage_clearance``: kinematic cloth pins stabbing into a (rigidly tracked) cage.
5. ``audit_rest_intersections`` (+ ``audit_exported_job_bundle``): exact rest-pose triangle-triangle
   intersections (cloth-cloth, cloth-cage, cloth-proxy) and tet quality, matching the solver's own
   ``count_domain_intersections`` pre-DAT check.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

if __package__:
    from .safe_npz import (
        DEFAULT_JOB_MAX_BYTES,
        DEFAULT_JOB_MAX_MEMBERS,
        DEFAULT_MAX_META_JSON_BYTES,
        open_safe_npz,
    )
else:
    try:
        from nedo_hybrid.safe_npz import (
            DEFAULT_JOB_MAX_BYTES,
            DEFAULT_JOB_MAX_MEMBERS,
            DEFAULT_MAX_META_JSON_BYTES,
            open_safe_npz,
        )
    except ImportError:
        import importlib.util as _importlib_util

        _safe_npz_path = Path(__file__).resolve().with_name("safe_npz.py")
        _safe_npz_spec = _importlib_util.spec_from_file_location(
            "_blender_nedo_safe_npz_standalone", _safe_npz_path
        )
        if _safe_npz_spec is None or _safe_npz_spec.loader is None:  # pragma: no cover
            raise ImportError(f"Unable to load sibling safe_npz module from {_safe_npz_path}")
        _safe_npz_mod = _importlib_util.module_from_spec(_safe_npz_spec)
        _safe_npz_spec.loader.exec_module(_safe_npz_mod)
        DEFAULT_JOB_MAX_BYTES = _safe_npz_mod.DEFAULT_JOB_MAX_BYTES
        DEFAULT_JOB_MAX_MEMBERS = _safe_npz_mod.DEFAULT_JOB_MAX_MEMBERS
        DEFAULT_MAX_META_JSON_BYTES = _safe_npz_mod.DEFAULT_MAX_META_JSON_BYTES
        open_safe_npz = _safe_npz_mod.open_safe_npz

try:
    from scipy.spatial import cKDTree as _cKDTree
except Exception:  # pragma: no cover - Blender's bundled Python has no SciPy
    _cKDTree = None

GRAVITY_SAG_WARN_MM = 12.0
VALID_PIN_MODES = ("off", "audit", "correct", "rigid_kabsch")
VALID_ATTACHMENT_MODES = ("auto", "triangle", "rigid_kabsch")
# Only the rigid Kabsch attachment ignores per-triangle stretch/flips. "off" keeps classic triangle
# pinning, so its stretch/flip numbers are real errors.
_INFORMATIONAL_PIN_MODES = ("rigid_kabsch",)
# Above this many (points x triangles) pairs a BVH (``mathutils``, Blender only) is used when importable.
_BVH_PAIR_THRESHOLD = 50_000_000


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _knn_idx(query: np.ndarray, ref: np.ndarray, k: int) -> np.ndarray:
    """Indices (Q, k) of the k nearest rows of ``ref`` for every row of ``query``."""
    k = int(min(max(k, 1), len(ref)))
    if _cKDTree is not None:
        _d, idx = _cKDTree(ref).query(query, k=k)
        return np.asarray(idx, dtype=np.int64).reshape(len(query), k)
    out = np.empty((len(query), k), dtype=np.int64)
    # Shared local origin: |q|^2 - 2 q.r + |r|^2 cancels catastrophically at world offsets ~1e6 m.
    ref64 = np.asarray(ref, dtype=np.float64)
    q64 = np.asarray(query, dtype=np.float64)
    origin = ref64.mean(axis=0)
    ref_c = ref64 - origin
    ref_sq = np.einsum("ij,ij->i", ref_c, ref_c)
    step = max(1, int(4_000_000 // max(len(ref_c), 1)))
    for s in range(0, len(q64), step):
        q = q64[s : s + step] - origin
        d2 = np.einsum("ij,ij->i", q, q)[:, None] - 2.0 * q @ ref_c.T + ref_sq[None, :]
        out[s : s + step] = (
            np.argpartition(d2, k - 1, axis=1)[:, :k] if k < len(ref_c) else np.tile(np.arange(k), (len(q), 1))
        )
    return out



def _min_dist(query: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Distance from every query point to its nearest ``ref`` point."""
    idx = _knn_idx(query, ref, 1)[:, 0]
    return np.linalg.norm(query - ref[idx], axis=1)


def point_triangle_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Distance from paired points ``p[i]`` to triangles ``(a[i], b[i], c[i])`` (Ericson, vectorised)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    n = len(p)
    q = np.empty_like(p)
    done = np.zeros(n, bool)

    def put(mask, val):
        m = mask & ~done
        q[m] = val[m]
        done[m] = True

    put((d1 <= 0) & (d2 <= 0), a)
    put((d3 >= 0) & (d4 <= d3), b)
    put((d6 >= 0) & (d5 <= d6), c)
    with np.errstate(divide="ignore", invalid="ignore"):
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + (d1 / (d1 - d3))[:, None] * ab)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + (d2 / (d2 - d6))[:, None] * ac)
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + ((d4 - d3) / ((d4 - d3) + (d5 - d6)))[:, None] * (c - b))
        denom = 1.0 / (va + vb + vc)
        put(np.ones(n, bool), a + (vb * denom)[:, None] * ab + (vc * denom)[:, None] * ac)
    q = np.where(np.isfinite(q), q, a)
    return np.linalg.norm(p - q, axis=1)


def _reduce_pairs(
    pts: np.ndarray,
    tri: np.ndarray,
    pi: np.ndarray,
    ti: np.ndarray,
    best: np.ndarray,
    arg: np.ndarray,
    chunk: int = 1 << 20,
) -> None:
    """Update ``best``/``arg`` (running min distance / triangle id) from (point, triangle) pairs.

    ``pi`` must be non-decreasing (pairs grouped by point), which every caller guarantees.
    """
    for s in range(0, len(pi), chunk):
        pc, tc = pi[s : s + chunk], ti[s : s + chunk]
        if len(pc) == 0:
            continue
        d = point_triangle_distance(pts[pc], tri[tc, 0], tri[tc, 1], tri[tc, 2])
        starts = np.flatnonzero(np.concatenate(([True], pc[1:] != pc[:-1])))
        counts = np.diff(np.append(starts, len(pc)))
        grp_min = np.minimum.reduceat(d, starts)
        g = pc[starts]
        better = grp_min < best[g]
        if not better.any():
            continue
        hit = np.flatnonzero(d <= np.repeat(grp_min, counts))
        gid = np.repeat(np.arange(len(starts)), counts)[hit]
        first = hit[np.unique(gid, return_index=True)[1]]
        best[g[better]] = grp_min[better]
        arg[g[better]] = tc[first][better]


def _bvh_nearest(pts: np.ndarray, v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Exact nearest triangle through ``mathutils.bvhtree`` (Blender only); ``None`` if unavailable."""
    try:
        from mathutils.bvhtree import BVHTree  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        tree = BVHTree.FromPolygons([tuple(x) for x in v.tolist()], [tuple(t) for t in f.tolist()], epsilon=0.0)
        dist = np.full(len(pts), np.inf)
        tri_id = np.zeros(len(pts), dtype=np.int64)
        for i, p in enumerate(pts.tolist()):
            loc, _n, idx, d = tree.find_nearest(p)
            if loc is not None and idx is not None:
                dist[i], tri_id[i] = float(d), int(idx)
        return dist, tri_id
    except Exception:
        return None


def nearest_triangles(
    points: np.ndarray, verts: np.ndarray, faces: np.ndarray, *, k: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """Exact nearest-surface query -> ``(distance (P,), triangle_id (P,))`` for every point.

    A ``k``-nearest-centroid pre-pass only provides an upper bound. The result is then made exact
    by also testing every triangle whose bounding sphere (centroid, radius) can still beat that
    bound, so a large triangle that contains the point is found even when it is surrounded by many
    small triangles with nearer centroids. Pure NumPy (SciPy KD-tree when available; otherwise
    chunked dense matrices); ``mathutils.bvhtree`` is used for very large problems inside Blender.
    Coordinates are shifted to a local origin first to keep float64 accurate at huge world offsets.
    """
    pts0 = np.asarray(points, dtype=np.float64)
    v0 = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(pts0) == 0:
        return np.zeros(0), np.zeros(0, dtype=np.int64)
    if len(f) == 0:
        raise ValueError("faces is empty.")
    origin = v0.mean(axis=0)
    pts, v = pts0 - origin, v0 - origin
    if len(pts) * len(f) > _BVH_PAIR_THRESHOLD:
        res = _bvh_nearest(pts, v, f)
        if res is not None:
            return res
    tri = v[f]
    cent = tri.mean(axis=1)
    rad = np.linalg.norm(tri - cent[:, None, :], axis=2).max(axis=1)
    n_p, n_f = len(pts), len(f)

    # 1. upper bound from the k nearest centroids
    kk = int(min(k, n_f))
    cand = _knn_idx(pts, cent, kk)
    best = np.full(n_p, np.inf)
    arg = np.zeros(n_p, dtype=np.int64)
    for j in range(kk):
        t = cand[:, j]
        d = point_triangle_distance(pts, tri[t, 0], tri[t, 1], tri[t, 2])
        better = d < best
        best[better], arg[better] = d[better], t[better]

    # 2. exactness: every triangle with |p - centroid| - radius < best may still be closer
    extent = float(max(np.ptp(v, axis=0).max(), np.ptp(pts, axis=0).max(), 1.0e-12))
    slack = 1.0e-7 * extent + 1.0e-12

    def _prune_and_reduce(pi: np.ndarray, ti: np.ndarray) -> None:
        dc = np.linalg.norm(pts[pi] - cent[ti], axis=1)
        keep = (dc - rad[ti]) < (best[pi] + slack)
        _reduce_pairs(pts, tri, pi[keep], ti[keep], best, arg)

    if _cKDTree is not None:
        r_cut = max(4.0 * float(np.median(rad)), 1.0e-12)
        small = np.flatnonzero(rad <= r_cut)
        large = np.flatnonzero(rad > r_cut)
        if len(small):
            tree = _cKDTree(cent[small])
            block = 4096
            for s in range(0, n_p, block):
                sl = slice(s, min(n_p, s + block))
                lists = tree.query_ball_point(pts[sl], best[sl] + r_cut + slack)
                lens = np.fromiter((len(x) for x in lists), dtype=np.int64, count=len(lists))
                if lens.sum() == 0:
                    continue
                flat = np.fromiter((i for x in lists for i in x), dtype=np.int64, count=int(lens.sum()))
                pi = np.repeat(np.arange(sl.start, sl.stop), lens)
                _prune_and_reduce(pi, small[flat])
        if len(large):
            step = max(1, int(2_000_000 // len(large)))
            for s in range(0, n_p, step):
                idx = np.arange(s, min(n_p, s + step))
                _prune_and_reduce(np.repeat(idx, len(large)), np.tile(large, len(idx)))
    else:
        cent_sq = np.einsum("ij,ij->i", cent, cent)
        step = max(1, int(2_000_000 // n_f))
        for s in range(0, n_p, step):
            q = pts[s : s + step]
            d2 = np.einsum("ij,ij->i", q, q)[:, None] - 2.0 * q @ cent.T + cent_sq[None, :]
            dc = np.sqrt(np.maximum(d2, 0.0))
            mask = (dc - rad[None, :]) < (best[s : s + step, None] + 100.0 * slack)
            pi_l, ti = np.nonzero(mask)
            _reduce_pairs(pts, tri, pi_l + s, ti, best, arg)
    return best, arg


def points_to_surface_distance(points: np.ndarray, verts: np.ndarray, faces: np.ndarray, *, k: int = 16) -> np.ndarray:
    """Exact distance from ``points`` to the triangle surface (see :func:`nearest_triangles`)."""
    return nearest_triangles(points, verts, faces, k=k)[0]



_WINDING_BVH_PAIR_THRESHOLD = 50_000
_WINDING_BVH_MIN_TRIS = 32
_WINDING_EXACT_PAIR_CHUNK = 131_072


def _solid_angle_exact_pairs(
    q: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> np.ndarray:
    """Exact Van Oosterom & Strackee solid angle sum for (Q, 3) points vs (F, 3) triangles."""
    q3 = q[:, None, :]
    ra, rb, rc = a[None] - q3, b[None] - q3, c[None] - q3
    la, lb, lc = (np.linalg.norm(r, axis=2) for r in (ra, rb, rc))
    num = np.einsum("pfi,pfi->pf", ra, np.cross(rb, rc))
    den = (
        la * lb * lc
        + np.einsum("pfi,pfi->pf", ra, rb) * lc
        + np.einsum("pfi,pfi->pf", rb, rc) * la
        + np.einsum("pfi,pfi->pf", rc, ra) * lb
    )
    return 2.0 * np.arctan2(num, den).sum(axis=1)


def _winding_bruteforce(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, *, chunk: int = 2_000_000
) -> np.ndarray:
    out = np.zeros(len(p), dtype=np.float64)
    if len(p) == 0 or len(a) == 0:
        return out
    pair_budget = min(int(chunk), _WINDING_EXACT_PAIR_CHUNK) if chunk > 0 else _WINDING_EXACT_PAIR_CHUNK
    step = max(1, pair_budget // len(a))
    for s in range(0, len(p), step):
        out[s : s + step] = _solid_angle_exact_pairs(p[s : s + step], a, b, c)
    return out


class WindingIndex:
    """Standalone pure-NumPy hierarchical multipole AABB-BVH for O(Q log F) winding queries."""

    __slots__ = (
        "leaf_size",
        "beta",
        "n_tris",
        "a",
        "b",
        "c",
        "left",
        "right",
        "leaf_start",
        "leaf_end",
        "node_center",
        "node_r2",
        "node_dipole",
        "node_quad_trace",
        "node_q6",
        "node_h_vec",
        "node_h10",
    )

    def __init__(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        *,
        leaf_size: int = 16,
        beta: float = 3.0,
    ) -> None:
        v = np.asarray(verts, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int64)
        self.leaf_size = max(1, int(leaf_size))
        self.beta = float(beta)
        n_tris = len(f)
        self.n_tris = n_tris

        if n_tris == 0 or len(v) == 0:
            self.n_tris = 0
            self.a = np.empty((0, 3), dtype=np.float64)
            self.b = np.empty((0, 3), dtype=np.float64)
            self.c = np.empty((0, 3), dtype=np.float64)
            self.left = np.empty(0, dtype=np.int64)
            self.right = np.empty(0, dtype=np.int64)
            self.leaf_start = np.empty(0, dtype=np.int64)
            self.leaf_end = np.empty(0, dtype=np.int64)
            self.node_center = np.empty((0, 3), dtype=np.float64)
            self.node_r2 = np.empty(0, dtype=np.float64)
            self.node_dipole = np.empty((0, 3), dtype=np.float64)
            self.node_quad_trace = np.empty(0, dtype=np.float64)
            self.node_q6 = np.empty((0, 6), dtype=np.float64)
            self.node_h_vec = np.empty((0, 3), dtype=np.float64)
            self.node_h10 = np.empty((0, 10), dtype=np.float64)
            return

        a_arr, b_arr, c_arr = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        centroids = (a_arr + b_arr + c_arr) * (1.0 / 3.0)
        order = np.arange(n_tris, dtype=np.int64)
        left_list: list[int] = []
        right_list: list[int] = []
        leaf_start_list: list[int] = []
        leaf_end_list: list[int] = []

        def build(start: int, end: int) -> int:
            node_id = len(left_list)
            left_list.append(-1)
            right_list.append(-1)
            leaf_start_list.append(start)
            leaf_end_list.append(end)

            count = end - start
            if count <= self.leaf_size:
                return node_id

            idx = order[start:end]
            c_sub = centroids[idx]
            span = c_sub.max(axis=0) - c_sub.min(axis=0)
            axis = int(np.argmax(span))
            if span[axis] <= 1e-18:
                return node_id

            mid_offset = count // 2
            part = np.argpartition(c_sub[:, axis], mid_offset)
            order[start:end] = idx[part]
            mid = start + mid_offset

            left_list[node_id] = build(start, mid)
            right_list[node_id] = build(mid, end)
            leaf_start_list[node_id] = -1
            leaf_end_list[node_id] = -1
            return node_id

        build(0, n_tris)
        n_nodes = len(left_list)
        self.left = np.asarray(left_list, dtype=np.int64)
        self.right = np.asarray(right_list, dtype=np.int64)
        self.leaf_start = np.asarray(leaf_start_list, dtype=np.int64)
        self.leaf_end = np.asarray(leaf_end_list, dtype=np.int64)

        ord_a = np.ascontiguousarray(a_arr[order], dtype=np.float64)
        ord_b = np.ascontiguousarray(b_arr[order], dtype=np.float64)
        ord_c = np.ascontiguousarray(c_arr[order], dtype=np.float64)
        self.a = ord_a
        self.b = ord_b
        self.c = ord_c

        tri_min = np.minimum(np.minimum(ord_a, ord_b), ord_c)
        tri_max = np.maximum(np.maximum(ord_a, ord_b), ord_c)
        tri_cent = (ord_a + ord_b + ord_c) * (1.0 / 3.0)
        tri_dipole = 0.5 * np.cross(ord_b - ord_a, ord_c - ord_a)
        tri_area = np.linalg.norm(tri_dipole, axis=1)

        t_da = ord_a - tri_cent
        t_db = ord_b - tri_cent
        t_dc = ord_c - tri_cent
        tri_cov = (
            t_da[:, :, None] * t_da[:, None, :]
            + t_db[:, :, None] * t_db[:, None, :]
            + t_dc[:, :, None] * t_dc[:, None, :]
        ) * (1.0 / 12.0)

        node_min = np.empty((n_nodes, 3), dtype=np.float64)
        node_max = np.empty((n_nodes, 3), dtype=np.float64)
        node_center = np.empty((n_nodes, 3), dtype=np.float64)
        node_radius = np.empty(n_nodes, dtype=np.float64)
        node_area = np.empty(n_nodes, dtype=np.float64)
        node_dipole = np.empty((n_nodes, 3), dtype=np.float64)
        node_quad = np.empty((n_nodes, 3, 3), dtype=np.float64)
        node_h = np.empty((n_nodes, 3, 3, 3), dtype=np.float64)

        for node in range(n_nodes - 1, -1, -1):
            s = int(self.leaf_start[node])
            if s >= 0:
                e = int(self.leaf_end[node])
                bmin = tri_min[s:e].min(axis=0)
                bmax = tri_max[s:e].max(axis=0)
                node_min[node] = bmin
                node_max[node] = bmax

                areas = tri_area[s:e]
                area_sum = float(areas.sum())
                node_area[node] = area_sum
                dip = tri_dipole[s:e]
                node_dipole[node] = dip.sum(axis=0)

                cents = tri_cent[s:e]
                if area_sum > 1e-30:
                    center = (areas[:, None] * cents).sum(axis=0) / area_sum
                else:
                    center = 0.5 * (bmin + bmax)
                node_center[node] = center

                dc = cents - center
                node_quad[node] = dc.T @ dip
                cov_shift = dc[:, :, None] * dc[:, None, :] + tri_cov[s:e]
                node_h[node] = np.einsum("tij,tk->ijk", cov_shift, dip)

                da = ord_a[s:e] - center
                db = ord_b[s:e] - center
                dcv = ord_c[s:e] - center
                r2 = max(
                    float(np.einsum("ij,ij->i", da, da).max()),
                    float(np.einsum("ij,ij->i", db, db).max()),
                    float(np.einsum("ij,ij->i", dcv, dcv).max()),
                )
                node_radius[node] = float(np.sqrt(max(r2, 0.0)))
            else:
                lc = int(self.left[node])
                rc = int(self.right[node])
                bmin = np.minimum(node_min[lc], node_min[rc])
                bmax = np.maximum(node_max[lc], node_max[rc])
                node_min[node] = bmin
                node_max[node] = bmax

                a_l = float(node_area[lc])
                a_r = float(node_area[rc])
                area_sum = a_l + a_r
                node_area[node] = area_sum

                m_l = node_dipole[lc]
                m_r = node_dipole[rc]
                node_dipole[node] = m_l + m_r

                c_l = node_center[lc]
                c_r = node_center[rc]
                if area_sum > 1e-30:
                    center = (a_l * c_l + a_r * c_r) / area_sum
                else:
                    center = 0.5 * (bmin + bmax)
                node_center[node] = center

                dl = c_l - center
                dr = c_r - center
                q_l = node_quad[lc]
                q_r = node_quad[rc]
                node_quad[node] = q_l + np.outer(dl, m_l) + q_r + np.outer(dr, m_r)
                node_h[node] = (
                    node_h[lc]
                    + dl[:, None, None] * q_l[None, :, :]
                    + dl[None, :, None] * q_l[:, None, :]
                    + (dl[:, None] * dl[None, :])[:, :, None] * m_l[None, None, :]
                    + node_h[rc]
                    + dr[:, None, None] * q_r[None, :, :]
                    + dr[None, :, None] * q_r[:, None, :]
                    + (dr[:, None] * dr[None, :])[:, :, None] * m_r[None, None, :]
                )

                r_sphere = max(
                    float(node_radius[lc]) + float(np.linalg.norm(dl)),
                    float(node_radius[rc]) + float(np.linalg.norm(dr)),
                )
                box_ext = np.maximum(center - bmin, bmax - center)
                r_box = float(np.linalg.norm(box_ext))
                node_radius[node] = min(r_sphere, r_box)

        self.node_center = node_center
        self.node_r2 = node_radius * node_radius
        self.node_dipole = node_dipole
        self.node_quad_trace = np.trace(node_quad, axis1=1, axis2=2)

        q6 = np.empty((n_nodes, 6), dtype=np.float64)
        q6[:, 0] = node_quad[:, 0, 0]
        q6[:, 1] = node_quad[:, 1, 1]
        q6[:, 2] = node_quad[:, 2, 2]
        q6[:, 3] = node_quad[:, 0, 1] + node_quad[:, 1, 0]
        q6[:, 4] = node_quad[:, 0, 2] + node_quad[:, 2, 0]
        q6[:, 5] = node_quad[:, 1, 2] + node_quad[:, 2, 1]
        self.node_q6 = q6

        self.node_h_vec = (
            2.0 * np.einsum("nikk->ni", node_h) + np.einsum("niik->nk", node_h)
        )

        h10 = np.empty((n_nodes, 10), dtype=np.float64)
        h10[:, 0] = node_h[:, 0, 0, 0]
        h10[:, 1] = node_h[:, 1, 1, 1]
        h10[:, 2] = node_h[:, 2, 2, 2]
        h10[:, 3] = node_h[:, 0, 0, 1] + node_h[:, 0, 1, 0] + node_h[:, 1, 0, 0]
        h10[:, 4] = node_h[:, 0, 0, 2] + node_h[:, 0, 2, 0] + node_h[:, 2, 0, 0]
        h10[:, 5] = node_h[:, 0, 1, 1] + node_h[:, 1, 0, 1] + node_h[:, 1, 1, 0]
        h10[:, 6] = node_h[:, 1, 1, 2] + node_h[:, 1, 2, 1] + node_h[:, 2, 1, 1]
        h10[:, 7] = node_h[:, 0, 2, 2] + node_h[:, 2, 0, 2] + node_h[:, 2, 2, 0]
        h10[:, 8] = node_h[:, 1, 2, 2] + node_h[:, 2, 1, 2] + node_h[:, 2, 2, 1]
        h10[:, 9] = (
            node_h[:, 0, 1, 2] + node_h[:, 0, 2, 1] + node_h[:, 1, 0, 2]
            + node_h[:, 1, 2, 0] + node_h[:, 2, 0, 1] + node_h[:, 2, 1, 0]
        )
        self.node_h10 = h10

    def winding(
        self,
        points: np.ndarray,
        *,
        chunk: int = 2_000_000,
        beta: float | None = None,
        batch_size: int = 4096,
    ) -> np.ndarray:
        """Compute generalized solid-angle winding numbers for ``points`` (shape ``(Q, 3)``)."""
        pts = np.asarray(points, dtype=np.float64)
        n_pts = len(pts)
        out = np.zeros(n_pts, dtype=np.float64)
        if n_pts == 0 or self.n_tris == 0:
            return out

        pair_budget = min(int(chunk), _WINDING_EXACT_PAIR_CHUNK) if chunk > 0 else _WINDING_EXACT_PAIR_CHUNK
        use_beta = self.beta if beta is None else float(beta)
        beta2 = use_beta * use_beta

        node_center = self.node_center
        node_r2 = self.node_r2
        node_dipole = self.node_dipole
        node_quad_trace = self.node_quad_trace
        node_q6 = self.node_q6
        node_h_vec = self.node_h_vec
        node_h10 = self.node_h10
        left = self.left
        right = self.right
        leaf_start = self.leaf_start
        leaf_end = self.leaf_end
        a = self.a
        b = self.b
        c = self.c

        b_step = max(1, int(batch_size))
        for b0 in range(0, n_pts, b_step):
            b1 = min(n_pts, b0 + b_step)
            q_batch = pts[b0:b1]
            w_batch = out[b0:b1]
            stack: list[tuple[int, np.ndarray]] = [
                (0, np.arange(b1 - b0, dtype=np.int64))
            ]

            while stack:
                node, q_ids = stack.pop()
                if len(q_ids) == 0:
                    continue

                v = node_center[node] - q_batch[q_ids]
                d2 = np.einsum("ij,ij->i", v, v)
                thresh = max(beta2 * float(node_r2[node]), 1e-30)
                far = d2 > thresh

                if np.any(far):
                    f_ids = q_ids[far]
                    vf = v[far]
                    d2f = d2[far]
                    inv_d2 = 1.0 / d2f
                    inv_d3 = np.sqrt(inv_d2) * inv_d2
                    inv_d5 = inv_d3 * inv_d2
                    inv_d7 = inv_d5 * inv_d2

                    vx = vf[:, 0]
                    vy = vf[:, 1]
                    vz = vf[:, 2]
                    vx2 = vx * vx
                    vy2 = vy * vy
                    vz2 = vz * vz

                    m = node_dipole[node]
                    q6 = node_q6[node]
                    hv = node_h_vec[node]
                    h10 = node_h10[node]

                    v_dot_m = vx * m[0] + vy * m[1] + vz * m[2]
                    v_q_v = (
                        q6[0] * vx2 + q6[1] * vy2 + q6[2] * vz2
                        + q6[3] * vx * vy + q6[4] * vx * vz + q6[5] * vy * vz
                    )
                    v_dot_h = vx * hv[0] + vy * hv[1] + vz * hv[2]
                    h_cubic = (
                        h10[0] * vx2 * vx + h10[1] * vy2 * vy + h10[2] * vz2 * vz
                        + h10[3] * vx2 * vy + h10[4] * vx2 * vz
                        + h10[5] * vx * vy2 + h10[6] * vy2 * vz
                        + h10[7] * vx * vz2 + h10[8] * vy * vz2
                        + h10[9] * vx * vy * vz
                    )
                    approx = (
                        (v_dot_m + float(node_quad_trace[node])) * inv_d3
                        - (3.0 * v_q_v + 1.5 * v_dot_h) * inv_d5
                        + 7.5 * h_cubic * inv_d7
                    )
                    w_batch[f_ids] += approx

                near_ids = q_ids[~far]
                if len(near_ids) == 0:
                    continue

                s = int(leaf_start[node])
                if s >= 0:
                    e = int(leaf_end[node])
                    n_tri = e - s
                    la = a[s:e]
                    lb = b[s:e]
                    lc = c[s:e]
                    step = max(1, pair_budget // max(n_tri, 1))
                    if len(near_ids) <= step:
                        w_batch[near_ids] += _solid_angle_exact_pairs(
                            q_batch[near_ids], la, lb, lc
                        )
                    else:
                        for st in range(0, len(near_ids), step):
                            sub = near_ids[st : st + step]
                            w_batch[sub] += _solid_angle_exact_pairs(
                                q_batch[sub], la, lb, lc
                            )
                else:
                    stack.append((int(right[node]), near_ids))
                    stack.append((int(left[node]), near_ids))

        return out

    def inside(self, points: np.ndarray, *, chunk: int = 2_000_000) -> np.ndarray:
        """Boolean inside test (> 0.5 normalized winding => inside)."""
        return np.abs(self.winding(points, chunk=chunk)) > (2.0 * np.pi)


def winding_inside(
    points: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    chunk: int = 2_000_000,
    index: WindingIndex | None = None,
) -> np.ndarray:
    """Inside test for a closed triangle mesh via the generalised winding number (> 0.5 => inside)."""
    if index is not None:
        return index.inside(points, chunk=chunk)
    p = np.asarray(points, dtype=np.float64)
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    out = np.zeros(len(p), dtype=bool)
    if len(p) == 0 or len(f) == 0:
        return out
    if len(f) <= _WINDING_BVH_MIN_TRIS or len(p) * len(f) < _WINDING_BVH_PAIR_THRESHOLD:
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        return np.abs(_winding_bruteforce(p, a, b, c, chunk=chunk)) > (2.0 * np.pi)
    return WindingIndex(v, f).inside(p, chunk=chunk)


def kabsch(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rigid fit ``dst ~= (src - c_src) @ R.T + c_dst`` -> ``(R, c_src, c_dst)``."""
    s = np.asarray(src, dtype=np.float64)
    d = np.asarray(dst, dtype=np.float64)
    c_s, c_d = s.mean(axis=0), d.mean(axis=0)
    if len(s) < 3:
        return np.eye(3), c_s, c_d
    u, _sv, vt = np.linalg.svd((s - c_s).T @ (d - c_d))
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0.0:
        vt[-1] *= -1.0
        rot = vt.T @ u.T
    return rot, c_s, c_d


def _sample_indices(n: int, max_samples: int) -> np.ndarray:
    """Evenly spaced frame indices that always include the first and last frame."""
    if n <= max_samples:
        return np.arange(n)
    return np.unique(np.round(np.linspace(0, n - 1, int(max_samples))).astype(int))


def _check_frames(arr: Any, name: str) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"{name} must have shape (T, N, 3), got {a.shape}.")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN/Inf.")
    return a


# ---------------------------------------------------------------------------
# Gate 1: gravity sag
# ---------------------------------------------------------------------------


def estimate_gravity_sag_mm(
    bbox_depth_m: float,
    young_modulus_pa: float,
    density_kg_m3: float,
    gravity_scale: float = 1.0,
    gravity: float = 9.81,
) -> float:
    """Analytical overhang sag ``0.5 * rho * g * s * L^2 / E`` in millimetres."""
    for name, val in (("bbox_depth_m", bbox_depth_m), ("density_kg_m3", density_kg_m3),
                      ("gravity_scale", gravity_scale), ("gravity", gravity)):
        if not np.isfinite(val) or val < 0:
            raise ValueError(f"{name} must be finite and non-negative, got {val!r}.")
    if not np.isfinite(young_modulus_pa) or young_modulus_pa <= 0:
        raise ValueError(f"young_modulus_pa must be finite and positive, got {young_modulus_pa!r}.")
    return float(0.5 * density_kg_m3 * gravity * gravity_scale * float(bbox_depth_m) ** 2 / young_modulus_pa * 1000.0)


def gravity_sag_warning(
    name: str,
    bbox_depth_m: float,
    young_modulus_pa: float,
    density_kg_m3: float,
    gravity_scale: float = 1.0,
    gravity: float = 9.81,
    *,
    warn_mm: float = GRAVITY_SAG_WARN_MM,
) -> tuple[float, str | None]:
    """Return ``(sag_mm, warning_or_None)``; the warning gives the gravity_scale that would be safe."""
    sag = estimate_gravity_sag_mm(bbox_depth_m, young_modulus_pa, density_kg_m3, gravity_scale, gravity)
    if sag <= warn_mm:
        return sag, None
    safe_scale = gravity_scale * warn_mm / sag
    needed_kpa = young_modulus_pa * sag / warn_mm / 1000.0
    # Round down so the suggested scale never lands above the safe value; never forced below it.
    suggested = max(0.0, min(1.0, math.floor(safe_scale * 100.0 + 1.0e-9) / 100.0))
    return sag, (
        f"Soft cage '{name}' is estimated to sag {sag:.1f} mm under gravity (> {warn_mm:.0f} mm; "
        f"depth {bbox_depth_m * 1000:.0f} mm, E={young_modulus_pa / 1000:.1f} kPa). "
        f"Set gravity_scale <= {suggested:.2f} or raise stiffness to >= {needed_kpa:.1f} kPa."
    )


# ---------------------------------------------------------------------------
# Gate 2: proxy vs body divergence
# ---------------------------------------------------------------------------


def audit_proxy_body_divergence(
    body_frames: np.ndarray,
    proxy_frames: np.ndarray,
    proxy_faces: np.ndarray,
    non_soft_mask: np.ndarray,
    *,
    warn_mm: float = 3.5,
    error_mm: float = 15.0,
    max_samples: int = 8,
    rest_inside_mask: np.ndarray | None = None,
    near_soft_mask: np.ndarray | None = None,
    interior_depth_mm: float = 6.0,
) -> dict:
    """Distance of non-soft render-body vertices to the proxy surface over sampled keyframes.

    Default mode (``rest_inside_mask=None`` and ``near_soft_mask=None``): ``level`` is ``"error"``
    when the max distance exceeds ``error_mm``, ``"warn"`` when the p95 or p99 distance exceeds
    ``warn_mm`` and ``"ok"`` otherwise.

    Real-character mode (when ``rest_inside_mask`` is supplied by ``run_deep_preflight_scene``):
    - Interior body cavities (mouth interior, tongue, teeth, eyeballs, inner pelvic cavities) that
      lie strictly inside the watertight outer proxy by ``> interior_depth_mm`` at frame 0 are
      excluded *only* when the overall median rest distance is ``<= interior_depth_mm`` (so a
      grossly shifted or mis-scaled proxy is never masked).
    - Dynamic animation drift ``|d(v, t) - d(v, 0)|``, near-soft rest spillover (e.g. sternum /
      thigh-rim recess dent), and whole-body ``p95`` are each enforced against ``error_mm``; thin
      voxel-eroded extremities far from soft regions (with zero motion drift) downgrade to ``"warn"``
      instead of falsely reporting that the proxy failed to follow body motion.
    """
    body = _check_frames(body_frames, "body_frames")
    proxy = _check_frames(proxy_frames, "proxy_frames")
    faces = np.asarray(proxy_faces)
    mask = np.asarray(non_soft_mask, dtype=bool)
    if body.shape[0] != proxy.shape[0]:
        raise ValueError("body_frames and proxy_frames must have the same number of frames.")
    if mask.shape != (body.shape[1],):
        raise ValueError(f"non_soft_mask must have shape ({body.shape[1]},), got {mask.shape}.")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"proxy_faces must be (F, 3), got {faces.shape}.")
    if not mask.any():
        return {"ok": True, "level": "ok", "skipped": True, "p95_mm": 0.0, "p99_mm": 0.0, "max_mm": 0.0,
                "frames_sampled": [], "per_frame": [], "message": "No non-soft vertices to compare."}

    n_masked = int(mask.sum())
    inside_arr: np.ndarray | None = None
    if rest_inside_mask is not None:
        inside_arr = np.asarray(rest_inside_mask, dtype=bool)
        if inside_arr.shape != (n_masked,):
            raise ValueError(f"rest_inside_mask must have shape ({n_masked},), got {inside_arr.shape}.")
    near_arr: np.ndarray | None = None
    if near_soft_mask is not None:
        near_arr = np.asarray(near_soft_mask, dtype=bool)
        if near_arr.shape != (n_masked,):
            raise ValueError(f"near_soft_mask must have shape ({n_masked},), got {near_arr.shape}.")

    frames = _sample_indices(body.shape[0], max_samples)
    per_frame_raw: list[tuple[int, np.ndarray]] = []
    for t in frames:
        d = points_to_surface_distance(body[t][mask], proxy[t], faces) * 1000.0
        per_frame_raw.append((int(t), d))

    d0_all = per_frame_raw[0][1]
    keep = np.ones(n_masked, dtype=bool)
    interior_excluded = 0
    if inside_arr is not None and len(d0_all) > 0 and float(np.median(d0_all)) <= float(interior_depth_mm):
        excl = inside_arr & (d0_all > float(interior_depth_mm))
        if excl.any() and (~excl).any():
            keep = ~excl
            interior_excluded = int(excl.sum())

    d0 = d0_all[keep]
    near_kept = near_arr[keep] if near_arr is not None else None
    per_frame = []
    motion_p95 = 0.0
    motion_max = 0.0
    worst_motion_frame = int(frames[0])
    near_max = 0.0
    for t, d_all in per_frame_raw:
        d = d_all[keep]
        drift = np.abs(d - d0)
        dp95 = float(np.percentile(drift, 95))
        dmx = float(drift.max())
        if dp95 > motion_p95:
            motion_p95 = dp95
        if dmx > motion_max:
            motion_max = dmx
            worst_motion_frame = int(t)
        if near_kept is not None and near_kept.any():
            nmx = float(d[near_kept].max())
            if nmx > near_max:
                near_max = nmx
        per_frame.append({"frame": int(t), "p95_mm": float(np.percentile(d, 95)),
                          "p99_mm": float(np.percentile(d, 99)), "max_mm": float(d.max()),
                          "motion_drift_max_mm": dmx})

    p95 = max(f["p95_mm"] for f in per_frame)
    p99 = max(f["p99_mm"] for f in per_frame)
    mx = max(f["max_mm"] for f in per_frame)
    worst = max(per_frame, key=lambda f: f["max_mm"])["frame"]

    if inside_arr is not None or near_arr is not None:
        has_near = near_kept is not None and bool(near_kept.any())
        motion_err = motion_max > error_mm
        near_err = has_near and (near_max > error_mm)
        global_err = p95 > error_mm
        if motion_err or near_err or global_err:
            level = "error"
        elif (motion_p95 > warn_mm) or (p95 > warn_mm) or (has_near and near_max > warn_mm):
            level = "warn"
        else:
            level = "ok"
        if level == "error":
            if motion_err:
                msg = (
                    f"Proxy vs non-soft body divergence during motion: drift max={motion_max:.2f} mm "
                    f"(p95={motion_p95:.2f} mm, worst at sampled frame {worst_motion_frame}); "
                    f"surface p95={p95:.2f} mm, max={mx:.2f} mm; limits warn>{warn_mm} mm, error>{error_mm} mm."
                )
            elif near_err:
                msg = (
                    f"Proxy vs non-soft body divergence near soft region: near_max={near_max:.2f} mm, "
                    f"p95={p95:.2f} mm, max={mx:.2f} mm (worst at sampled frame {worst}); "
                    f"limits warn>{warn_mm} mm, error>{error_mm} mm."
                )
            else:
                msg = (
                    f"Proxy vs non-soft body divergence p95={p95:.2f} mm, p99={p99:.2f} mm, max={mx:.2f} mm "
                    f"(worst at sampled frame {worst}); limits warn>{warn_mm} mm, error>{error_mm} mm."
                )
        else:
            excl_note = f", {interior_excluded} interior cavity vert(s) excluded" if interior_excluded > 0 else ""
            msg = (
                f"Proxy rest-pose voxel fit p95={p95:.2f} mm, p99={p99:.2f} mm, max={mx:.2f} mm "
                f"(motion drift max={motion_max:.2f} mm{excl_note}); limits warn>{warn_mm} mm, error>{error_mm} mm."
            )
    else:
        level = "error" if mx > error_mm else ("warn" if max(p95, p99) > warn_mm else "ok")
        msg = (f"Proxy vs non-soft body divergence p95={p95:.2f} mm, p99={p99:.2f} mm, max={mx:.2f} mm "
               f"(worst at sampled frame {worst}); limits warn>{warn_mm} mm, error>{error_mm} mm.")

    return {"ok": level != "error", "level": level, "skipped": False, "p95_mm": p95, "p99_mm": p99,
            "max_mm": mx, "motion_drift_p95_mm": motion_p95, "motion_drift_max_mm": motion_max,
            "near_soft_max_mm": near_max, "interior_excluded_count": interior_excluded,
            "worst_frame": int(worst), "frames_sampled": [int(t) for t in frames],
            "per_frame": per_frame, "message": msg}


def encode_coverage_mask(mask: np.ndarray) -> str:
    """Pack a per-body-vertex boolean mask into a compact base64 string (custom-property friendly)."""
    return base64.b64encode(np.packbits(np.asarray(mask, dtype=bool)).tobytes()).decode("ascii")


def decode_coverage_mask(encoded: Any, n_verts: int) -> np.ndarray | None:
    """Inverse of :func:`encode_coverage_mask`; ``None`` when missing, malformed or too short."""
    if not isinstance(encoded, str) or not encoded:
        return None
    try:
        raw = np.frombuffer(base64.b64decode(encoded.encode("ascii"), validate=True), dtype=np.uint8)
    except Exception:
        return None
    if len(raw) * 8 < int(n_verts):
        return None
    return np.unpackbits(raw)[: int(n_verts)].astype(bool)


def resolve_non_soft_audit_mask(
    body_rest: np.ndarray,
    soft_weights: np.ndarray,
    *,
    proxy_rest: np.ndarray | None = None,
    collider_scope: str = "FULL_BODY",
    covered_mask: np.ndarray | None = None,
    soft_margin_m: float = 0.006,
    soft_threshold: float = 1.0e-4,
    aabb_margin_m: float = 0.015,
) -> np.ndarray:
    """Body vertices that Gate 2 compares against the proxy (non-soft, and inside the collider scope).

    Non-soft means ``soft_weights <= soft_threshold`` and farther than ``soft_margin_m`` from any
    soft-weighted vertex. A proxy cropped by ``collider_scope`` (``TORSO_AND_ARMS``, ``HEIGHT_RANGE``,
    ...) does not model the cropped-away anatomy, so those body vertices are not auditable. The
    covered region is, in order of preference, the exact ``covered_mask`` recorded when the proxy
    was built, or (fallback, scope != ``FULL_BODY``) the rest-pose AABB of the proxy grown by
    ``aabb_margin_m``. Vertices inside the covered region are never dropped, so an 18-25 mm
    ``MONOTONIC_REMESH`` spill-over on the sternum or a thigh rim is still reported.
    """
    body = np.asarray(body_rest, dtype=np.float64)
    w = np.asarray(soft_weights, dtype=np.float64)
    if w.shape != (len(body),):
        raise ValueError(f"soft_weights must have shape ({len(body)},), got {w.shape}.")
    mask = w <= float(soft_threshold)
    soft_pts = body[~mask]
    if len(soft_pts) and mask.any():
        mask &= _min_dist(body, soft_pts) > float(soft_margin_m)
    scope = str(collider_scope or "FULL_BODY").upper()
    if covered_mask is not None:
        cov = np.asarray(covered_mask, dtype=bool)
        if cov.shape != mask.shape:
            raise ValueError(f"covered_mask must have shape {mask.shape}, got {cov.shape}.")
        mask &= cov
    elif scope != "FULL_BODY" and proxy_rest is not None and len(proxy_rest):
        pr = np.asarray(proxy_rest, dtype=np.float64)
        lo, hi = pr.min(axis=0) - float(aabb_margin_m), pr.max(axis=0) + float(aabb_margin_m)
        mask &= np.all((body >= lo) & (body <= hi), axis=1)
    return mask


# ---------------------------------------------------------------------------
# Gate 3: pinned base triangle stretch
# ---------------------------------------------------------------------------


def resolve_attachment_mode(cage_mode: Any, global_pin_mode: Any) -> str:
    """Effective attachment of one cage: ``"rigid_kabsch"`` or ``"triangle"``.

    A cage ``"rigid_kabsch"`` is rigid; a cage ``"auto"`` follows the global ``pin_mode``
    (rigid only for ``"rigid_kabsch"``); an explicit cage ``"triangle"`` stays triangle even when
    the global mode is ``"rigid_kabsch"`` (same rule as ``nedo_hybrid.dynamic_pins``).
    """
    cm = str(cage_mode if cage_mode not in (None, "") else "auto").strip().lower()
    gm = str(global_pin_mode if global_pin_mode not in (None, "") else "off").strip().lower()
    if cm not in VALID_ATTACHMENT_MODES:
        raise ValueError(f"pin_attachment_mode must be one of {VALID_ATTACHMENT_MODES}, got {cage_mode!r}.")
    effective = gm if cm == "auto" else cm
    return "rigid_kabsch" if effective == "rigid_kabsch" else "triangle"


def _as_triangles(entry: Any, body_faces: np.ndarray | None) -> np.ndarray:
    arr = np.asarray(entry)
    if arr.ndim == 2 and arr.shape[1] == 3:
        return arr.astype(np.int64)
    if arr.ndim == 1:
        if body_faces is None:
            raise ValueError("1-D attachment ids need body_faces to resolve pinned triangles.")
        ids = np.zeros(int(np.max(body_faces)) + 1, dtype=bool)
        ids[arr.astype(np.int64)] = True
        return np.asarray(body_faces, dtype=np.int64)[ids[np.asarray(body_faces)].all(axis=1)]
    raise ValueError(f"attachment entry must be (K, 3) triangles or 1-D vertex ids, got {arr.shape}.")


def audit_pinned_base_stretch(
    body_frames: np.ndarray,
    attachment_body_ids_by_cage: Sequence[Any] | dict,
    *,
    warn_ratio: float = 1.35,
    error_ratio: float = 2.2,
    pin_mode: str = "audit",
    body_faces: np.ndarray | None = None,
    cage_modes: Sequence[Any] | dict | None = None,
) -> dict:
    """Edge stretch and normal flips of every cage's pinned proxy triangles across all frames.

    ``attachment_body_ids_by_cage`` maps (or lists) cage -> ``(K, 3)`` proxy triangle vertex ids
    (or 1-D vertex ids together with ``body_faces``). Stretch is ``max(edge_len_t / edge_len_0)``.

    A flip is a triangle whose normal turns against its *expected* normal. The expected normal is
    the frame-0 normal carried by the rigid motion (Kabsch fit over the cage's pinned patch) of
    that frame, so a 120 degree rigid torso turn flips nothing while a genuinely inverted triangle
    still does. Degenerate means area below 1e-3 of the rest area.

    Severity is resolved per cage: a cage whose effective attachment is ``rigid_kabsch`` reports
    informational numbers only (never fails, because rigid fitting ignores per-triangle motion);
    every other cage, including every cage under global ``pin_mode`` ``"off"``, can fail. Pass
    ``cage_modes`` (per-cage ``pin_attachment_mode`` in ``auto``/``triangle``/``rigid_kabsch``, same
    order/keys as the attachments) to resolve cages against the global ``pin_mode``; without it
    every cage follows the global ``pin_mode``.
    """
    mode = str(pin_mode).lower()
    if mode not in VALID_PIN_MODES:
        raise ValueError(f"pin_mode must be one of {VALID_PIN_MODES}, got {pin_mode!r}.")
    body = _check_frames(body_frames, "body_frames")
    items = list(attachment_body_ids_by_cage.items()) if isinstance(attachment_body_ids_by_cage, dict) \
        else list(enumerate(attachment_body_ids_by_cage))
    if cage_modes is None:
        mode_of = {key: None for key, _e in items}
    elif isinstance(cage_modes, dict):
        mode_of = {key: cage_modes.get(key) for key, _e in items}
    else:
        modes_list = list(cage_modes)
        if len(modes_list) != len(items):
            raise ValueError("cage_modes must have one entry per cage.")
        mode_of = {key: modes_list[i] for i, (key, _e) in enumerate(items)}
    cages: list[dict] = []
    errors: list[str] = []
    warnings: list[str] = []
    for key, entry in items:
        effective = resolve_attachment_mode(mode_of[key], mode)
        informational = effective in _INFORMATIONAL_PIN_MODES
        tris = _as_triangles(entry, body_faces)
        if len(tris) == 0:
            cages.append({"cage": key, "num_triangles": 0, "max_stretch_ratio": 1.0, "flipped_faces": 0,
                          "degenerate_faces": 0, "attachment_mode": effective, "informational": informational})
            continue
        if tris.min() < 0 or tris.max() >= body.shape[1]:
            raise ValueError(f"attachment triangles for cage {key!r} index outside the body.")
        p = body[:, tris].astype(np.float64)  # (T, K, 3, 3)
        edges = np.stack([p[:, :, 1] - p[:, :, 0], p[:, :, 2] - p[:, :, 1], p[:, :, 0] - p[:, :, 2]], axis=2)
        lens = np.linalg.norm(edges, axis=-1)  # (T, K, 3)
        l0 = np.maximum(lens[0], 1e-12)
        ratio = lens / l0[None]
        nrm = np.cross(edges[:, :, 0], -edges[:, :, 2])
        area = 0.5 * np.linalg.norm(nrm, axis=-1)
        n0 = nrm[0] / np.maximum(np.linalg.norm(nrm[0], axis=-1, keepdims=True), 1e-30)
        # Expected normals: frame-0 normals rotated by the rigid (Kabsch) motion of the patch.
        patch_ids = np.unique(tris)
        src = body[0][patch_ids].astype(np.float64)
        flip = np.zeros(area.shape, dtype=bool)
        for t in range(body.shape[0]):
            rot = kabsch(src, body[t][patch_ids].astype(np.float64))[0] if t else np.eye(3)
            flip[t] = np.einsum("ki,ki->k", nrm[t], n0 @ rot.T) < 0.0
        degenerate = area < 1e-3 * np.maximum(area[0], 1e-30)[None]
        frames_bad = np.flatnonzero((flip | degenerate).any(axis=1))
        t_worst = int(np.argmax(ratio.max(axis=(1, 2))))
        rec = {
            "cage": key,
            "num_triangles": int(len(tris)),
            "max_stretch_ratio": float(ratio.max()),
            "worst_frame": t_worst,
            "flipped_faces": int(flip.any(axis=0).sum()),
            "degenerate_faces": int(degenerate.any(axis=0).sum()),
            "first_flip_frame": int(frames_bad[0]) if len(frames_bad) else None,
            "attachment_mode": effective,
            "informational": informational,
        }
        cages.append(rec)
        label = f"cage {key}: pinned proxy base triangles"
        detail = (f"{label} stretch up to {rec['max_stretch_ratio']:.2f}x (frame {t_worst}), "
                  f"{rec['flipped_faces']} flipped, {rec['degenerate_faces']} degenerate")
        if rec["max_stretch_ratio"] > error_ratio or rec["flipped_faces"] or rec["degenerate_faces"]:
            msg = detail + f" (error > {error_ratio}x or any flip). Use pin_mode 'rigid_kabsch' or " \
                "lock the rigid core with sync_rigid_cores_to_body_and_proxy."
            (warnings if informational else errors).append(f"[info, attachment={effective}] {msg}" if informational else msg)
        elif rec["max_stretch_ratio"] > warn_ratio:
            msg = detail + f" (warn > {warn_ratio}x)."
            warnings.append(f"[info, attachment={effective}] {msg}" if informational else msg)
    worst = max((c["max_stretch_ratio"] for c in cages), default=1.0)
    all_info = bool(cages) and all(c["informational"] for c in cages)
    level = "error" if errors else ("warn" if warnings else "ok")
    return {"ok": not errors, "level": level, "pin_mode": mode, "informational": all_info,
            "max_stretch_ratio": float(worst), "cages": cages, "errors": errors, "warnings": warnings}



# ---------------------------------------------------------------------------
# Gate 4: cloth pins vs rigidly tracked cages
# ---------------------------------------------------------------------------


def _cage_entry(entry: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if isinstance(entry, dict):
        return (np.asarray(entry["verts"], np.float64), np.asarray(entry["faces"], np.int64),
                None if entry.get("track_ids") is None else np.asarray(entry["track_ids"], np.int64))
    if isinstance(entry, (tuple, list)) and len(entry) in (2, 3):
        tr = entry[2] if len(entry) == 3 and entry[2] is not None else None
        return np.asarray(entry[0], np.float64), np.asarray(entry[1], np.int64), \
            None if tr is None else np.asarray(tr, np.int64)
    raise ValueError("cage_rests entries must be {'verts','faces'[, 'track_ids']} or (verts, faces[, track_ids]).")


def audit_cloth_pin_cage_clearance(
    cloth_frames_list: Sequence[np.ndarray],
    cloth_pin_masks: Sequence[np.ndarray],
    cloth_release_frames: Sequence[int | None],
    body_frames: np.ndarray,
    cage_rests: Sequence[Any],
    *,
    depth_tol_m: float = 5.0e-4,
    track_radius_m: float = 0.03,
    max_samples: int = 24,
    frame_indices: Sequence[int] | None = None,
) -> dict:
    """Detect kinematic cloth pins that sit inside a soft cage before the pin's release frame.

    Each cage (``(verts, faces)`` rest mesh, closed) is tracked across frames with a Kabsch fit of
    the body vertices that lie within ``track_radius_m`` of it at frame 0 (or the entry's
    ``track_ids``). Pinned cloth vertices are mapped back into the rest cage frame and tested with
    a winding-number inside test; a pin deeper than ``depth_tol_m`` is a stab. ``cloth_release_frames``
    are 0-based exported frames (``None`` = never released); ``frame_indices`` gives the real frame
    number of each row when the arrays were subsampled.
    """
    body = _check_frames(body_frames, "body_frames")
    n_t = body.shape[0]
    if not (len(cloth_frames_list) == len(cloth_pin_masks) == len(cloth_release_frames)):
        raise ValueError("cloth_frames_list, cloth_pin_masks and cloth_release_frames must have equal length.")
    frame_no = np.arange(n_t) if frame_indices is None else np.asarray(frame_indices, dtype=np.int64)
    if len(frame_no) != n_t:
        raise ValueError("frame_indices must have one entry per body frame.")
    cloths = [_check_frames(c, f"cloth_frames_list[{i}]") for i, c in enumerate(cloth_frames_list)]
    masks = [np.asarray(m, dtype=bool) for m in cloth_pin_masks]
    for i, (c, m) in enumerate(zip(cloths, masks)):
        if c.shape[0] != n_t or m.shape != (c.shape[1],):
            raise ValueError(f"cloth {i}: frames/mask shape mismatch with body_frames.")

    stabs: list[dict] = []
    sampled = _sample_indices(n_t, max_samples)
    for j, entry in enumerate(cage_rests):
        verts, faces, track = _cage_entry(entry)
        if len(verts) == 0 or len(faces) == 0:
            continue
        if track is None:
            near = _min_dist(body[0].astype(np.float64), verts) <= track_radius_m
            track = np.flatnonzero(near)
            if len(track) < 3:
                track = _knn_idx(verts.mean(axis=0, keepdims=True), body[0].astype(np.float64), 16)[0]
        src = body[0][track].astype(np.float64)
        lo, hi = verts.min(axis=0) - 0.02, verts.max(axis=0) + 0.02
        w_index: WindingIndex | None = None
        for k, (cf, mk, rel) in enumerate(zip(cloths, masks, cloth_release_frames)):
            if not mk.any():
                continue
            pin_ids = np.flatnonzero(mk)
            worst_depth, first_frame, count_frames = 0.0, None, 0
            n_inside_max = 0
            for t in sampled:
                if rel is not None and frame_no[t] >= int(rel):
                    continue
                rot, c_s, c_d = kabsch(src, body[t][track])
                local = (cf[t][pin_ids].astype(np.float64) - c_d) @ rot + c_s  # back into rest-cage frame
                cand = np.all((local >= lo) & (local <= hi), axis=1)
                if not cand.any():
                    continue
                pts = local[cand]
                if w_index is None and len(faces) > _WINDING_BVH_MIN_TRIS:
                    w_index = WindingIndex(verts, faces)
                inside = winding_inside(pts, verts, faces, index=w_index)
                if not inside.any():
                    continue
                depth = points_to_surface_distance(pts[inside], verts, faces)
                deep = depth > depth_tol_m
                if deep.any():
                    count_frames += 1
                    n_inside_max = max(n_inside_max, int(deep.sum()))
                    worst_depth = max(worst_depth, float(depth[deep].max()))
                    if first_frame is None:
                        first_frame = int(frame_no[t])
            if first_frame is not None:
                stabs.append({"cloth": k, "cage": j, "first_frame": first_frame,
                              "frames_with_stab": count_frames, "max_pins_inside": n_inside_max,
                              "max_depth_mm": worst_depth * 1000.0})
    msgs = [f"Cloth {s['cloth']} pins stab into soft cage {s['cage']} from frame {s['first_frame']} "
            f"(up to {s['max_pins_inside']} pins, {s['max_depth_mm']:.1f} mm deep) before release."
            for s in stabs]
    return {"ok": not stabs, "n_stabs": len(stabs), "stabs": stabs, "errors": msgs,
            "max_depth_mm": max((s["max_depth_mm"] for s in stabs), default=0.0),
            "frames_sampled": [int(frame_no[t]) for t in sampled]}


# ---------------------------------------------------------------------------
# Gate 5a: exact triangle-triangle intersections (rest pose)
# ---------------------------------------------------------------------------


def _interval_on_line(tri: np.ndarray, dist: np.ndarray, line: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interval ``[lo, hi]`` of each triangle's cut with the other triangle's plane along ``line``.

    ``tri`` (M, 3, 3), ``dist`` (M, 3) signed vertex distances to the other plane (zeroed within eps),
    ``line`` (M, 3) unit direction of the plane-plane intersection line (Moller 1997).
    """
    s = np.einsum("mi,mki->mk", line, tri)
    lo = np.full(len(tri), np.inf)
    hi = np.full(len(tri), -np.inf)
    for k in range(3):
        on = dist[:, k] == 0.0
        lo = np.where(on, np.minimum(lo, s[:, k]), lo)
        hi = np.where(on, np.maximum(hi, s[:, k]), hi)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        da, db = dist[:, a], dist[:, b]
        opp = ((da > 0.0) & (db < 0.0)) | ((da < 0.0) & (db > 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(opp, da / (da - db), 0.0)
        sv = s[:, a] + t * (s[:, b] - s[:, a])
        lo = np.where(opp, np.minimum(lo, sv), lo)
        hi = np.where(opp, np.maximum(hi, sv), hi)
    return lo, hi


def _coplanar_overlap(ta: np.ndarray, tb: np.ndarray, normal: np.ndarray, eps: float) -> np.ndarray:
    """Separating-axis test of coplanar triangle pairs; touching within ``eps`` is not an overlap."""
    drop = np.argmax(np.abs(normal), axis=1)
    keep = np.array([[1, 2], [0, 2], [0, 1]])[drop]  # (M, 2) retained coordinate axes
    gather = np.broadcast_to(keep[:, None, :], (len(ta), 3, 2))
    a2 = np.take_along_axis(ta, gather, axis=2)
    b2 = np.take_along_axis(tb, gather, axis=2)
    axes = []
    for tri2 in (a2, b2):
        for i in range(3):
            e = tri2[:, (i + 1) % 3] - tri2[:, i]
            axes.append(np.stack([-e[:, 1], e[:, 0]], axis=1))
    ax = np.stack(axes, axis=1)  # (M, 6, 2)
    ax = ax / np.maximum(np.linalg.norm(ax, axis=2, keepdims=True), 1e-300)
    pa = np.einsum("mkc,mac->mka", ax, a2)  # (M, 6, 3)
    pb = np.einsum("mkc,mac->mka", ax, b2)
    separated = (pa.max(axis=2) <= pb.min(axis=2) + eps) | (pb.max(axis=2) <= pa.min(axis=2) + eps)
    return ~separated.any(axis=1)


def _certified_disjoint_triangles(ta, tb, eps):
    """Sufficient separation witness for nearly parallel planes.

    Any unit axis with a strict positive gap separates the full convex
    triangles. Unlike plane-cut intervals this proof has no division by
    a tiny normal-normal angle. An unproven pair is NEVER discarded.
    """
    origin=ta[:,:1]
    a,b=ta-origin,tb-origin
    ea=np.roll(a,-1,axis=1)-a;eb=np.roll(b,-1,axis=1)-b
    na=np.cross(ea[:,0],ea[:,1]);nb=np.cross(eb[:,0],eb[:,1])
    bound=np.maximum(np.max(np.abs(a),axis=(1,2)),np.max(np.abs(b),axis=(1,2)))
    margin=float(eps)+np.maximum(1.,bound)*32*np.finfo(np.float64).eps
    result=np.zeros(len(a),bool)
    def prove(axis):
        length=np.linalg.norm(axis,axis=1)
        unit=axis/np.maximum(length[:,None],1e-300)
        pa=np.einsum('mi,mki->mk',unit,a);pb=np.einsum('mi,mki->mk',unit,b)
        gap=np.maximum(pa.min(axis=1)-pb.max(axis=1),pb.min(axis=1)-pa.max(axis=1))
        return (length>1e-20)&(gap>margin)
    for j in range(3):
        result |= prove(np.cross(na,ea[:,j])) | prove(np.cross(nb,eb[:,j]))
        for k in range(3):result |= prove(np.cross(ea[:,j],eb[:,k]))
    return result


def triangle_pairs_intersect(ta: np.ndarray, tb: np.ndarray, eps: float = 1.0e-9, *, certify_separation=False) -> np.ndarray:
    """Exact vectorised triangle-triangle intersection test for ``(M, 3, 3)`` triangle pairs.

    Moller's plane/interval test for general position (interval overlap must exceed ``eps``, so
    pure vertex/edge touching is not reported) and a separating-axis test for coplanar pairs. This
    mirrors ``nedo_hybrid.hybrid_solver._triangles_intersect_exact`` used by the solver's pre-DAT
    ``count_domain_intersections`` check. Degenerate (zero-area) triangles never intersect.
    """
    ta = np.asarray(ta, dtype=np.float64)
    tb = np.asarray(tb, dtype=np.float64)
    m = len(ta)
    out = np.zeros(m, dtype=bool)
    if m == 0:
        return out
    na = np.cross(ta[:, 1] - ta[:, 0], ta[:, 2] - ta[:, 0])
    nb = np.cross(tb[:, 1] - tb[:, 0], tb[:, 2] - tb[:, 0])
    la, lb = np.linalg.norm(na, axis=1), np.linalg.norm(nb, axis=1)
    valid = (la > 1e-15) & (lb > 1e-15)
    na_h = na / np.maximum(la, 1e-300)[:, None]
    nb_h = nb / np.maximum(lb, 1e-300)[:, None]
    d_b = np.einsum("mi,mki->mk", na_h, tb - ta[:, :1, :])  # B vertices vs plane A
    d_a = np.einsum("mi,mki->mk", nb_h, ta - tb[:, :1, :])  # A vertices vs plane B
    d_b[np.abs(d_b) < eps] = 0.0
    d_a[np.abs(d_a) < eps] = 0.0
    separated = (
        np.all(d_b > 0, axis=1) | np.all(d_b < 0, axis=1) | np.all(d_a > 0, axis=1) | np.all(d_a < 0, axis=1)
    )
    cand = valid & ~separated
    line = np.cross(na_h, nb_h)
    line_len = np.linalg.norm(line, axis=1)
    coplanar = cand & (line_len < 1e-9)
    general = cand & ~coplanar
    if general.any():
        g = np.flatnonzero(general)
        ln = line[g] / line_len[g, None]
        lo_a, hi_a = _interval_on_line(ta[g], d_a[g], ln)
        lo_b, hi_b = _interval_on_line(tb[g], d_b[g], ln)
        overlap = np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b)
        out[g] = np.isfinite(overlap) & (overlap > eps)
    if coplanar.any():
        c = np.flatnonzero(coplanar)
        out[c] = _coplanar_overlap(ta[c], tb[c], na_h[c], eps)
    if certify_separation and out.any():
        idx=np.flatnonzero(out)
        out[idx] &= ~_certified_disjoint_triangles(ta[idx],tb[idx],eps)
    return out


def is_compliant_pin_stiffness(value: Any) -> bool:
    """Only valid finite, strictly positive spring stiffness disables hard pin-stab."""
    return (not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, float, np.number))
            and np.isrealobj(value) and np.isfinite(value) and value > 0)


def _frame_closed(value, *, seam):
    if value is None:
        return True
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError("opening frame must be an integer or null")
    if seam and value < -1:
        raise ValueError("seam_open_frame must be -1, null, or a nonnegative frame")
    return value != 0


def _boundary_seam(faces, pairs):
    """The solver accepts split seam endpoints only, each used once and on a boundary."""
    if len(np.unique(pairs)) != pairs.size:
        return False
    e = np.concatenate([faces[:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 0))])
    e, counts = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    if np.any(counts > 2) or not np.isin(pairs, e[counts == 1]).all():
        return False
    return not (np.isin(e, pairs[:, 0]).any(axis=1) & np.isin(e, pairs[:, 1]).any(axis=1)).any()


def _pair_table(raw, na, nb):
    if raw is None:
        return np.empty((0, 2), dtype=np.int64)
    a = np.asarray(raw)
    if a.size == 0 and a.shape in ((0,), (0, 2)):
        return np.empty((0, 2), dtype=np.int64)
    if a.ndim != 2 or a.shape[1] != 2 or a.dtype.kind not in "iu":
        raise ValueError("pairs must be a table of integer vertex index pairs")
    if np.any(a < 0) or np.any(a[:, 0] >= na) or np.any(a[:, 1] >= nb):
        raise ValueError("vertex index outside cloth bounds")
    return a.astype(np.int64, copy=False)


def _bundle_rest_seams(cloths, ids, cross, rests, faces, frames, default_stiffness, errors):
    """Reindex selected cloths only; never authorize an exclusion from an invalid control."""
    lut = {slot: i for i, slot in enumerate(ids)}
    sewn = []
    def require_default_stiffness():
        if not is_compliant_pin_stiffness(default_stiffness) or default_stiffness < 1:
            raise ValueError("solver.stitch_stiffness must be finite and >= 1")

    def require_f0(i):
        # The actual solver initializes from float32 frames[0], not the material rest array.
        fr = frames[i]
        if (fr is None or fr.ndim != 3 or not len(fr) or fr.shape[1:] != rests[i].shape
                or not np.isfinite(fr[0]).all()
                or not np.array_equal(fr[0].astype(np.float32), rests[i].astype(np.float32))):
            raise ValueError("no matching finite initial cloth frame; cannot certify a rest weld")
    for i, slot in enumerate(ids):
        cloth = cloths[slot]
        try:
            opening = cloth.get("seam_open_frame")
            closed = _frame_closed(opening, seam=True)
            pairs = _pair_table(cloth.get("seam_pairs"), len(rests[i]), len(rests[i]))
            if not len(pairs):
                if opening is not None and opening >= 0:
                    raise ValueError("timed seam requires seam_pairs")
                continue
            if not _boundary_seam(np.asarray(faces[i]), pairs):
                raise ValueError("endpoints must be unique and on opposite split boundaries")
            require_default_stiffness()
            if closed:
                require_f0(i)
                sewn.append((i, i, pairs))
        except (TypeError, ValueError, OverflowError) as exc:
            errors.append(f"cloths[{slot}] invalid seam control: {exc}")
    if not isinstance(cross, list):
        errors.append("cross_stitches must be a list of objects")
        return sewn
    for n, group in enumerate(cross):
        try:
            if not isinstance(group, dict):
                raise ValueError("expected a cross-stitch object")
            a, b = group.get("cloth_a"), group.get("cloth_b")
            if any(isinstance(x, bool) or not isinstance(x, int) or x not in lut for x in (a, b)) or a == b:
                raise ValueError("expected two distinct active cloth indices")
            ia, ib = lut[a], lut[b]
            pairs = _pair_table(group.get("pairs"), len(rests[ia]), len(rests[ib]))
            if not len(pairs):
                raise ValueError("missing vertex pairs")
            stiffness = group.get("stiffness")
            if stiffness is None:
                require_default_stiffness()
            elif not is_compliant_pin_stiffness(stiffness):
                raise ValueError("stiffness must be finite and positive")
            if not np.isin(pairs[:, 0], faces[ia]).all() or not np.isin(pairs[:, 1], faces[ib]).all():
                raise ValueError("orphan endpoint")
            if _frame_closed(group.get("break_frame"), seam=False):
                require_f0(ia)
                require_f0(ib)
                sewn.append((ia, ib, pairs))
        except (TypeError, ValueError, OverflowError) as exc:
            errors.append(f"cross_stitches[{n}] invalid control: {exc}")
    return sewn


def find_triangle_intersections(
    verts: np.ndarray,
    faces_a: np.ndarray,
    faces_b: np.ndarray | None = None,
    *,
    eps: float = 1.0e-9,
    sewn_pairs: np.ndarray | None = None,
    chunk: int = 200_000,
    max_pairs: int = 0,
    max_candidates: int = 0,
    certify_separation: bool = False,
) -> np.ndarray:
    """Exact intersecting triangle pairs ``(K, 2)`` -> ``(face index in faces_a, face index in faces_b)``.

    With ``faces_b=None`` the mesh is tested against itself (each unordered pair once). Pairs of
    triangles that share a vertex are excluded, as are pairs linked by a ``sewn_pairs`` ``(S, 2)``
    vertex pair (two coincident vertices stitched together are treated as one vertex), exactly like
    the solver's pre-DAT check. Candidate pairs come from a sweep over x-sorted bounding boxes.
    """
    v = np.asarray(verts, dtype=np.float64)
    fa = np.asarray(faces_a, dtype=np.int64).reshape(-1, 3)
    same = faces_b is None
    fb = fa if same else np.asarray(faces_b, dtype=np.int64).reshape(-1, 3)
    if len(fa) == 0 or len(fb) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    # This is the public numerical entry point too: do not trust caller-supplied welds.
    sp = _pair_table(sewn_pairs, len(v), len(v))
    sp = sp[(v[sp[:, 0]] == v[sp[:, 1]]).all(axis=1)]
    v = v - v.mean(axis=0)  # local origin keeps the 1e-9 tolerances meaningful at large world offsets
    rep = np.arange(len(v), dtype=np.int64)
    if len(sp):
        # Full transitive closure, including shared junctions across multiple stitches.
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
    if same:  # sorted A == sorted B; only look "forward" in the sorted order
        order_a = order
    else:
        order_a = np.argsort(lo_a[:, 0], kind="stable")
    candidate_count = 0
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
            if max_candidates:
                candidate_count += len(hit)
                if candidate_count > max_candidates:
                    raise ValueError("initial overlap candidate budget exceeded; isolate or repair this garment")
            pa_list.append(np.full(len(hit), ia, dtype=np.int64))
            pb_list.append(order[start + hit])
    if not pa_list:
        return np.zeros((0, 2), dtype=np.int64)
    pa, pb = np.concatenate(pa_list), np.concatenate(pb_list)
    ra, rb = rep[fa[pa]], rep[fb[pb]]
    share = (ra[:, :, None] == rb[:, None, :]).any(axis=(1, 2))
    pa, pb = pa[~share], pb[~share]
    hits: list[np.ndarray] = []
    cap = max(0, int(max_pairs))
    total_hits = 0
    for s in range(0, len(pa), chunk):
        sel = triangle_pairs_intersect(ta[pa[s : s + chunk]], tb[pb[s : s + chunk]], eps,certify_separation=certify_separation)
        if sel.any():
            found = np.stack([pa[s : s + chunk][sel], pb[s : s + chunk][sel]], axis=1)
            hits.append(found)
            total_hits += len(found)
            if cap > 0 and total_hits >= cap:
                break
    if not hits:
        return np.zeros((0, 2), dtype=np.int64)
    out = np.concatenate(hits)
    if cap > 0 and len(out) > cap:
        out = out[:cap]
    if same:
        out = np.sort(out, axis=1)
    return out[np.lexsort((out[:, 1], out[:, 0]))]


# Only requested on opt-in paths. Blender extensions ship nedo_hybrid in
# _bundled_runtime, while a source checkout can import its ordinary package.
def _overlap_module():
    try:
        from ._bundled_runtime.nedo_hybrid import initial_overlap
    except (ImportError, ValueError):
        from nedo_hybrid import initial_overlap
    return initial_overlap


def _collect_overlap_rows(rests, firsts, faces, ids, *, limit=256, sewn_pairs=()):
    """Same garment, same local triangles at rest AND at actual F0; no global blacklist."""
    result = []
    # Stage-1 seam coincidences are topology, not dynamic A4 exceptions.
    # Propagate cross-garment stitch equivalences as well as local seams.
    offsets=np.cumsum([0]+[len(v) for v in rests])
    parents=np.arange(offsets[-1],dtype=np.int64)
    def root(k):
        while parents[k] != k:
            parents[k]=parents[parents[k]]
            k=parents[k]
        return k
    for i,j,links in sewn_pairs:
        for a,b in _pair_table(links,len(rests[i]),len(rests[j])):
            if np.array_equal(rests[i][a],rests[j][b]) and np.array_equal(firsts[i][a],firsts[j][b]):
                parents[root(offsets[i]+a)] = root(offsets[j]+b)
    for slot,(owner, rest, first, face) in enumerate(zip(ids, rests, firsts, faces)):
        aliases={}
        same=[]
        if len(sewn_pairs):
            for a in range(len(rest)):
                b=aliases.setdefault(root(offsets[slot]+a),a)
                if a!=b: same.append((a,b))
        rest, first, face = _overlap_module().checked_source_shapes(rest, first, face)
        hit = set()
        for p in (rest,first):
            pairs = find_triangle_intersections(p, face, sewn_pairs=same or None,
                                                max_pairs=limit+1, max_candidates=2_000_000,certify_separation=True)
            if len(pairs) > limit:
                raise ValueError("initial overlap receipt exceeds the 256-pair hard limit")
            subset = {tuple(sorted(map(int,q))) for q in pairs}
            if p is rest:
                hit = subset
            elif hit != subset:
                raise ValueError("authored rest/F0 initial overlap pair sets disagree")
        if hit and not np.array_equal(rest,first):
            ok=_overlap_module().authored_path_ok
            if any(not ok(rest[face[[a,b]]],first[face[[a,b]]]) for a,b in hit):
                raise ValueError("initial overlap worsened or changed ambiguously between rest and F0")
        if hit:
            _,degree=np.unique(np.asarray(sorted(hit)).ravel(),return_counts=True)
            if int(degree.max()) > 8:
                raise ValueError("initial overlap fan exceeds 8 other triangles at one face; repair the cloth")
        result.extend((owner,a,b) for a,b in hit)
        if len(result) > limit:
            raise ValueError("initial overlap receipt exceeds the global 256-pair hard limit")
    return tuple(sorted(result))


def _bundle_overlap_rows(arrays, config):
    ids = [c.get("index",k) for k,c in enumerate(config.get("cloths",()))]
    if any(type(k) is not int or k < 0 for k in ids) or len(set(ids)) != len(ids):
        raise ValueError("ambiguous cloth indices in overlap receipt")
    rests=[arrays[f"cloth_{i}_rest"] for i in ids]
    frames=[arrays[f"cloth_{i}_frames"] for i in ids]
    faces=[arrays[f"cloth_{i}_faces"] for i in ids]
    errors=[]
    sewn=_bundle_rest_seams(config.get("cloths",[]),list(range(len(ids))),
                            config.get("cross_stitches") or [],rests,faces,frames,
                            (config.get("solver") or {}).get("stitch_stiffness",1000.),errors)
    if errors:
        raise ValueError("Invalid cloth controls for initial overlap receipt: "+"; ".join(errors))
    return _collect_overlap_rows(rests,[fr[0] for fr in frames],faces,ids,sewn_pairs=sewn)


def write_initial_overlap_receipt(arrays, config):
    """Export an explicit, compact, bounded table in the validated NPZ, not JSON."""
    result = _bundle_overlap_rows(arrays, config)
    config["initial_overlap_exemption"] = True
    config["initial_overlap_count"] = len(result)
    arrays["ignored_self_pairs"] = np.asarray(result, dtype="<i4").reshape(-1,3)
    return result


def audit_rest_intersections(
    cloth_rests: Sequence[np.ndarray],
    cloth_faces: Sequence[np.ndarray],
    cages: Sequence[Any] = (),
    proxy: Any = None,
    *,
    sewn_pairs: Sequence[tuple[int, int, Any]] = (),
    cloth_names: Sequence[str] | None = None,
    cloth_indices: Sequence[int] | None = None,
    eps: float = 1.0e-9,
    max_report: int = 8,
    ignored_self_pairs=(),
    certify_separation=False,
) -> dict:
    """Gate 5: rest-pose exact triangle intersections, as the solver's pre-DAT check would count them.

    * ``cloth_cloth``: all cloths merged, self-intersections (triangles sharing a vertex or joined by
      a stitch are excluded). ``sewn_pairs`` is ``[(cloth_a, cloth_b, (K, 2) vertex pairs), ...]``.
    * ``intra_cloth`` and ``inter_cloth`` partition that count. ``pair_summary`` records all
      affected object pairs, their names/indices and one global/local triangle witness each.
      Optional metadata is ordered like ``cloth_rests``; indices default to input positions.
    * ``cloth_cage``: cloth triangles vs every soft cage surface ``(verts, faces)``.
    * ``cloth_proxy``: cloth triangles vs the proxy/body collider ``(verts, faces)``.

    Any intersecting pair is an error (the solver refuses such a job).
    """
    if len(cloth_rests) != len(cloth_faces):
        raise ValueError("cloth_rests and cloth_faces must have equal length.")
    rests = [np.asarray(r, dtype=np.float64).reshape(-1, 3) for r in cloth_rests]
    faces = [np.asarray(f, dtype=np.int64).reshape(-1, 3) for f in cloth_faces]
    offsets = np.concatenate(([0], np.cumsum([len(r) for r in rests])))[: len(rests)].astype(np.int64)
    errors: list[str] = []
    n = len(rests)
    if cloth_names is not None and len(cloth_names) != n or cloth_indices is not None and len(cloth_indices) != n:
        raise ValueError("Cloth metadata must have one entry per cloth.")
    ids = list(range(n)) if cloth_indices is None else [int(i) for i in cloth_indices]
    names = [f"cloth_{i}" for i in ids] if cloth_names is None else [str(name) for name in cloth_names]
    report: dict[str, Any] = {"cloth_cloth": 0, "cloth_cage": 0, "cloth_proxy": 0, "pairs": {},
                              "intra_cloth": 0, "inter_cloth": 0, "pair_summary": {"intra_cloth": [], "inter_cloth": []}}
    if not rests or sum(len(f) for f in faces) == 0:
        return {"ok": True, "skipped": True, "errors": errors, **report}
    pos = np.concatenate(rests)
    cf = np.concatenate([f + int(o) for f, o in zip(faces, offsets)])
    sew = []
    for a, b, pr in sewn_pairs:
        if not (0 <= a < len(rests) and 0 <= b < len(rests)):
            errors.append("Invalid sewn cloth indices")
            continue
        try:
            pr = _pair_table(pr, len(rests[a]), len(rests[b]))
        except (ValueError, TypeError, OverflowError) as exc:
            errors.append(f"Invalid sewn vertex indices: {exc}")
            continue
        if len(pr):
            sew.append(pr + np.array([offsets[a], offsets[b]], dtype=np.int64))
    sew_arr = np.concatenate(sew) if sew else None
    cc = find_triangle_intersections(pos, cf, eps=eps, sewn_pairs=sew_arr,certify_separation=certify_separation)
    if len(ignored_self_pairs):
        # Use both registered owner and local triangle IDs. Never subtract a
        # count: a new crossing must remain fatal even if an old one disappeared.
        receipt = set(ignored_self_pairs)
        ends = np.cumsum([len(f) for f in faces], dtype=np.int64)
        starts = np.r_[0, ends[:-1]]
        kept, infos = [], []
        for a, b in cc:
            i, j = np.searchsorted(ends, (a,b), side="right")
            lo, hi = sorted((int(a-starts[i]), int(b-starts[j])))
            key = (ids[i],lo,hi)
            if i == j and key in receipt:
                infos.append(key)
            else:
                kept.append((a,b))
        cc = np.asarray(kept,dtype=np.int64).reshape(-1,2)
        witnesses = []
        for owner,a,b in sorted(infos):
            face = faces[ids.index(owner)]
            tris = [list(map(int, t)) for t in face[[a,b]]]
            witnesses.append({"cloth":owner, "faces":[a,b],
                "vertices":[sorted(t) for t in tris],
                "edges":[sorted(sorted((t[k],t[(k+1)%3])) for k in range(3)) for t in tris]})
        report["initial_overlap_info"] = {"severity":"INFO","ignored_self_pairs":sorted(infos),
                         "primitive_witnesses":witnesses,"count":len(infos),"limit":256}
    report["cloth_cloth"] = int(len(cc))
    report["pairs"]["cloth_cloth"] = cc[:max_report].tolist()
    if len(cc):
        # Classify the same exact, stitch-filtered hits, not the capped sample in report["pairs"].
        ends = np.cumsum([len(f) for f in faces], dtype=np.int64)
        starts = np.r_[0, ends[:-1]]
        owners = np.searchsorted(ends, cc, side="right")  # also handles zero-face slots
        groups, first, counts = np.unique(owners, axis=0, return_index=True, return_counts=True)
        for (a, b), h, count in zip(groups, first, counts):
            kind = "intra_cloth" if a == b else "inter_cloth"
            report[kind] += int(count)
            report["pair_summary"][kind].append({
                "indices": [ids[a], ids[b]], "names": [names[a], names[b]], "count": int(count),
                "first_global": cc[h].tolist(), "first_local": (cc[h] - starts[[a, b]]).tolist(),
            })
        parts = []
        for kind, rows in report["pair_summary"].items():
            if not rows:
                continue
            shown = rows[:max(1, int(max_report))]
            labels = []
            for row in shown:
                a, b = row["indices"]
                na, nb = row["names"]
                label = f"[{a}] {na!r}" if kind == "intra_cloth" else f"[{a}] {na!r} vs [{b}] {nb!r}"
                labels.append(f"{label} ({row['count']})")
            if len(shown) < len(rows):
                labels.append(f"+{len(rows) - len(shown)} other object pair(s)")
            parts.append(f"{kind}: " + ", ".join(labels))
        summary = "; ".join(parts)
        errors.append(f"Rest pose: {len(cc)} cloth triangle pair(s) intersect each other (first: {cc[0].tolist()}); "
                      f"{summary}. The solver rejects this job. Separate or re-fit the garments.")
    for label, targets in (("cloth_cage", [_cage_entry(c)[:2] for c in cages]),
                           ("cloth_proxy", [] if proxy is None else [_cage_entry(proxy)[:2]])):
        total = 0
        for j, (tv, tf) in enumerate(targets):
            if len(tv) == 0 or len(tf) == 0:
                continue
            tv = np.asarray(tv, dtype=np.float64)
            tf = np.asarray(tf, dtype=np.int64).reshape(-1, 3)
            allv = np.concatenate([pos, tv])
            pr = find_triangle_intersections(allv, cf, tf + len(pos), eps=eps,certify_separation=certify_separation)
            total += len(pr)
            if len(pr):
                report["pairs"].setdefault(label, []).extend(pr[:max_report].tolist())
                what = f"soft cage {j}" if label == "cloth_cage" else "the proxy collider"
                errors.append(f"Rest pose: {len(pr)} cloth triangle(s) intersect {what} "
                              f"(first cloth face {int(pr[0, 0])}); push the garment outward.")
        report[label] = int(total)
    return {"ok": not errors, "skipped": False, "errors": errors, **report}


# ---------------------------------------------------------------------------
# Tet quality (fast scipy)
# ---------------------------------------------------------------------------


def fast_cage_tet_quality(verts: np.ndarray, faces: np.ndarray, *, sliver_quality: float = 0.02) -> dict:
    """Fast interior tet quality of a cage: SciPy Delaunay of the cage vertices, centroid-inside filter.

    Quality is the normalised shape ratio ``6*sqrt(2)*V / l_rms^3`` (1 = regular tet, ~0 = sliver).
    """
    try:
        from scipy.spatial import Delaunay
    except Exception:
        return {"skipped": True, "reason": "scipy unavailable"}
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(v) < 5:
        return {"skipped": True, "reason": "too few vertices"}
    try:
        tets = Delaunay(v).simplices
    except Exception as exc:  # QhullError on degenerate input
        return {"skipped": False, "num_tets": 0, "degenerate": True, "reason": str(exc), "sliver_fraction": 1.0,
                "min_quality": 0.0, "passed": False}
    cent = v[tets].mean(axis=1)
    tets = tets[winding_inside(cent, v, f)]
    if len(tets) == 0:
        return {"skipped": False, "num_tets": 0, "degenerate": True, "sliver_fraction": 1.0,
                "min_quality": 0.0, "passed": False}
    p = v[tets]
    vol = np.abs(np.einsum("ti,ti->t", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))) / 6.0
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    l2 = np.stack([np.sum((p[:, a] - p[:, b]) ** 2, axis=1) for a, b in pairs], axis=1).mean(axis=1)
    q = 6.0 * np.sqrt(2.0) * vol / np.maximum(l2 ** 1.5, 1e-30)
    slivers = q < sliver_quality
    return {"skipped": False, "num_tets": int(len(tets)), "min_quality": float(q.min()),
            "median_quality": float(np.median(q)), "sliver_fraction": float(slivers.mean()),
            "min_volume_m3": float(vol.min()), "passed": bool(vol.min() > 0.0 and slivers.mean() < 0.5)}


# ---------------------------------------------------------------------------
# Gate 5: exported job bundle
# ---------------------------------------------------------------------------


def _load_job(inbox_dir: Path) -> tuple[dict, dict[str, np.ndarray]]:
    npz_path = inbox_dir / "job.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"job.npz not found in {inbox_dir}")
    with open_safe_npz(
        npz_path,
        max_compressed_bytes=DEFAULT_JOB_MAX_BYTES,
        max_uncompressed_bytes=DEFAULT_JOB_MAX_BYTES,
        max_members=DEFAULT_JOB_MAX_MEMBERS,
        max_member_bytes={"config_json": DEFAULT_MAX_META_JSON_BYTES, "ignored_self_pairs": 7168},
    ) as z:
        if "config_json" not in z:
            raise ValueError("job.npz missing required 'config_json' array.")
        if "ignored_self_pairs" in z:
            z.check_headers({"ignored_self_pairs": (np.dtype("<i4"), 2), "config_json": (np.dtype(np.uint8),1)})
        cfg_arr = np.asarray(z["config_json"])
        if cfg_arr.dtype != np.uint8 or cfg_arr.ndim != 1:
            raise ValueError(
                f"'config_json' must be a 1-D uint8 array, "
                f"got dtype={cfg_arr.dtype}, shape={cfg_arr.shape}"
            )
        cfg = json.loads(cfg_arr.tobytes().decode("utf-8"))
        arrays = {n: z[n] for n in z.files if n != "config_json"}
    if not isinstance(cfg, dict):
        raise ValueError("config_json must be a JSON object.")
    return cfg, arrays


def _check_manifest(inbox_dir: Path, errors: list[str], warnings: list[str], *, verify_hashes: bool = True) -> None:
    mpath = inbox_dir / "manifest.json"
    if not mpath.is_file():
        warnings.append("manifest.json is missing (bundle not committed yet?).")
        return
    try:
        with mpath.open("rb") as stream:
            raw = stream.read(DEFAULT_MAX_META_JSON_BYTES + 1)
        if len(raw) > DEFAULT_MAX_META_JSON_BYTES:
            raise ValueError("manifest exceeds bounded JSON size")
        data = json.loads(raw.decode("utf-8"))
        for ent in data["files"]:
            fp = (inbox_dir / ent["name"]).resolve()
            fp.relative_to(inbox_dir.resolve())
            if not fp.is_file():
                errors.append(f"manifest file missing: {ent['name']}")
            elif fp.stat().st_size != ent["size"]:
                errors.append(f"manifest size mismatch: {ent['name']}")
            elif verify_hashes:
                with fp.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest != str(ent["sha256"]).lower():
                    errors.append(f"manifest SHA-256 mismatch: {ent['name']}")
    except Exception as exc:
        errors.append(f"manifest.json unreadable or invalid: {exc}")


def _check_v060_config(cfg: dict, arrays: dict[str, np.ndarray], errors: list[str], warnings: list[str]) -> None:
    solver = cfg.get("solver", {}) or {}
    mode = str(solver.get("pin_mode", "off")).lower()
    if mode not in VALID_PIN_MODES:
        errors.append(f"solver.pin_mode {mode!r} is not one of {VALID_PIN_MODES}.")
    prf = solver.get("post_release_friction")
    if prf is not None and (not isinstance(prf, (int, float)) or not np.isfinite(prf) or prf < 0):
        errors.append("solver.post_release_friction must be null or a finite number >= 0.")
    nf = int(cfg.get("num_frames", 0) or 0)
    prfr = solver.get("post_release_frame")
    if prfr is not None and (not isinstance(prfr, int) or isinstance(prfr, bool) or prfr < 0):
        errors.append(f"solver.post_release_frame {prfr!r} must be null or an integer >= 0.")
    elif prfr is not None and nf and prfr >= nf:
        warnings.append(f"solver.post_release_frame {prfr} is at or beyond the last exported frame ({nf - 1}); "
                        "the post-release friction never takes effect.")
    gravity = solver.get("gravity", 9.81)
    if not isinstance(gravity, (int, float)) or isinstance(gravity, bool) or not np.isfinite(gravity) or gravity < 0:
        errors.append("solver.gravity must be a finite number >= 0.")
    for j, s in enumerate(cfg.get("softs", []) or []):
        gs = s.get("gravity_scale", 1.0)
        if not isinstance(gs, (int, float)) or isinstance(gs, bool) or not np.isfinite(gs) or gs < 0 or gs > 1.0:
            errors.append(f"softs[{j}].gravity_scale must be finite and in [0, 1], got {gs!r}.")
        am = str(s.get("pin_attachment_mode", "auto") or "auto")
        if am not in VALID_ATTACHMENT_MODES:
            errors.append(f"softs[{j}].pin_attachment_mode {am!r} must be one of {VALID_ATTACHMENT_MODES}.")
    for k, c in enumerate(cfg.get("cloths", []) or []):
        ps = c.get("pin_stiffness", 0.0)
        if ps is not None and (isinstance(ps, bool) or not isinstance(ps, (int, float)) or not np.isfinite(ps) or ps < 0):
            errors.append(f"cloths[{k}].pin_stiffness must be finite and >= 0.")
        ax = str(c.get("pin_axes", "XYZ"))
        if not ax or any(ch not in "XYZ" for ch in ax) or len(set(ax)) != len(ax):
            errors.append(f"cloths[{k}].pin_axes {ax!r} must be a non-repeating subset of 'XYZ'.")


def audit_exported_job_bundle(
    inbox_dir: str | Path,
    *,
    body_render_frames: np.ndarray | None = None,
    non_soft_mask: np.ndarray | None = None,
    max_samples: int = 8,
) -> dict:
    """Run every deep check on an exported ``inbox/<job_id>/`` bundle.

    Returns ``{"passed", "errors", "warnings", "metrics"}``. The proxy-divergence gate runs only
    when ``body_render_frames`` (T, Nb, 3 in NeDO coordinates, armature-only render body) and
    ``non_soft_mask`` (Nb,) are given. Rest ``cloth_tet`` clearance uses ``nedo_hybrid`` when it
    can be imported; the other checks need only NumPy/SciPy.
    """
    root = Path(inbox_dir)
    errors: list[str] = []
    warnings: list[str] = []
    metrics: dict[str, Any] = {}
    try:
        cfg, arrays = _load_job(root)
    except (ValueError, OSError, EOFError) as exc:
        # A corrupt/unsafe archive must fail closed with the public structured
        # audit receipt. Check manifest metadata only: never hash arbitrary
        # payloads or decompress again after the safe loader has rejected.
        errors.append(f"job.npz rejected by safe loader: {exc}")
        _check_manifest(root, errors, warnings, verify_hashes=False)
        warnings.append("manifest content hashes not checked after safe NPZ rejection")
        metrics["job_load"] = {"passed": False, "geometry_checks_run": False}
        return {"passed": False, "errors": errors, "warnings": warnings, "metrics": metrics}
    _check_manifest(root, errors, warnings)
    # Map the runner's explicit cloth array indices into cfg-list order for all downstream gates.
    clothes_cfg = cfg.get("cloths") or []
    if not isinstance(clothes_cfg, list) or any(not isinstance(c, dict) for c in clothes_cfg):
        return {"passed": False, "errors": [*errors, "cloths must be a list of objects"],
                "warnings": warnings, "metrics": metrics}
    indices = [c.get("index", k) for k, c in enumerate(clothes_cfg)]
    if any(type(i) is not int or i < 0 for i in indices) or len(set(indices)) != len(indices):
        return {"passed": False, "errors": [*errors, "cloth index must be a distinct nonnegative integer"],
                "warnings": warnings, "metrics": metrics}
    approved = ()
    if "initial_overlap_exemption" in cfg or "ignored_self_pairs" in arrays:
        try:
            approved = _overlap_module().rows(cfg, arrays)
            if cfg.get("initial_overlap_exemption") and approved != _bundle_overlap_rows(arrays,cfg):
                raise ValueError("initial overlap receipt disagrees with exact authored rest/F0")
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            approved = ()
            errors.append(f"Invalid initial overlap receipt: {exc}")
    if any(i != k for k, i in enumerate(indices)):
        originals = arrays
        arrays = {name: value for name, value in originals.items() if not name.startswith("cloth_")}
        for k, idx in enumerate(indices):
            for field in ("rest", "frames", "faces", "pin_mask"):
                if (name := f"cloth_{idx}_{field}") in originals:
                    arrays[f"cloth_{k}_{field}"] = originals[name]
    fallback_stiffness = (cfg.get("solver") or {}).get("stitch_stiffness", 1000.0)
    _check_v060_config(cfg, arrays, errors, warnings)

    solver = cfg.get("solver", {}) or {}
    mode = str(solver.get("pin_mode", "off")).lower()
    raw_gravity = solver.get("gravity", 9.81)
    gravity = float(raw_gravity) if isinstance(raw_gravity, (int, float)) and not isinstance(raw_gravity, bool) \
        and np.isfinite(raw_gravity) and raw_gravity >= 0 else 9.81
    softs = cfg.get("softs", []) or []
    cloths = cfg.get("cloths", []) or []
    body_frames = arrays.get("body_frames")
    body_faces = arrays.get("body_faces")
    cages: list[dict] = []

    # Gate 1: gravity sag
    sags = []
    for j, s in enumerate(softs):
        rest = arrays.get(f"soft_{j}_cage_rest")
        if rest is None or len(rest) == 0:
            continue
        depth = float(np.min(np.ptp(rest.astype(np.float64), axis=0)))
        gs_raw = s.get("gravity_scale", 1.0)
        gscale = float(gs_raw) if isinstance(gs_raw, (int, float)) and np.isfinite(gs_raw) and gs_raw >= 0 else 1.0
        sag, msg = gravity_sag_warning(f"soft_{j}", depth, float(s.get("young_modulus", 6000.0)),
                                       float(s.get("density", 1000.0)), gscale, gravity)
        sags.append({"soft": j, "sag_mm": sag, "depth_mm": depth * 1000.0})
        if msg:
            warnings.append(msg)
        am = str(s.get("pin_attachment_mode", "auto") or "auto")
        cages.append({"verts": rest, "faces": arrays.get(f"soft_{j}_cage_faces"),
                      "pin": arrays.get(f"soft_{j}_pin_mask"),
                      "attachment": am if am in VALID_ATTACHMENT_MODES else "auto"})
    metrics["gravity_sag"] = sags

    # Gate 2: proxy divergence (needs render body)
    if body_render_frames is not None and non_soft_mask is not None and body_frames is not None and body_faces is not None:
        n = min(len(body_render_frames), body_frames.shape[0])
        div = audit_proxy_body_divergence(np.asarray(body_render_frames)[:n], body_frames[:n], body_faces, non_soft_mask,
                                          max_samples=max_samples)
        metrics["proxy_divergence"] = div
        (errors if div["level"] == "error" else warnings).extend([div["message"]] if div["level"] != "ok" else [])
    else:
        metrics["proxy_divergence"] = {"skipped": True}

    # Gate 3: pinned base stretch (proxy triangles nearest to every cage's pinned vertices)
    if body_frames is not None and body_faces is not None and cages:
        bf0 = body_frames[0].astype(np.float64)
        att = []
        for c in cages:
            pin = c["pin"]
            ids = np.flatnonzero(np.asarray(pin, bool)) if pin is not None else np.arange(len(c["verts"]))
            if len(ids) == 0:
                att.append(np.zeros((0, 3), np.int64))
                continue
            near = np.unique(nearest_triangles(c["verts"][ids].astype(np.float64), bf0, body_faces)[1])
            att.append(body_faces[near])
        stretch = audit_pinned_base_stretch(body_frames, att, pin_mode=mode if mode in VALID_PIN_MODES else "audit",
                                            cage_modes=[c["attachment"] for c in cages])
        metrics["pinned_base_stretch"] = stretch
        errors.extend(stretch["errors"])
        warnings.extend(stretch["warnings"])
    else:
        metrics["pinned_base_stretch"] = {"skipped": True}

    # Gate 4: cloth pins vs cages
    if body_frames is not None and cages and cloths:
        cl_frames, cl_masks, cl_rel = [], [], []
        compliant_exempted = []
        for k, c in enumerate(cloths):
            fr = arrays.get(f"cloth_{k}_frames")
            if fr is None:
                continue
            if fr.ndim != 3 or not len(fr) or fr.shape[-1] != 3 or not np.isfinite(fr).all():
                errors.append(f"cloths[{k}] invalid cloth sample frames")
                continue
            cl_frames.append(fr)
            mask = arrays.get(f"cloth_{k}_pin_mask", np.zeros(fr.shape[1], bool))
            if is_compliant_pin_stiffness(c.get("pin_stiffness")):
                mask = np.zeros_like(mask, dtype=bool)
                compliant_exempted.append({"cloth": k, "name": c.get("name") or f"cloth_{k}",
                                           "pin_stiffness": c["pin_stiffness"]})
            cl_masks.append(mask)
            rel = c.get("pin_release_frame")
            cl_rel.append(None if rel is None else int(rel))
        if cl_frames:
            stab = audit_cloth_pin_cage_clearance(
                cl_frames, cl_masks, cl_rel, body_frames,
                [(c["verts"], c["faces"]) for c in cages if c["faces"] is not None], max_samples=max_samples * 3)
            stab["compliant_pin_exempted"] = compliant_exempted
            metrics["cloth_pin_cage_clearance"] = stab
            errors.extend(stab["errors"])
    metrics.setdefault("cloth_pin_cage_clearance", {"skipped": True})

    # Tet quality
    tet = []
    for j, c in enumerate(cages):
        if c["faces"] is None:
            continue
        q = fast_cage_tet_quality(c["verts"], c["faces"])
        q["soft"] = j
        tet.append(q)
        if not q.get("skipped") and not q.get("passed", True):
            warnings.append(f"Soft cage {j}: fast tet quality is poor (min quality {q.get('min_quality', 0):.3f}, "
                            f"{q.get('sliver_fraction', 1.0) * 100:.0f}% slivers); remesh or raise cage voxel size.")
    metrics["tet_quality"] = tet

    # Rest cloth_tet / cloth_cloth
    rest_rep: dict[str, Any] = {"cloth_tet": [], "cloth_cloth": []}
    try:
        from nedo_hybrid.sanitizer import check_cloth_body_clearance
    except Exception:
        check_cloth_body_clearance = None
        rest_rep["skipped"] = "nedo_hybrid not importable"
    if check_cloth_body_clearance is not None:
        gap = 0.5 * float(solver.get("cloth_contact_radius", 0.005))
        for k, _c in enumerate(cloths):
            crest = arrays.get(f"cloth_{k}_rest")
            if crest is None or len(crest) == 0:
                continue
            for j, c in enumerate(cages):
                if c["faces"] is None:
                    continue
                try:
                    r = check_cloth_body_clearance(crest, c["verts"], c["faces"], min_gap=0.0)
                except Exception as exc:
                    warnings.append(f"cloth {k} vs soft cage {j} rest check failed to run: {exc}")
                    continue
                rest_rep["cloth_tet"].append({"cloth": k, "soft": j, "min_clearance_mm": r["min_clearance"] * 1000.0,
                                              "penetrating": r["penetrating_count"]})
                if r["penetrating_count"] > 0:
                    errors.append(f"Rest pose: {r['penetrating_count']} vertices of cloth {k} start inside soft cage {j} "
                                  f"(max {r['max_penetration_mm']:.1f} mm); push the garment outward.")
                elif r["min_clearance"] < gap:
                    warnings.append(f"Rest pose: cloth {k} is only {r['min_clearance'] * 1000:.2f} mm from soft cage {j}.")
    for a in range(len(cloths)):
        for b in range(a + 1, len(cloths)):
            ra, rb = arrays.get(f"cloth_{a}_rest"), arrays.get(f"cloth_{b}_rest")
            fb = arrays.get(f"cloth_{b}_faces")
            if ra is None or rb is None or fb is None or len(ra) == 0:
                continue
            d = float(points_to_surface_distance(ra.astype(np.float64), rb.astype(np.float64), fb).min())
            rest_rep["cloth_cloth"].append({"a": a, "b": b, "min_distance_mm": d * 1000.0})
            if d < 0.5 * float(solver.get("cloth_contact_radius", 0.005)):
                warnings.append(f"Rest pose: cloth {a} and cloth {b} are only {d * 1000:.2f} mm apart "
                                "(contact radius overlap); expect initial contact forces.")
    metrics["rest_overlap"] = rest_rep

    # Gate 5: exact rest-pose triangle intersections (cloth-cloth, cloth-cage, cloth-proxy)
    c_rests, c_faces, c_ids = [], [], []
    for k in range(len(cloths)):
        r, f = arrays.get(f"cloth_{k}_rest"), arrays.get(f"cloth_{k}_faces")
        if r is not None and f is not None and len(r) and len(f):
            c_rests.append(np.asarray(r, dtype=np.float32))
            c_faces.append(f)
            c_ids.append(k)
    cross = cfg.get("cross_stitches")
    sewn = _bundle_rest_seams(cloths, c_ids, [] if cross is None else cross, c_rests, c_faces,
                             [arrays.get(f"cloth_{k}_frames") for k in c_ids], fallback_stiffness, errors)
    if c_rests:
        proxy_ent = (body_frames[0], body_faces) if body_frames is not None and body_faces is not None else None
        inter = audit_rest_intersections(
            c_rests, c_faces, [(c["verts"], c["faces"]) for c in cages if c["faces"] is not None], proxy_ent,
            sewn_pairs=sewn, cloth_indices=[indices[k] for k in c_ids] if approved else c_ids,
            ignored_self_pairs=approved,certify_separation=bool(approved),
            cloth_names=[cloths[k].get("name") or f"cloth_{k}" for k in c_ids])
        metrics["rest_intersections"] = inter
        errors.extend(inter["errors"])
    else:
        metrics["rest_intersections"] = {"skipped": True}
    return {"passed": not errors, "errors": errors, "warnings": warnings, "metrics": metrics}


# ---------------------------------------------------------------------------
# Blender scene adapter
# ---------------------------------------------------------------------------


def _cross_stitch_pairs_scene(settings, cloth_items, cloth_rest_nedo: list[np.ndarray], frame_start: int, k_pre: int = 0) -> list:
    """Sewn vertex pairs ``[(cloth_a, cloth_b, pairs)]`` of the scene's cross stitches (best effort)."""
    if not (getattr(settings, "cross_stitch_items", None) or []):
        return []
    from .exporter import export_cross_stitches

    arrays = {f"cloth_{i}_rest": r for i, r in enumerate(cloth_rest_nedo)}
    out = []
    for st in export_cross_stitches(settings, cloth_items, arrays, frame_start):
        breaking = st.get("break_frame")
        if breaking is not None:
            breaking += k_pre
        if _frame_closed(breaking, seam=False):
            out.append((int(st["cloth_a"]), int(st["cloth_b"]), np.asarray(st["pairs"], dtype=np.int64)))
    return out


def run_deep_preflight_scene(
    context,
    settings,
    *,
    max_samples: int = 6,
    include_gravity_warnings: bool = True,
) -> tuple[list[str], list[str], dict]:
    """Sample keyframes from the live scene and run all five gates. Returns ``(errors, warnings, metrics)``.

    ``metrics`` always holds ``gravity_sag``, ``proxy_divergence``, ``pinned_base_stretch``,
    ``cloth_pin_cage_clearance`` and ``rest_intersections`` (``{"skipped": True, ...}`` when a gate
    does not apply). ``include_gravity_warnings=False`` still records ``metrics["gravity_sag"]`` but
    does not append Gate 1 warnings (the caller already reported them).

    Gate 2 compares the armature-only render body (``NeDO_*`` caches muted) with the proxy over the
    soft-free (``target_vgroup == 0``) body vertices that lie > 6 mm from any soft-weighted vertex
    and, for a cropped collider (``nedo_collider_scope`` != ``FULL_BODY``), inside the proxy's
    covered region. Gate 3 resolves the attachment mode per cage.
    """
    import bpy  # noqa: F401  (Blender only)

    from .exporter import _eval_object_world_nedo, _extract_vgroup_weights, pin_release_frame_to_job
    from .proxy_collider import disable_export_modifiers, restore_modifiers
    from .preroll import PoseRamp, count

    errors: list[str] = []
    warnings: list[str] = []
    metrics: dict[str, Any] = {}
    scene = context.scene
    f0, f1 = int(settings.frame_start), int(settings.frame_end)
    k_pre = count(getattr(settings, "preroll_frames", 0))
    num_frames = f1 - f0 + 1 + k_pre
    sample_t = _sample_indices(num_frames, max_samples)
    proxy, body = settings.proxy_collider, settings.body_object
    softs = list(settings.soft_items)
    cloth_slots = [(i, c) for i, c in enumerate(settings.cloth_items) if c.obj is not None]
    clothes = [c for _, c in cloth_slots]
    objs = [o for o in [proxy, body, *[c.obj for c in clothes], *[s.cage_obj for s in softs],
                        *[s.target_body_obj for s in softs]] if o is not None]
    saved = disable_export_modifiers(objs)
    orig_frame, orig_subframe = scene.frame_current, float(scene.frame_subframe)
    ramp = PoseRamp(context) if k_pre else None
    try:
        proxy_f, body_f = [], []
        cloth_f: list[list[np.ndarray]] = [[] for _ in clothes]
        cloth_tris: list[np.ndarray | None] = [None for _ in clothes]
        faces = None
        for t in sample_t:
            if t == 0:
                scene.frame_set(f0)
                if ramp is not None:
                    try:
                        ramp.open(objs)
                    except ValueError as exc:
                        errors.append(str(exc))
                        for gate in ("gravity_sag", "proxy_divergence", "pinned_base_stretch",
                                     "cloth_pin_cage_clearance", "rest_intersections"):
                            metrics[gate] = {"skipped": True, "reason": str(exc)}
                        return errors, warnings, metrics
            elif t < k_pre:
                ramp.set_sample(int(t), k_pre)
            else:
                if ramp is not None:
                    ramp.close()
                    ramp = None
                scene.frame_set(f0 + int(t) - k_pre)
            dg = context.evaluated_depsgraph_get()
            if t == 0:
                cage_rest = [_eval_object_world_nedo(s.cage_obj, dg, extract_tris=True) for s in softs]
            pv, _inv, tri = _eval_object_world_nedo(proxy, dg, extract_tris=(faces is None))
            faces = tri if faces is None else faces
            proxy_f.append(pv)
            if body is not None:
                body_f.append(_eval_object_world_nedo(body, dg)[0])
            for i, c in enumerate(clothes):
                cv, _ci, ctri = _eval_object_world_nedo(
                    c.obj, dg, require_orig_vert_count=True, extract_tris=(cloth_tris[i] is None))
                cloth_f[i].append(cv)
                if cloth_tris[i] is None:
                    cloth_tris[i] = ctri
    finally:
        try:
            if ramp is not None:
                ramp.close()
        finally:
            restore_modifiers(saved)
            scene.frame_set(orig_frame, subframe=orig_subframe)

    proxy_a = np.stack(proxy_f)
    # Gate 1
    min_clear = []
    for j, (s, (cv, _i, _t)) in enumerate(zip(softs, cage_rest)):
        depth = float(np.min(np.ptp(cv.astype(np.float64), axis=0)))
        sag, msg = gravity_sag_warning(s.cage_obj.name, depth, float(s.young_modulus), float(s.density),
                                       float(getattr(s, "gravity_scale", 1.0)))
        min_clear.append({"soft": j, "sag_mm": sag})
        if msg and include_gravity_warnings:
            warnings.append(msg)
    metrics["gravity_sag"] = min_clear
    # Gate 2
    metrics["proxy_divergence"] = {"skipped": True}
    if body_f and faces is not None:
        w = np.zeros(len(body.data.vertices), dtype=np.float32)
        for s in softs:
            if s.target_body_obj == body and s.target_vgroup:
                w = np.maximum(w, _extract_vgroup_weights(body, s.target_vgroup))
        recess_vg = str(getattr(settings, "recess_vgroup", "") or "")
        if recess_vg and recess_vg in body.vertex_groups:
            w = np.maximum(w, _extract_vgroup_weights(body, recess_vg))
        raw_recess_regions = proxy.get("nedo_recess_regions_json")
        if isinstance(raw_recess_regions, str) and raw_recess_regions.strip():
            try:
                for reg in json.loads(raw_recess_regions):
                    rvg = str(reg.get("vgroup", "") or "") if isinstance(reg, dict) else ""
                    if rvg and rvg in body.vertex_groups:
                        w = np.maximum(w, _extract_vgroup_weights(body, rvg))
            except Exception:
                pass
        body_a = np.stack(body_f)
        if body_a.shape[1] == w.shape[0]:
            scope = str(proxy.get("nedo_collider_scope", "FULL_BODY") or "FULL_BODY").upper()
            covered = None
            if scope != "FULL_BODY":
                covered = decode_coverage_mask(proxy.get("nedo_collider_coverage_b64"), w.shape[0])
                if covered is not None and int(proxy.get("nedo_collider_coverage_nverts", w.shape[0])) != w.shape[0]:
                    covered = None
            mask = resolve_non_soft_audit_mask(body_a[0], w, proxy_rest=proxy_a[0], collider_scope=scope,
                                               covered_mask=covered)
            if mask.any():
                # Fast rest-pose interior cavity classification (only tests verts >6mm from proxy surface)
                rest_inside: np.ndarray | None = None
                try:
                    from mathutils import Vector as _Vec
                    from mathutils.bvhtree import BVHTree as _BVHTree
                    from .proxy_collider import bvh_is_inside as _bvh_is_inside

                    pts_m0 = body_a[0][mask]
                    d0_pre = points_to_surface_distance(pts_m0, proxy_a[0], faces) * 1000.0
                    rest_inside = np.zeros(len(pts_m0), dtype=bool)
                    cand_in = np.flatnonzero(d0_pre > 6.0)
                    if len(cand_in) > 0:
                        bvh_p0 = _BVHTree.FromPolygons(
                            [_Vec(p) for p in proxy_a[0]],
                            [tuple(int(i) for i in f) for f in faces],
                        )
                        for ci in cand_in:
                            rest_inside[ci] = bool(_bvh_is_inside(bvh_p0, _Vec(pts_m0[ci])))
                except Exception:
                    rest_inside = None

                near_soft: np.ndarray | None = None
                soft_pts0 = body_a[0][w > 1.0e-4]
                if len(soft_pts0) > 0:
                    near_soft = _min_dist(body_a[0][mask], soft_pts0) <= 0.25

                div = audit_proxy_body_divergence(
                    body_a,
                    proxy_a,
                    faces,
                    mask,
                    rest_inside_mask=rest_inside,
                    near_soft_mask=near_soft,
                )
                div["collider_scope"] = scope
                div["covered_mask_used"] = covered is not None
                metrics["proxy_divergence"] = div
                if div["level"] != "ok":
                    (errors if div["level"] == "error" else warnings).append(div["message"])
    # Gate 3
    mode = str(getattr(settings, "pin_mode", "OFF")).lower()
    metrics["pinned_base_stretch"] = {"skipped": True}
    att, att_modes = [], []
    for s, (cv, _i, _t) in zip(softs, cage_rest):
        pin = _extract_vgroup_weights(s.cage_obj, s.pin_vgroup) > 0.0
        pts = cv[pin] if pin.any() else cv
        near = np.unique(nearest_triangles(pts.astype(np.float64), proxy_a[0].astype(np.float64), faces)[1])
        att.append(faces[near])
        att_modes.append(str(getattr(s, "pin_attachment_mode", "auto") or "auto").lower())
    if att:
        st = audit_pinned_base_stretch(proxy_a, att, pin_mode=mode, cage_modes=att_modes)
        metrics["pinned_base_stretch"] = st
        errors.extend(st["errors"])
        warnings.extend(st["warnings"])
    # Gate 4
    owned_cloth_proxies: list[str] = []
    if __package__:
        try:
            from .cloth_proxy import RECOVERY_OP_RESTORE_CLOTH_SOURCES, is_owned_cloth_proxy
            owned_cloth_proxies = [c.obj.name for c in clothes if is_owned_cloth_proxy(c.obj)]
        except Exception:
            RECOVERY_OP_RESTORE_CLOTH_SOURCES = "nedo.restore_cloth_sources"
    else:
        RECOVERY_OP_RESTORE_CLOTH_SOURCES = "nedo.restore_cloth_sources"
    if owned_cloth_proxies:
        metrics["owned_cloth_proxies"] = list(owned_cloth_proxies)

    metrics["cloth_pin_cage_clearance"] = {"skipped": True}
    if softs and clothes:
        masks = [(_extract_vgroup_weights(c.obj, c.pin_vgroup) > 0.0) if c.pin_vgroup and c.pin_vgroup in c.obj.vertex_groups
                 else np.zeros(len(c.obj.data.vertices), bool) for c in clothes]
        compliant_exempted = []
        for i, c in enumerate(clothes):
            if is_compliant_pin_stiffness(getattr(c, "pin_stiffness", None)):
                masks[i] = np.zeros_like(masks[i], dtype=bool)
                compliant_exempted.append({"cloth": cloth_slots[i][0], "name": c.obj.name,
                                           "pin_stiffness": float(c.pin_stiffness)})
        rels = [pin_release_frame_to_job(getattr(c, "pin_release_frame", -1), f0) for c in clothes]
        rels = [rel + k_pre if rel is not None else None for rel in rels]
        stab = audit_cloth_pin_cage_clearance(
            [np.stack(cf) for cf in cloth_f], masks, rels, proxy_a,
            [(cv, tr) for cv, _i, tr in cage_rest], frame_indices=sample_t)
        stab["compliant_pin_exempted"] = compliant_exempted
        if owned_cloth_proxies and stab.get("errors"):
            stab["proxy_readonly"] = True
            stab["recovery_op"] = RECOVERY_OP_RESTORE_CLOTH_SOURCES
        metrics["cloth_pin_cage_clearance"] = stab
        errors.extend(stab["errors"])
    # Gate 5: local tet quality + exact rest-pose triangle intersections
    metrics["rest_intersections"] = {"skipped": True}
    tet = []
    for j, (cv, _i, tr) in enumerate(cage_rest):
        if tr is None:
            continue
        q = fast_cage_tet_quality(cv, tr)
        q["soft"] = j
        tet.append(q)
        if not q.get("skipped") and not q.get("passed", True):
            warnings.append(f"Soft cage {j}: fast tet quality is poor (min quality {q.get('min_quality', 0):.3f}, "
                            f"{q.get('sliver_fraction', 1.0) * 100:.0f}% slivers); remesh or raise cage voxel size.")
    metrics["tet_quality"] = tet
    if clothes:
        rests = [cf[0] for cf in cloth_f]
        try:
            if getattr(settings, "cross_stitch_items", ()) and len(cloth_slots) != len(settings.cloth_items):
                raise ValueError("empty cloth slots make cross-stitch target indices ambiguous")
            sewn = _cross_stitch_pairs_scene(settings, clothes, rests, f0, k_pre)
        except Exception as exc:  # stitches are validated elsewhere; never let them hide the geometry check
            sewn = []
            errors.append(f"Rest intersection check ignored cross-stitch exclusions: {exc}")
        from .cloth_controls import _seam_opening, _weights, _pair_seam
        for i, c in enumerate(clothes):
            try:
                a, b = getattr(c, "seam_group_a", ""), getattr(c, "seam_group_b", "")
                opening = _seam_opening(getattr(c, "seam_open_frame", -1))
                if not (a or b or opening >= 0):
                    continue
                sides = [np.flatnonzero(_weights(c.obj, group) > 0) for group in (a, b)]
                pairs = np.asarray(_pair_seam(rests[i], *sides), dtype=np.int64)
                if not _boundary_seam(np.asarray(cloth_tris[i]), pairs):
                    raise ValueError("invalid split seam boundary")
                opening_job = max(0, opening - f0) + k_pre if opening >= 0 else None
                if _frame_closed(opening_job, seam=True):
                    sewn.append((i, i, pairs))
            except (TypeError, ValueError, IndexError) as exc:
                errors.append(f"Rest intersection check ignored seam exclusions for {c.obj.name!r}: {exc}")
        approved = ()
        if getattr(settings, "initial_overlap_exemption", False):
            try:
                approved = _collect_overlap_rows(rests,rests,cloth_tris,[i for i,_ in cloth_slots],sewn_pairs=sewn)
            except (TypeError, ValueError, IndexError) as exc:
                errors.append(f"Invalid initial overlap candidate: {exc}")
        inter = audit_rest_intersections(
            rests, cloth_tris, [(cv, tr) for cv, _i, tr in cage_rest if tr is not None], (proxy_a[0], faces),
            sewn_pairs=sewn, ignored_self_pairs=approved, certify_separation=bool(approved),
            cloth_indices=[i for i, _ in cloth_slots], cloth_names=[c.obj.name for c in clothes])
        if owned_cloth_proxies and inter.get("errors"):
            inter["proxy_readonly"] = True
            inter["recovery_op"] = RECOVERY_OP_RESTORE_CLOTH_SOURCES
        metrics["rest_intersections"] = inter
        errors.extend(inter["errors"])
    return errors, warnings, metrics



def _paired_segment_distance(p0,p1,q0,q1):
    """Exact segment/segment distance: four boundaries plus interior stationary point."""
    u,v,w=p1-p0,q1-q0,p0-q0
    dot=lambda a,b:np.einsum("ij,ij->i",a,b)
    a,b,c,d,e=dot(u,u),dot(u,v),dot(v,v),dot(u,w),dot(v,w)
    def pseg(p,x,y):
        r=y-x;q=np.clip(dot(p-x,r)/np.maximum(dot(r,r),1.e-30),0.,1.)
        return np.linalg.norm(p-x-q[:,None]*r,axis=1)
    best=np.minimum.reduce((pseg(p0,q0,q1),pseg(p1,q0,q1),pseg(q0,p0,p1),pseg(q1,p0,p1)))
    den=a*c-b*b
    valid=den>1.e-28
    s=np.divide(b*e-c*d,den,out=np.zeros_like(den),where=valid)
    t=np.divide(a*e-b*d,den,out=np.zeros_like(den),where=valid)
    good=valid&(s>=0)&(s<=1)&(t>=0)&(t<=1)
    interior=np.linalg.norm(w+s[:,None]*u-t[:,None]*v,axis=1)
    return np.minimum(best,np.where(good,interior,np.inf))


def exact_mesh_clearance_gate(cloth_vertices,cloth_faces,target_vertices,target_faces,*,minimum_m,require_closed=False,certify_separation=False):
    """Conservative threshold proof in meters: all potentially near triangles.

    Includes both point-face directions, all nine edge-edge combinations and
    exact triangle crossing. Open targets only certify local oriented-nearest
    signs and surface separation; no closed-volume claim is made.
    """
    a=np.asarray(cloth_vertices,dtype=np.float64);b=np.asarray(target_vertices,dtype=np.float64)
    f=np.asarray(cloth_faces,dtype=np.int64);g=np.asarray(target_faces,dtype=np.int64)
    length=float(minimum_m)
    if not np.isfinite(length) or length<=0:raise ValueError("Invalid clearance threshold.")
    for v,t in ((a,f),(b,g)):
        if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or t.ndim!=2 or t.shape[1]!=3 or not len(t) or t.min()<0 or t.max()>=len(v):
            raise ValueError("Invalid actual clearance geometry.")
        if np.any(np.linalg.norm(np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]),axis=1)<=1.e-14):
            raise ValueError("Degenerate actual clearance triangle.")
    edges=np.concatenate((g[:,[0,1]],g[:,[1,2]],g[:,[2,0]]))
    canonical=np.sort(edges,axis=1);_,inv,counts=np.unique(canonical,axis=0,return_inverse=True,return_counts=True)
    direction=np.where(edges[:,0]<edges[:,1],1,-1)
    closed=bool(np.all(counts==2) and not np.any(np.bincount(inv,weights=direction)))
    if require_closed and not closed:
        raise ValueError("A soft cage must be a closed consistently oriented target for signed clearance.")
    if closed:
        inside=winding_inside(a,b,g)
        sign_scope="closed oriented target winding"
        if np.any(inside):
            return {"passed":False,"minimum_m":length,"target_closed":True,"sign_scope":sign_scope,"inside_vertices":int(np.sum(inside)),"witness_vertex":int(np.flatnonzero(inside)[0])}
    else:
        dist,tri=nearest_triangles(a,b,g);near=dist<=max(4*length,.01)
        t=b[g[tri[near]]]
        if len(t):
            normals=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
            # Sign relative to the plane of the nearest actual triangle.
            signed=np.einsum("ij,ij->i",a[near]-t[:,0],normals)/np.linalg.norm(normals,axis=1)
            bad=signed< -1.e-7
            if np.any(bad):
                return {"passed":False,"minimum_m":length,"target_closed":False,
                        "sign_scope":"open local nearest triangle only; global inside not certified",
                        "negative_local_vertices":int(bad.sum()),"witness_vertex":int(np.flatnonzero(near)[np.flatnonzero(bad)[0]])}
        sign_scope="open local nearest triangle only; global inside not certified"
    origin=b.mean(axis=0);ta=(a-origin)[f];tb=(b-origin)[g]
    lo_a,hi_a,lo_b,hi_b=ta.min(1),ta.max(1),tb.min(1),tb.max(1)
    order=np.argsort(lo_b[:,0],kind="stable");lo=lo_b[order];hi=hi_b[order]
    max_width=float(np.max(hi[:,0]-lo[:,0]));tested=0;best=float("inf")
    # Expand by outward floating margin; exact distances below the threshold
    # (including a conservative 1nm rounding allowance) fail.
    cap=length+1.e-9
    for i in range(len(ta)):
        start=np.searchsorted(lo[:,0],lo_a[i,0]-max_width-cap,side="left")
        end=np.searchsorted(lo[:,0],hi_a[i,0]+cap,side="right")
        for pos in range(start,end,16384):
            sel=slice(pos,min(end,pos+16384))
            mask=np.all(hi[sel]>=lo_a[i]-cap,axis=1)&np.all(lo[sel]<=hi_a[i]+cap,axis=1)
            ids=order[sel][mask]
            if not len(ids):continue
            x=np.broadcast_to(ta[i],(len(ids),3,3));y=tb[ids]
            tested+=len(ids)
            cross=triangle_pairs_intersect(x,y,eps=1.e-9,certify_separation=certify_separation)
            if np.any(cross):
                return {"passed":False,"minimum_m":length,"target_closed":closed,"sign_scope":sign_scope,"tested_pairs":tested,"distance_m":0.,"witness_faces":[i,int(ids[np.flatnonzero(cross)[0]])],"intersection":True}
            ds=[point_triangle_distance(x[:,j],y[:,0],y[:,1],y[:,2]) for j in range(3)]
            ds.extend(point_triangle_distance(y[:,j],x[:,0],x[:,1],x[:,2]) for j in range(3))
            ds.extend(_paired_segment_distance(x[:,j],x[:,(j+1)%3],y[:,k],y[:,(k+1)%3]) for j in range(3) for k in range(3))
            d=np.minimum.reduce(ds);j=int(np.argmin(d));best=min(best,float(d[j]))
            if not np.isfinite(d).all():raise ValueError("Nonfinite mesh clearance computation.")
            if d[j]<cap:
                return {"passed":False,"minimum_m":length,"target_closed":closed,"sign_scope":sign_scope,"tested_pairs":tested,"distance_m":float(d[j]),"witness_faces":[i,int(ids[j])],"intersection":False}
    return {"passed":True,"minimum_m":length,"target_closed":closed,"sign_scope":sign_scope,
            "tested_pairs":tested,"minimum_tested_distance_m":best if np.isfinite(best) else None,
            "certified_lower_bound_m":length}

