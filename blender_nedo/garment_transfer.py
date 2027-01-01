# SPDX-License-Identifier: Apache-2.0
"""Thin-layer soft follower and sim-proxy upsampler (v0.6.0).

The numerical core is pure NumPy (SciPy is used when available, with exact NumPy fallbacks), so
every function above the ``Blender helpers`` section runs and is unit-tested outside Blender.

* ``upsample_grid_pc2``: C2 bicubic (not-a-knot) upsampling of a subsampled ribbon grid.
* ``build_subsampled_ribbon_grid``: row/column subsampling that keeps corners and seam rows.
* ``compute_thin_follower_frames``: carries soft-body flesh displacement onto a thin tight layer
  (stocking) with k-NN inverse-distance weights, without ``SURFACE_DEFORM`` (which fails with
  ``Target contains concave polygons -> is_bound=False`` on soft anatomical targets).
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Sequence

import numpy as np

try:  # Blender only; every function outside the "Blender helpers" section is bpy-free.
    import bpy  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - exercised by plain pytest
    bpy = None  # type: ignore[assignment]

try:
    from scipy.interpolate import CubicSpline as _CubicSpline
    from scipy.spatial import cKDTree as _cKDTree
except Exception:  # pragma: no cover - Blender's bundled Python has no SciPy
    _CubicSpline = None
    _cKDTree = None

RELEASE_FADE_FRAMES = 6
_PC2_MAGIC = b"POINTCACHE2\x00"
_PC2_HEADER = struct.Struct("<12siiffi")


# ---------------------------------------------------------------------------
# Small numerical helpers
# ---------------------------------------------------------------------------


def _smoothstep(t: np.ndarray | float) -> np.ndarray | float:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _not_a_knot_operator_numpy(knots: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    """Dense linear operator ``M`` (len(x_eval) x n) with ``y_eval = M @ y`` for a not-a-knot spline."""
    x = np.asarray(knots, dtype=np.float64)
    xe = np.asarray(x_eval, dtype=np.float64)
    n = len(x)
    if n == 2:
        t = (xe - x[0]) / (x[1] - x[0])
        op = np.zeros((len(xe), 2))
        op[:, 0] = 1.0 - t
        op[:, 1] = t
        return op
    if n == 3:  # parabola through three points (what SciPy does for not-a-knot, n == 3)
        op = np.zeros((len(xe), 3))
        for j in range(3):
            others = [i for i in range(3) if i != j]
            val = np.ones_like(xe)
            for i in others:
                val *= (xe - x[i]) / (x[j] - x[i])
            op[:, j] = val
        return op
    dx = np.diff(x)
    # slope[i] = (y[i+1]-y[i])/dx[i] as a linear map of y: D (n-1 x n)
    d_mat = np.zeros((n - 1, n))
    idx = np.arange(n - 1)
    d_mat[idx, idx] = -1.0 / dx
    d_mat[idx, idx + 1] = 1.0 / dx
    a_mat = np.zeros((n, n))
    b_mat = np.zeros((n, n - 1))  # rhs = b_mat @ slope
    for i in range(1, n - 1):
        a_mat[i, i - 1] = dx[i]
        a_mat[i, i] = 2.0 * (dx[i - 1] + dx[i])
        a_mat[i, i + 1] = dx[i - 1]
        b_mat[i, i - 1] = 3.0 * dx[i]
        b_mat[i, i] = 3.0 * dx[i - 1]
    d0 = x[2] - x[0]
    a_mat[0, 0] = dx[1]
    a_mat[0, 1] = d0
    b_mat[0, 0] = (dx[0] + 2.0 * d0) * dx[1] / d0
    b_mat[0, 1] = dx[0] ** 2 / d0
    d1 = x[-1] - x[-3]
    a_mat[-1, -2] = d1
    a_mat[-1, -1] = dx[-2]
    b_mat[-1, -2] = dx[-1] ** 2 / d1
    b_mat[-1, -1] = (2.0 * d1 + dx[-1]) * dx[-2] / d1
    # slopes s = A^-1 B D y
    s_op = np.linalg.solve(a_mat, b_mat @ d_mat)  # (n x n)
    seg = np.clip(np.searchsorted(x, xe, side="right") - 1, 0, n - 2)
    h = dx[seg]
    t = (xe - x[seg]) / h
    h00 = 2 * t**3 - 3 * t**2 + 1
    h10 = t**3 - 2 * t**2 + t
    h01 = -2 * t**3 + 3 * t**2
    h11 = t**3 - t**2
    op = np.zeros((len(xe), n))
    rows = np.arange(len(xe))
    op[rows, seg] += h00
    op[rows, seg + 1] += h01
    op += (h10 * h)[:, None] * s_op[seg]
    op += (h11 * h)[:, None] * s_op[seg + 1]
    return op


def spline_upsample_operator(knots: Sequence[int] | np.ndarray, n_dst: int) -> np.ndarray:
    """Return the ``(n_dst, len(knots))`` operator mapping knot values to a not-a-knot cubic spline.

    Uses ``scipy.interpolate.CubicSpline(bc_type="not-a-knot")`` when SciPy is importable and an
    equivalent dense NumPy solve otherwise. The operator is exact (identity) at the knots.
    """
    kn = np.asarray(knots, dtype=np.float64)
    xe = np.arange(int(n_dst), dtype=np.float64)
    if _CubicSpline is not None:
        op = np.asarray(_CubicSpline(kn, np.eye(len(kn)), bc_type="not-a-knot", axis=0)(xe))
    else:
        op = _not_a_knot_operator_numpy(kn, xe)
    # Snap exact knot rows so endpoint preservation is bit-exact irrespective of the backend.
    for j, kid in enumerate(np.asarray(knots, dtype=np.int64)):
        op[int(kid)] = 0.0
        op[int(kid), j] = 1.0
    return op


def _knn(query: np.ndarray, ref: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """k nearest neighbours of ``query`` in ``ref`` -> (indices (Q,k), distances (Q,k)), sorted."""
    k = int(min(max(k, 1), len(ref)))
    if _cKDTree is not None:
        dist, idx = _cKDTree(ref).query(query, k=k)
        if k == 1:
            dist, idx = dist[:, None], idx[:, None]
        return np.asarray(idx, dtype=np.int64), np.asarray(dist, dtype=np.float64)
    idx_out = np.empty((len(query), k), dtype=np.int64)
    dist_out = np.empty((len(query), k), dtype=np.float64)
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
        part = np.argpartition(d2, k - 1, axis=1)[:, :k] if k < len(ref_c) else np.tile(np.arange(k), (len(q), 1))
        # Exact squared distances of the selected candidates from direct differences.
        diff = q[:, None, :] - ref_c[part]
        pd = np.einsum("qkc,qkc->qk", diff, diff)
        order = np.argsort(pd, axis=1, kind="stable")
        idx_out[s : s + step] = np.take_along_axis(part, order, axis=1)
        dist_out[s : s + step] = np.sqrt(np.take_along_axis(pd, order, axis=1))
    return idx_out, dist_out


# ---------------------------------------------------------------------------
# 1. Sim-proxy upsampling
# ---------------------------------------------------------------------------


def _component_ids(comps: int | Sequence, nr: int, nw: int, n_total: int, what: str) -> np.ndarray:
    """Return ``(C, nr, nw)`` flat vertex ids of every grid component (row-major inside a component)."""
    per = int(nr) * int(nw)
    if isinstance(comps, (int, np.integer)):
        c = int(comps)
        if c < 1:
            raise ValueError(f"comps must be >= 1, got {comps}.")
        if c * per != int(n_total):
            raise ValueError(f"{what}: {c} components of {nr}x{nw} need {c * per} vertices, got {n_total}.")
        return (np.arange(c)[:, None] * per + np.arange(per)[None, :]).reshape(c, nr, nw)
    arrs = [np.asarray(a, dtype=np.int64).reshape(-1) for a in comps]
    if not arrs or any(len(a) != per for a in arrs):
        raise ValueError(f"{what}: every component must list exactly {per} vertex ids ({nr}x{nw}).")
    ids = np.stack(arrs).reshape(len(arrs), nr, nw)
    flat = np.sort(ids.reshape(-1))
    if len(flat) != int(n_total) or not np.array_equal(flat, np.arange(int(n_total))):
        raise ValueError(f"{what}: component ids must be a permutation of range({n_total}).")
    return ids


def _validate_knots(ids: Sequence[int] | np.ndarray, n_sim: int, n_dst: int, name: str) -> np.ndarray:
    arr = np.asarray(ids)
    if arr.ndim != 1 or len(arr) != int(n_sim):
        raise ValueError(f"{name} must be a 1-D array of length {n_sim}, got shape {arr.shape}.")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must contain integers.")
    arr = arr.astype(np.int64)
    if len(arr) < 2 or np.any(np.diff(arr) <= 0):
        raise ValueError(f"{name} must be strictly increasing with at least 2 entries.")
    if arr[0] != 0 or arr[-1] != int(n_dst) - 1:
        raise ValueError(f"{name} must start at 0 and end at {int(n_dst) - 1} (corners/seam rows are preserved).")
    return arr


def upsample_grid_pc2(
    sim_frames: np.ndarray,
    comps: int | Sequence,
    nr_sim: int,
    nw_sim: int,
    nr_dst: int,
    nw_dst: int,
    row_ids: Sequence[int] | np.ndarray,
    col_ids: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Upsample a subsampled ribbon-grid animation to the dense grid with C2 bicubic splines.

    ``sim_frames`` is ``(T, C*nr_sim*nw_sim, 3)``; each of the ``C`` components (``comps`` may be a
    count or a list of dense-grid vertex-id arrays) is a row-major ``nr_sim x nw_sim`` grid whose
    rows/columns sit at dense grid positions ``row_ids`` / ``col_ids``. The result is
    ``(T, C*nr_dst*nw_dst, 3)`` float32. Not-a-knot cubic splines run along the length (rows) and
    width (columns) axes; sim vertices are reproduced exactly, polynomial surfaces up to cubic
    order are reproduced exactly, and the surface is C2 across rows and columns.
    """
    frames = np.asarray(sim_frames)
    if frames.ndim != 3 or frames.shape[2] != 3:
        raise ValueError(f"sim_frames must have shape (T, N, 3), got {frames.shape}.")
    if not np.all(np.isfinite(frames)):
        raise ValueError("sim_frames contains NaN/Inf.")
    nr_sim, nw_sim, nr_dst, nw_dst = (int(v) for v in (nr_sim, nw_sim, nr_dst, nw_dst))
    if min(nr_sim, nw_sim) < 2 or nr_dst < nr_sim or nw_dst < nw_sim:
        raise ValueError("Require 2 <= nr_sim <= nr_dst and 2 <= nw_sim <= nw_dst.")
    rows = _validate_knots(row_ids, nr_sim, nr_dst, "row_ids")
    cols = _validate_knots(col_ids, nw_sim, nw_dst, "col_ids")
    n_sim_total = frames.shape[1]
    sim_ids = _component_ids(int(comps) if isinstance(comps, (int, np.integer)) else len(comps),
                             nr_sim, nw_sim, n_sim_total, "sim_frames")
    n_comp = sim_ids.shape[0]
    dst_ids = _component_ids(comps, nr_dst, nw_dst, n_comp * nr_dst * nw_dst, "dst grid")

    op_r = spline_upsample_operator(rows, nr_dst)  # (nr_dst, nr_sim)
    op_c = spline_upsample_operator(cols, nw_dst)  # (nw_dst, nw_sim)
    out = np.empty((frames.shape[0], n_comp * nr_dst * nw_dst, 3), dtype=np.float32)
    for t in range(frames.shape[0]):
        grid = frames[t].astype(np.float64)[sim_ids]  # (C, nr_sim, nw_sim, 3)
        up = np.einsum("ar,crwx->cawx", op_r, grid, optimize=True)
        up = np.einsum("bw,cawx->cabx", op_c, up, optimize=True)
        out[t, dst_ids.reshape(-1)] = up.reshape(-1, 3).astype(np.float32)
    # Sim vertices are reproduced exactly (the float32 cast above already stores them directly).
    for t in range(frames.shape[0]):
        d_sel = dst_ids[:, rows][:, :, cols].reshape(-1)
        out[t, d_sel] = frames[t][sim_ids].reshape(-1, 3).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("Upsampling produced NaN/Inf.")
    return out


def _subsample_ids(n: int, step: int, name: str) -> np.ndarray:
    if int(n) < 2:
        raise ValueError(f"{name}: need at least 2 grid lines, got {n}.")
    if int(step) < 1:
        raise ValueError(f"{name}: step must be >= 1, got {step}.")
    ids = list(range(0, int(n), int(step)))
    if ids[-1] != int(n) - 1:
        ids.append(int(n) - 1)
    return np.asarray(ids, dtype=np.int64)


def build_subsampled_ribbon_grid(
    src_pts: np.ndarray,
    comps: int | Sequence,
    nr_src: int,
    nw_src: int,
    row_step: int,
    col_step: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Subsample a dense ribbon grid for simulation -> ``(sim_pts, sim_faces, meta)``.

    Rows (length direction) and columns (width) are kept every ``row_step`` / ``col_step`` lines.
    The first/last rows (``0`` and ``nr_src - 1``, the seam rows) and the first/last columns are
    always kept, so all corners are exact. ``sim_faces`` are int32 triangles (two per quad,
    ``(r,w) (r,w+1) (r+1,w+1)`` / ``(r,w) (r+1,w+1) (r+1,w)``) over the new vertex numbering.
    ``meta`` holds ``row_ids``, ``col_ids``, ``nr_sim``, ``nw_sim``, ``n_comps``, ``nr_src``,
    ``nw_src`` and ``sim_to_src`` (source vertex id of every sim vertex): exactly what
    :func:`upsample_grid_pc2` needs.
    """
    pts = np.asarray(src_pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"src_pts must have shape (N, 3), got {pts.shape}.")
    nr_src, nw_src = int(nr_src), int(nw_src)
    src_ids = _component_ids(comps, nr_src, nw_src, len(pts), "src_pts")
    row_ids = _subsample_ids(nr_src, row_step, "row")
    col_ids = _subsample_ids(nw_src, col_step, "col")
    nr_sim, nw_sim = len(row_ids), len(col_ids)
    n_comp = src_ids.shape[0]

    sim_to_src = src_ids[:, row_ids][:, :, col_ids].reshape(-1)
    sim_pts = pts[sim_to_src].astype(np.float32)

    per = nr_sim * nw_sim
    r, w = np.meshgrid(np.arange(nr_sim - 1), np.arange(nw_sim - 1), indexing="ij")
    a = (r * nw_sim + w).reshape(-1)
    b = a + 1
    d = a + nw_sim
    c = d + 1
    quad_tris = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)], axis=0)
    faces = np.concatenate([quad_tris + k * per for k in range(n_comp)], axis=0).astype(np.int32)
    meta = {
        "row_ids": row_ids,
        "col_ids": col_ids,
        "nr_sim": int(nr_sim),
        "nw_sim": int(nw_sim),
        "nr_src": nr_src,
        "nw_src": nw_src,
        "n_comps": int(n_comp),
        "sim_to_src": sim_to_src.astype(np.int64),
    }
    return sim_pts, faces, meta


# ---------------------------------------------------------------------------
# 2. Thin-layer soft follower
# ---------------------------------------------------------------------------


def _idw_weights(
    garment_rest: np.ndarray,
    body_rest: np.ndarray,
    k: int,
    side_split: bool,
    midline_x: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Per garment vertex: k body-neighbour ids and normalised inverse-distance weights."""
    ng = len(garment_rest)
    k = int(max(1, min(k, len(body_rest))))
    idx = np.zeros((ng, k), dtype=np.int64)
    dist = np.zeros((ng, k), dtype=np.float64)
    if side_split:
        g_side = garment_rest[:, 0] >= midline_x
        b_side = body_rest[:, 0] >= midline_x
        groups = [(g_side, b_side), (~g_side, ~b_side)]
    else:
        groups = [(np.ones(ng, bool), np.ones(len(body_rest), bool))]
    for g_mask, b_mask in groups:
        if not g_mask.any():
            continue
        if not b_mask.any():  # nothing on this side: fall back to the whole body
            b_mask = np.ones(len(body_rest), bool)
        b_ids = np.flatnonzero(b_mask)
        kk = min(k, len(b_ids))
        i_loc, d_loc = _knn(garment_rest[g_mask], body_rest[b_ids], kk)
        rows = np.flatnonzero(g_mask)
        if kk < k:  # pad by repeating the farthest neighbour with ~zero weight
            pad = k - kk
            i_loc = np.concatenate([i_loc, np.repeat(i_loc[:, -1:], pad, 1)], 1)
            d_loc = np.concatenate([d_loc, np.full((len(d_loc), pad), np.inf)], 1)
        idx[rows] = b_ids[i_loc]
        dist[rows] = d_loc
    scale = max(float(np.median(dist[np.isfinite(dist)])) if np.isfinite(dist).any() else 1.0, 1e-9)
    w = 1.0 / (dist + 1e-3 * scale)
    w[~np.isfinite(w)] = 0.0
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-30)
    return idx, w


def apply_ribbon_groove(
    garment_pts: np.ndarray,
    ribbon_pts: np.ndarray,
    *,
    clearance_m: float = 0.0022,
    axial_skirt_m: float = 0.006,
    side_split: bool = True,
    midline_x: float | None = None,
    angular_bins: int = 72,
) -> tuple[np.ndarray, dict]:
    """Indent garment vertices lying under a ribbon loop so they sit ``clearance_m`` inside it.

    The ribbon loop's axis is its smallest-variance PCA direction. Garment vertices whose axial
    position is within the ribbon band (plus a smooth ``axial_skirt_m`` skirt) are moved radially
    toward the axis, only when they would otherwise be farther out than the ribbon surface minus
    ``clearance_m``. With ``side_split`` each side of ``midline_x`` is handled as its own loop
    (``None`` = midpoint of the ribbon's X extent).
    """
    pts = np.asarray(garment_pts, dtype=np.float64)
    rib = np.asarray(ribbon_pts, dtype=np.float64)
    out = pts.copy()
    info = {"verts": 0, "max_indent_m": 0.0}
    if len(rib) < 8 or len(pts) == 0:
        return out, info
    if midline_x is None:
        midline_x = float(0.5 * (rib[:, 0].min() + rib[:, 0].max()))
    if side_split:
        groups = [(pts[:, 0] >= midline_x, rib[:, 0] >= midline_x), (pts[:, 0] < midline_x, rib[:, 0] < midline_x)]
    else:
        groups = [(np.ones(len(pts), bool), np.ones(len(rib), bool))]
    nb = int(angular_bins)
    centers = (np.arange(nb) + 0.5) * (2.0 * np.pi / nb) - np.pi
    for g_mask, r_mask in groups:
        if r_mask.sum() < 8 or not g_mask.any():
            continue
        r = rib[r_mask]
        c = r.mean(axis=0)
        evals, evecs = np.linalg.eigh(np.cov((r - c).T))
        axis = evecs[:, 0]
        e1 = evecs[:, 2]
        e2 = np.cross(axis, e1)

        def cyl(p: np.ndarray):
            d = p - c
            return d @ axis, d @ e1, d @ e2

        ra, rx, ry = cyl(r)
        rrho, rth = np.hypot(rx, ry), np.arctan2(ry, rx)
        bin_id = np.clip(((rth + np.pi) / (2.0 * np.pi) * nb).astype(int), 0, nb - 1)
        sums = np.bincount(bin_id, weights=rrho, minlength=nb)
        cnts = np.bincount(bin_id, minlength=nb)
        have = cnts > 0
        if have.sum() < 3:
            continue
        rho_bin = np.interp(centers, centers[have], sums[have] / cnts[have], period=2.0 * np.pi)

        rows = np.flatnonzero(g_mask)
        ga, gx, gy = cyl(pts[rows])
        grho, gth = np.hypot(gx, gy), np.arctan2(gy, gx)
        rho_rib = np.interp(gth, centers, rho_bin, period=2.0 * np.pi)
        a_lo, a_hi = float(ra.min()), float(ra.max())
        skirt = max(float(axial_skirt_m), 1e-6)
        wa = _smoothstep((ga - (a_lo - skirt)) / skirt) * (1.0 - _smoothstep((ga - a_hi) / skirt))
        excess = np.maximum(grho - (rho_rib - float(clearance_m)), 0.0)
        shift = wa * excess
        moved = shift > 1e-9
        if not moved.any():
            continue
        new_rho = grho - shift
        safe = np.maximum(grho, 1e-12)
        new = pts[rows] + ((new_rho - grho) / safe)[:, None] * (gx[:, None] * e1 + gy[:, None] * e2)
        out[rows] = new
        info["verts"] += int(moved.sum())
        info["max_indent_m"] = max(info["max_indent_m"], float(shift.max()))
    return out, info


def release_fade_strength(frame: int, release_frame: int | None) -> float:
    """1.0 until ``release_frame``, then smooth fade to 0.0 over ``RELEASE_FADE_FRAMES`` frames."""
    if release_frame is None:
        return 1.0
    u = (int(frame) - int(release_frame)) / float(RELEASE_FADE_FRAMES)
    if u <= 0.0:
        return 1.0
    return float(1.0 - _smoothstep(u))


def compute_thin_follower_frames(
    body_rest: np.ndarray,
    body_arm_frames: np.ndarray,
    body_soft_frames: np.ndarray,
    garment_rest: np.ndarray,
    garment_arm_frames: np.ndarray,
    *,
    z_min: float | None = None,
    z_fade: float = 0.07,
    k: int = 8,
    side_split: bool = True,
    outer_ribbon_frames: np.ndarray | None = None,
    outer_clearance_m: float = 0.0022,
    outer_release_frame: int | None = None,
    up_axis: int = 2,
    midline_x: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Make a thin tight garment follow soft-body flesh motion (no SURFACE_DEFORM binding).

    ``body_soft_frames - body_arm_frames`` is the pure soft-flesh displacement of each body vertex.
    It is transferred to every garment vertex through ``k`` nearest body vertices at rest with
    inverse-distance weights (neighbours restricted to the same side of ``midline_x`` when
    ``side_split``, so inner thighs never contaminate each other; ``midline_x=None`` uses the
    middle of the rest body's X extent) and added to
    ``garment_arm_frames``. ``z_min`` limits the transfer to garment vertices whose ``up_axis``
    coordinate is >= ``z_min``, fading smoothly to zero over ``z_fade`` below it.

    Optional silk groove: ``outer_ribbon_frames`` ``(T, Nr, 3)`` (e.g. a garter ribbon) indents
    garment vertices under the ribbon so they sit ``outer_clearance_m`` inside it. The groove is
    fully applied up to ``outer_release_frame`` (0-based index into the frame arrays) and fades out
    over 6 frames afterwards; ``None`` keeps it for all frames.

    Returns ``(frames float32 (T, Ng, 3), info)``.
    """
    b_rest = np.asarray(body_rest, dtype=np.float64)
    g_rest = np.asarray(garment_rest, dtype=np.float64)
    arm = np.asarray(body_arm_frames)
    soft = np.asarray(body_soft_frames)
    g_arm = np.asarray(garment_arm_frames)
    if b_rest.ndim != 2 or b_rest.shape[1] != 3 or len(b_rest) == 0:
        raise ValueError(f"body_rest must be non-empty (Nb, 3), got {b_rest.shape}.")
    if g_rest.ndim != 2 or g_rest.shape[1] != 3 or len(g_rest) == 0:
        raise ValueError(f"garment_rest must be non-empty (Ng, 3), got {g_rest.shape}.")
    if arm.ndim != 3 or arm.shape[1:] != b_rest.shape or soft.shape != arm.shape:
        raise ValueError("body_arm_frames and body_soft_frames must both be (T, Nb, 3) matching body_rest.")
    if g_arm.ndim != 3 or g_arm.shape[1:] != g_rest.shape or g_arm.shape[0] != arm.shape[0]:
        raise ValueError("garment_arm_frames must be (T, Ng, 3) with the same T as the body frames.")
    for name, a in (("body_rest", b_rest), ("body_arm_frames", arm), ("body_soft_frames", soft),
                    ("garment_rest", g_rest), ("garment_arm_frames", g_arm)):
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{name} contains NaN/Inf.")
    n_t = arm.shape[0]
    rib = None
    if outer_ribbon_frames is not None:
        rib = np.asarray(outer_ribbon_frames, dtype=np.float64)
        if rib.ndim != 3 or rib.shape[0] != n_t or rib.shape[2] != 3:
            raise ValueError("outer_ribbon_frames must be (T, Nr, 3) with the same T as the body frames.")
        if not np.all(np.isfinite(rib)):
            raise ValueError("outer_ribbon_frames contains NaN/Inf.")

    midline = float(0.5 * (b_rest[:, 0].min() + b_rest[:, 0].max())) if midline_x is None else float(midline_x)
    idx, w = _idw_weights(g_rest, b_rest, k, bool(side_split), midline)
    if z_min is None:
        fade = np.ones(len(g_rest))
    else:
        z = g_rest[:, int(up_axis)]
        fade = _smoothstep((z - (float(z_min) - float(z_fade))) / max(float(z_fade), 1e-9))

    out = np.empty((n_t, len(g_rest), 3), dtype=np.float32)
    max_disp = 0.0
    groove_verts = 0
    groove_indent = 0.0
    for t in range(n_t):
        delta = soft[t].astype(np.float64) - arm[t].astype(np.float64)
        disp = np.einsum("gk,gkc->gc", w, delta[idx]) * fade[:, None]
        max_disp = max(max_disp, float(np.linalg.norm(disp, axis=1).max()))
        pts = g_arm[t].astype(np.float64) + disp
        if rib is not None:
            strength = release_fade_strength(t, outer_release_frame)
            if strength > 0.0:
                grooved, g_info = apply_ribbon_groove(
                    pts, rib[t], clearance_m=outer_clearance_m, side_split=bool(side_split),
                    midline_x=midline,
                )
                pts = pts + strength * (grooved - pts)
                groove_verts = max(groove_verts, g_info["verts"])
                groove_indent = max(groove_indent, g_info["max_indent_m"] * strength)
        out[t] = pts.astype(np.float32)
    info = {
        "k": int(idx.shape[1]),
        "side_split": bool(side_split),
        "n_garment": int(len(g_rest)),
        "n_left": int((g_rest[:, 0] >= midline).sum()),
        "n_right": int((g_rest[:, 0] < midline).sum()),
        "midline_x": midline,
        "z_min": None if z_min is None else float(z_min),
        "z_fade": float(z_fade),
        "max_follow_displacement_m": float(max_disp),
        "groove_applied": bool(rib is not None and groove_verts > 0),
        "groove_verts": int(groove_verts),
        "groove_max_indent_m": float(groove_indent),
        "outer_release_frame": None if outer_release_frame is None else int(outer_release_frame),
        "release_fade_frames": RELEASE_FADE_FRAMES,
    }
    return out, info



# Stable, source-triangle frame transport for new explicit visual roles.
def _triangle_frames(vertices, triangles):
    v = np.asarray(vertices, dtype=np.float64)
    t = np.asarray(triangles, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or t.ndim != 2 or t.shape[1] != 3 or not len(t) or t.min() < 0 or t.max() >= len(v) or not np.isfinite(v).all():
        raise ValueError("Invalid parent triangle geometry.")
    a, b, c = v[t].transpose(1, 0, 2)
    x = b-a
    z = np.cross(x, c-a)
    lx, lz = np.linalg.norm(x, axis=1), np.linalg.norm(z, axis=1)
    if np.any(lx <= 1.e-9) or np.any(lz <= 1.e-14):
        raise ValueError("Degenerate parent triangle frame.")
    x /= lx[:, None]
    z /= lz[:, None]
    y = np.cross(z, x)
    return a, b, c, np.stack((x,y,z), axis=-1)


def _nearest_barycentric(point, tri):
    """Exact closest point on nondegenerate triangle, including vertices/edges."""
    a,b,c = tri
    e, f = b-a, c-a
    d = point-a
    g00,g01,g11 = e@e,e@f,f@f
    den = g00*g11-g01*g01
    if not np.isfinite(den) or den <= 1.e-28:
        raise ValueError("Degenerate parent triangle.")
    u,v = (g11*(d@e)-g01*(d@f))/den, (g00*(d@f)-g01*(d@e))/den
    if u >= 0 and v >= 0 and u+v <= 1:
        return np.array([1-u-v,u,v])
    candidates=[]
    for i,j in ((0,1),(1,2),(2,0)):
        vec=tri[j]-tri[i]
        length=vec@vec
        if length <= 1.e-18: raise ValueError("Degenerate parent edge.")
        s=float(np.clip((point-tri[i])@vec/length,0,1))
        w=np.zeros(3); w[i],w[j]=1-s,s
        candidates.append(w)
    return min(candidates,key=lambda w:float(np.sum((w@tri-point)**2)))


def _choose_parent(point, vertices, triangles, face_ids, max_distance, ambiguity):
    ids=np.unique(np.asarray(face_ids,dtype=np.int64))
    if not len(ids) or ids.min()<0 or ids.max()>=len(triangles):
        raise ValueError("No admissible actual parent triangle.")
    scored=[]
    for i in ids:
        tri=vertices[triangles[i]]
        w=_nearest_barycentric(point,tri)
        q=w@tri
        scored.append((float(np.linalg.norm(point-q)),int(i),w,q))
    scored.sort(key=lambda x:(x[0],x[1]))
    dist, fid, w, q=scored[0]
    if dist>max_distance:
        raise ValueError(f"Parent anchor is {dist*1000:.3f} mm away (> {max_distance*1000:.3f}).")
    _,_,_,frame=_triangle_frames(vertices,triangles[[fid]])
    for dist2,fid2,_,q2 in scored[1:]:
        if dist2>dist+ambiguity: break
        # Coincident anchors on the same smooth shared edge are the same
        # physical attachment, not a second competing layer. Every other tie
        # (opposed sheets, disjoint surfaces, different anchor locations) fails.
        _,_,_,f2=_triangle_frames(vertices,triangles[[fid2]])
        if (len(np.intersect1d(triangles[fid],triangles[fid2]))<2 or
            np.linalg.norm(q2-q)>1.e-7 or float(frame[0,:,2]@f2[0,:,2])<.95):
            raise ValueError("Ambiguous nearest actual parent triangle; choose an explicit material anchor.")
    return fid,w,q,frame[0],dist


def build_triangle_frame_binding(parent_rest, parent_triangles, source_rest, *,
                                 rigid_anchor=None, candidate_faces=None,
                                 max_distance_m=.02, ambiguity_m=.00005):
    """Pure geometry. One rigid frame for an accessory, or one true triangle per skin vertex.

    All coordinates are world meters. candidate_faces is an optional callback
    returning the complete nearest-distance neighborhood; Blender uses its
    BVH's find_nearest_range, pure CPU tests exhaustively search all faces.
    """
    import hashlib
    v=np.asarray(parent_rest,dtype=np.float64)
    t=np.asarray(parent_triangles,dtype=np.int64)
    s=np.asarray(source_rest,dtype=np.float64)
    if (v.ndim!=2 or v.shape[1]!=3 or t.ndim!=2 or t.shape[1]!=3 or not len(t) or
        t.min()<0 or t.max()>=len(v) or s.ndim!=2 or s.shape[1]!=3 or not len(s) or
        not np.isfinite(v).all() or not np.isfinite(s).all() or
        not 0<max_distance_m<=.1 or not 0<ambiguity_m<=.001):
        raise ValueError("Invalid frame binding source or metric limits.")
    points=np.asarray(rigid_anchor,dtype=np.float64).reshape(1,3) if rigid_anchor is not None else s
    if not np.isfinite(points).all(): raise ValueError("Nonfinite anchor.")
    fids=[]; weights=[]; centers=[]; frames=[]; distances=[]
    for point in points:
        ids=np.arange(len(t)) if candidate_faces is None else candidate_faces(point, max_distance_m, ambiguity_m)
        fid,w,q,b,dist=_choose_parent(point,v,t,ids,max_distance_m,ambiguity_m)
        fids.append(fid);weights.append(w);centers.append(q);frames.append(b);distances.append(dist)
    centers=np.asarray(centers);frames=np.asarray(frames)
    offset=np.einsum("nji,nj->ni",frames,s-centers) if rigid_anchor is None else (s-centers[0])@frames[0]
    binding={"parent_count":len(v),"topology_sha256":hashlib.sha256(np.ascontiguousarray(t,dtype="<i8").tobytes()).hexdigest(),
             "face_ids":np.asarray(fids,dtype=np.int64),"parent_vertices":t[fids].copy(),"bary":np.asarray(weights),
             "offset":offset,"rigid":rigid_anchor is not None,"max_anchor_distance_m":max(distances)}
    restored=apply_triangle_frame_binding(binding,v,t)
    error=float(np.linalg.norm(restored-s,axis=1).max())
    if error>2.e-8: raise ValueError("Actual rest frame reconstruction failed.")
    binding["rest_error_m"]=error
    return binding


def apply_triangle_frame_binding(binding, parent_positions, parent_triangles):
    import hashlib
    v=np.asarray(parent_positions,dtype=np.float64)
    t=np.asarray(parent_triangles,dtype=np.int64)
    if (len(v)!=binding["parent_count"] or hashlib.sha256(np.ascontiguousarray(t,dtype="<i8").tobytes()).hexdigest()!=binding["topology_sha256"]
        or not np.array_equal(t[binding["face_ids"]],binding["parent_vertices"])):
        raise ValueError("Parent triangle topology or identity changed during visual transport.")
    a,b,c,frame=_triangle_frames(v,binding["parent_vertices"])
    bary=binding["bary"]
    if np.any(bary<0) or np.max(np.abs(bary.sum(axis=1)-1))>1.e-8:
        raise ValueError("Nonphysical attachment barycentrics.")
    center=a*bary[:,0,None]+b*bary[:,1,None]+c*bary[:,2,None]
    offsets=binding["offset"]
    result=(center[0]+offsets@frame[0].T if binding["rigid"] else
            center+np.einsum("nij,nj->ni",frame,offsets))
    if not np.isfinite(result).all(): raise ValueError("Nonfinite frame transport.")
    return result

# ---------------------------------------------------------------------------
# PC2 writing (pure)
# ---------------------------------------------------------------------------


def write_pc2(path: str | Path, frames: np.ndarray, *, start_frame: float = 1.0, sample_rate: float = 1.0) -> Path:
    """Write ``float32[T, N, 3]`` as a Point Cache 2 file (same layout ``importer.read_pc2`` reads)."""
    arr = np.ascontiguousarray(frames, dtype="<f4")
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"PC2 frames must have shape (T>=1, N>=1, 3), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("PC2 frames contain NaN/Inf.")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(_PC2_HEADER.pack(_PC2_MAGIC, 1, int(arr.shape[1]), float(start_frame), float(sample_rate), int(arr.shape[0])))
        f.write(arr.tobytes())
    tmp.replace(out)
    return out


# ---------------------------------------------------------------------------
# Blender helpers (require bpy)
# ---------------------------------------------------------------------------


def _eval_world_points(obj, depsgraph) -> tuple[np.ndarray, np.ndarray]:
    """Evaluated vertex positions in world space (float64) and the inverse world matrix."""
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    try:
        n = len(mesh.vertices)
        buf = np.empty(n * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", buf)
        mw = np.array(eval_obj.matrix_world, dtype=np.float64)
        world = buf.reshape(n, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]
        return world, np.linalg.inv(mw)
    finally:
        eval_obj.to_mesh_clear()


def _disable_topology_modifiers(obj) -> tuple[list, list]:
    """Disable only post-ARMATURE topology-changing modifiers of ``obj``; ``NeDO_*`` caches stay ON.

    Used for the outer ribbon, whose simulated ``NeDO_*`` MESH_CACHE is exactly what the silk
    groove must read. Returns tokens for :func:`blender_nedo.proxy_collider.restore_modifiers`.
    """
    from .proxy_collider import TOPOLOGY_CHANGING_MODIFIER_TYPES

    saved_mods: list = []
    saved_drivers: list = []
    if obj is None or obj.type != "MESH":
        return saved_mods, saved_drivers
    last_armature = max((i for i, m in enumerate(obj.modifiers) if m.type == "ARMATURE"), default=-1)
    names: set[str] = set()
    for i, m in enumerate(obj.modifiers):
        if m.type in TOPOLOGY_CHANGING_MODIFIER_TYPES and i > last_armature:
            saved_mods.append((m, bool(m.show_viewport), bool(m.show_render)))
            names.add(m.name)
            m.show_viewport = False
            m.show_render = False
    if names and obj.animation_data is not None:
        for fcurve in obj.animation_data.drivers:
            dp = str(getattr(fcurve, "data_path", ""))
            if any(f'modifiers["{n}"].show_' in dp or f"modifiers['{n}'].show_" in dp for n in names):
                saved_drivers.append((fcurve, bool(fcurve.mute)))
                fcurve.mute = True
    return saved_mods, saved_drivers


def attach_thin_follower_pc2(
    scene,
    body_obj,
    garment_obj,
    out_pc2_path: str | Path,
    *,
    context=None,
    frame_start: int | None = None,
    frame_end: int | None = None,
    z_min: float | None = None,
    z_fade: float = 0.07,
    k: int = 8,
    side_split: bool = True,
    outer_ribbon_obj=None,
    outer_clearance_m: float = 0.0022,
    outer_release_frame: int | None = None,
    mod_name: str = "NeDO_ThinFollower_Cache",
    attach: bool = True,
    midline_x: float | None = None,
    anchor_refs=(),
    session=None,
) -> dict:
    """Bake a thin-layer follower cache for ``garment_obj`` from ``body_obj``'s soft cache.

    For each frame the body is evaluated once with its ``NeDO_*`` MESH_CACHE modifiers muted
    (armature-only) and once with them enabled (soft flesh); the garment is evaluated with its own
    ``NeDO_*`` caches muted. The result is written as PC2 (object-local coordinates) and, when
    ``attach`` is true, bound with a ``NeDO_``-prefixed MESH_CACHE modifier through
    :func:`blender_nedo.importer.attach_pc2_mesh_cache`. ``outer_release_frame`` is a Blender
    (1-based) frame number. ``outer_ribbon_obj`` keeps its own ``NeDO_*`` MESH_CACHE enabled (only its
    post-armature topology modifiers are muted) so the groove follows the simulated ribbon.
    Nonempty ``anchor_refs`` selects swept-tube material endpoint transport instead, rejecting
    incompatible legacy groove options. Without explicit anchors this function is unchanged.
    ``midline_x=None`` auto-centres the left/right split on the rest body. Returns the
    ``compute_thin_follower_frames`` info dict plus the path.
    """
    if bpy is None:
        raise RuntimeError("attach_thin_follower_pc2 requires Blender (bpy).")
    from .importer import attach_pc2_mesh_cache
    from .proxy_collider import disable_export_modifiers, restore_modifiers

    ctx = context or bpy.context
    f0 = int(scene.frame_start if frame_start is None else frame_start)
    f1 = int(scene.frame_end if frame_end is None else frame_end)
    if f1 < f0:
        raise ValueError(f"Invalid frame range {f0}..{f1}.")
    for obj in (body_obj, garment_obj):
        if obj is None or obj.type != "MESH":
            raise ValueError("body_obj and garment_obj must be MESH objects.")
    body_caches = [m for m in body_obj.modifiers if m.type == "MESH_CACHE" and m.name.startswith("NeDO_")]
    if not body_caches:
        raise ValueError(f"Body '{body_obj.name}' has no NeDO_* soft cache to follow; import a solve first.")

    if anchor_refs:
        if (outer_ribbon_obj is not None or outer_release_frame is not None or z_min is not None or
                midline_x is not None or k!=8 or side_split is not True or z_fade!=.07 or outer_clearance_m!=.0022):
            raise ValueError("Explicit tube endpoints cannot be combined with legacy ribbon/groove or KNN settings.")
        from .soft_tie_transport import bake_anchored
        return bake_anchored(scene,body_obj,garment_obj,out_pc2_path,anchor_refs,context=ctx,
                             frame_start=f0,frame_end=f1,mod_name=mod_name,attach=attach,session=session)
    n_frames = f1 - f0 + 1
    orig_frame = scene.frame_current
    use_session = (
        session is not None
        and session.body == body_obj
        and session.has_kinematic_body
        and session.frame_start <= f0
        and f1 <= session.frame_end
    )
    saved_garment = disable_export_modifiers([garment_obj])
    saved_body_flags = [] if use_session else [(m, bool(m.show_viewport), bool(m.show_render)) for m in body_caches]
    ribbon_saved = _disable_topology_modifiers(outer_ribbon_obj) if outer_ribbon_obj is not None else None
    try:
        arm_frames = soft_frames = g_world = rib_frames = None
        g_inv = np.empty((n_frames, 4, 4))
        if use_session:
            soft_list = [session.soft_body[(f0 + t - session.frame_start) * session.subsamples] for t in range(n_frames)]
            arm_list = [session.kinematic_body[(f0 + t - session.frame_start) * session.subsamples] for t in range(n_frames)]
            soft_frames = np.stack(soft_list)
            arm_frames = np.stack(arm_list)
            for t in range(n_frames):
                scene.frame_set(f0 + t)
                ctx.view_layer.update()
                dg = ctx.evaluated_depsgraph_get()
                g_pts, g_inv[t] = _eval_world_points(garment_obj, dg)
                rib_pts = _eval_world_points(outer_ribbon_obj, dg)[0] if outer_ribbon_obj is not None else None
                if g_world is None:
                    g_world = np.empty((n_frames, *g_pts.shape))
                    if rib_pts is not None:
                        rib_frames = np.empty((n_frames, *rib_pts.shape))
                g_world[t] = g_pts
                if rib_frames is not None:
                    rib_frames[t] = rib_pts
        else:
            # Pass 1: evaluate soft body with caches enabled (1 toggle).
            for m, _sv, _sr in saved_body_flags:
                m.show_viewport = m.show_render = True
            for t in range(n_frames):
                scene.frame_set(f0 + t)
                ctx.view_layer.update()
                soft_pts, _ = _eval_world_points(body_obj, ctx.evaluated_depsgraph_get())
                if soft_frames is None:
                    soft_frames = np.empty((n_frames, *soft_pts.shape))
                soft_frames[t] = soft_pts
            # Pass 2: evaluate kinematic body and garment with caches disabled (1 toggle).
            for m, _sv, _sr in saved_body_flags:
                m.show_viewport = m.show_render = False
            for t in range(n_frames):
                scene.frame_set(f0 + t)
                ctx.view_layer.update()
                dg = ctx.evaluated_depsgraph_get()
                arm_pts, _ = _eval_world_points(body_obj, dg)
                g_pts, g_inv[t] = _eval_world_points(garment_obj, dg)
                rib_pts = _eval_world_points(outer_ribbon_obj, dg)[0] if outer_ribbon_obj is not None else None
                if arm_frames is None:
                    arm_frames = np.empty((n_frames, *arm_pts.shape))
                    g_world = np.empty((n_frames, *g_pts.shape))
                    if rib_pts is not None:
                        rib_frames = np.empty((n_frames, *rib_pts.shape))
                arm_frames[t], g_world[t] = arm_pts, g_pts
                if rib_frames is not None:
                    rib_frames[t] = rib_pts
    finally:
        for m, sv, sr in saved_body_flags:
            m.show_viewport, m.show_render = sv, sr
        restore_modifiers(saved_garment)
        if ribbon_saved is not None:
            restore_modifiers(ribbon_saved)
        if not use_session:
            scene.frame_set(orig_frame)

    rel = None if outer_release_frame is None else max(0, int(outer_release_frame) - f0)
    frames_world, info = compute_thin_follower_frames(
        arm_frames[0], arm_frames, soft_frames, g_world[0], g_world,
        z_min=z_min, z_fade=z_fade, k=k, side_split=side_split,
        outer_ribbon_frames=rib_frames, outer_clearance_m=outer_clearance_m, outer_release_frame=rel,
        midline_x=midline_x,
    )
    homo = np.concatenate([frames_world.astype(np.float64), np.ones((*frames_world.shape[:2], 1))], axis=2)
    local = np.einsum("tij,tnj->tni", g_inv, homo)[..., :3].astype(np.float32)
    path = write_pc2(out_pc2_path, local, start_frame=float(f0))
    if attach:
        attach_pc2_mesh_cache(ctx, garment_obj, path, mod_name=mod_name, frame_start=float(f0))
    info["pc2_path"] = str(path)
    info["frame_start"] = f0
    info["frame_end"] = f1
    return info

def _body_midline_metric_axis(pinv):
    """Unit world-space normal to the parent's local YZ symmetry plane.

    Uses the dual normal ``pinv[0, :3]`` so projections of world-meter
    coordinates measure exact perpendicular meters under arbitrary parent
    scaling, mirroring, rotation, or shear.
    """
    mat = np.asarray(pinv, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 3 or mat.shape[1] < 3:
        raise ValueError("Invalid parent inverse transform matrix.")
    linear = mat[:3, :3]
    if not np.isfinite(linear).all():
        raise ValueError("Nonfinite parent inverse transform matrix.")
    if np.linalg.slogdet(linear)[0] == 0.0:
        raise ValueError("Degenerate parent transform matrix for body midline axis.")
    axis = linear[0]
    norm = float(np.linalg.norm(axis))
    if not np.isfinite(norm) or norm <= 1.0e-12:
        raise ValueError("Degenerate parent transform matrix for body midline axis.")
    return axis / norm


def _filter_midline_side_candidates(
    point, candidate_ids, parent_x_m, parent_triangles, n_hat, mid_m, *, guard_m=0.002
):
    """Reject points within ``guard_m`` of the body midline and keep same-side faces."""
    x_m = float(np.dot(np.asarray(point, dtype=np.float64), n_hat) - mid_m)
    if not np.isfinite(x_m):
        raise ValueError("Nonfinite body midline offset.")
    if abs(x_m) < guard_m:
        raise ValueError("Body follower lies on ambiguous body midline.")
    side = 1 if x_m > 0 else -1
    ids = np.asarray(candidate_ids, dtype=np.int64)
    if not len(ids):
        return ids
    return ids[np.all(side * (parent_x_m[parent_triangles[ids]] - mid_m) > 0, axis=1)]


def _eval_world_triangles(obj, depsgraph, unit=1.0):
    ev=obj.evaluated_get(depsgraph)
    mesh=ev.to_mesh()
    try:
        mesh.calc_loop_triangles()
        v=np.empty((len(mesh.vertices),3),dtype=np.float32)
        t=np.empty((len(mesh.loop_triangles),3),dtype=np.int32)
        mesh.vertices.foreach_get("co",v.ravel());mesh.loop_triangles.foreach_get("vertices",t.ravel())
        mw=np.asarray(ev.matrix_world,dtype=np.float64)
        return (v.astype(np.float64)@mw[:3,:3].T+mw[:3,3])*unit,t,np.linalg.inv(mw)
    finally:
        ev.to_mesh_clear()


def bake_triangle_frame_pc2(scene, parent, garment, body, out_pc2_path, *,
                            context, frame_start, frame_end, mod_name,
                            rigid=False, anchor_vertex_group=None, session=None):
    """Actual evaluated source/parent PC2; never changes source geometry or solver slots.

    Frame-by-frame topology/attachment proof and BODY intersections are scoped
    to this visual follower (not a physical clothing release). The caller's
    owned transaction handles modifier/file receipts and rollback.
    """
    if bpy is None: raise RuntimeError("Blender required for an actual frame cache.")
    from mathutils.bvhtree import BVHTree
    from .proxy_collider import disable_export_modifiers, restore_modifiers
    from .importer import attach_pc2_mesh_cache
    from .deep_preflight import find_triangle_intersections
    import hashlib
    if parent in (None,garment) or body in (None,garment):
        raise ValueError("Choose independent actual parent and body meshes.")
    unit=float(scene.unit_settings.scale_length)
    if not np.isfinite(unit) or unit<=0: raise ValueError("Invalid scene scale.")
    f0,f1=int(frame_start),int(frame_end)
    if f1<f0: raise ValueError("Invalid follower cache frame range.")
    points=len(garment.data.vertices)
    if not points or (f1-f0+1)*points*3*4>512*1024*1024:
        raise ValueError("Visual follower cache allocation exceeds 512 MiB.")
    original_frame,original_sub=scene.frame_current,scene.frame_subframe
    flags=disable_export_modifiers([garment])
    original_arms=[(m,m.show_viewport,m.show_render) for m in garment.modifiers if m.type=="ARMATURE"]
    path=Path(out_pc2_path)
    had_mod=garment.modifiers.get(mod_name)
    if had_mod or path.exists():
        restore_modifiers(flags)
        raise ValueError("Visual frame cache ownership collision.")
    binding=None; output=np.empty((f1-f0+1,points,3),dtype=np.float32); body_checks=0;display_checks=0;max_rest_error=0.
    def verify_body(v,t,dg,frame):
        bv,bt,_=_eval_world_triangles(body,dg,unit)
        pairs=find_triangle_intersections(np.concatenate((v,bv)),t,bt+len(v),max_pairs=1)
        if len(pairs):
            raise ValueError(f"{garment.name}: actual body crossing at F{frame} (face {int(pairs[0,0])}); cache rejected.")
    try:
        for k,frame in enumerate(range(f0,f1+1)):
            scene.frame_set(frame);context.view_layer.update();dg=context.evaluated_depsgraph_get()
            pv,pt,pinv=_eval_world_triangles(parent,dg,unit)
            gv,gt,ginv=_eval_world_triangles(garment,dg,unit)
            if len(gv)!=points:
                raise ValueError("Follower unthickened base topology changed.")
            if binding is None:
                source_faces=gt.copy()
                tree=BVHTree.FromPolygons(pv.tolist(),pt.tolist(),all_triangles=True)
                if not len(pt): raise ValueError("Parent has no actual triangles.")
                midline_axis=None; parent_x_m=None; mid_m=None
                if not rigid:
                    # World-meter partition along the parent's local YZ symmetry
                    # plane unit normal (invariant to parent scale/shear/mirroring).
                    midline_axis=_body_midline_metric_axis(pinv)
                    parent_x_m=pv@midline_axis
                    mid_m=.5*(float(parent_x_m.min())+float(parent_x_m.max()))
                def candidates(point,cap,ambiguity):
                    hit=tree.find_nearest(tuple(point),cap)
                    if hit[0] is None: raise ValueError("No actual parent surface within anchor radius.")
                    near=tree.find_nearest_range(tuple(point),min(cap,float(hit[3])+ambiguity+1.e-7))
                    ids=np.asarray([int(h[2]) for h in near if h[2] is not None],dtype=np.int64)
                    if mid_m is not None:
                        ids=_filter_midline_side_candidates(point,ids,parent_x_m,pt,midline_axis,mid_m)
                    if not len(ids): raise ValueError("Nearest actual body parent failed same-side binding.")
                    return ids
                anchor=None
                if rigid:
                    if anchor_vertex_group:
                        group=garment.vertex_groups.get(anchor_vertex_group)
                        if group is None: raise ValueError("Missing rigid accessory anchor vertex group.")
                        w=np.array([next((e.weight for e in v.groups if e.group==group.index),0.) for v in garment.data.vertices])
                        if w.sum()<=0: raise ValueError("Empty rigid accessory anchor vertex group.")
                        anchor=np.average(gv,axis=0,weights=w)
                    else:
                        measured=[]
                        for j,v in enumerate(gv):
                            hit=tree.find_nearest(tuple(v),.02)
                            if hit[0] is not None: measured.append((float(hit[3]),j))
                        if not measured: raise ValueError("Rigid accessory has no near parent attachment.")
                        measured.sort();dist,i=measured[0];anchor=gv[i]
                        if any(np.linalg.norm(gv[j]-anchor)>.002 for d,j in measured[1:] if d<=dist+.00005):
                            raise ValueError("Multiple separated rigid attachment locations; nominate anchor_vertex_group.")
                binding=build_triangle_frame_binding(pv,pt,gv,rigid_anchor=anchor,candidate_faces=candidates,
                                                     max_distance_m=.02 if rigid else .015)
                max_rest_error=binding["rest_error_m"]
            elif not np.array_equal(gt,source_faces):
                raise ValueError("Follower source face identity changed.")
            v=apply_triangle_frame_binding(binding,pv,pt)
            verify_body(v,source_faces,dg,frame);body_checks+=1
            output[k]=(v/unit)@ginv[:3,:3].T+ginv[:3,3]
        restore_modifiers(flags);flags=[]
        write_pc2(path,output,start_frame=float(f0))
        attach_pc2_mesh_cache(context,garment,path,mod_name=mod_name,frame_start=float(f0))
        for m,_,_ in original_arms:m.show_viewport=m.show_render=False
        # Independently check actual visible postmodifier vertices/triangles,
        # not the ideal base cache. No hidden-geometry substitution.
        for frame in range(f0,f1+1):
            scene.frame_set(frame);context.view_layer.update();dg=context.evaluated_depsgraph_get()
            v,t,_=_eval_world_triangles(garment,dg,unit)
            verify_body(v,t,dg,frame);display_checks+=1
        return {"file":str(path),"modifier":mod_name,"frame_start":f0,"frame_end":f1,
                "parent":parent.name,"parent_topology_sha256":binding["topology_sha256"],
                "anchor_count":len(binding["face_ids"]),
                "anchor_face_ids":binding["face_ids"].tolist() if rigid else None,
                "anchor_vertex_ids":binding["parent_vertices"].tolist() if rigid else None,
                "anchor_index_sha256":hashlib.sha256(binding["face_ids"].astype("<i8").tobytes()+binding["parent_vertices"].astype("<i8").tobytes()).hexdigest(),
                "bary_sha256":hashlib.sha256(binding["bary"].astype("<f8").tobytes()).hexdigest(),
                "max_anchor_distance_m":binding["max_anchor_distance_m"],"rest_reconstruction_error_m":max_rest_error,
                "base_body_checked_frames":body_checks,"visible_body_checked_frames":display_checks,
                "body_crossing_pairs":0,"rigid":bool(rigid)}
    except Exception:
        m=garment.modifiers.get(mod_name)
        if m is not None:garment.modifiers.remove(m)
        if path.is_file():path.unlink()
        for m,sv,sr in original_arms:m.show_viewport,m.show_render=sv,sr
        raise
    finally:
        if flags:restore_modifiers(flags)
        scene.frame_set(original_frame,subframe=original_sub);context.view_layer.update()
