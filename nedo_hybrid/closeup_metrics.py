"""Deterministic sampled close-up measurement; positions are metres, outputs mm.

Cohorts are immutable material vertex IDs, not reselected in each moving frame.
Triangle/tetrahedron penetration means a nondegenerate cloth triangle overlaps
the *strict interior* of a current tetrahedron, not merely touches its boundary.
No sampled metric certifies swept/continuous collision exclusion.
"""
from __future__ import annotations

import numpy as np


def _points(x, shape, name, finite=True):
    x = np.asarray(x)
    if x.dtype.kind not in "fiu" or x.ndim != len(shape) or any(a is not None and a != b for a, b in zip(shape, x.shape)):
        raise ValueError(f"invalid {name} shape/type")
    x = x.astype(np.float64, copy=False)
    if finite and not np.isfinite(x).all():
        raise ValueError(f"nonfinite {name}")
    return x


def _ids(x, n, name, width=None, allow_empty=False):
    x = np.asarray(x)
    if allow_empty and x.size == 0 and width is None and x.shape == (0,):
        return np.empty(0, dtype=np.int64)
    if x.dtype.kind not in "iu" or x.ndim != (1 if width is None else 2) or (width is not None and x.shape[1] != width):
        raise ValueError(f"invalid {name} indices")
    if (not allow_empty and not len(x)) or (x.size and (x.min() < 0 or x.max() >= n)):
        raise ValueError(f"empty/out-of-range {name}")
    x = x.astype(np.int64)
    order = x if width is None else np.sort(x, axis=1)
    if len(np.unique(order, axis=0)) != len(x) or (width is not None and np.any(np.diff(order, axis=1) == 0)):
        raise ValueError(f"duplicate {name}")
    return x


def select_material_cohorts(*, rest_positions_m, surface_indices, pin_indices,
                            axis_origin_m, axis_direction, band_center_m,
                            band_width_m, shoulder_width_m=None):
    """Axial coordinates measured along a normalized axis from its origin.

    Band and adjacent shoulders use disjoint half-open intervals. Excludes
    pins, non-surface vertices, and points without a defined radial direction.
    """
    rest = _points(rest_positions_m, (None, 3), "rest_positions_m")
    n = len(rest)
    surf = _ids(surface_indices, n, "surface")
    pins = _ids(pin_indices, n, "pins", allow_empty=True)
    o = _points(axis_origin_m, (3,), "axis_origin")
    a = _points(axis_direction, (3,), "axis_direction")
    length = np.linalg.norm(a)
    if not np.isfinite(length) or length <= 1e-15:
        raise ValueError("invalid axis direction")
    a = a / length
    w = float(band_width_m)
    s = w if shoulder_width_m is None else float(shoulder_width_m)
    c = float(band_center_m)
    if not np.isfinite([w, s, c]).all() or min(w, s) <= 0:
        raise ValueError("invalid band/shoulder dimensions")
    d = rest - o
    z = d @ a
    radial = d - z[:, None] * a
    radius = np.linalg.norm(radial, axis=1)
    unit = np.divide(radial, radius[:, None], out=np.zeros_like(radial), where=radius[:, None] > 1e-12)
    free = np.setdiff1d(surf, pins)
    free = free[radius[free] > 1e-12]
    lo, hi = c - w / 2, c + w / 2
    out = {}
    for name, l, h in (("band_indices", lo, hi), ("lower_shoulder_indices", lo-s, lo), ("upper_shoulder_indices", hi, hi+s)):
        ids = free[(z[free] >= l) & (z[free] < h)]
        if not len(ids):
            raise ValueError(f"empty material cohort {name}")
        out[name] = ids
    out["radial_unit_vectors"] = unit
    return out


def _summary(values):
    x = np.asarray(values)
    if x.size == 0 or not np.isfinite(x).all():
        return None
    return {"mean": float(x.mean()), "median": float(np.median(x)),
            "p05": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95)),
            "min": float(x.min()), "max": float(x.max())}


def _trajectory_summary(values, frames):
    # Peak of the cohort median, not an opportunistic single vertex extremum.
    valid = [int(i) for i in frames if np.isfinite(values[i]).all()]
    if len(valid) != len(frames):
        return {"peak_frame": None, "peak_mm": None, "per_frame_mm": []}
    medians = np.median(values[valid], axis=1)
    peak = valid[int(np.argmax(medians))]
    return {"peak_frame": peak, "peak_mm": float(np.median(values[peak])),
            "peak_cohort_mm": _summary(values[peak]),
            "per_frame_mm": [{"frame": i, **_summary(values[i])} for i in valid]}


def _det(points):
    return np.einsum("...i,...i->...", points[..., 1, :] - points[..., 0, :],
                     np.cross(points[..., 2, :] - points[..., 0, :],
                              points[..., 3, :] - points[..., 0, :]))


_GRID_MAX_DIM = 16384
_MAX_CELLS_PER_PRIM = 64
_MAX_CELLS_PER_QUERY = 64
_QUERY_CHUNK_SIZE = 2048
_MAX_RAW_PAIRS = 262144
_OVERFLOW_PAIR_BUDGET = 262144


def _clip_halfspace_batch(poly, counts, signed):
    """Vectorized Sutherland-Hodgman clip of B convex polygons against 1 halfspace."""
    b, v, _ = poly.shape
    idx = np.arange(v, dtype=np.int64)[None, :]
    valid = idx < counts[:, None]
    next_idx = np.where(idx + 1 < counts[:, None], idx + 1, 0)
    rows = np.arange(b, dtype=np.int64)[:, None]
    q = poly[rows, next_idx]
    sp = signed
    sq = signed[rows, next_idx]

    in_p = sp >= 0.0
    in_q = sq >= 0.0
    keep_p = valid & in_p
    cross = valid & (in_p != in_q)

    denom = sp - sq
    t = np.divide(sp, denom, out=np.zeros_like(sp), where=cross)
    inter = poly + (q - poly) * t[:, :, None]

    emit = np.empty((b, 2 * v), dtype=bool)
    emit[:, 0::2] = keep_p
    emit[:, 1::2] = cross
    new_counts = emit.sum(axis=1)
    alive = new_counts > 0
    if not np.any(alive):
        return np.empty((0, 0, 3), dtype=np.float64), np.empty(0, dtype=np.int64), alive

    emit_a = emit[alive]
    counts_a = new_counts[alive]
    cand = np.empty((int(counts_a.size), 2 * v, 3), dtype=np.float64)
    cand[:, 0::2, :] = poly[alive]
    cand[:, 1::2, :] = inter[alive]

    max_v = int(counts_a.max())
    pos = np.cumsum(emit_a, axis=1) - 1
    bi, si = np.nonzero(emit_a)
    out = np.zeros((int(counts_a.size), max_v, 3), dtype=np.float64)
    out[bi, pos[bi, si]] = cand[bi, si]
    return out, counts_a, alive


def _polygon_area2_batch(poly, counts):
    """Return 2x area for each convex polygon (B, V, 3) with vertex count >= 3."""
    v = poly.shape[1]
    e1 = poly[:, 1:-1, :] - poly[:, 0:1, :]
    e2 = poly[:, 2:, :] - poly[:, 0:1, :]
    tri_valid = np.arange(2, v, dtype=np.int64)[None, :] < counts[:, None]
    norms = np.linalg.norm(np.cross(e1, e2), axis=2)
    return (norms * tri_valid).sum(axis=1)


def _strict_triangle_tet_batch(tris, normals, offsets, tolerance):
    """Batch strict-interior triangle/tet test in float64."""
    n = len(tris)
    if n == 0:
        return np.empty(0, dtype=bool)
    result = np.zeros(n, dtype=bool)
    active = np.arange(n, dtype=np.int64)
    poly = np.asarray(tris, dtype=np.float64)
    counts = np.full(n, 3, dtype=np.int64)
    act_normals = normals
    act_offsets = offsets
    for k in range(4):
        signed = np.einsum("bvi,bi->bv", poly, act_normals[:, k, :]) - act_offsets[:, k, None] - tolerance
        poly, counts, alive = _clip_halfspace_batch(poly, counts, signed)
        if not len(counts):
            return result
        if not np.all(alive):
            active = active[alive]
            act_normals = act_normals[alive]
            act_offsets = act_offsets[alive]
    enough = counts >= 3
    if not np.any(enough):
        return result
    if not np.all(enough):
        poly = poly[enough]
        counts = counts[enough]
        active = active[enough]
        act_normals = act_normals[enough]
        act_offsets = act_offsets[enough]

    center = poly.sum(axis=1) / counts[:, None]
    plane_vals = np.einsum("bi,bki->bk", center, act_normals) - act_offsets
    inside = np.all(plane_vals > tolerance, axis=1)
    if not np.any(inside):
        return result
    if not np.all(inside):
        poly = poly[inside]
        counts = counts[inside]
        active = active[inside]

    scale = _polygon_area2_batch(poly, counts)
    result[active[scale > tolerance * tolerance]] = True
    return result


def _strict_triangle_tet(tri, normals, offsets, tolerance):
    # Clip against all inward-facing halfspaces in SI, then check the convex
    # intersection polygon's centroid strictly inside all planes. This also
    # catches a contained cloth triangle with no boundary edge crossings.
    return bool(_strict_triangle_tet_batch(
        np.asarray(tri, dtype=np.float64)[None],
        np.asarray(normals, dtype=np.float64)[None],
        np.asarray(offsets, dtype=np.float64)[None],
        tolerance,
    )[0])


def _coplanar_face_overlap_batch(tris, faces, normals, tolerance, *, check_coplanar=True):
    """Batch positive-area common planar region test in float64."""
    n = len(tris)
    if n == 0:
        return np.empty(0, dtype=bool)
    result = np.zeros(n, dtype=bool)
    active = np.arange(n, dtype=np.int64)
    poly = np.asarray(tris, dtype=np.float64)
    act_faces = faces
    act_normals = normals
    if check_coplanar:
        dist = np.einsum("bvi,bi->bv", poly - act_faces[:, 0, None, :], act_normals)
        cop = np.all(np.abs(dist) <= tolerance, axis=1)
        if not np.any(cop):
            return result
        if not np.all(cop):
            poly = poly[cop]
            active = active[cop]
            act_faces = act_faces[cop]
            act_normals = act_normals[cop]

    counts = np.full(len(active), 3, dtype=np.int64)
    centers = act_faces.mean(axis=1)
    for i in range(3):
        p = act_faces[:, i, :]
        q = act_faces[:, (i + 1) % 3, :]
        inward = np.cross(act_normals, q - p)
        inward /= np.linalg.norm(inward, axis=1)[:, None]
        flip = np.einsum("bi,bi->b", centers - p, inward) < 0.0
        inward = np.where(flip[:, None], -inward, inward)
        signed = np.einsum("bvi,bi->bv", poly - p[:, None, :], inward) - tolerance
        poly, counts, alive = _clip_halfspace_batch(poly, counts, signed)
        if not len(counts):
            return result
        if not np.all(alive):
            active = active[alive]
            act_faces = act_faces[alive]
            act_normals = act_normals[alive]
            centers = centers[alive]

    enough = counts >= 3
    if not np.any(enough):
        return result
    if not np.all(enough):
        poly = poly[enough]
        counts = counts[enough]
        active = active[enough]

    area2 = _polygon_area2_batch(poly, counts)
    result[active[area2 > tolerance * tolerance]] = True
    return result


def _coplanar_face_overlap(tri, face, normal, tolerance):
    """Positive-area common planar region, excluding point/edge touching."""
    return bool(_coplanar_face_overlap_batch(
        np.asarray(tri, dtype=np.float64)[None],
        np.asarray(face, dtype=np.float64)[None],
        np.asarray(normal, dtype=np.float64)[None],
        tolerance,
        check_coplanar=True,
    )[0])


def _expand_box_cells(ids, lo_idx, hi_idx, gy, gz):
    """Expand 3D integer cell ranges into flat linearized cell keys and item IDs."""
    sx = hi_idx[:, 0] - lo_idx[:, 0] + 1
    sy = hi_idx[:, 1] - lo_idx[:, 1] + 1
    sz = hi_idx[:, 2] - lo_idx[:, 2] + 1
    counts = sx * sy * sz
    total = int(counts.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    rep = np.repeat(np.arange(len(ids), dtype=np.int64), counts)
    offsets = np.cumsum(counts) - counts
    local = np.arange(total, dtype=np.int64) - np.repeat(offsets, counts)
    sy_rep = np.repeat(sy, counts)
    sz_rep = np.repeat(sz, counts)
    dz = local % sz_rep
    tmp = local // sz_rep
    dy = tmp % sy_rep
    dx = tmp // sy_rep
    ix = lo_idx[rep, 0] + dx
    iy = lo_idx[rep, 1] + dy
    iz = lo_idx[rep, 2] + dz
    keys = (ix * gy + iy) * gz + iz
    return keys, ids[rep]


def _dedup_pairs(tri_ids, prim_ids, num_prims):
    """Deduplicate (tri_id, prim_id) pairs in deterministic ascending order."""
    if not len(tri_ids):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    max_tri = int(tri_ids.max())
    if (max_tri + 1) * num_prims < (1 << 62):
        keys = np.unique(tri_ids * np.int64(num_prims) + prim_ids)
        return keys // np.int64(num_prims), keys % np.int64(num_prims)
    pairs = np.unique(np.stack((tri_ids, prim_ids), axis=1), axis=0)
    return pairs[:, 0], pairs[:, 1]


def _chunked_aabb_pairs(q_ids, q_lo, q_hi, p_ids, p_lo, p_hi):
    """Yield (tri_id, prim_id) pairs with overlapping AABBs using bounded memory."""
    nq = len(q_ids)
    np_ = len(p_ids)
    if nq == 0 or np_ == 0:
        return
    if nq <= np_:
        q_step = max(1, _OVERFLOW_PAIR_BUDGET // max(1, np_))
        for qs in range(0, nq, q_step):
            qe = min(nq, qs + q_step)
            sub_qlo = q_lo[qs:qe]
            sub_qhi = q_hi[qs:qe]
            p_step = max(1, _OVERFLOW_PAIR_BUDGET // max(1, qe - qs))
            for ps in range(0, np_, p_step):
                pe = min(np_, ps + p_step)
                ov = np.all(
                    (p_hi[ps:pe][None, :, :] >= sub_qlo[:, None, :])
                    & (p_lo[ps:pe][None, :, :] <= sub_qhi[:, None, :]),
                    axis=2,
                )
                qi, pi = np.nonzero(ov)
                if len(qi):
                    yield q_ids[qs + qi], p_ids[ps + pi]
    else:
        p_step = max(1, _OVERFLOW_PAIR_BUDGET // max(1, nq))
        for ps in range(0, np_, p_step):
            pe = min(np_, ps + p_step)
            sub_plo = p_lo[ps:pe]
            sub_phi = p_hi[ps:pe]
            q_step = max(1, _OVERFLOW_PAIR_BUDGET // max(1, pe - ps))
            for qs in range(0, nq, q_step):
                qe = min(nq, qs + q_step)
                ov = np.all(
                    (sub_phi[None, :, :] >= q_lo[qs:qe, None, :])
                    & (sub_plo[None, :, :] <= q_hi[qs:qe, None, :]),
                    axis=2,
                )
                qi, pi = np.nonzero(ov)
                if len(qi):
                    yield q_ids[qs + qi], p_ids[ps + pi]


def _iter_spatial_grid_candidates(prim_lo, prim_hi, tri_lo, tri_hi):
    """Yield deduplicated (tri_ids, prim_ids) AABB-overlapping pairs via 3D uniform grid."""
    num_prims = len(prim_lo)
    num_tris = len(tri_lo)
    if num_prims == 0 or num_tris == 0:
        return

    global_lo = prim_lo.min(axis=0)
    global_hi = prim_hi.max(axis=0)
    active_mask = np.all((tri_hi >= global_lo) & (tri_lo <= global_hi), axis=1)
    active_tris = np.flatnonzero(active_mask)
    if not len(active_tris):
        return

    extents = prim_hi - prim_lo
    cell_size = np.ones(3, dtype=np.float64)
    grid_dims = np.ones(3, dtype=np.int64)
    for d in range(3):
        span = float(global_hi[d] - global_lo[d])
        if span <= 0.0:
            continue
        col = extents[:, d]
        med = float(np.median(col))
        if med <= 0.0:
            pos_col = col[col > 0.0]
            med = float(np.median(pos_col)) if pos_col.size else span
        h = max(2.0 * med, span / float(_GRID_MAX_DIM), 1e-12)
        gd = int(np.floor(span / h)) + 1
        if gd >= _GRID_MAX_DIM:
            gd = _GRID_MAX_DIM
            h = span / float(_GRID_MAX_DIM - 1)
        elif gd < 1:
            gd = 1
        cell_size[d] = h
        grid_dims[d] = gd

    max_idx_f = (grid_dims - 1).astype(np.float64)
    gy = int(grid_dims[1])
    gz = int(grid_dims[2])

    p_lo_idx = np.clip(np.floor((prim_lo - global_lo) / cell_size), 0.0, max_idx_f).astype(np.int64)
    p_hi_idx = np.clip(np.floor((prim_hi - global_lo) / cell_size), 0.0, max_idx_f).astype(np.int64)
    p_span = p_hi_idx - p_lo_idx + 1
    p_ncells = p_span[:, 0] * p_span[:, 1] * p_span[:, 2]
    p_regular_mask = p_ncells <= _MAX_CELLS_PER_PRIM
    reg_prim_ids = np.flatnonzero(p_regular_mask)
    overflow_prim_ids = np.flatnonzero(~p_regular_mask)

    if len(reg_prim_ids):
        p_keys, p_vals = _expand_box_cells(
            reg_prim_ids, p_lo_idx[reg_prim_ids], p_hi_idx[reg_prim_ids], gy, gz
        )
        sort_ord = np.argsort(p_keys)
        sorted_keys = p_keys[sort_ord]
        sorted_prim_ids = p_vals[sort_ord]
        change = np.empty(len(sorted_keys), dtype=bool)
        change[0] = True
        change[1:] = sorted_keys[1:] != sorted_keys[:-1]
        cell_starts = np.flatnonzero(change)
        unique_keys = sorted_keys[cell_starts]
        cell_counts = np.diff(np.append(cell_starts, len(sorted_keys)))
    else:
        unique_keys = np.empty(0, dtype=np.int64)
        cell_starts = np.empty(0, dtype=np.int64)
        cell_counts = np.empty(0, dtype=np.int64)
        sorted_prim_ids = np.empty(0, dtype=np.int64)

    act_lo = tri_lo[active_tris]
    act_hi = tri_hi[active_tris]
    q_lo_idx = np.clip(np.floor((act_lo - global_lo) / cell_size), 0.0, max_idx_f).astype(np.int64)
    q_hi_idx = np.clip(np.floor((act_hi - global_lo) / cell_size), 0.0, max_idx_f).astype(np.int64)
    q_span = q_hi_idx - q_lo_idx + 1
    q_ncells = q_span[:, 0] * q_span[:, 1] * q_span[:, 2]
    q_regular_mask = q_ncells <= _MAX_CELLS_PER_QUERY
    reg_q_pos = np.flatnonzero(q_regular_mask)
    overflow_q_pos = np.flatnonzero(~q_regular_mask)

    def _filter_aabb(ct, cp):
        m = (prim_hi[cp, 0] >= tri_lo[ct, 0]) & (prim_lo[cp, 0] <= tri_hi[ct, 0])
        if not np.any(m):
            return None, None
        ct, cp = ct[m], cp[m]
        m = (prim_hi[cp, 1] >= tri_lo[ct, 1]) & (prim_lo[cp, 1] <= tri_hi[ct, 1])
        if not np.any(m):
            return None, None
        ct, cp = ct[m], cp[m]
        m = (prim_hi[cp, 2] >= tri_lo[ct, 2]) & (prim_lo[cp, 2] <= tri_hi[ct, 2])
        if not np.any(m):
            return None, None
        return ct[m], cp[m]

    # 1. Regular queries vs regular spatial grid (chunked to bound memory).
    if len(reg_q_pos) and len(unique_keys):
        n_unique = len(unique_keys)
        for cs in range(0, len(reg_q_pos), _QUERY_CHUNK_SIZE):
            ce = min(len(reg_q_pos), cs + _QUERY_CHUNK_SIZE)
            chunk_pos = reg_q_pos[cs:ce]
            chunk_tri_ids = active_tris[chunk_pos]
            q_keys, q_tids = _expand_box_cells(
                chunk_tri_ids, q_lo_idx[chunk_pos], q_hi_idx[chunk_pos], gy, gz
            )
            if not len(q_keys):
                continue
            pos = np.searchsorted(unique_keys, q_keys)
            in_bounds = pos < n_unique
            hit_mask = np.zeros(len(q_keys), dtype=bool)
            hit_mask[in_bounds] = unique_keys[pos[in_bounds]] == q_keys[in_bounds]
            if not np.any(hit_mask):
                continue
            hit_pos = pos[hit_mask]
            hit_tids = q_tids[hit_mask]
            h_counts = cell_counts[hit_pos]
            h_starts = cell_starts[hit_pos]
            total_raw = int(h_counts.sum())
            if total_raw <= _MAX_RAW_PAIRS:
                cand_tri = np.repeat(hit_tids, h_counts)
                offsets = np.cumsum(h_counts) - h_counts
                local = np.arange(total_raw, dtype=np.int64) - np.repeat(offsets, h_counts)
                cand_prim = sorted_prim_ids[np.repeat(h_starts, h_counts) + local]
                ft, fp = _filter_aabb(cand_tri, cand_prim)
                if ft is not None:
                    yield _dedup_pairs(ft, fp, num_prims)
            else:
                cum = np.cumsum(h_counts)
                sub_tris = []
                sub_prims = []
                start_i = 0
                while start_i < len(h_counts):
                    base = 0 if start_i == 0 else int(cum[start_i - 1])
                    end_i = int(np.searchsorted(cum, base + _MAX_RAW_PAIRS, side="right"))
                    if end_i <= start_i:
                        end_i = start_i + 1
                    sc = h_counts[start_i:end_i]
                    ss = h_starts[start_i:end_i]
                    st = hit_tids[start_i:end_i]
                    sub_total = int(sc.sum())
                    ct = np.repeat(st, sc)
                    offs = np.cumsum(sc) - sc
                    loc = np.arange(sub_total, dtype=np.int64) - np.repeat(offs, sc)
                    cp = sorted_prim_ids[np.repeat(ss, sc) + loc]
                    ft, fp = _filter_aabb(ct, cp)
                    if ft is not None:
                        sub_tris.append(ft)
                        sub_prims.append(fp)
                    start_i = end_i
                if sub_tris:
                    yield _dedup_pairs(np.concatenate(sub_tris), np.concatenate(sub_prims), num_prims)

    # 2. Regular queries vs overflow primitives.
    if len(reg_q_pos) and len(overflow_prim_ids):
        reg_tri_ids = active_tris[reg_q_pos]
        yield from _chunked_aabb_pairs(
            reg_tri_ids,
            act_lo[reg_q_pos],
            act_hi[reg_q_pos],
            overflow_prim_ids,
            prim_lo[overflow_prim_ids],
            prim_hi[overflow_prim_ids],
        )

    # 3. Overflow queries vs all primitives.
    if len(overflow_q_pos):
        ov_tri_ids = active_tris[overflow_q_pos]
        all_prim_ids = np.arange(num_prims, dtype=np.int64)
        yield from _chunked_aabb_pairs(
            ov_tri_ids,
            act_lo[overflow_q_pos],
            act_hi[overflow_q_pos],
            all_prim_ids,
            prim_lo,
            prim_hi,
        )


def _shared_face_topology(t):
    # Canonical topological face ownership, not coordinate-based welding.
    raw = np.sort(t[:, [[1,2,3],[0,2,3],[0,1,3],[0,1,2]]].reshape(-1,3),axis=1)
    face_ids, inv, counts = np.unique(raw,axis=0,return_inverse=True,return_counts=True)
    if np.any(counts > 2):
        raise ValueError("nonmanifold tetrahedron face ownership")
    shared = np.flatnonzero(counts == 2)
    if not len(shared):
        return (np.empty((0,3),dtype=np.int64),np.empty((0,2),dtype=np.int64),np.empty((0,2),dtype=np.int64))
    owner_order = np.argsort(inv,kind="stable")
    starts = np.r_[0,np.cumsum(counts)]
    owner = np.stack((owner_order[starts[shared]]//4,owner_order[starts[shared]+1]//4),axis=1)
    opposite = np.stack((owner_order[starts[shared]]%4,owner_order[starts[shared]+1]%4),axis=1)
    return face_ids[shared],owner,opposite


def _shared_face_intrusions(pos, t, tri, tolerance, topology, tri_lo=None, tri_hi=None):
    face_ids, owner, opposite = topology
    if not len(face_ids):
        return []
    faces = pos[face_ids]
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    side = np.einsum("ikj,ij->ik", pos[t[owner, opposite]] - faces[:, 0, None, :], normals)
    # A folded pair no longer has an interior common face; never call that
    # geometry an empty/successful intrusion check.
    if np.any(side[:, 0] * side[:, 1] >= 0):
        raise ValueError("shared tetrahedron faces lack opposite-side owners")
    lo, hi = faces.min(axis=1), faces.max(axis=1)
    if tri_lo is None or tri_hi is None:
        tri_lo, tri_hi = tri.min(axis=1), tri.max(axis=1)
    padded_lo = tri_lo - tolerance
    padded_hi = tri_hi + tolerance

    raw_hits = []
    for cand_tri, cand_face in _iter_spatial_grid_candidates(lo, hi, padded_lo, padded_hi):
        tri_v = tri[cand_tri]
        plane_dist = np.einsum("plj,pj->pl", tri_v - faces[cand_face, 0, None, :], normals[cand_face])
        cop = np.all(np.abs(plane_dist) <= tolerance, axis=1)
        if not np.any(cop):
            continue
        cop_tri = cand_tri[cop]
        cop_face = cand_face[cop]
        overlaps = _coplanar_face_overlap_batch(
            tri_v[cop], faces[cop_face], normals[cop_face], tolerance, check_coplanar=False
        )
        if np.any(overlaps):
            for i_val, j_val in zip(cop_tri[overlaps].tolist(), cop_face[overlaps].tolist()):
                raw_hits.append((i_val, float(lo[j_val, 0]), j_val))

    if not raw_hits:
        return []
    raw_hits.sort()
    return [
        {
            "triangle_id": i_val,
            "face_vertex_ids": face_ids[j_val].tolist(),
            "neighbor_tet_ids": sorted(owner[j_val].tolist()),
        }
        for i_val, _, j_val in raw_hits
    ]


def _triangle_tet_penetration_validated(pos, t, cloth, f, *, tol=1e-9, shared_topology=None):
    """Core penetration check assuming pos, cloth, t, f, and tol are already validated."""
    tet = pos[t]
    tri = cloth[f]
    lo, hi = tet.min(axis=1), tet.max(axis=1)
    normals = []
    offsets = []
    for i, face in enumerate(((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))):
        plane = tet[:, face]
        normal = np.cross(plane[:, 1] - plane[:, 0], plane[:, 2] - plane[:, 0])
        length = np.linalg.norm(normal, axis=1)
        if np.any(length <= tol**2):
            raise ValueError("degenerate tetrahedron plane")
        normal /= length[:, None]
        side = np.einsum("ij,ij->i", normal, tet[:, i] - plane[:, 0])
        if np.any(np.abs(side) <= tol):
            raise ValueError("degenerate tetrahedron")
        normal *= np.where(side > 0, 1., -1.)[:, None]
        normals.append(normal)
        offsets.append(np.einsum("ij,ij->i", normal, plane[:, 0]))
    normals = np.stack(normals, axis=1)
    offsets = np.stack(offsets, axis=1)
    if np.any(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) <= tol**2):
        raise ValueError("degenerate cloth triangle")

    tri_lo, tri_hi = tri.min(axis=1), tri.max(axis=1)
    pairs = 0
    hit_tri, hit_tet = set(), set()
    for cand_tri, cand_tet in _iter_spatial_grid_candidates(lo, hi, tri_lo, tri_hi):
        tri_v = tri[cand_tri]
        tet_n = normals[cand_tet]
        tet_o = offsets[cand_tet]
        # Plane rejection before exact polygon clipping.
        side = np.einsum("pkj,plj->pkl", tet_n, tri_v) - tet_o[:, :, None]
        keep = np.all(np.max(side, axis=2) > tol, axis=1)
        if not np.any(keep):
            continue
        k_tri = cand_tri[keep]
        k_tet = cand_tet[keep]
        strict = _strict_triangle_tet_batch(tri_v[keep], tet_n[keep], tet_o[keep], tol)
        if np.any(strict):
            h_tri = k_tri[strict]
            h_tet = k_tet[strict]
            pairs += int(len(h_tri))
            hit_tri.update(h_tri.tolist())
            hit_tet.update(h_tet.tolist())

    if shared_topology is None:
        shared_topology = _shared_face_topology(t)
    shared_hits = _shared_face_intrusions(pos, t, tri, tol, shared_topology, tri_lo=tri_lo, tri_hi=tri_hi)
    shared_tri = {x["triangle_id"] for x in shared_hits}
    shared_tet = {i for x in shared_hits for i in x["neighbor_tet_ids"]}
    return {"pair_count": pairs, "triangle_count": len(hit_tri), "tet_count": len(hit_tet),
            "triangle_ids": sorted(hit_tri), "tet_ids": sorted(hit_tet),
            "solid_intrusion": {"strict_tet_pairs": pairs,
                "shared_face_pairs": len(shared_hits),
                "contact_record_count": pairs + len(shared_hits),
                "triangle_count": len(hit_tri | shared_tri),
                "triangle_ids": sorted(hit_tri | shared_tri),
                "tet_ids": sorted(hit_tet | shared_tet),
                "shared_face_hits": shared_hits}}


def triangle_tet_penetration(positions_m, tet_indices, cloth_positions_m, cloth_triangles, *, tolerance_m=1e-9, _shared_topology=None):
    """Count strict-interior triangle/tet pairs and distinct intersecting IDs.

    Uses a pure-NumPy 3D uniform spatial grid broadphase with overflow buckets
    and batched float64 polygon clipping; no all-pair allocation. Degenerate
    tetrahedra or cloth triangles are rejected rather than silently treated as
    clear.
    """
    pos = _points(positions_m, (None, 3), "positions")
    cloth = _points(cloth_positions_m, (None, 3), "cloth_positions")
    t = _ids(tet_indices, len(pos), "tets", 4)
    f = _ids(cloth_triangles, len(cloth), "cloth_triangles", 3)
    tol = float(tolerance_m)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("invalid penetration tolerance")
    return _triangle_tet_penetration_validated(pos, t, cloth, f, tol=tol, shared_topology=_shared_topology)


def evaluate_closeup_metrics(*, rest_positions_m, positions_m, tet_indices,
                             pin_indices, pin_targets_m, band_indices,
                             lower_shoulder_indices, upper_shoulder_indices,
                             radial_unit_vectors, load_frame_indices,
                             release_frame_indices, cloth_positions_m=None,
                             cloth_triangles=None, sample_source="unspecified",
                             include_volume_audit=False):
    """Return JSON-safe SI→mm metrics on explicitly identified frame samples."""
    if type(include_volume_audit) is not bool:
        raise ValueError("include_volume_audit must be boolean")
    if not isinstance(sample_source, str) or not sample_source.strip():
        raise ValueError("sample_source must be a nonempty string")
    rest = _points(rest_positions_m, (None, 3), "rest_positions")
    n = len(rest)
    pos = _points(positions_m, (None, n, 3), "positions", finite=False)
    nf = len(pos)
    t = _ids(tet_indices, n, "tets", 4)
    pins = _ids(pin_indices, n, "pins", allow_empty=True)
    pt = np.asarray(pin_targets_m)
    if not len(pins) and pt.shape == (0,):
        pt = np.empty((0,3))
    if pt.ndim == 2:
        pt = np.broadcast_to(_points(pt, (len(pins), 3), "pin_targets", finite=False), (nf, len(pins), 3))
    pt = _points(pt, (nf, len(pins), 3), "pin_targets", finite=False)
    b, l, u = [_ids(x, n, name) for x, name in zip(
        (band_indices, lower_shoulder_indices, upper_shoulder_indices), ("band", "lower", "upper"))]
    combined = np.concatenate((b, l, u, pins))
    if len(np.unique(combined)) != len(combined):
        raise ValueError("cohorts and pins must be disjoint")
    radial = _points(radial_unit_vectors, (n, 3), "radial_unit_vectors")
    if not np.allclose(np.linalg.norm(radial[np.concatenate((b, l, u))], axis=1), 1., rtol=0., atol=1e-6):
        raise ValueError("selected material radial directions must be unit")
    load = _ids(load_frame_indices, nf, "load_frames")
    release = _ids(release_frame_indices, nf, "release_frames")
    if np.any(np.diff(load) <= 0) or np.any(np.diff(release) <= 0) or load[-1] >= release[0]:
        raise ValueError("load/release frames must be chronological and disjoint")
    rd = _det(rest[t])
    if not np.isfinite(rd).all() or np.any(rd <= 0):
        raise ValueError("rest tets must be positively oriented")
    displacements = np.einsum("fij,ij->fi", pos-rest, radial) * 1000.
    indent = -displacements[:, b]
    band = _trajectory_summary(indent, load)
    lower = _trajectory_summary(displacements[:, l], load)
    upper = _trajectory_summary(displacements[:, u], load)
    peak = band["peak_frame"]
    joint_hold = [{"frame": int(i), "indent_mm": float(np.median(indent[i])),
                   "lower_bulge_mm": float(np.median(displacements[i, l])),
                   "upper_bulge_mm": float(np.median(displacements[i, u]))}
                  for i in load if np.isfinite(displacements[i, np.concatenate((b,l,u))]).all()]
    joint_peak = next((x for x in joint_hold if x["frame"] == peak), None)
    final = int(release[-1])
    end = indent[final]
    rebound = None
    if peak is not None and np.isfinite(end).all():
        peak_mm = band["peak_mm"]
        recovered = peak_mm - float(np.median(end))
        rebound = {"recovered_mm": recovered,
                   "percent": None if peak_mm <= 0 else 100.*recovered/peak_mm,
                   "per_vertex_recovered_mm": _summary(indent[peak]-end)}
    residual = np.abs(displacements[final, np.concatenate((b,l,u))])
    if len(release) > 1:
        settling = np.linalg.norm(pos[release[1:]]-pos[release[:-1]], axis=2)*1000.
        final_step = _summary(settling[-1])
    else:
        final_step = None
    nan_pos = int((~np.isfinite(pos)).sum())
    nan_pin = int((~np.isfinite(pt)).sum())
    inversion = []
    volume_rows = []
    if include_volume_audit:
        # Each determinant is six times the signed physical volume in m^3.
        # Ratio of sums is the rest-volume-weighted mean J, not mean(J).
        rest_total = float(np.sum(rd, dtype=np.float64) / 6.)
        if not np.isfinite(rest_total) or rest_total <= 0:
            raise ValueError("invalid total rest volume")
    for frame in pos:
        d = _det(frame[t])
        valid = np.isfinite(d)
        if include_volume_audit:
            # Never let a flipped/collapsed tet cancel a good one and make a
            # high retention ratio look like a valid incompressibility result.
            total = float(np.sum(d, dtype=np.float64) / 6.) if valid.all() and (d > 0.).all() else None
            pct = None if total is None else 100. * (total / rest_total)
            ok = pct is not None and np.isfinite(pct)
            volume_rows.append({"frame": len(volume_rows), "valid": bool(ok),
                                "signed_volume_m3": total if ok else None,
                                "volume_pct_rest": pct if ok else None})
        inversion.append({"inverted": int((d[valid]<0).sum()),
                          "degenerate": int((d[valid]==0).sum()),
                          "nonfinite": int((~valid).sum()),
                          "min_signed_volume_m3": None if not valid.any() else float(d[valid].min()/6.),
                          "min_j": None if not valid.any() else float(np.min(d[valid]/rd[valid]))})
    drift = np.linalg.norm(pos[:, pins] - pt, axis=2)*1000.
    contacts = None
    nan_cloth = 0
    if (cloth_positions_m is None) != (cloth_triangles is None):
        raise ValueError("cloth positions and triangles must be supplied together")
    if cloth_positions_m is not None:
        cp = _points(cloth_positions_m, (nf, None, 3), "cloth_positions", finite=False)
        fc = _ids(cloth_triangles, cp.shape[1], "cloth_triangles", 3)
        nan_cloth = int((~np.isfinite(cp)).sum())
        per_frame = []
        shared = _shared_face_topology(t)
        for i in range(nf):
            if not np.isfinite(pos[i]).all() or not np.isfinite(cp[i]).all():
                per_frame.append({"frame": i, "valid": False, "reason": "nonfinite"})
                continue
            try:
                result = _triangle_tet_penetration_validated(pos[i], t, cp[i], fc, shared_topology=shared)
            except ValueError as e:
                per_frame.append({"frame": i, "valid": False, "reason": str(e)})
            else:
                per_frame.append({"frame": i, "valid": True, **result})
        counts = [x["pair_count"] for x in per_frame if x["valid"]]
        contacts = {"sampled_only": True, "valid_frames": len(counts),
                    "total_pairs": sum(counts), "max_pairs_per_frame": max(counts) if counts else None,
                    "solid_intrusion": {
                        "total_shared_face_pairs": sum(x["solid_intrusion"]["shared_face_pairs"] for x in per_frame if x["valid"]),
                        "total_contact_records": sum(x["solid_intrusion"]["contact_record_count"] for x in per_frame if x["valid"]),
                        "total_triangle_frame_hits": sum(x["solid_intrusion"]["triangle_count"] for x in per_frame if x["valid"]),
                        "unique_triangle_ids": sorted({i for x in per_frame if x["valid"] for i in x["solid_intrusion"]["triangle_ids"]}),
                        "complete": len(counts)==nf},
                    "per_frame": per_frame}
    exact_nan = int(np.isnan(pos).sum()+np.isnan(pt).sum())
    if cloth_positions_m is not None:
        exact_nan += int(np.isnan(cp).sum())
    audit = {}
    if include_volume_audit:
        audit["volume_audit"] = {
            "rest_signed_volume_m3": rest_total, "complete": all(row["valid"] for row in volume_rows),
            "peak_frame": peak, "peak_indent_volume_pct_rest":
                None if peak is None else volume_rows[peak]["volume_pct_rest"],
            "final_release_frame": final, "final_release_volume_pct_rest": volume_rows[final]["volume_pct_rest"],
            "per_frame": volume_rows,
        }
    return {**audit, "sample_source": sample_source, "sampled_only": True, "swept_verified": False,
            "peak_indent_mm": band["peak_mm"],
            "upper_bulge_mm": None if joint_peak is None else joint_peak["upper_bulge_mm"],
            "lower_bulge_mm": None if joint_peak is None else joint_peak["lower_bulge_mm"],
            "joint_hold": joint_hold, "joint_peak": joint_peak,
            "rebound_mm": None if rebound is None else rebound["recovered_mm"],
            "post_release_residual_mm": None if _summary(residual) is None else float(residual.max()),
            "cloth_tet_intersections": None if contacts is None or contacts["valid_frames"] != nf else contacts["total_pairs"],
            "solid_intrusion": None if contacts is None else contacts["solid_intrusion"],
            "solid_intrusions": None if contacts is None or contacts["valid_frames"] != nf else contacts["solid_intrusion"]["total_triangle_frame_hits"],
            "inverted_tets": sum(x["inverted"] for x in inversion),
            "max_pin_drift_mm": None if not np.isfinite(drift).all() else (float(drift.max()) if drift.size else 0.),
            "nan_count": exact_nan,
            "infinity_count": nan_pos+nan_pin+nan_cloth-exact_nan,
            "units": {"displacement": "mm", "signed_volume": "m^3"},
            "sample_frames": nf, "load_frame_indices": load.tolist(),
            "release_frame_indices": release.tolist(), "cohorts": {
                "band": b.tolist(), "lower_shoulder": l.tolist(), "upper_shoulder": u.tolist()},
            "band_indentation": band, "lower_shoulder_bulge": lower,
            "upper_shoulder_bulge": upper, "release_rebound": rebound,
            "final_residual_mm": _summary(residual), "final_release_step_mm": final_step,
            "inversions": {"total_inverted": sum(x["inverted"] for x in inversion),
                "total_degenerate": sum(x["degenerate"] for x in inversion),
                "total_nonfinite": sum(x["nonfinite"] for x in inversion), "per_frame": inversion},
            "pin_drift_mm": _summary(drift), "nonfinite": {
                "position_components": nan_pos, "pin_target_components": nan_pin,
                "cloth_components": nan_cloth, "total": nan_pos+nan_pin+nan_cloth},
            "cloth_tet_penetration": contacts}
