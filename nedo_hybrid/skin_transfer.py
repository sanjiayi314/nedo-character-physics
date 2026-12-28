# SPDX-License-Identifier: Apache-2.0
"""Strain-limited transfer from a tetrahedral cage to an undercut skin patch.

The cage can remain valid while interpolation across its elements inverts a
small surface triangle, especially after blending into a fixed crease. Work
on *blended displacements*, including the immobile one-ring. The reference
is always the same animated pose. No temporal state or solver feedback.
"""
from __future__ import annotations

import numpy as np


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _build_csr(keys, values, n):
    """Build a CSR adjacency table mapping each key in [0, n) to its values."""
    counts = np.bincount(keys, minlength=n)
    indptr = np.empty(n + 1, dtype=np.intp)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    if keys.size:
        order = np.argsort(keys, kind="mergesort")
        indices = values[order]
    else:
        indices = np.empty(0, dtype=np.intp)
    return indptr, counts, indices


def _gather_csr_raw(indptr, counts_arr, indices, verts):
    """Gather raw (non-deduplicated) CSR items incident to ``verts``."""
    if verts.size == 0:
        return np.empty(0, dtype=np.intp)
    starts = indptr[verts]
    counts = counts_arr[verts]
    total = int(counts.sum())
    if total == 0:
        return np.empty(0, dtype=np.intp)
    if verts.size == 1:
        s = int(starts[0])
        return indices[s : s + total]
    offsets = np.arange(total, dtype=np.intp) - np.repeat(np.cumsum(counts) - counts, counts)
    return indices[np.repeat(starts, counts) + offsets]


def _expand_csr(indptr, counts_arr, indices, verts, seen_buf):
    """Gather unique CSR items incident to ``verts`` using an L1-resident bitmask."""
    raw = _gather_csr_raw(indptr, counts_arr, indices, verts)
    if raw.size == 0:
        return raw
    seen_buf[raw] = True
    out = np.flatnonzero(seen_buf)
    seen_buf[out] = False
    return out


def _scatter_into(indices, vectors, n, out):
    """Accumulate (M, 3) vectors by vertex index directly into preallocated (n, 3) buffer."""
    out[:, 0] = np.bincount(indices, vectors[:, 0], minlength=n)
    out[:, 1] = np.bincount(indices, vectors[:, 1], minlength=n)
    out[:, 2] = np.bincount(indices, vectors[:, 2], minlength=n)
    return out


class SkinPatch:
    """Local indices are ordered by ascending active vertex, then fixed rim."""

    def __init__(self, triangles, weights, rest, outward):
        self.weights = np.asarray(weights, dtype=np.float64)
        self.faces = np.asarray(triangles)
        self.axis = np.asarray(outward, dtype=np.float64)
        self.n = len(rest)
        count = len(self.weights)
        if (self.faces.ndim != 2 or self.faces.shape[1] != 3
                or self.faces.dtype.kind not in "iu" or not self.faces.size
                or self.faces.max() >= self.n or self.faces.min() < 0
                or count > self.n or not count or self.weights.shape != (count,)
                or not np.all((self.weights > 0) & (self.weights <= 1))
                or self.axis.shape != (3,) or not np.isfinite(self.axis).all()
                or _norm(self.axis) < 1e-12):
            raise ValueError("Invalid skin patch topology, weights or axis")
        self.axis = self.axis / _norm(self.axis)
        self.rest = np.asarray(rest[:count], dtype=np.float64)
        self.rest = self.rest - self.rest.mean(axis=0)
        edges = self.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        self.i, self.j = edges[edges[:, 0] < count].T
        self.mobility = np.zeros(self.n)
        self.mobility[:count] = self.weights

        # Precompute topology invariants and CSR adjacency structures once.
        self._count = count
        self._edge_count = len(self.i)
        self._a = np.concatenate([self.i, self.j])
        self._b = np.concatenate([self.j, self.i])
        self._f0 = np.ascontiguousarray(self.faces[:, 0])
        self._f1 = np.ascontiguousarray(self.faces[:, 1])
        self._f2 = np.ascontiguousarray(self.faces[:, 2])
        self._inv_edge_mobility = 1.0 / (self.mobility[self.i] + self.mobility[self.j])

        # Precompute steep attachment transition ramp mask and active ramp subset.
        ramp = np.zeros(self.n, dtype=np.float64)
        if self._a.size:
            np.maximum.at(ramp, self._a, np.abs(self.mobility[self._b] - self.mobility[self._a]))
            if ramp.any():
                np.maximum.at(ramp, self._a, 0.5 * ramp[self._b])
        self._has_ramp = bool(ramp.any())
        if self._has_ramp:
            self._ramp_scale = np.minimum(1.0, 2.0 * ramp)
            ramp_mask = (self._ramp_scale[self._a] > 0.0) & (self.mobility[self._a] > 0.0)
            self._ramp_a = self._a[ramp_mask]
            self._ramp_b = self._b[ramp_mask]
            e_both = np.concatenate([
                np.arange(self._edge_count, dtype=np.intp),
                np.arange(self._edge_count, dtype=np.intp),
            ])
            self._ramp_edge_idx = e_both[ramp_mask]
            self._ramp_verts, self._ramp_a_local = np.unique(
                self._ramp_a, return_inverse=True
            )
        else:
            self._ramp_scale = None
            self._ramp_a = np.empty(0, dtype=np.intp)
            self._ramp_b = np.empty(0, dtype=np.intp)
            self._ramp_edge_idx = np.empty(0, dtype=np.intp)
            self._ramp_verts = np.empty(0, dtype=np.intp)
            self._ramp_a_local = np.empty(0, dtype=np.intp)

        # CSR vertex -> incident undirected edges, directed arcs, and faces.
        edge_ids = np.concatenate([
            np.arange(self._edge_count, dtype=np.intp),
            np.arange(self._edge_count, dtype=np.intp),
        ])
        self._v_edge_indptr, self._v_edge_counts, self._v_edge_indices = _build_csr(
            self._a, edge_ids, self.n
        )
        arc_ids = np.arange(2 * self._edge_count, dtype=np.intp)
        self._out_arc_indptr, self._out_arc_counts, self._out_arc_indices = _build_csr(
            self._a, arc_ids, self.n
        )
        self._in_arc_indptr, self._in_arc_counts, self._in_arc_indices = _build_csr(
            self._b, arc_ids, self.n
        )
        face_ids = np.repeat(np.arange(len(self.faces), dtype=np.intp), 3)
        self._v_face_indptr, self._v_face_counts, self._v_face_indices = _build_csr(
            self.faces.ravel(), face_ids, self.n
        )
        self._last_stats: dict[str, int] = {}

    def _scatter(self, indices, vectors):
        out = np.empty((self.n, 3), dtype=np.float64)
        return _scatter_into(indices, vectors, self.n, out)

    def transfer(self, pose, blended_delta):
        """Return active displacements, in the same frame and units as pose."""
        x = np.asarray(pose, dtype=np.float64)
        count = self._count
        n = self.n
        if x.shape != (n, 3) or np.shape(blended_delta) != (count, 3):
            raise ValueError("Skin patch does not match animated topology")
        # Co-rotate the attachment direction with the animated region. A rigid
        # character rotation must not change the result in material space.
        u, _, vt = np.linalg.svd(self.rest.T @ (x[:count] - x[:count].mean(axis=0)))
        u[:, -1] *= np.sign(np.linalg.det(u @ vt))
        axis = self.axis @ u @ vt
        ax0, ax1, ax2 = float(axis[0]), float(axis[1]), float(axis[2])

        x0 = np.ascontiguousarray(x[:, 0])
        x1 = np.ascontiguousarray(x[:, 1])
        x2 = np.ascontiguousarray(x[:, 2])

        i, j = self.i, self.j
        edge_count = self._edge_count
        ex = x0[j] - x0[i]
        ey = x1[j] - x1[i]
        ez = x2[j] - x2[i]
        length = np.sqrt(ex * ex + ey * ey + ez * ez)
        scale = max(float(np.median(length)), 1e-12) if edge_count else 1e-12
        eps = scale * 1e-9

        bd = np.asarray(blended_delta, dtype=np.float64)
        qx = np.zeros(n, dtype=np.float64)
        qy = np.zeros(n, dtype=np.float64)
        qz = np.zeros(n, dtype=np.float64)
        qx[:count] = bd[:, 0]
        qy[:count] = bd[:, 1]
        qz[:count] = bd[:, 2]

        # Stage 1: Diffuse displacement over short skin edges. Leave authored
        # rest detail, unowned samples and uniform translation exactly alone.
        a, b = self._a, self._b
        mobility = self.mobility
        if edge_count:
            c_undir = np.clip(scale / np.maximum(length, eps), 0.2, 5.0) ** 1.5
            c_both = np.concatenate([c_undir, c_undir])
            w_sum = np.bincount(a, c_both, minlength=n)
            factor = 0.60 * mobility / np.maximum(w_sum, 1e-12)
            for _ in range(5):
                qx += factor * (np.bincount(a, c_both * qx[b], minlength=n) - w_sum * qx)
                qy += factor * (np.bincount(a, c_both * qy[b], minlength=n) - w_sum * qy)
                qz += factor * (np.bincount(a, c_both * qz[b], minlength=n) - w_sum * qz)

            # A steep attachment ramp feeds alternating corrections into the
            # strain projections. Extend diffusion across the transition and its
            # first neighbour only. Preserve the response on the free plateau.
            if self._has_ramp and self._ramp_verts.size:
                rv = self._ramp_verts
                ra_local = self._ramp_a_local
                rb = self._ramp_b
                rc = c_undir[self._ramp_edge_idx]
                relax_rv = factor[rv] * self._ramp_scale[rv]
                w_sum_rv = w_sum[rv]
                k_rv = rv.size
                for _ in range(4):
                    qx[rv] += relax_rv * (
                        np.bincount(ra_local, rc * qx[rb], minlength=k_rv) - w_sum_rv * qx[rv]
                    )
                    qy[rv] += relax_rv * (
                        np.bincount(ra_local, rc * qy[rb], minlength=k_rv) - w_sum_rv * qy[rv]
                    )
                    qz[rv] += relax_rv * (
                        np.bincount(ra_local, rc * qz[rb], minlength=k_rv) - w_sum_rv * qz[rv]
                    )

        # Stage 2: Local strain projections. Bound compression along the
        # attachment direction even on nearly transverse edges, where stretch
        # alone cannot detect a reversal. Split corrections by skin mobility.
        span = ex * ax0 + ey * ax1 + ez * ax2
        # Transverse material edges stay transverse after the SVD. Otherwise
        # a round-off sign can activate opposite one-sided constraints.
        span[np.abs(span) <= 1.0e-12 * scale] = 0.0
        # Separate axial and transverse strain. Fold sign into asymmetric
        # [ax_lo, ax_hi] bounds so sign * clip(sign * axial, floor, ceil)
        # becomes clip(axial, ax_lo, ax_hi).
        axial_floor = -np.minimum(0.70 * np.abs(span), 0.50 * length)
        axial_ceil = 0.50 * length
        pos_span = span > 0.0
        neg_span = span < 0.0
        ax_lo = np.where(pos_span, axial_floor, np.where(neg_span, -axial_ceil, 0.0))
        ax_hi = np.where(pos_span, axial_ceil, np.where(neg_span, -axial_floor, 0.0))
        lim_t = 0.68 * length
        tol_sq = np.maximum(0.002 * length, eps) ** 2
        inv_mob = self._inv_edge_mobility
        mob86 = 0.86 * mobility
        seen_e = np.zeros(edge_count, dtype=bool)
        dense_v_thresh = int(count * 0.45)
        dense_e_thresh = int(edge_count * 0.85)
        active_e = None
        strain_iters = 0
        strain_edges_checked = 0
        if edge_count:
            for _ in range(80):
                strain_iters += 1
                if active_e is None:
                    strain_edges_checked += edge_count
                    ai, aj = i, j
                    a_lo, a_hi = ax_lo, ax_hi
                    a_lim_t = lim_t
                    a_tol_sq = tol_sq
                    a_inv_mob = inv_mob
                else:
                    m = active_e.size
                    if m == 0:
                        break
                    strain_edges_checked += m
                    ai = i[active_e]
                    aj = j[active_e]
                    a_lo = ax_lo[active_e]
                    a_hi = ax_hi[active_e]
                    a_lim_t = lim_t[active_e]
                    a_tol_sq = tol_sq[active_e]
                    a_inv_mob = inv_mob[active_e]

                dx = qx[aj] - qx[ai]
                dy = qy[aj] - qy[ai]
                dz = qz[aj] - qz[ai]
                axial = dx * ax0 + dy * ax1 + dz * ax2
                d_sq = dx * dx + dy * dy + dz * dz
                trans_sq = np.maximum(0.0, d_sq - axial * axial)
                trans_norm = np.sqrt(trans_sq)
                excess = np.maximum(0.0, 1.0 - a_lim_t / np.maximum(trans_norm, eps))
                limited = np.minimum(np.maximum(axial, a_lo), a_hi)
                axial_err = axial - limited
                trans_step = excess * trans_norm
                step_sq = trans_step * trans_step + axial_err * axial_err
                bad_local = step_sq > a_tol_sq
                if not bad_local.any():
                    break

                if active_e is None and int(bad_local.sum()) * 3 >= edge_count:
                    # Dense update: avoid boolean fancy indexing across 9 arrays.
                    mask_im = np.where(bad_local, inv_mob, 0.0)
                    ax_coeff = (axial_err - excess * axial) * mask_im
                    ex_im = excess * mask_im
                    sx = ex_im * dx + ax_coeff * ax0
                    sy = ex_im * dy + ax_coeff * ax1
                    sz = ex_im * dz + ax_coeff * ax2
                    degree = np.bincount(i, bad_local, minlength=n) + np.bincount(
                        j, bad_local, minlength=n
                    )
                    scale_v = mob86 / np.maximum(1.0, degree)
                    qx += scale_v * (
                        np.bincount(i, sx, minlength=n) - np.bincount(j, sx, minlength=n)
                    )
                    qy += scale_v * (
                        np.bincount(i, sy, minlength=n) - np.bincount(j, sy, minlength=n)
                    )
                    qz += scale_v * (
                        np.bincount(i, sz, minlength=n) - np.bincount(j, sz, minlength=n)
                    )
                    dirty_verts = np.flatnonzero(degree[:count] > 0.0)
                else:
                    ex_b = excess[bad_local]
                    im_b = a_inv_mob[bad_local]
                    ax_coeff = (axial_err[bad_local] - ex_b * axial[bad_local]) * im_b
                    ex_im = ex_b * im_b
                    sx = ex_im * dx[bad_local] + ax_coeff * ax0
                    sy = ex_im * dy[bad_local] + ax_coeff * ax1
                    sz = ex_im * dz[bad_local] + ax_coeff * ax2
                    left = ai[bad_local]
                    right = aj[bad_local]
                    degree = np.bincount(left, minlength=n) + np.bincount(right, minlength=n)
                    scale_v = mob86 / np.maximum(1, degree)
                    qx += scale_v * (
                        np.bincount(left, sx, minlength=n)
                        - np.bincount(right, sx, minlength=n)
                    )
                    qy += scale_v * (
                        np.bincount(left, sy, minlength=n)
                        - np.bincount(right, sy, minlength=n)
                    )
                    qz += scale_v * (
                        np.bincount(left, sz, minlength=n)
                        - np.bincount(right, sz, minlength=n)
                    )
                    dirty_verts = np.flatnonzero(degree[:count] > 0)

                if dirty_verts.size >= dense_v_thresh:
                    active_e = None
                else:
                    active_e = _expand_csr(
                        self._v_edge_indptr,
                        self._v_edge_counts,
                        self._v_edge_indices,
                        dirty_verts,
                        seen_e,
                    )
                    if active_e.size >= dense_e_thresh:
                        active_e = None

        # Stage 3: Close any remaining chains of compression by propagating
        # toward zero displacement via directional CSR frontier SPFA. Each
        # sweep preserves both immobile endpoints.
        chain_iters = 0
        chain_edges_checked = 0
        if edge_count:
            lim_comp = np.minimum(0.75 * np.abs(span), 0.55 * length)
            lim_exp = 0.55 * length
            lim_ij = np.where(pos_span, lim_comp, lim_exp)
            lim_ji = np.where(pos_span, lim_exp, lim_comp)
            lim_dir = np.concatenate([lim_ij, lim_ji])
            lim_dir_eps = lim_dir + eps
            t0 = qx * ax0 + qy * ax1 + qz * ax2
            t = t0.copy()
            chain_iters = 1
            chain_edges_checked = edge_count
            bad = np.flatnonzero((t[a] - t[b]) > lim_dir_eps)
            if bad.size:
                seen_v = np.zeros(n, dtype=bool)
                for _ in range(n):
                    left = a[bad]
                    right = b[bad]
                    lim_b = lim_dir[bad]
                    tl = t[left]
                    tr = t[right]
                    pos_l = tl > 0.0
                    neg_r = tr < 0.0
                    cand_parts = []
                    if pos_l.any():
                        ll = left[pos_l]
                        np.minimum.at(t, ll, np.maximum(0.0, tr[pos_l] + lim_b[pos_l]))
                        seen_v[ll] = True
                        ll_u = np.flatnonzero(seen_v)
                        seen_v[ll_u] = False
                        raw_in = _gather_csr_raw(
                            self._in_arc_indptr,
                            self._in_arc_counts,
                            self._in_arc_indices,
                            ll_u,
                        )
                        if raw_in.size:
                            cand_parts.append(raw_in)
                    if neg_r.any():
                        rr = right[neg_r]
                        np.maximum.at(t, rr, np.minimum(0.0, tl[neg_r] - lim_b[neg_r]))
                        seen_v[rr] = True
                        rr_u = np.flatnonzero(seen_v)
                        seen_v[rr_u] = False
                        raw_out = _gather_csr_raw(
                            self._out_arc_indptr,
                            self._out_arc_counts,
                            self._out_arc_indices,
                            rr_u,
                        )
                        if raw_out.size:
                            cand_parts.append(raw_out)
                    if not cand_parts:
                        break
                    raw = cand_parts[0] if len(cand_parts) == 1 else np.concatenate(cand_parts)
                    chain_iters += 1
                    chain_edges_checked += (raw.size + 1) // 2
                    sub_bad = (t[a[raw]] - t[b[raw]]) > lim_dir_eps[raw]
                    if not sub_bad.any():
                        break
                    bad = raw[sub_bad]
                dt = t - t0
                qx += dt * ax0
                qy += dt * ax1
                qz += dt * ax2

        # Stage 4: A projected-area barrier protects thin triangles. Its
        # gradient is constrained to the transverse plane so axial order
        # cannot regress.
        f0, f1, f2 = self._f0, self._f1, self._f2
        face_count = len(self.faces)
        eps2 = eps * eps
        p0x = x0[f0]
        p0y = x1[f0]
        p0z = x2[f0]
        e1x = x0[f1] - p0x
        e1y = x1[f1] - p0y
        e1z = x2[f1] - p0z
        e2x = x0[f2] - p0x
        e2y = x1[f2] - p0y
        e2z = x2[f2] - p0z
        nx = e1y * e2z - e1z * e2y
        ny = e1z * e2x - e1x * e2z
        nz = e1x * e2y - e1y * e2x
        area = np.sqrt(nx * nx + ny * ny + nz * nz)
        inv_area = 1.0 / np.maximum(area, eps2)
        nx *= inv_area
        ny *= inv_area
        nz *= inv_area
        area_ok = area > eps2
        area_thresh = 0.35 * area

        yx = x0 + qx
        yy = x1 + qy
        yz = x2 + qz
        seen_f = np.zeros(face_count, dtype=bool)
        dense_f_thresh = int(face_count * 0.85)
        active_f = None
        area_iters = 0
        area_faces_checked = 0
        for _ in range(20):
            area_iters += 1
            if active_f is None:
                area_faces_checked += face_count
                af0, af1, af2 = f0, f1, f2
                anx, any_, anz = nx, ny, nz
                a_thresh = area_thresh
                a_ok = area_ok
            else:
                m = active_f.size
                if m == 0:
                    break
                area_faces_checked += m
                af0 = f0[active_f]
                af1 = f1[active_f]
                af2 = f2[active_f]
                anx = nx[active_f]
                any_ = ny[active_f]
                anz = nz[active_f]
                a_thresh = area_thresh[active_f]
                a_ok = area_ok[active_f]

            yp0x = yx[af0]
            yp0y = yy[af0]
            yp0z = yz[af0]
            ye1x = yx[af1] - yp0x
            ye1y = yy[af1] - yp0y
            ye1z = yz[af1] - yp0z
            ye2x = yx[af2] - yp0x
            ye2y = yy[af2] - yp0y
            ye2z = yz[af2] - yp0z
            signed = (
                (ye1y * ye2z - ye1z * ye2y) * anx
                + (ye1z * ye2x - ye1x * ye2z) * any_
                + (ye1x * ye2y - ye1y * ye2x) * anz
            )
            bad_local = (signed < a_thresh) & a_ok
            if not bad_local.any():
                break

            if active_f is None:
                bad_faces = np.flatnonzero(bad_local)
            else:
                bad_faces = active_f[bad_local]

            bf0 = af0[bad_local]
            bf1 = af1[bad_local]
            bf2 = af2[bad_local]
            be1x = ye1x[bad_local]
            be1y = ye1y[bad_local]
            be1z = ye1z[bad_local]
            be2x = ye2x[bad_local]
            be2y = ye2y[bad_local]
            be2z = ye2z[bad_local]
            bnx = anx[bad_local]
            bny = any_[bad_local]
            bnz = anz[bad_local]

            # grad1 = e2 x n, grad2 = -e1 x n, grad0 = -(grad1 + grad2)
            g1x = be2y * bnz - be2z * bny
            g1y = be2z * bnx - be2x * bnz
            g1z = be2x * bny - be2y * bnx
            g2x = be1z * bny - be1y * bnz
            g2y = be1x * bnz - be1z * bnx
            g2z = be1y * bnx - be1x * bny

            # Project out axis linearly (so g0 = -(g1 + g2) still holds).
            g1_ax = g1x * ax0 + g1y * ax1 + g1z * ax2
            g1x -= g1_ax * ax0
            g1y -= g1_ax * ax1
            g1z -= g1_ax * ax2
            g2_ax = g2x * ax0 + g2y * ax1 + g2z * ax2
            g2x -= g2_ax * ax0
            g2y -= g2_ax * ax1
            g2z -= g2_ax * ax2
            g0x = -(g1x + g2x)
            g0y = -(g1y + g2y)
            g0z = -(g1z + g2z)

            m0 = mobility[bf0]
            m1 = mobility[bf1]
            m2 = mobility[bf2]
            denom = (
                m0 * (g0x * g0x + g0y * g0y + g0z * g0z)
                + m1 * (g1x * g1x + g1y * g1y + g1z * g1z)
                + m2 * (g2x * g2x + g2y * g2y + g2z * g2z)
            )
            step = (0.36 * area[bad_faces] - signed[bad_local]) / np.maximum(denom, eps2)
            s0 = m0 * step
            s1 = m1 * step
            s2 = m2 * step

            degree = (
                np.bincount(bf0, minlength=n)
                + np.bincount(bf1, minlength=n)
                + np.bincount(bf2, minlength=n)
            )
            inv_deg = 0.8 / np.maximum(1, degree)
            dq_x = (
                np.bincount(bf0, g0x * s0, minlength=n)
                + np.bincount(bf1, g1x * s1, minlength=n)
                + np.bincount(bf2, g2x * s2, minlength=n)
            ) * inv_deg
            dq_y = (
                np.bincount(bf0, g0y * s0, minlength=n)
                + np.bincount(bf1, g1y * s1, minlength=n)
                + np.bincount(bf2, g2y * s2, minlength=n)
            ) * inv_deg
            dq_z = (
                np.bincount(bf0, g0z * s0, minlength=n)
                + np.bincount(bf1, g1z * s1, minlength=n)
                + np.bincount(bf2, g2z * s2, minlength=n)
            ) * inv_deg
            qx += dq_x
            qy += dq_y
            qz += dq_z
            yx += dq_x
            yy += dq_y
            yz += dq_z
            if not (np.any(dq_x) or np.any(dq_y) or np.any(dq_z)):
                break
            dirty_verts = np.flatnonzero(degree[:count] > 0)

            if dirty_verts.size >= dense_v_thresh:
                active_f = None
            else:
                active_f = _expand_csr(
                    self._v_face_indptr,
                    self._v_face_counts,
                    self._v_face_indices,
                    dirty_verts,
                    seen_f,
                )
                if active_f.size >= dense_f_thresh:
                    active_f = None

        self._last_stats = {
            "strain_iters": strain_iters,
            "strain_edges_checked": strain_edges_checked,
            "chain_iters": chain_iters,
            "chain_edges_checked": chain_edges_checked,
            "area_iters": area_iters,
            "area_faces_checked": area_faces_checked,
        }
        out = np.empty((count, 3), dtype=np.float64)
        out[:, 0] = qx[:count]
        out[:, 1] = qy[:count]
        out[:, 2] = qz[:count]
        return out
