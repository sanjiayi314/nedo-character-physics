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


class _Incidence:
    """Immutable vertex -> incident constraint IDs; no per-frame scipy dependency."""

    def __init__(self, vertex_ids, constraint_ids, n, count):
        self.count = count
        vertex_ids = np.asarray(vertex_ids, dtype=np.intp)
        deg = np.bincount(vertex_ids, minlength=n)
        self.starts = np.r_[0, np.cumsum(deg, dtype=np.intp)]
        self.ids = constraint_ids[np.argsort(vertex_ids, kind="stable")]

    def frontier(self, touched):
        """Canonical ascending IDs preserve the original Jacobi scatter order."""
        # Sorting duplicate IDs in a dense affected patch costs more than a mask.
        v = np.flatnonzero(np.bincount(touched, minlength=len(self.starts)-1))
        if len(v) > .75 * (len(self.starts)-1):
            return slice(None)
        start = self.starts[v]
        n = self.starts[v + 1] - start
        total = int(n.sum())
        offsets = np.cumsum(n) - n
        idx = np.arange(total) + np.repeat(start - offsets, n)
        raw = self.ids[idx]
        if total < self.count // 8:
            return np.unique(raw)
        candidates = np.flatnonzero(np.bincount(raw, minlength=self.count))
        return slice(None) if len(candidates) >= .90 * self.count else candidates


class SkinPatch:
    """Local indices are ordered by ascending active vertex, then fixed rim."""

    def __init__(self, triangles, weights, rest, outward, *, preserve_plateau: bool = False):
        self.preserve_plateau = bool(preserve_plateau)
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
        # The incidence tables must never go stale if a caller reuses its source arrays.
        self.faces = np.array(self.faces, dtype=np.intp, copy=True)
        self.faces.setflags(write=False)
        self.axis = self.axis / _norm(self.axis)
        self.rest = np.asarray(rest[:count], dtype=np.float64)
        self.rest = self.rest - self.rest.mean(axis=0)
        edges = self.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        self.i, self.j = edges[edges[:, 0] < count].T
        self.mobility = np.zeros(self.n)
        self.mobility[:count] = self.weights

        self._a, self._b = np.r_[self.i, self.j], np.r_[self.j, self.i]
        self._edges = _Incidence(self._a, np.tile(np.arange(len(self.i)), 2),
                                 self.n, len(self.i))
        self._faces = _Incidence(self.faces.ravel(), np.repeat(np.arange(len(self.faces)), 3),
                                 self.n, len(self.faces))
        ramp = np.zeros(self.n)
        np.maximum.at(ramp, self._a, np.abs(self.mobility[self._b] - self.mobility[self._a]))
        np.maximum.at(ramp, self._a, 0.5 * ramp[self._b])
        self._ramp = np.minimum(1., 2. * ramp)
        self._has_ramp = bool(ramp.any())
        self._last_stats = {}

    def _scatter(self, indices, vectors):
        return np.column_stack([
            np.bincount(indices, v, minlength=self.n) for v in vectors.T
        ])

    def transfer(self, pose, blended_delta, *, preserve_plateau: bool = False):
        """Return active displacements, in the same frame and units as pose.

        ``preserve_plateau`` (here or at construction) limits diffusion to the
        attachment ramp so a deep crease on the free plateau is not flattened.
        The strain, chain and projected-area guards are unchanged.
        """
        x = np.asarray(pose, dtype=np.float64)
        count = len(self.weights)
        if x.shape != (self.n, 3) or np.shape(blended_delta) != (count, 3):
            raise ValueError("Skin patch does not match animated topology")
        # Co-rotate the attachment direction with the animated region. A rigid
        # character rotation must not change the result in material space.
        u, _, vt = np.linalg.svd(self.rest.T @ (x[:count] - x[:count].mean(axis=0)))
        u[:, -1] *= np.sign(np.linalg.det(u @ vt))
        axis = self.axis @ u @ vt
        i, j = self.i, self.j
        length = _norm(x[j] - x[i])
        scale = max(float(np.median(length)), 1e-12) if len(length) else 1e-12
        eps = scale * 1e-9
        q = np.zeros_like(x)
        q[:count] = blended_delta
        # Diffuse displacement over short skin edges. Leave authored rest
        # detail, unowned samples and uniform translation exactly alone.
        a, b = self._a, self._b
        c = np.clip(scale / np.maximum(length, eps), 0.2, 5.0) ** 1.5
        c = np.concatenate([c, c])
        mobility = self.mobility
        factor = 0.60 * mobility / np.maximum(np.bincount(a, c, minlength=self.n), 1e-12)
        preserve = preserve_plateau or self.preserve_plateau
        if not preserve:
            for _ in range(5):
                q += factor[:, None] * self._scatter(a, c[:, None] * (q[b] - q[a]))

        # A steep attachment ramp feeds alternating corrections into the
        # strain projections. Extend diffusion across the transition and its
        # first neighbour only. Preserve the response on the free plateau.
        if self._has_ramp:
            relax = factor * self._ramp
            for _ in range(5 if preserve else 4):
                q += relax[:, None] * self._scatter(a, c[:, None] * (q[b] - q[a]))

        # Local strain projections. Bound compression along the attachment
        # direction even on nearly transverse edges, where stretch alone
        # cannot detect a reversal. Split corrections by skin mobility.
        span = (x[j] - x[i]) @ axis
        # Transverse material edges stay transverse after the SVD. Otherwise
        # a round-off sign can activate opposite one-sided constraints.
        span[np.abs(span) <= 1.e-12 * scale] = 0.
        sign = np.sign(span)
        # Separate axial and transverse strain. A one-sided axial constraint
        # alone can stretch short edges next to an almost transverse chain.
        axial_floor = -np.minimum(0.70 * np.abs(span), 0.50 * length)
        tolerance = np.maximum(0.002 * length, eps)
        active = slice(None)
        strain_iters = strain_edges_checked = 0
        for _ in range(80):
            ai, aj = i[active], j[active]
            strain_iters += 1
            strain_edges_checked += len(ai)
            d = q[aj] - q[ai]
            axial = d @ axis
            transverse = d - axial[:, None] * axis
            excess = np.maximum(0.0, 1.0 - 0.68 * length[active] / np.maximum(_norm(transverse), eps))
            sign_a = sign[active]
            limited = np.clip(sign_a * axial, axial_floor[active], 0.50 * length[active])
            step = excess[:, None] * transverse + (axial - sign_a * limited)[:, None] * axis
            bad = _norm(step) > tolerance[active]
            if not bad.any():
                break
            left, right = ai[bad], aj[bad]
            shift = step[bad] / (mobility[left] + mobility[right])[:, None]
            ids = np.concatenate([left, right])
            degree = np.maximum(1, np.bincount(ids, minlength=self.n))
            q += (0.86 * mobility / degree)[:, None] * self._scatter(
                ids, np.concatenate([shift, -shift])
            )

            # Only incident constraints can change; full sweep first, then CSR.
            active = self._edges.frontier(ids[ids < count])

        # Close any remaining chains of compression by propagating toward
        # zero displacement. Each sweep preserves both immobile endpoints.
        lo, hi = np.where(span > 0, i, j), np.where(span > 0, j, i)
        # The reverse inequality also bounds expansion when closing a chain.
        lo, hi = np.r_[lo, hi], np.r_[hi, lo]
        limit = np.r_[np.minimum(0.75 * np.abs(span), 0.55 * length), 0.55 * length]
        t = q @ axis
        active = slice(None)
        chain_iters = chain_arcs_checked = 0
        grew = np.zeros(self.n, dtype=bool)
        shrank = np.zeros(self.n, dtype=bool)
        for _ in range(self.n):
            lo_a, hi_a = lo[active], hi[active]
            chain_iters += 1
            chain_arcs_checked += len(lo_a)
            lim = limit[active]
            bad = t[lo_a] - t[hi_a] > lim + eps
            if not bad.any():
                break
            left, right = lo_a[bad], hi_a[bad]
            # Snapshot both endpoints before either projection.
            tl, tr = t[left], t[right]
            np.minimum.at(t, left, np.maximum(0.0, tr + lim[bad]))
            np.maximum.at(t, right, np.minimum(0.0, tl - lim[bad]))
            touched = np.r_[left[t[left] != tl], right[t[right] != tr]]
            # min/max onto an immobile bound may leave some violating arc
            # unchanged. It need not be revisited until an endpoint changes.
            if not len(touched):
                break
            edges = self._edges.frontier(touched)
            incident = edges if isinstance(edges, slice) else np.r_[edges, edges + len(i)]
            # A projection of t[l]-t[r] <= limit is satisfied by its own update.
            # Only an increased left endpoint or decreased right endpoint from
            # *another* simultaneous projection can leave/create a violation.
            grew[left[t[left] > tl]] = True
            grew[right[t[right] > tr]] = True
            shrank[left[t[left] < tl]] = True
            shrank[right[t[right] < tr]] = True
            threatened = grew[lo[incident]] | shrank[hi[incident]]
            active = (np.flatnonzero(threatened) if isinstance(incident, slice)
                      else incident[threatened])
            grew[touched] = False
            shrank[touched] = False
        q += (t - q @ axis)[:, None] * axis

        # A projected-area barrier protects thin triangles. Its gradient is
        # constrained to the transverse plane so axial order cannot regress.
        f = self.faces
        a, b, c = x[f].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        area = _norm(normal)
        normal /= np.maximum(area, eps**2)[:, None]
        active = slice(None)
        area_iters = area_faces_checked = 0
        for _ in range(20):
            faces = f[active]
            y = x[faces] + q[faces]
            area_iters += 1
            area_faces_checked += len(faces)
            a, b, c = y.transpose(1, 0, 2)
            local_n, local_area = normal[active], area[active]
            signed = np.einsum("ij,ij->i", np.cross(b - a, c - a), local_n)
            bad = (signed < 0.35 * local_area) & (local_area > eps**2)
            if not bad.any():
                break
            ids, tri = faces[bad], y[bad]
            grad = np.cross(tri[:, [1, 2, 0]] - tri[:, [2, 0, 1]], local_n[bad, None])
            grad -= (grad @ axis)[:, :, None] * axis
            weighted = grad * mobility[ids, None]
            denom = np.einsum("ijk,ijk->i", weighted, grad)
            step = (0.36 * local_area[bad] - signed[bad]) / np.maximum(denom, eps**2)
            delta = weighted * step[:, None, None]
            degree = np.maximum(1, np.bincount(ids.ravel(), minlength=self.n))
            q += 0.8 * self._scatter(ids.ravel(), delta.reshape(-1, 3)) / degree[:, None]
            active = self._faces.frontier(ids[ids < count])
        self._last_stats = dict(strain_iters=strain_iters, strain_edges_checked=strain_edges_checked,
                                chain_iters=chain_iters, chain_arcs_checked=chain_arcs_checked,
                                area_iters=area_iters, area_faces_checked=area_faces_checked)
        return q[:count]
