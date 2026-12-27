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

    def _scatter(self, indices, vectors):
        return np.column_stack([
            np.bincount(indices, v, minlength=self.n) for v in vectors.T
        ])

    def transfer(self, pose, blended_delta):
        """Return active displacements, in the same frame and units as pose."""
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
        scale = max(float(np.median(length)), 1e-12)
        eps = scale * 1e-9
        q = np.zeros_like(x)
        q[:count] = blended_delta
        # Diffuse displacement over short skin edges. Leave authored rest
        # detail, unowned samples and uniform translation exactly alone.
        a, b = np.concatenate([i, j]), np.concatenate([j, i])
        c = np.clip(scale / np.maximum(length, eps), 0.2, 5.0) ** 1.5
        c = np.concatenate([c, c])
        mobility = self.mobility
        factor = 0.60 * mobility / np.maximum(np.bincount(a, c, minlength=self.n), 1e-12)
        for _ in range(5):
            q += factor[:, None] * self._scatter(a, c[:, None] * (q[b] - q[a]))

        # A steep attachment ramp feeds alternating corrections into the
        # strain projections. Extend diffusion across the transition and its
        # first neighbour only. Preserve the response on the free plateau.
        ramp = np.zeros(self.n)
        np.maximum.at(ramp, a, np.abs(mobility[b] - mobility[a]))
        if ramp.any():
            np.maximum.at(ramp, a, 0.5 * ramp[b])
            relax = factor * np.minimum(1., 2. * ramp)
            for _ in range(4):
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
        for _ in range(80):
            d = q[j] - q[i]
            axial = d @ axis
            transverse = d - axial[:, None] * axis
            excess = np.maximum(0.0, 1.0 - 0.68 * length / np.maximum(_norm(transverse), eps))
            limited = np.clip(sign * axial, axial_floor, 0.50 * length)
            step = excess[:, None] * transverse + (axial - sign * limited)[:, None] * axis
            bad = _norm(step) > tolerance
            if not bad.any():
                break
            left, right = i[bad], j[bad]
            shift = step[bad] / (mobility[left] + mobility[right])[:, None]
            ids = np.concatenate([left, right])
            degree = np.maximum(1, np.bincount(ids, minlength=self.n))
            q += (0.86 * mobility / degree)[:, None] * self._scatter(
                ids, np.concatenate([shift, -shift])
            )

        # Close any remaining chains of compression by propagating toward
        # zero displacement. Each sweep preserves both immobile endpoints.
        lo, hi = np.where(span > 0, i, j), np.where(span > 0, j, i)
        # The reverse inequality also bounds expansion when closing a chain.
        lo, hi = np.r_[lo, hi], np.r_[hi, lo]
        limit = np.r_[np.minimum(0.75 * np.abs(span), 0.55 * length), 0.55 * length]
        t = q @ axis
        for _ in range(self.n):
            bad = t[lo] - t[hi] > limit + eps
            if not bad.any():
                break
            left, right = lo[bad], hi[bad]
            tl, tr = t[left], t[right]
            np.minimum.at(t, left, np.maximum(0.0, tr + limit[bad]))
            np.maximum.at(t, right, np.minimum(0.0, tl - limit[bad]))
        q += (t - q @ axis)[:, None] * axis

        # A projected-area barrier protects thin triangles. Its gradient is
        # constrained to the transverse plane so axial order cannot regress.
        f = self.faces
        a, b, c = x[f].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        area = _norm(normal)
        normal /= np.maximum(area, eps**2)[:, None]
        for _ in range(20):
            y = (x + q)[f]
            a, b, c = y.transpose(1, 0, 2)
            signed = np.einsum("ij,ij->i", np.cross(b - a, c - a), normal)
            bad = (signed < 0.35 * area) & (area > eps**2)
            if not bad.any():
                break
            ids, tri = f[bad], y[bad]
            grad = np.cross(tri[:, [1, 2, 0]] - tri[:, [2, 0, 1]], normal[bad, None])
            grad -= (grad @ axis)[:, :, None] * axis
            weighted = grad * mobility[ids, None]
            denom = np.einsum("ijk,ijk->i", weighted, grad)
            step = (0.36 * area[bad] - signed[bad]) / np.maximum(denom, eps**2)
            delta = weighted * step[:, None, None]
            degree = np.maximum(1, np.bincount(ids.ravel(), minlength=self.n))
            q += 0.8 * self._scatter(ids.ravel(), delta.reshape(-1, 3)) / degree[:, None]
        return q[:count]
