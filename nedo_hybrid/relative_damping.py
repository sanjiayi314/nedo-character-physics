# SPDX-License-Identifier: Apache-2.0
"""Per-cage rigid velocity fit for NeDO's ordinary and captured prediction paths.

Index arrays and weights are built once per Morton ordering. The per-step operations
have fixed shapes, no host reads and no persistent state outside the solver state.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch


def _weighted_twist(points, velocities, weights):
    """Least-squares rigid velocity v(p) = u + omega x (p - center).

    Solve J omega = sum(w r x v) with a 3x3 adjugate. Avoid a synchronizing
    factorization and dynamic-size boolean indexing inside graph capture.
    """
    weights = weights / weights.sum().clamp_min(1e-20)
    center = (points * weights).sum(0)
    translation = (velocities * weights).sum(0)
    r = points - center
    cov = r.T @ (weights * r)
    inertia = torch.diag(cov.diagonal().sum().expand(3)) - cov
    row0, row1, row2 = inertia.unbind()
    cofactor = torch.stack((torch.linalg.cross(row1, row2), torch.linalg.cross(row2, row0),
                            torch.linalg.cross(row0, row1)))
    determinant = (cofactor[0] * row0).sum()
    scale = cov.diagonal().sum()
    well = (scale > 1e-12) & (determinant > scale.pow(3) * 1e-3)
    # Regularized fallback for slender/near-collinear anchor strips when no
    # full-rank bone/previous angular velocity is available.
    reg_inertia = inertia + (1e-4 * scale) * torch.eye(3, dtype=inertia.dtype, device=inertia.device)
    r0, r1, r2 = reg_inertia.unbind()
    reg_cof = torch.stack((torch.linalg.cross(r1, r2), torch.linalg.cross(r2, r0),
                           torch.linalg.cross(r0, r1)))
    reg_det = (reg_cof[0] * r0).sum()
    solvable = (scale > 1e-12) & (reg_det > scale.pow(3) * 1e-9)
    moment = (weights * torch.linalg.cross(r, velocities - translation)).sum(0)
    raw_omega = (cofactor @ moment) / torch.where(well, determinant, torch.ones_like(determinant))
    reg_omega = (reg_cof @ moment) / torch.where(solvable, reg_det, torch.ones_like(reg_det))
    omega = torch.where(well, raw_omega, torch.where(solvable, reg_omega, 0.))
    return center, translation, omega, well


def rigid_velocity(points, velocities, queries, weights, *, previous=None, dt=None, bone_omega=None):
    """Robust instantaneous rigid fit. Only the relative residual is damped.

    An optional trusted angular velocity from a skeleton takes precedence on
    rank loss. Jobs without skeleton data fall back to a well-conditioned
    previous pose, then to regularized observable rotation, then translation.
    """
    center, u, omega, well = _weighted_twist(points, velocities, weights)
    # A proxy fold can drive a single point much faster than the surrounding
    # anchors. Reweight those residuals without suppressing a rigid rotation.
    residual = velocities - u - torch.linalg.cross(omega.expand_as(points), points - center)
    scale = residual.square().sum(1, keepdim=True)
    cutoff = (scale * weights).sum() / weights.sum().clamp_min(1e-20) + 1e-10
    # A rank-deficient fit cannot distinguish rotation from an outlier.
    # Preserve the original centroid and bulk velocity in that case.
    robust = torch.where(well, weights * cutoff / (cutoff + scale), weights)
    center, u, omega, well = _weighted_twist(points, velocities, robust)
    if bone_omega is not None:
        omega = torch.where(well, omega, bone_omega)
    elif previous is not None and dt is not None:
        _, _, last, prev_well = _weighted_twist(points - velocities * dt, previous, weights)
        omega = torch.where(well, omega, torch.where(prev_well, last, omega))
    return u + torch.linalg.cross(omega.expand_as(queries), queries - center)


@dataclass(frozen=True)
class RelativeDamping:
    groups: list
    dt: float
    fraction: float

    @classmethod
    def build(cls, softs, nc, perm, dt, rate):
        if not math.isfinite(rate) or rate < 0 or not math.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid relative damping rate or time step")
        inverse = torch.argsort(perm)
        groups = []
        for soft in softs:
            tr = soft.tet_result
            mapped = inverse[nc + soft.vert_slice.start:nc + soft.vert_slice.stop]
            mask = torch.as_tensor(tr.pin_mask, dtype=torch.bool, device=perm.device)
            free, anchors = mapped[~mask], mapped[mask]
            if free.numel() == 0:
                continue
            if anchors.numel() == 0:
                anchors = free
                w = np.ones(len(anchors))
            else:
                # Give every supporting triangle equal total influence regardless
                # of how many tet vertices landed on it.
                _, ids, counts = np.unique(tr.attachment_body_ids, axis=0,
                                            return_inverse=True, return_counts=True)
                w = 1.0 / counts[ids.reshape(-1)]
                if len(w) != len(anchors):
                    raise ValueError("Pin attachment count mismatch")
            weights = torch.as_tensor(w, dtype=torch.float32, device=perm.device).reshape(-1, 1)
            groups.append((free, anchors, weights))
        return cls(groups, float(dt), -math.expm1(-float(rate) * dt))

    def apply(self, state, inertial, target):
        """Replace the world-damped predictor for free soft vertices only.

        Preserve upstream adaptive/gravity initialization and the DAT projection
        that follows prediction. Neither state velocity nor pin targets are edited.
        """
        for free, anchors, weights in self.groups:
            x = state.positions.index_select(0, free)
            v = state.velocity.index_select(0, free)
            if self.fraction:
                prev = getattr(state, "previous_velocity", None)
                ref = rigid_velocity(
                    state.positions.index_select(0, anchors), state.velocity.index_select(0, anchors),
                    x, weights, previous=None if prev is None else prev.index_select(0, anchors), dt=self.dt,
                )
                v = v + self.fraction * (ref - v)
            updated = x + self.dt * v
            if target is not inertial:
                offset = target.index_select(0, free) - inertial.index_select(0, free)
                target.index_copy_(0, free, updated + offset)
            inertial.index_copy_(0, free, updated)
