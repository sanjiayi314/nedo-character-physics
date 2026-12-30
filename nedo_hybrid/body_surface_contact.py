# SPDX-License-Identifier: Apache-2.0
"""Opt-in rigid contact at cloth triangle edge midpoints and centroids.

Vertex contact cannot see a coarse triangle chord that cuts the rigid body
between its vertices. Each non-degenerate cloth triangle gets four fixed
samples of weight 1/4. Planes come from the same closest-point query and
substep cadence as vertex contact, with the same cubic potential:

    E = w * k / (3 r) * max(r - (s - q) . n, 0)**3

Normal forces only, no friction and no post-DAT vertex edits. The FP64
operation order is mirrored by body_surface_contact_221.cl.
"""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

# Edge midpoints 01, 12, 20 and the centroid.
SAMPLE_BARYCENTRIC = ((0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0))
SAMPLE_WEIGHT = 0.25


def parse_body_contact_surface_samples(value) -> bool:
    if value is None:
        return False
    if type(value) is not bool:
        raise ValueError("body_contact_surface_samples must be boolean")
    return value


def _closest_planes_numpy(points, body_verts, body_faces):
    """Exact closest points signed by winding number, for use without a BVH query."""
    import torch
    from .sanitizer import _query_closest_mesh_numpy, _solid_angle_winding

    q = points.detach().cpu().numpy().astype(np.float64)
    v = body_verts.detach().cpu().numpy().astype(np.float64)
    f = np.asarray(body_faces.detach().cpu() if hasattr(body_faces, "detach") else body_faces, dtype=np.int64)
    closest, tri, _, distance = _query_closest_mesh_numpy(q, v, f)
    a, b, c = (v[f[:, i]] for i in range(3))
    inside = np.abs(_solid_angle_winding(q, a, b, c)) > 2.0 * math.pi
    normal = np.where(inside, -1.0, 1.0)[:, None] * (q - closest) / np.maximum(distance, 1e-30)[:, None]
    on_surface = distance <= 1e-7
    if on_surface.any():
        face_normal = np.cross(b - a, c - a)[tri[on_surface]]
        normal[on_surface] = face_normal / np.linalg.norm(face_normal, axis=1, keepdims=True)
    return (torch.as_tensor(closest, device=points.device, dtype=points.dtype),
            torch.as_tensor(normal, device=points.device, dtype=points.dtype))


class BodySurfaceContactEnergy:
    """Wrap the physical energy with cloth face-sample contact against the rigid body."""

    def __init__(self, base, model, *, query=None):
        import torch
        self.base = base
        self.model = model
        self.query = query
        self.radius = float(model.config.body_contact_radius)
        self.stiffness = float(model.config.body_contact_stiffness)
        if not (math.isfinite(self.radius) and self.radius > 0
                and math.isfinite(self.stiffness) and self.stiffness >= 0):
            raise ValueError("surface contact needs a positive radius and nonnegative stiffness")
        info = model.hybrid_info
        nc = int(info.num_cloth_verts)
        faces = model.faces[:int(info.num_cloth_faces)].long()
        if (faces.ndim != 2 or faces.shape[1] != 3
                or (len(faces) and (int(faces.min()) < 0 or int(faces.max()) >= nc))):
            raise ValueError("surface contact needs cloth triangles inside the cloth domain")
        tri = model.rest.detach().double()[faces]
        area = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).norm(dim=-1)
        distinct = ((faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2])
                    & (faces[:, 2] != faces[:, 0]))
        self.faces = faces[distinct & (area > 1e-12)].contiguous()
        if not len(self.faces):
            raise ValueError("body_contact_surface_samples requires non-degenerate cloth triangles")
        self.plane_points = self.plane_normals = None

    def __getattr__(self, name):
        from .cloth_controls import _reject_unwrapped_energy_attr
        _reject_unwrapped_energy_attr(type(self).__name__, name)
        return getattr(self.base, name)

    def sample_positions(self, x):
        """FP64 sample positions (faces, 4, 3), in face then sample order."""
        t = x.double()[self.faces]
        b = t.new_tensor(SAMPLE_BARYCENTRIC)
        return (b[None, :, 0, None] * t[:, None, 0] + b[None, :, 1, None] * t[:, None, 1]
                + b[None, :, 2, None] * t[:, None, 2])

    def _query_planes(self, positions, body_verts, body_faces):
        samples = self.sample_positions(positions.detach()).reshape(-1, 3).to(positions.dtype).contiguous()
        if self.query is not None:
            contact = self.query.query(samples, body_verts, body_verts)
            points, normals = contact.collision_points, contact.collision_normals
        else:
            points, normals = _closest_planes_numpy(samples, body_verts, body_faces)
        # One plane per body component, as for vertex contact.
        points = points.detach().to(positions.dtype).reshape(len(samples), -1, 3).contiguous()
        normals = normals.detach().to(positions.dtype).reshape(len(samples), -1, 3).contiguous()
        if points.shape != normals.shape or not (points.isfinite().all() and normals.isfinite().all()):
            raise FloatingPointError("nonfinite surface contact planes")
        return samples, points, normals

    def update_planes(self, positions, body_verts, body_faces):
        """Refresh the planes (S, K, 3) at a substep boundary.

        ``body_faces`` is only read when no BVH query is bound.
        """
        _, self.plane_points, self.plane_normals = self._query_planes(positions, body_verts, body_faces)

    def max_depth_mm(self, positions, body_verts, body_faces) -> float:
        """Deepest sample below the current body surface, independent of cached planes."""
        samples, points, normals = self._query_planes(positions, body_verts, body_faces)
        gap = ((samples[:, None] - points) * normals).sum(-1)
        return float((-gap).clamp_min(0).max()) * 1000.0

    def energy_gradient(self, x, *, gradient=True, body_stiffness=None):
        import torch
        if self.plane_points is None:
            raise RuntimeError("surface contact planes were not updated for this substep")
        k = self.stiffness if body_stiffness is None else float(body_stiffness)
        faces, planes = len(self.faces), self.plane_points.shape[1]
        shape = (faces, 4, planes, 3)
        n = self.plane_normals.double().reshape(shape)
        d = self.sample_positions(x)[:, :, None] - self.plane_points.double().reshape(shape)
        gap = (d[..., 0] * n[..., 0] + d[..., 1] * n[..., 1]) + d[..., 2] * n[..., 2]
        if not torch.isfinite(gap).all():
            raise FloatingPointError("nonfinite surface contact gap")
        depth = (self.radius - gap).clamp_min(0)
        energy = (SAMPLE_WEIGHT * k / (3.0 * self.radius) * depth ** 3).sum()
        if not torch.isfinite(energy):
            raise FloatingPointError("nonfinite surface contact energy")
        if not gradient:
            return energy, None
        load = (SAMPLE_WEIGHT * (k / self.radius)) * (depth * depth)
        b = load.new_tensor(SAMPLE_BARYCENTRIC).T  # (corner, sample)
        # (face, corner, sample, plane) order matches the OpenCL vertex reduction.
        corners = -((b[None, :, :, None] * load[:, None])[..., None] * n[:, None])
        index = self.faces[:, :, None, None].expand(-1, -1, 4, planes).reshape(-1)
        result = torch.zeros_like(x, dtype=torch.float64).index_add_(0, index, corners.reshape(-1, 3))
        result = result.to(x.dtype)
        if not torch.isfinite(result).all():
            raise FloatingPointError("nonfinite surface contact gradient")
        return energy, result

    def gradient(self, candidate, *args, **kwargs):
        base_gradient = self.base.gradient(candidate, *args, **kwargs)
        _, extra = self.energy_gradient(candidate, body_stiffness=kwargs.get("body_stiffness"))
        return base_gradient.add_(extra)

    def evaluate(self, candidate, *args, **kwargs):
        total, terms = self.base.evaluate(candidate, *args, **kwargs)
        extra, _ = self.energy_gradient(candidate, gradient=False,
                                        body_stiffness=kwargs.get("body_stiffness"))
        terms["body_surface_contact"] = extra.to(total.dtype)
        return total + terms["body_surface_contact"], terms

    def receipt(self):
        return {
            "method": "cloth edge-midpoint and centroid rigid contact",
            "triangles": len(self.faces),
            "samples_per_triangle": len(SAMPLE_BARYCENTRIC),
            "radius_m": self.radius,
            "stiffness": self.stiffness,
            "friction": "none",
            "contact_pipeline": "energy gradient before DAT",
        }


def attach_body_surface_contact(solver, enabled):
    """Return the same solver; disabled mode creates no wrapper or GPU resources."""
    if not parse_body_contact_surface_samples(enabled):
        return solver
    query = getattr(solver, "body_query", None)
    if query is None:
        raise ValueError("body_contact_surface_samples requires a rigid body collider")
    energy = BodySurfaceContactEnergy(solver.energy, solver.model, query=query)
    solver.energy = energy
    solver._body_surface_contact = energy
    solver.iteration_graph = None
    if getattr(getattr(solver, "config", None), "cuda_graph", False):
        # Planes are refreshed by Python at every substep boundary.
        solver.config = replace(solver.config, cuda_graph=False, reuse_contacts=False)
    return solver
