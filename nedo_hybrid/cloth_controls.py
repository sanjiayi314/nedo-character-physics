# SPDX-License-Identifier: Apache-2.0
"""Optional material actuation, timed split seams and Y-up ground contact.

All seam indices refer to *original* Blender vertices. Sanitation maps those to
simulation vertices and bind() applies the current Morton permutation. Events
are a function of job time, not mutable counters or edits to the topology.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math

import numpy as np

from .sanitizer import sanitize_cloth_mesh

_BLENDER_AXES = {"X": 0, "Z": 1, "Y": 2}


def parse_pin_stiffness(raw):
    stiffness = 0.0 if raw is None else float(raw)
    if stiffness < 0.0 or not math.isfinite(stiffness):
        raise ValueError("cloth.pin_stiffness must be finite and nonnegative")
    return stiffness


def parse_pin_axes(raw):
    axes = "XYZ" if raw is None else raw
    if not isinstance(axes, str) or not axes or len(set(axes)) != len(axes) or set(axes) - _BLENDER_AXES.keys():
        raise ValueError("cloth.pin_axes must be a non-empty subset of XYZ in Blender coordinates")
    return tuple(axis in axes for axis in _BLENDER_AXES)


def parse_compliant_pin(item):
    return parse_pin_stiffness(item.get("pin_stiffness")), parse_pin_axes(item.get("pin_axes"))


def _event_frame(raw, label, *, negative_is_none=True):
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
        raise ValueError(f"{label} must be an integer frame or null")
    return None if raw < 0 and negative_is_none else int(raw)


def _cross_pairs(group, cloths):
    endpoints = []
    for key in ("cloth_a", "cloth_b"):
        index = group.get(key)
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < len(cloths):
            raise ValueError(f"cross_stitches.{key} is an invalid cloth index")
        endpoints.append(index)
    if endpoints[0] == endpoints[1]:
        raise ValueError("cross_stitches requires two different cloths")
    pairs = np.asarray(group.get("pairs"))
    if pairs.shape == (0,):
        return np.empty((0, 2), dtype=np.int64)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "ui":
        raise ValueError("cross_stitches.pairs must be a list of integer vertex pairs")
    mapped = []
    for ids, index in zip(pairs.T, endpoints):
        cloth = cloths[index]
        original_to_sim = cloth.sanitize.sim_to_orig
        if np.any((ids < 0) | (ids >= len(original_to_sim))):
            raise ValueError("cross_stitches vertex index is out of range")
        sim = original_to_sim[ids]
        if np.any(sim < 0):
            raise ValueError("cross_stitches vertex was orphaned by sanitation")
        mapped.append(sim.astype(np.int64) + cloth.vert_slice.start)
    return np.unique(np.column_stack(mapped), axis=0)


def _seam_opening(raw):
    """None/-1 means closed; zero and positive integer frames are real events."""
    if raw is None:
        return -1
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)) or raw < -1:
        raise ValueError("seam_open_frame must be -1, None, or a nonnegative integer")
    return int(raw)


def _pairs(item, count):
    raw = item.get("seam_pairs")
    opening = _seam_opening(item.get("seam_open_frame"))
    if raw is None or len(raw) == 0:
        if opening >= 0:
            raise ValueError("seam_open_frame requires pre-split seam_pairs")
        return np.empty((0, 2), dtype=np.int64)
    pairs = np.asarray(raw)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "ui":
        raise ValueError("seam_pairs must be a list of integer vertex pairs")
    if pairs.min() < 0 or pairs.max() >= count or len(np.unique(pairs)) != pairs.size:
        raise ValueError("Seam vertices must be distinct, paired once, and in range")
    return pairs.astype(np.int64, copy=False)


def sanitize_garment(rest, faces, item):
    """Never weld the two lips of a seam back into a continuous loop."""
    pairs = _pairs(item, len(rest))
    if not len(pairs):
        return sanitize_cloth_mesh(rest, faces, on_non_manifold="split")
    protected = np.zeros(len(rest), dtype=bool)
    protected[pairs] = True
    mesh = sanitize_cloth_mesh(rest, faces, protected_vertices=protected, on_non_manifold="raise")
    mapped = mesh.sim_to_orig[pairs]
    edges = np.concatenate([mesh.faces[:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 0))])
    unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    boundary = np.unique(unique[counts == 1])
    if not np.isin(mapped, boundary).all():
        raise ValueError("Each seam endpoint must be on a split boundary of the cloth mesh")
    left, right = (np.isin(unique, side) for side in mapped.T)
    if np.any(left.any(axis=1) & right.any(axis=1)):
        raise ValueError("Faces still join both seam sides. Split the garment along the seam first.")
    return mesh


@dataclass(frozen=True)
class _Ramp:
    ratio: float
    start: int
    end: int

    def at(self, time):
        phase = min(1.0, max(0.0, (time - self.start) / (self.end - self.start)))
        return 1.0 + (self.ratio - 1.0) * phase


def _direction_matrix(dm_inv, corner_u):
    """Return Dm^-1 (d d^T), with d the unit material gradient in the rest tangent basis."""
    import torch

    gradient = torch.bmm((corner_u[:, 1:] - corner_u[:, :1])[:, None], dm_inv)
    norm = gradient.norm(dim=-1, keepdim=True)
    if not torch.isfinite(norm).all() or (norm < 1e-8).any():
        raise ValueError("Every actuated triangle needs a nonconstant, finite material coordinate")
    unit = gradient / norm
    return dm_inv @ (unit.transpose(1, 2) @ unit)


def _welded_vertices(pairs):
    """Return weld representatives and members, including shared seam junctions."""
    if pairs.numel() == pairs.unique().numel():
        return pairs.T
    parents = {}

    def root(vertex):
        while vertex in parents:
            vertex = parents[vertex]
        return vertex

    for a, b in pairs.tolist():
        a, b = root(a), root(b)
        if a != b:
            parents[b] = a
    return pairs.new_tensor([root(b) for b in parents]), pairs.new_tensor(list(parents))


def _stitch_filters(model, pairs, rings, short_tet_keys=None):
    """Compute exclusion keys as if active endpoint pairs were welded.

    Mesh connectivity, numbering, positions and masses stay unchanged. Only
    the incidence calculation uses the shared representative. Copy its VT
    keys to the other endpoint so queries from either side agree.
    Optional short-tet keys are merged back in; they default to the model's own.
    """
    import torch
    from .hybrid_model import _merge_short_tet_keys, contact_filter_keys

    n, nf = len(model.rest), len(model.faces)
    representatives = torch.arange(n, device=pairs.device)
    roots, members = _welded_vertices(pairs)
    representatives[members] = roots
    vt, ee = contact_filter_keys(
        representatives[model.faces], representatives[model.edges], n, rings
    )
    if len(vt) > 1 and bool((vt[1:] < vt[:-1]).any()):
        vt = vt.sort().values
    first = torch.searchsorted(vt, roots * nf)
    counts = torch.searchsorted(vt, (roots + 1) * nf) - first
    offsets = counts.cumsum(0) - counts
    rows = (first - offsets).repeat_interleave(counts)
    hit = rows + torch.arange(len(rows), device=pairs.device)
    duplicate = members.repeat_interleave(counts) * nf + vt[hit] % nf
    vt = torch.cat((vt, duplicate)).sort().values
    extra = short_tet_keys if short_tet_keys is not None else getattr(model, "_short_tet_keys", None)
    return _merge_short_tet_keys(vt, ee, extra)


def ground_project(proposed, free, level):
    """Clip the proposed end of each free cloth trajectory *before* DAT.

    The admissible half-space is convex. DAT may shorten this motion without
    introducing a ground crossing. No post-step teleport can bypass self-contact.
    """
    import torch

    projected = proposed.clone()
    height = projected[:len(free), 1]
    height.copy_(torch.where(free, height.clamp_min(level), height))
    return projected


def ground_friction(positions, inertial, current, mass, free, level, mu, dt, gravity, epsilon):
    """Smoothed Coulomb dissipation and its gradient for a lagged normal load.

    The free-flight displacement stopped by the plane measures the normal
    impulse. Dividing by dt gives the lagged load. Smoothing uses a slip
    *velocity* threshold converted to distance in the current substep.
    """
    import torch

    n = len(free)
    stop = (level - inertial[:n, 1] + gravity * dt * dt).clamp_min(0)
    load = free * mass[:n] * (mu / (dt * dt)) * stop
    delta = positions[:n] - current[:n]
    slip = delta * delta.new_tensor([1., 0., 1.])
    distance = slip.norm(dim=-1)
    eps = max(epsilon * dt, 1e-12)
    density = torch.where(distance < eps, 0.5 * distance.square() / eps, distance - 0.5 * eps)
    gradient = slip * (load / distance.clamp_min(eps))[:, None]
    return (load * density).sum(), gradient


class _GroundDAT:
    def __init__(self, dat, free, level):
        self.dat, self.free, self.level = dat, free, level

    def __getattr__(self, name):
        if name == "dat" or (name.startswith("project") and name != "project"):
            raise AttributeError(f"_GroundDAT does not wrap {name!r}")
        return getattr(self.dat, name)

    def project(self, snapshot, proposed, current, **kwargs):
        return self.dat.project(snapshot, ground_project(proposed, self.free, self.level), current, **kwargs)


def _ground_tol(level: float) -> float:
    return max(1e-6, 8.0 * float(np.finfo(np.float32).eps) * abs(float(level)))


def _apply_ground_kkt(gradient, candidate, free, level):
    """Exact KKT complementarity for y >= level on the assembled total gradient.

    Only free vertices touching the floor (y <= level + tol) may have downward
    forces (dE/dy > 0) canceled by the upward floor reaction. Mid-air vertices
    retain full internal elastic forces (preserving Newton's 3rd law).
    """
    import torch

    y = candidate[:len(free), 1]
    normal = gradient[:len(free), 1]
    contact_tol = max(1e-5, _ground_tol(level))
    on_floor = free & (y <= level + contact_tol)
    normal.copy_(torch.where(on_floor, normal.clamp_max(0.0), normal))
    return gradient


def _reject_unwrapped_energy_attr(wrapper_name: str, name: str) -> None:
    if name == "base" or (
        name.startswith(("evaluate", "gradient", "value", "hessian"))
        and name not in ("evaluate", "gradient")
    ):
        raise AttributeError(f"{wrapper_name} does not wrap {name!r}")


class _GroundStitchGradient:
    """Callable KKT tag retaining the original StitchEnergy object and method."""
    def __init__(self, gradient, free, level):
        self.gradient, self.free, self.level = gradient, free, level

    def __call__(self, candidate, *args, **kwargs):
        value = self.gradient(candidate, *args, **kwargs)
        return _apply_ground_kkt(value, candidate, self.free, self.level)


class _GroundEnergy:
    def __init__(self, base, model, free, level, mu, *, apply_kkt: bool = True):
        self.base = base
        self.apply_kkt = bool(apply_kkt)
        physics = model.config
        self.args = (model.vertex_mass, free, level, mu, physics.dt, physics.gravity, physics.friction_eps)

    def __getattr__(self, name):
        _reject_unwrapped_energy_attr("_GroundEnergy", name)
        return getattr(self.base, name)

    def evaluate(self, candidate, inertial, current, *args, **kwargs):
        value, terms = self.base.evaluate(candidate, inertial, current, *args, **kwargs)
        friction, _ = ground_friction(candidate, inertial, current, *self.args)
        terms["ground_friction"] = friction
        return value + friction, terms

    def gradient(self, candidate, inertial, current, *args, **kwargs):
        gradient = self.base.gradient(candidate, inertial, current, *args, **kwargs)
        _, friction = ground_friction(candidate, inertial, current, *self.args)
        gradient[:len(friction)] += friction
        if self.apply_kkt:
            _, free, level, _, _, _, _ = self.args
            _apply_ground_kkt(gradient, candidate, free, level)
        return gradient


class _GroundComplementarity:
    """Outermost KKT projection when closed seams wrap _GroundEnergy."""

    def __init__(self, base, free, level):
        self.base = base
        self.free = free
        self.level = float(level)

    def __getattr__(self, name):
        _reject_unwrapped_energy_attr("_GroundComplementarity", name)
        return getattr(self.base, name)

    def evaluate(self, candidate, inertial, current, *args, **kwargs):
        return self.base.evaluate(candidate, inertial, current, *args, **kwargs)

    def gradient(self, candidate, inertial, current, *args, **kwargs):
        gradient = self.base.gradient(candidate, inertial, current, *args, **kwargs)
        return _apply_ground_kkt(gradient, candidate, self.free, self.level)


class CompliantPinEnergy:
    """Axis-weighted springs with targets and stiffness buffers updated in place."""

    def __init__(self, base_energy, indices, targets, axis_stiffness):
        self.base = base_energy
        self.indices = indices
        self.targets = targets
        self.weights = axis_stiffness

    def __getattr__(self, name):
        _reject_unwrapped_energy_attr(type(self).__name__, name)
        return getattr(self.base, name)

    def evaluate(self, positions, *args, **kwargs):
        value, terms = self.base.evaluate(positions, *args, **kwargs)
        delta = positions[self.indices] - self.targets
        pin_energy = 0.5 * (self.weights * delta.square()).sum()
        terms["compliant_pins"] = pin_energy
        return value + pin_energy, terms

    def gradient(self, positions, *args, out=None, **kwargs):
        gradient = self.base.gradient(positions, *args, **kwargs)
        if out is not None:
            gradient = out.copy_(gradient)
        gradient[self.indices] += self.weights * (positions[self.indices] - self.targets)
        return gradient


def _triangle_gap_lower_bound(points, face_sets, previous=None):
    """Every linearly swept triangle lies inside the AABB of its six endpoints."""
    import torch

    def bounds(faces):
        triangles = points[faces]
        if previous is not None:
            triangles = torch.cat((previous[faces], triangles), dim=1)
        return triangles.amin(1), triangles.amax(1)

    (lo_a, hi_a), (lo_b, hi_b) = (bounds(f) for f in face_sets)
    if len(lo_a) == 0 or len(lo_b) == 0:
        return points.new_full((), float("inf"))
    # Bound temporary memory even for two high-resolution garments.
    low = points.new_full((), float("inf"))
    for start in range(0, len(lo_a), 262144 // len(lo_b) or 1):
        sl = slice(start, start + max(1, 262144 // len(lo_b)))
        sep = torch.maximum(lo_a[sl, None] - hi_b, lo_b - hi_a[sl, None])
        low = torch.minimum(low, sep.clamp_min_(0).square_().sum(2).amin())
    return low.sqrt()


class ClothControls:
    """Bind once per solver epoch, then call before_step for every animation substep."""

    def __init__(self, config, cloths):
        cfg = config.get("solver") or {}
        self.ground = bool(cfg.get("ground_enabled", False))
        self.z = float(cfg.get("ground_z", 0.0))
        self.mu = float(cfg.get("ground_friction", 0.6))
        self.stiffness = float(cfg.get("stitch_stiffness", 1000.0))
        self.measure = bool(cfg.get("measure_cloth_gap", False))
        if self.measure and len(cloths) != 2:
            raise ValueError("measure_cloth_gap requires exactly two garments")
        if self.ground and (not cloths or not math.isfinite(self.z) or not math.isfinite(self.mu) or self.mu < 0):
            raise ValueError("Ground requires cloth, a finite height and nonnegative finite friction")
        self._min_gap = None
        self._min_gap_bound = None
        self._previous = None
        self._samples = 0
        self._garments = [cloth.vert_slice for cloth in cloths]
        if self.measure:
            self._local_faces = [c.sanitize.faces for c in cloths]
        self._ramps = []
        self._groups = []
        self._closed = ()
        self._custom_stiffness = {}
        self._compliant = []
        self.post_release_friction = cfg.get("post_release_friction")
        self.post_release_frame = None
        self._friction_applied = False
        release_frames = []
        explicit_frame = _event_frame(cfg.get("post_release_frame"), "solver.post_release_frame",
                                      negative_is_none=True)
        digest = hashlib.sha256()
        for item, cloth in zip(config.get("cloths") or [], cloths, strict=True):
            mesh = cloth.sanitize
            n = len(mesh.sim_to_orig)
            ratio = float(item.get("shrink_ratio", 1.0))
            if not 0 < ratio <= 1:
                raise ValueError("Cloth shrink_ratio must be in (0, 1]")
            if ratio < 1:
                ramp = _Ramp(ratio, int(item.get("shrink_start_frame", 0)), int(item["shrink_end_frame"]))
                if ramp.end <= ramp.start:
                    raise ValueError("shrink_end_frame must be later than shrink_start_frame")
                u = np.asarray(cloth.material_u, dtype=np.float32)
                if u.shape != (n,) or not np.isfinite(u).all():
                    raise ValueError(f"cloth_{cloth.index}_u must be finite with shape ({n},)")
                self._ramps.append((cloth.vert_slice, u[mesh.orig_to_sim], ramp))
                digest.update(u.tobytes())
            pairs = _pairs(item, n)
            if len(pairs):
                opening = _seam_opening(item.get("seam_open_frame"))
                opening = None if opening < 0 else opening
                self._groups.append((mesh.sim_to_orig[pairs] + cloth.vert_slice.start, opening))
            stiffness, axes = parse_compliant_pin(item)
            if stiffness and np.any(cloth.sim_pin_mask):
                self._compliant.append((cloth, stiffness, axes))
            for key in ("seam_open_frame", "pin_release_frame"):
                when = item.get(key)
                if when is not None and not isinstance(when, bool) and int(when) >= 0:
                    release_frames.append(int(when))
            if len(pairs) or ratio < 1:
                digest.update(json.dumps(item, sort_keys=True, allow_nan=False).encode())
                digest.update(mesh.faces.tobytes())
                digest.update(mesh.vertices.tobytes())
        self._first_cross = len(self._groups)
        for group in config.get("cross_stitches") or []:
            pairs = _cross_pairs(group, cloths)
            opening = _event_frame(group.get("break_frame"), "cross_stitches.break_frame")
            stiffness = group.get("stiffness")
            if stiffness is not None:
                stiffness = float(stiffness)
                if not math.isfinite(stiffness) or stiffness <= 0.0:
                    raise ValueError("cross_stitches.stiffness must be finite and positive")
            if opening is not None:
                release_frames.append(opening)
            if len(pairs):
                if stiffness is not None:
                    self._custom_stiffness[len(self._groups)] = stiffness
                self._groups.append((pairs, opening))
                digest.update(pairs.tobytes())
                digest.update(json.dumps([opening, stiffness]).encode())
        if len(self._groups) > len(self._custom_stiffness) and (self.stiffness < 1 or not math.isfinite(self.stiffness)):
            raise ValueError("stitch_stiffness must be finite and >= 1")
        if self.post_release_friction is not None:
            self.post_release_friction = float(self.post_release_friction)
            if not math.isfinite(self.post_release_friction) or self.post_release_friction < 0.0:
                raise ValueError("solver.post_release_friction must be finite and nonnegative")
            self.post_release_frame = explicit_frame
            if explicit_frame is None and release_frames:
                self.post_release_frame = min(release_frames)
            digest.update(json.dumps([self.post_release_frame, self.post_release_friction]).encode())
        self.active = bool(self._ramps or self._groups or self.ground or self.measure or self._compliant
                           or self.post_release_frame is not None)
        self.metadata = {}
        if self.active:
            digest.update(json.dumps([self.ground, self.z, self.mu, self.stiffness, self.measure]).encode())
            self.metadata["cloth_controls_sha256"] = digest.hexdigest()

    def initial_contact_faces(self, positions, faces, inv_perm):
        """Classify exactly coincident, sewn endpoints as adjacent at preflight.

        This is a separate index view only for the intersection test. Neither
        actual faces nor any coordinate may change as part of this check.
        """
        if not self._groups:
            return faces
        import torch

        representatives = torch.arange(len(positions), device=positions.device)
        closed = [pairs for pairs, opening in self._groups if opening != 0]
        if closed:
            ids = inv_perm[torch.as_tensor(np.concatenate(closed), dtype=torch.long, device=inv_perm.device)]
            same = (positions[ids[:, 0]] == positions[ids[:, 1]]).all(dim=1)
            roots, members = _welded_vertices(ids[same])
            representatives[members] = roots
        return representatives[faces]

    def bind(self, solver, inv_perm, *, positions=None, check_initial_ground=False, frame=0):
        """Rebuild from the unactuated rest state after construction or pin release."""
        if not self.active:
            return
        import torch

        self._solver = solver
        model = solver.model
        self._indices = [inv_perm[sl] for sl in self._garments]
        if self.measure:
            self._faces = [
                ids[torch.as_tensor(faces, dtype=torch.long, device=ids.device)]
                for ids, faces in zip(self._indices, self._local_faces)
            ]
            self._previous = None
        nc = sum(len(ids) for ids in self._indices)
        self._materials = []
        for sl, u, ramp in self._ramps:
            coords = model.rest.new_zeros(len(model.rest))
            ids = inv_perm[sl]
            coords[ids] = torch.as_tensor(u, device=ids.device)
            mask = torch.zeros(len(model.rest), device=ids.device, dtype=torch.bool)
            mask[ids] = True
            rows = mask[model.faces[:, 0]].nonzero().flatten()
            dm_inv = model.dm_inverse[rows].clone()
            direction = _direction_matrix(dm_inv, coords[model.faces[rows]])
            self._materials.append((rows, dm_inv, direction, ramp))
        self._update_metrics(0.0)

        self._ground_state = None
        self._compliant_buffers = []
        if self._compliant:
            pin_ids, paths, weights = [], [], []
            cursor = 0
            for cloth, stiffness, axes in self._compliant:
                mask = cloth.sim_pin_mask
                ids = inv_perm[cloth.vert_slice][torch.as_tensor(mask, device=inv_perm.device)]
                path = model.rest.new_tensor(np.ascontiguousarray(cloth.sim_frames_init[:, mask]))
                weight = (stiffness * model.rest.new_tensor(axes)).expand(len(ids), -1)
                slots = slice(cursor, cursor + len(ids))
                self._compliant_buffers.append((slots, path, weight, cloth.pin_release_frame))
                pin_ids.append(ids)
                paths.append(path[0])
                weights.append(weight)
                cursor += len(ids)
            self._pin_energy = CompliantPinEnergy(solver.energy, torch.cat(pin_ids), torch.cat(paths),
                                                  torch.cat(weights))
            solver.energy = self._pin_energy
            solver.iteration_graph = None
            self._update_pins(frame, 1.0)

        from .soft_gravity import SoftGravityCompensationEnergy

        self._stitch_outermost = bool(self._compliant or self._first_cross < len(self._groups)
                                      or self.post_release_friction is not None
                                      or isinstance(solver.energy, SoftGravityCompensationEnergy))
        if self.ground:
            if solver.dat is None:
                raise ValueError("Ground contact requires DAT")
            # The optional plane uses the ordinary step path, including during
            # preroll. Never dispatch a captured kernel without the constraint.
            solver.config = replace(solver.config, cuda_graph=False)
            solver.iteration_graph = None
            level = self.z + model.config.cloth_contact_radius
            free = ~model.pinned[:nc]
            self._ground_state = (free, level, nc)
            if positions is not None or check_initial_ground:
                self.validate_ground_positions(model.rest if positions is None else positions)
            solver.dat = _GroundDAT(solver.dat, free, level)
            solver.energy = _GroundEnergy(solver.energy, model, free, level, self.mu, apply_kkt=True)
        self._base = solver.energy
        self._closed = ()
        self._ordered_groups = [
            (inv_perm[torch.as_tensor(pairs, dtype=torch.long, device=inv_perm.device)], opening)
            for pairs, opening in self._groups
        ]
        self._sync_seams(None, frame)
        self._friction_applied = False
        self._sync_friction(frame)

    def validate_ground_positions(self, positions, *, label: str = "starts") -> None:
        """Fail fast if any free cloth vertex lies below the ground contact level."""
        if not self.ground or self._ground_state is None:
            return
        free, level, nc = self._ground_state
        tol = _ground_tol(level)
        if free.any() and bool((positions[:nc][free, 1] < level - tol).any()):
            min_y = float(positions[:nc][free, 1].min().item())
            raise ValueError(
                f"A free cloth vertex {label} below the ground contact level {level:.6g} "
                f"(min_y={min_y:.6g}, ground_z + cloth_contact_radius). Raise the garment or lower ground_z."
            )

    def _sync_seams(self, state, frame):
        import torch

        closed = tuple(i for i, (_, when) in enumerate(self._ordered_groups) if when is None or frame < when)
        if closed == self._closed:
            return
        solver = self._solver
        model = solver.model
        # SurfaceDetector remaps and caches its own filters. Reconstruct the
        # detector, rather than just replacing keys on the original model.
        if isinstance(self._base, _GroundEnergy):
            self._base.apply_kkt = not bool(closed)
        solver.energy = self._base
        solver.iteration_graph = None
        if state is not None:
            state.collision_snapshot = None
        if closed:
            pairs = torch.cat([self._ordered_groups[i][0] for i in closed])
            extra = getattr(solver, "short_tet_keys", None)
            if extra is None:
                extra = getattr(getattr(solver, "domain_info", None), "short_tet_keys", None)
            if extra is None:
                extra = getattr(model, "_short_tet_keys", None)
            vt, ee = _stitch_filters(model, pairs, solver.config.filter_rings, short_tet_keys=extra)
            model = replace(model, vertex_triangle_filter=vt, edge_edge_filter=ee)
            # NeDO's stitch is point-to-edge. An endpoint ratio of zero and a
            # repeated second index implement a vertex pair exactly.
            indices = pairs[:, [0, 1, 1]].contiguous()
            # Upstream uses one scalar. The strongest active group sets it
            # until that group opens, when the remaining groups are re-evaluated.
            stiffness = max(self._stitch_stiffnesses(closed))
            solver.attach_stitch_energy(
                indices, model.rest.new_zeros(len(indices)), stiffness, indices.new_empty(0), 0.0
            )
            if getattr(self, "_ground_state", None) is not None:
                free, level, _ = self._ground_state
                if self._stitch_outermost:
                    # Ground runs eagerly. Project the assembled gradient on
                    # the stitch object so it remains visible to NeDO as StitchEnergy.
                    solver.energy.gradient = _GroundStitchGradient(solver.energy.gradient, free, level)
                else:
                    solver.energy = _GroundComplementarity(solver.energy, free, level)
        old_detector = solver.detector
        component_filter = (
            bool(getattr(solver, "broadphase_component_filter", False))
            or getattr(old_detector, "component_labels", None) is not None
        )
        detector = type(old_detector)(model, solver.config)
        if component_filter:
            detector.enable_component_filter()
        solver.detector = detector
        self._closed = closed

    def _stitch_stiffnesses(self, closed):
        custom = getattr(self, "_custom_stiffness", {})
        return {custom.get(i, self.stiffness) for i in closed}

    def preview_cross_stitches(self, positions, fixed, frame, dt):
        self._closed = tuple(i for i, (_, opening) in enumerate(self._groups) if opening is None or frame < opening)
        cross = [self._groups[i][0] for i in self._closed if i >= self._first_cross]
        if cross:
            a, b = np.concatenate(cross).T
            free_a, free_b = (~fixed[a]).astype(float), (~fixed[b]).astype(float)
            mobility = free_a + free_b
            k_dt2 = max(self._stitch_stiffnesses(self._closed)) * dt**2
            delta = (positions[b] - positions[a]) * (k_dt2 / (1.0 + k_dt2 * mobility))[:, None]
            np.add.at(positions, a, free_a[:, None] * delta)
            np.add.at(positions, b, -free_b[:, None] * delta)

    def _update_metrics(self, time):
        for rows, initial, direction, ramp in self._materials:
            # Dm' = (I + (s-1) d d^T) Dm. Update the inverse IN PLACE:
            # Warp keeps its original device pointer for the whole solve.
            # This does not change the actual masses or stretch stiffness.
            value = initial + direction * (1.0 / ramp.at(time) - 1.0)
            self._solver.model.dm_inverse.index_copy_(0, rows, value)

    def _update_pins(self, frame, alpha):
        for slots, path, weight, release in self._compliant_buffers:
            if release is not None and frame >= release:
                self._pin_energy.weights[slots].zero_()
            else:
                self._pin_energy.weights[slots].copy_(weight)
                previous = path[max(0, frame - 1)]
                self._pin_energy.targets[slots].copy_(previous.lerp(path[frame], alpha))

    def _sync_friction(self, frame):
        if not self._friction_applied and self.post_release_frame is not None and frame >= self.post_release_frame:
            from .hybrid_solver import HybridSolver

            HybridSolver.set_contact_friction(self._solver, self.post_release_friction)
            self._friction_applied = True

    def before_step(self, state, f, alpha):
        if self.active:
            if self.measure:
                self._previous = state.positions.detach().clone()
            self._sync_seams(state, f)
            self._sync_friction(f)
            self._update_pins(f, alpha)
            self._update_metrics(f - 1.0 + alpha)

    def after_step(self, state):
        if self.measure:
            import torch

            a, b = (state.positions[ids, 1] for ids in self._indices)
            gap = torch.maximum(a.amin() - b.amax(), b.amin() - a.amax())
            self._min_gap = gap if self._min_gap is None else torch.minimum(self._min_gap, gap)
            # Extremal vertices need not share an azimuth. If projections overlap,
            # use the actual triangles' boxes to retain a conservative 3D bound.
            bound = _triangle_gap_lower_bound(state.positions, self._faces, self._previous)
            self._min_gap_bound = (bound if self._min_gap_bound is None
                                   else torch.minimum(self._min_gap_bound, bound))
            self._samples += 1

    def checkpoint(self):
        if not self.measure:
            return {}
        return {"cloth_gap_samples": self._samples,
                "cloth_gap_bound_m": None if self._min_gap_bound is None else float(self._min_gap_bound.item()),
                "cloth_gap_min_m": None if self._min_gap is None else float(self._min_gap.item())}

    def restore(self, metadata, resume_frame, substeps):
        """Restore diagnostic reductions. Seam state and metrics derive from absolute time."""
        if not self.measure:
            return
        count = max(0, resume_frame - 1) * substeps
        value = metadata.get("cloth_gap_min_m")
        bound = metadata.get("cloth_gap_bound_m")
        if (metadata.get("cloth_gap_samples") != count or
                (count and (bound is None or not math.isfinite(bound) or bound < 0)) or
                (count and (value is None or not math.isfinite(value))) or
                (not count and value is not None)):
            raise ValueError("Incomplete or invalid intercloth gap checkpoint")
        self._samples = count
        self._min_gap = self._solver.model.rest.new_tensor(value) if count else None
        self._min_gap_bound = self._solver.model.rest.new_tensor(bound) if count else None

    def stitch_metrics(self):
        if not any(i >= self._first_cross for i in self._closed):
            return {}
        stiffnesses = self._stitch_stiffnesses(self._closed)
        return {"effective_stitch_stiffness": max(stiffnesses), "mixed_stitch_stiffness": len(stiffnesses) > 1}

    def metrics(self):
        result = self.stitch_metrics()
        if self.post_release_friction is not None:
            result.update(post_release_frame=self.post_release_frame,
                          post_release_friction_applied=self._friction_applied)
        if self.ground:
            result.update(ground_z=self.z, ground_friction=self.mu, ground_cuda_graph=False)
        if self.measure:
            result["intercloth_gap_samples"] = self._samples
            result["min_intercloth_gap_bound_m"] = (
                None if self._min_gap_bound is None else float(self._min_gap_bound.item()))
            result["min_intercloth_y_gap_m"] = None if self._min_gap is None else float(self._min_gap.item())
        return result
