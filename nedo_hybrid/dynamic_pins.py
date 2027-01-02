# SPDX-License-Identifier: Apache-2.0
"""Inspect actual tet attachment trajectories before starting a solve.

Audit preserves upstream pin evaluation. Correct precomputes a deterministic
per-substep trajectory from frame zero, including the hysteresis history, so
checkpoint continuation never restarts from a later pose.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .sanitizer import (
    _WINDING_BVH_MIN_TRIS,
    _WINDING_BVH_PAIR_THRESHOLD,
    WindingBVH,
    _closest_point_on_triangles_single,
    _is_closed_mesh,
    _solid_angle_winding,
)
from .tet_builder import evaluate_attachment_targets

try:
    from scipy.spatial import cKDTree
except ImportError:  # optional acceleration
    cKDTree = None


class ProxySurfaceIndex:
    """Reusable per-substep spatial index for proxy triangles (cKDTree + lazy WindingBVH).

    Encapsulates triangle AABBs, size-partitioned ``cKDTree`` buckets, and a lazily
    built (or topology-preserving bottom-up refitted) ``WindingBVH`` so repeated
    ``_surface`` calls within the same substep share a single index without rebuilding.
    """

    __slots__ = ("tri", "low", "high", "groups", "_winding_bvh", "_winding_dirty")

    def __init__(self, tri: np.ndarray, *, winding_bvh: WindingBVH | None = None) -> None:
        self.tri = tri
        self.low = tri.min(1)
        self.high = tri.max(1)
        self.groups: list[tuple[np.ndarray, object, float]] | None = None
        if cKDTree is not None and len(tri) >= 128:
            center = (self.low + self.high) * .5
            radius = np.linalg.norm(self.high - center, axis=1)
            # Partition by size so a single highly stretched face cannot cause a
            # full-mesh candidate set at every anchor.
            small = radius <= 2 * np.median(radius)
            groups: list[tuple[np.ndarray, object, float]] = []
            for group in (small, ~small):
                ids = np.flatnonzero(group)
                if not len(ids):
                    continue
                groups.append((ids, cKDTree(center[ids]), float(radius[ids].max())))
            self.groups = groups
        if winding_bvh is not None and winding_bvh.n_tris == len(tri):
            self._winding_bvh: WindingBVH | None = winding_bvh
            self._winding_dirty = True
        else:
            self._winding_bvh = None
            self._winding_dirty = False

    @property
    def winding_bvh(self) -> WindingBVH | None:
        """Return the cached ``WindingBVH`` (if constructed) for cross-substep refitting."""
        return self._winding_bvh

    def query_winding(self, points: np.ndarray) -> np.ndarray:
        """Compute solid-angle winding numbers using the cached/refitted ``WindingBVH``."""
        n_pts = len(points)
        n_tris = len(self.tri)
        if n_pts == 0 or n_tris == 0:
            return np.zeros(n_pts, dtype=np.float64)
        if n_tris <= _WINDING_BVH_MIN_TRIS or (
            self._winding_bvh is None and n_pts * n_tris < _WINDING_BVH_PAIR_THRESHOLD
        ):
            return _solid_angle_winding(points, *self.tri.transpose(1, 0, 2))
        if self._winding_bvh is None:
            self._winding_bvh = WindingBVH(self.tri[:, 0], self.tri[:, 1], self.tri[:, 2])
            self._winding_dirty = False
        elif self._winding_dirty:
            self._winding_bvh.refit(self.tri[:, 0], self.tri[:, 1], self.tri[:, 2])
            self._winding_dirty = False
        return self._winding_bvh.query(points)


def _candidates(points, tri, upper, *, index: ProxySurfaceIndex | None = None):
    """All faces capable of beating a known upper bound, including other folds."""
    if index is None:
        index = ProxySurfaceIndex(tri)
    low = index.low
    high = index.high
    if index.groups is None:
        for i in range(0, len(points), 64):
            p = points[i:i + 64, None]
            d = np.maximum(0., np.maximum(p - high, low - p))
            pin, face = np.nonzero((d * d).sum(2) <= upper[i:i + 64, None] ** 2)
            yield pin + i, face
        return

    for ids, tree, max_radius in index.groups:
        hits = tree.query_ball_point(points, upper + max_radius)
        counts = np.fromiter(map(len, hits), dtype=np.int64, count=len(hits))
        if counts.sum() == 0:
            continue
        pin = np.repeat(np.arange(len(points)), counts)
        face = ids[np.concatenate(hits, dtype=np.int64, casting="unsafe")]
        d = np.maximum(0., np.maximum(points[pin] - high[face], low[face] - points[pin]))
        keep = (d * d).sum(1) <= upper[pin] ** 2
        yield pin[keep], face[keep]


def _surface(points, tri, normals, upper, *, closed=False, clearance=0.,
             index: ProxySurfaceIndex | None = None):
    """Exact nearest feature, signed distance and pseudonormal for each pin.

    Equidistant incident triangles supply both sides of an edge or the
    angle-weighted normals around a vertex. Do not blend across disjoint
    surfaces merely because a point is at the center of a narrow gap.
    """
    pairs = list(_candidates(points, tri, upper + 1e-7, index=index))
    pin, face = (np.concatenate(a) for a in zip(*pairs))
    a, b, c = tri[face].transpose(1, 0, 2)
    closest, bary, d2 = _closest_point_on_triangles_single(points[pin], a, b, c)
    # A rigid track can outlive a collapsed proxy triangle. Its nearest point
    # is still defined on the longest surviving edge or on a single vertex.
    collapsed = np.flatnonzero(~normals[face].any(axis=1))
    if len(collapsed):
        corners = tri[face[collapsed]]
        edges = np.roll(corners, -1, axis=1) - corners
        lengths = np.sum(edges**2, axis=2)
        row, start = np.arange(len(collapsed)), lengths.argmax(axis=1)
        origin, edge = corners[row, start], edges[row, start]
        point = points[pin[collapsed]]
        phase = np.clip(np.sum((point - origin) * edge, axis=1) /
                        np.maximum(lengths[row, start], np.finfo(float).tiny), 0., 1.)
        closest[collapsed] = origin + phase[:, None] * edge
        bary[collapsed] = 0.
        bary[collapsed, start] = 1. - phase
        bary[collapsed, (start + 1) % 3] = phase
        d2[collapsed] = np.sum((point - closest[collapsed])**2, axis=1)
    best = np.full(len(points), np.inf)
    np.minimum.at(best, pin, d2)
    if not np.isfinite(best).all():
        raise ValueError("Invalid pin support or missing proxy surface")
    rows = np.full(len(points), len(pin), np.int64)
    idx = np.flatnonzero(d2 == best[pin])
    np.minimum.at(rows, pin[idx], idx)
    nearest = face[rows]
    delta = points - closest[rows]
    tied = (d2 <= best[pin] + 1e-18) & (np.abs(closest - closest[rows[pin]]).max(1) < 1e-9)
    p, f = pin[tied], face[tied]
    weights = np.ones(len(p))
    corner = bary[tied].max(1) >= 1. - 1e-7
    if corner.any():
        vi = bary[tied][corner].argmax(1)
        fi = f[corner]
        u = tri[fi, (vi + 1) % 3] - tri[fi, vi]
        v = tri[fi, (vi + 2) % 3] - tri[fi, vi]
        weights[corner] = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u * v).sum(1))
    pseudo = np.zeros_like(points)
    np.add.at(pseudo, p, weights[:, None] * normals[f])
    scale = np.linalg.norm(pseudo, axis=1)
    pseudo /= np.maximum(scale[:, None], 1e-20)
    dist = np.sqrt(best)
    signed = np.where((delta * pseudo).sum(1) < 0., -dist, dist)
    ambiguous = scale < 1e-8
    if closed:
        # A folded proxy can have outward normals pointing into empty space
        # on the wrong side of a crease. Verify apparent penetrations and
        # close contact against the whole surface before trusting a sign.
        verify = (signed < clearance) | ambiguous
        if verify.any():
            if index is not None:
                raw_winding = index.query_winding(points[verify])
            else:
                raw_winding = _solid_angle_winding(points[verify], *tri.transpose(1, 0, 2))
            winding = np.abs(raw_winding) / (4. * np.pi)
            inside = winding > .5
            ambiguous[verify] |= (inside != (signed[verify] < 0.)) | (np.abs(winding - inside) > .01)
            signed[verify] = np.where(inside, -dist[verify], dist[verify])
    # Exterior closest-point gradient is the shortest path to clearance.
    direction = np.where((signed > 1e-10)[:, None], delta / np.maximum(dist[:, None], 1e-20), pseudo)
    return signed, direction, nearest, ambiguous


@dataclass
class PinMotion:
    samples: object
    slices: list[slice | None]
    substeps: int
    rigid_tracks: dict[int, _RigidPinTrack] = field(default_factory=dict)

    def targets(self, soft_pos, frame, alpha):
        sl = self.slices[soft_pos]
        if sl is None:
            return None
        track = self.rigid_tracks.get(soft_pos)
        if track is not None and frame > 0 and abs(alpha * self.substeps - round(alpha * self.substeps)) > 1e-9:
            targets = track.interpolated_positions(frame, alpha).astype(np.float32)
            return targets if isinstance(self.samples, np.ndarray) else self.samples.new_tensor(targets)
        i = 0 if frame == 0 else (frame - 1) * self.substeps + round(alpha * self.substeps)
        return self.samples[i, sl]


def _quaternion(rotation):
    """Recover a unit quaternion from the best-conditioned column of q q^T."""
    a, b, c = rotation
    products = np.array([
        [1 + a[0] + b[1] + c[2], c[1] - b[2], a[2] - c[0], b[0] - a[1]],
        [c[1] - b[2], 1 + a[0] - b[1] - c[2], a[1] + b[0], a[2] + c[0]],
        [a[2] - c[0], a[1] + b[0], 1 - a[0] + b[1] - c[2], b[2] + c[1]],
        [b[0] - a[1], a[2] + c[0], b[2] + c[1], 1 - a[0] - b[1] + c[2]],
    ])
    column = products[:, products.diagonal().argmax()]
    return column / np.linalg.norm(column)


def _slerp(start, end, alpha):
    dot = float(start @ end)
    if dot < 0.0:
        end, dot = -end, -dot
    tangent = end - dot * start
    norm = np.linalg.norm(tangent)
    if norm <= np.finfo(float).eps:
        return start
    angle = alpha * np.arctan2(norm, dot)
    return np.cos(angle) * start + (np.sin(angle) / norm) * tangent


class _RigidPinTrack:
    def __init__(self, tet, first_frame):
        # Count each support triangle once, regardless of its pin count. Every
        # triangle contributes a third of its weight to each of its corners.
        triangles = np.unique(np.sort(tet.attachment_body_ids, axis=1), axis=0)
        self.ids, incidence = np.unique(triangles, return_counts=True)
        self.weights = incidence / incidence.sum()
        rest_support = first_frame[self.ids].astype(np.float64)
        self.rest_center = self.weights @ rest_support
        self.centered = rest_support - self.rest_center
        self.rest_pins = tet.vertices[tet.pin_mask].astype(np.float64)
        self.rotation = np.eye(3)
        self.centers = []
        self.rotations = []

    def fit(self, frame):
        current = frame[self.ids].astype(np.float64)
        center = self.weights @ current
        if self.rotations:
            covariance = self.centered.T @ (self.weights[:, None] * (current - center))
            u, singular, vt = np.linalg.svd(covariance)
            # Planar supports determine a proper rotation. Collinear or
            # collapsed supports leave a twist undetermined; keep the last fit.
            if singular[1] > 1e-10 * singular[0]:
                if np.linalg.det(vt.T @ u.T) < 0.0:
                    vt[-1] *= -1.0
                self.rotation = vt.T @ u.T
        self.centers.append(center)
        self.rotations.append(_quaternion(self.rotation))
        residual = self.centered @ self.rotation.T - (current - center)
        return float(1000.0 * np.sqrt(self.weights @ np.sum(residual**2, axis=1)))

    def _apply_pose(self, points, quat, center):
        centered = points - self.rest_center
        cross = np.cross(quat[1:], centered)
        return centered + 2.0 * (quat[0] * cross + np.cross(quat[1:], cross)) + center

    def transform(self, points, frame):
        return self._apply_pose(points, self.rotations[frame], self.centers[frame])

    def interpolated_positions(self, frame, alpha):
        if frame == 0 or alpha == 1.0:
            return self.transform(self.rest_pins, frame)
        if alpha == 0.0:
            return self.transform(self.rest_pins, frame - 1)
        quat = _slerp(self.rotations[frame - 1], self.rotations[frame], alpha)
        center = (1.0 - alpha) * self.centers[frame - 1] + alpha * self.centers[frame]
        return self._apply_pose(self.rest_pins, quat, center)


def parse_pin_attachment_mode(raw):
    mode = "auto" if raw is None else raw
    if mode not in ("auto", "triangle", "rigid_kabsch"):
        raise ValueError("softs[].pin_attachment_mode must be auto, triangle or rigid_kabsch")
    return mode


def rigid_attachment_mask(config, softs):
    """Resolve the global rigid mode and per-cage opt-ins in exported cage order."""
    solver_mode = str((config.get("solver") or {}).get("pin_mode", "off")).lower()
    if solver_mode not in ("off", "audit", "correct", "rigid_kabsch"):
        raise ValueError("solver.pin_mode must be off, audit, correct or rigid_kabsch")
    items = config.get("softs") or [{} for _ in softs]
    rigid = []
    for item in items:
        mode = parse_pin_attachment_mode(item.get("pin_attachment_mode"))
        rigid.append((solver_mode if mode == "auto" else mode) == "rigid_kabsch")
    return rigid


def prepare_pin_motion(config, softs, body_frames, body_faces, outbox_dir, device, *, check_cancel=None):
    """Audit clearance and precompute opt-in pin motion from frame zero."""
    cfg = config.get("solver") or {}
    mode = str(cfg.get("pin_mode", "off")).lower()
    rigid = rigid_attachment_mask(config, softs)
    if not softs or (mode == "off" and not any(rigid)):
        return None
    from .runner import _atomic_write_json

    report = {"version": 1, "mode": mode, "frames": []}
    report_path = Path(outbox_dir) / "dynamic_pins.json"
    try:
        result = _prepare(config, softs, rigid, body_frames, body_faces, device, report, check_cancel)
    except Exception as exc:
        report["error"] = str(exc)
        _atomic_write_json(report_path, report)
        raise
    _atomic_write_json(report_path, report)
    return result


def _prepare(config, softs, rigid, frames, faces, device, report, check_cancel):
    cfg = config.get("solver") or {}
    steps = max(1, int(cfg.get("substeps", 5)))
    if cfg.get("draft_mode", False):
        steps = min(steps, 3)
    radius = float(cfg.get("body_contact_radius", .002))
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("body_contact_radius must be finite and positive")
    correct = report["mode"] == "correct"
    start = int(config.get("frame_start", 1))
    report.update(substeps=steps, clearance_m=radius, frame_start=start)
    positions = [i for i, is_rigid in enumerate(rigid) if is_rigid or report["mode"] in ("audit", "correct")]
    audited_softs = [softs[i] for i in positions]
    data = [s.tet_result for s in audited_softs]
    counts = [len(tr.attachment_body_ids) for tr in data]
    if not sum(counts):
        return None
    ends = np.cumsum([0] + counts)
    slices = [slice(int(i), int(j)) for i, j in zip(ends, ends[1:])]
    tracks = {i: _RigidPinTrack(tr, frames[0]) for i, tr in enumerate(data) if counts[i] and rigid[positions[i]]}
    triangle = np.ones(sum(counts), dtype=bool)
    for i in tracks:
        triangle[slices[i]] = False
    ids, bary, offsets = (
        np.concatenate([getattr(tr, name) for tr in data])
        for name in ("attachment_body_ids", "attachment_barycentric", "attachment_offsets")
    )
    triangle_ids, triangle_bary, triangle_offsets = ids[triangle], bary[triangle], offsets[triangle]
    faces = np.asarray(faces, dtype=np.int64)
    closed = _is_closed_mesh(faces)
    lookup = {tuple(face): i for i, face in enumerate(faces)}
    support = np.array([lookup.get(tuple(face), -1) for face in ids])
    missing = np.flatnonzero(support < 0)
    if len(missing):
        lookup = {tuple(sorted(face)): i for i, face in enumerate(faces)}
        for i in missing:
            support[i] = lookup[tuple(sorted(ids[i]))]
    cage = np.repeat(np.arange(len(data)), counts)
    previous_normals = None
    winding_bvh: WindingBVH | None = None
    correction = np.zeros((len(ids), 3), dtype=np.float64)
    samples = np.empty((1 + (len(frames) - 1) * steps, len(ids), 3), np.float32) if correct or tracks else None
    # Never jump across a surface to rescue an invalid attachment. Rate limit
    # to a fraction of the contact radius per substep, with a narrow release band.
    limit = .5 * radius
    slew = .25 * radius
    eps = max(1e-7, radius * 1e-4)
    for f, end in enumerate(frames):
        if check_cancel is not None:
            check_cancel()
        rms = {i: track.fit(end) for i, track in tracks.items()}
        rows = {}
        report["frames"].append({"frame": start + f, "cages": rows})
        for sub in (range(1, steps + 1) if f else (0,)):
            def fail(message, mask, face, *, attempt=None):
                i = int(np.flatnonzero(mask)[0])
                pos = int(cage[i])
                report["failure"] = dict(frame=start + f, substep=sub, cage=int(audited_softs[pos].index),
                                         pin=i - slices[pos].start, support_face=int(support[i]),
                                         nearest_face=int(face[i]))
                if gap is not None:
                    report["failure"]["gap_m"] = float(gap[i])
                suffix = ""
                if attempt is not None:
                    target, magnitude, delta_norm = attempt
                    exceeded = []
                    if magnitude[i] > limit:
                        exceeded.append("hard_cap")
                    if delta_norm[i] > slew:
                        exceeded.append("slew")
                    # Keep the geometric deficit separate from the hysteresis
                    # margin. Slew measures the vector change, not a norm difference.
                    report["failure"].update(
                        exceeded_limits=exceeded, clearance_m=radius,
                        raw_deficit_m=max(0., radius - float(gap[i])),
                        target_clearance_m=float(target[i]),
                        previous_correction_m=float(np.linalg.norm(correction[i])),
                        proposed_correction_m=float(magnitude[i]),
                        correction_delta_m=float(delta_norm[i]),
                        hard_cap_m=limit, slew_limit_m=slew,
                    )
                    suffix = f" (exceeded: {', '.join(exceeded)})"
                raise ValueError(
                    f"{message}: frame {start + f}, substep {sub}, cage {audited_softs[pos].index}, "
                    f"pin {i - slices[pos].start}, support face {support[i]}, proxy face {face[i]}{suffix}"
                )

            gap = None
            pose = end if sub in (0, steps) else frames[f-1] + (end - frames[f-1]) * (sub / steps)
            tri = np.asarray(pose, dtype=np.float64)[faces]
            normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            area = np.linalg.norm(normals, axis=1)
            normals /= np.maximum(area[:, None], 1e-20)
            if previous_normals is None:
                rest = np.maximum(area, 1e-12)
                previous_normals = normals
            ratio = area / rest
            invalid = (area <= 1e-12) | ~np.isfinite(area)
            flipped = (normals * previous_normals).sum(1) <= 0
            bad = triangle & (invalid[support] | flipped[support])
            if bad.any():
                fail("Degenerate or discontinuous attachment", bad, support)
            raw = np.empty((len(ids), 3), dtype=np.float64)
            if triangle.any():
                raw[triangle] = evaluate_attachment_targets(pose, triangle_ids, triangle_bary, triangle_offsets)
            for i, track in tracks.items():
                raw[slices[i]] = track.interpolated_positions(f, sub / steps).astype(np.float32)
            # The barycentric point is on the supporting triangle. Its distance
            # is a guaranteed upper bound, even if the nearest face changed.
            base = (np.asarray(pose, dtype=np.float64)[ids] * bary.astype(np.float64)[:, :, None]).sum(1)
            upper = np.linalg.norm(raw - base, axis=1)
            proxy_index = ProxySurfaceIndex(tri, winding_bvh=winding_bvh)
            gap, direction, nearest, ambiguous = _surface(
                raw, tri, normals, upper,
                closed=closed, clearance=radius, index=proxy_index,
            )
            conflict = gap < radius - eps
            adjusted = raw
            if correct and triangle.any():
                bad = triangle & conflict & (ambiguous | invalid[nearest] | flipped[nearest] | (gap < 0.))
                if bad.any():
                    fail("Unsafe proxy normal or penetrated attachment", bad, nearest)
                active = (np.linalg.norm(correction, axis=1) > eps) & (gap < 1.05 * radius)
                # Project the fading previous correction onto the feasible
                # half-space. Keep the smallest displacement that clears it.
                step = .5 * correction
                threshold = np.where(active, 1.02 * radius, radius)
                delta = threshold - gap - (step * direction).sum(1)
                step += np.maximum(0., delta[:, None]) * direction
                step[~triangle] = 0.
                step[np.linalg.norm(step, axis=1) <= eps] = 0.
                change = np.linalg.norm(step - correction, axis=1)
                magnitude = np.linalg.norm(step, axis=1)
                bad = (magnitude > limit) | (change > slew)
                if bad.any():
                    fail("Attachment correction exceeds clearance or slew limit", bad, nearest,
                         attempt=(threshold, magnitude, change))
                adjusted = (raw + step).astype(np.float32)
                moved = np.flatnonzero(np.any(step, axis=1))
                if len(moved):
                    revised, _, hit, uncertain = _surface(
                        adjusted[moved].astype(np.float64), tri, normals,
                        np.linalg.norm(adjusted[moved] - base[moved], axis=1),
                        closed=closed, clearance=radius + eps, index=proxy_index,
                    )
                    unsafe = uncertain | invalid[hit] | flipped[hit] | (revised < radius - eps)
                    if unsafe.any():
                        bad = np.zeros(len(ids), bool)
                        bad[moved] = unsafe
                        nearest[moved] = hit
                        fail("No safe attachment clearance after correction", bad, nearest)
                correction = step
            if proxy_index.winding_bvh is not None:
                winding_bvh = proxy_index.winding_bvh
            if samples is not None:
                samples[(f-1) * steps + sub if f else 0] = adjusted

            for pos, (s, sl) in enumerate(zip(audited_softs, slices)):
                if sl.stop == sl.start:
                    continue
                row = rows.setdefault(str(s.index), {"name": s.cage_name, "conflict_samples": 0,
                                                      "max_correction_m": 0., "small_area_pins": 0})
                if pos in tracks:
                    row.update(pin_attachment_mode="rigid_kabsch", rigid_fit_rms_mm=rms[pos], max_base_stretch=1.0)
                i = sl.start + int(gap[sl].argmin())
                row["conflict_samples"] += int(conflict[sl].sum())
                row["ambiguous_samples"] = row.get("ambiguous_samples", 0) + int(ambiguous[sl].sum())
                row["small_area_pins"] = max(row["small_area_pins"], int((ratio[support[sl]] < .1).sum()))
                if "min_gap_m" not in row or gap[i] < row["min_gap_m"]:
                    row.update(min_gap_m=float(gap[i]), substep=sub, pin=i-sl.start,
                               support_face=int(support[i]), nearest_face=int(nearest[i]))
                shift = np.linalg.norm(correction[sl], axis=1)
                if shift.max() > row["max_correction_m"]:
                    row.update(max_correction_m=float(shift.max()), corrected_pin=int(shift.argmax()),
                               correction_substep=sub)
            previous_normals = normals
    if tracks or (correct and any(row["max_correction_m"] > 0. for frame in report["frames"]
                                  for row in frame["cages"].values())):
        if device is not None:
            import torch

            samples = torch.as_tensor(samples, device=device)

        selected = [None] * len(softs)
        for i, sl in enumerate(slices):
            if correct or i in tracks:
                selected[positions[i]] = sl
        return PinMotion(samples, selected, steps, {positions[i]: track for i, track in tracks.items()})
    return None
