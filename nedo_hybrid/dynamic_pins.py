# SPDX-License-Identifier: Apache-2.0
"""Inspect actual tet attachment trajectories before starting a solve.

Audit preserves upstream pin evaluation. Correct precomputes a deterministic
per-substep trajectory from frame zero, including the hysteresis history, so
checkpoint continuation never restarts from a later pose.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .sanitizer import _closest_point_on_triangles_single, _is_closed_mesh, _solid_angle_winding
from .tet_builder import evaluate_attachment_targets

try:
    from scipy.spatial import cKDTree
except ImportError:  # optional acceleration
    cKDTree = None


def _candidates(points, tri, upper):
    """All faces capable of beating a known upper bound, including other folds."""
    low = tri.min(1)
    high = tri.max(1)
    if cKDTree is None or len(tri) < 128:
        for i in range(0, len(points), 64):
            p = points[i:i + 64, None]
            d = np.maximum(0., np.maximum(p - high, low - p))
            pin, face = np.nonzero((d * d).sum(2) <= upper[i:i + 64, None] ** 2)
            yield pin + i, face
        return

    center = (low + high) * .5
    radius = np.linalg.norm(high - center, axis=1)
    # Partition by size so a single highly stretched face cannot cause a
    # full-mesh candidate set at every anchor.
    small = radius <= 2 * np.median(radius)
    for group in (small, ~small):
        ids = np.flatnonzero(group)
        if not len(ids):
            continue
        tree = cKDTree(center[ids])
        hits = tree.query_ball_point(points, upper + radius[ids].max())
        counts = np.fromiter(map(len, hits), dtype=np.int64, count=len(hits))
        if counts.sum() == 0:
            continue
        pin = np.repeat(np.arange(len(points)), counts)
        face = ids[np.concatenate(hits, dtype=np.int64, casting="unsafe")]
        d = np.maximum(0., np.maximum(points[pin] - high[face], low[face] - points[pin]))
        keep = (d * d).sum(1) <= upper[pin] ** 2
        yield pin[keep], face[keep]


def _surface(points, tri, normals, upper, *, closed=False, clearance=0.):
    """Exact nearest feature, signed distance and pseudonormal for each pin.

    Equidistant incident triangles supply both sides of an edge or the
    angle-weighted normals around a vertex. Do not blend across disjoint
    surfaces merely because a point is at the center of a narrow gap.
    """
    pairs = list(_candidates(points, tri, upper + 1e-7))
    pin, face = (np.concatenate(a) for a in zip(*pairs))
    a, b, c = tri[face].transpose(1, 0, 2)
    closest, bary, d2 = _closest_point_on_triangles_single(points[pin], a, b, c)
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
            winding = np.abs(_solid_angle_winding(points[verify], *tri.transpose(1, 0, 2))) / (4. * np.pi)
            inside = winding > .5
            ambiguous[verify] |= (inside != (signed[verify] < 0.)) | (np.abs(winding - inside) > .01)
            signed[verify] = np.where(inside, -dist[verify], dist[verify])
    # Exterior closest-point gradient is the shortest path to clearance.
    direction = np.where((signed > 1e-10)[:, None], delta / np.maximum(dist[:, None], 1e-20), pseudo)
    return signed, direction, nearest, ambiguous


@dataclass
class PinMotion:
    samples: object
    slices: list[slice]
    substeps: int

    def targets(self, soft_pos, frame, alpha):
        i = 0 if frame == 0 else (frame - 1) * self.substeps + round(alpha * self.substeps)
        return self.samples[i, self.slices[soft_pos]]


def prepare_pin_motion(config, softs, body_frames, body_faces, outbox_dir, device, *, check_cancel=None):
    """Check all substeps and return corrected targets only for explicit 'correct' mode."""
    cfg = config.get("solver") or {}
    mode = str(cfg.get("pin_mode", "off")).lower()
    if mode not in ("off", "audit", "correct"):
        raise ValueError("solver.pin_mode must be off, audit or correct")
    if mode == "off" or not softs:
        return None
    from .runner import _atomic_write_json

    report = {"version": 1, "mode": mode, "frames": []}
    report_path = Path(outbox_dir) / "dynamic_pins.json"
    try:
        result = _prepare(config, softs, body_frames, body_faces, device, report, check_cancel)
    except Exception as exc:
        report["error"] = str(exc)
        _atomic_write_json(report_path, report)
        raise
    _atomic_write_json(report_path, report)
    return result


def _prepare(config, softs, frames, faces, device, report, check_cancel):
    cfg = config["solver"]
    steps = max(1, int(cfg.get("substeps", 5)))
    radius = float(cfg.get("body_contact_radius", .002))
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("body_contact_radius must be finite and positive")
    correct = report["mode"] == "correct"
    start = int(config.get("frame_start", 1))
    report.update(substeps=steps, clearance_m=radius, frame_start=start)
    data = [s.tet_result for s in softs]
    counts = [len(tr.attachment_body_ids) for tr in data]
    if not sum(counts):
        return None
    ends = np.cumsum([0] + counts)
    slices = [slice(int(i), int(j)) for i, j in zip(ends, ends[1:])]
    ids = np.concatenate([tr.attachment_body_ids for tr in data])
    bary = np.concatenate([tr.attachment_barycentric for tr in data])
    offsets = np.concatenate([tr.attachment_offsets for tr in data])
    faces = np.asarray(faces, dtype=np.int64)
    closed = _is_closed_mesh(faces)
    lookup = {tuple(face): i for i, face in enumerate(faces)}
    support = np.array([lookup[tuple(face)] for face in ids])
    cage = np.repeat(np.arange(len(softs)), counts)
    previous_normals = None
    correction = np.zeros((len(ids), 3), dtype=np.float64)
    samples = np.empty((1 + (len(frames) - 1) * steps, len(ids), 3), np.float32) if correct else None
    # Never jump across a surface to rescue an invalid attachment. Rate limit
    # to a fraction of the contact radius per substep, with a narrow release band.
    limit = .5 * radius
    slew = .25 * radius
    eps = max(1e-7, radius * 1e-4)
    for f, end in enumerate(frames):
        if check_cancel is not None:
            check_cancel()
        rows = {}
        report["frames"].append({"frame": start + f, "cages": rows})
        for sub in (range(1, steps + 1) if f else (0,)):
            def fail(message, mask, face, *, attempt=None):
                i = int(np.flatnonzero(mask)[0])
                pos = int(cage[i])
                report["failure"] = dict(frame=start + f, substep=sub, cage=int(softs[pos].index),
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
                    f"{message}: frame {start + f}, substep {sub}, cage {softs[pos].index}, "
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
            bad = invalid[support] | flipped[support]
            if bad.any():
                fail("Degenerate or discontinuous attachment", bad, support)
            raw = evaluate_attachment_targets(pose, ids, bary, offsets).astype(np.float64)
            # The barycentric point is on the supporting triangle. Its distance
            # is a guaranteed upper bound, even if the nearest face changed.
            base = (tri[support] * bary.astype(np.float64)[:, :, None]).sum(1)
            upper = np.linalg.norm(raw - base, axis=1)
            gap, direction, nearest, ambiguous = _surface(raw, tri, normals, upper,
                                                         closed=closed, clearance=radius)
            conflict = gap < radius - eps
            if correct:
                bad = conflict & (ambiguous | invalid[nearest] | flipped[nearest] | (gap < 0.))
                if bad.any():
                    fail("Unsafe proxy normal or penetrated attachment", bad, nearest)
                active = (np.linalg.norm(correction, axis=1) > eps) & (gap < 1.05 * radius)
                # Project the fading previous correction onto the feasible
                # half-space. Keep the smallest displacement that clears it.
                step = .5 * correction
                threshold = np.where(active, 1.02 * radius, radius)
                delta = threshold - gap - (step * direction).sum(1)
                step += np.maximum(0., delta[:, None]) * direction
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
                        closed=closed, clearance=radius + eps,
                    )
                    unsafe = uncertain | invalid[hit] | flipped[hit] | (revised < radius - eps)
                    if unsafe.any():
                        bad = np.zeros(len(ids), bool)
                        bad[moved] = unsafe
                        nearest[moved] = hit
                        fail("No safe attachment clearance after correction", bad, nearest)
                correction = step
                samples[(f-1) * steps + sub if f else 0] = adjusted

            for s, sl in zip(softs, slices):
                if sl.stop == sl.start:
                    continue
                row = rows.setdefault(str(s.index), {"name": s.cage_name, "conflict_samples": 0,
                                                      "max_correction_m": 0., "small_area_pins": 0})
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
    if samples is not None and any(row["max_correction_m"] > 0. for frame in report["frames"]
                                   for row in frame["cages"].values()):
        import torch

        return PinMotion(torch.as_tensor(samples, device=device), slices, steps)
    return None
