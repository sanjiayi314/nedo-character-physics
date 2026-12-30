# SPDX-License-Identifier: Apache-2.0
"""Export material coordinates and pre-split seam pairs in original vertex order."""

from __future__ import annotations

import math

import numpy as np


def _seam_opening(raw):
    """None/-1 means closed; zero and positive integer frames are real events."""
    if raw is None:
        return -1
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)) or raw < -1:
        raise ValueError("seam_open_frame must be -1, None, or a nonnegative integer")
    return int(raw)


def _weights(obj, name):
    if not name or name not in obj.vertex_groups:
        raise ValueError(f"Cloth '{obj.name}' requires an existing vertex group, got {name!r}.")
    index = obj.vertex_groups[name].index
    return np.fromiter(
        (next((g.weight for g in v.groups if g.group == index), 0.0) for v in obj.data.vertices),
        dtype=np.float32,
        count=len(obj.data.vertices),
    )


def _pair_seam(rest, a, b):
    if not len(a) or len(a) != len(b) or np.intersect1d(a, b).size:
        raise ValueError("Seam sides must be nonempty disjoint vertex groups of the same size.")
    # Use evaluated world distances (including any nonuniform object scale).
    # A many-to-one match is ambiguous and should be fixed on the source mesh.
    pairs = []
    for start in range(0, len(a), 64):
        rows = a[start:start + 64]
        delta = rest[rows, None] - rest[b]
        d2 = np.einsum("ijk,ijk->ij", delta, delta)
        if np.any((d2 == d2.min(axis=1, keepdims=True)).sum(axis=1) > 1):
            raise ValueError("Ambiguous nearest vertices across seam. Align the two sides.")
        pairs.extend(zip(rows.tolist(), b[d2.argmin(axis=1)].tolist()))
    if len({j for _, j in pairs}) != len(a):
        raise ValueError("Seam pairing is not one-to-one. Align matching vertices on both sides.")
    return [list(pair) for pair in pairs]


def export_cloth_controls(item, obj, k, arrays, frame_start, num_frames):
    """Translate Blender frames to relative job times without restarting a cropped ramp."""
    result = {}
    ratio = float(getattr(item, "shrink_ratio", 1.0))
    if not 0 < ratio <= 1:
        raise ValueError("Cloth shrink_ratio must be in (0, 1].")
    if ratio < 1:
        start = int(item.shrink_start_frame) - frame_start
        end = int(item.shrink_end_frame) - frame_start
        if end <= start:
            raise ValueError("Shrink end must be later than shrink start.")
        u = _weights(obj, item.shrink_group)
        du = np.ptp(u[arrays[f"cloth_{k}_faces"]], axis=1)
        if not np.isfinite(u).all() or np.any(du < 1e-8):
            raise ValueError(f"Cloth '{obj.name}' needs a varying material coordinate on every triangle.")
        arrays[f"cloth_{k}_u"] = u
        result.update(shrink_ratio=ratio, shrink_start_frame=start, shrink_end_frame=end)

    a = getattr(item, "seam_group_a", "")
    b = getattr(item, "seam_group_b", "")
    opening = _seam_opening(getattr(item, "seam_open_frame", -1))
    if a or b or opening >= 0:
        sides = [np.flatnonzero(_weights(obj, group) > 0) for group in (a, b)]
        result["seam_pairs"] = _pair_seam(arrays[f"cloth_{k}_rest"], *sides)
        result["seam_open_frame"] = max(0, opening - frame_start) if opening >= 0 else None
    return result


def _has_seam_config(item) -> bool:
    opening = _seam_opening(getattr(item, "seam_open_frame", -1))
    return bool(
        getattr(item, "seam_group_a", "")
        or getattr(item, "seam_group_b", "")
        or opening >= 0
    )


def export_solver_controls(settings):
    """Keep unmodified 0.4.2 jobs byte-compatible at the configuration level."""
    result = {}
    capacity = getattr(settings, "broadphase_pair_capacity", 524288)
    if type(capacity) is not int or not 524288 <= capacity <= 2097152:
        raise ValueError("broadphase_pair_capacity must be an integer from 524288 to 2097152.")
    if capacity != 524288:
        result["broadphase_pair_capacity"] = capacity
    component_filter = getattr(settings, "broadphase_component_filter", False)
    if type(component_filter) is not bool:
        raise ValueError("broadphase_component_filter must be boolean.")
    if component_filter:
        result["broadphase_component_filter"] = True
    recovery = getattr(settings, "soft_pinch_recovery", False)
    if type(recovery) is not bool:
        raise ValueError("soft_pinch_recovery must be boolean.")
    if recovery:
        result["soft_pinch_recovery"] = True
    bulk = getattr(settings, "closeup_volume_bulk_pa", 0.0)
    if (isinstance(bulk, (bool, np.bool_)) or not isinstance(bulk, (int, float, np.integer, np.floating))
            or not math.isfinite(float(bulk)) or not 0.0 <= float(bulk) <= 1000000.0):
        raise ValueError("closeup_volume_bulk_pa must be finite and in [0, 1000000] Pa.")
    # Omitting the disabled field preserves legacy manifests and numerical paths.
    if float(bulk) > 0.0:
        result["closeup_volume_bulk_pa"] = float(bulk)
    mode = getattr(settings, "closeup_volume_mode", "CAGE")
    if mode not in ("CAGE", "NODAL"):
        raise ValueError("closeup_volume_mode must be 'CAGE' or 'NODAL'.")
    if float(bulk) > 0.0 and mode == "NODAL":
        result["closeup_volume_mode"] = "nodal"
    surface = getattr(settings, "body_contact_surface_samples", False)
    if type(surface) is not bool:
        raise ValueError("body_contact_surface_samples must be boolean.")
    if surface:
        result["body_contact_surface_samples"] = True
    if getattr(settings, "ground_enabled", False):
        height = float(settings.ground_z)
        mu = float(settings.ground_friction)
        if not math.isfinite(height) or not math.isfinite(mu) or mu < 0:
            raise ValueError("Ground height and friction must be finite, with nonnegative friction.")
        # Blender world Z maps one-to-one to NeDO world Y (metres).
        result.update(ground_enabled=True, ground_z=height, ground_friction=mu)
    if any(_has_seam_config(c) for c in getattr(settings, "cloth_items", ())):
        k = float(getattr(settings, "stitch_stiffness", 1000.0))
        if not math.isfinite(k) or k < 1:
            raise ValueError("Stitch stiffness must be finite and >= 1.")
        result["stitch_stiffness"] = k
    return result
