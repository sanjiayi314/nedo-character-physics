# SPDX-License-Identifier: Apache-2.0
"""NumPy-only proxy checks at export, before tetrahedral attachments exist."""
from __future__ import annotations

import numpy as np


def audit_proxy_motion(frames, faces, frame_start=1):
    """Summarize proxy motion by frame. Small areas alone do not imply contact."""
    faces = np.asarray(faces, dtype=np.int64)
    if not len(frames) or not len(faces):
        raise ValueError("Proxy animation needs at least one frame and one face")
    rest_area = rest_length = previous = None
    rows = []
    for t, positions in enumerate(frames):
        frame = int(frame_start) + t
        xyz = np.asarray(positions, dtype=np.float64)
        if not np.isfinite(xyz).all():
            raise ValueError(f"Non-finite proxy geometry at frame {frame}")
        tri = xyz[faces]
        edges = tri - np.roll(tri, 1, axis=1)
        area = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1)
        length = np.linalg.norm(edges, axis=2)
        if t == 0:
            rest_area = np.maximum(area, 1e-12)
            rest_length = np.maximum(length, 1e-12)
            previous = xyz
        ratio = area / rest_area
        stretch = length / rest_length
        displacement = np.linalg.norm(xyz - previous, axis=1)
        rows.append({
            "frame": frame, "degenerate_count": int(np.count_nonzero(area <= 1e-12)),
            "small_area_count": int(np.count_nonzero(ratio < .1)),
            "min_area_ratio": float(ratio.min()), "min_area_face": int(ratio.argmin()),
            "max_edge_ratio": float(stretch.max()), "max_edge_face": int(stretch.argmax() // 3),
            "max_displacement_m": float(displacement.max()), "vertex": int(displacement.argmax()),
        })
        previous = xyz
    return {"area_ratio_threshold": .1, "frames": rows}
