"""Coordinate-frame conversions between Blender (Z-up) and NeDO (Y-up).

Blender uses a right-handed Z-up coordinate system (gravity along -Z).
NeDO uses a right-handed Y-up coordinate system (gravity along -Y).

The rotation ``bl_to_nedo(x, y, z) = (x, z, -y)`` is a proper right-handed
orthonormal rotation around +X by -90 degrees (``det = +1``, ``R.T @ R = I``),
preserving triangle winding, signed tetrahedron volumes, and handedness.
"""

from __future__ import annotations

import numpy as np

# Column-vector rotation matrices: p_nedo = BL_TO_NEDO_MATRIX @ p_bl
BL_TO_NEDO_MATRIX: np.ndarray = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)
BL_TO_NEDO_MATRIX.setflags(write=False)

NEDO_TO_BL_MATRIX: np.ndarray = BL_TO_NEDO_MATRIX.T.copy()
NEDO_TO_BL_MATRIX.setflags(write=False)


def _as_point_array(pts: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts)
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(f"Expected points array with shape (..., 3), got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float32)
    return arr


def bl_to_nedo(pts: np.ndarray) -> np.ndarray:
    """Convert Blender Z-up coordinates ``(x, y, z)`` to NeDO Y-up ``(x, z, -y)``.

    Proper right-handed orthonormal rotation (``det = +1``). Accepts arbitrary
    leading dimensions ``(..., 3)`` and preserves floating-point dtype.
    """
    arr = _as_point_array(pts)
    out = np.empty_like(arr)
    out[..., 0] = arr[..., 0]
    out[..., 1] = arr[..., 2]
    out[..., 2] = -arr[..., 1]
    return out


def nedo_to_bl(pts: np.ndarray) -> np.ndarray:
    """Convert NeDO Y-up coordinates ``(x, y, z)`` back to Blender Z-up ``(x, -z, y)``.

    Exact inverse of :func:`bl_to_nedo` (``det = +1``). Accepts arbitrary
    leading dimensions ``(..., 3)`` and preserves floating-point dtype.
    """
    arr = _as_point_array(pts)
    out = np.empty_like(arr)
    out[..., 0] = arr[..., 0]
    out[..., 1] = -arr[..., 2]
    out[..., 2] = arr[..., 1]
    return out


def _apply_affine_frames(pts_bl: np.ndarray, mats: np.ndarray, *, name: str) -> np.ndarray:
    pts = np.asarray(pts_bl, dtype=np.float64)
    if pts.ndim != 3 or pts.shape[2] != 3:
        raise ValueError(f"Expected points with shape (T, N, 3), got {pts.shape}")
    m = np.asarray(mats, dtype=np.float64)
    if m.ndim != 3 or m.shape[1:] != (4, 4):
        raise ValueError(f"Expected {name} with shape (T, 4, 4), got {m.shape}")
    if m.shape[0] != pts.shape[0]:
        raise ValueError(
            f"Frame count mismatch: points has T={pts.shape[0]}, {name} has T={m.shape[0]}"
        )
    if not np.isfinite(pts).all():
        raise ValueError("Input frame positions contain NaN or Inf")
    if not np.isfinite(m).all():
        raise ValueError(f"{name} contains NaN or Inf")

    # Standard column-vector affine convention (matches Blender mathutils.Matrix):
    # p_out = M[:3, :3] @ p_in + M[:3, 3]
    rot = m[:, :3, :3]
    trans = m[:, :3, 3]
    transformed = np.einsum("tij,tnj->tni", rot, pts) + trans[:, None, :]
    if transformed.size > 0 and float(np.max(np.abs(transformed))) > float(np.finfo(np.float32).max):
        raise ValueError("Transformed frame positions overflowed float32")
    out = np.ascontiguousarray(transformed, dtype=np.float32)
    if not np.isfinite(out).all():
        raise ValueError("Transformed frame positions overflowed float32")
    return out


def world_to_local_frames(
    world_pts_bl: np.ndarray, inv_world_mats: np.ndarray
) -> np.ndarray:
    """Transform Blender world-space frames ``(T, N, 3)`` to object-local ``float32``."""
    return _apply_affine_frames(world_pts_bl, inv_world_mats, name="inv_world_mats")


def local_to_world_frames(
    local_pts_bl: np.ndarray, world_mats: np.ndarray
) -> np.ndarray:
    """Transform Blender object-local frames ``(T, N, 3)`` to world-space ``float32``."""
    return _apply_affine_frames(local_pts_bl, world_mats, name="world_mats")


def nedo_world_to_bl_local_frames(
    world_pts_nedo: np.ndarray, inv_world_mats: np.ndarray
) -> np.ndarray:
    """Convert NeDO Y-up world frames ``(T, N, 3)`` directly to Blender local ``float32``."""
    pts_bl = nedo_to_bl(np.asarray(world_pts_nedo, dtype=np.float64))
    return world_to_local_frames(pts_bl, inv_world_mats)
