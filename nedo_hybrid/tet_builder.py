"""Tetrahedralizer, quality validation, barycentric skinning, and P0-3 body attachments.

License-clean tetrahedralization backends (strictly excluding AGPL TetGen / GPL Gmsh):
1. ``wildmeshing`` (MIT / BSD-3) when installed
2. ``pytetwild`` (MPL-2.0) when installed
3. ``scipy.spatial.Delaunay`` + interior Steiner sampling + exact solid-angle
   winding parity filtering when SciPy is installed
4. Pure-NumPy 3D Bowyer-Watson Delaunay + interior Steiner sampling + exact
   solid-angle winding parity filtering when running in minimal CPU environments

All output tetrahedra are strictly oriented to positive signed volume matching
upstream ``nedo/model.py:178`` and all body attachments match the exact local
frame ``(first, cross(normal, first), normal)`` of ``nedo/scene.py:31-36`` with
P0-3 normal clearance enforcement (``>= min_normal_offset``, default ``3.5 mm``).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

from .sanitizer import (
    _WINDING_BVH_MIN_TRIS,
    WindingBVH,
    _get_ckdtree,
    _query_closest_mesh_numpy,
    _solid_angle_winding,
)


@dataclass
class TetBuildResult:
    """Complete tetrahedral soft-body mesh, pin attachments, skinning map, and QA stats."""

    vertices: np.ndarray  # (V, 3) float32
    tets: np.ndarray  # (T, 4) int64 (all strictly positive signed volume)
    boundary_faces: np.ndarray  # (Fb, 3) int64 (outward-wound boundary triangles)
    pin_mask: np.ndarray  # (V,) bool
    attachment_body_ids: np.ndarray  # (P, 3) int64
    attachment_barycentric: np.ndarray  # (P, 3) float32
    attachment_offsets: np.ndarray  # (P, 3) float32
    skin_tets: np.ndarray  # (N_skin, 4) int64 (tet vertex indices matching upstream infer.py)
    skin_weights: np.ndarray  # (N_skin, 4) float32
    quality_stats: dict[str, Any]


def _signed_tet_volumes(verts: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Compute signed volumes ``det([v1-v0, v2-v0, v3-v0]) / 6`` in float64."""
    if len(tets) == 0:
        return np.empty(0, dtype=np.float64)
    v0 = verts[tets[:, 0]]
    e1 = verts[tets[:, 1]] - v0
    e2 = verts[tets[:, 2]] - v0
    e3 = verts[tets[:, 3]] - v0
    return np.einsum("ij,ij->i", np.cross(e1, e2), e3) / 6.0


def ensure_positive_tet_volumes(
    vertices: np.ndarray, tets: np.ndarray
) -> np.ndarray:
    """Flip negatively oriented tetrahedra via ``[0, 2, 1, 3]`` and assert all ``vol > 0``.

    Matches upstream ``nedo/model.py:178-180`` where ``det(dm)/6`` must be strictly
    positive in float32.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"vertices must have shape (V, 3), got {verts.shape}")
    if not np.isfinite(verts).all():
        raise ValueError("vertices contain NaN or Inf values")

    tet_arr = np.asarray(tets, dtype=np.int64).copy()
    if tet_arr.ndim != 2 or tet_arr.shape[1] != 4:
        raise ValueError(f"tets must have shape (T, 4), got {tet_arr.shape}")
    if len(tet_arr) == 0:
        return tet_arr
    if int(tet_arr.min()) < 0 or int(tet_arr.max()) >= len(verts):
        raise ValueError("tets contain out-of-range vertex indices")

    vols = _signed_tet_volumes(verts, tet_arr)
    neg = vols < 0.0
    if np.any(neg):
        tet_arr[neg] = tet_arr[neg][:, [0, 2, 1, 3]]
        vols = _signed_tet_volumes(verts, tet_arr)

    used_verts = verts[np.unique(tet_arr.ravel())]
    diag = float(np.linalg.norm(used_verts.max(axis=0) - used_verts.min(axis=0)))
    vol_floor = max(float(np.finfo(np.float32).tiny), 1e-12 * (diag**3))
    bad = ~(np.isfinite(vols) & (vols > vol_floor))
    if np.any(bad):
        bad_count = int(bad.sum())
        min_vol = float(np.min(vols))
        raise ValueError(
            f"{bad_count} degenerate/zero-volume tetrahedron(a) remain after orientation "
            f"flip (min volume={min_vol:.3e}, floor={vol_floor:.3e})."
        )
    return tet_arr


def extract_tet_boundary_faces(tets: np.ndarray) -> np.ndarray:
    """Extract outward-wound boundary triangles matching ``nedo/model.py:189-192``."""
    tet_arr = np.asarray(tets, dtype=np.int64)
    if tet_arr.ndim != 2 or tet_arr.shape[1] != 4:
        raise ValueError(f"tets must have shape (T, 4), got {tet_arr.shape}")
    if len(tet_arr) == 0:
        return np.empty((0, 3), dtype=np.int64)

    faces = tet_arr[:, [[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
    sorted_faces = np.sort(faces, axis=1)
    _, inverse, counts = np.unique(
        sorted_faces, axis=0, return_inverse=True, return_counts=True
    )
    return np.ascontiguousarray(faces[counts[inverse] == 1], dtype=np.int64)


def _tet_quality_arrays(
    verts: np.ndarray,
    tets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-tet ``(volumes, min_dihedral_deg, max_dihedral_deg, radius_edge)``."""
    v0 = verts[tets[:, 0]]
    v1 = verts[tets[:, 1]]
    v2 = verts[tets[:, 2]]
    v3 = verts[tets[:, 3]]

    a = v1 - v0
    b = v2 - v0
    c = v3 - v0

    bc = np.cross(b, c)
    ca = np.cross(c, a)
    ab = np.cross(a, b)
    det = np.einsum("ij,ij->i", a, bc)
    volumes = det / 6.0

    # 6 edge lengths per tetrahedron.
    edge_lens = np.stack(
        (
            np.linalg.norm(a, axis=1),
            np.linalg.norm(b, axis=1),
            np.linalg.norm(c, axis=1),
            np.linalg.norm(v2 - v1, axis=1),
            np.linalg.norm(v3 - v1, axis=1),
            np.linalg.norm(v3 - v2, axis=1),
        ),
        axis=1,
    )
    min_edge = edge_lens.min(axis=1)

    # Exact circumradius R = ||u|| where
    # u = (|a|^2 (b x c) + |b|^2 (c x a) + |c|^2 (a x b)) / (2 * det).
    denom = 2.0 * det
    valid_det = np.abs(denom) > 1e-30
    safe_denom = np.where(valid_det, denom, 1.0)
    num_u = (
        np.einsum("ij,ij->i", a, a)[:, None] * bc
        + np.einsum("ij,ij->i", b, b)[:, None] * ca
        + np.einsum("ij,ij->i", c, c)[:, None] * ab
    )
    circumradius = np.where(
        valid_det, np.linalg.norm(num_u / safe_denom[:, None], axis=1), np.inf
    )
    radius_edge = np.where(
        min_edge > 1e-30, circumradius / np.where(min_edge > 1e-30, min_edge, 1.0), np.inf
    )

    # 4 outward face normals for a positive-volume tet:
    # n0 opposite v0: (v2-v1)x(v3-v1), n1 opposite v1: (v3-v0)x(v2-v0) = -bc,
    # n2 opposite v2: (v1-v0)x(v3-v0) = -ca, n3 opposite v3: (v2-v0)x(v1-v0) = -ab.
    raw_normals = np.stack(
        (
            np.cross(v2 - v1, v3 - v1),
            -bc,
            -ca,
            -ab,
        ),
        axis=1,
    )  # (T, 4, 3)
    # Flip sign of normals for any negative-volume input so interior angles stay well-defined.
    sign = np.where(volumes < 0.0, -1.0, 1.0)[:, None, None]
    raw_normals = raw_normals * sign
    n_lens = np.linalg.norm(raw_normals, axis=-1, keepdims=True)
    unit_normals = np.where(
        n_lens > 1e-30, raw_normals / np.where(n_lens > 1e-30, n_lens, 1.0), 0.0
    )

    # 6 interior dihedral angles between pairs of faces (i, j): cos(theta) = -(n_i . n_j).
    pair_indices = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    dihedrals_list = []
    for i, j in pair_indices:
        cos_theta = np.clip(
            -np.einsum("ti,ti->t", unit_normals[:, i], unit_normals[:, j]), -1.0, 1.0
        )
        dihedrals_list.append(np.degrees(np.arccos(cos_theta)))
    dihedrals = np.stack(dihedrals_list, axis=1)  # (T, 6)
    # Degenerate zero-area face => mark dihedral as 0 deg.
    any_zero_face = np.any(n_lens[..., 0] <= 1e-30, axis=1)
    tet_min_dih = np.where(any_zero_face, 0.0, dihedrals.min(axis=1))
    tet_max_dih = np.where(any_zero_face, 180.0, dihedrals.max(axis=1))
    return volumes, tet_min_dih, tet_max_dih, radius_edge


def check_tet_quality(
    vertices: np.ndarray,
    tets: np.ndarray,
    min_dihedral_deg: float = 2.0,
    max_radius_edge: float = 15.0,
) -> dict[str, Any]:
    """Compute volume, dihedral angle, circumradius-to-min-edge ratio, and sliver stats."""
    verts = np.asarray(vertices, dtype=np.float64)
    tet_arr = np.asarray(tets, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"vertices must have shape (V, 3), got {verts.shape}")
    if tet_arr.ndim != 2 or tet_arr.shape[1] != 4:
        raise ValueError(f"tets must have shape (T, 4), got {tet_arr.shape}")
    if len(tet_arr) == 0:
        raise ValueError("Cannot evaluate tet quality on empty tet array")

    volumes, tet_min_dih, tet_max_dih, radius_edge = _tet_quality_arrays(verts, tet_arr)

    sliver_mask = (
        (volumes <= 0.0)
        | (~np.isfinite(volumes))
        | (tet_min_dih < float(min_dihedral_deg))
        | (radius_edge > float(max_radius_edge))
        | (~np.isfinite(radius_edge))
    )
    sliver_count = int(sliver_mask.sum())
    min_vol = float(np.min(volumes))

    return {
        "num_tets": int(len(tet_arr)),
        "min_volume": min_vol,
        "max_volume": float(np.max(volumes)),
        "min_dihedral_deg": float(np.min(tet_min_dih)),
        "max_dihedral_deg": float(np.max(tet_max_dih)),
        "max_radius_edge": float(np.max(radius_edge)),
        "sliver_count": sliver_count,
        "passed": bool(min_vol > 0.0 and sliver_count == 0),
    }


def _insphere_det(pts: np.ndarray, tets: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Exact 4x4 insphere determinant for positively oriented tets ``(T, 4)``.

    For a tet ``(a, b, c, d)`` with ``det([b-a, c-a, d-a]) > 0``, point ``p`` lies
    strictly INSIDE its circumsphere iff ``_insphere_det < 0``.
    """
    shifted = pts[tets] - p[None, None, :]  # (T, 4, 3)
    sq_norm = np.einsum("tij,tij->ti", shifted, shifted)  # (T, 4)
    mat = np.empty((len(tets), 4, 4), dtype=np.float64)
    mat[:, :, :3] = shifted
    mat[:, :, 3] = sq_norm
    return np.linalg.det(mat)


def _find_containing_tet(pts: np.ndarray, tets: np.ndarray, p: np.ndarray) -> int:
    """Locate the positively oriented tet containing ``p`` (highest min barycentric weight)."""
    v0 = pts[tets[:, 0]]
    e1 = pts[tets[:, 1]] - v0
    e2 = pts[tets[:, 2]] - v0
    e3 = pts[tets[:, 3]] - v0
    dp = p[None, :] - v0

    # Oriented sub-volumes for the 4 faces (positive when p is on the inward side).
    # For tet (v0, v1, v2, v3) with det(e1, e2, e3) > 0:
    # w1 = det(dp, e2, e3)/det, w2 = det(e1, dp, e3)/det, w3 = det(e1, e2, dp)/det, w0 = 1-w1-w2-w3.
    det = np.einsum("ij,ij->i", np.cross(e1, e2), e3)
    safe = np.where(det > 1e-30, det, 1.0)
    w1 = np.einsum("ij,ij->i", np.cross(dp, e2), e3) / safe
    w2 = np.einsum("ij,ij->i", np.cross(e1, dp), e3) / safe
    w3 = np.einsum("ij,ij->i", np.cross(e1, e2), dp) / safe
    w0 = 1.0 - w1 - w2 - w3
    min_w = np.minimum(np.minimum(w0, w1), np.minimum(w2, w3))
    min_w = np.where(det > 1e-30, min_w, -np.inf)
    return int(np.argmax(min_w))


def _bowyer_watson_3d(pts: np.ndarray) -> np.ndarray:
    """Pure-NumPy 3D Bowyer-Watson Delaunay with exact 4x4 insphere & star-shaped cavity."""
    n = len(pts)
    if n < 4:
        raise ValueError(f"Need at least 4 points for 3D Delaunay, got {n}")

    bmin = pts.min(axis=0)
    bmax = pts.max(axis=0)
    center = 0.5 * (bmin + bmax)
    diag = float(np.linalg.norm(bmax - bmin))
    if diag <= 0.0:
        raise ValueError("Degenerate zero-extent point set for tetrahedralization")

    # Normalize to unit diagonal and add deterministic 1e-7 general-position jitter
    # ONLY for working Delaunay predicates (output preserves exact unperturbed pts).
    rng = np.random.default_rng(12345)
    norm_pts = (pts - center) / diag + rng.normal(0.0, 1e-7, size=pts.shape)

    # Moderately scaled super-tetrahedron enclosing [-0.5, 0.5]^3 (keeps 4x4 det well-conditioned).
    super_verts = np.array(
        [
            [-10.0, -10.0, -10.0],
            [30.0, -10.0, -10.0],
            [-10.0, 30.0, -10.0],
            [-10.0, -10.0, 30.0],
        ],
        dtype=np.float64,
    )
    work_pts = np.vstack((norm_pts, super_verts))

    tets = np.array([[n, n + 1, n + 2, n + 3]], dtype=np.int64)
    # Outward-wound faces of a positive-volume tet (v0, v1, v2, v3).
    face_pattern = np.array([[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]], dtype=np.int64)

    for p_idx in range(n):
        p = work_pts[p_idx]
        # Exact 4x4 insphere test (negative => strictly inside circumsphere).
        bad_mask = _insphere_det(work_pts, tets, p) < -1e-18
        containing_tet = -1
        if not np.any(bad_mask):
            containing_tet = _find_containing_tet(work_pts, tets, p)
            bad_mask[containing_tet] = True

        # Extract cavity boundary & enforce strict star-shapedness around p:
        # for every outward cavity boundary face (f0, f1, f2), inward tet (f0, f2, f1, p)
        # MUST have strictly positive signed volume (never flip/fold!).
        while True:
            bad_ids = np.flatnonzero(bad_mask)
            bad_tets = tets[bad_ids]
            all_faces = bad_tets[:, face_pattern].reshape(-1, 3)
            face_owners = np.repeat(bad_ids, 4)

            sorted_faces = np.sort(all_faces, axis=1)
            _, inverse, counts = np.unique(
                sorted_faces, axis=0, return_inverse=True, return_counts=True
            )
            b_sel = counts[inverse] == 1
            boundary_faces = all_faces[b_sel]
            boundary_owners = face_owners[b_sel]

            # Build inward-oriented candidate tets (f0, f2, f1, p_idx).
            new_tets = np.empty((len(boundary_faces), 4), dtype=np.int64)
            new_tets[:, 0] = boundary_faces[:, 0]
            new_tets[:, 1] = boundary_faces[:, 2]
            new_tets[:, 2] = boundary_faces[:, 1]
            new_tets[:, 3] = p_idx

            vols = _signed_tet_volumes(work_pts, new_tets)
            non_visible = vols <= 1e-18
            if not np.any(non_visible):
                break

            if containing_tet < 0:
                containing_tet = _find_containing_tet(work_pts, tets, p)
                if not bad_mask[containing_tet]:
                    bad_mask[containing_tet] = True
                    continue

            eject_owners = np.unique(boundary_owners[non_visible])
            eject_owners = eject_owners[eject_owners != containing_tet]
            if len(eject_owners) == 0:
                # Fallback to minimal 1-tet star cavity around containing_tet.
                bad_mask[:] = False
                bad_mask[containing_tet] = True
                bad_tets = tets[[containing_tet]]
                boundary_faces = bad_tets[:, face_pattern].reshape(-1, 3)
                new_tets = np.empty((4, 4), dtype=np.int64)
                new_tets[:, 0] = boundary_faces[:, 0]
                new_tets[:, 1] = boundary_faces[:, 2]
                new_tets[:, 2] = boundary_faces[:, 1]
                new_tets[:, 3] = p_idx
                vols = _signed_tet_volumes(work_pts, new_tets)
                new_tets = new_tets[vols > 1e-18]
                break

            bad_mask[eject_owners] = False

        tets = np.vstack((tets[~bad_mask], new_tets))

    # Strip all tets connected to super-tetrahedron vertices.
    real_mask = np.all(tets < n, axis=1)
    return tets[real_mask]


def _sample_interior_steiner_points(
    cage_verts: np.ndarray,
    cage_faces: np.ndarray,
    edge_length_r: float,
    max_interior_points: int,
    *,
    winding_bvh: WindingBVH | None = None,
) -> np.ndarray:
    """Sample BCC-lattice + deterministically jittered interior Steiner points inside a cage.

    Uses a body-centered cubic (BCC) lattice with small deterministic jitter
    (``+-0.12 * h``) to break co-spherical Delaunay degeneracies, then enforces
    both strict interior winding parity and positive boundary clearance after jitter.
    """
    bmin = cage_verts.min(axis=0)
    bmax = cage_verts.max(axis=0)
    extent = bmax - bmin
    diag = float(np.linalg.norm(extent))
    if diag <= 0.0:
        return np.empty((0, 3), dtype=np.float64)

    # Match interior spacing to both edge_length_r and the cage's surface edge scale
    # so dense interior Steiner points do not fan slivers against coarse surface faces.
    surf_edges = np.concatenate(
        (cage_faces[:, [0, 1]], cage_faces[:, [1, 2]], cage_faces[:, [2, 0]]), axis=0
    )
    surf_lens = np.linalg.norm(
        cage_verts[surf_edges[:, 1]] - cage_verts[surf_edges[:, 0]], axis=1
    )
    med_surf_edge = float(np.median(surf_lens)) if len(surf_lens) > 0 else 0.0

    h = max(float(edge_length_r) * diag, 0.75 * med_surf_edge, diag * 0.02)
    # BCC lattice cell side `a_cell` yielding equivalent point density 2 / a_cell^3 = 1 / h^3.
    a_cell = h * (2.0 ** (1.0 / 3.0))
    est_nx = max(1, int(np.floor(extent[0] / a_cell)))
    est_ny = max(1, int(np.floor(extent[1] / a_cell)))
    est_nz = max(1, int(np.floor(extent[2] / a_cell)))
    est_total = 2 * est_nx * est_ny * est_nz
    if est_total > max_interior_points * 3:
        scale = (est_total / float(max_interior_points * 3)) ** (1.0 / 3.0)
        a_cell *= scale
        h *= scale

    sublattices: list[np.ndarray] = []
    for shift in (0.0, 0.5 * a_cell):
        xs = np.arange(bmin[0] + 0.5 * h + shift, bmax[0] - 0.25 * h, a_cell)
        ys = np.arange(bmin[1] + 0.5 * h + shift, bmax[1] - 0.25 * h, a_cell)
        zs = np.arange(bmin[2] + 0.5 * h + shift, bmax[2] - 0.25 * h, a_cell)
        if len(xs) > 0 and len(ys) > 0 and len(zs) > 0:
            gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
            sublattices.append(np.column_stack((gx.ravel(), gy.ravel(), gz.ravel())))

    if not sublattices:
        return np.empty((0, 3), dtype=np.float64)

    bcc_pts = np.vstack(sublattices)
    # Deterministic per-axis jitter breaks alignment with voxel-remeshed cage surfaces.
    rng = np.random.default_rng(12345)
    bcc_pts = bcc_pts + rng.uniform(-0.12 * h, 0.12 * h, size=bcc_pts.shape)

    a = cage_verts[cage_faces[:, 0]]
    b = cage_verts[cage_faces[:, 1]]
    c = cage_verts[cage_faces[:, 2]]
    winding = _solid_angle_winding(bcc_pts, a, b, c, winding_bvh=winding_bvh)
    interior = bcc_pts[np.abs(winding) > (2.5 * np.pi)]
    if len(interior) == 0:
        return np.empty((0, 3), dtype=np.float64)

    # Enforce strict positive boundary clearance AFTER jitter to prevent boundary slivers.
    _, _, _, surf_dist = _query_closest_mesh_numpy(interior, cage_verts, cage_faces)
    interior = interior[surf_dist >= 0.45 * h]
    if len(interior) > max_interior_points:
        pick = np.linspace(0, len(interior) - 1, max_interior_points, dtype=np.int64)
        interior = interior[pick]
    return interior


def _tetrahedralize_wildmeshing(
    cage_verts: np.ndarray, cage_faces: np.ndarray, edge_length_r: float
) -> tuple[np.ndarray, np.ndarray]:
    import wildmeshing as wm  # type: ignore[import-not-found]

    v_in = np.ascontiguousarray(cage_verts, dtype=np.float64)
    f_in = np.ascontiguousarray(cage_faces, dtype=np.int32)

    # wildmeshing >= 2.0.0 (wildmeshing-toolkit / wmtk) API: wm.tetwild(options, meshes)
    if hasattr(wm, "tetwild"):
        f_i64 = np.ascontiguousarray(cage_faces, dtype=np.int64)
        meshes = {
            "surface": {
                "V": v_in,
                "cells": {"triangle": {"connectivity": f_i64}},
            }
        }
        options: dict[str, Any] = {
            "application": "tetwild",
            "input": ["surface"],
            "output": "out",
            "length_rel": float(edge_length_r),
            "eps_rel": 0.001,
            "write_vtu": False,
            "num_threads": 4,
        }
        outputs, _ = wm.tetwild(options, meshes)
        mesh_out = outputs["mesh"]
        if isinstance(mesh_out, dict):
            verts_out = np.asarray(mesh_out["V"], dtype=np.float64)
            if "cells" in mesh_out and "tetrahedron" in mesh_out["cells"]:
                tet_block = mesh_out["cells"]["tetrahedron"]
                tets_out = np.asarray(tet_block["connectivity"], dtype=np.int64)
                attrs = tet_block.get("attributes") or {}
                wn_entry = attrs.get("wn_0") or attrs.get("winding_number_input")
                if wn_entry is not None and "values" in wn_entry:
                    wn = np.asarray(wn_entry["values"], dtype=np.float64).reshape(-1)
                    if len(wn) == len(tets_out):
                        interior = np.abs(wn) > 0.5
                        if np.any(interior):
                            tets_out = tets_out[interior]
                used = np.unique(tets_out.ravel())
                remap = np.full(len(verts_out), -1, dtype=np.int64)
                remap[used] = np.arange(len(used), dtype=np.int64)
                return verts_out[used], remap[tets_out]
            return verts_out, np.asarray(mesh_out["T"], dtype=np.int64)
        return np.asarray(mesh_out.V, dtype=np.float64), np.asarray(mesh_out.T, dtype=np.int64)

    # Legacy wildmeshing 0.x API
    if hasattr(wm, "tetrahedralize"):
        v_tet, t_tet = wm.tetrahedralize(v_in, f_in, edge_length_r=float(edge_length_r))
        return np.asarray(v_tet), np.asarray(t_tet)

    if hasattr(wm, "Tetrahedralizer"):
        tetra = wm.Tetrahedralizer(edge_length_r=float(edge_length_r))
        tetra.set_mesh(v_in, f_in)
        tetra.tetrahedralize()
        v_tet, t_tet = tetra.get_tet_mesh()
        return np.asarray(v_tet), np.asarray(t_tet)

    raise RuntimeError("Installed wildmeshing module does not expose a known tetrahedralize API")


def _tetrahedralize_pytetwild(
    cage_verts: np.ndarray, cage_faces: np.ndarray, edge_length_r: float
) -> tuple[np.ndarray, np.ndarray]:
    import pytetwild  # type: ignore[import-not-found]

    v_tet, t_tet = pytetwild.tetrahedralize(
        np.ascontiguousarray(cage_verts, dtype=np.float64),
        np.ascontiguousarray(cage_faces, dtype=np.int32),
        edge_length_fac=float(edge_length_r),
    )
    return np.asarray(v_tet), np.asarray(t_tet)


_TET_FACE_LOCAL: tuple[tuple[int, int, int], ...] = (
    (0, 2, 1),
    (0, 3, 2),
    (0, 1, 3),
    (1, 2, 3),
)
_TET_OPP_LOCAL: tuple[int, ...] = (3, 1, 2, 0)


def _compact_tet_mesh(
    verts: np.ndarray,
    tets: np.ndarray,
    is_steiner: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Drop unreferenced vertices and remap tet vertex indices contiguously."""
    used = np.unique(tets.ravel())
    remap = np.full(len(verts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    out_steiner = is_steiner[used] if is_steiner is not None else None
    return verts[used], remap[tets], out_steiner


def _peel_boundary_slivers(
    verts: np.ndarray,
    tets: np.ndarray,
    *,
    peel_dihedral_deg: float = 2.5,
    peel_radius_edge: float = 14.0,
    max_single_vol_frac: float = 0.02,
    max_total_vol_frac: float = 0.03,
    min_volume_ratio: float = 0.0,
) -> np.ndarray:
    """Iteratively remove manifold-safe boundary slivers without punching holes.

    Targets flat boundary tetrahedra (2 boundary faces / 2 interior faces, or
    degree-1 ear caps with 3 boundary faces) whose dihedral angle falls below
    ``peel_dihedral_deg`` or whose radius-edge ratio exceeds ``peel_radius_edge``.
    Every removal preserves manifold boundary edges, face-adjacency connectivity,
    strictly positive volumes, and at least ``1 - max_total_vol_frac`` of the
    initial interior volume.
    """
    t_arr = np.asarray(tets, dtype=np.int64)
    n_t = len(t_arr)
    if n_t <= 4:
        return t_arr

    vols, min_dih, _, re_ratio = _tet_quality_arrays(verts, t_arr)
    used_v = verts[np.unique(t_arr.ravel())]
    diag = float(np.linalg.norm(used_v.max(axis=0) - used_v.min(axis=0)))
    vol_floor = max(float(np.finfo(np.float32).tiny), 1e-12 * (diag**3))

    vol_floor = max(vol_floor, float(np.median(vols)) * min_volume_ratio)
    bad_mask = (
        (min_dih < float(peel_dihedral_deg))
        | (re_ratio > float(peel_radius_edge))
        | (vols <= vol_floor)
        | (~np.isfinite(re_ratio))
    )
    if not np.any(bad_mask):
        return t_arr

    total_vol = float(np.sum(np.maximum(vols, 0.0)))
    if total_vol <= 0.0:
        return t_arr

    tet_faces: list[list[tuple[int, int, int]]] = []
    face_tets: dict[tuple[int, int, int], list[int]] = {}
    vert_tet_cnt: dict[int, int] = {}
    for tid in range(n_t):
        row = t_arr[tid]
        for vi in row.tolist():
            vert_tet_cnt[vi] = vert_tet_cnt.get(vi, 0) + 1
        fkeys: list[tuple[int, int, int]] = []
        for a, b, c in _TET_FACE_LOCAL:
            u, v, w = int(row[a]), int(row[b]), int(row[c])
            if u > v:
                u, v = v, u
            if v > w:
                v, w = w, v
            if u > v:
                u, v = v, u
            fk = (u, v, w)
            fkeys.append(fk)
            owners = face_tets.get(fk)
            if owners is None:
                face_tets[fk] = [tid]
            else:
                owners.append(tid)
        tet_faces.append(fkeys)

    boundary_faces: set[tuple[int, int, int]] = {
        fk for fk, owners in face_tets.items() if len(owners) == 1
    }
    b_edge_cnt: dict[tuple[int, int], int] = {}
    for a, b, c in boundary_faces:
        for e in ((a, b), (b, c), (a, c)):
            b_edge_cnt[e] = b_edge_cnt.get(e, 0) + 1

    active = np.ones(n_t, dtype=bool)
    active_count = n_t
    peeled_vol = 0.0

    def _active_neighbor(fk: tuple[int, int, int], self_tid: int) -> int:
        for other in face_tets[fk]:
            if other != self_tid and active[other]:
                return other
        return -1

    def _neighbors_connected(removed_tid: int, start_tid: int, goal_tid: int) -> bool:
        if start_tid == goal_tid:
            return True
        visited = {removed_tid, start_tid}
        queue = [start_tid]
        head = 0
        while head < len(queue):
            cur = queue[head]
            head += 1
            for fk in tet_faces[cur]:
                for nxt in face_tets[fk]:
                    if nxt == goal_tid and active[nxt]:
                        return True
                    if active[nxt] and nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)
        return False

    while active_count > 4:
        cand_ids = np.flatnonzero(active & bad_mask)
        if len(cand_ids) == 0:
            break
        # Peel worst dihedral slivers first.
        order = np.argsort(min_dih[cand_ids])
        did_peel = False

        for tid in cand_ids[order].tolist():
            if active_count <= 4:
                break
            tv = float(max(vols[tid], 0.0))
            if tv > max_single_vol_frac * total_vol:
                continue
            if peeled_vol + tv > max_total_vol_frac * total_vol:
                continue

            fkeys = tet_faces[tid]
            out_idx = [i for i, fk in enumerate(fkeys) if fk in boundary_faces]
            in_idx = [i for i, fk in enumerate(fkeys) if fk not in boundary_faces]
            k = len(out_idx)
            if k not in (2, 3):
                continue

            row = t_arr[tid]
            can_remove = False
            if k == 2:
                # 2 boundary faces + 2 interior faces: removing tid flips boundary quad diagonal.
                # Safe iff shared interior edge is NOT already on boundary and neighbors stay connected.
                f_in0, f_in1 = fkeys[in_idx[0]], fkeys[in_idx[1]]
                shared = sorted(set(f_in0).intersection(f_in1))
                if len(shared) == 2:
                    e_in = (shared[0], shared[1])
                    if b_edge_cnt.get(e_in, 0) == 0:
                        n0 = _active_neighbor(f_in0, tid)
                        n1 = _active_neighbor(f_in1, tid)
                        if n0 >= 0 and n1 >= 0 and _neighbors_connected(tid, n0, n1):
                            can_remove = True
            else:
                # k == 3 (ear cap): safe iff tip vertex belongs exclusively to tid and ear is flat.
                opp_v = int(row[_TET_OPP_LOCAL[in_idx[0]]])
                if vert_tet_cnt.get(opp_v, 0) == 1:
                    f_in = fkeys[in_idx[0]]
                    p0, p1, p2 = verts[f_in[0]], verts[f_in[1]], verts[f_in[2]]
                    area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
                    max_e = max(
                        float(np.linalg.norm(p1 - p0)),
                        float(np.linalg.norm(p2 - p1)),
                        float(np.linalg.norm(p0 - p2)),
                    )
                    h_tip = (3.0 * tv / area) if area > 1e-30 else 0.0
                    if h_tip <= 0.25 * max_e or min_dih[tid] < 2.0:
                        can_remove = True

            if not can_remove:
                continue

            active[tid] = False
            active_count -= 1
            peeled_vol += tv
            for vi in row.tolist():
                vert_tet_cnt[vi] -= 1
            for i in out_idx:
                fk = fkeys[i]
                boundary_faces.remove(fk)
                a, b, c = fk
                for e in ((a, b), (b, c), (a, c)):
                    b_edge_cnt[e] = b_edge_cnt.get(e, 0) - 1
            for i in in_idx:
                fk = fkeys[i]
                boundary_faces.add(fk)
                a, b, c = fk
                for e in ((a, b), (b, c), (a, c)):
                    b_edge_cnt[e] = b_edge_cnt.get(e, 0) + 1
            did_peel = True
            break

        if not did_peel:
            break

    return t_arr[active]


def _smooth_interior_slivers(
    verts: np.ndarray,
    tets: np.ndarray,
    is_steiner: np.ndarray,
    *,
    target_dihedral_deg: float = 5.0,
    max_radius_edge: float = 14.0,
    max_sweeps: int = 12,
    boundary_limit: float = 0.0,
) -> np.ndarray:
    """Sliver-targeted local optimization of the supplied movable vertices.

    Boundary vertices are locked unless a positive displacement limit is supplied.
    Every accepted vertex update is verified in both float64 and float32-rounded
    coordinates to keep all incident tetrahedron volumes strictly positive while
    strictly increasing the minimum incident dihedral angle (or reducing a
    radius-edge violation).
    """
    v_work = np.asarray(verts, dtype=np.float64).copy()
    t_arr = np.asarray(tets, dtype=np.int64)
    n_v = len(v_work)
    if len(t_arr) == 0 or not np.any(is_steiner):
        return v_work

    # The default refinement pass only moves strictly interior Steiner vertices.
    bf = extract_tet_boundary_faces(t_arr)
    on_boundary = np.zeros(n_v, dtype=bool)
    if len(bf) > 0:
        on_boundary[bf.ravel()] = True
    movable = np.asarray(is_steiner, dtype=bool) & (~on_boundary | (boundary_limit > 0))
    if not np.any(movable):
        return v_work

    used_v = v_work[np.unique(t_arr.ravel())]
    diag = float(np.linalg.norm(used_v.max(axis=0) - used_v.min(axis=0)))
    vol_floor = max(float(np.finfo(np.float32).tiny), 1e-12 * (diag**3))
    safe_vol_floor = vol_floor * 10.0

    # Precompute vertex -> incident tet indices.
    vert_tets_list: list[list[int]] = [[] for _ in range(n_v)]
    for tid, row in enumerate(t_arr.tolist()):
        for vi in row:
            vert_tets_list[vi].append(tid)
    vert_tets_arr = [
        np.asarray(lst, dtype=np.int64) if lst else np.empty(0, dtype=np.int64)
        for lst in vert_tets_list
    ]

    vols_all, min_dih_all, _, re_all = _tet_quality_arrays(v_work, t_arr)
    bad_tets = np.flatnonzero(
        (min_dih_all < float(target_dihedral_deg))
        | (re_all > float(max_radius_edge))
        | (vols_all <= safe_vol_floor)
    )
    if len(bad_tets) == 0:
        return v_work

    dirty_verts = {
        int(vi) for vi in np.unique(t_arr[bad_tets].ravel()).tolist() if movable[vi]
    }
    if not dirty_verts:
        return v_work

    axis_dirs = np.array(
        (
            (1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, -1.0),
        ),
        dtype=np.float64,
    )

    def _eval_star(vi: int, pos: np.ndarray) -> tuple[float, float]:
        inc_tets = t_arr[vert_tets_arr[vi]]
        old = v_work[vi].copy()
        v_work[vi] = pos
        vols_s, md_s, _, re_s = _tet_quality_arrays(v_work, inc_tets)
        v_work[vi] = old
        if (
            not np.all(np.isfinite(vols_s))
            or float(vols_s.min()) <= safe_vol_floor
            or not np.all(np.isfinite(re_s))
        ):
            return -1.0, float(np.inf)
        return float(md_s.min()), float(re_s.max())

    for _sweep in range(max_sweeps):
        if not dirty_verts:
            break
        # Prioritize vertices with worst current incident dihedral.
        scored: list[tuple[float, int]] = []
        for vi in dirty_verts:
            inc = vert_tets_arr[vi]
            if len(inc) == 0:
                continue
            md_v = float(min_dih_all[inc].min())
            re_v = float(re_all[inc].max())
            if md_v < float(target_dihedral_deg) or re_v > float(max_radius_edge):
                scored.append((md_v, vi))
        if not scored:
            break
        scored.sort(key=lambda item: (item[0], item[1]))

        next_dirty: set[int] = set()
        moved_any = False

        for _, vi in scored:
            inc = vert_tets_arr[vi]
            inc_tets = t_arr[inc]
            cur_pos = v_work[vi].copy()
            cur_md, cur_re = _eval_star(vi, cur_pos)
            if cur_md >= float(target_dihedral_deg) and cur_re <= float(max_radius_edge):
                continue

            nbrs = np.unique(inc_tets.ravel())
            nbrs = nbrs[nbrs != vi]
            nbr_pts = v_work[nbrs]
            local_scale = float(np.median(np.linalg.norm(nbr_pts - cur_pos, axis=1)))
            if local_scale <= 1e-12:
                continue

            best_pos = cur_pos.copy()
            best_md = cur_md
            best_re = cur_re

            def _try_pos(p_cand: np.ndarray) -> bool:
                nonlocal best_pos, best_md, best_re
                if on_boundary[vi]:
                    shift = p_cand - verts[vi]
                    length = float(np.linalg.norm(shift))
                    if length > boundary_limit:
                        p_cand = verts[vi] + shift * (boundary_limit / length)
                md, re_r = _eval_star(vi, p_cand)
                if md < 0.0:
                    return False
                if re_r > max(float(max_radius_edge), best_re):
                    return False
                if (md > best_md + 1e-4) or (
                    best_re > float(max_radius_edge)
                    and re_r < best_re - 1e-3
                    and md >= best_md - 1e-4
                ):
                    best_pos = p_cand.copy()
                    best_md = md
                    best_re = re_r
                    return True
                return False

            # 1. Damped Laplacian step toward 1-ring neighbor centroid.
            c_nbr = nbr_pts.mean(axis=0)
            for alpha in (0.5, 0.25, 0.125, 0.05):
                _try_pos(cur_pos + alpha * (c_nbr - cur_pos))

            # 2. Direct anti-sliver push along opposite-face normal of worst incident tet.
            v_work[vi] = best_pos
            _, md_i, _, _ = _tet_quality_arrays(v_work, inc_tets)
            v_work[vi] = cur_pos
            wt = inc_tets[int(np.argmin(md_i))]
            opp = [x for x in wt.tolist() if x != vi]
            p0, p1, p2 = v_work[opp[0]], v_work[opp[1]], v_work[opp[2]]
            fn = np.cross(p1 - p0, p2 - p0)
            fn_len = float(np.linalg.norm(fn))
            if fn_len > 1e-30:
                fn = fn / fn_len
                if float(np.dot(best_pos - p0, fn)) < 0.0:
                    fn = -fn
                f_cen = (p0 + p1 + p2) / 3.0
                for s in (0.25, 0.12, 0.05, 0.02, 0.008):
                    _try_pos(best_pos + s * local_scale * fn)
                    _try_pos(best_pos - s * local_scale * fn)
                    _try_pos(best_pos + s * (f_cen + 0.5 * local_scale * fn - best_pos))

            # 3. Finite-difference + coordinate pattern ascent on worst incident dihedral.
            step = 0.18 * local_scale
            for _sub in range(8):
                eps = max(1e-6 * local_scale, 1e-9)
                grad = np.zeros(3, dtype=np.float64)
                for ax in range(3):
                    dp = np.zeros(3, dtype=np.float64)
                    dp[ax] = eps
                    m_p, _ = _eval_star(vi, best_pos + dp)
                    m_m, _ = _eval_star(vi, best_pos - dp)
                    if m_p >= 0.0 and m_m >= 0.0:
                        grad[ax] = (m_p - m_m) / (2.0 * eps)
                g_norm = float(np.linalg.norm(grad))
                improved_sub = False
                if g_norm > 1e-12:
                    g_dir = grad / g_norm
                    for mult in (1.0, 0.5, 0.25, 0.1):
                        if _try_pos(best_pos + mult * step * g_dir):
                            improved_sub = True
                            break
                for d_vec in axis_dirs:
                    if _try_pos(best_pos + step * d_vec):
                        improved_sub = True
                if not improved_sub:
                    step *= 0.5
                    if step < 1e-4 * local_scale:
                        break
                if best_md >= float(target_dihedral_deg) and best_re <= float(max_radius_edge):
                    break

            # Verify the committed move still improves quality after float32 rounding.
            cand_f32 = best_pos.astype(np.float32).astype(np.float64)
            f32_md, f32_re = _eval_star(vi, cand_f32)
            if f32_md >= 0.0 and f32_re <= max(float(max_radius_edge), cur_re) and (
                f32_md > cur_md + 1e-4
                or (cur_re > float(max_radius_edge) and f32_re < cur_re - 1e-3 and f32_md >= cur_md - 1e-4)
            ):
                v_work[vi] = cand_f32
                vols_u, md_u, _, re_u = _tet_quality_arrays(v_work, inc_tets)
                vols_all[inc] = vols_u
                min_dih_all[inc] = md_u
                re_all[inc] = re_u
                moved_any = True
                next_dirty.add(vi)
                for nb in nbrs.tolist():
                    if movable[nb]:
                        next_dirty.add(nb)

        if not moved_any:
            break
        dirty_verts = next_dirty

    return v_work


def _flip_interior_slivers(
    verts: np.ndarray,
    tets: np.ndarray,
    *,
    sliver_dihedral_deg: float = 2.5,
    max_radius_edge: float = 14.5,
    max_passes: int = 4,
) -> np.ndarray:
    """Apply volume-preserving local 2-to-3 and 3-to-2 bistellar flips to remaining slivers.

    Only flips strictly interior faces/edges and leaves the boundary surface and all
    vertex coordinates completely unchanged.
    """
    v_f64 = np.asarray(verts, dtype=np.float64)
    v_f32 = v_f64.astype(np.float32).astype(np.float64)
    t_list = [tuple(int(x) for x in row) for row in np.asarray(tets, dtype=np.int64).tolist()]
    if len(t_list) < 2:
        return np.asarray(tets, dtype=np.int64)

    used_v = v_f64[np.unique(np.asarray(t_list, dtype=np.int64).ravel())]
    diag = float(np.linalg.norm(used_v.max(axis=0) - used_v.min(axis=0)))
    vol_floor = max(float(np.finfo(np.float32).tiny), 1e-12 * (diag**3)) * 10.0

    def _orient_pos(a: int, b: int, c: int, d: int) -> tuple[tuple[int, int, int, int], float]:
        va = v_f64[a]
        vol = float(np.dot(np.cross(v_f64[b] - va, v_f64[c] - va), v_f64[d] - va)) / 6.0
        if vol < 0.0:
            return (a, c, b, d), -vol
        return (a, b, c, d), vol

    def _is_better(old_arr: np.ndarray, new_arr: np.ndarray) -> bool:
        ov, omd, _, ore = _tet_quality_arrays(v_f32, old_arr)
        nv, nmd, _, nre = _tet_quality_arrays(v_f32, new_arr)
        if not np.all(np.isfinite(nv)) or float(nv.min()) <= vol_floor:
            return False
        if not np.all(np.isfinite(nre)):
            return False
        ov64 = _signed_tet_volumes(v_f64, old_arr)
        nv64 = _signed_tet_volumes(v_f64, new_arr)
        if float(nv64.min()) <= vol_floor:
            return False
        if abs(float(nv64.sum()) - float(ov64.sum())) > 1e-7 * max(float(ov64.sum()), vol_floor):
            return False
        o_min_d, n_min_d = float(omd.min()), float(nmd.min())
        o_max_re, n_max_re = float(ore.max()), float(nre.max())
        if o_max_re > max_radius_edge and n_max_re < o_max_re - 0.1 and n_min_d >= min(o_min_d, 2.5):
            return True
        if n_max_re <= max(max_radius_edge, o_max_re) and n_min_d > o_min_d + 0.1:
            return True
        return False

    for _pass in range(max_passes):
        t_arr = np.asarray(t_list, dtype=np.int64)
        _, min_dih, _, re_ratio = _tet_quality_arrays(v_f32, t_arr)
        bad_ids = np.flatnonzero(
            (min_dih < float(sliver_dihedral_deg)) | (re_ratio > float(max_radius_edge))
        )
        if len(bad_ids) == 0:
            break

        face_map: dict[tuple[int, int, int], list[int]] = {}
        edge_map: dict[tuple[int, int], list[int]] = {}
        for tid, row in enumerate(t_list):
            for a, b, c in _TET_FACE_LOCAL:
                fk = tuple(sorted((row[a], row[b], row[c])))
                face_map.setdefault(fk, []).append(tid)
            for i in range(4):
                for j in range(i + 1, 4):
                    u, v = row[i], row[j]
                    ek = (u, v) if u < v else (v, u)
                    edge_map.setdefault(ek, []).append(tid)

        dead: set[int] = set()
        added: list[tuple[int, int, int, int]] = []
        added_edges: set[tuple[int, int]] = set()
        added_faces: set[tuple[int, int, int]] = set()
        order = np.argsort(min_dih[bad_ids])

        for tid in bad_ids[order].tolist():
            if tid in dead:
                continue
            row = t_list[tid]
            flipped = False

            # Try 2-to-3 flip across each strictly interior face of tid.
            for a, b, c in _TET_FACE_LOCAL:
                fk = tuple(sorted((row[a], row[b], row[c])))
                raw_owners = face_map.get(fk, ())
                if len(raw_owners) != 2 or any(o in dead for o in raw_owners):
                    continue
                other_tid = raw_owners[1] if raw_owners[0] == tid else raw_owners[0]
                other_row = t_list[other_tid]
                fset = set(fk)
                u_l = [x for x in row if x not in fset]
                v_l = [x for x in other_row if x not in fset]
                if len(u_l) != 1 or len(v_l) != 1:
                    continue
                u, v = u_l[0], v_l[0]
                if u == v:
                    continue
                ek_uv = (u, v) if u < v else (v, u)
                if ek_uv in edge_map or ek_uv in added_edges:
                    continue

                fa, fb, fc = fk
                new_fks = (
                    tuple(sorted((u, v, fa))),
                    tuple(sorted((u, v, fb))),
                    tuple(sorted((u, v, fc))),
                )
                if any(nf in face_map or nf in added_faces for nf in new_fks):
                    continue

                # Orient (fa, fb, fc) so u is on positive side and v is on negative side.
                va = v_f64[fa]
                du = float(np.dot(np.cross(v_f64[fb] - va, v_f64[fc] - va), v_f64[u] - va))
                dv = float(np.dot(np.cross(v_f64[fb] - va, v_f64[fc] - va), v_f64[v] - va))
                if du * dv >= 0.0:
                    continue
                if du < 0.0:
                    fb, fc = fc, fb

                cand3 = np.array(
                    ((v, u, fa, fb), (v, u, fb, fc), (v, u, fc, fa)), dtype=np.int64
                )
                old2 = np.array((row, other_row), dtype=np.int64)
                if _is_better(old2, cand3):
                    dead.add(tid)
                    dead.add(other_tid)
                    added.extend(tuple(int(x) for x in r) for r in cand3.tolist())
                    added_edges.add(ek_uv)
                    for nf in new_fks:
                        added_faces.add(nf)
                    flipped = True
                    break

            if flipped:
                continue

            # Try 3-to-2 flip around each strictly interior degree-3 edge of tid.
            for i in range(4):
                for j in range(i + 1, 4):
                    u, v = row[i], row[j]
                    ek = (u, v) if u < v else (v, u)
                    raw_owners = edge_map.get(ek, ())
                    if len(raw_owners) != 3 or any(o in dead for o in raw_owners):
                        continue
                    owner_set = set(raw_owners)
                    ring_verts: set[int] = set()
                    for o in raw_owners:
                        for x in t_list[o]:
                            if x != u and x != v:
                                ring_verts.add(x)
                    if len(ring_verts) != 3:
                        continue
                    fa, fb, fc = sorted(ring_verts)
                    # Verify (u, v) is STRICTLY interior: all 3 internal faces around (u, v)
                    # must be shared by exactly 2 of the 3 owning tets (never boundary faces!).
                    is_closed_ring = True
                    for x in (fa, fb, fc):
                        rfk = tuple(sorted((u, v, x)))
                        r_owners = face_map.get(rfk, ())
                        if len(r_owners) != 2 or not (set(r_owners) <= owner_set):
                            is_closed_ring = False
                            break
                    if not is_closed_ring:
                        continue

                    new_fk = (fa, fb, fc)
                    if new_fk in face_map or new_fk in added_faces:
                        continue
                    t_m0, vol0 = _orient_pos(fa, fb, fc, u)
                    t_m1, vol1 = _orient_pos(fa, fb, fc, v)
                    if vol0 <= vol_floor or vol1 <= vol_floor:
                        continue
                    # u and v must lie on strictly opposite sides of (fa, fb, fc).
                    va = v_f64[fa]
                    du = float(np.dot(np.cross(v_f64[fb] - va, v_f64[fc] - va), v_f64[u] - va))
                    dv = float(np.dot(np.cross(v_f64[fb] - va, v_f64[fc] - va), v_f64[v] - va))
                    if du * dv >= 0.0:
                        continue
                    cand2 = np.array((t_m0, t_m1), dtype=np.int64)
                    old3 = np.array([t_list[o] for o in raw_owners], dtype=np.int64)
                    if _is_better(old3, cand2):
                        for o in raw_owners:
                            dead.add(o)
                        added.extend((t_m0, t_m1))
                        added_faces.add(new_fk)
                        flipped = True
                        break
                if flipped:
                    break

        if not dead:
            break
        t_list = [row for idx, row in enumerate(t_list) if idx not in dead] + added

    return np.asarray(t_list, dtype=np.int64)


def _close_delaunay_edge_gaps(
    points: np.ndarray, candidates: np.ndarray, inside: np.ndarray
) -> np.ndarray:
    """Close split boundary fans left by centroid filtering on thin curved shells.

    Only add cells from the same non-overlapping triangulation. A bridge must
    reduce the number of non-manifold edges without opening a new one.
    """
    kept = candidates[inside]
    faces = extract_tet_boundary_faces(kept)
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    if not np.any(counts > 2):
        return kept

    boundary = {tuple(sorted(f)) for f in faces.tolist()}
    edge_count = dict(zip(map(tuple, unique.tolist()), counts.tolist()))
    remaining = candidates[~inside]
    budget = 0.01 * np.abs(_signed_tet_volumes(points, kept)).sum()
    for u, v in unique[counts > 2]:
        if edge_count[u, v] <= 2:
            continue
        indices = np.flatnonzero((remaining == u).any(axis=1) & (remaining == v).any(axis=1))
        if not len(indices):
            continue
        fan = remaining[indices]
        volumes, angles, _, ratios = _tet_quality_arrays(points, fan)
        for i in np.argsort(np.abs(volumes)):
            if abs(volumes[i]) > budget or angles[i] < 2.5 or ratios[i] > 14.0:
                continue
            row = sorted(fan[i].tolist())
            keys = [tuple(row[:k] + row[k+1:]) for k in range(4)]
            change: dict[tuple[int, int], int] = {}
            for face in keys:
                a, b, c = face
                for edge in ((a, b), (b, c), (a, c)):
                    change[edge] = change.get(edge, 0) + (-1 if face in boundary else 1)
            if change[u, v] >= 0 or any(
                delta > 0 and edge_count.get(edge, 0) + delta > 2 for edge, delta in change.items()
            ):
                continue
            boundary.symmetric_difference_update(keys)
            for edge, delta in change.items():
                edge_count[edge] = edge_count.get(edge, 0) + delta
            kept = np.vstack((kept, fan[i]))
            remaining = np.delete(remaining, indices[i], axis=0)
            budget -= abs(volumes[i])
            break
    return kept


def _delaunay_filter_points(
    all_pts: np.ndarray,
    cage_verts: np.ndarray,
    cage_faces: np.ndarray,
    *,
    use_scipy: bool,
    delaunay_cls: Any,
    winding_bvh: WindingBVH | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if use_scipy and delaunay_cls is not None:
        raw_tets = np.asarray(delaunay_cls(all_pts).simplices, dtype=np.int64)
    else:
        raw_tets = _bowyer_watson_3d(all_pts)

    if len(raw_tets) == 0:
        raise ValueError("Delaunay tetrahedralization produced zero tetrahedra")

    # Filter tetrahedra to strictly interior ones using exact solid-angle winding parity
    # and discard coplanar/near-zero-volume boundary slivers.
    bmin = cage_verts.min(axis=0)
    bmax = cage_verts.max(axis=0)
    diag = float(np.linalg.norm(bmax - bmin))
    min_vol = 1e-12 * (diag**3)

    signed_vols = _signed_tet_volumes(all_pts, raw_tets)
    if use_scipy:
        non_degen = np.abs(signed_vols) > min_vol
    else:
        # _bowyer_watson_3d outputs strictly positive-oriented tets on work_pts;
        # rejecting signed_vols <= min_vol prevents jitter-inverted coplanar slivers.
        non_degen = signed_vols > min_vol
    cand_tets = raw_tets[non_degen]
    if len(cand_tets) == 0:
        raise ValueError("All Delaunay tetrahedra were degenerate (zero volume)")

    centroids = all_pts[cand_tets].mean(axis=1)
    a = cage_verts[cage_faces[:, 0]]
    b = cage_verts[cage_faces[:, 1]]
    c = cage_verts[cage_faces[:, 2]]
    winding = _solid_angle_winding(centroids, a, b, c, winding_bvh=winding_bvh)
    interior_mask = np.abs(winding) > (2.5 * np.pi)
    if not np.any(interior_mask):
        # Relax threshold slightly for very thin shells where centroids sit near boundary.
        interior_mask = np.abs(winding) > (2.0 * np.pi)

    if not np.any(interior_mask):
        raise ValueError(
            "No interior tetrahedra survived winding-parity filtering; check that the "
            "input cage is a closed watertight surface mesh."
        )

    kept_tets = _close_delaunay_edge_gaps(all_pts, cand_tets, interior_mask)

    # Compact unreferenced vertices and track which vertices are interior Steiner points.
    used_verts = np.unique(kept_tets.ravel())
    remap = np.full(len(all_pts), -1, dtype=np.int64)
    remap[used_verts] = np.arange(len(used_verts), dtype=np.int64)
    compact_verts = all_pts[used_verts]
    compact_tets = remap[kept_tets]
    is_steiner = used_verts >= len(cage_verts)
    return compact_verts, compact_tets, is_steiner


def _refine_delaunay_mesh(
    verts: np.ndarray,
    tets: np.ndarray,
    is_steiner: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Orient positive volumes, peel boundary slivers, smooth Steiner verts, and flip leftovers."""
    t_pos = ensure_positive_tet_volumes(verts, tets)
    # Angle alone misses thin curved rim ears. Compare with this mesh's
    # typical cell volume so the guard also works on differently scaled rigs.
    t_clean = _peel_boundary_slivers(verts, t_pos, peel_dihedral_deg=4.0, min_volume_ratio=0.005)
    v_clean, t_clean, steiner_clean = _compact_tet_mesh(verts, t_clean, is_steiner)
    assert steiner_clean is not None

    if np.any(steiner_clean):
        v_clean = _smooth_interior_slivers(v_clean, t_clean, steiner_clean)

    # Check if any slivers remain; if so, apply volume-preserving 2-3 / 3-2 bistellar flips
    # and a quick follow-up smooth pass.
    qa_mid = check_tet_quality(v_clean.astype(np.float32), t_clean)
    if qa_mid["sliver_count"] > 0:
        t_clean = _flip_interior_slivers(v_clean, t_clean)
        v_clean, t_clean, steiner_clean = _compact_tet_mesh(v_clean, t_clean, steiner_clean)
        assert steiner_clean is not None
        if np.any(steiner_clean):
            v_clean = _smooth_interior_slivers(v_clean, t_clean, steiner_clean)

    t_clean = ensure_positive_tet_volumes(v_clean, t_clean)
    return v_clean, t_clean


def _tetrahedralize_delaunay_fallback(
    cage_verts: np.ndarray,
    cage_faces: np.ndarray,
    edge_length_r: float,
    *,
    prefer_scipy: bool = True,
) -> tuple[np.ndarray, np.ndarray, str]:
    use_scipy = False
    delaunay_cls = None
    if prefer_scipy:
        try:
            from scipy.spatial import Delaunay as _SciPyDelaunay  # type: ignore[import-not-found]

            delaunay_cls = _SciPyDelaunay
            use_scipy = True
        except ImportError:
            use_scipy = False

    backend_name = "scipy" if use_scipy else "numpy"
    max_steiner = 1200 if use_scipy else 160
    cage_winding_bvh: WindingBVH | None = None
    if len(cage_faces) > _WINDING_BVH_MIN_TRIS:
        cage_winding_bvh = WindingBVH(
            cage_verts[cage_faces[:, 0]],
            cage_verts[cage_faces[:, 1]],
            cage_verts[cage_faces[:, 2]],
        )
    interior_pts = _sample_interior_steiner_points(
        cage_verts,
        cage_faces,
        edge_length_r,
        max_interior_points=max_steiner,
        winding_bvh=cage_winding_bvh,
    )
    all_pts = (
        np.vstack((cage_verts, interior_pts)) if len(interior_pts) > 0 else cage_verts.copy()
    )
    v_raw, t_raw, is_steiner = _delaunay_filter_points(
        all_pts,
        cage_verts,
        cage_faces,
        use_scipy=use_scipy,
        delaunay_cls=delaunay_cls,
        winding_bvh=cage_winding_bvh,
    )
    v_tet, t_tet = _refine_delaunay_mesh(v_raw, t_raw, is_steiner)

    # If Steiner points still leave slivers on a coarse cage, compare against
    # pure cage-vertex Delaunay (+ boundary sliver peeling) and keep the cleaner mesh.
    if len(interior_pts) > 0:
        qa_steiner = check_tet_quality(v_tet.astype(np.float32), t_tet)
        if qa_steiner["sliver_count"] > 0:
            try:
                v_braw, t_braw, bare_steiner = _delaunay_filter_points(
                    cage_verts,
                    cage_verts,
                    cage_faces,
                    use_scipy=use_scipy,
                    delaunay_cls=delaunay_cls,
                    winding_bvh=cage_winding_bvh,
                )
                v_bare, t_bare = _refine_delaunay_mesh(v_braw, t_braw, bare_steiner)
                qa_bare = check_tet_quality(v_bare.astype(np.float32), t_bare)
                if (qa_bare["sliver_count"] < qa_steiner["sliver_count"]) or (
                    qa_bare["sliver_count"] == qa_steiner["sliver_count"]
                    and qa_bare["min_dihedral_deg"] > qa_steiner["min_dihedral_deg"]
                ):
                    return v_bare, t_bare, backend_name
            except ValueError:
                pass
        return v_tet, t_tet, backend_name

    return v_tet, t_tet, backend_name


def _tetrahedralize_cage_with_backend(
    cage_verts: np.ndarray,
    cage_faces: np.ndarray,
    edge_length_r: float = 0.05,
    *,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray, str]:
    verts = np.asarray(cage_verts, dtype=np.float64)
    faces = np.asarray(cage_faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < 4:
        raise ValueError(f"cage_verts must have shape (N>=4, 3), got {verts.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) < 4:
        raise ValueError(f"cage_faces must have shape (F>=4, 3), got {faces.shape}")
    if not np.isfinite(verts).all():
        raise ValueError("cage_verts contains NaN or Inf values")
    if int(faces.min()) < 0 or int(faces.max()) >= len(verts):
        raise ValueError("cage_faces contains out-of-range vertex indices")
    if edge_length_r <= 0.0 or not np.isfinite(edge_length_r):
        raise ValueError(f"edge_length_r must be finite and > 0, got {edge_length_r}")

    if backend not in {"auto", "wildmeshing", "pytetwild", "scipy", "numpy"}:
        raise ValueError(f"Unknown tetrahedralize backend: {backend!r}")

    v_tet: np.ndarray | None = None
    t_tet: np.ndarray | None = None
    used_backend = backend

    if backend == "wildmeshing":
        v_tet, t_tet = _tetrahedralize_wildmeshing(verts, faces, edge_length_r)
    elif backend == "pytetwild":
        v_tet, t_tet = _tetrahedralize_pytetwild(verts, faces, edge_length_r)
    elif backend == "scipy":
        v_tet, t_tet, used_backend = _tetrahedralize_delaunay_fallback(
            verts, faces, edge_length_r, prefer_scipy=True
        )
    elif backend == "numpy":
        v_tet, t_tet, used_backend = _tetrahedralize_delaunay_fallback(
            verts, faces, edge_length_r, prefer_scipy=False
        )
    else:
        for b_name, fn in (
            ("wildmeshing", _tetrahedralize_wildmeshing),
            ("pytetwild", _tetrahedralize_pytetwild),
        ):
            try:
                v_tet, t_tet = fn(verts, faces, edge_length_r)
                if len(t_tet) > 0:
                    used_backend = b_name
                    break
            except ImportError:
                continue
            except Exception as exc:
                warnings.warn(
                    f"Tetrahedralizer backend {b_name!r} failed ({exc}); falling back to next backend.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                v_tet, t_tet = None, None
                continue
        if v_tet is None or t_tet is None or len(t_tet) == 0:
            v_tet, t_tet, used_backend = _tetrahedralize_delaunay_fallback(
                verts, faces, edge_length_r, prefer_scipy=True
            )

    v_tet_f32 = np.ascontiguousarray(v_tet, dtype=np.float32)
    t_tet_pos = ensure_positive_tet_volumes(v_tet_f32, t_tet)
    return v_tet_f32, np.ascontiguousarray(t_tet_pos, dtype=np.int64), used_backend


def tetrahedralize_cage(
    cage_verts: np.ndarray,
    cage_faces: np.ndarray,
    edge_length_r: float = 0.05,
    *,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Tetrahedralize a closed triangle cage into ``(tet_vertices float32, tets int64)``.

    Backend priority when ``backend == "auto"``:
    ``wildmeshing`` (MIT/BSD-3) -> ``pytetwild`` (MPL-2.0) ->
    ``scipy.spatial.Delaunay`` + solid-angle interior filter ->
    pure-NumPy 3D Bowyer-Watson Delaunay + solid-angle interior filter.

    All returned tetrahedra are guaranteed to have strictly positive signed volume.
    """
    v_tet, t_tet, _ = _tetrahedralize_cage_with_backend(
        cage_verts, cage_faces, edge_length_r=edge_length_r, backend=backend
    )
    return v_tet, t_tet


def compute_barycentric_skinning(
    target_verts: np.ndarray,
    tet_vertices: np.ndarray,
    tets: np.ndarray,
    vgroup_mask: np.ndarray,
    *,
    tol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Bind masked target surface vertices to enclosing tetrahedra via barycentric weights.

    Per P1-6, raises ``ValueError`` if ANY vertex with ``vgroup_mask == True`` lies
    outside the tetrahedral mesh beyond Euclidean tolerance ``tol`` (default ``1e-4 m``),
    preventing silent barycentric extrapolation bulges.

    Returns ``(skin_tets, skin_weights)`` aligned to ``target_verts[vgroup_mask]``:
    - ``skin_tets``: ``(N_skin, 4)`` int64 — the 4 vertex indices of each enclosing tet
      (matching upstream ``nedo/infer.py:45,138``).
    - ``skin_weights``: ``(N_skin, 4)`` float32 — non-negative weights summing to 1.0.
    """
    t_verts = np.asarray(target_verts, dtype=np.float64)
    tet_v = np.asarray(tet_vertices, dtype=np.float64)
    tet_i = np.asarray(tets, dtype=np.int64)

    if t_verts.ndim != 2 or t_verts.shape[1] != 3:
        raise ValueError(f"target_verts must have shape (N, 3), got {t_verts.shape}")
    if tet_v.ndim != 2 or tet_v.shape[1] != 3:
        raise ValueError(f"tet_vertices must have shape (V, 3), got {tet_v.shape}")
    if tet_i.ndim != 2 or tet_i.shape[1] != 4 or len(tet_i) == 0:
        raise ValueError(f"tets must be non-empty (T, 4), got {tet_i.shape}")

    raw_mask = np.asarray(vgroup_mask)
    if raw_mask.ndim != 1 or len(raw_mask) != len(t_verts):
        raise ValueError(
            f"vgroup_mask must have shape ({len(t_verts)},), got {raw_mask.shape}"
        )
    mask = raw_mask if raw_mask.dtype == bool else (raw_mask > 0)

    masked_indices = np.flatnonzero(mask)
    n_skin = len(masked_indices)
    if n_skin == 0:
        return np.empty((0, 4), dtype=np.int64), np.empty((0, 4), dtype=np.float32)

    pts = t_verts[masked_indices]
    if not np.isfinite(pts).all():
        raise ValueError("Masked target_verts contain NaN or Inf values")

    # Precompute tet AABBs and inverse edge matrices [v1-v0, v2-v0, v3-v0]^(-1).
    corners = tet_v[tet_i]  # (T, 4, 3)
    tet_min = corners.min(axis=1)
    tet_max = corners.max(axis=1)
    v0 = corners[:, 0, :]
    dm = np.transpose(corners[:, 1:, :] - v0[:, None, :], (0, 2, 1))  # (T, 3, 3)
    dets = np.linalg.det(dm)
    if np.any(np.abs(dets) <= 1e-30):
        raise ValueError("Tetrahedral mesh contains degenerate zero-volume tets")
    inv_dm = np.linalg.inv(dm)

    skin_tets = np.empty((n_skin, 4), dtype=np.int64)
    skin_weights = np.empty((n_skin, 4), dtype=np.float32)
    outside_records: list[tuple[int, float]] = []

    bary_eps = 1e-7
    aabb_pad = 1e-9

    ckdtree_cls = _get_ckdtree()
    if ckdtree_cls is not None:
        best_tet_arr = np.full(n_skin, -1, dtype=np.int64)
        best_min_w = np.full(n_skin, -np.inf, dtype=np.float64)
        best_w_arr = np.empty((n_skin, 4), dtype=np.float64)

        def _eval_and_reduce_pairs(
            pi: np.ndarray, ti: np.ndarray, pair_chunk: int = 262_144
        ) -> None:
            for c_start in range(0, len(pi), pair_chunk):
                pc = pi[c_start : c_start + pair_chunk]
                tc = ti[c_start : c_start + pair_chunk]
                p_pair = pts[pc]
                in_box = np.all(
                    (p_pair >= tet_min[tc] - aabb_pad)
                    & (p_pair <= tet_max[tc] + aabb_pad),
                    axis=1,
                )
                if not np.any(in_box):
                    continue
                pc = pc[in_box]
                tc = tc[in_box]

                rhs = pts[pc] - v0[tc]
                w123 = np.einsum("tij,tj->ti", inv_dm[tc], rhs)
                w0 = 1.0 - w123.sum(axis=1, keepdims=True)
                w_all = np.concatenate((w0, w123), axis=1)
                min_w = w_all.min(axis=1)
                valid = min_w >= -bary_eps
                if not np.any(valid):
                    continue

                pc = pc[valid]
                tc = tc[valid]
                min_w = min_w[valid]
                w_all = w_all[valid]

                # Deterministic tie-break: highest min_w, then lowest tet index.
                order = np.lexsort((tc, -min_w, pc))
                pc_s = pc[order]
                _, first_idx = np.unique(pc_s, return_index=True)
                sel = order[first_idx]
                g = pc[sel]
                cand_min_w = min_w[sel]
                cand_tet = tc[sel]
                better = (cand_min_w > best_min_w[g]) | (
                    (cand_min_w == best_min_w[g])
                    & ((best_tet_arr[g] < 0) | (cand_tet < best_tet_arr[g]))
                )
                if np.any(better):
                    gb = g[better]
                    sel_b = sel[better]
                    best_min_w[gb] = cand_min_w[better]
                    best_tet_arr[gb] = cand_tet[better]
                    best_w_arr[gb] = w_all[sel_b]

        tet_center = 0.5 * (tet_min + tet_max)
        tet_max_half = 0.5 * (tet_max - tet_min).max(axis=1)
        h_cut = max(4.0 * float(np.median(tet_max_half)), 1e-12)
        small_tets = np.flatnonzero(tet_max_half <= h_cut)
        large_tets = np.flatnonzero(tet_max_half > h_cut)
        small_max_half = (
            float(tet_max_half[small_tets].max()) if len(small_tets) > 0 else 0.0
        )
        tet_tree = (
            ckdtree_cls(tet_center[small_tets]) if len(small_tets) > 0 else None
        )
        search_r = small_max_half + aabb_pad + 1e-12 * max(1.0, small_max_half)
        q_block = max(1, min(1024, 2_000_000 // max(len(small_tets), 1)))

        if tet_tree is not None:
            for start in range(0, n_skin, q_block):
                stop = min(n_skin, start + q_block)
                lists = tet_tree.query_ball_point(
                    pts[start:stop], r=search_r, p=np.inf
                )
                lens = np.fromiter(
                    (len(x) for x in lists), dtype=np.int64, count=len(lists)
                )
                total = int(lens.sum())
                if total == 0:
                    continue
                flat = np.fromiter(
                    (item for x in lists for item in x), dtype=np.int64, count=total
                )
                pi = np.repeat(np.arange(start, stop, dtype=np.int64), lens)
                ti = small_tets[flat]
                _eval_and_reduce_pairs(pi, ti)

        if len(large_tets) > 0:
            step = max(1, min(n_skin, 262_144 // len(large_tets)))
            for start in range(0, n_skin, step):
                stop = min(n_skin, start + step)
                idx_chunk = np.arange(start, stop, dtype=np.int64)
                pi = np.repeat(idx_chunk, len(large_tets))
                ti = np.tile(large_tets, len(idx_chunk))
                _eval_and_reduce_pairs(pi, ti)

        matched = best_tet_arr >= 0
        if np.any(matched):
            w_clamped = np.maximum(best_w_arr[matched], 0.0)
            w_clamped /= w_clamped.sum(axis=1, keepdims=True)
            skin_tets[matched] = tet_i[best_tet_arr[matched]]
            skin_weights[matched] = w_clamped.astype(np.float32)

        unmatched_arr = np.flatnonzero(~matched)
    else:
        unmatched_indices: list[int] = []
        for idx in range(n_skin):
            p = pts[idx]
            # Candidate tets whose AABB contains p (with tiny numerical pad).
            in_box = np.all(
                (p >= tet_min - aabb_pad) & (p <= tet_max + aabb_pad), axis=1
            )
            cand = np.flatnonzero(in_box)
            best_tet = -1
            best_w: np.ndarray | None = None
            if len(cand) > 0:
                rhs = p[None, :] - v0[cand]
                w123 = np.einsum("tij,tj->ti", inv_dm[cand], rhs)
                w0 = 1.0 - w123.sum(axis=1, keepdims=True)
                w_all = np.concatenate((w0, w123), axis=1)
                min_w = w_all.min(axis=1)
                best_local = int(np.argmax(min_w))
                if min_w[best_local] >= -bary_eps:
                    best_tet = int(cand[best_local])
                    w_clamped = np.maximum(w_all[best_local], 0.0)
                    best_w = w_clamped / w_clamped.sum()

            if best_tet >= 0 and best_w is not None:
                skin_tets[idx] = tet_i[best_tet]
                skin_weights[idx] = best_w.astype(np.float32)
            else:
                unmatched_indices.append(idx)
        unmatched_arr = np.asarray(unmatched_indices, dtype=np.int64)

    if len(unmatched_arr) > 0:
        # Extract boundary faces and owning tet index only when near-boundary snap is needed.
        all_faces = tet_i[:, [[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
        sorted_faces = np.sort(all_faces, axis=1)
        _, inverse, counts = np.unique(
            sorted_faces, axis=0, return_inverse=True, return_counts=True
        )
        boundary_mask = counts[inverse] == 1
        boundary_faces = all_faces[boundary_mask]
        boundary_tet_ids = np.repeat(np.arange(len(tet_i), dtype=np.int64), 4)[
            boundary_mask
        ]

        q_pts, tri_ids, _, dists = _query_closest_mesh_numpy(
            pts[unmatched_arr], tet_v, boundary_faces
        )
        for local_i, idx in enumerate(unmatched_arr.tolist()):
            dist = float(dists[local_i])
            if dist > float(tol):
                outside_records.append((int(masked_indices[idx]), dist))
                continue

            # Point is within tolerance of boundary: bind using closest boundary point q
            # so barycentric weights stay strictly in [0, 1] with zero extrapolation!
            q = q_pts[local_i]
            owner_tet = int(boundary_tet_ids[int(tri_ids[local_i])])
            w123 = inv_dm[owner_tet] @ (q - v0[owner_tet])
            w_raw = np.array(
                [1.0 - w123.sum(), w123[0], w123[1], w123[2]], dtype=np.float64
            )
            w_clamped = np.maximum(w_raw, 0.0)
            w_sum = float(w_clamped.sum())
            best_w = (
                w_clamped / w_sum
                if w_sum > 0.0
                else np.array([0.25, 0.25, 0.25, 0.25])
            )
            skin_tets[idx] = tet_i[owner_tet]
            skin_weights[idx] = best_w.astype(np.float32)

    if outside_records:
        max_vidx, max_dist = max(outside_records, key=lambda item: item[1])
        sample = ", ".join(
            f"v{vi} ({d * 1000:.3f} mm)" for vi, d in outside_records[:5]
        )
        raise ValueError(
            f"{len(outside_records)}/{n_skin} masked target vertex/vertices lie outside the "
            f"tetrahedral cage beyond tolerance {tol:g} m (max={max_dist * 1000:.3f} mm at "
            f"v{max_vidx}; sample: {sample}). Expand the soft-body cage to fully enclose "
            "all vertices with target_vgroup weight > 0."
        )

    return skin_tets, skin_weights


def apply_barycentric_skinning(
    tet_positions: np.ndarray,
    skin_tets: np.ndarray,
    skin_weights: np.ndarray,
) -> np.ndarray:
    """Evaluate skinned surface positions from tet vertices ``(V, 3)`` or ``(T, V, 3)``."""
    pos = np.asarray(tet_positions, dtype=np.float32)
    s_tets = np.asarray(skin_tets, dtype=np.int64)
    s_weights = np.asarray(skin_weights, dtype=np.float32)
    if pos.ndim == 2:
        return np.sum(pos[s_tets] * s_weights[..., None], axis=1, dtype=np.float32)
    if pos.ndim == 3:
        return np.sum(pos[:, s_tets, :] * s_weights[None, :, :, None], axis=2, dtype=np.float32)
    raise ValueError(f"tet_positions must have shape (V, 3) or (T, V, 3), got {pos.shape}")


def _compute_angle_weighted_pseudonormals(
    verts: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], np.ndarray]]:
    """Compute exact face normals, angle-weighted vertex pseudonormals, and edge pseudonormals.

    Implements Bærentzen & Aanæs (2005) angle-weighted pseudonormals so inside/outside
    signed distance on non-convex/curved meshes is exact even when the closest point lies
    on a mesh edge or vertex (where single-triangle face normals can give the wrong sign).
    """
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]

    e01 = v1 - v0
    e12 = v2 - v1
    e20 = v0 - v2

    raw_n = np.cross(e01, v2 - v0)
    n_len = np.linalg.norm(raw_n, axis=1, keepdims=True)
    face_normals = raw_n / np.maximum(n_len, 1e-30)

    # Interior corner angles at (v0, v1, v2)
    def _corner_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        na = np.linalg.norm(a, axis=1)
        nb = np.linalg.norm(b, axis=1)
        cos_t = np.einsum("ij,ij->i", a, b) / np.maximum(na * nb, 1e-30)
        return np.arccos(np.clip(cos_t, -1.0, 1.0))

    ang0 = _corner_angle(e01, -e20)
    ang1 = _corner_angle(e12, -e01)
    ang2 = _corner_angle(e20, -e12)

    vert_pn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vert_pn, faces[:, 0], face_normals * ang0[:, None])
    np.add.at(vert_pn, faces[:, 1], face_normals * ang1[:, None])
    np.add.at(vert_pn, faces[:, 2], face_normals * ang2[:, None])
    vp_len = np.linalg.norm(vert_pn, axis=1, keepdims=True)
    vert_pn = np.where(vp_len > 1e-30, vert_pn / np.maximum(vp_len, 1e-30), 0.0)

    edge_pn: dict[tuple[int, int], np.ndarray] = {}
    for fi in range(len(faces)):
        fn = face_normals[fi]
        i0, i1, i2 = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            key = (a, b) if a < b else (b, a)
            prev = edge_pn.get(key)
            if prev is None:
                edge_pn[key] = fn.copy()
            else:
                prev += fn
    for key, vec in edge_pn.items():
        ln = float(np.linalg.norm(vec))
        if ln > 1e-30:
            edge_pn[key] = vec / ln

    return face_normals, vert_pn, edge_pn


def compute_body_attachments(
    tet_verts: np.ndarray,
    pin_mask: np.ndarray,
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    min_normal_offset: float = 0.0035,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project pinned tet vertices onto nearest body triangles with P0-3 clearance.

    Local frame matches upstream ``nedo/scene.py:31-36`` exactly:
        ``first = normalize(v1 - v0)``
        ``normal = normalize(cross(first, v2 - v0))``
        ``basis = [first, cross(normal, first), normal]``
        ``target = sum(bary * tri) + basis @ local_offset``

    Uses angle-weighted pseudonormals (Bærentzen & Aanæs 2005) to determine exact
    inside/outside clearance even on curved or recessed proxy ribs where the closest
    point falls on an edge or vertex. Enforces signed clearance ``>= min_normal_offset``
    (default ``3.5 mm``, i.e. ``body_contact_radius 2.0 mm + 1.5 mm`` margin) to
    eliminate P0-3 constant contact-repulsion oscillation without falsely snapping
    exterior pins.
    """
    t_verts = np.asarray(tet_verts, dtype=np.float64)
    p_mask = np.asarray(pin_mask, dtype=bool)
    b_verts = np.asarray(body_verts, dtype=np.float64)
    b_faces = np.asarray(body_faces, dtype=np.int64)

    if t_verts.ndim != 2 or t_verts.shape[1] != 3:
        raise ValueError(f"tet_verts must have shape (V, 3), got {t_verts.shape}")
    if p_mask.ndim != 1 or len(p_mask) != len(t_verts):
        raise ValueError(f"pin_mask must have shape ({len(t_verts)},), got {p_mask.shape}")
    if b_verts.ndim != 2 or b_verts.shape[1] != 3 or len(b_verts) == 0:
        raise ValueError(f"body_verts must be non-empty (Nb, 3), got {b_verts.shape}")
    if b_faces.ndim != 2 or b_faces.shape[1] != 3 or len(b_faces) == 0:
        raise ValueError(f"body_faces must be non-empty (Fb, 3), got {b_faces.shape}")

    pinned_pts = t_verts[p_mask]
    n_pins = len(pinned_pts)
    if n_pins == 0:
        return (
            np.empty((0, 3), dtype=np.int64),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
        )

    # Filter degenerate body triangles so local basis (first, cross(n, first), n) is well-defined.
    v0 = b_verts[b_faces[:, 0]]
    v1 = b_verts[b_faces[:, 1]]
    v2 = b_verts[b_faces[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    e1_len = np.linalg.norm(e1, axis=1)
    cross_len = np.linalg.norm(np.cross(e1, e2), axis=1)
    valid = (e1_len > 1e-12) & (cross_len > 1e-12)
    if not np.any(valid):
        raise ValueError("body_faces contains no non-degenerate triangles for attachment")
    valid_faces = b_faces[valid]

    closest_pts, tri_ids, bary, dists = _query_closest_mesh_numpy(
        pinned_pts, b_verts, valid_faces
    )
    att_body_ids = valid_faces[tri_ids].astype(np.int64, copy=True)

    face_normals, vert_pn, edge_pn = _compute_angle_weighted_pseudonormals(b_verts, valid_faces)

    tris = b_verts[att_body_ids]  # (P, 3, 3)
    first = tris[:, 1] - tris[:, 0]
    first = first / np.linalg.norm(first, axis=-1, keepdims=True)
    normal = np.cross(first, tris[:, 2] - tris[:, 0])
    normal = normal / np.linalg.norm(normal, axis=-1, keepdims=True)
    second = np.cross(normal, first)

    # Compute exact angle-weighted pseudonormal at each closest point (vertex / edge / face)
    pseudo_n = face_normals[tri_ids].copy()
    bary_tol = 1e-5
    for i in range(n_pins):
        b0, b1, b2 = float(bary[i, 0]), float(bary[i, 1]), float(bary[i, 2])
        i0, i1, i2 = int(att_body_ids[i, 0]), int(att_body_ids[i, 1]), int(att_body_ids[i, 2])
        n_zero = int(b0 <= bary_tol) + int(b1 <= bary_tol) + int(b2 <= bary_tol)
        cand_pn: np.ndarray | None = None
        if n_zero >= 2:
            # Closest point is a triangle vertex
            vi = i0 if (b0 >= b1 and b0 >= b2) else (i1 if b1 >= b2 else i2)
            cand_pn = vert_pn[vi]
        elif n_zero == 1:
            # Closest point lies on an edge
            if b0 <= bary_tol:
                a, b = i1, i2
            elif b1 <= bary_tol:
                a, b = i0, i2
            else:
                a, b = i0, i1
            key = (a, b) if a < b else (b, a)
            cand_pn = edge_pn.get(key)
        if cand_pn is not None and float(np.linalg.norm(cand_pn)) > 1e-12:
            pseudo_n[i] = cand_pn

    delta = pinned_pts - closest_pts
    # Signed clearance along exact pseudonormal: positive outside, negative inside
    pn_dot = np.einsum("ij,ij->i", delta, pseudo_n)
    signed_dist = np.where(pn_dot >= 0.0, dists, -dists)

    # Enforce P0-3 clearance only when true signed clearance < min_normal_offset.
    # For already-clear exterior pins (signed_dist >= min_normal_offset), encode exact delta
    # into the triangle's local basis so rest-frame attachment reproduces pinned_pts with zero jump.
    needs_push = signed_dist < float(min_normal_offset)
    effective_delta = delta.copy()
    if np.any(needs_push):
        effective_delta[needs_push] = pseudo_n[needs_push] * float(min_normal_offset)

    off0 = np.einsum("ij,ij->i", effective_delta, first)
    off1 = np.einsum("ij,ij->i", effective_delta, second)
    off2 = np.einsum("ij,ij->i", effective_delta, normal)
    offsets = np.stack((off0, off1, off2), axis=-1)

    return (
        np.ascontiguousarray(att_body_ids, dtype=np.int64),
        np.ascontiguousarray(bary, dtype=np.float32),
        np.ascontiguousarray(offsets, dtype=np.float32),
    )


def evaluate_attachment_targets(
    body_verts: np.ndarray,
    attachment_body_ids: np.ndarray,
    attachment_barycentric: np.ndarray,
    attachment_offsets: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy equivalent of upstream ``nedo/scene.py:31-36`` ``attachment_targets``."""
    body = np.asarray(body_verts, dtype=np.float64)
    ids = np.asarray(attachment_body_ids, dtype=np.int64)
    bary = np.asarray(attachment_barycentric, dtype=np.float64)
    offsets = np.asarray(attachment_offsets, dtype=np.float64)
    if len(ids) == 0:
        return np.empty((0, 3), dtype=np.float32)

    tris = body[ids]  # (P, 3, 3)
    first = tris[:, 1] - tris[:, 0]
    first = first / np.linalg.norm(first, axis=-1, keepdims=True)
    normal = np.cross(first, tris[:, 2] - tris[:, 0])
    normal = normal / np.linalg.norm(normal, axis=-1, keepdims=True)
    second = np.cross(normal, first)
    basis = np.stack((first, second, normal), axis=-1)  # (P, 3, 3)
    base = np.sum(tris * bary[..., None], axis=1)
    shift = np.einsum("pij,pj->pi", basis, offsets)
    return np.ascontiguousarray(base + shift, dtype=np.float32)


def _lift_embedded_free_patch(
    vertices: np.ndarray, pins: np.ndarray, body: np.ndarray, faces: np.ndarray, offset: float
) -> np.ndarray:
    """Lift penetrating free rim patches on legacy cages, fading to zero at pins."""
    if offset <= 0.0 or pins.all():
        return vertices
    # Use the same closest-feature pseudonormal as the attachment solver.
    margin = min(0.0015, offset)
    att = compute_body_attachments(vertices, ~pins, body, faces, min_normal_offset=margin)
    free = vertices[~pins].astype(np.float64)
    delta = evaluate_attachment_targets(body, *att) - free
    mag = np.linalg.norm(delta, axis=1)
    if not np.any(mag > margin):
        return vertices
    seeds = mag > 1e-7
    direction = delta[seeds] / mag[seeds, None]
    anchors = vertices[pins]
    out = free.copy()
    for start in range(0, len(free), 256):
        pts = free[start:start+256]
        diff = pts[:, None] - free[seeds]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        weights = np.exp(-0.5 * d2 / 0.013**2) * mag[seeds]
        normal = weights @ direction
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        to_pin = np.linalg.norm(pts[:, None] - anchors, axis=2).min(axis=1)
        shift = weights.max(axis=1) * np.minimum(to_pin / 0.012, 1.0)
        out[start:start+256] += normal * shift[:, None]
    lifted = vertices.copy()
    lifted[~pins] = out
    return lifted


def _untangle_pin_snap(
    rest: np.ndarray, snapped: np.ndarray, tets: np.ndarray, pins: np.ndarray, floor: float
) -> tuple[np.ndarray, np.ndarray]:
    """Diffuse pin motion through three rings, then project local volume constraints."""
    x = rest.astype(np.float64)
    delta = snapped.astype(np.float64) - x
    a, b = np.nonzero(~np.eye(4, dtype=bool))
    src, dst = tets[:, a].ravel(), tets[:, b].ravel()
    weight = 1.0 / np.maximum(np.linalg.norm(x[src] - x[dst], axis=1), 1e-12)
    total = np.bincount(dst, weights=weight, minlength=len(x))
    free = ~pins & (total > 0)
    # A snap through the entire opposite wall is not a local rim defect.
    # Bound free motion by the shortest incident edge to avoid dragging
    # the whole skin through a thin slab.
    limit = np.full(len(x), np.inf)
    np.minimum.at(limit, dst, 0.5 / weight)
    for _ in range(3):
        accum = np.zeros_like(x)
        np.add.at(accum, dst, weight[:, None] * delta[src])
        delta[free] = accum[free] / total[free, None]
    x0 = x.copy()
    min_vol = np.maximum(0.15 * _signed_tet_volumes(x0, tets), 10.0 * floor)
    for _ in range(24):
        scale = np.minimum(1.0, limit / np.maximum(np.linalg.norm(delta, axis=1), 1e-15))
        x[free] = x0[free] + delta[free] * scale[free, None]
        x[pins] = snapped[pins]
        vols = _signed_tet_volumes(x, tets)
        bad = (vols < min_vol) & ~pins[tets].all(axis=1)
        if not bad.any():
            break
        ids = tets[bad]
        a, b, c = (x[ids[:, 1:]] - x[ids[:, :1]]).transpose(1, 0, 2)
        grad = np.stack((np.cross(b, c), np.cross(c, a), np.cross(a, b)), axis=1) / 6.0
        grad = np.concatenate((-grad.sum(axis=1, keepdims=True), grad), axis=1)
        grad[pins[ids]] = 0.0
        step = (min_vol[bad] - vols[bad]) / np.maximum((grad * grad).sum(axis=(1, 2)), 1e-30)
        delta = x - x0
        np.add.at(delta, ids, grad * step[:, None, None])

    # Four pins projected onto one proxy triangle can become coplanar.
    # Only remove manifold-safe boundary ears, never flip a folded cell.
    out = x.astype(np.float32)
    cleaned = _peel_boundary_slivers(
        out.astype(np.float64), tets, peel_dihedral_deg=4.0, min_volume_ratio=0.005
    )
    return out, cleaned


def _try_polish_interior_slivers(
    tet_verts: np.ndarray,
    tets: np.ndarray,
    tet_pin_mask: np.ndarray,
    *,
    min_dihedral_deg: float,
    max_radius_edge: float,
    boundary_limit: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Try interior smoothing and flips before bounded free-boundary polishing."""
    qa0 = check_tet_quality(
        tet_verts, tets, min_dihedral_deg=min_dihedral_deg, max_radius_edge=max_radius_edge
    )
    if qa0["passed"] and qa0["sliver_count"] == 0 and qa0["min_volume"] > 0.0:
        return tet_verts, tets, qa0
    if min_dihedral_deg > 15.0:
        return tet_verts, tets, qa0

    movable_hint = ~np.asarray(tet_pin_mask, dtype=bool)
    v_work = np.asarray(tet_verts, dtype=np.float64)
    t_work = np.asarray(tets, dtype=np.int64)
    tgt_dih = max(float(min_dihedral_deg) + 1.0, 4.0)
    tgt_re = min(float(max_radius_edge), 14.5)

    try:
        v_work = _smooth_interior_slivers(
            v_work,
            t_work,
            movable_hint,
            target_dihedral_deg=tgt_dih,
            max_radius_edge=tgt_re,
        )
        qa_mid = check_tet_quality(
            v_work.astype(np.float32),
            t_work,
            min_dihedral_deg=min_dihedral_deg,
            max_radius_edge=max_radius_edge,
        )
        if qa_mid["sliver_count"] > 0:
            t_work = _flip_interior_slivers(
                v_work,
                t_work,
                sliver_dihedral_deg=max(float(min_dihedral_deg) + 0.5, 2.5),
                max_radius_edge=tgt_re,
            )
            v_work = _smooth_interior_slivers(
                v_work,
                t_work,
                movable_hint,
                target_dihedral_deg=tgt_dih,
                max_radius_edge=tgt_re,
            )
        if boundary_limit > 0.0:
            # A short rim edge with only one exposed face cannot be peeled.
            # Restrict the last pass to free vertices of still-failing cells.
            _, angles, _, ratios = _tet_quality_arrays(v_work, t_work)
            bad = (angles < min_dihedral_deg) | (ratios > max_radius_edge)
            if bad.any():
                movable = np.zeros(len(v_work), dtype=bool)
                movable[t_work[bad]] = True
                v_work = _smooth_interior_slivers(
                    v_work, t_work, movable & movable_hint, target_dihedral_deg=tgt_dih,
                    max_radius_edge=tgt_re, max_sweeps=3, boundary_limit=boundary_limit,
                )
        v_cand = np.ascontiguousarray(v_work, dtype=np.float32)
        t_cand = np.ascontiguousarray(ensure_positive_tet_volumes(v_cand, t_work), dtype=np.int64)
        qa_new = check_tet_quality(
            v_cand, t_cand, min_dihedral_deg=min_dihedral_deg, max_radius_edge=max_radius_edge
        )
        if qa_new["min_volume"] > 0.0 and (
            qa_new["sliver_count"] < qa0["sliver_count"]
            or (
                qa_new["sliver_count"] == qa0["sliver_count"]
                and qa_new["min_dihedral_deg"] > qa0["min_dihedral_deg"] + 1e-4
            )
        ):
            return v_cand, t_cand, qa_new
    except Exception:
        pass
    return tet_verts, tets, qa0


def build_soft_body_tets(
    cage_verts: np.ndarray,
    cage_faces: np.ndarray,
    cage_pin_mask: np.ndarray,
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    target_verts: np.ndarray,
    target_vgroup_mask: np.ndarray,
    *,
    edge_length_r: float = 0.05,
    min_normal_offset: float = 0.0035,
    skin_tol: float | None = None,
    min_dihedral_deg: float = 2.0,
    max_radius_edge: float = 15.0,
    pin_match_tol: float = 1e-3,
    max_pin_snap: float = 0.005,
    strict_quality: bool = True,
    backend: str = "auto",
) -> TetBuildResult:
    """End-to-end soft-body tet builder: mesh -> orient -> pin -> snap -> QA -> skin."""
    cage_v = np.asarray(cage_verts, dtype=np.float64)
    cage_pin = np.asarray(cage_pin_mask, dtype=bool)
    if cage_pin.ndim != 1 or len(cage_pin) != len(cage_v):
        raise ValueError(
            f"cage_pin_mask must have shape ({len(cage_v)},), got {cage_pin.shape}"
        )
    if max_pin_snap < 0.0 or not np.isfinite(max_pin_snap):
        raise ValueError(f"max_pin_snap must be finite and >= 0, got {max_pin_snap}")
    if pin_match_tol < 0.0 or not np.isfinite(pin_match_tol):
        raise ValueError(f"pin_match_tol must be finite and >= 0, got {pin_match_tol}")

    def _run_attempt(
        req_backend: str, req_edge_r: float
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[str, Any],
        str,
    ]:
        tv, t_idx, u_backend = _tetrahedralize_cage_with_backend(
            cage_v, cage_faces, edge_length_r=req_edge_r, backend=req_backend
        )
        b_faces = extract_tet_boundary_faces(t_idx)

        # Transfer cage pin_mask onto generated tet vertices (handles remeshed tet verts too).
        t_pin = np.zeros(len(tv), dtype=bool)
        pinned_cage_pts = cage_v[cage_pin]
        if len(pinned_cage_pts) > 0:
            tol2 = float(pin_match_tol) ** 2
            tv64 = tv.astype(np.float64)
            chunk = max(1, 65536 // max(len(pinned_cage_pts), 1))
            for start in range(0, len(tv64), chunk):
                sub = tv64[start : start + chunk]
                diff = sub[:, None, :] - pinned_cage_pts[None, :, :]
                d2 = np.einsum("ijk,ijk->ij", diff, diff)
                t_pin[start : start + chunk] = d2.min(axis=1) <= tol2

            # Also catch remeshed boundary vertices lying on all-pinned cage triangles.
            cage_f = np.asarray(cage_faces, dtype=np.int64)
            pinned_face_mask = np.all(cage_pin[cage_f], axis=1)
            if np.any(pinned_face_mask) and len(b_faces) > 0:
                pinned_cage_faces = cage_f[pinned_face_mask]
                b_vert_ids = np.unique(b_faces.ravel())
                unpinned_b = b_vert_ids[~t_pin[b_vert_ids]]
                if len(unpinned_b) > 0:
                    _, _, _, dists = _query_closest_mesh_numpy(
                        tv64[unpinned_b], cage_v, pinned_cage_faces
                    )
                    t_pin[unpinned_b[dists <= float(pin_match_tol)]] = True

        if bool(cage_pin.any()) and not bool(t_pin.any()):
            raise ValueError(
                f"cage_pin_mask has {int(cage_pin.sum())} pinned cage vertices, but 0 generated "
                f"tet vertices matched within pin_match_tol={pin_match_tol:g} m. Increase "
                "pin_match_tol or verify the cage pin vertex group."
            )

        a_ids, a_bary, a_off = compute_body_attachments(
            tv,
            t_pin,
            body_verts,
            body_faces,
            min_normal_offset=min_normal_offset,
        )

        # P1: Align rest pinned tet vertices with P0-3 clamped frame-0 attachment targets
        # BEFORE barycentric skinning so frame-0 starts with zero rest-pin jump.
        max_jump = 0.0
        peeled_pins = 0
        if bool(t_pin.any()):
            targets0 = evaluate_attachment_targets(body_verts, a_ids, a_bary, a_off)
            jumps = np.linalg.norm(
                targets0.astype(np.float64) - tv[t_pin].astype(np.float64),
                axis=1,
            )
            max_jump = float(jumps.max())
            if max_jump > float(max_pin_snap):
                raise ValueError(
                    f"P0-3 pin clearance snap exceeds max_pin_snap={max_pin_snap * 1000:.2f} mm "
                    f"(max jump={max_jump * 1000:.2f} mm across {int(t_pin.sum())} "
                    f"pinned tet vertices). Recess the proxy collider behind the entire soft-body "
                    f"cage footprint so pinned cage vertices sit >= {min_normal_offset * 1000:.2f} mm "
                    "outside the collider at rest."
                )
            if max_jump > 1e-7:
                snapped = tv.copy()
                snapped[t_pin] = targets0.astype(np.float32)
                snapped_f64 = snapped.astype(np.float64)
                used_verts = snapped_f64[np.unique(t_idx.ravel())]
                diag = float(np.linalg.norm(used_verts.max(axis=0) - used_verts.min(axis=0)))
                vol_floor = max(float(np.finfo(np.float32).tiny), 1e-12 * (diag**3))
                post_vols = _signed_tet_volumes(snapped_f64, t_idx)
                invalid_mask = ~(np.isfinite(post_vols) & (post_vols > vol_floor))
                if np.any(invalid_mask):
                    snapped, t_idx = _untangle_pin_snap(tv, snapped, t_idx, t_pin, vol_floor)
                    snapped = _lift_embedded_free_patch(
                        snapped, t_pin, body_verts, body_faces, min_normal_offset
                    )
                    post_vols = _signed_tet_volumes(snapped.astype(np.float64), t_idx)
                    invalid_mask = ~(np.isfinite(post_vols) & (post_vols > vol_floor))
                if np.any(invalid_mask):
                    inverted = int(invalid_mask.sum())
                    raise ValueError(
                        f"P0-3 pin clearance snap inverts {inverted} tetrahedra "
                        f"(max jump={max_jump * 1000:.2f} mm, min volume={float(post_vols.min()):.3e}); "
                        "thicken the cage near pins or recess the proxy collider further."
                    )
                # An ear with three exterior faces can retire its tip. Compact
                # the attachment arrays in exactly the same order as the mesh.
                used = np.zeros(len(snapped), dtype=bool)
                used[t_idx] = True
                if not used.all():
                    keep = used[t_pin]
                    peeled_pins = int((~keep).sum())
                    if not keep.any():
                        raise ValueError("P0-3 repair would remove every pin")
                    a_ids, a_bary, a_off = a_ids[keep], a_bary[keep], a_off[keep]
                    targets0 = targets0[keep]
                    snapped, t_idx, t_pin = _compact_tet_mesh(snapped, t_idx, t_pin)
                tv = snapped

        tv, t_idx, qa = _try_polish_interior_slivers(
            tv,
            t_idx,
            t_pin,
            min_dihedral_deg=min_dihedral_deg,
            max_radius_edge=max_radius_edge,
            boundary_limit=0.0002 if u_backend in ("scipy", "numpy") else 0.0,
        )
        if max_jump > 1e-7:
            if not np.array_equal(tv[t_pin], targets0.astype(np.float32)):
                raise ValueError("P0-3 untangling changed pin targets")
            post_vols = _signed_tet_volumes(tv.astype(np.float64), t_idx)
            if not np.all(np.isfinite(post_vols) & (post_vols > vol_floor)):
                raise ValueError("P0-3 post-polish volume check failed")
            b_faces = extract_tet_boundary_faces(t_idx)
        qa["peeled_pin_tips"] = peeled_pins
        qa["num_pinned"] = int(t_pin.sum())
        qa["max_pin_jump_mm"] = float(max_jump * 1000.0)
        qa["backend"] = u_backend
        return tv, t_idx, b_faces, t_pin, a_ids, a_bary, a_off, qa, u_backend

    (
        tet_verts,
        tets,
        boundary_faces,
        tet_pin_mask,
        att_body_ids,
        att_bary,
        att_offsets,
        quality_stats,
        used_backend,
    ) = _run_attempt(backend, float(edge_length_r))

    def _qa_failed(qa: dict[str, Any]) -> bool:
        return (
            not qa["passed"]
            or qa["sliver_count"] > 0
            or qa["min_volume"] <= 0.0
        )

    # Remeshing backends (e.g. multi-threaded fTetWild/wildmeshing) can occasionally emit
    # 1-2 borderline corner slivers (<2 deg). Under backend="auto" with strict_quality=True,
    # automatically retry with a slightly finer edge length and then deterministic scipy
    # Delaunay before aborting the job.
    if (
        strict_quality
        and _qa_failed(quality_stats)
        and backend == "auto"
        and used_backend in {"wildmeshing", "pytetwild"}
        and min_dihedral_deg <= 15.0
    ):
        retry_plan = [
            (used_backend, float(edge_length_r) * 0.80),
            ("scipy", float(edge_length_r)),
        ]
        for retry_backend, retry_r in retry_plan:
            warnings.warn(
                f"Tetrahedralizer backend {used_backend!r} left "
                f"sliver_count={quality_stats['sliver_count']} "
                f"(min_dihedral_deg={quality_stats['min_dihedral_deg']:.3f}); "
                f"retrying with backend={retry_backend!r}, edge_length_r={retry_r:.4g}.",
                RuntimeWarning,
                stacklevel=2,
            )
            try:
                cand = _run_attempt(retry_backend, retry_r)
            except Exception:
                continue
            cand_qa = cand[7]
            if not _qa_failed(cand_qa) or (
                cand_qa["sliver_count"] < quality_stats["sliver_count"]
                or (
                    cand_qa["sliver_count"] == quality_stats["sliver_count"]
                    and cand_qa["min_dihedral_deg"] > quality_stats["min_dihedral_deg"]
                )
            ):
                (
                    tet_verts,
                    tets,
                    boundary_faces,
                    tet_pin_mask,
                    att_body_ids,
                    att_bary,
                    att_offsets,
                    quality_stats,
                    used_backend,
                ) = cand
            if not _qa_failed(quality_stats):
                break

    if strict_quality and _qa_failed(quality_stats):
        raise ValueError(
            f"Tetrahedral mesh failed quality gate (backend={used_backend}): "
            f"sliver_count={quality_stats['sliver_count']}, "
            f"min_dihedral_deg={quality_stats['min_dihedral_deg']:.3f} (< {min_dihedral_deg}), "
            f"max_radius_edge={quality_stats['max_radius_edge']:.2f} (> {max_radius_edge}), "
            f"min_volume={quality_stats['min_volume']:.3e}. Refine cage thickness/shape "
            "or pass strict_quality=False to override."
        )

    if skin_tol is None:
        cage_diag = float(np.linalg.norm(cage_v.max(axis=0) - cage_v.min(axis=0)))
        if used_backend in {"wildmeshing", "pytetwild"}:
            eff_skin_tol = max(1e-4, 2e-3 * cage_diag)
        else:
            # Boundary sliver peeling / bounded smoothing on scipy meshes can indent
            # the free tet boundary locally relative to the input cage surface; measure
            # the exact free-surface shift so enclosed skin vertices never falsely fail
            # while pure pin-snap tests keep the strict 0.1 mm tolerance.
            eff_skin_tol = 1e-4
            free_cage_v = cage_v[~cage_pin]
            if len(boundary_faces) > 0 and len(free_cage_v) > 0:
                _, _, _, cage_shift = _query_closest_mesh_numpy(
                    free_cage_v, tet_verts.astype(np.float64), boundary_faces
                )
                max_shift = float(cage_shift.max()) if len(cage_shift) > 0 else 0.0
                if max_shift > 1e-5:
                    eff_skin_tol = max(1e-4, min(0.0015, max_shift + 1e-4))
    else:
        eff_skin_tol = float(skin_tol)
    quality_stats["skin_tol"] = eff_skin_tol

    skin_tets, skin_weights = compute_barycentric_skinning(
        target_verts, tet_verts, tets, target_vgroup_mask, tol=eff_skin_tol
    )

    return TetBuildResult(
        vertices=tet_verts,
        tets=tets,
        boundary_faces=boundary_faces,
        pin_mask=tet_pin_mask,
        attachment_body_ids=att_body_ids,
        attachment_barycentric=att_bary,
        attachment_offsets=att_offsets,
        skin_tets=skin_tets,
        skin_weights=skin_weights,
        quality_stats=quality_stats,
    )
