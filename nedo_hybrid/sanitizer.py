"""Cloth & body mesh sanitization, pre-flight checks, and lossless frame restoration.

Handles real-world MMD / Blender meshes safely for NeDO:
- Welds duplicate vertices within ``weld_eps`` using exact 27-cell spatial hashing.
- Drops zero-area / degenerate / duplicate triangles (preventing upstream
  ``ModelBuilder`` ``area <= 1e-12`` failures and degenerate hinge normals).
- Detects non-manifold edges (``len(adj_faces) > 2``) and either splits extra
  incident faces into clean manifold sheets or raises an actionable error.
- Preserves exact ``sim_to_orig`` and ``orig_to_sim`` maps so simulated frames
  reconstruct ``(T, N_orig, 3)`` losslessly for Blender ``MESH_CACHE`` (.pc2).
- Checks character Z height in ``[1.2, 2.2]`` m (catching MMD 0.08 vs 1.0 scale
  bugs) and rest-pose cloth-to-body clearance / penetration.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class SanitizeResult:
    """Sanitized manifold cloth mesh and bidirectional vertex index maps."""

    vertices: np.ndarray  # (M, 3) float32
    faces: np.ndarray  # (F, 3) int32
    sim_to_orig: np.ndarray  # (N_orig,) int32 -> sim vertex index (or -1 if orphaned)
    orig_to_sim: np.ndarray  # (M,) int32 -> representative original vertex index
    dropped_degenerate_faces: int
    non_manifold_edges: int
    duplicate_verts_welded: int
    warnings: list[str] = field(default_factory=list)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb


_FORWARD_NEIGHBOR_OFFSETS: tuple[tuple[int, int, int], ...] = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if (dx, dy, dz) > (0, 0, 0)
)


def _weld_vertices(verts: np.ndarray, weld_eps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Weld vertices within ``weld_eps`` Euclidean distance.

    Returns ``(welded_verts, orig_to_welded, welded_rep_orig, welded_count)``.
    """
    n_orig = len(verts)
    if n_orig == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            0,
        )

    if weld_eps < 0.0:
        raise ValueError(f"weld_eps must be >= 0, got {weld_eps}")

    if weld_eps == 0.0:
        # Exact bit-identical deduplication preserving first occurrence order.
        _, first_idx, inv = np.unique(verts, axis=0, return_index=True, return_inverse=True)
        order = np.argsort(first_idx)
        inv_order = np.empty_like(order)
        inv_order[order] = np.arange(len(order))
        rep_orig = first_idx[order].astype(np.int32)
        orig_to_welded = inv_order[inv].astype(np.int32)
        welded_verts = verts[rep_orig].copy()
        return welded_verts, orig_to_welded, rep_orig, int(n_orig - len(rep_orig))

    uf = _UnionFind(n_orig)
    eps2 = float(weld_eps) ** 2

    cells = np.floor(verts / weld_eps).astype(np.int64)
    grid: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for idx, key in enumerate(map(tuple, cells.tolist())):
        grid[key].append(idx)

    for key, idxs in grid.items():
        if len(idxs) > 1:
            pts = verts[idxs]
            diff = pts[:, None, :] - pts[None, :, :]
            dist2 = np.einsum("ijk,ijk->ij", diff, diff)
            rows, cols = np.nonzero(np.triu(dist2 <= eps2, k=1))
            for r, c in zip(rows.tolist(), cols.tolist()):
                uf.union(idxs[r], idxs[c])

        cx, cy, cz = key
        pts_a = verts[idxs]
        for dx, dy, dz in _FORWARD_NEIGHBOR_OFFSETS:
            nbr = grid.get((cx + dx, cy + dy, cz + dz))
            if nbr is None:
                continue
            pts_b = verts[nbr]
            diff = pts_a[:, None, :] - pts_b[None, :, :]
            dist2 = np.einsum("ijk,ijk->ij", diff, diff)
            rows, cols = np.nonzero(dist2 <= eps2)
            for r, c in zip(rows.tolist(), cols.tolist()):
                uf.union(idxs[r], nbr[c])

    root_to_new: dict[int, int] = {}
    orig_to_welded = np.empty(n_orig, dtype=np.int32)
    groups: list[list[int]] = []
    for i in range(n_orig):
        root = uf.find(i)
        new_id = root_to_new.get(root)
        if new_id is None:
            new_id = len(groups)
            root_to_new[root] = new_id
            groups.append([i])
        else:
            groups[new_id].append(i)
        orig_to_welded[i] = new_id

    n_welded = len(groups)
    welded_verts = np.empty((n_welded, 3), dtype=np.float64)
    rep_orig = np.empty(n_welded, dtype=np.int32)
    for new_id, members in enumerate(groups):
        rep_orig[new_id] = members[0]
        if len(members) == 1:
            welded_verts[new_id] = verts[members[0]]
        else:
            welded_verts[new_id] = verts[members].mean(axis=0)

    return welded_verts, orig_to_welded, rep_orig, int(n_orig - n_welded)


def _edge_adjacency(faces: np.ndarray) -> dict[tuple[int, int], list[int]]:
    adj: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(faces.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            adj[key].append(fi)
    return adj


def sanitize_cloth_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    weld_eps: float = 1e-6,
    min_area: float = 1e-12,
    *,
    on_non_manifold: str = "split",
    protected_vertices: np.ndarray | None = None,
) -> SanitizeResult:
    """Clean a triangle cloth mesh for NeDO while preserving exact ``sim_to_orig`` maps.

    Steps:
    1. Weld duplicate vertices within ``weld_eps``.
    2. Drop degenerate triangles (repeated vertex index, ``area <= min_area``, or
       exact duplicate vertex-triple faces).
    3. Detect non-manifold edges (``len(adj_faces) > 2``). When
       ``on_non_manifold == "split"`` (default), split extra incident faces onto
       duplicated seam vertices so every edge has ``<= 2`` incident faces; when
       ``"raise"``, raise ``ValueError`` with an actionable report.
    4. Compact unused vertices and build exact ``sim_to_orig (N_orig,)`` and
       ``orig_to_sim (M,)`` index arrays.
    """
    if on_non_manifold not in {"split", "raise"}:
        raise ValueError(
            f"on_non_manifold must be 'split' or 'raise', got {on_non_manifold!r}"
        )

    verts_in = np.asarray(vertices, dtype=np.float64)
    if verts_in.ndim != 2 or verts_in.shape[1] != 3:
        raise ValueError(f"vertices must have shape (N, 3), got {verts_in.shape}")
    if not np.isfinite(verts_in).all():
        raise ValueError("vertices contain NaN or Inf values")

    faces_in = np.asarray(faces, dtype=np.int64)
    if faces_in.ndim != 2 or faces_in.shape[1] != 3:
        raise ValueError(f"faces must have shape (F, 3), got {faces_in.shape}")
    n_orig = len(verts_in)
    if len(faces_in) > 0:
        if int(faces_in.min()) < 0 or int(faces_in.max()) >= n_orig:
            raise ValueError(
                f"faces contain out-of-range vertex index for N={n_orig}: "
                f"min={int(faces_in.min())}, max={int(faces_in.max())}"
            )

    warnings: list[str] = []

    # Split seam endpoints must remain distinct even if exactly coincident. Weld
    # all unrelated duplicates as usual and keep the original vertex mapping.
    if protected_vertices is None:
        welded_verts, orig_to_welded, welded_rep_orig, dup_welded = _weld_vertices(
            verts_in, float(weld_eps)
        )
    else:
        protected = np.asarray(protected_vertices, dtype=bool)
        if protected.shape != (n_orig,):
            raise ValueError("protected_vertices must have one entry per original vertex")
        free = np.flatnonzero(~protected)
        separate = np.flatnonzero(protected)
        welded, inverse, reps, dup_welded = _weld_vertices(verts_in[free], float(weld_eps))
        welded_verts = np.concatenate((welded, verts_in[separate]))
        welded_rep_orig = np.concatenate((free[reps], separate)).astype(np.int32)
        orig_to_welded = np.empty(n_orig, dtype=np.int32)
        orig_to_welded[free] = inverse
        orig_to_welded[separate] = len(welded) + np.arange(len(separate))
    if dup_welded > 0:
        warnings.append(
            f"Welded {dup_welded} duplicate vertices within weld_eps={weld_eps:g} m."
        )

    # Step 2: Remap faces & drop degenerate / duplicate triangles.
    remapped_faces = orig_to_welded[faces_in] if len(faces_in) > 0 else faces_in.copy()
    dropped_degen = 0
    kept_faces_list: list[tuple[int, int, int]] = []
    seen_triples: set[tuple[int, int, int]] = set()
    dup_face_count = 0

    if len(remapped_faces) > 0:
        v0 = welded_verts[remapped_faces[:, 0]]
        v1 = welded_verts[remapped_faces[:, 1]]
        v2 = welded_verts[remapped_faces[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

        for idx, (a, b, c) in enumerate(remapped_faces.tolist()):
            if a == b or b == c or a == c or areas[idx] <= min_area:
                dropped_degen += 1
                continue
            triple = tuple(sorted((a, b, c)))
            if triple in seen_triples:
                dropped_degen += 1
                dup_face_count += 1
                continue
            seen_triples.add(triple)
            kept_faces_list.append((a, b, c))

    if dropped_degen > 0:
        detail = (
            f" (including {dup_face_count} duplicate overlapping triangles)"
            if dup_face_count > 0
            else ""
        )
        warnings.append(
            f"Dropped {dropped_degen} degenerate/zero-area triangles (min_area={min_area:g}){detail}."
        )

    if len(kept_faces_list) == 0:
        raise ValueError(
            "Cloth mesh has no valid non-degenerate faces remaining after sanitization"
        )

    sim_verts = welded_verts.tolist()
    sim_rep_orig = welded_rep_orig.tolist()
    sim_faces = np.array(kept_faces_list, dtype=np.int32)

    # Step 3: Detect (and split or reject) non-manifold edges.
    adj = _edge_adjacency(sim_faces)
    nm_edges = {edge: flist for edge, flist in adj.items() if len(flist) > 2}
    initial_nm_count = len(nm_edges)

    if initial_nm_count > 0:
        sample_edges = list(nm_edges.items())[:5]
        sample_str = ", ".join(f"{e} ({len(fl)} faces)" for e, fl in sample_edges)
        if on_non_manifold == "raise":
            raise ValueError(
                f"Detected {initial_nm_count} non-manifold cloth edge(s) with >2 incident faces "
                f"(e.g. {sample_str}). Separate T-junctions, inner linings, or solid thickness "
                f"before simulation, or call sanitize_cloth_mesh(..., on_non_manifold='split')."
            )

        # Iteratively detach extra faces (>2) along non-manifold edges onto fresh vertices.
        max_passes = max(4, len(sim_faces))
        for _ in range(max_passes):
            adj = _edge_adjacency(sim_faces)
            nm_edges = {edge: flist for edge, flist in adj.items() if len(flist) > 2}
            if not nm_edges:
                break
            for (u, v), flist in nm_edges.items():
                # Keep the first 2 incident faces as a manifold hinge; detach extra faces.
                for extra_fi in flist[2:]:
                    tri = sim_faces[extra_fi]
                    if u not in tri or v not in tri:
                        continue
                    u_new = len(sim_verts)
                    sim_verts.append(list(sim_verts[u]))
                    sim_rep_orig.append(sim_rep_orig[u])

                    v_new = len(sim_verts)
                    sim_verts.append(list(sim_verts[v]))
                    sim_rep_orig.append(sim_rep_orig[v])

                    for c_idx in range(3):
                        if tri[c_idx] == u:
                            tri[c_idx] = u_new
                        elif tri[c_idx] == v:
                            tri[c_idx] = v_new
        else:
            adj_check = _edge_adjacency(sim_faces)
            remaining_nm = sum(1 for fl in adj_check.values() if len(fl) > 2)
            if remaining_nm > 0:
                raise ValueError(
                    f"Failed to resolve {remaining_nm} non-manifold edges after splitting"
                )

        warnings.append(
            f"Detected and split {initial_nm_count} non-manifold edge(s) (e.g. {sample_str}) "
            f"so every cloth edge belongs to <=2 triangles."
        )

    # Step 4: Compact unused vertices and build exact sim_to_orig / orig_to_sim maps.
    used_sim_ids = np.unique(sim_faces.ravel())
    old_to_compact = np.full(len(sim_verts), -1, dtype=np.int32)
    old_to_compact[used_sim_ids] = np.arange(len(used_sim_ids), dtype=np.int32)

    compact_verts = np.asarray(sim_verts, dtype=np.float32)[used_sim_ids]
    compact_faces = old_to_compact[sim_faces].astype(np.int32)
    orig_to_sim = np.asarray(sim_rep_orig, dtype=np.int32)[used_sim_ids]
    sim_to_orig = old_to_compact[orig_to_welded].astype(np.int32)

    orphaned = int(np.sum(sim_to_orig < 0))
    if orphaned > 0:
        warnings.append(
            f"{orphaned} original cloth vertex/vertices became unreferenced after dropping "
            f"degenerate faces (sim_to_orig == -1); provide fallback_orig_frames when restoring."
        )

    return SanitizeResult(
        vertices=np.ascontiguousarray(compact_verts, dtype=np.float32),
        faces=np.ascontiguousarray(compact_faces, dtype=np.int32),
        sim_to_orig=np.ascontiguousarray(sim_to_orig, dtype=np.int32),
        orig_to_sim=np.ascontiguousarray(orig_to_sim, dtype=np.int32),
        dropped_degenerate_faces=int(dropped_degen),
        non_manifold_edges=int(initial_nm_count),
        duplicate_verts_welded=int(dup_welded),
        warnings=warnings,
    )


def restore_orig_cloth_frames(
    sim_frames: np.ndarray,
    sim_to_orig: np.ndarray,
    fallback_orig_frames: np.ndarray | None = None,
) -> np.ndarray:
    """Reconstruct ``(T, N_orig, 3)`` frames from sanitized ``(T, M, 3)`` simulation frames.

    For any original vertex orphaned by degenerate-face removal (``sim_to_orig == -1``),
    coordinates are copied from ``fallback_orig_frames``.
    """
    sim = np.asarray(sim_frames, dtype=np.float32)
    if sim.ndim != 3 or sim.shape[2] != 3:
        raise ValueError(f"sim_frames must have shape (T, M, 3), got {sim.shape}")
    mapping = np.asarray(sim_to_orig, dtype=np.int64)
    if mapping.ndim != 1:
        raise ValueError(f"sim_to_orig must be 1-D (N_orig,), got {mapping.shape}")

    t_frames, m_verts, _ = sim.shape
    n_orig = len(mapping)
    valid_mask = mapping >= 0
    if np.any(valid_mask):
        max_idx = int(mapping[valid_mask].max())
        if max_idx >= m_verts:
            raise ValueError(
                f"sim_to_orig index {max_idx} out of bounds for sim_frames M={m_verts}"
            )

    orphan_mask = ~valid_mask
    out = np.empty((t_frames, n_orig, 3), dtype=np.float32)
    if np.any(valid_mask):
        out[:, valid_mask, :] = sim[:, mapping[valid_mask], :]

    if np.any(orphan_mask):
        if fallback_orig_frames is None:
            raise ValueError(
                f"{int(orphan_mask.sum())} original vertices have sim_to_orig == -1; "
                "pass fallback_orig_frames to restore orphaned vertices losslessly."
            )
        fb = np.asarray(fallback_orig_frames, dtype=np.float32)
        if fb.shape != (t_frames, n_orig, 3):
            raise ValueError(
                f"fallback_orig_frames must have shape {(t_frames, n_orig, 3)}, got {fb.shape}"
            )
        out[:, orphan_mask, :] = fb[:, orphan_mask, :]

    return out


def check_character_height(body_verts_bl: np.ndarray) -> tuple[bool, float, str]:
    """Check character height along Blender Z axis is within ``[1.2, 2.2]`` meters.

    Catches common MMD ``mmd_tools`` scale-factor mistakes (``1.0`` vs ``0.08``).
    """
    verts = np.asarray(body_verts_bl, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0:
        raise ValueError(f"body_verts_bl must be non-empty (N, 3), got {verts.shape}")
    if not np.isfinite(verts).all():
        raise ValueError("body_verts_bl contains NaN or Inf values")

    height = float(verts[:, 2].max() - verts[:, 2].min())
    if 1.2 <= height <= 2.2:
        return True, height, f"OK: character Z-height is {height:.3f} m (within 1.2–2.2 m)."
    if height > 10.0:
        return (
            False,
            height,
            f"ERROR: character Z-height is {height:.2f} m (expected 1.2–2.2 m). "
            "Likely MMD mmd_tools import scale=1.0 instead of 0.08 (~12.5x too large).",
        )
    if height < 0.3:
        return (
            False,
            height,
            f"ERROR: character Z-height is {height:.4f} m (expected 1.2–2.2 m). "
            "Likely double-scaled (0.08x applied twice) or millimeter/centimeter unit mismatch.",
        )
    return (
        False,
        height,
        f"ERROR: character Z-height is {height:.3f} m, outside recommended human range [1.2, 2.2] m.",
    )


def _closest_point_on_triangles_single(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closest points from one point (3,) or paired points (K, 3) to triangles (K, 3)."""
    k = len(a)
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    vc = d1 * d4 - d3 * d2

    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    u = np.zeros(k, dtype=np.float64)
    v = np.zeros(k, dtype=np.float64)
    w = np.zeros(k, dtype=np.float64)
    rem = np.ones(k, dtype=bool)

    m = rem & (d1 <= 0.0) & (d2 <= 0.0)
    u[m] = 1.0
    rem &= ~m

    m = rem & (d3 >= 0.0) & (d4 <= d3)
    v[m] = 1.0
    rem &= ~m

    m = rem & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m):
        denom = d1[m] - d3[m]
        safe = np.where(denom > 0.0, denom, 1.0)
        t = np.where(denom > 0.0, d1[m] / safe, 0.0)
        u[m] = 1.0 - t
        v[m] = t
    rem &= ~m

    m = rem & (d6 >= 0.0) & (d5 <= d6)
    w[m] = 1.0
    rem &= ~m

    m = rem & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m):
        denom = d2[m] - d6[m]
        safe = np.where(denom > 0.0, denom, 1.0)
        t = np.where(denom > 0.0, d2[m] / safe, 0.0)
        u[m] = 1.0 - t
        w[m] = t
    rem &= ~m

    m = rem & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m):
        num = d4[m] - d3[m]
        denom = num + (d5[m] - d6[m])
        safe = np.where(denom > 0.0, denom, 1.0)
        t = np.where(denom > 0.0, num / safe, 0.0)
        v[m] = 1.0 - t
        w[m] = t
    rem &= ~m

    if np.any(rem):
        denom = va[rem] + vb[rem] + vc[rem]
        safe = np.where(denom > 0.0, denom, 1.0)
        vv = np.where(denom > 0.0, vb[rem] / safe, 0.0)
        ww = np.where(denom > 0.0, vc[rem] / safe, 0.0)
        u[rem] = 1.0 - vv - ww
        v[rem] = vv
        w[rem] = ww

    closest = u[:, None] * a + v[:, None] * b + w[:, None] * c
    diff = p - closest
    dist2 = np.einsum("ij,ij->i", diff, diff)
    bary = np.stack((u, v, w), axis=-1)
    return closest, bary, dist2


_WINDING_BVH_PAIR_THRESHOLD = 50_000
_WINDING_BVH_MIN_TRIS = 32
_WINDING_EXACT_PAIR_CHUNK = 131_072


def _solid_angle_exact_pairs(
    q: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> np.ndarray:
    """Exact Van Oosterom & Strackee solid angle sum for (Q, 3) points vs (F, 3) triangles."""
    va = a[None, :, :] - q[:, None, :]
    vb = b[None, :, :] - q[:, None, :]
    vc = c[None, :, :] - q[:, None, :]

    la = np.linalg.norm(va, axis=-1)
    lb = np.linalg.norm(vb, axis=-1)
    lc = np.linalg.norm(vc, axis=-1)

    num = np.einsum("qfi,qfi->qf", va, np.cross(vb, vc))
    den = (
        la * lb * lc
        + np.einsum("qfi,qfi->qf", va, vb) * lc
        + np.einsum("qfi,qfi->qf", vb, vc) * la
        + np.einsum("qfi,qfi->qf", vc, va) * lb
    )
    return 2.0 * np.arctan2(num, den).sum(axis=1)


def _solid_angle_winding_bruteforce(
    points: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> np.ndarray:
    """Compute exact 3D generalized winding number (Van Oosterom & Strackee 1983)."""
    pts = np.asarray(points, dtype=np.float64)
    n_pts = len(pts)
    winding = np.zeros(n_pts, dtype=np.float64)
    n_tris = len(a)
    if n_pts == 0 or n_tris == 0:
        return winding

    # Adaptive chunk size to keep peak temporary memory <= ~16 MiB.
    chunk = max(1, min(n_pts, _WINDING_EXACT_PAIR_CHUNK // max(n_tris, 1)))
    for start in range(0, n_pts, chunk):
        winding[start : start + chunk] = _solid_angle_exact_pairs(
            pts[start : start + chunk], a, b, c
        )
    return winding


class WindingBVH:
    """Pure-NumPy hierarchical multipole AABB-BVH for O(Q log F) winding queries.

    Uses Barill et al. (2018) 2nd-order far-field solid-angle expansion (area-weighted
    dipole + exact 1st- and 2nd-order surface moments) for well-separated nodes
    (``dist > beta * r``) and exact Van Oosterom & Strackee solid angles at leaf nodes.
    Supports O(F) bottom-up ``refit`` when triangle vertices deform with fixed topology.
    """

    __slots__ = (
        "leaf_size",
        "beta",
        "n_tris",
        "order",
        "a",
        "b",
        "c",
        "left",
        "right",
        "leaf_start",
        "leaf_end",
        "node_min",
        "node_max",
        "node_center",
        "node_radius",
        "node_r2",
        "node_area",
        "node_dipole",
        "node_quad",
        "node_quad_trace",
        "node_q6",
        "node_h_vec",
        "node_h10",
    )

    def __init__(
        self,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        *,
        leaf_size: int = 16,
        beta: float = 3.0,
    ) -> None:
        a_arr = np.asarray(a, dtype=np.float64)
        b_arr = np.asarray(b, dtype=np.float64)
        c_arr = np.asarray(c, dtype=np.float64)
        self.leaf_size = max(1, int(leaf_size))
        self.beta = float(beta)
        n_tris = len(a_arr)
        self.n_tris = n_tris

        if n_tris == 0:
            self.order = np.empty(0, dtype=np.int64)
            self.a = np.empty((0, 3), dtype=np.float64)
            self.b = np.empty((0, 3), dtype=np.float64)
            self.c = np.empty((0, 3), dtype=np.float64)
            self.left = np.empty(0, dtype=np.int64)
            self.right = np.empty(0, dtype=np.int64)
            self.leaf_start = np.empty(0, dtype=np.int64)
            self.leaf_end = np.empty(0, dtype=np.int64)
            self.node_min = np.empty((0, 3), dtype=np.float64)
            self.node_max = np.empty((0, 3), dtype=np.float64)
            self.node_center = np.empty((0, 3), dtype=np.float64)
            self.node_radius = np.empty(0, dtype=np.float64)
            self.node_r2 = np.empty(0, dtype=np.float64)
            self.node_area = np.empty(0, dtype=np.float64)
            self.node_dipole = np.empty((0, 3), dtype=np.float64)
            self.node_quad = np.empty((0, 3, 3), dtype=np.float64)
            self.node_quad_trace = np.empty(0, dtype=np.float64)
            self.node_q6 = np.empty((0, 6), dtype=np.float64)
            self.node_h_vec = np.empty((0, 3), dtype=np.float64)
            self.node_h10 = np.empty((0, 10), dtype=np.float64)
            return

        centroids = (a_arr + b_arr + c_arr) * (1.0 / 3.0)
        order = np.arange(n_tris, dtype=np.int64)
        left_list: list[int] = []
        right_list: list[int] = []
        leaf_start_list: list[int] = []
        leaf_end_list: list[int] = []

        def build(start: int, end: int) -> int:
            node_id = len(left_list)
            left_list.append(-1)
            right_list.append(-1)
            leaf_start_list.append(start)
            leaf_end_list.append(end)

            count = end - start
            if count <= self.leaf_size:
                return node_id

            idx = order[start:end]
            c_sub = centroids[idx]
            span = c_sub.max(axis=0) - c_sub.min(axis=0)
            axis = int(np.argmax(span))
            if span[axis] <= 1e-18:
                return node_id

            mid_offset = count // 2
            part = np.argpartition(c_sub[:, axis], mid_offset)
            order[start:end] = idx[part]
            mid = start + mid_offset

            left_list[node_id] = build(start, mid)
            right_list[node_id] = build(mid, end)
            leaf_start_list[node_id] = -1
            leaf_end_list[node_id] = -1
            return node_id

        build(0, n_tris)
        n_nodes = len(left_list)
        self.order = order
        self.left = np.asarray(left_list, dtype=np.int64)
        self.right = np.asarray(right_list, dtype=np.int64)
        self.leaf_start = np.asarray(leaf_start_list, dtype=np.int64)
        self.leaf_end = np.asarray(leaf_end_list, dtype=np.int64)

        self.node_min = np.empty((n_nodes, 3), dtype=np.float64)
        self.node_max = np.empty((n_nodes, 3), dtype=np.float64)
        self.node_center = np.empty((n_nodes, 3), dtype=np.float64)
        self.node_radius = np.empty(n_nodes, dtype=np.float64)
        self.node_r2 = np.empty(n_nodes, dtype=np.float64)
        self.node_area = np.empty(n_nodes, dtype=np.float64)
        self.node_dipole = np.empty((n_nodes, 3), dtype=np.float64)
        self.node_quad = np.empty((n_nodes, 3, 3), dtype=np.float64)
        self.node_quad_trace = np.empty(n_nodes, dtype=np.float64)
        self.node_q6 = np.empty((n_nodes, 6), dtype=np.float64)
        self.node_h_vec = np.empty((n_nodes, 3), dtype=np.float64)
        self.node_h10 = np.empty((n_nodes, 10), dtype=np.float64)

        self.refit(a_arr, b_arr, c_arr)

    def refit(self, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> None:
        """Update AABBs, bounding radii, and multipole moments bottom-up."""
        a_arr = np.asarray(a, dtype=np.float64)
        b_arr = np.asarray(b, dtype=np.float64)
        c_arr = np.asarray(c, dtype=np.float64)
        if len(a_arr) != self.n_tris:
            raise ValueError(
                f"WindingBVH.refit expected {self.n_tris} triangles, got {len(a_arr)}"
            )
        if self.n_tris == 0:
            return

        ord_a = np.ascontiguousarray(a_arr[self.order], dtype=np.float64)
        ord_b = np.ascontiguousarray(b_arr[self.order], dtype=np.float64)
        ord_c = np.ascontiguousarray(c_arr[self.order], dtype=np.float64)
        self.a = ord_a
        self.b = ord_b
        self.c = ord_c

        tri_min = np.minimum(np.minimum(ord_a, ord_b), ord_c)
        tri_max = np.maximum(np.maximum(ord_a, ord_b), ord_c)
        tri_cent = (ord_a + ord_b + ord_c) * (1.0 / 3.0)
        tri_dipole = 0.5 * np.cross(ord_b - ord_a, ord_c - ord_a)
        tri_area = np.linalg.norm(tri_dipole, axis=1)

        # Exact intra-triangle 2nd-moment covariance around each triangle centroid:
        # E[(x - c_t)(x - c_t)^T] = (da da^T + db db^T + dc dc^T) / 12.
        t_da = ord_a - tri_cent
        t_db = ord_b - tri_cent
        t_dc = ord_c - tri_cent
        tri_cov = (
            t_da[:, :, None] * t_da[:, None, :]
            + t_db[:, :, None] * t_db[:, None, :]
            + t_dc[:, :, None] * t_dc[:, None, :]
        ) * (1.0 / 12.0)

        node_min = self.node_min
        node_max = self.node_max
        node_center = self.node_center
        node_radius = self.node_radius
        node_area = self.node_area
        node_dipole = self.node_dipole
        node_quad = self.node_quad
        left = self.left
        right = self.right
        leaf_start = self.leaf_start
        leaf_end = self.leaf_end

        n_nodes = len(left)
        node_h = np.empty((n_nodes, 3, 3, 3), dtype=np.float64)

        for node in range(n_nodes - 1, -1, -1):
            s = int(leaf_start[node])
            if s >= 0:
                e = int(leaf_end[node])
                bmin = tri_min[s:e].min(axis=0)
                bmax = tri_max[s:e].max(axis=0)
                node_min[node] = bmin
                node_max[node] = bmax

                areas = tri_area[s:e]
                area_sum = float(areas.sum())
                node_area[node] = area_sum
                dip = tri_dipole[s:e]
                node_dipole[node] = dip.sum(axis=0)

                cents = tri_cent[s:e]
                if area_sum > 1e-30:
                    center = (areas[:, None] * cents).sum(axis=0) / area_sum
                else:
                    center = 0.5 * (bmin + bmax)
                node_center[node] = center

                dc = cents - center
                node_quad[node] = dc.T @ dip
                cov_shift = dc[:, :, None] * dc[:, None, :] + tri_cov[s:e]
                node_h[node] = np.einsum("tij,tk->ijk", cov_shift, dip)

                da = ord_a[s:e] - center
                db = ord_b[s:e] - center
                dcv = ord_c[s:e] - center
                r2 = max(
                    float(np.einsum("ij,ij->i", da, da).max()),
                    float(np.einsum("ij,ij->i", db, db).max()),
                    float(np.einsum("ij,ij->i", dcv, dcv).max()),
                )
                node_radius[node] = float(np.sqrt(max(r2, 0.0)))
            else:
                lc = int(left[node])
                rc = int(right[node])
                bmin = np.minimum(node_min[lc], node_min[rc])
                bmax = np.maximum(node_max[lc], node_max[rc])
                node_min[node] = bmin
                node_max[node] = bmax

                a_l = float(node_area[lc])
                a_r = float(node_area[rc])
                area_sum = a_l + a_r
                node_area[node] = area_sum

                m_l = node_dipole[lc]
                m_r = node_dipole[rc]
                node_dipole[node] = m_l + m_r

                c_l = node_center[lc]
                c_r = node_center[rc]
                if area_sum > 1e-30:
                    center = (a_l * c_l + a_r * c_r) / area_sum
                else:
                    center = 0.5 * (bmin + bmax)
                node_center[node] = center

                dl = c_l - center
                dr = c_r - center
                q_l = node_quad[lc]
                q_r = node_quad[rc]
                node_quad[node] = q_l + np.outer(dl, m_l) + q_r + np.outer(dr, m_r)
                node_h[node] = (
                    node_h[lc]
                    + dl[:, None, None] * q_l[None, :, :]
                    + dl[None, :, None] * q_l[:, None, :]
                    + (dl[:, None] * dl[None, :])[:, :, None] * m_l[None, None, :]
                    + node_h[rc]
                    + dr[:, None, None] * q_r[None, :, :]
                    + dr[None, :, None] * q_r[:, None, :]
                    + (dr[:, None] * dr[None, :])[:, :, None] * m_r[None, None, :]
                )

                r_sphere = max(
                    float(node_radius[lc]) + float(np.linalg.norm(dl)),
                    float(node_radius[rc]) + float(np.linalg.norm(dr)),
                )
                box_ext = np.maximum(center - bmin, bmax - center)
                r_box = float(np.linalg.norm(box_ext))
                node_radius[node] = min(r_sphere, r_box)

        np.multiply(node_radius, node_radius, out=self.node_r2)
        self.node_quad_trace[:] = np.trace(node_quad, axis1=1, axis2=2)

        # Symmetrized quadratic form coefficients for v^T Q v:
        q = node_quad
        q6 = self.node_q6
        q6[:, 0] = q[:, 0, 0]
        q6[:, 1] = q[:, 1, 1]
        q6[:, 2] = q[:, 2, 2]
        q6[:, 3] = q[:, 0, 1] + q[:, 1, 0]
        q6[:, 4] = q[:, 0, 2] + q[:, 2, 0]
        q6[:, 5] = q[:, 1, 2] + q[:, 2, 1]

        # Contraction vector for 2nd-order term: h_vec = 2 * H_{ikk} + H_{iik}
        self.node_h_vec[:] = (
            2.0 * np.einsum("nikk->ni", node_h) + np.einsum("niik->nk", node_h)
        )

        # Totally symmetric cubic form coefficients for H_{ijk} v_i v_j v_k:
        h = node_h
        h10 = self.node_h10
        h10[:, 0] = h[:, 0, 0, 0]
        h10[:, 1] = h[:, 1, 1, 1]
        h10[:, 2] = h[:, 2, 2, 2]
        h10[:, 3] = h[:, 0, 0, 1] + h[:, 0, 1, 0] + h[:, 1, 0, 0]
        h10[:, 4] = h[:, 0, 0, 2] + h[:, 0, 2, 0] + h[:, 2, 0, 0]
        h10[:, 5] = h[:, 0, 1, 1] + h[:, 1, 0, 1] + h[:, 1, 1, 0]
        h10[:, 6] = h[:, 1, 1, 2] + h[:, 1, 2, 1] + h[:, 2, 1, 1]
        h10[:, 7] = h[:, 0, 2, 2] + h[:, 2, 0, 2] + h[:, 2, 2, 0]
        h10[:, 8] = h[:, 1, 2, 2] + h[:, 2, 1, 2] + h[:, 2, 2, 1]
        h10[:, 9] = (
            h[:, 0, 1, 2] + h[:, 0, 2, 1] + h[:, 1, 0, 2]
            + h[:, 1, 2, 0] + h[:, 2, 0, 1] + h[:, 2, 1, 0]
        )

    def query(
        self,
        points: np.ndarray,
        *,
        beta: float | None = None,
        batch_size: int = 4096,
    ) -> np.ndarray:
        """Evaluate generalized solid-angle winding number for ``points`` (shape ``(Q, 3)``)."""
        pts = np.asarray(points, dtype=np.float64)
        n_pts = len(pts)
        winding = np.zeros(n_pts, dtype=np.float64)
        if n_pts == 0 or self.n_tris == 0:
            return winding

        use_beta = self.beta if beta is None else float(beta)
        beta2 = use_beta * use_beta

        node_center = self.node_center
        node_r2 = self.node_r2
        node_dipole = self.node_dipole
        node_quad_trace = self.node_quad_trace
        node_q6 = self.node_q6
        node_h_vec = self.node_h_vec
        node_h10 = self.node_h10
        left = self.left
        right = self.right
        leaf_start = self.leaf_start
        leaf_end = self.leaf_end
        a = self.a
        b = self.b
        c = self.c

        b_step = max(1, int(batch_size))
        for b0 in range(0, n_pts, b_step):
            b1 = min(n_pts, b0 + b_step)
            q_batch = pts[b0:b1]
            w_batch = winding[b0:b1]
            stack: list[tuple[int, np.ndarray]] = [
                (0, np.arange(b1 - b0, dtype=np.int64))
            ]

            while stack:
                node, q_ids = stack.pop()
                if len(q_ids) == 0:
                    continue

                v = node_center[node] - q_batch[q_ids]
                d2 = np.einsum("ij,ij->i", v, v)
                thresh = max(beta2 * float(node_r2[node]), 1e-30)
                far = d2 > thresh

                if np.any(far):
                    f_ids = q_ids[far]
                    vf = v[far]
                    d2f = d2[far]
                    inv_d2 = 1.0 / d2f
                    inv_d3 = np.sqrt(inv_d2) * inv_d2
                    inv_d5 = inv_d3 * inv_d2
                    inv_d7 = inv_d5 * inv_d2

                    vx = vf[:, 0]
                    vy = vf[:, 1]
                    vz = vf[:, 2]
                    vx2 = vx * vx
                    vy2 = vy * vy
                    vz2 = vz * vz

                    m = node_dipole[node]
                    q6 = node_q6[node]
                    hv = node_h_vec[node]
                    h10 = node_h10[node]

                    v_dot_m = vx * m[0] + vy * m[1] + vz * m[2]
                    v_q_v = (
                        q6[0] * vx2 + q6[1] * vy2 + q6[2] * vz2
                        + q6[3] * vx * vy + q6[4] * vx * vz + q6[5] * vy * vz
                    )
                    v_dot_h = vx * hv[0] + vy * hv[1] + vz * hv[2]
                    h_cubic = (
                        h10[0] * vx2 * vx + h10[1] * vy2 * vy + h10[2] * vz2 * vz
                        + h10[3] * vx2 * vy + h10[4] * vx2 * vz
                        + h10[5] * vx * vy2 + h10[6] * vy2 * vz
                        + h10[7] * vx * vz2 + h10[8] * vy * vz2
                        + h10[9] * vx * vy * vz
                    )
                    approx = (
                        (v_dot_m + float(node_quad_trace[node])) * inv_d3
                        - (3.0 * v_q_v + 1.5 * v_dot_h) * inv_d5
                        + 7.5 * h_cubic * inv_d7
                    )
                    w_batch[f_ids] += approx

                near_ids = q_ids[~far]
                if len(near_ids) == 0:
                    continue

                s = int(leaf_start[node])
                if s >= 0:
                    e = int(leaf_end[node])
                    n_tri = e - s
                    la = a[s:e]
                    lb = b[s:e]
                    lc = c[s:e]
                    step = max(1, _WINDING_EXACT_PAIR_CHUNK // max(n_tri, 1))
                    if len(near_ids) <= step:
                        w_batch[near_ids] += _solid_angle_exact_pairs(
                            q_batch[near_ids], la, lb, lc
                        )
                    else:
                        for st in range(0, len(near_ids), step):
                            sub = near_ids[st : st + step]
                            w_batch[sub] += _solid_angle_exact_pairs(
                                q_batch[sub], la, lb, lc
                            )
                else:
                    stack.append((int(right[node]), near_ids))
                    stack.append((int(left[node]), near_ids))

        return winding


def _solid_angle_winding(
    points: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    *,
    winding_bvh: WindingBVH | None = None,
) -> np.ndarray:
    """Compute 3D generalized winding number (exact Van Oosterom & Strackee or dipole BVH)."""
    if winding_bvh is not None:
        return winding_bvh.query(points)
    pts = np.asarray(points, dtype=np.float64)
    n_pts = len(pts)
    n_tris = len(a)
    if n_pts == 0 or n_tris == 0:
        return np.zeros(n_pts, dtype=np.float64)
    if n_tris <= _WINDING_BVH_MIN_TRIS or n_pts * n_tris < _WINDING_BVH_PAIR_THRESHOLD:
        return _solid_angle_winding_bruteforce(pts, a, b, c)
    return WindingBVH(a, b, c).query(pts)


def _is_closed_mesh(faces: np.ndarray) -> bool:
    if len(faces) < 4:
        return False
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0)
    edges = np.sort(edges, axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool(np.all(counts == 2))


def _get_ckdtree() -> Any | None:
    """Return ``scipy.spatial.cKDTree`` if SciPy is importable, else ``None``."""
    try:
        from scipy.spatial import cKDTree  # type: ignore[import-not-found]

        return cKDTree
    except Exception:
        return None


def _checked_triangle_faces(mesh_faces: np.ndarray, verts: np.ndarray) -> np.ndarray:
    """Reject malformed nonfinite geometry before creating spatial indices."""
    raw = np.asarray(mesh_faces)
    if (verts.ndim != 2 or verts.shape[1] != 3 or not np.isfinite(verts).all()
            or raw.ndim != 2 or raw.shape[1] != 3 or raw.dtype.kind not in "iu"
            or not len(raw) or np.any(raw < 0) or np.any(raw >= len(verts))):
        raise ValueError("invalid triangle mesh geometry")
    return np.asarray(raw, dtype=np.int64)


def _checked_query_points(query_pts: np.ndarray) -> np.ndarray:
    q = np.asarray(query_pts, dtype=np.float64)
    if q.size == 0:
        return q.reshape(0, 3)
    if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all():
        raise ValueError("invalid triangle query points")
    return q


class _TriangleSpatialIndex:
    """Reusable exact closest-point triangle index backed by ``scipy.spatial.cKDTree``.

    Splits triangles into regular-radius and oversized-radius buckets using a median-radius
    threshold so oversized triangles are never missed by bounded ``query_ball_point`` lookups.
    Combines k-NN centroid upper bounds with exact bounding-sphere and AABB lower-bound pruning,
    processing queries and candidate pairs in bounded chunks to cap peak temporary memory.
    """

    def __init__(self, mesh_verts: np.ndarray, mesh_faces: np.ndarray) -> None:
        verts = np.asarray(mesh_verts, dtype=np.float64)
        faces = _checked_triangle_faces(mesh_faces, verts)
        if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
            raise ValueError(f"mesh_faces must be non-empty (F, 3), got {faces.shape}")

        self.a = verts[faces[:, 0]]
        self.b = verts[faces[:, 1]]
        self.c = verts[faces[:, 2]]
        self.centroids = (self.a + self.b + self.c) / 3.0
        self.tri_min = np.minimum(np.minimum(self.a, self.b), self.c)
        self.tri_max = np.maximum(np.maximum(self.a, self.b), self.c)

        r_a = np.linalg.norm(self.a - self.centroids, axis=1)
        r_b = np.linalg.norm(self.b - self.centroids, axis=1)
        r_c = np.linalg.norm(self.c - self.centroids, axis=1)
        self.radii = np.maximum(np.maximum(r_a, r_b), r_c)

        ckdtree_cls = _get_ckdtree()
        if ckdtree_cls is not None:
            r_cut = max(4.0 * float(np.median(self.radii)), 1e-12)
            self.r_cut = r_cut
            self.small_idx = np.flatnonzero(self.radii <= r_cut)
            self.large_idx = np.flatnonzero(self.radii > r_cut)
            self.small_max_radius = (
                float(self.radii[self.small_idx].max())
                if len(self.small_idx) > 0
                else 0.0
            )
            self._small_tree = (
                ckdtree_cls(self.centroids[self.small_idx])
                if len(self.small_idx) > 0
                else None
            )
        else:
            self.r_cut = 0.0
            self.small_max_radius = 0.0
            self.small_idx = np.empty(0, dtype=np.int64)
            self.large_idx = np.arange(len(faces), dtype=np.int64)
            self._small_tree = None

    def _prune_and_reduce(
        self,
        q_pts: np.ndarray,
        pi: np.ndarray,
        ti: np.ndarray,
        best_pts: np.ndarray,
        best_tri: np.ndarray,
        best_bary: np.ndarray,
        best_d2: np.ndarray,
        pair_chunk: int = 262_144,
    ) -> None:
        """Prune ``(pi, ti)`` pairs with exact bounding-sphere + AABB bounds and reduce."""
        if len(pi) == 0:
            return
        for start in range(0, len(pi), pair_chunk):
            pc = pi[start : start + pair_chunk]
            tc = ti[start : start + pair_chunk]

            # Exact bounding-sphere lower bound: ||p - centroid|| - radius <= best_d.
            b_d2 = best_d2[pc]
            b_d = np.sqrt(np.maximum(b_d2, 0.0))
            dc = np.linalg.norm(q_pts[pc] - self.centroids[tc], axis=1)
            slack = 1e-9 * (b_d + self.radii[tc]) + 1e-12
            keep_sphere = (dc - self.radii[tc]) <= (b_d + slack)
            if not np.any(keep_sphere):
                continue
            pc = pc[keep_sphere]
            tc = tc[keep_sphere]
            b_d2 = b_d2[keep_sphere]

            # Exact AABB lower bound: box_d2 <= best_d2 * (1 + 1e-12) + 1e-24.
            p_sub = q_pts[pc]
            d_box = np.maximum(
                0.0, np.maximum(self.tri_min[tc] - p_sub, p_sub - self.tri_max[tc])
            )
            box_d2 = np.einsum("ij,ij->i", d_box, d_box)
            keep_box = box_d2 <= b_d2 * (1.0 + 1e-12) + 1e-24
            if not np.any(keep_box):
                continue
            pc = pc[keep_box]
            tc = tc[keep_box]

            c_pts, c_bary, c_d2 = _closest_point_on_triangles_single(
                q_pts[pc], self.a[tc], self.b[tc], self.c[tc]
            )
            if not (np.isfinite(c_d2).all() and np.isfinite(c_pts).all()
                    and np.isfinite(c_bary).all()):
                raise ValueError("nonfinite closest-triangle result")
            # KD-tree result order is not a model identity. Preserve the
            # original brute-force tie break (lowest original triangle ID).
            order = np.lexsort((tc, c_d2, pc))
            ordered_p = pc[order]
            first = order[np.flatnonzero(np.concatenate(([True], ordered_p[1:] != ordered_p[:-1])))]
            g = pc[first]
            better = ((c_d2[first] < best_d2[g]) |
                      ((c_d2[first] == best_d2[g]) & (tc[first] < best_tri[g])))
            if not np.any(better):
                continue
            sel = first[better]
            gb = g[better]
            best_d2[gb] = c_d2[sel]
            best_pts[gb] = c_pts[sel]
            best_tri[gb] = tc[sel]
            best_bary[gb] = c_bary[sel]

    def query(
        self, query_pts: np.ndarray, *, k_init: int = 8
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact closest point on indexed mesh for ``query_pts`` ``(Q, 3)``."""
        q_pts = _checked_query_points(query_pts)
        n_q = len(q_pts)
        if n_q == 0:
            return (
                np.empty((0, 3), dtype=np.float64),
                np.empty(0, dtype=np.int64),
                np.empty((0, 3), dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )

        best_pts = np.empty((n_q, 3), dtype=np.float64)
        best_tri = np.full(n_q, np.iinfo(np.int64).max, dtype=np.int64)
        best_bary = np.empty((n_q, 3), dtype=np.float64)
        best_d2 = np.full(n_q, np.inf, dtype=np.float64)

        # 1. Tight initial upper bound from k nearest regular-bucket centroids.
        if self._small_tree is not None and len(self.small_idx) > 0:
            kk = int(min(max(k_init, 1), len(self.small_idx)))
            _, nn_local = self._small_tree.query(q_pts, k=kk)
            nn_local = np.asarray(nn_local, dtype=np.int64).reshape(n_q, kk)
            for j in range(kk):
                t_idx = self.small_idx[nn_local[:, j]]
                c_pts, c_bary, c_d2 = _closest_point_on_triangles_single(
                    q_pts, self.a[t_idx], self.b[t_idx], self.c[t_idx]
                )
                if not (np.isfinite(c_d2).all() and np.isfinite(c_pts).all()
                        and np.isfinite(c_bary).all()):
                    raise ValueError("nonfinite closest-triangle result")
                better = (c_d2 < best_d2) | ((c_d2 == best_d2) & (t_idx < best_tri))
                if np.any(better):
                    best_d2[better] = c_d2[better]
                    best_pts[better] = c_pts[better]
                    best_tri[better] = t_idx[better]
                    best_bary[better] = c_bary[better]

        # 2. Check oversized-radius bucket first to tighten upper bounds for points near large tris.
        n_large = len(self.large_idx)
        if n_large > 0:
            step = max(1, min(n_q, 262_144 // n_large))
            for start in range(0, n_q, step):
                stop = min(n_q, start + step)
                idx = np.arange(start, stop, dtype=np.int64)
                pi = np.repeat(idx, n_large)
                ti = np.tile(self.large_idx, len(idx))
                self._prune_and_reduce(
                    q_pts, pi, ti, best_pts, best_tri, best_bary, best_d2
                )

        # 3. Exactness pass over regular-radius bucket using bounded query_ball_point chunks.
        if self._small_tree is not None and len(self.small_idx) > 0:
            q_block = max(1, min(1024, 2_000_000 // max(len(self.small_idx), 1)))
            for start in range(0, n_q, q_block):
                stop = min(n_q, start + q_block)
                sl = slice(start, stop)
                b_d = np.sqrt(np.maximum(best_d2[sl], 0.0))
                r_max = self.small_max_radius
                radii_q = b_d + r_max + (1e-9 * (b_d + r_max) + 1e-12)
                lists = self._small_tree.query_ball_point(q_pts[sl], radii_q)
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
                ti = self.small_idx[flat]
                self._prune_and_reduce(
                    q_pts, pi, ti, best_pts, best_tri, best_bary, best_d2
                )

        if not np.isfinite(best_d2).all() or np.any(best_tri >= len(self.a)):
            raise ValueError("no finite closest-triangle result")
        dists = np.sqrt(np.maximum(best_d2, 0.0))
        return best_pts, best_tri, best_bary, dists


def _query_closest_mesh_numpy_bruteforce(
    query_pts: np.ndarray,
    mesh_verts: np.ndarray,
    mesh_faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy exact closest point on triangle mesh with AABB pruning."""
    q_pts = _checked_query_points(query_pts)
    verts = np.asarray(mesh_verts, dtype=np.float64)
    faces = _checked_triangle_faces(mesh_faces, verts)
    n_q = len(q_pts)
    if n_q == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty(0, dtype=np.int64),
            np.empty((0, 3), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise ValueError(f"mesh_faces must be non-empty (F, 3), got {faces.shape}")

    a = verts[faces[:, 0]]
    b = verts[faces[:, 1]]
    c = verts[faces[:, 2]]
    centroids = (a + b + c) / 3.0
    tri_min = np.minimum(np.minimum(a, b), c)
    tri_max = np.maximum(np.maximum(a, b), c)

    closest_pts = np.empty((n_q, 3), dtype=np.float64)
    tri_indices = np.empty(n_q, dtype=np.int64)
    bary_out = np.empty((n_q, 3), dtype=np.float64)
    dists = np.empty(n_q, dtype=np.float64)

    for i in range(n_q):
        p = q_pts[i]
        # Exact upper bound from nearest triangle centroid (centroid lies on triangle).
        c_diff = centroids - p
        upper_d2 = float(np.min(np.einsum("ij,ij->i", c_diff, c_diff)))
        # Exact lower bound from triangle AABBs.
        d_box = np.maximum(0.0, np.maximum(tri_min - p, p - tri_max))
        box_d2 = np.einsum("ij,ij->i", d_box, d_box)
        cand = np.flatnonzero(box_d2 <= upper_d2 * (1.0 + 1e-12) + 1e-24)
        if len(cand) == 0:
            cand = np.arange(len(faces))

        c_pts, c_bary, c_d2 = _closest_point_on_triangles_single(
            p, a[cand], b[cand], c[cand]
        )
        if not (np.isfinite(c_d2).all() and np.isfinite(c_pts).all()
                and np.isfinite(c_bary).all()):
            raise ValueError("nonfinite closest-triangle result")
        best_local = int(np.argmin(c_d2))
        closest_pts[i] = c_pts[best_local]
        tri_indices[i] = cand[best_local]
        bary_out[i] = c_bary[best_local]
        dists[i] = float(np.sqrt(max(c_d2[best_local], 0.0)))

    return closest_pts, tri_indices, bary_out, dists


def _query_closest_mesh_numpy(
    query_pts: np.ndarray,
    mesh_verts: np.ndarray,
    mesh_faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact closest point on triangle mesh using ``cKDTree`` when available, else pure NumPy.

    Returns ``(closest_pts, tri_indices, barycentric, unsigned_dist)``.
    """
    q_pts = _checked_query_points(query_pts)
    if len(q_pts) == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty(0, dtype=np.int64),
            np.empty((0, 3), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    if _get_ckdtree() is not None:
        return _TriangleSpatialIndex(mesh_verts, mesh_faces).query(q_pts)
    return _query_closest_mesh_numpy_bruteforce(q_pts, mesh_verts, mesh_faces)


def check_cloth_body_clearance(
    cloth_verts: np.ndarray,
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    min_gap: float = 0.0025,
) -> dict[str, Any]:
    """Check rest-pose cloth-to-body clearance and initial penetration.

    Uses ``trimesh`` when available for watertight bodies, and falls back cleanly
    to exact pure-NumPy point-to-triangle distance + solid-angle winding parity.
    """
    c_verts = np.asarray(cloth_verts, dtype=np.float64)
    b_verts = np.asarray(body_verts, dtype=np.float64)
    b_faces = np.asarray(body_faces, dtype=np.int64)

    if c_verts.ndim != 2 or c_verts.shape[1] != 3 or len(c_verts) == 0:
        raise ValueError(f"cloth_verts must be non-empty (N, 3), got {c_verts.shape}")
    if b_verts.ndim != 2 or b_verts.shape[1] != 3 or len(b_verts) == 0:
        raise ValueError(f"body_verts must be non-empty (Nb, 3), got {b_verts.shape}")
    if b_faces.ndim != 2 or b_faces.shape[1] != 3 or len(b_faces) == 0:
        raise ValueError(f"body_faces must be non-empty (Fb, 3), got {b_faces.shape}")
    if not (np.isfinite(c_verts).all() and np.isfinite(b_verts).all()):
        raise ValueError("Input cloth_verts or body_verts contain NaN or Inf")

    # Drop degenerate body triangles before computing normals/distances.
    a = b_verts[b_faces[:, 0]]
    b = b_verts[b_faces[:, 1]]
    c = b_verts[b_faces[:, 2]]
    tri_cross = np.cross(b - a, c - a)
    tri_norm = np.linalg.norm(tri_cross, axis=1)
    valid_tris = tri_norm > 1e-12
    if not np.any(valid_tris):
        raise ValueError("body_faces contains only degenerate triangles")
    b_faces_valid = b_faces[valid_tris]
    tri_normals = tri_cross[valid_tris] / tri_norm[valid_tris, None]

    signed_dists: np.ndarray | None = None
    try:
        import trimesh  # type: ignore[import-not-found]

        mesh = trimesh.Trimesh(vertices=b_verts, faces=b_faces_valid, process=False)
        if mesh.is_watertight:
            # trimesh.proximity.signed_distance returns positive INSIDE; flip so outside > 0.
            signed_dists = -np.asarray(
                trimesh.proximity.signed_distance(mesh, c_verts), dtype=np.float64
            )
    except Exception:
        signed_dists = None

    if signed_dists is None:
        closest_pts, tri_ids, _, unsigned_dists = _query_closest_mesh_numpy(
            c_verts, b_verts, b_faces_valid
        )
        if _is_closed_mesh(b_faces_valid):
            winding = _solid_angle_winding(
                c_verts,
                b_verts[b_faces_valid[:, 0]],
                b_verts[b_faces_valid[:, 1]],
                b_verts[b_faces_valid[:, 2]],
            )
            inside = np.abs(winding) > (2.0 * np.pi)
            signed_dists = np.where(inside, -unsigned_dists, unsigned_dists)
        else:
            delta = c_verts - closest_pts
            dot_n = np.einsum("ij,ij->i", delta, tri_normals[tri_ids])
            signed_dists = np.where(dot_n < 0.0, -unsigned_dists, unsigned_dists)

    min_clearance = float(np.min(signed_dists))
    mean_clearance = float(np.mean(signed_dists))
    penetrating_count = int(np.sum(signed_dists < 0.0))
    below_min_gap_count = int(np.sum(signed_dists < float(min_gap)))
    max_penetration = float(max(0.0, -min_clearance))
    passed = penetrating_count == 0 and min_clearance >= float(min_gap)

    if passed:
        msg = (
            f"OK: rest cloth-body clearance min={min_clearance * 1000:.2f} mm "
            f">= required {min_gap * 1000:.2f} mm (0 penetrating vertices)."
        )
    else:
        msg = (
            f"WARNING: rest cloth-body clearance failed: min={min_clearance * 1000:.2f} mm "
            f"(required >= {min_gap * 1000:.2f} mm), {penetrating_count} penetrating vertex/vertices "
            f"(max penetration {max_penetration * 1000:.2f} mm), "
            f"{below_min_gap_count} below min_gap."
        )

    return {
        "passed": bool(passed),
        "min_clearance": min_clearance,
        "min_gap_required": float(min_gap),
        "mean_clearance": mean_clearance,
        "penetrating_count": penetrating_count,
        "below_min_gap_count": below_min_gap_count,
        "max_penetration": max_penetration,
        "max_penetration_mm": max_penetration * 1000.0,
        "num_cloth_verts": int(len(c_verts)),
        "message": msg,
    }
