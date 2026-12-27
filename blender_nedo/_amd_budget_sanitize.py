# SPDX-License-Identifier: Apache-2.0
"""Private NumPy-only source mirror: nedo_hybrid.sanitizer + cloth_controls.sanitize_garment at 2bb1cf2."""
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

    # The solver oracle below materializes a full within-cell difference tensor.
    # Refuse pathological near-coincident inputs before allocating a quadratic
    # tensor in Blender. This reports FAILED, never a green or EXCEEDED result.
    if any(len(ids) > 1024 for ids in grid.values()):
        raise ValueError("Too many coincident cloth vertices in a weld cell; repair the cloth topology")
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


