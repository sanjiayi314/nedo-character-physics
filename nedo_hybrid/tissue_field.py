# SPDX-License-Identifier: Apache-2.0
"""Anatomical layered soft-tissue material field & Stable Neo-Hookean FP64 reference.

Pure-NumPy (with optional SciPy KD-tree acceleration), zero ``bpy`` / ``torch``
dependency, strictly deterministic, and shared across offline NeDO baking (M1)
and live viewport preview (M2).

Key physical invariants:
- Single shared ``lame_parameters(E, nu, lame_shift=True)`` conversion matching
  upstream ``nedo/config.py:TetMaterial.lame`` so all backends agree on the
  Stable Neo-Hookean Lamé shift ``lam_SNH = lam_0 + mu``.
- ``UNIFORM`` preset returns exact ones for ``tet_stiffness_scale`` and exact
  ``base_density`` for ``tet_density`` (100% v0.6.2 backward compatibility).
- Layered presets synthesize four continuous rest-pose fields (chest-wall
  transition ``B``, subcutaneous fat ``A``, inner core ``C``, upper suspension
  ``U``) in log-stiffness space, apply shared-face adjacency smoothing to cap
  neighbor stiffness jumps, attenuate contrast automatically on coarse cages,
  and solve bounded volume-weighted normalization in FP64 (with ``float32``
  output cast tolerance ``< 1e-4`` on ``vol_mean_scale`` when
  ``config.normalize_volume=True`` and ``~1e-5`` relative tolerance on total
  cage mass).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np

try:
    from scipy.spatial import cKDTree as _cKDTree
except ImportError:  # pragma: no cover - optional pure-NumPy fallback
    _cKDTree = None


# ---------------------------------------------------------------------------
# Shared Stable Neo-Hookean Lamé parameter conversion
# ---------------------------------------------------------------------------


def lame_parameters(
    young_modulus_pa: float,
    poisson_ratio: float,
    *,
    lame_shift: bool = True,
) -> tuple[float, float]:
    """Convert ``(E, nu)`` to Stable Neo-Hookean ``(mu, lam)``.

    Matches upstream ``nedo/config.py:TetMaterial.lame`` identically:
    ``mu = E / (2 * (1 + nu))``,
    ``lam_0 = E * nu / ((1 + nu) * (1 - 2 * nu))``,
    ``lam = lam_0 + mu`` when ``lame_shift=True`` (the NeDO default).
    """
    e = float(young_modulus_pa)
    nu = float(poisson_ratio)
    if not math.isfinite(e) or e <= 0.0:
        raise ValueError(f"young_modulus_pa must be finite and > 0, got {young_modulus_pa!r}")
    if not math.isfinite(nu) or not (-1.0 < nu < 0.5):
        raise ValueError(f"poisson_ratio must be finite in (-1, 0.5), got {poisson_ratio!r}")
    mu = e / (2.0 * (1.0 + nu))
    lam0 = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return (mu, lam0 + mu if lame_shift else lam0)


# ---------------------------------------------------------------------------
# Presets & configuration
# ---------------------------------------------------------------------------

ADVANCED_MIN_SCALE: float = 0.35
ADVANCED_MAX_SCALE: float = 3.50
MAX_ADVANCED_CONTRAST_RATIO: float = 10.0
MAX_ADJACENT_STIFFNESS_RATIO: float = 1.80

DENSITY_MIN_KG_M3: float = 920.0
DENSITY_MAX_KG_M3: float = 1060.0

DEFAULT_SURFACE_SOFTNESS: float = 0.60
DEFAULT_CORE_FIRMNESS: float = 0.55
DEFAULT_UPPER_SUPPORT: float = 0.35
DEFAULT_UP_AXIS: tuple[float, float, float] = (0.0, 1.0, 0.0)


@dataclass(frozen=True)
class TissuePresetSpec:
    """Target log-blend stiffness multipliers and safety bounds for one tissue preset."""

    name: str
    base_scale: float
    fat_scale: float
    core_scale: float
    upper_scale: float
    s_min: float
    s_max: float


TISSUE_PRESETS: dict[str, TissuePresetSpec] = {
    "UNIFORM": TissuePresetSpec(
        name="UNIFORM",
        base_scale=1.0,
        fat_scale=1.0,
        core_scale=1.0,
        upper_scale=1.0,
        s_min=1.0,
        s_max=1.0,
    ),
    "NATURAL_SOFT": TissuePresetSpec(
        name="NATURAL_SOFT",
        base_scale=1.10,
        fat_scale=0.84,
        core_scale=1.20,
        upper_scale=1.06,
        s_min=0.60,
        s_max=2.00,
    ),
    "ANATOMICAL_LAYERED": TissuePresetSpec(
        name="ANATOMICAL_LAYERED",
        base_scale=1.22,
        fat_scale=0.71,
        core_scale=1.45,
        upper_scale=1.13,
        s_min=0.60,
        s_max=2.25,
    ),
    "ATHLETIC_FIRM": TissuePresetSpec(
        name="ATHLETIC_FIRM",
        base_scale=1.26,
        fat_scale=0.82,
        core_scale=1.62,
        upper_scale=1.20,
        s_min=0.60,
        s_max=2.50,
    ),
}

TISSUE_PRESET_NAMES: tuple[str, ...] = tuple(TISSUE_PRESETS.keys())


@dataclass(frozen=True)
class TissueConfig:
    """User-facing & serialized anatomical tissue configuration for one soft cage."""

    preset: str = "UNIFORM"
    surface_softness: float = DEFAULT_SURFACE_SOFTNESS
    core_firmness: float = DEFAULT_CORE_FIRMNESS
    upper_support: float = DEFAULT_UPPER_SUPPORT
    up_axis: tuple[float, float, float] = DEFAULT_UP_AXIS
    normalize_volume: bool = True

    def __post_init__(self) -> None:
        preset_norm = str(self.preset).strip().upper()
        if preset_norm not in TISSUE_PRESETS:
            raise ValueError(
                f"Unknown tissue preset {self.preset!r}; expected one of {TISSUE_PRESET_NAMES}"
            )
        object.__setattr__(self, "preset", preset_norm)

        for field_name in ("surface_softness", "core_firmness", "upper_support"):
            val = float(getattr(self, field_name))
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"{field_name} must be finite in [0.0, 1.0], got {val!r}")
            object.__setattr__(self, field_name, val)

        axis = tuple(float(c) for c in self.up_axis)
        if len(axis) != 3 or not all(math.isfinite(c) for c in axis):
            raise ValueError(f"up_axis must be a finite 3-vector, got {self.up_axis!r}")
        # Finite components may overflow x*x or an unscaled Euclidean norm.
        scale = max(abs(c) for c in axis)
        if scale == 0.0:
            raise ValueError(f"up_axis must have non-zero norm, got {self.up_axis!r}")
        scaled = tuple(c / scale for c in axis)
        norm = math.hypot(*scaled)
        if scale <= 1e-12 / norm:
            raise ValueError(f"up_axis must have non-zero norm, got {self.up_axis!r}")
        object.__setattr__(self, "up_axis", tuple(c / norm for c in scaled))
        object.__setattr__(self, "normalize_volume", bool(self.normalize_volume))

    @property
    def is_uniform(self) -> bool:
        return self.preset == "UNIFORM"

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "surface_softness": round(self.surface_softness, 6),
            "core_firmness": round(self.core_firmness, 6),
            "upper_support": round(self.upper_support, 6),
            "up_axis": [round(c, 6) for c in self.up_axis],
            "normalize_volume": bool(self.normalize_volume),
        }


def parse_tissue_config(item: Mapping[str, Any] | None) -> TissueConfig:
    """Parse optional per-soft ``tissue_*`` keys from a job config dict.

    Explicit ``None`` values fall back to defaults (matching v0.6.0 null-option
    compatibility), and absent keys default to ``TissueConfig(preset="UNIFORM")``.
    """
    if not item:
        return TissueConfig()

    raw_preset = item.get("tissue_preset")
    preset = "UNIFORM" if raw_preset is None else str(raw_preset)

    raw_surf = item.get("tissue_surface_softness")
    surface_softness = DEFAULT_SURFACE_SOFTNESS if raw_surf is None else float(raw_surf)

    raw_core = item.get("tissue_core_firmness")
    core_firmness = DEFAULT_CORE_FIRMNESS if raw_core is None else float(raw_core)

    raw_upper = item.get("tissue_upper_support")
    upper_support = DEFAULT_UPPER_SUPPORT if raw_upper is None else float(raw_upper)

    raw_up = item.get("tissue_up_axis")
    if raw_up is None:
        up_axis = DEFAULT_UP_AXIS
    else:
        up_seq = tuple(float(c) for c in raw_up)
        if len(up_seq) != 3:
            raise ValueError(f"tissue_up_axis must have length 3, got {raw_up!r}")
        up_axis = up_seq

    raw_norm = item.get("tissue_normalize_volume")
    normalize_volume = True if raw_norm is None else bool(raw_norm)

    return TissueConfig(
        preset=preset,
        surface_softness=surface_softness,
        core_firmness=core_firmness,
        upper_support=upper_support,
        up_axis=up_axis,
        normalize_volume=normalize_volume,
    )


@dataclass(frozen=True)
class TissueFieldResult:
    """Per-tetrahedron heterogeneous material fields and diagnostic summary."""

    tet_stiffness_scale: np.ndarray  # (T,) float32
    tet_density: np.ndarray  # (T,) float32
    field_B: np.ndarray  # (T,) float32 chest-wall transition
    field_A: np.ndarray  # (T,) float32 subcutaneous fat
    field_C: np.ndarray  # (T,) float32 inner core
    field_U: np.ndarray  # (T,) float32 upper suspension support
    min_scale: float
    max_scale: float
    vol_mean_scale: float
    max_adj_ratio: float
    coarse_attenuation: float
    characteristic_length: float
    min_density: float
    max_density: float
    vol_mean_density: float
    preset: str

    def summary_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "min_scale": round(self.min_scale, 6),
            "max_scale": round(self.max_scale, 6),
            "vol_mean_scale": round(self.vol_mean_scale, 6),
            "max_adj_ratio": round(self.max_adj_ratio, 6),
            "coarse_attenuation": round(self.coarse_attenuation, 6),
            "characteristic_length": round(self.characteristic_length, 6),
            "min_density": round(self.min_density, 3),
            "max_density": round(self.max_density, 3),
            "vol_mean_density": round(self.vol_mean_density, 3),
        }


# ---------------------------------------------------------------------------
# Internal geometry & field helpers (pure NumPy + optional SciPy KD-tree)
# ---------------------------------------------------------------------------


def _smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray:
    """C1 cubic Hermite smoothstep from ``edge0`` to ``edge1``."""
    span = float(edge1) - float(edge0)
    arr = np.asarray(x, dtype=np.float64)
    if span <= 1e-18:
        return np.where(arr >= float(edge1), 1.0, 0.0)
    t = np.clip((arr - float(edge0)) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _slider_exponent(value: float, neutral: float, high_mult: float) -> float:
    """Map slider in ``[0, 1]`` to log-space multiplier (0 -> 0, neutral -> 1, 1 -> high_mult)."""
    v = max(0.0, min(1.0, float(value)))
    if v <= neutral:
        return v / max(neutral, 1e-12)
    return 1.0 + (high_mult - 1.0) * (v - neutral) / max(1.0 - neutral, 1e-12)


def _extract_boundary_and_adjacency(tets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract outward boundary faces ``(Fb, 3)`` and internal shared-face tet pairs ``(E, 2)``."""
    n_tets = len(tets)
    if n_tets == 0:
        return np.empty((0, 3), dtype=np.int64), np.empty((0, 2), dtype=np.int64)

    # Outward-wound 4 faces per positively-oriented tet matching HybridModelBuilder.
    all_faces = tets[:, [[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
    owners = np.repeat(np.arange(n_tets, dtype=np.int64), 4)
    sorted_faces = np.sort(all_faces, axis=1)

    order = np.lexsort((sorted_faces[:, 2], sorted_faces[:, 1], sorted_faces[:, 0]))
    sf = sorted_faces[order]
    own = owners[order]

    same = np.all(sf[1:] == sf[:-1], axis=1)
    # Shared faces appear twice consecutively in a manifold tet mesh.
    adj_idx = np.flatnonzero(same)
    if len(adj_idx) > 0:
        adj_pairs = np.stack((own[adj_idx], own[adj_idx + 1]), axis=1)
        # Keep only distinct tet pairs.
        adj_pairs = adj_pairs[adj_pairs[:, 0] != adj_pairs[:, 1]]
    else:
        adj_pairs = np.empty((0, 2), dtype=np.int64)

    # Boundary faces are those not matching either immediate sorted neighbor.
    n_all = len(sf)
    is_boundary = np.ones(n_all, dtype=bool)
    if len(adj_idx) > 0:
        is_boundary[adj_idx] = False
        is_boundary[adj_idx + 1] = False

    boundary_faces = np.ascontiguousarray(all_faces[order[is_boundary]], dtype=np.int64)
    return boundary_faces, np.ascontiguousarray(adj_pairs, dtype=np.int64)


def _point_to_triangles_dist2_pairs(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """Exact squared Euclidean distance for ``K`` paired ``(point, triangle)`` queries."""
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

    k = len(a)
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
    return np.einsum("ij,ij->i", diff, diff)


def _point_to_triangles_dist2_single(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """Exact squared Euclidean distance from one 3D point ``p`` to ``K`` triangles."""
    return _point_to_triangles_dist2_pairs(np.broadcast_to(p[None, :], a.shape), a, b, c)


class _TriangleBVH:
    """Exact vectorized pure-NumPy binary AABB BVH for O(T log F) point-to-triangle distance queries."""

    __slots__ = ("a", "b", "c", "node_min", "node_max", "left", "right", "leaf_start", "leaf_end")

    def __init__(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, leaf_size: int = 16) -> None:
        n_tris = len(a)
        centroids = (a + b + c) / 3.0
        tri_min = np.minimum(np.minimum(a, b), c)
        tri_max = np.maximum(np.maximum(a, b), c)

        order = np.arange(n_tris, dtype=np.int64)
        node_min_list: list[np.ndarray] = []
        node_max_list: list[np.ndarray] = []
        left_list: list[int] = []
        right_list: list[int] = []
        leaf_start_list: list[int] = []
        leaf_end_list: list[int] = []

        def build(start: int, end: int) -> int:
            idx = order[start:end]
            bmin = tri_min[idx].min(axis=0)
            bmax = tri_max[idx].max(axis=0)
            node_id = len(left_list)
            node_min_list.append(bmin)
            node_max_list.append(bmax)
            left_list.append(-1)
            right_list.append(-1)
            leaf_start_list.append(start)
            leaf_end_list.append(end)

            count = end - start
            if count <= leaf_size:
                return node_id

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
        self.a = np.ascontiguousarray(a[order], dtype=np.float64)
        self.b = np.ascontiguousarray(b[order], dtype=np.float64)
        self.c = np.ascontiguousarray(c[order], dtype=np.float64)
        self.node_min = np.ascontiguousarray(np.stack(node_min_list, axis=0), dtype=np.float64)
        self.node_max = np.ascontiguousarray(np.stack(node_max_list, axis=0), dtype=np.float64)
        self.left = np.asarray(left_list, dtype=np.int64)
        self.right = np.asarray(right_list, dtype=np.int64)
        self.leaf_start = np.asarray(leaf_start_list, dtype=np.int64)
        self.leaf_end = np.asarray(leaf_end_list, dtype=np.int64)

    def initial_upper_d2(self, query_pts: np.ndarray) -> np.ndarray:
        """O(T log F) pure-NumPy greedy BVH leaf descent for a tight exact upper bound."""
        n_q = len(query_pts)
        upper_d2 = np.full(n_q, np.inf, dtype=np.float64)
        chunk_limit = 65536
        stack: list[tuple[int, np.ndarray]] = [(0, np.arange(n_q, dtype=np.int64))]
        while stack:
            node, q_ids = stack.pop()
            if len(q_ids) == 0:
                continue
            s = int(self.leaf_start[node])
            if s >= 0:
                e = int(self.leaf_end[node])
                n_tri = e - s
                tri_ids = np.arange(s, e, dtype=np.int64)
                step = max(1, chunk_limit // max(n_tri, 1))
                for st in range(0, len(q_ids), step):
                    sub = q_ids[st : st + step]
                    pq = np.repeat(sub, n_tri)
                    pf = np.tile(tri_ids, len(sub))
                    d2 = _point_to_triangles_dist2_pairs(
                        query_pts[pq], self.a[pf], self.b[pf], self.c[pf]
                    )
                    upper_d2[sub] = d2.reshape(len(sub), n_tri).min(axis=1)
            else:
                lc = int(self.left[node])
                rc = int(self.right[node])
                pts = query_pts[q_ids]
                dl = np.maximum(0.0, np.maximum(self.node_min[lc] - pts, pts - self.node_max[lc]))
                dr = np.maximum(0.0, np.maximum(self.node_min[rc] - pts, pts - self.node_max[rc]))
                go_left = np.einsum("ij,ij->i", dl, dl) <= np.einsum("ij,ij->i", dr, dr)
                if np.any(go_left):
                    stack.append((lc, q_ids[go_left]))
                if np.any(~go_left):
                    stack.append((rc, q_ids[~go_left]))
        return upper_d2

    def query_distances(self, query_pts: np.ndarray, upper_d2: np.ndarray) -> np.ndarray:
        """Vectorized top-down BVH traversal pruning nodes against ``upper_d2``."""
        best_d2 = np.asarray(upper_d2, dtype=np.float64).copy()
        n_q = len(query_pts)
        all_q = np.arange(n_q, dtype=np.int64)
        stack: list[tuple[int, np.ndarray]] = [(0, all_q)]
        pair_q_parts: list[np.ndarray] = []
        pair_f_parts: list[np.ndarray] = []
        buffered_pairs = 0
        chunk_limit = 65536

        def _flush() -> None:
            nonlocal buffered_pairs
            if not pair_q_parts:
                return
            pq = np.concatenate(pair_q_parts)
            pf = np.concatenate(pair_f_parts)
            pair_q_parts.clear()
            pair_f_parts.clear()
            buffered_pairs = 0
            for st in range(0, len(pq), chunk_limit):
                q_sub = pq[st : st + chunk_limit]
                f_sub = pf[st : st + chunk_limit]
                d2 = _point_to_triangles_dist2_pairs(
                    query_pts[q_sub], self.a[f_sub], self.b[f_sub], self.c[f_sub]
                )
                np.minimum.at(best_d2, q_sub, d2)

        while stack:
            node, q_ids = stack.pop()
            if len(q_ids) == 0:
                continue
            pts = query_pts[q_ids]
            d_box = np.maximum(0.0, np.maximum(self.node_min[node] - pts, pts - self.node_max[node]))
            box_d2 = np.einsum("ij,ij->i", d_box, d_box)
            keep = box_d2 <= best_d2[q_ids] * (1.0 + 1e-12) + 1e-24
            if not np.any(keep):
                continue
            q_ids = q_ids[keep]
            s = int(self.leaf_start[node])
            if s >= 0:
                e = int(self.leaf_end[node])
                n_tri = e - s
                pair_q_parts.append(np.repeat(q_ids, n_tri))
                pair_f_parts.append(np.tile(np.arange(s, e, dtype=np.int64), len(q_ids)))
                buffered_pairs += len(q_ids) * n_tri
                if buffered_pairs >= chunk_limit:
                    _flush()
            else:
                stack.append((int(self.right[node]), q_ids))
                stack.append((int(self.left[node]), q_ids))

        _flush()
        return np.sqrt(np.maximum(best_d2, 0.0))


def _nearest_triangle_distances(
    query_pts: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    """Exact unsigned Euclidean distance from each query point to a triangle soup."""
    n_q = len(query_pts)
    n_f = len(faces)
    if n_q == 0:
        return np.empty(0, dtype=np.float64)
    if n_f == 0:
        return np.full(n_q, np.inf, dtype=np.float64)

    a = verts[faces[:, 0]]
    b = verts[faces[:, 1]]
    c = verts[faces[:, 2]]

    if n_f <= 32:
        best_d2 = np.full(n_q, np.inf, dtype=np.float64)
        chunk_q = max(1, 65536 // n_f)
        f_idx = np.arange(n_f, dtype=np.int64)
        for st in range(0, n_q, chunk_q):
            en = min(n_q, st + chunk_q)
            m = en - st
            pq = np.repeat(np.arange(st, en, dtype=np.int64), n_f)
            pf = np.tile(f_idx, m)
            d2 = _point_to_triangles_dist2_pairs(query_pts[pq], a[pf], b[pf], c[pf])
            best_d2[st:en] = d2.reshape(m, n_f).min(axis=1)
        return np.sqrt(np.maximum(best_d2, 0.0))

    bvh = _TriangleBVH(a, b, c, leaf_size=16)

    # Tight O(T log F) vectorized initial upper bound: exact distance to nearby triangles.
    if _cKDTree is not None:
        centroids = (a + b + c) / 3.0
        k_init = min(8, n_f)
        _, idx_k = _cKDTree(centroids).query(query_pts, k=k_init)
        idx_k = np.asarray(idx_k, dtype=np.int64).reshape(n_q, k_init)
        pq = np.repeat(np.arange(n_q, dtype=np.int64), k_init)
        pf = idx_k.ravel()
        d2_init = _point_to_triangles_dist2_pairs(query_pts[pq], a[pf], b[pf], c[pf])
        upper_d2 = d2_init.reshape(n_q, k_init).min(axis=1)
    else:
        upper_d2 = bvh.initial_upper_d2(query_pts)

    return bvh.query_distances(query_pts, upper_d2=upper_d2)


def _nearest_point_distances(query_pts: np.ndarray, ref_pts: np.ndarray) -> np.ndarray:
    """Exact nearest Euclidean distance from ``query_pts`` to point set ``ref_pts``."""
    n_q = len(query_pts)
    if n_q == 0:
        return np.empty(0, dtype=np.float64)
    if len(ref_pts) == 0:
        return np.full(n_q, np.inf, dtype=np.float64)
    if _cKDTree is not None and len(ref_pts) >= 32:
        d, _ = _cKDTree(ref_pts).query(query_pts, k=1)
        return np.asarray(d, dtype=np.float64)
    out = np.empty(n_q, dtype=np.float64)
    chunk = max(1, min(n_q, 65536 // max(len(ref_pts), 1)))
    for start in range(0, n_q, chunk):
        q = query_pts[start : start + chunk]
        diff = ref_pts[None, :, :] - q[:, None, :]
        d2 = np.min(np.einsum("qri,qri->qr", diff, diff), axis=1)
        out[start : start + chunk] = np.sqrt(np.maximum(d2, 0.0))
    return out


def _split_boundary_faces(
    verts: np.ndarray,
    boundary_faces: np.ndarray,
    pins: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Split boundary triangles into ``(S_base, S_free, has_pin_base)``.

    Never leaves ``S_free`` empty when ``len(boundary_faces) > 0``.
    """
    if len(boundary_faces) == 0:
        empty = np.empty((0, 3), dtype=np.int64)
        return empty, empty, False

    if not np.any(pins):
        return np.empty((0, 3), dtype=np.int64), boundary_faces, False

    pin_counts = pins[boundary_faces].sum(axis=1)  # 0, 1, 2, or 3
    for threshold in (3, 2, 1):
        base_mask = pin_counts >= threshold
        if np.any(base_mask) and np.any(~base_mask):
            return boundary_faces[base_mask], boundary_faces[~base_mask], True

    # Fallback when pins are isolated interior vertices or touch every boundary face:
    # Select boundary faces closest to the pinned vertex set while keeping S_free non-empty.
    if len(boundary_faces) >= 2:
        tri_centers = verts[boundary_faces].mean(axis=1)
        pin_pts = verts[pins]
        d_to_pin = _nearest_point_distances(tri_centers, pin_pts)
        order = np.argsort(d_to_pin, kind="mergesort")
        n_base = max(1, min(len(boundary_faces) - 1, int(round(0.15 * len(boundary_faces)))))
        base_mask = np.zeros(len(boundary_faces), dtype=bool)
        base_mask[order[:n_base]] = True
        return boundary_faces[base_mask], boundary_faces[~base_mask], True

    return np.empty((0, 3), dtype=np.int64), boundary_faces, True


def _smooth_and_cap_log_field(
    ln_s: np.ndarray,
    adj_pairs: np.ndarray,
    *,
    num_passes: int = 2,
    alpha: float = 0.35,
    max_adj_ratio: float = MAX_ADJACENT_STIFFNESS_RATIO,
) -> np.ndarray:
    """Apply shared-face Jacobi smoothing in log-space and cap adjacent jump ratio."""
    out = np.asarray(ln_s, dtype=np.float64).copy()
    n = len(out)
    if n <= 1 or len(adj_pairs) == 0:
        return out

    a = adj_pairs[:, 0]
    b = adj_pairs[:, 1]
    deg = np.zeros(n, dtype=np.float64)
    np.add.at(deg, a, 1.0)
    np.add.at(deg, b, 1.0)
    has_nbr = deg > 0.0
    safe_deg = np.where(has_nbr, deg, 1.0)

    for _ in range(max(0, int(num_passes))):
        nbr_sum = np.zeros(n, dtype=np.float64)
        np.add.at(nbr_sum, a, out[b])
        np.add.at(nbr_sum, b, out[a])
        nbr_mean = nbr_sum / safe_deg
        out = np.where(has_nbr, (1.0 - alpha) * out + alpha * nbr_mean, out)

    # Guarantee pairwise neighbor ratio <= max_adj_ratio via monotone edge relaxation.
    max_log_step = math.log(max(float(max_adj_ratio), 1.0 + 1e-6))
    target_step = max_log_step * 0.995
    for _ in range(64):
        diff = out[a] - out[b]
        abs_diff = np.abs(diff)
        if float(abs_diff.max()) <= max_log_step:
            break
        excess = np.maximum(0.0, abs_diff - target_step)
        # Signed half-excess scaled by 1 / max(deg) keeps updates contractive & oscillation-free.
        step_dir = np.sign(diff) * excess
        delta = np.zeros(n, dtype=np.float64)
        np.add.at(delta, a, -0.5 * step_dir)
        np.add.at(delta, b, +0.5 * step_dir)
        out = out + delta / safe_deg
    return out


def _solve_bounded_volume_mean(
    values: np.ndarray,
    volumes: np.ndarray,
    *,
    target_mean: float,
    lo: float,
    hi: float,
) -> np.ndarray:
    """Find ``k > 0`` so volume-weighted mean of ``clip(k * values, lo, hi)`` equals ``target_mean``."""
    vals = np.asarray(values, dtype=np.float64)
    vols = np.asarray(volumes, dtype=np.float64)
    if len(vals) == 0:
        return vals.copy()
    total_v = float(vols.sum())
    if total_v <= 0.0:
        return np.clip(vals, lo, hi)

    weights = vols / total_v
    if target_mean <= lo + 1e-12:
        return np.full_like(vals, lo)
    if target_mean >= hi - 1e-12:
        return np.full_like(vals, hi)

    v_min = float(np.min(vals))
    v_max = float(np.max(vals))
    if v_min <= 0.0:
        raise ValueError("Bounded volume normalization requires strictly positive values")

    k_lo = lo / v_max
    k_hi = hi / v_min
    for _ in range(64):
        k_mid = 0.5 * (k_lo + k_hi)
        clipped = np.clip(k_mid * vals, lo, hi)
        mean_mid = float(np.dot(weights, clipped))
        if mean_mid < target_mean:
            k_lo = k_mid
        else:
            k_hi = k_mid
        if abs(mean_mid - target_mean) <= 1e-12 * max(1.0, abs(target_mean)):
            return clipped
    return np.clip(0.5 * (k_lo + k_hi) * vals, lo, hi)


def _max_adjacent_ratio(scale: np.ndarray, adj_pairs: np.ndarray) -> float:
    if len(adj_pairs) == 0 or len(scale) <= 1:
        return 1.0
    sa = scale[adj_pairs[:, 0]]
    sb = scale[adj_pairs[:, 1]]
    hi = np.maximum(sa, sb)
    lo = np.maximum(np.minimum(sa, sb), 1e-12)
    return float(np.max(hi / lo))


# ---------------------------------------------------------------------------
# Public API: Anatomical Tissue Field Generator
# ---------------------------------------------------------------------------


def compute_tissue_field(
    vertices: np.ndarray,
    tets: np.ndarray,
    pin_mask: np.ndarray,
    *,
    base_young_pa: float,
    base_density: float,
    config: TissueConfig | None = None,
) -> TissueFieldResult:
    """Generate deterministic per-tetrahedron stiffness scale and density fields.

    Parameters
    ----------
    vertices:
        Rest-pose tetrahedral mesh vertices ``(V, 3)`` in NeDO Y-up space.
    tets:
        Positively oriented tetrahedra ``(T, 4)``.
    pin_mask:
        Boolean vertex pin mask ``(V,)`` marking chest-wall/kinematic attachments.
    base_young_pa:
        User baseline Young's modulus in Pascals (validated ``> 0``).
    base_density:
        User baseline mass density in kg/m^3 (validated ``> 0``).
    config:
        Optional :class:`TissueConfig`; defaults to ``UNIFORM`` (v0.6.2 parity).
    """
    cfg = config if config is not None else TissueConfig()
    if not math.isfinite(float(base_young_pa)) or float(base_young_pa) <= 0.0:
        raise ValueError(f"base_young_pa must be finite and > 0, got {base_young_pa!r}")
    if not math.isfinite(float(base_density)) or float(base_density) <= 0.0:
        raise ValueError(f"base_density must be finite and > 0, got {base_density!r}")

    verts = np.asarray(vertices, dtype=np.float64)
    tet_arr = np.asarray(tets, dtype=np.int64)
    pins = np.asarray(pin_mask, dtype=bool)

    if verts.ndim != 2 or verts.shape[1] != 3 or not np.isfinite(verts).all():
        raise ValueError(f"vertices must be finite (V, 3), got shape={verts.shape}")
    if tet_arr.ndim != 2 or tet_arr.shape[1] != 4:
        raise ValueError(f"tets must have shape (T, 4), got {tet_arr.shape}")
    if pins.ndim != 1 or len(pins) != len(verts):
        raise ValueError(f"pin_mask must have shape ({len(verts)},), got {pins.shape}")

    n_tets = len(tet_arr)
    if n_tets == 0:
        empty = np.empty(0, dtype=np.float32)
        return TissueFieldResult(
            tet_stiffness_scale=empty,
            tet_density=empty,
            field_B=empty,
            field_A=empty,
            field_C=empty,
            field_U=empty,
            min_scale=1.0,
            max_scale=1.0,
            vol_mean_scale=1.0,
            max_adj_ratio=1.0,
            coarse_attenuation=1.0,
            characteristic_length=0.0,
            min_density=float(base_density),
            max_density=float(base_density),
            vol_mean_density=float(base_density),
            preset=cfg.preset,
        )

    if int(tet_arr.min()) < 0 or int(tet_arr.max()) >= len(verts):
        raise ValueError("tets contain out-of-range vertex indices")

    # Rest tetrahedron volumes and centroids in FP64.
    v0 = verts[tet_arr[:, 0]]
    e1 = verts[tet_arr[:, 1]] - v0
    e2 = verts[tet_arr[:, 2]] - v0
    e3 = verts[tet_arr[:, 3]] - v0
    vols = np.einsum("ij,ij->i", np.cross(e1, e2), e3) / 6.0
    if not np.all(np.isfinite(vols)) or np.any(vols <= 0.0):
        raise ValueError("All tetrahedra must have strictly positive finite rest volume")

    total_vol = float(vols.sum())
    centroids = verts[tet_arr].mean(axis=1)
    c_v = (vols[:, None] * centroids).sum(axis=0) / total_vol
    # Strictly SO(3) rotation-invariant diameter (2 * bounding-sphere radius about C_v).
    rot_inv_extent = float(2.0 * np.max(np.linalg.norm(verts - c_v[None, :], axis=1)))

    # Fast exact path for UNIFORM preset: zero drift vs v0.6.2.
    if cfg.is_uniform:
        ones_f32 = np.ones(n_tets, dtype=np.float32)
        dens_f32 = np.full(n_tets, float(base_density), dtype=np.float32)
        zeros_f32 = np.zeros(n_tets, dtype=np.float32)
        return TissueFieldResult(
            tet_stiffness_scale=ones_f32,
            tet_density=dens_f32,
            field_B=zeros_f32,
            field_A=zeros_f32.copy(),
            field_C=zeros_f32.copy(),
            field_U=zeros_f32.copy(),
            min_scale=1.0,
            max_scale=1.0,
            vol_mean_scale=1.0,
            max_adj_ratio=1.0,
            coarse_attenuation=1.0,
            characteristic_length=rot_inv_extent,
            min_density=float(dens_f32[0]),
            max_density=float(dens_f32[0]),
            vol_mean_density=float(dens_f32[0]),
            preset=cfg.preset,
        )

    boundary_faces, adj_pairs = _extract_boundary_and_adjacency(tet_arr)
    s_base, s_free, has_pin_base = _split_boundary_faces(verts, boundary_faces, pins)

    # Local cage frame: C_v (volume centroid), C_b (base center), n (outward), u (up).
    if len(s_base) > 0:
        ba = verts[s_base[:, 0]]
        bb = verts[s_base[:, 1]]
        bc = verts[s_base[:, 2]]
        tri_areas = 0.5 * np.linalg.norm(np.cross(bb - ba, bc - ba), axis=1)
        area_sum = float(tri_areas.sum())
        if area_sum > 1e-18:
            c_b = (tri_areas[:, None] * ((ba + bb + bc) / 3.0)).sum(axis=0) / area_sum
        else:
            c_b = ((ba + bb + bc) / 3.0).mean(axis=0)
    elif np.any(pins):
        c_b = verts[pins].mean(axis=0)
    else:
        c_b = c_v - np.array([0.0, 0.0, 1.0], dtype=np.float64)

    out_vec = c_v - c_b
    out_norm = float(np.linalg.norm(out_vec))
    if out_norm > 1e-12:
        n_dir = out_vec / out_norm
    else:
        n_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Orthonormalize user/default up_axis against outward normal n_dir.
    u_raw = np.asarray(cfg.up_axis, dtype=np.float64)
    u_proj = u_raw - float(np.dot(u_raw, n_dir)) * n_dir
    u_norm = float(np.linalg.norm(u_proj))
    if u_norm > 1e-6:
        u_dir = u_proj / u_norm
    else:
        # Pick deterministic fallback orthogonal axis when up_axis is parallel to n_dir.
        candidates = (
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
        )
        best = min(candidates, key=lambda c: abs(float(np.dot(c, n_dir))))
        u_proj = best - float(np.dot(best, n_dir)) * n_dir
        u_dir = u_proj / max(float(np.linalg.norm(u_proj)), 1e-12)

    # Distances d_b(i) to S_base and d_s(i) to S_free.
    d_s = _nearest_triangle_distances(centroids, verts, s_free)
    if len(s_base) > 0:
        d_b = _nearest_triangle_distances(centroids, verts, s_base)
    elif has_pin_base and np.any(pins):
        d_b = _nearest_point_distances(centroids, verts[pins])
    else:
        d_b = np.full(n_tets, np.inf, dtype=np.float64)

    # Robust rotation-invariant characteristic scale L (95th percentile of outward depth / d_b).
    out_depth = np.maximum(0.0, (centroids - c_b[None, :]) @ n_dir)
    p95_out = float(np.percentile(out_depth, 95))
    if has_pin_base and np.all(np.isfinite(d_b)):
        p95_db = float(np.percentile(d_b, 95))
        char_len = max(p95_db, p95_out, 0.25 * rot_inv_extent, 1e-6)
    else:
        char_len = max(2.0 * float(np.percentile(d_s, 95)), 0.5 * rot_inv_extent, 1e-6)

    # Coarse tet mesh detection: estimate interior layer depth in regular-tet altitudes.
    # For a regular tet of edge h: V = h^3 / (6 * sqrt(2)), altitude h_alt = sqrt(2/3) * h.
    eq_edges = np.cbrt(6.0 * math.sqrt(2.0) * vols)
    h_tet = float(np.median(eq_edges))
    h_alt = math.sqrt(2.0 / 3.0) * max(h_tet, 1e-12)
    max_ds = float(np.max(d_s)) if np.all(np.isfinite(d_s)) else 0.0
    interior_layers = max_ds / h_alt
    coarse_attenuation = float(_smoothstep(0.5, 2.0, interior_layers))

    # The kinematic cap already provides support. Confine its material transition
    # to the first layer, even on a sparse mesh. Measure the radial layers in
    # units of actual depth below the free surface. A long, shallow dome can
    # have a much smaller inradius than its length along the attachment axis.
    b0 = 0.015 * char_len
    b1 = min(0.18 * char_len, max(0.10 * char_len, h_alt))
    depth = max(max_ds, 1e-12)
    a0, a1 = 0.025 * depth, 0.42 * depth
    c0, c1 = 0.12 * depth, 0.72 * depth

    # Normalized height h_i in [0, 1] along orthonormalized u_dir.
    vert_u = (verts - c_v[None, :]) @ u_dir
    u_lo = float(vert_u.min())
    u_hi = float(vert_u.max())
    cent_u = (centroids - c_v[None, :]) @ u_dir
    h_norm = np.clip((cent_u - u_lo) / max(u_hi - u_lo, 1e-12), 0.0, 1.0)

    # 4 continuous smoothstep fields: B (base), A (fat), C (core), U (upper support).
    if has_pin_base and np.all(np.isfinite(d_b)):
        field_B = 1.0 - _smoothstep(b0, b1, d_b)
    else:
        field_B = np.zeros(n_tets, dtype=np.float64)

    not_base = 1.0 - field_B
    field_A = (1.0 - _smoothstep(a0, a1, d_s)) * not_base
    field_C = _smoothstep(c0, c1, d_s) * not_base
    field_U = _smoothstep(0.52, 0.88, h_norm) * not_base * (1.0 - 0.7 * field_A)

    # Effective target multipliers modulated by the 3 sliders around neutral defaults.
    spec = TISSUE_PRESETS[cfg.preset]
    m_surf = _slider_exponent(cfg.surface_softness, DEFAULT_SURFACE_SOFTNESS, 1.50)
    m_core = _slider_exponent(cfg.core_firmness, DEFAULT_CORE_FIRMNESS, 1.50)
    m_upper = _slider_exponent(cfg.upper_support, DEFAULT_UPPER_SUPPORT, 1.60)

    ln_sb = math.log(spec.base_scale)
    ln_sa = math.log(spec.fat_scale) * m_surf
    ln_sc = math.log(spec.core_scale) * m_core
    ln_su = math.log(spec.upper_scale) * m_upper

    # Bounds: keep standard presets inside preset limits (<= 8:1), and allow
    # advanced slider overrides up to [0.35, 3.5] (<= 10:1).
    sliders_at_default = (
        abs(cfg.surface_softness - DEFAULT_SURFACE_SOFTNESS) <= 1e-9
        and abs(cfg.core_firmness - DEFAULT_CORE_FIRMNESS) <= 1e-9
        and abs(cfg.upper_support - DEFAULT_UPPER_SUPPORT) <= 1e-9
    )
    if sliders_at_default:
        s_min = spec.s_min
        s_max = spec.s_max
    else:
        s_min = min(spec.s_min, max(ADVANCED_MIN_SCALE, math.exp(ln_sa) * 0.90))
        s_max = max(spec.s_max, min(ADVANCED_MAX_SCALE, math.exp(max(ln_sb, ln_sc, ln_su)) * 1.05))
        s_min = max(ADVANCED_MIN_SCALE, min(1.0, s_min))
        s_max = min(ADVANCED_MAX_SCALE, max(1.0, s_max))
        if s_max / s_min > MAX_ADVANCED_CONTRAST_RATIO:
            s_min = max(ADVANCED_MIN_SCALE, s_max / MAX_ADVANCED_CONTRAST_RATIO)

    # Log-space blend, coarse-mesh attenuation, adjacency smoothing + neighbor jump cap.
    ln_s = field_B * ln_sb + field_A * ln_sa + field_C * ln_sc + field_U * ln_su
    ln_s = ln_s * coarse_attenuation
    ln_s = _smooth_and_cap_log_field(
        ln_s,
        adj_pairs,
        num_passes=2,
        alpha=0.35,
        max_adj_ratio=MAX_ADJACENT_STIFFNESS_RATIO,
    )

    raw_scale = np.clip(np.exp(ln_s), s_min, s_max)
    if cfg.normalize_volume:
        scale_f64 = _solve_bounded_volume_mean(
            raw_scale,
            vols,
            target_mean=1.0,
            lo=s_min,
            hi=s_max,
        )
    else:
        scale_f64 = raw_scale

    # Heterogeneous density in [920, 1060] kg/m^3 modulated by B + C, volume-normalized to base_density.
    w_dense = np.clip(field_B + field_C, 0.0, 1.0)
    # Apply gentle adjacency smoothing to density weight consistent with stiffness smoothness.
    w_dense_smooth = _smooth_and_cap_log_field(
        w_dense,
        adj_pairs,
        num_passes=2,
        alpha=0.35,
        max_adj_ratio=10.0,
    )
    w_dense_smooth = np.clip(w_dense_smooth, 0.0, 1.0)
    w_base_smooth = np.clip(
        _smooth_and_cap_log_field(field_B, adj_pairs, num_passes=2, alpha=0.35, max_adj_ratio=10.0),
        0.0,
        1.0,
    )
    # Raw anatomical prior: fat ~920, core ~1040, base ~1060 kg/m^3; attenuate on coarse meshes.
    rho_prior = DENSITY_MIN_KG_M3 + 120.0 * w_dense_smooth + 20.0 * w_base_smooth
    rho_prior_mean = float(np.dot(vols, rho_prior) / total_vol)
    rho_attenuated = rho_prior_mean + (rho_prior - rho_prior_mean) * coarse_attenuation
    rho_attenuated = np.clip(rho_attenuated, DENSITY_MIN_KG_M3, DENSITY_MAX_KG_M3)

    target_rho = float(base_density)
    if DENSITY_MIN_KG_M3 <= target_rho <= DENSITY_MAX_KG_M3:
        density_f64 = _solve_bounded_volume_mean(
            rho_attenuated,
            vols,
            target_mean=target_rho,
            lo=DENSITY_MIN_KG_M3,
            hi=DENSITY_MAX_KG_M3,
        )
    else:
        # Preserve exact total cage mass even if user specifies density outside [920, 1060].
        att_mean = float(np.dot(vols, rho_attenuated) / total_vol)
        density_f64 = rho_attenuated * (target_rho / max(att_mean, 1e-12))

    # Note: volume-weighted scale (when normalize_volume=True) and density are solved in FP64
    # to <1e-12 before float32 output quantization (typical post-cast drift <1e-5 relative).
    scale_f32 = np.ascontiguousarray(scale_f64, dtype=np.float32)
    density_f32 = np.ascontiguousarray(density_f64, dtype=np.float32)

    vol_mean_scale = float(np.dot(vols, scale_f32.astype(np.float64)) / total_vol)
    vol_mean_density = float(np.dot(vols, density_f32.astype(np.float64)) / total_vol)
    adj_ratio = _max_adjacent_ratio(scale_f32.astype(np.float64), adj_pairs)

    return TissueFieldResult(
        tet_stiffness_scale=scale_f32,
        tet_density=density_f32,
        field_B=np.ascontiguousarray(field_B, dtype=np.float32),
        field_A=np.ascontiguousarray(field_A, dtype=np.float32),
        field_C=np.ascontiguousarray(field_C, dtype=np.float32),
        field_U=np.ascontiguousarray(field_U, dtype=np.float32),
        min_scale=float(scale_f32.min()),
        max_scale=float(scale_f32.max()),
        vol_mean_scale=vol_mean_scale,
        max_adj_ratio=adj_ratio,
        coarse_attenuation=coarse_attenuation,
        characteristic_length=char_len,
        min_density=float(density_f32.min()),
        max_density=float(density_f32.max()),
        vol_mean_density=vol_mean_density,
        preset=cfg.preset,
    )


# ---------------------------------------------------------------------------
# Pure-NumPy FP64 Stable Neo-Hookean Reference Oracle (Spike A / parity tests)
# ---------------------------------------------------------------------------


def _resolve_tet_rest_kinematics(
    rest: np.ndarray | None,
    tets: np.ndarray,
    tet_dm_inv: np.ndarray | None,
    tet_vol: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve ``(tet_dm_inv, tet_vol)`` in FP64 from explicit arrays or rest geometry."""
    t_arr = np.asarray(tets, dtype=np.int64)
    n_tets = len(t_arr)
    if tet_dm_inv is None or tet_vol is None:
        if rest is None:
            raise ValueError("rest must be provided when tet_dm_inv or tet_vol is None")
        r = np.asarray(rest, dtype=np.float64)
        v0 = r[t_arr[:, 0]]
        dm = np.stack(
            (r[t_arr[:, 1]] - v0, r[t_arr[:, 2]] - v0, r[t_arr[:, 3]] - v0),
            axis=-1,
        )  # columns [x1-x0, x2-x0, x3-x0]
        computed_vol = np.linalg.det(dm) / 6.0
        computed_dm_inv = np.linalg.inv(dm)
        dm_inv = computed_dm_inv if tet_dm_inv is None else np.asarray(tet_dm_inv, dtype=np.float64)
        vol = computed_vol if tet_vol is None else np.asarray(tet_vol, dtype=np.float64)
    else:
        dm_inv = np.asarray(tet_dm_inv, dtype=np.float64)
        vol = np.asarray(tet_vol, dtype=np.float64)

    if dm_inv.shape != (n_tets, 3, 3):
        raise ValueError(f"tet_dm_inv must have shape ({n_tets}, 3, 3), got {dm_inv.shape}")
    if vol.shape != (n_tets,):
        raise ValueError(f"tet_vol must have shape ({n_tets},), got {vol.shape}")
    return dm_inv, vol


def _resolve_effective_volumes_and_lame(
    n_tets: int,
    vol: np.ndarray,
    mu: float | np.ndarray,
    lam: float | np.ndarray,
    stiffness_scale: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate shapes before multiplying so mismatched arrays never broadcast silently."""
    if stiffness_scale is None:
        vol_eff = vol
    else:
        s_arr = np.asarray(stiffness_scale, dtype=np.float64)
        if s_arr.ndim != 1 or s_arr.shape != (n_tets,):
            raise ValueError(f"stiffness_scale must have shape ({n_tets},), got {s_arr.shape}")
        vol_eff = vol * s_arr

    mu_raw = np.asarray(mu, dtype=np.float64)
    if mu_raw.ndim == 0:
        mu_arr = np.broadcast_to(mu_raw, (n_tets,))
    elif mu_raw.ndim == 1 and mu_raw.shape == (n_tets,):
        mu_arr = mu_raw
    else:
        raise ValueError(f"mu must be a scalar or shape ({n_tets},), got {mu_raw.shape}")

    lam_raw = np.asarray(lam, dtype=np.float64)
    if lam_raw.ndim == 0:
        lam_arr = np.broadcast_to(lam_raw, (n_tets,))
    elif lam_raw.ndim == 1 and lam_raw.shape == (n_tets,):
        lam_arr = lam_raw
    else:
        raise ValueError(f"lam must be a scalar or shape ({n_tets},), got {lam_raw.shape}")

    return vol_eff, mu_arr, lam_arr


def compute_snh_tet_energy_fp64(
    positions: np.ndarray,
    rest: np.ndarray | None,
    tets: np.ndarray,
    tet_dm_inv: np.ndarray | None,
    tet_vol: np.ndarray | None,
    mu: float | np.ndarray,
    lam: float | np.ndarray,
    stiffness_scale: np.ndarray | None = None,
) -> float:
    """Compute exact FP64 Stable Neo-Hookean elastic potential energy matching upstream ``TetEnergy``."""
    x = np.asarray(positions, dtype=np.float64)
    t_arr = np.asarray(tets, dtype=np.int64)
    n_tets = len(t_arr)
    if n_tets == 0:
        return 0.0

    dm_inv, vol = _resolve_tet_rest_kinematics(rest, t_arr, tet_dm_inv, tet_vol)
    vol_eff, mu_arr, lam_arr = _resolve_effective_volumes_and_lame(n_tets, vol, mu, lam, stiffness_scale)

    v0 = x[t_arr[:, 0]]
    ds = np.stack((x[t_arr[:, 1]] - v0, x[t_arr[:, 2]] - v0, x[t_arr[:, 3]] - v0), axis=-1)
    f_mat = ds @ dm_inv
    f0, f1, f2 = f_mat[:, :, 0], f_mat[:, :, 1], f_mat[:, :, 2]
    c0 = np.cross(f1, f2)
    j_det = np.einsum("ij,ij->i", f0, c0)
    ic = np.einsum("tij,tij->t", f_mat, f_mat)
    # Algebraically identical to 0.5*lam*(J - 1 - mu/lam)^2 - 0.5*mu^2/lam with zero division by lam.
    jm1 = j_det - 1.0
    psi = 0.5 * mu_arr * (ic - 3.0) + 0.5 * lam_arr * jm1 * jm1 - mu_arr * jm1
    return float(np.sum(vol_eff * psi))


def compute_snh_tet_gradient_fp64(
    positions: np.ndarray,
    rest: np.ndarray | None,
    tets: np.ndarray,
    tet_dm_inv: np.ndarray | None,
    tet_vol: np.ndarray | None,
    mu: float | np.ndarray,
    lam: float | np.ndarray,
    stiffness_scale: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact FP64 Stable Neo-Hookean elastic potential gradient ``dU/dx``.

    Supports both scalar ``(mu, lam)`` + ``stiffness_scale`` (effective-volume
    form used by NeDO ``TetEnergy`` and AMD OpenCL ``tet_grad_221.cl``) and
    per-tetrahedron array ``(mu, lam)`` (independent Lamé form used by
    ``tinyNeDO`` WGSL).
    """
    x = np.asarray(positions, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError(f"positions must have shape (V, 3), got {x.shape}")
    t_arr = np.asarray(tets, dtype=np.int64)
    grad = np.zeros_like(x, dtype=np.float64)
    n_tets = len(t_arr)
    if n_tets == 0:
        return grad

    dm_inv, vol = _resolve_tet_rest_kinematics(rest, t_arr, tet_dm_inv, tet_vol)
    vol_eff, mu_arr, lam_arr = _resolve_effective_volumes_and_lame(n_tets, vol, mu, lam, stiffness_scale)

    v0 = x[t_arr[:, 0]]
    ds = np.stack((x[t_arr[:, 1]] - v0, x[t_arr[:, 2]] - v0, x[t_arr[:, 3]] - v0), axis=-1)
    f_mat = ds @ dm_inv
    f0, f1, f2 = f_mat[:, :, 0], f_mat[:, :, 1], f_mat[:, :, 2]

    c0 = np.cross(f1, f2)
    c1 = np.cross(f2, f0)
    c2 = np.cross(f0, f1)
    cof = np.stack((c0, c1, c2), axis=-1)

    j_det = np.einsum("ij,ij->i", f0, c0)
    pressure = lam_arr * (j_det - 1.0) - mu_arr
    stress = mu_arr[:, None, None] * f_mat + pressure[:, None, None] * cof
    h_mat = vol_eff[:, None, None] * (stress @ np.swapaxes(dm_inv, 1, 2))

    g1 = h_mat[:, :, 0]
    g2 = h_mat[:, :, 1]
    g3 = h_mat[:, :, 2]
    g0 = -(g1 + g2 + g3)

    np.add.at(grad, t_arr[:, 0], g0)
    np.add.at(grad, t_arr[:, 1], g1)
    np.add.at(grad, t_arr[:, 2], g2)
    np.add.at(grad, t_arr[:, 3], g3)
    return grad
