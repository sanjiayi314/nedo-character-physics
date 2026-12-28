# SPDX-License-Identifier: Apache-2.0
"""Exact AABB broad-phase candidate counter & AMD OpenCL capacity budget guard.

Mirrors the locked OpenCL broad-phase enumeration (`ordered_broadphase.cl`:
`bp_count_rows`) bit-for-bit on CPU using a memory-bounded 1D sort-and-sweep
in vectorized NumPy (no dense `E x E` allocation), reporting exact VT/EE
candidate counts and domain breakdowns (same-cage, inter-cage, cloth-cage,
cloth-cloth) BEFORE dispatching an epoch to the 524,288-pair resident AMD
OpenCL runtime.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

AMD_PAIR_CAPACITY: int = 524_288
AMD_PAIR_TARGET: int = 419_430    # 80% of locked capacity (leaves headroom for deformation)
AMD_PAIR_WARNING: int = 471_859   # 90% of locked capacity
_PAIR_BATCH_CAP: int = 524_288    # Peak 2D boolean broadcast matrix cap per sweep batch


@dataclass(frozen=True)
class BroadphaseBudgetReport:
    vt_total: int
    ee_total: int
    ee_same_cage: int
    ee_inter_cage: int
    ee_cloth_cage: int
    ee_cloth_cloth: int
    num_surface_verts: int
    num_faces: int
    num_edges: int
    margin: float
    capacity: int = AMD_PAIR_CAPACITY
    target: int = AMD_PAIR_TARGET

    @property
    def fits_capacity(self) -> bool:
        return self.vt_total <= self.capacity and self.ee_total <= self.capacity

    @property
    def fits_target(self) -> bool:
        return self.vt_total <= self.target and self.ee_total <= self.target

    def to_dict(self) -> dict[str, Any]:
        return {
            "vt_total": int(self.vt_total),
            "ee_total": int(self.ee_total),
            "ee_same_cage": int(self.ee_same_cage),
            "ee_inter_cage": int(self.ee_inter_cage),
            "ee_cloth_cage": int(self.ee_cloth_cage),
            "ee_cloth_cloth": int(self.ee_cloth_cloth),
            "num_surface_verts": int(self.num_surface_verts),
            "num_faces": int(self.num_faces),
            "num_edges": int(self.num_edges),
            "margin_mm": round(float(self.margin) * 1000.0, 3),
            "capacity": int(self.capacity),
            "target": int(self.target),
            "fits_capacity": bool(self.fits_capacity),
            "fits_target": bool(self.fits_target),
        }

    def format_diagnostic(self) -> str:
        return (
            f"AMD OpenCL broad-phase budget: VT={self.vt_total:,}/{self.capacity:,}, "
            f"EE={self.ee_total:,}/{self.capacity:,} "
            f"(same_cage={self.ee_same_cage:,}, inter_cage={self.ee_inter_cage:,}, "
            f"cloth_cage={self.ee_cloth_cage:,}, cloth_cloth={self.ee_cloth_cloth:,}; "
            f"edges={self.num_edges:,}, margin={self.margin * 1000.0:.1f} mm)"
        )


def _to_np(arr: Any, dtype: Any) -> np.ndarray:
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    return np.ascontiguousarray(arr, dtype=dtype)


def _effective_margin(query_radius: float, dat_gamma: float, cloth_contact_radius: float) -> float:
    r = float(query_radius)
    return max(r, float(dat_gamma) * r + float(cloth_contact_radius))


def _iter_sort_sweep_overlaps(
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    t_lo: np.ndarray,
    t_hi: np.ndarray,
    row_ids: np.ndarray,
    excl_keys: np.ndarray,
    n_cols: int,
    *,
    triangular: bool = False,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Memory-bounded 1D sort-and-sweep yielding filtered (row_id, col_id) batches.

    Expects SoA `(3, N)` contiguous float32 bounds where ``q_lo`` / ``q_hi`` already
    carry the exact float32 asymmetric margin expansion matching ``bp_count_rows``.
    """
    nq = int(q_lo.shape[1])
    nt = int(t_lo.shape[1])
    if nq == 0 or nt == 0:
        return

    span = t_hi.max(axis=1).astype(np.float64) - t_lo.min(axis=1).astype(np.float64)
    ax0, ax1, ax2 = (int(a) for a in np.argsort(span)[::-1])

    order = np.argsort(t_lo[ax0]).astype(np.int32)
    sorted_lo0, sorted_hi0 = t_lo[ax0, order], t_hi[ax0, order]
    sorted_lo1, sorted_hi1 = t_lo[ax1, order], t_hi[ax1, order]
    sorted_lo2, sorted_hi2 = t_lo[ax2, order], t_hi[ax2, order]
    prefix_hi = np.maximum.accumulate(sorted_hi0)

    q_lo0, q_lo1, q_lo2 = q_lo[ax0], q_lo[ax1], q_lo[ax2]
    q_hi0, q_hi1, q_hi2 = q_hi[ax0], q_hi[ax1], q_hi[ax2]

    left = np.searchsorted(prefix_hi, q_lo0, side="left").astype(np.int32)
    right = np.searchsorted(sorted_lo0, q_hi0, side="right").astype(np.int32)
    active = np.flatnonzero(right > left).astype(np.int32)
    if len(active) == 0:
        return

    q_order = np.argsort(left[active])
    s_rows = active[q_order]
    s_left_l = left[s_rows].tolist()
    s_right_l = right[s_rows].tolist()
    row_ids_32 = row_ids.astype(np.int32, copy=False)

    has_excl = len(excl_keys) > 0
    excl_last = len(excl_keys) - 1
    cap = _PAIR_BATCH_CAP
    pos = 0
    num_s = len(s_rows)

    while pos < num_s:
        min_l = s_left_l[pos]
        max_r = s_right_l[pos]
        w0 = max_r - min_l
        if w0 > cap:
            r = int(s_rows[pos])
            row_id = int(row_ids[r])
            for k_start in range(min_l, max_r, cap):
                k_end = min(k_start + cap, max_r)
                mask = (q_lo1[r] <= sorted_hi1[k_start:k_end]) & (
                    q_hi1[r] >= sorted_lo1[k_start:k_end]
                )
                hit = np.flatnonzero(mask)
                if len(hit) == 0:
                    continue
                hit_k = hit + k_start
                mask2 = (
                    (q_lo0[r] <= sorted_hi0[hit_k])
                    & (q_hi0[r] >= sorted_lo0[hit_k])
                    & (q_lo2[r] <= sorted_hi2[hit_k])
                    & (q_hi2[r] >= sorted_lo2[hit_k])
                )
                if not mask2.any():
                    continue
                c_ids = order[hit_k[mask2]].astype(np.int64)
                if triangular:
                    c_ids = c_ids[row_id < c_ids]
                if len(c_ids) == 0:
                    continue
                if has_excl:
                    keys = np.int64(row_id) * n_cols + c_ids
                    idx = np.searchsorted(excl_keys, keys).clip(max=excl_last)
                    c_ids = c_ids[excl_keys[idx] != keys]
                if len(c_ids) > 0:
                    yield np.full(len(c_ids), row_id, dtype=np.int64), c_ids
            pos += 1
            continue

        width_limit = max(w0 + (w0 >> 2), 64)
        end = pos + 1
        while end < num_s:
            nr = s_right_l[end]
            new_max_r = max_r if nr <= max_r else nr
            w = new_max_r - min_l
            if w > width_limit or (end - pos + 1) * w > cap:
                break
            max_r = new_max_r
            end += 1

        b_rows = s_rows[pos:end]
        sl = slice(min_l, max_r)
        width = max_r - min_l
        ov = (q_lo1[b_rows, None] <= sorted_hi1[sl]) & (q_hi1[b_rows, None] >= sorted_lo1[sl])
        flat = np.flatnonzero(ov)
        if len(flat):
            ri = flat // width
            cj = flat - ri * width
            kept_r = b_rows[ri]
            hit_k = min_l + cj
            mask2 = (q_lo0[kept_r] <= sorted_hi0[hit_k]) & (q_hi0[kept_r] >= sorted_lo0[hit_k])
            mask2 &= (q_lo2[kept_r] <= sorted_hi2[hit_k]) & (q_hi2[kept_r] >= sorted_lo2[hit_k])
            if triangular:
                c_all = order[hit_k]
                r_all = row_ids_32[kept_r]
                mask2 &= r_all < c_all
                r_ids = r_all[mask2].astype(np.int64)
                c_ids = c_all[mask2].astype(np.int64)
            else:
                r_ids = row_ids[kept_r[mask2]]
                c_ids = order[hit_k[mask2]].astype(np.int64)
            if has_excl and len(r_ids):
                keys = r_ids * n_cols + c_ids
                idx = np.searchsorted(excl_keys, keys).clip(max=excl_last)
                keep = excl_keys[idx] != keys
                r_ids = r_ids[keep]
                c_ids = c_ids[keep]
            if len(r_ids):
                yield r_ids, c_ids
        pos = end


def count_broadphase_candidates(
    positions: Any,
    faces: Any,
    edges: Any,
    vt_filter: Any,
    ee_filter: Any,
    margin: float,
    *,
    domain_info: Any | None = None,
    capacity: int = AMD_PAIR_CAPACITY,
    target: int = AMD_PAIR_TARGET,
    block_size: int = 256,
) -> BroadphaseBudgetReport:
    """Count exact OpenCL broad-phase VT and EE candidate pairs after filter exclusion.

    Matches ``amd_opencl/runtime/broadphase_port/ordered_broadphase.cl`` (`bp_count_rows`)
    and ``solver_bridge.py`` (`BroadSpec.from_keys`).
    """
    _ = block_size  # Preserved in public signature; sweep uses _PAIR_BATCH_CAP.
    if not math.isfinite(margin) or margin <= 0.0:
        raise ValueError(f"margin must be finite and positive, got {margin!r}")

    x = _to_np(positions, np.float32)
    f = _to_np(faces, np.int64)
    e = _to_np(edges, np.int64)
    vt_excl = np.sort(_to_np(vt_filter, np.int64).reshape(-1))
    ee_excl = np.sort(_to_np(ee_filter, np.int64).reshape(-1))

    nf = int(len(f))
    ne = int(len(e))
    surf = np.unique(f).astype(np.int64) if nf > 0 else np.empty(0, dtype=np.int64)
    ns = int(len(surf))
    m = np.float32(margin)

    # Classify edges by domain/cage for actionable breakdown
    edge_is_cloth = np.zeros(ne, dtype=bool)
    edge_cage = np.full(ne, -1, dtype=np.int64)
    if domain_info is not None and ne > 0:
        nc_v = int(getattr(domain_info, "num_cloth_verts", 0))
        nce = int(getattr(domain_info, "num_cloth_edges", 0))
        edge_is_cloth[: min(nce, ne)] = True
        tet_cages_raw = getattr(domain_info, "tet_cage_ids", None)
        if tet_cages_raw is not None:
            tet_cages = _to_np(tet_cages_raw, np.int64).reshape(-1)
            tet_edge_ids = np.arange(min(nce, ne), ne, dtype=np.int64)
            if len(tet_edge_ids) > 0:
                v_local = e[tet_edge_ids, 0] - nc_v
                valid = (v_local >= 0) & (v_local < len(tet_cages))
                edge_cage[tet_edge_ids[valid]] = tet_cages[v_local[valid]]

    ee_total = 0
    ee_same_cage = 0
    ee_inter_cage = 0
    ee_cloth_cage = 0
    ee_cloth_cloth = 0

    if ne > 1:
        e_pts = x[e]  # (ne, 2, 3)
        e_lo = np.ascontiguousarray(np.minimum(e_pts[:, 0, :], e_pts[:, 1, :]).T)
        e_hi = np.ascontiguousarray(np.maximum(e_pts[:, 0, :], e_pts[:, 1, :]).T)
        edge_ids = np.arange(ne, dtype=np.int64)

        for r_ids, c_ids in _iter_sort_sweep_overlaps(
            e_lo - m,
            e_hi + m,
            e_lo,
            e_hi,
            edge_ids,
            ee_excl,
            ne,
            triangular=True,
        ):
            ee_total += int(len(r_ids))
            rc = edge_is_cloth[r_ids]
            cc = edge_is_cloth[c_ids]
            both_cloth = rc & cc
            both_tet = (~rc) & (~cc)
            ee_cloth_cloth += int(both_cloth.sum())
            ee_cloth_cage += int((rc ^ cc).sum())
            if np.any(both_tet):
                same_c = (edge_cage[r_ids[both_tet]] == edge_cage[c_ids[both_tet]]) & (
                    edge_cage[r_ids[both_tet]] >= 0
                )
                n_same = int(same_c.sum())
                ee_same_cage += n_same
                ee_inter_cage += int(both_tet.sum()) - n_same

    vt_total = 0
    if ns > 0 and nf > 0:
        f_pts = x[f]  # (nf, 3, 3)
        f_lo = np.ascontiguousarray(f_pts.min(axis=1).T)
        f_hi = np.ascontiguousarray(f_pts.max(axis=1).T)
        v_pos = np.ascontiguousarray(x[surf].T)

        for r_ids, _ in _iter_sort_sweep_overlaps(
            v_pos - m,
            v_pos + m,
            f_lo,
            f_hi,
            surf,
            vt_excl,
            nf,
            triangular=False,
        ):
            vt_total += int(len(r_ids))

    return BroadphaseBudgetReport(
        vt_total=vt_total,
        ee_total=ee_total,
        ee_same_cage=ee_same_cage,
        ee_inter_cage=ee_inter_cage,
        ee_cloth_cage=ee_cloth_cage,
        ee_cloth_cloth=ee_cloth_cloth,
        num_surface_verts=ns,
        num_faces=nf,
        num_edges=ne,
        margin=float(margin),
        capacity=int(capacity),
        target=int(target),
    )


def estimate_amd_broadphase_margin(
    query_radius: float,
    dat_gamma: float,
    cloth_contact_radius: float,
) -> float:
    return _effective_margin(query_radius, dat_gamma, cloth_contact_radius)
