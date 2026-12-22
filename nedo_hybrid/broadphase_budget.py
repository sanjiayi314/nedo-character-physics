# SPDX-License-Identifier: Apache-2.0
"""Exact AABB broad-phase candidate counter & AMD OpenCL capacity budget guard.

Mirrors the locked OpenCL broad-phase enumeration (`ordered_broadphase.cl`:
`bp_count_rows`) bit-for-bit on CPU using blocked vectorized NumPy (no dense
`E x E` allocation), reporting exact VT/EE candidate counts and domain
breakdowns (same-cage, inter-cage, cloth-cage, cloth-cloth) BEFORE dispatching
an epoch to the 524,288-pair resident AMD OpenCL runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

AMD_PAIR_CAPACITY: int = 524_288
AMD_PAIR_TARGET: int = 419_430    # 80% of locked capacity (leaves headroom for deformation)
AMD_PAIR_WARNING: int = 471_859   # 90% of locked capacity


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
    blk = max(1, int(block_size))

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
        e_lo = np.minimum(e_pts[:, 0, :], e_pts[:, 1, :])
        e_hi = np.maximum(e_pts[:, 0, :], e_pts[:, 1, :])
        cols_all = np.arange(ne, dtype=np.int64)

        for s0 in range(0, ne, blk):
            s1 = min(ne, s0 + blk)
            rows = np.arange(s0, s1, dtype=np.int64)
            begin = s0 + 1
            if begin >= ne:
                break
            lo = e_lo[rows] - m
            hi = e_hi[rows] + m
            c_lo = e_lo[begin:]
            c_hi = e_hi[begin:]

            ov = (lo[:, None, 0] <= c_hi[None, :, 0]) & (hi[:, None, 0] >= c_lo[None, :, 0])
            ov &= (lo[:, None, 1] <= c_hi[None, :, 1]) & (hi[:, None, 1] >= c_lo[None, :, 1])
            ov &= (lo[:, None, 2] <= c_hi[None, :, 2]) & (hi[:, None, 2] >= c_lo[None, :, 2])
            ov &= rows[:, None] < cols_all[begin:][None, :]

            ii, jj = np.nonzero(ov)
            if len(ii) == 0:
                continue
            r_ids = rows[ii]
            c_ids = jj.astype(np.int64) + begin
            if len(ee_excl) > 0:
                keys = r_ids * ne + c_ids
                pos = np.searchsorted(ee_excl, keys).clip(max=len(ee_excl) - 1)
                keep = ee_excl[pos] != keys
                r_ids = r_ids[keep]
                c_ids = c_ids[keep]
            n_keep = int(len(r_ids))
            if n_keep == 0:
                continue
            ee_total += n_keep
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
        f_lo = f_pts.min(axis=1)
        f_hi = f_pts.max(axis=1)

        for s0 in range(0, ns, blk):
            s1 = min(ns, s0 + blk)
            rows = surf[s0:s1]
            lo = x[rows] - m
            hi = x[rows] + m

            ov = (lo[:, None, 0] <= f_hi[None, :, 0]) & (hi[:, None, 0] >= f_lo[None, :, 0])
            ov &= (lo[:, None, 1] <= f_hi[None, :, 1]) & (hi[:, None, 1] >= f_lo[None, :, 1])
            ov &= (lo[:, None, 2] <= f_hi[None, :, 2]) & (hi[:, None, 2] >= f_lo[None, :, 2])

            ii, jj = np.nonzero(ov)
            if len(ii) == 0:
                continue
            r_ids = rows[ii]
            c_ids = jj.astype(np.int64)
            if len(vt_excl) > 0:
                keys = r_ids * nf + c_ids
                pos = np.searchsorted(vt_excl, keys).clip(max=len(vt_excl) - 1)
                keep = vt_excl[pos] != keys
                vt_total += int(keep.sum())
            else:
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
