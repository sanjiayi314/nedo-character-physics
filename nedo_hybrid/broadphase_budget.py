# SPDX-License-Identifier: Apache-2.0
"""Exact AABB broad-phase candidate counter & AMD OpenCL capacity budget guard.

Mirrors the locked OpenCL broad-phase enumeration (`ordered_broadphase.cl`:
`bp_count_rows`) bit-for-bit on CPU using a bounded 1D NumPy sweep (no dense
`E x E` allocation), reporting exact VT/EE candidate counts and domain
breakdowns (same-cage, inter-cage, cloth-cage, cloth-cloth) BEFORE dispatching
an epoch to a bounded resident AMD OpenCL pair pool (legacy default 524,288).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

AMD_PAIR_CAPACITY: int = 524_288
AMD_PAIR_CAPACITY_MAX: int = 2_097_152
AMD_PAIR_TARGET: int = 419_430    # 80% of locked capacity (leaves headroom for deformation)
AMD_PAIR_WARNING: int = 471_859   # Legacy 90% capacity


def validate_amd_pair_capacity(value: Any) -> int:
    """User-requested per-pool ceiling, not an allocation guarantee.

    The legacy value retains exact algorithm/ordering. Any expansion is
    independently checked against real physical OpenCL memory at the owning
    Arena boundary, with overflow and failed allocation still fatal.
    """
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)):
        raise ValueError("broadphase_pair_capacity must be an integer")
    cap=int(value)
    if not AMD_PAIR_CAPACITY <= cap <= AMD_PAIR_CAPACITY_MAX:
        raise ValueError("broadphase_pair_capacity outside [524288,2097152]")
    return cap


# Upper bound on row/column combinations per vectorized tile, including
# the dense/adversarial case where every interval intersects every other.
_PAIR_BATCH_CAP = 524_288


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
    component_rejected_vt: int | None = None
    component_rejected_ee: int | None = None

    @property
    def fits_capacity(self) -> bool:
        return self.vt_total <= self.capacity and self.ee_total <= self.capacity

    @property
    def fits_target(self) -> bool:
        return self.vt_total <= self.target and self.ee_total <= self.target

    def to_dict(self) -> dict[str, Any]:
        data = {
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
        if self.component_rejected_vt is not None:
            data["component_rejected_raw_combinations"]={
                "VT":int(self.component_rejected_vt),"EE":int(self.component_rejected_ee)}
        return data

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


def _checked_topology(arr: Any, arity: int, n: int, name: str) -> np.ndarray:
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    raw = np.asarray(arr)
    # Preserve callers' ordinary empty lists as well as shaped empty arrays.
    if raw.shape == (0,):
        return np.empty((0, arity), dtype=np.int64)
    if raw.ndim != 2 or raw.shape[1] != arity:
        raise ValueError(f"{name} must have shape (N, {arity})")
    if raw.size == 0:
        return np.empty((0, arity), dtype=np.int64)
    # Boolean, complex, string and object arrays are not vertex ID arrays.
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain numeric integer vertex IDs")
    # Exact integer-valued floating arrays remain supported. Do not silently
    # truncate fractional or nonfinite indices into different vertices.
    if raw.dtype.kind == "f" and (not np.isfinite(raw).all()
                                   or np.any(raw < 0) or np.any(raw >= n)
                                   or np.any(raw != np.floor(raw))):
        raise ValueError(f"{name} vertex IDs must be integers in [0, {n})")
    out = np.ascontiguousarray(raw, dtype=np.int64)
    # In particular NumPy's negative indexing is not legal on the OpenCL side.
    if np.any(out < 0) or np.any(out >= n):
        raise ValueError(f"{name} vertex IDs must be integers in [0, {n})")
    return out


def _effective_margin(query_radius: float, dat_gamma: float, cloth_contact_radius: float) -> float:
    r = float(query_radius)
    return max(r, float(dat_gamma) * r + float(cloth_contact_radius))


def component_labels(n,faces,edges):
    """Exact topology components, not collision exclusions."""
    parent=np.arange(n,dtype=np.int64)
    size=np.ones(n,dtype=np.int64)
    def root(a):
        while a!=parent[a]:
            parent[a]=parent[parent[a]]
            a=int(parent[a])
        return a
    def join(a,b):
        a,b=root(int(a)),root(int(b))
        if a==b:return
        if size[a]<size[b]:a,b=b,a
        parent[b]=a;size[a]+=size[b]
    for a,b in edges:join(a,b)
    for a,b,c in faces:join(a,b);join(a,c)
    _,labels=np.unique(np.fromiter((root(i) for i in range(n)),dtype=np.int64,count=n),return_inverse=True)
    return labels.astype(np.int32)


def component_bounds(x,labels):
    """Fresh FP32 group bounds for this catalogue reference."""
    n=int(labels.max())+1 if len(labels) else 0
    lo=np.full((n,3),np.inf,dtype=np.float32)
    hi=np.full((n,3),-np.inf,dtype=np.float32)
    np.minimum.at(lo,labels,x)
    np.maximum.at(hi,labels,x)
    return lo,hi


def component_overlap_mask(q_labels,t_labels,lo,hi,margin):
    """Conservative B×C subgroup overlap under original signed FP32 expansion.

    False can only reject if the original primitive pair (same asymmetric
    source role, margin and rounding) cannot be enumerated. Recompute on
    each actual reference; no permanent ID-based exclusion.
    """
    m=np.float32(margin)
    qlo=lo[q_labels]-m;qhi=hi[q_labels]+m
    mask=np.ones((len(q_labels),len(t_labels)),dtype=bool)
    for d in range(3):
        mask &= (qlo[:,d,None]<=hi[t_labels,d]) & (qhi[:,d,None]>=lo[t_labels,d])
    return mask


def _sweep_overlaps(qlo, qhi, tlo, thi, row_ids, excludes, block_size, *, triangular=False,
                    component=None):
    """Yield exact overlap IDs. Geometry stays float32; only sort-axis choice uses float64.

    After stable sorting on target lower bounds, prefix maxima of upper bounds
    are nondecreasing. Inclusive searchsorted endpoints cannot reject a contact
    at equality. False positives in this 1D window are eliminated on all 3 axes.
    In EE mode expand only the lower *original ID*; exchanging roles is not
    equivalent at a float32 rounding boundary.
    """
    nt = len(tlo)
    if not len(qlo) or not nt:
        return
    axis = int(np.argmax(thi.max(axis=0).astype(np.float64) - tlo.min(axis=0)))
    order = np.argsort(tlo[:, axis], kind="stable")
    slo, shi = tlo[order].T.copy(), thi[order].T.copy()
    left = np.searchsorted(np.maximum.accumulate(shi[axis]), qlo[:, axis], side="left")
    right = np.searchsorted(slo[axis], qhi[:, axis], side="right")
    rows = np.flatnonzero(left < right)
    rows = rows[np.argsort(left[rows], kind="stable")]
    start = 0
    while start < len(rows):
        # Group nearby query intervals, without building the full Cartesian grid.
        first = rows[start]
        lo, hi = int(left[first]), int(right[first])
        width_limit = max(64, (hi - lo) * 5 // 4)
        stop = start + 1
        while stop < min(len(rows), start + block_size):
            new_hi = max(hi, int(right[rows[stop]]))
            width = new_hi - lo
            if width > width_limit or (stop + 1 - start) * width > _PAIR_BATCH_CAP:
                break
            hi, stop = new_hi, stop + 1
        batch = rows[start:stop]
        # Also bound the single huge interval case when it cannot be subdivided
        # into smaller row batches. block_size remains the maximum row batch.
        chunk = max(1, _PAIR_BATCH_CAP // len(batch))
        for col in range(lo, hi, chunk):
            sl = slice(col, min(col + chunk, hi))
            d = (axis + 1) % 3
            if component is None:
                keep = (qlo[batch, d, None] <= shi[d, sl]) & (qhi[batch, d, None] >= slo[d, sl])
            else:
                qg,tg,clo,chi,m,stats=component
                keep=component_overlap_mask(qg[batch],tg[order[sl]],clo,chi,m)
                stats[0]+=int(keep.size-np.count_nonzero(keep))
                if not keep.any(): continue
                keep &= (qlo[batch,d,None]<=shi[d,sl]) & (qhi[batch,d,None]>=slo[d,sl])
            ii, jj = np.nonzero(keep)
            qi, kk = batch[ii], col + jj
            d = (axis + 2) % 3
            hit = (qlo[qi, d] <= shi[d, kk]) & (qhi[qi, d] >= slo[d, kk])
            hit &= (qlo[qi, axis] <= shi[axis, kk]) & (qhi[qi, axis] >= slo[axis, kk])
            ri, ci = row_ids[qi[hit]], order[kk[hit]]
            if triangular:
                valid = ri < ci
                ri, ci = ri[valid], ci[valid]
            if len(excludes) and len(ri):
                keys = ri.astype(np.int64, copy=False) * nt + ci
                ix = np.searchsorted(excludes, keys).clip(max=len(excludes) - 1)
                valid = excludes[ix] != keys
                ri, ci = ri[valid], ci[valid]
            if len(ri):
                yield ri, ci
        start = stop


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
    component_filter: bool = False,
) -> BroadphaseBudgetReport:
    """Count exact OpenCL broad-phase VT and EE candidate pairs after filter exclusion.

    Matches ``amd_opencl/runtime/broadphase_port/ordered_broadphase.cl`` (`bp_count_rows`)
    and ``solver_bridge.py`` (`BroadSpec.from_keys`).
    """
    if not math.isfinite(margin) or margin <= 0.0:
        raise ValueError(f"margin must be finite and positive, got {margin!r}")

    x = _to_np(positions, np.float32)
    if x.shape == (0,):
        x = x.reshape(0, 3)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")
    if not np.isfinite(x).all():
        raise ValueError("positions must be finite in float32")
    if margin > float(np.finfo(np.float32).max):
        raise ValueError("margin must be representable in float32")
    m = np.float32(margin)
    if not np.isfinite(m) or m <= np.float32(0):
        raise ValueError("margin must remain finite and positive in float32")
    f = _checked_topology(faces, 3, len(x), "faces")
    e = _checked_topology(edges, 2, len(x), "edges")
    vt_excl = np.sort(_to_np(vt_filter, np.int64).reshape(-1))
    ee_excl = np.sort(_to_np(ee_filter, np.int64).reshape(-1))

    nf = int(len(f))
    ne = int(len(e))
    surf = np.unique(f).astype(np.int64) if nf > 0 else np.empty(0, dtype=np.int64)
    ns = int(len(surf))
    blk = max(1, int(block_size))
    if type(component_filter) is not bool:
        raise ValueError("component_filter must be boolean")
    ev=ee=None
    rv,re=[0],[0]
    if component_filter:
        labels=component_labels(len(x),f,e)
        cl,ch=component_bounds(x,labels)
        fg=labels[f[:,0]];eg=labels[e[:,0]]
        ev=(labels[surf],fg,cl,ch,m,rv)
        ee=(eg,eg,cl,ch,m,re)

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
        rows = np.arange(ne, dtype=np.int64)
        for r_ids, c_ids in _sweep_overlaps(e_lo - m, e_hi + m, e_lo, e_hi,
                                            rows, ee_excl, blk, triangular=True,component=ee):
            n_keep = len(r_ids)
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

        for r_ids, _ in _sweep_overlaps(x[surf] - m, x[surf] + m, f_lo, f_hi,
                                        surf, vt_excl, blk,component=ev):
            vt_total += len(r_ids)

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
        component_rejected_vt=rv[0] if component_filter else None,
        component_rejected_ee=re[0] if component_filter else None,
    )


def estimate_amd_broadphase_margin(
    query_radius: float,
    dat_gamma: float,
    cloth_contact_radius: float,
) -> float:
    return _effective_margin(query_radius, dat_gamma, cloth_contact_radius)
