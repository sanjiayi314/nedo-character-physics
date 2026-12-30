"""Bounded face-pair ABI for *existing* authored same-garment rest contacts.

Rows contain (registered cloth index, smaller and larger source triangle indices).
Never serialize primitive-wide blacklists: a vertex or edge can also belong to
another, non-exempt triangle. All dynamic policy is local to a single solve.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from dataclasses import replace
import numpy as np

_QUADS = np.asarray(list(combinations(range(6),4)),dtype=np.int64)
KEY = "ignored_self_pairs"
MAX_PAIRS = 256
MEMBER_BYTES = 4096 + MAX_PAIRS * 3 * 4


def rows(config, arrays):
    enabled = config.get("initial_overlap_exemption", False)
    if type(enabled) is not bool:
        raise ValueError("initial_overlap_exemption must be a boolean")
    if not enabled:
        if KEY in arrays or "initial_overlap_count" in config:
            raise ValueError("ignored_self_pairs supplied without explicit initial_overlap_exemption")
        return ()
    if KEY not in arrays:
        raise ValueError("missing ignored_self_pairs receipt")
    tab = np.asarray(arrays[KEY])
    if tab.dtype != np.dtype("<i4") or tab.ndim != 2 or tab.shape[1:] != (3,) or len(tab) > MAX_PAIRS:
        raise ValueError("ignored_self_pairs must be (<=256,3) little-endian int32")
    if type(config.get("initial_overlap_count")) is not int or config["initial_overlap_count"] != len(tab):
        raise ValueError("initial overlap receipt count mismatch")
    sizes = {}
    for k, cloth in enumerate(config["cloths"]):
        idx = cloth.get("index", k)
        if type(idx) is not int or idx < 0 or idx in sizes:
            raise ValueError("ambiguous cloth identity in overlap receipt")
        sizes[idx] = len(arrays[f"cloth_{idx}_faces"])
    out = tuple(tuple(map(int, row)) for row in tab)
    if any(i not in sizes or not 0 <= a < b < sizes[i] for i, a, b in out) or list(out) != sorted(set(out)):
        raise ValueError("ignored_self_pairs has noncanonical/duplicate/out-of-range IDs")
    return out


def checked_source_shapes(rest, first, faces):
    r, p, f = map(np.asarray, (rest, first, faces))
    if (r.ndim != 2 or r.shape[1:] != (3,) or p.shape != r.shape or
            not np.isfinite(r).all() or not np.isfinite(p).all() or
            f.dtype.kind not in "iu" or f.ndim != 2 or f.shape[1:] != (3,) or
            (f.size and (f.min() < 0 or f.max() >= len(r)))):
        raise ValueError("invalid rest/F0/topology for initial overlap receipt")
    return r, p, f


def bind_triangles(config, arrays, cloths):
    """Map exact local face IDs through sanitization; do not trust face order.

    No approximate correspondence: duplicate/removed triangles, welded
    noncoincident positions and stale rest/F0 witnesses are all rejected.
    """
    from .hybrid_solver import _triangles_intersect_exact
    result = []
    by_owner = defaultdict(list)
    for i, a, b in rows(config, arrays):
        by_owner[i].append((a, b))
    for c in cloths:
        if c.index not in by_owner:
            continue
        base = f"cloth_{c.index}_"
        r, p, f = checked_source_shapes(arrays[base+"rest"], arrays[base+"frames"][0], arrays[base+"faces"])
        san = c.sanitize
        by_face = defaultdict(int)
        for face in san.faces:
            by_face[tuple(sorted(map(int, face)))] += 1
        for a, b in by_owner.pop(c.index):
            source = f[[a,b]]
            mapped = san.sim_to_orig[source]
            resttri = san.vertices[mapped].astype(np.float64)
            f0tri = c.sim_frames_init[0, mapped].astype(np.float64)
            if (len(set(mapped.ravel().tolist())) != 6 or mapped.min() < 0 or
                    any(by_face[tuple(sorted(map(int, face)))] != 1 for face in mapped) or
                    not np.array_equal(resttri, r[source]) or not np.array_equal(f0tri, p[source]) or
                    not authored_path_ok(resttri,f0tri) or
                    not all(_triangles_intersect_exact(*tri.reshape(6,3),certify_separation=True) for tri in (resttri, f0tri))):
                raise ValueError("stale/ambiguous rest or F0 overlap identity after cloth sanitation")
            result.append(mapped + c.vert_slice.start)
    if by_owner:
        raise ValueError("unknown prepared cloth owner")
    return np.asarray(result, dtype=np.int64).reshape(-1,2,3)


def as_numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def solver_face_ids(pairs, faces):
    lut = {}
    for k, face in enumerate(faces):
        key = tuple(sorted(map(int,face)))
        lut[key] = k if key not in lut else -1
    found = []
    for pair in pairs:
        a,b = (lut.get(tuple(sorted(map(int,tri))), -1) for tri in pair)
        if a < 0 or b < 0 or a == b:
            raise ValueError("overlap face no longer uniquely identifiable after solver reordering")
        found.append(tuple(sorted((a,b))))
    if len(set(found)) != len(found):
        raise ValueError("overlap table aliases two prepared faces")
    return set(found)


def _same_material_contact(x, y):
    """Certificate that the entire segment is one injective affine motion.

    A coplanar fold can follow arbitrary common affine bending of its local
    frame (including rotations). At transverse crossings forbid expansion;
    both endpoint and all intermediate update maps must be nonsingular. No
    assumption that two triangles in the same pair always intersect safely.
    """
    a = x.reshape(6,3)
    b = y.reshape(6,3)
    a = a-a[0]; b = b-b[0]
    u,sv,vt = np.linalg.svd(a,full_matrices=False)
    rank = int(np.sum(sv > 1.e-12))
    if rank < 2:
        return False
    basis = vt[:rank]
    mapped = (u[:,:rank].T @ b) / sv[:rank,None]
    if np.max(np.abs((a @ basis.T) @ mapped - b)) > 1.e-12:
        return False
    # For any t in [0,1], s_min(I+t*D) >= 1 - ||D||. Refuse near-singular paths.
    if np.linalg.norm(mapped-basis,2) >= .75:
        return False
    return rank == 2 or np.linalg.norm(mapped,2) <= 1.0+1.e-12


def _rounded_common_motion(rest, old, new):
    """Float32 common bone motion, including chord interpolation between poses.

    Both endpoints must fit one nonexpansive map of the ORIGINAL six material
    points to within four storage ulps (absolute ceiling 0.5 micron), not an
    accumulating tolerance per substep. The path also needs an injectivity and
    an oriented-matroid certificate for all six points. Indeterminate near-zero
    determinants are refused, not treated as compatible.
    """
    r = rest.reshape(6,3)
    x, y = old.reshape(6,3),new.reshape(6,3)
    pts = r-r.mean(axis=0)
    u,sv,bt = np.linalg.svd(pts,full_matrices=False)
    # Rank-deficient/coplanar inputs use exact affine or exact swept opening only.
    if sv[-1] < 1.e-12:
        return False
    scale=max(float(np.max(np.abs(v))) for v in (r,x,y))
    tol=min(5.e-7,4.*float(np.spacing(np.float32(scale))))
    if not 0 < tol <= 5.e-7:
        return False
    maps=[]
    for endpoint in (x,y):
        centered = endpoint-endpoint.mean(axis=0)
        matrix = bt.T @ ((u.T @ centered)/sv[:,None])
        v,s,w=np.linalg.svd(matrix)
        if np.linalg.det(v@w)<=0 or s[-1] < .7:
            return False
        # Nearest nonexpansive map in spectral norm. Rotations have all s=1;
        # subframe blending can legitimately contract in the plane of rotation.
        matrix=(v*np.minimum(s,1.))@w
        if np.linalg.norm(pts@matrix-centered,axis=1).max()>tol:
            return False
        maps.append(matrix)
    if np.linalg.norm(maps[1]-maps[0],2)>=np.linalg.svd(maps[0],compute_uv=False)[-1]:
        return False
    # A continuous linearly interpolated orientation determinant is cubic.
    # The convex hull of its Bernstein coefficients bounds the entire sweep.
    r4,x4,y4=(p[_QUADS] for p in (r,x,y))
    ref=r4[:,1:]-r4[:,:1]
    a=x4[:,1:]-x4[:,:1]; b=y4[:,1:]-y4[:,:1]
    def det(i,j,k):
        return np.einsum("ij,ij->i",i[:,0],np.cross(j[:,1],k[:,2]))
    signed=np.sign(det(ref,ref,ref))
    err=256.*np.finfo(np.float64).eps*max(np.ptp(p,axis=0).max() for p in (r,x,y))**3
    coeffs=(det(a,a,a),(det(b,a,a)+det(a,b,a)+det(a,a,b))/3.,
            (det(a,b,b)+det(b,a,b)+det(b,b,a))/3.,det(b,b,b))
    return bool(all(np.all(c*signed > err) for c in coeffs))


def authored_path_ok(r,p):
    """First sample may not silently authorize a deeper starting crossing."""
    r,p=np.asarray(r,dtype=np.float64),np.asarray(p,dtype=np.float64)
    return (np.array_equal(r,p) or _same_material_contact(r,p) or
            _rounded_common_motion(r,r,p) or _translation_exit(r,p)[0])


def _cross3(a, b):
    """Fast 3D cross product along the last axis without np.cross moveaxis overhead."""
    return np.stack((
        a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
        a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
        a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
    ), axis=-1)


def _batch_axes(pairs):
    """Vectorized triangle SAT directions for (M, 2, 3, 3) pairs."""
    m = len(pairs)
    e = np.roll(pairs, -1, axis=2) - pairs
    n = _cross3(e[:, :, 0], e[:, :, 1])
    ee = _cross3(e[:, 0, :, None, :], e[:, 1, None, :, :]).reshape(m, 9, 3)
    ne0 = _cross3(n[:, 0:1, :], e[:, 0, :, :])
    ne1 = _cross3(n[:, 1:2, :], e[:, 1, :, :])
    axes = np.concatenate((n, ee, ne0, ne1), axis=1)
    norms = np.linalg.norm(axes, axis=-1)
    valid = norms > 1.e-15
    safe = np.where(valid, norms, 1.0)
    unit = np.where(valid[:, :, None], axes / safe[:, :, None], 0.0)
    return unit, valid


def _batch_gaps(pairs, axes):
    """Vectorized support gaps for (M, 2, 3, 3) pairs along (M, A, 3) axes."""
    m = len(pairs)
    proj = (pairs.reshape(m, 6, 3) @ np.swapaxes(axes, -1, -2)).reshape(m, 2, 3, axes.shape[1])
    a = proj[:, 0]
    b = proj[:, 1]
    return b.min(axis=1) - a.max(axis=1), a.min(axis=1) - b.max(axis=1)


def _batch_strict_halfspace_exit(old, new):
    """Vectorized _strict_halfspace_exit for (M, 2, 3, 3) arrays."""
    m = len(old)
    if m == 0:
        return np.zeros(0, dtype=bool)
    axes_o, valid_o = _batch_axes(old)
    axes_n, valid_n = _batch_axes(new)
    axes = np.concatenate((axes_o, axes_n), axis=1)
    valid = np.concatenate((valid_o, valid_n), axis=1)
    g0_ab, g0_ba = _batch_gaps(old, axes)
    g1_ab, g1_ba = _batch_gaps(new, axes)
    ok_ab = valid & (g0_ab >= 0.0) & (g1_ab > 1.e-9)
    ok_ba = valid & (g0_ba >= 0.0) & (g1_ba > 1.e-9)
    return np.any(ok_ab | ok_ba, axis=1)


def _batch_translation_exit(old, new):
    """Vectorized _translation_exit for (M, 2, 3, 3) arrays."""
    m = len(old)
    cert = np.zeros(m, dtype=bool)
    sep = np.zeros(m, dtype=bool)
    if m == 0:
        return cert, sep
    motion = new - old
    rigid = np.all(motion == motion[:, :, :1, :], axis=(1, 2, 3))
    idx = np.flatnonzero(rigid)
    if len(idx) == 0:
        return cert, sep
    old_r, new_r = old[idx], new[idx]
    axes, valid = _batch_axes(old_r)
    has_axes = np.any(valid, axis=1)
    g0_ab, g0_ba = _batch_gaps(old_r, axes)
    g1_ab, g1_ba = _batch_gaps(new_r, axes)
    g0 = np.concatenate((g0_ab, g0_ba), axis=1)
    g1 = np.concatenate((g1_ab, g1_ba), axis=1)
    v2 = np.concatenate((valid, valid), axis=1)
    g0_m = np.where(v2, g0, -np.inf)
    g1_m = np.where(v2, g1, -np.inf)
    g0_max = g0_m.max(axis=1, keepdims=True)
    ok = has_axes & np.any(v2 & (g0 == g0_max) & (g1 > g0), axis=1)
    cert[idx] = ok
    sep[idx] = ok & (g1_m.max(axis=1) > 1.e-9)
    return cert, sep


def _batch_same_material_contact(old, new):
    """Vectorized _same_material_contact for (M, 2, 3, 3) arrays."""
    m = len(old)
    out = np.zeros(m, dtype=bool)
    if m == 0:
        return out
    a = old.reshape(m, 6, 3)
    b = new.reshape(m, 6, 3)
    a = a - a[:, :1, :]
    b = b - b[:, :1, :]
    u, sv, vt = np.linalg.svd(a, full_matrices=False)
    ranks = np.sum(sv > 1.e-12, axis=1)
    for r in (2, 3):
        mask = ranks == r
        if not np.any(mask):
            continue
        u_r = u[mask, :, :r]
        sv_r = sv[mask, :r]
        basis = vt[mask, :r, :]
        a_r = a[mask]
        b_r = b[mask]
        mapped = (np.swapaxes(u_r, -1, -2) @ b_r) / sv_r[:, :, None]
        resid = np.max(np.abs((a_r @ np.swapaxes(basis, -1, -2)) @ mapped - b_r), axis=(1, 2))
        ok = resid <= 1.e-12
        if np.any(ok):
            sub_idx = np.flatnonzero(ok)
            diff_sv = np.linalg.svd(mapped[sub_idx] - basis[sub_idx], compute_uv=False)[:, 0]
            sub_ok = diff_sv < 0.75
            if r == 3 and np.any(sub_ok):
                m_sv = np.linalg.svd(mapped[sub_idx[sub_ok]], compute_uv=False)[:, 0]
                sub_ok[sub_ok] = m_sv <= 1.0 + 1.e-12
            ok[sub_idx] = sub_ok
        out[mask] = ok
    return out


def _axes(pair):
    """Triangle SAT directions, including valid extra axes for coplanar contact."""
    unit, valid = _batch_axes(np.asarray(pair, dtype=np.float64)[None])
    return list(unit[0, valid[0]])


def _gaps(pair, axes):
    a,b=pair @ axes.T
    return np.r_[b.min(axis=0)-a.max(axis=0), a.min(axis=0)-b.max(axis=0)]


def _strict_halfspace_exit(old, new):
    # Gap along a fixed axis is concave in t under linear vertex trajectories.
    return bool(_batch_strict_halfspace_exit(
        np.asarray(old, dtype=np.float64)[None],
        np.asarray(new, dtype=np.float64)[None])[0])


def _translation_exit(old, new):
    """Return (certified, separated) on a rigid relative translation.

    The intersection interval of two *convex* triangles under translation
    is a single interval in t (Minkowski difference). SAT support gaps are
    affine on this path. If one maximally separating signed support gap
    strictly increases, the minimum translational penetration cannot grow
    anywhere on the segment, even while proper intersection persists.
    """
    cert, sep = _batch_translation_exit(
        np.asarray(old, dtype=np.float64)[None],
        np.asarray(new, dtype=np.float64)[None])
    return bool(cert[0]), bool(sep[0])


def _vt_coincident(p,tri):
    # Barycentric containment plus independent plane distance.
    e=(tri[1:]-tri[:1]).T
    uv=np.linalg.lstsq(e,p-tri[0],rcond=None)[0]
    return (np.linalg.norm(tri[0]+e@uv-p)<=1.e-9 and min(uv)>=-1.e-10 and
            sum(uv)<=1.+1.e-10)


def _ee_coincident(a,b):
    d,e=a[1]-a[0],b[1]-b[0]
    def dist(p,q,v):
        return np.linalg.norm(p-q-v*np.clip(np.dot(p-q,v)/max(np.dot(v,v),1.e-30),0,1))
    if min(dist(p,q,v) for points,q,v in ((a,b[0],e),(b,a[0],d)) for p in points)<=1.e-9:
        return True
    uv=np.linalg.lstsq(np.array([d,-e]).T,b[0]-a[0],rcond=None)[0]
    return min(uv)>=0 and max(uv)<=1 and np.linalg.norm(a[0]+d*uv[0]-b[0]-e*uv[1])<=1.e-9


def _pseg(x,a,b):
    v=b-a
    return a+v*np.clip(np.dot(x-a,v)/max(float(np.dot(v,v)),1.e-30),0.,1.)


def _solve_2x2_gram(c0, c1, rhs):
    """Closed-form 2x2 normal-equation solver for min ||[c0, c1] @ uv - rhs||_2."""
    g00 = float(np.dot(c0, c0))
    g01 = float(np.dot(c0, c1))
    g11 = float(np.dot(c1, c1))
    det = g00 * g11 - g01 * g01
    if det <= 1.e-24 * g00 * g11 or det <= 1.e-30:
        return None
    r0 = float(np.dot(c0, rhs))
    r1 = float(np.dot(c1, rhs))
    inv = 1.0 / det
    return (g11 * r0 - g01 * r1) * inv, (g00 * r1 - g01 * r0) * inv


def _feature_gap_vector(a,b):
    """Closest A->B witness of a point/triangle or two segments (convex features)."""
    if len(a)==1:
        p=a[0]
        b0=b[0]
        e0=b[1]-b0; e1=b[2]-b0
        uv=_solve_2x2_gram(e0, e1, p-b0)
        if uv is not None and uv[0]>=0. and uv[1]>=0. and uv[0]+uv[1]<=1.:
            return b0+e0*uv[0]+e1*uv[1]-p
        c0=_pseg(p,b0,b[1])-p
        c1=_pseg(p,b[1],b[2])-p
        c2=_pseg(p,b[2],b0)-p
        n0=float(np.dot(c0,c0)); n1=float(np.dot(c1,c1)); n2=float(np.dot(c2,c2))
        if n0<=n1 and n0<=n2:
            return c0
        return c1 if n1<=n2 else c2
    d,e=a[1]-a[0],b[1]-b[0]
    uv=_solve_2x2_gram(d, -e, b[0]-a[0])
    c0=_pseg(a[0],b[0],b[1])-a[0]
    c1=_pseg(a[1],b[0],b[1])-a[1]
    c2=b[0]-_pseg(b[0],a[0],a[1])
    c3=b[1]-_pseg(b[1],a[0],a[1])
    best=c0; best_n=float(np.dot(c0,c0))
    for c in (c1,c2,c3):
        cn=float(np.dot(c,c))
        if cn<best_n:
            best=c; best_n=cn
    if uv is not None and 0.<=uv[0]<=1. and 0.<=uv[1]<=1.:
        ci=b[0]+e*uv[1]-a[0]-d*uv[0]
        if float(np.dot(ci,ci))<best_n:
            best=ci
    return best


def _batch_pseg(x, a, b):
    v = b - a
    denom = np.maximum(np.einsum("ij,ij->i", v, v), 1.e-30)
    t = np.clip(np.einsum("ij,ij->i", x - a, v) / denom, 0.0, 1.0)
    return a + v * t[:, None]


def _batch_vt_gap_vectors(p, b):
    """Vectorized point-to-triangle closest A->B vectors for p:(K,3), b:(K,3,3)."""
    b0, b1, b2 = b[:, 0], b[:, 1], b[:, 2]
    e0 = b1 - b0
    e1 = b2 - b0
    rhs = p - b0
    g00 = np.einsum("ij,ij->i", e0, e0)
    g01 = np.einsum("ij,ij->i", e0, e1)
    g11 = np.einsum("ij,ij->i", e1, e1)
    det = g00 * g11 - g01 * g01
    well = (det > 1.e-24 * g00 * g11) & (det > 1.e-30)
    safe_det = np.where(well, det, 1.0)
    r0 = np.einsum("ij,ij->i", e0, rhs)
    r1 = np.einsum("ij,ij->i", e1, rhs)
    u = (g11 * r0 - g01 * r1) / safe_det
    v = (g00 * r1 - g01 * r0) / safe_det
    inside = well & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
    out = b0 + e0 * u[:, None] + e1 * v[:, None] - p
    out_idx = np.flatnonzero(~inside)
    if len(out_idx):
        po = p[out_idx]
        q0, q1, q2 = b0[out_idx], b1[out_idx], b2[out_idx]
        c0 = _batch_pseg(po, q0, q1) - po
        c1 = _batch_pseg(po, q1, q2) - po
        c2 = _batch_pseg(po, q2, q0) - po
        n0 = np.einsum("ij,ij->i", c0, c0)
        n1 = np.einsum("ij,ij->i", c1, c1)
        n2 = np.einsum("ij,ij->i", c2, c2)
        best = np.where((n0 <= n1)[:, None], c0, c1)
        best_n = np.minimum(n0, n1)
        best = np.where((n2 < best_n)[:, None], c2, best)
        out[out_idx] = best
    return out


def _batch_ee_gap_vectors(a, b):
    """Vectorized segment-to-segment closest A->B vectors for a:(K,2,3), b:(K,2,3)."""
    a0, a1 = a[:, 0], a[:, 1]
    b0, b1 = b[:, 0], b[:, 1]
    d = a1 - a0
    e = b1 - b0
    neg_e = -e
    rhs = b0 - a0
    g00 = np.einsum("ij,ij->i", d, d)
    g01 = np.einsum("ij,ij->i", d, neg_e)
    g11 = np.einsum("ij,ij->i", neg_e, neg_e)
    det = g00 * g11 - g01 * g01
    well = (det > 1.e-24 * g00 * g11) & (det > 1.e-30)
    safe_det = np.where(well, det, 1.0)
    r0 = np.einsum("ij,ij->i", d, rhs)
    r1 = np.einsum("ij,ij->i", neg_e, rhs)
    u = (g11 * r0 - g01 * r1) / safe_det
    v = (g00 * r1 - g01 * r0) / safe_det
    inside = well & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)

    c0 = _batch_pseg(a0, b0, b1) - a0
    c1 = _batch_pseg(a1, b0, b1) - a1
    c2 = b0 - _batch_pseg(b0, a0, a1)
    c3 = b1 - _batch_pseg(b1, a0, a1)
    best = c0
    best_n = np.einsum("ij,ij->i", c0, c0)
    for c in (c1, c2, c3):
        cn = np.einsum("ij,ij->i", c, c)
        take = cn < best_n
        best = np.where(take[:, None], c, best)
        best_n = np.where(take, cn, best_n)
    if np.any(inside):
        ci = b0 + e * v[:, None] - a0 - d * u[:, None]
        ci_n = np.einsum("ij,ij->i", ci, ci)
        take = inside & (ci_n < best_n)
        best = np.where(take[:, None], ci, best)
    return best


def _certified_clear_feature(x,y,a,b,radius):
    # Separating plane supported at the closest feature pair. min projection
    # is concave, max is convex in t, so a single axis at both endpoints gives
    # a strict lower bound for the full segment (including its interior).
    axis=_feature_gap_vector(x[a],x[b]); length=np.linalg.norm(axis)
    if length<=radius:
        return False
    axis/=length
    return min((u[b]@axis).min()-(u[a]@axis).max() for u in (x,y)) > radius+1.e-10


class OverlapDAT:
    """Proposal-local exception, NOT a permanent broadphase/VT/EE exclusion.

    Reused snapshots contain ALL contacts. Only features whose entire ownership
    is one authorized pair are omitted, only on an unchanged (translated)
    six-vertex stencil. Other proposals run standard DAT. Check its actual
    clipped output because independent vertex truncation can change the shape.
    Unsafe/worsening relative deformation fails closed before publication.
    """
    def __init__(self, base, model, pairs, initial):
        self.base = base
        self.pairs = np.asarray(pairs,dtype=np.int64)
        self.active = np.ones(len(self.pairs), dtype=bool)
        faces, edges = as_numpy(model.faces), as_numpy(model.edges)
        rest = as_numpy(initial).astype(np.float64)
        self.reference = rest[self.pairs].copy()
        n_pairs = len(self.pairs)
        if n_pairs:
            r_flat = self.reference.reshape(n_pairs, 6, 3)
            self._ref_pts = r_flat - r_flat.mean(axis=1, keepdims=True)
            self._ref_u, self._ref_sv, self._ref_bt = np.linalg.svd(self._ref_pts, full_matrices=False)
            self._ref_valid = self._ref_sv[:, -1] >= 1.e-12
            r4 = r_flat[:, _QUADS]
            ref_e = r4[:, :, 1:] - r4[:, :, :1]
            ref_det = np.einsum("nqd,nqd->nq", ref_e[:, :, 0], np.cross(ref_e[:, :, 1], ref_e[:, :, 2]))
            self._ref_signed = np.sign(ref_det)
            self._ref_max_abs = np.max(np.abs(r_flat), axis=(1, 2))
            self._ref_ptp_max = np.ptp(r_flat, axis=1).max(axis=1)
        else:
            self._ref_pts = np.empty((0, 6, 3), dtype=np.float64)
            self._ref_u = np.empty((0, 6, 3), dtype=np.float64)
            self._ref_sv = np.empty((0, 3), dtype=np.float64)
            self._ref_bt = np.empty((0, 3, 3), dtype=np.float64)
            self._ref_valid = np.empty((0,), dtype=bool)
            self._ref_signed = np.empty((0, len(_QUADS)), dtype=np.float64)
            self._ref_max_abs = np.empty((0,), dtype=np.float64)
            self._ref_ptp_max = np.empty((0,), dtype=np.float64)
        owners_v, owners_e = defaultdict(set),defaultdict(set)
        edge_id = {tuple(sorted(map(int,e))): k for k,e in enumerate(edges)}
        for i, tri in enumerate(faces):
            for a,b in zip(tri,np.roll(tri,-1)):
                owners_v[int(a)].add(i)
                owners_e[tuple(sorted((int(a),int(b))))].add(i)
        lut = {tuple(sorted(map(int,f))):i for i,f in enumerate(faces)}
        self.nf,self.ne = len(faces),len(edges)
        self.vtk,self.eek,self.features = [],[],[]
        self.contact_radius=float(getattr(getattr(model,"config",None),"cloth_contact_radius",0.0))
        vt_pair, vt_key, vt_a, vt_b, vt_band = [], [], [], [], []
        ee_pair, ee_key, ee_a, ee_b, ee_band = [], [], [], [], []
        for pair_idx, pair in enumerate(self.pairs):
            i,j = (lut[tuple(sorted(map(int,f)))] for f in pair)
            vk,ek,features = [],[],[]
            local={int(v):k for k,v in enumerate(pair.ravel())}
            material=rest[pair].reshape(6,3)
            def feature(kind,key,a,b):
                a,b=[local[int(v)] for v in a],[local[int(v)] for v in b]
                gap=np.linalg.norm(_feature_gap_vector(material[a],material[b]))
                in_band=bool(gap<=self.contact_radius)
                features.append((kind,key,a,b,in_band))
                if kind=="vt":
                    vt_pair.append(pair_idx); vt_key.append(key); vt_a.append(a[0]); vt_b.append(b); vt_band.append(in_band)
                else:
                    ee_pair.append(pair_idx); ee_key.append(key); ee_a.append(a); ee_b.append(b); ee_band.append(in_band)
            for a,b in ((i,j),(j,i)):
                for v in faces[a]:
                    if owners_v[int(v)] == {a}:
                        key=int(v)*self.nf+b
                        feature("vt",key,[v],faces[b])
                        if _vt_coincident(rest[v],rest[faces[b]]):
                            vk.append(key)
            for a,b in zip(faces[i],np.roll(faces[i],-1)):
                ea=tuple(sorted((int(a),int(b))))
                for c,d in zip(faces[j],np.roll(faces[j],-1)):
                    eb=tuple(sorted((int(c),int(d))))
                    if owners_e[ea] == {i} and owners_e[eb] == {j}:
                        x,y=sorted((edge_id[ea],edge_id[eb]))
                        key=x*self.ne+y
                        feature("ee",key,ea,eb)
                        if _ee_coincident(rest[list(ea)],rest[list(eb)]):
                            ek.append(key)
            self.vtk.append(vk)
            self.eek.append(ek)
            self.features.append(features)
        self._vt_pair = np.asarray(vt_pair, dtype=np.int64)
        self._vt_key = np.asarray(vt_key, dtype=np.int64)
        self._vt_a = np.asarray(vt_a, dtype=np.int64)
        self._vt_b = np.asarray(vt_b, dtype=np.int64).reshape(-1, 3)
        self._vt_band = np.asarray(vt_band, dtype=bool)
        self._ee_pair = np.asarray(ee_pair, dtype=np.int64)
        self._ee_key = np.asarray(ee_key, dtype=np.int64)
        self._ee_a = np.asarray(ee_a, dtype=np.int64).reshape(-1, 2)
        self._ee_b = np.asarray(ee_b, dtype=np.int64).reshape(-1, 2)
        self._ee_band = np.asarray(ee_band, dtype=bool)

    def _batch_rounded_common_motion(self, indices, old, new):
        """Vectorized _rounded_common_motion using precomputed reference SVD and quad signs."""
        m = len(indices)
        out = np.zeros(m, dtype=bool)
        if m == 0:
            return out
        valid = self._ref_valid[indices]
        sub = np.flatnonzero(valid)
        if len(sub) == 0:
            return out
        iv = indices[sub]
        x = old[sub].reshape(len(sub), 6, 3)
        y = new[sub].reshape(len(sub), 6, 3)
        scale = np.maximum(
            self._ref_max_abs[iv],
            np.maximum(np.max(np.abs(x), axis=(1, 2)), np.max(np.abs(y), axis=(1, 2))),
        )
        tol = np.minimum(5.e-7, 4.0 * np.spacing(scale.astype(np.float32)).astype(np.float64))
        ok = (tol > 0.0) & (tol <= 5.e-7)
        if not np.any(ok):
            return out

        k_idx = np.flatnonzero(ok)
        iv_k = iv[k_idx]
        x_k, y_k, tol_k = x[k_idx], y[k_idx], tol[k_idx]
        pts = self._ref_pts[iv_k]
        u_t = np.swapaxes(self._ref_u[iv_k], -1, -2)
        sv = self._ref_sv[iv_k][:, :, None]
        bt_t = np.swapaxes(self._ref_bt[iv_k], -1, -2)

        # Endpoint 0 (old)
        cx = x_k - x_k.mean(axis=1, keepdims=True)
        mx = bt_t @ ((u_t @ cx) / sv)
        vx, sx, wx = np.linalg.svd(mx)
        ok_k = (np.linalg.det(vx @ wx) > 0.0) & (sx[:, -1] >= 0.7)
        mx = (vx * np.minimum(sx, 1.0)[:, None, :]) @ wx
        ok_k &= np.linalg.norm(pts @ mx - cx, axis=2).max(axis=1) <= tol_k
        if not np.any(ok_k):
            return out

        # Narrow to survivors for endpoint 1 (new)
        s1 = np.flatnonzero(ok_k)
        iv_1 = iv_k[s1]
        x_1, y_1, tol_1 = x_k[s1], y_k[s1], tol_k[s1]
        pts_1, u_t1, sv_1, bt_t1 = pts[s1], u_t[s1], sv[s1], bt_t[s1]
        mx_1 = mx[s1]

        cy = y_1 - y_1.mean(axis=1, keepdims=True)
        my = bt_t1 @ ((u_t1 @ cy) / sv_1)
        vy, sy, wy = np.linalg.svd(my)
        ok_1 = (np.linalg.det(vy @ wy) > 0.0) & (sy[:, -1] >= 0.7)
        my = (vy * np.minimum(sy, 1.0)[:, None, :]) @ wy
        ok_1 &= np.linalg.norm(pts_1 @ my - cy, axis=2).max(axis=1) <= tol_1
        if not np.any(ok_1):
            return out

        s2 = np.flatnonzero(ok_1)
        mx_2, my_2 = mx_1[s2], my[s2]
        diff_norm = np.linalg.svd(my_2 - mx_2, compute_uv=False)[:, 0]
        min_sv0 = np.linalg.svd(mx_2, compute_uv=False)[:, -1]
        ok_2 = diff_norm < min_sv0
        if not np.any(ok_2):
            return out

        s3 = np.flatnonzero(ok_2)
        iv_3 = iv_1[s2[s3]]
        x_3, y_3 = x_1[s2[s3]], y_1[s2[s3]]
        x4 = x_3[:, _QUADS]
        y4 = y_3[:, _QUADS]
        a = x4[:, :, 1:] - x4[:, :, :1]
        b = y4[:, :, 1:] - y4[:, :, :1]

        a0, a1, a2 = a[:, :, 0], a[:, :, 1], a[:, :, 2]
        b0, b1, b2 = b[:, :, 0], b[:, :, 1], b[:, :, 2]
        a1xa2 = _cross3(a1, a2)
        b1xb2 = _cross3(b1, b2)

        def dot3(u, v):
            return u[..., 0] * v[..., 0] + u[..., 1] * v[..., 1] + u[..., 2] * v[..., 2]

        signed = self._ref_signed[iv_3]
        ptp_max = np.maximum(
            self._ref_ptp_max[iv_3],
            np.maximum(np.ptp(x_3, axis=1).max(axis=1), np.ptp(y_3, axis=1).max(axis=1)),
        )
        err = (256.0 * np.finfo(np.float64).eps * (ptp_max ** 3))[:, None]
        c0 = dot3(a0, a1xa2)
        ok_3 = np.all(c0 * signed > err, axis=1)
        if np.any(ok_3):
            b1xa2 = _cross3(b1, a2)
            a1xb2 = _cross3(a1, b2)
            c1 = (dot3(b0, a1xa2) + dot3(a0, b1xa2) + dot3(a0, a1xb2)) / 3.0
            ok_3 &= np.all(c1 * signed > err, axis=1)
            if np.any(ok_3):
                c2 = (dot3(a0, b1xb2) + dot3(b0, a1xb2) + dot3(b0, b1xa2)) / 3.0
                ok_3 &= np.all(c2 * signed > err, axis=1)
            if np.any(ok_3):
                c3 = dot3(b0, b1xb2)
                ok_3 &= np.all(c3 * signed > err, axis=1)
        out[sub[k_idx[s1[s2[s3[ok_3]]]]]] = True
        return out

    def __getattr__(self,name):
        if name.startswith("project"):
            raise AttributeError(name)
        return getattr(self.base,name)

    def _coords(self, tensor):
        # Copy only the tiny whitelisted stencils from device, never full state.
        import torch
        ix=torch.as_tensor(self.pairs,dtype=torch.long,device=tensor.device)
        return as_numpy(tensor[ix]).astype(np.float64)

    def certified_exclusions_coords(self,old,new):
        """Certify sparse primitive keys for one proposal only (CPU or native gather)."""
        old,new = np.asarray(old,dtype=np.float64),np.asarray(new,dtype=np.float64)
        if old.shape != self.reference.shape or new.shape != old.shape or not np.isfinite(old).all() or not np.isfinite(new).all():
            raise ValueError("invalid initial overlap proposal coordinates")
        if not np.any(self.active):
            return [], []
        shift=(new-old).reshape(len(old),6,3)
        unchanged=(shift == shift[:,:1]).all(axis=(1,2))
        skip=np.flatnonzero(self.active & unchanged)
        drop_v=[k for i in skip for k in self.vtk[i]]
        drop_e=[k for i in skip for k in self.eek[i]]
        moving=np.flatnonzero(self.active & ~unchanged)
        if len(moving) == 0:
            return drop_v, drop_e

        old_m, new_m = old[moving], new[moving]
        common = _batch_same_material_contact(old_m, new_m)
        nc = np.flatnonzero(~common)
        if len(nc):
            common[nc] = self._batch_rounded_common_motion(moving[nc], old_m[nc], new_m[nc])
        exiting = np.zeros(len(moving), dtype=bool)
        nc = np.flatnonzero(~common)
        if len(nc):
            t_cert, _ = _batch_translation_exit(old_m[nc], new_m[nc])
            exiting[nc] = t_cert
            nt = nc[~t_cert]
            if len(nt):
                exiting[nt] = _batch_strict_halfspace_exit(old_m[nt], new_m[nt])

        ok_mask = common | exiting
        if not np.any(ok_mask):
            return drop_v, drop_e

        n_pairs = len(self.pairs)
        pair_ok = np.zeros(n_pairs, dtype=bool)
        pair_common = np.zeros(n_pairs, dtype=bool)
        pair_ok[moving[ok_mask]] = True
        pair_common[moving[common]] = True

        old_f = old.reshape(n_pairs, 6, 3)
        new_f = new.reshape(n_pairs, 6, 3)
        radius = self.contact_radius

        if len(self._vt_pair):
            fm = pair_ok[self._vt_pair]
            if np.any(fm):
                fi = np.flatnonzero(fm)
                fp = self._vt_pair[fi]
                is_common = pair_common[fp]
                in_band = self._vt_band[fi]
                live_band = in_band & is_common
                need_gap = ~live_band
                if np.any(need_gap):
                    gi = np.flatnonzero(need_gap)
                    gp = fp[gi]
                    xp = old_f[gp, self._vt_a[fi[gi]]]
                    xb = old_f[gp[:, None], self._vt_b[fi[gi]]]
                    axis = _batch_vt_gap_vectors(xp, xb)
                    length = np.linalg.norm(axis, axis=1)
                    band_ok = in_band[gi] & (length <= radius + 1.e-10)
                    live_band[gi] |= band_ok
                    need_clear = ~band_ok & (length > radius)
                    if np.any(need_clear):
                        ci = np.flatnonzero(need_clear)
                        cp = gp[ci]
                        uaxis = axis[ci] / length[ci, None]
                        yp = new_f[cp, self._vt_a[fi[gi[ci]]]]
                        yb = new_f[cp[:, None], self._vt_b[fi[gi[ci]]]]
                        gx = np.einsum("kvc,kc->kv", xb[ci], uaxis).min(axis=1) - np.einsum("kc,kc->k", xp[ci], uaxis)
                        gy = np.einsum("kvc,kc->kv", yb, uaxis).min(axis=1) - np.einsum("kc,kc->k", yp, uaxis)
                        live_band[gi[ci]] |= np.minimum(gx, gy) > radius + 1.e-10
                if np.any(live_band):
                    drop_v.extend(self._vt_key[fi[live_band]].tolist())

        if len(self._ee_pair):
            fm = pair_ok[self._ee_pair]
            if np.any(fm):
                fi = np.flatnonzero(fm)
                fp = self._ee_pair[fi]
                is_common = pair_common[fp]
                in_band = self._ee_band[fi]
                live_band = in_band & is_common
                need_gap = ~live_band
                if np.any(need_gap):
                    gi = np.flatnonzero(need_gap)
                    gp = fp[gi]
                    xa = old_f[gp[:, None], self._ee_a[fi[gi]]]
                    xb = old_f[gp[:, None], self._ee_b[fi[gi]]]
                    axis = _batch_ee_gap_vectors(xa, xb)
                    length = np.linalg.norm(axis, axis=1)
                    band_ok = in_band[gi] & (length <= radius + 1.e-10)
                    live_band[gi] |= band_ok
                    need_clear = ~band_ok & (length > radius)
                    if np.any(need_clear):
                        ci = np.flatnonzero(need_clear)
                        cp = gp[ci]
                        uaxis = axis[ci] / length[ci, None]
                        ya = new_f[cp[:, None], self._ee_a[fi[gi[ci]]]]
                        yb = new_f[cp[:, None], self._ee_b[fi[gi[ci]]]]
                        gx = (np.einsum("kvc,kc->kv", xb[ci], uaxis).min(axis=1)
                              - np.einsum("kvc,kc->kv", xa[ci], uaxis).max(axis=1))
                        gy = (np.einsum("kvc,kc->kv", yb, uaxis).min(axis=1)
                              - np.einsum("kvc,kc->kv", ya, uaxis).max(axis=1))
                        live_band[gi[ci]] |= np.minimum(gx, gy) > radius + 1.e-10
                if np.any(live_band):
                    drop_e.extend(self._ee_key[fi[live_band]].tolist())

        return drop_v,drop_e

    def certified_exclusions(self,proposed,current):
        return self.certified_exclusions_coords(self._coords(current),self._coords(proposed))

    def certify_accepted_coords(self,old,accepted):
        """Check actual accepted geometry, then commit the monotonic retirement mask."""
        old,accepted = np.asarray(old,dtype=np.float64),np.asarray(accepted,dtype=np.float64)
        if old.shape != self.reference.shape or accepted.shape != old.shape or not np.isfinite(old).all() or not np.isfinite(accepted).all():
            raise ValueError("invalid initial overlap acceptance coordinates")
        d = (accepted - old).reshape(len(old), 6, 3)
        changed = ~(d == d[:, :1]).all(axis=(1, 2))
        if not np.any(changed):
            return
        active = self.active.copy()
        retired_idx = np.flatnonzero((~active) & changed)
        if len(retired_idx):
            if not np.all(_batch_strict_halfspace_exit(old[retired_idx], accepted[retired_idx])):
                raise ValueError("new dynamic crossing of retired initial overlap; cache not accepted")
        active_idx = np.flatnonzero(active & changed)
        if len(active_idx):
            old_a, acc_a = old[active_idx], accepted[active_idx]
            common = _batch_same_material_contact(old_a, acc_a)
            nc = np.flatnonzero(~common)
            if len(nc):
                common[nc] = self._batch_rounded_common_motion(active_idx[nc], old_a[nc], acc_a[nc])
            rem = np.flatnonzero(~common)
            if len(rem):
                t_cert, t_sep = _batch_translation_exit(old_a[rem], acc_a[rem])
                if np.any(t_cert):
                    active[active_idx[rem[t_cert]]] = ~t_sep[t_cert]
                nt = rem[~t_cert]
                if len(nt):
                    if not np.all(_batch_strict_halfspace_exit(old_a[nt], acc_a[nt])):
                        raise ValueError("initial overlap: changed contact cannot certify non-worsening swept geometry")
                    active[active_idx[nt]] = False
        self.active[:] = active

    def certify_retired_trajectory(self, start, history):
        """Batch-verify a retired substep trajectory of shape (S, N, 2, 3, 3)."""
        if np.any(self.active):
            raise ValueError("batch retired verification requires all initial overlap pairs to be retired")
        start = np.asarray(start, dtype=np.float64)
        history = np.asarray(history, dtype=np.float64)
        if (start.shape != self.reference.shape or history.ndim != 5
                or history.shape[1:] != self.reference.shape
                or not np.isfinite(start).all() or not np.isfinite(history).all()):
            raise ValueError("invalid retired overlap trajectory coordinates")
        steps = len(history)
        if steps == 0:
            return
        olds = np.empty_like(history)
        olds[0] = start
        if steps > 1:
            olds[1:] = history[:-1]
        d = (history - olds).reshape(steps, len(self.pairs), 6, 3)
        changed = ~(d == d[:, :, :1, :]).all(axis=(2, 3))
        if np.any(changed):
            if not np.all(_batch_strict_halfspace_exit(olds[changed], history[changed])):
                raise ValueError("new dynamic crossing of retired initial overlap; cache not accepted")

    def certify_accepted(self,current,accepted):
        self.certify_accepted_coords(self._coords(current),self._coords(accepted))

    def project(self,snapshot,proposed,current,**kwargs):
        import torch
        if kwargs.get("pair_counts") is not None:
            raise ValueError("initial overlap requires exact unpacked VT/EE contact buffers")
        old=self._coords(current)
        new=self._coords(proposed)
        drop_v,drop_e=self.certified_exclusions_coords(old,new)
        if drop_v or drop_e:
            contacts=snapshot.contacts
            def keep(keys, excluded):
                if not excluded:
                    return torch.ones_like(keys,dtype=torch.bool)
                return ~torch.isin(keys,torch.as_tensor(excluded,dtype=torch.int64,device=keys.device))
            vk=contacts.vertex_ids.long()*self.nf+contacts.face_ids.long()
            a,b=contacts.edge_a.long(),contacts.edge_b.long()
            ek=torch.minimum(a,b)*self.ne+torch.maximum(a,b)
            contacts=contacts.select(keep(vk,drop_v),keep(ek,drop_e))
            snapshot=replace(snapshot,contacts=contacts)
        out=self.base.project(snapshot,proposed,current,**kwargs)
        self.certify_accepted_coords(old,self._coords(out.positions))
        return out
