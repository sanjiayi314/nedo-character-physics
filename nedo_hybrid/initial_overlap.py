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


def _axes(pair):
    """Triangle SAT directions, including valid extra axes for coplanar contact."""
    e = np.roll(pair,-1,axis=1)-pair
    n0,n1 = np.cross(e[:,0],e[:,1])
    axes = [n0,n1, *(np.cross(a,b) for a in e[0] for b in e[1])]
    axes.extend(np.cross(nrm, edge) for nrm,edges in ((n0,e[0]),(n1,e[1])) for edge in edges)
    return [n/np.linalg.norm(n) for n in axes if np.linalg.norm(n)>1.e-15]


def _gaps(pair, axes):
    a,b=pair @ axes.T
    return np.r_[b.min(axis=0)-a.max(axis=0), a.min(axis=0)-b.max(axis=0)]


def _strict_halfspace_exit(old, new):
    # Gap along a fixed axis is concave in t under linear vertex trajectories.
    axes=np.asarray(_axes(old)+_axes(new))
    if not len(axes):
        return False
    return bool(np.any((_gaps(old,axes)>=0) & (_gaps(new,axes)>1.e-9)))


def _translation_exit(old, new):
    """Return (certified, separated) on a rigid relative translation.

    The intersection interval of two *convex* triangles under translation
    is a single interval in t (Minkowski difference). SAT support gaps are
    affine on this path. If one maximally separating signed support gap
    strictly increases, the minimum translational penetration cannot grow
    anywhere on the segment, even while proper intersection persists.
    """
    motion = new-old
    if not np.all(motion == motion[:,:1]):
        return False,False
    axes=np.asarray(_axes(old))
    if not len(axes):
        return False,False
    g0,g1 = _gaps(old,axes),_gaps(new,axes)
    if not np.any((g0 == g0.max()) & (g1 > g0)):
        return False,False
    return True, bool(g1.max()>1.e-9)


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


def _feature_gap_vector(a,b):
    """Closest A->B witness of a point/triangle or two segments (convex features)."""
    if len(a)==1:
        p=a[0]
        e=(b[1:]-b[:1]).T
        uv=np.linalg.lstsq(e,p-b[0],rcond=None)[0]
        if uv.min()>=0. and uv.sum()<=1.:
            return b[0]+e@uv-p
        return min((_pseg(p,q,r)-p for q,r in zip(b,np.roll(b,-1,axis=0))),key=np.linalg.norm)
    d,e=a[1]-a[0],b[1]-b[0]
    uv=np.linalg.lstsq(np.array([d,-e]).T,b[0]-a[0],rcond=None)[0]
    candidates=[_pseg(p,*b)-p for p in a]+[q-_pseg(q,*a) for q in b]
    if uv.min()>=0 and uv.max()<=1:
        candidates.append(b[0]+e*uv[1]-a[0]-d*uv[0])
    return min(candidates,key=np.linalg.norm)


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
        for pair in self.pairs:
            i,j = (lut[tuple(sorted(map(int,f)))] for f in pair)
            vk,ek,features = [],[],[]
            local={int(v):k for k,v in enumerate(pair.ravel())}
            material=rest[pair].reshape(6,3)
            def feature(kind,key,a,b):
                a,b=[local[int(v)] for v in a],[local[int(v)] for v in b]
                gap=np.linalg.norm(_feature_gap_vector(material[a],material[b]))
                features.append((kind,key,a,b,gap<=self.contact_radius))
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
        shift=(new-old).reshape(len(old),6,3)
        unchanged=(shift == shift[:,:1]).all(axis=(1,2))
        skip=np.flatnonzero(self.active & unchanged)
        drop_v=[k for i in skip for k in self.vtk[i]]
        drop_e=[k for i in skip for k in self.eek[i]]
        for i in np.flatnonzero(self.active & ~unchanged):
            x,y=old[i],new[i]
            common=(_same_material_contact(x,y) or _rounded_common_motion(self.reference[i],x,y))
            exiting=not common and (_translation_exit(x,y)[0] or _strict_halfspace_exit(x,y))
            if not (common or exiting):
                continue
            xx,yy=x.reshape(6,3),y.reshape(6,3)
            for kind,key,a,b,in_band in self.features[i]:
                # A rigid relative exit with a strictly increasing separating
                # axis may need to traverse *existing* overlap features.
                # Require the exact primitive's original and current contact
                # band, or a swept-clear proof. Never exempt an unrelated or
                # newly touching primitive pair just because its owner face
                # participates in an authored fold.
                live_band=in_band and (common or np.linalg.norm(_feature_gap_vector(xx[a],xx[b]))<=self.contact_radius+1.e-10)
                if live_band or _certified_clear_feature(xx,yy,a,b,self.contact_radius):
                    (drop_v if kind=="vt" else drop_e).append(key)
        return drop_v,drop_e

    def certified_exclusions(self,proposed,current):
        return self.certified_exclusions_coords(self._coords(current),self._coords(proposed))

    def certify_accepted_coords(self,old,accepted):
        """Check actual accepted geometry, then commit the monotonic retirement mask."""
        old,accepted = np.asarray(old,dtype=np.float64),np.asarray(accepted,dtype=np.float64)
        if old.shape != self.reference.shape or accepted.shape != old.shape or not np.isfinite(old).all() or not np.isfinite(accepted).all():
            raise ValueError("invalid initial overlap acceptance coordinates")
        active = self.active.copy()
        for i,(x,y) in enumerate(zip(old,accepted)):
            d=(y-x).reshape(6,3)
            if (d == d[:1]).all():
                continue
            if active[i]:
                if _same_material_contact(x,y) or _rounded_common_motion(self.reference[i],x,y):
                    continue
                cert, separated = _translation_exit(x,y)
                if cert:
                    active[i] = not separated
                elif _strict_halfspace_exit(x,y):
                    active[i] = False
                else:
                    raise ValueError("initial overlap: changed contact cannot certify non-worsening swept geometry")
            elif not _strict_halfspace_exit(x,y):
                raise ValueError("new dynamic crossing of retired initial overlap; cache not accepted")
        self.active[:] = active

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
