# SPDX-License-Identifier: Apache-2.0
"""Optional M5 corner-normal transport (pure NumPy, no Blender side effects).

The rest and current coordinates must share a genuine immutable polygon-loop
identity.  All computations use complete smooth fans, split at explicit sharp,
UV/seam and flat face boundaries.  A fan-local geometric co-rotation preserves
rigid twist; a shortest-arc correction aligns its area-weighted normal to the
actual current fan.  Any target fan with ambiguous geometry is left untouched,
and failure is returned, not replaced with made-up normals.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _unit(v, scale=1.0):
    n = float(_norm(v))
    if not np.isfinite(n) or n <= max(1e-30, scale * 1e-12):
        raise ValueError("degenerate vector")
    return v / n


def shortest_rotation(a, b):
    """Proper shortest rotation for unit directions; exact antiparallel is ambiguous."""
    a = _unit(np.asarray(a, dtype=np.float64))
    b = _unit(np.asarray(b, dtype=np.float64))
    c = float(np.clip(a @ b, -1.0, 1.0))
    v = np.cross(a, b)
    if c <= -1.0 + 1e-10:
        raise ValueError("antiparallel shortest-arc correction")
    K = np.array([[0., -v[2], v[1]], [v[2], 0., -v[0]], [-v[1], v[0], 0.]])
    return np.eye(3) + K + K @ K / (1.0 + c)


@dataclass(frozen=True)
class Fans:
    vertex_count: int
    loop_vertices: np.ndarray
    face_starts: np.ndarray
    face_sizes: np.ndarray
    loop_faces: np.ndarray
    loop_prev: np.ndarray
    loop_next: np.ndarray
    members: tuple[np.ndarray, ...]
    target: tuple[int, ...]


def build_fans(vertex_count, loop_vertices, face_starts, face_sizes, face_smooth,
               *, sharp_edges=(), seam_edges=(), corner_uv_layers=(),
               target_vertices=None, target_corners=None):
    """Derive fans from original polygon loops, not triangle/nearest geometry.

    Edge inputs are pairs of logical vertex ids, not arbitrary geometric
    coordinates. UV equality is exact by default, across all supplied layers.
    Open/non-manifold edge incidences are never connected through the edge.
    target_corners, if supplied, must be a complete-fan subset; partial fans
    raise before any update. Target selection does not expand into neighbors.
    """
    lv = np.asarray(loop_vertices)
    starts = np.asarray(face_starts)
    sizes = np.asarray(face_sizes)
    smooth = np.asarray(face_smooth, dtype=bool)
    if lv.ndim != 1 or lv.dtype.kind not in "iu" or starts.dtype.kind not in "iu" or sizes.dtype.kind not in "iu":
        raise ValueError("invalid logical topology arrays")
    lv, starts, sizes = lv.astype(np.int64), starts.astype(np.int64), sizes.astype(np.int64)
    n = len(lv)
    if vertex_count < 1 or len(starts) != len(sizes) or smooth.shape != sizes.shape or len(sizes) == 0:
        raise ValueError("invalid face structure")
    if n == 0 or np.any(lv < 0) or np.any(lv >= vertex_count) or np.any(sizes < 3) or not np.array_equal(starts, np.r_[0, np.cumsum(sizes)[:-1]]) or sizes.sum() != n:
        raise ValueError("face loops must be exact, contiguous and in range")
    uv = tuple(np.asarray(x) for x in corner_uv_layers)
    if any(x.shape != (n, 2) or not np.isfinite(x).all() for x in uv):
        raise ValueError("invalid corner UV data")
    blocked = set()
    for raw in (sharp_edges, seam_edges):
        for edge in raw:
            if len(edge) != 2 or min(edge) < 0 or max(edge) >= vertex_count or edge[0] == edge[1]:
                raise ValueError("invalid sharp/seam edge")
            blocked.add(tuple(sorted(map(int, edge))))
    lf = np.repeat(np.arange(len(starts)), sizes)
    prev = np.empty(n, np.int64); nxt = prev.copy()
    incidences = {}
    for i, (start, size) in enumerate(zip(starts, sizes)):
        q = np.arange(start, start+size)
        if len(np.unique(lv[q])) != len(q):
            raise ValueError("repeated logical vertex in polygon")
        prev[q] = np.roll(q, 1); nxt[q] = np.roll(q, -1)
        for j in q:
            k = nxt[j]
            edge = tuple(sorted((int(lv[j]), int(lv[k]))))
            incidences.setdefault(edge, []).append((int(j), int(k), i))
    root = np.arange(n)
    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]; a = root[a]
        return int(a)
    def union(a,b):
        a,b = find(a),find(b)
        if a != b: root[max(a,b)] = min(a,b)
    for edge, inc in incidences.items():
        if edge in blocked or len(inc) != 2:
            continue
        a,b,fa = inc[0]; c,d,fb = inc[1]
        if fa == fb or not smooth[fa] or not smooth[fb]:
            continue
        # Faces must traverse the edge oppositely; same-direction winding
        # cannot define a trustworthy smooth tangent frame.
        if lv[a] != lv[d] or lv[b] != lv[c]:
            continue
        if any(not np.array_equal(layer[[a,b]], layer[[d,c]]) for layer in uv):
            continue
        union(a,d); union(b,c)
    groups={}
    for j in range(n):
        groups.setdefault(find(j),[]).append(j)
    members=tuple(np.asarray(x,np.int64) for x in groups.values())
    if target_vertices is None: tv=np.ones(vertex_count,bool)
    else:
        tv=np.asarray(target_vertices)
        if tv.shape != (vertex_count,) or tv.dtype != np.bool_:
            raise ValueError("target_vertices must be a logical bool mask")
    desired=tv[lv].copy()
    if target_corners is not None:
        tc=np.asarray(target_corners)
        if tc.shape!=(n,) or tc.dtype != np.bool_:
            raise ValueError("target_corners must be a corner bool mask")
        if np.any(tc & ~desired): raise ValueError("target corner is outside vertex mask")
        desired &= tc
    targets=[]
    for i,g in enumerate(members):
        assert len(np.unique(lv[g])) == 1
        if desired[g].any():
            if not desired[g].all(): raise ValueError("partial smooth fan target")
            targets.append(i)
    for a in (lv, starts, sizes, lf, prev, nxt, *members):
        a.setflags(write=False)
    return Fans(vertex_count,lv,starts,sizes,lf,prev,nxt,members,tuple(targets))


def _face_area_vectors(P, fans):
    # Newell's vector computed with local origin (twice oriented area), works
    # for n-gons and reduces floating cancellation on translated models.
    pts=P[fans.loop_vertices]
    center=P[fans.loop_vertices[fans.face_starts]][fans.loop_faces]
    delta=pts-center
    cross=np.cross(delta,delta[fans.loop_next])
    return np.add.reduceat(cross,fans.face_starts,axis=0)


@dataclass
class Result:
    normals: np.ndarray
    updated: np.ndarray
    failures: tuple[dict, ...]
    stats: dict


class NormalTransport:
    """Immutable rest geometry and authored split normals; no position writes."""
    def __init__(self, rest_positions, authored_normals, fans: Fans):
        P=np.asarray(rest_positions,dtype=np.float64)
        authored=np.asarray(authored_normals)
        if P.shape!=(fans.vertex_count,3) or authored.shape!=(len(fans.loop_vertices),3) or authored.dtype.kind!="f" or not np.isfinite(P).all() or not np.isfinite(authored).all():
            raise ValueError("invalid rest geometry/custom normals")
        if np.any(np.abs(_norm(authored.astype(np.float64))-1)>2e-4):
            raise ValueError("authored corner normals must be unit length")
        self.P=P.copy();self.authored=authored.copy();self.fans=fans
        self.face0=_face_area_vectors(self.P,fans)
        self.rest_area=_norm(self.face0)
        self.cache={}
        for i in fans.target:
            g=fans.members[i]; fi=fans.loop_faces[g]
            v=int(fans.loop_vertices[g[0]])
            edge_ids=np.r_[fans.loop_vertices[fans.loop_prev[g]],fans.loop_vertices[fans.loop_next[g]]]
            E=self.P[edge_ids]-P[v]
            weights=np.tile(self.rest_area[fi],2)
            scale=float(np.max(_norm(E))**2)
            try:
                if np.any(self.rest_area[fi] <= max(1e-30,scale*1e-12)):raise ValueError("degenerate rest face")
                g0=_unit(self.face0[fi].sum(0),float(self.rest_area[fi].sum()))
                # Weight by true rest face area, not mesh-valence or UV copies.
                EW=E*np.sqrt(weights/weights.sum())[:,None]
                _,singular,_=np.linalg.svd(EW,full_matrices=False)
                if len(singular)<2 or singular[1]<=max(1e-15,singular[0]*1e-9):raise ValueError("rank-deficient rest tangent fan")
                self.cache[i]=(v,edge_ids,EW,weights/weights.sum(),g0,scale,None)
            except (ValueError,np.linalg.LinAlgError) as e:
                self.cache[i]=(v,edge_ids,None,None,None,scale,str(e))
    def apply(self,current_positions,*,fallback_normals=None):
        Q=np.asarray(current_positions,dtype=np.float64)
        if Q.shape!=self.P.shape or not np.isfinite(Q).all():raise ValueError("invalid current positions")
        out=self.authored.copy() if fallback_normals is None else np.asarray(fallback_normals).copy()
        if out.shape!=self.authored.shape or out.dtype != self.authored.dtype or not np.isfinite(out).all():raise ValueError("invalid fallback corner array")
        updated=np.zeros(len(out),bool);failures=[];raw_antiparallel=0
        # Rest is returned bitwise, including zero-signs. Do not normalize away
        # a Blender-decoded artist normal at rest.
        if np.array_equal(Q,self.P):
            for i in self.fans.target:
                g=self.fans.members[i]
                if self.cache[i][-1] is not None:
                    failures.append({"fan":i,"corners":g.tolist(),"reason":self.cache[i][-1]});continue
                out[g]=self.authored[g];updated[g]=True
            return Result(out,updated,tuple(failures),{"restIdentity":True,"rawAntiparallelResolved":0,"updatedFans":len(self.fans.target)-len(failures)})
        face1=_face_area_vectors(Q,self.fans);area1=_norm(face1)
        for i in self.fans.target:
            g=self.fans.members[i];fi=self.fans.loop_faces[g]
            v,edge_ids,EW,w,g0,scale,err=self.cache[i]
            try:
                if err is not None:raise ValueError(err)
                if np.any(area1[fi]<=max(1e-30,scale*1e-12)):raise ValueError("degenerate current face")
                g1=_unit(face1[fi].sum(0),float(area1[fi].sum()))
                F=(Q[edge_ids]-Q[v])*np.sqrt(w)[:,None]
                U,sv,Vt=np.linalg.svd(EW.T@F)
                if sv[1]<=max(1e-30,sv[0]*1e-9):raise ValueError("rank-deficient current tangent transport")
                fix=np.eye(3);fix[-1,-1]=1. if np.linalg.det(Vt.T@U.T)>0 else -1.
                R=Vt.T@fix@U.T
                # A mixed physical fold can make an area-average normal
                # deceptively regular. Refuse any target fan whose actual
                # constituent face is reversed relative to its co-rotation.
                aligned=np.einsum("ij,ij->i",self.face0[fi]@R.T,face1[fi])
                if np.any(aligned<=0):raise ValueError("constituent face reverses in transported fan")
                correction=shortest_rotation(R@g0,g1)
                A=correction@R
                if np.linalg.det(A)<1-1e-8 or np.max(np.abs(A.T@A-np.eye(3)))>1e-7 or _norm(A@g0-g1)>1e-7:raise ValueError("invalid proper fan rotation")
                candidate=self.authored[g].astype(np.float64)@A.T
                if not np.isfinite(candidate).all() or np.any(np.abs(_norm(candidate)-1)>2e-4):raise ValueError("invalid transported authored normal")
                out[g]=candidate.astype(out.dtype);updated[g]=True
                raw_antiparallel+=int(g0@g1<=-1+1e-10)
            except (ValueError,np.linalg.LinAlgError) as e:
                failures.append({"fan":i,"corners":g.tolist(),"reason":str(e)})
        return Result(out,updated,tuple(failures),{"restIdentity":False,"rawAntiparallelResolved":raw_antiparallel,"updatedFans":len(self.fans.target)-len(failures)})


class BatchedNormalTransport(NormalTransport):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.good=tuple(i for i in self.fans.target if self.cache[i][-1] is None)
        self.bad=tuple(i for i in self.fans.target if self.cache[i][-1] is not None)
        self.G=len(self.good)
        if not self.G:return
        self.group_faces=np.concatenate([self.fans.loop_faces[self.fans.members[i]] for i in self.good])
        self.group_corners=np.concatenate([self.fans.members[i] for i in self.good])
        self.corner_group=np.repeat(np.arange(self.G),[len(self.fans.members[i]) for i in self.good])
        self.edge_group=np.repeat(np.arange(self.G),[len(self.cache[i][1]) for i in self.good])
        self.edge_ids=np.concatenate([self.cache[i][1] for i in self.good])
        self.center_ids=np.asarray([self.cache[i][0] for i in self.good])
        self.EW=np.concatenate([self.cache[i][2] for i in self.good])
        self.sqrt_w=np.sqrt(np.concatenate([self.cache[i][3] for i in self.good]))
        self.g0=np.stack([self.cache[i][4] for i in self.good])
        self.scale=np.asarray([self.cache[i][5] for i in self.good])
    def apply(self,current_positions,*,fallback_normals=None):
        Q=np.asarray(current_positions,dtype=np.float64)
        if Q.shape!=self.P.shape or not np.isfinite(Q).all():raise ValueError("invalid current positions")
        if np.array_equal(Q,self.P) or not self.G:
            return super().apply(Q,fallback_normals=fallback_normals)
        out=self.authored.copy() if fallback_normals is None else np.asarray(fallback_normals).copy()
        if out.shape!=self.authored.shape or out.dtype!=self.authored.dtype or not np.isfinite(out).all():raise ValueError("invalid fallback corner array")
        updated=np.zeros(len(out),bool)
        reasons=np.full(self.G,"",dtype=object)
        def fail(mask,message):
            reasons[np.asarray(mask,bool)&(reasons=="")]=message
        def group_sum(a,groups):
            z=np.zeros((self.G,)+a.shape[1:],dtype=a.dtype)
            np.add.at(z,groups,a)
            return z
        def group_any(mask,groups):
            z=np.zeros(self.G,bool);np.logical_or.at(z,groups,mask);return z
        f1=_face_area_vectors(Q,self.fans);area=_norm(f1)
        fi=self.group_faces;cg=self.corner_group
        fail(group_any(area[fi]<=np.maximum(1e-30,self.scale[cg]*1e-12),cg),"degenerate current face")
        gsum=group_sum(f1[fi],cg);asum=group_sum(area[fi],cg);gn=_norm(gsum)
        fail(gn<=np.maximum(1e-30,asum*1e-12),"degenerate vector")
        g1=gsum/np.maximum(gn[:,None],1e-30)
        eg=self.edge_group
        F=(Q[self.edge_ids]-Q[self.center_ids[eg]])*self.sqrt_w[:,None]
        cov=group_sum(np.einsum("ni,nj->nij",self.EW,F),eg)
        try:
            U,sv,Vt=np.linalg.svd(cov)
        except np.linalg.LinAlgError:
            # Rare backend failure: scalar reference retains the exact same
            # failure and per-fan handling, and the receipt exposes fallback.
            r=super().apply(Q,fallback_normals=fallback_normals);r.stats["batchFallback"]="stacked SVD failed";return r
        fail(sv[:,1]<=np.maximum(1e-30,sv[:,0]*1e-9),"rank-deficient current tangent transport")
        V=Vt.transpose(0,2,1);Ut=U.transpose(0,2,1)
        fix=np.broadcast_to(np.eye(3),(self.G,3,3)).copy()
        fix[:,-1,-1]=np.where(np.linalg.det(V@Ut)>0,1.,-1.)
        R=V@fix@Ut
        f0r=np.einsum("nij,nj->ni",R[cg],self.face0[fi])
        fail(group_any(np.einsum("ij,ij->i",f0r,f1[fi])<=0,cg),"constituent face reverses in transported fan")
        a=np.einsum("nij,nj->ni",R,self.g0);a/=np.maximum(_norm(a)[:,None],1e-30)
        c=np.clip(np.einsum("ij,ij->i",a,g1),-1.,1.)
        fail(c<=-1.+1e-10,"antiparallel shortest-arc correction")
        v=np.cross(a,g1);K=np.zeros_like(R)
        K[:,0,1]=-v[:,2];K[:,0,2]=v[:,1];K[:,1,0]=v[:,2];K[:,1,2]=-v[:,0];K[:,2,0]=-v[:,1];K[:,2,1]=v[:,0]
        C=np.eye(3)+K+(K@K)/np.maximum(1.+c[:,None,None],1e-10)
        A=C@R
        invalid=(np.linalg.det(A)<1-1e-8)|(np.max(np.abs(A.transpose(0,2,1)@A-np.eye(3)),axis=(1,2))>1e-7)|(_norm(np.einsum("nij,nj->ni",A,self.g0)-g1)>1e-7)
        fail(invalid,"invalid proper fan rotation")
        candidate=np.einsum("nij,nj->ni",A[cg],self.authored[self.group_corners].astype(np.float64))
        fail(group_any(~np.isfinite(candidate).all(1)|(np.abs(_norm(candidate)-1)>2e-4),cg),"invalid transported authored normal")
        accept=reasons==""
        ids=self.group_corners[accept[cg]]
        out[ids]=candidate[accept[cg]].astype(out.dtype);updated[ids]=True
        failures={i:self.cache[i][-1] for i in self.bad}
        failures.update({i:str(reasons[j]) for j,i in enumerate(self.good) if not accept[j]})
        detail=tuple({"fan":i,"corners":self.fans.members[i].tolist(),"reason":failures[i]} for i in self.fans.target if i in failures)
        raw_antiparallel=int(np.count_nonzero(accept&(np.einsum("ij,ij->i",self.g0,g1)<=-1+1e-10)))
        return Result(out,updated,detail,{"restIdentity":False,"rawAntiparallelResolved":raw_antiparallel,"updatedFans":int(np.count_nonzero(accept)),"batched":True})
