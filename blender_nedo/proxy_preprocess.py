"""Opt-in preparation of hidden cloth proxies. Distances in SI metres.

All operations act on copies and retain original vertex/face identity. Ambiguous
shell sides, irreparable protected stars, and geometric proof failures reject
the transaction; no Blender datablocks are touched by topology preparation.
"""
from collections import defaultdict, deque
from itertools import product

import numpy as np


def _ed(a, b):
    return (a, b) if a < b else (b, a)


def _neighbors(x, radius):
    """Bounded grid used for sub-millimetre correspondence; pathological piles reject."""
    grid = defaultdict(list)
    cells = np.floor(x / radius).astype(np.int64)
    shifts = tuple(product((-1, 0, 1), repeat=3))
    for i, cell in enumerate(cells):
        bucket = grid[tuple(cell)]
        if len(bucket) >= 64:
            raise ValueError("Ambiguous dense cluster in proxy preprocessing.")
        bucket.append(i)
    for i, (a, b, c) in enumerate(cells):
        candidates = [j for u, v, w in shifts for j in grid.get((a+u, b+v, c+w), ()) if j != i]
        if candidates:
            ds = np.linalg.norm(x[candidates] - x[i], axis=1)
            yield sorted((float(d), j) for d, j in zip(ds, candidates) if d <= radius)
        else:
            yield []


def _orient(t, pinfaces, outward=None):
    edge = defaultdict(list)
    for i, (a,b,c) in enumerate(t.tolist()):
        for p,q in ((a,b),(b,c),(c,a)):
            edge[_ed(p,q)].append((i, p<q))
    adj=defaultdict(list)
    for refs in edge.values():
        if len(refs)>2:
            raise ValueError("Non-manifold edge survives cleaning; refusing to guess which panel to delete.")
        if len(refs)==2:
            (a,u),(b,v)=refs
            adj[a].append((b,u==v));adj[b].append((a,u==v))
    flips={}; comps=[]
    for i in range(len(t)):
        if i in flips: continue
        flips[i]=False; comp=[]; queue=deque([i])
        while queue:
            a=queue.popleft(); comp.append(a)
            for b,same in adj[a]:
                expected=flips[a]^same
                if b not in flips:
                    flips[b]=expected; queue.append(b)
                elif flips[b]!=expected: raise ValueError("Non-orientable cloth component.")
        anchors={flips[f] for f in comp if pinfaces[f]}
        if len(anchors)>1: raise ValueError("Irreconcilable winding in protected pin star.")
        invert=next(iter(anchors)) if anchors else sum(flips[f] for f in comp)>len(comp)/2
        for f in comp: flips[f]^=invert
        if outward is not None:
            tri=t[comp].copy()
            flipmask=np.array([flips[f] for f in comp])
            tri[flipmask]=tri[flipmask][:,[0,2,1]]
            score=outward(tri)
            if score<-.15:
                if anchors:raise ValueError("Outward orientation conflicts with the original pin face winding.")
                for f in comp:flips[f]=not flips[f]
        comps.append(comp)
    flip=np.asarray([flips[f] for f in range(len(t))])
    t=t.copy(); t[flip]=t[flip][:,[0,2,1]]
    # Each vertex link must be a single cycle or path, never two sheets welded
    # only through one vertex (a bow-tie can pass all edge-incidence tests).
    links=defaultdict(list)
    for a,b,c in t.tolist():
        for v,i,j in ((a,b,c),(b,c,a),(c,a,b)):links[v].append((i,j))
    for rows in links.values():
        link=defaultdict(list)
        for a,b in rows:link[a].append(b);link[b].append(a)
        boundary=sum(len(nb)==1 for nb in link.values())
        if boundary not in (0,2) or any(len(nb)>2 for nb in link.values()):raise ValueError("Non-manifold cloth vertex fan.")
        seen={next(iter(link))};stack=list(seen)
        while stack:
            for j in link[stack.pop()]:
                if j not in seen:seen.add(j);stack.append(j)
        if len(seen)!=len(link):raise ValueError("Disconnected cloth vertex fan after welding.")
    return t,int(flip.sum())


def _shell(x,t,protected,body_dist=None):
    """Pair whole components using a vertex bijection, boundary and local patch witnesses.
    Opposite triangulation of the same quad is supported. Intentional foldovers
    within an individual panel are never candidates for removing a sheet.
    """
    nearest=np.full(len(x),-1,dtype=int)
    used=np.unique(t); vertex_n=np.zeros_like(x)
    face_n=np.cross(x[t[:,1]]-x[t[:,0]],x[t[:,2]]-x[t[:,0]])
    for col in range(3):np.add.at(vertex_n,t[:,col],face_n)
    vertex_n/=np.maximum(np.linalg.norm(vertex_n,axis=1)[:,None],1e-30)
    for k,choices in enumerate(_neighbors(x[used],.001)):
        i=used[k]
        # A fine single sheet may contain submillimetre tangential edges. They
        # are neighbours, not a through-thickness counterpart.
        choices=[(d,j) for d,j in choices if d<1e-9 or (
            max(abs((x[used[j]]-x[i])@vertex_n[i]),abs((x[used[j]]-x[i])@vertex_n[used[j]]))>.45*d)]
        if choices and (len(choices)==1 or choices[1][0]-choices[0][0]>1e-8):
            nearest[i]=used[choices[0][1]]
    good=(nearest>=0) & (nearest[np.maximum(nearest,0)]==np.arange(len(x)))
    nearest[~good]=-1
    vn=np.cross(x[t[:,1]]-x[t[:,0]],x[t[:,2]]-x[t[:,0]])
    vn/=np.maximum(np.linalg.norm(vn,axis=1),1e-30)[:,None]
    sides=set();byedge=defaultdict(list)
    for i,(a,b,c) in enumerate(t.tolist()):
        if nearest[a] in (b,c) or nearest[b]==c:
            sides.add(i);continue
        for p,q in ((a,b),(b,c),(c,a)):
            rows=byedge[_ed(p,q)]
            if len(rows)>=2:raise ValueError("Non-manifold shell junction: no unique retained panel.")
            rows.append(i)
    adj=defaultdict(list)
    for rows in byedge.values():
        if len(rows)==2:
            a,b=rows;adj[a].append(b);adj[b].append(a)
    groups=[];covered=set()
    for i in range(len(t)):
        if i in covered or i in sides:continue
        comp=set([i]);stack=[i]
        while stack:
            for f in adj[stack.pop()]:
                if f not in comp:comp.add(f);stack.append(f)
        covered.update(comp);groups.append(sorted(comp))
    groupverts=[frozenset(t[g].ravel().tolist()) for g in groups]
    byverts={v:i for i,v in enumerate(groupverts)}
    def edgecount(rows):
        ec=defaultdict(list)
        for i in rows:
            a,b,c=t[i]
            for p,q in ((a,b),(b,c),(c,a)):ec[_ed(p,q)].append(i)
        return ec
    def verify(s,other):
        target=edgecount(other); source=edgecount(s)
        if {_ed(nearest[a],nearest[b]) for (a,b),f in source.items() if len(f)==1}!={e for e,f in target.items() if len(f)==1}:
            raise ValueError("Thin shell has a different boundary on each side.")
        dual={tuple(sorted(t[i])):i for i in other}
        votes=[]
        for i in s:
            a,b,c=nearest[t[i]]
            j=dual.get(tuple(sorted((a,b,c))))
            if j is None:
                # At an alternate diagonal the two other edges identify two faces
                # sharing one fourth vertex. Check the full two-triangle quad.
                candidate=[]
                for u,v,w in ((a,b,c),(b,c,a),(c,a,b)):
                    if _ed(u,v) in target:continue
                    for f in target.get(_ed(u,w),()):
                        for g in target.get(_ed(v,w),()):
                            other_ids=set(t[f]) & set(t[g]) - {w}
                            if len(other_ids)==1 and abs(vn[f]@vn[g])>.9:
                                outside=nearest[next(iter(other_ids))]
                                adjacent=source.get(_ed(nearest[u],nearest[v]),())
                                if any(k!=i and outside in t[k] for k in adjacent):
                                    candidate.append((f,g))
                if len(candidate)!=1:raise ValueError("Unproven patch correspondence; supply an explicit single-layer proxy.")
                normals=vn[list(candidate[0])]
            else:normals=vn[[j]]
            dots=normals@vn[i]
            if (np.abs(dots)<.9).any():raise ValueError("Thin shell normal mismatch.")
            votes.append(float(dots.mean()))
        if np.mean(np.asarray(votes)<-.9)<.80:raise ValueError("Ambiguous same-oriented clothing layers; no shell removed.")
    gone=set();matched=set()
    for j,s in enumerate(groups):
        v=groupverts[j];ids=np.asarray(sorted(v));mapped=frozenset(nearest[ids].tolist())
        idx=byverts.get(mapped)
        if idx is None or idx==j:
            if len(ids)>0 and np.mean(nearest[ids]>=0)>.85:
                raise ValueError("Near-coincident sheets lack a complete unambiguous topology match.")
            continue
        if idx<j:continue
        other=groups[idx];ids2=nearest[ids]
        if len(s)!=len(other) or v & mapped:raise ValueError("Partial shell match.")
        verify(s,other)
        a=bool(protected[ids].any());b=bool(protected[ids2].any())
        if a and b:raise ValueError("Both thin-shell sheets contain protected vertices.")
        if a!=b:remove=other if a else s
        elif body_dist is not None:
            delta=np.asarray(body_dist(ids))-np.asarray(body_dist(ids2))
            if np.all(delta>1e-7):remove=other
            elif np.all(delta < -1e-7):remove=s
            else:raise ValueError("No unambiguous anatomical outer sheet; pin the retained layer.")
        else: raise ValueError("Cannot identify outer cloth layer without a body or protected anchors.")
        gone.update(remove);matched.update(v);matched.update(mapped)
    for i in sides:
        if all(int(a) in matched for a in t[i]):gone.add(i)
        elif any(int(a) in matched for a in t[i]):raise ValueError("Ambiguous partial shell wall.")
    return np.array([i not in gone for i in range(len(t))]),len(gone)


def clean_surface(x,t,w,locks,*,strip,sanitize,merge_m,body_dist=None,outward=None):
    x=np.asarray(x,float); t=np.asarray(t,np.int64);w=np.asarray(w,float)
    if x.ndim!=2 or x.shape[1]!=3 or not np.isfinite(x).all() or t.ndim!=2 or t.shape[1]!=3 or not len(t) or t.min()<0 or t.max()>=len(x):
        raise ValueError("Invalid cloth input coordinates or topology.")
    raw=t.copy(); fid=np.arange(len(t)); prot=np.zeros(len(x),bool)
    pinface=(w[t]>0).any(axis=1);prot[t[pinface].ravel()]=True
    if len(locks):prot[list(locks)]=True
    counts=dict(welded_vertices=0,degenerate_faces=0,duplicate_faces=0,stripped_faces=0,flipped_faces=0)
    def clean(t,fid):
        seen=set();keep=[]
        for j,q in enumerate(t.tolist()):
            key=tuple(sorted(q)); a,b,c=q
            if len(set(q))<3 or np.linalg.norm(np.cross(x[b]-x[a],x[c]-x[a]))<=1e-14:reason='degenerate_faces'
            elif key in seen:reason='duplicate_faces'
            else:seen.add(key);keep.append(j);continue
            if pinface[fid[j]]:raise ValueError("Cleaning would alter a native pin one-ring.")
            counts[reason]+=1
        return t[keep],fid[keep]
    if sanitize:t,fid=clean(t,fid)
    if sanitize and strip and merge_m:
        # Mesh exporters often split coincident points at UV/material seams.
        # Weld exact aliases before matching sheets, but never an antiparallel
        # outer/inner pair or a protected point. General toleranced welding
        # happens only AFTER validated shell removal.
        used=np.unique(t);chosen=np.arange(len(x));normals=np.zeros_like(x)
        n=np.cross(x[t[:,1]]-x[t[:,0]],x[t[:,2]]-x[t[:,0]])
        for col in range(3):np.add.at(normals,t[:,col],n)
        normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1.e-30)
        for k,near in enumerate(_neighbors(x[used],min(merge_m,1.e-8))):
            i=used[k]
            if prot[i]:continue
            for _,j in near:
                b=used[j]
                if b<i and chosen[b]==b and not prot[b] and normals[b]@normals[i]>.95:
                    chosen[i]=b;counts['welded_vertices']+=1;break
        t,fid=clean(chosen[t],fid)
    if strip:
        mask,counts['stripped_faces']=_shell(x,t,prot,body_dist)
        if np.any(pinface[fid[~mask]]):raise ValueError("Shell strip would remove a protected pin face.")
        t=t[mask];fid=fid[mask]
    if sanitize and merge_m>0:
        used=np.unique(t);chosen=np.arange(len(x))
        for k,near in enumerate(_neighbors(x[used],merge_m)):
            i=used[k]
            if prot[i]: continue
            # Prefer canonical retained endpoints; no transitive welding across sheets.
            for _,j in near:
                b=used[j]
                if b<i and chosen[b]==b and not prot[b]:
                    chosen[i]=b;counts['welded_vertices']+=1;break
        t,fid=clean(chosen[t],fid)
    if not len(t):raise ValueError("No usable cloth faces after preparation.")
    if sanitize:t,counts['flipped_faces']=_orient(t,pinface[fid],outward)
    if (set(np.flatnonzero(pinface))!=set(fid[pinface[fid]]) or
        not np.array_equal(t[pinface[fid]],raw[fid[pinface[fid]]])):
        raise ValueError("Native pin topology changed; refusing proxy.")
    src,inv=np.unique(t,return_inverse=True)
    if not set(np.flatnonzero(prot)).issubset(set(src)):
        raise ValueError("Preprocessing would discard a protected source vertex.")
    return src,inv.reshape((-1,3)).astype(np.int32),fid,counts


def _signed_tree(v, f):
    from mathutils.bvhtree import BVHTree
    v=np.asarray(v,float); f=np.asarray(f,np.int64)
    q=v[f]; cross=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    if not np.isfinite(v).all() or (np.linalg.norm(cross,axis=1)<=1e-14).any():raise ValueError("Invalid clearance target triangle.")
    edges=np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
    _,cnt=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
    closed=np.all(cnt==2)
    if closed and np.einsum("ij,ij->",q[:,0]-v.mean(axis=0),cross)<0:f=f[:,[0,2,1]]
    tree=BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)
    q=v[f];normals=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    def sample(p):
        loc,n,idx,d=tree.find_nearest(tuple(p))
        if loc is None or not np.isfinite(d):raise ValueError("Invalid nearest clearance witness.")
        n=np.asarray(n,float);vec=p-np.asarray(loc,float)
        # BVH selects the candidate face in float32; reconstruct its exact
        # plane in float64. An interior projection should have NO tangential
        # perturbation even on nearly coincident flat panels.
        nn=normals[idx];plane=float((p-q[idx,0])@nn)
        if abs(abs(plane)-d)<=max(2e-8,abs(d)*1e-6):
            return plane,nn,abs(plane),closed
        signed=d if vec@n>=0 else -d
        return signed,(vec/d if signed>1.e-9 else nn),d,closed
    return sample


def signed_sampler(v,f):
    return _signed_tree(v,f)


def project_clearance(points,t,locked,obstacles,target_m):
    """Alternating projections, tangentially diffused on displacement only.
    World metric input. Exact triangle-level audit follows actual depsgraph readback.
    """
    x=np.asarray(points,float);p=x.copy();locked=np.asarray(locked,bool)
    if not obstacles:raise ValueError("Proxy clearance requires actual collision targets.")
    trees=[_signed_tree(v,f) for _,v,f in obstacles]
    a=t.ravel();b=t[:,[1,2,0]].ravel();a,b=np.r_[a,b],np.r_[b,a]
    degree=np.maximum(np.bincount(a,minlength=len(x)),1)[:,None]
    pad=max(0.000025,target_m*.02);cap=max(.005,target_m*2.5)
    nearest=lambda row: [s(row) for s in trees]
    def active(row):
        for signed,direction,d,closed in nearest(row):
            if not closed and d>max(.010,target_m*4):signed=d
            yield signed,direction
    def minimum(arr):return min(ds for row in arr for ds,_ in active(row))
    before=minimum(p);fixed=np.flatnonzero(locked)
    for _ in range(12):
        old=p.copy()
        disp=p-x;sum_nb=np.zeros_like(p);np.add.at(sum_nb,a,disp[b])
        p+=.16*(sum_nb/degree-disp);p[locked]=x[locked]
        for j,row in enumerate(p):
            for tree in trees:
                ds,direction,d,closed=tree(row)
                if not closed and d>max(.010,target_m*4):continue
                if locked[j]:
                    if ds<target_m-1e-8: raise ValueError("Pin/one-ring clearance is insufficient; cannot move a protected vertex.")
                    continue
                if ds<target_m+pad:row+=(target_m+pad-ds)*direction
        displacement=np.linalg.norm(p-x,axis=1)
        if np.max(displacement)>cap or not np.isfinite(p).all():
            raise ValueError("Clearance exceeds bounded shallow repair; reposition the source garment.")
        if np.max(np.linalg.norm(p-old,axis=1))<1e-8:break
    after=minimum(p)
    if after<target_m-1e-8 or (len(fixed) and not np.array_equal(p[fixed],x[fixed])):
        raise ValueError("All-target clearance did not converge while preserving pinned one-rings.")
    dp=np.linalg.norm(p-x,axis=1)
    nr0=np.cross(x[t[:,1]]-x[t[:,0]],x[t[:,2]]-x[t[:,0]])
    nr1=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
    if np.any(np.einsum("ij,ij->i",nr0,nr1)<=0):raise ValueError("Clearance would flip a cloth triangle.")
    return p,dict(target_mm=target_m*1000.,pushed_vertices=int(np.count_nonzero(dp>1e-9)),before_min_mm=before*1000.,
                  after_min_mm=after*1000.,max_displacement_mm=float(dp.max())*1000.,targets=[n for n,_,_ in obstacles],
                  scope="signed nearest vertex samples; triangle-wide proof in exact_targets")


def check_authored_pairs(raw,raw_t,proposed,pt,src,fids,enabled):
    from .deep_preflight import find_triangle_intersections,triangle_pairs_intersect
    cap=256
    pairs=find_triangle_intersections(proposed,pt,max_pairs=cap+1 if enabled else 1,max_candidates=2_000_000,certify_separation=True)
    if not len(pairs):return 0
    if not enabled or len(pairs)>cap:
        raise ValueError(f"Proxy would self-intersect or exceed the authored overlap budget: source faces {fids[pairs[0]].tolist()}; proxy rows {pt[pairs[0]].tolist()}.")
    ids=np.unique(pairs)
    if not np.array_equal(np.sort(src[pt[ids]],axis=1),np.sort(raw_t[fids[ids]],axis=1)):
        raise ValueError("A changed proxy triangle would introduce an unproven overlap.")
    source_vertices=np.unique(pt[ids])
    if not np.allclose(proposed[source_vertices],raw[src[source_vertices]],rtol=0,atol=1e-8):
        raise ValueError("Moved proxy vertices invalidate the original overlap provenance.")
    faces=raw_t[fids[pairs]]
    if not np.all(triangle_pairs_intersect(raw[faces[:,0]],raw[faces[:,1]],eps=1e-9,certify_separation=True)):
        raise ValueError("Proxy overlap has no original source geometry witness.")
    return int(len(pairs))
