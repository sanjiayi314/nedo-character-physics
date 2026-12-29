# SPDX-License-Identifier: Apache-2.0
"""CPU preflight at the smallest legal AMD envelope; no runtime imports or GPU calls."""
from __future__ import annotations
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import hashlib
import math
import threading
import time
import numpy as np
from ._amd_budget_sanitize import sanitize_garment, _seam_opening

AMD_PAIR_CAPACITY = 524_288
AMD_PAIR_TARGET = 419_430
AMD_PAIR_WARNING = 471_859
AMD_PAIR_CAPACITY_MAX = 2_097_152

def requested_capacity(settings):
    value=getattr(settings,"broadphase_pair_capacity",AMD_PAIR_CAPACITY)
    if type(value) is not int or not AMD_PAIR_CAPACITY<=value<=AMD_PAIR_CAPACITY_MAX:
        raise ValueError("broadphase_pair_capacity outside [524288,2097152]")
    return value

def _warning_target(capacity):
    # Preserve the legacy constant (also used by older callers/tests).
    return AMD_PAIR_TARGET if capacity==AMD_PAIR_CAPACITY else capacity*4//5

def policy_margin(radius, pinned=None):
    q = 0.010 if pinned is None else float(pinned)
    r = float(radius)
    if not math.isfinite(q) or q <= 0 or not math.isfinite(r) or r < 0:
        raise ValueError("Invalid AMD contact or query radius")
    return max(q, 0.85*q+r)

def _morton(x):
    if not len(x):
        return np.empty(0,np.int64)
    q = np.clip((x-x.min(0))/np.maximum(np.ptp(x,axis=0),np.float32(1e-6))*1023,0,1023).astype(np.int64)
    q = (q | (q << 16)) & 0x030000FF
    q = (q | (q << 8)) & 0x0300F00F
    q = (q | (q << 4)) & 0x030C30C3
    q = (q | (q << 2)) & 0x09249249
    return np.argsort(q[:,0] | (q[:,1]<<1) | (q[:,2]<<2),kind="stable")

def _contains(table,keys):
    if not len(table):
        return np.zeros(keys.shape,bool)
    return table[np.minimum(np.searchsorted(table,keys),len(table)-1)] == keys

def _overlap(al,ah,bl,bh):
    mask = (al[...,0] <= bh[...,0]) & (ah[...,0] >= bl[...,0])
    for d in (1,2):
        mask &= al[...,d] <= bh[...,d]
        mask &= ah[...,d] >= bl[...,d]
    return mask

def _batches(x,f,e,kind,m,stop,skip_cloth=None,component=None):
    if (kind=="VT" and not len(f)) or (kind=="EE" and not len(e)):
        return
    if kind=="VT":
        row=np.unique(f)
        rl=rh=x[row]
        pts=x[f]
    else:
        row=np.arange(len(e))
        pts=x[e]
    cl,ch=pts.min(1),pts.max(1)
    if kind=="EE":
        rl,rh=cl,ch
    # Sorted spatial tiles. Original row/column IDs preserve the asymmetric
    # float32 expansion on the smaller EE ID, including one-ulp boundaries.
    ro=_morton((rl+rh)*np.float32(.5))
    co=ro if kind=="EE" else _morton((cl+ch)*np.float32(.5))
    rl,rh,cl,ch=rl[ro]-m,rh[ro]+m,cl[co],ch[co]
    n=64
    starts=np.arange(0,len(co),n)
    bl,bh=np.minimum.reduceat(cl,starts,axis=0),np.maximum.reduceat(ch,starts,axis=0)
    if skip_cloth is not None:
        own,ncloth=skip_cloth
        row_cage=own[e[:,0]]>=ncloth if kind=="EE" else own>=ncloth
        col_cage=own[(e if kind=="EE" else f)[:,0]]>=ncloth
        cage_tiles=np.logical_or.reduceat(col_cage[co],starts)
    offsets=np.arange(n)
    for i in range(0,len(ro),n):
        if stop is not None and stop.is_set():
            raise RuntimeError("Superseded AMD geometry snapshot")
        rr=row[ro[i:i+n]]
        lo,hi=rl[i:i+n],rh[i:i+n]
        tiles=np.flatnonzero(_overlap(lo.min(0),hi.max(0),bl,bh))
        if skip_cloth is not None and not row_cage[rr].any():
            tiles=tiles[cage_tiles[tiles]]
        for j in range(0,len(tiles),16):
            ids=(starts[tiles[j:j+16],None]+offsets).ravel()
            ids=ids[ids<len(co)]
            cc=co[ids]
            if component is None:
                mask=_overlap(lo[:,None],hi[:,None],cl[ids],ch[ids])
            else:
                own,blo,bhi,stats=component
                qg=own[e[rr,0] if kind=="EE" else rr]
                tg=own[(e if kind=="EE" else f)[cc,0]]
                mask=_overlap((blo[qg]-m)[:,None],(bhi[qg]+m)[:,None],blo[tg],bhi[tg])
                stats[kind]+=int(mask.size-np.count_nonzero(mask))
                if not mask.any():continue
                mask &= _overlap(lo[:,None],hi[:,None],cl[ids],ch[ids])
            if kind=="EE":
                mask &= rr[:,None]<cc
            if skip_cloth is not None:
                mask &= row_cage[rr,None] | col_cage[cc]
            a,b=np.nonzero(mask)
            if len(a):
                yield rr,a,cc[b]

def count_solver_budget(positions,faces,edges,margin,*,vt_filter=None,ee_filter=None,
                        owners=None,names=(),cage_start=None,early_exit_above=AMD_PAIR_CAPACITY,stop=None,capacity=None,component_filter=False):
    """Count an actual solver surface, optionally with final Policy A/short-tet keys.

    Without precomputed filters only sanitized cloth is valid. The runner's
    rings=2 means endpoints at <=1 graph hop (identity plus edge adjacency).
    """
    return _count_surface(positions,faces,edges,margin,vt_filter=vt_filter,ee_filter=ee_filter,
                          owners=owners,names=names,cage_start=cage_start,
                          early_exit_above=early_exit_above,stop=stop,capacity=capacity,component_filter=component_filter)

def _count_surface(positions,faces,edges,margin,*,vt_filter=None,ee_filter=None,
                   owners=None,names=(),cage_start=None,early_exit_above=AMD_PAIR_CAPACITY,
                   stop=None,edit_hops=None,known_cloth=None,capacity=None,component_filter=False):
    start=time.monotonic()
    x=np.ascontiguousarray(positions,np.float32)
    f,e=np.asarray(faces,np.int64),np.asarray(edges,np.int64)
    nv=len(x)
    if x.shape!=(nv,3) or f.shape!=(len(f),3) or e.shape!=(len(e),2):
        raise ValueError("Invalid surface array shape")
    if not np.isfinite(x).all() or not math.isfinite(margin) or margin<=0:
        raise ValueError("Invalid AMD geometry or margin")
    for arr in (f,e):
        if arr.size and (arr.min()<0 or arr.max()>=nv):
            raise ValueError("Invalid surface index")
    names=tuple(names) or ("cloth",)
    no=len(names)
    cage_start=no if cage_start is None else int(cage_start)
    if (vt_filter is None)!=(ee_filter is None) or vt_filter is None and cage_start!=no and edit_hops is None:
        raise ValueError("Cages require both actual solver filter tables")
    own=np.zeros(nv,np.int64) if owners is None else np.asarray(owners,np.int64)
    if own.shape!=(nv,) or nv and (own.min()<0 or own.max()>=no):
        raise ValueError("Invalid source ownership")
    if early_exit_above is not None and early_exit_above<0:
        raise ValueError("Invalid capacity")
    if type(component_filter) is not bool:
        raise ValueError("broadphase_component_filter must be boolean")
    group_filter=None
    component_stats={"VT":0,"EE":0}
    # Scene-owner partitions are conservative even if they group several
    # connected islands. A mixed-owner primitive may span both boxes: never
    # cull it based solely on its first vertex's label.
    mixed=any(len(t) and np.any(own[t]!=own[t[:,0],None]) for t in (f,e))
    if component_filter and not mixed:
        blo=np.full((no,3),np.inf,np.float32)
        bhi=np.full((no,3),-np.inf,np.float32)
        np.minimum.at(blo,own,x);np.maximum.at(bhi,own,x)
        group_filter=(own,blo,bhi,component_stats)
    # CSR vertex adjacency (identity + one hop). For each 64 primitive rows,
    # the i-th bit at vertex v says precisely whether v is excluded by row i.
    # This avoids 3/4 binary searches per candidate and quadratic filter tables.
    if ee_filter is None:
        verts=np.arange(nv)
        u=np.concatenate((e[:,0],e[:,1],verts))
        v=np.concatenate((e[:,1],e[:,0],verts))
        neighbors=v[np.argsort(u,kind="stable")]
        ptr=np.r_[0,np.cumsum(np.bincount(u,minlength=nv))]
        rowbits=np.left_shift(np.uint64(1),np.arange(64,dtype=np.uint64))
        bits=np.zeros(nv,np.uint64)
    counts={"VT":0,"EE":0}
    dom={k:Counter() for k in counts}
    src={k:Counter() for k in counts}
    if known_cloth is not None:
        if known_cloth["state"]!="COMPLETE" or any(known_cloth["lower_bound"].values()):
            raise ValueError("Only complete cloth counts may seed a surface estimate")
        for k in counts:
            counts[k]=known_cloth[k.lower()]
            dom[k].update(known_cloth["contributions"][k])
            src[k].update({(a,b):n for a,b,n in known_cloth["object_counts"][k]})
    cage_offset=nv
    if edit_hops is not None:
        if edit_hops not in (1,4,6): raise ValueError("Unexpected editable cage graph radius")
        where=np.flatnonzero(own>=cage_start)
        if len(where):
            cage_offset=int(where[0])
            if np.any(own[cage_offset:]<cage_start):
                raise ValueError("Editable surface must use contiguous cloth and cage vertex domains")
    skip=(own,cage_start) if known_cloth is not None else None
    done=set()
    for kind,prim,table in (("EE",e,ee_filter),("VT",f,vt_filter)):
        table=None if table is None else np.sort(np.asarray(table,np.int64).ravel())
        last_rows=None
        for rows,local,ci in _batches(x,f,e,kind,np.float32(margin),stop,skip,group_filter):
            ri=rows[local]
            if table is not None:
                blocked=_contains(table,ri*len(prim)+ci)
            else:
                if last_rows is not rows:
                    bits.fill(0)
                    for a in ((e[rows,0],e[rows,1]) if kind=="EE" else (rows,)):
                        lengths=ptr[a+1]-ptr[a]
                        offs=ptr[a]-np.r_[0,np.cumsum(lengths[:-1])]
                        ids=np.arange(lengths.sum())+np.repeat(offs,lengths)
                        np.bitwise_or.at(bits,neighbors[ids],np.repeat(rowbits[:len(rows)],lengths))
                    # Policy A expands reach only INSIDE a cage. Cage vertices
                    # occupy a disjoint graph per owner; cloth bits never enter.
                    if edit_hops is not None and edit_hops>1 and np.any(bits[cage_offset:]):
                        offset=int(ptr[cage_offset])
                        ind=neighbors[offset:]
                        seg=ptr[cage_offset:-1]-offset
                        for _ in range(edit_hops-1):
                            bits[cage_offset:]=np.bitwise_or.reduceat(bits[ind],seg)
                    last_rows=rows
                mask=bits[prim[ci,0]]
                for d in range(1,prim.shape[1]):
                    mask |= bits[prim[ci,d]]
                blocked=(mask & rowbits[local])!=0
            ri,ci=ri[~blocked],ci[~blocked]
            if early_exit_above is not None:
                left=early_exit_above+1-counts[kind]
                ri,ci=ri[:left],ci[:left]
            counts[kind]+=len(ri)
            if len(ri):
                a,b=own[e[ri,0] if kind=="EE" else ri],own[prim[ci,0]]
                pairs,ns=np.unique(np.minimum(a,b)*no+np.maximum(a,b),return_counts=True)
                for p,num in zip(pairs.tolist(),ns.tolist()):
                    u,v=divmod(p,no)
                    key=("cloth_cloth" if v<cage_start else "cloth_cage" if u<cage_start else
                         "same_cage" if u==v else "inter_cage")
                    dom[kind][key]+=num
                    src[kind][(u,v)]+=num
            if early_exit_above is not None and counts[kind]>early_exit_above:
                break
        if early_exit_above is not None and counts[kind]>early_exit_above:
            break
        done.add(kind)
    truncated=len(done)<2
    limit=(AMD_PAIR_CAPACITY if capacity is None else capacity) if early_exit_above is None else early_exit_above
    exceeded=truncated or max(counts.values())>limit
    k=kind if truncated else max(counts,key=counts.get)
    bounds={s:s not in done for s in counts}
    labels=" ".join(f"{s}{'>=' if bounds[s] else '='}{counts[s]:,}" for s in ("VT","EE"))
    top=[dict(objects=[names[u],names[v]],count=n) for (u,v),n in src[k].most_common(5)]
    target=top[0]["objects"][0] if top else ""
    observed="; ".join(f"{' / '.join(p['objects'])}: {p['count']:,}" for p in top)
    detail=", ".join(f"{d}={n:,}" for d,n in dom[k].most_common())
    msg=f"{labels} (per-pool capacity {limit:,}, margin {margin*1000:.3f} mm); {k} observed: {detail}; {observed}"
    if exceeded:
        msg+=". Build/simplify a simulation proxy or reduce the relevant cage, then recheck."
    result=dict(state="EXCEEDED" if exceeded else "COMPLETE",vt=counts["VT"],ee=counts["EE"],
                near_limit=not exceeded and max(counts.values())>=_warning_target(AMD_PAIR_CAPACITY if capacity is None else capacity),
                lower_bound=bounds,contributions={s:dict(c) for s,c in dom.items()},
                object_counts={k:[[a,b,n] for (a,b),n in ss.items()] for k,ss in src.items()},
                objects=top,target=target,message=msg,elapsed_s=time.monotonic()-start)
    if component_filter:
        result.update(component_filter_effective=group_filter is not None,
                      component_rejected_raw_combinations=component_stats)
    return result

def _fingerprint(*values):
    """Input version only; not evidence of a prepared solver surface."""
    h=hashlib.blake2b(digest_size=24)
    def put(data):
        h.update(len(data).to_bytes(8,"little"))
        h.update(data)
    for v in values:
        if isinstance(v,np.ndarray):
            a=np.ascontiguousarray(v)
            put(repr((a.shape,a.dtype.str)).encode())
            put(a.view(np.uint8).reshape(-1))
        else:
            put(repr(v).encode())
    return h.digest()

def _scene_snapshot(context,settings,*,probe_names=None):
    from . import exporter as _exporter
    from .cloth_controls import _weights
    from .proxy_collider import disable_export_modifiers, restore_modifiers
    _eval_object_world_nedo = _exporter._eval_object_world_nedo
    scene = context.scene
    _scale_fn = getattr(_exporter, "scene_scale_length", None)
    if _scale_fn is not None:
        scale = _scale_fn(scene)
    else:
        scale = float(getattr(getattr(scene, "unit_settings", None), "scale_length", 1.0))
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"Invalid scene unit scale: {scale!r}.")
    eval_scale_kw = {"scale_length": scale} if scale != 1.0 else {}
    clothes,softs=list(settings.cloth_items),list(settings.soft_items)
    proxy=settings.proxy_collider
    objs=[proxy,settings.body_object,*(i.obj for i in clothes),*(s.cage_obj for s in softs),
          *(s.target_body_obj for s in softs)]
    if proxy is not None:
        objs.extend(m.target for m in proxy.modifiers if m.type=="SURFACE_DEFORM" and m.target)
    orig,sub=scene.frame_current,float(scene.frame_subframe)
    saved=disable_export_modifiers([o for o in objs if o is not None])
    parts=[]
    cage_keys=[]
    # A frame_set even to the current frame reevaluates animation. At exactly
    # F0 update dependency graph for changed export modifiers, not animation.
    f0=int(settings.frame_start)
    stay=orig==f0 and sub==0.0 and hasattr(context,"view_layer")
    try:
        if stay:
            if any(saved): context.view_layer.update()
        else:
            scene.frame_set(f0)
        dg=context.evaluated_depsgraph_get()
        for it in clothes:
            obj=it.obj
            if probe_names is not None and (obj is None or obj.name not in probe_names): continue
            x,_,f=_eval_object_world_nedo(obj,dg,require_orig_vert_count=True,extract_tris=True,**eval_scale_kw)
            a,b=getattr(it,"seam_group_a",""),getattr(it,"seam_group_b","")
            spec=()
            if a or b or _seam_opening(getattr(it,"seam_open_frame",-1))>=0:
                spec=tuple(np.flatnonzero(_weights(obj,g)>0) for g in (a,b))
            parts.append((str(obj.name),x,f,spec))
        if softs and probe_names is None:
            # Body/target influence remeshing and F0 attachment snapping. Their
            # version invalidates even a partial result, never certifies it.
            bx,_,bf=_eval_object_world_nedo(proxy,dg,extract_tris=True,**eval_scale_kw)
            body_key=_fingerprint(str(proxy.name),bx,bf)
            targets={}
            for it in softs:
                cage,target=it.cage_obj,it.target_body_obj
                cx,_,cf=_eval_object_world_nedo(cage,dg,require_orig_vert_count=True,extract_tris=True,**eval_scale_kw)
                pin=_weights(cage,it.pin_vgroup)
                ptr=target.as_pointer()
                if ptr not in targets:
                    tx,_,tf=_eval_object_world_nedo(target,dg,require_orig_vert_count=True,extract_tris=True,**eval_scale_kw)
                    targets[ptr]=_fingerprint(str(target.name),tx,tf)
                weights=_weights(target,it.target_vgroup)
                version=_fingerprint(str(cage.name),cx,cf,str(it.pin_vgroup),pin,
                    str(it.target_vgroup),weights,targets[ptr],body_key,int(settings.frame_start),
                    float(settings.body_contact_radius)+.0015,
                    bool(getattr(settings,"short_tet_contact_filter",False)),
                    bool(getattr(settings,"fixed_baseline",False)))
                cage_keys.append((str(cage.name),version,cx,cf))
    finally:
        try:
            restore_modifiers(saved)
        finally:
            if stay:
                if any(saved): context.view_layer.update()
            else:
                scene.frame_set(orig,subframe=sub)
    return parts,tuple(cage_keys)

def _edges(f,nv):
    if not len(f):
        return np.empty((0,2),np.int64)
    l,r=f.ravel(),f[:,[1,2,0]].ravel()
    k=np.unique(np.minimum(l,r)*nv+np.maximum(l,r))
    return np.column_stack(divmod(k,nv))

def _fast_manifold(x,f):
    """Vectorized common case, preserving sanitizer's weld/face/first representative order.

    8 shifted grids of width 4*eps cover all pairs within eps: on each axis
    the two sets of bin boundaries are 2*eps apart. A possible collision is
    always checked in float64 Euclidean distance. Ambiguous dense bins and
    non-manifold branches defer to the reference sanitizer.
    """
    v=np.asarray(x,np.float64);f=np.asarray(f,np.int64);nv=len(v);eps=1e-6
    if not nv or not len(f) or f.min()<0 or f.max()>=nv or not np.isfinite(v).all():
        return None
    # Numeric guard for grid quantization; out-of-range uses reference.
    if np.max(np.abs(v))>1e5 or nv>1_000_000:
        return None
    parent={}
    def find(a):
        while a in parent:
            a=parent[a]
        return a
    def join(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[max(a,b)]=min(a,b)
    cells=np.floor(v/(2*eps)).astype(np.int64)
    for sx in (0,1):
        for sy in (0,1):
            for sz in (0,1):
                c=(cells+(sx,sy,sz))//2
                c-=c.min(axis=0)
                dims=c.max(axis=0)+1
                # Collision-free lexicographic integer key when the coordinate
                # range fits int64. Unusually large ranges use a verified hash.
                if math.prod(map(int,dims)) <= np.iinfo(np.int64).max:
                    h=(c[:,0]*dims[1]+c[:,1])*dims[2]+c[:,2]
                else:
                    q=c.astype(np.uint64)
                    h=(q[:,0]*np.uint64(11400714819323198485)^q[:,1]*np.uint64(7046029254386353131)^q[:,2]*np.uint64(1609587929392839161))
                order=np.argsort(h,kind="stable"); h=h[order]
                for step in range(1,min(nv,17)):
                    starts=np.flatnonzero(h[step:]==h[:-step])
                    if not len(starts): break
                    if step==16: return None
                    a,b=order[starts],order[starts+step]
                    delta=v[a]-v[b]
                    hit=np.einsum("ij,ij->i",delta,delta)<=eps**2
                    for i,j in zip(a[hit].tolist(),b[hit].tolist()): join(i,j)
    roots=np.arange(nv)
    groups={}
    for a in parent:
        b=find(a);roots[a]=b
        groups.setdefault(b,[b]).append(a)
    reps,inv=np.unique(roots,return_inverse=True)
    welded=v[reps].copy()
    for root,members in groups.items():
        welded[inv[root]]=v[sorted(members)].mean(0)
    g=inv[f]
    a,b,c=welded[g[:,0]],welded[g[:,1]],welded[g[:,2]]
    g=g[np.linalg.norm(np.cross(b-a,c-a),axis=1)*0.5>1e-12]
    if not len(g):
        return None
    i,j,k=np.sort(g,axis=1).T
    _,first=np.unique((i*nv+j)*nv+k,return_index=True)
    g=g[np.sort(first)]
    l,r=g.ravel(),g[:,[1,2,0]].ravel()
    _,inc=np.unique(np.minimum(l,r)*nv+np.maximum(l,r),return_counts=True)
    if inc.max()>2: return None
    used,compact=np.unique(g,return_inverse=True)
    return x[reps[used]],welded[used].astype(np.float32),compact.reshape(g.shape)

def _cloth_surface(parts,stop=None):
    from .cloth_controls import _pair_seam
    pos,rest,faces,owners,names=[],[],[],[],[]
    offset=0
    for j,(name,x,f,spec) in enumerate(parts):
        if stop is not None and stop.is_set():
            raise RuntimeError("Superseded AMD geometry snapshot")
        item={"seam_pairs":_pair_seam(x,*spec)} if spec else {}
        fast=None if item else _fast_manifold(x,f)
        if fast is None:
            san=sanitize_garment(x,f,item)
            xx,rr,ff=x[san.orig_to_sim],san.vertices,san.faces
        else:
            xx,rr,ff=fast
        pos.append(xx);rest.append(rr)
        faces.append(ff.astype(np.int64)+offset)
        owners.append(np.full(len(xx),j,np.int64))
        offset+=len(xx)
        names.append(name)
    if not pos:
        return np.empty((0,3),np.float32),np.empty((0,3),np.int64),np.empty((0,2),np.int64),np.empty(0,np.int64),[]
    perm=_morton(np.concatenate(rest))
    inv=np.empty_like(perm)
    inv[perm]=np.arange(len(perm))
    f=inv[np.concatenate(faces)]
    f=f[np.argsort(f.min(1),kind="stable")]
    return np.concatenate(pos)[perm],f,_edges(f,offset),np.concatenate(owners)[perm],names

_CELL_STENCIL=sorted(((i,j,k) for i in range(-2,3) for j in range(-2,3) for k in range(-2,3) if (i,j,k)>(0,0,0)),key=lambda d:sum(x*x for x in d))

def _certified_ee_lower(x,e,m,limit):
    """Conservative proof on one sanitized garment with unique undirected edges.
    Each unordered EE exclusion shares a vertex, or its distinct endpoints
    are joined by some edge u-v. For the latter there are at most
    (degree(u)-1)*(degree(v)-1) edge pairs per link. Subtracting even
    duplicates is safe. No estimate is ever used to certify admission.
    """
    if len(e)<2 or len(e)>1_000_000:
        return 0

    u,v=e.T
    nvert=len(x)
    deg=np.bincount(e.ravel(),minlength=nvert)
    excluded=int((deg*(deg-1)//2).sum()+((deg[u]-1)*(deg[v]-1)).sum())
    # Point interval per edge; shared midpoint cells are a conservative subset.
    p=x[e]
    lo,hi=np.minimum(p[:,0],p[:,1]),np.maximum(p[:,0],p[:,1])
    centers=(lo.astype(np.float64)+hi)/float(m)
    if not np.isfinite(centers).all() or np.max(np.abs(centers))>=2**50: return 0
    cell=np.floor(centers).astype(np.int64)
    cell-=cell.min(0)
    dims=cell.max(0)+9
    if any(dims>2**20):return 0
    fac=np.array([dims[1]*dims[2],dims[2],1])
    keys=cell@fac
    order=np.argsort(keys,kind="stable");s=keys[order];start=np.r_[0,np.flatnonzero(np.diff(s))+1]
    uniq=s[start];n=np.diff(np.r_[start,len(s)])
    # Source cell per-axis worst extrema, evaluated in the SAME order as oracle.
    l=np.maximum.reduceat(lo[order],start,axis=0)
    h=np.minimum.reduceat(hi[order],start,axis=0)
    l_m=l-m;h_m=h+m
    hits=0
    # Both orientations guaranteed: row ID no longer matters and float32 expansion stays exact.
    def accepted(a,b):
        return ((l_m[a]<=h[b])&(h_m[a]>=l[b])&(l_m[b]<=h[a])&(h_m[b]>=l[a])).all(1)
    a=np.arange(len(start));ok=accepted(a,a)
    hits+=int(np.sum((n*(n-1)//2)[ok]))
    if hits>limit+excluded: return hits-excluded
    for i,j,k in _CELL_STENCIL:
        delta=i*fac[0]+j*fac[1]+k
        if delta<=0:continue
        tgt=uniq+delta
        b=np.minimum(np.searchsorted(uniq,tgt),len(uniq)-1)
        aa=np.flatnonzero(uniq[b]==tgt)
        bb=b[aa]
        ok=accepted(aa,bb)
        hits+=int(np.sum(n[aa[ok]]*n[bb[ok]]))
        if hits>limit+excluded:return hits-excluded
    return max(0,hits-excluded)

def _editable_cage_estimate(x,f,e,own,names,cages,cloth,margin,stop,capacity=None,component_filter=False):
    capacity=AMD_PAIR_CAPACITY if capacity is None else capacity
    """Diagnostic only. Input cage surface != snapped/remeshed tetrahedral boundary."""
    xs,fs,es,os=[x],[f],[e],[own]
    all_names=list(names); ncloth=len(names); offset=len(x)
    for name,_,pos,tris in cages:
        pos=np.asarray(pos,np.float32); tris=np.asarray(tris,np.int64)
        if (pos.ndim!=2 or pos.shape[1]!=3 or tris.ndim!=2 or tris.shape[1]!=3 or
            not len(tris) or not np.isfinite(pos).all() or
            tris.min()<0 or tris.max()>=len(pos)):
            raise ValueError(f"Invalid editable cage surface: {name}")
        xs.append(pos);fs.append(tris+offset);es.append(_edges(tris,len(pos))+offset)
        os.append(np.full(len(pos),len(all_names),np.int64));all_names.append(name)
        offset+=len(pos)
    x,f,e,own=(np.concatenate(v) for v in (xs,fs,es,os))
    tried=[]
    # At Policy B's minimum margin, progress through the same-cage surface
    # variants if necessary. This is NOT a replay of the 20-mm solver stage.
    for hops in (1,4,6):
        if stop is not None and stop.is_set(): raise RuntimeError("Superseded AMD geometry snapshot")
        # Even removing all cage pairs cannot bring this cloth below target.
        if hops!=6 and max(cloth["vt"],cloth["ee"])>_warning_target(capacity): continue
        tried.append(hops)
        limit=capacity if hops==6 else _warning_target(capacity)
        report=_count_surface(x,f,e,margin,owners=own,names=all_names,cage_start=ncloth,
                              early_exit_above=limit,stop=stop,edit_hops=hops,known_cloth=cloth,capacity=capacity,component_filter=component_filter)
        if report["state"]=="COMPLETE" or hops==6: break
    over=report["state"]=="EXCEEDED"
    near=over or max(report["vt"],report["ee"])>=_warning_target(capacity)
    for kind in ("VT","EE"):
        for domain in ("cloth_cloth","cloth_cage","inter_cage","same_cage"):
            report["contributions"][kind].setdefault(domain,0)
    # "lower_bound" applies ONLY to the finite editable-surface count if cut
    # at capacity+1. There is no ordering claim vs. the solver's remeshed cage.
    labels=" ".join(f"{k}{'>=' if report['lower_bound'][k] else '='}{report[k.lower()]:,}"
                    for k in ("VT","EE"))
    label=("above estimated capacity" if over else "near estimated capacity" if near else "below warning threshold")
    report.update(state="COMPLETE",scope="cloth_and_cage_surface_estimate",scene_verified=False,
                  estimate_only=True,estimate_exceeds_capacity=over,near_limit=near,
                  estimate_counts_complete=not any(report["lower_bound"].values()),
                  base_filter_rings=2,same_cage_hops=hops,policy_a_hops_tried=tried,
                  cages=[c[0] for c in cages],cloth_exact={"vt":cloth["vt"],"ee":cloth["ee"]})
    report["message"]=(f"Editable cloth/cage surface estimate ({label}): {labels}, "
        f"capacity {capacity:,} per pool; margin {margin*1000:.3f} mm, same-cage hops {hops}. "
        "Final tetrahedral boundaries, snapping and short-tet exclusions may change these counts; "
        "the solver makes the exact capacity check." +
        (" Consider increasing Cage Voxel Size or simplifying the cloth proxy." if near else ""))
    if near:
        k="EE" if report["ee"]>=report["vt"] else "VT"
        terms=", ".join(f"{d}={n:,}" for d,n in report["contributions"][k].items() if n)
        top=report.get("objects") or []
        pair=" / ".join(top[0]["objects"]) if top else ""
        report["message"]+=f" Observed {k} terms: {terms}. Largest observed object pair: {pair}."

    return report

def _calculate(parts,cages,margin,stop,capacity=None,component_filter=False):
    capacity=AMD_PAIR_CAPACITY if capacity is None else capacity
    t=time.monotonic()
    x,f,e,own,names=_cloth_surface(parts,stop)
    res=None
    # A source-specific proof can close a dense case without enumerating 524k
    # records. On loose geometry (or uncertain bounds) retain the exact path.
    if len(e)>=12_000 and names:
        edge_owners=own[e[:,0]]
        for j,pop in enumerate(np.bincount(edge_owners,minlength=len(names))):
            if stop is not None and stop.is_set():
                raise RuntimeError("Superseded AMD geometry snapshot")
            if pop<12_000: continue
            ee=e if pop==len(e) else e[edge_owners==j]
            lower=_certified_ee_lower(x,ee,np.float32(margin),capacity)
            if lower>capacity:
                n=capacity+1
                name=names[j]
                msg=(f"EE>={n:,} (per-pool capacity {capacity:,}, margin {margin*1000:.3f} mm); "
                     f"cloth_cloth>={n:,}: {name}. VT not counted. Build/simplify a cloth proxy and recheck.")
                res=dict(state="EXCEEDED",vt=0,ee=n,near_limit=False,lower_bound={"VT":True,"EE":True},
                    contributions={"VT":{},"EE":{"cloth_cloth":n}},objects=[dict(objects=[name,name],count=n)],
                    target=name,message=msg,certified_ee_lower=int(lower))
                break
    if res is None:
        res=count_solver_budget(x,f,e,margin,owners=own,names=names,stop=stop,early_exit_above=capacity,capacity=capacity,component_filter=component_filter)
    res["scope"]="cloth_surface"
    if cages:
        cage_names=[c if isinstance(c,str) else c[0] for c in cages]
        if res["state"]=="EXCEEDED":
            # Cloth contribution alone is a strict lower bound on both models.
            res.update(scope="cloth_only_lower_bound",unestimated_cages=cage_names)
            res["lower_bound"]={"VT":True,"EE":True}
            res["message"]="Certified cloth-only lower bound. "+res["message"]
        elif not all(isinstance(c,tuple) and len(c)==4 for c in cages):
            res.update(state="FAILED",scope="missing_editable_cage_input",near_limit=False,
                       lower_bound={"VT":True,"EE":True},
                       unresolved_cages=cage_names,message="Missing editable cage surface input: "+", ".join(cage_names))
        else:
            res=_editable_cage_estimate(x,f,e,own,names,cages,res,margin,stop,capacity,component_filter)
    res["margin_m"]=float(margin)
    res["elapsed_s"]=time.monotonic()-t
    return res

def _signature(parts,cages,m,capacity=AMD_PAIR_CAPACITY,component_filter=False):
    h=hashlib.blake2b(digest_size=24)
    def token(blob):
        h.update(len(blob).to_bytes(8,"little")); h.update(blob)
    token(repr(m).encode())
    if capacity!=AMD_PAIR_CAPACITY: token(repr(capacity).encode())
    if component_filter: token(b"live_component_aabb")
    for cage in cages:
        if isinstance(cage,tuple) and len(cage)==4:
            name,version,cx,cf=cage
            token(_fingerprint(name,version,cx,cf))
        else:
            token(repr(cage).encode())
    for name,x,f,spec in parts:
        token(name.encode())
        for a in (x,f,*spec):
            a=np.ascontiguousarray(a)
            token(repr((a.shape,a.dtype.str)).encode());token(a.view(np.uint8).reshape(-1))
    return h.digest()

_POOL=ThreadPoolExecutor(1,thread_name_prefix="NeDO AMD budget")
_last=None
_probe_last=None
_guard=threading.Lock()

def _state(state,msg):
    return dict(state=state,vt=0,ee=0,near_limit=False,lower_bound={"VT":True,"EE":True},
                contributions={},objects=[],target="",message=msg,elapsed_s=0.0)

def invalidate_budget():
    global _last,_probe_last
    with _guard:
        if _probe_last is not None:
            _probe_last[2].set()
            _probe_last[1].cancel()
            _probe_last=None
        if _last is not None:
            _last[2].set()
            _last[1].cancel()
            _last=None

def assess_snapshot_budget(parts,cages,margin,*,wait_s=0.0,deadline=None,capacity=AMD_PAIR_CAPACITY,component_filter=False):
    """Arrays are owned snapshots, never borrowed RNA memory."""
    global _last
    key=_signature(parts,cages,margin,capacity,component_filter)
    with _guard:
        if _last is None or _last[0]!=key:
            if _last is not None:
                _last[2].set()
                _last[1].cancel()
            flag=threading.Event()
            fut=_POOL.submit(_calculate,parts,cages,margin,flag,*(() if capacity==AMD_PAIR_CAPACITY and not component_filter else (capacity,component_filter)))
            _last=key,fut,flag,time.monotonic()
        else:
            fut=_last[1]
        started=_last[3]
    try:
        timeout=wait_s if deadline is None else min(wait_s,float(deadline)-time.monotonic())
        res=fut.result(timeout=max(0.0,timeout))
    except TimeoutError:
        return dict(_state("PENDING","Counting AMD broad-phase pairs. Recheck when ready; do not submit yet."),
                    elapsed_s=time.monotonic()-started,margin_m=float(margin),snapshot_version=key.hex())
    except Exception as exc:
        return dict(_state("FAILED",f"AMD broad-phase preflight failed: {exc}"),
                    elapsed_s=time.monotonic()-started,margin_m=float(margin),snapshot_version=key.hex())
    with _guard:
        if _last is None or _last[0]!=key:
            return _state("PENDING","Geometry changed during AMD broad-phase preflight; recheck.")
    out=dict(res,snapshot_version=key.hex())
    if capacity!=AMD_PAIR_CAPACITY:
        out.update(requested_capacity=capacity,physical_device_qualified=False)
    return out

def _reject_cloth_only(parts,margin,stop,capacity=AMD_PAIR_CAPACITY):
    """Can produce a negative certificate, never a clearance for omitted geometry."""
    t=time.monotonic()
    for part in parts:
        if stop.is_set(): raise RuntimeError("Superseded AMD cloth probe")
        x,_,e,_,_=_cloth_surface([part],stop)
        if len(e)<12_000: continue
        lower=_certified_ee_lower(x,e,np.float32(margin),capacity)
        if lower<=capacity: continue
        name=part[0];n=capacity+1
        # The proof is symmetric in EE orientation, uses only this garment's
        # disconnected graph, and survives global Morton permutation/added cages.
        return dict(state="EXCEEDED",scope="cloth_only_lower_bound",vt=0,ee=n,near_limit=False,
            lower_bound={"VT":True,"EE":True},contributions={"VT":{},"EE":{"cloth_cloth":n}},
            objects=[dict(objects=[name,name],count=n)],target=name,certified_ee_lower=int(lower),
            margin_m=float(margin),elapsed_s=time.monotonic()-t,
            message=f"Certified cloth-only lower bound: EE>={n:,}/{capacity:,} "
                    f"for {name} (cloth_cloth, margin {margin*1000:.3f} mm). VT and cage pairs not counted. "
                    "Build or simplify the cloth proxy and recheck.")
    return None

def prime_cloth_rejection(context,settings):
    """Queue an optional *rejection-only* F0 probe. No editable cage/target/body arrays.

    Caller must already have selected deep local AMD. Can be primed at the
    start of the same synchronous preflight invocation while cheap checks run.
    """
    global _probe_last, _last
    if not len(settings.soft_items): return None
    candidates=[]
    for it in settings.cloth_items:
        o=it.obj
        if o is not None and getattr(o,"type",None)=="MESH" and (
            len(o.data.vertices)>=6_000 or len(o.data.polygons)>=6_000):
            candidates.append(o.name)
    if not candidates: return None
    parts,_=_scene_snapshot(context,settings,probe_names=set(candidates))
    margin=policy_margin(settings.cloth_contact_radius);capacity=requested_capacity(settings);key=_signature(parts,(),margin,capacity)
    with _guard:
        if _probe_last is None or key!=_probe_last[0]:
            # The one worker may still be walking the previous cage estimate.
            # Discard that snapshot, not just an older rejection-only probe.
            if _last is not None:
                _last[2].set(); _last[1].cancel()
                _last=None
            if _probe_last is not None:
                _probe_last[2].set();_probe_last[1].cancel()
            flag=threading.Event()
            _probe_last=key,_POOL.submit(_reject_cloth_only,parts,margin,flag,*(() if capacity==AMD_PAIR_CAPACITY else (capacity,))),flag,time.monotonic()
        return _probe_last

def confirmed_cloth_rejection(probe,*,deadline):
    """Return an already proved hard stop, otherwise None (never a pass)."""
    if probe is None: return None
    key,future,_flag,queued=probe
    try:
        hard=future.result(timeout=max(0.,float(deadline)-time.monotonic()))
    except Exception:
        # Timeout, cancellation or inconclusive input: run ordinary validation.
        return None
    with _guard:
        if _probe_last is not probe or hard is None or hard.get("state")!="EXCEEDED":
            return None
    return dict(hard,snapshot_version=key.hex(),probe_s=time.monotonic()-queued)

def assess_scene_budget(context,settings,*,deadline=None,cloth_probe=None):
    """deadline is absolute time.monotonic() at the outer preflight boundary."""
    start=time.monotonic()
    try:
        end=start+.20 if deadline is None else min(start+.20,float(deadline))
        probe=cloth_probe if cloth_probe is not None else prime_cloth_rejection(context,settings)
        if probe is not None:
            key,future,_flag,queued=probe
            try:
                hard=future.result(timeout=max(0.,end-time.monotonic()))
            except TimeoutError:
                return dict(_state("PENDING","Checking cloth-only AMD budget; full estimate not available."),
                            scope="cloth_rejection_probe",snapshot_version=key.hex(),
                            elapsed_s=time.monotonic()-queued,call_s=time.monotonic()-start)
            with _guard:
                if _probe_last is not probe:
                    return dict(_state("PENDING","Superseded AMD cloth probe; recheck."),call_s=time.monotonic()-start)
            if hard is not None:
                assert hard["state"]=="EXCEEDED"
                return dict(hard,snapshot_version=key.hex(),call_s=time.monotonic()-start)
        parts,cages=_scene_snapshot(context,settings)
        margin=policy_margin(settings.cloth_contact_radius)
        out=assess_snapshot_budget(parts,cages,margin,wait_s=.20,deadline=end,capacity=requested_capacity(settings),component_filter=bool(getattr(settings,"broadphase_component_filter",False)))
        out["call_s"]=time.monotonic()-start
        return out
    except Exception as exc:
        return dict(_state("FAILED",f"AMD broad-phase preflight failed: {exc}"),call_s=time.monotonic()-start)

def assess_prepared_budget(positions, faces, edges, vt_filter, ee_filter, *,
                           cloth_contact_radius, owners, names, cage_start,
                           pinned_query_radius=None, early_exit_above=AMD_PAIR_CAPACITY):
    """Evaluate detached, *already prepared* solver geometry and final filter keys.

    This opt-in numeric entry point is never used to clear a live scene's FAILED
    or PENDING result. Proving identity with the exported job, remeshing backend,
    and Policy A state is the caller's separate responsibility. It creates no
    job, does not read checkpoints, and never inserts into the live scene cache.
    """
    if vt_filter is None or ee_filter is None:
        raise ValueError("Prepared solver surfaces require both final filter tables")
    if not names or not (0 <= int(cage_start) <= len(names)):
        raise ValueError("Prepared surfaces require explicit owner names and cloth/cage partition")
    res=count_solver_budget(positions,faces,edges,policy_margin(cloth_contact_radius,pinned_query_radius),
                            vt_filter=vt_filter,ee_filter=ee_filter,owners=owners,names=names,
                            cage_start=cage_start,early_exit_above=early_exit_above)
    res.update(scope="prepared_surface_only",scene_verified=False)
    return res
