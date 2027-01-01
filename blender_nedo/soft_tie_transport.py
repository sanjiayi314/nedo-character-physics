# SPDX-License-Identifier: Apache-2.0
"""Explicit endpoint attachment of swept tubes. Geometric rest anchors; no named assets."""
from __future__ import annotations
from pathlib import Path
import numpy as np


def components(n, edges):
    adj=[[] for _ in range(n)]
    for a,b in edges:
        adj[a].append(b); adj[b].append(a)
    seen=set();parts=[]
    for k in range(n):
        if k in seen:continue
        seen.add(k);q=[k];acc=[k]
        while q:
            for j in adj[q.pop()]:
                if j not in seen:seen.add(j);acc.append(j);q.append(j)
        parts.append(np.array(sorted(acc),dtype=int))
    return parts


def section_paths(inv, edges):
    e=inv[edges];links=np.unique(np.sort(e[e[:,0]!=e[:,1]],axis=1),axis=0)
    n=int(inv.max())+1
    adj=[[] for _ in range(n)]
    for a,b in links:adj[a].append(b);adj[b].append(a)
    paths=[];seen=set()
    for k in range(n):
        if len(adj[k])!=1 or k in seen:continue
        out=[];j=k
        while j not in seen:
            out.append(j);seen.add(j);other=[v for v in adj[j] if v not in seen]
            if len(other)>1:raise ValueError("Branched tie centerline.")
            if not other:break
            j=other[0]
        if len(out)<3 or len(adj[out[-1]])!=1:raise ValueError("Expected an open tube.")
        paths.append(np.array(out,dtype=int))
    if len(seen)!=n:raise ValueError("Explicit anchors require paths with two real tube ends.")
    return paths


def _rot(x):
    u,s,v=np.linalg.svd(x)
    if (s[...,1]<np.maximum(s[...,0]*1.e-10,1.e-25)).any():raise ValueError("Degenerate attachment frame.")
    u[...,:,-1]*=np.sign(np.linalg.det(u@v))[...,None]
    return u@v


def proper(P,Q):
    p=P-P.mean(axis=-2,keepdims=True);q=Q-Q.mean(axis=-2,keepdims=True)
    return _rot(np.swapaxes(p,-1,-2)@q)


def _norm(x):return np.linalg.norm(x,axis=-1)


def _unit(x):return x/np.maximum(_norm(x)[...,None],1e-24)


def _arcs(P):return np.r_[0.,np.cumsum(_norm(np.diff(P,axis=0)))]


def paths_setup(C,paths,unit):
    geo=[]
    for ids in paths:
        s=_arcs(C[ids])
        if (np.diff(s)*unit<=1.e-9).any():raise ValueError("Degenerate tube centerline.")
        # Smooth DISPLACEMENT over a physical arclength window. Do not smooth away authored rest bends.
        sig=max(np.median(np.diff(s))*2.,min(.025/unit,.095*s[-1]))
        g=np.exp(-.5*((s[:,None]-s[None,:])/sig)**2)
        ds=np.gradient(s);g*=ds[None,:];g/=g.sum(1)[:,None]
        geo.append((ids,s,g))
    return geo


def _transport(a,b):
    a,b=_unit(a),_unit(b);h=np.cross(a,b);c=np.clip(np.sum(a*b,axis=-1),-1.,1.)
    if np.any(c < -.99999):raise ValueError("Unresolved antiparallel tube tangent.")
    x,y,z=h.T;K=np.zeros((len(a),3,3))
    K[:,0,1]=z;K[:,1,0]=-z;K[:,1,2]=x;K[:,2,1]=-x;K[:,2,0]=y;K[:,0,2]=-y
    return np.eye(3)+K+K@K/(1.+c)[:,None,None]


def _tangent(P):
    return _unit(np.concatenate(((P[1]-P[0])[None],P[2:]-P[:-2],(P[-1]-P[-2])[None])))


def _rough_turn(P,s):
    tang=_unit(np.diff(P,axis=0)); bend=np.diff(tang,axis=0)
    if len(bend)<2:return np.zeros(len(bend))
    z=s[1:-1];sigma=2.5*np.median(np.diff(s))
    G=np.exp(-.5*((z[:,None]-z[None,:])/sigma)**2)
    G/=G.sum(1,keepdims=True)
    return np.degrees(2*np.arcsin(np.clip(.5*_norm(bend-G@bend),0.,1.)))


def _respace(P,s):
    arc=_arcs(P)
    if (np.diff(arc)<=1e-12).any():raise ValueError("Collapsed tube span.")
    return np.stack([np.interp(s/s[-1]*arc[-1],arc,P[:,j]) for j in range(3)],axis=1)


def _make_rings(X,rings,geo,base_rot,Cnew,anchor_poses):
    out=np.empty_like(X); C=X[rings].mean(1);rad=X[rings]-C[:,None]
    for ids,s,g in geo:
        rot=base_rot[ids]
        rot=rot@_transport(np.einsum('ni,nij->nj',_tangent(C[ids]),rot),_tangent(Cnew[ids]))
        for loc in (0,-1):
            index=int(ids[loc])
            if index in anchor_poses:
                # Full section at cap: exact author anchor's rigid pose. Fade twist into the tube.
                ref=anchor_poses[index][1]; d=s if loc==0 else s[-1]-s
                w=np.clip(1.-d/max(.075*s[-1],3*np.median(np.diff(s))),0.,1.)
                w=w*w*(3.-2.*w)
                rot=_rot((1.-w[:,None,None])*rot+w[:,None,None]*ref)
        out[rings[ids]]=np.einsum('nki,nij->nkj',rad[ids],rot)+Cnew[ids,None]
    return out


def _wrap(c, s, radius, proximity, *, unit, fixed_start, fixed_end):
    """Fit the free span to a smooth offset of the animated skin.

    Smooth the *correction* in material arc length. An odd extension at
    each constrained end gives zero displacement there and a free tangent.
    This allows a straight lead-in from an eyelet above the skin.
    """
    sigma = max(.015 / unit, 3. * np.median(np.diff(s)))
    ds = np.gradient(s)
    kernel = np.exp(-.5 * ((s[:, None] - s) / sigma)**2)
    if fixed_start:
        kernel -= np.exp(-.5 * ((s[:, None] + s) / sigma)**2)
    if fixed_end:
        kernel -= np.exp(-.5 * ((2. * s[-1] - s[:, None] - s) / sigma)**2)
    kernel = np.maximum(kernel, 0.) * ds / (np.sqrt(2. * np.pi) * sigma)
    if fixed_start:
        kernel[0] = 0.
    if fixed_end:
        kernel[-1] = 0.
    for _ in range(2):
        normal, distance = proximity(c)
        excess = np.clip(distance - radius - .00065 / unit, 0., .016 / unit)
        c = _respace(c - .75 * kernel @ (normal * excess[:, None]), s)
    return c


def _wrap_influence(s, motion, unit):
    """Limit tightening to the moving skin and its tension transition.

    A single active endpoint must not pull the far side of a tie into
    unrelated skin, an authored overpass or a knot. Use compact support
    in arc length, including when the path has uneven section spacing.
    """
    reach = min(.15 / unit, .45 * s[-1])
    u = np.clip((reach - np.abs(s[:, None] - s)) / (.4 * reach), 0., 1.)
    activity = np.minimum(1., _norm(motion) * unit / .005)
    return np.max(u * u * (3. - 2. * u) * activity, axis=1)


def solve(X,rings,geo,armed,soft_delta,anchors,*,skin_push=None,unit=1.,proximity=None,
          rest_gap=None):
    """Use source rig for the backbone and transfer only the smooth soft-minus-kinematic field."""
    rest=X[rings].mean(1);base=armed[rings].mean(1)
    rotations=proper(X[rings],armed[rings]); C=np.empty_like(base); fixed=set(anchors)
    for ids,s,g in geo:
        d=s[-1];clean=g@soft_delta[ids]
        c=base[ids].copy()
        fade=np.ones(len(s))
        for loc in (0,-1):
            j=int(ids[loc])
            if j in anchors:
                v=np.clip((s if loc==0 else d-s)/max(.24*d,8*np.median(np.diff(s))),0.,1.)
                weight=v*v*(3.-2.*v);fade*=weight
                c+=(1.-weight[:,None])*(anchors[j][0]-base[j])
        c+=fade[:,None]*clean
        for loc in (0,-1):
            j=int(ids[loc])
            if j in fixed:c[loc]=anchors[j][0]
        c = _respace(c, s)
        ends = int(ids[0]) in fixed, int(ids[-1]) in fixed
        if proximity is not None and any(ends):
            radius = _norm(X[rings[ids]] - rest[ids, None]).max(1)
            activation = _wrap_influence(s, soft_delta[ids], unit)
            if rest_gap is not None:
                # Only draw in spans that were close to the body at bind.
                # Preserve deliberate free space on hanging tails and bows.
                band = np.maximum(.008 / unit, 4. * radius)
                near = np.clip(2. - (rest_gap[ids] - radius) / band, 0., 1.)
                activation *= near * near * (3. - 2. * near)
            if activation.any():
                wrapped = _wrap(c, s, radius, proximity, unit=unit, fixed_start=ends[0], fixed_end=ends[1])
                c += activation[:, None] * (wrapped - c)
        C[ids] = c
    for it in range(12):
        Y=_make_rings(X,rings,geo,rotations,C,anchors)
        if skin_push is None:return Y
        delta=skin_push(Y,C)
        if _norm(delta).max()*unit<1.e-8:return Y
        if any(_norm(delta[i])*unit>1.e-6 for i in fixed):
            raise ValueError("A hard tie endpoint is trapped inside the actual body.")
        for ids,s,g in geo:
            # Blend neighbouring witnesses instead of switching discontinuously
            # between their normals. Iterate against the actual tube surface.
            sh=delta[ids].copy()
            active=np.flatnonzero(_norm(sh)>0.)
            if not len(active):continue
            if _norm(sh).max()*unit>.015:raise ValueError("Excessive tube penetration correction.")
            sig=max(.009/unit,4*np.median(np.diff(s)))
            kernel = np.exp(-.5 * ((s[:, None] - s[active]) / sig)**2)
            for loc in (0, -1):
                if int(ids[loc]) in fixed:
                    kernel *= 1. - np.exp(-2. * (s[:, None]-s[loc]) * (s[active]-s[loc]) / sig**2)
            weights = kernel * _norm(sh[active])
            p = (weights @ sh[active]) / np.maximum(weights.sum(1, keepdims=True), 1.e-24)
            p *= 1.15 * kernel.max(1, keepdims=True)
            # A global respace here would slide distant knots even for a
            # single, local contact. The LINEAR and strain gates still apply.
            C[ids] += p
    raise ValueError("Tube skin contact did not converge.")


def _tri_anchor(A,F,points,*,tree=None):
    from .cloth_proxy_effects import _center_faces
    from .ring_centerline import _bary
    points=np.asarray(points,dtype=float)
    tri=F[_center_faces(A,F,points,tree=tree)]
    return tri,_bary(A[tri],points)


def _edges(mesh):return np.array([tuple(x.vertices) for x in mesh.edges],dtype=int)


def bind_refs(refs,X,rings,geo,unit):
    from .cloth_proxy_effects import _world_points,_triangles
    from .ring_centerline import _bary
    from mathutils.bvhtree import BVHTree
    C=X[rings].mean(1);rad=_norm(X[rings]-C[:,None]).max(1)
    endpoints=sorted(int(j) for ids,_,_ in geo for j in (ids[0],ids[-1]))
    offers={j:[] for j in endpoints}; objects=[]
    for k,ref in enumerate(refs):
        ob=ref['object'];group=ref.get('vertex_group') or ''
        if ob.type!='MESH':raise ValueError("Tie anchor must be a mesh.")
        A=_world_points(ob);F=_triangles(ob.data);e=_edges(ob.data)
        if group:
            vg=ob.vertex_groups.get(group)
            if vg is None:raise ValueError("Unknown tie anchor vertex group: "+str(group))
            keep=np.array([any(t.group==vg.index and t.weight>0. for t in v.groups) for v in ob.data.vertices])
            if not np.any(keep):raise ValueError("Tie anchor vertex group is empty.")
        else:keep=np.ones(len(A),dtype=bool)
        ge=e[keep[e].all(1)] if group else e
        parts=[p for p in components(len(A),ge) if keep[p[0]]]; objects.append((ob,A,F))
        used=False
        for idx in parts:
            # A one/two-vertex marker still has an artist material point. Orient it
            # with a connected, non-collinear patch of its own mesh, never a distant nearest point.
            if len(idx)<3:
                if not group:continue
                support=idx.copy()
                for _ in range(2):
                    adjacent=e[np.isin(e,support).any(1)]
                    support=np.unique(np.r_[support,adjacent.ravel()])
                    if len(support)>=3 and np.linalg.matrix_rank(A[support]-A[support].mean(0),tol=1e-12)>=2:break
                else:raise ValueError("Isolated anchor marker has no orientable material patch.")
                weights=np.isin(support,idx).astype(float);weights/=weights.sum()
                ctr=weights@A[support]
                for j in endpoints:
                    d=float(_norm(C[j]-ctr))
                    if d<=min(.005/unit,max(2.5*rad[j],.001/unit)):
                        offers[j].append((d,k,support,weights,C[j]-ctr));used=True
                continue
            ff = None
            tree = None
            for j in endpoints:
                limit=min(.005/unit,max(2.5*rad[j],.001/unit))
                ctr=A[idx].mean(0); d=_norm(C[j]-ctr)
                # Rigid accessory/explicit region: bind the actual material centroid, not
                # the nearest part of a torus wall around the artist-designed hole.
                if d<=limit and _norm(A[idx]-ctr).max()<max(.030/unit,12*rad[j]):
                    offers[j].append((float(d),k,idx,None,C[j]-ctr));used=True;continue
                # For a sheet use a persistent triangle on the nominated surface region.
                if ff is None:
                    ff=F[np.isin(F,idx).all(1)]
                if not len(ff):continue
                if tree is None:
                    tree=BVHTree.FromPolygons(A.tolist(),ff.tolist(),all_triangles=True)
                p,n,i,dist=tree.find_nearest(C[j])
                if i is None or dist>limit:continue
                tri_ids=ff[int(i)]
                w=_bary(A[tri_ids][None],np.asarray([C[j]],dtype=float))[0]
                base=(A[tri_ids]*w[:,None]).sum(0);offers[j].append((float(dist),k,tri_ids,w,C[j]-base));used=True
        if not used:raise ValueError("No tube cap is near the nominated tie anchor: "+ob.name)
    pairs={j:min(v,key=lambda t:t[0]) for j,v in offers.items() if len(v)}
    if not pairs:raise ValueError("No supported endpoint matched an explicit anchor.")
    return objects,pairs


def anchor_pose(objects,pairs,actual):
    out={}
    for j,(d,k,ids,w,off) in pairs.items():
        A=objects[k][1][ids];B=actual[k][ids];R=proper(A,B)
        ctr=B.mean(0) if w is None else (B*w[:,None]).sum(0)
        out[j]=(ctr+off@R,R)
    return out


def skin_offset(Y,C,rings,iv,tri,skin,sf,tree,unit,fixed):
    from .cloth_proxy_effects import _skin_correction
    lines=Y[rings].reshape(-1,3);hits=[tree.find_nearest(p) for p in lines]
    pts=np.array([tuple(x[0]) for x in hits]);n=np.array([tuple(x[1]) for x in hits])
    d=np.einsum('ni,ni->n',lines-pts,n).reshape(rings.shape); n=n.reshape((*rings.shape,3))
    worst=d.argmin(1);idx=np.arange(len(rings));mn=d[idx,worst]
    # Numerical contact skin is checked again after interpolation; retain a physical 0.1mm clearance.
    gap=np.where(mn<.00006/unit,.00010/unit-mn,0.)
    for j in fixed:
        if mn[j]>=-1.e-8/unit:gap[j]=0.
    delta=n[idx,worst]*gap[:,None]
    if not np.any(gap):
        extra=_skin_correction(Y,tri,iv,len(rings),skin,sf,unit,tree,set())
        return extra
    return delta


def _check_tie(X,Y,rings,geo,st,anchors,skin,sf,tree,unit,*,sample,frame):
    from .cloth_proxy_effects import _ring_qc,_skin_probe
    C=Y[rings].mean(1)
    if not np.isfinite(Y).all():raise ValueError("Nonfinite tube.")
    # The center reference applies to fixed cap material ONLY, not unattached sections.
    # Actual cap error and independent physical skin/length/face metrics are gated below.
    row=_ring_qc(Y,C,st,self_pairs=set(),rest_pairs=set())
    for k in ('center_p95_mm','center_max_mm','worst_ring','rest_self_pairs','self_pairs','new_self_pairs','first_new_pair'):
        row.pop(k,None)
    var=[]; turn=[]
    for ids,s,_ in geo:
        l=_arcs(C[ids]);var.append(float(l[-1]/s[-1]))
        d1=_unit(np.diff(C[ids],axis=0)); r1=np.arccos(np.clip((d1[1:]*d1[:-1]).sum(1),-1,1))
        d0=_unit(np.diff(X[rings[ids]].mean(1),axis=0)); r0=np.arccos(np.clip((d0[1:]*d0[:-1]).sum(1),-1,1))
        rough=_rough_turn(C[ids],s)-_rough_turn(X[rings[ids]].mean(1),s)
        turn.append(dict(max_added_local_crease_deg=float(rough.max()),added_creases_over_8deg=int((rough>8.).sum()),peak_deg=float(np.rad2deg(r1.max())),max_new_turn_deg=float(np.rad2deg((r1-r0).max())),total_curvature_ratio=float(r1.sum()/max(1.e-9,r0.sum()))))
    pair,ds=_skin_probe(Y,st['tri'],C,skin,sf,unit,tree)
    cap={str(j):float(_norm(C[j]-v[0])*1000.*unit) for j,v in anchors.items()}
    row.update(frame=float(frame),arc_ratio=var,bends=turn,cap_target_error_mm=cap,cap_error_max_mm=max(cap.values()),
               skin_transverse_pairs=len(pair),inside_vertices=int((ds[:len(Y)]<-.001).sum()),inside_mm=float(max(0.,-ds.min())))
    lo,hi=row['short_ratio'];al,ah=row['all_ratio'];cl,ch=row['circum_ratio']
    if (not (min(var)>=.95 and max(var)<=1.05) or lo<.8 or hi>1.25 or al<.5 or ah>2.
            or cl<.8 or ch>1.25 or row['flipped_faces'] or row['collapsed_rings'] or (sample and row['rigid_fit_max_mm']>.001)
            or any(b['added_creases_over_8deg'] for b in turn) or row['cap_error_max_mm']>.2 or pair or row['inside_mm']>.001):
        raise ValueError(f"Soft tie F{frame:g} failed: arc {min(var):.5g}..{max(var):.5g}, short {lo:.5g}..{hi:.5g}, all {al:.5g}..{ah:.5g}, "
                         f"flips {row['flipped_faces']}, new sharp bends {sum(b['added_creases_over_8deg'] for b in turn)}, cap {row['cap_error_max_mm']:.5g} mm, skin cuts {len(pair)}, inside {row['inside_mm']:.5g} mm.")
    return row


def _exclusive_pc2(path, frames, start, step):
    """Publish a complete cache atomically, without replacing even a racing/dangling entry."""
    import os
    import tempfile
    from .garment_transfer import write_pc2
    if path.suffix.lower() != '.pc2' or path.is_symlink():
        raise ValueError("A new regular .pc2 path is required.")
    path.parent.mkdir(parents=True,exist_ok=True)
    stage_dir=Path(tempfile.mkdtemp(dir=path.parent,prefix='.nedo-tie-'))
    staged=stage_dir/'visual.pc2'
    try:
        write_pc2(staged,frames,start_frame=float(start),sample_rate=float(step))
        if os.name=='nt':
            os.rename(staged,path)  # On Windows rename, unlike replace, never clobbers a destination.
        else:
            os.link(staged,path)  # Atomic no-replace publication on the same filesystem.
        return _file_id(path)
    finally:
        for q in (staged,staged.with_suffix('.pc2.tmp')):
            if q.is_file():q.unlink()
        stage_dir.rmdir()


def _file_id(path):
    st=path.stat()
    return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns


def _mid_metrics(actual, armed, rings, mid, delta, unit):
    """Keep numeric reports well-defined for sparse, unevenly spaced tubes."""
    metrics = {}
    for name, values in (
        ('mid_vs_author_armature', actual[rings[mid]].mean(1) - armed[rings[mid]].mean(1)),
        ('mid_actual_soft_field', delta[mid]),
    ):
        distance = _norm(values) * (1000. * unit)
        metrics[name + '_p95_mm'] = float(np.percentile(distance, 95)) if len(mid) else 0.
        metrics[name + '_max_mm'] = float(distance.max()) if len(mid) else 0.
    metrics['mid_sections'] = int(len(mid))
    return metrics


def bake_anchored(scene,body,ob,path,refs,*,context,frame_start,frame_end,mod_name,attach=True,subsamples=4,session=None):
    import bpy
    from .cloth_proxy_effects import _ring_map,_triangles,_world_points,_ring_qc_input,_skin_bvh,_interframe_minima
    from .importer import attach_pc2_mesh_cache
    if isinstance(subsamples,bool) or int(subsamples)!=subsamples or not 1<=subsamples<=8:
        raise ValueError("Invalid visual tie subsampling.")
    if body is None or ob is None or body==ob or not mod_name:
        raise ValueError("Distinct real body, tie and modifier name required.")
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    if path.suffix.lower()!='.pc2' or path.is_symlink() or tmp.is_symlink() or path.exists() or tmp.exists() or (attach and ob.modifiers.get(mod_name)):raise ValueError("Tie cache naming collision.")
    if not refs or any(x['object'] in (ob,body) for x in refs):raise ValueError("Nominate a distinct material anchor object.")
    bmods=[m for m in body.modifiers if m.type=='MESH_CACHE' and m.name.startswith('NeDO_SoftBody') and m.show_viewport and m.show_render]
    if not bmods:raise ValueError("The real body needs an enabled soft cache.")
    if any(m.type not in {'WEIGHTED_NORMAL','ARMATURE'} and m.show_viewport for m in ob.modifiers) or ob.data.shape_keys:
        raise ValueError("Anchored tie requires a clean rest tube without an active prior cache.")
    ctx=context or bpy.context;saved=(scene.frame_current,scene.frame_subframe); arms=[(m,m.show_viewport,m.show_render) for m in ob.modifiers if m.type=='ARMATURE']
    use_session = (
        session is not None
        and session.body == body
        and session.frame_start == frame_start
        and session.frame_end == frame_end
        and session.subsamples == subsamples
        and session.has_kinematic_body
    )
    old=[] if use_session else [(m,m.show_viewport,m.show_render) for m in bmods]
    success=False;written=None;new_mod=None
    shells={}
    if not use_session:
        for row in refs:
            for m in row['object'].modifiers:
                if m.type in {'SOLIDIFY','WEIGHTED_NORMAL'}:
                    key = m.as_pointer() if hasattr(m, 'as_pointer') else id(m)
                    shells[key]=(m,bool(m.show_viewport))
    arrays=[]; reports=[]; mids=[]; prev_gram=None
    def seek(t):
        scene.frame_set(int(np.floor(t)),subframe=float(t-np.floor(t)));ctx.view_layer.update()
        return ctx.evaluated_depsgraph_get()
    try:
        if use_session:
            X = session.get_rest_points(ob)
            A = session.rest_body
        else:
            for m,_ in shells.values():m.show_viewport=False
            dg=seek(frame_start)
            X,A=_world_points(ob),_world_points(body)
        rings,ed,iv=_ring_map(ob.data);paths=section_paths(iv,ed)
        # Verify that the terminal section really is a capped or open mesh boundary.
        ends={int(j) for p in paths for j in (p[0],p[-1])}
        caps={int(iv[p.vertices[0]]) for p in ob.data.polygons if len(p.vertices)>2 and len(set(iv[list(p.vertices)]))==1}
        if not ends:raise ValueError("No tube ends.")
        if caps and not ends.issubset(caps):raise ValueError("Incomplete or inconsistent tube caps.")
        tri = _triangles(ob.data)
        if use_session:
            sf = session.skin_faces
            sf_list = session.skin_faces_list
            rest_tree = session.get_rest_body_bvh()
        else:
            sf = _triangles(body.data)
            sf_list = sf.tolist()
            rest_tree = _skin_bvh(A, sf, faces_list=sf_list)
        unit=float(scene.unit_settings.scale_length)
        st=_ring_qc_input(X,rings,ed,iv,tri,unit);C=X[rings].mean(1);geo=paths_setup(C,paths,unit)
        objects,pairs=bind_refs(refs,X,rings,geo,unit)
        ids,w=_tri_anchor(A,sf,C,tree=rest_tree)
        rest_gap = np.array([rest_tree.find_nearest(p)[3] for p in C])
        n=1+(frame_end-frame_start)*subsamples
        def mesh_poses(dg, step_ctx=None):
            if step_ctx is not None:
                out=[step_ctx.get_world_points(o) for o,_,_ in objects]
            else:
                out=[_world_points(o,True,dg) for o,_,_ in objects]
            if any(q.shape!=a.shape for q,(_,a,_) in zip(out,objects)):raise ValueError("Tie anchor topology changed.")
            return anchor_pose(objects,pairs,out)
        kinematic_body = None
        sample_skins = {}
        sample_trees = {}
        if not use_session:
            # Hoist NeDO_SoftBody cache toggle out of the per-sample loop (2 toggles total).
            for m,_,_ in old:m.show_viewport=False
            kinematic_body = []
            for k in range(n):
                t = frame_start + k / subsamples
                kinematic_body.append(_world_points(body, True, seek(t)))
            for m,vp,_ in old:m.show_viewport=vp
        for k in range(n):
            t=frame_start+k/subsamples
            if use_session:
                S = session.soft_body[k]
                BA = session.kinematic_body[k]
                armed = session.get_armed_points(ob, k)
                anchor_pts = [session.get_anchor_points(o, k) for o, _, _ in objects]
                if any(q.shape != a.shape for q, (_, a, _) in zip(anchor_pts, objects)):
                    raise ValueError("Tie anchor topology changed.")
                anchors = anchor_pose(objects, pairs, anchor_pts)
                if S.shape!=A.shape or armed.shape!=X.shape:raise ValueError("Tie/body topology changed.")
                if BA.shape!=A.shape:raise ValueError("Body kinematic/soft correspondence changed.")
                tree = session.get_sample_body_bvh(k)
                M = session.get_matrix_world(ob, k)
            else:
                dg=seek(t); S=_world_points(body,True,dg); armed=_world_points(ob,True,dg);anchors=mesh_poses(dg)
                if S.shape!=A.shape or armed.shape!=X.shape:raise ValueError("Tie/body topology changed.")
                BA = kinematic_body[k]
                if BA.shape!=A.shape:raise ValueError("Body kinematic/soft correspondence changed.")
                if k == 0 and np.array_equal(S, A):
                    tree = rest_tree
                else:
                    tree = _skin_bvh(S, sf, faces_list=sf_list)
                sample_skins[k] = S
                sample_trees[k] = tree
                M = np.asarray(ob.evaluated_get(dg).matrix_world, dtype=float)
            delta=np.einsum('ni,nij->nj',w,(S-BA)[ids])
            try:
                def proximity(points):
                    hits = [tree.find_nearest(p) for p in points]
                    normal = np.array([tuple(hit[1]) for hit in hits])
                    offsets = points - np.array([tuple(hit[0]) for hit in hits])
                    return normal, np.einsum('ij,ij->i', offsets, normal)
                Y = solve(X, rings, geo, armed, delta, anchors, unit=unit,
                          skin_push=lambda y, c: skin_offset(y, c, rings, iv, tri, S, sf, tree, unit, pairs),
                          proximity=proximity, rest_gap=rest_gap)
                lin=M[:3,:3]; gram=lin.T@lin
                if prev_gram is not None and not np.allclose(prev_gram,gram,atol=1.e-12,rtol=1.e-7):raise ValueError("Changing tie object scale.")
                local=((Y-M[:3,3])@np.linalg.inv(lin).T).astype(np.float32); actual=local.astype(float)@lin.T+M[:3,3]
                rq=_check_tie(X,actual,rings,geo,st,anchors,S,sf,tree,unit,sample=True,frame=t)
                mid=np.concatenate([p[(s>.25*s[-1])&(s<.75*s[-1])] for p,s,_ in geo])
                rq.update(_mid_metrics(actual, armed, rings, mid, delta, unit))
                rq['all_actual_soft_field_max_mm']=float(_norm(delta).max()*unit*1000.)
                rq['active_soft_sections_over_0p01mm']=int((_norm(delta)*unit*1000.>.01).sum())
                if arrays:
                    vals=_interframe_minima(arrays[-1].astype(float)@lin.T+M[:3,3],actual,st)
                    if vals[0]<.5 or min(vals[1:])<.8:raise ValueError("Tie cache LINEAR segment collapses.")
                    rq['linear_min_all_short_circum']=list(vals)
                reports.append(rq);arrays.append(local);prev_gram=gram
            except ValueError as ex:raise ValueError(f"Anchored tie sample {t:g}: {ex}") from ex
        written=_exclusive_pc2(path,np.stack(arrays),frame_start,1./subsamples)

        def _verify_step(k, t, dg, step_ctx=None):
            act = step_ctx.get_world_points(ob) if step_ctx is not None else _world_points(ob, True, dg)
            M = step_ctx.get_matrix_world(ob) if step_ctx is not None else np.asarray(ob.evaluated_get(dg).matrix_world)
            q=arrays[k//2].astype(float) if k%2==0 else (arrays[k//2].astype(float)+arrays[k//2+1])*.5
            predicted=q@M[:3,:3].T+M[:3,3];err=float(_norm(act-predicted).max()*1000.*unit)
            if err>.001:raise ValueError(f"Actual tie PC2 playback diverges at {t:g}: {err:g} mm.")
            if k%2==0 and np.array_equal(act,predicted):
                reports[k//2]['playback_error_mm']=err;return
            if step_ctx is not None:
                S, probe_tree = step_ctx.get_body_bvh()
            else:
                S = _world_points(body, True, dg)
                if k % 2 == 0 and (k // 2) in sample_skins and np.array_equal(S, sample_skins[k // 2]):
                    probe_tree = sample_trees[k // 2]
                else:
                    probe_tree = _skin_bvh(S, sf, faces_list=sf_list)
            row=_check_tie(X,act,rings,geo,st,mesh_poses(dg, step_ctx=step_ctx),S,sf,probe_tree,unit,sample=k%2==0,frame=t)
            row['playback_error_mm']=err
            if k%2: mids.append(row)
            else:reports[k//2].update(row)

        if attach:
            new_mod=attach_pc2_mesh_cache(ctx,ob,path,mod_name=mod_name,frame_start=float(frame_start*subsamples))
            new_mod.frame_scale=float(subsamples)
            for m,_,_ in arms:m.show_viewport=False;m.show_render=False
        result=dict(pc2_path=str(path),frame_start=frame_start,frame_end=frame_end,frames=frame_end-frame_start+1,
                    transport_version='ANCHORED_TUBE_V1',visual_samples=n,sample_rate=1./subsamples,
                    modifier=new_mod.name if new_mod else None,playback_checked_times=0,points=len(X),rings=len(rings),paths=len(paths),
                    anchors=[dict(ring=int(j),object=objects[k][0].name,rest_distance_mm=float(d*unit*1000),
                                  rest_vertices=len(ids0)) for j,(d,k,ids0,_,_) in pairs.items()],
                    frame_quality=reports,interpolated_quality=mids)

        def _finalize():
            result['playback_checked_times'] = n + len(mids) if attach else 0

        if attach:
            if use_session:
                session.register_playback_verifier(_verify_step, _finalize)
            else:
                for k in range(2*n-1):
                    t=frame_start+k/(2.*subsamples);dg=seek(t)
                    _verify_step(k, t, dg)
                _finalize()
        success=True
        return result
    finally:
        if not use_session:
            for m,flag in shells.values():m.show_viewport=flag
            for m,vp,r in old:m.show_viewport=vp;m.show_render=r
        if not success:
            partial=ob.modifiers.get(mod_name) if attach and written else None
            if partial is not None:ob.modifiers.remove(partial)
            for m,vp,r in arms:m.show_viewport=vp;m.show_render=r
            if written and path.is_file() and not path.is_symlink() and _file_id(path)==written:path.unlink()
        if not use_session:
            scene.frame_set(saved[0],subframe=saved[1]);ctx.view_layer.update()

