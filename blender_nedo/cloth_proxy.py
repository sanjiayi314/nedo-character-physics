# SPDX-License-Identifier: Apache-2.0
"""Non-destructive, pre-submit simulation meshes and downstream visual bindings."""
from __future__ import annotations

import hashlib
import heapq
import json
from pathlib import Path
from uuid import uuid4

import numpy as np


def _digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def proxy_subset(x, triangles, pins, target=4500, extra=(), *, face_accept=None):
    """Quality-ordered endpoint collapses in metric rest space. No source point is moved.

    Only straight, non-pinned boundary chains may simplify. Pin one-rings, seam
    vertices and geometric corners remain exact; cumulative boundary deviation
    is checked against all source points on the replacement chord.
    """
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(triangles)
    p = np.asarray(pins, dtype=float)
    if (x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all()
            or t.ndim != 2 or t.shape[1] != 3 or not t.size
            or t.dtype.kind not in 'iu' or t.min() < 0 or t.max() >= len(x)
            or p.shape != (len(x),) or not np.isfinite(p).all() or (p < 0).any()
            or isinstance(target, bool) or not isinstance(target, (int, np.integer)) or target < 1):
        raise ValueError('Invalid metric coordinates, triangles, pins, or target_tris.')
    from math import sqrt, cos, radians
    n_verts = len(x)
    n_tris = len(t)
    t64 = np.asarray(t, dtype=np.int64)
    if ((t64[:, 0] == t64[:, 1]).any() or (t64[:, 1] == t64[:, 2]).any()
            or (t64[:, 2] == t64[:, 0]).any()):
        raise ValueError('Duplicate or degenerate input face.')
    v0 = x[t64[:, 0]]; v1 = x[t64[:, 1]]; v2 = x[t64[:, 2]]
    u_vec = v1 - v0; g_vec = v2 - v0; bc_vec = v2 - v1
    normals = np.cross(u_vec, g_vec)
    area2_arr = np.linalg.norm(normals, axis=1)
    if (area2_arr <= 0.).any():
        raise ValueError('Duplicate or degenerate input face.')
    if len(np.unique(np.sort(t64, axis=1), axis=0)) != n_tris:
        raise ValueError('Duplicate or degenerate input face.')
    e1_arr = (u_vec * u_vec).sum(axis=1)
    e2_arr = (bc_vec * bc_vec).sum(axis=1)
    e3_arr = (g_vec * g_vec).sum(axis=1)
    longest_arr = np.maximum(np.maximum(e1_arr, e2_arr), e3_arr)
    quality_arr = 3.4641016151377544 * area2_arr / (e1_arr + e2_arr + e3_arr)
    ar_arr = longest_arr / area2_arr

    xyz = [tuple(row) for row in x.tolist()]
    def key(a,b):
        return (a,b) if a<b else (b,a)
    def measure(q):
        i,j,k=q
        ax,ay,az=xyz[i];bx,by,bz=xyz[j];cx,cy,cz=xyz[k]
        u=bx-ax;v=by-ay;w=bz-az
        g=cx-ax;h=cy-ay;kz=cz-az
        nx=v*kz-w*h;ny=w*g-u*kz;nz=u*h-v*g
        area2=sqrt(nx*nx+ny*ny+nz*nz)
        e1=u*u+v*v+w*w
        dx=cx-bx;dy=cy-by;dz=cz-bz
        e2=dx*dx+dy*dy+dz*dz
        e3=g*g+h*h+kz*kz
        longest=e1 if e1>=e2 else e2
        if e3>longest:longest=e3
        if area2<=0.: return (nx,ny,nz),0.,0.,float('inf'),longest
        return (nx,ny,nz),area2,3.4641016151377544*area2/(e1+e2+e3),longest/area2,longest
    inc=[set() for _ in range(n_verts)]; adj=[set() for _ in range(n_verts)]
    faces=[tuple(row) for row in t.tolist()]
    n_list=normals.tolist()
    a2_list=area2_arr.tolist()
    q_list=quality_arr.tolist()
    ar_list=ar_arr.tolist()
    l_list=longest_arr.tolist()
    ms=[(tuple(n_list[f]),a2_list[f],q_list[f],ar_list[f],l_list[f]) for f in range(n_tris)]
    orig_q=q_list[:]
    alive_faces=n_tris
    edge_inc={}
    for f,(i,j,k) in enumerate(faces):
        inc[i].add(f);inc[j].add(f);inc[k].add(f)
        for a,b in ((i,j),(j,k),(k,i)):
            e=(a,b) if a<b else (b,a)
            cw=edge_inc.get(e)
            if cw is None:
                edge_inc[e]=(1,1 if a<b else -1)
                adj[a].add(b);adj[b].add(a)
            else:
                edge_inc[e]=(cw[0]+1,cw[1]+(1 if a<b else -1))
    if any(c>2 or (c==2 and w!=0) for c,w in edge_inc.values()):
        raise ValueError('Inconsistent winding or non-manifold simulation surface.')
    if any(not row for row in inc):
        raise ValueError('Isolated vertices are not a single-layer cloth surface.')
    lock=set(map(int,extra))
    if any(i<0 or i>=len(x) for i in lock): raise ValueError('Invalid protected source vertex.')
    for i in np.flatnonzero(p): lock.update(adj[i]);lock.add(int(i))
    boundary=[set() for _ in range(n_verts)]; path={}
    for (a,b),(count,_) in edge_inc.items():
        if count==1:
            boundary[a].add(b);boundary[b].add(a)
    cs=cos(radians(8.)); tol2=.0005**2
    def straight(a,s,b):
        ax,ay,az=xyz[a];sx,sy,sz=xyz[s];bx,by,bz=xyz[b]
        ux=sx-ax;uy=sy-ay;uz=sz-az
        vx=bx-sx;vy=by-sy;vz=bz-sz
        return ux*vx+uy*vy+uz*vz>cs*sqrt((ux*ux+uy*uy+uz*uz)*(vx*vx+vy*vy+vz*vz))
    def chord_ok(a,b,verts):
        ax,ay,az=xyz[a];bx,by,bz=xyz[b]
        vx=bx-ax;vy=by-ay;vz=bz-az
        L=vx*vx+vy*vy+vz*vz
        if L<=0.:return False
        inv_L=1./L
        for i in verts:
            px,py,pz=xyz[i]
            ux=px-ax;uy=py-ay;uz=pz-az
            h=(ux*vx+uy*vy+uz*vz)*inv_L
            if h<0.:h=0.
            elif h>1.:h=1.
            dx=ux-h*vx;dy=uy-h*vy;dz=uz-h*vz
            if dx*dx+dy*dy+dz*dz>=tol2:return False
        return True
    for s,row in enumerate(boundary):
        if row and (len(row)!=2 or not straight(min(row),s,max(row))):
            lock.add(s)
    # Equilateral edge length for the unchanged physical area and target face count.
    target2=2.*float(area2_arr.sum())/(sqrt(3.)*min(n_tris,target))
    max2=min(.025**2,16.*target2)
    # Repair poor *source* diagonals before their alternative endpoints can be
    # removed. Each flip removes at least one offending face and creates no
    # offending face; all original pin-star triangles are immutable.
    immutable={f for f,q in enumerate(faces) if any(p[i]>0 for i in q)}
    def repair_source_diagonals():
        for f in sorted(range(n_tris),key=lambda j:(-ms[j][3],j)):
            m0=ms[f]
            if f in immutable or (m0[3]<=12. and m0[4]<=max2):continue
            original=faces[f]
            candidates=[]
            for i in range(3):
                a,b,c=original[i],original[(i+1)%3],original[(i+2)%3]
                if a in lock and b in lock:continue
                other=(inc[a]&inc[b])-{f}
                if len(other)!=1:continue
                g=next(iter(other))
                if g in immutable:continue
                d=next(j for j in faces[g] if j not in (a,b))
                if d in adj[c]:continue
                m1=ms[g]; qs=((c,a,d),(c,d,b));new=tuple(measure(q) for q in qs)
                if any(m[3]>12. or m[4]>max2 or m[2]<min(.15,.5*max(m0[2],m1[2])) for m in new):continue
                if any(m[0][0]*old[0][0]+m[0][1]*old[0][1]+m[0][2]*old[0][2]<=.1*m[1]*old[1]
                       for m in new for old in (m0,m1)):continue
                candidates.append((max(m[3] for m in new),max(m[4] for m in new),
                                   g,a,b,c,d,qs,new))
            for _,__,g,a,b,c,d,qs,new in sorted(candidates,key=lambda record:record[:3]):
                if face_accept is not None and not face_accept(qs):continue
                for j,q,m in zip((f,g),qs,new):
                    for v in faces[j]:inc[v].remove(j)
                    faces[j]=q;ms[j]=m
                    for v in q:inc[v].add(j)
                adj[a].remove(b);adj[b].remove(a);adj[c].add(d);adj[d].add(c)
                break
    if n_tris>target:repair_source_diagonals()
    heap=[]; active={}; cached={}; rejected_at_ver={}; ver=[0]*n_verts
    inv_target2=1./target2
    def plan(s,d,joint,n_joint,build=False,_inc=inc,_faces=faces,_ms=ms,_orig_q=orig_q,
             _xyz=xyz,_adj=adj,_lock=lock,_boundary=boundary,_sqrt=sqrt,
             _max2=max2,_inv_t2=inv_target2):
        inc_s=_inc[s]
        if s in _lock or not inc_s:return None
        bnd_s=_boundary[s]
        if bnd_s:
            if n_joint!=1 or d not in bnd_s or len(bnd_s)!=2:return None
            a=next(iter(bnd_s-{d}))
            if not straight(a,s,d) or not chord_ok(a,d,(*path.get(key(a,s),()),s,*path.get(key(s,d),()))):return None
        elif n_joint!=2:return None
        changed={} if build else None
        minq=1.;worst_ar=1.;worst_len=0.;unhealthy=False
        inc_d=_inc[d]
        dx0,dy0,dz0=_xyz[d]
        for f in inc_s:
            old=_ms[f]
            if old[3]>12. or old[4]>_max2:unhealthy=True
            if f in joint:continue
            i0,i1,i2=_faces[f]
            if i0==s:
                o1=i1;o2=i2
                ax,ay,az=dx0,dy0,dz0
                bx,by,bz=_xyz[i1]
                cx,cy,cz=_xyz[i2]
            elif i1==s:
                o1=i0;o2=i2
                ax,ay,az=_xyz[i0]
                bx,by,bz=dx0,dy0,dz0
                cx,cy,cz=_xyz[i2]
            else:
                o1=i0;o2=i1
                ax,ay,az=_xyz[i0]
                bx,by,bz=_xyz[i1]
                cx,cy,cz=dx0,dy0,dz0
            inc_o1=_inc[o1];inc_o2=_inc[o2]
            for g in inc_o1:
                if g in inc_o2 and g in inc_d:
                    return None  # tetrahedron / duplicate destination face
            u=bx-ax;v=by-ay;w=bz-az
            g1=cx-ax;h1=cy-ay;k1=cz-az
            e1=u*u+v*v+w*w
            ex=cx-bx;ey=cy-by;ez=cz-bz
            e2=ex*ex+ey*ey+ez*ez
            e3=g1*g1+h1*h1+k1*k1
            longest=e1 if e1>=e2 else e2
            if e3>longest:longest=e3
            if longest>_max2:return None
            nx=v*k1-w*h1;ny=w*g1-u*k1;nz=u*h1-v*g1
            area2=_sqrt(nx*nx+ny*ny+nz*nz)
            if area2<=0.:return None
            ar=longest/area2
            if ar>12.:return None
            quality=3.4641016151377544*area2/(e1+e2+e3)
            oq=_orig_q[f]
            ref_q=oq if oq>=old[2] else old[2]
            min_allowed=.15 if .5*ref_q>=.15 else .5*ref_q
            if quality<min_allowed:return None
            on=old[0]
            if nx*on[0]+ny*on[1]+nz*on[2]<=.1*area2*old[1]:
                return None
            if build:
                q=(d,i1,i2) if i0==s else ((i0,d,i2) if i1==s else (i0,i1,d))
                changed[f]=(q,((nx,ny,nz),area2,quality,ar,longest))
            if quality<minq:minq=quality
            if ar>worst_ar:worst_ar=ar
            if longest>worst_len:worst_len=longest
        # Penalize concentration (long chords, irregular target valence) as well as shape.
        val=len(_adj[s])+len(_adj[d])-2-2*n_joint
        val_goal=4 if _boundary[d] else 6
        dv=val-val_goal
        q_pen=1.-minq
        ar_pen=worst_ar*.25
        sx,sy,sz=_xyz[s]
        dsx=sx-dx0;dsy=sy-dy0;dsz=sz-dz0
        sd2=dsx*dsx+dsy*dsy+dsz*dsz
        score=(.42*sd2*_inv_t2+.36*worst_len*_inv_t2+.65*q_pen*q_pen
               +.18*ar_pen*ar_pen+.035*dv*dv-(40. if unhealthy else 0.))
        return score,changed
    def options(a,b,build=False,_inc=inc,_adj=adj,_lock=lock,_faces=faces):
        inc_a=_inc[a]
        if not inc_a or b not in _adj[a] or (a in _lock and b in _lock):return ()
        both=inc_a&_inc[b]
        n_both=len(both)
        if not n_both or n_both>2 or alive_faces-n_both<target:return ()
        adj_a=_adj[a];adj_b=_adj[b]
        small,large=(adj_a,adj_b) if len(adj_a)<=len(adj_b) else (adj_b,adj_a)
        if n_both==1:
            f0=next(iter(both))
            i0,i1,i2=_faces[f0]
            w0=i0 if (i0!=a and i0!=b) else (i1 if (i1!=a and i1!=b) else i2)
            cnt=0
            for v in small:
                if v in large:
                    if v!=w0:return ()
                    cnt+=1
            if cnt!=1:return ()
        else:
            it=iter(both)
            f0=next(it);f1=next(it)
            i0,i1,i2=_faces[f0]
            w0=i0 if (i0!=a and i0!=b) else (i1 if (i1!=a and i1!=b) else i2)
            i0,i1,i2=_faces[f1]
            w1=i0 if (i0!=a and i0!=b) else (i1 if (i1!=a and i1!=b) else i2)
            if w0==w1:return ()
            cnt=0
            for v in small:
                if v in large:
                    if v!=w0 and v!=w1:return ()
                    cnt+=1
            if cnt!=2:return ()
        res_ab=plan(a,b,both,n_both,build)
        res_ba=plan(b,a,both,n_both,build)
        if res_ab is None and res_ba is None:return ()
        if res_ba is None:return ((res_ab[0],a,b,res_ab[1],both),)
        if res_ab is None:return ((res_ba[0],b,a,res_ba[1],both),)
        o1=(res_ab[0],a,b,res_ab[1],both)
        o2=(res_ba[0],b,a,res_ba[1],both)
        return (o1,o2) if o1[:3]<=o2[:3] else (o2,o1)
    for a,b in edge_inc:
        if a in lock and b in lock:continue
        opts=options(a,b,False)
        if opts:
            active[(a,b)]=(0,0)
            heap.append((opts[0][0],(a,b),0,0))
    heapq.heapify(heap)
    heappop=heapq.heappop; heappush=heapq.heappush
    while alive_faces>target:
        while alive_faces>target and heap:
            _,e,va,vb=heappop(heap)
            if active.get(e)!=(va,vb):continue
            a,b=e
            if not inc[a] or b not in adj[a]:
                del active[e];cached.pop(e,None)
                continue
            if ver[a]!=va or ver[b]!=vb:
                opts=options(a,b,True)
                if not opts:
                    del active[e];cached.pop(e,None)
                    continue
                new_score=opts[0][0]
                nva=ver[a];nvb=ver[b]
                if heap and (new_score>heap[0][0] or (new_score==heap[0][0] and e>heap[0][1])):
                    active[e]=(nva,nvb);cached[e]=opts
                    heappush(heap,(new_score,e,nva,nvb))
                    continue
            else:
                opts=cached.pop(e,None)
                if opts is None:
                    opts=options(a,b,True)
                    if not opts:
                        del active[e]
                        continue
            del active[e];cached.pop(e,None)
            collapsed=False
            for _,s,d,changed,both in opts:
                if alive_faces-len(both)<target:continue
                if face_accept is not None and not face_accept([q for q,_ in changed.values()]):continue
                collapsed=True
                if boundary[s]:
                    bnd_a=next(iter(boundary[s]-{d}))
                    path[key(bnd_a,d)]=(*path.pop(key(bnd_a,s),()),s,*path.pop(key(s,d),()))
                    boundary[bnd_a].remove(s);boundary[d].remove(s)
                    boundary[bnd_a].add(d);boundary[d].add(bnd_a);boundary[s].clear()
                old_adj_s=list(adj[s])
                touched=adj[s]|adj[d]|{s,d}
                opp_both=[]
                for f in both:
                    for i in faces[f]:
                        if i!=s and i!=d:opp_both.append(i)
                for f in list(inc[s]):
                    i0,i1,i2=faces[f]
                    inc[i0].remove(f);inc[i1].remove(f);inc[i2].remove(f)
                    faces[f]=None;ms[f]=None
                    alive_faces-=1
                for f,(q,m) in changed.items():
                    faces[f]=q;ms[f]=m
                    inc[q[0]].add(f);inc[q[1]].add(f);inc[q[2]].add(f)
                    alive_faces+=1
                # Incremental adjacency maintenance for s -> d collapse.
                for v in old_adj_s:
                    adj[v].remove(s)
                    ek=(s,v) if s<v else (v,s)
                    active.pop(ek,None);cached.pop(ek,None)
                    if rejected_at_ver:rejected_at_ver.pop(ek,None)
                adj[s].clear()
                adj_d=adj[d]
                for q,_ in changed.values():
                    for v in q:
                        if v!=d:
                            adj_d.add(v);adj[v].add(d)
                for w in opp_both:
                    if not (inc[d]&inc[w]):
                        adj_d.discard(w);adj[w].discard(d)
                for v in touched:
                    ver[v]+=1
                # Edges already in `active` are invalidated lazily via `ver[v]`;
                # submit newly created / inactive edges incident to `d`.
                d_locked=d in lock
                for v in adj_d:
                    if d_locked and v in lock:continue
                    ek=(d,v) if d<v else (v,d)
                    if ek not in active:
                        nopts=options(ek[0],ek[1],False)
                        if nopts:
                            nva=ver[ek[0]];nvb=ver[ek[1]]
                            active[ek]=(nva,nvb)
                            heappush(heap,(nopts[0][0],ek,nva,nvb))
                break
            if not collapsed:
                rejected_at_ver[e]=(ver[a],ver[b])
        if alive_faces<=target:break
        # Fallback sweep: recover any previously invalid or rejected edge whose endpoints changed.
        refilled=False
        for u,neighbors in enumerate(adj):
            if not neighbors:continue
            u_locked=u in lock
            for v in neighbors:
                if u<v and not (u_locked and v in lock):
                    ek=(u,v)
                    if ek in active or rejected_at_ver.get(ek)==(ver[u],ver[v]):continue
                    nopts=options(u,v,False)
                    if nopts:
                        nva=ver[u];nvb=ver[v]
                        active[ek]=(nva,nvb)
                        heap.append((nopts[0][0],ek,nva,nvb))
                        refilled=True
        if not refilled:break
        heapq.heapify(heap)
    # A shortest *endpoint fan* is not the only legal triangulation of a vertex
    # star. On coarse metric grids its long diagonal can exceed the hard cap even
    # though another triangulation of exactly the same rim fits. Retriangulate
    # only as a fallback: no moved/created points, no changed material interface.
    def retriangulate_star(s):
        nonlocal alive_faces
        old=sorted(inc[s]);rim={};incoming=set()
        if s in lock or not 3<=len(old)<=16:return False
        boundary_vertex=bool(boundary[s])
        if alive_faces-(1 if boundary_vertex else 2)<target:return False
        nref=[0.,0.,0.]
        for f in old:
            q=faces[f];k=q.index(s)
            a,b=q[(k+1)%3],q[(k+2)%3]
            if a in rim or b in incoming:return False
            rim[a]=b;incoming.add(b)
            for j in range(3):nref[j]+=ms[f][0][j]
        if boundary_vertex:
            start=set(rim)-incoming
            if len(start)!=1 or len(boundary[s])!=2:return False
            a,b=sorted(boundary[s])
            if (not straight(a,s,b) or b in adj[a]
                    or not chord_ok(a,b,(*path.get(key(a,s),()),s,*path.get(key(s,b),())))):return False
            start=start.pop()
        else:
            if set(rim)!=incoming:return False
            start=min(rim)
        ring=[start]
        while ring[-1] in rim:
            nxt=rim[ring[-1]]
            if nxt==start:break
            if nxt in ring:return False
            ring.append(nxt)
        if len(ring)!=len(adj[s]) or len(ring)<3:return False
        # Drop the dominant normal axis for a bijective local planar chart.
        axis=max(range(3),key=lambda j:abs(nref[j]))
        sign=1. if nref[axis]>0 else -1.
        def orient(a,b,c):
            j,k=(axis+1)%3,(axis+2)%3
            x0,y0=xyz[a][j],xyz[a][k];x1,y1=xyz[b][j],xyz[b][k];x2,y2=xyz[c][j],xyz[c][k]
            return sign*((x1-x0)*(y2-y0)-(y1-y0)*(x2-x0))
        if any(sign*ms[f][0][axis]<=0 for f in old):return False
        rim_edges={key(a,b) for a,b in zip(ring,ring[1:]+ring[:1])}
        saved={}
        def ears(poly):
            if poly in saved:return saved[poly]
            opts=[]
            for i,b in enumerate(poly):
                a,c=poly[i-1],poly[(i+1)%len(poly)]
                tri=(a,b,c);m=measure(tri)
                if m[3]>12. or m[4]>max2 or m[2]<.15 or orient(a,b,c)<=0:continue
                if inc[a]&inc[b]&inc[c]:continue
                if key(a,c) not in rim_edges and c in adj[a]:continue
                if any(m[0][0]*ms[f][0][0]+m[0][1]*ms[f][0][1]+m[0][2]*ms[f][0][2]<=.1*m[1]*ms[f][1] for f in old):continue
                if any(min(orient(a,b,v),orient(b,c,v),orient(c,a,v))>=-1.e-19
                       for v in poly if v not in tri):continue
                opts.append((m[3],i,tri,m))
            for _,i,tri,m in sorted(opts,key=lambda z:z[:2]):
                if len(poly)==3:return [(tri,m)]
                rest=ears(poly[:i]+poly[i+1:])
                if rest is not None:return [(tri,m),*rest]
            saved[poly]=None
            return None
        new=ears(tuple(ring))
        if not new or (face_accept is not None and not face_accept([q for q,m in new])):return False
        if boundary_vertex:
            a,b=sorted(boundary[s])
            path[key(a,b)]=(*path.pop(key(a,s),()),s,*path.pop(key(s,b),()))
            boundary[a].remove(s);boundary[b].remove(s);boundary[a].add(b);boundary[b].add(a);boundary[s].clear()
        for f in old:
            for v in faces[f]:inc[v].remove(f)
            faces[f]=None;ms[f]=None
            alive_faces-=1
        for f,(q,m) in zip(old,new):
            faces[f]=q;ms[f]=m
            for v in q:inc[v].add(f)
            alive_faces+=1
        for v in [s,*ring]:adj[v]={j for f in inc[v] for j in faces[f] if j!=v}
        return True
    while alive_faces>target:
        before=alive_faces
        for s in sorted(range(n_verts),key=lambda i:(len(inc[i]),i)):
            if alive_faces<=target:break
            retriangulate_star(s)
        if alive_faces==before:break
    if alive_faces!=target and n_tris>target:
        raise ValueError(f'Budget {target} unreachable without sacrificing protected geometry or triangle quality; {alive_faces} faces remain.')
    fids=np.asarray([f for f,q in enumerate(faces) if q is not None],dtype=np.int32)
    tri=np.asarray([faces[k] for k in fids],dtype=np.int32);src=np.unique(tri)
    if not lock.issubset(set(map(int,src))):raise ValueError('A locked source point disappeared.')
    remap=np.full(n_verts,-1,dtype=np.int32);remap[src]=np.arange(len(src),dtype=np.int32)
    return src,remap[tri],fids


def _proxy_quality(x,t,src,tris,fids,pins):
    """Separate exact inherited pin-star defects from newly constructed triangles."""
    source_faces=src[tris];v=x[source_faces]
    lengths=np.linalg.norm(v-np.roll(v,1,axis=1),axis=2)
    a2=np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)
    ar=lengths.max(1)**2/a2
    unchanged=(source_faces==t[fids]).all(1)
    pin_faces=np.any(pins[t]>0,axis=1)
    locked=unchanged & pin_faces[fids]
    if int(locked.sum())!=int(pin_faces.sum()):
        raise ValueError('A source pin one-ring triangle changed.')
    bad=(ar>15)
    def row(mask):
        return dict(faces=int(mask.sum()),max_ar=float(np.max(ar[mask],initial=0)),
                    max_edge_mm=float(np.max(lengths[mask],initial=0)*1000),
                    over_15=int(np.count_nonzero(mask & bad)),over_20=int(np.count_nonzero(mask & (ar>20))),
                    over_15_source_face_ids=fids[mask & bad].tolist(),
                    over_20_source_face_ids=fids[mask & (ar>20)].tolist())
    return dict(passed=bool(not bad.any() and lengths.max()<=.025),max_edge_mm=float(1000*lengths.max()),
                max_ar=float(ar.max()),inherited_locked=row(locked),new=row(~unchanged),
                inherited_other=row(unchanged & ~locked))


def check_pin_identity(x, pins, src, y, weights, *, mm_per_unit=1000.0):
    """Check every nonzero original pin by its injective source ID, not by proximity."""
    x,y = np.asarray(x),np.asarray(y)
    p,w = np.asarray(pins),np.asarray(weights)
    ids = np.asarray(src)
    if (ids.ndim!=1 or ids.dtype.kind not in 'iu' or len(ids)!=len(y) or len(w)!=len(ids)
            or x.ndim!=2 or x.shape[1]!=3 or y.ndim!=2 or y.shape[1]!=3
            or p.shape!=(len(x),) or w.shape!=(len(y),) or not np.isfinite(x).all()
            or not np.isfinite(y).all() or not np.isfinite(w).all() or not np.isfinite(p).all()
            or (p<0).any() or (w<0).any() or (ids<0).any() or (ids>=len(x)).any()
            or len(np.unique(ids))!=len(ids) or not np.isfinite(mm_per_unit) or mm_per_unit<=0):
        raise ValueError('Invalid, non-injective source ID map.')
    selected = np.flatnonzero(w>0)
    if (set(ids[selected].tolist())!=set(np.flatnonzero(p>0).tolist())
            or not np.array_equal(w,p[ids]) or not np.array_equal(y[selected],x[ids[selected]])):
        raise ValueError('Pin ID, position or weight changed.')
    return {'source_pin_count':int(np.count_nonzero(p)), 'proxy_pin_count':int(len(selected)),
            'max_pin_rest_error_mm':0.0, 'max_pin_weight_error':0.0, 'pin_identity_verified':True}


_OWNER='nedo_cloth_proxy_owner'
_META='nedo_cloth_proxy_v1'
_SRC='nedo_cloth_proxy_source_ref'
_HISTORY='nedo_cloth_follow_history'
_SPEC='nedo_cloth_follow_spec'
_RECEIPT_PREFIX='nedo_cloth_proxy_ref_'
_RECEIPTS={}  # A path stored by an untrusted .blend never authorizes file deletion.
RECOVERY_OP_RESTORE_CLOTH_SOURCES='nedo.restore_cloth_sources'


def is_owned_cloth_proxy(obj) -> bool:
    """Whether ``obj`` carries active tool-owned cloth simulation proxy ownership."""
    getter = getattr(obj, 'get', None)
    return bool(getter(_OWNER)) if callable(getter) else False


def owned_proxy_state(scene):
    """Whether this scene has live proxy ownership or a receipt awaiting recovery."""
    keys = getattr(scene, 'keys', lambda: ())()
    if any(str(k).startswith(_RECEIPT_PREFIX) for k in keys):
        return True
    return any(is_owned_cloth_proxy(ob) for ob in getattr(scene, 'objects', ()))


def _tr_guard(context, key: str, fallback: str) -> str:
    try:
        from .i18n import tr as _tr  # noqa: PLC0415
        text = _tr(context, key)
        if text and text != key:
            return text
    except Exception:
        pass
    return fallback


def guard_owned_cloth_mutation(
    context,
    settings,
    *,
    targets=None,
    require_clean_scene: bool = False,
    check_running: bool = True,
    block_on_orphan_receipt: bool = True,
):
    """Unified read-only guard for cloth mutations while an owned simulation proxy is active.

    Returns ``None`` when mutation is allowed, or a structured refusal dict containing
    ``blocked``, ``reason``, ``error``, ``recovery_op``, and ``affected_targets``.
    """
    if check_running and getattr(settings, 'is_running', False):
        msg = _tr_guard(
            context,
            'err_solver_running_cloth_edit',
            'Finish or cancel the active solver before modifying cloth.',
        )
        return {
            'blocked': True,
            'reason': 'solver_running',
            'error': msg,
            'recovery_op': '',
            'affected_targets': [],
        }

    scene = getattr(context, 'scene', None)
    if scene is None or not owned_proxy_state(scene):
        return None

    owned_objs = []
    owned_sources = []
    scene_objects = list(getattr(scene, 'objects', ()))
    for ob in scene_objects:
        if is_owned_cloth_proxy(ob):
            owned_objs.append(ob)
            try:
                src = ob.get(_SRC)
            except ReferenceError:
                src = None
            if src is not None and src not in owned_sources:
                owned_sources.append(src)

    has_orphan_receipt = False
    for key in getattr(scene, 'keys', lambda: ())():
        if not str(key).startswith(_RECEIPT_PREFIX):
            continue
        try:
            ref = scene.get(key)
        except Exception:
            ref = None
        if ref is not None and is_owned_cloth_proxy(ref) and ref in scene_objects:
            if ref not in owned_objs:
                owned_objs.append(ref)
        else:
            has_orphan_receipt = True

    affected_objs = []
    if targets is not None:
        target_list = [ob for ob in targets if ob is not None]
        for ob in target_list:
            if (is_owned_cloth_proxy(ob) or ob in owned_objs or ob in owned_sources) and ob not in affected_objs:
                affected_objs.append(ob)
        if not affected_objs and not require_clean_scene and not (block_on_orphan_receipt and has_orphan_receipt):
            return None
    else:
        affected_objs = list(owned_objs)

    affected_names = [str(getattr(ob, 'name', '') or '') for ob in affected_objs if getattr(ob, 'name', '')]
    if affected_names:
        tpl = _tr_guard(
            context,
            'err_cloth_proxy_readonly_targets',
            'Owned cloth simulation proxy ({targets}) is active (read-only). '
            'Run Restore Cloth Sources (nedo.restore_cloth_sources) before modifying.',
        )
        msg = tpl.format(targets=', '.join(affected_names))
    else:
        msg = _tr_guard(
            context,
            'err_cloth_proxy_readonly',
            'Cloth simulation proxy is active (read-only). '
            'Run Restore Cloth Sources (nedo.restore_cloth_sources) before modifying cloth.',
        )

    return {
        'blocked': True,
        'reason': 'owned_proxy_receipt_orphan' if (has_orphan_receipt and not affected_objs) else 'owned_proxy_active',
        'error': msg,
        'recovery_op': RECOVERY_OP_RESTORE_CLOTH_SOURCES,
        'affected_targets': affected_names,
    }


def _meta_slot(proxy):
    if _META not in proxy:
        return None
    try:
        slot = json.loads(proxy[_META])['slot']
    except (KeyError, TypeError, ValueError):
        return None
    return slot if type(slot) is int else None


def _is_invalid_proxy_slot(scene, proxy):
    if proxy is None or not getattr(proxy, 'get', lambda *_: None)(_OWNER):
        return False
    if _meta_slot(proxy) is None:
        return True
    try:
        high = proxy.get(_SRC)
        return not high or getattr(high, 'name', '') not in scene.objects
    except ReferenceError:
        return True


def allow_broken_proxy_slot_removal(scene, settings, idx):
    """Return (allowed, refusal_override) so invalid/duplicate owned slots never deadlock UI."""
    slots = list(settings.cloth_items)
    if idx is None or not 0 <= idx < len(slots):
        return False, ""
    target = slots[idx].obj
    if _is_invalid_proxy_slot(scene, target):
        return True, ""
    if target is None or not getattr(target, 'get', lambda *_: None)(_OWNER):
        return False, ""
    matches = [i for i, slot in enumerate(slots) if slot.obj == target]
    if len(matches) <= 1:
        return False, ""
    recorded = _meta_slot(target)
    if idx != recorded:
        return True, ""
    remaining = [i for i, slot in enumerate(slots) if i != idx and slot.obj == target]
    target_after = [i - (1 if i > idx else 0) for i in remaining]
    other_preserved = all(
        i != _meta_slot(slot.obj)
        for i, slot in enumerate(slots)
        if i > idx and slot.obj is not None and slot.obj != target
        and getattr(slot.obj, 'get', lambda *_: None)(_OWNER)
        and not _is_invalid_proxy_slot(scene, slot.obj)
    )
    if recorded in target_after and other_preserved:
        return True, ""
    other_dups = [i for i in matches if i != idx]
    return False, (
        f"Remove duplicate cloth slot #{other_dups[-1] + 1} ({target.name}) first, "
        "then Restore garment sources."
    )


def assert_owned_solver_receipts(context, settings):
    """Check eligibility without changing the scene, files or locked runtime proof."""
    scene = context.scene
    if not owned_proxy_state(scene):
        return
    slots = list(settings.cloth_items)
    targets = [s.obj for s in slots if s.obj is not None]
    try:
        # All receipt slot identities are verified even for a soft-only submission.
        validate_owned_solver_target(context, settings, None)
        for ob in scene.objects:
            if not getattr(ob, 'get', lambda *_: None)(_OWNER):
                continue
            if ob not in targets:
                raise ValueError(f"{ob.name}: owned proxy is not in a cloth slot.")
            validate_owned_solver_target(context, settings, ob)
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, ReferenceError) as exc:
        raise ValueError(f"Simulation proxy receipt mismatch: {exc} Use Restore Cloth Sources "
                         "(api.restore_cloth_sources) before submitting.") from exc


def resolve_visual_cache_root(settings):
    """Match the ordinary importer: saved // is blend-relative; unsaved // uses temp."""
    import bpy
    from pathlib import PureWindowsPath
    from .importer import _resolve_local_cache_root
    raw = str(getattr(settings, 'cache_dir', '') or '//nedo_cache').strip()
    if not bpy.data.filepath:
        if raw.startswith('//'):
            suffix = PureWindowsPath(raw[2:] or 'nedo_cache')
            if suffix.drive or suffix.root or '..' in suffix.parts:
                raise ValueError('Unsaved .blend: choose a safe //cache name or an absolute cache directory.')
        elif not Path(raw).is_absolute():
            raise ValueError('Unsaved .blend: cache directory must be absolute or start with //.')
    return _resolve_local_cache_root(settings, Path())


def _recover_orphan_receipts(scene):
    """Remove dangling *metadata only*. A stale ID never authorizes file/object deletion."""
    out = []
    keys = [k for k in scene.keys() if k.startswith(_RECEIPT_PREFIX)]
    for key in keys:
        ob = scene.get(key)
        owner = getattr(ob, 'get', lambda *_: None)(_OWNER)
        in_scene = ob is not None and getattr(ob, 'name', '') in scene.objects
        if not in_scene or not owner or key != _RECEIPT_PREFIX + str(owner):
            del scene[key]
            out.append('Cleared a stale cloth-proxy receipt; no referenced mesh or file was deleted.')
    return out


def _arrays(mesh):
    mesh.calc_loop_triangles()
    x=np.empty(3*len(mesh.vertices),dtype=np.float32)
    mesh.vertices.foreach_get('co',x)
    t=np.empty(3*len(mesh.loop_triangles),dtype=np.int32)
    mesh.loop_triangles.foreach_get('vertices',t)
    return x.reshape(-1,3),t.reshape(-1,3)


def _weights(ob,name):
    group=ob.vertex_groups.get(name)
    if group is None:
        raise ValueError(f'{ob.name}: missing vertex group {name!r}.')
    return np.array([next((e.weight for e in v.groups if e.group==group.index),0.)
                     for v in ob.data.vertices],dtype=np.float32)


def _local_obj(context,name):
    ob=context.scene.objects.get(name)
    if ob is None or ob.type!='MESH' or ob.library or ob.override_library or ob.data.library:
        raise ValueError(f'Expected an editable local mesh in this scene: {name!r}.')
    if ob.name not in context.view_layer.objects:
        context.view_layer.update()
    if ob.mode!='OBJECT' or ob.name not in context.view_layer.objects:
        raise ValueError(f'{name}: switch to Object mode and enable its collection in the view layer.')
    return ob


def _check_source(ob, omit=()):
    if ob.animation_data or ob.constraints or ob.data.shape_keys or ob.parent_type!='OBJECT':
        raise ValueError(f'{ob.name}: animated object transform, constraints, shape keys or special parenting not supported.')
    if ob.matrix_world.to_3x3().determinant()<=1e-12:
        raise ValueError(f'{ob.name}: singular or reflected object transform.')
    unsupported=[m.name for m in ob.modifiers if m.name not in omit and m.type not in {'ARMATURE','SOLIDIFY','WEIGHTED_NORMAL'}]
    if unsupported:
        raise ValueError(f'{ob.name}: unsupported or cached modifiers: {unsupported}.')
    pos=[m.type for m in ob.modifiers if m.name not in omit]
    if any(m.type=='ARMATURE' and not m.object for m in ob.modifiers):
        raise ValueError(f'{ob.name}: unassigned armature modifier.')
    if 'ARMATURE' in pos and any(t!='ARMATURE' for t in pos[:len(pos)-pos[::-1].index('ARMATURE')]):
        raise ValueError('Topology modifier precedes armature; cannot reconstruct rest geometry.')


def _f0_contacts(context,settings,source,*,strict_clearance=False):
    """Read the same frame and modifier convention as the exported garment, not the displayed shell."""
    from mathutils.bvhtree import BVHTree
    from .proxy_collider import disable_export_modifiers,restore_modifiers
    targets=[]
    for key in ('body_object','proxy_collider'):
        obj=getattr(settings,key,None)
        if obj is None or obj in targets:
            continue
        if obj==source or obj.type!='MESH':
            raise ValueError('Expected separate body/collider mesh targets.')
        targets.append(obj)
    cage_names=[]
    if strict_clearance:
        if getattr(settings,'body_object',None) is None:
            raise ValueError("Strict physical clearance requires the actual registered body mesh.")
        for item in getattr(settings,'soft_items',()):
            cage=getattr(item,'cage_obj',None)
            if cage is None or cage==source or cage.type!='MESH' or cage.name in cage_names:
                raise ValueError("Strict clearance requires each registered soft cage to be a distinct actual mesh.")
            cage_names.append(cage.name)
            if cage not in targets:targets.append(cage)
    report={'frame':int(getattr(settings,'frame_start',context.scene.frame_start)),
            'targets':[obj.name for obj in targets],'candidate_batches':0,'rejected_batches':0,
            'scope':'assigned F0 geometry only','exact_final_pairs':{},'soft_cage_targets':cage_names}
    scene=context.scene
    frame,sub=scene.frame_current,scene.frame_subframe
    flags=disable_export_modifiers([source,*targets])
    try:
        scene.frame_set(report['frame'])
        context.view_layer.update()
        dg=context.evaluated_depsgraph_get()
        def evaluated(obj):
            ev=obj.evaluated_get(dg)
            x,t=_arrays(ev.data)
            w=np.asarray(ev.matrix_world,dtype=np.float64)
            return x@w[:3,:3].T+w[:3,3],t
        h,source_triangles=evaluated(source)
        if strict_clearance and not np.array_equal(source_triangles,_arrays(source.data)[1]):
            raise ValueError("Strict F0 source triangulation differs from the base simulation layer.")
        if len(h)!=len(source.data.vertices) or not np.isfinite(h).all():
            raise ValueError('F0 source topology/coordinates differ from the base simulation layer.')
        obstacles=[(o.name,*evaluated(o)) for o in targets]
    finally:
        restore_modifiers(flags)
        scene.frame_set(frame,subframe=sub)
        context.view_layer.update()
    if not obstacles:
        return None,h,[],report
    xyz=[];polys=[];offset=0
    obs_tri_chunks=[]
    for name,v,t in obstacles:
        if not len(t) or not np.isfinite(v).all():
            raise ValueError(f'Invalid F0 collision surface: {name}.')
        xyz.extend(v.tolist());polys.extend((t+offset).tolist());offset+=len(v)
        obs_tri_chunks.append(np.asarray(v,dtype=np.float64)[t])
    bvh=BVHTree.FromPolygons(xyz,polys,all_triangles=True)
    obs_tris=np.concatenate(obs_tri_chunks,axis=0)
    accept=_make_static_bvh_face_accept(bvh,h,obs_tris,report)
    return accept,h,obstacles,report


def _make_static_bvh_face_accept(bvh,h,obs_tris,report,*,triangle_intersect=None):
    """Build a zero-rebuild F0 candidate-batch filter against a static obstacle BVH."""
    from math import sqrt
    if triangle_intersect is None:
        if __package__:
            from .deep_preflight import triangle_pairs_intersect as triangle_intersect
        else:
            import importlib.util
            dp_spec=importlib.util.spec_from_file_location(
                '_nedo_deep_preflight_pure',
                Path(__file__).with_name('deep_preflight.py'),
            )
            dp_mod=importlib.util.module_from_spec(dp_spec)
            dp_spec.loader.exec_module(dp_mod)
            triangle_intersect=dp_mod.triangle_pairs_intersect
    obs_tris=np.asarray(obs_tris,dtype=np.float64)
    points=[tuple(row) for row in np.asarray(h,dtype=np.float64).tolist()]
    find_nearest_range=bvh.find_nearest_range
    inv3=1.0/3.0
    def accept(faces):
        if not faces:
            return True
        report['candidate_batches']+=1
        for f in faces:
            i0,i1,i2=f
            p0=points[i0];p1=points[i1];p2=points[i2]
            cx=(p0[0]+p1[0]+p2[0])*inv3
            cy=(p0[1]+p1[1]+p2[1])*inv3
            cz=(p0[2]+p1[2]+p2[2])*inv3
            dx=p0[0]-cx;dy=p0[1]-cy;dz=p0[2]-cz
            r2=dx*dx+dy*dy+dz*dz
            dx=p1[0]-cx;dy=p1[1]-cy;dz=p1[2]-cz
            d1=dx*dx+dy*dy+dz*dz
            if d1>r2:r2=d1
            dx=p2[0]-cx;dy=p2[1]-cy;dz=p2[2]-cz
            d2=dx*dx+dy*dy+dz*dz
            if d2>r2:r2=d2
            radius=sqrt(r2)
            scale=radius
            acx=cx if cx>=0. else -cx
            acy=cy if cy>=0. else -cy
            acz=cz if cz>=0. else -cz
            if acx>scale:scale=acx
            if acy>scale:scale=acy
            if acz>scale:scale=acz
            eps=1.0e-5+1.0e-5*scale
            hits=find_nearest_range((cx,cy,cz),radius+eps)
            if not hits:
                continue
            hit_ids=[hit[2] for hit in hits]
            origin=np.array((cx,cy,cz),dtype=np.float64)
            cand_tri=np.broadcast_to(
                np.array((p0,p1,p2),dtype=np.float64)-origin,
                (len(hit_ids),3,3),
            )
            obs_sub=obs_tris[hit_ids]-origin
            if triangle_intersect(cand_tri,obs_sub).any():
                report['rejected_batches']+=1
                return False
        return True
    return accept


def _actual_proxy_f0(context,settings,proxy):
    from .proxy_collider import disable_export_modifiers,restore_modifiers
    scene=context.scene
    frame,sub=scene.frame_current,scene.frame_subframe
    saved=disable_export_modifiers([proxy])
    try:
        scene.frame_set(int(getattr(settings,'frame_start',scene.frame_start)))
        context.view_layer.update()
        ev=proxy.evaluated_get(context.evaluated_depsgraph_get())
        x,t=_arrays(ev.data)
        w=np.asarray(ev.matrix_world,dtype=np.float64)
        if len(x)!=len(proxy.data.vertices):raise ValueError("Actual solver proxy F0 topology changed.")
        return x@w[:3,:3].T+w[:3,3],t
    finally:
        restore_modifiers(saved)
        scene.frame_set(frame,subframe=sub)
        context.view_layer.update()


def _strict_rest_clearance(h,t,low,lt,obstacles,contacts,unit,minimum_mm):
    from .deep_preflight import exact_mesh_clearance_gate
    reports={}
    for name,v,f in obstacles:
        target={"vertices":len(v),"triangles":len(f),"geometry_sha256":_digest(v),"topology_sha256":_digest(f)}
        for label,points,faces in (("source_base",h,t),("sim_proxy",low,lt)):
            rec=exact_mesh_clearance_gate(points*unit,faces,v*unit,f,minimum_m=minimum_mm*.001,
                                          require_closed=name in contacts["soft_cage_targets"])
            target[label]=rec
            if not rec["passed"]:
                raise ValueError(f"Actual {label} F0 clearance to {name!r} failed (>={minimum_mm:g} mm required): {rec}. No proxy installed.")
        reports[name]=target
    if not reports:raise ValueError("No actual strict-clearance targets.")
    return {"minimum_mm":minimum_mm,"scope":"actual evaluated F0 source base and SIM proxy vs registered body/rigid/all soft cages; no motion or visual-shell release",
            "soft_cage_count":len(contacts["soft_cage_targets"]),"targets":reports}


def _proof(meta):
    return {k:meta[k] for k in ('source','proxy','source_vertices','source_tris','vertices','tris','target_tris',
                                'source_pin_count','proxy_pin_count','max_pin_rest_error_mm',
                                'max_pin_weight_error','pin_identity_verified','armature_weights_verified')}


def _locate(context,settings,name):
    ob=_local_obj(context,name)
    candidates=[it.obj for it in settings.cloth_items if it.obj and it.obj.get(_OWNER) and
                (it.obj==ob or it.obj.get(_SRC)==ob)]
    if len(candidates)!=1:
        raise ValueError(f'No unique registered simulation proxy for {name!r}.')
    proxy=candidates[0]
    high=proxy.get(_SRC)
    if not high or high.name not in context.scene.objects:
        raise ValueError('Proxy source is no longer in this scene.')
    return high,proxy


def _validate(high,proxy):
    m=json.loads(proxy[_META])
    for ob,prefix in ((high,'source'),(proxy,'proxy')):
        x,t=_arrays(ob.data)
        if _digest(x)!=m[prefix+'_x'] or _digest(t)!=m[prefix+'_t']:
            raise ValueError(f'{ob.name}: geometry changed; clear and rebuild the proxy.')
    # ID/weight proofs must remain true after edits, including edits that keep topology unchanged.
    attr=proxy.data.attributes.get('nedo_source_vid')
    if attr is None or attr.domain!='POINT' or attr.data_type!='INT':
        raise ValueError('Proxy source-index attribute removed or changed.')
    ids=np.empty(len(proxy.data.vertices),dtype=np.int32)
    attr.data.foreach_get('value',ids)
    x,_=_arrays(high.data)
    y,_=_arrays(proxy.data)
    name=m['pin_group']
    pins=_weights(high,name) if name else np.zeros(len(x),dtype=np.float32)
    pnow=_weights(proxy,name) if name else np.zeros(len(y),dtype=np.float32)
    check_pin_identity(x,pins,ids,y,pnow)
    if [g.name for g in high.vertex_groups][:len(proxy.vertex_groups)] != [g.name for g in proxy.vertex_groups]:
        raise ValueError('Original rig group mapping changed after building the proxy.')
    for j,k in enumerate(ids):
        a={e.group:e.weight for e in high.data.vertices[int(k)].groups if e.weight and e.group<len(proxy.vertex_groups)}
        b={e.group:e.weight for e in proxy.data.vertices[j].groups if e.weight}
        if a!=b or not np.array_equal(y[j],x[int(k)]):
            raise ValueError('Rest points or rig weights changed after building the proxy.')
    if m['proxy']!=proxy.name:
        raise ValueError('Simulation target name changed. Restore it before binding any result.')
    return m


def build_cloth_sim_proxy(context,settings,cloth_name,*,target_tris=4500,minimum_rest_clearance_mm=None):
    """Prepare a proxy in an existing slot before submission; never edit the source mesh."""
    import bpy
    ob=_local_obj(context,cloth_name)
    strict_mm=None
    if minimum_rest_clearance_mm is not None:
        if isinstance(minimum_rest_clearance_mm,bool):
            raise ValueError("minimum_rest_clearance_mm must be a finite number >=2.5.")
        strict_mm=float(minimum_rest_clearance_mm)
        if not np.isfinite(strict_mm) or strict_mm<2.5:
            raise ValueError("minimum_rest_clearance_mm must be >=2.5.")
    if context.mode!='OBJECT':
        raise ValueError('Object mode required.')
    if getattr(settings,'is_running',False):
        raise ValueError('Stop the active job before preparing a simulation proxy.')
    from .live_preview import ensure_live_preview_stopped
    lp_guard = ensure_live_preview_stopped(context, reason='build_cloth_sim_proxy')
    if not lp_guard.get('ok', False):
        err_detail = lp_guard.get('cleanup_errors') or lp_guard.get('error') or 'unknown error'
        raise RuntimeError(f'Simulation proxy build blocked: failed to clean up Live Preview cleanly ({err_detail}).')
    if any(it.obj and it.obj.get(_OWNER) and (it.obj==ob or it.obj.get(_SRC)==ob) for it in settings.cloth_items):
        high,proxy=_locate(context,settings,cloth_name)
        meta=_validate(high,proxy)
        if 'mesh_quality' not in meta:
            raise ValueError('Existing proxy predates physical mesh-quality checks. Restore the original source explicitly before rebuilding.')
        if meta['target_tris']!=target_tris:
            raise ValueError('Existing proxy has another budget. Clear it before rebuilding.')
        quality=meta['mesh_quality']
        checked=meta.get('f0_collision_check')
        if strict_mm is not None:
            if _HISTORY in proxy:
                raise ValueError("Restore original visual sources before requalifying physical F0 clearance; cached high visual geometry is not the solver rest.")
            _,h,obs,checked=_f0_contacts(context,settings,high,strict_clearance=True)
            ids=np.empty(len(proxy.data.vertices),dtype=np.int32)
            proxy.data.attributes['nedo_source_vid'].data.foreach_get('value',ids)
            _,t=_arrays(high.data);_,lt=_arrays(proxy.data)
            unit=float(context.scene.unit_settings.scale_length)
            if not np.isfinite(unit) or unit<=0:raise ValueError("Invalid scene scale.")
            actual,actual_t=_actual_proxy_f0(context,settings,proxy)
            if not np.array_equal(actual_t,lt) or np.max(np.linalg.norm(actual-h[ids],axis=1))*unit>1.e-6:
                raise ValueError("Actual solver proxy F0 geometry no longer matches its retained source identities.")
            checked['strict_rest_clearance']=_strict_rest_clearance(h,t,actual,actual_t,obs,checked,unit,strict_mm)
        return dict(_proof(meta),already_built=True,f0_collision_check=checked,
                    mesh_quality=quality,warnings=[quality['warning']] if not quality['passed'] else [])
    job_id=str(getattr(settings,'active_job_id','') or '')
    if job_id:
        from .amd_rebind import scene_claim
        if scene_claim(context.scene,job_id) is not None:
            raise ValueError('A verified AMD job already owns these inputs; prepare proxies before submission.')
    slots=[(k,s) for k,s in enumerate(settings.cloth_items) if s.obj==ob]
    if len(slots)!=1:
        raise ValueError('Register the cloth in exactly one cloth_items slot first.')
    i,slot=slots[0]
    _check_source(ob)
    x,t=_arrays(ob.data)
    pname=str(slot.pin_vgroup or ('Pin' if ob.vertex_groups.get('Pin') is not None else ''))
    w=_weights(ob,pname) if pname else np.zeros(len(x),dtype=np.float32)
    if slot.pin_vgroup and not np.count_nonzero(w):
        raise ValueError(f'Configured pin group {pname!r} is empty.')
    locks={int(j) for e in ob.data.edges if e.use_seam for j in e.vertices}
    protected={getattr(slot,k,'') for k in ('seam_group_a','seam_group_b')}
    if pname!='Pin' and ob.vertex_groups.get('Pin') is not None:
        raw=np.flatnonzero(_weights(ob,'Pin')>0)
        locks.update(np.unique(t[np.isin(t,raw).any(axis=1)]).tolist())
    for st in getattr(settings,'cross_stitch_items',()):
        for side in ('a','b'):
            if getattr(st,'cloth_'+side+'_index')==i:
                protected.add(getattr(st,'vgroup_'+side))
    for g in protected-{''}:
        locks.update(np.flatnonzero(_weights(ob,g)).tolist())
    # Without an exterior boundary we cannot distinguish a tubular thin sheet from baked thickness.
    edge_rows=np.sort(np.concatenate((t[:,[0,1]],t[:,[1,2]],t[:,[2,0]])),axis=1)
    if not np.any(np.unique(edge_rows,axis=0,return_counts=True)[1]==1):
        raise ValueError('No open cloth boundary: supply an unthickened open base layer, not a solid shell.')
    accept,h,obstacles,contacts=_f0_contacts(context,settings,ob,**({"strict_clearance":True} if strict_mm is not None else {}))
    # All tolerances and area-derived target lengths use meters, including
    # non-uniform object transforms. Keep / write the original local endpoints.
    unit=float(context.scene.unit_settings.scale_length)
    if not np.isfinite(unit) or unit<=0:raise ValueError('Invalid scene length scale.')
    metric=x.astype(np.float64)@np.asarray(ob.matrix_world,dtype=np.float64)[:3,:3].T*unit
    materials=np.asarray([tr.material_index for tr in ob.data.loop_triangles],dtype=np.int32)
    if len(np.unique(materials))>1:
        side={}
        for q,mat in zip(t,materials):
            for a,b in zip(q,np.roll(q,1)):
                k=(min(a,b),max(a,b))
                if side.setdefault(k,mat)!=mat:locks.update(k)
    src,tris,fids=proxy_subset(metric,t,w,target_tris,locks,face_accept=accept)
    quality=_proxy_quality(metric,t,src,tris,fids,w)
    if quality['new']['max_ar']>12.+1.e-7 or quality['new']['max_edge_mm']>25.+1.e-7:
        raise ValueError('Internal remeshing invariant: a new triangle exceeded the physical quality limits.')
    if not quality['passed']:
        locked,other=quality['inherited_locked'],quality['inherited_other']
        quality['warning']=(
            f"Proxy created, but absolute mesh quality did NOT pass: max AR {quality['max_ar']:.3f} "
            f"(limit 15), max edge {quality['max_edge_mm']:.3f} mm (limit 25 mm). "
            f"Original pin-star faces: {locked['over_15']} AR>15, {locked['over_20']} AR>20; "
            f"other inherited faces: {other['over_15']} AR>15. See mesh_quality for source face IDs."
        )
    from .deep_preflight import find_triangle_intersections
    # Independently check the full output, including unchanged and coplanar faces;
    # never promote a broad-phase BVH test alone to a proof of collision clearance.
    for name,verts,faces in obstacles:
        world=h[src]
        pairs=find_triangle_intersections(np.concatenate((world,verts)),tris,faces+len(world),max_pairs=1)
        if len(pairs):
            raise ValueError(f'Proposed proxy still intersects {name!r} at F0 (cloth face {int(pairs[0,0])}); '
                             'no mesh or slot was changed. Check the original fit or choose a different budget.')
        contacts['exact_final_pairs'][name]=0
    if len(find_triangle_intersections(x[src],tris,max_pairs=1)):
        raise ValueError('Proxy would self-intersect at rest; try a higher triangle budget.')
    contacts['exact_base_self_pairs']=0
    if len(find_triangle_intersections(h[src],tris,max_pairs=1)):
        raise ValueError('Proxy would self-intersect in the evaluated F0 pose; no mesh was installed.')
    contacts['exact_f0_self_pairs']=0
    if strict_mm is not None:
        contacts['strict_rest_clearance']=_strict_rest_clearance(h,t,h[src],tris,obstacles,contacts,unit,strict_mm)
    owner=uuid4().hex
    mesh=bpy.data.meshes.new('NeDO_Proxy_'+owner[:12])
    proxy=None
    try:
        mesh.from_pydata(x[src].tolist(),[],tris.tolist())
        if mesh.validate(verbose=False):
            raise ValueError('Blender had to repair the proposed proxy; not committing.')
        mesh.update()
        for mat in ob.data.materials:mesh.materials.append(mat)
        if ob.data.materials:mesh.polygons.foreach_set('material_index',materials[fids])
        proxy=bpy.data.objects.new(ob.name[:42]+'_Sim_'+owner[:8],mesh)
        # Carry object-linked material overrides, not just mesh-linked materials.
        for old,new in zip(ob.material_slots,proxy.material_slots):
            if old.link=='OBJECT':
                new.link='OBJECT';new.material=old.material
        context.scene.collection.objects.link(proxy)
        proxy.parent=ob.parent
        proxy.matrix_parent_inverse=ob.matrix_parent_inverse.copy()
        proxy.matrix_basis=ob.matrix_basis.copy()
        proxy.hide_render=True
        proxy.hide_viewport=False
        proxy.display_type='WIRE'
        proxy[_OWNER]=owner
        proxy[_SRC]=ob
        proxy['nedo_proxy_source_obj']=ob.name
        for m in ob.modifiers:
            if m.type=='ARMATURE':
                d=proxy.modifiers.new(m.name,'ARMATURE')
                for attr in ('object','use_vertex_groups','use_bone_envelopes','use_deform_preserve_volume',
                             'vertex_group','invert_vertex_group','use_multi_modifier','show_viewport','show_render'):
                    setattr(d,attr,getattr(m,attr))
        groups=[proxy.vertex_groups.new(name=g.name) for g in ob.vertex_groups]
        for j,k in enumerate(src):
            for e in ob.data.vertices[int(k)].groups:
                if e.weight:
                    groups[e.group].add([j],e.weight,'REPLACE')
        attr=mesh.attributes.new('nedo_source_vid','INT','POINT')
        attr.data.foreach_set('value',np.asarray(src,dtype=np.int32))
        for j,k in enumerate(src):
            original={e.group:e.weight for e in ob.data.vertices[int(k)].groups if e.weight}
            copied={e.group:e.weight for e in mesh.vertices[j].groups if e.weight}
            if original!=copied:
                raise ValueError(f'Original weights changed at source vertex {k}.')
        y,pt=_arrays(mesh)
        read_src=np.empty(len(src),dtype=np.int32)
        attr.data.foreach_get('value',read_src)
        if not np.array_equal(src,read_src) or not np.array_equal(y,x[src]):
            raise ValueError('Proxy data readback mismatch.')
        pw=_weights(proxy,pname) if pname else np.zeros(len(src),dtype=np.float32)
        proof=check_pin_identity(x,w,read_src,y,pw)
        context.view_layer.update()
        if not np.allclose(np.asarray(proxy.matrix_world),np.asarray(ob.matrix_world),rtol=0,atol=1.e-7):
            raise ValueError('Rest transforms do not agree.')
        if strict_mm is not None:
            actual,actual_t=_actual_proxy_f0(context,settings,proxy)
            err=float(np.linalg.norm(actual-h[src],axis=1).max()*unit)
            if not np.array_equal(actual_t,tris) or err>1.e-6:
                raise ValueError("Actual constructed proxy F0 differs from its retained source IDs.")
            if err>0:
                contacts['strict_rest_clearance']=_strict_rest_clearance(h,t,actual,actual_t,obstacles,contacts,unit,strict_mm)
            contacts['strict_rest_clearance']['actual_proxy_f0_readback_max_error_m']=err
        meta=dict(source=ob.name,proxy=proxy.name,source_vertices=len(x),source_tris=len(t),vertices=len(src),
                  tris=len(pt),target_tris=int(target_tris),slot=i,source_x=_digest(x),source_t=_digest(t),
                  proxy_x=_digest(y),proxy_t=_digest(pt),pin_group=pname,slot_pin_group_at_build=str(slot.pin_vgroup or ""),armature_weights_verified=True,f0_collision_check=contacts,
                  mesh_quality=quality,**proof)
        proxy[_META]=json.dumps(meta)
        if slot.obj!=ob:
            raise ValueError('Cloth slot changed before commit.')
        slot.obj=proxy
        context.scene[_RECEIPT_PREFIX+owner]=proxy
        return dict(_proof(meta),already_built=False,f0_collision_check=contacts,mesh_quality=quality,
                    warnings=[quality['warning']] if not quality['passed'] else [])
    except Exception:
        if _RECEIPT_PREFIX+owner in context.scene:
            del context.scene[_RECEIPT_PREFIX+owner]
        if proxy is not None:
            if slot.obj==proxy:
                slot.obj=ob
            bpy.data.objects.remove(proxy,do_unlink=True)
        if mesh.users==0:
            bpy.data.meshes.remove(mesh)
        raise


def _flags(mod):
    return [bool(mod.show_viewport),bool(mod.show_render)]


def _set_flags(mod,flags):
    mod.show_viewport,mod.show_render=flags


def _owned_mod(hist,proxy,ob,modifier,*,file=None):
    owner=proxy[_OWNER]
    if owner[:8] not in modifier.name:
        raise RuntimeError('Generated modifier lacks expected owner tag.')
    key='nedo_follow_ref_'+uuid4().hex[:14]
    proxy[key]=ob
    row={'ref':key,'name':modifier.name,'type':modifier.type,
         'uid':int(getattr(modifier,'persistent_uid',0))}
    if file:
        row['disk_cache']=True
        path=Path(file)
        s=path.stat()
        _RECEIPTS[(owner,modifier.name,ob.as_pointer())]=(path.resolve(),(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns))
    hist['created'].append(row)


def _undo(context,proxy,hist,*,restore_arms=True):
    import bpy
    warnings=[]
    owner=proxy[_OWNER]
    high=proxy.get(_SRC)
    for row in reversed(hist['created']):
        key=row['ref']
        ob=proxy.get(key)
        if ob is not None:
            mod=ob.modifiers.get(row['name'])
            if mod is not None and (mod.type!=row['type'] or owner[:8] not in mod.name or
                    int(getattr(mod,'persistent_uid',0))!=row['uid']):
                warnings.append(f'Conflicting modifier retained: {ob.name}:{row["name"]}.')
                continue
            group=getattr(mod,'node_group',None) if mod else None
            if mod:
                ob.modifiers.remove(mod)
            if group and group.users==0 and group.get('nedo_proxy_owner')==owner:
                bpy.data.node_groups.remove(group)
            receipt=_RECEIPTS.pop((owner,row['name'],ob.as_pointer()),None)
            if row.get('disk_cache') and receipt is None:
                warnings.append(f'{ob.name}: visual layers removed; external cache file from an earlier session retained.')
            if receipt:
                path,sig=receipt
                try:
                    stat=path.stat()
                    in_use=any(m.type=='MESH_CACHE' and Path(bpy.path.abspath(m.filepath)).resolve()==path
                               for obj in bpy.data.objects for m in obj.modifiers)
                    if not in_use and not path.is_symlink() and path.resolve()==path and (
                        stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)==sig:
                        path.unlink()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    warnings.append(str(exc))
        if key in proxy:
            del proxy[key]
    for row in hist['armatures']:
        ref=proxy.get(row['ref']) if 'ref' in row else high
        if ref is not None and restore_arms:
            m=ref.modifiers.get(row['name'])
            if m and m.type=='ARMATURE' and int(getattr(m,'persistent_uid',0))==row['uid']:
                if _flags(m)==[False,False]:
                    _set_flags(m,row['flags'])
                elif _flags(m)!=row['flags']:
                    warnings.append(f'User-modified armature flags retained: {m.name}.')
        if 'ref' in row and row['ref'] in proxy:
            del proxy[row['ref']]
    context.view_layer.update()
    return warnings


def _world_points(obj, dg=None):
    ob=obj if dg is None else obj.evaluated_get(dg)
    x=np.empty(3*len(ob.data.vertices),dtype=np.float32)
    ob.data.vertices.foreach_get('co',x)
    mat=np.asarray(ob.matrix_world,dtype=np.float64)
    return x.reshape(-1,3)@mat[:3,:3].T+mat[:3,3]


def _driver_anchors(context,settings,proxy,high):
    """Numerically check the unthickened driver itself, before legitimate local guard offsets."""
    ids=np.empty(len(proxy.data.vertices),dtype=np.int32)
    proxy.data.attributes['nedo_source_vid'].data.foreach_get('value',ids)
    scene=context.scene
    fr,sf=scene.frame_current,scene.frame_subframe
    if _get_cache(proxy):
        start,end=_frame_range(proxy,settings)
        frames=list(range(start,end+1)) if end-start<32 else sorted({start,(start+end)//2,end})
    else:
        frames=[int(getattr(settings,'frame_start',scene.frame_start))]
    flags=[(m,m.show_viewport) for m in high.modifiers if m.type in {'SOLIDIFY','WEIGHTED_NORMAL'} or
           (m.type=='NODES' and m.name.startswith('NeDO_Local_Poke_'+proxy[_OWNER][:8])) or
           (m.type=='CORRECTIVE_SMOOTH' and m.name.startswith('NeDO_Local_Smooth_'+proxy[_OWNER][:8]))]
    peak=0.;worst=frames[0]
    try:
        for m,_ in flags:
            m.show_viewport=False
        for frame in frames:
            scene.frame_set(frame)
            context.view_layer.update()
            dg=context.evaluated_depsgraph_get()
            h,p=_world_points(high,dg),_world_points(proxy,dg)
            if len(h)!=len(high.data.vertices) or len(p)!=len(ids):
                raise ValueError('Anchor proof: unexpected evaluated mesh topology.')
            err=float(np.linalg.norm(h[ids]-p,axis=1).max())*1000.*float(scene.unit_settings.scale_length)
            if not np.isfinite(err): raise ValueError('Nonfinite visual anchor error.')
            if err>peak: peak,worst=err,frame
    finally:
        for m,flag in flags:
            m.show_viewport=flag
        scene.frame_set(fr,subframe=sf)
        context.view_layer.update()
    return {'ok':peak<=.01,'tolerance_mm':.01,'max_mm':peak,'worst_frame':worst,
            'frames_checked':frames,'anchors':len(ids)}


def _bind_high(context,settings,proxy,high,hist,omit=()):
    import bpy
    from .importer import _move_modifier_to_index
    _check_source(high,omit)
    snapshots=[(m,_flags(m)) for ob in (proxy,high) for m in ob.modifiers
               if m.type in {'ARMATURE','SOLIDIFY','WEIGHTED_NORMAL'} or (ob==proxy and m.name=='NeDO_Cloth_Cache')]
    arm=[m for m in high.modifiers if m.type=='ARMATURE']
    scene=context.scene
    fr,sf=scene.frame_current,scene.frame_subframe
    hist['armatures']=[{'name':m.name,'flags':_flags(m),'uid':int(getattr(m,'persistent_uid',0))} for m in arm]
    try:
        for m,_ in snapshots:
            _set_flags(m,[False,False])
        context.view_layer.update()
        m=high.modifiers.new('NeDO_ClothFollow_'+proxy[_OWNER][:8],'SURFACE_DEFORM')
        _owned_mod(hist,proxy,high,m)
        m.target=proxy
        m.falloff=4.0
        _move_modifier_to_index(context,high,m.name,len(arm))
        # Rest flags alone are not evidence: the live post-import dependency graph
        # can still hold the previous evaluated pose. Re-evaluate at known F0.
        high.update_tag();proxy.update_tag()
        scene.frame_set(int(getattr(settings,'frame_start',scene.frame_start)))
        context.view_layer.update()
        dg=context.evaluated_depsgraph_get()
        for obj in (high,proxy):
            raw,rest=_world_points(obj),_world_points(obj,dg)
            if raw.shape!=rest.shape or not np.isfinite(rest).all() or float(
                    np.linalg.norm(raw-rest,axis=1).max())*scene.unit_settings.scale_length*1000>.01:
                raise ValueError(f'{obj.name}: could not prove a pure rest mesh for Surface Deform binding.')
        with context.temp_override(object=high,active_object=high,selected_objects=[high],selected_editable_objects=[high]):
            res=bpy.ops.object.surfacedeform_bind(modifier=m.name)
        if 'FINISHED' not in res or not m.is_bound:
            raise ValueError('Surface Deform could not bind to proxy in its rest state.')
    finally:
        for mod,flags in snapshots:
            _set_flags(mod,flags)
        scene.frame_set(fr,subframe=sf)
        context.view_layer.update()
    for m in arm:
        _set_flags(m,[False,False])
    context.view_layer.update()


def _list_names(arg):
    if arg is None:
        return []
    if isinstance(arg,str) or not isinstance(arg,(list,tuple)):
        raise ValueError('Use an explicit list of follower object names.')
    if any(not isinstance(name,str) or not name for name in arg) or len(set(arg))!=len(arg):
        raise ValueError('Empty or duplicate follower names.')
    return list(arg)


def _normalize_tie_anchors(mapping, ties, rings):
    """Public serializable object/group references; no guessing from arbitrary scene objects."""
    if mapping is None:
        return {}
    if not isinstance(mapping, dict):
        raise ValueError("soft_tie_anchors must be a mapping keyed by named soft ties.")
    out = {}
    for name, rows in mapping.items():
        if name not in ties or not isinstance(rows, (tuple, list)) or not rows:
            raise ValueError("Each soft_tie_anchors entry must name an explicit soft tie and contain anchor references.")
        seen = set()
        for row in rows:
            if not isinstance(row, dict) or set(row) - {'object', 'vertex_group'}:
                raise ValueError("An anchor reference accepts only object and optional vertex_group.")
            obj = row.get('object'); group = row.get('vertex_group', '')
            if not isinstance(obj, str) or not obj.strip() or not isinstance(group, str):
                raise ValueError("An anchor requires an object name and an optional vertex group name.")
            if obj in ties or obj in rings or (obj, group) in seen:
                raise ValueError("A visual follower cannot depend on another staged follower or a duplicate anchor.")
            seen.add((obj, group))
            out.setdefault(name, []).append({'object': obj, 'vertex_group': group})
    return out


def _tie_reference_signature(context, settings, proxy, refs):
    """Invalidate a visual bake if its explicitly named endpoint target or animation changes."""
    if not refs:
        return None
    scene=context.scene; fr,sf=scene.frame_current,scene.frame_subframe
    first,last = _frame_range(proxy,settings) if _get_cache(proxy) else (fr,fr)
    hh=hashlib.sha256()
    unique={(row['object'].name,row['vertex_group']):row['object']
            for rows in refs.values() for row in rows}
    try:
        for (name,vg),ob in sorted(unique.items()):
            hh.update(json.dumps([name,vg],ensure_ascii=False).encode('utf-8'))
            x,t=_arrays(ob.data); hh.update(x.tobytes()); hh.update(t.tobytes())
            if vg:
                hh.update(_weights(ob,vg).tobytes())
        for frame in range(first,last+1):
            scene.frame_set(frame,subframe=0.);context.view_layer.update();dg=context.evaluated_depsgraph_get()
            for _,ob in sorted(unique.items()):
                hh.update(_world_points(ob,dg).tobytes())
    finally:
        scene.frame_set(fr,subframe=sf);context.view_layer.update()
    return hh.hexdigest()


def _get_cache(proxy):
    cache=proxy.modifiers.get('NeDO_Cloth_Cache')
    return cache if cache and cache.type=='MESH_CACHE' and cache.show_viewport and cache.factor>0 else None


def _frame_range(proxy,settings):
    import bpy
    from .importer import read_pc2_header
    cache=_get_cache(proxy)
    if cache is None:
        raise ValueError('Import an enabled proxy cache first.')
    h=read_pc2_header(bpy.path.abspath(cache.filepath))
    f=cache.frame_start
    if int(f)!=f or h['num_points']!=len(proxy.data.vertices) or h['sample_rate']!=1 or cache.frame_scale!=1:
        raise ValueError('Unexpected proxy cache range, rate or vertex count.')
    return int(f),int(f)+h['num_samples']-1


def _cache_signature(proxy,body):
    import bpy
    def sig(ob):
        if not ob:
            return []
        out=[]
        for m in ob.modifiers:
            if m.type=='MESH_CACHE' and m.show_viewport and m.name.startswith('NeDO_'):
                path=Path(bpy.path.abspath(m.filepath))
                stat=path.stat()
                with path.open('rb') as stream:
                    content=hashlib.file_digest(stream,'sha256').hexdigest()
                out.append([m.name,str(path),stat.st_size,stat.st_mtime_ns,content,m.factor,m.frame_start,
                            m.frame_scale,m.deform_mode,m.play_mode,m.time_mode,m.interpolation,m.vertex_group])
        return out
    return [sig(proxy),sig(body)]


def _record_arms(proxy,hist,ob):
    for m in ob.modifiers:
        if m.type=='ARMATURE':
            key='nedo_arm_ref_'+uuid4().hex[:14]
            proxy[key]=ob
            hist['armatures'].append({'ref':key,'name':m.name,'flags':_flags(m),
                                      'uid':int(getattr(m,'persistent_uid',0))})


# Stored on visual transactions only; the solver cache receipt never depends on it.
_RING_TRANSPORT_VERSION = "centerline_parallel_v1"


def _same_visual_recipe(old, opts, signature):
    if old['options'] != opts or old['signature'] != signature:
        return False
    # A v0.8.1 review file may hold a successful per-vertex ring bake. Preserve
    # its driver while staging a new bake; never return it as centerline output.
    return not opts.get('follower_names') or old.get('ring_transport_version') == _RING_TRANSPORT_VERSION


def _visual_playback(mod):
    # These are the actual Blender controls for output, not solver-side inputs.
    keys = ("show_viewport", "show_render", "factor", "frame_start", "frame_scale",
            "time_mode", "play_mode", "interpolation", "deform_mode", "vertex_group",
            "invert_vertex_group", "cache_format", "forward_axis", "up_axis",
            "eval_frame", "eval_time", "eval_factor")
    out = {k: getattr(mod, k, None) for k in keys}
    out["flip_axis"] = sorted(getattr(mod, "flip_axis", ()))
    return out


def _visual_file_seal(mod, absolute, expected=None):
    # Compare user-visible state/path FIRST: do not open an unexpected linked file.
    path = Path(absolute(mod.filepath)).resolve()
    settings = _visual_playback(mod)
    if expected is not None and (str(path) != expected["path"] or settings != expected["playback"]):
        raise ValueError(f"{mod.name}: visual cache path or playback settings changed; existing layers retained.")
    try:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            size = path.stat().st_size
    except OSError as exc:
        raise ValueError(f"{mod.name}: visual cache unavailable; existing layers retained.") from exc
    result = dict(path=str(path), size=size, sha256=digest, playback=settings)
    if expected is not None and result != expected:
        raise ValueError(f"{mod.name}: visual cache content changed; existing layers retained.")
    return result


def _validate_visual_outputs(old, existing, absolute):
    if old["result"]["status"] != "BOUND":
        return False  # a pending specification is never a validated visual cache
    expected_n = len(old["options"]["follower_names"]) + len(old["options"]["soft_tie_names"]) + len(old["options"].get("skin_conform_names",())) + len(old["options"].get("rigid_accessories",{}))
    rows = [(row, mod) for row, (_, mod) in zip(old["created"], existing) if row.get("disk_cache")]
    if len(rows) != expected_n:
        return False
    if not all("visual_seal" in row for row, _ in rows):
        return False  # old unsealed bakes have to be staged again using the current reference
    for row, mod in rows:
        _visual_file_seal(mod, absolute, row["visual_seal"])
    return True


def _normalize_frame_followers(follower_names,soft_tie_names,skin_conform_names,rigid_accessories):
    rings=_list_names(follower_names)
    ties=_list_names(soft_tie_names)
    skins=_list_names(skin_conform_names)
    if rigid_accessories is None:rigid_accessories={}
    if not isinstance(rigid_accessories,dict):
        raise ValueError("rigid_accessories must map object names to explicit parent specs.")
    rigids={}
    for name,spec in rigid_accessories.items():
        if not isinstance(name,str) or not name or not isinstance(spec,dict) or set(spec)-{'parent','anchor_vertex_group'} or spec.get('parent') not in ('cloth','body'):
            raise ValueError("Invalid rigid accessory: use explicit parent 'cloth' or 'body'.")
        vg=spec.get('anchor_vertex_group')
        if vg is not None and (not isinstance(vg,str) or not vg):
            raise ValueError("Invalid rigid accessory anchor vertex group.")
        rigids[name]={'parent':spec['parent'],**({'anchor_vertex_group':vg} if vg else {})}
    all_names=rings+ties+skins+list(rigids)
    if len(set(all_names))!=len(all_names):
        raise ValueError("Visual follower roles must be mutually disjoint.")
    # Explicit authored skin role is verified against actual mesh below; exact
    # name-only checking is insufficient for authored garments.
    return rings,ties,skins,rigids,all_names


def _prevalidate_frame_follower_objects(context,settings,proxy_or_cloth_name,body_name,skins,rigids):
    """Read-only new-role object checks before stopping an active Live Preview."""
    if not (skins or rigids):
        return
    high,proxy=_locate(context,settings,proxy_or_cloth_name)
    body=_local_obj(context,body_name) if body_name else getattr(settings,'body_object',None)
    if body is None or body in (high,proxy) or body.type!='MESH':
        raise ValueError("Choose an independent actual body mesh for frame following.")
    reserved={it.obj for it in settings.cloth_items if it.obj}
    for it in getattr(settings,'soft_items',()):
        reserved.update((it.cage_obj,it.target_body_obj))
    reserved.update((body,high,proxy))
    from .garment_roles import garment_name_head,SKIN_CONFORM
    for name in skins+list(rigids):
        ob=_local_obj(context,name)
        if ob in reserved or ob.data.shape_keys:
            raise ValueError(f'{name}: not an eligible separate visual follower.')
        if name in skins and garment_name_head(name)!='skin' and ob.get('nedo_garment_role')!=SKIN_CONFORM:
            raise ValueError("Skin-conform binding requires explicit stocking/sock or authored skin role.")
        vg=rigids.get(name,{}).get('anchor_vertex_group')
        if vg and (ob.vertex_groups.get(vg) is None or not np.any(_weights(ob,vg)>0)):
            raise ValueError(f'{name}: rigid anchor vertex group is missing or empty.')


def bind_cloth_followers(context,settings,proxy_or_cloth_name,follower_names=(),*,body_name=None,
                         anti_poke_through_mm=1.5,anti_poke_group=None,trim_method='RING_PC2',
                         soft_tie_names=(),soft_tie_anchors=None,allow_visual_self_intersection=False,
                         local_smooth_iterations=0,rigid_accessories=None,skin_conform_names=()):
    """Stage downstream visuals; the collision mesh, solver proof and original mesh stay unchanged."""
    import bpy
    from .deep_preflight import find_triangle_intersections
    high,proxy=_locate(context,settings,proxy_or_cloth_name)
    meta=_validate(high,proxy)
    rings,ties,skins,rigids,all_names=_normalize_frame_followers(follower_names,soft_tie_names,skin_conform_names,rigid_accessories)
    if set(rings)&set(ties) or str(trim_method).upper()!='RING_PC2':
        raise ValueError('Use distinct ring and soft-tie lists; supported trim_method is RING_PC2.')
    clearance=float(anti_poke_through_mm)
    if not np.isfinite(clearance) or not 0. <= clearance <= 5.:
        raise ValueError('anti_poke_through_mm must be between 0 and 5 mm.')
    body=_local_obj(context,body_name) if body_name else getattr(settings,'body_object',None)
    if body in (high,proxy):
        raise ValueError('The body must be independent of the cloth.')
    if anti_poke_group and (not body or not np.any(_weights(high,anti_poke_group)>0)):
        raise ValueError('Local anti-poke requires a body and a nonempty source mask.')
    if type(local_smooth_iterations) is not int or not 0 <= local_smooth_iterations <= 1000:
        raise ValueError('local_smooth_iterations must be an integer in [0, 1000].')
    if local_smooth_iterations and not (anti_poke_group and clearance):
        raise ValueError('Local smoothing requires a local anti-poke group and positive clearance.')
    if (ties or skins or rigids) and not body:
        raise ValueError('Choose an actual body for soft-tie, skin-conform or rigid following.')
    reserved={it.obj for it in settings.cloth_items if it.obj}
    for it in getattr(settings,'soft_items',()):
        reserved.update((it.cage_obj,it.target_body_obj))
    reserved.update((body,high,proxy))
    trim_objects={name:_local_obj(context,name) for name in all_names}
    if skins:
        from .garment_roles import garment_name_head,SKIN_CONFORM
        if any(garment_name_head(name)!='skin' and trim_objects[name].get('nedo_garment_role')!=SKIN_CONFORM for name in skins):
            raise ValueError("Skin-conform binding requires explicit stocking/sock or authored skin role.")
    anchor_names = _normalize_tie_anchors(soft_tie_anchors, ties, rings)
    anchor_refs = {}
    for name, rows in anchor_names.items():
        for row in rows:
            target = _local_obj(context, row['object'])
            if target == proxy:
                raise ValueError("Use the evaluated visual eyelet or attachment mesh, not the solver proxy.")
            if target == body:
                raise ValueError("Nominate a distinct material anchor object, not the body mesh.")
            vg = row['vertex_group']
            if vg and (target.vertex_groups.get(vg) is None or not np.any(_weights(target,vg)>0)):
                raise ValueError(f"{target.name}: anchor vertex group {vg!r} is absent or empty.")
            anchor_refs.setdefault(name, []).append({'object':target,'vertex_group':vg})
    for ob in trim_objects.values():
        if ob in reserved or ob.data.shape_keys:
            raise ValueError(f'{ob.name}: not an eligible separate visual follower.')
    opts=dict(follower_names=rings,body_name=body.name if body else None,anti_poke_group=anti_poke_group,
              anti_poke_through_mm=clearance,trim_method='RING_PC2',soft_tie_names=ties,
              allow_visual_self_intersection=bool(allow_visual_self_intersection))
    if skins:opts['skin_conform_names']=skins
    if rigids:opts['rigid_accessories']=rigids
    if anchor_names:
        opts['soft_tie_anchors'] = anchor_names
    if local_smooth_iterations:
        opts['local_smooth_iterations'] = local_smooth_iterations
    old=json.loads(proxy[_HISTORY]) if _HISTORY in proxy else None
    signature=_cache_signature(proxy,body)
    if skins or rigids:
        source_seals=[]
        for name in skins+list(rigids):
            ob=trim_objects[name]
            x,t=_arrays(ob.data)
            vg=rigids.get(name,{}).get('anchor_vertex_group')
            source_seals.append([name,_digest(x),_digest(t),_digest(np.asarray(ob.matrix_basis,dtype=np.float64)),
                                 _digest(_weights(ob,vg)) if vg else None])
        signature.append(['triangle_frame_visual_v1',source_seals])
    if anchor_refs:
        signature.append(_tie_reference_signature(context,settings,proxy,anchor_refs))
    existing=[]
    borrowed=None
    borrowed_row=None
    borrowed_arms=[]
    proof=None
    if old:
        for row in old['created']:
            ref=proxy.get(row['ref'])
            m=ref.modifiers.get(row['name']) if ref else None
            if not m or m.type!=row['type'] or int(getattr(m,'persistent_uid',0))!=row['uid']:
                raise ValueError('A previous visual modifier was changed. Restore/clear before binding again.')
            existing.append((ref,m))
        drives=[(m,row) for (ref,m),row in zip(existing,old['created']) if ref==high and m.type=='SURFACE_DEFORM'
                and m.is_bound and m.target==proxy and m.show_viewport and m.show_render]
        if len(drives)!=1 or any(m.type=='ARMATURE' and (m.show_viewport or m.show_render) for m in high.modifiers):
            raise ValueError('Existing visual driver was changed; restore original sources before rebinding.')
        proof=_driver_anchors(context,settings,proxy,high)
        if proof['ok']:
            borrowed,borrowed_row=drives[0]
            if _same_visual_recipe(old,opts,signature) and (
                old['result']['status']=='PENDING_CACHE' and _get_cache(proxy) is None or
                _validate_visual_outputs(old,existing,bpy.path.abspath)
            ):
                return dict(old['result'],already_bound=True,driver_anchors=proof)
    if not allow_visual_self_intersection:
        for ob in trim_objects.values():
            x,t=_arrays(ob.data)
            if len(find_triangle_intersections(x,t,max_pairs=1)):
                raise ValueError(f'{ob.name}: self-intersecting visual only; review and explicitly opt in to bind.')
    notes=[]
    if clearance and not anti_poke_group:
        notes.append('Anti-poke skipped: choose an explicit local nonempty group; whole-garment shrinkwrap forbidden.')
    new={'created':[],'armatures':[],'options':opts,'signature':signature}
    if rings:
        new['ring_transport_version']=_RING_TRANSPORT_VERSION
    original=[]
    owner=proxy[_OWNER]
    scene=context.scene
    frame,sub=scene.frame_current,scene.frame_subframe
    active=context.view_layer.objects.active
    selected=list(context.selected_objects)
    try:
        # Keep the previous successful rig intact until the new stack has fully succeeded.
        for ref,m in existing:
            if m==borrowed:
                continue  # The verified high driver remains live and owned by the prior transaction until commit.
            original.append((m,_flags(m)))
            _set_flags(m,[False,False])
        if old:
            for row in old['armatures']:
                ref=proxy.get(row['ref']) if 'ref' in row else high
                m=ref.modifiers.get(row['name']) if ref else None
                if not m or m.type!='ARMATURE' or int(getattr(m,'persistent_uid',0))!=row['uid']:
                    raise ValueError('Original armature was modified; not rebinding.')
                if ref==high and borrowed is not None:
                    borrowed_arms.append(row)
                    continue
                original.append((m,_flags(m)))
                _set_flags(m,row['flags'])
        if borrowed is None:
            _bind_high(context,settings,proxy,high,new,omit={m.name for ob,m in existing if ob==high})
            proof=_driver_anchors(context,settings,proxy,high)
            if not proof['ok']:
                raise ValueError(f"Visual driver failed anchor verification at F{proof['worst_frame']}: "
                                 f"{proof['max_mm']:.6g} mm > {proof['tolerance_mm']:.2f} mm. Previous stack retained.")
        if clearance and anti_poke_group:
            from .cloth_proxy_effects import attach_guard
            if local_smooth_iterations:
                # Relax a pin fan on the visual sheet only. The clearance
                # guard and the ring bake must both see the relaxed surface.
                from .importer import _move_modifier_to_index
                smooth = high.modifiers.new('NeDO_Local_Smooth_' + owner[:8], 'CORRECTIVE_SMOOTH')
                _owned_mod(new, proxy, high, smooth)
                smooth.show_viewport = False
                smooth.vertex_group = anti_poke_group
                smooth.smooth_type = 'LENGTH_WEIGHTED'
                smooth.factor = 0.65
                smooth.iterations = local_smooth_iterations
                index = next((i for i, m in enumerate(high.modifiers)
                              if m.type in {'SOLIDIFY', 'WEIGHTED_NORMAL'}), len(high.modifiers) - 1)
                _move_modifier_to_index(context, high, smooth.name, index)
                smooth.show_viewport = True
            guard=attach_guard(context,high,body,group_name=anti_poke_group,clearance_mm=clearance,owner=owner)
            if guard is None:
                raise ValueError('Protection was requested but was not installed.')
            _owned_mod(new,proxy,high,guard)
        outputs=[]
        pending=bool(all_names) and _get_cache(proxy) is None
        if not pending and all_names:
            start,end=_frame_range(proxy,settings)
            for name in rings:
                from .cloth_proxy_effects import bake_ring_pc2
                ob=trim_objects[name]
                _record_arms(proxy,new,ob)
                rec=bake_ring_pc2(context,settings,high,ob,owner=owner,body=body)
                _owned_mod(new,proxy,ob,ob.modifiers[rec['modifier']],file=rec['file'])
                outputs.append(dict(object_name=name,method='RING_PC2',**rec))
            for name in ties:
                from .garment_transfer import attach_thin_follower_pc2
                ob=trim_objects[name]
                if not any(m.type=='MESH_CACHE' and 'SoftBody' in m.name and m.show_viewport for m in body.modifiers):
                    raise ValueError(f'{body.name}: an enabled body soft cache is needed for tie following.')
                _record_arms(proxy,new,ob)
                token=uuid4().hex
                fp=resolve_visual_cache_root(settings)/'nedo_followers'/owner/(token+'.pc2')
                modname='NeDO_ThinFollower_Cache_'+owner[:8]+'_'+token[:6]
                if ob.modifiers.get(modname) or fp.exists():
                    raise ValueError('Follower artifact naming collision.')
                try:
                    info=attach_thin_follower_pc2(scene,body,ob,fp,context=context,frame_start=start,
                                                  frame_end=end,mod_name=modname,
                                                  **({'anchor_refs':anchor_refs[name]} if name in anchor_refs else {}))
                    _owned_mod(new,proxy,ob,ob.modifiers[modname],file=str(fp))
                except Exception:
                    m=ob.modifiers.get(modname)
                    if m: ob.modifiers.remove(m)
                    if fp.is_file(): fp.unlink()
                    raise
                for m in ob.modifiers:
                    if m.type=='ARMATURE':
                        _set_flags(m,[False,False])
                outputs.append(dict(object_name=name,method='SOFT_TIE_PC2',**info))
            for name in skins+list(rigids):
                from .garment_transfer import bake_triangle_frame_pc2
                ob=trim_objects[name]
                rigid=name in rigids
                parent=high if rigid and rigids[name]['parent']=='cloth' else body
                if parent==body and not any(m.type=='MESH_CACHE' and 'SoftBody' in m.name and m.show_viewport for m in body.modifiers):
                    raise ValueError(f'{body.name}: an enabled actual body soft cache is needed for body frame following.')
                _record_arms(proxy,new,ob)
                token=uuid4().hex
                fp=resolve_visual_cache_root(settings)/'nedo_followers'/owner/(token+'.pc2')
                modname='NeDO_FrameFollower_Cache_'+owner[:8]+'_'+token[:6]
                if ob.modifiers.get(modname) or fp.exists():
                    raise ValueError('Frame follower artifact naming collision.')
                try:
                    rec=bake_triangle_frame_pc2(scene,parent,ob,body,fp,context=context,frame_start=start,
                                                 frame_end=end,mod_name=modname,rigid=rigid,
                                                 anchor_vertex_group=rigids.get(name,{}).get('anchor_vertex_group'))
                    _owned_mod(new,proxy,ob,ob.modifiers[rec['modifier']],file=str(fp))
                except Exception:
                    m=ob.modifiers.get(modname)
                    if m:ob.modifiers.remove(m)
                    if fp.is_file():fp.unlink()
                    raise
                outputs.append(dict(object_name=name,method='RIGID_TRIANGLE_FRAME' if rigid else 'SKIN_CONFORM_TRIANGLE_FRAME',**rec))
        if pending:
            notes.append('Visual PC2 bakes pending verified cache import.')
        result={'source':high.name,'proxy':proxy.name,'status':'PENDING_CACHE' if pending else 'BOUND',
                'followers':outputs,'warnings':notes,'anti_poke_group':anti_poke_group if clearance else None}
        result.update(driver_anchors=proof,reused_high_driver=borrowed is not None)
        new['result']=result
        # Keep borrowed rows out of 'new' while staging so a failed trim or guard
        # cannot delete the pre-existing driver, reset its rig, or unlink its refs.
        # Refresh anchor signatures after high/visual modifiers are active so a
        # subsequent identical bind call does not see a pre-bind mismatch and re-bake.
        if anchor_refs:
            if scene.frame_current != frame or scene.frame_subframe != sub:
                scene.frame_set(frame, subframe=sub)
            context.view_layer.update()
            new['signature'] = [*signature[:-1], _tie_reference_signature(context, settings, proxy, anchor_refs)]
        committed=dict(new,created=([borrowed_row] if borrowed_row else [])+new['created'],
                       armatures=borrowed_arms+new['armatures'])
        for row in new['created']:
            if row.get('disk_cache'):
                output_modifier=proxy[row['ref']].modifiers[row['name']]
                row['visual_seal']=_visual_file_seal(output_modifier,bpy.path.abspath)
        encoded=json.dumps(committed)
    except Exception:
        _undo(context,proxy,new)
        for m,flags in original:
            _set_flags(m,flags)
        raise
    finally:
        scene.frame_set(frame,subframe=sub)
        for ob in context.selected_objects:
            if ob not in selected: ob.select_set(False)
        for ob in selected:
            if ob.name in context.view_layer.objects: ob.select_set(True)
        context.view_layer.objects.active=active
        context.view_layer.update()
    if old:
        cleanup=dict(old,created=[r for r in old['created'] if r is not borrowed_row],
                     armatures=[r for r in old['armatures'] if r not in borrowed_arms])
        notes.extend(_undo(context,proxy,cleanup,restore_arms=False))
    proxy[_HISTORY]=encoded
    proxy[_SPEC]=json.dumps(opts)
    context.view_layer.update()
    return result


def refresh_bound_followers(context,settings):
    """Post-import refresh only explicitly registered specs; errors do not invalidate a solve."""
    reports=[]
    for slot in settings.cloth_items:
        proxy=slot.obj
        if not proxy or not proxy.get(_OWNER) or not proxy.get(_SPEC):
            continue
        try:
            result=bind_cloth_followers(context,settings,proxy.name,**json.loads(proxy[_SPEC]))
            reports.append(f'{proxy.name}: {result["status"]}')
        except Exception as exc:
            reports.append(f'{proxy.name}: visual refresh failed: {exc}')
    return reports


def precheck_owned_restore(context, settings):
    """Read-only admission pass before removing *any* cache, layer or receipt."""
    if getattr(settings, 'is_running', False):
        raise ValueError('Stop the active job before restoring original cloth slots.')
    scene = context.scene
    proxies = [ob for ob in scene.objects if getattr(ob, 'type', '') == 'MESH' and ob.get(_OWNER)]
    def exclusive(ob):
        if ob is not None and len(getattr(ob, 'users_scene', ())) > 1:
            raise ValueError('An owned visual or solver target is used by multiple scenes; '
                             'isolate its scene copy before restoring.')
    for proxy in proxies:
        exclusive(proxy)
        slots = [s for s in settings.cloth_items if s.obj == proxy]
        if len(slots) > 1:
            raise ValueError(f'{proxy.name}: ambiguous duplicate ownership of cloth slots; no caches removed. '
                             'Remove the duplicate slot and then Restore Cloth Sources.')
        high = proxy.get(_SRC)
        if slots and (_META not in proxy or not high or getattr(high,'name','') not in scene.objects):
            raise ValueError(f'{proxy.name}: original source is missing; no replacement can be verified. '
                             'Remove this invalid slot and then Restore Cloth Sources.')
        exclusive(high)
        if _HISTORY in proxy:
            try:
                hist=json.loads(proxy[_HISTORY])
                for row in hist['created']:
                    ref=proxy.get(row['ref'])
                    exclusive(ref)
                    mod=ref.modifiers.get(row['name']) if ref else None
                    if mod and (mod.type!=row['type'] or str(proxy[_OWNER])[:8] not in mod.name or
                                int(getattr(mod,'persistent_uid',0))!=row['uid']):
                        raise ValueError('Visual identity changed; restore was not started.')
                for row in hist['armatures']:
                    ref=proxy.get(row['ref']) if 'ref' in row else high
                    exclusive(ref)
                    if not isinstance(row['flags'],list) or len(row['flags'])!=2:
                        raise ValueError('Unknown stored armature flags; restore was not started.')
            except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'{proxy.name}: invalid or shared visual restoration state: {exc}') from exc
    return proxies


def clear_owned_cloth_followers(context,settings):
    """Remove owned visual layers and restore original slots. Never delete unrelated user caches."""
    import bpy
    proxies=precheck_owned_restore(context,settings)
    out=_recover_orphan_receipts(context.scene)
    for proxy in proxies:
        matches=[s for s in settings.cloth_items if s.obj==proxy]
        if len(matches)>1:
            out.append(f'{proxy.name}: ambiguous ownership of slots; retained.')
            continue
        slot=matches[0] if matches else None
        high=proxy.get(_SRC)
        if _META not in proxy or not high or getattr(high,'name','') not in context.scene.objects:
            if slot is not None:
                raise ValueError(f'{proxy.name}: original source is missing; no replacement can be verified. '
                                 'Remove this invalid slot and then Restore Cloth Sources.')
            # With no live slot and no verifiable source, release only our
            # marker. Never delete a possibly user-repurposed mesh or file.
            key=_RECEIPT_PREFIX+str(proxy[_OWNER])
            if context.scene.get(key)==proxy:
                del context.scene[key]
            proxy['nedo_retired_proxy_owner']=str(proxy[_OWNER])
            del proxy[_OWNER]
            out.append(f'{proxy.name}: inactive orphan receipt released; external data retained.')
            continue
        if _HISTORY in proxy:
            out.extend(_undo(context,proxy,json.loads(proxy[_HISTORY])))
            del proxy[_HISTORY]
        if _SPEC in proxy:
            del proxy[_SPEC]
        if slot is not None:
            if slot.obj!=proxy:
                out.append(f'{proxy.name}: slot changed during restoration; retained.')
                continue
            slot.obj=high
        else:
            out.append(f'{proxy.name}: slot was reassigned; user selection preserved.')
        receipt_key=_RECEIPT_PREFIX+str(proxy[_OWNER])
        if context.scene.get(receipt_key)==proxy:
            del context.scene[receipt_key]
        # Only dispose of a tool-owned proxy with no independent data-block consumers.
        consumers=bpy.data.user_map(subset=[proxy]).get(proxy,set())
        allowed=set(proxy.users_collection)|{context.scene}
        if (consumers-allowed or len(proxy.users_collection)!=1 or proxy.users_collection[0]!=context.scene.collection
                or any(getattr(settings,key,None)==proxy for key in ('body_object','armature_object'))
                or any(proxy in (item.cage_obj,item.target_body_obj) for item in getattr(settings,'soft_items',()))):
            # Release our active ownership after an explicit restore, but retain
            # the externally consumed mesh and its provenance metadata in place.
            proxy['nedo_retired_proxy_owner'] = str(proxy[_OWNER])
            del proxy[_OWNER]
            out.append(f'{proxy.name}: original slot restored; externally referenced proxy retained.')
        else:
            mesh=proxy.data
            bpy.data.objects.remove(proxy,do_unlink=True)
            if mesh.users==0:
                bpy.data.meshes.remove(mesh)
        out.append(f'{high.name}: original source restored.')
    context.view_layer.update()
    return out


def validate_owned_solver_target(context,settings,proxy):
    """Pre-import guard for owned proxy meshes, independent of the runtime's AMD proof.

    A scene receipt is a Blender ID pointer captured before solver submission, not a
    name/nearest-point heuristic. Reconstruct no missing receipt from untrusted
    persisted metadata or current names. Call once for every cloth slot before import.
    """
    if context is None or not hasattr(context,'scene'):
        if proxy is not None and hasattr(proxy,'get') and proxy.get(_OWNER):
            raise ValueError('Cannot validate proxy receipt outside its scene.')
        return None
    scene=context.scene
    receipt_keys=[key for key in scene.keys() if key.startswith(_RECEIPT_PREFIX)]
    if not receipt_keys and (proxy is None or not proxy.get(_OWNER)):
        return None
    slots=list(settings.cloth_items)
    for key in receipt_keys:
        expected=scene.get(key)
        if expected is None or not expected.get(_META) or key != _RECEIPT_PREFIX+str(expected.get(_OWNER,'')):
            raise ValueError('Owned simulation target receipt is invalid or its original object was deleted.')
        n=json.loads(expected[_META])['slot']
        if type(n) is not int or not 0<=n<len(slots) or slots[n].obj!=expected:
            raise ValueError('Owned simulation target slot changed since proxy construction; refusing cache import.')
    if proxy is None or not proxy.get(_OWNER):
        return None
    if scene.get(_RECEIPT_PREFIX+str(proxy[_OWNER]))!=proxy:
        raise ValueError('No matching pre-submit scene receipt; rebuild proxy before solving.')
    high,actual=_locate(context,settings,proxy.name)
    if actual!=proxy:
        raise ValueError('Simulation target identity mismatch.')
    meta = _validate(high,actual)
    slot = slots[_meta_slot(actual)]
    current_pin = str(getattr(slot, "pin_vgroup", "") or "")
    if current_pin != str(meta.get("slot_pin_group_at_build", meta.get("pin_group", "")) or ""):
        raise ValueError("Pin group changed on owned simulation proxy. Restore Cloth Sources (nedo.restore_cloth_sources) before changing anchors.")
    protected = {str(getattr(slot, key, "") or "") for key in ("seam_group_a", "seam_group_b")}
    for stitch in getattr(settings, "cross_stitch_items", ()):
        for side in ("a", "b"):
            if getattr(stitch, "cloth_" + side + "_index", -1) == _meta_slot(actual):
                protected.add(str(getattr(stitch, "vgroup_" + side, "") or ""))
    attr = actual.data.attributes.get("nedo_source_vid")
    ids = np.empty(len(actual.data.vertices), dtype=np.int32)
    attr.data.foreach_get("value", ids)
    for name in protected - {""}:
        if high.vertex_groups.get(name) is None or not np.all(np.isin(np.flatnonzero(_weights(high,name)>0), ids)):
            raise ValueError(f"Anchor group {name!r} is not completely preserved on owned proxy. Run nedo.restore_cloth_sources.")
    return _proof(meta)

