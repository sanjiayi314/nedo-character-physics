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
    xyz = x.tolist()
    def key(a,b):
        return (a,b) if a<b else (b,a)
    distances = {}
    def l2(a,b):
        e=key(a,b)
        value=distances.get(e)
        if value is None:
            u,v=xyz[a],xyz[b]
            value=(u[0]-v[0])**2+(u[1]-v[1])**2+(u[2]-v[2])**2
            distances[e]=value
        return value
    def measure(q):
        i,j,k=q
        a,b,c=xyz[i],xyz[j],xyz[k]
        u,v,w=b[0]-a[0],b[1]-a[1],b[2]-a[2]
        g,h,kz=c[0]-a[0],c[1]-a[1],c[2]-a[2]
        n=(v*kz-w*h,w*g-u*kz,u*h-v*g)
        area2=sqrt(n[0]**2+n[1]**2+n[2]**2)
        e1,e2,e3=l2(i,j),l2(j,k),l2(i,k)
        longest=max(e1,e2,e3)
        if area2<=0: return n,0.,0.,float('inf'),longest
        return n,area2,3.4641016151377544*area2/(e1+e2+e3),longest/area2,longest
    inc=[set() for _ in xyz]; adj=[set() for _ in xyz]
    faces={}; ms={}; orig_q={}; edge_inc={}; seen=set()
    for f,row in enumerate(t.tolist()):
        q=tuple(row); ident=tuple(sorted(q)); m=measure(q)
        if ident in seen or len(set(q))!=3 or m[1]<=0:
            raise ValueError('Duplicate or degenerate input face.')
        seen.add(ident); faces[f]=q; ms[f]=m; orig_q[f]=m[2]
        for i in q: inc[i].add(f)
        for a,b in zip(q,q[1:]+q[:1]):
            e=key(a,b);count,winding=edge_inc.get(e,(0,0))
            edge_inc[e]=count+1,winding+(1 if a<b else -1)
            adj[a].add(b);adj[b].add(a)
    if any(c>2 or (c==2 and w!=0) for c,w in edge_inc.values()):
        raise ValueError('Inconsistent winding or non-manifold simulation surface.')
    if any(not row for row in inc):
        raise ValueError('Isolated vertices are not a single-layer cloth surface.')
    lock=set(map(int,extra))
    if any(i<0 or i>=len(x) for i in lock): raise ValueError('Invalid protected source vertex.')
    for i in np.flatnonzero(p): lock.update(adj[i]);lock.add(int(i))
    boundary=[set() for _ in xyz]; path={}
    for (a,b),(count,_) in edge_inc.items():
        if count==1:
            boundary[a].add(b);boundary[b].add(a)
    cs=cos(radians(8.)); tol2=.0005**2
    def straight(a,s,b):
        A,S,B=xyz[a],xyz[s],xyz[b]
        u=[S[i]-A[i] for i in (0,1,2)];v=[B[i]-S[i] for i in (0,1,2)]
        return sum(i*j for i,j in zip(u,v))>cs*sqrt(l2(a,s)*l2(s,b))
    def chord_ok(a,b,verts):
        A,B=xyz[a],xyz[b];v=[B[i]-A[i] for i in (0,1,2)]
        L=l2(a,b)
        if L<=0:return False
        for i in verts:
            P=xyz[i];u=[P[j]-A[j] for j in (0,1,2)]
            h=min(1.,max(0.,sum(i*j for i,j in zip(u,v))/L))
            if sum((u[j]-h*v[j])**2 for j in (0,1,2))>=tol2:return False
        return True
    for s,row in enumerate(boundary):
        if row and (len(row)!=2 or not straight(min(row),s,max(row))):
            lock.add(s)
    # Equilateral edge length for the unchanged physical area and target face count.
    target2=2.*sum(m[1] for m in ms.values())/(sqrt(3.)*min(len(t),target))
    max2=min(.025**2,16.*target2)
    # Repair poor *source* diagonals before their alternative endpoints can be
    # removed. Each flip removes at least one offending face and creates no
    # offending face; all original pin-star triangles are immutable.
    immutable={f for f,q in faces.items() if any(p[i]>0 for i in q)}
    def repair_source_diagonals():
        for f in sorted(faces,key=lambda j:(-ms[j][3],j)):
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
                if any(sum(i*j for i,j in zip(m[0],old[0]))<=.1*m[1]*old[1]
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
    if len(t)>target:repair_source_diagonals()
    heap=[]; active={}; clock=0
    def plan(s,d,joint):
        if s in lock or not inc[s]:return None
        if boundary[s]:
            if len(joint)!=1 or d not in boundary[s] or len(boundary[s])!=2:return None
            a,=boundary[s]-{d}
            if not straight(a,s,d) or not chord_ok(a,d,(*path.get(key(a,s),()),s,*path.get(key(s,d),()))):return None
        elif len(joint)!=2:return None
        changed={}
        minq=1.;worst_ar=1.;worst_len=0.;unhealthy=False
        for f in inc[s]:
            old=ms[f]
            if old[3]>12. or old[4]>max2:unhealthy=True
            if f in joint:continue
            q=tuple(d if j==s else j for j in faces[f])
            if inc[q[0]] & inc[q[1]] & inc[q[2]]:return None  # tetrahedron / duplicate destination face
            m=measure(q)
            n,area,quality,ar,emax=m
            if (ar>12. or emax>max2 or quality<min(.15,.5*max(orig_q[f],old[2]))
                    or sum(i*j for i,j in zip(n,old[0]))<=.1*area*old[1]):
                return None
            changed[f]=(q,m)
            minq=min(minq,quality);worst_ar=max(worst_ar,ar);worst_len=max(worst_len,emax)
        # Penalize concentration (long chords, irregular target valence) as well as shape.
        val=len(adj[s]|adj[d])-2-len(joint)
        val_goal=4 if boundary[d] else 6
        score=(.42*l2(s,d)/target2+.36*worst_len/target2+.65*(1.-minq)**2
               +.18*(worst_ar/4.)**2+.035*(val-val_goal)**2-(40. if unhealthy else 0.))
        return score,changed
    def options(a,b):
        if not inc[a] or b not in adj[a] or (a in lock and b in lock):return ()
        both=inc[a]&inc[b]
        if not both or len(both)>2 or len(faces)-len(both)<target:return ()
        if (adj[a]&adj[b])!={i for f in both for i in faces[f] if i not in (a,b)}:return ()
        out=[]
        for s,d in ((a,b),(b,a)):
            res=plan(s,d,both)
            if res is not None:out.append((res[0],s,d,res[1],both))
        return sorted(out,key=lambda it:it[:3])
    def submit(a,b):
        nonlocal clock
        e=key(a,b);active.pop(e,None)
        opts=options(*e)
        if opts:
            clock+=1;active[e]=clock
            heapq.heappush(heap,(opts[0][0],e,clock))
    for a,neighbors in enumerate(adj):
        for b in sorted(neighbors):
            if a<b:submit(a,b)
    while len(faces)>target and heap:
        _,e,token=heapq.heappop(heap)
        if active.get(e)!=token:continue
        del active[e]
        for _,s,d,changed,both in options(*e):
            if face_accept is not None and not face_accept([q for q,m in changed.values()]):continue
            if boundary[s]:
                a,=boundary[s]-{d}
                path[key(a,d)]=(*path.pop(key(a,s),()),s,*path.pop(key(s,d),()))
                boundary[a].remove(s);boundary[d].remove(s)
                boundary[a].add(d);boundary[d].add(a);boundary[s].clear()
            touched=adj[s]|adj[d]|{s,d}
            for f in list(inc[s]):
                for i in faces.pop(f):inc[i].remove(f)
                del ms[f]
            for f,(q,m) in changed.items():
                faces[f]=q;ms[f]=m
                for i in q:inc[i].add(f)
            for v in touched:adj[v]={i for f in inc[v] for i in faces[f] if i!=v}
            for edge in {key(a,b) for a in touched for b in adj[a]}:submit(*edge)
            break
    # A shortest *endpoint fan* is not the only legal triangulation of a vertex
    # star. On coarse metric grids its long diagonal can exceed the hard cap even
    # though another triangulation of exactly the same rim fits. Retriangulate
    # only as a fallback: no moved/created points, no changed material interface.
    def retriangulate_star(s):
        old=sorted(inc[s]);rim={};incoming=set()
        if s in lock or not 3<=len(old)<=16:return False
        boundary_vertex=bool(boundary[s])
        if len(faces)-(1 if boundary_vertex else 2)<target:return False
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
                if any(sum(j*k for j,k in zip(m[0],ms[f][0]))<=.1*m[1]*ms[f][1] for f in old):continue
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
            for v in faces.pop(f):inc[v].remove(f)
            del ms[f]
        for f,(q,m) in zip(old,new):
            faces[f]=q;ms[f]=m
            for v in q:inc[v].add(f)
        for v in [s,*ring]:adj[v]={j for f in inc[v] for j in faces[f] if j!=v}
        return True
    while len(faces)>target:
        before=len(faces)
        for s in sorted(range(len(x)),key=lambda i:(len(inc[i]),i)):
            if len(faces)<=target:break
            retriangulate_star(s)
        if len(faces)==before:break
    if len(faces)!=target and len(t)>target:
        raise ValueError(f'Budget {target} unreachable without sacrificing protected geometry or triangle quality; {len(faces)} faces remain.')
    fids=np.asarray(sorted(faces),dtype=np.int32)
    tri=np.asarray([faces[k] for k in fids],dtype=np.int32);src=np.unique(tri)
    if not lock.issubset(set(map(int,src))):raise ValueError('A locked source point disappeared.')
    remap=np.full(len(x),-1,dtype=np.int32);remap[src]=np.arange(len(src),dtype=np.int32)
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
    for name,v,t in obstacles:
        if not len(t) or not np.isfinite(v).all():
            raise ValueError(f'Invalid F0 collision surface: {name}.')
        xyz.extend(v.tolist());polys.extend((t+offset).tolist());offset+=len(v)
    bvh=BVHTree.FromPolygons(xyz,polys,all_triangles=True)
    points=h.tolist()
    def accept(faces):
        if not faces:
            return True
        coords=[points[i] for f in faces for i in f]
        local=BVHTree.FromPolygons(coords,[(i,i+1,i+2) for i in range(0,len(coords),3)],all_triangles=True)
        report['candidate_batches']+=1
        if local.overlap(bvh):
            report['rejected_batches']+=1
            return False
        return True
    return accept,h,obstacles,report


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


def _audit_proxy_gap(actual,faces,obstacles,contacts,unit,mm):
    from .deep_preflight import exact_mesh_clearance_gate
    proofs={}
    for name,v,t in obstacles:
        proof=exact_mesh_clearance_gate(actual*unit,faces,v*unit,t,minimum_m=mm*.001,
                                        require_closed=name in contacts['soft_cage_targets'],certify_separation=True)
        if not proof['passed']:raise ValueError(f'Actual corrected proxy clearance to {name!r} failed: {proof}')
        proofs[name]=proof;contacts['exact_final_pairs'][name]=0
    if not proofs:raise ValueError('Actual registered collision targets required for automatic clearance.')
    return proofs


def _project_at_f0(context,settings,proxy,rest,faces,h0,locked,obstacles,contacts,unit,mm):
    from .proxy_preprocess import project_clearance
    f0,et=_actual_proxy_f0(context,settings,proxy)
    if not np.array_equal(et,faces) or np.max(np.linalg.norm(f0-h0,axis=1))*unit>1.e-6:
        raise ValueError("F0 source / hidden proxy correspondence failed before clearance.")
    want,receipt=project_clearance(f0*unit,et,locked,[(n,v*unit,t) for n,v,t in obstacles],mm*.001)
    delta=want/unit-f0
    free=np.linalg.norm(delta,axis=1)*unit>1e-9
    if locked[free].any():raise ValueError("Protected pin/one-ring projection.")
    def assign(local):
        proxy.data.vertices.foreach_set('co',np.ascontiguousarray(local,dtype=np.float32).ravel())
        proxy.data.update();proxy.update_tag();context.view_layer.update()
    if np.any(free):
        # Estimate actual per-vertex rig Jacobian at the solver start frame (including
        # nonuniform object scale, bent bones and blended armature weights). Probe only
        # the temporary hidden proxy. Do not assume pose space equals the rest mesh.
        jac=np.empty((int(free.sum()),3,3));step=max(.001/unit,1e-4)
        for axis in range(3):
            trial=rest.copy();trial[free,axis]+=step;assign(trial)
            posed,ct=_actual_proxy_f0(context,settings,proxy)
            if not np.array_equal(ct,et):raise ValueError("Rig changes projection topology.")
            jac[:,:,axis]=(posed[free]-f0[free])/(trial[free,axis]-rest[free,axis])[:,None]
        if not np.isfinite(jac).all() or np.any(np.linalg.cond(jac)>1e5):raise ValueError("Singular F0 inverse-skinning Jacobian.")
        local=rest.copy();local[free]+=np.linalg.solve(jac,delta[free,:,None])[:,:,0];assign(local)
    actual,actual_t=_actual_proxy_f0(context,settings,proxy)
    err=np.linalg.norm(actual*unit-want,axis=1).max()
    if not np.array_equal(actual_t,et) or err>2.e-6:raise ValueError("Actual F0 readback failed after inverse skinning.")
    local,_=_arrays(proxy.data)
    if not np.array_equal(rest[locked],local[locked]):raise ValueError("Protected proxy coordinates changed.")
    receipt['readback_max_error_mm']=float(err*1000.)
    receipt['exact_targets']=_audit_proxy_gap(actual,actual_t,obstacles,contacts,unit,mm)
    return actual,local,receipt


def _strict_rest_clearance(h,t,low,lt,obstacles,contacts,unit,minimum_mm,*,check_source_base=True):
    from .deep_preflight import exact_mesh_clearance_gate
    reports={}
    for name,v,f in obstacles:
        target={"vertices":len(v),"triangles":len(f),"geometry_sha256":_digest(v),"topology_sha256":_digest(f)}
        checks=(("source_base",h,t),("sim_proxy",low,lt)) if check_source_base else (("sim_proxy",low,lt),)
        for label,points,faces in checks:
            rec=exact_mesh_clearance_gate(points*unit,faces,v*unit,f,minimum_m=minimum_mm*.001,
                                          require_closed=name in contacts["soft_cage_targets"])
            target[label]=rec
            if not rec["passed"]:
                raise ValueError(f"Actual {label} F0 clearance to {name!r} failed (>={minimum_mm:g} mm required): {rec}. No proxy installed.")
        reports[name]=target
    if not reports:raise ValueError("No actual strict-clearance targets.")
    scope=("actual evaluated F0 source base and SIM proxy" if check_source_base else
           "actual evaluated F0 SIM proxy (source base left unmodified)")
    return {"minimum_mm":minimum_mm,"scope":scope+" vs registered body/rigid/all soft cages; no motion or visual-shell release",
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
    cleared=bool(m.get('preprocess_options',{}).get('auto_clearance_mm',0))
    if 'source_id_digest' in m and _digest(ids)!=m['source_id_digest']:
        raise ValueError("Original proxy provenance changed.")
    if cleared:
        faces=_arrays(high.data)[1];star=np.isin(ids,np.unique(faces[np.any(pins[faces]>0,axis=1)]))
        if not np.array_equal(y[star],x[ids[star]]):raise ValueError("Protected pin one-ring changed.")
    if [g.name for g in high.vertex_groups][:len(proxy.vertex_groups)] != [g.name for g in proxy.vertex_groups]:
        raise ValueError('Original rig group mapping changed after building the proxy.')
    for j,k in enumerate(ids):
        a={e.group:e.weight for e in high.data.vertices[int(k)].groups if e.weight and e.group<len(proxy.vertex_groups)}
        b={e.group:e.weight for e in proxy.data.vertices[j].groups if e.weight}
        if a!=b or (not cleared and not np.array_equal(y[j],x[int(k)])):
            raise ValueError('Rest points or rig weights changed after building the proxy.')
    if m['proxy']!=proxy.name:
        raise ValueError('Simulation target name changed. Restore it before binding any result.')
    return m


def build_cloth_sim_proxy(context,settings,cloth_name,*,target_tris=4500,minimum_rest_clearance_mm=None,
                          strip_inner_shell=False,sanitize_topology=False,merge_distance_m=1.e-4,
                          auto_clearance_mm=0.0,initial_overlap_exemption=False):
    """Prepare a proxy in an existing slot before submission; never edit the source mesh."""
    import bpy
    ob=_local_obj(context,cloth_name)
    if not all(type(v) is bool for v in (strip_inner_shell,sanitize_topology,initial_overlap_exemption)):
        raise ValueError("Proxy switches require boolean values.")
    for value,maximum in ((merge_distance_m,.001),(auto_clearance_mm,20.)):
        if isinstance(value,bool) or not isinstance(value,(int,float,np.integer,np.floating)) or not np.isfinite(value) or not 0<=value<=maximum:
            raise ValueError("Proxy distance is nonfinite, negative or outside its supported range.")
    options=dict(strip_inner_shell=strip_inner_shell,sanitize_topology=sanitize_topology,merge_distance_m=float(merge_distance_m),
                 auto_clearance_mm=float(auto_clearance_mm),initial_overlap_exemption=initial_overlap_exemption)
    opt=bool(strip_inner_shell or sanitize_topology or auto_clearance_mm or initial_overlap_exemption)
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
        if (opt or 'preprocess_options' in meta) and meta.get('preprocess_options')!=options:
            raise ValueError("Different preprocessing options: explicitly restore original source and rebuild.")
        quality=meta['mesh_quality']
        checked=meta.get('f0_collision_check')
        if strict_mm is not None or auto_clearance_mm:
            if _HISTORY in proxy:
                raise ValueError("Restore original visual sources before requalifying physical F0 clearance; cached high visual geometry is not the solver rest.")
            _,h,obs,checked=_f0_contacts(context,settings,high,strict_clearance=True)
            ids=np.empty(len(proxy.data.vertices),dtype=np.int32)
            proxy.data.attributes['nedo_source_vid'].data.foreach_get('value',ids)
            _,t=_arrays(high.data);_,lt=_arrays(proxy.data)
            unit=float(context.scene.unit_settings.scale_length)
            if not np.isfinite(unit) or unit<=0:raise ValueError("Invalid scene scale.")
            actual,actual_t=_actual_proxy_f0(context,settings,proxy)
            if not np.array_equal(actual_t,lt) or (not auto_clearance_mm and np.max(np.linalg.norm(actual-h[ids],axis=1))*unit>1.e-6):
                raise ValueError("Actual solver proxy F0 geometry no longer matches its retained source identities.")
            if auto_clearance_mm:
                checked['auto_clearance']=dict(meta['f0_collision_check']['auto_clearance'])
                checked['auto_clearance']['exact_targets']=_audit_proxy_gap(actual,actual_t,obs,checked,unit,auto_clearance_mm)
            if strict_mm is not None:
                checked['strict_rest_clearance']=_strict_rest_clearance(h,t,actual,actual_t,obs,checked,unit,strict_mm,check_source_base=not auto_clearance_mm)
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
    if not (strip_inner_shell or sanitize_topology) and not np.any(np.unique(edge_rows,axis=0,return_counts=True)[1]==1):
        raise ValueError('No open cloth boundary: supply an unthickened open base layer, not a solid shell.')
    accept,h,obstacles,contacts=_f0_contacts(context,settings,ob,**({"strict_clearance":True} if (strict_mm is not None or auto_clearance_mm) else {}))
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
    if strip_inner_shell or sanitize_topology:
        from . import proxy_preprocess as pp
        distance=outward=None
        if getattr(settings,'body_object',None) is not None:
            bv,bf=next((v,f) for n,v,f in obstacles if n==settings.body_object.name)
            tree=pp.signed_sampler(bv*unit,bf)
            distance=lambda ids:np.asarray([tree(h[i]*unit)[0] for i in ids])
            def outward(rows):
                # A strongly coherent body-facing panel has an anatomical
                # direction. Leave perpendicular folds and free ribbons alone.
                ids=np.linspace(0,len(rows)-1,min(193,len(rows)),dtype=int)
                tri=h[rows[ids]]*unit
                n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);directions=np.asarray([tree(p)[1] for p in tri.mean(axis=1)])
                score=float(np.einsum('ij,ij->',n,directions))/max(float(np.linalg.norm(n,axis=1).sum()),1.e-30)
                return score if abs(score)>.8 else 0.
        base,ct,cf,top=pp.clean_surface(metric,t,w,locks,strip=strip_inner_shell,sanitize=sanitize_topology,
                                        merge_m=merge_distance_m,body_dist=distance,outward=outward)
        edges=np.sort(np.concatenate((ct[:,[0,1]],ct[:,[1,2]],ct[:,[2,0]])),axis=1)
        if not (np.unique(edges,axis=0,return_counts=True)[1]==1).any():
            raise ValueError("Prepared cloth still lacks an open single-layer boundary.")
        check=(lambda faces:accept([base[np.asarray(q,int)].tolist() for q in faces])) if accept and not auto_clearance_mm else None
        idx,tris,mapped=proxy_subset(metric[base],ct,w[base],target_tris,np.flatnonzero(np.isin(base,list(locks))),face_accept=check)
        quality=_proxy_quality(metric[base],ct,idx,tris,mapped,w[base]);src=base[idx];fids=cf[mapped]
        contacts['topology_preparation']=top
    else:
        src,tris,fids=proxy_subset(metric,t,w,target_tris,locks,face_accept=None if auto_clearance_mm else accept)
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
    for name,verts,faces in ([] if auto_clearance_mm else obstacles):
        world=h[src]
        pairs=find_triangle_intersections(np.concatenate((world,verts)),tris,faces+len(world),max_pairs=1)
        if len(pairs):
            raise ValueError(f'Proposed proxy still intersects {name!r} at F0 (cloth face {int(pairs[0,0])}); '
                             'no mesh or slot was changed. Check the original fit or choose a different budget.')
        contacts['exact_final_pairs'][name]=0
    if opt:
        from .proxy_preprocess import check_authored_pairs
        contacts['exact_base_self_pairs']=check_authored_pairs(x,t,x[src],tris,src,fids,initial_overlap_exemption)
        contacts['exact_f0_self_pairs']=check_authored_pairs(h,t,h[src],tris,src,fids,initial_overlap_exemption)
    else:
        if len(find_triangle_intersections(x[src],tris,max_pairs=1)):
            raise ValueError('Proxy would self-intersect at rest; try a higher triangle budget.')
        contacts['exact_base_self_pairs']=0
        if len(find_triangle_intersections(h[src],tris,max_pairs=1)):
            raise ValueError('Proxy would self-intersect in the evaluated F0 pose; no mesh was installed.')
        contacts['exact_f0_self_pairs']=0
    if strict_mm is not None and not auto_clearance_mm:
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
        if auto_clearance_mm:
            locked=np.isin(src,list(locks)) | np.isin(src,np.unique(t[np.any(w[t]>0,axis=1)]))
            actual,y,receipt=_project_at_f0(context,settings,proxy,y,pt,h[src],locked,obstacles,contacts,unit,float(auto_clearance_mm))
            contacts['auto_clearance']=receipt
            proof=check_pin_identity(x,w,read_src,y,pw)
            contacts['exact_base_self_pairs']=check_authored_pairs(x,t,y,pt,src,fids,initial_overlap_exemption)
            contacts['exact_f0_self_pairs']=check_authored_pairs(h,t,actual,pt,src,fids,initial_overlap_exemption)
            if strict_mm is not None:
                contacts['strict_rest_clearance']=_strict_rest_clearance(h,t,actual,pt,obstacles,contacts,unit,strict_mm,check_source_base=False)
        elif strict_mm is not None:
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
        if opt:
            meta['preprocess_options']=options;meta['source_id_digest']=_digest(read_src)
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


def _native_offset_oracle(context,settings,proxy,high):
    """Fresh native binding to a separately-owned target copy. No stack reused from high.

    Blender's Surface Deform uses volumetric weights for off-surface points;
    an area-weighted normal offset on one retained triangle is not its definition.
    Build an independent all-high-vertex reference from untouched source mesh,
    verify bind rest and a nonzero rigid displacement challenge, then replay the
    same target rig/cache. Every temporary datablock is owned and removed.
    """
    import bpy
    target=reference=mesh=None
    def remove():
        for ob in (reference,target):
            if ob is not None:bpy.data.objects.remove(ob,do_unlink=True)
        if mesh is not None and mesh.users==0:bpy.data.meshes.remove(mesh)
    try:
        target=proxy.copy();mesh=proxy.data.copy();target.data=mesh
        context.scene.collection.objects.link(target);target.hide_render=True;target.hide_viewport=False
        reference=bpy.data.objects.new('NeDO_Verify_ClothFollow',high.data)
        context.scene.collection.objects.link(reference);reference.hide_render=True
        reference.parent=high.parent;reference.matrix_parent_inverse=high.matrix_parent_inverse.copy()
        reference.matrix_basis=high.matrix_basis.copy()
        saved=[(m,m.show_viewport) for m in target.modifiers]
        for m,_ in saved:m.show_viewport=False
        context.scene.frame_set(int(getattr(settings,'frame_start',context.scene.frame_start)))
        context.view_layer.update()
        m=reference.modifiers.new('Reference only','SURFACE_DEFORM')
        m.target=target;m.falloff=4.
        with context.temp_override(object=reference,active_object=reference,selected_objects=[reference],selected_editable_objects=[reference]):
            if 'FINISHED' not in bpy.ops.object.surfacedeform_bind(modifier=m.name) or not m.is_bound:
                raise ValueError('Independent native reference bind failed.')
        mm=1000.*float(context.scene.unit_settings.scale_length)
        def evaluated():
            context.view_layer.update()
            return _world_points(reference,context.evaluated_depsgraph_get())
        rest=evaluated()
        if np.max(np.linalg.norm(rest-_world_points(high),axis=1))*mm>.01:
            raise ValueError('Independent native binding changed the original visual rest mesh.')
        x,_=_arrays(mesh);world=np.array([1.,-1.,1.])*.004/(np.sqrt(3)*context.scene.unit_settings.scale_length)
        local=np.linalg.solve(np.asarray(target.matrix_world)[:3,:3],world)
        def set_positions(y):
            mesh.vertices.foreach_set('co',np.ascontiguousarray(y,dtype=np.float32).ravel());mesh.update();target.update_tag()
        set_positions(x+local)
        residual=float(np.linalg.norm(evaluated()-rest-world,axis=1).max())*mm
        if not np.isfinite(residual) or residual>.01:raise ValueError('Independent native reference failed the 4 mm motion challenge.')
        set_positions(x)
        for mod,flag in saved:mod.show_viewport=flag
        return reference,remove,residual
    except BaseException:
        remove();raise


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
    corrected=bool(json.loads(proxy[_META]).get('preprocess_options',{}).get('auto_clearance_mm'))
    reference=cleanup=None;challenge=0.;native_peak=zero_peak=ref_motion=proxy_motion=0.;first=first_proxy=None
    if corrected:
        rest_src,_=_arrays(high.data);rest_proxy,_=_arrays(proxy.data)
        coincident=np.all(rest_src[ids]==rest_proxy,axis=1)
    try:
        for m,_ in flags:
            m.show_viewport=False
        if corrected:reference,cleanup,challenge=_native_offset_oracle(context,settings,proxy,high)
        for frame in frames:
            scene.frame_set(frame)
            context.view_layer.update()
            dg=context.evaluated_depsgraph_get()
            h,p=_world_points(high,dg),_world_points(proxy,dg)
            if len(h)!=len(high.data.vertices) or len(p)!=len(ids):
                raise ValueError('Anchor proof: unexpected evaluated mesh topology.')
            if corrected:
                ref=_world_points(reference,dg);mm=1000.*float(scene.unit_settings.scale_length)
                if first is None:first=ref.copy();first_proxy=p.copy()
                proxy_motion=max(proxy_motion,float(np.linalg.norm(p-first_proxy,axis=1).max()*mm))
                ref_motion=max(ref_motion,float(np.linalg.norm(ref-first,axis=1).max()*mm))
                direct=float(np.linalg.norm(h[ids[coincident]]-p[coincident],axis=1).max()*mm) if coincident.any() else 0.
                native=float(np.linalg.norm(h-ref,axis=1).max()*mm)
                if not np.isfinite([native,direct]).all():raise ValueError("Nonfinite native visual witness.")
                zero_peak=max(zero_peak,direct);native_peak=max(native_peak,native);err=max(native,direct)
            else:err=float(np.linalg.norm(h[ids]-p,axis=1).max())*1000.*float(scene.unit_settings.scale_length)
            if not np.isfinite(err): raise ValueError('Nonfinite visual anchor error.')
            if err>peak: peak,worst=err,frame
    finally:
        if cleanup:cleanup()
        for m,flag in flags:
            m.show_viewport=flag
        scene.frame_set(fr,subframe=sf)
        context.view_layer.update()
    report={'ok':peak<=.01,'tolerance_mm':.01,'max_mm':peak,'worst_frame':worst,
            'frames_checked':frames,'anchors':len(ids)}
    if corrected:report.update(native_high_vertices=len(high.data.vertices),coincident_anchors=int(coincident.sum()),
                               native_max_error_mm=native_peak,coincident_max_error_mm=zero_peak,
                               native_visual_motion_mm=ref_motion,proxy_motion_mm=proxy_motion,
                               visual_to_proxy_motion_ratio=ref_motion/proxy_motion if proxy_motion>0 else None,
                               translation_challenge_4mm_error_mm=challenge,
                               scope='clean native SurfaceDeform replay + 4 mm rigid-translation challenge + exactly coincident physical anchors; not a dynamic visual clearance certificate')
    return report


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


class _PlaybackStepContext:
    """Per-step shared evaluation cache for unified playback verification.

    Holds evaluated world points, transforms, and at most one temporary body BVH
    for the current playback step so midpoint BVHs are never retained across steps.
    """

    def __init__(self, session, k, t, dg):
        self._session = session
        self.k = k
        self.t = t
        self.dg = dg
        self._world_points = {}
        self._matrix_world = {}
        self._body_bvh = None

    def get_world_points(self, ob):
        key = id(ob)
        pts = self._world_points.get(key)
        if pts is None:
            from .cloth_proxy_effects import _world_points
            pts = _world_points(ob, True, self.dg)
            self._world_points[key] = pts
        return pts

    def get_matrix_world(self, ob):
        key = id(ob)
        mat = self._matrix_world.get(key)
        if mat is None:
            mat = np.asarray(ob.evaluated_get(self.dg).matrix_world, dtype=float)
            self._matrix_world[key] = mat
        return mat

    def get_body_bvh(self):
        if self._body_bvh is None:
            from .cloth_proxy_effects import _skin_bvh
            session = self._session
            S = self.get_world_points(session.body)
            if (
                self.k % 2 == 0
                and (self.k // 2) in session.soft_body
                and np.array_equal(S, session.soft_body[self.k // 2])
            ):
                tree = session.get_sample_body_bvh(self.k // 2)
            else:
                tree = _skin_bvh(S, session.skin_faces, faces_list=session.skin_faces_list)
            self._body_bvh = (S, tree)
        return self._body_bvh


class FollowerBakeSession:
    """Unified multi-follower timeline sampler, shared body BVH cache, and playback verifier."""

    def __init__(
        self,
        context,
        scene,
        high,
        body,
        frame_start,
        frame_end,
        *,
        subsamples=4,
        ring_objects=(),
        tie_objects=(),
        anchored_tie_objects=(),
        anchor_ref_objects=(),
    ):
        self.context = context
        self.scene = scene
        self.high = high
        self.body = body
        self.frame_start = int(frame_start)
        self.frame_end = int(frame_end)
        self.subsamples = int(subsamples)
        self.n = 1 + (self.frame_end - self.frame_start) * self.subsamples
        self.ring_objects = list(ring_objects)
        self.tie_objects = list(tie_objects)
        self.anchored_tie_objects = list(anchored_tie_objects)
        # Deduplicate anchor_ref_objects while preserving order.
        seen_refs = set()
        self.anchor_ref_objects = []
        for ob in anchor_ref_objects:
            if id(ob) not in seen_refs:
                seen_refs.add(id(ob))
                self.anchor_ref_objects.append(ob)
        self._ring_ids = {id(ob) for ob in self.ring_objects}
        self._shells = {}
        self._body_mods = []
        self._entered = False

        self.has_kinematic_body = False
        self.rest_high = None
        self.rest_body = None
        self.high_conn = None
        self.skin_faces = None
        self.skin_faces_list = None
        self.skin_conn = None

        self.high_points = {}
        self.soft_body = {}
        self.kinematic_body = {}
        self._rest_points = {}
        self._obj_matrix_world = {id(ob): {} for ob in self.ring_objects + self.anchored_tie_objects}
        self._obj_armed = {id(ob): {} for ob in self.anchored_tie_objects}
        self._anchor_points = {}
        self._solved_world_points = {}
        self._rest_body_bvh = None
        self._sample_body_bvhs = {}
        self._verifiers = []

    def _seek(self, t):
        whole = int(np.floor(t))
        self.scene.frame_set(whole, subframe=float(t - whole))
        self.context.view_layer.update()
        return self.context.evaluated_depsgraph_get()

    def __enter__(self):
        from .cloth_proxy_effects import _mesh_connectivity, _triangles

        # Collect SOLIDIFY / WEIGHTED_NORMAL modifiers on high and anchor references.
        shell_targets = []
        if self.ring_objects or any(ob == self.high for ob in self.anchor_ref_objects):
            shell_targets.append(self.high)
        shell_targets.extend(self.anchor_ref_objects)
        for ob in shell_targets:
            for m in ob.modifiers:
                if m.type in {'SOLIDIFY', 'WEIGHTED_NORMAL'}:
                    key = m.as_pointer() if hasattr(m, 'as_pointer') else id(m)
                    if key not in self._shells:
                        self._shells[key] = (m, bool(m.show_viewport))

        # Collect body soft-body cache modifiers when ties require kinematic body BA(t).
        if self.body is not None and self.tie_objects:
            has_legacy_ties = len(self.tie_objects) > len(self.anchored_tie_objects)
            if has_legacy_ties:
                bmods = [
                    m for m in self.body.modifiers
                    if m.type == 'MESH_CACHE' and m.name.startswith('NeDO_')
                ]
            else:
                bmods = [
                    m for m in self.body.modifiers
                    if m.type == 'MESH_CACHE' and m.name.startswith('NeDO_SoftBody')
                    and m.show_viewport and m.show_render
                ]
            self._body_mods = [(m, bool(m.show_viewport), bool(m.show_render)) for m in bmods]

        for m, _ in self._shells.values():
            m.show_viewport = False

        self.high_conn = _mesh_connectivity(self.high.data)
        if self.body is not None:
            self.skin_faces = _triangles(self.body.data)
            self.skin_faces_list = self.skin_faces.tolist()
            self.skin_conn = _mesh_connectivity(self.body.data)

        self._entered = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for m, vp in self._shells.values():
            m.show_viewport = vp
        for m, vp, sr in self._body_mods:
            m.show_viewport = vp
            m.show_render = sr
        self._sample_body_bvhs.clear()
        self._rest_body_bvh = None
        self.soft_body.clear()
        self.kinematic_body.clear()
        self.high_points.clear()
        self._anchor_points.clear()
        self._solved_world_points.clear()
        self._obj_armed.clear()
        self._obj_matrix_world.clear()
        self._rest_points.clear()
        self._verifiers.clear()
        self._entered = False
        return False

    def sample_timeline(self):
        from .cloth_proxy_effects import _mesh_connectivity, _world_points

        needs_high = bool(self.ring_objects) or any(ob == self.high for ob in self.anchor_ref_objects)
        need_subsamples = bool(self.ring_objects or self.anchored_tie_objects)
        if need_subsamples:
            sample_indices = range(self.n)
        else:
            sample_indices = range(0, self.n, self.subsamples)

        # Pass 1: single-pass kinematic body BA(t) with body soft cache disabled once (2 toggles total).
        if self.body is not None and self.tie_objects and self._body_mods:
            has_legacy_ties = len(self.tie_objects) > len(self.anchored_tie_objects)
            kin_indices = range(self.n) if self.anchored_tie_objects else range(0, self.n, self.subsamples)
            for m, _, _ in self._body_mods:
                m.show_viewport = False
                if has_legacy_ties:
                    m.show_render = False
            try:
                for k in kin_indices:
                    t = self.frame_start + k / self.subsamples
                    dg = self._seek(t)
                    self.kinematic_body[k] = _world_points(self.body, True, dg)
            finally:
                for m, vp, sr in self._body_mods:
                    m.show_viewport = vp
                    if has_legacy_ties:
                        m.show_render = sr
            self.has_kinematic_body = True

        # Pre-allocate external anchor_points dicts (excluding high and same-batch rings).
        ext_anchor_objs = [
            ob for ob in self.anchor_ref_objects
            if ob != self.high and id(ob) not in self._ring_ids
        ]
        for ob in ext_anchor_objs:
            self._anchor_points[id(ob)] = {}

        # Pass 2: single-pass main sampling with soft body enabled and shells disabled.
        for k in sample_indices:
            t = self.frame_start + k / self.subsamples
            dg = self._seek(t)
            if k == 0:
                self.rest_high = _world_points(self.high)
                if self.body is not None:
                    self.rest_body = _world_points(self.body)
                for ob in self.ring_objects + self.tie_objects + self.anchor_ref_objects:
                    key = id(ob)
                    if key not in self._rest_points:
                        self._rest_points[key] = _world_points(ob)
            if needs_high:
                B = _world_points(self.high, True, dg)
                if self.ring_objects:
                    if B.shape != self.rest_high.shape or not all(
                        np.array_equal(a, b)
                        for a, b in zip(self.high_conn, _mesh_connectivity(self.high.evaluated_get(dg).data))
                    ):
                        raise ValueError(f"Frame {t}: High driving surface topology changed.")
                self.high_points[k] = B
            if self.body is not None:
                if self.ring_objects:
                    real_body = self.body.evaluated_get(dg)
                    if not all(
                        np.array_equal(a, b)
                        for a, b in zip(self.skin_conn, _mesh_connectivity(real_body.data))
                    ):
                        raise ValueError(f"Frame {t}: Body topology changed; cannot verify skin penetration.")
                self.soft_body[k] = _world_points(self.body, True, dg)
            for ob in self.ring_objects:
                self._obj_matrix_world[id(ob)][k] = np.asarray(ob.evaluated_get(dg).matrix_world, dtype=float)
            for ob in self.anchored_tie_objects:
                self._obj_armed[id(ob)][k] = _world_points(ob, True, dg)
                self._obj_matrix_world[id(ob)][k] = np.asarray(ob.evaluated_get(dg).matrix_world, dtype=float)
            for ob in ext_anchor_objs:
                self._anchor_points[id(ob)][k] = _world_points(ob, True, dg)

    def get_rest_points(self, ob):
        key = id(ob)
        pts = self._rest_points.get(key)
        if pts is None:
            from .cloth_proxy_effects import _world_points
            pts = _world_points(ob)
            self._rest_points[key] = pts
        return pts

    def get_rest_body_bvh(self):
        if self._rest_body_bvh is None:
            if (
                0 in self._sample_body_bvhs
                and 0 in self.soft_body
                and self.rest_body is not None
                and np.array_equal(self.soft_body[0], self.rest_body)
            ):
                self._rest_body_bvh = self._sample_body_bvhs[0]
            else:
                from .cloth_proxy_effects import _skin_bvh
                self._rest_body_bvh = _skin_bvh(
                    self.rest_body, self.skin_faces, faces_list=self.skin_faces_list
                )
        return self._rest_body_bvh

    def get_sample_body_bvh(self, k):
        tree = self._sample_body_bvhs.get(k)
        if tree is None:
            S = self.soft_body[k]
            if (
                k == 0
                and self._rest_body_bvh is not None
                and self.rest_body is not None
                and np.array_equal(S, self.rest_body)
            ):
                tree = self._rest_body_bvh
            else:
                from .cloth_proxy_effects import _skin_bvh
                tree = _skin_bvh(S, self.skin_faces, faces_list=self.skin_faces_list)
            self._sample_body_bvhs[k] = tree
        return tree

    def get_matrix_world(self, ob, k):
        return self._obj_matrix_world[id(ob)][k]

    def get_armed_points(self, ob, k):
        return self._obj_armed[id(ob)][k]

    def set_solved_world_points(self, ob, frames_list):
        self._solved_world_points[id(ob)] = frames_list

    def get_anchor_points(self, ob, k):
        if ob == self.high:
            return self.high_points[k]
        key = id(ob)
        if key in self._solved_world_points:
            return self._solved_world_points[key][k]
        return self._anchor_points[key][k]

    def register_playback_verifier(self, verify_step_fn, finalize_fn):
        self._verifiers.append((verify_step_fn, finalize_fn))

    def verify_playback(self):
        if not self._verifiers:
            return
        for k in range(2 * self.n - 1):
            t = self.frame_start + k / (2.0 * self.subsamples)
            dg = self._seek(t)
            step_ctx = _PlaybackStepContext(self, k, t, dg)
            for verify_step_fn, _ in self._verifiers:
                verify_step_fn(k, t, dg, step_ctx=step_ctx)
        for _, finalize_fn in self._verifiers:
            finalize_fn()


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
            if rings or ties:
                if ties and not any(m.type=='MESH_CACHE' and 'SoftBody' in m.name and m.show_viewport for m in body.modifiers):
                    raise ValueError(f'{body.name}: an enabled body soft cache is needed for tie following.')
                ring_objs = [trim_objects[name] for name in rings]
                tie_objs = [trim_objects[name] for name in ties]
                anchored_tie_objs = [trim_objects[name] for name in ties if name in anchor_refs]
                ref_objs = [row['object'] for rows in anchor_refs.values() for row in rows]
                staged_outputs = []
                with FollowerBakeSession(
                    context, scene, high, body, start, end,
                    ring_objects=ring_objs,
                    tie_objects=tie_objs,
                    anchored_tie_objects=anchored_tie_objs,
                    anchor_ref_objects=ref_objs,
                ) as bake_session:
                    bake_session.sample_timeline()
                    for name in rings:
                        from .cloth_proxy_effects import bake_ring_pc2
                        ob=trim_objects[name]
                        _record_arms(proxy,new,ob)
                        rec=bake_ring_pc2(context,settings,high,ob,owner=owner,body=body,session=bake_session)
                        _owned_mod(new,proxy,ob,ob.modifiers[rec['modifier']],file=rec['file'])
                        staged_outputs.append((name,'RING_PC2',rec))
                    for name in ties:
                        from .garment_transfer import attach_thin_follower_pc2
                        ob=trim_objects[name]
                        _record_arms(proxy,new,ob)
                        token=uuid4().hex
                        fp=resolve_visual_cache_root(settings)/'nedo_followers'/owner/(token+'.pc2')
                        modname='NeDO_ThinFollower_Cache_'+owner[:8]+'_'+token[:6]
                        if ob.modifiers.get(modname) or fp.exists():
                            raise ValueError('Follower artifact naming collision.')
                        try:
                            info=attach_thin_follower_pc2(
                                scene,body,ob,fp,context=context,frame_start=start,
                                frame_end=end,mod_name=modname,session=bake_session,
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
                        staged_outputs.append((name,'SOFT_TIE_PC2',info))
                    bake_session.verify_playback()
                for name, method, rec in staged_outputs:
                    outputs.append(dict(object_name=name, method=method, **rec))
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

