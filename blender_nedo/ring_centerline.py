# SPDX-License-Identifier: Apache-2.0
"""Single-material-anchor, rigid cross-section transport for visual tube meshes.

World positions are row vectors (p_new = p_old @ R + t); unit_scale converts
one input coordinate unit to metres. Neither solver positions nor prior-frame
positions enter centerline_targets, the independent material reference.
"""
from dataclasses import dataclass
import numpy as np


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-30)


def _rigid(h):
    u, s, vt = np.linalg.svd(h)
    u[..., :, -1] *= np.where(np.linalg.det(u @ vt) < 0., -1., 1.)[..., None]
    return u @ vt, s


def _bary(T, c):
    """Clamped Euclidean closest point of each center to its chosen triangle."""
    e, f = T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]
    q = c-T[:, 0]
    dot = lambda a,b: np.einsum('ij,ij->i', a,b)
    ee, ef, ff, qe, qf = dot(e,e),dot(e,f),dot(f,f),dot(q,e),dot(q,f)
    det = ee*ff-ef*ef
    if np.any(det <= np.maximum(1e-30, 1e-14*ee*ff)):
        raise ValueError("Degenerate center anchor triangle.")
    b, v = (ff*qe-ef*qf)/det, (ee*qf-ef*qe)/det
    w = np.stack((1.-b-v,b,v), axis=1)
    options = [w]
    for i,j in ((0,1),(1,2),(2,0)):
        d=T[:,j]-T[:,i]
        t=np.clip(dot(c-T[:,i],d)/dot(d,d),0.,1.)
        w1=np.zeros_like(w); w1[:,i]=1.-t; w1[:,j]=t
        options.append(w1)
    W=np.stack(options,axis=1)
    pts=np.einsum('nki,nij->nkj',W,T)
    dist=np.sum((pts-c[:,None])**2,axis=2)
    dist[:,0]=np.where(np.min(w,axis=1)<0.,np.inf,dist[:,0])
    return W[np.arange(len(c)),np.argmin(dist,axis=1)]


def _neighbors(n, edges):
    adj=[[] for _ in range(n)]
    for i,j in edges:
        adj[i].append(j); adj[j].append(i)
    if any(len(s) not in (1,2) for s in adj):
        raise ValueError("Tube center graph must contain only paths or cycles.")
    prev=np.arange(n); nxt=prev.copy(); visited=set()
    for start in sorted(range(n),key=lambda i:(len(adj[i]),i)):
        if start in visited: continue
        i=start; p=-1
        while i not in visited:
            visited.add(i)
            choices=[j for j in adj[i] if j!=p]
            if not choices: break
            j=min(choices)
            nxt[i]=j; prev[j]=i
            p,i=i,j
    return prev,nxt


def _sat(A,B):
    """Best strict triangle separating-axis gap (disjoint walls only)."""
    e=np.roll(A,-1,axis=1)-A; f=np.roll(B,-1,axis=1)-B
    axis=np.concatenate((np.cross(e[:,0],e[:,1])[:,None],
                         np.cross(f[:,0],f[:,1])[:,None],
                         np.cross(e[:,:,None],f[:,None,:]).reshape(-1,9,3)),axis=1)
    length=np.linalg.norm(axis,axis=2)
    axis/=np.maximum(length[:,:,None],1e-30)
    origin=(A.mean(1)+B.mean(1))*.5
    sa=np.einsum("nac,nic->nai",axis,A-origin[:,None])
    sb=np.einsum("nac,nic->nai",axis,B-origin[:,None])
    plus=sb.min(2)-sa.max(2); minus=sa.min(2)-sb.max(2)
    plus[length<1e-18]=-np.inf; minus[length<1e-18]=-np.inf
    k=np.maximum(plus,minus).argmax(1); ix=np.arange(len(A))
    return np.maximum(plus[ix,k],minus[ix,k]),axis[ix,k]*np.where(plus[ix,k]>minus[ix,k],1.,-1.)[:,None]


def _minnorm(A,b):
    """Small minimum-norm halfspace solve in micrometres, no SciPy."""
    x=np.zeros(A.shape[1]); active=[]; tol=1e-7
    for _ in range(200):
        v=b-A@x; j=int(v.argmax())
        if v[j]<tol: return x
        if j in active: break
        active.append(j)
        for _ in range(80):
            G=A[active]; lam=np.linalg.lstsq(G@G.T,b[active],rcond=1e-12)[0]
            if len(lam) and lam.min() < -tol:
                active.pop(int(lam.argmin()))
            else:
                x=G.T@lam
                break
    # Dependent active normals: coordinate ascent on the nonnegative dual.
    x=np.zeros_like(x); lam=np.zeros(len(A)); rr=np.einsum("ij,ij->i",A,A)
    for _ in range(3000):
        for k in range(len(A)):
            if rr[k]>1e-20:
                delta=max(-lam[k],(b[k]-A[k]@x)/rr[k])
                lam[k]+=delta; x+=delta*A[k]
        if (b-A@x).max()<tol: return x
    raise ValueError("Unable to certify the local elbow-clearance constraints.")


def _rotvec_row(w):
    theta=np.linalg.norm(w,axis=1)
    x,y,z=_unit(w).T
    K=np.zeros((len(w),3,3)); K[:,0,1]=z; K[:,1,0]=-z; K[:,1,2]=x; K[:,2,1]=-x
    K[:,2,0]=y; K[:,0,2]=-y
    return np.eye(3)+K*np.sin(theta)[:,None,None]+(K@K)*(1.-np.cos(theta))[:,None,None]


def _elbow_clearance(X,TF,rings,iv,C,groups,scale):
    """Static material template: sub-ulp gaps must survive PC2 rounding.

    Only in a tight elbow, disjoint rest walls with gaps under 50 micrometres
    enter the solve. Existing intersections are not reclassified as clear.
    The measured centerline attachment reference always remains the original.
    """
    shift=np.zeros_like(C); local=np.tile(np.eye(3),(len(C),1,1))
    P=X*scale; cen=C*scale; radius=np.max(np.linalg.norm(P[rings]-cen[:,None],axis=2),axis=1)
    rids=iv[TF]; codes=groups[rids]
    for group in np.flatnonzero(np.bincount(groups)>1):
        ids=np.flatnonzero((codes==group).all(1)); faces=TF[ids]; tri=P[faces]
        if len(ids)<2: continue
        lo=tri.min(1); hi=tri.max(1); sort=np.argsort(lo[:,0],kind="stable")
        aa=[]; bb=[]; search=50.e-6
        # X-sweep with exact AABB comparisons; no triangle-overlap broadphase
        # that can incorrectly discard almost-touching walls in float32.
        for h,i in enumerate(sort):
            j=sort[h+1:np.searchsorted(lo[sort,0],hi[i,0]+search,side="right")]
            if not len(j): continue
            ok=((lo[j]<=hi[i]+search)&(lo[i]<=hi[j]+search)).all(1)
            ok &= ~(iv[faces[i]][None,:,None]==iv[faces[j]][:,None,:]).any((1,2))
            j=j[ok]
            aa.extend([int(i)]*len(j)); bb.extend(j.tolist())
        if not aa: continue
        a=np.asarray(aa); b=np.asarray(bb); gap,axes=_sat(tri[a],tri[b])
        keep=(gap>0.)&(gap<search)
        if not np.any(keep&(gap<1.e-6)): continue
        fa=faces[a[keep]]; fb=faces[b[keep]]; axes=axes[keep]
        rid=np.unique(iv[np.concatenate((fa,fb),axis=1)])
        rows=[]; rhs=[]
        for ta,tb,norm in zip(fa,fb,axes):
            for vi in ta:
                for vj in tb:
                    g=(P[vj]-P[vi])@norm*1.e6
                    if .45-g < -200.: continue
                    row=np.zeros((len(rid),6))
                    for vertex,sgn in ((vi,-1.),(vj,1.)):
                        ring=iv[vertex]; q=np.searchsorted(rid,ring)
                        row[q,:3]+=sgn*norm
                        row[q,3:]+=sgn*np.cross((P[vertex]-cen[ring])/radius[ring],norm)
                    rows.append(row.ravel()); rhs.append(.45-g)
        x=_minnorm(np.array(rows),np.array(rhs)).reshape(-1,6)*1.e-6
        if np.max(np.linalg.norm(x,axis=1))>50.e-6:
            raise ValueError("Required elbow clearance exceeds the 50-micrometre rigid-motion budget.")
        rot=_rotvec_row(x[:,3:]/radius[rid,None])
        Z=P.copy(); Z[rings[rid]]=cen[rid,None]+x[:,:3][:,None]+np.einsum(
            "nki,nij->nkj",P[rings[rid]]-cen[rid,None],rot)
        actual,_=_sat(Z[fa],Z[fb])
        if np.any(actual<.3e-6):
            raise ValueError("Elbow wall clearance is not stable after the exact rigid update.")
        shift[rid]=x[:,:3]/scale; local[rid]=rot
    return shift,local


def _elbow_groups(C,p,n,radius):
    groups=np.arange(len(C)); id0=np.arange(len(C))
    step0=C-C[p]; step1=C[n]-C
    turn=np.linalg.norm(_unit(step0)-_unit(step1),axis=1)
    ds=(np.linalg.norm(step0,axis=1)+np.linalg.norm(step1,axis=1))*.5
    tight=(p!=id0)&(n!=id0)&(radius*turn>=ds)
    for seed in np.flatnonzero(tight):
        left=right=int(seed); vv={left}
        # Include one radius' worth of neighboring walls and the end segment.
        for _ in range(1+min(len(C),int(np.ceil(radius[seed]/max(ds[seed],1e-20))))):
            left=p[left]; right=n[right]; vv.update((left,right))
        g=np.unique(groups[list(vv)]); groups[np.isin(groups,g)]=g.min()
    _,groups=np.unique(groups,return_inverse=True)
    return groups


@dataclass
class CenterlineBind:
    X: np.ndarray
    rings: np.ndarray
    C: np.ndarray
    radial: np.ndarray
    edges: np.ndarray
    iv: np.ndarray
    a: np.ndarray
    b: np.ndarray
    u: np.ndarray
    v: np.ndarray
    length: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    prev: np.ndarray
    nxt: np.ndarray
    face_ids: np.ndarray
    anchor_tri: np.ndarray
    bary: np.ndarray
    offset: np.ndarray
    patch_ids: np.ndarray
    patch_weights: np.ndarray
    patch_local: np.ndarray
    scale: float
    elbow_groups: np.ndarray
    elbow_shift: np.ndarray
    elbow_rotation: np.ndarray


def bind_centerline(A, faces, X, rings, edges, face_ids, *, unit_scale=1., blocked_edges=(), trim_faces=None):
    """Bind once. face_ids indexes the triangles nearest the rest ring centers.

    Orientation patch: two edge-adjacent rings of high triangles, excluding
    barriers and folds over 55 degrees (also relative to the seed normal).
    No proximity search or cross-sheet rebinding occurs during animation.
    """
    A=np.asarray(A,dtype=float); X=np.asarray(X,dtype=float)
    F=np.asarray(faces,dtype=np.intp); R=np.asarray(rings,dtype=np.intp)
    E=np.asarray(edges,dtype=np.intp); ids=np.asarray(face_ids,dtype=np.intp)
    if (A.ndim!=2 or A.shape[1]!=3 or X.ndim!=2 or X.shape[1]!=3 or
        not np.isfinite(A).all() or not np.isfinite(X).all() or not np.isfinite(unit_scale) or unit_scale<=0 or
        F.ndim!=2 or F.shape[1]!=3 or np.any(F<0) or np.any(F>=len(A)) or
        R.ndim!=2 or R.shape[1]<3 or not np.array_equal(np.sort(R.ravel()),np.arange(len(X))) or
        E.ndim!=2 or E.shape[1]!=2 or np.any(E<0) or np.any(E>=len(X)) or
        ids.shape!=(len(R),) or np.any(ids<0) or np.any(ids>=len(F))):
        raise ValueError("Invalid material or ring topology.")
    if len(R)<2 or not len(E) or len(np.unique(np.sort(E,axis=1),axis=0))!=len(E):
        raise ValueError("Empty or duplicate tube connections.")
    C=X[R].mean(1); T=F[ids]; bary=_bary(A[T],C); foot=np.einsum('ni,nij->nj',bary,A[T])
    norm=_unit(np.cross(A[F[:,1]]-A[F[:,0]],A[F[:,2]]-A[F[:,0]]))
    incidence={}; blocked={tuple(sorted((int(i),int(j)))) for i,j in blocked_edges}
    for k,(a,b,c) in enumerate(F.tolist()):
        for i,j in ((a,b),(b,c),(c,a)):
            e=(min(i,j),max(i,j))
            incidence.setdefault(e,[]).append(k)
    adj=[[] for _ in F]; threshold=np.cos(np.deg2rad(55.))
    for edge, ii in incidence.items():
        if len(ii)==2 and edge not in blocked:
            i,j=ii
            if np.dot(norm[i],norm[j])>=threshold:
                adj[i].append(j); adj[j].append(i)
    patches={}
    for root in np.unique(ids):
        seen={root}; frontier=seen
        for _ in range(2):
            frontier={j for i in frontier for j in adj[i] if j not in seen and np.dot(norm[root],norm[j])>=threshold}
            seen.update(frontier)
        patches[root]=np.unique(F[sorted(seen)].ravel())
    width=max(map(len,patches.values()))
    P=np.empty((len(R),width),np.intp); W=np.zeros(P.shape,dtype=float)
    for k,root in enumerate(ids):
        ix=patches[root]; d=np.sum((A[ix]-foot[k])**2,axis=1)
        h=max(np.median(d),1e-24)
        w=1./(1.+d/h)**2
        P[k]=ix[0]; P[k,:len(ix)]=ix; W[k,:len(ix)]=w/w.sum()
    PA=A[P]; PA=PA-np.einsum('ni,nij->nj',W,PA)[:,None]
    iv=np.empty(len(X),dtype=np.intp); iv[R]=np.arange(len(R))[:,None]
    u,v=E[iv[E[:,0]]!=iv[E[:,1]]].T
    if not len(u):
        raise ValueError("No axial connections.")
    endpoint=np.concatenate((np.column_stack((u,iv[v])),np.column_stack((v,iv[u]))))
    if len(np.unique(endpoint,axis=0))!=len(endpoint):
        raise ValueError("Axial edges must match both ring endpoints one-to-one.")
    a,b=iv[u],iv[v]
    links,counts=np.unique(np.sort(np.stack((a,b),axis=1),axis=1),axis=0,return_counts=True)
    if np.any(counts!=R.shape[1]):
        raise ValueError("Missing axial counterparts.")
    prev,nxt=_neighbors(len(R),links)
    same=E[iv[E[:,0]]==iv[E[:,1]]]
    if np.any(np.bincount(same.ravel(),minlength=len(X))!=2) or np.any(same[:,0]==same[:,1]):
        raise ValueError("Incomplete circumferential rings.")
    # A mislabeled section may contain disjoint degree-two cycles.
    circ=[[] for _ in X]
    for x,y in same.tolist():
        circ[x].append(y); circ[y].append(x)
    for section in R:
        stack=[int(section[0])]; seen=set(stack)
        while stack:
            for k in circ[stack.pop()]:
                if k not in seen:
                    seen.add(k); stack.append(k)
        if len(seen)!=len(section):
            raise ValueError("Disconnected cross-section.")
    if np.any(np.linalg.norm(X[same[:,0]]-X[same[:,1]],axis=1)*unit_scale<=1e-12):
        raise ValueError("Degenerate circumferential edge.")
    length=np.linalg.norm(X[v]-X[u],axis=1); short=length*unit_scale<=.001
    if np.any(length*unit_scale<=1e-12):
        raise ValueError("Degenerate axial edge.")
    groups=_elbow_groups(C,prev,nxt,np.max(np.linalg.norm(X[R]-C[:,None],axis=2),axis=1))
    shift=np.zeros_like(C); local=np.tile(np.eye(3),(len(C),1,1))
    if trim_faces is not None:
        TF=np.asarray(trim_faces,dtype=np.intp)
        if TF.ndim!=2 or TF.shape[1]!=3 or np.any(TF<0) or np.any(TF>=len(X)):
            raise ValueError("Invalid tube triangle indices for elbow clearance.")
        shift,local=_elbow_clearance(X,TF,R,iv,C,groups,float(unit_scale))
    return CenterlineBind(X,R,C,X[R]-C[:,None],E,iv,a,b,u,v,length,np.where(short,.8,.5),
                          np.where(short,1.25,2.),prev,nxt,ids,T,bary,C-foot,P,W,PA,float(unit_scale),groups,shift,local)


def _reference(bind,B):
    B=np.asarray(B,dtype=float)
    if B.ndim!=2 or B.shape[1]!=3 or not np.isfinite(B).all():
        raise ValueError("Invalid deformed high-surface sample.")
    P=B[bind.patch_ids]
    P=P-np.einsum('ni,nij->nj',bind.patch_weights,P)[:,None]
    H=np.einsum('nia,nib,ni->nab',bind.patch_local,P,bind.patch_weights)
    R,s=_rigid(H)
    if np.any(s[:,1]<=np.maximum(1e-28,s[:,0]*1e-10)):
        raise ValueError("Collapsed high-surface support.")
    return (np.einsum('ni,nij->nj',bind.bary,B[bind.anchor_tri])+
            np.einsum('ni,nij->nj',bind.offset,R)),R


def centerline_targets(bind,B):
    """Independent target: barycentric point + rigidly transported rest offset."""
    return _reference(bind,B)[0]


def _transport(source, target):
    """Shortest proper row rotation source -> target, including antipodes."""
    src=_unit(source); dst=_unit(target)
    h=np.cross(src,dst); c=np.clip((src*dst).sum(1),-1.,1.)
    ant=c < -1.+1e-8
    x,y,z=h.T; K=np.zeros((len(h),3,3))
    K[:,0,1]=z; K[:,1,0]=-z; K[:,1,2]=x; K[:,2,1]=-x; K[:,2,0]=y; K[:,0,2]=-y
    R=np.eye(3)+K+K@K/np.maximum(1.+c,1.e-16)[:,None,None]
    if ant.any():
        # Deterministic half-turn; tangent reversals are checked independently.
        t=src[ant]; j=np.argmin(np.abs(t),axis=1); w=_unit(np.cross(t,np.eye(3)[j]))
        R[ant]=2.*w[:,:,None]*w[:,None,:]-np.eye(3)
    return R


def _xyz(bind,C,R):
    Y=np.empty_like(bind.X)
    Y[bind.rings]=np.einsum('nki,nij->nkj',bind.radial,R)+C[:,None]
    return Y


def solve_centerline(bind,B,*,previous=None,body_correction=None):
    """Return world coordinates. This is a candidate, not a quality verdict.

    Optional previous is the preceding sampled world-space tube. Optional
    body_correction(Y) returns one world displacement per ring from a real
    body-surface query, or zeros if clear. It never changes material targets.
    """
    Cmat,R=_reference(bind,B); C=Cmat.copy(); p,n=bind.prev,bind.nxt
    previous_edge=None
    if previous is not None:
        last=np.asarray(previous,dtype=float)
        if last.shape!=bind.X.shape or not np.isfinite(last).all():
            raise ValueError("Invalid preceding centerline sample.")
        last=last[bind.rings]; lc=last.mean(1)
        old=_rigid(np.einsum('nki,nkj->nij',bind.radial,last-lc[:,None]))[0]
        # Quotient out whole-object motion, so a genuinely rigid rotating driver
        # is reproduced without lag. Damp only unresolved local spins above 60°.
        world=_rigid(np.sum(old.transpose(0,2,1)@R,axis=0))[0]
        pred=old@world; tr=np.einsum('nij,nij->n',pred,R)
        w=np.clip((.5-.5*(tr-1.))*.35,0.,.35)
        R=_rigid((1.-w[:,None,None])*R+w[:,None,None]*pred)[0]
        # Rigid driver motion is reproduced at its actual sampled angle. A
        # large exact rigid spin should be subdivided by the sampling layer,
        # not deformed to fake a linearly interpolable pose.
        drift=(lc-lc.mean(0))@world-(Cmat-Cmat.mean(0))
        if (np.max(np.linalg.norm(drift,axis=1))*bind.scale>1.e-8 or np.min(tr)<3.-1.e-8):
            prev_flat=np.asarray(previous,dtype=float)
            previous_edge=prev_flat[bind.v]-prev_flat[bind.u]
    # Smooth absolute material rotations, not positions, so rest corners survive.
    for _ in range(3):
        R=_rigid(2.*R+R[p]+R[n])[0]
    d0=bind.C-bind.C[p]; d1=bind.C-bind.C[n]
    v0=np.einsum('ni,nij->nj',d0,(R+R[p])*.5); v1=np.einsum('ni,nij->nj',d1,(R+R[n])*.5)
    # Screened centerline regularization around authentic material targets.
    for _ in range(8):
        C=(Cmat*2.+C[p]+v0+C[n]+v1)*.25
    # Parallel-transport the material frame toward the deformed center tangent.
    # Regularize changes in tangent rather than aligning to an absolute up axis.
    # Half-weighting preserves material twist on steeply folded driver patches.
    t0=_unit(bind.C[n]-bind.C[p]); t1=_unit(C[n]-C[p])
    predicted=np.einsum('ni,nij->nj',t0,R)
    middle=_unit(3.*predicted+t1)
    R=R@_transport(predicted,middle)
    # Each neighboring pair seeks a common proper transported rest connection.
    # Limit the *vector* error, not just its length, to inhibit axial inversion.
    i=np.arange(len(C)); j=n.copy(); active=(i!=j); i=i[active]; j=j[active]
    lookup={tuple(sorted((int(k),int(l)))):q for q,(k,l) in enumerate(zip(i,j))}
    edge_ix=np.array([lookup[tuple(sorted((int(k),int(l))))] for k,l in zip(bind.a,bind.b)],dtype=int)
    bound=np.full(len(i),np.inf)
    np.minimum.at(bound,edge_ix,(1.-bind.lower-.015)*bind.length)
    radius=np.max(np.linalg.norm(bind.radial,axis=2),axis=1)
    # Angular continuity is especially important on inside bends with tiny
    # axial edges. Bound variation using each cross-section's real radius.
    for _ in range(45):
        angle=np.linalg.norm(R[i]-R[j],axis=(1,2))/np.sqrt(2)
        excess=np.maximum(0.,1.-(.58*bound)/np.maximum(angle*np.maximum(radius[i],radius[j]),1e-30))
        if excess.max()<1.e-4: break
        d=(R[j]-R[i])*(.48*excess[:,None,None])
        tmp=R.copy(); np.add.at(tmp,i,d); np.add.at(tmp,j,-d)
        R=_rigid(tmp)[0]
    # A rest elbow tighter than the pipe radius is a swept-volume singularity:
    # motion of individual sections can change which portions intersect. Carry
    # the elbow's finite footprint by one common SE(3), not a chain of twists.
    groups=bind.elbow_groups
    for g in np.flatnonzero(np.bincount(groups)>1):
        ii=np.flatnonzero(groups==g)
        P=bind.X[bind.rings[ii]].reshape(-1,3)
        V=(np.einsum('nki,nij->nkj',bind.radial[ii],R[ii])+C[ii,None,:]).reshape(-1,3)
        r=_rigid((P-P.mean(0)).T@(V-V.mean(0)))[0]
        ref=bind.C[ii].mean(0)
        arm=(bind.C[ii]-ref)@r
        # Tight offset-curve elbows can have nearly tangential, sub-ulp wall
        # separation. Give their center spans a small physical clearance before
        # float32 PC2 serialization, never scale or cut a cross-section.
        margin=min(.0006, .000004/(bind.scale*max(1e-20,np.linalg.norm(arm,axis=1).max())))
        C[ii]=(1.+margin)*arm+C[ii].mean(0)+bind.elbow_shift[ii]@r
        R[ii]=bind.elbow_rotation[ii]@r
    Y0=_xyz(bind,np.zeros_like(C),R)
    a,b=bind.a,bind.b; oa,ob=Y0[bind.u],Y0[bind.v]
    dr=np.einsum('ni,nij->nj',bind.X[bind.v]-bind.X[bind.u],_rigid(R[i]+R[j])[0][edge_ix])
    direction=_unit(dr); lmin=(bind.lower+.01)*bind.length; lmax=(bind.upper-.015)*bind.length
    # Project the most violated constraint per adjacent section pair (not per
    # center). Positive material-axis projection prevents a flipped connection.
    order=np.argsort(edge_ix,kind='stable').reshape(-1,bind.rings.shape[1]); group=np.arange(len(i))
    for _contact_step in range(7):
        for _ in range(200):
            delta=C[b]-C[a]+ob-oa
            ll=np.linalg.norm(delta,axis=1); proj=np.sum(delta*direction,axis=1)
            lower=np.maximum(0.,lmin-proj); upper=np.maximum(0.,ll-lmax)
            dist=np.maximum(lower,upper)
            correction=np.where((lower>upper)[:,None],lower[:,None]*direction,
                                -upper[:,None]*delta/np.maximum(ll[:,None],1e-30))
            if previous_edge is not None:
                # A LINEAR PC2 trajectory linearly interpolates edge vectors,
                # not lengths. Its exact shortest length can lie between samples.
                de=delta-previous_edge
                mix=np.clip(-np.sum(previous_edge*de,axis=1)/
                            np.maximum(np.sum(de*de,axis=1),1e-30),0.,1.)
                near=previous_edge+mix[:,None]*de; mag=np.linalg.norm(near,axis=1)
                deficit=(bind.lower+.002)*bind.length-mag
                move=deficit/np.maximum(mix,.08)
                need=(mix>0.)&(move>dist)
                correction[need]=move[need,None]*_unit(near[need])
                dist=np.where(need,move,dist)
            chosen=order[group,np.argmax(dist[order],axis=1)]
            chosen=chosen[dist[chosen]*bind.scale>1.e-8]
            if not len(chosen): break
            du=chosen; vstep=.48*correction[du]
            dc=np.zeros_like(C); np.add.at(dc,groups[a[du]],-vstep); np.add.at(dc,groups[b[du]],vstep)
            C+=dc[groups]
        Y=_xyz(bind,C,R)
        if body_correction is None:
            return Y
        push=np.asarray(body_correction(Y),dtype=float)
        if push.shape!=C.shape or not np.isfinite(push).all():
            raise ValueError("Invalid body contact correction.")
        size=np.linalg.norm(push,axis=1)
        if not np.any(size>0.):
            return Y
        if np.max(size)*bind.scale>.00075:
            raise ValueError("Body clearance would require an excessive local displacement.")
        # Compact smooth footprint from real contacts. Keep the requested motion
        # at active sections; carry rigid elbows as units and rerun rod constraints.
        active=size>0.
        spread=push.copy()
        for _ in range(5):
            nxt=.40*(spread[p]+spread[n])
            spread=np.where(active[:,None],push,nxt)
        for g in np.flatnonzero(np.bincount(groups)>1):
            ii=np.flatnonzero(groups==g)
            spread[ii]=spread[ii[np.argmax(np.linalg.norm(spread[ii],axis=1))]]
        C+=spread
    raise ValueError("Body contact remains after bounded centerline projection.")
