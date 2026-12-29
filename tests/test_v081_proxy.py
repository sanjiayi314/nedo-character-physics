# SPDX-License-Identifier: Apache-2.0
"""Run without Blender. Constrained proxy topology and sparse anchor identity."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('nedo_proxy_pure',Path(__file__).parents[1]/'blender_nedo'/'cloth_proxy.py')
proxy=importlib.util.module_from_spec(spec)
spec.loader.exec_module(proxy)


def grid(n=16):
    xx,yy=np.meshgrid(np.arange(n),np.arange(n))
    x=np.column_stack((xx.ravel(),yy.ravel(),(.03*np.sin(xx/3)*np.cos(yy/4)).ravel()))
    t=[]
    for j in range(n-1):
        for i in range(n-1):
            a=j*n+i
            t.extend(((a,a+1,a+n+1),(a,a+n+1,a+n)))
    return x*.003,np.asarray(t,dtype=np.int32)


def test_endpoint_identity_corners_and_full_pin_one_rings():
    x,t=grid()
    p=np.zeros(len(x));p[[55,125,141]]=[.25,.5,1.]
    src,tri,_=proxy.proxy_subset(x,t,p,220,extra=[67])
    pins=np.flatnonzero(p);ring=set(t[np.isin(t,pins).any(axis=1)].ravel())
    boundary={j for j in range(len(x)) if j<16 or j>=240 or j%16 in (0,15)}
    assert ring|{0,15,240,255,67}<=set(src) and len(tri)==220
    assert boundary-set(src), "Eligible, straight non-pin boundary rows should simplify."
    kept={tuple(q) for q in src[tri].tolist()}
    assert all(tuple(q) in kept for q in t[np.isin(t,pins).any(axis=1)].tolist())
    proof=proxy.check_pin_identity(x,p,src,x[src],p[src])
    assert proof['source_pin_count']==proof['proxy_pin_count']==3
    assert proof['max_pin_rest_error_mm']==proof['max_pin_weight_error']==0.
    xy=x[src][tri][:,:,:2]
    ab=xy[:,1]-xy[:,0];ac=xy[:,2]-xy[:,0]
    assert np.all(ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0]>0)
    assert len(np.unique(np.sort(tri,axis=1),axis=0))==len(tri)
    assert np.array_equal(src,proxy.proxy_subset(x,t,p,220,extra=[67])[0])


@pytest.mark.parametrize('bad',['flatten','weight','move','duplicate'])
def test_false_pin_proofs_are_rejected(bad):
    x,t=grid();p=np.zeros(len(x));p[55]=.375
    ids,_,_=proxy.proxy_subset(x,t,p,220)
    w=p[ids].copy();y=x[ids].copy();k=np.flatnonzero(w)[0]
    if bad=='flatten': w[k]=0.
    if bad=='weight': w[k]=1.
    if bad=='move': y[k,1]+=.0002
    if bad=='duplicate': ids[0]=ids[k]
    with pytest.raises(ValueError):proxy.check_pin_identity(x,p,ids,y,w)


def test_rejected_new_chord_triggers_another_collapse_without_moving_rest_points():
    x,t=grid()
    p=np.zeros(len(x))
    src,raw,_=proxy.proxy_subset(x,t,p,220)
    originals={tuple(sorted(q)) for q in t.tolist()}
    forbidden=next(tuple(sorted(q)) for q in src[raw].tolist() if tuple(sorted(q)) not in originals)
    rejected=[]
    def accept(proposals):
        hit=any(tuple(sorted(q))==forbidden for q in proposals)
        if hit: rejected.append(forbidden)
        return not hit
    ids,tris,_=proxy.proxy_subset(x,t,p,220,face_accept=accept)
    assert rejected and len(tris)==220
    assert forbidden not in {tuple(sorted(q)) for q in ids[tris].tolist()}
    assert len(set(ids.tolist()))==len(ids)


def test_unreachable_target_does_not_relax_any_anchor():
    x,t=grid();pins=np.ones(len(x))
    with pytest.raises(ValueError,match='unreachable'):
        proxy.proxy_subset(x,t,pins,200)


def test_reject_inconsistent_winding_or_duplicate_triangles():
    x,t=grid();p=np.zeros(len(x))
    with pytest.raises(ValueError,match='uplicate'):
        proxy.proxy_subset(x,np.vstack((t,t[0])),p)
    t[1]=t[1,::-1]
    with pytest.raises(ValueError,match='winding'):
        proxy.proxy_subset(x,t,p)



def test_new_triangle_quality_and_true_physical_edge_limit():
    x,t=grid(23); w=np.zeros(len(x));w[147]=.375
    ids,tri,faces=proxy.proxy_subset(x,t,w,300)
    orig=t[faces]; out=ids[tri]; changed=(orig!=out).any(1)
    assert changed.any()
    def metrics(T):
        v=x[T]; edges=np.linalg.norm(v-np.roll(v,1,axis=1),axis=2)
        area2=np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)
        return 2*np.sqrt(3)*area2/(edges**2).sum(1),edges.max(1)**2/area2,edges.max(1),area2
    Q,AR,L,_=metrics(out);Q0,*_=metrics(orig);all_area2=metrics(t)[3]
    target_edge=np.sqrt(2*all_area2.sum()/(np.sqrt(3)*300))
    assert np.all(Q[changed]+1.e-10>=np.minimum(.15,.5*Q0[changed]))
    assert AR[changed].max()<=12. and L[changed].max()<=min(.025,4*target_edge)
    assert np.array_equal(x[ids],x[np.unique(out)])
    quality=proxy._proxy_quality(x,t,ids,tri,faces,w)
    assert quality['passed'] and quality['new']['over_15']==0


def test_long_chord_does_not_replace_a_curving_boundary_beyond_half_mm():
    n=25
    x,t=grid(n)
    angle=np.tile(np.linspace(-.9,.9,n),n)
    x[:,0]=.040*np.sin(angle); x[:,2]=.040*(1.-np.cos(angle))
    w=np.zeros(len(x))
    ids,tri,_=proxy.proxy_subset(x,t,w,250)
    e=np.sort(np.concatenate((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]])),axis=1)
    edges,ct=np.unique(e,axis=0,return_counts=True)
    boundary=ids[edges[ct==1]]
    tested=0
    for u,v in boundary:
        if u//n not in (0,n-1) or u//n!=v//n:continue
        u,v=sorted((u,v))
        d=x[v]-x[u]; delta=x[u:v+1]-x[u]
        miss=delta - np.clip(delta@d/(d@d),0,1)[:,None]*d
        assert np.linalg.norm(miss,axis=1).max()<.0005
        tested+=v-u>1
    assert tested>0


def test_original_pin_star_sliver_remains_visible_in_overall_verdict():
    # Frozen source triangle; the whole-mesh quality verdict must remain false.
    x=np.array([[0.,0,0],[.01,0,0],[.009,.0001,0]])
    t=np.array([[0,1,2]],dtype=np.int32);w=np.array([1.,0,0])
    ids,tri,fids=proxy.proxy_subset(x,t,w,1)
    q=proxy._proxy_quality(x,t,ids,tri,fids,w)
    assert not q['passed'] and q['inherited_locked']['over_15_source_face_ids']==[0]
    assert q['inherited_locked']['over_20']==1 and q['new']['faces']==0


def test_static_bvh_face_accept_rejects_intersecting_triangle_without_rebuilding_bvh():
    dp_spec=importlib.util.spec_from_file_location(
        'nedo_dp_pure_test',Path(__file__).parents[1]/'blender_nedo'/'deep_preflight.py'
    )
    dp=importlib.util.module_from_spec(dp_spec)
    dp_spec.loader.exec_module(dp)

    class CountingStaticBVH:
        from_polygons_calls=0

        def __init__(self,tris):
            self.tris=np.asarray(tris,dtype=np.float64)
            self.lo=self.tris.min(axis=1)
            self.hi=self.tris.max(axis=1)
            self.range_queries=0

        @classmethod
        def FromPolygons(cls,xyz,polys,all_triangles=True):
            cls.from_polygons_calls+=1
            pts=np.asarray(xyz,dtype=np.float64)
            idx=np.asarray(polys,dtype=np.int64)
            return cls(pts[idx])

        def find_nearest_range(self,co,distance):
            self.range_queries+=1
            c=np.asarray(co,dtype=np.float64)
            clamped=np.clip(c,self.lo,self.hi)
            d2=((clamped-c)**2).sum(axis=1)
            hits=np.flatnonzero(d2<=distance*distance)
            return [(None,None,int(i),float(np.sqrt(d2[i]))) for i in hits]

    # Build a curved cloth grid and run once without obstacles to find a new replacement triangle.
    x,t=grid(16)
    p=np.zeros(len(x))
    src0,tri0,_=proxy.proxy_subset(x,t,p,220)
    originals={tuple(sorted(q)) for q in t.tolist()}
    target_face=next(tuple(q) for q in src0[tri0].tolist() if tuple(sorted(q)) not in originals)
    # Place a small vertical obstacle triangle piercing the centroid of `target_face`,
    # shifted slightly so it does not intersect any original source triangle.
    tri_pts=x[list(target_face)]
    center=tri_pts.mean(axis=0)
    obs_verts=np.array([
        center+np.array([0.,0.,-0.002]),
        center+np.array([0.,0.,0.002]),
        center+np.array([0.001,0.001,0.0]),
    ],dtype=np.float64)
    obs_faces=np.array([[0,1,2]],dtype=np.int32)
    obs_tris=obs_verts[obs_faces]

    bvh=CountingStaticBVH.FromPolygons(obs_verts.tolist(),obs_faces.tolist(),all_triangles=True)
    exact_calls=[0]
    def counting_intersect(ta,tb,eps=1.0e-9):
        exact_calls[0]+=1
        return dp.triangle_pairs_intersect(ta,tb,eps)

    report={'candidate_batches':0,'rejected_batches':0,'exact_final_pairs':{}}
    accept=proxy._make_static_bvh_face_accept(bvh,x,obs_tris,report,triangle_intersect=counting_intersect)

    # 1. Far candidate triangle: accepted without calling exact triangle intersection.
    far_pts=np.vstack((x,np.array([[10.,10.,10.],[10.01,10.,10.],[10.,10.01,10.]])))
    far_accept=proxy._make_static_bvh_face_accept(bvh,far_pts,obs_tris,report,triangle_intersect=counting_intersect)
    n0=len(x)
    assert far_accept([(n0,n0+1,n0+2)]) is True
    assert exact_calls[0]==0

    # 2. Near non-intersecting candidate triangle: broad-phase hit, exact miss -> accepted.
    near_pts=np.vstack((x,np.array([
        center+np.array([0.004,0.,0.003]),
        center+np.array([0.005,0.,0.003]),
        center+np.array([0.004,0.001,0.003]),
    ])))
    near_accept=proxy._make_static_bvh_face_accept(bvh,near_pts,obs_tris,report,triangle_intersect=counting_intersect)
    assert near_accept([(n0,n0+1,n0+2)]) is True

    # 3. Directly intersecting candidate triangle: rejected, rejected_batches incremented, 0 BVH rebuilds.
    before_rej=report['rejected_batches']
    assert accept([target_face]) is False
    assert report['rejected_batches']==before_rej+1
    assert exact_calls[0]>0
    assert CountingStaticBVH.from_polygons_calls==1

    # 4. Full proxy_subset run with static BVH callback: routes around the obstacle with 0 BVH rebuilds.
    report2={'candidate_batches':0,'rejected_batches':0,'exact_final_pairs':{}}
    accept2=proxy._make_static_bvh_face_accept(bvh,x,obs_tris,report2,triangle_intersect=counting_intersect)
    ids,tris,_=proxy.proxy_subset(x,t,p,220,face_accept=accept2)
    assert len(tris)==220
    assert report2['candidate_batches']>0
    assert report2['rejected_batches']>0
    assert CountingStaticBVH.from_polygons_calls==1
    assert tuple(sorted(target_face)) not in {tuple(sorted(q)) for q in ids[tris].tolist()}


def test_proxy_subset_lazy_reeval_bounds_calls():
    import cProfile, pstats
    x,t=grid(60)
    p=np.zeros(len(x))
    pr=cProfile.Profile()
    pr.enable()
    src,tri,fids=proxy.proxy_subset(x,t,p,4500)
    pr.disable()
    assert len(tri)==4500
    assert proxy._proxy_quality(x,t,src,tri,fids,p)['passed']
    stats=pstats.Stats(pr)
    # Eager neighborhood re-evaluation baseline on 60x60 was ~12.33M total calls and ~109.6k plan calls.
    assert stats.total_calls<2_000_000, f"Too many Python calls ({stats.total_calls}); lazy re-evaluation regressed."
    plan_calls=sum(cc for (_,_,name),(cc,_,_,_,_) in stats.stats.items() if name=='plan')
    assert plan_calls<50_000, f"Too many plan() calls ({plan_calls}); lazy re-evaluation regressed."

