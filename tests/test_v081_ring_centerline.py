# SPDX-License-Identifier: Apache-2.0
"""Real material references, proper rigid sections, topology and fail-closed contact."""
from pathlib import Path
import importlib.util

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("centerline_cpu", Path(__file__).resolve().parents[1] /
                                               "blender_nedo/ring_centerline.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)


def fixture(*, cycle=False):
    k, n = 12, 16
    u = np.arange(n) * 2*np.pi/n
    if cycle:
        xy = np.stack((np.cos(u), np.sin(u)), axis=1)*.006
        xy2 = xy * 1.35
        c = np.column_stack((xy, np.full(n, .0008)))
        d = np.column_stack((np.cos(u), np.sin(u), np.zeros(n)))
    else:
        xy = np.column_stack((np.arange(n)*.0011, np.zeros(n)))
        xy2 = xy + [.0, .002]
        c = np.column_stack((xy, np.full(n,.0008)))
        d = np.tile([0.,1.,0.],(n,1))
    A = np.vstack((np.column_stack((xy,np.zeros(n))),np.column_stack((xy2,np.zeros(n)))))
    F = []; edges = []
    rr = np.arange(n*k).reshape(n,k)
    for i in range(n):
        j = (i+1)%n
        if j or cycle:
            F.extend([[i,j,n+i],[j,n+j,n+i]])
        for m in range(k):
            edges.append([rr[i,m],rr[i,(m+1)%k]])
            if j or cycle:
                edges.append([rr[i,m],rr[j,m]])
    t=np.arange(k)*2.*np.pi/k
    X=c[:,None,:]+.00065*(d[:,None,:]*np.cos(t)[None,:,None]+np.array([0.,0.,1.])*np.sin(t)[None,:,None])
    fi=2*np.arange(n); fi[-1]=fi[-1] if cycle else fi[-2]+1
    return A,np.asarray(F),X.reshape(-1,3),rr,np.asarray(edges),fi


def metrics(X,Y,edges):
    u,v=edges.T
    base=np.linalg.norm(X[u]-X[v],axis=1)
    return np.linalg.norm(Y[u]-Y[v],axis=1)/base,base<=.001


def test_full_rotation_permuted_closed_cycle_and_translation():
    A,F,X,r,E,fi=fixture(cycle=True)
    rng=np.random.default_rng(27)
    order=rng.permutation(len(r)); v=rng.permutation(len(X)); xx=np.empty_like(X); xx[v]=X
    sec=v[r][order]; es=v[E[rng.permutation(len(E))]][:,::-1]
    b=rc.bind_centerline(A,F,xx,sec,es,fi[order])
    axis=np.array([.1,.4,.8]); axis/=np.linalg.norm(axis)
    w=np.cos(1.03); h=axis*np.sin(1.03); S=np.array([[0.,-h[2],h[1]],[h[2],0.,-h[0]],[-h[1],h[0],0.]])
    rot=np.eye(3)+2*w*S+2*S@S; tr=np.array([.325,-.74,1.12])
    B=A@rot+tr; Z=rc.solve_centerline(b,B,previous=xx)
    np.testing.assert_allclose(Z,xx@rot+tr,atol=3e-13)
    np.testing.assert_allclose(rc.centerline_targets(b,B),xx[sec].mean(1)@rot+tr,atol=3e-13)


def test_twist_about_straight_centerline_not_lost_to_previous():
    A,F,X,r,E,fi=fixture(); b=rc.bind_centerline(A,F,X,r,E,fi)
    rot=np.array([[1.,0.,0.],[0.,-.8,.6],[0.,-.6,-.8]])
    np.testing.assert_allclose(rc.solve_centerline(b,A@rot,previous=X),X@rot,atol=1e-13)


def test_fold_neighbor_from_same_side_only_and_fixed_center():
    A,F,X,r,E,_=fixture()
    sheet=np.array([[-.05,-.05,0.],[.05,-.05,0.],[-.05,.05,0.]])
    A=np.vstack((sheet,sheet+[0.,0.,.0001],[[.05,.05,0.]]))
    F=np.array([[0,1,2],[3,4,5],[1,6,2]])
    b=rc.bind_centerline(A,F,X,r,E,np.zeros(len(r),int),blocked_edges=[(1,2)])
    assert set(b.patch_ids.ravel())=={0,1,2}
    B=A.copy(); B[[3,4,5,6]] += [.02,.07,-.03]
    np.testing.assert_allclose(rc.centerline_targets(b,B),X[r].mean(1),atol=3e-15)
    np.testing.assert_allclose(rc.solve_centerline(b,B),X,atol=3e-15)


def test_nonrigid_driver_preserves_cross_sections_and_coupled_edges():
    A,F,X,r,E,fi=fixture(); b=rc.bind_centerline(A,F,X,r,E,fi)
    B=A.copy(); B[:,2]=.002*np.sin(B[:,0]*250.); B[:,1]+=.00028*np.cos(B[:,0]*600.)
    ref=rc.centerline_targets(b,B).copy()
    Y=rc.solve_centerline(b,B)
    radius_diff=X[r][:,:,None,:]-X[r][:,None,:,:]
    end_diff=Y[r][:,:,None,:]-Y[r][:,None,:,:]
    np.testing.assert_allclose(np.linalg.norm(end_diff,axis=3), np.linalg.norm(radius_diff,axis=3),atol=2e-15)
    rat,short=metrics(X,Y,E)
    assert rat.min()>=.5 and rat.max()<=2.
    assert rat[short].min()>=.8 and rat[short].max()<=1.25
    assert np.max(np.linalg.norm(Y[r].mean(1)-ref,axis=1))<.001
    np.testing.assert_array_equal(rc.centerline_targets(b,B),ref)


def test_body_callback_moves_entire_rings_but_not_raw_targets():
    A,F,X,r,E,fi=fixture(); b=rc.bind_centerline(A,F,X,r,E,fi)
    calls=[]; threshold=X[r[7],2].min()+.00014
    def contact(Y):
        d=np.zeros((len(r),3))
        needed=threshold-Y[r[7],2].min()
        if needed>1e-12: d[7,2]=needed+.00001
        calls.append(max(needed,0.))
        return d
    Y=rc.solve_centerline(b,A,body_correction=contact)
    assert len(calls)>=2 and abs(calls[0]-.00014)<1e-12 and calls[-1]==0.
    np.testing.assert_allclose(rc.centerline_targets(b,A),X[r].mean(1),atol=2e-16)
    assert np.min(Y[r[7],2])>=threshold and np.mean(Y[r[6],2]-X[r[6],2])>0
    ratio,short=metrics(X,Y,E)
    assert ratio.min()>=.5 and ratio.max()<=2. and ratio[short].min()>=.8 and ratio[short].max()<=1.25


def test_unachievable_skin_constraint_collapsed_sheet_and_bad_axial_fail_closed():
    A,F,X,r,E,fi=fixture(); b=rc.bind_centerline(A,F,X,r,E,fi)
    with pytest.raises(ValueError,match='excessive'):
        rc.solve_centerline(b,A,body_correction=lambda _:np.full((len(r),3),.01))
    with pytest.raises(ValueError,match='remains'):
        rc.solve_centerline(b,A,body_correction=lambda _:np.full((len(r),3),.00005))
    with pytest.raises(ValueError,match='Collapsed'):
        rc.solve_centerline(b,np.zeros_like(A))
    e=E.copy(); e[3,0]=e[1,0]
    with pytest.raises(ValueError,match='one-to-one'):
        rc.bind_centerline(A,F,X,r,e,fi)


def test_continuous_pc2_edge_constraint_between_opposite_driver_bends():
    A,F,X,r,E,fi=fixture()
    X[:,0]*=.8; A[:,0]*=.8
    b=rc.bind_centerline(A,F,X,r,E,fi)
    B=A.copy(); D=A.copy()
    z=.002*np.sin(A[:,0]*750.)
    B[:,2]+=z; D[:,2]-=z
    Y=rc.solve_centerline(b,B)
    v,u=E.T; L=np.linalg.norm(X[u]-X[v],axis=1)
    def swept_min(Z):
        edge=Y[u]-Y[v]; delta=(Z[u]-Z[v])-edge
        t=np.clip(-np.sum(edge*delta,axis=1)/np.maximum(np.sum(delta**2,axis=1),1e-30),0.,1.)
        return np.min(np.linalg.norm(edge+t[:,None]*delta,axis=1)/L)
    # Both unsmoothed end poses pass; a particular axial edge nevertheless
    # pinches well under 80% in linear point cache playback between them.
    independent=rc.solve_centerline(b,D)
    assert metrics(X,Y,E)[0].min()>=.8 and metrics(X,independent,E)[0].min()>=.8
    assert swept_min(independent)<.75
    assert swept_min(rc.solve_centerline(b,D,previous=Y))>=.8


def test_tight_elbow_clearance_changes_center_span_only_not_section_diameter():
    A,F,X,r,E,fi=fixture()
    C=X[r].mean(1); c=C.copy()
    c[8:,0]=C[7,0]; c[8:,1]=C[8:,0]-C[7,0]
    # Circular sections stay perpendicular to each branch. The sharp corner
    # is physically tighter than the tube radius; no ring IDs enter the solve.
    off=(X[r]-C[:,None,:])*1.6
    start=off[8:].copy(); off[8:,:,0]=-start[:,:,1]; off[8:,:,1]=start[:,:,0]
    X=(c[:,None]+off).reshape(-1,3)
    b=rc.bind_centerline(A,F,X,r,E,fi)
    Y=rc.solve_centerline(b,A); post=Y[r].mean(1)
    np.testing.assert_allclose(Y[r]-post[:,None,:],X[r]-c[:,None,:],atol=1e-13)
    span0=np.linalg.norm(c[6]-c[8]); span1=np.linalg.norm(post[6]-post[8])
    assert 1.0001<span1/span0<1.001
    assert np.linalg.norm(post-c,axis=1).max()<=4.1e-6


def test_static_elbow_regularizer_makes_real_sub_float32_gap_not_an_exception():
    # Two nonincident wall patches physically 10 nm apart at z=1 m.
    # The original wall separation disappears on direct float32 storage.
    base=np.array([[0.,0.,1.],[0.,.001,1.],[0.,0.,1.001]])
    top=base+[.001,0.,0.]
    X=np.vstack((base,top,base+[0.,0.,1e-8],top+[0.,0.,1e-8]))
    rings=np.arange(12).reshape(4,3); iv=np.repeat(np.arange(4),3)
    tf=np.array([[0,1,3],[6,7,9]])
    c=X[rings].mean(1); gap0,_=rc._sat(X[tf[:1]],X[tf[1:]])
    np.testing.assert_allclose(gap0,[1e-8],atol=1e-15)
    raw=X.astype(np.float32).astype(float)
    assert rc._sat(raw[tf[:1]],raw[tf[1:]])[0][0] <= 0.
    dr,R=rc._elbow_clearance(X,tf,rings,iv,c,np.zeros(4,int),1.)
    Z=(c[:,None]+dr[:,None]+np.einsum('nki,nij->nkj',X[rings]-c[:,None],R)).reshape(-1,3)
    cache=Z.astype(np.float32).astype(float)
    assert rc._sat(cache[tf[:1]],cache[tf[1:]])[0][0]>.3e-6
    assert np.max(np.linalg.norm(X-Z,axis=1))<2e-6
    before=X[rings][:,:,None]-X[rings][:,None,:]
    after=Z[rings][:,:,None]-Z[rings][:,None,:]
    np.testing.assert_allclose(np.linalg.norm(before,axis=3),np.linalg.norm(after,axis=3),atol=2e-15)
    # Two independent graph components may not correct one another.
    isolated=rc._elbow_clearance(X,tf,rings,iv,c,np.array([0,0,1,1]),1.)
    np.testing.assert_array_equal(isolated[0],np.zeros_like(c))


def test_material_reference_independent_of_optional_contact_mesh():
    A,F,X,r,E,fi=fixture(cycle=True)
    empty=rc.bind_centerline(A,F,X,r,E,fi,trim_faces=np.empty((0,3),int))
    raw=rc.bind_centerline(A,F,X,r,E,fi)
    B=A.copy(); B[:,2]=.001*np.sin(B[:,0]*170.)
    np.testing.assert_array_equal(rc.centerline_targets(empty,B),rc.centerline_targets(raw,B))
    with pytest.raises(ValueError,match='triangle indices'):
        rc.bind_centerline(A,F,X,r,E,fi,trim_faces=np.array([[0,1,len(X)]]))
