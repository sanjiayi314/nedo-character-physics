# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
import importlib.util
import numpy as np
import pytest
# Pure NumPy production file: no Blender or worker dependency needed.
_spec=importlib.util.spec_from_file_location("_nedo_m5_normal_transport_test",Path(__file__).resolve().parents[1]/"blender_nedo"/"normal_transport.py")
_module=importlib.util.module_from_spec(_spec)
sys.modules[_spec.name]=_module
_spec.loader.exec_module(_module)
build_fans,NormalTransport,shortest_rotation=_module.build_fans,_module.NormalTransport,_module.shortest_rotation
BatchedNormalTransport=_module.BatchedNormalTransport


def fixture(**kwargs):
    # Two welded smooth triangles; vertex 0 and 2 share a true fan.
    P=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,.2]],dtype=np.float64)
    lv=np.array([0,1,2,0,2,3]);start=np.array([0,3]);sizes=np.array([3,3]);sm=np.array([True,True])
    N=np.tile(np.array([.2,-.3,np.sqrt(.87)],np.float32),(6,1))
    N[3]=np.array([-.25,.1,np.sqrt(.9275)],np.float32)
    return P,N,build_fans(len(P),lv,start,sizes,sm,**kwargs)


def rotation(axis,angle):
    a=np.asarray(axis,float);a/=np.linalg.norm(a)
    x,y,z=a
    K=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    return np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*K@K


def test_rest_exact_and_non_target_fallback_bits():
    P,N,F=fixture(target_vertices=np.array([True,False,True,False]))
    tr=NormalTransport(P,N,F);fallback=N.copy();fallback[1]=np.array([0.,-0.,1.],np.float32);fallback[5]=np.array([-0.,0.,1.],np.float32)
    result=tr.apply(P,fallback_normals=fallback)
    assert result.stats["restIdentity"] and not result.failures
    assert np.array_equal(result.normals[result.updated].view(np.uint32),N[result.updated].view(np.uint32))
    assert np.array_equal(result.normals[~result.updated].view(np.uint32),fallback[~result.updated].view(np.uint32))
    assert set(np.where(result.updated)[0])=={0,2,3,4}


@pytest.mark.parametrize("axis,angle",[
    ([0,0,1],np.pi/2), # pure tangent twist around geometric normal
    ([.3,-.2,.8],1.13),
    ([1,0,0],np.pi), # raw antiparallel is allowed only with genuine geometric R
    ([0,1,0],-2.1),
])
def test_arbitrary_rigid_rotation_transports_artist_twist(axis,angle):
    P,N,F=fixture();tr=NormalTransport(P,N,F);R=rotation(axis,angle)
    Q=P@R.T+np.array([5.,-2.,3.])
    result=tr.apply(Q)
    assert not result.failures and result.updated.all()
    assert np.max(np.abs(result.normals-N@R.T))<1e-6


def test_sharp_seam_uv_and_flat_boundaries_do_not_merge():
    P,N,F=fixture();assert any(set(x)=={0,3} for x in F.members)
    _,_,sharp=fixture(sharp_edges=[(0,2)])
    _,_,seam=fixture(seam_edges=[(0,2)])
    uv=np.array([[0.,0.],[1,0],[1,1],[0,0],[1,1],[0,1]])
    _,_,same_uv=fixture(corner_uv_layers=[uv])
    uv2=uv.copy();uv2[3]+=[.25,0]
    _,_,split_uv=fixture(corner_uv_layers=[uv,uv2])
    for fs in (sharp,seam,split_uv):assert all(len(x)==1 for x in fs.members)
    assert any(set(x)=={0,3} for x in same_uv.members)
    flat=build_fans(4,np.array([0,1,2,0,2,3]),np.array([0,3]),np.array([3,3]),np.array([True,False]))
    assert all(len(x)==1 for x in flat.members)


def test_partial_fan_is_refused():
    mask=np.array([True,False,False,False,False,False])
    with pytest.raises(ValueError,match="partial smooth fan"):
        fixture(target_corners=mask)


def test_nonmanifold_edge_never_connects_through_edge():
    F=build_fans(5,np.array([0,1,2,1,0,3,0,1,4]),np.array([0,3,6]),np.array([3,3,3]),np.array([True,True,True]))
    assert all(len(x)==1 for x in F.members)


def test_strain_preserves_angle_to_true_area_normal_and_does_not_mutate_inputs():
    P,N,F=fixture(target_vertices=np.array([True,False,False,False]))
    tr=NormalTransport(P,N,F);Q=P.copy();Q[2]=[1.7,.6,.4];Q[3]=[-.1,1.3,.3]
    original_p=P.copy();original_q=Q.copy();original_n=N.copy()
    r=tr.apply(Q);assert not r.failures
    def area(a):
        return np.cross(a[1]-a[0],a[2]-a[0])+np.cross(a[2]-a[0],a[3]-a[0])
    g0=area(P);g0/=np.linalg.norm(g0);g1=area(Q);g1/=np.linalg.norm(g1)
    assert np.allclose(r.normals[r.updated]@g1,N[r.updated]@g0,atol=1e-7)
    assert np.array_equal(P,original_p) and np.array_equal(Q,original_q) and np.array_equal(N,original_n)
    assert np.array_equal(r.normals[~r.updated].view(np.uint32),N[~r.updated].view(np.uint32))


def test_degenerate_current_fan_fails_without_moving_other_fan():
    P,N,F=fixture();Q=P.copy();Q[1]=Q[2]
    fallback=N.copy();fallback[:,0]*=-1
    r=NormalTransport(P,N,F).apply(Q,fallback_normals=fallback)
    failed=np.concatenate([np.array(x["corners"]) for x in r.failures])
    assert len(failed)>0 and not r.updated[failed].any()
    assert np.array_equal(r.normals[failed].view(np.uint32),fallback[failed].view(np.uint32))
    assert r.updated[5]


def test_ambiguous_shortest_arc_refused_and_invalid_data_rejected():
    with pytest.raises(ValueError,match="antiparallel"):shortest_rotation([0,0,1],[0,0,-1])
    P,N,F=fixture();Q=P.copy();Q[0]=np.nan
    with pytest.raises(ValueError,match="current positions"):NormalTransport(P,N,F).apply(Q)


@pytest.mark.parametrize("kind",["rest","twist","rigid180","strain","degenerate","UV_split"])
def test_same_scalar_and_batched_behavior(kind):
    uv=np.array([[0.,0.],[1,0],[1,1],[.2,0],[1,1],[0,1]])
    P,N,F=fixture(target_vertices=np.array([True,True,True,False]),**({"corner_uv_layers":[uv]} if kind=="UV_split" else {}))
    Q=P.copy()
    if kind=="twist":Q=P@rotation([0,0,1],1.3).T
    if kind=="rigid180":Q=P@rotation([1,0,0],np.pi).T
    if kind in ("strain","UV_split"):Q[2]+=[.15,.06,.12]
    if kind=="degenerate":Q[1]=Q[2]
    fallback=N.copy();fallback[-1]=[0.,-0.,1.]
    a=NormalTransport(P,N,F).apply(Q,fallback_normals=fallback);b=BatchedNormalTransport(P,N,F).apply(Q,fallback_normals=fallback)
    assert np.array_equal(a.updated,b.updated)
    assert a.failures==b.failures
    assert np.max(np.abs(a.normals-b.normals))<1e-6
    assert np.array_equal(a.normals[~a.updated].view(np.uint32),b.normals[~b.updated].view(np.uint32))
    assert np.array_equal(b.normals[~b.updated].view(np.uint32),fallback[~b.updated].view(np.uint32))
