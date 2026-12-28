# Isolated CPU f32 arithmetic oracle, not native shader verification.
import ast
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parents[1]
P=BASE/'nedo_hybrid/live_assets/planar_dat.wgsl'
V=BASE/'nedo_hybrid/live_assets/volume_guard.wgsl'
W=BASE/'worker/live_preview_worker.py'
F=np.float32
def trial(p,d,rest):
    p,d=np.asarray(p,F),np.asarray(d,F)
    a,b,c=p[1:]-p[0]; da,db,dc=d[1:]-d[0]
    t=lambda x,y,z: np.dot(x,np.cross(y,z))
    coeff=np.array([t(a,b,c),t(da,b,c)+t(a,db,c)+t(a,b,dc),t(da,db,c)+t(da,b,dc)+t(a,db,dc),t(da,db,dc)],F)
    norm=lambda v:F(np.sqrt(np.dot(v,v)))
    scale=max(norm(a)+norm(da),norm(b)+norm(db),norm(c)+norm(dc))
    extent=norm(p[0])+scale+norm(d[0])+F(1e-8)
    err=F(.0001220703125)*max(scale*scale*extent,F(1e-30))
    valid=np.isfinite(coeff).all() and np.all(abs(coeff)<=512) and coeff[0]>F(2)*err and rest>0
    return coeff,err,F(rest),valid
def allowed(tr,t,recovery):
    c,e,r,v=tr;t=F(t)
    if not v:return False
    threshold=F(.18)*r+e
    if c[0]>=threshold:
        x,y,z=c[1]*t,c[2]*t*t,c[3]*t*t*t
        return min(c[0],c[0]+x/F(3),c[0]+F(2)*x/F(3)+y/F(3),c[0]+x+y+z)>=threshold
    x=F(2)*c[2]*t;y=F(3)*c[3]*t*t
    return recovery and min(c[1],c[1]+x*F(.5),c[1]+x+y)>=F(4)*e
def accepted(p,d,rest,recovery=False):
    p,d=np.asarray(p,F),np.asarray(d,F)
    tr=trial(p,d,rest)
    if not tr[3]:return F(0)
    lo,hi=F(0),F(1)
    if allowed(tr,hi,recovery):lo=hi
    else:
        for _ in range(18):
            m=F(.5)*(lo+hi)
            if allowed(tr,m,recovery):lo=m
            else:hi=m
    if lo==0:return lo
    q=p+lo*d; verify=trial(p,q-p,rest)
    c,e,r,v=verify
    if not allowed(verify,F(1),recovery):return F(0)
    if c[0]<F(.18)*r+e and not c[1]+c[2]+c[3]>=F(4)*e:return F(0)
    return lo
def tet(j=1.,origin=(.0,.0,.0),s=.04):
    p=np.vstack([np.zeros(3),np.diag([s,s,s*j])]).astype(F)+np.array(origin,F)
    return p,F(s**3)
def min_j(p,d,a,r):
    p=np.asarray(p,F);q=p+F(a)*np.asarray(d,F)
    t=np.linspace(0,1,301); x=p.astype(float)[None]+t[:,None,None]*(q.astype(float)-p.astype(float))[None]
    return np.linalg.det(x[:,1:]-x[:,:1]).min()/float(r)
def test_positive_endpoints_mid_inversion():
    p,r=tet();d=np.zeros((4,3),F);d[1,0]=-.08;d[2,1]=-.08
    assert np.linalg.det((p+d)[1:])>0
    a=accepted(p,d,r);assert 0<a<.5 and min_j(p,d,a,r)>=.18
def test_healthy_near_floor_and_below_floor():
    p,r=tet(.19);d=np.zeros((4,3),F);d[3,2]=-.002
    a=accepted(p,d,r);assert min_j(p,d,a,r)>=.18
    p,r=tet(.14);assert accepted(p,d,r)==0 and accepted(p,d,r,True)==0
    d[3,2]=.004
    assert accepted(p,d,r)==0
    a=accepted(p,d,r,True);assert a>0
    assert min_j(p,d,a,r)>=min_j(p,d,0,r)-1e-10
def test_f32_quantization_and_random_prefix():
    p,r=tet(.18001,(1.,1.,1.),.001);d=np.zeros((4,3),F);d[3,2]=-1e-6
    # World-coordinate error leaves no defensible margin: fail closed.
    assert accepted(p,d,r)==0
    rng=np.random.default_rng(90);positive=0
    for _ in range(1000):
        p,r=tet(rng.uniform(.19,1.1),(.3,.8,.1));d=rng.normal(0,.02,(4,3)).astype(F)
        a=accepted(p,d,r);positive+=a>0
        assert min_j(p,d,a,r)>=.18
    assert positive>100
def test_local_pin_tangent_math_only():
    # A feasible mass-metric local cone projection does not prove neighbors;
    # the actual implementation still uses full global retry proof.
    p,_=tet(.19);a,b,c=p[1:]-p[0]
    g=np.array([-np.cross(b,c)-np.cross(c,a)-np.cross(a,b),np.cross(b,c),np.cross(c,a),np.cross(a,b)])
    w=np.array([0.,2.,1.,3.]);u=np.zeros((4,3));u[3,2]=-.001
    rate=np.sum(g*u);den=np.sum(w[:,None]*g*g)
    corrected=u+w[:,None]*g*max(-rate,0)/den
    assert rate<0 and np.array_equal(corrected[0],u[0]) and abs(np.sum(g*corrected))<1e-12
def test_source_schedule_and_hard_floor():
    s=W.read_text();ast.parse(s)
    assert 'self._volume_ops = (volume_pair + [stages["dat_init"]] + recovery_proof + [pred_proven]) * 3' in s
    assert s.count('for pipe, bgs, wg in self._volume_ops:')==2
    assert 'orientation_verify_recovery' in s and 'orientation_verify' in s
    sh=P.read_text();assert 'LIVE_ORIENTATION_FLOOR:f32=0.18' in sh and 'min(0.1*rest' not in sh
    assert 'tr.coeff.y+tr.coeff.z+tr.coeff.w>=4.0*tr.err' in sh
    assert 'proven_alpha()>0.0' in sh
    assert 'gather_volume_proposal' in V.read_text()


def _load_cpu_helpers():
    # Extract real staged source without importing native wgpu or changing sys.path.
    from typing import Any
    import math
    tree=ast.parse(W.read_text())
    names={"_live_gpu_tet_j","_live_gpu_discrete_ok","_live_gpu_transition","_live_gpu_pin_lag","_live_gpu_min_json"}
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    klass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="TinyNedoGpuSolver")
    reset=next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=="reset")
    nodes.append(reset)
    ns={"np":np,"Any":Any,"math":math,"_LIVE_GPU_J_FLOOR":.18}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(W),"exec"),ns)
    return ns
def test_actual_f64_transition_per_tet_not_global_min():
    from types import SimpleNamespace
    ns=_load_cpu_helpers()
    p,r=tet(.14);q,_=tet(.20)
    old=np.vstack([p,q+1]);model=SimpleNamespace(tets=np.array([[0,1,2,3],[4,5,6,7]]),tet_volume=np.repeat(float(r)/6,2))
    new=old.copy();new[3,2]+=.0008;new[7,2]-=.0016
    pre,after,bad=ns["_live_gpu_transition"](old,new,model,np)
    assert after.min()>pre.min() and bad.tolist()==[False,True]
    new=old.copy();new[3,2]-=.0000001
    assert ns["_live_gpu_transition"](old,new,model,np)[2].tolist()==[True,False]
    assert not ns["_live_gpu_discrete_ok"](old,model,np)[0]
def test_actual_reset_rejects_positive_subfloor_and_does_not_upload():
    from types import SimpleNamespace,MethodType
    ns=_load_cpu_helpers();p,r=tet(.14);healthy,_=tet()
    model=SimpleNamespace(num_pins=1,pin_indices=np.array([0]),tets=np.array([[0,1,2,3]]),tet_volume=np.array([float(r)/6]),rest_positions=healthy,rest_pin_positions=lambda:healthy[[0]])
    writes=[]
    obj=SimpleNamespace(_gpu_state_corrupted=False,_np=np,p_count=1,model=model,warnings=[],resets_total=0,
      _compute_kinematic_cages=lambda *args,**kw:p.copy(),_upload_state=lambda *args:writes.append(args),
      _validate_cage_state=lambda pos,*args,**kw:(True,float(ns["_live_gpu_tet_j"](pos,model.tets,model.tet_volume,np).min()),0))
    reset=MethodType(ns["reset"],obj)
    ok,msg=reset(p[[0]]);assert not ok and "0.18" in msg and not writes
    obj._compute_kinematic_cages=lambda *args,**kw:healthy.copy()
    ok,msg=reset(healthy[[0]]);assert ok and len(writes)==1 and not obj._orientation_diag["continuous_proof"]
def test_native_diagnostic_fields_and_no_unproved_recovery_splice():
    s=W.read_text();sh=P.read_text();ast.parse(s)
    assert "frame_min_actual_alpha" in s and "accepted_pin_lag_m" in s and "cpu_violation_count" in s
    assert "orientation_record_actual" in sh and "atomicMin(&orientation_status[4]" in sh
    cls=s.split("class TinyNedoGpuSolver:",1)[1].split("class MockTetLiveSolver:",1)[0]
    assert "_recover_failed_cages(" not in cls and "_select_safe_cage_state(" not in cls
    assert "prior_verified_endpoint_preserved" in cls


def _native_capture_scaled_proof(q,u,t,r,alpha):
    # Independent vectorized FP32 oracle of the actual quantized scaled WGSL
    # proposal and SAME error formula, never a rest-geometry reconstruction.
    p=q[t,:3]
    d=(p+alpha[:,None,None]*u[t,:3])-p
    a,b,c=np.moveaxis(p[:,1:]-p[:,:1],1,0)
    da,db,dc=np.moveaxis(d[:,1:]-d[:,:1],1,0)
    norm=lambda x:np.sqrt(np.sum(x*x,axis=-1,dtype=F))
    det=lambda a,b,c:np.sum(a*np.cross(b,c),axis=-1,dtype=F)
    c0=det(a,b,c);c1=det(da,b,c)+det(a,db,c)+det(a,b,dc)
    c2=det(da,db,c)+det(da,b,dc)+det(a,db,dc);c3=det(da,db,dc)
    scale=np.maximum.reduce([norm(a)+norm(da),norm(b)+norm(db),norm(c)+norm(dc)])
    err=F(.0001220703125)*np.maximum(scale*scale*(norm(p[:,0])+scale+norm(d[:,0])+F(1e-8)),F(1e-30))
    h=F(.18)*r+err
    margin=np.minimum.reduce([c0,c0+c1/F(3),c0+F(2)*c1/F(3)+c2/F(3),c0+c1+c2+c3])-h
    return (c0>2*err)&(margin>=0),margin/r,(c0-2*err)/r
def test_real_frame41_trial15_uncertainty_shrinks_without_sticky_and_trial8_clips():
    import hashlib, json
    packet=BASE/'tests/fixtures/v090_orientation_native_capture.json'
    raw=packet.read_bytes()
    # Preserve the original capture digest regardless of checkout EOL.
    canonical = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    assert hashlib.sha256(canonical).hexdigest()=="ed2293f137327c29c421c02fb95c4fab3e7e3f3c53d45f7a63d703a62d1bca3f"
    z=json.loads(raw)
    assert z["source_capture_sha256"]=="1af740bbbf7d77a83528f51790395e9a88dcabe2b0358610c25f36ae6c064f4e"
    q,u,t=np.asarray(z['q'],dtype=F),np.asarray(z['u'],dtype=F),np.asarray(z['tets'],dtype=np.int64)
    r=(6*np.asarray(z['rest_volume'],dtype=np.float64)).astype(F)
    assert q.shape==(2,200,4) and t.shape==(480,4) and z["trial_ids"]==[8,15]
    for i,trial_id in enumerate(z["trial_ids"]):
        n=len(t);lo=np.zeros(n,F);hi=np.ones(n,F)
        _,_,base_margin=_native_capture_scaled_proof(q[i],u[i],t,r,lo)
        assert base_margin.min()>0
        full,_,initial_full=_native_capture_scaled_proof(q[i],u[i],t,r,hi)
        assert not full.all()
        if trial_id==15:
            assert initial_full[238]<0
            ok,margin,initial=_native_capture_scaled_proof(q[i],u[i],t,r,np.full(n,.25,F))
            assert ok.all() and margin.min()>.001 and initial.min()>.016
        else:
            endpoint=(q[i]+u[i])[t,:3].astype(float)
            assert (np.linalg.det(endpoint[:,1:]-endpoint[:,:1])/r).min()<-.69
        lo[full]=1
        for _ in range(18):
            mid=(lo+hi)*F(.5)
            ok,_,_=_native_capture_scaled_proof(q[i],u[i],t,r,mid)
            lo=np.where(ok,mid,lo);hi=np.where(ok,hi,mid)
        lo=np.where(full,F(1),np.maximum(F(0),lo-F(.000244140625)))
        alpha=lo.min()
        ok,margin,_=_native_capture_scaled_proof(q[i],u[i],t,r,np.full(n,alpha,F))
        assert ok.all() and margin.min()>0
        assert (.67<alpha<.68) if trial_id==8 else (.25<alpha<.37)
        p=q[i,t,:3].astype(float)
        qq=(q[i]+F(alpha)*u[i])[t,:3].astype(float)
        for time in np.linspace(0,1,301):
            x=p+time*(qq-p)
            assert (np.linalg.det(x[:,1:]-x[:,:1])/r).min()>=.18
        print("actual captured trial",trial_id,"alpha",float(alpha),"proof_margin",float(margin.min()))
def test_scaled_source_current_classification_and_uncertainty_counter():
    sh=P.read_text();host=W.read_text()
    assert "orientation_trial(i,true,0.0)" in sh
    assert "orientation_trial(i,true,mid)" in sh
    assert "current_trial.coeff.x< -2.0*current_trial.err" in sh
    assert "if(!current_trial.valid)" in sh and "orientation_note_limit(i,true)" in sh
    verify=sh.split("fn orientation_verify_trial",1)[1].split("@compute",1)[0]
    assert "orientation_status[2]" not in verify and "orientation_note_limit" in verify
    assert "uncertain_tet_hits" in host and "orientation_status[7]" in sh
