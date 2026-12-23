"""Addon-only budget module, importable with no Blender, Torch or worker installed."""
import importlib
from pathlib import Path
import sys
import threading
import types
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
pkg=types.ModuleType("_amd_budget_test_plugin")
pkg.__path__=[str(ROOT/"blender_nedo")]
sys.modules.setdefault(pkg.__name__,pkg)
bp=importlib.import_module(pkg.__name__+".amd_broadphase_preflight")

def grid(n,spacing=.004):
    i,j=np.indices((n+1,n+1))
    x=np.column_stack((i.ravel()*spacing,j.ravel()*spacing,np.zeros(i.size))).astype(np.float32)
    a=np.arange(i.size).reshape(n+1,n+1)
    f=np.concatenate((np.stack((a[:-1,:-1],a[1:,:-1],a[1:,1:]),-1).reshape(-1,3),
                      np.stack((a[:-1,:-1],a[1:,1:],a[:-1,1:]),-1).reshape(-1,3)))
    return x,f,bp._edges(f,len(x))

def exact_keys(x,f,e):
    near=np.eye(len(x),dtype=bool)
    near[e[:,0],e[:,1]]=near[e[:,1],e[:,0]]=True
    vt=np.any(near[:,f],axis=2)
    ee=np.any(near[e[:,None,:,None],e[None,:,None,:]],axis=(2,3))
    np.fill_diagonal(ee,False)
    return np.flatnonzero(vt),np.flatnonzero(ee)

def test_oracle_and_early_exit():
    from nedo_hybrid.broadphase_budget import count_broadphase_candidates
    x,f,e=grid(9)
    vt,ee=exact_keys(x,f,e)
    oracle=count_broadphase_candidates(x,f,e,vt,ee,.010)
    for filters in ({},{"vt_filter":vt,"ee_filter":ee}):
        r=bp.count_solver_budget(x,f,e,.010,**filters)
        assert (r["vt"],r["ee"])==(oracle.vt_total,oracle.ee_total)
        assert not any(r["lower_bound"].values())
    r=bp.count_solver_budget(x,f,e,.010,early_exit_above=100)
    assert r["state"]=="EXCEEDED" and r["ee"]==101 and r["vt"]==0
    assert r["lower_bound"]=={"VT":True,"EE":True}
    assert r["contributions"]["EE"]["cloth_cloth"]==101

def test_pools_boundaries_and_source():
    # Two disconnected triangle shells with raw solver filters, all at one point.
    x=np.zeros((6,3),np.float32);f=np.arange(6).reshape(2,3);e=bp._edges(f,len(x))
    own=np.repeat([0,1],3)
    kw=dict(vt_filter=[],ee_filter=[],owners=own,names=["qipao","cage"],cage_start=1)
    r=bp.count_solver_budget(x,f,e,.010,early_exit_above=15,**kw)
    assert r["state"]=="COMPLETE" and (r["vt"],r["ee"])==(12,15)
    assert r["contributions"]["EE"]=={"cloth_cloth":3,"cloth_cage":9,"same_cage":3}
    r=bp.count_solver_budget(x,f,e,.010,early_exit_above=14,**kw)
    assert r["state"]=="EXCEEDED" and r["ee"]==15
    with pytest.raises(ValueError,match="filter"):
        bp.count_solver_budget(x,f,e,.010,owners=own,names=["a","b"],cage_start=1)

def test_min_policy_and_warning(monkeypatch):
    assert bp.policy_margin(.001)==.010
    assert bp.policy_margin(.005)==pytest.approx(.0135)
    assert bp.policy_margin(.005,.012)==pytest.approx(.0152)
    assert (bp.AMD_PAIR_TARGET,bp.AMD_PAIR_CAPACITY)==(419430,524288)
    x,f,e=grid(4)
    r=bp.count_solver_budget(x,f,e,.01)
    for delta,near in ((1,False),(0,True),(-1,True)):
        monkeypatch.setattr(bp,"AMD_PAIR_TARGET",max(r["vt"],r["ee"])+delta)
        assert bp.count_solver_budget(x,f,e,.01)["near_limit"] is near

def test_actual_float32_boundary():
    from nedo_hybrid.broadphase_budget import count_broadphase_candidates
    x,f,e=grid(3,.010)
    x[3,0]=np.nextafter(np.float32(.01),np.float32(1))
    vt,ee=exact_keys(x,f,e)
    o=count_broadphase_candidates(x,f,e,vt,ee,.01)
    r=bp.count_solver_budget(x,f,e,.01,vt_filter=vt,ee_filter=ee)
    assert (r["vt"],r["ee"])==(o.vt_total,o.ee_total)

def test_prepare_weld_does_not_weld_across_garments():
    x,f,e=grid(3)
    # Vertex at identical coordinates is merged within this mesh only.
    a=np.concatenate((x,x[:1]));g=f.copy();g[0,0]=len(x)
    xx,ff,ee,owner,names=bp._cloth_surface([("a",a,g,()),("b",a.copy(),g.copy(),())])
    assert len(xx)==2*len(x) and len(ff)==2*len(f) and len(ee)==2*len(e)
    assert set(owner)=={0,1} and names==["a","b"]
    res=bp._calculate([("a",a,g,())],("unknown cage",),.01,None)
    assert res["state"]=="FAILED" and res["lower_bound"]["EE"]

def test_cache_change_cancel_and_failure(monkeypatch):
    bp.invalidate_budget()
    entered=threading.Event()
    def fake(parts,cages,margin,stop):
        entered.set()
        if margin==.01:
            assert stop.wait(3)
        if margin==.03:
            raise ValueError("probe-like failure")
        return bp._state("COMPLETE",str(margin))
    monkeypatch.setattr(bp,"_calculate",fake)
    try:
        assert bp.assess_snapshot_budget([],(),.01)["state"]=="PENDING"
        assert entered.wait(1)
        assert bp.assess_snapshot_budget([],(),.02,wait_s=2)["message"]=="0.02"
        assert bp.assess_snapshot_budget([],(),.03,wait_s=2)["state"]=="FAILED"
    finally:
        bp.invalidate_budget()

def test_fast_sanitizer_matches_reference_at_weld_and_face_boundaries():
    # Includes a transitive weld straddling shifted bins, reversed duplicate,
    # degenerate and orphaned primitives. Solver initial and rest positions
    # differ after welding and must not be accidentally interchanged.
    x=np.array([[0,0,0],[.0000008,0,0],[.0000016,0,0],
                [.02,0,0],[0,.02,0],[.05,.05,0]],np.float32)
    f=np.array([[2,3,4],[4,3,1],[0,1,2]],np.int64)
    fast=bp._fast_manifold(x,f)
    assert fast is not None
    oracle=bp.sanitize_garment(x,f,{})
    for a,b in zip(fast,(x[oracle.orig_to_sim],oracle.vertices,oracle.faces)):
        np.testing.assert_array_equal(a,b)

def test_precise_capacity_even_without_early_exit(monkeypatch):
    x,f,e=grid(4)
    exact=bp.count_solver_budget(x,f,e,.01,early_exit_above=None)
    cap=max(exact["vt"],exact["ee"])-1
    monkeypatch.setattr(bp,"AMD_PAIR_CAPACITY",cap)
    r=bp.count_solver_budget(x,f,e,.01,early_exit_above=None)
    assert r["state"]=="EXCEEDED" and not any(r["lower_bound"].values())

def test_malformed_snapshot_does_not_allocate_dense_weld_tensor():
    x=np.zeros((3000,3),np.float32);f=np.arange(3000).reshape(-1,3)
    with pytest.raises(ValueError,match="coincident"):
        bp._cloth_surface([("broken",x,f,())])

def test_prepared_geometry_is_not_a_scene_clearance():
    x,f,e=grid(3)
    vt,ee=exact_keys(x,f,e)
    args=dict(cloth_contact_radius=.0015,owners=np.zeros(len(x),int),names=["cage"],cage_start=0)
    previous=bp._last
    r=bp.assess_prepared_budget(x,f,e,vt,ee,**args)
    assert r["state"]=="COMPLETE" and not r["scene_verified"]
    assert r["scope"]=="prepared_surface_only" and bp._last is previous
    unresolved=bp._calculate([],("cage",),.01,None)
    assert unresolved["state"]=="FAILED"
    with pytest.raises(ValueError):
        bp.assess_prepared_budget(x,f,e,None,None,**args)

def test_same_counts_changes_invalidate_exact_geometry_key():
    x,f,_=grid(4)
    data=lambda name,xx,ff,spec=():[(name,xx,ff,spec)]
    k=bp._signature(data("a",x,f),("cage",),.01)
    x2=x.copy(); x2[0,0]=.003
    for z in (bp._signature(data("a",x2,f),("cage",),.01),
              bp._signature(data("a",x,f[::-1]),("cage",),.01),
              bp._signature(data("b",x,f),("cage",),.01),
              bp._signature(data("a",x,f,(np.array([1]),np.array([2]))),("cage",),.01),
              bp._signature(data("a",x,f),("cage",),.012)):
        assert z != k

def test_evaluated_soft_inputs_invalidate_but_never_certify(monkeypatch):
    from types import SimpleNamespace as NS
    from importlib import import_module
    def obj(name):
        o=NS(name=name,modifiers=[],x=np.eye(3,dtype=np.float32),f=np.array([[0,1,2]]),
             w=np.ones(3,np.float32))
        o.as_pointer=lambda:id(o)
        return o
    cage,target,proxy=obj("cage"),obj("target"),obj("body proxy")
    it=NS(cage_obj=cage,target_body_obj=target,pin_vgroup="pin",target_vgroup="active")
    cfg=NS(cloth_items=[],soft_items=[it],proxy_collider=proxy,body_object=target,
           frame_start=1,body_contact_radius=.002,short_tet_contact_filter=False)
    scene=NS(frame_current=7,frame_subframe=.25)
    def set_frame(frame,subframe=0):
        scene.frame_current,scene.frame_subframe=frame,subframe
    scene.frame_set=set_frame
    ctx=NS(scene=scene,evaluated_depsgraph_get=lambda:None)
    mod=types.ModuleType(pkg.__name__+".exporter")
    def evaluate(o,*_,**__):
        assert scene.frame_current==1
        return o.x.copy(),None,o.f.copy()
    mod._eval_object_world_nedo=evaluate
    monkeypatch.setitem(sys.modules,mod.__name__,mod)
    mods=types.ModuleType(pkg.__name__+".proxy_collider")
    mods.disable_export_modifiers=lambda objs:[]
    mods.restore_modifiers=lambda saved:None
    monkeypatch.setitem(sys.modules,mods.__name__,mods)
    monkeypatch.setattr(import_module(pkg.__name__+".cloth_controls"),"_weights",lambda o,g:o.w)
    def snapshot():
        parts,cages=bp._scene_snapshot(ctx,cfg)
        assert (scene.frame_current,scene.frame_subframe)==(7,.25)
        res=bp.assess_snapshot_budget(parts,cages,.01,wait_s=2)
        assert res["state"]=="COMPLETE" and res["cages"]==["cage"]
        assert res["scope"]=="cloth_and_cage_surface_estimate" and res["elapsed_s"]>=0
        assert res["estimate_only"] and not res["scene_verified"]
        return res["snapshot_version"]
    base=snapshot()
    try:
        assert snapshot()==base
        for o,attr in ((cage,"x"),(cage,"f"),(cage,"w"),(target,"x"),(target,"w"),
                       (target,"f"),(proxy,"x"),(proxy,"f")):
            data=getattr(o,attr)
            old=data.copy()
            if attr=="f":
                data[0]=old[0,::-1]
            else:
                data.flat[0]+=.125
            assert snapshot()!=base
            data[:]=old
            assert snapshot()==base
        cfg.short_tet_contact_filter=True
        assert snapshot()!=base
        cfg.short_tet_contact_filter=False
        cfg.body_contact_radius=.003
        assert snapshot()!=base
    finally:
        bp.invalidate_budget()

@pytest.mark.parametrize("jitter",[0.,.003,.012])
def test_cell_bound_never_exceeds_exact_filtered_ee(jitter):
    # Intersecting but disconnected islands, including extreme near-boundary
    # float32 values. Independent full oracle checks actual pair orientation.
    from nedo_hybrid.broadphase_budget import count_broadphase_candidates
    rng=np.random.default_rng(273)
    centers=rng.uniform(-jitter,jitter,(60,1,3)).astype(np.float32)
    tri=np.array([[-.002,0,0],[.002,0,0],[0,.003,0]],np.float32)
    x=(centers+tri).reshape(-1,3)
    x[0,0]=np.nextafter(np.float32(-.01),np.float32(1.0))
    f=np.arange(len(x)).reshape(-1,3)
    e=bp._edges(f,len(x))
    for edges in (e,e[::-1]):
        vt,ee=exact_keys(x,f,edges)
        oracle=count_broadphase_candidates(x,f,edges,vt,ee,.01)
        lower=bp._certified_ee_lower(x,edges,np.float32(.01),500_000)
        assert 0<=lower<=oracle.ee_total
        if jitter==0.: assert lower>1000

def test_expired_outer_deadline_never_waits_or_admits(monkeypatch):
    import time
    gate=threading.Event()
    def calc(*args):
        assert gate.wait(2)
        return bp._state("COMPLETE","calculated")
    bp.invalidate_budget()
    monkeypatch.setattr(bp,"_calculate",calc)
    try:
        r=bp.assess_snapshot_budget([],(),.01,wait_s=1,deadline=time.monotonic()-1)
        assert r["state"]=="PENDING"
        gate.set()
        r=bp.assess_snapshot_budget([],(),.01,wait_s=1)
        assert r["state"]=="COMPLETE"
    finally:
        gate.set();bp.invalidate_budget()


def edit_cage(name,x,f):
    return (name,bp._fingerprint(name,x,f),x.copy(),f.copy())

def test_legal_soft_only_and_coupled_are_estimates_not_failed():
    x,f,_=grid(2,.02)
    c1=edit_cage("Left",x,f);c2=edit_cage("Right",x+.001,f)
    soft=bp._calculate([], (c1,c2),.01,None)
    assert soft["state"]=="COMPLETE" and not soft["near_limit"] and soft["estimate_only"]
    assert soft["scope"]=="cloth_and_cage_surface_estimate" and not soft["scene_verified"]
    assert soft["contributions"]["EE"]["inter_cage"]>0 and soft["cloth_exact"]=={"vt":0,"ee":0}
    coupled=bp._calculate([("cloth",x,f,())], (c1,c2),.01,None)
    assert coupled["state"]=="COMPLETE" and not coupled["near_limit"]
    for k in ("EE","VT"):
        assert coupled["contributions"][k]["cloth_cage"]>0
        assert sum(coupled["contributions"][k].values())==coupled[k.lower()]

def test_editable_hops_only_remove_same_cage_and_match_graph_oracle():
    from nedo_hybrid.broadphase_budget import count_broadphase_candidates
    x,f,_=grid(4,.002)
    parts=[("cloth",x,f,())]
    xx,ff,ee,own,names=bp._cloth_surface(parts)
    base=bp.count_solver_budget(xx,ff,ee,.01,owners=own,names=names)
    n=len(xx); pairs=[(x,f),(x+.0005,f)]
    X=np.concatenate([xx,*[v for v,g in pairs]])
    F=np.concatenate([ff,*[g+(i+1)*n for i,(v,g) in enumerate(pairs)]])
    E=np.concatenate([ee,*[bp._edges(g,n)+(i+1)*n for i,(v,g) in enumerate(pairs)]])
    O=np.repeat([0,1,2],n); last=None
    for hops in (1,4,6):
        z=bp._count_surface(X,F,E,.01,owners=O,names=["cloth","A","B"],cage_start=1,
            known_cloth=base,edit_hops=hops,early_exit_above=None)
        adj=np.eye(len(X),dtype=bool);adj[E[:,0],E[:,1]]=True;adj[E[:,1],E[:,0]]=True
        near=adj.copy()
        for _ in range(hops-1):
            near[n:,n:]=near[n:,n:]@adj[n:,n:]
        vt=np.flatnonzero(near[:,F].any(2))
        ee_adj=near[E[:,None,:,None],E[None,:,None,:]].any((2,3));np.fill_diagonal(ee_adj,False)
        ref=count_broadphase_candidates(X,F,E,vt,np.flatnonzero(ee_adj),.01)
        assert (z["vt"],z["ee"])==(ref.vt_total,ref.ee_total)
        cur=z["contributions"]
        if last is not None:
            for k in ("EE","VT"):
                for domain in ("cloth_cloth","cloth_cage","inter_cage"):
                    assert cur[k].get(domain,0)==last[k].get(domain,0)
                assert cur[k].get("same_cage",0)<=last[k].get("same_cage",0)
        last=cur

def test_editable_estimate_near_or_over_is_warning_only(monkeypatch):
    x,f,_=grid(2,.001); ca=edit_cage("L",x,f);cb=edit_cage("R",x+.0001,f)
    # Cross-cage counts cannot be reduced by same-cage filtering.
    probe=bp._calculate([], (ca,cb),.01,None)
    peak=max(probe["vt"],probe["ee"])
    monkeypatch.setattr(bp,"AMD_PAIR_TARGET",peak)
    near=bp._calculate([], (ca,cb),.01,None)
    assert near["state"]=="COMPLETE" and near["near_limit"] and not near["estimate_exceeds_capacity"]
    monkeypatch.setattr(bp,"AMD_PAIR_TARGET",10);monkeypatch.setattr(bp,"AMD_PAIR_CAPACITY",22)
    high=bp._calculate([], (ca,cb),.01,None)
    assert high["state"]=="COMPLETE" and high["near_limit"] and high["estimate_exceeds_capacity"]
    assert high["policy_a_hops_tried"]==[1,4,6]
    assert "solver" in high["message"] and not high["scene_verified"]

def test_dense_cloth_plus_editable_cage_remains_hard_error():
    x,f,_=grid(80,.001)
    cx,cf,_=grid(2,.001)
    r=bp._calculate([("garment",x,f,())],(edit_cage("cage",cx,cf),),.01,None)
    assert r["state"]=="EXCEEDED" and r["ee"]>=524289 and r["scope"]=="cloth_only_lower_bound"

def test_negative_probe_never_reuses_cloth_clearance_for_cages(monkeypatch):
    from types import SimpleNamespace as NS
    import time
    ctx=NS()
    o=NS(type="MESH",name="main",data=NS(vertices=range(6000),polygons=range(2)))
    settings=NS(cloth_items=[NS(obj=o)],soft_items=[object()],cloth_contact_radius=.0015)
    x,f,_=grid(3)
    captured=[]
    def snapshot(context,st,*,probe_names=None):
        captured.append(probe_names)
        return ([("main",x.copy(),f.copy(),())],
                () if probe_names else (edit_cage("soft",x,f),))
    monkeypatch.setattr(bp,"_scene_snapshot",snapshot)
    bp.invalidate_budget()
    try:
        handle=bp.prime_cloth_rejection(ctx,settings)
        assert bp.confirmed_cloth_rejection(handle,deadline=time.monotonic()+2) is None
        result=bp.assess_scene_budget(ctx,settings,cloth_probe=handle)
        for i in range(6):
            if result["state"]!="PENDING":break
            result=bp.assess_scene_budget(ctx,settings,cloth_probe=handle)
        assert result["state"]=="COMPLETE" and result["scope"]=="cloth_and_cage_surface_estimate"
        assert captured[0]=={"main"} and None in captured
        # Changed cloth F0 invalidates even though counts and names stay fixed.
        x[0,2]+=.002
        changed=bp.prime_cloth_rejection(ctx,settings)
        assert changed[0]!=handle[0]
        assert bp.confirmed_cloth_rejection(handle,deadline=time.monotonic()) is None
    finally:
        bp.invalidate_budget()

def test_confirmed_negative_omits_cage_reads_and_reports_only_lower_bound(monkeypatch):
    from types import SimpleNamespace as NS
    import time
    x,f,_=grid(80,.001);o=NS(type="MESH",name="main",data=NS(vertices=x,polygons=f))
    st=NS(cloth_items=[NS(obj=o)],soft_items=[object()],cloth_contact_radius=.0015)
    def only_cloth(context,settings,*,probe_names=None):
        assert probe_names=={"main"}  # expensive cage, target and body data not needed for this proof
        return [("main",x,f,())],()
    monkeypatch.setattr(bp,"_scene_snapshot",only_cloth)
    bp.invalidate_budget()
    try:
        h=bp.prime_cloth_rejection(None,st)
        hard=bp.confirmed_cloth_rejection(h,deadline=time.monotonic()+5)
        assert hard["state"]=="EXCEEDED" and hard["scope"]=="cloth_only_lower_bound"
        assert hard["lower_bound"]["VT"] and hard["ee"]==524289
        st.soft_items.append(object())  # adding a cage cannot undo the cloth-only proof
        assert bp.prime_cloth_rejection(None,st) is h
    finally:
        bp.invalidate_budget()
