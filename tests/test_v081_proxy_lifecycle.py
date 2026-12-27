# SPDX-License-Identifier: Apache-2.0
"""Owned garment recovery, scheduling and ordinary display refresh contracts (no GPU)."""
from importlib import import_module
from types import SimpleNamespace as NS
from unittest.mock import Mock
import json
import numpy as np
from test_llm_api_parity import addon, _make_ctx, _make_settings
from test_v081_amd_budget import bp, grid
from test_blender_amd_verified_rebind import modules, completed, invoke


def test_new_dense_cloth_request_releases_the_old_full_geometry_worker(monkeypatch):
    class Pool:
        jobs=[]
        def submit(self,*args):
            self.jobs.append(args)
            return Mock()
    import threading
    mesh=NS(type="MESH", name="big", data=NS(vertices=range(6000),polygons=range(2)))
    st=NS(cloth_items=[NS(obj=mesh)],soft_items=[object()],cloth_contact_radius=.0015)
    x,f,_=grid(3);snapshot=lambda *a,**k:([("big",x,f,())],[])
    monkeypatch.setattr(bp,"_scene_snapshot",snapshot)
    pool=Pool();monkeypatch.setattr(bp,"_POOL",pool)
    future=Mock();flag=threading.Event()
    monkeypatch.setattr(bp,"_last",(b"old",future,flag,0.))
    monkeypatch.setattr(bp,"_probe_last",None)
    probe=bp.prime_cloth_rejection(None,st)
    assert flag.is_set() and bp._last is None
    future.cancel.assert_called_once()
    assert probe==bp.prime_cloth_rejection(None,st) and len(pool.jobs)==1


def test_visual_refresh_is_downstream_only_of_successful_verified_manual_bind(completed,monkeypatch):
    d=completed
    before=len(d.t.modifiers);removed=d.t.modifiers.get("NeDO_SoftBody_Cache")
    assert removed is not None;d.t.modifiers.remove(removed)
    seen=[]
    def refresh(context,s):
        assert len(d.t.modifiers)==before
        assert d.t.modifiers.get("NeDO_SoftBody_Cache") is not None
        seen.append((context,s))
        return ["visual-only refresh"]
    monkeypatch.setattr(d.importer,"refresh_visual_followers",refresh)
    ret,row=invoke(d)
    assert ret=={"FINISHED"} and row["visual_followers"]==["visual-only refresh"]
    assert row["newly_bound_caches"]==1 and row["worker_started"] is False and len(seen)==1


def test_clear_operator_reports_error_and_no_false_success(addon,monkeypatch):
    s=_make_settings(is_running=True);ctx=_make_ctx(s);op=addon.operators.NEDO_OT_clear_caches();op.report=Mock()
    assert op.execute(ctx)=={"CANCELLED"}
    row=json.loads(s.last_report_json);assert row["ok"] is False and "active solver" in row["error"]
    assert op.report.call_args.args[0]=={"ERROR"}


def test_both_workflows_expose_recovery_even_after_the_last_slot(addon,monkeypatch):
    ui=import_module(addon.__name__+".ui");monkeypatch.setattr(ui,"tr",lambda c,key:key)
    state={};scene=NS(keys=lambda:state.keys(),objects=[])
    class Layout:
        def __init__(self,root=None,parent=None):
            self.root=root if root is not None else [];self.parent=parent;self.enabled=True
        def row(self,**kw):return Layout(self.root,self)
        def op_enabled(self):return self.enabled and (self.parent is None or self.parent.op_enabled())
        def operator(self,name,**kw):self.root.append((name,self.op_enabled()))
    for slots,receipt,running,want_undo in [(0,False,False,False),(0,True,False,True),(1,True,True,False)]:
        state.clear()
        if receipt:state["nedo_cloth_proxy_ref_"+"a"*32]=object()
        l=Layout();st=NS(cloth_items=list(range(slots)),is_running=running)
        ui._draw_cloth_proxy_tools(l,NS(scene=scene),st)
        assert dict(l.root)=={"nedo.build_cloth_sim_proxy":bool(slots) and not running,
                              "nedo.bind_cloth_followers":bool(slots) and not running,
                              "nedo.restore_cloth_sources":want_undo}


def test_broken_and_duplicate_proxy_slot_removal_breaks_deadlock_while_protecting_healthy(addon):
    cp=import_module(addon.__name__+".cloth_proxy")
    ops=import_module(addon.__name__+".operators")

    class Obj(dict):
        type="MESH"; users_scene=[]
        def __init__(self,name,**kw):
            super().__init__(**kw); self.name=name
        def __bool__(self): return True

    class Objects(list):
        def __contains__(self,x):
            return any(ob.name==x for ob in self) if isinstance(x,str) else list.__contains__(self,x)

    def make_proxy(name,owner,slot_idx,high,meta=None):
        data={cp._OWNER:owner,cp._SRC:high}
        if meta is not None:
            data[cp._META]=meta
        else:
            data[cp._META]=json.dumps({"slot":slot_idx})
        return Obj(name,**data)

    high_a=Obj("HighA"); high_b=Obj("HighB")
    p_a=make_proxy("ProxyA","a"*32,0,high_a)
    p_b=make_proxy("ProxyB","b"*32,1,high_b)
    scene=dict()
    scene[cp._RECEIPT_PREFIX+"a"*32]=p_a
    scene[cp._RECEIPT_PREFIX+"b"*32]=p_b
    scene_ns=NS(keys=scene.keys,objects=Objects([p_a,p_b,high_b]))  # high_a deleted!
    st=NS(is_running=False,cloth_items=[NS(obj=p_a),NS(obj=p_b)])
    ctx=NS(scene=scene_ns)

    # Deleted-source slot A can be removed; healthy slot B stays protected.
    assert ops._cloth_layout_guard(ctx,st,first_removed=0)==""
    assert "Restore" in ops._cloth_layout_guard(ctx,st,first_removed=1)
    # Active job still blocks even invalid slot removal.
    st.is_running=True
    assert "active solver" in ops._cloth_layout_guard(ctx,st,first_removed=0)
    st.is_running=False

    # Corrupted _META slot can also be removed.
    p_bad=make_proxy("ProxyBad","c"*32,0,high_b,meta="{bad")
    scene_c={cp._RECEIPT_PREFIX+"c"*32:p_bad}
    ctx_c=NS(scene=NS(keys=scene_c.keys,objects=Objects([p_bad,high_b])))
    st_c=NS(is_running=False,cloth_items=[NS(obj=p_bad)])
    assert ops._cloth_layout_guard(ctx_c,st_c,first_removed=0)==""

    # Duplicate slots: [p_a(slot=0), p_a] -> either removable.
    scene_d={cp._RECEIPT_PREFIX+"a"*32:p_a}
    ctx_d=NS(scene=NS(keys=scene_d.keys,objects=Objects([p_a,high_a])))
    st_d=NS(is_running=False,cloth_items=[NS(obj=p_a),NS(obj=p_a)])
    assert ops._cloth_layout_guard(ctx_d,st_d,first_removed=0)==""
    assert ops._cloth_layout_guard(ctx_d,st_d,first_removed=1)==""

    # Duplicate spanning a healthy slot: [p_a(slot=0), p_b(slot=1), p_a].
    scene_e={cp._RECEIPT_PREFIX+"a"*32:p_a,cp._RECEIPT_PREFIX+"b"*32:p_b}
    ctx_e=NS(scene=NS(keys=scene_e.keys,objects=Objects([p_a,p_b,high_a,high_b])))
    st_e=NS(is_running=False,cloth_items=[NS(obj=p_a),NS(obj=p_b),NS(obj=p_a)])
    assert "duplicate" in ops._cloth_layout_guard(ctx_e,st_e,first_removed=0).lower()
    assert "#3" in ops._cloth_layout_guard(ctx_e,st_e,first_removed=0)
    assert "Restore" in ops._cloth_layout_guard(ctx_e,st_e,first_removed=1)
    assert ops._cloth_layout_guard(ctx_e,st_e,first_removed=2)==""

    # Duplicate where recorded slot is after another healthy slot: [p_a(slot=2), p_b(slot=1), p_a].
    p_a2=make_proxy("ProxyA2","d"*32,2,high_a)
    scene_f={cp._RECEIPT_PREFIX+"d"*32:p_a2,cp._RECEIPT_PREFIX+"b"*32:p_b}
    ctx_f=NS(scene=NS(keys=scene_f.keys,objects=Objects([p_a2,p_b,high_a,high_b])))
    st_f=NS(is_running=False,cloth_items=[NS(obj=p_a2),NS(obj=p_b),NS(obj=p_a2)])
    assert ops._cloth_layout_guard(ctx_f,st_f,first_removed=0)==""
    assert "duplicate" in ops._cloth_layout_guard(ctx_f,st_f,first_removed=2).lower()


def test_preflight_proxy_button_disabled_while_running_and_i18n_entry_exists(addon,monkeypatch):
    ui=import_module(addon.__name__+".ui")
    i18n=import_module(addon.__name__+".i18n")
    zh,en=i18n._STRINGS["issue_CLOTH_PROXY_RECEIPT_MISMATCH"]
    assert zh.strip() and en.strip() and zh!=en
    monkeypatch.setattr(ui,"tr",lambda c,key:key)
    class Op: pass
    class Layout:
        def __init__(self,ops=None,parent=None):
            self.ops=ops if ops is not None else []; self.parent=parent; self.enabled=True
        def box(self): return Layout(self.ops,self)
        def column(self,**kw): return Layout(self.ops,self)
        def row(self,**kw): return Layout(self.ops,self)
        def label(self,**kw): pass
        def op_enabled(self): return self.enabled and (self.parent is None or self.parent.op_enabled())
        def operator(self,name,**kw):
            self.ops.append((name,self.op_enabled()))
            return Op()
    issues=[{"code":"AMD_BROADPHASE_EXCEEDED","severity":"error","target":"ClothA","message":"over limit","can_auto_fix":False}]
    for running in (False,True):
        l=Layout()
        st=NS(cloth_items=[NS(obj=NS(name="ClothA"))],is_running=running,last_preflight_issues_json=json.dumps(issues))
        ui._draw_preflight_issues(l,NS(),st)
        assert l.ops==[("nedo.build_cloth_sim_proxy",not running)]

