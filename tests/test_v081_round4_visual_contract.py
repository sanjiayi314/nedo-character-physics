# SPDX-License-Identifier: Apache-2.0
"""Recovery and explicit visual endpoint contracts (does not emulate native physics)."""
from pathlib import Path
import importlib.util
import sys
from types import SimpleNamespace
import pytest

path = Path(__file__).parents[1]/"blender_nedo"/"cloth_proxy.py"
spec = importlib.util.spec_from_file_location("r4_pkg.cloth_proxy", path)
cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)


def test_explicit_tie_reference_roundtrip_and_graph_rules():
    rows={"cord":[{"object":"Eye","vertex_group":"Rim"}]}
    assert cp._normalize_tie_anchors(rows, ["cord"], ["rim"]) == rows
    assert cp._normalize_tie_anchors({"cord":[{"object":"Eye"}]},["cord"],[]) == {
        "cord":[{"object":"Eye","vertex_group":""}]}
    assert cp._normalize_tie_anchors(None,["cord"],[]) == {}
    for bad in [[],{"other":[{"object":"Eye"}]},{"cord":[]},{"cord":[{"object":"cord"}]},
                {"cord":[{"object":"rim"}]},{"cord":[{"object":"Eye","position":3}]},
                {"cord":[{"object":"Eye"},{"object":"Eye"}]}]:
        with pytest.raises(ValueError):
            cp._normalize_tie_anchors(bad, ["cord"], ["rim"])


def test_recovery_deletes_stale_scene_receipt_not_mesh():
    class Scene(dict):
        objects={}
    scene=Scene()
    class Mesh(dict):
        name="other"
    retained=Mesh(custom="keep")
    key=cp._RECEIPT_PREFIX+"not-a-live-owner"
    scene[key]=retained
    assert cp.owned_proxy_state(scene)
    assert len(cp._recover_orphan_receipts(scene))==1
    assert not cp.owned_proxy_state(scene)
    assert dict(retained)=={"custom":"keep"}


def test_invalid_receipt_stops_even_soft_only_preflight():
    class Scene(dict):
        objects={}
    sc=Scene({cp._RECEIPT_PREFIX+"orphan":None})
    with pytest.raises(ValueError, match="restore_cloth_sources"):
        cp.assert_owned_solver_receipts(SimpleNamespace(scene=sc), SimpleNamespace(cloth_items=[]))
    cp._recover_orphan_receipts(sc)
    cp.assert_owned_solver_receipts(SimpleNamespace(scene=sc), SimpleNamespace(cloth_items=[]))


def test_unsaved_visual_root_uses_importer_temp_not_cwd(monkeypatch,tmp_path):
    def resolve(st,outbox):
        assert outbox.parent.name!="outbox"
        return tmp_path/st.cache_dir[2:]
    monkeypatch.setitem(sys.modules,"bpy", SimpleNamespace(data=SimpleNamespace(filepath="")))
    monkeypatch.setitem(sys.modules,"r4_pkg.importer", SimpleNamespace(_resolve_local_cache_root=resolve))
    cfg=SimpleNamespace(cache_dir="//nested/NeDO")
    assert cp.resolve_visual_cache_root(cfg)==tmp_path/"nested"/"NeDO"
    for bad in ("//../wrong","//C:/wrong","relative", "   "):
        cfg.cache_dir=bad
        with pytest.raises(ValueError):
            cp.resolve_visual_cache_root(cfg)


def test_precheck_refuses_shared_consumer_and_duplicate_slots_before_cleanup():
    class Mesh(dict):
        type="MESH"; name="proxy"
        users_scene=[]
        def __bool__(self): return True  # RNA ID exists even with no custom properties.
    class Objects(list):
        def __contains__(self,x):
            return any(ob.name==x for ob in self) if isinstance(x,str) else list.__contains__(self,x)
    class Scene(dict): pass
    scene=Scene(); hi=Mesh(); hi.name="source"
    proxy=Mesh({cp._OWNER:"a"*32,cp._SRC:hi,cp._META:"{}"})
    scene.objects=Objects((proxy,hi)); key=cp._RECEIPT_PREFIX+"a"*32; scene[key]=proxy
    st=SimpleNamespace(is_running=False,cloth_items=[SimpleNamespace(obj=proxy)])
    assert cp.precheck_owned_restore(SimpleNamespace(scene=scene),st)==[proxy]
    hi.users_scene=[scene,object()]
    with pytest.raises(ValueError,match="multiple scenes"):
        cp.precheck_owned_restore(SimpleNamespace(scene=scene),st)
    assert scene[key] is proxy and st.cloth_items[0].obj is proxy
    hi.users_scene=[]; st.cloth_items.append(SimpleNamespace(obj=proxy))
    with pytest.raises(ValueError, match="duplicate"):
        cp.precheck_owned_restore(SimpleNamespace(scene=scene),st)
    assert scene[key] is proxy and len(st.cloth_items)==2


def test_bind_cloth_followers_rejects_body_anchor_and_refreshes_high_signature(monkeypatch):
    import numpy as np

    class Mod:
        def __init__(self,name,mtype,uid=1,**kw):
            self.name=name; self.type=mtype; self.persistent_uid=uid
            self.show_viewport=True; self.show_render=True
            for k,v in kw.items(): setattr(self,k,v)

    class Mods(list):
        def get(self,name,default=None):
            return next((m for m in self if m.name==name),default)
        def remove(self,m):
            super().remove(m)

    class Mesh(dict):
        __eq__=object.__eq__
        __hash__=object.__hash__
        def __init__(self,name,**kw):
            super().__init__(**kw); self.name=name
            self.modifiers=Mods(); self.vertex_groups={}
            self.data=SimpleNamespace(shape_keys=None)
        def __bool__(self): return True

    owner="e"*32
    high=Mesh("High")
    proxy=Mesh("Proxy",**{cp._OWNER:owner,cp._SRC:high})
    body=Mesh("Body")
    tie=Mesh("Tie")
    objects={ob.name:ob for ob in (high,proxy,body,tie)}
    scene=SimpleNamespace(frame_current=1,frame_subframe=0.0,
                          frame_set=lambda f,subframe=0.0: setattr(scene,"frame_current",f) or setattr(scene,"frame_subframe",subframe))
    vl=SimpleNamespace(objects=SimpleNamespace(active=None),update=lambda:None)
    ctx=SimpleNamespace(scene=scene,view_layer=vl,selected_objects=[])
    st=SimpleNamespace(body_object=body,cloth_items=[SimpleNamespace(obj=proxy)],soft_items=[])
    state={"bound":False,"guard":False,"changed":False,"bind_calls":0}

    monkeypatch.setitem(sys.modules,"bpy",SimpleNamespace(path=SimpleNamespace(abspath=lambda p:p)))
    monkeypatch.setitem(sys.modules,"r4_pkg.deep_preflight",SimpleNamespace(find_triangle_intersections=lambda *a,**k:[]))
    monkeypatch.setattr(cp,"_locate",lambda *a:(high,proxy))
    monkeypatch.setattr(cp,"_validate",lambda *a:{})
    monkeypatch.setattr(cp,"_local_obj",lambda c,name:objects[name])
    monkeypatch.setattr(cp,"_weights",lambda ob,vg:np.array([1.0],dtype=np.float32))
    monkeypatch.setattr(cp,"_arrays",lambda m:(np.zeros((0,3),dtype=np.float32),np.zeros((0,3),dtype=np.int32)))
    monkeypatch.setattr(cp,"_cache_signature",lambda p,b:[[],[]])
    monkeypatch.setattr(cp,"_get_cache",lambda p:None)
    monkeypatch.setattr(cp,"_driver_anchors",lambda *a:{"ok":True})
    monkeypatch.setattr(cp,"_undo",lambda *a,**k:[])

    def fake_sig(*a):
        if state["changed"]:
            return "sig_changed"
        if state["guard"]:
            return "sig_post_guard"
        return "sig_post_bind" if state["bound"] else "sig_pre_bind"

    def fake_bind(c,s,p,h,new,omit=()):
        state["bind_calls"]+=1
        state["bound"]=True
        m=Mod("NeDO_ClothFollow_"+owner[:8],"SURFACE_DEFORM",uid=7,is_bound=True,target=p)
        h.modifiers.append(m)
        cp._owned_mod(new,p,h,m)

    monkeypatch.setattr(cp,"_tie_reference_signature",fake_sig)
    monkeypatch.setattr(cp,"_bind_high",fake_bind)

    # Minor #1 (part B): reject body anchor upfront before PENDING_CACHE / _bind_high.
    with pytest.raises(ValueError,match="body"):
        cp.bind_cloth_followers(ctx,st,proxy.name,soft_tie_names=["Tie"],
                                soft_tie_anchors={"Tie":[{"object":"Body"}]},
                                anti_poke_through_mm=0.0)
    assert state["bind_calls"]==0 and cp._HISTORY not in proxy

    # Medium #3: high as tie anchor refreshes stored signature post-bind.
    first=cp.bind_cloth_followers(ctx,st,proxy.name,soft_tie_names=["Tie"],
                                  soft_tie_anchors={"Tie":[{"object":"High"}]},
                                  anti_poke_through_mm=0.0)
    assert first["status"]=="PENDING_CACHE" and state["bind_calls"]==1
    assert json_loads_sig(proxy[cp._HISTORY])[-1]=="sig_post_bind"

    second=cp.bind_cloth_followers(ctx,st,proxy.name,soft_tie_names=["Tie"],
                                   soft_tie_anchors={"Tie":[{"object":"High"}]},
                                   anti_poke_through_mm=0.0)
    assert second["already_bound"] is True and state["bind_calls"]==1

    # Genuinely changing high later still invalidates the signature and re-stages.
    state["changed"]=True
    third=cp.bind_cloth_followers(ctx,st,proxy.name,soft_tie_names=["Tie"],
                                  soft_tie_anchors={"Tie":[{"object":"High"}]},
                                  anti_poke_through_mm=0.0)
    assert third.get("already_bound") is not True and third["reused_high_driver"] is True
    assert json_loads_sig(proxy[cp._HISTORY])[-1]=="sig_changed"

    fourth=cp.bind_cloth_followers(ctx,st,proxy.name,soft_tie_names=["Tie"],
                                   soft_tie_anchors={"Tie":[{"object":"High"}]},
                                   anti_poke_through_mm=0.0)
    assert fourth["already_bound"] is True


def json_loads_sig(raw):
    import json
    return json.loads(raw)["signature"]
