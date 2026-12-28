"""M4 deterministic actual triangle attachment roles, transport and clearance."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest
from test_llm_api_parity import addon, _make_ctx, _make_settings
ROOT=Path(__file__).resolve().parents[1]
def load(name):
    spec=importlib.util.spec_from_file_location('m4_'+name,ROOT/'blender_nedo'/(name+'.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
roles=load('garment_roles');transfer=load('garment_transfer');deep=load('deep_preflight')

def obj(name):
    return NS(name=name,vertex_groups={},data=NS(vertices=[NS(groups=[]) for _ in range(20)]))

def test_exact_sock_role_and_rigid_retained_for_review():
    opts=dict(boundary_edges=2,height_m=.3,legacy_candidate=True)
    rows=[roles.classify_blender_garment(obj(n),**opts) for n in ['Xmas_Stocking_L','Xmas_Sock_R','XmasБell','Xmas_Bust_Bell','Bodice']]
    r=roles.partition_garments(rows)
    assert [x['name'] for x in r['skin_conform_candidates']]==['Xmas_Stocking_L','Xmas_Sock_R']
    assert [x['name'] for x in r['rigid_accessory_candidates']]==['Xmas_Bust_Bell']
    assert all(x['binding_verified'] is False for x in r['attachment_review_candidates'])
    assert set(r['sim_names'])=={'Bodice','XmasБell'}
    assert roles.garment_name_head('Stocking_Cuff')=='rigid'
    assert roles.garment_name_head('socked_mesh') is None
    assert roles.classify_blender_garment(obj('Sock'),self_intersections=1,**opts)['garment_role']==roles.EXCLUDED_DIRTY

def test_actual_parent_frame_rest_rigid_rotation_and_skin_deformation():
    p=np.array([[0.,0.,0.],[.03,0.,0.],[0.,.03,0.]])
    t=np.array([[0,1,2]])
    src=np.array([[.004,.005,.002],[.005,.006,.004],[.006,.005,.003]])
    for rigid in (False,True):
        w=transfer.build_triangle_frame_binding(p,t,src,rigid_anchor=src[0] if rigid else None)
        assert np.all(w['bary']>=0);assert w['rest_error_m']<1.e-12
        np.testing.assert_allclose(transfer.apply_triangle_frame_binding(w,p,t),src,atol=1.e-12)
        q=np.array([[0,0,1],[0,1,0],[-1,0,0.]])
        shift=np.array([.08,.03,.04])
        np.testing.assert_allclose(transfer.apply_triangle_frame_binding(w,p@q.T+shift,t),src@q.T+shift,atol=2.e-12)
        p2=p.copy();p2[1,0]*=2;p2[2,2]=.01
        out=transfer.apply_triangle_frame_binding(w,p2,t)
        if rigid:
            np.testing.assert_allclose(np.linalg.norm(out[1:]-out[0],axis=1),np.linalg.norm(src[1:]-src[0],axis=1),atol=1.e-12)
        else:assert np.linalg.norm(out-src)>1.e-3
        with pytest.raises(ValueError,match='identity changed'):
            transfer.apply_triangle_frame_binding(w,p,t[:,::-1])
        with pytest.raises(ValueError,match='Degenerate'):
            transfer.apply_triangle_frame_binding(w,np.zeros_like(p),t)
    other=p+[0,0,.004]
    with pytest.raises(ValueError,match='Ambiguous'):
        transfer.build_triangle_frame_binding(np.vstack((p,other)),np.array([[0,1,2],[3,5,4]]),src[:1])
    with pytest.raises(ValueError,match='away'):
        transfer.build_triangle_frame_binding(p,t,src+.2)

def tetra():
    v=np.array([[0.,0.,0.],[.03,0.,0.],[0.,.03,0.],[0.,0.,.03]])
    return v,np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]])

def test_exact_clearance_threshold_cross_and_closed_inside():
    v=np.array([[0.,0.,0.],[.04,0.,0.],[0.,.04,0.]])
    t=np.array([[0,1,2]])
    # Both surfaces are real triangles; open target has explicitly limited sign scope.
    good=deep.exact_mesh_clearance_gate(v+[0,0,.003],t,v,t,minimum_m=.0025)
    assert good['passed'] and not good['target_closed'] and good['certified_lower_bound_m']==.0025
    bad=deep.exact_mesh_clearance_gate(v+[0,0,.0024],t,v,t,minimum_m=.0025)
    assert not bad['passed'] and bad['distance_m']==pytest.approx(.0024)
    cross=v+np.array([0,0,.001]);cross[1,2]=-.001
    assert not deep.exact_mesh_clearance_gate(cross,t,v,t,minimum_m=.0025)['passed']
    with pytest.raises(ValueError,match='closed'):
        deep.exact_mesh_clearance_gate(v+[0,0,.003],t,v,t,minimum_m=.0025,require_closed=True)
    cage,ct=tetra()
    inside=np.array([[.006,.006,.006],[.008,.006,.006],[.006,.008,.006]])
    rec=deep.exact_mesh_clearance_gate(inside,t,cage,ct,minimum_m=.0025,require_closed=True)
    assert not rec['passed'] and rec['target_closed'] and rec['inside_vertices']==3
    # Edge-edge interior nearest points, no vertex-endpoint shortcut.
    d=deep._paired_segment_distance(np.array([[-.01,0,0.]]),np.array([[.01,0,0.]]),np.array([[0,-.01,.001]]),np.array([[0,.01,.001]]))
    assert d[0]==pytest.approx(.001)

def test_api_explicit_options_and_legacy_defaults(addon,monkeypatch):
    st=_make_settings();ctx=_make_ctx(st)
    import importlib
    proxy=importlib.import_module(addon.api.__package__+'.cloth_proxy')
    calls=[]
    monkeypatch.setattr(addon.api,'ensure_live_preview_stopped',lambda *a,**k:{'ok':True})
    monkeypatch.setattr(proxy,'build_cloth_sim_proxy',lambda *a,**kw:calls.append(kw) or {})
    monkeypatch.setattr(proxy,'bind_cloth_followers',lambda *a,**kw:calls.append(kw) or {})
    monkeypatch.setattr(proxy,'_prevalidate_frame_follower_objects',lambda *a:None)
    addon.api.build_cloth_sim_proxy('Cloth',context=ctx)
    assert 'minimum_rest_clearance_mm' not in calls[-1]
    addon.api.build_cloth_sim_proxy('Cloth',minimum_rest_clearance_mm=2.5,context=ctx)
    assert calls[-1]['minimum_rest_clearance_mm']==2.5
    addon.api.bind_cloth_followers('Cloth',context=ctx)
    assert 'rigid_accessories' not in calls[-1] and 'skin_conform_names' not in calls[-1]
    spec={'Bell':{'parent':'cloth','anchor_vertex_group':'Anchor'}}
    addon.api.bind_cloth_followers('Cloth',rigid_accessories=spec,skin_conform_names=['Sock'],context=ctx)
    assert calls[-1]['rigid_accessories']==spec and calls[-1]['skin_conform_names']==['Sock']



def test_authored_rigid_and_human_report_contract():
    import ast
    opts=dict(boundary_edges=0,height_m=.025,legacy_candidate=True)
    bow=obj('Xmas_Waist_Bow')
    assert roles.classify_blender_garment(bow,**opts)['nominal_role']==roles.FOLLOWER_TRIM
    bow.get=lambda key:roles.RIGID_ACCESSORY if key=='nedo_garment_role' else None
    r=roles.classify_blender_garment(bow,**opts)
    assert r['nominal_role']==roles.RIGID_ACCESSORY and r['binding_verified'] is False
    assert roles.classify_blender_garment(obj('Xmas_Choker'),**opts)['nominal_role']==roles.RIGID_ACCESSORY
    operators=ast.parse((ROOT/'blender_nedo/operators.py').read_text(encoding='utf-8'))
    expected={'classified_garments','follower_candidates','follow_review_candidates','skin_conform_candidates','rigid_accessory_candidates','attachment_review_candidates'}
    assert any(expected<={e.value for e in node.elts if isinstance(e,ast.Constant) and isinstance(e.value,str)}
               for node in ast.walk(operators) if isinstance(node,ast.Tuple))


def test_invalid_new_m4_api_values_do_not_stop_live(addon,monkeypatch):
    api=addon.api;ctx=_make_ctx(_make_settings())
    from unittest.mock import Mock
    stop=Mock(return_value={'ok':True})
    monkeypatch.setattr(api,'ensure_live_preview_stopped',stop)
    for bad in [2.4,True,'2.5',float('nan'),float('inf')]:
        with pytest.raises(ValueError):api.build_cloth_sim_proxy('Cloth',minimum_rest_clearance_mm=bad,context=ctx)
    for bad in [{'rigid_accessories':[]},{'rigid_accessories':{'Bell':{'parent':'guess'}}},
                {'skin_conform_names':'Sock'},{'skin_conform_names':''},
                {'skin_conform_names':['Sock'],'rigid_accessories':{'Sock':{'parent':'body'}}}]:
        with pytest.raises(ValueError):api.bind_cloth_followers('Cloth',context=ctx,**bad)
    assert stop.call_count==0


def test_measured_dirty_skin_retained_in_review():
    import ast
    tree=ast.parse((ROOT/'blender_nedo/operators.py').read_text(encoding='utf-8'))
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_classified_with_triage')
    scope={}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<triage>','exec'),scope)
    row=roles.classify_blender_garment(obj('Sock'),boundary_edges=1,height_m=.4,self_intersections=0)
    changed=scope['_classified_with_triage'](row,{'self_intersections':2})
    assert changed['garment_role']==roles.EXCLUDED_DIRTY
    assert changed['diagnostics']['self_intersections']==2 and 'rest_self_intersection' in changed['role_reasons']
    assert roles.partition_garments([changed])['attachment_review_candidates']==[changed]


def test_new_m4_actual_object_precheck_before_stop(addon,monkeypatch):
    import importlib
    from unittest.mock import Mock
    api=addon.api;ctx=_make_ctx(_make_settings())
    cp=importlib.import_module(api.__package__+'.cloth_proxy')
    stop=Mock(return_value={'ok':True})
    monkeypatch.setattr(api,'ensure_live_preview_stopped',stop)
    # Use real prevalidation, with a controlled absent-object lookup.
    def missing(*a):raise ValueError('No scene mesh')
    monkeypatch.setattr(cp,'_locate',missing)
    with pytest.raises(ValueError,match='No scene mesh'):
        api.bind_cloth_followers('NoSuchProxy',context=ctx,skin_conform_names=['Sock'])
    assert stop.call_count==0


def _scene_mesh(name, *, verts=48, faces=48, height=0.2, boundary=0, has_arm=False,
                props=None, collection="Scene", near_targets=()):
    props = dict(props or {})
    mesh = NS(
        vertices=[NS(groups=[], co=(0.0, 0.0, 0.0)) for _ in range(verts)],
        polygons=[NS() for _ in range(faces)],
        shape_keys=None,
    )
    mods = [NS(type="ARMATURE", object=NS(name="Rig"))] if has_arm else []
    o = NS(
        name=name,
        type="MESH",
        data=mesh,
        modifiers=mods,
        vertex_groups={},
        parent=None,
        users_collection=[NS(name=collection)],
        _height=height,
        _boundary=boundary,
        _near_targets=set(near_targets),
    )
    o.get = lambda key, default=None: props.get(key, default)
    return o


def _run_inspect_scene(addon, monkeypatch, objects, *, body_object=None):
    import importlib
    api = addon.api
    gr = importlib.import_module(api.__package__ + ".garment_roles")
    monkeypatch.setattr(api, "_is_helper_mesh", lambda o: False)
    monkeypatch.setattr(api, "inspect_mesh_manifold", lambda data: (
        next(o._boundary for o in objects if o.data is data), 0, len(data.polygons)
    ))
    monkeypatch.setattr(api, "_world_z_span", lambda o: (0.0, o._height, o._height))
    monkeypatch.setattr(api, "_detect_rig_convention", lambda o: "GENERIC")
    monkeypatch.setattr(api, "detect_anatomical_vgroups", lambda *a, **kw: [])
    monkeypatch.setattr(api, "_build_world_bvh", lambda o: o.name if o is not None else None)
    monkeypatch.setattr(
        api,
        "_surface_proximity_ratio",
        lambda o, target_name, **kw: 0.95 if target_name in o._near_targets else 0.0,
    )
    monkeypatch.setattr(gr, "_rest_measure", lambda ctx, o: {"self_intersections": 0, "self_intersections_capped": False})
    settings = _make_settings(body_object=body_object)
    scene = NS(
        nedo_settings=settings,
        objects=objects,
        unit_settings=NS(scale_length=1.0),
        frame_start=1,
        frame_end=120,
        frame_current=1,
    )
    ctx = NS(scene=scene, view_layer=NS(update=lambda: None))
    return api._inspect_scene_impl(ctx, scene, settings)


def test_scene_discovery_admits_authored_secondary_and_rigid_without_polluting_legacy(addon, monkeypatch):
    body = _scene_mesh("Hero_Body", verts=500, faces=500, height=1.70, boundary=0, has_arm=True)
    dress = _scene_mesh("Silk_Dress", verts=300, faces=300, height=0.90, boundary=40, near_targets={"Hero_Body"})
    objects = [
        body,
        dress,
        _scene_mesh("Gold_Ring", verts=32, faces=32, height=0.02, boundary=0, near_targets={"Hero_Body", "Silk_Dress"}),
        _scene_mesh("Character_Cuff", verts=48, faces=48, height=0.03, boundary=0, near_targets={"Hero_Body", "Silk_Dress"}),
        _scene_mesh("Body_Tights", verts=600, faces=600, height=1.20, boundary=12, has_arm=True,
                    props={"nedo_garment_role": roles.SKIN_CONFORM}, near_targets={"Hero_Body"}),
        _scene_mesh("Skin_Leggings", verts=200, faces=200, height=0.95, boundary=8, has_arm=True,
                    props={"nedo_garment_role": roles.SKIN_CONFORM}, near_targets={"Hero_Body"}),
        _scene_mesh("Hair_Ribbon", verts=40, faces=40, height=0.08, boundary=4,
                    props={"nedo_garment_role": roles.FOLLOWER_TRIM}, near_targets={"Silk_Dress"}),
        _scene_mesh("Ornament_01", verts=16, faces=14, height=0.03, boundary=6,
                    props={"nedo_garment_role": roles.RIGID_ACCESSORY}, near_targets={"Silk_Dress"}),
        # Conservative exclusions (unannotated non-cloth objects)
        _scene_mesh("Shoe_Lace", verts=40, faces=40, height=0.05, boundary=0, near_targets={"Hero_Body", "Silk_Dress"}),
        _scene_mesh("Sword_Ring", verts=40, faces=40, height=0.03, boundary=0, near_targets={"Hero_Body", "Silk_Dress"}),
        _scene_mesh("Character_Hair", verts=400, faces=400, height=0.40, boundary=20, near_targets={"Hero_Body"}),
        _scene_mesh("My_Laptop_Prop", verts=80, faces=80, height=0.25, boundary=0),
    ]
    report = _run_inspect_scene(addon, monkeypatch, objects)
    by_name = {r["name"]: r for r in report["classified_garments"]}
    legacy_clothes = {e["name"] for e in report["candidate_clothes"]}
    legacy_bodies = {e["name"] for e in report["candidate_bodies"]}

    # Primary body must remain Hero_Body, not Body_Tights
    assert report["candidate_bodies"][0]["name"] == "Hero_Body"
    assert legacy_clothes == {"Silk_Dress"}
    for authored_name in ("Body_Tights", "Skin_Leggings", "Hair_Ribbon", "Ornament_01"):
        assert authored_name not in legacy_bodies
        assert authored_name not in legacy_clothes
    assert "Gold_Ring" not in legacy_clothes
    assert "Gold_Ring" not in legacy_bodies
    assert "Character_Cuff" not in legacy_clothes

    # All reproduced garment parts are classified with expected roles and suggested targets
    assert by_name["Silk_Dress"]["garment_role"] == roles.SIM_CLOTH
    assert by_name["Gold_Ring"]["garment_role"] == roles.RIGID_ACCESSORY
    assert by_name["Gold_Ring"]["suggested_target"] == "Silk_Dress"
    assert by_name["Character_Cuff"]["garment_role"] == roles.RIGID_ACCESSORY
    assert by_name["Character_Cuff"]["suggested_target"] == "Silk_Dress"
    assert by_name["Body_Tights"]["garment_role"] == roles.SKIN_CONFORM
    assert by_name["Body_Tights"]["suggested_target"] == "Hero_Body"
    assert by_name["Skin_Leggings"]["garment_role"] == roles.SKIN_CONFORM
    assert by_name["Skin_Leggings"]["suggested_target"] == "Hero_Body"
    assert by_name["Hair_Ribbon"]["garment_role"] == roles.FOLLOWER_TRIM
    assert by_name["Hair_Ribbon"]["suggested_target"] == "Silk_Dress"
    assert by_name["Ornament_01"]["garment_role"] == roles.RIGID_ACCESSORY
    assert by_name["Ornament_01"]["suggested_target"] == "Silk_Dress"

    # Unannotated non-cloth objects remain excluded
    for excluded in ("Shoe_Lace", "Sword_Ring", "Character_Hair", "My_Laptop_Prop"):
        assert excluded not in by_name
        assert excluded not in legacy_clothes


def test_scene_discovery_edge_cases_and_authored_gold_ring(addon, monkeypatch):
    body = _scene_mesh("Hero_Body", verts=500, faces=500, height=1.70, boundary=0, has_arm=True,
                       props={"nedo_garment_role": roles.SKIN_CONFORM})
    dress = _scene_mesh("Silk_Dress", verts=300, faces=300, height=0.90, boundary=40, near_targets={"Hero_Body"})
    objects = [
        body,
        dress,
        # Authored Gold_Ring
        _scene_mesh("Gold_Ring", verts=32, faces=32, height=0.02, boundary=0,
                    props={"nedo_garment_role": roles.RIGID_ACCESSORY}, near_targets={"Silk_Dress"}),
        # Unannotated Hair_Ribbon must still be excluded
        _scene_mesh("Hair_Ribbon", verts=40, faces=40, height=0.08, boundary=4, near_targets={"Silk_Dress"}),
        # Zero-face authored mesh must still be excluded
        _scene_mesh("Ornament_ZeroFaces", verts=16, faces=0, height=0.03, boundary=0,
                    props={"nedo_garment_role": roles.RIGID_ACCESSORY}, near_targets={"Silk_Dress"}),
        # Invalid or SIM_CLOTH authored roles must not relax low-poly or ignore filters
        _scene_mesh("Ornament_Invalid", verts=16, faces=14, height=0.03, boundary=6,
                    props={"nedo_garment_role": "INVALID_ROLE"}, near_targets={"Silk_Dress"}),
        _scene_mesh("Ornament_Sim", verts=16, faces=14, height=0.03, boundary=6,
                    props={"nedo_garment_role": roles.SIM_CLOTH}, near_targets={"Silk_Dress"}),
        _scene_mesh("Hair_Prop_Invalid", verts=40, faces=40, height=0.05, boundary=0,
                    props={"nedo_garment_role": "INVALID_ROLE"}, near_targets={"Silk_Dress"}),
        # Proxy mesh with authored role must still be skipped
        _scene_mesh("Dress_Proxy", verts=120, faces=120, height=0.90, boundary=20,
                    props={"nedo_cloth_proxy_owner": "Silk_Dress", "nedo_garment_role": roles.FOLLOWER_TRIM},
                    near_targets={"Silk_Dress"}),
    ]
    report = _run_inspect_scene(addon, monkeypatch, objects, body_object=body)
    by_name = {r["name"]: r for r in report["classified_garments"]}
    legacy_clothes = {e["name"] for e in report["candidate_clothes"]}

    assert by_name["Gold_Ring"]["garment_role"] == roles.RIGID_ACCESSORY
    assert by_name["Gold_Ring"]["suggested_target"] == "Silk_Dress"
    assert "Gold_Ring" not in legacy_clothes
    assert set(by_name) == {"Silk_Dress", "Gold_Ring"}
    for excluded in (
        "Hero_Body",
        "Hair_Ribbon",
        "Ornament_ZeroFaces",
        "Ornament_Invalid",
        "Ornament_Sim",
        "Hair_Prop_Invalid",
        "Dress_Proxy",
    ):
        assert excluded not in by_name

