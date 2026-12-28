# SPDX-License-Identifier: Apache-2.0
"""Native-only exact frame transfer, strict rest scope, and optional read-only source roles."""
import hashlib
import json
import sys
from pathlib import Path
try:
    import bpy
except ImportError:
    import pytest
    pytest.importorskip("bpy")
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np


def native_fixture(work):
    import blender_nedo
    from blender_nedo import api, importer, cloth_proxy as cp
    from blender_nedo.garment_transfer import write_pc2, _eval_world_triangles
    bpy.context.preferences.use_preferences_save=False
    if not hasattr(bpy.types.Scene,"nedo_settings"):
        blender_nedo.register()
    ctx=bpy.context;sc=ctx.scene;s=sc.nedo_settings
    sc.unit_settings.scale_length=1.
    s.cache_dir=str(work/"ordinary_cache")
    s.frame_start=1;s.frame_end=2
    def mesh(name,vertices,faces):
        m=bpy.data.meshes.new(name+"Mesh");m.from_pydata(vertices,[],faces);m.update()
        ob=bpy.data.objects.new(name,m);sc.collection.objects.link(ob);return ob
    # Actual adjacent left/center/right body triangles avoid an artificial
    # midline-spanning primitive whose entire parent is rejected by side guard.
    bx=(-.30,-.01,.01,.30)
    bv=[(x,y,0.) for y in (-.30,.30) for x in bx]
    bt=[face for i in range(3) for face in ((i,i+1,i+5),(i,i+5,i+4))]
    body=mesh("FixtureBody",bv,bt)
    # Closed real soft cage with exact outward triangles; no synthetic bounding-box test.
    cage=mesh("FixtureSoftCage",[(.24,.14,.001),(.27,.14,.001),(.24,.17,.001),(.24,.14,.027)],[(0,2,1),(0,1,3),(1,2,3),(2,0,3)])
    si=s.soft_items.add();si.cage_obj=cage;si.target_body_obj=body
    s.body_object=body
    n=16;vs=np.array([(i*.006+.05,j*.006-.09,.010) for j in range(n) for i in range(n)],np.float64)
    fs=[f for j in range(n-1) for i in range(n-1) for f in ((j*n+i,j*n+i+1,j*n+i+n+1),(j*n+i,j*n+i+n+1,j*n+i+n))]
    high=mesh("FixtureDress",vs.tolist(),fs)
    slot=s.cloth_items.add();slot.obj=high
    r=api.build_cloth_sim_proxy(high.name,target_tris=220,minimum_rest_clearance_mm=2.5,context=ctx)
    assert r["ok"],r
    strict=r["f0_collision_check"]["strict_rest_clearance"]
    assert set(strict["targets"])=={body.name,cage.name}
    assert strict["soft_cage_count"]==1
    assert all(x["source_base"]["passed"] and x["sim_proxy"]["passed"] for x in strict["targets"].values())
    proxy=slot.obj
    body_arr,_=cp._arrays(body.data)
    body_file=write_pc2(work/"body_driver.pc2",np.stack([body_arr,body_arr+[0,0,.002]]))
    importer.attach_pc2_mesh_cache(ctx,body,body_file,mod_name="NeDO_SoftBody_Cache")
    p_arr,_=cp._arrays(proxy.data)
    p_file=write_pc2(work/"cloth_driver.pc2",np.stack([p_arr,p_arr+[0,0,.004]]))
    importer.attach_pc2_mesh_cache(ctx,proxy,p_file,mod_name="NeDO_Cloth_Cache")
    stock=mesh("Fixture_Stocking_R",[(.09,-.18,.002),(.105,-.18,.002),(.09,-.165,.002)],[(0,1,2)])
    bell=mesh("Fixture_Bell",[(.085,-.055,.012),(.087,-.055,.014),(.086,-.053,.014)],[(0,1,2)])
    anchor=bell.vertex_groups.new(name="Anchor");anchor.add([0],1.,'REPLACE')
    s_init=np.array([tuple(x.co) for x in stock.data.vertices]);bell_init=np.array([tuple(x.co) for x in bell.data.vertices])
    res=api.bind_cloth_followers(proxy.name,body_name=body.name,anti_poke_through_mm=0,
            skin_conform_names=[stock.name],rigid_accessories={bell.name:{"parent":"cloth","anchor_vertex_group":"Anchor"}},context=ctx)
    assert res["ok"] and res["status"]=="BOUND",res
    rows={v["object_name"]:v for v in res["followers"]}
    assert set(rows)=={stock.name,bell.name},rows
    for row in rows.values():
        assert row["base_body_checked_frames"]==2 and row["visible_body_checked_frames"]==2 and row["body_crossing_pairs"]==0
    assert rows[stock.name]["anchor_count"]==3 and rows[bell.name]["anchor_count"]==1
    actual={}
    for frame in (1,2):
        sc.frame_set(frame);ctx.view_layer.update();dg=ctx.evaluated_depsgraph_get()
        a=_eval_world_triangles(stock,dg)[0];b=_eval_world_triangles(bell,dg)[0]
        ea=float(np.max(np.abs(a-s_init-[0,0,.002*(frame-1)])))
        eb=float(np.max(np.abs(b-bell_init-[0,0,.004*(frame-1)])))
        assert ea<2e-6 and eb<2e-6,(ea,eb)
        actual[str(frame)]={"skin_m":ea,"rigid_m":eb}
    # Source meshes and solver slots retain identity. Clear only owned visuals/proxy.
    assert np.array_equal(s_init,np.array([tuple(x.co) for x in stock.data.vertices]))
    assert np.array_equal(bell_init,np.array([tuple(x.co) for x in bell.data.vertices]))
    assert len(s.cloth_items)==1 and s.cloth_items[0].obj==proxy
    reread=api.bind_cloth_followers(proxy.name,body_name=body.name,anti_poke_through_mm=0,
            skin_conform_names=[stock.name],rigid_accessories={bell.name:{"parent":"cloth","anchor_vertex_group":"Anchor"}},context=ctx)
    assert reread.get("already_bound"),reread
    restored=api.restore_cloth_sources(context=ctx)
    assert restored["ok"] and s.cloth_items[0].obj==high
    assert not any(m.type=="MESH_CACHE" for m in stock.modifiers) and not any(m.type=="MESH_CACHE" for m in bell.modifiers)
    return {"strict":strict,"followers":rows,"actual_visible_transport_max_error":actual,"restored":True}


def scaled_skin_conform_fixture(work):
    """Verify bake_triangle_frame_pc2 midline guard and transport under non-unit parent scales."""
    import blender_nedo
    from blender_nedo import importer, cloth_proxy as cp
    from blender_nedo.garment_transfer import bake_triangle_frame_pc2, write_pc2, _eval_world_triangles
    bpy.context.preferences.use_preferences_save=False
    if not hasattr(bpy.types.Scene,"nedo_settings"):
        blender_nedo.register()
    ctx=bpy.context;sc=ctx.scene
    sc.unit_settings.scale_length=1.
    def mesh(name,vertices,faces,scale):
        m=bpy.data.meshes.new(name+"Mesh");m.from_pydata(vertices,[],faces);m.update()
        ob=bpy.data.objects.new(name,m);ob.scale=scale;sc.collection.objects.link(ob);return ob
    results={}
    for label,scale,stock_x_m in (("scale_001",0.01,0.09),("scale_10",10.0,0.010)):
        inv=1.0/scale
        bx=(-0.30*inv,-0.005*inv,0.005*inv,0.30*inv)
        bv=[(x,y,0.) for y in (-0.30*inv,0.30*inv) for x in bx]
        bt=[face for i in range(3) for face in ((i,i+1,i+5),(i,i+5,i+4))]
        body=mesh(f"ScaledBody_{label}",bv,bt,(scale,scale,scale))
        body_arr,_=cp._arrays(body.data)
        dz_local=0.002*inv
        body_file=write_pc2(work/f"body_{label}.pc2",np.stack([body_arr,body_arr+[0,0,dz_local]]))
        importer.attach_pc2_mesh_cache(ctx,body,body_file,mod_name=f"NeDO_SoftBody_{label}")
        stock=mesh(
            f"ScaledStock_{label}",
            [(stock_x_m*inv,-0.10*inv,0.002*inv),((stock_x_m+0.015)*inv,-0.10*inv,0.002*inv),(stock_x_m*inv,-0.085*inv,0.002*inv)],
            [(0,1,2)],
            (scale,scale,scale),
        )
        sc.frame_set(1);ctx.view_layer.update();dg=ctx.evaluated_depsgraph_get()
        stock_world_init=_eval_world_triangles(stock,dg)[0].copy()
        rec=bake_triangle_frame_pc2(
            sc,body,stock,body,work/f"stock_{label}.pc2",
            context=ctx,frame_start=1,frame_end=2,mod_name=f"NeDO_ScaledStock_{label}",rigid=False,
        )
        assert rec["anchor_count"]==3 and rec["body_crossing_pairs"]==0,rec
        assert rec["base_body_checked_frames"]==2 and rec["visible_body_checked_frames"]==2,rec
        frame_err={}
        for frame in (1,2):
            sc.frame_set(frame);ctx.view_layer.update();dg=ctx.evaluated_depsgraph_get()
            actual=_eval_world_triangles(stock,dg)[0]
            err=float(np.max(np.abs(actual-stock_world_init-[0,0,0.002*(frame-1)])))
            assert err<2e-6,(label,frame,err)
            frame_err[str(frame)]=err
        # A 0.5 mm near-midline vertex must be rejected regardless of parent scale.
        mid_stock=mesh(
            f"ScaledMidline_{label}",
            [(0.0005*inv,-0.05*inv,0.002*inv),(0.015*inv,-0.05*inv,0.002*inv),(0.015*inv,-0.035*inv,0.002*inv)],
            [(0,1,2)],
            (scale,scale,scale),
        )
        midline_rejected=False
        try:
            bake_triangle_frame_pc2(
                sc,body,mid_stock,body,work/f"midline_{label}.pc2",
                context=ctx,frame_start=1,frame_end=2,mod_name=f"NeDO_ScaledMidline_{label}",rigid=False,
            )
        except ValueError as exc:
            assert "ambiguous body midline" in str(exc).lower(),str(exc)
            midline_rejected=True
        assert midline_rejected,f"{label}: expected ambiguous body midline rejection"
        results[label]={"transport_max_error_m":frame_err,"midline_rejected":midline_rejected}
    return results


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()


def source_read(path):
    from blender_nedo import api
    before=sha(path)
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
    bpy.context.preferences.use_preferences_save=False
    rows=api.inspect_scene(context=bpy.context)
    keys=("classified_garments","skin_conform_candidates","rigid_accessory_candidates","attachment_review_candidates","follower_candidates","follow_review_candidates")
    result={k:rows.get(k,[]) for k in keys}
    result["source_named_parts"]=[{"name":o.name,"vertices":len(o.data.vertices),"authored_role":str(o.get("nedo_garment_role",""))} for o in bpy.context.scene.objects if o.type=="MESH" and any(n in o.name.lower() for n in ("stocking","sock","bell","bow","choker","clasp","cuff","button","eyelet","aglet"))]
    after=sha(path)
    assert before==after
    return {"path":str(path),"before_sha256":before,"after_sha256":after,"discovery_not_binding_proof":True,**result}


def main():
    args=sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
    work=Path(args[0]).resolve()
    work.mkdir(parents=True,exist_ok=False)
    rec={"fixture":native_fixture(work),"scaled_skin_conform":scaled_skin_conform_fixture(work),"sources":[]}
    (work/"fixture_receipt.json").write_text(json.dumps(rec,indent=2,default=str),encoding="utf-8")
    for filename in args[1:]:
        r=source_read(Path(filename).resolve())
        rec["sources"].append(r)
        (work/"fixture_receipt.json").write_text(json.dumps(rec,indent=2,default=str),encoding="utf-8")
    print("M4_NATIVE_FIXTURE_COMPLETE",json.dumps({"actual_visible_transport":rec["fixture"]["actual_visible_transport_max_error"],"sources":len(rec["sources"])}))


if __name__=="__main__":
    main()
