# SPDX-License-Identifier: Apache-2.0
"""Native Blender smoke for proxy ownership transitions. Run with -- <writable scratch dir>."""
from pathlib import Path
import json, sys, uuid
import numpy as np
try:
    import bpy
except ImportError:
    import pytest
    pytest.importorskip("bpy")
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def native_smoke(work):
    import blender_nedo
    from blender_nedo import api, importer, exporter, cloth_proxy as cp, express_tools as xt, bake_exporter as bx
    from blender_nedo.garment_transfer import write_pc2
    bpy.context.preferences.use_preferences_save=False
    if not hasattr(bpy.types.Scene,'nedo_settings'): blender_nedo.register()
    ctx=bpy.context;sc=ctx.scene;s=sc.nedo_settings
    work=Path(work);cache=work/"ordinary_cache";s.cache_dir=str(cache)
    def obj(name,vertices,faces):
        me=bpy.data.meshes.new(name+"Mesh");me.from_pydata(vertices,[],faces);me.update()
        o=bpy.data.objects.new(name,me);sc.collection.objects.link(o);return o
    n=16;verts=np.array([(i*.009,j*.012,0.) for j in range(n) for i in range(n)])
    faces=[f for j in range(n-1) for i in range(n-1) for f in ((j*n+i,j*n+i+1,j*n+i+n+1),(j*n+i,j*n+i+n+1,j*n+i+n))]
    high=obj("RecoverFixture",verts,faces);body=obj("RecoverBody",[(-1,-1,-1),(2,-1,-1),(-1,2,-1)],[(0,1,2)])
    s.body_object=body; s.frame_start=1;s.frame_end=2
    si=s.soft_items.add();si.target_body_obj=body;si.target_vgroup=""
    def register():
        it=s.cloth_items.add();it.obj=high;it.pin_vgroup=""
    def build():
        answer=api.build_cloth_sim_proxy(high.name,target_tris=220,context=ctx)
        assert answer['ok'];return next(it.obj for it in s.cloth_items if it.obj!=high and it.obj.get('nedo_cloth_proxy_owner'))
    def refused(call,needle):
        try: value=call()
        except (ValueError,RuntimeError) as exc: assert needle.lower() in str(exc).lower(),(needle,str(exc))
        else: assert value=={'CANCELLED'},value
    def codes(deep=False):
        return [it.code for it in exporter.run_preflight_structured(ctx,s,deep=deep)]
    register();p=build()
    s.cloth_active_index=0
    # Recovering an owned proxy in two scenes must not first unhook its cache
    # or an earlier independent body's cache before the ownership refusal.
    other=bpy.data.scenes.new("RecoverySecondScene")
    other.collection.objects.link(p)
    m1=p.modifiers.new("NeDO_Cloth_Cache","MESH_CACHE")
    m2=body.modifiers.new("NeDO_SoftBody_Cache","MESH_CACHE")
    before=(m1.as_pointer(),m2.as_pointer(),tuple(sc.keys()))
    refused(lambda:bpy.ops.nedo.clear_caches(),"scene")
    assert before==(p.modifiers[m1.name].as_pointer(),body.modifiers[m2.name].as_pointer(),tuple(sc.keys()))
    other.collection.objects.unlink(p)
    other.collection.objects.link(body)
    refused(lambda:bpy.ops.nedo.clear_caches(),"scene")
    assert before==(p.modifiers[m1.name].as_pointer(),body.modifiers[m2.name].as_pointer(),tuple(sc.keys()))
    other.collection.objects.unlink(body);p.modifiers.remove(m1);body.modifiers.remove(m2)
    refused(lambda:bpy.ops.nedo.cloth_remove(),'Restore')
    refused(lambda:bpy.ops.nedo.express_soft_only(),'Restore')
    refused(lambda:api.setup_character(body_name=body.name,cloth_names=[],soft_mode=None,context=ctx),'Restore')
    assert s.cloth_items[0].obj==p and cp.owned_proxy_state(sc)
    # A later unrelated slot can still be removed without touching the owned one.
    it=s.cloth_items.add();it.obj=high;s.cloth_active_index=1
    assert bpy.ops.nedo.cloth_remove()=={'FINISHED'} and len(s.cloth_items)==1
    # A direct RNA mutation reproduces the historical deleted-slot state.
    s.cloth_items.remove(0)
    for mode in (False,True):
        assert codes(mode)==['CLOTH_PROXY_RECEIPT_MISMATCH']
        row=json.loads(s.last_preflight_issues_json)[0]
        assert row['severity']=='error' and row['details']['recovery_op']=='nedo.restore_cloth_sources'
    refused(lambda:bpy.ops.nedo.submit_solve(),'receipt')
    report=json.loads(s.last_report_json)
    assert not report["ok"] and report["issues"][0]["code"]=='CLOTH_PROXY_RECEIPT_MISMATCH'
    blocked=work/'should_not_create'
    refused(lambda:exporter.export_job_bundle(ctx,s,blocked),'receipt')
    refused(lambda:importer.import_job_result(ctx,s,work/'unused_outbox'),'receipt')
    assert not blocked.exists()
    s.is_running=True;refused(lambda:bpy.ops.nedo.clear_caches(),'active solver')
    assert cp.owned_proxy_state(sc);s.is_running=False
    assert bpy.ops.nedo.clear_caches()=={'FINISHED'} and not cp.owned_proxy_state(sc)
    assert high.name in sc.objects and len(s.cloth_items)==0
    # A vanished proxy or receipt left pointing to an unrelated object is metadata-only.
    sc['nedo_cloth_proxy_ref_'+('0'*32)]=high
    assert codes()==['CLOTH_PROXY_RECEIPT_MISMATCH']
    assert bpy.ops.nedo.clear_caches()=={'FINISHED'} and high.name in sc.objects and not cp.owned_proxy_state(sc)
    # Ordinary soft-only outbox: real manifest, real PC2 read/copy/attach; never invokes AMD.
    job=uuid.uuid4().hex;folder=work/'ordinary_outbox'/job;folder.mkdir(parents=True)
    x=np.asarray([tuple(v.co) for v in body.data.vertices]);write_pc2(folder/'soft_0_body.pc2',np.stack([x,x]),start_frame=1.)
    exporter.write_manifest(folder,['soft_0_body.pc2'],job)
    attached=importer.import_job_result(ctx,s,folder)
    assert len(attached)==1 and any(m.type=='MESH_CACHE' for m in body.modifiers)
    assert bpy.ops.nedo.clear_caches()=={'FINISHED'}
    for how in ('fix','api'):
        register();p=build()
        if how=='api':res=api.soft_body_only(context=ctx)
        else:res=xt.apply_preflight_fix(ctx,s,'CLOTH_SELF_INTERSECT',allow_destructive=True)
        assert res['ok'] and not cp.owned_proxy_state(sc) and not len(s.cloth_items),res
        assert high.name in sc.objects and len(importer.import_job_result(ctx,s,folder))==1
        assert bpy.ops.nedo.clear_caches()=={'FINISHED'}
    # Verify the cached renderable high object is exportable; never the simulation helper.
    register();p=build()
    wx,_=cp._arrays(p.data);driver_pc2=work/("render_driver_"+uuid.uuid4().hex+".pc2")
    write_pc2(driver_pc2,np.stack([wx,wx+np.array([0.,0.,.005])]),start_frame=1.)
    m=importer.attach_pc2_mesh_cache(ctx,p,driver_pc2,mod_name="NeDO_Cloth_Cache",frame_start=1.)
    v=high.modifiers.new('NeDO_ClothFollow_'+str(p['nedo_cloth_proxy_owner'])[:8],"SURFACE_DEFORM");v.target=p
    ctx.view_layer.objects.active=high
    with ctx.temp_override(active_object=high,object=high):
        result=bpy.ops.object.surfacedeform_bind(modifier=v.name)
    assert result=={'FINISHED'} and v.is_bound
    vis=bx.collect_baked_export_objects(ctx,s);all_obj=bx.collect_baked_export_objects(ctx,s,include_uncached=True)
    assert high in vis and p not in vis and p not in all_obj
    out_file=work/("render_only_"+uuid.uuid4().hex+".usda")
    rec=bx.export_baked_cache(ctx,s,out_file,export_format="USD",frame_start=1,frame_end=2)
    text=out_file.read_text(encoding="utf8")
    assert rec["ok"] and high.name in rec["objects"] and p.name not in rec["objects"]
    assert high.name in text and p.name not in text and "points.timeSamples" in text
    high.modifiers.remove(v)
    # Exercise the ordinary restore UI explicitly after all conversions.
    assert bpy.ops.nedo.restore_cloth_sources()=={'FINISHED'} and s.cloth_items[0].obj==high
    assert not cp.owned_proxy_state(sc)
    # Duplicate proxy slot must not deadlock Express/Pro UI: restore refuses until deduplicated,
    # cloth_remove removes the duplicate slot, and restore then succeeds cleanly.
    p=build()
    dup_slot=s.cloth_items.add();dup_slot.obj=p;s.cloth_active_index=1
    refused(lambda:bpy.ops.nedo.restore_cloth_sources(),'duplicate')
    assert bpy.ops.nedo.cloth_remove()=={'FINISHED'} and len(s.cloth_items)==1
    assert bpy.ops.nedo.restore_cloth_sources()=={'FINISHED'} and s.cloth_items[0].obj==high
    assert not cp.owned_proxy_state(sc)
    # Deleted original source mesh with a healthy sibling proxy slot:
    # restore refuses the invalid slot, cloth_remove clears only the broken slot while keeping the
    # healthy sibling protected, and restore then retires the orphan and restores the healthy sibling.
    doomed_mesh=high.data.copy()
    doomed=bpy.data.objects.new("DoomedHigh",doomed_mesh);sc.collection.objects.link(doomed)
    s.cloth_items.clear()
    s0=s.cloth_items.add();s0.obj=doomed;s0.pin_vgroup=""
    s1=s.cloth_items.add();s1.obj=high;s1.pin_vgroup=""
    p_doomed=api.build_cloth_sim_proxy(doomed.name,target_tris=220,context=ctx)
    assert p_doomed['ok']; p_doomed_obj=s.cloth_items[0].obj
    p_healthy=api.build_cloth_sim_proxy(high.name,target_tris=220,context=ctx)
    assert p_healthy['ok']; p_healthy_obj=s.cloth_items[1].obj
    bpy.data.objects.remove(doomed,do_unlink=True)
    refused(lambda:bpy.ops.nedo.restore_cloth_sources(),'missing')
    s.cloth_active_index=1
    refused(lambda:bpy.ops.nedo.cloth_remove(),'Restore')
    s.cloth_active_index=0
    assert bpy.ops.nedo.cloth_remove()=={'FINISHED'} and len(s.cloth_items)==1 and s.cloth_items[0].obj==p_healthy_obj
    s.cloth_active_index=0
    refused(lambda:bpy.ops.nedo.cloth_remove(),'Restore')
    assert bpy.ops.nedo.restore_cloth_sources()=={'FINISHED'} and s.cloth_items[0].obj==high
    assert not cp.owned_proxy_state(sc)
    bpy.data.objects.remove(p_doomed_obj,do_unlink=True)
    if doomed_mesh.users==0:bpy.data.meshes.remove(doomed_mesh)
    # The object is a flat XY patch. Rotating it makes its *world* height positive;
    # the unit scale converts that real span to metres once (not local dimensions.z).
    from unittest.mock import patch
    high.rotation_euler.x=1.5707963267948966
    sc.unit_settings.scale_length=.01;ctx.view_layer.update()
    span=api._world_z_span(high)[2]*sc.unit_settings.scale_length
    assert span>0 and high.dimensions.z < 1e-6
    with patch("blender_nedo.garment_roles.classify_blender_garment", return_value={}) as classify:
        xt.inspect_cloth_candidate(ctx,high)
    assert abs(classify.call_args.kwargs["height_m"]-span)<1e-12
    return {"real_blender":bpy.app.version_string,"native_modes":["removed RNA slot","receipt-only","decline indexed deletion","soft-only API","soft-only fix","ordinary soft PC2 re-import","cached render mesh export","restore operator"],"no_gpu":True}


if __name__=="__main__":
    root=Path(sys.argv[sys.argv.index('--')+1]); print("RECOVERY_ROUND4",json.dumps(native_smoke(root)),flush=True)

