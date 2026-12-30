"""Blender 5.4 real F0 proxy preprocessing and rollback. No .blend input/output."""
import sys
from pathlib import Path
import numpy as np
try:import bpy
except ImportError:
    import pytest
    pytest.importorskip("bpy")

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def test_actual_proxy():
    import blender_nedo
    from blender_nedo import cloth_proxy as cp
    if not hasattr(bpy.types.Scene,'nedo_settings'):blender_nedo.register()
    ctx=bpy.context;s=ctx.scene.nedo_settings
    def mesh(name,x,t):
        m=bpy.data.meshes.new(name);m.from_pydata(x,[],t);m.update()
        ob=bpy.data.objects.new(name,m);ctx.scene.collection.objects.link(ob);return ob
    s.body_object=mesh('ActualBody',[(-.1,-.1,0),(.2,-.1,0),(-.1,.2,0)],[(0,1,2)])
    cage=mesh('ActualSoftCage',[(a,b,c) for c in (-.010,.001) for b in (-.05,.05) for a in (-.05,.09)],
              [(0,2,3),(0,3,1),(4,5,7),(4,7,6),(0,1,5),(0,5,4),(1,3,7),(1,7,5),(3,2,6),(3,6,7),(2,0,4),(2,4,6)])
    s.soft_items.add().cage_obj=cage
    pose=.65
    s.body_object.rotation_euler[1]=pose;cage.rotation_euler[1]=pose
    rig=bpy.data.objects.new('BentRig',bpy.data.armatures.new('BentData'));ctx.scene.collection.objects.link(rig)
    ctx.view_layer.objects.active=rig;rig.select_set(True);bpy.ops.object.mode_set(mode='EDIT')
    bone=rig.data.edit_bones.new('Root');bone.head=(0,0,0);bone.tail=(0,1,0);bpy.ops.object.mode_set(mode='OBJECT')
    rig.pose.bones['Root'].rotation_mode='XYZ';rig.pose.bones['Root'].rotation_euler[1]=pose
    n=7; m=4
    top=[(i*.009,j*.009,.006 if i<3 else -.0005) for j in range(m) for i in range(n)]
    x=top+[(a,b,c-.0004) for a,b,c in top];f=[]
    for j in range(m-1):
        for i in range(n-1):
            a=j*n+i;f.extend(((a,a+1,a+n+1),(a,a+n+1,a+n)))
    inner=[tuple(len(top)+j for j in reversed(row)) for row in f]
    ob=mesh('DirtyCloth',x,f+inner)
    joint=ob.vertex_groups.new(name='Root');joint.add(list(range(len(x))),1.,'REPLACE')
    arm=ob.modifiers.new('Rig','ARMATURE');arm.object=rig
    group=ob.vertex_groups.new(name='Pin');group.add([n],.75,'REPLACE')
    slot=s.cloth_items.add();slot.obj=ob;slot.pin_vgroup='Pin'
    source=tuple(q.tobytes() for q in cp._arrays(ob.data))
    args=dict(strip_inner_shell=True,sanitize_topology=True,auto_clearance_mm=2.5)
    receipt=cp.build_cloth_sim_proxy(ctx,s,ob.name,**args)
    assert slot.obj!=ob and slot.obj.hide_render
    r=receipt['f0_collision_check'];a=r['auto_clearance']
    assert a['pushed_vertices']>0 and a['before_min_mm']<0 and a['after_min_mm']>=2.5
    assert len(a['exact_targets'])==2 and all(v['passed'] for v in a['exact_targets'].values())
    assert r['topology_preparation']['stripped_faces']==len(f)
    assert a['max_displacement_mm']<5 and receipt['max_pin_rest_error_mm']==0 and receipt['max_pin_weight_error']==0
    assert source==tuple(q.tobytes() for q in cp._arrays(ob.data))
    assert cp.build_cloth_sim_proxy(ctx,s,ob.name,**args)['already_built']
    assert cp.validate_owned_solver_target(ctx,s,slot.obj)['pin_identity_verified']
    follow=cp.bind_cloth_followers(ctx,s,ob.name,anti_poke_through_mm=0)
    assert follow['status']=='BOUND' and cp._driver_anchors(ctx,s,slot.obj,ob)['ok']
    # Unmovable pins within the collision surface must roll back the temporary
    # hidden proxy. Original source, slot and successfully bound earlier proxy survive.
    bad=mesh('DirtyPinned',x,f+inner);bad.rotation_euler[1]=pose
    g=bad.vertex_groups.new(name='Pin');g.add([n+4],.5,'REPLACE')
    badslot=s.cloth_items.add();badslot.obj=bad;badslot.pin_vgroup='Pin'
    names=set(ctx.scene.objects.keys());original=tuple(q.tobytes() for q in cp._arrays(bad.data))
    try:cp.build_cloth_sim_proxy(ctx,s,bad.name,**args)
    except ValueError as exc:assert 'protected vertex' in str(exc),str(exc)
    else:raise AssertionError("Unrepairable pinned collision was accepted.")
    assert badslot.obj==bad and set(ctx.scene.objects.keys())==names and original==tuple(q.tobytes() for q in cp._arrays(bad.data))
    # Combining auto_clearance_mm=2.5 with minimum_rest_clearance_mm=2.5 (LONG_DANCE /
    # CLOSEUP_HIGH_PRECISION presets) must certify the auto-cleared SIM proxy without
    # rejecting the unmodified tight source_base, on both initial build and idempotent reuse.
    strict_ob=mesh('StrictAutoCloth',x,f+inner)
    strict_ob.vertex_groups.new(name='Root').add(list(range(len(x))),1.,'REPLACE')
    strict_ob.modifiers.new('Rig','ARMATURE').object=rig
    strict_ob.vertex_groups.new(name='Pin').add([n],.75,'REPLACE')
    strict_slot=s.cloth_items.add();strict_slot.obj=strict_ob;strict_slot.pin_vgroup='Pin'
    strict_src=tuple(q.tobytes() for q in cp._arrays(strict_ob.data))
    strict_args=dict(strip_inner_shell=True,sanitize_topology=True,auto_clearance_mm=2.5,minimum_rest_clearance_mm=2.5)
    r_strict=cp.build_cloth_sim_proxy(ctx,s,strict_ob.name,**strict_args)
    assert not r_strict['already_built'] and strict_slot.obj!=strict_ob and strict_slot.obj.hide_render
    sc_rep=r_strict['f0_collision_check']['strict_rest_clearance']
    assert sc_rep['minimum_mm']==2.5 and len(sc_rep['targets'])==2
    assert all('source_base' not in t and t['sim_proxy']['passed'] for t in sc_rep['targets'].values())
    assert strict_src==tuple(q.tobytes() for q in cp._arrays(strict_ob.data))
    r_strict2=cp.build_cloth_sim_proxy(ctx,s,strict_ob.name,**strict_args)
    assert r_strict2['already_built']
    sc_rep2=r_strict2['f0_collision_check']['strict_rest_clearance']
    assert sc_rep2['minimum_mm']==2.5 and len(sc_rep2['targets'])==2
    assert all('source_base' not in t and t['sim_proxy']['passed'] for t in sc_rep2['targets'].values())
    # Raising minimum_rest_clearance_mm=4.0 above auto_clearance_mm=2.5 must still reject
    # the under-cleared sim_proxy and cleanly roll back the temporary proxy and mesh.
    fail_ob=mesh('StrictFailCloth',x,f+inner)
    fail_ob.vertex_groups.new(name='Root').add(list(range(len(x))),1.,'REPLACE')
    fail_ob.modifiers.new('Rig','ARMATURE').object=rig
    fail_ob.vertex_groups.new(name='Pin').add([n],.75,'REPLACE')
    fail_slot=s.cloth_items.add();fail_slot.obj=fail_ob;fail_slot.pin_vgroup='Pin'
    names_before=set(ctx.scene.objects.keys());meshes_before=len(bpy.data.meshes)
    fail_src=tuple(q.tobytes() for q in cp._arrays(fail_ob.data))
    try:cp.build_cloth_sim_proxy(ctx,s,fail_ob.name,strip_inner_shell=True,sanitize_topology=True,auto_clearance_mm=2.5,minimum_rest_clearance_mm=4.0)
    except ValueError as exc:assert 'sim_proxy' in str(exc) and '>=4 mm required' in str(exc),str(exc)
    else:raise AssertionError("Under-cleared sim_proxy was accepted despite minimum_rest_clearance_mm=4.0.")
    assert fail_slot.obj==fail_ob and set(ctx.scene.objects.keys())==names_before and len(bpy.data.meshes)==meshes_before and fail_src==tuple(q.tobytes() for q in cp._arrays(fail_ob.data))
    print("PROXY A2+A3",r,flush=True)

if __name__=='__main__':test_actual_proxy()
