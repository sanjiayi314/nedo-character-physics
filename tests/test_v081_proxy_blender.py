# SPDX-License-Identifier: Apache-2.0
"""Blender-only reversible proxy smoke: blender -b -noaudio --factory-startup --python-exit-code 1 --python tests/test_v081_proxy_blender.py."""
import sys
from pathlib import Path

try:
    import bpy
except ImportError:
    import pytest
    pytest.importorskip("bpy")
    raise

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def exercise():
    """No solver needed: a local mesh, an actual armature, sparse pins and an artist shell."""
    import blender_nedo
    from blender_nedo import api,cloth_proxy as cp
    if not hasattr(bpy.types.Scene,'nedo_settings'):
        blender_nedo.register()
    ctx=bpy.context
    s=ctx.scene.nedo_settings
    n=16
    mesh=bpy.data.meshes.new('ProxyFixtureGeometry')
    obj=bpy.data.objects.new('ProxyFixtureCloth',mesh)
    ctx.scene.collection.objects.link(obj)
    x=[[i*.009,j*.012,0.] for j in range(n) for i in range(n)]
    faces=[]
    for j in range(n-1):
        for i in range(n-1):
            k=j*n+i
            faces.extend(((k,k+1,k+n+1),(k,k+n+1,k+n)))
    mesh.from_pydata(x,[],faces)
    mesh.update()
    g=obj.vertex_groups.new(name='Pin')
    for v,w in ((20,.25),(109,.5),(126,1.0)):g.add([v],w,'REPLACE')
    rig=bpy.data.objects.new('FixtureRig',bpy.data.armatures.new('FixtureRigData'))
    ctx.scene.collection.objects.link(rig)
    arm=obj.modifiers.new('Original armature','ARMATURE');arm.object=rig
    shell=obj.modifiers.new('Original lining','SOLIDIFY');shell.thickness=.0004
    slot=s.cloth_items.add();slot.obj=obj;slot.pin_vgroup=g.name
    body=bpy.data.objects.new('RealBody',bpy.data.meshes.new('RealBodyMesh'))
    ctx.scene.collection.objects.link(body)
    body.data.from_pydata([(-1,-1,-1),(2,-1,-1),(-1,2,-1)],[],[(0,1,2)]);body.data.update()
    s.body_object=body
    original=cp._arrays(mesh)
    r=api.build_cloth_sim_proxy(obj.name,target_tris=220,context=ctx)
    p=slot.obj
    assert r['ok'] and p!=obj and p.hide_render and not p.hide_viewport
    assert r['source_pin_count']==r['proxy_pin_count']==3 and r['armature_weights_verified']
    assert len(p.data.polygons)<=220 and p.modifiers[0].object==rig
    assert r['f0_collision_check']['exact_final_pairs']=={body.name:0}
    assert r['f0_collision_check']['candidate_batches']>0
    assert api.build_cloth_sim_proxy(p.name,target_tris=220,context=ctx)['already_built']
    assert cp.validate_owned_solver_target(ctx,s,p)['pin_identity_verified']
    def must_block(target,word):
        try: cp.validate_owned_solver_target(ctx,s,target)
        except ValueError as exc: assert word in str(exc), str(exc)
        else: raise AssertionError('modified solver target was accepted')
    # Same vertices and all custom properties, a different datablock: never a valid receipt.
    replacement=p.copy();ctx.scene.collection.objects.link(replacement);slot.obj=replacement
    must_block(replacement,'slot changed')
    slot.obj=p;bpy.data.objects.remove(replacement,do_unlink=True)
    # A constant-count geometric edit, and a one-point Pin edit, must also be seen.
    v=p.data.vertices[0];y=v.co.copy();v.co.x+=.001
    must_block(p,'geometry changed');v.co=y
    pin=p.vertex_groups['Pin']
    j=next(v.index for v in p.data.vertices if any(e.group==pin.index and e.weight for e in v.groups))
    w=pin.weight(j);pin.add([j],.125,'REPLACE')
    must_block(p,'Pin ID');pin.add([j],w,'REPLACE')
    assert cp.validate_owned_solver_target(ctx,s,p)['source_pin_count']==3
    assert api.bind_cloth_followers(p.name,anti_poke_through_mm=0,context=ctx)['status']=='BOUND'
    assert [m.type for m in obj.modifiers]==['ARMATURE','SURFACE_DEFORM','SOLIDIFY']
    assert obj.modifiers[1].is_bound and obj.modifiers[1].target==p
    assert not arm.show_viewport and not arm.show_render and shell.show_viewport
    assert api.bind_cloth_followers(obj.name,anti_poke_through_mm=0,context=ctx)['already_bound']
    # Reconfiguring downstream effects must transfer ownership of the verified drive:
    # a disabled cache/rig alone is not sufficient proof of an identical bind state.
    prior_uid=int(obj.modifiers[1].persistent_uid)
    changed=api.bind_cloth_followers(obj.name,anti_poke_through_mm=.5,context=ctx)
    assert changed['reused_high_driver'] and changed['driver_anchors']['ok']
    assert changed['driver_anchors']['anchors']==len(p.data.vertices)
    assert int(obj.modifiers[1].persistent_uid)==prior_uid
    # Stage a real temporary option change; inject only an effect construction failure.
    # This covers the transaction, not geometric performance of the guard.
    from unittest.mock import patch
    qa=obj.vertex_groups.new(name='ProtectedQA');qa.add([51],1.,'REPLACE')
    hist=p[cp._HISTORY]; opts=p[cp._SPEC]
    snapshot=lambda:[(m.name,int(m.persistent_uid),m.show_viewport,m.show_render) for m in obj.modifiers]
    stack=snapshot()
    with patch('blender_nedo.cloth_proxy_effects.attach_guard',side_effect=ValueError('intentional effect failure')):
        try: api.bind_cloth_followers(obj.name,anti_poke_group=qa.name,anti_poke_through_mm=1.5,
                                      local_smooth_iterations=2,context=ctx)
        except ValueError as exc: assert 'intentional effect failure' in str(exc), str(exc)
        else: raise AssertionError('Expected staged option failure.')
    assert snapshot()==stack and p[cp._HISTORY]==hist and p[cp._SPEC]==opts and slot.obj==p
    assert cp._driver_anchors(ctx,s,p,obj)['ok']
    local = dict(anti_poke_group=qa.name, anti_poke_through_mm=1.5, local_smooth_iterations=2, context=ctx)
    assert api.bind_cloth_followers(obj.name, **local)['reused_high_driver']
    assert [m.type for m in obj.modifiers][1:] == ['SURFACE_DEFORM', 'CORRECTIVE_SMOOTH', 'NODES', 'SOLIDIFY']
    assert obj.modifiers[2].vertex_group == qa.name and obj.modifiers[2].iterations == 2
    assert api.bind_cloth_followers(obj.name, **local)['already_bound']
    # Simulate the artist reassigning the slot. Clearing this rig must not overwrite the new choice.
    other=bpy.data.objects.new('ArtistOther',bpy.data.meshes.new('ArtistOtherData'))
    ctx.scene.collection.objects.link(other);slot.obj=other
    name=p.name
    report=api.restore_cloth_sources(context=ctx)
    assert report['ok'] and slot.obj==other and bpy.data.objects.get(name) is None, report
    assert [m.type for m in obj.modifiers]==['ARMATURE','SOLIDIFY']
    assert arm.show_viewport and arm.show_render and shell.show_viewport
    for a,b in zip(original,cp._arrays(mesh)):assert np.array_equal(a,b)
    # Full-output check rejects unchanged faces too; no platform override or penetration allowance.
    slot.obj=obj
    for v,co in zip(body.data.vertices,[(.04,-.1,-1),(.04,-.1,1),(.04,.9,0)]):
        v.co=co
    body.data.update();ctx.view_layer.update()
    before=set(ctx.scene.objects.keys())
    try: api.build_cloth_sim_proxy(obj.name,target_tris=len(faces),context=ctx)
    except ValueError as exc: assert 'intersects' in str(exc), str(exc)
    else: raise AssertionError('Initially penetrating garment was installed.')
    assert slot.obj==obj and set(ctx.scene.objects.keys())==before
    print('NEDO_PROXY_BLENDER_QA PASS',r,report,flush=True)


def exercise_metric_materials():
    """Physical meters, nonuniform object scaling, and material/seam ownership."""
    from blender_nedo import api,cloth_proxy as cp
    ctx=bpy.context; settings=ctx.scene.nedo_settings
    ctx.scene.unit_settings.scale_length=.01
    settings.body_object=None; settings.proxy_collider=None
    settings.cloth_items.clear()
    n=16
    geom=bpy.data.meshes.new('CentimeterBase')
    high=bpy.data.objects.new('ClothCentimeters',geom);ctx.scene.collection.objects.link(high)
    coords=[(.3*i,.3*j,0.) for j in range(n) for i in range(n)]
    faces=[]; mats=[]
    for j in range(n-1):
        for i in range(n-1):
            v=j*n+i
            faces.extend(((v,v+1,v+n+1),(v,v+n+1,v+n)))
            mats.extend((int(i>=8),)*2)
    geom.from_pydata(coords,[],faces);geom.update()
    for name in ('Inner','Outer'):geom.materials.append(bpy.data.materials.new(name))
    geom.polygons.foreach_set('material_index',np.asarray(mats,dtype=np.int32))
    for e in geom.edges:
        a,b=map(int,e.vertices)
        if a%n==8 and b%n==8:e.use_seam=True
    alternate=bpy.data.materials.new('ObjectOverride')
    high.material_slots[1].link='OBJECT';high.material_slots[1].material=alternate
    high.scale=(1.2,.8,1.1)
    ctx.view_layer.update()
    sl=settings.cloth_items.add();sl.obj=high;sl.pin_vgroup=''
    r=api.build_cloth_sim_proxy(high.name,target_tris=240,context=ctx)
    low=sl.obj; y,t=cp._arrays(low.data)
    ids=np.empty(len(y),np.int32);low.data.attributes['nedo_source_vid'].data.foreach_get('value',ids)
    assert set(range(8,n*n,n)) <= set(ids.tolist())  # all seam vertices survived
    assert low.material_slots[1].link=='OBJECT' and low.material_slots[1].material==alternate
    cols=(ids[t]%n)
    labels=np.asarray([poly.material_index for poly in low.data.polygons])
    assert {0,1}==set(labels) and np.all(cols[labels==0]<=8) and np.all(cols[labels==1]>=8)
    physical=y@np.array(low.matrix_world)[:3,:3].T*ctx.scene.unit_settings.scale_length
    edge=np.linalg.norm(physical[t]-np.roll(physical[t],1,axis=1),axis=2).max()*1000
    assert abs(edge-r['mesh_quality']['max_edge_mm'])<1.e-5 and edge<=25.
    assert r['mesh_quality']['passed'] and r['f0_collision_check']['exact_f0_self_pairs']==0
    print('NEDO_PROXY_METRIC_MATERIAL_PASS',len(t),edge,flush=True)


def exercise_lower_undercut():
    from blender_nedo.soft_cage_builder import _compact_target_weights, _lower_overhang_allowance
    from blender_nedo.exporter import _skin_patch_topology

    # A returning lower surface followed by a vertical wall. Only the
    # returning side of the crease is owned by the soft region.
    profile = np.array([[.10, 0], [.09, 0], [.08, .003], [.07, .007],
                        [.06, .012], [.05, .017], [.04, .024], [.03, .030],
                        [.03, .025], [.03, .012], [.03, 0], [.03, .14]])
    x = np.array([[s, y, z] for s in (0., .01, .02) for y, z in profile])
    n = np.tile(np.array([[0., 0., -1.]] * 2 + [[0., -.6, -.8]] * 6
                         + [[0., 1., 0.]] * 4), (3, 1))
    seed = np.tile([1.] * 8 + [0.] * 3 + [1.], 3)
    front, up = np.eye(3)[1:]
    extra = _lower_overhang_allowance(x, n, seed, front, up, .01)
    assert .015 < extra <= .025
    assert _lower_overhang_allowance(x, np.tile(front, (len(x), 1)), seed, front, up, .01) == 0.
    rot = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
    assert np.isclose(_lower_overhang_allowance(
        x @ rot + 1., n @ rot, seed, front @ rot, up @ rot, .01), extra)
    wall = .046 - extra
    eligible = (seed > .18) & (x[:, 1] > wall)
    edges = np.array([(i, i + 1) for i in range(len(x)) if i % len(profile) < 10])
    w = _compact_target_weights(x, edges, eligible, np.abs(x[:, 1] - wall))
    assert np.all(w.reshape(3, -1)[:, :8] > 0)
    assert np.all(w.reshape(3, -1)[:, 8:11] == 0)
    assert np.abs(np.diff(w[edges], axis=1)).max() <= .400001
    faces = np.array([[5, 6, 7], [6, 7, 8], [8, 9, 10]])
    compact, rim = _skin_patch_topology(faces, w > 0)
    assert rim.tolist() == [8]
    np.testing.assert_array_equal(np.r_[np.flatnonzero(w > 0), rim][compact], faces[:2])


if __name__=='__main__':
    exercise()
    exercise_metric_materials()
    exercise_lower_undercut()

