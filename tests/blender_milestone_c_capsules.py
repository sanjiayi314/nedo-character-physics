"""Blender 5.4 read-only anatomical capsule gate for MMD and regular rigs.

Usage: blender --background --factory-startup --python-exit-code 1
       --python tests/blender_milestone_c_capsules.py -- --out DIR
       --roastduck FILE --caged FILE
No source assets are saved. All receipts are repo-local under m0-results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from blender_nedo import live_preview as lp



def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def evaluated_mesh(obj, dg):
    ev = obj.evaluated_get(dg)
    mesh = ev.to_mesh()
    try:
        mesh.calc_loop_triangles()
        xyz = np.array([ev.matrix_world @ v.co for v in mesh.vertices], dtype=float)
        tri = np.array([t.vertices[:] for t in mesh.loop_triangles], dtype=int)
        return xyz, tri
    finally:
        ev.to_mesh_clear()


def fixture(reverse, transformed=False):
    # Real Blender armature with representative thigh and knee heads, but an
    # independently authored tail (MMD display orientation can face the pelvis).
    bpy.ops.wm.read_factory_settings(use_empty=True)
    arm = bpy.data.armatures.new("Rig")
    rig = bpy.data.objects.new("Rig", arm)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    hip = arm.edit_bones.new("pelvis")
    hip.head = (0, 0, 1.0)
    hip.tail = (0, 0, 1.2)
    for side, x in (("l", .13), ("r", -.13)):
        thigh_name = f"cf_j_thigh00_{side.upper()}" if reverse else f"thigh_{side}"
        shin_name = f"cf_j_leg01_{side.upper()}" if reverse else f"calf_{side}"
        thigh = arm.edit_bones.new(thigh_name)
        thigh.head = (x, 0, 1.0)
        thigh.tail = (x, 0, 1.10 if reverse else .6)
        thigh.parent = hip
        calf = arm.edit_bones.new(shin_name)
        calf.head = (x, 0, .6)
        calf.tail = (x, 0, .2)
        calf.parent = thigh
    bpy.ops.object.mode_set(mode="OBJECT")
    # Scene mesh is made of genuine cylindrical thigh surfaces, with cage
    # vertices on a nested shell. Separate cage mesh is not needed to test
    # _auto_fit_body_capsules' strict nearest-vertex radius constraint.
    verts, faces, cage = [], [], []
    for x in (.13, -.13):
        off = len(verts)
        n, count = 48, 21
        for z in np.linspace(.45, 1.15, count):
            for t in np.linspace(0, 2*np.pi, n, endpoint=False):
                verts.append((x + .083*np.cos(t), .083*np.sin(t), z))
                cage.append((x + .070*np.cos(t), .070*np.sin(t), z))
        for k in range(count - 1):
            for i in range(n):
                j = (i + 1) % n
                faces.append((off+k*n+i, off+k*n+j, off+(k+1)*n+j))
                faces.append((off+k*n+i, off+(k+1)*n+j, off+(k+1)*n+i))
        # End-cap triangles with outward winding to make the witness manifold.
        for i in range(1,n-1):
            faces.append((off,off+i+1,off+i))
            a=off+(count-1)*n
            faces.append((a,a+i,a+i+1))
    me = bpy.data.meshes.new("ThighSurface")
    me.from_pydata(verts, [], faces)
    me.update()
    body = bpy.data.objects.new("Body", me)
    bpy.context.collection.objects.link(body)
    if transformed:
        # Shared affine object scale/rotation/translation with metre-unit world
        # distances; bone local display coordinates cannot be used as metres.
        from mathutils import Matrix, Euler
        mw=Matrix.Translation((.31,-.04,.22)) @ Euler((.16,-.37,.21)).to_matrix().to_4x4() @ Matrix.Diagonal((1.2,.85,1.15,1.))
        rig.matrix_world=body.matrix_world=mw
        cage=[mw @ Vector(p) for p in cage]
    bpy.context.view_layer.update()
    return body, rig, np.asarray(cage)



def point_segment_sq(point, a, b):
    seg = b-a
    den = np.einsum("ij,ij->i",seg,seg)
    t = np.divide(np.einsum("ij,ij->i",point-a,seg),den,out=np.zeros(len(seg)),where=den>1e-28)
    d = point-a-np.clip(t,0,1)[:,None]*seg
    return np.einsum("ij,ij->i",d,d)


def exact_surface_distance_below(p0,p1,vertices,triangles,bvh):
    """Finite segment/triangle minimum via endpoint/face + edge/edge.
    The remaining interior/interior case is direct line-plane intersection.
    """
    P=vertices[triangles]
    d=p1-p0
    # Segment-plane crossing with barycentrics, all triangles.
    edge1=P[:,1]-P[:,0]; edge2=P[:,2]-P[:,0]
    h=np.cross(d,edge2); det=np.einsum("ij,ij->i",edge1,h)
    inv=np.divide(1.,det,out=np.zeros(len(det)),where=np.abs(det)>1e-20)
    rel=p0-P[:,0]
    beta=np.einsum("ij,ij->i",rel,h)*inv
    q=np.cross(rel,edge1)
    gamma=(q@d)*inv
    t=np.einsum("ij,ij->i",edge2,q)*inv
    crossing=(np.abs(det)>1e-20)&(beta>=0)&(gamma>=0)&(beta+gamma<=1)&(t>=0)&(t<=1)
    if np.any(crossing):
        return 0.
    # Endpoint to triangle minima are true BVH nearest distances. Remaining
    # constrained edge candidates comprise endpoints to opposite segment plus
    # interior/interior closest lines when their parameters are in range.
    edge=P[:,[0,1,2],:].reshape(-1,3); end=P[:,[1,2,0],:].reshape(-1,3)
    U=end-edge; r=edge-p0
    uu=np.einsum("ij,ij->i",U,U); ud=U@d; dd=d@d
    ur=np.einsum("ij,ij->i",U,r); dr=r@d
    denom=uu*dd-ud*ud
    su=np.divide(ud*dr-dd*ur,denom,out=np.zeros(len(denom)),where=denom>1e-24)
    sd=np.divide(uu*dr-ud*ur,denom,out=np.zeros(len(denom)),where=denom>1e-24)
    delta=r+su[:,None]*U-sd[:,None]*d
    sq=np.einsum("ij,ij->i",delta,delta)
    valid=(denom>1e-24)&(su>=0)&(su<=1)&(sd>=0)&(sd<=1)
    inner=np.min(sq[valid]) if valid.any() else np.inf
    p0s=point_segment_sq(p0,edge,end); p1s=point_segment_sq(p1,edge,end)
    coord0=(edge-p0)@d/dd; coord1=(end-p0)@d/dd
    d0=edge-p0-np.clip(coord0,0,1)[:,None]*d
    d1=end-p0-np.clip(coord1,0,1)[:,None]*d
    answer=min(float(bvh.find_nearest(Vector(p0))[3])**2,float(bvh.find_nearest(Vector(p1))[3])**2,
               float(p0s.min()),float(p1s.min()),float(np.einsum("ij,ij->i",d0,d0).min()),
               float(np.einsum("ij,ij->i",d1,d1).min()),float(inner))
    return float(np.sqrt(answer))


def parity(tree,point,direction):
    d=Vector(direction).normalized(); origin=Vector(point); hits=0
    # Ray crosses this mesh only; epsilon nudge avoids re-hitting same face.
    for _ in range(256):
        location,_,index,distance=tree.ray_cast(origin,d)
        if index is None:
            return hits%2
        hits+=1
        origin=location+1e-6*d
    raise RuntimeError("ray parity nonconvergent")

def measure(body, rig, cage, names, require_surface=True, cage_meshes=()):
    dg = bpy.context.evaluated_depsgraph_get()
    vertices, faces = evaluated_mesh(body,dg)
    ev = rig.evaluated_get(dg)
    cap_list = lp._auto_fit_body_capsules(body, rig, vertices, cage, depsgraph=dg)
    caps = {x.name: x for x in cap_list}
    tree = BVHTree.FromPolygons(vertices.tolist(), faces.tolist(), all_triangles=True)
    edges=np.sort(faces[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1)
    _,usage=np.unique(edges,axis=0,return_counts=True)
    record = {"body_vertices": len(vertices), "cage_vertices": len(cage),
              "body_open_edges":int(np.count_nonzero(usage==1)),
              "body_nonmanifold_edges":int(np.count_nonzero(usage>2)),
              "all_capsules": [c.name for c in cap_list], "thighs": {}}
    cage_bvhs=[(v,f,BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True))
               for v,f in cage_meshes if len(f)]
    for side, (thigh_name, knee_name) in names.items():
        cap = caps["thigh_"+side]
        assert cap.bone_name.lower() == thigh_name.lower(), (cap.bone_name, thigh_name)
        start = np.array(ev.matrix_world @ ev.pose.bones[thigh_name].head)
        end = np.array(ev.matrix_world @ ev.pose.bones[knee_name].head)
        display_tail = np.array(ev.matrix_world @ ev.pose.bones[thigh_name].tail)
        p0, p1 = np.array(cap.p0_rest_bl), np.array(cap.p1_rest_bl)
        axis = end - start
        assert np.linalg.norm(axis) > .03
        project = (np.vstack([p0,p1])-start) @ axis / (axis@axis)
        perp = np.linalg.norm(np.vstack([p0,p1])-start-project[:,None]*axis,axis=1)
        assert 0 <= project[0] < project[1] <= 1, (project, cap)
        assert float(perp.max()) < 1e-5, perp
        # Segment surface clearance measured conservatively: distance function is
        # 1-Lipschitz; exact BVH nearest triangle at spacing <= .5mm minus half
        # sample spacing bounds unsampled distances from below.
        length = np.linalg.norm(p1-p0)
        samples = max(2, int(np.ceil(length/.0005))+1)
        line = np.linspace(p0,p1,samples)
        nearest = [tree.find_nearest(Vector(q)) for q in line]
        surface = min(r[3] for r in nearest)-cap.radius
        surface_lb = surface-length/(samples-1)*.5
        exact=exact_surface_distance_below(p0,p1,vertices,faces,tree)-cap.radius
        assert exact >= surface_lb-2e-6, (exact,surface_lb)
        assert exact <= surface+2e-6, (exact,surface)
        directions=((1,.31,.11),(-.37,1,.2),(.21,-.4,1))
        parity_results=[[parity(tree,q,v) for v in directions] for q in (p0,(p0+p1)*.5,p1)]
        normals_inside=[float((Vector(q)-r[0]).dot(r[1]))<0 for q,r in zip(line,nearest)]
        # Closure can be broken at unrelated mesh components (eyes etc.);
        # document that limitation. All tested axial points require ray-majority
        # inside and the local triangle normal sign, not just unsigned distance.
        assert all(sum(x)>=2 for x in parity_results), parity_results
        cage_clear = float(np.min(lp._point_segment_dists(cage,p0,p1)) - cap.radius) if len(cage) else None
        cage_tri_clear=[(exact_surface_distance_below(p0,p1,v,f,bvh)-cap.radius)*1000
                        for v,f,bvh in cage_bvhs]
        cage_outside=[[parity(bvh,q,ray) for ray in directions] for v,f,bvh in cage_bvhs
                      for q in (p0,(p0+p1)*.5,p1)]
        evaluated, _ = lp._evaluate_capsules_bl(cap_list,body,rig,dg,None,1/60,zero_velocity=True)
        ci = next(i for i,c in enumerate(cap_list) if c.name == cap.name)
        # p0/p1 produced by actual local-bone representation must roundtrip.
        np.testing.assert_allclose(evaluated[ci,:3],p0,atol=2e-6,rtol=0)
        np.testing.assert_allclose(evaluated[ci,3:6],p1,atol=2e-6,rtol=0)
        item = dict(bone=cap.bone_name,knee=knee_name,hip=start.tolist(),knee_world=end.tolist(),
                   display_tail=display_tail.tolist(),p0=p0.tolist(),p1=p1.tolist(),
                   projection=project.tolist(),perpendicular_error_mm=float(perp.max()*1000),
                   radius_mm=cap.radius*1000,cage_vertex_clearance_mm=None if cage_clear is None else cage_clear*1000,
                   body_surface_sample_min_mm=surface*1000,body_surface_lower_bound_mm=surface_lb*1000,
                   body_sample_count=samples,body_surface_exact_min_mm=exact*1000,
                   inside_ray_parity=parity_results,normal_inside_count=sum(normals_inside), cage_surface_min_mm=min(cage_tri_clear) if cage_tri_clear else None, cage_surface_clearances_mm=cage_tri_clear, cage_inside_ray_parity=cage_outside)
        record["thighs"][side] = item
        print("CAPSULE_RESULT", json.dumps(item), flush=True)
        if cage_clear is not None:
            assert cage_clear >= .004-2e-7, item
        if cage_tri_clear:
            assert min(cage_tri_clear) >= 4.0-2e-4, item
            assert all(sum(x)==0 for x in cage_outside), item
        if require_surface:
            assert exact >= .004-2e-7, item
            assert all(normals_inside), item
    return record


def real_fixture(path):
    before = digest(path)
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
    body = bpy.context.scene.objects["Body  xiaoyu"]
    rig = next((m.object for m in body.modifiers if m.type=="ARMATURE" and m.object is not None), None)
    if rig is None:
        rig = bpy.context.scene.objects["Armature  xiaoyu"]
    dg = bpy.context.evaluated_depsgraph_get()
    cage_meshes = [evaluated_mesh(o,dg) for o in bpy.context.scene.objects
             if o.type=="MESH" and o.name.startswith("NeDO_Cage_")]
    cage = np.concatenate([x[0] for x in cage_meshes]) if cage_meshes else np.empty((0,3))
    names = {s:(f"cf_j_thigh00_{s.upper()}",f"cf_j_leg01_{s.upper()}") for s in ("l","r")}
    result = measure(body,rig,cage,names,cage_meshes=cage_meshes)
    result.update({"source":str(path),"sha256_before":before,"sha256_after":digest(path),
                   "source_unchanged":digest(path)==before})
    assert result["source_unchanged"]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--roastduck",type=Path,required=True)
    parser.add_argument("--caged",type=Path,required=True)
    a=parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    out = a.out.resolve()
    assert out.is_relative_to(ROOT/"m0-results") and not out.exists()
    out.mkdir(parents=True)
    report={"blender":bpy.app.version_string,"passed":False,"scenes":{}}
    assert bpy.app.version[:2]==(5,4)
    try:
        for reverse in (False,True):
            body,rig,cage=fixture(reverse)
            names={s:(f"cf_j_thigh00_{s.upper()}",f"cf_j_leg01_{s.upper()}") if reverse
                   else (f"thigh_{s}",f"calf_{s}") for s in ("l","r")}
            report["scenes"]["reverse_tail" if reverse else "normal"] = measure(body,rig,cage,names)
        body,rig,cage=fixture(True,True)
        names={s:(f"cf_j_thigh00_{s.upper()}",f"cf_j_leg01_{s.upper()}") for s in ("l","r")}
        report["scenes"]["reverse_nonuniform_world"]=measure(body,rig,cage,names)
        for label,path in (("roastduck",a.roastduck),("roastduck_6cages",a.caged)):
            report["scenes"][label] = real_fixture(path)
        report["passed"]=True
    except BaseException:
        report["trace"]=traceback.format_exc()
        raise
    finally:
        (out/"receipt.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print("MILESTONE_C_CAPSULES: PASS",len(report["scenes"]),flush=True)


if __name__=="__main__":
    main()
