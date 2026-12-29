"""Blender-headless Milestone A acceptance. Creates its own character; never opens a .blend.

Run blender -b -noaudio --factory-startup --python-exit-code 1
    --python tests/blender_milestone_a_e2e.py -- --mode dirty --out <empty workspace dir>
Use --mode k0 and --src <v0.8.3 package snapshot> for an independent byte comparator.
Set NEDO_A_CPU_PYTHON, NEDO_A_CPU_CONFIG for a qualified, real CPU reference installation.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import traceback
import zipfile

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def signature(obj):
    """Fingerprint all original data coordinates/topology/group assignments, not modifiers."""
    mesh = obj.data
    h = hashlib.sha256()
    for v in mesh.vertices:
        h.update(struct.pack("<3f", *v.co))
        for g in v.groups:
            h.update(struct.pack("<if", g.group, g.weight))
        h.update(b"/")
    for e in mesh.edges:
        h.update(struct.pack("<2i", *e.vertices))
    for f in mesh.polygons:
        h.update(np.asarray(f.vertices, dtype="<i4").tobytes()+b"/")
    return h.hexdigest()


def garment(rig, dirty, seam=False, moving_fold=False):
    n = 7
    outer = [(float((i-3)*.008), float(.129 - (.0096 if 2<=i<=4 and 1<=j<=3 and dirty else 0)), float(1.19+j*.008))
             for j in range(n) for i in range(n)]
    tris = []
    for j in range(n-1):
        for i in range(n-1):
            a = j*n+i
            tris.extend(((a,a+n,a+1),(a+1,a+n,a+n+1)))
    v = list(outer)
    faces = list(tris)
    pins = [n*(n-1),n*(n-1)+n-1]
    if seam:
        left=[j*n+3 for j in range(n)]
        right=list(range(len(v),len(v)+len(left)))
        v.extend(outer[i] for i in left)
        sides=dict(zip(left,right))
        faces=[tuple(sides.get(i,i) for i in f) if all(i % n>=3 for i in f) else f for f in faces]
    if dirty:
        # 0.4 mm matching reverse-wound backing, paired sheets, plus true small
        # crossed pleat triangles spatially disjoint from the duplicate backing.
        v += [(x,y-.0004,z) for x,y,z in outer]
        faces += [tuple(i+len(outer) for i in reversed(f)) for f in tris]
        b=len(v)
        v += [(.049,.139,1.211),(.064,.139,1.211),(.055,.139,1.225),
              (.052,.136,1.216),(.060,.143,1.218),(.054,.143,1.222)]
        faces += [(b,b+2,b+1),(b+3,b+4,b+5)]
        # This stitched waist pleat is hard-pinned to the stationary root. The
        # upper bodice and its two hem pins follow the strongly bending chest.
        # Authored cross folds which worsen under motion must still fail closed.
        if not moving_fold: v[b:b+6] = [(x,y,z-.48) for x,y,z in v[b:b+6]]
        pins.extend(range(b,b+6))
        # A genuine zero-area orphan face, not part of a protected pin star.
        b=len(v); v += [(-.055+i*.002,.130,1.209) for i in range(3)]
        faces += [(b,b+1,b+2)]
    m=bpy.data.meshes.new("DanceSourceMesh")
    m.from_pydata(v,[],faces); m.update()
    ob=bpy.data.objects.new("DanceSource",m); bpy.context.collection.objects.link(ob)
    if seam:
        ob.vertex_groups.new(name="Stitch_A").add(left,1.,"REPLACE")
        ob.vertex_groups.new(name="Stitch_B").add(right,1.,"REPLACE")
    ob.parent=rig
    vg=ob.vertex_groups.new(name="Chest"); vg.add(list(range(len(v))),1.,"REPLACE")
    if dirty and not moving_fold:
        vg.remove(pins[2:]);ob.vertex_groups.new(name="Root").add(pins[2:],1.,"REPLACE")
    vg=ob.vertex_groups.new(name="DancePins"); vg.add(pins,1.,"REPLACE")
    mod=ob.modifiers.new("Skin","ARMATURE"); mod.object=rig
    return ob,pins


def cache(path):
    raw=path.read_bytes()
    _,_,n,start,step,nf=struct.unpack("<12siiffi",raw[:32])
    assert len(raw)==32+12*n*nf
    return start,step,np.frombuffer(raw, dtype="<f4", offset=32).reshape(nf,n,3)


def fixture(a, work, report):
    sys.path.insert(0,str(a.src.resolve()))
    import blender_nedo
    from blender_nedo import api
    from blender_nedo.exporter import export_job_bundle
    from blender_nedo.importer import import_job_result
    assert Path(blender_nedo.__file__).resolve().is_relative_to(a.src.resolve())
    blender_nedo.register()
    spec=importlib.util.spec_from_file_location("old_fixture", ROOT/"tests/test_blender_headless.py")
    prior=importlib.util.module_from_spec(spec); spec.loader.exec_module(prior)
    base=prior._build_test_scene(work)
    arm,body,cage=(base[k] for k in ("arm_obj","body_obj","cage_obj"))
    bpy.data.objects.remove(base["cloth_obj"], do_unlink=True)
    body.modifiers.remove(body.modifiers["Body_Solidify"])
    arm.animation_data_clear(); arm.location=(0.,0.,0.); arm.rotation_euler=(0.,0.,0.)
    scene=bpy.context.scene
    settings=scene.nedo_settings
    for key,tgt in (("sync_dir",work/"sync"),("cache_dir",work/"cache")):
        setattr(settings,key,str(tgt))
    s,e=10,12; k=0 if a.mode=="k0" else a.preroll_frames
    settings.frame_start=scene.frame_start=s; settings.frame_end=scene.frame_end=e
    settings.body_object=body; settings.iterations=30; settings.substeps=1 if a.mode=="k0" else a.substeps
    settings.execution_mode="FOLDER_SYNC"
    # Native duplicated collider: same articulated render body, exactly matching except
    # for an intentional recess behind the soft cage. No voxel noise or boolean holes.
    proxy=body.copy(); proxy.data=body.data.copy(); proxy.name="RigidWithChestRecess"
    bpy.context.collection.objects.link(proxy)
    proxy.shape_key_clear()
    for v in proxy.data.vertices:
        if v.co.y<-.119 and abs(v.co.x)<=.16 and .90<v.co.z<1.50: v.co.y+=.0148
    proxy.data.update(); settings.proxy_collider=proxy
    slot=settings.soft_items.add(); slot.cage_obj=cage; slot.target_body_obj=body
    slot.target_vgroup="Soft_Chest"; slot.pin_vgroup="Pin_Chest"; slot.preset="SOFT_4KPA"
    cage.parent=arm; cage.vertex_groups.new(name="Chest").add(list(range(len(cage.data.vertices))),1.,"REPLACE")
    cage.modifiers.new("CageRigid","ARMATURE").object=arm
    pb=arm.pose.bones["Chest"]; pb.rotation_mode="XYZ"
    for frame, angle in ((s,38.),(e,39.)):
        pb.rotation_euler=(math.radians(angle),0.,0.); pb.keyframe_insert("rotation_euler",frame=frame)
    cloth,pins=garment(arm,a.mode.startswith("dirty"),a.mode=="seam",a.mode=="dirty_moving_fold"); ob=cloth
    slot=settings.cloth_items.add(); slot.obj=cloth; slot.pin_vgroup="DancePins"
    scene.frame_set(s); bpy.context.view_layer.update()
    original=signature(cloth)
    report.update({"mode":a.mode,"original_mesh_sha256":original,"inputVertexCount":len(cloth.data.vertices),
                   "sourcePins":len(pins),"danceFirstDegrees":38,"frame_range":[s,e],"K":k,"substeps":settings.substeps})
    if a.mode=="seam":
        slot.seam_group_a="Stitch_A";slot.seam_group_b="Stitch_B";slot.seam_open_frame=s+1
        settings.preroll_frames=0
        states=[]
        for kk in (0,k):
            settings.preroll_frames=kk
            _,bundle=export_job_bundle(bpy.context,settings,work/"sync")
            with np.load(Path(bundle)/"job.npz",allow_pickle=False) as pack:
                config=json.loads(bytes(pack["config_json"]));seams=config["cloths"][0]["seam_pairs"]
                event=config["cloths"][0]["seam_open_frame"]
                assert len(seams)==7 and event==1+kk
                pos=pack["cloth_0_rest"];assert all(np.array_equal(pos[i],pos[j]) for i,j in seams)
                states.append({"K":kk,"solver_relative_seam_open_frame":event,"pairs":seams})
        report["seam"]=states;report["passed"]=True;return
    if k:
        settings.preroll_frames=k; settings.initial_overlap_exemption=True
        ret=api.build_cloth_sim_proxy(cloth.name,context=bpy.context,target_tris=128,
            strip_inner_shell=True,sanitize_topology=True,merge_distance_m=.0001,auto_clearance_mm=2.5)
        report["proxy"]=ret; ob=slot.obj
        assert ob != cloth and signature(cloth)==original
        ids=np.empty(len(ob.data.vertices),dtype=np.int32)
        ob.data.attributes["nedo_source_vid"].data.foreach_get("value",ids)
        pg=ob.vertex_groups["DancePins"]
        actual={int(ids[v.index]):g.weight for v in ob.data.vertices for g in v.groups if g.group==pg.index and g.weight>0}
        assert actual=={p:1. for p in pins},actual
        locked={int(i) for f in cloth.data.polygons if any(i in pins for i in f.vertices) for i in f.vertices}
        for sid in locked:
            ix=np.where(ids==sid)[0]; assert len(ix)==1
            assert (np.asarray(ob.data.vertices[int(ix[0])].co,dtype='<f4').tobytes()==
                    np.asarray(cloth.data.vertices[sid].co,dtype='<f4').tobytes())
        report["pin_and_native_one_ring_exact_count"]=len(locked)
        assert len(ob.data.polygons)<len(cloth.data.polygons)
    result=api.run_preflight(deep=True,context=bpy.context); report["preflight"]=result
    assert result["ok"],result["errors"]
    if a.fixed_transport_id:
        # Isolate the (otherwise random) transport UUID for all-byte differential
        # testing of independent workspaces. No physics, validation or clock mocked.
        assert a.mode=="k0"
        from unittest.mock import patch
        import uuid
        from types import SimpleNamespace
        import blender_nedo.exporter as exporter
        fixed=SimpleNamespace(uuid4=lambda: uuid.UUID("6c07fae0a12040469b59d8096e1e86df"))
        with patch.object(exporter,"uuid",fixed):
            uid,inp=export_job_bundle(bpy.context,settings,work/"sync")
    else:
        uid,inp=export_job_bundle(bpy.context,settings,work/"sync")
    inp=Path(inp)
    job=inp/"job.npz"; report["job"]=str(job)
    report["jobNpzSha256"]=hashlib.sha256(job.read_bytes()).hexdigest()
    with zipfile.ZipFile(job) as z:
        report["npyMemberSha256"]={n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if n!="config_json.npy"}
    with np.load(job, allow_pickle=False) as data:
        cfg=json.loads(bytes(data["config_json"])); report["config"]=cfg
        if k:
            assert "ignored_self_pairs" in data and len(data["ignored_self_pairs"])>0
            report["exemptPairs"]=data["ignored_self_pairs"].tolist()
            assert cfg["preroll_frames"]==k
            for key in ("body_frames","cloth_0_frames","soft_0_target_frames"):
                if key not in data: continue
                x=data[key]; assert len(x)==e-s+1+k
                report.setdefault("pathMotionM",{})[key]=float(np.max(np.linalg.norm(x[0]-x[k],axis=-1)))
                assert report["pathMotionM"][key]>.005
    write(work/"stage.json", report)
    if a.no_cpu: return
    out=work/"sync"/"outbox"/uid;out.parent.mkdir(parents=True,exist_ok=True)
    cmd=[str(a.python),"-I","-S","-B",str(ROOT/"tests/milestone_a_cpu_probe.py"),"--repo",str(ROOT),
         "--src",str(a.src),"--job",str(inp),"--out",str(out),"--work",str(work),"--runtime",str(a.config)]
    if a.replay is not None:
        # Diagnosis only; a final acceptance run never reuses an old solution.
        source=a.replay.resolve()
        assert source.is_relative_to(ROOT/"m0-results")
        prev=json.loads((source/"evidence.json").read_text(encoding="utf-8"))
        assert prev["original_mesh_sha256"]==original and prev["npyMemberSha256"]==report["npyMemberSha256"]
        assert prev["K"]==report["K"] and prev["config"]["solver"]==report["config"]["solver"]
        out=source/"sync"/"outbox"/Path(prev["job"]).parent.name
        assert (out/"done.flag").is_file()
        report["diagnosticReplayedCPU"]=str(out)
    else:
        with (work/"cpu.log").open("w",encoding="utf-8") as log:
            p=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=False,
                             creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        report["cpu_exit"]=p.returncode; assert p.returncode==0,(work/"cpu.log").read_text(encoding="utf-8", errors="replace")[-4000:]
    attached=import_job_result(bpy.context,settings,out)
    mod=next(m for m in ob.modifiers if m.type=="MESH_CACHE")
    assert abs(mod.frame_start-s)<1e-7,mod.frame_start
    raw=cache(out/"cloth_0.pc2")[2]; cached=cache(Path(bpy.path.abspath(mod.filepath)))[2]
    assert len(raw)==e-s+1+k and len(cached)==e-s+1, (raw.shape,cached.shape)
    assert np.array_equal(raw[k:],cached),(raw.shape,cached.shape,np.max(abs(raw[k:]-cached)))
    assert np.isfinite(raw).all() and signature(cloth)==original
    sraw=cache(out/"soft_0_body.pc2")[2]
    body_cache=next(m for m in body.modifiers if m.type=="MESH_CACHE" and m.name.startswith("NeDO_"))
    scached=cache(Path(bpy.path.abspath(body_cache.filepath)))[2]
    assert np.array_equal(sraw[k:],scached) and body_cache.frame_start==s and np.isfinite(sraw).all()
    report["rawSoftPC2Sha256"]=hashlib.sha256((out/"soft_0_body.pc2").read_bytes()).hexdigest()
    report["allSoftSlicesEqual"]=True
    report.update({"imported":attached,"rawFrames":len(raw),"importedFrames":len(cached),
        "firstVisibleEqualsSolverK":True,"allSlicesEqual":True,"meshCacheFrameStart":mod.frame_start,
        "finalSourceSha256":signature(cloth),"rawPC2Sha256":hashlib.sha256((out/"cloth_0.pc2").read_bytes()).hexdigest()})
    if k:
        from blender_nedo.bake_exporter import export_baked_cache
        from blender_nedo.deep_preflight import find_triangle_intersections
        ob.data.calc_loop_triangles()
        tri=np.array([tuple(t.vertices) for t in ob.data.loop_triangles])
        allowed={tuple(map(int,p[1:])) for p in report["exemptPairs"]}
        frames=[]
        for f,positions in enumerate(raw):
            overlaps={tuple(map(int,p)) for p in find_triangle_intersections(positions,tri)}
            frames.append({"solverIndex":f,"pairs":sorted(overlaps),"newPairs":sorted(overlaps-allowed)})
        report["acceptedFrameProxyIntersections"]=frames
        assert not any(row["newPairs"] for row in frames)
        report["visualScope"]=("Only the existing authored high-mesh self-overlap is allowed in visual binding; "
            "this is not a simulated-pair exemption or a claim that render triangles never intersect. "
            "Independent geometric counts here refer to the complete simulated proxy at each accepted output frame.")
        bind=api.bind_cloth_followers(ob.name,context=bpy.context,allow_visual_self_intersection=True,
                                     anti_poke_through_mm=0)
        assert bind["ok"] and signature(cloth)==original
        assert any(m.type=="SURFACE_DEFORM" and m.is_bound and m.target==ob for m in cloth.modifiers)
        report["boundOriginalMesh"]=bind
        for fmt,ext in (("ALEMBIC","abc"),("USD","usda")):
            tgt=work/("dance."+ext)
            baked=export_baked_cache(bpy.context,settings,tgt,export_format=fmt)
            assert baked["ok"] and baked["frame_range"]==[s,e] and tgt.stat().st_size>0
            report[fmt]=baked
        usd=(work/"dance.usda").read_text(encoding="utf-8")
        import re
        for key,wanted in (("startTimeCode",s),("endTimeCode",e)):
            val=re.search(r"\b"+key+r"\s*=\s*([-0-9.]+)",usd); assert val and float(val[1])==wanted,val
        # Independently read the authored Alembic time range via Blender; this
        # happens last, in a disposable unsaved scene, after the source hash check.
        scene.frame_start=1;scene.frame_end=2
        ret=bpy.ops.wm.alembic_import(filepath=str(work/"dance.abc"),set_frame_range=True,
                                      as_background_job=False)
        assert "FINISHED" in ret and [scene.frame_start,scene.frame_end]==[s,e],(ret,scene.frame_start,scene.frame_end)
        report["abcReimportFrameRange"]=[scene.frame_start,scene.frame_end]
    report["passed"]=True


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("k0","dirty","dirty_moving_fold","seam"),default="dirty");p.add_argument("--out",required=True,type=Path)
    p.add_argument("--fixed-transport-id",action="store_true")
    p.add_argument("--replay",type=Path,help="diagnostic only, strict identical geometry/pin input")
    p.add_argument("--preroll-frames",type=int,default=15)
    p.add_argument("--substeps",type=int,default=4)
    p.add_argument("--src",type=Path,default=ROOT);p.add_argument("--no-cpu",action="store_true")
    p.add_argument("--python",type=Path,default=os.environ.get("NEDO_A_CPU_PYTHON",r"D:\miniforge\python.exe"))
    p.add_argument("--config",type=Path,default=os.environ.get("NEDO_A_CPU_CONFIG",str(ROOT/
          "m0-results/v090_release_candidate/review_stage/native_config.json")))
    a=p.parse_args(sys.argv[sys.argv.index("--")+1:]);work=a.out.resolve()
    assert work.is_relative_to(ROOT/"m0-results") and not work.exists(),work
    work.mkdir(parents=True); report={"blender":bpy.app.version_string,"passed":False}
    try: fixture(a,work,report)
    except BaseException as exc:
        report["error"]=repr(exc);report["trace"]=traceback.format_exc();raise
    finally: write(work/"evidence.json",report)
    print("MILESTONE_A_E2E",report["passed"],work,flush=True)


if __name__=="__main__":main()
