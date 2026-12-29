"""Real Blender close-up band compression qualification: static fixture, no source assets."""
import argparse, json, math, hashlib, struct, sys, traceback, subprocess, os
from pathlib import Path
import bpy
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def write(p,x): p.write_text(json.dumps(x,indent=2,default=str),encoding="utf-8")
def mesh(name,v,f):
    m=bpy.data.meshes.new(name); m.from_pydata(v,[],f); m.update()
    o=bpy.data.objects.new(name,m); bpy.context.collection.objects.link(o); return o
def group(o,name,ids,weight=1.):
    g=o.vertex_groups.new(name=name)
    if len(ids): g.add(list(ids),weight,"REPLACE")
    return g
def dome(r,h,n,center):
    # Exact axial cross-sections at load and shoulder sites. Stagger neighboring rings.
    levels=np.array([-.94,-.72,-.43,-.23,-.10,0,.10,.23,.43,.72,.94])
    v=[(0,0,center-h)]; f=[]
    for k,z in enumerate(levels):
        rr=r*math.sqrt(1-z*z)
        for i in range(n):
            a=math.tau*(i+(k%2)*.5)/n; v.append((rr*math.cos(a),rr*math.sin(a),center+h*z))
    v.append((0,0,center+h))
    for i in range(n):
        j=(i+1)%n; f.append((0,1+j,1+i))
        for k in range(len(levels)-1):
            a=1+k*n+i;b=1+k*n+j;c=b+n;d=a+n
            f.extend(((a,b,d),(b,c,d)))
        f.append((len(v)-1,1+(len(levels)-1)*n+i,1+(len(levels)-1)*n+j))
    return v,f
def box():
    v=[(x,y,z) for z in (0.05,.475) for y in (-.025,.025) for x in (-.025,.025)]
    f=[(0,2,3),(0,3,1),(4,5,7),(4,7,6),(0,1,5),(0,5,4),(2,6,7),(2,7,3),(0,4,6),(0,6,2),(1,3,7),(1,7,5)]
    return v,f
def create(a):
    import blender_nedo
    blender_nedo.register()
    bpy.ops.object.select_all(action="SELECT"); bpy.ops.object.delete(use_global=False)
    center=.60; radius=.085; half=.115
    v,f=dome(radius,half,a.sectors,center)
    cage=mesh("CloseupClosedDome",v,f)
    mount_distance=.04 if a.tight_mount else half*.70
    assert not a.tight_mount or a.dual_mount
    pins=[i for i,p in enumerate(v) if p[2]<center-mount_distance or (a.dual_mount and p[2]>center+mount_distance)]
    group(cage,"MountCap",pins)
    # Render skin is strictly inside closed cage; support below is stationary.
    skinv=[(x*.967,y*.967,center+(z-center)*.967) for x,y,z in v]
    bv,bf=box()
    if a.dual_mount:
        top=[(x,y,.725+(.475-z)*.18) for x,y,z in bv]; k=len(bv)
        bv+=top; bf+=[tuple(i+k for i in reversed(t)) for t in bf]
    off=len(skinv)
    body=mesh("MountedSkin",skinv+bv,f+[tuple(i+off for i in t) for t in bf])
    group(body,"Skin",range(len(v)))
    proxy=mesh("StationaryMount",bv,bf)
    # Independent split seam, no weld; material U is monotonic across each triangle.
    # Paired seam endpoints are exactly equal, not sin(2pi) roundoff.
    clothv=[]; faces=[]; zs=[-.009,0,.009]
    n=a.sectors
    for i in range(n+1):
        ang=math.tau*(i%n)/n
        for z in zs:
            rr=radius*math.sqrt(1-(z/half)**2)+.0035
            clothv.append((rr*math.cos(ang),rr*math.sin(ang),center+z))
    for i in range(n):
        for j in range(2):
            b=i*3+j; faces.extend(((b,b+3,b+1),(b+3,b+4,b+1)))
    band=mesh("HighTensileBand",clothv,faces)
    u=group(band,"MaterialU",[])
    for i in range(n+1): u.add([i*3,i*3+1,i*3+2],i/n,"REPLACE")
    group(band,"SeamA",[0,1,2]);group(band,"SeamB",[3*n,3*n+1,3*n+2])
    cv=group(band,"AxialGuide",range(len(clothv))) # stationary height-only garment fixture, no radial constraint
    scene=bpy.context.scene; scene.render.fps=30;scene.render.fps_base=1.
    s=scene.nedo_settings
    s.sync_dir=str(a.out/"sync");s.cache_dir=str(a.out/"cache")
    s.frame_start=scene.frame_start=1;s.frame_end=scene.frame_end=a.frames
    s.body_object=body;s.proxy_collider=proxy;s.execution_mode="FOLDER_SYNC"
    s.substeps=a.substeps;s.iterations=30;s.pre_roll_seconds=a.settle
    s.global_poisson=.48;s.global_soft_damping=10.;s.global_damping_rate=4.
    s.global_friction=.4;s.cloth_contact_radius=.0015;s.body_contact_radius=.002
    if hasattr(s,"quality_preset"): s.quality_preset="CLOSEUP_HIGH_PRECISION"
    slot=s.soft_items.add();slot.cage_obj=cage;slot.target_body_obj=body;slot.target_vgroup="Skin";slot.pin_vgroup="MountCap"
    slot.young_modulus=a.modulus;slot.gravity_scale=0.
    c=s.cloth_items.add();c.obj=band;c.stretch_scale=400.;c.density=.35;c.bending_ke=.0002
    c.pin_vgroup="AxialGuide"; c.pin_axes="Z"; c.pin_stiffness=100.
    c.shrink_ratio=a.shrink;c.shrink_start_frame=2;c.shrink_end_frame=10;c.shrink_group="MaterialU"
    c.seam_group_a="SeamA";c.seam_group_b="SeamB";c.seam_open_frame=19
    s.stitch_stiffness=100000.
    scene.frame_set(1);bpy.context.view_layer.update()
    return s,body,band,cage,{"axis":"Blender Z / NeDO Y","center_m":center,"cage_radius_m":radius,"cage_half_height_m":half,"load_frames_blender":[10,18],"release_frames_blender":[19,a.frames],"pin_indices":pins,"material_u":"monotone circumferential i/n, duplicated split seam","band_half_width_m":.009,"shoulder_windows_m":[[-.032,-.012],[.012,.032]],"no_source_asset":True,"dual_stationary_mount":a.dual_mount,"mount_distance_m":mount_distance,"static_pre_roll_seconds":a.settle,"gravity_scale":0.,"externally_prescribed_radial_force":False,"cloth_gravity_active":True,"cloth_static_axial_guide_pin_stiffness":100.0,"cloth_static_axial_guide_pin_axes":"Z"}
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--frames",type=int,default=30);p.add_argument("--sectors",type=int,default=16);p.add_argument("--substeps",type=int,default=3);p.add_argument("--modulus",type=float,default=4000);p.add_argument("--shrink",type=float,default=.75);p.add_argument("--dual-mount",action="store_true");p.add_argument("--tight-mount",action="store_true");p.add_argument("--settle",type=float,default=0.);p.add_argument("--cpu",action="store_true");p.add_argument("--import-existing",type=Path);p.add_argument("--import-job",type=Path);p.add_argument("--python",type=Path,default=os.environ.get("NEDO_D_CPU_PYTHON"));p.add_argument("--runtime",type=Path,default=os.environ.get("NEDO_D_CPU_CONFIG"));a=p.parse_args(sys.argv[sys.argv.index("--")+1:])
    sys.path.insert(0,str(ROOT));a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    rpt={"blender":bpy.app.version_string,"passed":False}
    try:
        s,body,band,cage,info=create(a);rpt.update(info)
        from blender_nedo.api import apply_bake_preset
        rpt["preset_receipt"]=apply_bake_preset("CLOSEUP_HIGH_PRECISION",context=bpy.context)
        assert rpt["preset_receipt"]["ok"],rpt["preset_receipt"]
        from blender_nedo.exporter import export_job_bundle
        from blender_nedo.api import run_preflight
        from blender_nedo.importer import import_job_result
        if a.import_existing:
            assert a.import_job is not None,"Reimport requires identical exported input job"
            out=a.import_existing.resolve()
            p=a.import_job.resolve()/"job.npz"
            identity=json.loads((out/"run_identity.json").read_text(encoding="utf8"))
            assert hashlib.sha256(p.read_bytes()).hexdigest()==identity["input_sha256"]
            from blender_nedo.exporter import bl_to_nedo
            with np.load(p,allow_pickle=False) as job:
                cfg=json.loads(bytes(job["config_json"]))
                assert cfg["num_frames"]==a.frames
                for o,key in ((body,"soft_0_target_frames"),(band,"cloth_0_frames"),(cage,"soft_0_cage_rest")):
                    source=bl_to_nedo(np.array([tuple(v.co) for v in o.data.vertices],dtype=np.float32))
                    expected=job[key][0] if key.endswith("frames") else job[key]
                    assert np.array_equal(source,expected),(key,np.max(abs(source-expected)))
                assert cfg["cloths"][0]["shrink_ratio"]==float(s.cloth_items[0].shrink_ratio)
            rpt["source_job_sha256"]=identity["input_sha256"]
            rpt["source_rest_exact"]=True
        else:
            rpt["preflight"]=run_preflight(deep=True,context=bpy.context)
            write(a.out/"preflight.json",rpt["preflight"])
            assert rpt["preflight"]["ok"],rpt["preflight"]["errors"]
            uid,inp=export_job_bundle(bpy.context,s,a.out/"sync")
            inp=Path(inp);rpt["job"]=str(inp);rpt["job_sha256"]=hashlib.sha256((inp/"job.npz").read_bytes()).hexdigest()
            with np.load(inp/"job.npz",allow_pickle=False) as pack: rpt["config"]=json.loads(bytes(pack["config_json"]))
            rpt["export_passed"]=True
            write(a.out/"stage.json",rpt)
            print("D_EXPORT",inp,flush=True)
            if not a.cpu: return
            out=a.out/"sync"/"outbox"/uid
            assert a.python is not None and a.runtime is not None
            cmd=[str(a.python),"-I","-S","-B",str(ROOT/"tests/milestone_d_cpu_probe.py"),"--job",str(inp),"--out",str(out),"--work",str(a.out),"--runtime",str(a.runtime)]
            with (a.out/"cpu.log").open("w",encoding="utf8") as log:
                res=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            rpt["cpu_exit"]=res.returncode;assert res.returncode==0
        rpt["imported"]=import_job_result(bpy.context,s,out)
        for obj,name in ((body,"soft_0_body.pc2"),(band,"cloth_0.pc2")):
            mod=next(m for m in obj.modifiers if m.type=="MESH_CACHE")
            cached=Path(bpy.path.abspath(mod.filepath)); raw=out/name
            assert mod.frame_start==1
            b=raw.read_bytes(); _,_,n,start,step,nf=struct.unpack("<12siiffi",b[:32])
            vals=np.frombuffer(b,dtype="<f4",offset=32).reshape(nf,n,3)
            assert len(vals)==a.frames and np.isfinite(vals).all()
            _,_,cn,cs,cp,cf=struct.unpack("<12siiffi",cached.read_bytes()[:32])
            imported=np.frombuffer(cached.read_bytes(),dtype="<f4",offset=32).reshape(cf,cn,3)
            assert np.array_equal(imported,vals)
            maxdiff=0.;bytes_match=True
            for f in range(1,a.frames+1):
                bpy.context.scene.frame_set(f); bpy.context.view_layer.update()
                e=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
                actual=np.array([tuple(v.co) for v in e.data.vertices],dtype="<f4")
                assert actual.shape==vals[f-1].shape
                maxdiff=max(maxdiff,float(np.max(abs(actual-vals[f-1]))));bytes_match=bytes_match and actual.tobytes()==vals[f-1].tobytes()
            rpt[name]={"sha256":hashlib.sha256(b).hexdigest(),"frames":nf,"vertices":n,"cache_evaluated":True,"copied_file_bytes_equal":cached.read_bytes()==raw.read_bytes(),"evaluated_bytes_equal":bytes_match,"max_eval_diff_m":maxdiff}
        rpt["passed"]=all(rpt[name]["evaluated_bytes_equal"] and rpt[name]["copied_file_bytes_equal"] for name in ("soft_0_body.pc2","cloth_0.pc2"))
        assert rpt["passed"],"PC2 import/evaluated byte mismatch"
    except BaseException:
        rpt["traceback"]=traceback.format_exc();raise
    finally: write(a.out/"evidence.json",rpt)
if __name__=="__main__":main()
