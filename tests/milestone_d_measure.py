"""Read the same signed Blender job and captured accepted state, not a synthesized trajectory."""
import argparse,json,runpy,sys,hashlib,struct
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def exact_cohorts(rest,surf,pin,select):
    ret=select(rest_positions_m=rest,surface_indices=surf,pin_indices=pin,
        axis_origin_m=np.array([0.,.6,0.]),axis_direction=np.array([0.,1.,0.]),band_center_m=0.,band_width_m=.018,shoulder_width_m=.023)
    free=np.setdiff1d(surf,pin);z=rest[free,1]-.6
    for key,lo,hi in (("lower_shoulder_indices",-.032,-.012),("upper_shoulder_indices",.012,.032)):
        ret[key]=free[(z>=lo)&(z<=hi)]; assert len(ret[key])>0
    return ret

def main():
    p=argparse.ArgumentParser()
    for k in ("job","out","report","runtime"): p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    host=runpy.run_path(str(ROOT/"worker/opencl_runner.py"))
    runtime_cfg=host["config"](str(a.runtime))
    host["host"](runtime_cfg,a.report.parent/"metrics_warp_cache")
    sys.path.insert(0,str(ROOT))
    global np
    import numpy as np
    from nedo_hybrid import runner,baseline
    from nedo_hybrid.manifest import load_job_npz,sha256_file
    from nedo_hybrid.tet_builder import evaluate_attachment_targets
    from nedo_hybrid.closeup_metrics import select_material_cohorts,evaluate_closeup_metrics
    job=a.job/"job.npz"
    cfg,arrays=load_job_npz(job)
    ident=json.loads((a.out/"run_identity.json").read_text(encoding="utf8"))
    assert ident["input_sha256"]==sha256_file(job)
    cloth,soft,nc,nt=runner._prepare_job_meshes(cfg,arrays,a.out,None)
    digest=baseline.geometry_digest(cloth,soft)
    assert digest==ident["mesh_sha256"],(digest,ident)
    assert len(cloth)==len(soft)==1
    tr=soft[0].tet_result
    paths=sorted((a.out/"frame_states").glob("f*.npz"))
    assert len(paths)==cfg["num_frames"]
    allx=[]
    for i,path in enumerate(paths,1):
        with np.load(path,allow_pickle=False) as x:
            assert x["frame"]==i
            perm=x["perm"]; assert np.array_equal(np.sort(perm),np.arange(nc+nt))
            allx.append(x["positions"][np.argsort(perm)].copy())
    allx=np.stack(allx)
    pin=np.flatnonzero(tr.pin_mask)
    pin_targets=np.stack([evaluate_attachment_targets(b,tr.attachment_body_ids,tr.attachment_barycentric,tr.attachment_offsets) for b in arrays["body_frames"]])
    cohorts=exact_cohorts(tr.vertices,np.unique(tr.boundary_faces),pin,select_material_cohorts)
    c=cfg["cloths"][0];hold=np.arange(c["shrink_end_frame"],c["seam_open_frame"]);release=np.arange(c["seam_open_frame"],cfg["num_frames"])
    data=evaluate_closeup_metrics(rest_positions_m=tr.vertices,positions_m=allx[:,nc:],tet_indices=tr.tets,pin_indices=pin,
         pin_targets_m=pin_targets,load_frame_indices=hold,release_frame_indices=release,
         cloth_positions_m=allx[:,:nc],cloth_triangles=cloth[0].sanitize.faces,
         sample_source=ident["mode"]+" accepted frame states",include_volume_audit=True,**cohorts)
    meta={"job_sha256":ident["input_sha256"],"mesh_sha256":digest,"quality":tr.quality_stats,
       "frames":cfg["num_frames"],"cloth_vertices":nc,"tet_vertices":nt,"tet_count":len(tr.tets),
       "cohort_ids":{k:v.tolist() for k,v in cohorts.items() if k.endswith("indices")},"pin_indices":pin.tolist(),
       "hold_zero_based":hold.tolist(),"release_zero_based":release.tolist(),"cohort_windows_m":{"band":[-.009,.009],"lower":[-.032,-.012],"upper":[.012,.032]}}
    data["provenance"]=meta
    # Separately verify the visible source skin radial response from actual PC2, not a cage-only claim.
    from nedo_hybrid.pc2 import read_pc2
    header,skin=read_pc2(a.out/"soft_0_body.pc2")
    nf,nv,_=skin.shape
    assert nf==cfg["num_frames"] and nv==cfg["softs"][0]["num_target_vertices"]
    assert np.array_equal(arrays["soft_0_target_inv_world"],np.broadcast_to(np.eye(4,dtype=np.float32),(nf,4,4)))
    cloth_header,cloth_cache=read_pc2(a.out/"cloth_0.pc2")
    assert cloth_cache.shape==(nf,cfg["cloths"][0]["num_vertices"],3)
    assert np.array_equal(arrays["cloth_0_inv_world"],np.broadcast_to(np.eye(4,dtype=np.float32),(nf,4,4)))
    skinrest=arrays["soft_0_target_frames"][0]
    from nedo_hybrid.coords import bl_to_nedo
    skin_nedo=bl_to_nedo(skin)
    surf=np.flatnonzero(arrays["soft_0_target_weights"]>0)
    sc=exact_cohorts(skinrest,surf,np.empty(0,dtype=np.int64),select_material_cohorts)
    radial=sc["radial_unit_vectors"]; disp=np.einsum("fij,ij->fi",skin_nedo-skinrest,radial)*1000.
    vrows=[{"frame":int(i),"indent_mm":float(-np.median(disp[i,sc["band_indices"]])),"lower_bulge_mm":float(np.median(disp[i,sc["lower_shoulder_indices"]])),"upper_bulge_mm":float(np.median(disp[i,sc["upper_shoulder_indices"]]))} for i in range(nf)]
    data["visible_skin"]={"hold": [vrows[i] for i in hold],"release":[vrows[i] for i in release]}
    a.report.write_text(json.dumps(data,indent=2,default=lambda x:x.item() if hasattr(x,"item") else str(x)),encoding="utf8")
    print({k:data.get(k) for k in ("peak_indent_mm","upper_bulge_mm","lower_bulge_mm","rebound_mm","cloth_tet_intersections","inverted_tets","max_pin_drift_mm")},flush=True)
if __name__=="__main__":main()
