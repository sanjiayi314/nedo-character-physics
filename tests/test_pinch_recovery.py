"""Exact geometric local pinch and ledger regressions."""
from pathlib import Path
import numpy as np
import pytest
import torch
from types import SimpleNamespace
from nedo_hybrid.manifest import save_job_npz, write_manifest
from nedo_hybrid.pinch_recovery import PinchRecovery, PinchRecoveryError


def build_pinch_fixture(path, enabled, *, severe=False, global_pinch=False, depth=None):
    """Actual two closed colliders crossing a narrow slit around a free triangle.

    Frame 0 gives a 6 mm slit, frame 1 closes symmetrically to an impossible
    -0.2 mm slit, then opens. Remote ordinary fabric provides a nonlocal control.
    No mocked collider or policy entrypoint in native/CPU tests consuming this.
    """
    from test_staged_pin_release import _closed_box
    path=Path(path)
    path.mkdir(parents=True, exist_ok=True)
    points=[]
    hi=float(depth) if depth is not None else .0001 if not severe else .001
    for width in (-.003,hi,-.003):
        a,f=_closed_box((-.03,-.04,-.04),(width,.04,.04))
        b,g=_closed_box((-width,-.04,-.04),(.03,.04,.04))
        points.append(np.concatenate((a,b)))
    body=np.asarray(points,dtype=np.float32)
    body_faces=np.concatenate((f,g+8))
    local=np.asarray([[0,-.006,-.006],[0,.006,-.006],[0,0,.006]],dtype=np.float32)
    # 9x9 remote grid (84 total vertices, local fraction <5%).
    gy,gz=np.meshgrid(np.linspace(-.06,.06,9),np.linspace(.12,.24,9),indexing="ij")
    if global_pinch:
        gy,gz=np.meshgrid(np.linspace(.012,.03,9),np.linspace(-.025,.025,9),indexing="ij")
    remote=np.stack((np.zeros_like(gy),gy,gz),axis=-1).reshape(-1,3).astype(np.float32)
    verts=np.concatenate((local,remote))
    faces=[[0,1,2]]
    for i in range(8):
        for j in range(8):
            a=3+i*9+j
            faces.extend([[a,a+9,a+10],[a,a+10,a+1]])
    faces=np.asarray(faces,np.int32)
    pins=np.zeros(len(verts),dtype=bool)
    pins[-1]=not global_pinch
    cfg={"schema_version":1,"job_id":path.name,"fps":30.0,
         "frame_start":10,"frame_end":12,"num_frames":3,
         "solver":{"substeps":1,"pre_roll_seconds":0.0,"iterations":30,
                   "normalization_mode":"per_cage","gravity":0.0,
                   "global_friction":0.6,"global_poisson":0.42,
                   "body_contact_radius":0.002,"cloth_contact_radius":0.0015,
                   "soft_pinch_recovery":bool(enabled)},
         "body":{"object_name":"PinchBody","source_body_name":"PinchBody"},
         "cloths":[{"index":0,"name":"PinchCloth","output_pc2":"cloth_0.pc2",
                    "density":.16,"stretch_scale":.9,"bending_ke":1.e-4,
                    "num_vertices":len(verts),"num_faces":len(faces)}],"softs":[]}
    if enabled is None:
        del cfg["solver"]["soft_pinch_recovery"]
    arrays={"body_frames":body,"body_faces":body_faces,"cloth_0_rest":verts,
            "cloth_0_frames":np.repeat(verts[None],3,axis=0),"cloth_0_faces":faces,
            "cloth_0_pin_mask":pins,"cloth_0_inv_world":np.repeat(np.eye(4,dtype=np.float32)[None],3,axis=0)}
    save_job_npz(path/"job.npz",arrays,cfg)
    write_manifest(path,["job.npz"],job_id=path.name,version=1)
    (path/"ready.flag").write_text(path.name+"\n",encoding="utf-8")
    return path


def _witness(n=84, n_hit=3, depth=.0001):
    from dataclasses import dataclass
    @dataclass(frozen=True)
    class Planes:
        collision_points: torch.Tensor
        collision_normals: torch.Tensor
        collision_displacement: torch.Tensor
    points=torch.zeros((n,2,3))
    points[:,0,0]=-1.; points[:,1,0]=1.
    points[:n_hit,0,0]=depth; points[:n_hit,1,0]=-depth
    normals=torch.zeros_like(points)
    normals[:,0,0]=1.; normals[:,1,0]=-1.
    move=torch.zeros_like(points); move[:n_hit,0,0]=.003;move[:n_hit,1,0]=-.003
    body=Planes(points,normals,move)
    model=SimpleNamespace(config=SimpleNamespace(body_contact_radius=.002),pinned=torch.zeros(n,dtype=torch.bool))
    solver=SimpleNamespace(model=model,domain_info=SimpleNamespace(num_cloth_verts=n))
    return solver,torch.zeros((n,3)),body


def test_pinched_targets_only_change_two_certified_planes_and_free_vertices():
    solver,x,body=_witness()
    p=PinchRecovery(True,-4,20);p.set_step(3,1)
    inertial=x.clone(); target=x.clone()
    relaxed=p.begin(solver,x,None,body,inertial,target)
    assert torch.equal(relaxed.collision_points[3:],body.collision_points[3:])
    assert torch.equal(relaxed.collision_normals,body.collision_normals)
    assert not torch.equal(relaxed.collision_points[:3],body.collision_points[:3])
    assert torch.equal(inertial[3:],x[3:]) and torch.equal(target[3:],x[3:])
    assert p.receipt()["frames"]==[]  # No acceptance inferred from predictor.


@pytest.mark.parametrize("enabled,n_hit,depth,match",[
    (False,3,.0001,"strict mode"),(True,5,.0001,"too many"),
    (True,3,.001,"too deeply"),(True,3,.01,"too deeply")])
def test_pinch_fails_closed(enabled,n_hit,depth,match):
    solver,x,body=_witness(n_hit=n_hit,depth=depth)
    p=PinchRecovery(enabled,0,20);p.set_step(0,1)
    with pytest.raises(PinchRecoveryError,match=match):
        p.begin(solver,x,None,body,x.clone(),x.clone())


def test_nan_predictor_is_never_recovered():
    solver,x,body=_witness()
    p=PinchRecovery(True,0,20)
    x[0,0]=float("nan")
    with pytest.raises(PinchRecoveryError,match="nonfinite"):
        p.begin(solver,x,None,body,x.clone(),x.clone())
    assert p.receipt()["global_fuse"] is True

def test_cpu_component_prefilter_exact_ids_across_motion_and_batch_paths(monkeypatch):
    from test_cpu_reference import _model
    import nedo_hybrid.cpu_reference as cref
    from nedo_hybrid.hybrid_solver import default_hybrid_solver_config
    model=_model(cages=2)
    detector=cref.CpuDetector(model,default_hybrid_solver_config(cuda_graph=False))
    # Verify component labels may reject now, but a moving cage becomes a
    # candidate at the next catalogue reference; no permanent island excludes.
    xa=model.rest.clone()
    xb=xa.clone()
    xb[-4:,0]-=.2
    for limit in (524288,1):  # regular batches and oversized interval slicing
        monkeypatch.setattr(cref,"_PAIR_BATCH_CAP",limit)
        detector.component_labels=None
        raw=[detector.detect(x,.02) for x in (xa,xb)]
        detector.enable_component_filter()
        new=[detector.detect(x,.02) for x in (xa,xb)]
        for a,b in zip(raw,new):
            for aa,bb in zip(a.__dict__.values(),b.__dict__.values()):
                assert torch.equal(aa,bb)
        assert len(new[1].vertex_ids)>len(new[0].vertex_ids)


def test_per_step_global_fuse_without_active_pinch():
    from types import SimpleNamespace
    x=torch.zeros((84,3))
    solver=SimpleNamespace(model=SimpleNamespace(edge_ratios=lambda pos:torch.ones(1),tets=None))
    p=PinchRecovery(True,1,20)
    p.begin(solver,x,None,None,x.clone(),x.clone())
    bad=x+.1
    with pytest.raises(PinchRecoveryError,match="global accepted displacement"):
        p.finish(solver,bad,bad-x,None)
    assert p.receipt()["global_fuse"] is True


def test_receipt_failure_retains_previous_entries():
    p=PinchRecovery(True,1,20)
    p.entries.append({"frame":2,"substep":1,"reduced_pair_count":2,
                "max_residual_penetration_mm":.12,"max_affected_residual_penetration_mm":.12,"max_other_cloth_residual_penetration_mm":0.0,"max_step_displacement_mm":.03})
    with pytest.raises(PinchRecoveryError) as error:
        p.reject("global deformation")
    assert error.value.pinch_recovery_receipt["frames"]==[2]
    assert error.value.pinch_recovery_receipt["global_fuse"] is True

def test_late_physical_fault_keeps_original_exception_and_previous_ledger():
    from types import SimpleNamespace
    p=PinchRecovery(True,1,20)
    p.entries.append({"frame":2,"substep":1,"reduced_pair_count":2,
                "max_residual_penetration_mm":.12,"max_affected_residual_penetration_mm":.12,"max_other_cloth_residual_penetration_mm":0.0,"max_step_displacement_mm":.03})
    bad=FloatingPointError("Invalid resident DAT fraction/candidate")
    p.note_failure(bad,SimpleNamespace(positions=torch.zeros((2,3))),None)
    assert str(bad)=="Invalid resident DAT fraction/candidate"
    assert bad.pinch_recovery_receipt["frames"]==[2]
    assert bad.pinch_recovery_receipt["global_fuse"] is True
    bug=TypeError("bad call")
    p.note_failure(bug,None,None)
    assert not hasattr(bug,"pinch_recovery_receipt")
