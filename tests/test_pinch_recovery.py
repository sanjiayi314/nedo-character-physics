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


def _make_tet_solver(n_cloth=6, n_tet_verts=4, *, body_query=None, edge_ratio_val=1.0,
                     invert_tet=False):
    """Build a minimal hybrid cloth+tet solver stub for PinchRecovery unit tests."""
    from dataclasses import dataclass
    @dataclass(frozen=True)
    class Planes:
        collision_points: torch.Tensor
        collision_normals: torch.Tensor
        collision_displacement: torch.Tensor

    n_total = n_cloth + n_tet_verts
    cloth_pos = torch.zeros((n_cloth, 3), dtype=torch.float32)
    cloth_pos[:, 1] = torch.linspace(-0.05, 0.05, n_cloth)
    cloth_pos[:, 2] = 0.2
    tet_pos = torch.tensor([
        [0.0, 0.0, 0.5],
        [0.1, 0.0, 0.5],
        [0.0, 0.1, 0.5],
        [0.0, 0.0, 0.6],
    ], dtype=torch.float32)
    if n_tet_verts > 4:
        extra = torch.zeros((n_tet_verts - 4, 3), dtype=torch.float32)
        tet_pos = torch.cat((tet_pos, extra), dim=0)
    x = torch.cat((cloth_pos, tet_pos), dim=0)
    tets = torch.tensor([[n_cloth, n_cloth + 1, n_cloth + 2, n_cloth + 3]], dtype=torch.long)
    tet_vol = torch.tensor([1.0 / 6000.0], dtype=torch.float32)
    faces = torch.tensor([[0, 1, 2]], dtype=torch.long)
    model = SimpleNamespace(
        config=SimpleNamespace(body_contact_radius=0.002),
        pinned=torch.zeros(n_total, dtype=torch.bool),
        edge_ratios=lambda pos: torch.full((4,), float(edge_ratio_val), dtype=torch.float32),
        tets=tets,
        tet_volume=tet_vol,
        faces=faces,
    )
    solver = SimpleNamespace(
        model=model,
        domain_info=SimpleNamespace(num_cloth_verts=n_cloth, num_cloth_faces=1),
        body_query=body_query,
    )
    candidate = x.clone()
    if invert_tet:
        # Swap two vertices of the tetrahedron to invert its signed volume
        candidate[n_cloth + 1], candidate[n_cloth + 2] = (
            candidate[n_cloth + 2].clone(),
            candidate[n_cloth + 1].clone(),
        )
    return solver, x, candidate, Planes


def test_non_pinch_finish_skips_body_requery_and_keeps_global_fuses():
    query_calls = []

    class _SpyBodyQuery:
        def query(self, *args, **kwargs):
            query_calls.append(args)
            raise AssertionError("body_query.query must not be called on non-pinch substeps")

    solver, x, candidate, _ = _make_tet_solver(body_query=_SpyBodyQuery())
    p = PinchRecovery(True, 1, 20)
    p.set_step(0, 1)
    p.begin(solver, x, None, None, x.clone(), x.clone())
    assert p.context is None

    vel = torch.full_like(x, 0.01)
    out = p.finish(solver, candidate, vel, SimpleNamespace(body_next=None, body_current=None))
    assert torch.equal(out, vel)
    assert query_calls == []
    assert p.receipt()["global_fuse"] is False

    # MAX_GLOBAL_STEP fuse still fires without active pinch
    bad_step = x + 0.05
    with pytest.raises(PinchRecoveryError, match="global accepted displacement"):
        p.finish(solver, bad_step, vel, SimpleNamespace(body_next=None, body_current=None))
    assert p.receipt()["global_fuse"] is True
    assert query_calls == []

    # edge_ratios fuse still fires without active pinch
    solver_bad_edge, x2, cand2, _ = _make_tet_solver(body_query=_SpyBodyQuery(), edge_ratio_val=4.0)
    p2 = PinchRecovery(True, 1, 20)
    p2.set_step(0, 1)
    p2.begin(solver_bad_edge, x2, None, None, x2.clone(), x2.clone())
    with pytest.raises(PinchRecoveryError, match="global edge deformation"):
        p2.finish(solver_bad_edge, cand2, vel, SimpleNamespace(body_next=None, body_current=None))
    assert p2.receipt()["global_fuse"] is True
    assert query_calls == []


def test_tet_inversion_check_deduplication_and_tets_checked_flag(monkeypatch):
    det_calls = []
    real_det = torch.linalg.det

    def _counting_det(t):
        det_calls.append(tuple(t.shape))
        return real_det(t)

    monkeypatch.setattr(torch.linalg, "det", _counting_det)

    # 1. Non-recovery branch: tets_checked=True skips det
    solver, x, candidate, _ = _make_tet_solver()
    p = PinchRecovery(True, 1, 20)
    p.set_step(0, 1)
    p.begin(solver, x, None, None, x.clone(), x.clone())
    vel = torch.zeros_like(x)
    p.finish(solver, candidate, vel, None, tets_checked=True)
    assert len(det_calls) == 0

    # 2. Non-recovery branch: tets_checked=False runs det once and catches inverted tet
    p.finish(solver, candidate, vel, None, tets_checked=False)
    assert len(det_calls) == 1

    det_calls.clear()
    _, x_inv, cand_inv, _ = _make_tet_solver(invert_tet=True)
    # Keep displacement within MAX_GLOBAL_STEP by starting close to cand_inv except inverted
    solver_inv, _, _, _ = _make_tet_solver()
    p_inv = PinchRecovery(True, 1, 20)
    p_inv.set_step(0, 1)
    p_inv.begin(solver_inv, cand_inv, None, None, cand_inv.clone(), cand_inv.clone())
    with pytest.raises(PinchRecoveryError, match="tetrahedron inverted"):
        p_inv.finish(solver_inv, cand_inv, vel, None, tets_checked=False)
    assert len(det_calls) == 1
    assert p_inv.receipt()["global_fuse"] is True


def test_active_pinch_recovery_retains_requery_damping_ledger_and_single_tet_check(monkeypatch):
    det_calls = []
    real_det = torch.linalg.det

    def _counting_det(t):
        det_calls.append(tuple(t.shape))
        return real_det(t)

    monkeypatch.setattr(torch.linalg, "det", _counting_det)

    # Build a hybrid cloth (84 verts) + soft tet (4 verts) witness with 2 pinched cloth verts
    n_cloth = 84
    n_tet = 4
    n_total = n_cloth + n_tet
    n_hit = 2
    depth = 0.0001

    solver, x, _, Planes = _make_tet_solver(n_cloth=n_cloth, n_tet_verts=n_tet)
    # Put cloth vertices on x=0 plane, well separated from body triangles
    x[:n_cloth, 0] = 0.0
    x[:n_cloth, 1] = torch.linspace(-0.05, 0.05, n_cloth)
    x[:n_cloth, 2] = torch.linspace(0.0, 0.1, n_cloth)
    solver.model.faces = torch.tensor([[0, 1, 2]], dtype=torch.long)

    points = torch.zeros((n_total, 2, 3), dtype=torch.float32)
    points[:, 0, 0] = -1.0
    points[:, 1, 0] = 1.0
    points[:n_hit, 0, 0] = depth
    points[:n_hit, 1, 0] = -depth
    normals = torch.zeros_like(points)
    normals[:, 0, 0] = 1.0
    normals[:, 1, 0] = -1.0
    move = torch.zeros_like(points)
    move[:n_hit, 0, 0] = 0.003
    move[:n_hit, 1, 0] = -0.003
    body = Planes(points, normals, move)

    requery_shapes = []

    class _MockBodyQuery:
        faces = torch.tensor([[0, 1, 2]], dtype=torch.long)

        def query(self, pos, body_next, body_current):
            requery_shapes.append(tuple(pos.shape))
            # Return safe residual penetration (0.00005 < MAX_RESIDUAL=0.00025)
            post_pts = points.clone()
            post_pts[:n_hit, 0, 0] = 0.00005
            post_pts[:n_hit, 1, 0] = -0.00005
            return Planes(post_pts, normals.clone(), torch.zeros_like(move))

    solver.body_query = _MockBodyQuery()
    # Remote non-intersecting body mesh triangle
    control = SimpleNamespace(
        body_next=torch.tensor([[10.0, 0.0, 0.0], [10.0, 1.0, 0.0], [10.0, 0.0, 1.0]], dtype=torch.float32),
        body_current=torch.tensor([[10.0, 0.0, 0.0], [10.0, 1.0, 0.0], [10.0, 0.0, 1.0]], dtype=torch.float32),
        pin_targets=torch.zeros((0, 3), dtype=torch.float32),
    )

    p = PinchRecovery(True, 10, 20, frame_substeps=5)
    p.set_step(2, 1)
    p.begin(solver, x, control, body, x.clone(), x.clone())
    assert p.context is not None

    vel = torch.ones_like(x) * 0.2
    out_vel = p.finish(solver, x.clone(), vel, control, tets_checked=False)

    # Independent body requery happened on full candidate
    assert requery_shapes == [(n_total, 3)]
    # Only ONE float64 tet det call across both global and recovery checks
    assert len(det_calls) == 1
    # Velocity damped by 0.5 on affected vertices only
    assert torch.allclose(out_vel[:n_hit], vel[:n_hit] * 0.5)
    assert torch.allclose(out_vel[n_hit:], vel[n_hit:])
    # Receipt ledger recorded properly
    rec = p.receipt()
    assert rec["frames"] == [12]
    assert rec["global_fuse"] is False
    assert len(rec["entries"]) == 1
    assert rec["entries"][0]["frame"] == 12
    assert rec["entries"][0]["substep"] == 1
    assert rec["entries"][0]["reduced_pair_count"] == n_hit * 2
    assert rec["max_residual_penetration_mm"] == pytest.approx(0.05, abs=1e-4)

    # Re-run with tets_checked=True: zero det calls, same recovery behavior
    det_calls.clear()
    requery_shapes.clear()
    p.set_step(2, 2)
    p.begin(solver, x, control, body, x.clone(), x.clone())
    out_vel2 = p.finish(solver, x.clone(), vel, control, tets_checked=True)
    assert requery_shapes == [(n_total, 3)]
    assert len(det_calls) == 0
    assert torch.allclose(out_vel2[:n_hit], vel[:n_hit] * 0.5)
    assert len(p.receipt()["entries"]) == 2


def test_audit_cloth_penetration_queries_only_cloth_slice_and_handles_empty_edges():
    queried_shapes = []

    class _SliceSpyBodyQuery:
        def __init__(self, depth=0.0, nonfinite=False, empty_planes=False):
            self.depth = depth
            self.nonfinite = nonfinite
            self.empty_planes = empty_planes

        def query(self, pos, body_next, body_current):
            queried_shapes.append(tuple(pos.shape))
            m = 0 if self.empty_planes else 1
            pts = pos[:, None, :].expand(-1, m, -1).clone()
            nrm = torch.zeros_like(pts)
            if m:
                nrm[:, :, 0] = 1.0
                pts[:, :, 0] = pos[:, 0:1] + self.depth
                if self.nonfinite:
                    pts[0, 0, 0] = float("nan")
            return SimpleNamespace(collision_points=pts, collision_normals=nrm)

    n_cloth = 5
    n_tet = 4
    solver, x, candidate, _ = _make_tet_solver(
        n_cloth=n_cloth, n_tet_verts=n_tet, body_query=_SliceSpyBodyQuery(depth=0.0001)
    )
    ctrl = SimpleNamespace(body_next=None, body_current=None)
    p = PinchRecovery(True, 1, 20)

    pen = p.audit_cloth_penetration(solver, candidate, ctrl)
    assert queried_shapes == [(n_cloth, 3)]
    assert pen == pytest.approx(0.0001, abs=1e-6)

    # Excessive cloth penetration triggers reject
    solver.body_query = _SliceSpyBodyQuery(depth=0.001)
    with pytest.raises(PinchRecoveryError, match="excessive cloth residual penetration"):
        p.audit_cloth_penetration(solver, candidate, ctrl)
    assert p.receipt()["global_fuse"] is True

    # Nonfinite query output triggers reject
    p2 = PinchRecovery(True, 1, 20)
    solver.body_query = _SliceSpyBodyQuery(depth=0.0, nonfinite=True)
    with pytest.raises(PinchRecoveryError, match="excessive cloth residual penetration"):
        p2.audit_cloth_penetration(solver, candidate, ctrl)

    # Empty collision planes tensor does not raise reduction error
    p3 = PinchRecovery(True, 1, 20)
    solver.body_query = _SliceSpyBodyQuery(empty_planes=True)
    assert p3.audit_cloth_penetration(solver, candidate, ctrl) == 0.0

    # nc == 0 and body_query is None safely no-op without calling query
    queried_shapes.clear()
    solver_no_cloth = SimpleNamespace(
        domain_info=SimpleNamespace(num_cloth_verts=0),
        body_query=_SliceSpyBodyQuery(depth=1.0),
    )
    assert p3.audit_cloth_penetration(solver_no_cloth, candidate, ctrl) == 0.0
    assert queried_shapes == []

    solver_no_query = SimpleNamespace(
        domain_info=SimpleNamespace(num_cloth_verts=n_cloth),
        body_query=None,
    )
    assert p3.audit_cloth_penetration(solver_no_query, candidate, ctrl) == 0.0


def test_cpu_reference_step_passes_tets_checked_and_preserves_failure_receipt():
    from nedo_hybrid.cpu_reference import CpuReferenceSolver

    # Verify step_many attaches pinch_recovery_receipt on FloatingPointError from tet inversion
    p = PinchRecovery(True, 1, 20)
    p.entries.append({
        "frame": 1, "substep": 1, "reduced_pair_count": 2,
        "max_residual_penetration_mm": 0.1,
        "max_affected_residual_penetration_mm": 0.1,
        "max_other_cloth_residual_penetration_mm": 0.0,
        "max_step_displacement_mm": 0.02,
    })

    def _failing_step(self, state, ctrl, *, compute_energy=False):
        raise FloatingPointError("CPU tetrahedron inverted or degenerate")

    fake_solver = SimpleNamespace(_pinch_policy=p)
    fake_solver.step = _failing_step.__get__(fake_solver, SimpleNamespace)
    fake_state = SimpleNamespace(positions=torch.zeros((4, 3)))
    fake_ctrl = SimpleNamespace()

    with pytest.raises(FloatingPointError, match="CPU tetrahedron inverted") as exc_info:
        CpuReferenceSolver.step_many(fake_solver, fake_state, [fake_ctrl])
    assert exc_info.value.pinch_recovery_receipt["global_fuse"] is True
    assert exc_info.value.pinch_recovery_receipt["frames"] == [1]

    # Verify CpuReferenceSolver.step passes tets_checked=True in source call
    import inspect
    src = inspect.getsource(CpuReferenceSolver.step)
    assert "pinch.finish(self, candidate, velocity, control, tets_checked=True)" in src

