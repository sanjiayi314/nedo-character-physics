"""Exact static provenance, bounded storage and dynamic contact retirement."""
from dataclasses import dataclass
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nedo_hybrid import initial_overlap as io
from nedo_hybrid.manifest import load_job_npz, save_job_npz, write_manifest

spec = spec_from_file_location("_a4deep",Path(__file__).resolve().parents[1]/"blender_nedo"/"deep_preflight.py")
dp=module_from_spec(spec)
spec.loader.exec_module(dp)


def fixture(coplanar=False):
    if coplanar:
        v = np.array([[0,0,0],[2,0,0],[0,2,0],[.25,.25,0],[1,.25,0],[.25,1,0]],np.float32)
    else:
        v = np.array([[0,0,0],[2,0,0],[0,2,0],[.5,.5,-.125],[.5,.5,.5],[.5,1,.5]],np.float32)
    f=np.arange(6,dtype=np.int32).reshape(2,3)
    return v,f


def bundle():
    v,f=fixture()
    arr={"cloth_7_rest":v,"cloth_7_frames":v[None],"cloth_7_faces":f}
    cfg={"cloths":[{"index":7}]}
    dp.write_initial_overlap_receipt(arr,cfg)
    return cfg,arr


def test_bounded_receipt_roundtrip_preserves_owner_and_feature_witness(tmp_path):
    cfg,arr=bundle()
    assert io.rows(cfg,arr)==((7,0,1),)
    save_job_npz(tmp_path/"job.npz",arr,cfg)
    cfg2,arr2=load_job_npz(tmp_path/"job.npz")
    assert io.rows(cfg2,arr2)==((7,0,1),)
    rep=dp.audit_exported_job_bundle(tmp_path)
    assert rep["passed"],rep
    info=rep["metrics"]["rest_intersections"]["initial_overlap_info"]
    assert info["count"]==1 and info["severity"]=="INFO"
    assert info["primitive_witnesses"][0]["vertices"]==[[0,1,2],[3,4,5]]
    assert info["primitive_witnesses"][0]["edges"][1]==[[3,4],[3,5],[4,5]]


def test_generated_receipt_cannot_excuse_changed_f0_or_cross_garment():
    cfg,arr=bundle()
    arr["cloth_7_frames"]=arr["cloth_7_frames"].copy()
    arr["cloth_7_frames"][0,3:,2]+=2
    with pytest.raises(ValueError,match="rest/F0"):
        dp.write_initial_overlap_receipt(arr,cfg)
    v,f=fixture()
    rep=dp.audit_rest_intersections([v[:3],v[3:]],[f[:1],f[:1]],
                                    ignored_self_pairs=[(0,0,1)])
    assert not rep["ok"] and rep["inter_cloth"]==1 and rep["cloth_cloth"]==1


@pytest.mark.parametrize("table",[
    np.array([[7,1,0]],np.int32), np.array([[8,0,1]],np.int32),
    np.array([[7,0,2]],np.int32), np.array([[7,0,1]]*2,np.int32),
    np.array([[7,0,1]],np.float32), np.array([[7,0,1]]*257,np.int32),
])
def test_invalid_table_rejected(table):
    cfg,arr=bundle();arr[io.KEY]=table;cfg["initial_overlap_count"]=len(table)
    with pytest.raises(ValueError):
        io.rows(cfg,arr)


def test_reject_table_disabled_or_before_large_member_allocation(tmp_path):
    cfg,arr=bundle()
    cfg["initial_overlap_exemption"]=False
    with pytest.raises(ValueError):
        io.rows(cfg,arr)
    arr[io.KEY]=np.zeros((20000,3),np.int32)
    save_job_npz(tmp_path/"job.npz",arr,cfg)
    with pytest.raises(ValueError,match="size exceeds"):
        load_job_npz(tmp_path/"job.npz")


def test_dense_authored_garbage_rejected_without_truncating_to_pass():
    v,f=fixture(True)
    # Geometrically overlapping unconnected copies -> >256 nonadjacent contacts.
    vert=np.tile(v[:3],(25,1))
    tri=np.arange(len(vert),dtype=np.int32).reshape(-1,3)
    with pytest.raises(ValueError,match="limit"):
        dp.write_initial_overlap_receipt({"cloth_0_faces":tri,"cloth_0_frames":vert[None],"cloth_0_rest":vert},
                                         {"cloths":[{}]})


@pytest.mark.parametrize("modes",["mock","opencl","opencl_preroll"])
def test_public_worker_rejects_uncertified_backends(tmp_path,modes):
    pytest.importorskip("torch")
    from nedo_hybrid.runner import run_job_dir
    cfg,arr=bundle()
    if modes=="opencl_preroll":
        cfg.pop("initial_overlap_exemption"); cfg.pop("initial_overlap_count")
        arr.pop(io.KEY);cfg["preroll_frames"]=3
    job=tmp_path/"case";job.mkdir()
    save_job_npz(job/"job.npz",arr,cfg);write_manifest(job,["job.npz"],job.name)
    opts={"mock_solve":True} if modes=="mock" else dict(experimental_cpu_checkout=tmp_path,
                                                        resident_backend=object(),execution_receipt=lambda:{})
    with pytest.raises(ValueError,match="OpenCL"):
        run_job_dir(job,tmp_path/"out",**opts)
    assert not (tmp_path/"out"/"done.flag").exists()


def dat_fixture(coplanar):
    torch=pytest.importorskip("torch")
    from nedo_hybrid.cpu_reference import CpuPairs
    v,f=fixture(coplanar)
    # Vertex 3 also belongs to a third (healthy) face, so its contact
    # with face 0 MUST NEVER be removed, even on a static proposal.
    v=np.vstack([v,[[.5,.25,1.0],[.5,.8,1.0]]])
    f=np.vstack([f,[[3,6,7]]])
    model=SimpleNamespace(faces=torch.tensor(f),edges=torch.tensor(np.unique(
        np.sort(f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)))
    coords=torch.tensor(v,dtype=torch.float64)
    class PassThrough:
        def project(self, snapshot, proposed, current, **kwargs):
            self.seen=snapshot.contacts
            return SimpleNamespace(positions=proposed)
    @dataclass
    class Snapshot:
        reference:object
        contacts:object
    base=PassThrough()
    idx=torch.tensor([3,4,5,7])
    z=torch.empty(0,dtype=torch.int32)
    snap=Snapshot(coords,CpuPairs(idx,torch.zeros_like(idx),z,z))
    return io.OverlapDAT(base,model,f[:2][None],coords),base,snap,coords


def test_static_primitive_ownership_zero_false_skips():
    guard,original,snap,x=dat_fixture(True)
    guard.project(snap,x,x)
    assert original.seen.vertex_ids.tolist()==[3,7]
    assert snap.contacts.vertex_ids.tolist()==[3,4,5,7] # snapshot never mutated
    bad=x.clone();bad[4,0]+=.125
    with pytest.raises(ValueError,match="non-worsening"):
        guard.project(snap,bad,x)
    assert original.seen.vertex_ids.tolist()==[3,4,5,7]


def test_proper_transverse_unwind_then_permanent_retirement_and_swept_reentry():
    guard,base,snap,x=dat_fixture(False)
    deeper=x.clone();deeper[3:6,2]-=.03125
    with pytest.raises(ValueError,match="non-worsening"):
        guard.project(snap,deeper,x)
    partial=x.clone();partial[3:6,2]+=.0625
    assert io._translation_exit(x.numpy()[:6].reshape(2,3,3),partial.numpy()[:6].reshape(2,3,3))==(True,False)
    guard.project(snap,partial,x)
    assert guard.active.tolist()==[True]
    separated=partial.clone();separated[3:6,2]+=.25
    guard.project(snap,separated,partial)
    assert guard.active.tolist()==[False]
    beyond=separated.clone();beyond[3:6,2]-=2
    with pytest.raises(ValueError,match="retired"):
        guard.project(snap,beyond,separated) # crosses despite both endpoints being disjoint


def test_float32_common_rotation_sweep_is_anchored_and_preserves_orientation():
    # Irregular, proper transverse pair (no four ambiguous coplanar points).
    rest=np.array([[.049,1.211,-.139],[.055,1.225,-.139],[.064,1.211,-.139],
                   [.052,1.216,-.136],[.060,1.218,-.143],[.054,1.222,-.143]],np.float32).astype(float).reshape(2,3,3)
    def pose(deg):
        t=np.radians(deg)
        rot=np.array([[1,0,0],[0,np.cos(t),np.sin(t)],[0,-np.sin(t),np.cos(t)]])
        return ((rest-[0,1,0])@rot+[0,1,0]).astype(np.float32).astype(float)
    for degree in range(1,39):
        assert io._rounded_common_motion(rest,pose(degree-1),pose(degree))
    assert io._rounded_common_motion(rest,pose(38),pose(0))
    damaged=pose(38); damaged[1,2,1]+=.00001
    assert not io._rounded_common_motion(rest,pose(37),damaged)


def test_rest_face_cap_per_garment_and_safe_canonical_receipt():
    cfg,arr=bundle()
    # Replacing the documented pair with a new genuine crossing must not
    # suppress it by subtraction, even if the number of intersections is equal.
    v,f=fixture()
    vp=np.vstack((v,np.asarray(v[3:]+[0.,0.,-4.])))
    orig3=np.arange(9).reshape(3,3)
    vp[3:6,2]-=4
    vp[6:,2]+=4
    result=dp.audit_rest_intersections([vp],[orig3],ignored_self_pairs=[(0,0,1)])
    assert not result["ok"]
    assert [0,2] in [sorted(p) for p in result["pairs"]["cloth_cloth"]]


def test_tampered_receipt_after_delivery_fails_deep_audit(tmp_path):
    cfg,arr=bundle()
    arr[io.KEY]=np.empty((0,3),dtype="<i4");cfg["initial_overlap_count"]=0
    save_job_npz(tmp_path/"job.npz",arr,cfg)
    result=dp.audit_exported_job_bundle(tmp_path)
    assert not result["passed"] and any("disagrees" in e for e in result["errors"])

def test_same_face_ids_do_not_authorize_worse_start_pose():
    cfg,arr=bundle()
    arr["cloth_7_frames"]=arr["cloth_7_frames"].copy()
    arr["cloth_7_frames"][0,3:,2]-=.0625
    with pytest.raises(ValueError,match="worsened"):
        dp.write_initial_overlap_receipt(arr,cfg)


def test_rest_zero_feature_but_proven_moving_pair_never_suppresses_third_owner():
    guard,base,snap,x=dat_fixture(True)
    # Same points under an injective affine planar transformation; old
    # non-exclusive vertex 3 and vertex 7 of the third face remain in DAT.
    changed=x.clone()
    changed[:,0]*=1.03125
    guard.project(snap,changed,x)
    assert base.seen.vertex_ids.tolist()==[3,7]

def test_empty_receipt_keeps_exact_legacy_audit(tmp_path):
    _,arr=bundle()
    arr.pop(io.KEY)
    arr["cloth_7_rest"][3:,2]+=2
    cfg={"cloths":[{"index":7}]}
    save_job_npz(tmp_path/"job.npz",arr,cfg)
    before=dp.audit_exported_job_bundle(tmp_path)
    assert dp.write_initial_overlap_receipt(arr,cfg)==()
    save_job_npz(tmp_path/"job.npz",arr,cfg)
    assert dp.audit_exported_job_bundle(tmp_path)==before

def test_near_parallel_native_grid_legacy_and_opt_in_agree_with_vector_gate():
    pytest.importorskip("torch")
    from nedo_hybrid.hybrid_solver import _triangles_intersect_exact
    p=np.array([[.0036311184521764517,0,.004776502959430218],
                [.010795872658491135,.008999999612569809,-.000670174602419138],
                [.0036311184521764517,.008999999612569809,.004776502959430218],
                [.010795872658491135,0,-.000670174602419138],
                [.017960626631975174,0,-.006116852164268494],
                [.017960626631975174,.008999999612569809,-.006116852164268494]],
               dtype=np.float32).astype(np.float64)
    assert _triangles_intersect_exact(*p)  # untouched v0.8.3 baseline
    assert not _triangles_intersect_exact(*p,certify_separation=True)
    assert not dp.triangle_pairs_intersect(p[:3][None],p[3:][None],certify_separation=True)[0]


def test_closed_form_feature_gap_vector_matches_lstsq_reference():
    rng = np.random.default_rng(12345)

    def ref_gap(a, b):
        if len(a) == 1:
            p = a[0]
            e = (b[1:] - b[:1]).T
            uv = np.linalg.lstsq(e, p - b[0], rcond=None)[0]
            if uv.min() >= 0.0 and uv.sum() <= 1.0:
                return b[0] + e @ uv - p
            return min((io._pseg(p, q, r) - p for q, r in zip(b, np.roll(b, -1, axis=0))), key=np.linalg.norm)
        d, e = a[1] - a[0], b[1] - b[0]
        uv = np.linalg.lstsq(np.array([d, -e]).T, b[0] - a[0], rcond=None)[0]
        cands = [io._pseg(p, *b) - p for p in a] + [q - io._pseg(q, *a) for q in b]
        if uv.min() >= 0.0 and uv.max() <= 1.0:
            cands.append(b[0] + e * uv[1] - a[0] - d * uv[0])
        return min(cands, key=np.linalg.norm)

    # Random VT and EE pairs + degenerate/parallel edge cases
    vt_p = rng.normal(size=(64, 3))
    vt_b = rng.normal(size=(64, 3, 3))
    # Degenerate collinear triangle
    vt_b[0] = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    batch_vt = io._batch_vt_gap_vectors(vt_p, vt_b)
    for k in range(len(vt_p)):
        got_s = io._feature_gap_vector(vt_p[k:k+1], vt_b[k])
        want = ref_gap(vt_p[k:k+1], vt_b[k])
        assert np.allclose(got_s, want, atol=1e-12, rtol=1e-12)
        assert np.allclose(batch_vt[k], want, atol=1e-12, rtol=1e-12)

    ee_a = rng.normal(size=(64, 2, 3))
    ee_b = rng.normal(size=(64, 2, 3))
    # Parallel segments
    ee_a[0] = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    ee_b[0] = np.array([[0.25, 1.0, 0.0], [1.25, 1.0, 0.0]])
    batch_ee = io._batch_ee_gap_vectors(ee_a, ee_b)
    for k in range(len(ee_a)):
        got_s = io._feature_gap_vector(ee_a[k], ee_b[k])
        want = ref_gap(ee_a[k], ee_b[k])
        assert np.allclose(got_s, want, atol=1e-12, rtol=1e-12)
        assert np.allclose(batch_ee[k], want, atol=1e-12, rtol=1e-12)


def test_vectorized_overlap_dat_and_retired_trajectory_parity():
    base_tri = np.array([
        [0.049, 1.211, -0.139],
        [0.055, 1.225, -0.139],
        [0.064, 1.211, -0.139],
        [0.052, 1.216, -0.136],
        [0.060, 1.218, -0.143],
        [0.054, 1.222, -0.143],
    ], dtype=np.float32).astype(np.float64)
    n_pairs = 6
    verts = np.vstack([base_tri + np.array([i * 0.3, 0.0, 0.0]) for i in range(n_pairs)])
    faces = np.arange(n_pairs * 6, dtype=np.int32).reshape(-1, 3)
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    pairs = faces.reshape(n_pairs, 2, 3).astype(np.int64)
    model = SimpleNamespace(faces=faces, edges=edges, config=SimpleNamespace(cloth_contact_radius=0.002))
    guard = io.OverlapDAT(None, model, pairs, verts)

    old = verts[pairs].copy()
    new = old.copy()
    # Pair 0: unchanged (uniform translation)
    new[0] += np.array([0.01, -0.02, 0.03])
    # Pair 1: float32 common rotation
    t = np.radians(2.0)
    rot = np.array([[1, 0, 0], [0, np.cos(t), np.sin(t)], [0, -np.sin(t), np.cos(t)]])
    new[1] = ((old[1] - [0, 1, 0]) @ rot + [0, 1, 0]).astype(np.float32).astype(np.float64)
    # Pair 2: rigid translation separation (retires)
    new[2, 1, :, 2] -= 0.05
    # Pair 3: already separated, halfspace exit (retires)
    old[3, 1, :, 2] -= 0.05
    new[3, 1, :, 2] -= 0.10
    new[3, 1, 1, 0] += 1e-4
    # Pair 4: already retired, stays separated
    guard.active[4] = False
    old[4, 1, :, 2] -= 0.05
    new[4, 1, :, 2] -= 0.08
    # Pair 5: exact affine contraction
    c5 = old[5].mean(axis=(0, 1), keepdims=True)
    new[5] = c5 + (old[5] - c5) * 0.98

    vt, ee = guard.certified_exclusions_coords(old, new)
    # Verify against scalar predicates pair by pair
    want_vt, want_ee = [], []
    for i in range(n_pairs):
        if not guard.active[i]:
            continue
        d = (new[i] - old[i]).reshape(6, 3)
        if (d == d[:1]).all():
            want_vt.extend(guard.vtk[i])
            want_ee.extend(guard.eek[i])
            continue
        common = io._same_material_contact(old[i], new[i]) or io._rounded_common_motion(guard.reference[i], old[i], new[i])
        exiting = not common and (io._translation_exit(old[i], new[i])[0] or io._strict_halfspace_exit(old[i], new[i]))
        if not (common or exiting):
            continue
        xx, yy = old[i].reshape(6, 3), new[i].reshape(6, 3)
        for kind, key, a, b, in_band in guard.features[i]:
            live_band = in_band and (common or np.linalg.norm(io._feature_gap_vector(xx[a], xx[b])) <= guard.contact_radius + 1e-10)
            if live_band or io._certified_clear_feature(xx, yy, a, b, guard.contact_radius):
                (want_vt if kind == "vt" else want_ee).append(key)
    assert sorted(set(vt)) == sorted(set(want_vt))
    assert sorted(set(ee)) == sorted(set(want_ee))

    guard.certify_accepted_coords(old, new)
    assert guard.active.tolist() == [True, True, False, False, False, True]

    # Test certify_retired_trajectory
    guard.active[:] = False
    start = old.copy()
    start[:, 1, :, 2] -= 0.1
    hist = np.stack([start + np.array([0, 0, 0]) for _ in range(4)], axis=0)
    for s in range(4):
        hist[s, :, 1, :, 2] -= 0.01 * (s + 1)
    guard.certify_retired_trajectory(start, hist)

    # Inject single-step crossing at step 2 of pair 3
    bad_hist = hist.copy()
    bad_hist[2, 3, 1, :, 2] += 1.0
    bad_hist[3, 3, 1, :, 2] -= 1.0
    with pytest.raises(ValueError, match="retired"):
        guard.certify_retired_trajectory(start, bad_hist)

