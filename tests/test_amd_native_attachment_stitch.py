# SPDX-License-Identifier: Apache-2.0
"""CPU-only proof for the resident special stitch against the pinned upstream operator."""
from __future__ import annotations

from contextlib import contextmanager
import ctypes as C
from dataclasses import dataclass,replace
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np
import pytest

from amd_opencl.runtime.stitch_port import resident_stitch as rs
from nedo_hybrid import native_attachment_input as ni
import _amd_native_attachment_fixture as fixture

F, I = np.dtype("<f4"), np.dtype("<i8")


def bits(a,b):
    a,b=np.asarray(a),np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape
    if a.tobytes()!=b.tobytes():
        bad=np.ndarray(a.shape,"<u4",buffer=a.tobytes())!=np.ndarray(b.shape,"<u4",buffer=b.tobytes())
        index=tuple(np.argwhere(bad)[0])
        raise AssertionError((index,a[index],b[index],int(bad.sum())))


def test_synthetic_worker_fixture_builds_without_external_assets(tmp_path):
    from nedo_hybrid.manifest import load_job_npz, verify_manifest

    package = tmp_path / "generated"
    signed = fixture.build_case(package)
    inbox = package / fixture.JOB
    assert verify_manifest(inbox)["job_id"] == fixture.JOB
    assert signed == json.loads((package / "sealed_inputs.json").read_bytes())
    for name, digest in signed["worker_input"].items():
        assert fixture.file_sha(inbox / name) == digest
    for name, digest in signed["upstream_scene_sources"].items():
        assert fixture.file_sha(package / "source_dir" / name) == digest
    config, arrays = load_job_npz(inbox / "job.npz")
    parsed = ni.parse_native_attachment(config, arrays, allow=True)
    assert len(parsed.indices) == 2 and len(parsed.attachment_ids) == 4


def test_input_payload_explicit_permission_and_legacy():
    c,a,_,_=fixture.fixture()
    assert ni.parse_native_attachment({}, {}, allow=False) is None
    assert ni.parse_native_attachment({"cross_stitches":[{"pairs":[[0,1]],"break_frame":3}]},{}) is None
    no_meta = {k:v for k,v in c.items() if k!=ni.KEY}
    with pytest.raises(ValueError,match="Orphaned"):
        ni.parse_native_attachment(no_meta,a)
    with pytest.raises(ValueError,match="trusted caller opt-in"):
        ni.parse_native_attachment(c,a)
    with pytest.raises(TypeError):
        ni.parse_native_attachment(c,a,allow=1)
    got = ni.parse_native_attachment(c,a,allow=True)
    assert got.cloth_indices==(11,4) and got.original_cloth_lengths==(16,16)
    assert np.array_equal(got.indices,[[13,16,17],[14,17,18]])
    bits(got.ratios,np.array([.25,.25],dtype=F))
    assert np.array_equal(got.attachment_ids,[13,17,14,26])
    assert np.array_equal(got.attachment_body_ids[1],[7,2,3]) # do not sort an authored local basis
    assert got.stitch_stiffness==500 and got.attachment_stiffness==2100
    c2,a2,_,_=fixture.fixture()
    c2[ni.KEY]["stitch_stiffness"]=0.
    a2[ni.ARRAYS[0]]=np.empty((0,3),I)
    a2[ni.ARRAYS[1]]=np.empty(0,F)
    assert not len(ni.parse_native_attachment(c2,a2,allow=True).indices)


@pytest.mark.parametrize("case",[
    "unit","clock","unknown_member","member_missing","mixed_cross","mixed_seam",
    "ground","soft_cage","preroll","pin_release","invalid_bary","f64_offset",
    "unbacked_face","bad_ratio","wrapped_id","body_rest_degenerate","zero_ka","no_attachment",
])
def test_input_fails_closed(case):
    c,a,_,_=fixture.fixture()
    meta=c[ni.KEY]
    if case=="unit": meta["coordinate_space"]="blender_mm"
    if case=="clock": meta["target_time"]="frame_endpoint"
    if case=="unknown_member": a[ni.PREFIX+"pc2"]=np.array([1])
    if case=="member_missing": del a[ni.ARRAYS[-1]]
    if case=="mixed_cross": c["cross_stitches"]=[{"pairs":[[0,1]],"break_frame":2}]
    if case=="mixed_seam": c["cloths"][0]["seam_pairs"]=[[0,1]]
    if case=="ground": c["solver"]["ground_enabled"]=True
    if case=="soft_cage": c["softs"]=[{"index":0}]
    if case=="preroll": c["solver"]["pre_roll_seconds"]=.002
    if case=="pin_release": c["cloths"][1]["pin_release_frame"]=2
    if case=="invalid_bary": a[ni.ARRAYS[4]][0,0]=.9
    if case=="f64_offset": a[ni.ARRAYS[5]]=a[ni.ARRAYS[5]].astype("f8")
    if case=="unbacked_face": a[ni.ARRAYS[3]][1]=[0,2,6]
    if case=="bad_ratio": a[ni.ARRAYS[1]][1]=1.0001
    if case=="wrapped_id": a[ni.ARRAYS[2]]=np.array([13,17,14,2**32+26],dtype="u8")
    if case=="body_rest_degenerate": a["body_frames"][0,2]=a["body_frames"][0,7]
    if case=="zero_ka": meta["attachment_stiffness"]=0
    if case=="no_attachment": a[ni.ARRAYS[2]]=np.empty(0,I)
    with pytest.raises(ValueError):
        ni.parse_native_attachment(c,a,allow=True)


def test_csr_interleaves_rows_not_families_and_legacy_gate():
    rows=np.array([[0,1,1],[4,0,5],[6,8,9]],I)
    a=np.array([0,0,9,8,9],I)
    rr=np.array([.0,.75,.1],F)
    p=rs.build_plan(10,rows,rr,a,allow_ordered=True)
    assert p.kind=="ordered_csr"
    ids=tuple(p.owners)
    i=ids.index(0)
    assert p.slots[p.offsets[i]:p.offsets[i+1]].tolist()==[0,3,5,7]
    i=ids.index(9)
    assert p.slots[p.offsets[i]:p.offsets[i+1]].tolist()==[10,11,19]
    assert p.shared_writer_vertices and p.max_thread_writers==2
    assert len(p.slots)==3*len(rows)+len(a)
    for array in (p.rows,p.ratios,p.attachment_ids,p.slots,p.offsets,p.owners):
        with pytest.raises(ValueError):
            array.setflags(write=True)
    with pytest.raises(ValueError,match="trusted opt-in"):
        rs.build_plan(10,rows,rr,a)
    with pytest.raises(ValueError,match="Out of range"):
        rs.build_plan(10,rows,rr,np.array([2**32],dtype="u8"),allow_ordered=True)
    endpoint=np.array([[0,1,1],[8,9,9]],I)
    assert rs.build_plan(10,endpoint,np.zeros(2,F)).kind=="legacy_disjoint"
    zero=np.array([-.0,0.],F)
    with pytest.raises(ValueError,match="trusted opt-in"):
        rs.build_plan(10,endpoint,zero)
    assert rs.build_plan(10,endpoint,zero,allow_ordered=True).kind=="ordered_csr"
    assert rs.build_plan(10,np.empty((0,3),I),np.empty(0,F)).kind=="empty"


SHIM = r"""
typedef __SIZE_TYPE__ size_t;
#define __kernel
#define __global
static size_t workitem;
#define get_global_id(d) workitem
#include "ordered_stitch.cl"

__declspec(dllexport) void grad_csr(const float*x,float*g,const int*rows,const float*r,
 const int*ids,const float*target,const int*own,const int*off,const int*slots,int n,float ks,float ka)
{
 for(workitem=0;workitem<(size_t)n+1;++workitem)
    stitch_grad_csr(x,g,rows,r,ids,target,own,off,slots,n,ks,ka);
}
__declspec(dllexport) void grad_end(const float*x,float*g,const int*rows,const float*r,int n,float ks)
{
 for(workitem=0;workitem<(size_t)n+1;++workitem)
    stitch_grad_disjoint(x,g,rows,r,n,ks);
}
__declspec(dllexport) void energy(const float*x,float*v,const int*rows,const float*r,
 const int*ids,const float*t,int n,int a,float ks,float ka)
{
 for(workitem=0;workitem<2;++workitem) stitch_values_serial(x,v,rows,r,ids,t,n,a,ks,ka);
}
int _fltused = 0x9875;
"""


@pytest.fixture(scope="module")
def source_cpu(tmp_path_factory):
    names=("clang.exe","lld-link.exe","llvm-readobj.exe")
    if os.name!="nt":
        pytest.skip("The optional literal kernel probe uses Windows x64 PE")
    bin_dir=os.environ.get("NEDO_STITCH_LLVM_BIN")
    tools={name: (Path(bin_dir).resolve()/name if bin_dir else shutil.which(name)) for name in names}
    if not all(path and Path(path).is_file() for path in tools.values()):
        pytest.skip("Optional CPU LLVM probe: set NEDO_STITCH_LLVM_BIN or use LLVM on PATH")
    d=tmp_path_factory.mktemp("stitch_literal_cpu")
    (d/"ordered_stitch.cl").write_bytes(rs.kernel_source())
    (d/"only_cpu.c").write_text(SHIM,encoding="ascii")
    opts=("creationflags",subprocess.CREATE_NO_WINDOW)
    cmds=[
        ("clang.exe","-x","cl","-cl-std=CL1.2","-fsyntax-only","ordered_stitch.cl"),
        ("clang.exe","-O2","-std=c11","-ffp-contract=off","-fno-builtin","-fno-stack-protector",
         "-Wno-unknown-pragmas","-c","only_cpu.c","-o","only_cpu.obj"),
        ("lld-link.exe","/dll","/noentry","/nodefaultlib","/out:only_cpu.dll","only_cpu.obj"),
        ("llvm-readobj.exe","--coff-imports","--coff-exports","only_cpu.dll"),
    ]
    for program,*args in cmds:
        subprocess.run((str(tools[program]),*args),cwd=d,capture_output=True,check=True,timeout=20,**dict((opts,)))
    raw=(d/"only_cpu.dll").read_bytes()
    p=struct.unpack_from("<I",raw,0x3c)[0]
    assert raw[p:p+4]==b"PE\x00\x00" and struct.unpack_from("<H",raw,p+4)==(0x8664,)
    assert struct.unpack_from("<H",raw,p+24)==(0x20b,)
    for slot in (1,13):
        assert struct.unpack_from("<II",raw,p+24+(112+8*slot))==(0,0)
    so=C.CDLL(str(d/"only_cpu.dll"),winmode=0x100|0x800)
    types=((so.grad_csr,[C.c_void_p]*9+[C.c_int32,C.c_float,C.c_float]),
           (so.grad_end,[C.c_void_p]*4+[C.c_int32,C.c_float]),
           (so.energy,[C.c_void_p]*6+[C.c_int32,C.c_int32,C.c_float,C.c_float]))
    for fun,args in types:
        fun.argtypes=args
        fun.restype=None
    try:
        yield so,fixture.file_sha(d/"only_cpu.dll")
    finally:
        k=C.WinDLL("kernel32.dll",winmode=0x800)
        k.FreeLibrary.argtypes=(C.c_void_p,)
        k.FreeLibrary.restype=C.c_int
        if not k.FreeLibrary(so._handle):
            raise RuntimeError("Could not close the real CPU-only literal module")
        so._handle=0


def ptr(a):
    return C.c_void_p(a.ctypes.data)


def literal(source,plan,x,base,t,ks,ka,want_energy=False):
    assert x.dtype==base.dtype==t.dtype==F
    out=base.copy(order="C")
    if want_energy:
        values=np.zeros(2,F)
        source.energy(*map(ptr,(x,values,plan.rows,plan.ratios,plan.attachment_ids,t)),len(plan.rows),
                      len(plan.attachment_ids),ks,ka)
        return values
    if plan.kind=="ordered_csr":
        source.grad_csr(*map(ptr,(x,out,plan.rows,plan.ratios,plan.attachment_ids,t,
                                plan.owners,plan.offsets,plan.slots)),len(plan.owners),ks,ka)
    elif plan.kind=="legacy_disjoint":
        source.grad_end(*map(ptr,(x,out,plan.rows,plan.ratios)),len(plan.rows),ks)
    return out


@dataclass
class Buf:
    size: int
    data: bytes


class EmulatedBoundaryArena:
    """No driver or device: run literal CPU source from the real stage ABI."""
    def __init__(self,source):
        self.source=source
        self.inside=False
        self.alloc,self.writes,self.dispatches,self.versions=[],[],[],[]
    def compile(self,raw,names):
        assert not self.inside and raw==rs.kernel_source()
        self.names=names
    def reserve(self,name,size):
        assert not self.inside and size>0 and name not in self.alloc
        self.alloc.append(name)
        return Buf(size, bytes(size))
    def write(self,b,raw):
        assert not self.inside and len(raw)==b.size
        self.writes.append(b)
        b.data=raw
    def dispatch(self,name,count,*q):
        assert self.inside and name in self.names and count>0
        self.dispatches.append(name)
        args=[]
        for a in q:
            if isinstance(a,Buf):
                args.append((C.c_char*a.size).from_buffer_copy(a.data))
            else:
                kind,v=a
                args.append(kind(v))
        if name==rs.ORDERED_KERNEL:
            assert count==args[-3].value
            self.source.grad_csr(*args)
        else:
            assert count==args[-2].value
            self.source.grad_end(*args)
        q[1].data=bytes(args[1])
    @contextmanager
    def resident(self):
        assert not self.inside
        self.inside=True
        try: yield
        finally: self.inside=False


def test_stage_exact_uses_current_targets_once_per_boundary_and_in_place(source_cpu):
    source,_=source_cpu
    r=np.array([[1,2,3],[2,3,4]],I)
    a=np.array([2,3,1,4],I)
    rr=np.array([.375,.125],F)
    p=rs.build_plan(10,r,rr,a,allow_ordered=True)
    ar=EmulatedBoundaryArena(source)
    stage=rs.StitchStage(ar,lambda kind,v:(kind,v),p,stiffness=712.,attachment_stiffness=134.)
    x=np.arange(30,dtype=F).reshape(10,3)*np.float32(.0181)
    base=np.arange(30,dtype=F).reshape(10,3)
    x_buf,g=Buf(x.nbytes,x.tobytes()),Buf(base.nbytes,base.tobytes())
    with ar.resident(),pytest.raises(RuntimeError,match="boundary targets"):
        stage.dispatch(x_buf,g)
    original_writes=len(ar.writes)
    for j in range(2):
        t0=np.zeros((4,3),F) + np.float32(j*.817)
        stage.begin(t0)
        assert len(ar.writes)==original_writes+j+1
        gold=literal(source,p,x,base,t0,712.,134.)
        g.data=base.tobytes()
        with ar.resident():
            assert stage.dispatch(x_buf,g) is g
        bits(np.frombuffer(g.data,F).reshape(10,3),gold)
        stage.end()
        with ar.resident(),pytest.raises(RuntimeError,match="boundary targets"):
            stage.dispatch(x_buf,g)
    assert stage.target_uploads==2 and len(ar.dispatches)==2
    stage.begin(t0)
    with pytest.raises(ValueError,match="finite float32"):
        stage.begin(t0.astype("f8"))
    with ar.resident(),pytest.raises(RuntimeError):
        stage.dispatch(x_buf,g)


@pytest.fixture(scope="module")
def stock(tmp_path_factory):
    checkout=os.environ.get("NEDO_STITCH_CPU_CHECKOUT")
    weights=os.environ.get("NEDO_STITCH_CPU_WEIGHTS")
    if not checkout or not weights:
        pytest.skip("Need trusted CPU-only stock Warp 1.18.0 and PyTorch 2.2.1+cpu")
    import torch
    import warp as wp
    from nedo_hybrid.cpu_reference import CpuRuntime
    assert torch.__version__=="2.2.1+cpu" and torch.version.cuda is None and torch.version.hip is None
    assert wp.__version__=="1.18.0"
    wp.config.kernel_cache_dir=str(tmp_path_factory.mktemp("warp_cpu_stitch"))
    wp.config.quiet=True
    wp.init()
    assert [q.alias for q in wp.get_devices()]==["cpu"]
    return torch,CpuRuntime(Path(checkout),Path(weights)),CpuRuntime._source(Path(checkout))


def upstream_result(stock,x,grad,rows,rr,ids,targets,ks,ka):
    torch, rt, _ = stock
    from nedo_hybrid.cpu_reference import _CpuLauncher
    class Base:
        def gradient(self,x): return torch.tensor(grad,dtype=torch.float32)
        def evaluate(self,x): return x.new_tensor(0),{}
    w=rt.StitchEnergy(Base(),torch.tensor(rows,dtype=torch.long),torch.tensor(rr,dtype=torch.float32),
                      ks,torch.tensor(ids,dtype=torch.long),ka)
    w.launcher=_CpuLauncher()
    w.targets=torch.tensor(targets,dtype=torch.float32) if len(ids) else None
    xx=torch.tensor(x,dtype=torch.float32)
    g=w.gradient(xx).numpy()
    _,v=w.evaluate(xx)
    return g,np.array([v["stitch"].item(),v["attachment"].item() if len(ids) else 0.],F)


def test_real_warp_order_control_cannot_group_all_attachments_last(stock,source_cpu):
    # 2**24 + 1 rounds back to 2**24. Adding the attachment BETWEEN two
    # stitch rows changes the final answer from 0 to 1 on the shared owner.
    x=np.zeros((8,3),F)
    x[[1,2],0]=-1.
    rows=np.array([[0,1,1],[0,2,2]],I)
    rr=np.zeros(2,F)
    ids=np.array([0],I)
    target=np.array([[2.**24,0.,0.]],F)
    base=np.zeros((8,3),F)
    base[0,0]=2.**24
    plus,values=upstream_result(stock,x,base,rows,rr,ids,target,1.,1.)
    seq,_=upstream_result(stock,x,base,rows,rr,np.empty(0,I),np.empty((0,3),F),1.,0.)
    wrong,_=upstream_result(stock,x,seq,np.empty((0,3),I),np.empty(0,F),ids,target,0.,1.)
    assert (plus[0,0],wrong[0,0])==(1.,0.)
    p=rs.build_plan(8,rows,rr,ids,allow_ordered=True)
    bits(plus,literal(source_cpu[0],p,x,base,target,1.,1.))
    bits(values,literal(source_cpu[0],p,x,base,target,1.,1.,want_energy=True))


def test_real_warp_random_legacy_and_shared_operator_and_energy(stock,source_cpu):
    gen=np.random.default_rng(121813)
    for j in range(64):
        n=20
        x=gen.normal(0,.09,(n,3)).astype(F)
        g=gen.normal(.001,.8,(n,3)).astype(F)
        x[j%n,j%3]=np.float32(-0.)
        g[(j+1)%n,(j+1)%3]=np.float32(-0.)
        if j<12:
            group=gen.permutation(n)[:10].reshape(5,2)
            rows=group[:,[0,1,1]].astype(I)
            rr=np.zeros(len(rows),F)
            ids=np.empty(0,I)
        else:
            rows=gen.integers(n,size=(j%12,3),dtype=I)
            rr=gen.uniform(-.25,1.25,len(rows)).astype(F)
            ids=gen.integers(n,size=(j%13,),dtype=I)
        t=gen.normal(0,.08,(len(ids),3)).astype(F)
        p=rs.build_plan(n,rows,rr,ids,allow_ordered=True)
        k,ka=221.25,43.75
        got,v=upstream_result(stock,x,g,rows,rr,ids,t,k,ka)
        bits(got,literal(source_cpu[0],p,x,g,t,k,ka))
        bits(v,literal(source_cpu[0],p,x,g,t,k,ka,want_energy=True))


def cut(solver,state):
    def a(t):
        return None if t is None else t.detach().contiguous().numpy().copy()
    h=state.history
    return {"positions":a(state.positions),"velocity":a(state.velocity),"previous_velocity":a(state.previous_velocity),
            "last_gradient":a(h.last_gradient),"last_update":a(h.last_update),"log_scale":a(h.log_scale),
            "dat_fraction":a(solver.dat._fractions)}


def same_cuts(a,b):
    for k in a:
        aa,bb=a[k],b[k]
        if aa is None:
            assert bb is None,k
        else:
            try:
                bits(aa,bb)
            except AssertionError as exc:
                raise AssertionError(k,exc) from exc


def special_solver(stock,cfg,arrays,tmp):
    torch,rt,load=stock
    from nedo_hybrid.cpu_reference import CpuReferenceSolver
    from nedo_hybrid.hybrid_model import HybridModelBuilder, PhysicsConfig, Material, reorder_hybrid
    from nedo_hybrid.hybrid_solver import default_hybrid_solver_config
    from nedo_hybrid.runner import _build_hybrid_bundle_torch,_prepare_job_meshes,validate_initial_gpu_geometry
    c,s,nc,nt=_prepare_job_meshes(cfg,arrays,tmp,None)
    assert nc==32 and not nt and [q.index for q in c]==[11,4]
    assembly,_=_build_hybrid_bundle_torch(c,s,nc,nt,"cpu")
    perm,inv=reorder_hybrid(assembly)
    p=cfg["solver"]
    physics=PhysicsConfig(dt=fixture.CLIP_DT,gravity=p["gravity"],damping_rate=p["damping_rate"],
                          body_contact_radius=p["body_contact_radius"],cloth_contact_radius=p["cloth_contact_radius"])
    model=HybridModelBuilder(assembly).build(config=physics,cloth_material=Material(friction=.6))
    bf=torch.tensor(arrays["body_faces"],dtype=torch.long)
    fresh=lambda:CpuReferenceSolver(rt,model,bf,normalization_mode="per_cage",
                 config=default_hybrid_solver_config(iterations=p["iterations"],allow_draft=False,
                                                    cuda_graph=False,reuse_contacts=False))
    preflight=validate_initial_gpu_geometry(assembly.initial_positions,model.faces,model.faces[:0],nc,
                                           arrays["body_frames"][0],arrays["body_faces"],
                                           body_contact_radius=p["body_contact_radius"],
                                           cloth_contact_radius=p["cloth_contact_radius"])
    assert preflight["initial_intersections"]==dict(cloth_tet_intersections=0,cloth_cloth_intersections=0)
    assert preflight["cloth_body"]["min_clearance"]>.027
    data=ni.parse_native_attachment(cfg,arrays,allow=True)
    return c,model,perm,inv,fresh,data,preflight


@pytest.fixture(scope="module")
def physical(stock,source_cpu,tmp_path_factory):
    """Reference CPU runner model, independently compared with literal C-source force."""
    torch,rt,load=stock
    compiler,host_binary_sha=source_cpu
    lab=tmp_path_factory.mktemp("special_attachment_physics")
    pkg=lab/"synthetic_inputs"
    fixture.build_case(pkg)
    signed=json.loads((pkg/"sealed_inputs.json").read_text())
    inbox=pkg/fixture.JOB
    for rel,h in signed["worker_input"].items():
        assert fixture.file_sha(inbox/rel)==h
    for rel,h in signed["upstream_scene_sources"].items():
        assert fixture.file_sha(pkg/"source_dir"/rel)==h
    from nedo_hybrid.manifest import load_job_npz, verify_manifest
    assert verify_manifest(inbox)["job_id"]==fixture.JOB
    cfg,arrays=load_job_npz(inbox/"job.npz")
    # Real upstream Scene loader and triangle frame computations, not a fake
    # approximation based on hard pin or target interpolation in world space.
    scene=load("scene").Scene.from_dir(pkg/"source_dir",device="cpu")
    c,model,perm,inv,fresh,data,preflight=special_solver(stock,cfg,arrays,lab)
    torch.testing.assert_close(torch.tensor(data.indices),scene.stitch_indices,rtol=0,atol=0)
    torch.testing.assert_close(torch.tensor(data.attachment_ids),scene.attachment_ids,rtol=0,atol=0)
    bits(data.ratios,scene.stitch_ratios.contiguous().numpy())
    bits(data.barycentric,scene.attachment_barycentric.contiguous().numpy())
    bits(data.local_offset,scene.attachment_offsets.contiguous().numpy())

    prepared=data.prepare(c)
    maps={}
    for key in ("ref","port","no_attachment"):
        sv=fresh()
        ctl=prepared.bind(sv,inv,stitch_filter_keys=load("collision.topology").stitch_contact_filter_keys,
                          attachment_targets=load("scene").attachment_targets)
        maps[key]=(sv,ctl,sv.make_initial_state())
    p0,cp0,s0=maps["ref"]
    p1,cp1,s1=maps["port"]
    p2,_,s2=maps["no_attachment"]
    e=p1.energy
    plan=rs.build_plan(len(model.rest),e.indices.numpy(),e.ratios.numpy(),e.attachment_ids.numpy(),allow_ordered=True)
    assert plan.kind=="ordered_csr" and plan.shared_writer_vertices>=2
    assert np.array_equal(plan.attachment_ids,inv[torch.tensor(data.attachment_ids)].numpy())
    assert np.array_equal(plan.rows,inv[torch.tensor(data.indices)].numpy())
    dispatch_stats={"gradient":0,"diagnostic_energy":0}
    def literal_constraints(x, values, gradient):
        now=e.targets
        assert now is not None and len(now)==len(plan.attachment_ids)
        if len(values):
            dispatch_stats["diagnostic_energy"]+=1
            rf=literal(compiler,plan,x.contiguous().numpy(),np.zeros_like(x.numpy()),
                       now.contiguous().numpy(),e.stiffness,e.attachment_stiffness,want_energy=True)
            values.copy_(torch.from_numpy(rf))
        if len(gradient):
            dispatch_stats["gradient"]+=1
            raw=literal(compiler,plan,x.contiguous().numpy(),gradient.contiguous().numpy(),
                        now.contiguous().numpy(),e.stiffness,e.attachment_stiffness)
            gradient.copy_(torch.from_numpy(raw))
    e._constraints=literal_constraints

    # Same ordinary stitch/filters; only the external target spring is removed.
    old=p2.energy
    p2.energy=old.base
    p2.attach_stitch_energy(old.indices,old.ratios,old.stiffness,old.attachment_ids[:0],0.0)
    for i,j,k in plan.rows:
        select=((model.faces==int(j)).any(1)&(model.faces==int(k)).any(1)).nonzero().flatten()[0]
        vt=int(i)*len(model.faces)+int(select)
        assert vt not in model.vertex_triangle_filter
        assert vt in p0.detector.model.vertex_triangle_filter
        assert vt in p2.detector.model.vertex_triangle_filter

    prev=scene.bodies[0]
    frames=[cut(p0,s0)]
    samples=[]
    prev_t=None
    prev_q=None
    for f in range(1,fixture.FRAMES):
        for j in range(1,fixture.SUBSTEPS+1):
            alpha=j/fixture.SUBSTEPS
            # Exactly the solver clock in a canonical worker job: body lerp then
            # reconstruct target using a fresh local frame, not lerp endpoints.
            nxt=scene.bodies[f] if j==fixture.SUBSTEPS else torch.lerp(scene.bodies[f-1],scene.bodies[f],alpha)
            att=scene.targets(nxt)
            ref_t0=scene.targets(scene.bodies[f-1])
            ref_t1=scene.targets(scene.bodies[f])
            if j<fixture.SUBSTEPS:
                assert not torch.equal(att,torch.lerp(ref_t0,ref_t1,alpha))
            bits(cp0.targets(nxt).numpy(),att.numpy())
            bits(cp1.targets(nxt).numpy(),att.numpy())
            assert prev_t is None or not torch.equal(prev_t,att)
            ref_term=p0.step(s0,rt.state.Control(prev,nxt,None,att),compute_energy=True)
            port_term=p1.step(s1,rt.state.Control(prev,nxt,None,cp1.targets(nxt)),compute_energy=True)
            other=p2.step(s2,rt.state.Control(prev,nxt,None,None),compute_energy=True)
            assert "attachment" in ref_term and ref_term["attachment"]>0 and "attachment" not in other
            assert ref_term==port_term,(f,j,ref_term,port_term)
            same_cuts(cut(p0,s0),cut(p1,s1))
            dot=(s0.positions[p0.energy.attachment_ids]-s2.positions[p0.energy.attachment_ids]).double()
            errors=(s0.positions[p0.energy.attachment_ids]-att).double().norm(dim=1)
            no_errors=(s2.positions[p0.energy.attachment_ids]-att).double().norm(dim=1)
            assert bool((errors > 1.e-8).all()) # external springs aren't world locks
            samples.append({"f1_indexed":f+1,"substep":j,"actual_attachment_energy":ref_term["attachment"],
                            "actual_stitch_energy":ref_term["stitch"],
                            "active_minus_no_attachment_displacement_mm":(dot.norm(dim=1)*1000).tolist(),
                            "with_attachment_target_dist_mm":(errors*1000).tolist(),
                            "without_attachment_target_dist_mm":(no_errors*1000).tolist(),
                            "targets_updated_bitwise_vs_previous_substep":True})
            prev_t=att
            prev=nxt
        frames.append(cut(p0,s0))
    q=samples[-1]
    assert min(q["active_minus_no_attachment_displacement_mm"])>.10
    assert sum(q["with_attachment_target_dist_mm"])<sum(q["without_attachment_target_dist_mm"])
    assert dispatch_stats=={"gradient":240,"diagnostic_energy":8}
    from nedo_hybrid.hybrid_solver import count_domain_intersections
    for f in frames:
        assert count_domain_intersections(f["positions"], model.faces.numpy(),np.empty((0,3),dtype=I))==(0,0)
    # Both endpoints can be valid while a body interpolation degenerates.
    # Bypass job on purpose to probe the guard at a true substep candidate.
    flat=nxt.clone()
    ids=cp0.body_ids[0]
    flat[ids[2]]=flat[ids[1]]
    with pytest.raises(ValueError,match="Degenerate body attachment"):
        cp0.targets(flat)
    return {"inbox":inbox,"cfg":cfg,"arrays":arrays,"cpu_frames":frames,"perm":perm.numpy(),
            "synthetic_evidence":{"schema":"special_attachment_actual_stock_CPU_and_literal_CL_1",
                                  "fixture_job_sha256":signed["worker_input"]["job.npz"],
                                  "literal_source_sha256":rs.KERNEL_SOURCE_SHA256,
                                  "compiled_CPU_only_module_sha256":host_binary_sha,
                                  "compiled_CPU_module_regular_and_delay_imports":0,
                                  "layout":plan.metrics(),"initial_geometry":preflight,
                                  "actual_upstream_Scene_loader_and_FP32_targets":True,
                                  "source_from_local_coordinate_frame_every_actual_substep":True,
                                  "unsupported_body_motion_coupling_claimed":False,
                                  "cpu_literal_full_cut_fields_bit_exact":True,"zero_strict_cloth_intersections_at_samples":True,
                                  "samples":samples,"dispatches":dispatch_stats}}


def test_real_upstream_special_fixture_cpu_trajectory_matches_literal_CL(physical):
    assert physical["synthetic_evidence"]["dispatches"]["gradient"]==240


def test_ordinary_cross_and_timed_seams_are_not_attachments(stock,tmp_path):
    torch,rt,load=stock
    from nedo_hybrid.cloth_controls import ClothControls
    cfg,a,*_=fixture.fixture()
    for k in ni.ARRAYS:
        del a[k]
    del cfg[ni.KEY]
    cfg["cross_stitches"]=[{"cloth_a":0,"cloth_b":1,"pairs":[[13,0],[14,1]],"break_frame":2}]
    assert ni.parse_native_attachment(cfg,a,allow=False) is None
    c,model,perm,inv,fresh,_,_=special_solver(stock,cfg,a,tmp_path)
    solver=fresh()
    state=solver.make_initial_state()
    legacy=solver.energy
    ctrl=ClothControls(cfg,c)
    ctrl.bind(solver,inv,positions=state.positions)
    en=solver.energy
    assert type(en) is rt.StitchEnergy and not len(en.attachment_ids) and en.targets is None
    p=rs.build_plan(len(model.rest),en.indices.numpy(),en.ratios.numpy())
    assert p.kind=="legacy_disjoint" and len(p.rows)==2
    i,j,_=p.rows[0]
    f=(model.faces==int(j)).any(1).nonzero().flatten()[0]
    before=int(i)*len(model.faces)+int(f)
    assert before in solver.detector.model.vertex_triangle_filter
    ctrl.before_step(state,1,.5)
    assert solver.energy is en
    ctrl.before_step(state,2,.5)
    assert solver.energy is legacy and before not in solver.detector.model.vertex_triangle_filter


@pytest.mark.skipif(not os.environ.get("NEDO_STITCH_CANONICAL_CPU"),reason="Needs dedicated QA CPU lane and trusted runner opt-in")
def test_real_signed_worker_matches_same_exact_cpu_physical_fixture(physical,tmp_path):
    from nedo_hybrid.manifest import verify_manifest
    from nedo_hybrid.runner import run_job_dir
    cwd=Path(os.environ["NEDO_STITCH_CPU_CHECKOUT"])
    weights=Path(os.environ["NEDO_STITCH_CPU_WEIGHTS"])
    p=physical["inbox"]
    blocked=tmp_path/"untrusted"
    with pytest.raises(ValueError,match="trusted|experimental|special"):
        run_job_dir(p,blocked,weights,experimental_cpu_checkout=cwd,capture_frame_state=True)
    assert not (blocked/"done.flag").exists()
    out=tmp_path/"fresh_cpu"
    result=run_job_dir(p,out,weights,experimental_cpu_checkout=cwd,
                       experimental_native_stitch_attachments=True,capture_frame_state=True)
    assert result["state"]=="done" and verify_manifest(out)["job_id"]==fixture.JOB
    assert not (out/"amd_opencl_receipt.json").exists()
    q=json.loads((out/"metrics.json").read_text())
    assert q["mode"]=="cpu_nedo_experimental" and q["normalization_mode"]=="per_cage"
    assert set(q["outputs"])=={"special_panel_11.pc2","special_panel_4.pc2"}
    frame_refs=physical["cpu_frames"]
    full_words=("positions","velocity","previous_velocity","last_gradient","last_update","log_scale")
    for idx,ref in enumerate(frame_refs,start=1):
        with np.load(out/"frame_states"/f"f{idx:05d}.npz",allow_pickle=False) as obs:
            assert np.array_equal(obs["perm"],physical["perm"])
            for k in full_words:
                if ref[k] is None:
                    assert not obs[k].size
                else:
                    bits(ref[k],obs[k])
    optional=os.environ.get("NEDO_STITCH_EVIDENCE_LABEL")
    if optional:
        import re
        assert re.fullmatch(r"CPUAttachment[0-9]{2}",optional)
        # Optional diagnostic copies stay under pytest's own temporary root.
        new=tmp_path/optional
        new.mkdir()
        summary={**physical["synthetic_evidence"],
                 "signed_normal_worker_cpu_entry":True,"worker_cpu_frame_states_bit_exact_on_common_fields":5,
                 "worker_cpu_mode":q["normalization_mode"],"native_AMD_or_Blender_run_here":False,
                 "pc2_files":{k:fixture.file_sha(out/k) for k in q["outputs"]},
                 "frame_states":{vf:fixture.file_sha(out/vf) for vf in q["lab_frame_states"]},
                 "worker_outbox_manifest_sha256":fixture.file_sha(out/"manifest.json")}
        shutil.copytree(out,new/"outbox",copy_function=shutil.copy2)
        with (new/"independent_cpu_attachment_evidence.json").open("x",encoding="ascii",newline="\n") as f:
            json.dump(summary,f,indent=2,allow_nan=False)
            f.write("\n")


def test_prepared_native_attachment_bind_preserves_cpu_detector_component_filter(tmp_path):
    from types import SimpleNamespace
    import torch
    from nedo_hybrid.broadphase_budget import component_labels
    from nedo_hybrid.cpu_reference import CpuDetector
    from nedo_hybrid.hybrid_model import HybridModelBuilder, reorder_hybrid
    from nedo_hybrid.hybrid_solver import default_hybrid_solver_config
    from nedo_hybrid.runner import _build_hybrid_bundle_torch, _prepare_job_meshes

    class _StubEnergy:
        pass

    class _StubSolver:
        def __init__(self, model, *, fail_attach=False):
            self.model = model
            self.config = default_hybrid_solver_config(cuda_graph=False, reuse_contacts=False)
            self.runtime = SimpleNamespace(Energy=_StubEnergy)
            self.energy = _StubEnergy()
            self.detector = CpuDetector(model, self.config)
            self._fail_attach = fail_attach

        def attach_stitch_energy(self, rows, ratios, ks, ids, ka):
            if self._fail_attach:
                raise RuntimeError("attach failed")
            self.energy = SimpleNamespace(rows=rows, ratios=ratios, ks=ks, ids=ids, ka=ka, base=self.energy)

    def _build_case(empty_rows=False):
        cfg, arrays, _, _ = fixture.fixture()
        if empty_rows:
            cfg[ni.KEY]["stitch_stiffness"] = 0.0
            arrays[ni.ARRAYS[0]] = np.empty((0, 3), I)
            arrays[ni.ARRAYS[1]] = np.empty(0, F)
        cloths, softs, nc, nt = _prepare_job_meshes(cfg, arrays, tmp_path, None)
        bundle, _ = _build_hybrid_bundle_torch(cloths, softs, nc, nt, torch.device("cpu"))
        _, inv = reorder_hybrid(bundle)
        model = HybridModelBuilder(bundle).build()
        prepared = ni.parse_native_attachment(cfg, arrays, allow=True).prepare(cloths)
        return model, bundle.initial_positions, inv, prepared

    model, positions, inv, prepared = _build_case(empty_rows=False)
    expected_labels = component_labels(len(model.rest), model.faces.numpy(), model.edges.numpy())

    def _stub_filter_keys(faces, edges, n, rings, rows, ratios):
        extra_vt = torch.cat([model.vertex_triangle_filter, torch.tensor([0], dtype=model.vertex_triangle_filter.dtype)])
        return extra_vt, model.edge_edge_filter

    # 1. Enabled via solver.broadphase_component_filter (with and without pre-enabled detector)
    #    and via detector.enable_component_filter() alone.
    for set_flag, enable_initial in ((True, True), (True, False), (False, True)):
        solver = _StubSolver(model)
        if set_flag:
            solver.broadphase_component_filter = True
        if enable_initial:
            solver.detector.enable_component_filter()
        old_detector = solver.detector
        prepared.bind(
            solver,
            inv,
            stitch_filter_keys=_stub_filter_keys,
            attachment_targets=lambda *args: None,
        )
        assert solver.detector is not old_detector
        assert solver.detector.component_labels is not None
        assert np.array_equal(solver.detector.component_labels, expected_labels)
        unfiltered = CpuDetector(solver.detector.model, solver.config)
        assert unfiltered.component_labels is None
        got = solver.detector.detect(positions, 0.05)
        ref = unfiltered.detect(positions, 0.05)
        assert torch.equal(got.vertex_ids, ref.vertex_ids)
        assert torch.equal(got.face_ids, ref.face_ids)
        assert torch.equal(got.edge_a, ref.edge_a)
        assert torch.equal(got.edge_b, ref.edge_b)

    # 2. Disabled filter keeps component_labels as None on rebuilt detector.
    solver_off = _StubSolver(model)
    solver_off.broadphase_component_filter = False
    old_off = solver_off.detector
    prepared.bind(
        solver_off,
        inv,
        stitch_filter_keys=_stub_filter_keys,
        attachment_targets=lambda *args: None,
    )
    assert solver_off.detector is not old_off
    assert solver_off.detector.component_labels is None

    # 3. Failure in attach_stitch_energy leaves original solver.detector untouched.
    solver_fail = _StubSolver(model, fail_attach=True)
    solver_fail.broadphase_component_filter = True
    solver_fail.detector.enable_component_filter()
    old_fail = solver_fail.detector
    with pytest.raises(RuntimeError, match="attach failed"):
        prepared.bind(
            solver_fail,
            inv,
            stitch_filter_keys=_stub_filter_keys,
            attachment_targets=lambda *args: None,
        )
    assert solver_fail.detector is old_fail

    # 4. Empty stitch rows do not rebuild detector and preserve existing component_labels.
    model_e, _, inv_e, prepared_e = _build_case(empty_rows=True)
    for enable_initial in (True, False):
        solver_e = _StubSolver(model_e)
        if enable_initial:
            solver_e.broadphase_component_filter = True
            solver_e.detector.enable_component_filter()
        old_e = solver_e.detector
        prepared_e.bind(
            solver_e,
            inv_e,
            stitch_filter_keys=_stub_filter_keys,
            attachment_targets=lambda *args: None,
        )
        assert solver_e.detector is old_e
        assert (solver_e.detector.component_labels is not None) == enable_initial


