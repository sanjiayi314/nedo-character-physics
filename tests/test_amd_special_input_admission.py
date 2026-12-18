# SPDX-License-Identifier: Apache-2.0
"""No-device tests of curated input admission, range guards, and output ownership."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import hashlib
import io
import json
import os
import zipfile

import numpy as np
import pytest

from nedo_hybrid import baseline, manifest, runner
from nedo_hybrid import native_attachment_input as ni
from _amd_native_attachment_fixture import JOB, fixture


def pack(parent, *, special=True):
    c,a,_,_=fixture()
    if not special:
        del c[ni.KEY]
        for k in ni.ARRAYS:
            del a[k]
    p=parent/JOB
    p.mkdir()
    manifest.save_job_npz(p/"job.npz",a,c)
    manifest.write_manifest(p,["job.npz"],job_id=JOB)
    (p/"ready.flag").write_bytes(JOB.encode("ascii")+b"\n")
    return p,c,a


def test_canonical_input_and_identity_use_the_same_read_once_bytes(tmp_path,monkeypatch):
    p,c,a=pack(tmp_path)
    path=p/"job.npz"
    expected=manifest.sha256_file(path)
    actual=ni._bounded_local_read
    calls=[]
    def reopen_after_valid_read(inbox,name,limit,**kwargs):
        raw=actual(inbox,name,limit,**kwargs)
        if name=="job.npz":
            calls.append(raw)
            # Local synthetic fixture deliberately replaced after read. No
            # unverified replacement bytes can become the parsed job or hash.
            path.write_bytes(b"valid bytes no longer on disk")
        return raw
    monkeypatch.setattr(ni,"_bounded_local_read",reopen_after_valid_read)
    m,config,arrays,digest=ni.load_verified_special_job(p)
    assert m["job_id"]==config["job_id"]==JOB and config==c
    assert digest==expected!=manifest.sha256_file(path) and len(calls)==1
    assert set(arrays)==set(a) and all(q.tobytes()==a[k].tobytes() for k,q in arrays.items())
    assert ni.parse_native_attachment(config,arrays,allow=True).stitch_stiffness==500.
    def no_reopen(*a,**kw):
        raise AssertionError("Identity must not reopen the changed job path")
    monkeypatch.setattr(baseline,"sha256_file",no_reopen)
    monkeypatch.setattr(baseline,"implementation_digest",lambda:"1"*64)
    got=baseline.run_identity(config,path,None,"mesh",input_sha256=digest)
    assert got["input_sha256"]==expected and got["configuration_sha256"]==baseline.signature(c)
    for bad in ("a"*63,"A"*64,"a"*64+"\n",b"a"*64):
        with pytest.raises(ValueError,match="lowercase"):
            baseline.run_identity(config,path,None,"mesh",input_sha256=bad)


@pytest.mark.parametrize("kind",["missing_member","extra_member","case_alias","manifest_id","ready_id",
                                 "payload_hash","hardlink","duplicate_json","cfg_id","ordinary_flag"])
def test_special_input_refuses_noncanonical_or_unsealed_job(tmp_path,kind):
    p,c,a=pack(tmp_path,special=(kind!="ordinary_flag"))
    man=p/"manifest.json"
    m=json.loads(man.read_text())
    if kind=="missing_member":
        m["files"]=[]
    elif kind=="extra_member":
        m["files"].append(dict(m["files"][0],name="other.npz"))
    elif kind=="case_alias":
        m["files"][0]["name"]="JOB.npz"
    elif kind=="manifest_id":
        m["job_id"]="Different"
    elif kind=="ready_id":
        (p/"ready.flag").write_bytes(b"OtherJob\n")
    elif kind=="payload_hash":
        m["files"][0]["sha256"]="a"*64
    elif kind=="hardlink":
        try:
            os.link(p/"job.npz",tmp_path/"extra_link.npz")
        except OSError:
            pytest.skip("Only filesystems with hard links can check this branch")
    elif kind=="cfg_id":
        c["job_id"]="Other"
        manifest.save_job_npz(p/"job.npz",a,c)
        manifest.write_manifest(p,["job.npz"],job_id=JOB)
        m=json.loads(man.read_text())
    if kind=="duplicate_json":
        raw=json.dumps(m).replace('"version": 1','"version": 1, "version": 1')
    else:
        raw=json.dumps(m)
    man.write_text(raw,encoding="utf-8")
    with pytest.raises(ValueError,match="[Ss]pecial stitch"):
        ni.load_verified_special_job(p)


@pytest.mark.parametrize("kind",["truncated_shape","extra_array","dup_member"])
def test_sealed_npz_header_budgets_precede_array_loading(tmp_path,kind,monkeypatch):
    p,_,_=pack(tmp_path)
    with zipfile.ZipFile(p/"job.npz") as z:
        contents={m:z.read(m) for m in z.namelist()}
    if kind=="truncated_shape":
        q=io.BytesIO()
        # Declared three real float32 values, but payload intentionally short.
        np.lib.format.write_array_header_1_0(q,{"descr":"<f4","fortran_order":False,"shape":(3,)})
        contents["native_stitch_ratios.npy"]=q.getvalue()+b"\x00"*4
    if kind=="extra_array":
        q=io.BytesIO()
        np.save(q,np.zeros(2,dtype="f4"),allow_pickle=False)
        contents["other_safe_array.npy"]=q.getvalue()
    raw=io.BytesIO()
    with zipfile.ZipFile(raw,"w") as z:
        for k,v in contents.items():
            z.writestr(k,v)
        if kind=="dup_member":
            with pytest.warns(UserWarning,match="Duplicate name"):
                z.writestr("native_stitch_ratios.npy",contents["native_stitch_ratios.npy"])
    if kind!="extra_array":
        def no_decode(*a,**kw):
            raise AssertionError("Malformed headers must not reach NumPy's allocation path")
        monkeypatch.setattr(ni.np,"load",no_decode)
    with pytest.raises(ValueError,match="Special stitch|special stitch"):
        ni._read_verified_npz(raw.getvalue())


@pytest.mark.parametrize("kind",["original_vertices","original_faces","body_samples",
                                 "too_many_stitches","too_many_attachments","frame_budget","external_baseline"])
def test_curated_budgets_refused_before_any_solver(kind):
    c,a,_,_=fixture()
    if kind=="original_vertices":
        a["cloth_11_rest"]=np.zeros((ni.MAX_VERTICES+1,3),dtype="f4")
    if kind=="original_faces":
        a["cloth_11_faces"]=np.zeros((ni.MAX_FACES+1,3),dtype="i8")
    if kind=="body_samples":
        c["num_frames"]=ni.MAX_FRAMES
        for cloth in c["cloths"]:
            stem=f"cloth_{cloth['index']}_"
            for k in ("inv_world","frames"):
                q=a[stem+k]
                a[stem+k]=np.broadcast_to(q[:1],(ni.MAX_FRAMES,*q.shape[1:]))
        a["body_frames"]=np.broadcast_to(np.zeros((1,1,3),"f4"),(ni.MAX_FRAMES,ni.MAX_BODY_VERTICES,3))
    if kind=="too_many_stitches":
        a[ni.ARRAYS[0]]=np.zeros((ni.MAX_STITCH_ROWS+1,3),dtype="i8")
    if kind=="too_many_attachments":
        a[ni.ARRAYS[2]]=np.zeros(ni.MAX_ATTACHMENT_ROWS+1,dtype="i8")
    if kind=="frame_budget":
        c["solver"]["substeps"]=ni.MAX_SUBSTEPS+1
    if kind=="external_baseline":
        c["fixed_baseline_sha256"]="a"*64
    with pytest.raises(ValueError,match="budget|bounded finite|fixed baselines"):
        ni.parse_native_attachment(c,a,allow=True)


@pytest.mark.parametrize("failing",["first_norm","difference","second_norm"])
def test_finite_body_vertices_cannot_hide_an_invalid_fp32_basis(failing):
    torch=pytest.importorskip("torch")
    pts={"first_norm":[[0.,0.,0.],[1e20,0.,0.],[0.,.01,0.]],
         "difference":[[-2e38,0.,0.],[2e38,0.,0.],[-2e38,.01,0.]],
         "second_norm":[[0.,0.,0.],[.01,0.,0.],[0.,1e20,0.]]}[failing]
    points=torch.tensor(pts,dtype=torch.float32,device="cpu")
    assert bool(torch.isfinite(points).all())
    def never_call(*args):
        raise AssertionError("An invalid FP32 frame must be rejected before the upstream evaluator")
    b=ni.BoundNativeAttachment(3,torch.tensor([[0,1,2]]),torch.tensor([[1.,0.,0.]]),
                              torch.tensor([[0.,1.,0.]]),never_call)
    with pytest.raises(ValueError,match="Nonfinite FP32"):
        b.targets(points)


@pytest.mark.parametrize("member,count",[("edges",ni.MAX_EDGES+1),("faces",ni.MAX_FACES+1),("rest",ni.MAX_VERTICES+1)])
def test_expanded_topology_exits_before_filter_construction(member,count):
    c,a,_,_=fixture()
    data=ni.parse_native_attachment(c,a,allow=True)
    def never_call(*args):
        raise AssertionError("No sparse contact filter construction on an over-budget topology")
    observed={"edges":[None],"faces":[None],"rest":[None]}
    observed[member]=[None]*count
    oversized=ni.PreparedNativeAttachment(data,count if member=="rest" else 32,data.indices,data.attachment_ids)
    fake=SimpleNamespace(model=SimpleNamespace(**observed),config=SimpleNamespace(filter_rings=2))
    with pytest.raises(ValueError,match="topology/filter budget"):
        oversized.bind(fake,None,stitch_filter_keys=never_call,attachment_targets=never_call)


def test_windows_pc2_case_alias_and_device_names(tmp_path):
    seen=set()
    assert runner._validate_output_pc2_name("Hem.pc2",tmp_path,seen)=="Hem.pc2"
    with pytest.raises(ValueError,match="Duplicate"):
        runner._validate_output_pc2_name("HEM.pc2",tmp_path,seen)
    for bad in ("cOn.pc2","NUL.mesh.pc2","AUX.pc2","LPT9.pc2","COM1.local.pc2","status.pc2\n"):
        with pytest.raises(ValueError,match="output_pc2"):
            runner._validate_output_pc2_name(bad,tmp_path,seen)
    assert runner._validate_output_pc2_name("hem_2.pc2",tmp_path,seen)=="hem_2.pc2"


def test_legacy_published_per_cage_receipt_before_any_cache(tmp_path,monkeypatch):
    p,c,a=pack(tmp_path,special=False)
    w=tmp_path/"unused_weights"
    w.write_bytes(b"Mock test input: never loaded by real Torch")
    out=tmp_path/"Native"
    calls=[]
    def fake_neural(cfg,body,body_faces,cloths,softs,nc,nt,*args,**kwargs):
        calls.append("solve")
        assert kwargs["normalization"].effective=="per_cage" and len(softs)==0
        return np.zeros((len(body),nc+nt,3),dtype="f4"),{}
    def cache(*a,**kw):
        raise AssertionError("A refused per-cage receipt produced a PC2 export attempt")
    def rejected():
        calls.append("receipt")
        raise ValueError("No verified native iterations")
    monkeypatch.setattr(runner,"_run_neural_solve",fake_neural)
    monkeypatch.setattr(runner,"write_pc2",cache)
    with pytest.raises(ValueError,match="No verified native iterations"):
        runner.run_job_dir(p,out,w,experimental_cpu_checkout=tmp_path,resident_backend=object(),
                           execution_receipt=rejected)
    assert calls==["solve","receipt"]
    assert not (out/"done.flag").exists() and not any(out.glob("*.pc2"))


def test_special_runner_stops_before_mesh_on_absent_manifest_member(tmp_path,monkeypatch):
    p,_,_=pack(tmp_path)
    m=json.loads((p/"manifest.json").read_text())
    m["files"]=[]
    (p/"manifest.json").write_text(json.dumps(m),encoding="utf-8")
    def untouched(*a,**kw):
        raise AssertionError("No mesh path should be reached before a special job is bound")
    monkeypatch.setattr(runner,"_prepare_job_meshes",untouched)
    out=tmp_path/"Outbox"
    with pytest.raises(ValueError,match="only job.npz"):
        runner.run_job_dir(p,out,experimental_cpu_checkout=tmp_path,experimental_native_stitch_attachments=True)
    assert not any(out.glob("*.pc2")) and not (out/"done.flag").exists()


@pytest.mark.skipif(os.name!="nt",reason="Windows UNC path")
def test_special_rejects_unc_before_resolving_the_path(monkeypatch,tmp_path):
    def no_resolution(*a,**kw):
        raise AssertionError("Special flags must reject a UNC path before any filesystem resolution")
    monkeypatch.setattr(Path,"resolve",no_resolution)
    remote=Path(chr(92)*2+"unreachable.invalid"+chr(92)+"sealed"+chr(92)+JOB)
    with pytest.raises(ValueError,match="local drive"):
        ni.load_verified_special_job(remote)
    with pytest.raises(ValueError,match="local inbox/outbox"):
        runner.run_job_dir(remote,tmp_path/"dst",experimental_cpu_checkout=tmp_path,
                           experimental_native_stitch_attachments=True)

