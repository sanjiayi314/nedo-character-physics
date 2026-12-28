# SPDX-License-Identifier: Apache-2.0
"""Exercise the ordinary manual Blender operator using mocked bpy and no solver."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import struct
import sys
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np
import pytest

from test_blender_amd_opencl_client import modules  # only the mocked bpy import fixture


class Values(list):
    def foreach_get(self, key, values):
        seq = []
        for x in self:
            datum = getattr(x, key)
            seq.extend(datum if isinstance(datum, tuple) else (datum,))
        for i, x in enumerate(seq):
            values[i] = x


class Modifiers(list):
    def get(self, name):
        return next((m for m in self if m.name == name), None)

    def new(self, name, kind):
        m = NS(name=name, type=kind, invert_vertex_group=False)
        self.append(m)
        return m


class Scene(dict):
    def as_pointer(self):
        return id(self)


def obj(name, *, masked=False):
    verts = Values([NS(index=i,co=(float(i&1),float((i>>1)&1),float((i>>2)&1)),
                       groups=[NS(group=i//4,weight=1.)] if masked else []) for i in range(8)])
    faces = ((0,1,2),(2,1,3))
    mesh = NS(name=name+"-mesh",vertices=verts,
              edges=Values([NS(vertices=x) for x in ((0,1),(1,2),(0,2),(1,3),(2,3))]),
              polygons=Values([NS(loop_start=k*3,loop_total=3) for k in range(2)]),
              loops=Values([NS(vertex_index=i) for f in faces for i in f]))
    return NS(name=name,type="MESH",data=mesh,vertex_groups={"L":NS(index=0),"R":NS(index=1)} if masked else {},
              mode="OBJECT",as_pointer=lambda:id(mesh),
              modifiers=Modifiers([NS(name="rig",type="ARMATURE",show_viewport=True,show_render=True)]))


def jwrite(path, obj):
    path.write_text(json.dumps(obj,sort_keys=True),encoding="utf8")


def md(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def manifest(directory, jid, names):
    m = {"job_id":jid,"version":1,
         "files":[{"name":f,"size":(directory/f).stat().st_size,"sha256":md(directory/f)} for f in names]}
    jwrite(directory/"manifest.json",m)
    return m


@pytest.fixture
def completed(modules, monkeypatch, tmp_path):
    client, ops, _, _ = modules
    rebind = ops.amd_rebind
    importer = importlib.import_module(ops.__package__ + ".importer")
    profile = tmp_path/"private-profile"
    profile.mkdir()
    monkeypatch.setattr(rebind,"_store",lambda create: profile)
    monkeypatch.setattr(rebind,"_dpapi",lambda value, protect: b"mock-user-profile:"+value if protect else value.removeprefix(b"mock-user-profile:"))
    monkeypatch.setattr(importer,"bpy",NS(data=NS(filepath=""),path=NS(abspath=lambda raw:raw)))
    monkeypatch.setattr(importer,"_move_modifier_to_index",lambda _ctx,o,name,i:o.modifiers.insert(i,o.modifiers.pop(o.modifiers.index(o.modifiers.get(name)))))

    jid = "a"*32
    src, out = [tmp_path/"work"/x/jid for x in ("inbox","outbox")]
    cache = tmp_path/"cache"
    for dir in (src,out,cache):dir.mkdir(parents=True)
    c, t, a, b = obj("panel"),obj("body-target",masked=True),obj("left"),obj("right")
    s = NS(execution_mode="LOCAL_SOLVE",active_job_id=jid,is_running=True,progress=.25,
           status_text="Starting", last_report_json="", frame_start=3,frame_end=6, cache_dir=str(cache),soft_cache_influence=.375,
           cloth_items=[NS(obj=c,pin_vgroup="")],
           soft_items=[NS(cage_obj=a,target_body_obj=t,pin_vgroup="",target_vgroup="L"),
                       NS(cage_obj=b,target_body_obj=t,pin_vgroup="",target_vgroup="R")])
    scene = Scene()
    scene.name, scene.objects, scene.nedo_settings = "Neutral", {x.name:x for x in (c,t,a,b)},s
    scene.render,scene.frame_start,scene.frame_end = NS(fps=30,fps_base=1.),3,6
    context = NS(scene=scene,view_layer=mock.Mock())
    monkeypatch.setattr(ops.bpy,"context",context)
    monkeypatch.setattr(ops.bpy.data.scenes,"get",lambda _:scene)
    prefs = NS(local_device="AMD_OPENCL", amd_opencl_enabled=True,
               amd_opencl_experimental_normalization=False)
    monkeypatch.setattr(ops,"get_addon_preferences",lambda _:prefs)
    cfg = {"job_id":jid,"schema_version":1,"frame_start":3,"frame_end":6,"fps":30.,"num_frames":4,
           "solver":{"normalization_mode":"per_cage"},
           "cloths":[{"index":0,"name":"panel","pin_vgroup":"","num_vertices":8,"output_pc2":"cloth_0.pc2"}],
           "softs":[{"index":i,"cage_name":n,"target_body_name":t.name,"pin_vgroup":"","target_vgroup":g,
                     "num_cage_vertices":8,"num_target_vertices":8,"output_pc2":f"soft_{i}_body.pc2"}
                    for i,(n,g) in enumerate([("left","L"),("right","R")])]}
    np.savez_compressed(src/"job.npz",config_json=np.frombuffer(json.dumps(cfg).encode("utf8"),dtype=np.uint8))
    manifest(src,jid,["job.npz"])
    (src/"ready.flag").write_text(jid)
    pending = ops._seal_amd_live_binding(context,s,src,out,
                                        rebind.scene_targets(scene,s),ops._amd_consent_state(context,s))
    job = client.OpenCLJob(jid,"c"*64,"d"*64,"e"*64,src)
    receipt = {"schema":client.SCHEMA,"job_id":jid,"backend":client.BACKEND,"status":"complete","launch_nonce":job.nonce,
               "config_sha256":job.config_sha256,"code_manifest_sha256":job.code_manifest_sha256,"device_name":client.DEVICE_NAME,
               "gpu_verified":True,"fallback":False,"ready_to_solve":True,"resident_dispatched":True,"normalization_mode":"per_cage"}
    jwrite(out/client.RECEIPT_FILENAME,receipt)
    jwrite(out/"status.json",{"job_id":jid,"state":"done","stage":"done","progress":1.})
    (out/"done.flag").write_text(jid)
    jwrite(out/"run_identity.json",{"mode":"amd_opencl_native","input_sha256":md(src/"job.npz"),"solver":cfg["solver"]})
    jwrite(out/"metrics.json",{"job_id":jid,"frame_start":3,"num_frames":4,"combined_soft_targets":{}})
    leaves = ("cloth_0.pc2","soft_0_body.pc2","soft_1_body.pc2")
    for i, name in enumerate(leaves):
        (out/name).write_bytes(struct.pack("<12siiffi",b"POINTCACHE2\0",1,8,0.,1.,4)+struct.pack("<96f",*(i+j/100 for j in range(96))))
    m = manifest(out,jid,[*leaves,client.RECEIPT_FILENAME,"run_identity.json","metrics.json"])

    def ordinary_auto_attach(_context, _s, where, *, expected_manifest_sha256, expected_cache_root):
        assert where == out and expected_manifest_sha256 == md(out/"manifest.json") and expected_cache_root == cache
        return importer.import_job_result(_context, _s, where, expected_manifest_sha256=expected_manifest_sha256,
                                          expected_cache_root=expected_cache_root)

    monkeypatch.setattr(ops,"import_job_result",ordinary_auto_attach)
    proc=mock.Mock();proc.poll.return_value=0
    w=ops._WATCHER
    w.scene_name,w.job_id,w.opencl_job,w.bridge_proc,w.outbox_job_dir,w.amd_rebind_pending = scene.name,jid,job,proc,out,pending
    w.event_queue.put({"kind":"done","job_id":jid,"outbox_dir":str(out),"backend":client.BACKEND,"opencl_manifest":m,
                       "opencl_manifest_sha256":md(out/"manifest.json")})
    assert ops._poll_watcher_timer() is None
    report=json.loads(s.last_report_json)
    assert report["ok"] is True and report["manual_amd_rebind_ready"] is True and rebind.scene_claim(scene,jid)
    for k in ("spawn_opencl_subprocess","begin_opencl_probe","import_job_result"):
        monkeypatch.setattr(ops,k,mock.Mock(side_effect=AssertionError("manual rebind may not launch, probe or use arbitrary import")))
    return NS(client=client,ops=ops,rebind=rebind,sc=scene,s=s,context=context,job=job,src=src,out=out,cache=cache/jid,
              profile=profile,c=c,t=t,receipt=receipt,prefs=prefs,importer=importer)


def invoke(d, *, explicit="", verified=False):
    op=d.ops.NEDO_OT_import_result()
    op.job_dir=explicit
    op.verified_amd_rebind=verified
    op.report=mock.Mock()
    return op.execute(d.context), json.loads(d.s.last_report_json)


def test_actual_import_entry_restores_only_removed_slot_in_original_order(completed):
    d=completed
    names=lambda o:[m.name for m in o.modifiers]
    original=names(d.t)
    retained=d.t.modifiers.get("NeDO_SoftBody_1_Cache")
    removed=d.t.modifiers.get("NeDO_SoftBody_Cache")
    d.t.modifiers.remove(removed)
    d.s.cache_dir=r"X:\does-not-control-a-signed-job"
    d.s.soft_cache_influence=.875
    d.prefs.local_device="AUTO"
    d.prefs.amd_opencl_enabled=False
    d.s.normalization_mode="UNIFIED" # current preference cannot change this already signed output
    result, report=invoke(d, verified=True)
    assert result=={"FINISHED"} and report["manual_amd_rebind"] is True and report["job_id"]==d.job.job_id
    assert report["worker_started"] is False and report["newly_bound_caches"]==1 and report["verified_cache_count"]==3
    assert report["normalization_mode"]=="per_cage"
    assert names(d.t)==original and retained is d.t.modifiers.get(retained.name)
    restored = d.t.modifiers.get(removed.name)
    assert Path(restored.filepath)==d.cache/"soft_0_body.pc2"
    assert restored.factor==retained.factor==.375
    assert restored.show_viewport and restored.show_render and not restored.invert_vertex_group
    assert invoke(d, verified=True)[1]["newly_bound_caches"]==0


@pytest.mark.parametrize("kind", ["missing_ticket","forged_ticket","explicit","deleted_cache","changed_cache","changed_input",
                                  "changed_manifest","changed_nonce","changed_done","cancel","changed_scene","same_count_topology",
                                  "same_count_rest_order","changed_weight","changed_clock","cache_collision","changed_cache_time",
                                  "changed_cache_factor","changed_cache_visibility","changed_cache_invert"])
def test_manual_entry_refuses_untrusted_or_mutated_inputs(completed, monkeypatch, kind):
    d=completed
    locator=d.rebind.scene_claim(d.sc,d.job.job_id)
    explicit=""
    if kind=="missing_ticket":
        del d.sc[d.rebind.SCENE_KEY]
        monkeypatch.setattr(d.ops,"get_addon_preferences",lambda _:NS(local_device="AMD_OPENCL"))
    elif kind=="forged_ticket":
        bad=d.profile/(locator+".json")
        envelope=json.loads(bad.read_text())
        envelope["payload"]["work"]=r"D:\arbitrary-source"
        jwrite(bad,envelope)
        monkeypatch.setattr(d.rebind,"_result",mock.Mock(side_effect=AssertionError("inadmissible path read")))
    elif kind=="explicit":
        explicit=r"D:\arbitrary-outbox"
        monkeypatch.setattr(d.ops.bpy.path,"abspath",mock.Mock(side_effect=AssertionError("cannot even resolve an explicit AMD folder")))
    elif kind=="deleted_cache":
        (d.cache/"cloth_0.pc2").unlink()
    elif kind=="changed_cache":
        f=d.cache/"cloth_0.pc2";f.write_bytes(f.read_bytes()[:-1]+b"x")
    elif kind=="changed_input":
        f=d.src/"job.npz";f.write_bytes(f.read_bytes()+b"x")
    elif kind=="changed_manifest":
        f=d.out/"manifest.json";f.write_bytes(f.read_bytes()+b" ")
    elif kind=="changed_nonce":
        jwrite(d.out/d.client.RECEIPT_FILENAME,d.receipt|{"launch_nonce":"0"*64})
    elif kind=="changed_done":
        (d.out/"done.flag").write_text("f"*32)
    elif kind=="cancel":
        (d.src/"cancel.flag").touch()
    elif kind=="changed_scene":
        d.sc.name="Another Scene"
    elif kind=="same_count_topology":
        d.c.data.loops[1].vertex_index=3
    elif kind=="same_count_rest_order":
        v=d.c.data.vertices
        v[0].co,v[1].co=v[1].co,v[0].co
    elif kind=="changed_weight":
        d.t.data.vertices[0].groups[0].weight=.9
    elif kind=="changed_clock":
        d.sc.render.fps=25
    elif kind=="cache_collision":
        d.t.modifiers.new("NeDO_Different_Cache","MESH_CACHE")
    elif kind=="changed_cache_time":
        d.t.modifiers.get("NeDO_SoftBody_1_Cache").frame_start=99
    elif kind=="changed_cache_factor":
        d.t.modifiers.get("NeDO_SoftBody_1_Cache").factor=.75
    elif kind=="changed_cache_visibility":
        d.t.modifiers.get("NeDO_SoftBody_1_Cache").show_viewport=False
    elif kind=="changed_cache_invert":
        d.t.modifiers.get("NeDO_SoftBody_1_Cache").invert_vertex_group=True
    before=[list(d.c.modifiers),list(d.t.modifiers)]
    code, report=invoke(d,explicit=explicit)
    assert code=={"CANCELLED"} and report["ok"] is False and report["bound_caches"]==0
    assert before==[list(d.c.modifiers),list(d.t.modifiers)]


def test_current_scene_cache_path_is_never_resolved_or_opened(completed, monkeypatch):
    d = completed
    remote = Path(r"\\untrusted.invalid\work\cache.pc2")
    d.t.modifiers.get("NeDO_SoftBody_1_Cache").filepath = str(remote)
    original_resolve, original_open, original_stat = Path.resolve, Path.open, Path.stat

    def forbid_this_path(fn):
        def check(p, *args, **kwargs):
            if p == remote:
                pytest.fail("Editable Blender filepath must not be resolved, read, or stat'ed")
            return fn(p, *args, **kwargs)
        return check

    monkeypatch.setattr(Path, "resolve", forbid_this_path(original_resolve))
    monkeypatch.setattr(Path, "open", forbid_this_path(original_open))
    monkeypatch.setattr(Path, "stat", forbid_this_path(original_stat))
    result, report = invoke(d)
    assert result == {"CANCELLED"} and "existing AMD cache binding was changed" in report["error"]


@pytest.mark.parametrize("leaf", ["status.json", "done.flag", "amd_opencl_receipt.json"])
def test_reparse_worker_sidecar_rejected_before_open_or_legacy_lookup(completed, monkeypatch, leaf):
    d = completed
    control = d.out / leaf
    original_lstat, original_open = Path.lstat, Path.open
    row = original_lstat(control)

    def reparse(p, *args, **kwargs):
        if p == control:
            return NS(st_mode=row.st_mode, st_nlink=1, st_file_attributes=d.rebind.REPARSE)
        return original_lstat(p, *args, **kwargs)

    def checked_open(p, *args, **kwargs):
        if p == control:
            pytest.fail("Untrusted worker control file was opened")
        return original_open(p, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", reparse)
    monkeypatch.setattr(Path, "open", checked_open)
    helper = mock.Mock(side_effect=AssertionError("Do not call the native helper with an unvalidated file"))
    monkeypatch.setattr(d.rebind.native, "verified_opencl_terminal", helper)
    result, report = invoke(d)
    assert result == {"CANCELLED"} and "redirected" in report["error"]
    helper.assert_not_called()


@pytest.mark.parametrize("leaf,size", [("done.flag",129),("status.json",(256 << 10)+1)])
def test_oversize_terminal_sidecar_rejected_before_native_lookup(completed, monkeypatch, leaf, size):
    d = completed
    (d.out/leaf).write_bytes(b"x"*size)
    helper = mock.Mock(side_effect=AssertionError("The native helper should never read the oversized control"))
    monkeypatch.setattr(d.rebind.native, "verified_opencl_terminal", helper)
    result, report = invoke(d)
    assert result == {"CANCELLED"} and "too large" in report["error"]
    helper.assert_not_called()


def test_linked_dir_refused_before_any_child_stat(completed, monkeypatch):
    d = completed
    unsafe = d.out.parent.parent
    genuine_lstat = Path.lstat
    row = genuine_lstat(unsafe)

    def guarded(p, *args, **kwargs):
        if p == unsafe:
            return NS(st_mode=row.st_mode, st_file_attributes=d.rebind.REPARSE)
        if p.is_relative_to(unsafe):
            pytest.fail("Must reject the redirected ancestor before even probing its children")
        return genuine_lstat(p, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", guarded)
    result, report = invoke(d)
    assert result == {"CANCELLED"} and "original local directory" in report["error"]


def test_hardlinked_artifact_rejected_without_reading_payload(completed, monkeypatch):
    d = completed
    control = d.cache/"soft_0_body.pc2"
    genuine_lstat = Path.lstat
    row = genuine_lstat(control)

    def hardlink(p, *args, **kwargs):
        if p == control:
            return NS(st_mode=row.st_mode, st_nlink=2, st_file_attributes=0)
        return genuine_lstat(p, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", hardlink)
    result, report = invoke(d)
    assert result == {"CANCELLED"} and "multiply linked" in report["error"]


def test_live_pc2_header_drift_fails_before_staging_even_with_consistent_manifest(completed):
    d = completed
    path = d.out/"cloth_0.pc2"
    bytes_ = bytearray(path.read_bytes())
    struct.pack_into("<f", bytes_, 24, 2.0)   # not the frozen sample-rate ABI
    path.write_bytes(bytes_)
    m = json.loads((d.out/"manifest.json").read_bytes())
    manifest(d.out,d.job.job_id,[r["name"] for r in m["files"]])
    s = d.rebind.capture_submission(d.rebind.scene_targets(d.sc,d.s),d.src)
    s["cache_root"] = str(d.cache.parent)
    with pytest.raises(ValueError, match="PC2 indices or timeline"):
        d.rebind.validate_live_completion(d.job,d.out,s,md(d.out/"manifest.json"))
    assert not list(d.cache.parent.glob(".staging_*"))


def test_sealed_live_import_never_overwrites_preexisting_job_cache(completed):
    d = completed
    before = {p.name:md(p) for p in d.cache.iterdir()}
    with pytest.raises(ValueError, match="fresh per-job cache directory"):
        d.importer.import_job_result(d.context,d.s,d.out,expected_manifest_sha256=md(d.out/"manifest.json"),
                                     expected_cache_root=d.cache.parent)
    assert before == {p.name:md(p) for p in d.cache.iterdir()}
    assert not list(d.cache.parent.glob(".staging_*"))


def test_unc_cache_root_refused_before_adding_or_probing_root(completed, monkeypatch):
    d = completed
    d.s.cache_dir = r"\\untrusted.invalid\share\cache"
    touched = mock.Mock(side_effect=AssertionError("Untrusted location must not be probed"))
    monkeypatch.setattr(Path, "lstat", touched)
    with pytest.raises(ValueError, match="original local directory"):
        d.rebind.lock_cache_root(d.s,d.out)
    touched.assert_not_called()


@pytest.mark.parametrize(("execution_mode", "local_device"), [
    ("GPUDOCK_DIRECT", "AMD_OPENCL"),
    ("FOLDER_SYNC", "AMD_OPENCL"),
    ("LOCAL_SOLVE", "CUDA"),
])
def test_non_amd_modes_allow_explicit_ordinary_outbox_with_residual_amd_claim(
    completed, monkeypatch, tmp_path, execution_mode, local_device,
):
    d = completed
    assert d.rebind.scene_claim(d.sc, d.s.active_job_id) is not None
    external = tmp_path / "external" / "outbox" / "ordinary_job_01"
    external.mkdir(parents=True)
    jwrite(external / "run_identity.json", {"mode": "cuda_hybrid"})
    jwrite(external / "status.json", {"job_id": "ordinary_job_01", "state": "done", "progress": 1.0})

    d.s.execution_mode = execution_mode
    d.prefs.local_device = local_device
    monkeypatch.setattr(d.ops.bpy.path, "abspath", lambda raw: raw)
    ordinary_import = mock.Mock(return_value=["panel"])
    monkeypatch.setattr(d.ops, "import_job_result", ordinary_import)
    monkeypatch.setattr(d.importer, "refresh_visual_followers", mock.Mock(return_value={}))

    result, report = invoke(d, explicit=str(external))
    assert result == {"FINISHED"}
    assert report["ok"] is True
    assert report["outbox_dir"] == str(external.resolve())
    assert report["attached"] == ["panel"]
    ordinary_import.assert_called_once_with(d.context, d.s, external.resolve())


@pytest.mark.parametrize(("execution_mode", "local_device"), [
    ("GPUDOCK_DIRECT", "AMD_OPENCL"),
    ("FOLDER_SYNC", "AMD_OPENCL"),
    ("LOCAL_SOLVE", "CUDA"),
])
@pytest.mark.parametrize("marker_kind", ["scene_claim", "receipt", "run_identity", "status_checkpoint"])
def test_non_amd_modes_still_reject_amd_outbox_via_ordinary_guard(
    completed, monkeypatch, tmp_path, execution_mode, local_device, marker_kind,
):
    d = completed
    if marker_kind == "scene_claim":
        amd_outbox = tmp_path / "external" / "outbox" / d.job.job_id
        amd_outbox.mkdir(parents=True)
    else:
        amd_outbox = tmp_path / "external" / "outbox" / f"other_{marker_kind}"
        amd_outbox.mkdir(parents=True)
        if marker_kind == "receipt":
            (amd_outbox / d.client.RECEIPT_FILENAME).write_text("{}", encoding="utf-8")
        elif marker_kind == "run_identity":
            jwrite(amd_outbox / "run_identity.json", {"mode": "amd_opencl_native"})
        elif marker_kind == "status_checkpoint":
            jwrite(amd_outbox / "status.json", {"checkpoint": {"schema": "nedo-amd-opencl-checkpoint-1"}})

    d.s.execution_mode = execution_mode
    d.prefs.local_device = local_device
    monkeypatch.setattr(d.ops.bpy.path, "abspath", lambda raw: raw)
    ordinary_import = mock.Mock(side_effect=AssertionError("AMD outbox must not reach ordinary import"))
    monkeypatch.setattr(d.ops, "import_job_result", ordinary_import)

    result, report = invoke(d, explicit=str(amd_outbox))
    assert result == {"CANCELLED"}
    assert report["ok"] is False
    assert "AMD cache folders cannot self-authorize" in report["error"]
    ordinary_import.assert_not_called()


@pytest.mark.parametrize("ui_mode", ["EXPRESS", "PRO"])
@pytest.mark.parametrize(("execution_mode", "local_device", "expect_rebind_btn"), [
    ("LOCAL_SOLVE", "AMD_OPENCL", True),
    ("LOCAL_SOLVE", "CUDA", False),
    ("LOCAL_SOLVE", "AUTO", False),
    ("LOCAL_SOLVE", "CPU", False),
    ("GPUDOCK_DIRECT", "AMD_OPENCL", False),
    ("FOLDER_SYNC", "AMD_OPENCL", False),
])
def test_ui_import_button_label_tracks_active_amd_mode_only(
    completed, monkeypatch, ui_mode, execution_mode, local_device, expect_rebind_btn,
):
    d = completed
    ui = importlib.import_module(d.ops.__package__ + ".ui")
    monkeypatch.setattr(ui, "tr", lambda _ctx, key: key)
    monkeypatch.setattr(ui, "get_addon_preferences", lambda _ctx: d.prefs)
    monkeypatch.setattr(ui, "opencl_status", lambda _prefs: NS(state="ready", ready=True, message="ok"))
    monkeypatch.setattr(ui, "_draw_helper_visibility_row", lambda *_a, **_k: None)
    monkeypatch.setattr(ui, "_draw_live_preview_controls", lambda *_a, **_k: None)
    monkeypatch.setattr(ui, "_draw_cloth_proxy_tools", lambda *_a, **_k: None)
    monkeypatch.setattr(ui, "_draw_cloth_triage", lambda *_a, **_k: None)
    monkeypatch.setattr(ui, "_draw_preflight_issues", lambda *_a, **_k: None)
    monkeypatch.setattr(ui, "_draw_wrapped_label", lambda *_a, **_k: None)

    class FakeLayout:
        def __init__(self, ops_log=None):
            self.ops_log = ops_log if ops_log is not None else []
            self.enabled = True
            self.scale_x = 1.0
            self.scale_y = 1.0

        def box(self):
            return FakeLayout(self.ops_log)

        def row(self, **_kw):
            return FakeLayout(self.ops_log)

        def column(self, **_kw):
            return FakeLayout(self.ops_log)

        def label(self, **_kw):
            return None

        def prop(self, *_a, **_kw):
            return None

        def prop_search(self, *_a, **_kw):
            return None

        def separator(self, **_kw):
            return None

        def template_list(self, *_a, **_kw):
            return None

        def operator(self, name, **kw):
            self.ops_log.append((name, kw.get("text", "")))
            return NS()

    d.prefs.local_device = local_device
    ui_settings = NS(
        ui_mode=ui_mode,
        ui_language="EN",
        execution_mode=execution_mode,
        active_job_id=d.job.job_id,
        is_running=False,
        progress=0.0,
        status_text="",
        last_preflight_summary="",
        last_preflight_ok=True,
        last_preflight_issues_json="",
        gpudock_status_text="",
        local_status_text="",
        local_env_ready=False,
        body_object=None,
        proxy_collider=None,
        proxy_collider_scope="FULL",
        auto_cage_region="BUST",
        soft_items=[],
        soft_active_index=-1,
        cloth_items=[],
        cloth_active_index=-1,
        cross_stitch_items=[],
        cross_stitch_active_index=-1,
        show_advanced_solver=False,
        show_advanced_setup=False,
        show_advanced_items=False,
        show_status_details=False,
        draft_mode=False,
        deep_preflight=False,
        soft_cache_influence=1.0,
    )
    scene = Scene(d.sc)
    scene.nedo_settings = ui_settings
    ctx = NS(scene=scene)

    layout = FakeLayout()
    panel = ui.NEDO_PT_main()
    panel.layout = layout
    panel.draw(ctx)

    import_calls = [text for op_name, text in layout.ops_log if op_name == "nedo.import_result"]
    assert import_calls == (["btn_rebind_amd"] if expect_rebind_btn else ["btn_import", "btn_rebind_amd"])


@pytest.mark.skipif(sys.platform != "win32", reason="Windows user-scope DPAPI")
def test_windows_dpapi_memory_roundtrip_never_reads_or_writes_profile(modules):
    _,ops,_,_=modules
    r=ops.amd_rebind
    raw=os.urandom(32)
    wrapped=r._dpapi(raw,True)
    assert len(wrapped)>len(raw) and raw not in wrapped and r._dpapi(wrapped,False)==raw
    with pytest.raises(ValueError):
        r._dpapi(wrapped[:-1]+bytes([wrapped[-1]^1]),False)



def test_auto_import_does_not_implicitly_rebind_but_explicit_verified_does(completed, monkeypatch):
    d=completed
    d.prefs.local_device="AUTO"
    ordinary=mock.Mock(side_effect=ValueError("ordinary import route"))
    auth=mock.Mock(side_effect=AssertionError("ordinary AUTO must never authenticate AMD"))
    monkeypatch.setattr(d.ops, "_require_ordinary_outbox", ordinary)
    monkeypatch.setattr(d.ops.amd_rebind, "authenticate_rebind", auth)
    result,report=invoke(d,explicit=str(d.cache))
    assert result=={"CANCELLED"} and ordinary.called and not auth.called
    assert d.ops.amd_rebind.use_verified_rebind("LOCAL_SOLVE","AUTO")==False
    assert d.ops.amd_rebind.use_verified_rebind("LOCAL_SOLVE","AUTO",verified_request=True)==True


@pytest.mark.parametrize("forged_size", [100, 4 << 20])
def test_capture_submission_rejects_forged_file_size_deflate_bomb_under_memory_cap(
    completed, tmp_path, forged_size
):
    import tracemalloc
    import zipfile

    d = completed
    jid = "b" * 32
    inbox = tmp_path / "bomb_work" / "inbox" / jid
    inbox.mkdir(parents=True)
    job_npz = inbox / "job.npz"
    with zipfile.ZipFile(job_npz, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr("config_json.npy", b"\x00" * (12 * 1024 * 1024))
    raw = bytearray(job_npz.read_bytes())
    struct.pack_into("<I", raw, raw.find(b"PK\x03\x04") + 22, forged_size)
    struct.pack_into("<I", raw, raw.find(b"PK\x01\x02") + 24, forged_size)
    job_npz.write_bytes(raw)
    manifest(inbox, jid, ["job.npz"])
    (inbox / "ready.flag").write_text(jid, encoding="ascii")
    snapshot = d.rebind.scene_targets(d.sc, d.s)

    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="exceed|declared|magic|Invalid"):
            d.rebind.capture_submission(snapshot, inbox)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < d.rebind.MAX_JSON + (2 << 20), f"Peak memory too high: {peak} bytes"


def test_job_config_supports_stored_and_deflated_and_rejects_forged_zip_variants(completed, tmp_path):
    import zipfile

    rebind = completed.rebind
    payload = {"job_id": "c" * 32, "schema_version": 1, "num_frames": 4}
    arr = np.frombuffer(json.dumps(payload).encode("utf-8"), dtype=np.uint8)

    # Valid ZIP_STORED and ZIP_DEFLATED archives must both succeed.
    stored = tmp_path / "stored.npz"
    np.savez(stored, config_json=arr)
    assert rebind._job_config(stored) == payload

    deflated = tmp_path / "deflated.npz"
    np.savez_compressed(deflated, config_json=arr)
    assert rebind._job_config(deflated) == payload

    # Local vs central directory file_size mismatch must be rejected.
    mismatch = tmp_path / "mismatch.npz"
    with zipfile.ZipFile(mismatch, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        import io
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        zf.writestr("config_json.npy", buf.getvalue())
    raw = bytearray(mismatch.read_bytes())
    struct.pack_into("<I", raw, raw.find(b"PK\x01\x02") + 24, 10)
    mismatch.write_bytes(raw)
    with pytest.raises(ValueError):
        rebind._job_config(mismatch)

    # Encrypted member flag must be rejected.
    encrypted = tmp_path / "encrypted.npz"
    raw_enc = bytearray(deflated.read_bytes())
    lh = raw_enc.find(b"PK\x03\x04")
    cd = raw_enc.find(b"PK\x01\x02")
    raw_enc[lh + 6] |= 1
    raw_enc[cd + 8] |= 1
    encrypted.write_bytes(raw_enc)
    with pytest.raises(ValueError):
        rebind._job_config(encrypted)

    # Unsupported compression method (BZIP2) must be rejected.
    bzip_npz = tmp_path / "bzip.npz"
    with zipfile.ZipFile(bzip_npz, "w", compression=zipfile.ZIP_BZIP2) as zf:
        import io
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        zf.writestr("config_json.npy", buf.getvalue())
    with pytest.raises(ValueError):
        rebind._job_config(bzip_npz)

