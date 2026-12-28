"""Replay a real, ordinary native OpenCL completion on a reconstructed A scene.

No replayed simulation, fake device receipt/nonce/manifest, or process launch.
A separately executed ordinary OpenCL job supplied by the hardware QA is
verified against its actual command/exit receipt, then exact authored source
NPY members are regenerated on Blender 5.4 before guarded cache attachment.
All copies and the local HMAC/DPAPI completion key are isolated in the new
repository evidence directory/profile. Only the disposable derived PC2 is
tampered in the negative test.
"""
import argparse
import hashlib
import json
import shutil
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"tests")]
import blender_milestone_a_e2e as example
from blender_nedo import amd_opencl_client as native, amd_rebind, importer, operators, properties

p = argparse.ArgumentParser()
p.add_argument("--qa-receipt", type=Path, required=True)
p.add_argument("--case", required=True)
p.add_argument("--recipe", type=Path, required=True,
               help="original Blender Milestone A evidence.json")
p.add_argument("--out", type=Path, required=True)
a = p.parse_args(sys.argv[sys.argv.index("--")+1:])
work=a.out.resolve()
assert work.is_relative_to(ROOT/"m0-results") and not work.exists()
work.mkdir(parents=True)
report={"blender":bpy.app.version_string, "passed":False}
def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
def read(path):
    return json.loads(path.read_text(encoding="utf8"))
try:
    for path in (a.qa_receipt.resolve(), a.recipe.resolve()):
        assert path.is_relative_to(ROOT/"m0-results")
    index=read(a.qa_receipt)
    case=index["cases"][a.case]
    cmd=case["cmd"]
    source=Path(cmd[cmd.index("--job-dir")+1]).resolve()
    out_src=Path(cmd[cmd.index("--outbox-dir")+1]).resolve()
    nonce=cmd[cmd.index("--launch-nonce")+1]
    config_sha=cmd[cmd.index("--expect-config-sha256")+1]
    assert case["exit"] == 0 and "--acceptance-frame-state" not in cmd
    assert source.is_relative_to(ROOT/"m0-results") and out_src.is_relative_to(ROOT/"m0-results")
    assert sha(source/"job.npz") == case["input_sha256"]
    receipt=read(out_src/native.RECEIPT_FILENAME)
    assert sha(out_src/native.RECEIPT_FILENAME)==case["native_receipt_sha256"]
    assert receipt["launch_nonce"]==nonce and receipt["config_sha256"]==config_sha
    assert receipt["gpu_verified"] is True and receipt["fallback"] is False
    assert receipt["code_manifest_sha256"]==index["source_manifest_sha256"]
    assert sha(ROOT/"amd_opencl/runtime/source_manifest.json")==receipt["code_manifest_sha256"]
    job_id=receipt["job_id"]
    original=read(a.recipe)
    assert original["mode"] in {"dirty", "dirty_moving_fold"} and original["K"] > 0
    assert sha(source/"job.npz")==original["jobNpzSha256"]
    binding_case=SimpleNamespace(src=ROOT, mode=original["mode"], preroll_frames=original["K"],
                         substeps=original["substeps"], fixed_transport_id=False,
                         no_cpu=True,replay=None,python=None,config=None)
    (work/"reconstruction").mkdir()
    # Match only the original random transport name suffix at actual
    # proxy construction, so its ownership metadata is naturally sealed.
    from blender_nedo import cloth_proxy
    proxy_suffix=original["config"]["cloths"][0]["name"].rsplit("_Sim_",1)[-1]
    assert len(proxy_suffix)==8
    owner=UUID(proxy_suffix+"a7"*12)
    with patch.object(cloth_proxy,"uuid4",lambda:owner):
        example.fixture(binding_case, work/"reconstruction", report)
    assert report["npyMemberSha256"] == original["npyMemberSha256"], "reconstructed evaluated coordinates or topology differ"
    new=report["config"]
    old=original["config"]
    new["job_id"]=old["job_id"]
    ctx=bpy.context
    st=ctx.scene.nedo_settings
    for nc,oc,slot in zip(new["cloths"],old["cloths"],st.cloth_items,strict=True):
        assert slot.obj.name == nc["name"] == oc["name"]
    assert new==old, "exact reconstructed exported config differs"
    assert bpy.ops.preferences.addon_enable(module="blender_nedo")=={"FINISHED"}
    prefs=properties.get_addon_preferences(ctx)
    assert prefs is not None
    # Configure only the ephemeral test profile; no probe or worker is launched.
    prefs.amd_opencl_enabled=True
    prefs.amd_opencl_experimental_normalization=True
    prefs.amd_opencl_python_path=cmd[0]
    prefs.amd_opencl_config_path=cmd[cmd.index("--config")+1]
    prefs.local_device="AMD_OPENCL"
    st.execution_mode="LOCAL_SOLVE"
    st.normalization_mode=receipt["normalization_mode"].upper()
    st.active_job_id=job_id
    st.is_running=True
    st.cache_dir=str(work/"cache")
    user_config=Path(bpy.utils.user_resource("CONFIG",create=True)).resolve()
    assert user_config.is_relative_to(ROOT/"m0-results"),user_config
    inbox=work/"verified"/"inbox"/job_id
    outbox=work/"verified"/"outbox"/job_id
    shutil.copytree(source,inbox)
    shutil.copytree(out_src,outbox)
    manifest_sha=sha(out_src/"manifest.json")
    assert sha(outbox/"manifest.json")==manifest_sha
    job=native.OpenCLJob(job_id,nonce,config_sha,receipt["code_manifest_sha256"],inbox,
                         receipt["normalization_mode"])
    assert native.verified_opencl_terminal(outbox,job)
    assert native.verified_opencl_manifest(read(outbox/"manifest.json"),outbox,job)
    snapshot=amd_rebind.scene_targets(ctx.scene,st)
    consent=operators._amd_consent_state(ctx,st)
    sealed=operators._seal_amd_live_binding(ctx,st,inbox,outbox,snapshot,consent)
    locked=operators._authorize_amd_live_binding(ctx,ctx.scene,st,job,outbox,manifest_sha,sealed)
    attached=importer.import_job_result(ctx,st,outbox,expected_manifest_sha256=manifest_sha,
                                       expected_cache_root=locked)
    amd_rebind.record_completion(ctx,st,job,outbox,manifest_sha,sealed.submission,child_exit=case["exit"])
    st.is_running=False
    proof=amd_rebind.authenticate_rebind(ctx,st)
    k,s,e=original["K"],*original["frame_range"]
    assert proof.frame_start==s and proof.cache.name=="preroll_playback"
    for row in proof.rows:
        target=ctx.scene.objects[row["object"]]
        mod=target.modifiers.get(row["modifier"])
        assert mod and float(mod.frame_start)==s
        raw=example.cache(outbox/row["leaf"])[2]
        play=example.cache(proof.cache/row["leaf"])[2]
        import numpy as np
        assert len(raw)==e-s+1+k and np.array_equal(raw[k:],play)
    row=next(r for r in proof.rows if not r["soft"])
    target=ctx.scene.objects[row["object"]]
    target.modifiers.remove(target.modifiers.get(row["modifier"]))
    assert bpy.ops.nedo.import_result(verified_amd_rebind=True)=={"FINISHED"}
    assert target.modifiers.get(row["modifier"]) is not None
    before=proof.cache/row["leaf"]
    target.modifiers.remove(target.modifiers.get(row["modifier"]))
    original_bytes=before.read_bytes()
    changed=bytearray(original_bytes);changed[-1]^=1
    try:
        before.write_bytes(changed)
        refused=False
        try:
            refused=bpy.ops.nedo.import_result(verified_amd_rebind=True)=={"CANCELLED"}
        except RuntimeError as exc:
            refused="derivative changed" in str(exc)
        assert refused and target.modifiers.get(row["modifier"]) is None
    finally:
        before.write_bytes(original_bytes)
    assert bpy.ops.nedo.import_result(verified_amd_rebind=True)=={"FINISHED"}
    report.update(passed=True, actual_worker_receipt_sha256=sha(out_src/native.RECEIPT_FILENAME),
                  actual_input_sha256=sha(source/"job.npz"), actual_manifest_sha256=manifest_sha,
                  actual_worker_exit=case["exit"], same_npy_members=True,
                  same_full_config_except_transport_job_id=True, attached=attached,
                  pin_and_source_geometry_identical=True, actual_samples=e-s+1+k,
                  visible_samples=e-s+1, first_visible_exact_solver_k=True,
                  local_DPAPI_and_HMAC_rebind=True, tampered_derivative_refused=True,
                  no_worker_launched_in_blender_replay=True)
except BaseException as ex:
    report["error"]=repr(ex);report["trace"]=traceback.format_exc()
    raise
finally:
    example.write(work/"evidence.json",report)
print("B_VERIFIED_AMD_REPLAY",report["passed"],work,flush=True)
