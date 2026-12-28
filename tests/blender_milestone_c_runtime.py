"""Milestone C1 public Blender controls, offline mock runtime integration.

No internet installs or real preferences writes. New runtime root is a freshly
created directory in m0-results and child processes are constrained to the local
mock fixture. Blender is started with isolated BLENDER_USER_* paths.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from unittest.mock import patch
from types import SimpleNamespace

import addon_utils
import bpy

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
import blender_nedo
from blender_nedo import api, properties, runtime_panel, runtime_bootstrap, ui
from test_blender_live_preview_lifecycle import _FakeUILayout


def layout_receipt(prefs):
    rows=[]
    # Existing test harness invokes real draw() functions from real registered
    # classes. A minimal Layout recorder stands in only for graphical painting.
    ctx=bpy.context
    settings=ctx.scene.nedo_settings
    for lang in ("EN","ZH"):
        settings.ui_language=lang
        settings.ui_mode="EXPRESS"
        ops,props,labels=[],[],[]
        layout=_FakeUILayout(ops,props,labels)
        class Wrapper:
            def __getattr__(self,key):
                return getattr(prefs,key)
        w=Wrapper()
        w.layout=layout
        with patch.object(runtime_bootstrap,"install_managed_runtime",side_effect=AssertionError("draw installed")):
            properties.NedoAddonPreferences.draw(w,ctx)
        assert "managed_runtime_profile" in props, props
        assert "managed_runtime_root" in props and "managed_runtime_overwrite" in props, props
        assert "nedo.detect_gpu_hardware" in ops and "nedo.install_managed_runtime" in ops, ops
        rows.append(dict(language=lang,place="preferences",ops=ops,props=props,labels=labels))
        ops,props,labels=[],[],[]
        panel=SimpleNamespace(layout=_FakeUILayout(ops,props,labels))
        with patch.object(runtime_bootstrap,"install_managed_runtime",side_effect=AssertionError("draw installed")):
            ui.NEDO_PT_main.draw(panel,ctx)
        assert "nedo.detect_gpu_hardware" in ops and "nedo.install_managed_runtime" in ops, ops
        rows.append(dict(language=lang,place="express",ops=ops,props=props,labels=labels))
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--python",type=Path,required=True)
    a=p.parse_args(sys.argv[sys.argv.index("--")+1:])
    out=a.out.resolve()
    assert out.is_relative_to(ROOT/"m0-results") and not out.exists()
    out.mkdir(parents=True)
    report={"blender":bpy.app.version_string,"passed":False}
    try:
        assert bpy.app.version[:2]==(5,4)
        addon_utils.enable("blender_nedo",default_set=False,persistent=False)
        prefs=properties.get_addon_preferences(bpy.context)
        # Manually imported source packages may need explicit in-memory addon
        # preference registration; no save_userpref is ever invoked.
        if prefs is None:
            bpy.context.preferences.addons.new().module="blender_nedo"
            prefs=properties.get_addon_preferences(bpy.context)
        assert isinstance(prefs,properties.NedoAddonPreferences)
        assert hasattr(bpy.context.scene,"nedo_settings")
        for field in ("managed_runtime_profile","managed_runtime_root","managed_runtime_overwrite","managed_runtime_lut_path"):
            assert field in prefs.bl_rna.properties
        for name in ("detect_gpu_hardware","install_managed_runtime","cancel_managed_runtime_install","get_managed_runtime_status"):
            assert getattr(bpy.ops.nedo,name).get_rna_type() is not None
        report["layout"]=layout_receipt(prefs)
        caps=api.describe_capabilities(context=bpy.context)
        assert caps["ok"]
        for n in ("detect_gpu_hardware","install_managed_runtime","cancel_managed_runtime_install","get_managed_runtime_status"):
            assert n in caps["functions"], n
        report["catalog"]=list(caps["functions"])
        report["detect"]=api.detect_gpu_hardware(base_dir=str(out/"managed"),context=bpy.context)
        # Source entry points must not bypass explicit authorization.
        report["unauthorized"]=api.install_managed_runtime("LOCAL_CPU",install_root=str(out/"forbidden"),context=bpy.context)
        assert report["unauthorized"].get("ok") is False
        assert not (out/"forbidden").exists()
        report["isolated_mock"]=exercise_mock_runtime(a.python,out,prefs)
        report["passed"]=True
    except BaseException:
        report["trace"]=traceback.format_exc()
        raise
    finally:
        (out/"receipt.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding="utf8")
        if getattr(blender_nedo,"__addon_enabled__",False):
            addon_utils.disable("blender_nedo",default_set=False)
    print("MILESTONE_C_RUNTIME: PASS",flush=True)


def exercise_mock_runtime(python,out,prefs):
    assert python.is_file() and Path(python).is_absolute()
    # Mock UV deliberately has no real uv/network path. Translate only the
    # validated UV commands into an owned CP312 child process. Venv creation
    # and final import/version checks execute real Python; stub modules are
    # written beneath that venv alone.
    root=out/"managed"
    fakeuv=out/"uv.exe"
    fakeuv.write_bytes(b"test fixture: never executed")
    mock=out/"mock_uv.py"
    mock.write_text("""
from pathlib import Path
import os, re, sys, time, venv
args=sys.argv[1:]
assert args[:1]==['--no-config']
if args[1]=='venv':
    dest=Path(args[-1])
    assert dest.parent==Path.cwd()
    venv.EnvBuilder(with_pip=False,symlinks=False,clear=False).create(dest)
elif args[1:3]==['pip','install']:
    dest=Path(args[args.index('--python')+1])
    assert dest.parent.parent==Path.cwd()/'venv'
    p=dest.parent.parent/'Lib'/'site-packages'
    p.mkdir(parents=True,exist_ok=True)
    specs=[arg for arg in args if re.fullmatch(r'[A-Za-z0-9-]+(?:>=|==)[0-9.]+',arg)]
    modules={'warp-lang':'warp','PyYAML':'yaml'}
    for item in specs:
        name,ver=re.split(r'>=|==',item)
        mod=modules.get(name,name)
        code=''
        if name=='torch':
            code='class cuda:\\n    @staticmethod\\n    def is_available(): return True\\n'
        if name=='warp-lang':
            code='def is_cuda_available(): return True\\n'
        (p/(mod+'.py')).write_text(code,encoding='utf8')
        dist=p/(name.replace('-','_')+'-'+ver+'.dist-info')
        dist.mkdir()
        (dist/'METADATA').write_text('Metadata-Version: 2.1\\nName: '+name+'\\nVersion: '+ver+'\\n',encoding='utf8')
    print('offline fixture dependency packages created')
else:
    raise RuntimeError('unexpected mock uv command: '+repr(args))
""",encoding="utf8")
    real=runtime_bootstrap.run_owned
    events=[]
    hold={"value":False}
    late=out/"late_child.txt"
    started=out/"started_child.txt"
    def runner(command,*,cwd,env,cancel,timeout,on_output):
        assert Path(cwd).is_relative_to(root)
        assert isinstance(command,list)
        if command[0]==str(fakeuv):
            events.append(tuple(command[1:3]))
            if hold["value"]:
                # Spawn a grandchild in the actual owned process tree; a delayed
                # marker outside generation will reveal an incorrect orphan.
                py_code=("import pathlib,subprocess,sys,time;"
                         "child=subprocess.Popen([sys.executable,'-I','-B','-c',"
                         +repr("import pathlib,time;time.sleep(4);pathlib.Path("+repr(str(late))+").write_text('orphan')")+
                         "]);pathlib.Path("+repr(str(started))+").write_text(str(child.pid));time.sleep(30)")
                command=[str(python),"-I","-B","-c",py_code]
            else:
                command=[str(python),"-I","-B",str(mock),*command[1:]]
        else:
            events.append(("real_self_check",Path(command[0]).name))
            assert Path(command[0]).is_relative_to(root) and command[1:4]==["-I","-B","-c"]
        return real(command,cwd=cwd,env=env,cancel=cancel,timeout=timeout,on_output=on_output)

    if not bpy.app.online_access:
        with patch.object(runtime_bootstrap,"run_owned",side_effect=AssertionError("offline launched")):
            denied=api.install_managed_runtime("LOCAL_CPU",install_root=str(root),authorized=True)
        assert denied.get("ok") is False and denied.get("reason")=="ONLINE_ACCESS_DISABLED",denied
        assert not root.exists()
        return {"mode":"offline","denied":denied}
    def wait_terminal():
        limit=time.monotonic()+60
        while time.monotonic()<limit:
            state=api.get_managed_runtime_status(context=bpy.context)
            if state["state"] not in {"queued","installing","checking","cancelling"}:
                return state
            time.sleep(.05)
        raise TimeoutError("managed runtime state")
    records=[]
    fields={"LOCAL_CPU":"local_python_path","LIVE_PREVIEW":"live_preview_python_path",
            "LOCAL_CUDA":"local_python_path","LOCAL_AMD_OPENCL":"amd_opencl_python_path"}
    prefs.local_python_path=str(python)
    prefs.live_preview_python_path=str(python)
    prefs.amd_opencl_python_path=""
    with patch.object(runtime_bootstrap,"_trusted_uv",return_value=fakeuv), patch.object(runtime_bootstrap,"run_owned",side_effect=runner):
        for profile in ("LOCAL_CPU","LIVE_PREVIEW","LOCAL_AMD_OPENCL","LOCAL_CUDA"):
            field=fields[profile]
            before=getattr(prefs,field)
            overwrite=profile in ("LOCAL_CUDA","LIVE_PREVIEW")
            if profile=="LIVE_PREVIEW":
                prefs.managed_runtime_root=str(root)
                prefs.managed_runtime_profile=profile
                prefs.managed_runtime_overwrite=overwrite
                assert bpy.ops.nedo.install_managed_runtime("EXEC_DEFAULT")=={"FINISHED"}
            else:
                result=api.install_managed_runtime(profile,install_root=str(root),
                                                  authorized=True,overwrite=overwrite,context=bpy.context)
                assert result.get("ok"),result
            # Until the terminal verified selfcheck no path should change.
            assert getattr(prefs,field)==before
            final=wait_terminal()
            if profile=="LIVE_PREVIEW" and final["state"]=="failed":
                # Real Blender→managed venv IPC failure is not managed readiness.
                # Even with the explicitly enabled overwrite option the known
                # preexisting manual path must survive a failed handshake.
                assert final.get("error_stage")=="live_preview_ipc",final
                assert final.get("error_code")=="LIVE_PREVIEW_IPC_CHECK_FAILED",final
                assert final.get("cleanup_complete") is True and not final.get("python_path"),final
                assert getattr(prefs,field)==before,final
                assert not (root/profile/final["install_id"]).exists(),final
                records.append({**final,"safe_ipc_rejection_verified":True,"managed_preview_ready":False})
                continue
            assert final["state"]=="succeeded",final
            if profile=="LIVE_PREVIEW":
                assert final["self_check"].get("shared_memory_verified") is True,final
                final={**final,"safe_ipc_rejection_verified":False,"managed_preview_ready":True}
            assert final["self_check"]["python_version"][:2]==[3,12]
            assert final["solver_ready"] is False
            if before and not overwrite:
                assert getattr(prefs,field)==before
            else:
                assert getattr(prefs,field)==final["python_path"]
            assert Path(final["python_path"]).is_relative_to(root)
            assert Path(final["python_path"]).is_file()
            records.append(final)
        # Keep prior complete generations; cancel only the newly owned one.
        previous={str(x.parent) for x in root.glob("*/*/managed-runtime.json")}
        hold["value"]=True
        result=api.install_managed_runtime("LOCAL_CPU",install_root=str(root),authorized=True)
        assert result.get("ok")
        limit=time.monotonic()+5
        while not started.exists() and time.monotonic()<limit:
            time.sleep(.05)
        assert started.exists(),"real child not launched"
        assert bpy.ops.nedo.cancel_managed_runtime_install("EXEC_DEFAULT")=={"FINISHED"}
        cancelled=wait_terminal()
        assert cancelled["state"]=="cancelled" and cancelled.get("cleanup_complete") is True,cancelled
        time.sleep(4.2)
        assert not late.exists(),"orphan test child survived cancel"
        assert {str(x.parent) for x in root.glob("*/*/managed-runtime.json")}==previous
    live=next(x for x in records if x["profile"]=="LIVE_PREVIEW")
    return {"mode":"mock_uv_real_processes","profiles":records,
            "profile_successes":sum(x["state"]=="succeeded" for x in records),
            "safe_ipc_rejection_verified":live.get("safe_ipc_rejection_verified",False),
            "managed_preview_ready":live.get("managed_preview_ready",False),
            "commands":events,"cancelled":cancelled,"no_orphan_marker":not late.exists()}


if __name__=="__main__":
    main()
