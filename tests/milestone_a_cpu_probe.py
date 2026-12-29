"""Run the actual CPU reference, never the mock backend. Called by the Blender E2E."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import time


def main():
    p = argparse.ArgumentParser()
    for k in ("repo", "src", "job", "out", "work", "runtime"):
        p.add_argument("--"+k, type=Path, required=True)
    a = p.parse_args()
    root=a.repo.resolve(); work=a.work.resolve()
    host=runpy.run_path(str(root/"worker/opencl_runner.py"))
    cfg=host["config"](str(a.runtime))
    receipt=host["host"](cfg, work/"warp_cache")
    sys.path.insert(0,str(a.src.resolve()))
    from nedo_hybrid import runner
    assert Path(runner.__file__).resolve().is_relative_to(a.src.resolve())
    t=time.perf_counter()
    try:
        result=runner.run_job_dir(a.job,a.out,cfg["weights"],
            experimental_cpu_checkout=cfg["upstream_root"],
            experimental_normalization_modes=True)
    except Exception as exc:
        # Passive, post-failure collection; no runtime state or tolerances modified.
        import traceback
        witness={}
        for frame,line in traceback.walk_tb(exc.__traceback__):
            f=frame.f_locals
            if frame.f_code.co_name=="project" and "x" in f and "y" in f and "i" in f:
                idx=f["i"]; dat=f["self"]
                witness.update(index=int(idx),old=f["x"].tolist(),accepted=f["y"].tolist(),
                               reference=dat.reference[idx].tolist(),proposed=f["new"][idx].tolist())
            for key in ("frame_idx","frame_id","frame_index","substep_idx","step_idx"):
                if type(f.get(key)) is int: witness[key]=f[key]
        (work/"failure_witness.json").write_text(json.dumps(witness,indent=2),encoding="utf-8")
        raise
    assert result["state"]=="done" and (a.out/"done.flag").is_file(), result
    data={"runtime":receipt,"elapsed":time.perf_counter()-t,
          "state":result["state"],"mock":False,"solverModule":str(runner.__file__)}
    (work/"cpu_evidence.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
    print("REAL_CPU_REFERENCE_OK", data,flush=True)


if __name__=="__main__":
    main()
