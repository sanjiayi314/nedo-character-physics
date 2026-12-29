"""Actual CPU reference, retaining every accepted frame via existing runner capture."""
import argparse,json,runpy,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser()
    for k in ("job","out","work","runtime"): p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    host=runpy.run_path(str(ROOT/"worker/opencl_runner.py"))
    cfg=host["config"](str(a.runtime))
    receipt=host["host"](cfg,a.work/"warp_cache")
    sys.path.insert(0,str(ROOT))
    from nedo_hybrid.runner import run_job_dir
    t=time.perf_counter()
    result=run_job_dir(a.job,a.out,cfg["weights"],experimental_cpu_checkout=cfg["upstream_root"],experimental_normalization_modes=True,capture_frame_state=True)
    assert result["state"]=="done" and (a.out/"done.flag").is_file()
    (a.work/"cpu_evidence.json").write_text(json.dumps({"runtime":receipt,"elapsed_s":time.perf_counter()-t,"state":result["state"],"mock":False},indent=2,default=str),encoding="utf8")
if __name__=="__main__":main()
