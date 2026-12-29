"""Actual Blender 5.4 long-dance control export/import smoke, no source scene saves.

Uses the same dirty articulated A witness and its real CPU reference. This is
an interface/clock/receipt check, not proof of a physical pinch event; the B2
geometric witness runs independently.
"""
from pathlib import Path
import argparse
import json
import sys
import traceback
from unittest.mock import patch
from types import SimpleNamespace

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import blender_milestone_a_e2e as example
from blender_nedo import api, importer

p = argparse.ArgumentParser()
p.add_argument("--out", type=Path, required=True)
p.add_argument("--no-cpu", action="store_true")
a = p.parse_args(sys.argv[sys.argv.index("--")+1:])
work = a.out.resolve()
assert work.is_relative_to(ROOT/"m0-results") and not work.exists()
work.mkdir(parents=True)
report = {"blender": bpy.app.version_string, "passed": False,
          "scope": "interface/preflight/actual CPU import; no pinch-load claim"}
base_preflight = api.run_preflight
base_import = importer.import_job_result

def preflight(*args, **kwargs):
    ctx = bpy.context
    st = ctx.scene.nedo_settings
    assert st.broadphase_pair_capacity == 524288 and not st.soft_pinch_recovery
    report["configure"] = api.configure_solver(context=ctx, broadphase_pair_capacity=1048576,
                                               broadphase_component_filter=True, soft_pinch_recovery=True)
    assert st.broadphase_pair_capacity == 1048576 and st.soft_pinch_recovery
    return base_preflight(*args, **kwargs)

def importing(context, settings, out):
    with (out/"metrics.json").open(encoding="utf8") as f:
        metrics = json.load(f)
    assert "pinch_recovery_receipt" in metrics, "enabled worker must report even a no-op recovery"
    settings.active_job_id = out.name
    attached = base_import(context, settings, out)
    status = api.get_status(context=context)
    assert status["pinch_recovery_receipt"] == metrics["pinch_recovery_receipt"]
    assert status["broadphase_pair_capacity"] == 1048576
    assert status["broadphase_component_filter"] and status["soft_pinch_recovery"]
    report["status_receipt"] = status["pinch_recovery_receipt"]
    return attached

args = SimpleNamespace(src=ROOT, mode="dirty", preroll_frames=15, substeps=4,
                       fixed_transport_id=False, no_cpu=a.no_cpu, replay=None,
                       python=Path(r"D:\miniforge\python.exe"),
                       config=ROOT/"m0-results/v090_release_candidate/review_stage/native_config.json")
try:
    with patch.object(api, "run_preflight", preflight), patch.object(importer, "import_job_result", importing):
        example.fixture(args, work, report)
    assert report["preflight"]["ok"]
    cfg = report["config"]
    assert cfg["solver"]["broadphase_pair_capacity"] == 1048576
    assert cfg["solver"]["broadphase_component_filter"] is True
    assert cfg["solver"]["soft_pinch_recovery"] is True
    assert cfg["preroll_frames"] == 15
    if not a.no_cpu:
        assert report["passed"] and report["firstVisibleEqualsSolverK"]
        assert not report["status_receipt"]["global_fuse"]
    report["export_controls_verified"] = True
except BaseException as exc:
    report["error"] = repr(exc); report["trace"] = traceback.format_exc()
    raise
finally:
    example.write(work/"evidence.json", report)
print("MILESTONE_B_CONTROLS", "export-only" if a.no_cpu else "end-to-end", work, flush=True)
