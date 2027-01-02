"""Blender 5.4 operator, API, bilingual drawer and real job export acceptance.
No source .blend save; optional extracted extension path tests packaged imports.
"""
from pathlib import Path
import argparse
import json
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import patch
import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--out", type=Path, required=True)
p.add_argument("--pkg-root", type=Path, default=ROOT)
a = p.parse_args(sys.argv[sys.argv.index("--")+1:])
out = a.out.resolve()
assert out.is_relative_to(ROOT/"m0-results") and not out.exists()
out.mkdir(parents=True)
isolated = a.pkg_root.resolve() != ROOT
if isolated:
    sys.path[:] = [v for v in sys.path if Path(v or ".").resolve() != ROOT]
sys.path.insert(0, str(a.pkg_root.resolve()))
import blender_nedo
from blender_nedo import api, ui, exporter, i18n, live_preview
assert Path(blender_nedo.__file__).resolve().is_relative_to(a.pkg_root.resolve())
record = {"passed": False, "blender": bpy.app.version_string, "isolated": isolated}

class Layout:
    def __init__(self, ops, labels, enabled=True):
        self.ops, self.labels = ops, labels
        self.parent_enabled, self.enabled = enabled, True
    def child(self, *args, **kwargs):
        return Layout(self.ops, self.labels, self.parent_enabled and self.enabled)
    box = row = column = split = child
    def label(self, text="", **kwargs):
        self.labels.append(text)
    def operator(self, op, text="", **kwargs):
        rec = SimpleNamespace(op=op, text=text, enabled=self.parent_enabled and self.enabled)
        self.ops.append(rec)
        return rec
    def separator(self, *args, **kwargs): pass
    prop = prop_search = template_list = separator

try:
    assert bpy.app.version[:2] == (5,4)
    blender_nedo.register()
    ctx = bpy.context
    st = ctx.scene.nedo_settings
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    body = ctx.object
    st.proxy_collider = body
    st.body_object = body
    bpy.ops.mesh.primitive_plane_add(size=.2, location=(0,0,1.0))
    cloth = ctx.object
    slot = st.cloth_items.add()
    slot.obj = cloth
    slot.preset = "SPANDEX"
    st.frame_start, st.frame_end = 20,22
    st.execution_mode = "FOLDER_SYNC"
    st.sync_dir = str(out/"sync")
    st.cache_dir = str(out/"cache")
    ctx.scene.frame_set(20)
    before_mesh = [tuple(v.co) for v in cloth.data.vertices]
    st.substeps = 9
    record["presets"] = []
    for name, steps, pre, capacity in (("STANDARD",5,0,524288),("LONG_DANCE",5,15,1048576),("CLOSEUP_HIGH_PRECISION",8,0,1048576)):
        old_steps = st.substeps
        applied = api.apply_bake_preset(name, context=ctx)
        assert applied["ok"], applied
        assert st.substeps == steps and st.iterations >= 30 and st.preroll_frames == pre
        _, bundle = exporter.export_job_bundle(ctx, st, out/"sync")
        with np.load(bundle/"job.npz", allow_pickle=False) as pack:
            cfg = json.loads(bytes(pack["config_json"]))
        expected_iters = 90 if name == "CLOSEUP_HIGH_PRECISION" else 30
        assert cfg["solver"]["substeps"] == steps and cfg["solver"]["iterations"] == expected_iters
        if name == "CLOSEUP_HIGH_PRECISION":
            assert cfg["solver"]["closeup_volume_bulk_pa"] == 250000.0
            assert cfg["solver"]["closeup_volume_mode"] == "nodal"
            assert cfg["solver"]["body_contact_surface_samples"] is True
            assert abs(cfg["solver"]["global_poisson"] - 0.47) < 1e-6
        else:
            assert not {"closeup_volume_bulk_pa", "closeup_volume_mode", "body_contact_surface_samples"} & set(cfg["solver"])
            assert abs(cfg["solver"]["global_poisson"] - 0.42) < 1e-6
        assert cfg.get("preroll_frames", 0) == pre
        assert cfg["solver"].get("broadphase_pair_capacity",524288) == capacity
        assert api.restore_bake_preset(applied, context=ctx)["ok"]
        assert st.substeps == old_steps
        assert bpy.ops.nedo.apply_bake_preset("EXEC_DEFAULT", preset_name=name) == {"FINISHED"}
        human = json.loads(st.last_report_json)
        assert human["after"] == applied["after"] and human["before"] == applied["before"]
        assert api.restore_bake_preset(human, context=ctx)["ok"]
        record["presets"].append({"preset": name, "solver": cfg["solver"], "preroll_frames": pre, "operator_api_equal": True, "restore_equal": True})
    assert before_mesh == [tuple(v.co) for v in cloth.data.vertices]
    st.is_running = True
    assert not bpy.ops.nedo.apply_bake_preset.poll()
    assert not api.apply_bake_preset("STANDARD", context=ctx)["ok"]
    assert st.substeps == 9
    st.is_running = False
    with patch.object(live_preview, "ensure_live_preview_stopped", return_value={"ok":False, "was_active":True, "error":"fixture cleanup failed"}):
        assert not api.apply_bake_preset("STANDARD", context=ctx)["ok"]
        assert st.substeps == 9
    record["running_and_preview_lock"] = True
    record["draw"] = []
    for mode in ("EXPRESS","EXPERT"):
        for lang in ("EN","ZH"):
            st.ui_mode, st.ui_language = mode,lang
            for running in (False, True):
                st.is_running = running
                ops, labels = [], []
                panel = SimpleNamespace(layout=Layout(ops,labels))
                ui.NEDO_PT_main.draw(panel,ctx)
                actual = [op for op in ops if op.op == "nedo.apply_bake_preset"]
                assert [op.preset_name for op in actual] == ["STANDARD","LONG_DANCE","CLOSEUP_HIGH_PRECISION"], (mode,lang)
                assert all(op.enabled == (not running) for op in actual)
                assert [op.text for op in actual] == [i18n.tr(ctx,"bake_preset_"+op.preset_name) for op in actual]
                assert len([op for op in ops if op.op == "nedo.measure_closeup"]) == 1
                record["draw"].append({"mode":mode,"language":lang,"running":running,"presets":[op.text for op in actual]})
    st.is_running = False
    rest = [[1.,0.,0.],[1.,0.,.01],[1.,0.,.02],[0.,1.,0.],[0.,0.,0.]]
    motion = [rest,[v[:] for v in rest],rest]
    motion[1][1][0]-=.002
    motion[1][0][0]+=.001
    motion[1][2][0]+=.001
    args = dict(rest_positions_m=rest, positions_m=motion, tet_indices=[[0,3,4,1]],
        pin_indices=[4],pin_targets_m=[[0.,0.,0.]],load_frame_indices=[1],release_frame_indices=[2],
        surface_indices=[0,1,2,3],axis_origin_m=[0.,0.,0.],axis_direction=[0.,0.,1.],
        band_center_m=.01,band_width_m=.01,sample_source="synthetic sampled operator parity")
    r = api.measure_closeup(**args,context=ctx)
    assert r["ok"], r
    assert r["sampled_only"] and not r["swept_verified"]
    f = out/"sample.json"
    f.write_text(json.dumps(args),encoding="utf-8")
    assert bpy.ops.nedo.measure_closeup("EXEC_DEFAULT",filepath=str(f)) == {"FINISHED"}
    assert json.loads(st.last_report_json) == r
    record["measurement"] = r
    if isolated:
        assert "nedo_hybrid" not in sys.modules
        module = sys.modules["blender_nedo._bundled_runtime.nedo_hybrid.closeup_metrics"]
        assert Path(module.__file__).resolve().is_relative_to(a.pkg_root.resolve())
        record["metric_import"] = str(module.__file__)
    record["passed"] = True
except BaseException as exc:
    record["error"] = repr(exc)
    record["traceback"] = traceback.format_exc()
    raise
finally:
    (out/"evidence.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
print("MILESTONE_D_INTERFACE_PASS",len(record["presets"]),len(record["draw"]),record["isolated"])
