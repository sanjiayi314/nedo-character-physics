"""Exercise the public 1-click clearance proxy repair and its deep re-audit in actual Blender.

Run standalone with --background --factory-startup --python-exit-code 1 --python this_file.
Only builds synthetic objects in memory; writes no .blend or source assets.
"""
import hashlib
import json
import math
import sys
from pathlib import Path
import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from blender_milestone_a_e2e import garment, signature
from test_blender_headless import _build_test_scene
import blender_nedo
from blender_nedo import api

blender_nedo.register()
out = ROOT / "m0-results/milestone_a_interface"
out.mkdir(parents=True, exist_ok=True)
fixture = _build_test_scene(out)
arm, body, cage = (fixture[k] for k in ("arm_obj", "body_obj", "cage_obj"))
bpy.data.objects.remove(fixture["cloth_obj"], do_unlink=True)
body.modifiers.remove(body.modifiers["Body_Solidify"])
arm.animation_data_clear()
arm.location = (0., 0., 0.)
arm.rotation_euler = (0., 0., 0.)
scene = bpy.context.scene
st = scene.nedo_settings
st.sync_dir = str(out / "fix_sync")
st.cache_dir = str(out / "fix_cache")
st.frame_start = scene.frame_start = 10
st.frame_end = scene.frame_end = 12
st.body_object = body
st.iterations = 30
st.substeps = 4
st.execution_mode = "FOLDER_SYNC"
proxy = body.copy()
proxy.data = body.data.copy()
proxy.name = "FixRigidWithChestRecess"
bpy.context.collection.objects.link(proxy)
proxy.shape_key_clear()
for v in proxy.data.vertices:
    if v.co.y < -.119 and abs(v.co.x) <= .16 and .90 < v.co.z < 1.50:
        v.co.y += .0148
proxy.data.update()
st.proxy_collider = proxy
si = st.soft_items.add()
si.cage_obj = cage
si.target_body_obj = body
si.target_vgroup = "Soft_Chest"
si.pin_vgroup = "Pin_Chest"
si.preset = "SOFT_4KPA"
cage.parent = arm
cage.vertex_groups.new(name="Chest").add(list(range(len(cage.data.vertices))), 1., "REPLACE")
cage.modifiers.new("CageRigid", "ARMATURE").object = arm
bone = arm.pose.bones["Chest"]
bone.rotation_mode = "XYZ"
for frame, angle in ((10, 38.), (12, 39.)):
    bone.rotation_euler = (math.radians(angle), 0., 0.)
    bone.keyframe_insert("rotation_euler", frame=frame)

cloth, pins = garment(arm, True)
slot = st.cloth_items.add()
slot.obj = cloth
slot.pin_vgroup = "DancePins"
scene.frame_set(10)
bpy.context.view_layer.update()
initial = signature(cloth)
api.configure_solver(preroll_frames=4, initial_overlap_exemption=True, context=bpy.context)
api.configure_cloth(cloth.name, strip_inner_shell=True, sanitize_topology=True,
                    target_tris=128, auto_clearance_mm=2.5, context=bpy.context)
result = bpy.ops.nedo.fix_preflight_issue(code="CLOTH_PROXY_AUTO_CLEARANCE", target=cloth.name,
                                         auto_clearance_mm=2.5)
first_report = json.loads(st.last_report_json)
assert result == {"FINISHED"}
assert first_report["ok"] and first_report["preflight_ok"] and first_report["deep_rechecked"], first_report
assert slot.obj != cloth and slot.obj.hide_render
assert signature(cloth) == initial
checks = first_report["fix"]["f0_collision_check"]["auto_clearance"]
assert checks["before_min_mm"] < 0 and checks["after_min_mm"] >= 2.5
assert checks["pushed_vertices"] > 0 and all(it["passed"] for it in checks["exact_targets"].values())
# Repeating on the original no longer registered garment must be rejected without edits.
before_names = set(scene.objects.keys())
slot_proxy = slot.obj
proxy_before = signature(slot_proxy)
try:
    rejected = bpy.ops.nedo.fix_preflight_issue(code="CLOTH_PROXY_AUTO_CLEARANCE", target=cloth.name,
                                               auto_clearance_mm=2.5)
except RuntimeError as exc:
    assert "registered garment" in str(exc), str(exc)
    rejected = {"CANCELLED"}
assert rejected == {"CANCELLED"}
denial = json.loads(st.last_report_json)
assert not denial["ok"]
assert slot.obj == slot_proxy and set(scene.objects.keys()) == before_names
assert signature(cloth) == initial and signature(slot_proxy) == proxy_before
report = {"first": first_report, "stale_target_guard": denial, "source_before_sha256": initial,
          "source_after_sha256": signature(cloth), "owned_proxy_unchanged_on_refusal": True}
(out / "real_operator_receipt.json").write_text(json.dumps(report, indent=2), encoding="utf8")
print("REAL_CLEARANCE_OPERATOR PASS", checks["pushed_vertices"], checks["before_min_mm"],
      checks["after_min_mm"], "deep_rechecked", first_report["deep_rechecked"], "source_sha", initial)
