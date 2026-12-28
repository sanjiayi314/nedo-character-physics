"""Real Blender: no key edits, hierarchy-aware arc, and no residual constraint/object."""
import importlib.util
import math
from pathlib import Path

import bpy
from mathutils import Vector

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("nedo_preroll_native", root/"blender_nedo"/"preroll.py")
pr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pr)
arm = bpy.data.armatures.new("Dance")
rig = bpy.data.objects.new("Dancer", arm)
bpy.context.scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
rig.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
b = arm.edit_bones.new("Bend")
b.head = (0, 0, 0)
b.tail = (0, 1, 0)
c = arm.edit_bones.new("Carry")
c.head = (0, 1, 0)
c.tail = (0, 2, 0)
c.parent = b
c.use_connect = True
bpy.ops.object.mode_set(mode="OBJECT")
pb = rig.pose.bones["Bend"]
pb.rotation_mode = "XYZ"
pb.rotation_euler.z = math.pi/2
pb.keyframe_insert(data_path="rotation_euler", frame=33)
bpy.context.scene.frame_set(33)
def tail():
    dg = bpy.context.evaluated_depsgraph_get()
    return rig.evaluated_get(dg).pose.bones["Carry"].tail.copy()
before, objects = tail(), set(o.name for o in bpy.data.objects)
assert (before-Vector((-2,0,0))).length < 2e-5
ramp = pr.PoseRamp(bpy.context)
try:
    ramp.open([rig])
    assert (tail()-Vector((0,2,0))).length < 2e-5, tail()
    ramp.set_sample(2,4)
    mid = tail()
    assert abs(mid.length-2.) < 2e-5 and (mid-Vector((-2**0.5,2**0.5,0))).length < 2e-5, mid
finally:
    ramp.close()
assert (tail()-before).length < 1e-6 and bpy.context.scene.frame_current == 33
assert set(o.name for o in bpy.data.objects)==objects and len(pb.constraints)==0
print("PREROLL_NATIVE rotation90/rest0/mid45; child length", mid.length, "post error", (tail()-before).length)
