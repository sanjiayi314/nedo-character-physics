# SPDX-License-Identifier: Apache-2.0
"""Real Blender regression. blender -b --factory-startup --python-exit-code 1 -P tests/blender_stage1_preflight_controls.py"""
import sys
import unittest
from pathlib import Path

import bpy

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import blender_nedo
from blender_nedo import api, deep_preflight, express_tools


def mesh(name, verts, faces):
    data = bpy.data.meshes.new(name + "Mesh")
    data.from_pydata(verts, [], faces)
    data.update()
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def cube(name, center, size):
    bpy.ops.mesh.primitive_cube_add(size=size, location=center)
    obj = bpy.context.object
    obj.name = name
    return obj


class NativeClothPreflight(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.ctx = bpy.context
        self.settings = self.ctx.scene.nedo_settings
        self.settings.frame_start, self.settings.frame_end = 7, 8
        self.settings.proxy_collider = cube("Rigid", (-2, 0, 0), 0.20)
        # Two triangles touching along the full length of a split seam.
        self.seam = mesh("SeamPanel",
                         [(0, 0, 0), (.08, 0, 0), (.04, .06, 0),
                          (0, 0, 0), (.08, 0, 0), (.04, -.04, .035)],
                         [(0, 1, 2), (4, 3, 5)])
        self.slot = self.settings.cloth_items.add()
        self.slot.obj = self.seam
        for group, ids in (("RailA", [0, 1]), ("RailB", [3, 4]), ("ManualPin", [0])):
            self.seam.vertex_groups.new(name=group).add(ids, 1., "REPLACE")
        self.seam.location.x = .4
        self.ctx.scene.frame_set(11, subframe=.25)
        self.ctx.view_layer.update()

    def configure(self, **kw):
        result = api.configure_cloth(self.seam.name, context=self.ctx, **kw)
        self.assertTrue(result.get("ok"), result)

    def audit(self):
        errors, _, metrics = deep_preflight.run_deep_preflight_scene(
            self.ctx, self.settings, max_samples=2, include_gravity_warnings=False)
        self.assertEqual(self.ctx.scene.frame_current, 11)
        self.assertAlmostEqual(self.ctx.scene.frame_subframe, .25)
        return errors, metrics

    def test_closed_split_edge_and_relative_frame_zero(self):
        self.configure(seam_group_a="RailA", seam_group_b="RailB", seam_open_frame=-1)
        errors, closed = self.audit()
        self.assertFalse(errors, errors)
        self.assertEqual(closed["rest_intersections"]["cloth_cloth"], 0)
        self.configure(seam_open_frame=7)
        errors, opened = self.audit()
        self.assertEqual(opened["rest_intersections"]["cloth_cloth"], 1)
        self.assertTrue(errors)

    def test_spring_pins_exempt_only_from_kinematic_motion_gate(self):
        cage = cube("Soft", (0, 0, 0), .20)
        self.settings.soft_items.add().cage_obj = cage
        # At rest the cloth is outside the cage. At F8 its manual pin is deep inside.
        self.seam.location.x = .4
        self.seam.keyframe_insert(data_path="location", frame=7)
        self.seam.location.x = .0
        self.seam.keyframe_insert(data_path="location", frame=8)
        self.configure(seam_group_a="RailA", seam_group_b="RailB",
                       seam_open_frame=-1, pin_vgroup="ManualPin", pin_stiffness=0.)
        _, hard = self.audit()
        self.assertEqual(hard["cloth_pin_cage_clearance"]["n_stabs"], 1)
        self.configure(pin_stiffness=4000.)
        _, spring = self.audit()
        self.assertEqual(spring["cloth_pin_cage_clearance"]["n_stabs"], 0)
        self.configure(seam_open_frame=7)
        _, still_checked = self.audit()
        self.assertEqual(still_checked["rest_intersections"]["cloth_cloth"], 1)
        self.assertAlmostEqual(self.seam.vertex_groups["ManualPin"].weight(0), 1.)

    def setup_layout(self):
        for name in ("Second", "Third"):
            self.settings.cloth_items.add().obj = mesh(name, [(0,0,0), (.01,0,0), (0,.01,0)], [(0,1,2)])
        for a, b in ((0,1), (0,2)):
            row = self.settings.cross_stitch_items.add()
            row.cloth_a_index, row.cloth_b_index = a, b

    def layout(self):
        return ([row.obj.name for row in self.settings.cloth_items],
                [(row.cloth_a_index, row.cloth_b_index) for row in self.settings.cross_stitch_items])

    def test_api_refuses_destructive_fix_without_explicit_authorization(self):
        self.setup_layout()
        before = self.layout()
        for target in ("", "Second"):
            result = api.fix_preflight_issue("CLOTH_SELF_INTERSECT", target=target, context=self.ctx)
            self.assertFalse(result["ok"], result)
            self.assertEqual(before, self.layout())

    def test_operator_exec_without_confirmation_cannot_remove_cloth(self):
        # A direct EXEC_DEFAULT invocation skips the UI's invoke_confirm dialog.
        self.setup_layout()
        before = self.layout()
        for target in ("", "Second"):
            try:
                result = bpy.ops.nedo.fix_preflight_issue("EXEC_DEFAULT",
                    code="CLOTH_SELF_INTERSECT", target=target)
            except RuntimeError as exc:
                # Blender can surface an ERROR-level CANCELLED report as a Python exception.
                self.assertIn("destructive", str(exc).lower())
            else:
                self.assertEqual(result, {"CANCELLED"})
            self.assertEqual(self.layout(), before)

    def test_targeted_express_fix_keeps_other_sources_and_remaps_stitches(self):
        self.setup_layout()
        result = express_tools.apply_preflight_fix(self.ctx, self.settings, "CLOTH_SELF_INTERSECT",
                                                   target="Second", allow_destructive=True)
        self.assertTrue(result["ok"], result)
        self.assertEqual(self.layout(), (["SeamPanel", "Third"], [(0, 1)]))
        self.assertIn("Second", self.ctx.scene.objects)


if __name__ == "__main__":
    bpy.context.preferences.use_preferences_save = False
    blender_nedo.register()
    try:
        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(NativeClothPreflight))
        if not result.wasSuccessful():
            raise RuntimeError("Native preflight regression failed")
        print(f"STAGE1_BLENDER_NATIVE_PASS {result.testsRun}/{result.testsRun} {bpy.app.version_string}")
    finally:
        blender_nedo.unregister()
